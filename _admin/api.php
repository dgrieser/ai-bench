<?php
/**
 * The admin page's write path: queue a run of update-benchmarks.yml.
 *
 * Deliberately small. Reads need no server at all -- llm.json comes from the
 * published site and _pending/pending.json from raw.githubusercontent, both of
 * which send Access-Control-Allow-Origin: * -- so the only thing that has to
 * live here is the credential, and the only thing it may do is dispatch this
 * one workflow and read its runs.
 *
 * Two shapes of dispatch: a batch of answers to apply, and a bare refresh that
 * carries none -- the same run the cron makes, asked for by hand. Either may be
 * marked `quick`, which re-collects the mapping queue and skips the scores. None
 * of them can name a workflow, a ref, or anything else the client chooses.
 *
 * The token is a fine-grained PAT scoped to the one repository with Actions:
 * read and write and nothing else. That matters more than it looks: a
 * contents-write token would bypass the branch ruleset outright, because the
 * repository owner is on its bypass list, which would turn this endpoint into
 * arbitrary-write-to-main. With Actions only, the worst an attacker who gets
 * past the host's auth can do is queue a workflow whose every record answer.py
 * validates.
 *
 * Authentication is the web server's job -- see .htaccess. Nothing here tries
 * to do it again.
 */

declare(strict_types=1);

// Bumped whenever the shape the page depends on changes, so a half-updated
// deployment says so instead of rendering an empty, unexplained page. The page
// refuses to run below NEEDS_API; anything added since is announced in the GET
// payload instead, so a newer page against an older endpoint loses the new
// thing rather than the whole queue.
const API_VERSION = 7;

const WORKFLOW = 'update-benchmarks.yml';
// The workflow step that puts a dispatched batch on main, by name. The run's own
// conclusion cannot stand in for it, and neither can the step before it, which
// only writes the answers on the runner: see answer_step() below.
const ANSWER_STEP = 'Commit and push the answers';
const REF      = 'main';           // never taken from the client: see the workflow
// The title every fetcher warning carries on a run: _fetch_warnings.TITLE_PREFIX,
// which test_fetch_warnings.py holds this to. Anything else a run annotates -- a
// deprecated action, a runner notice -- is not a fetcher and stays off the page.
const WARNING_TITLE = 'Fetcher failed';
// What the `answers` input may weigh once encoded: _answers.MAX_ANSWER_BYTES,
// which the page restates and answer.py enforces. workflow_dispatch caps an
// input near 64 KB. MAX_BODY bounds the request as read, before decoding --
// the batch plus its few flags -- so it sits a little above.
const MAX_ANSWER_BYTES = 60000;
const MAX_BODY         = 64000;
const GUARD_HEADER = 'HTTP_X_AI_BENCH_ADMIN';

function fail(int $status, string $message): never
{
    http_response_code($status);
    header('Content-Type: application/json');
    echo json_encode(['error' => $message], JSON_UNESCAPED_SLASHES), "\n";
    exit;
}

function ok(array $body): never
{
    header('Content-Type: application/json');
    echo json_encode($body, JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT), "\n";
    exit;
}

/**
 * Where the config may live. It has to be outside the docroot, so that a server
 * that stops running PHP -- a bad .htaccess, a module falling over -- serves a
 * 404 rather than the token in plain text.
 *
 * Hosts disagree about the shape above the docroot, so rather than guess once
 * and fail obscurely, this tries the sensible candidates in order. Set
 * AI_BENCH_ADMIN_CONFIG to skip the guessing; SetEnv in .htaccess lands in
 * $_SERVER under mod_php and in the environment under FPM, so both are read.
 */
function config_candidates(): array
{
    $explicit = $_SERVER['AI_BENCH_ADMIN_CONFIG'] ?? getenv('AI_BENCH_ADMIN_CONFIG');
    if (is_string($explicit) && $explicit !== '') {
        return [$explicit];
    }
    $name = '/ai-bench-admin-config.php';
    $candidates = [dirname(__DIR__, 2) . $name, dirname(__DIR__, 3) . $name];
    if (!empty($_SERVER['DOCUMENT_ROOT'])) {
        // The likeliest of the lot: one level above the docroot itself, whatever
        // depth this directory happens to sit at.
        array_unshift($candidates, dirname($_SERVER['DOCUMENT_ROOT']) . $name);
    }
    return array_values(array_unique($candidates));
}

function config(): array
{
    $tried = config_candidates();
    foreach ($tried as $path) {
        if (!is_readable($path)) {
            continue;
        }
        $config = require $path;
        if (!is_array($config) || empty($config['token']) || empty($config['repo'])) {
            error_log("ai-bench admin: $path has no token or repo");
            fail(500, 'Server config is incomplete; see _admin/README.md.');
        }
        return $config;
    }
    // The paths go to the log, not the response: if the .htaccess is what is
    // broken, this reply is not behind any authentication.
    error_log('ai-bench admin: no config found; tried ' . implode(', ', $tried));
    fail(500, 'Server is not configured. See _admin/README.md; the paths tried are in the error log.');
}

/**
 * One GitHub API call. Returns [status, decoded body].
 *
 * The token goes in a header and never into a message: a failure is reported
 * with GitHub's own `message` field, which is what actually helps -- a
 * fine-grained PAT expires within a year and fails opaquely otherwise.
 */
function github(array $config, string $method, string $path, ?array $body = null): array
{
    $handle = curl_init('https://api.github.com/repos/' . $config['repo'] . $path);
    $headers = [
        'Accept: application/vnd.github+json',
        'Authorization: Bearer ' . $config['token'],
        'X-GitHub-Api-Version: 2022-11-28',
        'User-Agent: ai-bench-admin',
    ];
    if ($body !== null) {
        $headers[] = 'Content-Type: application/json';
        curl_setopt($handle, CURLOPT_POSTFIELDS, json_encode($body));
    }
    curl_setopt_array($handle, [
        CURLOPT_CUSTOMREQUEST  => $method,
        CURLOPT_HTTPHEADER     => $headers,
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_TIMEOUT        => 20,
    ]);
    $raw = curl_exec($handle);
    if ($raw === false) {
        $error = curl_error($handle);
        curl_close($handle);
        fail(502, 'Could not reach GitHub: ' . $error);
    }
    $status = (int) curl_getinfo($handle, CURLINFO_HTTP_CODE);
    curl_close($handle);
    return [$status, json_decode((string) $raw, true) ?: []];
}

/**
 * Where the page should read its data, derived rather than configured.
 *
 * Both files come from raw.githubusercontent, not from the published site. The
 * site would work for llm.json, but only under its custom domain: the
 * dgrieser.github.io form 301s to openbench.david-grieser.de, and a
 * cross-origin redirect carries no CORS headers, so a derived github.io URL
 * fails in the browser. llm.html has the same note at its DATA_URLS.
 *
 * Reading both from raw means the repo name is the only thing configured, and
 * the page sees main exactly as the last run left it rather than whatever the
 * Pages build has caught up with.
 */
function data_base(array $config): string
{
    return 'https://raw.githubusercontent.com/' . $config['repo'] . '/' . REF;
}

/**
 * What the step that pushes a run's answers concluded, if that run has one.
 *
 * The run's conclusion cannot answer this. `Fail if a step of update-all
 * failed` runs last and reds a run whose answers were applied, committed and
 * pushed minutes earlier, while a batch answer.py refused fails a run that
 * wrote nothing at all. Only the step separates the two: it succeeds once the
 * answers are on main, is skipped after a refused batch, and fails when the push
 * did not get through. The page has to know which happened: re-sending an answer that did land is refused as a
 * question nothing asked, and a batch is all or nothing, so one duplicate
 * costs the whole next sitting.
 *
 * `conclusion` is null when this run carried no answers -- a scheduled refresh,
 * or one whose input was empty -- which is not the same as a failure and is
 * reported as its own case.
 */
function answer_step(array $config, string $run): array
{
    [$status, $body] = github($config, 'GET', '/actions/runs/' . $run . '/jobs?per_page=30');
    if ($status >= 400) {
        fail($status, $body['message'] ?? 'GitHub rejected the request.');
    }
    foreach ($body['jobs'] ?? [] as $job) {
        foreach ($job['steps'] ?? [] as $step) {
            if (($step['name'] ?? '') === ANSWER_STEP) {
                return ['step' => ANSWER_STEP, 'conclusion' => $step['conclusion']];
            }
        }
    }
    return ['step' => ANSWER_STEP, 'conclusion' => null];
}

/**
 * The fetchers a run could not read, from its own annotations.
 *
 * A broken fetcher no longer reds the run: the workflow records it as a
 * `::warning` titled "Fetcher failed: <source>" and carries on, so a green run
 * may still have skipped a source. These are what say which.
 *
 * Annotations belong to check runs, and a job's id is its check run's id, so
 * this is one jobs read plus one annotations read per job -- the workflow has
 * one. Reading them needs Checks: read on the token as well as Actions; a token
 * without it gets `warnings: null` and GitHub's reason, and the page says
 * "unavailable" rather than "none", which would be a lie.
 */
function run_warnings(array $config, string $run): array
{
    [$status, $body] = github($config, 'GET', '/actions/runs/' . $run . '/jobs?per_page=30');
    if ($status >= 400) {
        return ['warnings' => null, 'reason' => $body['message'] ?? "HTTP $status"];
    }
    $warnings = [];
    foreach ($body['jobs'] ?? [] as $job) {
        if (empty($job['id'])) {
            continue;
        }
        [$status, $annotations] = github(
            $config,
            'GET',
            '/check-runs/' . $job['id'] . '/annotations?per_page=100'
        );
        if ($status >= 400) {
            $reason = $annotations['message'] ?? "HTTP $status";
            if ($status === 403 || $status === 404) {
                $reason .= ' -- the token needs Checks: read to list a run\'s warnings; see _admin/README.md.';
            }
            return ['warnings' => null, 'reason' => $reason];
        }
        foreach ($annotations as $annotation) {
            if (!is_array($annotation) || ($annotation['annotation_level'] ?? '') !== 'warning') {
                continue;
            }
            $title = (string) ($annotation['title'] ?? '');
            if (!str_starts_with($title, WARNING_TITLE . ':')) {
                continue;
            }
            $warnings[] = [
                'source'  => trim(substr($title, strlen(WARNING_TITLE) + 1)),
                'message' => (string) ($annotation['message'] ?? ''),
            ];
        }
    }
    return ['warnings' => $warnings];
}

function recent_runs(array $config): array
{
    [$status, $body] = github(
        $config,
        'GET',
        '/actions/workflows/' . WORKFLOW . '/runs?per_page=8'
    );
    if ($status >= 400) {
        fail($status, $body['message'] ?? 'GitHub rejected the request.');
    }
    return array_map(static fn(array $run): array => [
        'id'         => $run['id'],
        'name'       => $run['display_title'] ?? $run['name'],
        'status'     => $run['status'],
        'conclusion' => $run['conclusion'],
        'event'      => $run['event'],
        'created_at' => $run['created_at'],
        'url'        => $run['html_url'],
    ], $body['workflow_runs'] ?? []);
}

// --------------------------------------------------------------------------

$config = config();
$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';

if ($method === 'GET') {
    // Asked for once per dispatched batch, when its run finishes. Digits only:
    // the value is pasted into a GitHub path.
    $answered = (string) ($_GET['answered'] ?? '');
    if ($answered !== '') {
        if (preg_match('/^[0-9]{1,20}$/', $answered) !== 1) {
            fail(400, 'answered must be a run id.');
        }
        ok(['api' => API_VERSION] + answer_step($config, $answered));
    }
    // Asked for once per finished run the page lists. Digits only, as above.
    $warned = (string) ($_GET['warnings'] ?? '');
    if ($warned !== '') {
        if (preg_match('/^[0-9]{1,20}$/', $warned) !== 1) {
            fail(400, 'warnings must be a run id.');
        }
        ok(['api' => API_VERSION, 'run' => (int) $warned] + run_warnings($config, $warned));
    }
    ok([
        'api'  => API_VERSION,
        'repo' => $config['repo'],
        'ref'  => REF,
        'raw'  => data_base($config),
        // Whether ?answered=<run id> can be served. A page against an older
        // endpoint keeps every answered card locked rather than guessing from
        // the run's conclusion, which is the safe half of the choice.
        'steps' => true,
        // Whether a bare {"refresh": true} can be dispatched. Announced rather
        // than required, like `steps`: a page against an older endpoint hides
        // the button instead of offering one that 400s.
        'refresh' => true,
        // Whether ?warnings=<run id> can be served: the fetchers a run could
        // not read. Announced like the two above, so an older endpoint costs
        // the Runs tab its warnings and nothing else.
        'warnings' => true,
        // Whether {"quick": true} is understood: the workflow's `quick` input,
        // which re-collects the mapping queue without refreshing a score.
        // Announced like the rest, so an older endpoint costs the page its
        // Quick option rather than a batch that 400s.
        'quick' => true,
        'runs' => recent_runs($config),
    ]);
}

if ($method !== 'POST') {
    fail(405, 'Only GET and POST.');
}

// A browser attaches the host's auth credentials to any cross-site request it
// makes, so a hostile page could otherwise post here on your behalf. Requiring
// a JSON content type and a custom header forces a preflight, which a simple
// cross-site form cannot produce.
if (!str_starts_with($_SERVER['CONTENT_TYPE'] ?? '', 'application/json')) {
    fail(415, 'Send application/json.');
}
if (empty($_SERVER[GUARD_HEADER])) {
    fail(400, 'Missing the X-AI-Bench-Admin header.');
}

$raw = file_get_contents('php://input') ?: '';
if (strlen($raw) > MAX_BODY) {
    fail(413, 'That batch is too large; send it in smaller pieces.');
}
$request = json_decode($raw, true);
if (!is_array($request)) {
    fail(400, 'Expected a JSON object.');
}

/* A refresh dispatched by hand: no answers, nothing to validate, and the same
 * run the cron would have made three hours later. Kept as its own flag rather
 * than inferred from an empty `answers`, so a page bug that drops a batch on
 * the floor is refused as "no answers to send" instead of quietly refreshing
 * and reporting success. The two are exclusive for the same reason. */
$refresh = !empty($request['refresh']);
/* The light run: the answers (if any), then only the mapping updaters. A bare
 * {"quick": true} is a refresh of the queue alone, so it is a refresh here. */
$quick = !empty($request['quick']);
if ($quick && empty($request['answers'])) {
    $refresh = true;
}
$answers = [];

if ($refresh) {
    if (!empty($request['answers'])) {
        fail(400, 'A refresh carries no answers; send one or the other.');
    }
} else {
    if (!isset($request['answers']) || !is_array($request['answers'])) {
        fail(400, 'Expected {"answers": [...]} or {"refresh": true}.');
    }
    $answers = array_values($request['answers']);
    if ($answers === []) {
        fail(400, 'No answers to send.');
    }
    // Enforced here as well as in the page, because the page is not the
    // boundary -- and again in answer.py, which is the one that actually counts.
    $size = strlen(json_encode($answers, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE));
    if ($size > MAX_ANSWER_BYTES) {
        fail(413, "That batch is $size bytes; at most " . MAX_ANSWER_BYTES . ' per batch.');
    }
}

// The workflow's concurrency group holds one run plus one queued; a third
// arrival cancels the queued one, silently, before it does any work. Refusing
// while one is already waiting is what stops a second batch evicting the first
// -- and, for a hand-asked refresh, what stops an idle click doing it.
foreach (recent_runs($config) as $run) {
    if ($run['status'] === 'queued') {
        fail(409, $refresh
            ? 'A run is already queued; there is nothing a refresh would add.'
            : 'A run is already queued; wait for it to start, then send this batch.');
    }
}

// Empty for a refresh: the workflow's own default, which is what the cron and
// the merge paths pass. `skip_refresh` has to stay false there or the run would
// apply no answers and skip the refresh too, doing nothing at all.
$payload = $refresh
    ? ''
    : json_encode($answers, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
[$status, $body] = github($config, 'POST', '/actions/workflows/' . WORKFLOW . '/dispatches', [
    'ref'    => REF,
    'inputs' => [
        'answers'      => $payload,
        // quick and skip_refresh are exclusive in the workflow; quick wins,
        // since it is the one that still republishes the queue.
        'skip_refresh' => (!$refresh && !empty($request['skip_refresh']) && !$quick) ? 'true' : 'false',
        'quick'        => $quick ? 'true' : 'false',
    ],
]);
if ($status >= 400) {
    fail($status, $body['message'] ?? 'GitHub rejected the dispatch.');
}

ok(['dispatched' => count($answers), 'refresh' => $refresh, 'quick' => $quick]);
