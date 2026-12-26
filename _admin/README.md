# The admin page

Answer the pipeline's queued questions from a browser instead of a pull request.

Every unrecognised source name and every newly released model used to cost a
round trip: the daily run queues the question, `propose.py` opens a proposal PR,
and you open GitHub, read a diff, click a suggestion and merge — for what is
usually one word. This page is the short way round. It renders the same queue,
you tap an answer, and a workflow run applies it and pushes to `main`.

## Why it is not on the public site

GitHub Pages runs Jekyll here (there is no `.nojekyll`), and Jekyll does not copy
`_`-prefixed paths into the built site. That is already why `_matching.py` and
its siblings are not served. So `_admin/` and `_pending/` are *structurally*
unpublishable rather than merely unlinked:

```
$ curl -o /dev/null -w '%{http_code}\n' https://openbench.david-grieser.de/_matching.py
404
```

If a `.nojekyll` file is ever added to this repository, both directories become
publicly readable. Nothing secret lives in them — the token is not here — but the
page would be reachable by anyone. `test_answers.py` asserts the file does not
exist.

## How it fits together

```
browser  ──asks────►  api.php     "which repo, and where do I read?"
         ◄──────────  { repo, ref, raw, runs }

browser  ──reads───►  <raw>/llm.json
                      <raw>/_pending/pending.json
                      <raw>/_log/mappings.json
              raw.githubusercontent sends Access-Control-Allow-Origin: *,
              so reads need no token

browser  ──writes──►  api.php  ──►  workflow_dispatch: update-benchmarks.yml
                                         │
                                    ./answer.py -w   validates every record
                                    ./push-main      to main, with the deploy key
                                    ./update-all     scores the new mappings
```

The page holds no credential. `api.php` holds one, and it can do exactly two
things: queue this one workflow, and read its runs -- including the
`Fetcher failed: …` warnings each run annotates.

**Reads are pinned to a commit.** `raw.githubusercontent.com` caches a branch
URL for five minutes and ignores query strings, so a read right after a run
pushed used to get the file from before the push -- which is how a quick run's
new questions looked missing until the next run. The page now asks GitHub's
public API for main's newest commit (no token; 60 requests an hour per address)
and reads every file at that commit's URL, which is never stale. The header
shows the commit it read (`dgrieser/ai-bench @1d2a6b3`). If the API cannot be
reached, it falls back to the branch URL as before.

## There is no URL to configure

The page has no domain in it. It asks `api.php` where to read, and `api.php`
derives that from the single `repo` in its config — so the repository name is the
only thing set anywhere, and the two cannot drift apart. The repo it resolved is
printed in the page header, so it is obvious which one a batch is about to go to.

Both files are read from `raw.githubusercontent.com`, not from the published
site, and that is deliberate. The site does serve `llm.json`, but only under its
custom domain: `https://dgrieser.github.io/ai-bench/llm.json` answers **301** to
`https://openbench.david-grieser.de/llm.json`, and a cross-origin redirect
carries no CORS headers, so a derived `github.io` URL fails in the browser.
`llm.html` has the same note at its `DATA_URLS`. Reading from raw also means the
page sees `main` as the last run left it rather than whatever the Pages build has
caught up with — which is what you want from an admin tool.

Changing the Pages custom domain therefore needs no change here. Pointing the
page at a fork or a different repository is one line in the config outside the
docroot.

## Deploying

### What actually goes on the host

Three files, and only three:

| | |
| --- | --- |
| `index.html` | the page |
| `api.php` | the dispatch endpoint |
| `.htaccess` | the gate in front of both |

Everything else here is for you, not for a web server: `config.example.php` is
a template whose real copy belongs *outside* the docroot, and `README.md` and
`deploy` are documentation and tooling.

`./deploy` copies exactly that allowlist — dry run by default, `--go` to
commit — and uses `rsync` or falls back to `scp`:

```sh
./_admin/deploy you@your-host:/path/to/docroot/admin/         # see what it would do
./_admin/deploy you@your-host:/path/to/docroot/admin/ --go    # copy
```

The page needs nothing else: no build step, no bundler, no fonts or scripts
from anywhere. It reads `llm.json` and the queue straight from GitHub.

**Send `index.html` and `api.php` together.** They share a contract — the page
asks the endpoint which repository to read — and `api.php` reports a version so
a half-updated pair says so. If the page reports that `api.php` is older than
it is, re-run `./deploy`; uploading only the page is what causes it.

### Then, outside the docroot

Create the config:

```sh
cp _admin/config.example.php /path/outside/docroot/ai-bench-admin-config.php
$EDITOR /path/outside/docroot/ai-bench-admin-config.php   # paste the token
```

`api.php` tries one level above `DOCUMENT_ROOT` first, then two and three levels
above itself, since hosts disagree about the shape above the docroot. Set
`AI_BENCH_ADMIN_CONFIG` if yours sits somewhere else. When it finds nothing it
logs every path it tried and returns a 500 — it never falls back to a default.

Keep it above the docroot rather than beside `api.php`. If PHP ever stops
running — a bad `.htaccess`, a module falling over — a file inside the docroot is
served as plain text, and that file holds the token.

Finally, point `.htaccess` at an `.htpasswd`:

```sh
htpasswd -B -c /path/outside/docroot/.htpasswd you
$EDITOR /path/to/docroot/admin/.htaccess   # set AuthUserFile
```

Authentication is the web server's job. Nothing in the PHP tries to do it again,
so if the `.htaccess` is wrong the endpoint is open — check it before you rely on
it:

```sh
curl -si https://your-host/admin/api.php | head -1    # expect 401
```

## The token

A **fine-grained** personal access token:

| | |
| --- | --- |
| Repository access | only `dgrieser/ai-bench` |
| Permissions | **Actions → Read and write**, **Checks → Read**, nothing else |

That scope is the point, not an inconvenience. A `Contents: write` token would
bypass the branch ruleset outright — the repository owner is on its bypass list —
which would turn an internet-facing endpoint into arbitrary-write-to-`main`. With
Actions alone, the worst anyone who gets past the host's auth can do is queue a
workflow whose every record `answer.py` then validates on the runner.

**Checks → Read** is only for the Runs tab's fetcher warnings: a broken fetcher
no longer fails the run, it annotates it, and annotations belong to check runs.
It is read-only and adds nothing an attacker could write with. A token without
it still works for everything else; the Runs tab then says the warnings cannot
be shown, and why, rather than showing none.

Fine-grained tokens expire within a year, and the failure is opaque. `api.php`
passes GitHub's own `message` through, so when dispatches start failing the page
tells you why.

## Using it

- **Queue** — one card per unanswered source name. Candidates come from
  `_matching.grade()`, best first, each labelled with why it matched; an exact
  match is outlined in green. `__unmappable__` declines the name. The search box
  falls back to the full list — of models, of benchmark keys, or, for the
  "which AA slug is this model" question, of Artificial Analysis' own slugs,
  read from `_aa/models.json`.
  **None of these** is the fourth answer, for a name that is none of the
  candidates and not unmappable either — `minimax-m3-1-flash-preview` offered
  `minimax-m3` and `minimax-m2-1`, and is neither. It rules the candidates shown
  out (a `candidates-skip` record) and writes no mapping, so the name stays
  unanswered. The queue then stops offering those candidates *for that name
  only* -- `minimax-m3` stays a candidate for every other name it matches --
  and a question with none left drops out of it, until the matcher finds a candidate nobody has
  ruled out; then it is asked again with only the new ones, and a *ruled out*
  chip says how many were rejected before. Rejections live in
  `rejected-candidates.json`, keyed by route and source name; the Artificial
  Analysis route keeps its own older file,
  `model-name-mapping-llm-to-artificialanalysis-ignored.json`, which its updater
  already honoured. Works with Full and Quick alike: after a Quick run the
  question is gone from the page (or back with new candidates) in a couple of
  minutes. From a terminal:

  ```sh
  echo '[{"kind": "candidates-skip", "route": "update_vals_mapping.py",
          "route_kind": "mapping", "subject": "x/model", "answer": ["glm-5"]}]' \
    | ./answer.py --stdin -w
  ```

  **None of the current ones** is the same answer over the whole list rather
  than the five shown: every model (or AA slug) known today is ruled out, so
  the name comes back only once something added later matches it. The record
  says `"answer": "__all_known__"` and the runner expands it against its own
  list, so the batch stays small and the page's copy of the list does not have
  to be current.

  **Hide until reported elsewhere** is for a name only one board lists and
  that is not worth deciding yet -- OpenRouter's `google/lyria-4`, which no
  tracked model is and which may or may not ever matter. It sends a
  `question-hide` record: the runner files the name in
  `hidden-questions.json` together with every *similar* name the other
  sources report at that moment, writes no mapping, and the queue leaves the
  question out. The first time any *other* source reports the same or a
  similar name that was not filed -- a board's updater queuing it, a mapping
  file holding it, Artificial Analysis listing it as a new release -- the
  question is back by itself, with a *back* chip naming who reported what.
  Hide it again and that name is filed too, so it stays away until the next
  one. "Similar" is the same rule that pairs a board name with a new release
  (compared on the last `/` segment: the same name without separators, or one
  name's words a run inside the other's), and the hidden question's own
  source never counts. Only for board names answered with a model: Artificial
  Analysis questions (a new release, or which AA slug a model is) and
  benchmark labels do not get the button. Mapping the name later takes it off
  the list. See `_hidden.py`. From a terminal:

  ```sh
  echo '[{"kind": "question-hide", "route": "update_openrouter_mapping.py",
          "route_kind": "mapping", "subject": "google/lyria-4"}]' \
    | ./answer.py --stdin -w
  ```

  **Source ↗** on every Queue card opens where the name was read,
  in a new tab. The asking script records it with the question (`source_url` in
  `_pending/pending.json`, see `_source_pages.py`): the model's own page where
  the source has one (OpenRouter, Spheron, llm-stats, an AA model, an llm.json
  entry's card for the AA question, the Hugging Face card a benchmark label was
  read off), otherwise the exact board it was listed on -- the Terminal-Bench
  version, the Vals or evals.report benchmark, the SWE Atlas track. A question
  queued before that has no `source_url`; for it the page falls back to one
  entry per source in `SOURCE_PAGES`, and `test_answers.py` fails when a route
  in `propose.ROUTES` has none.

  **New model…** is the answer for a release a board lists before Artificial
  Analysis does -- Vals listing `stepfun/step-5-preview` with nothing in
  `llm.json` to map it to. It opens the *Add a model* form inside the card,
  with the name guessed from the source's (`step-5-preview`) and the creator
  filled in when the source's org names exactly one creator the site knows.
  Edit anything, and the card sends two records: a `model-create` and the
  mapping onto it. `answer.py` accepts a mapping onto a model the same batch
  creates (and nothing else new), and applies creates first, so the order
  does not matter; if the create is refused, the batch is. Picking any other
  answer, or typing in the search box, closes the form. Once a model is being
  added, every other Queue card's search box offers it too, so a second board
  listing the same release maps onto it rather than creating it twice.

  **New on Artificial Analysis** heads the Queue: every release AA lists that
  `llm.json` does not carry (`check_new.py`'s questions -- there is no New
  models tab any more, and an old `#new` link lands here). Each card has three
  answers whatever AA says about the weights, with AA's verdict outlined as
  the suggestion:

  | | record |
  | --- | --- |
  | *Add as open model* | `model-add` (with `"open_weights": true` for a release AA calls closed -- its weights are often only days away) |
  | *Add as reference* | `reference-add`, the Reference tab's record: the slug on `reference-models.json` and the entry behind it |
  | *Ignore it* | `new-model` `__ignored__`: the slug is never offered again |

  *Add all* follows AA's verdict (open releases as open rows, closed ones as
  reference models); *Ignore all* and *Reset* do what they say.

  **Adding a release and mapping the boards that list it is one sitting.**
  `ling-3.2-air` new on AA and `inclusionai/ling-3.2-air` queued from Vals:
  the release's card lists the queued board names that read like it
  (*the same name*, *this name with more to it*, *a shorter form*), and
  ticking one maps it onto the release in the same batch. The other way
  round works too: a board's card offers the release as an answer, tagged
  *new on AA*, and it is in that card's search box -- picking it answers the
  release's card with the suggested add if nothing else is chosen there.
  Taking the add back (*Ignore it*, *Reset*) takes the mappings onto it with
  it. `answer.py` accepts a mapping onto a model the same batch adds -- a
  `model-create`, a `model-add` or a `reference-add` -- and applies the adds
  first, so the pair lands in one run; if the add is refused, so is the batch.
- **Updates** — what changed, day by day: models added, scores that arrived or
  moved (from `llm.json`'s `date_added` and `scores_history`, the same data the
  site's Recently Added panel reads), and every mapping written, with **who**
  wrote it. That last part comes from `_log/mappings.json`, which the workflow
  appends to just before each commit (`mapping_log.py record`; see
  `_mapping_log.py`):

  | label | meaning |
  | --- | --- |
  | *you* | an explicit mapping answer sent from this page |
  | *automatic* | a write the pipeline made on its own: a mapping `add.py` re-pointed at a model the batch just added, a rename carried through every file, anything a refresh wrote |
  | *proposal PR* | a merged proposal pull request |
  | *commit* | any other commit, including merged code PRs |

  Filter by kind (models, scores, mappings, only yours, only automatic), by
  window (7 / 30 days / all) and by name. Tapping a model opens it on the
  Models tab. History before the log existed was seeded once from git
  (`./mapping_log.py backfill -w`); an admin batch's commit cannot be split
  into what was asked and what followed from it after the fact, so those
  entries are all *you* and marked as inferred.
- **Cleanup** — maintenance the pipeline cannot finish by itself. Its first
  section, **Released previews**, lists preview entries whose model has since been released, and
  everything cleaning one up takes. The usual way a release lands here is that
  its boards are mapped onto the existing preview entry (`tencent/hy4` onto
  `hy4-preview`), so the entry keeps the preview's scores until the release is
  measured. What nothing does by itself is the rest: the name and the model
  card URL still say *preview*, and whether a release's number replaces a
  preview's is decided by the source's rung in `_precedence.py`, not by which
  is newer. Two cases in particular never resolve: a **fill-only** source (the
  Hugging Face cards, llm-stats) never replaces a number credited to another of
  its own pages, so the preview card's SWE-bench Pro beats the release card's
  for good; and a board that maps *both* its preview and its release row onto
  the entry hands `keep_best_row` two rows, so the stored number may be either.

  `_preview_cleanup.py` finds them -- a name or URL with the word *preview* in
  it, any spelling a source uses, down to `-prev` and Spheron's truncated
  `-Previe` (a false positive costs one *Check it off*) -- and
  the workflow publishes the report to `_pending/previews.json` on every run,
  and again right after a batch of answers. A card is listed as released on
  evidence it prints: Artificial Analysis naming the mapped slug without
  *preview* (its release date is then the line between preview and release
  scores), a board mapping a name without it, a queued name offering the
  entry. The rest are folded under *no sign of a release yet*.

  A source naming only the repo the entry's URL already points at is not
  evidence: ERNIE 5.5 Flash's preview is API-only, the entry points at the
  base checkpoint Baidu did publish, and Spheron listing
  `baidu/ERNIE-5.5-Flash-Base` says nothing about a release. It is shown as a
  hint, not counted. Where the release cannot be told from a name at all, a
  card's **looks released when** box sets a **release rule**: the Hugging Face
  repo the case waits for, as conditions on its id that must all hold --
  *starts with*, *ends with*, *contains*, *is exactly* or a regex, each one
  negatable, matched case-insensitively (a pasted `https://huggingface.co/`
  prefix is dropped). For ERNIE: starts with `baidu/ERNIE-5.5-Flash`, *not*
  contains `Base` (Baidu also publishes `...-Flash-Base-BF16`, so "does not end
  with -Base" would fire at once). *Check against Hugging Face now* shows which
  of the owner's repos match today. Rules live in `preview-cleanup-rules.json`,
  are sent as `preview-watch` records, and choosing *Default* again drops one.
  With a rule, only a matching repo of the owner counts (the URL the entry has
  is never one); every other signal is a hint. `preview_cleanup.py --hub` asks
  the Hub on each run -- the owner's 100 newest repos and a search for the
  rule's longest literal, only for cases with a rule -- and a failed lookup
  carries the last answer over. Regexes that nest quantifiers, refer back or
  look around are refused, so a rule cannot make a run backtrack for ever. The
  tab's badge counts only the cases that look released.

  Each card holds every decision, pre-set to a suggestion:

  | | choices | suggested |
  | --- | --- | --- |
  | **rename** | keep, the name without *preview*, the AA slug it is mapped to, any slug | the first free one; a name already taken is shown, greyed |
  | **url** | any URL; a Hugging Face repo is checked against the Hub as typed | the URL without *preview* |
  | **each score** | *keep*, *re-credit* to the release's page, *clear* | re-credit a preview-card / preview-page number from a fill-only source, keep the rest |
  | **each mapping onto the entry** | *keep*, *park* (`__unmappable__`) | park a preview name the same file also maps the release beside |
  | **queued names** offering the entry | map it onto the entry | -- |

  A score row says what it was read off (*preview*: credited to a preview page
  or read before the release date; *preview or release*: its board maps both;
  *release*), which rung its source is on, and what that means for the release
  replacing it. The release's own scores are folded away: nothing to do.
  *Re-credit* keeps the number and its date and changes only the page, so the
  release's page, read later, counts as the score's own and may replace it;
  `_history.py` corrects the history entry in place, since the number did not
  change. A score credited to the model's own card follows the url field. A
  mapping only the preview is listed under is kept by default: parking it
  would freeze the score, and the Queue asks about the release's name when
  that board lists it.

  **Clean up with these decisions** puts one `preview-cleanup` record in the
  batch, and every later change to the card rewrites it. `answer.py` applies it
  whole: parks first, then the score and URL changes, then the rename (which
  carries every mapping, the AA mapping and the history with it), and records
  the result in `preview-cleanup-done.json`, so a cleanup that kept the name is
  not offered again. It is applied after every mapping in the same batch, so a
  queued name mapped onto the preview entry from the card is carried by the
  rename. Each decision names what it expects to find -- a score's value, a
  mapping pointing at the entry -- and a batch built against an older read is
  refused rather than applied to something else.

  **Check it off** is for a misdetection, or a case already cleaned up by hand:
  a `preview-cleanup` record with `"action": "dismiss"`, which writes only
  `preview-cleanup-done.json`. Checked-off and cleaned-up cases are listed at
  the foot of the tab, each with **Bring it back** (`"action": "restore"`).
  From a terminal:

  ```sh
  ./preview_cleanup.py                       # the report, readable
  echo '[{"kind": "preview-cleanup", "name": "step-5-preview", "action": "dismiss"}]' \
    | ./answer.py --stdin --no-queue-check -w
  ```
- **Models** — at the top, folded, is **Add a model**, for a release nothing
  on the Queue offers: one Artificial Analysis does not track, or one it does
  that is past `check_new.py`'s 30-day window or was dismissed once. Name it
  and fill in as much as you know; `add.py` fills the rest from AA when it
  happens to know the name, and leaves it blank when it does not. The name box
  offers every AA slug the site does not carry and, after them, the Hugging
  Face repos for what is typed (`ling 3.2 air`, or the slug `ling-3-2-air`,
  retried as `ling-3.2` when that finds nothing), originals before quants and
  fine-tunes, one already tracked marked so. Picking a repo writes the slug
  it reads as (`inclusionAI/Ling-3.2-Air` → `ling-3-2-air`, dots as dashes
  the way AA spells its slugs), the repo as the model's url, and the creator
  when the repo's org names exactly one the site knows. The name is checked as you
  type — it has to be a slug, and it says whether AA already publishes one
  exactly like it, which decides whether scores arrive by themselves (see *A
  hand-added model and AA* below). For an AA slug, **carry it as a reference
  model** sends a `reference-add` instead of a `model-create` (the details are
  then not sent: a reference entry is filled from AA). A release the Queue is
  asking about is answered there instead -- the form says so and links to it.
  **+ Add another model** adds a second card, and a third: a family released
  together is one batch and one run. Only the name is required; the other
  fields fold away.

  The **url** field searches Hugging Face as well as taking a URL: type part of
  a name (`step 3.5`, `glm-5`) and it lists matching repos, original releases
  first by likes and quants and fine-tunes after them; picking one writes
  `https://huggingface.co/<repo>`. A URL typed or pasted is left alone, and a
  bare `org/repo` becomes its URL when the field is left. The search goes from
  the browser straight to the Hub's public API (it answers any origin, no
  token), so `api.php` is not involved. The Models tab's url field does the
  same.

  Below that, every model in `llm.json`, each folded to its name, creator, date
  added and how many of the non-derived columns it has a score for. Sort by
  *least scored first* (the default; ties go to the newest) or *last added
  first*. One box filters by model or provider: its suggestions list every
  provider (with its model count) ahead of the model names, and a provider's
  exact name shows that provider's models only. The tab's badge counts the
  models with fewer than five scores more than 14 days after they were added —
  the ones the boards have passed over — less those a delete is already drafted
  or in flight for; their *added* chip is amber. Every card with fewer than
  five scores carries a delete button on its fold (the same confirm and the
  same record as **Delete this model** below, without unfolding), which turns
  into an undo once drafted. A card's form is only built
  when it is unfolded. Unfolded, it lists **every** non-derived column, the
  missing ones included (dashed, with `missing` in the box): type into an empty
  one to add a score, change a filled one to correct it, clear it to remove it.
  Only boxes that differ from `llm.json` are sent, and *Undo* puts one back.

  Edit every field `add.py` asks for — `params`, `context`, `url`,
  `creator`, `creator url`, `date added` — and any non-derived score. The two
  sets are the same on purpose: nothing is enterable once and then frozen.
  (`vram` is not among them; Spheron writes it, and a hand-typed figure would be
  recomputed away.)

  `params`, `context` and `creator` offer what `llm.json` already holds — the
  sizes and creator names in use, sorted by what they measure rather than
  alphabetically, so `1m` follows `512k`. They stay free text: a creator or a
  size the site has never seen still has to be typeable. Naming a creator it
  does know fills in **creator url** as well, with the page most of that
  creator's models point at — nine creators in `llm.json` currently have two
  spellings of theirs, which is what this stops growing. A URL typed by hand is
  never overwritten. The same three lists back **Add a model** at the top of the tab.

  Adding a score also asks when it was read and what page it was read from: the
  date defaults to today (yours, not the runner's — the run can start on the
  other side of midnight) and the page to nothing, which is what a hand edit has
  always meant. Naming one is not cosmetic. `_precedence.source_rank()` reads an
  unattributed score as hand-entered, the weakest rung, so any scraper replaces
  it; crediting the leaderboard it actually came from moves it onto that page's
  rung, where only that page or a better one may. One date and one page cover
  every score in the card, which is how a sitting goes — a second leaderboard is
  a second batch.

  Under each score is what `llm.json` already records of it — the last three
  entries of its `scores_history`, newest first, each saying what that write
  did: `2026-09-15 · 51.6 · was 69`. The number typed above becomes the next
  entry in that list, so what it replaces is legible without opening the site in
  another tab. It is a readout, not a field: the history is written by the
  runner, from the scores, and no part of it is sent with the answer. An entry
  dated before the file's `history_since` reads *first recorded* rather than
  *added* — the index kept no history then, so all that is known about it is the
  day the score was last written.

  At the foot of the card is **artificial analysis**, which says whether AA
  publishes this exact slug and, when it does not, offers the slugs that look
  like it. Picking one is a *rename*, not a mapping — see below. A rename is
  sent on its own: one record per model per run, so the fields above grey out
  while one is drafted.

  Below that, **Delete this model** (after a confirm) sends a `model-delete`:
  the entry leaves `llm.json` with its scores and their history, the derived
  indexes are re-ranked without it, and its slug goes into
  `check_new-dismissed.json` so `check_new.py` does not offer it again (a
  pending line about it in `check_new-decisions.json` is cleared). Mapping files
  are left alone: a source name mapped onto the slug matches nothing until the
  model is added back. It replaces any edit or rename drafted on the card, and
  *Keep it* takes it back. For a reference model the same button sends the
  Reference tab's *Stop carrying it* instead (a `reference-remove`, which
  removes the slug and the entry together), since `answer.py` refuses a
  `model-delete` for one; the last reference model has no Delete.
  At the top of the card is **not this**: the model's hints for whoever maps a
  name onto it, one per line ("Muse Spark (the closed API model)", "the -fp8
  quant"). They are stored as `excludes` on the model's entry in `llm.json`,
  the model-side twin of a column's "Not this" list, and the Queue shows them
  under the model wherever it is offered as a candidate, with an **edit** link
  back to this card. Sent as a `model-hints` record (with `if_previous`, the
  hints the page showed); it may share a batch with an edit of the model, not
  with its rename or delete. The score list below the fields is folded, and
  unfolds by itself while the draft changes a score.

  **Mappings**, folded under the delete block, is every name a source publishes
  that feeds this model -- from every fetcher's mapping file, grouped by source
  -- with the columns each source supplies to it now (read off the page each
  score is credited to; a model card's scores and hand-cited pages are listed
  last, under *no mapping*). It is read from `_pending/mappings.json`, which
  `./mapping_index.py --publish` writes on every run and again right after a
  batch of answers (see `_mapping_index.py`). Each line can be **kept**,
  **moved** onto another model, **parked** (`__unmappable__`) or **removed**,
  which takes the line out so the queue asks about the name again. For the
  Artificial Analysis file, keyed by the model, the choice is the slug. Names
  parked on a sentinel that look like the model -- the ones a preview cleanup
  parks -- are listed too, with *Map onto …*: that is the way back from a
  cleanup, which **Bring it back** on the Cleanup tab is not (it only lists
  the case again). **Add a mapping** maps any name onto the model: one already
  in the file moves here from wherever it pointed, one that is not becomes a
  new line, and a name the Queue is asking about is answered there instead.

  Each change is a `mapping-edit` record. It answers no queued question, so it
  is held to everything else a queue answer is: the route from
  `propose.ROUTES` (model routes and the AA route only), the answer from the
  route's own list, `if_previous` against the file, and the matcher's exact
  tier -- a name normalizing to exactly one model's name cannot go to another,
  since `test_propose.py` would fail on it. The page checks that last rule as
  you type and refuses the move rather than sinking the batch.

  The **"not this model"** hints -- the candidates a *None of these* ruled out
  for a name (`rejected-candidates.json`, and the AA route's ignore file) --
  are listed where they rule this model out, with *Offer again*, and **Rule
  this model out for a name** adds one. Both are a `rejection-edit` record:
  one per name, carrying what each card added and took off. A benchmark's own
  "Not this" list (`excludes`), shown on the Queue's benchmark questions, is
  edited on the Benchmarks tab; the **edit** link beside it on a Queue card
  opens that column there. From a terminal:

  ```sh
  ./mapping_index.py --model hy4             # what feeds one model
  echo '[{"kind": "mapping-edit", "route": "update_vals_mapping.py", "route_kind": "*",
          "subject": "tencent/hy4-preview", "answer": "hy4",
          "if_previous": ["__unmappable__"]}]' | ./answer.py --stdin -w
  echo '[{"kind": "rejection-edit", "route": "update_openrouter_mapping.py", "route_kind": "*",
          "subject": "apodex/apodex-1.1-mini", "remove": ["gpt-6-1-sol"]}]' | ./answer.py --stdin -w
  ```

  Re-pointing a name does not move scores already stored: the next full run
  re-reads the source and writes them where the mapping now says.
- **Benchmarks** — the columns themselves: `llm.json`'s `benchmarks` object.
  Every column unfolds into a form for what a reader is shown about it — `name`,
  `short name`, `category` (the ones in use are offered), `description`,
  `settings` (one tag per line, the chips), `excludes` (one phrase per line) and
  `urls` (one per line) — plus, folded away, its scale: `decimals`, `range`,
  `round_to` and *lower is better*. Only the fields that differ are sent, as a
  `benchmark-edit` record. A derived index keeps its scale (it is
  `derive_indexes.py`'s), so only its words are editable; `derived` and
  `icon_svg` are not editable at all.

  **Add a benchmark** sends a `benchmark-create`: a key (`lowercase_words`, which
  becomes the column's id in every mapping file and its `edit.py` flag, so it
  cannot spell one of that script's own options and cannot be changed from here
  later) and every field a column must carry. It lands after the last column of
  its category unless *place* names another, and every model gets a `null`
  score for it beside its neighbours. A new column starts empty: no fetcher
  knows it. Scores for it can go in the same batch from the Models tab — the
  column is offered there as soon as the form is complete — and so can a
  mapping onto it from the Queue; `answer.py` applies the columns first.

  **Label mappings**, folded under each non-derived column, lists every label a
  source prints that is filed under it -- a Hugging Face card's heading
  (`huggingface-benchmark-name-mapping.json`) or an llm-stats benchmark id
  (`llmstats-benchmark-name-mapping.json`) -- each with pills for the model
  and score it delivers right now. A pill is shown only while that score is
  still the stored one: its page is the label route's (the model's card, or
  an llm-stats page), so a number Artificial Analysis or another board has
  replaced is not the label's any more and gets none. When several labels of
  one source feed the column, the card crawl the refresh cached says which
  label printed the stored number (a card printing it under two headings
  credits both, and one it no longer prints credits none); without a crawl
  the last published index decides, and failing that the pill is drawn under
  each candidate label, dashed and marked ≈. llm-stats' two-ids-one-column
  cases (OSWorld 2.0, Toolathlon) are always the last kind: its per-model
  scores are not cached. All of it is `received` in `_pending/mappings.json`.

  Each label is **kept**, **moved** to another column, **parked** or
  **removed** (the Queue asks about it again) -- or **flipped**, on a
  lower-is-better column, where a card may print the complement
  ("non-hallucination"): the line becomes `inverse:<column>`, marked
  *100 − value*, and the ingest stores 100 minus the printed number. The Queue
  tags such a target *detected* when the label's words or the cards' own
  numbers point to it, and a label that names the complement cannot be filed
  straight. **File a label under this
  column** adds or moves one -- the same `mapping-edit` record the Models tab
  sends, held to the same rules: the column must exist (or be created in the
  batch) and not be derived, and a label normalizing to exactly one column's
  key cannot be filed under another.

  **Column order** lists every column in `llm.json`'s order, which is the order
  the site lists them in (grouped by category, in the order each category first
  appears). Drag a row by its handle — the page scrolls near the edges, so a
  long move on a phone is one gesture — or nudge it with the arrows. It sends
  one `benchmark-order` record: the whole new `order` and, as `if_previous`,
  the order the page was showing, so a column added or moved since makes it
  stale rather than a silent clobber. It must name every column exactly once;
  only the `benchmarks` object is rewritten. `answer.py` applies it before any
  create in the same batch, so a new column lands after its anchor in the new
  order.

  `answer.py` holds both records to the rules `test_benchmark_settings.py`
  holds the file to (a tag is at most 30 characters and no sentence, an empty
  `excludes` is removed rather than stored), and refuses a `range` that a score
  already stored falls outside of. From a terminal:

  ```sh
  echo '[{"kind": "benchmark-edit", "key": "hle", "fields": {"short_name": "HLE"}}]' \
    | ./answer.py --stdin --no-queue-check -w
  ```
- **Weights** — every Queue card for a model name, and every new release,
  carries a **weights** chip: open (green), upcoming (amber: weights announced,
  not out yet) or closed (red), with where the verdict came from -- this
  source, the other sources pooled, or an override (see "Openness
  Classification" in the main README). Its select is the override: a
  `weights-override` record (`name`, `weights`: open / upcoming / closed or
  null to hand the name back to the sources, `if_previous`: the override the
  page showed). It lands in `weights-overrides.json` and beats every source on
  the next run. Upcoming or open takes back a name a run skipped as
  `__closed_weights__`; closed lets the runs skip a name nothing labels. A new
  release AA calls closed but that reads upcoming (or is overridden so) has
  **Add as open model** as its suggestion, and "Add all" follows the same
  status. Adding a closed release as open records it as upcoming. The
  Reference tab lists every override, and sets one for a name no card shows:

  ```sh
  echo '[{"kind": "weights-override", "name": "Some Model 2",
          "weights": "upcoming", "if_previous": null}]' | ./answer.py --stdin -w
  ```

- **Reference** — the closed frontier models the index carries as a yardstick for
  the open field, which is `reference-models.json` and nothing else: a list of
  Artificial Analysis slugs. *Carry another model* takes a slug AA publishes —
  the picker offers every one not already carried — and adds both halves at once,
  the list entry and the `llm.json` row behind it — as many as you like per batch:
pick or type one, it joins the batch, and the box empties for the next — because
a slug with no row is
  inert and nothing would ever fill one in. *Stop carrying it* drops both, for
  the same reason from the other end: a row left behind is a closed model with
  its flag cleared, which the table then shows as an open-weight one. Its
  scores go with it, and come back on the next refresh if the model is added
  again.

  *Rename* is the third thing, and it is the Models tab's `model-rename`: the
  same model under a new slug, which AA does do now and then. The name moves
  through `llm.json`, this list and every mapping file at once, and the scores
  stay — so it is for a slug that changed, where remove-then-add is for a model
  that did.

  **There is always at least one.** The last *Stop carrying it* greys out, and
  `answer.py` refuses a batch that would empty the list however it was built: an
  index with nothing to be measured against is the state these rows exist to
  end. Swapping the final model is still one sitting — queue its replacement and
  the removal is offered again, since the floor is about what the batch leaves
  behind rather than about each record.
- **Runs** — the last few runs of the workflow, and a button that asks for one.
  A run whose fetchers failed shows a count of warnings beside it and, under
  it, each source it could not read with the reason its fetcher gave. Such a
  run is still green: a dead scraper skips its own source and nothing else, so
  the warning is the only place it shows.
  **Run the refresh now** dispatches `update-benchmarks.yml` against `main`
  carrying no answers: the same run the schedule makes every three hours, which
  re-reads every source, commits the scores that moved, and republishes the
  queue this page answers. Worth having by hand, because a new score can be
  hours from the next cron and the queue is only ever re-collected by a run.

  It greys out with the reason written beside it. A queued run is one reason:
  the workflow's concurrency group holds one run plus one queued, and a third
  arrival cancels the queued one, so there is nothing a second refresh would
  add. So is **a batch of answers in flight**, which is the less obvious one — a
  batch is matched to its run by "the newest run created after the batch was
  sent", since the dispatch is answered before the run exists, so a refresh
  queued behind that batch would *become* the run the page reads the answer step
  off. It carries no answers, the step reports nothing, and the batch would
  settle as "cannot tell" while its real run was still going. The button waits.

The three round buttons in the header are the repository, the published index
(`openbench.david-grieser.de`) and the theme — the first two open in a new tab.
Nothing points the other way: the index does not link here, and should not. The
repository button is pointed at whatever `api.php` reports, which is the one
place the repository is named; it is hidden rather than guessed while the
endpoint has not answered.

The theme button cycles three states: follow the system, force light, force
dark. Same three values, same `theme` key, same round control as `llm.html`, so
the two pages behave identically — not the same stored *value*, though: this
page is served from a host of its own, and `localStorage` does not cross an
origin. A choice made here is a choice about this page.

The two resolve "system" differently, and have to. This page's stylesheet
carries a `prefers-color-scheme` block, so "system" is simply the absence of
`data-theme` and follows the OS with no JavaScript at all; `llm.html` hangs its
dark rules off `[data-theme="dark"]` alone, so it resolves the media query in
JavaScript and listens for it to change. Both set `data-theme-choice`, which is
what the icon is keyed off — under "system" the page may well be painted dark,
and showing the moon there would claim a setting nobody made.

The tab icon is the site's, inlined as base64 between this page's
`brand-icons` markers rather than linked: `.htaccess` serves nothing in this
directory but `index.html` and `api.php`, and the host has no copy of the icon
set to link to. `make_favicons.py` writes it — do not edit that block by hand.

Answers batch up and go in one dispatch, so a sitting is one commit. What caps
a batch is its size, not its count: the answers travel as one `workflow_dispatch`
input, which GitHub caps near 64 KB, so a batch may weigh at most 60 000 bytes
as compact JSON (`_answers.MAX_ANSWER_BYTES`). A mapping answer is a couple of
hundred bytes, so that is a few hundred of them; a benchmark-add carrying its
full description can be a few thousand. The page measures the batch as it is
built, the same bytes it will send. From three quarters full the action bar
names the room left ("12 answers ready to send, 46 KB of 60 KB — room for 14 KB
more", in amber) so it is known while there is still a choice about what belongs
in this sitting; past the cap it turns red and greys out **Send**, because
`api.php` and `answer.py` would both refuse the batch anyway — and the number is
theirs, not the page's. Keep a sitting to one batch: the workflow's concurrency
group holds one run and one queued, so a sitting split over two runs back to
back with a third behind it would evict its own successor.

A few things worth knowing:

**Reload after a run to confirm.** The run's summary is the record of what
landed, not its colour: `update-all` is `continue-on-error`, so one dead scraper
reds a run whose answers applied perfectly well. Reload and check the question
has left the queue.

**A queued run blocks a second batch.** The workflow's concurrency group holds
one run plus one queued, and a third arrival cancels the queued one silently.
`api.php` returns 409 rather than letting a second batch evict the first — wait
for the run to start, then send.

**An answered question can come back before the queue catches up.** Two ways
that happens. The run pushes the re-rendered queue seconds before it reports
completed, and `raw.githubusercontent` does not always serve that push straight
away — so the read that follows a run can return the queue as it was *before*
it, every question the run just answered listed again. And a run
dispatched by hand with `skip_refresh` does not republish the queue at all:
those answers stay listed until the next scheduled refresh, hours later.

The page therefore keeps the keys of an applied batch after its in-flight lock
lifts (`ai-bench-admin-applied` in `localStorage`, survives a reload): those
cards stay disabled and marked *answered*, with an amber note. An entry clears
itself on the first queue read that no longer asks its question — that read is
the only proof there is, so a clock does not clear it. The two exceptions are a
new-model line, which the site re-offers on every run until the model is
dismissed and which therefore expires after 30 minutes, and a 7-day backstop
against a lock nothing can clear.

Without this, answering one of them again can be refused by `answer.py` as a
question nothing asked, and a batch is all or nothing, so one duplicate takes
the whole sitting down with it. A mapping sent again with the *same* answer is
the exception: the file already says so, and `answer.py` reports it as already
on file and carries on with the rest. That covers what the page cannot see, such
as a merge that answered the question a minute ago. Only the queue's own questions are held this
way — they are recorded when the batch is *sent*, not when it settles, because
settling happens inside the run-list read, before the queue has been read at
all. A model edit or a rename is not answered against the queue, so re-sending
one is simply a second edit and is never held.

**What a failed run means depends on which step failed.** `answer.py` writes all
of a batch or none of it, so a batch it refused leaves nothing behind and its
questions must come back. But the answers are applied, committed and pushed
*before* `update-all` runs, and `Fail if a step of update-all failed` is the last
step in the workflow — so a dead scraper reds a run whose answers are already in
`main`, and handing those cards back would offer the duplicate this whole
mechanism exists to refuse.

The run's conclusion cannot tell those apart, so the page asks
`api.php?answered=<run id>` for the outcome of the workflow's own *Commit and
push the answers* step. That step is skipped when `answer.py` refused the batch
and fails when the push did not get through, so only its success means the
answers are on `main`. (Until 2026-12-26 the page read *Apply the answers*, which
only writes them on the runner. When a push was refused that night it called the
lost answers applied and kept their card locked. `./push-main` now tries a
refused push again.)

The outcome is announced as `steps` in the GET payload rather than gated on a
version number, the way the Runs tab's button is announced as `refresh`: a newer
page against an older endpoint then loses the one feature instead of the whole
queue, and here keeps every answered card locked, which is the safe half.
(`ANSWER_STEP` in `api.php` names the step, and `test_answers.py` checks that
name against the workflow.)

Step failed or skipped: the page says the batch was not saved, in red, and
unlocks its questions. Step succeeded but the run failed later: amber, the
answers landed, cards stay locked. No answer — an `api.php` older than this page, or a read
that failed: the cards
stay locked and the note says the page could not tell, which is the safe half of
the choice. **Upload `api.php` together with `index.html`**; `./_admin/deploy`
sends both.

**Answered cards stay disabled until their run finishes.** The queue is only
republished when the run pushes, so a question you have just answered is still
listed, and answering it again is worse than a wasted tap: the second record
carries the same `if_previous`, the run applies the first, and `answer.py` then
rejects the second as stale unless it is the same mapping again — and a batch is
all or nothing, so every other answer in that sitting goes down with it. The page therefore remembers what it
dispatched, marks those cards *sent*, and disables them until the run is no
longer in flight; everything else stays answerable. One amber note says so
while the run is under way — how many answers, in which run — and Send adds
none of its own. The lock survives a reload
(that is the advice above, after all) and lifts only on a run list the page
actually managed to read, never on a failed one.

**The run mode** in the action bar decides what the run does after the answers:

| | what it runs | about |
| --- | --- | --- |
| **Full** | the whole refresh, every score | 10 min |
| **Quick** | `check_new.py` and every mapping updater, side by side (`update-all --mappings-only`); no `update.py`, so no scores | a couple of minutes |

What makes Quick quick, besides skipping `update.py`:

- **No test suites.** They run on every full run of the same code, every three
  hours; `answer.py` still validates every record, since the tests check that
  validator rather than being it.
- **Only the batch's Hugging Face cards.** Crawling every card was a minute of
  a two-minute run, and only a card of a model the batch added, edited or
  renamed can carry a label nobody has reviewed. The other HF questions are
  carried over from the committed queue. A Quick run with no answers (the Runs
  tab button) still reads every card.
- **Caches up to six hours old** for Artificial Analysis, llm-stats, Vals and
  the HF crawl, and a week for the open-weights index. The full runs refresh
  and save those every three hours, so a Quick run nearly always hits them. The
  one read that has to be fresh -- AA's slug list, for the new model's AA
  question -- was just made by the answer step anyway.

**Quick** is the one for adding a model. The model lands in `llm.json`, every
board's names are matched against it and the queue is republished, so the
mapping questions the new model raises are on the Queue tab by the time the page
re-reads it — which it does by itself when the run finishes. Type the model's
name into the Queue tab's filter: it matches candidates as well as subjects, so
it gathers exactly those questions. Send the mappings with **Full** to get their
scores now, or leave them for the next cron. The Runs tab has a **Quick run**
button too, for a queue re-collect with no answers attached. An `api.php`
older than the page does not announce `quick`, and the page then hides the
choice and sends Full.

**The draft survives a reload.** The batch being typed — answers, add-a-model
cards, the run mode — is kept in `localStorage` (`ai-bench-admin-draft`), since
a phone browser drops background tabs freely. Send and Clear empty it. A
restored answer to a question the queue no longer asks is dropped on the first
queue read, with a note, because the run would refuse the whole batch over it.
The round **reload** button in the header re-reads everything without touching
the draft; the tab is in the URL (`#updates`), so back steps through tabs.

**Record only** -- answers applied, nothing after them -- used to be a checkbox
here and is no longer offered: Quick costs about a minute more and, unlike it,
republishes the queue, so answered questions leave the page straight away. The
workflow still takes `skip_refresh` for a dispatch by hand from GitHub.

## A hand-added model and AA

A model added by hand exists before any source knows about it. What happens when
Artificial Analysis catches up depends on one comparison, and it is worth
knowing which case you are in because only one of them resolves itself:

- **AA publishes the same slug.** Nothing to do, ever.
  `update.resolve_aa_slugs()` reads AA for a model whose *name* is a slug there,
  so the scores simply start arriving on the next refresh. The Models tab says
  so when this is already true.
- **AA publishes a different slug.** Nothing arrives, and nothing will. Two ways
  out, and the page offers the second:
  - *Map it* — keep the name and record which AA slug it means. The Queue tab
    asks exactly this, as soon as a refresh has noticed the model has no AA
    index. Right when the name is one this site wants to keep.
  - *Rename it* — take the AA slug as the entry's name. Right when the name was
    only ever a placeholder, and it leaves nothing to maintain: the identity
    match above takes over.

The comparison is byte for byte, so `glm-5.3` and `glm-5-3` are the second case,
however alike they look. That pair is what the suggestions call *the same name
bar punctuation*, and it is the usual reason to rename.

A rename is not an edit of `llm.json`. The name is written down in every
source's mapping file too, and one left behind does not fail — it silently stops
matching, and the scores that source used to write stop arriving. `_rename.py`
moves all of them at once, reading the file list off `propose.ROUTES` so a
source added there is never quietly forgotten, and `./rename.py old new` does
the same job from a terminal.

**The slug list is committed, not proxied.** `_aa/models.json` — slug, name,
creator and release date for every model AA lists — is written by
`artificialanalysis.py --publish-models` on every successful refresh and read
by the page from the repository, beside the queue and `llm.json`. So the
suggestions need no key and no API request: `api.php` used to fetch the list
live, which after AA's V2 endpoints began paging cost **four API requests every
sitting**, on the interactive path, against a free key's hundred a day.

Writing the file costs nothing either — the refresh has already fetched that
response and it is still inside the cache window (see
[Artificial Analysis API](../README.md#artificial-analysis-api)). And a bad
answer from AA cannot empty it: `--publish-models` refuses to write a list
shorter than 100 models, leaving the last good one in place. Before the first
refresh publishes it the page says so and points at `./rename.py`, the same way
it does for the queue.

## The Tests tab

The refresh runs only the suites that guard what it writes; the rest used to
run only when someone ran them. `full-tests.yml` runs every `test_*.py` once a
day (04:29 UTC) via `./run_tests.py`, and commits
`_tests/report.json` -- only when what it says changes, so a quiet day adds no
commit. The tab reads that file like the others, and the workflow's last runs
from GitHub's public API (no token), since the report's date is when the
failures last changed, not when the tests last ran.

Only failures are listed, each with everything the run knew: the test's id and
`file:line` (linked at the commit it ran on), its docstring, the exception, the
traceback, what it printed on stdout and stderr, and the date it first failed,
carried over while it keeps failing. A file that could not be imported, hung
past the timeout or exited mid-run is one failure for the whole file. The run
goes red as well, so GitHub's own notification is the alert. api.php's token
cannot dispatch this workflow; the tab links to it on GitHub for a run by hand.

## When the page is down

The queue is not lost with it. `_pending/pending.json` is published on every
successful refresh whatever else happens, so the questions are all still there,
and `answer.py` works from a terminal:

```sh
./answer.py tbench "Fable 5.1" __unmappable__ -w
./answer.py --stdin -w < answers.json
./rename.py glm-5.3 glm-5-3 -w        # what the Models tab's rename does
```

The Reference tab's two records go the same way, through `--stdin`:

```sh
echo '[{"kind": "reference-add", "name": "gpt-6-astra"}]' | ./answer.py --stdin -w
echo '[{"kind": "reference-remove", "name": "gpt-5-6-sol"}]' | ./answer.py --stdin -w
```

The proposal PR is the other way back, and it is now **opt-in** — nothing
automatic opens one, since a PR nobody intends to merge is noise that also
blocks the next proposal (the step skips while one is open). Run
`update-benchmarks.yml` by hand with `propose` ticked and it behaves as it
always did.
