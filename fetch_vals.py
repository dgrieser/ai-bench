#!/usr/bin/env python3
"""
Fetch benchmark scores from Vals AI (vals.ai).

Vals AI is an independent evaluator: it runs the models itself, on its own
harness, and publishes accuracy alongside a standard error, a latency and a
cost per test for every cell. That is the property this ingest is here for --
the columns below already have a first-party publisher, and what Vals adds is a
second, uniform run of the same field.

Each leaderboard lives at https://www.vals.ai/benchmarks/<slug> as an Astro
page. The table is client-rendered, but the payload is reachable without a
browser: Astro serializes an island's props into a `props` attribute on its
`<astro-island>` element, and the BenchmarkView island's props either carry
the complete score matrix (`benchmarkView`, the original build) or, since
2026-10, point at it (`benchmarkViewUrl`, a content-hashed JSON file under
/_astro/). So one or two GETs per benchmark are enough, with no HTML table
parsing -- `deserialize()` below undoes Astro's `[type, value]` encoding and
the rest is plain JSON.

In the payload (under `default` when inline) sit:

  metadata   the benchmark's identity: `slug`, `benchmark` (display name),
             `version`, `updated` (the day the board last moved) and `tasks`
             (the task ids the board is split into)
  tasks      task id -> {model key -> {accuracy, stderr, cost_per_test, ...}}

Model keys are `<provider>/<model>` paths ("zai/glm-5.3-flash"), which is what
this scraper reports and what the name mapping is keyed on: Vals publishes no
display name in the payload, and the path is unique and stable where a rendered
label is neither. `model_label()` gives the model half, which is the part that
resembles a model name -- the openness index and the review candidates are
matched on it.

BENCHMARKS maps the Vals slug to our llm.json benchmark key. TASKS overrides
which task within a board is read, for the one board whose "overall" is not the
column we track: Vals' AIME leaderboard pools the 2024 and 2025 exams, while
llm.json keeps a column per exam year, so `aime_2025` is read instead. VERSIONS
pins the revision a board is allowed to be, for the boards whose slug does not
name one, and VALS_OWN_BENCHMARKS marks the boards Vals owns rather than
re-runs -- the two halves of keeping a Vals-authored benchmark honest.

Vals publishes far more boards than this reads -- its industry suites (Finance
Agent, LegalBench, Harvey's legal agent benchmark, MedQA, the tax and mortgage
evals), the indexes it composes from them (the Vals Index, the Multimodal
Index, the Time Horizon Index), and academic boards no column tracks (MATH 500,
MGSM, IOI, SRE Bench, SkillsBench, Code Migration, ProofBench,
SAGE, VoiceCodeBench). All of them are deliberately
absent: a board is ingested when llm.json has a column for it, and adding an
entry to BENCHMARKS is all it takes to ingest one whose column arrives later.
One is worth naming because it reads like an ingested board and is not:
"vcb-1-100", "Vibe Code Bench 1-100", is a separate benchmark with a family of
its own (vcb_1_100), asking whether a model can extend a working application
across a long sequence of dependent requests, where "vibe-code" asks whether it
can build one from scratch.

Every board is read twice per refresh -- once by update_vals_mapping.py, for
the model paths, and once by update.py, for the scores -- in two processes
minutes apart, so the parsed board is cached on disk the way llm-stats' and
Hugging Face's payloads already are. See board() below.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import _cache
from _fetch_checks import check_percentages, require_rows
import _source_pages


BASE_URL = "https://www.vals.ai/benchmarks/{slug}"

# Seconds a parsed board may be served from ~/.cache/ai-bench; 0 turns the
# cache off, which is what a test stubbing fetch_html wants.
BOARD_CACHE_TTL_VAR = "AI_BENCH_VALS_CACHE_TTL"
# Boards read at once. Small, since they all come from one host.
MAX_WORKERS = 6

# Vals AI benchmark slug -> llm.json benchmark key.
BENCHMARKS: dict[str, str] = {
    # Vals' board is titled "SWE-bench Verified" and its metadata slug is the
    # bare "swebench"; the numbers are the Verified split, which is the only
    # SWE-bench column llm.json keeps.
    "swebench": "swe_bench_verified",
    # Three revisions of Terminal-Bench, each on its own page and each stamping
    # its version into the metadata ("4.0" / "2.1" / "2.0"), so none can be
    # mistaken for another -- the version trap that keeps SWE-Marathon out of
    # the evals.report ingest does not apply here. tbench.ai's own board for
    # each revision is scraped too (fetch_tbench.py) and outranks this source,
    # as AA does on 4.0 and 2.1, so these fill gaps rather than displace
    # either. Only "terminal-bench-4" is version-pinned, because its slug
    # names the major and not the revision -- see VERSIONS below.
    #
    # 4.1 (2026-12) is 4.0's tasks under hardened verifiers, at a page of its
    # own whose slug names the revision, as terminal-bench-2-1's does. The 4.0
    # page stays up, archived ("superseded by Terminal-Bench 4.1. Previous 4.0
    # results are preserved here"), and is still read for terminal_bench_4_0,
    # which derive_indexes carries onto 4.1 for models without a 4.1 run --
    # see ARCHIVED below.
    "terminal-bench-4-1": "terminal_bench_4_1",
    "terminal-bench-4": "terminal_bench_4_0",
    "terminal-bench-2-1": "terminal_bench_2_1",
    "terminal-bench-2": "terminal_bench_2_0",
    # Terminal-Bench-Science, the research-workflow sibling of Terminal-Bench
    # (70 tasks across five scientific domains). tbench.ai's own board
    # (fetch_tbench.py) and AA's model pages both outrank this one. The slug
    # names no revision, so VERSIONS pins it.
    "terminal-bench-science": "terminal_bench_science_0_1",
    # Vals' own implementation of LiveCodeBench, run over the same field as the
    # rest of its academic boards.
    "lcb": "livecodebench",
    "gpqa": "gpqa_diamond",
    "mmlu_pro": "mmlu_pro",
    # Not read: Vals' "MMMU Pro" board (slug "mmmu") is the 4-option
    # multiple-choice set -- "We based this benchmark on the standard 4-option
    # multiple-choice format" -- where the mmmu_pro column is the 10-option
    # one, which reads several points lower for the same model. The board is
    # archived besides (last updated 2026-09-01).
    # Read through TASKS: see below.
    "aime": "aime_2025",
    # Vals' own benchmark rather than a re-run of someone else's, which is what
    # puts these boards on the benchmark-site rung in _precedence.py while the
    # rest of the table stays curated -- see VALS_OWN_BENCHMARKS below.
    #
    # v1.1.1 (2026-11) is the current revision: it "upgrades the grader,
    # requires every substep to pass, and fixes ambiguous tests", so it reads
    # lower than 1.1 for the same build (Fable 5.2: 83.52 against 93.77) and is
    # a column of its own. Its slug names the revision, but VERSIONS pins it
    # anyway: a v1.1.2 re-grade is the kind of fix Vals has already shipped in
    # place once.
    "vibe-code-v1-1-1": "vibe_code_bench_1_1_1",
    # v1.1, which 1.1.1 superseded. The page stays up, archived, and is still
    # read. It lived at the bare "vibe-code" until 2026-12, when Vals moved it
    # to "vibe-code-v1-1" and pointed "vibe-code" at 1.1.1 with a redirect --
    # which check_metadata catches as a slug mismatch, so a later move fails
    # loudly the same way. It is still read because it scores 134 models
    # against 1.1.1's 51, most of them never re-graded, and derive_indexes carries those onto
    # 1.1.1's scale through REVISION_FALLBACKS. ARCHIVED below records that
    # its banner is expected. Still pinned through VERSIONS, as 1.1.1 is.
    "vibe-code-v1-1": "vibe_code_bench_1_1",
    # Meta's ProgramBench, which Vals re-runs over its own field: 47 rows
    # against the 21 the benchmark's own board publishes, which is the whole
    # reason to read it. Read through TASKS at the "almost" task, which is the
    # metric the column stores -- see below.
    "programbench": "programbench_almost",
    # CyberBench is Vals' own security board: agents write a PoC input that
    # triggers an OSS-Fuzz vulnerability, then a patch that fixes it, on a
    # private task set Vals runs every model through itself. Its own benchmark,
    # so first-party like Vibe Code Bench, and version-pinned for the same
    # reason: the slug names no revision. Read at "overall", the board's
    # headline, which pools the PoC and patch tasks.
    "cyber": "cyberbench_1_1",
    # CyberBench v1, the revision 1.1 superseded, kept at a page of its own
    # and archived there (last moved 2026-09-16). Same task, same PoC + patch
    # headline, but a different task set, so it is a column of its own rather
    # than a fill for the 1.1 one. Its field is the reason to read it: 26
    # models, most of them from before 1.1 existed and never re-run on it. The
    # slug names the revision, so no VERSIONS pin is needed -- a successor
    # would arrive at a new URL, as 1.1 did.
    "cyber-v1": "cyberbench_1_0",
}

# The boards Vals authors, runs and publishes itself, as opposed to the ones it
# re-runs from someone else's task set. For its own boards the page is the
# benchmark's leaderboard, not a second opinion on one, so _precedence.py ranks
# these at RANK_BENCHMARK_SITE and the rest at RANK_THIRD_PARTY_RUN. Declared here, with
# the table above, so a board added to BENCHMARKS is classified in the same
# place it is ingested.
VALS_OWN_BENCHMARKS: frozenset[str] = frozenset(
    {"vibe-code-v1-1-1", "vibe-code-v1-1", "cyber", "cyber-v1"}
)

# Boards read although Vals has archived them in favour of a newer revision at
# another slug, which BENCHMARKS also reads. The archive banner is expected on
# these, and test_versions_scale_vals checks that the revision superseding each
# one is in BENCHMARKS rather than that the page is current. A pinned board
# that is archived and *not* listed here is a column that silently stopped
# tracking its benchmark.
ARCHIVED: frozenset[str] = frozenset({"vibe-code-v1-1", "cyber-v1", "terminal-bench-4"})

# The version a board's column measures, for the boards whose slug does not
# carry one. Vals stamps a version into every board's metadata but names only
# some of its slugs after it: "terminal-bench-2-1" and "terminal-bench-2" are
# two pages, so a re-run appears as a new URL and the slug check below catches
# the swap, while "vibe-code" is one page that has already been revised in
# place once -- 1.1 rewrote the authentication and payment instructions in the
# specifications and gave the browser evaluator new tools, and it did it at
# this URL, with nothing but the stamped version to say so. Writing a v1.2
# re-run into vibe_code_bench_1_1 would be exactly the revision blend the
# versioned columns exist to prevent, so the stamped version is checked and a
# mismatch refuses the board rather than filing it under the old column. A slug
# absent from this table is not version-checked.
#
# "terminal-bench-4" is in the table for the half of that reason it shares:
# its slug names the major and stops there, so a 4.1 re-run has a URL it could
# arrive at unannounced, the way 2.1 did not -- tbench.ai gave that one a page
# of its own. The column is terminal_bench_4_0, so the stamp is pinned to the
# revision the column spells and a 4.1 refuses the board instead of being read
# as 4.0. If Vals does give 4.1 a page, it is a new entry above, not a bumped
# pin here.
VERSIONS: dict[str, str] = {
    "terminal-bench-4": "4.0",
    "terminal-bench-science": "0.1",
    "vibe-code-v1-1-1": "1.1.1",
    "vibe-code-v1-1": "1.1",
    "cyber": "1.1",
}

# The task each board is read at. "overall" everywhere except where the board
# pools several test sets that llm.json splits into columns of their own.
DEFAULT_TASK = "overall"
TASKS: dict[str, str] = {
    # Vals' AIME board carries aime_2024 and aime_2025 side by side and its
    # "overall" is the two exams pooled. llm.json has a column per exam year,
    # and pooling two years into one of them would be the blend those columns
    # exist to prevent, so the 2025 task is read and the 2024 half dropped.
    # The board is archived upstream (last moved 2026-04-16), so it fills the
    # models it measured and never moves again.
    "aime": "aime_2025",
    # ProgramBench publishes three quantities and Vals mirrors all three, so
    # which task is read *is* which metric the column stores. "overall" is
    # Fully Resolved, the authors' primary metric, and on this file that is 14
    # of 22 models at zero -- a column that ranks the top few and calls
    # everything below them equal. "almost" is at least 95% of a task's
    # behavioural tests passing, which the authors publish as "an additional
    # point of reference while the scores of our primary metric are low", and
    # it separates the same field over a real range. That is the reading this
    # column stores, and programbench_almost is named for it so the two are
    # never confused. "partial", the raw test pass rate, is the one the authors
    # rule out as "extremely misleading" and nothing here reads it.
    "programbench": "almost",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# One <astro-island> element, with the component it hydrates and its props.
_ISLAND_RE = re.compile(r"<astro-island\b([^>]*)>")
_ATTR_RE = re.compile(r'([a-zA-Z-]+)="([^"]*)"')

# The island holding the score matrix, matched on the component-url filename:
# Astro content-hashes the bundle ("BenchmarkView.Bv3BoWAp.js"), so the hash
# cannot be part of the match.
BENCHMARK_VIEW_COMPONENT = "BenchmarkView"


def benchmark_url(slug: str) -> str:
    return BASE_URL.format(slug=slug)


def task_of(slug: str) -> str:
    return TASKS.get(slug, DEFAULT_TASK)


def model_label(model_key: str) -> str:
    """The model half of a "<provider>/<model>" key.

    Vals namespaces every model by the provider it called ("fireworks/gpt-oss-120b",
    "openai/gpt-5.6-sol"), which is what makes the key unique but is not part of
    the model's name anywhere else. Everything that compares a Vals name against
    another source's -- the openness index, the review candidates -- compares
    this.
    """
    return model_key.rsplit("/", 1)[-1]


def fetch_html(url: str, retries: int = 3, delay: float = 2.0) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError) as exc:
            if attempt == retries:
                raise
            wait = delay * attempt
            print(
                f"  attempt {attempt}/{retries} failed ({exc}); retrying in {wait:.0f}s ...",
                file=sys.stderr,
            )
            time.sleep(wait)
    raise AssertionError("unreachable")


def deserialize(node: Any) -> Any:
    """Undo Astro's island-props encoding.

    Astro writes every value as a ``[type, value]`` pair: 0 is the value itself
    (recursing through an object's own values), 1 an array whose elements are
    themselves encoded. The rest of the type table (RegExp, Date, Map, Set,
    BigInt, URL, typed arrays) does not appear anywhere in these payloads, so an
    unknown type yields its raw value rather than raising -- a Date appearing
    someday should not take the whole ingest down.
    """
    if not (isinstance(node, list) and len(node) == 2 and isinstance(node[0], int)):
        return node
    kind, value = node
    if kind == 0:
        if isinstance(value, dict):
            return {key: deserialize(item) for key, item in value.items()}
        return value
    if kind == 1 and isinstance(value, list):
        return [deserialize(item) for item in value]
    return value


def island_props(page_html: str, component: str) -> dict[str, Any] | None:
    """Props of the first island hydrating `component`, decoded."""
    for match in _ISLAND_RE.finditer(page_html):
        attrs = dict(_ATTR_RE.findall(match.group(1)))
        if component not in attrs.get("component-url", ""):
            continue
        raw = json.loads(html.unescape(attrs.get("props", "{}")))
        if not isinstance(raw, dict):
            return None
        return {key: deserialize(value) for key, value in raw.items()}
    return None


def check_metadata(metadata: Any, slug: str) -> None:
    """Refuse a board that is not the one this column measures.

    Two things can make a page stop being the board it was: Vals can redirect a
    slug at a successor, which is what a rename looks like from here, and it can
    revise a board in place under the slug it already had. The first is caught
    by the slug the payload reports, the second by the version stamped beside
    it -- for the slugs VERSIONS pins, which are the ones whose URL does not
    name the revision.
    """
    if not isinstance(metadata, dict):
        raise ValueError(f"no metadata for {slug}")
    if metadata.get("slug") != slug:
        raise ValueError(
            f"asked for {slug} but the page reports {metadata.get('slug')!r}"
        )
    expected = VERSIONS.get(slug)
    if expected is not None and metadata.get("version") != expected:
        raise ValueError(
            f"{slug} is version {metadata.get('version')!r}, not the {expected!r} "
            f"that {BENCHMARKS[slug]} measures -- the board was revised in place; "
            "give the new revision a column of its own rather than blending it "
            "into the old one."
        )


def board_payload(props: dict[str, Any], slug: str) -> dict[str, Any]:
    """The {metadata, tasks} payload an island's props carry or point to.

    Vals used to inline the whole board as `benchmarkView` (Astro-encoded, the
    payload under its `default` key). Since 2026-10 the island carries only
    `benchmarkViewUrl`, a content-hashed JSON asset under /_astro/ that the
    browser loads on hydration, and the board is that file -- plain JSON, with
    or without the `default` wrapper. Both shapes are read, so a page still on
    the old build parses the same way.
    """
    view = props.get("benchmarkView")
    if view is None and isinstance(props.get("benchmarkViewUrl"), str):
        url = urllib.parse.urljoin(benchmark_url(slug), props["benchmarkViewUrl"])
        try:
            view = json.loads(fetch_html(url))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{slug}: {url} is not JSON ({exc})") from None
    if isinstance(view, dict) and isinstance(view.get("default"), dict):
        view = view["default"]
    if not isinstance(view, dict) or "tasks" not in view:
        raise ValueError(f"unexpected benchmarkView shape for {slug}")
    return view


def parse_board(page_html: str, slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(metadata, {model key -> cell}) for one benchmark page.

    Raises ValueError when the page is not the board that was asked for, which
    is what a silent redirect to a renamed slug looks like.
    """
    props = island_props(page_html, BENCHMARK_VIEW_COMPONENT)
    if not props:
        raise ValueError(f"no {BENCHMARK_VIEW_COMPONENT} island on the {slug} page")
    payload = board_payload(props, slug)
    metadata = payload.get("metadata")
    check_metadata(metadata, slug)

    task = task_of(slug)
    tasks = payload.get("tasks")
    if not isinstance(tasks, dict) or not isinstance(tasks.get(task), dict):
        raise ValueError(f"{slug} has no {task!r} task")
    return metadata, tasks[task]


def board(slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(metadata, cells) for one board, cached for the rest of the refresh.

    One `update-all` reads every board twice -- update_vals_mapping.py for the
    model paths, update.py for the scores -- in two processes minutes apart, so
    only a cache on disk can make them share a fetch. At fifteen boards that is
    fifteen requests saved a run, on the same terms artificialanalysis.py's and
    fetch_llmstats.py's caches already run under: the TTL decides freshness, a
    changed key misses, and every failure is a miss.

    What is stored is the one task's cells rather than the page, because the
    page is a quarter of a megabyte of HTML of which everything outside the
    island is discarded on the way in. The task is therefore part of the key:
    an edit to TASKS must not be answered from a crawl that read the old one.
    The metadata checks are re-run against a hit, so a tightened VERSIONS pin
    refuses a stored board exactly as it refuses a fetched one.
    """
    url = benchmark_url(slug)
    key = f"{url}#{task_of(slug)}"
    ttl = _cache.ttl_seconds(BOARD_CACHE_TTL_VAR)
    cached = _cache.load(f"vals-{slug}", key, ttl, label=f"vals {slug}")
    if isinstance(cached, list) and len(cached) == 2:
        metadata, cells = cached
        if isinstance(metadata, dict) and isinstance(cells, dict):
            check_metadata(metadata, slug)
            return metadata, cells
    print(f"Fetching {url} ...", file=sys.stderr)
    metadata, cells = parse_board(fetch_html(url), slug)
    _cache.store(f"vals-{slug}", key, [metadata, cells], ttl)
    return metadata, cells


def get_scores(slugs: list[str]) -> list[dict]:
    """Return a flat list of score dicts across the requested benchmarks.

    Keys: benchmark (Vals slug), key (llm.json benchmark key), task, model (the
    "<provider>/<model>" key), label (the model half), provider, score, stderr,
    cost_per_test, date (the day the board last moved), rank (within the
    benchmark, 1 = best).
    """
    # Fifteen small pages on one host, independent of one another: read
    # together, reported in BENCHMARKS order.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        boards = list(pool.map(board, slugs))

    results: list[dict] = []
    for slug, (metadata, cells) in zip(slugs, boards):
        key = BENCHMARKS[slug]
        updated = metadata.get("updated") or None

        rows: list[dict] = []
        for model_key, cell in cells.items():
            if not isinstance(model_key, str) or not isinstance(cell, dict):
                continue
            accuracy = cell.get("accuracy")
            if isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)):
                continue
            stderr = cell.get("stderr")
            if isinstance(stderr, bool) or not isinstance(stderr, (int, float)):
                stderr = None
            cost = cell.get("cost_per_test")
            if isinstance(cost, bool) or not isinstance(cost, (int, float)):
                cost = None
            rows.append(
                {
                    "benchmark": slug,
                    "key": key,
                    "task": task_of(slug),
                    "model": model_key,
                    "label": model_label(model_key),
                    "provider": cell.get("provider"),
                    "score": round(float(accuracy), 2),
                    "stderr": round(float(stderr), 3) if stderr is not None else None,
                    "cost_per_test": cost,
                    "date": updated,
                }
            )
        print(f"  parsed {len(rows)} rows for {slug}", file=sys.stderr)
        # A renamed "accuracy" cell drops every row one at a time.
        require_rows(rows, benchmark_url(slug), f"scored rows for {slug}")
        check_percentages(rows, benchmark_url(slug))
        rows.sort(key=lambda row: -row["score"])
        for position, row in enumerate(rows, 1):
            row["rank"] = position
        results.extend(rows)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Vals AI benchmark scores.")
    parser.add_argument(
        "--benchmark",
        choices=[*BENCHMARKS.keys(), "all"],
        default="all",
        help="Which benchmark to fetch (default: all).",
    )
    parser.add_argument(
        "--format",
        choices=["table", "json", "names", "pages"],
        default="table",
        help="Output format (default: table).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    slugs = list(BENCHMARKS.keys()) if args.benchmark == "all" else [args.benchmark]
    scores = get_scores(slugs)

    if args.format == "json":
        print(json.dumps(scores, ensure_ascii=False))
    elif args.format == "pages":
        # Which board each name was read from, for the admin page's link.
        _source_pages.emit(scores, lambda e: benchmark_url(e["benchmark"]))
    elif args.format == "names":
        for name in sorted({entry["model"] for entry in scores}):
            print(name)
    else:
        widths = [
            max(len("MODEL"), max((len(e["model"]) for e in scores), default=0)),
            6,
            max(len("BENCHMARK"), max((len(e["benchmark"]) for e in scores), default=0)),
        ]
        fmt = f"{{:<{widths[0]}}}  {{:>{widths[1]}}}  {{:<{widths[2]}}}"
        print(fmt.format("MODEL", "SCORE", "BENCHMARK"))
        for entry in scores:
            print(fmt.format(entry["model"], str(entry["score"]), entry["benchmark"]))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch vals.ai: {exc}", file=sys.stderr)
        raise SystemExit(1)
