#!/usr/bin/env python3
"""Every source still answers, live. Run with AI_BENCH_LIVE_TESTS=1 ./test_live_sources.py

Every other test here is offline: it pins how a fetcher reads a page it has
already seen. None of them can notice the page going away. That is how the
2026-12-04 audit found FrontierCode failing outright -- Cognition had taken
its shared data.json down (404) -- and a truncated llm-stats response killing
that whole source: the three-hourly refresh logged both as fetcher warnings,
which read like weather, and no test went red.

This suite runs each fetcher update.py drives, end to end, the way update.py
runs it, and fails when one

  * exits non-zero,
  * prints no rows (a parse that matched nothing),
  * says on stderr that a page it reads is gone, or that a part of it failed --
    a 404, "fetch failed", "could not read", a traceback.

The fetchers are taken from update.py's *_SCRIPT constants rather than listed
here, so a source added there is covered here the day it is added.

It needs the network, so it is skipped unless AI_BENCH_LIVE_TESTS=1; the
nightly full-tests workflow sets it. A transient failure is retried once
before it counts, and the response cache is bypassed (a private HOME), so a
cached answer can never stand in for the live page.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = os.getenv("AI_BENCH_LIVE_TESTS") == "1"
TIMEOUT = 600

# Fetchers that cannot run unattended here, with why. Everything else
# update.py drives is run.
SKIPPED = {
    "AA_SCRIPT": "needs ARTIFICIAL_ANALYSIS_API_KEY; the refresh workflow exercises it every three hours",
    "OPENROUTER_SCRIPT": "retired (update.OPENROUTER_RETIRED): it fails until OpenRouter publishes gpqa_diamond again",
}

# Arguments that differ from update.py's default `--format json`. The two
# per-model sources get one fixed, long-lived model each: the point is that
# the page shape still parses, not to crawl every card.
ARGS = {
    "HF_SCRIPT": ["Qwen/Qwen3-8B", "--format", "json"],
    "SPHERON_SCRIPT": ["--model", "Qwen/Qwen3-8B", "--format", "json"],
    "SWE_BENCH_PRO_V2_SCRIPT": ["--variant", "all", "--format", "json"],
}

# stderr lines that mean part of the source is gone or broken.
BROKEN = re.compile(
    r"\b(?:404|410)\b|\bis gone\b|fetch failed|could not read|Traceback \(most recent call last\)",
    re.IGNORECASE,
)

# stderr lines that match BROKEN but are known and accepted, per script.
# Keep each one explained: an entry here is a hole in the net.
ACCEPTED = {
    # The 1.x shared file Cognition took down on 2026-12-04; the fetcher reads
    # the per-revision files instead (see fetch_frontiercode.load_payload).
    "FRONTIERCODE_SCRIPT": re.compile(r"frontiercode-leaderboard/data\.json is gone \(404\)"),
    # One model's detail page out of ~200 timing out is a flake, not a broken
    # source; a board failing ("warning: board ...") still counts.
    "LLMSTATS_SCRIPT": re.compile(r"^warning: [^ ]+: detail fetch failed"),
}


def fetchers() -> dict[str, Path]:
    import update  # noqa: PLC0415 -- heavy, and only needed when live

    return {
        name: getattr(update, name)
        for name in sorted(dir(update))
        if name.endswith("_SCRIPT") and isinstance(getattr(update, name), Path)
        and getattr(update, name).name.startswith(("fetch_", "artificialanalysis"))
    }


def rows_of(stdout: str) -> int:
    payload = json.loads(stdout)
    if isinstance(payload, dict):
        # Some fetchers key rows by model or board.
        return sum(len(v) if isinstance(v, (list, dict)) else 1 for v in payload.values())
    return len(payload)


def run_once(name: str, script: Path, home: str) -> tuple[int, str, str]:
    args = ARGS.get(name, ["--format", "json"])
    env = {**os.environ, "HOME": home}
    proc = subprocess.run(
        [sys.executable, str(script), *args], cwd=HERE, env=env,
        capture_output=True, text=True, timeout=TIMEOUT,
    )
    return proc.returncode, proc.stdout, proc.stderr


def problems(name: str, code: int, stdout: str, stderr: str) -> list[str]:
    found: list[str] = []
    if code != 0:
        found.append(f"exit {code}: {stderr.strip().splitlines()[-1:] or ['(no stderr)']}")
    else:
        try:
            if rows_of(stdout) == 0:
                found.append("no rows")
        except ValueError as exc:
            found.append(f"stdout is not JSON: {exc}")
    accepted = ACCEPTED.get(name)
    for line in stderr.splitlines():
        if BROKEN.search(line) and not (accepted and accepted.search(line.strip())):
            found.append(f"stderr: {line.strip()[:200]}")
    return found


@unittest.skipUnless(LIVE, "live network test; set AI_BENCH_LIVE_TESTS=1 (the nightly run does)")
class TestLiveSources(unittest.TestCase):
    def test_skips_and_overrides_name_real_fetchers(self) -> None:
        known = set(fetchers())
        for name in (*SKIPPED, *ARGS, *ACCEPTED):
            with self.subTest(name=name):
                self.assertIn(name, known)

    def test_every_fetcher_reads_its_source(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            for name, script in fetchers().items():
                if name in SKIPPED:
                    continue
                with self.subTest(fetcher=script.name):
                    try:
                        found = problems(name, *run_once(name, script, home))
                        if found:  # one retry absorbs a flake
                            found = problems(name, *run_once(name, script, home))
                    except subprocess.TimeoutExpired:
                        found = [f"no answer within {TIMEOUT}s"]
                    self.assertEqual(found, [], f"{script.name} is broken")

    def test_every_llmstats_board_still_exists(self) -> None:
        """A renamed board id answers 404, which board_entries() turns into an
        empty board and a warning -- its column silently stops filling."""
        import fetch_llmstats as ls  # noqa: PLC0415

        for board in sorted(set(ls.BOARD_FIELDS.values())):
            with self.subTest(board=board):
                payload = ls.fetch_json(ls.BOARD_URL.format(benchmark_id=board), timeout=60)
                self.assertIsInstance(payload, dict)
                self.assertTrue(payload.get("models"), f"llm-stats board {board!r} has no rows")


VALS_ROW_RE = re.compile(
    r'<th scope="row">\s*<a href="/models/([^"]+)">[^<]*</a>\s*</th>.*?([\d.]+)%</td>',
    re.DOTALL,
)


def vals_aliases(page_html: str, payload_rows: dict[str, float]) -> list[tuple[str, str, float]]:
    """(payload key, model the table shows instead, score) for rows Vals keys by a codename.

    The page's table links each row to /models/<provider>_<name>; the JSON the
    fetcher reads keys the same rows <provider>/<name>. A key the table never
    shows, scored exactly like a table row the JSON never names, is that row
    under another name -- Gemini 4 Neon was google/cobalt-c-high-1p00 on every
    board it was run on (2026-12-04), and the key had been parked as
    unmappable, so all four of its Vals scores were dropped.
    """
    shown: dict[str, float] = {}
    for href, score in VALS_ROW_RE.findall(page_html):
        shown.setdefault(href.replace("_", "/", 1), round(float(score), 2))
    hidden = {k: round(v, 2) for k, v in payload_rows.items() if k not in shown}
    unnamed = {k: v for k, v in shown.items() if k not in payload_rows}
    return [(key, model, score) for key, score in hidden.items()
            for model, shown_score in unnamed.items() if shown_score == score]


# Codename rows that stay parked on purpose, each with the reason.
VALS_PARKED_ALIASES = {
    # Vals shows it as Qwen3.8 Max 0902, the later closed update of the open
    # 0803 release that qwen3-8-2-4t-a95b tracks (Arena: "qwen3.8-max (0902)",
    # closed weights). Another release, so not that row's score.
    "alibaba/qwen3.8-max-internal",
}


@unittest.skipUnless(LIVE, "live network test; set AI_BENCH_LIVE_TESTS=1 (the nightly run does)")
class TestLiveVals(unittest.TestCase):
    def test_no_codename_row_is_parked(self) -> None:
        import fetch_vals as fv  # noqa: PLC0415

        mapping = json.loads(
            (HERE / "model-name-mapping-vals-to-artificialanalysis.json").read_text(encoding="utf-8")
        )
        for slug in fv.BENCHMARKS:
            with self.subTest(board=slug):
                page = fv.fetch_html(fv.benchmark_url(slug))
                payload = fv.board_payload(fv.island_props(page, fv.BENCHMARK_VIEW_COMPONENT), slug)
                rows = {
                    key: row["accuracy"]
                    for task in payload["tasks"].values() if isinstance(task, dict)
                    for key, row in task.items()
                    if isinstance(row, dict) and isinstance(row.get("accuracy"), (int, float))
                }
                parked = [
                    f"{key} is {model} ({score}) but maps to {mapping.get(key)!r}"
                    for key, model, score in vals_aliases(page, rows)
                    if mapping.get(key) in (None, "__unmappable__")
                    and key not in VALS_PARKED_ALIASES
                ]
                self.assertEqual(parked, [], "a Vals codename row is unmapped or parked")


def unread_tables(md: str, repo: str, slug: str) -> int:
    """How many score tables a card has, when none of them yields a row.

    0 when the card has no score-looking table, or when any table is read. A
    card whose comparison table is skipped entirely -- the parser found no
    column naming the model, or read the wrong column as the labels -- loses
    every number on it without a word: that is how Nemotron 3.5 Super VL
    ('SuperGA BF16'), Nemotron 3.5 Bolt ('(IQ2)'), Gemma 4 12B ('Unified'),
    Beam ('(BF16)') and Inkling (a blank category column) went unread until
    the 2026-12-04 audit.
    """
    import fetch_huggingface as fh  # noqa: PLC0415

    tables = fh.parse_markdown_tables(md) + fh.parse_html_tables(md)
    scored = [
        t for t in tables
        if len(t.headers) >= 3
        and sum(1 for r in t.rows for c in r[1:] if fh.parse_score(fh.clean_cell(c)) is not None) >= 6
    ]
    if not scored or fh.extract_scores_from_tables(tables, repo, slug):
        return 0
    return len(scored)


# Tracked cards whose tables are rightly not read, each with the reason.
UNREAD_CARDS = {
    "CohereLabs/command-a-plus-05-2026-bf16": "its only table is quantization throughput",
    "Aleph-Alpha/Kolibri-1": "its tables are training-data mixes",
    "Qwen/Qwen3.8-2.4T-A95B": "its table's column is Qwen3.8-Max, the hosted product the card says is built on this checkpoint with more features",
}


@unittest.skipUnless(LIVE, "live network test; set AI_BENCH_LIVE_TESTS=1 (the nightly run does)")
class TestLiveCards(unittest.TestCase):
    def test_every_card_table_is_read(self) -> None:
        import urllib.error  # noqa: PLC0415

        import fetch_huggingface as fh  # noqa: PLC0415

        doc = json.loads((HERE / "llm.json").read_text(encoding="utf-8"))
        unread = []
        for model in doc["models"]:
            url = model.get("url") or ""
            if not url.startswith("https://huggingface.co/"):
                continue
            repo = url.split("huggingface.co/", 1)[1].strip("/")
            if repo in UNREAD_CARDS:
                continue
            try:
                md = fh.fetch_readme(repo)
            except (urllib.error.HTTPError, FileNotFoundError):
                continue  # gated (401) or no README: nothing a parser can do
            count = unread_tables(md, repo, model["name"])
            if count:
                unread.append(f"{model['name']} ({repo}): {count} score table(s), no row read")
        self.assertEqual(unread, [], "a card's score table is skipped -- map its heading in "
                                     "huggingface-model-column-mapping.json, or list it in UNREAD_CARDS")


class TestTriage(unittest.TestCase):
    def test_a_card_whose_table_matches_no_column_is_reported(self) -> None:
        table = ("| Benchmark | Nemotron 3.5 SuperGA BF16 | Qwen3.5-122B-A10B |\n"
                 "| --- | ---: | ---: |\n"
                 + "".join(f"| Bench {i} | {50 + i} | {40 + i} |\n" for i in range(4)))
        self.assertEqual(unread_tables(table, "example-org/Example-30B", "example-30b"), 1)
        named = table.replace("Nemotron 3.5 SuperGA BF16", "Example-30B")
        self.assertEqual(unread_tables(named, "example-org/Example-30B", "example-30b"), 0)

    def test_a_vals_codename_row_is_recognised(self) -> None:
        page = ('<tr><td>3</td> <th scope="row"> <a href="/models/google_gemini-4-neon">Gemini 4 Neon</a> '
                '</th>  <td>OpenHands</td> <td>80.23%</td> <td>$6.76</td></tr>'
                '<tr><td>4</td> <th scope="row"> <a href="/models/openai_gpt-6.2-sol">GPT-6.2 Sol</a> '
                '</th>  <td>OpenHands</td> <td>79.10%</td></tr>')
        rows = {"google/cobalt-c-high-1p00": 80.228, "openai/gpt-6.2-sol": 79.1}
        self.assertEqual(vals_aliases(page, rows),
                         [("google/cobalt-c-high-1p00", "google/gemini-4-neon", 80.23)])

    """The pass/fail rules themselves, offline."""

    def test_a_404_warning_fails_a_run_that_exited_cleanly(self) -> None:
        err = "  warning: https://example.com/data.json is gone (404); reading the rest\n"
        self.assertEqual(len(problems("X_SCRIPT", 0, "[1]", err)), 1)

    def test_an_accepted_warning_passes(self) -> None:
        err = ("  warning: https://cognition.com/data/frontiercode-leaderboard/data.json "
               "is gone (404); reading the per-revision files only\n")
        self.assertEqual(problems("FRONTIERCODE_SCRIPT", 0, "[1]", err), [])

    def test_an_llmstats_board_failure_is_not_accepted_as_a_detail_flake(self) -> None:
        err = ("warning: qwen4-max: detail fetch failed: timed out\n"
               "warning: board deepswe-1.1: fetch failed: HTTP Error 404: Not Found\n")
        found = problems("LLMSTATS_SCRIPT", 0, "[1]", err)
        self.assertEqual(len(found), 1)
        self.assertIn("board deepswe-1.1", found[0])

    def test_empty_output_and_a_crash_both_fail(self) -> None:
        self.assertEqual(problems("X_SCRIPT", 0, "[]", ""), ["no rows"])
        self.assertTrue(problems("X_SCRIPT", 1, "", "Traceback (most recent call last):\n  boom\n"))


if __name__ == "__main__":
    unittest.main()
