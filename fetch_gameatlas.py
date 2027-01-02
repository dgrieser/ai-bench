#!/usr/bin/env python3
"""
Fetch GameAtlas scores from https://allspark-research.github.io/GameAtlas/

GameAtlas (AllSpark Research, https://arxiv.org/abs/2611.36351) gives an agent
the jobs a game studio hands its artists and technical artists: 91 tasks over
image to mesh (26), animation (20), retopology, UV unwrapping, scene layout and
camera (10 each), rendering (3) and layered PSD files (2). A delivery is measured
by code, with criteria and tolerances set by game development experts: does the
mesh match the reference from every side, does a planted foot stay in place. There
is no model judge. An agent may submit, inspect and revise.

Two numbers are published per model: "First", the mean over the tasks of the
first submission, and "Final", the mean after the agent has revised. Final is
what the board ranks by and what is stored. A model still being run is marked
"In progress" (``complete: false``) and is left out until it is done.

The page is static and draws the table from ``window.GAMEATLAS_LEADERBOARD`` in
a script whose name carries a content hash (``gameatlas-<hash>.js``), so the
script is looked up in the page each time. Each entry's ``metrics`` list holds
the numbers; the page prints ``metrics[0]`` as Final and ``metrics[2]`` as First.

Labels carry no reasoning effort and no harness.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin

from _fetch_checks import check_percentages, require_rows


LEADERBOARD_URL = "https://allspark-research.github.io/GameAtlas/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

_SCRIPT_RE = re.compile(r'<script\b[^>]*\bsrc="(gameatlas-[0-9a-f]+\.js)[^"]*"', re.IGNORECASE)
_BOARD_RE = re.compile(r"window\.GAMEATLAS_LEADERBOARD\s*=\s*")
# Where the page's own table code reads each number from (see is_final_first).
_FINAL, _FIRST = 0, 2
# "averages per 91-task run" in the text under the table.
_TASKS_RE = re.compile(r"per\s+([0-9]+)-task run", re.IGNORECASE)


def fetch_text(url: str, retries: int = 3, delay: float = 2.0) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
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


def script_url(page_html: str) -> str:
    match = _SCRIPT_RE.search(page_html)
    if match is None:
        raise ValueError(
            f"{LEADERBOARD_URL}: no gameatlas-<hash>.js script in the page -- "
            "the layout changed; refusing to guess where the board is."
        )
    return urljoin(LEADERBOARD_URL, match.group(1))


def task_count(page_html: str) -> int | None:
    """Tasks in one run, from the text under the table; None when it is gone."""
    match = _TASKS_RE.search(re.sub(r"<[^>]+>", " ", page_html))
    return int(match.group(1)) if match else None


def is_final_first(script: str) -> bool:
    """Whether the page's table still prints metrics[0] as the Final score.

    The list has four unnamed numbers a point or two apart, so a reordering
    would store the wrong one without looking wrong. The table's own code says
    which is which, and test_versions_boards.py asks it here.
    """
    return bool(re.search(
        r'class="final-number">\'\s*\+\s*scoreNumber\(r\.metrics\[' + str(_FINAL) + r"\]\)", script
    ))


def parse_board(script: str, source: str) -> list[dict]:
    match = _BOARD_RE.search(script)
    if match is None:
        raise ValueError(f"{source}: no GAMEATLAS_LEADERBOARD in the script -- the layout changed.")
    entries, _ = json.JSONDecoder().raw_decode(script, match.end())
    rows = []
    for entry in entries:
        name, metrics = entry.get("name"), entry.get("metrics")
        if not isinstance(name, str) or not name.strip() or not isinstance(metrics, list):
            continue
        if not entry.get("complete"):
            print(f"  skipped {name}: still in progress", file=sys.stderr)
            continue
        final = metrics[_FINAL] if metrics else None
        if isinstance(final, bool) or not isinstance(final, (int, float)):
            continue
        first = metrics[_FIRST] if len(metrics) > _FIRST else None
        rows.append(
            {
                "model": name.strip(),
                "score": round(float(final), 2),
                "first": round(float(first), 2) if isinstance(first, (int, float)) else None,
                "runs": len(entry.get("sourceRuns") or []) or None,
            }
        )
    rows.sort(key=lambda row: (-row["score"], row["model"]))
    return [{**row, "rank": rank} for rank, row in enumerate(rows, start=1)]


def get_scores() -> list[dict]:
    """Keys: model (the board's label: the mapping key), score (the Final
    score), first (the First score), runs (full runs averaged), rank, tasks."""
    print(f"Fetching {LEADERBOARD_URL} ...", file=sys.stderr)
    page = fetch_text(LEADERBOARD_URL)
    source = script_url(page)
    print(f"Fetching {source} ...", file=sys.stderr)
    tasks = task_count(page)
    scores = [{**row, "tasks": tasks} for row in parse_board(fetch_text(source), source)]
    print(f"  parsed {len(scores)} GameAtlas row(s)", file=sys.stderr)
    require_rows(scores, source)
    check_percentages(scores, source)
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch GameAtlas leaderboard scores (Final).")
    parser.add_argument(
        "--format",
        choices=["table", "json", "names"],
        default="table",
        help="Output format (default: table).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scores = get_scores()
    if args.format == "json":
        print(json.dumps(scores, ensure_ascii=False))
    elif args.format == "names":
        for name in sorted({row["model"] for row in scores}):
            print(name)
    else:
        width = max([len("MODEL"), *(len(row["model"]) for row in scores)])
        fmt = f"{{:>4}}  {{:<{width}}}  {{:>6}}  {{:>6}}  {{:>4}}"
        print(fmt.format("#", "MODEL", "FINAL", "FIRST", "RUNS"))
        for row in scores:
            print(fmt.format(
                row["rank"], row["model"], f"{row['score']:.2f}",
                "" if row["first"] is None else f"{row['first']:.2f}", str(row["runs"] or ""),
            ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch the GameAtlas leaderboard: {exc}", file=sys.stderr)
        raise SystemExit(1)
