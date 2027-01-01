#!/usr/bin/env python3
"""
Fetch Hy3DUniverse scores from https://gpz12138.github.io/hy3duniverse/

Hy3DUniverse (Tencent's Hunyuan team and Tsinghua University,
https://arxiv.org/abs/2612.42043) tests coding agents on 3D creation in three
environments: single assets, scenes and interactive content, built in Three.js
(20 tasks), Blender (15) and Unreal Engine (10). Each agent gets one attempt per
task. A submission scores 0 if it misses a prerequisite; otherwise up to 50
points for content and 50 for visual quality, less deductions, from automated
tests and a vision-language model answering a rubric with the agent's name
hidden.

"Mean" is stored: the mean over the board's 45 tasks, each counted once. The
full benchmark has 328 tasks; the board and the paper's table use this subset.
The paper also scores Tencent's own Hy4 and Hy4 Flash, which the board does not
list, so they have no value here.

The page is one static file that carries its numbers in a script, as
``"board":{"agents":[...]}``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

from _fetch_checks import check_percentages, require_rows


LEADERBOARD_URL = "https://gpz12138.github.io/hy3duniverse/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

_BOARD_MARKER = '"board":'
ENVIRONMENTS = ("threejs", "blender", "ue")


def fetch_text(url: str = LEADERBOARD_URL, retries: int = 3, delay: float = 2.0) -> str:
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


def parse_board(page: str) -> dict:
    start = page.find(_BOARD_MARKER + '{"agents":')
    if start < 0:
        raise ValueError(f"{LEADERBOARD_URL}: no board object in the page -- the layout changed.")
    board, _ = json.JSONDecoder().raw_decode(page, start + len(_BOARD_MARKER))
    return board


def task_count(board: dict) -> int:
    return sum((board.get("tasks") or {}).get(name) or 0 for name in ENVIRONMENTS)


def parse_rows(board: dict) -> list[dict]:
    tasks = {name: (board.get("tasks") or {}).get(name) or 0 for name in ENVIRONMENTS}
    total = sum(tasks.values())
    rows = []
    for entry in board.get("agents") or []:
        name, score = entry.get("agent"), entry.get("mean")
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue
        if entry.get("completed") != total:
            print(
                f"  skipping {name!r}: {entry.get('completed')} of {total} tasks run",
                file=sys.stderr,
            )
            continue
        # The mean weights the environments by their task counts. A mismatch
        # means one of the four numbers now carries something else.
        expected = sum(tasks[env] * entry[env] for env in ENVIRONMENTS) / total
        if abs(expected - score) > 0.05:
            raise ValueError(
                f"{LEADERBOARD_URL}: {name!r} scores {score}, but its environments average "
                f"{expected:.2f} over {total} tasks -- the score changed meaning."
            )
        rows.append(
            {
                "model": name.strip(),
                "score": float(score),
                **{env: entry[env] for env in ENVIRONMENTS},
                "rank": entry.get("rank"),
                "tasks": total,
            }
        )
    rows.sort(key=lambda row: (-row["score"], row["model"]))
    return rows


def get_scores() -> list[dict]:
    """Keys: model (the board's label: the mapping key), score (the mean),
    threejs, blender and ue (its parts), rank, tasks."""
    print(f"Fetching {LEADERBOARD_URL} ...", file=sys.stderr)
    scores = parse_rows(parse_board(fetch_text()))
    print(f"  parsed {len(scores)} Hy3DUniverse row(s)", file=sys.stderr)
    require_rows(scores, LEADERBOARD_URL)
    check_percentages(scores, LEADERBOARD_URL)
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Hy3DUniverse leaderboard scores (mean).")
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
        fmt = f"{{:>4}}  {{:<{width}}}  {{:>6}}  {{:>7}}  {{:>7}}  {{:>6}}"
        print(fmt.format("#", "MODEL", "MEAN", "THREEJS", "BLENDER", "UNREAL"))
        for row in scores:
            print(fmt.format(
                str(row["rank"] or ""), row["model"], f"{row['score']:.2f}",
                f"{row['threejs']:.2f}", f"{row['blender']:.2f}", f"{row['ue']:.2f}",
            ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch the Hy3DUniverse leaderboard: {exc}", file=sys.stderr)
        raise SystemExit(1)
