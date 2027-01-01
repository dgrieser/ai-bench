#!/usr/bin/env python3
"""
Fetch LLM 3D Worlds Arena ratings from
https://huggingface.co/spaces/3d-arena/llm-3d-worlds-arena

Each language model gets a scene description (48 cases with a caption and, for
some entries, a starter image, plus one Boeing 747 from text alone) and writes a
program that builds it as a 3D world and exports a GLB file. Visitors walk
through two worlds built for the same case, without knowing who made them, and
vote. The votes are fitted into a regularized Bradley-Terry rating centred on
1000, with a 95% interval from resampling the voters.

Every model builds the whole set twice, once in Blender Python and once in
three.js JavaScript, and the board ranks the two as separate entries. They are
separate columns here too. The builder moves a model by up to about 200 points, and by
different amounts, so one number per model would either mix two measurements or
pick the flattering one:

* ``worlds_arena_blender`` -- "<model> + Blender"
* ``worlds_arena_threejs`` -- "<model> + three.js"

New entries are listed from their first votes, so an entry is read only once its
95% interval is no wider than MAX_INTERVAL. The board spans about 800 points.

The Space serves the board as JSON from ``/api/v2/leaderboard``, the request its
own page makes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request

from _fetch_checks import require_rows


LEADERBOARD_URL = "https://huggingface.co/spaces/3d-arena/llm-3d-worlds-arena"
DATA_URL = "https://3d-arena-llm-3d-worlds-arena.hf.space/api/v2/leaderboard?track=llm"

# The builder, as the board writes it after the model's name -> column.
BUILDERS: dict[str, str] = {
    "Blender": "worlds_arena_blender",
    "three.js": "worlds_arena_threejs",
}

# Rating points from the bottom of an entry's 95% interval to its top.
MAX_INTERVAL = 200

RATING_BOUNDS = (-1000, 3000)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def fetch_text(url: str = DATA_URL, retries: int = 3, delay: float = 2.0) -> str:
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


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_rows(board: dict) -> list[dict]:
    """Every entry of the board, settled or not, best first."""
    rows = []
    for entry in board.get("rows") or []:
        name, score = entry.get("name"), entry.get("score")
        interval = entry.get("confidence_95") or []
        if not isinstance(name, str) or not _number(score):
            continue
        if len(interval) != 2 or not all(_number(bound) for bound in interval):
            continue
        model, _, builder = name.rpartition(" + ")
        key = BUILDERS.get(builder)
        if key is None or not model.strip():
            print(f"  skipping {name!r}: no column for that builder", file=sys.stderr)
            continue
        if not RATING_BOUNDS[0] <= score <= RATING_BOUNDS[1]:
            raise ValueError(f"{DATA_URL}: {name!r} is rated {score}, outside {RATING_BOUNDS}.")
        rows.append(
            {
                "key": key,
                "model": model.strip(),
                "score": float(score),
                "interval": round(interval[1] - interval[0], 2),
                "votes": entry.get("votes"),
                "cases": entry.get("coverage"),
            }
        )
    rows.sort(key=lambda row: (row["key"], -row["score"], row["model"]))
    return rows


def settled(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["interval"] <= MAX_INTERVAL]


def get_scores() -> list[dict]:
    """Keys: key (the column), model (the board's name without the builder: the
    mapping key), score, interval, votes, cases."""
    print(f"Fetching {DATA_URL} ...", file=sys.stderr)
    everything = parse_rows(json.loads(fetch_text()))
    scores = settled(everything)
    print(
        f"  parsed {len(everything)} LLM 3D Worlds Arena entries, "
        f"{len(scores)} with an interval of at most {MAX_INTERVAL} points",
        file=sys.stderr,
    )
    for key in BUILDERS.values():
        require_rows([row for row in scores if row["key"] == key], f"{DATA_URL} ({key})")
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch LLM 3D Worlds Arena ratings, one column per builder."
    )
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
        fmt = f"{{:<22}}  {{:<{width}}}  {{:>6}}  {{:>8}}  {{:>5}}"
        print(fmt.format("COLUMN", "MODEL", "RATING", "INTERVAL", "VOTES"))
        for row in scores:
            print(fmt.format(
                row["key"], row["model"], f"{row['score']:.0f}",
                f"{row['interval']:.0f}", str(row["votes"] or ""),
            ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch the LLM 3D Worlds Arena board: {exc}", file=sys.stderr)
        raise SystemExit(1)
