#!/usr/bin/env python3
"""
Fetch BlenderWorld scores from https://blenderworld.github.io/

BlenderWorld (Alibaba and Zhejiang University, https://arxiv.org/abs/2610.23986)
has an agent turn a real-world brief into an editable Blender project: 223 tasks,
78 briefed in text, 130 with images and 15 with video, over architecture,
characters, products, animation, game assets and more. The overall score is half
rubric (2,651 yes/no requirements, checked in the project file and the renders)
and half the quality of eight visual dimensions. GPT-5.6-terra is the judge; the
authors report that it agrees with the majority of three people on 83% of pairs.

"Overall" is stored, the mean over all 223 tasks. A failed task counts as zero.

The page is static and draws its table from ``data/site-data.js``, one
``window.BLENDERWORLD = {...}`` object with a ``models`` list. The numbers are
the paper's frozen runs of October 2026, so the board moves only when the
authors add models.

Labels are short and carry no reasoning effort: "Opus-5" is Claude Opus 5.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

from _fetch_checks import check_percentages, require_rows


LEADERBOARD_URL = "https://blenderworld.github.io/"
DATA_URL = f"{LEADERBOARD_URL}data/site-data.js"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

_DATA_RE = re.compile(r"window\.BLENDERWORLD\s*=\s*")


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


def parse_data(script: str) -> dict:
    match = _DATA_RE.search(script)
    if match is None:
        raise ValueError(f"{DATA_URL}: no window.BLENDERWORLD object -- the layout changed.")
    data, _ = json.JSONDecoder().raw_decode(script, match.end())
    return data


def parse_rows(data: dict) -> list[dict]:
    rows = []
    for entry in data.get("models") or []:
        name, score = entry.get("name"), entry.get("score")
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue
        # Overall = 0.5 rubric + 0.5 dimension. A mismatch means one of the
        # three now carries something else.
        rubric, dimension = entry.get("rubric"), entry.get("dimension")
        if rubric is not None and dimension is not None and abs((rubric + dimension) / 2 - score) > 0.11:
            raise ValueError(
                f"{DATA_URL}: {name!r} scores {score}, but half rubric ({rubric}) and half "
                f"dimension ({dimension}) is {(rubric + dimension) / 2:.2f} -- the score changed meaning."
            )
        rows.append(
            {
                "model": name.strip(),
                "score": float(score),
                "text": entry.get("text"),
                "multimodal": entry.get("mm"),
                "rank": entry.get("rank"),
                "tasks": data.get("tasks"),
            }
        )
    rows.sort(key=lambda row: (-row["score"], row["model"]))
    return rows


def get_scores() -> list[dict]:
    """Keys: model (the board's label: the mapping key), score (Overall), text
    and multimodal (its two parts), rank, tasks."""
    print(f"Fetching {DATA_URL} ...", file=sys.stderr)
    scores = parse_rows(parse_data(fetch_text()))
    print(f"  parsed {len(scores)} BlenderWorld row(s)", file=sys.stderr)
    require_rows(scores, DATA_URL)
    check_percentages(scores, DATA_URL)
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch BlenderWorld leaderboard scores (Overall).")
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
        fmt = f"{{:>4}}  {{:<{width}}}  {{:>7}}  {{:>5}}  {{:>5}}"
        print(fmt.format("#", "MODEL", "OVERALL", "TEXT", "MM"))
        for row in scores:
            print(fmt.format(
                str(row["rank"] or ""), row["model"], f"{row['score']:.1f}",
                str(row["text"] or ""), str(row["multimodal"] or ""),
            ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch the BlenderWorld leaderboard: {exc}", file=sys.stderr)
        raise SystemExit(1)
