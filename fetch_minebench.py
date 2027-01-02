#!/usr/bin/env python3
"""
Fetch MineBench ratings from https://minebench.ai/leaderboard

MineBench (https://github.com/Ammaar-Alam/minebench, MIT) has a model build a
prompt ("a steampunk airship", "a medieval castle") as a voxel structure: the
answer is the list of blocks, so it tests whether a model can lay out a 3D
object in coordinates without seeing it. Visitors compare two builds of the same
prompt without knowing who made them, and the votes are fitted to a
Bradley-Terry rating. Every rated model has builds for the same 15 prompts.

The leaderboard is a Next.js page with the whole table in its served HTML (the
``self.__next_f`` flight payload, under ``initialData``). That page is what is
read. The site's JSON endpoint behind it, ``/api/leaderboard``, is off limits:
robots.txt disallows ``/api/``.

A row is kept with ``MIN_VOTES`` votes behind it, the bar fetch_arena.py uses,
and with a build for every active prompt.

Labels carry no reasoning effort. OpenAI models appear as "GPT 6.1 Sol Pro"
where the run used the API's pro mode. That is another configuration from the
one the other columns hold, so those names are mapped to ``__unmappable__``, as
on kernelbench.com and OpenRouter.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

from _fetch_checks import require_rows


SITE_URL = "https://minebench.ai"
LEADERBOARD_URL = f"{SITE_URL}/leaderboard"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# Fewest votes a row needs, as on Arena's rating boards (fetch_arena.MIN_VOTES).
MIN_VOTES = 500
# The ratings span 515-2271. Outside this the field carries something else.
RATING_BOUNDS = (0.0, 4000.0)

_FLIGHT_RE = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
_DATA_KEY = '"initialData":'


def fetch_html(url: str = LEADERBOARD_URL, retries: int = 3, delay: float = 2.0) -> str:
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


def leaderboard_models(page_html: str) -> list[dict]:
    """The leaderboard's model entries, out of the page's flight payload."""
    text = "".join(json.loads(chunk) for chunk in _FLIGHT_RE.findall(page_html))
    decoder = json.JSONDecoder()
    start = text.find(_DATA_KEY)
    while start != -1:
        try:
            data, _ = decoder.raw_decode(text, start + len(_DATA_KEY))
        except ValueError:
            data = None
        if isinstance(data, dict) and isinstance(data.get("models"), list):
            return [entry for entry in data["models"] if isinstance(entry, dict)]
        start = text.find(_DATA_KEY, start + 1)
    raise ValueError(
        f"{LEADERBOARD_URL}: no initialData with a models list in the page -- "
        "the layout changed; refusing to report an empty board."
    )


def parse_rows(page_html: str) -> list[dict]:
    rows = []
    for entry in leaderboard_models(page_html):
        name = entry.get("displayName")
        rating = entry.get("eloRating")
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(rating, bool) or not isinstance(rating, (int, float)):
            continue
        if not RATING_BOUNDS[0] <= rating <= RATING_BOUNDS[1]:
            raise ValueError(
                f"{LEADERBOARD_URL}: {name!r} has a rating of {rating}, outside "
                f"{RATING_BOUNDS[0]:g}-{RATING_BOUNDS[1]:g} -- the field changed meaning."
            )
        votes = sum(entry.get(field) or 0 for field in ("winCount", "lossCount", "drawCount"))
        covered, active = entry.get("coveredPrompts"), entry.get("activePrompts")
        if votes < MIN_VOTES or (covered is not None and active is not None and covered < active):
            print(
                f"  skipped {name}: {votes} vote(s), {covered}/{active} prompts",
                file=sys.stderr,
            )
            continue
        rows.append(
            {
                "model": re.sub(r"\s+", " ", name).strip(),
                "score": round(float(rating)),
                "interval": entry.get("ci95"),
                "votes": votes,
                "prompts": active,
                "rank": entry.get("rank"),
            }
        )
    rows.sort(key=lambda row: (-row["score"], row["model"]))
    return rows


def get_scores() -> list[dict]:
    """Keys: model (the board's label: the mapping key), score (the rating),
    interval (its 95% half-width), votes, prompts (rated per model), rank."""
    print(f"Fetching {LEADERBOARD_URL} ...", file=sys.stderr)
    scores = parse_rows(fetch_html())
    print(f"  parsed {len(scores)} MineBench row(s)", file=sys.stderr)
    require_rows(scores, LEADERBOARD_URL)
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch MineBench ratings.")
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
        fmt = f"{{:>4}}  {{:<{width}}}  {{:>6}}  {{:>5}}  {{:>6}}"
        print(fmt.format("#", "MODEL", "RATING", "±", "VOTES"))
        for row in scores:
            print(fmt.format(
                str(row["rank"] or ""), row["model"], row["score"],
                "" if row["interval"] is None else str(row["interval"]), row["votes"],
            ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch the MineBench leaderboard: {exc}", file=sys.stderr)
        raise SystemExit(1)
