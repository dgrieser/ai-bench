#!/usr/bin/env python3
"""
Fetch Design Arena ratings for game development and 3D, from OpenRouter's API.

Design Arena (https://www.designarena.ai) shows people what several models made
from one prompt and asks which they prefer. Each category is its own arena with
its own Elo-style rating. Four of them are about making games or 3D content:

  * ``design_arena_gamedev``  "models / gamedev": an HTML game, written in one
                              answer without tools.
  * ``design_arena_3d``       "models / 3d": a 3D design in HTML, same setup.
  * ``design_arena_godot``    "agents / godotgamedev": a game in the Godot
                              engine, built by the model working as an agent.
  * ``design_arena_blender``  "agents / blender3d": a 3D model built by an agent
                              that writes Blender Python, shown as an exported GLB.

**Why OpenRouter.** Design Arena's terms prohibit automated access to its own
site, so nothing here requests it. OpenRouter carries the ratings in its public
model catalogue (``GET /api/v1/models``, documented and open without a key), as
``benchmarks.design_arena`` on each model: arena, category, elo, win_rate, rank.
That is what this script reads, so a score is credited to the model's page on
OpenRouter, which shows the same numbers, and ranks as second-hand
(_precedence.RANK_ENDPOINT_RUN). Only models OpenRouter serves are in it.

The catalogue lists one model several times when it is sold in several variants
("x/y:batch", "x/y:free"). Those repeat the plain id's ratings, and a few lag
behind it, so only plain ids are read.

Two more categories fit the subject and are not read: ``agents/agenticgamedev``
(Three.js games by an agent) rates too few tracked models so far, and
``models/svg`` is 2D illustration.

The rows are keyed by OpenRouter's catalogue id, which
``model-name-mapping-openrouter-to-artificialanalysis.json`` already maps
(update_openrouter_mapping.py reviews the whole catalogue), so this source has
no mapping file of its own.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error

import fetch_openrouter
from _fetch_checks import require_rows


# What is read, and what a score is credited to: see "Why OpenRouter" above.
MODELS_API_URL = fetch_openrouter.MODELS_API_URL
MODEL_PAGE_URL = fetch_openrouter.MODEL_PAGE_URL

# column -> (arena, category) as the catalogue names them
CATEGORIES: dict[str, tuple[str, str]] = {
    "design_arena_gamedev": ("models", "gamedev"),
    "design_arena_3d": ("models", "3d"),
    "design_arena_godot": ("agents", "godotgamedev"),
    "design_arena_blender": ("agents", "blender3d"),
}

# The ratings sit around 1200 and span 700-1650. Outside this the field carries
# something else, a win rate or a rank for instance.
ELO_BOUNDS = (300.0, 3000.0)


def is_variant(model_id: str) -> bool:
    return ":" in model_id


def parse_catalogue(payload: object) -> list[dict]:
    """One row per model and category read, best rating first within a category.

    Raises when a category has no rated model at all: a renamed category would
    otherwise read as every model having lost its score.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ValueError(
            f"{MODELS_API_URL} did not return a data list -- the API changed; "
            "refusing to report an empty catalogue."
        )
    wanted = {pair: key for key, pair in CATEGORIES.items()}
    by_key: dict[str, list[dict]] = {key: [] for key in CATEGORIES}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id or is_variant(model_id):
            continue
        ratings = (entry.get("benchmarks") or {}).get("design_arena") or []
        for rating in ratings:
            if not isinstance(rating, dict):
                continue
            key = wanted.get((rating.get("arena"), rating.get("category")))
            elo = rating.get("elo")
            if key is None or isinstance(elo, bool) or not isinstance(elo, (int, float)):
                continue
            if not ELO_BOUNDS[0] <= elo <= ELO_BOUNDS[1]:
                raise ValueError(
                    f"{MODELS_API_URL}: {model_id} has a {key} rating of {elo}, outside "
                    f"{ELO_BOUNDS[0]:g}-{ELO_BOUNDS[1]:g} -- the field changed meaning."
                )
            by_key[key].append(
                {
                    "key": key,
                    "model": model_id,
                    "score": round(float(elo)),
                    "win_rate": rating.get("win_rate"),
                    "rank": rating.get("rank"),
                    "source": MODEL_PAGE_URL.format(model=model_id),
                }
            )
    for key, rows in by_key.items():
        arena, category = CATEGORIES[key]
        require_rows(rows, MODELS_API_URL, what=f"Design Arena {arena}/{category} ratings")
        rows.sort(key=lambda row: (-row["score"], row["model"]))
    return [row for rows in by_key.values() for row in rows]


def get_scores() -> list[dict]:
    """Rows for every column. Keys: key (the llm.json column), model (the
    OpenRouter catalogue id: the mapping key), score (the rating), win_rate (%),
    rank (Design Arena's own, over all its models), source (the page credited)."""
    print(f"Fetching {MODELS_API_URL} ...", file=sys.stderr)
    rows = parse_catalogue(json.loads(fetch_openrouter.fetch_text(MODELS_API_URL)))
    for key in CATEGORIES:
        print(f"  {key}: {sum(row['key'] == key for row in rows)} model(s)", file=sys.stderr)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Design Arena game and 3D ratings from OpenRouter's catalogue."
    )
    parser.add_argument(
        "--board", choices=["all", *CATEGORIES], default="all", help="Column to read (default: all)."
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
    scores = [row for row in get_scores() if args.board in ("all", row["key"])]
    if args.format == "json":
        print(json.dumps(scores, ensure_ascii=False))
    elif args.format == "names":
        for name in sorted({row["model"] for row in scores}):
            print(name)
    else:
        width = max([len("MODEL"), *(len(row["model"]) for row in scores)])
        fmt = f"{{:<22}}  {{:>4}}  {{:<{width}}}  {{:>5}}  {{:>6}}"
        print(fmt.format("COLUMN", "#", "MODEL", "ELO", "WIN %"))
        for row in scores:
            print(fmt.format(
                row["key"], str(row["rank"] or ""), row["model"], row["score"],
                "" if row["win_rate"] is None else str(row["win_rate"]),
            ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch OpenRouter's catalogue: {exc}", file=sys.stderr)
        raise SystemExit(1)
