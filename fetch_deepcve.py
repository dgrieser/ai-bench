#!/usr/bin/env python3
"""
Fetch DeepCVE scores from https://deepcve.generalanalysis.com

DeepCVE (General Analysis, published 2026-12-03) asks an agent to patch a real,
previously undisclosed vulnerability: the bug is localised and comes with
reproduction steps, and a patch scores only if it restores the stated security
property while keeping every benign behaviour and compatibility guarantee. 110
tasks across ~17 languages, 60 of them public and 50 private.

The leaderboard is the maintainers' own run of every model, but each lab's model
runs in that lab's agent harness (codex, claude-code, antigravity-cli,
grok-build, muse-code) and every open-weight model in mini-swe-agent. The
harness is kept on each row; it is not part of the column.

The page is a static Next.js build that inlines the chart's data in its React
Server Components payload: a ``performance`` object holding one point per
(model, reasoning effort) over the full 110-task set, with ``reward`` (mean
reward, the board's headline) and ``passRate`` (share of attempts with reward
> 0.5) as fractions. This reads every point; update.py keeps each model's best
one, which is what the board's default "Best effort" view ranks.

Only ``reward`` is stored. Pass rate is the same attempts thresholded at 0.5,
so a column of its own would rank the same runs twice. A point scored on fewer
than the full task set (the board carries one at 109 of 110) is dropped rather
than ranked against full runs, and a task total other than TASKS stops the read:
that is a different task set under the same name.

The 60-task public subset is not on this page. It is what General Analysis
reports on Hugging Face model cards (``GeneralAnalysis/deepcve-public``), and
goes in the separate ``deepcve_public`` column through the Hugging Face mapping.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from _fetch_checks import check_percentages, require_rows


KEY = "deepcve"
URL = "https://deepcve.generalanalysis.com/"
TASKS = 110

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# One RSC payload chunk per script tag: self.__next_f.push([1,"<json string>"]).
_CHUNK_RE = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', re.S)
_PERFORMANCE = '"performance":'


def fetch_html(url: str = URL, retries: int = 3, delay: float = 2.0) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8")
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


def performance(page: str) -> dict[str, Any]:
    """The board's ``performance`` object, out of the page's RSC payload."""
    payload = "".join(json.loads(chunk) for chunk in _CHUNK_RE.findall(page))
    at = payload.find(_PERFORMANCE)
    if at < 0:
        raise ValueError(f"no leaderboard data in {URL} -- the page layout changed")
    start = at + len(_PERFORMANCE)
    while start < len(payload) and payload[start].isspace():
        start += 1
    try:
        value, _end = json.JSONDecoder().raw_decode(payload, start)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{URL}: unreadable leaderboard data ({exc})") from exc
    if not isinstance(value, dict) or not isinstance(value.get("points"), list):
        raise ValueError(f"{URL}: 'performance' carries no points list")
    return value


def check_task_set(perf: dict[str, Any]) -> None:
    total = (perf.get("taskCoverage") or {}).get("total")
    if total != TASKS:
        raise ValueError(
            f"{URL} states {total!r} tasks, not {TASKS} -- the task set changed under "
            "the same name; refusing to file it under this column."
        )


def parse_rows(perf: dict[str, Any]) -> list[dict]:
    check_task_set(perf)
    rows: list[dict] = []
    for point in perf["points"]:
        if not isinstance(point, dict) or not isinstance(point.get("model"), str):
            continue
        reward = point.get("reward")
        if not isinstance(reward, (int, float)) or isinstance(reward, bool):
            continue
        if point.get("scoredTasks") != TASKS:
            continue
        pass_rate = point.get("passRate")
        harnesses = point.get("harnesses") or []
        rows.append(
            {
                "key": KEY,
                "model": point["model"].strip(),
                "effort": point.get("effort"),
                "agent": ", ".join(h for h in harnesses if isinstance(h, str)) or None,
                "score": round(float(reward) * 100, 2),
                "pass_rate": round(float(pass_rate) * 100, 2)
                if isinstance(pass_rate, (int, float)) and not isinstance(pass_rate, bool)
                else None,
                "trials": point.get("scoredTrials"),
                "cost": point.get("cost"),
                "snapshot": perf.get("snapshot"),
            }
        )
    return rows


def get_scores(fetch=fetch_html) -> list[dict]:
    """One dict per (model, effort) point over the full task set.

    Keys: key, model (the board's model id, e.g. "glm-5.3"), effort, agent (the
    harness), score (mean reward, %), pass_rate (%), trials, cost, snapshot,
    rank (by score, among all points).
    """
    print(f"Fetching {URL} ...", file=sys.stderr)
    rows = parse_rows(performance(fetch(URL)))
    require_rows(rows, URL)
    check_percentages(rows, URL)
    rows.sort(key=lambda r: -r["score"])
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    print(f"  {len(rows)} leaderboard points", file=sys.stderr)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch DeepCVE scores (mean reward, every model and effort) from deepcve.generalanalysis.com."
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
        for name in sorted({entry["model"] for entry in scores}):
            print(name)
    else:
        width = max((len(e["model"]) for e in scores), default=5)
        print(f"{'MODEL':<{width}}  {'EFFORT':<7}  {'REWARD':>6}  {'PASS':>6}  HARNESS")
        for e in scores:
            print(
                f"{e['model']:<{width}}  {e.get('effort') or '':<7}  {e['score']:>6}  "
                f"{e.get('pass_rate') if e.get('pass_rate') is not None else '':>6}  {e.get('agent') or ''}"
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch the DeepCVE leaderboard: {exc}", file=sys.stderr)
        raise SystemExit(1)
