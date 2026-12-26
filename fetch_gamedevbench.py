#!/usr/bin/env python3
"""
Fetch GameDevBench pass rates from https://waynechi.com/gamedevbench/

GameDevBench (Carnegie Mellon and Princeton, ICML 2026) asks whether a coding
agent can do game development in a real engine: 333 tasks in Godot projects,
derived from web and video tutorials and spread over 2D graphics and animation,
3D graphics and animation, user interface and gameplay logic. A task edits
scenes, shaders, sprites and scripts of an existing project, and is graded by
tests written in Godot's own scripting framework, not by a model judge.

The project page carries the only board there is, one bar per run, rendered
into the served HTML. Its footnote states what a bar is: "pass@1 (%) on all 333
tasks -- best multimodal feedback configuration per model, in its best
harness". So the harness differs from row to row (Claude Code, Codex, Kimi
Code, OpenCode, OpenHands, ...) and so does whether the agent was given editor
screenshots, a gameplay video, or both. The harness is reported as ``agent``.

Rows name an effort where the run set one, in either bracket --
"claude-opus-5.5 (xhigh)", "muse-spark-1.2 [high]" -- and several efforts of one
model are several rows. The label is reported as published, beside
``base_model`` (the label with the effort removed: the mapping key, so one
answer covers every effort of a model), ``effort`` and ``effort_rank``. The
benchmark's runner leaves the effort at the provider's default unless it is
given one, so a bare label is the default run and ranks below any named effort.
The ingest keeps each model's highest-effort run (_effort.py).

The model name is read as what is left of the label once the rank, the harness
and the "New" badge are taken out of it, because the page wraps the name in a
``gdb-model-name`` span on some rows and leaves it bare on others. Reading the
span alone would silently drop every bare row.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request

from _effort import EFFORT_ORDER, effort_rank, split_effort
from _fetch_checks import check_percentages, require_rows


SITE_URL = "https://waynechi.com"
LEADERBOARD_URL = f"{SITE_URL}/gamedevbench/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# One bar per run. The class also appears in the page's stylesheet, so the rows
# are found by the element that carries it.
_ROW_START_RE = re.compile(r'<div class="gdb-bar-row\b', re.IGNORECASE)
_LABEL_RE = re.compile(r'<div class="gdb-bar-label">(.*?)</div>', re.DOTALL | re.IGNORECASE)
_RANK_RE = re.compile(r'<span class="gdb-rank">(.*?)</span>', re.DOTALL | re.IGNORECASE)
_HARNESS_RE = re.compile(r'<span class="harness">(.*?)</span>', re.DOTALL | re.IGNORECASE)
_BADGE_RE = re.compile(r'<span class="gdb-new-badge">.*?</span>', re.DOTALL | re.IGNORECASE)
_SCORE_RE = re.compile(r'<div class="gdb-bar-score">(.*?)</div>', re.DOTALL | re.IGNORECASE)
_BAR_RE = re.compile(
    r'<div class="gdb-bar-fill"[^>]*\bwidth:\s*([0-9.]+)%', re.DOTALL | re.IGNORECASE
)
_TAG_RE = re.compile(r"<[^>]+>")
# "70.6% <span class="ci">±4.9</span>": the score is the number with the sign,
# the interval the one after the plus-minus.
_PERCENT_RE = re.compile(r"(-?[0-9]+(?:\.[0-9]+)?)\s*%")
_INTERVAL_RE = re.compile(r"±\s*([0-9]+(?:\.[0-9]+)?)")
# "muse-spark-1.2 [high]" -> the parenthetical _effort.split_effort reads. Only
# a known effort is rewritten; any other bracket stays part of the name.
_BRACKET_EFFORT_RE = re.compile(
    r"\[(" + "|".join(EFFORT_ORDER) + r")\]\s*$", re.IGNORECASE
)
# "pass@1 (%) on all 333 tasks" in the footnote under the bars.
_FOOTNOTE_RE = re.compile(r"pass@1\s*\(%\)\s*on all\s+([0-9]+)\s+tasks", re.IGNORECASE)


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


def _text(markup: str) -> str:
    text = html.unescape(_TAG_RE.sub(" ", markup))
    return re.sub(r"\s+", " ", text).strip()


def task_count(page_html: str) -> int | None:
    """Tasks behind every bar, from the footnote that also names the metric.

    None when the footnote no longer says "pass@1 (%) on all N tasks", which is
    how test_versions_boards.py notices that the bars changed meaning.
    """
    match = _FOOTNOTE_RE.search(_text(page_html))
    return int(match.group(1)) if match else None


def parse_row(row_html: str) -> dict | None:
    """One bar as a dict, or None for a row that prints no score.

    Raises when a row has a score and no readable name, and when the printed
    number and the bar drawn for it disagree: the bar's width is the same pass
    rate, so a mismatch means one of them now carries something else.
    """
    score_match = _SCORE_RE.search(row_html)
    score_text = _text(score_match.group(1)) if score_match else ""
    percent = _PERCENT_RE.search(score_text)
    if percent is None:
        return None
    score = float(percent.group(1))

    label_match = _LABEL_RE.search(row_html)
    label = label_match.group(1) if label_match else ""
    rank = _RANK_RE.search(label)
    harness = _HARNESS_RE.search(label)
    model = _text(_BADGE_RE.sub(" ", _HARNESS_RE.sub(" ", _RANK_RE.sub(" ", label))))
    if not model:
        raise ValueError(
            f"{LEADERBOARD_URL}: a bar scored {score}% has no readable model name -- "
            "the label markup changed."
        )

    bar = _BAR_RE.search(row_html)
    if bar is not None and abs(float(bar.group(1)) - score) > 0.051:
        raise ValueError(
            f"{LEADERBOARD_URL}: {model!r} prints {score}% but its bar is drawn at "
            f"{bar.group(1)}% -- the board changed what one of them carries."
        )

    base_model, effort = split_effort(_BRACKET_EFFORT_RE.sub(r"(\1)", model))
    interval = _INTERVAL_RE.search(score_text)
    rank_text = _text(rank.group(1)) if rank else ""
    return {
        "model": model,
        "base_model": base_model,
        "effort": effort,
        "effort_rank": effort_rank(effort),
        "agent": (_text(harness.group(1)).strip("[] ") or None) if harness else None,
        "score": score,
        "interval": float(interval.group(1)) if interval else None,
        "rank": int(rank_text) if rank_text.isdigit() else None,
    }


def parse_rows(page_html: str) -> list[dict]:
    starts = [match.start() for match in _ROW_START_RE.finditer(page_html)]
    rows = []
    for start, end in zip(starts, [*starts[1:], len(page_html)]):
        row = parse_row(page_html[start:end])
        if row is not None:
            rows.append(row)
    return rows


def get_scores() -> list[dict]:
    """Return a list of score dicts for the GameDevBench leaderboard.

    Keys: model (the published label, effort included), base_model (the label
    without it: the mapping key), effort, effort_rank, agent (the harness the
    run used), score (pass@1 %), interval (the 95% confidence half-width the
    board prints), rank (the board's own position), tasks.
    """
    print(f"Fetching {LEADERBOARD_URL} ...", file=sys.stderr)
    page = fetch_html()
    tasks = task_count(page)
    scores = [{**row, "tasks": tasks} for row in parse_rows(page)]
    print(
        f"  parsed {len(scores)} GameDevBench row(s)"
        + (f" over {tasks} tasks" if tasks else ""),
        file=sys.stderr,
    )
    require_rows(scores, LEADERBOARD_URL)
    check_percentages(scores, LEADERBOARD_URL)
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch GameDevBench leaderboard scores (pass@1 %)."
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
        # The mapping is keyed by model, not by run: one name per model.
        for name in sorted({entry["base_model"] for entry in scores}):
            print(name)
    else:
        width = max([len("MODEL"), *(len(e["model"]) for e in scores)])
        fmt = f"{{:>4}}  {{:<{width}}}  {{:>6}}  {{:>5}}  {{}}"
        print(fmt.format("#", "MODEL", "PASS@1", "±", "HARNESS"))
        for entry in scores:
            print(
                fmt.format(
                    "" if entry["rank"] is None else str(entry["rank"]),
                    entry["model"],
                    f"{entry['score']:.1f}%",
                    "" if entry["interval"] is None else f"{entry['interval']:.1f}",
                    entry.get("agent") or "",
                )
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (urllib.error.URLError, OSError) as exc:
        print(
            f"error: could not fetch the GameDevBench leaderboard: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
