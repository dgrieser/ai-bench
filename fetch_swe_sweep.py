#!/usr/bin/env python3
"""
Fetch SWE-sweep bug-resolution rates from https://swesweep.com

SWE-sweep (Meta Superintelligence Labs with Harvard, UW and Stanford -- the
SWE-bench / mini-SWE-agent authors, 2026) asks whether an agent can find and
fix bugs nobody has reported yet. The agent gets a real repository at a commit
where many known bugs coexist and a broad instruction to find and fix as many as
it can -- no issue text, no file names, no hint about the kind of bug or where
it is. 100 repositories in 22 languages and 4,068 reference bugs, each one
confirmed by an upstream fix and graded by that fix's hidden fail-to-pass tests.
If the agent's patch breaks the repository's own original test suite, the
whole repository scores zero. Every published run is the maintainers' own,
in mini-SWE-agent; public submissions are announced but not yet open.

**The score is the board's Bugs resolved**: the micro-average over every
reference bug in the benchmark, i.e. bugs resolved / 4,068. The table prints it
to one decimal ("0.7%"); the cell's ``data-val`` carries the same quantity as an
unrounded fraction (0.00713 = 29 of 4,068), and that is what is read, because
the field sits near the floor -- every open-weight row is between 0.5% and
1.7% -- and one decimal would call 29 bugs and 27 bugs a tie. The printed cell is
still read and must agree with ``data-val`` to its own rounding, so a board that
starts publishing a different quantity in one of the two places is refused
rather than read. ``bugs`` is the resolved count back out of the fraction.

**The denominator is every bug, run or not.** Not every row covers all 100
repositories (Astra 6 was run on 93; several open-weight rows on about 98), and
the board still divides by all 4,068, so a repository a model was not run on
counts as zero bugs resolved for it. That is the number the board ranks by and
the one stored here; this script does not re-derive a per-evaluated-repository
rate the maintainers do not publish.

**Effort.** Many models appear once per reasoning effort -- "Luna 5.6",
"Luna 5.6 (high)", "Luna 5.6 (xhigh)" -- and the ingest keeps the
*highest-effort* run of each model (update.fetch_swe_sweep_data), so every row
is reported with:

  * ``model``: the label as published, effort included;
  * ``base_model``: the label with an effort parenthetical removed, which is
    what the mapping file is keyed by, so one answer covers every effort of a
    model and a newly published effort needs no new answer;
  * ``effort``: the effort the run used, read from the label's parenthetical,
    else from the row's detail-page address (the board drops the label on
    some max runs: "Astra 6" is ``/model/astra-max/``, "Fable 5.1"
    ``/model/fable-max/``), else None;
  * ``effort_rank``: EFFORT_ORDER's position for it.

**A bare label is the model's default effort, and ranks lowest.** It is not
"max" the way an unlabelled row is on many boards. The board shows it: every
model with both a bare row and a labelled one scores lower bare and costs a
fraction as much -- Luna 5.6 0.52% at $4 for the whole run against 1.40%
(high) and 2.53% (xhigh); GPT-5.4 Mini 0.20% against 0.49% (high); Gemini 4
Neon 7.65% against 12.29% (xhigh). A model published bare only (Kimi K3,
Gemini 4 Carbon) was run at its default and nothing else, so that row is all
there is and it is kept.

An unrecognised parenthetical ("(0528)", "(preview)") is part of the name, not
an effort, and stays in ``base_model``. The model cell also carries the
provider under the name ("Astra 6" + "OpenAI"); that span is dropped from the
label and reported as ``provider``.

The page shares its template with programbench.com (same maintainers): one
``<table class="lb-table">`` with the board, rendered server-side. The separate
``/multi-agent/`` board is a different setup and is not read.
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

from _fetch_checks import check_percentages, require_rows


SITE_URL = "https://swesweep.com"
# The single-agent board, at the site root. /multi-agent/ is another setup and
# another table; it is never read into this column.
LEADERBOARD_URL = f"{SITE_URL}/"

# Reference bugs in the benchmark: the denominator of every row's score. The
# page itself says only "4.1k bugs"; the exact count is the paper's, and every
# published data-val is an integer number of bugs over it (test_swe_sweep.py).
TOTAL_BUGS = 4068

# The class the leaderboard table is rendered with. Picking the table by
# position would silently start reading something else the day a section moves.
LEADERBOARD_CLASS = "lb-table"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

_TABLE_RE = re.compile(r"<table[^>]*>(.*?)</table>", re.DOTALL | re.IGNORECASE)
_CELL_RE = re.compile(r"(<t[dh][^>]*>)(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
# Narrow-screen copies of a header label ("Bugs resolved" beside "Score"), and
# the provider printed under each model name. Both are dropped before a cell is
# read, so a column is named what the table calls it and a model what it is.
_MOBILE_LABEL_RE = re.compile(r'<span class="th-mobile">.*?</span>', re.DOTALL | re.IGNORECASE)
_PROVIDER_RE = re.compile(
    r'<span class="model-provider">(.*?)</span>', re.DOTALL | re.IGNORECASE
)
_DATA_VAL_RE = re.compile(r'\bdata-val="([^"]*)"', re.IGNORECASE)
# The cell prints "8.9<span class="pct">%</span>", so the sign is read after the
# markup is stripped.
_PERCENT_RE = re.compile(r"(-?[0-9]+(?:\.[0-9]+)?)\s*%")
_RANK_RE = re.compile(r"^([0-9]+)$")
# "Sol 5.6 (xhigh)" -> the effort half, kept beside the published label rather
# than removed from it.
_EFFORT_RE = re.compile(r"\(([^)]+)\)\s*$")
# Reasoning efforts, lowest first. None -- a row naming no effort, by label or
# by page address -- is the model's default and sorts below all of them (see
# the module docstring for the evidence).
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# "/model/astra-max/" -> "max": the effort a detail-page slug ends in.
_HREF_EFFORT_RE = re.compile(
    r"-(" + "|".join(EFFORT_ORDER) + r")/?$", re.IGNORECASE
)
# "100 repositories · 4.1k bugs · Updated November 2, 2026"
_UPDATED_RE = re.compile(r"Updated\s+([A-Z][a-z]+\.?\s+[0-9]{1,2},\s*[0-9]{4})")
_REPOS_RE = re.compile(r"([0-9]+)\s+repositories", re.IGNORECASE)
_HREF_RE = re.compile(r'\bdata-href="([^"]+)"', re.IGNORECASE)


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
    stripped = _PROVIDER_RE.sub(" ", _MOBILE_LABEL_RE.sub(" ", markup))
    text = _TAG_RE.sub(" ", html.unescape(stripped))
    return re.sub(r"\s+", " ", text).strip()


def select_leaderboard_table(page_html: str) -> str:
    """Body of the leaderboard table.

    Raises rather than falling back to the first table on the page: a layout
    change that moved the board would otherwise be read as every model's score
    disappearing at once.
    """
    for match in _TABLE_RE.finditer(page_html):
        opening = page_html[match.start() : match.start(1)]
        if LEADERBOARD_CLASS in opening:
            return match.group(1)
    raise ValueError(
        f"No <table class={LEADERBOARD_CLASS!r}> on {LEADERBOARD_URL} -- the page "
        "layout changed; refusing to guess which table is the leaderboard."
    )


def parse_rows(table_body: str) -> list[dict]:
    """Leaderboard rows as dicts keyed by the table's own header labels.

    Each value is (opening tag, inner markup), because the score is read from
    the cell's ``data-val`` attribute as well as from its text. ``_href`` holds
    the row's own detail page.
    """
    header: list[str] = []
    rows: list[dict] = []
    for tr_match in re.finditer(r"<tr([^>]*)>(.*?)</tr>", table_body, re.DOTALL | re.IGNORECASE):
        cells = _CELL_RE.findall(tr_match.group(2))
        if not cells:
            continue
        if not header:
            # The logo column has an empty header; naming it after a neighbour
            # would let it overwrite that neighbour's cell.
            header = [
                _text(inner).lower().strip("# ").strip() or f"column{i}"
                for i, (_, inner) in enumerate(cells)
            ]
            continue
        row = {header[i]: cells[i] for i in range(min(len(header), len(cells)))}
        href = _HREF_RE.search(tr_match.group(1))
        row["_href"] = href.group(1) if href else None
        rows.append(row)
    if not header:
        raise ValueError(f"The leaderboard table on {LEADERBOARD_URL} has no header row")
    for required in ("model", "bugs resolved"):
        if required not in header:
            raise ValueError(
                f"The leaderboard table on {LEADERBOARD_URL} has no {required!r} "
                f"column; it now reads: {', '.join(header)}"
            )
    return rows


def _cell_text(cell: tuple[str, str] | None) -> str:
    return _text(cell[1]) if cell else ""


def _provider(cell: tuple[str, str] | None) -> str | None:
    if not cell:
        return None
    match = _PROVIDER_RE.search(cell[1])
    if match is None:
        return None
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", html.unescape(match.group(1)))).strip() or None


def resolved_percent(cell: tuple[str, str]) -> float | None:
    """The Bugs resolved cell as a percentage, from data-val, checked against the print.

    None when the cell has no score at all. Raises when the two disagree: the
    printed value is data-val rounded to one decimal, and anything else means
    one of them now carries a different quantity.
    """
    opening, inner = cell
    printed_match = _PERCENT_RE.search(_text(inner))
    printed = float(printed_match.group(1)) if printed_match else None
    raw = _DATA_VAL_RE.search(opening)
    exact: float | None = None
    if raw is not None:
        try:
            exact = float(raw.group(1)) * 100
        except ValueError:
            exact = None
    if exact is None:
        return printed
    if printed is not None and abs(round(exact, 1) - printed) > 0.051:
        raise ValueError(
            f"{LEADERBOARD_URL}: a Bugs resolved cell prints {printed}% but its "
            f"data-val is {exact:.4f}% -- the board changed what one of them carries."
        )
    return round(exact, 4)


def split_effort(model: str) -> tuple[str, str | None]:
    """('Sol 5.6 (xhigh)') -> ('Sol 5.6', 'xhigh').

    Only a parenthetical that is a known effort is split off; anything else
    ('(0528)') stays part of the name and the effort is None.
    """
    match = _EFFORT_RE.search(model)
    if match is None:
        return model.strip(), None
    effort = match.group(1).strip().lower()
    if effort not in EFFORT_ORDER:
        return model.strip(), None
    return model[: match.start()].strip(), effort


def effort_of(model: str, href: str | None) -> str | None:
    """The run's effort: the label's, else the detail-page slug's, else None."""
    _, effort = split_effort(model)
    if effort is not None:
        return effort
    match = _HREF_EFFORT_RE.search(href or "")
    return match.group(1).lower() if match else None


def effort_rank(effort: str | None) -> int:
    """Position in EFFORT_ORDER, 1-based; 0 for the unlabelled default."""
    return 0 if effort is None else EFFORT_ORDER.index(effort) + 1


def board_updated(page_html: str) -> str | None:
    """The board's own "Updated November 2, 2026" note, as printed. Reported only."""
    match = _UPDATED_RE.search(_text(page_html[: page_html.find("<table")]))
    return match.group(1) if match else None


def repository_count(page_html: str) -> int | None:
    match = _REPOS_RE.search(_text(page_html[: page_html.find("<table")]))
    return int(match.group(1)) if match else None


def get_scores() -> list[dict]:
    """Return a list of score dicts for the SWE-sweep leaderboard.

    Keys: model (the published label, effort suffix included), base_model
    (the label without it: the mapping key), effort, effort_rank, provider, agent, score (Bugs resolved %, over all 4,068 bugs), bugs (the
    resolved count), rank (the board's own position), page (the row's detail
    page), updated (the board's own date note), repositories.
    """
    print(f"Fetching {LEADERBOARD_URL} ...", file=sys.stderr)
    page = fetch_html()
    rows = parse_rows(select_leaderboard_table(page))
    updated = board_updated(page)
    repositories = repository_count(page)

    scores: list[dict] = []
    for row in rows:
        model = _cell_text(row.get("model"))
        if not model:
            continue
        cell = row.get("bugs resolved")
        score = resolved_percent(cell) if cell else None
        if score is None:
            continue
        rank = _RANK_RE.match(_cell_text(row.get("rank")))
        href = row.get("_href")
        effort = effort_of(model, href)
        scores.append(
            {
                "model": model,
                "base_model": split_effort(model)[0],
                "effort": effort,
                "effort_rank": effort_rank(effort),
                "provider": _provider(row.get("model")),
                "agent": _cell_text(row.get("agent")) or None,
                "score": score,
                "bugs": int(round(score / 100 * TOTAL_BUGS)),
                "rank": int(rank.group(1)) if rank else None,
                "page": f"{SITE_URL}{href}" if href and href.startswith("/") else href,
                "updated": updated,
                "repositories": repositories,
            }
        )

    print(
        f"  parsed {len(scores)} SWE-sweep row(s)"
        + (f", board updated {updated}" if updated else ""),
        file=sys.stderr,
    )
    require_rows(scores, LEADERBOARD_URL)
    check_percentages(scores, LEADERBOARD_URL)
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch SWE-sweep leaderboard scores (Bugs resolved %)."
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
        fmt = f"{{:>4}}  {{:<{width}}}  {{:>8}}  {{:>5}}  {{}}"
        print(fmt.format("#", "MODEL", "RESOLVED", "BUGS", "PROVIDER"))
        for entry in scores:
            print(
                fmt.format(
                    "" if entry["rank"] is None else str(entry["rank"]),
                    entry["model"],
                    f"{entry['score']:.2f}%",
                    str(entry["bugs"]),
                    entry.get("provider") or "",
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
            f"error: could not fetch the SWE-sweep leaderboard: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
