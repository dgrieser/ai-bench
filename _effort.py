"""Reasoning effort on boards that list one row per effort, and which run to keep.

swesweep.com and programbench.com (one team, one site template) publish a model
once per reasoning effort it was run at -- "GPT-5.6 Sol", "GPT-5.6 Sol
(xhigh)" -- and on both a bare label is the model's *default* effort, not its
max: every model shown both ways scores lower bare and costs a fraction as
much (ProgramBench: GPT-5.6 Sol 2.5% Almost bare, 15.5% at xhigh, $1.02 against
$6.08 a task; SWE-sweep: Luna 5.6 0.52% bare, 2.53% at xhigh). Many other
boards leave the label off their max run, so the rule is stated here, for
the boards that use it, rather than assumed.

GameDevBench (fetch_gamedevbench.py) follows it too: its runner passes an effort
only when it is given one, so its bare labels are default runs as well.

The policy for those boards: map the *model* (the label with its effort
removed, ``split_effort``), and keep the run at the highest effort
(``outranks``), using the score only to break a tie at the same effort. That
is not "best reported run wins": a lower effort that happened to score
higher (SWE-sweep's GLM 5.3, 1.01% at high and 0.93% at max) does not replace
the max run.
"""

from __future__ import annotations

import re
from typing import Any

# Lowest first. A run naming no effort -- by label or by page address -- is the
# model's default, and ranks below every entry here.
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# "Sol 5.6 (xhigh)" -> "xhigh". Only a parenthetical naming a known effort is
# an effort; "(0528)" or "(preview)" is part of the name.
_PARENTHETICAL_RE = re.compile(r"\(([^)]+)\)\s*$")
# "/model/astra-max/", "/run/gpt-5-5-xhigh/" -> the effort the page slug ends in.
_SLUG_EFFORT_RE = re.compile(r"-(" + "|".join(EFFORT_ORDER) + r")/?$", re.IGNORECASE)


def split_effort(label: str) -> tuple[str, str | None]:
    """('Sol 5.6 (xhigh)') -> ('Sol 5.6', 'xhigh'); no known effort -> (label, None)."""
    match = _PARENTHETICAL_RE.search(label)
    if match is None:
        return label.strip(), None
    effort = match.group(1).strip().lower()
    if effort not in EFFORT_ORDER:
        return label.strip(), None
    return label[: match.start()].strip(), effort


def effort_of(label: str, href: str | None = None) -> str | None:
    """The run's effort: the label's, else its page slug's, else None (default).

    The page address is read because SWE-sweep drops the label on some max
    runs: "Astra 6" is /model/astra-max/, "Fable 5.1" /model/fable-max/.
    """
    _, effort = split_effort(label)
    if effort is not None:
        return effort
    match = _SLUG_EFFORT_RE.search(href or "")
    return match.group(1).lower() if match else None


def effort_rank(effort: str | None) -> int:
    """Position in EFFORT_ORDER, 1-based; 0 for the unlabelled default."""
    return 0 if effort is None else EFFORT_ORDER.index(effort) + 1


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def outranks(row: dict[str, Any], held: dict[str, Any] | None, score_key: str = "score") -> bool:
    """Whether `row` should replace `held` as a model's run: higher effort, then score.

    A row without a numeric score never wins. A row without an `effort_rank`
    counts as the default effort.
    """
    score = _number(row.get(score_key))
    if score is None:
        return False
    if held is None:
        return True

    def key(r: dict[str, Any]) -> tuple[int, float]:
        rank = r.get("effort_rank")
        value = _number(r.get(score_key))
        return (
            rank if isinstance(rank, int) and not isinstance(rank, bool) else 0,
            value if value is not None else float("-inf"),
        )

    return key(row) > key(held)
