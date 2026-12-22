"""Mapping targets that read a card's number upside down.

Some cards print the complement of what a column holds: "AA-Omniscience
Non-Hallucination Rate" is 100 minus the hallucination rate that
aa_omniscience_hallucination_* stores. A line in
huggingface-benchmark-name-mapping.json says so by prefixing its column:

    "AA-Omniscience v1.1 Non-hallucination": "inverse:aa_omniscience_hallucination_1_1"

and the ingest stores 100 - value. Only a lower-is-better percentage column can
be a target that way: those are the ones cards like to turn round so that
higher reads as better.

The rest of this module finds the right column for a label by itself:
``detect`` reads the label's own words, ``evidence`` compares what the cards
print under it with scores the columns already hold from another source.
_admin/index.html repeats ``prints_inverse`` in JavaScript; test_inverse.py
runs both over the same labels.
"""

from __future__ import annotations

import os.path
import re
from typing import Any, Iterable

from _scores import editable_benchmarks, score_range

PREFIX = "inverse:"

# How far two numbers may sit apart and still be one: a tenth's rounding.
SLACK = 0.051
# "hallu", "halluc." and "hallucinated" all name a "hallucination" column.
STEM = 5

_NEGATED_RE = re.compile(
    r"(?:\bnon[-\s]?|\b(?:no|without)[-\s]+|(?:^|[^\w.])1(?:00)?\s*%?\s*[-\u2212\u2013]\s*)([a-z]{5,})"
    r"|\b([a-z]{5,})[-\s]free\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\bv?(\d+)\.(\d+)\b|\bv(\d+)\b", re.IGNORECASE)
_KEY_VERSION_RE = re.compile(r"_(\d+)_(\d+)$")


def split(target: str) -> tuple[str, bool]:
    """(column key, whether the printed number has to be flipped)."""
    if target.startswith(PREFIX):
        return target[len(PREFIX):], True
    return target, False


def flip(value: Any) -> Any:
    """100 - value, without the float noise; anything but a number as it is."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    return round(100 - value, 6)


def read(target: str, value: Any) -> Any:
    """The number a mapping target stores for a printed one."""
    return flip(value) if split(target)[1] else value


def lower_is_better(doc: dict[str, Any]) -> set[str]:
    return {
        key for key, bench in editable_benchmarks(doc).items()
        if isinstance(bench, dict) and bench.get("lower_is_better") is True
    }


def targets(doc: dict[str, Any]) -> list[str]:
    """Every inverse target a label may be mapped onto."""
    return sorted(
        PREFIX + key for key in lower_is_better(doc) if tuple(score_range(doc, key)) == (0, 100)
    )


def _names(word: str, key: str) -> bool:
    return any(
        len(os.path.commonprefix([word.lower(), token])) >= STEM for token in key.split("_")
    )


def prints_inverse(label: str, key: str) -> bool:
    """Whether the label says it prints the complement of what `key` measures."""
    return any(_names(a or b, key) for a, b in _NEGATED_RE.findall(label))


def _version(label: str) -> tuple[int, int] | None:
    found = _VERSION_RE.search(label)
    if not found:
        return None
    major, minor, alone = found.groups()
    return (int(alone), 0) if alone else (int(major), int(minor))


def detect(label: str, inverse_targets: Iterable[str]) -> list[str]:
    """The inverse targets a label names in so many words, newest version first.

    It has to negate the column's metric and name the benchmark as well: a
    "non-hallucination" row of some other test is not this one's. A label that
    states a version gets that version's column only.
    """
    words = [w for w in re.findall(r"[a-z]+", label.lower()) if len(w) >= 4]
    wanted = _version(label)
    found = []
    for target in inverse_targets:
        key, _ = split(target)
        if not prints_inverse(label, key):
            continue
        # Every long word of the key but the metric's own (the negated one),
        # abbreviated or not: "Omni." is "omniscience".
        rest = [
            token for token in key.split("_")
            if len(token) >= 4 and token.isalpha() and not prints_inverse(label, token)
        ]
        if not all(any(token.startswith(w) or w.startswith(token) for w in words) for token in rest):
            continue
        tail = _KEY_VERSION_RE.search(key)
        version = (int(tail.group(1)), int(tail.group(2))) if tail else (0, 0)
        if wanted is not None and tail and version != wanted:
            continue
        found.append((version, target))
    return [target for _version_, target in sorted(found, reverse=True)]


def evidence(
    label: str,
    options: Iterable[str],
    doc: dict[str, Any],
    crawl: dict[str, dict[str, float]],
) -> dict[str, tuple[str, float, float]]:
    """Option -> (model, printed, stored) where the cards bear it out.

    A model whose card prints the label and whose column was filled from
    somewhere else says which column the label is: the numbers agree. An option
    any such model contradicts is left out -- labs do re-run benchmarks, so
    that proves nothing against it, but it is no evidence either. 0 and 100
    agree with too much to count.
    """
    out: dict[str, tuple[str, float, float]] = {}
    printed = [
        (model, crawl[model["name"]][label])
        for model in doc.get("models") or []
        if isinstance(model, dict) and label in (crawl.get(model.get("name")) or {})
    ]
    for option in options:
        key, _ = split(option)
        agreed = None
        for model, value in printed:
            stored = (model.get("scores") or {}).get(key)
            source = (model.get("scores_source") or {}).get(key) or ""
            if not isinstance(stored, (int, float)) or stored in (0, 100) or "huggingface.co" in source:
                continue
            if abs(read(option, value) - stored) > SLACK:
                agreed = None
                break
            agreed = agreed or (model["name"], value, stored)
        if agreed:
            out[option] = agreed
    return out
