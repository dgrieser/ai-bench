"""Queued names a person has hidden until another source reports them too.

OpenRouter lists ``google/lyria-4``. It is no model the index tracks, it is
not unmappable either -- it may well be one day -- and "None of the current
ones" would only bring it back once the index adds a model that matches it,
which for a name nobody else lists may be never, or for ever on the wrong
signal. What a person often actually wants is: *not now; ask me again when
somebody else lists it too*. A second board naming the same release is the
evidence that it is worth tracking.

That is this answer. A ``question-hide`` record files the name here together
with every *similar* name the other sources report at that moment -- the
witnesses already seen -- and the queue leaves it out while that stays true.
The first time any other source reports a similar name that is not among
them (queued by its updater, or written into its mapping file, or listed by
Artificial Analysis as a new release), the question is back, with a chip
naming who reported what. Hiding it again files those witnesses too, so it
stays hidden until the next one::

    {"update_openrouter_mapping.py": {"google/lyria-4": {
        "since": "2026-12-17",
        "seen": [["update_vals_mapping.py", "google/lyria-3"]]}}}

Nothing is written to the mapping file, so the name stays unreviewed and the
source keeps asking about it; this file only decides whether the asking is
shown. Only questions whose answers are model names: a benchmark label or an
Artificial Analysis slug question has no "other source" to report it.

"Similar" is the admin page's own ``nameLikeness``, the rule that pairs a
board name with a new release: compared on the last ``/`` segment, the same
name once separators are gone, or one name's words a run inside the other's
("lyria-4" and "Lyria 4 Pro", "google/gemini-4-neon" and "gemini-4"). A name
the hidden question's own source reports does not count: the point is
*another* source.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from _prompts import freeze_decisions

HERE = Path(__file__).resolve().parent
# Named without "mapping" on purpose, like rejected-candidates.json: the checks
# that treat every *mapping*.json as a source mapping file would misread it.
HIDDEN = HERE / "hidden-questions.json"
QUEUE = HERE / "_pending" / "pending.json"

# check_new.py's questions: Artificial Analysis listing a release it is new on.
NEW_MODEL_ROUTE = "check_new.py"
# How many witnesses a returning question lists.
MAX_REPORTED = 8

Witness = tuple[str, str]  # (route, name)


# --------------------------------------------------------------------------
# the file
# --------------------------------------------------------------------------


def load(path: Path | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    path = path or HIDDEN
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for route, by_subject in raw.items():
        if not isinstance(route, str) or not isinstance(by_subject, dict):
            continue
        for subject, entry in by_subject.items():
            if not isinstance(subject, str) or not isinstance(entry, dict):
                continue
            seen = {
                (w[0], w[1]) for w in entry.get("seen") or []
                if isinstance(w, list) and len(w) == 2 and all(isinstance(x, str) for x in w)
            }
            out.setdefault(route, {})[subject] = {
                "since": entry.get("since") if isinstance(entry.get("since"), str) else None,
                "seen": seen,
            }
    return out


def write(hidden: dict[str, dict[str, dict[str, Any]]], path: Path | None = None) -> None:
    if freeze_decisions():
        return
    path = path or HIDDEN
    doc = {
        route: {
            subject: {
                "since": entry.get("since"),
                "seen": sorted([list(w) for w in entry.get("seen") or set()]),
            }
            for subject, entry in sorted(by_subject.items())
        }
        for route, by_subject in sorted(hidden.items())
        if by_subject
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8")


def entry(route: str, subject: str, path: Path | None = None) -> dict[str, Any] | None:
    return load(path).get(route, {}).get(subject)


# --------------------------------------------------------------------------
# similarity
# --------------------------------------------------------------------------


def _tokens(value: str) -> list[str]:
    text = re.sub(r"[^a-z0-9]+", "-", value.lower().replace("'", ""))
    return [t for t in text.split("-") if t]


def _within(short: list[str], long: list[str]) -> bool:
    if len(short) < 2 or len(short) > len(long):
        return False
    return any(long[i:i + len(short)] == short for i in range(len(long) - len(short) + 1))


def similar(a: str, b: str) -> bool:
    """Whether two source names read as the same model, or one as part of the other."""
    ta = _tokens(a.rsplit("/", 1)[-1])
    tb = _tokens(b.rsplit("/", 1)[-1])
    if not ta or not tb:
        return False
    if "".join(ta) == "".join(tb):
        return True
    return _within(ta, tb) or _within(tb, ta)


def witnesses_for(route: str, subject: str, reported: Iterable[Witness]) -> set[Witness]:
    """The names in `reported` that another source gives and that read like `subject`."""
    return {(r, name) for r, name in reported if r != route and similar(subject, name)}


# --------------------------------------------------------------------------
# what the sources report
# --------------------------------------------------------------------------


def model_routes() -> list[str]:
    """The update scripts whose questions are answered with a model name."""
    import propose

    return sorted(
        name for name, by_kind in propose.ROUTES.items()
        if any(route.universe == propose.MODELS for route in by_kind.values())
    )


def hideable(route_name: str, route_kind: str | None) -> bool:
    import propose

    by_kind = propose.ROUTES.get(route_name) or {}
    route = by_kind.get(route_kind or "*", by_kind.get("*"))
    return route is not None and route.universe == propose.MODELS


def mapped_names() -> set[Witness]:
    """Every name a model-answered source's mapping file holds, decided or not."""
    import propose
    import _answers

    out: set[Witness] = set()
    for name, by_kind in propose.ROUTES.items():
        for route in by_kind.values():
            if route.universe != propose.MODELS:
                continue
            try:
                raw = json.loads(_answers.mapping_path(route).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - an unreadable file reports nothing
                continue
            if isinstance(raw, dict):
                out.update((name, str(key)) for key in raw)
    return out


def queued_names(questions: Iterable[dict[str, Any]]) -> set[Witness]:
    """(route, subject) of the queue's model questions and its new releases."""
    routes = set(model_routes())
    out: set[Witness] = set()
    for question in questions:
        if not isinstance(question, dict):
            continue
        route = question.get("route") or ""
        subject = question.get("subject") or ""
        if subject and (route in routes or route == NEW_MODEL_ROUTE):
            out.add((route, subject))
    return out


def set_aside_names() -> set[Witness]:
    """Names asked about but left out of the published queue by a person:
    hidden here, or with every candidate ruled out (_rejections.py). The page
    never saw them, so they are part of what was already reported."""
    import _rejections

    routes = set(model_routes())
    out: set[Witness] = set()
    for route, by_subject in load().items():
        out.update((route, subject) for subject in by_subject)
    for route, by_subject in _rejections.load().items():
        if route in routes:
            out.update((route, subject) for subject in by_subject)
    return out


def reported_now(queue_path: Path | None = None) -> set[Witness]:
    """What the sources report as of the committed queue: the hide's snapshot."""
    try:
        doc = json.loads((queue_path or QUEUE).read_text(encoding="utf-8"))
        questions = doc.get("questions") if isinstance(doc, dict) else []
    except (OSError, json.JSONDecodeError):
        questions = []
    return mapped_names() | queued_names(questions or []) | set_aside_names()


# --------------------------------------------------------------------------
# hiding, and coming back
# --------------------------------------------------------------------------


def hide(
    route: str,
    subject: str,
    *,
    reported: set[Witness] | None = None,
    today: str | None = None,
    path: Path | None = None,
) -> tuple[Path, set[Witness]]:
    """File `subject` as hidden, with what other sources report like it today.

    Returns the file written and the witnesses filed. Re-hiding keeps the
    witnesses filed before: one that went away and came back is not news.
    """
    reported = reported_now() if reported is None else reported
    hidden = load(path)
    previous = hidden.get(route, {}).get(subject) or {}
    seen = set(previous.get("seen") or set()) | witnesses_for(route, subject, reported)
    hidden.setdefault(route, {})[subject] = {
        "since": today or date.today().isoformat(),
        "seen": seen,
    }
    write(hidden, path)
    return (path or HIDDEN), seen


def unhide(route: str, subject: str, path: Path | None = None) -> bool:
    hidden = load(path)
    if subject not in hidden.get(route, {}):
        return False
    hidden[route].pop(subject)
    write(hidden, path)
    return True


def reported_again(
    route: str,
    subject: str,
    reported: set[Witness],
    hidden: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> list[Witness] | None:
    """None when `subject` is not hidden; otherwise the new witnesses, sorted.

    An empty list means it stays hidden.
    """
    hidden = load() if hidden is None else hidden
    filed = hidden.get(route, {}).get(subject)
    if filed is None:
        return None
    return sorted(witnesses_for(route, subject, reported) - set(filed.get("seen") or set()))
