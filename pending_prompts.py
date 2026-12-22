#!/usr/bin/env python3
"""Render the queue that `update-all --collect-prompts` left behind.

Groups the questions by the local command that asks them, so the report doubles
as a to-do list: run that command in a terminal and answer what it asks.

`--format json` is the same queue for something that is not a person reading a
PR: it carries the route each question belongs to, the candidates ranked by
_matching.grade() with the reason each one matched, and what the mapping file
says today. answer.py checks an answer's subject against it, and a page can
render it as a form.

No output here carries a timestamp, on purpose. The markdown is diffed against
the live PR body to decide whether the queue actually changed, and the JSON is
committed, so both must differ only when the questions differ.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import _hidden
import _inverse
import _mapping_index
import _matching
import _openness
import _prompts
import _rejections
import propose

# Enough to choose from without the tail reshuffling every time a model is
# added: grade() returns a total order, so a fixed cut is stable.
MAX_CANDIDATES = 5

# A candidate _inverse found by the label's words or by its numbers, and only
# one: not the matcher's EXACT, so nothing commits it unseen, but the page may
# mark it as the best match.
DETECTED = "detected"

# How many of the source's other names the admin page lists under a question.
MAX_SIBLINGS = 8

# check_new.py's kinds: an Artificial Analysis release, open or closed.
NEW_MODEL_KINDS = ("new-model", "new-closed-model")

KIND_LABELS = {
    "new-model": "new model",
    "new-closed-model": "new closed model (reference)",
    "mapping": "mapping",
    "aa-mapping": "Artificial Analysis mapping",
    "llmstats-model": "llm-stats model",
    "llmstats-benchmark": "llm-stats benchmark",
}


def group(entries: list[dict[str, Any]]) -> "OrderedDict[str, list[dict[str, Any]]]":
    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for entry in sorted(entries, key=lambda e: (e.get("command", ""), e.get("subject", ""))):
        grouped.setdefault(entry.get("command") or "(unknown)", []).append(entry)
    return grouped


def render_markdown(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "Nothing pending -- every source name and benchmark label is mapped.\n"

    lines = [
        f"@dgrieser -- **{len(entries)}** question(s) the daily run could not answer.",
        "",
        "Scores in `llm.json` are up to date. These need a person: run the command "
        "for a section in a terminal and answer its prompts.",
        "",
    ]
    for command, items in group(entries).items():
        lines.append(f"### `{command}` &mdash; {len(items)}")
        lines.append("")
        for entry in items:
            subject = entry.get("subject") or "?"
            kind = KIND_LABELS.get(entry.get("kind", ""), entry.get("kind", ""))
            lines.append(f"- **`{subject}`** ({kind})")
            note = entry.get("note")
            if note:
                lines.append(f"  {note}")
            default = entry.get("default")
            if default:
                lines.append(f"  suggested: `{default}`")
            others = [c for c in entry.get("candidates") or [] if c != default]
            if others:
                lines.append("  candidates: " + ", ".join(f"`{c}`" for c in others))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_text(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "nothing pending\n"

    lines = [f"{len(entries)} pending prompt(s):", ""]
    for command, items in group(entries).items():
        lines.append(f"{command}  ({len(items)})")
        for entry in items:
            subject = entry.get("subject") or "?"
            hint = entry.get("default") or ", ".join(entry.get("candidates") or [])
            lines.append(f"  {subject}" + (f"  -> {hint}" if hint else ""))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_json(
    entries: list[dict[str, Any]],
    llm_path: Path,
    skip_aa: bool,
    carried: list[dict[str, Any]] | None = None,
) -> str:
    """The queue as data: one question per entry, with its route and candidates.

    Universes are deliberately left out. The model list alone is hundreds of
    names and the Artificial Analysis list is thousands, both of which change on
    their own schedule -- committing them would rewrite this file on runs where
    no question changed, and empty it entirely whenever AA was unreachable. A
    page already has llm.json, so it can derive the choices; answer.py
    revalidates server-side, which is the check that counts.
    """
    universes = propose.build_universes(llm_path, skip_aa=skip_aa)
    # Names hidden until another source reports them (_hidden.py), and what
    # the sources report this run -- read only when something is hidden.
    hidden = _hidden.load()
    reported = reported_this_run(entries, carried) if hidden else set()
    aliases = {propose.BENCHMARKS: benchmark_aliases(llm_path)}
    cards: tuple[dict[str, Any], dict[str, dict[str, float]]] | None = None
    questions = []
    for entry in sorted(
        entries,
        key=lambda e: (e.get("command", ""), e.get("kind", ""), e.get("subject", "")),
    ):
        subject = entry.get("subject") or ""
        route_name = propose.script_of(entry)
        route = propose.route_for(entry)
        candidates: list[dict[str, str]] = []
        previous = None
        ruled_out: set[str] = set()
        if route is not None:
            options = universes.get(route.universe) or entry.get("candidates") or []
            # Candidates a person has said this name is not (_rejections.py) are
            # dropped before the cut, so the next best take their places.
            ruled_out = _rejections.rejected(route_name, subject)
            # suggest(), not grade(): the widest net for a person to choose
            # from. grade() stays what propose.py commits by; see _matching.
            graded = [
                m for m in _matching.suggest(
                    propose.match_subject(entry, route), options, aliases.get(route.universe)
                )
                if m.option not in ruled_out
            ]
            if route.module == "_huggingface_mapping":
                if cards is None:
                    cards = card_scores(llm_path)
                graded = detect_label(
                    subject, graded,
                    [t for t in universes.get(propose.INVERSE) or [] if t not in ruled_out],
                    *cards,
                )
            if ruled_out and not graded:
                # Every match has been ruled out: nothing to ask until the
                # matcher finds one that has not been. The name stays
                # unanswered, so the next run that does asks again.
                continue
            candidates = [
                {"option": m.option, "confidence": m.confidence, "reason": m.reason}
                for m in graded[:MAX_CANDIDATES]
            ]
            back = _hidden.reported_again(route_name, subject, reported, hidden)
            if back is not None and not back:
                # Hidden, and no other source has reported a name like it
                # since: left out until one does.
                continue
            previous = _answers_current_value(route, subject)
            context = source_context(
                route, subject, propose.match_subject(entry, route),
                [c["option"] for c in candidates],
            )
        else:
            context = None
        questions.append(
            {
                "route": route_name,
                "route_kind": entry.get("kind") or "",
                # Which list an answer must come from. The kind cannot be read
                # for this: update_huggingface_mapping.py asks a plain "mapping"
                # question whose answers are benchmark keys, so anything
                # inferring the universe from the kind string offers model slugs
                # for it. ROUTES is where that is actually known.
                "universe": route.universe if route is not None else None,
                "subject": subject,
                "question": entry.get("question") or "",
                "note": entry.get("note"),
                "default": entry.get("default"),
                # What the file says now, so an answer can be rejected as stale
                # rather than clobbering whoever got there first.
                "if_previous": previous,
                "candidates": candidates or [
                    {"option": c, "confidence": "recorded", "reason": "offered by the prompt"}
                    for c in (entry.get("candidates") or [])[:MAX_CANDIDATES]
                    if c not in ruled_out
                ],
            }
        )
        if (route is not None and route.universe == propose.MODELS) or (
            entry.get("kind") in NEW_MODEL_KINDS
        ):
            # What is known about the subject's weights -- a person's override,
            # the asking source's own label, or the pooled index -- for the
            # admin page's "weights" chip and its override control. Only when
            # something is known: every other line of the file stays as it was.
            status, origin = _openness.describe(
                subject, weights=entry.get("weights"), offline=True
            )
            if status:
                questions[-1]["weights"] = status
                questions[-1]["weights_from"] = origin
        if entry.get("source_url"):
            # Where the subject was read, for the admin page's link. Only when
            # the asking script knew: an older report has none, and the page
            # falls back to the source's leaderboard.
            questions[-1]["source_url"] = entry["source_url"]
        if context:
            # What the source already says about names like this one, for the
            # admin page's collapsed "context" section. Information only.
            questions[-1]["context"] = context
        if route is not None and back:
            # Back from hiding: who reported what, so the page can say why.
            # Only on a returning question, so every other line stays put.
            questions[-1]["reported_again"] = [
                {"route": r, "name": n} for r, n in back[:_hidden.MAX_REPORTED]
            ]
        if ruled_out:
            # How many are ruled out already, so the page can say the ones it
            # shows are what is left. Only when there are any: every other
            # question's line in the committed file stays as it was.
            questions[-1]["ruled_out"] = len(ruled_out)
    if carried:
        questions.extend(carry_over(carried, questions, hidden, reported))
        questions.sort(key=lambda q: (q["route"], q["route_kind"], q["subject"]))
    return (
        json.dumps({"questions": questions}, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )


def card_scores(llm_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """(llm.json, what each model's card prints), the latter as this refresh's
    crawl cached it -- empty when there is none."""
    try:
        doc = json.loads(Path(llm_path).read_text(encoding="utf-8"))
        return doc, _mapping_index.hf_crawl(doc) or {}
    except (OSError, ValueError):
        return {}, {}


def detect_label(
    label: str,
    graded: list[_matching.Match],
    inverse: list[str],
    doc: dict[str, Any],
    crawl: dict[str, dict[str, float]],
) -> list[_matching.Match]:
    """`graded` for a card label, with what the label means put first.

    First whatever the numbers bear out, then the inverse columns the label
    names, then the matcher's own order. A column whose complement the label
    says it prints is not offered as itself: picking it stores the number
    upside down. The rest of the inverse columns are only offered on evidence.
    """
    named = _inverse.detect(label, inverse)
    graded = [
        m for m in graded
        if not (_inverse.PREFIX + m.option in inverse and _inverse.prints_inverse(label, m.option))
    ]
    # Inverse columns of what the matcher found, too, whatever the label says.
    offered = {m.option for m in graded}
    flipped = [t for t in inverse if t in named or _inverse.split(t)[0] in offered]
    borne_out = _inverse.evidence(label, [*(m.option for m in graded), *flipped], doc, crawl)
    first: list[_matching.Match] = []
    sure = len(borne_out) == 1 or (not borne_out and len(named) == 1)
    for option in [*borne_out, *(t for t in named if t not in borne_out)]:
        why = []
        if option in named:
            why.append("the label prints this column's complement: stored as 100 minus the value")
        if option in borne_out:
            model, printed, stored = borne_out[option]
            shown = f"100 - {printed:g}" if _inverse.split(option)[1] else f"{printed:g}"
            why.append(f"{model}'s card agrees with its stored score ({shown} = {stored:g})")
        known = next((m for m in graded if m.option == option), None)
        confidence = known.confidence if known and known.confidence == _matching.EXACT else (
            DETECTED if sure and option in (borne_out or named) else _matching.WEAK)
        first.append(_matching.Match(option, confidence, "; ".join(why)))
    taken = {m.option for m in first}
    exact = [m for m in graded if m.confidence == _matching.EXACT and m.option not in taken]
    return [*exact, *first, *(m for m in graded if m.option not in taken and m not in exact)]


def source_context(
    route, subject: str, match_name: str, options: list[str]
) -> dict[str, Any] | None:
    """What this source's mapping file already says near `subject`.

    Two lists, both read from the file the answer will land in:

    * siblings -- other names the source lists (or has listed) that resemble
      this one, each with what it is mapped to today. That is where a renamed
      or graduated model shows up: "Mistral Large 4 Preview" next to an
      already-mapped "Mistral Large 4".
    * mapped -- for each candidate, the source names already mapped to it, so a
      candidate that already has this source's score is visible before a second
      name is pointed at it.

    None when the file cannot be read or neither list has anything in it.
    """
    try:
        raw = json.loads(_answers_mapping_path(route).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - context is a nicety, never a failure
        return None
    if not isinstance(raw, dict):
        return None
    import _answers

    values = {
        str(name): _answers.as_list(value) or []
        for name, value in raw.items()
        if name != subject
    }
    siblings = []
    names = list(values)
    lookup = {name: name for name in names}
    if match_name != subject:
        # Spheron/Vals: match on the model segment, as the candidates were.
        lookup = {name.rsplit("/", 1)[-1]: name for name in names}
    for match in _matching.suggest(match_name, list(lookup)):
        # "Without its first N words" pairs anything ending in the same
        # number ("Grok 4" for "Mistral Large 4 Preview"): noise here.
        if match.reason.startswith("the same name without its first"):
            continue
        name = lookup[match.option]
        siblings.append({"name": name, "mapped_to": values[name]})
        if len(siblings) >= MAX_SIBLINGS:
            break
    wanted = set(options)
    mapped: dict[str, list[str]] = {}
    for name in sorted(values):
        for target in values[name]:
            if target in wanted:
                mapped.setdefault(target, []).append(name)
    if not siblings and not mapped:
        return None
    return {"siblings": siblings, "mapped": mapped, "known": len(raw)}


def _answers_mapping_path(route) -> Path:
    import _answers

    return _answers.mapping_path(route)


def benchmark_aliases(llm_path: Path) -> dict[str, list[str]]:
    """Each benchmark key's display names: what a model card actually writes.

    A label reads "AIME25" or "IFBench", never aime_2025; llm.json's name and
    short_name are the spellings that bridge the two.
    """
    try:
        doc = json.loads(Path(llm_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, list[str]] = {}
    for key, bench in (doc.get("benchmarks") or {}).items():
        if isinstance(bench, dict):
            out[key] = [v for v in (bench.get("name"), bench.get("short_name")) if isinstance(v, str) and v]
    return out


def reported_this_run(
    entries: list[dict[str, Any]], carried: list[dict[str, Any]] | None
) -> set[tuple[str, str]]:
    """Every (route, name) a model source reports now: what it asked this run,
    what the previous queue carries for it, and what its mapping file holds."""
    asked = [
        {"route": propose.script_of(e), "subject": e.get("subject") or ""} for e in entries
    ]
    return _hidden.mapped_names() | _hidden.queued_names([*asked, *(carried or [])])


def carry_over(
    carried: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
    hidden: dict[str, Any] | None = None,
    reported: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """The previous queue's questions for routes that could not ask this run.

    A mapping updater that failed to read its board queued nothing, and since a
    fetcher failure no longer fails the run, the queue is still republished --
    which would drop that source's open questions from the admin page until the
    board came back. So they are carried forward as they were, unless the
    mapping file has moved since (an answer landed), which is exactly the
    staleness check answer.py applies to `if_previous`.
    """
    seen = {(q["route"], q["route_kind"], q["subject"]) for q in fresh}
    kept = []
    for question in carried:
        key = (question.get("route"), question.get("route_kind"), question.get("subject"))
        if key in seen or not question.get("subject"):
            continue
        route = propose.route_for({"command": key[0], "kind": key[1]})
        if route is not None and _answers_current_value(route, key[2]) != question.get("if_previous"):
            continue
        # Hidden since (_hidden.py): held back like a fresh question would be.
        back = _hidden.reported_again(key[0], key[2], reported or set(), hidden or {})
        if back is not None:
            if not back:
                continue
            question = {**question, "reported_again": [
                {"route": r, "name": n} for r, n in back[:_hidden.MAX_REPORTED]
            ]}
        # Carried from before an answer ruled some of its candidates out.
        ruled_out = _rejections.rejected(key[0], key[2])
        if ruled_out:
            left = [c for c in question.get("candidates") or [] if c.get("option") not in ruled_out]
            if not left:
                continue
            question = {**question, "candidates": left, "ruled_out": len(ruled_out)}
        seen.add(key)
        kept.append(question)
    return kept


def previous_questions(path: Path, routes: set[str]) -> list[dict[str, Any]]:
    """The questions `path` holds for `routes`, or none if it cannot be read."""
    if not routes:
        return []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    questions = doc.get("questions") if isinstance(doc, dict) else None
    return [
        q for q in questions or []
        if isinstance(q, dict) and q.get("route") in routes
    ]


def _answers_current_value(route, subject: str):
    """_answers.current_value, imported late to keep this script standalone."""
    import _answers

    return _answers.current_value(route, subject)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report",
        nargs="?",
        help=f"Path to the collected report (default: ${_prompts.ENV_VAR} "
        f"or ./{_prompts.DEFAULT_REPORT.name}).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--out",
        metavar="FILE",
        help="Write the output to FILE instead of stdout, creating its directory.",
    )
    parser.add_argument(
        "--llm-json",
        default=str(propose.DEFAULT_LLM_JSON),
        help="Path to llm.json, for the candidate lists (--format json).",
    )
    parser.add_argument(
        "--skip-aa",
        action="store_true",
        help="Do not fetch the Artificial Analysis slug list (--format json).",
    )
    parser.add_argument(
        "--carry-over",
        metavar="ROUTE",
        action="append",
        default=[],
        help="A mapping updater that failed this run: keep its questions from "
        "the previous queue (--previous) instead of dropping them (--format json). "
        "Repeatable.",
    )
    parser.add_argument(
        "--previous",
        metavar="FILE",
        help="The queue --carry-over reads from (default: --out).",
    )
    parser.add_argument(
        "--count",
        action="store_true",
        help="Print only the number of pending prompts.",
    )
    args = parser.parse_args()

    entries = _prompts.load(args.report)
    if args.count:
        print(len(entries))
        return 0

    if args.format == "json":
        previous = args.previous or args.out
        carried = (
            previous_questions(Path(previous), set(args.carry_over)) if previous else []
        )
        output = render_json(entries, Path(args.llm_json), args.skip_aa, carried)
    elif args.format == "markdown":
        output = render_markdown(entries)
    else:
        output = render_text(entries)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
