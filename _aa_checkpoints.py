"""Which checkpoint an Artificial Analysis slug names today, and which row should read it.

AA moves slugs between checkpoints without notice. DeepSeek V4.1 Flash is the
worked example: on 2026-09-10 ``deepseek-v4-1-flash`` was the first release;
when the 1017 checkpoint came out it got a slug of its own
(``deepseek-v4-1-flash-1017``); when the 1214 one came out AA moved the *bare*
slug onto it and parked the original under ``deepseek-v4-1-flash-0910``. Ling
3.1 Flash went the same way (its 1019 checkpoint first had a slug of its own,
then took the bare one, and the original became ``ling-3-1-flash-1001``).
Nothing in a slug says which checkpoint it is today, so the llm.json row
``deepseek-v4-1-flash`` silently started collecting the 1214 checkpoint's
scores, and the row ``deepseek-v4-1-flash-1214`` collected none.

What does say it is the name AA shows for the slug -- "DeepSeek V4.1 Flash 1214
(Max)" in the API listing, "DeepSeek V4.1 Flash 1214 - Intelligence, ..." as the
model page's title, "DeepSeek V4.1 Flash 1214" as the release on its record.
DeepSeek, Ling, Qwen and StepFun tag a checkpoint with four digits (MMDD, or
YYMM), so this module compares that tag against the llm.json row:

* a row whose name (or Hugging Face repo) carries a tag reads an AA slug whose
  name carries a *different* one -- wrong checkpoint;
* a row without a tag reads an AA slug whose tag another row of the same family
  carries (``deepseek-v4-1-flash`` reading "... 1214" beside a
  ``deepseek-v4-1-flash-1214`` row) -- that row's checkpoint, not this one;
* a tagged row reads nothing at all, while AA lists its checkpoint under some
  slug of the family -- the scores it should be getting.

A row without a tag and without tagged siblings is left alone on purpose: one
row following a model through its dated re-releases is how llm.json folds them
(``deepseek-v4-pro`` reads the 0813 checkpoint and that is the intent).

For each finding the family's AA slugs are grouped by the tag in their names,
and the row is pointed at the highest-effort run of its own group -- the same
run ``update.pick_aa_variant`` would pick. A finding with no group to point at,
or whose target another row keeps reading, is reported and left alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping
from urllib.parse import urlparse

# A checkpoint tag: four digits standing on their own ("1214" in "DeepSeek V4.1
# Flash 1214 (Max)", "2507" in "Qwen3-235B-A22B-Instruct-2507"). Not part of a
# version ("4.1"), a size ("1000B") or a longer number.
_TAG = re.compile(r"(?<![\w.])(\d{4})(?![\w.])")

# Slug words that name a run of a checkpoint rather than another model.
_RUN_WORDS = frozenset(
    {"non", "reasoning", "thinking", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def name_tag(text: str | None) -> str | None:
    """The checkpoint tag in an AA display name or title, the last one if several."""
    if not isinstance(text, str) or not text:
        return None
    found = _TAG.findall(text.replace("_", " "))
    return found[-1] if found else None


def _hf_repo(url: str | None) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    parsed = urlparse(url)
    if parsed.netloc.lower() != "huggingface.co":
        return None
    parts = [part for part in parsed.path.split("/") if part]
    return parts[1] if len(parts) >= 2 else None


def row_identity(name: str, url: str | None = None) -> tuple[str, str | None]:
    """(family base, checkpoint tag) of an llm.json row.

    The tag is the row name's trailing four digits (``deepseek-v4-1-flash-1214``
    -> base ``deepseek-v4-1-flash``, tag ``1214``), else the one its Hugging Face
    repo names (``deepseek-v4-flash`` at ``DeepSeek-V4-Flash-0731`` -> ``0731``);
    the base is then the row name itself.
    """
    parts = name.split("-")
    if len(parts) > 1 and re.fullmatch(r"\d{4}", parts[-1]):
        return "-".join(parts[:-1]), parts[-1]
    return name, name_tag(_hf_repo(url))


def family_slugs(base: str, slugs: Iterable[str]) -> list[str]:
    """AA slugs that are a checkpoint or a run of `base`: the base itself, or the
    base plus tags and run words only (``-1214``, ``-1214-high``,
    ``-non-reasoning``). ``-vision`` or ``-2`` is another model."""
    found = []
    for slug in slugs:
        if slug == base:
            found.append(slug)
            continue
        if not slug.startswith(base + "-"):
            continue
        rest = slug[len(base) + 1 :].split("-")
        if rest and all(word in _RUN_WORDS or re.fullmatch(r"\d{4}", word) for word in rest):
            found.append(slug)
    return sorted(found)


@dataclass(frozen=True)
class Finding:
    row: str
    lead: str | None            # the AA slug the row reads now, if any
    lead_name: str | None       # AA's name for it
    target: str | None          # the AA slug it should read, None if none can be told
    target_name: str | None
    reason: str

    @property
    def fixable(self) -> bool:
        return self.target is not None and self.target != self.lead

    def describe(self) -> str:
        now = f"{self.lead} ({self.lead_name})" if self.lead else "nothing"
        if self.fixable:
            to = f"{self.target} ({self.target_name})"
            return f"{self.row}: reads {now}; {self.reason} -> {to}"
        return f"{self.row}: reads {now}; {self.reason} -- left alone"


@dataclass
class _Row:
    name: str
    base: str
    tag: str | None
    lead: str | None
    siblings: set[str] = field(default_factory=set)


def _effort_default(name: str) -> int:
    detail = " ".join(re.findall(r"\(([^)]*)\)", name)).lower()
    if re.search(r"non[- ]reasoning", detail):
        return 0
    ranks = {"minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}
    levels = [ranks[w] for w in re.findall(r"\b(minimal|low|medium|xhigh|high|max)\b", detail)]
    return max(levels) if levels else 4


def audit(
    rows: Iterable[Mapping[str, object]],
    leads: Mapping[str, str | None],
    aa_names: Mapping[str, str],
    *,
    skip: Iterable[str] = (),
    effort: Callable[[str], int] = _effort_default,
) -> list[Finding]:
    """Rows reading another checkpoint than their own, or missing their own.

    ``rows`` are llm.json models (``name`` and ``url`` are read), ``leads`` the
    AA slug each row leads with today (as update.resolve_aa_slugs resolves it),
    ``aa_names`` every AA slug listed today with the name AA gives it -- the
    API's, or the model page's where it was read. ``skip`` names rows a
    reviewer settled by hand (``__unmappable__`` and the like).
    """
    skipped = set(skip)
    table: dict[str, _Row] = {}
    for model in rows:
        name = model.get("name")
        if not isinstance(name, str) or not name or name in skipped:
            continue
        url = model.get("url")
        base, tag = row_identity(name, url if isinstance(url, str) else None)
        table[name] = _Row(name, base, tag, leads.get(name))
    by_base: dict[str, list[_Row]] = {}
    for row in table.values():
        by_base.setdefault(row.base, []).append(row)
    for row in table.values():
        row.siblings = {
            other.tag for other in by_base[row.base] if other is not row and other.tag
        }

    def groups(base: str) -> dict[str | None, list[str]]:
        out: dict[str | None, list[str]] = {}
        for slug in family_slugs(base, aa_names):
            out.setdefault(name_tag(aa_names.get(slug)), []).append(slug)
        return out

    def best(slugs: list[str]) -> str:
        return min(slugs, key=lambda s: (-effort(aa_names.get(s) or ""), len(s), s))

    findings: list[Finding] = []
    for row in sorted(table.values(), key=lambda r: r.name):
        lead_name = aa_names.get(row.lead) if row.lead else None
        lead_tag = name_tag(lead_name)
        family = groups(row.base)
        if row.tag:
            if row.lead is None:
                if row.tag not in family:
                    continue
                reason = f"AA lists its checkpoint {row.tag}"
            elif lead_tag is not None and lead_tag != row.tag:
                reason = f"that is checkpoint {lead_tag}, the row is {row.tag}"
            else:
                continue
            group = family.get(row.tag)
        else:
            if row.lead is None or lead_tag is None or lead_tag not in row.siblings:
                continue
            reason = f"that is checkpoint {lead_tag}, which row {row.base}-{lead_tag} is"
            free = {tag: slugs for tag, slugs in family.items() if tag not in row.siblings}
            group = free.get(None) if None in free else (
                next(iter(free.values())) if len(free) == 1 else None
            )
        target = best(group) if group else None
        if target is None:
            reason += "; AA lists no other slug for this checkpoint"
        findings.append(Finding(
            row.name, row.lead, lead_name, target,
            aa_names.get(target) if target else None, reason,
        ))

    # A target is only safe to hand over when nobody else keeps reading it:
    # two findings pointing at one slug, or a slug another row leads with and
    # is not being moved off, would put one checkpoint in two rows.
    moving = {f.row for f in findings if f.fixable}
    wanted: dict[str, int] = {}
    for f in findings:
        if f.fixable:
            wanted[f.target] = wanted.get(f.target, 0) + 1  # type: ignore[index]
    keeper = {
        lead: name for name, lead in leads.items() if lead and name not in moving
    }
    settled: list[Finding] = []
    for f in findings:
        if f.fixable and wanted.get(f.target, 0) > 1:  # type: ignore[arg-type]
            f = Finding(f.row, f.lead, f.lead_name, None, None,
                        f.reason + f"; {f.target} is wanted by another row too")
        elif f.fixable and keeper.get(f.target) not in (None, f.row):  # type: ignore[arg-type]
            f = Finding(f.row, f.lead, f.lead_name, None, None,
                        f.reason + f"; {f.target} is read by {keeper[f.target]}")  # type: ignore[index]
        settled.append(f)
    return settled


# ---------------------------------------------------------------------------
# What a model page says it is.

_TITLE = re.compile(r'\["\$","title","[^"]*",\{"children":"((?:[^"\\]|\\.)*)"')
_HTML_TITLE = re.compile(r"<title>([^<]*)</title>")
_TITLE_TAIL = re.compile(
    r"(?:\s+Models?)?\s+[-\u2013|:]\s+(?:Intelligence|Artificial Analysis).*$"
)


def page_title_name(text: str | None) -> str | None:
    """The model name a page's own title states ("DeepSeek V4.1 Flash 1214"),
    with AA's boilerplate tail cut off; None when the page has no such title."""
    if not text:
        return None
    match = _TITLE.search(text) or _HTML_TITLE.search(text)
    if not match:
        return None
    title = match.group(1).replace("&amp;", "&").replace("\\u0026", "&").strip()
    name = _TITLE_TAIL.sub("", title).strip()
    if not name or name == title or name.lower() == "artificial analysis":
        return None
    return name
