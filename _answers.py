#!/usr/bin/env python3
"""Apply answers to the pipeline's questions without asking anybody.

`update-all --collect-prompts` queues every question it could not ask (see
_prompts.py) and propose.py turns that queue into a reviewable PR. This module
is the other way to answer it: a batch of records, validated hard and written
through the sources' own writers, so a person can answer from somewhere that
is not a terminal and not a pull request.

The records arrive from outside -- a web form, a workflow input, a file -- so
validation here is a trust boundary, not a convenience. Two rules follow from
that and are worth stating before the code:

  * Nothing from a record ever names a module, a writer or a path. A record
    carries a `route` *key*, looked up in propose.ROUTES, which is the only
    place a module name is allowed to come from. propose.py can import by name
    safely because that table is hard-coded; a wire-supplied module name would
    be a one-line import of anything.

  * __pending__ is refused everywhere. It is a parking marker rather than an
    answer (_openness.py), so writing it over a decision would undo the
    decision and put the question back in the loop for good.

A batch is all or nothing. Validation runs first and touches nothing, but
add.py and edit.py are subprocesses that can still fail halfway, so the files
a batch may write are snapshotted and rolled back if any record fails. Half an
answered queue with a non-zero exit is the one outcome nobody could debug.
"""

from __future__ import annotations

import fnmatch
import importlib
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Sequence

import _inverse
import _matching
import _new_models
import _preview_cleanup
import _prompts
import _reference
import _hidden
import _rejections
import _rename
import derive_indexes
import edit
import propose
import _openness
from _openness import CLOSED_WEIGHTS, PENDING, SENTINELS, UNMAPPABLE
from _scores import editable_benchmarks
from fill_source_urls import canonical

HERE = Path(__file__).resolve().parent
ADD_SCRIPT = HERE / "add.py"
EDIT_SCRIPT = HERE / "edit.py"
DEFAULT_LLM_JSON = HERE / "llm.json"

# The answers a person can give to a mapping question. __closed_weights__ is
# missing on purpose: it is the machine's verdict about a source's own claim
# (see _openness.is_closed_weights), and a person who means "do not track this"
# means __unmappable__.
HUMAN_SENTINELS = frozenset({UNMAPPABLE})

MAPPING = "mapping"
AA_IGNORE = "aa-ignore"
# "None of these": the candidates offered for a queued name are ruled out, and
# nothing else is recorded -- the name stays unanswered, drops out of the queue
# while nothing new matches it, and is asked again, with only the new
# candidates, once something does. Any route; see _rejections.py. AA_IGNORE is
# the older, Artificial-Analysis-only spelling of the same thing.
CANDIDATES_SKIP = "candidates-skip"
# The answer a candidates-skip may carry instead of a list: every option the
# route's list holds right now, expanded here rather than on the page. "None of
# the current ones" -- the name is asked again only once something added later
# matches it -- and a list of every model or AA slug would not fit through a
# workflow_dispatch input anyway.
ALL_KNOWN = "__all_known__"
# "Hide until someone else reports it": a queued model name leaves the queue
# until another source reports the same or a similar name (see _hidden.py).
# {"kind": "question-hide", "route", "route_kind", "subject"}. Nothing else is
# written: the name stays unreviewed, and coming back is the queue's doing.
QUESTION_HIDE = "question-hide"
NEW_MODEL = "new-model"
MODEL_ADD = "model-add"
MODEL_CREATE = "model-create"
MODEL_EDIT = "model-edit"
MODEL_RENAME = "model-rename"
# Take an entry out of llm.json, scores and history with it, and dismiss its
# slug so check_new.py does not offer it again. A reference model is not one:
# it goes with REFERENCE_REMOVE, which keeps the list and the file in step.
MODEL_DELETE = "model-delete"
# The reference list (see _reference.py). Both kinds move reference-models.json
# *and* llm.json together, because the two are one decision: a slug on the list
# with no entry behind it is inert, and an entry left behind after its slug
# goes is a closed model the table shows as an open-weight one. Editing a
# reference model is not a third kind -- it is MODEL_RENAME, which already
# carries the name through every mapping file and the list with it.
REFERENCE_ADD = "reference-add"
REFERENCE_REMOVE = "reference-remove"
# The columns themselves: llm.json's `benchmarks` object, which says what each
# column is called, what run of its benchmark it holds and where to read about
# it. Neither kind names a fetcher -- a new column is filled by hand on the
# Models tab, or by a mapping onto it, until a scraper is written for it.
BENCHMARK_CREATE = "benchmark-create"
BENCHMARK_EDIT = "benchmark-edit"
# The order of the columns: llm.json's `benchmarks` keys, which is the order
# the site lists them in. One record carries the whole new order, and the
# order the page saw, so a column added or moved since is a stale record, not
# a silent clobber.
BENCHMARK_ORDER = "benchmark-order"
# A preview entry whose model has been released (see _preview_cleanup.py): one
# record carries every decision about it -- the rename, the new URL, what
# happens to each preview score, which preview mappings are parked -- or, with
# "action": "dismiss", checks the case off as not one, and "restore" undoes
# that. One record rather than a rename, an edit and a handful of mappings
# because it is one decision, and because applying half of it is exactly the
# mess it exists to clean up.
PREVIEW_CLEANUP = "preview-cleanup"
PREVIEW_ACTIONS = ("apply", "dismiss", "restore")
# What a preview entry's release will look like, when its name cannot tell:
# {"kind": "preview-watch", "name": ..., "watch": {"all": [conditions]}} sets
# the case's release rule (see _preview_cleanup.normalize_rule), and
# "watch": null goes back to the default. Its own kind, so a rule and a
# cleanup of the same entry can share a batch.
PREVIEW_WATCH = "preview-watch"
# Enough for every mapping a model is likely to have; a bound, because each
# one is a file write.
MAX_PARKS = 40
# Any line of a model-name mapping file, decided or not, changed from the admin
# page's Models tab: {"kind": "mapping-edit", "route", "route_kind",
# "subject", "answer", "if_previous"}. A MAPPING answers a question the queue
# asked; this one answers none -- it re-points, parks, adds or removes a line
# that is already decided, which is how a cleanup's park is taken back or a
# name that went to the wrong model is moved. "answer": null removes the line,
# so the name is unreviewed again and the queue asks about it afresh. Only the
# routes whose answers are model names (or AA slugs), the ones
# _mapping_index.py publishes.
MAPPING_EDIT = "mapping-edit"
# The candidates ruled out for one name ("not this one", see _rejections.py),
# edited from the same place: {"kind": "rejection-edit", "route",
# "route_kind", "subject", "add": [...], "remove": [...]}. Taking a candidate
# off the list lets the queue offer it for that name again.
REJECTION_EDIT = "rejection-edit"
# How long a source's name may be. The longest in any mapping file today is
# under a hundred characters; this only keeps a pasted paragraph out.
MAX_SUBJECT = 200
# A rejection-edit names a handful of candidates, not a list of every model:
# a "none of the current ones" is the queue's answer, not this one's.
MAX_REJECTION_ITEMS = 40
# A model's "not this" hints: what a source name that looks like it must not be
# mapped onto it ("Muse Spark (API)", "the -fp8 quant"). The model-side twin of
# a column's `excludes`, stored the same way -- llm.json's `excludes` on the
# entry -- and shown the same way, under the model wherever the Queue offers it
# as a candidate. {"kind": "model-hints", "name", "excludes": [...],
# "if_previous": [...] | null}; an empty list removes them.
MODEL_HINTS = "model-hints"
MAX_HINT = 160
# A person's word on a model's weights (see _openness.py): {"kind":
# "weights-override", "name", "weights": "open" | "upcoming" | "closed" | null,
# "if_previous": the override the page showed, or null}. Written to
# weights-overrides.json, where it beats every source: "upcoming" keeps a
# release AA still calls closed in front of a person, "closed" lets the mapping
# updaters skip a name no source labels, and null hands the name back to the
# sources. Any name, queued or not -- it answers no question, it corrects the
# verdict the next run asks them with.
WEIGHTS_OVERRIDE = "weights-override"
KINDS = frozenset(
    {
        MAPPING,
        AA_IGNORE,
        CANDIDATES_SKIP,
        QUESTION_HIDE,
        NEW_MODEL,
        MODEL_ADD,
        MODEL_CREATE,
        MODEL_EDIT,
        MODEL_RENAME,
        MODEL_DELETE,
        REFERENCE_ADD,
        REFERENCE_REMOVE,
        BENCHMARK_CREATE,
        BENCHMARK_EDIT,
        BENCHMARK_ORDER,
        PREVIEW_CLEANUP,
        PREVIEW_WATCH,
        MAPPING_EDIT,
        REJECTION_EDIT,
        MODEL_HINTS,
        WEIGHTS_OVERRIDE,
    }
)

BENCHMARK_KINDS = frozenset({BENCHMARK_CREATE, BENCHMARK_EDIT, BENCHMARK_ORDER})

# The kinds that bring a new entry into llm.json. A mapping in the same batch
# may name the entry (batch_created_models), so apply() runs these first.
ADDING_KINDS = (MODEL_CREATE, MODEL_ADD, REFERENCE_ADD)

# The kinds that act on one entry in llm.json. A batch may touch each entry
# once: the records are applied in order and rolled back together, so an edit
# that follows a rename of the same model looks for a name that is no longer
# there and takes every other answer down with it.
MODEL_KINDS = frozenset(
    {
        MODEL_ADD,
        MODEL_CREATE,
        MODEL_EDIT,
        MODEL_RENAME,
        MODEL_DELETE,
        REFERENCE_ADD,
        REFERENCE_REMOVE,
    }
)

# The route whose mapping file runs the other way round: its keys are llm.json
# model names and its values are Artificial Analysis slugs, one or a list.
AA_ROUTE = "update_artificialanalysis_mapping.py"
AA_MODULE = "_artificialanalysis_mapping"

# check_new.py records its own command, so that is the route a new-model
# question appears under in the queue.
NEW_MODEL_ROUTE = "check_new.py"
# The queued kind check_new.py gives a closed release. Not a record kind: its
# answers are a reference-add or a new-model __ignored__, and model-add is
# refused for it -- that would make a closed model an open-weight row.
NEW_CLOSED_MODEL = "new-closed-model"

# What one batch may weigh: the UTF-8 size of the records as the `answers`
# workflow input carries them -- compact JSON, slashes and non-ASCII left
# unescaped, which is how api.php's json_encode and the page's JSON.stringify
# both spell it. GitHub caps a workflow_dispatch input near 64 KB; this leaves
# headroom under that. It is a size rather than a count because a count was
# only ever standing in for one: fifty mapping answers are a few KB, while a
# handful of benchmark-adds with full descriptions can fill a batch. One batch
# is one dispatch whatever it holds, so the workflow's concurrency group (one
# run running, one queued) is served by sending a sitting as one batch, not by
# how many records it has.
MAX_ANSWER_BYTES = 60000


def answers_size(records: object) -> int:
    """Bytes ``records`` take up as the workflow's `answers` input."""
    return len(
        json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )

# Read off edit.py rather than restated: it is the script that has a flag per
# field, so a list here could drift into asking for one that does not exist.
METADATA_FIELDS = tuple(sorted(edit.METADATA_FIELDS))

# A benchmark key: lowercase words joined by single underscores, like every key
# already in llm.json. It becomes edit.py's --flag (underscores to dashes) and a
# mapping file's value, so it is an identifier, not a label.
BENCHMARK_KEY_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
MAX_BENCHMARK_KEY = 48

# What a benchmark record may set, and how long each text may be. The four
# text fields and the three lists are what the site shows a reader; the four
# numeric ones say how a score is read and stored (see _scores.py). Nothing
# else is accepted: `derived` is derive_indexes.py's to declare, and icon_svg
# names a file in icons/ that a record cannot upload.
BENCHMARK_TEXT_FIELDS = {
    "name": 80,
    "short_name": 24,
    "category": 40,
    "description": 2000,
}
BENCHMARK_LIST_FIELDS = ("settings", "excludes", "urls")
BENCHMARK_NUMBER_FIELDS = ("decimals", "range", "round_to", "lower_is_better")
BENCHMARK_FIELDS = (*BENCHMARK_TEXT_FIELDS, *BENCHMARK_LIST_FIELDS, *BENCHMARK_NUMBER_FIELDS)
# Every column says these: test_benchmark_settings.py holds the file to it, and
# the admin queue shows them as the whole of what a mapping is decided on.
BENCHMARK_REQUIRED = ("name", "short_name", "category", "description", "settings", "urls")
# Long enough for "best of native / prompted", short enough to stay a chip --
# test_benchmark_settings.MAX_TAG.
MAX_SETTING_TAG = 30
MAX_LIST_ITEMS = 12
MAX_DECIMALS = 4


class AnswerError(Exception):
    """A record that must not be applied. The message is shown to the sender."""


@dataclass(frozen=True)
class Answer:
    """One validated record, ready to write."""

    index: int
    kind: str
    subject: str
    route: str | None = None
    route_kind: str | None = None
    value: Any = None
    fields: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, Any] = field(default_factory=dict)
    # Provenance for the scores in one edit: the date they were read and the
    # page they were read from. None each means edit.py's own default -- today,
    # credited to nobody.
    score_date: str | None = None
    score_url: str | None = None
    # The file already holds exactly this answer: valid, and nothing to write.
    unchanged: bool = False

    def describe(self) -> str:
        if self.kind == MAPPING:
            return f"{self.route}: {self.subject!r} -> {self.value!r}"
        if self.kind == MAPPING_EDIT:
            if self.value is None:
                return f"{self.route}: remove {self.subject!r} (asked again)"
            return f"{self.route}: {self.subject!r} -> {self.value!r} (edited)"
        if self.kind == MODEL_HINTS:
            if not self.value:
                return f"model {self.subject!r}: no \"not this\" hints"
            return f"model {self.subject!r}: not this -- {'; '.join(self.value)}"
        if self.kind == WEIGHTS_OVERRIDE:
            if self.value is None:
                return f"weights of {self.subject!r}: back to the sources"
            return f"weights of {self.subject!r}: {self.value} (override)"
        if self.kind == REJECTION_EDIT:
            parts = []
            if self.value["add"]:
                parts.append(f"rules out {_listed(self.value['add'])}")
            if self.value["remove"]:
                parts.append(f"offers {_listed(self.value['remove'])} again")
            return f"{self.route}: {self.subject!r} {' and '.join(parts)}"
        if self.kind == CANDIDATES_SKIP:
            return f"{self.route}: {self.subject!r} is none of {_listed(self.value)}"
        if self.kind == QUESTION_HIDE:
            return f"{self.route}: hide {self.subject!r} until another source reports it"
        if self.kind == AA_IGNORE:
            return f"AA suggestions rejected for {self.subject!r}: {', '.join(self.value)}"
        if self.kind == NEW_MODEL:
            return f"new model {self.subject!r} -> {self.value}"
        if self.kind == MODEL_ADD:
            named = ", ".join(f"{k}={v!r}" for k, v in sorted(self.fields.items()))
            return f"add model {self.subject!r}" + (f" ({named})" if named else "")
        if self.kind == MODEL_CREATE:
            named = ", ".join(f"{k}={v!r}" for k, v in sorted(self.fields.items()))
            return f"create model {self.subject!r}" + (f" ({named})" if named else "")
        if self.kind == MODEL_RENAME:
            return f"rename model {self.subject!r} -> {self.value!r}"
        if self.kind == MODEL_DELETE:
            return f"delete model {self.subject!r} and its scores"
        if self.kind == REFERENCE_ADD:
            return f"carry {self.subject!r} as a reference model"
        if self.kind == REFERENCE_REMOVE:
            return f"stop carrying {self.subject!r} as a reference model"
        if self.kind == BENCHMARK_CREATE:
            placed = f" after {self.value!r}" if self.value else ""
            return f"create benchmark {self.subject!r}{placed}"
        if self.kind == BENCHMARK_EDIT:
            return f"edit benchmark {self.subject!r}: {', '.join(sorted(self.fields))}"
        if self.kind == BENCHMARK_ORDER:
            return f"reorder benchmarks ({len(self.value)} columns)"
        if self.kind == PREVIEW_CLEANUP:
            return self.value.describe()
        if self.kind == PREVIEW_WATCH:
            if self.value is None:
                return f"preview {self.subject!r}: back to the default release signal"
            return f"preview {self.subject!r}: wait for {_preview_cleanup.describe_rule(self.value)}"
        changes = sorted([*self.fields, *self.scores])
        described = f"edit model {self.subject!r}: {', '.join(changes)}"
        if self.score_date:
            described += f", dated {self.score_date}"
        if self.score_url:
            described += f", from {self.score_url}"
        return described


@dataclass(frozen=True)
class Failure:
    index: int
    message: str

    def __str__(self) -> str:
        return f"record {self.index}: {self.message}"


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------


def resolve_route(route: Any, route_kind: Any) -> propose.Route:
    """The Route a record names, or raise. Never touches the filesystem."""
    if not isinstance(route, str):
        raise AnswerError("'route' must be a string naming an update_*_mapping.py script")
    by_kind = propose.ROUTES.get(route)
    if by_kind is None:
        known = ", ".join(sorted(propose.ROUTES))
        raise AnswerError(f"unknown route {route!r}; expected one of: {known}")
    if route_kind is None:
        route_kind = "*"
    if not isinstance(route_kind, str):
        raise AnswerError("'route_kind' must be a string")
    resolved = by_kind.get(route_kind, by_kind.get("*"))
    if resolved is None:
        known = ", ".join(sorted(by_kind))
        raise AnswerError(
            f"route {route!r} has no kind {route_kind!r}; expected one of: {known}"
        )
    return resolved


def mapping_path(route: propose.Route) -> Path:
    """The file a Route owns, checked to be one of ours.

    The path comes from the hard-coded table, so this cannot fail today; it is
    here so that a future route pointing somewhere odd fails loudly instead of
    letting a caller write outside the repo.
    """
    module = importlib.import_module(route.module)
    path = getattr(module, route.mapping_const)
    if path.parent != HERE or not fnmatch.fnmatch(path.name, "*mapping*.json"):
        raise AnswerError(f"route {route.module} points outside the mapping files: {path}")
    return path


def writer_for(route: propose.Route):
    return getattr(importlib.import_module(route.module), route.writer)


def current_value(route: propose.Route, subject: str) -> list[str] | None:
    """What the mapping file says about subject now, as a list, or None.

    A list because the Artificial Analysis file's values may be one -- a curated
    priority order of slugs -- and propose.recorded_value returns None for those,
    which would make a staleness check silently blind to exactly the entries
    most worth checking.
    """
    path = mapping_path(route)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict) or subject not in raw:
        return None
    return as_list(raw[subject])


def as_list(value: Any) -> list[str] | None:
    if isinstance(value, str):
        return [value] if value else None
    if isinstance(value, list):
        items = [v for v in value if isinstance(v, str) and v]
        return items or None
    return None


# --------------------------------------------------------------------------
# the queue
# --------------------------------------------------------------------------


def load_queue(path: str | Path | None) -> set[tuple[str, str, str]]:
    """(route, kind, subject) for every question the pipeline actually asked.

    Reads either the raw JSONL _prompts.record() writes or the published
    pending.json. Requiring an answer's subject to appear here is what keeps a
    valid-looking batch from attaching scores to models nobody asked about: the
    answer space stops being "any string" and becomes "one of these questions".
    """
    if path is None:
        return set()
    path = Path(path)
    if not path.exists():
        raise AnswerError(f"queue file not found: {path}")

    # Both formats start with "{", so sniff by parsing rather than by first
    # character: a multi-line JSONL report is not one JSON document.
    entries: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8").strip()
    doc: Any = None
    if path.suffix != ".jsonl":
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            doc = None
    if isinstance(doc, dict) and "questions" in doc:
        entries = [e for e in doc["questions"] if isinstance(e, dict)]
    else:
        entries = _prompts.load(path)

    queue: set[tuple[str, str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        route = entry.get("route") or propose.script_of(entry)
        kind = entry.get("route_kind") or entry.get("kind") or ""
        subject = entry.get("subject") or ""
        if route and subject:
            queue.add((route, kind, subject))
    return queue


def in_queue(queue: set[tuple[str, str, str]], route: str, kind: str, subject: str) -> bool:
    # The queue records the prompt's own kind ("aa-mapping", "llmstats-model",
    # ...), which is also the route discriminator; "*" means the route asks one
    # kind of question, so any recorded kind for it matches.
    if (route, kind, subject) in queue:
        return True
    return any(r == route and s == subject for r, _k, s in queue)


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def needs_aa_slugs(records: Sequence[dict[str, Any]]) -> bool:
    """True when some record needs the live Artificial Analysis slug list."""
    for record in records:
        if not isinstance(record, dict):
            continue
        if record.get("kind") in (AA_IGNORE, REFERENCE_ADD):
            return True
        if record.get("kind") in (MAPPING, CANDIDATES_SKIP, MAPPING_EDIT, REJECTION_EDIT) \
                and record.get("route") == AA_ROUTE:
            return True
    return False


def validate(
    records: Sequence[Any],
    *,
    llm_path: Path = DEFAULT_LLM_JSON,
    universes: dict[str, list[str]] | None = None,
    queue: set[tuple[str, str, str]] | None = None,
    require_queue: bool = True,
) -> tuple[list[Answer], list[Failure]]:
    """(answers, failures). Reads only -- nothing here writes."""
    if not isinstance(records, (list, tuple)):
        return [], [Failure(0, "expected a JSON array of records")]
    if not records:
        return [], [Failure(0, "no records to apply")]
    size = answers_size(records)
    if size > MAX_ANSWER_BYTES:
        return [], [Failure(
            0, f"{size} bytes of answers; at most {MAX_ANSWER_BYTES} per batch"
        )]

    if universes is None:
        universes = propose.build_universes(llm_path, skip_aa=not needs_aa_slugs(records))
    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    model_names = {m.get("name") for m in doc.get("models", []) if isinstance(m, dict)}
    benchmarks = editable_benchmarks(doc)
    queue = queue if queue is not None else set()
    created = batch_created_models(records, model_names)
    created_benchmarks = batch_created_benchmarks(records, doc)
    # A score may go to a column the same batch creates: apply() makes the
    # columns first, so a new benchmark and the numbers it was added for are
    # one sitting rather than two runs.
    scoreable = {**benchmarks, **{key: {} for key in created_benchmarks}}
    if created_benchmarks:
        universes = {
            **universes,
            propose.BENCHMARKS: sorted(
                {*(universes.get(propose.BENCHMARKS) or []), *created_benchmarks}
            ),
        }

    answers: list[Answer] = []
    failures: list[Failure] = []
    for index, record in enumerate(records):
        try:
            answers.append(
                _validate_one(
                    index,
                    record,
                    universes=universes,
                    model_names=model_names,
                    benchmarks=scoreable,
                    queue=queue,
                    require_queue=require_queue,
                    created=created,
                    doc=doc,
                )
            )
        except AnswerError as exc:
            failures.append(Failure(index, str(exc)))

    seen: set[tuple[str, str | None, str | None, str]] = set()
    reported: set[int] = set()
    for answer in answers:
        key = (answer.kind, answer.route, answer.route_kind, answer.subject)
        if key in seen:
            failures.append(Failure(answer.index, f"answered twice in one batch: {answer.subject!r}"))
            reported.add(answer.index)
        seen.add(key)

    # One entry, one record. The batch is applied in order and rolled back
    # together, so an edit sent alongside a rename of the same model would be
    # looking for a name that no longer exists -- and would take every other
    # answer in the sitting down with it. A rename's new name counts as touched
    # too: creating it in the same batch is the same collision seen from the
    # other end.
    touched: dict[str, str] = {}
    for answer in answers:
        cleanup = answer.kind == PREVIEW_CLEANUP and answer.value.action == "apply"
        if answer.kind not in MODEL_KINDS and not cleanup:
            continue
        names = [answer.subject] + ([answer.value] if answer.kind == MODEL_RENAME else [])
        if cleanup and answer.value.rename:
            names.append(answer.value.rename)
        for name in names:
            if name in touched and answer.index not in reported:
                failures.append(
                    Failure(
                        answer.index,
                        f"{name!r} is touched twice in one batch (also by a "
                        f"{touched[name]} record); send the second one after this run",
                    )
                )
                reported.add(answer.index)
            touched.setdefault(name, answer.kind)

    # One column, one record, for the same reason as one model, one record: an
    # edit applied after a create of the same key would be a second, partial
    # description of a column the first record already described in full.
    columns: set[str] = set()
    for answer in answers:
        if answer.kind not in BENCHMARK_KINDS:
            continue
        if answer.subject in columns and answer.index not in reported:
            failures.append(
                Failure(
                    answer.index,
                    f"benchmark {answer.subject!r} is touched twice in one batch; "
                    "send the second one after this run",
                )
            )
            reported.add(answer.index)
        columns.add(answer.subject)

    failures.extend(_mapping_edit_failures(answers, reported))
    failures.extend(_reference_floor_failures(answers, reported))

    return answers, failures


def batch_created_benchmarks(records: Sequence[Any], doc: dict[str, Any]) -> frozenset[str]:
    """The benchmark keys this batch adds to llm.json.

    Read for shape only, like batch_created_models(): the create record is
    validated on its own, and the batch fails with it if it is refused, so a
    score or a mapping can never be left pointing at a column that was not made.
    """
    existing = doc.get("benchmarks") or {}
    keys = set()
    for record in records:
        if not isinstance(record, dict) or record.get("kind") != BENCHMARK_CREATE:
            continue
        key = record.get("key")
        if isinstance(key, str) and BENCHMARK_KEY_RE.fullmatch(key) and key not in existing:
            keys.add(key)
    return frozenset(keys)


def batch_created_models(records: Sequence[Any], model_names: set[str]) -> frozenset[str]:
    """The models this batch adds to llm.json, by name.

    A mapping may answer with one of them: a release a board lists before
    Artificial Analysis does is added and mapped in one sitting, rather than
    added in one run and mapped in the next once the queue offers it. Only the
    shape is read here -- the create record is validated on its own, and if it
    fails, the batch fails with it, so a mapping can never be left pointing at a
    model that was not made. apply() runs the creates first, so the order the
    records arrive in does not matter.

    A reference-add counts too: it creates the entry as well as carrying the
    slug, so a closed release Artificial Analysis offers and the board names
    that already list it go in one sitting, the same as an open one.
    """
    names = set()
    for record in records:
        if not isinstance(record, dict) or record.get("kind") not in ADDING_KINDS:
            continue
        name = record.get("name")
        if isinstance(name, str) and _rename.SLUG_RE.fullmatch(name) and name not in model_names:
            names.add(name)
    return frozenset(names)


def _reference_floor_failures(
    answers: Sequence[Answer], reported: set[int]
) -> list[Failure]:
    """Refuse a batch that would leave no reference models at all.

    Per-record validation cannot see this: each remove is legal on its own, and
    it is only the last one that empties the list. The count is taken over the
    whole batch -- adds included, so swapping the final model for another in
    one sitting is allowed, which is the one shape this floor must not block.
    Reported against the last remove, because that is the record to drop.
    """
    removes = [a for a in answers if a.kind == REFERENCE_REMOVE]
    if not removes:
        return []
    slugs = set(_reference.load_reference_slugs())
    slugs.difference_update(a.subject for a in removes)
    slugs.update(a.subject for a in answers if a.kind == REFERENCE_ADD)
    if len(slugs) >= _reference.MIN_REFERENCE_MODELS:
        return []
    last = removes[-1]
    if last.index in reported:
        return []
    return [
        Failure(
            last.index,
            "this batch would leave no reference models; the index needs at "
            "least one closed model to be measured against, so keep one or add "
            "its replacement in the same batch",
        )
    ]


def _validate_one(
    index: int,
    record: Any,
    *,
    universes: dict[str, list[str]],
    model_names: set[str],
    benchmarks: dict[str, Any],
    queue: set[tuple[str, str, str]],
    require_queue: bool,
    created: frozenset[str] = frozenset(),
    doc: dict[str, Any] | None = None,
) -> Answer:
    if not isinstance(record, dict):
        raise AnswerError("expected an object")
    kind = record.get("kind")
    if kind not in KINDS:
        raise AnswerError(f"unknown kind {kind!r}; expected one of: {', '.join(sorted(KINDS))}")

    for forbidden in ("module", "writer", "mapping_const", "path", "file"):
        if forbidden in record:
            raise AnswerError(
                f"{forbidden!r} is not accepted from a record; a route names the file"
            )

    if kind == MAPPING:
        return _validate_mapping(index, record, universes, queue, require_queue, created)
    if kind == CANDIDATES_SKIP:
        return _validate_candidates_skip(index, record, universes, queue, require_queue)
    if kind == QUESTION_HIDE:
        return _validate_question_hide(index, record, queue, require_queue)
    if kind == MAPPING_EDIT:
        return _validate_mapping_edit(index, record, universes, created, doc)
    if kind == MODEL_HINTS:
        return _validate_model_hints(index, record, model_names, doc or {})
    if kind == WEIGHTS_OVERRIDE:
        return _validate_weights_override(index, record)
    if kind == REJECTION_EDIT:
        return _validate_rejection_edit(index, record, universes)
    if kind == AA_IGNORE:
        return _validate_aa_ignore(index, record, universes, model_names, queue, require_queue)
    if kind == NEW_MODEL:
        return _validate_new_model(index, record, model_names, queue, require_queue)
    if kind == MODEL_ADD:
        return _validate_model_add(index, record, model_names, queue, require_queue)
    if kind == MODEL_CREATE:
        return _validate_model_create(index, record, model_names)
    if kind == MODEL_RENAME:
        return _validate_model_rename(index, record, model_names)
    if kind == MODEL_DELETE:
        return _validate_model_delete(index, record, model_names)
    if kind in (REFERENCE_ADD, REFERENCE_REMOVE):
        return _validate_reference(index, record, kind, universes)
    if kind == BENCHMARK_CREATE:
        return _validate_benchmark_create(index, record, doc or {})
    if kind == BENCHMARK_EDIT:
        return _validate_benchmark_edit(index, record, doc or {})
    if kind == BENCHMARK_ORDER:
        return _validate_benchmark_order(index, record, doc or {})
    if kind == PREVIEW_CLEANUP:
        return _validate_preview_cleanup(index, record, model_names, benchmarks, doc or {})
    if kind == PREVIEW_WATCH:
        return _validate_preview_watch(index, record, model_names)
    # A model-edit answers no queued question -- it is free-form maintenance of
    # an entry that already exists -- so it is bounded by the model having to
    # exist and by the field and benchmark whitelists instead.
    return _validate_model_edit(index, record, model_names, benchmarks)


def _subject_of(record: dict[str, Any], field_name: str = "subject") -> str:
    subject = record.get(field_name)
    if not isinstance(subject, str) or not subject.strip():
        raise AnswerError(f"{field_name!r} must be a non-empty string")
    return subject


def _check_previous(record: dict[str, Any], actual: list[str] | None) -> None:
    """Refuse a record written against a stale view of the file.

    The page may be working from a queue up to three hours old, so between
    render and submit the key can have been answered another way -- by the
    other phone, by a merged proposal PR, by somebody at a terminal. Carrying
    what the sender believed the file held turns that from a silent clobber
    into a rejected record they can look at again.
    """
    if "if_previous" not in record:
        raise AnswerError(
            "'if_previous' is required: send what the queue said the file held "
            "(null when the name is unanswered)"
        )
    expected = as_list(record["if_previous"])
    if expected != actual:
        raise AnswerError(
            f"stale: the file now says {actual!r}, not {expected!r}; re-read the queue"
        )


def _check_polarity(subject: str, value: str, universes: dict[str, list[str]]) -> None:
    """Refuse a label that prints a column's complement as the column itself.

    Six "non-hallucination" labels were filed under the hallucination rate that
    way, which stored the best models' numbers as the worst.
    """
    inverse = _inverse.PREFIX + value
    if inverse in (universes.get(propose.INVERSE) or []) and _inverse.prints_inverse(subject, value):
        raise AnswerError(
            f"{subject!r} prints the opposite of {value!r}; map it onto {inverse!r}, "
            "which stores 100 minus the printed number"
        )


def _validate_mapping(
    index: int,
    record: dict[str, Any],
    universes: dict[str, list[str]],
    queue: set[tuple[str, str, str]],
    require_queue: bool,
    created: frozenset[str] = frozenset(),
) -> Answer:
    route_name = record.get("route")
    route = resolve_route(route_name, record.get("route_kind"))
    mapping_path(route)  # rejects a route pointing outside the mapping files
    subject = _subject_of(record)
    route_kind = record.get("route_kind") or "*"
    value = record.get("answer")

    # The same answer sent again after it landed. The page can still list a
    # question the file has settled -- a merge that answers it, say, until the
    # refresh behind that merge republishes the queue. Refusing the repeat
    # protects nothing, since there is nothing to write, and it takes every other
    # answer of the batch with it (2026-11-27 and 2026-12-26). So the queue and
    # what the sender believed the file held are not asked about here. A
    # *different* answer to a settled question is still refused below.
    if (
        isinstance(value, str)
        and value not in (PENDING, CLOSED_WEIGHTS)
        and current_value(route, subject) == [value]
    ):
        return Answer(
            index=index,
            kind=MAPPING,
            subject=subject,
            route=route_name,
            route_kind=route_kind,
            value=value,
            unchanged=True,
        )

    if require_queue and not in_queue(queue, route_name, route_kind, subject):
        raise AnswerError(
            f"{subject!r} is not a question {route_name} asked; "
            "only queued questions can be answered"
        )

    if not isinstance(value, str) or not value:
        raise AnswerError("'answer' must be a non-empty string")
    if value == PENDING:
        raise AnswerError(
            "__pending__ is a parking marker, not an answer: writing it would "
            "undo a recorded decision and re-queue the name for good"
        )
    if value == CLOSED_WEIGHTS:
        raise AnswerError(
            "__closed_weights__ is recorded from the source's own claim, not by "
            "hand; use __unmappable__ to decline a name"
        )
    # A model this batch creates is as good as one llm.json already has: see
    # batch_created_models(). Only for a route whose answers are model names.
    if value not in HUMAN_SENTINELS and not (route.universe == propose.MODELS and value in created):
        options = propose.options_for(route, universes)
        if not options:
            # Never fall back to the queue's own candidate list the way
            # propose.py does: that is graceful degradation for a suggestion and
            # a validation bypass for an answer.
            raise AnswerError(
                f"the {route.universe} list is empty (its source was unreachable), "
                "so no answer for this route can be checked"
            )
        if value not in options:
            raise AnswerError(f"{value!r} is not one of the known {route.universe}")

    if route_name == AA_ROUTE:
        # This file runs the other way round: the key is an llm.json model name
        # and the value is the AA slug. Checking the value alone would let a
        # perfectly plausible, entirely wrong line through.
        if subject not in (universes.get(propose.MODELS) or []):
            raise AnswerError(f"{subject!r} is not a model in llm.json")

    _check_polarity(subject, value, universes)
    _check_previous(record, current_value(route, subject))
    return Answer(
        index=index,
        kind=MAPPING,
        subject=subject,
        route=route_name,
        route_kind=route_kind,
        value=value,
    )


# The universes a mapping-edit may touch: the files whose answers are model
# names, the Artificial Analysis file (model -> slug), and the benchmark-label
# files (a card's or llm-stats' label -> column), which the Benchmarks tab
# edits. A rejection-edit is about the queue's model candidates only.
EDITABLE_UNIVERSES = (propose.MODELS, propose.AA_SLUGS, propose.BENCHMARKS)
REJECTION_UNIVERSES = (propose.MODELS, propose.AA_SLUGS)


def _editable_route(
    record: dict[str, Any], universes: tuple[str, ...] = EDITABLE_UNIVERSES
) -> tuple[str, str, propose.Route]:
    route_name = record.get("route")
    route = resolve_route(route_name, record.get("route_kind"))
    mapping_path(route)  # rejects a route pointing outside the mapping files
    if route.universe not in universes:
        raise AnswerError(
            f"{route_name} maps names onto {route.universe}; only "
            f"{' and '.join(universes)} mappings are edited this way"
        )
    return route_name, record.get("route_kind") or "*", route


def _source_name(record: dict[str, Any]) -> str:
    subject = _subject_of(record)
    if subject != subject.strip() or len(subject) > MAX_SUBJECT or any(
        ord(ch) < 32 or ord(ch) == 127 for ch in subject
    ):
        raise AnswerError(
            f"'subject' must be a source's name as it publishes it: no surrounding "
            f"spaces, no control characters, at most {MAX_SUBJECT} characters"
        )
    return subject


def _contradicting_match(subject: str, value: str, options: list[str]) -> str | None:
    """The model the matcher would propose for subject, when it is not value.

    test_propose.py replays every model mapping through the matcher and fails
    on one it would propose differently, because a name normalizing to exactly
    one model's name *is* that model by construction. A hand edit is held to
    the same rule here, so it is refused with a reason instead of reddening the
    next run.
    """
    tail = subject.rsplit("/", 1)[-1] if "/" in subject else subject
    match, _ = _matching.propose(tail, options)
    if match is not None and match.option != value:
        return match.option
    return None


def _validate_mapping_edit(
    index: int,
    record: dict[str, Any],
    universes: dict[str, list[str]],
    created: frozenset[str] = frozenset(),
    doc: dict[str, Any] | None = None,
) -> Answer:
    """Re-point, park, add or remove any line of a model mapping file.

    No queue check: the line is usually one the queue stopped asking about long
    ago, which is the point. What holds it instead is everything else a
    MAPPING is held to -- the route from the table, the answer from the route's
    own list, if_previous against the file -- plus the matcher's exact tier,
    and the AA file's key having to be a model.
    """
    route_name, route_kind, route = _editable_route(record)
    subject = _source_name(record)
    if "answer" not in record:
        raise AnswerError("'answer' is required: a name from the route's list, "
                          "__unmappable__, or null to remove the line")
    value = record.get("answer")
    models = universes.get(propose.MODELS) or []
    if value is not None:
        if not isinstance(value, str) or not value:
            raise AnswerError("'answer' must be a non-empty string, or null to remove the line")
        if value == PENDING:
            raise AnswerError(
                "__pending__ is a parking marker, not an answer; send null to "
                "remove the line and have the name asked again"
            )
        if value == CLOSED_WEIGHTS:
            raise AnswerError(
                "__closed_weights__ is recorded from the source's own claim, not by "
                "hand; use __unmappable__ to decline a name"
            )
        if value not in HUMAN_SENTINELS and not (route.universe == propose.MODELS and value in created):
            options = propose.options_for(route, universes)
            if not options:
                raise AnswerError(
                    f"the {route.universe} list is empty (its source was unreachable), "
                    "so no answer for this route can be checked"
                )
            if value not in options:
                raise AnswerError(f"{value!r} is not one of the known {route.universe}")
        if route.universe in (propose.MODELS, propose.BENCHMARKS) and value not in SENTINELS:
            _check_polarity(subject, value, universes)
            # The options test_propose.py replays against: every model, or
            # every column key -- the derived ones included, as there.
            options = (
                sorted({*models, *created}) if route.universe == propose.MODELS
                else sorted({*(doc or {}).get("benchmarks", {}), *(universes.get(propose.BENCHMARKS) or [])})
            )
            other = _contradicting_match(subject, value, options)
            if other is not None:
                raise AnswerError(
                    f"{subject!r} normalizes to exactly {other!r}, so it cannot be "
                    f"mapped onto {value!r}; the matcher, and the test that replays "
                    "every mapping through it, would disagree"
                )
    if route_name == AA_ROUTE and subject not in models:
        raise AnswerError(f"{subject!r} is not a model in llm.json")

    actual = current_value(route, subject)
    _check_previous(record, actual)
    if value is None and actual is None:
        raise AnswerError(f"{subject!r} is not in {mapping_path(route).name}; nothing to remove")
    if value is not None and actual == [value]:
        raise AnswerError(f"{subject!r} already maps to {value!r}")
    return Answer(
        index=index,
        kind=MAPPING_EDIT,
        subject=subject,
        route=route_name,
        route_kind=route_kind,
        value=value,
    )


def _validate_rejection_edit(
    index: int,
    record: dict[str, Any],
    universes: dict[str, list[str]],
) -> Answer:
    """Add candidates to, or take them off, one name's "not these" list.

    A candidate added has to be in the route's list, like a candidates-skip's;
    one taken off only has to be on the list now -- a model since deleted is
    exactly the stale entry worth clearing.
    """
    route_name, route_kind, route = _editable_route(record, REJECTION_UNIVERSES)
    subject = _source_name(record)
    lists: dict[str, list[str]] = {}
    for name in ("add", "remove"):
        items = record.get(name) or []
        if not isinstance(items, list) or not all(isinstance(i, str) and i for i in items):
            raise AnswerError(f"{name!r} must be a list of names")
        if len(items) > MAX_REJECTION_ITEMS:
            raise AnswerError(f"{name!r} names {len(items)}; at most {MAX_REJECTION_ITEMS} per record")
        lists[name] = sorted(set(items))
    if not lists["add"] and not lists["remove"]:
        raise AnswerError("nothing to change: 'add' and 'remove' are both empty")
    both = set(lists["add"]) & set(lists["remove"])
    if both:
        raise AnswerError(f"both added and removed: {', '.join(sorted(both))}")
    if any(o in SENTINELS for o in lists["add"]):
        raise AnswerError("a sentinel is an answer, not a candidate; it cannot be ruled out")
    if route_name == AA_ROUTE and subject not in (universes.get(propose.MODELS) or []):
        raise AnswerError(f"{subject!r} is not a model in llm.json")
    if lists["add"]:
        known = universes.get(route.universe) or []
        if not known:
            raise AnswerError(
                f"the {route.universe} list is empty (its source was unreachable), "
                "so the candidates cannot be checked"
            )
        unknown = [o for o in lists["add"] if o not in known]
        if unknown:
            raise AnswerError(f"not among the known {route.universe}: {', '.join(unknown)}")
    current = _rejections.rejected(route_name, subject)
    missing = [o for o in lists["remove"] if o not in current]
    if missing:
        raise AnswerError(
            f"stale: {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not ruled "
            f"out for {subject!r} now; re-read the page"
        )
    already = [o for o in lists["add"] if o in current]
    if already:
        raise AnswerError(f"already ruled out for {subject!r}: {', '.join(already)}")
    return Answer(
        index=index,
        kind=REJECTION_EDIT,
        subject=subject,
        route=route_name,
        route_kind=route_kind,
        value=lists,
    )


def _validate_model_hints(
    index: int, record: dict[str, Any], model_names: set[str], doc: dict[str, Any]
) -> Answer:
    """A model's "not this" hints, held to what a column's `excludes` is: a few
    short phrases, one line each, an empty list meaning none."""
    name = _subject_of(record, "name")
    if name not in model_names:
        raise AnswerError(f"{name!r} is not a model in llm.json")
    items = record.get("excludes")
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        raise AnswerError("'excludes' must be a list of phrases (empty to remove them)")
    hints: list[str] = []
    for item in items:
        text = item.strip()
        if not text:
            continue
        if len(text) > MAX_HINT or any(ord(ch) < 32 for ch in text):
            raise AnswerError(f"a hint is one line of at most {MAX_HINT} characters: {text[:40]!r}")
        if text not in hints:
            hints.append(text)
    if len(hints) > MAX_LIST_ITEMS:
        raise AnswerError(f"{len(hints)} hints; at most {MAX_LIST_ITEMS}")
    if "if_previous" not in record:
        raise AnswerError("'if_previous' is required: the hints the page showed (null for none)")
    expected = as_list(record.get("if_previous")) or []
    model = next((m for m in doc.get("models") or []
                  if isinstance(m, dict) and m.get("name") == name), {})
    current = [h for h in model.get("excludes") or [] if isinstance(h, str)]
    if current != expected:
        raise AnswerError(f"stale: {name!r}'s hints are now {current!r}, not {expected!r}; re-read the page")
    if hints == current:
        raise AnswerError(f"{name!r} already has exactly these hints")
    return Answer(index=index, kind=MODEL_HINTS, subject=name, value=hints,
                  fields={"if_previous": as_list(record.get("if_previous")) or []})


def _validate_weights_override(index: int, record: dict[str, Any]) -> Answer:
    """One model's weight status set by hand, or handed back to the sources."""
    name = _subject_of(record, "name")
    if len(name) > MAX_SUBJECT or any(ord(ch) < 32 for ch in name):
        raise AnswerError(f"a model name is one line of at most {MAX_SUBJECT} characters")
    if not _openness.normalize(name):
        raise AnswerError(f"{name!r} has no letters or digits to match a model by")
    if "weights" not in record:
        raise AnswerError(
            f"'weights' is required: one of {', '.join(_openness.STATUSES)}, or null to clear"
        )
    weights = record.get("weights")
    if weights is not None and weights not in _openness.STATUSES:
        raise AnswerError(
            f"'weights' must be one of {', '.join(_openness.STATUSES)}, or null; got {weights!r}"
        )
    if "if_previous" not in record:
        raise AnswerError("'if_previous' is required: the override the page showed (null for none)")
    current = _openness.override_for(name)
    if record.get("if_previous") != current:
        raise AnswerError(
            f"stale: {name!r}'s weights override is now {current!r}, not "
            f"{record.get('if_previous')!r}; re-read the page"
        )
    if weights == current:
        raise AnswerError(f"{name!r} already has exactly this override")
    return Answer(index=index, kind=WEIGHTS_OVERRIDE, subject=name, value=weights)


def _mapping_edit_failures(answers: Sequence[Answer], reported: set[int]) -> list[Failure]:
    """Refuse a mapping-edit that collides with another record of the batch.

    Two records about one line -- a queue answer and an edit, or two edits
    under different route kinds -- would be applied in turn, the second over
    the first, each checked against the file as it was before either. And an
    edit onto a model the batch renames or deletes names a model that is not
    there by the time it is written.
    """
    failures: list[Failure] = []
    lines: dict[tuple[str, str], int] = {}
    for answer in answers:
        if answer.kind not in (MAPPING, MAPPING_EDIT):
            continue
        route = resolve_route(answer.route, answer.route_kind)
        line = (mapping_path(route).name, answer.subject)
        if line in lines and answer.index not in reported:
            failures.append(Failure(
                answer.index,
                f"{answer.subject!r} in {line[0]} is answered twice in one batch",
            ))
            reported.add(answer.index)
        lines.setdefault(line, answer.index)

    going: dict[str, str] = {}
    for answer in answers:
        if answer.kind in (MODEL_RENAME, MODEL_DELETE):
            going[answer.subject] = answer.kind
        elif answer.kind == PREVIEW_CLEANUP and answer.value.action == "apply" and answer.value.rename:
            going[answer.subject] = PREVIEW_CLEANUP
    for answer in answers:
        if answer.kind == MODEL_HINTS and answer.subject in going and answer.index not in reported:
            failures.append(Failure(
                answer.index,
                f"{answer.subject!r} is also changed by a {going[answer.subject]} record in this "
                "batch; edit its hints after this run",
            ))
            reported.add(answer.index)
            continue
        if answer.kind != MAPPING_EDIT or answer.index in reported:
            continue
        # The AA file is keyed by the model, every other file names it as the value.
        named = answer.subject if answer.route == AA_ROUTE else answer.value
        if named in going:
            failures.append(Failure(
                answer.index,
                f"{named!r} is also changed by a {going[named]} record in this batch; "
                "edit its mappings after this run",
            ))
            reported.add(answer.index)
    return failures


def _listed(options: list[str], limit: int = 8) -> str:
    """A list for a log line: an __all_known__ skip names hundreds."""
    if len(options) <= limit:
        return ", ".join(options)
    return f"{', '.join(options[:limit])} and {len(options) - limit} more"


def _validate_candidates_skip(
    index: int,
    record: dict[str, Any],
    universes: dict[str, list[str]],
    queue: set[tuple[str, str, str]],
    require_queue: bool,
) -> Answer:
    """Rule candidates out for a queued name, answering nothing else.

    Held to the same rules as a mapping, minus the value: the route comes from
    the table, the question has to be one the queue asked, and every candidate
    named has to be in the route's own list -- a rejection of a name nothing
    could ever propose is noise in a file somebody has to read.
    """
    route_name = record.get("route")
    resolve_route(route_name, record.get("route_kind"))
    subject = _subject_of(record)
    route_kind = record.get("route_kind") or "*"
    if require_queue and not in_queue(queue, route_name, route_kind, subject):
        raise AnswerError(
            f"{subject!r} is not a question {route_name} asked; "
            "only queued questions can be answered"
        )
    options = record.get("answer")
    route = resolve_route(route_name, route_kind)
    known = propose.options_for(route, universes)
    if options == ALL_KNOWN:
        if not known:
            raise AnswerError(
                f"the {route.universe} list is empty (its source was unreachable), "
                f"so {ALL_KNOWN} would rule out nothing"
            )
        options = [o for o in known if o not in SENTINELS]
    if not isinstance(options, list) or not options or not all(
        isinstance(o, str) and o for o in options
    ):
        raise AnswerError(
            "'answer' must be a non-empty list of the candidates being ruled out, "
            f"or {ALL_KNOWN!r}"
        )
    if any(o in SENTINELS for o in options):
        raise AnswerError("a sentinel is an answer, not a candidate; it cannot be ruled out")
    if not known:
        raise AnswerError(
            f"the {route.universe} list is empty (its source was unreachable), "
            "so the candidates cannot be checked"
        )
    unknown = [o for o in options if o not in known]
    if unknown:
        raise AnswerError(f"not among the known {route.universe}: {', '.join(sorted(unknown))}")
    return Answer(
        index=index,
        kind=CANDIDATES_SKIP,
        subject=subject,
        route=route_name,
        route_kind=route_kind,
        value=sorted(set(options)),
    )


def _validate_question_hide(
    index: int,
    record: dict[str, Any],
    queue: set[tuple[str, str, str]],
    require_queue: bool,
) -> Answer:
    """Hide a queued model name until another source reports one like it.

    Only routes answered with a model name: a benchmark label or an Artificial
    Analysis slug question has no other source that could bring it back, so
    hiding one would be burying it.
    """
    route_name = record.get("route")
    route_kind = record.get("route_kind") or "*"
    resolve_route(route_name, route_kind)
    if not _hidden.hideable(route_name, route_kind):
        raise AnswerError(
            f"{route_name} is not answered with a model name; only those questions can be "
            "hidden until another source reports them"
        )
    subject = _subject_of(record)
    _require_queued(queue, require_queue, route_name, route_kind, subject, route_name)
    if "answer" in record and record["answer"] is not None:
        raise AnswerError("a question-hide carries no 'answer'")
    return Answer(
        index=index, kind=QUESTION_HIDE, subject=subject,
        route=route_name, route_kind=route_kind,
    )


def _require_queued(
    queue: set[tuple[str, str, str]],
    require_queue: bool,
    route: str,
    kind: str,
    subject: str,
    asked_by: str,
) -> None:
    if require_queue and not in_queue(queue, route, kind, subject):
        raise AnswerError(
            f"{subject!r} is not a question {asked_by} asked; "
            "only queued questions can be answered"
        )


def _validate_aa_ignore(
    index: int,
    record: dict[str, Any],
    universes: dict[str, list[str]],
    model_names: set[str],
    queue: set[tuple[str, str, str]],
    require_queue: bool,
) -> Answer:
    subject = _subject_of(record)
    if subject not in model_names:
        raise AnswerError(f"{subject!r} is not a model in llm.json")
    _require_queued(queue, require_queue, AA_ROUTE, "aa-mapping", subject, AA_ROUTE)
    slugs = record.get("answer")
    if not isinstance(slugs, list) or not slugs or not all(isinstance(s, str) and s for s in slugs):
        raise AnswerError("'answer' must be a non-empty list of the AA slugs being rejected")
    known = universes.get(propose.AA_SLUGS) or []
    if not known:
        raise AnswerError(
            "the Artificial Analysis slug list is empty (its source was unreachable), "
            "so rejected slugs cannot be checked"
        )
    unknown = [s for s in slugs if s not in known]
    if unknown:
        raise AnswerError(f"not Artificial Analysis slugs: {', '.join(sorted(unknown))}")
    return Answer(index=index, kind=AA_IGNORE, subject=subject, value=list(slugs))


def _validate_new_model(
    index: int,
    record: dict[str, Any],
    model_names: set[str],
    queue: set[tuple[str, str, str]],
    require_queue: bool,
) -> Answer:
    subject = _subject_of(record)
    _require_queued(queue, require_queue, NEW_MODEL_ROUTE, NEW_MODEL, subject, NEW_MODEL_ROUTE)
    value = record.get("answer")
    if value != _new_models.IGNORED:
        # __added__ is not the other half of this answer. apply_decisions() only
        # keeps it when the entry is already in llm.json; for a slug that is not,
        # it logs "left alone", clears the line and never dismisses the slug, so
        # check_new.py offers the model again on the very next run, forever.
        # "Yes, add it" is a model-add record: run add.py, then record __added__.
        raise AnswerError(
            f"'answer' must be {_new_models.IGNORED!r}; to add a model send a "
            f"{MODEL_ADD!r} record instead"
        )
    if subject in model_names:
        raise AnswerError(
            f"{subject!r} is already in llm.json; ignoring it would remove the entry "
            "and its scores -- send a model-edit or delete it deliberately"
        )
    return Answer(index=index, kind=NEW_MODEL, subject=subject, value=value)


def _validate_model_add(
    index: int,
    record: dict[str, Any],
    model_names: set[str],
    queue: set[tuple[str, str, str]],
    require_queue: bool,
) -> Answer:
    subject = _subject_of(record, "name")
    if subject in model_names:
        raise AnswerError(f"{subject!r} is already in llm.json")
    # Without this an arbitrary string becomes an llm.json entry: add.py builds
    # one from whatever name it is handed, prefilling what Artificial Analysis
    # knows and leaving the rest blank, so a junk slug lands as a junk model.
    _require_queued(queue, require_queue, NEW_MODEL_ROUTE, NEW_MODEL, subject, NEW_MODEL_ROUTE)
    # A closed verdict is often only "the weights are not out yet": a lab
    # announces an open release and ships the weights days later, and AA labels
    # it closed until then. So the person may overrule it -- but only by saying
    # so in the record, never by a plain model-add that happens to name one.
    override = record.get("open_weights")
    if override not in (None, True):
        raise AnswerError("'open_weights' may only be true: it overrules a closed verdict")
    if (NEW_MODEL_ROUTE, NEW_CLOSED_MODEL, subject) in queue:
        if override is not True:
            raise AnswerError(
                f"{subject!r} is a closed-weights release; carry it as a reference model "
                f"(a {REFERENCE_ADD!r} record), ignore it, or add it as open with "
                "'open_weights': true if its weights are coming"
            )
    elif override is not None:
        raise AnswerError(
            f"'open_weights' overrules a closed verdict, and {subject!r} was not offered as closed"
        )
    # Optional, as for a model-create: what the person already knows about the
    # release (the Models tab's "Add a model" form, when the name it was given
    # is one Artificial Analysis offered). Anything left out add.py fills in
    # from AA, which is the whole point of a model-add.
    return Answer(
        index=index, kind=MODEL_ADD, subject=subject, fields=_metadata_fields(record),
        value=_openness.UPCOMING if override is True else None,
    )


def _metadata_fields(record: dict[str, Any]) -> dict[str, Any]:
    """The metadata a record sets, checked field by field.

    The whitelist is edit.py's own METADATA_FIELDS, and each value goes through
    that script's parser for its field, so a URL that is not one and a date that
    is not one are refused here rather than reaching llm.json. A null clears the
    field, which is the same thing `--flag=null` means on the command line.
    """
    fields = record.get("fields") or {}
    if not isinstance(fields, dict):
        raise AnswerError("'fields' must be an object")

    checked: dict[str, Any] = {}
    for key, value in fields.items():
        if key not in METADATA_FIELDS:
            raise AnswerError(
                f"{key!r} is not editable; expected one of: {', '.join(METADATA_FIELDS)}"
            )
        if value is not None and not isinstance(value, str):
            raise AnswerError(f"{key!r} must be a string or null")
        try:
            edit.parse_field_value(key, value)
        except ValueError as exc:
            raise AnswerError(str(exc)) from None
        checked[key] = value
    return checked


def _model_slug(record: dict[str, Any]) -> str:
    """A name that may become an entry in llm.json, checked to be a slug.

    Every name in the file is lowercase words joined by single dots or dashes,
    and the name is the model's identity everywhere -- mapping files, the AA
    lookup, the site's own links -- so a stray capital or space is not a style
    preference to fix later.
    """
    name = _subject_of(record, "name")
    if not _rename.SLUG_RE.fullmatch(name):
        raise AnswerError(
            f"{name!r} is not a model slug: lowercase letters, digits, and single "
            "dots or dashes between them"
        )
    return name


def _score_date(record: dict[str, Any], has_scores: bool) -> str | None:
    """The date the scores in this record were read, or None for today.

    Absent means today, stamped on the runner rather than here, which is what
    edit.py has always done. A date that is present is checked hard: it lands in
    scores_updated, which is what the site prints as a score's age and what
    sync_score_dates.py reconciles, so a malformed or invented one is a lie the
    file then carries.
    """
    raw = record.get("score_date")
    if raw is None:
        return None
    if not has_scores:
        raise AnswerError("'score_date' stamps a score, so send at least one score with it")
    if not isinstance(raw, str):
        raise AnswerError("'score_date' must be a date like 2026-08-06, or null for today")
    try:
        parsed = date.fromisoformat(raw.strip())
    except ValueError:
        raise AnswerError(f"{raw!r} is not a date like 2026-08-06") from None
    if parsed > date.today():
        # A score cannot have been read from a page that has not happened yet,
        # and a stray year would sit at the top of every "recently updated"
        # view until somebody noticed.
        raise AnswerError(f"{parsed.isoformat()} is in the future; a score cannot be read yet")
    return parsed.isoformat()


def _score_url(record: dict[str, Any], has_scores: bool, writes_score: bool) -> str | None:
    """The page the scores in this record were read from, or None.

    Required whenever the record writes a number (edit.py refuses the run
    otherwise, which would take the rest of the batch down after it): the page
    moves the value onto that page's rung of _precedence.source_rank(), and it
    is the only thing a reader can check the number against. A record that only
    clears scores has nothing to credit.
    """
    raw = record.get("score_url")
    if raw is not None and not has_scores:
        raise AnswerError("'score_url' credits a score, so send at least one score with it")
    if raw is not None and not isinstance(raw, str):
        raise AnswerError("'score_url' must be a URL string")
    url = (raw or "").strip()
    if not url:
        if writes_score:
            raise AnswerError(
                "'score_url' is required with a score: name the page it was read from"
            )
        return None
    if not url.startswith(("http://", "https://")):
        raise AnswerError(f"{raw!r} is not a URL starting with http:// or https://")
    return url


def _validate_model_create(
    index: int,
    record: dict[str, Any],
    model_names: set[str],
) -> Answer:
    """A model somebody adds deliberately, rather than one the queue offered.

    model-add is the queue's answer and stays gated on the question: check_new
    found the slug on Artificial Analysis, and add.py fills the entry in from
    what AA knows. This is the other direction -- a model no source has offered,
    typed in by hand -- so there is no question to check it against, and the
    guard is the name having to be a slug, the entry having to be new, and every
    metadata value being one its field accepts.
    """
    name = _model_slug(record)
    if name in model_names:
        raise AnswerError(f"{name!r} is already a model in llm.json; edit it instead")
    return Answer(
        index=index,
        kind=MODEL_CREATE,
        subject=name,
        fields=_metadata_fields(record),
    )


def _validate_model_rename(
    index: int,
    record: dict[str, Any],
    model_names: set[str],
) -> Answer:
    """Give an entry a different slug -- usually the one AA ended up using.

    update.py reads Artificial Analysis directly for a model whose name is an AA
    slug, so this is how a hand-added entry starts collecting AA scores without
    a mapping to maintain. _rename.py is what makes it safe: the name is written
    down in every source's mapping file too, and one left behind does not fail,
    it silently stops matching.
    """
    old = _subject_of(record, "name")
    if old not in model_names:
        raise AnswerError(f"{old!r} is not a model in llm.json")
    new = _model_slug({"name": record.get("new_name")})
    if new == old:
        raise AnswerError(f"{old!r} is already its name")
    if new in model_names:
        raise AnswerError(f"{new!r} is already a model in llm.json; merge them by hand")
    return Answer(index=index, kind=MODEL_RENAME, subject=old, value=new)


def _validate_model_delete(
    index: int,
    record: dict[str, Any],
    model_names: set[str],
) -> Answer:
    """Drop an entry for good -- one that should never have been tracked.

    Only an existing entry, and never a reference model: that one is on
    reference-models.json too, and taking it out of llm.json alone would leave
    a slug on the list that update.py re-adds on the next refresh.
    """
    name = _subject_of(record, "name")
    if name not in model_names:
        raise AnswerError(f"{name!r} is not a model in llm.json")
    if name in _reference.load_reference_slugs():
        raise AnswerError(
            f"{name!r} is a reference model; stop carrying it from the Reference "
            f"tab (a {REFERENCE_REMOVE!r} record) instead"
        )
    return Answer(index=index, kind=MODEL_DELETE, subject=name)


def _validate_reference(
    index: int,
    record: dict[str, Any],
    kind: str,
    universes: dict[str, list[str]],
) -> Answer:
    """Put an Artificial Analysis slug on the reference list, or take it off.

    The list is AA slugs by definition (that is what makes a reference model
    resolvable without a mapping), so an add is checked against AA's own list
    -- softly, because build_universes leaves it empty when AA cannot be
    reached and a dead source must not refuse a batch it has no opinion about.

    Nothing is checked against the queue: nobody queues these. The guards are
    the slug shape, AA knowing the name, and the list's own before-and-after
    state -- including the floor, which validate() applies to the batch as a
    whole because two removes are only too many together.
    """
    slug = _model_slug(record)
    on_list = _reference.load_reference_slugs()

    if kind == REFERENCE_REMOVE:
        if slug not in on_list:
            raise AnswerError(f"{slug!r} is not a reference model")
        return Answer(index=index, kind=REFERENCE_REMOVE, subject=slug)

    if slug in on_list:
        raise AnswerError(f"{slug!r} is already a reference model")
    aa_slugs = universes.get(propose.AA_SLUGS) or []
    if aa_slugs and slug not in aa_slugs:
        raise AnswerError(
            f"{slug!r} is not an Artificial Analysis slug; a reference model is "
            "named after one so every source's mapping resolves onto it"
        )
    return Answer(index=index, kind=REFERENCE_ADD, subject=slug)


def _benchmark_key(record: dict[str, Any]) -> str:
    key = record.get("key")
    if not isinstance(key, str) or not key:
        raise AnswerError("'key' must be a non-empty string naming the benchmark column")
    if len(key) > MAX_BENCHMARK_KEY or not BENCHMARK_KEY_RE.fullmatch(key):
        raise AnswerError(
            f"{key!r} is not a benchmark key: lowercase letters and digits, words "
            f"joined by single underscores, at most {MAX_BENCHMARK_KEY} characters"
        )
    return key


def _clean_text(name: str, value: Any, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AnswerError(f"{name!r} must be a non-empty string")
    text = value.strip()
    if len(text) > limit:
        raise AnswerError(f"{name!r} is {len(text)} characters; at most {limit}")
    if any(ch in text for ch in "\r\n\t") and name != "description":
        raise AnswerError(f"{name!r} must be one line")
    return text


def _clean_list(name: str, value: Any) -> list[str]:
    """One of a benchmark's three lists, held to test_benchmark_settings.py.

    Settings are drawn as chips and excludes are joined by a separator, so each
    item has to stand on its own: one line, no trailing full stop, no repeats.
    """
    if not isinstance(value, list):
        raise AnswerError(f"{name!r} must be a list of strings")
    if len(value) > MAX_LIST_ITEMS:
        raise AnswerError(f"{name!r} has {len(value)} items; at most {MAX_LIST_ITEMS}")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise AnswerError(f"every item of {name!r} must be a non-empty string")
        text = " ".join(item.split())
        if name == "urls":
            if not text.startswith(("http://", "https://")) or " " in text:
                raise AnswerError(f"{item!r} is not a URL starting with http:// or https://")
        else:
            if text.endswith("."):
                raise AnswerError(f"{text!r} in {name!r} is a phrase, not a sentence: drop the full stop")
            if name == "settings" and len(text) > MAX_SETTING_TAG:
                raise AnswerError(
                    f"{text!r} is not a tag: at most {MAX_SETTING_TAG} characters per setting"
                )
            if len(text) > 200:
                raise AnswerError(f"{text!r} in {name!r} is too long for one phrase")
        if text in items:
            raise AnswerError(f"{text!r} is listed twice in {name!r}")
        items.append(text)
    return items


def _benchmark_fields(
    record: dict[str, Any], *, derived: bool, scores: Sequence[float] = ()
) -> dict[str, Any]:
    """The benchmark fields a record sets, each checked and normalised.

    A null clears a field that may be absent -- excludes, and the four numeric
    ones, whose absence is _scores.py's default -- and is refused for the ones
    every column must carry. `scores` are the values already stored in this
    column: a range they fall outside of would make every later write of the
    same number fail check_score_range, so it is refused here instead.
    """
    fields = record.get("fields")
    if not isinstance(fields, dict):
        raise AnswerError("'fields' must be an object")
    checked: dict[str, Any] = {}
    for key, value in fields.items():
        if key not in BENCHMARK_FIELDS:
            raise AnswerError(
                f"{key!r} is not a benchmark field a record may set; expected one of: "
                f"{', '.join(BENCHMARK_FIELDS)}"
            )
        if derived and key in BENCHMARK_NUMBER_FIELDS:
            raise AnswerError(
                f"{key!r} is fixed for a derived index: derive_indexes.py computes "
                "it on its own scale"
            )
        if value is None:
            if key in BENCHMARK_REQUIRED:
                raise AnswerError(f"{key!r} cannot be cleared: every benchmark carries one")
            checked[key] = None
            continue
        if key in BENCHMARK_TEXT_FIELDS:
            checked[key] = _clean_text(key, value, BENCHMARK_TEXT_FIELDS[key])
        elif key in BENCHMARK_LIST_FIELDS:
            items = _clean_list(key, value)
            if not items and key in BENCHMARK_REQUIRED:
                raise AnswerError(f"{key!r} needs at least one item")
            # An empty excludes is not a statement; the key is left out instead.
            checked[key] = items or None
        elif key == "decimals":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_DECIMALS:
                raise AnswerError(f"'decimals' must be a whole number from 0 to {MAX_DECIMALS}")
            checked[key] = value
        elif key == "round_to":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise AnswerError("'round_to' must be a positive number")
            checked[key] = value
        elif key == "range":
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(
                    isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b)
                    for b in value
                )
                or not value[0] < value[1]
            ):
                raise AnswerError("'range' must be [low, high] with low below high")
            outside = [v for v in scores if not value[0] <= v <= value[1]]
            if outside:
                raise AnswerError(
                    f"{len(outside)} stored score(s) fall outside {value}, e.g. "
                    f"{outside[0]}; correct those first"
                )
            checked[key] = list(value)
        else:  # lower_is_better
            if not isinstance(value, bool):
                raise AnswerError("'lower_is_better' must be true or false")
            # False is the default; stored as its absence, like every column
            # that never declared it.
            checked[key] = True if value else None
    return checked


def _check_flag_free(key: str) -> None:
    """Refuse a key edit.py could not take as a --flag of its own.

    edit.py adds one option per benchmark, so a key that spells one of its own
    options -- --model, --after, --score-url -- would break every model edit,
    the admin page's included, until somebody renamed the column by hand.
    """
    reserved = {
        "json_file", "model", "missing", "benchmark", "field", "after", "help",
        "score_date", "score_url", *METADATA_FIELDS,
    }
    if key in reserved:
        raise AnswerError(f"{key!r} is one of edit.py's own options; pick another key")


def _validate_benchmark_create(index: int, record: dict[str, Any], doc: dict[str, Any]) -> Answer:
    """A new column: its key, everything a reader is shown about it, and where.

    Every required field has to be sent -- test_benchmark_settings.py holds the
    file to them, and a column without its settings is mapped from its key
    alone. `after` places it: the column it follows, by default the last one
    of its own category, so the table's groups stay together.
    """
    key = _benchmark_key(record)
    existing = doc.get("benchmarks") or {}
    if key in existing:
        raise AnswerError(f"benchmark {key!r} already exists; edit it instead")
    _check_flag_free(key)
    fields = _benchmark_fields(record, derived=False)
    missing = [f for f in BENCHMARK_REQUIRED if fields.get(f) is None]
    if missing:
        raise AnswerError(f"a new benchmark needs {', '.join(missing)}")
    after = record.get("after")
    if after is not None:
        if not isinstance(after, str) or after not in existing:
            raise AnswerError(f"'after' must name an existing benchmark, not {after!r}")
    return Answer(
        index=index,
        kind=BENCHMARK_CREATE,
        subject=key,
        value=after,
        fields={k: v for k, v in fields.items() if v is not None},
    )


def _validate_benchmark_edit(index: int, record: dict[str, Any], doc: dict[str, Any]) -> Answer:
    key = _benchmark_key(record)
    bench = (doc.get("benchmarks") or {}).get(key)
    if not isinstance(bench, dict):
        raise AnswerError(f"{key!r} is not a benchmark in llm.json")
    stored = [
        value
        for model in doc.get("models") or []
        if isinstance(model, dict)
        for value in [(model.get("scores") or {}).get(key)]
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    fields = _benchmark_fields(record, derived=bench.get("derived") is True, scores=stored)
    # Only what differs: an unchanged field is no edit, and leaving it out keeps
    # the description of the change honest.
    changed = {k: v for k, v in fields.items() if bench.get(k) != v}
    if not changed:
        raise AnswerError(f"nothing to change: send at least one field of {key!r} that differs")
    return Answer(index=index, kind=BENCHMARK_EDIT, subject=key, fields=changed)


# The subject of a benchmark-order record: not a column key (a key is an
# identifier, this is not one), so the one-column-one-record check below keeps
# it apart from the creates and edits, and two order records collide.
BENCHMARK_ORDER_SUBJECT = "<column order>"


def _validate_benchmark_order(index: int, record: dict[str, Any], doc: dict[str, Any]) -> Answer:
    """A new order for every existing column: a permutation, nothing added.

    `if_previous` is the order the sender was looking at. A refresh that added a
    column, or another reorder, makes it stale -- the record is refused rather
    than putting columns where nobody put them.
    """
    current = list(doc.get("benchmarks") or {})
    order = record.get("order")
    if not isinstance(order, list) or not all(isinstance(k, str) for k in order):
        raise AnswerError("'order' must be a list of benchmark keys")
    if "if_previous" not in record:
        raise AnswerError("'if_previous' is required: send the order the page was showing")
    if record["if_previous"] != current:
        raise AnswerError("stale: the columns of llm.json changed since; re-read and reorder again")
    if len(set(order)) != len(order):
        raise AnswerError("'order' names a benchmark twice")
    missing = [k for k in current if k not in order]
    unknown = [k for k in order if k not in current]
    if missing or unknown:
        raise AnswerError(
            "'order' must name every benchmark exactly once"
            + (f"; missing {missing[:3]!r}" if missing else "")
            + (f"; unknown {unknown[:3]!r}" if unknown else "")
        )
    if order == current:
        raise AnswerError("nothing to change: the order is the one llm.json already has")
    return Answer(index=index, kind=BENCHMARK_ORDER, subject=BENCHMARK_ORDER_SUBJECT, value=list(order))


def _validate_preview_cleanup(
    index: int,
    record: dict[str, Any],
    model_names: set[str],
    benchmarks: dict[str, Any],
    doc: dict[str, Any],
) -> Answer:
    """One preview entry's cleanup, every part checked against the files now.

    The page builds this from _pending/previews.json, which a run published
    earlier; the files may have moved since. So every decision carries what it
    expects to find -- the score's value (`was`), the mapping pointing at the
    model -- and is refused as stale rather than applied to something else.
    """
    name = _subject_of(record, "name")
    action = record.get("action", "apply")
    if action not in PREVIEW_ACTIONS:
        raise AnswerError(f"'action' must be one of: {', '.join(PREVIEW_ACTIONS)}")
    done = _preview_cleanup.load_done()

    def answer(plan: _preview_cleanup.Plan) -> Answer:
        return Answer(index=index, kind=PREVIEW_CLEANUP, subject=name, value=plan)

    extra = sorted(k for k in ("rename", "fields", "scores", "park") if record.get(k))
    if action == "restore":
        if extra:
            raise AnswerError(f"a restore carries nothing else (got {', '.join(extra)})")
        if name not in done:
            raise AnswerError(f"{name!r} was never checked off")
        return answer(_preview_cleanup.Plan(name=name, action=action))
    if name not in model_names:
        raise AnswerError(f"{name!r} is not a model in llm.json")
    if action == "dismiss":
        if extra:
            raise AnswerError(
                f"checking a case off changes nothing else (got {', '.join(extra)}); "
                "send the decisions with action 'apply'"
            )
        if name in done:
            raise AnswerError(f"{name!r} is already checked off")
        return answer(_preview_cleanup.Plan(name=name, action=action))

    model = next(m for m in doc.get("models", []) if isinstance(m, dict) and m.get("name") == name)

    rename = record.get("rename")
    if rename is not None:
        rename = _model_slug({"name": rename})
        if rename == name:
            raise AnswerError(f"{name!r} is already its name")
        if rename in model_names:
            raise AnswerError(f"{rename!r} is already a model in llm.json; merge them by hand")

    fields = _metadata_fields(record)

    raw_scores = record.get("scores") or {}
    if not isinstance(raw_scores, dict):
        raise AnswerError("'scores' must be an object of benchmark -> decision")
    stored = model.get("scores") or {}
    sources = model.get("scores_source") or {}
    scores: dict[str, dict[str, Any]] = {}
    for key, decision in raw_scores.items():
        if key not in benchmarks:
            raise AnswerError(f"{key!r} is not a benchmark a score can be written to")
        if not isinstance(decision, dict) or decision.get("do") not in _preview_cleanup.SCORE_ACTIONS:
            raise AnswerError(
                f"the decision for {key!r} must be {{\"do\": \"clear\"}} or "
                f"{{\"do\": \"recredit\", \"url\": ...}}"
            )
        current = stored.get(key)
        if current is None:
            raise AnswerError(f"{name!r} has no {key!r} score to clean up")
        if "was" in decision and decision["was"] != current:
            raise AnswerError(
                f"{key!r} is {current} now, not {decision['was']}: the page read an "
                "older llm.json. Reload and decide again"
            )
        if decision["do"] == _preview_cleanup.RECREDIT:
            url = decision.get("url")
            if not isinstance(url, str) or not re.match(r"https?://\S+$", url.strip()):
                raise AnswerError(f"re-crediting {key!r} needs the release's page as an http(s) URL")
            if sources.get(key) and canonical(url.strip()) == canonical(sources[key]):
                raise AnswerError(f"{key!r} is already credited to {url}")
            scores[key] = {"do": decision["do"], "url": url.strip()}
        else:
            scores[key] = {"do": decision["do"]}

    raw_parks = record.get("park") or []
    if not isinstance(raw_parks, list):
        raise AnswerError("'park' must be a list of {route, route_kind, subject}")
    if len(raw_parks) > MAX_PARKS:
        raise AnswerError(f"at most {MAX_PARKS} mappings may be parked in one record")
    parks: list[tuple[str, str, str]] = []
    for entry in raw_parks:
        if not isinstance(entry, dict):
            raise AnswerError("each 'park' entry must be an object")
        route_name = entry.get("route")
        kind = entry.get("route_kind") or "*"
        route = resolve_route(route_name, kind)
        if route.universe != propose.MODELS:
            raise AnswerError(f"{route_name} maps benchmark labels, not models")
        subject = _subject_of(entry)
        if current_value(route, subject) != [name]:
            raise AnswerError(
                f"{route_name}: {subject!r} no longer points at {name!r}; reload and decide again"
            )
        parks.append((route_name, kind, subject))
    if len(set(parks)) != len(parks):
        raise AnswerError("a mapping is parked twice")

    if not (rename or fields or scores or parks):
        raise AnswerError(
            "nothing to clean up: send a rename, a field, a score or a mapping -- or "
            "check the case off with action 'dismiss'"
        )
    return answer(_preview_cleanup.Plan(
        name=name, action=action, rename=rename, fields=dict(fields),
        scores=scores, parks=tuple(parks),
    ))


def _validate_preview_watch(index: int, record: dict[str, Any], model_names: set[str]) -> Answer:
    """A preview entry's release rule, or null for the default."""
    name = _subject_of(record, "name")
    if name not in model_names:
        raise AnswerError(f"{name!r} is not a model in llm.json")
    extra = sorted(set(record) - {"kind", "name", "watch"})
    if extra:
        raise AnswerError(f"a release rule carries only 'watch' (got {', '.join(extra)})")
    if "watch" not in record:
        raise AnswerError("'watch' is required: a rule, or null for the default")
    raw = record["watch"]
    if raw is None:
        if name not in _preview_cleanup.load_rules():
            raise AnswerError(f"{name!r} already uses the default release signal")
        return Answer(index=index, kind=PREVIEW_WATCH, subject=name, value=None)
    try:
        rule = _preview_cleanup.normalize_rule(raw)
    except _preview_cleanup.CleanupError as exc:
        raise AnswerError(str(exc)) from None
    current = _preview_cleanup.load_rules().get(name)
    if current and {k: current[k] for k in ("all", "owner") if k in current} == rule:
        raise AnswerError(f"{name!r} already waits for exactly that")
    return Answer(index=index, kind=PREVIEW_WATCH, subject=name, value=rule)


def _validate_model_edit(
    index: int,
    record: dict[str, Any],
    model_names: set[str],
    benchmarks: dict[str, Any],
) -> Answer:
    subject = _subject_of(record, "name")
    if subject not in model_names:
        raise AnswerError(f"{subject!r} is not a model in llm.json")

    fields = _metadata_fields(record)
    scores = record.get("scores") or {}
    if not isinstance(scores, dict):
        raise AnswerError("'scores' must be an object")
    if not fields and not scores:
        raise AnswerError("nothing to change: send at least one field or score")

    for key, value in scores.items():
        if key not in benchmarks:
            # editable_benchmarks drops the derived index columns: a score
            # written to one is recomputed away by derive_indexes.py on the next
            # run, so it would be a silent no-op that reads like an answer.
            raise AnswerError(f"{key!r} is not a benchmark a score can be written to")
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AnswerError(f"the score for {key!r} must be a number or null")
        if not math.isfinite(value):
            # JSON has no inf, but 1e400 parses to one, and it would reach
            # edit.py as the text "inf" and be rejected there instead -- after
            # earlier records in the batch had already been written.
            raise AnswerError(f"the score for {key!r} must be a finite number")

    return Answer(
        index=index,
        kind=MODEL_EDIT,
        subject=subject,
        fields=dict(fields),
        scores=dict(scores),
        score_date=_score_date(record, bool(scores)),
        score_url=_score_url(
            record, bool(scores), any(value is not None for value in scores.values())
        ),
    )


# --------------------------------------------------------------------------
# applying
# --------------------------------------------------------------------------


def touchable_paths(answers: Iterable[Answer], llm_path: Path) -> list[Path]:
    """Every file a batch could write, for the rollback snapshot."""
    paths = {
        llm_path,
        _new_models.DECISIONS_FILE,
        _new_models.DISMISSED_FILE,
        _reference.REFERENCE_MODELS,
        _openness.OVERRIDES_FILE,
        # A mapping answer takes the name off the hidden list (see _apply_one).
        _hidden.HIDDEN,
    }
    aa_module = importlib.import_module(AA_MODULE)
    for answer in answers:
        if answer.kind in (MAPPING, MAPPING_EDIT):
            paths.add(mapping_path(resolve_route(answer.route, answer.route_kind)))
        elif answer.kind == REJECTION_EDIT:
            paths.add(_rejections.path_for(answer.route))
        elif answer.kind == AA_IGNORE:
            paths.add(aa_module.AA_MODEL_IGNORES)
        elif answer.kind == CANDIDATES_SKIP:
            paths.add(_rejections.path_for(answer.route))
        elif answer.kind == QUESTION_HIDE:
            paths.add(_hidden.HIDDEN)
        elif answer.kind == MODEL_RENAME:
            # A rename walks every mapping file, so the snapshot has to as well:
            # a failure part way through is precisely the half-renamed model
            # nothing else in the repository can detect.
            paths.update(_rename.touched_paths(llm_path))
        elif answer.kind == PREVIEW_WATCH:
            paths.add(_preview_cleanup.RULES_FILE)
        elif answer.kind == PREVIEW_CLEANUP:
            paths.update(_preview_cleanup.touched_paths(answer.value))
            if answer.value.rename:
                paths.update(_rename.touched_paths(llm_path))
    return sorted(paths)


def _snapshot(paths: Iterable[Path]) -> dict[Path, bytes | None]:
    return {p: (p.read_bytes() if p.exists() else None) for p in paths}


def _restore(snapshot: dict[Path, bytes | None]) -> None:
    for path, data in snapshot.items():
        if data is None:
            if path.exists():
                path.unlink()
        elif path.read_bytes() != data:
            path.write_bytes(data)


def apply(answers: Sequence[Answer], *, llm_path: Path = DEFAULT_LLM_JSON) -> list[str]:
    """Write every answer, or none of them. Returns one log line each.

    An answer the file already holds (`unchanged`) is skipped and logs nothing.

    Refuses under collect mode: every mapping writer is a no-op while
    _prompts.freeze_decisions() is true (that is what keeps CI from answering
    its own questions), so applying there would report success and write
    nothing.
    """
    if _prompts.collecting():
        raise AnswerError(
            f"{_prompts.ENV_VAR} is set, which freezes every mapping writer; "
            "unset it before applying answers"
        )

    snapshot = _snapshot(touchable_paths(answers, llm_path))
    log: list[str] = []
    # Models first, so a mapping onto a model the same batch creates finds it
    # there (see batch_created_models). Stable, so everything else keeps the
    # order it was sent in.
    # Columns before that, so a score or a mapping onto a column the batch adds
    # finds it too, and a range the batch widens covers the scores it writes.
    ordered = sorted(
        answers,
        key=lambda answer: (
            answer.kind not in BENCHMARK_KINDS,
            # The reorder first of all: it is a permutation of the columns the
            # file holds, so it has to run before a create adds one.
            answer.kind != BENCHMARK_ORDER,
            answer.kind not in ADDING_KINDS,
            # A cleanup last: a mapping onto the preview entry sent in the same
            # batch names the old slug, and has to be in its file before the
            # rename carries every mapping over to the new one.
            answer.kind == PREVIEW_CLEANUP,
        ),
    )
    try:
        for answer in ordered:
            if not answer.unchanged:
                log.extend(_apply_one(answer, llm_path))
    except Exception:
        _restore(snapshot)
        raise
    return log


def _apply_one(answer: Answer, llm_path: Path) -> list[str]:
    if answer.kind == MAPPING:
        route = resolve_route(answer.route, answer.route_kind)
        writer_for(route)(answer.subject, answer.value)
        log = [f"{mapping_path(route).name}: {answer.subject!r} -> {answer.value}"]
        # Answered: a hide filed for it earlier has nothing left to hold back.
        if _hidden.unhide(answer.route, answer.subject):
            log.append(f"{_hidden.HIDDEN.name}: {answer.subject!r} no longer hidden (answered)")
        return log

    if answer.kind == MAPPING_EDIT:
        route = resolve_route(answer.route, answer.route_kind)
        path = mapping_path(route)
        if answer.value is None:
            _remove_line(path, answer.subject)
            return [f"{path.name}: removed {answer.subject!r}; the queue asks about it again"]
        writer_for(route)(answer.subject, answer.value)
        return [f"{path.name}: {answer.subject!r} -> {answer.value} (edited)"]

    if answer.kind == MODEL_HINTS:
        return _set_model_hints(answer, llm_path)

    if answer.kind == WEIGHTS_OVERRIDE:
        _openness.set_override(answer.subject, answer.value)
        return [f"{_openness.OVERRIDES_FILE.name}: {answer.describe()}"]

    if answer.kind == REJECTION_EDIT:
        written = _rejections.edit(
            answer.route, answer.subject,
            add=answer.value["add"], remove=answer.value["remove"],
        )
        return [f"{written.name}: {answer.describe().split(': ', 1)[1]}"]

    if answer.kind == CANDIDATES_SKIP:
        written = _rejections.add(answer.route, answer.subject, list(answer.value))
        return [f"{written.name}: {answer.subject!r} is none of {_listed(answer.value)}"]

    if answer.kind == QUESTION_HIDE:
        written, seen = _hidden.hide(answer.route, answer.subject)
        others = sorted({name for _route, name in seen})
        already = f"; already reported as {_listed(others)}" if others else ""
        return [f"{written.name}: {answer.subject!r} hidden until another source reports it{already}"]

    if answer.kind == AA_IGNORE:
        module = importlib.import_module(AA_MODULE)
        module.add_ignored_aa_suggestions(answer.subject, list(answer.value))
        return [f"{module.AA_MODEL_IGNORES.name}: {answer.subject!r} rejects {', '.join(answer.value)}"]

    if answer.kind == NEW_MODEL:
        decisions = _new_models.load_decisions()
        decisions[answer.subject] = answer.value
        _new_models.write_decisions(decisions)
        return [f"{_new_models.DECISIONS_FILE.name}: {answer.subject!r} -> {answer.value}"]

    if answer.kind == MODEL_ADD:
        _add_model(answer.subject, answer.fields, llm_path)
        # The half that stops check_new.py offering the slug again: without it
        # the model is in llm.json but nothing says the question was answered.
        _new_models.record_proposed(answer.subject)
        log = [f"{llm_path.name}: added {answer.subject!r} (scores land on the next refresh)"]
        # Added as open over a closed verdict: the person said its weights are
        # coming. Kept as an override, so no board's "closed" buries the
        # model's other names before they are -- one a person already set wins.
        if answer.value and _openness.override_for(answer.subject) is None:
            _openness.set_override(answer.subject, answer.value)
            log.append(f"{_openness.OVERRIDES_FILE.name}: {answer.subject!r} -> {answer.value}")
        return log

    if answer.kind == MODEL_CREATE:
        _add_model(answer.subject, answer.fields, llm_path)
        # No record_proposed here, unlike model-add: that line answers a
        # question check_new.py asked about an AA slug, and nobody asked this
        # one. If AA does turn out to publish the same slug, the entry is
        # already in llm.json, which is what check_new.py filters on.
        named = ", ".join(sorted(answer.fields)) or "name only"
        return [f"{llm_path.name}: created {answer.subject!r} ({named})"]

    if answer.kind == MODEL_RENAME:
        return _rename.rename(answer.subject, answer.value, llm_path)

    if answer.kind == MODEL_DELETE:
        return _delete_model(answer, llm_path)

    if answer.kind == REFERENCE_ADD:
        return _add_reference(answer, llm_path)

    if answer.kind == REFERENCE_REMOVE:
        return _remove_reference(answer, llm_path)

    if answer.kind == BENCHMARK_CREATE:
        return _create_benchmark(answer, llm_path)

    if answer.kind == BENCHMARK_EDIT:
        return _edit_benchmark(answer, llm_path)

    if answer.kind == BENCHMARK_ORDER:
        return _order_benchmarks(answer, llm_path)

    if answer.kind == PREVIEW_WATCH:
        try:
            return _preview_cleanup.set_rule(answer.subject, answer.value)
        except _preview_cleanup.CleanupError as exc:
            raise AnswerError(str(exc)) from None

    if answer.kind == PREVIEW_CLEANUP:
        try:
            return _preview_cleanup.carry_out(answer.value, llm_path)
        except _preview_cleanup.CleanupError as exc:
            raise AnswerError(str(exc)) from None

    return _apply_edit(answer, llm_path)


def _remove_line(path: Path, subject: str) -> None:
    """Take one key out of a mapping file, keeping the file's own layout.

    The writers only ever add or overwrite, so removal is done here. Every
    mapping file is a JSON object at indent 2; most are key-sorted, the
    SWE-Rebench one keeps the order it was written in, and whichever it is
    stays that way.
    """
    text = path.read_text(encoding="utf-8")
    raw = json.loads(text)
    if not isinstance(raw, dict) or subject not in raw:
        raise AnswerError(f"{subject!r} is not in {path.name}")
    sort_keys = text == json.dumps(raw, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    del raw[subject]
    path.write_text(
        json.dumps(raw, indent=2, ensure_ascii=False, sort_keys=sort_keys) + "\n",
        encoding="utf-8",
    )


# The order a benchmark's keys are written in, so a column added from the page
# reads like one written by hand.
BENCHMARK_KEY_ORDER = (
    "name", "short_name", "category", "derived", "decimals", "round_to", "range",
    "lower_is_better", "description", "settings", "excludes", "icon_svg", "urls",
)


def _ordered_benchmark(bench: dict[str, Any]) -> dict[str, Any]:
    known = [k for k in BENCHMARK_KEY_ORDER if k in bench]
    return {k: bench[k] for k in known + [k for k in bench if k not in known]}


def _insert_after(mapping: dict[str, Any], anchor: str | None, key: str, value: Any) -> dict[str, Any]:
    """`mapping` with key inserted right after anchor, or at the end."""
    if anchor is None or anchor not in mapping:
        return {**{k: v for k, v in mapping.items() if k != key}, key: value}
    out: dict[str, Any] = {}
    for k, v in mapping.items():
        if k == key:
            continue
        out[k] = v
        if k == anchor:
            out[key] = value
    return out


def _write_llm(doc: dict[str, Any], llm_path: Path) -> None:
    llm_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _create_benchmark(answer: Answer, llm_path: Path) -> list[str]:
    """Add the column, and a null score for it on every model.

    The null is the file's own convention for "no score yet" (add.py writes one
    per column for a new model), and it lands next to the column's neighbours
    so a model's scores keep the order the benchmarks are declared in.
    """
    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    benchmarks = doc.get("benchmarks")
    if not isinstance(benchmarks, dict):
        raise AnswerError("llm.json has no benchmarks object")
    if answer.subject in benchmarks:
        raise AnswerError(f"benchmark {answer.subject!r} already exists")
    anchor = answer.value
    if anchor is None:
        same = [k for k, b in benchmarks.items() if isinstance(b, dict)
                and b.get("category") == answer.fields.get("category")]
        anchor = same[-1] if same else None
    doc["benchmarks"] = _insert_after(
        benchmarks, anchor, answer.subject, _ordered_benchmark(dict(answer.fields))
    )
    keys = list(doc["benchmarks"])
    earlier = keys[: keys.index(answer.subject)]
    previous = earlier[-1] if earlier else None
    for model in doc.get("models") or []:
        scores = model.get("scores") if isinstance(model, dict) else None
        if not isinstance(scores, dict) or answer.subject in scores:
            continue
        # After the nearest earlier column this model has a score entry for:
        # not every model carries every column (one added since it was), and
        # appending would put the new one out of order for exactly those.
        anchor = next((k for k in reversed(earlier) if k in scores), None)
        if anchor is None:
            model["scores"] = {answer.subject: None, **scores}
        else:
            model["scores"] = _insert_after(scores, anchor, answer.subject, None)
    _write_llm(doc, llm_path)
    placed = f"after {previous!r}" if previous else "first"
    return [f"{llm_path.name}: created benchmark {answer.subject!r} ({placed})"]


def _order_benchmarks(answer: Answer, llm_path: Path) -> list[str]:
    """Rewrite the benchmarks object in the new order, nothing else.

    Applied before any create in the same batch (see apply), so the permutation
    still covers every key, and a column created alongside lands after the
    anchor it names in the new order.
    """
    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    benchmarks = doc.get("benchmarks")
    if not isinstance(benchmarks, dict) or sorted(benchmarks) != sorted(answer.value):
        raise AnswerError("the columns of llm.json changed; re-read and reorder again")
    moved = sum(1 for a, b in zip(benchmarks, answer.value) if a != b)
    doc["benchmarks"] = {key: benchmarks[key] for key in answer.value}
    _write_llm(doc, llm_path)
    return [f"{llm_path.name}: reordered the benchmarks ({moved} position(s) changed)"]


def _edit_benchmark(answer: Answer, llm_path: Path) -> list[str]:
    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    bench = (doc.get("benchmarks") or {}).get(answer.subject)
    if not isinstance(bench, dict):
        raise AnswerError(f"{answer.subject!r} is not a benchmark in llm.json")
    for key, value in answer.fields.items():
        if value is None:
            bench.pop(key, None)
        elif key in bench:
            bench[key] = value
        else:
            # A field the column never had goes where a hand would put it,
            # without reordering the ones already there: the diff stays the
            # change and nothing else.
            rank = BENCHMARK_KEY_ORDER.index(key)
            before = [k for k in bench if k in BENCHMARK_KEY_ORDER[:rank]]
            bench = _insert_after(bench, before[-1] if before else None, key, value)
            if not before:
                bench = {key: value, **{k: v for k, v in bench.items() if k != key}}
    doc["benchmarks"][answer.subject] = bench
    _write_llm(doc, llm_path)
    return [f"{llm_path.name}: edited benchmark {answer.subject!r} ({', '.join(sorted(answer.fields))})"]


def _set_model_hints(answer: Answer, llm_path: Path) -> list[str]:
    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    model = next((m for m in doc.get("models") or []
                  if isinstance(m, dict) and m.get("name") == answer.subject), None)
    if model is None:
        raise AnswerError(f"{answer.subject!r} is not a model in llm.json")
    # Checked here rather than in validation, against the file as the batch
    # has left it so far: the page's view may be a run old.
    current = [h for h in model.get("excludes") or [] if isinstance(h, str)]
    if current != answer.fields["if_previous"]:
        raise AnswerError(
            f"stale: {answer.subject!r}'s hints are now {current!r}, not "
            f"{answer.fields['if_previous']!r}; re-read the page"
        )
    if answer.value:
        model["excludes"] = list(answer.value)
    else:
        model.pop("excludes", None)
    _write_llm(doc, llm_path)
    return [f"{llm_path.name}: {answer.describe()}"]


def _add_reference(answer: Answer, llm_path: Path) -> list[str]:
    """Carry one more closed model: the list, then the entry behind it.

    add.py fills the entry from Artificial Analysis, which for these models is
    the source that has the numbers -- the creator and the context window come
    back, the parameter count usually does not, because few labs publish one
    for a closed model (when one does, it is optional and entered by hand). The URL
    is passed rather than left to AA: a closed model has no weights repository,
    so the model page its scores are read off is what the row is checked
    against.
    """
    _reference.add_reference_slug(answer.subject)
    log = [f"{_reference.REFERENCE_MODELS.name}: carrying {answer.subject!r}"]

    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    if answer.subject not in {m.get("name") for m in doc.get("models", [])}:
        _add_model(
            answer.subject, {"url": _reference.aa_model_page(answer.subject)}, llm_path
        )
        log.append(f"{llm_path.name}: added {answer.subject!r} (scores land on the next refresh)")
    return log + _sync_reference_flags(llm_path)


def _remove_reference(answer: Answer, llm_path: Path) -> list[str]:
    """Stop carrying one: the slug, and the entry with it.

    The entry goes too, on purpose. llm.json holds open-weight models plus
    exactly this list; an entry left behind would be a closed model with its
    flag cleared -- shown in the table as an open-weight one, exported as one,
    and offered as one to a reader filtering for what they can host. Its scores
    are scraped and its mapping entries left alone, as in _delete_model, so a
    row added back later fills in again on the next refresh.
    """
    _reference.remove_reference_slug(answer.subject)
    log = [f"{_reference.REFERENCE_MODELS.name}: no longer carrying {answer.subject!r}"]

    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    models = doc.get("models") or []
    kept = [m for m in models if not (isinstance(m, dict) and m.get("name") == answer.subject)]
    if len(kept) != len(models):
        doc["models"] = kept
        llm_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log.append(f"{llm_path.name}: dropped {answer.subject!r}")
    return log + _sync_reference_flags(llm_path)


def _delete_model(answer: Answer, llm_path: Path) -> list[str]:
    """Drop the entry, and make sure nothing brings it back by itself.

    The scores and their history live inside the entry, so they go with it.
    What would re-add it is check_new.py, which offers every open-weights model
    AA publishes that llm.json lacks: the slug is dismissed, exactly as an
    "ignore it" answer to that question would, and a pending decision about
    it is cleared. Mapping files are left alone -- a source name mapped onto
    the slug simply matches nothing, and picks up again if the model is ever
    added back under the same name.
    """
    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    scored = _new_models._score_count(doc, answer.subject)
    if not _new_models.remove_model(doc, answer.subject):
        raise AnswerError(f"{answer.subject!r} is not a model in {llm_path.name}")
    # An index ranks every model against the rest, so one leaving re-ranks the
    # survivors; same as prune.py.
    derive_indexes.refresh_and_report(doc)
    llm_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log = [f"{llm_path.name}: deleted {answer.subject!r} ({scored} score(s) dropped)"]

    if _new_models.dismiss(answer.subject):
        log.append(f"{_new_models.DISMISSED_FILE.name}: {answer.subject!r} is not offered again")
    decisions = _new_models.load_decisions()
    if decisions.pop(answer.subject, None) is not None:
        _new_models.write_decisions(decisions)
        log.append(f"{_new_models.DECISIONS_FILE.name}: cleared the pending decision on {answer.subject!r}")
    return log


def _sync_reference_flags(llm_path: Path) -> list[str]:
    """Bring llm.json's `reference` flags and derived indexes back in step.

    update.py and derive_indexes.py both do this on a refresh, but a record-only
    run never reaches either -- so without this an added model would sit in the
    table as an open-weight row, and a removed one would leave the indexes
    ranked against a field that no longer exists, for as long as the next
    scheduled refresh takes.
    """
    doc = json.loads(llm_path.read_text(encoding="utf-8"))
    changes = _reference.apply_reference_flags(doc)
    derive_indexes.refresh_and_report(doc)
    llm_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return [
        f"{llm_path.name}: {name} is {'now' if marked else 'no longer'} a reference model"
        for name, marked in changes
    ]


def _add_model(name: str, fields: dict[str, Any], llm_path: Path) -> None:
    """Run add.py for one model, with whatever metadata the record carried.

    add.py fills anything left out from Artificial Analysis, and leaves it null
    when AA has never heard of the model -- which is the usual case for one
    added by hand. A null field is therefore left off the command line rather
    than sent as an empty value: an empty one is add.py's way of saying "no,
    really, nothing here", which would suppress that prefill. Same argv rules as
    the edit below: --flag=VALUE, and the path after a bare --.
    """
    argv = [sys.executable, str(ADD_SCRIPT), f"--name={name}"]
    for key, value in sorted(fields.items()):
        if value is None:
            continue
        argv.append(f"--{key.replace('_', '-')}={value}")
    argv += ["--", str(llm_path)]
    _run(argv, f"add.py failed for {name!r}")


def _apply_edit(answer: Answer, llm_path: Path) -> list[str]:
    # Always --flag=VALUE, and the path after a bare --. edit.py hand-parses
    # argv in infer_json_file() before argparse sees it, assuming "--flag value"
    # for every long option; a value that looks like a path would otherwise
    # silently redirect the write.
    argv = [sys.executable, str(EDIT_SCRIPT), f"--model={answer.subject}"]
    for key, value in sorted(answer.fields.items()):
        # creator_url is --creator-url; the record keeps the underscore because
        # that is the key on the model and argparse's own dest.
        argv.append(f"--{key.replace('_', '-')}={'null' if value is None else value}")
    for key, value in sorted(answer.scores.items()):
        flag = key.replace("_", "-")
        argv.append(f"--{flag}={'null' if value is None else value}")
    # Left off entirely when the record said nothing, so edit.py applies its own
    # defaults rather than being told them second-hand.
    if answer.score_date is not None:
        argv.append(f"--score-date={answer.score_date}")
    if answer.score_url is not None:
        argv.append(f"--score-url={answer.score_url}")
    argv += ["--", str(llm_path)]
    _run(argv, f"edit.py failed for {answer.subject!r}")
    changed = ", ".join(sorted([*answer.fields, *answer.scores]))
    return [f"{llm_path.name}: edited {answer.subject!r} ({changed})"]


def _run(argv: list[str], label: str) -> None:
    """Run a helper script, treating any failure as fatal to the batch.

    propose.py warns and carries on when add.py fails, which is right for a
    best-effort suggestion. An answer is not best-effort: reporting success for
    a write that did not happen is the one thing the sender cannot detect.
    """
    env = _prompts.child_env()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise AnswerError(f"{label} (exit {proc.returncode}): {detail[-1] if detail else ''}")
