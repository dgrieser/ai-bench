"""The `vision` field: whether a model takes images as input at all.

Stored on the model next to ``params`` and ``context`` as

    "vision": true | false | null,
    ...
    "vision_source": "https://artificialanalysis.ai/models/qwen3-8-27b"  # or null

``vision_source`` is the page the answer was read from, which is also what
decides whose reading lands -- the same rule ``_precedence`` applies to scores
and ``_license`` to licences, on a ladder of its own:

  0  Artificial Analysis  the model page's ``inputModalityImage``. AA serves
                          every model it lists through the vendor's own API and
                          states the modalities that API accepts, so it leads.
  1  OpenRouter           the catalogue's ``architecture.input_modalities``
                          (``/api/v1/models``): what the model is served with.
                          A model is vision-capable when any of its catalogue
                          variants takes an ``image``.
  2  llm-stats            the leaderboard record's ``multimodal`` flag.
  3  the weights repo     the Hugging Face repo the row links: its
                          ``pipeline_tag`` and tags. ``image-text-to-text``,
                          ``any-to-any`` and their kin mean yes; a plain
                          ``text-generation`` repo with no vision tag means no,
                          unless it ships an ``mmproj`` file: a GGUF repo's
                          vision projector, which llama.cpp loads to read
                          images, so its tags undersell it.
  4  by hand              ``edit.py --vision`` / ``add.py``. Seeds the field
                          until a source reports one; anything without a
                          recognised source ranks here.

A source can be wrong (a vendor API that has not switched image input on yet,
a quantised repo tagged ``text-generation``). ``edit.py --vision yes|no --pin``
stores the answer with ``vision_source: "pinned"``, which sits above every
rung: no refresh replaces it until it is typed again or cleared.

A source may overwrite a value from its own rank or below, never from above,
and nothing is ever overwritten with null: a source that says nothing leaves
the last reading in place. The result does not depend on the order the
sources run in, only on which of them answered.

"Vision" means image *input*. A model that only generates images, or takes
audio and video but no still images, is not what the column asks about; every
source above is read for images specifically.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from _params import HF_API_URL, _auth_headers, _hf_repo

FIELD = "vision"
SOURCE_FIELD = "vision_source"
# The source of a hand answer that no refresh may replace.
PINNED = "pinned"

RANK_PINNED = -1
RANK_AA = 0
RANK_OPENROUTER = 1
RANK_LLMSTATS = 2
RANK_REPO = 3
RANK_HAND = 4

# Page prefixes, spelled out rather than imported from the fetchers so this
# module stays importable by add.py and edit.py without loading every fetcher.
# test_vision.py pins each against the fetcher's own constant.
AA_MODEL_PAGE_PREFIX = "https://artificialanalysis.ai/models"
OPENROUTER_PREFIX = "https://openrouter.ai"
LLMSTATS_PREFIX = "https://llm-stats.com"
HF_PREFIX = "https://huggingface.co"

# What a vision source page is, per source: the page a reader opens to check.
LLMSTATS_MODEL_URL = LLMSTATS_PREFIX + "/models/{}"

# Hugging Face pipeline tags (and the same strings as plain tags) that mean the
# weights take an image. "any-to-any" is the omni family; video-text-to-text
# models read frames, which are images.
HF_VISION_TAGS = frozenset(
    {
        "image-text-to-text",
        "image-to-text",
        "visual-question-answering",
        "document-question-answering",
        "video-text-to-text",
        "any-to-any",
        "image-feature-extraction",
    }
)
# Pipeline tags that, with no vision tag beside them, mean text only.
HF_TEXT_ONLY_TAGS = frozenset({"text-generation", "text2text-generation"})


def canonical(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def _under(url: str, prefix: str) -> bool:
    candidate = canonical(url)
    return candidate == prefix or candidate.startswith(f"{prefix}/")


def vision_rank(source: Any) -> int:
    """The rung a stored answer's source sits on (lower wins)."""
    if not isinstance(source, str) or not source:
        return RANK_HAND
    if source == PINNED:
        return RANK_PINNED
    if _under(source, AA_MODEL_PAGE_PREFIX):
        return RANK_AA
    if _under(source, OPENROUTER_PREFIX):
        return RANK_OPENROUTER
    if _under(source, LLMSTATS_PREFIX):
        return RANK_LLMSTATS
    if _under(source, HF_PREFIX):
        return RANK_REPO
    return RANK_HAND


def _place(model: dict[str, Any], value: bool | None) -> None:
    """Set the field, placing a new one right after ``context`` (or ``params``)."""
    if FIELD in model:
        model[FIELD] = value
        return
    anchor = "context" if "context" in model else ("params" if "params" in model else None)
    if anchor is None:
        model[FIELD] = value
        return
    items = list(model.items())
    model.clear()
    for key, item in items:
        model[key] = item
        if key == anchor:
            model[FIELD] = value


def apply_vision(
    model: dict[str, Any],
    value: Any,
    source: str | None,
    changes: list[tuple[str, str, Any, Any]],
) -> int:
    """Write ``value`` onto the model if ``source`` may replace the stored answer.

    Returns 1 when the field or its source changed. ``value`` must be a bool;
    anything else (a source that did not say) changes nothing.
    """
    if not isinstance(value, bool):
        return 0
    old = model.get(FIELD)
    old_source = model.get(SOURCE_FIELD)
    if isinstance(old, bool):
        if vision_rank(old_source) < vision_rank(source):
            return 0
        if old == value and old_source == source:
            return 0
    _place(model, value)
    model[SOURCE_FIELD] = source
    if old != value:
        slug = model.get("name")
        changes.append((slug if isinstance(slug, str) else "?", FIELD, old, value))
    return 1


def set_by_hand(model: dict[str, Any], value: bool | None, pin: bool = False) -> None:
    """edit.py / add.py: store a typed answer.

    Unpinned, it is credited to nobody: the weakest rung, so the next refresh
    replaces it wherever a source states the model's modalities. Pinned, it is
    the strongest, and stays until typed again. ``None`` clears the field (and
    any pin with it).
    """
    _place(model, value)
    model[SOURCE_FIELD] = PINNED if pin and value is not None else None


def vision_from_hf_payload(payload: Any) -> bool | None:
    """True / False from a Hugging Face API record, or None when it does not say."""
    if not isinstance(payload, dict):
        return None
    pipeline = payload.get("pipeline_tag")
    tags = {t for t in payload.get("tags") or [] if isinstance(t, str)}
    if isinstance(pipeline, str):
        tags.add(pipeline)
    if tags & HF_VISION_TAGS:
        return True
    files = [
        s.get("rfilename") for s in payload.get("siblings") or [] if isinstance(s, dict)
    ]
    if any(isinstance(f, str) and "mmproj" in f.rsplit("/", 1)[-1].lower() for f in files):
        return True
    if isinstance(pipeline, str) and pipeline in HF_TEXT_ONLY_TAGS:
        return False
    return None


def fetch_hf_vision(url: Any, timeout: int = 15) -> tuple[bool | None, str | None]:
    """(answer, repo page) for the Hugging Face repo at ``url``; (None, None) if unread."""
    repo = _hf_repo(url)
    if not repo:
        return None, None
    request = urllib.request.Request(HF_API_URL.format(repo), headers=_auth_headers())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None, None
    return vision_from_hf_payload(payload), f"{HF_PREFIX}/{repo}"


def needs_repo_vision(model: dict[str, Any]) -> bool:
    """Whether the repo should be read: no answer yet, or one it may replace."""
    if not isinstance(model.get(FIELD), bool):
        return True
    return vision_rank(model.get(SOURCE_FIELD)) >= RANK_REPO


def openrouter_vision(entry: Any) -> bool | None:
    """True / False from one OpenRouter catalogue entry, or None when it does not say."""
    if not isinstance(entry, dict):
        return None
    arch = entry.get("architecture")
    if not isinstance(arch, dict):
        return None
    inputs = arch.get("input_modalities")
    if isinstance(inputs, list) and inputs:
        return "image" in {str(x).lower() for x in inputs}
    modality = arch.get("modality")
    if isinstance(modality, str) and "->" in modality:
        return "image" in modality.split("->", 1)[0].lower()
    return None
