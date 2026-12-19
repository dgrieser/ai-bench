"""Helper module for llm.json -> Artificial Analysis model slug mappings."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from _openness import CLOSED_WEIGHTS, PENDING, SENTINELS
from _prompts import freeze_decisions

AA_SCRIPT = Path(__file__).resolve().with_name("artificialanalysis.py")
AA_MODEL_MAPPING = Path(__file__).resolve().with_name(
    "model-name-mapping-llm-to-artificialanalysis.json"
)
AA_MODEL_IGNORES = Path(__file__).resolve().with_name(
    "model-name-mapping-llm-to-artificialanalysis-ignored.json"
)


def fetch_aa_model_names(aa_script: Path = AA_SCRIPT) -> list[str]:
    proc = subprocess.run(
        [sys.executable, str(aa_script), "--list-models"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"artificialanalysis.py --list-models failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _slug_list(value: Any) -> list[str]:
    """The AA slugs in a mapping value, highest priority first.

    A value is either a single slug or a list of them: Artificial Analysis
    sometimes tracks one model under several slugs, each carrying a different
    slice of the benchmarks, and a list reads them all.
    """
    if isinstance(value, str):
        return [value] if value else []
    if not isinstance(value, list):
        return []
    slugs: list[str] = []
    for item in value:
        if isinstance(item, str) and item and item not in slugs:
            slugs.append(item)
    return slugs


def _load_raw_mapping(path: Path = AA_MODEL_MAPPING) -> dict[str, str | list[str]]:
    if not path.exists():
        return {}
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return {
        k: v for k, v in raw.items() if isinstance(k, str) and _slug_list(v)
    }


def load_raw_llm_to_aa(path: Path = AA_MODEL_MAPPING) -> dict[str, str | list[str]]:
    """Every entry exactly as the file holds it: sentinels, lists and all.

    load_llm_to_aa_slugs() below is the reading view, which drops both. A
    rewrite of the file -- _rename.py moving an entry to a new model name -- has
    to keep what it does not understand, so it starts here instead.
    """
    return _load_raw_mapping(path)


def load_llm_to_aa_slugs(path: Path = AA_MODEL_MAPPING) -> dict[str, list[str]]:
    """Real llm.json model slug -> Artificial Analysis slugs, best first.

    Sentinels are markers, not slugs, so they are dropped here exactly as every
    other source's load_*_to_slug_mapping drops them. Letting them through is
    what allowed a __pending__ line to pose as an answer; load_reviewed_llm_names
    below is the set that decides whether a name still needs asking about.
    """
    mapped = {
        name: [slug for slug in _slug_list(value) if slug not in SENTINELS]
        for name, value in _load_raw_mapping(path).items()
    }
    return {name: slugs for name, slugs in mapped.items() if slugs}


def load_reviewed_llm_names(
    path: Path = AA_MODEL_MAPPING, include_closed: bool = True
) -> set[str]:
    """llm.json model names already reviewed, whether mapped or left unmapped.

    The mirror of every other source's load_reviewed_* set, and the reason this
    is not simply the mapping's keys: PENDING is a parking marker rather than an
    answer, so a name propose.py parked must come back. Reading the raw keys was
    what silenced those models for good.

    include_closed=False drops the names recorded as closed-weight, so a source
    that mislabelled one can be reviewed again.
    """
    reviewed: set[str] = set()
    for name, value in _load_raw_mapping(path).items():
        slugs = _slug_list(value)
        if PENDING in slugs:
            continue
        if not include_closed and CLOSED_WEIGHTS in slugs:
            continue
        reviewed.add(name)
    return reviewed


def load_llm_to_aa_mapping(path: Path = AA_MODEL_MAPPING) -> dict[str, str]:
    """Real llm.json model slug -> leading Artificial Analysis slug."""
    return {k: slugs[0] for k, slugs in load_llm_to_aa_slugs(path).items()}


def mapped_aa_slugs(path: Path = AA_MODEL_MAPPING) -> set[str]:
    """Every AA slug the mapping claims, leading or not."""
    return {slug for slugs in load_llm_to_aa_slugs(path).values() for slug in slugs}


def write_llm_to_aa_mapping(
    mapping: dict[str, str | list[str]], path: Path = AA_MODEL_MAPPING
) -> None:
    # Collect mode queues the question instead of asking it; recording an answer
    # here would stop it ever being asked again.
    if freeze_decisions():
        return
    path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def add_aa_mapping(
    llm_name: str, aa_slug: str, path: Path = AA_MODEL_MAPPING
) -> None:
    mapping = _load_raw_mapping(path)
    existing = _slug_list(mapping.get(llm_name))
    if aa_slug in existing:
        return
    if len(existing) > 1:
        # A multi-slug entry is a curated priority order; a fresh pick leads it
        # instead of replacing it.
        mapping[llm_name] = [aa_slug, *existing]
    else:
        mapping[llm_name] = aa_slug
    write_llm_to_aa_mapping(mapping, path)


def _load_ignored_raw(path: Path = AA_MODEL_IGNORES) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")

    out: dict[str, list[str]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, list):
            continue
        slugs = [slug for slug in value if isinstance(slug, str) and slug]
        if slugs:
            out[key] = sorted(set(slugs))
    return out


def load_ignored_aa_suggestions(
    path: Path = AA_MODEL_IGNORES,
) -> dict[str, set[str]]:
    """Rejected AA suggestions per llm.json model slug."""
    return {key: set(slugs) for key, slugs in _load_ignored_raw(path).items()}


def write_ignored_aa_suggestions(
    ignored: dict[str, set[str] | list[str]], path: Path = AA_MODEL_IGNORES
) -> None:
    # Collect mode queues the question instead of asking it; recording an answer
    # here would stop it ever being asked again.
    if freeze_decisions():
        return
    payload = {
        key: sorted(set(slugs))
        for key, slugs in ignored.items()
        if isinstance(key, str) and slugs
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def add_ignored_aa_suggestions(
    llm_name: str, aa_slugs: list[str], path: Path = AA_MODEL_IGNORES
) -> None:
    slugs = [slug for slug in aa_slugs if slug]
    if not slugs:
        return
    ignored = load_ignored_aa_suggestions(path)
    ignored.setdefault(llm_name, set()).update(slugs)
    write_ignored_aa_suggestions(ignored, path)


def apply_checkpoint_fixes(
    fixes: dict[str, str], path: Path = AA_MODEL_MAPPING
) -> dict[str, tuple[Any, str]]:
    """Point each row at the AA slug of its own checkpoint: row -> slug.

    Written even in collect mode, unlike an answer: nobody is asked anything.
    AA moved a slug onto another checkpoint, and _aa_checkpoints read off AA's
    own names which slug is the row's checkpoint now. Holding that back until
    someone answers would leave the row collecting another model's scores in
    the meantime, which is the silent failure this exists to stop. The refresh
    workflow's mapping log records the change (--by auto), so it is visible.

    A single-slug entry is replaced; in a multi-slug entry the new slug takes
    the lead and the old lead is dropped, since it is the other checkpoint.
    Returns row -> (old value, new slug) for what changed.
    """
    mapping = _load_raw_mapping(path)
    changed: dict[str, tuple[Any, str]] = {}
    for row, slug in sorted(fixes.items()):
        old = mapping.get(row)
        existing = _slug_list(old)
        if existing[:1] == [slug]:
            continue
        rest = [s for s in existing[1:] if s != slug and s not in SENTINELS]
        mapping[row] = [slug, *rest] if rest else slug
        changed[row] = (old, slug)
    if changed:
        path.write_text(
            json.dumps(mapping, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return changed
