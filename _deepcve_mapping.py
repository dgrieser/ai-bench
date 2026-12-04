"""Helper module for managing DeepCVE-to-slug name mappings.

The DeepCVE board keys each model by an id of its own ("glm-5.3",
"gemini-4-carbon-antigravity") and keeps the reasoning effort and the harness
in fields beside it, so a label is the id as the board's data carries it. One
board, one column (deepcve), so one mapping.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from _openness import CLOSED_WEIGHTS, PENDING, SENTINELS, UNMAPPABLE, reopened
from _prompts import freeze_decisions
import _source_pages
import fetch_deepcve

DEEPCVE_SCRIPT = Path(__file__).resolve().with_name("fetch_deepcve.py")
DEEPCVE_MAPPING = Path(__file__).resolve().with_name(
    "model-name-mapping-deepcve-to-artificialanalysis.json"
)


def fetch_deepcve_model_names() -> list[str]:
    proc = subprocess.run(
        [sys.executable, str(DEEPCVE_SCRIPT), "--format", "names"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_deepcve.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def fetch_deepcve_model_pages() -> dict[str, str | None]:
    """Name -> the page it was read from: one board, so one page for every name."""
    return _source_pages.same_page(fetch_deepcve_model_names(), fetch_deepcve.URL)


def _load_raw_mapping(path: Path = DEEPCVE_MAPPING) -> dict[str, str]:
    if not path.exists():
        return {}
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def load_deepcve_to_slug_mapping(path: Path = DEEPCVE_MAPPING) -> dict[str, str]:
    """Real DeepCVE name -> llm.json model slug mappings."""
    return {k: v for k, v in _load_raw_mapping(path).items() if v not in SENTINELS}


def load_reviewed_deepcve_names(
    path: Path = DEEPCVE_MAPPING, include_closed: bool = True
) -> set[str]:
    """All DeepCVE names already reviewed, whether mapped or skipped.

    include_closed=False drops the names auto-recorded as closed-weight, so a
    source that mislabelled one can be reviewed again.
    """
    return {
        name
        for name, value in _load_raw_mapping(path).items()
        if value != PENDING and (value != CLOSED_WEIGHTS or (include_closed and not reopened(name)))
    }


def write_deepcve_to_slug_mapping(
    mapping: dict[str, str], path: Path = DEEPCVE_MAPPING
) -> None:
    # Collect mode queues the question instead of asking it; recording an answer
    # here would stop it ever being asked again.
    if freeze_decisions():
        return
    path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def add_deepcve_mapping(
    deepcve_name: str, slug: str, path: Path = DEEPCVE_MAPPING
) -> None:
    mapping = _load_raw_mapping(path)
    if mapping.get(deepcve_name) == slug:
        return
    mapping[deepcve_name] = slug
    write_deepcve_to_slug_mapping(mapping, path)


def add_deepcve_unmappable(deepcve_name: str, path: Path = DEEPCVE_MAPPING) -> None:
    """Record a DeepCVE name as reviewed-but-unmapped so it is not prompted again."""
    add_deepcve_mapping(deepcve_name, UNMAPPABLE, path)


def add_deepcve_closed_weights(deepcve_name: str, path: Path = DEEPCVE_MAPPING) -> None:
    """Record a DeepCVE name as skipped because the source reports closed weights."""
    add_deepcve_mapping(deepcve_name, CLOSED_WEIGHTS, path)
