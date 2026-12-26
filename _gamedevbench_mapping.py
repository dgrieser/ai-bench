"""Helper module for managing GameDevBench-to-slug name mappings."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from _openness import CLOSED_WEIGHTS, PENDING, SENTINELS, UNMAPPABLE, reopened
from _prompts import freeze_decisions
import _source_pages
import fetch_gamedevbench

GAMEDEVBENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_gamedevbench.py")
GAMEDEVBENCH_MAPPING = Path(__file__).resolve().with_name(
    "model-name-mapping-gamedevbench-to-artificialanalysis.json"
)


def fetch_gamedevbench_model_names() -> list[str]:
    proc = subprocess.run(
        [sys.executable, str(GAMEDEVBENCH_SCRIPT), "--format", "names"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_gamedevbench.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def fetch_gamedevbench_model_pages() -> dict[str, str | None]:
    """Name -> the page it was read from: one board, so one page for every name."""
    return _source_pages.same_page(fetch_gamedevbench_model_names(), fetch_gamedevbench.LEADERBOARD_URL)


def _load_raw_mapping(path: Path = GAMEDEVBENCH_MAPPING) -> dict[str, str]:
    if not path.exists():
        return {}
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def load_gamedevbench_to_slug_mapping(path: Path = GAMEDEVBENCH_MAPPING) -> dict[str, str]:
    """Real GameDevBench name -> llm.json model slug mappings."""
    return {k: v for k, v in _load_raw_mapping(path).items() if v not in SENTINELS}


def load_reviewed_gamedevbench_names(
    path: Path = GAMEDEVBENCH_MAPPING, include_closed: bool = True
) -> set[str]:
    """All GameDevBench names already reviewed, whether mapped or skipped.

    include_closed=False drops the names auto-recorded as closed-weight, so a
    source that mislabelled one can be reviewed again.
    """
    return {
        name
        for name, value in _load_raw_mapping(path).items()
        if value != PENDING and (value != CLOSED_WEIGHTS or (include_closed and not reopened(name)))
    }


def write_gamedevbench_to_slug_mapping(
    mapping: dict[str, str], path: Path = GAMEDEVBENCH_MAPPING
) -> None:
    # Collect mode queues the question instead of asking it; recording an answer
    # here would stop it ever being asked again.
    if freeze_decisions():
        return
    path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def add_gamedevbench_mapping(
    gamedevbench_name: str, slug: str, path: Path = GAMEDEVBENCH_MAPPING
) -> None:
    mapping = _load_raw_mapping(path)
    if mapping.get(gamedevbench_name) == slug:
        return
    mapping[gamedevbench_name] = slug
    write_gamedevbench_to_slug_mapping(mapping, path)


def add_gamedevbench_unmappable(gamedevbench_name: str, path: Path = GAMEDEVBENCH_MAPPING) -> None:
    """Record a GameDevBench name as reviewed-but-unmapped so it is not prompted again."""
    add_gamedevbench_mapping(gamedevbench_name, UNMAPPABLE, path)


def add_gamedevbench_closed_weights(gamedevbench_name: str, path: Path = GAMEDEVBENCH_MAPPING) -> None:
    """Record a GameDevBench name as skipped because the source reports closed weights."""
    add_gamedevbench_mapping(gamedevbench_name, CLOSED_WEIGHTS, path)
