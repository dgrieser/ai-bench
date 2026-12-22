#!/usr/bin/env python3
"""Review and update Hugging Face benchmark label -> llm.json key mappings."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import _inverse
import _prompts
from add import find_matches, prompt_select_or_new
from _scores import editable_benchmarks
from _huggingface_mapping import (
    HF_MAPPING,
    add_hf_mapping,
    add_hf_unmappable,
    fetch_huggingface_benchmark_pages,
    load_reviewed_hf_labels,
)

DEFAULT_LLM_JSON = Path(__file__).resolve().with_name("llm.json")
# Set by the quick run to the models its batch touched; see main().
QUICK_MODELS_VAR = "AI_BENCH_QUICK_MODELS"


class HelpOnErrorArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_help(sys.stderr)
        self.exit(2, f"\nError: {message}\n")


def parse_args() -> argparse.Namespace:
    parser = HelpOnErrorArgumentParser(
        description="Check current Hugging Face benchmark labels for mappings to llm.json benchmark keys."
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        default=str(DEFAULT_LLM_JSON),
        help='Path to JSON file to read (default: "./llm.json" next to this script)',
    )
    parser.add_argument(
        "--write",
        "-w",
        action="store_true",
        help=f"Write selected mappings back to {HF_MAPPING.name}.",
    )
    _prompts.add_cli_flag(parser)
    args = parser.parse_args()
    _prompts.apply_cli_flag(args)
    return args


def load_doc(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        doc = json.load(handle)
    if not isinstance(doc, dict):
        raise ValueError("Top-level JSON value must be an object.")
    if not isinstance(doc.get("benchmarks"), dict):
        raise ValueError("JSON must contain a benchmarks object.")
    return doc


def prompt_key_for_label(
    label: str, keys: list[str], source_url: str | None = None
) -> str | None:
    options_lower = {k.lower(): k for k in keys}
    while True:
        prompt_label = f"Map HF label '{label}' to llm.json benchmark"
        raw = prompt_select_or_new(
            prompt_label, keys, subject=label, source_url=source_url
        )
        if raw is None:
            return None
        canonical = options_lower.get(raw.lower())
        if canonical is not None:
            return canonical
        print("Selection must match an existing llm.json benchmark key. Press Enter to skip.")


def main() -> int:
    args = parse_args()
    llm_path = Path(args.json_file)
    doc = load_doc(llm_path)
    # A card may print a column's complement; see _inverse.py.
    benchmark_keys = [*sorted(editable_benchmarks(doc).keys()), *_inverse.targets(doc)]

    # The quick run names the models its batch touched (see update-all
    # --mappings-only). Only their cards can carry a label nobody has reviewed
    # since the last full refresh, which read every other card -- and the full
    # crawl is a minute of a two-minute run. The questions this skips are kept
    # by the workflow, carried over from the queue already committed.
    quick = os.environ.get(QUICK_MODELS_VAR)
    if quick is not None:
        only = [name for name in quick.replace("\n", ",").split(",") if name.strip()]
        if not only:
            print(f"{QUICK_MODELS_VAR} is empty: no model touched, no card to read")
            return 0
        print(f"quick run: reading the cards of {', '.join(only)} only")
        hf_pages = fetch_huggingface_benchmark_pages([n.strip() for n in only])
    else:
        hf_pages = fetch_huggingface_benchmark_pages()
    hf_labels = list(hf_pages)
    reviewed_labels = load_reviewed_hf_labels()
    unmapped_labels = [name for name in hf_labels if name not in reviewed_labels]

    print(f"benchmarks in {llm_path}: {len(benchmark_keys)}")
    print(f"distinct HF labels found: {len(hf_labels)}")
    print(f"already reviewed: {len(reviewed_labels)}")
    print(f"unreviewed: {len(unmapped_labels)}")
    print()

    matched = 0
    without_candidates = 0
    written = 0
    skipped = 0
    interactive = sys.stdin.isatty()

    for label in unmapped_labels:
        candidates = find_matches(label, benchmark_keys, limit=5)
        print(f"{label}")
        if candidates:
            matched += 1
            for idx, candidate in enumerate(candidates, start=1):
                print(f"  {idx}. {candidate}")
        else:
            without_candidates += 1
            print("  no candidate matches")

        if not ((interactive or _prompts.collecting()) and args.write):
            continue

        key = prompt_key_for_label(label, benchmark_keys, source_url=hf_pages.get(label))
        if not key:
            skipped += 1
            if _prompts.collecting():
                print("  -> queued for manual review, nothing recorded")
            else:
                add_hf_unmappable(label)
                print("  -> recorded as unmappable (won't ask again)")
            continue

        add_hf_mapping(label, key)
        written += 1
        print(f"  -> wrote mapping to {key}")

    print()
    print(f"HF labels with candidate matches: {matched}")
    print(f"HF labels without candidate matches: {without_candidates}")
    print(f"new mappings written: {written}")
    label = "queued for review" if _prompts.collecting() else "recorded as unmappable"
    print(f"{label}: {skipped}")
    if not args.write:
        if _prompts.collecting():
            print("collect mode needs -w/--write to reach the prompts; nothing queued")
        else:
            print("dry-run only, pass --write to persist changes")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
