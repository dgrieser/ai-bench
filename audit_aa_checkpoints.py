#!/usr/bin/env python3
"""Check which checkpoint each llm.json row reads on Artificial Analysis.

update.py runs this check on every refresh and fixes the mapping by itself
(update.check_aa_checkpoints); this is the same check by hand, against the AA
list the last refresh published (_aa/models.json), so it needs no API key.

    ./audit_aa_checkpoints.py              # report, change nothing
    ./audit_aa_checkpoints.py --pages      # also read each flagged/tagged row's
                                           # model page and trust what it states
    ./audit_aa_checkpoints.py -w           # write the fixes to the mapping

See _aa_checkpoints.py for what counts as reading another checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _aa_checkpoints
import update
from _artificialanalysis_mapping import AA_MODEL_MAPPING, apply_checkpoint_fixes

HERE = Path(__file__).resolve().parent


def page_names(slugs: list[str]) -> dict[str, str]:
    """slug -> the name its model page states, for the pages that could be read."""
    import artificialanalysis

    stated: dict[str, str] = {}
    for slug in slugs:
        text = artificialanalysis._fetch_page_text(slug)
        if text is None:
            print(f"  could not read the page for {slug}", file=sys.stderr)
            continue
        identity = artificialanalysis._parse_page_identity(text, slug)
        says = identity.get("name") or identity.get("title")
        if says:
            stated[slug] = says
    return stated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_file", nargs="?", default=str(HERE / "llm.json"))
    parser.add_argument("--write", "-w", action="store_true", help=f"write the fixes to {AA_MODEL_MAPPING.name}")
    parser.add_argument(
        "--pages", action="store_true",
        help="read the model page of every row that carries a checkpoint tag or has tagged "
             "siblings, and let what the page states override the published list",
    )
    args = parser.parse_args()

    doc = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    names = update.load_aa_model_names()
    if not names:
        print("no AA list in _aa/models.json", file=sys.stderr)
        return 1
    rows = [m["name"] for m in doc.get("models", []) if isinstance(m, dict) and isinstance(m.get("name"), str)]
    resolved = update.resolve_aa_slugs(rows, set(names), AA_MODEL_MAPPING, names)

    if args.pages:
        bases: dict[str, list[str | None]] = {}
        for m in doc["models"]:
            base, tag = _aa_checkpoints.row_identity(m["name"], m.get("url"))
            bases.setdefault(base, []).append(tag)
        wanted = sorted({
            slug
            for base, tags in bases.items() if any(tags)
            for slug in _aa_checkpoints.family_slugs(base, names)
        })
        stated = page_names(wanted)
        for slug, says in stated.items():
            if _aa_checkpoints.name_tag(says) != _aa_checkpoints.name_tag(names.get(slug)):
                print(f"page for {slug} states {says!r}, the list {names.get(slug)!r}")
        names = {**names, **stated}

    findings = _aa_checkpoints.audit(
        doc["models"],
        {row: slugs[0] for row, slugs in resolved.items() if slugs},
        names,
        skip=update.settled_by_hand(AA_MODEL_MAPPING),
        effort=update.aa_name_effort,
    )
    for finding in findings:
        print(finding.describe())
    if not findings:
        print("every row reads its own checkpoint")
    fixes = {f.row: f.target for f in findings if f.fixable}
    if fixes and args.write:
        for row, (old, new) in apply_checkpoint_fixes(fixes).items():
            print(f"mapped {row} -> {new} (was {old})")
    elif fixes:
        print(f"{len(fixes)} fix(es); pass --write to apply them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
