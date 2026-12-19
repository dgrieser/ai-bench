#!/usr/bin/env python3
"""Tests for telling which checkpoint an Artificial Analysis slug names today.

Run with ./test_aa_checkpoints.py

AA moved the bare slug ``deepseek-v4-1-flash`` from the 0910 release onto the
1214 one and parked the original under ``deepseek-v4-1-flash-0910``; Ling 3.1
Flash's bare slug went to its 1019 checkpoint the same way. The llm.json row
named after the slug silently took the newer checkpoint's scores, and the row
for the newer checkpoint got none. These tests pin the check that reads the
checkpoint off AA's own names (_aa_checkpoints), the mapping fix it writes,
and how update.py resolves slugs once that fix is in place.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _aa_checkpoints as cp
import _artificialanalysis_mapping as aa_mapping
import _prompts
import artificialanalysis
import update

# AA's list as it stood on 2026-12-19 for the two families that moved.
AA_NAMES = {
    "deepseek-v4-1-flash": "DeepSeek V4.1 Flash 1214 (Max)",
    "deepseek-v4-1-flash-1214-high": "DeepSeek V4.1 Flash 1214 (High)",
    "deepseek-v4-1-flash-0910": "DeepSeek V4.1 Flash (Max)",
    "deepseek-v4-1-flash-non-reasoning": "DeepSeek V4.1 Flash (Non-reasoning)",
    "deepseek-v4-1-flash-1017": "DeepSeek V4.1 Flash 1017 (Max)",
    "deepseek-v4-1-flash-1017-high": "DeepSeek V4.1 Flash 1017 (High)",
    "deepseek-v4-1-flash-1017-non-reasoning": "DeepSeek V4.1 Flash 1017 (Non-reasoning)",
    "deepseek-v4-1-flash-vision": "DeepSeek V4.1 Flash Vision (Max)",
    "deepseek-v4-pro": "DeepSeek V4 Pro 0813 (Max)",
    "deepseek-v4-pro-0424": "DeepSeek V4 Pro 0424 (Max)",
    "deepseek-v4-flash": "DeepSeek V4 Flash 0731 (Max)",
    "deepseek-v4-flash-0420": "DeepSeek V4 Flash 0420 (Max)",
    "ling-3-1-flash": "Ling 3.1 Flash 1019",
    "ling-3-1-flash-1001": "Ling 3.1 Flash",
}

ROWS = [
    {"name": "deepseek-v4-1-flash", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash"},
    {"name": "deepseek-v4-1-flash-1017", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017"},
    {"name": "deepseek-v4-1-flash-1214", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214"},
    # Folded on purpose: one row following the model through its re-releases.
    {"name": "deepseek-v4-pro", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro"},
    {"name": "deepseek-v4-flash", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731"},
    {"name": "ling-3-1-flash", "url": "https://huggingface.co/inclusionAI/Ling-3.1-flash"},
    {"name": "ling-3-1-flash-1019", "url": "https://huggingface.co/inclusionAI/Ling-3.1-flash-1019"},
]


def write_json(value) -> Path:
    path = Path(tempfile.mkdtemp()) / "mapping.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def leads_for(mapping_path: Path) -> dict[str, str]:
    resolved = update.resolve_aa_slugs([r["name"] for r in ROWS], set(AA_NAMES), mapping_path, AA_NAMES)
    return {row: slugs[0] for row, slugs in resolved.items()}


class TestTags(unittest.TestCase):
    def test_name_tag(self) -> None:
        self.assertEqual(cp.name_tag("DeepSeek V4.1 Flash 1214 (Max)"), "1214")
        self.assertEqual(cp.name_tag("Qwen3-235B-A22B-Instruct-2507"), "2507")
        self.assertIsNone(cp.name_tag("DeepSeek V4.1 Flash (Max)"))
        self.assertIsNone(cp.name_tag("Mistral Large 4 1000B"))
        self.assertIsNone(cp.name_tag("GPT-4o (Aug '24)"))
        self.assertIsNone(cp.name_tag(None))

    def test_row_identity(self) -> None:
        self.assertEqual(cp.row_identity("deepseek-v4-1-flash-1214"), ("deepseek-v4-1-flash", "1214"))
        self.assertEqual(
            cp.row_identity("deepseek-v4-flash", "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731"),
            ("deepseek-v4-flash", "0731"),
        )
        self.assertEqual(cp.row_identity("deepseek-v4-1-flash", "https://huggingface.co/x/DeepSeek-V4.1-Flash"),
                         ("deepseek-v4-1-flash", None))
        self.assertEqual(cp.row_identity("mai-code-2", "https://microsoft.ai/models/mai-code-2-1234/"),
                         ("mai-code-2", None))

    def test_family_takes_checkpoints_and_runs_not_other_models(self) -> None:
        family = cp.family_slugs("deepseek-v4-1-flash", AA_NAMES)
        self.assertIn("deepseek-v4-1-flash-1017-non-reasoning", family)
        self.assertIn("deepseek-v4-1-flash-0910", family)
        self.assertNotIn("deepseek-v4-1-flash-vision", family)


class TestAudit(unittest.TestCase):
    def audit(self, leads, names=AA_NAMES, **kw):
        return {f.row: f for f in cp.audit(ROWS, leads, names, effort=update.aa_name_effort, **kw)}

    def test_the_moved_bare_slugs_are_found_and_pointed_home(self) -> None:
        found = self.audit(leads_for(write_json({})))
        self.assertEqual(
            {row: f.target for row, f in found.items()},
            {
                "deepseek-v4-1-flash": "deepseek-v4-1-flash-0910",
                "deepseek-v4-1-flash-1214": "deepseek-v4-1-flash",
                "ling-3-1-flash": "ling-3-1-flash-1001",
                "ling-3-1-flash-1019": "ling-3-1-flash",
            },
        )
        self.assertTrue(all(f.fixable for f in found.values()))

    def test_folded_rows_and_right_rows_are_left_alone(self) -> None:
        found = self.audit(leads_for(write_json({})))
        for row in ("deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4-1-flash-1017"):
            self.assertNotIn(row, found)

    def test_a_fixed_mapping_audits_clean(self) -> None:
        path = write_json({
            "deepseek-v4-1-flash": "deepseek-v4-1-flash-0910",
            "deepseek-v4-1-flash-1214": "deepseek-v4-1-flash",
            "ling-3-1-flash": "ling-3-1-flash-1001",
            "ling-3-1-flash-1019": "ling-3-1-flash",
        })
        self.assertEqual(self.audit(leads_for(path)), {})

    def test_the_next_move_is_caught_too(self) -> None:
        # AA moves the bare slug again, to an 0215 checkpoint, and parks 1214
        # under its own slug: the 1214 row, mapped to the bare slug, follows.
        names = dict(AA_NAMES)
        names["deepseek-v4-1-flash"] = "DeepSeek V4.1 Flash 0215 (Max)"
        names["deepseek-v4-1-flash-1214"] = "DeepSeek V4.1 Flash 1214 (Max)"
        rows = [r for r in ROWS if r["name"].startswith("deepseek-v4-1-flash")]
        leads = {
            "deepseek-v4-1-flash": "deepseek-v4-1-flash-0910",
            "deepseek-v4-1-flash-1017": "deepseek-v4-1-flash-1017",
            "deepseek-v4-1-flash-1214": "deepseek-v4-1-flash",
        }
        found = {f.row: f for f in cp.audit(rows, leads, names, effort=update.aa_name_effort)}
        self.assertEqual(list(found), ["deepseek-v4-1-flash-1214"])
        self.assertEqual(found["deepseek-v4-1-flash-1214"].target, "deepseek-v4-1-flash-1214")

    def test_rows_settled_by_hand_are_skipped(self) -> None:
        found = self.audit(leads_for(write_json({})), skip={"deepseek-v4-1-flash-1214"})
        self.assertNotIn("deepseek-v4-1-flash-1214", found)

    def test_a_target_another_row_keeps_reading_is_not_handed_over(self) -> None:
        # The bare row is not being moved (it is not in this audit), so the
        # 1214 row may not take its slug.
        rows = [r for r in ROWS if r["name"] != "deepseek-v4-1-flash"]
        leads = {"deepseek-v4-1-flash": "deepseek-v4-1-flash"}
        found = {f.row: f for f in cp.audit(rows, leads, AA_NAMES, effort=update.aa_name_effort)}
        self.assertFalse(found["deepseek-v4-1-flash-1214"].fixable)
        self.assertIn("read by deepseek-v4-1-flash", found["deepseek-v4-1-flash-1214"].describe())

    def test_no_group_to_point_at_is_reported_not_guessed(self) -> None:
        names = {k: v for k, v in AA_NAMES.items()
                 if k not in ("deepseek-v4-1-flash-0910", "deepseek-v4-1-flash-non-reasoning")}
        found = self.audit({"deepseek-v4-1-flash": "deepseek-v4-1-flash"}, names)
        self.assertFalse(found["deepseek-v4-1-flash"].fixable)


class TestPageIdentity(unittest.TestCase):
    PAGE = (
        '0:["$","title","0",{"children":"DeepSeek V4.1 Flash 1214 Models - Intelligence, '
        'Performance & Price Comparison | Artificial Analysis"}]\n'
        '1:{"initialModels":[{"id":"80ec","slug":"deepseek-v4-1-flash","name":"DeepSeek V4.1 Flash 1214 (Max)",'
        '"release":{"slug":"deepseek-v4-1-flash","name":"DeepSeek V4.1 Flash 1214","deprecatedTo":null}}]}'
    )

    def test_title_name(self) -> None:
        self.assertEqual(cp.page_title_name(self.PAGE), "DeepSeek V4.1 Flash 1214")
        self.assertEqual(
            cp.page_title_name("<title>DeepSeek V4 Flash 0731 - Intelligence, Performance &amp; Price Analysis"
                               " | Artificial Analysis</title>"),
            "DeepSeek V4 Flash 0731",
        )
        self.assertIsNone(cp.page_title_name('["$","title","0",{"children":"Artificial Analysis"}]'))
        self.assertIsNone(cp.page_title_name(None))

    def test_page_identity(self) -> None:
        self.assertEqual(
            artificialanalysis._parse_page_identity(self.PAGE, "deepseek-v4-1-flash"),
            {
                "title": "DeepSeek V4.1 Flash 1214",
                "name": "DeepSeek V4.1 Flash 1214 (Max)",
                "release_slug": "deepseek-v4-1-flash",
                "release": "DeepSeek V4.1 Flash 1214",
            },
        )


class TestResolve(unittest.TestCase):
    def test_own_slug_claimed_by_another_row_is_not_read(self) -> None:
        path = write_json({"deepseek-v4-1-flash-1214": "deepseek-v4-1-flash"})
        resolved = update.resolve_aa_slugs(
            ["deepseek-v4-1-flash", "deepseek-v4-1-flash-1214"], set(AA_NAMES), path, AA_NAMES
        )
        self.assertNotIn("deepseek-v4-1-flash", resolved)
        self.assertEqual(resolved["deepseek-v4-1-flash-1214"], ["deepseek-v4-1-flash"])

    def test_own_slug_claimed_elsewhere_does_not_jump_ahead_of_the_entry(self) -> None:
        path = write_json({
            "deepseek-v4-1-flash": "deepseek-v4-1-flash-0910",
            "deepseek-v4-1-flash-1214": "deepseek-v4-1-flash",
        })
        resolved = update.resolve_aa_slugs(
            ["deepseek-v4-1-flash", "deepseek-v4-1-flash-1214"], set(AA_NAMES), path, AA_NAMES
        )
        self.assertEqual(resolved["deepseek-v4-1-flash"], ["deepseek-v4-1-flash-0910"])

    def test_unclaimed_own_slug_still_leads(self) -> None:
        path = write_json({"m": ["m-old"]})
        self.assertEqual(update.resolve_aa_slugs(["m"], {"m", "m-old"}, path), {"m": ["m", "m-old"]})


class TestFixes(unittest.TestCase):
    def test_fixes_are_written_even_in_collect_mode(self) -> None:
        path = write_json({"ling-3-1-flash": ["old", "other"], "x": "y"})
        report = Path(tempfile.mkdtemp()) / "pending.jsonl"
        with mock.patch.dict(os.environ, {_prompts.ENV_VAR: str(report)}):
            self.assertTrue(_prompts.freeze_decisions())
            changed = aa_mapping.apply_checkpoint_fixes(
                {"ling-3-1-flash": "ling-3-1-flash-1001", "ling-3-1-flash-1019": "ling-3-1-flash"}, path
            )
        self.assertEqual(set(changed), {"ling-3-1-flash", "ling-3-1-flash-1019"})
        self.assertEqual(
            json.loads(path.read_text()),
            {"ling-3-1-flash": ["ling-3-1-flash-1001", "other"],
             "ling-3-1-flash-1019": "ling-3-1-flash", "x": "y"},
        )

    def test_check_fixes_the_mapping_and_the_next_resolve_reads_it(self) -> None:
        path = write_json({"hermes": "__unmappable__"})
        doc = {"models": ROWS}
        resolved = update.resolve_aa_slugs([r["name"] for r in ROWS], set(AA_NAMES), path, AA_NAMES)
        with mock.patch("sys.stderr"):
            update.check_aa_checkpoints(doc, resolved, AA_NAMES, path)
        again = update.resolve_aa_slugs([r["name"] for r in ROWS], set(AA_NAMES), path, AA_NAMES)
        self.assertEqual(again["deepseek-v4-1-flash"], ["deepseek-v4-1-flash-0910"])
        self.assertEqual(again["deepseek-v4-1-flash-1214"], ["deepseek-v4-1-flash"])
        self.assertEqual(again["ling-3-1-flash-1019"], ["ling-3-1-flash"])
        self.assertEqual(json.loads(path.read_text())["hermes"], "__unmappable__")

    def test_settled_by_hand_ignores_pending(self) -> None:
        path = write_json({"a": "__unmappable__", "b": "__pending__", "c": "slug"})
        self.assertEqual(update.settled_by_hand(path), {"a"})

    def test_a_page_stating_another_checkpoint_holds_the_row_back(self) -> None:
        # The listing still calls the bare slug the 0910 release; the page
        # already serves 1214.
        names = dict(AA_NAMES)
        names["deepseek-v4-1-flash"] = "DeepSeek V4.1 Flash (Max)"
        del names["deepseek-v4-1-flash-0910"]
        names["deepseek-v4-1-flash-0910"] = "DeepSeek V4.1 Flash (Max)"
        path = write_json({})
        rows = [r for r in ROWS if r["name"].startswith("deepseek-v4-1-flash")]
        resolved = {"deepseek-v4-1-flash": ["deepseek-v4-1-flash"],
                    "deepseek-v4-1-flash-1017": ["deepseek-v4-1-flash-1017"]}
        by_slug = {
            "deepseek-v4-1-flash": {"slug": "deepseek-v4-1-flash",
                                    "page_identity": {"name": "DeepSeek V4.1 Flash 1214 (Max)"}},
            "deepseek-v4-1-flash-1017": {"slug": "deepseek-v4-1-flash-1017",
                                         "page_identity": {"name": "DeepSeek V4.1 Flash 1017 (Max)"}},
        }
        with mock.patch("sys.stderr"):
            held = update.verify_aa_pages({"models": rows}, by_slug, resolved, names, path)
        self.assertEqual(held, {"deepseek-v4-1-flash"})
        self.assertEqual(list(by_slug), ["deepseek-v4-1-flash-1017"])
        self.assertEqual(json.loads(path.read_text())["deepseek-v4-1-flash"], "deepseek-v4-1-flash-0910")

    def test_listing_parses_json_and_plain(self) -> None:
        slugs, names = update.parse_model_listing(json.dumps([{"slug": "a", "name": "A 1214"}, {"slug": "b"}]))
        self.assertEqual((slugs, names), ({"a", "b"}, {"a": "A 1214"}))
        self.assertEqual(update.parse_model_listing("a\nb\n"), ({"a", "b"}, {}))


class TestRepositoryMapping(unittest.TestCase):
    """The committed mapping, against the committed AA list: no row reads
    another row's checkpoint."""

    def test_committed_mapping_audits_clean(self) -> None:
        doc = json.loads(Path(update.__file__).with_name("llm.json").read_text(encoding="utf-8"))
        names = update.load_aa_model_names()
        if not names:
            self.skipTest("no _aa/models.json")
        rows = [m["name"] for m in doc["models"]]
        resolved = update.resolve_aa_slugs(rows, set(names), aa_mapping.AA_MODEL_MAPPING, names)
        findings = cp.audit(
            doc["models"], {r: s[0] for r, s in resolved.items()}, names,
            skip=update.settled_by_hand(aa_mapping.AA_MODEL_MAPPING), effort=update.aa_name_effort,
        )
        self.assertEqual([f.describe() for f in findings], [])


if __name__ == "__main__":
    unittest.main()
