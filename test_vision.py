#!/usr/bin/env python3
"""The `vision` field: whether a model takes images as input.

Read off AA's model page, OpenRouter's catalogue, llm-stats and the weights
repo, on a ladder of its own (_vision), with a hand pin above them all.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import _vision
import artificialanalysis
import fetch_llmstats
import fetch_openrouter
import update

HERE = Path(__file__).resolve().parent

AA = "https://artificialanalysis.ai/models/glm-5-3"
OR = "https://openrouter.ai/z-ai/glm-5.3"
LS = "https://llm-stats.com/models/glm-5.3"
REPO = "https://huggingface.co/zai-org/GLM-5.3"


class PrefixesMatchTheFetchers(unittest.TestCase):
    def test_each_source_page_ranks_on_its_own_rung(self) -> None:
        self.assertEqual(
            _vision.vision_rank(artificialanalysis.MODEL_PAGE_URL.format("x")), _vision.RANK_AA
        )
        self.assertEqual(
            _vision.vision_rank(update.aa_model_page_url("x")), _vision.RANK_AA
        )
        self.assertEqual(
            _vision.vision_rank(fetch_openrouter.MODEL_PAGE_URL.format(model="a/b")),
            _vision.RANK_OPENROUTER,
        )
        self.assertEqual(_vision.OPENROUTER_PREFIX, fetch_openrouter.SITE_URL)
        self.assertTrue(
            fetch_llmstats.LEADERBOARD_URL.startswith(_vision.LLMSTATS_PREFIX + "/")
        )
        self.assertEqual(
            _vision.vision_rank(_vision.LLMSTATS_MODEL_URL.format("x")), _vision.RANK_LLMSTATS
        )
        self.assertEqual(_vision.vision_rank(REPO), _vision.RANK_REPO)

    def test_unknown_and_missing_sources_rank_as_hand(self) -> None:
        self.assertEqual(_vision.vision_rank(None), _vision.RANK_HAND)
        self.assertEqual(_vision.vision_rank("https://example.com/x"), _vision.RANK_HAND)
        self.assertEqual(_vision.vision_rank(_vision.PINNED), _vision.RANK_PINNED)


class Ladder(unittest.TestCase):
    def model(self) -> dict:
        return {"name": "glm-5-3", "params": "1T", "context": "256k", "creator": {}}

    def test_new_field_lands_right_after_context(self) -> None:
        m = self.model()
        self.assertEqual(_vision.apply_vision(m, True, REPO, []), 1)
        self.assertEqual(list(m), ["name", "params", "context", "vision", "creator", "vision_source"])

    def test_better_source_replaces_worse_and_not_the_reverse(self) -> None:
        m = self.model()
        changes: list = []
        _vision.apply_vision(m, False, REPO, changes)
        self.assertEqual(_vision.apply_vision(m, True, AA, changes), 1)
        self.assertEqual((m["vision"], m["vision_source"]), (True, AA))
        self.assertEqual(_vision.apply_vision(m, False, OR, changes), 0)
        self.assertEqual(_vision.apply_vision(m, False, REPO, changes), 0)
        self.assertEqual(m["vision"], True)
        self.assertEqual(changes, [("glm-5-3", "vision", None, False), ("glm-5-3", "vision", False, True)])

    def test_order_does_not_matter(self) -> None:
        answers = [(False, REPO), (True, LS), (False, OR), (True, AA)]
        results = set()
        for start in range(len(answers)):
            m = self.model()
            for value, source in answers[start:] + answers[:start]:
                _vision.apply_vision(m, value, source, [])
            results.add((m["vision"], m["vision_source"]))
        self.assertEqual(results, {(True, AA)})

    def test_silence_leaves_the_last_reading(self) -> None:
        m = self.model()
        _vision.apply_vision(m, True, OR, [])
        self.assertEqual(_vision.apply_vision(m, None, AA, []), 0)
        self.assertEqual(m["vision"], True)

    def test_hand_answer_seeds_until_a_source_reports(self) -> None:
        m = self.model()
        _vision.set_by_hand(m, False)
        self.assertIsNone(m["vision_source"])
        self.assertEqual(_vision.apply_vision(m, True, REPO, []), 1)
        self.assertEqual(m["vision"], True)

    def test_pinned_answer_survives_every_source(self) -> None:
        m = self.model()
        _vision.set_by_hand(m, True, pin=True)
        for source in (AA, OR, LS, REPO):
            self.assertEqual(_vision.apply_vision(m, False, source, []), 0)
        self.assertEqual((m["vision"], m["vision_source"]), (True, _vision.PINNED))
        _vision.set_by_hand(m, None, pin=True)
        self.assertIsNone(m["vision_source"])

    def test_repo_is_read_only_where_it_could_land(self) -> None:
        m = self.model()
        self.assertTrue(_vision.needs_repo_vision(m))
        _vision.apply_vision(m, True, OR, [])
        self.assertFalse(_vision.needs_repo_vision(m))
        _vision.set_by_hand(m, True)
        self.assertTrue(_vision.needs_repo_vision(m))


class Readers(unittest.TestCase):
    def test_hf_vision_tags(self) -> None:
        self.assertTrue(_vision.vision_from_hf_payload({"pipeline_tag": "image-text-to-text"}))
        self.assertTrue(_vision.vision_from_hf_payload({"pipeline_tag": "text-generation", "tags": ["any-to-any"]}))
        self.assertFalse(_vision.vision_from_hf_payload({"pipeline_tag": "text-generation"}))
        self.assertIsNone(_vision.vision_from_hf_payload({"tags": ["gguf"]}))
        self.assertIsNone(_vision.vision_from_hf_payload(None))

    def test_gguf_repo_with_a_vision_projector_takes_images(self) -> None:
        payload = {
            "pipeline_tag": "text-generation",
            "siblings": [{"rfilename": "M-Q4.gguf"}, {"rfilename": "mmproj/M-mmproj-F16.gguf"}],
        }
        self.assertTrue(_vision.vision_from_hf_payload(payload))

    def test_openrouter_input_modalities(self) -> None:
        self.assertTrue(_vision.openrouter_vision({"architecture": {"input_modalities": ["text", "image"]}}))
        self.assertFalse(_vision.openrouter_vision({"architecture": {"input_modalities": ["text", "file"]}}))
        self.assertTrue(_vision.openrouter_vision({"architecture": {"modality": "text+image->text"}}))
        self.assertFalse(_vision.openrouter_vision({"architecture": {"modality": "text->image"}}))
        self.assertIsNone(_vision.openrouter_vision({"architecture": {}}))

    def test_fold_any_yes_wins_and_cites_first_sorted_id(self) -> None:
        answers = {"z/m": True, "a/m": False, "b/m-thinking": True, "c/other": None}
        to_slug = {"z/m": "m", "a/m": "m", "b/m-thinking": "m", "c/other": "o"}
        self.assertEqual(update.fold_vision(answers, to_slug), {"m": (True, "b/m-thinking")})

    def test_aa_page_record_carries_the_flag(self) -> None:
        self.assertIn(
            ("inputModalityImage", "input_modality_image"), artificialanalysis._PAGE_BOOL_FIELDS
        )


class VisionIndexBar(unittest.TestCase):
    def test_vision_uses_its_own_bar_and_the_rest_the_shared_one(self) -> None:
        import derive_indexes as di

        bars = {index.key: di.evidence_bar(index) for index in di.INDEXES}
        self.assertEqual(bars.pop("vision_index"), 0.10)
        self.assertTrue(all(bar == di.MIN_SCORED_FRACTION for bar in bars.values()), bars)

    def test_mmmu_pro_alone_clears_the_vision_bar(self) -> None:
        """The bar exists so the MMMU Pro-only block stays ranked; it must sit
        below that block's share and above a single minor member's."""
        import derive_indexes as di

        index = next(i for i in di.INDEXES if i.key == "vision_index")
        weights = dict(index.contributing)
        total = sum(weights.values())
        self.assertGreater(weights["mmmu_pro"] / total, di.evidence_bar(index))
        self.assertGreater(weights["osworld_verified"] / total, di.evidence_bar(index))
        self.assertLess(weights["babyvision"] / total, di.evidence_bar(index))


class EditFlag(unittest.TestCase):
    def run_edit(self, doc: dict, *args: str) -> tuple[int, dict, str]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(HERE / "edit.py"), str(path), *args],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, cwd=HERE,
            )
            return proc.returncode, json.loads(path.read_text(encoding="utf-8")), proc.stderr

    def doc(self) -> dict:
        return {
            "benchmarks": {},
            "models": [{"name": "m", "params": "1B", "context": "8k", "scores": {}}],
        }

    def test_vision_and_pin(self) -> None:
        code, doc, err = self.run_edit(self.doc(), "-m", "m", "--vision", "yes", "--pin")
        self.assertEqual(code, 0, err)
        m = doc["models"][0]
        self.assertEqual((m["vision"], m["vision_source"]), (True, "pinned"))
        self.assertEqual(list(m)[:4], ["name", "params", "context", "vision"])

    def test_pin_needs_an_answer(self) -> None:
        code, _, err = self.run_edit(self.doc(), "-m", "m", "--vision", "null", "--pin")
        self.assertNotEqual(code, 0)
        self.assertIn("--pin needs", err)


if __name__ == "__main__":
    unittest.main()
