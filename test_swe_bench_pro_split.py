#!/usr/bin/env python3
"""SWE-bench Pro's public split has its own column; reports naming no split stay in swe_bench_pro."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import fetch_llmstats

HERE = Path(__file__).resolve().parent


class TestLlmStatsNotes(unittest.TestCase):
    def kept(self, note):
        return (fetch_llmstats.board_row_kept("swe_bench_pro", note),
                fetch_llmstats.board_row_kept("swe_bench_pro_public", note))

    def test_a_note_naming_the_public_split_goes_to_the_public_column(self):
        self.assertEqual(self.kept("SWE-Bench Pro (Public). Reasoning effort xhigh."), (False, True))
        self.assertEqual(self.kept("Public set, single attempt"), (False, True))

    def test_a_note_naming_no_split_stays_unrecorded(self):
        self.assertEqual(self.kept("OpenHands"), (True, False))
        self.assertEqual(self.kept(None), (True, False))

    def test_the_refined_set_is_neither(self):
        self.assertEqual(self.kept("Refined public set (problematic tasks corrected)"), (False, False))

    def test_a_v2_number_on_the_v1_board_is_neither(self):
        flint = ("Recursive Flint 1.1 official Hugging Face model card; temperature 1.0; "
                 "SWE-bench Pro v2 with mini-swe-agent; mean pass@1 over 5 attempts")
        self.assertEqual(self.kept(flint), (False, False))
        self.assertEqual(self.kept("SWE-Bench Pro V2 (public split)"), (False, False))

    def test_a_note_saying_v1_was_stored_and_v2_left_out_stays(self):
        nemotron = ("NVIDIA self-reported SWE Pro V1 on Hugging Face model card; only V1 is "
                    "stored here. SWE Pro V2 (95.3) omitted (no swe-bench-pro-v2 id).")
        self.assertEqual(self.kept(nemotron), (True, False))

    def test_another_products_version_is_not_the_benchmarks(self):
        self.assertEqual(self.kept("mini-swe-agent v2.4.6, temperature 1.0"), (True, False))

    def test_the_flat_field_is_not_read(self):
        self.assertIn("swe_bench_pro", fetch_llmstats.BOARD_FIELDS)


class TestMappings(unittest.TestCase):
    def test_the_dataset_id_is_the_public_split(self):
        mapping = json.loads((HERE / "huggingface-benchmark-name-mapping.json").read_text(encoding="utf-8"))
        self.assertEqual(mapping["ScaleAI/SWE-bench_Pro"], "swe_bench_pro_public")
        self.assertEqual(mapping["ScaleAI/SWE-bench_Pro (v2)"], "swe_bench_pro_2_0")
        self.assertEqual(mapping["SWEBench Pro (public)"], "swe_bench_pro_public")
        self.assertEqual(mapping["SWE-bench Pro"], "swe_bench_pro")

    def test_the_index_reads_the_public_split(self):
        import derive_indexes
        weighted = {key for index in derive_indexes.INDEXES for key, _ in index.contributing}
        self.assertIn("swe_bench_pro_public", weighted)
        self.assertNotIn("swe_bench_pro", weighted)
        self.assertEqual(derive_indexes.REVISION_FALLBACKS["swe_bench_pro_public"], "swe_bench_pro")


if __name__ == "__main__":
    unittest.main()
