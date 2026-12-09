#!/usr/bin/env python3
"""llm-stats' per-benchmark boards: every one read is answered, and a bad
response costs one board, never the source. Run with ./test_llmstats_boards.py

Both halves come from the score-gap audit of 2026-12-04:

  * three boards were added (DeepSWE 1.1, LiveCodeBench v6, OSWorld-Verified).
    A board label that reaches the fetcher without an answer in
    llmstats-benchmark-name-mapping.json is queued as a question and its
    scores go nowhere until someone answers it, so the label and its answer
    have to land together -- and the answer has to name a real column.
  * one truncated per-model response (http.client.IncompleteRead, which is
    neither a URLError nor an OSError) escaped the "a failed request yields
    nothing" handlers and took the whole llm-stats fetch down with it: every
    llm-stats column then sat out the refresh.
"""

from __future__ import annotations

import http.client
import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import fetch_llmstats as ls

HERE = Path(__file__).resolve().parent
SENTINELS = {"__unmappable__"}


def _truncated(*_args, **_kwargs):
    raise http.client.IncompleteRead(b"{\"models\": [", 26583)


class TestEveryBoardIsAnswered(unittest.TestCase):
    def setUp(self) -> None:
        self.mapping = json.loads(
            (HERE / "llmstats-benchmark-name-mapping.json").read_text(encoding="utf-8")
        )
        self.columns = set(json.loads((HERE / "llm.json").read_text(encoding="utf-8"))["benchmarks"])

    def test_every_board_label_has_an_answer(self) -> None:
        missing = sorted(set(ls.BOARD_FIELDS) - set(self.mapping))
        self.assertEqual(missing, [], "board labels read but never answered")

    def test_every_answer_names_a_column_or_is_parked(self) -> None:
        for label, column in self.mapping.items():
            with self.subTest(label=label):
                self.assertTrue(
                    column in SENTINELS or column in self.columns,
                    f"{label!r} -> {column!r}, which llm.json has no column for",
                )

    def test_the_audit_boards_feed_the_columns_their_ids_name(self) -> None:
        expected = {
            "deepswe_1_1": ("deepswe-1.1", "deepswe_1_1"),
            "livecodebench_v6": ("livecodebench-v6", "livecodebench"),
            "osworld_verified": ("osworld-verified", "osworld_verified"),
            "zerobench_tools": ("zerobench", "zerobench_tools"),
            "babyvision": ("babyvision", "babyvision"),
            "babyvision_tools": ("babyvision", "babyvision_tools"),
            "charxiv_r_tools": ("charxiv-r", "charxiv_reasoning_tools"),
            "mathvision": ("mathvision", "mathvision"),
            "screenspot_pro": ("screenspot-pro", "screenspot_pro"),
            "simplevqa": ("simplevqa", "simplevqa"),
            "omnidocbench_1_5": ("omnidocbench-1.5", "omnidocbench_1_5"),
        }
        for label, (board, column) in expected.items():
            with self.subTest(label=label):
                self.assertEqual(ls.BOARD_FIELDS[label], board)
                self.assertEqual(self.mapping[label], column)

    def test_the_mixed_revision_deepswe_board_stays_unread(self) -> None:
        """The parent "deepswe" board files 1.0 and 1.1 runs side by side."""
        self.assertNotIn("deepswe", ls.BOARD_FIELDS.values())


class TestAuditBoardFilters(unittest.TestCase):
    def test_livecodebench_keeps_plain_and_no_tool_runs(self) -> None:
        for note in (None, "", "no tools", "Official Table 1; think-high; no tools; Pass@1",
                     "LiveCodeBench v6; average over 3 seeds"):
            with self.subTest(note=note):
                self.assertTrue(ls.board_row_kept("livecodebench_v6", note))

    def test_livecodebench_drops_tool_and_best_of_k_runs(self) -> None:
        for note in ("with tools", "w/ tools, python sandbox", "pass@5", "Pass@16 over seeds"):
            with self.subTest(note=note):
                self.assertFalse(ls.board_row_kept("livecodebench_v6", note))

    def test_osworld_verified_drops_a_stray_osworld_2_note(self) -> None:
        self.assertTrue(ls.board_row_kept("osworld_verified", "OSWorld-Verified; xhigh"))
        self.assertFalse(ls.board_row_kept("osworld_verified", "OSWorld 2.0 partial score"))
        self.assertFalse(ls.board_row_kept("osworld_verified", "OSWorld-2 strict"))

    def test_deepswe_1_1_takes_every_row(self) -> None:
        """The column is the best configuration, so harness notes do not decide."""
        for note in (None, "Claude Code harness", "Best of Claude Code and mini-SWE-agent"):
            with self.subTest(note=note):
                self.assertTrue(ls.board_row_kept("deepswe_1_1", note))


class TestZeroBenchToolsBoard(unittest.TestCase):
    """ZeroBench's llm-stats board mixes four runs; the column is one of them."""

    def test_keeps_pass5_with_tools_notes(self) -> None:
        for note in (
            "Pass@5; ZeroBench-main with tools. Self-reported on Hugging Face model card",
            "Main split with Python; pass@5; 5 runs",
            "Thinking mode, with Python, pass@5",
            "ZeroBench-main (with tools, pass@5)",
        ):
            with self.subTest(note=note):
                self.assertTrue(ls.board_row_kept("zerobench_tools", note))

    def test_drops_pass1_no_tools_and_unstated_budget(self) -> None:
        for note in (
            None,
            "",
            "Official Table 2; think-high; Pass@1",   # pass@1, no tools
            "Main split; pass@5; 5 runs",              # pass@5, no tools
            "HF model card; xhigh. ZeroBench (w/ tools) 50.0.",  # tools, no budget
        ):
            with self.subTest(note=note):
                self.assertFalse(ls.board_row_kept("zerobench_tools", note))

    def test_a_percentage_scale_row_is_read_through_normalized_score(self) -> None:
        rows = {"models": [
            {"model_id": "a", "score": 45.8, "normalized_score": 0.458,
             "analysis_method": "with tools, pass@5"},
            {"model_id": "b", "score": 0.51, "normalized_score": 0.51,
             "analysis_method": "Pass@5; with tools"},
        ]}
        with mock.patch.object(ls, "fetch_json", return_value=rows):
            self.assertEqual(
                ls.board_scores("zerobench", label="zerobench_tools"), {"a": 0.458, "b": 0.51}
            )


class TestVisionToolSplit(unittest.TestCase):
    """The vision boards file plain and tool-assisted runs side by side; every
    pair of columns splits them by one shared reading of the note. The notes
    below are the boards' own (2026-12-07)."""

    TOOL_NOTES = (
        "With Python; average of 4 runs; Max reasoning effort",
        "With tools. Self-reported on Hugging Face model card",
        "BabyVision (w/ tools); Claude Code 2.1.285 harness",
        "Pass@1; with tools; Claude Code harness",
        "With code interpreter",
        "w/ python",
        "With CI (highest reported variant)",
        "Thinking mode, with Python (cropping tool)",
        "CharXiv Reasoning w/ Tools; temp=1.0 top_p=0.95",
        "CharXiv Reasoning (1,000 validation questions). With Python tools: 88.3%. Without",
        "GUI grounding. Adaptive thinking at max effort with Python tools: 87.9%. Without tools: 82.3%.",
        "With search",
    )
    PLAIN_NOTES = (
        None,
        "",
        "Official Table 2; think-high; Pass@1",
        "ScreenSpot Pro (no tools). Official GPT-6 Astra launch table.",
        "ScreenSpot Pro original (without Python). Vendor model card (original/with Python 76.5/87.7).",
        "Charxiv RQ original (without Python). Vendor model card (original/with Python 85.6/89.1).",
        "Vendor model card; Inkling effort=0.99; reasoning questions without Python.",
        "No tools unless specified",
        "temp=1.0 top_p=0.95; 164K context; shorter side >=1.5K px",
    )

    def test_tool_columns_keep_only_tool_runs(self) -> None:
        for label in ("babyvision_tools", "charxiv_r_tools"):
            for note in self.TOOL_NOTES:
                with self.subTest(label=label, note=note):
                    self.assertTrue(ls.board_row_kept(label, note))
            for note in self.PLAIN_NOTES:
                with self.subTest(label=label, note=note):
                    self.assertFalse(ls.board_row_kept(label, note))

    def test_plain_columns_drop_tool_runs(self) -> None:
        for label in ("babyvision", "mathvision", "screenspot_pro", "simplevqa"):
            for note in self.TOOL_NOTES:
                with self.subTest(label=label, note=note):
                    self.assertFalse(ls.board_row_kept(label, note))
            for note in self.PLAIN_NOTES:
                with self.subTest(label=label, note=note):
                    self.assertTrue(ls.board_row_kept(label, note))

    def test_omnidocbench_drops_edit_distance_and_other_releases(self) -> None:
        for note in (
            "Model Card Table 8; OmniDocBench 1.5 overall edit distance.",
            "OmniDocBench. Average normalized edit distance 0.109 (inverted to 1-0.109=0.891 for score).",
            "OmniDocBench document parsing average error rate 0.125 inverted to normalized score 0.875",
            "Average edit distance",
            "OmniDocBench v1.6 overall",
        ):
            with self.subTest(note=note):
                self.assertFalse(ls.board_row_kept("omnidocbench_1_5", note))
        for note in (None, "", "Image", "High reasoning."):
            with self.subTest(note=note):
                self.assertTrue(ls.board_row_kept("omnidocbench_1_5", note))


class TestTruncatedResponses(unittest.TestCase):
    def test_a_truncated_board_is_an_empty_board(self) -> None:
        with mock.patch.object(ls, "fetch_json", side_effect=_truncated), \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ls.board_entries("deepswe-1.1"), [])
        self.assertIn("board deepswe-1.1: fetch failed", err.getvalue())

    def test_a_truncated_model_page_is_an_empty_detail(self) -> None:
        with mock.patch.object(ls, "fetch_json", side_effect=_truncated), \
                redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ls._benchmark_entries("qwen4-35b-a3b"), {})
        self.assertIn("qwen4-35b-a3b: detail fetch failed", err.getvalue())

    def test_one_truncated_board_does_not_cost_the_others(self) -> None:
        """The board loop in get_scores() reads each board once; a failure on
        one must leave the rest of the run's rows intact."""
        rows = {"models": [{"model_id": "m", "score": 0.5, "analysis_method": None}]}

        def fetch(url: str, timeout: int = 60):
            if "deepswe-1.1" in url:
                _truncated()
            return rows

        with mock.patch.object(ls, "fetch_json", side_effect=fetch), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(ls.board_scores("deepswe-1.1", label="deepswe_1_1"), {})
            self.assertEqual(ls.board_scores("osworld-verified", label="osworld_verified"), {"m": 0.5})


if __name__ == "__main__":
    unittest.main()
