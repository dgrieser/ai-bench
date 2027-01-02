#!/usr/bin/env python3
"""Tests for the GameDevBench leaderboard reader. Run with ./test_gamedevbench.py

Three things carry the weight here.

``test_a_name_outside_the_span_is_read_too``: the page wraps the model name in a
``gdb-model-name`` span on some rows and leaves it bare on others. A reader that
looked for the span dropped 8 of the 21 published rows, two of the four
open-weight models among them, without failing.

``test_both_effort_brackets_are_split_off``: efforts are printed as "(xhigh)"
and as "[high]". An effort left in the name is a model no mapping file holds.

``test_a_bar_that_disagrees_with_its_number_is_refused``: the bar's width is the
same pass rate as the printed score, so a mismatch means the board changed what
one of them carries.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fetch_gamedevbench as gd

ROOT = Path(__file__).resolve().parent


def row(
    rank: int,
    model: str,
    score: str,
    harness: str = "Codex",
    width: str | None = None,
    span: bool = True,
    new: bool = False,
) -> str:
    name = f'<span class="gdb-model-name">{model}</span>' if span else f"{model} "
    badge = '<span class="gdb-new-badge">New</span>' if new else ""
    width = score if width is None else width
    return f"""
    <div class="gdb-bar-row{' new' if new else ''}">
      <div class="gdb-bar-label">
        <span class="gdb-rank">{rank}</span><img class="logo" src="/x.svg" alt="openai">{name}<span class="harness">[{harness}]</span>{badge}
      </div>
      <div class="gdb-bar-track">
        <div class="gdb-bar-fill" style="width:{width}%;background:#10a37f;"></div>
        <div class="gdb-bar-err" style="left:48.4%;width:10.8%;"></div>
      </div>
      <div class="gdb-bar-score">{score}% <span class="ci">&plusmn;5.2</span></div>
    </div>"""


def page(rows: str, tasks: str = "333") -> str:
    return f"""<html><head><style>.gdb-bar-row{{display:grid}}</style></head><body>
      <h2 id="leaderboard">Leaderboard</h2><div class="gdb-chart">{rows}</div>
      <p>* <code>pass@1</code> (%) on all {tasks} tasks &mdash; best multimodal
      feedback configuration per model, in its best harness.</p></body></html>"""


def stub(body: str):
    return mock.patch.object(gd, "fetch_html", return_value=body)


class TestParsing(unittest.TestCase):
    def read(self, rows: str) -> list[dict]:
        with stub(page(rows)):
            return gd.get_scores()

    def test_a_row_is_read_whole(self) -> None:
        entry = self.read(row(1, "claude-opus-5.5 (xhigh)", "70.6", "Claude Code", new=True))[0]
        self.assertEqual(
            entry,
            {
                "model": "claude-opus-5.5 (xhigh)", "base_model": "claude-opus-5.5",
                "effort": "xhigh", "effort_rank": 6, "agent": "Claude Code",
                "score": 70.6, "interval": 5.2, "rank": 1, "tasks": 333,
            },
        )

    def test_a_name_outside_the_span_is_read_too(self) -> None:
        entries = self.read(
            row(10, "kimi-k3", "58.0", "Kimi Code")
            + row(19, "kimi-k2.5", "20.7", "OpenHands", span=False)
        )
        self.assertEqual([e["model"] for e in entries], ["kimi-k3", "kimi-k2.5"])
        self.assertEqual([e["rank"] for e in entries], [10, 19])

    def test_both_effort_brackets_are_split_off(self) -> None:
        entries = self.read(row(6, "gpt-5.6-sol (xhigh)", "63.7") + row(8, "muse-spark-1.2 [high]", "61.0"))
        self.assertEqual([e["base_model"] for e in entries], ["gpt-5.6-sol", "muse-spark-1.2"])
        self.assertEqual([e["effort"] for e in entries], ["xhigh", "high"])
        # The published label is still reported as it was printed.
        self.assertEqual(entries[1]["model"], "muse-spark-1.2 [high]")

    def test_a_bracket_that_is_no_effort_stays_in_the_name(self) -> None:
        entry = self.read(row(1, "some-model [0731]", "50.0"))[0]
        self.assertEqual((entry["base_model"], entry["effort"]), ("some-model [0731]", None))

    def test_a_bare_label_ranks_below_any_named_effort(self) -> None:
        bare, low = self.read(row(1, "a", "50.0") + row(2, "a (low)", "40.0"))
        self.assertLess(bare["effort_rank"], low["effort_rank"])

    def test_a_zero_is_a_score_not_a_gap(self) -> None:
        self.assertEqual(self.read(row(1, "a", "0.0"))[0]["score"], 0.0)

    def test_a_bar_that_disagrees_with_its_number_is_refused(self) -> None:
        # 69.97 drawn for a printed 70.0 is rounding; 41.1 is another quantity.
        self.assertEqual(self.read(row(2, "a", "70.0", width="69.97"))[0]["score"], 70.0)
        with self.assertRaises(ValueError):
            self.read(row(2, "a", "70.0", width="41.1"))

    def test_a_score_without_a_name_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.read(row(2, "", "70.0"))

    def test_a_moved_leaderboard_is_refused(self) -> None:
        with self.assertRaises(Exception):
            self.read(row(1, "a", "50.0").replace("gdb-bar-row", "other-row"))

    def test_the_footnote_names_the_task_count_and_the_metric(self) -> None:
        self.assertEqual(gd.task_count(page("")), 333)
        self.assertIsNone(gd.task_count(page("").replace("pass@1", "pass@3")))


class TestHighestEffortWins(unittest.TestCase):
    """update.fetch_gamedevbench_data keeps a model's highest-effort run."""

    def ingest(self, rows: list[dict]) -> dict:
        import update

        with tempfile.TemporaryDirectory() as tmp:
            mapping = Path(tmp) / "mapping.json"
            mapping.write_text(json.dumps({"gpt-5.6-sol": "gpt-5-6-sol"}))
            proc = mock.Mock(returncode=0, stdout=json.dumps(rows), stderr="")
            with mock.patch.object(update, "run_fetch", return_value=proc):
                return update.fetch_gamedevbench_data(Path("fetch_gamedevbench.py"), mapping)

    def test_the_highest_effort_is_kept_in_either_order(self) -> None:
        with stub(page(
            row(1, "gpt-5.6-sol (medium)", "66.0") + row(2, "gpt-5.6-sol", "65.0")
            + row(3, "gpt-5.6-sol (xhigh)", "63.7") + row(4, "gpt-5.6-sol (high)", "63.1")
        )):
            rows = gd.get_scores()
        for order in (rows, list(reversed(rows))):
            with self.subTest(first=order[0]["model"]):
                self.assertEqual(self.ingest(order)["gpt-5-6-sol"]["model"], "gpt-5.6-sol (xhigh)")

    def test_the_mapping_file_is_keyed_by_model_not_by_run(self) -> None:
        from _effort import split_effort
        from _gamedevbench_mapping import GAMEDEVBENCH_MAPPING

        mapping = json.loads(GAMEDEVBENCH_MAPPING.read_text(encoding="utf-8"))
        self.assertEqual(
            [k for k in mapping if split_effort(k)[1] is not None or k.endswith("]")], []
        )


class TestSourceIdentity(unittest.TestCase):
    def test_the_board_ranks_as_the_benchmarks_own_leaderboard(self) -> None:
        from _precedence import GAMEDEVBENCH_SOURCE_URL, RANK_BENCHMARK_SITE, source_rank

        self.assertEqual(source_rank(GAMEDEVBENCH_SOURCE_URL), RANK_BENCHMARK_SITE)

    def test_only_the_boards_page_is_ranked_not_its_host(self) -> None:
        # The host is the first author's own site and carries unrelated pages.
        from _precedence import RANK_BENCHMARK_SITE, source_rank

        self.assertNotEqual(source_rank("https://waynechi.com/blog/x"), RANK_BENCHMARK_SITE)

    def test_the_column_is_in_the_game_index_only(self) -> None:
        # README, "GameDevBench": too few models and mixed harnesses for Coding.
        import derive_indexes

        members = [i.key for i in derive_indexes.INDEXES if "gamedevbench" in dict(i.contributing)]
        self.assertEqual(members, ["game_3d_index"])

    def test_model_card_self_reports_are_not_mapped_onto_the_column(self) -> None:
        # Prime Intellect's INTELLECT-4 card gives 58.1 from its own harness,
        # which its report says scores above the benchmark's own baselines, on
        # "text-only tasks".
        mapping = json.loads(
            (ROOT / "huggingface-benchmark-name-mapping.json").read_text(encoding="utf-8")
        )
        self.assertNotIn("gamedevbench", mapping.values())
        self.assertEqual(mapping.get("GameDevBench"), "__unmappable__")


if __name__ == "__main__":
    unittest.main()
