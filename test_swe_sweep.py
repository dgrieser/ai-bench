#!/usr/bin/env python3
"""Tests for the SWE-sweep leaderboard reader. Run with ./test_swe_sweep.py

Three things carry the weight here.

``test_the_score_is_read_from_data_val``: the board prints one decimal and the
open-weight field sits between 0.5% and 1.7%, where one decimal calls 29 bugs
and 27 bugs a tie. The cell's data-val carries the same quantity unrounded, and
that is what is stored -- but only while it agrees with the print
(``test_a_print_that_disagrees_with_data_val_is_refused``).

``test_the_provider_is_not_part_of_the_name``: the model cell prints the
provider under the name, and a reader that kept it would map "Astra 6 OpenAI"
-- a name no mapping file would ever hold -- and silently drop every row.

``test_a_moved_leaderboard_is_refused``: the table is picked by its class, so a
layout change raises instead of silently reading the first table on the page.
"""

from __future__ import annotations

import unittest
from unittest import mock

import fetch_swe_sweep as sw


def row(
    rank: int,
    model: str,
    fraction: float | None,
    printed: str,
    provider: str = "Example",
    href: str = "/model/x/",
) -> str:
    val = "" if fraction is None else f' data-val="{fraction}"'
    return f"""
    <tr data-row class="clickable-row" data-href="{href}" data-provider="{provider}">
      <td class="col-rank rank-{rank}" data-val="{rank}">{rank}</td>
      <td class="col-logo"><img src="/static/images/x.svg" alt="{provider}" class="org-logo"></td>
      <td data-val="{model}"><span class="model-name">{model}</span><span class="model-provider">{provider}</span></td>
      <td class="col-agent muted" data-val="mini-SWE-agent">mini-SWE-agent</td>
      <td class="col-num resolved-highlight"{val}>{printed}</td>
      <td class="col-num col-cost" data-summary-column data-val="100">$100</td>
      <td class="col-num col-cost detail-column" data-detail-column data-val="1" hidden>$1.00</td>
      <td class="col-num col-calls detail-column" data-detail-column data-val="n/a" hidden>n/a</td>
      <td class="col-num detail-column" data-detail-column data-val="n/a" hidden>n/a</td>
    </tr>"""


HEADER = """
  <thead><tr>
    <th class="col-rank">Rank</th><th class="col-logo"></th><th data-sort="str">Model</th><th class="col-agent">Agent</th>
    <th class="col-num col-resolved-header" data-sort="num"><span class="th-full">Bugs resolved</span><span class="th-mobile">Score</span></th>
    <th class="col-num col-secondary" data-summary-column data-sort="num"><span class="th-full">Total USD</span><span class="th-mobile">USD</span></th>
    <th class="col-num detail-column" data-detail-column data-sort="num" hidden>USD / repo</th>
    <th class="col-num detail-column" data-detail-column data-sort="num" hidden>Turns / repo</th>
    <th class="col-num detail-column" data-detail-column data-sort="num" hidden>Tokens / repo</th>
  </tr></thead>"""


def page(
    rows: str,
    note: str = "100 repositories &middot; 4.1k bugs &middot; Updated November 2, 2026",
    cls: str = "lb-table",
) -> str:
    return f"""<html><body>
      <span class="section-note">{note}</span>
      <table id="leaderboardTable" class="{cls}" data-leaderboard-table>{HEADER}<tbody>{rows}</tbody></table>
    </body></html>"""


def pct(bugs: int) -> str:
    return f'{round(bugs / sw.TOTAL_BUGS * 100, 1)}<span class="pct">%</span>'


def stub(body: str):
    return mock.patch.object(sw, "fetch_html", return_value=body)


class TestParsing(unittest.TestCase):
    def test_the_score_is_read_from_data_val(self) -> None:
        body = page(
            row(1, "GLM 5.3 Flash (max)", 29 / 4068, pct(29))
            + row(2, "MiniMax M3.1 Flash (max)", 27 / 4068, pct(27))
        )
        with stub(body):
            entries = sw.get_scores()
        # Both print "0.7%"; data-val keeps them apart.
        self.assertEqual([e["score"] for e in entries], [0.7129, 0.6637])
        self.assertEqual([e["bugs"] for e in entries], [29, 27])

    def test_a_print_that_disagrees_with_data_val_is_refused(self) -> None:
        body = page(row(1, "A", 0.0892, '3.6<span class="pct">%</span>'))
        with stub(body), self.assertRaises(ValueError):
            sw.get_scores()

    def test_a_cell_without_data_val_falls_back_to_the_print(self) -> None:
        with stub(page(row(1, "A", None, '4.7<span class="pct">%</span>'))):
            self.assertEqual(sw.get_scores()[0]["score"], 4.7)

    def test_the_provider_is_not_part_of_the_name(self) -> None:
        with stub(page(row(1, "Astra 6", 363 / 4068, pct(363), provider="OpenAI"))):
            entry = sw.get_scores()[0]
        self.assertEqual(entry["model"], "Astra 6")
        self.assertEqual(entry["provider"], "OpenAI")

    def test_the_mobile_label_is_not_read_as_the_column_name(self) -> None:
        rows = sw.parse_rows(sw.select_leaderboard_table(page(row(1, "A", 0.01, pct(41)))))
        self.assertIn("bugs resolved", rows[0])
        self.assertIn("total usd", rows[0])

    def test_a_moved_leaderboard_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            sw.select_leaderboard_table(page(row(1, "A", 0.01, pct(41)), cls="other-table"))

    def test_a_renamed_score_column_is_refused(self) -> None:
        body = page(row(1, "A", 0.01, pct(41))).replace(">Bugs resolved<", ">Renamed<", 1)
        with self.assertRaises(ValueError) as caught:
            sw.parse_rows(sw.select_leaderboard_table(body))
        self.assertIn("bugs resolved", str(caught.exception))

    def test_a_zero_is_a_score_not_a_gap(self) -> None:
        with stub(page(row(1, "A", 0.01, pct(41)) + row(2, "B", 0.0, '0.0<span class="pct">%</span>'))):
            entries = sw.get_scores()
        self.assertEqual([e["model"] for e in entries], ["A", "B"])
        self.assertEqual(entries[1]["score"], 0.0)

    def test_the_effort_is_split_off_into_the_base_model(self) -> None:
        # The mapping is keyed by base_model, so every effort of a model needs
        # one answer; the published label stays on the row as it was printed.
        body = page(
            row(1, "Luna 5.6 (xhigh)", 103 / 4068, pct(103), href="/model/luna-5-6-xhigh/")
            + row(2, "Luna 5.6", 21 / 4068, pct(21), href="/model/luna-5-6/")
        )
        with stub(body):
            entries = sw.get_scores()
        self.assertEqual([e["model"] for e in entries], ["Luna 5.6 (xhigh)", "Luna 5.6"])
        self.assertEqual([e["base_model"] for e in entries], ["Luna 5.6", "Luna 5.6"])
        self.assertEqual([e["effort"] for e in entries], ["xhigh", None])

    def test_an_unlabelled_max_run_is_read_off_its_page_address(self) -> None:
        # "Astra 6" and "Fable 5.1" print no effort, but their pages are
        # /model/astra-max/ and /model/fable-max/.
        with stub(page(row(1, "Astra 6", 363 / 4068, pct(363), href="/model/astra-max/"))):
            entry = sw.get_scores()[0]
        self.assertEqual((entry["base_model"], entry["effort"]), ("Astra 6", "max"))
        self.assertEqual(entry["effort_rank"], sw.effort_rank("max"))

    def test_a_bare_label_is_the_default_and_ranks_lowest(self) -> None:
        self.assertEqual(sw.effort_of("Kimi K3", "/model/kimi-k3/"), None)
        self.assertEqual(sw.effort_rank(None), 0)
        ranks = [sw.effort_rank(e) for e in sw.EFFORT_ORDER]
        self.assertEqual(ranks, sorted(ranks))
        self.assertGreater(min(ranks), sw.effort_rank(None))

    def test_a_version_in_the_slug_is_not_an_effort(self) -> None:
        # "/model/glm-5-3/" ends in a number, not an effort word.
        self.assertIsNone(sw.effort_of("GLM 5.3", "/model/glm-5-3/"))

    def test_an_unknown_parenthetical_stays_in_the_name(self) -> None:
        self.assertEqual(sw.split_effort("DeepSeek R1 (0528)"), ("DeepSeek R1 (0528)", None))
        self.assertEqual(sw.split_effort("GLM 5.3 (Max)"), ("GLM 5.3", "max"))

    def test_rank_page_and_board_note_are_read(self) -> None:
        with stub(page(row(3, "A", 0.01, pct(41), href="/model/a-max/"))):
            entry = sw.get_scores()[0]
        self.assertEqual(entry["rank"], 3)
        self.assertEqual(entry["page"], "https://swesweep.com/model/a-max/")
        self.assertEqual(entry["updated"], "November 2, 2026")
        self.assertEqual(entry["repositories"], 100)
        self.assertEqual(entry["agent"], "mini-SWE-agent")

    def test_a_missing_board_note_is_not_fatal(self) -> None:
        with stub(page(row(1, "A", 0.01, pct(41)), note="")):
            entry = sw.get_scores()[0]
        self.assertIsNone(entry["updated"])
        self.assertIsNone(entry["repositories"])

    def test_an_empty_board_is_refused(self) -> None:
        with stub(page("")), self.assertRaises(Exception):
            sw.get_scores()


class TestHighestEffortWins(unittest.TestCase):
    """update.fetch_swe_sweep_data keeps a model's highest-effort run."""

    def ingest(self, rows: list[dict]) -> dict:
        import json
        import tempfile
        from pathlib import Path

        import update

        with tempfile.TemporaryDirectory() as tmp:
            mapping = Path(tmp) / "mapping.json"
            mapping.write_text(json.dumps({"GLM 5.3": "glm-5-3", "Luna 5.6": "gpt-5-6-luna"}))
            proc = mock.Mock(returncode=0, stdout=json.dumps(rows), stderr="")
            with mock.patch.object(update, "run_fetch", return_value=proc):
                return update.fetch_swe_sweep_data(Path("fetch_swe_sweep.py"), mapping)

    @staticmethod
    def board_row(model: str, score: float, href: str = "/model/x/") -> dict:
        base, _ = sw.split_effort(model)
        effort = sw.effort_of(model, href)
        return {
            "model": model, "base_model": base, "effort": effort,
            "effort_rank": sw.effort_rank(effort), "score": score,
        }

    def test_max_is_kept_even_where_a_lower_effort_scored_higher(self) -> None:
        # GLM 5.3 on the board: 1.01% at high, 0.93% at max.
        rows = [self.board_row("GLM 5.3 (high)", 1.0079), self.board_row("GLM 5.3 (max)", 0.9341)]
        for order in (rows, list(reversed(rows))):
            with self.subTest(first=order[0]["model"]):
                self.assertEqual(self.ingest(order)["glm-5-3"]["model"], "GLM 5.3 (max)")

    def test_the_bare_default_loses_to_any_named_effort(self) -> None:
        rows = [
            self.board_row("Luna 5.6", 0.52, "/model/luna-5-6/"),
            self.board_row("Luna 5.6 (high)", 1.40),
            self.board_row("Luna 5.6 (xhigh)", 2.53),
        ]
        for order in (rows, list(reversed(rows))):
            with self.subTest(first=order[0]["model"]):
                self.assertEqual(self.ingest(order)["gpt-5-6-luna"]["model"], "Luna 5.6 (xhigh)")

    def test_a_model_run_at_its_default_only_keeps_that_run(self) -> None:
        by_slug = self.ingest([self.board_row("Luna 5.6", 0.52, "/model/luna-5-6/")])
        self.assertEqual(by_slug["gpt-5-6-luna"]["score"], 0.52)

    def test_the_mapping_file_is_keyed_by_model_not_by_run(self) -> None:
        import json
        from pathlib import Path

        mapping = json.loads(
            Path(__file__).with_name("model-name-mapping-swe-sweep-to-artificialanalysis.json")
            .read_text(encoding="utf-8")
        )
        with_effort = [k for k in mapping if sw.split_effort(k)[1] is not None]
        self.assertEqual(with_effort, [], "map the base name; the effort is chosen by the ingest")


class TestSourceIdentity(unittest.TestCase):
    def test_the_leaderboard_is_the_single_agent_board(self) -> None:
        self.assertEqual(sw.LEADERBOARD_URL, "https://swesweep.com/")
        self.assertNotIn("multi-agent", sw.LEADERBOARD_URL)

    def test_the_board_ranks_as_the_benchmarks_own_leaderboard(self) -> None:
        from _precedence import RANK_BENCHMARK_SITE, SWE_SWEEP_SOURCE_URL, source_rank

        self.assertEqual(source_rank(SWE_SWEEP_SOURCE_URL), RANK_BENCHMARK_SITE)

    def test_the_column_is_in_the_coding_index_at_its_editorial_weight(self) -> None:
        # 0.8 is an editorial weight (README, "SWE-sweep enters at 0.8"), so a
        # change to it should be a deliberate edit here too. The index's
        # description in llm.json restates the weight list and has to agree.
        import json
        from pathlib import Path

        import derive_indexes

        doc = json.loads(Path(__file__).with_name("llm.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["benchmarks"]["swe_sweep"].get("decimals"), 2)
        weights = {
            index.key: dict(index.contributing) for index in derive_indexes.INDEXES
        }
        self.assertEqual(weights["coding_index"].get("swe_sweep"), 0.8)
        others = [key for key, members in weights.items() if key != "coding_index" and "swe_sweep" in members]
        self.assertEqual(others, [])
        self.assertIn("SWE-sweep (0.8)", doc["benchmarks"]["coding_index"]["description"])

    def test_hugging_face_self_reports_are_not_mapped_onto_the_column(self) -> None:
        # Model cards report SWE-sweep on another harness and scale (the
        # DeepSeek-V4.1-Flash-1214 card gives Claude Opus 5.5 10.1 where the
        # board has 3.6), so the label must never fill this column.
        import json
        from pathlib import Path

        mapping = json.loads(
            Path(__file__).with_name("huggingface-benchmark-name-mapping.json").read_text(encoding="utf-8")
        )
        self.assertNotIn("swe_sweep", mapping.values())
        self.assertEqual(mapping.get("SWE-sweep"), "__unmappable__")


if __name__ == "__main__":
    unittest.main()
