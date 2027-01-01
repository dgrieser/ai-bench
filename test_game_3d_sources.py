#!/usr/bin/env python3
"""Tests for the readers behind the Game & 3D index. Run with ./test_game_3d_sources.py

Six boards, each with its own way of going wrong without failing:

* Design Arena is read off OpenRouter's catalogue, where a renamed category would
  read as every model having lost its score.
* MineBench and the LLM 3D Worlds Arena list an entry from its first votes.
* GameAtlas publishes four unnamed numbers per model and marks unfinished runs.
* The Worlds Arena ranks a model twice, once per builder.
* BlenderWorld and Hy3DUniverse publish parts that must add up to the score.

AA-3D is read by artificialanalysis.py and tested in test_artificialanalysis_api.py;
GameDevBench has test_gamedevbench.py. That the boards still serve what is
described here is checked live in test_versions_boards.py.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fetch_blenderworld as bw
import fetch_design_arena as da
import fetch_gameatlas as ga
import fetch_hy3duniverse as hy
import fetch_minebench as mb
import fetch_worlds_arena as wa

ROOT = Path(__file__).resolve().parent


def quiet(func, *args):
    with contextlib.redirect_stderr(io.StringIO()):
        return func(*args)


class TestDesignArena(unittest.TestCase):
    def catalogue(self, *models: tuple[str, dict[str, float]]) -> dict:
        """(model id, {column: rating}) -> the catalogue's JSON."""
        return {"data": [
            {"id": model_id, "benchmarks": {"design_arena": [
                {"arena": da.CATEGORIES[key][0], "category": da.CATEGORIES[key][1],
                 "elo": elo, "win_rate": 50.0, "rank": 1}
                for key, elo in ratings.items()
            ]}}
            for model_id, ratings in models
        ]}

    def every(self, elo: float) -> dict[str, float]:
        return dict.fromkeys(da.CATEGORIES, elo)

    def test_each_category_lands_in_its_own_column(self) -> None:
        ratings = {key: 1000.0 + n for n, key in enumerate(da.CATEGORIES)}
        rows = da.parse_catalogue(self.catalogue(("x/a", ratings)))
        self.assertEqual({row["key"]: row["score"] for row in rows}, ratings)
        self.assertEqual({row["source"] for row in rows}, {"https://openrouter.ai/x/a"})

    def test_a_category_that_is_not_read_is_ignored(self) -> None:
        payload = self.catalogue(("x/a", self.every(1200.0)))
        payload["data"][0]["benchmarks"]["design_arena"].append(
            {"arena": "models", "category": "svg", "elo": 1500.0}
        )
        self.assertEqual(len(da.parse_catalogue(payload)), len(da.CATEGORIES))

    def test_the_priced_variants_of_a_model_are_not_read(self) -> None:
        rows = da.parse_catalogue(
            self.catalogue(("x/a:free", self.every(1300.0)), ("x/a", self.every(1200.0)))
        )
        self.assertEqual({(row["model"], row["score"]) for row in rows}, {("x/a", 1200)})

    def test_a_category_nobody_is_rated_in_is_refused(self) -> None:
        ratings = self.every(1200.0)
        del ratings["design_arena_godot"]
        with self.assertRaises(Exception) as caught:
            da.parse_catalogue(self.catalogue(("x/a", ratings)))
        self.assertIn("godotgamedev", str(caught.exception))

    def test_a_win_rate_in_the_rating_field_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            da.parse_catalogue(self.catalogue(("x/a", self.every(61.3))))

    def test_it_is_read_from_openrouter_and_never_from_the_site(self) -> None:
        # Design Arena's terms rule out automated reading of its own pages.
        self.assertTrue(da.MODELS_API_URL.startswith("https://openrouter.ai/"))
        source = (ROOT / "fetch_design_arena.py").read_text(encoding="utf-8")
        self.assertNotIn("https://www.designarena.ai", source.split('"""', 2)[2])

    def test_it_ranks_with_openrouters_endpoint_runs_as_second_hand(self) -> None:
        from _precedence import RANK_CURATED, RANK_ENDPOINT_RUN, source_rank

        rank = source_rank("https://openrouter.ai/x/a")
        self.assertEqual(rank, RANK_ENDPOINT_RUN)
        self.assertGreaterEqual(rank, RANK_CURATED)


class TestMineBench(unittest.TestCase):
    def page(self, *models: dict) -> str:
        flight = 'a:{"x":1,"initialData":' + json.dumps({"models": list(models)}) + "}"
        return f"<script>self.__next_f.push([1,{json.dumps(flight)}])</script>"

    def entry(self, name: str = "Kimi K3", **fields) -> dict:
        return {"displayName": name, "eloRating": 1645.6, "ci95": 14, "winCount": 600,
                "lossCount": 300, "drawCount": 10, "coveredPrompts": 15, "activePrompts": 15,
                "rank": 3, **fields}

    def read(self, *models: dict) -> list[dict]:
        return quiet(mb.parse_rows, self.page(*models))

    def test_a_row_is_read_whole(self) -> None:
        self.assertEqual(self.read(self.entry()), [
            {"model": "Kimi K3", "score": 1646, "interval": 14, "votes": 910, "prompts": 15, "rank": 3}
        ])

    def test_an_entry_needs_its_votes_and_every_prompt(self) -> None:
        names = [row["model"] for row in self.read(
            self.entry("settled"), self.entry("new", winCount=10, lossCount=5),
            self.entry("partial", coveredPrompts=9),
        )]
        self.assertEqual(names, ["settled"])

    def test_a_rating_off_the_scale_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.read(self.entry(eloRating=-3.0))

    def test_a_page_without_the_board_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            mb.parse_rows("<html></html>")

    def test_gpt_pro_mode_is_not_filed_under_the_plain_model(self) -> None:
        # The board names the API's pro mode in the label; it is another
        # configuration and llm.json has no row for it.
        from _minebench_mapping import load_minebench_to_slug_mapping

        pro = {name: slug for name, slug in load_minebench_to_slug_mapping().items()
               if name.startswith("GPT") and "Pro" in name}
        self.assertEqual(pro, {})


class TestGameAtlas(unittest.TestCase):
    def script(self, *entries: dict) -> str:
        return f"var x=1;window.GAMEATLAS_LEADERBOARD = {json.dumps(list(entries))};render();"

    def entry(self, name: str = "a", final: float = 60.4, **fields) -> dict:
        return {"name": name, "metrics": [final, 1.0, 55.1, 2.0], "complete": True,
                "sourceRuns": ["r1", "r2"], **fields}

    def read(self, *entries: dict) -> list[dict]:
        return quiet(ga.parse_board, self.script(*entries), "script.js")

    def test_final_is_the_score_and_first_is_kept_beside_it(self) -> None:
        self.assertEqual(self.read(self.entry()), [
            {"model": "a", "score": 60.4, "first": 55.1, "runs": 2, "rank": 1}
        ])

    def test_a_run_in_progress_is_left_out(self) -> None:
        rows = self.read(self.entry("done", 40.0), self.entry("running", 70.0, complete=False))
        self.assertEqual([(row["model"], row["rank"]) for row in rows], [("done", 1)])

    def test_the_script_is_looked_up_in_the_page(self) -> None:
        page = '<script defer src="gameatlas-0a1b2c.js"></script>'
        self.assertEqual(ga.script_url(page), ga.LEADERBOARD_URL + "gameatlas-0a1b2c.js")
        with self.assertRaises(ValueError):
            ga.script_url('<script src="app.js"></script>')

    def test_the_tables_own_code_says_which_number_is_final(self) -> None:
        code = "'<td class=\"final-number\">' + scoreNumber(r.metrics[%d])"
        self.assertTrue(ga.is_final_first(code % 0))
        self.assertFalse(ga.is_final_first(code % 2))

    def test_the_task_count_is_read_from_the_text(self) -> None:
        self.assertEqual(ga.task_count("<p>averages per <b>91</b>-task run</p>".replace("<b>91</b>", "91")), 91)
        self.assertIsNone(ga.task_count("<p>nothing</p>"))


class TestBlenderWorld(unittest.TestCase):
    def read(self, **fields) -> list[dict]:
        entry = {"name": "Kimi-K3", "score": 47.7, "rubric": 60.0, "dimension": 35.4,
                 "text": 50.1, "mm": 46.4, "rank": 5, **fields}
        script = f"window.BLENDERWORLD = {json.dumps({'tasks': 223, 'models': [entry]})};"
        return bw.parse_rows(bw.parse_data(script))

    def test_a_row_is_read_whole(self) -> None:
        self.assertEqual(self.read(), [
            {"model": "Kimi-K3", "score": 47.7, "text": 50.1, "multimodal": 46.4, "rank": 5, "tasks": 223}
        ])

    def test_a_score_that_is_not_the_mean_of_its_halves_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.read(score=60.0)

    def test_a_script_without_the_data_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            bw.parse_data("window.OTHER = {};")


class TestWorldsArena(unittest.TestCase):
    def entry(self, name: str, score: float = 1000.0, half: float = 30.0, **fields) -> dict:
        return {"name": name, "score": score, "confidence_95": [score - half, score + half],
                "votes": 900, "coverage": 49, **fields}

    def read(self, *entries: dict) -> list[dict]:
        return wa.settled(quiet(wa.parse_rows, {"rows": list(entries)}))

    def test_each_builder_is_its_own_column(self) -> None:
        rows = self.read(self.entry("GLM-5.3 + Blender", 701.0), self.entry("GLM-5.3 + three.js", 871.0))
        self.assertEqual(
            {(row["key"], row["model"], row["score"]) for row in rows},
            {("worlds_arena_blender", "GLM-5.3", 701.0), ("worlds_arena_threejs", "GLM-5.3", 871.0)},
        )

    def test_a_builder_without_a_column_is_skipped(self) -> None:
        self.assertEqual(self.read(self.entry("GLM-5.3 + Unity")), [])

    def test_an_entry_waits_until_its_interval_is_narrow_enough(self) -> None:
        half = wa.MAX_INTERVAL / 2
        rows = self.read(self.entry("new + Blender", half=half + 1), self.entry("settled + Blender", half=half))
        self.assertEqual([row["model"] for row in rows], ["settled"])

    def test_a_rating_off_the_scale_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.read(self.entry("a + Blender", 9000.0))

    def test_an_empty_column_is_refused(self) -> None:
        board = json.dumps({"rows": [self.entry("a + Blender")]})
        with mock.patch.object(wa, "fetch_text", return_value=board), self.assertRaises(Exception):
            quiet(wa.get_scores)

    def test_the_ingest_keeps_the_builders_apart(self) -> None:
        import update

        rows = self.read(self.entry("GLM-5.3 + Blender", 701.0), self.entry("GLM-5.3 + three.js", 871.0))
        with tempfile.TemporaryDirectory() as tmp:
            mapping = Path(tmp) / "mapping.json"
            mapping.write_text(json.dumps({"GLM-5.3": "glm-5-3"}))
            proc = mock.Mock(returncode=0, stdout=json.dumps(rows), stderr="")
            with mock.patch.object(update, "run_fetch", return_value=proc):
                by_key = update.fetch_worlds_arena_data(Path("fetch_worlds_arena.py"), mapping)
        self.assertEqual(
            {key: by_slug["glm-5-3"]["score"] for key, by_slug in by_key.items()},
            {"worlds_arena_blender": 701.0, "worlds_arena_threejs": 871.0},
        )


class TestHy3DUniverse(unittest.TestCase):
    TASKS = {"threejs": 20, "blender": 15, "ue": 10}

    def read(self, **fields) -> list[dict]:
        entry = {"rank": 6, "agent": "Kimi K3.1 Pro", "mean": 37.8, "threejs": 36.09,
                 "blender": 43.57, "ue": 32.58, "completed": 45, **fields}
        page = f'<script>const D={{"a":1,"board":{json.dumps({"agents": [entry], "tasks": self.TASKS}, separators=(",", ":"))}}}</script>'
        return quiet(hy.parse_rows, hy.parse_board(page))

    def test_a_row_is_read_whole(self) -> None:
        self.assertEqual(self.read(), [
            {"model": "Kimi K3.1 Pro", "score": 37.8, "threejs": 36.09, "blender": 43.57,
             "ue": 32.58, "rank": 6, "tasks": 45}
        ])

    def test_a_score_that_is_not_the_mean_over_the_tasks_is_refused(self) -> None:
        # The plain mean of the three environments, for instance.
        with self.assertRaises(ValueError):
            self.read(mean=37.41)

    def test_an_unfinished_run_is_left_out(self) -> None:
        self.assertEqual(self.read(completed=30), [])

    def test_a_page_without_the_board_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            hy.parse_board("<html></html>")


class TestTheIndex(unittest.TestCase):
    """What README, "Game & 3D Index", says about who can be ranked."""

    def setUp(self) -> None:
        import derive_indexes

        self.module = derive_indexes
        index = next(i for i in derive_indexes.INDEXES if i.key == "game_3d_index")
        self.weights = dict(index.contributing)
        self.total = sum(self.weights.values())

    def test_three_signals_rank_a_model_alone_and_nothing_else_does(self) -> None:
        pair = {"design_arena_gamedev", "design_arena_3d"}
        bar = self.module.MIN_SCORED_FRACTION * self.total
        self.assertGreaterEqual(sum(self.weights[key] for key in pair), bar)
        alone = {key for key, weight in self.weights.items() if weight >= bar}
        self.assertEqual(alone, {"aa_3d", "minebench"})

    def test_every_member_is_in_the_game_and_3d_category(self) -> None:
        benchmarks = json.loads((ROOT / "llm.json").read_text(encoding="utf-8"))["benchmarks"]
        category = {key for key, bench in benchmarks.items() if bench.get("category") == "Game & 3D"}
        self.assertEqual(category, set(self.weights))


if __name__ == "__main__":
    unittest.main()
