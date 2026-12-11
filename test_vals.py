#!/usr/bin/env python3
"""Tests for the Vals AI leaderboard reader. Run with ./test_vals.py

Three things carry the weight here.

``test_a_renamed_slug_is_not_read_as_the_old_board``: Vals serves one board per
URL and its slugs have already moved once (``terminal-bench-2`` sits beside
``terminal-bench-2-1``). If ``/benchmarks/gpqa`` ever redirected to a successor,
a reader that trusted the URL would file the new board's numbers under the old
column and every model would appear to move at once, so the parser checks the
slug the payload reports against the slug it asked for.

``test_aime_is_read_at_the_2025_task``: Vals' AIME board pools the 2024 and 2025
exams into its "overall" task while llm.json keeps a column per exam year. The
task override is what stops the pooled number reaching ``aime_2025``.

``test_a_revised_board_is_not_read_as_the_pinned_revision``: the slug check above
only catches a revision that moved to a new URL. Vibe Code Bench was revised in
place once already, and its column is a revision column, so the version stamped
in the payload is checked against ``VERSIONS`` too. Its successor, v1.1.1, came
at a slug of its own (``vibe-code-v1-1-1``) and is pinned the same way.

``test_no_two_paths_map_to_one_model``: the mapping is keyed on Vals' own
``<provider>/<model>`` paths, and two of those can be two different models
whose names sit one character apart -- a thinking twin beside a non-thinking
one, a dated snapshot beside the release before it. update.py keeps the best
score across the paths that reach a slug, so folding two models onto one row
silently publishes the stronger one's number under both names. Issue #231 found
five such rows at once, so the mapping is held to one path per model here.

Every test that reaches ``get_scores`` runs with the board cache off:
``stub_page`` replaces ``fetch_html``, and a stubbed board written to
``~/.cache/ai-bench`` would be served to the next real refresh.
"""

from __future__ import annotations

import html
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

import _cache
import fetch_vals as fv
from _openness import SENTINELS


def cell(accuracy: float, provider: str = "Example", stderr: float = 1.5) -> dict:
    return {
        "accuracy": accuracy,
        "latency": 100.0,
        "stderr": stderr,
        "cost_per_test": 0.5,
        "temperature": None,
        "top_p": None,
        "max_output_tokens": None,
        "reasoning": None,
        "reasoning_effort": None,
        "verbosity": None,
        "compute_effort": None,
        "provider": provider,
        "harness": None,
    }


def encode(value):
    """Re-encode a plain value the way Astro serializes island props."""
    if isinstance(value, dict):
        return [0, {key: encode(item) for key, item in value.items()}]
    if isinstance(value, list):
        return [1, [encode(item) for item in value]]
    return [0, value]


def page(slug: str, tasks: dict, updated: str = "2026-09-01", **metadata) -> str:
    """A Vals benchmark page with the BenchmarkView island embedded."""
    board = {
        "metadata": {
            "benchmark": slug,
            "slug": slug,
            "version": "1",
            "updated": updated,
            "tasks": {name: name for name in tasks},
            "models": sorted({m for cells in tasks.values() for m in cells}),
            **metadata,
        },
        "tasks": tasks,
    }
    props = {"benchmarkView": encode({"default": board, **board})}
    attr = html.escape(json.dumps(props), quote=True)
    return (
        '<astro-island component-url="/_astro/GlobalToaster.DgiC_xH1.js" props="{}">'
        "</astro-island>"
        f'<astro-island component-url="/_astro/BenchmarkView.Bv3BoWAp.js"'
        f' props="{attr}" client="load"></astro-island>'
    )


def board_json(slug: str, tasks: dict, **metadata) -> str:
    """The plain-JSON board file a URL-only island points at."""
    return json.dumps(
        {
            "metadata": {
                "benchmark": slug,
                "slug": slug,
                "version": "1",
                "updated": "2026-09-01",
                "tasks": {name: name for name in tasks},
                **metadata,
            },
            "tasks": tasks,
        }
    )


def url_page(slug: str, view_url: str = "/_astro/benchmark_view_x.Ae8ni7h0.json") -> str:
    """A Vals page on the 2026-10 build: the island only names the board's file."""
    props = {
        "benchmarkViewUrl": [0, view_url],
        "benchmarkName": [0, slug],
        "showTitleBar": [0, True],
    }
    attr = html.escape(json.dumps(props), quote=True)
    return (
        f'<astro-island component-url="/_astro/BenchmarkView.Bv3BoWAp.js"'
        f' props="{attr}" client="load"></astro-island>'
    )


@contextmanager
def stub_page(body: str):
    """Serve `body` as every board's page, with the response cache off.

    The cache is keyed on the board URL and lives in the real cache directory,
    so a test board stored there would be handed to the next refresh as though
    Vals had published it.
    """
    with ExitStack() as stack:
        stack.enter_context(
            mock.patch.dict(os.environ, {fv.BOARD_CACHE_TTL_VAR: "0"})
        )
        stack.enter_context(mock.patch.object(fv, "fetch_html", return_value=body))
        yield


class TestDeserialize(unittest.TestCase):
    def test_round_trips_nested_values(self) -> None:
        value = {"a": [1, 2, {"b": "c"}], "d": None, "e": 1.5}
        self.assertEqual(fv.deserialize(encode(value)), value)

    def test_unknown_type_yields_its_raw_value(self) -> None:
        # A Date (type 3) appearing someday must not take the ingest down.
        self.assertEqual(fv.deserialize([3, "2026-09-01"]), "2026-09-01")

    def test_a_plain_value_passes_through(self) -> None:
        self.assertEqual(fv.deserialize("already decoded"), "already decoded")


class TestParseBoard(unittest.TestCase):
    def test_reads_the_requested_task(self) -> None:
        body = page(
            "gpqa",
            {
                "overall": {"zai/glm-5.3": cell(80.0)},
                "diamond_zero_shot_cot": {"zai/glm-5.3": cell(70.0)},
            },
        )
        metadata, cells = fv.parse_board(body, "gpqa")
        self.assertEqual(metadata["updated"], "2026-09-01")
        self.assertEqual(cells["zai/glm-5.3"]["accuracy"], 80.0)

    def test_a_renamed_slug_is_not_read_as_the_old_board(self) -> None:
        body = page("gpqa-2", {"overall": {"zai/glm-5.3": cell(80.0)}})
        with self.assertRaises(ValueError) as caught:
            fv.parse_board(body, "gpqa")
        self.assertIn("gpqa", str(caught.exception))

    def test_a_missing_task_is_refused(self) -> None:
        body = page("aime", {"overall": {"zai/glm-5.3": cell(80.0)}})
        with self.assertRaises(ValueError) as caught:
            fv.parse_board(body, "aime")
        self.assertIn("aime_2025", str(caught.exception))

    def test_a_page_without_the_island_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            fv.parse_board("<html><body>maintenance</body></html>", "gpqa")

    def test_a_revised_board_is_not_read_as_the_pinned_revision(self) -> None:
        body = page(
            "vibe-code-v1-1", {"overall": {"zai/glm-5.3": cell(80.0)}}, version="1.2"
        )
        with self.assertRaises(ValueError) as caught:
            fv.parse_board(body, "vibe-code-v1-1")
        message = str(caught.exception)
        self.assertIn("1.2", message)
        self.assertIn("vibe_code_bench_1_1", message)

    def test_the_pinned_revision_is_read(self) -> None:
        body = page(
            "vibe-code-v1-1", {"overall": {"zai/glm-5.3": cell(80.0)}}, version="1.1"
        )
        metadata, cells = fv.parse_board(body, "vibe-code-v1-1")
        self.assertEqual(metadata["version"], "1.1")
        self.assertEqual(cells["zai/glm-5.3"]["accuracy"], 80.0)

    def test_the_current_revision_is_read_into_its_own_column(self) -> None:
        # v1.1.1 superseded 1.1 at a slug of its own; the archived 1.1 page (now at
        # vibe-code-v1-1) is
        # still read, so the two must land in two columns.
        self.assertEqual(fv.BENCHMARKS["vibe-code-v1-1-1"], "vibe_code_bench_1_1_1")
        self.assertEqual(fv.BENCHMARKS["vibe-code-v1-1"], "vibe_code_bench_1_1")
        body = page(
            "vibe-code-v1-1-1", {"overall": {"anthropic/claude-fable-5-2": cell(83.52)}},
            version="1.1.1",
        )
        metadata, cells = fv.parse_board(body, "vibe-code-v1-1-1")
        self.assertEqual(metadata["version"], "1.1.1")
        self.assertEqual(cells["anthropic/claude-fable-5-2"]["accuracy"], 83.52)

    def test_a_regraded_current_revision_is_refused(self) -> None:
        body = page(
            "vibe-code-v1-1-1", {"overall": {"zai/glm-5.3": cell(66.27)}}, version="1.1.2"
        )
        with self.assertRaises(ValueError) as caught:
            fv.parse_board(body, "vibe-code-v1-1-1")
        self.assertIn("vibe_code_bench_1_1_1", str(caught.exception))

    def test_an_unpinned_board_is_not_version_checked(self) -> None:
        # Every board stamps a version; only the ones whose slug does not carry
        # one are pinned, so a bumped stamp elsewhere must not refuse the board.
        self.assertNotIn("gpqa", fv.VERSIONS)
        body = page("gpqa", {"overall": {"zai/glm-5.3": cell(80.0)}}, version="2")
        metadata, _ = fv.parse_board(body, "gpqa")
        self.assertEqual(metadata["version"], "2")


class TestBoardFile(unittest.TestCase):
    """Since 2026-10 the island points at the board instead of carrying it."""

    def test_the_board_is_read_from_the_file_the_island_names(self) -> None:
        board = board_json("swebench", {"overall": {"zai/glm-5.3": cell(72.0)}})
        with mock.patch.object(fv, "fetch_html", return_value=board) as fetch:
            metadata, cells = fv.parse_board(url_page("swebench"), "swebench")
        fetch.assert_called_once_with(
            "https://www.vals.ai/_astro/benchmark_view_x.Ae8ni7h0.json"
        )
        self.assertEqual(metadata["slug"], "swebench")
        self.assertEqual(cells["zai/glm-5.3"]["accuracy"], 72.0)

    def test_a_wrapped_file_is_read_too(self) -> None:
        inner = json.loads(board_json("gpqa", {"overall": {"zai/glm-5.3": cell(80.0)}}))
        with mock.patch.object(fv, "fetch_html", return_value=json.dumps({"default": inner})):
            _, cells = fv.parse_board(url_page("gpqa"), "gpqa")
        self.assertEqual(cells["zai/glm-5.3"]["accuracy"], 80.0)

    def test_the_file_is_held_to_the_same_checks(self) -> None:
        board = board_json("vibe-code-v1-1", {"overall": {"zai/glm-5.3": cell(80.0)}}, version="1.2")
        with mock.patch.object(fv, "fetch_html", return_value=board):
            with self.assertRaises(ValueError) as caught:
                fv.parse_board(url_page("vibe-code-v1-1"), "vibe-code-v1-1")
        self.assertIn("vibe_code_bench_1_1", str(caught.exception))

    def test_a_file_that_is_not_json_is_refused(self) -> None:
        with mock.patch.object(fv, "fetch_html", return_value="<html>gateway</html>"):
            with self.assertRaises(ValueError) as caught:
                fv.parse_board(url_page("gpqa"), "gpqa")
        self.assertIn("not JSON", str(caught.exception))

    def test_a_file_without_tasks_is_refused(self) -> None:
        with mock.patch.object(fv, "fetch_html", return_value='{"metadata": {}}'):
            with self.assertRaises(ValueError) as caught:
                fv.parse_board(url_page("gpqa"), "gpqa")
        self.assertIn("unexpected benchmarkView shape", str(caught.exception))


class TestGetScores(unittest.TestCase):
    def test_rows_carry_the_column_the_board_feeds(self) -> None:
        body = page(
            "gpqa",
            {"overall": {"zai/glm-5.3-flash": cell(86.01), "openai/gpt-5.5": cell(88.27)}},
        )
        with stub_page(body):
            rows = fv.get_scores(["gpqa"])
        self.assertEqual({r["key"] for r in rows}, {"gpqa_diamond"})
        by_model = {r["model"]: r for r in rows}
        self.assertEqual(by_model["zai/glm-5.3-flash"]["score"], 86.01)
        self.assertEqual(by_model["zai/glm-5.3-flash"]["label"], "glm-5.3-flash")
        self.assertEqual(by_model["zai/glm-5.3-flash"]["date"], "2026-09-01")
        # Rank is over the board, best first.
        self.assertEqual(by_model["openai/gpt-5.5"]["rank"], 1)
        self.assertEqual(by_model["zai/glm-5.3-flash"]["rank"], 2)

    def test_aime_is_read_at_the_2025_task(self) -> None:
        body = page(
            "aime",
            {
                # The pooled number, which must not reach aime_2025.
                "overall": {"zai/glm-5.3": cell(90.0)},
                "aime_2024": {"zai/glm-5.3": cell(95.0)},
                "aime_2025": {"zai/glm-5.3": cell(85.0)},
            },
        )
        with stub_page(body):
            rows = fv.get_scores(["aime"])
        self.assertEqual([(r["key"], r["task"], r["score"]) for r in rows],
                         [("aime_2025", "aime_2025", 85.0)])

    def test_a_cell_without_a_number_is_dropped(self) -> None:
        body = page(
            "gpqa",
            {
                "overall": {
                    "zai/glm-5.3": cell(86.0),
                    "openai/pending": {"accuracy": None, "provider": "OpenAI"},
                    "openai/flagged": {"accuracy": True, "provider": "OpenAI"},
                }
            },
        )
        with stub_page(body):
            rows = fv.get_scores(["gpqa"])
        self.assertEqual([r["model"] for r in rows], ["zai/glm-5.3"])


class TestBenchmarkTable(unittest.TestCase):
    def test_every_board_names_a_column_llm_json_tracks(self) -> None:
        path = Path(__file__).resolve().with_name("llm.json")
        doc = json.loads(path.read_text(encoding="utf-8"))
        for slug, key in fv.BENCHMARKS.items():
            with self.subTest(slug=slug):
                self.assertIn(key, doc["benchmarks"])

    def test_no_two_boards_feed_one_column(self) -> None:
        keys = list(fv.BENCHMARKS.values())
        self.assertEqual(len(keys), len(set(keys)))

    def test_task_overrides_name_a_board_that_is_ingested(self) -> None:
        self.assertLessEqual(set(fv.TASKS), set(fv.BENCHMARKS))

    def test_version_pins_name_a_board_that_is_ingested(self) -> None:
        self.assertLessEqual(set(fv.VERSIONS), set(fv.BENCHMARKS))

    def test_own_benchmarks_name_a_board_that_is_ingested(self) -> None:
        self.assertLessEqual(fv.VALS_OWN_BENCHMARKS, set(fv.BENCHMARKS))

    def test_archived_boards_name_a_board_that_is_ingested(self) -> None:
        self.assertLessEqual(fv.ARCHIVED, set(fv.BENCHMARKS))

    def test_a_versioned_column_names_the_revision_it_is_pinned_to(self) -> None:
        """vibe_code_bench_1_1 must not be fed by a board pinned to 1.2."""
        for slug, version in fv.VERSIONS.items():
            with self.subTest(slug=slug):
                suffix = version.replace(".", "_")
                self.assertTrue(
                    fv.BENCHMARKS[slug].endswith(f"_{suffix}"),
                    f"{fv.BENCHMARKS[slug]} is not the column for version {version}",
                )


class TestBoardCache(unittest.TestCase):
    """The cache exists to halve the request count, not to change an answer."""

    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self._original = _cache.CACHE_DIR
        _cache.CACHE_DIR = self._dir.name
        self.addCleanup(self._dir.cleanup)
        self.addCleanup(setattr, _cache, "CACHE_DIR", self._original)

    @contextmanager
    def _serving(self, body: str, ttl: str = "3600"):
        """`body` as every page, with the cache on, counting the fetches."""
        with mock.patch.dict(os.environ, {fv.BOARD_CACHE_TTL_VAR: ttl}):
            with mock.patch.object(
                fv, "fetch_html", return_value=body
            ) as fetch_html:
                yield fetch_html

    def test_the_second_read_of_a_board_does_not_fetch_it(self) -> None:
        body = page("gpqa", {"overall": {"zai/glm-5.3": cell(86.0)}})
        with self._serving(body) as fetch_html:
            first = fv.get_scores(["gpqa"])
            second = fv.get_scores(["gpqa"])
        self.assertEqual(fetch_html.call_count, 1)
        self.assertEqual(first, second)

    def test_a_changed_task_override_is_not_answered_from_the_old_crawl(self) -> None:
        # The task is part of the cache key, so pinning a board to another task
        # misses rather than re-reading the task the stored crawl carried.
        body = page(
            "gpqa",
            {
                "overall": {"zai/glm-5.3": cell(86.0)},
                "vision": {"zai/glm-5.3": cell(70.0)},
            },
        )
        with self._serving(body) as fetch_html:
            self.assertEqual(fv.get_scores(["gpqa"])[0]["score"], 86.0)
            with mock.patch.dict(fv.TASKS, {"gpqa": "vision"}):
                self.assertEqual(fv.get_scores(["gpqa"])[0]["score"], 70.0)
        self.assertEqual(fetch_html.call_count, 2)

    def test_a_tightened_version_pin_refuses_a_stored_board(self) -> None:
        # The pin is the guard against a board revised in place; a board that
        # passed it yesterday must not be waved through from the cache today.
        body = page("gpqa", {"overall": {"zai/glm-5.3": cell(86.0)}}, version="1")
        with self._serving(body) as fetch_html:
            fv.get_scores(["gpqa"])
            with mock.patch.dict(fv.VERSIONS, {"gpqa": "2"}):
                with self.assertRaises(ValueError) as caught:
                    fv.get_scores(["gpqa"])
        self.assertIn("revised in place", str(caught.exception))
        self.assertEqual(fetch_html.call_count, 1)


class TestMappingFolding(unittest.TestCase):
    """One Vals path per llm.json model, so no two models share a row.

    update.py keeps the best score across every path that reaches a slug, which
    is right for one model served by two providers and wrong for two models
    whose paths differ by a suffix. Nothing in the payload tells those apart, so
    the mapping carries the answer and this holds it to it. A model that really
    does arrive twice -- the same weights under two providers -- belongs in
    ALLOWED_DOUBLE below, with the reason, rather than in silence.
    """

    #: slug -> why more than one Vals path legitimately names it.
    ALLOWED_DOUBLE: dict[str, str] = {
        # Vals served these models under a codename or dated path first and
        # renamed the path to the release name on 2026-12-10; the old path is
        # on no board since, so only one of the two ever carries a score.
        "gemini-4-neon": "google/cobalt-c-high-1p00 renamed google/gemini-4-neon",
        "ling-3-0-flash-fin": "ant/ling-3.0-flash-af-rc3 renamed ant/ling-3.0-flash-fin",
        "inkling-2-mini": "thinkingmachines/inkling-mini-1117 renamed thinkingmachines/inkling-2-mini",
        "muse-ember-1-1": "meta/ember_1_1 renamed meta/muse-ember-1-1",
    }

    VALS_ROUTE = "update_vals_mapping.py"

    @classmethod
    def preview_cleanup_covers(
        cls, slug: str, paths: list[str], report: dict, done: dict
    ) -> bool:
        """Whether the Cleanup tab already owns this double.

        A preview whose release appears on Vals is folded here by design for a
        while: the release's path gets mapped onto the preview's row, and the
        preview's own path stays until someone works the case on the admin
        page's Cleanup tab (``_preview_cleanup``). Failing in that window only
        repeats what the queue already says, so the double passes while

          * the published report (``_pending/previews.json``) lists an open
            case for the row whose Vals mappings name every folded path --
            the case that will park the extra one; or
          * ``preview-cleanup-done.json`` records the row as handled, under
            the name it ended with or the one it had (``was``).

        A double the queue does not name -- a different row, or a Vals path
        the case does not list -- still fails.
        """
        if slug in done or any(
            isinstance(rec, dict) and rec.get("was") == slug for rec in done.values()
        ):
            return True
        for case in report.get("cases", []):
            if case.get("name") != slug:
                continue
            listed = {
                m.get("subject")
                for m in case.get("mappings", [])
                if m.get("route") == cls.VALS_ROUTE
            }
            if set(paths) <= listed:
                return True
        return False

    @staticmethod
    def _read(path: Path) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def test_no_two_paths_map_to_one_model(self) -> None:
        here = Path(__file__).resolve().parent
        mapping = json.loads(
            (here / "model-name-mapping-vals-to-artificialanalysis.json").read_text(
                encoding="utf-8"
            )
        )
        report = self._read(here / "_pending" / "previews.json")
        done = self._read(here / "preview-cleanup-done.json")
        by_slug: dict[str, list[str]] = {}
        for vals_path, slug in mapping.items():
            if slug in SENTINELS:
                continue
            by_slug.setdefault(slug, []).append(vals_path)
        folded = {
            slug: sorted(paths)
            for slug, paths in by_slug.items()
            if len(paths) > 1
            and slug not in self.ALLOWED_DOUBLE
            and not self.preview_cleanup_covers(slug, paths, report, done)
        }
        self.assertEqual(
            folded,
            {},
            "two Vals paths write to one llm.json row; park the one that names "
            "another model, or record it in ALLOWED_DOUBLE with its reason",
        )

    def test_an_open_cleanup_case_covers_its_own_double(self) -> None:
        report = {
            "cases": [
                {
                    "name": "hy4-preview",
                    "mappings": [
                        {"route": "update_vals_mapping.py", "subject": "tencent/hy4"},
                        {"route": "update_vals_mapping.py", "subject": "tencent/hy4-preview"},
                        {"route": "update_arena_mapping.py", "subject": "hy4"},
                    ],
                }
            ]
        }
        paths = ["tencent/hy4", "tencent/hy4-preview"]
        self.assertTrue(self.preview_cleanup_covers("hy4-preview", paths, report, {}))

    def test_a_cleanup_case_does_not_cover_what_it_does_not_name(self) -> None:
        report = {
            "cases": [
                {
                    "name": "hy4-preview",
                    "mappings": [
                        {"route": "update_vals_mapping.py", "subject": "tencent/hy4"},
                        # The preview path only on another board: not Vals'.
                        {"route": "update_arena_mapping.py", "subject": "tencent/hy4-preview"},
                    ],
                }
            ]
        }
        paths = ["tencent/hy4", "tencent/hy4-preview"]
        self.assertFalse(self.preview_cleanup_covers("hy4-preview", paths, report, {}))
        # Nor a different row that happens to fold the same way.
        self.assertFalse(self.preview_cleanup_covers("other-model", paths, report, {}))

    def test_a_handled_cleanup_covers_its_double(self) -> None:
        paths = ["a/x", "a/x-preview"]
        done = {
            "x": {"date": "2026-11-05", "how": "cleaned up", "was": "x-preview"},
            "y-preview": {"date": "2026-11-05", "how": "checked off"},
        }
        self.assertTrue(self.preview_cleanup_covers("x", paths, {}, done))
        self.assertTrue(self.preview_cleanup_covers("x-preview", paths, {}, done))
        self.assertTrue(self.preview_cleanup_covers("y-preview", paths, {}, done))
        self.assertFalse(self.preview_cleanup_covers("z", paths, {}, done))

    def test_every_mapped_slug_is_a_model_llm_json_carries(self) -> None:
        """A mapping onto a renamed or dropped model writes nowhere, silently."""
        here = Path(__file__).resolve().parent
        mapping = json.loads(
            (here / "model-name-mapping-vals-to-artificialanalysis.json").read_text(
                encoding="utf-8"
            )
        )
        names = {
            model["name"]
            for model in json.loads((here / "llm.json").read_text(encoding="utf-8"))[
                "models"
            ]
        }
        missing = sorted(
            {slug for slug in mapping.values() if slug not in SENTINELS} - names
        )
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
