#!/usr/bin/env python3
"""Tests for the Agents' Last Exam reader. Run with ./test_agents_last_exam.py

ALE publishes the same runs under a dozen splits whose pass rates differ by an
order of magnitude -- full/overall sits near 30%, full/last-exam near 3% -- so
reading the wrong one is indistinguishable from every model collapsing. These
tests pin the split the reader selects, the metric it takes out of it, and that
a missing split is an error rather than a fallback.
"""

from __future__ import annotations

import io
import unittest
from unittest import mock

import fetch_agents_last_exam as ale


def row(model: str, split: str, pass_rate: float, avg_score: float, harness="claude_code",
        variant="thinking-max") -> dict:
    return {
        "split": split,
        "harness": harness,
        "model": model,
        "harnessVariant": variant,
        "runs": 150,
        "tasks": 150,
        "splitTasks": 152,
        "passes": round(pass_rate * 150),
        "passRate": pass_rate,
        "avgScore": avg_score,
        "totalCostUsd": 1234.5,
        "costSource": "official",
    }


PAYLOAD = {
    "rows": [
        row("alpha", "full/overall", 0.3158, 0.552),
        row("alpha", "full/overall", 0.2763, 0.519, variant="thinking-low"),
        row("beta", "full/overall", 0.2697, 0.5122, harness="grok_build"),
        # Other tiers of the same runs, on entirely different scales.
        row("alpha", "full/last-exam", 0.029, 0.108),
        row("beta", "full/last-exam", 0.0, 0.104),
        row("alpha", "linux_only", 0.19, 0.422),
        row("alpha", "unlicensed/overall", 0.31, 0.55),
    ]
}


def scores(payload=PAYLOAD, **kwargs) -> list[dict]:
    # The legacy (v1.0) endpoint only: no later release to read.
    kwargs.setdefault("releases", [])
    with mock.patch.object(ale, "fetch_json", return_value=payload):
        return ale.get_scores(**kwargs)


class TestSelectSplit(unittest.TestCase):
    def test_default_split_is_the_sites_default_view(self):
        self.assertEqual(ale.SPLIT, "full/overall")

    def test_reads_only_the_selected_split(self):
        self.assertEqual(len(ale.select_split(PAYLOAD, "full/overall")), 3)

    def test_another_tier_is_reachable_but_not_the_default(self):
        self.assertEqual(len(ale.select_split(PAYLOAD, "full/last-exam")), 2)

    def test_missing_split_names_what_is_there(self):
        with self.assertRaises(ValueError) as ctx:
            ale.select_split(PAYLOAD, "full/near-term")
        self.assertIn("'full/near-term'", str(ctx.exception))
        self.assertIn("full/overall", str(ctx.exception))

    def test_a_response_without_rows_is_an_error(self):
        with self.assertRaises(ValueError):
            ale.select_split({"data": []}, "full/overall")


class TestGetScores(unittest.TestCase):
    def test_pass_rate_is_the_stored_score_as_a_percentage(self):
        self.assertEqual(scores()[0]["score"], 31.58)

    def test_partial_credit_score_is_carried_but_is_not_the_score(self):
        top = scores()[0]
        self.assertEqual(top["avg_score"], 55.2)
        self.assertNotEqual(top["avg_score"], top["score"])

    def test_the_last_exam_tier_never_leaks_into_the_default_view(self):
        self.assertNotIn(2.9, [e["score"] for e in scores()])
        self.assertEqual(len(scores()), 3)

    def test_every_harness_variant_is_kept(self):
        # update.py folds them onto one slug; the reader must not pre-empt that.
        alpha = [e for e in scores() if e["model"] == "alpha"]
        self.assertEqual(
            sorted(e["harness_variant"] for e in alpha), ["thinking-low", "thinking-max"]
        )

    def test_rows_are_ranked_best_first(self):
        got = scores()
        self.assertEqual([e["rank"] for e in got], [1, 2, 3])
        self.assertEqual([e["score"] for e in got], sorted((e["score"] for e in got), reverse=True))

    def test_an_explicit_split_is_read_on_its_own_scale(self):
        got = scores(split="full/last-exam")
        self.assertEqual([e["score"] for e in got], [2.9, 0.0])

    def test_a_row_without_a_pass_rate_is_dropped(self):
        broken = row("gamma", "full/overall", 0.1, 0.2)
        broken.pop("passRate")
        self.assertEqual(len(scores({"rows": [*PAYLOAD["rows"], broken]})), 3)

    def test_a_boolean_is_not_a_pass_rate(self):
        broken = row("gamma", "full/overall", 0.1, 0.2)
        broken["passRate"] = True
        self.assertEqual(len(scores({"rows": [*PAYLOAD["rows"], broken]})), 3)

    def test_a_row_without_a_model_is_dropped(self):
        broken = row("", "full/overall", 0.1, 0.2)
        self.assertEqual(len(scores({"rows": [*PAYLOAD["rows"], broken]})), 3)

    def test_a_missing_avg_score_is_reported_as_none(self):
        broken = row("gamma", "full/overall", 0.1, 0.2)
        broken["avgScore"] = None
        got = scores({"rows": [*PAYLOAD["rows"], broken]})
        self.assertIsNone(next(e for e in got if e["model"] == "gamma")["avg_score"])


class TestReleases(unittest.TestCase):
    """ALE v1.1 is its own endpoint; the legacy endpoint is v1.0."""

    V1_1 = {"rows": [
        {"split": "v1.1", "harness": "ale_claw", "model": "alpha", "harnessVariant": "high",
         "passRate": 0.459, "avgScore": 0.77, "passes": 56, "tasks": 122, "runs": 122},
        {"split": "v1.0", "harness": "x", "model": "alpha", "passRate": 0.9},
    ]}

    def files(self, url: str):
        return self.V1_1 if url == ale.RELEASE_URL.format(version="1.1") else PAYLOAD

    def test_each_row_names_its_release_and_page(self) -> None:
        rows = ale.get_scores(releases=["1.1"], fetch=self.files)
        latest = [r for r in rows if r["revision"] == "1.1"]
        self.assertEqual([(r["model"], r["score"]) for r in latest], [("alpha", 45.9)])
        self.assertEqual(latest[0]["source"], "https://agents-last-exam.org/leaderboard/v1.1")
        legacy = {r["revision"] for r in rows} - {"1.1"}
        self.assertEqual(legacy, {"1.0"})
        self.assertEqual(ale.board_url("1.0"), "https://agents-last-exam.org/leaderboard/v1")

    def test_the_page_names_the_current_release_and_never_the_legacy_one(self) -> None:
        page = "<h1>ALE v1.10</h1><a>ALE v1.0 (legacy)</a>"
        self.assertEqual(ale.current_releases(lambda url: page), ["1.1", "1.5", "1.10"])

    def test_an_unreadable_new_release_does_not_cost_the_known_ones(self) -> None:
        def files(url: str):
            if url.endswith("/v9.9"):
                raise OSError("HTTP Error 404: Not Found")
            return self.files(url)
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            rows = ale.get_scores(releases=["1.1", "9.9"], fetch=files)
        self.assertEqual({r["revision"] for r in rows}, {"1.0", "1.1"})
        self.assertIn("ALE v9.9 is out but could not be read", err.getvalue())

    def test_an_unreadable_known_release_is_an_error(self) -> None:
        def files(url: str):
            if url.endswith("/v1.1"):
                raise OSError("down")
            return self.files(url)
        with self.assertRaises(OSError):
            ale.get_scores(releases=["1.1"], fetch=files)

    def test_an_unreadable_page_falls_back_to_the_known_releases(self) -> None:
        def down(url: str) -> str:
            raise OSError("unreachable")
        self.assertEqual(ale.current_releases(down), list(ale.KNOWN_RELEASES))


class TestBundledRelease(unittest.TestCase):
    """ALE v1.5 has no endpoint: its rows are a literal in the page's script."""

    PATH = "/_next/static/chunks/app/leaderboard/page-97f4d184967e694a.js"
    SCRIPT = (
        r"""let x=JSON.parse('["other"]'),r=JSON.parse('[{"harness":"codex","model":"O\'Model","""
        r""""harnessVariant":"reasoning-max","pass90":0.321429,"score":0.623571},"""
        r"""{"harness":"codex","model":"Soon","harnessVariant":null,"pass90":null,"score":null}]');"""
        r"""let d=r.map(e=>({...e,split:"v1.5"}))"""
    )

    def read(self, script: str | None = None, page: str | None = None) -> list[dict]:
        pages = {
            ale.LEADERBOARD_URL: page if page is not None else f'<script src="{self.PATH}"></script>',
            ale.SITE_URL + self.PATH: script or self.SCRIPT,
        }
        return ale.get_scores(releases=["1.5"], fetch=lambda url: PAYLOAD, fetch_text=pages.__getitem__)

    def test_pass90_is_the_score_and_a_tbd_row_is_dropped(self) -> None:
        rows = [r for r in self.read() if r["revision"] == "1.5"]
        self.assertEqual([(r["model"], r["score"], r["avg_score"]) for r in rows], [("O'Model", 32.14, 62.36)])
        self.assertEqual(rows[0]["source"], ale.LEADERBOARD_URL)

    def test_a_bundle_of_another_release_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected '1.5'"):
            self.read(self.SCRIPT.replace("v1.5", "v1.6"))

    def test_a_page_or_bundle_without_the_table_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no leaderboard script"):
            self.read(page="<html></html>")
        with self.assertRaisesRegex(ValueError, "pass90"):
            self.read(self.SCRIPT.replace("pass90", "renamed"))

    def test_a_renamed_model_field_or_a_percentage_scale_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "No scored rows for split 'v1.5'"):
            self.read(self.SCRIPT.replace('"model"', '"name"'))
        with self.assertRaisesRegex(ValueError, "0-1 fraction"):
            self.read(self.SCRIPT.replace("0.321429", "32.1429"))


if __name__ == "__main__":
    unittest.main()
