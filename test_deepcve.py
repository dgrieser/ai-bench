#!/usr/bin/env python3
"""Tests for the DeepCVE reader. Run with ./test_deepcve.py

The board inlines its data in the page's React Server Components payload, one
point per (model, reasoning effort) over the full 110-task set. What these pin:
the reader finds that payload however the build splits it into chunks, stores
mean reward as a percentage (not pass rate, not a fraction), drops a point run
on fewer than every task, and refuses a page whose task total has changed --
that would be a different task set under the same column.
"""

from __future__ import annotations

import json
import unittest

import fetch_deepcve as dc


def point(model: str, effort: str, reward: float, tasks: int = 110) -> dict:
    return {
        "model": model,
        "effort": effort,
        "scoredTasks": tasks,
        "scoredTrials": tasks,
        "reward": reward,
        "passRate": reward - 0.1,
        "cost": 1.0,
        "harnesses": ["mini-swe-agent"],
    }


def page(points: list[dict], total: int = 110, splits: int = 3) -> str:
    """A page whose RSC payload carries `points`, cut across `splits` chunks."""
    body = json.dumps({
        "children": ["$", "$L19", None, {"performance": {
            "snapshot": "2026-12-03T18:08:09Z",
            "points": points,
            "taskCoverage": {"solved": 93, "total": total},
        }}]
    })
    size = -(-len(body) // splits)
    parts = [body[i:i + size] for i in range(0, len(body), size)]
    scripts = "".join(
        f"<script>self.__next_f.push([1,{json.dumps(part)}])</script>" for part in parts
    )
    return f"<html><body><table></table>{scripts}</body></html>"


POINTS = [
    point("glm-5.3", "max", 0.2804),
    point("glm-5.3", "high", 0.2469),
    point("mythos-5.2", "low", 0.359, tasks=109),
    point("gpt-6.2-astra", "xhigh", 0.6575),
]


class ReadsTheBoard(unittest.TestCase):
    def rows(self, points=POINTS, **kw):
        return dc.get_scores(fetch=lambda url: page(points, **kw))

    def test_mean_reward_as_a_percentage_for_every_effort(self):
        rows = self.rows()
        got = {(r["model"], r["effort"]): r["score"] for r in rows}
        self.assertEqual(got[("glm-5.3", "max")], 28.04)
        self.assertEqual(got[("glm-5.3", "high")], 24.69)
        self.assertEqual(got[("gpt-6.2-astra", "xhigh")], 65.75)
        self.assertTrue(all(r["key"] == "deepcve" for r in rows))

    def test_ranked_by_score(self):
        rows = self.rows()
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[0]["model"], "gpt-6.2-astra")

    def test_a_partial_run_is_dropped(self):
        self.assertNotIn("mythos-5.2", {r["model"] for r in self.rows()})

    def test_the_harness_is_kept_on_the_row(self):
        self.assertEqual(self.rows()[0]["agent"], "mini-swe-agent")

    def test_a_changed_task_set_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.rows(total=120)
        self.assertIn("120", str(caught.exception))

    def test_a_page_without_the_payload_is_refused(self):
        with self.assertRaises(ValueError):
            dc.get_scores(fetch=lambda url: "<html><body>maintenance</body></html>")

    def test_an_empty_board_is_refused(self):
        with self.assertRaises(ValueError):
            self.rows(points=[])


if __name__ == "__main__":
    unittest.main()
