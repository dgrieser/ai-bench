#!/usr/bin/env python3
"""Tests for the index's math: Elo with lead size. Run with ./test_index_math.py

Every pair of models is compared on the benchmarks both ran, the size of the
lead decides how much of a win it is, and one rating per model is fitted to all
of it. These tests pin the properties that make that worth doing:

  * a gap is never filled, so a model is never scored on a stand-in value;
  * benchmarks are averaged in one unit, whatever scale they publish in;
  * losing to strong opponents costs less than losing to weak ones;
  * the fit is the optimum, from any starting point; and
  * the notes beside a value (rank range, outside evidence) never change it.
"""

from __future__ import annotations

import functools
import json
import math
import random
import unittest
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import numpy as np

import _precedence
import derive_indexes as di


# A first-hand source for every fixture score, so the tests below read the
# comparison arithmetic at full weight; TestSecondHand covers the discount.
FIRST_HAND = "https://artificialanalysis.ai/models/fixture"
SECOND_HAND = "https://huggingface.co/org/fixture"


def model(name: str, **scores) -> dict:
    return {
        "name": name,
        "scores": dict(scores),
        "scores_source": {key: FIRST_HAND for key in scores},
    }


DOC: dict = {"benchmarks": {}}
LOWER = {"benchmarks": {"b": {"lower_is_better": True}}}


def index(*contributing) -> di.IndexDef:
    return di.IndexDef(
        key="idx", fallback_source_url="u", contributing=list(contributing)
    )


@functools.cache
def live_doc() -> dict:
    """llm.json, read once. Nothing here may write to it."""
    return json.loads(Path(di.DEFAULT_LLM_JSON).read_text(encoding="utf-8"))


class Played(NamedTuple):
    """One index's matches, addressed by model name."""

    table: di.ScoreTable
    matches: di.Matches

    def lead(self, a: str, b: str) -> float:
        return self.matches.lead[self.table.names.index(a), self.table.names.index(b)]

    def weight(self, a: str, b: str) -> float:
        return self.matches.weight[
            self.table.names.index(a), self.table.names.index(b)
        ]


def played(models: list[dict], doc: dict, spec: di.IndexDef) -> Played:
    table = di.score_table(models, doc, spec, {})
    return Played(table, di.play_matches(table, di.common_units(table)))


class TestMatches(unittest.TestCase):
    """Two models are compared on what both ran, and on nothing else."""

    def test_the_better_model_leads_and_the_other_trails_by_as_much(self) -> None:
        got = played([model("hi", b=90.0), model("lo", b=10.0)], DOC, index(("b", 0.7)))
        self.assertGreater(got.lead("hi", "lo"), 0.0)
        self.assertAlmostEqual(got.lead("lo", "hi"), -got.lead("hi", "lo"))
        # One benchmark, so its share of the index is all of it.
        self.assertAlmostEqual(got.weight("hi", "lo"), 1.0)

    def test_a_missing_score_takes_no_part(self) -> None:
        """The whole of how a gap is handled: it is absent, not filled."""
        spec = index(("b", 1.0), ("c", 1.0))
        rest = [model("one", b=40.0), model("x", b=20.0, c=70.0)]
        low = played([model("both", b=50.0, c=1.0), *rest], DOC, spec)
        self.assertAlmostEqual(low.weight("both", "one"), 0.5)  # the shared b only
        self.assertGreater(low.lead("both", "one"), 0.0)

    def test_models_that_share_nothing_do_not_meet(self) -> None:
        got = played(
            [model("a", p=50.0), model("b", q=50.0), model("both", p=40.0, q=60.0)],
            DOC,
            index(("p", 1.0), ("q", 1.0)),
        )
        self.assertEqual(got.weight("a", "b"), 0.0)
        self.assertGreater(got.weight("a", "both"), 0.0)

    def test_a_match_is_worth_the_weight_both_were_measured_on(self) -> None:
        got = played(
            [
                model("full", a=90.0, b=90.0, c=90.0),
                model("mid", a=50.0, b=50.0, c=50.0),
                model("partial", a=70.0, b=60.0),
            ],
            DOC,
            index(("a", 2.0), ("b", 1.0), ("c", 1.0)),
        )
        self.assertAlmostEqual(got.weight("full", "mid"), 1.0)
        self.assertAlmostEqual(got.weight("full", "partial"), 0.75)

    def test_the_heavier_benchmark_decides_a_split_pair(self) -> None:
        models = [model("p-better", p=80.0, q=20.0), model("q-better", p=20.0, q=80.0)]
        for weights, ahead in (((3.0, 1.0), "p-better"), ((1.0, 3.0), "q-better")):
            with self.subTest(weights=weights):
                got = played(models, DOC, index(("p", weights[0]), ("q", weights[1])))
                behind = next(m["name"] for m in models if m["name"] != ahead)
                self.assertGreater(got.lead(ahead, behind), 0.0)

    def test_a_lower_is_better_column_compares_the_other_way(self) -> None:
        got = played(
            [model("clean", b=5.0), model("noisy", b=80.0)], LOWER, index(("b", 1.0))
        )
        self.assertGreater(got.lead("clean", "noisy"), 0.0)

    def test_a_benchmark_with_one_scored_model_supports_nothing(self) -> None:
        """No comparison, and its weight is out of the total so it dilutes
        nobody."""
        got = played(
            [model("a", b=50.0, lonely=10.0), model("c", b=40.0)],
            DOC,
            index(("b", 1.0), ("lonely", 1.0)),
        )
        self.assertEqual(got.table.keys, ["b"])
        self.assertEqual(got.table.share.tolist(), [1.0])


class TestCommonUnits(unittest.TestCase):
    """Averaging benchmarks needs one unit, which raw scores do not have."""

    FIELD = [(20.0, 30.0), (35.0, 50.0), (50.0, 40.0), (60.0, 70.0), (75.0, 60.0),
             (80.0, 85.0), (90.0, 80.0)]
    LINEAR = {"benchmarks": {"q": {"range": [0, 100000]}}}

    def units(self, doc: dict, scale: float = 1.0, offset: float = 0.0) -> np.ndarray:
        models = [
            model(f"m{i}", p=p, q=q * scale + offset)
            for i, (p, q) in enumerate(self.FIELD)
        ]
        spec = index(("p", 1.0), ("q", 1.0))
        return di.common_units(di.score_table(models, doc, spec, {}))

    def test_the_scale_of_a_column_does_not_matter(self) -> None:
        """Dollars, Elo points or percent: only how it orders and spaces."""
        base = self.units(self.LINEAR)
        for scale, offset in ((0.01, 0.0), (250.0, 0.0), (30.0, -900.0)):
            moved = self.units(self.LINEAR, scale, offset)
            for column in (0, 1):
                gaps = np.subtract.outer(base[:, column], base[:, column])
                got = np.subtract.outer(moved[:, column], moved[:, column])
                self.assertLess(np.abs(gaps - got).max(), 1e-9)

    def test_benchmarks_spread_the_models_they_share_equally(self) -> None:
        spread = self.units(self.LINEAR).std(axis=0, ddof=1)
        self.assertAlmostEqual(spread[0], spread[1], places=3)

    def test_five_points_near_the_top_are_more_than_in_the_middle(self) -> None:
        """90 to 95 halves the failures; 50 to 55 does not."""
        models = [model(f"m{v}", b=float(v)) for v in (50, 55, 90, 95)]
        units = di.common_units(di.score_table(models, DOC, index(("b", 1.0)), {}))
        by_name = dict(zip(sorted(m["name"] for m in models), units[:, 0]))
        self.assertGreater(
            by_name["m95"] - by_name["m90"], 1.5 * (by_name["m55"] - by_name["m50"])
        )

    def test_a_board_only_strong_models_sit_does_not_inflate_its_gaps(self) -> None:
        """Dividing by its own spread would: the field there is narrow, so every
        gap on it would look like a landslide."""
        wide = [model(f"w{i}", wide=float(5 + 6 * i)) for i in range(8)]
        strong = [
            model(f"s{i}", wide=60.0 + 4 * i, elite=60.0 + 4 * i) for i in range(8)
        ]
        table = di.score_table(
            wide + strong, DOC, index(("wide", 1.0), ("elite", 1.0)), {}
        )
        units = di.common_units(table)
        top, bottom = table.names.index("s7"), table.names.index("s0")
        gap = units[top] - units[bottom]
        self.assertAlmostEqual(gap[0], gap[1], places=3)

    def test_an_absolute_zero_and_a_perfect_score_stay_finite(self) -> None:
        models = [model("zero", b=0.0), model("half", b=50.0), model("all", b=100.0)]
        units = di.common_units(di.score_table(models, DOC, index(("b", 1.0)), {}))
        self.assertTrue(np.isfinite(units).all())


class TestLeadSize(unittest.TestCase):
    """The size of a lead decides how much of a win it is."""

    def test_no_lead_is_a_draw_and_a_big_one_nearly_a_whole_win(self) -> None:
        shares = di.win_share(np.array([0.0, 0.05, 0.5, 3.0]), 3.0)
        self.assertEqual(shares[0], 0.5)
        self.assertLess(shares[1], 0.55)
        self.assertTrue((np.diff(shares) > 0).all())
        self.assertGreater(shares[3], 0.99)

    def test_a_bigger_lead_is_worth_more_points(self) -> None:
        def gap(second: float) -> int:
            values = di.compute_index(
                [model("first", b=80.0), model("second", b=second), model("last", b=10.0)],
                DOC,
                index(("b", 1.0)),
            )
            return values["first"] - values["second"]

        self.assertLess(gap(79.0), gap(70.0))
        self.assertLess(gap(70.0), gap(50.0))


class TestFieldStrength(unittest.TestCase):
    """Coming last among strong models is not coming last among weak ones, and
    an index that only looked at places on each board could not tell."""

    def setUp(self) -> None:
        # Two side benchmarks of equal weight, one contested by strong models
        # and one by weak ones. X and Y each come last on theirs, and are
        # identical everywhere else.
        self.models = [
            model("strong-1", wide=90.0, elite=80.0),
            model("strong-2", wide=89.0, elite=79.0),
            model("strong-3", wide=88.0, elite=78.0),
            model("strong-4", wide=87.0, elite=77.0),
            model("weak-1", wide=40.0, ordinary=80.0),
            model("weak-2", wide=39.0, ordinary=79.0),
            model("weak-3", wide=38.0, ordinary=78.0),
            model("weak-4", wide=37.0, ordinary=77.0),
            model("x-last-among-strong", wide=60.0, elite=60.0),
            model("y-last-among-weak", wide=60.0, ordinary=60.0),
        ]
        self.index = index(("wide", 1.0), ("elite", 1.0), ("ordinary", 1.0))

    def test_losing_to_strong_opponents_costs_less(self) -> None:
        values = di.compute_index(self.models, DOC, self.index)
        self.assertGreater(
            values["x-last-among-strong"],
            values["y-last-among-weak"],
            "coming last in a strong field must beat coming last in a weak one",
        )


class TestThinCoverage(unittest.TestCase):
    """Few benchmarks do not cost a model its place; they are noted instead."""

    def test_a_thinly_covered_model_is_not_pulled_toward_the_middle(self) -> None:
        models = [
            model("top", a=90.0, b=90.0, c=90.0),
            model("mid", a=50.0, b=50.0, c=50.0),
            model("low", a=10.0, b=10.0, c=10.0),
            model("thin-and-good", a=95.0),
        ]
        values = di.compute_index(
            models, DOC, index(("a", 1.0), ("b", 1.0), ("c", 1.0))
        )
        self.assertGreater(values["thin-and-good"], values["top"])


class TestUnranked(unittest.TestCase):
    MODELS = [
        model("full", a=90.0, b=90.0, c=90.0, d=90.0, e=90.0),
        model("also-full", a=50.0, b=50.0, c=50.0, d=50.0, e=50.0),
        model("sliver", e=70.0),
    ]
    SPEC = index(("a", 1.0), ("b", 1.0), ("c", 1.0), ("d", 1.0), ("e", 0.1))

    def test_too_little_measured_weight_is_null(self) -> None:
        values = di.compute_index(self.MODELS, DOC, self.SPEC)
        self.assertIsNone(values["sliver"])
        self.assertIsNotNone(values["full"])

    def test_an_unranked_model_is_still_a_valid_opponent(self) -> None:
        """Dropping it from the ranking must not drop the evidence it carries:
        a model too thin to score is still a perfectly good thing to be
        compared against, and the links it supplies place everyone else."""
        fit = di.rate_index(self.MODELS, DOC, self.SPEC, {})
        self.assertIn("sliver", fit.table.names)
        self.assertNotIn(fit.table.names.index("sliver"), fit.ranked.tolist())
        got = played(self.MODELS, DOC, self.SPEC)
        self.assertAlmostEqual(got.weight("sliver", "full"), 0.1 / 4.1)
        self.assertGreater(got.lead("sliver", "also-full"), 0.0)

    def test_a_model_exactly_on_the_bar_is_ranked(self) -> None:
        """Three tenths summed as floats land a hair under 0.3."""
        spec = index(*[(k, 0.1) for k in "abcdefghij"])._replace(min_scored_fraction=0.3)
        models = [
            model("full", **{k: 50.0 for k in "abcdefghij"}),
            model("also-full", **{k: 40.0 for k in "abcdefghij"}),
            model("on-the-bar", a=60.0, b=60.0, c=60.0),
            model("below", a=60.0, b=60.0),
        ]
        values = di.compute_index(models, DOC, spec)
        self.assertIsNotNone(values["on-the-bar"])
        self.assertIsNone(values["below"])


class TestDeterminism(unittest.TestCase):
    def test_the_row_order_does_not_change_the_result(self) -> None:
        models = [
            model("a", x=10.0, y=80.0),
            model("b", x=50.0, y=20.0),
            model("c", x=90.0),
            model("d", y=55.0),
        ]
        spec = index(("x", 1.0), ("y", 0.4))
        forward = di.compute_index(models, DOC, spec)
        backward = di.compute_index(list(reversed(models)), DOC, spec)
        self.assertEqual(forward, backward)

    def test_identical_evidence_ties(self) -> None:
        models = [
            model("twin-a", x=40.0),
            model("twin-b", x=40.0),
            model("other", x=90.0),
        ]
        values = di.compute_index(models, DOC, index(("x", 1.0)))
        self.assertEqual(values["twin-a"], values["twin-b"])
        self.assertGreater(values["other"], values["twin-a"])


class TestScale(unittest.TestCase):
    def test_a_value_is_a_win_rate_in_points(self) -> None:
        models = [
            model("best", x=90.0),
            model("mid", x=50.0),
            model("worst", x=10.0),
        ]
        values = di.compute_index(models, DOC, index(("x", 1.0)))
        for name, value in values.items():
            self.assertGreaterEqual(value, 0, name)
            self.assertLessEqual(value, di.SCALE, name)
        # The middle of a symmetric three-model field wins about half of its
        # head-to-heads.
        self.assertAlmostEqual(values["mid"] / di.SCALE, 0.5, places=2)


class TestSolverIsStationary(unittest.TestCase):
    """The fit must return the maximum, not merely a place it stopped moving.

    The penalised log-likelihood's derivative in one model's rating is

        points taken - points expected at these ratings
        + ELO_PRIOR * (1 - 2 * its expected score against the middle)

    and at the maximum it is zero for every model.
    """

    SPEC = index(("x", 1.0), ("y", 0.6), ("z", 0.3))

    def worst_gradient(
        self, matches: di.Matches, slope: float, rating: np.ndarray
    ) -> float:
        weight = matches.weight / (len(rating) - 1)
        taken = (weight * di.win_share(matches.lead, slope)).sum(axis=1)
        expected = di.win_share(rating[:, None] - rating[None, :], 1.0)
        gradient = taken - (weight * expected).sum(axis=1)
        gradient += di.ELO_PRIOR * (1 - 2 * di.win_share(rating, 1.0))
        return float(np.abs(gradient).max())

    def ragged(self) -> list[dict]:
        """Uneven coverage, and two models at the ends of everything."""
        return [
            model("a", x=90.0, y=20.0, z=70.0),
            model("b", x=60.0, y=80.0),
            model("c", x=30.0, z=40.0),
            model("d", y=50.0, z=10.0),
            model("e", x=75.0, y=65.0, z=55.0),
            model("sweeps-everything", x=99.0, y=99.0, z=99.0),
            model("loses-everything", x=1.0, y=1.0, z=1.0),
        ]

    def test_every_gradient_is_zero_at_the_solution(self) -> None:
        matches = played(self.ragged(), DOC, self.SPEC).matches
        self.assertLess(self.worst_gradient(matches, 3.0, di.elo(matches, 3.0)), 1e-9)

    def test_the_live_indexes_solve_to_a_stationary_point(self) -> None:
        doc = live_doc()
        factors = di.revision_factors(doc["models"])
        for spec in di.INDEXES:
            with self.subTest(index=spec.key):
                fit = di.rate_index(doc["models"], doc, spec, factors)
                matches = di.play_matches(fit.table, fit.units)
                self.assertLess(
                    self.worst_gradient(matches, spec.lead_slope, fit.rating), 1e-9
                )

    def test_a_far_off_start_reaches_the_same_ratings(self) -> None:
        """Ratings far from where they belong sit where the curve is almost
        flat, and an unguarded Newton step from there lands hundreds of points
        out, with no slope left to come back on."""
        matches = played(self.ragged(), DOC, self.SPEC).matches
        settled = di.elo(matches, 3.0)
        for start in (
            np.array([12.0, -12.0, 12.0, -12.0, 12.0, -12.0, 12.0]),
            np.full(7, 25.0),
        ):
            got = di.elo(matches, 3.0, start=start)
            self.assertLess(np.abs(got - settled).max(), 1e-6)

    def test_the_live_indexes_settle_when_a_benchmark_all_but_vanishes(self) -> None:
        """A shuffled weighting can leave a model hanging on next to nothing,
        which is where the unguarded steps ran away."""
        doc = live_doc()
        factors = di.revision_factors(doc["models"])
        for spec in di.INDEXES:
            with self.subTest(index=spec.key):
                fit = di.rate_index(doc["models"], doc, spec, factors)
                for heaviest in range(0, len(fit.table.keys), 3):
                    share = np.full(len(fit.table.keys), 1e-6)
                    share[heaviest] = 1.0
                    matches = di.play_matches(fit.table, fit.units, share / share.sum())
                    rating = di.elo(matches, spec.lead_slope, start=fit.rating)
                    self.assertLess(
                        self.worst_gradient(matches, spec.lead_slope, rating), 1e-9
                    )

    def test_a_model_that_wins_everything_stays_finite(self) -> None:
        rating = di.elo(played(self.ragged(), DOC, self.SPEC).matches, 20.0)
        self.assertTrue(np.isfinite(rating).all())

    def test_a_group_nobody_else_meets_is_placed_around_the_middle(self) -> None:
        """Nothing says how two groups without a common opponent compare, so
        neither is put above the other."""
        models = [
            model("p-hi", p=80.0), model("p-lo", p=40.0),
            model("q-hi", q=80.0), model("q-lo", q=40.0),
        ]
        values = di.compute_index(models, DOC, index(("p", 1.0), ("q", 1.0)))
        self.assertEqual(values["p-hi"], values["q-hi"])
        self.assertEqual(values["p-lo"], values["q-lo"])


class TestOnlyRatiosMatter(unittest.TestCase):
    """IndexDef's contract: scaling every weight leaves the ranking alone.

    It is worth a test rather than a comment because ELO_PRIOR is read against
    the weights, and if they reached it unnormalised, scaling them would quietly
    change the balance between the data and the prior.
    """

    MODELS = [
        model("a", x=90.0, y=20.0, z=70.0),
        model("b", x=60.0, y=80.0),
        model("c", x=30.0, z=40.0),
        model("d", y=50.0, z=10.0),
        model("e", x=75.0, y=65.0, z=55.0),
        model("f", x=10.0),
    ]
    SPEC = [("x", 1.0), ("y", 0.6), ("z", 0.3)]

    def scaled(self, factor: float) -> di.IndexDef:
        return index(*[(k, w * factor) for k, w in self.SPEC])

    def test_scaling_every_weight_changes_nothing(self) -> None:
        base = di.compute_index(self.MODELS, DOC, self.scaled(1.0))
        for factor in (0.01, 0.5, 10.0, 1000.0):
            with self.subTest(factor=factor):
                self.assertEqual(
                    di.compute_index(self.MODELS, DOC, self.scaled(factor)), base
                )

    def test_the_shares_are_what_reaches_the_arithmetic(self) -> None:
        for factor in (1.0, 10.0):
            table = di.score_table(self.MODELS, DOC, self.scaled(factor), {})
            self.assertAlmostEqual(table.share.sum(), 1.0)
            self.assertAlmostEqual(table.share[table.keys.index("x")], 1.0 / 1.9)


class TestCalibration(unittest.TestCase):
    """`--calibrate` measures how often a lead holds on benchmarks it was not
    read from."""

    def field(self, noise: float, boards: int = 8, size: int = 40) -> list[dict]:
        source = random.Random(7)
        return [
            model(
                f"m{i:02d}",
                **{
                    f"b{b}": 50.0 + 30.0 * math.tanh((i - size / 2) / size * 2
                                                     + noise * source.gauss(0, 1))
                    for b in range(boards)
                },
            )
            for i in range(size)
        ]

    SPEC = index(*[(f"b{b}", 1.0) for b in range(8)])

    def test_a_known_slope_is_recovered(self) -> None:
        source = random.Random(3)
        leads = np.array([source.expovariate(2.0) for _ in range(40000)])
        held = np.array(
            [float(source.random() < p) for p in di.win_share(leads, 2.5)]
        )
        self.assertAlmostEqual(di.fit_lead_slope(leads, held), 2.5, delta=0.15)

    def test_leads_that_never_fail_do_not_run_away(self) -> None:
        self.assertLessEqual(
            di.fit_lead_slope(np.array([0.5, 1.0, 2.0]), np.ones(3)),
            di.MAX_LEAD_SLOPE,
        )

    def test_benchmarks_that_agree_make_a_lead_worth_more(self) -> None:
        agreeing, _ = di.calibrate(self.field(0.1), DOC, self.SPEC)
        noisy, _ = di.calibrate(self.field(1.5), DOC, self.SPEC)
        self.assertGreater(agreeing, noisy)

    def test_a_small_sample_stays_near_the_default(self) -> None:
        """A handful of pairs that happen to agree cannot set the slope."""
        slope, sample = di.calibrate(self.field(0.0, size=5), DOC, self.SPEC)
        self.assertLessEqual(sample, 10)
        self.assertLess(abs(slope - di.DEFAULT_LEAD_SLOPE), 2.0)

    def test_it_is_the_same_twice(self) -> None:
        models = self.field(0.5)
        self.assertEqual(
            di.calibrate(models, DOC, self.SPEC), di.calibrate(models, DOC, self.SPEC)
        )

    def test_an_index_too_small_to_split_returns_none(self) -> None:
        models = [model("a", p=90.0, q=10.0), model("b", p=10.0, q=90.0)]
        self.assertIsNone(di.calibrate(models, DOC, index(("p", 1.0), ("q", 1.0))))


class TestSecondHand(unittest.TestCase):
    """A match resting on a second-hand score counts less than one between two
    first-hand scores."""

    def second_hand(self, name: str, **scores) -> dict:
        entry = model(name, **scores)
        entry["scores_source"] = {key: SECOND_HAND for key in scores}
        return entry

    def test_a_second_hand_match_counts_the_second_hand_weight(self) -> None:
        got = played(
            [
                model("a", b=90.0),
                model("c", b=50.0),
                self.second_hand("s", b=10.0),
                self.second_hand("t", b=20.0),
            ],
            DOC,
            index(("b", 1.0)),
        )
        self.assertAlmostEqual(got.weight("a", "c"), 1.0)
        self.assertAlmostEqual(got.weight("a", "s"), di.SECOND_HAND_WEIGHT)
        self.assertAlmostEqual(got.weight("s", "t"), di.SECOND_HAND_WEIGHT)

    def test_the_lead_itself_is_not_discounted(self) -> None:
        first = [model("hi", b=90.0), model("lo", b=10.0)]
        second = [model("hi", b=90.0), self.second_hand("lo", b=10.0)]
        spec = index(("b", 1.0))
        self.assertAlmostEqual(
            played(first, DOC, spec).lead("hi", "lo"),
            played(second, DOC, spec).lead("hi", "lo"),
        )

    def test_the_share_and_coverage_are_unchanged(self) -> None:
        """The discount is on the evidence, not on what the model was measured
        on: the evidence bar and the coverage record read the same share."""
        models = [model("a", b=90.0), self.second_hand("s", b=10.0)]
        spec = index(("b", 1.0))
        self.assertEqual(played(models, DOC, spec).table.covered().tolist(), [1.0, 1.0])
        coverage = di.index_coverage(models, spec)
        self.assertEqual(coverage["s"]["share"], 1.0)
        self.assertEqual(coverage["s"]["second_hand"], ["b"])
        self.assertNotIn("second_hand", coverage["a"])

    def test_a_curated_source_is_second_hand_and_a_re_run_is_not(self) -> None:
        curated = model("m", b=1.0)
        curated["scores_source"] = {
            "b": next(iter(_precedence.EVALS_REPORT_KEY_URLS.values()))
        }
        self.assertTrue(di.is_second_hand(curated, "b", {}))
        rerun = model("m", b=1.0)
        rerun["scores_source"] = {"b": _precedence.VALS_RERUN_KEY_URLS["mmlu_pro"]}
        self.assertFalse(di.is_second_hand(rerun, "b", {}))


class TestNotes(unittest.TestCase):
    """The rank range and the outside evidence: notes on a value, never part of
    it."""

    SPEC = index(("p", 1.0), ("q", 1.0), ("r", 1.0))
    # Forty models in order on everything, with a little disagreement; the
    # outside boards follow the same order. "flattered" ran one of the three and
    # did very well on it, but sits near the bottom of both outside boards.
    BENCHMARKS = {
        "p": {}, "q": {}, "r": {},
        "outer_one": {}, "outer_two": {}, "outer_two_v2": {}, "p_archive": {},
        "mixture": {"category": "Composite Index"},
        "column": {"derived": True},
    }

    def models(self) -> list[dict]:
        source = random.Random(11)
        field = []
        for i in range(40):
            level = 10.0 + 2.0 * i
            field.append(model(f"m{i:02d}", **{
                key: level + source.uniform(-3, 3)
                for key in self.BENCHMARKS
            }))
        field.append(model("flattered", p=89.0, outer_one=15.0, outer_two=14.0))
        field.append(model("honest", p=89.0, outer_one=88.0, outer_two=89.0))
        field.append(model("unseen", p=70.0))
        return field

    def setUp(self) -> None:
        self.data = self.models()
        self.doc = {"benchmarks": self.BENCHMARKS}
        self.fit = di.rate_index(self.data, self.doc, self.SPEC, {})
        self.values = di.index_values(self.data, self.fit)
        self.notes = di.index_notes(
            self.data, self.doc, self.SPEC, self.fit, self.values
        )

    def test_every_ranked_model_has_its_rank(self) -> None:
        ranked = {n for n, v in self.values.items() if v is not None}
        self.assertEqual(set(self.notes), ranked)
        for name, note in self.notes.items():
            ahead = sum(v > self.values[name] for v in self.values.values())
            self.assertEqual(note["rank"], 1 + ahead)

    def test_the_range_holds_the_rank_and_repeats(self) -> None:
        for name, note in self.notes.items():
            if "rank_range" in note:
                low, high = note["rank_range"]
                self.assertLessEqual(low, note["rank"], name)
                self.assertGreaterEqual(high, note["rank"], name)
        again = di.index_notes(self.data, self.doc, self.SPEC, self.fit, self.values)
        self.assertEqual(again, self.notes)

    def test_an_index_nobody_is_ranked_on_has_no_notes(self) -> None:
        for models in ([], [model("a"), model("b")], [model("only", p=50.0)]):
            with self.subTest(models=len(models)):
                fit = di.rate_index(models, self.doc, self.SPEC, {})
                values = di.index_values(models, fit)
                self.assertEqual(
                    di.index_notes(models, self.doc, self.SPEC, fit, values), {}
                )

    def test_one_benchmark_carries_no_range(self) -> None:
        """No weighting can move it, and a narrow range would read as
        certainty."""
        self.assertNotIn("rank_range", self.notes["flattered"])
        self.assertIn("rank_range", self.notes["m20"])

    def test_outside_means_outside(self) -> None:
        """Not a member, not another version of one, not a composite or a
        derived column, and one column per benchmark."""
        keys = [
            key for key, _ in di.outside_columns(self.data, self.doc, self.SPEC, self.fit)
        ]
        self.assertEqual({di.benchmark_family(k) for k in keys}, {"outer"})
        self.assertEqual(len(keys), 1)

    def test_a_flattered_model_is_marked_and_an_honest_one_is_not(self) -> None:
        with mock.patch.object(di, "benchmark_family", lambda key: key):
            notes = di.index_notes(
                self.data, self.doc, self.SPEC, self.fit, self.values
            )
        self.assertTrue(notes["flattered"]["check"])
        self.assertGreater(notes["flattered"]["outside"]["rank"], 30)
        self.assertNotIn("check", notes["honest"])
        self.assertNotIn("outside", notes["unseen"])

    def test_a_well_measured_model_is_never_marked(self) -> None:
        for name, note in self.notes.items():
            if note.get("check"):
                row = self.fit.table.names.index(name)
                self.assertLess(self.fit.table.covered()[row], di.OUTSIDE_THIN_SHARE)

    def test_a_models_own_rating_cannot_vouch_for_itself(self) -> None:
        columns = [
            (key, np.array([
                di.to_number(next(m for m in self.data if m["name"] == n)["scores"].get(key))
                for n in self.fit.table.names
            ]))
            for key in ("outer_one", "outer_two")
        ]
        row = self.fit.table.names.index("flattered")
        before = di.outside_rank(self.fit, columns, row)
        rating = self.fit.rating.copy()
        rating[row] += 5.0
        self.assertEqual(
            di.outside_rank(self.fit._replace(rating=rating), columns, row), before
        )

    def test_revisions_of_a_member_are_not_outside_it(self) -> None:
        for one, other, same in (
            ("terminal_bench_4_1", "terminal_bench_hard", True),
            ("aa_lcr", "aa_briefcase", False),
            ("swe_bench_verified", "swe_atlas_qna_1_1", False),
            ("aa_omniscience_1_0", "aa_omniscience_hallucination_1_1", True),
        ):
            with self.subTest(pair=(one, other)):
                self.assertEqual(
                    di.benchmark_family(one) == di.benchmark_family(other), same
                )

    def test_no_live_outside_benchmark_belongs_to_its_index(self) -> None:
        doc = live_doc()
        factors = di.revision_factors(doc["models"])
        for spec in di.INDEXES:
            members = {di.benchmark_family(key) for key, _ in spec.contributing}
            fit = di.rate_index(doc["models"], doc, spec, factors)
            for key, _ in di.outside_columns(doc["models"], doc, spec, fit):
                with self.subTest(index=spec.key, outside=key):
                    self.assertNotIn(di.benchmark_family(key), members)
                    self.assertNotEqual(
                        doc["benchmarks"][key].get("category"), "Composite Index"
                    )

    def test_llm_json_carries_the_notes(self) -> None:
        doc = live_doc()
        for spec in di.INDEXES:
            values = {m["name"]: m["scores"].get(spec.key) for m in doc["models"]}
            for entry in doc["models"]:
                if values[entry["name"]] is None:
                    continue
                with self.subTest(index=spec.key, model=entry["name"]):
                    record = entry["index_coverage"][spec.key]
                    ahead = sum(
                        v is not None and v > values[entry["name"]]
                        for v in values.values()
                    )
                    self.assertEqual(record["rank"], 1 + ahead)
                    self.assertEqual("rank_range" in record, len(record["measured"]) > 1)


class TestCoverageRecord(unittest.TestCase):
    def test_it_counts_the_live_benchmarks_and_their_share(self) -> None:
        models = [
            model("full", p=90.0, q=80.0),
            model("half", p=10.0),
            model("other", q=20.0),
        ]
        coverage = di.index_coverage(models, index(("p", 3.0), ("q", 1.0)))
        self.assertEqual(
            coverage["full"], {"measured": ["p", "q"], "of": 2, "share": 1.0}
        )
        self.assertEqual(coverage["half"], {"measured": ["p"], "of": 2, "share": 0.75})

    def test_a_benchmark_nobody_can_be_ranked_on_is_not_counted(self) -> None:
        models = [model("a", p=90.0, lone=1.0), model("b", p=10.0)]
        coverage = di.index_coverage(models, index(("p", 1.0), ("lone", 1.0)))
        self.assertEqual(coverage["a"], {"measured": ["p"], "of": 1, "share": 1.0})

    def test_an_unmeasured_model_has_no_record(self) -> None:
        models = [model("a", p=90.0), model("b", p=10.0), model("none")]
        self.assertNotIn("none", di.index_coverage(models, index(("p", 1.0))))

    def test_only_ranked_models_carry_a_record_in_llm_json(self) -> None:
        spec = index(("p", 1.0))
        doc = {
            "benchmarks": {},
            "models": [model("a", p=90.0), model("b", p=10.0), model("c")],
        }
        doc["models"][2]["index_coverage"] = {"idx": {"stale": True}}
        values = {"a": 60000, "b": 40000, "c": None}
        saved = di.INDEXES
        di.INDEXES = [spec]
        try:
            changed = di.apply_coverage(
                doc, {"idx": (values, di.index_coverage(doc["models"], spec))}
            )
        finally:
            di.INDEXES = saved
        self.assertEqual(changed, 3)
        self.assertEqual(doc["models"][0]["index_coverage"]["idx"]["measured"], ["p"])
        self.assertNotIn("index_coverage", doc["models"][2])


class TestCalibrationFile(unittest.TestCase):
    """The slopes live in index-calibration.json, written by --calibrate -w."""

    def setUp(self) -> None:
        import tempfile

        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "calibration.json"

    def tearDown(self) -> None:
        self.dir.cleanup()

    def test_a_missing_or_broken_file_calibrates_nothing(self) -> None:
        self.assertEqual(di.load_calibration(self.path), {})
        self.path.write_text("not json")
        self.assertEqual(di.load_calibration(self.path), {})
        self.path.write_text('{"coding_index": {"lead_slope": "x"}}')
        self.assertEqual(di.load_calibration(self.path), {})
        # What the file held before the switch to Elo with lead size.
        self.path.write_text('{"coding_index": {"transfer_ratio": 0.3}}')
        self.assertEqual(di.load_calibration(self.path), {})

    def test_written_slopes_are_read_back(self) -> None:
        key = di.INDEXES[0].key
        self.assertTrue(di.write_calibration({key: (3.6789, 99)}, self.path))
        self.assertEqual(di.load_calibration(self.path), {key: 3.7})
        stored = json.loads(self.path.read_text())[key]
        self.assertEqual(stored["sample"], 99)
        self.assertIn("calibrated", stored)

    def test_an_unchanged_measurement_does_not_touch_the_file(self) -> None:
        """Otherwise the date alone would make a commit every night."""
        key = di.INDEXES[0].key
        di.write_calibration({key: (3.7, 99)}, self.path)
        stored = json.loads(self.path.read_text())
        stored[key]["calibrated"] = "2000-01-01"
        self.path.write_text(json.dumps(stored))
        self.assertFalse(di.write_calibration({key: (3.72, 140)}, self.path))
        self.assertEqual(json.loads(self.path.read_text())[key]["sample"], 99)

    def test_an_index_that_could_not_be_measured_keeps_its_slope(self) -> None:
        first, second = di.INDEXES[0].key, di.INDEXES[1].key
        di.write_calibration({first: (1.0, 5), second: (2.0, 5)}, self.path)
        di.write_calibration({first: (3.0, 5)}, self.path)
        self.assertEqual(
            di.load_calibration(self.path), {first: 3.0, second: 2.0}
        )

    def test_the_stored_slope_reaches_the_index(self) -> None:
        spec = index(("p", 1.0))
        self.assertEqual(di.calibrated([spec], {"idx": 0.5})[0].lead_slope, 0.5)
        self.assertEqual(di.calibrated([spec], {})[0].lead_slope, di.DEFAULT_LEAD_SLOPE)


class TestLiveIndexes(unittest.TestCase):
    """The configured indexes, rather than a synthetic one."""

    def test_every_index_is_calibrated(self) -> None:
        """An index missing from the file quietly runs on the default slope,
        which is an oversight rather than a decision."""
        stored = di.load_calibration()
        for spec in di.INDEXES:
            with self.subTest(index=spec.key):
                self.assertIn(spec.key, stored)
                self.assertEqual(spec.lead_slope, stored[spec.key])


class TestOpenBenchIndex(unittest.TestCase):
    """The overall column: a fixed weighted mean of four fitted indexes."""

    FOUR = {"coding_index": 80000, "tooling_index": 60000, "trust_index": 40000, "knowledge_index": 20000}

    def test_the_weights_sum_to_one_and_rank_as_asked(self) -> None:
        weights = dict(di.OPENBENCH_INDEX.components)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        # Coding and Tooling level and highest, Trust next, Knowledge last.
        self.assertEqual(weights["coding_index"], weights["tooling_index"])
        self.assertGreater(weights["tooling_index"], weights["trust_index"])
        self.assertGreater(weights["trust_index"], weights["knowledge_index"])

    def test_it_is_the_weighted_mean_of_its_components(self) -> None:
        values = di.compute_composite([{"name": "m", "scores": dict(self.FOUR)}])
        # 0.3*80000 + 0.3*60000 + 0.25*40000 + 0.15*20000
        self.assertEqual(values, {"m": 55000})

    def test_one_missing_component_leaves_it_unranked(self) -> None:
        for missing in self.FOUR:
            with self.subTest(missing=missing):
                scores = {**self.FOUR, missing: None}
                values = di.compute_composite([{"name": "m", "scores": scores}])
                self.assertIsNone(values["m"])
                del scores[missing]
                values = di.compute_composite([{"name": "m", "scores": scores}])
                self.assertIsNone(values["m"])

    def test_it_is_written_first_with_its_source_and_only_when_declared(self) -> None:
        benchmarks = {
            key: {} for index in di.INDEXES for key, _ in index.contributing
        }
        benchmarks.update({index.key: {"derived": True} for index in di.INDEXES})
        undeclared = {"benchmarks": dict(benchmarks), "models": [{"name": "m", "scores": {}}]}
        di.refresh(undeclared)
        self.assertNotIn(di.OPENBENCH_INDEX.key, undeclared["models"][0]["scores"])

        declared = {
            "benchmarks": {di.OPENBENCH_INDEX.key: {"derived": True, "urls": ["https://x/#o"]}, **benchmarks},
            "models": [{"name": "m", "scores": {}}],
        }
        di.refresh(declared)
        written = declared["models"][0]
        self.assertEqual(next(iter(written["scores"])), di.OPENBENCH_INDEX.key)
        self.assertIsNone(written["scores"][di.OPENBENCH_INDEX.key])
        self.assertIsNone(written["scores_source"][di.OPENBENCH_INDEX.key])

    def test_llm_json_holds_it_exactly_where_all_four_are_ranked(self) -> None:
        doc = json.loads(Path(di.DEFAULT_LLM_JSON).read_text(encoding="utf-8"))
        self.assertEqual(doc["defaultSort"], di.OPENBENCH_INDEX.key)
        expected = di.compute_composite(doc["models"])
        for entry in doc["models"]:
            with self.subTest(model=entry["name"]):
                self.assertEqual(entry["scores"].get(di.OPENBENCH_INDEX.key), expected[entry["name"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
