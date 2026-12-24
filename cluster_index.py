#!/usr/bin/env python3
"""EXPERIMENT: rank the coding group by comparing models only on the benchmarks
they share, then linking those comparisons into one ranking.

Not wired into anything: it reads llm.json, prints, and never writes. The
published Coding index is still derive_indexes.py's. Needs numpy, which the
rest of the repository does not (pip install numpy).

  ./cluster_index.py                     the linked ranking beside today's
  ./cluster_index.py --compare           the same field under every linker
  ./cluster_index.py --pair A B          the cluster two models are compared in
  ./cluster_index.py --validate          hide scores, link, check (about a minute)

Clusters. A cluster is a set of benchmarks plus every model scored on all of
them, taken as large as it goes in both directions, so no two clusters say the
same thing. Inside one there are no gaps: every model has every score.

Any two models sharing a benchmark have exactly one *home cluster*: the one
built on everything they share. Every other cluster holding both is a subset of
its benchmarks, so reading a pair in its home cluster uses all the direct
evidence there is, once.

Distances. A raw gap has no common unit across benchmarks, so each benchmark
gets one (board_units), itself measured only on models two benchmarks share.
Percentages go through a logit first: 90 -> 95 halves the failures, 50 -> 55
does not. A model's score in a cluster is the weighted mean over the cluster's
benchmarks, with the weights from derive_indexes.INDEXES and nothing else, and a
pair's distance is the difference between the two scores in its home cluster.
How much that distance counts when clusters are linked is a separate number,
the weight the pair shares, with a second-hand score counting half.

Linking. Decided 2026-12-24: Elo with lead size (elo_lead_size). Each pair of
models plays one match, in its home cluster. The lead there decides how much of
a win it is: no lead is a draw, a small one little more, a large one nearly a
full win (LEAD_SLOPE). One rating per model is then fitted to all the matches,
and the value printed is what the published index reports, the share of matches
the model would win against the ranked field.

LINKERS keeps the alternatives it was chosen over, for --compare and --validate.
"""

from __future__ import annotations

import os

# One BLAS thread per process: --validate runs a process per core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, NamedTuple

import numpy as np

import derive_indexes as di

INDEX_KEY = "coding_index"
# Percentages are clamped this far inside 0..100 before the logit, so a 0.0 is
# a very low score rather than minus infinity.
LOGIT_MARGIN = 2.0
# Fewest shared models two benchmarks need before their spreads are compared.
MIN_UNIT_OVERLAP = 6
BOOTSTRAP_ROUNDS = 200
# How fast a lead turns into a win: a lead of x counts 1 / (1 + exp(-LEAD_SLOPE * x)).
# Between the values fitted to how often a lead on some of a pair's shared
# benchmarks holds on the rest: 3.5 over all ranked models, 4.1 over the top 40.
# So a lead of 0.1 is worth 59% of a win, 0.4 81%, 0.7 93%. The order barely depends on it
# (anything from 2 to 8 predicts hidden scores equally well); the size of the
# gaps between ratings does.
LEAD_SLOPE = 3.7


class Group(NamedTuple):
    """The coding group as arrays: models down, benchmarks across, NaN = no score."""

    names: list[str]
    keys: list[str]
    scores: np.ndarray
    trust: np.ndarray  # 1 first-hand, SECOND_HAND_WEIGHT second-hand
    weight: np.ndarray  # shares, summing to 1
    tolerance: np.ndarray
    percent: np.ndarray  # whether the benchmark is a 0..100 score
    published: np.ndarray  # today's index value, NaN when unranked
    bar: float
    transfer_ratio: float


class Direct(NamedTuple):
    """What the home clusters say, one cell per pair of models (0 = no overlap)."""

    distance: np.ndarray  # how far row is ahead of column
    link: np.ndarray  # shared weight, second-hand scores discounted
    shared: np.ndarray  # share of the index's weight both were measured on
    # derive_indexes.py's own evidence, for the "today" rows: per benchmark, its
    # weight spread over its field.
    compared: np.ndarray
    wins: np.ndarray


def load(path: str) -> Group:
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    index = next(i for i in di.INDEXES if i.key == INDEX_KEY)
    factors = di.revision_factors(doc["models"])
    keys = [key for key, _ in index.contributing]
    rows = []
    for model in doc["models"]:
        values = [di.index_score(model, key, factors) for key in keys]
        if any(math.isfinite(value) for value in values):
            rows.append((model["name"], model, values))
    rows.sort(key=lambda row: row[0])
    scores = np.array([values for _, _, values in rows])
    for column, key in enumerate(keys):
        if di.is_lower_better(doc, key):
            scores[:, column] *= -1
    trust = np.array([
        [
            di.SECOND_HAND_WEIGHT
            if math.isfinite(value) and di.is_second_hand(model, key, factors)
            else 1.0
            for key, value in zip(keys, values)
        ]
        for _, model, values in rows
    ])
    weight = np.array([w for _, w in index.contributing], float)
    return Group(
        names=[name for name, _, _ in rows],
        keys=keys,
        scores=scores,
        trust=trust,
        weight=weight / weight.sum(),
        tolerance=np.array([di.tie_tolerance(doc, key) for key in keys]),
        percent=np.array([
            doc["benchmarks"][key].get("range", [0, 100]) == [0, 100]
            and not di.is_lower_better(doc, key)
            for key in keys
        ]),
        published=np.array([
            di.to_number(model["scores"].get(INDEX_KEY)) for _, model, _ in rows
        ]),
        bar=di.evidence_bar(index),
        transfer_ratio=index.transfer_ratio,
    )


# -- clusters and distances ---------------------------------------------------


def maximal_clusters(scores: np.ndarray) -> list[tuple[list[int], np.ndarray]]:
    """Every (benchmarks, models) cluster with at least two models in it.

    The benchmark sets are the models' own measured sets and everything those
    intersect to, which is exactly the family of maximal clusters."""
    measured = np.isfinite(scores)
    closed: set[frozenset[int]] = set()
    for row in {frozenset(np.nonzero(r)[0].tolist()) for r in measured if r.any()}:
        closed |= {row} | {row & other for other in closed}
    closed.discard(frozenset())
    found = []
    for boards in sorted(sorted(b) for b in closed):
        members = np.nonzero(measured[:, boards].all(axis=1))[0]
        if len(members) >= 2:
            found.append((boards, members))
    return found


def board_units(values: np.ndarray) -> np.ndarray:
    """How many of its own points each benchmark puts between the same models.

    Two benchmarks are compared only on models carrying both: the ratio of the
    two spreads there is the exchange rate between them. A least-squares fit
    over all those rates gives one unit per benchmark. A spread over each
    benchmark's own field would not do: Real-SWE is run on frontier models
    only, so its field is narrow and its gaps would be inflated."""
    measured = np.isfinite(values)
    count = values.shape[1]
    rows, rates = [np.full(count, 1e-3)], [0.0]
    for a in range(count):
        for b in range(a + 1, count):
            both = measured[:, a] & measured[:, b]
            if both.sum() < MIN_UNIT_OVERLAP:
                continue
            spread_a, spread_b = (values[both, c].std(ddof=1) for c in (a, b))
            if spread_a <= 0 or spread_b <= 0:
                continue
            row = np.zeros(count)
            confidence = math.sqrt(both.sum() - 1)
            row[a], row[b] = confidence, -confidence
            rows.append(row)
            rates.append(confidence * math.log(spread_a / spread_b))
    return np.exp(np.linalg.lstsq(np.array(rows), np.array(rates), rcond=None)[0])


def standardise(group: Group, scores: np.ndarray) -> np.ndarray:
    values = scores.copy()
    share = (values[:, group.percent] + LOGIT_MARGIN) / (100 + 2 * LOGIT_MARGIN)
    values[:, group.percent] = np.log(share / (1 - share))
    return values / board_units(values)


def home_clusters(
    group: Group, scores: np.ndarray, z: np.ndarray, weight: np.ndarray | None = None
) -> Direct:
    weight = group.weight if weight is None else weight
    size = len(scores)
    gap, link, shared, compared, wins = (np.zeros((size, size)) for _ in range(5))
    for b in range(len(group.keys)):
        has = np.isfinite(scores[:, b])
        if has.sum() < 2:
            continue
        trust = np.where(has, group.trust[:, b], 0.0)
        both = weight[b] * np.outer(has, has)
        discount = weight[b] * np.outer(trust, trust)
        value, raw = np.where(has, z[:, b], 0.0), np.where(has, scores[:, b], 0.0)
        ahead = raw[:, None] - raw[None, :]
        gap += both * (value[:, None] - value[None, :])
        shared += both
        link += discount
        compared += discount / trust.sum()
        wins += (
            discount
            / trust.sum()
            * np.where(np.abs(ahead) <= group.tolerance[b], 0.5, ahead > 0)
        )
    for matrix in (gap, link, shared, compared, wins):
        np.fill_diagonal(matrix, 0.0)
    distance = np.divide(gap, shared, out=np.zeros_like(gap), where=shared > 0)
    return Direct(distance, link, shared, compared, wins)


# -- linkers: one position per model ------------------------------------------


def solve_positions(link: np.ndarray, pull: np.ndarray) -> np.ndarray:
    """Positions p minimising sum link_ij * (p_i - p_j - distance_ij)^2, where
    pull_i = sum_j link_ij * distance_ij. The tiny ridge only fixes the zero."""
    laplacian = np.diag(link.sum(axis=1)) - link
    ridge = 1e-9 * max(link.sum(axis=1).max(), 1e-12)
    positions = np.linalg.solve(laplacian + ridge * np.eye(len(link)), pull)
    return positions - positions.mean()


def least_squares(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    return solve_positions(d.link, (d.link * d.distance).sum(axis=1))


def every_cluster(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """Every maximal cluster votes, each with its own free offset. A pair is
    counted once per cluster that holds it, not once."""
    size = len(scores)
    link, pull = np.zeros((size, size)), np.zeros(size)
    for boards, members in maximal_clusters(scores):
        weight = group.weight[boards]
        score = z[np.ix_(members, boards)] @ weight / weight.sum()
        link[np.ix_(members, members)] += weight.sum() / len(members)
        pull[members] += weight.sum() * (score - score.mean())
    np.fill_diagonal(link, 0.0)
    return solve_positions(link, pull)


def chain(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """Start at the best-connected model; repeatedly place the model best linked
    to those already placed, and never revisit a placement."""
    size = len(scores)
    placed = np.zeros(size, bool)
    positions = np.zeros(size)
    placed[d.link.sum(axis=1).argmax()] = True
    for _ in range(size - 1):
        reach = np.where(placed, -1.0, d.link[:, placed].sum(axis=1))
        new = int(reach.argmax())
        mass = d.link[new] * placed
        if mass.sum() > 0:
            positions[new] = (mass * (d.distance[new] + positions)).sum() / mass.sum()
        placed[new] = True
    return positions - positions.mean()


def strongest_link(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """chain(), but each model hangs off its single broadest overlap."""
    size = len(scores)
    placed = np.zeros(size, bool)
    positions = np.zeros(size)
    placed[d.shared.sum(axis=1).argmax()] = True
    for _ in range(size - 1):
        options = np.where(placed[None, :] & ~placed[:, None], d.shared, -1.0)
        new, anchor = np.unravel_index(options.argmax(), options.shape)
        positions[new] = positions[anchor] + d.distance[new, anchor]
        placed[new] = True
    return positions - positions.mean()


def bradley_terry(wins: np.ndarray, link: np.ndarray, prior: float) -> np.ndarray:
    """derive_indexes.bradley_terry's objective, maximised by Newton steps."""
    size = len(link)
    ability, won = np.zeros(size), wins.sum(axis=1)

    def objective(t: np.ndarray) -> float:
        fit = -(wins * np.logaddexp(0, t[None, :] - t[:, None])).sum()
        return fit - prior * (np.logaddexp(0, -t) + np.logaddexp(0, t)).sum()

    best = objective(ability)
    for _ in range(200):
        chance = 1 / (1 + np.exp(ability[None, :] - ability[:, None]))
        middle = 1 / (1 + np.exp(-ability))
        gradient = won - (link * chance).sum(axis=1) + prior * (1 - 2 * middle)
        curve = link * chance * (1 - chance)
        hessian = (
            np.diag(curve.sum(axis=1) + 2 * prior * middle * (1 - middle)) - curve
        )
        step = np.linalg.solve(hessian + 1e-12 * np.eye(size), gradient)
        scale = 1.0
        while scale > 1e-6 and objective(ability + scale * step) < best - 1e-15:
            scale /= 2
        ability = ability + scale * step
        best = objective(ability)
        if np.abs(scale * step).max() < 1e-8:
            break
    return ability


def elo_lead_size(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """One match per pair, in its home cluster, won by as much as the lead is worth."""
    won = 1 / (1 + np.exp(-LEAD_SLOPE * d.distance))
    return bradley_terry(d.link * won, d.link, prior=0.1)


def plain_elo(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """The same matches with every lead, however small, a full win."""
    won = np.where(np.abs(d.distance) < 1e-9, 0.5, d.distance > 0)
    return bradley_terry(d.link * won, d.link, prior=0.1)


def fewest_contradictions(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """Kemeny: the order contradicting the least home-cluster evidence, by
    insertion search from the least-squares order. A good order, not a proof
    that no better one exists."""
    start = least_squares(group, scores, z, d)
    # Positive where the direct evidence says row belongs below column.
    cost = -d.shared * np.sign(d.distance)
    order = np.argsort(-start, kind="stable").tolist()
    moved = True
    while moved:
        moved = False
        for model in list(order):
            at = order.index(model)
            rest = order[:at] + order[at + 1 :]
            above = np.append(np.cumsum(cost[model, rest][::-1])[::-1], 0.0)
            to = int(above.argmin())
            if above[to] < above[at] - 1e-12:
                order = rest[:to] + [model] + rest[to:]
                moved = True
    positions = np.empty(len(order))
    positions[order] = -np.arange(len(order), dtype=float)
    return positions


def strongest_path(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """Schulze: A leads B if the best chain of cluster wins from A to B is
    stronger than the best one back; a chain is as strong as its weakest link."""
    share = np.divide(
        d.wins, d.compared, out=np.full_like(d.wins, 0.5), where=d.compared > 0
    )
    margin = d.shared * (2 * share - 1)
    path = np.where(margin > 0, margin, 0.0)
    for k in range(len(path)):
        path = np.maximum(path, np.minimum(path[:, k][:, None], path[k][None, :]))
    wins = (path > path.T).sum(axis=1) - (path < path.T).sum(axis=1)
    # Equal win counts are ordered by least squares.
    return wins + 1e-3 * least_squares(group, scores, z, d)


def today_unshrunk(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """derive_indexes.py's fit, without its pull toward the middle."""
    return bradley_terry(d.wins, d.compared, prior=di.BT_PRIOR)


def today(group: Group, scores: np.ndarray, z: np.ndarray, d: Direct):
    """derive_indexes.py's order. Its second-hand discount is min() per pair and
    a product here, so a few neighbours can differ from the published column."""
    covered = np.isfinite(scores) @ group.weight
    keep = covered / (covered + group.transfer_ratio)
    return today_unshrunk(group, scores, z, d) * keep


Linker = Callable[[Group, np.ndarray, np.ndarray, Direct], np.ndarray]
DEFAULT = "elo lead size"
LINKERS: dict[str, Linker] = {
    DEFAULT: elo_lead_size,
    "plain elo": plain_elo,
    "least squares": least_squares,
    "every cluster": every_cluster,
    "chain": chain,
    "strongest link": strongest_link,
    "fewest contradictions": fewest_contradictions,
    "strongest path": strongest_path,
    "today, no shrinkage": today_unshrunk,
    "today": today,
}


def link_all(group: Group, scores: np.ndarray) -> dict[str, np.ndarray]:
    z = standardise(group, scores)
    direct = home_clusters(group, scores, z)
    return {name: fit(group, scores, z, direct) for name, fit in LINKERS.items()}


def ranks(positions: np.ndarray, field: np.ndarray) -> dict[int, int]:
    """Model row -> 1-based rank among the rows in `field`."""
    order = field[np.argsort(-positions[field], kind="stable")]
    return {int(row): place for place, row in enumerate(order, 1)}


def contradicted(positions: np.ndarray, d: Direct, field: np.ndarray) -> float:
    """Share of the home-cluster evidence, by shared weight, a ranking reverses."""
    cell = np.ix_(field, field)
    ahead = positions[field][:, None] - positions[field][None, :]
    against = np.sign(ahead) * np.sign(d.distance[cell]) < 0
    return float((d.shared[cell] * against).sum() / d.shared[cell].sum())


# -- validation ---------------------------------------------------------------

_JOB: tuple[Group, np.ndarray, np.ndarray] | None = None


def _start(group: Group, field: np.ndarray, head: np.ndarray) -> None:
    global _JOB
    _JOB = (group, field, head)


def _masked(job: tuple[int, tuple[int, ...]]):
    """Hide all but `keep` of one model's scores, link, and ask how often the
    linked order gets that model right on the scores it did not see."""
    group, field, head = _JOB
    target, keep = job
    scores = group.scores.copy()
    hidden = [b for b in np.nonzero(np.isfinite(scores[target]))[0] if b not in keep]
    scores[target, hidden] = np.nan
    result = {}
    for name, positions in link_all(group, scores).items():
        hit = {}
        for label, rivals in (("all", None), ("head", head)):
            right = total = 0.0
            for b in hidden:
                rows = np.nonzero(np.isfinite(group.scores[:, b]))[0]
                rows = rows[rows != target]
                if rivals is not None:
                    rows = np.intersect1d(rows, rivals)
                actual = group.scores[target, b] - group.scores[rows, b]
                clear = np.abs(actual) > group.tolerance[b]
                if clear.any():
                    said = positions[target] - positions[rows]
                    right += group.weight[b] * (said * actual > 0)[clear].mean()
                    total += group.weight[b]
            hit[label] = right / total if total else math.nan
        result[name] = (hit["all"], hit["head"], ranks(positions, field)[target])
    return target, result


def validate(group: Group, field: np.ndarray, head: np.ndarray, per_model: int) -> None:
    measured = np.isfinite(group.scores)
    covered = measured @ group.weight
    thin = [set(np.nonzero(measured[i])[0]) for i in field if covered[i] <= 0.42]
    rng = np.random.default_rng(1)
    jobs = []
    for target in np.nonzero(covered >= 0.45)[0]:
        own = set(np.nonzero(measured[target])[0])
        seen = sorted({
            tuple(sorted(int(b) for b in own & other))
            for other in thin
            if group.weight[list(own & other)].sum() >= group.bar
            and group.weight[list(own - other)].sum() >= 0.2
        })
        for pick in rng.permutation(len(seen))[:per_model]:
            jobs.append((int(target), seen[pick]))
    with ProcessPoolExecutor(
        os.cpu_count(), initializer=_start, initargs=(group, field, head)
    ) as pool:
        results = list(pool.map(_masked, jobs, chunksize=4))

    targets = np.array([target for target, _ in results])
    full = {n: ranks(p, field) for n, p in link_all(group, group.scores).items()}
    in_head = np.isin(targets, head)

    def per_target(values: np.ndarray) -> np.ndarray:
        """One mean per model, so a model masked more often does not count more."""
        means = [
            np.nanmean(values[targets == t])
            for t in np.unique(targets)
            if np.isfinite(values[targets == t]).any()
        ]
        return np.array(means)

    print(
        f"{len(jobs)} trials on {len(set(targets.tolist()))} well-measured models, each "
        "cut down to the\nbenchmarks some thinly measured model has.\n\n"
        "right = on the hidden benchmarks, how often the linked order names the winner\n"
        f"head  = the same among the top {len(head)}, the +/- being against {DEFAULT}\n"
        "moved = places a top model lands from its fully measured rank: median, 90%\n"
    )
    print(f"{'linker':24}{'right':>7}{'head':>8}{'vs ' + DEFAULT:>20}{'moved':>12}")
    base = np.array([r[DEFAULT][1] for _, r in results])
    for name in LINKERS:
        everyone = np.array([r[name][0] for _, r in results])
        top = np.array([np.nan if not h else r[name][1] for h, (_, r) in zip(in_head, results)])
        difference = per_target(top - base)
        error = difference.std(ddof=1) / math.sqrt(len(difference))
        moved = np.array([abs(r[name][2] - full[name][t]) for t, r in results])[in_head]
        print(
            f"{name:24}{per_target(everyone).mean():7.1%}{per_target(top).mean():8.1%}"
            f"{difference.mean():+12.1%} +/-{error:4.1%}"
            f"{np.median(moved):7.0f}{np.quantile(moved, 0.9):5.0f}"
        )


# -- reports ------------------------------------------------------------------


def report(group: Group, d: Direct, z: np.ndarray, field: np.ndarray, top: int) -> None:
    clusters = maximal_clusters(group.scores)
    pairs = np.triu_indices(len(field), 1)
    direct = d.shared[np.ix_(field, field)][pairs]
    print(
        f"{len(group.names)} models, {len(group.keys)} benchmarks, {len(clusters)} clusters\n"
        f"{len(field)} ranked models, {len(direct)} pairs of them: "
        f"{(direct > 0).mean():.1%} share a benchmark, median shared weight "
        f"{np.median(direct):.0%}\n"
    )
    positions = LINKERS[DEFAULT](group, group.scores, z, d)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(BOOTSTRAP_ROUNDS):
        weight = group.weight * rng.exponential(size=len(group.weight))
        again = home_clusters(group, group.scores, z, weight / weight.sum())
        place = ranks(LINKERS[DEFAULT](group, group.scores, z, again), field)
        draws.append([place[int(i)] for i in field])
    low, high = np.quantile(np.array(draws), [0.1, 0.9], axis=0)
    spread = {int(i): (low[c], high[c]) for c, i in enumerate(field)}
    now = ranks(group.published, field)
    covered = np.isfinite(group.scores) @ group.weight
    rivals = positions[field].tolist()
    print("range = the rank in 8 of 10 random re-weightings of the benchmarks; it cannot")
    print("see what a benchmark nobody ran on the model would have said\n")
    print(f"{'#':>3} {'today':>5}  {'model':30}{'points':>10}{'range':>9}{'boards':>8}{'weight':>8}")
    for i, place in list(ranks(positions, field).items())[:top]:
        a, b = spread[i]
        others = rivals.copy()
        others.remove(positions[i])
        points = di.expected_win_rate(positions[i], others) * di.SCALE
        print(
            f"{place:3} {now[i]:5}  {group.names[i]:30}{points:10.0f}"
            f"{f'{a:.0f}-{b:.0f}':>9}{np.isfinite(group.scores[i]).sum():8}{covered[i]:8.0%}"
        )


def compare(group: Group, d: Direct, field: np.ndarray, head: np.ndarray, top: int) -> None:
    linked = link_all(group, group.scores)
    places = {name: ranks(p, field) for name, p in linked.items()}
    width = 14
    names = list(LINKERS)
    for part in range(2):
        row = [(n.split(" ", 1) + [""])[part][: width - 1] for n in names]
        print(f"{'':30}" + "".join(f"{cell:>{width}}" for cell in row))
    for i in list(places[DEFAULT])[:top]:
        print(f"{group.names[i]:30}" + "".join(f"{places[n][i]:{width}}" for n in names))
    print("\nshare of direct cluster evidence the ranking contradicts")
    for label, rows in (("all ranked", field), (f"top {len(head)}", head)):
        cells = (contradicted(linked[n], d, rows) for n in names)
        print(f"{label:30}" + "".join(f"{c:{width}.1%}" for c in cells))


def show_pair(group: Group, d: Direct, z: np.ndarray, first: str, second: str) -> int:
    missing = [n for n in (first, second) if n not in group.names]
    if missing:
        print("Error: no coding score for " + ", ".join(missing), file=sys.stderr)
        return 1
    a, b = group.names.index(first), group.names.index(second)
    boards = np.nonzero(np.isfinite(group.scores[a]) & np.isfinite(group.scores[b]))[0]
    positions = LINKERS[DEFAULT](group, group.scores, z, d)
    chance = 1 / (1 + math.exp(positions[b] - positions[a]))
    if not len(boards):
        print(f"No shared benchmark. Linked through others: {first} wins {chance:.0%}")
        return 0
    members = np.nonzero(np.isfinite(group.scores[:, boards]).all(axis=1))[0]
    weight = group.weight[boards]
    score = z[np.ix_(members, boards)] @ weight / weight.sum()
    print(f"Home cluster: {len(boards)} benchmarks, {len(members)} models, {weight.sum():.0%} of the weight")
    for board in boards:
        print(f"  {group.keys[board]:26}{group.scores[a, board]:8.1f}{group.scores[b, board]:8.1f}")
    print("\nRanking inside it")
    for place, m in enumerate(np.argsort(-score, kind="stable"), 1):
        mark = "  <--" if members[m] in (a, b) else ""
        print(f"  {place:3} {group.names[members[m]]:30}{score[m] - score.max():8.2f}{mark}")
    print(f"\n{first} against {second}: {d.distance[a, b]:+.2f} in this cluster; "
          f"wins {chance:.0%} after linking all clusters")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("json_file", nargs="?", default=str(di.DEFAULT_LLM_JSON))
    parser.add_argument("--top", "-t", type=int, default=30, help="rows to print (default 30)")
    parser.add_argument("--head", type=int, default=40, help="size of the 'head' group (default 40)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="ranks under every linker")
    mode.add_argument("--pair", nargs=2, metavar=("A", "B"), help="the cluster two models share")
    mode.add_argument("--validate", action="store_true", help="hide scores and check each linker")
    args = parser.parse_args()

    group = load(args.json_file)
    covered = np.isfinite(group.scores) @ group.weight
    # The field today's index ranks, so the two orders are over the same models.
    field = np.nonzero((covered >= group.bar) & np.isfinite(group.published))[0]
    head = field[np.argsort(-group.published[field], kind="stable")][: args.head]
    z = standardise(group, group.scores)
    direct = home_clusters(group, group.scores, z)
    if args.pair:
        return show_pair(group, direct, z, *args.pair)
    if args.validate:
        validate(group, field, head, per_model=6)
    elif args.compare:
        compare(group, direct, field, head, args.top)
    else:
        report(group, direct, z, field, args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
