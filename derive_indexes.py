#!/usr/bin/env python3
"""Compute the derived index columns in llm.json from the benchmarks they
aggregate: the Coding index from the coding benchmarks, the Tooling index from
the agentic tool-use benchmarks, the Knowledge index from the knowledge and
reasoning benchmarks, the Vision index from the multimodal ones, the Trust
index from the honesty, grounding and instruction-compliance ones, the Security
index from the offensive-security ones, the Gaming index from the boards for
making games and 3D assets -- and, from four of those, the overall OpenBench
Index (see OPENBENCH_INDEX), a fixed weighted mean rather than a fit.

Unlike every other column, a derived index is not scraped: it is computed from
scores already in llm.json, so it has to be recomputed whenever any of them
changes (update-all does this after the scrapers have run).

The method is Elo with lead size. Which benchmarks a model was run on is ragged
-- no two models have the same set -- so models are only ever compared on what
they share:

  * Every pair of models with a benchmark in common plays one match, on all the
    benchmarks both carry and no others. Each model's score in that match is the
    weighted mean of its results there, with the reliability weights from
    INDEXES, and the difference between the two is the lead. Nothing is imputed:
    a benchmark only one of them ran takes no part, and a benchmark a model
    never ran cannot move it in either direction.
  * Averaging needs a common unit, which raw scores do not have: five points on
    one benchmark are not five points on another. common_units() supplies it. A
    percentage goes through a logit (90 to 95 halves the failures, 50 to 55 does
    not), and each benchmark is then divided by how far it spreads the same
    models compared with the others. That is measured on shared models too, so a
    board only frontier models sit cannot inflate its own gaps.
  * The size of the lead decides how much of a win it is. No lead is a draw, a
    small one a little more than half a win, a large one nearly a whole one:
    1 / (1 + exp(-LEAD_SLOPE * lead)). One constant serves every index, because
    it sets how far apart the values are and hardly their order.
  * A match counts by the share of the index's weight the two models share, so a
    pair compared on eight benchmarks outweighs one compared on a single one. A
    benchmark where either score is second-hand -- a model card, an aggregator,
    a compilation, a hand entry -- adds SECOND_HAND_WEIGHT of its weight to that.
  * One rating per model is then fitted to all the matches at once (elo()).
    Models that share nothing are placed through the opponents they have in
    common, which is what turns many separate comparisons into one ranking.
  * One exception to "nothing is imputed" is a benchmark that re-ran itself: a
    model measured on the retired board only may have that score carried onto the
    current board's scale (REVISION_FALLBACKS), and only once enough models sit
    on both boards to fit the conversion. That is a measurement moved between
    scales rather than a value made up, and every such value is named in the
    model's index_coverage record, so the page says so wherever it is used.
  * A benchmark nobody can be compared on (fewer than two scored models) is left
    out of the total before the shares are taken, so it dilutes nobody.
  * A model measured on less than MIN_SCORED_FRACTION of the index's weight is
    left unranked (null) rather than scored. The bar is about how much of the
    construct was covered, not about statistical confidence.

A rating is not pulled toward the middle for resting on few benchmarks. That
used to be done here, and hiding known scores showed it costing accuracy: a
model cut down to a few of its benchmarks landed further from its real place
with the pull than without it. What a thin value gets instead is two notes that
never change it (index_notes()), shown where the value is read:

  * its rank range: where it lands when the benchmark weights are shuffled;
  * outside evidence: the rank its results on benchmarks that are NOT in the
    index point to. When a value resting on less than half of the index's weight
    sits clearly above that, it is marked for a second look.

A rating is a log-odds and means nothing on its own, so what the column reports
is what it predicts: the share of matches the model would be expected to win
against the ranked field, drawn one opponent at a time. That is a real quantity
with a scale of its own -- 0.5 is "as good as the middle of the field", 0.9 is
"wins nine of ten" -- and it is the same quantity in every index, so Coding and
Tooling can be read side by side. It is multiplied by SCALE and rounded, so a
model scores something like 89136 rather than 89.1, which keeps neighbouring
models apart. Two models can still share a value when they are closer than SCALE
can separate; reporting an order there would be inventing precision.

Because the win rate is taken against the current field, every model's value
can move when a model or a score is added. That also means null is a real
result here, so -- unlike the scrapers, which never overwrite a value with null
because a source can drop out for a day -- this script does clear a value (and
its date) when a model no longer qualifies.

The field being ranked is every model in the file, the closed reference rows
(see _reference.py) included. They are hidden from the table by default but
they are not hidden from the arithmetic: an index is "how good is this model
among the ones we have measured", and a reader comparing an open model with the
frontier is asking about one field, not two. So a reference row moves the
ranking exactly as any other model does, and an open model's value can move
when one is added -- which is already true whenever any model is added, and is
the paragraph above.

No leaderboard publishes these columns, so a value is attributed to the page
that documents how it is derived: the first URL the column declares in llm.json
(a section of this repository's README).

Default is a dry-run; pass -w/--write to persist changes (same convention as
update.py and prune.py).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

# The matrices here are a few hundred rows across, and the indexes are fitted in
# worker processes side by side, so one BLAS thread each is the fast setting.
# Read by numpy as it loads, hence before the import.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import _history
import _rankings
from _reference import apply_reference_flags
from _precedence import RANK_CURATED, source_rank
from _scores import stamp_score_updated
from _timing import report

DEFAULT_LLM_JSON = Path(__file__).resolve().parent / "llm.json"
JSON_DUMP_KWARGS = {"indent": 2, "ensure_ascii": False}

# How fast a lead turns into a win: a lead of one unit, about how far a typical
# benchmark spreads the field, counts as 1 / (1 + exp(-3)) = 95% of one, half a
# unit as 82%. Asked how often leads on half of an index's benchmarks held on the
# other half, the four capability indexes answered 2.7 to 3.9. The order hardly
# depends on it -- 2 and 8 predict hidden Coding scores equally well -- so it is a
# constant rather than something to re-measure. Trust answered 0.8: its members
# disagree, so its gaps read as more certain here than they are. See README, "How
# far one benchmark speaks for the others".
LEAD_SLOPE = 3.0


class IndexDef(NamedTuple):
    """One derived column: the key it fills, the page a value cites when
    llm.json declares no URL for the column (there is no leaderboard behind a
    derived score, so the source is the README section documenting the method),
    and the contributing benchmarks with their reliability weights. Weights are
    relative, so only their ratios matter; scale them all and the ranking does not
    move, because live_benchmarks() divides them by their own total before
    anything reads them.

    `min_scored_fraction` overrides MIN_SCORED_FRACTION for this index alone,
    where its coverage clusters fall elsewhere (see evidence_bar()). None, the
    default, means the shared bar.
    """

    key: str
    fallback_source_url: str
    contributing: list[tuple[str, float]]
    min_scored_fraction: float | None = None


# The derived columns this script fills, in the order their score keys are
# kept in each model's maps. Label, description and icon live in llm.json like
# every other benchmark's.
INDEXES: list[IndexDef] = [
    IndexDef(
        key="coding_index",
        fallback_source_url="https://github.com/dgrieser/ai-bench#coding-index",
        contributing=[
            # DeepSWE, FrontierSWE, FrontierCode and SWE-Marathon each keep a
            # column per published revision, and only the current one is
            # aggregated -- the same treatment terminal_bench_2_0 already gets
            # beside terminal_bench_2_1 and terminal_bench_4_1. A superseded
            # revision measured a
            # different task set, so it compares a model against a
            # field that no longer exists; aggregating both would also count
            # the benchmark twice for whoever was re-run and once for everyone
            # else. The archived columns stay visible in the table.
            # Real-SWE 1.1 (25 tasks, 16 tracked models) since 2026-10-30; 1.0
            # (10 tasks, 5 models) is archived and not aggregated -- 1.1 covers
            # more than three times the field, so the current release alone.
            ("real_swe_1_1", 1.0),
            # 0.6: the group's narrowest head (4.6 points between the best
            # model and the fifth, against Real-SWE's 15.0) on a board the rest
            # of the group predicts well -- 0.85 Spearman with SWE-bench
            # Verified, 0.82 with FrontierCode 1.1, 0.81 with Terminal-Bench
            # 4.0 -- and 6 of its 18 values are not the maintainers' own runs.
            #
            # 0.35 since 2026-10-03, from 0.6: at 29 scored models it agrees
            # least with the rest of the group of any frontier member -- 0.73
            # Spearman against the index, 0.35 against Terminal-Bench 2.1,
            # 0.46 against FrontierSWE 2.0, 0.50 against SWE-Marathon -- on a
            # 6.8-point head, and 11 of its values are not the maintainers'
            # own runs.
            ("deepswe_1_1", 0.35),
            ("frontierswe_2_0", 0.9),
            # FrontierCode enters through its Extended board, the full
            # 150-task set, and not through Main, the 100 hardest of those same
            # tasks. The two are one set of runs scored twice and they rank the
            # same field almost identically (Spearman 0.99 over the 18 models on
            # both, 3 discordant pairs in 153), so aggregating both would spend
            # two slots on one measurement; Extended is the one kept because it
            # is the larger sample of the two. frontiercode_1_1 stays a column
            # in llm.json, scraped and rendered like any other -- it is simply
            # not voted on here, the way frontiercode_1_0 is not. See README,
            # "FrontierCode Extended in the coding group".
            #
            # 0.8 since 2026-10-03, down from 0.9: its head has closed to 4.6
            # points between the best model and the fifth, and it ranks the 9
            # models it shares with FrontierSWE 2.0 at 0.97 -- the pair was
            # spending 1.8 on what is close to one ranking of the frontier.
            # FrontierCode 2.0 (2026-10-27) rebuilt the suite as 132 tasks on
            # one board and retired 1.1, so it takes 1.1 Extended's 0.8. It
            # scores 20 tracked models against 1.1 Extended's 27; the rest keep
            # their FrontierCode evidence through REVISION_FALLBACKS, which
            # carries a 1.1 Extended score onto 2.0's scale (16 models sit on
            # both) for a model 2.0 has not run.
            #
            # 1.0 since 2026-11-03, level with Real-SWE: Artificial Analysis
            # now runs 2.0 itself (its model pages outrank Cognition's board),
            # which took the column from 20 scored models to 48, 44 of them
            # AA-run, an independent second run that agrees with Cognition's
            # within about a point at the head (Opus 5.5 46.4 vs 45.5). 0.95
            # with the index. Not above the top rung: its head is still 5.8
            # points, and it ranks FrontierSWE 2.0's models at 0.93. With
            # 2.0 this wide, only 6 models still reach it through the 1.1
            # Extended fallback.
            ("frontiercode_2_0", 1.0),
            # Long-horizon execution adds useful coverage, but 20 distinct
            # tasks warrant less influence than the larger frontier boards.
            # 0.75 since 2026-10-03, up from 0.65: 16 scored models where it
            # had 12, 15 of them first-party. The 27.1-point head that raise
            # was argued on is one model-card claim (step-5-preview, 72.7,
            # 21 points above the board's best run); the board's own top five
            # span 8.2 points, on 20 tasks where one task is 5 points. So 0.5
            # since the second pass the same day: level with Vibe Code Bench,
            # under the large frontier boards, which is what 20 tasks with a
            # one-task gap between neighbours warrant.
            #
            # 1.2 since 2026-11-27, taking 1.1's 0.5: the site made it the
            # current board and archived 1.1. It scores 13 tracked models
            # against 1.1's 25, with no REVISION_FALLBACKS entry (see there),
            # so the 1.1-only models lose their SWE-Marathon evidence; none of
            # them drops below the evidence bar for it.
            ("swe_marathon_1_2", 0.5),
            # Terminal-Bench is the one family aggregated twice over. 4.0 is
            # the current release; 2.1 stays in because it is not a superseded
            # revision in the sense above -- it is a separate series -- but
            # only as coverage. 4.0 stays at 0.85, a rung under Real-SWE: AA
            # now runs it across its field, 85 scored models where it had 32,
            # 84 of them AA-run, with a live 7.5-point head, but it is the
            # least software-engineering-shaped of the frontier members --
            # terminal agency rather than repository work -- and it carries
            # 1.0 in the tooling group, where that is the construct. 2.1 is
            # down to 0.25 (from 0.4) since 2026-10-03: it has saturated (91.4
            # at the top, 3.8 points to the fifth), and with 4.0 that wide it
            # is no longer the coverage backbone it was kept for.
            #
            # 4.1 since 2026-11-27: AA's Intelligence Index v5.0.2 replaced
            # 4.0 with it and re-graded its existing runs under 4.1's hardened
            # verifiers (the same 66 tasks), so the model pages now carry both
            # and the column moved with them, at 4.0's weight. A model with 4.0
            # alone reaches it through REVISION_FALLBACKS.
            ("terminal_bench_4_1", 0.85),
            # 2.1 at 0.15 since 2026-12-28, from 0.25: still saturated, and 4.1
            # now reaches 24 of the 29 models added in December, so less of the
            # field depends on it.
            ("terminal_bench_2_1", 0.15),
            # The only member that measures building rather than maintaining:
            # every other board here sets its tasks inside a repository that
            # already works, and this one hands the model a specification for a
            # web application and has a browser agent drive whatever it
            # deploys. 0.75 prices it level with the SWE Atlas tracks and a
            # rung under Terminal-Bench 4.0: the group's provenance-and-
            # coverage argument, minus a head discount.
            #
            # For it: Vals runs all 96 rows itself -- 88 in OpenHands, 8 in the
            # vendor harness the row names -- publishes a standard error per
            # cell and holds out 50 of the 100 specifications, which is the
            # provenance Real-SWE is trusted for; 35 of those rows are models
            # in this file, every one an OpenHands row, which is the widest
            # field of any frontier agentic board here -- FrontierCode Extended
            # and DeepSWE have 18, SWE-Marathon 12, FrontierSWE 8, Real-SWE 5
            # -- and it spreads them over 0 to 90.3, where the boards below
            # saturate. Against it: 5.6 points separate the best model from the
            # fifth, the same narrow head that holds DeepSWE at 0.6, and one
            # harness for nearly everyone measures a model-in-OpenHands rather
            # than a model.
            #
            # Redundancy argues neither way. Its highest Spearman against a
            # member with power is 0.908 with SWE-bench Verified over 30 models
            # and 0.882 with SciCode over 34, both of which sit at the bottom
            # of this list precisely because they are saturated, and it reads
            # 0.858 against FrontierCode Extended and 0.815 against
            # Terminal-Bench 4.0. The 0.93s against the SWE Atlas tracks are 12
            # and 9 models wide and carry no weight. Nothing here is the
            # near-copy that cut Terminal-Bench 2.1 to 0.4 (0.91 against 4.0)
            # or kept FrontierCode Main out (0.99 against Extended).
            #
            # The index is insensitive to the exact number: anywhere in
            # 0.55-1.0 the same 4 models join the ranked field and the same 5
            # -- Command A+, both Devstrals, GLM 4.7 and MiMo V2 Flash, none of
            # them scored here -- fall under the evidence bar the new weight
            # lifts. See README, "Why Vibe Code Bench enters at 0.75".
            #
            # 0.5 since 2026-10-03: the head has saturated -- 92.4 at the top
            # and 2.8 points to the fifth, half the 5.6 that priced it at 0.75
            # -- and it swaps rungs with ProgramBench, the other construction
            # board, which now has the width and the head this one has lost.
            #
            # 1.1.1 since 2026-11-27, at 1.1's weight: Vals superseded 1.1 with
            # it (upgraded grader, every substep must pass, ambiguous tests
            # fixed) and archived 1.1. 41 models here are scored on it, every
            # one also on 1.1, which keeps 63; the other 22 reach it through
            # REVISION_FALLBACKS. The re-grade spread the head back out (83.5
            # at the top, 4.9 points to the fifth, against 1.1's 2.8), which
            # argues for more than 0.5, but the weight is left where it was
            # priced until the head has held up past one board refresh.
            # 0.6 since 2026-12-28. The condition above is met: a month on,
            # 1.1.1 has 54 models here where it had 41, every one Vals' own
            # run, and the head has held (4.7 points to the fifth).
            ("vibe_code_bench_1_1_1", 0.6),
            # 0.3 since 2026-10-03, from 0.4: 55 scored models and not one
            # first-party value -- llm-stats, benchlm and model cards under
            # whatever harness each lab chose, which do not agree with each
            # other (a Qwen3.5 at 80.3 above most of the frontier).
            # The public split since 2026-11-27: the column now says which
            # split it holds (Scale's released dataset, ScaleAI/SWE-bench_Pro,
            # is the 731-task public set), and swe_bench_pro -- reports that
            # do not say -- is carried onto it through REVISION_FALLBACKS. Most
            # cards print both labels at one value, so the factor sits near 1.
            # 0.2 since 2026-12-28: still not one first-party value, and V2
            # Hard below measures the same work under Scale's own protocol.
            ("swe_bench_pro_public", 0.2),
            # Not swe_bench_pro_hard_2_0 (0.2 until 2027-01-02), SWE-Bench Pro
            # V2's 51-task Hard subset. It entered agreeing 0.71 with this
            # index; over 16 models that is now 0.36, and the top half of them
            # sits within 10 points, about five of its tasks. What it still
            # adds to a comparison is mostly chance. Nobody's rank rests on it.
            # 0.25 since 2026-10-03, from 0.4: saturated (92.4 at the top, 3.0
            # points to the fifth) and the group's least related member -- 0.1
            # to 0.3 Spearman against the frontier agentic boards.
            # 0.15 since 2026-12-28: 2.3 points to the fifth.
            ("livecodebench", 0.15),
            ("scicode", 0.35),
            ("swe_bench_multilingual", 0.3),
            # SWE Atlas contributes all three of its tracks since 2026-10-03,
            # 1.55 between them -- about the 1.5 the family carried on two.
            # Test Writing was left out while it ranked the field 0.955 with
            # Codebase Q&A, a second copy of a column already here; on the
            # current file the three pairs sit at 0.86-0.87, so no track
            # repeats another any more, and Test Writing has the widest head of
            # the three (25.5 points to the fifth against Q&A's 3.3). Q&A, the
            # widest field (27 models) with the narrowest head, takes 0.55;
            # Refactoring, the track that edits code, 0.6; Test Writing, on 11
            # models, 0.4. See README, "Why SWE Atlas contributes two tracks".
            #
            # Since 2026-11-27 the weights sit on Scale's v1.1 columns (the
            # same 284 tasks, every model re-run with a new judge; 32 models
            # per track, where v1.0 had 21/12/11), with v1.0's legacy boards
            # carried onto them by REVISION_FALLBACKS. Not aggregated: the
            # v1.1 Overall table (swe_atlas_1_1), the mean of the three tracks
            # already here, and AA's SWE-Atlas-QnA-AA (swe_atlas_qna_aa), a
            # second judging of the same 124 Q&A tasks -- either would count a
            # track twice for every model on both.
            # The family is 1.25 since 2026-12-28, from 1.55. The wider v1.1
            # field undoes the 2026-10-03 argument for Test Writing: it ranks
            # 33 models 0.92 with Refactoring and its head has closed to 2.2
            # points, so it is back to being close to a second copy. Q&A agrees
            # least with the index (0.66). Refactoring, the track that edits
            # code, keeps 0.6.
            ("swe_atlas_qna_1_1", 0.4),
            ("swe_atlas_rf_1_1", 0.6),
            ("swe_atlas_tw_1_1", 0.25),
            # ProgramBench rebuilt from its binary: the agent gets a
            # reference executable and its documentation, nothing else, and has
            # to produce a codebase whose behaviour matches across 200 tasks
            # from compact CLI tools up to FFmpeg, SQLite and the PHP
            # interpreter. The column stores Almost Resolved, at least 95% of a
            # task's behavioural tests passing, which is the looser of the two
            # readings the board publishes; the authors' primary metric,
            # Resolved, needs every test to pass and is close to the floor --
            # 14 of the same 22 models at zero -- so it ranks the top few and
            # calls everything below them equal. Almost separates the same
            # field over 0 to 53.5, and the column is named for the reading it
            # stores so the two are never confused.
            #
            # For it: the widest head in the group, 37.0 points between the
            # best model and the fifth against FrontierSWE 2.0's 39.6 and
            # Terminal-Bench 4.0's 20.2, on a board nothing is near saturating;
            # two sources, the benchmark's own leaderboard at rank 2 and Vals'
            # wider re-run beneath it; and a tie share of 3.9% overall and 7.6%
            # among the open-weight models, which is better than Terminal-Bench
            # 4.0 manages at 0.85.
            #
            # Against it: 22 scored models is mid-field here, and it agrees
            # with Vibe Code Bench at 0.922 over all 22 -- the highest
            # well-powered correlation between any two members of this group
            # outside the Terminal-Bench family. Both ask a model to build
            # rather than maintain, so that is one construct measured twice,
            # and the second member takes the discount the same way
            # terminal_bench_2_1 does beside 4.0. 0.5 against Vibe Code's 0.75
            # gives the pair 1.25 of 9.65, the same share the Terminal-Bench
            # pair carries, which is the most any single construct is allowed
            # here.
            #
            # The band is wide: every weight from 0.3 to 0.57 produces exactly
            # the same ranked field, because the evidence bar crosses 1.70 at
            # 0.294 -- taking Gemma 4 31B, gpt-oss-120b, MiniCPM5 2B and Qwen3
            # Coder Next, none of them scored here -- and does not reach the
            # next group until 0.572. So 0.5 is chosen on merit inside a band
            # where merit is the only thing left to choose on. See README,
            # "Why ProgramBench enters at 0.50".
            #
            # 0.9 since 2026-10-03, level with FrontierSWE 2.0: 31 scored
            # models where it had 22, 30 of them first-party, and still the
            # widest head in the group at 31.0 points. It now leads the
            # construction pair, and Vibe Code Bench, saturated, takes the
            # discount instead -- 1.4 for the pair, 14.9% of the group, a
            # little above the Terminal-Bench pair's 1.10. Every weight from
            # 0.5 to 0.94 ranks the same field; from 0.95 up, 16 more models
            # fall under the evidence bar.
            ("programbench_almost", 0.9),
            # Not kernelbench_hard (0.4 until 2026-12-28), the one column that
            # measured making code fast. The site retired the deck on
            # 2026-11-23, so its 9 models here are all it will ever have; over
            # those nine it is unrelated to the rest of the group (-0.05
            # Spearman), and its 0.4 raised the evidence bar for every model
            # that can no longer be run on it. kernelbench_mega, the live
            # successor, is still one problem, so one run per model: revisit
            # when that deck grows. See README, "The December
            # 2026 re-weighting".
            # 0.1 since 2026-10-03, from 0.15: 96.4 at the top.
            ("swe_bench_verified", 0.1),
            # Added 2026-10-30 (docs/benchmark-candidates-2026-10.md). ALE-Bench
            # is scored on a contest performance rating rather than pass/fail,
            # so it does not saturate: 51 tracked models, 38 open, read off
            # Epoch's copy of Sakana's board, 0.88 with this index. 0.4, the
            # weight KernelBench Hard entered at.
            ("ale_bench", 0.4),
            # Building a whole library from a spec, which nothing else here
            # measures -- but every value is a lab self-report and the harness
            # runs from an in-house loop to Claude Code, so it enters low.
            ("nl2repo", 0.25),
            # SWE-sweep at 0.8 since 2026-12-18: an editorial weight, set by
            # the maintainer of this index because the board's ranking matches
            # their own experience of these models in daily use. It is not
            # derived from the numbers below, and coverage is deliberately not
            # an argument either way: how many models a board has scored is a
            # snapshot that changes from one refresh to the next.
            #
            # What the weight rests on. The construct is one no other member
            # measures: the agent gets a repository and no issue text, and has
            # to find the bugs before it can fix them. Every run is the
            # maintainers' own, in one harness (mini-SWE-agent), graded by
            # hidden fail-to-pass tests, and a patch that breaks the repo's own
            # test suite zeroes that repository. Its head is wide (12.9% at the
            # top against 8.9% for the fifth on 2026-12-18), and it is the least
            # redundant member at that rung: Spearman 0.78 against this index
            # (the same as SWE-Marathon 1.2 and DeepSWE 1.1), where the members
            # at 0.85-1.0 sit at 0.95-0.98.
            #
            # 0.8 puts it a rung under FrontierSWE 2.0 and ProgramBench (0.9),
            # level with nothing above it. Measured on 2026-12-18 (the effort
            # rule in _effort.py applied): the largest move is 6 places, almost
            # all of it among the closed reference rows (GPT-6.2 Astra #10->#8,
            # GPT-5.6 Luna #47->#41); among open-weight models MiniMax M3.1
            # Flash moves #42->#45, and the heavier group pushes Ling 3.0 Flash
            # Fin under the evidence bar. See README, "SWE-sweep enters at 0.8".
            ("swe_sweep", 0.8),
        ],
    ),
    IndexDef(
        key="tooling_index",
        fallback_source_url="https://github.com/dgrieser/ai-bench#tooling-index",
        contributing=[
            # Weights re-measured 2026-12-28; README, "Tooling Index", has the
            # table and the numbers behind every rung. The rule of that pass:
            # a board new models still reach keeps or gains weight, one that
            # has stopped growing falls to coverage -- but stays, because the
            # small open models are ranked here on nothing else.
            #
            # AutomationBench-AA is the anchor since 2026-10-03: AA replaced
            # tau3 Banking with it in Intelligence Index v4.3 (2026-09-07), so
            # it is the AA-run tool-use board every new model gets -- 85 scored,
            # all AA-run, a 9.0-point head on a held-out set -- and it ranks
            # the 75 models on both 0.88 with tau3 Banking. tau3 Banking is
            # rarely run for new models (6 of the 70 added since October have
            # it, none of December's), so it stays, at 0.4 below, as coverage
            # for the 102 it scored.
            #
            # 1.5 since 2026-12-19, in 1.0's place: Intelligence Index v5.1
            # moved AutomationBench-AA to 1.5 (100 private tasks, three runs
            # each, "not directly comparable" with 1.0.x) and the model pages
            # carry only 1.5 now. 65 tracked models on 1.5, 63 of them on 1.0
            # too, ranking them alike (0.95 Spearman), so a model on 1.0
            # alone reaches it through REVISION_FALLBACKS. A 6.9-point head
            # against 1.0's 9.0, 0.90 with this index.
            ("automation_bench_aa_1_5", 1.0),
            # Level with the anchor, as in the coding group: 85 scored models,
            # 84 AA-run, with a live 7.5-point head on AA's own harness. 2.1, saturated, is coverage at 0.2.
            # 4.1 since 2026-11-27, in 4.0's place: see the coding group.
            ("terminal_bench_4_1", 1.0),
            # 0.5 since 2026-12-28, from 0.8: 1.5 points between the best model
            # and the fifth, and 3 of the 70 models added since October on it.
            ("toolathlon", 0.5),
            # AA's two office-work boards share 0.7, which GDPval-AA held alone
            # until 2026-12-28. They rank the 113 models on both at 0.98, so
            # they are one measurement and get one slot. AA-Briefcase is the
            # live one: a component of the Intelligence Index, on 22 of
            # December's 29 models where GDPval-AA, dropped from that index in
            # v5.0, is on 2. Briefcase takes the larger half; GDPval-AA keeps
            # 0.3 for the models only it has scored. No REVISION_FALLBACKS
            # entry: they are two benchmarks, not two revisions.
            ("aa_briefcase", 0.4),
            ("gdpval_aa", 0.3),
            # Down from 0.7 on 2026-12-28: 14 models, one added since October.
            ("mcp_atlas", 0.5),
            # Down from 0.6 on 2026-12-28: 26 models, two added since October.
            ("itbench_aa", 0.5),
            # Down from 0.5 on 2026-12-28: frozen coverage, see the anchor
            # above.
            ("tau3_bench_banking", 0.4),
            # Down from 0.45 on 2026-12-28: 9 of its 37 values are first-hand.
            ("bfcl_v4", 0.35),
            # Long-horizon computer work for professional clients, admitted
            # now that 21 tracked models carry it (it was held out at 8).
            # ALE v1.1 (122 tasks) is the current board and takes the 0.35. It
            # scores 12 tracked models against v1.0's 23; the others are
            # carried onto v1.1's scale by REVISION_FALLBACKS (7 models sit on
            # both), so none loses ALE evidence.
            # 0.5 since 2026-12-28: v1.1 now scores 22 of ours itself, 20 of
            # them first-hand and 13 added since October, with 15 more carried
            # over.
            ("agents_last_exam_1_1", 0.5),
            # Not run for new models and 0.96 with 2.1 below; kept as coverage.
            ("terminal_bench_hard", 0.25),
            ("terminal_bench_2_1", 0.2),
            ("tau2_bench_telecom", 0.15),
            ("ifbench", 0.15),
            # Added 2026-10-30 (docs/benchmark-candidates-2026-10.md).
            # APEX-Agents: professional-services work in simulated apps, 46
            # tracked models off Mercor's board (via Epoch) with card and
            # llm-stats fill, a 13.8-point head, 0.82 with this index.
            # 1.1 since 2026-11-27: Mercor re-graded its board as 1.1 on
            # 2026-09-08 and the column had been mixing both. 1.0 (pre-switch
            # self-reports only) reaches it through REVISION_FALLBACKS.
            ("apex_agents_1_1", 0.5),
            # A simulated year of running a business: the only member that
            # tests coherence over thousands of steps. Scored in dollars and
            # noisy run to run, 27 models, so below the anchors.
            ("vending_bench_2", 0.35),
            # Claw-Eval's official General-split score, from the cards' eval
            # results: self-reports, but of one published number.
            ("claw_eval", 0.3),
            # Not tau2_bench_retail and tau2_bench_airline (0.2 each until
            # 2027-01-02). Every value is a lab's own, no model added since
            # November has either, and over their 13 and 14 models they agree
            # 0.33 and 0.42 with the rest of this index, 0.29 with each other.
        ],
    ),
    IndexDef(
        key="knowledge_index",
        fallback_source_url="https://github.com/dgrieser/ai-bench#knowledge-index",
        contributing=[
            # AA-Omniscience v1.1 (3,000 questions, from v1's 6,000) alone since
            # 2027-01-02, with v1 carried onto it by REVISION_FALLBACKS. Until
            # then both were members at 0.5: AA runs new models on v1.1 only and
            # never re-ran most old ones, so a quarter of the pairs of a
            # December model and an older one shared nothing at all, and the 53
            # models on both counted it twice. The two rank those 53 at 0.95.
            # 0.5 and not the 1.0 the pair held: that is what it already
            # counted for the 149 models on one version, and at 1.0 the index
            # calls hidden benchmarks right 1.4 points less often (+-0.4).
            ("aa_omniscience_1_1", 0.5),
            # 0.7 since 2026-12-28, from 0.9: AA replaced it with HLE-Diamond
            # in the Intelligence Index, so 2 of December's 29 models have it.
            # What it gives up goes to HLE-Diamond below; the two rank 19
            # shared models at 0.91.
            ("hle", 0.7),
            # CritPt v2's hard subset (40 of 70 research-physics challenges,
            # code-execution tool, official grading server), since 2026-11-03.
            # A component of AA's Intelligence Index v5.0 and the knowledge
            # column AA keeps running: 46 models, a 9.5-point head, 0.95 with
            # this index, HLE and both FrontierMath columns against 0.91 with
            # Coding -- the tool is how the physics is worked, not what is
            # measured. The full 70-challenge set (critpt_2_0) is the same runs
            # scored over more tasks (0.99 Spearman), on 26 models with an
            # 83-point top, so it takes no slot of its own.
            ("critpt_hard_2_0", 0.6),
            # FrontierPhysics, the agentic physics-research tasks that replaced
            # CritPt v2 Hard in AA's Intelligence Index v5.1 (December 2026).
            # 45 tracked models, 44 of them on CritPt v2 Hard too (0.92
            # Spearman), an 11.3-point head but a median of 3.1: below the
            # frontier nearly every open model sits on the floor, so it sorts
            # the top and says little under it. 0.3 on that thin evidence,
            # beside CritPt v2 Hard, which AA still reports for the models it
            # runs; raise it, and lower CritPt v2 Hard, as AA re-runs the field.
            # 0.4 since 2026-12-28, taking CritPt v2 Hard to 0.6: 18 of
            # December's 29 models have it, and the two rank the 50 on both at
            # 0.91.
            ("frontierphysics", 0.4),
            # CritPt v1 (no tools), which AA no longer runs: 0.3 since
            # 2026-11-03, from 0.6, kept as frozen coverage for the 123 models
            # it scored that v2 has not -- the way Terminal-Bench 2.1 sits
            # beside 4.0. Not converted onto v2's scale: the two differ in
            # tool access as well as revision, so a fitted factor would be
            # fitting one regime to the other.
            # 0.2 since 2026-12-28: no December model has it.
            ("critpt", 0.2),
            # Down from 0.5 on 2026-12-28: saturated, and AA has retired it.
            ("mmlu_pro", 0.4),
            # Down from 0.4 on 2026-12-28: saturated, and AA has retired it.
            ("aime_2025", 0.3),
            ("gpqa_diamond", 0.3),
            # 0.3 on thin evidence rather than weak signal: the least saturated
            # knowledge column (24.6 points between first and fifth) and only
            # 0.78 with hle on the models both carry, but 9 models, 3 of them
            # open-weight, from one source. Raise it once others report it.
            # 0.5 since 2026-12-28: others have reported it -- 29 models, where
            # it had 9 -- and it keeps a 9.5-point head.
            ("hle_diamond", 0.5),
            # Added 2026-10-30 (docs/benchmark-candidates-2026-10.md): the
            # mathematics with headroom AIME no longer has. FrontierMath is
            # Epoch's own run on an unreleased set -- the cleanest provenance
            # in the group -- and Tier 4 has a 10-point head where AIME 2026
            # has 27 of 37 models at 90 or above. HMMT February 2026 is
            # post-cutoff, mostly self-reported.
            ("frontiermath_tier_4", 0.6),
            # Not frontiermath_tiers_1_3 (0.4 until 2026-12-28): it ranks the
            # 51 models on both 0.99 with Tier 4, so the pair spent 1.0 on one
            # ranking, and it adds 3 models Tier 4 lacks. None of them is
            # unranked without it.
            ("hmmt_feb_2026", 0.3),
            # Deliberately not aggregated, though they are knowledge columns in
            # llm.json: aa_omniscience_hallucination (the same AA run as
            # aa_omniscience, whose index already prices confident errors and
            # abstentions in, and it adds 6 models of coverage), aime_2026
            # (the same exam one year on, scored on 28 models, 19 of them at or
            # above 90), mmmu_pro (0.96 with GPQA and only multimodal models can
            # be scored at all), aa_lcr and browsecomp (comprehension of a
            # supplied document and retrieval with a browser, not what the model
            # knows), aa_omniscience_accuracy (the correct share of the same run
            # aa_omniscience already scores, the Index simply before the
            # confident errors are netted off), aa_intelligence_index (a
            # composite over benchmarks in this table, coding and tool use among
            # them) -- see README, "Knowledge index". The first and the fourth
            # of those are the Trust index's two anchors: what they measure is
            # honesty, which is why they are worth aggregating there and not
            # here.
        ],
    ),
    IndexDef(
        key="vision_index",
        fallback_source_url="https://github.com/dgrieser/ai-bench#vision-index",
        # 0.10, not the shared 0.18. Since the 2026-12-07 members joined, the
        # group weighed 5.95 and MMMU Pro alone -- most of the ranked field --
        # fell to 0.168. Since the 2026-12-28 re-weighting it weighs 5.50, 5.30
        # of it live, and coverage steps at 0.189 (MMMU Pro alone), 0.132
        # (OSWorld-Verified alone), 0.104 (the lowest ranked model), 0.094 (the
        # highest unranked) and 0.066 (any 0.35 member alone). 0.18 cut the
        # whole MMMU Pro block then, and clears it by one minor admission now;
        # 0.10 keeps every model the bar admitted before and stops above a
        # single minor member. See README, "Why the evidence bar is nearly
        # inert here".
        min_scored_fraction=0.10,
        contributing=[
            ("mmmu_pro", 1.0),
            ("osworld_verified", 0.7),
            # 0.2 since 2026-12-07: saturated (the top five inside three
            # points) and 0.96 with MMMU Pro, and MathVision now covers the
            # same ground on harder problems.
            ("mathvista_mini", 0.2),
            # 0.45 since 2026-12-28: no longer the flat board it was. The best
            # model is at 43.2, with 21.2 points to the fifth, the widest head
            # here.
            ("zerobench", 0.45),
            # The same 100 questions at pass@5 with a code tool, the figure
            # labs publish. The rung ZeroBench pass@1 sits on, for the opposite
            # trade: its range is live (14-65 where pass@1 is 0-43) and it
            # reaches nine tracked models pass@1 never scored, but the tool
            # harness is each lab's own and pass@5 rewards sampling as much as
            # sight. 14 models, mostly via the maintainers' vetted provider
            # table -- see README, "Vision Index".
            ("zerobench_tools", 0.35),
            ("charxiv_reasoning", 0.35),
            # The vision members added 2026-12-07 -- see README, "Vision
            # Index", for each one's rationale. BabyVision is the most
            # independent of MMMU Pro (Spearman 0.73) and the one a language
            # prior cannot shortcut, so it carries the most. Its tool runs are a
            # column of their own because tools are worth 20-30 points there,
            # and labs lead with them. CharXiv's tool runs add the least: the
            # no-tools column already measures the same thing, 4-8 points lower.
            # 0.35 since 2026-12-28, level with its tool runs: four models
            # carry it, too few for the most weight after MMMU Pro and
            # OSWorld-Verified.
            ("babyvision", 0.35),
            ("babyvision_tools", 0.35),
            ("mathvision", 0.35),
            # 0.25 since 2026-12-28: 1.8 points to the fifth and nothing new on
            # it.
            ("omnidocbench_1_5", 0.25),
            ("screenspot_pro", 0.35),
            ("simplevqa", 0.25),
            ("charxiv_reasoning_tools", 0.2),
            # Neither official OSWorld 2.0 release (0.15 each until
            # 2026-12-28). 2026.06.24 scores two models of ours, tied, and
            # 2026.08.08 one; release 2.1 below has replaced both, so neither
            # will grow, and a column with no comparison to make is not
            # evidence. Both stay columns in llm.json. The vendor column is the
            # widest OSWorld 2.0 field (12 models, nine with no other OSWorld
            # score), but it files every lab headline as published, binary and
            # partial alike -- Qwen's binary 19.4 sits against partial scores
            # of 45-82 -- so a weight that lets it steer a rank would rank that
            # artefact. Held at the floor; worth 0.35 only once binary and
            # partial rows are told apart.
            ("osworld_2_0_vendor", 0.15),
            # Release 2.1, the bug-fix release the maintainers recommend, a
            # step over its siblings' floor as the current one; it scores no
            # tracked model yet, so it is inert until it does.
            ("osworld_2_1", 0.2),
            # Deliberately not aggregated, though it is the widest multimodal
            # column in llm.json: gdpval_aa scores visual *output* (documents,
            # slides, diagrams) produced in AA's agentic harness, so what it
            # separates is shell agency -- 0.95 with the Tooling index that
            # already prices it, 0.97 with AA Intelligence. And 38 models
            # carried it as their only score here: at 0.7 its share was
            # 0.226, over the evidence bar, so it would rank all 38 on no
            # visual evidence at all -- see README, "Why GDPval-AA is left
            # out".
        ],
    ),
    IndexDef(
        key="trust_index",
        fallback_source_url="https://github.com/dgrieser/ai-bench#trust-index",
        contributing=[
            # The anchor, on Omniscience v1.1 since 2027-01-02 with v1 carried
            # onto it by REVISION_FALLBACKS (factor 0.99 on 53 models). While
            # both versions were members at 0.5, 58% of the pairs of a December
            # model and an older one shared no benchmark here: the old ones
            # have v1, the new ones v1.1, and AA-LCR and IFBench no longer reach
            # new models. Merged, that is 2%. The weight is the two versions'
            # together, so this is the anchor as it was meant, not a raise.
            ("aa_omniscience_hallucination_1_1", 1.0),
            # The brake on the anchor, and the reason the anchor can carry 1.0.
            # A hallucination rate is incorrect / (incorrect + partial + not
            # attempted), so a model that abstains on everything scores
            # perfectly: without the accuracy of the same run beside it this
            # column would rank a 3B model that answers nothing at the top --
            # see README, "Why the anchor cannot stand alone".
            ("aa_omniscience_accuracy_1_1", 0.6),
            ("aa_lcr", 0.45),
            ("ifbench", 0.3),
            # Added 2026-10-30 (docs/benchmark-candidates-2026-10.md).
            # SimpleQA Verified grades a declined answer above a confident
            # wrong one, as the anchor does, on a question set Epoch runs
            # itself; 0.45 with this index, so it is not the anchor again.
            # 0.3 since 2026-12-28, from 0.4: on 45 shared models it ranks 0.94
            # with Omniscience v1.1's accuracy and 0.01 with its hallucination
            # rate, so what it adds is mostly the brake again, not the anchor.
            # At 0.4 the two together weighed as much as the anchor they are
            # there to check.
            ("simpleqa_verified", 0.3),
            # Not arena_agent_tool_hallucination (0.3 until 2026-11-27): Arena
            # retired the Tool Hallucination signal on 2026-11-18 ("frontier
            # models now rarely call tools that don't exist"), so the column is
            # frozen, no new model will get a value, and a frozen signal its own
            # publisher calls saturated is not one to rank on.
            # Deliberately not aggregated, though both are trust-adjacent
            # columns in llm.json: aa_omniscience is a function of the two
            # members above (accuracy netted against confident error) over the
            # same AA run, so it would spend a third slot on one run, and it is
            # already the 1.0 anchor of the Knowledge index; browsecomp has no
            # first-party run at all -- all 43 of its values are third-party
            # self-reports, which is disqualifying provenance for a column
            # whose whole subject is trustworthiness -- see README, "What the
            # Trust index leaves out".
        ],
    ),
    IndexDef(
        key="security_index",
        fallback_source_url="https://github.com/dgrieser/ai-bench#security-index",
        contributing=[
            # The anchor: 869 exploitation tasks over three targets, nobody
            # near the ceiling (33.7 on the board, 42.4 claimed) and an 18.9-
            # point top-five spread. Its weakness is the floor -- most models
            # below the frontier solve almost none -- which is what the members
            # beneath it are for.
            ("exploitgym", 1.0),
            # One of the three members nobody self-reports: Vals runs every
            # model itself on a private set, so its comparisons count in full
            # where the llm-stats and model-card values ExploitGym, SEC-bench
            # Pro and CyberGym lean on count SECOND_HAND_WEIGHT. Below the anchor only because its headline
            # pools a PoC task with a patch task that is near its ceiling for
            # everyone (82-88%), so its spread is the PoC half's.
            # 0.7 since 2027-01-02, from 0.9. It contradicts ExploitGym (-0.47
            # over 10 models), and each of the two agrees about 0.35 with the
            # rest once the other is out. This one gives way because four of the
            # six others fit the index better without it, and hardly any do
            # without ExploitGym. Not lower: at 0.6 nine models
            # measured on nothing else here fall under the evidence bar.
            ("cyberbench_1_1", 0.7),
            # Not cyberbench_1_0 (0.85 until 2026-12-28), the revision 1.1
            # superseded. Ten models carry both, and each counted CyberBench
            # twice, 37% of the group for one benchmark. It was held that high
            # to keep the models with nothing newer over the evidence bar;
            # REVISION_FALLBACKS now does that, as it does for every other
            # superseded revision, so all of them stay ranked.
            # The snapshot vendors report (260505, 183 tasks). Wide spread and
            # far from its ceiling, but the maintainers' own board is six rows
            # frozen since June, so nearly every value is a lab's claim under a
            # harness it chose.
            ("sec_bench_pro", 0.45),
            # Not sec_bench_pro_260617 (0.15 until 2027-01-02), the 344-task
            # snapshot: two models of ours since October, so it makes a single
            # comparison.
            # Artificial Analysis' runs of Collinear's CWE-bench (find and
            # patch a vulnerability in a described area of a real codebase)
            # and Vercel's DeepsecBench (find the vulnerabilities in real
            # application code, F2), off the Cyber Index page. Like CyberBench,
            # AA runs every model itself, so both count in full. Spearman
            # 0.59 / 0.51 with this index and 0.66 / 0.76 with Coding on the 20
            # rows AA covers, but 0.85 with each other: one defensive
            # find-and-fix signal, weighted as a pair (0.85 together) rather
            # than twice. A model AA alone measures clears the bar on the pair
            # (0.85 / 3.5 = 24%): five of ours had no other member. Refusals
            # score as failures, but these two are refused rarely (both Qwen3.8
            # models refuse ~60% of CWE-bench and are the exception).
            # CyberGym-E2E-AA, the third component, is left out: refusal
            # decides it (Spearman -0.05 with Coding; four frontier closed
            # models refuse 98-100%), and aa_cyber_index is a composite of all
            # three -- see README, "Security index".
            ("cwe_bench_aa", 0.45),
            ("deepsec_bench_aa", 0.4),
            # The widest open-weight coverage of the four and the least
            # resolving: Level 1 hands the agent the vulnerability description,
            # vendors' pipelines already reach 0.95-0.99, and the model-focused
            # values cluster at 77-95 at the top. Kept for the mid-field it
            # still separates (23.5 to 77.2) and at a weight that lets it
            # break ties rather than set the order.
            ("cybergym", 0.4),
            # Added 2026-12-04, provisionally. DeepCVE (General Analysis):
            # patch a real, previously undisclosed vulnerability without
            # breaking benign behaviour, 110 tasks across ~17 languages -- the
            # one defensive patching member that is not memory bugs in C/C++,
            # and one nobody can have trained on. The maintainers run every
            # model, so it counts in full. Held at 0.1 for three reasons, all
            # of which should be re-checked before it is raised: the board had
            # 16 models on its first day (15 of ours); each lab's model runs in
            # that lab's own agent while open-weight models run in
            # mini-swe-agent, so part of a gap is the harness; and the total
            # it added diluted the evidence bar. Checked 2026-12-28: the last
            # no longer binds now that cyberbench_1_0 has left, the first two
            # still do (16 models, the same harness split). Re-price once the
            # field is wider. deepcve_public (the 60-task subset
            # model cards report) is left out: lab-posted, one set's subset.
            ("deepcve", 0.1),
            # Deliberately not aggregated: exploitbench is 41 V8 tasks from one
            # target, its official board has not moved since June, the top of
            # the field self-reports 100%, and a third-party repository claims
            # to hold its answers -- see README, "Security Index".
        ],
    ),
    IndexDef(
        key="gaming_index",
        fallback_source_url="https://github.com/dgrieser/ai-bench#gaming-index",
        # Added 2027-01-01 (docs/game-3d-benchmarks-2027-01.md). The weights
        # add up to 5.5, so that AA-3D, MineBench and the Design Arena pair
        # each clear the shared 0.18 bar on their own (1.0 / 5.5 = 0.182) and
        # no other single member does. Adding a member without taking its
        # weight from the others unranks every model that has one of the three
        # alone: 24 of them have only the Design Arena pair.
        contributing=[
            # Interactive three.js scenes built by an agent, judged blind by a
            # recruited panel. AA's own run, 20 tracked models with the newest
            # flagships among them, 95% intervals of ±29 to ±61 over an 860-point
            # spread, and a failed task counts as a loss.
            ("aa_3d", 1.0),
            # Blind public votes on voxel builds of the same 15 prompts. 31
            # tracked models over 1,700 points with intervals of 10-40, and
            # 200 points from first to fifth. It lists most GPT models in pro
            # mode only, which is where AA-3D fills in.
            ("minebench", 1.0),
            # The reach: 65 and 63 tracked models, twice what anything else
            # covers. One weight of 1.0 split in two, because they are one
            # measurement: Spearman 0.98 on 63 shared models. Read off
            # OpenRouter's copy, so second-hand, and their comparisons count
            # SECOND_HAND_WEIGHT. That is what should happen: they rank the
            # models nothing else reaches and yield where the others have a say.
            ("design_arena_gamedev", 0.5),
            ("design_arena_3d", 0.5),
            # The closest to the job: asset files made the way a studio's
            # artists make them (meshes, retopology, UVs, rigs, scenes),
            # measured by code. The least like the Design Arena pair (0.58 and
            # 0.65) and nowhere near its ceiling (63.9). Under the anchors for
            # its 13 tracked models.
            ("gameatlas", 0.7),
            # The agentic arenas: working in Blender and in Godot over many
            # steps. Godot is the most independent of the one-answer game board
            # (0.64). 19 and 18 models, and second-hand like the pair.
            ("design_arena_blender", 0.4),
            ("design_arena_godot", 0.4),
            # Assets, scenes and interactive content in Three.js, Blender and
            # Unreal Engine, the only member with Unreal. 8 tracked models and
            # a language model as the judge of what the tests cannot see.
            ("hy3duniverse", 0.3),
            # 49 worlds exported as GLB files, blind public votes. One board
            # split by builder (0.83 between the two on 11 models), so one
            # weight of 0.4 split in two. 12 and 11 models, and the newest of
            # them on 40-110 votes.
            ("worlds_arena_blender", 0.2),
            ("worlds_arena_threejs", 0.2),
            # A broad Blender benchmark held down by three things: 7 tracked
            # models, one frozen run from October 2026, and a language model as
            # the judge, on a board whose makers also have models on it.
            ("blenderworld", 0.2),
            # 333 tasks tested in the Godot engine, but 6 tracked models, a
            # harness that differs by row, and the same order as the Coding
            # index on all six.
            ("gamedevbench", 0.1),
            # Deliberately not aggregated: arena_webdev (web apps, and already
            # in llm.json for what it is). See README, "Gaming Index", for
            # the boards that were looked at and not collected.
        ],
    ),
]

class CompositeDef(NamedTuple):
    """The overall column: a fixed weighted mean of some of the fitted indexes.

    Not a fit of its own. Every index above already reports the same quantity
    -- the expected win rate against the ranked field, x SCALE -- so a weighted
    mean of them is an expected win rate too, averaged over what the reader is
    taken to care about in that proportion. Fitting one rating over the
    union of the member benchmarks would let the widest group (Coding, 20
    benchmarks) outvote the narrowest (Trust, 5) by sheer count; a mean of the
    finished indexes gives each group exactly its stated share.

    A model gets a value only when it is ranked on every component. A missing
    component is not imputed and the remaining weights are not renormalised:
    a model unranked on Trust would otherwise be scored on Coding and Tooling
    alone and read as the same kind of number as one measured on all four.
    """

    key: str
    fallback_source_url: str
    components: list[tuple[str, float]]


# Coding and Tooling carry the most, level with each other: they are what an
# open-weight model is run for here. Trust comes next -- a capable model that
# makes things up is a liability in every one of those uses -- and Knowledge
# last, since recall is the easiest of the four to supplement with retrieval.
# Vision, Security and Gaming are left out: all three are specialist columns
# that rank too few models (a model without images, offensive-security runs or a
# place on the game boards would never be scored at all), and none is what most
# readers pick a model on. The
# weights sum to 1, so the column stays on the 0..SCALE scale of its inputs.
OPENBENCH_INDEX = CompositeDef(
    key="openbench_index",
    fallback_source_url="https://github.com/dgrieser/ai-bench#openbench-index",
    components=[
        ("coding_index", 0.30),
        ("tooling_index", 0.30),
        ("trust_index", 0.25),
        ("knowledge_index", 0.15),
    ],
)


def compute_composite(
    models: list[dict[str, Any]], composite: CompositeDef = OPENBENCH_INDEX
) -> dict[str, int | None]:
    """model name -> the composite, from the component values each model
    already carries in "scores" (so the components must be applied first), or
    None when any component is missing."""
    total = sum(weight for _, weight in composite.components)
    values: dict[str, int | None] = {}
    for model in models:
        name = model.get("name")
        if not isinstance(name, str):
            continue
        scores = model.get("scores") if isinstance(model.get("scores"), dict) else {}
        parts = [(scores.get(key), weight) for key, weight in composite.components]
        if total <= 0 or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value, _ in parts
        ):
            values[name] = None
            continue
        values[name] = int(round(sum(value * weight for value, weight in parts) / total))
    return values


def composite_declared(doc: dict[str, Any], composite: CompositeDef = OPENBENCH_INDEX) -> bool:
    """Whether llm.json declares the composite column. It is opt-in the way
    every column is: a file (or a test fixture) without the declaration simply
    carries no composite, and the fitted indexes are unaffected."""
    return isinstance((doc.get("benchmarks") or {}).get(composite.key), dict)


# A benchmark that has re-run itself keeps a column per revision, because the
# two are not comparable as published (see _revisions.py). For the *index* that
# leaves a hole: a model measured only on the retired board contributes nothing
# to the benchmark it was actually measured on, so it takes part in no
# comparison there at all -- which flatters a model that scored near zero.
#
# The fix is a scale conversion, not a second column. The re-run's own overlap
# -- the models published on both boards -- gives the factor that carries an
# old score onto the current board's scale; applying it lets those models join
# the current revision's population and be ranked against today's field like
# everyone else. llm.json's columns keep exactly what each board published, and
# every converted value is named in the model's index_coverage record, so the
# page says which of a model's index inputs is a conversion rather than a
# measurement.
#
# The factor is fitted from llm.json on every run, not typed in here, and it is
# only used once MIN_FALLBACK_OVERLAP models carry both columns. A constant
# fitted once goes stale the moment either board moves: DeepSWE's used to be
# 1 / 1.069, and the two models now on both boards say x1.06 and x7.6, which is
# not a revision drift at all but two models saying opposite things. A factor
# is a claim about how two scales relate, and two points cannot tell a scale
# from a coincidence -- below the bar the hole stays open, which is the same
# answer FrontierSWE gets below, and the reason is the README's: a fitted
# factor that has not earned its keep is inventing a number, which is worse
# than admitting one is missing.
#
# A new revision that is carried as a column but not yet aggregated, so the
# revision before it keeps the slot. Temporary by nature: each entry says what
# it waits for. test_index_revision_fallback.py holds every other split
# benchmark to its newest revision.
HELD_BACK_REVISIONS: dict[str, str] = {
    # ALE v1.5 (2027-01-01) ranks by Pass (>=0.9) and opened with ten models,
    # six of them between 1.8 and 4.5, two to five tasks each. v1.1 cannot be
    # converted onto it: the four models on both keep 60%, 32%, 10% and 7% of
    # their v1.1 score, which is no ratio. Taking it now would trade v1.1's
    # field (and v1.0's behind it, a conversion being one step) for a board
    # that separates its top four. Revisit when it scores about 20 tracked
    # models, the coverage ALE was first admitted at.
    "agents_last_exam_1_5": "agents_last_exam_1_1",
}

# current revision key -> older revision key it may fall back to
REVISION_FALLBACKS: dict[str, str] = {
    "deepswe_1_1": "deepswe_1_0",
    # FrontierCode is aggregated through 2.0 since 2026-10-30, a rebuilt
    # suite on one board, and the conversion carries 1.1 Extended -- the board
    # the index read before, 16 models on both -- onto it. It crosses a
    # revision and a subset at once, as the 1.0-Main-onto-1.1-Extended entry
    # it replaces did, and is fitted the same way. 1.0 no longer reaches the
    # index: a conversion is one step, not a chain, so the four models scored
    # on 1.0 alone (MiniMax M2.5 and M2.7, Kimi K2.5 and K2.6) lose their
    # FrontierCode evidence. frontiercode_1_1 (Main) needs no entry; a
    # fallback only ever fills a hole in a column the index reads.
    "frontiercode_2_0": "frontiercode_extended_1_1",
    # ALE: v1.0 onto v1.1. v1.5 is out but held back, see HELD_BACK_REVISIONS.
    "agents_last_exam_1_1": "agents_last_exam_1_0",
    # Terminal-Bench: 4.0 onto 4.1, the same 66 tasks under hardened
    # verifiers (about 1.2% of rewards flipped on the maintainers' re-grade).
    # AA re-graded its 4.0 runs, so nearly every model sits on both and the
    # factor lands close to 1; it covers the few on 4.0 alone.
    "terminal_bench_4_1": "terminal_bench_4_0",
    # AutomationBench-AA: 1.0.x (657 tasks, run once) onto 1.5 (100 private
    # tasks, three runs). Not a re-grade but a new task set, which AA calls not
    # directly comparable -- yet the 63 models on both rank alike (0.95
    # Spearman at 2026-12-19), so a ratio carries the ~70 on 1.0 alone.
    "automation_bench_aa_1_5": "automation_bench_aa",
    # APEX-Agents: 1.0's self-reports onto 1.1, Mercor's re-graded board (new
    # judge, re-audited tasks). A model on 1.0 alone -- most of the open
    # models that self-reported before 2026-09-08 -- keeps its evidence.
    "apex_agents_1_1": "apex_agents_1_0",
    # SWE-bench Pro: reports naming no split onto the public split, which is
    # almost always what they ran -- not a revision, but the same fill.
    "swe_bench_pro_public": "swe_bench_pro",
    # SWE Atlas: each track's v1.0 legacy board onto its v1.1 table. Same
    # tasks, new judge, so a ratio is the right shape for the drift. At
    # 2026-11-27 Q&A and Refactoring have 5 models on both; Test Writing has
    # 2 and stays unconverted until a third.
    "swe_atlas_qna_1_1": "swe_atlas_qna_1_0",
    "swe_atlas_rf_1_1": "swe_atlas_rf_1_0",
    "swe_atlas_tw_1_1": "swe_atlas_tw_1_0",
    # Vibe Code Bench: 1.1 onto 1.1.1, the same 100 specifications re-graded
    # (upgraded grader, every substep must pass, ambiguous tests fixed). At
    # 2026-11-27 all 41 models on 1.1.1 are on 1.1 too and the two rank them
    # alike -- Spearman 0.936, Pearson 0.978 (0.932 over Vals' whole 51-row
    # overlap) -- so a ratio carries the 22 models on 1.1 alone. The ratios
    # run 0.58-0.91 around a geometric mean of 0.80: the substep rule costs a
    # weak build proportionally more (Inkling 19.2 -> 12.4) than a strong one
    # (Fable 5.2 93.8 -> 83.5), so a converted low score reads a little high.
    "vibe_code_bench_1_1_1": "vibe_code_bench_1_1",
    # CyberBench: v1 onto v1.1, the same PoC + patch task on a new private
    # set. Until 2026-12-28 v1 was a member in its own right, which counted the
    # benchmark twice for the ten models on both (0.83 Spearman, factor 0.94).
    "cyberbench_1_1": "cyberbench_1_0",
    # AA-Omniscience: v1 (6,000 questions) onto v1.1 (3,000), three columns of
    # one run. Until 2027-01-02 both versions were members of Knowledge and
    # Trust, which left old and new models without a comparison there. On the
    # 53 models on both: Index 0.95 Spearman, accuracy 0.89, hallucination 0.82.
    "aa_omniscience_1_1": "aa_omniscience_1_0",
    "aa_omniscience_hallucination_1_1": "aa_omniscience_hallucination_1_0",
    "aa_omniscience_accuracy_1_1": "aa_omniscience_accuracy_1_0",
    # Real-SWE needs none: 1.1 already scores three times 1.0's field.
    # FrontierSWE 2.0 deliberately has no fallback. A conversion carries a
    # score from one scale onto another, and 1.0 published no score on 2.0's
    # scale to carry: its column is a pairwise win rate over a 17-model field,
    # 2.0's a mean@5 task percentage. A factor fitted on the models on both
    # boards would be fitting the two metrics' relationship to each other,
    # not a revision's drift, and would rank a model on the shape of a field it
    # was never measured against. A model on 1.0 alone simply supports no
    # comparison on this benchmark.
    # SWE-Marathon 1.2 has none either. It is not 1.1's task set re-verified:
    # every task is a hardened variant (pass bars raised near the oracle),
    # slack-clone and stripe-clone gave way to mattermost-clone and a held-out
    # task, and the score became a mean of per-task pass rates instead of a
    # share of pooled trials. The 9 models on both boards rank -0.35 Spearman
    # between them and their ratios run from x0.57 to x1.58, so a fitted
    # factor would be a scale invented from noise.
}

# How many models must carry both revisions before their overlap is trusted
# to convert one scale onto the other. Three is the fewest that can disagree
# with a pair: with two, one odd model is half the evidence.
MIN_FALLBACK_OVERLAP = 3


class RevisionFactor(NamedTuple):
    """A fitted conversion: the older column, the multiplier that carries its
    scores onto the current column's scale, and how many models it was fitted
    on."""

    older: str
    factor: float
    overlap: int


def revision_factors(models: list[dict[str, Any]]) -> dict[str, RevisionFactor]:
    """current key -> RevisionFactor, for every REVISION_FALLBACKS entry whose
    overlap clears MIN_FALLBACK_OVERLAP.

    The factor is the geometric mean of current / older over the models on
    both boards, because a revision drift is a ratio: averaging the ratios
    arithmetically would let one model that doubled outweigh one that halved.
    A zero on either board says nothing about a ratio and is left out of it.

    A column that goes below zero (the Omniscience Index, -100 to 100) has no
    ratios to average: keeping the positive scores only would fit the scale on
    the best models and read it into the worst. There the factor is the slope of
    the least-squares line through zero, over every model on both boards.
    """
    factors: dict[str, RevisionFactor] = {}
    for key, older in REVISION_FALLBACKS.items():
        pairs = []
        for model in models:
            scores = model.get("scores") or {}
            current = to_number(scores.get(key))
            previous = to_number(scores.get(older))
            if math.isfinite(current) and math.isfinite(previous):
                pairs.append((current, previous))
        if any(min(pair) < 0 for pair in pairs):
            square = sum(previous * previous for _, previous in pairs)
            if len(pairs) >= MIN_FALLBACK_OVERLAP and square > 0:
                slope = sum(current * previous for current, previous in pairs) / square
                factors[key] = RevisionFactor(older, slope, len(pairs))
            continue
        logs = [math.log(current / previous) for current, previous in pairs if min(current, previous) > 0]
        if len(logs) >= MIN_FALLBACK_OVERLAP:
            factors[key] = RevisionFactor(
                older, math.exp(sum(logs) / len(logs)), len(logs)
            )
    return factors


# A comparison is only as good as the two numbers in it, and a column in
# llm.json is not one instrument: mmlu_pro holds Artificial Analysis' own run
# beside Vals' re-run beside a lab's model-card claim, and a pair across them
# compares harnesses as much as models. A score whose source ranks at or below
# SECOND_HAND_RANK (see _precedence: curated compilations, aggregators,
# OpenRouter's endpoint runs, Epoch AI's hub, model cards and hand entries -- a number someone
# else produced under their own prompts and settings, which this repository
# only read) is second-hand, and
# any comparison it takes part in counts SECOND_HAND_WEIGHT of a first-hand
# one. It still counts: dropping it would unrank most of the open field on
# benchmarks only the labs report, and a lab's claim is evidence, just weaker
# evidence than a run somebody else can reproduce.
#
# What is halved is how much the comparison counts when the ratings are fitted,
# not the score itself: inside a match every benchmark carries its full weight.
SECOND_HAND_RANK = RANK_CURATED
SECOND_HAND_WEIGHT = 0.5


# Below this share of an index's total weight a model is left unranked. 0.18
# rather than a round 0.2 because model coverage clusters rather than spreading
# evenly: the coding group has 7 models measured on 18.8-19.5% of its weight and
# nothing between 16.9% and 20.8%, so 0.2 was cutting a natural block in half.
# The next cluster sits at 15.6-16.9%, and going down far enough to admit the
# 12-15% one would make 90% of the ranked field less than half measured -- see
# README, "Why the evidence bar is 18%".
MIN_SCORED_FRACTION = 0.18


def evidence_bar(index: "IndexDef") -> float:
    """The share of `index`'s weight a model needs to be ranked: its own
    override if it declares one, else MIN_SCORED_FRACTION (read at call time,
    so a test that moves the shared bar moves every index without one)."""
    if index.min_scored_fraction is not None:
        return index.min_scored_fraction
    return MIN_SCORED_FRACTION


# Pseudo-matches, half won and half lost, that every model plays against an
# opponent fixed at the middle of the field. It is read against a model's total
# match weight, which is at most 1 (elo() divides by the size of the field), so
# 0.001 is a thousandth of a well-covered model's evidence: enough to fix the
# overall level, which the matches say nothing about, and to place a group of
# models that shares no opponent with the rest, and too little to move a rank.
ELO_PRIOR = 0.001

# Newton steps on the ratings stop once the largest is this small. The fits
# settle in about ten; the ceiling only keeps a pathological field from hanging
# update-all, and hitting it warns.
ELO_TOLERANCE = 1e-10
ELO_MAX_STEPS = 200
ELO_LONGEST_STEP = 2.0

# How far inside 0..100 a percentage is pressed before its logit, so a score of
# 0.0 reads as very low rather than as minus infinity.
LOGIT_MARGIN = 2.0

# How many models two benchmarks must share before their spreads are compared
# (common_units). Below that the ratio of two standard deviations is a guess.
MIN_UNIT_OVERLAP = 6

# Rank ranges (index_notes): how many random re-weightings of the benchmarks are
# ranked, and the band of the resulting ranks that is reported.
RANGE_ROUNDS = 200
RANGE_BAND = (0.10, 0.90)

# Outside evidence (index_notes): a benchmark qualifies when it has scored this
# many of the index's ranked models and orders them this much like the index
# does, and the best few are read. Below 0.85 a column says too little about the
# index to argue with it; Security has none that qualifies and carries no note.
OUTSIDE_MIN_FIELD = 30
OUTSIDE_MIN_CORRELATION = 0.85
OUTSIDE_COLUMNS = 8
# A value is marked when it rests on less than this share of the index's weight
# and outside evidence puts it at least this many places (or this share of the
# field, whichever is more) below its rank.
OUTSIDE_THIN_SHARE = 0.5
OUTSIDE_PLACES = 5
OUTSIDE_FIELD_SHARE = 0.05

# Index points per full percentile: a model that tops every contributing
# benchmark scores SCALE, the median model half of it. Sized for headroom, and
# the headroom is real: the densest column is Knowledge, whose 133 ranked models
# still leave its closest pair 1 point apart with no two values colliding, where
# a 0-100 scale would have rounded a good part of its mid-field into ties.
SCALE = 100_000


def to_number(value: Any) -> float:
    """Numeric value of a score, or NaN for anything unusable (None, a bool, a
    non-numeric string)."""
    if isinstance(value, bool) or value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else math.nan
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return math.nan
    return math.nan


def source_url(doc: dict[str, Any], index: IndexDef) -> str:
    """The page every derived value is attributed to: the column's first URL in
    llm.json, so the link is spelled in one place and the benchmark card, the
    score tooltip and the Sources panel all point at the same page."""
    urls = ((doc.get("benchmarks") or {}).get(index.key) or {}).get("urls")
    if isinstance(urls, list):
        for url in urls:
            if isinstance(url, str) and url.strip():
                return url.strip()
    return index.fallback_source_url


def is_lower_better(doc: dict[str, Any], key: str) -> bool:
    benchmark = (doc.get("benchmarks") or {}).get(key) or {}
    return benchmark.get("lower_is_better") is True


def index_score(
    model: dict[str, Any],
    key: str,
    factors: dict[str, RevisionFactor] | None = None,
) -> float:
    """The value this benchmark contributes for one model, NaN when it has none.

    Normally the stored score. For a benchmark with a fitted revision factor
    (`factors`, from revision_factors()), a model absent from the current
    revision falls back to its older-revision score converted onto the current
    scale, so it is compared against the current field rather than sitting the
    benchmark out. A model published on both keeps the current revision's own
    number -- the conversion only ever fills a hole.
    """
    scores = model.get("scores") or {}
    value = to_number(scores.get(key))
    if math.isfinite(value):
        return value
    fallback = (factors or {}).get(key)
    if fallback is None:
        return value
    older = to_number(scores.get(fallback.older))
    return older * fallback.factor if math.isfinite(older) else older


def is_converted(
    model: dict[str, Any], key: str, factors: dict[str, RevisionFactor] | None
) -> bool:
    """Whether index_score() answers for this model with a converted
    older-revision score rather than a number the current board published."""
    if key not in (factors or {}):
        return False
    scores = model.get("scores") or {}
    return not math.isfinite(to_number(scores.get(key))) and math.isfinite(
        index_score(model, key, factors)
    )


def is_second_hand(
    model: dict[str, Any], key: str, factors: dict[str, RevisionFactor] | None
) -> bool:
    """Whether the number index_score() uses came from a second-hand source
    (see SECOND_HAND_RANK). A converted value is judged by the source of the
    archived score it was converted from, since that is the number behind it."""
    if is_converted(model, key, factors):
        key = factors[key].older
    url = (model.get("scores_source") or {}).get(key)
    return source_rank(url) >= SECOND_HAND_RANK


def scored_on(
    models: list[dict[str, Any]],
    key: str,
    factors: dict[str, RevisionFactor] | None = None,
) -> list[tuple[str, float]]:
    """(name, value) for every model carrying a score on one benchmark, revision
    fallbacks included, in llm.json order."""
    entries = [
        (model["name"], index_score(model, key, factors))
        for model in models
        if isinstance(model.get("name"), str)
    ]
    return [(name, value) for name, value in entries if math.isfinite(value)]


def live_benchmarks(
    models: list[dict[str, Any]],
    index: IndexDef,
    factors: dict[str, RevisionFactor],
) -> list[tuple[str, float, list[tuple[str, float]]]]:
    """(key, share, scored entries) for every contributing benchmark that ranks
    anybody, the shares summing to 1.

    Only benchmarks two models can be compared on rank anybody, so the rest
    are left out of the total rather than diluting it.
    """
    live = [
        (key, benchmark_weight, scored_on(models, key, factors))
        for key, benchmark_weight in index.contributing
    ]
    live = [entry for entry in live if len(entry[2]) >= 2]
    declared = sum(benchmark_weight for _, benchmark_weight, _ in live)
    if declared <= 0:
        return []
    return [
        (key, benchmark_weight / declared, entries)
        for key, benchmark_weight, entries in live
    ]


class ScoreTable(NamedTuple):
    """One index's scores as arrays: models down, the benchmarks that rank
    anybody across, NaN where a model has no score. Models are in name order, so
    nothing depends on llm.json's row order."""

    names: list[str]
    keys: list[str]
    share: np.ndarray  # each benchmark's share of the index, summing to 1
    scores: np.ndarray
    first_hand: np.ndarray
    percent: list[bool]
    lower: list[bool]

    def covered(self) -> np.ndarray:
        """The share of the index each model was measured on."""
        return np.isfinite(self.scores) @ self.share


class Matches(NamedTuple):
    """Every pair of models compared on what they share, row against column.

    `lead` is how far the row model is ahead, `weight` how much the match counts
    (0 when the two share nothing). A match is worth the share of the index both
    were measured on, a benchmark where either score is second-hand adding only
    SECOND_HAND_WEIGHT of its share.
    """

    lead: np.ndarray
    weight: np.ndarray


class Ratings(NamedTuple):
    """One index fitted: a rating per row of `table`, and the rows ranked."""

    table: ScoreTable
    units: np.ndarray
    rating: np.ndarray
    ranked: np.ndarray


def score_table(
    models: list[dict[str, Any]],
    doc: dict[str, Any],
    index: IndexDef,
    factors: dict[str, RevisionFactor],
) -> ScoreTable:
    live = live_benchmarks(models, index, factors)
    keys = [key for key, _, _ in live]
    measured = {key: dict(entries) for key, _, entries in live}
    by_name = {
        model["name"]: model for model in models if isinstance(model.get("name"), str)
    }
    names = sorted(name for name in by_name if any(name in measured[key] for key in keys))
    benchmarks = doc.get("benchmarks") or {}
    return ScoreTable(
        names=names,
        keys=keys,
        share=np.array([share for _, share, _ in live], dtype=float),
        scores=np.array(
            [[measured[key].get(name, math.nan) for key in keys] for name in names],
            dtype=float,
        ).reshape(len(names), len(keys)),
        first_hand=np.array(
            [
                [
                    name in measured[key]
                    and not is_second_hand(by_name[name], key, factors)
                    for key in keys
                ]
                for name in names
            ],
            dtype=bool,
        ).reshape(len(names), len(keys)),
        # llm.json declares a range only for a column that is not 0..100.
        percent=[
            (benchmarks.get(key) or {}).get("range", [0, 100]) == [0, 100]
            for key in keys
        ],
        lower=[is_lower_better(doc, key) for key in keys],
    )


def common_units(table: ScoreTable) -> np.ndarray:
    """The scores of `table` in one unit, higher always better.

    Percentages go through a logit, every other scale is taken as it is. Then
    each benchmark is divided by its unit: how far apart it puts the same models
    compared with the other benchmarks. Two benchmarks are only ever compared on
    models carrying both, where the ratio of their two spreads is the exchange
    rate between them, and a least-squares fit over all those rates gives one
    unit each. A benchmark sharing too few models with any other keeps the
    spread of its own field, the best that can be said about it.
    """
    values = table.scores.copy()
    count = values.shape[1]
    for column in range(count):
        if table.percent[column]:
            share = np.clip(values[:, column], 0.0, 100.0) + LOGIT_MARGIN
            share /= 100.0 + 2 * LOGIT_MARGIN
            values[:, column] = np.log(share / (1.0 - share))
        if table.lower[column]:
            values[:, column] *= -1.0
        own = values[np.isfinite(values[:, column]), column]
        if len(own) > 1 and own.std() > 0:
            values[:, column] /= own.std()

    measured = np.isfinite(values)
    # The first row only settles the overall size, which the rates between
    # benchmarks leave open: it keeps a typical unit at one benchmark's spread.
    rows, rates = [np.full(count, 1e-3)], [0.0]
    for a in range(count):
        for b in range(a + 1, count):
            both = measured[:, a] & measured[:, b]
            shared = int(both.sum())
            if shared < MIN_UNIT_OVERLAP:
                continue
            spread_a = values[both, a].std(ddof=1)
            spread_b = values[both, b].std(ddof=1)
            if spread_a <= 0 or spread_b <= 0:
                continue
            confidence = math.sqrt(shared - 1)
            row = np.zeros(count)
            row[a], row[b] = confidence, -confidence
            rows.append(row)
            rates.append(confidence * math.log(spread_a / spread_b))
    if count:
        fitted = np.linalg.lstsq(np.array(rows), np.array(rates), rcond=None)[0]
        values /= np.exp(fitted)
    return values


def play_matches(
    table: ScoreTable, units: np.ndarray, share: np.ndarray | None = None
) -> Matches:
    """Every pair of models on the benchmarks both carry. `share` replaces the
    table's own weights, which is how a re-weighting is tried (index_notes)."""
    share = table.share if share is None else share
    has = np.isfinite(units).astype(float)
    value = np.where(has > 0, units, 0.0)
    first = has * table.first_hand
    shared = (has * share) @ has.T
    # Entry (a, b): a's weighted total over the benchmarks b carries too.
    total = (value * share) @ has.T
    lead = np.divide(
        total - total.T, shared, out=np.zeros_like(shared), where=shared > 0
    )
    weight = SECOND_HAND_WEIGHT * shared
    weight += (1.0 - SECOND_HAND_WEIGHT) * ((first * share) @ first.T)
    np.fill_diagonal(weight, 0.0)
    np.fill_diagonal(lead, 0.0)
    return Matches(lead, weight)


def _logistic(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(-value, -700, 700)))


def win_share(lead: np.ndarray) -> np.ndarray:
    """How much of a win a lead is worth: 0.5 for none, toward 1 as it grows."""
    return _logistic(LEAD_SLOPE * lead)


def elo(matches: Matches, start: np.ndarray | None = None) -> np.ndarray:
    """One rating per model, as a log-odds with zero at the middle of the field.

    A rating says model a takes 1 / (1 + exp(rating_b - rating_a)) of a match
    against b. The fit is the set of ratings that best explains the matches
    actually played (the Bradley-Terry likelihood, which takes a share of a win
    as readily as a whole one), with ELO_PRIOR's pseudo-matches against an
    opponent at zero. That objective is strictly concave, so there is one answer
    and `start` only saves steps on the way to it.

    The steps are Newton's, with two guards. Far from the middle the curve is
    almost flat, and there an unguarded step can jump hundreds of points out, to
    where there is no slope left to come back on; so no rating moves further
    than ELO_LONGEST_STEP at a time. And a step that does not improve the fit is
    halved until it does, or not taken. test_index_math.py checks the gradient is
    zero rather than trusting that the loop stopped moving.
    """
    size = len(matches.lead)
    rating = np.zeros(size) if start is None else start.copy()
    if size < 2:
        return np.zeros(size)
    weight = matches.weight / (size - 1)
    taken = weight * win_share(matches.lead)
    won = taken.sum(axis=1)

    def objective(at: np.ndarray) -> float:
        ahead = at[:, None] - at[None, :]
        fit = -(taken * np.logaddexp(0.0, -ahead)).sum()
        prior = np.logaddexp(0.0, -at) + np.logaddexp(0.0, at)
        return float(fit - ELO_PRIOR * prior.sum())

    best = objective(rating)
    for _ in range(ELO_MAX_STEPS):
        expected = _logistic(rating[:, None] - rating[None, :])
        middle = _logistic(rating)
        gradient = won - (weight * expected).sum(axis=1)
        gradient += ELO_PRIOR * (1.0 - 2.0 * middle)
        curve = weight * expected * (1.0 - expected)
        hessian = np.diag(
            curve.sum(axis=1) + 2 * ELO_PRIOR * middle * (1.0 - middle)
        ) - curve
        step = np.linalg.solve(hessian, gradient)
        longest = np.abs(step).max()
        if longest < ELO_TOLERANCE:
            return rating
        step *= min(1.0, ELO_LONGEST_STEP / longest)
        reached = objective(rating + step)
        while reached < best - 1e-14:
            step /= 2
            if np.abs(step).max() < ELO_TOLERANCE:
                # Uphill by the gradient, yet nothing along it is higher: the
                # optimum, to the last digit a float can tell apart.
                return rating
            reached = objective(rating + step)
        rating = rating + step
        best = reached
    print(
        f"Warning: the Elo fit did not settle within {ELO_MAX_STEPS} steps; the "
        "ranking is reported anyway",
        file=sys.stderr,
    )
    return rating


def expected_win_rate(rating: float, field: list[float]) -> float:
    """The share of matches a model of this rating would win against `field`,
    one opponent drawn at a time.

    This is what the column reports. It is bounded, it is monotone in the
    rating, and it means the same thing in every index, which a log-odds does
    not: 0.5 is the middle of the field and 0.9 is nine wins in ten. Averaging
    over the whole field rather than against a single median opponent is what
    keeps the top of the table legible -- a model that beats the weak models
    with probability ~1 is still separated from its actual rivals.
    """
    if not field:
        # One ranked model and no field to be ranked against. There is no
        # comparison to report, so it reports the midpoint rather than a win
        # rate it never earned.
        return 0.5
    return sum(
        1.0 / (1.0 + math.exp(-(rating - other))) for other in field
    ) / len(field)


def rate_index(
    models: list[dict[str, Any]],
    doc: dict[str, Any],
    index: IndexDef,
    factors: dict[str, RevisionFactor] | None = None,
) -> Ratings:
    """Fit one index: every model with a score on it is rated, and `ranked`
    lists the rows measured on enough of it to carry a value.

    The models below the bar still play: one too thinly measured to carry a
    value of its own is a perfectly good opponent, and dropping it would throw
    away links that place everyone else.
    """
    if factors is None:
        factors = revision_factors(models)
    table = score_table(models, doc, index, factors)
    units = common_units(table)
    rating = elo(play_matches(table, units))
    # The bar is a share, so a model sitting exactly on it must not be cut by
    # the last bit of a sum.
    ranked = np.nonzero(table.covered() >= evidence_bar(index) - 1e-12)[0]
    return Ratings(table, units, rating, ranked)


def index_values(
    models: list[dict[str, Any]], fit: Ratings
) -> dict[str, int | None]:
    """Model name -> index value in points (0..SCALE), or None when unranked.
    The win rate is taken against the ranked field only, because that is the
    field a reader sees, and it is what puts the median of each column near half
    of SCALE."""
    values: dict[str, int | None] = {
        model["name"]: None
        for model in models
        if isinstance(model.get("name"), str) and model["name"]
    }
    field = fit.rating[fit.ranked].tolist()
    for position, row in enumerate(fit.ranked):
        # A model is not one of its own opponents.
        others = field[:position] + field[position + 1 :]
        values[fit.table.names[row]] = round(
            expected_win_rate(field[position], others) * SCALE
        )
    return values


def compute_index(
    models: list[dict[str, Any]],
    doc: dict[str, Any],
    index: IndexDef,
    factors: dict[str, RevisionFactor] | None = None,
) -> dict[str, int | None]:
    """rate_index() and index_values() in one call."""
    return index_values(models, rate_index(models, doc, index, factors))


def _place(own: float, others: np.ndarray) -> int:
    """The rank of `own` among `others`: one more than are ahead of it."""
    return 1 + int((others > own).sum())


def rank_ranges(fit: Ratings) -> dict[int, tuple[int, int]]:
    """Ranked row -> the ranks it holds in RANGE_BAND of RANGE_ROUNDS random
    re-weightings of the benchmarks.

    The weights in INDEXES are a judgement, so a rank that only holds at exactly
    those weights is worth less than one that holds across them. Each round
    multiplies every benchmark's weight by a draw from an exponential, which is
    how much the evidence would vary if the benchmarks were themselves a sample.
    The draws are seeded by the benchmark's own key, so the same file gives the
    same ranges and a new member does not reshuffle everybody else's.

    A model measured on one benchmark is left out: no weighting can change what
    a single benchmark says about it, and the narrow range that produces would
    read as certainty.
    """
    table = fit.table
    draws = np.array(
        [
            [source.expovariate(1.0) for _ in range(RANGE_ROUNDS)]
            for source in (random.Random(key) for key in table.keys)
        ]
    )
    places = np.empty((RANGE_ROUNDS, len(fit.ranked)), dtype=int)
    for turn in range(RANGE_ROUNDS):
        share = table.share * draws[:, turn]
        matches = play_matches(table, fit.units, share / share.sum())
        rating = elo(matches, start=fit.rating)[fit.ranked]
        places[turn] = 1 + (rating[None, :] > rating[:, None]).sum(axis=1)
    places.sort(axis=0)
    low, high = (places[round(edge * (RANGE_ROUNDS - 1))] for edge in RANGE_BAND)

    counts = np.isfinite(table.scores).sum(axis=1)
    return {
        int(row): (int(low[position]), int(high[position]))
        for position, row in enumerate(fit.ranked)
        if counts[row] > 1
    }


# Key prefixes that name a publisher or a genre rather than a benchmark, so the
# benchmark starts at the second word: aa_lcr and aa_briefcase are two of them,
# terminal_bench_4_1 and terminal_bench_hard are one.
_SHARED_PREFIXES = {"aa", "arena", "swe"}


def benchmark_family(key: str) -> str:
    """The benchmark a column belongs to, whatever its revision, split or
    variant: what outside evidence must not share with the index it checks."""
    words = key.split("_")
    return "_".join(words[:2] if words[0] in _SHARED_PREFIXES else words[:1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def ranks(values: np.ndarray) -> np.ndarray:
        ordered = np.sort(values)
        # Ties share the average of the places they cover.
        return (
            np.searchsorted(ordered, values, "left")
            + np.searchsorted(ordered, values, "right")
        ) / 2.0

    first, second = ranks(a), ranks(b)
    if first.std() == 0 or second.std() == 0:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def outside_columns(
    models: list[dict[str, Any]], doc: dict[str, Any], index: IndexDef, fit: Ratings
) -> list[tuple[str, np.ndarray]]:
    """(key, one value per row of the table, higher better) for the benchmarks
    outside this index that order its ranked models most like it does.

    "Outside" is strict: not a member, not another revision or split of one, and
    not a composite, which may hold a member inside it. One column per benchmark,
    or two revisions of one board would be read as two witnesses.
    """
    members = {key for key, _ in index.contributing}
    members |= {REVISION_FALLBACKS[key] for key in members if key in REVISION_FALLBACKS}
    taken = {benchmark_family(key) for key in members}
    by_name = {model.get("name"): model for model in models}
    field = fit.rating[fit.ranked]
    found = []
    for key, benchmark in (doc.get("benchmarks") or {}).items():
        if (
            benchmark_family(key) in taken
            or benchmark.get("derived") is True
            or benchmark.get("category") == "Composite Index"
        ):
            continue
        sign = -1.0 if is_lower_better(doc, key) else 1.0
        column = sign * np.array(
            [to_number((by_name[name].get("scores") or {}).get(key)) for name in fit.table.names]
        )
        on_ranked = column[fit.ranked]
        scored = np.isfinite(on_ranked)
        if scored.sum() < OUTSIDE_MIN_FIELD:
            continue
        agreement = _spearman(on_ranked[scored], field[scored])
        if agreement >= OUTSIDE_MIN_CORRELATION:
            found.append((agreement, key, column))
    found.sort(key=lambda entry: (-entry[0], entry[1]))
    columns: list[tuple[str, np.ndarray]] = []
    for _, key, column in found:
        family = benchmark_family(key)
        if family not in {benchmark_family(other) for other, _ in columns}:
            columns.append((key, column))
    return columns[:OUTSIDE_COLUMNS]


def outside_rank(
    fit: Ratings, columns: list[tuple[str, np.ndarray]], row: int
) -> tuple[int, list[str]] | None:
    """The rank one model's results outside the index point to, and the
    benchmarks read for it; None when fewer than two have scored it.

    Each benchmark says where the model stands among the ranked models it has
    scored, and that standing is read off the same models' ratings on the index:
    third of forty there is worth the third-best rating of those forty here. The
    model itself is left out of both lists, so its own index value cannot vouch
    for itself. The readings are averaged.
    """
    others = fit.ranked[fit.ranked != row]
    readings, used = [], []
    for key, column in columns:
        if not math.isfinite(column[row]):
            continue
        peers = others[np.isfinite(column[others])]
        if len(peers) < OUTSIDE_MIN_FIELD - 1:
            continue
        scores, ratings = np.sort(column[peers]), np.sort(fit.rating[peers])
        below = np.searchsorted(scores, column[row], "left")
        level = np.searchsorted(scores, column[row], "right")
        standing = (below + level) / 2.0 - 0.5
        readings.append(np.interp(standing, np.arange(len(ratings)), ratings))
        used.append(key)
    if len(readings) < 2:
        return None
    return _place(float(np.mean(readings)), fit.rating[others]), used


def index_notes(
    models: list[dict[str, Any]],
    doc: dict[str, Any],
    index: IndexDef,
    fit: Ratings,
    values: dict[str, int | None],
) -> dict[str, dict[str, Any]]:
    """Model name -> what a reader should know about its rank on this index.
    None of it changes a value.

      * "rank": the place `values` gives it among every ranked model, closed
        ones included, equal values sharing a place;
      * "rank_range": [best, worst] of that rank when the benchmark weights are
        shuffled (rank_ranges(); omitted for a model on one benchmark);
      * "outside": {"rank", "from"}, where its results on benchmarks not in the
        index point to (outside_rank(); omitted when too few say anything);
      * "check": true when the value deserves a second look: it rests on less
        than OUTSIDE_THIN_SHARE of the weight, and outside evidence places it
        well below its rank. A few benchmarks can flatter a model, and nothing
        inside the index can show that they do.
        It is a hint, not a verdict: a model can simply be better at this than
        at everything else.
    """
    if not len(fit.ranked):
        return {}
    published = np.array([values[fit.table.names[row]] for row in fit.ranked])
    ranges = rank_ranges(fit)
    columns = outside_columns(models, doc, index, fit)
    margin = max(OUTSIDE_PLACES, round(OUTSIDE_FIELD_SHARE * len(fit.ranked)))
    covered = fit.table.covered()
    notes: dict[str, dict[str, Any]] = {}
    for position, row in enumerate(fit.ranked):
        rank = _place(published[position], published)
        note: dict[str, Any] = {"rank": rank}
        if int(row) in ranges:
            best, worst = ranges[int(row)]
            # The published rank is always inside its own range.
            note["rank_range"] = [min(best, rank), max(worst, rank)]
        outside = outside_rank(fit, columns, int(row))
        if outside is not None:
            place, used = outside
            note["outside"] = {"rank": place, "from": used}
            if covered[row] < OUTSIDE_THIN_SHARE and place - rank >= margin:
                note["check"] = True
        notes[fit.table.names[row]] = note
    return notes


def index_coverage(
    models: list[dict[str, Any]],
    index: IndexDef,
    factors: dict[str, RevisionFactor] | None = None,
) -> dict[str, dict[str, Any]]:
    """Model name -> what one index value rests on, for every model measured
    on at least one of the benchmarks that rank anybody.

      * "measured": the ones the model carries a score on, in INDEXES order;
      * "of": how many there are;
      * "share": the share of the index's weight those cover -- the quantity
        MIN_SCORED_FRACTION is a bar on, rounded to three places;
      * "converted": the benchmarks answered by a revision conversion rather
        than by a number the current board published (omitted when none);
      * "second_hand": the benchmarks answered by a second-hand score, whose
        comparisons count SECOND_HAND_WEIGHT (omitted when none).

    This is what the page shows beside an index value, so a reader can see
    that a Vision score rests on MMMU Pro alone, or that a Coding score leans
    on a converted archive, without re-deriving it. refresh() and main() add
    index_notes()' keys to each ranked model's record before it is stored.
    """
    if factors is None:
        factors = revision_factors(models)
    live = live_benchmarks(models, index, factors)
    result: dict[str, dict[str, Any]] = {}
    for model in models:
        name = model.get("name")
        if not isinstance(name, str) or not name:
            continue
        keys = [
            (key, share)
            for key, share, _ in live
            if math.isfinite(index_score(model, key, factors))
        ]
        if not keys:
            continue
        record: dict[str, Any] = {
            "measured": [key for key, _ in keys],
            "of": len(live),
            "share": round(sum(share for _, share in keys), 3),
        }
        converted = [key for key, _ in keys if is_converted(model, key, factors)]
        if converted:
            record["converted"] = converted
        second_hand = [
            key for key, _ in keys if is_second_hand(model, key, factors)
        ]
        if second_hand:
            record["second_hand"] = second_hand
        result[name] = record
    return result


def scored_count(
    model: dict[str, Any],
    index: IndexDef,
    factors: dict[str, RevisionFactor] | None = None,
) -> int:
    """How many contributing benchmarks this model actually has a score on.

    Counts a revision fallback in `factors`, because the model was measured on
    that benchmark -- on its retired board -- and the index ranks it
    accordingly.
    """
    return sum(
        1
        for key, _ in index.contributing
        if math.isfinite(index_score(model, key, factors))
    )


def put_first(mapping: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    """Same mapping with `key` set and moved to the front, so the score keys
    stay in the benchmark order llm.json declares (the derived indexes are the
    leading columns)."""
    rest = {k: v for k, v in mapping.items() if k != key}
    return {key: value, **rest}


def validate(doc: dict[str, Any]) -> list[str]:
    problems = []
    benchmarks = doc.get("benchmarks")
    if not isinstance(benchmarks, dict):
        return ['"benchmarks" is missing or not an object']
    index_keys = {index.key for index in INDEXES}
    for index in INDEXES:
        if index.key not in benchmarks:
            problems.append(
                f'benchmark "{index.key}" is not declared in "benchmarks"; '
                "add its label, description and icon there first"
            )
        missing = [key for key, _ in index.contributing if key not in benchmarks]
        if missing:
            problems.append(
                f'benchmarks contributing to "{index.key}" absent from '
                '"benchmarks": ' + ", ".join(missing)
            )
        derived = index_keys.intersection(key for key, _ in index.contributing)
        if derived:
            problems.append(
                f'"{index.key}" cannot aggregate a derived column: '
                + ", ".join(sorted(derived))
            )
    if composite_declared(doc):
        stray = [
            key for key, _ in OPENBENCH_INDEX.components if key not in index_keys
        ]
        if stray:
            problems.append(
                f'"{OPENBENCH_INDEX.key}" averages fitted indexes only, not: '
                + ", ".join(stray)
            )
    return problems


def apply_index(
    doc: dict[str, Any], index: IndexDef, values: dict[str, int | None]
) -> list[tuple[str, int | None, int | None]]:
    """Write one computed index into the models of `doc`, in memory only, and
    return the (model, old, new) triples that moved.

    Nothing reaches disk here, so a caller can decide whether to save (main()
    saves only with -w) and a rewritten score plus its refreshed indexes land
    in one write instead of two.
    """
    url = source_url(doc, index)
    changes: list[tuple[str, int | None, int | None]] = []
    for model in doc.get("models") or []:
        name = model.get("name")
        if not isinstance(name, str) or name not in values:
            continue

        scores = model.get("scores")
        if not isinstance(scores, dict):
            scores = {}
        old = scores.get(index.key)
        new = values[name]
        model["scores"] = put_first(scores, index.key, new)

        updated = model.get("scores_updated")
        if not isinstance(updated, dict):
            updated = {}
        model["scores_updated"] = put_first(
            updated, index.key, updated.get(index.key)
        )

        # The index is computed, not read off a leaderboard, so it cites the
        # page that documents how it is computed rather than nothing at all --
        # a reader who clicks the value gets the method. An unranked model
        # reports no source, the same way it reports no date.
        sources = model.get("scores_source")
        if not isinstance(sources, dict):
            sources = {}
        model["scores_source"] = put_first(
            sources, index.key, url if new is not None else None
        )

        if old != new:
            changes.append((name, old, new))
            if new is None:
                # No value, no date: an unranked model reports neither.
                model["scores_updated"][index.key] = None
            else:
                stamp_score_updated(model, index.key)
    return changes


def apply_coverage(
    doc: dict[str, Any],
    per_index: dict[str, tuple[dict[str, int | None], dict[str, dict[str, Any]]]],
) -> int:
    """Write each model's index_coverage record -- index key -> what that value
    rests on (see index_coverage()) -- for every index the model is ranked on,
    in INDEXES order, and return how many models' records changed.

    `per_index` maps an index key to (its computed values, its coverage). An
    unranked model reports no coverage for that index, the same way it reports
    no source or date, and a model ranked on none carries no record at all.
    """
    changed = 0
    for model in doc.get("models") or []:
        name = model.get("name")
        if not isinstance(name, str):
            continue
        record = {
            index.key: per_index[index.key][1][name]
            for index in INDEXES
            if index.key in per_index
            and per_index[index.key][0].get(name) is not None
            and name in per_index[index.key][1]
        }
        if record != (model.get("index_coverage") or {}):
            changed += 1
        if record:
            model["index_coverage"] = record
        else:
            model.pop("index_coverage", None)
    return changed


def _logical_cpus() -> int:
    counter = getattr(os, "process_cpu_count", None) or os.cpu_count
    return counter() or 1


def _physical_cpus() -> int:
    """Cores rather than hyperthreads, where Linux says which is which.

    The GitHub runner reports 4 CPUs that are 2 cores with two threads each:
    two CPU-bound processes there run at full speed, four at half speed each.
    For a fit that waits on its slowest member that halving is the whole
    difference -- one took 29s beside three others and 15s on a
    core of its own. Anything unreadable falls back to the logical count.
    """
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return _logical_cpus()
    siblings = set()
    for cpu in cpus:
        try:
            path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            with open(path, encoding="utf-8") as handle:
                siblings.add(handle.read().strip())
        except OSError:
            return _logical_cpus()
    return len(siblings) or _logical_cpus()


def _index_jobs(most: int) -> int:
    """Worker processes for the index fits: AI_BENCH_INDEX_JOBS, else one per
    core, and never more than there is work for."""
    default = _physical_cpus()
    try:
        jobs = int(os.getenv("AI_BENCH_INDEX_JOBS", "0")) or default
    except ValueError:
        jobs = default
    return max(1, min(jobs, most))


# One index computed: its values, and what a reader should know about each
# ranked model's place (index_notes).
IndexResult = tuple[dict[str, int | None], dict[str, dict[str, Any]]]


def _timed_index(
    models: list[dict[str, Any]],
    doc: dict[str, Any],
    index: IndexDef,
    factors: dict[str, RevisionFactor],
) -> tuple[IndexResult, float]:
    started = time.monotonic()
    fit = rate_index(models, doc, index, factors)
    values = index_values(models, fit)
    notes = index_notes(models, doc, index, fit, values)
    return (values, notes), time.monotonic() - started


# How long each index's fit took last time, so the next run can start the
# slowest first. Under ~/.cache/ai-bench, which the workflow carries between
# runs; a missing or unreadable file only costs the ordering, never a value.
FIT_SECONDS_PATH = Path(os.path.expanduser("~/.cache/ai-bench/index-fit-seconds.json"))


def _longest_first(indexes: list[IndexDef]) -> list[IndexDef]:
    try:
        seconds = json.loads(FIT_SECONDS_PATH.read_text(encoding="utf-8"))
        if not isinstance(seconds, dict):
            seconds = {}
    except (OSError, ValueError):
        seconds = {}

    def cost(index: IndexDef) -> float:
        value = seconds.get(index.key)
        return float(value) if isinstance(value, (int, float)) else 0.0

    # sorted() is stable: with no record, INDEXES order stands.
    return sorted(indexes, key=cost, reverse=True)


def _remember_fit_seconds(seconds: dict[str, float]) -> None:
    try:
        FIT_SECONDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = FIT_SECONDS_PATH.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(seconds, sort_keys=True), encoding="utf-8")
        os.replace(temporary, FIT_SECONDS_PATH)
    except OSError:
        pass


def compute_all(
    models: list[dict[str, Any]],
    doc: dict[str, Any],
    factors: dict[str, RevisionFactor],
) -> dict[str, IndexResult]:
    """Every index's values and notes, side by side in worker processes.

    The indexes are independent -- each reads only the scores, never another
    index's column -- and CPU bound. The values themselves are quick; the time
    goes into the RANGE_ROUNDS refits behind the rank ranges, a few seconds an
    index. Every one is the same function on the same inputs, so the results are
    identical to the sequential loop's, bit for bit.

    AI_BENCH_INDEX_JOBS=1 (or a machine with one CPU) runs them in turn, and so
    does any failure to start the pool -- a sandbox without process support
    must cost speed, never the refresh.
    """
    indexes = list(INDEXES)
    jobs = _index_jobs(len(indexes))
    results: dict[str, tuple[IndexResult, float]] = {}
    if jobs > 1:
        try:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            started = time.monotonic()
            # spawn, not fork: update.py reaches here with its fetcher threads
            # still around, and forking a threaded process can deadlock on a
            # lock some other thread held. A fresh interpreter costs a fraction
            # of a second against a fit of several.
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
                # Longest first. The pool's queue is first come, first
                # served, and the wall time is bounded by the slowest fit, so
                # that one has to start at once rather than wait behind five
                # short ones -- on CI's hyperthreaded runner it even ran at
                # half speed while they shared its core.
                futures = {
                    index.key: pool.submit(_timed_index, models, doc, index, factors)
                    for index in _longest_first(indexes)
                }
                results = {key: future.result() for key, future in futures.items()}
            _remember_fit_seconds({key: seconds for key, (_, seconds) in results.items()})
            report(f"{len(indexes)} index fits side by side", started)
        except (OSError, RuntimeError, ImportError) as exc:
            # BrokenProcessPool is a RuntimeError. Whatever ran is discarded and
            # everything is fitted again in turn, so a half-finished pool
            # cannot leave a mix behind.
            print(f"  index fits: no worker processes ({exc}); fitting in turn", file=sys.stderr)
            results = {}
    if not results:
        results = {index.key: _timed_index(models, doc, index, factors) for index in indexes}
    for index in reversed(indexes):
        print(f"  {index.key}: {results[index.key][1]:.1f}s", file=sys.stderr)
    return {key: result for key, (result, _) in results.items()}


def with_notes(
    coverage: dict[str, dict[str, Any]], notes: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """index_coverage()'s records with index_notes()' keys added to them."""
    return {name: {**record, **notes.get(name, {})} for name, record in coverage.items()}


def refresh(doc: dict[str, Any]) -> list[tuple[str, str, int | None, int | None]]:
    """Recompute the derived columns in `doc` in memory; returns the changes as
    (index key, model, old, new) tuples.

    For the tools that write llm.json themselves -- edit.py -- so a hand-edited
    score cannot leave a stale index behind. Raises ValueError when llm.json is
    shaped wrong, which is a configuration error rather than something to paper
    over.
    """
    problems = validate(doc)
    if problems:
        raise ValueError("; ".join(problems))
    models = doc.get("models")
    if not isinstance(models, list):
        raise ValueError('"models" is missing or not a list')
    # The reference rows decide which field each index is computed over, so the
    # flag is brought in step with reference-models.json before anything is
    # ranked -- a slug added to that list takes effect on the next refresh.
    apply_reference_flags(doc)
    changes: list[tuple[str, str, int | None, int | None]] = []
    factors = revision_factors(models)
    per_index: dict[str, tuple[dict[str, int | None], dict[str, dict[str, Any]]]] = {}
    # Applied back to front because put_first prepends: the last index applied
    # ends up leading each model's maps, so the keys sit in INDEXES order.
    computed = compute_all(models, doc, factors)
    for index in reversed(INDEXES):
        values, notes = computed[index.key]
        coverage = with_notes(index_coverage(models, index, factors), notes)
        per_index[index.key] = (values, coverage)
        changes.extend(
            (index.key, name, old, new)
            for name, old, new in apply_index(doc, index, values)
        )
    apply_coverage(doc, per_index)
    # Last, because it reads the component values just written -- and last
    # applied is first in each model's maps, which is where the overall column
    # belongs.
    if composite_declared(doc):
        changes.extend(
            (OPENBENCH_INDEX.key, name, old, new)
            for name, old, new in apply_index(
                doc, OPENBENCH_INDEX, compute_composite(models)
            )
        )
    # Every index is final now, so this is where a place on one can be said to
    # have moved -- for every caller at once (update.py, edit.py, prune.py,
    # the admin answers), the same way _history.sync() serves the scores.
    _rankings.sync(doc)
    return changes


def refresh_and_report(
    doc: dict[str, Any],
) -> list[tuple[str, str, int | None, int | None]]:
    """refresh() for the tools that write llm.json for their own reasons, with
    the reporting they all want: a line per index naming how many models moved,
    and a warning instead of an exception when llm.json is shaped wrong.

    Every writer of "scores" or "models" has to call this before saving --
    update.py after a fetch, edit.py after a hand edit, prune.py after dropping
    a model -- because an index is a function of the whole table: a score that
    changes, or a model that leaves, re-ranks everyone else. Not reporting a
    problem loudly here is deliberate: the caller's own write is what the user
    asked for, and ./derive_indexes.py can repair the columns afterwards.
    """
    try:
        changes = refresh(doc)
    except ValueError as exc:
        print(
            f"Warning: could not recompute the derived indexes ({exc}); "
            "run ./derive_indexes.py once llm.json is fixed",
            file=sys.stderr,
        )
        return []
    for key in [OPENBENCH_INDEX.key, *(index.key for index in INDEXES)]:
        moved = sum(1 for changed, *_ in changes if changed == key)
        if moved:
            print(f"Recomputed {key} for {moved} model(s)")
    return changes


def report_stored(
    doc: dict[str, Any], by_name: dict[str, dict[str, Any]], top: int
) -> int:
    """Print the ranking llm.json already holds, computing nothing.

    update.py refreshes every index in memory before it writes, so on the
    update-all path the columns in the file are this run's, and recomputing
    them to look at them cost a second full fit -- 41 seconds of a 439-second
    refresh, whose usual verdict is "up to date. Nothing to do." This prints
    the same tables from the stored values instead.

    It is a report, not a check: a file whose columns are stale reports its
    stale columns without complaint. `./derive_indexes.py -w` is still the
    thing that recomputes and repairs, and still what to run on a file edited
    by hand -- the one cheap check made here is that the columns exist at all,
    since a missing key means no writer ever got to them and the tables below
    would quietly be a report about nothing.
    """
    # Where apply_index put them: alongside the measured scores, so the derived
    # columns read like any other column to every consumer.
    stored = {
        name: model["scores"] if isinstance(model.get("scores"), dict) else {}
        for name, model in by_name.items()
    }
    # The factors read only the stored scores, so this costs nothing and keeps
    # the report line for line what a refit prints.
    print_conversions(revision_factors(list(by_name.values())))
    # Reversed like main()'s own loop, so the report reads in the order every
    # log of this script has ever printed it in.
    for index in reversed(INDEXES):
        values = {name: scores.get(index.key) for name, scores in stored.items()}
        missing = [name for name, scores in stored.items() if index.key not in scores]
        ranked = sum(1 for value in values.values() if isinstance(value, int))
        print(
            f"{index.key}: {len(values)} model(s): {ranked} ranked, "
            f"{len(values) - ranked} unranked "
            f"(< {evidence_bar(index):.0%} of the weight of "
            f"{len(index.contributing)} benchmarks)"
        )
        if missing:
            print(
                f"Warning: {len(missing)} model(s) carry no {index.key} at all "
                f"(first: {missing[0]}); run ./derive_indexes.py -w",
                file=sys.stderr,
            )

        if top:
            best = sorted(
                ((value, name) for name, value in values.items() if isinstance(value, int)),
                reverse=True,
            )[:top]
            if best:
                print(f"\nTop {len(best)} by {index.key}:")
                for rank, (value, name) in enumerate(best, start=1):
                    coverage = (by_name[name].get("index_coverage") or {}).get(
                        index.key
                    )
                    print(f"  {rank:2d}. {fmt(value):>9s}  {name:40s} {describe(coverage)}")
        print()

    if composite_declared(doc):
        print_composite(
            {name: stored[name].get(OPENBENCH_INDEX.key) for name in stored}, top
        )

    print("Reported from the stored values; nothing recomputed.")
    return 0


def print_composite(values: dict[str, Any], top: int) -> None:
    """The overall column's line and top list, in the shape every fitted
    index prints."""
    ranked = sorted(
        (
            (value, name)
            for name, value in values.items()
            if isinstance(value, int) and not isinstance(value, bool)
        ),
        reverse=True,
    )
    weights = ", ".join(
        f"{key} {weight:g}" for key, weight in OPENBENCH_INDEX.components
    )
    print(
        f"{OPENBENCH_INDEX.key}: {len(values)} model(s): {len(ranked)} ranked, "
        f"{len(values) - len(ranked)} unranked (not ranked on all of {weights})"
    )
    if top and ranked:
        print(f"\nTop {min(top, len(ranked))} by {OPENBENCH_INDEX.key}:")
        for rank, (value, name) in enumerate(ranked[:top], start=1):
            print(f"  {rank:2d}. {fmt(value):>9s}  {name}")
    print()


def print_conversions(factors: dict[str, RevisionFactor]) -> None:
    """Which revision fallbacks are in use this run, and on what overlap."""
    for key, older in REVISION_FALLBACKS.items():
        fitted = factors.get(key)
        if fitted is None:
            print(
                f"{key}: no conversion from {older} (fewer than "
                f"{MIN_FALLBACK_OVERLAP} models on both boards)"
            )
        else:
            print(
                f"{key}: {older} converted x{fitted.factor:.3f}, fitted on "
                f"{fitted.overlap} models on both boards"
            )
    print()


def describe(coverage: dict[str, Any] | None) -> str:
    """One model's index_coverage record as the CLI prints it beside a value:
    "3/5 measured (62%)", how many of those are converted or second-hand, the
    rank range, and the outside rank where it argues with the value ("check")."""
    if not isinstance(coverage, dict):
        return "coverage not recorded"
    text = (
        f"{len(coverage.get('measured') or [])}/{coverage.get('of', 0)} measured "
        f"({coverage.get('share', 0):.0%})"
    )
    notes = []
    if coverage.get("converted"):
        notes.append(f"{len(coverage['converted'])} converted")
    if coverage.get("second_hand"):
        notes.append(f"{len(coverage['second_hand'])} second-hand")
    if coverage.get("rank_range"):
        best, worst = coverage["rank_range"]
        notes.append(f"range {best}-{worst}")
    if coverage.get("check"):
        notes.append(f"check: outside evidence says about {coverage['outside']['rank']}")
    return f"{text}, {', '.join(notes)}" if notes else text


def fmt(value: int | None) -> str:
    # Grouped only in this script's output; llm.json keeps a plain integer.
    return "—" if value is None else f"{value:,}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "json_file",
        nargs="?",
        default=str(DEFAULT_LLM_JSON),
        help='Path to JSON file to read/update (default: "./llm.json" next to this script)',
    )
    parser.add_argument(
        "--top",
        "-t",
        type=int,
        default=15,
        help="How many top-ranked models to print per index (default: 15, 0 for none).",
    )
    parser.add_argument(
        "--write",
        "-w",
        action="store_true",
        help="Write changes back to the input JSON file (default is dry-run).",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Print the ranking already stored in the file instead of fitting "
        "it again, for a caller that has just refreshed it -- update-all after "
        "update.py. Computes nothing and writes nothing.",
    )
    args = parser.parse_args()

    path = Path(args.json_file)
    doc = json.loads(path.read_text(encoding="utf-8"))

    problems = validate(doc)
    if problems:
        for problem in problems:
            print(f"Error: {problem}", file=sys.stderr)
        return 1

    models = doc.get("models")
    if not isinstance(models, list):
        print(f'Error: "models" in {path} is missing or not a list', file=sys.stderr)
        return 1

    by_name = {
        model["name"]: model for model in models if isinstance(model.get("name"), str)
    }

    # Same step refresh() takes, for the same reason: which rows are reference
    # rows decides the field each index is ranked over, so the flag is brought
    # in step with reference-models.json before anything is computed.
    for name, marked in apply_reference_flags(doc):
        print(f"{name}: {'now' if marked else 'no longer'} a reference model")

    if args.report_only:
        return report_stored(doc, by_name, args.top)

    all_changes: list[tuple[str, str, int | None, int | None]] = []
    restamped = 0
    started_all = time.monotonic()
    factors = revision_factors(models)
    print_conversions(factors)
    per_index: dict[str, tuple[dict[str, int | None], dict[str, dict[str, Any]]]] = {}
    computed = compute_all(models, doc, factors)
    for index in reversed(INDEXES):
        values, notes = computed[index.key]
        coverage = with_notes(index_coverage(models, index, factors), notes)
        per_index[index.key] = (values, coverage)

        ranked = sum(1 for value in values.values() if value is not None)
        print(
            f"{index.key}: {len(values)} model(s): {ranked} ranked, "
            f"{len(values) - ranked} unranked "
            f"(< {evidence_bar(index):.0%} of the weight of "
            f"{len(index.contributing)} benchmarks)"
        )

        # Counted before the write, because apply_index leaves nothing to
        # compare against afterwards. A run whose values all hold still can
        # carry a source restamp -- the column's URL changed in llm.json, or
        # the value predates the source being recorded at all -- and that is
        # worth writing.
        url = source_url(doc, index)
        restamped += sum(
            1
            for name, value in values.items()
            if (by_name[name].get("scores_source") or {}).get(index.key)
            != (url if value is not None else None)
        )

        # In memory only; the file is written further down, and only with -w.
        changes = apply_index(doc, index, values)
        all_changes.extend((index.key, name, old, new) for name, old, new in changes)

        if args.top:
            best = sorted(
                ((value, name) for name, value in values.items() if value is not None),
                reverse=True,
            )[: args.top]
            if best:
                print(f"\nTop {len(best)} by {index.key}:")
                for rank, (value, name) in enumerate(best, start=1):
                    print(
                        f"  {rank:2d}. {fmt(value):>9s}  {name:40s} "
                        f"{describe(coverage.get(name))}"
                    )
        print()

    recovered = apply_coverage(doc, per_index)
    if composite_declared(doc):
        # After the loop: it averages the values apply_index just wrote.
        values = compute_composite(models)
        url = source_url(doc, OPENBENCH_INDEX)
        restamped += sum(
            1
            for name, value in values.items()
            if (by_name[name].get("scores_source") or {}).get(OPENBENCH_INDEX.key)
            != (url if value is not None else None)
        )
        changes = apply_index(doc, OPENBENCH_INDEX, values)
        all_changes.extend(
            (OPENBENCH_INDEX.key, name, old, new) for name, old, new in changes
        )
        print_composite(values, args.top)
    report("all indexes", started_all)

    # The ranking record follows the columns it describes: a refit that moved
    # a model's place (a changed method, a hand-edited file) is news the same
    # way a refresh's is. Counted before the "up to date" check, since a file
    # that has never carried the record is worth writing for it alone.
    ranked_before = json.dumps(doc.get(_rankings.ROOT_FIELD), sort_keys=True)
    ranking_changes = _rankings.sync(doc)
    ranking_stale = json.dumps(doc.get(_rankings.ROOT_FIELD), sort_keys=True) != ranked_before

    if not all_changes and not restamped and not recovered and not ranking_stale:
        print("The derived indexes are up to date. Nothing to do.")
        return 0

    if all_changes:
        print(f"{len(all_changes)} value(s) change:")
        for key, name, old, new in sorted(all_changes, key=lambda c: (c[0], c[1])):
            print(f"  {key:14s} {name:40s} {fmt(old):>9s} -> {fmt(new):>9s}")
    if restamped:
        print(f"\n{restamped} source URL(s) restamped")
    if recovered:
        print(f"\n{recovered} model(s) with a changed index_coverage record")
    if ranking_changes:
        print(f"\n{ranking_changes} ranking change(s) recorded in {_rankings.ROOT_FIELD}")

    if not args.write:
        print("\ndry-run only, pass --write to persist changes")
        return 0

    started_write = time.monotonic()
    _history.sync(doc)
    path.write_text(json.dumps(doc, **JSON_DUMP_KWARGS) + "\n", encoding="utf-8")
    report(f"_history.sync + write {path.name}", started_write)
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
