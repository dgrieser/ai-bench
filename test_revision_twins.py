#!/usr/bin/env python3
"""One published number never lands in two revisions of a benchmark. Run with ./test_revision_twins.py

Model cards routinely file a newer revision under an older dataset id: Flint
1.1's card (score-gap audit, 2026-12-04) and DaisyRose-27B's both carry their
SWE-bench Pro *v2* figure in structured eval results that name
`ScaleAI/SWE-bench_Pro`, the v1 public split. The HF ingest reads the id and,
for that dataset, the entry's note (fetch_huggingface.NOTED_REVISIONS), not the
prose. Where neither says v2 and no card exclusion does, the v2 number goes into
swe_bench_pro_public as well -- the same value, from the same page, in two
columns whose scales differ by twenty-odd points.

That signature is cheap to test for on the stored data: two revision columns
of one benchmark holding an identical value credited to one source page. A
genuine coincidence is possible but rare enough that it should be looked at,
and each one found so far has been a mislabelled revision.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (older or other split, newer revision): columns one page must never fill
# with the same number.
REVISION_PAIRS = (
    ("swe_bench_pro_public", "swe_bench_pro_2_0"),
    ("swe_bench_pro", "swe_bench_pro_2_0"),
    ("swe_bench_pro_public", "swe_bench_pro_hard_2_0"),
    ("swe_bench_pro_2_0", "swe_bench_pro_hard_2_0"),
    ("deepswe_1_0", "deepswe_1_1"),
    ("frontierswe_1_0", "frontierswe_2_0"),
    ("frontiercode_1_1", "frontiercode_2_0"),
    ("terminal_bench_2_0", "terminal_bench_2_1"),
    ("swe_atlas_qna_1_0", "swe_atlas_qna_1_1"),
    ("swe_atlas_rf_1_0", "swe_atlas_rf_1_1"),
    ("swe_atlas_tw_1_0", "swe_atlas_tw_1_1"),
    ("apex_agents_1_0", "apex_agents_1_1"),
    ("agents_last_exam_1_0", "agents_last_exam_1_1"),
    ("agents_last_exam_1_1", "agents_last_exam_1_5"),
    ("real_swe_1_0", "real_swe_1_1"),
    ("osworld_verified", "osworld_2_0_vendor"),
    ("aa_omniscience_1_0", "aa_omniscience_1_1"),
)

# Pairs whose scales are so far apart that one number in both is wrong whatever
# pages they came from: llm-stats copied Flint 1.1's v2 91.5 onto its v1 board,
# so the two cells named two different pages.
FAR_APART_PAIRS = (
    ("swe_bench_pro_public", "swe_bench_pro_2_0"),
    ("swe_bench_pro", "swe_bench_pro_2_0"),
)

# Cards known to file a newer revision under an older dataset id, and the
# label that must stay excluded for them.
KNOWN_MISFILED_CARDS = {
    "RadixArk/DaisyRose-27B": "ScaleAI/SWE-bench_Pro",
    "RecursiveSI/flint-v1.1": "ScaleAI/SWE-bench_Pro",
}

# Pairs where one page fills both columns for a legitimate reason, per model.
# (Terminal-Bench 4.0/4.1 is left out of REVISION_PAIRS altogether: 4.1 is
# 4.0's 66 tasks under hardened verifiers, and Artificial Analysis carries the
# same run in both for most models.)
ALLOWED: dict[str, set[tuple[str, str]]] = {
    # A coincidence, checked against the history: AA's page carried its
    # FrontierCode 1.1 run (23, read 2026-11-04) beside its 2.0 run, which read
    # 21.9 that day and only reached 23 on 2026-11-24.
    "minimax-m3": {("frontiercode_1_1", "frontiercode_2_0")},
    # A coincidence too: each index agrees with its own revision's accuracy and
    # hallucination rate (v1: 41.5 - 0.43 x 58.5 = 16.3; v1.1: 36.4 - 0.313 x
    # 63.6 = 16.5), and those differ between the revisions.
    "step-5-preview": {("aa_omniscience_1_0", "aa_omniscience_1_1")},
}


class TestRevisionTwins(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = json.loads((HERE / "llm.json").read_text(encoding="utf-8"))

    def test_the_pairs_name_real_columns(self) -> None:
        columns = set(self.doc["benchmarks"])
        for a, b in REVISION_PAIRS:
            with self.subTest(pair=(a, b)):
                self.assertIn(a, columns)
                self.assertIn(b, columns)

    def test_no_page_fills_two_revisions_with_one_number(self) -> None:
        twins = []
        for model in self.doc["models"]:
            scores = model.get("scores") or {}
            sources = model.get("scores_source") or {}
            for a, b in REVISION_PAIRS:
                if (a, b) in ALLOWED.get(model["name"], set()):
                    continue
                value = scores.get(a)
                if value is None or value != scores.get(b):
                    continue
                page = sources.get(a)
                if page is not None and page == sources.get(b):
                    twins.append(f"{model['name']}: {a} = {b} = {value} from {page}")
        self.assertEqual(
            twins, [],
            "one page filled two revisions with the same number -- usually a card "
            "filing a new revision under an old dataset id; add a "
            "huggingface-card-exclusions.json entry",
        )


    def test_no_v2_number_sits_in_a_v1_column_whatever_page_it_is_from(self) -> None:
        twins = [
            f"{model['name']}: {a} = {b} = {model['scores'][a]} "
            f"from {(model.get('scores_source') or {}).get(a)}"
            for model in self.doc["models"]
            for a, b in FAR_APART_PAIRS
            if (model.get("scores") or {}).get(a) is not None
            and model["scores"][a] == model["scores"].get(b)
        ]
        self.assertEqual(
            twins, [],
            "the older column holds the newer revision's number: find where its "
            "source says so, filter that row out, and clear the cell",
        )


class TestKnownMisfiledCards(unittest.TestCase):
    def test_their_exclusions_stay(self) -> None:
        raw = json.loads((HERE / "huggingface-card-exclusions.json").read_text(encoding="utf-8"))
        folded = {repo.casefold(): labels for repo, labels in raw.items() if not repo.startswith("#")}
        for repo, label in KNOWN_MISFILED_CARDS.items():
            with self.subTest(repo=repo):
                self.assertIn(label, folded.get(repo.casefold(), {}))


if __name__ == "__main__":
    unittest.main()
