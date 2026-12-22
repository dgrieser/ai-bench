#!/usr/bin/env python3
"""Tests for mapping targets that flip a card's number (_inverse.py).

Run with ./test_inverse.py
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import _answers
import _inverse
import _mapping_index
import _matching
import pending_prompts
import propose
import update
from _huggingface_mapping import HF_MAPPING, UNMAPPABLE, load_hf_to_key_mapping

HERE = Path(__file__).resolve().parent
DOC = json.loads((HERE / "llm.json").read_text(encoding="utf-8"))
TARGETS = _inverse.targets(DOC)
RATE_1_0 = "aa_omniscience_hallucination_1_0"
RATE_1_1 = "aa_omniscience_hallucination_1_1"
INV_1_0 = _inverse.PREFIX + RATE_1_0
INV_1_1 = _inverse.PREFIX + RATE_1_1
HF = "update_huggingface_mapping.py"

# label -> whether it prints the complement of a hallucination rate
LABELS = {
    "AA-Omniscience v1.1 Non-hallucination": True,
    "AA-Omniscience Non-Hallucination Rate": True,
    "AA-Omni. Non-Halluc.": True,
    "AA-Omni-Public Non-hallu": True,
    "AA-Omniscience (1 \u2212 Hallucination Rate)": True,
    "AA-Omniscience 100% - hallucination": True,
    "AA-Omniscience hallucination-free answers": True,
    "AA-Omniscience no hallucinations": True,
    "AA-Omniscience Hallucination Rate": False,
    "AA-Omniscience v1.1 - Hallucination Rate": False,
    "AA-Omniscience v1 - Hallucination Rate": False,
    "AA-Omniscience v1.1 Accuracy": False,
    "Arena Text non-English": False,
    "HLE (no tools)": False,
}


class TestLabels(unittest.TestCase):
    def test_a_negated_metric_is_told_from_the_metric(self) -> None:
        for label, expected in LABELS.items():
            with self.subTest(label):
                self.assertIs(_inverse.prints_inverse(label, RATE_1_1), expected)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_page_reads_labels_the_same_way(self) -> None:
        html = (HERE / "_admin" / "index.html").read_text(encoding="utf-8")
        source = re.search(r"^function printsInverse\(.*?^}", html, re.S | re.M).group(0)
        script = f"{source}\nconsole.log(JSON.stringify({json.dumps(list(LABELS))}.map((l) => printsInverse(l, {json.dumps(RATE_1_1)}))))"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(out.stdout), list(LABELS.values()))

    def test_a_stated_version_picks_the_column(self) -> None:
        self.assertEqual(_inverse.detect("AA-Omniscience v1.1 Non-hallucination", TARGETS), [INV_1_1])
        self.assertEqual(_inverse.detect("AA-Omniscience v1 non-hallucination", TARGETS), [INV_1_0])
        self.assertEqual(_inverse.detect("AA-Omni. Non-Halluc.", TARGETS), [INV_1_1, INV_1_0])

    def test_another_benchmarks_non_hallucination_is_not_this_one(self) -> None:
        self.assertEqual(_inverse.detect("SimpleQA non-hallucination", TARGETS), [])


class TestMappingFile(unittest.TestCase):
    def test_every_inverse_line_names_a_real_target(self) -> None:
        for label, target in load_hf_to_key_mapping().items():
            if target.startswith(_inverse.PREFIX):
                self.assertIn(target, TARGETS, label)

    def test_no_label_is_filed_the_wrong_way_round(self) -> None:
        raw = json.loads(HF_MAPPING.read_text(encoding="utf-8"))
        wrong = [
            label for label, value in raw.items()
            if value != UNMAPPABLE and _inverse.PREFIX + value in TARGETS
            and _inverse.prints_inverse(label, value)
        ]
        self.assertEqual(wrong, [])


class TestIngest(unittest.TestCase):
    def read(self, scores, mapping, lower=frozenset({RATE_1_1})):
        tmp = Path(tempfile.mkdtemp()) / "map.json"
        tmp.write_text(json.dumps(mapping), encoding="utf-8")
        payload = json.dumps([{"model": "m", "repo": "o/m", "scores": scores}])
        done = types.SimpleNamespace(returncode=0, stdout=payload, stderr="")
        with mock.patch.object(update, "run_fetch", return_value=done):
            return {k: v for k, (v, _url) in
                    update.fetch_huggingface_data(Path("x.py"), tmp, lower)["m"].items()}

    def test_the_number_is_flipped(self) -> None:
        self.assertEqual(self.read({"NH": 54.9, "Acc": 36.7}, {"NH": INV_1_1, "Acc": "acc"}),
                         {RATE_1_1: 45.1, "acc": 36.7})

    def test_the_best_of_two_runs_is_the_lower_rate(self) -> None:
        self.assertEqual(self.read({"A": 50.0, "B": 60.0}, {"A": INV_1_1, "B": INV_1_1}), {RATE_1_1: 40.0})

    def test_update_passes_the_lower_is_better_columns(self) -> None:
        self.assertEqual(_inverse.lower_is_better(DOC), {RATE_1_0, RATE_1_1})


class TestReceived(unittest.TestCase):
    def test_a_flipped_label_still_gets_its_pill(self) -> None:
        doc = {"benchmarks": {RATE_1_1: {}}, "models": [{
            "name": "m", "scores": {RATE_1_1: 28.4},
            "scores_source": {RATE_1_1: "https://huggingface.co/org/m"}}]}
        rid = _mapping_index.HF_LABEL_ROUTE
        got = _mapping_index.received(doc, {rid: {"NH": INV_1_1, "Rate": RATE_1_1}},
                                      crawl={"m": {"NH": 71.6, "Rate": 71.6}})
        self.assertEqual(got[rid], {"NH": [["m", 28.4, 0]]})


class TestAnswers(unittest.TestCase):
    UNIVERSES = {propose.MODELS: ["m"], propose.AA_SLUGS: [],
                 propose.BENCHMARKS: [RATE_1_1, "hle"], propose.INVERSE: [INV_1_1]}

    def validate(self, answer, route=HF, route_kind="*", kind="mapping-edit"):
        with mock.patch.object(_answers, "current_value", return_value=None):
            _ok, failures = _answers.validate(
                [{"kind": kind, "route": route, "route_kind": route_kind,
                  "subject": "AA-Omniscience v1.1 Non-hallucination", "answer": answer, "if_previous": None}],
                llm_path=HERE / "llm.json", universes=self.UNIVERSES, require_queue=False)
        return [f.message for f in failures]

    def test_the_inverse_is_accepted_and_the_trap_refused(self) -> None:
        for kind in ("mapping", "mapping-edit"):
            with self.subTest(kind):
                self.assertEqual(self.validate(INV_1_1, kind=kind), [])
                self.assertIn(f"map it onto '{INV_1_1}'", self.validate(RATE_1_1, kind=kind)[0])
                self.assertIn("not one of the known", self.validate("inverse:hle", kind=kind)[0])

    def test_only_the_card_labels_take_it(self) -> None:
        messages = self.validate(INV_1_1, "update_llmstats_mapping.py", "llmstats-benchmark")
        self.assertIn("not one of the known", messages[0])


class TestSuggestions(unittest.TestCase):
    LABEL = "AA-Omniscience v1.1 Non-hallucination"

    def detect(self, label, options, doc=None, crawl=None):
        graded = [_matching.Match(o, _matching.WEAK, "matched") for o in options]
        return pending_prompts.detect_label(label, graded, TARGETS, doc or {}, crawl or {})

    def test_the_label_alone_puts_the_flipped_column_first(self) -> None:
        got = self.detect(self.LABEL, ["aa_omniscience_1_1", RATE_1_1])
        self.assertEqual([m.option for m in got], [INV_1_1, "aa_omniscience_1_1"])
        self.assertEqual(got[0].confidence, pending_prompts.DETECTED)

    def model(self, stored, source="https://artificialanalysis.ai/models/m"):
        return {"models": [{"name": "m", "scores": stored, "scores_source": dict.fromkeys(stored, source)}]}

    def test_the_numbers_settle_an_unstated_version(self) -> None:
        got = self.detect("AA-Omniscience Non-Hallucination", [],
                          self.model({RATE_1_0: 45.1, RATE_1_1: 33.0}),
                          {"m": {"AA-Omniscience Non-Hallucination": 54.9}})
        self.assertEqual((got[0].option, got[0].confidence), (INV_1_0, pending_prompts.DETECTED))
        self.assertIn("100 - 54.9 = 45.1", got[0].reason)
        self.assertEqual(got[1].confidence, _matching.WEAK)

    def test_the_numbers_pick_between_ordinary_columns(self) -> None:
        got = self.detect("AA-Omniscience", ["aa_omniscience_1_1", "aa_omniscience_accuracy_1_1"],
                          self.model({"aa_omniscience_1_1": 8.2, "aa_omniscience_accuracy_1_1": 36.7}),
                          {"m": {"AA-Omniscience": 36.7}})
        self.assertEqual(got[0].option, "aa_omniscience_accuracy_1_1")

    def test_a_cards_own_number_proves_nothing(self) -> None:
        got = self.detect("AA-Omniscience", ["aa_omniscience_1_1"],
                          self.model({"aa_omniscience_1_1": 8.2}, "https://huggingface.co/o/m"),
                          {"m": {"AA-Omniscience": 8.2}})
        self.assertEqual(got[0].confidence, _matching.WEAK)

    def test_two_unversioned_columns_are_left_to_a_person(self) -> None:
        got = self.detect("AA-Omni. Non-Halluc.", [])
        self.assertEqual([(m.option, m.confidence) for m in got],
                         [(INV_1_1, _matching.WEAK), (INV_1_0, _matching.WEAK)])


if __name__ == "__main__":
    unittest.main()
