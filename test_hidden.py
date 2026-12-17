#!/usr/bin/env python3
"""Tests for "hide until reported elsewhere" (see _hidden.py).

Run with ./test_hidden.py. Offline. What is guarded: the record is only for a
queued question answered with a model name (never an Artificial Analysis
one); applying it files the similar names other sources report today and
writes no mapping; the queue leaves the question out until another source
reports a similar name that was not filed, then brings it back naming it; and
hiding it again files that one too.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _answers
import _hidden
import pending_prompts
import propose
from test_answers import AnswersTestCase, TBENCH, LLMSTATS

HIDE = _answers.QUESTION_HIDE
OPENROUTER = "update_openrouter_mapping.py"
VALS = "update_vals_mapping.py"


def hide(**overrides) -> dict:
    record = {"kind": HIDE, "route": TBENCH, "route_kind": "mapping", "subject": "Some Model"}
    record.update(overrides)
    return record


class TestSimilar(unittest.TestCase):
    def test_the_admin_pages_likeness(self) -> None:
        self.assertTrue(_hidden.similar("google/lyria-4", "Lyria 4"))
        self.assertTrue(_hidden.similar("google/lyria-4", "lyria-4-pro"))
        self.assertTrue(_hidden.similar("google/gemini-4-neon", "gemini-4"))
        self.assertTrue(_hidden.similar("juice/juice-1", "Juice1"))
        self.assertFalse(_hidden.similar("google/lyria-4", "google/lyria-3-pro-preview"))
        self.assertFalse(_hidden.similar("google/lyria-4", "lyria"))
        self.assertFalse(_hidden.similar("google/lyria-4", "gemini-4"))

    def test_its_own_source_is_no_witness(self) -> None:
        reported = {(OPENROUTER, "google/lyria-4-pro"), (VALS, "google/lyria-4")}
        self.assertEqual(_hidden.witnesses_for(OPENROUTER, "google/lyria-4", reported),
                         {(VALS, "google/lyria-4")})


class TestValidation(AnswersTestCase):
    def test_a_queued_model_question_can_be_hidden(self) -> None:
        answer = self.accepted(hide())
        self.assertEqual((answer.kind, answer.route, answer.subject), (HIDE, TBENCH, "Some Model"))
        self.refused(hide(subject="Never Asked"), "not a question")
        self.refused(hide(answer="x"), "carries no 'answer'")
        self.refused(hide(route="../../etc/passwd"), "unknown route")

    def test_artificial_analysis_and_benchmark_questions_cannot(self) -> None:
        self.refused(hide(route=_answers.AA_ROUTE, route_kind="aa-mapping", subject="devstral-2"),
                     "not answered with a model name")
        self.refused(hide(route=_answers.NEW_MODEL_ROUTE, route_kind="new-model",
                          subject="fresh-slug"), "unknown route")
        self.refused(hide(route=LLMSTATS, route_kind="llmstats-benchmark", subject="hle"),
                     "not answered with a model name")
        self.accepted(hide(route=LLMSTATS, route_kind="llmstats-model"))


class HiddenFileCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.file = self.tmp / "hidden-questions.json"
        patcher = mock.patch.object(_hidden, "HIDDEN", self.file)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestApply(HiddenFileCase):
    def test_hiding_files_the_similar_names_and_writes_no_mapping(self) -> None:
        reported = {(VALS, "google/lyria-4"), (VALS, "google/gemini-4-neon"),
                    (OPENROUTER, "google/lyria-4-clip")}
        route = _answers.resolve_route(OPENROUTER, "*")
        before = _answers.mapping_path(route).read_bytes()
        answer = _answers.Answer(index=0, kind=HIDE, subject="google/lyria-4",
                                 route=OPENROUTER, route_kind="*")
        with mock.patch.object(_hidden, "reported_now", return_value=reported):
            log = _answers._apply_one(answer, self.tmp / "llm.json")
        self.assertEqual(_answers.mapping_path(route).read_bytes(), before)
        self.assertIn("hidden until another source reports it", log[0])
        doc = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(doc[OPENROUTER]["google/lyria-4"]["seen"], [[VALS, "google/lyria-4"]])
        self.assertNotIn("mapping", _hidden.HIDDEN.name)

    def test_hiding_again_keeps_what_was_filed(self) -> None:
        _hidden.hide(OPENROUTER, "x/foo-1", reported={(VALS, "foo-1")}, path=self.file)
        _, seen = _hidden.hide(OPENROUTER, "x/foo-1", reported={(TBENCH, "Foo 1")}, path=self.file)
        self.assertEqual(seen, {(VALS, "foo-1"), (TBENCH, "Foo 1")})

    def test_a_mapping_answer_unhides(self) -> None:
        _hidden.hide(TBENCH, "Some Model", reported=set(), path=self.file)
        answer = _answers.Answer(index=0, kind=_answers.MAPPING, subject="Some Model",
                                 route=TBENCH, route_kind="mapping", value="glm-5-3")
        with mock.patch.object(_answers, "writer_for", return_value=lambda *a: None):
            log = _answers._apply_one(answer, self.tmp / "llm.json")
        self.assertIn("no longer hidden", log[-1])
        self.assertIsNone(_hidden.entry(TBENCH, "Some Model", path=self.file))


class TestQueue(HiddenFileCase):
    """What pending_prompts.render_json publishes for a hidden question."""

    SUBJECT = "google/lyria-4"

    def render(self, mapped: set, others: list[tuple[str, str]] = (), carried=None) -> list[dict]:
        entries = [{"command": OPENROUTER, "kind": "mapping", "subject": self.SUBJECT,
                    "question": "?", "candidates": [], "default": None, "note": None}]
        entries += [{"command": route, "kind": "mapping", "subject": subject, "question": "?",
                     "candidates": [], "default": None, "note": None} for route, subject in others]
        universes = {propose.MODELS: ["glm-5-3"], propose.BENCHMARKS: [], propose.AA_SLUGS: []}
        with mock.patch.object(propose, "build_universes", return_value=universes), \
                mock.patch.object(_hidden, "mapped_names", return_value=mapped), \
                mock.patch.object(pending_prompts, "source_context", return_value=None), \
                mock.patch.object(pending_prompts, "_answers_current_value", return_value=None):
            doc = json.loads(pending_prompts.render_json(
                entries, Path("llm.json"), skip_aa=True, carried=carried))
        return [q for q in doc["questions"] if (q["route"], q["subject"]) == (OPENROUTER, self.SUBJECT)]

    def test_not_hidden_changes_nothing(self) -> None:
        (question,) = self.render(set())
        self.assertNotIn("reported_again", question)

    def test_hidden_stays_out_while_nobody_new_reports_it(self) -> None:
        _hidden.hide(OPENROUTER, self.SUBJECT, reported={(VALS, "google/lyria-4")}, path=self.file)
        self.assertEqual(self.render({(VALS, "google/lyria-4")}), [])
        # Its own source listing a variant is not somebody else.
        self.assertEqual(self.render(set(), [(OPENROUTER, "google/lyria-4-pro")]), [])
        # Nor is an unrelated name.
        self.assertEqual(self.render(set(), [(TBENCH, "Lyria 3")]), [])

    def test_another_source_brings_it_back(self) -> None:
        _hidden.hide(OPENROUTER, self.SUBJECT, reported=set(), path=self.file)
        (question,) = self.render(set(), [(TBENCH, "Lyria 4")])
        self.assertEqual(question["reported_again"], [{"route": TBENCH, "name": "Lyria 4"}])
        # A mapping file naming it counts too, and so does Artificial Analysis.
        (question,) = self.render({(VALS, "google/lyria-4")})
        self.assertEqual(question["reported_again"], [{"route": VALS, "name": "google/lyria-4"}])
        (question,) = self.render(set(), [(_hidden.NEW_MODEL_ROUTE, "lyria-4")])
        self.assertEqual(question["reported_again"][0]["route"], _hidden.NEW_MODEL_ROUTE)

    def test_hidden_again_until_the_next_one(self) -> None:
        _hidden.hide(OPENROUTER, self.SUBJECT, reported=set(), path=self.file)
        _hidden.hide(OPENROUTER, self.SUBJECT, reported={(TBENCH, "Lyria 4")}, path=self.file)
        self.assertEqual(self.render(set(), [(TBENCH, "Lyria 4")]), [])
        (question,) = self.render(set(), [(TBENCH, "Lyria 4"), (VALS, "google/lyria-4")])
        self.assertEqual(question["reported_again"], [{"route": VALS, "name": "google/lyria-4"}])

    def test_a_carried_question_is_held_back_too(self) -> None:
        _hidden.hide(VALS, "google/lyria-4", reported=set(), path=self.file)
        carried = [{"route": VALS, "route_kind": "*", "subject": "google/lyria-4",
                    "candidates": [], "if_previous": None}]
        with mock.patch.object(_hidden, "mapped_names", return_value=set()), \
                mock.patch.object(pending_prompts, "_answers_current_value", return_value=None):
            kept = pending_prompts.carry_over(carried, [], _hidden.load(), set())
            self.assertEqual(kept, [])
            kept = pending_prompts.carry_over(carried, [], _hidden.load(), {(TBENCH, "Lyria 4")})
        self.assertEqual(kept[0]["reported_again"], [{"route": TBENCH, "name": "Lyria 4"}])


if __name__ == "__main__":
    unittest.main()
