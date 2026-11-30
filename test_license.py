#!/usr/bin/env python3
"""The `license` field: where it is read, and whose reading lands.

AA's model page leads, the model's own weights repo follows, a hand entry
seeds the field until a source states one -- the same shape as the score
ladder in _precedence, on a rung table of its own (_license).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _license
import _mapping_index
import artificialanalysis
import update

HERE = Path(__file__).resolve().parent

AA = "https://artificialanalysis.ai/models/glm-5-3"
REPO = "https://huggingface.co/zai-org/GLM-5.3"


def page(slug: str, header: str, neighbour: str = "") -> str:
    """A model page: this model's record header, then a comparison model's."""
    return (
        f'{{"id":"u1","slug":"{slug}",{header}"microevalsEnabled":true,"hle":0.3}},'
        f'{{"id":"u2","slug":"other",{neighbour}"microevalsEnabled":true}}'
    )


class TestAAPage(unittest.TestCase):
    def test_reads_name_and_url_off_the_record_header(self) -> None:
        text = page(
            "glm-5-3",
            '"isOpenWeights":true,"licenseName":"GLM-5.3 License",'
            '"licenseUrl":"https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE",',
        )
        self.assertEqual(
            artificialanalysis._parse_license(text, "glm-5-3"),
            {"name": "GLM-5.3 License", "url": "https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE"},
        )

    def test_a_closed_model_states_none(self) -> None:
        text = page("claude", '"isOpenWeights":false,"licenseName":null,"licenseUrl":null,')
        self.assertIsNone(artificialanalysis._parse_license(text, "claude"))

    def test_never_reads_the_neighbouring_record(self) -> None:
        """A record without the fields must not borrow the next model's licence."""
        text = page("glm-5-3", '"isOpenWeights":true,', '"licenseName":"MIT","licenseUrl":"https://x.example/",')
        self.assertIsNone(artificialanalysis._parse_license(text, "glm-5-3"))

    def test_escapes_are_decoded(self) -> None:
        text = page("m", '"licenseName":"Tencent \\"Hunyuan\\" License","licenseUrl":null,')
        self.assertEqual(
            artificialanalysis._parse_license(text, "m"),
            {"name": 'Tencent "Hunyuan" License', "url": None},
        )


class TestRepo(unittest.TestCase):
    def payload(self, card: dict, files: list[str] = (), tags: list[str] = ()) -> dict:
        return {"cardData": card, "tags": list(tags), "siblings": [{"rfilename": f} for f in files]}

    def test_known_id_prefers_the_repos_own_file(self) -> None:
        got = _license.license_from_hf_payload("a/b", self.payload({"license": "apache-2.0"}, ["LICENSE"]))
        self.assertEqual(got, {
            "name": "Apache 2.0",
            "url": "https://huggingface.co/a/b/blob/main/LICENSE",
            "source": "https://huggingface.co/a/b",
        })

    def test_known_id_without_a_file_links_the_canonical_text(self) -> None:
        got = _license.license_from_hf_payload("a/b", self.payload({"license": "mit"}))
        self.assertEqual(got["url"], "https://opensource.org/license/mit")

    def test_other_defers_to_license_name_and_link(self) -> None:
        got = _license.license_from_hf_payload("a/b", self.payload(
            {"license": "other", "license_name": "modified-mit", "license_link": "LICENSE"}
        ))
        self.assertEqual(got["name"], "Modified MIT License")
        self.assertEqual(got["url"], "https://huggingface.co/a/b/blob/main/LICENSE")

    def test_bare_other_needs_a_file_to_point_at(self) -> None:
        self.assertIsNone(_license.license_from_hf_payload("a/b", self.payload({"license": "other"})))
        got = _license.license_from_hf_payload("a/b", self.payload({"license": "other"}, ["LICENSE"]))
        self.assertEqual(got["name"], _license.CUSTOM_LICENSE)

    def test_weights_licence_wins_over_code_licence(self) -> None:
        got = _license.license_from_hf_payload("a/b", self.payload(
            {"license": "mit"}, ["LICENSE-CODE", "LICENSE-MODEL"]
        ))
        self.assertTrue(got["url"].endswith("/LICENSE-MODEL"))

    def test_tag_is_the_fallback_and_nothing_is_none(self) -> None:
        got = _license.license_from_hf_payload("a/b", self.payload({}, tags=["license:llama3.1"]))
        self.assertEqual(got["name"], "Llama 3.1 Community License")
        self.assertIsNone(_license.license_from_hf_payload("a/b", self.payload({})))


class TestLadder(unittest.TestCase):
    def model(self, current: dict | None = None, **extra) -> dict:
        m = {"name": "glm-5-3", "creator": {"name": "Z"}, "scores": {}, **extra}
        if current is not None:
            m["license"] = current
        return m

    def test_ranks(self) -> None:
        self.assertEqual(_license.license_rank(AA), _license.RANK_AA)
        self.assertEqual(_license.license_rank(REPO), _license.RANK_REPO)
        self.assertEqual(_license.license_rank(None), _license.RANK_HAND)
        self.assertEqual(_license.license_rank("https://huggingface.co.evil/x"), _license.RANK_HAND)

    def test_new_field_lands_after_the_creator(self) -> None:
        m = self.model()
        changes: list = []
        self.assertEqual(_license.apply_license(m, _license.make_license("MIT", None, REPO), changes), 1)
        self.assertEqual(list(m), ["name", "creator", "license", "scores"])
        self.assertEqual(changes, [("glm-5-3", "license", None, "MIT")])

    def test_repo_never_replaces_aa(self) -> None:
        m = self.model(_license.make_license("GLM-5.3 License", None, AA))
        self.assertEqual(_license.apply_license(m, _license.make_license("MIT", None, REPO), []), 0)
        self.assertEqual(m["license"]["name"], "GLM-5.3 License")
        self.assertFalse(_license.needs_repo_license(m))

    def test_aa_replaces_repo_and_hand(self) -> None:
        for source in (REPO, None):
            m = self.model(_license.make_license("Custom License", None, source))
            self.assertEqual(_license.apply_license(m, _license.make_license("GLM-5.3 License", None, AA), []), 1)
            self.assertEqual(m["license"]["source"], AA)

    def test_repo_replaces_hand_and_refreshes_itself(self) -> None:
        m = self.model(_license.make_license("Typed", None, None))
        self.assertTrue(_license.needs_repo_license(m))
        self.assertEqual(_license.apply_license(m, _license.make_license("MIT", None, REPO), []), 1)
        self.assertEqual(_license.apply_license(m, _license.make_license("MIT", None, REPO), []), 0)

    def test_reference_models_are_never_written(self) -> None:
        m = self.model(reference=True)
        self.assertEqual(_license.apply_license(m, _license.make_license("MIT", None, AA), []), 0)
        self.assertNotIn("license", m)
        self.assertFalse(_license.needs_repo_license(m))


class TestUpdate(unittest.TestCase):
    def test_aa_pass_writes_the_page_licence(self) -> None:
        doc = {"benchmarks": {}, "models": [{"name": "glm-5-3", "creator": {}, "scores": {}}]}
        aa = {"slug": "glm-5-3", "evaluations": {},
              "license": {"name": "GLM-5.3 License", "url": None, "source": AA}}
        with mock.patch.object(update, "aa_blocked_columns", return_value={}):
            update.update_scores(doc, {"glm-5-3": aa})
        self.assertEqual(doc["models"][0]["license"], {"name": "GLM-5.3 License", "url": None, "source": AA})

    def test_repo_pass_reads_only_where_it_could_land(self) -> None:
        doc = {"models": [
            {"name": "a", "url": REPO, "license": _license.make_license("X", None, AA)},
            {"name": "b", "url": REPO},
            {"name": "c", "url": REPO, "reference": True},
        ]}
        found = _license.make_license("MIT", None, REPO)
        with mock.patch.object(_license, "fetch_hf_license", return_value=found) as fetch:
            filled, changes = update.fill_license_from_repo(doc)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(filled, 1)
        self.assertEqual(changes, [("b", "license", None, "MIT")])


class TestContributions(unittest.TestCase):
    def test_licence_is_credited_to_the_route_that_read_it(self) -> None:
        doc = {"benchmarks": {}, "models": [
            {"name": "a", "license": _license.make_license("MIT", None, AA)},
            {"name": "b", "license": _license.make_license("MIT", None, REPO)},
            {"name": "c", "license": _license.make_license("MIT", None, None)},
        ]}
        got = _mapping_index.contributions(doc)
        self.assertEqual(got["a"], {"update_artificialanalysis_mapping.py *": ["license"]})
        self.assertEqual(got["b"], {_mapping_index.CARD: ["license"]})
        self.assertEqual(got["c"], {_mapping_index.OTHER: ["license"]})


class TestHandEntry(unittest.TestCase):
    def run_edit(self, path: Path, *flags: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(HERE / "edit.py"), *flags, "--", str(path)],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )

    def test_typed_licence_is_credited_to_nobody_and_clears_whole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm.json"
            path.write_text(json.dumps({"benchmarks": {}, "models": [{
                "name": "m", "creator": {"name": "Z"},
                "license": _license.make_license("Old", None, AA),
                "scores": {}, "scores_updated": {}, "scores_source": {},
            }]}), encoding="utf-8")
            result = self.run_edit(path, "--model=m", "--license=Apache 2.0",
                                   "--license-url=https://www.apache.org/licenses/LICENSE-2.0")
            self.assertEqual(result.returncode, 0, result.stderr)
            model = json.loads(path.read_text())["models"][0]
            self.assertEqual(model["license"], {
                "name": "Apache 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0", "source": None,
            })
            self.assertNotEqual(self.run_edit(path, "--model=m", "--license-url=apache.org").returncode, 0)
            self.run_edit(path, "--model=m", "--license=null", "--license-url=null")
            self.assertNotIn("license", json.loads(path.read_text())["models"][0])

    def test_reference_model_refuses_a_licence_but_may_clear_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "llm.json"
            path.write_text(json.dumps({"benchmarks": {}, "models": [{
                "name": "closed", "reference": True, "creator": {"name": "Z"},
                "license": {"name": "Stray", "url": None, "source": None},
                "scores": {}, "scores_updated": {}, "scores_source": {},
            }]}), encoding="utf-8")
            self.assertNotEqual(self.run_edit(path, "--model=closed", "--license=MIT").returncode, 0)
            self.assertEqual(json.loads(path.read_text())["models"][0]["license"]["name"], "Stray")
            result = self.run_edit(path, "--model=closed", "--license=null", "--license-url=null")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("license", json.loads(path.read_text())["models"][0])


class TestAddDefaults(unittest.TestCase):
    def args(self, license=None, license_url=None):
        import argparse
        return argparse.Namespace(license=license, license_url=license_url)

    def resolve(self, args, aa=None, repo=None):
        import add
        with mock.patch.object(_license, "fetch_hf_license", return_value=repo):
            return add.resolve_license(args, aa, REPO)

    def test_aa_then_repo(self) -> None:
        aa = {"name": "GLM-5.3 License", "url": None, "source": AA}
        self.assertEqual(self.resolve(self.args(), aa)["source"], AA)
        repo = _license.make_license("MIT", None, REPO)
        self.assertEqual(self.resolve(self.args(), None, repo), repo)

    def test_a_url_alone_keeps_the_sourced_name(self) -> None:
        repo = _license.make_license("MIT", None, REPO)
        got = self.resolve(self.args(license_url="https://x.example/LICENSE"), None, repo)
        self.assertEqual(got, {"name": "MIT", "url": "https://x.example/LICENSE", "source": None})

    def test_a_url_with_nothing_named_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.resolve(self.args(license_url="https://x.example/LICENSE"))


if __name__ == "__main__":
    unittest.main()
