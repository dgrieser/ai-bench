#!/usr/bin/env python3
"""push-main gets a commit onto a main that moves under it. Run with ./test_push_main.py

On 2026-12-26 the daily test report was pushed between the answer step's
`git pull --rebase` and its `git push`. GitHub refused the push ("cannot lock
ref"), the step had no second try, and the answers were lost.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "push-main"


class TestPushMain(unittest.TestCase):
    """Real git, on a bare repository and two clones: `ours` runs push-main,
    `theirs` is whoever else pushes to main."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Nothing from the machine's own git setup: no signing, no hooks path.
        self.env = {
            **os.environ,
            "HOME": tmp.name,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
            "PUSH_DELAY": "0",
        }
        self.git(self.root, "init", "-q", "--bare", "-b", "main", "remote.git")
        self.ours = self.clone("ours")
        self.commit(self.ours, "data.txt", "start\n")
        self.git(self.ours, "push", "-q", "-u", "origin", "main")
        self.theirs = self.clone("theirs")

    def git(self, cwd: Path, *args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=cwd, env=self.env, capture_output=True, text=True, check=False
        )
        self.assertEqual(done.returncode, 0, f"git {' '.join(args)}: {done.stderr}")
        return done.stdout.strip()

    def clone(self, name: str) -> Path:
        self.git(self.root, "clone", "-q", "remote.git", name)
        return self.root / name

    def commit(self, repo: Path, name: str, text: str) -> None:
        (repo / name).write_text(text, encoding="utf-8")
        self.git(repo, "add", name)
        self.git(repo, "commit", "-q", "-m", f"write {name}")

    def push_main(self, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(SCRIPT)], cwd=self.ours, env={**self.env, **env},
            capture_output=True, text=True, check=False, timeout=60,
        )

    def hook(self, path: Path, body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def on_main(self) -> list[str]:
        return self.git(self.root / "remote.git", "ls-tree", "--name-only", "main").split()

    def test_a_push_that_lands_in_between_costs_one_more_try(self) -> None:
        """The pre-push hook runs once git has read where main is and before it
        moves it, which is the gap the test report fell into."""
        self.commit(self.theirs, "report.txt", "report\n")
        self.commit(self.ours, "answers.txt", "answers\n")
        self.hook(
            self.ours / ".git" / "hooks" / "pre-push",
            f'[ -e "{self.root}/raced" ] && exit 0\ntouch "{self.root}/raced"\n'
            f'env -u GIT_DIR git -C "{self.theirs}" push -q origin main',
        )
        done = self.push_main()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("rejected", done.stderr, "the race this test is about did not happen")
        self.assertEqual(self.on_main(), ["answers.txt", "data.txt", "report.txt"])

    def test_files_left_uncommitted_do_not_stop_it(self) -> None:
        self.commit(self.theirs, "report.txt", "report\n")
        self.git(self.theirs, "push", "-q", "origin", "main")
        self.commit(self.ours, "answers.txt", "answers\n")
        (self.ours / "data.txt").write_text("touched by a test\n", encoding="utf-8")
        done = self.push_main()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.ours / "data.txt").read_text(encoding="utf-8"), "touched by a test\n")

    def test_a_conflict_is_undone_and_reported_at_once(self) -> None:
        self.commit(self.theirs, "data.txt", "theirs\n")
        self.git(self.theirs, "push", "-q", "origin", "main")
        self.commit(self.ours, "data.txt", "ours\n")
        before = self.git(self.ours, "rev-parse", "HEAD")
        done = self.push_main()
        self.assertEqual(done.returncode, 1)
        self.assertIn("::error title=Push to main::these commits conflict", done.stdout)
        self.assertNotIn("trying again", done.stderr)
        self.assertEqual(self.git(self.ours, "rev-parse", "HEAD"), before)
        self.assertEqual(self.git(self.ours, "status", "--porcelain"), "")
        self.assertEqual(
            self.git(self.root / "remote.git", "show", "main:data.txt"), "theirs"
        )

    def test_it_gives_up_with_a_failure(self) -> None:
        self.hook(
            self.root / "remote.git" / "hooks" / "pre-receive",
            f'echo x >> "{self.root}/tries"\nexit 1',
        )
        self.commit(self.ours, "answers.txt", "answers\n")
        done = self.push_main(PUSH_ATTEMPTS="3")
        self.assertEqual(done.returncode, 1)
        self.assertIn("gave up after 3 attempts", done.stdout)
        self.assertEqual((self.root / "tries").read_text(encoding="utf-8").count("x"), 3)


class TestWorkflows(unittest.TestCase):
    def test_every_commit_to_main_is_pushed_with_it(self) -> None:
        """A bare `git push` after a commit is the step that lost the answers.
        The proposal branch is force-pushed and nobody else writes to it."""
        import yaml

        seen = 0
        for path in sorted((HERE / ".github" / "workflows").glob("*.yml")):
            jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
            for step in (s for job in jobs.values() for s in job["steps"]):
                run = step.get("run") or ""
                if "git commit" not in run or 'git push --force origin "$BRANCH"' in run:
                    continue
                with self.subTest(workflow=path.name, step=step.get("name")):
                    seen += 1
                    self.assertIn("./push-main", run)
                    self.assertIsNone(re.search(r"^\s*git (?:push|pull)\b", run, re.MULTILINE))
        self.assertGreaterEqual(seen, 3)


if __name__ == "__main__":
    unittest.main()
