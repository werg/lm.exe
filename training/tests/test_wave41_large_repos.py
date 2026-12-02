"""Unit & live multi-turn integration tests for Wave 41 Large Real-OSS Repositories."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tarfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multimodal.large_repo_env import (  # noqa: E402
    LargeRepoExecLoopEnv,
    _SKIP_DIRS,
    format_tool_call,
)
import wave41_large_repos as w41  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class TestWave41LargeRepos(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(w41.TRAIN_PATH)
        cls.eval_rows = _load_jsonl(w41.EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(w41.AUDIT_PATH.read_text(encoding="utf-8"))

    def test_dataset_counts_schema_and_audit_green(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit failed: {self.audit.get('live_verification')}")
        self.assertTrue(self.audit["zero_leaks"])
        self.assertGreaterEqual(len(self.train_rows), 48)
        self.assertGreaterEqual(len(self.eval_rows), 12)
        self.assertGreaterEqual(self.audit["repo_file_counts"]["min_files"], 50)
        self.assertTrue(self.audit["tml_v0_dry_run"]["passed"])
        self.assertLessEqual(self.audit["tml_v0_dry_run"]["max_turn1_prompt_tokens"], 8000)

        # Verify diverse copyleft + permissive licenses are present
        lic_by_repo = self.audit["license_distribution"]["by_repo"]
        copyleft = {"GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0", "MPL-2.0"}
        permissive = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"}
        self.assertTrue(any(k in lic_by_repo for k in copyleft), f"No copyleft licenses: {lic_by_repo}")
        self.assertTrue(any(k in lic_by_repo for k in permissive), f"No permissive licenses: {lic_by_repo}")

        # Verify both single-file and coordinated 2-file bugs exist in both train and eval
        self.assertGreater(self.audit["bug_scope_distribution"]["train"].get("single_file", 0), 0)
        self.assertGreater(self.audit["bug_scope_distribution"]["train"].get("multi_file_2", 0), 0)
        self.assertGreater(self.audit["bug_scope_distribution"]["eval"].get("single_file", 0), 0)
        self.assertGreater(self.audit["bug_scope_distribution"]["eval"].get("multi_file_2", 0), 0)

    def test_archive_hygiene_and_min_50_files_per_repo(self) -> None:
        seen_archives: set[str] = set()
        for row in self.all_rows:
            v = row["verifier"]
            self.assertEqual(v["kind"], w41.VERIFIER_KIND)
            self.assertFalse(v.get("allow_custom_test_cmd", False))
            self.assertTrue(v.get("forbid_test_edits", True))
            self.assertTrue(v.get("target_files"))
            self.assertTrue(v.get("hidden_test_cmd"))

            rel_arch = str(v["repo_archive_path"])
            self.assertFalse(Path(rel_arch).is_absolute(), f"Archive path must be repo-relative: {rel_arch}")
            seen_archives.add(rel_arch)

            # Turn-1 prompt must be compact and include tree + tool contract without synthetic thinking
            msgs = row["messages"]
            self.assertEqual(msgs[0]["role"], "system")
            self.assertEqual(msgs[1]["role"], "user")
            self.assertEqual(msgs[2]["role"], "assistant")
            self.assertIn("Repository files (", msgs[1]["content"])
            self.assertIn("repo.run_test", msgs[1]["content"])
            asst_content = msgs[2]["content"]
            self.assertIsInstance(asst_content, list)
            for block in asst_content:
                self.assertEqual(block.get("type"), "text")

        self.assertGreaterEqual(len(seen_archives), 24)

        for rel_arch in sorted(seen_archives):
            arch_path = REPO_ROOT / rel_arch
            self.assertTrue(arch_path.is_file(), f"Missing archive: {arch_path}")
            reg_files = 0
            with tarfile.open(arch_path, mode="r:gz") as tf:
                for member in tf.getmembers():
                    self.assertFalse(member.issym() or member.islnk() or member.isdev() or member.isfifo(),
                                     f"Unsafe member type in {rel_arch}: {member.name}")
                    parts = [p for p in member.name.replace("\\", "/").split("/") if p not in ("", ".")]
                    self.assertFalse(member.name.startswith("/") or ".." in parts,
                                     f"Unsafe member path in {rel_arch}: {member.name}")
                    for d in parts[:-1]:
                        self.assertNotIn(d, _SKIP_DIRS, f"Forbidden skip dir {d!r} in {rel_arch}")
                    if member.isfile():
                        reg_files += 1
            self.assertGreaterEqual(reg_files, 50, f"Archive {rel_arch} has only {reg_files} files (< 50)")

    def test_zero_overlap_with_frozen_datasets_and_strict_train_eval_disjointness(self) -> None:
        _eval_r, all_frozen_r, _eval_c, all_frozen_c, _stats = w41.scan_frozen_runs_repos_and_commits()
        train_repos = {w41.norm_repo(r["oss_repo"]) for r in self.train_rows}
        eval_repos = {w41.norm_repo(r["oss_repo"]) for r in self.eval_rows}

        # Strict train/eval repo disjointness
        self.assertEqual(train_repos & eval_repos, set())

        # Zero overlap with ALL frozen datasets under runs/ by repo slug AND commit SHA
        for row in self.all_rows:
            nr = w41.norm_repo(row["oss_repo"])
            nc = w41.norm_commit(row["oss_commit"])
            self.assertNotIn(nr, all_frozen_r, f"Frozen repo overlap: {nr}")
            self.assertNotIn(nc, all_frozen_c, f"Frozen commit overlap: {nr}@{nc}")
            self.assertNotIn(row["language"].lower(), w41.BANNED_ALIEN_LANGS)

    def test_live_multiturn_workflow_and_anticheat_across_languages(self) -> None:
        # Select one representative task per language across 6+ languages (including eval & 2-file bugs!)
        chosen_ids = [
            "wave41-py-pdfsyntax-t02",     # eval, Python, 2-file bug
            "wave41-js-algocasts-t02",     # eval, JavaScript, 2-file bug
            "wave41-go-generic-t02",       # eval, Go, 2-file bug
            "wave41-rs-wain-t02",          # eval, Rust, 2-file bug
            "wave41-rb-browser-t02",       # eval, Ruby, 2-file bug
            "wave41-php-shortcode-t02",    # eval, PHP, 2-file bug
            "wave41-c-algorithms-t02",     # eval, C, 2-file bug
            "wave41-cpp-cista-t02",        # eval, C++, 2-file bug
        ]
        by_id = {r["id"]: r for r in self.all_rows}

        for tid in chosen_ids:
            row = by_id[tid]
            with self.subTest(task_id=tid, language=row["language"]):
                with LargeRepoExecLoopEnv(row, max_turns=10) as env:
                    # Unpacked workspace strictly >= 50 files
                    self.assertGreaterEqual(env.tree_meta["total_files"], 50)

                    # Custom test cmd must be blocked
                    custom_res = env.step(format_tool_call("repo.run_test", {"cmd": "echo cheat"}))
                    self.assertFalse(custom_res.tool_result["ok"])
                    self.assertIn("custom_test_cmd_disabled", custom_res.tool_result["error"])

                    # Editing test files must be blocked by anti-cheat
                    pub_test_file = next(
                        p for p in row["verifier"]["workspace_files"]
                        if p not in row["verifier"]["target_files"]
                    )
                    cheat_edit = env.step(
                        format_tool_call("repo.edit", {"file": pub_test_file, "write_file": "# hacked"})
                    )
                    self.assertFalse(cheat_edit.tool_result["ok"])
                    self.assertIn("anti_cheat_blocked", cheat_edit.tool_result["error"])

                    # Genuine multi-turn repair: repo.search -> repo.read -> repo.edit -> repo.run_test -> submit
                    turns = w41.build_multiturn_gold_trajectory(row)
                    last_step = None
                    for t in turns:
                        last_step = env.step(t)
                        if last_step.done:
                            break
                    self.assertIsNotNone(last_step)
                    assert last_step is not None
                    self.assertTrue(last_step.done)
                    self.assertTrue(last_step.passed, f"{tid} failed live multi-turn: {last_step.metrics}")
                    self.assertEqual(last_step.reward, 1.0)
                    self.assertTrue(last_step.metrics.get("public_passed"))
                    self.assertTrue(last_step.metrics.get("hidden_passed"))

                # Negative/buggy rejection via verify_wave41_prediction
                neg = w41.verify_wave41_prediction(row, pred_text=w41.build_negative_wrong_patch(row))
                self.assertFalse(neg["passed"])

                # Single-shot gold patch via verify_wave41_prediction
                gold = w41.verify_wave41_prediction(row, pred_text=None)
                self.assertTrue(gold["passed"])
                self.assertEqual(gold["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
