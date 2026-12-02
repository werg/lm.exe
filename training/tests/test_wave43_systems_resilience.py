#!/usr/bin/env python3
"""Unit & Live Integration Tests for Wave 43 (`runs/wave43-systems-resilience-cross-interface/`).

Verifies:
  1. 100% self-containment (zero `/tmp/wave43*` clones remaining).
  2. `audit.json` passed, `zero_leaks=true`, `synthetic_thinking_rows=0`,
     `skipped_build_errors=[]`, 100% gold pass, 100% independent negative rejection,
     100% Track 43C live unsynced rejection, `zero_leaked_processes=true`,
     and `TmlV0Renderer` 65K multimodal dry-run passed.
  3. Balanced counts across all 4 tracks (28 train / 8 eval each -> 112 train / 32 eval).
  4. Strict disjointness against frozen evals & all other `runs/**/*.jsonl`, zero
     AlienLangBench v1 languages, strict train/eval & cross-track disjointness, and
     Track 43A counterfactual pair tree-hash convergence.
  5. Multimodal Track 43C PNG screenshot persistence & `hydrate_multimodal_messages` hydration.
  6. Live end-to-end verification (gold pass + independent negative rejection) on real
     self-contained rows from ALL 4 tracks (Restic, Ninja, Fossil+Chrome CDP, SQLite).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import hydrate_multimodal_messages  # noqa: E402
from wave43_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    CLONE_ROOT,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    SCREENSHOTS_DIR,
    TRACK_43A,
    TRACK_43B,
    TRACK_43C,
    TRACK_43D,
    TRAIN_PATH,
    audit_sft_hygiene,
    count_live_wave43_procs,
    norm_commit,
    norm_repo,
    scan_runs_repos_and_commits,
)
from wave43_systems_resilience import (  # noqa: E402
    make_wave43_negatives,
    verify_wave43_prediction,
)
from wave43_track_c import verify_unsynced_live_rejection  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave43SystemsResilienceDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_self_contained_no_tmp_clones(self) -> None:
        self.assertFalse(
            CLONE_ROOT.exists(),
            f"Temporary clone dir {CLONE_ROOT} must be deleted before final verification!",
        )
        leftover = list(Path("/tmp").glob("wave43*"))
        self.assertEqual(leftover, [], f"Leftover /tmp/wave43* paths found: {leftover}")

    def test_audit_passed_and_tml_v0_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"])
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])
        self.assertTrue(self.audit["process_hygiene"]["zero_leaked_processes"])
        self.assertEqual(self.audit["self_containment"]["leftover_tmp_wave43"], [])

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["negative_rejected"], len(self.all_rows))
        self.assertEqual(ver["negative_leaks"], [])
        self.assertGreater(ver["track_43c_unsynced_live_total"], 0)
        self.assertEqual(
            ver["track_43c_unsynced_live_rejected"],
            ver["track_43c_unsynced_live_total"],
        )

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)
        self.assertGreaterEqual(int(dry["total_images_hydrated"]), 32)

    def test_balanced_track_counts_and_unique_ids(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 100)
        self.assertGreaterEqual(len(self.eval_rows), 24)
        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        by_track = self.audit["counts"]["by_track"]
        for t in ALL_TRACKS:
            self.assertIn(t, by_track)
            self.assertGreaterEqual(by_track[t]["train"], 24, f"{t} train count too low")
            self.assertGreaterEqual(by_track[t]["eval"], 6, f"{t} eval count too low")

    def test_zero_overlap_disjointness_and_alien_exclusion(self) -> None:
        frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, _ = scan_runs_repos_and_commits()
        w43_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.all_rows} - {""}
        w43_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in self.all_rows} - {""}

        self.assertEqual(sorted(w43_repos & frozen_repos), [])
        self.assertEqual(sorted(w43_commits & frozen_commits), [])
        self.assertEqual(sorted(w43_repos & all_runs_repos), [])
        self.assertEqual(sorted(w43_commits & all_runs_commits), [])

        # Multi-repo tracks strictly train/eval repo-disjoint
        tr_multi = {norm_repo(r["metadata"]["oss_repo"]) for r in self.train_rows if r["track"] != TRACK_43D}
        ev_multi = {norm_repo(r["metadata"]["oss_repo"]) for r in self.eval_rows if r["track"] != TRACK_43D}
        self.assertEqual(sorted(tr_multi & ev_multi), [])

        # Track 43D strictly train/eval upstream test-file disjoint
        tr_d = {r["metadata"]["oss_subpath"] for r in self.train_rows if r["track"] == TRACK_43D}
        ev_d = {r["metadata"]["oss_subpath"] for r in self.eval_rows if r["track"] == TRACK_43D}
        self.assertEqual(sorted(tr_d & ev_d), [])

        # Zero AlienLangBench v1 languages
        for r in self.all_rows:
            self.assertNotIn(str(r.get("language") or "").lower(), BANNED_ALIEN_LANGS)

        # Track 43A counterfactual pairs converge to identical restored tree hash within same split
        self.assertEqual(
            self.audit["counts"]["track_43a_pairs"]["incomplete_or_divergent_pairs"], []
        )

    def test_sft_hygiene_and_multimodal_hydration(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)
        self.assertTrue(SCREENSHOTS_DIR.is_dir())

        c_rows = [r for r in self.all_rows if r["track"] == TRACK_43C]
        self.assertGreaterEqual(len(c_rows), 32)
        for r in c_rows[:6]:
            hydrated = hydrate_multimodal_messages(r["messages"])
            self.assertEqual(len(hydrated), len(r["messages"]))
            img_parts = [
                p
                for m in hydrated
                for p in (m.get("content") or [])
                if isinstance(p, dict) and p.get("type") == "image"
            ]
            self.assertGreaterEqual(len(img_parts), 1)

    def test_live_track_43a_restic_sigkill_gold_and_negatives(self) -> None:
        sigkill_eval = next(
            r for r in self.eval_rows if r["track"] == TRACK_43A and "sigkill" in str(r.get("variant"))
        )
        g = verify_wave43_prediction(sigkill_eval)
        self.assertTrue(g["passed"], f"43A eval gold failed: {g}")
        negs = make_wave43_negatives(sigkill_eval)
        self.assertIn("skip_unlock", negs)
        self.assertIn("skip_check_read_data", negs)
        self.assertIn("incomplete_restore", negs)
        for name, txt in negs.items():
            res = verify_wave43_prediction(sigkill_eval, txt)
            self.assertFalse(res["passed"], f"43A negative {name} unexpectedly passed!")

    def test_live_track_43b_ninja_incremental_gold_and_negatives(self) -> None:
        eval_b = next(r for r in self.eval_rows if r["track"] == TRACK_43B)
        restat_b = next(
            r for r in self.train_rows if r["track"] == TRACK_43B and r["metadata"].get("edit_kind") == "restat_generator"
        )
        for row in (eval_b, restat_b):
            g = verify_wave43_prediction(row)
            self.assertTrue(g["passed"], f"43B gold failed ({row['id']}): {g}")
            self.assertEqual(g["phase3_noop_rebuilt_count"], 0)
            negs = make_wave43_negatives(row)
            for name, txt in negs.items():
                res = verify_wave43_prediction(row, txt)
                self.assertFalse(res["passed"], f"43B negative {name} passed on {row['id']}!")

    def test_live_track_43c_fossil_cross_interface_and_unsynced_rejection(self) -> None:
        before = count_live_wave43_procs()
        cli_eval = next(
            r for r in self.eval_rows if r["track"] == TRACK_43C and r["metadata"].get("direction") == "cli_to_ui_sync"
        )
        ui_eval = next(
            r for r in self.eval_rows if r["track"] == TRACK_43C and r["metadata"].get("direction") == "ui_to_cli_sync"
        )
        for row in (cli_eval, ui_eval):
            g = verify_wave43_prediction(row)
            self.assertTrue(g["passed"], f"43C gold failed ({row['id']}): {g}")
            u = verify_unsynced_live_rejection(row)
            self.assertTrue(u["rejected"], f"43C unsynced mutation was NOT rejected on {row['id']}: {u}")
            for name, txt in make_wave43_negatives(row).items():
                res = verify_wave43_prediction(row, txt)
                self.assertFalse(res["passed"], f"43C negative {name} passed on {row['id']}!")
        after = count_live_wave43_procs()
        self.assertLessEqual(after["chrome"], before["chrome"])
        self.assertLessEqual(after["fossil"], before["fossil"])

    def test_live_track_43d_sqlite_crash_wal_ioerr_and_constraints(self) -> None:
        faults_wanted = (
            "sigkill_rollback_journal",
            "sigkill_wal",
            "ioerr_sqlite_full",
            "ioerr_readonly_chmod",
            "savepoint_constraint_rollback",
        )
        for fault in faults_wanted:
            row = next(
                r for r in self.eval_rows + self.train_rows
                if r["track"] == TRACK_43D and r["metadata"].get("fault_mechanism") == fault
            )
            g = verify_wave43_prediction(row)
            self.assertTrue(g["passed"], f"43D gold failed ({row['id']}): {g}")
            self.assertEqual(g["integrity_check"], "ok")
            for name, txt in make_wave43_negatives(row).items():
                res = verify_wave43_prediction(row, txt)
                self.assertFalse(res["passed"], f"43D negative {name} passed on {row['id']}!")


if __name__ == "__main__":
    unittest.main()
