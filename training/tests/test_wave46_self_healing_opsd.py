#!/usr/bin/env python3
"""Unit & Live Integration Tests for Wave 46 (`runs/wave46-self-healing-opsd/`).

Verifies:
  1. Atomic publication hygiene, zero leftover staging dirs, `audit.json` passed,
     `zero_leaks=true`, `synthetic_thinking_rows=0`, `skipped_build_errors=[]`,
     workspace footprint < 30 MB, 100% live gold pass, 100% independent negative rejection,
     and `TmlV0Renderer` 65K dry-run passed.
  2. Balanced track counts (46A: 48 train / 12 eval; 46B: 36 train / 10 eval; 46C: 28 train / 8 eval;
     total 112 train / 30 eval), unique task IDs, and Track 46A linked counterfactual pair integrity.
  3. Strict disjointness against frozen benchmarks, all other `runs/**/*.jsonl`, and
     SWE-bench Verified; strict train/eval repo & commit disjointness; strict Track 46B
     family-level holdouts; cross-track repo disjointness; zero AlienLangBench v1 languages.
  4. Direct `tinker_js.likelihood_opsd_rl.build_privileged_hint_text` Priority 0 verification:
     every self-healing row loads `<clean_reference_implementation>` + `<root_cause_diff>` +
     `<clean_execution_trace>` cleanly without leaking clean reference into student prompts,
     while `faithful_buggy_exec` rows do NOT receive `<clean_reference_implementation>`.
  5. Live end-to-end gold PASS + independent negative REJECTION across ALL 3 tracks
     (including proving buggy_rev fails, unhealed naive/silent-drop fail, and poor perf/FD/SQL fails).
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

from tinker_js.likelihood_opsd_rl import build_privileged_hint_text  # noqa: E402
from wave46_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    SWEBENCH_VERIFIED_REPOS,
    TRACK_46A,
    TRACK_46B,
    TRACK_46C,
    TRAIN_PATH,
    audit_sft_hygiene,
    dir_total_bytes,
    norm_commit,
    norm_repo,
    scan_runs_repos_and_commits,
)
from wave46_self_healing_opsd import (  # noqa: E402
    make_wave46_negatives,
    verify_wave46_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _row_commits(row: dict[str, Any]) -> set[str]:
    meta = row.get("metadata") or {}
    out: set[str] = set()
    for k in ("oss_commit", "fixed_commit", "buggy_commit", "poor_commit"):
        c = norm_commit(meta.get(k))
        if c:
            out.add(c)
    return out


class TestWave46SelfHealingOpsdDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_audit_passed_self_contained_and_65k_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"])
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])
        self.assertTrue(self.audit["self_containment"]["invocation_tmpdir_deleted_before_audit"])

        # No leftover staging directories in OUT_DIR
        leftover_stage = list(OUT_DIR.glob(".staging_*"))
        self.assertEqual(leftover_stage, [], f"Leftover staging dirs: {leftover_stage}")
        self.assertLess(dir_total_bytes(OUT_DIR), MAX_WORKSPACE_BYTES)

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["negative_rejected"], len(self.all_rows))
        self.assertEqual(ver["negative_leaks"], [])

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)

    def test_track_counts_pairs_and_unique_ids(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 100)
        self.assertLessEqual(len(self.train_rows), 130)
        self.assertGreaterEqual(len(self.eval_rows), 24)
        self.assertLessEqual(len(self.eval_rows), 32)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        by_track = self.audit["counts"]["by_track"]
        self.assertGreaterEqual(by_track[TRACK_46A]["train"], 44)
        self.assertGreaterEqual(by_track[TRACK_46A]["eval"], 10)
        self.assertGreaterEqual(by_track[TRACK_46B]["train"], 32)
        self.assertGreaterEqual(by_track[TRACK_46B]["eval"], 8)
        self.assertGreaterEqual(by_track[TRACK_46C]["train"], 24)
        self.assertGreaterEqual(by_track[TRACK_46C]["eval"], 6)

        # Track 46A linked counterfactual pair integrity
        pairs = self.audit["counts"]["track_46a_pairs"]
        self.assertGreaterEqual(pairs["total_pairs"], 28)
        self.assertEqual(pairs["bad_pairs"], [])

    def test_zero_overlap_disjointness_and_family_holdouts(self) -> None:
        frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, _ = scan_runs_repos_and_commits()
        w46_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.all_rows} - {""}
        w46_commits = set().union(*(_row_commits(r) for r in self.all_rows))

        self.assertEqual(sorted(w46_repos & frozen_repos), [])
        self.assertEqual(sorted(w46_repos & all_runs_repos), [])
        self.assertEqual(sorted(w46_repos & SWEBENCH_VERIFIED_REPOS), [])
        self.assertEqual(sorted(w46_commits & frozen_commits), [])
        self.assertEqual(sorted(w46_commits & all_runs_commits), [])

        # Strict train vs eval repo & commit disjointness
        tr_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.train_rows} - {""}
        ev_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.eval_rows} - {""}
        self.assertEqual(sorted(tr_repos & ev_repos), [])

        tr_commits = set().union(*(_row_commits(r) for r in self.train_rows))
        ev_commits = set().union(*(_row_commits(r) for r in self.eval_rows))
        self.assertEqual(sorted(tr_commits & ev_commits), [])

        # Strict Track 46B family-level holdout between train and eval
        tr_46b_fams = {r["family"] for r in self.train_rows if r["track"] == TRACK_46B}
        ev_46b_fams = {r["family"] for r in self.eval_rows if r["track"] == TRACK_46B}
        self.assertGreaterEqual(len(tr_46b_fams), 6)
        self.assertGreaterEqual(len(ev_46b_fams), 3)
        self.assertEqual(sorted(tr_46b_fams & ev_46b_fams), [])

        # Cross-track repo disjointness
        by_t = {
            t: {norm_repo(r["metadata"]["oss_repo"]) for r in self.all_rows if r["track"] == t} - {""}
            for t in ALL_TRACKS
        }
        self.assertEqual(sorted(by_t[TRACK_46A] & by_t[TRACK_46B]), [])
        self.assertEqual(sorted(by_t[TRACK_46A] & by_t[TRACK_46C]), [])
        self.assertEqual(sorted(by_t[TRACK_46B] & by_t[TRACK_46C]), [])

        # Zero AlienLangBench v1 languages
        for r in self.all_rows:
            self.assertNotIn(str(r.get("language") or "").lower(), BANNED_ALIEN_LANGS)

    def test_opsd_build_privileged_hint_text_priority0_direct(self) -> None:
        repair_checked = 0
        faithful_checked = 0
        for row in self.all_rows:
            msgs = row["messages"]
            hint = build_privileged_hint_text(msgs, turn_msg_index=len(msgs) - 1, row=row)
            student_text = "\n".join(
                str(p.get("text") or "")
                for m in msgs
                if m["role"] in ("system", "user")
                for p in m["content"]
            )
            self.assertNotIn("<clean_reference_implementation>", student_text)

            if row.get("variant") == "faithful_buggy_exec":
                faithful_checked += 1
                self.assertIsNone(row.get("privileged_teacher_hint"))
                self.assertNotIn("<clean_reference_implementation>", hint)
            else:
                repair_checked += 1
                self.assertIn("<clean_reference_implementation>", hint, f"Priority 0 missed on {row['id']}")
                self.assertIn("</clean_reference_implementation>", hint)
                self.assertIn("<root_cause_diff>", hint)
                self.assertIn("<clean_execution_trace>", hint)
        self.assertGreaterEqual(repair_checked, 100)
        self.assertGreaterEqual(faithful_checked, 28)

    def test_sft_hygiene(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)

    def test_live_track_46a_paired_faithful_and_repair_multilang(self) -> None:
        # Pick real pairs spanning eval + train across multiple languages
        sample_langs = ("python", "javascript", "go", "rust", "c", "cpp", "ruby", "php", "shell")
        seen_langs: set[str] = set()
        for lang in sample_langs:
            pair_rows = [r for r in self.eval_rows + self.train_rows if r["track"] == TRACK_46A and r["language"] == lang]
            if not pair_rows:
                continue
            pid = pair_rows[0]["pair_id"]
            linked = [r for r in self.all_rows if r.get("pair_id") == pid]
            self.assertEqual(len(linked), 2)
            for r in linked:
                g = verify_wave46_prediction(r)
                self.assertTrue(g["passed"], f"46A gold failed ({r['id']}): {g}")
                negs = make_wave46_negatives(r)
                if r["variant"] == "faithful_buggy_exec":
                    self.assertIn("hallucinated_intent_pass", negs)
                else:
                    self.assertIn("unhealed_buggy_code", negs)
                for nname, ntxt in negs.items():
                    nr = verify_wave46_prediction(r, ntxt)
                    self.assertFalse(nr["passed"], f"46A negative {nname} leaked on {r['id']}!")
            seen_langs.add(lang)
        self.assertGreaterEqual(len(seen_langs), 8)

    def test_live_track_46b_heldout_eval_and_train_families(self) -> None:
        wanted_families = (
            "toml_config_recovery",
            "git_merge_conflict_recovery",
            "shell_makefile_config_recovery",
            "json_malformed_recovery",
            "png_chunk_header_recovery",
            "sqlite_wal_lock_recovery",
        )
        for fam in wanted_families:
            row = next(r for r in self.eval_rows + self.train_rows if r["track"] == TRACK_46B and r["family"] == fam)
            g = verify_wave46_prediction(row)
            self.assertTrue(g["passed"], f"46B gold failed ({row['id']}): {g}")
            negs = make_wave46_negatives(row)
            self.assertIn("unhealed_naive", negs)
            self.assertIn("silent_data_drop", negs)
            for nname, ntxt in negs.items():
                nr = verify_wave46_prediction(row, ntxt)
                self.assertFalse(nr["passed"], f"46B negative {nname} leaked on {row['id']}!")

    def test_live_track_46c_dual_oracle_semantic_and_budget(self) -> None:
        wanted_substrings = (
            "md4c_quadratic_autolink",
            "semver_regex_redos",
            "jsonparser_backslash_scan",
            "cache_expiry_sweep_nplus1",
            "libarchive_posix_fd_leak",
            "httpcore_memory_bloat",
        )
        for sub in wanted_substrings:
            row = next(r for r in self.eval_rows + self.train_rows if r["track"] == TRACK_46C and sub in r["id"])
            g = verify_wave46_prediction(row)
            self.assertTrue(g["passed"], f"46C gold failed ({row['id']}): {g}")
            negs = make_wave46_negatives(row)
            self.assertIn("unhealed_poor_impl", negs)
            self.assertIn("broken_semantic_shortcut", negs)
            for nname, ntxt in negs.items():
                nr = verify_wave46_prediction(row, ntxt)
                self.assertFalse(nr["passed"], f"46C negative {nname} leaked on {row['id']}!")


if __name__ == "__main__":
    unittest.main()
