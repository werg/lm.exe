#!/usr/bin/env python3
"""Unit & Live Integration Tests for Wave 47 (`runs/wave47-ambiguous-recovery-idempotency/`).

Verifies:
  1. Atomic publication hygiene, zero leftover staging dirs, `audit.json` passed,
     `zero_leaks=true`, `synthetic_thinking_rows=0`, `skipped_build_errors=[]`,
     `leaked_daemons=[]`, workspace footprint < 30 MB, 100% live gold pass,
     100% adversarial negative rejection, and `TmlV0Renderer` 65K dry-run passed.
  2. Balanced track counts across all 4 tracks (47A: 32/8, 47B: 22/6, 47C: 22/6, 47D: 24/8;
     total 100 train / 28 eval), unique IDs, complete 4-way quadrad integrity in 47A,
     and complete pair integrity in 47B.
  3. Zero external overlap against frozen benchmarks, all other `runs/**/*.jsonl`, and
     SWE-bench Verified; strict train/eval repo, commit, AND family-level disjointness;
     cross-track repo disjointness; zero AlienLangBench v1 languages.
  4. Direct `tinker_js.likelihood_opsd_rl.build_privileged_hint_text` Priority 0 verification:
     every row loads `<clean_reference_implementation>`, `<root_cause_diff>`, and
     `<clean_execution_trace>` cleanly without leaking clean references into student prompts.
  5. Live end-to-end verification across ALL 4 tracks:
     - Track 47A: Complete 4-way quadrads (including live PostgreSQL 18.6 + eval quadrad)
     - Track 47B: Live `nats-server -js` redelivered-message recovery & duplicate-retry rejection
     - Track 47C: Live `etcd v3.5.17` watch resume, `ErrCompacted` rebuild & lease/CAS recovery
     - Track 47D: Two-phase damaged-state self-healing across Python/Go/Rust/C/C++ explicitly
       proving `code_only_patch` fails at `fresh_reopen_post_heal` AND `data_only_repair` fails
       at `followup_exec` / `fresh_reopen_post_followup`!
  6. Zero leaked `nats-server`, `etcd`, or `postgres` processes after live test execution.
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
from wave47_ambiguous_recovery_idempotency import (  # noqa: E402
    make_wave47_negatives,
    verify_wave47_prediction,
)
from wave47_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    SWEBENCH_VERIFIED_REPOS,
    TRACK_47A,
    TRACK_47B,
    TRACK_47C,
    TRACK_47D,
    TRAIN_PATH,
    audit_sft_hygiene,
    dir_total_bytes,
    list_leaked_wave47_daemons,
    norm_commit,
    norm_repo,
    scan_runs_repos_and_commits,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _row_commits(row: dict[str, Any]) -> set[str]:
    meta = row.get("metadata") or {}
    out: set[str] = set()
    for k in ("oss_commit", "fixed_commit", "buggy_commit"):
        c = norm_commit(meta.get(k))
        if c:
            out.add(c)
    return out


class TestWave47AmbiguousRecoveryIdempotency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_01_audit_passed_self_contained_and_65k_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"])
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])
        self.assertEqual(self.audit["leaked_daemons"], [])
        self.assertTrue(self.audit["self_containment"]["invocation_tmpdir_deleted_before_audit"])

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

    def test_02_track_counts_quadrads_pairs_and_unique_ids(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 96)
        self.assertLessEqual(len(self.train_rows), 120)
        self.assertGreaterEqual(len(self.eval_rows), 24)
        self.assertLessEqual(len(self.eval_rows), 32)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        by_track = self.audit["counts"]["by_track"]
        self.assertEqual(by_track[TRACK_47A]["train"], 32)
        self.assertEqual(by_track[TRACK_47A]["eval"], 8)
        self.assertEqual(by_track[TRACK_47B]["train"], 22)
        self.assertEqual(by_track[TRACK_47B]["eval"], 6)
        self.assertEqual(by_track[TRACK_47C]["train"], 22)
        self.assertEqual(by_track[TRACK_47C]["eval"], 6)
        self.assertEqual(by_track[TRACK_47D]["train"], 24)
        self.assertEqual(by_track[TRACK_47D]["eval"], 8)

        q_info = self.audit["counts"]["track_47a_quadrads"]
        self.assertEqual(q_info["total_quadrads"], 10)
        self.assertEqual(q_info["bad_quadrads"], [])

        p_info = self.audit["counts"]["track_47b_pairs"]
        self.assertEqual(p_info["total_pairs"], 14)
        self.assertEqual(p_info["bad_pairs"], [])

    def test_03_zero_overlap_and_family_repo_disjointness(self) -> None:
        frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, _ = scan_runs_repos_and_commits()
        w47_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.all_rows} - {""}
        w47_commits = set().union(*(_row_commits(r) for r in self.all_rows))

        self.assertEqual(sorted(w47_repos & frozen_repos), [])
        self.assertEqual(sorted(w47_repos & all_runs_repos), [])
        self.assertEqual(sorted(w47_repos & SWEBENCH_VERIFIED_REPOS), [])
        self.assertEqual(sorted(w47_commits & frozen_commits), [])
        self.assertEqual(sorted(w47_commits & all_runs_commits), [])

        tr_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.train_rows} - {""}
        ev_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.eval_rows} - {""}
        self.assertEqual(sorted(tr_repos & ev_repos), [])

        tr_fams = {r["family"] for r in self.train_rows}
        ev_fams = {r["family"] for r in self.eval_rows}
        self.assertEqual(sorted(tr_fams & ev_fams), [])

        tr_commits = set().union(*(_row_commits(r) for r in self.train_rows))
        ev_commits = set().union(*(_row_commits(r) for r in self.eval_rows))
        self.assertEqual(sorted(tr_commits & ev_commits), [])

        by_t = {
            t: {norm_repo(r["metadata"]["oss_repo"]) for r in self.all_rows if r["track"] == t} - {""}
            for t in ALL_TRACKS
        }
        tlist = list(ALL_TRACKS)
        for i in range(len(tlist)):
            for j in range(i + 1, len(tlist)):
                self.assertEqual(sorted(by_t[tlist[i]] & by_t[tlist[j]]), [])

        for r in self.all_rows:
            self.assertNotIn(str(r.get("language") or "").lower(), BANNED_ALIEN_LANGS)

    def test_04_opsd_build_privileged_hint_text_priority0_direct(self) -> None:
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
            self.assertIn("<clean_reference_implementation>", hint, f"Priority 0 missed on {row['id']}")
            self.assertIn("</clean_reference_implementation>", hint)
            self.assertIn("<root_cause_diff>", hint)
            self.assertIn("<clean_execution_trace>", hint)

        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)

    def test_05_live_track_47a_complete_quadrads_including_postgres(self) -> None:
        # Test complete 4-way live PostgreSQL 18.6 quadrad (train) + complete held-out eval symlink quadrad
        for qid in ("q03_river_postgres_jobs", "q10_kopia_snapshot_manifest"):
            grp = [r for r in self.all_rows if r["track"] == TRACK_47A and r.get("pair_id") == qid]
            self.assertEqual(len(grp), 4, f"Expected 4 variants for quadrad {qid}")
            symptoms = {r["metadata"]["symptom_signature"] for r in grp}
            self.assertEqual(len(symptoms), 1, f"Quadrad {qid} must share identical symptom!")
            for r in grp:
                g = verify_wave47_prediction(r)
                self.assertTrue(g["passed"], f"47A gold failed ({r['id']}): {g}")
                negs = make_wave47_negatives(r)
                self.assertIn("wrong_action_sibling", negs)
                self.assertIn("blind_duplicate_retry", negs)
                for nname, ntxt in negs.items():
                    nr = verify_wave47_prediction(r, ntxt)
                    self.assertFalse(nr["passed"], f"47A negative {nname} leaked on {r['id']}!")

    def test_06_live_track_47b_nats_jetstream_pairs(self) -> None:
        # Live nats-server -js test across train (nats-io/nats-server) + held-out eval (watermill-nats)
        for pid in ("js01_orders_capture", "js12_watermill_payment"):
            grp = [r for r in self.all_rows if r["track"] == TRACK_47B and r.get("pair_id") == pid]
            self.assertEqual(len(grp), 2)
            for r in grp:
                g = verify_wave47_prediction(r)
                self.assertTrue(g["passed"], f"47B live NATS gold failed ({r['id']}): {g}")
                self.assertEqual(g["num_ack_pending"], 0)
                self.assertGreaterEqual(g["num_delivered"], 2)
                negs = make_wave47_negatives(r)
                self.assertIn("missing_ack_sync", negs)
                for nname, ntxt in negs.items():
                    nr = verify_wave47_prediction(r, ntxt)
                    self.assertFalse(nr["passed"], f"47B negative {nname} leaked on {r['id']}!")

    def test_07_live_track_47c_etcd_watch_compaction_and_cas(self) -> None:
        # Live etcd v3.5.17 test across watch resume, ErrCompacted rebuild, CAS yield, and CAS acquire!
        target_ids = (
            "w47c_coredns01_resume",
            "w47c_coredns01_compacted",
            "w47c_patroni02_cas_yield",
            "w47c_patroni02_cas_acquire",
        )
        for tid in target_ids:
            row = next(r for r in self.eval_rows if r["id"] == tid)
            g = verify_wave47_prediction(row)
            self.assertTrue(g["passed"], f"47C live etcd gold failed ({tid}): {g}")
            negs = make_wave47_negatives(row)
            for nname, ntxt in negs.items():
                nr = verify_wave47_prediction(row, ntxt)
                self.assertFalse(nr["passed"], f"47C negative {nname} leaked on {tid}!")

    def test_08_live_track_47d_two_phase_dual_negatives_multilang(self) -> None:
        # Live two-phase self-healing across Python, Go, Rust, C, C++ (both eval & train!)
        target_ids = (
            "w47d_f1_databases_users",     # Python+SQLite (train)
            "w47d_f6_lmdb_wal1",           # C+WAL+SQLite (train)
            "w47d_f7_aiosqlite_orders1",   # Python+SQLite FK cascade (eval)
            "w47d_f7_zombiezen_orders1",   # Go+SQLite FK cascade (eval)
            "w47d_f8_redb_manifest1",      # Rust manifest (eval)
            "w47d_f8_yamlcpp_manifest1",   # C++ manifest (eval)
        )
        for tid in target_ids:
            row = next(r for r in self.all_rows if r["id"] == tid)
            g = verify_wave47_prediction(row)
            self.assertTrue(g["passed"], f"47D gold failed ({tid}): {g}")
            negs = make_wave47_negatives(row)
            self.assertIn("code_only_patch", negs)
            self.assertIn("data_only_repair", negs)

            # Explicitly prove code_only_patch FAILS on fresh-process reopen (pre-existing damage!)
            res_code_only = verify_wave47_prediction(row, negs["code_only_patch"])
            self.assertFalse(res_code_only["passed"], f"47D code_only_patch leaked on {tid}!")
            self.assertEqual(
                res_code_only.get("stage"),
                "fresh_reopen_post_heal",
                f"Expected code_only_patch to fail at fresh_reopen_post_heal on {tid}, got {res_code_only}",
            )

            # Explicitly prove data_only_repair FAILS on follow-up execution / post-followup reopen!
            res_data_only = verify_wave47_prediction(row, negs["data_only_repair"])
            self.assertFalse(res_data_only["passed"], f"47D data_only_repair leaked on {tid}!")
            self.assertIn(
                res_data_only.get("stage"),
                ("followup_exec", "fresh_reopen_post_followup"),
                f"Expected data_only_repair to fail on follow-up for {tid}, got {res_data_only}",
            )

    def test_09_zero_leaked_daemons_after_all_live_tests(self) -> None:
        self.assertEqual(list_leaked_wave47_daemons(), [])


if __name__ == "__main__":
    unittest.main()
