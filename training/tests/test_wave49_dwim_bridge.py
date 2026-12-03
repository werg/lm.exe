#!/usr/bin/env python3
"""Unit, Provenance, Disjointness & Live Execution Tests for Wave 49
(`runs/wave49-dwim-self-healing-bridge/`).

Verifies:
  1. Atomic publication hygiene, zero leftover staging dirs, `audit.json` passed,
     `zero_leaks=true`, `synthetic_thinking_rows=0`, `skipped_build_errors=[]`,
     workspace footprint < 30 MB, 100% live gold pass, 100% negative rejection,
     and `TmlV0Renderer` 65K dry-run passed.
  2. Balanced track counts across 3 tracks and all 7 languages (py, js, go, rust, c, bash, sql),
     unique task IDs, permissive OSS licenses, and 66 unique OSS repos/commits.
  3. Zero overlap against frozen benchmarks (`RealPolyglotBench v2`, `PolyglotBench v1`,
     `AlienLangBench v1`, `runs/eval-*`), SWE-bench Verified, and ALL other `runs/**/*.jsonl`;
     strict train vs eval repo/commit/family disjointness; cross-track repo disjointness.
  4. Paired counterfactual (Track 49A) and 3-way triplet (Track 49B) integrity:
     shared `counterfactual_group_id` == `pairId` == `pair_id`, identical buggy `sourceHash`
     on 49A pairs, and causal outcome/world divergence.
  5. Direct `tinker_js.likelihood_opsd_rl.build_privileged_hint_text` Priority-0 verification:
     clean reference + diff + clean trace for healing/guard rows, ZERO clean leak on strict rows,
     and ZERO clean leak into student prompts.
  6. Direct `multimodal_stage17.dispatch_unified_verifier` integration AND live end-to-end
     gold PASS + hard-negative REJECTION across Track 49A (`Bridge`), Track 49B (including
     byte-for-byte world preservation on `fail_closed_escalate`), and Track 49C (including
     pre-commit SQLite/SHA-256/idempotency invariants).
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
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import Bridge  # noqa: E402
from wave49_dwim_bridge import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    PERMISSIVE_LICENSES,
    TRACK_49A,
    TRACK_49B,
    TRACK_49C,
    TRAIN_PATH,
    audit_counterfactual_groups,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    dir_total_bytes,
    make_wave49_negatives,
    verify_bridge_row_live,
    verify_wave49_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestWave49DwimBridgeSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_01_audit_passed_hygiene_and_65k_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"])
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])
        self.assertTrue(self.audit["self_containment"]["invocation_tmpdir_deleted_before_audit"])

        leftover_stage = list(OUT_DIR.glob(".staging_*"))
        self.assertEqual(leftover_stage, [], f"Leftover staging dirs: {leftover_stage}")
        self.assertLess(dir_total_bytes(OUT_DIR), MAX_WORKSPACE_BYTES)

        ver = self.audit["verification"]
        self.assertTrue(ver["passed"])
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_leaks"], [])

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)

        hygiene = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hygiene["passed"])
        self.assertEqual(hygiene["synthetic_thinking_rows"], 0)

    def test_02_counts_languages_and_permissive_licenses(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 72)
        self.assertLessEqual(len(self.train_rows), 96)
        self.assertGreaterEqual(len(self.eval_rows), 18)
        self.assertLessEqual(len(self.eval_rows), 24)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs")

        by_track = self.audit["counts"]["by_track"]
        for trk in ALL_TRACKS:
            self.assertIn(trk, by_track)
            self.assertGreater(by_track[trk]["train"], 0)
            self.assertGreater(by_track[trk]["eval"], 0)

        langs = set(self.audit["counts"]["by_language"].keys())
        for req_lang in ("py", "js", "go", "rust", "c", "bash", "sql"):
            self.assertIn(req_lang, langs, f"Missing required language {req_lang}")
        for r in self.all_rows:
            self.assertNotIn(str(r.get("language") or "").lower(), BANNED_ALIEN_LANGS)
            meta = r.get("metadata") or {}
            self.assertTrue(meta.get("realOss"))
            self.assertIn(meta.get("oss_license"), PERMISSIVE_LICENSES)
            self.assertTrue(meta.get("oss_repo"))
            self.assertTrue(meta.get("oss_commit"))
            self.assertTrue(meta.get("oss_files"))

    def test_03_zero_frozen_eval_leakage_and_disjointness(self) -> None:
        ov = audit_zero_overlap(self.train_rows, self.eval_rows)
        self.assertTrue(ov["passed"], f"Overlap audit failed: {ov}")
        self.assertTrue(ov["zero_leaks"])
        self.assertEqual(ov["frozen_eval_overlaps"], {"repo": [], "commit": [], "oss_file": [], "id": []})
        self.assertEqual(ov["all_runs_overlaps"], {"repo": [], "commit": [], "id": [], "swebench_repo": []})
        self.assertEqual(ov["train_eval_overlaps"], {"repo": [], "commit": [], "family": [], "id": []})
        self.assertEqual(ov["cross_track_repo_overlap"], [])
        self.assertEqual(ov["alien_lang_hits"], [])
        self.assertGreaterEqual(ov["total_unique_repos"], 60)

    def test_04_counterfactual_pair_and_triplet_integrity(self) -> None:
        cf = audit_counterfactual_groups(self.all_rows)
        self.assertTrue(cf["passed"], f"Counterfactual group audit failed: {cf}")
        self.assertGreaterEqual(cf["track_49a_pairs"], 20)
        self.assertEqual(cf["track_49a_bad"], [])
        self.assertGreaterEqual(cf["track_49b_triplets"], 11)
        self.assertEqual(cf["track_49b_bad"], [])

        # Confirm Track 49A strict & dwim_heal partners share identical buggy sourceHash!
        by_group_49a: dict[str, list[dict[str, Any]]] = {}
        for r in self.all_rows:
            if r["track"] == TRACK_49A:
                by_group_49a.setdefault(r["counterfactual_group_id"], []).append(r)
        for gid, pair in by_group_49a.items():
            self.assertEqual(len(pair), 2, f"Incomplete 49A pair {gid}")
            self.assertEqual(pair[0]["sourceHash"], pair[1]["sourceHash"], f"Buggy sourceHash diverged on {gid}")
            self.assertNotEqual(pair[0]["taskHash"], pair[1]["taskHash"], f"taskHash identical on {gid}")

    def test_05_opsd_clean_execution_oracle_hints(self) -> None:
        opsd = audit_opsd_hints(self.all_rows)
        self.assertTrue(opsd["passed"], f"OPSD hint audit failed: {opsd}")
        self.assertEqual(opsd["failures"], [])
        self.assertEqual(opsd["strict_rows"], opsd["strict_no_clean_leak"])
        self.assertEqual(opsd["heal_and_guard_rows"], opsd["heal_priority0_ok"])

        # Spot-check direct build_privileged_hint_text on one strict + one dwim_heal Bridge row
        r_strict = next(r for r in self.train_rows if r["track"] == TRACK_49A and r["mode"] == "strict")
        r_dwim = next(r for r in self.train_rows if r["track"] == TRACK_49A and r["mode"] == "dwim_heal")
        h_strict = build_privileged_hint_text(r_strict["messages"], turn_msg_index=len(r_strict["messages"]) - 1, row=r_strict)
        h_dwim = build_privileged_hint_text(r_dwim["messages"], turn_msg_index=len(r_dwim["messages"]) - 1, row=r_dwim)
        self.assertNotIn("<clean_reference_implementation>", h_strict)
        self.assertIn("<mechanistic_trace>", h_strict)
        self.assertIn("<clean_reference_implementation>", h_dwim)
        self.assertIn("<root_cause_diff>", h_dwim)
        self.assertIn("<clean_execution_trace>", h_dwim)

    def test_06_live_gold_and_negative_execution_across_all_tracks(self) -> None:
        # 1. Live Bridge verification on ALL eval Track 49A rows + sample train pairs across languages
        sample_49a = [r for r in self.eval_rows if r["track"] == TRACK_49A]
        seen_langs: set[str] = set()
        for r in self.train_rows:
            if r["track"] == TRACK_49A and r["language"] not in seen_langs:
                seen_langs.add(r["language"])
                sample_49a.append(r)
        with Bridge(REPO_ROOT, timeout=45.0) as br:
            for r in sample_49a:
                res = verify_bridge_row_live(br, r)
                self.assertTrue(res["passed"], f"Bridge live verify failed on {r['id']}: {res}")
                self.assertTrue(res["gold_passed"])
                self.assertTrue(res["neg_outcome_rejected"])
                self.assertTrue(res["neg_sideeffect_rejected"])

        # 2. Live sandbox verification via dispatch_unified_verifier on ALL eval Track 49B & 49C rows
        #    plus representative train rows (all 3 modes of 49B + all 3 subtracks of 49C)
        eval_49bc = [r for r in self.eval_rows if r["track"] in (TRACK_49B, TRACK_49C)]
        train_49b_sample = [r for r in self.train_rows if r["track"] == TRACK_49B][:6]
        train_49c_sample = [
            next(r for r in self.train_rows if r["track"] == TRACK_49C and r["variant"] == st)
            for st in ("api_drift_and_stubs", "messy_env_friction", "precommit_invariant_recovery")
        ]
        for r in (*eval_49bc, *train_49b_sample, *train_49c_sample):
            gold_txt = r["messages"][-1]["content"][0]["text"]
            res = dispatch_unified_verifier(r, gold_txt)
            self.assertTrue(res["passed"], f"dispatch_unified_verifier gold failed on {r['id']}: {res}")
            negs = make_wave49_negatives(r)
            self.assertGreaterEqual(len(negs), 2)
            for nname, ntxt in negs.items():
                nres = verify_wave49_prediction(r, ntxt)
                self.assertFalse(nres["passed"], f"Negative {nname!r} leaked on {r['id']}")


if __name__ == "__main__":
    unittest.main()
