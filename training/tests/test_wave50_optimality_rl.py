#!/usr/bin/env python3
"""Unit and live real-tool integration tests for Wave 50:
Diverse Real-OSS End-to-End Optimality RL Suite (8 compact-output tracks).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import build_privileged_hint_text  # noqa: E402
from tinker_js.stage17b_unified_rl import _is_clean_replay_row  # noqa: E402
from wave50_optimality_rl import (  # noqa: E402
    ALL_TRACKS,
    ALL_VERIFIER_KINDS,
    AUDIT_PATH,
    EVAL_PATH,
    PERMISSIVE_LICENSES,
    TRACK_50G,
    TRAIN_PATH,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    compute_optimality_result,
    extract_json_object,
    make_wave50_infeasible_mutation,
    verify_wave50_prediction,
)

REQUIRED_VERIFIER_KEYS = frozenset({
    "passed",
    "score",
    "feasible",
    "objective",
    "naive_objective",
    "reference_objective",
    "optimality_ratio",
    "bottleneck_feedback",
    "reason",
})


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestWave50OptimalityRL(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = [*cls.train_rows, *cls.eval_rows]

    def test_audit_passed_coverage_and_compact_outputs(self) -> None:
        self.assertTrue(self.audit.get("passed"), f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit.get("zero_leaks"), "audit.json must report zero_leaks=true")
        self.assertEqual(self.audit.get("synthetic_thinking_rows"), 0)
        self.assertTrue(self.audit.get("coverage_ok"))

        self.assertEqual(len(self.train_rows), 96)
        self.assertEqual(len(self.eval_rows), 24)
        self.assertEqual(len(self.all_rows), 120)

        tr_by_trk = Counter(r["track"] for r in self.train_rows)
        ev_by_trk = Counter(r["track"] for r in self.eval_rows)
        for trk in ALL_TRACKS:
            self.assertEqual(tr_by_trk[trk], 12, f"Expected 12 train rows for {trk}, got {tr_by_trk[trk]}")
            self.assertEqual(ev_by_trk[trk], 3, f"Expected 3 eval rows for {trk}, got {ev_by_trk[trk]}")

        # Verify provenance, compact output budget, and Track 50G <= 12 floats rule
        for r in self.all_rows:
            meta = r.get("metadata") or {}
            self.assertTrue(meta.get("realOss"), f"realOss must be True on {r['id']}")
            self.assertTrue(meta.get("oss_repo"), f"Missing oss_repo on {r['id']}")
            self.assertIn(meta.get("oss_license"), PERMISSIVE_LICENSES, f"Non-permissive license on {r['id']}")
            self.assertIn(r["verifier"]["kind"], ALL_VERIFIER_KINDS)
            self.assertLessEqual(int(meta["compact_output_bytes"]), 4096, f"Output too large on {r['id']}")
            if r["track"] == TRACK_50G:
                asst = r["messages"][-1]["content"]
                obj = extract_json_object(asst)
                params = obj["params"]
                self.assertGreaterEqual(len(params), 4)
                self.assertLessEqual(len(params), 12)

        lv = self.audit.get("live_verification") or {}
        self.assertTrue(lv.get("passed"))
        self.assertEqual(lv.get("gold_passed"), 120)
        self.assertEqual(lv.get("naive_below_gold"), 120)
        self.assertEqual(lv.get("infeasible_rejected"), 120)

    def test_zero_overlap_train_eval_and_frozen_benchmarks(self) -> None:
        ov = audit_zero_overlap(self.train_rows, self.eval_rows)
        self.assertTrue(ov["passed"], f"Overlap audit failed: {ov}")
        self.assertTrue(ov["zero_leaks"])
        self.assertGreaterEqual(ov["frozen_files_scanned"], 10)
        self.assertGreaterEqual(ov["wave_eval_files_scanned"], 20)
        for section in ("frozen_overlaps", "wave_eval_overlaps", "train_eval_overlaps"):
            for k, vals in ov[section].items():
                self.assertEqual(vals, [], f"Leak detected in {section}.{k}: {vals}")

    def test_zero_synthetic_thinking_and_valid_opsd_mechanistic_trace(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)
        for r in self.all_rows:
            self.assertTrue(_is_clean_replay_row(r), f"stage17b _is_clean_replay_row rejected {r['id']}")
        opsd = audit_opsd_hints(self.all_rows)
        self.assertTrue(opsd["passed"], f"OPSD hint audit failed: {opsd}")
        self.assertEqual(opsd["mechanistic_trace_ok"], len(self.all_rows))

        # Spot-check direct build_privileged_hint_text output on each track
        for trk in ALL_TRACKS:
            row = next(r for r in self.eval_rows if r["track"] == trk)
            hint = build_privileged_hint_text(row["messages"], turn_msg_index=len(row["messages"]) - 1, row=row)
            self.assertIn("<mechanistic_trace>", hint)
            self.assertIn("</mechanistic_trace>", hint)

    def test_continuous_optimality_scorer_curve_and_super_reference_bonus(self) -> None:
        # Strict feasibility gate
        r_inf = compute_optimality_result(
            feasible=False, objective=None, naive_objective=100.0, reference_objective=50.0, direction="min", reason="bad"
        )
        self.assertFalse(r_inf["passed"])
        self.assertFalse(r_inf["feasible"])
        self.assertEqual(r_inf["score"], 0.0)

        # Minimization curve
        r_naive = compute_optimality_result(
            feasible=True, objective=100.0, naive_objective=100.0, reference_objective=50.0, direction="min"
        )
        self.assertFalse(r_naive["passed"])
        self.assertAlmostEqual(r_naive["score"], 0.35, places=4)

        r_mid = compute_optimality_result(
            feasible=True, objective=65.0, naive_objective=100.0, reference_objective=50.0, direction="min"
        )
        self.assertTrue(r_mid["passed"])
        self.assertGreaterEqual(r_mid["score"], 0.70)
        self.assertLess(r_mid["score"], 1.0)

        r_ref = compute_optimality_result(
            feasible=True, objective=50.0, naive_objective=100.0, reference_objective=50.0, direction="min"
        )
        self.assertTrue(r_ref["passed"])
        self.assertAlmostEqual(r_ref["score"], 1.0, places=4)

        r_super = compute_optimality_result(
            feasible=True, objective=25.0, naive_objective=100.0, reference_objective=50.0, direction="min"
        )
        self.assertTrue(r_super["passed"])
        self.assertGreater(r_super["score"], 1.0)
        self.assertLessEqual(r_super["score"], 1.25)

        # Maximization curve with super-reference bonus
        r_max_super = compute_optimality_result(
            feasible=True, objective=250.0, naive_objective=100.0, reference_objective=200.0, direction="max"
        )
        self.assertTrue(r_max_super["passed"])
        self.assertGreater(r_max_super["score"], 1.0)
        self.assertLessEqual(r_max_super["score"], 1.25)

    def test_live_gold_naive_and_strict_feasibility_gate_all_8_tracks(self) -> None:
        # Live-verify ALL 24 eval rows + 2 representative train rows per track (= 40 live real-tool rows across all 8 tracks!)
        sample: list[dict[str, Any]] = list(self.eval_rows)
        for trk in ALL_TRACKS:
            tr_rows = [r for r in self.train_rows if r["track"] == trk]
            sample.append(tr_rows[0])
            sample.append(tr_rows[-1])

        for row in sample:
            rid = row["id"]
            # 1. Gold must pass with score ~1.0
            g = verify_wave50_prediction(row, pred_text=None)
            self.assertTrue(REQUIRED_VERIFIER_KEYS.issubset(g.keys()), f"Missing verifier keys on {rid}: {g.keys()}")
            self.assertTrue(g["passed"], f"Gold failed on {rid}: {g}")
            self.assertTrue(g["feasible"], f"Gold infeasible on {rid}: {g}")
            self.assertGreaterEqual(g["score"], 0.99, f"Gold score too low on {rid}: {g}")

            # 2. Naive baseline must be feasible and strictly lower score than gold
            n = verify_wave50_prediction(row, pred_text=row["verifier"]["naive_solution"])
            self.assertTrue(n["feasible"], f"Naive baseline infeasible on {rid}: {n}")
            self.assertFalse(n["passed"], f"Naive baseline unexpectedly passed on {rid}: {n}")
            self.assertLess(n["score"], g["score"], f"Naive score not below gold on {rid}: naive={n} gold={g}")

            # 3. Infeasible / semantically broken mutation MUST return passed=False, score=0.0
            mut_txt = make_wave50_infeasible_mutation(row)
            m = verify_wave50_prediction(row, pred_text=mut_txt)
            self.assertFalse(m["passed"], f"Infeasible mutation leaked pass on {rid}: {m}")
            self.assertFalse(m["feasible"], f"Infeasible mutation marked feasible on {rid}: {m}")
            self.assertEqual(m["score"], 0.0, f"Infeasible mutation non-zero score on {rid}: {m}")


if __name__ == "__main__":
    unittest.main()
