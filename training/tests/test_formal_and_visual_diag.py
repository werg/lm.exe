"""Unit & real-compiler integration tests for FormalLoopEnv and VisualLoopEnv diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from tinker_multimodal.formal_loop import FormalLoopEnv, format_tool_call, parse_formal_diagnostics
from tinker_multimodal.visual_loop import compute_visual_diagnostics


_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestFormalAndVisualDiagnostics(unittest.TestCase):
    def test_visual_diagnostics_quadrant_bbox_shift_and_palette(self) -> None:
        bg = np.full((64, 64, 3), 255, dtype=np.uint8)
        target = bg.copy()
        cand = bg.copy()
        # Target has a red square in top-left; candidate shifted it right + painted it blue!
        target[8:24, 8:24] = (220, 30, 30)
        cand[8:24, 40:56] = (30, 60, 220)

        diag = compute_visual_diagnostics(target, cand, include_palette=True)
        self.assertGreater(diag["quadrant_l1"]["top_left"], 0.05)
        self.assertGreater(diag["quadrant_l1"]["top_right"], 0.05)
        self.assertEqual(diag["quadrant_l1"]["bottom_left"], 0.0)
        self.assertEqual(diag["quadrant_l1"]["bottom_right"], 0.0)
        self.assertGreater(diag["centroid_shift_xy"][0], 0.4)
        self.assertAlmostEqual(diag["centroid_shift_xy"][1], 0.0, places=2)
        self.assertEqual(diag["top_colors_target"][0], "#dc1e1e")
        self.assertEqual(diag["top_colors_cand"][0], "#1e3cdc")

    def test_formal_loop_env_real_lean_and_dafny_turn1_fail_turn2_pass(self) -> None:
        train_path = _REPO_ROOT / "runs" / "wave22c-formal-native" / "train.jsonl"
        if not train_path.is_file():
            self.skipTest("Wave 22C train.jsonl not present")
        rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        lean_row = next(r for r in rows if r["language"] == "lean")
        dafny_row = next(r for r in rows if r["language"] == "dafny")

        for row, tool_name, arg_key, fence in (
            (lean_row, "check_lean", "lean_code", "lean"),
            (dafny_row, "check_dafny", "dafny_code", "dafny"),
        ):
            env = FormalLoopEnv(row, max_turns=4)
            target_rel = row["task"]["targetFile"]
            broken_src = row["task"]["files"][target_rel]
            gt_src = row["task"]["groundTruthFile"]

            # Turn 1: submit broken source via tool call -> real native compiler diagnostic!
            s1 = env.step(format_tool_call(tool_name, {arg_key: broken_src}), thinking="Checking initial draft.")
            self.assertTrue(s1.is_tool_call)
            self.assertFalse(s1.done)
            self.assertFalse(s1.tool_result["passed"])
            self.assertTrue(len(s1.tool_result["diagnostic"]) > 5)
            self.assertTrue(s1.tool_result.get("first_error"))

            # Turn 2: submit repaired source via tool call -> immediately accepted (done=True, reward=1.0, submitted_final=True)!
            s2 = env.step(format_tool_call(tool_name, {arg_key: gt_src}), thinking="Fixing based on diagnostic.")
            self.assertTrue(s2.is_tool_call)
            self.assertTrue(s2.done)
            self.assertTrue(s2.passed)
            self.assertTrue(s2.tool_result["passed"])
            self.assertTrue(s2.metrics["submitted_final"])
            self.assertAlmostEqual(s2.reward, 1.0, places=4)
            self.assertEqual(s2.metrics["search_rpc_count"], 1)
            self.assertEqual(s2.metrics["kernel_rpc_count"], 2)
            self.assertGreaterEqual(s2.metrics["kernel_seconds"], 0.0)

            # Direct submission failing on Turn 1 auto-returns kernel diagnostic (done=False), then Turn 2 passes!
            env_auto = FormalLoopEnv(row, max_turns=4)
            a1 = env_auto.step(f"```{fence}\n{broken_src}\n```", thinking="Attempting direct submission.")
            self.assertFalse(a1.is_tool_call)
            self.assertFalse(a1.done)
            self.assertFalse(a1.passed)
            self.assertTrue(a1.metrics.get("auto_diagnostic_feedback"))
            self.assertTrue(len(a1.tool_result["diagnostic"]) > 5)
            a2 = env_auto.step(f"```{fence}\n{gt_src}\n```", thinking="Repaired from auto-returned diagnostic.")
            self.assertTrue(a2.done)
            self.assertTrue(a2.passed)
            self.assertTrue(a2.metrics["submitted_final"])
            self.assertAlmostEqual(a2.reward, 1.08, places=4)

            # Direct 0-RPC internalized-kernel submission earns full +0.15 efficiency bonus (1.15)
            env0 = FormalLoopEnv(row, max_turns=4)
            s0 = env0.step(f"```{fence}\n{gt_src}\n```", thinking="Simulated tactics mentally -> QED.")
            self.assertTrue(s0.passed)
            self.assertAlmostEqual(s0.reward, 1.15, places=4)
            self.assertEqual(s0.metrics["search_rpc_count"], 0)
            self.assertEqual(s0.metrics["kernel_rpc_count"], 1)

    def test_parse_formal_diagnostics_lean_and_dafny(self) -> None:
        lean_diag = "Foo/Bar.lean:42:4: error: unsolved goals\n⊢ a = b"
        lp = parse_formal_diagnostics("lean", lean_diag)
        self.assertEqual(lp["error_lines"], [42])
        self.assertIn("unsolved_goals", lp["error_categories"])
        self.assertIn("line 42", lp["first_error"])

        dafny_diag = "Spec.dfy(18,12): Error: A postcondition could not be proved on this return path"
        dp = parse_formal_diagnostics("dafny", dafny_diag)
        self.assertEqual(dp["error_lines"], [18])
        self.assertIn("postcondition_not_proved", dp["error_categories"])
        self.assertIn("line 18", dp["first_error"])


if __name__ == "__main__":
    unittest.main()
