"""Unit tests for Stage 7 -> Stage 8A handoff automator and Canary Gate v2 Pillar 7."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("prepare_stage8a_launch", REPO_ROOT / "tools/prepare-stage8a-launch.py")
assert _SPEC is not None and _SPEC.loader is not None
handoff = importlib.util.module_from_spec(_SPEC)
sys.modules["prepare_stage8a_launch"] = handoff
_SPEC.loader.exec_module(handoff)

from tinker_js.canary_gate import STAGE7_8A_CANARY_TASKS, evaluate_gate_verdict


class TestPrepareStage8ALaunchAndCanaryPillar7(unittest.TestCase):
    def test_handoff_blocks_on_failed_canary_and_filters_distill_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "runs/mock-eval").mkdir(parents=True)
            (root / "runs/mock-eval/dev.jsonl").write_text(json.dumps({"id": "dev-leak-1"}) + "\n", encoding="utf-8")

            summary_p = root / "summary.json"
            summary_p.write_text(
                json.dumps({
                    "training_checkpoint": "tinker://stage7/weights/final-24",
                    "sampler_checkpoint": "tinker://stage7/sampler_weights/final-24",
                }),
                encoding="utf-8",
            )
            canary_p = root / "canary_gate.json"
            canary_p.write_text(json.dumps({"all_passed": False, "passed": False}), encoding="utf-8")

            distill_src = root / "distill.jsonl"
            distill_rows = [
                # Valid clean row
                {"id": "train-ok-1", "passed": True, "truncated": False, "loop_detected": False,
                 "messages": [{"role": "user", "content": "Solve X"}, {"role": "assistant", "content": "Done clean."}]},
                # Dev leak -> must drop!
                {"id": "dev-leak-1", "passed": True, "truncated": False, "loop_detected": False,
                 "messages": [{"role": "user", "content": "Dev"}, {"role": "assistant", "content": "Leaked."}]},
                # Truncated -> must drop!
                {"id": "train-trunc", "passed": True, "truncated": True, "loop_detected": False,
                 "messages": [{"role": "user", "content": "T"}, {"role": "assistant", "content": "Cut"}]},
                # Repetition loop -> must drop!
                {"id": "train-loop", "passed": True, "truncated": False, "loop_detected": False,
                 "messages": [{"role": "user", "content": "L"}, {"role": "assistant", "content": "repeat line\n" * 20}]},
            ]
            distill_src.write_text("\n".join(json.dumps(r) for r in distill_rows) + "\n", encoding="utf-8")

            cfg_p = root / "stage8a.json"
            cfg_p.write_text(
                json.dumps({
                    "initial_checkpoint": "old",
                    "canary_gate": "old",
                    "downstream_executor_checkpoint": "old",
                    "specialist_teacher_checkpoints": {"source:stage5_specialize_vloop": "old"},
                    "replay_sources": [{"name": "stage6b_clean_distill", "path": "x", "repeat": 2}],
                    "likelihood_rl_sources": [{"name": "stage8a_numerical_teacher_ll", "path": "y", "repeat": 5}],
                }),
                encoding="utf-8",
            )
            distill_dst = root / "stage7_clean_distill.jsonl"
            runner_p = root / "run_stage8a.sh"

            # 1. Must refuse failed canary gate by default
            with self.assertRaises(RuntimeError):
                handoff.build_stage8a_config_and_runner(
                    stage7_summary_path=summary_p,
                    stage7_canary_path=canary_p,
                    stage7_distill_src=distill_src,
                    stage8a_config_path=cfg_p,
                    stage7_distill_dst=distill_dst,
                    stage8a_runner_path=runner_p,
                    repo_root=root,
                )

            # 2. Passes when canary_gate.all_passed is True
            canary_p.write_text(json.dumps({"all_passed": True, "passed": True}), encoding="utf-8")
            res = handoff.build_stage8a_config_and_runner(
                stage7_summary_path=summary_p,
                stage7_canary_path=canary_p,
                stage7_distill_src=distill_src,
                stage8a_config_path=cfg_p,
                stage7_distill_dst=distill_dst,
                stage8a_runner_path=runner_p,
                repo_root=root,
            )
            self.assertEqual(res["distill_stats"]["kept"], 1)
            self.assertEqual(res["distill_stats"]["dropped_leak"], 1)
            self.assertEqual(res["distill_stats"]["dropped_trunc_or_fail"], 1)
            self.assertEqual(res["distill_stats"]["dropped_loop"], 1)

            updated = json.loads(cfg_p.read_text(encoding="utf-8"))
            self.assertEqual(updated["initial_checkpoint"], "tinker://stage7/weights/final-24")
            self.assertEqual(updated["downstream_executor_checkpoint"], "tinker://stage7/sampler_weights/final-24")
            self.assertEqual(updated["replay_sources"][0]["name"], "stage7_clean_distill")
            self.assertTrue(runner_p.is_file())
            self.assertIn("--include-stage7-8a-canary", runner_p.read_text(encoding="utf-8"))

    def test_canary_gate_v2_pillar7_stage7_8a_thresholds(self) -> None:
        base_metrics = {
            "polyglot_passed": 10,
            "polyglot_total": 16,
            "base_retention_passed": 21,
            "base_retention_total": 24,
            "wave31_passed": 6,
            "wave31_total": 12,
            "alien_oss_passed": 10,
            "alien_oss_total": 50,
            "num_subtracks_beat_zero": 13,
            "num_subtracks_total": 21,
            "cot_health": {
                "total_tasks": 36,
                "telemetry_tasks": 36,
                "empty_think_pct": 0.0,
                "cap_trunc_pct": 0.15,
                "loop_rep_pct": 0.05,
            },
            "stage6_canary_passed": 4,
            "stage6_canary_total": 12,
            "stage7_8a_canary_passed": 4,
            "stage7_8a_canary_total": STAGE7_8A_CANARY_TASKS,
        }
        ok, checks = evaluate_gate_verdict(base_metrics, phase="rl")
        self.assertTrue(ok, checks)
        self.assertTrue(any(c.get("check") == "pillar7_stage7_8a_canary_acc" and c["passed"] for c in checks))

        # Failing Pillar 7 (< 25%) must fail overall gate
        bad_metrics = dict(base_metrics, stage7_8a_canary_passed=2)
        ok_bad, _ = evaluate_gate_verdict(bad_metrics, phase="rl")
        self.assertFalse(ok_bad)


if __name__ == "__main__":
    unittest.main()
