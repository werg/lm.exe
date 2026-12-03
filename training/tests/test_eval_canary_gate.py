"""Unit tests for the mandatory 5-pillar Canary Gate (`tools/eval-canary-gate.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_canary_module():
    spec = importlib.util.spec_from_file_location("eval_canary_gate", _REPO_ROOT / "tools/eval-canary-gate.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestEvalCanaryGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_canary_module()

    def test_stratified_polyglot_canary_builder(self) -> None:
        src = _REPO_ROOT / "runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl"
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "canary.jsonl"
            n = self.mod.build_stratified_polyglot_canary(src, dst, per_track=2)
            self.assertEqual(n, 16)
            rows = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines() if l.strip()]
            tracks = {r["track"] for r in rows}
            self.assertEqual(len(tracks), 8)

    def test_cot_health_detects_empty_thinking_bloat_and_loops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "predictions.jsonl"
            recs = [
                {"passed": True, "generated_tokens": 500, "thinking": "Let me analyze step 1.\nThen step 2.\nDone."},
                {"passed": False, "generated_tokens": 120, "thinking": ""},  # empty thinking!
                {"passed": False, "generated_tokens": 8192, "truncated": True, "thinking": "Wait let me double check the result.\n" * 10},  # trunc + loop!
                {"passed": True, "generated_tokens": 600, "thinking": "Checking invariant A.\nChecking invariant B."},
            ]
            pf.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            health = self.mod.analyze_cot_health([pf], max_tokens=8192)
            self.assertEqual(health["total_tasks"], 4)
            self.assertEqual(health["empty_think_count"], 1)
            self.assertEqual(health["cap_trunc_count"], 1)
            self.assertEqual(health["loop_rep_count"], 1)
            self.assertAlmostEqual(health["finished_precision"], 2 / 3, places=3)

    def _passing_metrics(self) -> dict:
        return {
            "polyglot_passed": 9, "polyglot_total": 16,
            "base_retention_passed": 20, "base_retention_total": 24,
            "alien_oss_passed": 14, "alien_oss_total": 50,
            "wave31_passed": 7, "wave31_total": 12,
            "num_subtracks_beat_zero": 17, "num_subtracks_total": 21,
            "cot_health": {
                "total_tasks": 36, "telemetry_tasks": 36, "empty_think_pct": 0.0,
                "cap_trunc_pct": 0.08, "loop_rep_pct": 0.02,
            },
        }

    def test_gate_rejects_missing_partial_or_impossible_metrics(self) -> None:
        good = self._passing_metrics()
        self.assertTrue(self.mod.evaluate_gate_verdict(good, phase="rl")[0])
        # AlienLangBench is an OOD control diagnostic and does NOT block core computational promotion
        self.assertTrue(self.mod.evaluate_gate_verdict({**good, "alien_oss_passed": 9}, phase="rl")[0])
        for bad in (
            {}, {**good, "polyglot_passed": 17}, {**good, "wave31_total": 0},
            {**good, "base_retention_passed": 10}, {**good, "num_subtracks_total": 20},
            {**good, "cot_health": {}},
            {**good, "cot_health": {**good["cot_health"], "telemetry_tasks": 35}},
            {**good, "cot_health": {**good["cot_health"], "empty_think_pct": 0.15}},
        ):
            with self.subTest(bad=bad):
                self.assertFalse(self.mod.evaluate_gate_verdict(bad)[0])

    def test_summary_count_is_required(self) -> None:
        metrics = {}
        self.mod._record_accuracy(metrics, "wave31", passed=7, count=12, expected_count=12)
        self.assertAlmostEqual(metrics["wave31_acc"], 7 / 12)
        with self.assertRaises(ValueError):
            self.mod._record_accuracy(metrics, "wave31", passed=7, count=None, expected_count=12)

    def test_full_cli_uses_oss_and_current_summary_schema(self) -> None:
        def mock_evaluator(cmd, _env, _label):
            out = Path(cmd[cmd.index("--output-dir") + 1])
            out.mkdir()
            tool = Path(cmd[1]).name
            records = 0
            if tool == "eval-polyglot-bench.py":
                summary = {"overall": {"successes": 8, "executions": 16}}
            elif tool == "eval-wave26-29-suite.py":
                summary = {"by_suite": {
                    "wave30b": {"count": 12, "passed": 10},
                    "wave34": {"count": 12, "passed": 10},
                    "wave31": {"count": 12, "passed": 7},
                }}
                records = 36
            elif tool == "eval-alien-lang-bench.py":
                self.assertEqual(cmd[cmd.index("--pillars") + 1], "esoteric_oss")
                self.assertIn("--with-lang-spec", cmd)
                summary = {"by_pillar": {"esoteric_oss": {"count": 50, "passed": 14}}}
                records = 50
            else:
                self.assertEqual(tool, "eval-tinker-num.py")
                summary = {
                    "eval_num_summary": {str(i): {"count": 4, "loss": 0.1} for i in range(21)},
                    "zero_baseline_summary": {str(i): {"count": 4, "loss": 0.2} for i in range(21)},
                }
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            if records:
                row = json.dumps({"think_chars": 40, "loop_top_line_cnt": 1, "gen_tokens": 400})
                (out / "results.jsonl").write_text((row + "\n") * records, encoding="utf-8")

        with tempfile.TemporaryDirectory() as td, patch.object(self.mod, "_run_subproc", mock_evaluator), patch("builtins.print"):
            status = self.mod.main(["--output-dir", td])
            result = json.loads((Path(td) / "canary_gate.json").read_text(encoding="utf-8"))
            self.assertEqual(status, 0)
            self.assertTrue(result["passed"])
            self.assertAlmostEqual(result["metrics"]["base_retention_acc"], 20 / 24)
            self.assertAlmostEqual(result["metrics"]["wave31_acc"], 7 / 12)

    def test_phase2_promotion_requires_passing_report_for_same_checkpoint(self) -> None:
        from tinker_js.canary_gate import require_passing_canary

        run = "tinker://canary-test:train:0"
        training = f"{run}/weights/stage17-final-000080"
        sampler = f"{run}/sampler_weights/stage17-final-000080"
        report = {
            "model": "inkling", "checkpoint": sampler, "phase": "bootstrap", "passed": True,
            "metrics": self._passing_metrics(),
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "canary_gate.json"
            with self.assertRaises(ValueError):
                require_passing_canary(path, model="inkling", initial_checkpoint=None)
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(require_passing_canary(path, model="inkling", initial_checkpoint=training), (training, sampler))
            with self.assertRaises(ValueError):
                require_passing_canary(path, model="inkling", initial_checkpoint=f"{run}/weights/other")
            with self.assertRaises(ValueError):
                require_passing_canary(path, model="other", initial_checkpoint=None)
            path.write_text(json.dumps({**report, "metrics": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                require_passing_canary(path, model="inkling", initial_checkpoint=None)

    def test_analyze_cot_health_respects_explicit_state_note_truncated_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "results.jsonl"
            rows = [
                # Clean 2-segment <state_note> completion exceeding single-segment 8192 total tokens -> NOT truncated!
                {"passed": True, "gen_tokens": 9600, "truncated": False, "think_chars": 4000, "loop_top_line_cnt": 2},
                # Explicitly truncated segment -> IS truncated!
                {"passed": False, "gen_tokens": 8192, "truncated": True, "think_chars": 5000, "loop_top_line_cnt": 9},
                # Legacy record without explicit `truncated` key -> falls back to gen_tokens >= max_tokens - 16
                {"passed": False, "gen_tokens": 8192, "think_chars": 3000, "loop_top_line_cnt": 1},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            cot = self.mod.analyze_cot_health([p], max_tokens=8192)
            self.assertEqual(cot["total_tasks"], 3)
            self.assertEqual(cot["cap_trunc_count"], 2)
            self.assertEqual(cot["finished_total"], 1)
            self.assertEqual(cot["finished_passed"], 1)
            self.assertEqual(cot["loop_rep_count"], 1)


if __name__ == "__main__":
    unittest.main()
