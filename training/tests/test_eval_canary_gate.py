"""Unit tests for the mandatory 5-pillar Canary Gate (`tools/eval-canary-gate.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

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

    def test_gate_verdict_blocks_empty_thinking_and_passes_healthy_checkpoint(self) -> None:
        bad_metrics = {
            "polyglot_acc": 0.50,
            "base_retention_acc": 0.85,
            "alien_pillar_b_acc": 0.52,
            "wave31_acc": 0.42,
            "num_subtracks_beat_zero": 16,
            "cot_health": {"total_tasks": 72, "empty_think_pct": 0.15, "cap_trunc_pct": 0.05, "loop_rep_pct": 0.0},
        }
        ok_bad, _checks = self.mod.evaluate_gate_verdict(bad_metrics, phase="bootstrap")
        self.assertFalse(ok_bad)

        good_metrics = {
            "polyglot_acc": 0.56,
            "base_retention_acc": 0.88,
            "alien_pillar_b_acc": 0.53,
            "wave31_acc": 0.42,
            "num_subtracks_beat_zero": 17,
            "cot_health": {"total_tasks": 72, "empty_think_pct": 0.0, "cap_trunc_pct": 0.08, "loop_rep_pct": 0.02},
        }
        ok_good, _checks2 = self.mod.evaluate_gate_verdict(good_metrics, phase="rl")
        self.assertTrue(ok_good)


if __name__ == "__main__":
    unittest.main()
