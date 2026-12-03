"""Unit tests for `tools/filter-best-optimality-distill.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "tools" / "filter-best-optimality-distill.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("filter_best_optimality_distill", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFilterBestOptimalityDistill(unittest.TestCase):
    def test_selects_highest_optimality_clean_trajectory_per_task(self) -> None:
        mod = _load_mod()
        rows = [
            # Task A: suboptimal feasible (0.76), optimal (1.02), truncated high score (rejected!), failed (rejected!)
            {"id": "a1", "task_id": "t_a", "passed": True, "score": 0.76, "reward": 0.93, "generated_tokens": 900, "truncated": False, "loop_detected": False, "messages": []},
            {"id": "a2", "task_id": "t_a", "passed": True, "score": 1.02, "reward": 1.05, "generated_tokens": 1100, "truncated": False, "loop_detected": False, "messages": []},
            {"id": "a3", "task_id": "t_a", "passed": True, "score": 1.20, "reward": 0.40, "generated_tokens": 8192, "truncated": True, "loop_detected": False, "messages": []},
            {"id": "a4", "task_id": "t_a", "passed": False, "score": 0.90, "reward": 0.45, "generated_tokens": 700, "truncated": False, "loop_detected": False, "messages": []},
            # Task B: tie on score/reward -> shorter clean trace wins
            {"id": "b1", "task_id": "t_b", "passed": True, "score": 1.00, "reward": 1.00, "generated_tokens": 2400, "truncated": False, "loop_detected": False, "messages": []},
            {"id": "b2", "task_id": "t_b", "passed": True, "score": 1.00, "reward": 1.00, "generated_tokens": 1200, "truncated": False, "loop_detected": False, "messages": []},
            # Task C: below min_score threshold
            {"id": "c1", "task_id": "t_c", "passed": True, "score": 0.50, "reward": 0.85, "generated_tokens": 800, "truncated": False, "loop_detected": False, "messages": []},
        ]
        out, stats = mod.filter_best_optimality_trajectories(rows, top_k_per_task=1, min_score=0.70)
        self.assertEqual([r["id"] for r in out], ["a2", "b2"])
        self.assertEqual(stats["unique_tasks_kept"], 2)
        self.assertEqual(stats["rejected_hygiene"], 2)
        self.assertEqual(stats["rejected_below_min_score"], 1)
        self.assertAlmostEqual(stats["mean_selected_score"], 1.01, places=4)


if __name__ == "__main__":
    unittest.main()
