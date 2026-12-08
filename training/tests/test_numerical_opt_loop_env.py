"""Unit & live Bubblewrap tests for Engine-1 `NumericalOptLoopEnv`."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.numerical_opt_loop_env import (
    KIND,
    NumericalOptLoopEnv,
    compute_numerical_opt_reward,
    render_numerical_diagnostic_png,
)


class TestNumericalOptLoopEnv(unittest.TestCase):
    def test_continuous_reward_monotonic_and_hacking_proof(self) -> None:
        # 1. Monotonic log-residual accuracy shaping before passing
        r_bad = compute_numerical_opt_reward({"rel_residual": 1e-1}, target_tol=1e-6)
        r_mid = compute_numerical_opt_reward({"rel_residual": 1e-3}, target_tol=1e-6)
        r_near = compute_numerical_opt_reward({"rel_residual": 1e-5}, target_tol=1e-6)
        r_pass = compute_numerical_opt_reward({"rel_residual": 1e-7}, target_tol=1e-6)
        self.assertFalse(r_bad["passed"])
        self.assertFalse(r_near["passed"])
        self.assertTrue(r_pass["passed"])
        self.assertLess(r_bad["score"], r_mid["score"])
        self.assertLess(r_mid["score"], r_near["score"])
        self.assertLess(r_near["score"], r_pass["score"])
        self.assertEqual(r_pass["score"], 1.0)

        # 2. Reward-hacking guard: 100x speedup or 1 iter on INACCURATE output gets 0.0 bonus & passed=False!
        hack = compute_numerical_opt_reward(
            {"rel_residual": 0.5, "iters": 1, "speedup": 100.0},
            mode="preconditioner_warmstart",
            target_tol=1e-6,
            baseline_iters=200,
        )
        self.assertFalse(hack["passed"])
        self.assertEqual(hack["optimization_bonus"], 0.0)

        # 3. Preconditioner iteration reduction bonus (gated on accuracy)
        p_slow = compute_numerical_opt_reward(
            {"rel_residual": 1e-8, "iters": 180},
            mode="preconditioner_warmstart",
            target_tol=1e-6,
            baseline_iters=200,
        )
        p_fast = compute_numerical_opt_reward(
            {"rel_residual": 1e-8, "iters": 20},
            mode="preconditioner_warmstart",
            target_tol=1e-6,
            baseline_iters=200,
        )
        self.assertTrue(p_slow["passed"] and p_fast["passed"])
        self.assertGreater(p_fast["score"], p_slow["score"])
        self.assertGreater(p_fast["score"], 1.4)

        # 4. F1 numerical specializer speedup gate & smooth log2 bonus
        s_miss = compute_numerical_opt_reward(
            {"accuracy_passed": True, "speedup": 1.5},
            mode="numerical_f1_specializer",
            min_speedup=2.0,
        )
        s_hit = compute_numerical_opt_reward(
            {"accuracy_passed": True, "speedup": 8.0},
            mode="numerical_f1_specializer",
            min_speedup=2.0,
        )
        self.assertFalse(s_miss["passed"])
        self.assertTrue(s_hit["passed"])
        self.assertGreater(s_hit["score"], 1.35)

        # 5. ULP stability repair bonus
        u_good = compute_numerical_opt_reward(
            {"accuracy_passed": True, "max_ulp": 1.0},
            mode="ulp_stability_repair",
            baseline_ulp=1024.0,
        )
        self.assertTrue(u_good["passed"])
        self.assertAlmostEqual(u_good["score"], 1.4, places=3)

    def test_visual_residual_png_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "diag.png"
            rendered = render_numerical_diagnostic_png(
                {
                    "residual_curve": [1.0, 0.3, 0.05, 1e-3, 2e-6],
                    "spectrum": [10.0, 4.0, 1.2, 0.1, 0.01],
                    "error_grid": [[0.0, 0.2, 0.8], [0.1, 0.5, 0.9], [0.05, 0.1, 0.3]],
                },
                out,
                title="Test Residual + Spectrum + 2D Error",
            )
            self.assertEqual(rendered, out)
            self.assertTrue(out.is_file())
            with Image.open(out) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.size[0], 700)
                self.assertGreater(im.size[1], 200)

    def test_multi_env_dispatch_and_multimodal_observation_upgrade(self) -> None:
        # Minimal live TransformRepoEnv-compatible numerical_opt_loop row
        src_py = (
            "import json, sys\n"
            "payload = json.loads(sys.stdin.read())\n"
            "x = payload['b'] / payload['a']\n"
            "print(json.dumps({'x': x, 'rel_residual': 0.0, 'iters': 5, 'residual_curve': [1.0, 0.1, 1e-4, 1e-8]}))\n"
        )
        case_in = base64.b64encode(b'{"a": 4.0, "b": 12.0}').decode("ascii")
        case_out = base64.b64encode(
            json.dumps({"x": 3.0, "rel_residual": 0.0, "iters": 5, "residual_curve": [1.0, 0.1, 1e-4, 1e-8]}).encode("utf-8")
        ).decode("ascii")
        row = {
            "id": "unit-num-opt-loop",
            "prompt": "Implement a fast accurate linear solver in dst://solver.py.",
            "source_cmd": {"language": "python", "entry": "solver.py", "build_cmd": [], "run_interface": {"kind": "cli"}},
            "verifier": {
                "kind": KIND,
                "numerical_opt": {
                    "mode": "preconditioner_warmstart",
                    "target_tol": 1e-6,
                    "baseline_iters": 100,
                },
                "workspace_files": {"solver.py": src_py},
                "target_contract": {"language": "python", "entry": "solver.py", "build_cmd": [], "run_interface": {"kind": "cli"}},
                "public_cases": [{"argv": [], "stdin": case_in, "stdout_codec": "json", "expected": {"exit": 0, "stdout": case_out, "stderr": ""}}],
                "private_cases": [{"argv": [], "stdin": case_in, "stdout_codec": "json", "expected": {"exit": 0, "stdout": case_out, "stderr": ""}}],
            },
        }
        self.assertEqual(classify_interactive_env(row), "large_repo_loop")
        with tempfile.TemporaryDirectory() as td:
            env = create_interactive_env(row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=6)
            self.assertIsInstance(env, NumericalOptLoopEnv)
            try:
                # Attach diagnostic metrics directly through _apply_numerical_scoring & multimodal step upgrade
                r_edit = env.step(f'<write_file path="dst://solver.py">\n{src_py}\n</write_file>')
                self.assertTrue(r_edit.tool_result.get("ok"))
                # Simulate structured numeric test result with residual_curve -> verifies multimodal image_path upgrade!
                scored = env._apply_numerical_scoring(
                    {
                        "ok": True,
                        "passed": True,
                        "numeric_metrics": {
                            "rel_residual": 1e-9,
                            "iters": 5,
                            "residual_curve": [1.0, 0.1, 1e-4, 1e-9],
                        },
                    },
                    is_public=True,
                )
                self.assertTrue(scored["passed"])
                self.assertGreater(scored["score"], 1.45)
                self.assertIn("diagnostic_image_path", scored)
                self.assertTrue(Path(scored["diagnostic_image_path"]).is_file())
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
