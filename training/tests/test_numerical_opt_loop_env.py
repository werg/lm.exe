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

    def test_live_bubblewrap_locked_driver_and_multimodal_tool_obs(self) -> None:
        starter_py = "def apply_precond(diag, r):\n    return list(r)\n"
        good_py = "def apply_precond(diag, r):\n    return [ri / di for di, ri in zip(diag, r)]\n"
        hack_py = "def apply_precond(diag, r):\n    return [0.0 for _ in r]\n"
        driver_py = (
            "import json, math, sys\n"
            "import precond\n"
            "data = json.loads(sys.stdin.read())\n"
            "diag = data['diag']; b = data['b']; tol = data['tol']\n"
            "n = len(b); x = [0.0] * n; r = list(b)\n"
            "bnorm = math.sqrt(sum(v * v for v in b))\n"
            "z = precond.apply_precond(diag, r); p = list(z)\n"
            "rz = sum(a * c for a, c in zip(r, z))\n"
            "curve = [1.0]\n"
            "iters = 0\n"
            "for k in range(1, 200):\n"
            "    iters = k\n"
            "    ap = [diag[i] * p[i] for i in range(n)]\n"
            "    pap = sum(p[i] * ap[i] for i in range(n))\n"
            "    if abs(pap) < 1e-30:\n"
            "        break\n"
            "    alpha = rz / pap\n"
            "    x = [x[i] + alpha * p[i] for i in range(n)]\n"
            "    r = [r[i] - alpha * ap[i] for i in range(n)]\n"
            "    rel = math.sqrt(sum(v * v for v in r)) / bnorm\n"
            "    curve.append(rel)\n"
            "    if rel <= tol:\n"
            "        break\n"
            "    z = precond.apply_precond(diag, r)\n"
            "    rz_new = sum(a * c for a, c in zip(r, z))\n"
            "    beta = rz_new / max(abs(rz), 1e-30)\n"
            "    p = [z[i] + beta * p[i] for i in range(n)]\n"
            "    rz = rz_new\n"
            "true_res = math.sqrt(sum((diag[i] * x[i] - b[i]) ** 2 for i in range(n))) / bnorm\n"
            "print(json.dumps({'rel_residual': true_res, 'iters': iters, 'residual_curve': curve}))\n"
        )
        pub_in = base64.b64encode(json.dumps({"diag": [float(1 + i * i) for i in range(1, 25)], "b": [1.0] * 24, "tol": 1e-7}).encode()).decode()
        priv_in = base64.b64encode(json.dumps({"diag": [float(1 + 3 * i * i) for i in range(1, 33)], "b": [float(i % 5 + 1) for i in range(32)], "tol": 1e-7}).encode()).decode()
        pub_out = base64.b64encode(json.dumps({"rel_residual": 0.0, "target_tol": 1e-6}).encode()).decode()
        row = {
            "id": "unit-num-live-bwrap",
            "prompt": "Implement a Jacobi preconditioner in dst://precond.py.",
            "source_cmd": {"language": "python", "entry": "precond.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
            "verifier": {
                "kind": KIND,
                "numerical_opt": {
                    "mode": "preconditioner_warmstart",
                    "target_tol": 1e-6,
                    "baseline_iters": 40,
                    "locked_driver": {"_verify_driver.py": driver_py},
                    "driver_contract": {"language": "python", "entry": "_verify_driver.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
                },
                "workspace_files": {"precond.py": starter_py},
                "target_contract": {"language": "python", "entry": "precond.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
                "public_cases": [{"argv": [], "stdin": pub_in, "expected": {"exit": 0, "stdout": pub_out, "stderr": ""}}],
                "private_cases": [{"argv": [], "stdin": priv_in, "expected": {"exit": 0, "stdout": pub_out, "stderr": ""}}],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            env = create_interactive_env(row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=8)
            try:
                # 1. Negative fast-garbage check via live Bubblewrap
                env.step(f'<write_file path="dst://precond.py">\n{hack_py}\n</write_file>')
                t_bad = env.step('<tool_call>\n{"name": "repo.run_test", "arguments": {}}\n</tool_call>')
                self.assertFalse(t_bad.tool_result["passed"])
                self.assertEqual(t_bad.tool_result["numeric_reward"]["optimization_bonus"], 0.0)
                # 2. Gold Jacobi preconditioner via live Bubblewrap -> renders PNG + upgrades observation to multimodal
                env.step(f'<write_file path="dst://precond.py">\n{good_py}\n</write_file>')
                t_good = env.step('<tool_call>\n{"name": "repo.run_test", "arguments": {}}\n</tool_call>')
                self.assertTrue(t_good.tool_result["passed"])
                self.assertGreater(t_good.tool_result["score"], 1.35)
                self.assertIn("diagnostic_image_path", t_good.tool_result)
                self.assertTrue(Path(t_good.tool_result["diagnostic_image_path"]).is_file())
                self.assertIsInstance(t_good.observation_message["content"], list)
                self.assertEqual(t_good.observation_message["content"][0]["type"], "image_path")
                # 3. Final submission grades public + private live
                fin = env.step("Implemented exact Jacobi preconditioner; all convergence checks passed.")
                self.assertTrue(fin.done)
                self.assertTrue(fin.passed)
                self.assertGreater(fin.reward, 1.35)
                self.assertGreater(fin.metrics["score"], 1.35)
            finally:
                env.close()

    def test_build_native_static_rust_elf(self) -> None:
        import shutil
        from tinker_multimodal import transform_cli

        if not shutil.which("rustc"):
            self.skipTest("rustc unavailable")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "main.rs").write_text(
                'use std::io::{self, Read};\n'
                'fn main() {\n'
                '    let mut s = String::new();\n'
                '    io::stdin().read_to_string(&mut s).unwrap();\n'
                '    let n: f64 = s.trim().parse().unwrap_or(0.0);\n'
                '    println!("{:.6}", n * n + 1.0);\n'
                '}\n',
                encoding="utf-8",
            )
            target = {
                "language": "rust",
                "entry": "main.rs",
                "build_cmd": [
                    "/usr/bin/rustc",
                    "-O",
                    "-C",
                    "target-feature=+crt-static",
                    "-C",
                    "relocation-model=static",
                    "-C",
                    "strip=symbols",
                    "main.rs",
                    "-o",
                    "/out/program",
                ],
                "run_interface": {"kind": "cli", "exports": []},
            }
            binary = transform_cli.build_native(root, target)
            self.assertGreater(len(binary), 1024)
            case = {
                "argv": [],
                "stdin": base64.b64encode(b"3.5\n").decode(),
                "expected": {
                    "exit": 0,
                    "stdout": base64.b64encode(b"13.250000\n").decode(),
                    "stderr": "",
                },
            }
            actual, _elapsed = transform_cli.observe(case, binary)
            self.assertEqual(actual["exit"], 0)
            self.assertEqual(base64.b64decode(actual["stdout"]), b"13.250000\n")
            case["expected"]["world_sha256"] = actual["world_sha256"]
            res = transform_cli.verify_cases(binary, [case], public_feedback=True, performance=None, identity={"binary_bytes": len(binary)})
            self.assertTrue(res["passed"], res)


if __name__ == "__main__":
    unittest.main()
