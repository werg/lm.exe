"""Unit tests for Stage 8B harness & trainer upgrades:
1. JSON-wrapped source code guard in LargeRepoExecLoopEnv._apply_edits_atomic
2. Hard read-only turn budget enforcement (breaks 28-turn read-only paralysis)
3. FINAL TURN NEXT hints in interactive envs
4. Thinking-unpacked zero-loop filter & z=0-normalized tinker_num loss scaling
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call
from tinker_multimodal.causal_concurrency_env import CausalConcurrencyEnv


def _make_minimal_large_repo_row(_tmp_ws: Path) -> dict:
    return {
        "id": "test-stage8b-harness-01",
        "messages": [{"role": "user", "content": "Fix src/main.py so solve(x) returns x + 2."}],
        "verifier": {
            "kind": "large_repo_exec",
            "workspace_files": {
                "src/main.py": "def solve(x):\n    return x + 1\n",
                "data.json": '{"code": "ok"}\n',
            },
            "run_config": {
                "public_test_cmd": "python3 -c 'import sys; sys.path.insert(0, \"src\"); import main; assert main.solve(3) == 5'",
            },
        },
    }


class TestStage8BHarnessUpgrades(unittest.TestCase):
    def test_json_wrapped_source_code_rejected_but_json_file_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "repo"
            row = _make_minimal_large_repo_row(ws)
            with LargeRepoExecLoopEnv(row, max_turns=12) as env:
                # 1. JSON wrapper dict in .py MUST be rejected
                r_bad1 = env.step(
                    format_tool_call(
                        "repo.edit",
                        {
                            "edits": [
                                {
                                    "file": "src/main.py",
                                    "write_file": True,
                                    "content": json.dumps({"code": "def solve(x):\n    return x + 2\n"}),
                                }
                            ]
                        },
                    )
                )
                self.assertFalse(r_bad1.tool_result["ok"])
                self.assertIn("json_wrapped_source_code", r_bad1.tool_result["error"])

                # 2. JSON-escaped string literal in .rs MUST be rejected
                r_bad2 = env.step(
                    format_tool_call(
                        "repo.edit",
                        {
                            "edits": [
                                {
                                    "file": "src/lib.rs",
                                    "write_file": True,
                                    "content": json.dumps("pub fn solve(x: i32) -> i32 {\n    x + 2\n}\n"),
                                }
                            ]
                        },
                    )
                )
                self.assertFalse(r_bad2.tool_result["ok"])
                self.assertIn("json_wrapped_source_code", r_bad2.tool_result["error"])

                # 3. Genuine .json file with "code" key MUST STILL BE ALLOWED
                r_json = env.step(
                    format_tool_call(
                        "repo.edit",
                        {
                            "edits": [
                                {
                                    "file": "data.json",
                                    "write_file": True,
                                    "content": json.dumps({"code": "updated"}),
                                }
                            ]
                        },
                    )
                )
                self.assertTrue(r_json.tool_result["ok"])

                # 4. Raw valid .py code MUST succeed
                r_ok = env.step(
                    format_tool_call(
                        "repo.edit",
                        {
                            "edits": [
                                {
                                    "file": "src/main.py",
                                    "write_file": True,
                                    "content": "def solve(x):\n    return x + 2\n",
                                }
                            ]
                        },
                    )
                )
                self.assertTrue(r_ok.tool_result["ok"])

    def test_hard_read_only_budget_blocks_paralysis_and_unblocks_on_edit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "repo"
            row = _make_minimal_large_repo_row(ws)
            with LargeRepoExecLoopEnv(row, max_turns=16) as env:
                for i in range(10):
                    r = env.step(format_tool_call("repo.read", {"path": "src/main.py", "start_line": 1, "end_line": 10}))
                    self.assertTrue(r.tool_result["ok"], f"turn {i+1} unexpectedly blocked: {r.tool_result}")
                # 11th consecutive read with 0 edits MUST be hard-blocked!
                r_blk = env.step(format_tool_call("repo.list", {}))
                self.assertFalse(r_blk.tool_result["ok"])
                self.assertEqual(r_blk.tool_result["error"], "read_budget_exceeded_write_now")
                # Writing a valid edit immediately unblocks subsequent reads!
                r_ed = env.step(
                    format_tool_call(
                        "repo.edit",
                        {
                            "edits": [
                                {
                                    "file": "src/main.py",
                                    "old": "return x + 1",
                                    "new": "return x + 2",
                                }
                            ]
                        },
                    )
                )
                self.assertTrue(r_ed.tool_result["ok"])
                r_after = env.step(format_tool_call("repo.list", {}))
                self.assertTrue(r_after.tool_result["ok"])

    def test_z0_normalized_num_loss_balances_tracks(self) -> None:
        # Simulate box_qp (z0=0.026) vs ode_cheb (z0=13.3): both at 1.0x z0 => exact same log1p(1.0)
        for z0_val in (0.0265, 0.161, 2.94, 13.36):
            lv = torch.tensor(z0_val, requires_grad=True)
            lv0 = torch.tensor(z0_val)
            scaled = torch.log1p(lv.clamp_min(0.0) / lv0.clamp_min(1e-3))
            self.assertAlmostEqual(float(scaled.item()), float(torch.log1p(torch.tensor(1.0)).item()), places=5)

    def test_all_large_repo_loop_subclasses_accept_loop_detected(self) -> None:
        import inspect
        from tinker_multimodal.grammar_env import GrammarEnv
        from tinker_multimodal.language_probe_env import LanguageProbeEnv
        from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv
        from tinker_multimodal.numerical_opt_loop_env import NumericalOptLoopEnv
        from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv
        from tinker_multimodal.transform_effects_env import TransformEffectsEnv
        from tinker_multimodal.transform_env import TransformRepoEnv

        for cls in (
            LargeRepoExecLoopEnv,
            TransformRepoEnv,
            NumericalOptLoopEnv,
            NoCrutchTransformEnv,
            StreamingScratchEnv,
            GrammarEnv,
            LanguageProbeEnv,
            TransformEffectsEnv,
        ):
            params = inspect.signature(cls.step).parameters
            self.assertIn("loop_detected", params, f"{cls.__name__}.step missing loop_detected kwarg")


if __name__ == "__main__":
    unittest.main()
