from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.multimodal_stage17 import compute_num_subtrack_weights, sample_stratified_num_batch
from tinker_js.runner import _extract_message_thinking_tail, _messages_declare_tool
from tinker_multimodal.transform_env import TransformRepoEnv


class Stage10ForensicFixesTests(unittest.TestCase):
    def test_messages_declare_tool_detects_handover(self) -> None:
        msgs_without = [
            {"role": "system", "content": "sys"},
            {
                "role": "tool_declare",
                "content": json.dumps([{"type": "function", "function": {"name": "dom.commit"}}]),
            },
        ]
        self.assertFalse(_messages_declare_tool(msgs_without, "context.handover"))
        self.assertTrue(_messages_declare_tool(msgs_without, "dom.commit"))

        msgs_with = [
            {"role": "system", "content": "sys"},
            {
                "role": "tool_declare",
                "content": json.dumps(
                    [
                        {"type": "function", "function": {"name": "dom.commit"}},
                        {"type": "function", "function": {"name": "context.handover"}},
                    ]
                ),
            },
        ]
        self.assertTrue(_messages_declare_tool(msgs_with, "context.handover"))

    def test_extract_message_thinking_tail_handles_list_and_raw_control_tokens(self) -> None:
        msg_list = {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "x" * 200 + "HELLO_WASM998877 -> 1006"}],
        }
        tail = _extract_message_thinking_tail(msg_list, max_chars=40)
        self.assertIn("HELLO_WASM998877 -> 1006", tail)
        self.assertLessEqual(len(tail), 40)

        msg_raw = {
            "role": "assistant",
            "content": "<|message_model|><|content_thinking|>step1\ncomputed=42<|content_text|>",
        }
        self.assertEqual(_extract_message_thinking_tail(msg_raw, max_chars=100), "step1\ncomputed=42")

    def test_transform_env_tool_call_inside_thinking_code_load_alias_and_proportional_read_budget(self) -> None:
        from training.tests.test_large_repo_ergonomics import _make_transform_row

        row = _make_transform_row()
        row["verifier"]["target_contract"]["entry"] = "advance.ir.json"
        with tempfile.TemporaryDirectory() as td:
            env = TransformRepoEnv(row, artifact_dir=Path(td), max_turns=32)
            try:
                src_files = sorted(str(p.relative_to(env.workspace_dir / "src")) for p in (env.workspace_dir / "src").rglob("*") if p.is_file())
                sample_path = f"src://{src_files[0]}"

                # 1) Tool call mistakenly placed inside thinking with empty visible text
                res1 = env.step(
                    "",
                    thinking=f'<tool_call>\n{{"name": "code.load", "arguments": {{"requests": [{{"path": "{sample_path}"}}]}}}}\n</tool_call>',
                    truncated=False,
                )
                self.assertIn("tool_call_inside_thinking", str(res1.tool_result.get("error") or ""))
                self.assertFalse(res1.done)

                # 2) Bridge-style `code.load` alias maps cleanly to `repo.read`
                res2 = env.step(
                    f'<tool_call>\n{{"name": "code.load", "arguments": {{"requests": [{{"path": "{sample_path}"}}]}}}}\n</tool_call>',
                    thinking="reading source file",
                )
                self.assertTrue(res2.tool_result.get("ok"), f"code.load alias failed: {res2.tool_result}")
                self.assertTrue(res2.tool_result["results"][0]["ok"], f"inner read failed: {res2.tool_result}")

                # 3) Proportional read budget for max_turns=32 allows >10 reads (up to 16) before blocking
                for _ in range(11):
                    r_rd = env.step(
                        f'<tool_call>\n{{"name": "repo.read", "arguments": {{"path": "{sample_path}"}}}}\n</tool_call>',
                        thinking="inspecting",
                    )
                    self.assertNotEqual(r_rd.tool_result.get("error"), "read_budget_exceeded_write_now")
            finally:
                env.close()

    def test_failure_weighted_tinker_num_sampling(self) -> None:
        rng = np.random.default_rng(42)
        pool = []
        for sub in ("track_a/linear_system", "track_c/dct_rgb", "track_d/ml_mlp_hypernet"):
            for i in range(40):
                pool.append((SimpleNamespace(sub_full=sub, id=f"{sub}-{i}"), i))

        wts = compute_num_subtrack_weights(
            {
                "track_a/linear_system": 1.69,    # 3.5x
                "track_c/dct_rgb": 0.83,          # 1.0x
                "track_d/ml_mlp_hypernet": 0.71,  # 1.0x
            }
        )
        self.assertEqual(wts["track_a/linear_system"], 3.5)
        self.assertEqual(wts["track_c/dct_rgb"], 1.0)

        counts = {"track_a/linear_system": 0, "track_c/dct_rgb": 0, "track_d/ml_mlp_hypernet": 0}
        with mock.patch("tinker_js.multimodal_stage17.num_task_track_name", side_effect=lambda t: t.sub_full):
            for _ in range(300):
                batch = sample_stratified_num_batch(pool, 2, rng, subtrack_weights=wts)
                for item in batch:
                    counts[item[0].sub_full] += 1
        # Hard outlier gets focused draws while passing subtracks retain solid replay
        self.assertGreater(counts["track_a/linear_system"], counts["track_c/dct_rgb"] * 1.35)
        self.assertGreater(counts["track_c/dct_rgb"], 100)


if __name__ == "__main__":
    unittest.main()
