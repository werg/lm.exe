"""Unit & live multi-turn tests for `CompositionalLoopEnv` (Wave 29C Track 1)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import (  # noqa: E402
    extract_tml_thinking_and_text,
    load_weighted_sft_pool,
)
from tinker_multimodal.comp_env import (  # noqa: E402
    COMP_LOOP_KIND_TO_TOOL,
    CompositionalLoopEnv,
)
from tinker_multimodal.multi_env import (  # noqa: E402
    classify_interactive_env,
    create_interactive_env,
)
import wave29c_compositional_workflows as w29c  # noqa: E402


_EVAL_JSONL = _REPO_ROOT / "runs" / "wave29c-compositional-workflows" / "eval.jsonl"
_STAGE19_CFG = _REPO_ROOT / "training" / "configs" / "inkling-v15-stage19-joint-rl.json"


def _load_eval_rows() -> list[dict]:
    return [json.loads(ln) for ln in _EVAL_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _gold_assistant_turns(row: dict) -> list[tuple[str | None, str]]:
    out: list[tuple[str | None, str]] = []
    for m in row.get("messages") or []:
        if m.get("role") == "assistant":
            out.append(extract_tml_thinking_and_text(m))
    return out


class TestCompositionalLoopEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eval_rows = _load_eval_rows()

    def _row_by_kind(self, kind: str) -> dict:
        return next(r for r in self.eval_rows if (r.get("verifier") or {}).get("kind") == kind)

    def test_multi_env_classification_and_factory(self) -> None:
        for kind in ("comp_pose_closed_loop", "comp_shader_closed_loop", "comp_dsp_closed_loop"):
            row = self._row_by_kind(kind)
            self.assertEqual(classify_interactive_env(row), "comp_loop")
            with tempfile.TemporaryDirectory(prefix="test_comp_factory_") as td:
                with create_interactive_env(row, artifact_dir=Path(td), max_turns=5) as env:
                    self.assertIsInstance(env, CompositionalLoopEnv)
                    self.assertEqual(env.expected_tool, COMP_LOOP_KIND_TO_TOOL[kind])

        for single_kind in (
            "comp_db_browser_reload",
            "comp_midrun_fs_cli",
            "comp_midrun_gdb_x86",
            "comp_midrun_iverilog_vcd",
        ):
            row = self._row_by_kind(single_kind)
            self.assertIsNone(classify_interactive_env(row))
            with self.assertRaises(ValueError):
                create_interactive_env(row)

    def test_live_gold_replay_all_three_track1_domains(self) -> None:
        expected_metric_keys = {
            "comp_pose_closed_loop": ("ssim", "iou", "l1", "quadrant_l1", "score", "passed"),
            "comp_shader_closed_loop": ("ssim", "l1", "quadrant_l1", "rgb_mean_err", "score", "passed"),
            "comp_dsp_closed_loop": ("snr_db", "fft_rel_l2", "subband_db_err", "score", "passed"),
        }

        for kind, req_keys in expected_metric_keys.items():
            row = self._row_by_kind(kind)
            turns = _gold_assistant_turns(row)
            self.assertEqual(len(turns), 3, f"Expected 3 gold turns for {kind}")

            with tempfile.TemporaryDirectory(prefix=f"test_comp_{kind}_") as td:
                with create_interactive_env(row, artifact_dir=Path(td), max_turns=5, obs_role="tool") as env:
                    # Turn 1: initial estimate tool call (must render feedback PNG and fail final threshold)
                    s1 = env.step(turns[0][1], thinking=turns[0][0])
                    self.assertEqual(s1.turn, 1)
                    self.assertTrue(s1.is_tool_call)
                    self.assertEqual(s1.tool_name, COMP_LOOP_KIND_TO_TOOL[kind])
                    self.assertFalse(s1.done)
                    self.assertFalse(s1.passed)
                    for k in req_keys:
                        self.assertIn(k, s1.tool_result, f"{kind} turn 1 missing metric {k}")
                    img1 = Path(s1.tool_result["image_path"])
                    self.assertTrue(img1.is_file(), f"Missing turn-1 feedback image: {img1}")
                    with Image.open(img1) as im:
                        self.assertGreater(im.width, 64)
                        self.assertGreater(im.height, 64)
                    self.assertIsNotNone(s1.observation_message)
                    self.assertEqual(s1.observation_message["role"], "tool")
                    self.assertEqual(len(env.theta_history), 1)
                    self.assertIsNotNone(env.theta_0)

                    # Turn 2: refined delta_theta tool call (must strictly lift score and pass tool check)
                    s2 = env.step(turns[1][1], thinking=turns[1][0])
                    self.assertEqual(s2.turn, 2)
                    self.assertTrue(s2.is_tool_call)
                    self.assertEqual(s2.tool_name, COMP_LOOP_KIND_TO_TOOL[kind])
                    self.assertFalse(s2.done)
                    self.assertTrue(s2.passed, f"{kind} turn 2 did not pass: {s2.tool_result}")
                    self.assertGreater(s2.score, s1.score)
                    img2 = Path(s2.tool_result["image_path"])
                    self.assertTrue(img2.is_file())
                    self.assertEqual(len(env.theta_history), 2)
                    self.assertIsNotNone(env.theta_history[1]["delta_theta"])

                    # Turn 3: final strict JSON submission
                    s3 = env.step(turns[2][1], thinking=turns[2][0])
                    self.assertEqual(s3.turn, 3)
                    self.assertFalse(s3.is_tool_call)
                    self.assertIsNone(s3.tool_name)
                    self.assertTrue(s3.done)
                    self.assertTrue(s3.passed, f"{kind} final submission failed: {s3.metrics}")
                    self.assertGreaterEqual(s3.score, 0.99)
                    self.assertEqual(s3.reward, s3.score)

    def test_q10_decoding_native_tool_calls_and_nan_rejection(self) -> None:
        dsp_row = self._row_by_kind("comp_dsp_closed_loop")
        v = dsp_row["verifier"]
        p_order = list(v["param_order"])
        p_bounds = {k: (float(b[0]), float(b[1])) for k, b in v["param_bounds"].items()}
        q10_gt = w29c._encode_theta_q10(v["gt_theta"], p_order, p_bounds, name="dsp_gt")

        with tempfile.TemporaryDirectory(prefix="test_comp_q10_") as td:
            with CompositionalLoopEnv(dsp_row, artifact_dir=Path(td), max_turns=5) as env:
                # 1) Native tool_calls message (normalized by extract_tml_thinking_and_text) with ONLY q10_theta
                native_msg = {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "Testing q10-only decode."}],
                    "tool_calls": [
                        {
                            "function": {
                                "name": "render_dsp",
                                "arguments": json.dumps({"q10_theta": q10_gt}),
                            }
                        }
                    ],
                }
                thinking, visible = extract_tml_thinking_and_text(native_msg)
                s1 = env.step(visible, thinking=thinking)
                self.assertTrue(s1.is_tool_call)
                self.assertEqual(s1.tool_name, "render_dsp")
                self.assertFalse(s1.done)
                self.assertIsNotNone(s1.tool_result.get("image_path"))
                self.assertTrue(Path(s1.tool_result["image_path"]).is_file())
                self.assertGreater(s1.score, 0.85)

                # 2) Direct native dict tool_calls passed straight into env.step()
                s2 = env.step(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"function": {"name": "render_dsp", "arguments": {"theta": v["gt_theta"]}}}
                        ],
                    }
                )
                self.assertTrue(s2.is_tool_call)
                self.assertTrue(s2.passed)
                self.assertGreaterEqual(s2.score, 0.99)

                # 3) NaN inside tool call JSON must be cleanly rejected (never crash)
                s3 = env.step('<tool_call>\n{"name": "render_dsp", "arguments": {"theta": {"low_cut_norm": NaN}}}\n</tool_call>')
                self.assertTrue(s3.is_tool_call)
                self.assertFalse(s3.passed)
                self.assertIn("error", s3.tool_result)

    def test_strict_final_submission_rejection(self) -> None:
        pose_row = self._row_by_kind("comp_pose_closed_loop")
        v = pose_row["verifier"]
        turns = _gold_assistant_turns(pose_row)

        # 1) Ending on a 100%-passing <tool_call> at max_turns=1 MUST NEVER pass!
        with tempfile.TemporaryDirectory(prefix="test_comp_strict_") as td:
            with CompositionalLoopEnv(pose_row, artifact_dir=Path(td), max_turns=1) as env:
                s1 = env.step(turns[1][1], thinking=turns[1][0])  # exact gt_theta render_pose tool call
                self.assertTrue(s1.done)
                self.assertTrue(s1.is_tool_call)
                self.assertTrue(s1.tool_result.get("passed"))
                self.assertFalse(s1.passed)
                self.assertEqual(s1.score, 0.0)
                self.assertEqual(s1.reward, 0.0)
                self.assertEqual(s1.metrics.get("reason"), "no_final_submission_at_max_turns")

        # 2) Submitting stale unrefined Turn-1 theta_0 as final answer MUST fail verification!
        p_order = list(v["param_order"])
        p_bounds = {k: (float(b[0]), float(b[1])) for k, b in v["param_bounds"].items()}
        stale_final = {
            "theta_0": v["turn1_theta"],
            "delta_theta": {k: 0.0 for k in p_order},
            "theta_final": v["turn1_theta"],
            "q10_theta": w29c._encode_theta_q10(v["turn1_theta"], p_order, p_bounds),
        }
        with tempfile.TemporaryDirectory(prefix="test_comp_stale_") as td:
            with CompositionalLoopEnv(pose_row, artifact_dir=Path(td), max_turns=3) as env:
                s_final = env.step(json.dumps(stale_final))
                self.assertTrue(s_final.done)
                self.assertFalse(s_final.is_tool_call)
                self.assertFalse(s_final.passed)

    def test_stage19_config_visual_loop_filtering_only_loads_track1(self) -> None:
        cfg = json.loads(_STAGE19_CFG.read_text(encoding="utf-8"))
        vloop_sources = cfg.get("visual_loop_sources") or []
        w29c_sources = [s for s in vloop_sources if s.get("name") == "wave29c_comp_loop"]
        self.assertEqual(len(w29c_sources), 1)
        self.assertEqual(w29c_sources[0]["path"], "runs/wave29c-compositional-workflows/train.jsonl")

        raw_pool = load_weighted_sft_pool(w29c_sources, seed=23)
        self.assertEqual(len(raw_pool), 180)
        filtered = [r for r in raw_pool if classify_interactive_env(r) is not None]
        self.assertEqual(len(filtered), 60)
        self.assertTrue(all(classify_interactive_env(r) == "comp_loop" for r in filtered))


if __name__ == "__main__":
    unittest.main()
