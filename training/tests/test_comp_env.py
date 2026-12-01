"""Unit & live multi-turn tests for `CompositionalLoopEnv` (Wave 29C Track 1)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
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
import wave29a_counterfactual_triplets as w29a  # noqa: E402
import wave29c_compositional_workflows as w29c  # noqa: E402


_EVAL_JSONL = _REPO_ROOT / "runs" / "wave29c-compositional-workflows" / "eval.jsonl"
_W29A_EVAL_JSONL = _REPO_ROOT / "runs" / "wave29a-counterfactual-triplets" / "eval.jsonl"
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

    def test_track3_world_state_semantic_json_string_vs_dict(self) -> None:
        row = next(
            r
            for r in self.eval_rows
            if r["id"] == "w29c_t3a_fscli_eval_00_cli_coupled_cross_artifact_jq_sqlite_py_whatif"
        )
        exp = copy.deepcopy(row["verifier"]["expected"])

        # Exact Stage 19 Consolidation SFT regression: baseline final_report.json serialized as JSON string
        pred_sft_like = copy.deepcopy(exp)
        pred_sft_like["baseline"]["world_state"]["final_report.json"] = json.dumps(
            exp["baseline"]["world_state"]["final_report.json"], sort_keys=False
        )
        pred_sft_like["whatif"]["stdout"] = "WRONG_WHATIF"
        res_partial = w29c.verify_wave29c_prediction(row, pred_text=json.dumps(pred_sft_like))
        self.assertTrue(res_partial["baseline_ok"], f"Expected baseline_ok=True, got {res_partial}")
        self.assertFalse(res_partial["whatif_ok"])
        self.assertFalse(res_partial["passed"])
        self.assertEqual(res_partial["score"], 0.5)

        # Both baseline and whatif JSON-encoded strings match semantically
        pred_both = copy.deepcopy(exp)
        pred_both["baseline"]["world_state"]["final_report.json"] = json.dumps(
            exp["baseline"]["world_state"]["final_report.json"], indent=2
        )
        pred_both["whatif"]["world_state"]["final_report.json"] = json.dumps(
            exp["whatif"]["world_state"]["final_report.json"], separators=(",", ":")
        )
        res_both = w29c.verify_wave29c_prediction(row, pred_text=json.dumps(pred_both))
        self.assertTrue(res_both["passed"], f"Expected full pass, got {res_both}")
        self.assertTrue(res_both["baseline_ok"])
        self.assertTrue(res_both["whatif_ok"])
        self.assertEqual(res_both["score"], 1.0)

        # Strict exact int vs bool and NaN rejection inside JSON-encoded string world_state
        self.assertFalse(w29c._world_state_value_equal('{"flag": true, "n": 1}', {"flag": 1, "n": 1}))
        self.assertFalse(w29c._world_state_value_equal('{"flag": 1, "n": 1}', {"flag": True, "n": 1}))
        self.assertFalse(w29c._world_state_value_equal('{"ids": [NaN]}', {"ids": [1]}))

    def test_track2_without_undocumented_app_ready_or_data_audit(self) -> None:
        # 1) schema_trigger_audit_inline_edit (sakila_films): strip window.__APP_READY__ and data-audit
        audit_row = next(
            r
            for r in self.eval_rows
            if r["verifier"]["kind"] == "comp_db_browser_reload"
            and "sakila_films" in r["id"]
            and r["compositional_pattern"] == "schema_trigger_audit_inline_edit"
        )
        gold_obj = json.loads(w29c._extract_final_assistant_text(audit_row))
        clean_obj = copy.deepcopy(gold_obj)
        clean_js = clean_obj["files"]["app.js"]
        clean_js = re.sub(r"window\.__APP_READY__\s*=\s*true;\s*", "", clean_js)
        clean_js = clean_js.replace(' data-audit="${r.audit_cnt}"', "")
        self.assertNotIn("__APP_READY__", clean_js)
        self.assertNotIn("data-audit", clean_js)
        clean_obj["files"]["app.js"] = clean_js

        res = w29c.verify_wave29c_prediction(audit_row, pred_text=json.dumps(clean_obj))
        self.assertTrue(res["passed"], f"Expected sakila_films without __APP_READY__/data-audit to pass: {res}")
        checks = res["metrics"]["checks"]
        self.assertTrue(checks["p1_app_ready"])
        self.assertTrue(checks["p1_audited_rows_exact"])
        self.assertTrue(checks["p2_reload_audited_intact"])

        # Negative: zero audit counts in .audit-badge (and no data-audit) must still fail
        bad_obj = copy.deepcopy(clean_obj)
        bad_obj["files"]["app.js"] = bad_obj["files"]["app.js"].replace("audit:${r.audit_cnt}", "audit:0")
        res_bad = w29c.verify_wave29c_prediction(audit_row, pred_text=json.dumps(bad_obj))
        self.assertFalse(res_bad["passed"])
        self.assertIn("p1_audited_rows_exact", res_bad["metrics"]["failed_checks"])

        # 2) schema_cte_pivot_multifilter_theme: strip window.__APP_READY__ and data-group
        pivot_row = next(
            r
            for r in self.eval_rows
            if r["verifier"]["kind"] == "comp_db_browser_reload"
            and r["compositional_pattern"] == "schema_cte_pivot_multifilter_theme"
        )
        pivot_gold = json.loads(w29c._extract_final_assistant_text(pivot_row))
        pivot_clean = copy.deepcopy(pivot_gold)
        pjs = re.sub(r"window\.__APP_READY__\s*=\s*true;\s*", "", pivot_clean["files"]["app.js"])
        pjs = pjs.replace(' data-group="${r.grp}"', "")
        self.assertNotIn("__APP_READY__", pjs)
        self.assertNotIn("data-group", pjs)
        pivot_clean["files"]["app.js"] = pjs
        res_pivot = w29c.verify_wave29c_prediction(pivot_row, pred_text=json.dumps(pivot_clean))
        self.assertTrue(res_pivot["passed"], f"Expected pivot row without __APP_READY__/data-group to pass: {res_pivot}")

    def test_track1_positional_list_theta_and_live_tool_header(self) -> None:
        # 1) Every Track 1 eval row must carry the explicit LIVE TOOL AVAILABLE header & dict example
        t1_rows = [r for r in self.eval_rows if r["track"] == "comp-num-visual-closed-loop"]
        self.assertEqual(len(t1_rows), 18)
        for r in t1_rows:
            user_msg = next(m for m in r["messages"] if m["role"] == "user")
            txt = next(p["text"] for p in user_msg["content"] if p.get("type") == "text")
            self.assertTrue(txt.startswith("LIVE TOOL AVAILABLE (multi-turn interactive environment"), r["id"])
            expected_tool = COMP_LOOP_KIND_TO_TOOL[r["verifier"]["kind"]]
            self.assertIn(f"{expected_tool}(theta, q10_theta)", txt)
            first_param = r["verifier"]["param_order"][0]
            self.assertIn(f'"{first_param}":', txt)

        # 2) CompositionalLoopEnv + verify_wave29c_prediction accept positional lists for theta / theta_0 / delta_theta / theta_final
        pose_row = self._row_by_kind("comp_pose_closed_loop")
        v = pose_row["verifier"]
        p_order = list(v["param_order"])
        p_bounds = {k: (float(b[0]), float(b[1])) for k, b in v["param_bounds"].items()}
        t0_list = [v["turn1_theta"][k] for k in p_order]
        gt_list = [v["gt_theta"][k] for k in p_order]
        dt_list = [round(v["gt_theta"][k] - v["turn1_theta"][k], 6) for k in p_order]
        q10_gt = w29c._encode_theta_q10(v["gt_theta"], p_order, p_bounds, name="pose_list")

        with tempfile.TemporaryDirectory(prefix="test_comp_list_") as td:
            with CompositionalLoopEnv(pose_row, artifact_dir=Path(td), max_turns=5) as env:
                s1 = env.step(
                    "<tool_call>"
                    + json.dumps({"name": "render_pose", "arguments": {"theta": t0_list}})
                    + "</tool_call>"
                )
                self.assertTrue(s1.is_tool_call)
                self.assertFalse(s1.done)
                self.assertFalse(s1.passed)
                self.assertNotIn("error", s1.tool_result)

                s2 = env.step(
                    "<tool_call>"
                    + json.dumps({"name": "render_pose", "arguments": {"delta_theta": dt_list}})
                    + "</tool_call>"
                )
                self.assertTrue(s2.is_tool_call)
                self.assertFalse(s2.done)
                self.assertTrue(s2.passed, f"Positional delta_theta list failed: {s2.tool_result}")
                self.assertGreater(s2.score, s1.score)

                # Wrong-length positional list must be cleanly rejected
                s_bad = env.step(
                    "<tool_call>"
                    + json.dumps({"name": "render_pose", "arguments": {"theta": gt_list[:-1]}})
                    + "</tool_call>"
                )
                self.assertTrue(s_bad.is_tool_call)
                self.assertFalse(s_bad.passed)
                self.assertIn("error", s_bad.tool_result)

                # Final submission using positional lists for theta_0, delta_theta, theta_final
                final_payload = {
                    "theta_0": t0_list,
                    "delta_theta": dt_list,
                    "theta_final": gt_list,
                    "q10_theta": q10_gt,
                }
                s3 = env.step(json.dumps(final_payload))
                self.assertTrue(s3.done)
                self.assertFalse(s3.is_tool_call)
                self.assertTrue(s3.passed, f"Positional final JSON failed: {s3.metrics}")
                self.assertGreaterEqual(s3.score, 0.99)

        # Strict rejections on verify_wave29c_prediction: wrong length, bool, NaN
        bad_len = {"theta_0": t0_list[:-1], "delta_theta": dt_list, "theta_final": gt_list, "q10_theta": q10_gt}
        self.assertFalse(w29c.verify_wave29c_prediction(pose_row, pred_text=json.dumps(bad_len))["passed"])
        bad_bool = {"theta_0": [True] + t0_list[1:], "delta_theta": dt_list, "theta_final": gt_list, "q10_theta": q10_gt}
        self.assertFalse(w29c.verify_wave29c_prediction(pose_row, pred_text=json.dumps(bad_bool))["passed"])
        bad_nan = json.dumps({"theta_0": t0_list, "delta_theta": dt_list, "theta_final": gt_list, "q10_theta": q10_gt}).replace(
            str(gt_list[0]), "NaN", 1
        )
        self.assertFalse(w29c.verify_wave29c_prediction(pose_row, pred_text=bad_nan)["passed"])

    def test_wave29a_uiritoml_diverging_read_pre_mutation_pending(self) -> None:
        w29a_rows = [
            json.loads(ln)
            for ln in _W29A_EVAL_JSONL.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        by_id = {r["id"]: r for r in w29a_rows}
        row_a = by_id["w29a::t3::uiritoml-ban-threshold-flip::stateful::a"]
        row_b = by_id["w29a::t3::uiritoml-ban-threshold-flip::stateful::b"]

        exp_a = row_a["task"]["expectedJson"]
        exp_b = row_b["task"]["expectedJson"]
        self.assertEqual(exp_a["diverging_read"]["value"]["user"]["status"], "pending")
        self.assertEqual(exp_b["diverging_read"]["value"]["user"]["status"], "pending")
        self.assertEqual(exp_a["diverging_read"]["value"]["user"]["strikes"], 3)
        self.assertEqual(exp_b["diverging_read"]["value"]["user"]["strikes"], 2)
        self.assertIn('status = "banned"', exp_a["final_files"]["store.toml"])
        self.assertIn('status = "active"', exp_b["final_files"]["store.toml"])

        self.assertTrue(w29a.verify_wave29a_prediction(row_a)["passed"])
        self.assertTrue(w29a.verify_wave29a_prediction(row_b)["passed"])
        self.assertFalse(w29a.verify_wave29a_prediction(row_a, w29a.extract_assistant_text(row_b))["passed"])
        self.assertFalse(w29a.verify_wave29a_prediction(row_b, w29a.extract_assistant_text(row_a))["passed"])


if __name__ == "__main__":
    unittest.main()
