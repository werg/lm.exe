"""Unit tests for the Multi-Turn Visual-Feedback Tool Loop (`tinker_multimodal.visual_loop`).

Tests all 4 real visual inspection tools (`render_svg`, `render_html`, `render_3d`,
`render_pose`) against real OSS assets from Wave 23/23B/24, side-by-side comparison PNG
generation, multi-turn `VisualLoopEnv.step(...)` trajectories, error handling, max_turns
enforcement, and `TmlV0Renderer` multi-turn `ImageChunk` hydration/tokenization.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multimodal.visual_loop import (  # noqa: E402
    VisualLoopEnv,
    format_tool_call,
    format_tool_contract,
    make_comparison_png,
    parse_tool_call,
    tool_name_for_row,
)


def _first_row_by_kind(jsonl_path: Path, kind: str) -> dict:
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if (row.get("verifier") or {}).get("kind") == kind:
                return row
    raise AssertionError(f"Could not find verifier kind {kind!r} in {jsonl_path}")


def _gold_text(row: dict) -> str:
    content = row["messages"][-1]["content"]
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text").strip()
    return str(content).strip()


class TestVisualLoopRuntime(unittest.TestCase):
    def test_parse_and_format_tool_call(self) -> None:
        raw = format_tool_call("render_svg", {"svg_code": "<svg viewBox='0 0 24 24'/>"})
        parsed = parse_tool_call(raw)
        self.assertIsNotNone(parsed)
        name, args = parsed
        self.assertEqual(name, "render_svg")
        self.assertIn("<svg", args["svg_code"])

        # Dict input
        parsed_dict = parse_tool_call({"name": "render_pose", "arguments": {"pose_json": {"rx_deg": 10}}})
        self.assertEqual(parsed_dict, ("render_pose", {"pose_json": {"rx_deg": 10}}))

        # Structured assistant content list
        msg_list = [
            {"type": "thinking", "thinking": "Inspecting draft."},
            {"type": "text", "text": raw},
        ]
        self.assertEqual(parse_tool_call(msg_list), ("render_svg", {"svg_code": "<svg viewBox='0 0 24 24'/>"}))

        # Final answer (no tool call)
        self.assertIsNone(parse_tool_call("<svg viewBox='0 0 24 24'><circle cx='12' cy='12' r='8'/></svg>"))

        # Contract formatting for all 4 tools
        for t in ("render_svg", "render_html", "render_3d", "render_pose"):
            contract = format_tool_contract(t)
            self.assertIn(t, contract)
            self.assertIn("<tool_call>", contract)

    def test_comparison_png_dimensions_and_diff_signal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_cmp_") as td:
            td_p = Path(td)
            a = np.full((64, 64, 3), 240, dtype=np.uint8)
            b = a.copy()
            b[16:48, 16:48] = np.array([220, 40, 40], dtype=np.uint8)

            out_same = td_p / "same.png"
            out_diff = td_p / "diff.png"
            make_comparison_png(a, a, out_same, max_panel_dim=64)
            make_comparison_png(a, b, out_diff, max_panel_dim=64)

            with Image.open(out_same) as im_s, Image.open(out_diff) as im_d:
                self.assertEqual(im_s.size, (3 * 64 + 4 * 2, 64 + 2 * 2))
                arr_s = np.asarray(im_s.convert("RGB"), dtype=np.float32)
                arr_d = np.asarray(im_d.convert("RGB"), dtype=np.float32)
                # Rightmost panel (3x DIFF) must be significantly brighter when images differ
                diff_panel_s = arr_s[:, -66:-2, :].mean()
                diff_panel_d = arr_d[:, -66:-2, :].mean()
                self.assertGreater(diff_panel_d, diff_panel_s + 20.0)

    def test_render_svg_two_turn_refinement(self) -> None:
        row = _first_row_by_kind(REPO_ROOT / "runs/wave23b-web-vision-diverse/train.jsonl", "svg_color_render_match")
        self.assertEqual(tool_name_for_row(row), "render_svg")
        gold = _gold_text(row)
        bad_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36"><rect x="2" y="2" width="32" height="32" fill="#000000"/></svg>'

        with VisualLoopEnv(row, max_turns=4) as env:
            # Turn 1: bad draft -> must fail and emit comparison image
            s1 = env.step(format_tool_call("render_svg", {"svg_code": bad_svg}), thinking="Testing initial SVG draft.")
            self.assertFalse(s1.done)
            self.assertTrue(s1.is_tool_call)
            self.assertEqual(s1.tool_name, "render_svg")
            self.assertFalse(s1.passed)
            self.assertLess(s1.tool_result["ssim"], 0.90)
            self.assertGreater(s1.tool_result["fg_l1"], 0.12)
            self.assertTrue(Path(s1.tool_result["image_path"]).is_file())
            self.assertIsNotNone(s1.observation_message)
            self.assertEqual(s1.observation_message["content"][0]["type"], "image_path")

            # Turn 2: refined final answer -> passes 100%
            s2 = env.step(gold, thinking="Fixing shapes and exact hex fills from diff heatmap.")
            self.assertTrue(s2.done)
            self.assertFalse(s2.is_tool_call)
            self.assertTrue(s2.passed)
            self.assertGreaterEqual(s2.reward, 0.99)

    def test_render_html_two_turn_with_dom_checks(self) -> None:
        row = _first_row_by_kind(REPO_ROOT / "runs/wave23b-web-vision-diverse/train.jsonl", "html_rich_render_and_dom")
        self.assertEqual(tool_name_for_row(row), "render_html")
        gold = _gold_text(row)
        import re

        broken_html = re.sub(r"<script\b[^>]*>.*?</script>", "<script></script>", gold, flags=re.S | re.I)

        with VisualLoopEnv(row, max_turns=4) as env:
            s1 = env.step(format_tool_call("render_html", {"html_code": broken_html}), thinking="Testing HTML draft.")
            self.assertFalse(s1.done)
            self.assertFalse(s1.passed)
            self.assertTrue(Path(s1.tool_result["image_path"]).is_file())
            self.assertIn("dom_checks", s1.tool_result)
            self.assertTrue(any(not ok for ok in s1.tool_result["dom_checks"].values()))

            s2 = env.step(gold, thinking="Wiring missing DOM listeners.")
            self.assertTrue(s2.done)
            self.assertTrue(s2.passed)
            self.assertGreaterEqual(s2.reward, 0.99)

    def test_render_3d_two_turn_csg_refinement(self) -> None:
        row = _first_row_by_kind(REPO_ROOT / "runs/wave24-3d-modeling/train.jsonl", "cad_csg_multiview")
        self.assertEqual(tool_name_for_row(row), "render_3d")
        gold = _gold_text(row)
        bad_code = "def build_model():\n    return translate(sphere(0.35), (0.35, 0.0, 0.25))\n"

        with VisualLoopEnv(row, max_turns=4) as env:
            s1 = env.step(format_tool_call("render_3d", {"python_code": bad_code}), thinking="Checking initial 3D CSG.")
            self.assertFalse(s1.done)
            self.assertFalse(s1.passed)
            self.assertIn("mean_ssim", s1.tool_result)
            self.assertIn("mean_iou", s1.tool_result)
            self.assertIn("occ_iou", s1.tool_result)
            self.assertLess(s1.tool_result["occ_iou"], 0.78)
            img_p = Path(s1.tool_result["image_path"])
            self.assertTrue(img_p.is_file())
            # 2-row ISO + FRONT comparison sheet should have height > width/2
            with Image.open(img_p) as im:
                self.assertGreater(im.size[0], 400)
                self.assertGreater(im.size[1], 300)

            s2 = env.step(gold, thinking="Correcting CSG primitives and placement.")
            self.assertTrue(s2.done)
            self.assertTrue(s2.passed)
            self.assertGreaterEqual(s2.reward, 0.99)

    def test_render_pose_two_turn_refinement(self) -> None:
        row = _first_row_by_kind(REPO_ROOT / "runs/wave24-3d-modeling/train.jsonl", "mesh_pose_rerender")
        self.assertEqual(tool_name_for_row(row), "render_pose")
        gold = _gold_text(row)
        gt = json.loads(gold)
        bad_pose = dict(gt)
        bad_pose["rz_deg"] = float(gt["rz_deg"]) + 65.0
        bad_pose["tx"] = float(gt["tx"]) + 0.30
        bad_pose["scale"] = max(0.45, float(gt["scale"]) * 0.72)

        with VisualLoopEnv(row, max_turns=4) as env:
            s1 = env.step(format_tool_call("render_pose", {"pose_json": json.dumps(bad_pose)}), thinking="Checking pose.")
            self.assertFalse(s1.done)
            self.assertFalse(s1.passed)
            self.assertIn("ssim", s1.tool_result)
            self.assertIn("iou", s1.tool_result)
            self.assertTrue(Path(s1.tool_result["image_path"]).is_file())

            s2 = env.step(gold, thinking="Fixing yaw, translation, and scale.")
            self.assertTrue(s2.done)
            self.assertTrue(s2.passed)
            self.assertGreaterEqual(s2.reward, 0.99)

    def test_max_turns_and_error_recovery(self) -> None:
        row = _first_row_by_kind(REPO_ROOT / "runs/wave24-3d-modeling/train.jsonl", "mesh_pose_rerender")
        with VisualLoopEnv(row, max_turns=2) as env:
            # Turn 1: wrong tool name -> graceful error observation, not done yet
            s1 = env.step(format_tool_call("render_svg", {"svg_code": "<svg/>"}))
            self.assertFalse(s1.done)
            self.assertFalse(s1.passed)
            self.assertIn("wrong_tool_for_task", s1.tool_result.get("error", ""))

            # Turn 2: malformed JSON tool call -> hits max_turns=2 and terminates cleanly
            s2 = env.step("<tool_call>{not valid json}</tool_call>")
            self.assertTrue(s2.done)
            self.assertFalse(s2.passed)
            self.assertIn("malformed_tool_call", s2.tool_result.get("error", ""))

            # Stepping past done raises RuntimeError
            with self.assertRaises(RuntimeError):
                env.step("{}")

    def test_tml_v0_renderer_multiturn_image_chunk_tokenization(self) -> None:
        from tinker_cookbook import model_info
        from tinker_cookbook.renderers import TrainOnWhat, get_renderer
        from tinker_cookbook.supervised.common import datum_from_model_input_weights
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        row = _first_row_by_kind(REPO_ROOT / "runs/wave24-3d-modeling/train.jsonl", "mesh_pose_rerender")
        gold = _gold_text(row)
        gt = json.loads(gold)
        bad_pose = dict(gt)
        bad_pose["rz_deg"] = float(gt["rz_deg"]) + 50.0
        bad_pose["tx"] = float(gt["tx"]) + 0.25

        with VisualLoopEnv(row, max_turns=4) as env:
            env.step(format_tool_call("render_pose", {"pose_json": json.dumps(bad_pose)}), thinking="Draft pose check.")
            env.step(gold, thinking="Corrected pose from visual diff.")

            model = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
            tok = get_tokenizer(model)
            renderer = get_renderer(model_info.get_recommended_renderer_name(model), tok)

            hydrated = []
            for m in env.messages:
                c = m["content"]
                if isinstance(c, list):
                    parts = []
                    for blk in c:
                        if isinstance(blk, dict) and blk.get("type") == "image_path":
                            p = Path(blk["path"])
                            if not p.is_absolute():
                                p = REPO_ROOT / p
                            with Image.open(p) as im:
                                parts.append({"type": "image", "image": im.convert("RGB")})
                        else:
                            parts.append(blk)
                    c = parts
                hydrated.append({"role": m["role"], "content": c, "trainable": m["role"] == "assistant"})

            rendered = renderer.build_supervised_examples(hydrated, train_on_what=TrainOnWhat.CUSTOMIZED, effort=0.5)
            self.assertEqual(len(rendered), 1)
            mi, weights = rendered[0]
            img_chunks = [ch for ch in mi.chunks if type(ch).__name__ == "ImageChunk"]
            self.assertGreaterEqual(len(img_chunks), 3)  # 2 initial target/ref images + 1 tool comparison PNG
            self.assertLessEqual(int(mi.length), 65536)
            self.assertGreater(float((weights > 0).sum().item()), 0.0)
            datum = datum_from_model_input_weights(mi, weights, max_length=None)
            self.assertIsNotNone(datum)


if __name__ == "__main__":
    unittest.main()
