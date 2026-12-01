"""Real Chromium + trimesh/manifold3d integration tests for WebRepoEnv & MeshCadEnv."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from tinker_multimodal.mesh_cad_env import MeshCadEnv
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.visual_loop import format_tool_call
from tinker_multimodal.web_repo_env import WebRepoEnv


_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestWebRepoAndMeshCadEnvs(unittest.TestCase):
    def test_web_repo_env_bugfix_multiturn_with_real_chromium(self) -> None:
        eval_path = _REPO_ROOT / "runs" / "web-vision-bench-v1" / "multifile-web-eval.jsonl"
        if not eval_path.is_file():
            self.skipTest("Wave 23C eval not present")
        rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        row = next(r for r in rows if r["track"] == "multifile-web-bugfix")
        gold_text = "".join(
            p.get("text", "") for p in row["messages"][-1]["content"] if isinstance(p, dict) and p.get("type") == "text"
        )
        gold_patch = json.loads(gold_text)["files"]

        with WebRepoEnv(row, max_turns=8) as env:
            # Turn 1: inspect files
            s1 = env.step(format_tool_call("list_files", {}))
            self.assertTrue(s1.tool_result["ok"])
            self.assertEqual(sorted(s1.tool_result["files"].keys()), ["api.js", "app.js", "index.html", "styles.css"])

            # Turn 2: browser_check on unfixed workspace MUST fail and return a real diff PNG + diagnostics!
            s2 = env.step(format_tool_call("browser_check", {}))
            self.assertFalse(s2.tool_result["passed"])
            self.assertTrue(Path(s2.tool_result["image_path"]).is_file())
            self.assertIn("quadrant_l1", s2.tool_result["diagnostics"])
            self.assertIn("console_errors", s2.tool_result)
            self.assertIn("failed_checks", s2.tool_result)
            self.assertGreater(len(s2.tool_result["failed_checks"]), 0)

            # Turns 3..k: write only the modified files cleanly one by one
            for fname, content in gold_patch.items():
                sw = env.step(format_tool_call("write_file", {"path": fname, "content": content}))
                self.assertTrue(sw.tool_result["ok"])

            # Final submission verifies workspace in real headless Chromium
            sf = env.step("Fixed all cross-file regressions and verified.")
            self.assertTrue(sf.done)
            self.assertTrue(sf.passed, msg=f"Expected pass after applying gold patch, got {sf.metrics}")
            self.assertGreaterEqual(sf.reward, 0.95)

    def test_mesh_cad_env_inspect_and_repair_multiturn(self) -> None:
        eval_path = _REPO_ROOT / "runs" / "3d-model-bench-v1" / "native-3d-eval.jsonl"
        if not eval_path.is_file():
            self.skipTest("Wave 24B eval not present")
        rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        row = next(r for r in rows if r["track"] == "native-mesh-repair-export")
        gt_code = row["verifier"]["gt_code"]

        with MeshCadEnv(row, max_turns=4) as env:
            # Turn 1: inspect raw messy mesh defects!
            s1 = env.step(format_tool_call("inspect_mesh", {}))
            self.assertTrue(s1.tool_result["ok"])
            self.assertGreater(s1.tool_result["num_faces"], 0)
            self.assertFalse(s1.tool_result["is_watertight"])
            self.assertIn("defect_summary", s1.tool_result)
            self.assertIn("boundary_edges", s1.tool_result)

            # Turn 2: buggy trimesh 3.x code fails with clear diagnostic!
            s2 = env.step(format_tool_call("run_cad", {"python_code": "def repair_and_export(mesh):\n    mesh.remove_degenerate_faces()\n    return {}"}))
            self.assertFalse(s2.tool_result["passed"])
            self.assertIn("AttributeError", str(s2.tool_result.get("reason", "")))

            # Turn 3: repaired trimesh 5.x code passes and produces TARGET | CANDIDATE | 3x DIFF PNG!
            s3 = env.step(format_tool_call("run_cad", {"python_code": gt_code}))
            self.assertTrue(s3.tool_result["passed"])
            self.assertTrue(Path(s3.tool_result["image_path"]).is_file())
            self.assertIn("quadrant_l1", s3.tool_result["diagnostics"])

            # Turn 4: final submission passes with reward=1.0
            s4 = env.step(gt_code)
            self.assertTrue(s4.done)
            self.assertTrue(s4.passed)
            self.assertEqual(s4.reward, 1.0)

    def test_extended_oss_css_frameworks_catalog_broad_and_disjoint(self) -> None:
        import sys
        tools_dir = str(_REPO_ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import wave23c_multifile_web as w23c

        fws = w23c.load_extended_frameworks()
        self.assertGreaterEqual(len(fws["train"]), 15)
        self.assertGreaterEqual(len(fws["eval"]), 4)
        tr_repos = {f["repo"].lower() for f in fws["train"]}
        ev_repos = {f["repo"].lower() for f in fws["eval"]}
        self.assertEqual(tr_repos & ev_repos, set())
        # Strictly disjoint from WebVisionBench / Wave 23C eval frameworks
        heldout = {"picturepan2/spectre", "tachyons-css/tachyons", "jenil/chota", "kognise/water.css", "kevquirk/simple.css"}
        self.assertEqual(tr_repos & heldout, set())

    def test_unified_multi_env_classifier_and_factory(self) -> None:
        self.assertEqual(classify_interactive_env({"schema": "tinker-formal-repair/v1"}), "formal_loop")
        self.assertEqual(classify_interactive_env({"verifier": {"kind": "multifile_web_stateful"}}), "web_repo")
        self.assertEqual(classify_interactive_env({"verifier": {"kind": "native_mesh_repair_export"}}), "mesh_cad")
        self.assertEqual(classify_interactive_env({"verifier": {"kind": "svg_render_match"}}), "visual_loop")
        eval_path = _REPO_ROOT / "runs" / "3d-model-bench-v1" / "native-3d-eval.jsonl"
        if eval_path.is_file():
            row = json.loads(eval_path.read_text(encoding="utf-8").splitlines()[0])
            env = create_interactive_env(row)
            self.assertIsInstance(env, MeshCadEnv)


if __name__ == "__main__":
    unittest.main()
