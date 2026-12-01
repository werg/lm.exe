"""Regression tests for verifier, prompt, dataset, and readout scaling fixes."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave23_html_manipulation as h2m  # noqa: E402
import wave23c_multifile_web as w23c  # noqa: E402
import wave24_3d_lib as w24  # noqa: E402
import wave24b_native_3d as w24b  # noqa: E402
from tinker_js.spec_to_exec import build_spec_to_exec_user_prompt  # noqa: E402
from tinker_multimodal.visual_loop import format_tool_contract  # noqa: E402
from tinker_num.log_odds_head import LogOddsReadoutSpec, extract_multislot_log_odds  # noqa: E402


class TestVerifierAndPromptFixes(unittest.TestCase):
    def test_sdf_surface_points_clamps_flat_gradient_blowup(self) -> None:
        # Flat/clamped SDF has zero gradient near ridges — must stay bounded inside [-1.15*bound, 1.15*bound]
        def flat_sdf(p: torch.Tensor) -> torch.Tensor:
            return torch.clamp(torch.linalg.norm(p, dim=-1) - 0.5, min=-0.02, max=0.02)

        pts = w24.sdf_surface_points(flat_sdf, grid_n=24, bound=1.35)
        self.assertGreater(len(pts), 0)
        self.assertLessEqual(float(abs(pts).max()), 1.35 * 1.15 + 1e-4)

    def test_wave24b_track_b_prompt_documents_trimesh5_removals(self) -> None:
        self.assertIn("nondegenerate_faces()", w24b.TRACK_B_SYSTEM_PROMPT)
        self.assertIn("unique_faces()", w24b.TRACK_B_SYSTEM_PROMPT)
        self.assertIn("remove_degenerate_faces()", w24b.TRACK_B_SYSTEM_PROMPT)

    def test_visual_loop_render_3d_contract_lists_dsl_and_forbids_cadquery(self) -> None:
        c3d = format_tool_contract("render_3d", max_turns=4)
        self.assertIn("do NOT `import cadquery`", c3d)
        self.assertIn("rounded_box", c3d)
        self.assertIn("extrude_polygon", c3d)
        cpose = format_tool_contract("render_pose", max_turns=4)
        self.assertIn("small incremental refinements", cpose)

    def test_html2json_schema_rules_complete(self) -> None:
        for schema in ("table", "form", "navigation", "list", "article_outline"):
            self.assertIn(schema, h2m.HTML2JSON_SCHEMA_RULES)
            self.assertIn("Extraction rules:", h2m.HTML2JSON_SCHEMA_RULES[schema])

    def test_wave23c_bugfix_prompts_consistently_request_patch_only(self) -> None:
        for idx, tmpl in enumerate(w23c.MULTIFILE_BUGFIX_PROMPTS):
            self.assertNotIn("complete fixed", tmpl.lower(), f"prompt {idx} asks for complete bundle")
            self.assertNotIn("complete corrected", tmpl.lower(), f"prompt {idx} asks for complete bundle")
            self.assertTrue(
                ("only the modified" in tmpl.lower())
                or ("only the changed" in tmpl.lower())
                or ("omit unchanged" in tmpl.lower()),
                f"prompt {idx} missing patch-only guidance: {tmpl[:120]}",
            )

    def test_spec_to_exec_user_prompt_includes_explicit_completion_contract(self) -> None:
        cli_prompt = build_spec_to_exec_user_prompt(
            "Run CLI tool",
            {"executionKind": "cli", "argv": ["tool", "--flag"]},
        )
        self.assertIn("- Completion contract:", cli_prompt)
        self.assertIn('"kind":"cli"', cli_prompt)

        fn_prompt = build_spec_to_exec_user_prompt(
            "Run function",
            {"entry": "compute", "args": [1, 2]},
        )
        self.assertIn("- Completion contract:", fn_prompt)
        self.assertIn('"kind":"return"', fn_prompt)

    def test_spec_exec_bench_v2_zero_deterministic_fallbacks(self) -> None:
        bench_path = REPO_ROOT / "runs" / "spec-exec-bench-v2" / "benchmark.jsonl"
        if not bench_path.is_file():
            self.skipTest("spec-exec-bench-v2/benchmark.jsonl not present")
        with bench_path.open("r", encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        det = [r["id"] for r in rows if (r.get("metadata") or {}).get("specSource") == "deterministic"]
        self.assertEqual(det, [], f"Found remaining deterministic fallback rows: {det}")
        for r in rows:
            u = next(m["content"] for m in r["messages"] if m["role"] == "user")
            self.assertIn("- Completion contract:", u, f"Missing completion contract on {r['id']}")

    def test_log_odds_readout_spec_logit_scale_preserves_autograd(self) -> None:
        spec1 = LogOddsReadoutSpec(num_slots=2, floats_per_slot=4, shared_candidate_ids=True, logit_scale=1.0)
        spec2 = LogOddsReadoutSpec(num_slots=2, floats_per_slot=4, shared_candidate_ids=True, logit_scale=0.2)
        lp = torch.randn(5, 5, requires_grad=True)
        z1 = extract_multislot_log_odds(lp, [2, 3], spec1)
        z2 = extract_multislot_log_odds(lp, [2, 3], spec2)
        self.assertTrue(torch.allclose(z2, z1 * 0.2, atol=1e-6))
        z2.sum().backward()
        self.assertIsNotNone(lp.grad)
        self.assertTrue(torch.isfinite(lp.grad).all())


if __name__ == "__main__":
    unittest.main()
