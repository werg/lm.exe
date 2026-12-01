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

    def test_exact_integer_equality_in_wave28a_and_wave26c(self) -> None:
        import wave26c_hairy_sql_jq_formal as w26c
        import wave28a_asm_binary as w28a

        # Large integers differing by 1 must NEVER be treated as equal!
        self.assertFalse(w28a.semantic_json_equal(305419896, 305419897))
        self.assertFalse(w26c.semantic_json_equal(305419896, 305419897))
        self.assertTrue(w28a.semantic_json_equal(305419896, 305419896))
        self.assertTrue(w26c.semantic_json_equal(305419896, 305419896))
        self.assertFalse(w28a.semantic_json_equal(True, 1))
        self.assertTrue(w28a.semantic_json_equal(1.0, 1.0 + 1e-9))

    def test_load_weighted_sft_pool_filters_validation_rows(self) -> None:
        import tempfile
        from tinker_js.multimodal_stage17 import load_weighted_sft_pool

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mixed.jsonl"
            rows = [
                {"id": "tr1", "split": "train", "messages": []},
                {"id": "val1", "split": "validation", "messages": []},
                {"id": "ev1", "task": {"split": "eval"}, "messages": []},
                {"id": "tr2", "messages": []},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            loaded = load_weighted_sft_pool([{"path": str(p), "name": "mixed"}])
            ids = [r["id"] for r in loaded]
            self.assertEqual(ids, ["tr1", "tr2"])

    def test_bridge_budget_exhaustion_penalized_and_ephemeral_images_sanitized(self) -> None:
        from tinker_js.stage17b_unified_rl import (
            _BRIDGE_ALL_TRUNC_FAILURES,
            compute_bridge_reward,
            sanitize_ephemeral_image_paths,
        )

        self.assertIn("turn_budget_exhausted", _BRIDGE_ALL_TRUNC_FAILURES)
        rew_exhaust = compute_bridge_reward(
            success=False,
            gen_tokens=400,
            max_generated_tokens=2048,
            failure_category="turn_budget_exhausted",
            matched_external=0,
            expected_external=2,
        )
        self.assertLess(rew_exhaust, 0.0)
        rew_partial = compute_bridge_reward(
            success=False,
            gen_tokens=400,
            max_generated_tokens=2048,
            failure_category="turn_budget_exhausted",
            matched_external=1,
            expected_external=2,
        )
        self.assertGreater(rew_partial, rew_exhaust)
        self.assertLess(rew_partial, 0.0)

        cleaned = sanitize_ephemeral_image_paths([
            {
                "role": "tool",
                "content": [
                    {"type": "image_path", "path": "/tmp/st17b_vloop_xyz/obs_01.png"},
                    {"type": "text", "text": "ok"},
                ],
            }
        ])
        self.assertEqual(cleaned[0]["content"][0]["type"], "ephemeral_image_omitted")

    def test_wave24b_native_3d_subprocess_timeout_isolation(self) -> None:
        import wave24b_native_3d as w24b

        dummy_row = {
            "id": "timeout-test",
            "verifier": {"kind": "native_trimesh_boolean_csg"},
            "messages": [{"role": "assistant", "content": ""}],
        }
        res = w24b.verify_native_3d_prediction(
            dummy_row,
            pred_text="```python\nwhile True:\n    pass\n```",
            timeout_s=1.5,
            isolated=True,
        )
        self.assertFalse(res["passed"])
        self.assertIn("timeout:", str(res.get("reason", "")))

    def test_wave26c_jq_eval_filters_disjoint_from_train(self) -> None:
        tr_p = REPO_ROOT / "runs" / "wave26c-hairy-sql-jq-formal" / "train.jsonl"
        ev_p = REPO_ROOT / "runs" / "wave26c-hairy-sql-jq-formal" / "eval.jsonl"
        if not (tr_p.is_file() and ev_p.is_file()):
            self.skipTest("wave26c jsonls not present")
        tr_filts = {
            json.loads(ln)["task"]["jqFilter"]
            for ln in tr_p.read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("track") == "hard-jq-oss-transforms"
        }
        ev_filts = {
            json.loads(ln)["task"]["jqFilter"]
            for ln in ev_p.read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("track") == "hard-jq-oss-transforms"
        }
        self.assertEqual(tr_filts & ev_filts, set())

    def test_archive_remote_hash_verification_requires_cryptographic_match(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "archive_runs_to_gdrive", REPO_ROOT / "tools" / "archive-runs-to-gdrive.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        good = {"Size": 100, "Hashes": {"sha256": "abc123", "md5": "def456"}}
        bad_hash = {"Size": 100, "Hashes": {"sha256": "000000", "md5": "def456"}}
        no_hash = {"Size": 100}
        self.assertTrue(mod._remote_hash_matches(good, expected_size=100, expected_sha256="abc123", expected_md5="def456"))
        self.assertFalse(mod._remote_hash_matches(bad_hash, expected_size=100, expected_sha256="abc123", expected_md5="def456"))
        self.assertFalse(mod._remote_hash_matches(no_hash, expected_size=100, expected_sha256="abc123", expected_md5="def456"))


if __name__ == "__main__":
    unittest.main()
