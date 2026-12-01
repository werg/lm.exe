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

    def test_bridge_worker_respawns_cleanly_after_timeout(self) -> None:
        import sys
        import tempfile
        from tinker_js.runner import Bridge, BridgeError, _JsonlWorker

        worker_code = (
            "import json, sys, time\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('sleep'):\n"
            "        time.sleep(float(req['sleep']))\n"
            "    sys.stdout.write(json.dumps({'id': req['id'], 'ok': True, 'result': {'echo': req.get('val')}}) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "dummy_worker.py"
            script.write_text(worker_code, encoding="utf-8")

            b = Bridge.__new__(Bridge)
            b.repo = Path(td)
            b.timeout = 0.25
            b._lock = __import__("threading").Lock()
            b._session_backends = {}
            b._js_worker = _JsonlWorker([sys.executable, str(script)], Path(td), 0.25, "dummy")
            b.process = b._js_worker.process
            b._py_worker = None

            def _respawn(backend: str) -> _JsonlWorker:
                if b._js_worker is None or not b._js_worker.is_healthy():
                    if b._js_worker is not None:
                        b._js_worker.close()
                        b._drop_sessions_for("js")
                    b._js_worker = _JsonlWorker([sys.executable, str(script)], Path(td), 0.25, "dummy")
                    b.process = b._js_worker.process
                return b._js_worker

            b._worker_for = _respawn  # type: ignore[method-assign]
            try:
                # 1. Slow request times out and poisons/kills the worker
                with self.assertRaisesRegex(BridgeError, "exceeded"):
                    b._worker_for("js").request("slow", {"sleep": 0.8, "val": "late"})
                self.assertFalse(b._js_worker.is_healthy())

                # 2. Next 3 healthy requests respawn cleanly with zero response-ID mismatch!
                for idx in range(3):
                    res = b._worker_for("js").request("fast", {"val": f"ok-{idx}"})
                    self.assertEqual(res, {"echo": f"ok-{idx}"})
            finally:
                if b._js_worker is not None:
                    b._js_worker.close()

    def test_wave28d_sparse_verifier_rejects_nan_on_ridge_minres_fiedler_spectral(self) -> None:
        import wave28d_tensor_sparse_symbolic as w28d

        ev_path = REPO_ROOT / "runs" / "wave28d-tensor-sparse-symbolic" / "eval.jsonl"
        tr_path = REPO_ROOT / "runs" / "wave28d-tensor-sparse-symbolic" / "train.jsonl"
        if not (ev_path.is_file() and tr_path.is_file()):
            self.skipTest("wave28d jsonls not present")
        rows = [
            json.loads(ln)
            for p in (ev_path, tr_path)
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        by_algo = {}
        for r in rows:
            v = r.get("verifier") or {}
            if v.get("kind") == "sparse_linalg_graph" and v.get("algo_key") not in by_algo:
                by_algo[v["algo_key"]] = r

        for algo in ("sparse_ridge_lsqr", "scipy_minres"):
            if algo in by_algo:
                r = by_algo[algo]
                fn = r["verifier"]["fn_name"]
                nan_code = f"```python\nimport numpy as np\ndef {fn}(A, b, *args, **kw):\n    return np.full(b.shape, np.nan)\n```"
                ver = w28d.verify_wave28d_prediction(r, pred_text=nan_code)
                self.assertFalse(ver["passed"], f"{algo} accepted NaN: {ver}")

        if "fiedler_comb" in by_algo:
            r = by_algo["fiedler_comb"]
            fn = r["verifier"]["fn_name"]
            nan_code = f"```python\nimport numpy as np\ndef {fn}(A, *args, **kw):\n    v = np.zeros(A.shape[0]); v[0] = 1.0\n    return float('nan'), v\n```"
            ver = w28d.verify_wave28d_prediction(r, pred_text=nan_code)
            self.assertFalse(ver["passed"], f"fiedler_comb accepted NaN eigenvalue: {ver}")

        if "spectral_embed_k3" in by_algo:
            r = by_algo["spectral_embed_k3"]
            fn = r["verifier"]["fn_name"]
            nan_code = f"```python\nimport numpy as np\ndef {fn}(A, *args, **kw):\n    return np.zeros(3), np.full((A.shape[0], 3), np.nan)\n```"
            ver = w28d.verify_wave28d_prediction(r, pred_text=nan_code)
            self.assertFalse(ver["passed"], f"spectral_embed_k3 accepted NaN eigenvectors: {ver}")

    def test_visual_loop_reward_monotonic_no_sandbag_incentive(self) -> None:
        from tinker_js.stage17b_unified_rl import compute_visual_loop_reward

        r_direct_pass = compute_visual_loop_reward(
            final_passed=True, final_score=1.0, turn1_score=1.0, any_truncated=False, used_tool=False
        )
        r_sandbag_pass = compute_visual_loop_reward(
            final_passed=True, final_score=1.0, turn1_score=0.2, any_truncated=False, used_tool=True
        )
        r_partial_lift = compute_visual_loop_reward(
            final_passed=False, final_score=0.8, turn1_score=0.2, any_truncated=False, used_tool=True
        )
        self.assertGreater(r_direct_pass, r_sandbag_pass)
        self.assertGreater(r_sandbag_pass, r_partial_lift)

    def test_distill_preserves_pre_and_post_handover_segments(self) -> None:
        import importlib.util
        import tempfile

        spec = importlib.util.spec_from_file_location(
            "distill_spec", REPO_ROOT / "tools" / "distill-specialist-trajectories.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = tdp / "distill_trajectories.jsonl"
            out = tdp / "curated.jsonl"
            rec = {
                "task_id": "ho-task-1",
                "track": "rust",
                "passed": True,
                "reward": 1.05,
                "truncated": False,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Compacted summary..."},
                    {"role": "assistant", "content": "final answer"},
                ],
                "handover_events": [
                    {
                        "handover_count": 1,
                        "pre_handover_messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "Original long prompt"},
                            {"role": "assistant", "content": "Calling context.handover with summary"},
                        ],
                    }
                ],
            }
            inp.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            audit = mod.curate_specialist_trajectories([inp], output_path=out)
            self.assertEqual(audit["handover_pre_segments_preserved"], 1)
            self.assertEqual(audit["selected_trajectories"], 2)
            out_rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            segs = [r.get("handover_segment") for r in out_rows]
            self.assertEqual(segs, ["pre_handover", "post_handover"])

    def test_wave29a_and_wave29b_unified_verifier_routes(self) -> None:
        from tinker_js.multimodal_stage17 import _VERIFIER_ROUTES, dispatch_unified_verifier

        self.assertEqual(
            _VERIFIER_ROUTES.get("counterfactual_cue_exec"),
            ("wave29a_counterfactual_cues", "verify_wave29a_prediction"),
        )
        self.assertEqual(
            _VERIFIER_ROUTES.get("natural_boundary_events"),
            ("wave29b_boundary_checkpoints", "verify_wave29b_prediction"),
        )

        # Synthetic schema unit check for Wave 29A counterfactual_cue_exec
        row_a = {
            "language": "python",
            "verifier": {"kind": "counterfactual_cue_exec"},
            "task": {"expectedOutput": [1, 2, 3], "shortcutOutput": [3, 2, 1]},
            "metadata": {"cue_family": "contradicting_docstring"},
        }
        ok_a = dispatch_unified_verifier(row_a, "```json\n[1, 2, 3]\n```")
        short_a = dispatch_unified_verifier(row_a, "```json\n[3, 2, 1]\n```")
        self.assertTrue(ok_a["passed"])
        self.assertFalse(ok_a["fell_for_shortcut"])
        self.assertFalse(short_a["passed"])
        self.assertTrue(short_a["fell_for_shortcut"])

        # Synthetic schema unit check for Wave 29B natural_boundary_events (dense prefix+LCS monotonicity)
        events = [
            {"fn": "f1", "args": [1], "ret": 2},
            {"fn": "f2", "args": [2], "ret": 4},
            {"fn": "f3", "args": [4], "ret": 8},
            {"fn": "main", "args": [1], "ret": 8},
        ]
        row_b = {
            "language": "c",
            "verifier": {"kind": "natural_boundary_events"},
            "task": {"expectedEvents": events, "expectedFinal": 8},
        }
        res_gold = dispatch_unified_verifier(row_b, json.dumps({"events": events, "final": 8}))
        res_half = dispatch_unified_verifier(row_b, json.dumps({"events": events[:2], "final": 8}))
        res_final_only = dispatch_unified_verifier(row_b, json.dumps({"events": [], "final": 8}))
        res_empty = dispatch_unified_verifier(row_b, "")
        self.assertTrue(res_gold["passed"])
        self.assertEqual(res_gold["score"], 1.0)
        self.assertFalse(res_half["passed"])
        self.assertGreater(res_gold["score"], res_half["score"])
        self.assertGreater(res_half["score"], res_final_only["score"])
        self.assertGreater(res_final_only["score"], res_empty["score"])

    def test_extract_tml_thinking_and_text_preserves_native_tool_calls(self) -> None:
        from dataclasses import dataclass
        from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

        @dataclass
        class FunctionBody:
            name: str
            arguments: str

        @dataclass
        class ToolCall:
            type: str
            id: str
            function: FunctionBody

        # Dict form
        parsed_dict = {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "Inspect config first."}],
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "search_files", "arguments": '{"query": "DEFAULT_TIMEOUT"}'},
                }
            ],
        }
        thinking, visible = extract_tml_thinking_and_text(parsed_dict)
        self.assertEqual(thinking, "Inspect config first.")
        self.assertIn("<tool_call>", visible)
        self.assertIn('"name": "search_files"', visible)
        self.assertIn('"DEFAULT_TIMEOUT"', visible)

        # Dataclass form (exact shape returned by tinker_cookbook TmlV0Renderer)
        parsed_dc = {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "Search for versionNumber."}],
            "tool_calls": [
                ToolCall(
                    type="function",
                    id="functions.search_files:0",
                    function=FunctionBody(name="search_files", arguments='{"query": "LZ4_versionNumber"}'),
                )
            ],
        }
        thinking_dc, visible_dc = extract_tml_thinking_and_text(parsed_dc)
        self.assertEqual(thinking_dc, "Search for versionNumber.")
        self.assertIn("<tool_call>", visible_dc)
        self.assertIn('"name": "search_files"', visible_dc)
        self.assertIn('"LZ4_versionNumber"', visible_dc)

    def test_extract_tml_thinking_and_text_recovers_malformed_invoke_tool_json(self) -> None:
        from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

        # Exact malformed raw output observed from Inkling-2-Mini TmlV0Renderer
        raw_with_name = (
            "<|message_model|><|content_thinking|>Need inspect repo first."
            "<|end_message|><|message_model|>search_files<|content_invoke_tool_json|>"
            '{"name": "search_files", "arguments": {"query":"class Level"}}'
            "<|end_message|><|content_model_end_sampling|>"
        )
        thinking, visible = extract_tml_thinking_and_text({"role": "assistant", "content": raw_with_name})
        self.assertEqual(thinking, "Need inspect repo first.")
        self.assertNotIn("content_invoke_tool_json", thinking or "")
        self.assertIn("<tool_call>", visible)
        self.assertIn('"name": "search_files"', visible)
        self.assertIn('"query": "class Level"', visible)

        # Prefix-only tool name where JSON contains raw arguments dict
        raw_prefix_only = (
            "<|message_model|><|content_thinking|>Read target file."
            "<|end_message|><|message_model|>read_lines<|content_invoke_tool_json|>"
            '{"path": "src/app.py", "start": 10, "end": 40}'
            "<|end_message|><|content_model_end_sampling|>"
        )
        thinking2, visible2 = extract_tml_thinking_and_text({"role": "assistant", "content": raw_prefix_only})
        self.assertEqual(thinking2, "Read target file.")
        self.assertIn("<tool_call>", visible2)
        self.assertIn('"name": "read_lines"', visible2)
        self.assertIn('"path": "src/app.py"', visible2)

    def test_wave28b_preloaded_noise_helper_injection_is_idempotent(self) -> None:
        import wave28b_glsl_shaders as w28b

        full_shader = (
            "#version 300 es\n"
            "precision highp float;\n"
            "uniform vec2 u_resolution;\n"
            "out vec4 fragColor;\n"
            "float cnoise(vec2 P) { return sin(P.x + P.y); }\n"
            "void main() {\n"
            "  vec2 uv = gl_FragCoord.xy / u_resolution;\n"
            "  fragColor = vec4(vec3(cnoise(uv * 6.0)), 1.0);\n"
            "}\n"
        )
        helper, sigs = w28b.extract_preloaded_noise_helper(full_shader)
        self.assertIn("float cnoise(vec2 P)", helper)
        self.assertEqual(sigs, ["float cnoise(vec2 P);"])

        # Short shader omitting cnoise gets helper injected right after header
        short_shader = (
            "#version 300 es\n"
            "precision highp float;\n"
            "uniform vec2 u_resolution;\n"
            "out vec4 fragColor;\n"
            "void main() {\n"
            "  vec2 uv = gl_FragCoord.xy / u_resolution;\n"
            "  fragColor = vec4(vec3(cnoise(uv * 6.0)), 1.0);\n"
            "}\n"
        )
        injected = w28b.inject_preloaded_helper(short_shader, helper)
        self.assertEqual(injected.count("float cnoise(vec2 P)"), 1)
        self.assertLess(injected.index("out vec4 fragColor;"), injected.index("float cnoise(vec2 P)"))
        self.assertLess(injected.index("float cnoise(vec2 P)"), injected.index("void main()"))

        # Full shader already declaring cnoise is NOT duplicated
        unchanged = w28b.inject_preloaded_helper(full_shader, helper)
        self.assertEqual(unchanged, full_shader)

    def test_load_weighted_sft_pool_stratifies_max_rows_across_languages(self) -> None:
        import tempfile
        from collections import Counter
        from tinker_js.multimodal_stage17 import load_weighted_sft_pool

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mixed.jsonl"
            lines = []
            # 200 rows of majority language + 10 each of minority languages
            for i in range(200):
                lines.append(json.dumps({"id": f"py-{i}", "language": "python", "split": "train"}))
            for lang in ("java", "go", "rust", "racket"):
                for i in range(10):
                    lines.append(json.dumps({"id": f"{lang}-{i}", "language": lang, "split": "train"}))
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")

            sampled = load_weighted_sft_pool([{"name": "mixed", "path": str(p), "max_rows": 25}], seed=17)
            self.assertEqual(len(sampled), 25)
            counts = Counter(r["language"] for r in sampled)
            # Round-robin across 5 buckets -> exact 5 rows per language!
            for lang in ("python", "java", "go", "rust", "racket"):
                self.assertEqual(counts[lang], 5, f"Expected balanced count for {lang}, got {counts}")


if __name__ == "__main__":
    unittest.main()
