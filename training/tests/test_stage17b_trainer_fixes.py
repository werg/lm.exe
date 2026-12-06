"""Unit tests for the 4 Stage 17b specialist trainer fixes:
1. `reference_checkpoint="initial"` resolution (never pulls specialists back toward untuned base)
2. Prefix-clipped OPSD on non-looping truncated rollouts (and loop rejection guard)
3. `DifficultyWeightedSampler` zero-pass trap guard & passing-track retention floor
4. Auto-detected WASM Lift-First and Wave 50 Optimization Budget strategy cues
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tinker_js.likelihood_opsd_rl import score_failure_opsd_deltas
from tinker_js.prompt_standards import (
    _OPT_STRATEGY_MARKER,
    _WASM_STRATEGY_MARKER,
    enhance_messages_prompts,
)
from tinker_js.stage17b_unified_rl import (
    DifficultyWeightedSampler,
    resolve_reference_checkpoint_spec,
)


class _DummyFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _DummyTeacher:
    def __init__(self, teacher_lp: float = -0.1):
        self.teacher_lp = teacher_lp
        self.calls = 0

    def compute_logprobs(self, full_mi, prompt_logprobs_last_n: int = 0):
        self.calls += 1
        n = int(prompt_logprobs_last_n or 1)
        return _DummyFuture([self.teacher_lp] * n)


class TestStage17bTrainerFixes(unittest.TestCase):
    def test_01_resolve_reference_checkpoint_spec(self):
        gate_uri = "tinker://93e45dbb:train:0/sampler_weights/stage17b-rl-final-000010"
        init_uri = "tinker://93e45dbb:train:0/weights/stage17b-rl-final-000010"
        # "initial" prefers canary gate sampler URI when available
        self.assertEqual(
            resolve_reference_checkpoint_spec("initial", init_uri, gate_sampler_checkpoint=gate_uri),
            ("model_path", gate_uri),
        )
        # None also resolves to gate sampler URI when available
        self.assertEqual(
            resolve_reference_checkpoint_spec(None, init_uri, gate_sampler_checkpoint=gate_uri),
            ("model_path", gate_uri),
        )
        # "initial" without gate resolves to initial_weights
        self.assertEqual(
            resolve_reference_checkpoint_spec("initial", init_uri, gate_sampler_checkpoint=None),
            ("initial_weights", init_uri),
        )
        # "base" stays base even if initial_checkpoint is set
        self.assertEqual(
            resolve_reference_checkpoint_spec("base", init_uri, gate_sampler_checkpoint=gate_uri),
            ("base", None),
        )
        # Explicit URI passes straight through
        custom = "tinker://custom:train:0/sampler_weights/x"
        self.assertEqual(
            resolve_reference_checkpoint_spec(custom, init_uri, gate_sampler_checkpoint=gate_uri),
            ("model_path", custom),
        )

    def test_02_truncation_prefix_opsd_and_loop_guard(self):
        thinking_ids = (100, 101, 102)  # msg_model, content_thinking, end_message
        # Non-looping truncated rollout (no end_message token 102)
        non_loop_body = list(range(200, 260))
        gen_tokens = [100, 101] + non_loop_body
        gen_lps = [-0.5] * len(gen_tokens)
        teacher = _DummyTeacher(teacher_lp=-0.1)
        fake_mi = SimpleNamespace(length=10, chunks=[])
        row = {"messages": [{"role": "user", "content": "solve"}]}

        with (
            patch("tinker_js.likelihood_opsd_rl.build_teacher_thinking_prompt", return_value=fake_mi),
            patch("tinker_js.likelihood_opsd_rl._append_tokens_to_model_input", return_value=fake_mi),
        ):
            # Disabled when truncation_prefix_tokens=0
            d0, _ = score_failure_opsd_deltas(
                teacher, None, row, row["messages"], gen_tokens, gen_lps, thinking_ids,
                opsd_coef=0.3, opsd_center_deltas=False, truncation_prefix_tokens=0,
            )
            self.assertIsNone(d0)
            self.assertEqual(teacher.calls, 0)

            # Enabled on non-looping truncation -> scores ONLY leading prefix of 16 tokens
            d1, mean_r = score_failure_opsd_deltas(
                teacher, None, row, row["messages"], gen_tokens, gen_lps, thinking_ids,
                opsd_coef=0.3, opsd_center_deltas=False, truncation_prefix_tokens=16,
            )
            self.assertIsNotNone(d1)
            self.assertEqual(len(d1), len(gen_tokens))
            self.assertEqual(d1[0], 0.0)
            self.assertEqual(d1[1], 0.0)
            self.assertTrue(all(abs(x) > 1e-6 for x in d1[2:18]))
            self.assertTrue(all(x == 0.0 for x in d1[18:]))
            self.assertAlmostEqual(mean_r, 0.4, places=5)
            self.assertEqual(teacher.calls, 1)

            # Looping truncated rollout MUST STILL be rejected (never reinforce loops!)
            loop_body = [501, 502, 503, 504, 505, 506] * 12
            loop_tokens = [100, 101] + loop_body
            loop_lps = [-0.2] * len(loop_tokens)
            d_loop, _ = score_failure_opsd_deltas(
                teacher, None, row, row["messages"], loop_tokens, loop_lps, thinking_ids,
                opsd_coef=0.3, opsd_center_deltas=False, truncation_prefix_tokens=16,
            )
            self.assertIsNone(d_loop)
            self.assertEqual(teacher.calls, 1)

    def test_03_difficulty_sampler_zero_pass_guard_and_retention_floor(self):
        s = DifficultyWeightedSampler(ema_alpha=0.35)
        # Seed a frontier task (p=0.5), a passing task (p=0.95), and a stuck 0%-pass task (n=6, vs=1.0)
        s.task_stats["frontier"] = {"n": 3.0, "ema_pass": 0.5, "ema_var": 1.0}
        s.task_stats["passing"] = {"n": 4.0, "ema_pass": 0.95, "ema_var": 0.2}
        s.task_stats["stuck_early"] = {"n": 2.0, "ema_pass": 0.0, "ema_var": 1.0}
        s.task_stats["stuck_repeated"] = {"n": 6.0, "ema_pass": 0.0, "ema_var": 1.0}
        s.track_stats["active_tr"] = {"n": 5.0, "ema_pass": 0.5}
        s.track_stats["dead_tr"] = {"n": 6.0, "ema_pass": 0.0}
        s.track_stats["pass_tr"] = {"n": 5.0, "ema_pass": 0.9}

        w_frontier = s.task_weight("frontier", "active_tr")
        w_passing = s.task_weight("passing", "pass_tr")
        w_stuck_early = s.task_weight("stuck_early", "dead_tr")
        w_stuck_rep = s.task_weight("stuck_repeated", "dead_tr")

        self.assertGreater(w_frontier, w_stuck_early * 3.0)
        self.assertGreater(w_stuck_early, w_stuck_rep)
        self.assertGreaterEqual(w_passing, 0.35)
        # Stuck repeated 0%-pass tasks must NOT heavily outweigh passing tracks
        self.assertLess(w_stuck_rep / w_passing, 1.5)

    def test_04_prompt_strategy_cues_auto_detect_and_idempotent(self):
        wasm_msgs = [
            {"role": "system", "content": "Execute WASM."},
            {"role": "user", "content": "Execute this WebAssembly module (compact-ir):\n```wasm-ir\nmod {}\n```"},
        ]
        enh_w = enhance_messages_prompts(wasm_msgs)
        self.assertIn(_WASM_STRATEGY_MARKER, enh_w[0]["content"])
        self.assertNotIn(_OPT_STRATEGY_MARKER, enh_w[0]["content"])
        # Idempotent on second pass
        enh_w2 = enhance_messages_prompts(enh_w)
        self.assertEqual(enh_w2[0]["content"].count(_WASM_STRATEGY_MARKER), 1)

        opt_msgs = [
            {"role": "system", "content": "Optimize."},
            {"role": "user", "content": "Minimize weighted arithmetic operation cost for cubic Bezier."},
        ]
        enh_o = enhance_messages_prompts(opt_msgs)
        self.assertIn(_OPT_STRATEGY_MARKER, enh_o[0]["content"])
        self.assertNotIn(_WASM_STRATEGY_MARKER, enh_o[0]["content"])

        plain_msgs = [
            {"role": "system", "content": "Run Python."},
            {"role": "user", "content": "Execute `print(2+2)`."},
        ]
        enh_p = enhance_messages_prompts(plain_msgs)
        self.assertNotIn(_WASM_STRATEGY_MARKER, enh_p[0]["content"])
        self.assertNotIn(_OPT_STRATEGY_MARKER, enh_p[0]["content"])

    def test_05_track_balance_power_prevents_large_track_starvation(self):
        import numpy as np

        pool = (
            [{"id": f"hvar_{i}", "track": "native_hvar_specialization"} for i in range(192)]
            + [{"id": f"f1_{i}", "track": "specialization"} for i in range(8)]
            + [{"id": f"jed_{i}", "track": "lm.pseudo/1"} for i in range(5)]
        )
        rng_raw = np.random.default_rng(42)
        s_raw = DifficultyWeightedSampler(track_balance_power=0.0)
        minor_raw = sum(
            1
            for _ in range(200)
            for r in s_raw.sample_rows(pool, 4, rng_raw)
            if r["track"] != "native_hvar_specialization"
        )

        rng_bal = np.random.default_rng(42)
        s_bal = DifficultyWeightedSampler(track_balance_power=0.7)
        minor_bal = sum(
            1
            for _ in range(200)
            for r in s_bal.sample_rows(pool, 4, rng_bal)
            if r["track"] != "native_hvar_specialization"
        )
        # Raw share is ~6.3% (~50/800); balanced share with power=0.7 should be ~42% (~336/800)
        self.assertLess(minor_raw, 100)
        self.assertGreater(minor_bal, 250)

    def test_06_transform_env_dense_partial_progress_scoring(self):
        from tinker_multimodal.transform_env import TransformRepoEnv

        # Failed build with no valid edit -> 0.0; with valid edit -> 0.05
        self.assertEqual(
            TransformRepoEnv._grade_progress_score({"passed": False, "reason": "build_failed:err"}, 10, applied_valid_edit=False),
            0.0,
        )
        self.assertEqual(
            TransformRepoEnv._grade_progress_score({"passed": False, "reason": "build_failed:err"}, 10, applied_valid_edit=True),
            0.05,
        )
        # Clean build / IR load with partial cases passed -> monotone in [0.10, 0.85)
        s0 = TransformRepoEnv._grade_progress_score({"passed": False, "reason": "semantic_mismatch", "case_index": 0}, 10, applied_valid_edit=True)
        s5 = TransformRepoEnv._grade_progress_score({"passed": False, "reason": "semantic_mismatch", "case_index": 5}, 10, applied_valid_edit=True)
        s9 = TransformRepoEnv._grade_progress_score({"passed": False, "reason": "apply_mismatch", "case_index": 9}, 10, applied_valid_edit=True)
        self.assertAlmostEqual(s0, 0.10, places=5)
        self.assertGreater(s5, s0)
        self.assertGreater(s9, s5)
        self.assertLess(s9, 1.0)
        # Strict pass -> 1.0 + bonus
        self.assertAlmostEqual(
            TransformRepoEnv._grade_progress_score({"passed": True, "performance": {"bonus": 0.15}}, 10, applied_valid_edit=True),
            1.15,
            places=5,
        )

    def test_07_stage5_failure_opsd_oracle_hint_and_strategy_cues(self):
        import base64
        from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
        from tinker_js.prompt_standards import (
            _PSEUDO_STRATEGY_MARKER,
            _TRANSFORM_STRATEGY_MARKER,
        )

        row = {
            "id": "demo-transform",
            "prompt": "Translate src to dst.\nTarget contract {\"language\":\"lm.pseudo/1\"}\nUse repo.run_test.",
            "verifier": {
                "kind": "repo_transform_cli",
                "target_contract": {"language": "lm.pseudo/1", "entry": "index.ir.json", "build_cmd": []},
                "target_edit_files": ["index.ir.json"],
                "public_cases": [
                    {"stdin": base64.b64encode(b"pub_in").decode(), "expected": {"exit": 0, "stdout": base64.b64encode(b"pub_out").decode(), "stderr": ""}},
                ],
                "private_cases": [
                    {"stdin": base64.b64encode(b"in1").decode(), "expected": {"exit": 0, "stdout": base64.b64encode(b"out1").decode(), "stderr": ""}},
                ],
            },
        }
        msgs = [{"role": "user", "content": row["prompt"]}]
        hint = build_privileged_hint_text(msgs, turn_msg_index=1, row=row)
        self.assertIn("<privileged_transform_oracle>", hint)
        self.assertIn("pub_out", hint)
        self.assertNotIn("out1", hint)

        enh = enhance_messages_prompts(msgs)
        self.assertIn(_TRANSFORM_STRATEGY_MARKER, enh[0]["content"])
        self.assertIn(_PSEUDO_STRATEGY_MARKER, enh[0]["content"])
        enh2 = enhance_messages_prompts(enh)
        self.assertEqual(enh2[0]["content"].count(_TRANSFORM_STRATEGY_MARKER), 1)
        self.assertEqual(enh2[0]["content"].count(_PSEUDO_STRATEGY_MARKER), 1)

    def test_08_operator_course_exclude_and_max_rows_overrides(self):
        from pathlib import Path
        from tinker_js.stage17b_unified_rl import _include_operator_course

        raw = {
            "operator_course_specialist": "specialize",
            "operator_course_exclude_paths": ["runs/weval-lua-held-shifts/train.jsonl"],
            "operator_course_max_rows_overrides": {"runs/font-specialization/train.jsonl": 24},
        }
        _include_operator_course(raw, Path("/home/werg/lm.exe/tools/operator_portfolio/specialist-inputs.json"), "specialize")
        ll_paths = [x["path"] for x in raw["likelihood_rl_sources"]]
        self.assertNotIn("runs/weval-lua-held-shifts/train.jsonl", ll_paths)
        hvar = [x for x in raw["visual_loop_sources"] if x["path"] == "runs/font-specialization/train.jsonl"]
        self.assertEqual(len(hvar), 1)
        self.assertEqual(hvar[0]["max_rows"], 24)

    def test_09_reactive_v2_tool_schemas_and_rand_bytes_aliases(self):
        from tinker_multilang.effects_v2 import DeterministicClockRngHost
        from tinker_multilang.execution import _tool_declaration

        decl = _tool_declaration("rand.bytes", "javascript")
        self.assertIn("{n", decl["function"]["description"])
        ev_decl = _tool_declaration("event.recv", "javascript")
        self.assertIn("timeoutMs", ev_decl["function"]["description"])

        host = DeterministicClockRngHost(rng_seed="unit-test-seed")
        st1, v1 = host.execute("rand.bytes", [16])
        self.assertEqual(st1, "fulfilled")
        self.assertEqual(len(bytes.fromhex(v1["data"])), 16)
        st2, v2 = host.execute("rand.bytes", [{"length": 8}])
        self.assertEqual(st2, "fulfilled")
        self.assertEqual(len(bytes.fromhex(v2["data"])), 8)
        st3, v3 = host.execute("time.sleep", [25])
        self.assertEqual(st3, "fulfilled")
        self.assertEqual(v3["sleptMs"], 25)

    def test_10_transform_required_copies_prompt_and_opt_cue_expansion(self):
        import tempfile
        from pathlib import Path
        from tinker_multimodal.multi_env import create_interactive_env

        row = {
            "prompt": "Port the library.",
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": {"LICENSE": "MIT", "main.py": "print(1)"},
                "required_source_copies": {"source-notices/LICENSE": "LICENSE"},
                "public_cases": [{"expected": {"exit": 0, "stdout": "", "stderr": ""}}],
                "private_cases": [{"expected": {"exit": 0, "stdout": "", "stderr": ""}}],
                "target_contract": {"language": "python", "entry": "main.py", "build_cmd": [],
                                    "run_interface": {"kind": "cli", "exports": ["program"]}},
            },
        }
        with tempfile.TemporaryDirectory() as td, create_interactive_env(row, artifact_dir=Path(td)) as env:
            user_txt = env.messages[0]["content"]
            self.assertIn("dst://source-notices/LICENSE", user_txt)
            self.assertIn("src://LICENSE", user_txt)

        # Wave 51b/51c hard math/graph prompts should trigger _OPT_STRATEGY_MARKER
        w51_msgs = [{"role": "user", "content": "Given 16 2D vertices, compute its 2D convex hull area."}]
        enh = enhance_messages_prompts(w51_msgs)
        self.assertIn(_OPT_STRATEGY_MARKER, enh[0]["content"])


if __name__ == "__main__":
    unittest.main()
