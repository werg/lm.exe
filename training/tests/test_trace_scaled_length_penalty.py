"""Unit and integration tests for trace-length-scaled reasoning length penalty."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from test_runner import ControlledBridge, ScriptedAdapter, row, sample
from tinker_js.learning import (
    CODE_LOAD_CALL_TRACE_UNIT_ALLOWANCE,
    EXTERNAL_CALL_TRACE_UNIT_ALLOWANCE,
    estimate_trace_length_units,
    execution_advantages,
    likelihood_advantages,
    trace_length_scaling_params,
)
from tinker_js.runner import DEFAULTS, compression_reward, load_config, train_rl


def _exec_record(
    success: bool,
    tokens: int,
    *,
    code_load_calls: int = 0,
    trace_length_units: float | None = None,
    messages: list[dict] | None = None,
) -> dict:
    rec: dict = {
        "task_id": "t1",
        "family": "f1",
        "generated_tokens": tokens,
        "complete": success,
        "grade": {
            "success": success,
            "reward": 1.0 if success else 0.0,
            "reason": "ok" if success else "mismatch",
            "codeLoadCalls": code_load_calls,
        },
        "samples": [],
    }
    if trace_length_units is not None:
        rec["trace_length_units"] = trace_length_units
    if messages is not None:
        rec["messages"] = messages
    return rec


def _ll_record(
    terminated: bool,
    ll: float | None,
    tokens: int,
    *,
    trace_length_units: float | None = None,
) -> dict:
    rec: dict = {
        "terminated": terminated,
        "target_logprob_sum": ll,
        "generated_tokens": tokens,
    }
    if trace_length_units is not None:
        rec["trace_length_units"] = trace_length_units
    return rec


class TraceScaledConfigTests(unittest.TestCase):
    def test_defaults_and_valid_overrides(self):
        self.assertEqual(DEFAULTS["length_trace_log_scale"], 0.0)
        self.assertEqual(DEFAULTS["length_trace_free_budget_fraction"], 0.0)
        self.assertEqual(DEFAULTS["length_trace_penalty_decay"], 0.0)
        self.assertEqual(DEFAULTS["length_trace_ref_units"], 256.0)

        cfg = load_config(overrides={
            "length_trace_log_scale": 0.75,
            "length_trace_free_budget_fraction": 0.5,
            "length_trace_penalty_decay": 0.25,
            "length_trace_ref_units": 512.0,
        })
        self.assertEqual(cfg["length_trace_log_scale"], 0.75)
        self.assertEqual(cfg["length_trace_free_budget_fraction"], 0.5)
        self.assertEqual(cfg["length_trace_penalty_decay"], 0.25)
        self.assertEqual(cfg["length_trace_ref_units"], 512.0)

    def test_invalid_config_rejected(self):
        bad_overrides = [
            {"length_trace_log_scale": -0.1},
            {"length_trace_log_scale": float("nan")},
            {"length_trace_log_scale": float("inf")},
            {"length_trace_log_scale": True},
            {"length_trace_log_scale": "0.5"},
            {"length_trace_free_budget_fraction": -0.01},
            {"length_trace_free_budget_fraction": 2.01},
            {"length_trace_free_budget_fraction": float("nan")},
            {"length_trace_free_budget_fraction": False},
            {"length_trace_penalty_decay": -0.5},
            {"length_trace_penalty_decay": float("inf")},
            {"length_trace_penalty_decay": True},
            {"length_trace_ref_units": 0.0},
            {"length_trace_ref_units": -100.0},
            {"length_trace_ref_units": float("nan")},
            {"length_trace_ref_units": True},
        ]
        for override in bad_overrides:
            with self.subTest(override=override), self.assertRaises(ValueError):
                load_config(overrides=override)

    def test_invalid_trace_length_units_rejected_by_advantages(self):
        cfg = load_config(overrides={"length_trace_log_scale": 0.5})
        exec_recs = [_exec_record(True, 100), _exec_record(True, 200)]
        ll_recs = [_ll_record(True, -0.1, 100), _ll_record(True, -0.1, 200)]
        for bad in (-1.0, float("nan"), float("inf"), True, "100"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    execution_advantages(exec_recs, cfg, trace_length_units=bad)
                with self.assertRaises(ValueError):
                    likelihood_advantages(ll_recs, cfg, trace_length_units=bad)


class TraceUnitsEstimationTests(unittest.TestCase):
    def test_metadata_trace_chars_and_steps_priority(self):
        self.assertEqual(
            estimate_trace_length_units({"metadata": {"traceChars": 1234, "traceSteps": 50}}),
            1234.0,
        )
        self.assertEqual(
            estimate_trace_length_units({"metadata": {"trace_chars": 888}}),
            888.0,
        )
        self.assertEqual(
            estimate_trace_length_units({"task": {"metadata": {"traceChars": 456}}}),
            456.0,
        )
        # Row metadata overrides task metadata.
        self.assertEqual(
            estimate_trace_length_units({
                "task": {"metadata": {"traceChars": 100}},
                "metadata": {"traceChars": 900},
            }),
            900.0,
        )
        # Falls back to traceSteps when traceChars absent or 0.
        self.assertEqual(
            estimate_trace_length_units({"metadata": {"traceChars": 0, "traceSteps": 320}}),
            320.0,
        )
        self.assertEqual(
            estimate_trace_length_units({"metadata": {"trace_steps": 144}}),
            144.0,
        )
        # Explicit trace_length_units takes top precedence, including 0.
        self.assertEqual(
            estimate_trace_length_units({"trace_length_units": 0, "metadata": {"traceChars": 999}}),
            0.0,
        )
        self.assertEqual(
            estimate_trace_length_units({"trace_length_units": 777.5}),
            777.5,
        )

    def test_messages_and_turn_target_fallback(self):
        msg_row = {
            "messages": [
                {"role": "system", "content": "Execute JS."},
                {"role": "user", "content": "Run run() with huge prompt " + "x" * 1000},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "a" * 120},
                        {"type": "text", "text": "b" * 30},
                    ],
                },
                {"role": "tool", "name": "fs.read", "content": "ignored tool output"},
                {"role": "assistant", "content": "c" * 50},
            ]
        }
        # Only assistant thinking + content chars count (120 + 30 + 50 = 200).
        self.assertEqual(estimate_trace_length_units(msg_row), 200.0)

        # Turn target reference trace_text fallback when messages absent.
        self.assertEqual(
            estimate_trace_length_units({}, turn_target={"trace_text": "step1\nstep2"}),
            float(len("step1\nstep2")),
        )
        self.assertEqual(
            estimate_trace_length_units({}, turn_target={"target_action_tokens": [1, 2, 3, 4, 5]}),
            20.0,
        )

    def test_actions_only_external_and_code_load_allowance(self):
        # No traceChars, no thinking blocks: allowance from metadata externalCalls + codeLoadCalls.
        actions_only_meta = {
            "metadata": {"externalCalls": 3, "codeLoadCalls": 2},
            "messages": [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "code.load", "arguments": "{}"}},
                    ],
                },
            ],
        }
        expected = 3 * EXTERNAL_CALL_TRACE_UNIT_ALLOWANCE + 2 * CODE_LOAD_CALL_TRACE_UNIT_ALLOWANCE
        self.assertEqual(estimate_trace_length_units(actions_only_meta), expected)

        # Actions-only row with completion text + tool_calls (no metadata counts).
        actions_only_msgs = {
            "messages": [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "code.load", "arguments": "{}"}},
                        {"type": "function", "function": {"name": "platform.fetch", "arguments": "{}"}},
                    ],
                },
                {"role": "assistant", "content": '{"type":"complete"}'},
            ]
        }
        self.assertEqual(
            estimate_trace_length_units(actions_only_msgs),
            len('{"type":"complete"}') + EXTERNAL_CALL_TRACE_UNIT_ALLOWANCE + CODE_LOAD_CALL_TRACE_UNIT_ALLOWANCE,
        )

        # Fixture calls fallback when metadata and messages are absent.
        raw_task_row = {"task": {"fixture": {"calls": [{"op": "a"}, {"op": "b"}]}}}
        self.assertEqual(
            estimate_trace_length_units(raw_task_row),
            2 * EXTERNAL_CALL_TRACE_UNIT_ALLOWANCE,
        )

    def test_edge_cases_zero_missing_and_malformed(self):
        for item in (
            None,
            {},
            {"metadata": {}},
            {"metadata": {"traceChars": 0, "traceSteps": 0, "externalCalls": 0, "codeLoadCalls": 0}},
            {"metadata": {"traceChars": -50, "traceSteps": True, "externalCalls": "bad"}},
            {"metadata": {"traceChars": float("nan")}},
            {"messages": []},
        ):
            with self.subTest(item=item):
                self.assertEqual(estimate_trace_length_units(item), 0.0)


class BackwardCompatibilityTests(unittest.TestCase):
    def test_disabled_trace_scaling_is_identical_to_legacy_execution_advantages(self):
        records = [_exec_record(False, 50), _exec_record(True, 100), _exec_record(True, 500), _exec_record(True, 1500)]
        cfg_legacy = {"length_penalty": 0.4, "length_scale_tokens": 500, "advantage_mode": "decoupled"}
        cfg_zero = {
            **cfg_legacy,
            "length_trace_log_scale": 0.0,
            "length_trace_free_budget_fraction": 0.0,
            "length_trace_penalty_decay": 0.0,
            "length_trace_ref_units": 256.0,
        }
        sig_legacy = execution_advantages(records, cfg_legacy, 0.4)
        sig_zero_0 = execution_advantages(records, cfg_zero, 0.4, trace_length_units=0.0)
        sig_zero_big = execution_advantages(records, cfg_zero, 0.4, trace_length_units=50000.0)

        self.assertEqual(sig_legacy["advantages"], sig_zero_0["advantages"])
        self.assertEqual(sig_legacy["advantages"], sig_zero_big["advantages"])
        self.assertEqual(sig_legacy["length_advantages"], sig_zero_big["length_advantages"])
        self.assertEqual(sig_legacy["length_contributions"], sig_zero_big["length_contributions"])
        # Legacy clip at 1.0: 500/500 == 1.0 and 1500/500 clipped to 1.0 -> identical length advantage.
        self.assertEqual(sig_legacy["length_advantages"][2], sig_legacy["length_advantages"][3])
        self.assertEqual(sig_zero_big["effective_length_scale"], 500.0)
        self.assertEqual(sig_zero_big["effective_compression_coefficient"], 0.4)
        self.assertEqual(sig_zero_big["length_free_budget"], 0.0)

    def test_disabled_trace_scaling_is_identical_to_legacy_likelihood_advantages(self):
        records = [
            _ll_record(True, -0.01, 200),
            _ll_record(True, -0.02, 500),
            _ll_record(True, -0.01, 900),
            _ll_record(False, None, 1200),
        ]
        cfg_legacy = {
            "length_penalty": 0.5,
            "length_scale_tokens": 2048,
            "advantage_mode": "decoupled",
            "target_anchor_weight": 0.25,
        }
        cfg_zero = {
            **cfg_legacy,
            "length_trace_log_scale": 0.0,
            "length_trace_free_budget_fraction": 0.0,
            "length_trace_penalty_decay": 0.0,
        }
        sig_legacy = likelihood_advantages(records, cfg_legacy, 0.5)
        sig_zero = likelihood_advantages(records, cfg_zero, 0.5, trace_length_units=20000.0)
        self.assertEqual(sig_legacy["advantages"], sig_zero["advantages"])
        self.assertEqual(sig_legacy["length_advantages"], sig_zero["length_advantages"])
        self.assertEqual(sig_legacy["length_contributions"], sig_zero["length_contributions"])
        self.assertEqual(sig_legacy["target_advantages"], sig_zero["target_advantages"])
        self.assertEqual(sig_zero["effective_compression_coefficient"], 0.5)


class TraceScaledBehaviorTests(unittest.TestCase):
    def test_monotonic_scale_growth_and_penalty_decay_execution_and_likelihood(self):
        cfg = {
            "length_penalty": 0.4,
            "length_scale_tokens": 1000,
            "length_trace_log_scale": 0.75,
            "length_trace_free_budget_fraction": 0.0,
            "length_trace_penalty_decay": 0.5,
            "length_trace_ref_units": 256.0,
            "advantage_mode": "decoupled",
        }
        trace_grid = [0.0, 128.0, 256.0, 1024.0, 8192.0]
        exec_recs = [_exec_record(True, 300), _exec_record(True, 900)]
        ll_recs = [_ll_record(True, -0.01, 300), _ll_record(True, -0.01, 900)]

        prev_scale = 0.0
        prev_coef = float("inf")
        prev_exec_contrib = float("inf")
        prev_ll_contrib = float("inf")

        for units in trace_grid:
            log_term = math.log1p(units / 256.0)
            expected_scale = 1000.0 * (1.0 + 0.75 * log_term)
            expected_coef = 0.4 / (1.0 + 0.5 * log_term)

            params = trace_length_scaling_params(cfg, 0.4, units)
            self.assertAlmostEqual(params["effective_scale"], expected_scale, places=9)
            self.assertAlmostEqual(params["effective_coefficient"], expected_coef, places=9)

            sig_exec = execution_advantages(exec_recs, cfg, 0.4, trace_length_units=units)
            sig_ll = likelihood_advantages(ll_recs, cfg, 0.4, trace_length_units=units)

            self.assertAlmostEqual(sig_exec["effective_length_scale"], expected_scale, places=9)
            self.assertAlmostEqual(sig_exec["effective_compression_coefficient"], expected_coef, places=9)
            self.assertAlmostEqual(sig_ll["effective_length_scale"], expected_scale, places=9)
            self.assertAlmostEqual(sig_ll["effective_compression_coefficient"], expected_coef, places=9)

            # Shorter rollout still beats longer rollout, with zero group sum.
            self.assertGreater(sig_exec["length_contributions"][0], 0.0)
            self.assertAlmostEqual(sum(sig_exec["length_contributions"]), 0.0, places=9)
            self.assertGreater(sig_ll["length_contributions"][0], 0.0)
            self.assertAlmostEqual(sum(sig_ll["length_contributions"]), 0.0, places=9)

            # Strictly monotonic scale growth and penalty attenuation with trace length.
            self.assertGreater(sig_exec["effective_length_scale"], prev_scale)
            self.assertLess(sig_exec["effective_compression_coefficient"], prev_coef)
            self.assertLess(sig_exec["length_contributions"][0], prev_exec_contrib)
            self.assertLess(sig_ll["length_contributions"][0], prev_ll_contrib)

            prev_scale = sig_exec["effective_length_scale"]
            prev_coef = sig_exec["effective_compression_coefficient"]
            prev_exec_contrib = sig_exec["length_contributions"][0]
            prev_ll_contrib = sig_ll["length_contributions"][0]

    def test_excess_only_hinge_and_raised_clip_execution_advantages(self):
        cfg = {
            "length_penalty": 0.25,
            "length_scale_tokens": 1000,
            "length_trace_log_scale": 1.0,
            "length_trace_free_budget_fraction": 0.5,
            "length_trace_penalty_decay": 0.0,
            "length_trace_ref_units": 256.0,
            "advantage_mode": "decoupled",
        }
        # trace_units = 256 -> log1p(1) = ln(2) -> scale_factor = 1 + ln(2) ≈ 1.69315
        # effective_scale ≈ 1693.15, free_budget ≈ 846.57
        expected_scale = 1000.0 * (1.0 + math.log(2.0))
        expected_budget = 0.5 * expected_scale

        # 1. Both rollouts strictly within free_budget -> ZERO length penalty!
        within = [_exec_record(True, 200), _exec_record(True, 800)]
        sig_within = execution_advantages(within, cfg, 0.25, trace_length_units=256.0)
        self.assertAlmostEqual(sig_within["length_free_budget"], expected_budget, places=9)
        self.assertEqual(sig_within["length_advantages"], [0.0, 0.0])
        self.assertFalse(sig_within["length_signal"])
        self.assertTrue(sig_within["zero_advantage_group"])

        # Same token counts on a trivial trace (trace_units=0 -> free_budget=500) DO compress 800!
        sig_trivial = execution_advantages(within, cfg, 0.25, trace_length_units=0.0)
        self.assertAlmostEqual(sig_trivial["length_free_budget"], 500.0, places=9)
        self.assertGreater(sig_trivial["length_advantages"][0], 0.0)
        self.assertLess(sig_trivial["length_advantages"][1], 0.0)
        # Exact hinge cost: cost0 = 0, cost1 = (800 - 500) / 1000 = 0.3 -> length = [+0.15, -0.15]
        self.assertAlmostEqual(sig_trivial["length_advantages"][0], 0.15, places=9)
        self.assertAlmostEqual(sig_trivial["length_advantages"][1], -0.15, places=9)

        # 2. Two within-budget rollouts (200, 450) get identical credit vs one over-budget (900).
        mixed_budget = [_exec_record(True, 200), _exec_record(True, 450), _exec_record(True, 900)]
        sig_mixed = execution_advantages(mixed_budget, cfg, 0.25, trace_length_units=0.0)
        self.assertEqual(sig_mixed["length_advantages"][0], sig_mixed["length_advantages"][1])
        self.assertGreater(sig_mixed["length_advantages"][0], 0.0)
        self.assertLess(sig_mixed["length_advantages"][2], 0.0)

        # 3. Raised clip (2.0): removes hard 1.0 saturation cliff above effective_scale.
        # At trace_units=0, scale=1000, free_budget=500:
        # 1600 -> excess=1100 -> cost=1.1; 2100 -> excess=1600 -> cost=1.6; 4000 -> excess=3500 -> clipped to 2.0
        heavy = [_exec_record(True, 1600), _exec_record(True, 2100), _exec_record(True, 4000)]
        sig_heavy = execution_advantages(heavy, cfg, 0.25, trace_length_units=0.0)
        self.assertGreater(sig_heavy["length_advantages"][0], sig_heavy["length_advantages"][1])
        self.assertGreater(sig_heavy["length_advantages"][1], sig_heavy["length_advantages"][2])
        mean_cost = (1.1 + 1.6 + 2.0) / 3.0
        self.assertAlmostEqual(sig_heavy["length_advantages"][0], mean_cost - 1.1, places=9)
        self.assertAlmostEqual(sig_heavy["length_advantages"][1], mean_cost - 1.6, places=9)
        self.assertAlmostEqual(sig_heavy["length_advantages"][2], mean_cost - 2.0, places=9)

        # 4. Composes with code_load_latency_tokens.
        cfg_lat = {**cfg, "code_load_latency_tokens": 200.0}
        lat_recs = [
            _exec_record(True, 300, code_load_calls=1),  # eff=500 -> excess=0 at trace_units=0
            _exec_record(True, 300, code_load_calls=3),  # eff=900 -> excess=400 -> cost=0.4
        ]
        sig_lat = execution_advantages(lat_recs, cfg_lat, 0.25, trace_length_units=0.0)
        self.assertAlmostEqual(sig_lat["length_advantages"][0], 0.2, places=9)
        self.assertAlmostEqual(sig_lat["length_advantages"][1], -0.2, places=9)

    def test_excess_only_hinge_likelihood_advantages(self):
        cfg = {
            "length_penalty": 0.4,
            "length_scale_tokens": 1000,
            "length_trace_log_scale": 1.0,
            "length_trace_free_budget_fraction": 0.5,
            "length_trace_penalty_decay": 0.25,
            "length_trace_ref_units": 256.0,
            "advantage_mode": "decoupled",
        }
        # Within free_budget (500 at trace_units=0) -> ZERO length penalty!
        within = [_ll_record(True, -0.05, 150), _ll_record(True, -0.05, 480)]
        sig_within = likelihood_advantages(within, cfg, 0.4, trace_length_units=0.0)
        self.assertEqual(sig_within["length_advantages"], [0.0, 0.0])
        self.assertFalse(sig_within["length_signal"])

        # Two within-budget (150, 480) vs one over-budget (900): within-budget thoughts tie and beat 900.
        mixed = [_ll_record(True, -0.05, 150), _ll_record(True, -0.05, 480), _ll_record(True, -0.05, 900)]
        sig_mixed = likelihood_advantages(mixed, cfg, 0.4, trace_length_units=0.0)
        self.assertEqual(sig_mixed["length_advantages"][0], sig_mixed["length_advantages"][1])
        self.assertGreater(sig_mixed["length_advantages"][0], 0.0)
        self.assertLess(sig_mixed["length_advantages"][2], 0.0)
        self.assertAlmostEqual(sum(sig_mixed["length_advantages"]), 0.0, places=9)

        # On a long trace (trace_units=2560 -> free_budget ≈ 1699), 900 tokens is now within budget -> ZERO penalty!
        sig_long = likelihood_advantages(mixed, cfg, 0.4, trace_length_units=2560.0)
        self.assertGreater(sig_long["length_free_budget"], 900.0)
        self.assertEqual(sig_long["length_advantages"], [0.0, 0.0, 0.0])
        self.assertFalse(sig_long["length_signal"])

    def test_per_record_trace_length_units_and_no_student_message_leakage(self):
        cfg = {
            "length_penalty": 0.4,
            "length_scale_tokens": 1000,
            "length_trace_log_scale": 1.0,
            "length_trace_free_budget_fraction": 0.5,
            "length_trace_penalty_decay": 0.5,
            "length_trace_ref_units": 256.0,
        }
        exec_kw = execution_advantages(
            [_exec_record(True, 200), _exec_record(True, 1500)], cfg, 0.4, trace_length_units=1024.0
        )
        exec_rec = execution_advantages(
            [
                _exec_record(True, 200, trace_length_units=1024.0),
                _exec_record(True, 1500, trace_length_units=1024.0),
            ],
            cfg,
            0.4,
        )
        self.assertEqual(exec_kw, exec_rec)

        ll_kw = likelihood_advantages(
            [_ll_record(True, -0.02, 200), _ll_record(True, -0.02, 1500)], cfg, 0.4, trace_length_units=1024.0
        )
        ll_rec = likelihood_advantages(
            [
                _ll_record(True, -0.02, 200, trace_length_units=1024.0),
                _ll_record(True, -0.02, 1500, trace_length_units=1024.0),
            ],
            cfg,
            0.4,
        )
        self.assertEqual(ll_kw, ll_rec)

        # Student rollout messages on records must NOT inflate trace_length_units.
        bloated_student_msgs = [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x" * 50000}]}]
        sig_bloated = execution_advantages(
            [
                _exec_record(True, 200, messages=bloated_student_msgs),
                _exec_record(True, 1500, messages=bloated_student_msgs),
            ],
            cfg,
            0.4,
        )
        self.assertEqual(sig_bloated["trace_length_units"], 0.0)
        self.assertEqual(sig_bloated["effective_length_scale"], 1000.0)

    def test_compression_reward_respects_trace_scaling(self):
        cfg = load_config(overrides={
            "length_penalty": 0.4,
            "length_scale_tokens": 1000,
            "length_trace_log_scale": 1.0,
            "length_trace_free_budget_fraction": 0.5,
            "length_trace_penalty_decay": 0.5,
            "length_trace_ref_units": 256.0,
        })
        # Within free_budget -> full 1.0 reward.
        self.assertEqual(compression_reward(True, 400, cfg, trace_length_units=0.0), 1.0)
        # Longer trace increases reward for same generated tokens.
        r_short_trace = compression_reward(True, 1200, cfg, trace_length_units=0.0)
        r_long_trace = compression_reward(True, 1200, cfg, trace_length_units=2560.0)
        self.assertLess(r_short_trace, 1.0)
        self.assertGreater(r_long_trace, r_short_trace)
        self.assertEqual(compression_reward(False, 100, cfg, trace_length_units=2560.0), 0.0)


class RunnerTraceScaledIntegrationTests(unittest.TestCase):
    def test_train_rl_execution_mode_wires_trace_units_and_logs_metrics(self):
        cfg = load_config(overrides={
            "rl_objective": "compression",
            "rl_steps": 1,
            "group_size": 2,
            "validation_every": 0,
            "checkpoint_every": 1,
            "compression_warmup_steps": 0,
            "compression_ramp_steps": 0,
            "length_penalty": 0.4,
            "length_scale_tokens": 100,
            "length_trace_log_scale": 1.0,
            "length_trace_free_budget_fraction": 0.5,
            "length_trace_penalty_decay": 0.5,
            "length_trace_ref_units": 256.0,
        })
        task_row = dict(row("long-trace-task", split="train"), metadata={"tier": 4, "traceChars": 2560})
        sft_cand = {
            "stage": "sft-final",
            "split": "validation",
            "summary": {"complete_execution_accuracy": 1.0, "tokens_per_verified_success": 100.0, "mean_generated_tokens": 100.0},
            "training_path": "tinker://train/sft-final",
            "sampler_path": "tinker://sampler/sft-final",
        }
        state = {
            "phase": "sft_done",
            "rl_steps_completed": 0,
            "training_path": sft_cand["training_path"],
            "sampler_path": sft_cand["sampler_path"],
            "sft_sampler_path": sft_cand["sampler_path"],
            "validation_candidates": [sft_cand],
            "compression_gate_open": True,
            "evaluations": [],
        }
        adapter = ScriptedAdapter([sample("complete", 50), sample("complete", 300)])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            train_rl(ControlledBridge(), adapter, [task_row], cfg, out, state, random.Random(17))
            metrics_rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
            rl_metric = next(m for m in metrics_rows if m.get("stage") == "rl")
            rollout_rows = [json.loads(line) for line in (out / "rollouts" / "rl-000001.jsonl").read_text().splitlines()]

            log_term = math.log1p(2560.0 / 256.0)
            expected_scale = 100.0 * (1.0 + 1.0 * log_term)
            expected_coef = 0.4 / (1.0 + 0.5 * log_term)
            expected_budget = 0.5 * expected_scale

            self.assertAlmostEqual(rl_metric["trace_length_units"], 2560.0, places=6)
            self.assertAlmostEqual(rl_metric["effective_length_scale"], expected_scale, places=6)
            self.assertAlmostEqual(rl_metric["effective_compression_coefficient"], expected_coef, places=6)
            self.assertAlmostEqual(rl_metric["length_free_budget"], expected_budget, places=6)
            self.assertEqual(rl_metric["compression_coefficient"], 0.4)
            for rec in rollout_rows:
                self.assertAlmostEqual(rec["trace_length_units"], 2560.0, places=6)
                self.assertAlmostEqual(rec["effective_length_scale"], expected_scale, places=6)
                self.assertAlmostEqual(rec["effective_compression_coefficient"], expected_coef, places=6)
                self.assertAlmostEqual(rec["length_free_budget"], expected_budget, places=6)

    def test_train_rl_likelihood_mode_wires_trace_units_and_logs_metrics(self):
        class FakeLikelihoodAdapter:
            backend_name = "fixture"

            def __init__(self):
                self.sampling_revision = "tinker://sampler/0"
                self.calls = 0

            def create_training_client(self, checkpoint=None):
                return None

            def create_sampling_client(self, checkpoint=None):
                self.sampling_revision = checkpoint or "base"

            def refresh_sampler(self):
                self.sampling_revision = "ephemeral-1"

            def checkpoint(self, name, **kwargs):
                return {"training_path": f"tinker://train/{name}", "sampler_path": f"tinker://sampler/{name}", "step": 1}

            def extract_turn_targets(self, messages):
                return [{
                    "turn_index": 0,
                    "prefix_tokens": [1, 2],
                    "thinking_prompt_tokens": [1, 2, 10, 11],
                    "target_action_tokens": [10, 20, 30],
                    "is_tool_call": False,
                    "operation": "complete",
                    "trace_text": "x" * 512,
                }]

            def sample_thinking_and_score_target(self, turn_target, *, seed, max_tokens=None, temperature=None):
                self.calls += 1
                gen_toks = 100 if self.calls == 1 else 900
                return {
                    "prompt_tokens": list(turn_target["thinking_prompt_tokens"]),
                    "token_ids": [50] * gen_toks,
                    "logprobs": [-0.1] * gen_toks,
                    "target_tokens": list(turn_target["target_action_tokens"]),
                    "target_logprobs": [-0.01, -0.01, -0.01],
                    "target_logprob_sum": -0.03,
                    "target_logprob_mean": -0.01,
                    "terminated": True,
                    "truncated": False,
                    "provenance_error": None,
                    "generated_tokens": gen_toks,
                    "sampler_revision": self.sampling_revision,
                    "operation": "complete",
                    "is_tool_call": False,
                    "turn_index": 0,
                    "token_categories": {"reasoning": gen_toks, "trace": 0, "protocol": 0, "other": 0, "unclassified": 0},
                }

            def rl_train(self, trajectories, **options):
                return {"step": 1, "examples": len(trajectories), "metrics": {"loss:sum": 0.1}}

        cfg = load_config(overrides={
            "rl_objective": "likelihood",
            "rl_steps": 1,
            "group_size": 2,
            "validation_every": 0,
            "checkpoint_every": 1,
            "compression_warmup_steps": 0,
            "compression_ramp_steps": 0,
            "length_penalty": 0.3,
            "length_scale_tokens": 1000,
            "length_trace_log_scale": 0.5,
            "length_trace_free_budget_fraction": 0.25,
            "length_trace_penalty_decay": 0.25,
            "length_trace_ref_units": 256.0,
        })
        # No traceChars in metadata; assistant messages have 768 chars of thinking + content.
        task_row = {
            "id": "ll-trace-1",
            "family": "f1",
            "sourceHash": "h1",
            "split": "train",
            "task": {"id": "ll-trace-1", "family": "f1", "source": "function run(){return 1;}", "args": []},
            "messages": [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "t" * 700},
                        {"type": "text", "text": "r" * 68},
                    ],
                },
            ],
            "metadata": {"tier": 4, "features": ["native-v8"]},
        }
        sft_cand = {
            "stage": "sft-final",
            "split": "validation",
            "summary": {"complete_execution_accuracy": 1.0, "tokens_per_verified_success": 100.0, "mean_generated_tokens": 100.0},
            "training_path": "tinker://train/sft-final",
            "sampler_path": "tinker://sampler/sft-final",
        }
        state = {
            "phase": "sft_done",
            "rl_steps_completed": 0,
            "training_path": sft_cand["training_path"],
            "sampler_path": sft_cand["sampler_path"],
            "sft_sampler_path": sft_cand["sampler_path"],
            "validation_candidates": [sft_cand],
            "compression_gate_open": True,
            "evaluations": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            train_rl(None, FakeLikelihoodAdapter(), [task_row], cfg, out, state, random.Random(17))
            metrics_rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
            rl_metric = next(m for m in metrics_rows if m.get("stage") == "rl")

            log_term = math.log1p(768.0 / 256.0)
            expected_scale = 1000.0 * (1.0 + 0.5 * log_term)
            expected_coef = 0.3 / (1.0 + 0.25 * log_term)
            expected_budget = 0.25 * expected_scale

            self.assertAlmostEqual(rl_metric["trace_length_units"], 768.0, places=6)
            self.assertAlmostEqual(rl_metric["effective_length_scale"], expected_scale, places=6)
            self.assertAlmostEqual(rl_metric["effective_compression_coefficient"], expected_coef, places=6)
            self.assertAlmostEqual(rl_metric["length_free_budget"], expected_budget, places=6)


if __name__ == "__main__":
    unittest.main()
