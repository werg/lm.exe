"""Unit tests for unified Stage-16B-parity Constrained Likelihood RL + Per-Turn Splitting + OPSD + EM Anchors + Ref-KL."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_js.likelihood_opsd_rl import (
    build_privileged_hint_text,
    compute_likelihood_effective_scores,
    compute_opsd_token_deltas,
    compute_posterior_target_anchor_weights,
    compute_reference_kl_deltas,
    extract_turn_targets_from_row,
    is_boilerplate_thinking_stub,
    resolve_thinking_token_ids,
    run_likelihood_opsd_turn_group,
    score_failure_opsd_deltas,
    select_turn_targets,
)
from tinker_js.stage17b_unified_rl import (
    build_multimodal_rl_datum,
    compute_group_advantages,
    scale_paired_counterfactual_advantages,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _FakeSampler:
    def __init__(self, sequences, target_lp: float = -0.25, teacher_lp: float = -0.10):
        self._sequences = sequences
        self._target_lp = target_lp
        self._teacher_lp = teacher_lp
        self._sample_cursor = 0
        self.sample_temps: list[float] = []
        self.compute_calls: list[tuple[int, int | None]] = []

    def sample(self, *, prompt, num_samples, sampling_params):
        self.sample_temps.append(float(sampling_params.temperature))
        if num_samples == 1:
            seq = self._sequences[self._sample_cursor % len(self._sequences)]
            self._sample_cursor += 1
            return _FakeFuture(SimpleNamespace(sequences=[seq]))
        return _FakeFuture(SimpleNamespace(sequences=self._sequences[:num_samples]))

    def compute_logprobs(self, prompt, prompt_logprobs_last_n=None):
        total_len = int(prompt.length)
        self.compute_calls.append((total_len, prompt_logprobs_last_n))
        n = int(prompt_logprobs_last_n or total_len)
        val = self._target_lp if len(self.compute_calls) <= len(self._sequences) else self._teacher_lp
        out = [None] * (total_len - n) + [val] * n
        return _FakeFuture(out)


class _FakeScoringClient:
    def __init__(self, lp_by_idx: list[float]):
        self._lp_by_idx = lp_by_idx
        self.calls: list[tuple[int, int | None]] = []

    def compute_logprobs(self, prompt, prompt_logprobs_last_n=None):
        total_len = int(prompt.length)
        self.calls.append((total_len, prompt_logprobs_last_n))
        n = int(prompt_logprobs_last_n or total_len)
        tail = [self._lp_by_idx[i % len(self._lp_by_idx)] for i in range(n)]
        return _FakeFuture([None] * (total_len - n) + tail)


class TestLikelihoodOpsdUnified(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = get_tokenizer("thinkingmachines/Inkling-2-Mini:peft:65536:free")
        cls.renderer = renderers.get_renderer("tml_v0", cls.tok)
        cls.thinking_ids = resolve_thinking_token_ids(cls.renderer, cls.tok)

    def test_boilerplate_stub_rejection_and_rich_per_language_hints(self) -> None:
        # 1) Rejects Wave 30/30B/31 boilerplate stubs
        self.assertTrue(
            is_boilerplate_thinking_stub("Let's trace the multi-file GO workspace from `dustin/go-humanize` step by step.")
        )
        self.assertTrue(
            is_boilerplate_thinking_stub("Tracing `rla/prolog-markdown` (SWI-Prolog) execution: Executes md_escape.")
        )
        # Preserves genuine mechanistic traces (Stage 16B / Wave 27B)
        self.assertFalse(
            is_boilerplate_thinking_stub("call $hash_manifest_xxh32(p0=7)\nglob $g0 = 3840\nloop#1 x12 -> L5=48")
        )

        # 2) Wave 33 Bridge gets REAL `<mechanistic_trace>` from sidecar (and falls back to `<side_effect_execution_plan>` if no sidecar)
        row33 = json.loads(
            (_REPO_ROOT / "runs/wave33-bridge-polyglot-sideeffects/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        hint33 = build_privileged_hint_text(row33["messages"], turn_msg_index=3, row=row33)
        self.assertIn("<mechanistic_trace>", hint33)
        self.assertNotIn("<verified_target_reference>", hint33)
        row33_no_id = {**row33, "id": "synthetic_no_sidecar_id"}
        hint33_fallback = build_privileged_hint_text(row33_no_id["messages"], turn_msg_index=3, row=row33_no_id)
        self.assertIn("<side_effect_execution_plan>", hint33_fallback)

        # 2b) Wave 31 SWI-Prolog boilerplate stub is REPLACED by real SWI-Prolog native trace from sidecar!
        row31 = json.loads(
            (_REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        hint31 = build_privileged_hint_text(row31["messages"], turn_msg_index=len(row31["messages"]) - 1, row=row31)
        self.assertIn("<mechanistic_trace>", hint31)
        self.assertNotIn("Tracing `", hint31)

        # 2c) Wave 30B Ruby/PHP bugfix (`buggy_files` + `target_file` alias) gets `<root_cause_diff>` (780/780 = 100%!)
        rows30b = [
            json.loads(l)
            for l in (_REPO_ROOT / "runs/wave30b-ruby-php-oss/train.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        bf30b = next(r for r in rows30b if "bugfix" in str((r.get("verifier") or {}).get("kind", "")))
        hint30b = build_privileged_hint_text(bf30b["messages"], turn_msg_index=len(bf30b["messages"]) - 1, row=bf30b)
        self.assertIn("<root_cause_diff>", hint30b)

        # 3) Wave 38 native_bugfix gets minimal `<root_cause_diff>` (not full file dump!)
        rows38 = [
            json.loads(l)
            for l in (_REPO_ROOT / "runs/wave38-prolog-functional-rtl-jq/train.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        bf38 = next(r for r in rows38 if "bugfix" in str((r.get("verifier") or {}).get("kind", "")))
        hint38 = build_privileged_hint_text(bf38["messages"], turn_msg_index=len(bf38["messages"]) - 1, row=bf38)
        self.assertIn("<root_cause_diff>", hint38)
        self.assertNotIn("<verified_target_reference>", hint38)

        # 4) Stage 16B real mechanistic trace keeps `<mechanistic_trace>` ONLY (no answer leakage!)
        row16 = json.loads(
            (_REPO_ROOT / "runs/clean-slate-v1-bootstrap/bridge-18lang-stratified.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        hint16 = build_privileged_hint_text(row16["messages"], turn_msg_index=2, row=row16)
        self.assertIn("<mechanistic_trace>", hint16)
        self.assertNotIn("<verified_target_reference>", hint16)

    def test_wave33_bridge_multiturn_chain_splitting_and_tool_boost(self) -> None:
        row = json.loads(
            (_REPO_ROOT / "runs/wave33-bridge-polyglot-sideeffects/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        turns = extract_turn_targets_from_row(self.renderer, row, self.thinking_ids, effort=0.5)
        self.assertGreaterEqual(len(turns), 2)
        self.assertTrue(any(t["is_tool_call"] for t in turns))
        self.assertTrue(any(not t["is_tool_call"] for t in turns))
        for t in turns:
            self.assertGreater(len(t["target_action_tokens"]), 5)
            self.assertIsNotNone(t["teacher_thinking_prompt_mi"])
            tail2 = t["thinking_prompt_mi"].to_ints()[-2:]
            self.assertEqual(tail2, [self.thinking_ids[0], self.thinking_ids[1]])

        rng = np.random.default_rng(7)
        picked = select_turn_targets(turns, 2, rng, tool_turn_boost=1.8)
        self.assertEqual(len(picked), 2)

    def test_accurate_only_compression_and_trace_aware_free_budget(self) -> None:
        # Case A: Accurate group (all terminated, mean_ll = -0.10 >= -0.25) -> concise wins over bloated, flat floor below budget
        scores_acc = compute_likelihood_effective_scores(
            [-0.10, -0.10, -0.10],
            terminated_flags=[True, True, True],
            gen_tokens_list=[200, 700, 3600],
            max_thought_tokens=4000,
            prompt_tokens=1000,
            concise_bonus_nats=1.5,
            concise_floor_frac=0.20,
            compress_only_accurate_groups=True,
            compression_ll_threshold=-0.25,
        )
        # 200 and 700 are both <= free_budget (800 + 120 = 920) -> identical!
        self.assertAlmostEqual(scores_acc[0], scores_acc[1], places=6)
        self.assertGreater(scores_acc[1], scores_acc[2])

        # Case B: Inaccurate group (one truncated OR mean_ll = -5.0 < -0.25) -> compression MUST BE OFF!
        scores_inacc = compute_likelihood_effective_scores(
            [-5.0, -5.0],
            terminated_flags=[True, True],
            gen_tokens_list=[200, 3600],
            max_thought_tokens=4000,
            concise_bonus_nats=1.5,
            compress_only_accurate_groups=True,
            compression_ll_threshold=-0.25,
        )
        self.assertAlmostEqual(scores_inacc[0], scores_inacc[1], places=6)

        # Case C: Empty thinking (<24 toks) and truncation strongly penalized
        scores_guard = compute_likelihood_effective_scores(
            [-0.1, -0.1, -0.1],
            terminated_flags=[True, True, False],
            gen_tokens_list=[10, 500, 4000],
            max_thought_tokens=4000,
        )
        self.assertGreater(scores_guard[1], scores_guard[0])
        self.assertGreater(scores_guard[0], scores_guard[2])

    def test_posterior_em_target_anchor_weights(self) -> None:
        w = compute_posterior_target_anchor_weights([-0.1, -1.1, -10.0, -200.0], [True, True, True, False], anchor_weight=0.25)
        self.assertGreater(w[0], w[1])
        self.assertGreater(w[1], w[2])
        self.assertEqual(w[3], 0.0)
        # Sum across valid rollouts equals anchor_weight * N_valid = 0.25 * 3 = 0.75
        self.assertAlmostEqual(sum(w), 0.75, places=6)

    def test_reference_kl_and_failure_opsd_deltas(self) -> None:
        pmi = self.renderer.build_generation_prompt([{"role": "user", "content": "hi"}], effort=0.5)
        ref_client = _FakeScoringClient([-1.5, -1.0, -0.5])
        kl_deltas, mean_kl = compute_reference_kl_deltas(
            ref_client,
            pmi,
            [10, 20, 30],
            [-0.5, -1.0, -1.5],
            kl_coef=0.08,
            kl_clip=20.0,
        )
        self.assertIsNotNone(kl_deltas)
        # old - ref = [+1.0, 0.0, -1.0] -> deltas = [-0.08, 0.0, +0.08]
        np.testing.assert_allclose(kl_deltas, [-0.08, 0.0, 0.08], atol=1e-6)
        self.assertAlmostEqual(mean_kl, 0.0, places=6)

        # Test failure OPSD on a live rollout containing [<|message_model|>, <|content_thinking|>, ..., <|end_message|>, answer...]
        row31 = json.loads(
            (_REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        mm, ct, em = self.thinking_ids
        gen_toks = [mm, ct, 100, 101, 102, em, 200, 201]
        gen_lps = [-0.5, -0.5, -2.0, -1.0, -0.5, -0.2, -0.3, -0.4]
        teacher = _FakeScoringClient([-1.0, -1.0, -1.5, -0.1])
        fd, _mr = score_failure_opsd_deltas(
            teacher,
            self.renderer,
            row31,
            row31["messages"][:-1],
            gen_toks,
            gen_lps,
            self.thinking_ids,
            turn_msg_index=len(row31["messages"]) - 1,
            opsd_coef=0.25,
        )
        self.assertIsNotNone(fd)
        assert fd is not None
        self.assertEqual(len(fd), len(gen_toks))
        # Non-thinking tokens (prefix markers + answer tokens) MUST stay 0.0
        self.assertEqual(fd[0], 0.0)
        self.assertEqual(fd[1], 0.0)
        self.assertEqual(fd[-1], 0.0)
        self.assertEqual(fd[-2], 0.0)
        # Thinking span has non-zero centered OPSD signal
        self.assertTrue(any(abs(x) > 1e-6 for x in fd[2:6]))

    def test_build_multimodal_rl_datum_with_zero_scalar_adv_and_opsd_deltas(self) -> None:
        pmi = self.renderer.build_generation_prompt([{"role": "user", "content": "hi"}], effort=0.5)
        self.assertIsNone(build_multimodal_rl_datum(pmi, [10, 20, 30], [-0.5, -0.4, -0.3], 0.0))
        d = build_multimodal_rl_datum(
            pmi,
            [10, 20, 30],
            [-0.5, -0.4, -0.3],
            0.0,
            token_advantage_deltas=[0.2, -0.3, 0.1],
        )
        self.assertIsNotNone(d)
        adv_arr = d.loss_fn_inputs["advantages"].to_numpy()
        expected = np.array([0.2, -0.3, 0.1], dtype=np.float32) / np.sqrt(3.0)
        np.testing.assert_allclose(adv_arr[-3:], expected, atol=1e-5)

    def test_end_to_end_stage16b_parity_group_with_em_anchors_opsd_and_ref_kl(self) -> None:
        row = json.loads(
            (_REPO_ROOT / "runs/wave33-bridge-polyglot-sideeffects/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        turns = extract_turn_targets_from_row(self.renderer, row, self.thinking_ids, effort=0.5)
        end_id = self.thinking_ids[2]
        seqs = [
            SimpleNamespace(tokens=list(range(1000, 1040)) + [end_id], logprobs=[-0.9] * 41),
            SimpleNamespace(tokens=list(range(2000, 2080)) + [end_id], logprobs=[-1.1] * 81),
            SimpleNamespace(tokens=list(range(3000, 6500)) + [end_id], logprobs=[-0.8] * 3501),
            SimpleNamespace(tokens=list(range(7000, 7120)), logprobs=[-1.0] * 120),  # truncated
        ]
        sampler = _FakeSampler(seqs, target_lp=-0.15)
        base_teacher = _FakeScoringClient([-0.2, -0.5, -1.2, -0.1])
        ref_client = _FakeScoringClient([-0.85, -0.95, -0.90, -1.05])
        res = run_likelihood_opsd_turn_group(
            sampler,
            turns[0],
            self.thinking_ids,
            group_size=4,
            max_thought_tokens=4000,
            temperature=0.8,
            temperature_spread=0.1,
            target_anchor_weight=0.25,
            tool_turn_anchor_weight=0.25,
            opsd_coef=0.25,
            opsd_ll_threshold=-0.5,
            teacher_sampler=base_teacher,
            reference_sampler=ref_client,
            reference_kl_coef=0.08,
        )
        self.assertFalse(res["skipped"])
        self.assertEqual(res["terminated_count"], 3)
        # Temperature spread produced 4 distinct temperatures
        self.assertEqual(len(sampler.sample_temps), 4)
        self.assertAlmostEqual(sampler.sample_temps[0], 0.7, places=5)
        self.assertAlmostEqual(sampler.sample_temps[-1], 0.9, places=5)
        # 4 thinking datums + 3 posterior-weighted EM target-action anchor datums = 7 datums!
        self.assertEqual(res["anchor_datums"], 3)
        self.assertEqual(len(res["datums"]), 7)
        # Truncated 4th rollout and looping rollouts are NEVER sent to OPSD!
        self.assertLessEqual(res["opsd_active"], 3)
        self.assertEqual(len(ref_client.calls), 4)
        self.assertEqual(len(sampler.compute_calls), 3)

    def test_post_norm_paired_counterfactual_scaling_survives_binary_rewards(self) -> None:
        r_a = {"id": "a", "pair_id": "p1"}
        r_b = {"id": "b", "pair_id": "p1"}
        raw_a = compute_group_advantages([1.0, 1.0, 0.0, 0.0])
        raw_b = compute_group_advantages([1.0, 1.0, 0.0, 0.0])
        scaled = scale_paired_counterfactual_advantages(
            [(r_a, [True, True, False, False], raw_a), (r_b, [True, True, False, False], raw_b)],
            bonus=0.25,
        )
        # Partner pass rate = 0.5 -> positive advantages scaled by 1.125, negative unchanged (-1.0)
        np.testing.assert_allclose(scaled[0], [1.125, 1.125, -1.0, -1.0], atol=1e-6)
        np.testing.assert_allclose(scaled[1], [1.125, 1.125, -1.0, -1.0], atol=1e-6)

    def test_tool_call_fallback_excluded_from_sidecar_and_length_scaled_threshold(self) -> None:
        from tinker_js.likelihood_opsd_rl import load_privileged_trace_sidecar

        sc = load_privileged_trace_sidecar()
        # Wave 33 tool-call-only fallbacks MUST NOT be loaded as `<mechanistic_trace>`!
        self.assertNotIn("w33-go-godotenv-fn-a", sc)
        # Length-scaled threshold: a 144-token target (scale=3x) with ll=-0.60 (>= -0.25 * 3 = -0.75)
        # still qualifies as accurate for compression!
        scores_long = compute_likelihood_effective_scores(
            [-0.60, -0.60],
            terminated_flags=[True, True],
            gen_tokens_list=[300, 3600],
            max_thought_tokens=4000,
            target_token_count=144,
            concise_bonus_nats=1.5,
            compress_only_accurate_groups=True,
            compression_ll_threshold=-0.25,
        )
        self.assertGreater(scores_long[0], scores_long[1])

    def test_anti_loop_opsd_guards_and_linear_datum_norm(self) -> None:
        from tinker_js.likelihood_opsd_rl import detect_repetition_loop, detect_token_repetition_loop

        # 1. Negative mean(t_lp - s_lp) MUST NOT flip high-confidence loop tokens (t_lp ~= s_lp ~= 0) into positive deltas!
        s_lps = [-0.5, -0.4, -0.3, -0.001, -0.001, -0.001, -0.001]
        t_lps = [-3.5, -3.4, -3.3, -0.001, -0.001, -0.001, -0.001]
        deltas, mean_ratio = compute_opsd_token_deltas(s_lps, t_lps, opsd_coef=0.25, center_deltas=True)
        self.assertLess(mean_ratio, -1.0)
        for d in deltas[3:]:
            self.assertLessEqual(d, 0.0)

        # 2. Token and text loop detectors catch degenerate loops without false-positiving on normal reasoning
        self.assertTrue(detect_token_repetition_loop([10, 20, 30] * 20)[0])
        self.assertFalse(detect_token_repetition_loop(list(range(200)))[0])
        self.assertTrue(detect_repetition_loop("\n".join(["Alternative: use List.toArray_toList? No."] * 8))["is_loop"])
        self.assertFalse(detect_repetition_loop("Step 1: parse header.\nStep 2: check CRC.\nStep 3: emit JSON.")["is_loop"])

        # 3. score_failure_opsd_deltas MUST skip unclosed (truncated) AND looping thinking spans
        row31 = json.loads(
            (_REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        mm, ct, em = self.thinking_ids
        teacher = _FakeScoringClient([-0.5, -0.5])
        # Unclosed thinking (no end_message_id)
        fd_trunc, _ = score_failure_opsd_deltas(
            teacher, self.renderer, row31, row31["messages"][:-1], [mm, ct, 100, 101, 102], [-0.5] * 5, self.thinking_ids
        )
        self.assertIsNone(fd_trunc)
        # Looping thinking span
        loop_toks = [mm, ct] + ([42, 43, 44, 45] * 12) + [em, 200]
        fd_loop, _ = score_failure_opsd_deltas(
            teacher, self.renderer, row31, row31["messages"][:-1], loop_toks, [-0.1] * len(loop_toks), self.thinking_ids
        )
        self.assertIsNone(fd_loop)
        self.assertEqual(len(teacher.calls), 0)

        # 4. 1/N linear datum normalization gives identical total gradient sum for short vs long sequences
        pmi = self.renderer.build_generation_prompt([{"role": "user", "content": "hi"}], effort=0.5)
        d_short = build_multimodal_rl_datum(pmi, [10, 20, 30, 40], [-0.5] * 4, 1.0, length_norm_power=1.0)
        d_long = build_multimodal_rl_datum(pmi, list(range(10, 410)), [-0.5] * 400, 1.0, length_norm_power=1.0)
        self.assertIsNotNone(d_short)
        self.assertIsNotNone(d_long)
        self.assertAlmostEqual(float(d_short.loss_fn_inputs["advantages"].to_numpy().sum()), 1.0, places=5)
        self.assertAlmostEqual(float(d_long.loss_fn_inputs["advantages"].to_numpy().sum()), 1.0, places=5)

    def test_opsd_hint_compaction_and_structured_json_unwrapping(self) -> None:
        from tinker_js.likelihood_opsd_rl import _compact_repetitive_trace_lines, detect_repetition_loop

        # 1. Multi-line periodic cycle (period 3 repeating 6x) collapses cleanly so hints never model loops
        cyclic = "\n".join(["call bintob85()", "call betoul()", "call ultob85()"] * 6)
        compacted = _compact_repetitive_trace_lines(cyclic)
        self.assertIn("3-line cycle repeated x6", compacted)
        self.assertFalse(detect_repetition_loop(compacted)["is_loop"])

        # 2. Wave 44 JSON-wrapped escaped C source unwraps cleanly with zero escaped `\n` walls
        row44 = {
            "messages": [
                {"role": "user", "content": "Write libuv test"},
                {
                    "role": "assistant",
                    "content": '```json\n{"c_source": "#include <uv.h>\\nint main() {\\n  return 0;\\n}"}\n```',
                },
            ],
            "verifier": {"kind": "wave44a_libuv_live_c", "expected_summary": {"ok": True}},
        }
        h44 = build_privileged_hint_text(row44["messages"], turn_msg_index=1, row=row44)
        self.assertIn("<privileged_solution_outline>", h44)
        self.assertIn("int main() {", h44)
        self.assertNotIn('\\n', h44)

        # 3. Top-level `row['mechanistic_trace']` (Wave 46A faithful_buggy_exec) beats raw JSON fallback
        row46 = {
            "id": "w46a_probe",
            "mechanistic_trace": "cmd=pytest\nexit_code=1\nBUGGY_ACTUAL=False",
            "messages": [
                {"role": "user", "content": "Predict buggy exit"},
                {"role": "assistant", "content": '```json\n{"exit_code": 1}\n```'},
            ],
            "verifier": {"kind": "wave46a_faithful_buggy_exec"},
        }
        h46 = build_privileged_hint_text(row46["messages"], turn_msg_index=1, row=row46)
        self.assertIn("<mechanistic_trace>", h46)
        self.assertNotIn("<verified_target_reference>", h46)

        # 4. Relative-best conciseness breaks ties in favor of shorter clean thoughts on harder terminated groups
        scores_rel = compute_likelihood_effective_scores(
            [-12.0, -12.1],
            terminated_flags=[True, True],
            gen_tokens_list=[500, 3800],
            max_thought_tokens=4000,
            concise_bonus_nats=1.5,
            relative_concise_bonus_nats=0.75,
            compress_only_accurate_groups=True,
            compression_ll_threshold=-0.25,
        )
        self.assertGreater(scores_rel[0] - scores_rel[1], 0.5)


if __name__ == "__main__":
    unittest.main()
