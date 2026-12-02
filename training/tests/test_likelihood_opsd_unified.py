"""Unit tests for unified Constrained Reasoning-Only Likelihood RL + Per-Turn Chain Splitting + OPSD."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_js.likelihood_opsd_rl import (
    compute_likelihood_effective_scores,
    compute_opsd_token_deltas,
    extract_turn_targets_from_row,
    resolve_thinking_token_ids,
    run_likelihood_opsd_turn_group,
)
from tinker_js.stage17b_unified_rl import build_multimodal_rl_datum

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
        self.compute_calls: list[tuple[int, int | None]] = []

    def sample(self, *, prompt, num_samples, sampling_params):
        return _FakeFuture(SimpleNamespace(sequences=self._sequences[:num_samples]))

    def compute_logprobs(self, prompt, prompt_logprobs_last_n=None):
        total_len = int(prompt.length)
        self.compute_calls.append((total_len, prompt_logprobs_last_n))
        n = int(prompt_logprobs_last_n or total_len)
        val = self._target_lp if len(self.compute_calls) <= len(self._sequences) else self._teacher_lp
        out = [None] * (total_len - n) + [val] * n
        return _FakeFuture(out)


class _FakeBaseTeacher:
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

    def test_wave33_bridge_multiturn_chain_splitting(self) -> None:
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
            self.assertGreater(
                int(t["teacher_thinking_prompt_mi"].length),
                int(t["thinking_prompt_mi"].length),
            )
            # Verify prompt ends with [<|message_model|>, <|content_thinking|>]
            tail2 = t["thinking_prompt_mi"].to_ints()[-2:]
            self.assertEqual(tail2, [self.thinking_ids[0], self.thinking_ids[1]])

    def test_wave31_single_turn_extraction(self) -> None:
        row = json.loads(
            (_REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        turns = extract_turn_targets_from_row(self.renderer, row, self.thinking_ids, effort=0.5)
        self.assertEqual(len(turns), 1)
        self.assertFalse(turns[0]["is_tool_call"])
        self.assertGreater(len(turns[0]["target_action_tokens"]), 5)
        self.assertIsNotNone(turns[0]["teacher_thinking_prompt_mi"])

    def test_effective_scores_flat_floor_and_guards(self) -> None:
        # Tokens: 10 (empty!), 200 (<=20% floor), 700 (<=20% floor), 3600 (bloated), 4096 (truncated)
        scores = compute_likelihood_effective_scores(
            [-1.0, -1.0, -1.0, -1.0, -1.0],
            terminated_flags=[True, True, True, True, False],
            gen_tokens_list=[10, 200, 700, 3600, 4096],
            max_thought_tokens=4000,
            concise_bonus_nats=1.5,
            concise_floor_frac=0.20,
            min_healthy_tokens=24,
        )
        # Flat floor: 200 and 700 tokens get identical score (no compression toward 0!)
        self.assertAlmostEqual(scores[1], scores[2], places=6)
        # Healthy concise > bloated
        self.assertGreater(scores[1], scores[3])
        # Bloated > empty thinking
        self.assertGreater(scores[3], scores[0])
        # Truncated gets clamped minimum
        self.assertLess(scores[4], scores[0])

        # No conciseness bonus when likelihood is bad (ll = -10.0)
        bad_scores = compute_likelihood_effective_scores(
            [-10.0, -10.0],
            terminated_flags=[True, True],
            gen_tokens_list=[200, 3600],
            max_thought_tokens=4000,
            concise_bonus_nats=1.5,
            concise_floor_frac=0.20,
        )
        self.assertAlmostEqual(bad_scores[0], bad_scores[1], places=6)

    def test_opsd_token_deltas_clipping_and_centering(self) -> None:
        deltas, mean_ratio = compute_opsd_token_deltas(
            [-2.0, -1.0, -0.5, -10.0],
            [-1.0, -1.0, -1.5, -0.5],
            opsd_coef=0.25,
            opsd_clip=5.0,
            center_deltas=True,
        )
        self.assertEqual(len(deltas), 4)
        self.assertAlmostEqual(sum(deltas), 0.0, places=6)
        self.assertGreater(deltas[3], deltas[2])
        self.assertGreater(mean_ratio, 0.0)

    def test_build_multimodal_rl_datum_with_zero_scalar_adv_and_opsd_deltas(self) -> None:
        pmi = self.renderer.build_generation_prompt([{"role": "user", "content": "hi"}], effort=0.5)
        # Without token_advantage_deltas, zero scalar advantage is skipped
        self.assertIsNone(build_multimodal_rl_datum(pmi, [10, 20, 30], [-0.5, -0.4, -0.3], 0.0))
        # With non-zero token_advantage_deltas (e.g. 0/4 OPSD!), datum IS constructed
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

    def test_end_to_end_mock_likelihood_opsd_group_with_base_teacher(self) -> None:
        row = json.loads(
            (_REPO_ROOT / "runs/wave33-bridge-polyglot-sideeffects/train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        turns = extract_turn_targets_from_row(self.renderer, row, self.thinking_ids, effort=0.5)
        end_id = self.thinking_ids[2]
        seqs = [
            SimpleNamespace(tokens=[100] * 40 + [end_id], logprobs=[-0.9] * 41),
            SimpleNamespace(tokens=[101] * 80 + [end_id], logprobs=[-1.1] * 81),
            SimpleNamespace(tokens=[102] * 3500 + [end_id], logprobs=[-0.8] * 3501),
            SimpleNamespace(tokens=[103] * 120, logprobs=[-1.0] * 120),  # truncated (no end_id)
        ]
        sampler = _FakeSampler(seqs, target_lp=-0.15)
        base_teacher = _FakeBaseTeacher([-0.2, -0.5, -1.2, -0.1])
        res = run_likelihood_opsd_turn_group(
            sampler,
            turns[0],
            self.thinking_ids,
            group_size=4,
            max_thought_tokens=4000,
            opsd_coef=0.25,
            opsd_ll_threshold=-0.5,
            teacher_sampler=base_teacher,
        )
        self.assertFalse(res["skipped"])
        self.assertEqual(res["terminated_count"], 3)
        self.assertEqual(len(res["datums"]), 4)
        # All 4 sequences qualify for OPSD (3 terminated have ll = -0.15 * target_len < -0.5, 1 truncated)
        self.assertEqual(res["opsd_active"], 4)
        self.assertEqual(len(base_teacher.calls), 4)
        self.assertEqual(len(sampler.compute_calls), 3)


if __name__ == "__main__":
    unittest.main()
