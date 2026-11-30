"""Unit tests for Stage 17B Unified Multi-Domain GRPO RL trainer."""

from __future__ import annotations

from pathlib import Path
import unittest

from tinker_js.stage17b_unified_rl import (
    Stage17BRLConfig,
    build_multimodal_rl_datum,
    compute_group_advantages,
    compute_single_turn_reward,
    compute_visual_loop_reward,
    run_stage17b_unified_rl,
)


class TestStage17BUnifiedRL(unittest.TestCase):
    def test_reward_shaping_penalizes_truncation_and_rewards_lift(self) -> None:
        r_pass_fast = compute_single_turn_reward(passed=True, score=1.0, gen_tokens=500, max_tokens=6144)
        r_pass_slow = compute_single_turn_reward(passed=True, score=1.0, gen_tokens=5000, max_tokens=6144)
        r_fail_trunc = compute_single_turn_reward(passed=False, score=0.4, gen_tokens=6144, max_tokens=6144)
        r_fail_clean = compute_single_turn_reward(passed=False, score=0.4, gen_tokens=1200, max_tokens=6144)
        self.assertGreater(r_pass_fast, r_pass_slow)
        self.assertGreater(r_fail_clean, r_fail_trunc)
        self.assertLess(r_fail_trunc, 0.0)

        vl_lift = compute_visual_loop_reward(
            final_passed=False, final_score=0.85, turn1_score=0.45, any_truncated=False, used_tool=True
        )
        vl_flat = compute_visual_loop_reward(
            final_passed=False, final_score=0.85, turn1_score=0.85, any_truncated=False, used_tool=True
        )
        vl_trunc = compute_visual_loop_reward(
            final_passed=False, final_score=0.85, turn1_score=0.45, any_truncated=True, used_tool=True
        )
        self.assertGreater(vl_lift, vl_flat)
        self.assertGreater(vl_flat, vl_trunc)

    def test_group_advantages_zero_on_tie_and_centered(self) -> None:
        self.assertEqual(compute_group_advantages([0.5, 0.5, 0.5, 0.5]), [0.0, 0.0, 0.0, 0.0])
        advs = compute_group_advantages([1.0, 0.2, 0.2, -0.3])
        self.assertAlmostEqual(sum(advs), 0.0, places=5)
        self.assertGreater(advs[0], 0.0)
        self.assertLess(advs[-1], 0.0)

    def test_multimodal_rl_datum_alignment_and_dry_run(self) -> None:
        from tinker import types

        pmi = types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[101, 102, 103, 104])])
        d = build_multimodal_rl_datum(pmi, [201, 202, 203], [-0.4, -0.5, -0.6], 1.2)
        self.assertIsNotNone(d)
        tt = d.loss_fn_inputs["target_tokens"].to_torch().tolist()
        lp = d.loss_fn_inputs["logprobs"].to_torch().tolist()
        adv = d.loss_fn_inputs["advantages"].to_torch().tolist()
        self.assertEqual(len(tt), 6)
        self.assertEqual(tt[-3:], [201, 202, 203])
        self.assertEqual(lp[:3], [0.0, 0.0, 0.0])
        self.assertEqual(adv[:3], [0.0, 0.0, 0.0])
        self.assertTrue(all(x > 0.0 for x in adv[3:]))

        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "inkling-v15-stage17b-unified-rl.json"
        import json
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = Stage17BRLConfig(
            model=raw["model"],
            single_turn_sources=tuple(raw["single_turn_sources"]),
            visual_loop_sources=tuple(raw["visual_loop_sources"]),
            replay_sources=tuple(raw["replay_sources"]),
        )
        res = run_stage17b_unified_rl(cfg, dry_run=True)
        self.assertEqual(res["mode"], "dry_run")
        self.assertEqual(res["checked_single"], 4)
        self.assertEqual(res["checked_vloop"], 2)
        self.assertEqual(res["checked_replay"], 2)
        self.assertEqual(res["candidate_pool_size"], 17)


if __name__ == "__main__":
    unittest.main()
