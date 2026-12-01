"""Unit tests for Stage 17B Unified Multi-Domain GRPO RL trainer."""

from __future__ import annotations

from pathlib import Path
import unittest

from tinker_js.stage17b_unified_rl import (
    DifficultyWeightedSampler,
    Stage17BRLConfig,
    build_multimodal_rl_datum,
    compute_bridge_reward,
    compute_group_advantages,
    compute_single_turn_reward,
    compute_visual_loop_reward,
    persist_trajectory_messages,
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

        b_pass_fast = compute_bridge_reward(
            success=True, gen_tokens=600, max_generated_tokens=8192, failure_category=""
        )
        b_pass_slow = compute_bridge_reward(
            success=True, gen_tokens=6000, max_generated_tokens=8192, failure_category=""
        )
        b_partial = compute_bridge_reward(
            success=False,
            gen_tokens=1000,
            max_generated_tokens=8192,
            failure_category="wrong-result",
            matched_external=2,
            expected_external=4,
        )
        b_trunc = compute_bridge_reward(
            success=False, gen_tokens=8192, max_generated_tokens=8192, failure_category="truncation"
        )
        self.assertGreater(b_pass_fast, b_pass_slow)
        self.assertGreater(b_pass_slow, b_partial)
        self.assertGreater(b_partial, b_trunc)
        self.assertLess(b_trunc, 0.0)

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

    def test_stage18_full_rl_config_dry_run_with_bridge_and_split_num(self) -> None:
        import json

        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "inkling-v15-stage18-full-rl.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = Stage17BRLConfig(
            model=raw["model"],
            bridge_tasks_per_step=int(raw["bridge_tasks_per_step"]),
            num_every_n_steps=int(raw["num_every_n_steps"]),
            num_tracks=tuple(raw["num_tracks"]),
            bridge_sources=tuple(raw["bridge_sources"]),
            single_turn_sources=tuple(raw["single_turn_sources"]),
            visual_loop_sources=tuple(raw["visual_loop_sources"]),
            replay_sources=tuple(raw["replay_sources"]),
        )
        res = run_stage17b_unified_rl(cfg, dry_run=True)
        self.assertEqual(res["mode"], "dry_run")
        self.assertGreater(res["bridge_pool"], 500)
        self.assertEqual(res["checked_bridge"], 4)
        self.assertEqual(res["num_train"], 0)
        self.assertEqual(res["checked_single"], 4)
        self.assertEqual(res["checked_vloop"], 2)

    def test_persist_trajectory_messages_copies_ephemeral_images(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td_tmp, tempfile.TemporaryDirectory() as td_dst:
            tmp_png = Path(td_tmp) / "obs_turn1.png"
            tmp_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            repo_root = Path(__file__).resolve().parents[2]
            existing_repo_file = Path(__file__).resolve()
            msgs = [
                {
                    "role": "tool",
                    "content": [
                        {"type": "image_path", "path": str(tmp_png)},
                        {"type": "image_path", "path": str(existing_repo_file)},
                        {"type": "text", "text": "diff obs"},
                    ],
                }
            ]
            persisted = persist_trajectory_messages(
                msgs, image_dir=Path(td_dst), prefix="s0001_vl_task_g0", repo_root=repo_root
            )
            parts = persisted[0]["content"]
            copied = Path(parts[0]["path"])
            self.assertTrue(copied.is_file())
            self.assertEqual(copied.read_bytes(), b"\x89PNG\r\n\x1a\nfake")
            self.assertEqual(parts[1]["path"], "training/tests/test_stage17b_rl.py")

    def test_difficulty_weighted_sampler_prioritizes_frontier_and_persists(self) -> None:
        import numpy as np

        sampler = DifficultyWeightedSampler(ema_alpha=0.5)
        row_easy = {"id": "t_easy", "track": "tr_easy"}
        row_frontier = {"id": "t_frontier", "track": "tr_hard"}
        row_zero_flat = {"id": "t_zero_flat", "track": "tr_hard"}
        row_unseen = {"id": "t_unseen", "track": "tr_hard"}

        for _ in range(4):
            sampler.update(row_easy, [True, True, True, True], [1.05, 1.04, 1.05, 1.06])
            sampler.update(row_frontier, [True, False, True, False], [1.05, 0.2, 1.02, 0.1])
            sampler.update(row_zero_flat, [False, False, False, False], [0.0, 0.0, 0.0, 0.0])

        w_easy = sampler.task_weight("t_easy", "tr_easy")
        w_frontier = sampler.task_weight("t_frontier", "tr_hard")
        w_zero = sampler.task_weight("t_zero_flat", "tr_hard")
        w_unseen = sampler.task_weight("t_unseen", "tr_hard")

        # Frontier task (~50% pass) must outweigh both saturated easy tasks and flat-zero tasks
        self.assertGreater(w_frontier, w_easy * 5.0)
        self.assertGreater(w_frontier, w_zero * 2.0)
        self.assertGreater(w_unseen, w_easy * 3.0)

        # Round-trip serialization for --resume
        restored = DifficultyWeightedSampler()
        restored.load_dict(sampler.to_dict())
        self.assertAlmostEqual(restored.task_weight("t_frontier", "tr_hard"), w_frontier, places=6)

        # Statistical sampling check: frontier should be drawn far more often than easy
        rng = np.random.default_rng(42)
        pool = [row_easy, row_frontier, row_zero_flat, row_unseen]
        counts = {"t_easy": 0, "t_frontier": 0, "t_zero_flat": 0, "t_unseen": 0}
        for _ in range(400):
            picked = restored.sample_rows(pool, 1, rng)[0]
            counts[picked["id"]] += 1
        self.assertGreater(counts["t_frontier"], counts["t_easy"] * 5)


if __name__ == "__main__":
    unittest.main()
