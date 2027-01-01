"""Unit tests for Stage 17B Unified Multi-Domain GRPO RL trainer."""

from __future__ import annotations

from pathlib import Path
import unittest

from tinker_js.stage17b_unified_rl import (
    DifficultyWeightedSampler,
    Stage17BRLConfig,
    apply_paired_counterfactual_bonus,
    build_multimodal_rl_datum,
    compute_bridge_reward,
    compute_bridge_turn_deltas,
    compute_dual_granularity_turn_advantages,
    compute_env_turn_deltas,
    compute_group_advantages,
    compute_single_turn_reward,
    compute_visual_loop_reward,
    persist_trajectory_messages,
    run_stage17b_unified_rl,
    sample_paired_batch,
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
            single_turn_sources=tuple({**s, "optional": True} for s in raw["single_turn_sources"]),
            visual_loop_sources=tuple({**s, "optional": True} for s in raw["visual_loop_sources"]),
            replay_sources=tuple({**s, "optional": True} for s in raw["replay_sources"]),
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
            bridge_sources=tuple({**s, "optional": True} for s in raw["bridge_sources"]),
            single_turn_sources=tuple({**s, "optional": True} for s in raw["single_turn_sources"]),
            visual_loop_sources=tuple({**s, "optional": True} for s in raw["visual_loop_sources"]),
            replay_sources=tuple({**s, "optional": True} for s in raw["replay_sources"]),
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

    def test_dg_grpo_bridge_and_env_turn_credit_localization(self) -> None:
        # 1) Bridge: 2 matched external prefix calls, then Turn 3 emits wrong external call
        b_ext_bad = compute_bridge_turn_deltas(
            4,
            success=False,
            matched_external=2,
            expected_external=3,
            failure_category="incorrect-external-request",
        )
        self.assertEqual(b_ext_bad, [0.20, 0.20, -0.50, 0.0])

        # 2) Bridge: all 3 external calls matched, only final stdout wrong
        b_final_bad = compute_bridge_turn_deltas(
            4,
            success=False,
            matched_external=3,
            expected_external=3,
            failure_category="wrong-stdout",
        )
        self.assertEqual(b_final_bad, [0.20, 0.20, 0.20, -0.50])

        # 3) Bridge: full success rewards all turns with extra credit on completion turn
        b_ok = compute_bridge_turn_deltas(3, success=True, matched_external=2, expected_external=2)
        self.assertEqual(b_ok, [0.25, 0.25, 0.50])

        # 4) Interactive env: Turn 0 gets raw score (no -0.50 penalty!), Turn 1 -> Turn 2 improves (+0.30),
        #    Turn 3 overshoots (-0.25) and truncates
        e_deltas = compute_env_turn_deltas(
            [0.40, 0.70, 0.45],
            [False, False, True],
            final_passed=False,
            submitted_final=False,
        )
        self.assertAlmostEqual(e_deltas[0], 0.40, places=5)
        self.assertAlmostEqual(e_deltas[1], 0.30, places=5)
        self.assertLess(e_deltas[2], -0.80)
        self.assertGreater(e_deltas[0], e_deltas[2])
        self.assertGreater(e_deltas[1], e_deltas[2])

        # 5) DG-GRPO yields localized non-zero turn advantages even when all 4 rollouts tie on final failure
        tied_final_rewards = [0.2, 0.2, 0.2, 0.2]
        group_deltas = [
            b_final_bad,  # matched 3 external calls, missed final stdout
            b_ext_bad,    # matched 2 external calls, bad 3rd call
            [0.20, -0.50, 0.0, 0.0],
            [-0.50, 0.0, 0.0, 0.0],
        ]
        turn_advs = compute_dual_granularity_turn_advantages(
            tied_final_rewards,
            group_deltas,
            step_weight=0.35,
        )
        # Trajectory-level advantage is 0 on exact tie, yet matched prefix turns > 0 and divergent turns < 0!
        self.assertGreater(turn_advs[0][0], 0.0)
        self.assertGreater(turn_advs[0][2], 0.0)
        self.assertLess(turn_advs[0][3], 0.0)
        self.assertGreater(turn_advs[1][1], 0.0)
        self.assertLess(turn_advs[1][2], 0.0)

        # 6) When mixed pass/fail, winning trajectory gets positive base + localized credit
        mixed_advs = compute_dual_granularity_turn_advantages(
            [1.05, 0.20, 0.15, -0.30],
            [b_ok, b_final_bad, b_ext_bad, [-0.50, 0.0, 0.0]],
            step_weight=0.35,
        )
        self.assertTrue(all(a > 0.0 for a in mixed_advs[0]))
        self.assertGreater(mixed_advs[0][-1], mixed_advs[0][0])
        self.assertGreater(mixed_advs[1][0], mixed_advs[1][-1])

    def test_first_wrong_transition_diagnostic(self) -> None:
        from tinker_js.polyglot_bench import compute_first_wrong_transition

        self.assertIsNone(compute_first_wrong_transition({"success": True}))
        mid = compute_first_wrong_transition(
            {
                "success": False,
                "grade": {
                    "expectedExternalCalls": 4,
                    "matchedExternalCalls": 2,
                    "failureCategory": "incorrect-external-request",
                },
            }
        )
        self.assertIsNotNone(mid)
        self.assertEqual(mid["step"], 3)
        self.assertEqual(mid["total_steps"], 5)
        self.assertEqual(mid["stage"], "mid_execution")

        final = compute_first_wrong_transition(
            {
                "success": False,
                "grade": {
                    "expectedExternalCalls": 4,
                    "matchedExternalCalls": 4,
                    "failureCategory": "wrong-stdout",
                },
            }
        )
        self.assertEqual(final["step"], 5)
        self.assertEqual(final["stage"], "final_outcome")

    def test_paired_counterfactual_grpo_cosampling_and_bonus(self) -> None:
        import numpy as np

        pool = [
            {"id": "p1_a", "pairId": "pair_1", "track": "cf"},
            {"id": "p1_b", "pairId": "pair_1", "track": "cf"},
            {"id": "p2_a", "pairId": "pair_2", "track": "cf"},
            {"id": "p2_b", "pairId": "pair_2", "track": "cf"},
            {"id": "solo_1", "track": "solo"},
        ]
        rng = np.random.default_rng(7)
        batch = sample_paired_batch(pool, 4, rng)
        ids = {r["id"] for r in batch}
        # Whenever a pair member is selected with room left, its partner is co-sampled!
        self.assertEqual(len(batch), 4)
        self.assertTrue(("p1_a" in ids and "p1_b" in ids) or ("p2_a" in ids and "p2_b" in ids))

        # Coupled bonus rewards passing both sides, gives 0 bonus when partner fails!
        row_a = pool[0]
        row_b = pool[1]
        row_c = pool[2]
        row_d = pool[3]
        adj = apply_paired_counterfactual_bonus(
            [
                (row_a, [True, False], [1.0, 0.0]),   # partner B has 100% pass -> +0.25 on pass
                (row_b, [True, True], [1.0, 1.0]),    # partner A has 50% pass -> +0.125 on pass
                (row_c, [True, True], [1.0, 1.0]),    # partner D has 0% pass -> +0.0 bonus (shortcut!)
                (row_d, [False, False], [0.0, 0.0]),
            ],
            bonus=0.25,
        )
        self.assertAlmostEqual(adj[0][0], 1.25, places=5)
        self.assertAlmostEqual(adj[0][1], 0.0, places=5)
        self.assertAlmostEqual(adj[1][0], 1.125, places=5)
        self.assertAlmostEqual(adj[2][0], 1.0, places=5)
        self.assertAlmostEqual(adj[3][0], 0.0, places=5)

    def test_recovery_rng_state_jsonl_pruning_and_row_max_turns(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        from tinker_js.stage17b_unified_rl import (
            _prune_jsonl_after_step,
            _resolve_vloop_max_turns,
            _restore_rng_state,
            _serialize_rng_state,
        )

        # 1. RNG state round-trips through JSON and reproduces exact draws
        rng1 = np.random.default_rng(1701)
        _ = rng1.integers(0, 1000, size=10)
        saved = json.loads(json.dumps(_serialize_rng_state(rng1)))
        expected_next = rng1.integers(0, 1000, size=15).tolist()

        rng2 = np.random.default_rng(9999)
        self.assertTrue(_restore_rng_state(rng2, saved))
        self.assertEqual(rng2.integers(0, 1000, size=15).tolist(), expected_next)

        # 2. Pruning JSONL drops uncommitted rows (> completed_step) cleanly
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rollout_trajectories.jsonl"
            p.write_text(
                "\n".join(json.dumps({"step": s, "id": f"r{s}"}) for s in (1, 2, 5, 6, 7)) + "\n",
                encoding="utf-8",
            )
            dropped = _prune_jsonl_after_step(p, 5)
            self.assertEqual(dropped, 2)
            kept_steps = [json.loads(ln)["step"] for ln in p.read_text().splitlines() if ln.strip()]
            self.assertEqual(kept_steps, [1, 2, 5])

            # When completed_step == 0, all prior uncommitted rows are cleared
            dropped_all = _prune_jsonl_after_step(p, 0)
            self.assertEqual(dropped_all, 3)
            self.assertEqual(p.read_text(), "")

        # 3. Per-row max_turns honors UI/LargeRepo verifier budget (bounded by hard cap)
        self.assertEqual(_resolve_vloop_max_turns({"verifier": {}}, 5), 5)
        self.assertEqual(_resolve_vloop_max_turns({"verifier": {}}, 24, env_kind="large_repo_loop"), 24)
        self.assertEqual(_resolve_vloop_max_turns({"verifier": {}}, 24, env_kind="visual_loop"), 6)
        self.assertEqual(_resolve_vloop_max_turns({"verifier": {"max_turns": 10}}, 24, env_kind="visual_loop"), 10)
        self.assertEqual(_resolve_vloop_max_turns({"verifier": {"max_turns": 10}}, 5), 10)
        self.assertEqual(_resolve_vloop_max_turns({"verifier": {"max_turns": 50}}, 5, hard_cap=16), 16)

    def test_anti_loop_clamping_reward_and_clean_replay_filter(self) -> None:
        from tinker_js.stage17b_unified_rl import (
            _is_clean_replay_row,
            clamp_ineligible_positive_advantages,
        )

        # 1. Failing non-truncated rollout in a 3-truncated group MUST NOT receive positive advantage
        raw_advs = compute_group_advantages([0.0, -0.55, -0.55, -0.55])
        self.assertGreater(raw_advs[0], 1.5)  # raw GRPO would give +1.732!
        clamped = clamp_ineligible_positive_advantages(raw_advs, [False, False, False, False])
        self.assertEqual(clamped[0], 0.0)
        self.assertLess(clamped[1], 0.0)
        skipped = clamp_ineligible_positive_advantages(raw_advs, [False, False, False, False], skip_all_fail=True)
        self.assertEqual(skipped, [0.0, 0.0, 0.0, 0.0])
        mixed = clamp_ineligible_positive_advantages([1.5, -0.5, -0.5, -0.5], [True, False, False, False], skip_all_fail=True)
        self.assertEqual(mixed, [1.5, -0.5, -0.5, -0.5])

        # 2. Loop penalty strictly lowers single/bridge/vloop rewards
        r_clean = compute_single_turn_reward(passed=False, score=0.0, gen_tokens=500, max_tokens=8192, loop_detected=False)
        r_loop = compute_single_turn_reward(passed=False, score=0.0, gen_tokens=500, max_tokens=8192, loop_detected=True)
        self.assertLess(r_loop, r_clean - 0.5)

        # 3. Clean replay filter rejects telegraphic broken-English & looping thinking rows
        bad_telegraphic = {
            "messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "We need answer by executing AWK CLI."}]}]
        }
        bad_loop = {
            "messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "\n".join(["Check state variable x=1 now."] * 8)}]}]
        }
        good_row = {
            "messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "Let's inspect the parser boundary condition and trace the off-by-one index."}]}]
        }
        self.assertFalse(_is_clean_replay_row(bad_telegraphic))
        self.assertFalse(_is_clean_replay_row(bad_loop))
        self.assertTrue(_is_clean_replay_row(good_row))

    def test_specialist_teacher_routing_and_normalization(self) -> None:
        from tinker_js.stage17b_unified_rl import (
            _normalize_specialist_teacher_map,
            resolve_specialist_teacher_sampler,
        )

        norm = _normalize_specialist_teacher_map(
            {"wave45": "tinker://hw/s1", "wave45f_mujoco": "tinker://mujoco/s2", "  ": "ignored"}
        )
        self.assertEqual(norm, (("wave45", "tinker://hw/s1"), ("wave45f_mujoco", "tinker://mujoco/s2")))

        default_s = object()
        hw_s = object()
        mj_s = object()
        formal_s = object()
        samplers = {"wave45": hw_s, "wave45f_mujoco": mj_s, "lean4": formal_s}

        # Most specific (longest) matching key wins!
        t, k = resolve_specialist_teacher_sampler(
            {"track": "wave45f-mujoco-control", "verifier": {"kind": "wave45f_mujoco_control_live_v1"}},
            samplers,
            default_s,
        )
        self.assertIs(t, mj_s)
        self.assertEqual(k, "wave45f_mujoco")

        # Broader key matches other Wave 45 tracks
        t2, k2 = resolve_specialist_teacher_sampler(
            {"_source_name": "wave45_hardware_control", "verifier": {"kind": "wave45a_scpi_visa_live_v1"}},
            samplers,
            default_s,
        )
        self.assertIs(t2, hw_s)
        self.assertEqual(k2, "wave45")

        # Unmatched row falls back cleanly to on-policy self-teacher (`default_s`)
        t3, k3 = resolve_specialist_teacher_sampler(
            {"track": "wave30-python-bugfix", "language": "python"},
            samplers,
            default_s,
        )
        self.assertIs(t3, default_s)
        self.assertIsNone(k3)

    def test_bridge_truncation_normalization_fwt_sample_index_and_passed_false_replay_filter(self) -> None:
        from tinker_js.stage17b_unified_rl import (
            _is_clean_replay_row,
            compute_bridge_reward,
            compute_bridge_turn_deltas,
            normalize_bridge_failure_category,
        )

        # 1. `truncated_sample` and `generated_token_budget_exceeded` MUST be marked truncated and receive negative reward
        fc_t, is_tr_t = normalize_bridge_failure_category(
            {"success": False, "reason": "truncated_sample", "matchedExternalCalls": 2, "expectedExternalCalls": 4},
            [{"stop_reason": "length", "complete": False}],
        )
        self.assertEqual(fc_t, "truncated_sample")
        self.assertTrue(is_tr_t)
        rew_t = compute_bridge_reward(
            success=False,
            gen_tokens=4096,
            max_generated_tokens=14336,
            failure_category=fc_t,
            matched_external=2,
            expected_external=4,
            truncation_penalty=0.65,
        )
        self.assertAlmostEqual(rew_t, -0.65, places=5)

        fc_b, is_tr_b = normalize_bridge_failure_category(
            {"success": False, "reason": "generated_token_budget_exceeded", "matchedExternalCalls": 1, "expectedExternalCalls": 2},
            [{"stop_reason": "stop", "complete": True}],
        )
        self.assertEqual(fc_b, "generated_token_budget_exceeded")
        self.assertTrue(is_tr_b)
        rew_b = compute_bridge_reward(
            success=False,
            gen_tokens=14336,
            max_generated_tokens=14336,
            failure_category=fc_b,
            matched_external=1,
            expected_external=2,
            truncation_penalty=0.65,
        )
        self.assertLess(rew_b, 0.0)

        # 2. Exact failing sample index localizes blame onto turn 3 (not call count 1!) when 2 inspection turns precede calls
        deltas = compute_bridge_turn_deltas(
            4,
            success=False,
            matched_external=1,
            expected_external=2,
            failure_category="incorrect-external-request",
            failing_sample_index=3,
        )
        self.assertEqual(deltas, [0.20, 0.20, 0.20, -0.50])

        # 3. Clean replay filter strictly rejects `passed=False` and `truncated=True` rows
        self.assertFalse(_is_clean_replay_row({"passed": False, "score": 0.90, "messages": []}))
        self.assertFalse(_is_clean_replay_row({"passed": True, "truncated": True, "messages": []}))
        self.assertTrue(_is_clean_replay_row({"passed": True, "truncated": False, "messages": []}))

        # 4. End-to-end optimality RL continuous reward ranking among feasible passing rollouts
        r_bin = compute_single_turn_reward(passed=True, score=1.0, gen_tokens=500, max_tokens=8192, concise_bonus=0.0)
        r_sub = compute_single_turn_reward(passed=True, score=0.75, gen_tokens=500, max_tokens=8192, concise_bonus=0.0)
        r_sup = compute_single_turn_reward(passed=True, score=1.15, gen_tokens=500, max_tokens=8192, concise_bonus=0.0)
        r_infeas = compute_single_turn_reward(passed=False, score=0.0, gen_tokens=500, max_tokens=8192, concise_bonus=0.0)
        self.assertAlmostEqual(r_bin, 1.0, places=5)
        self.assertGreater(r_sup, r_bin)
        self.assertGreater(r_bin, r_sub)
        self.assertGreater(r_sub, r_infeas + 0.8)
        # Quality-over-conciseness ordering in Phase B optimality config (concise_bonus=0.02):
        r_opt_long = compute_single_turn_reward(passed=True, score=1.25, gen_tokens=6000, max_tokens=8192, concise_bonus=0.02)
        r_ref_short = compute_single_turn_reward(passed=True, score=1.00, gen_tokens=1000, max_tokens=8192, concise_bonus=0.02)
        self.assertGreater(r_opt_long, r_ref_short)

        # 5. Exact generated_token_budget_exhausted is normalized as truncated and negatively penalized
        fc_ex, is_tr_ex = normalize_bridge_failure_category(
            {"success": False, "reason": "generated_token_budget_exhausted", "matchedExternalCalls": 1, "expectedExternalCalls": 2},
            [{"stop_reason": "stop", "complete": True}],
        )
        self.assertEqual(fc_ex, "generated_token_budget_exhausted")
        self.assertTrue(is_tr_ex)
        self.assertLess(
            compute_bridge_reward(
                success=False, gen_tokens=14336, max_generated_tokens=14336,
                failure_category=fc_ex, matched_external=1, expected_external=2, truncation_penalty=0.65,
            ),
            0.0,
        )

        # 6. Short specialist route key `"c"` does NOT match a Bash row from `wave48_c_bash_wasm`!
        from tinker_js.stage17b_unified_rl import resolve_specialist_teacher_sampler
        c_spec, bash_spec, def_spec = object(), object(), object()
        t_bash, k_bash = resolve_specialist_teacher_sampler(
            {"_source_name": "wave48_c_bash_wasm", "language": "bash", "track": "bash-messy-io"},
            {"c": c_spec, "lang:bash": bash_spec},
            def_spec,
        )
        self.assertIs(t_bash, bash_spec)
        self.assertEqual(k_bash, "lang:bash")
        t_bash2, k_bash2 = resolve_specialist_teacher_sampler(
            {"_source_name": "wave48_c_bash_wasm", "language": "bash", "track": "bash-messy-io"},
            {"c": c_spec},
            def_spec,
        )
        self.assertIs(t_bash2, def_spec)
        self.assertIsNone(k_bash2)
        t_c, k_c = resolve_specialist_teacher_sampler(
            {"_source_name": "wave48_c_bash_wasm", "language": "c", "track": "c-messy-io"},
            {"c": c_spec},
            def_spec,
        )
        self.assertIs(t_c, c_spec)
        self.assertEqual(k_c, "c")

        # 7. Handover post-gold extraction returns empty when row has no reference handover boundary
        from tinker_js.runner import _extract_post_handover_gold
        rem_no_ho, pre_no_ho = _extract_post_handover_gold(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "done"}]}
        )
        self.assertEqual(rem_no_ho, [])
        self.assertIsNone(pre_no_ho)

        # 8. AutonomousNumController propagates shared_candidate_ids & logit_scale for 2-slot and 20-slot readouts
        from tinker_num.autonomous_protocol import AutonomousNumController, format_num_readout_trigger
        from tinker_num.log_odds_head import SAFE_UNUSED_SPECIAL_IDS
        ctrl = AutonomousNumController(
            candidate_pool=tuple(SAFE_UNUSED_SPECIAL_IDS[25:42]),
            shared_candidate_ids=True,
            logit_scale=0.2,
        )
        for n_dim, n_slots in ((32, 2), (320, 20)):
            trig_txt = format_num_readout_trigger("track_f_3dgs", n_dim, n_slots)
            from tinker_num.autonomous_protocol import parse_num_readout_trigger
            tr = parse_num_readout_trigger(trig_txt)
            assert tr is not None
            sp = tr.to_readout_spec(
                candidate_pool=ctrl.candidate_pool,
                shared_candidate_ids=ctrl.shared_candidate_ids,
                logit_scale=ctrl.logit_scale,
            )
            self.assertTrue(sp.shared_candidate_ids)
            self.assertAlmostEqual(sp.logit_scale, 0.2)
            self.assertEqual(sp.num_slots, n_slots)
            self.assertEqual(len(sp.slot_candidate_ids(n_slots - 1)), 17)

        # 9. load_weighted_sft_pool honors per-source `languages` filter for specialist quotas
        import json as _json
        import tempfile as _tempfile
        from pathlib import Path as _Path
        from tinker_js.multimodal_stage17 import load_weighted_sft_pool

        with _tempfile.TemporaryDirectory() as td:
            src_path = _Path(td) / "mix.jsonl"
            src_path.write_text(
                "\n".join(
                    _json.dumps(r)
                    for r in [
                        {"id": "c1", "language": "c", "split": "train"},
                        {"id": "b1", "task": {"language": "bash"}, "split": "train"},
                        {"id": "p1", "language": "python", "split": "train"},
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            filtered_rows = load_weighted_sft_pool(
                [{"name": "cbw", "path": str(src_path), "languages": ["c", "bash"], "repeat": 2}],
                seed=7,
            )
            self.assertEqual(len(filtered_rows), 4)
            self.assertEqual({r["id"] for r in filtered_rows}, {"c1", "b1"})


if __name__ == "__main__":
    unittest.main()
