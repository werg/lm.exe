"""Targeted unit tests for static-audit RL/Algo/Ledger fixes and principled upgrades:
  1. `compute_env_turn_deltas` Turn-0 neutral baseline & clean-pass DG-GRPO >= 0 clamp.
  2. Pre-downsample `seen_task_ledger` filtering in `load_weighted_sft_pool` + handover `source_id`.
  3. Per-turn thinking-only `_is_clean_distill_trajectory` (no false drops on `}` / `</tool_call>`).
  4. `build_multimodal_rl_datum` regularizer scaling (zero 16x short-vs-long distortion).
  5. `seen_task_ledger` `raw_prompt_hash` + `env_prompt_hash` ingestion and lookup.
  6. `sample_unique_weighted_replay_batch` deduplication & weighted sampling without replacement.
  7. `sample_paired_batch` `seen_task_keys` discipline (no displaced-candidate poisoning, co-sampled partners tracked).
  8. `MidRolloutLoopGuard` empty `visible` action tracking (`"<empty>"`) & `compute_effective_loop_penalty` cap.
  9. `apply_stream_grad_weights`, `anchor_kl_scale` on `ll_anchors`, and `compute_lr_schedule_mult` (`lr_min_mult`).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker import types
from tinker_js import seen_task_ledger as stl
from tinker_js.likelihood_opsd_rl import MidRolloutLoopGuard, run_likelihood_opsd_turn_group
from tinker_js.multimodal_stage17 import load_weighted_sft_pool
from tinker_js.stage17b_unified_rl import (
    DifficultyWeightedSampler,
    Stage17BRLConfig,
    _expand_handover_pool,
    _is_clean_distill_trajectory,
    _is_clean_replay_row,
    apply_stream_grad_weights,
    build_multimodal_rl_datum,
    compute_dual_granularity_turn_advantages,
    compute_effective_loop_penalty,
    compute_env_turn_deltas,
    compute_lr_schedule_mult,
    main as rl_main,
    sample_paired_batch,
    sample_unique_weighted_replay_batch,
)


def test_turn0_no_self_sabotage_and_clean_pass_dg_grpo_clamp() -> None:
    # Turn 0 inspection returning score 0.0 must have delta 0.0 (NOT -0.50!)
    deltas = compute_env_turn_deltas(
        [0.0, 0.0, 0.0, 1.0],
        [False, False, False, False],
        final_passed=True,
        submitted_final=True,
    )
    assert deltas == pytest.approx([0.0, 0.0, 0.0, 1.35])

    # Clean passing 12-turn episode where 11 turns have delta=0.0 and final turn has delta=+1.35:
    # without clamping, mean_d > 0 pushes early turns negative; with clean_pass_flags they clamp >= 0.0!
    long_pass_deltas = [0.0] * 11 + [1.35]
    short_pass_deltas = [1.35]
    fail_deltas = [0.0, -0.25]
    advs = compute_dual_granularity_turn_advantages(
        [1.02, 1.05, 0.0],
        [long_pass_deltas, short_pass_deltas, fail_deltas],
        step_weight=0.25,
        clean_pass_flags=[True, True, False],
    )
    assert all(a >= 0.0 for a in advs[0])
    assert all(a >= 0.0 for a in advs[1])
    assert advs[2][-1] < 0.0


def test_pre_downsample_row_filter_unlocks_unseen_rows_and_preserves_handover_source_id(tmp_path: Path) -> None:
    src = tmp_path / "tasks.jsonl"
    rows = [{"id": f"task_{i:02d}", "language": "python", "split": "train"} for i in range(20)]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    seen_ids = {f"task_{i:02d}" for i in range(10)}
    # With pre-downsample row_filter + max_rows=10, we MUST get ALL 10 unseen tasks (not ~5)!
    loaded = load_weighted_sft_pool(
        [{"name": "t", "path": str(src), "max_rows": 10}],
        seed=7,
        row_filter=lambda r: r["id"] not in seen_ids,
    )
    assert len(loaded) == 10
    assert {r["id"] for r in loaded} == {f"task_{i:02d}" for i in range(10, 20)}

    # _expand_handover_pool preserves source_id = base_id on expanded segments
    repo_row = {
        "id": "repo_orig_42",
        "env_kind": "large_repo_loop",
        "messages": [{"role": "user", "content": "final"}],
        "handover_events": [
            {"pre_handover_messages": [{"role": "user", "content": "seg0"}]},
        ],
    }
    expanded = _expand_handover_pool([repo_row])
    assert len(expanded) == 2
    assert expanded[0]["id"] == "repo_orig_42::ho_seg0"
    assert expanded[0]["source_id"] == "repo_orig_42"
    assert "repo_orig_42" in stl.extract_row_task_keys(expanded[0])


def test_clean_distill_trajectory_allows_repeated_code_delimiters_and_rejects_thinking_loops() -> None:
    # Multi-turn clean passing trajectory with many `}` and `</tool_call>` lines in visible text
    clean_multi_turn = {
        "messages": [
            {"role": "user", "content": "Fix repo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Inspecting main.c to locate the buffer length mismatch."},
                    {"type": "text", "text": "<tool_call>\n{\"name\":\"repo.read\"}\n</tool_call>\n{\n}\n{\n}\n"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Patching the off-by-one loop bound in parse_header."},
                    {"type": "text", "text": "<tool_call>\n{\"name\":\"repo.edit\"}\n</tool_call>\n}\n}\n}\n"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Tests pass; submitting final answer."},
                    {"type": "text", "text": "<tool_call>\n{\"name\":\"repo.run_test\"}\n</tool_call>\n}\n}\n"},
                ],
            },
        ]
    }
    assert _is_clean_distill_trajectory(clean_multi_turn) is True

    # Genuine thinking repetition loop MUST still be rejected
    looping_thinking = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "\n".join(["Wait let me re-check the exact byte offset here."] * 10),
                    },
                    {"type": "text", "text": "done"},
                ],
            }
        ]
    }
    assert _is_clean_distill_trajectory(looping_thinking) is False


def test_build_multimodal_rl_datum_no_short_vs_long_regularizer_distortion() -> None:
    pmi = types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[1, 2, 3, 4])])
    short_toks = list(range(10, 74))      # 64 tokens
    long_toks = list(range(10, 1034))     # 1024 tokens (16x longer!)
    delta_val = -0.08

    # 1. Default delta_norm=None: per-token regularizer deltas are identical (1.0x, NOT 16x!)
    d_short = build_multimodal_rl_datum(
        pmi, short_toks, [-0.5] * 64, 0.0, length_norm_power=1.0, token_advantage_deltas=[delta_val] * 64
    )
    d_long = build_multimodal_rl_datum(
        pmi, long_toks, [-0.5] * 1024, 0.0, length_norm_power=1.0, token_advantage_deltas=[delta_val] * 1024
    )
    assert d_short is not None and d_long is not None
    assert float(d_short.loss_fn_inputs["advantages"].to_numpy()[-1]) == pytest.approx(delta_val, abs=1e-6)
    assert float(d_long.loss_fn_inputs["advantages"].to_numpy()[-1]) == pytest.approx(delta_val, abs=1e-6)

    # 2. Shared step-uniform delta_norm=512.0: per-token deltas match exactly across 64 vs 1024 tokens,
    #    while sequence-level advantage=1.0 still sums to 1.0 on both!
    d_s2 = build_multimodal_rl_datum(
        pmi, short_toks, [-0.5] * 64, 1.0, length_norm_power=1.0,
        token_advantage_deltas=[delta_val] * 64, delta_norm=512.0,
    )
    d_l2 = build_multimodal_rl_datum(
        pmi, long_toks, [-0.5] * 1024, 1.0, length_norm_power=1.0,
        token_advantage_deltas=[delta_val] * 1024, delta_norm=512.0,
    )
    assert d_s2 is not None and d_l2 is not None
    s_advs = d_s2.loss_fn_inputs["advantages"].to_numpy()[-64:]
    l_advs = d_l2.loss_fn_inputs["advantages"].to_numpy()[-1024:]
    # Subtract sequence-level per_tok_adv -> remaining delta is identical (-0.08 / 512.0) on both!
    assert float(s_advs[0] - (1.0 / 64.0)) == pytest.approx(delta_val / 512.0, abs=1e-6)
    assert float(l_advs[0] - (1.0 / 1024.0)) == pytest.approx(delta_val / 512.0, abs=1e-6)


def test_seen_ledger_ingests_raw_and_env_prompt_hashes_without_double_counting(tmp_path: Path) -> None:
    raw_row = {"id": "vloop_task_99", "prompt": "Port repo src:// to dst://."}
    raw_ph = stl.compute_prompt_hash(raw_row)
    env_msgs = [{"role": "user", "content": "[WRAPPED ENV HEADER]\nPort repo src:// to dst://.\nFiles: a.py"}]
    env_ph = stl.compute_prompt_hash({"messages": env_msgs})
    assert raw_ph != env_ph

    run_dir = tmp_path / "runs" / "inkling-v17-stage26-test"
    run_dir.mkdir(parents=True)
    # 4 rollouts in the same step/group for vloop_task_99
    with (run_dir / "rollout_trajectories.jsonl").open("w", encoding="utf-8") as fh:
        for g in range(4):
            fh.write(json.dumps({
                "schema": "lm-exe-rl-trajectory/v1",
                "step": 1,
                "source": "visual_loop",
                "id": f"step0001_vloop_vloop_task_99_g{g}",
                "task_id": "vloop_task_99",
                "raw_prompt_hash": raw_ph,
                "env_prompt_hash": env_ph,
                "messages": env_msgs,
            }) + "\n")

    ledger, _stats = stl.bootstrap_ledger(runs_dir=tmp_path / "runs", repo_root=tmp_path)
    assert ledger["tasks"]["vloop_task_99"]["rl_exposures"] == 1
    assert ledger["prompt_hashes"][raw_ph]["rl_exposures"] == 1
    assert ledger["prompt_hashes"][env_ph]["rl_exposures"] == 1

    # Renamed raw visual_loop task MUST now match via raw_prompt_hash (100% instead of 0%!)
    renamed_raw = {"id": "vloop_task_renamed", "prompt": "Port repo src:// to dst://."}
    exp = stl.get_row_exposures(renamed_raw, ledger)
    assert exp["rl_exposures"] == 1
    assert exp["matched_by"] == "prompt_hash"


def test_replay_dedup_weighted_sampling_and_sample_paired_batch_seen_discipline() -> None:
    # 1. sample_unique_weighted_replay_batch never emits intra-batch duplicates even with repeat=5
    pool = (
        [{"id": "hot_task"} for _ in range(5)]
        + [{"id": "normal_1"}, {"id": "normal_2"}, {"id": "normal_3"}]
    )
    rng = np.random.default_rng(123)
    for _ in range(20):
        batch = sample_unique_weighted_replay_batch(pool, 4, rng)
        ids = [r["id"] for r in batch]
        assert len(ids) == len(set(ids)) == 4

    # 2. sample_paired_batch marks ONLY returned rows (including co-sampled partner) as seen,
    #    never displaced candidates, and respects seen_task_keys for co-sampled partners!
    paired_pool = [
        {"id": "p1_a", "pairId": "p1", "track": "t"},
        {"id": "p1_b", "pairId": "p1", "track": "t"},
        {"id": "p2_a", "pairId": "p2", "track": "t"},
        {"id": "p2_b", "pairId": "p2", "track": "t"},
        {"id": "solo_1", "track": "t"},
        {"id": "solo_2", "track": "t"},
    ]
    sampler = DifficultyWeightedSampler(one_epoch_unique=True)
    rng2 = np.random.default_rng(9)
    b1 = sample_paired_batch(paired_pool, 2, rng2, diff_sampler=sampler)
    b1_ids = {r["id"] for r in b1}
    assert len(b1) == 2
    # Exact match: ONLY the 2 returned rows are in seen_task_keys (no displaced candidate leaked!)
    assert sampler.seen_task_keys == b1_ids

    # Next two batches of size 2 must cover the remaining 4 unique tasks with ZERO repeats
    b2 = sample_paired_batch(paired_pool, 2, rng2, diff_sampler=sampler)
    b3 = sample_paired_batch(paired_pool, 2, rng2, diff_sampler=sampler)
    all_sampled = [r["id"] for r in (b1 + b2 + b3)]
    assert len(all_sampled) == 6
    assert set(all_sampled) == {r["id"] for r in paired_pool}


def test_mid_rollout_loop_guard_tracks_empty_visible_actions_and_loop_penalty_cap() -> None:
    guard = MidRolloutLoopGuard(repeat_1cycle=2)
    ab1, _ = guard.record_turn(action_sig="", obs_sig="error: no tool call", turn_loop=False)
    assert ab1 is False
    assert guard.history[-1][0] == "<empty>"
    ab2, reason = guard.record_turn(action_sig="   ", obs_sig="error: no tool call", turn_loop=False)
    assert ab2 is True
    assert "1cycle" in reason

    # Loop penalty cap protects reward scale while allowing opt-out via cap<=0
    assert compute_effective_loop_penalty(0.60, 1.0, 1.50) == pytest.approx(0.60)
    assert compute_effective_loop_penalty(1.00, 3.0, 1.50) == pytest.approx(1.50)
    assert compute_effective_loop_penalty(1.00, 3.0, 0.0) == pytest.approx(3.00)


def test_stream_grad_weights_cosine_floor_and_ll_anchor_kl_scale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Cosine floor `lr_min_mult` preserves 0.2 default and supports gentle 0.7 floor
    assert compute_lr_schedule_mult(6, 6, warmup_fraction=0.0, lr_min_mult=0.2) == pytest.approx(0.2, abs=1e-6)
    assert compute_lr_schedule_mult(6, 6, warmup_fraction=0.0, lr_min_mult=0.7) == pytest.approx(0.7, abs=1e-6)
    assert compute_lr_schedule_mult(1, 6, warmup_fraction=0.0, lr_min_mult=0.7) == pytest.approx(1.0, abs=1e-6)

    # 2. apply_stream_grad_weights enforces exact target L1 mass ratios while preserving total L1 mass
    pmi = types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[1, 2, 3])])
    d_bridge = build_multimodal_rl_datum(pmi, [10, 11, 12, 13], [-0.5] * 4, 1.0, length_norm_power=1.0)
    d_ll_1 = build_multimodal_rl_datum(pmi, [20, 21, 22, 23], [-0.5] * 4, 2.0, length_norm_power=1.0)
    d_ll_2 = build_multimodal_rl_datum(pmi, [30, 31, 32, 33], [-0.5] * 4, 2.0, length_norm_power=1.0)
    assert d_bridge is not None and d_ll_1 is not None and d_ll_2 is not None
    # Raw L1 masses: bridge=1.0, ll_opsd=4.0 (total=5.0)
    balanced = apply_stream_grad_weights(
        {"bridge": [d_bridge], "ll_opsd": [d_ll_1, d_ll_2]},
        {"bridge": 1.0, "ll_opsd": 0.5},
    )
    b_mass = float(np.abs(balanced[0].loss_fn_inputs["advantages"].to_numpy()).sum())
    ll_mass = sum(float(np.abs(d.loss_fn_inputs["advantages"].to_numpy()).sum()) for d in balanced[1:])
    assert b_mass + ll_mass == pytest.approx(5.0, abs=1e-4)
    assert b_mass / ll_mass == pytest.approx(2.0, abs=1e-4)

    # 3. Mild Reference-KL on `ll_anchors` when `anchor_kl_scale > 0`
    class _FakeFut:
        def __init__(self, val: Any) -> None:
            self._v = val

        def result(self) -> Any:
            return self._v

    class _FakeSampler:
        def sample(self, prompt: Any, num_samples: int, sampling_params: Any) -> Any:
            return _FakeFut(SimpleNamespace(sequences=[
                SimpleNamespace(tokens=[50, 51, 52, 99], logprobs=[-0.5, -0.5, -0.5, -0.5]),
                SimpleNamespace(tokens=[60, 61, 99], logprobs=[-0.4, -0.4, -0.4]),
            ]))

        def compute_logprobs(self, full_mi: Any, prompt_logprobs_last_n: int = 0) -> Any:
            return _FakeFut([-0.2] * max(1, int(prompt_logprobs_last_n)))

    class _FakeRef:
        def __init__(self) -> None:
            self.calls = 0

        def compute_logprobs(self, full_mi: Any, prompt_logprobs_last_n: int = 0) -> Any:
            self.calls += 1
            return _FakeFut([-1.0] * max(1, int(prompt_logprobs_last_n)))

    turn_target = {
        "thinking_prompt_mi": types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[1, 2, 3, 4])]),
        "target_action_tokens": [70, 71, 72],
        "teacher_thinking_prompt_mi": None,
        "is_tool_call": False,
    }
    ref_s = _FakeRef()
    res = run_likelihood_opsd_turn_group(
        _FakeSampler(),
        turn_target,
        (97, 98, 99),
        group_size=2,
        max_thought_tokens=64,
        temperature=0.8,
        temperature_spread=0.0,
        target_anchor_weight=0.25,
        opsd_coef=0.0,
        reference_sampler=ref_s,
        reference_kl_coef=0.20,
        anchor_kl_scale=0.25,
        datum_length_norm_power=1.0,
    )
    # 2 thinking datums + 2 anchor datums -> 4 ref calls when anchor_kl_scale=0.25!
    assert res["anchor_datums"] == 2
    assert ref_s.calls == 4

    # 4. CLI & JSON parsing for new config knobs
    import tinker_js.stage17b_unified_rl as rl_mod

    captured: list[Stage17BRLConfig] = []
    monkeypatch.setattr(rl_mod, "run_stage17b_unified_rl", lambda cfg, **kw: (captured.append(cfg), {"ok": True})[1])
    cfg_p = tmp_path / "cfg_upgrades.json"
    cfg_p.write_text(
        json.dumps({
            "output_dir": str(tmp_path / "out"),
            "rl_steps": 6,
            "lr_min_mult": 0.7,
            "ll_anchor_kl_scale": 0.25,
            "loop_penalty_cap": 1.25,
            "stream_grad_weights": {"bridge": 1.0, "vloop": 1.0, "single_turn": 1.0, "ll_opsd": 0.5},
        }),
        encoding="utf-8",
    )
    assert rl_main(["--config", str(cfg_p), "--dry-run"]) == 0
    c = captured[-1]
    assert c.lr_min_mult == pytest.approx(0.7)
    assert c.ll_anchor_kl_scale == pytest.approx(0.25)
    assert c.loop_penalty_cap == pytest.approx(1.25)
    assert dict(c.stream_grad_weights) == {"bridge": 1.0, "vloop": 1.0, "single": 1.0, "ll_opsd": 0.5}
    # Clean replay filter catches broken telegraphic rows (applied to likelihood_rl_pool too)
    assert _is_clean_replay_row(
        {"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "We need answer fast"}]}]}
    ) is False
