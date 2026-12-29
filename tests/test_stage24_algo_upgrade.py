"""Comprehensive unit tests for Stage 24 Algorithmic Upgrades in `stage17b_unified_rl.py`:

1. Online Verified-Win Self-Distillation (`OnlineVerifiedWinBuffer`, `build_token_masked_sft_datum`,
   `build_online_win_sft_datums`):
   - Strict hygiene filtering (rejects failed, low-score, truncated, looping, thinking-loop, empty).
   - Best-of-N per-task upgrade (score -> reward -> shorter generated tokens).
   - Family-stratified round-robin sampling + least-replayed prioritization + ring eviction + resume serialization.
   - Exact prompt-0 / assistant-weighted token-masked SFT datum construction.
2. Family-Stratified Replay Shield (`classify_training_family`, `sample_family_stratified_replay_batch`,
   `load_weighted_sft_pool` `_source_family` propagation):
   - Guaranteed balanced slots across all promotion families.
   - Strict `bugres_no_overheal` cap even under 100x repeat skew or exhausted sibling families.
   - Strict per-source cap (`replay_source_max_frac`) and zero-duplicate uniqueness.
3. Adaptive Trust-Region KL Controller + Advantage Variance Guard (`AdaptiveKLController`,
   `compute_group_advantages`, `compute_dual_granularity_turn_advantages`, `clip_advantages`):
   - Smooth `rl_lr` damping + `reference_kl_coef` boost on `step_kl > target_kl`, floor/ceiling bounds,
     deadband stability, smooth recovery, and resume serialization.
   - Symmetric per-group and per-turn advantage clipping preventing outlier negative collapse.
4. Backward Compatibility & Stage 24 Config / Wave 30 Wiring Validation:
   - Existing Stage 23f / Stage 48 configs load with all new Stage 24 features disabled by default.
   - Stage 24 config has zero unknown keys, valid paths, and clean Wave 30 wiring via helper script.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker import types
from tinker_js.multimodal_stage17 import load_weighted_sft_pool
from tinker_js.stage17b_unified_rl import (
    AdaptiveKLController,
    OnlineVerifiedWinBuffer,
    Stage17BRLConfig,
    build_token_masked_sft_datum,
    classify_training_family,
    clip_advantages,
    compute_dual_granularity_turn_advantages,
    compute_group_advantages,
    sample_family_stratified_replay_batch,
    sample_unique_weighted_replay_batch,
    validate_stage17b_config_keys,
)
from build_stage24_wave30_config import build_stage24_config


def _make_clean_traj(
    *,
    task_id: str,
    source_name: str = "bug_resilience_heal_patch",
    source: str = "visual_loop",
    passed: bool = True,
    score: float = 1.0,
    reward: float = 1.15,
    gen_tokens: int = 320,
    truncated: bool = False,
    loop_detected: bool = False,
    submitted_final: bool = True,
    thinking: str = "Check diff, apply minimal edit_file fix, run tests.",
) -> dict[str, Any]:
    return {
        "id": f"traj_{task_id}_{gen_tokens}",
        "task_id": task_id,
        "source": source,
        "source_name": source_name,
        "passed": passed,
        "submitted_final": submitted_final,
        "score": score,
        "reward": reward,
        "generated_tokens": gen_tokens,
        "truncated": truncated,
        "loop_detected": loop_detected,
        "messages": [
            {"role": "user", "content": f"Solve task {task_id}"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": "<tool_call>{\"name\":\"edit_file\"}</tool_call>"},
                ],
            },
            {"role": "tool", "content": "OK: tests passed"},
            {"role": "assistant", "content": "Patched and verified."},
        ],
    }


# ---------------------------------------------------------------------------
# 1. Online Verified-Win Self-Distillation (ReST-EM Buffer & SFT Datum)
# ---------------------------------------------------------------------------


def test_online_win_buffer_hygiene_and_best_of_n_dedup() -> None:
    buf = OnlineVerifiedWinBuffer(min_score=0.95, max_per_family=8)

    # Rejected cases: failed, low score, truncated, looping, unsubmitted, thinking repetition loop, no assistant msg
    assert not buf.add(_make_clean_traj(task_id="f1", passed=False))
    assert not buf.add(_make_clean_traj(task_id="f2", score=0.80))
    assert not buf.add(_make_clean_traj(task_id="f3", truncated=True))
    assert not buf.add(_make_clean_traj(task_id="f4", loop_detected=True))
    assert not buf.add(_make_clean_traj(task_id="f5", submitted_final=False))
    assert not buf.add(_make_clean_traj(task_id="f6", thinking=("Wait let me check again.\n" * 16)))
    no_asst = _make_clean_traj(task_id="f7")
    no_asst["messages"] = [{"role": "user", "content": "only user"}]
    assert not buf.add(no_asst)
    assert buf.total_size() == 0

    # Clean win accepted
    assert buf.add(_make_clean_traj(task_id="t1", score=1.0, reward=1.10, gen_tokens=500), step=1)
    assert buf.total_size() == 1

    # Worse duplicate for same task_id rejected
    assert not buf.add(_make_clean_traj(task_id="t1", score=1.0, reward=1.05, gen_tokens=450), step=1)
    assert not buf.add(_make_clean_traj(task_id="t1", score=1.0, reward=1.10, gen_tokens=600), step=1)

    # Better (same score & reward, strictly shorter tokens) upgrades Best-of-N winner!
    assert buf.add(_make_clean_traj(task_id="t1", score=1.0, reward=1.10, gen_tokens=280), step=2)
    assert buf.total_size() == 1
    sampled = buf.sample_stratified(4, np.random.default_rng(0))
    assert len(sampled) == 1
    assert sampled[0]["generated_tokens"] == 280


def test_online_win_buffer_family_stratification_prioritization_and_resume() -> None:
    buf = OnlineVerifiedWinBuffer(min_score=0.99, max_per_family=3)
    # 5 bugres_patch wins (ring evicts oldest 2 -> retains 3), 2 lean4_1shot, 2 psb, 1 specialize
    for i in range(5):
        buf.add(_make_clean_traj(task_id=f"br_{i}", source_name="bug_resilience_heal_patch"), step=1)
    for i in range(2):
        buf.add(_make_clean_traj(task_id=f"ln_{i}", source_name="wave29a_mathlib4_vloop"), step=1)
    for i in range(2):
        buf.add(_make_clean_traj(task_id=f"psb_{i}", source_name="wave23b_psb_bridge", source="bridge"), step=1)
    buf.add(_make_clean_traj(task_id="sp_0", source_name="wave25b_specialize_entry_clean_vloop"), step=1)

    counts = buf.family_counts()
    assert counts == {"bugres_patch": 3, "lean4_1shot": 2, "psb": 2, "specialize": 1}
    assert buf.total_size() == 8

    # Stratified sample of size 4 must draw EXACTLY 1 win from EACH of the 4 active families!
    rng = np.random.default_rng(42)
    batch1 = buf.sample_stratified(4, rng)
    assert len(batch1) == 4
    fams1 = {classify_training_family(x) for x in batch1}
    assert fams1 == {"bugres_patch", "lean4_1shot", "psb", "specialize"}

    # Second sample of size 4 should prioritize UNUSED wins (sft_uses == 0) in multi-item families!
    batch2 = buf.sample_stratified(4, rng)
    ids1 = {x["task_id"] for x in batch1}
    ids2 = {x["task_id"] for x in batch2}
    # For bugres_patch, lean4_1shot, psb (all had >=2 items), batch2 must pick fresh unseen task_ids
    for fam in ("bugres_patch", "lean4_1shot", "psb"):
        b1_fam = {x["task_id"] for x in batch1 if classify_training_family(x) == fam}
        b2_fam = {x["task_id"] for x in batch2 if classify_training_family(x) == fam}
        assert b1_fam.isdisjoint(b2_fam), f"Family {fam} reused item before exhausting fresh wins"

    # State serialization / resume round-trip
    snap = buf.to_dict()
    buf_restored = OnlineVerifiedWinBuffer(min_score=0.99, max_per_family=3)
    buf_restored.load_dict(snap)
    assert buf_restored.family_counts() == counts
    assert buf_restored.total_size() == 8


def test_build_token_masked_sft_datum_exact_assistant_mask() -> None:
    prompt_mi = types.ModelInput(chunks=[types.EncodedTextChunk(tokens=[101, 102, 103, 104])])
    gen_tokens = [201, 202, 203, 204]
    datum = build_token_masked_sft_datum(prompt_mi, gen_tokens, max_ctx=128, example_weight_scale=256.0)
    assert datum is not None
    weights = list(datum.loss_fn_inputs["weights"].data)
    targets = list(datum.loss_fn_inputs["target_tokens"].data)
    assert len(weights) == len(targets) == 7  # 4 prompt + 4 gen - 1 shift
    # First 3 target positions belong to prompt -> weight MUST be 0.0
    assert all(w == pytest.approx(0.0) for w in weights[:3])
    # Last 4 target positions are assistant tokens -> equal positive weights summing to 256.0
    assert all(w == pytest.approx(64.0) for w in weights[3:])
    assert sum(weights) == pytest.approx(256.0)
    assert targets[3:] == gen_tokens
    # Over-context safely returns None
    assert build_token_masked_sft_datum(prompt_mi, gen_tokens, max_ctx=6) is None


# ---------------------------------------------------------------------------
# 2. Family-Stratified Replay Shield
# ---------------------------------------------------------------------------


def test_family_classification_and_source_family_propagation(tmp_path: Path) -> None:
    assert classify_training_family({"_source_name": "wave25a_bugres_no_overheal_ll"}) == "bugres_no_overheal"
    assert classify_training_family({"_source_name": "bug_resilience_heal_patch_top1"}) == "bugres_patch"
    assert classify_training_family({"_source_name": "fenced_lean_contract_masked_top1"}) == "lean4_1shot"
    assert classify_training_family({"_source_name": "wave22a_psb_teacher_ll"}) == "psb"
    assert classify_training_family({"_source_name": "wave25b_specialize_entry_clean_ll"}) == "specialize"
    assert classify_training_family({"_source_name": "stage8a_distill_top1"}) == "stage8a_num"
    assert classify_training_family({"_source_name": "tier12_top1"}) == "polyglot"
    assert classify_training_family({"_source_name": "stage19b_distill_ultra_short"}) == "base_retention"
    # Explicit `_source_family` overrides inference
    assert classify_training_family({"_source_name": "tier12_top1", "_source_family": "custom_fam"}) == "custom_fam"

    # Verify load_weighted_sft_pool propagates `"family"` into `_source_family`
    jf = tmp_path / "src.jsonl"
    jf.write_text(json.dumps({"id": "r1", "split": "train", "messages": []}) + "\n", encoding="utf-8")
    loaded = load_weighted_sft_pool([{"name": "arbitrary", "path": str(jf), "family": "bugres_patch", "repeat": 2}])
    assert len(loaded) == 2
    assert all(r["_source_family"] == "bugres_patch" for r in loaded)


def test_family_stratified_replay_shield_quotas_and_source_caps() -> None:
    # Build a severely skewed pool where `wave25a_bugres_no_overheal` has 50x higher repeat
    # than every other family — mimicking the Stage 48/51 failure mode!
    pool: list[dict[str, Any]] = []
    specs = [
        ("bugres_no_overheal", "wave25a_bugres_no_overheal_ll", 20, 50),
        ("bugres_patch", "bug_resilience_heal_patch_top1", 20, 1),
        ("polyglot", "tier12_top1", 15, 2),
        ("polyglot", "wave30b_34_31_top1", 15, 2),
        ("stage8a_num", "stage8a_distill_top1", 15, 1),
        ("lean4_1shot", "fenced_lean_contract_masked_top1", 15, 1),
        ("lean4_1shot", "wave20a_lean4_teacher_masked_ll", 15, 1),
        ("psb", "wave22a_psb_teacher_ll", 15, 1),
        ("specialize", "wave25b_specialize_entry_clean_ll", 15, 1),
        ("base_retention", "stage12_top1", 15, 1),
    ]
    for fam, sname, n_rows, rep in specs:
        for i in range(n_rows):
            row = {"id": f"{sname}_{i:02d}", "_source_name": sname, "_source_family": fam}
            for _ in range(rep):
                pool.append(row)

    quotas = {
        "bugres_patch": 0.17,
        "bugres_no_overheal": 0.08,
        "polyglot": 0.17,
        "stage8a_num": 0.13,
        "lean4_1shot": 0.17,
        "psb": 0.12,
        "specialize": 0.12,
        "base_retention": 0.04,
    }
    rng = np.random.default_rng(123)

    # Legacy flat sampling gets drowned by `bugres_no_overheal` (~80%+ of batch!)
    flat_batch = sample_unique_weighted_replay_batch(pool, 24, np.random.default_rng(123))
    flat_no_overheal = sum(1 for r in flat_batch if r["_source_family"] == "bugres_no_overheal")
    assert flat_no_overheal >= 15

    # Family-stratified replay shield guarantees ALL 8 families & strictly caps no_overheal <= 2/24 and any source <= 4/24!
    for trial in range(10):
        batch, fam_counts = sample_family_stratified_replay_batch(
            pool,
            24,
            rng,
            family_quotas=quotas,
            source_max_frac=0.20,  # floor(24 * 0.20) = 4 max per source
        )
        assert len(batch) == 24
        # Zero duplicates
        assert len({r["id"] for r in batch}) == 24
        # Every single promotion family gets guaranteed slots!
        for fam in quotas:
            assert fam_counts.get(fam, 0) >= 1, f"Missing family {fam} on trial {trial}"
        # `bugres_no_overheal` strictly capped at <= 2 slots!
        assert fam_counts["bugres_no_overheal"] <= 2
        assert fam_counts["bugres_patch"] >= 4
        # Per-source cap strictly honored
        src_counts: dict[str, int] = {}
        for r in batch:
            src_counts[r["_source_name"]] = src_counts.get(r["_source_name"], 0) + 1
        assert max(src_counts.values()) <= 4

    # Even if `polyglot` is completely missing from the pool, `bugres_no_overheal` STILL stays capped <= 2!
    pool_no_poly = [r for r in pool if r["_source_family"] != "polyglot"]
    batch_np, fam_np = sample_family_stratified_replay_batch(
        pool_no_poly,
        24,
        np.random.default_rng(7),
        family_quotas=quotas,
        source_max_frac=0.20,
    )
    assert fam_np["bugres_no_overheal"] <= 2
    assert fam_np["bugres_patch"] >= 4


# ---------------------------------------------------------------------------
# 3. Adaptive Trust-Region KL Controller & Advantage Variance Guard
# ---------------------------------------------------------------------------


def test_adaptive_kl_controller_damping_boost_bounds_deadband_and_resume() -> None:
    ctrl = AdaptiveKLController(
        target_kl=0.008,
        base_kl_coef=0.75,
        min_lr_scale=0.25,
        max_kl_coef_mult=3.0,
    )
    assert ctrl.enabled
    assert ctrl.lr_scale == pytest.approx(1.0)
    assert ctrl.kl_coef == pytest.approx(0.75)

    # Deadband [0.004, 0.008]: holds completely steady
    u_dead = ctrl.update(0.006)
    assert u_dead["lr_scale"] == pytest.approx(1.0)
    assert u_dead["kl_coef"] == pytest.approx(0.75)

    # Overshoot (2x target = 0.016): damps lr_scale and boosts kl_coef smoothly
    u_over = ctrl.update(0.016)
    assert u_over["lr_scale"] < 1.0
    assert u_over["lr_scale"] == pytest.approx(1.0 / np.sqrt(2.0), rel=1e-4)
    assert u_over["kl_coef"] > 0.75
    assert u_over["kl_coef"] == pytest.approx(0.75 * np.sqrt(2.0), rel=1e-4)

    # Repeated extreme overshoots hit exact configured floor/ceiling without diverging
    for _ in range(15):
        ctrl.update(0.25)
    assert ctrl.lr_scale == pytest.approx(0.25)
    assert ctrl.kl_coef == pytest.approx(0.75 * 3.0)

    # Resume state round-trip
    saved = ctrl.to_dict()
    ctrl2 = AdaptiveKLController(
        target_kl=0.008,
        base_kl_coef=0.75,
        min_lr_scale=0.25,
        max_kl_coef_mult=3.0,
    )
    ctrl2.load_dict(saved)
    assert ctrl2.lr_scale == pytest.approx(0.25)
    assert ctrl2.kl_coef == pytest.approx(2.25)

    # Recovery when KL drops below 0.5 * target
    prev_lr = ctrl2.lr_scale
    prev_kl = ctrl2.kl_coef
    ctrl2.update(0.002)
    assert ctrl2.lr_scale > prev_lr
    assert ctrl2.kl_coef < prev_kl


def test_advantage_clip_guards_outlier_negative_groups_and_preserves_legacy() -> None:
    # Extreme outlier negative rollout (e.g. loop penalty -4.0 vs 3 slight passes 0.1)
    # With min_std=0.15 and rewards [0.1, 0.1, 0.1, -0.8], or high-ratio group:
    rewards = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, -5.0]
    unclipped = compute_group_advantages(rewards, advantage_clip=0.0)
    assert min(unclipped) < -2.5  # unclipped outlier is ~-2.65

    clipped = compute_group_advantages(rewards, advantage_clip=2.0)
    assert all(-2.0 <= a <= 2.0 for a in clipped)
    assert min(clipped) == pytest.approx(-2.0)
    # Legacy default (no arg) matches advantage_clip=0.0 exactly
    assert compute_group_advantages(rewards) == unclipped

    # DG-GRPO per-turn clipping
    dg_advs = compute_dual_granularity_turn_advantages(
        rewards,
        [[0.5]] * 7 + [[-4.0]],
        step_weight=0.5,
        advantage_clip=1.5,
    )
    for ep in dg_advs:
        assert all(-1.5 <= a <= 1.5 for a in ep)
    assert clip_advantages([-3.5, 0.4, 4.2], 2.0) == pytest.approx([-2.0, 0.4, 2.0])
    assert clip_advantages([-3.5, 0.4, 4.2], 0.0) == pytest.approx([-3.5, 0.4, 4.2])


# ---------------------------------------------------------------------------
# 4. Backward Compatibility & Stage 24 Config / Wave 30 Wiring
# ---------------------------------------------------------------------------


def test_backward_compatibility_defaults_and_existing_configs() -> None:
    default_cfg = Stage17BRLConfig()
    assert default_cfg.online_win_sft_enabled is False
    assert default_cfg.replay_family_stratified is False
    assert default_cfg.replay_source_max_frac == 0.0
    assert default_cfg.replay_family_quotas == ()
    assert default_cfg.adaptive_kl_target == 0.0
    assert default_cfg.advantage_clip == 0.0
    assert default_cfg.rl_grad_clip_norm == 0.5
    assert default_cfg.replay_grad_clip_norm == 0.5

    # Existing Stage 48 config must still validate cleanly with zero unknown keys
    s48_path = REPO_ROOT / "training/configs/inkling-v17-stage48-from23f-strong-fresh0-replay-rl.json"
    raw_s48 = json.loads(s48_path.read_text(encoding="utf-8"))
    assert validate_stage17b_config_keys(raw_s48, config_path=s48_path) == []


def test_stage24_config_template_and_wave30_wiring(tmp_path: Path) -> None:
    # Verify generated default Stage 24 config
    cfg = build_stage24_config()
    assert validate_stage17b_config_keys(cfg) == []
    assert cfg["output_dir"] == "runs/inkling-v17-stage24-wave30-restem-6fam-rl"
    assert cfg["online_win_sft_enabled"] is True
    assert cfg["replay_family_stratified"] is True
    assert cfg["replay_family_quotas"]["bugres_no_overheal"] <= 0.10
    assert cfg["adaptive_kl_target"] == pytest.approx(0.008)
    assert cfg["advantage_clip"] == pytest.approx(2.0)
    assert cfg["max_replay_task_exposures"] == 0
    assert cfg["strict_single_epoch_rl"] is True

    # Every replay source must have an explicit family tag and exist on disk
    fams = set()
    for src in cfg["replay_sources"]:
        assert src.get("family"), f"Missing explicit family tag on {src}"
        fams.add(src["family"])
        p = REPO_ROOT / src["path"]
        assert p.is_file(), f"Missing replay file: {p}"
    assert set(cfg["replay_family_quotas"].keys()).issubset(fams)

    # Simulate Wave 30 JSONLs in tmp_path and verify clean auto-wiring
    w30_dir = tmp_path / "stage24-wave30-pool"
    w30_dir.mkdir()
    (w30_dir / "w30a_bugres_patch_vloop.jsonl").write_text("{}\n", encoding="utf-8")
    (w30_dir / "w30b_polyglot_bridge.jsonl").write_text("{}\n", encoding="utf-8")
    (w30_dir / "w30c_minif2f_1shot_single.jsonl").write_text("{}\n", encoding="utf-8")
    (w30_dir / "w30d_specialize_teacher_ll.jsonl").write_text("{}\n", encoding="utf-8")

    wired = build_stage24_config(wave30_dir=w30_dir)
    assert validate_stage17b_config_keys(wired) == []
    assert wired["visual_loop_sources"][0]["name"] == "w30a_bugres_patch_vloop"
    assert wired["bridge_sources"][0]["name"] == "w30b_polyglot_bridge"
    assert wired["single_turn_sources"][0]["name"] == "w30c_minif2f_1shot_single"
    assert wired["likelihood_rl_sources"][0]["name"] == "w30d_specialize_teacher_ll"
    assert wired["replay_sources"][0]["name"] == "w30d_specialize_teacher_ll"
    assert wired["replay_sources"][0]["family"] == "specialize"
