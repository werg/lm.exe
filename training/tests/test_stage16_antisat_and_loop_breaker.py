"""Unit tests for Stage 16 Anti-Saturation Curriculum Rebalancer & Mid-Rollout Loop-Breaker."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tinker_js.likelihood_opsd_rl import (
    MidRolloutLoopGuard,
    detect_turn_repetition_loop,
    normalize_obs_signature,
)
from tinker_js.runner import load_config, rollout as bridge_rollout
from tinker_js.stage17b_unified_rl import (
    DifficultyWeightedSampler,
    Stage17BRLConfig,
    compute_bridge_reward,
    compute_single_turn_reward,
    compute_visual_loop_reward,
    main as rl_main,
)


# ---------------------------------------------------------------------------
# 1. Anti-Saturation Curriculum Rebalancer Tests
# ---------------------------------------------------------------------------


def test_antisat_rebalancer_default_off_is_backward_compatible() -> None:
    """With default args (antisat=None, weak_boost=1.0), Stage 15B weights are 100% untouched."""
    sampler = DifficultyWeightedSampler()
    assert sampler.antisat_ema_threshold is None
    assert sampler.weak_track_boost == 1.0
    sampler.track_stats["sat_track"] = {"n": 5.0, "ema_pass": 1.0}
    sampler.track_stats["dafny-formal-oss"] = {"n": 2.0, "ema_pass": 0.0}
    # Unseen task base=1.5; sat_track mult=1.0+0.8*0=1.0 => 1.5; weak mult=1.0+0.8*1=1.8 => 2.7
    assert sampler.task_weight("t_sat", "sat_track") == pytest.approx(1.5, rel=1e-6)
    assert sampler.task_weight("t_weak", "dafny-formal-oss") == pytest.approx(2.7, rel=1e-6)
    assert not sampler.is_saturated_track("sat_track")


def test_antisat_rebalancer_shifts_mass_from_12_saturated_to_weak_frontier() -> None:
    """Rebalancer caps 12 saturated 1.00-EMA tracks (even with repeat>1) and boosts weak frontier tracks."""
    saturated_tracks = [f"saturated_track_{i:02d}" for i in range(12)]
    weak_frontier_tracks = [
        "bridge",
        "dafny-formal-oss",
        "c_syscall_stateful",
        "bash-messy-io",
        "concurrent_reactive_oss_bridge",
        "coro_persistent_subagent",
        "wave27b-spec-to-exec-cpp",
        "browser_exec_reactive",
    ]
    mid_tracks = ["sqlite_migration", "stage15_w15_engine1_polybench_clbg_hpc"]

    # Build a realistic pool where saturated tracks even have high static repeat=10
    pool: list[dict[str, Any]] = []
    for trk in saturated_tracks:
        for j in range(4):
            for _rep in range(10):
                pool.append({"id": f"{trk}_task_{j}", "track": trk})
    for trk in weak_frontier_tracks:
        for j in range(4):
            pool.append({"id": f"{trk}_task_{j}", "track": trk})
    for trk in mid_tracks:
        for j in range(4):
            pool.append({"id": f"{trk}_task_{j}", "track": trk})

    def _seed_stats(s: DifficultyWeightedSampler) -> None:
        for trk in saturated_tracks:
            s.track_stats[trk] = {"n": 6.0, "ema_pass": 1.0}
        for trk in weak_frontier_tracks:
            s.track_stats[trk] = {"n": 4.0, "ema_pass": 0.0}
        for trk in mid_tracks:
            s.track_stats[trk] = {"n": 4.0, "ema_pass": 0.55}

    baseline = DifficultyWeightedSampler(one_epoch_unique=False)
    rebalanced = DifficultyWeightedSampler(
        one_epoch_unique=False,
        antisat_ema_threshold=0.90,
        antisat_cap_weight=0.05,
        weak_track_boost=2.5,
        weak_track_ema_threshold=0.25,
    )
    _seed_stats(baseline)
    _seed_stats(rebalanced)

    # Verify individual weights on saturated vs priority weak tracks
    for trk in saturated_tracks:
        assert rebalanced.is_saturated_track(trk)
        assert rebalanced.task_weight(f"{trk}_task_0", trk) == pytest.approx(0.05, rel=1e-6)
    for trk in weak_frontier_tracks:
        assert not rebalanced.is_saturated_track(trk)
        w_base = baseline.task_weight(f"{trk}_task_0", trk)
        w_reb = rebalanced.task_weight(f"{trk}_task_0", trk)
        # Priority weak tracks receive 2.5 * 1.25 = 3.125x boost
        assert w_reb == pytest.approx(w_base * 2.5 * 1.25, rel=1e-6)

    # Empirically sample 600 batches to measure true sampling probability mass shift
    rng_base = np.random.default_rng(42)
    rng_reb = np.random.default_rng(42)
    sat_set = set(saturated_tracks)
    weak_set = set(weak_frontier_tracks)

    def _measure_shares(sampler: DifficultyWeightedSampler, rng: np.random.Generator) -> tuple[float, float]:
        sat_hits = 0
        weak_hits = 0
        total = 0
        for _ in range(400):
            batch = sampler.sample_rows(pool, 8, rng)
            for row in batch:
                total += 1
                if row["track"] in sat_set:
                    sat_hits += 1
                elif row["track"] in weak_set:
                    weak_hits += 1
        return sat_hits / total, weak_hits / total

    base_sat_share, base_weak_share = _measure_shares(baseline, rng_base)
    reb_sat_share, reb_weak_share = _measure_shares(rebalanced, rng_reb)

    # Baseline is dominated by the 12 repeat=10 saturated tracks (>75% mass)
    assert base_sat_share > 0.70
    # Rebalanced collapses the 12 saturated tracks to <= 3% anchor replay and shifts >= 85% onto weak frontier!
    assert reb_sat_share < 0.04, f"Expected saturated share < 4%, got {reb_sat_share:.3f}"
    assert reb_weak_share > 0.85, f"Expected weak frontier share > 85%, got {reb_weak_share:.3f}"
    assert reb_weak_share > base_weak_share * 4.0


def test_load_track_stats_from_state_preserves_fresh_seen_keys(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "difficulty_sampler": {
                    "ema_alpha": 0.35,
                    "track_stats": {
                        "JSON Logic": {"n": 4.0, "ema_pass": 1.0},
                        "browser_exec_reactive": {"n": 9.0, "ema_pass": 0.0},
                    },
                    "seen_task_keys": ["old_task_1", "old_task_2"],
                }
            }
        ),
        encoding="utf-8",
    )
    sampler = DifficultyWeightedSampler(
        antisat_ema_threshold=0.90,
        antisat_cap_weight=0.05,
        weak_track_boost=2.5,
    )
    loaded = sampler.load_track_stats_from_state(state_file)
    assert loaded == 2
    assert sampler.is_saturated_track("JSON Logic")
    assert not sampler.is_saturated_track("browser_exec_reactive")
    assert len(sampler.seen_task_keys) == 0


# ---------------------------------------------------------------------------
# 2. Loop-Breaker & MidRolloutLoopGuard Tests
# ---------------------------------------------------------------------------


def test_normalize_obs_signature_ignores_volatile_turn_counters() -> None:
    obs1 = '{"ok": true, "passed": false, "obs": "/tmp/vloop_abc/obs_num_t20.png", "remaining_turns": 12}'
    obs2 = '{"ok": true, "passed": false, "obs": "/tmp/vloop_xyz/obs_num_t22.png", "remaining_turns": 10}'
    assert normalize_obs_signature(obs1) == normalize_obs_signature(obs2)


def test_mid_rollout_guard_breaks_protobuf_1cycle_scratch_loop() -> None:
    """Reproduces Stage 15B Step 6 protobuf_descriptor repeating identical scratch.mem bytes_get."""
    guard = MidRolloutLoopGuard()
    act = '[{"name": "scratch.mem", "arguments": {"ops": [{"op": "bytes_get", "key": "enum_val_unspecified"}]}}]'
    obs = '[{"ok": true, "results": [{"op": "bytes_get", "total_len": 17, "hex": "0a0b554e53455043494946494945441800"}]}]'
    aborted1, _ = guard.record_turn(action_sig=act, obs_sig=obs, turn_loop=False)
    assert not aborted1
    aborted2, reason2 = guard.record_turn(action_sig=act, obs_sig=obs, turn_loop=False)
    assert aborted2
    assert "1cycle" in reason2


def test_mid_rollout_guard_breaks_multigrid_2cycle_pingpong_loop() -> None:
    """Reproduces Stage 15B Step 5 stage8a_w5a_sparse_direct_multigrid repo.read <-> repo.run_test 2-cycle."""
    guard = MidRolloutLoopGuard()
    act_read = '<tool_call>{"name":"repo.read","arguments":{"requests":[{"path":"dst://hierarchy.c"}]}}</tool_call>'
    act_test = '<tool_call>{"name":"repo.run_test","arguments":{}}</tool_call>'
    obs_read_1 = '{"ok": true, "results": [{"path": "dst/hierarchy.c"}], "remaining_turns": 13}'
    obs_test_1 = '{"ok": true, "passed": false, "reason": "numerical_tol_failed", "img": "/tmp/a/obs_t20.png", "remaining_turns": 12}'
    obs_read_2 = '{"ok": true, "results": [{"path": "dst/hierarchy.c"}], "remaining_turns": 11}'
    obs_test_2 = '{"ok": true, "passed": false, "reason": "numerical_tol_failed", "img": "/tmp/a/obs_t22.png", "remaining_turns": 10}'

    assert not guard.record_turn(action_sig=act_read, obs_sig=obs_read_1)[0]
    assert not guard.record_turn(action_sig=act_test, obs_sig=obs_test_1)[0]
    assert not guard.record_turn(action_sig=act_read, obs_sig=obs_read_2)[0]
    aborted, reason = guard.record_turn(action_sig=act_test, obs_sig=obs_test_2)
    assert aborted
    assert "2cycle" in reason


def test_mid_rollout_guard_breaks_wasm_turn_repetition_immediately() -> None:
    """Reproduces Stage 15B Step 6 wave48-wasm-oss-bytecode thinking loop on truncation recovery."""
    repeated_para = (
        "OK, I'll just commit to `_` = top of stack and move on. "
        "Actually, let me reconsider the whole f6 call_ind table more carefully.\n"
    )
    looping_thinking = repeated_para * 10
    assert detect_turn_repetition_loop([1, 2, 3], looping_thinking, "", truncated=True)

    guard = MidRolloutLoopGuard()
    aborted, reason = guard.record_turn(action_sig="", obs_sig="", turn_loop=True)
    assert aborted
    assert reason == "turn_repetition_loop"


def test_bridge_rollout_aborts_wasm_looping_truncation_and_protobuf_scratch_cycle() -> None:
    """End-to-end mock bridge_rollout verifying guard stops both WASM truncation loop & protobuf scratch cycle."""

    class _FakeBridge:
        def request(self, op: str, **kwargs: Any) -> dict[str, Any]:
            if op == "start":
                return {
                    "sessionId": "s1",
                    "messages": [
                        {"role": "system", "content": "Execute program."},
                        {"role": "user", "content": "Run task."},
                    ],
                }
            if op == "grade":
                return {"success": False, "reason": "incomplete", "reward": 0.0}
            if op == "close":
                return {"ok": True}
            return {"done": False, "messages": [{"role": "tool", "content": "{}"}]}

    # Case A: WASM-style truncated thinking loop must NOT fire 2nd/3rd recovery turn when guard is on
    loop_think = ("Let me reconsider the f6 compact-ir stack slot semantics carefully.\n") * 10

    class _WasmLoopAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def sample(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            return {
                "token_ids": [10, 11, 12, 13],
                "complete": False,
                "stop_reason": "length",
                "text": "",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": loop_think}],
                },
            }

    cfg_off = load_config(
        overrides={
            "max_turns": 6,
            "max_tokens": 512,
            "max_generated_tokens": 4096,
            "recoverable_truncation_turns": 2,
            "mid_rollout_loop_guard": False,
        }
    )
    cfg_on = load_config(
        overrides={
            "max_turns": 6,
            "max_tokens": 512,
            "max_generated_tokens": 4096,
            "recoverable_truncation_turns": 2,
            "mid_rollout_loop_guard": True,
        }
    )
    ad_off = _WasmLoopAdapter()
    rec_off = bridge_rollout(_FakeBridge(), ad_off, {"id": "wasm-test"}, cfg_off, seed=1)
    assert ad_off.calls == 3  # 1 initial + 2 blind recoveries
    assert not rec_off["grade"].get("loopAborted")

    ad_on = _WasmLoopAdapter()
    rec_on = bridge_rollout(_FakeBridge(), ad_on, {"id": "wasm-test"}, cfg_on, seed=1)
    assert ad_on.calls == 1  # aborted immediately on turn 1!
    assert rec_on["grade"]["loopAborted"] is True
    assert rec_on["grade"]["reason"] == "repetition_loop_abort"

    # Case B: protobuf_descriptor-style repeated identical scratch.mem bytes_get stops on turn 2
    class _ProtobufScratchLoopAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def sample(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            return {
                "token_ids": [20, 21, 22],
                "complete": True,
                "stop_reason": "stop",
                "text": "",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "Checking bytes_get again."}],
                    "tool_calls": [
                        {
                            "id": f"call_{self.calls}",
                            "type": "function",
                            "function": {
                                "name": "scratch.mem",
                                "arguments": json.dumps(
                                    {"ops": [{"op": "bytes_get", "key": "enum_val", "offset": 0, "length": 16}]}
                                ),
                            },
                        }
                    ],
                },
            }

    cfg_scratch = load_config(
        overrides={
            "max_turns": 10,
            "max_tokens": 512,
            "max_generated_tokens": 4096,
            "enable_scratch_mem": True,
            "mid_rollout_loop_guard": True,
        }
    )
    ad_pb = _ProtobufScratchLoopAdapter()
    rec_pb = bridge_rollout(_FakeBridge(), ad_pb, {"id": "pb-test"}, cfg_scratch, seed=2)
    assert ad_pb.calls == 2  # stopped after 2 identical scratch.mem calls instead of 10!
    assert rec_pb["grade"]["loopAborted"] is True
    assert "1cycle" in rec_pb["grade"]["loopAbortReason"]


def test_loop_penalty_scale_amplifies_loop_penalty_without_changing_clean_rewards() -> None:
    base_lp = 1.0
    scale = 1.75
    eff_lp = base_lp * scale

    # Clean non-looping rewards are identical
    assert compute_bridge_reward(
        success=True, gen_tokens=500, max_generated_tokens=8192, loop_detected=False, loop_penalty=eff_lp
    ) == compute_bridge_reward(
        success=True, gen_tokens=500, max_generated_tokens=8192, loop_detected=False, loop_penalty=base_lp
    )

    # Looping rewards get strictly stronger penalty under scale=1.75
    r_b_base = compute_bridge_reward(
        success=False, gen_tokens=8192, max_generated_tokens=32768, failure_category="truncated_sample",
        loop_detected=True, loop_penalty=base_lp,
    )
    r_b_scaled = compute_bridge_reward(
        success=False, gen_tokens=8192, max_generated_tokens=32768, failure_category="truncated_sample",
        loop_detected=True, loop_penalty=eff_lp,
    )
    assert r_b_scaled == pytest.approx(r_b_base - 0.75, rel=1e-6)

    r_s_base = compute_single_turn_reward(passed=False, score=0.0, gen_tokens=4096, max_tokens=8192, loop_detected=True, loop_penalty=base_lp)
    r_s_scaled = compute_single_turn_reward(passed=False, score=0.0, gen_tokens=4096, max_tokens=8192, loop_detected=True, loop_penalty=eff_lp)
    assert r_s_scaled == pytest.approx(r_s_base - 0.75, rel=1e-6)

    r_v_base = compute_visual_loop_reward(
        final_passed=False, final_score=0.0, turn1_score=0.0, any_truncated=True, used_tool=True,
        total_gen_tokens=8192, max_total_tokens=32768, loop_detected=True, loop_penalty=base_lp,
    )
    r_v_scaled = compute_visual_loop_reward(
        final_passed=False, final_score=0.0, turn1_score=0.0, any_truncated=True, used_tool=True,
        total_gen_tokens=8192, max_total_tokens=32768, loop_detected=True, loop_penalty=eff_lp,
    )
    assert r_v_scaled == pytest.approx(r_v_base - 0.75, rel=1e-6)


def test_stage17b_cli_flags_default_off_and_override_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"output_dir": str(tmp_path / "out"), "rl_steps": 1}), encoding="utf-8")

    captured: list[Stage17BRLConfig] = []

    def _fake_run(cfg: Stage17BRLConfig, *, dry_run: bool = False, resume: bool = False) -> dict[str, Any]:
        captured.append(cfg)
        return {"ok": True, "dry_run": dry_run}

    import tinker_js.stage17b_unified_rl as mod

    monkeypatch.setattr(mod, "run_stage17b_unified_rl", _fake_run)

    # Default invocation (Stage 15B compatibility): everything defaults to OFF
    assert rl_main(["--config", str(cfg_path), "--dry-run"]) == 0
    c0 = captured[-1]
    assert c0.antisat_ema_threshold is None
    assert c0.weak_track_boost == 1.0
    assert c0.loop_penalty_scale == 1.0
    assert c0.mid_rollout_loop_guard is False

    # Stage 16 CLI flags
    assert rl_main([
        "--config", str(cfg_path),
        "--dry-run",
        "--antisat-ema-threshold", "0.90",
        "--antisat-cap-weight", "0.05",
        "--weak-track-boost", "2.5",
        "--loop-penalty-scale", "1.75",
        "--mid-rollout-loop-guard",
    ]) == 0
    c1 = captured[-1]
    assert c1.antisat_ema_threshold == pytest.approx(0.90)
    assert c1.antisat_cap_weight == pytest.approx(0.05)
    assert c1.weak_track_boost == pytest.approx(2.5)
    assert c1.loop_penalty_scale == pytest.approx(1.75)
    assert c1.mid_rollout_loop_guard is True
