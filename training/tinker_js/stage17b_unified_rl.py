"""Stage 17B Unified Multi-Domain GRPO RL Trainer (Multimodal + Live VisualLoopEnv + Proof Repair + Core Replay + tinker_num).

Directly optimizes the Stage 17 unified LoRA checkpoint (`Inkling-2-Mini:peft:65536:free`) using
real deterministic verifiers across ALL modalities on Tinker's `importance_sampling` loss:
  1. Single-turn multimodal/3D/native-CAD/Lean4+Dafny4 proof-repair GRPO (`dispatch_unified_verifier`)
  2. Live multi-turn `VisualLoopEnv` GRPO (`render_svg`, `render_html`, `render_3d`, `render_pose`
     returning real `TARGET | CANDIDATE | 3x DIFF` PNG observations at every turn!)
  3. Core 20-language + formal execution replay anchor (`cross_entropy` at tiny LR)
  4. Differentiable continuous `tinker_num` refinement on the 17 pure `<|unused_*|>` shared readout IDs

Explicitly penalizes unclosed `<|content_thinking|>` `max_tokens` truncations (`-0.35`) and
rewards concise verified passes and positive multi-turn visual refinement lift.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import copy
from dataclasses import dataclass, fields, replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.canary_gate import require_passing_canary  # noqa: E402
from tinker_js.prompt_standards import enhance_messages_prompts  # noqa: E402
from tinker_js.multimodal_stage17 import (  # noqa: E402
    SAFE_UNUSED_SPECIAL_IDS,
    DEFAULT_NUM_FOCUS_PRIORS,
    _safe_delete_remote_checkpoint,
    build_multimodal_sft_datums,
    build_num_datasets,
    compute_num_loss,
    compute_num_subtrack_weights,
    dispatch_unified_verifier,
    extract_multislot_log_odds,
    extract_tml_thinking_and_text as _extract_response_parts,
    hydrate_multimodal_messages,
    load_weighted_sft_pool,
    num_task_track_name,
    prepare_num_task_datum,
    readout_single_prefill,
    sample_stratified_num_batch,
    format_comparison_markdown,
)
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402
from tinker_multimodal.visual_loop import VisualLoopEnv  # noqa: E402


def _concise_efficiency_factor(gen_tokens: int, max_tokens: int, floor_frac: float = 0.15) -> float:
    """Return 1.0 below `floor_frac` of `max_tokens`, decaying linearly to 0.0 at `max_tokens`.

    Capping the bonus flat below `floor_frac` (~1,200 tokens at 8K max) guarantees GRPO never
    compresses healthy CoT toward zero while still strongly preferring concise passing traces
    over bloated near-cap rambling.
    """
    frac = min(1.0, float(max(0, gen_tokens)) / float(max(1, max_tokens)))
    fl = float(np.clip(floor_frac, 0.0, 0.9))
    if frac <= fl:
        return 1.0
    return max(0.0, 1.0 - (frac - fl) / max(1e-6, 1.0 - fl))


def compute_single_turn_reward(
    *,
    passed: bool,
    score: float,
    gen_tokens: int,
    max_tokens: int,
    truncation_penalty: float = 0.35,
    concise_bonus: float = 0.08,
    concise_floor_frac: float = 0.15,
    loop_detected: bool = False,
    loop_penalty: float = 0.60,
) -> float:
    """Deterministic reward combining pass, continuous optimality score, truncation/loop penalties, and pass-only conciseness.

    For binary tasks (`passed=True, score=1.0`), `0.70 + 0.30 * s == 1.00` (exact backward compatibility).
    For optimization tasks (`passed=True` = feasible + meets baseline bar, `score` in `[0.5, 1.25]` =
    normalized optimality including super-reference bonus), higher optimality strictly increases GRPO reward!
    """
    raw_s = float(score) if math.isfinite(score) else 0.0
    if passed:
        s_opt = float(np.clip(raw_s, 0.0, 1.5))
        reward = 0.50 + 0.50 * s_opt
    else:
        s_fail = float(np.clip(raw_s, 0.0, 1.0))
        reward = 0.5 * s_fail
    truncated = gen_tokens >= max(1, max_tokens - 2)
    if truncated:
        reward -= truncation_penalty
    if loop_detected:
        reward -= loop_penalty
    if (not truncated) and (not loop_detected) and passed and concise_bonus > 0.0:
        reward += concise_bonus * _concise_efficiency_factor(gen_tokens, max_tokens, concise_floor_frac)
    return float(reward)


def is_multifile_bugres_row(row: dict[str, Any]) -> bool:
    """True for multi-file BugResilience / bugres_patch tasks where Turn-2 blind guessing must not be rewarded."""
    src = str(row.get("_source_name") or "").lower()
    trk = str(row.get("track") or "").lower()
    vkind = str((row.get("verifier") or {}).get("kind") or "").lower()
    return (
        ("bugres" in src)
        or ("bugres" in trk)
        or ("resilience" in src)
        or ("resilience" in trk)
        or (vkind in {"bugres_repo", "bugres_exec_and_patch", "bugres_direct_exec", "large_repo_bugfix", "large_repo_direct_exec"})
    )


def compute_bugres_grounded_read_delta(
    *,
    is_bugres: bool,
    final_passed: bool,
    tool_turns: int,
    step_metrics: dict[str, Any] | None,
) -> float:
    """Penalize blind Turn-2 patch guessing without reading target source files.

    Matches both eval (`edit_old_snippet_not_found`, `patch_apply_failed`) and training
    `LargeRepoExecLoopEnv` (`old_string_not_found`, `final_patch_failed`, `file_not_found`)
    failure strings, and discounts lucky Turn-2 single-tool passes so thorough multi-turn
    reads strictly outscore blind shortcuts.
    """
    if not is_bugres or tool_turns > 1:
        return 0.0
    if final_passed:
        return -0.20
    m = step_metrics or {}
    parts = [str(m.get(k) or "") for k in ("reason", "error", "native_error", "detail", "final_patch_result")]
    reason = " ".join(parts).lower()
    if any(
        tok in reason
        for tok in (
            "edit_old_snippet_not_found",
            "patch_apply_failed",
            "old_string_not_found",
            "final_patch_failed",
            "file_not_found",
        )
    ):
        return -0.25
    return 0.0


def compute_visual_loop_reward(
    *,
    final_passed: bool,
    final_score: float,
    turn1_score: float,
    any_truncated: bool,
    used_tool: bool,
    total_gen_tokens: int = 0,
    max_total_tokens: int = 0,
    truncation_penalty: float = 0.35,
    lift_bonus: float = 0.20,
    direct_pass_bonus: float = 0.05,
    concise_bonus: float = 0.0,
    concise_floor_frac: float = 0.15,
    loop_detected: bool = False,
    loop_penalty: float = 0.60,
) -> float:
    """Monotonic multi-turn interactive reward: higher-optimality pass > lower-optimality pass >> partial lift >> failure.

    Guarantees that sandbagging turn 1 to create artificial lift can NEVER outscore a clean
    turn-1 pass of equal optimality (`1.0 + direct_pass_bonus` vs `1.0`), while tool-driven
    optimization lifts on hard tasks receive strong continuous reward gradient (`0.70 + 0.30 * s_opt`).
    """
    raw_fs = float(final_score) if math.isfinite(final_score) else 0.0
    fs = float(np.clip(raw_fs, 0.0, 1.0))
    t1 = float(np.clip(turn1_score if math.isfinite(turn1_score) else 0.0, 0.0, 1.0))
    if final_passed:
        s_opt = float(np.clip(raw_fs, 0.0, 1.5))
        reward = (0.50 + 0.50 * s_opt) + (direct_pass_bonus if not used_tool else 0.0)
        if not any_truncated and not loop_detected and concise_bonus > 0.0 and max_total_tokens > 0:
            reward += concise_bonus * _concise_efficiency_factor(total_gen_tokens, max_total_tokens, concise_floor_frac)
    else:
        reward = 0.5 * fs
        if used_tool and fs > t1 and not loop_detected:
            reward = min(0.85, reward + lift_bonus * (fs - t1))
    if any_truncated:
        reward -= truncation_penalty
    if loop_detected:
        reward -= loop_penalty
    return float(reward)


_BRIDGE_HARD_TRUNC_FAILURES = frozenset({
    "truncation",
    "truncated",
    "truncated_sample",
    "sample_parse_error",
    "sampling_provenance_error",
    "malformed-action",
    "tool_call_schema_error",
    "thinking_without_text",
})
_BRIDGE_BUDGET_FAILURES = frozenset({
    "turn_budget_exhausted",
    "generated_token_budget_exceeded",
    "generated_token_budget_exhausted",
    "gen_budget_exhausted",
    "context_budget_exhausted",
})
_BRIDGE_ALL_TRUNC_FAILURES = _BRIDGE_HARD_TRUNC_FAILURES | _BRIDGE_BUDGET_FAILURES


def normalize_bridge_failure_category(
    grade: dict[str, Any] | None,
    samples: list[dict[str, Any]] | None = None,
) -> tuple[str, bool]:
    """Normalize Bridge failure category and truncation flag across runner stop/budget reasons."""
    g = grade or {}
    ok = bool(g.get("success"))
    raw_fc = str(g.get("failureCategory") or "").strip()
    raw_reason = str(g.get("reason") or "").strip()
    fc = raw_fc or raw_reason
    sample_trunc = any(
        str(s.get("stop_reason") or "").strip() in ("length", "max_tokens", "max_length")
        or (not bool(s.get("complete", True)))
        for s in (samples or [])
        if isinstance(s, dict)
    )
    if raw_reason in _BRIDGE_ALL_TRUNC_FAILURES:
        fc = raw_reason
    elif sample_trunc and (not ok) and fc not in _BRIDGE_ALL_TRUNC_FAILURES:
        fc = "truncated_sample"
    is_tr = (not ok) and (
        (fc in _BRIDGE_ALL_TRUNC_FAILURES)
        or (raw_reason in _BRIDGE_ALL_TRUNC_FAILURES)
        or sample_trunc
    )
    return fc, is_tr


def compute_bridge_reward(
    *,
    success: bool,
    gen_tokens: int,
    max_generated_tokens: int,
    failure_category: str | None = None,
    matched_external: int = 0,
    expected_external: int = 0,
    truncation_penalty: float = 0.35,
    concise_bonus: float = 0.12,
    concise_floor_frac: float = 0.15,
    loop_detected: bool = False,
    loop_penalty: float = 0.60,
) -> float:
    """Deterministic Bridge execution RL reward with external-prefix shaping and truncation/loop penalties."""
    lp_pen = float(loop_penalty) if loop_detected else 0.0
    if success:
        bonus = (
            concise_bonus * _concise_efficiency_factor(gen_tokens, max_generated_tokens, concise_floor_frac)
            if not loop_detected
            else 0.0
        )
        return float(1.0 + bonus - lp_pen)
    fc = str(failure_category or "")
    if fc in _BRIDGE_HARD_TRUNC_FAILURES:
        return float(-truncation_penalty - lp_pen)
    if fc in _BRIDGE_BUDGET_FAILURES:
        shaping = (
            min(0.25, 0.25 * float(matched_external) / float(expected_external))
            if (expected_external > 0 and matched_external > 0 and not loop_detected)
            else 0.0
        )
        return float(shaping - truncation_penalty - lp_pen)
    if expected_external > 0 and matched_external > 0 and not loop_detected:
        shaping = min(0.35, 0.35 * float(matched_external) / float(expected_external))
        return float(shaping)
    return float(-lp_pen)


def clamp_ineligible_positive_advantages(
    advs: list[float],
    eligible_for_positive: list[bool],
    *,
    skip_all_fail: bool = False,
) -> list[float]:
    """Ensure failing, truncated, or looping rollouts can NEVER receive positive GRPO advantage.

    Prevents the classic GRPO degenerate-group bug where 3 rollouts truncate (-0.55) and a 4th
    failing/looping rollout finishes (0.0) and receives `+1.732` maximum positive reinforcement.
    When `skip_all_fail=True` and ZERO rollouts in the group are eligible for positive advantage,
    returns all zeros so all-fail groups do not inject unbalanced pure-negative `-1.732` gradients
    onto valid syntax/tool tokens (OPSD distillation still rescues 0-pass groups cleanly).
    """
    if skip_all_fail and not any(eligible_for_positive):
        return [0.0 for _ in advs]
    return [
        min(0.0, float(a)) if (not ok) else float(a)
        for a, ok in zip(advs, eligible_for_positive)
    ]


def clip_advantages(advs: list[float], advantage_clip: float = 0.0) -> list[float]:
    """Symmetrically clip per-group/per-turn advantages to `[-advantage_clip, +advantage_clip]` when > 0."""
    clip = float(advantage_clip)
    if clip <= 0.0:
        return [float(a) for a in advs]
    return [float(np.clip(float(a), -clip, clip)) for a in advs]


def compute_group_advantages(
    rewards: list[float],
    *,
    min_std: float = 0.15,
    advantage_clip: float = 0.0,
) -> list[float]:
    """Group-centered GRPO advantages with safe denominator and optional symmetric clipping."""
    if len(rewards) < 2:
        return [0.0 for _ in rewards]
    arr = np.asarray(rewards, dtype=np.float64)
    if float(np.max(arr) - np.min(arr)) < 1e-6:
        return [0.0 for _ in rewards]
    mean = float(arr.mean())
    std = max(float(arr.std()), float(min_std))
    raw = [float((r - mean) / std) for r in rewards]
    return clip_advantages(raw, advantage_clip)


def compute_bridge_turn_deltas(
    n_turns: int,
    *,
    success: bool,
    matched_external: int = 0,
    expected_external: int = 0,
    failure_category: str | None = None,
    failing_sample_index: int | None = None,
) -> list[float]:
    """Compute intra-trajectory per-turn local credit deltas for Bridge multi-turn execution.

    Inspired by StepCodeReasoner (DG-GRPO, ICML 2026): protects verified causal prefix turns
    before the failing assistant sample from being punished when a later turn diverges, and
    localizes negative credit directly onto `failing_sample_index` (not external call count!).
    """
    if n_turns <= 0:
        return []
    if success:
        return [0.25] * (n_turns - 1) + [0.50]

    deltas = [0.0] * n_turns
    fc = str(failure_category or "")
    if failing_sample_index is not None:
        bad_idx = max(0, min(int(failing_sample_index), n_turns - 1))
        if int(matched_external) > 0:
            for i in range(bad_idx):
                deltas[i] = 0.20
    else:
        matched_prefix = min(max(0, int(matched_external)), max(0, n_turns - 1))
        for i in range(matched_prefix):
            deltas[i] = 0.20
        bad_idx = min(matched_prefix, n_turns - 1) if fc == "incorrect-external-request" else (n_turns - 1)

    if fc == "incorrect-external-request":
        deltas[bad_idx] = -0.50
    elif fc in _BRIDGE_ALL_TRUNC_FAILURES or fc in {
        "wrong-stdout",
        "wrong-stderr",
        "wrong-return",
        "wrong-exit-code",
        "wrong-completion-kind",
        "outcome-mismatch",
        "world-state-mismatch",
        "mutated-tables-mismatch",
        "wrong-rows",
        "wrong-exception",
    }:
        deltas[bad_idx] = -0.50
    else:
        deltas[bad_idx] = -0.35
    return deltas


def compute_env_turn_deltas(
    turn_scores: list[float],
    turn_truncs: list[bool],
    *,
    final_passed: bool,
    submitted_final: bool,
) -> list[float]:
    """Compute intra-trajectory per-turn score-lift deltas for multi-turn interactive environments.

    Rewards productive intermediate refinements (`s_t - s_{t-1} > 0`) and localizes negative
    credit onto overshoots (`s_t < s_{t-1}`) or truncated turns without punishing earlier progress.
    """
    n = len(turn_scores)
    if n == 0:
        return []
    deltas: list[float] = []
    for t in range(n):
        sc = float(np.clip(turn_scores[t] if math.isfinite(turn_scores[t]) else 0.0, 0.0, 1.0))
        if t == 0:
            d = sc
        else:
            prev = float(np.clip(turn_scores[t - 1] if math.isfinite(turn_scores[t - 1]) else 0.0, 0.0, 1.0))
            d = sc - prev
        if t < len(turn_truncs) and turn_truncs[t]:
            d -= 0.35
        deltas.append(d)
    if final_passed:
        deltas[-1] += 0.35
    elif not submitted_final:
        deltas[-1] -= 0.25
    return deltas


def compute_dual_granularity_turn_advantages(
    group_final_rewards: list[float],
    group_turn_deltas: list[list[float]],
    *,
    step_weight: float = 0.20,
    clip_step: float = 2.0,
    min_std: float = 0.15,
    clean_pass_flags: list[bool] | None = None,
    advantage_clip: float = 0.0,
) -> list[list[float]]:
    """Combine inter-trajectory GRPO advantages with intra-trajectory localized turn credit (DG-GRPO).

    `A_turn[g][t] = A_traj[g] / max(1, T_g) + step_weight * clip((d[g][t] - mean_d) / std_d, -clip, +clip)`.
    When `clean_pass_flags` is supplied, turns belonging to clean passing episodes
    (`final_passed and not any_trunc and not any_loop`) are clamped to `>= 0.0` so valid
    intermediate inspection/tool turns on a passing trajectory are never punished.
    When `advantage_clip > 0.0`, both trajectory-level and per-turn advantages are symmetrically
    clipped to `[-advantage_clip, +advantage_clip]` to prevent outlier negative groups from nuking
    tool-call formatting.
    """
    traj_advs = compute_group_advantages(
        group_final_rewards,
        min_std=min_std,
        advantage_clip=advantage_clip,
    )
    flat = [float(d) for ds in group_turn_deltas for d in ds]
    if len(flat) >= 2 and (max(flat) - min(flat)) > 1e-6 and step_weight > 0.0:
        arr = np.asarray(flat, dtype=np.float64)
        mean_d = float(arr.mean())
        std_d = max(float(arr.std()), float(min_std))
    else:
        mean_d = 0.0
        std_d = 1.0
        step_weight = 0.0

    adv_clip = float(advantage_clip)
    out: list[list[float]] = []
    for g_idx, (t_adv, ds) in enumerate(zip(traj_advs, group_turn_deltas)):
        n_t = max(1, len(ds))
        base = float(t_adv) / float(n_t)
        is_clean_pass = bool(clean_pass_flags[g_idx]) if (clean_pass_flags is not None and g_idx < len(clean_pass_flags)) else False
        per_turn: list[float] = []
        for d in ds:
            if step_weight > 0.0:
                nd = float(np.clip((float(d) - mean_d) / std_d, -clip_step, clip_step))
                val = base + float(step_weight) * nd
            else:
                val = base
            if is_clean_pass and val < 0.0:
                val = 0.0
            if adv_clip > 0.0:
                val = float(np.clip(val, -adv_clip, adv_clip))
            per_turn.append(val)
        out.append(per_turn)
    return out


def cap_failed_episode_negative_turns(
    per_turn_advs: list[float],
    *,
    passed: bool,
    max_neg_turns: int = 4,
    episode_adv: float | None = None,
    focus_turn_idx: int | None = None,
) -> list[float]:
    """Bound negative-turn count and total negative advantage mass on failed/looping multi-turn episodes.

    Prevents a single runaway multi-turn failure/loop from flooding the RL batch with 32x negative
    `<tool_call>`/`repo.edit` datums and crushing multi-turn tool use, while preserving 100% of
    positive multi-turn trajectories unchanged.
    """
    out = [float(a) for a in per_turn_advs]
    if passed or max_neg_turns <= 0 or not out:
        return out

    neg_idxs = [i for i, a in enumerate(out) if a < 0.0]
    if not neg_idxs:
        return out

    if len(neg_idxs) > max_neg_turns:
        kept: list[int] = []
        if focus_turn_idx is not None and focus_turn_idx in neg_idxs:
            kept.append(focus_turn_idx)
        for idx in reversed(neg_idxs):
            if len(kept) >= max_neg_turns:
                break
            if idx not in kept:
                kept.append(idx)
        kept_set = set(kept)
        for idx in neg_idxs:
            if idx not in kept_set:
                out[idx] = 0.0
        active_neg_idxs = sorted(kept_set)
        was_capped = True
    else:
        active_neg_idxs = neg_idxs
        was_capped = False

    if len(out) > 1 and (was_capped or episode_adv is not None):
        neg_mass = sum(abs(out[i]) for i in active_neg_idxs)
        budget = max(1.0, abs(float(episode_adv))) if episode_adv is not None else 1.0
        if neg_mass > budget and neg_mass > 1e-8:
            scale = budget / neg_mass
            for idx in active_neg_idxs:
                out[idx] *= scale

    return out


def _extract_vloop_obs_raw(last_obs_msg: Any) -> str:
    """Extract raw observation string for MidRolloutLoopGuard without double-JSON-escaping str content."""
    if not isinstance(last_obs_msg, dict):
        return ""
    content = last_obs_msg.get("content")
    if isinstance(content, str):
        return content
    return json.dumps(content, sort_keys=True, ensure_ascii=False)


def _make_step_rng(cfg: Any, start_step: int) -> np.random.Generator:
    """Construct the deterministic step sampling RNG from `cfg.seed` (default 1700) + `start_step`."""
    return np.random.default_rng(int(getattr(cfg, "seed", 1700)) + int(start_step))


def compute_effective_loop_penalty(
    loop_penalty: float,
    loop_penalty_scale: float = 1.0,
    loop_penalty_cap: float = 1.50,
) -> float:
    """Compute effective loop penalty with an upper cap to prevent reward-scale distortion."""
    raw = max(0.0, float(loop_penalty)) * max(0.0, float(loop_penalty_scale))
    cap = float(loop_penalty_cap)
    return min(raw, cap) if cap > 0.0 else raw


def compute_lr_schedule_mult(
    step: int,
    total_steps: int,
    *,
    warmup_fraction: float = 0.08,
    lr_min_mult: float = 0.2,
) -> float:
    """Compute linear-warmup + cosine-decay LR multiplier with configurable floor `lr_min_mult`."""
    floor = float(np.clip(lr_min_mult, 0.0, 1.0))
    if total_steps <= 4:
        cos_mult = 1.0
    else:
        prog = float(step - 1) / float(max(1, total_steps - 1))
        cos_mult = floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * prog))
    warmup_steps = max(1, int(round(total_steps * max(0.0, float(warmup_fraction))))) if warmup_fraction > 0 else 0
    warmup_mult = min(1.0, float(step) / float(warmup_steps)) if warmup_steps > 0 else 1.0
    return float(cos_mult * warmup_mult)


_STREAM_GRAD_KEY_ALIASES: dict[str, str] = {
    "bridge": "bridge",
    "single": "single",
    "single_turn": "single",
    "vloop": "vloop",
    "visual_loop": "vloop",
    "ll": "ll_opsd",
    "ll_opsd": "ll_opsd",
    "likelihood_rl": "ll_opsd",
    "state_note": "state_note",
}


def _normalize_stream_grad_weights(raw: Any) -> tuple[tuple[str, float], ...]:
    """Normalize a JSON dict or pair list of `{stream_name: target_weight}` into a hashable tuple."""
    if not raw:
        return ()
    items = raw.items() if isinstance(raw, dict) else raw
    merged: dict[str, float] = {}
    for k, v in items:
        ks = str(k or "").strip().lower()
        if not ks:
            continue
        canon = _STREAM_GRAD_KEY_ALIASES.get(ks, ks)
        merged[canon] = max(0.0, float(v))
    return tuple(merged.items())


def apply_stream_grad_weights(
    datums_by_stream: dict[str, list[Any]],
    stream_grad_weights: dict[str, float] | tuple[tuple[str, float], ...] | None,
) -> list[Any]:
    """Optionally normalize advantage L1 mass across active RL streams according to `stream_grad_weights`.

    Preserves total batch L1 advantage mass while enforcing exact target inter-stream mass ratios
    (e.g. `{"bridge": 1.0, "vloop": 1.0, "single": 1.0, "ll_opsd": 0.5}`) so high-datum-count
    streams like `ll_opsd` cannot drown out online multi-turn RL streams.
    Backward-compatible no-op (concatenates unchanged) when `stream_grad_weights` is empty.
    """
    ordered_streams = [s for s, ds in datums_by_stream.items() if ds]
    if not ordered_streams:
        return []
    weights_map = dict(_normalize_stream_grad_weights(stream_grad_weights))
    if not weights_map:
        flat: list[Any] = []
        for s in ordered_streams:
            flat.extend(datums_by_stream[s])
        return flat

    from tinker import types

    stream_masses: dict[str, float] = {}
    for s in ordered_streams:
        mass = 0.0
        for d in datums_by_stream[s]:
            adv_td = d.loss_fn_inputs["advantages"]
            arr = adv_td.to_numpy() if hasattr(adv_td, "to_numpy") else np.asarray(adv_td.data, dtype=np.float32)
            mass += float(np.abs(arr).sum())
        stream_masses[s] = mass

    active_streams = [s for s in ordered_streams if stream_masses[s] > 1e-8]
    if len(active_streams) <= 1:
        flat = []
        for s in ordered_streams:
            flat.extend(datums_by_stream[s])
        return flat

    total_mass = sum(stream_masses[s] for s in active_streams)
    eff_weights = {s: float(weights_map.get(s, 1.0)) for s in active_streams}
    w_sum = sum(eff_weights.values())
    if w_sum <= 1e-8:
        flat = []
        for s in ordered_streams:
            flat.extend(datums_by_stream[s])
        return flat

    out: list[Any] = []
    for s in ordered_streams:
        ds = datums_by_stream[s]
        if s not in active_streams:
            out.extend(ds)
            continue
        target_mass = total_mass * (eff_weights[s] / w_sum)
        scale = float(target_mass / stream_masses[s])
        if abs(scale - 1.0) <= 1e-6:
            out.extend(ds)
            continue
        for d in ds:
            adv_td = d.loss_fn_inputs["advantages"]
            arr = adv_td.to_numpy() if hasattr(adv_td, "to_numpy") else np.asarray(adv_td.data, dtype=np.float32)
            scaled_adv = (arr.astype(np.float32) * scale).tolist()
            new_inputs = dict(d.loss_fn_inputs)
            new_inputs["advantages"] = types.TensorData(
                data=scaled_adv,
                dtype="float32",
                shape=list(adv_td.shape),
            )
            out.append(types.Datum(model_input=d.model_input, loss_fn_inputs=new_inputs))
    return out


def _is_clean_distill_trajectory(row_obj: Any) -> bool:
    """Verify a passing trajectory has no per-turn assistant thinking repetition loop.

    Checks ONLY assistant `thinking` blocks per turn via `detect_repetition_loop`,
    never pooling visible code/JSON/tool-call lines (such as `}` or `</tool_call>`)
    across turns.
    """
    if not isinstance(row_obj, dict):
        return False
    from tinker_js.likelihood_opsd_rl import detect_repetition_loop

    for msg in row_obj.get("messages") or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and (
                    blk.get("type") == "thinking" or (blk.get("type") is None and "thinking" in blk)
                ):
                    th = str(blk.get("thinking") or "")
                    if th.strip() and detect_repetition_loop(th)["is_loop"]:
                        return False
    return True


def sample_unique_weighted_replay_batch(
    pool: list[dict[str, Any]],
    k: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Sample up to `k` unique tasks without replacement from `pool`, preserving `repeat` weights."""
    if not pool or k <= 0:
        return []
    uniq_entries: dict[str, tuple[dict[str, Any], float]] = {}
    for row in pool:
        tk = DifficultyWeightedSampler.row_task_key(row)
        if tk in uniq_entries:
            rep_row, w = uniq_entries[tk]
            uniq_entries[tk] = (rep_row, w + 1.0)
        else:
            uniq_entries[tk] = (row, 1.0)
    items = list(uniq_entries.values())
    take = min(int(k), len(items))
    weights = np.array([w for _r, w in items], dtype=np.float64)
    total = float(weights.sum())
    probs = (weights / total) if total > 0.0 else np.full(len(items), 1.0 / len(items), dtype=np.float64)
    idxs = rng.choice(len(items), size=take, replace=False, p=probs)
    return [items[int(i)][0] for i in idxs]


CANONICAL_TRAINING_FAMILIES: tuple[str, ...] = (
    "bugres_patch",
    "bugres_no_overheal",
    "polyglot",
    "stage8a_num",
    "lean4_1shot",
    "psb",
    "specialize",
    "base_retention",
)


def _normalize_replay_family_quotas(raw: Any) -> tuple[tuple[str, float], ...]:
    """Normalize a JSON dict or pair list of `{family: target_fraction}` into a hashable tuple."""
    if not raw:
        return ()
    items = raw.items() if isinstance(raw, dict) else raw
    merged: dict[str, float] = {}
    for k, v in items:
        ks = str(k or "").strip().lower()
        if not ks:
            continue
        merged[ks] = max(0.0, float(v))
    return tuple(merged.items())


def classify_training_family(item: dict[str, Any] | None) -> str:
    """Classify a replay row or RL trajectory into a canonical capability/promotion family.

    Honors explicit `_source_family` (from `replay_sources[].family`) or `replay_family` first;
    otherwise infers from source name, family, track, verifier kind, env kind, or stream source.
    """
    if not isinstance(item, dict):
        return "base_retention"
    explicit = str(item.get("_source_family") or item.get("replay_family") or "").strip().lower()
    if explicit:
        return explicit

    verifier = item.get("verifier") if isinstance(item.get("verifier"), dict) else {}
    task = item.get("task") if isinstance(item.get("task"), dict) else {}
    haystack = " ".join(
        str(v or "").strip().lower()
        for v in (
            item.get("_source_name"),
            item.get("source_name"),
            item.get("family"),
            item.get("track"),
            item.get("env_kind"),
            verifier.get("kind"),
            task.get("family"),
        )
        if v
    )
    stream_src = str(item.get("source") or "").strip().lower()

    if any(tok in haystack for tok in ("no_overheal", "nooverheal")):
        return "bugres_no_overheal"
    if any(
        tok in haystack
        for tok in (
            "bug_resilience",
            "bugres",
            "resilience",
            "heal_patch",
            "self_heal",
            "bold_heal",
            "bold_inline",
        )
    ):
        return "bugres_patch"
    if any(
        tok in haystack
        for tok in (
            "fenced_lean",
            "lean4",
            "mathlib",
            "formal_loop",
            "proof_assistant",
            "proof_state",
            "dafny",
            "minif2f",
        )
    ):
        return "lean4_1shot"
    if any(
        tok in haystack
        for tok in (
            "psb",
            "promptable",
            "pseudo_codebase",
            "desc_to_pseudo",
            "free_pseudo",
        )
    ):
        return "psb"
    if any(
        tok in haystack
        for tok in (
            "specialize",
            "futamura",
            "lm_pseudo_ir",
            "lm.pseudo",
            "ir_specialize",
        )
    ):
        return "specialize"
    if any(
        tok in haystack
        for tok in (
            "stage8a",
            "stage8b",
            "numerical",
            "scipy",
            "engine1",
            "numopt",
        )
    ):
        return "stage8a_num"
    if stream_src == "bridge" or any(
        tok in haystack
        for tok in (
            "tier12",
            "wave30b",
            "wave31",
            "wave48",
            "wave54",
            "wave55",
            "cbw",
            "real_oss_bridge",
            "mainstream",
            "polyglot",
        )
    ):
        return "polyglot"
    return "base_retention"


def sample_family_stratified_replay_batch(
    pool: list[dict[str, Any]],
    k: int,
    rng: np.random.Generator,
    *,
    family_quotas: dict[str, float] | tuple[tuple[str, float], ...] | None = None,
    source_max_frac: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample up to `k` unique tasks using family-stratified quotas and optional per-source caps.

    Prevents flat `repeat`-weighted replay from over-sampling timid single-turn anchors (such as
    `wave25a_bugres_no_overheal`) while starving multi-turn `bugres_patch`, `specialize`,
    `stage8a_num`, `lean4_1shot`, `psb`, and `polyglot` anchors.
    Returns `(selected_rows, family_counts)`.
    """
    if not pool or k <= 0:
        return [], {}

    # 1. Deduplicate by task key while accumulating repeat weight and preserving family/source tags
    uniq_entries: dict[str, tuple[dict[str, Any], float, str, str]] = {}
    for row in pool:
        tk = DifficultyWeightedSampler.row_task_key(row)
        if tk in uniq_entries:
            rep_row, w, fam, sname = uniq_entries[tk]
            uniq_entries[tk] = (rep_row, w + 1.0, fam, sname)
        else:
            fam = classify_training_family(row)
            sname = str(row.get("_source_name") or row.get("source_name") or "default")
            uniq_entries[tk] = (row, 1.0, fam, sname)

    by_family: dict[str, list[tuple[dict[str, Any], float, str]]] = {}
    for rep_row, w, fam, sname in uniq_entries.values():
        by_family.setdefault(fam, []).append((rep_row, w, sname))

    avail_fams = sorted(by_family.keys())
    if not avail_fams:
        return [], {}

    k_int = int(k)
    src_max_f = float(source_max_frac)
    source_cap = max(1, int(math.floor(k_int * src_max_f + 1e-9))) if src_max_f > 0.0 else k_int

    explicit_map = dict(_normalize_replay_family_quotas(family_quotas))

    # 2. Compute target shares per available family
    shares: dict[str, float] = {}
    hard_family_caps: dict[str, int] = {}
    if explicit_map:
        pos_listed = {f: explicit_map[f] for f in avail_fams if explicit_map.get(f, 0.0) > 0.0}
        unlisted = [f for f in avail_fams if f not in explicit_map]
        sum_listed = sum(pos_listed.values())
        if pos_listed:
            if sum_listed < 1.0 - 1e-9 and unlisted:
                rem_share = (1.0 - sum_listed) / float(len(unlisted))
                for f in avail_fams:
                    if f in pos_listed:
                        shares[f] = pos_listed[f]
                    elif f in unlisted:
                        shares[f] = rem_share
                    else:
                        shares[f] = 0.0
            else:
                for f in avail_fams:
                    shares[f] = (pos_listed[f] / sum_listed) if f in pos_listed else 0.0
        else:
            # None of the explicitly quoted families exist in pool -> fall back to equal across non-zeroed
            non_zeroed = [f for f in avail_fams if explicit_map.get(f, 1.0) > 0.0]
            if not non_zeroed:
                return [], {}
            for f in avail_fams:
                shares[f] = (1.0 / float(len(non_zeroed))) if f in non_zeroed else 0.0

        for f in avail_fams:
            if f in explicit_map:
                if explicit_map[f] <= 0.0:
                    hard_family_caps[f] = 0
                elif explicit_map[f] <= 0.12:
                    # Strictly bound small capped families (e.g. bugres_no_overheal <= 8%) even during redistribution
                    hard_family_caps[f] = max(1, int(math.floor(k_int * explicit_map[f] + 0.5 + 1e-9)))
                else:
                    hard_family_caps[f] = len(by_family[f])
            else:
                hard_family_caps[f] = len(by_family[f])
    else:
        eq_share = 1.0 / float(len(avail_fams))
        for f in avail_fams:
            shares[f] = eq_share
            hard_family_caps[f] = len(by_family[f])

    # 3. Compute per-family feasible upper bound given pool size and source_cap
    def _family_feasible_cap(f: str) -> int:
        if hard_family_caps.get(f, 0) <= 0:
            return 0
        per_src: dict[str, int] = {}
        for _r, _w, sn in by_family[f]:
            per_src[sn] = per_src.get(sn, 0) + 1
        max_by_src = sum(min(cnt, source_cap) for cnt in per_src.values())
        return min(len(by_family[f]), max_by_src, hard_family_caps[f])

    fam_feasible = {f: _family_feasible_cap(f) for f in avail_fams}

    # 4. Hamilton (Largest Remainder) integer slot apportionment with random tie-break
    raw_slots = {f: float(k_int) * float(shares.get(f, 0.0)) for f in avail_fams}
    alloc = {f: min(fam_feasible[f], int(math.floor(raw_slots[f] + 1e-9))) for f in avail_fams}
    rem_slots = max(0, k_int - sum(alloc.values()))

    tie_noise = {f: float(rng.random()) for f in avail_fams}
    rem_order = sorted(
        avail_fams,
        key=lambda f: (raw_slots[f] - math.floor(raw_slots[f] + 1e-9), tie_noise[f]),
        reverse=True,
    )
    for f in rem_order:
        if rem_slots <= 0:
            break
        if shares.get(f, 0.0) > 0.0 and alloc[f] < fam_feasible[f]:
            alloc[f] += 1
            rem_slots -= 1

    # Redistribute any surplus from exhausted/small families to other non-capped families with capacity
    if rem_slots > 0:
        for _round in range(k_int):
            progressed = False
            for f in sorted(avail_fams, key=lambda x: (shares.get(x, 0.0), tie_noise[x]), reverse=True):
                if rem_slots <= 0:
                    break
                if shares.get(f, 0.0) > 0.0 and alloc[f] < fam_feasible[f]:
                    alloc[f] += 1
                    rem_slots -= 1
                    progressed = True
            if not progressed or rem_slots <= 0:
                break

    # 5. Sample without replacement inside each family while strictly honoring `source_cap`
    selected: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    chosen_keys: set[str] = set()

    def _draw_from_family(fam: str, target_n: int) -> int:
        drawn = 0
        if target_n <= 0:
            return 0
        cands = list(by_family.get(fam, ()))
        while drawn < target_n:
            eligible = [
                (r, w, sn)
                for (r, w, sn) in cands
                if DifficultyWeightedSampler.row_task_key(r) not in chosen_keys
                and source_counts.get(sn, 0) < source_cap
            ]
            if not eligible:
                break
            weights = np.array([w for _r, w, _sn in eligible], dtype=np.float64)
            tot_w = float(weights.sum())
            probs = (
                (weights / tot_w)
                if tot_w > 0.0
                else np.full(len(eligible), 1.0 / float(len(eligible)), dtype=np.float64)
            )
            pick_idx = int(rng.choice(len(eligible), p=probs))
            r_pick, _w_pick, sn_pick = eligible[pick_idx]
            chosen_keys.add(DifficultyWeightedSampler.row_task_key(r_pick))
            source_counts[sn_pick] = source_counts.get(sn_pick, 0) + 1
            family_counts[fam] = family_counts.get(fam, 0) + 1
            selected.append(r_pick)
            drawn += 1
        return drawn

    fam_draw_order = list(avail_fams)
    rng.shuffle(fam_draw_order)
    shortfall = 0
    for f in fam_draw_order:
        want = alloc.get(f, 0)
        got = _draw_from_family(f, want)
        shortfall += max(0, want - got)

    # Top up any shortfall caused by cross-family shared source_cap without violating hard_family_caps
    if shortfall > 0:
        for _round in range(shortfall):
            progressed = False
            for f in fam_draw_order:
                if len(selected) >= k_int:
                    break
                if shares.get(f, 0.0) <= 0.0:
                    continue
                if family_counts.get(f, 0) >= hard_family_caps.get(f, 0):
                    continue
                if _draw_from_family(f, 1) > 0:
                    progressed = True
            if not progressed or len(selected) >= k_int:
                break

    return selected, dict(sorted(family_counts.items()))


class OnlineVerifiedWinBuffer:
    """Family-stratified Best-of-N verified-win buffer for Online ReST-EM SFT consolidation.

    Captures strictly clean verified multi-turn/single-turn wins (`passed=True`, `score >= min_score`,
    `truncated=False`, `loop_detected=False`, no per-turn thinking repetition loop), deduplicates
    per `task_id` keeping the best (highest score -> highest reward -> shortest tokens) trace,
    and samples family-stratified batches prioritizing least-consolidated wins.
    """

    def __init__(
        self,
        *,
        min_score: float = 0.99,
        max_per_family: int = 64,
    ) -> None:
        self.min_score = float(min_score)
        self.max_per_family = max(1, int(max_per_family))
        self._buckets: dict[str, dict[str, dict[str, Any]]] = {}

    def is_eligible(self, traj: dict[str, Any] | None) -> bool:
        if not isinstance(traj, dict):
            return False
        if not bool(traj.get("passed")):
            return False
        if bool(traj.get("truncated", False)) or bool(traj.get("loop_detected", False)):
            return False
        if traj.get("submitted_final") is False:
            return False
        raw_score = traj.get("score", 1.0)
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            return False
        if (not math.isfinite(score)) or score < self.min_score:
            return False
        msgs = traj.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return False
        if not any(isinstance(m, dict) and m.get("role") == "assistant" for m in msgs):
            return False
        return _is_clean_distill_trajectory(traj)

    @staticmethod
    def _quality_tuple(entry: dict[str, Any]) -> tuple[float, float, int]:
        return (
            float(entry.get("score", 0.0)),
            float(entry.get("reward", 0.0)),
            -int(entry.get("generated_tokens", 0)),
        )

    def add(self, traj: dict[str, Any], *, step: int = 0) -> bool:
        if not self.is_eligible(traj):
            return False
        fam = classify_training_family(traj)
        task_key = str(traj.get("task_id") or traj.get("id") or "")
        if not task_key:
            return False
        entry: dict[str, Any] = {
            "id": str(traj.get("id") or task_key),
            "task_id": task_key,
            "_source_family": fam,
            "_source_name": str(traj.get("source_name") or traj.get("_source_name") or traj.get("source") or "online_win"),
            "source": str(traj.get("source") or ""),
            "family": str(traj.get("family") or ""),
            "track": str(traj.get("track") or ""),
            "score": float(traj.get("score", 1.0)),
            "reward": float(traj.get("reward", 1.0)),
            "generated_tokens": int(traj.get("generated_tokens", 0)),
            "step_added": int(step),
            "sft_uses": 0,
            "messages": copy.deepcopy(list(traj["messages"])),
        }
        bucket = self._buckets.setdefault(fam, {})
        if task_key in bucket:
            if self._quality_tuple(entry) > self._quality_tuple(bucket[task_key]):
                # Upgrade to cleaner/higher-scoring/more concise Best-of-N winner
                bucket.pop(task_key)
                bucket[task_key] = entry
                return True
            return False
        if len(bucket) >= self.max_per_family:
            oldest_key = next(iter(bucket))
            bucket.pop(oldest_key, None)
        bucket[task_key] = entry
        return True

    def add_many(self, trajs: list[dict[str, Any]], *, step: int = 0) -> int:
        added = 0
        for tr in trajs:
            if self.add(tr, step=step):
                added += 1
        return added

    def total_size(self) -> int:
        return sum(len(b) for b in self._buckets.values())

    def family_counts(self) -> dict[str, int]:
        return {f: len(b) for f, b in sorted(self._buckets.items()) if b}

    def sample_stratified(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        mark_used: bool = True,
    ) -> list[dict[str, Any]]:
        """Sample up to `batch_size` unique wins round-robin across all non-empty families."""
        k = int(batch_size)
        if k <= 0:
            return []
        non_empty = [f for f, b in self._buckets.items() if b]
        if not non_empty:
            return []
        rng.shuffle(non_empty)

        # Within each family, order by fewest `sft_uses` first (fresh wins first), randomized within ties
        fam_queues: dict[str, list[dict[str, Any]]] = {}
        for fam in non_empty:
            items = list(self._buckets[fam].values())
            tie_keys = [float(rng.random()) for _ in items]
            ordered = [
                it
                for it, _t in sorted(
                    zip(items, tie_keys),
                    key=lambda pair: (int(pair[0].get("sft_uses", 0)), -int(pair[0].get("step_added", 0)), pair[1]),
                )
            ]
            fam_queues[fam] = ordered

        selected: list[dict[str, Any]] = []
        fam_pos = {f: 0 for f in non_empty}
        while len(selected) < k:
            progressed = False
            for fam in non_empty:
                if len(selected) >= k:
                    break
                pos = fam_pos[fam]
                q = fam_queues[fam]
                if pos < len(q):
                    entry = q[pos]
                    fam_pos[fam] = pos + 1
                    if mark_used:
                        entry["sft_uses"] = int(entry.get("sft_uses", 0)) + 1
                    selected.append(entry)
                    progressed = True
            if not progressed:
                break
        return selected

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_score": self.min_score,
            "max_per_family": self.max_per_family,
            "buckets": {
                fam: copy.deepcopy(list(bucket.values()))
                for fam, bucket in sorted(self._buckets.items())
                if bucket
            },
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        self._buckets = {}
        raw_buckets = data.get("buckets")
        if not isinstance(raw_buckets, dict):
            return
        for fam, entries in raw_buckets.items():
            if not isinstance(entries, list):
                continue
            bucket: dict[str, dict[str, Any]] = {}
            for entry in entries[-self.max_per_family :]:
                if not isinstance(entry, dict):
                    continue
                tk = str(entry.get("task_id") or entry.get("id") or "")
                if tk:
                    bucket[tk] = copy.deepcopy(entry)
            if bucket:
                self._buckets[str(fam)] = bucket


def build_token_masked_sft_datum(
    prompt_mi: Any,
    gen_tokens: list[int],
    *,
    max_ctx: int = 65536,
    example_weight_scale: float = 256.0,
) -> Any | None:
    """Build an exact assistant-token-masked cross-entropy SFT `Datum` from `(prompt_mi, gen_tokens)`."""
    from tinker import types
    from tinker_cookbook.supervised.common import create_rightshifted_model_input_and_leftshifted_targets

    if not gen_tokens:
        return None
    if int(prompt_mi.length) + len(gen_tokens) > max_ctx:
        return None
    chunks = list(prompt_mi.chunks) + [types.EncodedTextChunk(tokens=list(gen_tokens))]
    input_mi, target_tokens = create_rightshifted_model_input_and_leftshifted_targets(chunks)
    total_len = len(target_tokens)
    n_gen = len(gen_tokens)
    prefix_len = total_len - n_gen
    if prefix_len < 0:
        return None
    per_tok_w = float(example_weight_scale) / float(max(1, n_gen))
    weights = [0.0] * prefix_len + [per_tok_w] * n_gen
    return types.Datum(
        model_input=input_mi,
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=list(target_tokens), dtype="int64", shape=[total_len]),
            "weights": types.TensorData(data=weights, dtype="float32", shape=[total_len]),
        },
    )


def build_online_win_sft_datums(
    renderer: Any,
    train_on_what: Any,
    win_entries: list[dict[str, Any]],
    *,
    effort: float = 0.5,
    max_ctx: int = 65536,
    mask_thinking_tokens: bool = False,
) -> tuple[list[Any], dict[str, int]]:
    """Convert sampled verified-win entries into assistant-masked multi-turn SFT datums."""
    datums: list[Any] = []
    fam_counts: dict[str, int] = {}
    for entry in win_entries:
        try:
            ds, _ln = build_multimodal_sft_datums(
                renderer,
                train_on_what,
                entry,
                effort=effort,
                max_ctx=max_ctx,
                strip_short_synthetic_thinking_chars=0,
                mask_thinking_tokens=mask_thinking_tokens,
            )
            if ds:
                datums.extend(ds)
                fam = classify_training_family(entry)
                fam_counts[fam] = fam_counts.get(fam, 0) + len(ds)
        except Exception:
            continue
    return datums, dict(sorted(fam_counts.items()))


class AdaptiveKLController:
    """Smooth trust-region KL controller that damps `rl_lr` and boosts `reference_kl_coef` on overshoot.

    Keeps multi-step RL runs cleanly inside the reference checkpoint's trust region:
      - `step_kl > target_kl`: damps `lr_scale` by `max(0.35, 1/sqrt(ratio))` down to `min_lr_scale`,
        and smoothly boosts `kl_coef` by `min(1.5, sqrt(ratio))` up to `base_kl_coef * max_kl_coef_mult`.
      - `0.5 * target_kl <= step_kl <= target_kl`: deadband (holds steady, preventing oscillation).
      - `step_kl < 0.5 * target_kl`: gently relaxes `lr_scale` toward `1.0` and `kl_coef` toward `base_kl_coef`.
    """

    def __init__(
        self,
        *,
        target_kl: float,
        base_kl_coef: float,
        min_lr_scale: float = 0.25,
        max_kl_coef_mult: float = 3.0,
    ) -> None:
        self.target_kl = max(0.0, float(target_kl))
        self.base_kl_coef = max(0.0, float(base_kl_coef))
        self.min_lr_scale = float(np.clip(min_lr_scale, 0.01, 1.0))
        self.max_kl_coef_mult = max(1.0, float(max_kl_coef_mult))
        self.lr_scale: float = 1.0
        self.kl_coef: float = self.base_kl_coef
        self.last_kl: float | None = None
        self.steps_over_target: int = 0

    @property
    def enabled(self) -> bool:
        return self.target_kl > 0.0

    def update(self, step_kl: float) -> dict[str, float]:
        if not self.enabled or not math.isfinite(float(step_kl)):
            return {
                "step_kl": float(step_kl) if math.isfinite(float(step_kl)) else 0.0,
                "lr_scale": self.lr_scale,
                "kl_coef": self.kl_coef,
            }
        eff_kl = max(0.0, float(step_kl))
        self.last_kl = eff_kl
        if eff_kl > self.target_kl:
            self.steps_over_target += 1
            ratio = eff_kl / self.target_kl
            damp = max(0.35, 1.0 / math.sqrt(ratio))
            self.lr_scale = max(self.min_lr_scale, self.lr_scale * damp)
            if self.base_kl_coef > 0.0:
                boost = min(1.5, math.sqrt(ratio))
                self.kl_coef = min(self.base_kl_coef * self.max_kl_coef_mult, self.kl_coef * boost)
        elif eff_kl < 0.5 * self.target_kl:
            self.lr_scale = min(1.0, self.lr_scale * 1.10)
            if self.base_kl_coef > 0.0:
                self.kl_coef = max(self.base_kl_coef, self.kl_coef * 0.90)
        return {
            "step_kl": eff_kl,
            "lr_scale": self.lr_scale,
            "kl_coef": self.kl_coef,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_kl": self.target_kl,
            "base_kl_coef": self.base_kl_coef,
            "min_lr_scale": self.min_lr_scale,
            "max_kl_coef_mult": self.max_kl_coef_mult,
            "lr_scale": self.lr_scale,
            "kl_coef": self.kl_coef,
            "last_kl": self.last_kl,
            "steps_over_target": self.steps_over_target,
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        if "lr_scale" in data:
            self.lr_scale = float(np.clip(float(data["lr_scale"]), self.min_lr_scale, 1.0))
        if "kl_coef" in data and self.base_kl_coef > 0.0:
            self.kl_coef = float(
                np.clip(
                    float(data["kl_coef"]),
                    self.base_kl_coef,
                    self.base_kl_coef * self.max_kl_coef_mult,
                )
            )
        if "last_kl" in data and data["last_kl"] is not None:
            self.last_kl = float(data["last_kl"])
        if "steps_over_target" in data:
            self.steps_over_target = int(data["steps_over_target"])


def build_multimodal_rl_datum(
    prompt_mi: Any,
    gen_tokens: list[int],
    gen_logprobs: list[float],
    advantage: float,
    *,
    max_ctx: int = 65536,
    normalize_by_length: bool = True,
    length_norm_power: float = 0.5,
    token_advantage_deltas: list[float] | None = None,
    delta_norm: float | None = None,
) -> Any | None:
    """Build a multimodal-safe Tinker `importance_sampling` Datum using `ImageChunk`-aware shifting."""
    from tinker import types
    from tinker_cookbook.supervised.common import create_rightshifted_model_input_and_leftshifted_targets

    has_deltas = bool(
        token_advantage_deltas
        and len(token_advantage_deltas) == len(gen_tokens)
        and any(abs(float(x)) > 1e-8 for x in token_advantage_deltas)
    )
    if not gen_tokens or len(gen_tokens) != len(gen_logprobs) or (abs(advantage) < 1e-8 and not has_deltas):
        return None
    if int(prompt_mi.length) + len(gen_tokens) > max_ctx:
        return None

    chunks = list(prompt_mi.chunks) + [types.EncodedTextChunk(tokens=list(gen_tokens))]
    input_mi, target_tokens = create_rightshifted_model_input_and_leftshifted_targets(chunks)
    total_len = len(target_tokens)
    n_gen = len(gen_tokens)
    prefix_len = total_len - n_gen
    if prefix_len < 0:
        return None

    # Trajectory-level length normalization (`length_norm_power=1.0` gives exact 1/N sequence-level invariance!).
    # Per-token regularizer deltas (OPSD / Ref-KL) are NOT divided by per-sequence `n_gen ** length_norm_power`
    # (which caused up to 16x short-vs-long distortion); they stay un-distorted or uniformly scaled by a
    # sequence-length-independent `delta_norm` (e.g. step mean_len ** length_norm_power).
    norm = max(1.0, float(n_gen) ** float(length_norm_power)) if normalize_by_length else 1.0
    per_tok_adv = float(advantage) / norm
    lp_vec = [0.0] * prefix_len + [float(x) for x in gen_logprobs]
    if has_deltas and token_advantage_deltas is not None:
        d_norm = max(1.0, float(delta_norm)) if (normalize_by_length and delta_norm is not None) else 1.0
        gen_advs = [per_tok_adv + (float(d) / d_norm) for d in token_advantage_deltas]
    else:
        gen_advs = [per_tok_adv] * n_gen
    adv_vec = [0.0] * prefix_len + gen_advs

    return types.Datum(
        model_input=input_mi,
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=list(target_tokens), dtype="int64", shape=[total_len]),
            "logprobs": types.TensorData(data=lp_vec, dtype="float32", shape=[total_len]),
            "advantages": types.TensorData(data=adv_vec, dtype="float32", shape=[total_len]),
        },
    )


def _format_assistant_distill_message(thinking: str | None, visible: str) -> dict[str, Any]:
    """Build a canonical `TmlV0`-compatible assistant message preserving thinking + text."""
    if thinking and thinking.strip():
        return {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": thinking.strip()},
                {"type": "text", "text": visible},
            ],
        }
    return {"role": "assistant", "content": visible}


def persist_trajectory_messages(
    messages: list[dict[str, Any]],
    *,
    image_dir: Path,
    prefix: str,
    repo_root: Path = _REPO_ROOT,
) -> list[dict[str, Any]]:
    """Deep-copy `messages` for distillation, persisting any ephemeral/temp `image_path` files."""
    saved: list[dict[str, Any]] = []
    img_idx = 0
    repo_resolved = repo_root.resolve()
    safe_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", prefix)[:80]
    for msg in messages:
        item = copy.deepcopy(dict(msg))
        content = item.get("content")
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_path" and part.get("path"):
                    raw_p = Path(str(part["path"]))
                    resolved = raw_p.resolve() if raw_p.is_absolute() else (repo_resolved / raw_p).resolve()
                    try:
                        rel = resolved.relative_to(repo_resolved)
                        new_parts.append({"type": "image_path", "path": str(rel)})
                    except ValueError:
                        # Ephemeral temp file (e.g. VisualLoopEnv obs_*.png) -> copy into distill_images/
                        if resolved.is_file():
                            image_dir.mkdir(parents=True, exist_ok=True)
                            ext = resolved.suffix or ".png"
                            dst = image_dir / f"{safe_prefix}_{img_idx:02d}{ext}"
                            shutil.copy2(resolved, dst)
                            img_idx += 1
                            try:
                                rel_dst = dst.resolve().relative_to(repo_resolved)
                                new_parts.append({"type": "image_path", "path": str(rel_dst)})
                            except ValueError:
                                new_parts.append({"type": "image_path", "path": str(dst.resolve())})
                        else:
                            new_parts.append(part)
                else:
                    new_parts.append(part)
            item["content"] = new_parts
        saved.append(item)
    return saved


def sanitize_ephemeral_image_paths(
    messages: list[dict[str, Any]],
    *,
    repo_root: Path = _REPO_ROOT,
) -> list[dict[str, Any]]:
    """Deep-copy `messages`, replacing non-persisted temp `image_path` parts so logs never hold dead `/tmp` paths."""
    cleaned: list[dict[str, Any]] = []
    repo_resolved = repo_root.resolve()
    for msg in messages:
        item = copy.deepcopy(dict(msg))
        content = item.get("content")
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_path" and part.get("path"):
                    raw_p = Path(str(part["path"]))
                    resolved = raw_p.resolve() if raw_p.is_absolute() else (repo_resolved / raw_p).resolve()
                    try:
                        rel = resolved.relative_to(repo_resolved)
                        new_parts.append({"type": "image_path", "path": str(rel)})
                    except ValueError:
                        new_parts.append({"type": "ephemeral_image_omitted", "filename": raw_p.name})
                else:
                    new_parts.append(part)
            item["content"] = new_parts
        cleaned.append(item)
    return cleaned


class DifficultyWeightedSampler:
    """Dynamic online difficulty-weighted curriculum sampler for GRPO within a cluster.

    Prioritizes tasks at the solvable learning frontier (`0 < pass_rate < 0.85`, peaking at
    maximum Bernoulli variance `p*(1-p)` around `p=0.5`), gives optimistic exploration weight
    to unseen tasks, smoothly down-weights saturated tasks (`p >= 0.85` -> floor `0.15`), and
    boosts weaker sub-tracks within the cluster via an inverse track pass-rate multiplier.

    Optional anti-saturation rebalancing (disabled by default for 100% backward compatibility):
      - `antisat_ema_threshold`: caps sampling weight of any track with `EMA >= threshold`
        to `antisat_cap_weight` (default `0.05` anchor replay), even across `repeat > 1` copies.
      - `weak_track_boost`: up-weights tracks with `EMA <= weak_track_ema_threshold` (default
        `0.25`), with an extra priority frontier boost for `PRIORITY_WEAK_TRACKS`.
    """

    PRIORITY_WEAK_TRACKS: frozenset[str] = frozenset({
        "bridge",
        "dafny-formal-oss",
        "c_syscall_stateful",
        "bash-messy-io",
        "concurrent_reactive_oss_bridge",
        "coro_persistent_subagent",
        "wave27b-spec-to-exec-cpp",
        "browser_exec_reactive",
    })

    def __init__(
        self,
        ema_alpha: float = 0.35,
        track_balance_power: float = 0.0,
        one_epoch_unique: bool = True,
        *,
        antisat_ema_threshold: float | None = None,
        antisat_cap_weight: float = 0.05,
        weak_track_boost: float = 1.0,
        weak_track_ema_threshold: float = 0.25,
        priority_weak_tracks: tuple[str, ...] | frozenset[str] | None = None,
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.track_balance_power = float(np.clip(track_balance_power, 0.0, 1.0))
        self.one_epoch_unique = bool(one_epoch_unique)
        self.antisat_ema_threshold = (
            float(np.clip(antisat_ema_threshold, 0.0, 1.0))
            if antisat_ema_threshold is not None
            else None
        )
        self.antisat_cap_weight = float(max(1e-4, antisat_cap_weight))
        self.weak_track_boost = float(max(1.0, weak_track_boost))
        self.weak_track_ema_threshold = float(np.clip(weak_track_ema_threshold, 0.0, 1.0))
        self.priority_weak_tracks: frozenset[str] = (
            frozenset(priority_weak_tracks)
            if priority_weak_tracks is not None
            else self.PRIORITY_WEAK_TRACKS
        )
        self.task_stats: dict[str, dict[str, float]] = {}
        self.track_stats: dict[str, dict[str, float]] = {}
        self.seen_task_keys: set[str] = set()

    def is_saturated_track(self, track_key: str) -> bool:
        if self.antisat_ema_threshold is None:
            return False
        tst = self.track_stats.get(track_key)
        if tst is None or tst.get("n", 0.0) <= 0.0:
            return False
        tp = float(np.clip(tst.get("ema_pass", 0.5), 0.0, 1.0))
        return tp >= self.antisat_ema_threshold

    def load_track_stats_from_state(self, state_path: Path) -> int:
        """Seed `track_stats` from a prior stage's `state.json` (decaying stale EMAs toward 0.5)."""
        raw = json.loads(Path(state_path).read_text(encoding="utf-8"))
        ds = raw.get("difficulty_sampler") if isinstance(raw, dict) else None
        src = ds.get("track_stats") if isinstance(ds, dict) else None
        if not isinstance(src, dict):
            return 0
        loaded = 0
        for k, v in src.items():
            if isinstance(v, dict) and "ema_pass" in v:
                raw_ema = float(np.clip(v.get("ema_pass", 0.5), 0.0, 1.0))
                decayed_ema = 0.5 + 0.5 * (raw_ema - 0.5)
                self.track_stats[str(k)] = {
                    "n": float(v.get("n", 1.0)),
                    "ema_pass": decayed_ema,
                }
                loaded += 1
        return loaded

    @staticmethod
    def row_task_key(row: dict[str, Any]) -> str:
        t = row.get("task")
        tid = (
            row.get("id")
            or row.get("task_id")
            or (t.get("id") if isinstance(t, dict) else None)
            or row.get("source_id")
        )
        return str(tid or id(row))

    @staticmethod
    def row_track_key(row: dict[str, Any]) -> str:
        t = row.get("task")
        tr = (
            row.get("track")
            or row.get("language")
            or (t.get("language") if isinstance(t, dict) else None)
            or row.get("_source_name")
            or "default"
        )
        return str(tr)

    def task_weight(
        self,
        task_key: str,
        track_key: str,
        *,
        ignore_antisat: bool = False,
    ) -> float:
        st = self.task_stats.get(task_key)
        if st is None or st.get("n", 0.0) <= 0.0:
            base = 1.5
        else:
            p = float(np.clip(st.get("ema_pass", 0.5), 0.0, 1.0))
            vs = float(np.clip(st.get("ema_var", 0.5), 0.0, 1.0))
            n_obs = float(st.get("n", 1.0))
            if p >= 0.85:
                # Keep a healthy retention floor so passing tracks (e.g. C/Bash, Wave 50c/51b) are never starved.
                base = max(0.35, 0.75 * (1.0 - p) / 0.15)
            elif p > 0.02:
                frontier = 4.0 * p * (1.0 - p)  # peaks at 1.0 when p=0.5
                base = 0.6 + 2.4 * frontier
            else:
                # Zero-pass guard: down-weight below the active frontier (0.6..3.0), but cap
                # decay so hard tasks with dense partial-score signal are never permanently starved.
                decay = min(3.0, 1.0 + 0.20 * max(0.0, n_obs - 2.0))
                base = max(0.14, (0.25 + 0.45 * vs) / decay)

        tst = self.track_stats.get(track_key)
        if tst is not None and tst.get("n", 0.0) > 0.0:
            tp = float(np.clip(tst.get("ema_pass", 0.5), 0.0, 1.0))
            tn = float(tst.get("n", 1.0))
            if tp <= 0.02 and tn >= 4.0:
                track_mult = 1.0 + 0.35 * (1.0 - tp)
            else:
                track_mult = 1.0 + 0.8 * (1.0 - tp)
        else:
            tp = None
            track_mult = 1.4

        raw_w = float(max(0.05, base * track_mult))

        # Anti-saturation cap: clamp tracks with EMA >= threshold to anchor replay weight
        if (
            (not ignore_antisat)
            and self.antisat_ema_threshold is not None
            and tp is not None
            and tp >= self.antisat_ema_threshold
        ):
            return float(min(raw_w, self.antisat_cap_weight))

        # Weak-track frontier boost: concentrate sampling mass onto low-EMA & priority frontier tracks
        if self.weak_track_boost > 1.0:
            is_priority = track_key in self.priority_weak_tracks
            if tp is not None and tp <= self.weak_track_ema_threshold:
                prio_mult = 1.25 if is_priority else 1.0
                return float(raw_w * self.weak_track_boost * prio_mult)
            if tp is None and is_priority:
                return float(raw_w * self.weak_track_boost)

        return raw_w

    def sample_rows(
        self,
        pool: list[dict[str, Any]],
        k: int,
        rng: np.random.Generator,
        *,
        mark_seen: bool = True,
    ) -> list[dict[str, Any]]:
        n = len(pool)
        if n == 0 or k <= 0:
            return []
        track_keys = [self.row_track_key(r) for r in pool]
        ignore_flags = [bool(r.get("_ignore_antisat", False)) for r in pool]
        raw_weights = [
            self.task_weight(self.row_task_key(r), trk, ignore_antisat=ig)
            for r, trk, ig in zip(pool, track_keys, ignore_flags)
        ]
        if self.track_balance_power > 0.0:
            track_counts: dict[str, int] = {}
            for trk in track_keys:
                track_counts[trk] = track_counts.get(trk, 0) + 1
            if len(track_counts) > 1:
                p = self.track_balance_power
                raw_weights = [
                    w / (float(max(4, track_counts[trk])) ** p)
                    for w, trk in zip(raw_weights, track_keys)
                ]
        # Aggregate weights by unique task key so `repeat > 1` boosts visitation priority
        # without ever sampling duplicate tasks within a batch or violating 1-epoch discipline.
        uniq_rep: dict[str, tuple[dict[str, Any], float, str, bool]] = {}
        for r, w, trk, ig in zip(pool, raw_weights, track_keys, ignore_flags):
            tk = self.row_task_key(r)
            if tk in uniq_rep:
                prev_r, prev_w, prev_trk, prev_ig = uniq_rep[tk]
                eff_ig = prev_ig or ig
                new_w = prev_w + float(w)
                if (not eff_ig) and self.is_saturated_track(prev_trk):
                    new_w = min(new_w, self.antisat_cap_weight)
                uniq_rep[tk] = (prev_r, new_w, prev_trk, eff_ig)
            else:
                init_w = (
                    min(float(w), self.antisat_cap_weight)
                    if ((not ig) and self.is_saturated_track(trk))
                    else float(w)
                )
                uniq_rep[tk] = (r, init_w, trk, ig)
        uniq_items = [(tk, (r, w)) for tk, (r, w, _trk, _ig) in uniq_rep.items()]
        if self.one_epoch_unique:
            unseen = [(tk, rw) for tk, rw in uniq_items if tk not in self.seen_task_keys]
            if len(unseen) >= k:
                cand_items = unseen
            elif unseen:
                # Take all remaining unseen unique tasks, then top up from full unique pool
                cand_items = unseen
            else:
                cand_items = uniq_items
        else:
            cand_items = uniq_items

        take = min(k, len(cand_items))
        weights = np.array([rw[1] for _tk, rw in cand_items], dtype=np.float64)
        total = float(weights.sum())
        probs = (weights / total) if total > 0.0 else np.full(len(cand_items), 1.0 / len(cand_items), dtype=np.float64)
        idxs = rng.choice(len(cand_items), size=take, replace=False, p=probs)
        chosen = [cand_items[int(i)] for i in idxs]
        if self.one_epoch_unique and mark_seen:
            for tk, _rw in chosen:
                self.seen_task_keys.add(tk)
        return [rw[0] for _tk, rw in chosen]

    def update(self, row: dict[str, Any], passes: list[bool], rewards: list[float]) -> None:
        if not passes:
            return
        tkey = self.row_task_key(row)
        trkey = self.row_track_key(row)
        pass_rate = float(np.mean([1.0 if p else 0.0 for p in passes]))
        rew_std = float(np.std(rewards)) if len(rewards) > 1 else 0.0
        var_sig = 1.0 if ((0.0 < pass_rate < 1.0) or (rew_std > 0.02)) else 0.0
        a = self.ema_alpha

        st = self.task_stats.get(tkey)
        if st is None:
            self.task_stats[tkey] = {"n": 1.0, "ema_pass": pass_rate, "ema_var": var_sig}
        else:
            st["n"] = float(st.get("n", 0.0)) + 1.0
            st["ema_pass"] = (1.0 - a) * float(st["ema_pass"]) + a * pass_rate
            st["ema_var"] = (1.0 - a) * float(st["ema_var"]) + a * var_sig

        tst = self.track_stats.get(trkey)
        if tst is None:
            self.track_stats[trkey] = {"n": 1.0, "ema_pass": pass_rate}
        else:
            tst["n"] = float(tst.get("n", 0.0)) + 1.0
            tst["ema_pass"] = (1.0 - a) * float(tst["ema_pass"]) + a * pass_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "ema_alpha": self.ema_alpha,
            "task_stats": self.task_stats,
            "track_stats": self.track_stats,
            "seen_task_keys": sorted(self.seen_task_keys),
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        if isinstance(data.get("task_stats"), dict):
            self.task_stats = {str(k): dict(v) for k, v in data["task_stats"].items() if isinstance(v, dict)}
        if isinstance(data.get("track_stats"), dict):
            self.track_stats = {str(k): dict(v) for k, v in data["track_stats"].items() if isinstance(v, dict)}
        if isinstance(data.get("seen_task_keys"), list):
            self.seen_task_keys = {str(k) for k in data["seen_task_keys"]}

    def summary(self) -> dict[str, float]:
        return {k: round(float(v.get("ema_pass", 0.0)), 3) for k, v in sorted(self.track_stats.items())}


def row_pair_key(row: dict[str, Any]) -> str:
    """Return the shared counterfactual pair identifier for `row`, or empty string if unpaired."""
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    pid = (
        row.get("pairId")
        or row.get("pair_id")
        or meta.get("pairId")
        or meta.get("pair_id")
        or task.get("pairId")
        or task.get("pair_id")
        or ""
    )
    return str(pid).strip()


def sample_paired_batch(
    pool: list[dict[str, Any]],
    k: int,
    rng: np.random.Generator,
    diff_sampler: "DifficultyWeightedSampler | None" = None,
) -> list[dict[str, Any]]:
    """Sample up to `k` rows, co-sampling counterfactual partners (`pairId`) into the same batch."""
    if not pool or k <= 0:
        return []
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for r in pool:
        pk = row_pair_key(r)
        if pk:
            tid = DifficultyWeightedSampler.row_task_key(r)
            by_pair.setdefault(pk, {}).setdefault(tid, r)

    candidates = (
        diff_sampler.sample_rows(pool, min(k, len(pool)), rng, mark_seen=False)
        if diff_sampler is not None
        else [pool[int(i)] for i in rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
    )
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    enforce_unseen_partner = bool(diff_sampler is not None and diff_sampler.one_epoch_unique)
    for row in candidates:
        if len(selected) >= k:
            break
        rid = DifficultyWeightedSampler.row_task_key(row)
        if rid in seen_ids:
            continue
        selected.append(row)
        seen_ids.add(rid)
        pk = row_pair_key(row)
        if pk and len(selected) < k:
            partners = [
                p
                for ptid, p in by_pair.get(pk, {}).items()
                if ptid not in seen_ids
                and (not enforce_unseen_partner or ptid not in diff_sampler.seen_task_keys)
            ]
            if partners:
                partner = partners[int(rng.integers(0, len(partners)))]
                selected.append(partner)
                seen_ids.add(DifficultyWeightedSampler.row_task_key(partner))
    selected = selected[:k]
    if diff_sampler is not None and diff_sampler.one_epoch_unique:
        for row in selected:
            diff_sampler.seen_task_keys.add(DifficultyWeightedSampler.row_task_key(row))
    return selected


def scale_paired_counterfactual_advantages(
    batch_items: list[tuple[dict[str, Any], list[bool], list[float]]],
    *,
    bonus: float = 0.25,
) -> list[list[float]]:
    """Amplify positive advantages AFTER per-row z-score normalization when both counterfactual partners pass.

    Why AFTER normalization: on binary rewards like `[1, 1, 0, 0]`, adding a reward bonus BEFORE
    `compute_group_advantages()` rescales `[1+b, 1+b, 0, 0]` back to identical `[1, 1, -1, -1]`!
    Scaling positive advantages *post-normalization* by `(1 + bonus * mean_partner_pass_rate)`
    ensures solving both counterfactual branches genuinely amplifies the policy gradient update.
    """
    if bonus <= 0.0 or len(batch_items) < 2:
        return [list(advs) for _r, _p, advs in batch_items]

    pair_stats: dict[str, list[tuple[str, float]]] = {}
    for row, passes, _advs in batch_items:
        pk = row_pair_key(row)
        tid = DifficultyWeightedSampler.row_task_key(row)
        pr = float(np.mean([1.0 if p else 0.0 for p in passes])) if passes else 0.0
        pair_stats.setdefault(pk, []).append((tid, pr))

    out: list[list[float]] = []
    for row, _passes, advs in batch_items:
        pk = row_pair_key(row)
        tid = DifficultyWeightedSampler.row_task_key(row)
        partner_prs = [pr for otid, pr in pair_stats.get(pk, []) if otid != tid]
        if partner_prs:
            mult = 1.0 + float(bonus) * float(np.mean(partner_prs))
            out.append([float(a * mult) if a > 0.0 else float(a) for a in advs])
        else:
            out.append(list(advs))
    return out


def apply_paired_counterfactual_bonus(
    batch_outcomes: list[tuple[dict[str, Any], list[bool], list[float]]],
    *,
    bonus: float = 0.25,
) -> list[list[float]]:
    """Boost passing rollouts on task A by `+ bonus * partner_pass_rate` when its counterfactual partner B is co-sampled.

    Directly penalizes branch-blind memorized shortcuts (which pass A at 1.0 but fail B at 0.0 -> bonus 0.0)
    while amplifying causal fidelity when BOTH sides of a branch-flipping pair pass.
    """
    if bonus <= 0.0 or len(batch_outcomes) < 2:
        return [list(rews) for _, _, rews in batch_outcomes]

    # Map pair_key -> list of (task_id, pass_rate)
    pair_stats: dict[str, list[tuple[str, float]]] = {}
    for row, passes, _rews in batch_outcomes:
        pk = row_pair_key(row)
        if not pk or not passes:
            continue
        tid = DifficultyWeightedSampler.row_task_key(row)
        pr = float(np.mean([1.0 if p else 0.0 for p in passes]))
        pair_stats.setdefault(pk, []).append((tid, pr))

    adjusted: list[list[float]] = []
    for row, passes, rews in batch_outcomes:
        pk = row_pair_key(row)
        tid = DifficultyWeightedSampler.row_task_key(row)
        partner_prs = [pr for otid, pr in pair_stats.get(pk, []) if otid != tid]
        if partner_prs:
            mean_partner_pr = float(np.mean(partner_prs))
            adj = [
                float(r + bonus * mean_partner_pr) if ok else float(r)
                for ok, r in zip(passes, rews)
            ]
            adjusted.append(adj)
        else:
            adjusted.append(list(rews))
    return adjusted


@dataclass(frozen=True)
class Stage17BRLConfig:
    model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    initial_checkpoint: str | None = None
    canary_gate: str | None = None
    output_dir: str = "runs/inkling-v15-stage17b-rl"
    max_ctx: int = 65536
    effort: float = 0.5
    rl_steps: int = 40
    bridge_tasks_per_step: int = 0
    bridge_max_tokens: int = 12288
    bridge_max_generated_tokens: int = 32768
    bridge_reactive_max_turns: int | None = None
    bridge_max_turns: int = 32
    bridge_timeout_seconds: float = 60.0
    single_tasks_per_step: int = 4
    vloop_tasks_per_step: int = 2
    group_size: int = 4
    vloop_max_turns: int = 3
    formal_loop_max_tokens: int = 0
    max_tokens: int = 6144
    temperature: float = 0.8
    rl_lr: float = 4.0e-6
    replay_lr: float = 2.0e-6
    replay_batch_size: int = 8
    replay_every_n_steps: int = 2
    num_lr: float = 4.0e-6
    allow_mismatched_num_lr: bool = False
    num_grad_clip_norm: float = 0.2
    num_batch_size: int = 8
    num_every_n_steps: int = 4
    shared_candidate_ids: bool = True
    num_logit_scale: float = 1.0
    num_scaled_corpus: bool = False
    difficulty_weighted_sampling: bool = True
    track_balance_power: float = 0.0
    antisat_ema_threshold: float | None = None
    antisat_cap_weight: float = 0.05
    weak_track_boost: float = 1.0
    weak_track_ema_threshold: float = 0.25
    init_track_stats_from: str | None = None
    dual_granularity_grpo: bool = True
    dg_step_weight: float = 0.20
    paired_counterfactual_bonus: float = 0.25
    concise_bonus: float = 0.08
    concise_floor_frac: float = 0.15
    truncation_penalty: float = 0.35
    likelihood_rl_tasks_per_step: int = 0
    likelihood_rl_max_turns_per_row: int = 2
    likelihood_rl_max_thought_tokens: int = 4096
    likelihood_rl_std_floor: float = 0.5
    likelihood_rl_concise_nats: float = 1.5
    relative_concise_bonus_nats: float = 0.0
    tool_turn_boost: float = 1.8
    temperature_spread: float = 0.1
    compress_only_accurate_groups: bool = True
    compression_ll_threshold: float = -0.25
    target_anchor_weight: float = 0.25
    tool_turn_anchor_weight: float = 0.25
    opsd_coef: float = 0.0
    opsd_clip: float = 5.0
    opsd_ll_threshold: float = -0.5
    opsd_center_deltas: bool = False
    opsd_use_base_teacher: bool = False
    specialist_teacher_checkpoints: tuple[tuple[str, str], ...] = ()
    require_specialist_teachers: bool = False
    failure_opsd_enabled: bool = True
    truncation_opsd_prefix_tokens: int = 1600
    reference_kl_coef: float = 0.0
    reference_kl_clip: float = 20.0
    reference_checkpoint: str | None = None
    ll_anchor_kl_scale: float = 0.25
    loop_penalty: float = 0.60
    loop_penalty_scale: float = 1.0
    loop_penalty_cap: float = 1.50
    mid_rollout_loop_guard: bool = False
    max_neg_turns_per_failed_episode: int = 4
    seed: int = 1700
    seen_task_ledger_path: str | None = None
    seen_task_ledger_write_mode: str = "in_place"
    strict_single_epoch_rl: bool = False
    max_replay_task_exposures: int = 0
    datum_length_norm_power: float = 1.0
    stream_grad_weights: tuple[tuple[str, float], ...] = ()
    clamp_fail_positive_adv: bool = True
    skip_all_fail_neg_groups: bool = False
    filter_clean_replay: bool = True
    mask_replay_thinking_tokens: bool = True
    handover_pressure_tokens: int | None = None
    auto_enable_handover_on_long_tasks: bool = True
    handover_long_task_min_prompt_tokens: int = 3500
    handover_opsd_enabled: bool = True
    handover_success_bonus: float = 0.15
    state_note_tasks_per_step: int = 0
    state_note_use_ll_pool: bool = False
    state_note_max_tokens: int = 2048
    state_note_max_segments: int = 3
    state_note_train_continuation: bool = True
    state_note_continuation_max_tokens: int = 2048
    state_note_continuation_group_size: int = 2
    state_note_continuation_target_anchor_weight: float = 0.0
    state_note_continuation_tool_turn_anchor_weight: float = 0.0
    enhance_prompts: bool = True
    single_allow_state_note: bool = False
    enable_scratch_memory: bool = False
    scratch_encourage_bonus: float = 0.0
    scratch_cost_per_call: float = 0.0
    scratch_free_calls: int = 2
    bridge_recoverable_truncation_turns: int = 2
    failure_anchor_weight: float = 0.08
    lr_warmup_fraction: float = 0.08
    lr_min_mult: float = 0.2
    record_trajectories: bool = True
    checkpoint_every: int = 10
    rpc_timeout_s: float = 1200.0
    concurrency: int = 6
    # Specialist storage-safe export: save sampler first, optionally export adapter_model.safetensors
    # directly from the live TrainingClient and skip bulky 8.8 GiB final weights/ state on Tinker.
    export_final_weights_file: str | None = None
    save_final_training_state: bool = True
    num_tracks: tuple[str, ...] = ("0", "a", "b", "c", "d", "e", "f")
    strip_short_synthetic_thinking_chars: int = 0
    # Stage 24 Algorithmic Upgrades (opt-in, backward-compatible defaults)
    online_win_sft_enabled: bool = False
    online_win_sft_lr: float = 0.0
    online_win_sft_batch_size: int = 8
    online_win_sft_min_score: float = 0.99
    online_win_sft_every_n_steps: int = 1
    online_win_sft_max_buffer_per_family: int = 64
    online_win_sft_mask_thinking_tokens: bool = False
    replay_family_stratified: bool = False
    replay_source_max_frac: float = 0.0
    replay_family_quotas: tuple[tuple[str, float], ...] = ()
    adaptive_kl_target: float = 0.0
    adaptive_kl_min_scale: float = 0.25
    adaptive_kl_max_coef_mult: float = 3.0
    advantage_clip: float = 0.0
    rl_grad_clip_norm: float = 0.5
    replay_grad_clip_norm: float = 0.5
    bridge_sources: tuple[dict[str, Any], ...] = ()
    single_turn_sources: tuple[dict[str, Any], ...] = ()
    visual_loop_sources: tuple[dict[str, Any], ...] = ()
    downstream_encoder_sources: tuple[str, ...] = ()
    downstream_executor_checkpoint: str | None = None
    downstream_executor_model: str | None = None
    downstream_executor_max_tokens: int = 4096
    downstream_executor_effort: float = 0.25
    downstream_anchor_checkpoint: str | None = None
    downstream_anchor_model: str | None = None
    round1_predictions: str | None = None
    likelihood_rl_sources: tuple[dict[str, Any], ...] = ()
    replay_sources: tuple[dict[str, Any], ...] = ()


def _group_temperature(base_temp: float, spread: float, g_idx: int, group_size: int) -> float:
    """Spread sampling temperatures cleanly across rollouts in a group for better exploration."""
    if spread <= 0.0 or group_size <= 1:
        return float(base_temp)
    frac = (2.0 * float(g_idx) / float(group_size - 1)) - 1.0  # -1.0 .. +1.0
    return float(max(0.1, min(1.3, float(base_temp) + frac * float(spread))))


def _expand_handover_pool(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split multi-segment handover rows into true fresh-window Segment 0 + Segment 1..K examples."""
    if not rows:
        return []
    from tinker_js.runner import expand_handover_sft_examples

    expanded: list[dict[str, Any]] = []
    for row in rows:
        events = row.get("handover_events") or []
        if row.get("env_kind") == "large_repo_loop" and events:
            # Raw winning trajectories may also enter the pool directly, without
            # going through the standalone specialist distillation exporter.
            base = {k: v for k, v in row.items() if k != "handover_events"}
            base_id = str(row.get("id") or row.get("source_id") or "repo")
            orig_source_id = str(row.get("source_id") or base_id)
            for idx, event in enumerate(events):
                expanded.append({
                    **base,
                    "id": f"{base_id}::ho_seg{idx}",
                    "source_id": orig_source_id,
                    "messages": event["pre_handover_messages"],
                })
            expanded.append(base)
            continue
        msgs = row.get("messages")
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        has_ho = bool(isinstance(meta.get("handoverSegments"), dict)) or (
            isinstance(msgs, list)
            and any(
                isinstance(m, dict)
                and (
                    (m.get("role") == "tool" and m.get("name") == "context.handover")
                    or (m.get("role") == "user" and "[Context Handover #" in str(m.get("content") or ""))
                )
                for m in msgs
            )
        )
        if has_ho:
            try:
                segs = expand_handover_sft_examples(row)
                if segs and len(segs) > 1:
                    base_id = str(row.get("id") or row.get("source_id") or "ho")
                    orig_source_id = str(row.get("source_id") or base_id)
                    for s_idx, seg in enumerate(segs):
                        merged = {
                            k: v
                            for k, v in row.items()
                            if k not in ("messages", "metadata")
                        }
                        merged["id"] = f"{base_id}::ho_seg{s_idx}"
                        merged["source_id"] = orig_source_id
                        merged["messages"] = seg["messages"]
                        merged["metadata"] = seg.get("metadata", {})
                        expanded.append(merged)
                    continue
            except Exception:
                pass
        expanded.append(row)
    return expanded


def _await_rpc(fut: Any, timeout_s: float, label: str) -> Any:
    """Await a Tinker APIFuture with an explicit timeout so a dropped remote RPC fails fast."""
    timeout = float(timeout_s) if timeout_s and timeout_s > 0 else None
    try:
        return fut.result(timeout=timeout)
    except TimeoutError as exc:
        raise TimeoutError(
            f"[stage17b-rl] Tinker RPC timed out after {timeout_s:.0f}s: {label}"
        ) from exc


def _normalize_specialist_teacher_map(raw: Any) -> tuple[tuple[str, str], ...]:
    """Normalize a JSON dict or pair list of `{pattern: sampler_checkpoint_uri}` into a hashable tuple."""
    if not raw:
        return ()
    items = raw.items() if isinstance(raw, dict) else raw
    out: list[tuple[str, str]] = []
    for k, v in items:
        ks = str(k or "").strip()
        vs = str(v or "").strip()
        if ks and vs:
            out.append((ks, vs))
    return tuple(out)


def resolve_specialist_teacher_sampler(
    row: dict[str, Any] | None,
    specialist_samplers: dict[str, Any] | None,
    default_sampler: Any,
) -> tuple[Any, str | None]:
    """Select the most specific specialist OPSD teacher sampler for `row`, falling back to `default_sampler`.

    Supports explicit typed selectors (`lang:<x>`, `track:<x>`, `source:<x>`, `verifier:<x>`)
    and general keys (case-insensitive, longest key wins). Short bare keys (`len <= 3`, e.g. `"c"`,
    `"go"`, `"py"`) require exact language equality so `"c"` never accidentally matches a Bash row
    whose `_source_name` contains `"c_bash"`. An optional `"default"` key acts as a catch-all.
    """
    if not specialist_samplers:
        return default_sampler, None
    source_s = ""
    track_s = ""
    vkind_s = ""
    schema_s = ""
    lang_set: set[str] = set()
    haystacks: list[str] = []
    if isinstance(row, dict):
        verifier = row.get("verifier") if isinstance(row.get("verifier"), dict) else {}
        task = row.get("task") if isinstance(row.get("task"), dict) else {}
        source_s = str(row.get("_source_name") or "").strip().lower()
        track_s = str(row.get("track") or "").strip().lower()
        vkind_s = str(verifier.get("kind") or "").strip().lower()
        schema_s = str(row.get("schema") or "").strip().lower()
        for lv in (row.get("language"), task.get("language")):
            ls = str(lv or "").strip().lower()
            if ls:
                lang_set.add(ls)
        for s in (source_s, track_s, vkind_s, *sorted(lang_set), schema_s):
            if s:
                haystacks.append(s)
    best_key: str | None = None
    best_score = -1
    for key in specialist_samplers:
        kl = key.strip().lower()
        if not kl or kl == "default":
            continue
        matched = False
        score = len(kl)
        if kl.startswith("lang:"):
            target = kl[5:].strip()
            matched = bool(target) and (target in lang_set)
            score = 1000 + len(target)
        elif kl.startswith("track:"):
            target = kl[6:].strip()
            matched = bool(target) and (target == track_s or target in track_s)
            score = 500 + len(target)
        elif kl.startswith("source:"):
            target = kl[7:].strip()
            matched = bool(target) and (target == source_s or target in source_s)
            score = 400 + len(target)
        elif kl.startswith("verifier:"):
            target = kl[9:].strip()
            matched = bool(target) and (target == vkind_s or target in vkind_s)
            score = 600 + len(target)
        elif len(kl) <= 3:
            # Short bare keys (e.g. "c", "go", "py") require exact language equality!
            matched = kl in lang_set
        else:
            matched = any(kl in h for h in haystacks)
        if matched and score > best_score:
            best_key = key
            best_score = score
    if best_key is not None:
        return specialist_samplers[best_key], best_key
    if "default" in specialist_samplers:
        return specialist_samplers["default"], "default"
    return default_sampler, None


_SHORT_LOOP_ENV_KINDS = frozenset({"visual_loop", "comp_loop", "formal_loop", "rtl_loop", "solver_loop"})


def _resolve_vloop_max_turns(
    row: dict[str, Any],
    default_max_turns: int,
    *,
    hard_cap: int | None = None,
    env_kind: str | None = None,
) -> int:
    """Resolve per-row interactive turn budget, honoring explicit row/verifier `max_turns`.

    Short multimodal refinement loops (`visual_loop`, `comp_loop`, e.g. Wave 25 pose/SVG)
    default to at most 6 turns unless the row explicitly requests more, preventing 24-turn
    repo budgets from burning 96 renders on a single pose task.
    """
    verifier = row.get("verifier") if isinstance(row.get("verifier"), dict) else {}
    raw = verifier.get("max_turns") if isinstance(verifier, dict) else None
    if raw is None:
        raw = row.get("max_turns")
    try:
        req = int(raw) if raw is not None else 0
    except (TypeError, ValueError):
        req = 0
    base = int(default_max_turns)
    if env_kind in _SHORT_LOOP_ENV_KINDS:
        base = min(base, 6)
    cap = max(32, int(default_max_turns)) if hard_cap is None else int(hard_cap)
    return min(cap, max(base, req))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _prune_jsonl_after_step(path: Path, max_step: int) -> int:
    """Atomically drop JSONL entries with ``step > max_step`` (or all entries if ``max_step <= 0``).

    Prevents orphaned rollouts/metrics from an interrupted uncommitted attempt beyond the
    last saved checkpoint from polluting the corpus on ``--resume``.
    """
    if not path.is_file():
        return 0
    kept: list[str] = []
    dropped = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if max_step <= 0:
            dropped += 1
            continue
        try:
            obj = json.loads(line)
            rec_step = int(obj.get("step", 0))
        except Exception:
            kept.append(line)
            continue
        if rec_step <= max_step:
            kept.append(line)
        else:
            dropped += 1
    if dropped > 0:
        tmp = path.with_suffix(path.suffix + f".prune.{os.getpid()}")
        tmp.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
        os.replace(tmp, path)
    return dropped


def _serialize_rng_state(rng: np.random.Generator) -> dict[str, Any]:
    return copy.deepcopy(rng.bit_generator.state)


def _restore_rng_state(rng: np.random.Generator, saved_state: Any) -> bool:
    if not isinstance(saved_state, dict) or not saved_state.get("bit_generator"):
        return False
    try:
        rng.bit_generator.state = copy.deepcopy(saved_state)
        return True
    except Exception:
        return False


def _is_clean_replay_row(row: dict[str, Any]) -> bool:
    """Reject replay rows that failed, truncated, contain empty tool-turn content, or synthetic/looping thinking stubs."""
    from tinker_js.likelihood_opsd_rl import detect_repetition_loop

    if row.get("passed") is False:
        return False
    if row.get("truncated") is True or row.get("loop_detected") is True:
        return False
    for msg in row.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "assistant":
            if isinstance(content, list) and len(content) == 0:
                return False
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "thinking":
                        th = str(part.get("thinking") or "").strip()
                        if th.startswith("We need") or "Mental kernel verified" in th:
                            return False
                        if detect_repetition_loop(th)["is_loop"]:
                            return False
        elif role == "tool" and isinstance(content, list) and len(content) == 0:
            return False
    return True


def resolve_reference_checkpoint_spec(
    reference_checkpoint: str | None,
    initial_checkpoint: str | None,
    gate_sampler_checkpoint: str | None = None,
) -> tuple[str, str | None]:
    """Resolve KL reference policy mode (`'base'`, `'model_path'`, or `'initial_weights'`).

    Supports `"initial"` (and `None` when a starting checkpoint is configured) so specialists
    anchor KL to their own starting checkpoint (e.g. Tier 3C Champion) rather than pulling
    weights backward toward untuned `"base"`.
    """
    ref = str(reference_checkpoint).strip() if reference_checkpoint is not None else ""
    ref_lo = ref.lower()
    if ref_lo == "base":
        return "base", None
    if ref_lo in ("", "initial"):
        if gate_sampler_checkpoint and str(gate_sampler_checkpoint).strip():
            return "model_path", str(gate_sampler_checkpoint).strip()
        if initial_checkpoint and str(initial_checkpoint).strip():
            return "initial_weights", str(initial_checkpoint).strip()
        return "base", None
    return "model_path", ref


def apply_seen_task_ledger_filters(
    *,
    bridge_pool: list[dict[str, Any]],
    single_pool: list[dict[str, Any]],
    vloop_pool: list[dict[str, Any]],
    likelihood_rl_pool: list[dict[str, Any]],
    replay_pool: list[dict[str, Any]],
    ledger: dict[str, Any] | None,
    strict_single_epoch_rl: bool = False,
    max_replay_task_exposures: int = 0,
    verbose: bool = True,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Apply strict single-epoch RL exclusion & replay/LL exposure capping against `ledger`.

    Backward-compatible no-op when `ledger is None` or both enforcement flags are disabled.
    """
    from tinker_js.seen_task_ledger import (
        filter_replay_or_ll_by_cap,
        filter_strict_single_epoch_rl,
    )

    stats: dict[str, Any] = {
        "strict_single_epoch_rl": bool(strict_single_epoch_rl),
        "max_replay_task_exposures": int(max_replay_task_exposures),
        "streams": {},
    }
    if ledger is None:
        return bridge_pool, single_pool, vloop_pool, likelihood_rl_pool, replay_pool, stats

    out_bridge = bridge_pool
    out_single = single_pool
    out_vloop = vloop_pool
    out_ll = likelihood_rl_pool
    out_replay = replay_pool

    if strict_single_epoch_rl:
        out_bridge, st_b = filter_strict_single_epoch_rl(bridge_pool, ledger, max_prior_rl_exposures=0)
        out_single, st_s = filter_strict_single_epoch_rl(single_pool, ledger, max_prior_rl_exposures=0)
        out_vloop, st_v = filter_strict_single_epoch_rl(vloop_pool, ledger, max_prior_rl_exposures=0)
        for s_name, st_d in (("bridge", st_b), ("single", st_s), ("vloop", st_v)):
            stats["streams"][s_name] = st_d
            if verbose and st_d["total_unique"] > 0:
                print(
                    f"[single-epoch] excluded {st_d['excluded_unique']}/{st_d['total_unique']} "
                    f"previously trained RL tasks from {s_name} "
                    f"(rows {st_d['excluded_rows']}/{st_d['total_rows']})",
                    flush=True,
                )

    if int(max_replay_task_exposures) > 0:
        cap = int(max_replay_task_exposures)
        out_ll, st_ll = filter_replay_or_ll_by_cap(likelihood_rl_pool, ledger, max_exposures=cap)
        out_replay, st_rep = filter_replay_or_ll_by_cap(replay_pool, ledger, max_exposures=cap)
        for s_name, st_d in (("likelihood_rl", st_ll), ("replay", st_rep)):
            stats["streams"][s_name] = st_d
            if verbose and st_d["total_unique"] > 0:
                print(
                    f"[replay-cap] excluded {st_d['excluded_unique']}/{st_d['total_unique']} "
                    f"capped tasks (max_exposures={cap}) from {s_name} "
                    f"(rows {st_d['excluded_rows']}/{st_d['total_rows']})",
                    flush=True,
                )

    return out_bridge, out_single, out_vloop, out_ll, out_replay, stats


_EXTRA_ALLOWED_CONFIG_KEYS = frozenset({
    "operator_course_specialist",
    "operator_course_exclude_paths",
    "operator_course_max_rows_overrides",
    "grad_clip_norm",
})


def validate_stage17b_config_keys(
    raw: dict[str, Any],
    *,
    config_path: Path | str | None = None,
) -> list[str]:
    """Validate top-level config JSON keys against `Stage17BRLConfig` and warn loudly on unknown keys."""
    valid_keys = {f.name for f in fields(Stage17BRLConfig)} | _EXTRA_ALLOWED_CONFIG_KEYS
    unknown = sorted(k for k in raw.keys() if k not in valid_keys)
    if unknown:
        src = f" in {config_path}" if config_path else ""
        print(
            f"[stage17b-rl] WARNING: unknown config key(s){src} not in Stage17BRLConfig (ignored): {unknown}",
            flush=True,
        )
    return unknown


def commit_step_to_seen_ledger(
    ledger: dict[str, Any] | None,
    *,
    ledger_path: Path | None,
    run_name: str,
    rl_rows_by_stream: dict[str, list[dict[str, Any]]] | None = None,
    ll_rows: list[dict[str, Any]] | None = None,
    replay_rows: list[dict[str, Any]] | None = None,
    write_mode: str = "in_place",
    delta_ledger: dict[str, Any] | None = None,
    delta_path: Path | None = None,
) -> dict[str, int]:
    """Commit a completed training step's RL/LL/replay exposures to `ledger` and persist atomically."""
    from tinker_js.seen_task_ledger import commit_step_to_seen_ledger as _commit_step

    return _commit_step(
        ledger,
        ledger_path=ledger_path,
        run_name=run_name,
        rl_rows_by_stream=rl_rows_by_stream,
        ll_rows=ll_rows,
        replay_rows=replay_rows,
        write_mode=write_mode,
        delta_ledger=delta_ledger,
        delta_path=delta_path,
    )


def run_stage17b_unified_rl(
    cfg: Stage17BRLConfig,
    *,
    dry_run: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    if cfg.seen_task_ledger_write_mode not in ("in_place", "delta"):
        raise ValueError(
            f"Invalid seen_task_ledger_write_mode={cfg.seen_task_ledger_write_mode!r}; expected 'in_place' or 'delta'"
        )
    raw_loop_penalty = max(0.0, float(cfg.loop_penalty)) * max(0.0, float(cfg.loop_penalty_scale))
    effective_loop_penalty = compute_effective_loop_penalty(
        cfg.loop_penalty,
        cfg.loop_penalty_scale,
        cfg.loop_penalty_cap,
    )
    if cfg.loop_penalty_cap > 0.0 and raw_loop_penalty > float(cfg.loop_penalty_cap) + 1e-9:
        print(
            f"[stage17b-rl] WARNING: effective_loop_penalty={effective_loop_penalty:.4f} "
            f"CLAMPED by loop_penalty_cap={cfg.loop_penalty_cap:.4f} "
            f"(requested loop_penalty={cfg.loop_penalty} * scale={cfg.loop_penalty_scale} = {raw_loop_penalty:.4f})",
            flush=True,
        )
    else:
        print(
            f"[stage17b-rl] effective_loop_penalty={effective_loop_penalty:.4f} "
            f"(loop_penalty={cfg.loop_penalty}, scale={cfg.loop_penalty_scale}, cap={cfg.loop_penalty_cap})",
            flush=True,
        )

    gate_sampler_checkpoint: str | None = None
    if cfg.canary_gate and not dry_run:
        report_path = _REPO_ROOT / cfg.canary_gate
        training_checkpoint, sampler_checkpoint = require_passing_canary(
            report_path, model=cfg.model, initial_checkpoint=cfg.initial_checkpoint,
        )
        gate_sampler_checkpoint = sampler_checkpoint
        ref_is_initial = cfg.reference_checkpoint is None or str(cfg.reference_checkpoint).strip().lower() == "initial"
        cfg = replace(
            cfg,
            initial_checkpoint=training_checkpoint,
            reference_checkpoint=sampler_checkpoint if ref_is_initial else cfg.reference_checkpoint,
        )

    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(cfg.model)
    rname = model_info.get_recommended_renderer_name(cfg.model)
    renderer = get_renderer(rname, tokenizer)
    stop_seqs = renderer.get_stop_sequences()

    seen_ledger: dict[str, Any] | None = None
    seen_ledger_path: Path | None = None
    seen_ledger_startup_stats: dict[str, Any] | None = None
    if cfg.seen_task_ledger_path:
        from tinker_js.seen_task_ledger import load_ledger as _load_seen_ledger

        lp = Path(cfg.seen_task_ledger_path)
        if not lp.is_absolute():
            lp = _REPO_ROOT / lp
        seen_ledger_path = lp
        seen_ledger = _load_seen_ledger(seen_ledger_path)
        print(
            f"[stage17b-rl] loaded seen-task ledger {seen_ledger_path} "
            f"(tasks={len(seen_ledger.get('tasks') or {})}, "
            f"prompt_hashes={len(seen_ledger.get('prompt_hashes') or {})}, "
            f"strict_single_epoch_rl={cfg.strict_single_epoch_rl}, "
            f"max_replay_task_exposures={cfg.max_replay_task_exposures})",
            flush=True,
        )
    elif cfg.strict_single_epoch_rl or int(cfg.max_replay_task_exposures) > 0:
        from tinker_js.seen_task_ledger import empty_ledger as _empty_seen_ledger

        seen_ledger = _empty_seen_ledger()
        print(
            "[stage17b-rl] warning: strict_single_epoch_rl/max_replay_task_exposures enabled without "
            "seen_task_ledger_path; enforcing within-run in-memory ledger only",
            flush=True,
        )

    pre_filter_stats: dict[str, dict[str, Any]] = {}

    def _make_pre_downsample_filter(stream_key: str, *, mode: str) -> Any | None:
        if seen_ledger is None:
            return None
        if mode == "rl" and not cfg.strict_single_epoch_rl:
            return None
        if mode == "replay_ll" and int(cfg.max_replay_task_exposures) <= 0:
            return None
        from tinker_js.seen_task_ledger import _row_unique_key, get_row_exposures

        cap = int(cfg.max_replay_task_exposures)
        rec: dict[str, Any] = {
            "total_rows": 0,
            "kept_rows": 0,
            "excluded_rows": 0,
            "all_uniq": set(),
            "kept_uniq": set(),
            "excluded_uniq": set(),
        }
        pre_filter_stats[stream_key] = rec

        def _pred(r: dict[str, Any]) -> bool:
            idx = rec["total_rows"]
            rec["total_rows"] += 1
            uk = _row_unique_key(r, idx)
            rec["all_uniq"].add(uk)
            if mode == "rl":
                exp = get_row_exposures(r, seen_ledger, match_embedded_traj_id=True)
                excluded = exp["rl_exposures"] > 0
            else:
                exp = get_row_exposures(r, seen_ledger, match_embedded_traj_id=False)
                excluded = exp["total_replay_ll_exposures"] >= cap
            if excluded:
                rec["excluded_rows"] += 1
                rec["excluded_uniq"].add(uk)
                return False
            rec["kept_rows"] += 1
            rec["kept_uniq"].add(uk)
            return True

        return _pred

    raw_bridge_pool = load_weighted_sft_pool(
        list(cfg.bridge_sources), seed=13, row_filter=_make_pre_downsample_filter("bridge", mode="rl")
    )
    bridge_pool = [r for r in raw_bridge_pool if isinstance(r.get("task"), dict)]
    raw_single_pool = load_weighted_sft_pool(
        list(cfg.single_turn_sources), seed=17, row_filter=_make_pre_downsample_filter("single", mode="rl")
    )
    single_pool = [
        r for r in raw_single_pool
        if isinstance(r.get("verifier"), dict)
        or r.get("schema") in ("tinker-formal-repair/v1", "wave29b-active-inspection/v1")
        or r.get("track") in ("lean4-proof-repair", "dafny-verify-repair")
    ]
    raw_vloop_pool = load_weighted_sft_pool(
        list(cfg.visual_loop_sources), seed=23, row_filter=_make_pre_downsample_filter("vloop", mode="rl")
    )
    vloop_pool = [r for r in raw_vloop_pool if classify_interactive_env(r) is not None]
    encoder_sources = frozenset(cfg.downstream_encoder_sources)
    from tinker_multimodal import free_pseudo
    s2_free_rows = [
        r for r in vloop_pool
        if (r.get("frontier_s2_mode") or r.get("verifier", {}).get("frontier_s2_mode")) in (
            "codebase_to_free_pseudo",
            "description_to_pseudo_to_exec",
        )
    ]
    free_rows = [
        r for r in vloop_pool
        if r.get("verifier", {}).get("target_contract", {}).get("language") == free_pseudo.LANGUAGE
        and (r.get("frontier_s2_mode") or r.get("verifier", {}).get("frontier_s2_mode")) != "description_to_pseudo_to_exec"
    ]
    if any(r.get("_source_name") not in encoder_sources for r in free_rows):
        raise ValueError("free pseudocode rows require configured downstream encoder sources")
    def _downstream_identity(cp: str | None, model: str | None) -> str:
        return ("base:" + (model or cfg.model)) if cp == "base" else str(cp or "")
    has_s2_executors = bool(
        s2_free_rows and cfg.downstream_executor_checkpoint and cfg.downstream_anchor_checkpoint
    )
    if has_s2_executors:
        for cp_val, cp_label in (
            (cfg.downstream_executor_checkpoint, "downstream_executor_checkpoint"),
            (cfg.downstream_anchor_checkpoint, "downstream_anchor_checkpoint"),
        ):
            if cp_val != "base" and (not cp_val or not cp_val.startswith("tinker://") or "/sampler_weights/" not in cp_val):
                raise ValueError(f"{cp_label} must be 'base' or an explicit frozen /sampler_weights/ checkpoint")
        if _downstream_identity(cfg.downstream_anchor_checkpoint, cfg.downstream_anchor_model) == _downstream_identity(
            cfg.downstream_executor_checkpoint, cfg.downstream_executor_model
        ):
            raise ValueError("free pseudocode executor and anchor coincide")
    if encoder_sources:
        from tinker_multimodal.encoder_downstream import validate_encoder_row

        checkpoint = cfg.downstream_executor_checkpoint
        if checkpoint != "base" and (not checkpoint or not checkpoint.startswith("tinker://")
                                     or "/sampler_weights/" not in checkpoint):
            raise ValueError("Encoder downstream reward requires base or an explicit frozen sampling checkpoint")
        if not (0 < cfg.downstream_executor_max_tokens < cfg.max_ctx) or cfg.vloop_tasks_per_step <= 0:
            raise ValueError("Invalid downstream executor token or visual rollout budget")
        selected = [row for row in vloop_pool if row.get("_source_name") in encoder_sources]
        if {row["_source_name"] for row in selected} != encoder_sources:
            raise ValueError("Downstream encoder sources must identify existing visual-loop task pools")
        if free_rows:
            anchor = cfg.downstream_anchor_checkpoint
            if anchor != "base" and (not anchor or not anchor.startswith("tinker://") or "/sampler_weights/" not in anchor):
                raise ValueError("free pseudocode requires a second frozen executor")
            if _downstream_identity(anchor, cfg.downstream_anchor_model) == _downstream_identity(checkpoint, cfg.downstream_executor_model):
                raise ValueError("free pseudocode executor and anchor coincide")
            if not dry_run:
                from tinker_multimodal.round1_mastery import require_mastery
                require_mastery(cfg.round1_predictions, _downstream_identity(checkpoint, cfg.downstream_executor_model))
        for row in selected:
            if row["verifier"]["target_contract"]["language"] == free_pseudo.LANGUAGE:
                if row.get("split") != "train":
                    raise ValueError("free pseudocode optimizer requires train-only rows")
                free_pseudo.validate(row)
            else:
                validate_encoder_row(row)
    raw_likelihood_rl_pool = _expand_handover_pool(
        load_weighted_sft_pool(
            list(cfg.likelihood_rl_sources),
            seed=31,
            row_filter=_make_pre_downsample_filter("likelihood_rl", mode="replay_ll"),
        )
    )
    if cfg.filter_clean_replay and raw_likelihood_rl_pool:
        likelihood_rl_pool = [r for r in raw_likelihood_rl_pool if _is_clean_replay_row(r)]
    else:
        likelihood_rl_pool = raw_likelihood_rl_pool
    raw_replay_pool = _expand_handover_pool(
        load_weighted_sft_pool(
            list(cfg.replay_sources),
            seed=29,
            row_filter=_make_pre_downsample_filter("replay", mode="replay_ll"),
        )
    )
    if cfg.filter_clean_replay and raw_replay_pool:
        replay_pool = [r for r in raw_replay_pool if _is_clean_replay_row(r)]
    else:
        replay_pool = raw_replay_pool

    if seen_ledger is not None:
        seen_ledger_startup_stats = {
            "strict_single_epoch_rl": bool(cfg.strict_single_epoch_rl),
            "max_replay_task_exposures": int(cfg.max_replay_task_exposures),
            "pre_downsample": True,
            "streams": {},
        }
        for s_name, rec in pre_filter_stats.items():
            st_d = {
                "total_rows": int(rec["total_rows"]),
                "kept_rows": int(rec["kept_rows"]),
                "excluded_rows": int(rec["excluded_rows"]),
                "total_unique": len(rec["all_uniq"]),
                "kept_unique": len(rec["kept_uniq"]),
                "excluded_unique": len(rec["excluded_uniq"]),
            }
            seen_ledger_startup_stats["streams"][s_name] = st_d
            if st_d["total_unique"] > 0:
                if s_name in ("bridge", "single", "vloop"):
                    print(
                        f"[single-epoch] excluded {st_d['excluded_unique']}/{st_d['total_unique']} "
                        f"previously trained RL tasks from {s_name} before max_rows "
                        f"(rows {st_d['excluded_rows']}/{st_d['total_rows']})",
                        flush=True,
                    )
                else:
                    print(
                        f"[replay-cap] excluded {st_d['excluded_unique']}/{st_d['total_unique']} "
                        f"capped tasks (max_exposures={int(cfg.max_replay_task_exposures)}) from {s_name} "
                        f"before max_rows/handover (rows {st_d['excluded_rows']}/{st_d['total_rows']})",
                        flush=True,
                    )
        if cfg.strict_single_epoch_rl:
            from tinker_js.seen_task_ledger import _row_unique_key

            per_source_fresh: dict[str, dict[str, Any]] = {}
            for s_name, src_list, pool in (
                ("bridge", cfg.bridge_sources, bridge_pool),
                ("single", cfg.single_turn_sources, single_pool),
                ("vloop", cfg.visual_loop_sources, vloop_pool),
            ):
                for src in src_list:
                    if not isinstance(src, dict) or not src.get("path"):
                        continue
                    src_name = str(src.get("name") or Path(src["path"]).stem)
                    repeat_w = max(1, int(src.get("repeat", 1)))
                    src_rows = [r for r in pool if r.get("_source_name") == src_name]
                    fresh_unique = len({_row_unique_key(r, i) for i, r in enumerate(src_rows)})
                    src_key = f"{s_name}/{src_name}"
                    per_source_fresh[src_key] = {
                        "stream": s_name,
                        "source": src_name,
                        "repeat": repeat_w,
                        "fresh_unique": fresh_unique,
                        "weighted_rows": len(src_rows),
                    }
                    print(
                        f"[single-epoch] source={src_key}: fresh_unique={fresh_unique}, "
                        f"weighted_rows={len(src_rows)}, repeat={repeat_w}",
                        flush=True,
                    )
                    if repeat_w >= 20 and fresh_unique == 0:
                        print(
                            f"[stage17b-rl] WARNING: high-priority source {src_key} (repeat={repeat_w}) "
                            f"dropped to 0 fresh rows after strict_single_epoch_rl filtering!",
                            flush=True,
                        )
            if per_source_fresh:
                seen_ledger_startup_stats["per_source"] = per_source_fresh
    thinking_ids: tuple[int, int, int] | None = None
    if (
        (likelihood_rl_pool and cfg.likelihood_rl_tasks_per_step > 0)
        or (cfg.opsd_coef > 0.0 and cfg.failure_opsd_enabled)
        or cfg.state_note_tasks_per_step > 0
    ):
        from tinker_js.likelihood_opsd_rl import resolve_thinking_token_ids
        thinking_ids = resolve_thinking_token_ids(renderer, tokenizer)
    candidate_pool = tuple(SAFE_UNUSED_SPECIAL_IDS[25:42])
    if cfg.num_every_n_steps > 0:
        num_train, num_eval = build_num_datasets(
            set(cfg.num_tracks),
            num_train=36,
            num_eval=12,
            allow_fallback_images=dry_run,
            scaled=cfg.num_scaled_corpus,
        )
    else:
        num_train, num_eval = [], []

    if dry_run:
        # Verify Bridge task schema + multimodal RL Datum construction + visual-loop reset locally
        checked_bridge = 0
        for row in bridge_pool[:4]:
            assert isinstance(row.get("task"), dict), f"Bridge row missing 'task': {row.get('id')}"
            checked_bridge += 1
        checked_single = 0
        for row in single_pool[:4]:
            pmsgs = hydrate_multimodal_messages(row["messages"][:-1], repo_root=_REPO_ROOT, training=False)
            pmi = renderer.build_generation_prompt(pmsgs, effort=cfg.effort)
            d = build_multimodal_rl_datum(pmi, [10, 20, 30], [-0.5, -0.4, -0.3], 0.8, max_ctx=cfg.max_ctx)
            assert d is not None
            checked_single += 1
        checked_vloop = 0
        seen_env_kinds: set[str] = set()
        for row in vloop_pool:
            ek = classify_interactive_env(row)
            if ek in seen_env_kinds and checked_vloop >= 2:
                continue
            seen_env_kinds.add(ek)
            env_obj = create_interactive_env(row, max_turns=cfg.vloop_max_turns, obs_role="tool")
            env_ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
            with env_ctx as env:
                pmsgs = hydrate_multimodal_messages(env.messages, repo_root=_REPO_ROOT, training=False)
                pmi = renderer.build_generation_prompt(pmsgs, effort=cfg.effort)
                assert int(pmi.length) <= cfg.max_ctx
                checked_vloop += 1
            if checked_vloop >= 6:
                break
        checked_likelihood = 0
        if likelihood_rl_pool and thinking_ids is not None:
            from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row
            seen_lsrc: set[str] = set()
            for row in likelihood_rl_pool:
                sn = str(row.get("_source_name", ""))
                if sn in seen_lsrc and checked_likelihood >= 4:
                    continue
                turns = extract_turn_targets_from_row(
                    renderer, row, thinking_ids, effort=cfg.effort, max_ctx=cfg.max_ctx
                )
                if turns:
                    seen_lsrc.add(sn)
                    checked_likelihood += 1
                if checked_likelihood >= 6:
                    break
        checked_replay = 0
        for row in replay_pool[:2]:
            ds, ln = build_multimodal_sft_datums(
                renderer,
                TrainOnWhat.CUSTOMIZED,
                row,
                effort=cfg.effort,
                max_ctx=cfg.max_ctx,
                strip_short_synthetic_thinking_chars=cfg.strip_short_synthetic_thinking_chars,
                mask_thinking_tokens=cfg.mask_replay_thinking_tokens,
            )
            assert ds and ln <= cfg.max_ctx
            checked_replay += 1
        replay_pool_family_unique: dict[str, int] = {}
        if replay_pool:
            seen_rep_keys: set[str] = set()
            for row in replay_pool:
                tk = DifficultyWeightedSampler.row_task_key(row)
                if tk in seen_rep_keys:
                    continue
                seen_rep_keys.add(tk)
                fam = classify_training_family(row)
                replay_pool_family_unique[fam] = replay_pool_family_unique.get(fam, 0) + 1
        replay_sample_preview_families: dict[str, int] = {}
        if replay_pool and (cfg.replay_family_stratified or cfg.replay_source_max_frac > 0.0 or cfg.replay_family_quotas):
            _preview_rows, replay_sample_preview_families = sample_family_stratified_replay_batch(
                replay_pool,
                cfg.replay_batch_size,
                _make_step_rng(cfg, 1),
                family_quotas=cfg.replay_family_quotas,
                source_max_frac=cfg.replay_source_max_frac,
            )
        return {
            "mode": "dry_run",
            "bridge_pool": len(bridge_pool),
            "single_pool": len(single_pool),
            "vloop_pool": len(vloop_pool),
            "likelihood_rl_pool": len(likelihood_rl_pool),
            "replay_pool": len(replay_pool),
            "replay_pool_family_unique": dict(sorted(replay_pool_family_unique.items())),
            **({"replay_stratified_sample_preview": replay_sample_preview_families} if replay_sample_preview_families else {}),
            "num_train": len(num_train),
            "num_eval": len(num_eval),
            "checked_bridge": checked_bridge,
            "checked_single": checked_single,
            "checked_vloop": checked_vloop,
            "checked_likelihood": checked_likelihood,
            "checked_replay": checked_replay,
            "stage24_algo_upgrade": {
                "online_win_sft_enabled": bool(cfg.online_win_sft_enabled),
                "online_win_sft_lr": float(cfg.online_win_sft_lr),
                "online_win_sft_batch_size": int(cfg.online_win_sft_batch_size),
                "online_win_sft_min_score": float(cfg.online_win_sft_min_score),
                "replay_family_stratified": bool(cfg.replay_family_stratified),
                "replay_source_max_frac": float(cfg.replay_source_max_frac),
                "replay_family_quotas": dict(cfg.replay_family_quotas),
                "adaptive_kl_target": float(cfg.adaptive_kl_target),
                "adaptive_kl_min_scale": float(cfg.adaptive_kl_min_scale),
                "advantage_clip": float(cfg.advantage_clip),
                "rl_grad_clip_norm": float(cfg.rl_grad_clip_norm),
                "replay_grad_clip_norm": float(cfg.replay_grad_clip_norm),
            },
            **({"downstream_encoder_rows": len(selected)} if encoder_sources else {}),
            **(
                {
                    "seen_task_ledger": {
                        "ledger_path": str(seen_ledger_path) if seen_ledger_path is not None else None,
                        "startup_filter": seen_ledger_startup_stats,
                        "ledger_unique_tasks": len(seen_ledger.get("tasks") or {}),
                        "ledger_unique_prompt_hashes": len(seen_ledger.get("prompt_hashes") or {}),
                    }
                }
                if seen_ledger is not None
                else {}
            ),
            "shared_candidate_ids": cfg.shared_candidate_ids,
            "candidate_pool_size": len(candidate_pool),
            "seed": int(getattr(cfg, "seed", 1700)),
        }

    import tinker
    from tinker import types

    out_dir = Path(cfg.output_dir)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = out_dir / "state.json"
    metrics_file = out_dir / "metrics.jsonl"
    all_traj_file = out_dir / "rollout_trajectories.jsonl"
    distill_traj_file = out_dir / "distill_trajectories.jsonl"
    distill_img_dir = out_dir / "distill_images"
    seen_delta_path: Path | None = (
        out_dir / "seen_task_delta.json"
        if (seen_ledger is not None and cfg.seen_task_ledger_write_mode == "delta")
        else None
    )
    seen_delta_ledger: dict[str, Any] | None = None
    if seen_delta_path is not None:
        from tinker_js.seen_task_ledger import empty_ledger as _empty_delta_ledger, load_ledger as _load_delta_ledger

        seen_delta_ledger = _load_delta_ledger(seen_delta_path) if (resume and seen_delta_path.is_file()) else _empty_delta_ledger()
        print(
            f"[stage17b-rl] seen_task_ledger_write_mode=delta: writing incremental exposures to {seen_delta_path} "
            f"(leaving shared ledger {seen_ledger_path} untouched)",
            flush=True,
        )
    t0 = time.monotonic()

    start_step = 1
    completed_step = 0
    load_ckpt = cfg.initial_checkpoint
    resuming_same_run = False
    prev_rec_train: str | None = None
    prev_rec_sampler: str | None = None
    saved_rng_state: dict[str, Any] | None = None
    diff_sampler = (
        DifficultyWeightedSampler(
            track_balance_power=cfg.track_balance_power,
            antisat_ema_threshold=cfg.antisat_ema_threshold,
            antisat_cap_weight=cfg.antisat_cap_weight,
            weak_track_boost=cfg.weak_track_boost,
            weak_track_ema_threshold=cfg.weak_track_ema_threshold,
        )
        if cfg.difficulty_weighted_sampling
        else None
    )
    if (
        diff_sampler is not None
        and cfg.init_track_stats_from
        and not (resume and state_file.is_file())
    ):
        init_p = Path(cfg.init_track_stats_from)
        if not init_p.is_absolute():
            init_p = _REPO_ROOT / init_p
        if init_p.is_file():
            seeded_n = diff_sampler.load_track_stats_from_state(init_p)
            print(
                f"[stage17b-rl] seeded {seeded_n} track EMAs from {init_p} "
                f"(antisat>={cfg.antisat_ema_threshold}->{cfg.antisat_cap_weight}, "
                f"weak_boost={cfg.weak_track_boost}x<=EMA {cfg.weak_track_ema_threshold})",
                flush=True,
            )
    win_buffer = (
        OnlineVerifiedWinBuffer(
            min_score=cfg.online_win_sft_min_score,
            max_per_family=cfg.online_win_sft_max_buffer_per_family,
        )
        if cfg.online_win_sft_enabled
        else None
    )
    kl_controller = (
        AdaptiveKLController(
            target_kl=cfg.adaptive_kl_target,
            base_kl_coef=cfg.reference_kl_coef,
            min_lr_scale=cfg.adaptive_kl_min_scale,
            max_kl_coef_mult=cfg.adaptive_kl_max_coef_mult,
        )
        if float(cfg.adaptive_kl_target) > 0.0
        else None
    )
    pinned_source_digest = _pinned_source_digest(cfg)
    if resume and state_file.is_file():
        st = json.loads(state_file.read_text(encoding="utf-8"))
        if st.get("pinned_source_digest") != pinned_source_digest:
            raise ValueError("Recovery checkpoint and configured pinned course inputs differ")
        if cfg.canary_gate and st.get("initial_checkpoint") != cfg.initial_checkpoint:
            raise ValueError("Recovery state does not belong to the initial checkpoint approved by the canary")
        completed_step = int(st.get("completed_step", 0))
        start_step = completed_step + 1
        if st.get("recovery_training_checkpoint"):
            load_ckpt = str(st["recovery_training_checkpoint"])
            prev_rec_train = load_ckpt
            resuming_same_run = True
        if st.get("recovery_sampler_checkpoint"):
            prev_rec_sampler = str(st["recovery_sampler_checkpoint"])
        if diff_sampler is not None and isinstance(st.get("difficulty_sampler"), dict):
            diff_sampler.load_dict(st["difficulty_sampler"])
        if win_buffer is not None and isinstance(st.get("online_win_buffer"), dict):
            win_buffer.load_dict(st["online_win_buffer"])
        if kl_controller is not None and isinstance(st.get("adaptive_kl_controller"), dict):
            kl_controller.load_dict(st["adaptive_kl_controller"])
        if isinstance(st.get("rng_bit_generator_state"), dict):
            saved_rng_state = st["rng_bit_generator_state"]
        print(f"[stage17b-rl] resuming from step {start_step} via {load_ckpt} (restore_optimizer={resuming_same_run})", flush=True)

    if cfg.require_specialist_teachers and not _normalize_specialist_teacher_map(cfg.specialist_teacher_checkpoints):
        raise ValueError(
            "require_specialist_teachers=True but specialist_teacher_checkpoints is empty; "
            "populate trained specialist sampler URIs before running specialist consolidation."
        )

    # Prune any uncommitted rows written past `completed_step` from a prior interrupted attempt
    for jf in (metrics_file, all_traj_file, distill_traj_file):
        pruned = _prune_jsonl_after_step(jf, completed_step)
        if pruned > 0:
            print(
                f"[stage17b-rl] pruned {pruned} uncommitted rows (> step {completed_step}) from {jf.name}",
                flush=True,
            )

    sc = tinker.ServiceClient()
    aux_key = os.environ.get("TINKER_AUX_API_KEY", "").strip()
    aux_sc = tinker.ServiceClient(api_key=aux_key) if aux_key else None
    aux_offloaded_count = 0

    def _create_read_sampler(label: str, **kwargs: Any) -> Any:
        nonlocal aux_offloaded_count
        if aux_sc is not None:
            try:
                client = _await_rpc(aux_sc.create_sampling_client(**kwargs), cfg.rpc_timeout_s, f"aux {label}")
                aux_offloaded_count += 1
                return client
            except Exception as exc:
                print(
                    f"[stage17b-rl] aux account unavailable for {label} ({type(exc).__name__}); falling back to primary account",
                    flush=True,
                )
        return _await_rpc(sc.create_sampling_client(**kwargs), cfg.rpc_timeout_s, label)
    bridge: Any = None
    bridge_adapter: Any = None
    bridge_cfg: dict[str, Any] = {}
    tc: Any = None
    try:
        free_executor = None
        free_anchor = None
        if encoder_sources or has_s2_executors:
            from tinker_multimodal.encoder_downstream import ExecutorReply, evaluate_encoder

            def make_executor(executor_model, checkpoint):
                executor_renderer = renderer if executor_model == cfg.model else get_renderer(
                    model_info.get_recommended_renderer_name(executor_model), get_tokenizer(executor_model)
                )
                executor_stop = executor_renderer.get_stop_sequences()
                executor_options = ({"base_model": executor_model} if checkpoint == "base"
                                    else {"model_path": checkpoint})
                executor_client = _create_read_sampler("load frozen downstream executor", **executor_options)

                def sample(text: str) -> ExecutorReply:
                    prompt = executor_renderer.build_generation_prompt(
                        [{"role": "user", "content": text}], effort=cfg.downstream_executor_effort
                    )
                    prompt_tokens = int(prompt.length)
                    cap = cfg.downstream_executor_max_tokens
                    if prompt_tokens + cap > cfg.max_ctx:
                        return ExecutorReply("", prompt_tokens, status="context_limit")
                    try:
                        sampled = _await_rpc(executor_client.sample(
                            prompt=prompt, num_samples=1, sampling_params=types.SamplingParams(
                                max_tokens=cap, temperature=0.0, stop=executor_stop,
                            ),
                        ), cfg.rpc_timeout_s, "frozen downstream executor")
                        sequence = sampled.sequences[0]
                    except Exception:
                        return ExecutorReply("", prompt_tokens, status="unavailable")
                    tokens = list(sequence.tokens)
                    if str(sequence.stop_reason) in {"length", "max_tokens", "max_length"} or len(tokens) >= cap:
                        return ExecutorReply("", prompt_tokens, len(tokens), "truncated")
                    try:
                        parsed, _ = executor_renderer.parse_response(tokens)
                        _, visible = _extract_response_parts(parsed)
                    except (ValueError, KeyError, TypeError):
                        return ExecutorReply("", prompt_tokens, len(tokens), "invalid_response")
                    return ExecutorReply(visible, prompt_tokens, len(tokens))
                return sample

            executor_model = cfg.downstream_executor_model or cfg.model
            sample_executor = make_executor(executor_model, cfg.downstream_executor_checkpoint)
            if free_rows or has_s2_executors:
                anchor_model = cfg.downstream_anchor_model or cfg.model
                sample_anchor = make_executor(anchor_model, cfg.downstream_anchor_checkpoint)
                free_executor = (_downstream_identity(cfg.downstream_executor_checkpoint, executor_model), sample_executor)
                free_anchor = (_downstream_identity(cfg.downstream_anchor_checkpoint, anchor_model), sample_anchor)

        if load_ckpt:
            if resuming_same_run and hasattr(sc, "create_training_client_from_state_with_optimizer"):
                tc = sc.create_training_client_from_state_with_optimizer(load_ckpt).result()
            else:
                tc = sc.create_training_client_from_state(load_ckpt).result()
        else:
            tc = sc.create_lora_training_client(
                base_model=cfg.model, rank=32, seed=42, train_mlp=True, train_attn=True, train_unembed=True
            ).result()

        if bridge_pool and cfg.bridge_tasks_per_step > 0:
            from tinker_js.adapter import TinkerAdapter
            from tinker_js.runner import Bridge, load_config as load_bridge_config

            bridge = Bridge(_REPO_ROOT, timeout=cfg.bridge_timeout_seconds)
            bridge_overrides: dict[str, Any] = {
                "model": cfg.model,
                "effort": cfg.effort,
                "max_context_tokens": cfg.max_ctx,
                "max_tokens": cfg.bridge_max_tokens,
                "max_generated_tokens": cfg.bridge_max_generated_tokens,
                "max_turns": cfg.bridge_max_turns,
                "reactive_max_turns": cfg.bridge_reactive_max_turns,
                "temperature": cfg.temperature,
                "enable_handover_on_long_tasks": bool(cfg.auto_enable_handover_on_long_tasks),
                "enable_scratch_mem": bool(cfg.enable_scratch_memory),
                "recoverable_truncation_turns": int(cfg.bridge_recoverable_truncation_turns),
                "mid_rollout_loop_guard": bool(cfg.mid_rollout_loop_guard),
                "handover_long_task_min_prompt_tokens": int(cfg.handover_long_task_min_prompt_tokens),
            }
            if cfg.handover_pressure_tokens is not None and int(cfg.handover_pressure_tokens) > 0:
                bridge_overrides["handover_pressure_tokens"] = int(cfg.handover_pressure_tokens)
            bridge_cfg = load_bridge_config(overrides=bridge_overrides)
            bridge_adapter = TinkerAdapter(
                {
                    "model": cfg.model,
                    "effort": cfg.effort,
                    "max_context_tokens": cfg.max_ctx,
                    "max_tokens": cfg.bridge_max_tokens,
                    "temperature": cfg.temperature,
                },
                service_client=sc,
            )

        base_teacher_sampler: Any = None
        if cfg.opsd_coef > 0.0 and cfg.opsd_use_base_teacher:
            base_teacher_sampler = _create_read_sampler("base_teacher_sampler", base_model=cfg.model)

        specialist_teacher_samplers: dict[str, Any] = {}
        spec_pairs = _normalize_specialist_teacher_map(cfg.specialist_teacher_checkpoints)
        if cfg.opsd_coef > 0.0 and spec_pairs:
            uri_cache: dict[str, Any] = {}
            for pat, uri in spec_pairs:
                if uri not in uri_cache:
                    client = (
                        _create_read_sampler(f"specialist_teacher:{pat}", base_model=cfg.model)
                        if uri.lower() == "base"
                        else _create_read_sampler(f"specialist_teacher:{pat}", model_path=uri)
                    )
                    uri_cache[uri] = client
                specialist_teacher_samplers[pat] = uri_cache[uri]
            print(
                f"[stage17b-rl] specialist OPSD teachers active ({len(specialist_teacher_samplers)} routes, "
                f"{len(uri_cache)} unique checkpoints, aux_offloaded={aux_offloaded_count}): "
                f"{sorted(specialist_teacher_samplers.keys())}",
                flush=True,
            )

        reference_sampler: Any = None
        if cfg.reference_kl_coef > 0.0:
            ref_mode, ref_uri = resolve_reference_checkpoint_spec(
                cfg.reference_checkpoint,
                cfg.initial_checkpoint,
                gate_sampler_checkpoint=gate_sampler_checkpoint,
            )
            if ref_mode == "base":
                reference_sampler = _create_read_sampler("reference_sampler", base_model=cfg.model)
                ref_label = f"base:{cfg.model}"
            elif ref_mode == "model_path" and ref_uri:
                reference_sampler = _create_read_sampler("reference_sampler", model_path=ref_uri)
                ref_label = ref_uri
            elif ref_mode == "initial_weights" and ref_uri:
                if resuming_same_run:
                    # Prefer sibling sampler_weights/ (zero extra training clients + offloads to aux account!)
                    sibling_sampler_uri = (
                        ref_uri.replace("/weights/", "/sampler_weights/", 1)
                        if "/weights/" in ref_uri
                        else None
                    )
                    if sibling_sampler_uri:
                        try:
                            reference_sampler = _create_read_sampler(
                                "reference_sampler", model_path=sibling_sampler_uri
                            )
                            ref_label = f"initial_sampler:{sibling_sampler_uri}"
                        except Exception as exc:
                            print(
                                f"[stage17b-rl] sibling reference sampler unavailable ({exc}); "
                                "falling back to temporary training client",
                                flush=True,
                            )
                            reference_sampler = None
                    if reference_sampler is None:
                        # On resume, `tc` holds the latest recovery checkpoint; load true initial weights separately!
                        ref_tc = sc.create_training_client_from_state(ref_uri).result()
                        reference_sampler = ref_tc.save_weights_and_get_sampling_client().result()
                        if hasattr(ref_tc, "unload_model"):
                            try:
                                ref_tc.unload_model()
                            except Exception:
                                pass
                        ref_label = f"initial:{ref_uri}"
                else:
                    reference_sampler = tc.save_weights_and_get_sampling_client().result()
                    ref_label = f"initial:{ref_uri}"
            else:
                reference_sampler = sc.create_sampling_client(base_model=cfg.model)
                if hasattr(reference_sampler, "result"):
                    reference_sampler = reference_sampler.result()
                ref_label = f"base:{cfg.model}"
            print(
                f"[stage17b-rl] frozen reference KL active: coef={cfg.reference_kl_coef} "
                f"clip={cfg.reference_kl_clip} ref={ref_label}",
                flush=True,
            )

        num_train_pool = [(t,) for t in num_train]
        rng_seed = int(getattr(cfg, "seed", 1700))
        rng = _make_step_rng(cfg, start_step)
        if saved_rng_state is not None:
            if _restore_rng_state(rng, saved_rng_state):
                print(f"[stage17b-rl] restored exact sampling RNG state from step {completed_step}", flush=True)
        else:
            print(
                f"[stage17b-rl] initialized sampling RNG with seed={rng_seed} (start_step={start_step})",
                flush=True,
            )
        num_subtrack_ema: dict[str, float] = dict(DEFAULT_NUM_FOCUS_PRIORS)
        run_seen_rl_recorded = 0
        run_seen_ll_recorded = 0
        run_seen_replay_recorded = 0
        step_delta_ref_len = 2048.0

        # Shared-Adam Ghost-Step Guard: prevent huge residual Adam momentum ghost steps across
        # the 128K text unembedding rows when `num_lr` is orders of magnitude larger than `rl_lr`.
        effective_num_lr = float(cfg.num_lr)
        if (
            cfg.num_every_n_steps > 0
            and cfg.rl_steps > 0
            and effective_num_lr > 5.0 * max(float(cfg.rl_lr), 1e-9)
        ):
            if cfg.allow_mismatched_num_lr:
                print(
                    f"[stage17b-rl] WARNING: num_lr={effective_num_lr:.3e} > 5x rl_lr={cfg.rl_lr:.3e} "
                    f"with shared Adam state (overridden via allow_mismatched_num_lr=True).",
                    flush=True,
                )
            else:
                capped_num_lr = min(effective_num_lr, 2.0 * max(float(cfg.rl_lr), 1e-9))
                print(
                    f"[stage17b-rl] WARNING (Shared-Adam Ghost-Step Guard): num_lr={effective_num_lr:.3e} "
                    f"> 5x rl_lr={cfg.rl_lr:.3e} would trigger 100x-200x residual Adam momentum ghost steps "
                    f"across the 128K text unembedding rows! Capping effective num_lr to {capped_num_lr:.3e} "
                    f"(set allow_mismatched_num_lr=true to override).",
                    flush=True,
                )
                effective_num_lr = capped_num_lr

        for step in range(start_step, cfg.rl_steps + 1):
            st0 = time.monotonic()
            cos_mult = compute_lr_schedule_mult(
                step,
                cfg.rl_steps,
                warmup_fraction=cfg.lr_warmup_fraction,
                lr_min_mult=cfg.lr_min_mult,
            )
            active_kl_lr_scale = kl_controller.lr_scale if kl_controller is not None else 1.0
            active_ref_kl_coef = kl_controller.kl_coef if kl_controller is not None else float(cfg.reference_kl_coef)
            step_delta_norm = (
                max(1.0, float(step_delta_ref_len) ** float(cfg.datum_length_norm_power))
                if float(cfg.datum_length_norm_power) > 0.0
                else 1.0
            )
            step_rec: dict[str, Any] = {"step": step}
            if kl_controller is not None:
                step_rec["adaptive_kl_lr_scale"] = round(float(active_kl_lr_scale), 4)
                step_rec["adaptive_kl_coef"] = round(float(active_ref_kl_coef), 4)
            from collections import Counter
            from tinker_multilang.interaction_surface import GROUPS, observed_counts
            observed_interactions = Counter(dict.fromkeys(GROUPS, 0))
            downstream_metrics = Counter()

            # Refresh on-policy sampler weights every step (zero-storage ephemeral snapshot!)
            sampler = _await_rpc(
                tc.save_weights_and_get_sampling_client(),
                cfg.rpc_timeout_s,
                f"step {step} save_weights_and_get_sampling_client",
            )
            if bridge_adapter is not None:
                bridge_adapter.sampling_client = sampler
                bridge_adapter.sampling_revision = f"stage17b-step-{step}"

            rl_datums: list[Any] = []
            rl_datums_by_stream: dict[str, list[Any]] = {
                "bridge": [],
                "single": [],
                "vloop": [],
                "ll_opsd": [],
                "state_note": [],
            }
            step_datum_gen_lens: list[int] = []
            bridge_rewards: list[float] = []
            bridge_passes: list[bool] = []
            bridge_truncs = 0
            bridge_loops = 0
            single_rewards: list[float] = []
            single_passes: list[bool] = []
            single_truncs = 0
            single_loops = 0
            vloop_rewards: list[float] = []
            vloop_passes: list[bool] = []
            vloop_lifts: list[float] = []
            vloop_loops = 0
            ll_means: list[float] = []
            ll_term_cnt = 0
            ll_total_cnt = 0
            ll_loops = 0
            ll_opsd_active = 0
            ll_opsd_ratios: list[float] = []
            ll_think_toks: list[float] = []
            ll_anchor_cnt = 0
            ref_kl_means: list[float] = []
            fail_opsd_cnt = 0
            ho_used_cnt = 0
            ho_opsd_cnt = 0
            sn_valid_cnt = 0
            sn_total_cnt = 0
            sn_lls: list[float] = []
            sn_loops = 0
            sn_cont_datums = 0
            sn_cont_term_cnt = 0
            sn_cont_total_cnt = 0
            sn_cont_lls: list[float] = []
            specialist_opsd_hits: dict[str, int] = {}
            step_all_trajs: list[dict[str, Any]] = []
            step_distill_trajs: list[dict[str, Any]] = []
            step_rl_rows_by_stream: dict[str, list[dict[str, Any]]] = {}
            step_ll_rows: list[dict[str, Any]] = []
            step_replay_rows: list[dict[str, Any]] = []
            step_teacher_sampler = (
                base_teacher_sampler
                if (cfg.opsd_use_base_teacher and base_teacher_sampler is not None)
                else sampler
            )

            # Enforce within-run single-epoch / replay-cap filtering across steps when ledger is active
            active_bridge_pool = bridge_pool
            active_single_pool = single_pool
            active_vloop_pool = vloop_pool
            active_ll_pool = likelihood_rl_pool
            active_replay_pool = replay_pool
            if seen_ledger is not None and step > start_step:
                (
                    active_bridge_pool,
                    active_single_pool,
                    active_vloop_pool,
                    active_ll_pool,
                    active_replay_pool,
                    _step_filt_stats,
                ) = apply_seen_task_ledger_filters(
                    bridge_pool=bridge_pool,
                    single_pool=single_pool,
                    vloop_pool=vloop_pool,
                    likelihood_rl_pool=likelihood_rl_pool,
                    replay_pool=replay_pool,
                    ledger=seen_ledger,
                    strict_single_epoch_rl=bool(cfg.strict_single_epoch_rl),
                    max_replay_task_exposures=int(cfg.max_replay_task_exposures),
                    verbose=False,
                )

            # --- 0) Live 20-language + Formal + spec_to_exec Bridge GRPO rollouts ---
            if bridge is not None and bridge_adapter is not None and active_bridge_pool and cfg.bridge_tasks_per_step > 0:
                from tinker_js.runner import rollout as bridge_rollout
                from tinker_js.spec_to_exec import (
                    extract_spec_to_exec_prompt_prefix,
                    is_spec_to_exec_row,
                )

                b_rows = sample_paired_batch(
                    active_bridge_pool,
                    cfg.bridge_tasks_per_step,
                    rng,
                    diff_sampler=diff_sampler,
                )
                step_rl_rows_by_stream["bridge"] = list(b_rows)

                def _rollout_bridge_one(row: dict[str, Any], g_idx: int) -> tuple[list[dict[str, Any]], float, bool, bool, bool, dict[str, Any], list[float]]:
                    from tinker_js.likelihood_opsd_rl import detect_turn_repetition_loop
                    from tinker_js.seen_task_ledger import compute_prompt_hash as _compute_prompt_hash

                    task_obj = dict(row["task"])
                    override = extract_spec_to_exec_prompt_prefix(row) if is_spec_to_exec_row(row) else None
                    g_temp = _group_temperature(cfg.temperature, cfg.temperature_spread, g_idx, cfg.group_size)
                    rec = bridge_rollout(
                        bridge,
                        bridge_adapter,
                        task_obj,
                        bridge_cfg,
                        seed=int(rng_seed * 10 + step * 100 + g_idx * 7),
                        temperature=g_temp,
                        prompt_override=override,
                    )
                    grade = rec.get("grade") or {}
                    ok = bool(grade.get("success"))
                    raw_reason = str(grade.get("reason") or "")
                    gtok = int(rec.get("generated_tokens") or 0)
                    samples_out = list(rec.get("samples") or [])
                    fc, is_tr = normalize_bridge_failure_category(grade, samples_out)
                    def _bridge_sample_is_loop(s: dict[str, Any]) -> bool:
                        t_ids = list(s.get("token_ids") or [])
                        if not t_ids:
                            return False
                        try:
                            p_s, _ = renderer.parse_response(t_ids)
                            th_s, vis_s = _extract_response_parts(p_s)
                            has_tc = isinstance(p_s, dict) and bool(p_s.get("tool_calls"))
                            vis_eff = vis_s or ("<tool_call>{}</tool_call>" if has_tc else "")
                            return detect_turn_repetition_loop(
                                t_ids, th_s, vis_eff, truncated=bool(s.get("truncated"))
                            )
                        except Exception:
                            return detect_turn_repetition_loop(t_ids, "", "", truncated=bool(s.get("truncated")))

                    is_loop = bool(grade.get("loopAborted")) or any(_bridge_sample_is_loop(s) for s in samples_out)
                    rew = compute_bridge_reward(
                        success=ok,
                        gen_tokens=gtok,
                        max_generated_tokens=cfg.bridge_max_generated_tokens,
                        failure_category=fc,
                        matched_external=int(grade.get("matchedExternalCalls") or 0),
                        expected_external=int(grade.get("expectedExternalCalls") or 0),
                        truncation_penalty=cfg.truncation_penalty,
                        concise_bonus=max(0.12, cfg.concise_bonus),
                        concise_floor_frac=cfg.concise_floor_frac,
                        loop_detected=is_loop,
                        loop_penalty=effective_loop_penalty,
                    )
                    if ok and (not is_loop) and int(rec.get("handover_count") or 0) > 0 and cfg.handover_success_bonus > 0.0:
                        rew += float(cfg.handover_success_bonus)
                    elif (not ok) and (not is_loop) and (not is_tr) and rec.get("handover_events"):
                        # Dense continuation-quality reward for clean handover summaries even before full pass
                        try:
                            from tinker_js.adapter import score_handover_continuation
                            from tinker_js.runner import _extract_post_handover_gold

                            rem_g, _gpre = _extract_post_handover_gold(row)
                            last_ho = rec["handover_events"][-1]
                            comp_msgs = last_ho.get("compacted_messages")
                            if rem_g and isinstance(comp_msgs, list) and comp_msgs:
                                cont_s = score_handover_continuation(bridge_adapter, comp_msgs, rem_g)
                                cont_ll = cont_s.get("mean_logprob") if isinstance(cont_s, dict) else None
                                if cont_ll is not None and math.isfinite(float(cont_ll)):
                                    rew += 0.15 * float(np.clip(1.0 + float(cont_ll) / 6.0, 0.0, 1.0))
                        except Exception:
                            pass
                    if cfg.enable_scratch_memory and (not is_loop):
                        from tinker_js.scratch_memory import compute_scratch_reward_delta

                        b_sc_calls = int(grade.get("scratchCalls") or 0)
                        if b_sc_calls > 0:
                            is_large_bridge = (
                                int(rec.get("generated_tokens") or 0) >= 3000
                                or int(grade.get("expectedExternalCalls") or 0) >= 6
                                or int(rec.get("handover_count") or 0) > 0
                                or len(str(row.get("prompt") or "")) >= 6000
                            )
                            rew += compute_scratch_reward_delta(
                                passed=ok,
                                scratch_calls=b_sc_calls,
                                encourage_bonus=cfg.scratch_encourage_bonus,
                                cost_per_call=cfg.scratch_cost_per_call,
                                free_calls=cfg.scratch_free_calls,
                                large_task=is_large_bridge,
                            )
                    raw_fail_idx = rec.get("failing_sample_index")
                    fwt_turn_idx = (
                        max(0, min(int(raw_fail_idx), max(0, len(samples_out) - 1)))
                        if raw_fail_idx is not None
                        else max(0, len(samples_out) - 1)
                    )
                    b_traj_msgs = list(rec.get("messages") or [])
                    traj = {
                        "schema": "lm-exe-rl-trajectory/v1",
                        "step": step,
                        "source": "bridge",
                        "source_name": str(row.get("_source_name", "")),
                        "id": f"step{step:04d}_bridge_{row.get('id', 'task')}_g{g_idx}",
                        "task_id": str(row.get("id") or task_obj.get("id") or ""),
                        "raw_prompt_hash": _compute_prompt_hash(row),
                        "env_prompt_hash": _compute_prompt_hash({"messages": b_traj_msgs}),
                        "family": str(row.get("family") or task_obj.get("family") or ""),
                        "track": str(row.get("track") or ""),
                        "language": str(row.get("language") or task_obj.get("language") or ""),
                        "passed": ok,
                        "score": 1.0 if ok else 0.0,
                        "reward": round(float(rew), 5),
                        "generated_tokens": gtok,
                        "truncated": is_tr,
                        "loop_detected": is_loop,
                        "failure_category": fc,
                        "failure_reason": raw_reason,
                        "peer_mutations": int(grade.get("peerMutationCount", 0)),
                        "fwt_turn_idx": fwt_turn_idx,
                        "handover_count": int(rec.get("handover_count") or 0),
                        "handover_events": copy.deepcopy(list(rec.get("handover_events") or [])),
                        "messages": b_traj_msgs,
                    }
                    turn_deltas = compute_bridge_turn_deltas(
                        len(samples_out),
                        success=ok,
                        matched_external=int(grade.get("matchedExternalCalls") or 0),
                        expected_external=int(grade.get("expectedExternalCalls") or 0),
                        failure_category=fc,
                        failing_sample_index=(fwt_turn_idx if not ok else None),
                    )
                    return samples_out, rew, ok, is_tr, is_loop, traj, turn_deltas

                b_batch_raw: list[tuple[dict[str, Any], list[tuple[list[dict[str, Any]], float, bool, bool, bool, dict[str, Any], list[float]]]]] = []
                if b_rows:
                    b_eps_by_idx: dict[int, list[tuple[list[dict[str, Any]], float, bool, bool, bool, dict[str, Any], list[float]]]] = {
                        r_idx: [] for r_idx in range(len(b_rows))
                    }
                    b_workers = max(1, min(len(b_rows) * cfg.group_size, cfg.concurrency))
                    with ThreadPoolExecutor(max_workers=b_workers) as ex:
                        fut_map = {
                            ex.submit(_rollout_bridge_one, row, g): (r_idx, row)
                            for r_idx, row in enumerate(b_rows)
                            for g in range(cfg.group_size)
                        }
                        for fut in as_completed(fut_map):
                            r_idx, row = fut_map[fut]
                            try:
                                b_eps_by_idx[r_idx].append(fut.result())
                            except Exception as exc:
                                print(f"[stage17b-rl] bridge ep skip {row.get('id')}: {exc}", flush=True)
                    for r_idx, row in enumerate(b_rows):
                        b_eps = b_eps_by_idx[r_idx]
                        if b_eps:
                            b_batch_raw.append((row, b_eps))

                b_raw_advs = [
                    compute_group_advantages([e[1] for e in eps], advantage_clip=cfg.advantage_clip)
                    for _r, eps in b_batch_raw
                ]
                if cfg.clamp_fail_positive_adv:
                    b_raw_advs = [
                        clamp_ineligible_positive_advantages(
                            advs,
                            [bool(e[2] and not e[3] and not e[4]) for e in eps],
                            skip_all_fail=cfg.skip_all_fail_neg_groups,
                        )
                        for (_r, eps), advs in zip(b_batch_raw, b_raw_advs)
                    ]
                b_scaled_advs = scale_paired_counterfactual_advantages(
                    [(r, [e[2] for e in eps], advs) for (r, eps), advs in zip(b_batch_raw, b_raw_advs)],
                    bonus=cfg.paired_counterfactual_bonus,
                )
                if cfg.advantage_clip > 0.0:
                    b_scaled_advs = [clip_advantages(advs, cfg.advantage_clip) for advs in b_scaled_advs]
                for (row, b_eps), advs in zip(b_batch_raw, b_scaled_advs):
                    rews = [e[1] for e in b_eps]
                    if diff_sampler is not None and b_eps:
                        diff_sampler.update(row, [e[2] for e in b_eps], rews)
                    if cfg.dual_granularity_grpo:
                        clean_pass_b = [bool(e[2] and not e[3] and not e[4]) for e in b_eps]
                        base_turn_advs = compute_dual_granularity_turn_advantages(
                            rews,
                            [e[6] for e in b_eps],
                            step_weight=cfg.dg_step_weight,
                            clean_pass_flags=clean_pass_b,
                            advantage_clip=cfg.advantage_clip,
                        )
                        # Preserve post-normalization paired counterfactual boost on positive turns & clamp ineligible rollouts
                        if cfg.skip_all_fail_neg_groups and not any(clean_pass_b):
                            turn_advs_list = [[0.0 for _ in t_advs] for t_advs in base_turn_advs]
                        else:
                            turn_advs_list = []
                            for e_item, t_advs, a_raw, a_sc in zip(
                                b_eps,
                                base_turn_advs,
                                compute_group_advantages(rews, advantage_clip=cfg.advantage_clip),
                                advs,
                            ):
                                eligible_pos = bool(e_item[2] and not e_item[3] and not e_item[4])
                                adj_turns = []
                                for ta in t_advs:
                                    val = (ta * (a_sc / a_raw)) if (ta > 0.0 and a_raw > 1e-6) else ta
                                    if cfg.clamp_fail_positive_adv and (not eligible_pos) and val > 0.0:
                                        val = 0.0
                                    adj_turns.append(val)
                                turn_advs_list.append(clip_advantages(adj_turns, cfg.advantage_clip))
                    else:
                        turn_advs_list = [
                            [adv / max(1.0, float(len(e[0])))] * len(e[0])
                            for e, adv in zip(b_eps, advs)
                        ]
                    for (samples, _raw_rew, ok, is_tr, is_loop, traj, _td), rew, adv, per_turn_advs in zip(
                        b_eps, rews, advs, turn_advs_list
                    ):
                        per_turn_advs = cap_failed_episode_negative_turns(
                            per_turn_advs,
                            passed=bool(ok and not is_loop),
                            max_neg_turns=cfg.max_neg_turns_per_failed_episode,
                            episode_adv=adv,
                            focus_turn_idx=int(traj.get("fwt_turn_idx", max(0, len(samples) - 1))),
                        )
                        traj["reward"] = round(float(rew), 5)
                        observed_interactions.update(observed_counts(traj.get("messages", []), traj.get("peer_mutations", 0)))
                        bridge_rewards.append(rew)
                        bridge_passes.append(ok)
                        if is_tr:
                            bridge_truncs += 1
                        if is_loop:
                            bridge_loops += 1
                        if (cfg.record_trajectories or cfg.online_win_sft_enabled) and traj.get("messages"):
                            traj["advantage"] = round(float(adv), 5)
                            if cfg.record_trajectories:
                                step_all_trajs.append(traj)
                            if ok and (not is_tr) and (not is_loop):
                                step_distill_trajs.append(traj)
                        if samples:
                            from tinker_js.likelihood_opsd_rl import (
                                combine_token_deltas,
                                compute_reference_kl_deltas,
                                score_failure_opsd_deltas,
                            )
                            from tinker_js.runner import _extract_post_handover_gold

                            ho_events_ep = list(traj.get("handover_events") or [])
                            if int(traj.get("handover_count") or 0) > 0:
                                ho_used_cnt += 1
                            ho_ev_by_idx = {
                                int(ev["sample_index"]): ev
                                for ev in ho_events_ep
                                if isinstance(ev, dict) and "sample_index" in ev
                            }
                            rem_gold_ho: list[Any] = []
                            gold_pre_trace_ho: str | None = None
                            if ho_ev_by_idx and cfg.handover_opsd_enabled and cfg.opsd_coef > 0.0 and (not ok) and (not is_tr) and (not is_loop):
                                try:
                                    rem_gold_ho, gold_pre_trace_ho = _extract_post_handover_gold(row)
                                except Exception:
                                    rem_gold_ho, gold_pre_trace_ho = [], None

                            for turn_idx_b, (s, t_adv) in enumerate(zip(samples, per_turn_advs)):
                                p_toks = list(s.get("prompt_tokens") or [])
                                g_toks = list(s.get("token_ids") or [])
                                g_lps = list(s.get("logprobs") or [])
                                if not (p_toks and g_toks and len(g_toks) == len(g_lps) and all(lp is not None for lp in g_lps)):
                                    continue
                                g_lps_f = [float(lp) for lp in g_lps]
                                pmi = types.ModelInput(chunks=[types.EncodedTextChunk(tokens=p_toks)])
                                fail_deltas: list[float] | None = None
                                # Privileged continuation-oracle OPSD on `context.handover` turns
                                if (
                                    turn_idx_b in ho_ev_by_idx
                                    and rem_gold_ho
                                    and cfg.handover_opsd_enabled
                                    and cfg.opsd_coef > 0.0
                                    and (not ok)
                                    and (not is_tr)
                                    and (not is_loop)
                                ):
                                    try:
                                        ev_h = ho_ev_by_idx[turn_idx_b]
                                        pre_m = list(ev_h.get("pre_handover_messages") or [])
                                        pre_pref = pre_m[:-1] if (pre_m and pre_m[-1].get("role") == "assistant") else pre_m
                                        if pre_pref:
                                            ho_cred = bridge_adapter.score_handover_opsd(
                                                s,
                                                pre_pref,
                                                rem_gold_ho,
                                                opsd_coef=cfg.opsd_coef,
                                                opsd_clip=cfg.opsd_clip,
                                                full_trace_text=gold_pre_trace_ho,
                                                opsd_center_deltas=cfg.opsd_center_deltas,
                                            )
                                            ho_d = ho_cred.get("opsd_token_deltas")
                                            if ho_d is not None and len(ho_d) == len(g_toks):
                                                fail_deltas = [float(x) for x in ho_d]
                                                ho_opsd_cnt += 1
                                    except Exception:
                                        pass
                                # Stage 16B multiturn failure OPSD localized onto the first wrong transition
                                # (never on loops; on non-looping truncations, score only the leading prefix!)
                                target_fwt_b = int(traj.get("fwt_turn_idx", len(samples) - 1))
                                allow_trunc_opsd_b = (not is_tr) or (int(cfg.truncation_opsd_prefix_tokens) > 0)
                                if (
                                    fail_deltas is None
                                    and (not ok)
                                    and allow_trunc_opsd_b
                                    and (not is_loop)
                                    and cfg.failure_opsd_enabled
                                    and cfg.opsd_coef > 0.0
                                    and thinking_ids is not None
                                    and turn_idx_b == target_fwt_b
                                ):
                                    try:
                                        pref_msgs = list(s.get("prefix_messages") or row.get("messages", [])[:-1])
                                        row_teacher, spec_key = resolve_specialist_teacher_sampler(
                                            row, specialist_teacher_samplers, step_teacher_sampler
                                        )
                                        b_group_all_fail = not any(ep[2] for ep in b_eps)
                                        eff_opsd_coef_b = cfg.opsd_coef * (1.35 if b_group_all_fail else 1.0)
                                        fd, _mr = score_failure_opsd_deltas(
                                            row_teacher,
                                            renderer,
                                            row,
                                            pref_msgs,
                                            g_toks,
                                            g_lps_f,
                                            thinking_ids,
                                            turn_msg_index=min(turn_idx_b, max(0, len(row.get("messages", [])) - 1)),
                                            effort=cfg.effort,
                                            max_ctx=cfg.max_ctx,
                                            opsd_coef=eff_opsd_coef_b,
                                            opsd_clip=cfg.opsd_clip,
                                            opsd_center_deltas=cfg.opsd_center_deltas,
                                            truncation_prefix_tokens=(
                                                int(cfg.truncation_opsd_prefix_tokens) if is_tr else 0
                                            ),
                                        )
                                        if fd is not None:
                                            fail_deltas = fd
                                            fail_opsd_cnt += 1
                                            if spec_key is not None:
                                                specialist_opsd_hits[spec_key] = specialist_opsd_hits.get(spec_key, 0) + 1
                                    except Exception:
                                        pass
                                if abs(t_adv) <= 1e-6 and fail_deltas is None:
                                    continue
                                kl_deltas: list[float] | None = None
                                if reference_sampler is not None and active_ref_kl_coef > 0.0:
                                    try:
                                        kd, mkl = compute_reference_kl_deltas(
                                            reference_sampler,
                                            pmi,
                                            g_toks,
                                            g_lps_f,
                                            kl_coef=active_ref_kl_coef,
                                            kl_clip=cfg.reference_kl_clip,
                                            max_ctx=cfg.max_ctx,
                                        )
                                        if kd is not None:
                                            kl_deltas = kd
                                            ref_kl_means.append(mkl)
                                    except Exception:
                                        pass
                                comb = combine_token_deltas(fail_deltas, kl_deltas, length=len(g_toks))
                                d = build_multimodal_rl_datum(
                                    pmi,
                                    g_toks,
                                    g_lps_f,
                                    t_adv,
                                    max_ctx=cfg.max_ctx,
                                    length_norm_power=cfg.datum_length_norm_power,
                                    token_advantage_deltas=comb,
                                    delta_norm=step_delta_norm,
                                )
                                if d is not None:
                                    rl_datums_by_stream["bridge"].append(d)
                                    step_datum_gen_lens.append(len(g_toks))

            # --- 1) Single-turn multimodal/3D/proof-repair GRPO rollouts ---
            if active_single_pool and cfg.single_tasks_per_step > 0:
                s_rows = sample_paired_batch(
                    active_single_pool,
                    cfg.single_tasks_per_step,
                    rng,
                    diff_sampler=diff_sampler,
                )
                step_rl_rows_by_stream["single_turn"] = list(s_rows)

                def _rollout_single_group(
                    row: dict[str, Any],
                ) -> tuple[Any, list[list[tuple[Any, list[int], list[float]]]], list[float], list[bool], list[float], list[tuple[str | None, str, int, bool, bool, dict[str, Any] | None]], int, int]:
                    from tinker_js.likelihood_opsd_rl import detect_turn_repetition_loop
                    from tinker_js.prompt_standards import enhance_messages_prompts
                    from tinker_js.state_note import build_state_note_distill_messages, run_state_note_rollout

                    raw_base_prompt_msgs = copy.deepcopy(list(row["messages"][:-1]))
                    pmsgs = hydrate_multimodal_messages(row["messages"][:-1], repo_root=_REPO_ROOT, training=False)
                    if cfg.enhance_prompts:
                        pmsgs = enhance_messages_prompts(
                            pmsgs, mode="core", allow_state_note=bool(cfg.single_allow_state_note)
                        )
                    pmi = renderer.build_generation_prompt(pmsgs, effort=cfg.effort)
                    avail = cfg.max_ctx - int(pmi.length) - 16
                    if avail < 512:
                        return pmi, [], [], [], [], [], 0, 0
                    v_kind = str((row.get("verifier") or {}).get("kind") or "")
                    req_max = max(cfg.max_tokens, 16384) if v_kind == "multifile_web_stateful" else cfg.max_tokens
                    step_max = min(req_max, avail)

                    rewards: list[float] = []
                    passes: list[bool] = []
                    scores: list[float] = []
                    parts_list: list[tuple[str | None, str, int, bool, bool, dict[str, Any] | None]] = []
                    seg_groups: list[list[tuple[Any, list[int], list[float]]]] = []
                    truncs = 0
                    loops = 0

                    if cfg.single_allow_state_note:
                        # End-to-end multi-segment rollout with optional <state_note> self-interrupt + group temp spread
                        for g_i in range(cfg.group_size):
                            g_temp = _group_temperature(cfg.temperature, cfg.temperature_spread, g_i, cfg.group_size)
                            sn_res = run_state_note_rollout(
                                sampler,
                                renderer,
                                pmsgs,
                                effort=cfg.effort,
                                max_tokens=step_max,
                                temperature=g_temp,
                                stop_seqs=stop_seqs,
                                max_segments=cfg.state_note_max_segments,
                                max_ctx=cfg.max_ctx,
                                prompt_mode="core",
                                non_final_segment_cap=min(6144, max(4096, int(cfg.state_note_max_tokens))),
                            )
                            segs = sn_res.get("segments") or []
                            if not segs:
                                continue
                            seg_tuples = [
                                (sg["prompt_mi"], list(sg["token_ids"]), list(sg["logprobs"]))
                                for sg in segs
                            ]
                            th = sn_res.get("final_thinking")
                            visible = str(sn_res.get("final_visible") or "")
                            tot_toks = int(sn_res.get("total_gen_tokens") or 0)
                            is_tr = bool(sn_res.get("truncated"))
                            is_lp = bool(sn_res.get("loop_detected"))
                            try:
                                ver = dispatch_unified_verifier(row, visible)
                                passed = bool(ver.get("passed"))
                                raw_sc = ver.get("score")
                                score = float(raw_sc) if raw_sc is not None else (1.0 if passed else 0.0)
                            except Exception:
                                passed, score = False, 0.0
                            if is_tr:
                                truncs += 1
                            if is_lp:
                                loops += 1
                            r = compute_single_turn_reward(
                                passed=passed,
                                score=score,
                                gen_tokens=tot_toks,
                                max_tokens=step_max * max(1, len(segs)),
                                truncation_penalty=cfg.truncation_penalty,
                                concise_bonus=cfg.concise_bonus,
                                concise_floor_frac=cfg.concise_floor_frac,
                                loop_detected=is_lp,
                                loop_penalty=effective_loop_penalty,
                            )
                            sn_meta = {
                                "distill_msgs": build_state_note_distill_messages(
                                    raw_base_prompt_msgs, sn_res, prompt_mode="core"
                                ),
                                "final_prompt_msgs": copy.deepcopy(list(sn_res.get("messages") or raw_base_prompt_msgs)),
                                "state_note_count": int(sn_res.get("state_note_count") or 0),
                                "budget_checkpoints": int(sn_res.get("budget_checkpoints") or 0),
                            }
                            seg_groups.append(seg_tuples)
                            rewards.append(r)
                            passes.append(passed)
                            scores.append(score)
                            parts_list.append((th, visible, tot_toks, is_tr, is_lp, sn_meta))
                    else:
                        if cfg.temperature_spread > 0.0 and cfg.group_size > 1:
                            seqs = []
                            for g_i in range(cfg.group_size):
                                g_temp = _group_temperature(cfg.temperature, cfg.temperature_spread, g_i, cfg.group_size)
                                out_i = _await_rpc(
                                    sampler.sample(
                                        prompt=pmi,
                                        num_samples=1,
                                        sampling_params=types.SamplingParams(
                                            max_tokens=step_max,
                                            temperature=g_temp,
                                            stop=stop_seqs,
                                        ),
                                    ),
                                    cfg.rpc_timeout_s,
                                    "single_sample",
                                )
                                seqs.extend(list(out_i.sequences))
                        else:
                            out = _await_rpc(
                                sampler.sample(
                                    prompt=pmi,
                                    num_samples=cfg.group_size,
                                    sampling_params=types.SamplingParams(
                                        max_tokens=step_max,
                                        temperature=cfg.temperature,
                                        stop=stop_seqs,
                                    ),
                                ),
                                cfg.rpc_timeout_s,
                                "single_sample_group",
                            )
                            seqs = list(out.sequences)
                        for seq in seqs:
                            toks = list(seq.tokens)
                            lps = list(seq.logprobs or [])
                            parsed, _ok = renderer.parse_response(toks)
                            th, visible = _extract_response_parts(parsed)
                            try:
                                ver = dispatch_unified_verifier(row, visible)
                                passed = bool(ver.get("passed"))
                                raw_sc = ver.get("score")
                                score = float(raw_sc) if raw_sc is not None else (1.0 if passed else 0.0)
                            except Exception:
                                passed, score = False, 0.0
                            is_tr = len(toks) >= step_max - 2
                            if is_tr:
                                truncs += 1
                            is_lp = detect_turn_repetition_loop(toks, th, visible, truncated=is_tr)
                            if is_lp:
                                loops += 1
                            r = compute_single_turn_reward(
                                passed=passed,
                                score=score,
                                gen_tokens=len(toks),
                                max_tokens=step_max,
                                truncation_penalty=cfg.truncation_penalty,
                                concise_bonus=cfg.concise_bonus,
                                concise_floor_frac=cfg.concise_floor_frac,
                                loop_detected=is_lp,
                                loop_penalty=effective_loop_penalty,
                            )
                            # Penalize hallucinated tool calls (e.g. `<tool_call>proc.exec`) on pure no-tool single-turn tasks
                            if (not passed) and not any(
                                isinstance(m, dict) and m.get("role") == "tool_declare" for m in pmsgs
                            ):
                                _has_tc_halluc = (
                                    (isinstance(parsed, dict) and bool(parsed.get("tool_calls")))
                                    or ("<tool_call>" in visible)
                                    or ('"proc.exec"' in visible)
                                )
                                if _has_tc_halluc:
                                    r -= 0.25
                            seg_groups.append([(pmi, toks, lps)])
                            rewards.append(r)
                            passes.append(passed)
                            scores.append(score)
                            parts_list.append((th, visible, len(toks), is_tr, is_lp, None))
                    return pmi, seg_groups, rewards, passes, scores, parts_list, truncs, loops

                s_batch_raw: list[tuple[dict[str, Any], Any, list[Any], list[float], list[bool], list[float], list[tuple[str | None, str, int, bool, bool, dict[str, Any] | None]], int, int]] = []
                with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as ex:
                    fut_map = {ex.submit(_rollout_single_group, r): r for r in s_rows}
                    for fut in as_completed(fut_map):
                        row_r = fut_map[fut]
                        try:
                            pmi, seqs, rews, ps, scs, parts_l, tr, lp_c = fut.result()
                            if seqs:
                                s_batch_raw.append((row_r, pmi, seqs, rews, ps, scs, parts_l, tr, lp_c))
                        except Exception as exc:
                            print(f"[stage17b-rl] single group skip: {exc}", flush=True)

                s_raw_advs = [
                    compute_group_advantages(rews, advantage_clip=cfg.advantage_clip)
                    for _r, _pmi, _seqs, rews, _ps, _scs, _pl, _tr, _lpc in s_batch_raw
                ]
                if cfg.clamp_fail_positive_adv:
                    s_raw_advs = [
                        clamp_ineligible_positive_advantages(
                            advs,
                            [bool(p and (not pl[3]) and (not pl[4])) for p, pl in zip(ps, parts_l)],
                            skip_all_fail=cfg.skip_all_fail_neg_groups,
                        )
                        for (_r, _pmi, _seqs, _rews, ps, _scs, parts_l, _tr, _lpc), advs in zip(s_batch_raw, s_raw_advs)
                    ]
                s_scaled_advs = scale_paired_counterfactual_advantages(
                    [
                        (r, ps, advs)
                        for (r, _pmi, _seqs, _rews, ps, _scs, _pl, _tr, _lpc), advs in zip(s_batch_raw, s_raw_advs)
                    ],
                    bonus=cfg.paired_counterfactual_bonus,
                )
                if cfg.advantage_clip > 0.0:
                    s_scaled_advs = [clip_advantages(advs, cfg.advantage_clip) for advs in s_scaled_advs]
                for (row_r, pmi, seqs, rews, ps, scs, parts_l, tr, lp_c), advs in zip(s_batch_raw, s_scaled_advs):
                    if diff_sampler is not None and ps:
                        diff_sampler.update(row_r, ps, rews)
                    base_prompt_msgs = copy.deepcopy(list(row_r["messages"][:-1]))
                    for g_idx, (seg_tuples, adv, r, passed, score, (th, visible, ntok, is_tr, is_lp, sn_meta)) in enumerate(
                        zip(seqs, advs, rews, ps, scs, parts_l)
                    ):
                        final_opsd_prompt_msgs = (
                            sn_meta["final_prompt_msgs"]
                            if isinstance(sn_meta, dict) and sn_meta.get("final_prompt_msgs")
                            else base_prompt_msgs
                        )
                        n_segs = max(1, len(seg_tuples))
                        seg_adv = adv / float(n_segs)
                        for seg_i, (seg_pmi, s_toks, lps) in enumerate(seg_tuples):
                            if lps and len(lps) == len(s_toks):
                                from tinker_js.likelihood_opsd_rl import (
                                    combine_token_deltas,
                                    compute_reference_kl_deltas,
                                    score_failure_opsd_deltas,
                                )

                                fail_deltas: list[float] | None = None
                                allow_trunc_opsd_s = (not is_tr) or (int(cfg.truncation_opsd_prefix_tokens) > 0)
                                if (
                                    seg_i == n_segs - 1
                                    and (not passed)
                                    and allow_trunc_opsd_s
                                    and (not is_lp)
                                    and cfg.failure_opsd_enabled
                                    and cfg.opsd_coef > 0.0
                                    and thinking_ids is not None
                                ):
                                    try:
                                        row_teacher_s, spec_key_s = resolve_specialist_teacher_sampler(
                                            row_r, specialist_teacher_samplers, step_teacher_sampler
                                        )
                                        fd, _mr = score_failure_opsd_deltas(
                                            row_teacher_s,
                                            renderer,
                                            row_r,
                                            final_opsd_prompt_msgs,
                                            s_toks,
                                            lps,
                                            thinking_ids,
                                            turn_msg_index=max(0, len(row_r.get("messages", [])) - 1),
                                            effort=cfg.effort,
                                            max_ctx=cfg.max_ctx,
                                            opsd_coef=cfg.opsd_coef,
                                            opsd_clip=cfg.opsd_clip,
                                            opsd_center_deltas=cfg.opsd_center_deltas,
                                            truncation_prefix_tokens=(
                                                int(cfg.truncation_opsd_prefix_tokens) if is_tr else 0
                                            ),
                                        )
                                        if fd is not None:
                                            fail_deltas = fd
                                            fail_opsd_cnt += 1
                                            if spec_key_s is not None:
                                                specialist_opsd_hits[spec_key_s] = specialist_opsd_hits.get(spec_key_s, 0) + 1
                                    except Exception:
                                        pass
                                if abs(seg_adv) > 1e-6 or fail_deltas is not None:
                                    kl_deltas: list[float] | None = None
                                    if reference_sampler is not None and active_ref_kl_coef > 0.0:
                                        try:
                                            kd, mkl = compute_reference_kl_deltas(
                                                reference_sampler,
                                                seg_pmi,
                                                s_toks,
                                                lps,
                                                kl_coef=active_ref_kl_coef,
                                                kl_clip=cfg.reference_kl_clip,
                                                max_ctx=cfg.max_ctx,
                                            )
                                            if kd is not None:
                                                kl_deltas = kd
                                                ref_kl_means.append(mkl)
                                        except Exception:
                                            pass
                                    comb = combine_token_deltas(fail_deltas, kl_deltas, length=len(s_toks))
                                    d = build_multimodal_rl_datum(
                                        seg_pmi,
                                        s_toks,
                                        lps,
                                        seg_adv,
                                        max_ctx=cfg.max_ctx,
                                        length_norm_power=cfg.datum_length_norm_power,
                                        token_advantage_deltas=comb,
                                        delta_norm=step_delta_norm,
                                    )
                                    if d is not None:
                                        rl_datums_by_stream["single"].append(d)
                                        step_datum_gen_lens.append(len(s_toks))
                        if cfg.record_trajectories or (cfg.online_win_sft_enabled and passed and (not is_tr) and (not is_lp)):
                            from tinker_js.seen_task_ledger import compute_prompt_hash as _compute_prompt_hash

                            if isinstance(sn_meta, dict) and sn_meta.get("distill_msgs"):
                                traj_msgs = sn_meta["distill_msgs"]
                            else:
                                traj_msgs = base_prompt_msgs + [_format_assistant_distill_message(th, visible)]
                            traj = {
                                "schema": "lm-exe-rl-trajectory/v1",
                                "step": step,
                                "source": "single_turn",
                                "source_name": str(row_r.get("_source_name", "")),
                                "id": f"step{step:04d}_single_{row_r.get('id', 'task')}_g{g_idx}",
                                "task_id": str(row_r.get("id") or ""),
                                "raw_prompt_hash": _compute_prompt_hash(row_r),
                                "env_prompt_hash": _compute_prompt_hash({"messages": traj_msgs}),
                                "family": str(row_r.get("family") or ""),
                                "track": str(row_r.get("track") or ""),
                                "passed": passed,
                                "score": round(float(score), 5),
                                "reward": round(float(r), 5),
                                "advantage": round(float(adv), 5),
                                "generated_tokens": ntok,
                                "truncated": is_tr,
                                "loop_detected": is_lp,
                                "state_note_count": int(sn_meta.get("state_note_count", 0)) if isinstance(sn_meta, dict) else 0,
                                "budget_checkpoints": int(sn_meta.get("budget_checkpoints", 0)) if isinstance(sn_meta, dict) else 0,
                                "messages": traj_msgs,
                            }
                            if cfg.record_trajectories:
                                step_all_trajs.append(traj)
                            if passed and (not is_tr) and (not is_lp):
                                step_distill_trajs.append(traj)
                    if (not any(ps)) and cfg.failure_anchor_weight > 0.0 and thinking_ids is not None:
                        # Gentle on-policy gold-target anchor on all-fail groups (uses student's cleanest thought + gold visible output)
                        try:
                            from tinker_js.likelihood_opsd_rl import (
                                _append_tokens_to_model_input,
                                extract_turn_targets_from_row,
                            )

                            turns_a = extract_turn_targets_from_row(
                                renderer, row_r, thinking_ids, effort=cfg.effort, max_ctx=cfg.max_ctx
                            )
                            if turns_a:
                                t_toks = list(turns_a[-1]["target_action_tokens"])
                                best_cand = None
                                cand_is_trunc_prefix = False
                                for seg_tuples, (th_c, _vis_c, _nt_c, tr_c, lp_c_i, _sn_m_c) in zip(seqs, parts_l):
                                    if (not tr_c) and (not lp_c_i) and th_c and seg_tuples:
                                        best_cand = (seg_tuples[-1][0], th_c)
                                        break
                                if best_cand is None and int(cfg.truncation_opsd_prefix_tokens) > 0:
                                    # All-truncated non-looping fallback: take a concise leading prefix of the
                                    # cleanest non-looping rollout's thought and anchor the gold visible answer
                                    # so the model learns to close `</think>` and emit within budget!
                                    for seg_tuples, (th_c, _vis_c, _nt_c, tr_c, lp_c_i, _sn_m_c) in zip(seqs, parts_l):
                                        if tr_c and (not lp_c_i) and th_c and seg_tuples:
                                            best_cand = (seg_tuples[-1][0], th_c)
                                            cand_is_trunc_prefix = True
                                            break
                                if t_toks and best_cand is not None:
                                    cand_pmi, cand_th = best_cand
                                    th_toks = list(renderer.tokenizer.encode(cand_th, add_special_tokens=False))
                                    if cand_is_trunc_prefix:
                                        prefix_cap = max(512, min(1280, int(cfg.truncation_opsd_prefix_tokens)))
                                        th_toks = th_toks[:prefix_cap]
                                    msg_m_id, ct_id, end_id = thinking_ids
                                    anchor_pmi = _append_tokens_to_model_input(
                                        cand_pmi, [msg_m_id, ct_id] + th_toks + [end_id]
                                    )
                                    if int(anchor_pmi.length) + len(t_toks) + 16 <= cfg.max_ctx:
                                        full_a_mi = _append_tokens_to_model_input(anchor_pmi, t_toks)
                                        try:
                                            lp_fut = sampler.compute_logprobs(
                                                full_a_mi, prompt_logprobs_last_n=len(t_toks)
                                            )
                                        except TypeError:
                                            lp_fut = sampler.compute_logprobs(full_a_mi)
                                        a_vals = _await_rpc(
                                            lp_fut,
                                            cfg.rpc_timeout_s,
                                            "single_anchor_lp",
                                        )
                                        if a_vals is not None and len(a_vals) >= len(t_toks):
                                            a_lps = [float(v) for v in a_vals[-len(t_toks) :] if v is not None]
                                            if len(a_lps) == len(t_toks):
                                                a_kl_deltas: list[float] | None = None
                                                if reference_sampler is not None and active_ref_kl_coef > 0.0:
                                                    try:
                                                        from tinker_js.likelihood_opsd_rl import compute_reference_kl_deltas

                                                        akd, amkl = compute_reference_kl_deltas(
                                                            reference_sampler,
                                                            anchor_pmi,
                                                            t_toks,
                                                            a_lps,
                                                            kl_coef=active_ref_kl_coef,
                                                            kl_clip=cfg.reference_kl_clip,
                                                            max_ctx=cfg.max_ctx,
                                                        )
                                                        if akd is not None:
                                                            a_kl_deltas = akd
                                                            ref_kl_means.append(amkl)
                                                    except Exception:
                                                        pass
                                                ad = build_multimodal_rl_datum(
                                                    anchor_pmi,
                                                    t_toks,
                                                    a_lps,
                                                    float(cfg.failure_anchor_weight),
                                                    max_ctx=cfg.max_ctx,
                                                    length_norm_power=cfg.datum_length_norm_power,
                                                    token_advantage_deltas=a_kl_deltas,
                                                    delta_norm=step_delta_norm,
                                                )
                                                if ad is not None:
                                                    rl_datums_by_stream["single"].append(ad)
                                                    step_datum_gen_lens.append(len(t_toks))
                        except Exception:
                            pass
                    single_rewards.extend(rews)
                    single_passes.extend(ps)
                    single_truncs += tr
                    single_loops += lp_c

            # --- 2) Live multi-turn interactive env GRPO rollouts (`multi_env.create_interactive_env`) ---
            if active_vloop_pool and cfg.vloop_tasks_per_step > 0:
                if diff_sampler is not None:
                    v_rows = diff_sampler.sample_rows(active_vloop_pool, cfg.vloop_tasks_per_step, rng)
                else:
                    v_idxs = rng.choice(len(active_vloop_pool), size=min(cfg.vloop_tasks_per_step, len(active_vloop_pool)), replace=False)
                    v_rows = [active_vloop_pool[int(i)] for i in v_idxs]
                step_rl_rows_by_stream["visual_loop"] = list(v_rows)

                def _rollout_vloop_episode(
                    row: dict[str, Any], g_idx: int
                ) -> tuple[list[tuple[Any, list[int], list[float]]], float, bool, bool, bool, float, dict[str, Any], bool, list[float]]:
                    from tinker_js.likelihood_opsd_rl import MidRolloutLoopGuard, detect_turn_repetition_loop

                    vloop_guard = MidRolloutLoopGuard() if cfg.mid_rollout_loop_guard else None

                    turns_data: list[tuple[Any, list[int], list[float]]] = []
                    turn_scores: list[float] = []
                    turn_truncs: list[bool] = []
                    t1_score = 0.0
                    final_score = 0.0
                    final_passed = False
                    submitted_final = False
                    any_trunc = False
                    any_loop = False
                    used_tool = False
                    total_gen_toks = 0
                    persisted_msgs: list[dict[str, Any]] = []
                    env_kind = classify_interactive_env(row)
                    composed = row.get("_source_name") in encoder_sources
                    downstream = {"status": "encoder_rejected", "cases": []} if composed else None
                    row_max_turns = _resolve_vloop_max_turns(row, cfg.vloop_max_turns, env_kind=env_kind)
                    with tempfile.TemporaryDirectory(prefix="st17b_vloop_") as td:
                        env_obj = create_interactive_env(
                            row,
                            artifact_dir=Path(td),
                            max_turns=row_max_turns,
                            repo_store=out_dir / "repo-artifacts",
                            obs_role="tool",
                            neural_executor=free_executor,
                            neural_anchor=free_anchor,
                        )
                        env_ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
                        with env_ctx as env:
                            free_form = (
                                row.get("verifier", {}).get("target_contract", {}).get("language") == free_pseudo.LANGUAGE
                                and (row.get("frontier_s2_mode") or row.get("verifier", {}).get("frontier_s2_mode")) != "description_to_pseudo_to_exec"
                            )
                            if free_form:
                                env.free_evaluator = free_pseudo.FreeEvaluator(row, free_executor, free_anchor,
                                                                               lambda text: len(tokenizer.encode(text)))
                            while not env.done:
                                base_vmsgs = (
                                    enhance_messages_prompts(
                                        env.messages,
                                        allow_scratch_memory=bool(cfg.enable_scratch_memory and env_kind == "large_repo_loop"),
                                    )
                                    if cfg.enhance_prompts
                                    else env.messages
                                )
                                hmsgs = hydrate_multimodal_messages(base_vmsgs, repo_root=_REPO_ROOT, training=False)
                                pmi = renderer.build_generation_prompt(hmsgs, effort=cfg.effort)
                                avail = cfg.max_ctx - int(pmi.length) - 16
                                if avail < min(768, cfg.max_tokens) and env_kind == "large_repo_loop" and env.compact_for_budget():
                                    continue
                                if avail < 512:
                                    any_trunc = True
                                    break
                                step_max_cap = (
                                    int(cfg.formal_loop_max_tokens)
                                    if (env_kind == "formal_loop" and int(cfg.formal_loop_max_tokens) > 0)
                                    else cfg.max_tokens
                                )
                                step_max = min(step_max_cap, avail)
                                out = _await_rpc(
                                    sampler.sample(
                                        prompt=pmi,
                                        num_samples=1,
                                        sampling_params=types.SamplingParams(
                                            max_tokens=step_max,
                                            temperature=_group_temperature(cfg.temperature, cfg.temperature_spread, g_idx, cfg.group_size),
                                            stop=stop_seqs,
                                        ),
                                    ),
                                    cfg.rpc_timeout_s,
                                    "vloop_sample",
                                )
                                seq = out.sequences[0]
                                toks = list(seq.tokens)
                                lps = list(seq.logprobs or [])
                                total_gen_toks += len(toks)
                                turn_tr = len(toks) >= step_max - 2
                                if turn_tr:
                                    any_trunc = True
                                parsed, _ok = renderer.parse_response(toks)
                                thinking, visible = _extract_response_parts(parsed)
                                turn_loop = detect_turn_repetition_loop(toks, thinking, visible, truncated=turn_tr)
                                if turn_loop:
                                    any_loop = True
                                if env_kind == "large_repo_loop":
                                    step_res = env.step(visible, thinking=thinking, truncated=turn_tr, loop_detected=turn_loop)
                                else:
                                    step_res = env.step(visible, thinking=thinking)
                                if bool(getattr(env, "loop_detected", False)) or bool((step_res.metrics or {}).get("loop_detected", False)):
                                    any_loop = True
                                if step_res.is_tool_call:
                                    used_tool = True
                                sc_here = float(
                                    (step_res.metrics or {}).get(
                                        "score",
                                        (step_res.tool_result or {}).get("score", step_res.reward),
                                    )
                                )
                                submitted_final = bool((step_res.metrics or {}).get("submitted_final", not bool(step_res.is_tool_call)))
                                final_passed = bool(step_res.passed) and submitted_final
                                if composed:
                                    sc_here = 0.0
                                    if free_form and submitted_final:
                                        if any_trunc or any_loop:
                                            final_passed = False
                                        elif step_res.metrics.get("reason") == "sampler_unavailable":
                                            downstream = {"status": "sampler_unavailable", "cases": []}
                                        else:
                                            downstream = {"status": step_res.metrics.get("reason", "encoder_rejected"),
                                                          "cases": step_res.metrics.get("cases", [])}
                                            sc_here = float(step_res.metrics["score"]) if final_passed else 0.0
                                    elif final_passed and not any_trunc and not any_loop:
                                        handle = (step_res.metrics or {}).get("artifact")
                                        if handle:
                                            downstream = evaluate_encoder(row, env.store, handle, sample_executor)
                                            sc_here = downstream["score"]
                                    final_passed = sc_here > 0.0
                                if step_res.turn == 1:
                                    t1_score = sc_here
                                final_score = sc_here
                                if lps:
                                    turns_data.append((pmi, toks, lps, copy.deepcopy(hmsgs), bool(turn_tr), bool(turn_loop)))
                                    turn_scores.append(sc_here)
                                    turn_truncs.append(turn_tr)
                                if vloop_guard is not None and not env.done:
                                    last_obs_msg = env.messages[-1] if env.messages else {}
                                    obs_raw = _extract_vloop_obs_raw(last_obs_msg)
                                    aborted, _abort_reason = vloop_guard.record_turn(
                                        action_sig=visible,
                                        obs_sig=obs_raw,
                                        turn_loop=turn_loop,
                                    )
                                    if aborted:
                                        any_loop = True
                                        final_passed = False
                                        break
                            is_bugres_row = is_multifile_bugres_row(row)
                            vloop_tool_turns = sum(1 for m in env.messages if m.get("role") == "tool")
                            keep_for_distill = (
                                submitted_final
                                and final_passed
                                and (not any_trunc)
                                and (not any_loop)
                                and ((not is_bugres_row) or vloop_tool_turns >= 2)
                            )
                            if cfg.record_trajectories or (cfg.online_win_sft_enabled and keep_for_distill):
                                if keep_for_distill:
                                    # Copy ephemeral `obs_*.png` diff images before `TemporaryDirectory` exits!
                                    persisted_msgs = persist_trajectory_messages(
                                        env.messages,
                                        image_dir=distill_img_dir,
                                        prefix=f"s{step:04d}_{row.get('id', 'vl')}_g{g_idx}",
                                    )
                                else:
                                    persisted_msgs = sanitize_ephemeral_image_paths(env.messages)
                    # Navigation and edit milestones shape individual turns. A transformation
                    # ending on a tool call has no submitted artifact to score for the episode.
                    if not submitted_final and row.get("verifier", {}).get("kind") in {
                        "repo_transform_cli",
                        "repo_transform_effects",
                        "numerical_opt_loop",
                    }:
                        final_score = 0.0
                    rew = compute_visual_loop_reward(
                        final_passed=final_passed,
                        final_score=final_score,
                        turn1_score=t1_score,
                        any_truncated=any_trunc,
                        used_tool=used_tool,
                        total_gen_tokens=total_gen_toks,
                        max_total_tokens=cfg.max_tokens * max(1, row_max_turns),
                        truncation_penalty=cfg.truncation_penalty,
                        direct_pass_bonus=0.0 if is_bugres_row else 0.05,
                        concise_bonus=0.0 if is_bugres_row else (0.6 * cfg.concise_bonus),
                        concise_floor_frac=cfg.concise_floor_frac,
                        loop_detected=any_loop,
                        loop_penalty=effective_loop_penalty,
                    )
                    rew += compute_bugres_grounded_read_delta(
                        is_bugres=is_bugres_row,
                        final_passed=final_passed,
                        tool_turns=vloop_tool_turns,
                        step_metrics=step_res.metrics if step_res is not None else None,
                    )
                    v_scratch_calls = int((step_res.metrics or {}).get("scratch_writes", 0) or 0) + int((step_res.metrics or {}).get("scratch_reads", 0) or 0)
                    if cfg.enable_scratch_memory and (not any_loop) and v_scratch_calls > 0:
                        from tinker_js.scratch_memory import compute_scratch_reward_delta

                        v_meta = row.get("verifier") or {}
                        is_large_vloop = (
                            total_gen_toks >= 3000
                            or len(v_meta.get("workspace_files") or {}) >= 5
                            or bool(v_meta.get("workspace_tar_gz"))
                            or bool(v_meta.get("streaming_config"))
                            or len(env.handover_events) > 0
                        )
                        rew += compute_scratch_reward_delta(
                            passed=final_passed,
                            scratch_calls=v_scratch_calls,
                            encourage_bonus=cfg.scratch_encourage_bonus,
                            cost_per_call=cfg.scratch_cost_per_call,
                            free_calls=cfg.scratch_free_calls,
                            large_task=is_large_vloop,
                        )
                    from tinker_js.seen_task_ledger import compute_prompt_hash as _compute_prompt_hash

                    lift = final_score - t1_score
                    traj = {
                        "schema": "lm-exe-rl-trajectory/v1",
                        "step": step,
                        "source": "visual_loop",
                        "env_kind": env_kind,
                        "source_name": str(row.get("_source_name", "")),
                        "id": f"step{step:04d}_vloop_{row.get('id', 'task')}_g{g_idx}",
                        "task_id": str(row.get("id") or ""),
                        "raw_prompt_hash": _compute_prompt_hash(row),
                        "env_prompt_hash": _compute_prompt_hash({"messages": persisted_msgs}),
                        "family": str(row.get("family") or ""),
                        "track": str(row.get("track") or ""),
                        "passed": final_passed,
                        "submitted_final": submitted_final,
                        "score": round(float(final_score), 5),
                        "turn1_score": round(float(t1_score), 5),
                        "lift": round(float(lift), 5),
                        "used_tool": used_tool,
                        "reward": round(float(rew), 5),
                        "generated_tokens": total_gen_toks,
                        "truncated": any_trunc,
                        "loop_detected": any_loop,
                        "messages": persisted_msgs,
                    }
                    if downstream is not None:
                        traj["encoder_downstream"] = downstream
                    if final_passed and step_res.metrics.get("artifact"):
                        traj["artifact"] = step_res.metrics["artifact"]
                        if "source_sha256" in step_res.metrics:
                            traj["source_sha256"] = step_res.metrics["source_sha256"]
                    if cfg.record_trajectories and env_kind == "large_repo_loop" and env.handover_events:
                        traj["handover_events"] = env.handover_events
                    turn_deltas = compute_env_turn_deltas(
                        turn_scores,
                        turn_truncs,
                        final_passed=final_passed,
                        submitted_final=submitted_final,
                    )
                    return turns_data, rew, final_passed, any_trunc, any_loop, lift, traj, keep_for_distill, turn_deltas

                vloop_attempted = 0
                vloop_skipped = 0
                vloop_last_err: Exception | None = None
                v_eps_by_idx: dict[
                    int,
                    list[tuple[list[tuple[Any, list[int], list[float]]], float, bool, bool, bool, float, dict[str, Any], bool, list[float]]],
                ] = {r_idx: [] for r_idx in range(len(v_rows))}
                if v_rows:
                    v_workers = max(1, min(len(v_rows) * cfg.group_size, cfg.concurrency))
                    with ThreadPoolExecutor(max_workers=v_workers) as ex:
                        fut_map = {
                            ex.submit(_rollout_vloop_episode, row, g): r_idx
                            for r_idx, row in enumerate(v_rows)
                            for g in range(cfg.group_size)
                        }
                        for fut in as_completed(fut_map):
                            r_idx = fut_map[fut]
                            vloop_attempted += 1
                            try:
                                v_eps_by_idx[r_idx].append(fut.result())
                            except Exception as exc:
                                vloop_skipped += 1
                                vloop_last_err = exc
                                print(f"[stage17b-rl] vloop ep skip: {exc}", flush=True)
                if vloop_attempted >= 4 and vloop_skipped > vloop_attempted * 0.5:
                    raise RuntimeError(
                        f"Aborting step {step}: systemic vloop pool failure "
                        f"({vloop_skipped}/{vloop_attempted} episodes raised; last={vloop_last_err!r})"
                    ) from vloop_last_err
                for r_idx, row in enumerate(v_rows):
                    ep_results = v_eps_by_idx[r_idx]
                    if not ep_results:
                        continue
                    scoped_encoder = row.get("_source_name") in encoder_sources
                    if scoped_encoder:
                        for episode in ep_results:
                            downstream = episode[6]["encoder_downstream"]
                            downstream_metrics[f"status_{downstream['status']}"] += 1
                            for case in downstream["cases"]:
                                for name, value in case.items():
                                    if isinstance(value, (bool, int)):
                                        downstream_metrics[name] += value
                                downstream_metrics["machine_cases"] += int("machine_matches_native" in case)
                                downstream_metrics["executor_cases"] += int("executor_matches_native" in case)
                                if "executor_status" in case:
                                    downstream_metrics[f"executor_status_{case['executor_status']}"] += 1
                        ep_results = [
                            episode for episode in ep_results
                            if episode[6]["encoder_downstream"]["status"] != "sampler_unavailable"
                        ]
                        if not ep_results:
                            continue
                    rews = [e[1] for e in ep_results]
                    if diff_sampler is not None and ep_results:
                        diff_sampler.update(row, [e[2] for e in ep_results], rews)
                    raw_advs = compute_group_advantages(rews, advantage_clip=cfg.advantage_clip)
                    eligible_pos_flags = [
                        bool(e[2] and (not e[3]) and (not e[4]))
                        for e in ep_results
                    ]
                    advs = (
                        clamp_ineligible_positive_advantages(
                            raw_advs,
                            eligible_pos_flags,
                            skip_all_fail=cfg.skip_all_fail_neg_groups,
                        )
                        if cfg.clamp_fail_positive_adv or scoped_encoder
                        else raw_advs
                    )
                    if cfg.dual_granularity_grpo:
                        base_turn_advs = compute_dual_granularity_turn_advantages(
                            rews,
                            [e[8] for e in ep_results],
                            step_weight=cfg.dg_step_weight,
                            clean_pass_flags=eligible_pos_flags,
                            advantage_clip=cfg.advantage_clip,
                        )
                        if cfg.skip_all_fail_neg_groups and not any(eligible_pos_flags):
                            turn_advs_list = [[0.0 for _ in t_advs] for t_advs in base_turn_advs]
                        elif cfg.clamp_fail_positive_adv or scoped_encoder:
                            turn_advs_list = [
                                [min(0.0, ta) if (not elig) else ta for ta in t_advs]
                                for t_advs, elig in zip(base_turn_advs, eligible_pos_flags)
                            ]
                        else:
                            turn_advs_list = base_turn_advs
                    else:
                        turn_advs_list = [
                            [adv / max(1.0, float(len(e[0])))] * len(e[0])
                            for e, adv in zip(ep_results, advs)
                        ]
                    for (turns_data, rew, fp, is_tr_v, is_lp_v, lift, traj, keep_distill, _td), adv, per_turn_advs in zip(
                        ep_results, advs, turn_advs_list
                    ):
                        per_turn_advs = cap_failed_episode_negative_turns(
                            per_turn_advs,
                            passed=bool(fp and not is_lp_v),
                            max_neg_turns=cfg.max_neg_turns_per_failed_episode,
                            episode_adv=adv,
                        )
                        observed_interactions.update(observed_counts(traj.get("messages", [])))
                        vloop_rewards.append(rew)
                        vloop_passes.append(fp)
                        vloop_lifts.append(lift)
                        if is_lp_v:
                            vloop_loops += 1
                        if (cfg.record_trajectories or cfg.online_win_sft_enabled) and traj.get("messages"):
                            traj["advantage"] = round(float(adv), 5)
                            if cfg.record_trajectories:
                                step_all_trajs.append(traj)
                            if keep_distill:
                                step_distill_trajs.append(traj)
                        for v_turn_i, ((pmi, toks, lps, v_prefix_msgs, turn_tr_v, turn_lp_v), t_adv) in enumerate(zip(turns_data, per_turn_advs)):
                            from tinker_js.likelihood_opsd_rl import (
                                combine_token_deltas,
                                compute_reference_kl_deltas,
                                score_failure_opsd_deltas,
                            )

                            v_fail_deltas: list[float] | None = None
                            allow_trunc_opsd_v = (not turn_tr_v) or (int(cfg.truncation_opsd_prefix_tokens) > 0)
                            if (
                                v_turn_i >= max(0, len(turns_data) - 2)
                                and (not fp)
                                and allow_trunc_opsd_v
                                and (not turn_lp_v)
                                and cfg.failure_opsd_enabled
                                and cfg.opsd_coef > 0.0
                                and thinking_ids is not None
                            ):
                                try:
                                    row_teacher_v, spec_key_v = resolve_specialist_teacher_sampler(
                                        row, specialist_teacher_samplers, step_teacher_sampler
                                    )
                                    v_group_all_fail = not any(e[2] for e in ep_results)
                                    eff_opsd_coef_v = cfg.opsd_coef * (1.35 if v_group_all_fail else 1.0)
                                    fd_v, _mr_v = score_failure_opsd_deltas(
                                        row_teacher_v,
                                        renderer,
                                        row,
                                        v_prefix_msgs,
                                        toks,
                                        lps,
                                        thinking_ids,
                                        turn_msg_index=max(0, len(row.get("messages", [])) - 1),
                                        effort=cfg.effort,
                                        max_ctx=cfg.max_ctx,
                                        opsd_coef=eff_opsd_coef_v,
                                        opsd_clip=cfg.opsd_clip,
                                        opsd_center_deltas=cfg.opsd_center_deltas,
                                        truncation_prefix_tokens=(
                                            int(cfg.truncation_opsd_prefix_tokens) if turn_tr_v else 0
                                        ),
                                    )
                                    if fd_v is not None:
                                        v_fail_deltas = fd_v
                                        fail_opsd_cnt += 1
                                        if spec_key_v is not None:
                                            specialist_opsd_hits[spec_key_v] = specialist_opsd_hits.get(spec_key_v, 0) + 1
                                except Exception:
                                    pass
                            if abs(t_adv) <= 1e-6 and v_fail_deltas is None:
                                continue
                            kl_deltas: list[float] | None = None
                            if reference_sampler is not None and active_ref_kl_coef > 0.0:
                                try:
                                    kd, mkl = compute_reference_kl_deltas(
                                        reference_sampler,
                                        pmi,
                                        toks,
                                        lps,
                                        kl_coef=active_ref_kl_coef,
                                        kl_clip=cfg.reference_kl_clip,
                                        max_ctx=cfg.max_ctx,
                                    )
                                    if kd is not None:
                                        kl_deltas = kd
                                        ref_kl_means.append(mkl)
                                except Exception:
                                    pass
                            v_comb = combine_token_deltas(v_fail_deltas, kl_deltas, length=len(toks))
                            d = build_multimodal_rl_datum(
                                pmi,
                                toks,
                                lps,
                                t_adv,
                                max_ctx=cfg.max_ctx,
                                length_norm_power=cfg.datum_length_norm_power,
                                token_advantage_deltas=v_comb,
                                delta_norm=step_delta_norm,
                            )
                            if d is not None:
                                rl_datums_by_stream["vloop"].append(d)
                                step_datum_gen_lens.append(len(toks))

            # --- 2d) Constrained Reasoning-Only Likelihood RL + Per-Turn Chain Splitting + EM Anchors + OPSD + Ref-KL ---
            if active_ll_pool and thinking_ids is not None and cfg.likelihood_rl_tasks_per_step > 0:
                from tinker_js.likelihood_opsd_rl import (
                    extract_turn_targets_from_row,
                    run_likelihood_opsd_turn_group,
                    select_turn_targets,
                )

                l_rows = sample_paired_batch(
                    active_ll_pool,
                    cfg.likelihood_rl_tasks_per_step,
                    rng,
                    diff_sampler=diff_sampler,
                )
                selected_turns: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for row in l_rows:
                    try:
                        turns = extract_turn_targets_from_row(
                            renderer,
                            row,
                            thinking_ids,
                            effort=cfg.effort,
                            max_ctx=cfg.max_ctx,
                        )
                    except Exception as exc:
                        print(f"[stage17b-rl] likelihood turn extract skip {row.get('id')}: {exc}", flush=True)
                        continue
                    if not turns:
                        continue
                    chosen = select_turn_targets(
                        turns,
                        max(1, int(cfg.likelihood_rl_max_turns_per_row)),
                        rng,
                        tool_turn_boost=cfg.tool_turn_boost,
                    )
                    for tt in chosen:
                        selected_turns.append((row, tt))

                if selected_turns:
                    def _run_ll_turn(item: tuple[dict[str, Any], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], str | None]:
                        row_i, tt_i = item
                        row_teacher_l, spec_key_l = resolve_specialist_teacher_sampler(
                            row_i, specialist_teacher_samplers, step_teacher_sampler
                        )
                        res_i = run_likelihood_opsd_turn_group(
                            sampler,
                            tt_i,
                            thinking_ids,
                            group_size=cfg.group_size,
                            max_thought_tokens=cfg.likelihood_rl_max_thought_tokens,
                            temperature=cfg.temperature,
                            temperature_spread=cfg.temperature_spread,
                            max_ctx=cfg.max_ctx,
                            std_floor=cfg.likelihood_rl_std_floor,
                            concise_bonus_nats=cfg.likelihood_rl_concise_nats,
                            relative_concise_bonus_nats=cfg.relative_concise_bonus_nats,
                            concise_floor_frac=cfg.concise_floor_frac,
                            compress_only_accurate_groups=cfg.compress_only_accurate_groups,
                            compression_ll_threshold=cfg.compression_ll_threshold,
                            target_anchor_weight=cfg.target_anchor_weight,
                            tool_turn_anchor_weight=cfg.tool_turn_anchor_weight,
                            opsd_coef=cfg.opsd_coef,
                            opsd_clip=cfg.opsd_clip,
                            opsd_ll_threshold=cfg.opsd_ll_threshold,
                            opsd_center_deltas=cfg.opsd_center_deltas,
                            teacher_sampler=row_teacher_l,
                            reference_sampler=reference_sampler,
                            reference_kl_coef=active_ref_kl_coef,
                            reference_kl_clip=cfg.reference_kl_clip,
                            anchor_kl_scale=cfg.ll_anchor_kl_scale,
                            datum_length_norm_power=cfg.datum_length_norm_power,
                            delta_norm=step_delta_norm,
                        )
                        return row_i, res_i, spec_key_l

                    with ThreadPoolExecutor(max_workers=min(len(selected_turns), cfg.concurrency)) as ex:
                        futs = [ex.submit(_run_ll_turn, item) for item in selected_turns]
                        for fut in as_completed(futs):
                            try:
                                row_i, res_i, spec_key_l = fut.result()
                            except Exception as exc:
                                print(f"[stage17b-rl] likelihood group skip: {exc}", flush=True)
                                continue
                            if res_i.get("skipped"):
                                continue
                            step_ll_rows.append(row_i)
                            rl_datums_by_stream["ll_opsd"].extend(res_i.get("datums", []))
                            if float(res_i.get("mean_think_tokens", 0.0)) > 0.0:
                                step_datum_gen_lens.append(int(round(float(res_i["mean_think_tokens"]))))
                            ll_term_cnt += int(res_i.get("terminated_count", 0))
                            ll_total_cnt += int(res_i.get("group_size", 0))
                            ll_loops += int(res_i.get("loop_count", 0))
                            ll_opsd_active += int(res_i.get("opsd_active", 0))
                            if spec_key_l is not None and int(res_i.get("opsd_active", 0)) > 0:
                                specialist_opsd_hits[spec_key_l] = specialist_opsd_hits.get(spec_key_l, 0) + int(
                                    res_i.get("opsd_active", 0)
                                )
                            ll_anchor_cnt += int(res_i.get("anchor_datums", 0))
                            if res_i.get("terminated_count", 0) > 0:
                                ll_means.append(float(res_i["mean_ll"]))
                            if res_i.get("opsd_active", 0) > 0:
                                ll_opsd_ratios.append(float(res_i["opsd_mean_log_ratio"]))
                            if res_i.get("ref_kl_mean", 0.0) != 0.0:
                                ref_kl_means.append(float(res_i["ref_kl_mean"]))
                            ll_think_toks.append(float(res_i.get("mean_think_tokens", 0.0)))
                            if diff_sampler is not None:
                                m_ll = float(res_i.get("mean_ll", -200.0))
                                diff_sampler.update(
                                    row_i,
                                    [m_ll >= -1.0],
                                    [max(0.0, 1.0 + m_ll / 10.0)],
                                )

            # --- 2B) Free-form Computational State Note Continuation-Scored OPSD ---
            if cfg.state_note_tasks_per_step > 0 and thinking_ids is not None:
                from tinker_js.state_note import run_state_note_opsd_group

                sn_from_ll = bool(active_ll_pool) and (
                    cfg.likelihood_rl_tasks_per_step > 0 or bool(cfg.state_note_use_ll_pool)
                )
                sn_pool = active_ll_pool if sn_from_ll else active_single_pool
                if sn_pool:
                    sn_rows = sample_paired_batch(
                        sn_pool,
                        cfg.state_note_tasks_per_step,
                        rng,
                        diff_sampler=diff_sampler,
                    )

                    sn_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in sn_rows]

                    def _run_sn_row(item_sn: tuple[dict[str, Any], int]) -> tuple[dict[str, Any], dict[str, Any]]:
                        row_sn, seed_sn = item_sn
                        row_t_sn, _sk_sn = resolve_specialist_teacher_sampler(
                            row_sn, specialist_teacher_samplers, step_teacher_sampler
                        )
                        sn_rng = np.random.default_rng(seed_sn)
                        res_sn_inner = run_state_note_opsd_group(
                            sampler,
                            row_t_sn,
                            renderer,
                            row_sn,
                            thinking_ids,
                            effort=cfg.effort,
                            group_size=cfg.group_size,
                            max_ctx=cfg.max_ctx,
                            max_note_tokens=cfg.state_note_max_tokens,
                            temperature=cfg.temperature,
                            temperature_spread=cfg.temperature_spread,
                            opsd_coef=cfg.opsd_coef,
                            opsd_clip=cfg.opsd_clip,
                            opsd_center_deltas=cfg.opsd_center_deltas,
                            reference_sampler=reference_sampler,
                            reference_kl_coef=active_ref_kl_coef,
                            reference_kl_clip=cfg.reference_kl_clip,
                            length_norm_power=cfg.datum_length_norm_power,
                            delta_norm=step_delta_norm,
                            clamp_fail_positive_adv=cfg.clamp_fail_positive_adv,
                            rng=sn_rng,
                            tool_turn_boost=cfg.tool_turn_boost,
                            train_continuation=cfg.state_note_train_continuation,
                            continuation_max_thought_tokens=cfg.state_note_continuation_max_tokens,
                            continuation_group_size=cfg.state_note_continuation_group_size,
                            continuation_target_anchor_weight=cfg.state_note_continuation_target_anchor_weight,
                            continuation_tool_turn_anchor_weight=cfg.state_note_continuation_tool_turn_anchor_weight,
                        )
                        return row_sn, res_sn_inner

                    with ThreadPoolExecutor(max_workers=min(len(sn_rows), cfg.concurrency)) as ex:
                        futs_sn = [ex.submit(_run_sn_row, pair) for pair in zip(sn_rows, sn_seeds)]
                        for fut_sn in as_completed(futs_sn):
                            try:
                                row_sn, res_sn = fut_sn.result()
                            except Exception as exc:
                                print(f"[stage17b-rl] state_note group skip: {exc}", flush=True)
                                continue
                            if res_sn.get("skipped"):
                                continue
                            if sn_from_ll:
                                step_ll_rows.append(row_sn)
                            else:
                                step_rl_rows_by_stream.setdefault("single_turn", []).append(row_sn)
                            rl_datums_by_stream["state_note"].extend(res_sn.get("datums", []))
                            sn_valid_cnt += int(res_sn.get("valid_count", 0))
                            sn_total_cnt += int(res_sn.get("group_size", 0))
                            sn_loops += int(res_sn.get("loop_count", 0))
                            sn_cont_datums += int(res_sn.get("cont_datums_count", 0))
                            sn_cont_term_cnt += int(res_sn.get("cont_terminated_count", 0))
                            sn_cont_total_cnt += int(res_sn.get("cont_group_size", 0))
                            if res_sn.get("cont_mean_ll") is not None:
                                sn_cont_lls.append(float(res_sn["cont_mean_ll"]))
                            if int(res_sn.get("valid_count", 0)) > 0:
                                sn_lls.append(float(res_sn.get("mean_cont_ll", -12.0)))
                            if float(res_sn.get("ref_kl_mean", 0.0)) != 0.0:
                                ref_kl_means.append(float(res_sn["ref_kl_mean"]))

            # Apply per-stream normalized gradient budget (no-op when `stream_grad_weights` is empty)
            rl_datums = apply_stream_grad_weights(rl_datums_by_stream, cfg.stream_grad_weights)
            if step_datum_gen_lens:
                step_delta_ref_len = 0.7 * float(step_delta_ref_len) + 0.3 * float(np.mean(step_datum_gen_lens))

            # Apply GRPO `importance_sampling` update FIRST, then persist trajectories so an
            # interrupted pre-optim attempt never leaves orphaned rows in the trajectory corpus!
            if rl_datums:
                fb_rl = _await_rpc(
                    tc.forward_backward(rl_datums, loss_fn="importance_sampling"),
                    cfg.rpc_timeout_s,
                    f"step {step} rl forward_backward ({len(rl_datums)} datums)",
                )
                _await_rpc(
                    tc.optim_step(
                        types.AdamParams(
                            learning_rate=cfg.rl_lr * cos_mult * active_kl_lr_scale,
                            grad_clip_norm=cfg.rl_grad_clip_norm,
                        )
                    ),
                    cfg.rpc_timeout_s,
                    f"step {step} rl optim_step",
                )
                step_rec["rl_datums"] = len(rl_datums)
                step_rec["rl_loss"] = round(float(fb_rl.metrics.get("loss:sum", 0.0)), 5)

            if step_distill_trajs:
                step_distill_trajs = [tr for tr in step_distill_trajs if _is_clean_distill_trajectory(tr)]

            if cfg.record_trajectories:
                if step_all_trajs:
                    with all_traj_file.open("a", encoding="utf-8") as af:
                        for tr in step_all_trajs:
                            if isinstance(tr, dict):
                                tr = {**tr, "step": step}
                            af.write(json.dumps(tr) + "\n")
                if step_distill_trajs:
                    with distill_traj_file.open("a", encoding="utf-8") as df:
                        for tr in step_distill_trajs:
                            if isinstance(tr, dict):
                                tr = {**tr, "step": step}
                            df.write(json.dumps(tr) + "\n")
                step_rec["traj_recorded"] = len(step_all_trajs)
                step_rec["distill_saved"] = len(step_distill_trajs)

            # --- 2C) Online Verified-Win Self-Distillation (ReST-EM / Filtered Best-of-N SFT Buffer) ---
            if win_buffer is not None:
                added_wins = win_buffer.add_many(step_distill_trajs, step=step)
                step_rec["online_win_added"] = added_wins
                step_rec["online_win_buffer_size"] = win_buffer.total_size()
                step_rec["online_win_buffer_families"] = win_buffer.family_counts()
                if (
                    cfg.online_win_sft_every_n_steps > 0
                    and step % cfg.online_win_sft_every_n_steps == 0
                    and win_buffer.total_size() > 0
                ):
                    win_batch = win_buffer.sample_stratified(cfg.online_win_sft_batch_size, rng)
                    win_datums, win_fam_counts = build_online_win_sft_datums(
                        renderer,
                        TrainOnWhat.CUSTOMIZED,
                        win_batch,
                        effort=cfg.effort,
                        max_ctx=cfg.max_ctx,
                        mask_thinking_tokens=cfg.online_win_sft_mask_thinking_tokens,
                    )
                    if win_datums:
                        eff_win_sft_lr = (
                            float(cfg.online_win_sft_lr)
                            if float(cfg.online_win_sft_lr) > 0.0
                            else min(float(cfg.replay_lr), float(cfg.rl_lr))
                        )
                        fb_win = _await_rpc(
                            tc.forward_backward(win_datums, loss_fn="cross_entropy"),
                            cfg.rpc_timeout_s,
                            f"step {step} online_win_sft forward_backward ({len(win_datums)} datums)",
                        )
                        _await_rpc(
                            tc.optim_step(
                                types.AdamParams(
                                    learning_rate=eff_win_sft_lr * cos_mult * active_kl_lr_scale,
                                    grad_clip_norm=cfg.rl_grad_clip_norm,
                                )
                            ),
                            cfg.rpc_timeout_s,
                            f"step {step} online_win_sft optim_step",
                        )
                        step_rec["online_win_sft_datums"] = len(win_datums)
                        step_rec["online_win_sft_families"] = win_fam_counts
                        step_rec["online_win_sft_loss"] = round(float(fb_win.metrics.get("loss:sum", 0.0)), 5)
            if bridge_rewards:
                step_rec["bridge_reward"] = round(float(np.mean(bridge_rewards)), 4)
                step_rec["bridge_pass"] = round(float(np.mean(bridge_passes)), 4)
                step_rec["bridge_truncs"] = bridge_truncs
            if single_rewards:
                step_rec["single_reward"] = round(float(np.mean(single_rewards)), 4)
                step_rec["single_pass"] = round(float(np.mean(single_passes)), 4)
                step_rec["single_truncs"] = single_truncs
            if vloop_rewards:
                step_rec["vloop_reward"] = round(float(np.mean(vloop_rewards)), 4)
                step_rec["vloop_pass"] = round(float(np.mean(vloop_passes)), 4)
                step_rec["vloop_lift"] = round(float(np.mean(vloop_lifts)), 4)
            if downstream_metrics:
                step_rec["encoder_downstream"] = dict(downstream_metrics)
            if ll_total_cnt > 0:
                step_rec["ll_mean"] = round(float(np.mean(ll_means)), 4) if ll_means else -200.0
                step_rec["ll_term"] = f"{ll_term_cnt}/{ll_total_cnt}"
                step_rec["ll_think_toks"] = round(float(np.mean(ll_think_toks)), 1) if ll_think_toks else 0.0
                step_rec["opsd_active"] = ll_opsd_active
                step_rec["ll_anchors"] = ll_anchor_cnt
                if ll_opsd_ratios:
                    step_rec["opsd_log_ratio"] = round(float(np.mean(ll_opsd_ratios)), 4)
            if fail_opsd_cnt > 0:
                step_rec["fail_opsd"] = fail_opsd_cnt
            if ho_used_cnt > 0 or ho_opsd_cnt > 0:
                step_rec["ho_used"] = ho_used_cnt
                step_rec["ho_opsd"] = ho_opsd_cnt
            if sn_total_cnt > 0:
                step_rec["sn_valid"] = f"{sn_valid_cnt}/{sn_total_cnt}"
                step_rec["sn_ll"] = round(float(np.mean(sn_lls)), 4) if sn_lls else -12.0
                if sn_cont_total_cnt > 0:
                    step_rec["sn_cont_term"] = f"{sn_cont_term_cnt}/{sn_cont_total_cnt}"
                    step_rec["sn_cont_datums"] = sn_cont_datums
                    if sn_cont_lls:
                        step_rec["sn_cont_ll"] = round(float(np.mean(sn_cont_lls)), 4)
            if specialist_opsd_hits:
                step_rec["specialist_opsd_hits"] = dict(sorted(specialist_opsd_hits.items()))
            if ref_kl_means:
                step_kl_mean = float(np.mean(ref_kl_means))
                step_rec["ref_kl"] = round(step_kl_mean, 4)
                if kl_controller is not None:
                    kl_upd = kl_controller.update(step_kl_mean)
                    step_rec["adaptive_kl_next_lr_scale"] = round(float(kl_upd["lr_scale"]), 4)
                    step_rec["adaptive_kl_next_coef"] = round(float(kl_upd["kl_coef"]), 4)
            step_rec["loop_count"] = bridge_loops + single_loops + vloop_loops + ll_loops + sn_loops

            # --- 3) Core execution & formal replay anchor (with optional Family-Stratified Replay Shield) ---
            if active_replay_pool and cfg.replay_every_n_steps > 0 and step % cfg.replay_every_n_steps == 0:
                if cfg.replay_family_stratified or cfg.replay_source_max_frac > 0.0 or cfg.replay_family_quotas:
                    r_batch, r_fam_counts = sample_family_stratified_replay_batch(
                        active_replay_pool,
                        cfg.replay_batch_size,
                        rng,
                        family_quotas=cfg.replay_family_quotas,
                        source_max_frac=cfg.replay_source_max_frac,
                    )
                    if r_fam_counts:
                        step_rec["replay_family_counts"] = r_fam_counts
                else:
                    r_batch = sample_unique_weighted_replay_batch(active_replay_pool, cfg.replay_batch_size, rng)
                r_datums: list[Any] = []
                r_used_rows: list[dict[str, Any]] = []
                for r_row in r_batch:
                    try:
                        ds, _ln = build_multimodal_sft_datums(
                            renderer,
                            TrainOnWhat.CUSTOMIZED,
                            r_row,
                            effort=cfg.effort,
                            max_ctx=cfg.max_ctx,
                            strip_short_synthetic_thinking_chars=cfg.strip_short_synthetic_thinking_chars,
                            mask_thinking_tokens=cfg.mask_replay_thinking_tokens,
                        )
                        if ds:
                            r_datums.extend(ds)
                            r_used_rows.append(r_row)
                    except Exception:
                        pass
                if r_datums:
                    fb_rep = _await_rpc(
                        tc.forward_backward(r_datums, loss_fn="cross_entropy"),
                        cfg.rpc_timeout_s,
                        f"step {step} replay forward_backward ({len(r_datums)} datums)",
                    )
                    _await_rpc(
                        tc.optim_step(
                            types.AdamParams(
                                learning_rate=cfg.replay_lr * cos_mult,
                                grad_clip_norm=cfg.replay_grad_clip_norm,
                            )
                        ),
                        cfg.rpc_timeout_s,
                        f"step {step} replay optim_step",
                    )
                    step_replay_rows.extend(r_used_rows)
                    step_rec["replay_loss"] = round(float(fb_rep.metrics.get("loss:sum", 0.0)), 5)

            # --- 4) Gentle shared-unused `tinker_num` refinement (failure-weighted subtrack-stratified, lazy datum prep!) ---
            if num_train_pool and cfg.num_every_n_steps > 0 and step % cfg.num_every_n_steps == 0:
                sub_wts = compute_num_subtrack_weights(num_subtrack_ema)
                sampled_tasks = [
                    item[0]
                    for item in sample_stratified_num_batch(
                        num_train_pool, cfg.num_batch_size, rng, subtrack_weights=sub_wts
                    )
                ]
                batch_items = [
                    (
                        t,
                        *prepare_num_task_datum(
                            renderer,
                            t,
                            candidate_pool,
                            shared_candidate_ids=cfg.shared_candidate_ids,
                            logit_scale=cfg.num_logit_scale,
                        ),
                    )
                    for t in sampled_tasks
                ]
                datums = [item[4] for item in batch_items]
                n_vals: list[float] = []
                n_norm_vals: list[float] = []
                n_sub_ratios: dict[str, list[float]] = {}

                def _num_loss_fn(_data: list[Any], logprobs_list: list[torch.Tensor]):
                    losses = []
                    for (task, _mi, pos, safe_spec, _d), lp in zip(batch_items, logprobs_list):
                        z = extract_multislot_log_odds(lp, pos, safe_spec)
                        lv, _m = compute_num_loss(z, task)
                        if torch.isfinite(lv):
                            with torch.no_grad():
                                lv0, _ = compute_num_loss(torch.zeros_like(z), task)
                            z0_scale = (
                                lv0.detach().clamp_min(1e-3)
                                if torch.isfinite(lv0)
                                else torch.tensor(1.0, device=lv.device, dtype=lv.dtype)
                            )
                            ratio_t = lv.clamp_min(0.0) / z0_scale
                            norm_l = torch.log1p(ratio_t)
                            losses.append(norm_l)
                            n_vals.append(float(lv.detach().item()))
                            n_norm_vals.append(float(norm_l.detach().item()))
                            n_sub_ratios.setdefault(num_task_track_name(task), []).append(float(ratio_t.detach().item()))
                    tot = torch.stack(losses).mean() if losses else torch.tensor(0.0, requires_grad=True)
                    return tot, {"num_loss": float(tot.detach().item())}

                _await_rpc(
                    tc.forward_backward_custom(datums, _num_loss_fn),
                    cfg.rpc_timeout_s,
                    f"step {step} num forward_backward_custom",
                )
                for sk_name, r_list in n_sub_ratios.items():
                    if r_list:
                        mean_r = float(sum(r_list) / len(r_list))
                        prev_r = num_subtrack_ema.get(sk_name, mean_r)
                        num_subtrack_ema[sk_name] = 0.65 * prev_r + 0.35 * mean_r
                _await_rpc(
                    tc.optim_step(
                        types.AdamParams(
                            learning_rate=effective_num_lr * cos_mult,
                            grad_clip_norm=cfg.num_grad_clip_norm,
                        )
                    ),
                    cfg.rpc_timeout_s,
                    f"step {step} num optim_step",
                )
                if n_norm_vals:
                    step_rec["num_loss"] = round(float(np.mean(n_norm_vals)), 5)
                if n_vals:
                    step_rec["num_loss_raw"] = round(float(np.mean(n_vals)), 5)

            if seen_ledger is not None:
                commit_stats = commit_step_to_seen_ledger(
                    seen_ledger,
                    ledger_path=seen_ledger_path,
                    run_name=out_dir.name,
                    rl_rows_by_stream=step_rl_rows_by_stream,
                    ll_rows=step_ll_rows,
                    replay_rows=step_replay_rows,
                    write_mode=cfg.seen_task_ledger_write_mode,
                    delta_ledger=seen_delta_ledger,
                    delta_path=seen_delta_path,
                )
                run_seen_rl_recorded += commit_stats["rl_recorded"]
                run_seen_ll_recorded += commit_stats["ll_recorded"]
                run_seen_replay_recorded += commit_stats["replay_recorded"]
                step_rec["seen_task_ledger"] = {
                    "strict_single_epoch_rl": bool(cfg.strict_single_epoch_rl),
                    "max_replay_task_exposures": int(cfg.max_replay_task_exposures),
                    "step_rl_recorded": commit_stats["rl_recorded"],
                    "step_ll_recorded": commit_stats["ll_recorded"],
                    "step_replay_recorded": commit_stats["replay_recorded"],
                    "ledger_unique_tasks": commit_stats["ledger_unique_tasks"],
                    "ledger_unique_prompt_hashes": commit_stats["ledger_unique_prompt_hashes"],
                }

            if diff_sampler is not None and diff_sampler.track_stats:
                step_rec["track_ema_pass"] = diff_sampler.summary()
            step_rec["interaction_surface"] = dict(observed_interactions)
            step_rec["elapsed_s"] = round(time.monotonic() - st0, 2)
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(step_rec) + "\n")
            print(
                f"[stage17b-rl] step {step:2d}/{cfg.rl_steps}: "
                f"b_pass={step_rec.get('bridge_pass', '-')} b_rew={step_rec.get('bridge_reward', '-')} "
                f"s_pass={step_rec.get('single_pass', '-')} s_rew={step_rec.get('single_reward', '-')} "
                f"trunc={step_rec.get('single_truncs', 0) + step_rec.get('bridge_truncs', 0)} "
                f"loops={step_rec.get('loop_count', 0)} "
                f"vl_pass={step_rec.get('vloop_pass', '-')} vl_lift={step_rec.get('vloop_lift', '-')} "
                f"ll={step_rec.get('ll_mean', '-')}({step_rec.get('ll_term', '-')}) "
                f"anc={step_rec.get('ll_anchors', 0)} opsd={step_rec.get('opsd_active', 0)}+{step_rec.get('fail_opsd', 0)} "
                f"kl={step_rec.get('ref_kl', '-')} "
                f"distill={step_rec.get('distill_saved', 0)}/{step_rec.get('traj_recorded', 0)} "
                f"datums={step_rec.get('rl_datums', 0)} t={step_rec['elapsed_s']}s",
                flush=True,
            )

            # Periodic recovery checkpoint + auto-prune previous recovery checkpoint
            if cfg.checkpoint_every > 0 and step < cfg.rl_steps and step % cfg.checkpoint_every == 0:
                rec_tr = _await_rpc(
                    tc.save_state(name=f"stage17b-rl-rec-{step:06d}"),
                    cfg.rpc_timeout_s,
                    f"step {step} save_state",
                )
                rec_sm = _await_rpc(
                    tc.save_weights_for_sampler(name=f"stage17b-rl-step-{step:06d}"),
                    cfg.rpc_timeout_s,
                    f"step {step} save_weights_for_sampler",
                )
                state_payload: dict[str, Any] = {
                    "completed_step": step,
                    "seed": rng_seed,
                    "pinned_source_digest": pinned_source_digest,
                    "initial_checkpoint": cfg.initial_checkpoint,
                    "recovery_training_checkpoint": rec_tr.path,
                    "recovery_sampler_checkpoint": rec_sm.path,
                    "rng_bit_generator_state": _serialize_rng_state(rng),
                }
                if diff_sampler is not None:
                    state_payload["difficulty_sampler"] = diff_sampler.to_dict()
                if win_buffer is not None:
                    state_payload["online_win_buffer"] = win_buffer.to_dict()
                if kl_controller is not None:
                    state_payload["adaptive_kl_controller"] = kl_controller.to_dict()
                _atomic_write_json(state_file, state_payload)
                if prev_rec_train and prev_rec_train != cfg.initial_checkpoint:
                    _safe_delete_remote_checkpoint(prev_rec_train)
                if (
                    prev_rec_sampler
                    and prev_rec_sampler != cfg.reference_checkpoint
                    and prev_rec_sampler != rec_sm.path
                ):
                    _safe_delete_remote_checkpoint(prev_rec_sampler)
                prev_rec_train = rec_tr.path
                prev_rec_sampler = rec_sm.path

            # Reclaim step-local rollouts, tokenized datums, and glibc malloc arenas every step
            # so long multi-step RL runs never grow RSS monotonically on shared hosts.
            import gc as _gc
            _gc.collect()
            try:
                import ctypes as _ctypes
                _ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass

        # Always save the compact sampler checkpoint BEFORE bulky 8.8 GiB training state so
        # a Tinker quota limit on `save_state` can never poison the client and lose the sampler!
        sampler_saved = _await_rpc(
            tc.save_weights_for_sampler(name=f"stage17b-rl-final-{cfg.rl_steps:06d}"),
            cfg.rpc_timeout_s,
            "final save_weights_for_sampler",
        )
        exported_weights_file: str | None = None
        if cfg.export_final_weights_file:
            import urllib.request as _urllib_req

            dst_w = Path(cfg.export_final_weights_file)
            dst_w.parent.mkdir(parents=True, exist_ok=True)
            tmp_w = dst_w.with_suffix(dst_w.suffix + ".tmp")
            rc_exp = tinker.RestClient()
            ext = _await_rpc(
                tc.save_weights_external(
                    name=f"tmp-export-final-{cfg.rl_steps:06d}", ttl_seconds=3600
                ),
                cfg.rpc_timeout_s,
                "final save_weights_external",
            )
            try:
                urls = _await_rpc(
                    rc_exp.get_external_weights_urls(ext.path),
                    cfg.rpc_timeout_s,
                    "get_external_weights_urls",
                ).urls
                url = urls.get("adapter_model.safetensors") or next(iter(urls.values()))
                _urllib_req.urlretrieve(url, tmp_w)
                if not tmp_w.is_file() or tmp_w.stat().st_size == 0:
                    raise RuntimeError(f"Exported empty weights file from {ext.path}")
                os.replace(tmp_w, dst_w)
                exported_weights_file = str(dst_w)
                print(
                    f"[stage17b-rl] Exported final weights directly to {dst_w} "
                    f"({dst_w.stat().st_size / (1024 * 1024):.1f} MB)",
                    flush=True,
                )
            finally:
                try:
                    if tmp_w.exists():
                        tmp_w.unlink()
                except Exception:
                    pass
                try:
                    rc_exp.delete_checkpoint_from_tinker_path(ext.path).result()
                except Exception:
                    pass

        saved_training_path: str | None = None
        if cfg.save_final_training_state or not exported_weights_file:
            saved = _await_rpc(
                tc.save_state(name=f"stage17b-rl-final-{cfg.rl_steps:06d}"),
                cfg.rpc_timeout_s,
                "final save_state",
            )
            saved_training_path = saved.path
        final_state_payload: dict[str, Any] = {
            "pinned_source_digest": pinned_source_digest,
            "seed": rng_seed,
            "completed_step": cfg.rl_steps,
            "completed": True,
            "initial_checkpoint": cfg.initial_checkpoint,
            "recovery_training_checkpoint": saved_training_path,
            "recovery_sampler_checkpoint": sampler_saved.path,
            "exported_weights_file": exported_weights_file,
            "rng_bit_generator_state": _serialize_rng_state(rng),
        }
        if diff_sampler is not None:
            final_state_payload["difficulty_sampler"] = diff_sampler.to_dict()
        if win_buffer is not None:
            final_state_payload["online_win_buffer"] = win_buffer.to_dict()
        if kl_controller is not None:
            final_state_payload["adaptive_kl_controller"] = kl_controller.to_dict()
        _atomic_write_json(state_file, final_state_payload)
        if prev_rec_train and prev_rec_train != cfg.initial_checkpoint and prev_rec_train != saved_training_path:
            _safe_delete_remote_checkpoint(prev_rec_train)
        if (
            prev_rec_sampler
            and prev_rec_sampler != cfg.reference_checkpoint
            and prev_rec_sampler != sampler_saved.path
        ):
            _safe_delete_remote_checkpoint(prev_rec_sampler)

        # Held-out 1-prefill `tinker_num` eval on final RL checkpoint (only when num tracks enabled)
        eval_num_summary: dict[str, dict[str, float]] = {}
        if num_eval:
            final_sampler = sc.create_sampling_client(model_path=sampler_saved.path).result()
            eval_by_sub: dict[str, list[dict[str, float]]] = {}
            for task in num_eval:
                try:
                    mi, pos, safe_spec, _d = prepare_num_task_datum(
                        renderer,
                        task,
                        candidate_pool,
                        shared_candidate_ids=cfg.shared_candidate_ids,
                        logit_scale=cfg.num_logit_scale,
                    )
                    z_infer = readout_single_prefill(final_sampler, mi, pos, safe_spec)
                    with torch.no_grad():
                        loss_e, m_e = compute_num_loss(z_infer, task)
                    m_e["loss"] = float(loss_e.item())
                    m_e["readout_tokens"] = float(safe_spec.num_slots)
                    m_e["continuous_floats"] = float(safe_spec.effective_dim)
                    eval_by_sub.setdefault(num_task_track_name(task), []).append(m_e)
                except Exception as exc:
                    print(f"[stage17b-rl] num eval skip {task.task_id}: {exc}", flush=True)

            eval_num_summary = {
                k: {mk: round(float(np.mean([r[mk] for r in rows])), 5) for mk in rows[0]}
                for k, rows in sorted(eval_by_sub.items())
            }
            (out_dir / "num_scoreboard.md").write_text(format_comparison_markdown(eval_num_summary), encoding="utf-8")

        summary = {
            "pinned_source_digest": pinned_source_digest,
            "seed": rng_seed,
            "model": cfg.model,
            "initial_checkpoint": cfg.initial_checkpoint,
            "training_checkpoint": saved_training_path,
            "sampler_checkpoint": sampler_saved.path,
            "exported_weights_file": exported_weights_file,
            "rl_steps": cfg.rl_steps,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "eval_num_summary": eval_num_summary,
        }
        if seen_ledger is not None:
            summary["seen_task_ledger"] = {
                "ledger_path": str(seen_ledger_path) if seen_ledger_path is not None else None,
                "write_mode": cfg.seen_task_ledger_write_mode,
                **({"delta_path": str(seen_delta_path)} if seen_delta_path is not None else {}),
                "strict_single_epoch_rl": bool(cfg.strict_single_epoch_rl),
                "max_replay_task_exposures": int(cfg.max_replay_task_exposures),
                "startup_filter": seen_ledger_startup_stats,
                "run_rl_exposures_recorded": run_seen_rl_recorded,
                "run_ll_exposures_recorded": run_seen_ll_recorded,
                "run_replay_exposures_recorded": run_seen_replay_recorded,
                "ledger_unique_tasks": len(seen_ledger.get("tasks") or {}),
                "ledger_unique_prompt_hashes": len(seen_ledger.get("prompt_hashes") or {}),
            }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[stage17b-rl] DONE! sampler={sampler_saved.path}", flush=True)
        return summary
    finally:
        if bridge is not None:
            try:
                bridge.close()
            except Exception:
                pass
        if tc is not None and hasattr(tc, "unload_model"):
            try:
                tc.unload_model()
            except Exception:
                pass
        if aux_sc is not None:
            try:
                aux_sc.close("success", "stage17b-unified-rl-aux").result()
            except Exception:
                pass
        try:
            sc.close("success", "stage17b-unified-rl").result()
        except Exception:
            pass


def _pinned_source_digest(cfg: Stage17BRLConfig) -> str | None:
    """Identify pinned course inputs, their weights, and their routing for checkpoint recovery."""
    import hashlib

    sources = {}
    for pool in ("bridge_sources", "single_turn_sources", "visual_loop_sources", "likelihood_rl_sources", "replay_sources"):
        pinned = [{k: v for k, v in src.items() if k != "path"} for src in getattr(cfg, pool) if "sha256" in src]
        if pinned:
            sources[pool] = pinned
    if not sources:
        return None
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def _include_operator_course(raw: dict[str, Any], manifest: Path, specialist: str) -> None:
    """Include audited future-course data in an explicitly selected specialist recipe."""
    import hashlib

    policy = _REPO_ROOT / "tools/operator_portfolio/portfolio.json"
    frozen = json.loads(manifest.read_bytes())
    if hashlib.sha256(policy.read_bytes()).hexdigest() != frozen["policy_sha256"]:
        raise ValueError("Operator course inputs and registered policy differ")
    exclude_paths = {
        (_REPO_ROOT / str(p)).resolve()
        for p in (raw.get("operator_course_exclude_paths") or ())
    }
    max_rows_overrides = {
        (_REPO_ROOT / str(k)).resolve(): int(v)
        for k, v in (raw.get("operator_course_max_rows_overrides") or {}).items()
    }
    for pool, sources in frozen["specialists"][specialist].items():
        existing = raw.setdefault(pool, [])
        paths = {(_REPO_ROOT / item["path"]).resolve() for item in existing}
        for source in sources:
            resolved = (_REPO_ROOT / source["path"]).resolve()
            if resolved in exclude_paths:
                continue
            if resolved in paths:
                raise ValueError(f"Operator course source already configured: {source['path']}")
            entry = dict(source)
            if resolved in max_rows_overrides:
                entry["max_rows"] = max_rows_overrides[resolved]
            existing.append(entry)
            paths.add(resolved)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--antisat-ema-threshold",
        type=float,
        default=None,
        help="Cap sampling weight of any track with EMA >= threshold to --antisat-cap-weight (default: disabled).",
    )
    ap.add_argument(
        "--antisat-cap-weight",
        type=float,
        default=None,
        help="Capped anchor replay weight for saturated tracks when --antisat-ema-threshold is set (default: 0.05).",
    )
    ap.add_argument(
        "--weak-track-boost",
        type=float,
        default=None,
        help="Sampling weight multiplier for low-EMA frontier tracks (EMA <= --weak-track-ema-threshold; default: 1.0 = disabled).",
    )
    ap.add_argument(
        "--weak-track-ema-threshold",
        type=float,
        default=None,
        help="EMA pass-rate ceiling below which --weak-track-boost applies (default: 0.25).",
    )
    ap.add_argument(
        "--init-track-stats-from",
        type=str,
        default=None,
        help="Optional prior stage state.json path to warm-start track EMA stats on step 1 (no effect on --resume).",
    )
    ap.add_argument(
        "--loop-penalty-scale",
        type=float,
        default=None,
        help="Multiplier applied to loop_penalty across all RL environments (default: 1.0 = unchanged).",
    )
    ap.add_argument(
        "--loop-penalty-cap",
        type=float,
        default=None,
        help="Maximum effective loop penalty after scaling (default: 1.50; <=0 disables cap).",
    )
    ap.add_argument(
        "--ll-anchor-kl-scale",
        type=float,
        default=None,
        help="Fraction of reference_kl_coef applied to likelihood_rl EM target anchors (default: 0.25).",
    )
    ap.add_argument(
        "--lr-min-mult",
        type=float,
        default=None,
        help="Cosine LR decay floor multiplier (default: 0.2; e.g. 0.7 for gentle short-run floor).",
    )
    ap.add_argument(
        "--mid-rollout-loop-guard",
        action="store_true",
        default=None,
        help="Enable mid-rollout early-stop loop guard on repeated tool/obs cycles and looping truncations (default: disabled).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling RNG base seed (default: config `seed` or 1700).",
    )
    ap.add_argument(
        "--max-neg-turns-per-failed-episode",
        type=int,
        default=None,
        help="Max negative turns retained per failed/looping multi-turn episode (default: 4; <=0 disables).",
    )
    ap.add_argument(
        "--seen-task-ledger-path",
        type=str,
        default=None,
        help="Optional path to persistent seen-task ledger JSON (default: disabled unless set in config/CLI).",
    )
    ap.add_argument(
        "--seen-task-ledger-write-mode",
        type=str,
        choices=("in_place", "delta"),
        default=None,
        help="How to persist seen-task exposures: 'in_place' (default) or 'delta' (<output_dir>/seen_task_delta.json).",
    )
    ap.add_argument(
        "--strict-single-epoch-rl",
        action="store_true",
        default=None,
        help="When enabled with a seen-task ledger, exclude tasks with rl_exposures >= 1 from bridge/single/vloop pools.",
    )
    ap.add_argument(
        "--max-replay-task-exposures",
        type=int,
        default=None,
        help="When > 0 with a seen-task ledger, cap cross-stage replay/LL exposures per task (default: 0 = uncapped).",
    )
    args = ap.parse_args(argv)
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    validate_stage17b_config_keys(raw, config_path=args.config)
    antisat_ema_threshold = (
        args.antisat_ema_threshold
        if args.antisat_ema_threshold is not None
        else raw.get("antisat_ema_threshold")
    )
    antisat_cap_weight = float(
        args.antisat_cap_weight
        if args.antisat_cap_weight is not None
        else raw.get("antisat_cap_weight", 0.05)
    )
    weak_track_boost = float(
        args.weak_track_boost
        if args.weak_track_boost is not None
        else raw.get("weak_track_boost", 1.0)
    )
    weak_track_ema_threshold = float(
        args.weak_track_ema_threshold
        if args.weak_track_ema_threshold is not None
        else raw.get("weak_track_ema_threshold", 0.25)
    )
    init_track_stats_from = (
        args.init_track_stats_from
        if args.init_track_stats_from is not None
        else raw.get("init_track_stats_from")
    )
    loop_penalty = float(raw.get("loop_penalty", 0.60))
    loop_penalty_scale = float(
        args.loop_penalty_scale
        if args.loop_penalty_scale is not None
        else raw.get("loop_penalty_scale", 1.0)
    )
    if args.loop_penalty_cap is not None:
        loop_penalty_cap = float(args.loop_penalty_cap)
    elif "loop_penalty_cap" in raw and raw.get("loop_penalty_cap") is not None:
        loop_penalty_cap = float(raw["loop_penalty_cap"])
    else:
        default_cap = 1.50
        raw_scaled = max(0.0, loop_penalty) * max(0.0, loop_penalty_scale)
        loop_penalty_cap = max(default_cap, raw_scaled) if "loop_penalty" in raw else default_cap
    ll_anchor_kl_scale = float(
        args.ll_anchor_kl_scale
        if args.ll_anchor_kl_scale is not None
        else raw.get("ll_anchor_kl_scale", 0.25)
    )
    lr_min_mult = float(
        args.lr_min_mult
        if args.lr_min_mult is not None
        else raw.get("lr_min_mult", 0.2)
    )
    mid_rollout_loop_guard = bool(
        args.mid_rollout_loop_guard
        if args.mid_rollout_loop_guard is not None
        else raw.get("mid_rollout_loop_guard", False)
    )
    seed = int(args.seed if args.seed is not None else raw.get("seed", 1700))
    max_neg_turns_per_failed_episode = int(
        args.max_neg_turns_per_failed_episode
        if args.max_neg_turns_per_failed_episode is not None
        else raw.get("max_neg_turns_per_failed_episode", 4)
    )
    seen_task_ledger_path = (
        args.seen_task_ledger_path
        if args.seen_task_ledger_path is not None
        else raw.get("seen_task_ledger_path")
    )
    seen_task_ledger_write_mode = str(
        args.seen_task_ledger_write_mode
        if args.seen_task_ledger_write_mode is not None
        else raw.get("seen_task_ledger_write_mode", "in_place")
    )
    strict_single_epoch_rl = bool(
        args.strict_single_epoch_rl
        if args.strict_single_epoch_rl is not None
        else raw.get("strict_single_epoch_rl", False)
    )
    max_replay_task_exposures = int(
        args.max_replay_task_exposures
        if args.max_replay_task_exposures is not None
        else raw.get("max_replay_task_exposures", 0)
    )
    if specialist := raw.get("operator_course_specialist"):
        _include_operator_course(raw, _REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json", specialist)
    cfg = Stage17BRLConfig(
        model=str(raw.get("model", Stage17BRLConfig.model)),
        initial_checkpoint=raw.get("initial_checkpoint"),
        canary_gate=raw.get("canary_gate"),
        output_dir=str(raw.get("output_dir", Stage17BRLConfig.output_dir)),
        max_ctx=int(raw.get("max_ctx", 65536)),
        effort=float(raw.get("effort", 0.5)),
        rl_steps=int(raw.get("rl_steps", 40)),
        bridge_tasks_per_step=int(raw.get("bridge_tasks_per_step", 0)),
        single_tasks_per_step=int(raw.get("single_tasks_per_step", 4)),
        vloop_tasks_per_step=int(raw.get("vloop_tasks_per_step", 2)),
        group_size=int(raw.get("group_size", 4)),
        vloop_max_turns=int(raw.get("vloop_max_turns", 3)),
        formal_loop_max_tokens=int(raw.get("formal_loop_max_tokens", 0)),
        max_tokens=int(raw.get("max_tokens", 6144)),
        bridge_max_tokens=int(raw.get("bridge_max_tokens", 4096)),
        bridge_max_generated_tokens=int(raw.get("bridge_max_generated_tokens", 8192)),
        bridge_max_turns=int(raw.get("bridge_max_turns", 6)),
        bridge_reactive_max_turns=raw.get("bridge_reactive_max_turns"),
        bridge_timeout_seconds=float(raw.get("bridge_timeout_seconds", 60.0)),
        temperature=float(raw.get("temperature", 0.8)),
        rl_lr=float(raw.get("rl_lr", 4.0e-6)),
        replay_lr=float(raw.get("replay_lr", 2.0e-6)),
        replay_batch_size=int(raw.get("replay_batch_size", 8)),
        replay_every_n_steps=int(raw.get("replay_every_n_steps", 2)),
        num_lr=float(raw.get("num_lr", 4.0e-6)),
        allow_mismatched_num_lr=bool(raw.get("allow_mismatched_num_lr", False)),
        num_grad_clip_norm=float(raw.get("num_grad_clip_norm", 0.2)),
        num_batch_size=int(raw.get("num_batch_size", 8)),
        num_every_n_steps=int(raw.get("num_every_n_steps", 4)),
        shared_candidate_ids=bool(raw.get("shared_candidate_ids", True)),
        num_logit_scale=float(raw.get("num_logit_scale", 1.0)),
        num_scaled_corpus=bool(raw.get("num_scaled_corpus", False)),
        difficulty_weighted_sampling=bool(raw.get("difficulty_weighted_sampling", True)),
        track_balance_power=float(raw.get("track_balance_power", 0.0)),
        antisat_ema_threshold=(
            float(antisat_ema_threshold) if antisat_ema_threshold is not None else None
        ),
        antisat_cap_weight=antisat_cap_weight,
        weak_track_boost=weak_track_boost,
        weak_track_ema_threshold=weak_track_ema_threshold,
        init_track_stats_from=init_track_stats_from,
        dual_granularity_grpo=bool(raw.get("dual_granularity_grpo", True)),
        dg_step_weight=float(raw.get("dg_step_weight", 0.20)),
        paired_counterfactual_bonus=float(raw.get("paired_counterfactual_bonus", 0.25)),
        concise_bonus=float(raw.get("concise_bonus", 0.08)),
        concise_floor_frac=float(raw.get("concise_floor_frac", 0.15)),
        truncation_penalty=float(raw.get("truncation_penalty", 0.35)),
        record_trajectories=bool(raw.get("record_trajectories", True)),
        checkpoint_every=int(raw.get("checkpoint_every", 10)),
        rpc_timeout_s=float(raw.get("rpc_timeout_s", 1200.0)),
        concurrency=int(raw.get("concurrency", 6)),
        export_final_weights_file=raw.get("export_final_weights_file"),
        save_final_training_state=bool(raw.get("save_final_training_state", True)),
        num_tracks=tuple(raw.get("num_tracks", ("0", "a", "b", "c", "d", "e", "f"))),
        strip_short_synthetic_thinking_chars=int(raw.get("strip_short_synthetic_thinking_chars", 0)),
        likelihood_rl_tasks_per_step=int(raw.get("likelihood_rl_tasks_per_step", 0)),
        likelihood_rl_max_turns_per_row=int(raw.get("likelihood_rl_max_turns_per_row", 2)),
        likelihood_rl_max_thought_tokens=int(raw.get("likelihood_rl_max_thought_tokens", 4096)),
        likelihood_rl_std_floor=float(raw.get("likelihood_rl_std_floor", 0.5)),
        likelihood_rl_concise_nats=float(raw.get("likelihood_rl_concise_nats", 1.5)),
        relative_concise_bonus_nats=float(raw.get("relative_concise_bonus_nats", 0.0)),
        tool_turn_boost=float(raw.get("tool_turn_boost", 1.8)),
        temperature_spread=float(raw.get("temperature_spread", 0.1)),
        compress_only_accurate_groups=bool(raw.get("compress_only_accurate_groups", True)),
        compression_ll_threshold=float(raw.get("compression_ll_threshold", -0.25)),
        target_anchor_weight=float(raw.get("target_anchor_weight", 0.25)),
        tool_turn_anchor_weight=float(raw.get("tool_turn_anchor_weight", 0.25)),
        opsd_coef=float(raw.get("opsd_coef", 0.25)),
        opsd_clip=float(raw.get("opsd_clip", 5.0)),
        opsd_ll_threshold=raw.get("opsd_ll_threshold", -0.5),
        opsd_center_deltas=bool(raw.get("opsd_center_deltas", False)),
        opsd_use_base_teacher=bool(raw.get("opsd_use_base_teacher", False)),
        specialist_teacher_checkpoints=_normalize_specialist_teacher_map(
            raw.get("specialist_teacher_checkpoints")
        ),
        require_specialist_teachers=bool(raw.get("require_specialist_teachers", False)),
        failure_opsd_enabled=bool(raw.get("failure_opsd_enabled", True)),
        truncation_opsd_prefix_tokens=int(raw.get("truncation_opsd_prefix_tokens", 1600)),
        reference_kl_coef=float(raw.get("reference_kl_coef", 0.0)),
        reference_kl_clip=float(raw.get("reference_kl_clip", 20.0)),
        reference_checkpoint=raw.get("reference_checkpoint"),
        ll_anchor_kl_scale=ll_anchor_kl_scale,
        loop_penalty=loop_penalty,
        loop_penalty_scale=loop_penalty_scale,
        loop_penalty_cap=loop_penalty_cap,
        mid_rollout_loop_guard=mid_rollout_loop_guard,
        max_neg_turns_per_failed_episode=max_neg_turns_per_failed_episode,
        seed=seed,
        seen_task_ledger_path=seen_task_ledger_path,
        seen_task_ledger_write_mode=seen_task_ledger_write_mode,
        strict_single_epoch_rl=strict_single_epoch_rl,
        max_replay_task_exposures=max_replay_task_exposures,
        datum_length_norm_power=float(raw.get("datum_length_norm_power", 1.0)),
        stream_grad_weights=_normalize_stream_grad_weights(raw.get("stream_grad_weights")),
        clamp_fail_positive_adv=bool(raw.get("clamp_fail_positive_adv", True)),
        skip_all_fail_neg_groups=bool(raw.get("skip_all_fail_neg_groups", False)),
        filter_clean_replay=bool(raw.get("filter_clean_replay", True)),
        mask_replay_thinking_tokens=bool(raw.get("mask_replay_thinking_tokens", True)),
        handover_pressure_tokens=(
            int(raw["handover_pressure_tokens"])
            if raw.get("handover_pressure_tokens") is not None
            else None
        ),
        auto_enable_handover_on_long_tasks=bool(raw.get("auto_enable_handover_on_long_tasks", True)),
        handover_long_task_min_prompt_tokens=int(raw.get("handover_long_task_min_prompt_tokens", 3500)),
        handover_opsd_enabled=bool(raw.get("handover_opsd_enabled", True)),
        handover_success_bonus=float(raw.get("handover_success_bonus", 0.15)),
        state_note_tasks_per_step=int(raw.get("state_note_tasks_per_step", 0)),
        state_note_use_ll_pool=bool(raw.get("state_note_use_ll_pool", False)),
        state_note_max_tokens=int(raw.get("state_note_max_tokens", 2048)),
        state_note_max_segments=int(raw.get("state_note_max_segments", 3)),
        state_note_train_continuation=bool(raw.get("state_note_train_continuation", True)),
        state_note_continuation_max_tokens=int(raw.get("state_note_continuation_max_tokens", 2048)),
        state_note_continuation_group_size=int(raw.get("state_note_continuation_group_size", 2)),
        state_note_continuation_target_anchor_weight=float(
            raw.get("state_note_continuation_target_anchor_weight", 0.0)
        ),
        state_note_continuation_tool_turn_anchor_weight=float(
            raw.get("state_note_continuation_tool_turn_anchor_weight", 0.0)
        ),
        enhance_prompts=bool(raw.get("enhance_prompts", True)),
        single_allow_state_note=bool(raw.get("single_allow_state_note", False)),
        enable_scratch_memory=bool(raw.get("enable_scratch_memory", False)),
        scratch_encourage_bonus=float(raw.get("scratch_encourage_bonus", 0.0)),
        scratch_cost_per_call=float(raw.get("scratch_cost_per_call", 0.0)),
        scratch_free_calls=int(raw.get("scratch_free_calls", 2)),
        bridge_recoverable_truncation_turns=int(raw.get("bridge_recoverable_truncation_turns", 2)),
        failure_anchor_weight=float(raw.get("failure_anchor_weight", 0.08)),
        lr_warmup_fraction=float(raw.get("lr_warmup_fraction", 0.08)),
        lr_min_mult=lr_min_mult,
        online_win_sft_enabled=bool(raw.get("online_win_sft_enabled", False)),
        online_win_sft_lr=float(raw.get("online_win_sft_lr", 0.0)),
        online_win_sft_batch_size=int(raw.get("online_win_sft_batch_size", 8)),
        online_win_sft_min_score=float(raw.get("online_win_sft_min_score", 0.99)),
        online_win_sft_every_n_steps=int(raw.get("online_win_sft_every_n_steps", 1)),
        online_win_sft_max_buffer_per_family=int(raw.get("online_win_sft_max_buffer_per_family", 64)),
        online_win_sft_mask_thinking_tokens=bool(raw.get("online_win_sft_mask_thinking_tokens", False)),
        replay_family_stratified=bool(raw.get("replay_family_stratified", False)),
        replay_source_max_frac=float(raw.get("replay_source_max_frac", 0.0)),
        replay_family_quotas=_normalize_replay_family_quotas(raw.get("replay_family_quotas")),
        adaptive_kl_target=float(raw.get("adaptive_kl_target", 0.0)),
        adaptive_kl_min_scale=float(raw.get("adaptive_kl_min_scale", 0.25)),
        adaptive_kl_max_coef_mult=float(raw.get("adaptive_kl_max_coef_mult", 3.0)),
        advantage_clip=float(raw.get("advantage_clip", 0.0)),
        rl_grad_clip_norm=float(raw.get("rl_grad_clip_norm", raw.get("grad_clip_norm", 0.5))),
        replay_grad_clip_norm=float(raw.get("replay_grad_clip_norm", raw.get("grad_clip_norm", 0.5))),
        bridge_sources=tuple(raw.get("bridge_sources", ())),
        single_turn_sources=tuple(raw.get("single_turn_sources", ())),
        visual_loop_sources=tuple(raw.get("visual_loop_sources", ())),
        downstream_encoder_sources=tuple(raw.get("downstream_encoder_sources", ())),
        downstream_executor_checkpoint=raw.get("downstream_executor_checkpoint"),
        downstream_executor_model=raw.get("downstream_executor_model"),
        downstream_executor_max_tokens=int(raw.get("downstream_executor_max_tokens", 4096)),
        downstream_executor_effort=float(raw.get("downstream_executor_effort", 0.25)),
        downstream_anchor_checkpoint=raw.get("downstream_anchor_checkpoint"),
        downstream_anchor_model=raw.get("downstream_anchor_model"),
        round1_predictions=raw.get("round1_predictions"),
        likelihood_rl_sources=tuple(raw.get("likelihood_rl_sources", ())),
        replay_sources=tuple(raw.get("replay_sources", ())),
    )
    res = run_stage17b_unified_rl(cfg, dry_run=args.dry_run, resume=args.resume)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
