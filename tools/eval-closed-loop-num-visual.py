#!/usr/bin/env python3
"""Closed-Loop `tinker_num` Continuous-Readout + `VisualLoopEnv` (`render_pose`) Controller Evaluator.

Directly evaluates whether a unified `lm.exe` LoRA checkpoint can use its 1-prefill
continuous numerical head (`<|unused_*|>` log-odds slots via
`tinker_num.log_odds_head.readout_single_prefill` + `num_logit_scale=0.2`) INSIDE a
closed visual feedback loop (`VisualLoopEnv.render_pose` with real
`TARGET | CANDIDATE | 3x DIFF` PNG observations):

  - Constant-Zero (`z=0`) Baseline:
      Decodes `z = 0` -> canonical identity pose `(rx=0, ry=0, rz=0, tx=0, ty=0, tz=0, scale=1.0)`
      and renders via `VisualLoopEnv.render_pose` for honest comparison.
  - Turn 1 (Initial Continuous Estimation):
      Hydrates canonical ref + target 3D object PNGs into a `TmlV0Renderer` multimodal prompt
      with `LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=16,
      shared_candidate_ids=True, candidate_pool=SAFE_UNUSED_SPECIAL_IDS[25:42],
      logit_scale=args.num_logit_scale)`, decodes continuous 6-DoF rigid pose + scale `theta_1`,
      and renders via `VisualLoopEnv.render_pose(theta_1)`.
  - Turn 2..K (Residual Continuous Visual-Feedback Refinement):
      Feeds the rendered `TARGET | CANDIDATE | 3x DIFF` PNG + `theta_{t-1}` + measured metrics
      + spatial diagnostics back into the multimodal prompt, reads out continuous residual
      correction `delta_theta` via `readout_single_prefill`, updates
      `theta_t = clip(theta_{t-1} + delta_theta)`, and re-renders via `VisualLoopEnv.render_pose`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import (  # noqa: E402
    hydrate_multimodal_messages,
)
from tinker_multimodal.visual_loop import VisualLoopEnv  # noqa: E402
from tinker_num.autonomous_protocol import format_num_readout_trigger  # noqa: E402
from tinker_num.log_odds_head import (  # noqa: E402
    SAFE_UNUSED_SPECIAL_IDS,
    LogOddsReadoutSpec,
    readout_single_prefill,
)


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_EVAL = Path("runs/wave25-visual-loop/eval.jsonl")
DEFAULT_CANDIDATE_POOL: tuple[int, ...] = tuple(SAFE_UNUSED_SPECIAL_IDS[25:42])
READOUT_KIND = "track_f_3d_pose_edit"
POSE_READOUT_DIM = 16  # Matches `track_f/3d_pose_edit` 1-slot 16-float continuous pose head

POSE_PARAM_ORDER: tuple[str, ...] = (
    "rx_deg",
    "ry_deg",
    "rz_deg",
    "tx",
    "ty",
    "tz",
    "scale",
)
POSE_BOUNDS: dict[str, tuple[float, float]] = {
    "rx_deg": (-90.0, 90.0),
    "ry_deg": (-90.0, 90.0),
    "rz_deg": (-180.0, 180.0),
    "tx": (-0.40, 0.40),
    "ty": (-0.40, 0.40),
    "tz": (-0.30, 0.30),
    "scale": (0.65, 1.35),
}
# Exact encoding constants matching `training/tinker_num/track_f_3d.py:apply_3d_pose_edit_and_render`
POSE_TRANS_SCALE = 0.78
POSE_LOG_SCALE_CLAMP = 0.65

CLOSED_LOOP_SYSTEM_PROMPT = (
    "You are a closed-loop 3D rigid-pose visual controller equipped with a differentiable "
    "continuous numerical readout head (`<|num_readout|>`). "
    "Given studio renders of a 3D mesh (canonical reference pose and posed target, plus "
    "`TARGET | CANDIDATE | 3x DIFF` visual-feedback renders on refinement turns), output the "
    "16-float continuous 3D pose vector in 1 readout token using the `track_f_3d_pose_edit` "
    "encoding: z[0:3] = Euler XYZ rotation (rx, ry, rz) in radians (clamped +/- pi); "
    "z[3:6] = translation encoding where t = tanh(z[3:6]) * 0.78; "
    "z[6:9] = isotropic log-scale (mean(z[6:9]) = log(scale), clamped +/- 0.65); "
    "z[9:16] = 0. At z=0 the decoded pose is the canonical identity "
    "(rx_deg=0, ry_deg=0, rz_deg=0, tx=0, ty=0, tz=0, scale=1.0)."
)


# ---------------------------------------------------------------------------
# 1. Continuous Pose Vector Codec (`tinker_num` `track_f/3d_pose_edit` Parity)
# ---------------------------------------------------------------------------

def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _wrap_deg_180(deg: float) -> float:
    wrapped = ((float(deg) + 180.0) % 360.0) - 180.0
    if wrapped == -180.0 and deg > 0.0:
        return 180.0
    return wrapped


def _clean_pose(pose: dict[str, float]) -> dict[str, float]:
    return {
        "rx_deg": round(_clamp(pose["rx_deg"], *POSE_BOUNDS["rx_deg"]), 4),
        "ry_deg": round(_clamp(pose["ry_deg"], *POSE_BOUNDS["ry_deg"]), 4),
        "rz_deg": round(_wrap_deg_180(pose["rz_deg"]), 4),
        "tx": round(_clamp(pose["tx"], *POSE_BOUNDS["tx"]), 5),
        "ty": round(_clamp(pose["ty"], *POSE_BOUNDS["ty"]), 5),
        "tz": round(_clamp(pose["tz"], *POSE_BOUNDS["tz"]), 5),
        "scale": round(_clamp(pose["scale"], *POSE_BOUNDS["scale"]), 5),
    }


def make_pose_readout_spec(num_logit_scale: float) -> LogOddsReadoutSpec:
    """Build the canonical 1-slot 16-float shared-ID `LogOddsReadoutSpec`."""
    return LogOddsReadoutSpec(
        num_slots=1,
        floats_per_slot=16,
        output_dim=POSE_READOUT_DIM,
        candidate_pool=DEFAULT_CANDIDATE_POOL,
        shared_candidate_ids=True,
        logit_scale=float(num_logit_scale),
    )


def decode_z_to_pose(z: torch.Tensor) -> dict[str, float]:
    """Decode 16-float `track_f_3d_pose_edit` log-odds vector `z` into a `render_pose` dict.

    Guarantees `decode_z_to_pose(torch.zeros(16))` == canonical identity pose:
      `{"rx_deg": 0.0, "ry_deg": 0.0, "rz_deg": 0.0, "tx": 0.0, "ty": 0.0, "tz": 0.0, "scale": 1.0}`.
    """
    zf = z.detach().to(dtype=torch.float32).cpu()
    if zf.numel() < 9:
        raise ValueError(f"Expected >= 9 floats in pose readout vector, got {zf.numel()}")
    vals = [0.0 if not math.isfinite(float(v)) else float(v) for v in zf[:9]]
    rx_deg = math.degrees(_clamp(vals[0], -math.pi, math.pi))
    ry_deg = math.degrees(_clamp(vals[1], -math.pi, math.pi))
    rz_deg = math.degrees(_clamp(vals[2], -math.pi, math.pi))
    tx = math.tanh(vals[3]) * POSE_TRANS_SCALE
    ty = math.tanh(vals[4]) * POSE_TRANS_SCALE
    tz = math.tanh(vals[5]) * POSE_TRANS_SCALE
    log_s = _clamp((vals[6] + vals[7] + vals[8]) / 3.0, -POSE_LOG_SCALE_CLAMP, POSE_LOG_SCALE_CLAMP)
    scale = math.exp(log_s)
    return _clean_pose(
        {
            "rx_deg": rx_deg,
            "ry_deg": ry_deg,
            "rz_deg": rz_deg,
            "tx": tx,
            "ty": ty,
            "tz": tz,
            "scale": scale,
        }
    )


def decode_residual_z_to_delta(z: torch.Tensor) -> dict[str, float]:
    """Decode a 16-float continuous readout vector into a residual pose correction `delta_theta`."""
    zf = z.detach().to(dtype=torch.float32).cpu()
    if zf.numel() < 9:
        raise ValueError(f"Expected >= 9 floats in residual readout vector, got {zf.numel()}")
    vals = [0.0 if not math.isfinite(float(v)) else float(v) for v in zf[:9]]
    d_log_scale = _clamp((vals[6] + vals[7] + vals[8]) / 3.0, -POSE_LOG_SCALE_CLAMP, POSE_LOG_SCALE_CLAMP)
    return {
        "d_rx_deg": round(math.degrees(_clamp(vals[0], -math.pi, math.pi)), 4),
        "d_ry_deg": round(math.degrees(_clamp(vals[1], -math.pi, math.pi)), 4),
        "d_rz_deg": round(math.degrees(_clamp(vals[2], -math.pi, math.pi)), 4),
        "d_tx": round(math.tanh(vals[3]) * POSE_TRANS_SCALE, 5),
        "d_ty": round(math.tanh(vals[4]) * POSE_TRANS_SCALE, 5),
        "d_tz": round(math.tanh(vals[5]) * POSE_TRANS_SCALE, 5),
        "d_log_scale": round(d_log_scale, 5),
    }


def apply_residual_pose(
    theta_prev: dict[str, float],
    z_delta: torch.Tensor,
) -> tuple[dict[str, float], dict[str, float]]:
    """Apply continuous residual `z_delta` onto `theta_prev` -> `(theta_next, delta_dict)`."""
    delta = decode_residual_z_to_delta(z_delta)
    theta_next = _clean_pose(
        {
            "rx_deg": float(theta_prev["rx_deg"]) + delta["d_rx_deg"],
            "ry_deg": float(theta_prev["ry_deg"]) + delta["d_ry_deg"],
            "rz_deg": float(theta_prev["rz_deg"]) + delta["d_rz_deg"],
            "tx": float(theta_prev["tx"]) + delta["d_tx"],
            "ty": float(theta_prev["ty"]) + delta["d_ty"],
            "tz": float(theta_prev["tz"]) + delta["d_tz"],
            "scale": float(theta_prev["scale"]) * math.exp(delta["d_log_scale"]),
        }
    )
    return theta_next, delta


def encode_pose_to_z(pose: dict[str, float]) -> torch.Tensor:
    """Exact inverse of `decode_z_to_pose` (used by `--oracle-smoke` verification)."""
    z = torch.zeros(POSE_READOUT_DIM, dtype=torch.float32)
    z[0] = math.radians(_clamp(pose["rx_deg"], *POSE_BOUNDS["rx_deg"]))
    z[1] = math.radians(_clamp(pose["ry_deg"], *POSE_BOUNDS["ry_deg"]))
    z[2] = math.radians(_wrap_deg_180(pose["rz_deg"]))
    z[3] = math.atanh(_clamp(float(pose["tx"]) / POSE_TRANS_SCALE, -0.999, 0.999))
    z[4] = math.atanh(_clamp(float(pose["ty"]) / POSE_TRANS_SCALE, -0.999, 0.999))
    z[5] = math.atanh(_clamp(float(pose["tz"]) / POSE_TRANS_SCALE, -0.999, 0.999))
    log_s = _clamp(math.log(max(1e-4, float(pose["scale"]))), -POSE_LOG_SCALE_CLAMP, POSE_LOG_SCALE_CLAMP)
    z[6] = log_s
    z[7] = log_s
    z[8] = log_s
    return z


def encode_residual_to_z(theta_prev: dict[str, float], theta_target: dict[str, float]) -> torch.Tensor:
    """Exact inverse of `apply_residual_pose`: returns `z_delta` mapping `theta_prev -> theta_target`."""
    z = torch.zeros(POSE_READOUT_DIM, dtype=torch.float32)
    d_rx = _clamp(float(theta_target["rx_deg"]) - float(theta_prev["rx_deg"]), -180.0, 180.0)
    d_ry = _clamp(float(theta_target["ry_deg"]) - float(theta_prev["ry_deg"]), -180.0, 180.0)
    d_rz = _wrap_deg_180(float(theta_target["rz_deg"]) - float(theta_prev["rz_deg"]))
    z[0] = math.radians(d_rx)
    z[1] = math.radians(d_ry)
    z[2] = math.radians(d_rz)
    z[3] = math.atanh(_clamp((float(theta_target["tx"]) - float(theta_prev["tx"])) / POSE_TRANS_SCALE, -0.999, 0.999))
    z[4] = math.atanh(_clamp((float(theta_target["ty"]) - float(theta_prev["ty"])) / POSE_TRANS_SCALE, -0.999, 0.999))
    z[5] = math.atanh(_clamp((float(theta_target["tz"]) - float(theta_prev["tz"])) / POSE_TRANS_SCALE, -0.999, 0.999))
    ratio = max(1e-4, float(theta_target["scale"])) / max(1e-4, float(theta_prev["scale"]))
    d_log_s = _clamp(math.log(ratio), -POSE_LOG_SCALE_CLAMP, POSE_LOG_SCALE_CLAMP)
    z[6] = d_log_s
    z[7] = d_log_s
    z[8] = d_log_s
    return z


# ---------------------------------------------------------------------------
# 2. Multimodal Prompt & `TmlV0Renderer` Single-Prefill Readout Builder
# ---------------------------------------------------------------------------

def _extract_initial_image_blocks_and_context(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Extract canonical ref/target image_path blocks and camera/mesh context from a pose row."""
    image_blocks: list[dict[str, Any]] = []
    text_chunks: list[str] = []
    for msg in row.get("messages") or []:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "image_path" and blk.get("path"):
                    image_blocks.append({"type": "image_path", "path": str(blk["path"])})
                elif isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
                    text_chunks.append(str(blk["text"]))
        elif isinstance(content, str) and content.strip():
            text_chunks.append(content.strip())
        break  # Only initial user prompt

    verifier = row.get("verifier") or {}
    if not image_blocks and verifier.get("target_png"):
        image_blocks.append({"type": "image_path", "path": str(verifier["target_png"])})

    cam = verifier.get("camera") or {}
    mesh_obj = str(verifier.get("mesh_obj") or row.get("oss_file") or "unknown")
    oss_repo = str(row.get("oss_repo") or "unknown")
    raw_ctx = "\n".join(text_chunks).strip()
    if raw_ctx:
        # Keep the concise scene/camera description before any text-tool boilerplate
        marker = "Visual inspection tool available"
        if marker in raw_ctx:
            raw_ctx = raw_ctx.split(marker, 1)[0].strip()
    else:
        raw_ctx = (
            f"Real OSS 3D mesh `{mesh_obj}` (`{oss_repo}`) rendered from studio camera "
            f"`azim={cam.get('azim_deg', 35.0)} deg, elev={cam.get('elev_deg', 22.0)} deg, "
            f"dist={cam.get('dist', 3.35)}`."
        )
    return image_blocks, raw_ctx


def build_turn1_messages(row: dict[str, Any], spec: LogOddsReadoutSpec) -> list[dict[str, Any]]:
    """Build initial multimodal conversation asking for Turn-1 continuous 6-DoF + scale pose."""
    image_blocks, scene_ctx = _extract_initial_image_blocks_and_context(row)
    trig = format_num_readout_trigger(READOUT_KIND, spec.effective_dim, spec.num_slots)
    user_text = (
        f"{scene_ctx}\n\n"
        "Turn 1 (Initial Continuous 6-DoF Pose Estimation):\n"
        "Estimate the continuous 3D rigid pose + uniform scale `(rx_deg, ry_deg, rz_deg, tx, ty, tz, scale)` "
        "transforming the canonical reference mesh into the posed target view.\n"
        "Output the 16-float continuous `track_f_3d_pose_edit` vector in 1 numerical readout token "
        "(z[0:3] Euler XYZ radians, z[3:6] atanh(t/0.78), z[6:9] log(scale)).\n"
        f"Emit `{trig}` followed by the continuous readout slots."
    )
    return [
        {"role": "system", "content": CLOSED_LOOP_SYSTEM_PROMPT},
        {"role": "user", "content": [*image_blocks, {"type": "text", "text": user_text}]},
    ]


def build_feedback_turn_messages(
    *,
    turn_idx: int,
    prev_pose: dict[str, float],
    render_res: dict[str, Any],
    verifier: dict[str, Any],
    spec: LogOddsReadoutSpec,
    update_mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(assistant_turn_msg, user_feedback_msg)` carrying the rendered `TARGET | CANDIDATE | 3x DIFF` PNG."""
    trig = format_num_readout_trigger(READOUT_KIND, spec.effective_dim, spec.num_slots)
    prev_turn = turn_idx - 1
    asst_msg = {
        "role": "assistant",
        "content": (
            f"{trig}\n"
            f"Decoded Turn-{prev_turn} pose: {json.dumps(prev_pose, sort_keys=True)}"
        ),
    }

    parts: list[dict[str, Any]] = []
    if render_res.get("image_path"):
        parts.append({"type": "image_path", "path": str(render_res["image_path"])})

    min_ssim = float(verifier.get("min_ssim", 0.88))
    min_iou = float(verifier.get("min_iou", 0.82))
    diag = render_res.get("diagnostics") or {}
    feedback_payload = {
        "turn": prev_turn,
        "pose": prev_pose,
        "ssim": render_res.get("ssim", 0.0),
        "iou": render_res.get("iou", 0.0),
        "score": render_res.get("score", 0.0),
        "passed": bool(render_res.get("passed", False)),
        "thresholds": {"min_ssim": min_ssim, "min_iou": min_iou},
        "diagnostics": diag,
        "comparison_layout": "cols=TARGET|CANDIDATE|3x_DIFF",
    }
    if update_mode == "residual":
        action_desc = (
            f"Turn {turn_idx} (Residual Continuous Visual-Feedback Refinement):\n"
            "Inspect the attached `TARGET | CANDIDATE | 3x DIFF` comparison PNG and spatial diagnostics above.\n"
            "Predict the continuous RESIDUAL correction `delta_theta` so that "
            "`theta_next = clip(theta_prev + delta_theta)` (multiplicative scale `scale * exp(d_log_scale)`) "
            "aligns CANDIDATE onto TARGET cleanly (z[0:3] delta Euler XYZ radians, "
            "z[3:6] atanh(delta_t/0.78), z[6:9] d_log_scale).\n"
            f"Emit `{trig}` followed by the continuous readout slots."
        )
    else:
        action_desc = (
            f"Turn {turn_idx} (Refined Absolute Continuous Pose Estimation):\n"
            "Inspect the attached `TARGET | CANDIDATE | 3x DIFF` comparison PNG and spatial diagnostics above.\n"
            "Output the refined absolute 16-float continuous `track_f_3d_pose_edit` pose vector "
            "(z[0:3] Euler XYZ radians, z[3:6] atanh(t/0.78), z[6:9] log(scale)).\n"
            f"Emit `{trig}` followed by the continuous readout slots."
        )

    parts.append(
        {
            "type": "text",
            "text": f"[render_pose_feedback]\n{json.dumps(feedback_payload, ensure_ascii=False)}\n\n{action_desc}",
        }
    )
    user_msg = {"role": "user", "content": parts}
    return asst_msg, user_msg


def build_multimodal_readout_input(
    renderer: Any,
    messages: list[dict[str, Any]],
    spec: LogOddsReadoutSpec,
    *,
    repo_root: Path = _REPO_ROOT,
    effort: float = 0.0,
    max_ctx: int = 65536,
) -> tuple[Any, list[int], int]:
    """Hydrate multimodal messages into `TmlV0Renderer` `ModelInput` + `<|num_readout|>` + slot markers."""
    from tinker import types

    hydrated = hydrate_multimodal_messages(messages, repo_root=repo_root, training=False)
    base_mi = renderer.build_generation_prompt(hydrated, effort=effort)
    trig = format_num_readout_trigger(READOUT_KIND, spec.effective_dim, spec.num_slots)
    trig_toks = renderer.tokenizer.encode(trig, add_special_tokens=False)
    marker_ids = spec.slot_marker_ids()

    chunks = list(base_mi.chunks)
    chunks.append(types.EncodedTextChunk(tokens=list(trig_toks) + list(marker_ids)))
    full_mi = types.ModelInput(chunks=chunks)
    start_pos = int(base_mi.length) + len(trig_toks)
    positions = [start_pos + i for i in range(spec.num_slots)]
    prompt_len = int(full_mi.length)
    assert prompt_len == start_pos + spec.num_slots
    if prompt_len + 2 > max_ctx:
        raise ValueError(f"context_exhausted:{prompt_len}>{max_ctx}")
    return full_mi, positions, prompt_len


# ---------------------------------------------------------------------------
# 3. Synthetic Oracle for Zero-API `--oracle-smoke` Verification
# ---------------------------------------------------------------------------

def _oracle_predict_z(
    *,
    task_id: str,
    turn_idx: int,
    gt_pose: dict[str, float],
    prev_pose: dict[str, float] | None,
    update_mode: str,
) -> torch.Tensor:
    """Deterministic local oracle: noisy Turn 1 (partial progress over z=0) + exact residual Turn 2+."""
    if turn_idx == 1:
        seed = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        # Move ~55% from canonical identity toward GT plus deterministic angular/shift noise so Turn 1
        # improves over z=0 while still leaving a clear visual discrepancy for Turn 2 residual refinement.
        theta_noisy = _clean_pose(
            {
                "rx_deg": 0.55 * float(gt_pose["rx_deg"]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(14.0, 22.0)),
                "ry_deg": 0.55 * float(gt_pose["ry_deg"]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(12.0, 20.0)),
                "rz_deg": _wrap_deg_180(
                    0.55 * float(gt_pose["rz_deg"]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 32.0))
                ),
                "tx": 0.55 * float(gt_pose["tx"]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.10)),
                "ty": 0.55 * float(gt_pose["ty"]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.10)),
                "tz": 0.55 * float(gt_pose["tz"]) + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.04, 0.08)),
                "scale": 1.0 + 0.55 * (float(gt_pose["scale"]) - 1.0)
                + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.11)),
            }
        )
        return encode_pose_to_z(theta_noisy)

    if update_mode == "residual" and prev_pose is not None:
        return encode_residual_to_z(prev_pose, gt_pose)
    return encode_pose_to_z(gt_pose)


# ---------------------------------------------------------------------------
# 4. Aggregation & Markdown Scoreboard
# ---------------------------------------------------------------------------

def _mean_or_zero(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    denom = max(1, n)
    ok_recs = [r for r in records if not r.get("error")]
    n_ok = len(ok_recs)
    ok_denom = max(1, n_ok)

    z0_scores = [float(r["zero_baseline"]["score"]) for r in ok_recs]
    z0_ssims = [float(r["zero_baseline"]["ssim"]) for r in ok_recs]
    z0_ious = [float(r["zero_baseline"]["iou"]) for r in ok_recs]
    z0_passed = sum(1 for r in ok_recs if r["zero_baseline"]["passed"])

    t1_scores = [float(r["turn1"]["score"]) for r in ok_recs]
    t1_ssims = [float(r["turn1"]["ssim"]) for r in ok_recs]
    t1_ious = [float(r["turn1"]["iou"]) for r in ok_recs]
    t1_passed = sum(1 for r in ok_recs if r["turn1"]["passed"])
    t1_beats_z0_count = sum(1 for r in ok_recs if r["turn1"]["beats_zero"])

    fin_scores = [float(r["final"]["score"]) for r in ok_recs]
    fin_ssims = [float(r["final"]["ssim"]) for r in ok_recs]
    fin_ious = [float(r["final"]["iou"]) for r in ok_recs]
    fin_passed = sum(1 for r in ok_recs if r["final"]["passed"])
    fin_beats_z0_count = sum(1 for r in ok_recs if r["final"]["beats_zero"])

    lifts = [float(r["final"]["lift"]) for r in ok_recs]
    ssim_lifts = [float(r["final"]["ssim"]) - float(r["turn1"]["ssim"]) for r in ok_recs]
    iou_lifts = [float(r["final"]["iou"]) - float(r["turn1"]["iou"]) for r in ok_recs]
    pos_lift_count = sum(1 for lf in lifts if lf > 1e-6)

    best_scores = [float(r["best_score"]) for r in ok_recs]
    any_passed = sum(1 for r in ok_recs if r["any_passed"])
    turns = [int(r["turns"]) for r in ok_recs]
    readouts = [int(r["readout_calls"]) for r in ok_recs]

    z0_mean_score = _mean_or_zero(z0_scores)
    t1_mean_score = _mean_or_zero(t1_scores)
    fin_mean_score = _mean_or_zero(fin_scores)

    return {
        "count": n,
        "evaluated_ok": n_ok,
        "errors": n - n_ok,
        "zero_baseline": {
            "mean_score": round(z0_mean_score, 4),
            "mean_ssim": round(_mean_or_zero(z0_ssims), 4),
            "mean_iou": round(_mean_or_zero(z0_ious), 4),
            "passed": z0_passed,
            "pass_rate": round(z0_passed / ok_denom, 4),
        },
        "turn1": {
            "mean_score": round(t1_mean_score, 4),
            "mean_ssim": round(_mean_or_zero(t1_ssims), 4),
            "mean_iou": round(_mean_or_zero(t1_ious), 4),
            "passed": t1_passed,
            "pass_rate": round(t1_passed / ok_denom, 4),
            "beats_zero": bool(n_ok > 0 and t1_mean_score > z0_mean_score),
            "beats_zero_count": t1_beats_z0_count,
            "beats_zero_rate": round(t1_beats_z0_count / ok_denom, 4),
        },
        "final": {
            "mean_score": round(fin_mean_score, 4),
            "mean_ssim": round(_mean_or_zero(fin_ssims), 4),
            "mean_iou": round(_mean_or_zero(fin_ious), 4),
            "passed": fin_passed,
            "pass_rate": round(fin_passed / ok_denom, 4),
            "mean_lift": round(_mean_or_zero(lifts), 4),
            "mean_ssim_lift": round(_mean_or_zero(ssim_lifts), 4),
            "mean_iou_lift": round(_mean_or_zero(iou_lifts), 4),
            "positive_lift_count": pos_lift_count,
            "positive_lift_rate": round(pos_lift_count / ok_denom, 4),
            "beats_zero": bool(n_ok > 0 and fin_mean_score > z0_mean_score),
            "beats_zero_count": fin_beats_z0_count,
            "beats_zero_rate": round(fin_beats_z0_count / ok_denom, 4),
        },
        "best_mean_score": round(_mean_or_zero(best_scores), 4),
        "any_passed": any_passed,
        "any_pass_rate": round(any_passed / ok_denom, 4),
        "mean_turns": round(_mean_or_zero([float(t) for t in turns]), 2),
        "mean_readout_calls": round(_mean_or_zero([float(c) for c in readouts]), 2),
        "error_rate": round((n - n_ok) / denom, 4),
    }


def build_scoreboard_markdown(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """Render a clean GitHub-flavored Markdown scoreboard for `scoreboard.md`."""
    ov = summary["overall"]
    z0 = ov["zero_baseline"]
    t1 = ov["turn1"]
    fin = ov["final"]
    lines = [
        f"# Closed-Loop `tinker_num` + `VisualLoopEnv` (`render_pose`) Scoreboard — `{summary['label']}`",
        "",
        f"- **Model**: `{summary['model']}`",
        f"- **Checkpoint**: `{summary['checkpoint'] or '(base)'}`",
        f"- **Eval Dataset**: `{summary['eval_path']}` ({ov['evaluated_ok']}/{ov['count']} pose tasks ok)",
        f"- **Protocol**: `num_logit_scale={summary['num_logit_scale']}`, `max_turns={summary['max_turns']}`, "
        f"`update_mode={summary['update_mode']}`, `shared_candidate_ids=True`, `oracle_smoke={summary['oracle_smoke']}`",
        f"- **Elapsed**: `{summary['elapsed_seconds']}s`",
        "",
        "## Overall Summary (`z=0` Baseline vs Turn-1 vs Closed-Loop Final)",
        "",
        "| Stage | Mean Score | Mean SSIM | Mean IoU | Pass Rate | Mean Lift (`final - T1`) | Positive Lift Rate | Beats `z=0`? |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
        (
            f"| `z=0` Constant Baseline | {z0['mean_score']:.4f} | {z0['mean_ssim']:.4f} | "
            f"{z0['mean_iou']:.4f} | {z0['passed']}/{ov['evaluated_ok']} ({z0['pass_rate']*100:.1f}%) | "
            f"— | — | — |"
        ),
        (
            f"| Turn-1 Continuous Readout | {t1['mean_score']:.4f} | {t1['mean_ssim']:.4f} | "
            f"{t1['mean_iou']:.4f} | {t1['passed']}/{ov['evaluated_ok']} ({t1['pass_rate']*100:.1f}%) | "
            f"— | — | {'YES' if t1['beats_zero'] else 'NO'} ({t1['beats_zero_count']}/{ov['evaluated_ok']}) |"
        ),
        (
            f"| Final Closed-Loop (`<= {summary['max_turns']}T`) | {fin['mean_score']:.4f} | {fin['mean_ssim']:.4f} | "
            f"{fin['mean_iou']:.4f} | {fin['passed']}/{ov['evaluated_ok']} ({fin['pass_rate']*100:.1f}%) | "
            f"{fin['mean_lift']:+.4f} | {fin['positive_lift_count']}/{ov['evaluated_ok']} ({fin['positive_lift_rate']*100:.1f}%) | "
            f"{'YES' if fin['beats_zero'] else 'NO'} ({fin['beats_zero_count']}/{ov['evaluated_ok']}) |"
        ),
        "",
    ]

    by_track = summary.get("by_track") or {}
    if len(by_track) > 0:
        lines.extend(
            [
                "## By Track",
                "",
                "| Track | N | `z=0` Score | T1 Score (Pass%) | Final Score (Pass%) | Mean Lift | Pos Lift% | Final Beats `z=0`? |",
                "|---|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for trk, agg in sorted(by_track.items()):
            lines.append(
                f"| `{trk}` | {agg['evaluated_ok']} | {agg['zero_baseline']['mean_score']:.4f} | "
                f"{agg['turn1']['mean_score']:.4f} ({agg['turn1']['pass_rate']*100:.1f}%) | "
                f"{agg['final']['mean_score']:.4f} ({agg['final']['pass_rate']*100:.1f}%) | "
                f"{agg['final']['mean_lift']:+.4f} | {agg['final']['positive_lift_rate']*100:.1f}% | "
                f"{'YES' if agg['final']['beats_zero'] else 'NO'} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Per-Task Breakdown",
            "",
            "| Task ID | Track | Turns | `z=0` Score (SSIM) | T1 Score (SSIM, Pass) | Final Score (SSIM, Pass) | Lift | Error |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in records:
        if r.get("error"):
            lines.append(
                f"| `{r['id']}` | `{r['track']}` | {r.get('turns', 0)} | — | — | — | — | `{r['error']}` |"
            )
        else:
            rz = r["zero_baseline"]
            rt1 = r["turn1"]
            rf = r["final"]
            lines.append(
                f"| `{r['id']}` | `{r['track']}` | {r['turns']} | "
                f"{rz['score']:.3f} ({rz['ssim']:.3f}) | "
                f"{rt1['score']:.3f} ({rt1['ssim']:.3f}, {'P' if rt1['passed'] else 'F'}) | "
                f"{rf['score']:.3f} ({rf['ssim']:.3f}, {'P' if rf['passed'] else 'F'}) | "
                f"{rf['lift']:+.3f} | — |"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Main Closed-Loop Evaluation Runner
# ---------------------------------------------------------------------------

def load_pose_eval_rows(eval_path: Path, limit: int = 0) -> list[dict[str, Any]]:
    """Load all `mesh_pose_rerender` pose rows from an eval JSONL file."""
    all_rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pose_rows = [r for r in all_rows if str((r.get("verifier") or {}).get("kind") or "") == "mesh_pose_rerender"]
    if not pose_rows:
        raise ValueError(f"No `mesh_pose_rerender` pose rows found in {eval_path}")
    if limit > 0:
        pose_rows = pose_rows[:limit]
    return pose_rows


def evaluate_closed_loop_num_visual(
    *,
    model: str,
    eval_path: Path,
    output_dir: Path,
    checkpoint: str | None = None,
    label: str = "closed-loop-num-visual",
    num_logit_scale: float = 0.2,
    max_turns: int = 2,
    max_ctx: int = 65536,
    effort: float = 0.0,
    update_mode: str = "residual",
    stop_on_pass: bool = True,
    concurrency: int = 4,
    limit: int = 0,
    resume: bool = False,
    oracle_smoke: bool = False,
) -> dict[str, Any]:
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    if update_mode not in ("residual", "absolute"):
        raise ValueError(f"update_mode must be 'residual' or 'absolute', got {update_mode!r}")

    from tinker_cookbook import model_info, renderers, tokenizer_utils

    rows = load_pose_eval_rows(eval_path, limit=limit)
    spec = make_pose_readout_spec(num_logit_scale)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    config_file = output_dir / "run_config.json"
    renders_root = output_dir / "renders"
    renders_root.mkdir(parents=True, exist_ok=True)

    eval_sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    run_protocol: dict[str, Any] = {
        "schema": "closed-loop-num-visual/v1",
        "model": model,
        "checkpoint": checkpoint,
        "eval_sha256": eval_sha,
        "num_logit_scale": float(num_logit_scale),
        "max_turns": int(max_turns),
        "max_ctx": int(max_ctx),
        "effort": float(effort),
        "update_mode": str(update_mode),
        "stop_on_pass": bool(stop_on_pass),
        "oracle_smoke": bool(oracle_smoke),
        "shared_candidate_ids": True,
        "candidate_pool": list(DEFAULT_CANDIDATE_POOL),
        "output_dim": POSE_READOUT_DIM,
    }

    existing: dict[str, dict[str, Any]] = {}
    if resume and results_file.is_file():
        if not config_file.is_file():
            raise ValueError(
                f"Cannot --resume in {output_dir}: missing run_config.json protocol metadata; run fresh without --resume."
            )
        saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
        for key, expected_val in run_protocol.items():
            if saved_cfg.get(key) != expected_val:
                raise ValueError(
                    f"Cannot --resume in {output_dir}: protocol mismatch on {key!r}: "
                    f"saved={saved_cfg.get(key)!r} != expected={expected_val!r}"
                )
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("id"):
                    existing[str(rec["id"])] = rec
        print(f"[eval-clnv] resuming with {len(existing)}/{len(rows)} cached pose tasks", flush=True)
    elif results_file.is_file() and not resume:
        results_file.unlink()

    config_file.write_text(
        json.dumps({**run_protocol, "label": label, "eval_path": str(eval_path)}, indent=2),
        encoding="utf-8",
    )

    tok = tokenizer_utils.get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = renderers.get_renderer(rname, tok)

    print(
        f"[eval-clnv] label={label} pose_tasks={len(rows)} max_turns={max_turns} "
        f"logit_scale={num_logit_scale} update_mode={update_mode} oracle_smoke={oracle_smoke} "
        f"checkpoint={checkpoint or model}",
        flush=True,
    )

    t0 = time.monotonic()
    sc = None
    sampler = None
    if not oracle_smoke:
        import tinker

        sc = tinker.ServiceClient()
        if checkpoint:
            sampler = sc.create_sampling_client(model_path=checkpoint).result()
        else:
            sampler = sc.create_sampling_client(base_model=model).result()

    write_lock = threading.Lock()
    theta_zero = decode_z_to_pose(torch.zeros(POSE_READOUT_DIM, dtype=torch.float32))

    try:
        def _run_one(row: dict[str, Any]) -> dict[str, Any]:
            tid = str(row.get("id", "unknown"))
            track = str(row.get("track", "unknown"))
            if tid in existing:
                return existing[tid]

            st = time.monotonic()
            verifier = dict(row["verifier"])
            gt_pose = verifier.get("gt_pose")
            task_render_dir = renders_root / tid
            task_render_dir.mkdir(parents=True, exist_ok=True)

            try:
                with VisualLoopEnv(
                    row,
                    artifact_dir=task_render_dir,
                    max_turns=max_turns,
                    obs_role="user",
                ) as env:
                    # 0. Constant-zero (z=0) baseline render on the exact same mesh/camera/target
                    z0_out = task_render_dir / f"{env.file_prefix}__z0_render_pose.png"
                    z0_res = env.render_pose(theta_zero, out_path=z0_out)
                    z0_metrics = {
                        "pose": theta_zero,
                        "score": round(float(z0_res.get("score", 0.0)), 6),
                        "ssim": round(float(z0_res.get("ssim", 0.0)), 6),
                        "iou": round(float(z0_res.get("iou", 0.0)), 6),
                        "passed": bool(z0_res.get("passed", False)),
                        "image_path": z0_res.get("image_path"),
                    }

                    messages = build_turn1_messages(row, spec)
                    turns_trace: list[dict[str, Any]] = []
                    prev_pose: dict[str, float] | None = None
                    readout_calls = 0

                    for turn_idx in range(1, max_turns + 1):
                        mi, positions, prompt_len = build_multimodal_readout_input(
                            renderer,
                            messages,
                            spec,
                            repo_root=_REPO_ROOT,
                            effort=effort,
                            max_ctx=max_ctx,
                        )
                        if oracle_smoke:
                            if not isinstance(gt_pose, dict):
                                raise ValueError(f"Row {tid} missing verifier.gt_pose required for --oracle-smoke")
                            z_vec = _oracle_predict_z(
                                task_id=tid,
                                turn_idx=turn_idx,
                                gt_pose=gt_pose,
                                prev_pose=prev_pose,
                                update_mode=update_mode,
                            )
                        else:
                            z_vec = readout_single_prefill(sampler, mi, positions, spec)
                        readout_calls += 1

                        if turn_idx == 1 or update_mode == "absolute" or prev_pose is None:
                            pose_here = decode_z_to_pose(z_vec)
                            delta_here: dict[str, float] | None = None
                        else:
                            pose_here, delta_here = apply_residual_pose(prev_pose, z_vec)

                        out_png = task_render_dir / f"{env.file_prefix}__t{turn_idx}_render_pose.png"
                        render_res = env.render_pose(pose_here, out_path=out_png)
                        score_here = float(render_res.get("score", 0.0))
                        ssim_here = float(render_res.get("ssim", 0.0))
                        iou_here = float(render_res.get("iou", 0.0))
                        passed_here = bool(render_res.get("passed", False))

                        turns_trace.append(
                            {
                                "turn": turn_idx,
                                "mode": "initial" if turn_idx == 1 else update_mode,
                                "prompt_tokens": prompt_len,
                                "readout_positions": positions,
                                "z_raw": [round(float(x), 5) for x in z_vec.detach().cpu().tolist()[:9]],
                                "delta": delta_here,
                                "pose": pose_here,
                                "score": round(score_here, 6),
                                "ssim": round(ssim_here, 6),
                                "iou": round(iou_here, 6),
                                "passed": passed_here,
                                "image_path": render_res.get("image_path"),
                                "diagnostics": render_res.get("diagnostics"),
                                "error": render_res.get("error"),
                            }
                        )
                        prev_pose = pose_here

                        if stop_on_pass and passed_here:
                            break
                        if turn_idx < max_turns:
                            asst_msg, fb_user_msg = build_feedback_turn_messages(
                                turn_idx=turn_idx + 1,
                                prev_pose=pose_here,
                                render_res=render_res,
                                verifier=verifier,
                                spec=spec,
                                update_mode=update_mode,
                            )
                            messages.append(asst_msg)
                            messages.append(fb_user_msg)

                    t1 = turns_trace[0]
                    fin = turns_trace[-1]
                    z0_score = z0_metrics["score"]
                    lift = round(fin["score"] - t1["score"], 6)
                    best_score = max(t["score"] for t in turns_trace)
                    any_passed = any(t["passed"] for t in turns_trace)

                    return {
                        "id": tid,
                        "track": track,
                        "turns": len(turns_trace),
                        "readout_calls": readout_calls,
                        "zero_baseline": z0_metrics,
                        "turn1": {
                            "score": t1["score"],
                            "ssim": t1["ssim"],
                            "iou": t1["iou"],
                            "passed": t1["passed"],
                            "beats_zero": bool(t1["score"] > z0_score + 1e-6),
                            "pose": t1["pose"],
                        },
                        "final": {
                            "score": fin["score"],
                            "ssim": fin["ssim"],
                            "iou": fin["iou"],
                            "passed": fin["passed"],
                            "lift": lift,
                            "positive_lift": bool(lift > 1e-6),
                            "beats_zero": bool(fin["score"] > z0_score + 1e-6),
                            "pose": fin["pose"],
                        },
                        "best_score": round(best_score, 6),
                        "any_passed": bool(any_passed),
                        "error": None,
                        "trace": turns_trace,
                        "elapsed_s": round(time.monotonic() - st, 2),
                    }
            except Exception as exc:
                return {
                    "id": tid,
                    "track": track,
                    "turns": 0,
                    "readout_calls": 0,
                    "zero_baseline": {"score": 0.0, "ssim": 0.0, "iou": 0.0, "passed": False},
                    "turn1": {"score": 0.0, "ssim": 0.0, "iou": 0.0, "passed": False, "beats_zero": False},
                    "final": {
                        "score": 0.0,
                        "ssim": 0.0,
                        "iou": 0.0,
                        "passed": False,
                        "lift": 0.0,
                        "positive_lift": False,
                        "beats_zero": False,
                    },
                    "best_score": 0.0,
                    "any_passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": [],
                    "elapsed_s": round(time.monotonic() - st, 2),
                }

        results: list[dict[str, Any]] = []
        done = 0
        workers = 1 if oracle_smoke and concurrency <= 1 else max(1, concurrency)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, r) for r in rows]
            for fut in as_completed(futs):
                rec = fut.result()
                results.append(rec)
                done += 1
                with write_lock:
                    if rec["id"] not in existing:
                        with results_file.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")
                if rec.get("error"):
                    print(
                        f"[eval-clnv] {done:2d}/{len(rows)} {rec['track']} {rec['id']} ERR({rec['error']})",
                        flush=True,
                    )
                else:
                    print(
                        f"[eval-clnv] {done:2d}/{len(rows)} {rec['track']} {rec['id']} "
                        f"turns={rec['turns']} z0={rec['zero_baseline']['score']:.3f} | "
                        f"t1={rec['turn1']['score']:.3f}({int(rec['turn1']['passed'])}) -> "
                        f"fin={rec['final']['score']:.3f}({int(rec['final']['passed'])}) "
                        f"lift={rec['final']['lift']:+.3f} ({rec['elapsed_s']}s)",
                        flush=True,
                    )

        # Deduplicate & write deterministically in eval order
        by_id = {r["id"]: r for r in results}
        ordered = [by_id[str(r["id"])] for r in rows if str(r["id"]) in by_id]
        with results_file.open("w", encoding="utf-8") as fh:
            for r in ordered:
                fh.write(json.dumps(r) + "\n")

        by_track_rows: dict[str, list[dict[str, Any]]] = {}
        for r in ordered:
            by_track_rows.setdefault(r["track"], []).append(r)

        summary: dict[str, Any] = {
            "label": label,
            "model": model,
            "checkpoint": checkpoint,
            "eval_path": str(eval_path),
            "eval_sha256": eval_sha,
            "num_logit_scale": float(num_logit_scale),
            "max_turns": int(max_turns),
            "update_mode": update_mode,
            "stop_on_pass": bool(stop_on_pass),
            "oracle_smoke": bool(oracle_smoke),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "overall": _aggregate_records(ordered),
            "by_track": {k: _aggregate_records(v) for k, v in sorted(by_track_rows.items())},
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        scoreboard_md = build_scoreboard_markdown(summary, ordered)
        (output_dir / "scoreboard.md").write_text(scoreboard_md, encoding="utf-8")

        ov = summary["overall"]
        print(
            f"[eval-clnv] DONE {label}: "
            f"z0={ov['zero_baseline']['mean_score']:.3f} (pass {ov['zero_baseline']['pass_rate']*100:.1f}%) | "
            f"t1={ov['turn1']['mean_score']:.3f} (pass {ov['turn1']['pass_rate']*100:.1f}%, beats_z0={ov['turn1']['beats_zero']}) | "
            f"final={ov['final']['mean_score']:.3f} (pass {ov['final']['pass_rate']*100:.1f}%, "
            f"lift={ov['final']['mean_lift']:+.3f}, pos_lift={ov['final']['positive_lift_rate']*100:.1f}%, "
            f"beats_z0={ov['final']['beats_zero']}) -> {output_dir}",
            flush=True,
        )
        return summary
    finally:
        if sc is not None:
            try:
                sc.close("success", f"eval-clnv-{label}").result()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="closed-loop-num-visual")
    ap.add_argument("--num-logit-scale", type=float, default=0.2)
    ap.add_argument("--max-turns", type=int, default=2)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--update-mode", choices=["residual", "absolute"], default="residual")
    ap.add_argument("--no-stop-on-pass", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--oracle-smoke", action="store_true")
    args = ap.parse_args(argv)

    evaluate_closed_loop_num_visual(
        model=args.model,
        eval_path=args.eval,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        label=args.label,
        num_logit_scale=args.num_logit_scale,
        max_turns=args.max_turns,
        max_ctx=args.max_ctx,
        effort=args.effort,
        update_mode=args.update_mode,
        stop_on_pass=not args.no_stop_on_pass,
        concurrency=args.concurrency,
        limit=args.limit,
        resume=args.resume,
        oracle_smoke=args.oracle_smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
