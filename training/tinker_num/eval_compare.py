#!/usr/bin/env python3
"""Apples-to-apples evaluator comparing the Differentiable Log-Odds Head (`1-4 tokens`)
against standard autoregressive decimal text-token generation on Tracks A, B, and C.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import torch

from .track_0_calibration import Track0Task, compute_track_0_loss
from .track_a_linalg_qp import TrackATask, compute_track_a_loss
from .track_b_ode_pde import CHEB_MODES, TrackBTask, compute_track_b_loss
from .track_c_vision_graphics import TrackCTask, compute_track_c_loss
from .track_d_ml import TrackDTask, compute_track_d_loss
from .track_e_weight_space import TrackETask, compute_track_e_loss
from .track_f_3d import TrackFTask, compute_track_f_loss
from .track_gh_faster_than_classical import (
    TrackGTask,
    TrackHTask,
    compute_track_g_loss,
    compute_track_h_loss,
)


_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def parse_text_float_vector(text: str, expected_dim: int) -> np.ndarray | None:
    """Parse a JSON array (or fallback float sequence) from a text-token model response."""
    # Prefer the last JSON array block if present
    bracket_matches = re.findall(r"\[[^\[\]]+\]", text)
    for block in reversed(bracket_matches):
        try:
            arr = json.loads(block)
            if isinstance(arr, list) and len(arr) >= expected_dim and all(isinstance(v, (int, float)) for v in arr[:expected_dim]):
                return np.array([float(v) for v in arr[:expected_dim]], dtype=np.float32)
        except Exception:
            continue
    nums = _FLOAT_RE.findall(text)
    if len(nums) >= expected_dim:
        try:
            return np.array([float(v) for v in nums[-expected_dim:]], dtype=np.float32)
        except Exception:
            return None
    return None


def evaluate_text_baseline_response(task: Any, response_text: str, generated_tokens: int) -> dict[str, Any]:
    """Grade an autoregressive text response using the exact same physics/graphics verifier."""
    dim = task.readout_spec.effective_dim
    vec = parse_text_float_vector(response_text, dim)
    if vec is None or not np.all(np.isfinite(vec)):
        return {
            "task_id": task.task_id,
            "parsed": False,
            "generated_tokens": int(generated_tokens),
            "loss": float("nan"),
            "metrics": {},
        }
    t_vec = torch.from_numpy(vec)
    with torch.no_grad():
        if isinstance(task, Track0Task):
            loss, metrics = compute_track_0_loss(t_vec, task)
        elif isinstance(task, TrackATask):
            loss, metrics = compute_track_a_loss(t_vec, task)
        elif isinstance(task, TrackBTask):
            loss, metrics = compute_track_b_loss(t_vec, task)
        elif isinstance(task, TrackCTask):
            loss, metrics = compute_track_c_loss(t_vec, task)
        elif isinstance(task, TrackDTask):
            loss, metrics = compute_track_d_loss(t_vec, task)
        elif isinstance(task, TrackETask):
            loss, metrics = compute_track_e_loss(t_vec, task)
        elif isinstance(task, TrackFTask):
            loss, metrics = compute_track_f_loss(t_vec, task)
        elif isinstance(task, TrackGTask):
            loss, metrics = compute_track_g_loss(t_vec, task)
        elif isinstance(task, TrackHTask):
            loss, metrics = compute_track_h_loss(t_vec, task)
        else:
            raise TypeError(f"Unsupported task type: {type(task)}")
    return {
        "task_id": task.task_id,
        "parsed": True,
        "generated_tokens": int(generated_tokens),
        "loss": float(loss.item()),
        "metrics": metrics,
    }


def format_comparison_markdown(
    diff_head_summary: dict[str, dict[str, float]],
    text_baseline_summary: dict[str, dict[str, float]] | None = None,
) -> str:
    """Render a compact Markdown scoreboard comparing Continuous Head vs Text Baseline."""
    lines = [
        "# Differentiable Numerical Computing Prototype Scoreboard (`tinker_num`)",
        "",
        "| Subtrack | Continuous Head Tokens | Floats | Continuous Loss | Key Metric | Text Baseline Tokens | Text Loss | Token Compression |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for sub, ds in sorted(diff_head_summary.items()):
        c_tok = int(round(ds.get("readout_tokens", 1)))
        c_dim = int(round(ds.get("continuous_floats", 0)))
        c_loss = ds.get("loss", float("nan"))
        if "ssim" in ds:
            km = f"SSIM={ds['ssim']:.3f}, L1={ds.get('pixel_l1', 0):.4f}"
        elif "traj_rmse" in ds:
            km = f"RMSE={ds['traj_rmse']:.4f}, ODE={ds.get('ode_residual', 0):.4f}"
        elif "kkt_residual" in ds:
            km = f"KKT={ds['kkt_residual']:.4f}, err={ds.get('max_abs_err', 0):.4f}"
        elif "source_nrmse" in ds:
            km = f"srcNRMSE={ds['source_nrmse']:.4f}, uRMSE={ds.get('u_rmse', 0):.4f}"
        elif "ee_err" in ds:
            km = f"eeErr={ds['ee_err']:.4f}, obsPen={ds.get('obstacle_pen', 0):.4f}"
        elif "cut_ratio" in ds:
            km = f"cutRatio={ds['cut_ratio']:.4f}"
        elif "elbo" in ds:
            km = f"ELBO={ds['elbo']:.4f}"
        elif "bode_rmse_db" in ds:
            km = f"BodeRMSE={ds['bode_rmse_db']:.3f}dB"
        else:
            km = f"res={ds.get('rel_residual', 0):.4f}, err={ds.get('max_abs_err', 0):.4f}"
        if text_baseline_summary and sub in text_baseline_summary:
            ts = text_baseline_summary[sub]
            t_tok = ts.get("generated_tokens", float("nan"))
            t_loss = ts.get("loss", float("nan"))
            comp = f"{t_tok / max(1, c_tok):.1f}x" if np.isfinite(t_tok) else "—"
            t_tok_s = f"{t_tok:.0f}" if np.isfinite(t_tok) else "—"
            t_loss_s = f"{t_loss:.4f}" if np.isfinite(t_loss) else "—"
        else:
            t_tok_s, t_loss_s, comp = "—", "—", "—"
        lines.append(f"| `{sub}` | {c_tok} | {c_dim} | {c_loss:.4f} | {km} | {t_tok_s} | {t_loss_s} | {comp} |")
    return "\n".join(lines) + "\n"
