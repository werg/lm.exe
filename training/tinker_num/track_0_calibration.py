"""Track 0 — Numerical I/O Calibration Warmstart (`tinker_num`).

Because Tinker's LoRA adapts LLM `attn`, `mlp`, and `unembed` (leaving the vision encoder
and `embed_tokens` frozen), a cheap calibration warmstart directly aligns:
  1. `calib_visual_readback` (1 readout token = up to 16 floats):
     Input: Calibrated `divergent_log` visual tensor-image (`ImageChunk`) of a real empirical
            SPD matrix `A` or real dataset matrix `X`.
     Output: Exact diagonal / selected row / column means & stds via `log_odds_head`!
     -> Teaches the LLM's `attn`/`mlp`/`unembed` LoRAs to decode the frozen ViT's heatmap
        patch embeddings into accurate continuous floats.
  2. `calib_visual_spectral` (1 readout token = up to 16 floats):
     Input: Visual tensor-image (`ImageChunk`) of a real empirical SPD matrix `A` (n x n).
     Output: Sorted `log(eigvals(A))` in 1 readout token!
     -> Teaches global 2D spectral perception over visual matrix heatmaps.
  3. `calib_q10_decode` (1 readout token = up to 16 floats):
     Input: 1.00-token-per-float `q10(...)` quantized stream of a real vector (NO decimal array!).
     Output: Exact dequantized continuous vector (or standardized z-score / cumulative mean)
             via `log_odds_head`!
     -> Directly calibrates Inkling-2-Mini's frozen `"000"`..`"999"` numerical input tokens
        against the continuous `log_odds_head` output head.

100% REAL DATA ONLY: strictly sourced from `runs/tinker-num-real-data/linalg_qp_real.json`
and `runs/tinker-num-real-data/ml_manifest.json` with strict train/eval dataset disjointness.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from .log_odds_head import LogOddsReadoutSpec
from .scalar_token_codec import encode_floats_q10
from .tensor_image_codec import encode_named_tensors_to_sheet, format_tensor_sheet_header
from .track_a_linalg_qp import REAL_LINALG_QP_PATH
from .track_d_ml import REAL_ML_MANIFEST_PATH


@dataclass(frozen=True)
class Track0Task:
    task_id: str
    subtrack: str  # "calib_visual_readback" | "calib_visual_spectral" | "calib_q10_decode"
    dim: int
    prompt: str
    target_vec: np.ndarray             # [dim] exact continuous target
    scale: float                       # characteristic magnitude for scale-invariant loss/metrics
    source_dataset: str = ""
    input_image: Image.Image | None = None

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        slots = max(1, math.ceil(self.dim / 16))
        return LogOddsReadoutSpec(num_slots=slots, floats_per_slot=16, output_dim=self.dim)


def _load_real_matrices(split: str) -> list[dict[str, Any]]:
    if not REAL_LINALG_QP_PATH.is_file():
        raise FileNotFoundError(
            f"Real Track A dataset not found at {REAL_LINALG_QP_PATH}. "
            "Run tools/harvest-tinker-num-real-data.py first."
        )
    payload = json.loads(REAL_LINALG_QP_PATH.read_text(encoding="utf-8"))
    rows = [p for p in payload.get("problems", []) if p.get("split") == split]
    if not rows:
        raise ValueError(f"No real linalg problems found for split={split!r}")
    return rows


def _load_real_ml_tables(split: str) -> list[tuple[str, np.ndarray]]:
    if not REAL_ML_MANIFEST_PATH.is_file():
        return []
    manifest = json.loads(REAL_ML_MANIFEST_PATH.read_text(encoding="utf-8"))
    base_dir = REAL_ML_MANIFEST_PATH.parent
    out: list[tuple[str, np.ndarray]] = []
    for entry in manifest.get("datasets", []):
        if entry.get("split") != split:
            continue
        p = base_dir / entry["npz_relpath"]
        if not p.is_file():
            continue
        with np.load(p) as d:
            X = d["X"].astype(np.float32)
        if X.ndim == 2 and X.shape[0] >= 8 and X.shape[1] >= 2:
            out.append((str(entry["name"]), X))
    return out


def generate_track_0_tasks(
    *,
    num_per_subtrack: int = 12,
    seed: int = 100,
    split: str = "train",
) -> list[Track0Task]:
    """Generate 100% real-data visual-readback & q10-scalar calibration tasks."""
    rng = np.random.default_rng(seed + (0 if split == "train" else 70707))
    mats = _load_real_matrices(split)
    perm = rng.permutation(len(mats))
    mats = [mats[int(i)] for i in perm]
    ml_tables = _load_real_ml_tables(split)
    if ml_tables:
        tperm = rng.permutation(len(ml_tables))
        ml_tables = [ml_tables[int(i)] for i in tperm]

    tasks: list[Track0Task] = []

    # 1. `calib_visual_readback`: Read exact diagonal / row / feature stats from a visual heatmap
    for idx in range(num_per_subtrack):
        use_ml = bool(ml_tables) and (idx % 3 == 2)
        if use_ml:
            ds_name, X_full = ml_tables[idx % len(ml_tables)]
            # Globally standardize X_full first so target stats live cleanly in O(1) for log-odds readout,
            # then slice a distinct random row window & feature subset!
            mu_all = np.mean(X_full, axis=0, keepdims=True)
            sd_all = np.std(X_full, axis=0, keepdims=True)
            sd_all = np.where(sd_all < 1e-6, 1.0, sd_all)
            X_std = ((X_full - mu_all) / sd_all).astype(np.float32)
            d = min(8, X_std.shape[1])
            n_win = min(32, max(12, X_std.shape[0] // 2))
            row_sel = rng.choice(X_std.shape[0], size=min(n_win, X_std.shape[0]), replace=False)
            col_sel = (
                np.arange(d)
                if idx < len(ml_tables) * 3 or X_std.shape[1] <= d
                else np.sort(rng.choice(X_std.shape[1], size=d, replace=False))
            )
            X = X_std[row_sel][:, col_sel]
            sheet, meta = encode_named_tensors_to_sheet([("X", X)], sheet_size=128)
            hdr = format_tensor_sheet_header(meta)
            means = np.mean(X, axis=0).astype(np.float32)
            stds = np.std(X, axis=0).astype(np.float32)
            tgt = np.concatenate([means, stds], axis=0).astype(np.float32)
            scale = max(float(np.std(X)), float(np.max(np.abs(tgt))), 0.25)
            prompt = (
                f"Visual Tensor-Image Calibration (standardized dataset '{ds_name}', shape {X.shape[0]}x{d}):\n"
                f"{hdr}\n"
                f"From the visual heatmap of matrix X alone, read out the {d} column means followed by "
                f"the {d} column standard deviations ({len(tgt)} floats) in 1 numerical readout token."
            )
            tasks.append(Track0Task(
                task_id=f"track0-{split}-visread-ml-{idx:03d}-{ds_name}",
                subtrack="calib_visual_readback",
                dim=int(len(tgt)),
                prompt=prompt,
                target_vec=tgt,
                scale=scale,
                source_dataset=ds_name,
                input_image=sheet,
            ))
        else:
            p = mats[idx % len(mats)]
            A = np.array(p["A"], dtype=np.float32)
            b = np.array(p["b"], dtype=np.float32)
            n = int(p["dim"])
            ds_name = str(p.get("source_dataset", ""))
            sheet, meta = encode_named_tensors_to_sheet([("A", A), ("b", b[:, None])], sheet_size=128)
            hdr = format_tensor_sheet_header(meta)
            if idx % 2 == 0:
                tgt = np.diag(A).astype(np.float32)
                ask = f"the diagonal entries diag(A) ({n} floats)"
            else:
                row_i = int(idx % n)
                tgt = A[row_i].astype(np.float32)
                ask = f"row {row_i} of matrix A, A[{row_i}, :] ({n} floats)"
            scale = max(float(np.max(np.abs(A))), 0.25)
            prompt = (
                f"Visual Tensor-Image Readback Calibration (real matrix '{ds_name}', {n}x{n}):\n"
                f"{hdr}\n"
                f"No decimal entries are printed. Decode {ask} directly from the calibrated visual heatmap "
                f"into 1 numerical readout token."
            )
            tasks.append(Track0Task(
                task_id=f"track0-{split}-visread-mat-{idx:03d}-{ds_name}",
                subtrack="calib_visual_readback",
                dim=n,
                prompt=prompt,
                target_vec=tgt,
                scale=scale,
                source_dataset=ds_name,
                input_image=sheet,
            ))

    # 2. `calib_visual_spectral`: Predict sorted log-eigenvalues of real SPD matrix A from its heatmap
    for idx in range(num_per_subtrack):
        p = mats[(idx + num_per_subtrack) % len(mats)]
        A = np.array(p["A"], dtype=np.float32)
        n = int(p["dim"])
        ds_name = str(p.get("source_dataset", ""))
        eigvals = np.linalg.eigvalsh(0.5 * (A + A.T))
        log_eigs = np.log(np.clip(eigvals, 1e-4, None)).astype(np.float32)
        sheet, meta = encode_named_tensors_to_sheet([("A", A)], sheet_size=128)
        hdr = format_tensor_sheet_header(meta)
        scale = max(float(np.std(log_eigs)), float(np.max(np.abs(log_eigs))), 0.5)
        prompt = (
            f"Visual Matrix Spectral Calibration (real SPD matrix '{ds_name}', {n}x{n}):\n"
            f"{hdr}\n"
            f"From the visual tensor-image of symmetric positive-definite matrix A, estimate its {n} "
            f"log-eigenvalues ln(lambda_1) <= ... <= ln(lambda_{n}) in ascending order via 1 numerical readout token."
        )
        tasks.append(Track0Task(
            task_id=f"track0-{split}-visspec-{idx:03d}-{ds_name}",
            subtrack="calib_visual_spectral",
            dim=n,
            prompt=prompt,
            target_vec=log_eigs,
            scale=scale,
            source_dataset=ds_name,
            input_image=sheet,
        ))

    # 3. `calib_q10_decode`: 1-token-per-float `q10(...)` stream -> exact continuous floats or transform
    for idx in range(num_per_subtrack):
        p = mats[(idx + 2 * num_per_subtrack) % len(mats)]
        n = int(p["dim"])
        ds_name = str(p.get("source_dataset", ""))
        vec = np.array(p["b"] if idx % 2 == 0 else p["x_star"], dtype=np.float32)
        mode = "linear" if idx % 3 != 2 else "symlog"
        q10_str, _ = encode_floats_q10(vec, name="v", mode=mode)
        op_kind = idx % 3
        if op_kind == 0:
            tgt = vec.copy()
            op_desc = "dequantize v directly into its continuous float values"
        elif op_kind == 1:
            mu = float(np.mean(vec))
            sd = max(float(np.std(vec)), 1e-3)
            tgt = ((vec - mu) / sd).astype(np.float32)
            op_desc = "dequantize v and output its z-score standardized vector (v - mean(v)) / std(v)"
        else:
            tgt = (np.cumsum(vec) / np.arange(1, n + 1, dtype=np.float32)).astype(np.float32)
            op_desc = "dequantize v and output its running prefix averages [v0, (v0+v1)/2, ...]"
        scale = max(float(np.std(tgt)), float(np.max(np.abs(tgt))), 0.25)
        prompt = (
            f"1-Token Quantized Scalar Calibration (`q10`, real vector '{ds_name}', dim={n}):\n"
            f"Format: q10(name,mode,shape,[p0,p1]):DDD...; where each 3-digit token 000..999 encodes 1 float.\n"
            f"{q10_str}\n"
            f"Task: {op_desc} ({n} continuous floats) in 1 numerical readout token."
        )
        tasks.append(Track0Task(
            task_id=f"track0-{split}-q10dec-{idx:03d}-{ds_name}",
            subtrack="calib_q10_decode",
            dim=n,
            prompt=prompt,
            target_vec=tgt,
            scale=scale,
            source_dataset=ds_name,
            input_image=None,
        ))

    return tasks


def compute_track_0_loss(
    z_pred: torch.Tensor,
    task: Track0Task,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scale-normalized MSE + Huber/L1 loss for Track 0 calibration tasks."""
    pred = z_pred[: task.dim]
    tgt = torch.from_numpy(task.target_vec).to(dtype=pred.dtype, device=pred.device)
    inv_s = 1.0 / max(float(task.scale), 1e-3)
    diff_norm = (pred - tgt) * inv_s
    mse_norm = torch.mean(diff_norm ** 2)
    l1_norm = torch.mean(torch.abs(diff_norm))
    loss = mse_norm + 0.25 * l1_norm
    with torch.no_grad():
        rmse = float(torch.sqrt(torch.mean((pred - tgt) ** 2)).item())
        nrmse = float(torch.sqrt(mse_norm.clamp_min(0.0)).item())
        max_err = float(torch.max(torch.abs(pred - tgt)).item())
    return loss, {
        "rmse": rmse,
        "nrmse": nrmse,
        "max_abs_err": max_err,
    }


def compute_track_0_rl_reward(z_pred: torch.Tensor, task: Track0Task) -> float:
    """Bounded [0, 1] calibration fidelity reward."""
    with torch.no_grad():
        loss, m = compute_track_0_loss(z_pred, task)
        if not math.isfinite(float(loss.item())):
            return 0.0
        return float(math.exp(-max(0.0, 1.5 * m["nrmse"])))
