#!/usr/bin/env python3
"""Stage 8B (Engine 2) External-GPU & CPU-E2E Continuous Tensor I/O on Open-Weights `Inkling-2-Mini`.

Architecture (inspired by `@latakian_`'s Layer-5 pre-loop Ridge patching + our Engine-1 findings):
  1. **Base + Exported `lm.exe` Tinker LoRA (or Tiny Looped Causal Transformer in `--mock-cpu-e2e`)**:
     Loads Apache-2.0 `Inkling-2-Mini` (~20 GB, 24 physical layers: 6 pre-loop L0..L5,
     12 middle layers looped 3x L6..L17, 6 post-loop L18..L23) + optional gated Stage 8A Tinker LoRA.
  2. **`L5ContinuousInputBus` (Zero-Quantization Continuous Inputs)**:
     Registers a PyTorch forward hook on **Layer 5 (`L5`)**, right BEFORE the 3x recurrent loop,
     replacing `K` placeholder token slots (`K = 4..16`) with `proj(enc(raw_fp32_tensor))`.
     **Phase 1** uses `@latakian_`-style **exact closed-form Ridge initialization**
     (`bus.init_from_ridge(X_enc_train, Y_l5_from_text_summary)` + `head.init_from_ridge(...)`,
     zero gradients!) before **Phase 2** end-to-end differentiable solver fine-tuning.
  3. **`Fp32ContinuousReadoutHead` (Zero-Softmax Continuous Outputs)**:
     Clean fp32 `nn.Linear` / residual-MLP head reading `h_last` across `M` readout slots
     (zero 200K vocab softmax bottleneck).
  4. **Unrolled Differentiable Solver-in-the-Loop + Exact Residual Certification**:
     Feeds continuous warm-start `x_0` and learned preconditioner / step parameters directly through
     `T` differentiable PyTorch solver steps (`unrolled_preconditioned_cg` for SPD `Ax = b`,
     `unrolled_fista_box_qp` for convex Box-QP), backpropagating exact residuals through the
     frozen 3x looped backbone with `clip_grad_norm_(1.0)`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. Layer-5 Pre-Loop Continuous Input Bus (`@latakian_`-style Ridge -> Finetune)
# ---------------------------------------------------------------------------


def _solve_ridge_centered(
    X: torch.Tensor,
    Y: torch.Tensor,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 Ridge `Y ~= X @ W + b` using primal (d <= n) or dual/Woodbury (d > n) identity."""
    n, d = X.shape
    x_mean = X.mean(dim=0, keepdim=True)
    y_mean = Y.mean(dim=0, keepdim=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    if d <= n:
        eye_d = torch.eye(d, dtype=torch.float64, device=X.device)
        W = torch.linalg.solve(Xc.T @ Xc + lam * eye_d, Xc.T @ Yc)  # [d, d_out]
    else:
        # Exact Sherman-Morrison-Woodbury identity: (Xc^T Xc + lam I_d)^-1 Xc^T Yc == Xc^T (Xc Xc^T + lam I_n)^-1 Yc
        eye_n = torch.eye(n, dtype=torch.float64, device=X.device)
        dual = torch.linalg.solve(Xc @ Xc.T + lam * eye_n, Yc)  # [n, d_out]
        W = Xc.T @ dual  # [d, d_out]
    b = (y_mean - x_mean @ W).squeeze(0)  # [d_out]
    return W, b


def fit_closed_form_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    lambdas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fit closed-form Ridge `Y ~= X @ W^T + b` with train-only K-fold CV over `lambdas`.

    Automatically uses the exact dual/Woodbury formulation when `d_in > N` so high-dimensional
    encoders (e.g. `d_in=4288` or `d_model*4=16384`) solve in milliseconds with minimal RAM.

    Args:
      X: `[N, d_in]` encoder features (fp32/fp64).
      Y: `[N, d_out]` target L5 states or continuous outputs.
    Returns:
      `(weight [d_out, d_in], bias [d_out], best_lambda)`.
    """
    Xd = X.detach().to(torch.float64)
    Yd = Y.detach().to(torch.float64)
    n, _d_in = Xd.shape

    best_lam = float(lambdas[0])
    if n >= 6 and len(lambdas) > 1:
        k_folds = min(5, max(2, n // 3))
        best_err = float("inf")
        idx = torch.arange(n, device=Xd.device)
        for lam in lambdas:
            errs: list[float] = []
            for f in range(k_folds):
                val_mask = (idx % k_folds) == f
                tr_mask = ~val_mask
                W_fold, b_fold = _solve_ridge_centered(Xd[tr_mask], Yd[tr_mask], float(lam))
                pred = Xd[val_mask] @ W_fold + b_fold
                errs.append(float(((pred - Yd[val_mask]) ** 2).mean().item()))
            m_err = float(np.mean(errs))
            if m_err < best_err:
                best_err = m_err
                best_lam = float(lam)

    W_full, b_full = _solve_ridge_centered(Xd, Yd, best_lam)
    weight = W_full.T.contiguous().to(X.dtype)  # [d_out, d_in]
    bias = b_full.contiguous().to(X.dtype)       # [d_out]
    return weight, bias, best_lam


class L5ContinuousInputBus(nn.Module):
    """Projects a continuous numerical feature vector `x in R^{d_in}` into `K` Layer-5 slots `[B, K, d_model]`."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        *,
        num_slots: int = 4,
        use_residual_mlp: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_model = int(d_model)
        self.num_slots = int(num_slots)
        self.linear = nn.Linear(self.d_in, self.num_slots * self.d_model, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.use_residual_mlp = bool(use_residual_mlp)
        if self.use_residual_mlp:
            hidden = min(512, max(128, self.d_in // 4))
            self.res_mlp = nn.Sequential(
                nn.LayerNorm(self.d_in),
                nn.Linear(self.d_in, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.num_slots * self.d_model),
            )
            # Zero-init final residual layer so Ridge init is preserved exactly at step 0!
            nn.init.zeros_(self.res_mlp[-1].weight)
            nn.init.zeros_(self.res_mlp[-1].bias)
        else:
            self.res_mlp = None

    @torch.no_grad()
    def init_from_ridge(
        self,
        X_enc: torch.Tensor,
        Y_l5_slots: torch.Tensor,
        *,
        lambdas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    ) -> float:
        """Initialize `self.linear` via exact closed-form Ridge onto target L5 hidden states `[N, K, d_model]`."""
        if Y_l5_slots.ndim == 3:
            Y_flat = Y_l5_slots.reshape(Y_l5_slots.shape[0], -1)
        else:
            Y_flat = Y_l5_slots
        w, b, best_lam = fit_closed_form_ridge(X_enc, Y_flat, lambdas=lambdas)
        self.linear.weight.copy_(w.to(self.linear.weight.device, self.linear.weight.dtype))
        self.linear.bias.copy_(b.to(self.linear.bias.device, self.linear.bias.dtype))
        return best_lam

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        out = self.linear(x_enc)
        if self.res_mlp is not None:
            out = out + self.res_mlp(x_enc)
        return out.view(x_enc.shape[0], self.num_slots, self.d_model)


class L5CaptureHookManager:
    """Context-managed PyTorch forward hook capturing Layer-5 hidden states for Phase 1 Ridge init."""

    def __init__(self, target_layer: nn.Module) -> None:
        self.target_layer = target_layer
        self._handle: Any = None
        self.captured: torch.Tensor | None = None

    def _hook(self, _module: nn.Module, _inp: Any, output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        self.captured = hidden.detach().to(torch.float32)
        return output

    def __enter__(self) -> "L5CaptureHookManager":
        self._handle = self.target_layer.register_forward_hook(self._hook)
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class L5PatchHookManager:
    """Context-managed PyTorch forward hook patching `K` placeholder slots right after Layer 5."""

    def __init__(self, target_layer: nn.Module) -> None:
        self.target_layer = target_layer
        self._handle: Any = None
        self._pending_slots: torch.Tensor | None = None
        self._pending_positions: torch.Tensor | None = None

    def set_patch(self, slot_states: torch.Tensor, slot_positions: torch.Tensor) -> None:
        """Schedule `slot_states [B, K, d_model]` to overwrite `hidden[:, slot_positions, :]` on next forward."""
        self._pending_slots = slot_states
        self._pending_positions = slot_positions

    def clear_patch(self) -> None:
        self._pending_slots = None
        self._pending_positions = None

    def _hook(self, _module: nn.Module, _inp: Any, output: Any) -> Any:
        if self._pending_slots is None or self._pending_positions is None:
            return output
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        patched = hidden.clone()
        slots = self._pending_slots.to(dtype=hidden.dtype, device=hidden.device)
        pos = self._pending_positions.to(device=hidden.device)
        if pos.ndim == 1:
            patched[:, pos, :] = slots
        else:
            b_idx = torch.arange(hidden.shape[0], device=hidden.device).unsqueeze(1)
            patched[b_idx, pos, :] = slots
        if is_tuple:
            return (patched, *output[1:])
        return patched

    def __enter__(self) -> "L5PatchHookManager":
        self._handle = self.target_layer.register_forward_hook(self._hook)
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.clear_patch()


# ---------------------------------------------------------------------------
# 2. Native fp32 Continuous Readout Head (Zero Vocab-Softmax Bottleneck)
# ---------------------------------------------------------------------------


class Fp32ContinuousReadoutHead(nn.Module):
    """Reads `h_last` across `M` readout slots `[B, M, d_model]` -> exact unbounded fp32 `[B, d_out]`."""

    def __init__(self, d_model: int, d_out: int, *, num_readout_slots: int = 4, hidden_dim: int = 0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_out = int(d_out)
        self.num_readout_slots = int(num_readout_slots)
        in_dim = self.d_model * self.num_readout_slots
        self.norm = nn.LayerNorm(in_dim)
        self.linear = nn.Linear(in_dim, self.d_out, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        if hidden_dim > 0:
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.d_out),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        else:
            self.mlp = None

    @torch.no_grad()
    def init_from_ridge(
        self,
        H_last: torch.Tensor,
        Y_target: torch.Tensor,
        *,
        lambdas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    ) -> float:
        flat = self.norm(H_last.reshape(H_last.shape[0], -1).to(torch.float32))
        w, b, best_lam = fit_closed_form_ridge(flat, Y_target.to(torch.float32), lambdas=lambdas)
        self.linear.weight.copy_(w.to(self.linear.weight.device, self.linear.weight.dtype))
        self.linear.bias.copy_(b.to(self.linear.bias.device, self.linear.bias.dtype))
        return best_lam

    def forward(self, h_last_slots: torch.Tensor) -> torch.Tensor:
        flat = self.norm(h_last_slots.reshape(h_last_slots.shape[0], -1).to(torch.float32))
        out = self.linear(flat)
        if self.mlp is not None:
            out = out + self.mlp(flat)
        return out


# ---------------------------------------------------------------------------
# 3. Unrolled Differentiable Solvers-in-the-Loop (Preconditioned CG / FISTA)
# ---------------------------------------------------------------------------


def unrolled_preconditioned_cg(
    A: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
    log_m_inv_diag: torch.Tensor,
    *,
    num_steps: int = 4,
    eps: float = 1e-10,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Preconditioned Conjugate Gradient (`M^{-1} = diag(exp(clamp(log_m_inv_diag)))`).

    Backpropagates exact residual loss `||A x_T - b|| / ||b||` into BOTH warm-start `x0`
    AND learned diagonal preconditioner `log_m_inv_diag`. Supports variable-dimension padded
    batches cleanly via optional `mask [B, max_dim]`.
    """
    m_inv = torch.exp(log_m_inv_diag.clamp(-12.0, 12.0))
    if mask is not None:
        m_inv = m_inv * mask
        x = x0 * mask
    else:
        x = x0
    r = b - torch.bmm(A, x.unsqueeze(-1)).squeeze(-1)
    if mask is not None:
        r = r * mask
    z = m_inv * r
    p = z
    rz = (r * z).sum(dim=-1, keepdim=True)
    for _ in range(int(num_steps)):
        Ap = torch.bmm(A, p.unsqueeze(-1)).squeeze(-1)
        if mask is not None:
            Ap = Ap * mask
        pAp = (p * Ap).sum(dim=-1, keepdim=True).clamp_min(eps)
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if mask is not None:
            x = x * mask
            r = r * mask
        z = m_inv * r
        rz_new = (r * z).sum(dim=-1, keepdim=True)
        beta = rz_new / rz.clamp_min(eps)
        p = z + beta * p
        rz = rz_new
    res = torch.bmm(A, x.unsqueeze(-1)).squeeze(-1) - b
    if mask is not None:
        res = res * mask
    rel_res = torch.linalg.norm(res, dim=-1) / torch.linalg.norm(b, dim=-1).clamp_min(1e-8)
    return x, rel_res


def unrolled_fista_box_qp(
    Q: torch.Tensor,
    c: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    x0: torch.Tensor,
    log_step: torch.Tensor,
    *,
    num_steps: int = 5,
    kkt_step: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable projected FISTA for `min_{l <= x <= u} 0.5 x^T Q x + c^T x`.

    When `kkt_step [B]` (e.g. fixed `1 / L`) is supplied, computes the cheat-proof canonical
    KKT projected-gradient residual `||x_T - P_{[l,u]}(x_T - kkt_step * (Q x_T + c))||_2`.
    """
    step = torch.exp(log_step.clamp(-12.0, 4.0)).unsqueeze(-1)
    x = torch.clamp(x0, lower, upper)
    if mask is not None:
        x = x * mask
    y = x
    t = 1.0
    for _ in range(int(num_steps)):
        grad = torch.bmm(Q, y.unsqueeze(-1)).squeeze(-1) + c
        if mask is not None:
            grad = grad * mask
        x_next = torch.clamp(y - step * grad, lower, upper)
        if mask is not None:
            x_next = x_next * mask
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
    grad_final = torch.bmm(Q, x.unsqueeze(-1)).squeeze(-1) + c
    if mask is not None:
        grad_final = grad_final * mask
    ref_step = step if kkt_step is None else kkt_step.unsqueeze(-1)
    kkt_vec = x - torch.clamp(x - ref_step * grad_final, lower, upper)
    if mask is not None:
        kkt_vec = kkt_vec * mask
    kkt = torch.linalg.norm(kkt_vec, dim=-1)
    return x, kkt


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    return np.sign(arr) * np.log1p(np.abs(arr))


def encode_spd_system_features(A: np.ndarray, b: np.ndarray, *, max_dim: int = 16) -> np.ndarray:
    """Compact fixed-size fp32 feature encoder for SPD linear system `(A, b)` (zero tokenization!)."""
    n = A.shape[0]
    pad_A = np.zeros((max_dim, max_dim), dtype=np.float32)
    pad_b = np.zeros((max_dim,), dtype=np.float32)
    pad_A[:n, :n] = _signed_log1p(A[:max_dim, :max_dim].astype(np.float32))
    pad_b[:n] = _signed_log1p(b[:max_dim].astype(np.float32))
    eigvals = np.linalg.eigvalsh(A).astype(np.float32)
    pad_eig = np.zeros((max_dim,), dtype=np.float32)
    pad_eig[: min(n, max_dim)] = np.log1p(np.abs(eigvals[:max_dim]))
    diag_inv = np.zeros((max_dim,), dtype=np.float32)
    diag_inv[:n] = np.log(1.0 / np.maximum(np.abs(np.diag(A)[:max_dim]), 1e-8)).astype(np.float32)
    return np.concatenate([pad_A.reshape(-1), pad_b, pad_eig, diag_inv], axis=0)


def encode_box_qp_features(
    Q: np.ndarray,
    c: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_dim: int = 32,
) -> np.ndarray:
    """Compact fixed-size fp32 feature encoder for convex Box-QP `(Q, c, lower, upper)`."""
    n = Q.shape[0]
    pad_Q = np.zeros((max_dim, max_dim), dtype=np.float32)
    pad_c = np.zeros((max_dim,), dtype=np.float32)
    pad_l = np.zeros((max_dim,), dtype=np.float32)
    pad_u = np.zeros((max_dim,), dtype=np.float32)
    pad_Q[:n, :n] = _signed_log1p(Q[:max_dim, :max_dim].astype(np.float32))
    pad_c[:n] = _signed_log1p(c[:max_dim].astype(np.float32))
    pad_l[:n] = _signed_log1p(lower[:max_dim].astype(np.float32))
    pad_u[:n] = _signed_log1p(upper[:max_dim].astype(np.float32))
    eigvals = np.linalg.eigvalsh(Q).astype(np.float32)
    pad_eig = np.zeros((max_dim,), dtype=np.float32)
    pad_eig[: min(n, max_dim)] = np.log1p(np.abs(eigvals[:max_dim]))
    diag_inv = np.zeros((max_dim,), dtype=np.float32)
    diag_inv[:n] = np.log(1.0 / np.maximum(np.abs(np.diag(Q)[:max_dim]), 1e-8)).astype(np.float32)
    return np.concatenate([pad_Q.reshape(-1), pad_c, pad_l, pad_u, pad_eig, diag_inv], axis=0)


# ---------------------------------------------------------------------------
# 4. Real-OSS Continuous Tensor Dataset Loader
# ---------------------------------------------------------------------------


@dataclass
class SpdSplitData:
    A: torch.Tensor
    b: torch.Tensor
    x_star: torch.Tensor
    mask: torch.Tensor
    dims: torch.Tensor
    kappa: torch.Tensor
    features: torch.Tensor
    id_pcg4_rel_res: torch.Tensor
    id_pcg8_rel_res: torch.Tensor
    jacobi_pcg4_rel_res: torch.Tensor
    jacobi_pcg8_rel_res: torch.Tensor
    text_summary: list[str]
    instance_ids: list[str]
    repos: list[str]

    @property
    def max_dim(self) -> int:
        return int(self.A.shape[1])

    @property
    def d_in(self) -> int:
        return int(self.features.shape[1])

    def to(self, device: torch.device) -> "SpdSplitData":
        return SpdSplitData(
            A=self.A.to(device),
            b=self.b.to(device),
            x_star=self.x_star.to(device),
            mask=self.mask.to(device),
            dims=self.dims.to(device),
            kappa=self.kappa.to(device),
            features=self.features.to(device),
            id_pcg4_rel_res=self.id_pcg4_rel_res.to(device),
            id_pcg8_rel_res=self.id_pcg8_rel_res.to(device),
            jacobi_pcg4_rel_res=self.jacobi_pcg4_rel_res.to(device),
            jacobi_pcg8_rel_res=self.jacobi_pcg8_rel_res.to(device),
            text_summary=self.text_summary,
            instance_ids=self.instance_ids,
            repos=self.repos,
        )


@dataclass
class QpSplitData:
    Q: torch.Tensor
    c: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    x_star: torch.Tensor
    mask: torch.Tensor
    dims: torch.Tensor
    kappa: torch.Tensor
    lip_L: torch.Tensor
    features: torch.Tensor
    fista6_kkt: torch.Tensor
    fista6_rel_err: torch.Tensor
    fista6_obj_gap: torch.Tensor
    text_summary: list[str]
    instance_ids: list[str]
    repos: list[str]

    @property
    def max_dim(self) -> int:
        return int(self.Q.shape[1])

    @property
    def d_in(self) -> int:
        return int(self.features.shape[1])

    def to(self, device: torch.device) -> "QpSplitData":
        return QpSplitData(
            Q=self.Q.to(device),
            c=self.c.to(device),
            lower=self.lower.to(device),
            upper=self.upper.to(device),
            x_star=self.x_star.to(device),
            mask=self.mask.to(device),
            dims=self.dims.to(device),
            kappa=self.kappa.to(device),
            lip_L=self.lip_L.to(device),
            features=self.features.to(device),
            fista6_kkt=self.fista6_kkt.to(device),
            fista6_rel_err=self.fista6_rel_err.to(device),
            fista6_obj_gap=self.fista6_obj_gap.to(device),
            text_summary=self.text_summary,
            instance_ids=self.instance_ids,
            repos=self.repos,
        )


@dataclass
class Stage8BDataset:
    spd_train: SpdSplitData
    spd_dev: SpdSplitData
    qp_train: QpSplitData | None
    qp_dev: QpSplitData | None


def _load_spd_npz(path: Path) -> SpdSplitData:
    z = np.load(path, allow_pickle=True)
    return SpdSplitData(
        A=torch.tensor(z["A"], dtype=torch.float32),
        b=torch.tensor(z["b"], dtype=torch.float32),
        x_star=torch.tensor(z["x_star"], dtype=torch.float32),
        mask=torch.tensor(z["mask"], dtype=torch.float32),
        dims=torch.tensor(z["dims"], dtype=torch.long),
        kappa=torch.tensor(z["kappa"], dtype=torch.float32),
        features=torch.tensor(z["features"], dtype=torch.float32),
        id_pcg4_rel_res=torch.tensor(z["id_pcg4_rel_res"], dtype=torch.float32),
        id_pcg8_rel_res=torch.tensor(z["id_pcg8_rel_res"], dtype=torch.float32),
        jacobi_pcg4_rel_res=torch.tensor(z["jacobi_pcg4_rel_res"], dtype=torch.float32),
        jacobi_pcg8_rel_res=torch.tensor(z["jacobi_pcg8_rel_res"], dtype=torch.float32),
        text_summary=[str(x) for x in z["text_summary"].tolist()],
        instance_ids=[str(x) for x in z["instance_ids"].tolist()],
        repos=[str(x) for x in z["repos"].tolist()],
    )


def _load_qp_npz(path: Path) -> QpSplitData:
    z = np.load(path, allow_pickle=True)
    return QpSplitData(
        Q=torch.tensor(z["Q"], dtype=torch.float32),
        c=torch.tensor(z["c"], dtype=torch.float32),
        lower=torch.tensor(z["lower"], dtype=torch.float32),
        upper=torch.tensor(z["upper"], dtype=torch.float32),
        x_star=torch.tensor(z["x_star"], dtype=torch.float32),
        mask=torch.tensor(z["mask"], dtype=torch.float32),
        dims=torch.tensor(z["dims"], dtype=torch.long),
        kappa=torch.tensor(z["kappa"], dtype=torch.float32),
        lip_L=torch.tensor(z["lip_L"], dtype=torch.float32),
        features=torch.tensor(z["features"], dtype=torch.float32),
        fista6_kkt=torch.tensor(z["fista6_kkt"], dtype=torch.float32),
        fista6_rel_err=torch.tensor(z["fista6_rel_err"], dtype=torch.float32),
        fista6_obj_gap=torch.tensor(z["fista6_obj_gap"], dtype=torch.float32),
        text_summary=[str(x) for x in z["text_summary"].tolist()],
        instance_ids=[str(x) for x in z["instance_ids"].tolist()],
        repos=[str(x) for x in z["repos"].tolist()],
    )


def load_stage8b_dataset(dataset_dir: Path) -> Stage8BDataset:
    """Load real-OSS Stage 8B continuous tensor corpus from `dataset_dir`."""
    spd_tr = _load_spd_npz(dataset_dir / "spd_train.npz")
    spd_dv = _load_spd_npz(dataset_dir / "spd_dev.npz")
    qp_tr_p = dataset_dir / "qp_train.npz"
    qp_dv_p = dataset_dir / "qp_dev.npz"
    qp_tr = _load_qp_npz(qp_tr_p) if qp_tr_p.exists() else None
    qp_dv = _load_qp_npz(qp_dv_p) if qp_dv_p.exists() else None
    return Stage8BDataset(spd_train=spd_tr, spd_dev=spd_dv, qp_train=qp_tr, qp_dev=qp_dv)


# ---------------------------------------------------------------------------
# 5. Backbone Wrappers: Tiny Looped Mock Backbone (CPU E2E) & HF Inkling-2-Mini (GPU)
# ---------------------------------------------------------------------------


def resolve_inkling_layer(model: nn.Module, layer_idx: int = 5) -> nn.Module:
    """Locate Layer `layer_idx` (default L5, right before the 3x loop) on Inkling-2-Mini / HF transformer."""
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("layers",),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, Sequence)) and len(cur) > layer_idx:
            return cur[layer_idx]
    raise AttributeError(f"Could not locate transformer layer {layer_idx} on {type(model).__name__}")


class _MockCausalBlock(nn.Module):
    """Minimal causal attention + MLP block mirroring Inkling-2-Mini middle looped layers."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        _b, t, d = h.shape
        q, k, v = self.qkv(self.ln(h)).chunk(3, dim=-1)
        scores = torch.bmm(q, k.transpose(1, 2)) / (d ** 0.5)
        mask = torch.triu(torch.ones(t, t, device=h.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        h = h + 0.25 * self.proj(torch.bmm(attn, v))
        h = h + 0.1 * torch.tanh(self.ffn(h))
        return h


class MockLoopedInklingModel(nn.Module):
    """Tiny looped causal transformer (6 pre-loop L0..L5, 2 middle layers looped 3x, 2 post-loop L8..L9)."""

    def __init__(self, d_model: int = 48, vocab: int = 512) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab = int(vocab)
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model)) for _ in range(6)]
            + [_MockCausalBlock(d_model) for _ in range(2)]
            + [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model)) for _ in range(2)]
        )

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for i in range(6):
            h = h + 0.1 * self.layers[i](h)
        for _ in range(3):
            for i in (6, 7):
                h = self.layers[i](h)
        for i in (8, 9):
            h = h + 0.1 * self.layers[i](h)
        return h


def _hash_tokenize(texts: Sequence[str], *, max_len: int = 48, vocab: int = 512) -> torch.Tensor:
    """Deterministic lightweight tokenizer for `--mock-cpu-e2e` (zero external tokenizer downloads)."""
    rows: list[list[int]] = []
    for txt in texts:
        toks = [1]  # BOS
        for word in txt.replace("(", " ").replace(")", " ").replace(",", " ").replace("=", " = ").split():
            h = int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest(), "little")
            toks.append(4 + (h % (vocab - 4)))
            if len(toks) >= max_len:
                break
        while len(toks) < max_len:
            toks.append(0)
        rows.append(toks[:max_len])
    return torch.tensor(rows, dtype=torch.long)


class BackboneAdapter:
    """Unified interface for both `MockLoopedInklingModel` (CPU) and HF `Inkling-2-Mini` (GPU)."""

    def __init__(
        self,
        *,
        model: nn.Module,
        d_model: int,
        patch_layer_idx: int,
        device: torch.device,
        is_hf: bool,
        tokenizer: Any = None,
    ) -> None:
        self.model = model
        self.d_model = int(d_model)
        self.patch_layer_idx = int(patch_layer_idx)
        self.layer_target = resolve_inkling_layer(model, patch_layer_idx)
        self.device = device
        self.is_hf = bool(is_hf)
        self.tokenizer = tokenizer

    def tokenize_texts(self, texts: Sequence[str], *, max_len: int = 64) -> torch.Tensor:
        if self.is_hf and self.tokenizer is not None:
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            enc = self.tokenizer(
                list(texts),
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            return enc["input_ids"].to(self.device)
        vocab = getattr(self.model, "vocab", 512)
        return _hash_tokenize(texts, max_len=max_len, vocab=vocab).to(self.device)

    def make_template_ids(self, task_tag: str, batch_size: int, l5_slots: int, readout_slots: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build constant task prompt template `[prefix][K L5 slots][bridge][M readout slots]` (zero text leakage!)."""
        prefix_len = 2
        bridge_len = 2
        total_len = prefix_len + l5_slots + bridge_len + readout_slots
        if self.is_hf and self.tokenizer is not None:
            prompt = f"Solve {task_tag} continuous tensor:"
            base_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
            pad_id = int(self.tokenizer.eos_token_id or 0)
            seq = (base_ids[:prefix_len] + [pad_id] * max(0, prefix_len - len(base_ids)))
            seq += [pad_id] * l5_slots
            seq += [pad_id] * bridge_len
            seq += [pad_id] * readout_slots
            ids = torch.tensor(seq[:total_len], dtype=torch.long, device=self.device)
        else:
            tag_id = 2 if task_tag == "spd" else 3
            seq = [1, tag_id] + [4] * l5_slots + [5, 6] + [7] * readout_slots
            ids = torch.tensor(seq, dtype=torch.long, device=self.device)
        ids_batch = ids.unsqueeze(0).expand(batch_size, -1).contiguous()
        l5_pos = torch.arange(prefix_len, prefix_len + l5_slots, dtype=torch.long, device=self.device)
        ro_pos = torch.arange(total_len - readout_slots, total_len, dtype=torch.long, device=self.device)
        return ids_batch, l5_pos, ro_pos

    def forward_last_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.is_hf:
            return self.model.forward_hidden(input_ids)
        # Bypass 200K vocab lm_head when possible to save massive VRAM
        core = getattr(self.model, "model", None)
        if core is None and hasattr(self.model, "base_model"):
            core = getattr(self.model.base_model, "model", None)
            if core is not None and hasattr(core, "model"):
                core = core.model
        if core is not None:
            out = core(input_ids=input_ids, use_cache=False, return_dict=True)
            return out.last_hidden_state
        out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False, return_dict=True)
        return out.hidden_states[-1]

    @torch.no_grad()
    def extract_l5_summary_targets(
        self,
        text_summaries: Sequence[str],
        num_slots: int,
        *,
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Run frozen L0..L5 on `text_summary` tokens and pool into `[N, K, d_model]` L5 targets."""
        ids_all = self.tokenize_texts(text_summaries, max_len=max(32, num_slots * 8))
        out_chunks: list[torch.Tensor] = []
        with L5CaptureHookManager(self.layer_target) as cap:
            for start in range(0, len(text_summaries), batch_size):
                ids_b = ids_all[start : start + batch_size]
                _ = self.forward_last_hidden(ids_b)
                assert cap.captured is not None
                # Partition token sequence into `num_slots` contiguous segments and average-pool each
                h_l5 = cap.captured  # [B, T, d_model]
                T = h_l5.shape[1]
                segs = torch.tensor_split(h_l5, num_slots, dim=1)
                pooled = torch.stack([s.mean(dim=1) for s in segs], dim=1)  # [B, K, d_model]
                out_chunks.append(pooled)
        return torch.cat(out_chunks, dim=0)


# ---------------------------------------------------------------------------
# 6. Complete 2-Phase Engine-2 Trainer (Phase 1 L5 Ridge Init -> Phase 2 Unrolled Solver)
# ---------------------------------------------------------------------------


@dataclass
class Engine2Config:
    model_path: str = "thinkingmachines/Inkling-2-Mini"
    lora_path: str | None = None
    dataset: str = "runs/stage8b-engine2-tensors"
    mock_cpu_e2e: bool = False
    mock_d_model: int = 48
    patch_layer_idx: int = 5
    l5_slots: int = 4
    readout_slots: int = 4
    cg_steps: int = 4
    fista_steps: int = 6
    steps: int = 40
    batch_size: int = 16
    lr: float = 2.5e-4
    weight_decay: float = 1e-2
    seed: int = 7
    freeze_backbone: bool = True
    unfreeze_lora: bool = False
    output_dir: str = "runs/stage8b-engine2-l5"


def _rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _spd_neumann_basis(A: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute sign- & scale-equivariant 2-term Jacobi-Neumann basis `(v1, v2, diag_A)` for SPD systems."""
    diag_A = torch.diagonal(A, dim1=1, dim2=2).clamp_min(1e-8)
    v1 = (b / diag_A) * mask
    r1 = (b - torch.bmm(A, v1.unsqueeze(-1)).squeeze(-1)) * mask
    v2_raw = (r1 / diag_A) * mask
    n1 = torch.linalg.norm(v1, dim=-1, keepdim=True).clamp_min(1e-8)
    n2 = torch.linalg.norm(v2_raw, dim=-1, keepdim=True).clamp_min(1e-8)
    v2 = v2_raw * torch.minimum(torch.ones_like(n1), n1 / n2)
    return v1, v2, diag_A


def _compute_spd_phase1_targets(spd: SpdSplitData) -> torch.Tensor:
    """Compute exact 2-term minimum-residual polynomial warmstart targets `[N, 3 * max_dim]` on train split."""
    v1, v2, _diag_A = _spd_neumann_basis(spd.A, spd.b, spd.mask)
    Av1 = torch.bmm(spd.A, v1.unsqueeze(-1)).squeeze(-1) * spd.mask
    Av2 = torch.bmm(spd.A, v2.unsqueeze(-1)).squeeze(-1) * spd.mask
    # Solve batched 2x2 ridge least-squares: min ||c1*Av1 + c2*Av2 - b||^2 + reg*(c1^2 + c2^2)
    g11 = (Av1 * Av1).sum(dim=-1) + 1e-2
    g12 = (Av1 * Av2).sum(dim=-1)
    g22 = (Av2 * Av2).sum(dim=-1) + 1e-2
    rhs1 = (Av1 * spd.b).sum(dim=-1)
    rhs2 = (Av2 * spd.b).sum(dim=-1)
    det = (g11 * g22 - g12 * g12).clamp_min(1e-8)
    c1 = ((g22 * rhs1 - g12 * rhs2) / det).clamp(-1.5, 2.0).unsqueeze(-1)
    c2 = ((-g12 * rhs1 + g11 * rhs2) / det).clamp(-1.5, 2.0).unsqueeze(-1)
    delta_log_m = torch.zeros_like(spd.b)
    return torch.cat([c1 * spd.mask, c2 * spd.mask, delta_log_m], dim=-1)


def _compute_qp_phase1_targets(qp: QpSplitData) -> torch.Tensor:
    """Compute optimal projected-diagonal warmstart targets `[N, 2 * max_dim + 1]` on train split."""
    n_inst, max_dim = qp.c.shape
    diag_Q = torch.diagonal(qp.Q, dim1=1, dim2=2).clamp_min(1e-8)
    x_diag = torch.clamp(-qp.c / diag_Q, qp.lower, qp.upper) * qp.mask
    # Pick best scalar damping alpha in [0.1..1.2] minimizing true quadratic objective on train
    alphas = torch.linspace(0.1, 1.2, 12, device=qp.Q.device)
    best_alpha = torch.ones((n_inst, 1), device=qp.Q.device)
    best_obj = torch.full((n_inst,), float("inf"), device=qp.Q.device)
    for a in alphas:
        xc = torch.clamp(a * x_diag, qp.lower, qp.upper) * qp.mask
        Qx = torch.bmm(qp.Q, xc.unsqueeze(-1)).squeeze(-1)
        obj = 0.5 * (xc * Qx).sum(dim=-1) + (qp.c * xc).sum(dim=-1)
        better = obj < best_obj
        best_obj = torch.where(better, obj, best_obj)
        best_alpha = torch.where(better.unsqueeze(-1), torch.full_like(best_alpha, float(a.item())), best_alpha)
    x0_delta = torch.zeros_like(qp.c)
    diag_scale = best_alpha * qp.mask
    delta_log_step = torch.zeros((n_inst, 1), device=qp.Q.device)
    return torch.cat([x0_delta, diag_scale, delta_log_step], dim=-1)


def _spd_forward_solver(
    backbone: BackboneAdapter,
    hook: L5PatchHookManager,
    bus: L5ContinuousInputBus,
    head: Fp32ContinuousReadoutHead,
    A: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor,
    features: torch.Tensor,
    *,
    cg_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, max_dim = b.shape
    ids, l5_pos, ro_pos = backbone.make_template_ids("spd", bsz, bus.num_slots, head.num_readout_slots)
    hook.set_patch(bus(features), l5_pos)
    h_last = backbone.forward_last_hidden(ids)
    out = head(h_last[:, ro_pos, :])
    c1 = out[:, :max_dim].clamp(-2.0, 2.5)
    c2 = out[:, max_dim : 2 * max_dim].clamp(-2.0, 2.5)
    delta_log_m = out[:, 2 * max_dim : 3 * max_dim].clamp(-1.5, 1.5)

    v1, v2, diag_A = _spd_neumann_basis(A, b, mask)
    x0 = (c1 * v1 + c2 * v2) * mask
    log_m_inv = (torch.log(1.0 / diag_A) + delta_log_m) * mask
    return unrolled_preconditioned_cg(A, b, x0, log_m_inv, num_steps=cg_steps, mask=mask)


def _qp_forward_solver(
    backbone: BackboneAdapter,
    hook: L5PatchHookManager,
    bus: L5ContinuousInputBus,
    head: Fp32ContinuousReadoutHead,
    Q: torch.Tensor,
    c: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    lip_L: torch.Tensor,
    mask: torch.Tensor,
    features: torch.Tensor,
    *,
    fista_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, max_dim = c.shape
    ids, l5_pos, ro_pos = backbone.make_template_ids("qp", bsz, bus.num_slots, head.num_readout_slots)
    hook.set_patch(bus(features), l5_pos)
    h_last = backbone.forward_last_hidden(ids)
    out = head(h_last[:, ro_pos, :])
    x0_delta = out[:, :max_dim]
    diag_scale = out[:, max_dim : 2 * max_dim].clamp(-2.0, 3.0)
    delta_log_step = out[:, 2 * max_dim].clamp(-2.0, 2.0)

    diag_Q = torch.diagonal(Q, dim1=1, dim2=2).clamp_min(1e-8)
    x_diag = torch.clamp(-c / diag_Q, lower, upper) * mask
    x0 = torch.clamp(x0_delta + diag_scale * x_diag, lower, upper) * mask
    kkt_step = 1.0 / lip_L.clamp_min(1e-8)
    log_step = torch.log(kkt_step) + delta_log_step
    return unrolled_fista_box_qp(
        Q, c, lower, upper, x0, log_step, num_steps=fista_steps, kkt_step=kkt_step, mask=mask
    )


@torch.no_grad()
def evaluate_spd(
    backbone: BackboneAdapter,
    bus: L5ContinuousInputBus,
    head: Fp32ContinuousReadoutHead,
    spd: SpdSplitData,
    *,
    cg_steps: int = 4,
    batch_size: int = 16,
) -> dict[str, Any]:
    bus.eval()
    head.eval()
    n_inst = spd.A.shape[0]
    rel_list: list[torch.Tensor] = []
    rel8_list: list[torch.Tensor] = []
    x_err_list: list[torch.Tensor] = []
    with L5PatchHookManager(backbone.layer_target) as hook:
        for s in range(0, n_inst, batch_size):
            e = min(n_inst, s + batch_size)
            xT, rel = _spd_forward_solver(
                backbone, hook, bus, head,
                spd.A[s:e], spd.b[s:e], spd.mask[s:e], spd.features[s:e], cg_steps=cg_steps,
            )
            _, rel8 = _spd_forward_solver(
                backbone, hook, bus, head,
                spd.A[s:e], spd.b[s:e], spd.mask[s:e], spd.features[s:e], cg_steps=8,
            )
            rel_list.append(rel.detach().cpu())
            rel8_list.append(rel8.detach().cpu())
            err = torch.linalg.norm((xT - spd.x_star[s:e]) * spd.mask[s:e], dim=-1) / torch.linalg.norm(
                spd.x_star[s:e] * spd.mask[s:e], dim=-1
            ).clamp_min(1e-8)
            x_err_list.append(err.detach().cpu())

    rel_all = torch.cat(rel_list, dim=0)
    rel8_all = torch.cat(rel8_list, dim=0)
    x_err_all = torch.cat(x_err_list, dim=0)
    id4 = spd.id_pcg4_rel_res.detach().cpu()
    id8 = spd.id_pcg8_rel_res.detach().cpu()
    jac4 = spd.jacobi_pcg4_rel_res.detach().cpu()
    jac8 = spd.jacobi_pcg8_rel_res.detach().cpu()

    return {
        "count": int(n_inst),
        "cg_steps": int(cg_steps),
        "engine2_pcg4_mean_rel_res": float(rel_all.mean().item()),
        "engine2_pcg4_median_rel_res": float(rel_all.median().item()),
        "engine2_pcg4_geom_rel_res": float(torch.exp(torch.log(rel_all.clamp_min(1e-12)).mean()).item()),
        "engine2_pcg8_mean_rel_res": float(rel8_all.mean().item()),
        "engine2_pcg8_median_rel_res": float(rel8_all.median().item()),
        "engine2_x_rel_err_median": float(x_err_all.median().item()),
        "baseline_id_pcg4_mean_rel_res": float(id4.mean().item()),
        "baseline_id_pcg4_median_rel_res": float(id4.median().item()),
        "baseline_id_pcg8_mean_rel_res": float(id8.mean().item()),
        "baseline_jacobi_pcg4_mean_rel_res": float(jac4.mean().item()),
        "baseline_jacobi_pcg4_median_rel_res": float(jac4.median().item()),
        "baseline_jacobi_pcg8_mean_rel_res": float(jac8.mean().item()),
        "beats_identity_pcg4_mean": bool(float(rel_all.mean().item()) < float(id4.mean().item())),
        "beats_jacobi_pcg4_mean": bool(float(rel_all.mean().item()) < float(jac4.mean().item())),
        "beats_jacobi_pcg4_median": bool(float(rel_all.median().item()) < float(jac4.median().item())),
        "win_rate_vs_id_pcg4": float((rel_all < id4).float().mean().item()),
        "win_rate_vs_jacobi_pcg4": float((rel_all < jac4).float().mean().item()),
    }


@torch.no_grad()
def evaluate_qp(
    backbone: BackboneAdapter,
    bus: L5ContinuousInputBus,
    head: Fp32ContinuousReadoutHead,
    qp: QpSplitData,
    *,
    fista_steps: int = 6,
    batch_size: int = 16,
) -> dict[str, Any]:
    bus.eval()
    head.eval()
    n_inst = qp.Q.shape[0]
    kkt_list: list[torch.Tensor] = []
    err_list: list[torch.Tensor] = []
    with L5PatchHookManager(backbone.layer_target) as hook:
        for s in range(0, n_inst, batch_size):
            e = min(n_inst, s + batch_size)
            xT, kkt = _qp_forward_solver(
                backbone, hook, bus, head,
                qp.Q[s:e], qp.c[s:e], qp.lower[s:e], qp.upper[s:e], qp.lip_L[s:e], qp.mask[s:e], qp.features[s:e],
                fista_steps=fista_steps,
            )
            kkt_list.append(kkt.detach().cpu())
            err = torch.linalg.norm((xT - qp.x_star[s:e]) * qp.mask[s:e], dim=-1) / torch.linalg.norm(
                qp.x_star[s:e] * qp.mask[s:e], dim=-1
            ).clamp_min(1e-8)
            err_list.append(err.detach().cpu())

    kkt_all = torch.cat(kkt_list, dim=0)
    err_all = torch.cat(err_list, dim=0)
    base_kkt = qp.fista6_kkt.detach().cpu()
    base_err = qp.fista6_rel_err.detach().cpu()
    return {
        "count": int(n_inst),
        "fista_steps": int(fista_steps),
        "engine2_fista6_mean_kkt": float(kkt_all.mean().item()),
        "engine2_fista6_median_kkt": float(kkt_all.median().item()),
        "engine2_fista6_mean_rel_err": float(err_all.mean().item()),
        "baseline_fista6_mean_kkt": float(base_kkt.mean().item()),
        "baseline_fista6_median_kkt": float(base_kkt.median().item()),
        "baseline_fista6_mean_rel_err": float(base_err.mean().item()),
        "beats_fista6_kkt_mean": bool(float(kkt_all.mean().item()) < float(base_kkt.mean().item())),
        "beats_fista6_rel_err_mean": bool(float(err_all.mean().item()) < float(base_err.mean().item())),
        "win_rate_vs_fista6_kkt": float((kkt_all < base_kkt).float().mean().item()),
    }


def save_engine2_checkpoint(
    path: Path,
    *,
    cfg: Engine2Config,
    bus_spd: L5ContinuousInputBus,
    head_spd: Fp32ContinuousReadoutHead,
    bus_qp: L5ContinuousInputBus | None = None,
    head_qp: Fp32ContinuousReadoutHead | None = None,
    mock_backbone: MockLoopedInklingModel | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config": asdict(cfg),
        "spd": {
            "d_in": bus_spd.d_in,
            "d_model": bus_spd.d_model,
            "num_slots": bus_spd.num_slots,
            "use_residual_mlp": bus_spd.use_residual_mlp,
            "d_out": head_spd.d_out,
            "num_readout_slots": head_spd.num_readout_slots,
            "head_hidden_dim": int(head_spd.mlp[0].out_features) if head_spd.mlp is not None else 0,
            "bus_state_dict": bus_spd.state_dict(),
            "head_state_dict": head_spd.state_dict(),
        },
    }
    if bus_qp is not None and head_qp is not None:
        payload["qp"] = {
            "d_in": bus_qp.d_in,
            "d_model": bus_qp.d_model,
            "num_slots": bus_qp.num_slots,
            "use_residual_mlp": bus_qp.use_residual_mlp,
            "d_out": head_qp.d_out,
            "num_readout_slots": head_qp.num_readout_slots,
            "head_hidden_dim": int(head_qp.mlp[0].out_features) if head_qp.mlp is not None else 0,
            "bus_state_dict": bus_qp.state_dict(),
            "head_state_dict": head_qp.state_dict(),
        }
    if mock_backbone is not None:
        payload["mock_backbone"] = {
            "d_model": mock_backbone.d_model,
            "vocab": mock_backbone.vocab,
            "state_dict": mock_backbone.state_dict(),
        }
    torch.save(payload, path)


def load_engine2_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    s = ckpt["spd"]
    bus_spd = L5ContinuousInputBus(
        d_in=s["d_in"], d_model=s["d_model"], num_slots=s["num_slots"], use_residual_mlp=s["use_residual_mlp"]
    ).to(device)
    bus_spd.load_state_dict(s["bus_state_dict"])
    head_spd = Fp32ContinuousReadoutHead(
        d_model=s["d_model"], d_out=s["d_out"], num_readout_slots=s["num_readout_slots"], hidden_dim=s["head_hidden_dim"]
    ).to(device)
    head_spd.load_state_dict(s["head_state_dict"])

    bus_qp = None
    head_qp = None
    if "qp" in ckpt:
        q = ckpt["qp"]
        bus_qp = L5ContinuousInputBus(
            d_in=q["d_in"], d_model=q["d_model"], num_slots=q["num_slots"], use_residual_mlp=q["use_residual_mlp"]
        ).to(device)
        bus_qp.load_state_dict(q["bus_state_dict"])
        head_qp = Fp32ContinuousReadoutHead(
            d_model=q["d_model"], d_out=q["d_out"], num_readout_slots=q["num_readout_slots"], hidden_dim=q["head_hidden_dim"]
        ).to(device)
        head_qp.load_state_dict(q["head_state_dict"])

    mock_backbone = None
    if "mock_backbone" in ckpt:
        mb = ckpt["mock_backbone"]
        mock_backbone = MockLoopedInklingModel(d_model=mb["d_model"], vocab=mb["vocab"]).to(device)
        mock_backbone.load_state_dict(mb["state_dict"])
        mock_backbone.eval()

    return {
        "config": ckpt["config"],
        "bus_spd": bus_spd,
        "head_spd": head_spd,
        "bus_qp": bus_qp,
        "head_qp": head_qp,
        "mock_backbone": mock_backbone,
    }


def _collect_patched_readout_states(
    backbone: BackboneAdapter,
    bus: L5ContinuousInputBus,
    features: torch.Tensor,
    *,
    task_tag: str,
    readout_slots: int,
    batch_size: int = 16,
) -> torch.Tensor:
    out_chunks: list[torch.Tensor] = []
    with torch.no_grad(), L5PatchHookManager(backbone.layer_target) as hook:
        for s in range(0, features.shape[0], batch_size):
            e = min(features.shape[0], s + batch_size)
            ids, l5_pos, ro_pos = backbone.make_template_ids(task_tag, e - s, bus.num_slots, readout_slots)
            hook.set_patch(bus(features[s:e]), l5_pos)
            h_last = backbone.forward_last_hidden(ids)
            out_chunks.append(h_last[:, ro_pos, :].detach().to(torch.float32))
    return torch.cat(out_chunks, dim=0)


def run_two_phase_engine2_training(
    cfg: Engine2Config,
    *,
    dataset: Stage8BDataset,
    backbone: BackboneAdapter,
) -> dict[str, Any]:
    """Execute full Phase 1 (closed-form L5 + readout Ridge) -> Phase 2 (unrolled solver fine-tune) + eval."""
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = backbone.device
    d_model = backbone.d_model

    spd_tr = dataset.spd_train.to(device)
    spd_dv = dataset.spd_dev.to(device)
    qp_tr = dataset.qp_train.to(device) if dataset.qp_train is not None else None
    qp_dv = dataset.qp_dev.to(device) if dataset.qp_dev is not None else None

    # Build L5 continuous input buses & fp32 readout heads
    bus_spd = L5ContinuousInputBus(
        d_in=spd_tr.d_in, d_model=d_model, num_slots=cfg.l5_slots, use_residual_mlp=True
    ).to(device)
    head_spd = Fp32ContinuousReadoutHead(
        d_model=d_model, d_out=3 * spd_tr.max_dim, num_readout_slots=cfg.readout_slots, hidden_dim=min(256, max(64, d_model * 2))
    ).to(device)

    bus_qp: L5ContinuousInputBus | None = None
    head_qp: Fp32ContinuousReadoutHead | None = None
    if qp_tr is not None and qp_dv is not None:
        bus_qp = L5ContinuousInputBus(
            d_in=qp_tr.d_in, d_model=d_model, num_slots=cfg.l5_slots, use_residual_mlp=True
        ).to(device)
        head_qp = Fp32ContinuousReadoutHead(
            d_model=d_model, d_out=2 * qp_tr.max_dim + 1, num_readout_slots=cfg.readout_slots, hidden_dim=min(256, max(64, d_model * 2))
        ).to(device)

    # -----------------------------------------------------------------------
    # PHASE 1: `@latakian_` Closed-Form L5 & Readout Ridge Init (ZERO gradients!)
    # -----------------------------------------------------------------------
    y_l5_spd = backbone.extract_l5_summary_targets(spd_tr.text_summary, cfg.l5_slots, batch_size=cfg.batch_size)
    lam_bus_spd = bus_spd.init_from_ridge(spd_tr.features, y_l5_spd)
    with torch.no_grad():
        pred_l5_spd = bus_spd(spd_tr.features)
        l5_spd_mse = float(((pred_l5_spd - y_l5_spd) ** 2).mean().item())
        l5_spd_var = float(y_l5_spd.var().clamp_min(1e-8).item())
        l5_spd_r2 = 1.0 - l5_spd_mse / l5_spd_var

    h_last_spd = _collect_patched_readout_states(
        backbone, bus_spd, spd_tr.features, task_tag="spd", readout_slots=cfg.readout_slots, batch_size=cfg.batch_size
    )
    y_head_spd = _compute_spd_phase1_targets(spd_tr)
    lam_head_spd = head_spd.init_from_ridge(h_last_spd, y_head_spd)

    phase1_spd_dev = evaluate_spd(backbone, bus_spd, head_spd, spd_dv, cg_steps=cfg.cg_steps, batch_size=cfg.batch_size)
    phase1_info: dict[str, Any] = {
        "spd": {
            "bus_ridge_lambda": lam_bus_spd,
            "bus_l5_train_mse": l5_spd_mse,
            "bus_l5_train_r2": l5_spd_r2,
            "head_ridge_lambda": lam_head_spd,
            "dev_eval": phase1_spd_dev,
        }
    }

    if bus_qp is not None and head_qp is not None and qp_tr is not None and qp_dv is not None:
        y_l5_qp = backbone.extract_l5_summary_targets(qp_tr.text_summary, cfg.l5_slots, batch_size=cfg.batch_size)
        lam_bus_qp = bus_qp.init_from_ridge(qp_tr.features, y_l5_qp)
        with torch.no_grad():
            pred_l5_qp = bus_qp(qp_tr.features)
            l5_qp_mse = float(((pred_l5_qp - y_l5_qp) ** 2).mean().item())
            l5_qp_var = float(y_l5_qp.var().clamp_min(1e-8).item())
            l5_qp_r2 = 1.0 - l5_qp_mse / l5_qp_var

        h_last_qp = _collect_patched_readout_states(
            backbone, bus_qp, qp_tr.features, task_tag="qp", readout_slots=cfg.readout_slots, batch_size=cfg.batch_size
        )
        y_head_qp = _compute_qp_phase1_targets(qp_tr)
        lam_head_qp = head_qp.init_from_ridge(h_last_qp, y_head_qp)
        phase1_qp_dev = evaluate_qp(backbone, bus_qp, head_qp, qp_dv, fista_steps=cfg.fista_steps, batch_size=cfg.batch_size)
        phase1_info["qp"] = {
            "bus_ridge_lambda": lam_bus_qp,
            "bus_l5_train_mse": l5_qp_mse,
            "bus_l5_train_r2": l5_qp_r2,
            "head_ridge_lambda": lam_head_qp,
            "dev_eval": phase1_qp_dev,
        }

    # -----------------------------------------------------------------------
    # PHASE 2: End-to-End Unrolled Differentiable Solver Fine-Tune
    # -----------------------------------------------------------------------
    trainable_params: list[nn.Parameter] = list(bus_spd.parameters()) + list(head_spd.parameters())
    if bus_qp is not None and head_qp is not None:
        trainable_params += list(bus_qp.parameters()) + list(head_qp.parameters())
    if cfg.unfreeze_lora and backbone.is_hf:
        for name, p in backbone.model.named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)
                trainable_params.append(p)

    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.steps), eta_min=cfg.lr * 0.1)

    n_spd = spd_tr.A.shape[0]
    n_qp = qp_tr.Q.shape[0] if qp_tr is not None else 0
    g_rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

    loss_history: list[dict[str, float]] = []
    grad_nonzero_steps = 0

    with L5PatchHookManager(backbone.layer_target) as hook:
        for step in range(cfg.steps):
            bus_spd.train()
            head_spd.train()
            if bus_qp is not None and head_qp is not None:
                bus_qp.train()
                head_qp.train()
            opt.zero_grad()

            # Mini-batch SPD unrolled PCG loss
            spd_idx = torch.randperm(n_spd, generator=g_rng)[: min(cfg.batch_size, n_spd)].to(device)
            _xT_s, rel_res = _spd_forward_solver(
                backbone, hook, bus_spd, head_spd,
                spd_tr.A[spd_idx], spd_tr.b[spd_idx], spd_tr.mask[spd_idx], spd_tr.features[spd_idx],
                cg_steps=cfg.cg_steps,
            )
            # Combine clipped arithmetic mean and log1p residual so severely ill-conditioned outliers stay smooth
            loss_spd = 0.5 * rel_res.clamp_max(5.0).mean() + 0.5 * torch.log1p(rel_res).mean()
            total_loss = loss_spd

            loss_qp_val = 0.0
            if bus_qp is not None and head_qp is not None and qp_tr is not None and n_qp > 0:
                qp_idx = torch.randperm(n_qp, generator=g_rng)[: min(cfg.batch_size, n_qp)].to(device)
                _xT_q, kkt = _qp_forward_solver(
                    backbone, hook, bus_qp, head_qp,
                    qp_tr.Q[qp_idx], qp_tr.c[qp_idx], qp_tr.lower[qp_idx], qp_tr.upper[qp_idx],
                    qp_tr.lip_L[qp_idx], qp_tr.mask[qp_idx], qp_tr.features[qp_idx],
                    fista_steps=cfg.fista_steps,
                )
                loss_qp = kkt.mean()
                loss_qp_val = float(loss_qp.item())
                total_loss = total_loss + loss_qp

            total_loss.backward()
            if bus_spd.linear.weight.grad is not None and float(bus_spd.linear.weight.grad.abs().max().item()) > 0.0:
                grad_nonzero_steps += 1
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()

            if step == 0 or (step + 1) % max(1, cfg.steps // 8) == 0 or step == cfg.steps - 1:
                loss_history.append({
                    "step": float(step + 1),
                    "loss_total": float(total_loss.item()),
                    "loss_spd": float(loss_spd.item()),
                    "loss_qp": loss_qp_val,
                    "spd_batch_mean_rel_res": float(rel_res.mean().item()),
                })

    # Final held-out DEV evaluation
    phase2_spd_dev = evaluate_spd(backbone, bus_spd, head_spd, spd_dv, cg_steps=cfg.cg_steps, batch_size=cfg.batch_size)
    phase2_info: dict[str, Any] = {
        "steps": int(cfg.steps),
        "grad_nonzero_steps": int(grad_nonzero_steps),
        "loss_history": loss_history,
        "spd_dev_eval": phase2_spd_dev,
    }
    if bus_qp is not None and head_qp is not None and qp_dv is not None:
        phase2_qp_dev = evaluate_qp(backbone, bus_qp, head_qp, qp_dv, fista_steps=cfg.fista_steps, batch_size=cfg.batch_size)
        phase2_info["qp_dev_eval"] = phase2_qp_dev

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "engine2_adapters.pt"
    save_engine2_checkpoint(
        ckpt_path,
        cfg=cfg,
        bus_spd=bus_spd,
        head_spd=head_spd,
        bus_qp=bus_qp,
        head_qp=head_qp,
        mock_backbone=backbone.model if isinstance(backbone.model, MockLoopedInklingModel) else None,
    )

    metrics = {
        "mode": "mock_cpu_e2e" if cfg.mock_cpu_e2e else "gpu_inkling",
        "config": asdict(cfg),
        "dataset_summary": {
            "spd_train": int(spd_tr.A.shape[0]),
            "spd_dev": int(spd_dv.A.shape[0]),
            "spd_max_dim": int(spd_tr.max_dim),
            "qp_train": int(qp_tr.Q.shape[0]) if qp_tr is not None else 0,
            "qp_dev": int(qp_dv.Q.shape[0]) if qp_dv is not None else 0,
            "qp_max_dim": int(qp_tr.max_dim) if qp_tr is not None else 0,
            "zero_repo_overlap": set(spd_tr.repos).isdisjoint(set(spd_dv.repos)),
        },
        "phase1_ridge_init": phase1_info,
        "phase2_unrolled_finetune": phase2_info,
        "checkpoint_path": str(ckpt_path),
        "peak_rss_mib": round(_rss_mib(), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint (Supports `--mock-cpu-e2e` AND Real GPU `Inkling-2-Mini`)
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--lora-path", default=None, help="Exported gated lm.exe Tinker LoRA path (optional)")
    ap.add_argument("--dataset", type=Path, default=Path("runs/stage8b-engine2-tensors"))
    ap.add_argument("--mock-cpu-e2e", action="store_true", help="Run full 2-phase pipeline on CPU with tiny looped causal transformer")
    ap.add_argument("--mock-d-model", type=int, default=48)
    ap.add_argument("--patch-layer-idx", type=int, default=5)
    ap.add_argument("--l5-slots", type=int, default=4)
    ap.add_argument("--readout-slots", type=int, default=4)
    ap.add_argument("--cg-steps", type=int, default=4)
    ap.add_argument("--fista-steps", type=int, default=6)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--unfreeze-lora", action="store_true", help="Also fine-tune loaded LoRA params in Phase 2")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/stage8b-engine2-l5"))
    ap.add_argument("--check-gpu", action="store_true", help="Verify local GPU + transformers/peft availability and exit")
    args = ap.parse_args()

    info = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_path": args.model_path,
        "lora_path": args.lora_path,
        "dataset": str(args.dataset),
        "mock_cpu_e2e": bool(args.mock_cpu_e2e),
        "patch_layer_idx": args.patch_layer_idx,
        "l5_slots": args.l5_slots,
        "readout_slots": args.readout_slots,
    }
    if args.check_gpu:
        print(json.dumps(info, indent=2))
        return 0

    cfg = Engine2Config(
        model_path=args.model_path,
        lora_path=args.lora_path,
        dataset=str(args.dataset),
        mock_cpu_e2e=bool(args.mock_cpu_e2e),
        mock_d_model=int(args.mock_d_model),
        patch_layer_idx=int(args.patch_layer_idx),
        l5_slots=int(args.l5_slots),
        readout_slots=int(args.readout_slots),
        cg_steps=int(args.cg_steps),
        fista_steps=int(args.fista_steps),
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        seed=int(args.seed),
        unfreeze_lora=bool(args.unfreeze_lora),
        output_dir=str(args.output_dir),
    )

    dataset = load_stage8b_dataset(args.dataset)

    if args.mock_cpu_e2e:
        torch.manual_seed(cfg.seed)
        device = torch.device("cpu")
        mock_model = MockLoopedInklingModel(d_model=cfg.mock_d_model, vocab=512).to(device)
        mock_model.eval()
        for p in mock_model.parameters():
            p.requires_grad_(False)
        backbone = BackboneAdapter(
            model=mock_model,
            d_model=cfg.mock_d_model,
            patch_layer_idx=cfg.patch_layer_idx,
            device=device,
            is_hf=False,
        )
        metrics = run_two_phase_engine2_training(cfg, dataset=dataset, backbone=backbone)
        print(json.dumps(metrics, indent=2), flush=True)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Stage 8B Engine 2 GPU mode requires CUDA (e.g. 1xA100/H100 or 48 GB VRAM) to host Inkling-2-Mini (~20 GB). "
            "Pass `--mock-cpu-e2e --dataset runs/stage8b-engine2-tensors/` for full local CPU E2E training & evaluation."
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    if args.lora_path:
        from peft import PeftModel  # type: ignore

        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    d_model = int(getattr(model.config, "hidden_size"))
    dev0 = next(model.parameters()).device
    backbone = BackboneAdapter(
        model=model,
        d_model=d_model,
        patch_layer_idx=cfg.patch_layer_idx,
        device=dev0,
        is_hf=True,
        tokenizer=tok,
    )
    print(
        f"[engine2] Loaded {args.model_path} (d_model={d_model}, dev={dev0}), "
        f"hooked L{args.patch_layer_idx}={type(backbone.layer_target).__name__}, vocab={len(tok)}",
        flush=True,
    )
    metrics = run_two_phase_engine2_training(cfg, dataset=dataset, backbone=backbone)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
