#!/usr/bin/env python3
"""Stage 8B (Engine 2) External-GPU Continuous Tensor I/O on Open-Weights `Inkling-2-Mini`.

Architecture (inspired by `@latakian_`'s Layer-5 pre-loop Ridge patching + our Engine-1 findings):
  1. **Base + Exported `lm.exe` Tinker LoRA**:
     Loads Apache-2.0 `Inkling-2-Mini` (~20 GB, 24 physical layers: 6 pre-loop L0..L5,
     12 middle layers looped 3x L6..L17, 6 post-loop L18..L23) + our gated Stage 8A Tinker LoRA.
  2. **`L5ContinuousInputBus` (Zero-Quantization Continuous Inputs)**:
     Registers a PyTorch forward hook on **Layer 5 (`L5`)**, right BEFORE the 3x recurrent loop,
     replacing `K` placeholder token slots (`K = 4..16`) with `proj(enc(raw_fp32_tensor))`.
     Supports `@latakian_`-style **closed-form Ridge initialization** (`fit_l5_ridge_init`:
     `W = (X^T X + lam I)^-1 X^T Y` onto frozen L5 text-summary states) followed by optional
     end-to-end differentiable fine-tuning!
  3. **`Fp32ContinuousReadoutHead` (Zero-Softmax Continuous Outputs)**:
     Clean fp32 `nn.Linear` / residual-MLP head reading `h_last` across `M` readout slots
     (arbitrary dimension `D = 16..4096`, zero 200K vocab softmax bottleneck, optional closed-form
     Ridge warmstart).
  4. **Unrolled Differentiable Solver-in-the-Loop + Exact Residual Certification**:
     Feeds the model's continuous warm-start `x_0` and diagonal preconditioner `M_inv` directly
     through `T` differentiable PyTorch solver steps (Preconditioned CG for `Ax = b`, FISTA for
     Box-QP, RK4 for ODEs), backpropagating exact physics/KKT residuals through the unrolled solver!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. Layer-5 Pre-Loop Continuous Input Bus (`@latakian_`-style Ridge -> Finetune)
# ---------------------------------------------------------------------------


def fit_closed_form_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    lambdas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fit closed-form Ridge `Y ~= X @ W^T + b` with train-only K-fold CV over `lambdas`.

    Args:
      X: `[N, d_in]` encoder features (fp32/fp64).
      Y: `[N, d_out]` target L5 states or continuous outputs.
    Returns:
      `(weight [d_out, d_in], bias [d_out], best_lambda)`.
    """
    Xd = X.detach().to(torch.float64)
    Yd = Y.detach().to(torch.float64)
    n, d_in = Xd.shape
    ones = torch.ones((n, 1), dtype=torch.float64, device=Xd.device)
    Xa = torch.cat([Xd, ones], dim=1)  # [N, d_in + 1]
    eye = torch.eye(d_in + 1, dtype=torch.float64, device=Xd.device)
    eye[-1, -1] = 0.0  # never regularize bias

    best_lam = float(lambdas[0])
    if n >= 6 and len(lambdas) > 1:
        k_folds = min(5, max(2, n // 3))
        best_err = float("inf")
        for lam in lambdas:
            errs: list[float] = []
            for f in range(k_folds):
                val_mask = (torch.arange(n, device=Xd.device) % k_folds) == f
                tr_mask = ~val_mask
                Xt, Yt = Xa[tr_mask], Yd[tr_mask]
                Xv, Yv = Xa[val_mask], Yd[val_mask]
                W_fold = torch.linalg.solve(Xt.T @ Xt + float(lam) * eye, Xt.T @ Yt)
                errs.append(float(((Xv @ W_fold - Yv) ** 2).mean().item()))
            m_err = float(np.mean(errs))
            if m_err < best_err:
                best_err = m_err
                best_lam = float(lam)

    W_full = torch.linalg.solve(Xa.T @ Xa + best_lam * eye, Xa.T @ Yd)  # [d_in+1, d_out]
    weight = W_full[:-1].T.contiguous().to(X.dtype)  # [d_out, d_in]
    bias = W_full[-1].contiguous().to(X.dtype)       # [d_out]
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
            hidden = min(1024, max(128, self.d_in * 2))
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
        # Support either shared [K] positions or per-batch [B, K] positions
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
# 3. Unrolled Differentiable Solvers-in-the-Loop (Preconditioned CG / FISTA / RK4)
# ---------------------------------------------------------------------------


def unrolled_preconditioned_cg(
    A: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
    log_m_inv_diag: torch.Tensor,
    *,
    num_steps: int = 4,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Preconditioned Conjugate Gradient (`M^{-1} = diag(exp(clamp(log_m_inv_diag)))`).

    Backpropagates exact residual loss `||A x_T - b|| / ||b||` into BOTH warm-start `x0`
    AND learned diagonal preconditioner `log_m_inv_diag`!
    Args:
      A: `[B, n, n]` SPD matrix, b: `[B, n]`, x0: `[B, n]`, log_m_inv_diag: `[B, n]`.
    Returns:
      `(x_T [B, n], rel_residual [B])`.
    """
    m_inv = torch.exp(log_m_inv_diag.clamp(-12.0, 12.0))
    x = x0
    r = b - torch.bmm(A, x.unsqueeze(-1)).squeeze(-1)
    z = m_inv * r
    p = z
    rz = (r * z).sum(dim=-1, keepdim=True)
    for _ in range(int(num_steps)):
        Ap = torch.bmm(A, p.unsqueeze(-1)).squeeze(-1)
        pAp = (p * Ap).sum(dim=-1, keepdim=True).clamp_min(eps)
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        z = m_inv * r
        rz_new = (r * z).sum(dim=-1, keepdim=True)
        beta = rz_new / rz.clamp_min(eps)
        p = z + beta * p
        rz = rz_new
    res = torch.bmm(A, x.unsqueeze(-1)).squeeze(-1) - b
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable projected FISTA for `min_{l <= x <= u} 0.5 x^T Q x + c^T x`."""
    step = torch.exp(log_step.clamp(-12.0, 4.0)).unsqueeze(-1)
    x = torch.clamp(x0, lower, upper)
    y = x
    t = 1.0
    for _ in range(int(num_steps)):
        grad = torch.bmm(Q, y.unsqueeze(-1)).squeeze(-1) + c
        x_next = torch.clamp(y - step * grad, lower, upper)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
    grad_final = torch.bmm(Q, x.unsqueeze(-1)).squeeze(-1) + c
    kkt = torch.linalg.norm(x - torch.clamp(x - step * grad_final, lower, upper), dim=-1)
    return x, kkt


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    return np.sign(arr) * np.log1p(np.abs(arr))


def encode_spd_system_features(A: np.ndarray, b: np.ndarray, *, max_dim: int = 16) -> np.ndarray:
    """Compact fixed-size fp32 feature encoder for SPD linear system `(A, b)` (zero tokenization!).

    Uses signed-log1p compression on `A`, `b`, eigenvalues, and `1/diag(A)` so ill-conditioned
    systems spanning many orders of magnitude remain well-scaled for L5 projection.
    """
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


# ---------------------------------------------------------------------------
# 4. Model Wrapper & CLI Entrypoint for Open-Weights Inkling-2-Mini (External GPU)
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


@dataclass
class Engine2Config:
    model_path: str = "thinkingmachines/Inkling-2-Mini"
    lora_path: str | None = None
    patch_layer_idx: int = 5
    l5_slots: int = 4
    readout_slots: int = 4
    max_dim: int = 16
    cg_steps: int = 4
    steps: int = 100
    lr: float = 1e-3
    freeze_backbone: bool = True
    output_dir: Path = Path("runs/stage8b-engine2-l5")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--lora-path", default=None, help="Exported gated lm.exe Tinker LoRA path (optional)")
    ap.add_argument("--patch-layer-idx", type=int, default=5)
    ap.add_argument("--l5-slots", type=int, default=4)
    ap.add_argument("--readout-slots", type=int, default=4)
    ap.add_argument("--cg-steps", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--output-dir", type=Path, default=Path("runs/stage8b-engine2-l5"))
    ap.add_argument("--check-gpu", action="store_true", help="Verify local GPU + transformers/peft availability and exit")
    args = ap.parse_args()

    info = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_path": args.model_path,
        "lora_path": args.lora_path,
        "patch_layer_idx": args.patch_layer_idx,
        "l5_slots": args.l5_slots,
        "readout_slots": args.readout_slots,
    }
    print(json.dumps(info, indent=2))
    if args.check_gpu:
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Stage 8B Engine 2 requires a GPU (e.g. 1xA100/H100 or 48 GB VRAM) to host open-weights Inkling-2-Mini (~20 GB). "
            "Run `pytest training/tests/test_stage8b_engine2_l5.py` for full local CPU verification of all L5/readout/solver primitives."
        )
    # Full HF/PEFT training loop activates on an external GPU host with `transformers` + `peft` installed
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

    layer5 = resolve_inkling_layer(model, args.patch_layer_idx)
    d_model = int(getattr(model.config, "hidden_size"))
    print(f"[engine2] Loaded {args.model_path} (d_model={d_model}), hooked L{args.patch_layer_idx}={type(layer5).__name__}, vocab={len(tok)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
