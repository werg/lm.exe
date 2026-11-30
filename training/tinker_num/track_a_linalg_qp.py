"""Track A — Differentiable Linear Systems (`Ax = b`) & Box-Constrained Convex QP.

Outputs the complete continuous solution vector x in 1 readout token (`n <= 16` floats/token),
trained end-to-end with differentiable physics residual (`||Ax - b||^2`) and projected KKT
optimality loss backpropagated through the Log-Odds Cancellation Head.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .log_odds_head import LogOddsReadoutSpec


@dataclass(frozen=True)
class TrackATask:
    task_id: str
    kind: str  # "linear_system" | "box_qp"
    family: str
    dim: int
    prompt: str
    A: np.ndarray          # [n, n] (for box_qp: SPD Hessian Q)
    b: np.ndarray          # [n]    (for box_qp: linear term c)
    x_star: np.ndarray     # [n]    exact reference solution
    lower: np.ndarray | None = None  # [n] for box_qp
    upper: np.ndarray | None = None  # [n] for box_qp

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        slots = max(1, math.ceil(self.dim / 16))
        return LogOddsReadoutSpec(num_slots=slots, floats_per_slot=16, output_dim=self.dim)


def _solve_box_qp_exact(
    Q: np.ndarray,
    c: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_iters: int = 8000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, float]:
    """Solve min_{l <= x <= u} 0.5 x^T Q x + c^T x via FISTA projected gradient to machine precision."""
    eigvals = np.linalg.eigvalsh(Q)
    L = float(max(eigvals[-1], 1e-6))
    step = 1.0 / L
    x = np.clip(np.zeros_like(c), lower, upper)
    y = x.copy()
    t = 1.0
    for _ in range(max_iters):
        grad = Q @ y + c
        x_next = np.clip(y - step * grad, lower, upper)
        # Adaptive restart if objective increases
        if float(np.dot(y - x_next, x_next - x)) > 0.0:
            t = 1.0
            y = x_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * (x_next - x)
            t = t_next
        x = x_next
        # Projected gradient norm = KKT stationarity residual
        g_cur = Q @ x + c
        kkt = float(np.linalg.norm(x - np.clip(x - step * g_cur, lower, upper)))
        if kkt < tol:
            return x, kkt
    g_cur = Q @ x + c
    kkt = float(np.linalg.norm(x - np.clip(x - step * g_cur, lower, upper)))
    return x, kkt


def _fmt_mat(M: np.ndarray) -> str:
    rows = ["[" + ", ".join(f"{float(v):.4g}" for v in r) + "]" for r in M]
    return "[" + ", ".join(rows) + "]"


def _fmt_vec(v: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(x):.4g}" for x in v) + "]"


def generate_track_a_tasks(
    *,
    num_tasks: int = 48,
    seed: int = 101,
    split: str = "train",
    dims: tuple[int, ...] = (4, 8),
) -> list[TrackATask]:
    """Generate structured engineering linear systems & convex box-QPs (disjoint by seed/split)."""
    rng = np.random.default_rng(seed + (0 if split == "train" else 99991))
    families = (
        "poisson_1d",
        "toeplitz_spd",
        "ridge_normal",
        "box_qp_portfolio",
        "box_qp_control",
    )
    tasks: list[TrackATask] = []
    for idx in range(num_tasks):
        fam = families[idx % len(families)]
        n = dims[idx % len(dims)]
        if fam == "poisson_1d":
            # 1D discrete Helmholtz/Poisson (-u'' + alpha u = f)
            alpha = float(rng.uniform(0.25, 2.5))
            A = np.zeros((n, n), dtype=np.float64)
            for i in range(n):
                A[i, i] = 2.0 + alpha
                if i > 0:
                    A[i, i - 1] = -1.0
                if i + 1 < n:
                    A[i, i + 1] = -1.0
            x_true = rng.uniform(-2.0, 2.0, size=n)
            b = A @ x_true
            x_star = np.linalg.solve(A, b)
            prompt = (
                f"Solve the {n}x{n} SPD linear system A x = b for x in R^{n} "
                f"(1D discrete Helmholtz/Poisson, alpha={alpha:.4g}).\n"
                f"A = {_fmt_mat(A)}\n"
                f"b = {_fmt_vec(b)}\n"
                f"Output continuous solution vector x via numerical readout slots."
            )
            tasks.append(TrackATask(
                task_id=f"tracka-{split}-{idx:03d}-{fam}-n{n}",
                kind="linear_system",
                family=fam,
                dim=n,
                prompt=prompt,
                A=A.astype(np.float32),
                b=b.astype(np.float32),
                x_star=x_star.astype(np.float32),
            ))
        elif fam == "toeplitz_spd":
            rho = float(rng.uniform(0.2, 0.75))
            diag_boost = float(rng.uniform(0.2, 0.8))
            idx_grid = np.arange(n)
            A = (rho ** np.abs(idx_grid[:, None] - idx_grid[None, :])) + diag_boost * np.eye(n)
            x_true = rng.uniform(-1.5, 1.5, size=n)
            b = A @ x_true
            x_star = np.linalg.solve(A, b)
            prompt = (
                f"Solve the {n}x{n} Toeplitz covariance linear system A x = b for x in R^{n}.\n"
                f"A = {_fmt_mat(A)}\n"
                f"b = {_fmt_vec(b)}\n"
                f"Output continuous solution vector x via numerical readout slots."
            )
            tasks.append(TrackATask(
                task_id=f"tracka-{split}-{idx:03d}-{fam}-n{n}",
                kind="linear_system",
                family=fam,
                dim=n,
                prompt=prompt,
                A=A.astype(np.float32),
                b=b.astype(np.float32),
                x_star=x_star.astype(np.float32),
            ))
        elif fam == "ridge_normal":
            M = rng.normal(0.0, 0.6, size=(n + 2, n))
            lam = float(rng.uniform(0.3, 1.5))
            A = (M.T @ M) / (n + 2) + lam * np.eye(n)
            b = rng.uniform(-2.0, 2.0, size=n)
            x_star = np.linalg.solve(A, b)
            prompt = (
                f"Solve the {n}x{n} Ridge regression normal equations A x = b for x in R^{n}.\n"
                f"A = {_fmt_mat(A)}\n"
                f"b = {_fmt_vec(b)}\n"
                f"Output continuous solution vector x via numerical readout slots."
            )
            tasks.append(TrackATask(
                task_id=f"tracka-{split}-{idx:03d}-{fam}-n{n}",
                kind="linear_system",
                family=fam,
                dim=n,
                prompt=prompt,
                A=A.astype(np.float32),
                b=b.astype(np.float32),
                x_star=x_star.astype(np.float32),
            ))
        else:
            # Box-constrained Convex QP: min_{l <= x <= u} 0.5 x^T Q x + c^T x
            M = rng.normal(0.0, 0.5, size=(n + 2, n))
            Q = (M.T @ M) / (n + 2) + float(rng.uniform(0.4, 1.2)) * np.eye(n)
            c = rng.uniform(-2.5, 2.5, size=n)
            if fam == "box_qp_portfolio":
                lower = np.zeros(n, dtype=np.float64)
                upper = rng.uniform(0.6, 1.5, size=n)
            else:
                half = rng.uniform(0.5, 1.5, size=n)
                lower = -half
                upper = half
            x_star, kkt = _solve_box_qp_exact(Q, c, lower, upper)
            assert kkt < 1e-6, f"Exact QP solver did not converge: kkt={kkt}"
            prompt = (
                f"Solve the {n}-variable convex box-constrained QP:\n"
                f"  minimize 0.5 * x^T Q x + c^T x  subject to  l <= x <= u\n"
                f"Q = {_fmt_mat(Q)}\n"
                f"c = {_fmt_vec(c)}\n"
                f"l = {_fmt_vec(lower)}\n"
                f"u = {_fmt_vec(upper)}\n"
                f"Output continuous optimal vector x* via numerical readout slots."
            )
            tasks.append(TrackATask(
                task_id=f"tracka-{split}-{idx:03d}-{fam}-n{n}",
                kind="box_qp",
                family=fam,
                dim=n,
                prompt=prompt,
                A=Q.astype(np.float32),
                b=c.astype(np.float32),
                x_star=x_star.astype(np.float32),
                lower=lower.astype(np.float32),
                upper=upper.astype(np.float32),
            ))
    return tasks


def compute_track_a_loss(
    z_pred: torch.Tensor,
    task: TrackATask,
    *,
    physics_weight: float = 0.5,
    supervised_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable physics-residual + KKT + supervised loss for Track A."""
    x = z_pred[: task.dim]
    A_t = torch.from_numpy(task.A).to(dtype=x.dtype, device=x.device)
    b_t = torch.from_numpy(task.b).to(dtype=x.dtype, device=x.device)
    x_star_t = torch.from_numpy(task.x_star).to(dtype=x.dtype, device=x.device)

    sup_mse = torch.mean((x - x_star_t) ** 2)

    if task.kind == "linear_system":
        resid = A_t @ x - b_t
        b_norm_sq = torch.sum(b_t ** 2).clamp_min(1e-6)
        rel_res_sq = torch.sum(resid ** 2) / b_norm_sq
        loss = supervised_weight * sup_mse + physics_weight * rel_res_sq
        metrics = {
            "mse": float(sup_mse.detach().item()),
            "rel_residual": float(torch.sqrt(rel_res_sq.detach().clamp_min(0.0)).item()),
            "max_abs_err": float(torch.max(torch.abs(x.detach() - x_star_t)).item()),
        }
        return loss, metrics

    # Box-constrained QP: differentiable projected KKT residual + bound feasibility penalty
    assert task.lower is not None and task.upper is not None
    lo_t = torch.from_numpy(task.lower).to(dtype=x.dtype, device=x.device)
    hi_t = torch.from_numpy(task.upper).to(dtype=x.dtype, device=x.device)
    x_proj = torch.clamp(x, min=lo_t, max=hi_t)
    bound_viol = torch.mean((x - x_proj) ** 2)
    grad = A_t @ x_proj + b_t
    # Step size 1 / (||Q||_F + 1) is always <= 1 / L_max and differentiable
    step = 1.0 / (torch.linalg.norm(A_t) + 1.0)
    kkt_vec = x_proj - torch.clamp(x_proj - step * grad, min=lo_t, max=hi_t)
    kkt_sq = torch.mean(kkt_vec ** 2)
    loss = supervised_weight * sup_mse + physics_weight * (kkt_sq + 2.0 * bound_viol)
    metrics = {
        "mse": float(sup_mse.detach().item()),
        "kkt_residual": float(torch.linalg.norm(kkt_vec.detach()).item()),
        "bound_viol": float(torch.sqrt(bound_viol.detach().clamp_min(0.0)).item()),
        "max_abs_err": float(torch.max(torch.abs(x.detach() - x_star_t)).item()),
    }
    return loss, metrics
