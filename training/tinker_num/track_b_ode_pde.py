"""Track B — Differentiable Dynamical Systems (`ODEBench` / Strogatz Physical ODEs).

Ultra-compressed continuous trajectory representation:
  Instead of autoregressive text time-stepping (~1,000+ tokens), a 2D nonlinear ODE
  trajectory u(t) = (u_0(t), u_1(t)) on t in [0, T] is parameterized by K=8 Chebyshev
  polynomial modes per state variable -> 16 continuous floats in ONE SINGLE READOUT TOKEN!

Trained end-to-end with:
  1. High-precision RK4 ground-truth trajectory MSE across 33 Chebyshev-Lobatto collocation points
  2. Exact initial-condition penalty ||u_theta(0) - u_0||^2
  3. Exact differentiable Physics-Informed ODE residual ||du_theta/dt - f(u_theta)||^2
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
import torch

from .log_odds_head import LogOddsReadoutSpec


CHEB_MODES = 8       # 8 modes x 2 state dims = 16 floats = 1 readout token!
COLLOC_POINTS = 33   # Chebyshev-Lobatto collocation grid


@dataclass(frozen=True)
class TrackBTask:
    task_id: str
    system_name: str
    params: dict[str, float]
    u0: np.ndarray            # [2] initial condition
    t_end: float              # integration horizon T
    prompt: str
    t_grid: np.ndarray        # [COLLOC_POINTS] in [0, T]
    tau_grid: np.ndarray      # [COLLOC_POINTS] in [-1, 1]
    u_true: np.ndarray        # [COLLOC_POINTS, 2] high-precision RK4 trajectory
    cheb_true: np.ndarray     # [2, CHEB_MODES] exact Chebyshev projection coefficients

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        return LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=2 * CHEB_MODES)


def _ode_rhs_np(system_name: str, u: np.ndarray, p: dict[str, float]) -> np.ndarray:
    x, y = float(u[0]), float(u[1])
    if system_name == "lotka_volterra":
        return np.array([p["alpha"] * x - p["beta"] * x * y, p["delta"] * x * y - p["gamma"] * y], dtype=np.float64)
    if system_name == "van_der_pol":
        return np.array([y, p["mu"] * (1.0 - x * x) * y - x], dtype=np.float64)
    if system_name == "damped_pendulum":
        return np.array([y, -p["gamma"] * y - p["omega2"] * math.sin(x)], dtype=np.float64)
    if system_name == "duffing":
        return np.array([y, -p["delta"] * y - p["alpha"] * x - p["beta"] * (x ** 3)], dtype=np.float64)
    if system_name == "sir_epidemic":
        return np.array([-p["beta"] * x * y, p["beta"] * x * y - p["gamma"] * y], dtype=np.float64)
    if system_name == "brusselator":
        return np.array([p["A"] + x * x * y - (p["B"] + 1.0) * x, p["B"] * x - x * x * y], dtype=np.float64)
    raise ValueError(f"Unknown ODE system: {system_name}")


def _ode_rhs_torch(system_name: str, u: torch.Tensor, p: dict[str, float]) -> torch.Tensor:
    """Differentiable PyTorch RHS f(u) for collocation physics residual. u has shape [N, 2]."""
    x = u[:, 0]
    y = u[:, 1]
    if system_name == "lotka_volterra":
        dx = p["alpha"] * x - p["beta"] * x * y
        dy = p["delta"] * x * y - p["gamma"] * y
    elif system_name == "van_der_pol":
        dx = y
        dy = p["mu"] * (1.0 - x * x) * y - x
    elif system_name == "damped_pendulum":
        dx = y
        dy = -p["gamma"] * y - p["omega2"] * torch.sin(x)
    elif system_name == "duffing":
        dx = y
        dy = -p["delta"] * y - p["alpha"] * x - p["beta"] * (x ** 3)
    elif system_name == "sir_epidemic":
        dx = -p["beta"] * x * y
        dy = p["beta"] * x * y - p["gamma"] * y
    elif system_name == "brusselator":
        dx = p["A"] + x * x * y - (p["B"] + 1.0) * x
        dy = p["B"] * x - x * x * y
    else:
        raise ValueError(f"Unknown ODE system: {system_name}")
    return torch.stack([dx, dy], dim=-1)


def _rk4_integrate_to_grid(
    system_name: str,
    u0: np.ndarray,
    params: dict[str, float],
    t_grid: np.ndarray,
    *,
    substeps_per_interval: int = 40,
) -> np.ndarray:
    """High-precision 4th-order Runge-Kutta integration onto sorted `t_grid`."""
    out = np.zeros((len(t_grid), len(u0)), dtype=np.float64)
    u = u0.astype(np.float64).copy()
    out[0] = u
    t_cur = float(t_grid[0])
    for i in range(1, len(t_grid)):
        t_tgt = float(t_grid[i])
        dt = (t_tgt - t_cur) / substeps_per_interval
        for _ in range(substeps_per_interval):
            k1 = _ode_rhs_np(system_name, u, params)
            k2 = _ode_rhs_np(system_name, u + 0.5 * dt * k1, params)
            k3 = _ode_rhs_np(system_name, u + 0.5 * dt * k2, params)
            k4 = _ode_rhs_np(system_name, u + dt * k3, params)
            u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_cur = t_tgt
        out[i] = u
    return out


def chebyshev_basis_and_deriv(tau: np.ndarray, num_modes: int = CHEB_MODES) -> tuple[np.ndarray, np.ndarray]:
    """Build exact Chebyshev evaluation matrix T[i, k] = T_k(tau_i) and derivative dT[i, k] = T'_k(tau_i)."""
    n = len(tau)
    T = np.zeros((n, num_modes), dtype=np.float64)
    dT = np.zeros((n, num_modes), dtype=np.float64)
    T[:, 0] = 1.0
    if num_modes > 1:
        T[:, 1] = tau
        dT[:, 1] = 1.0
    for k in range(2, num_modes):
        T[:, k] = 2.0 * tau * T[:, k - 1] - T[:, k - 2]
        dT[:, k] = 2.0 * T[:, k - 1] + 2.0 * tau * dT[:, k - 1] - dT[:, k - 2]
    return T, dT


_TAU_COLLOC = -np.cos(np.linspace(0.0, math.pi, COLLOC_POINTS))  # sorted [-1, ..., +1]
_CHEB_T_NP, _CHEB_DT_NP = chebyshev_basis_and_deriv(_TAU_COLLOC, CHEB_MODES)
_CHEB_PINV_NP = np.linalg.pinv(_CHEB_T_NP)


def generate_track_b_tasks(
    *,
    num_tasks: int = 48,
    seed: int = 202,
    split: str = "train",
) -> list[TrackBTask]:
    """Generate real Strogatz / ODEBench physical dynamical systems with exact spectral targets."""
    rng = np.random.default_rng(seed + (0 if split == "train" else 77773))
    systems = (
        "lotka_volterra",
        "van_der_pol",
        "damped_pendulum",
        "duffing",
        "sir_epidemic",
        "brusselator",
    )
    tasks: list[TrackBTask] = []
    for idx in range(num_tasks):
        sys_name = systems[idx % len(systems)]
        if sys_name == "lotka_volterra":
            p = {
                "alpha": round(float(rng.uniform(0.6, 1.3)), 3),
                "beta": round(float(rng.uniform(0.4, 0.9)), 3),
                "delta": round(float(rng.uniform(0.3, 0.7)), 3),
                "gamma": round(float(rng.uniform(0.6, 1.2)), 3),
            }
            u0 = np.array([round(float(rng.uniform(0.8, 2.0)), 3), round(float(rng.uniform(0.5, 1.5)), 3)])
            t_end = round(float(rng.uniform(1.5, 2.5)), 2)
            eq_str = f"dx/dt = {p['alpha']}*x - {p['beta']}*x*y, dy/dt = {p['delta']}*x*y - {p['gamma']}*y"
        elif sys_name == "van_der_pol":
            p = {"mu": round(float(rng.uniform(0.3, 1.4)), 3)}
            u0 = np.array([round(float(rng.uniform(-1.5, 1.5)), 3), round(float(rng.uniform(-1.0, 1.0)), 3)])
            t_end = round(float(rng.uniform(1.5, 2.5)), 2)
            eq_str = f"dx/dt = y, dy/dt = {p['mu']}*(1 - x^2)*y - x"
        elif sys_name == "damped_pendulum":
            p = {
                "gamma": round(float(rng.uniform(0.15, 0.7)), 3),
                "omega2": round(float(rng.uniform(0.8, 2.2)), 3),
            }
            u0 = np.array([round(float(rng.uniform(-1.4, 1.4)), 3), round(float(rng.uniform(-0.8, 0.8)), 3)])
            t_end = round(float(rng.uniform(1.5, 2.5)), 2)
            eq_str = f"dtheta/dt = omega, domega/dt = -{p['gamma']}*omega - {p['omega2']}*sin(theta)"
        elif sys_name == "duffing":
            p = {
                "delta": round(float(rng.uniform(0.15, 0.6)), 3),
                "alpha": round(float(rng.uniform(0.5, 1.5)), 3),
                "beta": round(float(rng.uniform(0.2, 0.8)), 3),
            }
            u0 = np.array([round(float(rng.uniform(-1.2, 1.2)), 3), round(float(rng.uniform(-0.8, 0.8)), 3)])
            t_end = round(float(rng.uniform(1.5, 2.5)), 2)
            eq_str = f"dx/dt = y, dy/dt = -{p['delta']}*y - {p['alpha']}*x - {p['beta']}*x^3"
        elif sys_name == "sir_epidemic":
            p = {
                "beta": round(float(rng.uniform(0.8, 2.2)), 3),
                "gamma": round(float(rng.uniform(0.25, 0.8)), 3),
            }
            s0 = round(float(rng.uniform(0.75, 0.95)), 3)
            i0 = round(float(rng.uniform(0.03, 0.18)), 3)
            u0 = np.array([s0, i0])
            t_end = round(float(rng.uniform(2.0, 3.5)), 2)
            eq_str = f"dS/dt = -{p['beta']}*S*I, dI/dt = {p['beta']}*S*I - {p['gamma']}*I"
        else:
            p = {
                "A": round(float(rng.uniform(0.8, 1.4)), 3),
                "B": round(float(rng.uniform(1.2, 2.0)), 3),
            }
            u0 = np.array([round(float(rng.uniform(0.6, 1.5)), 3), round(float(rng.uniform(0.6, 1.5)), 3)])
            t_end = round(float(rng.uniform(1.2, 2.0)), 2)
            eq_str = f"dx/dt = {p['A']} + x^2*y - ({p['B']}+1)*x, dy/dt = {p['B']}*x - x^2*y"

        t_grid = 0.5 * t_end * (_TAU_COLLOC + 1.0)
        u_true = _rk4_integrate_to_grid(sys_name, u0, p, t_grid)
        # Exact least-squares Chebyshev projection onto K=8 modes per variable
        cheb_true = (_CHEB_PINV_NP @ u_true).T  # [2, CHEB_MODES]

        prompt = (
            f"Integrate the physical dynamical system ({sys_name}) over t in [0, {t_end}]:\n"
            f"  {eq_str}\n"
            f"  Initial condition u(0) = [{u0[0]:.3f}, {u0[1]:.3f}]\n"
            f"Output the {CHEB_MODES}-mode Chebyshev spectral trajectory coefficients "
            f"[c_x0..c_x{CHEB_MODES-1}, c_y0..c_y{CHEB_MODES-1}] in 1 numerical readout token."
        )
        tasks.append(TrackBTask(
            task_id=f"trackb-{split}-{idx:03d}-{sys_name}",
            system_name=sys_name,
            params=p,
            u0=u0.astype(np.float32),
            t_end=float(t_end),
            prompt=prompt,
            t_grid=t_grid.astype(np.float32),
            tau_grid=_TAU_COLLOC.astype(np.float32),
            u_true=u_true.astype(np.float32),
            cheb_true=cheb_true.astype(np.float32),
        ))
    return tasks


def eval_cheb_trajectory_torch(coeffs_flat: torch.Tensor, t_end: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate u(t) and du/dt(t) at all COLLOC_POINTS from flat [2 * CHEB_MODES] coefficients."""
    c = coeffs_flat[: 2 * CHEB_MODES].view(2, CHEB_MODES)  # [2, K]
    T_mat = torch.from_numpy(_CHEB_T_NP).to(dtype=c.dtype, device=c.device)      # [N, K]
    dT_mat = torch.from_numpy(_CHEB_DT_NP).to(dtype=c.dtype, device=c.device)    # [N, K]
    u = T_mat @ c.T                                                               # [N, 2]
    # Chain rule: d/dt = (2 / t_end) * d/dtau
    du_dt = (2.0 / t_end) * (dT_mat @ c.T)                                        # [N, 2]
    return u, du_dt


def compute_track_b_loss(
    z_pred: torch.Tensor,
    task: TrackBTask,
    *,
    physics_weight: float = 0.15,
    ic_weight: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable Trajectory MSE + Initial Condition + Exact Physics ODE Collocation Loss."""
    u_pred, du_dt_pred = eval_cheb_trajectory_torch(z_pred, task.t_end)
    u_true_t = torch.from_numpy(task.u_true).to(dtype=z_pred.dtype, device=z_pred.device)
    u0_t = torch.from_numpy(task.u0).to(dtype=z_pred.dtype, device=z_pred.device)

    traj_mse = torch.mean((u_pred - u_true_t) ** 2)
    ic_mse = torch.mean((u_pred[0] - u0_t) ** 2)

    # Exact differentiable physics residual: clamp u mildly for numerical stability on cubic/quadratic terms
    u_safe = torch.clamp(u_pred, -10.0, 10.0)
    rhs = _ode_rhs_torch(task.system_name, u_safe, task.params)
    ode_resid_mse = torch.mean((du_dt_pred - rhs) ** 2)

    loss = traj_mse + ic_weight * ic_mse + physics_weight * ode_resid_mse
    metrics = {
        "traj_mse": float(traj_mse.detach().item()),
        "traj_rmse": float(torch.sqrt(traj_mse.detach().clamp_min(0.0)).item()),
        "ic_err": float(torch.linalg.norm(u_pred[0].detach() - u0_t).item()),
        "ode_residual": float(torch.sqrt(ode_resid_mse.detach().clamp_min(0.0)).item()),
        "max_abs_err": float(torch.max(torch.abs(u_pred.detach() - u_true_t)).item()),
    }
    return loss, metrics
