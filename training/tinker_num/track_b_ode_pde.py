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

import ast
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .log_odds_head import LogOddsReadoutSpec


CHEB_MODES = 8       # 8 modes x 2 state dims = 16 floats = 1 readout token!
COLLOC_POINTS = 33   # Chebyshev-Lobatto collocation grid
REAL_ODEBENCH_PATH = Path(__file__).resolve().parents[2] / "runs" / "tinker-num-real-data" / "odebench_real.json"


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
    eq_exprs: tuple[str, str] | None = None  # real ODEBench substituted RHS strings

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        return LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=2 * CHEB_MODES)


def _eval_safe_ode_ast_torch(node: ast.AST, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Safe differentiable PyTorch AST evaluator for real ODEBench substituted equations."""
    if isinstance(node, ast.Expression):
        return _eval_safe_ode_ast_torch(node.body, x0, x1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return torch.full_like(x0, float(node.value))
    if isinstance(node, ast.Name):
        if node.id == "x_0":
            return x0
        if node.id == "x_1":
            return x1
        if node.id == "pi":
            return torch.full_like(x0, math.pi)
        raise ValueError(f"Unsupported symbol in ODE expression: {node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_safe_ode_ast_torch(node.operand, x0, x1)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
        raise ValueError(f"Unsupported unary op: {node.op}")
    if isinstance(node, ast.BinOp):
        a = _eval_safe_ode_ast_torch(node.left, x0, x1)
        b = _eval_safe_ode_ast_torch(node.right, x0, x1)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            # Safe denominator away from zero during early training exploration
            denom = torch.where(torch.abs(b) < 1e-2, torch.where(b >= 0, torch.full_like(b, 1e-2), torch.full_like(b, -1e-2)), b)
            return a / denom
        if isinstance(node.op, ast.Pow):
            # Integer powers stay exact & negative-base safe; fractional powers clamp base positive
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and float(node.right.value).is_integer():
                return a ** int(node.right.value)
            return torch.clamp(a, min=1e-4) ** b
        raise ValueError(f"Unsupported binary op: {node.op}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        arg = _eval_safe_ode_ast_torch(node.args[0], x0, x1)
        fn = node.func.id
        if fn == "sin":
            return torch.sin(arg)
        if fn == "cos":
            return torch.cos(arg)
        if fn == "tan":
            c = torch.cos(arg)
            c = torch.where(torch.abs(c) < 1e-2, torch.where(c >= 0, torch.full_like(c, 1e-2), torch.full_like(c, -1e-2)), c)
            return torch.sin(arg) / c
        if fn == "cot":
            s = torch.sin(arg)
            s = torch.where(torch.abs(s) < 1e-2, torch.where(s >= 0, torch.full_like(s, 1e-2), torch.full_like(s, -1e-2)), s)
            return torch.cos(arg) / s
        if fn == "sinh":
            return torch.sinh(torch.clamp(arg, -6.0, 6.0))
        if fn == "cosh":
            return torch.cosh(torch.clamp(arg, -6.0, 6.0))
        if fn == "exp":
            return torch.exp(torch.clamp(arg, -6.0, 6.0))
        if fn == "tanh":
            return torch.tanh(arg)
        if fn == "log":
            return torch.log(torch.clamp(arg, min=1e-4))
        if fn == "sqrt":
            return torch.sqrt(torch.clamp(arg, min=1e-4))
        if fn in ("abs", "Abs"):
            return torch.abs(arg)
        raise ValueError(f"Unsupported call in ODE expression: {fn}")
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _ode_exprs_rhs_torch(eq_exprs: tuple[str, str], u: torch.Tensor) -> torch.Tensor:
    x0 = u[:, 0]
    x1 = u[:, 1]
    dx0 = _eval_safe_ode_ast_torch(ast.parse(eq_exprs[0], mode="eval"), x0, x1)
    dx1 = _eval_safe_ode_ast_torch(ast.parse(eq_exprs[1], mode="eval"), x0, x1)
    return torch.stack([dx0, dx1], dim=-1)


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
    real_data_path: Path | None = None,
) -> list[TrackBTask]:
    """Load 100% real MIT-licensed Strogatz / ODEBench dynamical systems (disjoint by system ID)."""
    path = real_data_path or REAL_ODEBENCH_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Real ODEBench dataset not found at {path}. Run tools/harvest-tinker-num-real-data.py first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in payload.get("trajectories", []) if r.get("split") == split]
    if not rows:
        raise ValueError(f"No ODEBench trajectories found for split={split!r}")
    # Stratify by odebench_id first so every small batch covers maximum distinct physical systems
    by_sys: dict[int, list[dict]] = {}
    for r in rows:
        by_sys.setdefault(int(r["odebench_id"]), []).append(r)
    rng = np.random.default_rng(seed + (0 if split == "train" else 77773))
    sys_ids = sorted(by_sys.keys())
    sys_ids = [sys_ids[int(i)] for i in rng.permutation(len(sys_ids))]
    ordered_rows: list[dict] = []
    max_per = max(len(v) for v in by_sys.values())
    for k in range(max_per):
        for sid in sys_ids:
            if k < len(by_sys[sid]):
                ordered_rows.append(by_sys[sid][k])
    tasks: list[TrackBTask] = []
    for r in ordered_rows[:num_tasks]:
        eq_sub = tuple(str(e) for e in r["eq_substituted"])
        assert len(eq_sub) == 2
        u0 = np.array(r["u0"], dtype=np.float32)
        t_end = float(r["t_end"])
        sys_name = f"odebench_{r['odebench_id']}"
        desc = str(r.get("eq_description", sys_name))
        var_desc = str(r.get("var_description", "x_0, x_1"))
        prompt = (
            f"Integrate the real ODEBench/Strogatz dynamical system ({desc}; variables: {var_desc}) over t in [0, {t_end:g}]:\n"
            f"  dx_0/dt = {eq_sub[0]}\n"
            f"  dx_1/dt = {eq_sub[1]}\n"
            f"  Initial condition u(0) = [{u0[0]:.4g}, {u0[1]:.4g}]\n"
            f"Output the {CHEB_MODES}-mode Chebyshev spectral trajectory coefficients "
            f"[c_x0_0..c_x0_{CHEB_MODES-1}, c_x1_0..c_x1_{CHEB_MODES-1}] in 1 numerical readout token."
        )
        tasks.append(TrackBTask(
            task_id=str(r["task_id"]),
            system_name=sys_name,
            params={"odebench_id": float(r["odebench_id"])},
            u0=u0,
            t_end=t_end,
            prompt=prompt,
            t_grid=np.array(r["t_grid"], dtype=np.float32),
            tau_grid=np.array(r["tau_grid"], dtype=np.float32),
            u_true=np.array(r["u_true"], dtype=np.float32),
            cheb_true=np.array(r["cheb_true"], dtype=np.float32),
            eq_exprs=eq_sub,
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
    rhs = (
        _ode_exprs_rhs_torch(task.eq_exprs, u_safe)
        if task.eq_exprs is not None
        else _ode_rhs_torch(task.system_name, u_safe, task.params)
    )
    ode_resid_mse = torch.mean(torch.clamp((du_dt_pred - rhs) ** 2, max=1e4))

    loss = traj_mse + ic_weight * ic_mse + physics_weight * ode_resid_mse
    metrics = {
        "traj_mse": float(traj_mse.detach().item()),
        "traj_rmse": float(torch.sqrt(traj_mse.detach().clamp_min(0.0)).item()),
        "ic_err": float(torch.linalg.norm(u_pred[0].detach() - u0_t).item()),
        "ode_residual": float(torch.sqrt(ode_resid_mse.detach().clamp_min(0.0)).item()),
        "max_abs_err": float(torch.max(torch.abs(u_pred.detach() - u_true_t)).item()),
    }
    return loss, metrics
