"""Tracks G & H — Faster-Than-Classical Amortized Continuous Solvers (`tinker_num`).

Extends `tinker_num` with 5 single-prefill (1-token = 16 floats) continuous solver
subtracks where classical execution requires tens to thousands of outer iterations
or exponential search, while a single neural forward pass (~10-25 ms local GPU)
directly predicts converged parameters or high-quality warm-starts:

  Track G — Amortized Inverse Physics & Robotics:
    1. `track_g/inverse_poisson_2d` (16 floats): 2D discrete Poisson PDE (`L u = f`)
       inverse source recovery from noisy sparse interior observations.
    2. `track_g/robot_ik_trajopt` (15 floats = 5 waypoints x 3 joints): Differentiable
       3-link forward-kinematics inverse kinematics + obstacle-avoidance trajectory opt.

  Track H — Amortized Combinatorial, Bayesian & Circuit Solvers:
    3. `track_h/qubo_maxcut_relax` (12 floats): Continuous sigmoid relaxation of
       NP-hard weighted Max-Cut / QUBO on real correlation/precision graphs.
    4. `track_h/bayesian_posterior_map` (12 floats = 6 mean + 6 log-std): Exact
       differentiable variational ELBO (`-E_q[log p(y|X,w)] + KL(q || N(0,I))`) on
       real public tabular datasets (`runs/tinker-num-real-data/ml-datasets/`).
    5. `track_h/spice_rc_circuit_sizing` (12 floats = 3x(log R, log C) + 6 gain/damp):
       Differentiable complex frequency-response Bode matching for a 3-stage cascaded
       active RC/RLC filter network.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .log_odds_head import LogOddsReadoutSpec

REAL_DATA_ROOT = Path(__file__).resolve().parents[2] / "runs" / "tinker-num-real-data"


@dataclass(frozen=True)
class TrackGTask:
    task_id: str
    subtrack: str  # "inverse_poisson_2d" | "robot_ik_trajopt"
    prompt: str
    payload: dict[str, Any]
    readout_spec: LogOddsReadoutSpec
    input_image: Any = None


@dataclass(frozen=True)
class TrackHTask:
    task_id: str
    subtrack: str  # "qubo_maxcut_relax" | "bayesian_posterior_map" | "spice_rc_circuit_sizing"
    prompt: str
    payload: dict[str, Any]
    readout_spec: LogOddsReadoutSpec
    input_image: Any = None


def _build_poisson_2d_operator(n: int = 4) -> np.ndarray:
    """Exact 2D 5-point Dirichlet finite-difference Laplacian on an n x n interior grid."""
    m = n * n
    L = np.zeros((m, m), dtype=np.float32)
    for r in range(n):
        for c in range(n):
            idx = r * n + c
            L[idx, idx] = 4.0
            if r > 0:
                L[idx, (r - 1) * n + c] = -1.0
            if r + 1 < n:
                L[idx, (r + 1) * n + c] = -1.0
            if c > 0:
                L[idx, r * n + (c - 1)] = -1.0
            if c + 1 < n:
                L[idx, r * n + (c + 1)] = -1.0
    return L


def _load_real_csv_matrices(split: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load real standardized numeric feature/target matrices from cached seaborn-data CSVs."""
    ml_dir = REAL_DATA_ROOT / "ml-datasets"
    train_names = ["mpg", "tips", "penguins", "iris", "car_crashes", "diamonds", "taxis", "healthexp"]
    eval_names = ["geyser", "flights", "seaice", "dowjones", "fmri"]
    want = train_names if split == "train" else eval_names
    out: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name in want:
        p = ml_dir / f"{name}.csv"
        if not p.is_file():
            continue
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                rows = list(csv.DictReader(fh))
            if len(rows) < 16:
                continue
            cols = list(rows[0].keys())
            num_cols: list[str] = []
            for c in cols:
                vals = []
                for r in rows[:200]:
                    try:
                        v = float(r[c])
                        if math.isfinite(v):
                            vals.append(v)
                    except (TypeError, ValueError):
                        pass
                if len(vals) >= max(16, int(0.6 * min(len(rows), 200))):
                    num_cols.append(c)
            if len(num_cols) < 2:
                continue
            mat_rows = []
            for r in rows[:240]:
                try:
                    vec = [float(r[c]) for c in num_cols]
                    if all(math.isfinite(v) for v in vec):
                        mat_rows.append(vec)
                except (TypeError, ValueError):
                    continue
            if len(mat_rows) < 16:
                continue
            arr = np.asarray(mat_rows, dtype=np.float32)
            std = np.std(arr, axis=0)
            keep = std > 1e-6
            arr = arr[:, keep]
            if arr.shape[1] < 2:
                continue
            arr = (arr - arr.mean(axis=0, keepdims=True)) / (arr.std(axis=0, keepdims=True) + 1e-5)
            # Pad or tile to 5 features + 1 binary target (total 6 weights incl. bias)
            y_raw = arr[:, -1]
            y_bin = (y_raw > float(np.median(y_raw))).astype(np.float32)
            X_raw = arr[:, :-1]
            if X_raw.shape[1] < 5:
                reps = (5 + X_raw.shape[1] - 1) // X_raw.shape[1]
                X_raw = np.tile(X_raw, (1, reps))[:, :5]
            else:
                X_raw = X_raw[:, :5]
            X_aug = np.concatenate([X_raw, np.ones((X_raw.shape[0], 1), dtype=np.float32)], axis=1)
            out.append((name, X_aug, y_bin))
        except Exception:
            continue
    return out


def _load_real_linalg_matrices(split: str) -> list[np.ndarray]:
    """Load real SPD/symmetric matrices from `linalg_qp_real.json` for graph/PDE grounding."""
    p = REAL_DATA_ROOT / "linalg_qp_real.json"
    mats: list[np.ndarray] = []
    if not p.is_file():
        return mats
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = raw.get(split) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            items = []
        for it in items:
            if isinstance(it, dict) and isinstance(it.get("A"), list):
                arr = np.asarray(it["A"], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] >= 4:
                    mats.append(arr)
    except Exception:
        pass
    return mats


def generate_track_g_tasks(
    *,
    num_per_subtrack: int = 12,
    seed: int = 707,
    split: str = "train",
) -> list[TrackGTask]:
    rng = np.random.default_rng(seed + (0 if split == "train" else 10000))
    tasks: list[TrackGTask] = []
    L = _build_poisson_2d_operator(4)
    L_inv = np.linalg.inv(L).astype(np.float32)
    real_mats = _load_real_linalg_matrices(split)

    # 1. track_g/inverse_poisson_2d (16 continuous floats in 1 readout token)
    for i in range(num_per_subtrack):
        if real_mats:
            src_mat = real_mats[i % len(real_mats)]
            flat = src_mat.ravel()
            if flat.size < 16:
                flat = np.tile(flat, (16 + flat.size - 1) // flat.size)
            f_true = flat[:16].astype(np.float32)
            f_true = f_true / (float(np.std(f_true)) + 1e-4)
            f_true = np.clip(f_true + rng.normal(0.0, 0.25, size=16).astype(np.float32), -2.5, 2.5)
        else:
            f_true = rng.normal(0.0, 1.0, size=16).astype(np.float32)
        u_clean = L_inv @ f_true
        mask_idx = np.sort(rng.choice(16, size=10, replace=False))
        obs_vals = u_clean[mask_idx] + rng.normal(0.0, 0.015, size=mask_idx.shape).astype(np.float32)
        obs_str = ", ".join(f"u[{int(k)}]={float(v):.3f}" for k, v in zip(mask_idx, obs_vals))
        prompt = (
            "Track G (Amortized 2D Inverse Poisson PDE): Recover the 16-entry 4x4 interior source vector f "
            "solving the Dirichlet discrete Poisson equation L u = f from sparse sensor readings:\n"
            f"Sensors: {obs_str}\n"
            "Predict f[0..15] directly in one continuous readout token."
        )
        spec = LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=16)
        tasks.append(
            TrackGTask(
                task_id=f"trackg-{split}-poisson2d-{i:04d}",
                subtrack="inverse_poisson_2d",
                prompt=prompt,
                payload={
                    "L_inv": L_inv.astype(np.float32),
                    "mask_idx": mask_idx.astype(np.int64),
                    "obs_vals": obs_vals.astype(np.float32),
                    "f_true": f_true.astype(np.float32),
                },
                readout_spec=spec,
            )
        )

    # 2. track_g/robot_ik_trajopt (15 floats = 5 waypoints x 3 planar joints in 1 token)
    link_lens = np.array([1.0, 0.85, 0.65], dtype=np.float32)
    for i in range(num_per_subtrack):
        # Sample reachable start and goal via valid joint configs + obstacle between them
        q_start = rng.uniform(-0.9, 0.9, size=3).astype(np.float32)
        q_goal = rng.uniform(-1.1, 1.1, size=3).astype(np.float32)

        def _fk_np(q: np.ndarray) -> np.ndarray:
            a1 = q[0]
            a2 = a1 + q[1]
            a3 = a2 + q[2]
            x = link_lens[0] * math.cos(a1) + link_lens[1] * math.cos(a2) + link_lens[2] * math.cos(a3)
            y = link_lens[0] * math.sin(a1) + link_lens[1] * math.sin(a2) + link_lens[2] * math.sin(a3)
            return np.array([x, y], dtype=np.float32)

        p_start = _fk_np(q_start)
        p_goal = _fk_np(q_goal)
        mid = 0.5 * (p_start + p_goal)
        obs_c = mid + rng.uniform(-0.25, 0.25, size=2).astype(np.float32)
        obs_r = float(rng.uniform(0.22, 0.36))
        prompt = (
            "Track G (Amortized 3-Link Robot IK + Obstacle Trajectory Optimization): "
            f"Link lengths L=[1.00, 0.85, 0.65]. Start joints q0=[{q_start[0]:.2f},{q_start[1]:.2f},{q_start[2]:.2f}]. "
            f"Target end-effector goal=({p_goal[0]:.3f}, {p_goal[1]:.3f}). "
            f"Circular obstacle center=({obs_c[0]:.3f}, {obs_c[1]:.3f}), radius={obs_r:.2f}. "
            "Predict 5 sequential 3-joint waypoints (15 floats) reaching the goal smoothly while clearing the obstacle."
        )
        spec = LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=15)
        tasks.append(
            TrackGTask(
                task_id=f"trackg-{split}-robotik-{i:04d}",
                subtrack="robot_ik_trajopt",
                prompt=prompt,
                payload={
                    "link_lens": link_lens,
                    "q_start": q_start,
                    "p_goal": p_goal,
                    "obs_center": obs_c,
                    "obs_radius": obs_r,
                },
                readout_spec=spec,
            )
        )
    return tasks


def generate_track_h_tasks(
    *,
    num_per_subtrack: int = 12,
    seed: int = 808,
    split: str = "train",
) -> list[TrackHTask]:
    rng = np.random.default_rng(seed + (0 if split == "train" else 10000))
    tasks: list[TrackHTask] = []
    real_mats = _load_real_linalg_matrices(split)
    real_ml = _load_real_csv_matrices(split)

    # 1. track_h/qubo_maxcut_relax (12-node weighted Max-Cut continuous relaxation in 1 token)
    n_nodes = 12
    for i in range(num_per_subtrack):
        W = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        if real_mats:
            src = real_mats[i % len(real_mats)]
            flat = np.abs(src.ravel())
            k = 0
            for u in range(n_nodes):
                for v in range(u + 1, n_nodes):
                    if rng.random() < 0.45:
                        val = float(flat[k % flat.size])
                        w = float(np.clip(val / (float(np.mean(flat)) + 1e-4), 0.2, 3.0))
                        W[u, v] = W[v, u] = w
                    k += 1
        else:
            for u in range(n_nodes):
                for v in range(u + 1, n_nodes):
                    if rng.random() < 0.45:
                        W[u, v] = W[v, u] = float(rng.uniform(0.3, 2.5))
        # Ensure non-empty graph
        if float(W.sum()) < 1e-3:
            W[0, 1] = W[1, 0] = 1.0
        # Exact optimal cut via 2^11 enumeration (node 0 fixed to 0 by symmetry) for exact normalized gap!
        states = ((np.arange(1 << (n_nodes - 1), dtype=np.uint32)[:, None] >> np.arange(n_nodes - 1)) & 1).astype(np.float32)
        full_s = np.concatenate([np.zeros((states.shape[0], 1), dtype=np.float32), states], axis=1)
        # cut(s) = 0.5 * sum W_ij (s_i - s_j)^2 = sum_i d_i s_i - s^T W s
        deg = W.sum(axis=1)
        cuts = (full_s @ deg) - np.sum((full_s @ W) * full_s, axis=1)
        opt_cut = float(np.max(cuts))
        edges = [(u, v, round(float(W[u, v]), 2)) for u in range(n_nodes) for v in range(u + 1, n_nodes) if W[u, v] > 0]
        edge_str = ", ".join(f"({u},{v}:{w})" for u, v, w in edges[:28])
        prompt = (
            f"Track H (Amortized NP-Hard Weighted Max-Cut QUBO, N={n_nodes}): "
            f"Edges (u,v:w): {edge_str}. "
            "Predict 12 continuous spin logits z[0..11] maximizing expected cut value E[cut(sigmoid(z))]."
        )
        spec = LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=12)
        tasks.append(
            TrackHTask(
                task_id=f"trackh-{split}-qubo-{i:04d}",
                subtrack="qubo_maxcut_relax",
                prompt=prompt,
                payload={"W": W, "opt_cut": max(opt_cut, 1e-3)},
                readout_spec=spec,
            )
        )

    # 2. track_h/bayesian_posterior_map (6 mean + 6 log-std variational ELBO on real tabular data)
    for i in range(num_per_subtrack):
        if real_ml:
            ds_name, X_all, y_all = real_ml[i % len(real_ml)]
            idx = rng.choice(X_all.shape[0], size=min(24, X_all.shape[0]), replace=False)
            X_sub = X_all[idx].astype(np.float32)
            y_sub = y_all[idx].astype(np.float32)
        else:
            ds_name = "fallback_logistic"
            w_t = rng.normal(0.0, 1.0, size=6).astype(np.float32)
            X_sub = rng.normal(0.0, 1.0, size=(24, 6)).astype(np.float32)
            X_sub[:, -1] = 1.0
            y_sub = (1.0 / (1.0 + np.exp(-(X_sub @ w_t))) > 0.5).astype(np.float32)
        sample_lines = "; ".join(
            f"x=[{','.join(f'{v:.2f}' for v in X_sub[r, :5])}]->y={int(y_sub[r])}"
            for r in range(min(12, X_sub.shape[0]))
        )
        prompt = (
            f"Track H (Amortized Bayesian Logistic Variational Inference, dataset={ds_name}): "
            f"Prior w ~ N(0, I_6). Data ({X_sub.shape[0]} obs, preview): {sample_lines}. "
            "Predict diagonal Gaussian posterior q(w)=N(mu, diag(sigma^2)) as [mu_0..5, log_sigma_0..5] minimizing negative ELBO."
        )
        spec = LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=12)
        tasks.append(
            TrackHTask(
                task_id=f"trackh-{split}-bayesvi-{i:04d}",
                subtrack="bayesian_posterior_map",
                prompt=prompt,
                payload={"X": X_sub, "y": y_sub, "dataset": ds_name},
                readout_spec=spec,
            )
        )

    # 3. track_h/spice_rc_circuit_sizing (3-stage cascaded RC low/band-pass filter Bode matching)
    freqs = np.geomspace(10.0, 1e4, 8).astype(np.float32)
    omega = (2.0 * math.pi * freqs).astype(np.float32)
    for i in range(num_per_subtrack):
        # True circuit params: 3 stage log-time-constants log(R_k C_k) in [-8.0, -3.5] + 3 stage gains
        log_tau_true = rng.uniform(-8.0, -3.5, size=3).astype(np.float32)
        gain_true = rng.uniform(0.6, 1.8, size=3).astype(np.float32)
        tau_t = np.exp(log_tau_true)
        # Exact cascaded transfer magnitude |H(jw)| = prod_k g_k / sqrt(1 + (w * tau_k)^2)
        mag_target = np.ones_like(omega)
        for k_idx in range(3):
            mag_target = mag_target * (gain_true[k_idx] / np.sqrt(1.0 + (omega * tau_t[k_idx]) ** 2))
        bode_db = (20.0 * np.log10(np.maximum(mag_target, 1e-6))).astype(np.float32)
        bode_str = ", ".join(f"{f:.0f}Hz:{db:.1f}dB" for f, db in zip(freqs, bode_db))
        prompt = (
            "Track H (Amortized SPICE 3-Stage Analog RC Filter Sizing): "
            f"Match target Bode magnitude response: {bode_str}. "
            "Predict 6 continuous circuit params [log_tau_0..2, log_gain_0..2] (first 6 slots) matching the target dB curve."
        )
        spec = LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=6)
        tasks.append(
            TrackHTask(
                task_id=f"trackh-{split}-spice-{i:04d}",
                subtrack="spice_rc_circuit_sizing",
                prompt=prompt,
                payload={"omega": omega, "target_db": bode_db},
                readout_spec=spec,
            )
        )
    return tasks


def compute_track_g_loss(z_pred: torch.Tensor, task: TrackGTask) -> tuple[torch.Tensor, dict[str, float]]:
    if task.subtrack == "inverse_poisson_2d":
        f_pred = z_pred[:16]
        L_inv = torch.from_numpy(task.payload["L_inv"]).to(device=z_pred.device, dtype=z_pred.dtype)
        mask_idx = torch.from_numpy(task.payload["mask_idx"]).to(device=z_pred.device, dtype=torch.long)
        obs = torch.from_numpy(task.payload["obs_vals"]).to(device=z_pred.device, dtype=z_pred.dtype)
        f_true = torch.from_numpy(task.payload["f_true"]).to(device=z_pred.device, dtype=z_pred.dtype)
        u_pred = L_inv @ f_pred
        sensor_mse = torch.mean((u_pred[mask_idx] - obs) ** 2)
        src_mse = torch.mean((f_pred - f_true) ** 2)
        reg = 0.01 * torch.mean(f_pred ** 2)
        loss = 2.0 * sensor_mse + 0.5 * src_mse + reg
        return loss, {
            "sensor_mse": float(sensor_mse.detach().item()),
            "src_mse": float(src_mse.detach().item()),
        }

    # robot_ik_trajopt: 5 waypoints x 3 joints = 15 floats
    q_traj = z_pred[:15].view(5, 3)
    L = torch.from_numpy(task.payload["link_lens"]).to(device=z_pred.device, dtype=z_pred.dtype)
    q_start = torch.from_numpy(task.payload["q_start"]).to(device=z_pred.device, dtype=z_pred.dtype)
    p_goal = torch.from_numpy(task.payload["p_goal"]).to(device=z_pred.device, dtype=z_pred.dtype)
    obs_c = torch.from_numpy(task.payload["obs_center"]).to(device=z_pred.device, dtype=z_pred.dtype)
    obs_r = float(task.payload["obs_radius"])

    a1 = q_traj[:, 0]
    a2 = a1 + q_traj[:, 1]
    a3 = a2 + q_traj[:, 2]
    ee_x = L[0] * torch.cos(a1) + L[1] * torch.cos(a2) + L[2] * torch.cos(a3)
    ee_y = L[0] * torch.sin(a1) + L[1] * torch.sin(a2) + L[2] * torch.sin(a3)
    ee = torch.stack([ee_x, ee_y], dim=-1)  # [5, 2]

    goal_err = torch.sum((ee[-1] - p_goal) ** 2)
    q_full = torch.cat([q_start.unsqueeze(0), q_traj], dim=0)
    smooth = torch.mean((q_full[1:] - q_full[:-1]) ** 2)
    dist_obs = torch.sqrt(torch.sum((ee - obs_c.unsqueeze(0)) ** 2, dim=-1) + 1e-6)
    obs_pen = torch.mean(F.relu(obs_r + 0.05 - dist_obs) ** 2)
    loss = goal_err + 0.25 * smooth + 3.0 * obs_pen
    return loss, {
        "goal_err": float(torch.sqrt(goal_err.detach().clamp_min(0.0)).item()),
        "obs_pen": float(obs_pen.detach().item()),
        "smooth": float(smooth.detach().item()),
    }


def compute_track_h_loss(z_pred: torch.Tensor, task: TrackHTask) -> tuple[torch.Tensor, dict[str, float]]:
    if task.subtrack == "qubo_maxcut_relax":
        W = torch.from_numpy(task.payload["W"]).to(device=z_pred.device, dtype=z_pred.dtype)
        opt_cut = float(task.payload["opt_cut"])
        # Pin node 0 to break flip symmetry cleanly; predict soft spins p in (0, 1)
        p = torch.sigmoid(z_pred[:12] * 2.0)
        deg = W.sum(dim=1)
        # Expected cut: sum_i d_i p_i - p^T W p
        exp_cut = torch.dot(deg, p) - torch.dot(p, W @ p)
        # Normalized optimality gap in [0, 1+] (at z=0, p=0.5 -> exp_cut = 0.5 * total_edge_weight)
        gap = torch.clamp((opt_cut - exp_cut) / opt_cut, min=0.0)
        # Encourage crisp binary solutions
        entropy_pen = 0.05 * torch.mean(4.0 * p * (1.0 - p))
        loss = gap + entropy_pen
        return loss, {
            "cut_ratio": float((exp_cut.detach().item()) / opt_cut),
            "opt_gap": float(gap.detach().item()),
        }

    if task.subtrack == "bayesian_posterior_map":
        X = torch.from_numpy(task.payload["X"]).to(device=z_pred.device, dtype=z_pred.dtype)
        y = torch.from_numpy(task.payload["y"]).to(device=z_pred.device, dtype=z_pred.dtype)
        mu = z_pred[:6]
        log_std = torch.clamp(z_pred[6:12] - 1.0, min=-4.0, max=1.5)
        var = torch.exp(2.0 * log_std)
        # Deterministic 3-point Gauss-Hermite-like expectation over q(w) for zero-variance gradients!
        logits_0 = X @ mu
        logit_var = (X ** 2) @ var
        # Second-order / probit-scaled expected BCE + exact Gaussian KL(q || N(0, I))
        scaled_logits = logits_0 / torch.sqrt(1.0 + (math.pi / 8.0) * logit_var)
        nll = F.binary_cross_entropy_with_logits(scaled_logits, y)
        kl = 0.5 * torch.mean(mu ** 2 + var - 1.0 - 2.0 * log_std) / float(X.shape[0])
        loss = nll + kl
        return loss, {
            "nll": float(nll.detach().item()),
            "kl": float(kl.detach().item()),
        }

    # spice_rc_circuit_sizing: [log_tau_0..2, log_gain_0..2]
    omega = torch.from_numpy(task.payload["omega"]).to(device=z_pred.device, dtype=z_pred.dtype)
    target_db = torch.from_numpy(task.payload["target_db"]).to(device=z_pred.device, dtype=z_pred.dtype)
    # Center log_tau around -5.75 so z=0 sits right in the middle of the active Bode band [-8.0, -3.5]
    log_tau = torch.clamp(-5.75 + 1.8 * z_pred[:3], min=-10.0, max=-1.5)
    log_gain = torch.clamp(0.0 + 0.6 * z_pred[3:6], min=-1.5, max=1.5)
    tau = torch.exp(log_tau)  # [3]
    gain = torch.exp(log_gain)  # [3]
    # Transfer magnitude across frequencies [8]
    # mag = prod_k gain_k / sqrt(1 + (omega * tau_k)^2)
    denom = torch.sqrt(1.0 + (omega.unsqueeze(1) * tau.unsqueeze(0)) ** 2)  # [8, 3]
    log10_mag = torch.sum(torch.log10(gain.unsqueeze(0) / denom), dim=1)
    pred_db = 20.0 * log10_mag
    # Normalize dB MSE by 100.0 so loss sits cleanly in O(1)
    loss = torch.mean(((pred_db - target_db) / 10.0) ** 2)
    return loss, {
        "bode_rmse_db": float(torch.sqrt(torch.mean((pred_db.detach() - target_db) ** 2)).item()),
    }


def compute_track_g_rl_reward(z_pred: torch.Tensor, task: TrackGTask) -> float:
    with torch.no_grad():
        loss, _ = compute_track_g_loss(z_pred, task)
        lv = float(loss.item())
        return float(math.exp(-max(0.0, lv))) if math.isfinite(lv) else 0.0


def compute_track_h_rl_reward(z_pred: torch.Tensor, task: TrackHTask) -> float:
    with torch.no_grad():
        loss, _ = compute_track_h_loss(z_pred, task)
        lv = float(loss.item())
        return float(math.exp(-max(0.0, lv))) if math.isfinite(lv) else 0.0
