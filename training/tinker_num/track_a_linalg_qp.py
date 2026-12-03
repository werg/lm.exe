"""Track A — Differentiable Linear Systems (`Ax = b`) & Box-Constrained Convex QP.

Outputs the complete continuous solution vector x in 1 readout token (`n <= 16` floats/token),
trained end-to-end with differentiable physics residual (`||Ax - b||^2`) and projected KKT
optimality loss backpropagated through the Log-Odds Cancellation Head.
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
from .scalar_token_codec import encode_vector_q10_inline
from .tensor_image_codec import encode_named_tensors_to_sheet, format_tensor_sheet_header


REAL_LINALG_QP_PATH = Path(__file__).resolve().parents[2] / "runs" / "tinker-num-real-data" / "linalg_qp_real.json"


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
    source_dataset: str = ""
    input_image: Image.Image | None = None  # calibrated visual tensor-image of (A, b) / (Q, c, l, u)
    x_init: np.ndarray | None = None        # optional initial iterate for iterative residual refinement (`x = x_init + z`)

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
    dims: tuple[int, ...] = (4, 6, 8, 12, 16),
    real_data_path: Path | None = None,
) -> list[TrackATask]:
    """Load 100% real-data empirical SPD linear systems & convex box-QPs (strictly dataset-disjoint)."""
    path = real_data_path or REAL_LINALG_QP_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Real Track A dataset not found at {path}. Run tools/harvest-tinker-num-real-data.py first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = [
        p for p in payload.get("problems", [])
        if p.get("split") == split and (not dims or int(p["dim"]) in dims)
    ]
    if not candidates:
        raise ValueError(f"No real Track A problems found for split={split!r}, dims={dims!r}")

    # Deterministic stratified order across families so small slices always cover both linear_system & box_qp
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for p in candidates:
        by_fam.setdefault(str(p["family"]), []).append(p)
    rng = np.random.default_rng(seed + (0 if split == "train" else 99991))
    ordered: list[dict[str, Any]] = []
    fams = sorted(by_fam.keys())
    for f in fams:
        perm = rng.permutation(len(by_fam[f]))
        by_fam[f] = [by_fam[f][int(i)] for i in perm]
    max_len = max(len(v) for v in by_fam.values())
    for i in range(max_len):
        for f in fams:
            if i < len(by_fam[f]):
                ordered.append(by_fam[f][i])

    tasks: list[TrackATask] = []
    for p in ordered[:num_tasks]:
        A = np.array(p["A"], dtype=np.float32)
        b = np.array(p["b"], dtype=np.float32)
        x_star = np.array(p["x_star"], dtype=np.float32)
        n = int(p["dim"])
        kind = str(p["kind"])
        fam = str(p["family"])
        src_ds = str(p.get("source_dataset", ""))
        feats = ", ".join(str(x) for x in (p.get("feature_names") or [])[:6])
        if kind == "linear_system":
            sheet_img, sheet_meta = encode_named_tensors_to_sheet([("A", A), ("b", b[:, None])], sheet_size=128)
            vis_hdr = format_tensor_sheet_header(sheet_meta)
            # For high-dim matrices (n >= 12), use visual tensor-image + 1-token/float q10 vectors!
            mat_block = (
                f"{encode_vector_q10_inline(np.diag(A), name='diagA')}\n"
                f"{encode_vector_q10_inline(b, name='b')}\n"
                if n >= 12
                else f"A = {_fmt_mat(A)}\nb = {_fmt_vec(b)}\n"
            )
            prompt = (
                f"Solve the {n}x{n} empirical SPD linear system A x = b ({fam}, dataset '{src_ds}', features: {feats}).\n"
                f"{vis_hdr}\n"
                f"{mat_block}"
                f"Output continuous solution vector x in R^{n} via 1 numerical readout token."
            )
            tasks.append(TrackATask(
                task_id=str(p["task_id"]),
                kind="linear_system",
                family=fam,
                dim=n,
                prompt=prompt,
                A=A,
                b=b,
                x_star=x_star,
                source_dataset=src_ds,
                input_image=sheet_img,
            ))
        else:
            lower = np.array(p["lower"], dtype=np.float32)
            upper = np.array(p["upper"], dtype=np.float32)
            sheet_img, sheet_meta = encode_named_tensors_to_sheet(
                [("Q", A), ("c", b[:, None]), ("l", lower[:, None]), ("u", upper[:, None])],
                sheet_size=128,
            )
            vis_hdr = format_tensor_sheet_header(sheet_meta)
            mat_block = (
                f"{encode_vector_q10_inline(np.diag(A), name='diagQ')}\n"
                f"{encode_vector_q10_inline(b, name='c')}\n"
                f"{encode_vector_q10_inline(lower, name='l')}\n"
                f"{encode_vector_q10_inline(upper, name='u')}\n"
                if n >= 12
                else f"Q = {_fmt_mat(A)}\nc = {_fmt_vec(b)}\nl = {_fmt_vec(lower)}\nu = {_fmt_vec(upper)}\n"
            )
            prompt = (
                f"Solve the {n}-variable convex box-constrained QP ({fam}, dataset '{src_ds}', features: {feats}):\n"
                f"  minimize 0.5 * x^T Q x + c^T x  subject to  l <= x <= u\n"
                f"{vis_hdr}\n"
                f"{mat_block}"
                f"Output continuous optimal vector x* in R^{n} via 1 numerical readout token."
            )
            tasks.append(TrackATask(
                task_id=str(p["task_id"]),
                kind="box_qp",
                family=fam,
                dim=n,
                prompt=prompt,
                A=A,
                b=b,
                x_star=x_star,
                lower=lower,
                upper=upper,
                source_dataset=src_ds,
                input_image=sheet_img,
            ))
    return tasks


def evaluate_linear_system_residual(task: TrackATask, x: np.ndarray) -> float:
    """Return exact observable relative physics residual `||A x - b||_2 / ||b||_2` (zero peeking at x_star)."""
    if task.kind != "linear_system":
        raise ValueError(f"evaluate_linear_system_residual expects kind='linear_system', got {task.kind!r}")
    x_arr = np.asarray(x, dtype=np.float64)[: task.dim]
    A_arr = np.asarray(task.A, dtype=np.float64)
    b_arr = np.asarray(task.b, dtype=np.float64)
    b_norm = max(float(np.linalg.norm(b_arr)), 1e-6)
    return float(np.linalg.norm(A_arr @ x_arr - b_arr) / b_norm)


def build_linear_system_refine_task(
    base_task: TrackATask,
    x_init: np.ndarray,
    *,
    suffix: str = "refine",
) -> TrackATask:
    """Construct a residual-feedback refinement task (`r0 = b - A x0 -> Δx`) from any linear-system TrackATask.

    Shared verbatim between training (`generate_track_a_scaled_and_refine_tasks`) and inference
    (`readout_linear_system_iterative`) so train/test prompts and visual tensor sheets match 100%.
    """
    if base_task.kind != "linear_system":
        raise ValueError(f"build_linear_system_refine_task expects kind='linear_system', got {base_task.kind!r}")
    x0 = np.asarray(x_init, dtype=np.float32)[: base_task.dim].copy()
    r0 = (base_task.b - base_task.A @ x0).astype(np.float32)
    # True solution in full x-space (handles chaining even if base_task itself was a refine task)
    x_true = (
        (base_task.x_init + base_task.x_star).astype(np.float32)
        if base_task.x_init is not None
        else base_task.x_star
    )
    dx_star = (x_true - x0).astype(np.float32)
    sheet_img, sheet_meta = encode_named_tensors_to_sheet(
        [("A", base_task.A), ("x0", x0[:, None]), ("r0", r0[:, None])],
        sheet_size=128,
    )
    vis_hdr = format_tensor_sheet_header(sheet_meta)
    prompt = (
        f"Iterative Residual Refinement for {base_task.dim}x{base_task.dim} real SPD system A x = b (dataset '{base_task.source_dataset}'):\n"
        f"Given current approximate iterate x0 and residual r0 = b - A x0, predict the continuous correction Δx "
        f"such that x1 = x0 + Δx satisfies A x1 = b.\n"
        f"{vis_hdr}\n"
        f"{encode_vector_q10_inline(x0, name='x0')}\n"
        f"{encode_vector_q10_inline(r0, name='r0')}\n"
        f"Output continuous refinement vector Δx in R^{base_task.dim} via {base_task.readout_spec.num_slots} numerical readout token(s)."
    )
    return TrackATask(
        task_id=f"{base_task.task_id}-{suffix}",
        kind="linear_system",
        family=f"{base_task.family}_refine" if not base_task.family.endswith("_refine") else base_task.family,
        dim=base_task.dim,
        prompt=prompt,
        A=base_task.A,
        b=base_task.b,
        x_star=dx_star,
        source_dataset=base_task.source_dataset,
        input_image=sheet_img,
        x_init=x0,
    )


def generate_track_a_scaled_and_refine_tasks(
    *,
    num_multislot: int = 8,
    num_refine: int = 8,
    seed: int = 109,
    split: str = "train",
    real_data_path: Path | None = None,
) -> list[TrackATask]:
    """Generate scaled multi-slot (`n=24..48`, `2-3` readout tokens) real empirical SPD/QP tasks
    plus 2-step iterative residual refinement tasks (`r_0 = b - A x_0 -> Δx`).

    100% real data sourced from `runs/tinker-num-real-data/ml_manifest.json` & `linalg_qp_real.json`.
    """
    from .track_d_ml import REAL_ML_MANIFEST_PATH

    rng = np.random.default_rng(seed + (0 if split == "train" else 88811))
    tasks: list[TrackATask] = []

    # 1. Multi-slot high-dimensional real Gram/covariance SPD systems (n = 24, 32, 48 -> 2-3 readout tokens)
    if REAL_ML_MANIFEST_PATH.is_file() and num_multislot > 0:
        manifest = json.loads(REAL_ML_MANIFEST_PATH.read_text(encoding="utf-8"))
        root = REAL_ML_MANIFEST_PATH.parent
        tables: list[tuple[str, np.ndarray]] = []
        for entry in manifest.get("datasets", []):
            if entry.get("split") != split:
                continue
            npz = root / entry["npz_relpath"]
            if not npz.is_file():
                continue
            with np.load(npz) as data:
                X = data["X"].astype(np.float32)
            # Use samples as rows -> kernel/Gram SPD matrix K = X_sub X_sub^T + lambda I of size n x n!
            if X.ndim == 2 and X.shape[0] >= 48 and X.shape[1] >= 2:
                tables.append((str(entry["name"]), X))
        if tables:
            perm = rng.permutation(len(tables))
            tables = [tables[int(i)] for i in perm]
            target_dims = (24, 32, 48)
            for idx in range(num_multislot):
                ds_name, X_all = tables[idx % len(tables)]
                n = target_dims[idx % len(target_dims)]
                row_sel = rng.choice(X_all.shape[0], size=n, replace=False)
                Xs = X_all[row_sel].astype(np.float64)
                Xs = (Xs - Xs.mean(axis=0, keepdims=True)) / np.maximum(Xs.std(axis=0, keepdims=True), 1e-4)
                # Real empirical linear or RBF kernel ridge SPD matrix K (n x n)
                if idx % 2 == 0:
                    A = (Xs @ Xs.T) / max(1.0, float(Xs.shape[1])) + float(rng.uniform(0.25, 0.55)) * np.eye(n, dtype=np.float64)
                    kname = "linear"
                else:
                    diff = Xs[:, None, :] - Xs[None, :, :]
                    d2 = np.sum(diff ** 2, axis=-1) / max(1.0, float(Xs.shape[1]))
                    A = np.exp(-0.5 * d2) + float(rng.uniform(0.20, 0.50)) * np.eye(n, dtype=np.float64)
                    kname = "rbf"
                A = 0.5 * (A + A.T)
                # Real target vector from standardized feature projection
                col_i = int(idx % max(1, Xs.shape[1]))
                b = Xs[:, col_i] if Xs.shape[1] > 0 else rng.normal(0.0, 1.0, size=n)
                b = (b / max(float(np.linalg.norm(b)), 1.0)) * math.sqrt(n) * 0.5
                x_star = np.linalg.solve(A, b)
                A32, b32, x32 = A.astype(np.float32), b.astype(np.float32), x_star.astype(np.float32)
                sheet_img, sheet_meta = encode_named_tensors_to_sheet([("A", A32), ("b", b32[:, None])], sheet_size=128)
                vis_hdr = format_tensor_sheet_header(sheet_meta)
                slots = math.ceil(n / 16)
                prompt = (
                    f"Solve the {n}x{n} real empirical {kname} kernel-ridge SPD linear system A x = b "
                    f"(dataset '{ds_name}', multi-slot {slots} readout tokens).\n"
                    f"{vis_hdr}\n"
                    f"{encode_vector_q10_inline(np.diag(A32), name='diagA')}\n"
                    f"{encode_vector_q10_inline(b32, name='b')}\n"
                    f"Output continuous solution vector x in R^{n} via {slots} numerical readout tokens."
                )
                tasks.append(TrackATask(
                    task_id=f"tracka-{split}-multislot-{n}d-{idx:03d}-{ds_name}",
                    kind="linear_system",
                    family=f"kernel_ridge_{kname}_{n}d",
                    dim=n,
                    prompt=prompt,
                    A=A32,
                    b=b32,
                    x_star=x32,
                    source_dataset=ds_name,
                    input_image=sheet_img,
                ))

    # 2. Iterative Residual Refinement tasks: given approximate x_0 + residual r_0 = b - A x_0 -> predict Δx!
    if num_refine > 0:
        base_tasks = generate_track_a_tasks(
            num_tasks=max(num_refine * 3, 16), seed=seed + 17, split=split, real_data_path=real_data_path
        )
        lin_tasks = [t for t in base_tasks if t.kind == "linear_system"]
        for idx in range(num_refine):
            bt = lin_tasks[idx % len(lin_tasks)]
            std_scale = max(float(np.std(bt.x_star)), 0.2)
            if split == "train":
                # Diversify initial iterate error regimes during training so the refinement head
                # handles fine polish (0.15x), standard residual (0.25x), coarse 1-shot predictions (0.65x),
                # and near-zero guesses cleanly at inference time.
                regime = idx % 4
                if regime == 0:
                    noise = rng.normal(0.0, 0.25 * std_scale, size=bt.dim).astype(np.float32)
                    x0 = (bt.x_star + noise).astype(np.float32)
                elif regime == 1:
                    noise = rng.normal(0.0, 0.65 * std_scale, size=bt.dim).astype(np.float32)
                    x0 = (bt.x_star + noise).astype(np.float32)
                elif regime == 2:
                    noise = rng.normal(0.0, 0.15 * std_scale, size=bt.dim).astype(np.float32)
                    x0 = (bt.x_star + noise).astype(np.float32)
                else:
                    # Near-zero / damped iterate (simulates conservative 1-shot readout on ill-conditioned A)
                    alpha = float(rng.uniform(0.0, 0.35))
                    noise = rng.normal(0.0, 0.10 * std_scale, size=bt.dim).astype(np.float32)
                    x0 = (alpha * bt.x_star + noise).astype(np.float32)
            else:
                # Keep held-out eval split 100% deterministic & backward-compatible with prior benchmarks!
                noise = rng.normal(0.0, 0.25 * std_scale, size=bt.dim).astype(np.float32)
                x0 = (bt.x_star + noise).astype(np.float32)
            tasks.append(build_linear_system_refine_task(bt, x0, suffix=f"refine-{idx:02d}"))

    return tasks


def compute_track_a_loss(
    z_pred: torch.Tensor,
    task: TrackATask,
    *,
    physics_weight: float = 0.5,
    supervised_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable physics-residual + KKT + supervised loss for Track A (supports iterative refinement!)."""
    z = z_pred[: task.dim]
    A_t = torch.from_numpy(task.A).to(dtype=z.dtype, device=z.device)
    b_t = torch.from_numpy(task.b).to(dtype=z.dtype, device=z.device)
    x_star_t = torch.from_numpy(task.x_star).to(dtype=z.dtype, device=z.device)
    x = z + torch.from_numpy(task.x_init).to(dtype=z.dtype, device=z.device) if task.x_init is not None else z

    sup_mse = torch.mean((z - x_star_t) ** 2)

    if task.kind == "linear_system":
        resid = A_t @ x - b_t
        b_norm_sq = torch.sum(b_t ** 2).clamp_min(1e-6)
        rel_res_sq = torch.sum(resid ** 2) / b_norm_sq
        loss = supervised_weight * sup_mse + physics_weight * rel_res_sq
        metrics = {
            "mse": float(sup_mse.detach().item()),
            "rel_residual": float(torch.sqrt(rel_res_sq.detach().clamp_min(0.0)).item()),
            "max_abs_err": float(torch.max(torch.abs(z.detach() - x_star_t)).item()),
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
