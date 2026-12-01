"""Track D — Differentiable Machine Learning & In-Context Meta-Optimization (`tinker_num`).

Trains the Log-Odds Cancellation Head as a token-efficient (1-3 readout tokens) differentiable
HyperNetwork, Meta-Learner, and AutoML Optimizer on REAL public tabular & time-series datasets
(`mwaskom/seaborn-data`: iris, penguins, titanic, geyser, mpg, diamonds, tips, car_crashes,
taxis, healthexp, flights, seaice, dowjones, fmri) with STRICT dataset-level train/eval split!

Subtracks (all 100% end-to-end differentiable in pure PyTorch + RL reward ready):
  1. `ml_logreg` (1 readout token = 16 floats):
     Synthesize binary/3-class classifier weights `(W, b)` directly from `(X_train, y_train)`,
     differentiating through validation cross-entropy + L2 regularization.
  2. `ml_mlp_hypernet` (3 readout tokens = 48 floats, `H=7` hidden units -> 43 params):
     One-shot 2-layer nonlinear MLP weight synthesis (`d_in=4 -> 7 -> 1`), differentiating
     through the synthesized MLP's functional predictions on `(X_val, y_val)` (100% permutation-invariant!).
  3. `ml_gp_kernel` (1 readout token = 16 floats, 6 active GP kernel params):
     Synthesize RBF + Periodic + Linear + Noise Gaussian Process hyperparameters on real
     time-series, differentiating through exact Cholesky Negative Log Marginal Likelihood (NLML)!
  4. `ml_gmm_cluster` (2 readout tokens = 32 floats, K=3 diagonal Gaussians in 2D -> 15 params):
     Unsupervised density estimation via exact differentiable `logsumexp` mixture NLL.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .log_odds_head import LogOddsReadoutSpec
from .tensor_image_codec import encode_named_tensors_to_sheet, format_tensor_sheet_header


REAL_ML_DATA_ROOT = Path(__file__).resolve().parents[2] / "runs" / "tinker-num-real-data"
REAL_ML_MANIFEST_PATH = REAL_ML_DATA_ROOT / "ml_manifest.json"


MLP_IN_DIM = 4
MLP_HIDDEN = 7
MLP_PARAM_COUNT = MLP_HIDDEN * MLP_IN_DIM + MLP_HIDDEN + MLP_HIDDEN + 1  # 28 + 7 + 7 + 1 = 43 <= 3*16=48
GMM_K = 3
GMM_DIM = 2
GMM_PARAM_COUNT = GMM_K * (1 + 2 * GMM_DIM)  # K * (log_pi + mu_x + mu_y + log_sx + log_sy) = 15
GP_PARAM_COUNT = 6  # (log_rbf_var, log_rbf_ls, log_per_var, log_per_ls, log_period, log_noise)


@dataclass(frozen=True)
class TrackDTask:
    task_id: str
    subtrack: str  # "ml_logreg" | "ml_mlp_hypernet" | "ml_gp_kernel" | "ml_gmm_cluster"
    dataset_name: str
    prompt: str
    X_train: np.ndarray        # [N_tr, d]
    y_train: np.ndarray | None # [N_tr]
    X_val: np.ndarray          # [N_val, d]
    y_val: np.ndarray | None   # [N_val]
    num_classes: int = 1       # 1 for regression / unsupervised, 2 for binary, 3 for 3-class
    input_image: Image.Image | None = None  # visual tensor-image of (X_train, y_train)

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        if self.subtrack == "ml_logreg":
            d = self.X_train.shape[1]
            c_out = 1 if self.num_classes <= 2 else self.num_classes
            dim = c_out * (d + 1)
            return LogOddsReadoutSpec(num_slots=max(1, math.ceil(dim / 16)), floats_per_slot=16, output_dim=dim)
        if self.subtrack == "ml_mlp_hypernet":
            return LogOddsReadoutSpec(num_slots=3, floats_per_slot=16, output_dim=MLP_PARAM_COUNT)
        if self.subtrack == "ml_gp_kernel":
            return LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=GP_PARAM_COUNT)
        if self.subtrack == "ml_gmm_cluster":
            return LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=GMM_PARAM_COUNT)
        raise ValueError(f"Unknown Track D subtrack: {self.subtrack}")


# ---------------------------------------------------------------------------
# Real-Dataset CSV Loader (`mwaskom/seaborn-data`)
# ---------------------------------------------------------------------------

def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _extract_numeric_matrix(
    rows: list[dict[str, str]],
    feature_cols: list[str],
    target_col: str | None = None,
    *,
    categorical_target: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    X_list: list[list[float]] = []
    y_raw: list[Any] = []
    for r in rows:
        try:
            feats = [float(r[c]) for c in feature_cols]
            if any(not math.isfinite(v) for v in feats):
                continue
            if target_col is not None:
                tv = r.get(target_col, "").strip()
                if not tv:
                    continue
                if categorical_target:
                    y_raw.append(tv)
                else:
                    fv = float(tv)
                    if not math.isfinite(fv):
                        continue
                    y_raw.append(fv)
            X_list.append(feats)
        except (ValueError, KeyError, TypeError):
            continue
    X = np.array(X_list, dtype=np.float32)
    if target_col is None:
        return X, None, []
    if categorical_target:
        classes = sorted(set(y_raw))
        cmap = {c: i for i, c in enumerate(classes)}
        y = np.array([cmap[v] for v in y_raw], dtype=np.int64)
        return X, y, classes
    y = np.array(y_raw, dtype=np.float32)
    return X, y, []


def _standardize(X_tr: np.ndarray, X_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X_tr - mu) / sd).astype(np.float32), ((X_val - mu) / sd).astype(np.float32)


def _fmt_table(X: np.ndarray, y: np.ndarray | None, max_rows: int = 20) -> str:
    lines: list[str] = []
    for i in range(min(max_rows, len(X))):
        fv = ", ".join(f"{float(v):.2f}" for v in X[i])
        if y is None:
            lines.append(f"[{fv}]")
        elif np.issubdtype(y.dtype, np.integer):
            lines.append(f"[{fv}] -> {int(y[i])}")
        else:
            lines.append(f"[{fv}] -> {float(y[i]):.3f}")
    return "\n".join(lines)


def _sample_split(
    rng: np.random.Generator,
    X: np.ndarray,
    y: np.ndarray | None,
    n_train: int,
    n_val: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]:
    n = len(X)
    total = min(n, n_train + n_val)
    perm = rng.permutation(n)[:total]
    cut = max(4, min(n_train, total - max(4, total // 3)))
    tr_idx, va_idx = perm[:cut], perm[cut:]
    X_tr, X_va = _standardize(X[tr_idx], X[va_idx])
    if y is None:
        return X_tr, None, X_va, None
    return X_tr, y[tr_idx], X_va, y[va_idx]


def load_real_ml_category(
    split: str,
    category: str,
    *,
    manifest_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load all cached real-world `.npz` datasets for `(split, category)` from `ml_manifest.json`."""
    mp = manifest_path or REAL_ML_MANIFEST_PATH
    if not mp.is_file():
        raise FileNotFoundError(
            f"Real ML manifest not found at {mp}. Run tools/harvest-tinker-num-real-data.py first."
        )
    root = mp.parent
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for entry in manifest.get("datasets", []):
        if entry.get("split") != split or entry.get("category") != category:
            continue
        npz_path = root / entry["npz_relpath"]
        with np.load(npz_path) as data:
            rec = {
                "name": str(entry["name"]),
                "X": data["X"].astype(np.float32),
                "top4_indices": data["top4_indices"].astype(np.int64),
                "top2_indices": data["top2_indices"].astype(np.int64),
                "num_classes": int(entry.get("num_classes") or 1),
                "source_repo": str(entry.get("source_repo", "")),
            }
            if "y" in data:
                rec["y"] = data["y"]
        out.append(rec)
    if not out:
        raise ValueError(f"No real ML datasets found for split={split!r}, category={category!r}")
    return out


def _select_top_k_features(X: np.ndarray, indices: np.ndarray, k: int) -> np.ndarray:
    idx = [int(i) for i in indices if 0 <= int(i) < X.shape[1]]
    if not idx:
        idx = list(range(min(k, X.shape[1])))
    while len(idx) < k:
        idx.append(idx[len(idx) % len(idx)])
    return X[:, idx[:k]].astype(np.float32)


def _select_varied_k_features(
    X: np.ndarray,
    indices: np.ndarray,
    k: int,
    idx: int,
    num_ds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Use top-k ranked features on first pass, then vary real feature subsets across scaled passes."""
    if idx < num_ds or X.shape[1] <= k:
        return _select_top_k_features(X, indices, k)
    cols = rng.choice(X.shape[1], size=k, replace=False)
    return X[:, cols].astype(np.float32)


def generate_track_d_tasks(
    *,
    data_dir: Path | None = None,
    num_per_subtrack: int = 12,
    seed: int = 404,
    split: str = "train",
) -> list[TrackDTask]:
    """Harvest real ML tasks from ALL strictly dataset-disjoint UCI / vega / seaborn datasets."""
    mp = (data_dir / "ml_manifest.json") if (data_dir is not None and (data_dir / "ml_manifest.json").is_file()) else REAL_ML_MANIFEST_PATH
    rng = np.random.default_rng(seed + (0 if split == "train" else 55553))
    tasks: list[TrackDTask] = []

    # 1. `ml_logreg` across all real classification datasets (12 train / 7 unseen eval)
    cls_ds = load_real_ml_category(split, "classification", manifest_path=mp)
    for idx in range(num_per_subtrack):
        ds = cls_ds[idx % len(cls_ds)]
        name = ds["name"]
        X_full = _select_varied_k_features(ds["X"], ds["top4_indices"], 4, idx, len(cls_ds), rng)
        y_raw = ds["y"].astype(np.int64)
        n_cls_raw = int(ds["num_classes"])
        # Keep <=3 classes for 1-token (<=15 floats); binarize >3-class datasets cleanly (class 0 vs rest)
        if n_cls_raw > 3:
            y = (y_raw > 0).astype(np.int64)
            n_cls = 2
        else:
            y = y_raw
            n_cls = max(2, n_cls_raw)
        X_tr, y_tr, X_va, y_va = _sample_split(rng, X_full, y, n_train=20, n_val=24)
        c_out = 1 if n_cls <= 2 else n_cls
        d = X_tr.shape[1]
        sheet_img, sheet_meta = encode_named_tensors_to_sheet([("X_tr", X_tr), ("y_tr", y_tr.astype(np.float32)[:, None])], sheet_size=128)
        prompt = (
            f"Fit a standardized linear classifier ({n_cls} classes, {d} features) on real dataset '{name}':\n"
            f"{format_tensor_sheet_header(sheet_meta)}\n"
            f"{_fmt_table(X_tr, y_tr, max_rows=12)}\n"
            f"Output flattened weights [W ({c_out}x{d}), b ({c_out})] in 1 numerical readout token."
        )
        tasks.append(TrackDTask(
            task_id=f"trackd-{split}-logreg-{idx:03d}-{name}",
            subtrack="ml_logreg",
            dataset_name=name,
            prompt=prompt,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            num_classes=n_cls,
            input_image=sheet_img,
        ))

    # 2. `ml_mlp_hypernet` across all real regression datasets (11 train / 5 unseen eval)
    reg_ds = load_real_ml_category(split, "regression", manifest_path=mp)
    for idx in range(num_per_subtrack):
        ds = reg_ds[idx % len(reg_ds)]
        name = ds["name"]
        X_full = _select_varied_k_features(ds["X"], ds["top4_indices"], MLP_IN_DIM, idx, len(reg_ds), rng)
        y_raw = ds["y"].astype(np.float32)
        X_tr, y_tr, X_va, y_va = _sample_split(rng, X_full, y_raw, n_train=20, n_val=30)
        assert y_tr is not None and y_va is not None
        y_mu, y_sd = float(y_tr.mean()), float(max(y_tr.std(), 1e-6))
        y_tr_n = ((y_tr - y_mu) / y_sd).astype(np.float32)
        y_va_n = ((y_va - y_mu) / y_sd).astype(np.float32)
        sheet_img, sheet_meta = encode_named_tensors_to_sheet([("X_tr", X_tr), ("y_tr", y_tr_n[:, None])], sheet_size=128)
        prompt = (
            f"Synthesize weights for a 2-layer tanh MLP ({MLP_IN_DIM} -> {MLP_HIDDEN} -> 1, {MLP_PARAM_COUNT} params) "
            f"for standardized regression on real dataset '{name}':\n"
            f"{format_tensor_sheet_header(sheet_meta)}\n"
            f"{_fmt_table(X_tr, y_tr_n, max_rows=12)}\n"
            f"Output flattened [W1, b1, W2, b2] in 3 numerical readout tokens."
        )
        tasks.append(TrackDTask(
            task_id=f"trackd-{split}-mlp-{idx:03d}-{name}",
            subtrack="ml_mlp_hypernet",
            dataset_name=name,
            prompt=prompt,
            X_train=X_tr,
            y_train=y_tr_n,
            X_val=X_va,
            y_val=y_va_n,
            num_classes=1,
            input_image=sheet_img,
        ))

    # 3. `ml_gp_kernel` across all real time-series datasets (12 train / 7 unseen eval)
    ts_ds = load_real_ml_category(split, "time_series", manifest_path=mp)
    for idx in range(num_per_subtrack):
        ds = ts_ds[idx % len(ts_ds)]
        name = ds["name"]
        vals = ds["y"].astype(np.float32)
        win_target = 30 if idx < len(ts_ds) else int(rng.integers(24, 37))
        win = min(len(vals), win_target)
        start = int(rng.integers(0, max(1, len(vals) - win + 1)))
        seg = vals[start : start + win]
        seg_n = ((seg - seg.mean()) / max(float(seg.std()), 1e-6)).astype(np.float32)
        t_all = np.linspace(0.0, 1.0, len(seg_n), dtype=np.float32)[:, None]
        tr_mask = np.arange(len(seg_n)) % 3 != 2
        X_tr, y_tr = t_all[tr_mask], seg_n[tr_mask]
        X_va, y_va = t_all[~tr_mask], seg_n[~tr_mask]
        prompt = (
            f"Optimize Gaussian Process composite kernel (RBF + Periodic + Noise) hyperparameters "
            f"[log_rbf_var, log_rbf_ls, log_per_var, log_per_ls, log_period, log_noise] on real series '{name}':\n"
            f"{_fmt_table(X_tr, y_tr, max_rows=20)}\n"
            "Output the 6 continuous kernel log-parameters in 1 numerical readout token."
        )
        tasks.append(TrackDTask(
            task_id=f"trackd-{split}-gp-{idx:03d}-{name}",
            subtrack="ml_gp_kernel",
            dataset_name=name,
            prompt=prompt,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            num_classes=1,
        ))

    # 4. `ml_gmm_cluster` across all real clustering datasets (8 train / 3 unseen eval)
    gmm_ds = load_real_ml_category(split, "clustering", manifest_path=mp)
    for idx in range(num_per_subtrack):
        ds = gmm_ds[idx % len(gmm_ds)]
        name = ds["name"]
        X_2d = _select_varied_k_features(ds["X"], ds["top2_indices"], 2, idx, len(gmm_ds), rng)
        X_tr, _, X_va, _ = _sample_split(rng, X_2d, None, n_train=24, n_val=32)
        prompt = (
            f"Fit a {GMM_K}-component diagonal Gaussian Mixture Model (GMM) to standardized 2D points from real dataset '{name}':\n"
            f"{_fmt_table(X_tr, None, max_rows=24)}\n"
            f"Output {GMM_PARAM_COUNT} continuous parameters [log_pi_k, mu_x_k, mu_y_k, log_sx_k, log_sy_k] in 1 readout token."
        )
        tasks.append(TrackDTask(
            task_id=f"trackd-{split}-gmm-{idx:03d}-{name}",
            subtrack="ml_gmm_cluster",
            dataset_name=name,
            prompt=prompt,
            X_train=X_tr,
            y_train=None,
            X_val=X_va,
            y_val=None,
            num_classes=1,
        ))

    return tasks


# ---------------------------------------------------------------------------
# Differentiable Pure-PyTorch Losses & End-to-End RL Rewards
# ---------------------------------------------------------------------------

def compute_track_d_loss(
    z_pred: torch.Tensor,
    task: TrackDTask,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable meta-learning / HyperNetwork / marginal-likelihood loss for Track D."""
    X_tr = torch.from_numpy(task.X_train).to(dtype=z_pred.dtype, device=z_pred.device)
    X_va = torch.from_numpy(task.X_val).to(dtype=z_pred.dtype, device=z_pred.device)

    if task.subtrack == "ml_logreg":
        assert task.y_train is not None and task.y_val is not None
        y_tr = torch.from_numpy(task.y_train).to(device=z_pred.device)
        y_va = torch.from_numpy(task.y_val).to(device=z_pred.device)
        d = X_tr.shape[1]
        if task.num_classes <= 2:
            w = z_pred[:d]
            b = z_pred[d]
            logits_tr = X_tr @ w + b
            logits_va = X_va @ w + b
            loss_tr = F.binary_cross_entropy_with_logits(logits_tr, y_tr.to(dtype=z_pred.dtype))
            loss_va = F.binary_cross_entropy_with_logits(logits_va, y_va.to(dtype=z_pred.dtype))
            acc_va = float(((logits_va.detach() > 0.0).to(dtype=torch.int64) == y_va).float().mean().item())
            reg = 1e-3 * torch.mean(w ** 2)
        else:
            c = task.num_classes
            W = z_pred[: c * d].view(c, d)
            b = z_pred[c * d : c * (d + 1)]
            logits_tr = X_tr @ W.T + b
            logits_va = X_va @ W.T + b
            loss_tr = F.cross_entropy(logits_tr, y_tr.long())
            loss_va = F.cross_entropy(logits_va, y_va.long())
            acc_va = float((logits_va.detach().argmax(dim=-1) == y_va.long()).float().mean().item())
            reg = 1e-3 * torch.mean(W ** 2)
        loss = 0.5 * loss_tr + 0.5 * loss_va + reg
        return loss, {
            "val_ce": float(loss_va.detach().item()),
            "val_acc": acc_va,
        }

    if task.subtrack == "ml_mlp_hypernet":
        assert task.y_train is not None and task.y_val is not None
        y_tr = torch.from_numpy(task.y_train).to(dtype=z_pred.dtype, device=z_pred.device)
        y_va = torch.from_numpy(task.y_val).to(dtype=z_pred.dtype, device=z_pred.device)
        # Unpack 2-layer tanh MLP (4 -> 7 -> 1)
        p = z_pred[:MLP_PARAM_COUNT]
        i0 = MLP_HIDDEN * MLP_IN_DIM
        i1 = i0 + MLP_HIDDEN
        i2 = i1 + MLP_HIDDEN
        W1 = p[:i0].view(MLP_HIDDEN, MLP_IN_DIM)
        b1 = p[i0:i1]
        W2 = p[i1:i2]
        b2 = p[i2]

        def _fwd(X: torch.Tensor) -> torch.Tensor:
            return torch.tanh(X @ W1.T + b1) @ W2 + b2

        pred_tr = _fwd(X_tr)
        pred_va = _fwd(X_va)
        mse_tr = torch.mean((pred_tr - y_tr) ** 2)
        mse_va = torch.mean((pred_va - y_va) ** 2)
        reg = 1e-3 * torch.mean(p ** 2)
        loss = 0.4 * mse_tr + 0.6 * mse_va + reg
        var_va = float(torch.var(y_va).clamp_min(1e-6).item())
        r2_va = 1.0 - float(mse_va.detach().item()) / var_va
        return loss, {
            "val_mse": float(mse_va.detach().item()),
            "val_r2": float(max(-2.0, r2_va)),
        }

    if task.subtrack == "ml_gp_kernel":
        assert task.y_train is not None and task.y_val is not None
        y_tr = torch.from_numpy(task.y_train).to(dtype=z_pred.dtype, device=z_pred.device)
        y_va = torch.from_numpy(task.y_val).to(dtype=z_pred.dtype, device=z_pred.device)
        p = torch.clamp(z_pred[:GP_PARAM_COUNT], -4.0, 4.0)
        rbf_var = torch.exp(p[0])
        rbf_ls = torch.exp(p[1]).clamp(0.03, 5.0)
        per_var = torch.exp(p[2])
        per_ls = torch.exp(p[3]).clamp(0.05, 5.0)
        period = torch.exp(p[4]).clamp(0.05, 2.0)
        noise_var = torch.exp(p[5]).clamp(1e-3, 2.0)

        def _kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            diff = a[:, 0:1] - b[:, 0:1].T
            k_rbf = rbf_var * torch.exp(-0.5 * (diff / rbf_ls) ** 2)
            k_per = per_var * torch.exp(-2.0 * (torch.sin(math.pi * diff / period) ** 2) / (per_ls ** 2))
            return k_rbf + k_per

        n = X_tr.shape[0]
        K_tt = _kernel(X_tr, X_tr) + (noise_var + 1e-4) * torch.eye(n, dtype=z_pred.dtype, device=z_pred.device)
        L = torch.linalg.cholesky(K_tt)
        alpha = torch.cholesky_solve(y_tr.unsqueeze(-1), L).squeeze(-1)
        # Exact GP Negative Log Marginal Likelihood (per data point)
        nlml = (0.5 * torch.dot(y_tr, alpha) + torch.sum(torch.log(torch.diagonal(L))) + 0.5 * n * math.log(2.0 * math.pi)) / n

        # Differentiable predictive mean & MSE on held-out validation points
        K_vt = _kernel(X_va, X_tr)
        mu_va = K_vt @ alpha
        val_mse = torch.mean((mu_va - y_va) ** 2)
        loss = nlml + 0.5 * val_mse
        return loss, {
            "gp_nlml": float(nlml.detach().item()),
            "val_mse": float(val_mse.detach().item()),
        }

    if task.subtrack == "ml_gmm_cluster":
        # Unpack K=3 diagonal 2D Gaussians (15 floats) with fixed symmetry-breaking prior centers
        g = z_pred[:GMM_PARAM_COUNT].view(GMM_K, 1 + 2 * GMM_DIM)
        log_pi = F.log_softmax(g[:, 0], dim=0)                        # [K]
        prior_mu = torch.tensor(
            [[-0.9, -0.6], [0.0, 0.8], [0.9, -0.6]],
            dtype=z_pred.dtype,
            device=z_pred.device,
        )
        mu = prior_mu + torch.tanh(g[:, 1 : 1 + GMM_DIM]) * 2.5       # [K, 2]
        log_sigma = torch.clamp(g[:, 1 + GMM_DIM :], -2.0, 1.5)       # [K, 2]
        sigma = torch.exp(log_sigma)                                  # [K, 2]

        def _nll(X: torch.Tensor) -> torch.Tensor:
            # X: [N, 2] -> [N, 1, 2] vs mu [1, K, 2]
            diff = (X.unsqueeze(1) - mu.unsqueeze(0)) / sigma.unsqueeze(0)
            log_prob_comp = -0.5 * torch.sum(diff ** 2 + 2.0 * log_sigma.unsqueeze(0) + math.log(2.0 * math.pi), dim=-1)
            log_mix = torch.logsumexp(log_pi.unsqueeze(0) + log_prob_comp, dim=-1)  # [N]
            return -torch.mean(log_mix)

        nll_tr = _nll(X_tr)
        nll_va = _nll(X_va)
        loss = 0.5 * nll_tr + 0.5 * nll_va
        return loss, {
            "train_nll": float(nll_tr.detach().item()),
            "val_nll": float(nll_va.detach().item()),
        }

    raise ValueError(f"Unknown Track D subtrack: {task.subtrack}")


def compute_track_d_rl_reward(z_pred: torch.Tensor, task: TrackDTask) -> float:
    """Bounded [0, 1] end-to-end RL reward directly optimizing held-out ML generalization."""
    with torch.no_grad():
        loss, m = compute_track_d_loss(z_pred, task)
        if not math.isfinite(float(loss.item())):
            return 0.0
        if task.subtrack == "ml_logreg":
            # Blend exact 0-1 validation accuracy (70%) + calibrated likelihood (30%)
            return float(0.7 * m["val_acc"] + 0.3 * math.exp(-max(0.0, m["val_ce"])))
        if task.subtrack == "ml_mlp_hypernet":
            return float(max(0.0, min(1.0, 0.5 * max(0.0, m["val_r2"]) + 0.5 * math.exp(-max(0.0, m["val_mse"])))))
        if task.subtrack == "ml_gp_kernel":
            return float(math.exp(-max(0.0, m["val_mse"])))
        if task.subtrack == "ml_gmm_cluster":
            # Baseline N(0, I) 2D NLL is ~2.84; reward beats isotropic baseline smoothly
            return float(max(0.0, min(1.0, math.exp(-max(0.0, m["val_nll"] - 1.2) * 0.5))))
    return 0.0
