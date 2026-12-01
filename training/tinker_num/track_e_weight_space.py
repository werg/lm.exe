"""Track E — Differentiable Weight-Space Programming & Large-Step Semantic Neural Adaptation.

Inspired by *Sparks of Weight-Space Programming* (Takehi et al., Nov 2026) and *Text-to-LoRA*,
extended with our exact Log-Odds Cancellation Head (`1-4` continuous readout tokens) and native
vision input (`ImageChunk`):

Instead of tiny local SGD steps, the model inspects a target neural network's current weights
`theta_cur` together with **semantic text feedback** and/or **visual feedback** (rendered INR
images or 2D decision-boundary plots) and outputs a **single large-step direct weight edit**
`Delta_theta` (or rank-2 LoRA update `B @ A`) in 1-4 readout tokens!

Subtracks (all 100% end-to-end differentiable in pure PyTorch + Stage 2 GRPO RL ready):
  1. `wsp_semantic_patch_cls` (1 readout token):
     Direct surgical weight patch `theta_new = theta_cur + Delta_theta` repairing a corrupted
     or miscalibrated real-dataset classifier from text diagnostic feedback + preservation loss.
  2. `wsp_lora_adapt` (3 readout tokens = 48 floats):
     Text-to-LoRA large-step adaptation `W_new = W_base + B @ A` adapting a pretrained MLP to a
     new semantic regime / task shift on real datasets (`mwaskom/seaborn-data`).
  3. `wsp_visual_feedback_inr` (4 readout tokens = 51 params):
     Visual-feedback direct weight update of a Coordinate-MLP / SIREN Implicit Neural
     Representation (`2 -> 8 (sin) -> 3`): takes `(current_INR_render_PNG, theta_cur, edit_text)`,
     outputs `Delta_theta`, re-renders `f_{theta_cur + Delta_theta}(x, y)` differentiably, and
     backpropagates exact pixel L1 + SSIM loss!
  4. `wsp_visual_boundary_patch` (2 readout tokens = 25 params):
     Visual decision-boundary plot (`PNG` showing current classifier boundary + misclassified
     real data points) + critique -> large-step weight update `Delta_theta` for a 2-layer
     nonlinear classifier (`2 -> 6 (tanh) -> 1`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .log_odds_head import LogOddsReadoutSpec
from .tensor_image_codec import encode_named_tensors_to_sheet, format_tensor_sheet_header
from .track_c_vision_graphics import (
    _pil_to_tensor_np,
    apply_affine_grade_warp_torch,
    differentiable_ssim,
    image_l1_ssim_loss,
    load_real_oss_image_bank,
)
from .track_d_ml import (
    REAL_ML_MANIFEST_PATH,
    _sample_split,
    _select_top_k_features,
    load_real_ml_category,
)


# Coordinate-MLP / SIREN INR: 2 -> 8 (sin) -> 3  =>  2*8 + 8 + 8*3 + 3 = 51 params (4 readout tokens)
INR_H = 8
INR_PARAM_COUNT = 2 * INR_H + INR_H + INR_H * 3 + 3  # 51
INR_SIZE = 48

# 2D Nonlinear Boundary Classifier: 2 -> 6 (tanh) -> 1  =>  2*6 + 6 + 6 + 1 = 25 params (2 readout tokens)
BND_H = 6
BND_PARAM_COUNT = 2 * BND_H + BND_H + BND_H + 1  # 25

# Pretrained Base MLP for Text-to-LoRA: 4 -> 8 (tanh) -> 1, rank-2 LoRA on W1 [8,4] + delta b1,W2,b2
# LoRA params: A1 [2, 4]=8, B1 [8, 2]=16, db1 [8]=8, dW2 [8]=8, db2 [1]=1 => 41 params (3 readout tokens)
LORA_IN = 4
LORA_H = 8
LORA_R = 2
LORA_PARAM_COUNT = LORA_R * LORA_IN + LORA_H * LORA_R + LORA_H + LORA_H + 1  # 41


@dataclass(frozen=True)
class TrackETask:
    task_id: str
    subtrack: str  # "wsp_semantic_patch_cls" | "wsp_lora_adapt" | "wsp_visual_feedback_inr" | "wsp_visual_boundary_patch"
    dataset_name: str
    prompt: str
    base_weights: np.ndarray            # current/base neural network parameters
    X_eval: np.ndarray | None = None    # target/broken slice inputs
    y_eval: np.ndarray | None = None    # target/broken slice labels
    X_preserve: np.ndarray | None = None  # already-working slice (must not regress!)
    y_preserve: np.ndarray | None = None
    num_classes: int = 2
    input_image: Image.Image | None = None      # visual feedback PNG (INR render or boundary plot)
    target_image: np.ndarray | None = None      # [3, H, W] float32 target render for INR

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        if self.subtrack == "wsp_semantic_patch_cls":
            dim = len(self.base_weights)
            return LogOddsReadoutSpec(num_slots=max(1, math.ceil(dim / 16)), floats_per_slot=16, output_dim=dim)
        if self.subtrack == "wsp_lora_adapt":
            return LogOddsReadoutSpec(num_slots=3, floats_per_slot=16, output_dim=LORA_PARAM_COUNT)
        if self.subtrack == "wsp_visual_feedback_inr":
            return LogOddsReadoutSpec(num_slots=4, floats_per_slot=16, output_dim=INR_PARAM_COUNT)
        if self.subtrack == "wsp_visual_boundary_patch":
            return LogOddsReadoutSpec(num_slots=2, floats_per_slot=16, output_dim=BND_PARAM_COUNT)
        raise ValueError(f"Unknown Track E subtrack: {self.subtrack}")


# ---------------------------------------------------------------------------
# Differentiable Target Networks (INR, Boundary MLP, LoRA-Adapted MLP)
# ---------------------------------------------------------------------------

_INR_Y_NP, _INR_X_NP = np.meshgrid(
    np.linspace(-1.0, 1.0, INR_SIZE, dtype=np.float32),
    np.linspace(-1.0, 1.0, INR_SIZE, dtype=np.float32),
    indexing="ij",
)
_INR_COORDS_NP = np.stack([_INR_X_NP.ravel(), _INR_Y_NP.ravel()], axis=-1)  # [H*W, 2]


def render_inr_torch(params51: torch.Tensor) -> torch.Tensor:
    """Render 2 -> 8 (sin) -> 3 Coordinate-MLP / SIREN INR to `[3, INR_SIZE, INR_SIZE]` RGB."""
    p = params51[:INR_PARAM_COUNT]
    i0 = 2 * INR_H
    i1 = i0 + INR_H
    i2 = i1 + INR_H * 3
    W1 = p[:i0].view(INR_H, 2)
    b1 = p[i0:i1]
    W2 = p[i1:i2].view(3, INR_H)
    b2 = p[i2 : i2 + 3]
    coords = torch.from_numpy(_INR_COORDS_NP).to(dtype=p.dtype, device=p.device)
    h = torch.sin(coords @ W1.T + b1)       # [HW, 8]
    rgb = torch.sigmoid(h @ W2.T + b2)      # [HW, 3]
    return rgb.T.view(3, INR_SIZE, INR_SIZE)


def eval_boundary_mlp_torch(params25: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Forward pass of 2 -> 6 (tanh) -> 1 nonlinear binary classifier."""
    p = params25[:BND_PARAM_COUNT]
    i0 = 2 * BND_H
    i1 = i0 + BND_H
    i2 = i1 + BND_H
    W1 = p[:i0].view(BND_H, 2)
    b1 = p[i0:i1]
    W2 = p[i1:i2]
    b2 = p[i2]
    return torch.tanh(X @ W1.T + b1) @ W2 + b2


def eval_lora_adapted_mlp_torch(base_w: torch.Tensor, lora_p: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Apply rank-2 LoRA delta `B1 @ A1` + head delta directly to pretrained base MLP `4 -> 8 -> 1`."""
    # Unpack base weights: W1 [8, 4]=32, b1 [8]=8, W2 [8]=8, b2 [1]=1 -> total 49
    W1_0 = base_w[: LORA_H * LORA_IN].view(LORA_H, LORA_IN)
    b1_0 = base_w[LORA_H * LORA_IN : LORA_H * LORA_IN + LORA_H]
    W2_0 = base_w[LORA_H * LORA_IN + LORA_H : LORA_H * LORA_IN + 2 * LORA_H]
    b2_0 = base_w[LORA_H * LORA_IN + 2 * LORA_H]

    # Unpack rank-2 LoRA update (41 floats)
    p = lora_p[:LORA_PARAM_COUNT]
    j0 = LORA_R * LORA_IN
    j1 = j0 + LORA_H * LORA_R
    j2 = j1 + LORA_H
    j3 = j2 + LORA_H
    A1 = p[:j0].view(LORA_R, LORA_IN)
    B1 = p[j0:j1].view(LORA_H, LORA_R)
    db1 = p[j1:j2]
    dW2 = p[j2:j3]
    db2 = p[j3]

    W1 = W1_0 + (B1 @ A1)
    b1 = b1_0 + db1
    W2 = W2_0 + dW2
    b2 = b2_0 + db2
    return torch.tanh(X @ W1.T + b1) @ W2 + b2


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Visual Feedback Renderers (INR PNG & 2D Decision Boundary PNG)
# ---------------------------------------------------------------------------

def _tensor_to_pil(img_chw: np.ndarray, out_size: int = 128) -> Image.Image:
    hwc = np.clip(np.transpose(img_chw, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(hwc, mode="RGB").resize((out_size, out_size), Image.Resampling.BILINEAR)


def _render_decision_boundary_plot(params25: np.ndarray, X: np.ndarray, y: np.ndarray, size: int = 128) -> Image.Image:
    """Render a crisp 2D decision-boundary + real data scatter plot (misclassified points ringed in yellow)."""
    gx = np.linspace(-2.6, 2.6, size, dtype=np.float32)
    gy = np.linspace(2.6, -2.6, size, dtype=np.float32)  # top = +y
    xx, yy = np.meshgrid(gx, gy)
    grid = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    with torch.no_grad():
        logits = eval_boundary_mlp_torch(torch.from_numpy(params25), torch.from_numpy(grid)).numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))
    probs_2d = probs.reshape(size, size)

    # Soft blue (class 0) vs soft coral-red (class 1) background probability field
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[:, :, 0] = 0.25 + 0.65 * probs_2d
    canvas[:, :, 1] = 0.35 + 0.20 * (1.0 - np.abs(2.0 * probs_2d - 1.0))
    canvas[:, :, 2] = 0.90 - 0.65 * probs_2d

    # Draw decision boundary contour (|p - 0.5| < 0.04) in dark charcoal
    bnd_mask = np.abs(probs_2d - 0.5) < 0.045
    canvas[bnd_mask] = np.array([0.10, 0.10, 0.12], dtype=np.float32)

    # Overlay real data points; ring misclassified points in bright yellow!
    with torch.no_grad():
        pt_logits = eval_boundary_mlp_torch(torch.from_numpy(params25), torch.from_numpy(X)).numpy()
    preds = (pt_logits > 0.0).astype(np.int64)
    for (px, py), label, pred in zip(X, y, preds):
        cx = int(round((float(px) + 2.6) / 5.2 * (size - 1)))
        cy = int(round((2.6 - float(py)) / 5.2 * (size - 1)))
        wrong = int(pred) != int(label)
        rad = 4 if wrong else 3
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                ix, iy = cx + dx, cy + dy
                if 0 <= ix < size and 0 <= iy < size:
                    d2 = dx * dx + dy * dy
                    if wrong and 6 <= d2 <= 16:
                        canvas[iy, ix] = np.array([1.0, 0.95, 0.1], dtype=np.float32)
                    elif d2 <= 6:
                        canvas[iy, ix] = (
                            np.array([0.85, 0.08, 0.08], dtype=np.float32)
                            if int(label) == 1
                            else np.array([0.05, 0.15, 0.85], dtype=np.float32)
                        )
    return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")


def _quick_fit_linear_cls(X: np.ndarray, y: np.ndarray, num_classes: int, steps: int = 36) -> np.ndarray:
    d = X.shape[1]
    c_out = 1 if num_classes <= 2 else num_classes
    w = torch.zeros(c_out * (d + 1), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.22)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    for _ in range(steps):
        opt.zero_grad()
        if num_classes <= 2:
            loss = F.binary_cross_entropy_with_logits(Xt @ w[:d] + w[d], yt.float()) + 1e-3 * (w ** 2).mean()
        else:
            W = w[: c_out * d].view(c_out, d)
            b = w[c_out * d :]
            loss = F.cross_entropy(Xt @ W.T + b, yt.long()) + 1e-3 * (w ** 2).mean()
        loss.backward()
        opt.step()
    return w.detach().numpy().astype(np.float32)


def _quick_fit_mlp_reg(X: np.ndarray, y: np.ndarray, steps: int = 48, seed: int = 0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    total = LORA_H * LORA_IN + LORA_H + LORA_H + 1
    w = (torch.randn(total, generator=g) * 0.35).detach().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.08)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    zero_lora = torch.zeros(LORA_PARAM_COUNT)
    for _ in range(steps):
        opt.zero_grad()
        pred = eval_lora_adapted_mlp_torch(w, zero_lora, Xt)
        loss = torch.mean((pred - yt) ** 2) + 1e-3 * (w ** 2).mean()
        loss.backward()
        opt.step()
    return w.detach().numpy().astype(np.float32)


def _fmt_vec_compact(v: np.ndarray, max_items: int = 24) -> str:
    head = ", ".join(f"{float(x):.3f}" for x in v[:max_items])
    if len(v) > max_items:
        return f"[{head}, ... ({len(v)} floats total)]"
    return f"[{head}]"


# ---------------------------------------------------------------------------
# Task Generator (Strictly Dataset-Disjoint Train vs Eval!)
# ---------------------------------------------------------------------------

_INR_FIT_COORDS_NP = _INR_COORDS_NP.reshape(INR_SIZE, INR_SIZE, 2)[::2, ::2].reshape(-1, 2).copy()


def _quick_fit_inr_to_image(img_chw: np.ndarray, *, steps: int = 20, seed: int = 0) -> np.ndarray:
    """Fit 2 -> 8 (sin) -> 3 Coordinate-MLP INR weights to a REAL rendered OSS image (fast 24x24 grid)."""
    g = torch.Generator().manual_seed(seed)
    theta = (torch.randn(INR_PARAM_COUNT, generator=g) * 0.8).detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=0.16)
    coords = torch.from_numpy(_INR_FIT_COORDS_NP)
    tgt_sub = torch.from_numpy(img_chw[:, ::2, ::2].reshape(3, -1).T.copy())  # [HW/4, 3]
    i0 = 2 * INR_H
    i1 = i0 + INR_H
    i2 = i1 + INR_H * 3
    for _ in range(steps):
        opt.zero_grad()
        W1 = theta[:i0].view(INR_H, 2)
        b1 = theta[i0:i1]
        W2 = theta[i1:i2].view(3, INR_H)
        b2 = theta[i2 : i2 + 3]
        pred = torch.sigmoid(torch.sin(coords @ W1.T + b1) @ W2.T + b2)
        loss = torch.mean(torch.abs(pred - tgt_sub))
        loss.backward()
        opt.step()
    return theta.detach().numpy().astype(np.float32)


def _select_varied_features(
    X: np.ndarray,
    top_indices: np.ndarray,
    k: int,
    idx: int,
    num_ds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Use ranked top-k features on the first cycle and varied real subsets on subsequent cycles."""
    if idx < num_ds or X.shape[1] <= k:
        return _select_top_k_features(X, top_indices, k)
    cols = rng.choice(X.shape[1], size=k, replace=False)
    return X[:, cols].astype(np.float32)


def generate_track_e_tasks(
    *,
    data_dir: Path | None = None,
    num_per_subtrack: int = 6,
    seed: int = 505,
    split: str = "train",
) -> list[TrackETask]:
    """Build 100% real-dataset Weight-Space Programming & Visual-Feedback Adaptation tasks."""
    mp = (data_dir / "ml_manifest.json") if (data_dir is not None and (data_dir / "ml_manifest.json").is_file()) else REAL_ML_MANIFEST_PATH
    rng = np.random.default_rng(seed + (0 if split == "train" else 88883))
    tasks: list[TrackETask] = []

    # 1. `wsp_semantic_patch_cls` across all real classification datasets (12 train / 7 unseen eval)
    cls_ds = load_real_ml_category(split, "classification", manifest_path=mp)
    for idx in range(num_per_subtrack):
        ds = cls_ds[idx % len(cls_ds)]
        name = ds["name"]
        X_full = _select_varied_features(ds["X"], ds["top4_indices"], 4, idx, len(cls_ds), rng)
        y_raw = ds["y"].astype(np.int64)
        n_cls_raw = int(ds["num_classes"])
        if n_cls_raw > 3:
            y = (y_raw > 0).astype(np.int64)
            n_cls = 2
        else:
            y = y_raw
            n_cls = max(2, n_cls_raw)
        X_tr, y_tr, X_va, y_va = _sample_split(rng, X_full, y, n_train=40, n_val=36)
        assert y_tr is not None and y_va is not None
        good_w = _quick_fit_linear_cls(X_tr, y_tr, n_cls)
        bug_w = good_w.copy()
        d = X_tr.shape[1]
        if n_cls <= 2:
            mode = idx % 3
            if mode == 0:
                bug_w[:d] = -bug_w[:d]
                critique = "Sign-inversion bug: all feature weights have flipped signs, causing near-0% accuracy. Flip and recalibrate the decision boundary in one large step."
            elif mode == 1:
                bug_w[d] += 3.5
                critique = "Severe positive bias shift (+3.5): model predicts class 1 for almost every input. Re-center the bias and sharpen weights."
            else:
                bug_w[:d] = -0.5 * bug_w[:d]
                bug_w[d] -= 3.2
                critique = "Negative bias collapse (-3.2) and inverted weights: model predicts class 0 almost everywhere. Restore positive slope and centered bias in one large step."
            broken_mask = y_va == (0 if mode != 2 else 1)
            preserve_mask = ~broken_mask
        else:
            corrupt_cls = idx % n_cls
            bug_w[corrupt_cls * d : (corrupt_cls + 1) * d] *= -1.0
            bug_w[n_cls * d + corrupt_cls] -= 3.0
            critique = (
                f"Corrupted class-{corrupt_cls} row: weights for class {corrupt_cls} are sign-inverted and its bias is suppressed by -3.0, "
                f"causing class {corrupt_cls} samples to be misclassified while other classes work well. "
                f"Emit a direct large-step weight delta Delta_w repairing class {corrupt_cls} without regressing the other classes."
            )
            broken_mask = y_va == corrupt_cls
            preserve_mask = y_va != corrupt_cls

        X_brk = X_va[broken_mask] if np.any(broken_mask) else X_va
        y_brk = y_va[broken_mask] if np.any(broken_mask) else y_va
        X_prs = X_va[preserve_mask] if np.any(preserve_mask) else X_va
        y_prs = y_va[preserve_mask] if np.any(preserve_mask) else y_va

        c_out = 1 if n_cls <= 2 else n_cls
        W_vis = bug_w[: c_out * d].reshape(c_out, d)
        b_vis = bug_w[c_out * d : c_out * (d + 1)][:, None]
        w_img, w_meta = encode_named_tensors_to_sheet([("W_cur", W_vis), ("b_cur", b_vis)], sheet_size=128)
        prompt = (
            f"Weight-Space Programming — Direct Classifier Patch ({name}, {n_cls} classes, {d} features):\n"
            f"{format_tensor_sheet_header(w_meta)}\n"
            f"Current buggy weights w_cur = {_fmt_vec_compact(bug_w, 20)}\n"
            f"Diagnostic feedback: {critique}\n"
            f"Output direct weight delta Delta_w (applied as w_new = w_cur + Delta_w) in 1 numerical readout token."
        )
        tasks.append(TrackETask(
            task_id=f"tracke-{split}-wspcls-{idx:03d}-{name}",
            subtrack="wsp_semantic_patch_cls",
            dataset_name=name,
            prompt=prompt,
            base_weights=bug_w,
            X_eval=X_brk,
            y_eval=y_brk,
            X_preserve=X_prs,
            y_preserve=y_prs,
            num_classes=n_cls,
            input_image=w_img,
        ))

    # 2. `wsp_lora_adapt` across all real regression datasets (11 train / 5 unseen eval)
    reg_ds = load_real_ml_category(split, "regression", manifest_path=mp)
    adapt_shifts = [
        ("Invert target sign and amplify gain by 1.5x (y_new = -1.5 * y_base)", lambda y: -1.5 * y),
        ("Shift target baseline upward by +1.2 and attenuate slope by 0.6x (y_new = 0.6 * y_base + 1.2)", lambda y: 0.6 * y + 1.2),
        ("Nonlinear quadratic saturation adaptation (y_new = 0.8 * y_base + 0.35 * y_base^2 - 0.35)", lambda y: 0.8 * y + 0.35 * (y ** 2) - 0.35),
        ("Invert target sign and shift downward by -1.1 (y_new = -1.2 * y_base - 1.1)", lambda y: -1.2 * y - 1.1),
        ("Soft-tanh saturating regime with 1.8x gain and +0.7 bias (y_new = 1.8 * tanh(y_base) + 0.7)", lambda y: 1.8 * np.tanh(y) + 0.7),
        ("Asymmetric hinge amplification (y_new = 1.4 * max(y_base, 0) - 0.5 * min(y_base, 0) - 0.6)", lambda y: 1.4 * np.maximum(y, 0.0) - 0.5 * np.minimum(y, 0.0) - 0.6),
    ]
    for idx in range(num_per_subtrack):
        ds = reg_ds[idx % len(reg_ds)]
        name = ds["name"]
        X_full = _select_varied_features(ds["X"], ds["top4_indices"], LORA_IN, idx, len(reg_ds), rng)
        y_raw = ds["y"].astype(np.float32)
        X_tr, y_tr, X_va, y_va = _sample_split(rng, X_full, y_raw, n_train=40, n_val=36)
        assert y_tr is not None and y_va is not None
        mu_y, sd_y = float(y_tr.mean()), float(max(y_tr.std(), 1e-6))
        y_tr_n = ((y_tr - mu_y) / sd_y).astype(np.float32)
        y_va_n = ((y_va - mu_y) / sd_y).astype(np.float32)
        base_mlp = _quick_fit_mlp_reg(X_tr, y_tr_n, seed=idx + 10)
        shift_desc, shift_fn = adapt_shifts[idx % len(adapt_shifts)]
        y_va_adapted = shift_fn(y_va_n).astype(np.float32)

        W1_vis = base_mlp[: LORA_H * LORA_IN].reshape(LORA_H, LORA_IN)
        b1_vis = base_mlp[LORA_H * LORA_IN : LORA_H * LORA_IN + LORA_H][:, None]
        W2_vis = base_mlp[LORA_H * LORA_IN + LORA_H : LORA_H * LORA_IN + 2 * LORA_H][None, :]
        w_img, w_meta = encode_named_tensors_to_sheet([("W1_base", W1_vis), ("b1_base", b1_vis), ("W2_base", W2_vis)], sheet_size=128)
        prompt = (
            f"Text-to-LoRA Large-Step Adaptation on pretrained MLP ({LORA_IN} -> {LORA_H} -> 1, real dataset '{name}'):\n"
            f"{format_tensor_sheet_header(w_meta)}\n"
            f"Base weights summary: {_fmt_vec_compact(base_mlp, 16)}\n"
            f"Semantic adaptation specification: {shift_desc}.\n"
            f"Output rank-{LORA_R} LoRA adapter [A1, B1, db1, dW2, db2] ({LORA_PARAM_COUNT} floats) in 3 numerical readout tokens."
        )
        tasks.append(TrackETask(
            task_id=f"tracke-{split}-lora-{idx:03d}-{name}",
            subtrack="wsp_lora_adapt",
            dataset_name=name,
            prompt=prompt,
            base_weights=base_mlp,
            X_eval=X_va,
            y_eval=y_va_adapted,
            num_classes=1,
            input_image=w_img,
        ))

    # 3. `wsp_visual_feedback_inr`: Base INR fitted to REAL OSS images from broadened bank (strictly disjoint!)
    repo_root = Path(__file__).resolve().parents[2]
    fallback_dir = (
        repo_root / "runs" / "wave23-web-vision" / "assets"
        if split == "train"
        else repo_root / "runs" / "web-vision-bench-v1" / "assets"
    )
    real_imgs = load_real_oss_image_bank(
        split,
        asset_dirs=[fallback_dir],
        max_images=max(24, num_per_subtrack * 2),
    )
    if not real_imgs:
        raise FileNotFoundError(f"No real OSS images found for split={split!r} for Track E visual INR feedback.")

    inr_edits = [
        ("Invert RGB luminance/colors (negative) and rotate +30 deg", np.array([-2.0, 0, 0, 1.0, 0, -2.0, 0, 1.0, 0, 0, -2.0, 1.0, 0.12, 0.524, 0.18, -0.14], dtype=np.float32)),
        ("Apply deep warm sunset grade, zoom in 1.35x, and shift right-down", np.array([0.35, 0, 0, 0.08, 0, -0.12, 0, -0.05, 0, 0, -0.55, -0.18, 0.30, -0.45, 0.35, 0.25], dtype=np.float32)),
        ("Apply deep cool cyan-blue tint, rotate -40 deg, and shift left-up", np.array([-0.52, 0, 0, -0.22, 0, 0.15, 0, -0.05, 0, 0, 0.42, 0.05, 0.25, -0.698, -0.35, -0.28], dtype=np.float32)),
        ("Swap red and blue channels, zoom out 0.75x, and rotate +45 deg", np.array([-1.0, 0, 1.0, -0.05, 0, -0.20, 0, 0.0, 1.0, 0, -1.0, -0.05, -0.288, 0.785, 0.30, -0.30], dtype=np.float32)),
        ("Apply emerald-forest tint, darken by -0.25, and zoom in 1.40x", np.array([-0.50, 0, 0, -0.25, 0, 0.32, 0, -0.08, 0, 0, -0.48, -0.22, 0.336, 0.55, -0.30, 0.32], dtype=np.float32)),
        ("Apply high-contrast magenta-violet duotone and rotate -50 deg", np.array([0.40, 0, 0.18, -0.15, -0.20, -0.50, 0, -0.22, 0.18, 0, 0.36, -0.10, 0.22, -0.873, 0.38, 0.28], dtype=np.float32)),
    ]
    for idx in range(num_per_subtrack):
        asset_name, pil_img = real_imgs[idx % len(real_imgs)]
        src_np = _pil_to_tensor_np(pil_img, INR_SIZE)
        base_inr = _quick_fit_inr_to_image(src_np, seed=seed + idx)
        edit_desc, edit_op = inr_edits[idx % len(inr_edits)]
        with torch.no_grad():
            cur_img_t = render_inr_torch(torch.from_numpy(base_inr)).numpy()
            tgt_img_t = apply_affine_grade_warp_torch(torch.from_numpy(src_np), torch.from_numpy(edit_op)).numpy()
        cur_pil = _tensor_to_pil(cur_img_t, out_size=128)
        repo_tag = asset_name.split("::")[0] if "::" in asset_name else Path(asset_name).parent.name
        short_stem = asset_name.split("::")[-1].rsplit(".", 1)[0][:24]

        prompt = (
            f"Visual-Feedback Weight-Space Programming (Coordinate-MLP INR 2 -> {INR_H} (sin) -> 3, asset '{asset_name}'):\n"
            "The attached image is rendered directly by the current neural network weights:\n"
            f"theta_cur = {_fmt_vec_compact(base_inr, 18)}\n"
            f"Visual/semantic edit feedback: {edit_desc}.\n"
            f"Output direct large-step weight update Delta_theta ({INR_PARAM_COUNT} floats) in 4 numerical readout tokens."
        )
        tasks.append(TrackETask(
            task_id=f"tracke-{split}-vsinr-{idx:03d}",
            subtrack="wsp_visual_feedback_inr",
            dataset_name=f"{repo_tag}::{short_stem}",
            prompt=prompt,
            base_weights=base_inr,
            input_image=cur_pil,
            target_image=tgt_img_t.astype(np.float32),
            num_classes=1,
        ))

    # 4. `wsp_visual_boundary_patch`: Visual Decision-Boundary Plot across all real classification datasets
    for idx in range(num_per_subtrack):
        ds = cls_ds[(idx + 2) % len(cls_ds)]
        name = ds["name"]
        X_2d = _select_varied_features(ds["X"], ds["top2_indices"], 2, idx, len(cls_ds), rng)
        y_bin = (ds["y"].astype(np.int64) > 0).astype(np.int64)
        X_tr, y_tr, X_va, y_va = _sample_split(rng, X_2d, y_bin, n_train=36, n_val=36)
        assert y_tr is not None and y_va is not None
        bug_mlp = rng.normal(0.0, 0.7, size=BND_PARAM_COUNT).astype(np.float32)
        bnd_pil = _render_decision_boundary_plot(bug_mlp, X_tr, y_tr, size=128)
        with torch.no_grad():
            init_logits = eval_boundary_mlp_torch(torch.from_numpy(bug_mlp), torch.from_numpy(X_tr)).numpy()
            init_acc = float(((init_logits > 0.0).astype(np.int64) == y_tr).mean())

        prompt = (
            f"Visual Decision-Boundary Weight-Space Patching (2 -> {BND_H} -> 1 MLP on real dataset '{name}'):\n"
            f"The attached plot shows the current classifier's 2D decision boundary (train acc={init_acc*100:.1f}%; "
            "yellow-ringed dots are misclassified points).\n"
            f"Current weights theta_cur = {_fmt_vec_compact(bug_mlp, 18)}\n"
            f"Output direct large-step weight update Delta_theta ({BND_PARAM_COUNT} floats) in 2 readout tokens "
            "to align the decision boundary cleanly between the red and blue clusters."
        )
        tasks.append(TrackETask(
            task_id=f"tracke-{split}-vsbnd-{idx:03d}-{name}",
            subtrack="wsp_visual_boundary_patch",
            dataset_name=name,
            prompt=prompt,
            base_weights=bug_mlp,
            X_eval=X_va,
            y_eval=y_va,
            X_preserve=X_tr,
            y_preserve=y_tr,
            num_classes=2,
            input_image=bnd_pil,
        ))

    return tasks


# ---------------------------------------------------------------------------
# Differentiable Post-Edit Losses & Stage 2 End-to-End RL Rewards
# ---------------------------------------------------------------------------

def compute_track_e_loss(
    z_pred: torch.Tensor,
    task: TrackETask,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable post-edit neural network loss after applying large-step update `Delta_theta`."""
    base_t = torch.from_numpy(task.base_weights).to(dtype=z_pred.dtype, device=z_pred.device)

    if task.subtrack == "wsp_semantic_patch_cls":
        assert task.X_eval is not None and task.y_eval is not None
        assert task.X_preserve is not None and task.y_preserve is not None
        w_new = base_t + z_pred[: len(task.base_weights)]
        X_brk = torch.from_numpy(task.X_eval).to(dtype=z_pred.dtype, device=z_pred.device)
        y_brk = torch.from_numpy(task.y_eval).to(device=z_pred.device)
        X_prs = torch.from_numpy(task.X_preserve).to(dtype=z_pred.dtype, device=z_pred.device)
        y_prs = torch.from_numpy(task.y_preserve).to(device=z_pred.device)
        d = X_brk.shape[1]
        if task.num_classes <= 2:
            l_brk = X_brk @ w_new[:d] + w_new[d]
            l_prs = X_prs @ w_new[:d] + w_new[d]
            ce_brk = F.binary_cross_entropy_with_logits(l_brk, y_brk.to(dtype=z_pred.dtype))
            ce_prs = F.binary_cross_entropy_with_logits(l_prs, y_prs.to(dtype=z_pred.dtype))
            acc_brk = float(((l_brk.detach() > 0.0).long() == y_brk.long()).float().mean().item())
            acc_prs = float(((l_prs.detach() > 0.0).long() == y_prs.long()).float().mean().item())
        else:
            c = task.num_classes
            W = w_new[: c * d].view(c, d)
            b = w_new[c * d : c * (d + 1)]
            l_brk = X_brk @ W.T + b
            l_prs = X_prs @ W.T + b
            ce_brk = F.cross_entropy(l_brk, y_brk.long())
            ce_prs = F.cross_entropy(l_prs, y_prs.long())
            acc_brk = float((l_brk.detach().argmax(dim=-1) == y_brk.long()).float().mean().item())
            acc_prs = float((l_prs.detach().argmax(dim=-1) == y_prs.long()).float().mean().item())
        loss = 0.6 * ce_brk + 0.4 * ce_prs + 1e-3 * torch.mean(z_pred[: len(task.base_weights)] ** 2)
        return loss, {
            "post_edit_ce": float(ce_brk.detach().item()),
            "repaired_acc": acc_brk,
            "preserved_acc": acc_prs,
        }

    if task.subtrack == "wsp_lora_adapt":
        assert task.X_eval is not None and task.y_eval is not None
        X_va = torch.from_numpy(task.X_eval).to(dtype=z_pred.dtype, device=z_pred.device)
        y_va = torch.from_numpy(task.y_eval).to(dtype=z_pred.dtype, device=z_pred.device)
        pred = eval_lora_adapted_mlp_torch(base_t, z_pred[:LORA_PARAM_COUNT], X_va)
        mse = torch.mean((pred - y_va) ** 2)
        reg = 1e-3 * torch.mean(z_pred[:LORA_PARAM_COUNT] ** 2)
        var_y = float(torch.var(y_va).clamp_min(1e-6).item())
        r2 = 1.0 - float(mse.detach().item()) / var_y
        return mse + reg, {
            "adapted_mse": float(mse.detach().item()),
            "adapted_r2": float(max(-2.0, r2)),
        }

    if task.subtrack == "wsp_visual_feedback_inr":
        assert task.target_image is not None
        theta_new = base_t + z_pred[:INR_PARAM_COUNT]
        pred_img = render_inr_torch(theta_new)
        tgt_t = torch.from_numpy(task.target_image).to(dtype=z_pred.dtype, device=z_pred.device)
        img_loss, m = image_l1_ssim_loss(pred_img, tgt_t)
        reg = 1e-3 * torch.mean(z_pred[:INR_PARAM_COUNT] ** 2)
        return img_loss + reg, m

    if task.subtrack == "wsp_visual_boundary_patch":
        assert task.X_eval is not None and task.y_eval is not None
        assert task.X_preserve is not None and task.y_preserve is not None
        theta_new = base_t + z_pred[:BND_PARAM_COUNT]
        X_tr = torch.from_numpy(task.X_preserve).to(dtype=z_pred.dtype, device=z_pred.device)
        y_tr = torch.from_numpy(task.y_preserve).to(dtype=z_pred.dtype, device=z_pred.device)
        X_va = torch.from_numpy(task.X_eval).to(dtype=z_pred.dtype, device=z_pred.device)
        y_va = torch.from_numpy(task.y_eval).to(dtype=z_pred.dtype, device=z_pred.device)
        l_tr = eval_boundary_mlp_torch(theta_new, X_tr)
        l_va = eval_boundary_mlp_torch(theta_new, X_va)
        bce_tr = F.binary_cross_entropy_with_logits(l_tr, y_tr)
        bce_va = F.binary_cross_entropy_with_logits(l_va, y_va)
        acc_va = float(((l_va.detach() > 0.0).float() == y_va).float().mean().item())
        loss = 0.5 * bce_tr + 0.5 * bce_va + 1e-3 * torch.mean(z_pred[:BND_PARAM_COUNT] ** 2)
        return loss, {
            "val_bce": float(bce_va.detach().item()),
            "val_acc": acc_va,
        }

    raise ValueError(f"Unknown Track E subtrack: {task.subtrack}")


def compute_track_e_rl_reward(z_pred: torch.Tensor, task: TrackETask) -> float:
    """Bounded [0, 1] end-to-end RL reward directly grading post-edit neural network quality."""
    with torch.no_grad():
        loss, m = compute_track_e_loss(z_pred, task)
        if not math.isfinite(float(loss.item())):
            return 0.0
        if task.subtrack == "wsp_semantic_patch_cls":
            # Jointly rewards repairing broken slice AND zero regression on preserved slice!
            return float(0.55 * m["repaired_acc"] + 0.35 * m["preserved_acc"] + 0.10 * math.exp(-max(0.0, m["post_edit_ce"])))
        if task.subtrack == "wsp_lora_adapt":
            return float(max(0.0, min(1.0, 0.5 * max(0.0, m["adapted_r2"]) + 0.5 * math.exp(-max(0.0, m["adapted_mse"])))))
        if task.subtrack == "wsp_visual_feedback_inr":
            return float(max(0.0, min(1.0, 0.5 * m["ssim"] + 0.5 * math.exp(-3.0 * m["pixel_l1"]))))
        if task.subtrack == "wsp_visual_boundary_patch":
            return float(0.7 * m["val_acc"] + 0.3 * math.exp(-max(0.0, m["val_bce"])))
    return 0.0
