"""Track C — Differentiable 2D Graphics & Compressed Numerical Image Output (`image + description -> 1..4 tokens`).

Implements 3 ultra-compressed, token-efficient differentiable continuous image representations
trained directly with pure-PyTorch pixel L1 + SSIM loss via Tinker's Log-Odds Cancellation Head:

  1. `affine_grade_warp` (1 readout token = 16 floats):
     Input: (real OSS image, natural-language edit description)
     Output: 12-float residual 3x4 affine RGB color-grading matrix + 4-float 2D similarity warp
             (scale_delta, rot_rad, tx, ty) -> applied differentiably via `grid_sample` to produce
             a full-resolution manipulated image from ONE SINGLE TOKEN!

  2. `dct_rgb` (4 readout tokens = 64 floats -> 6x6 Y + 4x4 Cb + 3x3 Cr = 61 spectral coefficients):
     Input: (real OSS image, semantic edit/reconstruction description)
     Output: Low-frequency 2D DCT spectrum decoded via exact differentiable orthonormal 2D IDCT
             + YCbCr->RGB -> outputs a complete continuous RGB image in just 4 tokens!

  3. `2dgs` (4 readout tokens = 64 floats -> 8 anisotropic colored 2D Gaussians x 8 params):
     Input: (real OSS icon/image, description)
     Output: 8 continuous anisotropic 2D Gaussians (cx, cy, sx, sy, theta, r, g, b) rendered via
             pure-PyTorch differentiable alpha-blended 2DGS rasterizer with pixel L1 + SSIM loss!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .log_odds_head import LogOddsReadoutSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_OSS_IMAGES_MANIFEST = _REPO_ROOT / "runs" / "tinker-num-real-data" / "oss_images_manifest.json"


RENDER_SIZE = 64

# 6x6 Y (36) + 4x4 Cb (16) + 3x3 Cr (9) = 61 floats <= 4 readout tokens (64 capacity)!
DCT_Y_K = 6
DCT_CB_K = 4
DCT_CR_K = 3
DCT_TOTAL_COEFFS = DCT_Y_K * DCT_Y_K + DCT_CB_K * DCT_CB_K + DCT_CR_K * DCT_CR_K  # 61

NUM_GAUSSIANS = 8  # 8 Gaussians x 8 params = 64 floats = 4 readout tokens!


@dataclass(frozen=True)
class TrackCTask:
    task_id: str
    subtrack: str  # "affine_grade_warp" | "dct_rgb" | "2dgs"
    prompt: str
    input_image: Image.Image      # PIL RGB image passed as ImageChunk to Inkling-2-Mini
    input_tensor: np.ndarray      # [3, H, W] float32 in [0, 1]
    target_tensor: np.ndarray     # [3, H, W] float32 in [0, 1]
    target_params: np.ndarray | None = None  # optional ground-truth continuous params
    source_asset: str = ""

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        if self.subtrack == "affine_grade_warp":
            return LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=16)
        if self.subtrack == "dct_rgb":
            return LogOddsReadoutSpec(num_slots=4, floats_per_slot=16, output_dim=DCT_TOTAL_COEFFS)
        if self.subtrack == "2dgs":
            return LogOddsReadoutSpec(num_slots=4, floats_per_slot=16, output_dim=NUM_GAUSSIANS * 8)
        raise ValueError(f"Unknown Track C subtrack: {self.subtrack}")


# ---------------------------------------------------------------------------
# Pure-PyTorch Differentiable Image Quality Losses (L1 + SSIM)
# ---------------------------------------------------------------------------

def differentiable_ssim(pred: torch.Tensor, target: torch.Tensor, *, window_size: int = 7) -> torch.Tensor:
    """Differentiable SSIM over `[3, H, W]` RGB tensors in `[0, 1]`."""
    x = pred.unsqueeze(0)
    y = target.unsqueeze(0)
    pad = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_x * mu_y
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x.clamp_min(0.0) + sigma_y.clamp_min(0.0) + c2)
    return (num / den.clamp_min(1e-8)).mean()


def image_l1_ssim_loss(pred: torch.Tensor, target: torch.Tensor, *, ssim_weight: float = 0.25) -> tuple[torch.Tensor, dict[str, float]]:
    l1 = torch.mean(torch.abs(pred - target))
    ssim = differentiable_ssim(pred, target)
    loss = (1.0 - ssim_weight) * l1 + ssim_weight * (1.0 - ssim)
    return loss, {
        "pixel_l1": float(l1.detach().item()),
        "ssim": float(ssim.detach().item()),
    }


# ---------------------------------------------------------------------------
# C3: 1-Token Differentiable Affine Color-Grade + 2D Similarity Warp
# ---------------------------------------------------------------------------

def apply_affine_grade_warp_torch(img: torch.Tensor, params16: torch.Tensor) -> torch.Tensor:
    """Apply 16-float continuous edit operator to `[3, H, W]` RGB tensor differentiably.

    params16[:12]: residual 3x4 color matrix (reshape [3, 4], added to [I_3 | 0])
    params16[12:16]: (scale_delta, rot_rad, tx, ty)
      - scale = exp(clamp(scale_delta, -0.7, 0.7))
      - rot   = clamp(rot_rad, -pi/2, pi/2)
      - tx,ty = tanh(tx, ty) * 0.5
    Zero vector params16 == 0 is the exact identity operator!
    """
    H, W = img.shape[1], img.shape[2]
    # 1. Geometric warp via affine_grid + grid_sample
    scale_delta = torch.clamp(params16[12], -0.7, 0.7)
    inv_scale = torch.exp(-scale_delta)
    rot = torch.clamp(params16[13], -1.57, 1.57)
    tx = torch.tanh(params16[14]) * 0.5
    ty = torch.tanh(params16[15]) * 0.5

    c = torch.cos(rot) * inv_scale
    s = torch.sin(rot) * inv_scale
    # Inverse warp matrix mapping output coords -> input coords
    row0 = torch.stack([c, -s, -tx])
    row1 = torch.stack([s, c, -ty])
    theta = torch.stack([row0, row1], dim=0).unsqueeze(0)  # [1, 2, 3]
    grid = F.affine_grid(theta, size=(1, 3, H, W), align_corners=False)
    warped = F.grid_sample(
        img.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).squeeze(0)  # [3, H, W]

    # 2. 3x4 residual RGB color-grading matrix
    eye34 = torch.zeros((3, 4), dtype=img.dtype, device=img.device)
    eye34[0, 0] = 1.0
    eye34[1, 1] = 1.0
    eye34[2, 2] = 1.0
    M = eye34 + params16[:12].view(3, 4)  # [3, 4]
    rgb = warped.view(3, -1)               # [3, HW]
    ones = torch.ones((1, H * W), dtype=img.dtype, device=img.device)
    hom = torch.cat([rgb, ones], dim=0)    # [4, HW]
    graded = (M @ hom).view(3, H, W)
    return torch.clamp(graded, 0.0, 1.0)


# ---------------------------------------------------------------------------
# C2: 4-Token Compressed 2D DCT Image Decoder (`61 floats -> RGB [3, H, W]`)
# ---------------------------------------------------------------------------

def _dct_basis_matrix(n: int, k: int) -> np.ndarray:
    """Orthonormal Type-II DCT basis C of shape [k, n] so X_spatial = C^T @ Coeffs @ C."""
    C = np.zeros((k, n), dtype=np.float32)
    for u in range(k):
        alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
        for x in range(n):
            C[u, x] = alpha * math.cos(math.pi * (2 * x + 1) * u / (2 * n))
    return C


_DCT_C_Y = _dct_basis_matrix(RENDER_SIZE, DCT_Y_K)    # [6, 64]
_DCT_C_CB = _dct_basis_matrix(RENDER_SIZE, DCT_CB_K)  # [4, 64]
_DCT_C_CR = _dct_basis_matrix(RENDER_SIZE, DCT_CR_K)  # [3, 64]


def encode_image_to_dct_coeffs(img_rgb: np.ndarray) -> np.ndarray:
    """Project `[3, H, W]` RGB image in `[0, 1]` to exact 61-float YCbCr 2D DCT coefficients."""
    r, g, b = img_rgb[0], img_rgb[1], img_rgb[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    # Scale by 1 / RENDER_SIZE so coefficients live naturally in O(1) for log-odds readout!
    scale = 1.0 / RENDER_SIZE
    cy = (_DCT_C_Y @ y @ _DCT_C_Y.T) * scale
    ccb = (_DCT_C_CB @ cb @ _DCT_C_CB.T) * scale
    ccr = (_DCT_C_CR @ cr @ _DCT_C_CR.T) * scale
    return np.concatenate([cy.ravel(), ccb.ravel(), ccr.ravel()]).astype(np.float32)


def decode_dct_coeffs_torch(coeffs: torch.Tensor) -> torch.Tensor:
    """Differentiably decode 61-float 2D DCT vector into `[3, RENDER_SIZE, RENDER_SIZE]` RGB tensor."""
    n_y = DCT_Y_K * DCT_Y_K
    n_cb = DCT_CB_K * DCT_CB_K
    n_cr = DCT_CR_K * DCT_CR_K
    scale = float(RENDER_SIZE)
    cy = coeffs[:n_y].view(DCT_Y_K, DCT_Y_K) * scale
    ccb = coeffs[n_y : n_y + n_cb].view(DCT_CB_K, DCT_CB_K) * scale
    ccr = coeffs[n_y + n_cb : n_y + n_cb + n_cr].view(DCT_CR_K, DCT_CR_K) * scale

    CY = torch.from_numpy(_DCT_C_Y).to(dtype=coeffs.dtype, device=coeffs.device)
    CCB = torch.from_numpy(_DCT_C_CB).to(dtype=coeffs.dtype, device=coeffs.device)
    CCR = torch.from_numpy(_DCT_C_CR).to(dtype=coeffs.dtype, device=coeffs.device)

    y = CY.T @ cy @ CY
    cb = CCB.T @ ccb @ CCB
    cr = CCR.T @ ccr @ CCR

    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.clamp(torch.stack([r, g, b], dim=0), 0.0, 1.0)


# ---------------------------------------------------------------------------
# C1: 4-Token Differentiable 2D Gaussian Splatting (`64 floats -> 8 Gaussians`)
# ---------------------------------------------------------------------------

_GRID_Y_NP, _GRID_X_NP = np.meshgrid(
    np.linspace(-1.0, 1.0, RENDER_SIZE, dtype=np.float32),
    np.linspace(-1.0, 1.0, RENDER_SIZE, dtype=np.float32),
    indexing="ij",
)


def render_2dgs_torch(params64: torch.Tensor, *, bg_white: bool = True) -> torch.Tensor:
    """Differentiably render 8 anisotropic 2D Gaussians (64 floats) to `[3, 64, 64]` RGB.

    Per Gaussian (8 floats):
      (cx_raw, cy_raw, sx_raw, sy_raw, theta_raw, r_raw, g_raw, b_raw)
    Mapped smoothly via tanh/sigmoid/softplus so gradients are well-conditioned everywhere.
    """
    g = params64[: NUM_GAUSSIANS * 8].view(NUM_GAUSSIANS, 8)
    cx = torch.tanh(g[:, 0]) * 0.95                          # [N]
    cy = torch.tanh(g[:, 1]) * 0.95                          # [N]
    sx = 0.05 + 0.55 * torch.sigmoid(g[:, 2])                # [N] in [0.05, 0.60]
    sy = 0.05 + 0.55 * torch.sigmoid(g[:, 3])                # [N] in [0.05, 0.60]
    theta = torch.tanh(g[:, 4]) * math.pi                    # [N] in [-pi, pi]
    rgb = torch.sigmoid(g[:, 5:8])                           # [N, 3] in [0, 1]

    gx = torch.from_numpy(_GRID_X_NP).to(dtype=g.dtype, device=g.device).unsqueeze(0)  # [1, H, W]
    gy = torch.from_numpy(_GRID_Y_NP).to(dtype=g.dtype, device=g.device).unsqueeze(0)  # [1, H, W]

    dx = gx - cx.view(-1, 1, 1)
    dy = gy - cy.view(-1, 1, 1)
    ct = torch.cos(theta).view(-1, 1, 1)
    st = torch.sin(theta).view(-1, 1, 1)
    rx = ct * dx + st * dy
    ry = -st * dx + ct * dy

    dist2 = (rx / sx.view(-1, 1, 1)) ** 2 + (ry / sy.view(-1, 1, 1)) ** 2
    alpha = torch.exp(-0.5 * dist2).clamp(0.0, 0.98)         # [N, H, W]

    # Front-to-back differentiable Porter-Duff alpha compositing over white/black canvas
    canvas = (
        torch.ones((3, RENDER_SIZE, RENDER_SIZE), dtype=g.dtype, device=g.device)
        if bg_white
        else torch.zeros((3, RENDER_SIZE, RENDER_SIZE), dtype=g.dtype, device=g.device)
    )
    trans = torch.ones((1, RENDER_SIZE, RENDER_SIZE), dtype=g.dtype, device=g.device)
    accum = torch.zeros((3, RENDER_SIZE, RENDER_SIZE), dtype=g.dtype, device=g.device)
    for k in range(NUM_GAUSSIANS):
        ak = alpha[k : k + 1]                                # [1, H, W]
        ck = rgb[k].view(3, 1, 1)                            # [3, 1, 1]
        accum = accum + trans * ak * ck
        trans = trans * (1.0 - ak)
    return torch.clamp(accum + trans * canvas, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Semantic Edit Library & Real-OSS Asset Task Builder
# ---------------------------------------------------------------------------

def _pil_to_tensor_np(img: Image.Image, size: int = RENDER_SIZE) -> np.ndarray:
    resized = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))  # [3, H, W]


def _make_edit_presets() -> list[tuple[str, np.ndarray]]:
    """Named semantic image edits parameterized by exact 16-float residual operators.

    Every preset applies a genuinely non-trivial color grade AND/OR geometric warp so the
    constant-zero identity baseline (`z = 0`) fails decisively.
    """
    presets: list[tuple[str, list[float]]] = [
        ("Invert RGB colors (negative), zoom in 1.16x, rotate +35 deg clockwise, and shift right-up",
         [-2.0, 0, 0, 1.0, 0, -2.0, 0, 1.0, 0, 0, -2.0, 1.0, 0.15, 0.611, 0.25, -0.20]),
        ("Rotate -45 deg counterclockwise, zoom in 1.45x, shift left-down, and apply deep golden sunset grade",
         [0.35, 0, 0, 0.08, 0, -0.15, 0, -0.08, 0, 0, -0.58, -0.18, 0.372, -0.785, -0.35, 0.28]),
        ("Swap red and blue channels, zoom out 0.72x, rotate +26 deg, and shift right-down",
         [-1.0, 0, 1.0, -0.05, 0, -0.20, 0, 0.02, 1.0, 0, -1.0, -0.05, -0.328, 0.454, 0.45, 0.35]),
        ("Apply dark cyan-teal duotone, rotate +50 deg clockwise, zoom in 1.28x, and shift left-up",
         [-0.58, 0, 0, -0.26, 0, 0.15, 0, -0.10, 0, 0, 0.42, 0.02, 0.247, 0.873, -0.40, -0.30]),
        ("Apply high-contrast magenta-violet grade, zoom in 1.50x, rotate -32 deg, and shift left-up",
         [0.42, 0, 0.18, -0.18, -0.20, -0.52, 0, -0.22, 0.18, 0, 0.38, -0.12, 0.405, -0.558, -0.45, -0.38]),
        ("Invert green channel, rotate +60 deg clockwise, zoom in 1.20x, and shift down-left",
         [0.20, 0, 0, -0.18, 0, -2.0, 0, 1.0, 0, 0, -0.25, -0.12, 0.182, 1.047, -0.32, 0.42]),
        ("Convert to sepia negative, zoom out 0.75x, rotate -40 deg, and shift right-up",
         [-1.393, -0.769, -0.189, 0.95, -0.349, -1.686, -0.168, 0.90, -0.272, -0.534, -1.131, 0.85, -0.288, -0.698, 0.36, -0.32]),
        ("Apply deep emerald-forest grade, rotate +40 deg, zoom in 1.35x, and shift right-up",
         [-0.52, 0, 0, -0.20, 0, 0.32, 0, -0.08, 0, 0, -0.48, -0.20, 0.300, 0.698, 0.40, -0.40]),
        ("Cycle RGB channels to GBR, boost contrast, rotate -55 deg, and zoom in 1.25x",
         [-1.0, 1.15, 0, -0.10, 0, -1.0, 1.15, -0.10, 1.15, 0, -1.0, -0.10, 0.223, -0.960, 0.28, 0.32]),
        ("Apply moody dark sapphire grade (-0.36), rotate +35 deg, zoom in 1.40x, and shift left-down",
         [-0.48, 0, 0, -0.36, 0, -0.28, 0, -0.28, 0, 0, 0.30, -0.10, 0.336, 0.611, -0.42, 0.32]),
        ("Invert red and blue channels, zoom out 0.78x, rotate -48 deg, and shift right-up",
         [-2.0, 0, 0, 1.0, 0, 0.12, 0, -0.16, 0, 0, -2.0, 1.0, -0.248, -0.838, 0.48, -0.24]),
        ("Apply bold crimson-coral grade, zoom in 1.55x, rotate +30 deg, and shift left-down",
         [0.45, 0.10, 0, 0.04, -0.15, -0.55, 0, -0.24, -0.10, 0, -0.60, -0.26, 0.438, 0.524, -0.28, 0.44]),
    ]
    return [(desc, np.array(vec, dtype=np.float32)) for desc, vec in presets]


def _sample_varied_edit(
    idx: int,
    presets: list[tuple[str, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[str, np.ndarray]:
    """Return base preset for the first cycle and deterministic continuous variations beyond."""
    if idx < len(presets):
        desc, vec = presets[idx]
        return desc, vec.copy()
    base_desc, base_vec = presets[idx % len(presets)]
    vec = base_vec.copy()
    # Perturb geometric warp and color bias while guaranteeing strong non-identity magnitude
    d_scale = float(rng.uniform(-0.18, 0.18))
    d_rot_deg = float(rng.choice([-1.0, 1.0]) * rng.uniform(12.0, 28.0))
    d_tx = float(rng.uniform(-0.18, 0.18))
    d_ty = float(rng.uniform(-0.18, 0.18))
    vec[12] = float(np.clip(vec[12] + d_scale, -0.55, 0.58))
    vec[13] = float(np.clip(vec[13] + math.radians(d_rot_deg), -1.35, 1.35))
    vec[14] = float(np.clip(vec[14] + d_tx, -0.65, 0.65))
    vec[15] = float(np.clip(vec[15] + d_ty, -0.65, 0.65))
    # Ensure at least moderate rotation/shift magnitude
    if abs(vec[13]) < 0.35:
        vec[13] = 0.50 if vec[13] >= 0 else -0.50
    c_bias = rng.uniform(-0.08, 0.08, size=3).astype(np.float32)
    vec[3] += float(c_bias[0])
    vec[7] += float(c_bias[1])
    vec[11] += float(c_bias[2])
    eff_scale = math.exp(float(vec[12]))
    eff_rot_deg = math.degrees(float(vec[13]))
    eff_tx = math.tanh(float(vec[14])) * 0.5
    eff_ty = math.tanh(float(vec[15])) * 0.5
    desc = (
        f"{base_desc}; refined warp: scale={eff_scale:.2f}x, rot={eff_rot_deg:+.1f} deg, "
        f"shift=({eff_tx:+.2f}, {eff_ty:+.2f}), rgb_bias=({c_bias[0]:+.2f}, {c_bias[1]:+.2f}, {c_bias[2]:+.2f})"
    )
    return desc, vec


def _open_real_oss_rgb(path: Path) -> Image.Image:
    with Image.open(path) as raw:
        if raw.mode in ("RGBA", "LA") or ("transparency" in raw.info):
            rgba = raw.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (236, 239, 244, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return raw.convert("RGB")


def _load_real_oss_images(asset_dirs: Sequence[Path], max_images: int = 32) -> list[tuple[str, Image.Image]]:
    out: list[tuple[str, Image.Image]] = []
    exts = ("*.png", "*.jpg", "*.jpeg")
    for d in asset_dirs:
        if not d.is_dir():
            continue
        files: list[Path] = []
        for pat in exts:
            files.extend(sorted(d.rglob(pat)))
        for p in files:
            try:
                img = _open_real_oss_rgb(p)
                out.append((str(p), img))
                if len(out) >= max_images:
                    return out
            except Exception:
                continue
    return out


def load_real_oss_image_bank(
    split: str,
    *,
    asset_dirs: Sequence[Path] = (),
    max_images: int = 340,
    manifest_path: Path | None = None,
) -> list[tuple[str, Image.Image]]:
    """Load strictly split-disjoint real OSS images from `oss_images_manifest.json` (or `asset_dirs`)."""
    mp = manifest_path or REAL_OSS_IMAGES_MANIFEST
    out: list[tuple[str, Image.Image]] = []
    if mp.is_file():
        payload = json.loads(mp.read_text(encoding="utf-8"))
        entries = [e for e in payload.get("images", []) if e.get("split") == split]
        for e in entries:
            if len(out) >= max_images:
                break
            p = Path(e["abs_path"]) if e.get("abs_path") else (_REPO_ROOT / e["path"])
            if not p.is_file():
                p = _REPO_ROOT / str(e.get("path", ""))
            if not p.is_file():
                continue
            try:
                img = _open_real_oss_rgb(p)
                repo = str(e.get("source_repo", ""))
                tag = f"{repo}::{p.name}" if repo else str(p)
                out.append((tag, img))
            except Exception:
                continue
    if out:
        return out
    if asset_dirs:
        return _load_real_oss_images(asset_dirs, max_images=max_images)
    return []


def _fallback_test_images(count: int = 6) -> list[tuple[str, Image.Image]]:
    """Only used for fast offline unit tests when Wave 23 real-OSS PNGs are not yet on disk."""
    imgs: list[tuple[str, Image.Image]] = []
    yy, xx = np.mgrid[0:RENDER_SIZE, 0:RENDER_SIZE] / float(RENDER_SIZE)
    for i in range(count):
        arr = np.ones((RENDER_SIZE, RENDER_SIZE, 3), dtype=np.float32) * 0.96
        cx, cy = 0.35 + 0.08 * (i % 4), 0.35 + 0.08 * ((i // 2) % 3)
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < (0.22 ** 2)
        col = np.array([0.15 + 0.14 * i, 0.3 + 0.1 * (i % 3), 0.85 - 0.12 * i], dtype=np.float32).clip(0.05, 0.95)
        arr[mask] = col
        imgs.append((f"unit-test-canvas-{i}", Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")))
    return imgs


def generate_track_c_tasks(
    *,
    asset_dirs: Sequence[Path] = (),
    num_per_subtrack: int = 12,
    split: str = "train",
    seed: int = 303,
    allow_unit_test_fallback: bool = False,
) -> list[TrackCTask]:
    """Build Track C multimodal `(image + description -> compressed numerical image)` tasks."""
    if allow_unit_test_fallback and not asset_dirs:
        loaded = _fallback_test_images(max(6, num_per_subtrack))
    else:
        loaded = load_real_oss_image_bank(
            split,
            asset_dirs=asset_dirs,
            max_images=max(48, num_per_subtrack * 2),
        )
    if not loaded:
        if not allow_unit_test_fallback:
            raise FileNotFoundError(
                f"No real-OSS image assets found for split={split!r} in manifest {REAL_OSS_IMAGES_MANIFEST} "
                f"or dirs {[str(d) for d in asset_dirs]}. Run tools/scale-tinker-num-corpus.py first."
            )
        loaded = _fallback_test_images(max(6, num_per_subtrack))

    rng = np.random.default_rng(seed + (0 if split == "train" else 33331))
    presets = _make_edit_presets()
    tasks: list[TrackCTask] = []

    # C3: 1-token affine color-grade + 2D warp
    for idx in range(num_per_subtrack):
        src_name, pil_img = loaded[idx % len(loaded)]
        desc, gt_params = _sample_varied_edit(idx, presets, rng)
        in_np = _pil_to_tensor_np(pil_img, RENDER_SIZE)
        with torch.no_grad():
            tgt_t = apply_affine_grade_warp_torch(torch.from_numpy(in_np), torch.from_numpy(gt_params))
        tasks.append(TrackCTask(
            task_id=f"trackc-{split}-grade-{idx:03d}",
            subtrack="affine_grade_warp",
            prompt=(
                f"Apply the following continuous image manipulation to the input image: {desc}.\n"
                "Output the 16-float continuous color-grade + 2D warp operator in 1 numerical readout token."
            ),
            input_image=pil_img.resize((128, 128), Image.Resampling.BILINEAR),
            input_tensor=in_np,
            target_tensor=tgt_t.numpy().astype(np.float32),
            target_params=gt_params,
            source_asset=src_name,
        ))

    # C2: 4-token compressed 2D DCT image output
    for idx in range(num_per_subtrack):
        src_name, pil_img = loaded[(idx + max(1, len(loaded) // 3)) % len(loaded)]
        desc, gt_params = _sample_varied_edit(idx + 2, presets, rng)
        in_np = _pil_to_tensor_np(pil_img, RENDER_SIZE)
        with torch.no_grad():
            tgt_t = apply_affine_grade_warp_torch(torch.from_numpy(in_np), torch.from_numpy(gt_params))
        tgt_np = tgt_t.numpy().astype(np.float32)
        gt_dct = encode_image_to_dct_coeffs(tgt_np)
        tasks.append(TrackCTask(
            task_id=f"trackc-{split}-dct-{idx:03d}",
            subtrack="dct_rgb",
            prompt=(
                f"Transform the input image according to: {desc}.\n"
                "Output the compressed 61-coefficient YCbCr 2D DCT image representation in 4 numerical readout tokens."
            ),
            input_image=pil_img.resize((128, 128), Image.Resampling.BILINEAR),
            input_tensor=in_np,
            target_tensor=tgt_np,
            target_params=gt_dct,
            source_asset=src_name,
        ))

    # C1: 4-token compressed 2D Gaussian Splatting (2DGS)
    for idx in range(num_per_subtrack):
        src_name, pil_img = loaded[(idx + max(2, (2 * len(loaded)) // 3)) % len(loaded)]
        in_np = _pil_to_tensor_np(pil_img, RENDER_SIZE)
        tasks.append(TrackCTask(
            task_id=f"trackc-{split}-2dgs-{idx:03d}",
            subtrack="2dgs",
            prompt=(
                "Represent the input image as 8 continuous anisotropic 2D Gaussians "
                "(cx, cy, sx, sy, theta, r, g, b) packed into 4 numerical readout tokens."
            ),
            input_image=pil_img.resize((128, 128), Image.Resampling.BILINEAR),
            input_tensor=in_np,
            target_tensor=in_np,
            target_params=None,
            source_asset=src_name,
        ))

    return tasks


def compute_track_c_loss(
    z_pred: torch.Tensor,
    task: TrackCTask,
    *,
    param_anchor_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure-PyTorch differentiable rendering + pixel L1 + SSIM loss for Track C."""
    in_t = torch.from_numpy(task.input_tensor).to(dtype=z_pred.dtype, device=z_pred.device)
    tgt_t = torch.from_numpy(task.target_tensor).to(dtype=z_pred.dtype, device=z_pred.device)

    if task.subtrack == "affine_grade_warp":
        pred_img = apply_affine_grade_warp_torch(in_t, z_pred[:16])
    elif task.subtrack == "dct_rgb":
        pred_img = decode_dct_coeffs_torch(z_pred[:DCT_TOTAL_COEFFS])
    elif task.subtrack == "2dgs":
        pred_img = render_2dgs_torch(z_pred[: NUM_GAUSSIANS * 8])
    else:
        raise ValueError(f"Unknown Track C subtrack: {task.subtrack}")

    img_loss, metrics = image_l1_ssim_loss(pred_img, tgt_t)
    loss = img_loss
    if task.target_params is not None and param_anchor_weight > 0.0:
        gt_p = torch.from_numpy(task.target_params).to(dtype=z_pred.dtype, device=z_pred.device)
        p_mse = torch.mean((z_pred[: len(gt_p)] - gt_p) ** 2)
        loss = loss + param_anchor_weight * p_mse
        metrics["param_mse"] = float(p_mse.detach().item())
    return loss, metrics
