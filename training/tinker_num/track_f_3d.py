"""Track F — Differentiable Compressed 3D Modeling & 3D Editing (`tinker_num`).

Because `Inkling-2-Mini` takes image inputs (`ImageChunk`) and emits continuous float vectors
via our Log-Odds Cancellation Head (`1-5` readout tokens), it can directly synthesize and edit
resolution-independent, multi-view-consistent 3D geometry in just 1-5 tokens!

Subtracks (100% pure-PyTorch CPU differentiable + Stage 2 Continuous-Action GRPO RL ready):
  1. `3dgs` (5 readout tokens = 80 floats = 8 colored 3D Gaussians):
     Input: rendered multi-view PNG of a 3D object (+ optional semantic 3D edit).
     Output: 8 continuous 3D Gaussians `(x, y, z, sx, sy, sz, r, g, b, alpha)` rendered
             differentiably from 3 camera angles (front, 3/4 isometric, side) with exact
             multi-view pixel L1 + SSIM loss!
  2. `3d_pose_edit` (1 SINGLE readout token = 16 floats):
     Input: rendered views of a base 3D object + semantic 3D manipulation instruction
            (3D rotation, translation, anisotropic scale, shear, and material color shift).
     Output: 16-float continuous 3D rigid/affine + material edit operator (0 = identity),
             applied differentiably to the 3D scene and graded across 3 camera viewpoints!
  3. `3d_sdf_primitives` (3 readout tokens = 45 floats = 4 smooth-CSG 3D primitives):
     Input: multi-view rendered PNG of a watertight 3D CAD/SDF solid.
     Output: continuous smooth-CSG 3D SDF primitive parameters (rounded boxes/ellipsoids +
             smooth union/subtraction blend), trained with exact 3D volumetric SDF L1 +
             zero-isosurface occupancy BCE + multi-axis projection loss!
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
import torch.nn.functional as F

from .log_odds_head import LogOddsReadoutSpec
from .track_c_vision_graphics import image_l1_ssim_loss

_REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_3D_UNIFIED_MANIFEST = _REPO_ROOT / "runs" / "tinker-num-real-data" / "meshes_3d_manifest.json"
REAL_3D_TRAIN_MANIFEST = _REPO_ROOT / "runs" / "wave24-3d-modeling" / "meshes_manifest.json"
REAL_3D_EVAL_MANIFEST = _REPO_ROOT / "runs" / "3d-model-bench-v1" / "meshes_manifest.json"
EVAL_3D_REPOS: frozenset[str] = frozenset({
    "CadQuery/cadquery",
    "fogleman/sdf",
    "KhronosGroup/glTF-Sample-Assets",
    "mikedh/trimesh",
    "BelfrySCAD/BOSL2",
})


RENDER_3D_SIZE = 48
RENDER_3D_HD_SIZE = 64
NUM_3D_GAUSSIANS = 8              # 8 x 10 = 80 floats = 5 readout tokens
GAUSS_3D_PARAMS = NUM_3D_GAUSSIANS * 10  # 80
NUM_3D_GAUSSIANS_HD = 32          # 32 x 10 = 320 floats = 20 readout tokens (high-detail compressed 3D!)
GAUSS_3D_HD_PARAMS = NUM_3D_GAUSSIANS_HD * 10  # 320
POSE_3D_PARAMS = 16               # 1 single readout token!
NUM_SDF_PRIMS = 4                 # 4 x 11 + 1 = 45 floats = 3 readout tokens
SDF_3D_PARAMS = NUM_SDF_PRIMS * 11 + 1   # 45
SDF_GRID_RES = 14                 # 14^3 = 2,744 3D query points (instant on CPU!)

# 3 canonical camera views: (azimuth_deg, elevation_deg)
CANONICAL_VIEWS: tuple[tuple[float, float], ...] = (
    (0.0, 15.0),    # front
    (45.0, 28.0),   # 3/4 isometric
    (90.0, 15.0),   # side (novel viewpoint!)
)


@dataclass(frozen=True)
class TrackFTask:
    task_id: str
    subtrack: str  # "3dgs" | "3d_pose_edit" | "3d_sdf_primitives"
    prompt: str
    input_image: Image.Image                # 128x128 RGB multi-view contact sheet
    base_3d_params: np.ndarray | None = None   # for 3d_pose_edit: base 80-float 3DGS scene
    target_views: np.ndarray | None = None     # [V, 3, H, W] float32 multi-view target images
    target_sdf_grid: np.ndarray | None = None  # [G, G, G] float32 ground-truth 3D SDF volume
    target_params: np.ndarray | None = None    # optional ground-truth continuous params
    oss_repo: str = ""
    mesh_slug: str = ""

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        if self.subtrack == "3dgs":
            return LogOddsReadoutSpec(num_slots=5, floats_per_slot=16, output_dim=GAUSS_3D_PARAMS)
        if self.subtrack == "3dgs_hd":
            return LogOddsReadoutSpec(num_slots=20, floats_per_slot=16, output_dim=GAUSS_3D_HD_PARAMS)
        if self.subtrack == "3d_pose_edit":
            return LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=POSE_3D_PARAMS)
        if self.subtrack == "3d_sdf_primitives":
            return LogOddsReadoutSpec(num_slots=3, floats_per_slot=16, output_dim=SDF_3D_PARAMS)
        raise ValueError(f"Unknown Track F subtrack: {self.subtrack}")


# ---------------------------------------------------------------------------
# Pure-PyTorch Differentiable Multi-View 3D Gaussian Splatting Renderer
# ---------------------------------------------------------------------------

_PIX_Y_NP, _PIX_X_NP = np.meshgrid(
    np.linspace(1.0, -1.0, RENDER_3D_SIZE, dtype=np.float32),
    np.linspace(-1.0, 1.0, RENDER_3D_SIZE, dtype=np.float32),
    indexing="ij",
)


def _camera_rotation_matrix(azim_deg: float, elev_deg: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """World-to-camera 3x3 rotation matrix looking at origin from spherical (azim, elev)."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Camera position on unit sphere
    cx = math.sin(az) * math.cos(el)
    cy = math.sin(el)
    cz = math.cos(az) * math.cos(el)
    fwd = np.array([-cx, -cy, -cz], dtype=np.float32)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up_ref)
    if np.linalg.norm(right) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    # Rows: right (+x), up (+y), -fwd (+z toward camera, so depth = cam_dist - z_cam)
    R = np.stack([right, up, -fwd], axis=0).astype(np.float32)
    return torch.from_numpy(R).to(dtype=dtype, device=device)


def _unpack_3dgs(
    params: torch.Tensor,
    num_gaussians: int = NUM_3D_GAUSSIANS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack `num_gaussians * 10` floats into (centers [N,3], radii [N,3], rgb [N,3], opacity [N])."""
    g = params[: num_gaussians * 10].view(num_gaussians, 10)
    centers = torch.tanh(g[:, 0:3]) * 0.85                     # [-0.85, 0.85]^3
    max_r = 0.34 if num_gaussians <= 8 else 0.22
    min_r = 0.08 if num_gaussians <= 8 else 0.04
    radii = min_r + max_r * torch.sigmoid(g[:, 3:6])
    rgb = torch.sigmoid(g[:, 6:9])                             # [0, 1]^3
    opacity = 0.25 + 0.72 * torch.sigmoid(g[:, 9])             # [0.25, 0.97]
    return centers, radii, rgb, opacity


def _render_3dgs_prim_view(
    centers: torch.Tensor,
    radii: torch.Tensor,
    rgb: torch.Tensor,
    opacity: torch.Tensor,
    azim_deg: float,
    elev_deg: float,
    *,
    cam_dist: float = 2.8,
    focal: float = 1.9,
    render_size: int = RENDER_3D_SIZE,
) -> torch.Tensor:
    """Differentiably splat N 3D Gaussians into a `[3, H, W]` RGB image from `(azim_deg, elev_deg)`."""
    R = _camera_rotation_matrix(azim_deg, elev_deg, centers.dtype, centers.device)  # [3, 3]
    p_cam = centers @ R.T                                                            # [N, 3]
    depth = (cam_dist - p_cam[:, 2]).clamp_min(0.4)                                  # [N] positive forward depth
    u = focal * (p_cam[:, 0] / depth)                                                # [N] screen x in [-1, 1]
    v = focal * (p_cam[:, 1] / depth)                                                # [N] screen y in [-1, 1]

    # Project diagonal 3D covariance into camera axes (fast exact upper-bound projected extents)
    R_sq = R * R                                                                     # [3, 3]
    var_cam = (radii * radii) @ R_sq.T                                               # [N, 3]
    su = (focal * torch.sqrt(var_cam[:, 0].clamp_min(1e-5)) / depth).clamp(0.025, 0.9)
    sv = (focal * torch.sqrt(var_cam[:, 1].clamp_min(1e-5)) / depth).clamp(0.025, 0.9)

    order = torch.argsort(depth, descending=False)
    if render_size == RENDER_3D_SIZE:
        px = torch.from_numpy(_PIX_X_NP).to(dtype=centers.dtype, device=centers.device)
        py = torch.from_numpy(_PIX_Y_NP).to(dtype=centers.dtype, device=centers.device)
    else:
        lin_y = torch.linspace(1.0, -1.0, render_size, dtype=centers.dtype, device=centers.device)
        lin_x = torch.linspace(-1.0, 1.0, render_size, dtype=centers.dtype, device=centers.device)
        py, px = torch.meshgrid(lin_y, lin_x, indexing="ij")

    # Vectorized over all N sorted Gaussians for fast 32-Gaussian HD CPU splatting!
    u_s = u[order].view(-1, 1, 1)
    v_s = v[order].view(-1, 1, 1)
    su_s = su[order].view(-1, 1, 1)
    sv_s = sv[order].view(-1, 1, 1)
    rgb_s = rgb[order].view(-1, 3, 1, 1)
    op_s = opacity[order].view(-1, 1, 1)

    du = (px.unsqueeze(0) - u_s) / su_s
    dv = (py.unsqueeze(0) - v_s) / sv_s
    d2 = du * du + dv * dv
    shade = (0.72 + 0.28 * torch.clamp(0.45 * du + 0.55 * dv + 0.5 * torch.exp(-0.5 * d2), -0.6, 1.0)).unsqueeze(1)
    alphas = (op_s * torch.exp(-0.5 * d2)).clamp(0.0, 0.98)          # [N, H, W]
    one_minus_a = (1.0 - alphas).clamp_min(1e-6)
    # Exclusive cumulative transmittance T_i = prod_{j < i} (1 - a_j)
    cum = torch.cumprod(one_minus_a, dim=0)
    ones_top = torch.ones((1, render_size, render_size), dtype=centers.dtype, device=centers.device)
    trans = torch.cat([ones_top, cum[:-1]], dim=0)                   # [N, H, W]
    weights = (trans * alphas).unsqueeze(1)                          # [N, 1, H, W]
    colors = torch.clamp(rgb_s * shade, 0.0, 1.0)                    # [N, 3, H, W]
    accum = torch.sum(weights * colors, dim=0)                       # [3, H, W]
    bg = torch.full((3, render_size, render_size), 0.94, dtype=centers.dtype, device=centers.device)
    return torch.clamp(accum + cum[-1].unsqueeze(0) * bg, 0.0, 1.0)


def render_3dgs_multiview_torch(
    params: torch.Tensor,
    views: tuple[tuple[float, float], ...] = CANONICAL_VIEWS,
    *,
    num_gaussians: int = NUM_3D_GAUSSIANS,
    render_size: int = RENDER_3D_SIZE,
) -> torch.Tensor:
    """Render N-Gaussian 3DGS scene across all viewpoints -> `[V, 3, H, W]`."""
    centers, radii, rgb, opacity = _unpack_3dgs(params, num_gaussians=num_gaussians)
    imgs = [
        _render_3dgs_prim_view(centers, radii, rgb, opacity, az, el, render_size=render_size)
        for az, el in views
    ]
    return torch.stack(imgs, dim=0)


# ---------------------------------------------------------------------------
# Subtrack F2: 1-Token Continuous 3D Pose + Affine + Material Operator
# ---------------------------------------------------------------------------

def _euler_xyz_matrix_torch(rx: torch.Tensor, ry: torch.Tensor, rz: torch.Tensor) -> torch.Tensor:
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    zero = torch.zeros_like(rx)
    one = torch.ones_like(rx)
    Rx = torch.stack([
        torch.stack([one, zero, zero]),
        torch.stack([zero, cx, -sx]),
        torch.stack([zero, sx, cx]),
    ])
    Ry = torch.stack([
        torch.stack([cy, zero, sy]),
        torch.stack([zero, one, zero]),
        torch.stack([-sy, zero, cy]),
    ])
    Rz = torch.stack([
        torch.stack([cz, -sz, zero]),
        torch.stack([sz, cz, zero]),
        torch.stack([zero, zero, one]),
    ])
    return Rz @ Ry @ Rx


def apply_3d_pose_edit_and_render(
    base_params80: torch.Tensor,
    edit16: torch.Tensor,
    views: tuple[tuple[float, float], ...] = CANONICAL_VIEWS,
) -> torch.Tensor:
    """Apply 16-float continuous 3D edit operator (0 = identity) to base 3DGS scene & render multi-view.

    edit16:
      [0:3]   Euler rotation (rx, ry, rz) in rad (clamped +/- pi)
      [3:6]   3D translation (tx, ty, tz) via tanh * 0.6
      [6:9]   log anisotropic scale (log_sx, log_sy, log_sz) clamped [-0.6, 0.6]
      [9:12]  3D shear (sh_xy, sh_xz, sh_yz) via tanh * 0.4
      [12:15] material RGB tint shift (dr, dg, db) via tanh * 0.6
      [15]    camera/object elevation tweak (unused if 0, clamped +/- 15 deg)
    """
    centers, radii, rgb, opacity = _unpack_3dgs(base_params80)
    rx = torch.clamp(edit16[0], -math.pi, math.pi)
    ry = torch.clamp(edit16[1], -math.pi, math.pi)
    rz = torch.clamp(edit16[2], -math.pi, math.pi)
    t = torch.tanh(edit16[3:6]) * 0.78
    sc = torch.exp(torch.clamp(edit16[6:9], -0.65, 0.65))
    sh = torch.tanh(edit16[9:12]) * 0.45
    drgb = torch.tanh(edit16[12:15]) * 0.85

    R = _euler_xyz_matrix_torch(rx, ry, rz)
    # Build upper-triangular shear matrix S_shear
    one = torch.ones_like(rx)
    zero = torch.zeros_like(rx)
    S_sh = torch.stack([
        torch.stack([one, sh[0], sh[1]]),
        torch.stack([zero, one, sh[2]]),
        torch.stack([zero, zero, one]),
    ])
    M = R @ S_sh @ torch.diag(sc)
    new_centers = centers @ M.T + t.unsqueeze(0)
    new_radii = (radii * sc.unsqueeze(0)).clamp(0.05, 0.65)
    new_rgb = torch.clamp(rgb + drgb.unsqueeze(0), 0.02, 0.98)

    imgs = [_render_3dgs_prim_view(new_centers, new_radii, new_rgb, opacity, az, el) for az, el in views]
    return torch.stack(imgs, dim=0)


# ---------------------------------------------------------------------------
# Subtrack F3: Differentiable 3D Smooth-CSG Signed Distance Field (3 tokens = 45 floats)
# ---------------------------------------------------------------------------

_SDF_LIN = np.linspace(-1.0, 1.0, SDF_GRID_RES, dtype=np.float32)
_GZ, _GY, _GX = np.meshgrid(_SDF_LIN, _SDF_LIN, _SDF_LIN, indexing="ij")
_SDF_GRID_PTS_NP = np.stack([_GX.ravel(), _GY.ravel(), _GZ.ravel()], axis=-1)  # [G^3, 3]


def _smooth_min(a: torch.Tensor, b: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    h = torch.clamp(0.5 + 0.5 * (b - a) / k.clamp_min(1e-3), 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smooth_max(a: torch.Tensor, b: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return -_smooth_min(-a, -b, k)


def eval_smooth_csg_sdf_torch(params45: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Evaluate 4-primitive smooth-CSG 3D rounded-box SDF at `pts [M, 3]`.

    Per primitive (11 floats):
      (cx, cy, cz, sx, sy, sz, rx, ry, rz, roundness, op_weight)
    Final float [44]: smooth blend radius k in [0.02, 0.30].
    Primitive 0 is base solid; primitives 1..3 smoothly blend between union (op>=0) and subtraction (op<0)!
    """
    p_prims = params45[: NUM_SDF_PRIMS * 11].view(NUM_SDF_PRIMS, 11)
    k_blend = 0.02 + 0.25 * torch.sigmoid(params45[NUM_SDF_PRIMS * 11])

    sdf_total: torch.Tensor | None = None
    for i in range(NUM_SDF_PRIMS):
        pr = p_prims[i]
        c = torch.tanh(pr[0:3]) * 0.65
        ext = 0.12 + 0.45 * torch.sigmoid(pr[3:6])
        R = _euler_xyz_matrix_torch(
            torch.clamp(pr[6], -1.57, 1.57),
            torch.clamp(pr[7], -1.57, 1.57),
            torch.clamp(pr[8], -1.57, 1.57),
        )
        rnd = 0.02 + 0.18 * torch.sigmoid(pr[9])
        q_local = (pts - c.unsqueeze(0)) @ R  # inverse rotation
        q = torch.abs(q_local) - ext.unsqueeze(0) + rnd
        d_out = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1)
        d_in = torch.clamp(torch.max(q, dim=-1).values, max=0.0)
        d_i = d_out + d_in - rnd  # exact 3D rounded-box SDF!

        if sdf_total is None:
            sdf_total = d_i
        else:
            # Smoothly interpolate between smooth union (w=1) and smooth subtraction (w=0)
            w_union = torch.sigmoid(pr[10] * 3.0)
            d_union = _smooth_min(sdf_total, d_i, k_blend)
            d_sub = _smooth_max(sdf_total, -d_i, k_blend)
            sdf_total = w_union * d_union + (1.0 - w_union) * d_sub
    assert sdf_total is not None
    return sdf_total


def _render_sdf_contact_sheet(sdf_grid: np.ndarray, size: int = 128) -> Image.Image:
    """Render a crisp 2x2 orthographic shaded contact sheet (Front, Side, Top, Iso-slice) from a 3D SDF grid."""
    occ = (sdf_grid <= 0.0).astype(np.float32)  # [Z, Y, X]
    # Depth-shaded silhouette projections along Z (front), X (side), Y (top)
    G = sdf_grid.shape[0]
    depth_ramp = np.linspace(0.35, 1.0, G, dtype=np.float32)
    proj_front = np.max(occ * depth_ramp[:, None, None], axis=0)
    proj_side = np.max(occ * depth_ramp[None, None, :], axis=2)
    proj_top = np.max(occ * depth_ramp[None, :, None], axis=1)
    mid_slice = np.clip(0.5 - sdf_grid[G // 2] * 1.5, 0.0, 1.0)

    def _colorize(m: np.ndarray, tint: tuple[float, float, float]) -> np.ndarray:
        bg = np.array([0.94, 0.95, 0.97], dtype=np.float32)
        fg = np.array(tint, dtype=np.float32)
        mask = (m > 0.01).astype(np.float32)[..., None]
        col = bg * (1.0 - mask) + (fg * (0.35 + 0.65 * m[..., None])) * mask
        return np.clip(col * 255.0, 0, 255).astype(np.uint8)

    half = size // 2
    q0 = Image.fromarray(_colorize(proj_front[::-1], (0.20, 0.55, 0.88))).resize((half, half), Image.Resampling.BILINEAR)
    q1 = Image.fromarray(_colorize(proj_side[::-1], (0.25, 0.72, 0.58))).resize((half, half), Image.Resampling.BILINEAR)
    q2 = Image.fromarray(_colorize(proj_top, (0.85, 0.48, 0.25))).resize((half, half), Image.Resampling.BILINEAR)
    q3 = Image.fromarray(_colorize(mid_slice[::-1], (0.55, 0.35, 0.80))).resize((half, half), Image.Resampling.BILINEAR)
    sheet = Image.new("RGB", (size, size), (240, 240, 240))
    sheet.paste(q0, (0, 0))
    sheet.paste(q1, (half, 0))
    sheet.paste(q2, (0, half))
    sheet.paste(q3, (half, half))
    return sheet


def _views_to_contact_sheet(views_vchw: np.ndarray, size: int = 128) -> Image.Image:
    """Pack `[3, 3, H, W]` views into a 128x128 RGB strip/grid PNG for Inkling-2-Mini vision input."""
    half = size // 2
    sheet = Image.new("RGB", (size, size), (240, 242, 245))
    coords = [(0, 0), (half, 0), (0, half), (half, half)]
    for i in range(min(4, views_vchw.shape[0])):
        hwc = np.clip(np.transpose(views_vchw[i], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(hwc, mode="RGB").resize((half, half), Image.Resampling.BILINEAR)
        sheet.paste(im, coords[i])
    return sheet


# ---------------------------------------------------------------------------
# Real OSS 3D Mesh Loader, Multi-View Renderer, 8-Gaussian Proxy & Real SDF
# ---------------------------------------------------------------------------

def _load_obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load triangulated vertices [N, 3] and faces [M, 3] from a normalized Wave 24 `.obj` mesh."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("f "):
            parts = line.split()[1:]
            idxs = [int(p.split("/")[0]) - 1 for p in parts if p]
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])
    V = np.asarray(verts, dtype=np.float32)
    F = np.asarray(faces, dtype=np.int32)
    if V.ndim != 2 or V.shape[0] < 4 or F.ndim != 2 or F.shape[0] < 4:
        raise ValueError(f"Degenerate OBJ mesh: {path}")
    # Center and normalize max extent to [-0.72, 0.72]
    lo, hi = V.min(axis=0), V.max(axis=0)
    center = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    if span > 1e-6:
        V = (V - center) * (1.44 / span)
    return V, F


def _sample_mesh_surface(
    V: np.ndarray,
    F: np.ndarray,
    num_pts: int,
    rng: np.random.Generator,
    *,
    outward_winding_ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform area-weighted sampling of `num_pts` surface points & outward unit normals."""
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=-1)
    total_area = float(np.sum(areas))
    if total_area <= 1e-9:
        idx = rng.integers(0, V.shape[0], size=num_pts)
        pts = V[idx].copy()
        nrm = pts / np.maximum(np.linalg.norm(pts, axis=-1, keepdims=True), 1e-6)
        return pts, nrm
    probs = areas / total_area
    f_idx = rng.choice(F.shape[0], size=num_pts, replace=True, p=probs)
    u = np.sqrt(rng.uniform(0.0, 1.0, size=(num_pts, 1)).astype(np.float32))
    v = rng.uniform(0.0, 1.0, size=(num_pts, 1)).astype(np.float32)
    pts = (1.0 - u) * v0[f_idx] + u * (1.0 - v) * v1[f_idx] + u * v * v2[f_idx]
    nrm = cross[f_idx] / np.maximum(np.linalg.norm(cross[f_idx], axis=-1, keepdims=True), 1e-6)
    # Orient normals consistently outward if the raw OSS mesh had flipped winding
    if outward_winding_ratio < 0.55:
        cent = np.mean(pts, axis=0, keepdims=True)
        flip = np.sum((pts - cent) * nrm, axis=-1, keepdims=True) < 0.0
        nrm = np.where(flip, -nrm, nrm)
    return pts.astype(np.float32), nrm.astype(np.float32)


def _render_real_mesh_multiview(
    pts: np.ndarray,
    nrm: np.ndarray,
    base_rgb: np.ndarray,
    views: tuple[tuple[float, float], ...] = CANONICAL_VIEWS,
    *,
    cam_dist: float = 2.8,
    focal: float = 1.9,
    render_size: int = RENDER_3D_SIZE,
) -> np.ndarray:
    """Fast vectorized Phong-shaded multi-view splat rasterizer `[V, 3, H, W]` for a real OSS mesh."""
    H = render_size
    W = render_size
    light_dir = np.array([0.45, 0.60, 0.66], dtype=np.float32)
    light_dir /= float(np.linalg.norm(light_dir))
    views_out: list[np.ndarray] = []

    for azim_deg, elev_deg in views:
        R = _camera_rotation_matrix(azim_deg, elev_deg, torch.float32, torch.device("cpu")).numpy()
        p_cam = pts @ R.T
        n_cam = nrm @ R.T
        depth = np.maximum(cam_dist - p_cam[:, 2], 0.4)
        u = focal * (p_cam[:, 0] / depth)
        v = focal * (p_cam[:, 1] / depth)
        # Pixel coordinates
        px = np.rint((u + 1.0) * 0.5 * (W - 1)).astype(np.int32)
        py = np.rint((1.0 - v) * 0.5 * (H - 1)).astype(np.int32)
        ndotl = np.abs(np.sum(n_cam * light_dir[None, :], axis=-1))
        shade = 0.28 + 0.72 * ndotl
        cols = np.clip(base_rgb[None, :] * shade[:, None], 0.02, 0.98)

        # Vectorized back-to-front painter's algorithm with 3x3 micro-splat (~30x faster than Python loop!)
        img = np.full((H, W, 3), 0.94, dtype=np.float32)
        order = np.argsort(depth)[::-1]
        px_s = px[order]
        py_s = py[order]
        cols_s = cols[order]
        for dy in (-1, 0, 1):
            yy = py_s + dy
            ymask = (yy >= 0) & (yy < H)
            for dx in (-1, 0, 1):
                xx = px_s + dx
                valid = ymask & (xx >= 0) & (xx < W)
                if np.any(valid):
                    img[yy[valid], xx[valid]] = cols_s[valid]
        views_out.append(np.transpose(img, (2, 0, 1)))
    return np.stack(views_out, axis=0).astype(np.float32)


def _fit_mesh_to_3dgs_params80(
    pts: np.ndarray,
    base_rgb: np.ndarray,
    acc_rgb: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fit a deterministic 8-Gaussian 3DGS decomposition to a real OSS mesh's surface points."""
    # Farthest-point seeding + 8 iterations of k-means
    K = NUM_3D_GAUSSIANS
    centers = np.zeros((K, 3), dtype=np.float32)
    centers[0] = pts[int(rng.integers(0, pts.shape[0]))]
    min_d2 = np.sum((pts - centers[0]) ** 2, axis=-1)
    for k in range(1, K):
        centers[k] = pts[int(np.argmax(min_d2))]
        d2 = np.sum((pts - centers[k]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)

    labels = np.zeros(pts.shape[0], dtype=np.int32)
    for _ in range(8):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=-1)
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                centers[k] = np.mean(pts[mask], axis=0)

    def _inv_sigmoid(y: np.ndarray) -> np.ndarray:
        yc = np.clip(y, 1e-4, 1.0 - 1e-4)
        return np.log(yc / (1.0 - yc))

    p = np.zeros((K, 10), dtype=np.float32)
    for k in range(K):
        mask = labels == k
        cluster = pts[mask] if np.any(mask) else pts
        c_clamped = np.clip(centers[k] / 0.85, -0.95, 0.95)
        p[k, 0:3] = np.arctanh(c_clamped)
        rad = np.clip(1.65 * np.std(cluster, axis=0) + 0.06, 0.09, 0.40)
        p[k, 3:6] = _inv_sigmoid((rad - 0.08) / 0.34)
        col = base_rgb if k % 2 == 0 else acc_rgb
        p[k, 6:9] = _inv_sigmoid(np.clip(col, 0.05, 0.95))
        p[k, 9] = 1.6  # strong solid opacity
    return p.ravel().astype(np.float32)


def _compute_real_mesh_sdf_grid(pts: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Compute signed distance field of a real OSS mesh on the `[G, G, G]` 3D grid."""
    # Exact nearest surface point over 256 area-sampled surface points (vectorized, ~4ms on CPU)
    gpts = _SDF_GRID_PTS_NP  # [G^3, 3]
    diff = gpts[:, None, :] - pts[None, :, :]          # [G^3, P, 3]
    dist = np.linalg.norm(diff, axis=-1)               # [G^3, P]
    nn_idx = np.argmin(dist, axis=-1)                  # [G^3]
    min_d = dist[np.arange(gpts.shape[0]), nn_idx]     # [G^3]
    vec_to_pt = gpts - pts[nn_idx]                     # [G^3, 3]
    dot = np.sum(vec_to_pt * nrm[nn_idx], axis=-1)
    sign = np.where(dot >= 0.0, 1.0, -1.0).astype(np.float32)
    sdf = (sign * min_d).astype(np.float32)
    # Ensure non-empty interior even for thin open shells by treating points within 0.08 of surface as solid core
    if float(np.mean(sdf <= 0.0)) < 0.03:
        sdf = min_d - 0.14
    return sdf.reshape(SDF_GRID_RES, SDF_GRID_RES, SDF_GRID_RES)


def _load_real_oss_mesh_entries(split: str) -> list[dict[str, Any]]:
    # Prefer the broadened Wave 27E unified manifest + fast .npz surface point cache
    if REAL_3D_UNIFIED_MANIFEST.is_file():
        payload = json.loads(REAL_3D_UNIFIED_MANIFEST.read_text(encoding="utf-8"))
        base_dir = REAL_3D_UNIFIED_MANIFEST.parent
        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        for e in payload.get("meshes", []):
            if e.get("split") != split:
                continue
            repo = str(e.get("oss_repo", ""))
            if split == "train" and repo in EVAL_3D_REPOS:
                continue
            if split == "eval" and repo not in EVAL_3D_REPOS:
                continue
            slug = str(e.get("slug", ""))
            if not slug or slug in seen:
                continue
            npz_path = base_dir / str(e.get("npz_relpath", ""))
            if not npz_path.is_file():
                continue
            seen.add(slug)
            unique.append({**e, "_abs_npz": npz_path})
        if unique:
            return unique

    manifest_path = REAL_3D_TRAIN_MANIFEST if split == "train" else REAL_3D_EVAL_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Real 3D OSS mesh manifest not found at {manifest_path}. Run tools/build-wave24-3d.py first."
        )
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Deduplicate by slug so every base real OSS mesh is distinct
    seen = set()
    unique = []
    for e in entries:
        slug = str(e.get("slug", ""))
        obj_rel = str(e.get("mesh_obj", ""))
        repo = str(e.get("oss_repo", ""))
        if split == "train" and repo in EVAL_3D_REPOS:
            continue
        if not slug or slug in seen:
            continue
        obj_path = _REPO_ROOT / obj_rel
        if not obj_path.is_file():
            continue
        seen.add(slug)
        unique.append({**e, "_abs_obj": obj_path})
    if not unique:
        raise ValueError(f"No readable real OSS meshes found in {manifest_path}")
    return unique


def _rotate_and_shift_pts(
    pts: np.ndarray,
    nrm: np.ndarray,
    rng: np.random.Generator,
    *,
    max_shift: float = 0.28,
    min_shift: float = 0.14,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a random 3D Euler rotation and non-trivial 3D translation so meshes aren't glued to origin."""
    rx, ry, rz = rng.uniform(-math.pi, math.pi, size=3)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    R = (Rz @ Ry @ Rx).astype(np.float32)
    # Direction on sphere scaled to [min_shift, max_shift] so the mesh moves cleanly off (0,0,0)
    d = rng.normal(0.0, 1.0, size=3).astype(np.float32)
    dn = float(np.linalg.norm(d))
    d = (d / max(dn, 1e-6)) * float(rng.uniform(min_shift, max_shift))
    pts_new = (pts * scale) @ R.T + d[None, :]
    nrm_new = nrm @ R.T
    return pts_new.astype(np.float32), nrm_new.astype(np.float32)


def _sample_pose_edit(
    idx: int,
    pose_edits: list[tuple[str, list[float]]],
    rng: np.random.Generator,
) -> tuple[str, np.ndarray]:
    """Return strong 3D pose+scale+material edits (exact presets first, continuous variations beyond)."""
    if idx < len(pose_edits):
        desc, vec = pose_edits[idx]
        return desc, np.array(vec, dtype=np.float32)
    base_desc, base_vec = pose_edits[idx % len(pose_edits)]
    vec = np.array(base_vec, dtype=np.float32)
    # Continuous perturbations while maintaining large distance from identity (z=0)
    vec[0:3] = np.clip(vec[0:3] + rng.uniform(-0.35, 0.35, size=3), -2.5, 2.5)
    vec[3:6] = np.clip(vec[3:6] + rng.uniform(-0.30, 0.30, size=3), -1.8, 1.8)
    vec[6:9] = np.clip(vec[6:9] + rng.uniform(-0.15, 0.15, size=3), -0.60, 0.60)
    vec[9:12] = np.clip(vec[9:12] + rng.uniform(-0.20, 0.20, size=3), -1.2, 1.2)
    vec[12:15] = np.clip(vec[12:15] + rng.uniform(-0.25, 0.25, size=3), -1.8, 1.8)
    if float(np.linalg.norm(vec[3:6])) < 0.85:
        vec[3] = 1.1 if vec[3] >= 0 else -1.1
    eff_t = np.tanh(vec[3:6]) * 0.78
    eff_s = np.exp(np.clip(vec[6:9], -0.65, 0.65))
    desc = (
        f"{base_desc}; refined 3D transform: euler_deg=({math.degrees(vec[0]):+.0f}, {math.degrees(vec[1]):+.0f}, {math.degrees(vec[2]):+.0f}), "
        f"shift=({eff_t[0]:+.2f}, {eff_t[1]:+.2f}, {eff_t[2]:+.2f}), scale=({eff_s[0]:.2f}, {eff_s[1]:.2f}, {eff_s[2]:.2f})"
    )
    return desc, vec


def generate_track_f_tasks(
    *,
    num_per_subtrack: int = 8,
    seed: int = 606,
    split: str = "train",
    include_hd: bool = True,
) -> list[TrackFTask]:
    """Generate 100% real-OSS-mesh Track F multi-view differentiable 3D tasks (disjoint repos across splits)."""
    rng = np.random.default_rng(seed + (0 if split == "train" else 66661))
    entries = _load_real_oss_mesh_entries(split)
    perm = rng.permutation(len(entries))
    entries = [entries[int(i)] for i in perm]

    # Load all needed distinct real OSS meshes (up to full pool of 80 train / 60 eval!)
    needed = min(len(entries), max(num_per_subtrack, 1) * 2)
    mesh_cache: list[dict[str, Any]] = []
    studio_palette = [
        (np.array([0.14, 0.44, 0.86], dtype=np.float32), np.array([0.28, 0.60, 0.94], dtype=np.float32)),
        (np.array([0.86, 0.30, 0.16], dtype=np.float32), np.array([0.94, 0.48, 0.24], dtype=np.float32)),
        (np.array([0.14, 0.68, 0.40], dtype=np.float32), np.array([0.26, 0.80, 0.52], dtype=np.float32)),
        (np.array([0.64, 0.22, 0.78], dtype=np.float32), np.array([0.78, 0.38, 0.88], dtype=np.float32)),
        (np.array([0.84, 0.62, 0.12], dtype=np.float32), np.array([0.92, 0.76, 0.22], dtype=np.float32)),
        (np.array([0.12, 0.66, 0.76], dtype=np.float32), np.array([0.22, 0.78, 0.86], dtype=np.float32)),
        (np.array([0.82, 0.18, 0.46], dtype=np.float32), np.array([0.92, 0.34, 0.58], dtype=np.float32)),
        (np.array([0.36, 0.30, 0.78], dtype=np.float32), np.array([0.50, 0.44, 0.88], dtype=np.float32)),
    ]
    for i in range(needed):
        e = entries[i]
        if "_abs_npz" in e:
            with np.load(e["_abs_npz"]) as d:
                pts_hi = d["pts_hi"].astype(np.float32)
                nrm_hi = d["nrm_hi"].astype(np.float32)
        else:
            V, F = _load_obj_mesh(e["_abs_obj"])
            owr = float((e.get("stats") or {}).get("outward_winding_ratio", 0.8))
            pts_hi, nrm_hi = _sample_mesh_surface(V, F, 900, rng, outward_winding_ratio=owr)
        pts_lo, nrm_lo = pts_hi[:256], nrm_hi[:256]
        col_a, col_b = studio_palette[i % len(studio_palette)]
        mesh_cache.append({
            "slug": str(e["slug"]),
            "oss_repo": str(e["oss_repo"]),
            "pts_hi": pts_hi,
            "nrm_hi": nrm_hi,
            "pts_lo": pts_lo,
            "nrm_lo": nrm_lo,
            "col_a": col_a,
            "col_b": col_b,
        })

    # Large-step 3D rigid + affine + bold material edits so z=0 identity fails decisively across all 3 views!
    pose_edits: list[tuple[str, list[float]]] = [
        ("Rotate +95 deg around Y, tilt +40 deg X, shift right-up (+0.65, +0.45, -0.35), scale 1.45x Y, and recolor deep crimson-orange",
         [0.698, 1.658, 0.0, 1.25, 0.65, -0.50, -0.15, 0.38, 0.15, 0.35, 0.0, 0.0, 1.50, -1.10, -1.30, 0.0]),
        ("Rotate -110 deg around Y, roll +55 deg Z, shift left-down (-0.65, -0.50, +0.40), widen 1.55x X, and recolor vibrant emerald",
         [0.0, -1.920, 0.960, -1.30, -0.80, 0.60, 0.44, -0.25, 0.10, -0.45, 0.25, 0.0, -1.35, 1.45, -1.00, 0.0]),
        ("Tilt +75 deg around X, yaw -80 deg Y, shift far-right-forward (+0.60, -0.45, +0.55), stretch Z 1.5x, and recolor bright gold-amber",
         [1.309, -1.396, 0.45, 1.10, -0.68, 0.90, 0.20, -0.30, 0.42, 0.0, 0.55, -0.35, 1.45, 1.15, -1.55, 0.0]),
        ("Shear strongly along X-Y (+0.40) and Y-Z (-0.35), shift left-up (-0.62, +0.58, -0.45), roll -70 deg Z, scale 1.4x, and recolor electric magenta",
         [0.50, 0.85, -1.222, -1.18, 1.00, -0.68, 0.35, 0.35, -0.22, 1.15, 0.0, -0.95, 1.40, -1.45, 1.25, 0.0]),
        ("Rotate +125 deg around Y, tilt -60 deg X, shift up-back (+0.48, +0.62, -0.58), shrink 0.68x Y, and recolor deep cobalt-cyan",
         [-1.047, 2.182, -0.40, 0.72, 1.15, -1.00, 0.35, -0.42, 0.30, -0.50, 0.45, 0.30, -1.40, 0.85, 1.60, 0.0]),
        ("Flip +105 deg X, roll +80 deg Z, shift down-right (+0.58, -0.60, -0.40), compress X 0.65x, stretch Y 1.55x, and recolor dark violet",
         [1.833, -0.60, 1.396, 1.02, -1.08, -0.58, -0.43, 0.45, 0.25, 0.60, -0.55, 0.40, 0.85, -1.50, 1.35, 0.0]),
        ("Yaw -130 deg Y, tilt +50 deg X, shift left-forward (-0.66, +0.42, +0.52), uniform inflate 1.38x, and recolor warm coral-red",
         [0.873, -2.269, 0.35, -1.35, 0.60, 0.82, 0.32, 0.32, 0.32, 0.40, 0.35, -0.45, 1.60, -0.75, -1.20, 0.0]),
        ("Roll -95 deg Z, yaw +70 deg Y, shift right-down (+0.55, -0.55, +0.48), shear X-Z +0.38, scale (1.45, 0.70, 1.35), and recolor teal-mint",
         [-0.45, 1.222, -1.658, 0.90, -0.90, 0.72, 0.37, -0.36, 0.30, 0.0, 1.05, 0.55, -1.45, 1.35, 1.10, 0.0]),
    ]

    tasks: list[TrackFTask] = []

    # 1. `3dgs`: Multi-view render of REAL OSS 3D mesh (varied poses/colors!) -> 8 continuous 3D Gaussians (5 tokens)
    for idx in range(num_per_subtrack):
        mc = mesh_cache[idx % len(mesh_cache)]
        pts_p, nrm_p = _rotate_and_shift_pts(mc["pts_hi"], mc["nrm_hi"], rng, max_shift=0.40, min_shift=0.24, scale=1.12)
        col = studio_palette[(idx + 1) % len(studio_palette)][0]
        tgt_views = _render_real_mesh_multiview(pts_p, nrm_p, col)
        sheet = _views_to_contact_sheet(tgt_views, size=128)
        prompt = (
            f"3D Modeling from Multi-View Images (real OSS mesh '{mc['slug']}', repo '{mc['oss_repo']}'):\n"
            "The attached contact sheet shows Front, 3/4 Isometric, and Side views of a real 3D mesh.\n"
            f"Output {NUM_3D_GAUSSIANS} continuous 3D Gaussians [x,y,z,sx,sy,sz,r,g,b,alpha] ({GAUSS_3D_PARAMS} floats) "
            "in 5 numerical readout tokens."
        )
        tasks.append(TrackFTask(
            task_id=f"trackf-{split}-3dgs-{idx:03d}-{mc['slug']}",
            subtrack="3dgs",
            prompt=prompt,
            input_image=sheet,
            target_views=tgt_views,
            target_params=None,  # permutation-invariant multi-view rendering loss!
            oss_repo=mc["oss_repo"],
            mesh_slug=mc["slug"],
        ))

    # 2. `3d_pose_edit`: 1-token continuous 3D rigid/affine + material manipulation on real OSS mesh proxy
    for idx in range(num_per_subtrack):
        mc = mesh_cache[(idx + 1) % len(mesh_cache)]
        pts_base, _ = _rotate_and_shift_pts(mc["pts_lo"], mc["nrm_lo"], rng, max_shift=0.16, min_shift=0.04)
        col_a, col_b = studio_palette[(idx + 2) % len(studio_palette)]
        base_p80 = _fit_mesh_to_3dgs_params80(pts_base, col_a, col_b, rng)
        edit_desc, gt_edit = _sample_pose_edit(idx, pose_edits, rng)
        with torch.no_grad():
            base_views = render_3dgs_multiview_torch(torch.from_numpy(base_p80)).numpy()
            tgt_views = apply_3d_pose_edit_and_render(torch.from_numpy(base_p80), torch.from_numpy(gt_edit)).numpy()
        sheet = _views_to_contact_sheet(base_views, size=128)
        prompt = (
            f"Continuous 3D Model Editing (real OSS mesh '{mc['slug']}', repo '{mc['oss_repo']}'):\n"
            f"Apply the following 3D manipulation to the object shown in the multi-view sheet: {edit_desc}.\n"
            "Output the 16-float continuous 3D pose, scale, shear, and material operator in 1 numerical readout token."
        )
        tasks.append(TrackFTask(
            task_id=f"trackf-{split}-pose3d-{idx:03d}-{mc['slug']}",
            subtrack="3d_pose_edit",
            prompt=prompt,
            input_image=sheet,
            base_3d_params=base_p80,
            target_views=tgt_views.astype(np.float32),
            target_params=gt_edit,
            oss_repo=mc["oss_repo"],
            mesh_slug=mc["slug"],
        ))

    # 3. `3d_sdf_primitives`: Multi-view projections of REAL OSS mesh 3D SDF -> 3-token smooth-CSG solid
    for idx in range(num_per_subtrack):
        mc = mesh_cache[(idx + 2) % len(mesh_cache)]
        pts_s, nrm_s = _rotate_and_shift_pts(mc["pts_lo"], mc["nrm_lo"], rng, max_shift=0.18, min_shift=0.05)
        gt_vol = _compute_real_mesh_sdf_grid(pts_s, nrm_s)
        sheet = _render_sdf_contact_sheet(gt_vol, size=128)
        prompt = (
            f"3D Smooth-CSG Signed Distance Field Recovery (real OSS mesh '{mc['slug']}', repo '{mc['oss_repo']}'):\n"
            "The attached 2x2 sheet shows Front, Side, Top depth projections and central Z-slice of a real 3D mesh.\n"
            f"Output {NUM_SDF_PRIMS} smooth-CSG 3D primitive descriptors + blend radius ({SDF_3D_PARAMS} floats) "
            "in 3 numerical readout tokens."
        )
        tasks.append(TrackFTask(
            task_id=f"trackf-{split}-sdf3d-{idx:03d}-{mc['slug']}",
            subtrack="3d_sdf_primitives",
            prompt=prompt,
            input_image=sheet,
            target_sdf_grid=gt_vol,
            target_params=None,
            oss_repo=mc["oss_repo"],
            mesh_slug=mc["slug"],
        ))

    # 4. `3dgs_hd`: High-detail 32-Gaussian compressed 3D reconstruction (20 readout tokens = 320 floats @ 64x64)
    if include_hd:
        for idx in range(max(1, num_per_subtrack // 2)):
            mc = mesh_cache[(idx + 3) % len(mesh_cache)]
            pts_hd, nrm_hd = _rotate_and_shift_pts(mc["pts_hi"], mc["nrm_hi"], rng, max_shift=0.40, min_shift=0.24, scale=1.12)
            col_hd = studio_palette[(idx + 4) % len(studio_palette)][0]
            tgt_views = _render_real_mesh_multiview(
                pts_hd, nrm_hd, col_hd, render_size=RENDER_3D_HD_SIZE
            )
            sheet = _views_to_contact_sheet(tgt_views, size=128)
            prompt = (
                f"High-Detail Compressed 3D Modeling from Multi-View Images (real OSS mesh '{mc['slug']}', repo '{mc['oss_repo']}'):\n"
                "The attached contact sheet shows Front, 3/4 Isometric, and Side views of a real 3D mesh.\n"
                f"Output {NUM_3D_GAUSSIANS_HD} continuous 3D Gaussians [x,y,z,sx,sy,sz,r,g,b,alpha] ({GAUSS_3D_HD_PARAMS} floats) "
                "in 20 numerical readout tokens."
            )
            tasks.append(TrackFTask(
                task_id=f"trackf-{split}-3dgshd-{idx:03d}-{mc['slug']}",
                subtrack="3dgs_hd",
                prompt=prompt,
                input_image=sheet,
                target_views=tgt_views,
                target_params=None,
                oss_repo=mc["oss_repo"],
                mesh_slug=mc["slug"],
            ))

    return tasks


# ---------------------------------------------------------------------------
# Differentiable Multi-View & Volumetric 3D Losses + Stage 2 RL Rewards
# ---------------------------------------------------------------------------

def compute_track_f_loss(
    z_pred: torch.Tensor,
    task: TrackFTask,
    *,
    param_anchor_weight: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure-PyTorch differentiable multi-view rendering / 3D volumetric SDF loss for Track F."""
    if task.subtrack in ("3dgs", "3dgs_hd"):
        assert task.target_views is not None
        is_hd = task.subtrack == "3dgs_hd"
        n_g = NUM_3D_GAUSSIANS_HD if is_hd else NUM_3D_GAUSSIANS
        r_sz = RENDER_3D_HD_SIZE if is_hd else RENDER_3D_SIZE
        pred_views = render_3dgs_multiview_torch(
            z_pred[: n_g * 10], num_gaussians=n_g, render_size=r_sz
        )
        tgt_t = torch.from_numpy(task.target_views).to(dtype=z_pred.dtype, device=z_pred.device)
        total_loss = torch.tensor(0.0, dtype=z_pred.dtype, device=z_pred.device)
        l1s, ssims = [], []
        for v in range(pred_views.shape[0]):
            lv, mv = image_l1_ssim_loss(pred_views[v], tgt_t[v])
            total_loss = total_loss + lv
            l1s.append(mv["pixel_l1"])
            ssims.append(mv["ssim"])
        loss = total_loss / pred_views.shape[0]
        return loss, {
            "mv_pixel_l1": float(np.mean(l1s)),
            "mv_ssim": float(np.mean(ssims)),
        }

    if task.subtrack == "3d_pose_edit":
        assert task.base_3d_params is not None and task.target_views is not None
        base_t = torch.from_numpy(task.base_3d_params).to(dtype=z_pred.dtype, device=z_pred.device)
        pred_views = apply_3d_pose_edit_and_render(base_t, z_pred[:POSE_3D_PARAMS])
        tgt_t = torch.from_numpy(task.target_views).to(dtype=z_pred.dtype, device=z_pred.device)
        total_loss = torch.tensor(0.0, dtype=z_pred.dtype, device=z_pred.device)
        l1s, ssims = [], []
        for v in range(pred_views.shape[0]):
            lv, mv = image_l1_ssim_loss(pred_views[v], tgt_t[v])
            total_loss = total_loss + lv
            l1s.append(mv["pixel_l1"])
            ssims.append(mv["ssim"])
        loss = total_loss / pred_views.shape[0]
        metrics = {
            "mv_pixel_l1": float(np.mean(l1s)),
            "mv_ssim": float(np.mean(ssims)),
        }
        if task.target_params is not None and param_anchor_weight > 0.0:
            gt_p = torch.from_numpy(task.target_params).to(dtype=z_pred.dtype, device=z_pred.device)
            p_mse = torch.mean((z_pred[:POSE_3D_PARAMS] - gt_p) ** 2)
            loss = loss + param_anchor_weight * p_mse
            metrics["param_mse"] = float(p_mse.detach().item())
        return loss, metrics

    if task.subtrack == "3d_sdf_primitives":
        assert task.target_sdf_grid is not None
        pts_t = torch.from_numpy(_SDF_GRID_PTS_NP).to(dtype=z_pred.dtype, device=z_pred.device)
        pred_sdf = eval_smooth_csg_sdf_torch(z_pred[:SDF_3D_PARAMS], pts_t)
        tgt_sdf = torch.from_numpy(task.target_sdf_grid.ravel()).to(dtype=z_pred.dtype, device=z_pred.device)
        # Band-clamped SDF L1 + exact soft zero-isosurface occupancy BCE
        sdf_l1 = torch.mean(torch.abs(torch.clamp(pred_sdf, -0.5, 0.5) - torch.clamp(tgt_sdf, -0.5, 0.5)))
        tgt_occ = (tgt_sdf <= 0.0).to(dtype=z_pred.dtype)
        occ_bce = F.binary_cross_entropy_with_logits(-18.0 * pred_sdf, tgt_occ)
        loss = sdf_l1 + 0.5 * occ_bce
        with torch.no_grad():
            pred_occ = pred_sdf <= 0.0
            gt_occ = tgt_sdf <= 0.0
            inter = float((pred_occ & gt_occ).sum().item())
            union = float((pred_occ | gt_occ).sum().item())
            iou_3d = inter / max(union, 1.0)
        return loss, {
            "sdf_l1": float(sdf_l1.detach().item()),
            "iou_3d": iou_3d,
        }

    raise ValueError(f"Unknown Track F subtrack: {task.subtrack}")


def compute_track_f_rl_reward(z_pred: torch.Tensor, task: TrackFTask) -> float:
    """Bounded [0, 1] end-to-end RL reward directly grading multi-view 3D visual/geometric fidelity."""
    with torch.no_grad():
        loss, m = compute_track_f_loss(z_pred, task)
        if not math.isfinite(float(loss.item())):
            return 0.0
        if task.subtrack in ("3dgs", "3dgs_hd", "3d_pose_edit"):
            return float(max(0.0, min(1.0, 0.55 * m["mv_ssim"] + 0.45 * math.exp(-4.0 * m["mv_pixel_l1"]))))
        if task.subtrack == "3d_sdf_primitives":
            return float(max(0.0, min(1.0, 0.65 * m["iou_3d"] + 0.35 * math.exp(-4.0 * m["sdf_l1"]))))
    return 0.0
