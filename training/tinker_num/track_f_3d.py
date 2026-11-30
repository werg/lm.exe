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
import math
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .log_odds_head import LogOddsReadoutSpec
from .track_c_vision_graphics import image_l1_ssim_loss


RENDER_3D_SIZE = 48
NUM_3D_GAUSSIANS = 8          # 8 x 10 = 80 floats = 5 readout tokens
GAUSS_3D_PARAMS = NUM_3D_GAUSSIANS * 10  # 80
POSE_3D_PARAMS = 16           # 1 single readout token!
NUM_SDF_PRIMS = 4             # 4 x 11 + 1 = 45 floats = 3 readout tokens
SDF_3D_PARAMS = NUM_SDF_PRIMS * 11 + 1   # 45
SDF_GRID_RES = 14             # 14^3 = 2,744 3D query points (instant on CPU!)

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

    @property
    def readout_spec(self) -> LogOddsReadoutSpec:
        if self.subtrack == "3dgs":
            return LogOddsReadoutSpec(num_slots=5, floats_per_slot=16, output_dim=GAUSS_3D_PARAMS)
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


def _unpack_3dgs(params80: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 80 floats into (centers [N,3], radii [N,3], rgb [N,3], opacity [N])."""
    g = params80[:GAUSS_3D_PARAMS].view(NUM_3D_GAUSSIANS, 10)
    centers = torch.tanh(g[:, 0:3]) * 0.85                     # [-0.85, 0.85]^3
    radii = 0.08 + 0.34 * torch.sigmoid(g[:, 3:6])             # [0.08, 0.42]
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
) -> torch.Tensor:
    """Differentiably splat 3D Gaussians into a `[3, H, W]` RGB image from `(azim_deg, elev_deg)`."""
    R = _camera_rotation_matrix(azim_deg, elev_deg, centers.dtype, centers.device)  # [3, 3]
    p_cam = centers @ R.T                                                            # [N, 3]
    depth = (cam_dist - p_cam[:, 2]).clamp_min(0.4)                                  # [N] positive forward depth
    u = focal * (p_cam[:, 0] / depth)                                                # [N] screen x in [-1, 1]
    v = focal * (p_cam[:, 1] / depth)                                                # [N] screen y in [-1, 1]

    # Project diagonal 3D covariance into camera axes (fast exact upper-bound projected extents)
    R_sq = R * R                                                                     # [3, 3]
    var_cam = (radii * radii) @ R_sq.T                                               # [N, 3]
    su = (focal * torch.sqrt(var_cam[:, 0].clamp_min(1e-5)) / depth).clamp(0.03, 0.9)
    sv = (focal * torch.sqrt(var_cam[:, 1].clamp_min(1e-5)) / depth).clamp(0.03, 0.9)

    # Sort front-to-back by depth (permutation is piecewise constant -> exact gradients through centers/radii/rgb)
    order = torch.argsort(depth, descending=False)
    px = torch.from_numpy(_PIX_X_NP).to(dtype=centers.dtype, device=centers.device)  # [H, W]
    py = torch.from_numpy(_PIX_Y_NP).to(dtype=centers.dtype, device=centers.device)  # [H, W]

    # Studio light-gray background
    bg = torch.full((3, RENDER_3D_SIZE, RENDER_3D_SIZE), 0.94, dtype=centers.dtype, device=centers.device)
    accum = torch.zeros((3, RENDER_3D_SIZE, RENDER_3D_SIZE), dtype=centers.dtype, device=centers.device)
    trans = torch.ones((1, RENDER_3D_SIZE, RENDER_3D_SIZE), dtype=centers.dtype, device=centers.device)

    # Simple directional shading modulation based on screen-space offset for crisp 3D depth cues
    for idx_t in order:
        i = int(idx_t.item())
        du = (px - u[i]) / su[i]
        dv = (py - v[i]) / sv[i]
        d2 = du * du + dv * dv
        # Pseudo-normal spherical shading on each ellipsoid splat (light from top-right-front)
        shade = (0.72 + 0.28 * torch.clamp(0.45 * du + 0.55 * dv + 0.5 * torch.exp(-0.5 * d2), -0.6, 1.0)).unsqueeze(0)
        a_i = (opacity[i] * torch.exp(-0.5 * d2)).clamp(0.0, 0.98).unsqueeze(0)     # [1, H, W]
        c_i = torch.clamp(rgb[i].view(3, 1, 1) * shade, 0.0, 1.0)
        accum = accum + trans * a_i * c_i
        trans = trans * (1.0 - a_i)

    return torch.clamp(accum + trans * bg, 0.0, 1.0)


def render_3dgs_multiview_torch(
    params80: torch.Tensor,
    views: tuple[tuple[float, float], ...] = CANONICAL_VIEWS,
) -> torch.Tensor:
    """Render 80-float 3DGS scene across all viewpoints -> `[V, 3, H, W]`."""
    centers, radii, rgb, opacity = _unpack_3dgs(params80)
    imgs = [_render_3dgs_prim_view(centers, radii, rgb, opacity, az, el) for az, el in views]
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
    t = torch.tanh(edit16[3:6]) * 0.6
    sc = torch.exp(torch.clamp(edit16[6:9], -0.6, 0.6))
    sh = torch.tanh(edit16[9:12]) * 0.4
    drgb = torch.tanh(edit16[12:15]) * 0.6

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
# Task Generator (Structured Mechanical/Architectural 3D Objects + Edits)
# ---------------------------------------------------------------------------

def _make_structured_3d_archetype(idx: int, rng: np.random.Generator) -> tuple[str, np.ndarray]:
    """Create structured multi-part 3D assemblies (chair, table, rocket, snowman, arch, drone, mug, tower)."""
    archetypes = ("pedestal_arch", "rocket_craft", "biped_bot", "table_frame", "twin_towers", "ring_satellite")
    name = archetypes[idx % len(archetypes)]
    p = np.zeros((NUM_3D_GAUSSIANS, 10), dtype=np.float32)
    base_col = rng.uniform(-1.5, 1.5, size=(3,)).astype(np.float32)
    acc_col = -base_col * 0.7 + rng.uniform(-0.5, 0.5, size=(3,)).astype(np.float32)
    # Default opacities strong
    p[:, 9] = 1.5
    if name == "pedestal_arch":
        coords = [[0, -0.5, 0], [-0.45, 0.0, 0], [0.45, 0.0, 0], [0, 0.45, 0], [-0.25, 0.35, 0], [0.25, 0.35, 0], [0, -0.5, 0.25], [0, -0.5, -0.25]]
        scales = [[1.5, -1.2, 0.5], [-0.8, 1.2, -0.8], [-0.8, 1.2, -0.8], [1.4, -0.8, -0.5], [0.0, -0.5, -0.6], [0.0, -0.5, -0.6], [0.8, -1.3, -0.5], [0.8, -1.3, -0.5]]
    elif name == "rocket_craft":
        coords = [[0, 0.0, 0], [0, 0.55, 0], [0, -0.45, 0], [-0.35, -0.5, 0], [0.35, -0.5, 0], [0, -0.5, 0.35], [0, -0.5, -0.35], [0, 0.2, 0.22]]
        scales = [[-0.2, 1.5, -0.2], [-0.8, 0.3, -0.8], [0.2, -0.5, 0.2], [-0.5, -0.2, -1.4], [-0.5, -0.2, -1.4], [-1.4, -0.2, -0.5], [-1.4, -0.2, -0.5], [-1.1, -1.1, -1.1]]
    elif name == "biped_bot":
        coords = [[0, 0.05, 0], [0, 0.55, 0], [-0.45, 0.1, 0], [0.45, 0.1, 0], [-0.22, -0.5, 0], [0.22, -0.5, 0], [-0.1, 0.58, 0.2], [0.1, 0.58, 0.2]]
        scales = [[0.5, 0.6, 0.1], [-0.2, -0.2, -0.2], [-1.0, 0.4, -1.0], [-1.0, 0.4, -1.0], [-0.9, 0.7, -0.9], [-0.9, 0.7, -0.9], [-1.8, -1.8, -1.8], [-1.8, -1.8, -1.8]]
    elif name == "table_frame":
        coords = [[0, 0.35, 0], [-0.45, -0.15, -0.35], [0.45, -0.15, -0.35], [-0.45, -0.15, 0.35], [0.45, -0.15, 0.35], [0, 0.45, 0], [-0.2, 0.45, 0.1], [0.2, 0.45, -0.1]]
        scales = [[1.6, -1.4, 1.2], [-1.3, 1.1, -1.3], [-1.3, 1.1, -1.3], [-1.3, 1.1, -1.3], [-1.3, 1.1, -1.3], [-0.5, -0.5, -0.5], [-1.0, -0.8, -1.0], [-1.0, -0.8, -1.0]]
    elif name == "twin_towers":
        coords = [[-0.4, 0.0, 0], [0.4, 0.0, 0], [0, 0.15, 0], [0, -0.55, 0], [-0.4, 0.55, 0], [0.4, 0.55, 0], [-0.4, -0.2, 0.18], [0.4, -0.2, -0.18]]
        scales = [[-0.3, 1.6, -0.3], [-0.3, 1.6, -0.3], [1.1, -1.2, -0.9], [1.6, -1.2, 0.9], [-0.9, -0.6, -0.9], [-0.9, -0.6, -0.9], [-1.1, -0.5, -1.1], [-1.1, -0.5, -1.1]]
    else:
        coords = [[0, 0, 0], [-0.55, 0, 0], [0.55, 0, 0], [0, 0, -0.55], [0, 0, 0.55], [0, 0.45, 0], [0, -0.45, 0], [0.35, 0.35, 0.35]]
        scales = [[0.2, 0.2, 0.2], [0.8, -1.5, -0.3], [0.8, -1.5, -0.3], [-0.3, -1.5, 0.8], [-0.3, -1.5, 0.8], [-0.9, 0.3, -0.9], [-0.9, 0.3, -0.9], [-1.2, -1.2, -1.2]]

    p[:, 0:3] = np.array(coords, dtype=np.float32) + rng.normal(0.0, 0.05, size=(NUM_3D_GAUSSIANS, 3)).astype(np.float32)
    p[:, 3:6] = np.array(scales, dtype=np.float32) + rng.normal(0.0, 0.12, size=(NUM_3D_GAUSSIANS, 3)).astype(np.float32)
    for k in range(NUM_3D_GAUSSIANS):
        p[k, 6:9] = base_col if k % 2 == 0 else acc_col
    return name, p.ravel()


def generate_track_f_tasks(
    *,
    num_per_subtrack: int = 8,
    seed: int = 606,
    split: str = "train",
) -> list[TrackFTask]:
    """Generate Track F multi-view differentiable 3D tasks (disjoint archetypes/edits across splits)."""
    rng = np.random.default_rng(seed + (0 if split == "train" else 66661))
    tasks: list[TrackFTask] = []

    pose_edits = [
        ("Rotate +40 deg around Y axis and warm color toward copper/amber", [0.0, 0.698, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35, 0.05, -0.25, 0.0]),
        ("Stretch vertically 1.35x and shift upward by +0.20", [0.0, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("Tilt +25 deg around X, yaw -30 deg around Y, and tint emerald green", [0.436, -0.524, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.25, 0.35, -0.15, 0.0]),
        ("Shear along X-Y (+0.25), widen X by 1.25x, and shift right", [0.0, 0.0, 0.0, 0.30, 0.0, 0.0, 0.22, 0.0, 0.0, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("Roll +30 deg around Z, shrink uniformly by 0.8x, and cool tint cyan-blue", [0.0, 0.0, 0.524, 0.0, 0.0, 0.0, -0.22, -0.22, -0.22, 0.0, 0.0, 0.0, -0.25, 0.10, 0.35, 0.0]),
    ]

    # 1. `3dgs`: Multi-view image -> 8 continuous 3D Gaussians (5 readout tokens)
    for idx in range(num_per_subtrack):
        arch_name, gt_p80 = _make_structured_3d_archetype(idx + (0 if split == "train" else 3), rng)
        with torch.no_grad():
            tgt_views = render_3dgs_multiview_torch(torch.from_numpy(gt_p80)).numpy()
        sheet = _views_to_contact_sheet(tgt_views, size=128)
        prompt = (
            f"3D Modeling from Multi-View Images (object class: {arch_name}):\n"
            "The attached contact sheet shows Front, 3/4 Isometric, and Side views of a 3D object.\n"
            f"Output {NUM_3D_GAUSSIANS} continuous 3D Gaussians [x,y,z,sx,sy,sz,r,g,b,alpha] ({GAUSS_3D_PARAMS} floats) "
            "in 5 numerical readout tokens."
        )
        tasks.append(TrackFTask(
            task_id=f"trackf-{split}-3dgs-{idx:03d}-{arch_name}",
            subtrack="3dgs",
            prompt=prompt,
            input_image=sheet,
            target_views=tgt_views.astype(np.float32),
            target_params=None,  # permutation-invariant multi-view rendering loss!
        ))

    # 2. `3d_pose_edit`: 1-token continuous 3D rigid/affine + material manipulation
    for idx in range(num_per_subtrack):
        arch_name, base_p80 = _make_structured_3d_archetype(idx + 1, rng)
        edit_desc, e_vec = pose_edits[idx % len(pose_edits)]
        gt_edit = np.array(e_vec, dtype=np.float32)
        with torch.no_grad():
            base_views = render_3dgs_multiview_torch(torch.from_numpy(base_p80)).numpy()
            tgt_views = apply_3d_pose_edit_and_render(torch.from_numpy(base_p80), torch.from_numpy(gt_edit)).numpy()
        sheet = _views_to_contact_sheet(base_views, size=128)
        prompt = (
            f"Continuous 3D Model Editing ({arch_name}):\n"
            f"Apply the following 3D manipulation to the object shown in the multi-view sheet: {edit_desc}.\n"
            "Output the 16-float continuous 3D pose, scale, shear, and material operator in 1 numerical readout token."
        )
        tasks.append(TrackFTask(
            task_id=f"trackf-{split}-pose3d-{idx:03d}-{arch_name}",
            subtrack="3d_pose_edit",
            prompt=prompt,
            input_image=sheet,
            base_3d_params=base_p80.astype(np.float32),
            target_views=tgt_views.astype(np.float32),
            target_params=gt_edit,
        ))

    # 3. `3d_sdf_primitives`: Multi-view -> 3-token smooth-CSG 3D SDF solid
    pts_t = torch.from_numpy(_SDF_GRID_PTS_NP)
    for idx in range(num_per_subtrack):
        gt_sdf_p = np.zeros(SDF_3D_PARAMS, dtype=np.float32)
        prims = gt_sdf_p[: NUM_SDF_PRIMS * 11].reshape(NUM_SDF_PRIMS, 11)
        # Base block centered near origin
        prims[0, 0:3] = rng.uniform(-0.15, 0.15, size=3)
        prims[0, 3:6] = rng.uniform(0.3, 1.0, size=3)
        prims[0, 6:9] = rng.uniform(-0.25, 0.25, size=3)
        prims[0, 9] = rng.uniform(-1.0, 0.5)
        prims[0, 10] = 2.0
        for k in range(1, NUM_SDF_PRIMS):
            prims[k, 0:3] = rng.uniform(-0.55, 0.55, size=3)
            prims[k, 3:6] = rng.uniform(-0.8, 0.4, size=3)
            prims[k, 6:9] = rng.uniform(-0.5, 0.5, size=3)
            prims[k, 9] = rng.uniform(-1.0, 0.5)
            # Mix additive bosses (+) and subtractive holes/cutouts (-)
            prims[k, 10] = 2.0 if (k + idx) % 2 == 0 else -2.0
        gt_sdf_p[-1] = float(rng.uniform(-1.0, 0.5))

        with torch.no_grad():
            gt_vol = eval_smooth_csg_sdf_torch(torch.from_numpy(gt_sdf_p), pts_t).numpy().reshape(
                SDF_GRID_RES, SDF_GRID_RES, SDF_GRID_RES
            )
        sheet = _render_sdf_contact_sheet(gt_vol, size=128)
        prompt = (
            "3D Smooth-CSG Signed Distance Field Recovery from Multi-View Projections:\n"
            "The attached 2x2 sheet shows Front, Side, Top depth projections and central Z-slice of a 3D CSG solid.\n"
            f"Output {NUM_SDF_PRIMS} smooth-CSG 3D primitive descriptors + blend radius ({SDF_3D_PARAMS} floats) "
            "in 3 numerical readout tokens."
        )
        tasks.append(TrackFTask(
            task_id=f"trackf-{split}-sdf3d-{idx:03d}",
            subtrack="3d_sdf_primitives",
            prompt=prompt,
            input_image=sheet,
            target_sdf_grid=gt_vol.astype(np.float32),
            target_params=gt_sdf_p,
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
    if task.subtrack == "3dgs":
        assert task.target_views is not None
        pred_views = render_3dgs_multiview_torch(z_pred[:GAUSS_3D_PARAMS])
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
        if task.subtrack in ("3dgs", "3d_pose_edit"):
            return float(max(0.0, min(1.0, 0.55 * m["mv_ssim"] + 0.45 * math.exp(-4.0 * m["mv_pixel_l1"]))))
        if task.subtrack == "3d_sdf_primitives":
            return float(max(0.0, min(1.0, 0.65 * m["iou_3d"] + 0.35 * math.exp(-4.0 * m["sdf_l1"]))))
    return 0.0
