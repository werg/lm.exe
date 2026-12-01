#!/usr/bin/env python3
"""Wave 26A: Hairy Blind 3D & Advanced Mesh Processing.

100% real OSS assets, strictly repo-disjoint between train and eval AND strictly
disjoint from Wave 24 / 3DModelBench v1 / Wave 24B eval repos (ZERO cross-wave leakage!):

  - Track 1 (`vision-only-3d-cad`, 40 train / 14 eval):
      Real multi-part 3D CAD / CSG / SDF models from real cloned OSS repos rendered as
      2x2 studio multi-view PNGs (FRONT, ISO, SIDE, TOP) with subtle projected `[-0.8, 0.8]^3`
      axis ticks and calibrated `0.50 u` scale bars. Prompts give ONLY high-level semantic
      intent (ZERO exact coordinates, radii, or DSL calls in text!), forcing visual metrology.
      Train repos: `openscad/openscad`, `SolidCode/SolidPython`, `mrdoob/three.js`,
                   `jscad/OpenJSCAD.org`
      Eval repos : `CadQuery/cadquery`, `BelfrySCAD/BOSL2`, `fogleman/sdf`

  - Track 2 (`blind-trimesh-csg-edit`, 36 train / 14 eval):
      Watertight real OSS meshes modified with compound/hairy `trimesh` + `manifold3d`
      boolean CSG operations (dual orthogonal cross-bores, counterbored stepped recess,
      pedestal + twin boss union, top slot + transverse bore, offset spherical scoop + base
      disc, stepped circular collar + central bore). Prompts show Image 1 (input ISO+FRONT)
      + Image 2 (target edited ISO+FRONT) + ONLY input mesh bounds/extents/centroid — ZERO
      primitive dimensions or translation coordinates in text!
      Train repos: `alecjacobson/common-3d-test-models`, `assimp/assimp`,
                   `libigl/libigl-tutorial-data`
      Eval repos : `KhronosGroup/glTF-Sample-Assets`, `mikedh/trimesh`

  - Track 3 (`hard-mesh-algorithms`, 36 train / 14 eval):
      Real OSS triangle meshes with 5 advanced pure-NumPy/SciPy computational geometry
      algorithms verified against exact numerical & topological invariants:
        1. `laplacian_smooth_pinned(V, F, lam, iterations)`
        2. `area_weighted_normals_and_gaussian_curvature(V, F)` (Gauss-Bonnet verified!)
        3. `ray_mesh_intersect(V, F, origins, dirs)` (vectorized Moller-Trumbore, 16 probe rays)
        4. `extract_sharp_crease_edges(V, F, min_dihedral_deg)`
        5. `connected_components_filter(V, F)`
      Train repos: `alecjacobson/common-3d-test-models`, `assimp/assimp`,
                   `libigl/libigl-tutorial-data`
      Eval repos : `KhronosGroup/glTF-Sample-Assets`, `mikedh/trimesh`

Outputs:
  - `runs/wave26a-hairy-3d/train.jsonl` (112 rows)
  - `runs/wave26a-hairy-3d/eval.jsonl` (42 rows)
  - `runs/wave26a-hairy-3d/audit.json`
  - `runs/wave26a-hairy-3d/assets/{train,eval}/...`
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import heapq
import io
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import manifold3d
import numpy as np
from PIL import Image, ImageDraw
import scipy
import scipy.sparse
import scipy.spatial
import torch
import trimesh

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import wave24_3d_lib as lib  # noqa: E402
import wave24b_native_3d as w24b  # noqa: E402

OUT_DIR = _REPO_ROOT / "runs" / "wave26a-hairy-3d"
TRAIN_JSONL = OUT_DIR / "train.jsonl"
EVAL_JSONL = OUT_DIR / "eval.jsonl"
AUDIT_JSON = OUT_DIR / "audit.json"

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------

VISION_CAD_CSG_SYSTEM_PROMPT = """You are an expert 3D CAD & procedural CSG engineer with precise visual-spatial measurement skills.
Given a 2x2 studio multi-view render (FRONT, ISO, SIDE, TOP) of a normalized 3D solid in right-handed Z-up coordinates with a subtle projected [-0.8, 0.8]^3 reference cube grid (ticks at -0.5, 0.0, +0.5 along X=red, Y=green, Z=blue) and a calibrated 0.50-unit scale bar in each view, measure the geometry directly from the image and write clean, executable Python code defining `def build_model():` using the preloaded CSG/SDF DSL:
Primitives: `box(size)`, `rounded_box(size, r)`, `sphere(r)`, `cylinder(r, h)`, `cone(r1, r2, h)`, `torus(R, r)`, `capsule(a, b, r)`, `octahedron(s)`, `prism(n, r, h)`, `slab(z0, z1)`, `extrude_polygon(pts_2d, h, bevel=0.0)`, `extrude_polyline(pts_2d, width, h, bevel=0.0, closed=False)`, `extrude_circle(cx, cy, r, h, stroke=0.0, bevel=0.0)`, `extrude_rect(cx, cy, w, h2d, rx=0.0, depth=0.3, stroke=0.0, bevel=0.0)`.
Combinators & Transforms: `union(...)`, `difference(base, *cutters)`, `intersection(...)`, `smooth_union(a, b, k)`, `smooth_difference(base, cutter, k)`, `smooth_intersection(a, b, k)`, `shell(s, thickness)`, `round_sdf(s, r)`, `translate(s, (x, y, z))`, `rotate(s, rx, ry, rz)` (degrees), `scale(s, factor_or_vec3)`, `mirror(s, axis)`, `repeat_polar(s, n, axis)`.
Return only valid executable Python code defining `build_model()`."""

VISION_SDF_SYSTEM_PROMPT = """You are an expert graphics & implicit-surface (SDF) programmer with precise visual-spatial measurement skills.
Given a 2x2 studio multi-view render (FRONT, ISO, SIDE, TOP) of an analytic 3D Signed Distance Field in right-handed Z-up coordinates with a subtle projected [-0.8, 0.8]^3 reference cube grid (ticks at -0.5, 0.0, +0.5 along X=red, Y=green, Z=blue) and a calibrated 0.50-unit scale bar in each view, measure the shape proportions directly from the image and write a standalone PyTorch function `def sdf(p):` taking a float32 tensor `p` of shape `(..., 3)` and returning a tensor of shape `(...,)` giving the signed distance (negative inside, zero on surface, positive outside).
Use `import torch` (and `import math` if needed) with standard vectorized tensor ops. Return only valid executable Python code."""

BLIND_CSG_EDIT_SYSTEM_PROMPT = """You are an expert 3D CAD & Computational Solid Geometry engineer using `trimesh` and `manifold3d`.
Given two 1x3 studio renders with subtle [-0.8, 0.8]^3 reference grids and calibrated 0.50-unit scale bars:
- Image 1: input watertight 3D mesh (`ISO` + `FRONT` + `TOP`)
- Image 2: target modified 3D solid (`ISO` + `FRONT` + `TOP`)
along with the input mesh's axis-aligned bounding box and centroid, visually infer all compound boolean modifications shown in Image 2 and write clean Python code implementing:
`def build_cad_assembly(mesh):`
which takes a watertight `trimesh.Trimesh` object `mesh`, builds the needed primitives via `trimesh.creation` (`box`, `cylinder`, `icosphere`) and rigid transforms, executes exact solid boolean operations using `engine="manifold"` (`.difference(..., engine="manifold")`, `.union(..., engine="manifold")`, `.intersection(..., engine="manifold")`), and returns a single watertight `trimesh.Trimesh` solid.
Return only valid executable Python code."""

HARD_MESH_ALGO_SYSTEM_PROMPT = """You are an expert 3D computational geometry & discrete differential geometry engineer.
Given a 1x2 studio render (ISO + FRONT) of a real 3D triangle mesh (vertices `V` of shape `(N, 3)` float32/float64, triangle indices `F` of shape `(M, 3)` int32) and an exact computational geometry algorithm specification, write clean, accurate, vectorized pure-NumPy/SciPy Python code implementing the requested function with its exact signature and return schema.
Allowed imports: `numpy` (`np`), `math`, `scipy` (`scipy.sparse`, `scipy.spatial`), `collections`, `heapq`.
Return only valid executable Python code."""


# ---------------------------------------------------------------------------
# Helpers: Asset Directories, Assistant Format, Visual Reference Grid Overlay
# ---------------------------------------------------------------------------

def _assets_dir(split: str, subdir: str) -> Path:
    target = OUT_DIR / "assets" / split / subdir
    target.mkdir(parents=True, exist_ok=True)
    return target


def _make_assistant_parts(thinking: str, code: str) -> list[dict[str, str]]:
    return [
        {"type": "thinking", "thinking": thinking.strip()},
        {"type": "text", "text": code.strip()},
    ]


def _extract_code(prediction: Any) -> str:
    return w24b._extract_assistant_code(prediction)


def _assert_oss_file(repo: str, rel_file: str) -> str:
    rdir, commit = lib.get_oss_repo_dir(repo)
    full = rdir / rel_file
    if not full.is_file():
        raise FileNotFoundError(f"Real OSS file missing: {repo}:{rel_file} -> {full}")
    return commit


def annotate_view_with_scale_grid(
    img_rgb: np.ndarray,
    *,
    azim_deg: float,
    elev_deg: float,
    dist: float = 3.1,
    fov_deg: float = 38.0,
    box_half: float = 0.8,
) -> np.ndarray:
    """Overlay a subtle projected [-box_half, +box_half]^3 wireframe cube,
    colored X/Y/Z axis ticks at {-0.5, 0.0, +0.5} along the back-bottom edges,
    and a calibrated 0.50-unit scale bar in the bottom-right corner.
    """
    H, W, _ = img_rgb.shape
    base = Image.fromarray(img_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    eye, right, up, forward = lib._camera_basis(azim_deg, elev_deg, dist)
    f_len = 0.5 * W / math.tan(math.radians(fov_deg) * 0.5)

    def proj(pt: np.ndarray) -> tuple[float, float] | None:
        rel = pt.astype(np.float32) - eye
        zc = float(np.dot(rel, forward))
        if zc <= 0.1:
            return None
        xc = float(np.dot(rel, right))
        yc = float(np.dot(rel, up))
        return (W * 0.5 + f_len * xc / zc, H * 0.5 - f_len * yc / zc)

    b = float(box_half)
    corners = [
        np.array([sx * b, sy * b, sz * b], dtype=np.float32)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    # 12 cube edges (differ in exactly 1 bit of index 0..7)
    cube_col = (120, 134, 152, 85)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                p0, p1 = proj(corners[i]), proj(corners[j])
                if p0 is not None and p1 is not None:
                    draw.line([p0, p1], fill=cube_col, width=1)

    # Colored ruler axes on the (-b, -b, -b) reference corner so they frame without cluttering center
    axis_specs = [
        (0, np.array([-b, -b, -b], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32), (210, 50, 50, 190), "X"),
        (1, np.array([-b, -b, -b], dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32), (30, 150, 72, 190), "Y"),
        (2, np.array([-b, -b, -b], dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32), (40, 102, 214, 190), "Z"),
    ]
    perp_dirs = [
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    ]
    for ax_idx, origin, direction, col, lbl in axis_specs:
        p_lo = proj(origin)
        p_hi = proj(origin + 2.0 * b * direction)
        if p_lo is not None and p_hi is not None:
            draw.line([p_lo, p_hi], fill=col, width=2)
            # Tick marks at world coordinates -0.5, 0.0, +0.5 along this axis
            for val in (-0.5, 0.0, 0.5):
                t_pt = origin + (val + b) * direction
                t_a = proj(t_pt - 0.045 * perp_dirs[ax_idx])
                t_b = proj(t_pt + 0.045 * perp_dirs[ax_idx])
                if t_a is not None and t_b is not None:
                    draw.line([t_a, t_b], fill=col, width=2 if val == 0.0 else 1)
            # Axis label near +b end
            lx = min(max(int(p_hi[0]) + 2, 4), W - 14)
            ly = min(max(int(p_hi[1]) - 6, 4), H - 14)
            draw.text((lx, ly), lbl, fill=(col[0], col[1], col[2], 235))

    # Calibrated 0.50-unit scale bar at bottom-right (exact projected length at origin depth `dist`)
    bar_px = max(12, int(round(0.50 * f_len / max(dist, 0.5))))
    bx1 = W - 10
    bx0 = bx1 - bar_px
    by = H - 12
    draw.rectangle([bx0 - 4, by - 13, bx1 + 4, H - 4], fill=(245, 247, 250, 210), outline=(170, 178, 190, 200))
    draw.line([(bx0, by), (bx1, by)], fill=(35, 42, 54, 245), width=2)
    draw.line([(bx0, by - 3), (bx0, by + 3)], fill=(35, 42, 54, 245), width=2)
    draw.line([(bx1, by - 3), (bx1, by + 3)], fill=(35, 42, 54, 245), width=2)
    draw.text((bx0 + max(0, (bar_px - 36) // 2), by - 12), "0.50 u", fill=(35, 42, 54, 245))

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Track 1: `vision-only-3d-cad` (40 Train / 14 Eval)
# ZERO text-spoiled coordinates, radii, or DSL calls!
# ---------------------------------------------------------------------------

def _vision_cad_specs_train() -> list[dict[str, Any]]:
    """40 real OSS multi-part CAD/CSG (32) + analytic SDF (8) models from strictly
    train-only OSS repos: `openscad/openscad`, `SolidCode/SolidPython`,
    `mrdoob/three.js`, `jscad/OpenJSCAD.org`.
    """
    return [
        # --- openscad/openscad (CC0-1.0) CSG (19) ---
        {
            "slug": "openscad_basics_csg_trio",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG.scad",
            "semantic_desc": "A horizontal row of three separate cube-and-sphere boolean solids arranged side by side along the X axis: a union on the left, an intersection in the middle, and a spherical subtraction on the right.",
            "thinking": (
                "Inspecting FRONT, ISO, SIDE, and TOP against the [-0.8, 0.8]^3 reference grid and 0.50-unit scale bar:\n"
                "- Three distinct boolean compositions sit along X centered at x ≈ -0.68, 0.0, and +0.68, all at y=0, z=0.\n"
                "- Each base cube spans roughly 0.43 units per edge (slightly under the 0.50 scale bar) combined with a concentric sphere of radius ~0.29 (protruding past the flat cube faces).\n"
                "- Left part: union(box(0.43), sphere(0.29)); middle part: intersection(box(0.43), sphere(0.29)); right part: difference(box(0.43), sphere(0.29))."
            ),
            "code": (
                "def build_model():\n"
                "    u = translate(union(box(0.43), sphere(0.29)), (-0.68, 0.0, 0.0))\n"
                "    i = intersection(box(0.43), sphere(0.29))\n"
                "    d = translate(difference(box(0.43), sphere(0.29)), (0.68, 0.0, 0.0))\n"
                "    return union(u, i, d)"
            ),
        },
        {
            "slug": "openscad_basics_csg_union",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG-modules.scad",
            "semantic_desc": "A centered symmetric solid formed by merging a cube with a concentric sphere whose dome caps protrude past all six faces.",
            "thinking": (
                "Measuring FRONT and TOP views against the [-0.8, 0.8]^3 cube ticks:\n"
                "- The cubic corners reach roughly +/-0.45 along X, Y, Z, giving a cube side length of 0.90.\n"
                "- Spherical domes protrude past each face to about +/-0.60, indicating a concentric sphere of radius 0.60.\n"
                "- Combining them with union(box(0.90), sphere(0.60)) matches all four silhouettes."
            ),
            "code": "def build_model():\n    return union(box(0.90), sphere(0.60))",
        },
        {
            "slug": "openscad_basics_csg_intersection",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG-modules.scad",
            "semantic_desc": "A centered symmetric solid with six flat circular faces bounded by smooth spherical corner bevels, formed by intersecting a cube and a concentric sphere.",
            "thinking": (
                "From FRONT, SIDE, and TOP views against the +/-0.50 reference ticks:\n"
                "- Flat circular faces lie just outside +/-0.50 at approximately +/-0.525 -> cube side 1.05.\n"
                "- The curved spherical shoulders extend along the diagonals to radius ~0.70.\n"
                "- intersection(box(1.05), sphere(0.70)) reproduces the flat circular facets and spherical corners."
            ),
            "code": "def build_model():\n    return intersection(box(1.05), sphere(0.70))",
        },
        {
            "slug": "openscad_basics_logo",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/logo.scad",
            "semantic_desc": "A centered hollow spherical shell pierced cleanly along all three principal coordinate axes by equal-diameter cylindrical tunnels.",
            "thinking": (
                "Measuring the outer silhouette and bores against the [-0.8, 0.8]^3 ticks:\n"
                "- Outer sphere reaches nearly +/-0.72 along all axes (r ≈ 0.72).\n"
                "- FRONT, SIDE, and TOP each reveal a centered circular through-hole whose diameter is half the sphere diameter (radius ≈ 0.36).\n"
                "- Subtracting three orthogonal cylinders of radius 0.36 and length 1.80 along Z, Y (rx=90), and X (ry=90) yields the exact hollowed sphere."
            ),
            "code": (
                "def build_model():\n"
                "    s = sphere(0.72)\n"
                "    c = cylinder(0.36, 1.80)\n"
                "    return difference(s, c, rotate(c, rx=90), rotate(c, ry=90))"
            ),
        },
        {
            "slug": "openscad_basics_minkowski_tray",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/minkowski.scad",
            "semantic_desc": "An open-top rectangular storage tray with rounded outer corners, a flat rim along the top opening, and thin uniform side walls.",
            "thinking": (
                "Inspecting TOP, FRONT, and SIDE views against the 0.50-unit scale bar:\n"
                "- Outer footprint spans ~1.50 along X (nearly -0.75 to +0.75) and ~1.00 along Y (-0.50 to +0.50), with outer rounding radius ~0.10.\n"
                "- Total height is compact (~0.40 visible after top flat trim from a 0.50 tall rounded box trimmed at z=+0.15).\n"
                "- Subtracting a slightly inset rounded inner cavity shifted upward (+0.06 in Z) and slicing off the upper cap with a top box yields the clean open tray."
            ),
            "code": (
                "def build_model():\n"
                "    outer = rounded_box((1.50, 1.00, 0.50), 0.10)\n"
                "    inner = translate(rounded_box((1.38, 0.88, 0.50), 0.05), (0.0, 0.0, 0.06))\n"
                "    top_cut = translate(box((1.60, 1.10, 0.50)), (0.0, 0.0, 0.40))\n"
                "    return difference(outer, inner, top_cut)"
            ),
        },
        {
            "slug": "openscad_basics_rotate_extrude_ring",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "semantic_desc": "A flat-walled circular ring with a square cross-section lying horizontally in the XY plane.",
            "thinking": (
                "Measuring TOP and FRONT views against the reference grid:\n"
                "- TOP shows concentric circles with outer radius ~0.75 and inner radius ~0.50 (radial wall width = 0.25).\n"
                "- FRONT shows a flat vertical thickness equal to the radial wall width (~0.25).\n"
                "- Construct with difference(cylinder(0.75, 0.25), cylinder(0.50, 0.50))."
            ),
            "code": "def build_model():\n    return difference(cylinder(0.75, 0.25), cylinder(0.50, 0.50))",
        },
        {
            "slug": "openscad_basics_rotate_extrude_spindle",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "semantic_desc": "An axially symmetric turned vertical spindle with a pointed bottom cone, tapered waist, cylindrical core, wide flared upper flange, and pointed top cone.",
            "thinking": (
                "Analyzing FRONT and SIDE silhouettes along Z from -0.70 to +0.70 (five equal vertical bands of height ~0.28 each):\n"
                "- Band 1 (z=-0.56): expands from apex r≈0.02 to r≈0.52.\n"
                "- Band 2 (z=-0.28): tapers inward from r≈0.52 to r≈0.26.\n"
                "- Band 3 (z=0.00): cylindrical waist r≈0.26.\n"
                "- Band 4 (z=+0.28): flares out widely from r≈0.26 to r≈0.78.\n"
                "- Band 5 (z=+0.56): tapers back from r≈0.78 to apex r≈0.02."
            ),
            "code": (
                "def build_model():\n"
                "    s1 = translate(cone(0.02, 0.52, 0.28), (0.0, 0.0, -0.56))\n"
                "    s2 = translate(cone(0.52, 0.26, 0.28), (0.0, 0.0, -0.28))\n"
                "    s3 = cylinder(0.26, 0.28)\n"
                "    s4 = translate(cone(0.26, 0.78, 0.28), (0.0, 0.0, 0.28))\n"
                "    s5 = translate(cone(0.78, 0.02, 0.28), (0.0, 0.0, 0.56))\n"
                "    return union(s1, s2, s3, s4, s5)"
            ),
        },
        {
            "slug": "openscad_basics_rotate_extrude_arc180",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "semantic_desc": "A semicircular arch ring spanning half a circle in the +Y half-plane with a rectangular wall cross-section.",
            "thinking": (
                "Inspecting TOP and ISO views against the +/-0.50 ticks:\n"
                "- Semicircular ring occupying y >= 0, outer radius ~0.75, inner radius ~0.50, height ~0.28.\n"
                "- Build full flat ring via difference(cylinder(0.75, 0.28), cylinder(0.50, 0.50)) and clip to y >= 0 using intersection with a half-space box."
            ),
            "code": (
                "def build_model():\n"
                "    ring = difference(cylinder(0.75, 0.28), cylinder(0.50, 0.50))\n"
                "    return intersection(ring, translate(box((1.8, 1.0, 0.6)), (0.0, 0.5, 0.0)))"
            ),
        },
        {
            "slug": "openscad_old_example001",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example001.scad",
            "semantic_desc": "A large centered sphere perforated along X, Y, and Z by three equal orthogonal cylindrical bores.",
            "thinking": (
                "Measuring the outer spherical profile and bores against the [-0.8, 0.8]^3 grid:\n"
                "- Outer sphere radius extends to ~0.75 along every axis.\n"
                "- Each orthogonal bore has radius ~0.375 (exactly half the sphere radius), leaving thin arched ribs between the openings."
            ),
            "code": (
                "def build_model():\n"
                "    c = cylinder(0.375, 1.88)\n"
                "    return difference(sphere(0.75), c, rotate(c, rx=90), rotate(c, ry=90))"
            ),
        },
        {
            "slug": "openscad_old_example002",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example002.scad",
            "semantic_desc": "A tapered conical sculpture carved by intersecting a cross-bored cube and lower square stem with an upward-tapering frustum.",
            "thinking": (
                "Analyzing FRONT, ISO, SIDE, and TOP:\n"
                "- The exterior follows a conical frustum (bottom radius ~0.57, top radius ~0.14, height ~1.43 centered around z=+0.14).\n"
                "- Internally, it clips a centered cube (~0.86) plus a narrow square lower stem (~0.43x0.43 extending down to -z) with three orthogonal square through-channels of width ~0.29."
            ),
            "code": (
                "def build_model():\n"
                "    base = union(box(0.86), translate(box((0.43, 0.43, 1.43)), (0.0, 0.0, -0.71)))\n"
                "    cuts = union(box((1.6, 0.29, 0.29)), box((0.29, 1.6, 0.29)), box((0.29, 0.29, 1.6)))\n"
                "    taper = translate(cone(0.57, 0.14, 1.43), (0.0, 0.0, 0.14))\n"
                "    return intersection(difference(base, cuts), taper)"
            ),
        },
        {
            "slug": "openscad_old_example003",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example003.scad",
            "semantic_desc": "A cubic hub with six square hollow bosses protruding symmetrically along all six +/-X, +/-Y, +/-Z face directions, perforated by three orthogonal square through-channels.",
            "thinking": (
                "Measuring FRONT, SIDE, and TOP against the +/-0.50 ticks:\n"
                "- Central cube extends from -0.50 to +0.50 (side 1.00).\n"
                "- Three orthogonal protruding bars (cross-section 0.50x0.50, span 1.33) extend past each face by ~0.165.\n"
                "- Three orthogonal centered square tunnels of width ~0.33 bore cleanly through all six bosses."
            ),
            "code": (
                "def build_model():\n"
                "    outer = union(box(1.00), box((1.33, 0.50, 0.50)), box((0.50, 1.33, 0.50)), box((0.50, 0.50, 1.33)))\n"
                "    cuts = union(box((1.7, 0.33, 0.33)), box((0.33, 1.7, 0.33)), box((0.33, 0.33, 1.7)))\n"
                "    return difference(outer, cuts)"
            ),
        },
        {
            "slug": "openscad_old_example004",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example004.scad",
            "semantic_desc": "A cube hollowed by a concentric sphere that breaks open circular windows through all six flat faces, leaving eight corner brackets.",
            "thinking": (
                "From FRONT, ISO, and TOP views:\n"
                "- Outer cube spans just beyond +/-0.50 (~1.05 side length).\n"
                "- A concentric spherical cavity of radius ~0.70 breaks cleanly through every face (0.70 > 0.525) while leaving the eight cubic corners connected."
            ),
            "code": "def build_model():\n    return difference(box(1.05), sphere(0.70))",
        },
        {
            "slug": "openscad_old_example005_pavilion",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example005.scad",
            "semantic_desc": "A circular open-air pavilion featuring a hollowed base basin with a side doorway notch, a ring of six slender vertical columns, and a pointed conical roof.",
            "thinking": (
                "Measuring vertical tiers and circular layout from FRONT, ISO, and TOP:\n"
                "- Base basin centered at z ≈ -0.52: outer radius ~0.56, height ~0.28, hollowed inside (r ≈ 0.44) with a rectangular entrance cutout on +X.\n"
                "- Six slender cylindrical pillars (r ≈ 0.056, height ~1.11) arranged symmetrically via 6-fold polar repeat at ring radius ~0.44.\n"
                "- Pointed conical roof sitting atop the columns at z ≈ +0.64 (base r ≈ 0.67, height ~0.44)."
            ),
            "code": (
                "def build_model():\n"
                "    basin = difference(\n"
                "        translate(cylinder(0.56, 0.28), (0.0, 0.0, -0.52)),\n"
                "        translate(cylinder(0.44, 0.28), (0.0, 0.0, -0.46)),\n"
                "        translate(box(0.28), (0.56, 0.0, -0.46)),\n"
                "    )\n"
                "    pillars = repeat_polar(translate(cylinder(0.056, 1.11), (0.44, 0.0, -0.10)), 6, axis='z')\n"
                "    roof = translate(cone(0.67, 0.01, 0.44), (0.0, 0.0, 0.64))\n"
                "    return union(basin, pillars, roof)"
            ),
        },
        {
            "slug": "openscad_old_example006_die",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example006.scad",
            "semantic_desc": "A classic six-sided gaming die with softly rounded edges and recessed spherical pips arranged in standard opposite-faces-sum-to-seven patterns.",
            "thinking": (
                "Inspecting FRONT (-Y face shows 5 pips), SIDE (+X face shows 3 diagonal pips), TOP (+Z face shows 1 center pip), and ISO:\n"
                "- Outer rounded cube spans ~1.10 per edge with edge rounding r ≈ 0.11.\n"
                "- Recessed spherical dimples (r ≈ 0.085) centered just outside each face at +/-0.56: 1 on +Z, 6 on -Z, 2 on +Y, 5 on -Y, 3 on +X, 4 on -X."
            ),
            "code": (
                "def build_model():\n"
                "    die = rounded_box(1.10, 0.11)\n"
                "    pips = [\n"
                "        (0.0, 0.0, 0.56),\n"
                "        (-0.22, -0.22, -0.56), (-0.22, 0.0, -0.56), (-0.22, 0.22, -0.56),\n"
                "        (0.22, -0.22, -0.56), (0.22, 0.0, -0.56), (0.22, 0.22, -0.56),\n"
                "        (-0.22, 0.56, -0.22), (0.22, 0.56, 0.22),\n"
                "        (0.0, -0.56, 0.0), (-0.24, -0.56, -0.24), (0.24, -0.56, -0.24), (-0.24, -0.56, 0.24), (0.24, -0.56, 0.24),\n"
                "        (0.56, 0.0, 0.0), (0.56, -0.24, -0.24), (0.56, 0.24, 0.24),\n"
                "        (-0.56, -0.24, -0.24), (-0.56, 0.24, -0.24), (-0.56, -0.24, 0.24), (-0.56, 0.24, 0.24),\n"
                "    ]\n"
                "    return difference(die, *[translate(sphere(0.085), pt) for pt in pips])"
            ),
        },
        {
            "slug": "openscad_old_example018_rotated_cubes",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example018.scad",
            "semantic_desc": "A symmetric polyhedral star sculpture formed by merging an axis-aligned central cube with three slightly larger cubes each rotated 45 degrees about a different coordinate axis.",
            "thinking": (
                "From FRONT, SIDE, and TOP silhouettes:\n"
                "- Each orthographic view shows an octagonal-star outline formed by an axis-aligned square (side ~0.76) plus a 45-degree rotated square (side ~0.84).\n"
                "- Unioning box(0.76) with rotate(box(0.84), rx=45), rotate(box(0.84), ry=45), and rotate(box(0.84), rz=45) creates the exact 3D compound."
            ),
            "code": (
                "def build_model():\n"
                "    return union(\n"
                "        box(0.76),\n"
                "        rotate(box(0.84), rx=45),\n"
                "        rotate(box(0.84), ry=45),\n"
                "        rotate(box(0.84), rz=45),\n"
                "    )"
            ),
        },
        {
            "slug": "openscad_old_example019_cone_lookup",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example019.scad",
            "semantic_desc": "A linear row of seven upright tapered frustum cones evenly spaced along the X axis, all resting on a common base plane with varying heights peaking toward the right.",
            "thinking": (
                "Counting and measuring the 7 frustums in FRONT and TOP views against the [-0.8, 0.8]^3 ticks:\n"
                "- Spaced evenly by 0.24 along X from -0.72 to +0.72, all resting on z ≈ -0.40.\n"
                "- Each frustum has base radius ~0.09 and top radius ~0.03.\n"
                "- Reading heights left-to-right against the Z ruler: ~0.24, 0.56, 0.64, 0.62, 0.72, 0.80, 0.22."
            ),
            "code": (
                "def build_model():\n"
                "    specs = [(-0.72, 0.24), (-0.48, 0.56), (-0.24, 0.64), (0.0, 0.62), (0.24, 0.72), (0.48, 0.80), (0.72, 0.22)]\n"
                "    return union(*[translate(cone(0.09, 0.03, h), (x, 0.0, -0.40 + 0.5 * h)) for x, h in specs])"
            ),
        },
        {
            "slug": "openscad_old_example024_menger_l1",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example024.scad",
            "semantic_desc": "A level-1 Menger sponge cube perforated through the center of every face by three mutually orthogonal square tunnels whose width is one-third of the outer cube edge.",
            "thinking": (
                "Measuring FRONT, SIDE, and TOP against the +/-0.50 ticks:\n"
                "- Outer cube extends to +/-0.57 (edge length 1.14).\n"
                "- Centered square opening on every face is exactly 1/3 the edge length (~0.38 wide).\n"
                "- Subtract three orthogonal rectangular bars of cross-section 0.38x0.38 spanning past the cube."
            ),
            "code": (
                "def build_model():\n"
                "    c = box(1.14)\n"
                "    t1 = box((1.60, 0.38, 0.38))\n"
                "    t2 = box((0.38, 1.60, 0.38))\n"
                "    t3 = box((0.38, 0.38, 1.60))\n"
                "    return difference(c, t1, t2, t3)"
            ),
        },
        {
            "slug": "openscad_parametric_candlestand",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Parametric/candleStand.scad",
            "semantic_desc": "A seven-branch circular candelabra stand with a lower torus ring connected by seven radial spokes to a central vertical post, seven hollowed candle cups around the ring, and a top central cup.",
            "thinking": (
                "Counting branches in TOP view and measuring elevations in FRONT view:\n"
                "- 7-fold radial symmetry around Z.\n"
                "- Lower torus ring at z ≈ -0.36 with major radius ~0.56 and tube radius ~0.055, joined to a central post (r ≈ 0.08, h ≈ 1.04) by 7 radial spokes.\n"
                "- 7 hollow cylindrical cups (outer r ≈ 0.11, inner r ≈ 0.07, h ≈ 0.24) sit on the ring at z ≈ -0.22, plus a matching central cup at the top (z ≈ +0.56)."
            ),
            "code": (
                "def build_model():\n"
                "    ring = translate(torus(0.56, 0.055), (0.0, 0.0, -0.36))\n"
                "    stand = cylinder(0.08, 1.04)\n"
                "    cup_o = translate(cylinder(0.11, 0.24), (0.56, 0.0, -0.22))\n"
                "    cup_i = translate(cylinder(0.07, 0.24), (0.56, 0.0, -0.16))\n"
                "    spoke = translate(box((0.56, 0.06, 0.06)), (0.28, 0.0, -0.36))\n"
                "    cups = repeat_polar(difference(cup_o, cup_i), 7, axis='z')\n"
                "    spokes = repeat_polar(spoke, 7, axis='z')\n"
                "    top_cup = difference(translate(cylinder(0.12, 0.24), (0.0, 0.0, 0.56)), translate(cylinder(0.08, 0.22), (0.0, 0.0, 0.62)))\n"
                "    return union(ring, stand, spokes, cups, top_cup)"
            ),
        },
        {
            "slug": "openscad_basics_hull_sailboat",
            "mode": "cad_csg",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/hull.scad",
            "semantic_desc": "A stylized toy sailboat hull aligned along the Y axis with a rounded main deck, a pointed conical bow pointing toward +Y, a thin fin keel underneath, and a tall slender central mast.",
            "thinking": (
                "Inspecting SIDE, FRONT, and TOP views against the reference grid:\n"
                "- Main hull block is a rounded box ~(0.50 wide in X, 0.88 long in Y, 0.24 high in Z) centered around z ≈ -0.24.\n"
                "- Tapered conical bow rotated along +Y (rx=-90) extends forward from y ≈ +0.32 to +0.76.\n"
                "- Thin vertical keel blade (0.06x0.56x0.22) sits underneath at z ≈ -0.44.\n"
                "- Tall slender cylindrical mast (r ≈ 0.04, h ≈ 1.06) rises centrally to z ≈ +0.77."
            ),
            "code": (
                "def build_model():\n"
                "    hull_mid = translate(rounded_box((0.50, 0.88, 0.24), 0.08), (0.0, 0.0, -0.24))\n"
                "    bow = translate(rotate(cone(0.24, 0.03, 0.44), rx=-90), (0.0, 0.54, -0.22))\n"
                "    keel = translate(box((0.06, 0.56, 0.22)), (0.0, 0.0, -0.44))\n"
                "    mast = translate(cylinder(0.04, 1.06), (0.0, 0.0, 0.24))\n"
                "    return union(hull_mid, bow, keel, mast)"
            ),
        },
        # --- SolidCode/SolidPython (LGPL-2.1) CSG (4) ---
        {
            "slug": "solidpython_basic_geometry",
            "mode": "cad_csg",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/basic_geometry.py",
            "semantic_desc": "A symmetric pair of upright hollow cylindrical sleeves mirrored across the YZ plane, each joined on its outer flank to a horizontal rectangular mounting tab.",
            "thinking": (
                "Measuring TOP and FRONT views against the +/-0.50 ticks:\n"
                "- Mirror-symmetric across X=0.\n"
                "- Each hollow cylinder sits at x ≈ +/-0.38 with outer radius ~0.21, inner radius ~0.16, and height ~0.62.\n"
                "- Outer rectangular tab (0.40x0.22x0.14) extends outward centered at x ≈ +/-0.58."
            ),
            "code": (
                "def build_model():\n"
                "    tab = translate(box((0.40, 0.22, 0.14)), (0.58, 0.0, 0.0))\n"
                "    pipe = translate(difference(cylinder(0.21, 0.62), cylinder(0.16, 0.72)), (0.38, 0.0, 0.0))\n"
                "    return mirror(union(tab, pipe), 'x')"
            ),
        },
        {
            "slug": "solidpython_hole_pipe_cross",
            "mode": "cad_csg",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/hole_example.py",
            "semantic_desc": "A four-way cross pipe fitting formed by two intersecting orthogonal hollow cylinders along the X and Z axes with a completely unobstructed internal bore.",
            "thinking": (
                "Inspecting FRONT, SIDE, and TOP views:\n"
                "- Two equal-size pipes intersect at the origin along Z and X (ry=90).\n"
                "- Each pipe spans roughly 1.36 in length (-0.68 to +0.68), outer radius ~0.46, inner hollow bore radius ~0.36.\n"
                "- Union both outer cylinders first, then subtract both inner bores so the interior junction is completely open."
            ),
            "code": (
                "def build_model():\n"
                "    oz = cylinder(0.46, 1.36)\n"
                "    ox = rotate(cylinder(0.46, 1.36), ry=90)\n"
                "    iz = cylinder(0.36, 1.50)\n"
                "    ix = rotate(cylinder(0.36, 1.50), ry=90)\n"
                "    return difference(union(oz, ox), iz, ix)"
            ),
        },
        {
            "slug": "solidpython_scad_steps",
            "mode": "cad_csg",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/scad_to_include.scad",
            "semantic_desc": "A three-step ascending staircase of equal-footprint rectangular columns rising from left to right along the X axis and sharing a flat bottom plane.",
            "thinking": (
                "Reading step widths and heights from FRONT and TOP against the 0.50-unit scale bar:\n"
                "- Three contiguous square columns (each ~0.44x0.44 in XY) at x = -0.44, 0.0, +0.44.\n"
                "- Bottom plane sits at z = -0.54; heights increase linearly in equal steps: 0.36, 0.72, 1.08 (centers at z = -0.36, -0.18, 0.0)."
            ),
            "code": (
                "def build_model():\n"
                "    s1 = translate(box((0.44, 0.44, 0.36)), (-0.44, 0.0, -0.36))\n"
                "    s2 = translate(box((0.44, 0.44, 0.72)), (0.0, 0.0, -0.18))\n"
                "    s3 = translate(box((0.44, 0.44, 1.08)), (0.44, 0.0, 0.0))\n"
                "    return union(s1, s2, s3)"
            ),
        },
        {
            "slug": "solidpython_bom_bolt",
            "mode": "cad_csg",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/bom_scad.py",
            "semantic_desc": "A socket-head cylindrical machine bolt oriented vertically along Z, with a wide cylindrical head featuring a centered hexagonal socket recess on top and a long narrower cylindrical shank extending downward.",
            "thinking": (
                "Measuring FRONT and TOP views against the [-0.8, 0.8]^3 reference grid:\n"
                "- Top cylindrical head spans roughly z = +0.28 to +0.62 (height ~0.34, radius ~0.34) centered at z ≈ +0.45.\n"
                "- TOP view reveals a centered hexagonal socket recess (6-sided prism, r ≈ 0.16) cut into the upper face of the head.\n"
                "- Narrower shank cylinder (r ≈ 0.18, height ~1.00) extends downward below the head centered at z ≈ -0.20."
            ),
            "code": (
                "def build_model():\n"
                "    head = translate(cylinder(0.34, 0.34), (0.0, 0.0, 0.45))\n"
                "    socket = translate(prism(6, 0.16, 0.24), (0.0, 0.0, 0.54))\n"
                "    shank = translate(cylinder(0.18, 1.00), (0.0, 0.0, -0.20))\n"
                "    return union(difference(head, socket), shank)"
            ),
        },
        # --- mrdoob/three.js (MIT) CSG (5) ---
        {
            "slug": "threejs_torus_double_gyro",
            "mode": "cad_csg",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TorusGeometry.js",
            "semantic_desc": "Two identical circular torus rings joined orthogonally at the origin, one lying in the horizontal XY plane and the second standing vertically in the XZ plane.",
            "thinking": (
                "Inspecting FRONT, SIDE, and TOP views against the +/-0.50 ticks:\n"
                "- Major ring radius extends to ~0.60, with tube cross-section radius ~0.13 (outer reach ~0.73).\n"
                "- One torus lies in XY, the second is rotated 90 degrees about X into XZ."
            ),
            "code": "def build_model():\n    return union(torus(0.60, 0.13), rotate(torus(0.60, 0.13), rx=90))",
        },
        {
            "slug": "threejs_lathe_goblet",
            "mode": "cad_csg",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/LatheGeometry.js",
            "semantic_desc": "A revolved wine goblet standing upright along Z with a flat circular base foot, a narrow cylindrical stem, and a hollowed hemispherical cup bowl.",
            "thinking": (
                "Measuring the vertical profile in FRONT and ISO views:\n"
                "- Circular base foot at z ≈ -0.62 (r ≈ 0.46, thickness ~0.10).\n"
                "- Slender stem at z ≈ -0.34 (r ≈ 0.10, height ~0.50).\n"
                "- Hemispherical hollow bowl centered around z ≈ +0.22 (outer r ≈ 0.50, clipped flat at z ≈ +0.42, hollowed inside by sphere r ≈ 0.42 at z ≈ +0.26)."
            ),
            "code": (
                "def build_model():\n"
                "    foot = translate(cylinder(0.46, 0.10), (0.0, 0.0, -0.62))\n"
                "    stem = translate(cylinder(0.10, 0.50), (0.0, 0.0, -0.34))\n"
                "    bowl = difference(intersection(translate(sphere(0.50), (0.0, 0.0, 0.22)), slab(-0.20, 0.42)), translate(sphere(0.42), (0.0, 0.0, 0.26)))\n"
                "    return union(foot, stem, bowl)"
            ),
        },
        {
            "slug": "threejs_extrude_l_profile",
            "mode": "cad_csg",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/ExtrudeGeometry.js",
            "semantic_desc": "A vertical extruded L-angle structural beam with softly beveled edges, whose cross-section forms an equal-leg L shape in the XY plane.",
            "thinking": (
                "Measuring TOP and FRONT views against the +/-0.50 reference ticks:\n"
                "- TOP shows a symmetric L-profile spanning [-0.55, +0.55] in both X and Y with leg thickness ~0.30 (inner corner at (-0.25, -0.25)).\n"
                "- Extrusion height along Z is ~0.90 (-0.45 to +0.45) with a small bevel ~0.04."
            ),
            "code": (
                "def build_model():\n"
                "    pts = [(-0.55, -0.55), (0.55, -0.55), (0.55, -0.25), (-0.25, -0.25), (-0.25, 0.55), (-0.55, 0.55)]\n"
                "    return extrude_polygon(pts, h=0.90, bevel=0.04)"
            ),
        },
        {
            "slug": "threejs_tube_arch_bend",
            "mode": "cad_csg",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TubeGeometry.js",
            "semantic_desc": "A solid inverted U-shaped tubular arch standing in the XZ plane, consisting of a semicircular upper bend smoothly meeting two parallel vertical cylindrical legs.",
            "thinking": (
                "Measuring FRONT and SIDE views against the +/-0.50 ticks:\n"
                "- Vertical legs sit symmetrically at x ≈ +/-0.48 with tube radius ~0.14, extending from z ≈ -0.54 up to z ≈ +0.10 (height ~0.64).\n"
                "- Upper semicircular arch in XZ (rotated torus rx=90, R ≈ 0.48, r ≈ 0.14 centered at z ≈ +0.10, clipped to z >= 0.10) connects the two legs."
            ),
            "code": (
                "def build_model():\n"
                "    arch = intersection(translate(rotate(torus(0.48, 0.14), rx=90), (0.0, 0.0, 0.10)), slab(0.10, 0.90))\n"
                "    legs = mirror(translate(cylinder(0.14, 0.64), (0.48, 0.0, -0.22)), 'x')\n"
                "    return union(arch, legs)"
            ),
        },
        {
            "slug": "threejs_cylinder_hex_prism",
            "mode": "cad_csg",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/CylinderGeometry.js",
            "semantic_desc": "A vertical regular hexagonal prism centered at the origin with a concentric cylindrical through-bore running along Z.",
            "thinking": (
                "Measuring TOP and FRONT views against the reference grid:\n"
                "- TOP shows a regular 6-sided hexagon with circumradius ~0.64 and a centered circular bore of radius ~0.30.\n"
                "- FRONT shows vertical height spanning roughly -0.56 to +0.56 (height ~1.12)."
            ),
            "code": "def build_model():\n    return difference(prism(6, 0.64, 1.12), cylinder(0.30, 1.40))",
        },
        # --- jscad/OpenJSCAD.org (MIT) CSG (4) ---
        {
            "slug": "jscad_hex_bolt",
            "mode": "cad_csg",
            "repo": "jscad/OpenJSCAD.org", "license": "MIT", "file": "packages/examples/core/extrusions/nutsAndBolts.js",
            "semantic_desc": "A hexagonal-head bolt oriented vertically along Z, comprising a wide six-sided hex head on top of a long slender cylindrical shaft.",
            "thinking": (
                "Measuring FRONT and TOP views against the [-0.8, 0.8]^3 cube grid:\n"
                "- Top hexagonal head has circumradius ~0.46 and height ~0.32 centered around z ≈ +0.48.\n"
                "- Cylindrical shaft extends downward from the head (radius ~0.22, height ~1.04 centered at z ≈ -0.16)."
            ),
            "code": (
                "def build_model():\n"
                "    head = translate(prism(6, 0.46, 0.32), (0.0, 0.0, 0.48))\n"
                "    shaft = translate(cylinder(0.22, 1.04), (0.0, 0.0, -0.16))\n"
                "    return union(head, shaft)"
            ),
        },
        {
            "slug": "jscad_hex_nut",
            "mode": "cad_csg",
            "repo": "jscad/OpenJSCAD.org", "license": "MIT", "file": "packages/examples/core/extrusions/nutsAndBolts.js",
            "semantic_desc": "A thick flat hexagonal fastener nut lying in the XY plane with a large centered circular through-hole.",
            "thinking": (
                "Measuring TOP and FRONT views against the 0.50-unit scale bar:\n"
                "- Outer regular hexagon has circumradius ~0.72 and vertical thickness ~0.44.\n"
                "- Concentric circular through-hole has radius ~0.38."
            ),
            "code": "def build_model():\n    return difference(prism(6, 0.72, 0.44), cylinder(0.38, 0.70))",
        },
        {
            "slug": "jscad_offset_cube_sphere_sub",
            "mode": "cad_csg",
            "repo": "jscad/OpenJSCAD.org", "license": "MIT", "file": "packages/examples/core/booleans/basicBooleans.js",
            "semantic_desc": "A centered solid cube with a smooth concave spherical scoop carved asymmetrically out of one upper corner.",
            "thinking": (
                "Measuring FRONT, SIDE, ISO, and TOP views:\n"
                "- Base cube spans roughly -0.56 to +0.56 on all axes (side length ~1.12).\n"
                "- A spherical scoop of radius ~0.62 is subtracted centered near the (+X, -Y, +Z) upper corner at (0.42, -0.42, 0.42)."
            ),
            "code": (
                "def build_model():\n"
                "    return difference(box(1.12), translate(sphere(0.62), (0.42, -0.42, 0.42)))"
            ),
        },
        {
            "slug": "jscad_aligned_tower",
            "mode": "cad_csg",
            "repo": "jscad/OpenJSCAD.org", "license": "MIT", "file": "packages/examples/core/transforms/align.js",
            "semantic_desc": "A vertically aligned three-stage coaxial stack: a wide square base block at the bottom, a cylindrical middle drum, and a pointed cone crowning the top.",
            "thinking": (
                "Reading the three vertical stages from FRONT and TOP against the [-0.8, 0.8]^3 ticks:\n"
                "- Bottom square block: ~1.12x1.12x0.36 centered at z ≈ -0.48.\n"
                "- Middle cylinder: radius ~0.42, height ~0.44 centered at z ≈ -0.08.\n"
                "- Top cone: base radius ~0.34 tapering to a tip, height ~0.52 centered at z ≈ +0.40."
            ),
            "code": (
                "def build_model():\n"
                "    base = translate(box((1.12, 1.12, 0.36)), (0.0, 0.0, -0.48))\n"
                "    mid = translate(cylinder(0.42, 0.44), (0.0, 0.0, -0.08))\n"
                "    top = translate(cone(0.34, 0.01, 0.52), (0.0, 0.0, 0.40))\n"
                "    return union(base, mid, top)"
            ),
        },
        # --- Analytic PyTorch SDF (8 train models from openscad, SolidPython, three.js) ---
        {
            "slug": "openscad_example010_wave_surface_sdf",
            "mode": "sdf_program",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example010.scad",
            "semantic_desc": "A square slab block whose upper face is sculpted into a doubly periodic sinusoidal egg-crate wave surface intersected with a 45-degree rotated copy of the same wave.",
            "thinking": (
                "Inspecting FRONT, ISO, and TOP against the [-0.8, 0.8]^3 cube ticks:\n"
                "- Square footprint spans roughly [-0.70, +0.70] in X and Y, slab half-thickness ~0.36.\n"
                "- Top surface undulates smoothly with amplitude ~0.22 and spatial frequency ~4.5 rad/unit, intersected with its 45-degree Z-rotated wave."
            ),
            "code": (
                "import math\nimport torch\n\n"
                "def sdf(p):\n"
                "    c = math.cos(math.pi / 4.0)\n"
                "    rx = c * p[..., 0] - c * p[..., 1]\n"
                "    ry = c * p[..., 0] + c * p[..., 1]\n"
                "    h1 = 0.22 * torch.sin(4.5 * p[..., 0]) * torch.cos(4.5 * p[..., 1])\n"
                "    h2 = 0.22 * torch.sin(4.5 * rx) * torch.cos(4.5 * ry)\n"
                "    surf = torch.maximum((p[..., 2] - h1) * 0.65, (p[..., 2] - h2) * 0.65)\n"
                "    q = torch.abs(p) - torch.tensor([0.70, 0.70, 0.36])\n"
                "    bound = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    return torch.maximum(surf, bound)"
            ),
        },
        {
            "slug": "openscad_example020_twisted_screw_sdf",
            "mode": "sdf_program",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example020.scad",
            "semantic_desc": "A vertical helically twisted fluted cylinder featuring seven spiral lobes winding continuously along the Z axis.",
            "thinking": (
                "Counting flutes in TOP view and measuring height/radius in FRONT view:\n"
                "- 7 symmetric radial lobes oscillating around mean radius ~0.44 (+/-0.08).\n"
                "- Height spans roughly z in [-0.72, +0.72] with helical twist rate ~1.8 rad per unit Z."
            ),
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    ang = torch.atan2(p[..., 1], p[..., 0]) + 1.8 * p[..., 2]\n"
                "    r_mod = 0.44 + 0.08 * torch.cos(7.0 * ang)\n"
                "    dx = (rad - r_mod) * 0.65\n"
                "    dy = torch.abs(p[..., 2]) - 0.72\n"
                "    return torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0)"
            ),
        },
        {
            "slug": "openscad_example024_menger_l2_sdf",
            "mode": "sdf_program",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example024.scad",
            "semantic_desc": "A level-2 fractal Menger sponge cube with a large central square tunnel and eight surrounding smaller recursive square tunnels on every face.",
            "thinking": (
                "Inspecting FRONT, SIDE, and TOP against the +/-0.50 ticks:\n"
                "- Outer cube spans [-0.60, +0.60] along all three axes.\n"
                "- Level-1 orthogonal cross tunnels remove half-width 0.20 (1/3 of outer span).\n"
                "- Level-2 periodic cross tunnels folded at period 0.40 remove half-width ~0.066 (1/9 of outer span)."
            ),
            "code": (
                "import torch\n\n"
                "def _cross(q, w):\n"
                "    ax = torch.maximum(torch.abs(q[..., 1]) - w, torch.abs(q[..., 2]) - w)\n"
                "    ay = torch.maximum(torch.abs(q[..., 0]) - w, torch.abs(q[..., 2]) - w)\n"
                "    az = torch.maximum(torch.abs(q[..., 0]) - w, torch.abs(q[..., 1]) - w)\n"
                "    return torch.minimum(ax, torch.minimum(ay, az))\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - 0.60\n"
                "    d = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    d = torch.maximum(d, -_cross(p, 0.20))\n"
                "    p2 = torch.remainder(p + 0.20, 0.40) - 0.20\n"
                "    return torch.maximum(d, -_cross(p2, 0.066))"
            ),
        },
        {
            "slug": "solidpython_hole_pipe_cross_sdf",
            "mode": "sdf_program",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/hole_example.py",
            "semantic_desc": "An analytic implicit-surface four-way hollow pipe cross junction formed by two intersecting orthogonal thick-walled cylinders along X and Z.",
            "thinking": (
                "Measuring FRONT, SIDE, and TOP views:\n"
                "- Two orthogonal cylinders along Z and X extending to +/-0.68, outer radius ~0.44, hollowed coaxially by inner bores of radius ~0.34."
            ),
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rz = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    rx = torch.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2 + 1e-12)\n"
                "    oz = torch.maximum(rz - 0.44, torch.abs(p[..., 2]) - 0.68)\n"
                "    ox = torch.maximum(rx - 0.44, torch.abs(p[..., 0]) - 0.68)\n"
                "    return torch.maximum(torch.minimum(oz, ox), -torch.minimum(rz - 0.34, rx - 0.34))"
            ),
        },
        {
            "slug": "threejs_torusknot_wavy_sdf",
            "mode": "sdf_program",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TorusKnotGeometry.js",
            "semantic_desc": "A closed undulating three-lobe wavy torus ring whose radius and vertical height oscillate smoothly three times around the Z axis.",
            "thinking": (
                "Inspecting TOP (3-fold trefoil-like radial modulation) and FRONT (vertical wave):\n"
                "- Mean ring radius ~0.56 with radial amplitude ~0.10*cos(3*theta) and vertical undulation ~0.14*sin(3*theta), tube radius ~0.13."
            ),
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    ang = torch.atan2(p[..., 1], p[..., 0])\n"
                "    R = 0.56 + 0.10 * torch.cos(3.0 * ang)\n"
                "    zm = p[..., 2] - 0.14 * torch.sin(3.0 * ang)\n"
                "    return (torch.sqrt((rad - R) ** 2 + zm * zm + 1e-12) - 0.13) * 0.72"
            ),
        },
        {
            "slug": "threejs_lathe_vase_sdf",
            "mode": "sdf_program",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/LatheGeometry.js",
            "semantic_desc": "A vertically oriented hollowed ornamental vase with a smoothly undulating sinusoidal outer wall profile open at the top.",
            "thinking": (
                "Measuring FRONT and TOP views against the reference cube:\n"
                "- Vertical span z in [-0.66, +0.66], outer radius modulated sinusoidally around ~0.44 (+/-0.14*sin(4.2*z)).\n"
                "- TOP view reveals an open axial cavity of radius ~0.22 reaching down to near the bottom floor (z ≈ -0.52)."
            ),
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    r_z = 0.44 + 0.14 * torch.sin(4.2 * p[..., 2])\n"
                "    outer = torch.maximum((rad - r_z) * 0.72, torch.abs(p[..., 2]) - 0.66)\n"
                "    bore = torch.maximum(rad - 0.22, -(p[..., 2] + 0.52))\n"
                "    return torch.maximum(outer, -bore)"
            ),
        },
        {
            "slug": "threejs_dodecahedron_sdf",
            "mode": "sdf_program",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/DodecahedronGeometry.js",
            "semantic_desc": "A centered regular convex dodecahedron bounded by twelve equal pentagonal faces.",
            "thinking": (
                "Inspecting the pentagonal faces in ISO and FRONT views against the [-0.8, 0.8]^3 reference grid:\n"
                "- Regular dodecahedron with inradius ~0.66 defined as the intersection of 6 symmetric golden-ratio face normal pairs."
            ),
            "code": (
                "import math\nimport torch\n\n"
                "def sdf(p):\n"
                "    phi = (1.0 + math.sqrt(5.0)) * 0.5\n"
                "    inv_l = 1.0 / math.sqrt(1.0 + phi * phi)\n"
                "    ax, ay, az = torch.abs(p[..., 0]), torch.abs(p[..., 1]), torch.abs(p[..., 2])\n"
                "    d1 = (ay + phi * az) * inv_l\n"
                "    d2 = (az + phi * ax) * inv_l\n"
                "    d3 = (ax + phi * ay) * inv_l\n"
                "    return torch.maximum(d1, torch.maximum(d2, d3)) - 0.66"
            ),
        },
        {
            "slug": "threejs_icosahedron_sdf",
            "mode": "sdf_program",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/IcosahedronGeometry.js",
            "semantic_desc": "A centered regular convex icosahedron bounded by twenty equal equilateral triangular faces.",
            "thinking": (
                "Inspecting the triangular faces and 5-fold vertices in ISO, FRONT, and TOP views:\n"
                "- Regular icosahedron with inradius ~0.68 defined by its 10 symmetric face-normal half-space pairs using the golden ratio."
            ),
            "code": (
                "import math\nimport torch\n\n"
                "def sdf(p):\n"
                "    phi = (1.0 + math.sqrt(5.0)) * 0.5\n"
                "    ax, ay, az = torch.abs(p[..., 0]), torch.abs(p[..., 1]), torch.abs(p[..., 2])\n"
                "    d0 = (ax + ay + az) / math.sqrt(3.0)\n"
                "    inv_l = 1.0 / math.sqrt(phi * phi + (1.0 / phi) ** 2)\n"
                "    d1 = (ay / phi + az * phi) * inv_l\n"
                "    d2 = (az / phi + ax * phi) * inv_l\n"
                "    d3 = (ax / phi + ay * phi) * inv_l\n"
                "    return torch.maximum(torch.maximum(d0, d1), torch.maximum(d2, d3)) - 0.68"
            ),
        },
    ]


def _vision_cad_specs_eval() -> list[dict[str, Any]]:
    """14 strictly repo-disjoint real OSS CAD/CSG (10) + analytic SDF (4) models from
    held-out eval repos: `CadQuery/cadquery`, `BelfrySCAD/BOSL2`, `fogleman/sdf`.
    """
    return [
        # --- CadQuery/cadquery (Apache-2.0) CSG (9) ---
        {
            "slug": "cadquery_ex002_bored_block",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex002_Block_With_Bored_Center_Hole.py",
            "semantic_desc": "A flat rectangular mounting plate lying in the XY plane with a single centered circular through-hole.",
            "thinking": (
                "Measuring TOP and FRONT views against the [-0.8, 0.8]^3 grid and 0.50-unit scale bar:\n"
                "- Rectangular footprint spans ~1.45 along X (-0.725 to +0.725) and ~1.09 along Y (-0.545 to +0.545).\n"
                "- Vertical thickness in FRONT/SIDE is ~0.18.\n"
                "- Centered circular through-bore has radius ~0.20."
            ),
            "code": "def build_model():\n    return difference(box((1.45, 1.09, 0.18)), cylinder(0.20, 0.40))",
        },
        {
            "slug": "cadquery_ex003_pillow_block",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex003_Pillow_Block_With_Counterbored_Holes.py",
            "semantic_desc": "A gently rounded rectangular pillow block featuring a central circular through-bore and four symmetrically placed counterbored corner mounting holes.",
            "thinking": (
                "Measuring TOP, ISO, and FRONT against the reference cube:\n"
                "- Outer rounded block is ~1.18 along X, ~1.47 along Y, ~0.22 thick with subtle rounding r ≈ 0.04.\n"
                "- Center circular through-bore has radius ~0.16.\n"
                "- Four corner holes mirrored at (+/-0.46, +/-0.60) have narrow through-shank r ≈ 0.045 and wider top counterbore r ≈ 0.085."
            ),
            "code": (
                "def build_model():\n"
                "    blk = rounded_box((1.18, 1.47, 0.22), 0.04)\n"
                "    center_h = cylinder(0.16, 0.45)\n"
                "    cb = union(\n"
                "        translate(cylinder(0.045, 0.45), (0.46, 0.60, 0.0)),\n"
                "        translate(cylinder(0.085, 0.12), (0.46, 0.60, 0.08)),\n"
                "    )\n"
                "    return difference(blk, center_h, mirror(mirror(cb, 'x'), 'y'))"
            ),
        },
        {
            "slug": "cadquery_ex004_cyl_plate_rect_hole",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex004_Extruded_Cylindrical_Plate.py",
            "semantic_desc": "A circular cylindrical flange disc lying horizontally with a centered rectangular keyway slot punched completely through it.",
            "thinking": (
                "Inspecting TOP and FRONT views:\n"
                "- Circular disc reaches radius ~0.77 in XY with flat thickness ~0.20 along Z.\n"
                "- Centered rectangular through-cutout measures ~0.20 along X by ~0.29 along Y."
            ),
            "code": "def build_model():\n    return difference(cylinder(0.77, 0.20), box((0.20, 0.29, 0.45)))",
        },
        {
            "slug": "cadquery_ex007_polar_point_list",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex007_Using_Point_Lists.py",
            "semantic_desc": "A thin circular mounting disc perforated by four equal circular bolt holes arranged symmetrically on the X and Y axes near its perimeter.",
            "thinking": (
                "Measuring TOP and FRONT views against the +/-0.50 ticks:\n"
                "- Outer circular plate has radius ~0.76 and thickness ~0.14.\n"
                "- Four polar circular holes (radius ~0.10) sit on the +/-X and +/-Y axes just outside 0.50 at bolt-circle radius ~0.57."
            ),
            "code": (
                "def build_model():\n"
                "    plate = cylinder(0.76, 0.14)\n"
                "    holes = repeat_polar(translate(cylinder(0.10, 0.40), (0.57, 0.0, 0.0)), 4, axis='z')\n"
                "    return difference(plate, holes)"
            ),
        },
        {
            "slug": "cadquery_ex008_hex_holes_plate",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex008_Polygon_Creation.py",
            "semantic_desc": "A flat rectangular plate elongated along Y with two identical hexagonal through-cutouts spaced symmetrically along the Y centerline.",
            "thinking": (
                "Inspecting TOP and FRONT views against the reference grid:\n"
                "- Plate measures ~1.05 along X, ~1.40 along Y, and ~0.16 thick.\n"
                "- Two regular 6-sided hexagonal prism holes (circumradius ~0.19) are positioned at (0, +0.32) and (0, -0.32)."
            ),
            "code": (
                "def build_model():\n"
                "    plate = box((1.05, 1.40, 0.16))\n"
                "    h1 = translate(prism(6, 0.19, 0.40), (0.0, 0.32, 0.0))\n"
                "    h2 = translate(prism(6, 0.19, 0.40), (0.0, -0.32, 0.0))\n"
                "    return difference(plate, h1, h2)"
            ),
        },
        {
            "slug": "cadquery_ex011_mirrored_u_channel",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex011_Mirroring_Symmetric_Geometry.py",
            "semantic_desc": "A symmetric extruded U-channel bracket with a flat horizontal web along the back and two short forward-pointing side flanges.",
            "thinking": (
                "Measuring TOP and FRONT views:\n"
                "- Symmetric U-profile spans [-0.72, +0.72] in X and [-0.22, +0.22] in Y.\n"
                "- Side flanges are ~0.18 wide (inner recess from x=-0.54 to +0.54 for y in [0.0, 0.22]).\n"
                "- Extruded along Z with height ~0.32 and slight bevel ~0.015."
            ),
            "code": (
                "def build_model():\n"
                "    pts = [(-0.72, -0.22), (0.72, -0.22), (0.72, 0.22), (0.54, 0.22), (0.54, 0.0), (-0.54, 0.0), (-0.54, 0.22), (-0.72, 0.22)]\n"
                "    return extrude_polygon(pts, h=0.32, bevel=0.015)"
            ),
        },
        {
            "slug": "cadquery_ex014_offset_workplane_disc",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex014_Offset_Workplanes.py",
            "semantic_desc": "A two-part disconnected assembly consisting of a horizontal rectangular plate on the +X side paired with a vertically oriented circular disc offset across a small gap on the -X side.",
            "thinking": (
                "Measuring FRONT, SIDE, and TOP views against the +/-0.50 ticks:\n"
                "- Right-side horizontal block (0.84x0.56x0.16) centered at x ≈ +0.22.\n"
                "- Left-side circular disc (radius ~0.32, thickness ~0.16) rotated 90 deg about Y so its axis lies along X, centered at x ≈ -0.54."
            ),
            "code": (
                "def build_model():\n"
                "    blk = translate(box((0.84, 0.56, 0.16)), (0.22, 0.0, 0.0))\n"
                "    disc = translate(rotate(cylinder(0.32, 0.16), ry=90), (-0.54, 0.0, 0.0))\n"
                "    return union(blk, disc)"
            ),
        },
        {
            "slug": "cadquery_ex017_shelled_open_cube",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex017_Shelling_to_Create_Thin_Features.py",
            "semantic_desc": "A thin-walled hollow cubic enclosure open completely on the top (+Z) face with uniform side and bottom walls.",
            "thinking": (
                "Inspecting ISO, TOP, and FRONT views:\n"
                "- Outer cube spans roughly -0.54 to +0.54 on all axes (side 1.08).\n"
                "- Uniform thin walls (~0.08) created by subtracting an interior box (0.92x0.92x1.08) shifted +0.10 along Z to break cleanly out the top."
            ),
            "code": (
                "def build_model():\n"
                "    return difference(box(1.08), translate(box((0.92, 0.92, 1.08)), (0.0, 0.0, 0.10)))"
            ),
        },
        {
            "slug": "cadquery_ex100_lego_brick_2x2",
            "mode": "cad_csg",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex100_Lego_Brick.py",
            "semantic_desc": "A square 2x2 interlocking toy brick with a hollowed underside cavity and four evenly spaced cylindrical studs protruding from its top face.",
            "thinking": (
                "Measuring TOP, FRONT, and ISO against the reference cube ticks:\n"
                "- Main rectangular shell measures ~1.12x1.12 in XY and ~0.64 in height, hollowed from underneath by a 0.92x0.92x0.56 cavity shifted down (-0.10 in Z).\n"
                "- Four cylindrical studs (r ≈ 0.17, height ~0.14) sit symmetrically at (+/-0.28, +/-0.28, +0.39)."
            ),
            "code": (
                "def build_model():\n"
                "    outer = box((1.12, 1.12, 0.64))\n"
                "    cav = translate(box((0.92, 0.92, 0.56)), (0.0, 0.0, -0.10))\n"
                "    stud = translate(cylinder(0.17, 0.14), (0.28, 0.28, 0.39))\n"
                "    return union(difference(outer, cav), mirror(mirror(stud, 'x'), 'y'))"
            ),
        },
        # --- BelfrySCAD/BOSL2 (BSD-2-Clause) CSG (1) ---
        {
            "slug": "bosl2_attachments_tower",
            "mode": "cad_csg",
            "repo": "BelfrySCAD/BOSL2", "license": "BSD-2-Clause", "file": "examples/attachments.scad",
            "semantic_desc": "A multi-tier vertical tower assembly standing on a rounded rectangular pedestal, rising through a tapered conical waist with four radial side nozzles, a narrow cylindrical neck, and a flared conical cap.",
            "thinking": (
                "Measuring all five structural components across FRONT, SIDE, ISO, and TOP:\n"
                "- Rounded base block (0.66x0.44x0.44, r ≈ 0.05) centered at z ≈ -0.46.\n"
                "- Tapered mid frustum (r1 ≈ 0.28, r2 ≈ 0.14, h ≈ 0.50) centered at z = 0.\n"
                "- Four radial outward-tapering nozzles (cone r1 ≈ 0.08, r2 ≈ 0.03, h ≈ 0.26, rotated ry=90, placed at radius 0.30, 4-fold polar repeat).\n"
                "- Cylindrical neck (r ≈ 0.12, h ≈ 0.30 at z ≈ +0.38) topped by a flared cap frustum (r1 ≈ 0.28, r2 ≈ 0.17, h ≈ 0.14 at z ≈ +0.58)."
            ),
            "code": (
                "def build_model():\n"
                "    base = translate(rounded_box((0.66, 0.44, 0.44), 0.05), (0.0, 0.0, -0.46))\n"
                "    mid = cone(0.28, 0.14, 0.50)\n"
                "    neck = translate(cylinder(0.12, 0.30), (0.0, 0.0, 0.38))\n"
                "    cap = translate(cone(0.28, 0.17, 0.14), (0.0, 0.0, 0.58))\n"
                "    noz = translate(rotate(cone(0.08, 0.03, 0.26), ry=90), (0.30, 0.0, 0.0))\n"
                "    nozs = repeat_polar(noz, 4, axis='z')\n"
                "    return union(base, mid, neck, cap, nozs)"
            ),
        },
        # --- fogleman/sdf (MIT) Analytic SDF (4) ---
        {
            "slug": "fogleman_example_csg",
            "mode": "sdf_program",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/example.py",
            "semantic_desc": "A classic boolean showcase solid formed by intersecting a sphere with a cube and then boring three equal orthogonal cylindrical tunnels completely through the center along X, Y, and Z.",
            "thinking": (
                "Measuring FRONT, ISO, SIDE, and TOP views against the [-0.8, 0.8]^3 ticks:\n"
                "- Flat outer faces lie at +/-0.57 (cube half-extent 0.57), rounded smoothly by spherical corners of radius ~0.76.\n"
                "- Three orthogonal cylindrical bores of radius ~0.38 cut cleanly through the center of all six faces."
            ),
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    ds = torch.linalg.norm(p, dim=-1) - 0.76\n"
                "    q = torch.abs(p) - torch.tensor([0.57, 0.57, 0.57])\n"
                "    db = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    f = torch.maximum(ds, db)\n"
                "    cz = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - 0.38\n"
                "    cx = torch.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2 + 1e-12) - 0.38\n"
                "    cy = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-12) - 0.38\n"
                "    return torch.maximum(f, -torch.minimum(torch.minimum(cz, cx), cy))"
            ),
        },
        {
            "slug": "fogleman_pawn",
            "mode": "sdf_program",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/pawn.py",
            "semantic_desc": "An axially symmetric chess pawn smoothly blended from a circular base disc, a curved tapering waist, a rounded torus collar ring, and a spherical top head.",
            "thinking": (
                "Measuring the vertical profile in FRONT and SIDE views from z ≈ -0.74 to +0.80:\n"
                "- Base cylinder at z ≈ -0.62 (r ≈ 0.44, half-h ~0.12).\n"
                "- Concave quadratically tapered stem rising from r ≈ 0.36 to r ≈ 0.12 over z in [-0.50, +0.34].\n"
                "- Toroidal collar ring at z ≈ +0.36 (R ≈ 0.20, r ≈ 0.06) topped by a spherical head (r ≈ 0.22 at z ≈ +0.58), all joined with smooth-min blending (k ≈ 0.04)."
            ),
            "code": (
                "import torch\n\n"
                "def _smin(a, b, k=0.04):\n"
                "    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)\n"
                "    return b * (1.0 - h) + a * h - k * h * (1.0 - h)\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    base = torch.maximum(rad - 0.44, torch.abs(p[..., 2] + 0.62) - 0.12)\n"
                "    t = torch.clamp((p[..., 2] + 0.50) / 0.84, 0.0, 1.0)\n"
                "    r_body = 0.36 * (1.0 - t) ** 2 + 0.12 * (1.0 - (1.0 - t) ** 2)\n"
                "    body = torch.maximum((rad - r_body) * 0.85, torch.abs(p[..., 2] + 0.08) - 0.42)\n"
                "    collar = torch.sqrt((rad - 0.20) ** 2 + (p[..., 2] - 0.36) ** 2 + 1e-12) - 0.06\n"
                "    head = torch.linalg.norm(p - torch.tensor([0.0, 0.0, 0.58]), dim=-1) - 0.22\n"
                "    return _smin(_smin(_smin(base, body), collar), head)"
            ),
        },
        {
            "slug": "fogleman_gearlike",
            "mode": "sdf_program",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/gearlike.py",
            "semantic_desc": "A flat gear-like spherical wheel disc with a large central circular bore and sixteen semicircular tooth notches cut evenly around its rounded outer rim.",
            "thinking": (
                "Counting perimeter notches in TOP view and measuring thickness in FRONT view:\n"
                "- Flattened spherical disc: outer radius ~0.80, clipped flat at z = +/-0.20.\n"
                "- Central bore radius ~0.40.\n"
                "- 16 evenly spaced semicircular perimeter notches (r ≈ 0.10 centered on radius 0.80) folded with angular sector 2*pi/16."
            ),
            "code": (
                "import math\nimport torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    ang = torch.atan2(p[..., 1], p[..., 0])\n"
                "    body = torch.maximum(torch.linalg.norm(p, dim=-1) - 0.80, torch.abs(p[..., 2]) - 0.20)\n"
                "    bore = rad - 0.40\n"
                "    sec = 2.0 * math.pi / 16.0\n"
                "    aw = torch.remainder(ang + 0.5 * sec, sec) - 0.5 * sec\n"
                "    nx, ny = rad * torch.cos(aw) - 0.80, rad * torch.sin(aw)\n"
                "    notches = torch.sqrt(nx * nx + ny * ny + 1e-12) - 0.10\n"
                "    return torch.maximum(body, -torch.minimum(bore, notches))"
            ),
        },
        {
            "slug": "fogleman_d3_wireframe_box",
            "mode": "sdf_program",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "semantic_desc": "A hollow rectangular cage wireframe frame consisting solely of twelve square-section beams tracing the outer edges of a rectangular prism.",
            "thinking": (
                "Measuring outer box frame extents and strut thickness in FRONT, SIDE, and TOP:\n"
                "- Rectangular outer half-extents: ~0.60 along X, ~0.50 along Y, ~0.45 along Z.\n"
                "- Uniform square frame strut thickness ~0.14 along all twelve edges via exact box-frame SDF."
            ),
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    b = torch.tensor([0.60, 0.50, 0.45])\n"
                "    e = 0.14\n"
                "    pa = torch.abs(p) - b\n"
                "    q = torch.abs(pa + e) - e\n"
                "    d1 = torch.linalg.norm(torch.clamp(torch.stack([pa[..., 0], q[..., 1], q[..., 2]], dim=-1), min=0.0), dim=-1) + torch.clamp(torch.maximum(pa[..., 0], torch.maximum(q[..., 1], q[..., 2])), max=0.0)\n"
                "    d2 = torch.linalg.norm(torch.clamp(torch.stack([q[..., 0], pa[..., 1], q[..., 2]], dim=-1), min=0.0), dim=-1) + torch.clamp(torch.maximum(q[..., 0], torch.maximum(pa[..., 1], q[..., 2])), max=0.0)\n"
                "    d3 = torch.linalg.norm(torch.clamp(torch.stack([q[..., 0], q[..., 1], pa[..., 2]], dim=-1), min=0.0), dim=-1) + torch.clamp(torch.maximum(q[..., 0], torch.maximum(q[..., 1], pa[..., 2])), max=0.0)\n"
                "    return torch.minimum(d1, torch.minimum(d2, d3))"
            ),
        },
    ]


def build_track1_vision_only_cad(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 1 (`vision-only-3d-cad`): 40 Train + 14 Eval strictly blind vision-only CAD/SDF rows."""
    cad_color = (0.33, 0.55, 0.78)
    sdf_color = (0.36, 0.62, 0.58)
    eval_views_spec = [
        ["front", 0.0, 8.0, 3.1],
        ["iso", 42.0, 26.0, 3.1],
        ["side", 90.0, 10.0, 3.1],
        ["top", 25.0, 72.0, 3.1],
        ["novel_rear_iso", -138.0, 30.0, 3.1],
    ]

    def _build_split(split: str, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_dir = _assets_dir(split, "vision_cad")

        def _make_one(spec: dict[str, Any]) -> dict[str, Any]:
            commit = _assert_oss_file(spec["repo"], spec["file"])
            sdf_fn = lib.eval_csg_sdf(spec["code"])
            is_sdf = spec["mode"] == "sdf_program"
            color = sdf_color if is_sdf else cad_color

            raw_views = lib.render_sdf_multiview(sdf_fn, lib.CANONICAL_VIEWS, size=256, base_color=color)
            annotated_views: dict[str, np.ndarray] = {}
            for name, az, el, dist in lib.CANONICAL_VIEWS:
                annotated_views[name] = annotate_view_with_scale_grid(
                    raw_views[name], azim_deg=az, elev_deg=el, dist=dist
                )
            sheet = lib.make_multiview_sheet(annotated_views, ["front", "iso", "side", "top"], grid=(2, 2))
            img_path = out_dir / f"{spec['slug']}.png"
            sheet.save(img_path, optimize=True)
            rel_img = lib.repo_rel(img_path)

            if is_sdf:
                sys_prompt = VISION_SDF_SYSTEM_PROMPT
                user_text = (
                    f"Reconstruct the 3D solid shown in this 2x2 studio multi-view render (FRONT, ISO, SIDE, TOP) "
                    f"as a standalone vectorized PyTorch signed distance function `def sdf(p):`.\n"
                    f"High-level description: {spec['semantic_desc']}\n\n"
                    f"Measure all dimensions, symmetry, proportions, and feature placements directly from the four views "
                    f"using the projected `[-0.8, 0.8]^3` reference cube ticks and the `0.50 u` scale bar. "
                    f"Return only executable Python code defining `sdf(p)`."
                )
                v_kind = "sdf_program_multiview"
                task_type = "vision_only_sdf_program"
            else:
                sys_prompt = VISION_CAD_CSG_SYSTEM_PROMPT
                user_text = (
                    f"Reconstruct the 3D solid shown in this 2x2 studio multi-view render (FRONT, ISO, SIDE, TOP) "
                    f"in the preloaded CSG/SDF DSL by implementing `def build_model():`.\n"
                    f"High-level description: {spec['semantic_desc']}\n\n"
                    f"Measure all dimensions, symmetry, feature counts, and offsets directly from the four views "
                    f"using the projected `[-0.8, 0.8]^3` reference cube ticks and the `0.50 u` scale bar. "
                    f"Return only executable Python code defining `build_model()`."
                )
                v_kind = "cad_csg_multiview"
                task_type = "vision_only_cad_csg"

            verifier: dict[str, Any] = {
                "kind": v_kind,
                "gt_code": spec["code"],
                "eval_views": eval_views_spec,
                "novel_view_name": "novel_rear_iso",
                "render_size": 192,
                "base_color": list(color),
                "min_ssim": 0.85,
                "min_novel_ssim": 0.82,
                "min_iou": 0.78,
                "min_occ_iou": 0.72,
            }
            if is_sdf:
                verifier["max_chamfer"] = 0.08

            return lib.make_3d_row(
                row_id=f"w26a_vcad_{split}_{spec['slug']}",
                split=split,
                family="vision-only-3d-cad",
                track="vision-only-3d-cad",
                task_type=task_type,
                oss_repo=spec["repo"],
                oss_license=spec["license"],
                oss_file=spec["file"],
                oss_commit=commit,
                image_paths=[rel_img],
                system_prompt=sys_prompt,
                user_text=user_text,
                assistant_text=_make_assistant_parts(spec["thinking"], spec["code"]),  # type: ignore[arg-type]
                verifier=verifier,
                meta={"slug": spec["slug"], "mode": spec["mode"], "blind_vision_only": True},
            )

        rows = lib.run_parallel(_make_one, specs, max_workers=max_workers)
        return self_verify_wave26a_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", _vision_cad_specs_train())
    eval_rows = _build_split("eval", _vision_cad_specs_eval())
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Track 2: `blind-trimesh-csg-edit` (36 Train / 14 Eval)
# Compound/hairy boolean CSG edits with ZERO numeric/coordinate giveaways!
# ---------------------------------------------------------------------------

def _compound_boolean_recipe(mesh: trimesh.Trimesh, op_kind: str, variant_idx: int) -> dict[str, Any]:
    bmin, bmax = mesh.bounds
    ext = bmax - bmin
    mid = 0.5 * (bmin + bmax)
    mx, my, mz = [float(x) for x in mid]
    cx, cy, cz = [float(x) for x in mesh.centroid]

    if op_kind == "dual_ortho_cross_bores":
        rz = round(float(max(min(ext[0], ext[1]) * (0.20 + 0.02 * (variant_idx % 2)), 0.12)), 4)
        rx = round(float(max(min(ext[1], ext[2]) * (0.19 + 0.02 * (variant_idx % 2)), 0.12)), 4)
        hz = round(float(ext[2] * 1.45), 4)
        hx = round(float(ext[0] * 1.45), 4)
        code = (
            "import math\nimport trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    bore_z = trimesh.creation.cylinder(radius={rz}, height={hz}, sections=32)\n"
            f"    bore_z.apply_translation([{mx:.4f}, {my:.4f}, {mz:.4f}])\n"
            f"    bore_x = trimesh.creation.cylinder(radius={rx}, height={hx}, sections=32)\n"
            "    bore_x.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))\n"
            f"    bore_x.apply_translation([{mx:.4f}, {my:.4f}, {mz:.4f}])\n"
            "    out = mesh.difference(bore_z, engine='manifold')\n"
            "    return out.difference(bore_x, engine='manifold')\n"
        )
        thinking = (
            f"Comparing Image 1 (input) vs Image 2 (target) with input bounds min={np.round(bmin, 4).tolist()}, "
            f"max={np.round(bmax, 4).tolist()} (midpoint {[round(mx,4), round(my,4), round(mz,4)]}):\n"
            f"Image 2 shows two intersecting orthogonal cylindrical through-bores piercing the mesh center: "
            f"one vertical bore along Z (radius ~{rz}, height {hz}) and a second horizontal bore along X "
            f"(radius ~{rx}, length {hx}, rotated 90 deg about Y). Subtract both sequentially via `engine='manifold'`."
        )
        return {"op_id": op_kind, "code": code, "thinking": thinking, "secret_nums": [str(rz), str(rx), str(hz), str(hx)]}

    if op_kind == "counterbored_stepped_recess":
        r_inner = round(float(max(min(ext[0], ext[1]) * 0.18, 0.11)), 4)
        r_outer = round(float(max(min(ext[0], ext[1]) * (0.33 + 0.03 * (variant_idx % 2)), 0.21)), 4)
        h_thru = round(float(ext[2] * 1.45), 4)
        h_cb = round(float(ext[2] * 0.45), 4)
        z_cb = round(float(bmax[2] - 0.10 * ext[2]), 4)
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    thru = trimesh.creation.cylinder(radius={r_inner}, height={h_thru}, sections=32)\n"
            f"    thru.apply_translation([{mx:.4f}, {my:.4f}, {mz:.4f}])\n"
            f"    cb = trimesh.creation.cylinder(radius={r_outer}, height={h_cb}, sections=32)\n"
            f"    cb.apply_translation([{mx:.4f}, {my:.4f}, {z_cb}])\n"
            "    out = mesh.difference(thru, engine='manifold')\n"
            "    return out.difference(cb, engine='manifold')\n"
        )
        thinking = (
            f"Comparing Image 1 and Image 2 relative to the input bounding box (extents={np.round(ext, 4).tolist()}):\n"
            f"Image 2 shows a coaxial two-stage stepped counterbored socket cut down from the top (+Z) face: "
            f"a narrow full-depth vertical bore (radius ~{r_inner}, height {h_thru}) plus a wider shallow upper counterbore "
            f"(radius ~{r_outer}, height {h_cb}) centered at Z={z_cb}. Subtract both via `engine='manifold'`."
        )
        return {"op_id": op_kind, "code": code, "thinking": thinking, "secret_nums": [str(r_inner), str(r_outer), str(h_cb), str(z_cb)]}

    if op_kind == "pedestal_twin_boss_union":
        px = round(float(ext[0] * 1.28), 4)
        py = round(float(ext[1] * 1.05), 4)
        pz = 0.14
        z_plate = round(float(bmin[2] + 0.02), 4)
        boss_r = round(float(min(ext[0], ext[1]) * 0.18), 4)
        boss_h = round(float(ext[2] * 0.46), 4)
        boss_x = round(float(ext[0] * 0.48), 4)
        boss_z = round(float(z_plate + 0.5 * boss_h), 4)
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    plate = trimesh.creation.box(extents=[{px}, {py}, {pz}])\n"
            f"    plate.apply_translation([{mx:.4f}, {my:.4f}, {z_plate}])\n"
            "    ped = plate\n"
            f"    for sx in (-1.0, 1.0):\n"
            f"        boss = trimesh.creation.cylinder(radius={boss_r}, height={boss_h}, sections=28)\n"
            f"        boss.apply_translation([{mx:.4f} + sx * {boss_x}, {my:.4f}, {boss_z}])\n"
            "        ped = ped.union(boss, engine='manifold')\n"
            "    return mesh.union(ped, engine='manifold')\n"
        )
        thinking = (
            f"Comparing Image 1 and Image 2 against the reference grid and input bounds:\n"
            f"Image 2 welds a rectangular mounting base plate ([{px}, {py}, {pz}] at Z={z_plate}) beneath the part "
            f"and adds two symmetric upright cylindrical mounting bosses (r ~{boss_r}, h ~{boss_h}) flanking the left and right "
            f"at X={mx:.4f} +/- {boss_x}, Z={boss_z}. Union the base, both bosses, and `mesh` with `engine='manifold'`."
        )
        return {"op_id": op_kind, "code": code, "thinking": thinking, "secret_nums": [str(px), str(py), str(boss_r), str(boss_h), str(boss_x)]}

    if op_kind == "top_slot_and_y_bore":
        slot_x = round(float(ext[0] * 1.35), 4)
        slot_y = round(float(ext[1] * 0.28), 4)
        slot_z = round(float(ext[2] * 0.42), 4)
        tz_slot = round(float(bmax[2] - 0.11 * ext[2]), 4)
        by_r = round(float(min(ext[0], ext[2]) * 0.17), 4)
        by_h = round(float(ext[1] * 1.45), 4)
        bz = round(float(mz - 0.12 * ext[2]), 4)
        code = (
            "import math\nimport trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    slot = trimesh.creation.box(extents=[{slot_x}, {slot_y}, {slot_z}])\n"
            f"    slot.apply_translation([{mx:.4f}, {my:.4f}, {tz_slot}])\n"
            f"    bore_y = trimesh.creation.cylinder(radius={by_r}, height={by_h}, sections=32)\n"
            "    bore_y.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))\n"
            f"    bore_y.apply_translation([{mx:.4f}, {my:.4f}, {bz}])\n"
            "    out = mesh.difference(slot, engine='manifold')\n"
            "    return out.difference(bore_y, engine='manifold')\n"
        )
        thinking = (
            f"Comparing Image 1 and Image 2:\n"
            f"Two distinct subtractive cuts appear in Image 2: (1) a wide horizontal rectangular channel slot spanning X "
            f"(extents [{slot_x}, {slot_y}, {slot_z}]) milled into the top at Z={tz_slot}, and (2) a front-to-back circular "
            f"through-bore along Y (radius ~{by_r}, length {by_h}, rotated 90 deg about X) positioned slightly below mid-height at Z={bz}."
        )
        return {"op_id": op_kind, "code": code, "thinking": thinking, "secret_nums": [str(slot_x), str(slot_y), str(tz_slot), str(by_r)]}

    if op_kind == "spherical_scoop_and_base_disc":
        sc_r = round(float(np.max(ext) * 0.34), 4)
        sc_x = round(float(mx + 0.34 * ext[0]), 4)
        sc_y = round(float(my - 0.18 * ext[1]), 4)
        sc_z = round(float(mz + 0.28 * ext[2]), 4)
        disc_r = round(float(max(ext[0], ext[1]) * 0.56), 4)
        disc_h = 0.14
        disc_z = round(float(bmin[2] + 0.02), 4)
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    scoop = trimesh.creation.icosphere(subdivisions=3, radius={sc_r})\n"
            f"    scoop.apply_translation([{sc_x}, {sc_y}, {sc_z}])\n"
            f"    disc = trimesh.creation.cylinder(radius={disc_r}, height={disc_h}, sections=36)\n"
            f"    disc.apply_translation([{mx:.4f}, {my:.4f}, {disc_z}])\n"
            "    out = mesh.difference(scoop, engine='manifold')\n"
            "    return out.union(disc, engine='manifold')\n"
        )
        thinking = (
            f"Comparing Image 1 and Image 2 against the reference ticks:\n"
            f"Image 2 performs a compound subtract-and-union edit: an offset spherical scoop (icosphere radius ~{sc_r} "
            f"at [{sc_x}, {sc_y}, {sc_z}]) carves a smooth concave bite out of the upper-right front flank, while a flat "
            f"circular base disc (radius ~{disc_r}, height {disc_h} at Z={disc_z}) is welded flush to the underside."
        )
        return {"op_id": op_kind, "code": code, "thinking": thinking, "secret_nums": [str(sc_r), str(sc_x), str(sc_z), str(disc_r)]}

    if op_kind == "flange_collar_and_axial_bore":
        fl_r = round(float(max(ext[0], ext[1]) * 0.58), 4)
        fl_h = 0.13
        fl_z = round(float(bmin[2] + 0.03), 4)
        riser_r = round(float(min(ext[0], ext[1]) * 0.42), 4)
        riser_h = 0.14
        riser_z = round(float(bmin[2] - 0.09), 4)
        bore_r = round(float(min(ext[0], ext[1]) * 0.18), 4)
        bore_h = round(float(ext[2] * 1.75), 4)
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    flange = trimesh.creation.cylinder(radius={fl_r}, height={fl_h}, sections=36)\n"
            f"    flange.apply_translation([{mx:.4f}, {my:.4f}, {fl_z}])\n"
            f"    foot = trimesh.creation.cylinder(radius={riser_r}, height={riser_h}, sections=36)\n"
            f"    foot.apply_translation([{mx:.4f}, {my:.4f}, {riser_z}])\n"
            "    assembled = mesh.union(flange, engine='manifold').union(foot, engine='manifold')\n"
            f"    bore = trimesh.creation.cylinder(radius={bore_r}, height={bore_h}, sections=32)\n"
            f"    bore.apply_translation([{cx:.4f}, {cy:.4f}, {mz:.4f}])\n"
            "    return assembled.difference(bore, engine='manifold')\n"
        )
        thinking = (
            f"Comparing Image 1 and Image 2:\n"
            f"Image 2 adds a two-tier stepped circular base beneath the solid — a wide collar disc (r ~{fl_r}, h={fl_h} at Z={fl_z}) "
            f"over a smaller cylindrical foot (r ~{riser_r}, h={riser_h} at Z={riser_z}) — and then drills a coaxial vertical "
            f"through-bore (r ~{bore_r}, h={bore_h}) through the entire assembly centered on XY=({cx:.4f}, {cy:.4f})."
        )
        return {"op_id": op_kind, "code": code, "thinking": thinking, "secret_nums": [str(fl_r), str(riser_r), str(bore_r), str(riser_z)]}

    raise ValueError(f"Unknown compound op_kind: {op_kind!r}")


def build_track2_blind_csg_edit(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 2 (`blind-trimesh-csg-edit`): 36 Train + 14 Eval strictly blind compound CSG edits."""
    op_kinds = [
        "dual_ortho_cross_bores",
        "counterbored_stepped_recess",
        "pedestal_twin_boss_union",
        "top_slot_and_y_bore",
        "spherical_scoop_and_base_disc",
        "flange_collar_and_axial_bore",
    ]
    shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1), ("top", 25.0, 72.0, 3.1)]
    eval_views = [
        ["iso", 42.0, 26.0, 3.1],
        ["front", 0.0, 8.0, 3.1],
        ["top", 25.0, 72.0, 3.1],
        ["novel_rear", -138.0, 30.0, 3.1],
    ]

    def _build_split(split: str, manifest_path: Path, target_count: int) -> list[dict[str, Any]]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        out_img_dir = _assets_dir(split, "blind_csg")
        out_mesh_dir = _assets_dir(split, "meshes")

        wt_entries: list[tuple[dict[str, Any], trimesh.Trimesh, str]] = []
        # Interleave repos so eval balances KhronosGroup/glTF-Sample-Assets and mikedh/trimesh
        by_repo: dict[str, list[dict[str, Any]]] = {}
        for entry in manifest:
            by_repo.setdefault(entry["oss_repo"], []).append(entry)
        ordered_manifest: list[dict[str, Any]] = []
        repos = sorted(by_repo.keys())
        max_len = max((len(v) for v in by_repo.values()), default=0)
        for i in range(max_len):
            for r in repos:
                if i < len(by_repo[r]):
                    ordered_manifest.append(by_repo[r][i])

        for entry in ordered_manifest:
            m = w24b._load_clean_watertight(lib.resolve_repo_path(entry["mesh_obj"]))
            if m.is_watertight and m.is_volume and float(m.volume) > 2e-3:
                local_obj = out_mesh_dir / f"{entry['slug']}_wt.obj"
                V_m, F_m = w24b._trimesh_to_vf(m)
                lib.save_obj(local_obj, V_m, F_m)
                wt_entries.append((entry, m, lib.repo_rel(local_obj)))

        cands: list[dict[str, Any]] = []
        round_idx = 0
        while len(cands) < target_count and round_idx < len(op_kinds) + 4:
            for idx, (entry, m, local_rel) in enumerate(wt_entries):
                op_kind = op_kinds[(idx + round_idx) % len(op_kinds)]
                spec = _compound_boolean_recipe(m, op_kind, round_idx)
                slug_full = f"{entry['slug']}__{op_kind}_r{round_idx}"
                if any(c["slug"] == slug_full for c in cands):
                    continue
                try:
                    ns = w24b.eval_native_3d_script(spec["code"])
                    out_mesh = ns["build_cad_assembly"](m.copy())
                    if (
                        not isinstance(out_mesh, trimesh.Trimesh)
                        or not out_mesh.is_watertight
                        or not out_mesh.is_volume
                        or float(out_mesh.volume) <= 1e-4
                        or len(out_mesh.faces) < 16
                    ):
                        continue
                    # Require substantial geometric AND visual change so every edit is clearly observable!
                    rel_vol_diff = abs(float(out_mesh.volume) - float(m.volume)) / max(float(m.volume), 1e-6)
                    cd_vs_in = w24b._chamfer_trimesh(out_mesh, m, n_pts=1024, seed=17)
                    if rel_vol_diff < 0.09 and cd_vs_in < 0.065:
                        continue
                    v_in_chk = w24b._render_trimesh_views(m, shown_views, size=128, base_color=(0.30, 0.58, 0.78))
                    v_out_chk = w24b._render_trimesh_views(out_mesh, shown_views, size=128, base_color=(0.30, 0.58, 0.78))
                    mv_chk = lib.multiview_ssim_and_iou(v_in_chk, v_out_chk)
                    if mv_chk["mean_ssim"] > 0.965:
                        continue
                except Exception:
                    continue
                cands.append({
                    "entry": entry,
                    "local_mesh_obj": local_rel,
                    "in_mesh": m,
                    "out_mesh": out_mesh,
                    "spec": spec,
                    "slug": slug_full,
                })
                if len(cands) >= target_count:
                    break
            round_idx += 1

        if len(cands) < target_count:
            raise RuntimeError(f"Track 2 ({split}) only found {len(cands)}/{target_count} watertight compound CSG candidates")

        def _make_one(cand: dict[str, Any]) -> dict[str, Any]:
            entry = cand["entry"]
            in_mesh = cand["in_mesh"]
            out_mesh = cand["out_mesh"]
            spec = cand["spec"]

            in_raw = w24b._render_trimesh_views(in_mesh, shown_views, size=256, base_color=(0.45, 0.52, 0.62))
            out_raw = w24b._render_trimesh_views(out_mesh, shown_views, size=256, base_color=(0.30, 0.58, 0.78))
            in_ann = {
                name: annotate_view_with_scale_grid(in_raw[name], azim_deg=az, elev_deg=el, dist=dist)
                for name, az, el, dist in shown_views
            }
            out_ann = {
                name: annotate_view_with_scale_grid(out_raw[name], azim_deg=az, elev_deg=el, dist=dist)
                for name, az, el, dist in shown_views
            }
            in_sheet = lib.make_multiview_sheet(in_ann, ["iso", "front", "top"], grid=(1, 3))
            out_sheet = lib.make_multiview_sheet(out_ann, ["iso", "front", "top"], grid=(1, 3))

            p_in = out_img_dir / f"{cand['slug']}_in.png"
            p_out = out_img_dir / f"{cand['slug']}_out.png"
            in_sheet.save(p_in, optimize=True)
            out_sheet.save(p_out, optimize=True)

            bmin = [round(float(x), 4) for x in in_mesh.bounds[0]]
            bmax = [round(float(x), 4) for x in in_mesh.bounds[1]]
            ext = [round(float(x), 4) for x in (in_mesh.bounds[1] - in_mesh.bounds[0])]
            cent = [round(float(x), 4) for x in in_mesh.centroid]

            user_text = (
                f"Apply the compound solid boolean modification(s) shown in Image 2 to the watertight real OSS mesh "
                f"`{entry['oss_file']}` (from `{entry['oss_repo']}`) using `trimesh` and `engine='manifold'`.\n"
                f"- Image 1: input watertight mesh (`ISO` + `FRONT` + `TOP` with `[-0.8, 0.8]^3` reference grid & `0.50 u` scale bar).\n"
                f"- Image 2: target edited watertight solid (`ISO` + `FRONT` + `TOP`).\n"
                f"- Input mesh geometry: `bounds_min={bmin}`, `bounds_max={bmax}`, `extents={ext}`, `centroid={cent}`.\n\n"
                f"Visually inspect Image 1 vs Image 2 to infer every additive/subtractive boolean feature, its shape, "
                f"proportions, and placement. Implement `def build_cad_assembly(mesh):` returning the resulting watertight `trimesh.Trimesh`."
            )

            return lib.make_3d_row(
                row_id=f"w26a_bcsg_{split}_{cand['slug']}",
                split=split,
                family="blind-trimesh-csg-edit",
                track="blind-trimesh-csg-edit",
                task_type="blind_compound_boolean_csg",
                oss_repo=entry["oss_repo"],
                oss_license=entry["oss_license"],
                oss_file=entry["oss_file"],
                oss_commit=entry["oss_commit"],
                image_paths=[lib.repo_rel(p_in), lib.repo_rel(p_out)],
                system_prompt=BLIND_CSG_EDIT_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=_make_assistant_parts(spec["thinking"], spec["code"]),  # type: ignore[arg-type]
                verifier={
                    "kind": "blind_trimesh_csg_edit",
                    "op_id": spec["op_id"],
                    "mesh_obj": cand["local_mesh_obj"],
                    "gt_code": spec["code"],
                    "input_volume": round(float(in_mesh.volume), 6),
                    "gt_volume": round(float(out_mesh.volume), 6),
                    "gt_surface_area": round(float(out_mesh.area), 6),
                    "gt_bbox_min": [round(float(x), 6) for x in out_mesh.bounds[0]],
                    "gt_bbox_max": [round(float(x), 6) for x in out_mesh.bounds[1]],
                    "eval_views": eval_views,
                    "render_size": 192,
                    "base_color": [0.30, 0.58, 0.78],
                    "max_vol_rel_err": 0.08,
                    "max_area_rel_err": 0.08,
                    "max_bbox_err": 0.06,
                    "max_chamfer": 0.06,
                    "min_ssim": 0.90,
                    "min_iou": 0.86,
                },
                meta={
                    "slug": cand["slug"],
                    "op_id": spec["op_id"],
                    "blind_vision_only": True,
                    "secret_nums": spec["secret_nums"],
                },
            )

        rows = lib.run_parallel(_make_one, cands, max_workers=max_workers)
        return self_verify_wave26a_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", _REPO_ROOT / "runs" / "wave24-3d-modeling" / "meshes_manifest.json", 36)
    eval_rows = _build_split("eval", _REPO_ROOT / "runs" / "3d-model-bench-v1" / "meshes_manifest.json", 14)
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Track 3: `hard-mesh-algorithms` (36 Train / 14 Eval)
# 5 Hard Computational Geometry Algorithms in Pure NumPy / SciPy
# ---------------------------------------------------------------------------

def _clean_merged_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    m = trimesh.load(path, force="mesh", process=False)
    m.merge_vertices()
    m.update_faces(m.unique_faces())
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    V = np.asarray(m.vertices, dtype=np.float32)
    F = np.asarray(m.faces, dtype=np.int32)
    return V, F


def _ref_laplacian_smooth_pinned(V: np.ndarray, F: np.ndarray, lam: float, iterations: int) -> tuple[np.ndarray, np.ndarray]:
    V_cur = np.asarray(V, dtype=np.float64).copy()
    F_arr = np.asarray(F, dtype=np.int32)
    n_v = len(V_cur)
    edges = np.sort(np.vstack([F_arr[:, [0, 1]], F_arr[:, [1, 2]], F_arr[:, [2, 0]]]), axis=1)
    ue, cnts = np.unique(edges, axis=0, return_counts=True)
    bnd_edges = ue[cnts == 1]
    pinned = np.zeros(n_v, dtype=bool)
    if len(bnd_edges) > 0:
        pinned[np.unique(bnd_edges.ravel())] = True

    u = ue[:, 0]
    w = ue[:, 1]
    deg = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, w, 1.0)
    move = (~pinned) & (deg > 0)

    for _ in range(int(iterations)):
        nbr_sum = np.zeros_like(V_cur)
        np.add.at(nbr_sum, u, V_cur[w])
        np.add.at(nbr_sum, w, V_cur[u])
        avg = np.zeros_like(V_cur)
        avg[move] = nbr_sum[move] / deg[move, None]
        V_cur[move] = (1.0 - float(lam)) * V_cur[move] + float(lam) * avg[move]
    return V_cur.astype(np.float32), F_arr


def _ref_normals_and_gaussian_curvature(V: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    V64 = np.asarray(V, dtype=np.float64)
    F32 = np.asarray(F, dtype=np.int32)
    n_v = len(V64)
    v0, v1, v2 = V64[F32[:, 0]], V64[F32[:, 1]], V64[F32[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)

    vnorm = np.zeros((n_v, 3), dtype=np.float64)
    np.add.at(vnorm, F32[:, 0], cross)
    np.add.at(vnorm, F32[:, 1], cross)
    np.add.at(vnorm, F32[:, 2], cross)
    lens = np.linalg.norm(vnorm, axis=1, keepdims=True)
    vnorm = np.where(lens > 1e-12, vnorm / np.maximum(lens, 1e-12), 0.0)

    edges = np.sort(np.vstack([F32[:, [0, 1]], F32[:, [1, 2]], F32[:, [2, 0]]]), axis=1)
    ue, cnts = np.unique(edges, axis=0, return_counts=True)
    bnd_edges = ue[cnts == 1]
    is_bnd = np.zeros(n_v, dtype=bool)
    if len(bnd_edges) > 0:
        is_bnd[np.unique(bnd_edges.ravel())] = True

    angle_sum = np.zeros(n_v, dtype=np.float64)
    for k in range(3):
        a = V64[F32[:, k]]
        e1 = V64[F32[:, (k + 1) % 3]] - a
        e2 = V64[F32[:, (k + 2) % 3]] - a
        n1 = np.linalg.norm(e1, axis=1)
        n2 = np.linalg.norm(e2, axis=1)
        cos_a = np.clip(np.sum(e1 * e2, axis=1) / np.maximum(n1 * n2, 1e-12), -1.0, 1.0)
        np.add.at(angle_sum, F32[:, k], np.arccos(cos_a))

    K = np.where(is_bnd, math.pi, 2.0 * math.pi) - angle_sum
    used_v = int(len(np.unique(F32.ravel())))
    chi = int(used_v - len(ue) + len(F32))
    total_k = float(np.sum(K))
    gb_res = abs(total_k - 2.0 * math.pi * chi)
    return {
        "vertex_normals": vnorm.astype(np.float64),
        "gaussian_curvature": K.astype(np.float64),
        "total_gaussian_curvature": total_k,
        "euler_characteristic": chi,
        "gauss_bonnet_residual": gb_res,
    }


def _ref_ray_mesh_intersect(V: np.ndarray, F: np.ndarray, origins: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    V64 = np.asarray(V, dtype=np.float64)
    F32 = np.asarray(F, dtype=np.int32)
    O = np.asarray(origins, dtype=np.float64)
    D = np.asarray(dirs, dtype=np.float64)
    v0 = V64[F32[:, 0]]
    e1 = V64[F32[:, 1]] - v0
    e2 = V64[F32[:, 2]] - v0
    n_rays = len(O)
    hit_t = np.full(n_rays, np.inf, dtype=np.float64)
    hit_f = np.full(n_rays, -1, dtype=np.int32)

    eps = 1e-8
    for i in range(n_rays):
        orig = O[i]
        d = D[i]
        h = np.cross(d[None, :], e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > eps
        if not np.any(valid):
            continue
        inv_a = np.zeros_like(a)
        inv_a[valid] = 1.0 / a[valid]
        s = orig[None, :] - v0
        u = inv_a * np.einsum("ij,ij->i", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)
        if not np.any(valid):
            continue
        q = np.cross(s, e1)
        v = inv_a * np.einsum("ij,j->i", q, d)
        valid &= (v >= 0.0) & ((u + v) <= 1.0)
        if not np.any(valid):
            continue
        t = inv_a * np.einsum("ij,ij->i", e2, q)
        valid &= t > 1e-6
        if not np.any(valid):
            continue
        cand_idx = np.nonzero(valid)[0]
        best_local = int(np.argmin(t[cand_idx]))
        hit_f[i] = int(cand_idx[best_local])
        hit_t[i] = float(t[cand_idx[best_local]])
    return hit_t, hit_f


def _generate_clean_probe_rays(V: np.ndarray, F: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate 16 deterministic probe rays (11 unambiguous interior hits + 5 clean misses)."""
    V64 = np.asarray(V, dtype=np.float64)
    F32 = np.asarray(F, dtype=np.int32)
    bmin, bmax = V64.min(axis=0), V64.max(axis=0)
    center = 0.5 * (bmin + bmax)
    rad = float(np.linalg.norm(bmax - bmin)) * 1.4 + 0.5
    rng = np.random.default_rng(seed)

    # Compute triangle centroids and areas to aim hit rays through triangle interiors cleanly
    v0, v1, v2 = V64[F32[:, 0]], V64[F32[:, 1]], V64[F32[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    order = np.argsort(areas)[::-1]

    origins: list[np.ndarray] = []
    dirs: list[np.ndarray] = []

    # 11 guaranteed clean interior hits (far from triangle edges & no near-ties)
    for fi in order[: min(len(order), 300)]:
        if len(origins) >= 11:
            break
        target = (v0[fi] + v1[fi] + v2[fi]) / 3.0
        v_dir = rng.normal(size=3)
        nrm = float(np.linalg.norm(v_dir))
        if nrm < 1e-6:
            continue
        v_dir /= nrm
        orig = target - rad * v_dir
        d = v_dir
        # Verify unambiguous hit away from edges and distinct from 2nd hit
        h = np.cross(d[None, :], (v2 - v0))
        e1 = v1 - v0
        e2 = v2 - v0
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-8
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        s = orig[None, :] - v0
        u = inv_a * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = inv_a * np.einsum("ij,j->i", q, d)
        t = inv_a * np.einsum("ij,ij->i", e2, q)
        hit = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > 1e-6)
        idx = np.nonzero(hit)[0]
        if len(idx) == 0:
            continue
        ts = t[idx]
        s_ord = np.argsort(ts)
        best = idx[s_ord[0]]
        if u[best] < 5e-3 or v[best] < 5e-3 or (1.0 - u[best] - v[best]) < 5e-3:
            continue
        if len(s_ord) >= 2 and (ts[s_ord[1]] - ts[s_ord[0]]) < 1e-3:
            continue
        origins.append(np.round(orig, 5))
        dirs.append(d / np.linalg.norm(d))

    # 5 guaranteed clean misses (passing well outside bbox)
    miss_offsets = [
        (np.array([bmax[0] + 0.65, center[1], center[2]]), np.array([0.0, 1.0, 0.0])),
        (np.array([bmin[0] - 0.65, center[1], center[2]]), np.array([0.0, 0.0, 1.0])),
        (np.array([center[0], bmax[1] + 0.70, center[2]]), np.array([1.0, 0.0, 0.0])),
        (np.array([center[0], center[1], bmax[2] + 0.75]), np.array([1.0, 1.0, 0.0])),
        (np.array([bmax[0] + 0.55, bmax[1] + 0.55, center[2]]), np.array([0.0, 0.0, -1.0])),
    ]
    for mo, md in miss_offsets:
        if len(origins) >= 16:
            break
        md_u = md / np.linalg.norm(md)
        origins.append(np.round(mo, 5))
        dirs.append(md_u)

    O = np.asarray(origins[:16], dtype=np.float64)
    D = np.asarray(dirs[:16], dtype=np.float64)
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    return np.round(O, 6), np.round(D, 6)


def _ref_extract_sharp_creases(V: np.ndarray, F: np.ndarray, min_dihedral_deg: float) -> dict[str, Any]:
    V64 = np.asarray(V, dtype=np.float64)
    F32 = np.asarray(F, dtype=np.int32)
    v0, v1, v2 = V64[F32[:, 0]], V64[F32[:, 1]], V64[F32[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F32):
        for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, w) if u < w else (w, u)
            edge_faces.setdefault(key, []).append(fi)

    n_bnd = 0
    sharp: list[list[int]] = []
    max_dih = 0.0
    for key, flist in edge_faces.items():
        if len(flist) == 1:
            n_bnd += 1
        elif len(flist) == 2:
            dot = float(np.clip(np.dot(fn[flist[0]], fn[flist[1]]), -1.0, 1.0))
            ang = math.degrees(math.acos(dot))
            if ang > max_dih:
                max_dih = ang
            if ang > float(min_dihedral_deg):
                sharp.append([key[0], key[1]])
    sharp.sort()
    return {
        "sharp_edges": sharp,
        "num_sharp_edges": len(sharp),
        "num_boundary_edges": n_bnd,
        "max_dihedral_deg": round(max_dih, 6),
    }


def _ref_connected_components_filter(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    V32 = np.asarray(V, dtype=np.float32)
    F32 = np.asarray(F, dtype=np.int32)
    n_v = len(V32)
    parent = list(range(n_v))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union_v(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b, c in F32:
        union_v(int(a), int(b))
        union_v(int(b), int(c))

    comp_faces: dict[int, list[int]] = {}
    for fi, tri in enumerate(F32):
        r = find(int(tri[0]))
        comp_faces.setdefault(r, []).append(fi)

    best_root = max(comp_faces.keys(), key=lambda r: (len(comp_faces[r]), -r))
    F_keep = F32[comp_faces[best_root]]
    used, inv = np.unique(F_keep.ravel(), return_inverse=True)
    V_out = V32[used].astype(np.float32)
    F_out = inv.reshape(-1, 3).astype(np.int32)
    return V_out, F_out


def _algo_code_and_thinking(algo_id: str, params: dict[str, Any], st: dict[str, Any]) -> tuple[str, str, str]:
    """Return (spec_description, thinking, gold_code) for each of the 5 hard mesh algorithms."""
    if algo_id == "laplacian_smooth_pinned":
        lam = params["lam"]
        iters = params["iterations"]
        desc = (
            f"Implement `def laplacian_smooth_pinned(V, F, lam={lam}, iterations={iters}):` performing synchronous "
            f"uniform (umbrella) Laplacian smoothing on triangle mesh `(V, F)` for `iterations` steps with step size `lam`, "
            f"while strictly **pinning all boundary vertices** (any vertex belonging to an undirected edge with face incidence == 1).\n"
            f"- For every non-boundary vertex `i` with unique undirected 1-ring edge neighbors `N(i)` (deduplicated edges so shared interior edges are counted once), "
            f"update synchronously each iteration: `v_new[i] = (1 - lam) * v[i] + lam * mean(v[j] for j in N(i))`.\n"
            f"- Boundary vertices must remain strictly fixed at their original coordinates.\n"
            f"- Return `(V_out, F_out)` as `(float32 [N, 3], int32 [M, 3])`."
        )
        thinking = (
            f"Input mesh has {st['num_vertices']} vertices and {st['num_faces']} triangles. "
            f"Extract all undirected edges sorted as (min, max) and count face incidences with `np.unique(..., axis=0, return_counts=True)`. "
            f"Edges with count == 1 define the boundary; mark every incident vertex as pinned. "
            f"Using deduplicated undirected edges `(u, w)`, compute vertex degree `deg` once and run `{iters}` synchronous iterations "
            f"accumulating neighbor sums via `np.add.at` and updating only unpinned vertices with `lam={lam}`."
        )
        code = (
            "import numpy as np\n\n"
            f"def laplacian_smooth_pinned(V, F, lam={lam}, iterations={iters}):\n"
            "    V_cur = np.asarray(V, dtype=np.float64).copy()\n"
            "    F_arr = np.asarray(F, dtype=np.int32)\n"
            "    n_v = len(V_cur)\n"
            "    edges = np.sort(np.vstack([F_arr[:, [0, 1]], F_arr[:, [1, 2]], F_arr[:, [2, 0]]]), axis=1)\n"
            "    ue, cnts = np.unique(edges, axis=0, return_counts=True)\n"
            "    bnd_edges = ue[cnts == 1]\n"
            "    pinned = np.zeros(n_v, dtype=bool)\n"
            "    if len(bnd_edges) > 0:\n"
            "        pinned[np.unique(bnd_edges.ravel())] = True\n"
            "    u, w = ue[:, 0], ue[:, 1]\n"
            "    deg = np.zeros(n_v, dtype=np.float64)\n"
            "    np.add.at(deg, u, 1.0)\n"
            "    np.add.at(deg, w, 1.0)\n"
            "    move = (~pinned) & (deg > 0)\n"
            "    for _ in range(int(iterations)):\n"
            "        nbr_sum = np.zeros_like(V_cur)\n"
            "        np.add.at(nbr_sum, u, V_cur[w])\n"
            "        np.add.at(nbr_sum, w, V_cur[u])\n"
            "        V_cur[move] = (1.0 - float(lam)) * V_cur[move] + float(lam) * (nbr_sum[move] / deg[move, None])\n"
            "    return V_cur.astype(np.float32), F_arr\n"
        )
        return desc, thinking, code

    if algo_id == "area_weighted_normals_and_gaussian_curvature":
        desc = (
            "Implement `def area_weighted_normals_and_gaussian_curvature(V, F):` computing:\n"
            "1. `vertex_normals`: `(N, 3)` float64 array of unit area-weighted per-vertex normals (accumulate unnormalized triangle cross products `cross(v1 - v0, v2 - v0)` onto each incident vertex, then normalize to unit length).\n"
            "2. `gaussian_curvature`: `(N,)` float64 array of discrete Gaussian curvature / angle defect per vertex: "
            "`2*pi - sum(incident_corner_angles)` for interior vertices and `pi - sum(incident_corner_angles)` for boundary vertices (vertices on any edge with face incidence == 1).\n"
            "3. `total_gaussian_curvature`: float equal to `sum(gaussian_curvature)`.\n"
            "4. `euler_characteristic`: int equal to `V_used - E + F` (where `E` is unique undirected edges).\n"
            "5. `gauss_bonnet_residual`: float equal to `abs(total_gaussian_curvature - 2 * pi * euler_characteristic)`.\n"
            "Return a dictionary with those exact 5 keys."
        )
        thinking = (
            f"For the manifold mesh ({st['num_vertices']} vertices, {st['num_faces']} faces), compute face cross products "
            f"`cross(v1 - v0, v2 - v0)` (magnitude = 2*area), scatter-add to all 3 vertices per face, and normalize to obtain area-weighted vertex normals. "
            f"Next identify boundary edges (incidence == 1) and boundary vertices. Accumulate exact triangle corner angles via `arccos(clip(dot(e1, e2)/(|e1||e2|), -1, 1))`, "
            f"compute `K = (pi if boundary else 2*pi) - angle_sum`, and verify discrete Gauss-Bonnet `sum(K) ≈ 2*pi*(V - E + F)`."
        )
        code = (
            "import math\nimport numpy as np\n\n"
            "def area_weighted_normals_and_gaussian_curvature(V, F):\n"
            "    V64 = np.asarray(V, dtype=np.float64)\n"
            "    F32 = np.asarray(F, dtype=np.int32)\n"
            "    n_v = len(V64)\n"
            "    v0, v1, v2 = V64[F32[:, 0]], V64[F32[:, 1]], V64[F32[:, 2]]\n"
            "    cross = np.cross(v1 - v0, v2 - v0)\n"
            "    vnorm = np.zeros((n_v, 3), dtype=np.float64)\n"
            "    np.add.at(vnorm, F32[:, 0], cross)\n"
            "    np.add.at(vnorm, F32[:, 1], cross)\n"
            "    np.add.at(vnorm, F32[:, 2], cross)\n"
            "    lens = np.linalg.norm(vnorm, axis=1, keepdims=True)\n"
            "    vnorm = np.where(lens > 1e-12, vnorm / np.maximum(lens, 1e-12), 0.0)\n"
            "    edges = np.sort(np.vstack([F32[:, [0, 1]], F32[:, [1, 2]], F32[:, [2, 0]]]), axis=1)\n"
            "    ue, cnts = np.unique(edges, axis=0, return_counts=True)\n"
            "    is_bnd = np.zeros(n_v, dtype=bool)\n"
            "    bnd_edges = ue[cnts == 1]\n"
            "    if len(bnd_edges) > 0:\n"
            "        is_bnd[np.unique(bnd_edges.ravel())] = True\n"
            "    angle_sum = np.zeros(n_v, dtype=np.float64)\n"
            "    for k in range(3):\n"
            "        a = V64[F32[:, k]]\n"
            "        e1 = V64[F32[:, (k + 1) % 3]] - a\n"
            "        e2 = V64[F32[:, (k + 2) % 3]] - a\n"
            "        cos_a = np.clip(np.sum(e1 * e2, axis=1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-12), -1.0, 1.0)\n"
            "        np.add.at(angle_sum, F32[:, k], np.arccos(cos_a))\n"
            "    K = np.where(is_bnd, math.pi, 2.0 * math.pi) - angle_sum\n"
            "    used_v = int(len(np.unique(F32.ravel())))\n"
            "    chi = int(used_v - len(ue) + len(F32))\n"
            "    total_k = float(np.sum(K))\n"
            "    return {\n"
            "        'vertex_normals': vnorm,\n"
            "        'gaussian_curvature': K,\n"
            "        'total_gaussian_curvature': total_k,\n"
            "        'euler_characteristic': chi,\n"
            "        'gauss_bonnet_residual': abs(total_k - 2.0 * math.pi * chi),\n"
            "    }\n"
        )
        return desc, thinking, code

    if algo_id == "ray_mesh_intersect":
        desc = (
            "Implement `def ray_mesh_intersect(V, F, origins, dirs):` performing vectorized Möller–Trumbore "
            "ray-triangle intersection against all triangles in `(V, F)` for a batch of rays `origins` `(R, 3)` "
            "and unit directions `dirs` `(R, 3)`.\n"
            "- Only consider intersections strictly in front of the ray origin (`t > 1e-6`), with barycentric coordinates `u >= 0, v >= 0, u + v <= 1` and `|det| > 1e-8`.\n"
            "- Return `(hit_t, hit_face)` where `hit_t` is a float64 `(R,)` array of nearest hit distances (`np.inf` on miss) "
            "and `hit_face` is an int32 `(R,)` array of the hit triangle index (`-1` on miss)."
        )
        thinking = (
            f"Precompute triangle base vertices `v0 = V[F[:, 0]]` and edge vectors `e1 = v1 - v0`, `e2 = v2 - v0` once in float64. "
            f"For each of the R probe rays `(orig, d)`, compute `h = cross(d, e2)` and `a = dot(e1, h)` vectorized across all {st['num_faces']} triangles, "
            f"filter `|a| > 1e-8`, solve barycentric `u`, `v` in `[0, 1]` with `u + v <= 1`, solve `t > 1e-6`, and pick the minimum `t` face (or `inf, -1` on miss)."
        )
        code = (
            "import numpy as np\n\n"
            "def ray_mesh_intersect(V, F, origins, dirs):\n"
            "    V64 = np.asarray(V, dtype=np.float64)\n"
            "    F32 = np.asarray(F, dtype=np.int32)\n"
            "    O = np.asarray(origins, dtype=np.float64)\n"
            "    D = np.asarray(dirs, dtype=np.float64)\n"
            "    v0 = V64[F32[:, 0]]\n"
            "    e1 = V64[F32[:, 1]] - v0\n"
            "    e2 = V64[F32[:, 2]] - v0\n"
            "    n_rays = len(O)\n"
            "    hit_t = np.full(n_rays, np.inf, dtype=np.float64)\n"
            "    hit_f = np.full(n_rays, -1, dtype=np.int32)\n"
            "    for i in range(n_rays):\n"
            "        orig = O[i]\n"
            "        d = D[i]\n"
            "        h = np.cross(d[None, :], e2)\n"
            "        a = np.einsum('ij,ij->i', e1, h)\n"
            "        valid = np.abs(a) > 1e-8\n"
            "        if not np.any(valid):\n"
            "            continue\n"
            "        inv_a = np.zeros_like(a)\n"
            "        inv_a[valid] = 1.0 / a[valid]\n"
            "        s = orig[None, :] - v0\n"
            "        u = inv_a * np.einsum('ij,ij->i', s, h)\n"
            "        valid &= (u >= 0.0) & (u <= 1.0)\n"
            "        if not np.any(valid):\n"
            "            continue\n"
            "        q = np.cross(s, e1)\n"
            "        v = inv_a * np.einsum('ij,j->i', q, d)\n"
            "        valid &= (v >= 0.0) & ((u + v) <= 1.0)\n"
            "        if not np.any(valid):\n"
            "            continue\n"
            "        t = inv_a * np.einsum('ij,ij->i', e2, q)\n"
            "        valid &= t > 1e-6\n"
            "        if not np.any(valid):\n"
            "            continue\n"
            "        idx = np.nonzero(valid)[0]\n"
            "        best = int(np.argmin(t[idx]))\n"
            "        hit_f[i] = int(idx[best])\n"
            "        hit_t[i] = float(t[idx[best]])\n"
            "    return hit_t, hit_f\n"
        )
        return desc, thinking, code

    if algo_id == "extract_sharp_crease_edges":
        thresh = params["min_dihedral_deg"]
        desc = (
            f"Implement `def extract_sharp_crease_edges(V, F, min_dihedral_deg={thresh}):` to detect all sharp interior manifold crease edges:\n"
            f"- Compute unit face normals `n_f = normalize(cross(v1 - v0, v2 - v0))`.\n"
            f"- Group faces incident to each canonical undirected edge `(min(u, v), max(u, v))`.\n"
            f"- Count `num_boundary_edges` (edges with exactly 1 incident face).\n"
            f"- For every interior manifold edge (exactly 2 incident faces `f0, f1`), compute the exterior dihedral angle between face normals: "
            f"`theta_deg = degrees(arccos(clip(dot(n[f0], n[f1]), -1.0, 1.0)))` (`0 deg` = coplanar, `90 deg` = right-angle crease).\n"
            f"- Collect all interior manifold edges with `theta_deg > min_dihedral_deg`, sorted lexicographically as `[[u, v], ...]` with `u < v`.\n"
            f"Return a dictionary with exact keys: `sharp_edges`, `num_sharp_edges`, `num_boundary_edges`, `max_dihedral_deg`."
        )
        thinking = (
            f"Compute unit normals for all {st['num_faces']} faces in float64. Build a dictionary mapping each canonical undirected edge "
            f"`(min(u, v), max(u, v))` to its list of incident face indices. Edges with 1 face increment `num_boundary_edges`. "
            f"For edges with 2 faces, compute `degrees(arccos(clip(dot(n0, n1), -1, 1)))`, track `max_dihedral_deg`, and retain those exceeding `{thresh}` deg."
        )
        code = (
            "import math\nimport numpy as np\n\n"
            f"def extract_sharp_crease_edges(V, F, min_dihedral_deg={thresh}):\n"
            "    V64 = np.asarray(V, dtype=np.float64)\n"
            "    F32 = np.asarray(F, dtype=np.int32)\n"
            "    v0, v1, v2 = V64[F32[:, 0]], V64[F32[:, 1]], V64[F32[:, 2]]\n"
            "    fn = np.cross(v1 - v0, v2 - v0)\n"
            "    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)\n"
            "    edge_faces = {}\n"
            "    for fi, (a, b, c) in enumerate(F32):\n"
            "        for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):\n"
            "            key = (u, w) if u < w else (w, u)\n"
            "            edge_faces.setdefault(key, []).append(fi)\n"
            "    n_bnd = 0\n"
            "    sharp = []\n"
            "    max_dih = 0.0\n"
            "    for key, flist in edge_faces.items():\n"
            "        if len(flist) == 1:\n"
            "            n_bnd += 1\n"
            "        elif len(flist) == 2:\n"
            "            dot = float(np.clip(np.dot(fn[flist[0]], fn[flist[1]]), -1.0, 1.0))\n"
            "            ang = math.degrees(math.acos(dot))\n"
            "            if ang > max_dih:\n"
            "                max_dih = ang\n"
            "            if ang > float(min_dihedral_deg):\n"
            "                sharp.append([key[0], key[1]])\n"
            "    sharp.sort()\n"
            "    return {\n"
            "        'sharp_edges': sharp,\n"
            "        'num_sharp_edges': len(sharp),\n"
            "        'num_boundary_edges': n_bnd,\n"
            "        'max_dihedral_deg': float(max_dih),\n"
            "    }\n"
        )
        return desc, thinking, code

    if algo_id == "connected_components_filter":
        desc = (
            "Implement `def connected_components_filter(V, F):` to separate topological vertex-connected components "
            "of the triangle mesh `(V, F)` via union-find or BFS, select the single largest connected component (by face count), "
            "and return `(V_out, F_out)` cleanly compacted and re-indexed to `0 .. N'-1` with zero unreferenced vertices "
            "as `(float32 [N', 3], int32 [M', 3])`."
        )
        thinking = (
            f"Input mesh has {st['num_vertices']} vertices and {st['num_faces']} triangles across multiple disconnected components. "
            f"Run path-compressed disjoint-set union (union-find) across the 3 vertex indices of every triangle so all vertex-connected faces share a root. "
            f"Group face indices by root, pick the component with the maximum face count, and compact/re-index via `used, inv = np.unique(F_keep.ravel(), return_inverse=True)`."
        )
        code = (
            "import numpy as np\n\n"
            "def connected_components_filter(V, F):\n"
            "    V32 = np.asarray(V, dtype=np.float32)\n"
            "    F32 = np.asarray(F, dtype=np.int32)\n"
            "    parent = list(range(len(V32)))\n"
            "    def find(x):\n"
            "        while parent[x] != x:\n"
            "            parent[x] = parent[parent[x]]\n"
            "            x = parent[x]\n"
            "        return x\n"
            "    def union_v(a, b):\n"
            "        ra, rb = find(a), find(b)\n"
            "        if ra != rb:\n"
            "            if ra < rb:\n"
            "                parent[rb] = ra\n"
            "            else:\n"
            "                parent[ra] = rb\n"
            "    for a, b, c in F32:\n"
            "        union_v(int(a), int(b))\n"
            "        union_v(int(b), int(c))\n"
            "    comp_faces = {}\n"
            "    for fi, tri in enumerate(F32):\n"
            "        r = find(int(tri[0]))\n"
            "        comp_faces.setdefault(r, []).append(fi)\n"
            "    best_root = max(comp_faces.keys(), key=lambda r: (len(comp_faces[r]), -r))\n"
            "    F_keep = F32[comp_faces[best_root]]\n"
            "    used, inv = np.unique(F_keep.ravel(), return_inverse=True)\n"
            "    return V32[used].astype(np.float32), inv.reshape(-1, 3).astype(np.int32)\n"
        )
        return desc, thinking, code

    raise ValueError(f"Unknown hard mesh algo: {algo_id!r}")


def build_track3_hard_mesh_algorithms(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 3 (`hard-mesh-algorithms`): 36 Train + 14 Eval across 5 computational geometry algorithms."""
    shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]

    def _build_split(split: str, manifest_path: Path, counts_by_algo: dict[str, int]) -> list[dict[str, Any]]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Interleave across repos for balance
        by_repo: dict[str, list[dict[str, Any]]] = {}
        for e in manifest:
            by_repo.setdefault(e["oss_repo"], []).append(e)
        repos = sorted(by_repo.keys())
        ordered: list[dict[str, Any]] = []
        max_len = max((len(v) for v in by_repo.values()), default=0)
        for i in range(max_len):
            for r in repos:
                if i < len(by_repo[r]):
                    ordered.append(by_repo[r][i])

        out_img_dir = _assets_dir(split, "hard_mesh")
        out_mesh_dir = _assets_dir(split, "meshes")

        # Pre-load cleaned and raw variants for eligibility filtering
        clean_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        raw_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for e in ordered:
            src_p = lib.resolve_repo_path(e["mesh_obj"])
            clean_cache[e["slug"]] = _clean_merged_mesh(src_p)
            raw_cache[e["slug"]] = lib.load_obj(src_p)

        tasks: list[dict[str, Any]] = []

        # 1) laplacian_smooth_pinned: pick meshes with genuine boundary vertices & interior vertices
        n_lap = counts_by_algo["laplacian_smooth_pinned"]
        lam_pool = [0.30, 0.35, 0.40, 0.45]
        iter_pool = [4, 5, 6, 8]
        lap_cands: list[dict[str, Any]] = []
        for e in ordered:
            V, F = clean_cache[e["slug"]]
            edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
            ue, cnts = np.unique(edges, axis=0, return_counts=True)
            n_be = int((cnts == 1).sum())
            bnd_v = np.unique(ue[cnts == 1].ravel()) if n_be > 0 else np.array([], dtype=np.int32)
            if n_be >= 3 and len(V) - len(bnd_v) >= 20:
                lap_cands.append(e)
        for i in range(n_lap):
            e = lap_cands[i % len(lap_cands)]
            V, F = clean_cache[e["slug"]]
            lam = lam_pool[i % len(lam_pool)]
            iters = iter_pool[i % len(iter_pool)]
            mesh_path = out_mesh_dir / f"hm_lap_{i:02d}_{e['slug']}.obj"
            lib.save_obj(mesh_path, V, F)
            tasks.append({
                "algo": "laplacian_smooth_pinned",
                "idx": i,
                "entry": e,
                "V": V, "F": F,
                "mesh_rel": lib.repo_rel(mesh_path),
                "params": {"lam": lam, "iterations": iters},
            })

        # 2) area_weighted_normals_and_gaussian_curvature: pick exact manifold meshes (GB residual < 1e-4)
        n_gb = counts_by_algo["area_weighted_normals_and_gaussian_curvature"]
        gb_cands: list[dict[str, Any]] = []
        for e in ordered:
            V, F = clean_cache[e["slug"]]
            edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
            _, cnts = np.unique(edges, axis=0, return_counts=True)
            if (cnts > 2).any():
                continue
            ref = _ref_normals_and_gaussian_curvature(V, F)
            if ref["gauss_bonnet_residual"] < 1e-4 and len(V) >= 20:
                gb_cands.append(e)
        for i in range(n_gb):
            e = gb_cands[i % len(gb_cands)]
            V, F = clean_cache[e["slug"]]
            mesh_path = out_mesh_dir / f"hm_curv_{i:02d}_{e['slug']}.obj"
            lib.save_obj(mesh_path, V, F)
            tasks.append({
                "algo": "area_weighted_normals_and_gaussian_curvature",
                "idx": i,
                "entry": e,
                "V": V, "F": F,
                "mesh_rel": lib.repo_rel(mesh_path),
                "params": {},
            })

        # 3) ray_mesh_intersect: pick diverse real OSS meshes with <= 5000 faces for snappy vectorized RT
        n_ray = counts_by_algo["ray_mesh_intersect"]
        ray_cands = [e for e in ordered if 30 <= len(clean_cache[e["slug"]][1]) <= 5500]
        for i in range(n_ray):
            e = ray_cands[(i * 2 + 1) % len(ray_cands)]
            V, F = clean_cache[e["slug"]]
            O, D = _generate_clean_probe_rays(V, F, seed=1000 + (0 if split == "train" else 500) + i)
            mesh_path = out_mesh_dir / f"hm_ray_{i:02d}_{e['slug']}.obj"
            lib.save_obj(mesh_path, V, F)
            tasks.append({
                "algo": "ray_mesh_intersect",
                "idx": i,
                "entry": e,
                "V": V, "F": F,
                "mesh_rel": lib.repo_rel(mesh_path),
                "params": {"origins": O.tolist(), "dirs": D.tolist()},
            })

        # 4) extract_sharp_crease_edges: pick meshes with clear sharp interior manifold edges away from threshold
        n_cr = counts_by_algo["extract_sharp_crease_edges"]
        thresh_choices = [30.0, 35.0, 40.0, 25.0, 45.0]
        cr_picked: list[tuple[dict[str, Any], float]] = []
        for idx_e, e in enumerate(ordered):
            if len(cr_picked) >= n_cr:
                break
            V, F = clean_cache[e["slug"]]
            # Try candidate thresholds to find one with >=6 sharp edges and no near-ties within 0.35 deg
            v0, v1, v2 = V[F[:, 0]].astype(np.float64), V[F[:, 1]].astype(np.float64), V[F[:, 2]].astype(np.float64)
            fn = np.cross(v1 - v0, v2 - v0)
            fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            ef: dict[tuple[int, int], list[int]] = {}
            for fi, (a, b, c) in enumerate(F):
                for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                    key = (u, w) if u < w else (w, u)
                    ef.setdefault(key, []).append(fi)
            angs = [
                math.degrees(math.acos(float(np.clip(np.dot(fn[fl[0]], fn[fl[1]]), -1.0, 1.0))))
                for fl in ef.values() if len(fl) == 2
            ]
            if not angs:
                continue
            angs_arr = np.asarray(angs, dtype=np.float64)
            chosen_t = None
            for t in thresh_choices[idx_e % len(thresh_choices):] + thresh_choices[:idx_e % len(thresh_choices)]:
                n_above = int((angs_arr > t).sum())
                n_below = int((angs_arr < t).sum())
                near_tie = bool((np.abs(angs_arr - t) < 0.25).any())
                if n_above >= 6 and n_below >= 6 and not near_tie:
                    chosen_t = t
                    break
            if chosen_t is None:
                # Try clean fallback threshold without near-ties
                for t in [28.0, 33.0, 38.0, 42.0, 50.0, 22.0]:
                    n_above = int((angs_arr > t).sum())
                    n_below = int((angs_arr < t).sum())
                    near_tie = bool((np.abs(angs_arr - t) < 0.15).any())
                    if n_above >= 6 and n_below >= 6 and not near_tie:
                        chosen_t = t
                        break
            if chosen_t is not None:
                cr_picked.append((e, chosen_t))
        for i in range(n_cr):
            e, t_val = cr_picked[i % len(cr_picked)]
            V, F = clean_cache[e["slug"]]
            mesh_path = out_mesh_dir / f"hm_crease_{i:02d}_{e['slug']}.obj"
            lib.save_obj(mesh_path, V, F)
            tasks.append({
                "algo": "extract_sharp_crease_edges",
                "idx": i,
                "entry": e,
                "V": V, "F": F,
                "mesh_rel": lib.repo_rel(mesh_path),
                "params": {"min_dihedral_deg": float(t_val)},
            })

        # 5) connected_components_filter: prefer naturally multi-component real OSS meshes,
        #    supplemented if needed by dual-copy real OSS assemblies (full mesh + offset 0.35x copy).
        n_cc = counts_by_algo["connected_components_filter"]
        cc_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
        used_cc_slugs: set[str] = set()
        for e in ordered:
            V_raw, F_raw = raw_cache[e["slug"]]
            V_main, F_main = _ref_connected_components_filter(V_raw, F_raw)
            if 0.15 <= len(F_main) / max(len(F_raw), 1) <= 0.95 and len(F_main) >= 24:
                # Verify unique strictly largest component
                cc_items.append((e, V_raw, F_raw))
                used_cc_slugs.add(e["slug"])
        # If more needed, create dual-component real OSS mesh (primary real OSS mesh + detached 0.35x satellite copy of a slice)
        for e in ordered:
            if len(cc_items) >= n_cc:
                break
            if e["slug"] in used_cc_slugs:
                continue
            V1, F1 = clean_cache[e["slug"]]
            V1, F1 = _ref_connected_components_filter(V1, F1)
            if len(F1) < 30:
                continue
            # Take top 35% faces of a real OSS copy shifted cleanly outside the primary bbox
            tri_z = (V1[F1[:, 0], 2] + V1[F1[:, 1], 2] + V1[F1[:, 2], 2]) / 3.0
            med_z = float(np.percentile(tri_z, 68))
            F2_raw = F1[tri_z >= med_z]
            if len(F2_raw) < 12 or len(F2_raw) >= int(len(F1) * 0.7):
                continue
            u2, inv2 = np.unique(F2_raw.ravel(), return_inverse=True)
            V2 = V1[u2] * 0.38 + np.array([1.35, 0.35, 0.25], dtype=np.float32)[None, :]
            F2 = inv2.reshape(-1, 3).astype(np.int32) + len(V1)
            V_comb = np.vstack([V1, V2]).astype(np.float32)
            F_comb = np.vstack([F1, F2]).astype(np.int32)
            cc_items.append((e, V_comb, F_comb))
            used_cc_slugs.add(e["slug"])

        for i in range(n_cc):
            e, V_cc, F_cc = cc_items[i % len(cc_items)]
            mesh_path = out_mesh_dir / f"hm_cc_{i:02d}_{e['slug']}.obj"
            lib.save_obj(mesh_path, V_cc, F_cc)
            tasks.append({
                "algo": "connected_components_filter",
                "idx": i,
                "entry": e,
                "V": V_cc, "F": F_cc,
                "mesh_rel": lib.repo_rel(mesh_path),
                "params": {},
            })

        def _make_one(t: dict[str, Any]) -> dict[str, Any]:
            algo = t["algo"]
            i = t["idx"]
            e = t["entry"]
            V, F = t["V"], t["F"]
            st = lib.mesh_stats(V, F)
            Vn, Fn = lib.normalize_mesh(V, F, target_extent=1.65)
            views = lib.render_mesh_multiview(Vn, Fn, shown_views, size=256, base_color=(0.42, 0.54, 0.72))
            sheet = lib.make_multiview_sheet(views, ["iso", "front"], grid=(1, 2))
            img_path = out_img_dir / f"{algo}_{i:02d}_{e['slug']}.png"
            sheet.save(img_path, optimize=True)

            desc, thinking, code = _algo_code_and_thinking(algo, t["params"], st)
            user_text = (
                f"The attached 1x2 studio render (ISO + FRONT) shows the real OSS 3D triangle mesh `{e['oss_file']}` "
                f"(from `{e['oss_repo']}`, license `{e['oss_license']}`).\n"
                f"Input mesh summary: `V` has {st['num_vertices']} vertices, `F` has {st['num_faces']} triangles, "
                f"bounding box `min={st['bbox_min']}`, `max={st['bbox_max']}`.\n\n"
                f"Algorithm task (`{algo}`):\n{desc}\n\n"
                f"Return only executable Python code."
            )
            return lib.make_3d_row(
                row_id=f"w26a_hmesh_{split}_{algo}_{i:02d}_{e['slug']}",
                split=split,
                family="hard-mesh-algorithms",
                track="hard-mesh-algorithms",
                task_type=algo,
                oss_repo=e["oss_repo"],
                oss_license=e["oss_license"],
                oss_file=e["oss_file"],
                oss_commit=e["oss_commit"],
                image_paths=[lib.repo_rel(img_path)],
                system_prompt=HARD_MESH_ALGO_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=_make_assistant_parts(thinking, code),  # type: ignore[arg-type]
                verifier={
                    "kind": "hard_mesh_algorithm",
                    "algo": algo,
                    "mesh_obj": t["mesh_rel"],
                    "params": t["params"],
                    "gt_code": code,
                },
                meta={
                    "slug": e["slug"],
                    "algo": algo,
                    "num_vertices": st["num_vertices"],
                    "num_faces": st["num_faces"],
                },
            )

        rows = lib.run_parallel(_make_one, tasks, max_workers=max_workers)
        return self_verify_wave26a_rows(rows, max_workers=max_workers)

    train_counts = {
        "laplacian_smooth_pinned": 8,
        "area_weighted_normals_and_gaussian_curvature": 7,
        "ray_mesh_intersect": 7,
        "extract_sharp_crease_edges": 7,
        "connected_components_filter": 7,
    }
    eval_counts = {
        "laplacian_smooth_pinned": 3,
        "area_weighted_normals_and_gaussian_curvature": 3,
        "ray_mesh_intersect": 3,
        "extract_sharp_crease_edges": 3,
        "connected_components_filter": 2,
    }
    train_rows = _build_split("train", _REPO_ROOT / "runs" / "wave24-3d-modeling" / "meshes_manifest.json", train_counts)
    eval_rows = _build_split("eval", _REPO_ROOT / "runs" / "3d-model-bench-v1" / "meshes_manifest.json", eval_counts)
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Unified Sandboxed Deterministic Verifier (`verify_wave26a_prediction`)
# ---------------------------------------------------------------------------

_HARD_MESH_ALLOWED_MODS: dict[str, Any] = {
    "numpy": np,
    "np": np,
    "math": math,
    "scipy": scipy,
    "collections": __import__("collections"),
    "heapq": heapq,
}


def _hard_mesh_safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root not in _HARD_MESH_ALLOWED_MODS:
        raise ImportError(f"Import not permitted in hard mesh sandbox: {name!r}")
    return __import__(name, globals_, locals_, fromlist, level)


def eval_hard_mesh_script(prediction: Any) -> dict[str, Any]:
    src = _extract_code(prediction)
    if not src:
        raise ValueError("Empty code prediction")
    if w24b._FORBIDDEN_RE.search(src):
        raise ValueError("Forbidden identifier in candidate hard mesh code")
    builtins_copy = dict(w24b._SAFE_BUILTINS)
    builtins_copy["__import__"] = _hard_mesh_safe_import
    ns: dict[str, Any] = {
        "__builtins__": builtins_copy,
        "np": np,
        "numpy": np,
        "math": math,
        "scipy": scipy,
        "deque": deque,
        "heapq": heapq,
    }
    exec(compile(src, "<wave26a_hard_mesh>", "exec"), ns, ns)
    return ns


def _count_components(V: np.ndarray, F: np.ndarray) -> int:
    parent = list(range(len(V)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in F:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        parent[rb] = ra
        parent[rc] = ra
    roots = {find(int(tri[0])) for tri in F}
    return len(roots)


def _dirichlet_energy(V: np.ndarray, F: np.ndarray) -> float:
    V64 = np.asarray(V, dtype=np.float64)
    edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue = np.unique(edges, axis=0)
    diff = V64[ue[:, 0]] - V64[ue[:, 1]]
    return float(np.sum(diff * diff))


def verify_wave26a_prediction(row: dict[str, Any], pred_text: Any = None) -> dict[str, Any]:
    """Deterministically verify any Wave 26A prediction across all 3 tracks."""
    prediction = pred_text if pred_text is not None else row["messages"][-1]["content"]
    v = row["verifier"]
    kind = v["kind"]

    # Track 1: vision-only CAD / SDF -> delegate cleanly to wave24_3d_lib.verify_3d_prediction
    if kind in ("cad_csg_multiview", "sdf_program_multiview"):
        code_str = _extract_code(prediction)
        if not code_str:
            return {"passed": False, "score": 0.0, "reason": "empty_code"}
        return lib.verify_3d_prediction(row, pred_text=code_str)

    # Track 2: blind-trimesh-csg-edit (vision-only calibrated tolerances + strict unedited rejection!)
    if kind == "blind_trimesh_csg_edit":
        try:
            ns = w24b.eval_native_3d_script(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"exec_error:{type(exc).__name__}:{exc}"}
        if "build_cad_assembly" not in ns or not callable(ns["build_cad_assembly"]):
            return {"passed": False, "score": 0.0, "reason": "missing_build_cad_assembly"}

        in_mesh = w24b._load_clean_watertight(lib.resolve_repo_path(v["mesh_obj"]))
        try:
            pred_mesh = ns["build_cad_assembly"](in_mesh.copy())
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"runtime_error:{type(exc).__name__}:{exc}"}
        if not isinstance(pred_mesh, trimesh.Trimesh):
            return {"passed": False, "score": 0.0, "reason": "non_trimesh_output"}
        if len(pred_mesh.faces) == 0 or not np.isfinite(pred_mesh.vertices).all():
            return {"passed": False, "score": 0.0, "reason": "empty_or_nonfinite_mesh"}
        if not pred_mesh.is_watertight or not pred_mesh.is_volume or float(pred_mesh.volume) <= 1e-5:
            return {"passed": False, "score": 0.0, "reason": "non_watertight_or_non_volume"}

        # Explicitly reject unedited input mesh!
        vol_diff_in = abs(float(pred_mesh.volume) - float(in_mesh.volume)) / max(float(in_mesh.volume), 1e-6)
        cd_in = w24b._chamfer_trimesh(pred_mesh, in_mesh, n_pts=1024, seed=19)
        if vol_diff_in < 0.015 and cd_in < 0.01:
            return {"passed": False, "score": 0.0, "reason": "unedited_input_mesh"}

        gt_ns = w24b.eval_native_3d_script(v["gt_code"])
        gt_mesh = gt_ns["build_cad_assembly"](in_mesh.copy())

        gt_vol = float(gt_mesh.volume)
        gt_area = float(gt_mesh.area)
        pr_vol = float(pred_mesh.volume)
        pr_area = float(pred_mesh.area)
        vol_rel_err = abs(pr_vol - gt_vol) / max(abs(gt_vol), 1e-6)
        area_rel_err = abs(pr_area - gt_area) / max(abs(gt_area), 1e-6)
        vol_ok = abs(pr_vol - gt_vol) <= max(float(v.get("max_vol_rel_err", 0.08)) * abs(gt_vol), 2e-3)
        area_ok = abs(pr_area - gt_area) <= max(float(v.get("max_area_rel_err", 0.08)) * abs(gt_area), 4e-3)
        bbox_err = float(np.max(np.abs(pred_mesh.bounds - gt_mesh.bounds)))
        bbox_ok = bbox_err <= float(v.get("max_bbox_err", 0.06))

        cd = w24b._chamfer_trimesh(pred_mesh, gt_mesh, n_pts=4096, seed=17)
        max_cd = float(v.get("max_chamfer", 0.06))
        cd_ok = cd <= max_cd

        views_spec = [(str(it[0]), float(it[1]), float(it[2]), float(it[3])) for it in v["eval_views"]]
        render_size = int(v.get("render_size", 192))
        base_color = tuple(float(c) for c in v.get("base_color", [0.30, 0.58, 0.78]))
        pv = w24b._render_trimesh_views(pred_mesh, views_spec, size=render_size, base_color=base_color)
        gv = w24b._render_trimesh_views(gt_mesh, views_spec, size=render_size, base_color=base_color)
        mv = lib.multiview_ssim_and_iou(pv, gv)

        passed = (
            vol_ok
            and area_ok
            and bbox_ok
            and cd_ok
            and mv["mean_ssim"] >= float(v.get("min_ssim", 0.90))
            and mv["mean_iou"] >= float(v.get("min_iou", 0.86))
        )
        inv_score = (int(vol_ok) + int(area_ok) + int(bbox_ok)) / 3.0
        cd_score = max(0.0, 1.0 - cd / max(max_cd * 3.0, 0.12))
        score = 0.45 * mv["mean_ssim"] + 0.25 * mv["mean_iou"] + 0.15 * cd_score + 0.15 * inv_score
        return {
            "passed": bool(passed),
            "score": round(float(score), 6),
            "watertight": True,
            "vol_rel_err": round(vol_rel_err, 6),
            "area_rel_err": round(area_rel_err, 6),
            "bbox_err": round(bbox_err, 6),
            "chamfer_3d": round(cd, 6),
            "mean_ssim": mv["mean_ssim"],
            "mean_iou": mv["mean_iou"],
        }

    # Track 3: hard-mesh-algorithms
    if kind == "hard_mesh_algorithm":
        algo = v["algo"]
        params = v.get("params", {})
        V_in, F_in = lib.load_obj(lib.resolve_repo_path(v["mesh_obj"]))
        try:
            ns = eval_hard_mesh_script(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"exec_error:{type(exc).__name__}:{exc}"}

        if algo not in ns or not callable(ns[algo]):
            return {"passed": False, "score": 0.0, "reason": f"missing_{algo}"}

        try:
            if algo == "laplacian_smooth_pinned":
                lam = float(params["lam"])
                iters = int(params["iterations"])
                res = ns[algo](V_in.copy(), F_in.copy(), lam, iters)
                Vp, Fp = np.asarray(res[0], dtype=np.float32), np.asarray(res[1], dtype=np.int32)
                Vg, Fg = _ref_laplacian_smooth_pinned(V_in, F_in, lam, iters)
                if Vp.shape != Vg.shape or Fp.shape != Fg.shape or not np.isfinite(Vp).all():
                    return {"passed": False, "score": 0.0, "reason": "bad_shape_or_nonfinite"}
                if not np.array_equal(Fp, Fg):
                    return {"passed": False, "score": 0.0, "reason": "faces_modified"}
                # Identify boundary vertices explicitly
                edges = np.sort(np.vstack([F_in[:, [0, 1]], F_in[:, [1, 2]], F_in[:, [2, 0]]]), axis=1)
                ue, cnts = np.unique(edges, axis=0, return_counts=True)
                bnd_v = np.unique(ue[cnts == 1].ravel())
                bnd_drift = float(np.max(np.abs(Vp[bnd_v] - V_in[bnd_v]))) if len(bnd_v) > 0 else 0.0
                max_err = float(np.max(np.abs(Vp.astype(np.float64) - Vg.astype(np.float64))))
                e_in = _dirichlet_energy(V_in, F_in)
                e_out = _dirichlet_energy(Vp, Fp)
                moved = float(np.max(np.abs(Vp - V_in))) > 1e-4
                bnd_ok = bnd_drift <= 1e-5
                err_ok = max_err <= 2e-4
                energy_ok = e_out < e_in
                passed = bnd_ok and err_ok and energy_ok and moved
                score = (int(bnd_ok) + int(err_ok) + int(energy_ok) + int(moved)) / 4.0
                return {
                    "passed": bool(passed),
                    "score": round(score, 6),
                    "max_vertex_err": round(max_err, 7),
                    "boundary_drift": round(bnd_drift, 7),
                    "energy_reduced": energy_ok,
                }

            if algo == "area_weighted_normals_and_gaussian_curvature":
                out = ns[algo](V_in.copy(), F_in.copy())
                ref = _ref_normals_and_gaussian_curvature(V_in, F_in)
                if not isinstance(out, dict):
                    return {"passed": False, "score": 0.0, "reason": "non_dict_output"}
                vn_p = np.asarray(out.get("vertex_normals"), dtype=np.float64)
                k_p = np.asarray(out.get("gaussian_curvature"), dtype=np.float64)
                vn_g = ref["vertex_normals"]
                k_g = ref["gaussian_curvature"]
                if vn_p.shape != vn_g.shape or k_p.shape != k_g.shape:
                    return {"passed": False, "score": 0.0, "reason": "bad_output_shapes"}
                if not (np.isfinite(vn_p).all() and np.isfinite(k_p).all()):
                    return {"passed": False, "score": 0.0, "reason": "non_finite_output"}
                vn_norms = np.linalg.norm(vn_p, axis=1)
                active_n = np.linalg.norm(vn_g, axis=1) > 0.5
                unit_ok = float(np.max(np.abs(vn_norms[active_n] - 1.0))) <= 1e-3 if np.any(active_n) else True
                cos_sim = float(np.mean(np.sum(vn_p[active_n] * vn_g[active_n], axis=1))) if np.any(active_n) else 1.0
                vn_err = float(np.max(np.abs(vn_p - vn_g)))
                k_err = float(np.max(np.abs(k_p - k_g)))
                tot_k_ok = abs(float(out.get("total_gaussian_curvature", 9e9)) - ref["total_gaussian_curvature"]) <= 1e-3
                chi_ok = int(out.get("euler_characteristic", -999999)) == ref["euler_characteristic"]
                gb_val = float(out.get("gauss_bonnet_residual", 9e9))
                gb_ok = gb_val <= 1e-3 and abs(float(np.sum(k_p)) - 2.0 * math.pi * ref["euler_characteristic"]) <= 1e-3
                vn_ok = unit_ok and cos_sim >= 0.9995 and vn_err <= 2e-3
                k_ok = k_err <= 2e-3
                checks = [vn_ok, k_ok, tot_k_ok, chi_ok, gb_ok]
                return {
                    "passed": all(checks),
                    "score": round(sum(checks) / len(checks), 6),
                    "vn_max_err": round(vn_err, 6),
                    "k_max_err": round(k_err, 6),
                    "gauss_bonnet_residual": round(gb_val, 7),
                    "euler_characteristic": ref["euler_characteristic"],
                }

            if algo == "ray_mesh_intersect":
                O = np.asarray(params["origins"], dtype=np.float64)
                D = np.asarray(params["dirs"], dtype=np.float64)
                res = ns[algo](V_in.copy(), F_in.copy(), O.copy(), D.copy())
                pt = np.asarray(res[0], dtype=np.float64).ravel()
                pf = np.asarray(res[1], dtype=np.int32).ravel()
                gt_t, gt_f = _ref_ray_mesh_intersect(V_in, F_in, O, D)
                if pt.shape != gt_t.shape or pf.shape != gt_f.shape:
                    return {"passed": False, "score": 0.0, "reason": "bad_ray_output_shape"}
                gt_miss = np.isinf(gt_t)
                pr_miss = np.isinf(pt)
                miss_ok = bool(np.array_equal(gt_miss, pr_miss)) and bool(np.all(pf[gt_miss] == -1))
                hit_mask = ~gt_miss
                if np.any(hit_mask):
                    t_err = float(np.max(np.abs(pt[hit_mask] - gt_t[hit_mask]))) if not np.any(pr_miss[hit_mask]) else 1e6
                    f_match = float(np.mean(pf[hit_mask] == gt_f[hit_mask]))
                else:
                    t_err = 0.0
                    f_match = 1.0
                t_ok = t_err <= 2e-4
                f_ok = f_match == 1.0
                passed = miss_ok and t_ok and f_ok
                score = (int(miss_ok) + int(t_ok) + f_match) / 3.0
                return {
                    "passed": bool(passed),
                    "score": round(float(score), 6),
                    "miss_ok": miss_ok,
                    "max_t_err": round(min(t_err, 999.0), 7),
                    "face_acc": round(f_match, 6),
                }

            if algo == "extract_sharp_crease_edges":
                thresh = float(params["min_dihedral_deg"])
                out = ns[algo](V_in.copy(), F_in.copy(), thresh)
                ref = _ref_extract_sharp_creases(V_in, F_in, thresh)
                if not isinstance(out, dict):
                    return {"passed": False, "score": 0.0, "reason": "non_dict_output"}
                raw_edges = out.get("sharp_edges")
                if raw_edges is None:
                    return {"passed": False, "score": 0.0, "reason": "missing_sharp_edges"}
                pred_set = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in raw_edges}
                gt_set = {(int(e[0]), int(e[1])) for e in ref["sharp_edges"]}
                inter = len(pred_set & gt_set)
                union_n = len(pred_set | gt_set)
                edge_iou = 1.0 if union_n == 0 else inter / union_n
                edges_exact = pred_set == gt_set
                cnt_ok = int(out.get("num_sharp_edges", -1)) == int(ref["num_sharp_edges"])
                bnd_ok = int(out.get("num_boundary_edges", -1)) == int(ref["num_boundary_edges"])
                dih_ok = abs(float(out.get("max_dihedral_deg", -999.0)) - float(ref["max_dihedral_deg"])) <= 0.15
                passed = edges_exact and cnt_ok and bnd_ok and dih_ok
                score = 0.5 * edge_iou + 0.5 * ((int(cnt_ok) + int(bnd_ok) + int(dih_ok)) / 3.0)
                return {
                    "passed": bool(passed),
                    "score": round(float(score), 6),
                    "edge_iou": round(edge_iou, 6),
                    "cnt_ok": cnt_ok,
                    "bnd_ok": bnd_ok,
                    "dih_ok": dih_ok,
                }

            if algo == "connected_components_filter":
                res = ns[algo](V_in.copy(), F_in.copy())
                Vp, Fp = np.asarray(res[0], dtype=np.float32), np.asarray(res[1], dtype=np.int32)
                Vg, Fg = _ref_connected_components_filter(V_in, F_in)
                if Vp.ndim != 2 or Vp.shape[1] != 3 or Fp.ndim != 2 or Fp.shape[1] != 3 or len(Fp) == 0:
                    return {"passed": False, "score": 0.0, "reason": "bad_mesh_shapes"}
                if Fp.min() < 0 or Fp.max() >= len(Vp) or not np.isfinite(Vp).all():
                    return {"passed": False, "score": 0.0, "reason": "invalid_indices_or_nonfinite"}
                no_unused = int(len(np.unique(Fp.ravel()))) == int(len(Vp))
                n_comp = _count_components(Vp, Fp)
                single_comp = n_comp == 1
                counts_ok = len(Vp) == len(Vg) and len(Fp) == len(Fg)
                st_p = lib.mesh_stats(Vp, Fp)
                st_g = lib.mesh_stats(Vg, Fg)
                area_ok = abs(st_p["surface_area"] - st_g["surface_area"]) <= max(1e-3 * st_g["surface_area"], 1e-4)
                bbox_err = float(
                    max(
                        np.max(np.abs(np.asarray(st_p["bbox_min"]) - np.asarray(st_g["bbox_min"]))),
                        np.max(np.abs(np.asarray(st_p["bbox_max"]) - np.asarray(st_g["bbox_max"]))),
                    )
                )
                bbox_ok = bbox_err <= 1e-4
                pts_p = lib.sample_mesh_surface(Vp, Fp, n_points=1024, seed=17)
                pts_g = lib.sample_mesh_surface(Vg, Fg, n_points=1024, seed=17)
                # Note: vertex permutation yields slightly different RNG face order if F is permuted; check exact sorted vertex set!
                vp_sorted = np.sort(np.round(Vp.astype(np.float64), 5), axis=0)
                vg_sorted = np.sort(np.round(Vg.astype(np.float64), 5), axis=0)
                vert_match = (vp_sorted.shape == vg_sorted.shape) and float(np.max(np.abs(vp_sorted - vg_sorted))) <= 1e-4
                cd = lib.chamfer_distance_3d(pts_p, pts_g)
                geom_ok = vert_match or cd <= 0.015
                checks = [no_unused, single_comp, counts_ok, area_ok, bbox_ok, geom_ok]
                return {
                    "passed": all(checks),
                    "score": round(sum(checks) / len(checks), 6),
                    "num_components": n_comp,
                    "no_unused_vertices": no_unused,
                    "counts_ok": counts_ok,
                    "area_ok": area_ok,
                    "vert_match": vert_match,
                }
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"runtime_error:{type(exc).__name__}:{exc}"}

        raise ValueError(f"Unknown hard mesh algo: {algo!r}")

    raise ValueError(f"Unknown Wave 26A verifier kind: {kind!r}")


def self_verify_wave26a_rows(rows: list[dict[str, Any]], max_workers: int = 8) -> list[dict[str, Any]]:
    def _check_one(row: dict[str, Any]) -> dict[str, Any]:
        res = verify_wave26a_prediction(row)
        row["verifier"]["self_check_passed"] = bool(res.get("passed")) and float(res.get("score", 0.0)) >= 0.98
        row["verifier"]["self_check_score"] = float(res.get("score", 0.0))
        row["verifier"]["self_check_details"] = res
        return row

    return lib.run_parallel(_check_one, rows, max_workers=max_workers)


# ---------------------------------------------------------------------------
# Negative Checks, Prompt-Leak Check, Cross-Wave Repo Audit, & Dry-Run
# ---------------------------------------------------------------------------

def run_negative_checks(eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert 100% rejection on unedited, naive, wrong-primitive, or corrupted predictions across every verifier & algo."""
    samples: dict[str, dict[str, Any]] = {}
    for r in eval_rows:
        k = r["verifier"]["kind"]
        key = f"{k}:{r['verifier']['algo']}" if k == "hard_mesh_algorithm" else k
        if key not in samples:
            samples[key] = r

    results: dict[str, Any] = {}
    all_rejected = True

    for key, row in sorted(samples.items()):
        tests: list[tuple[str, str]] = []
        if key == "cad_csg_multiview":
            tests = [
                ("wrong_primitive_sphere", "def build_model():\n    return sphere(0.35)"),
                ("shifted_wrong_box", "def build_model():\n    return translate(box(0.5), (0.5, 0.5, 0.5))"),
                ("syntax_error", "def build_model(:\n    return box(1.0)"),
                ("forbidden_call", "def build_model():\n    open('/etc/passwd')\n    return box(1.0)"),
            ]
        elif key == "sdf_program_multiview":
            tests = [
                ("wrong_sdf_sphere", "import torch\ndef sdf(p):\n    return torch.linalg.norm(p, dim=-1) - 0.30"),
                ("nan_sdf", "import torch\ndef sdf(p):\n    return torch.full(p.shape[:-1], float('nan'))"),
                ("constant_outside", "import torch\ndef sdf(p):\n    return torch.ones(p.shape[:-1])"),
            ]
        elif key == "blind_trimesh_csg_edit":
            tests = [
                ("unedited_input_mesh", "def build_cad_assembly(mesh):\n    return mesh"),
                ("wrong_primitive_box", "import trimesh\ndef build_cad_assembly(mesh):\n    return trimesh.creation.box([0.2, 0.2, 0.2])"),
                ("non_watertight_mesh", "import trimesh\ndef build_cad_assembly(mesh):\n    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[:-4], process=False)"),
                ("forbidden_open", "def build_cad_assembly(mesh):\n    open('/etc/passwd')\n    return mesh"),
            ]
        elif key == "hard_mesh_algorithm:laplacian_smooth_pinned":
            tests = [
                ("identity_noop", "def laplacian_smooth_pinned(V, F, lam=0.35, iterations=5):\n    return V, F"),
                (
                    "unpinned_boundary_smooth",
                    "import numpy as np\ndef laplacian_smooth_pinned(V, F, lam=0.35, iterations=5):\n"
                    "    V = np.asarray(V, dtype=np.float64).copy()\n"
                    "    edges = np.unique(np.sort(np.vstack([F[:,[0,1]], F[:,[1,2]], F[:,[2,0]]]), axis=1), axis=0)\n"
                    "    deg = np.zeros(len(V))\n    np.add.at(deg, edges[:,0], 1); np.add.at(deg, edges[:,1], 1)\n"
                    "    for _ in range(iterations):\n"
                    "        s = np.zeros_like(V); np.add.at(s, edges[:,0], V[edges[:,1]]); np.add.at(s, edges[:,1], V[edges[:,0]])\n"
                    "        V = (1-lam)*V + lam*(s / np.maximum(deg[:,None], 1.0))\n"
                    "    return V.astype(np.float32), F",
                ),
            ]
        elif key == "hard_mesh_algorithm:area_weighted_normals_and_gaussian_curvature":
            tests = [
                (
                    "zero_normals_and_curvature",
                    "import numpy as np\ndef area_weighted_normals_and_gaussian_curvature(V, F):\n"
                    "    return {'vertex_normals': np.zeros_like(V), 'gaussian_curvature': np.zeros(len(V)), 'total_gaussian_curvature': 0.0, 'euler_characteristic': 0, 'gauss_bonnet_residual': 0.0}",
                ),
                (
                    "constant_z_normals_wrong_k",
                    "import numpy as np\ndef area_weighted_normals_and_gaussian_curvature(V, F):\n"
                    "    n = np.tile([0.0, 0.0, 1.0], (len(V), 1))\n"
                    "    return {'vertex_normals': n, 'gaussian_curvature': np.ones(len(V)), 'total_gaussian_curvature': float(len(V)), 'euler_characteristic': 2, 'gauss_bonnet_residual': 99.0}",
                ),
            ]
        elif key == "hard_mesh_algorithm:ray_mesh_intersect":
            tests = [
                (
                    "all_misses",
                    "import numpy as np\ndef ray_mesh_intersect(V, F, origins, dirs):\n"
                    "    return np.full(len(origins), np.inf), np.full(len(origins), -1, dtype=np.int32)",
                ),
                (
                    "zero_t_face_zero",
                    "import numpy as np\ndef ray_mesh_intersect(V, F, origins, dirs):\n"
                    "    return np.zeros(len(origins)), np.zeros(len(origins), dtype=np.int32)",
                ),
            ]
        elif key == "hard_mesh_algorithm:extract_sharp_crease_edges":
            tests = [
                (
                    "empty_edges",
                    "def extract_sharp_crease_edges(V, F, min_dihedral_deg=30.0):\n"
                    "    return {'sharp_edges': [], 'num_sharp_edges': 0, 'num_boundary_edges': 0, 'max_dihedral_deg': 0.0}",
                ),
                (
                    "all_edges_ignoring_threshold",
                    "import numpy as np\ndef extract_sharp_crease_edges(V, F, min_dihedral_deg=30.0):\n"
                    "    ue = np.unique(np.sort(np.vstack([F[:,[0,1]], F[:,[1,2]], F[:,[2,0]]]), axis=1), axis=0)\n"
                    "    return {'sharp_edges': ue.tolist(), 'num_sharp_edges': len(ue), 'num_boundary_edges': 0, 'max_dihedral_deg': 180.0}",
                ),
            ]
        elif key == "hard_mesh_algorithm:connected_components_filter":
            tests = [
                ("identity_unedited_multi_comp", "def connected_components_filter(V, F):\n    return V, F"),
                (
                    "uncompacted_vertices",
                    "import numpy as np\ndef connected_components_filter(V, F):\n    return V, F[:10]",
                ),
            ]

        cases = []
        for label, bad_pred in tests:
            res = verify_wave26a_prediction(row, pred_text=bad_pred)
            rej = not bool(res.get("passed"))
            if not rej:
                all_rejected = False
            cases.append({"case": label, "rejected": rej, "score": res.get("score"), "reason": res.get("reason", "")})
        results[key] = {"row_id": row["id"], "all_rejected": all(c["rejected"] for c in cases), "cases": cases}

    return {"all_negative_tests_rejected": all_rejected, "per_kind": results}


def _check_blind_prompt_leaks(rows: list[dict[str, Any]]) -> list[str]:
    """Assert zero exact coordinate/primitive/parameter leakage in Track 1 and Track 2 user prompts."""
    leaks: list[str] = []
    dsl_call_re = re.compile(
        r"\b(rounded_box|cylinder|cone|torus|capsule|octahedron|prism|slab|extrude_polygon|"
        r"extrude_rect|repeat_polar|smooth_union|trimesh\.creation|apply_translation|icosphere)\s*\("
    )
    # Allowed numbers in Track 1 prompts: 2x2, 3D, [-0.8, 0.8]^3, 0.50
    for row in rows:
        track = row["track"]
        user_blocks = row["messages"][1]["content"]
        text = " ".join(str(b.get("text", "")) for b in user_blocks if isinstance(b, dict) and b.get("type") == "text")
        if track == "vision-only-3d-cad":
            if dsl_call_re.search(text):
                leaks.append(f"{row['id']}:dsl_call_in_prompt")
            # Ensure no decimal numbers other than 0.8 and 0.50
            decs = [m for m in re.findall(r"\b\d+\.\d+\b", text) if m not in ("0.8", "0.50")]
            if decs:
                leaks.append(f"{row['id']}:decimal_leak:{decs}")
        elif track == "blind-trimesh-csg-edit":
            if dsl_call_re.search(text):
                leaks.append(f"{row['id']}:dsl_call_in_prompt")
            # Strip the explicitly allowed input bounds/extents/centroid line before checking secret recipe params
            cleaned = re.sub(r"- Input mesh geometry:.*\n", "", text)
            for snum in row.get("meta", {}).get("secret_nums", []):
                if snum in cleaned:
                    leaks.append(f"{row['id']}:secret_param_leak:{snum}")
    return leaks


def _audit_split(
    split: str,
    rows: list[dict[str, Any]],
    *,
    other_split_repos: set[str],
    cross_wave_forbidden_repos: set[str],
) -> dict[str, Any]:
    expected_prefix = f"runs/wave26a-hairy-3d/assets/{split}/"
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    missing_images: list[str] = []
    bad_images: list[str] = []
    cross_split_assets: list[str] = []
    missing_thinking: list[str] = []
    failed_self_checks: list[dict[str, Any]] = []

    track_counts: Counter[str] = Counter()
    track_pass: Counter[str] = Counter()
    repo_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    verifier_counts: Counter[str] = Counter()
    algo_counts: Counter[str] = Counter()
    unique_imgs: set[str] = set()

    for row in rows:
        rid = row["id"]
        if rid in seen_ids:
            dup_ids.append(rid)
        seen_ids.add(rid)

        track = row["track"]
        track_counts[track] += 1
        repo_counts[row["oss_repo"]] += 1
        license_counts[row["oss_license"]] += 1
        vkind = row["verifier"]["kind"]
        verifier_counts[vkind] += 1
        if vkind == "hard_mesh_algorithm":
            algo_counts[row["verifier"]["algo"]] += 1

        asst = row["messages"][-1]["content"]
        has_think = isinstance(asst, list) and any(
            isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking", "")).strip() for p in asst
        )
        if not has_think:
            missing_thinking.append(rid)

        if row["verifier"].get("self_check_passed"):
            track_pass[track] += 1
        else:
            failed_self_checks.append({
                "id": rid,
                "score": row["verifier"].get("self_check_score"),
                "details": row["verifier"].get("self_check_details"),
            })

        for rel_p in row.get("image_paths", []):
            unique_imgs.add(rel_p)
            if not rel_p.startswith(expected_prefix):
                cross_split_assets.append(f"{rid}:{rel_p}")
            abs_p = lib.resolve_repo_path(rel_p)
            if not abs_p.is_file():
                missing_images.append(rel_p)
            else:
                try:
                    with Image.open(abs_p) as im:
                        im.verify()
                except Exception as exc:
                    bad_images.append(f"{rel_p}:{exc}")

    overlap_other = sorted(set(repo_counts.keys()) & other_split_repos)
    overlap_cross_wave = sorted(set(repo_counts.keys()) & cross_wave_forbidden_repos)
    prompt_leaks = _check_blind_prompt_leaks(rows)

    passed = (
        len(dup_ids) == 0
        and len(missing_images) == 0
        and len(bad_images) == 0
        and len(cross_split_assets) == 0
        and len(missing_thinking) == 0
        and len(failed_self_checks) == 0
        and len(overlap_other) == 0
        and len(overlap_cross_wave) == 0
        and len(prompt_leaks) == 0
    )
    return {
        "split": split,
        "audit_passed": passed,
        "total_rows": len(rows),
        "unique_oss_repos": len(repo_counts),
        "oss_repos": sorted(repo_counts.keys()),
        "repo_overlap_with_other_split": overlap_other,
        "repo_overlap_with_other_wave_opposite_split": overlap_cross_wave,
        "blind_prompt_leaks": prompt_leaks,
        "unique_images": len(unique_imgs),
        "per_track": {
            t: {
                "count": track_counts[t],
                "self_check_passed": track_pass[t],
                "pass_rate": round(track_pass[t] / max(track_counts[t], 1), 6),
            }
            for t in sorted(track_counts.keys())
        },
        "per_hard_mesh_algo": dict(sorted(algo_counts.items())),
        "per_repo": dict(sorted(repo_counts.items())),
        "per_license": dict(sorted(license_counts.items())),
        "per_verifier_kind": dict(sorted(verifier_counts.items())),
        "errors": {
            "duplicate_ids": dup_ids,
            "missing_images": missing_images,
            "bad_images": bad_images,
            "cross_split_assets": cross_split_assets,
            "missing_thinking": missing_thinking,
            "failed_self_checks": failed_self_checks,
        },
    }


def _load_existing_wave_repos() -> tuple[set[str], set[str]]:
    """Load exact train and eval repo sets from Wave 24 / 3DModelBench v1 / Wave 24B audits."""
    existing_train: set[str] = set()
    existing_eval: set[str] = set()
    for p in (_REPO_ROOT / "runs" / "wave24-3d-modeling" / "audit.json",):
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            existing_train.update(doc.get("oss_repos", []))
    for p in (_REPO_ROOT / "runs" / "3d-model-bench-v1" / "audit.json",):
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            existing_eval.update(doc.get("oss_repos", []))
    w24b_audit = _REPO_ROOT / "runs" / "wave24b-native-3d" / "audit.json"
    if w24b_audit.is_file():
        doc = json.loads(w24b_audit.read_text(encoding="utf-8"))
        existing_train.update(doc.get("train", {}).get("oss_repos", []))
        existing_eval.update(doc.get("eval", {}).get("oss_repos", []))
    return existing_train, existing_eval


def build_all(max_workers: int = 8, skip_dry_run: bool = False) -> dict[str, Any]:
    t0 = time.time()
    print("[wave26a] Building Track 1 (vision-only-3d-cad: 40 train / 14 eval)...")
    t1_tr, t1_ev = build_track1_vision_only_cad(max_workers=max_workers)
    print(f"[wave26a] Track 1 done: train={len(t1_tr)}, eval={len(t1_ev)}")

    print("[wave26a] Building Track 2 (blind-trimesh-csg-edit: 36 train / 14 eval)...")
    t2_tr, t2_ev = build_track2_blind_csg_edit(max_workers=max_workers)
    print(f"[wave26a] Track 2 done: train={len(t2_tr)}, eval={len(t2_ev)}")

    print("[wave26a] Building Track 3 (hard-mesh-algorithms: 36 train / 14 eval)...")
    t3_tr, t3_ev = build_track3_hard_mesh_algorithms(max_workers=max_workers)
    print(f"[wave26a] Track 3 done: train={len(t3_tr)}, eval={len(t3_ev)}")

    if len(t1_tr) != 40 or len(t1_ev) != 14:
        raise RuntimeError(f"Track 1 count mismatch: train={len(t1_tr)}, eval={len(t1_ev)}")
    if len(t2_tr) != 36 or len(t2_ev) != 14:
        raise RuntimeError(f"Track 2 count mismatch: train={len(t2_tr)}, eval={len(t2_ev)}")
    if len(t3_tr) != 36 or len(t3_ev) != 14:
        raise RuntimeError(f"Track 3 count mismatch: train={len(t3_tr)}, eval={len(t3_ev)}")

    train_rows = t1_tr + t2_tr + t3_tr
    eval_rows = t1_ev + t2_ev + t3_ev

    lib.save_jsonl(TRAIN_JSONL, train_rows)
    lib.save_jsonl(EVAL_JSONL, eval_rows)

    print("[wave26a] Running negative verification checks...")
    neg = run_negative_checks(eval_rows)

    dry_run: dict[str, Any] | None = None
    if not skip_dry_run:
        print("[wave26a] Running TmlV0Renderer tokenization dry-run (local, zero API calls)...")
        dry_run = w24b.run_tml_renderer_dry_run(train_rows, eval_rows, model=DEFAULT_MODEL, max_ctx=65536)

    train_repos = {r["oss_repo"] for r in train_rows}
    eval_repos = {r["oss_repo"] for r in eval_rows}
    prev_train_repos, prev_eval_repos = _load_existing_wave_repos()

    train_audit = _audit_split(
        "train",
        train_rows,
        other_split_repos=eval_repos,
        cross_wave_forbidden_repos=prev_eval_repos,
    )
    eval_audit = _audit_split(
        "eval",
        eval_rows,
        other_split_repos=train_repos,
        cross_wave_forbidden_repos=prev_train_repos,
    )

    overall_ok = (
        train_audit["audit_passed"]
        and eval_audit["audit_passed"]
        and neg["all_negative_tests_rejected"]
        and (dry_run is None or dry_run["all_ok"])
    )
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall_audit_passed": overall_ok,
        "cross_wave_reference_repos": {
            "existing_train_repos": sorted(prev_train_repos),
            "existing_eval_repos": sorted(prev_eval_repos),
            "wave26a_train_vs_existing_eval_overlap": sorted(train_repos & prev_eval_repos),
            "wave26a_eval_vs_existing_train_overlap": sorted(eval_repos & prev_train_repos),
            "wave26a_train_vs_eval_overlap": sorted(train_repos & eval_repos),
        },
        "train": train_audit,
        "eval": eval_audit,
        "negative_verification": neg,
        "tml_renderer_dry_run": dry_run,
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit Wave 26A: Hairy Blind 3D & Advanced Mesh Processing.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-dry-run", action="store_true")
    args = parser.parse_args()

    audit = build_all(max_workers=args.workers, skip_dry_run=args.skip_dry_run)
    print(json.dumps({
        "overall_audit_passed": audit["overall_audit_passed"],
        "elapsed_sec": audit["elapsed_sec"],
        "train_total": audit["train"]["total_rows"],
        "train_per_track": audit["train"]["per_track"],
        "train_per_hard_mesh_algo": audit["train"]["per_hard_mesh_algo"],
        "eval_total": audit["eval"]["total_rows"],
        "eval_per_track": audit["eval"]["per_track"],
        "eval_per_hard_mesh_algo": audit["eval"]["per_hard_mesh_algo"],
        "cross_wave_overlaps": audit["cross_wave_reference_repos"],
        "blind_prompt_leaks": {
            "train": audit["train"]["blind_prompt_leaks"],
            "eval": audit["eval"]["blind_prompt_leaks"],
        },
        "all_negative_tests_rejected": audit["negative_verification"]["all_negative_tests_rejected"],
        "dry_run": audit["tml_renderer_dry_run"],
    }, indent=2))
    if not audit["overall_audit_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
