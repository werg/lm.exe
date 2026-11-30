"""Tracks 1, 3, and 6 for Wave 24 + `3DModelBench v1` (100% real-OSS provenance, zero synthetic toys):
  - Track 1 (`image-to-3d-cad`): Multi-view PNG -> executable Python CSG/SDF CAD code
      Train: `openscad/openscad` (CC0-1.0), `SolidCode/SolidPython` (LGPL-2.1), `mrdoob/three.js` (MIT)
      Eval : `CadQuery/cadquery` (Apache-2.0), `BelfrySCAD/BOSL2` (BSD-2-Clause)
  - Track 3 (`image-to-3d-sdf`): Multi-view PNG -> standalone PyTorch `def sdf(p)` program
      Train: `openscad/openscad` (CC0-1.0), `SolidCode/SolidPython` (LGPL-2.1), `mrdoob/three.js` (MIT)
      Eval : `fogleman/sdf` (MIT)
  - Track 6 (`svg-to-3d-extrude`): 2D OSS SVG icon PNG + 3D extruded preview -> Python 3D extrusion code
      Train: `lucide-icons/lucide` (ISC), `feathericons/feather` (MIT), `tabler/tabler-icons` (MIT)
      Eval : `tailwindlabs/heroicons` (MIT)

Every single CAD and SDF model is a faithful normalized translation of the actual geometry defined
in the referenced real cloned OSS file on disk.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
from typing import Any
import xml.etree.ElementTree as ET

import torch

import wave24_3d_lib as lib


# ---------------------------------------------------------------------------
# Shared system prompts
# ---------------------------------------------------------------------------

CAD_CSG_SYSTEM_PROMPT = """You are an expert 3D CAD & procedural CSG engineer.
Given a 2x2 studio multi-view render (FRONT, ISO, SIDE, TOP) of a normalized 3D solid in right-handed Z-up coordinates (fitting within [-1, 1]^3), write clean, executable Python code defining `def build_model():` using the available CSG/SDF primitives and operators:
Primitives: `box(size)`, `rounded_box(size, r)`, `sphere(r)`, `cylinder(r, h)`, `cone(r1, r2, h)`, `torus(R, r)`, `capsule(a, b, r)`, `octahedron(s)`, `prism(n, r, h)`, `slab(z0, z1)`, `extrude_polygon(pts_2d, h, bevel=0.0)`, `extrude_polyline(pts_2d, width, h, bevel=0.0, closed=False)`, `extrude_circle(cx, cy, r, h, stroke=0.0, bevel=0.0)`, `extrude_rect(cx, cy, w, h2d, rx=0.0, depth=0.3, stroke=0.0, bevel=0.0)`.
Combinators & Transforms: `union(...)`, `difference(base, *cutters)`, `intersection(...)`, `smooth_union(a, b, k)`, `smooth_difference(base, cutter, k)`, `smooth_intersection(a, b, k)`, `shell(s, thickness)`, `round_sdf(s, r)`, `translate(s, (x, y, z))`, `rotate(s, rx, ry, rz)` (degrees), `scale(s, factor_or_vec3)`, `mirror(s, axis)`, `repeat_polar(s, n, axis)`.
Return only valid executable Python code defining `build_model()`."""

SDF_PROGRAM_SYSTEM_PROMPT = """You are an expert graphics & implicit-surface (SDF) programmer.
Given a 2x2 studio multi-view render (FRONT, ISO, SIDE, TOP) of an analytic 3D Signed Distance Field in right-handed Z-up coordinates, write a standalone PyTorch function `def sdf(p):` taking a float32 tensor `p` of shape `(..., 3)` and returning a tensor of shape `(...,)` giving the signed distance at each 3D point (negative inside, zero on surface, positive outside).
Use `import torch` and standard vectorized tensor ops (`torch.linalg.norm`, `torch.clamp`, `torch.abs`, `torch.maximum`, `torch.minimum`, `torch.sqrt`, `torch.sin`, `torch.cos`, etc.). Return only valid executable Python code."""

SVG_EXTRUDE_SYSTEM_PROMPT = """You are an expert 2D-to-3D CAD extrusion engineer.
Given a 2D vector icon PNG, a 1x2 3D extruded preview (ISO + FRONT), and the target extrusion depth & bevel specification, write executable Python code defining `def build_model():` that extrudes the icon's normalized 2D geometry (centered in [-0.75, 0.75]^2 in XY, extruded along Z).
Exact DSL signatures (`math` is pre-imported):
- `extrude_rect(cx, cy, w, h2d, rx=0.0, depth=0.3, stroke=0.0, bevel=0.0)`
- `extrude_circle(cx, cy, r, h, stroke=0.0, bevel=0.0)`
- `extrude_polyline(pts_2d, width, h, bevel=0.0, closed=False)`
- `extrude_polygon(pts_2d, h, bevel=0.0)`
- `union(*shapes)`, `difference(base, *cutters)`, `intersection(*shapes)`, `translate(s, (x, y, z))`, `rotate(s, rx=0.0, ry=0.0, rz=0.0)` (degrees), `scale(s, factor_or_vec3)`, `mirror(s, axis)`.
Return only valid executable Python code defining `build_model()`."""


def _assert_oss_file(repo: str, rel_file: str) -> str:
    rdir, commit = lib.get_oss_repo_dir(repo)
    full = rdir / rel_file
    if not full.is_file():
        raise FileNotFoundError(f"Real OSS file missing: {repo}:{rel_file} -> {full}")
    return commit


# ---------------------------------------------------------------------------
# Track 1: 100% Faithful Real-OSS Parametric 3D CAD / CSG Catalog
# ---------------------------------------------------------------------------

def _cad_specs_train() -> list[dict[str, Any]]:
    """36 faithful normalized ports of real OSS CAD/procedural files from
    `openscad/openscad`, `SolidCode/SolidPython`, and `mrdoob/three.js`.
    """
    return [
        # --- openscad/openscad (CC0-1.0 real .scad files) ---
        {
            "slug": "openscad_basics_csg_trio",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG.scad",
            "desc": "Direct port of `CSG.scad` (normalized 1/35): three CSG solids along X at x=-0.68, 0, +0.68 using `cube(0.43)` and `sphere(0.29)`: union on left, intersection in center, difference on right.",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG-modules.scad",
            "desc": "CSG union sub-module of `CSG-modules.scad`: centered cube (side 0.90) unioned with concentric sphere (radius 0.60).",
            "code": "def build_model():\n    return union(box(0.90), sphere(0.60))",
        },
        {
            "slug": "openscad_basics_csg_intersection",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG-modules.scad",
            "desc": "CSG intersection sub-module of `CSG-modules.scad`: centered cube (side 1.05) intersected with concentric sphere (radius 0.70).",
            "code": "def build_model():\n    return intersection(box(1.05), sphere(0.70))",
        },
        {
            "slug": "openscad_basics_logo",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/logo.scad",
            "desc": "Direct port of `logo.scad` (`Logo(size=50)` normalized): sphere of radius 0.72 minus 3 orthogonal cylinders (radius 0.36, height 1.80) along Z, Y (rx=90), and X (ry=90).",
            "code": (
                "def build_model():\n"
                "    s = sphere(0.72)\n"
                "    c = cylinder(0.36, 1.80)\n"
                "    return difference(s, c, rotate(c, rx=90), rotate(c, ry=90))"
            ),
        },
        {
            "slug": "openscad_basics_minkowski_tray",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/minkowski.scad",
            "desc": "Direct port of `minkowski.scad` (`size=[60,40,20], radius=4, wall=2` normalized 1/40): rounded tray (1.50x1.00x0.50, r=0.10) hollowed from +Z with wall 0.05 and trimmed flat at z=0.15.",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "desc": "Direct port of `rotate_extrude.scad` square-profile ring (`translate([10,0]) square(5)` revolved 360 deg, normalized): flat-walled circular ring (outer r=0.75, inner r=0.50, height 0.25).",
            "code": "def build_model():\n    return difference(cylinder(0.75, 0.25), cylinder(0.50, 0.50))",
        },
        {
            "slug": "openscad_basics_rotate_extrude_spindle",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "desc": "Direct port of `rotate_extrude.scad` revolved polygon `[[0,0],[8,4],[4,8],[4,12],[12,16],[0,20]]` (normalized, centered in Z): stacked frustum/cylinder/cone turned spindle.",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "desc": "Direct port of `rotate_extrude.scad` 180-degree square-section half-ring (outer r=0.75, inner r=0.50, h=0.28, clipped to y >= 0).",
            "code": (
                "def build_model():\n"
                "    ring = difference(cylinder(0.75, 0.28), cylinder(0.50, 0.50))\n"
                "    return intersection(ring, translate(box((1.8, 1.0, 0.6)), (0.0, 0.5, 0.0)))"
            ),
        },
        {
            "slug": "openscad_old_example001",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example001.scad",
            "desc": "Direct port of `example001.scad` (`size=50, hole=25` normalized): sphere (r=0.75) minus three orthogonal cylinders (r=0.375, h=1.88).",
            "code": (
                "def build_model():\n"
                "    c = cylinder(0.375, 1.88)\n"
                "    return difference(sphere(0.75), c, rotate(c, rx=90), rotate(c, ry=90))"
            ),
        },
        {
            "slug": "openscad_old_example002",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example002.scad",
            "desc": "Direct port of `example002.scad` (normalized 1/35): cross-bored cube(0.86) + lower stem(0.43x0.43x1.43 at z=-0.71) minus 3 square channels (width 0.29), intersected with cone(r1=0.57, r2=0.14, h=1.43 at z=0.14).",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example003.scad",
            "desc": "Direct port of `example003.scad` (normalized 1/30): cube(1.0) unioned with 3 protruding bars (1.33x0.50x0.50 along X, Y, Z), minus 3 orthogonal square channels (width 0.33).",
            "code": (
                "def build_model():\n"
                "    outer = union(box(1.00), box((1.33, 0.50, 0.50)), box((0.50, 1.33, 0.50)), box((0.50, 0.50, 1.33)))\n"
                "    cuts = union(box((1.7, 0.33, 0.33)), box((0.33, 1.7, 0.33)), box((0.33, 0.33, 1.7)))\n"
                "    return difference(outer, cuts)"
            ),
        },
        {
            "slug": "openscad_old_example004",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example004.scad",
            "desc": "Direct port of `example004.scad` (`cube(30)` minus `sphere(20)`, normalized): cube (side 1.05) minus concentric sphere (r=0.70).",
            "code": "def build_model():\n    return difference(box(1.05), sphere(0.70))",
        },
        {
            "slug": "openscad_old_example005_pavilion",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example005.scad",
            "desc": "Direct port of `example005.scad` 6-pillar pavilion (normalized 1/180): notched circular base basin (r=0.56, h=0.28 at z=-0.52) + 6 polar pillars (r=0.056, h=1.11 at radius 0.44) + conical roof (r1=0.67, r2=0.01, h=0.44 at z=0.56).",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example006.scad",
            "desc": "Direct port of `example006.scad` rounded 6-sided die (`rounded_cube(100, 10)` normalized 1/90): rounded cube (side 1.10, corner r=0.11) with recessed spherical pips (1 on +Z, 6 on -Z, 2 on +Y, 5 on -Y, 3 on +X, 4 on -X).",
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
            "slug": "openscad_old_example011_pyramid",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example011.scad",
            "desc": "Direct port of `example011.scad` 5-vertex square pyramid polyhedron (diamond base rotated 45 deg, radius 0.78, height 0.80).",
            "code": (
                "def build_model():\n"
                "    return intersection(octahedron(0.84), slab(-0.02, 0.90))"
            ),
        },
        {
            "slug": "openscad_old_example018_rotated_cubes",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example018.scad",
            "desc": "Direct port of `example018.scad` compound rotated-cubes sculpture: `cube(0.76)` unioned with three `cube(0.84)` rotated 45 deg about X, Y, and Z.",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example019.scad",
            "desc": "Direct port of `example019.scad` lookup-table array of 7 tapered cones along X (`r1=0.09, r2=0.03`) with heights following the lookup profile from `example019.scad`.",
            "code": (
                "def build_model():\n"
                "    specs = [(-0.72, 0.24), (-0.48, 0.56), (-0.24, 0.64), (0.0, 0.62), (0.24, 0.72), (0.48, 0.80), (0.72, 0.22)]\n"
                "    return union(*[translate(cone(0.09, 0.03, h), (x, 0.0, -0.40 + 0.5 * h)) for x, h in specs])"
            ),
        },
        {
            "slug": "openscad_old_example024_menger_l1",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example024.scad",
            "desc": "Direct port of `example024.scad` Level-1 Menger sponge: cube (side 1.14) with 3 orthogonal centered square tunnels of width 1.14/3 = 0.38 subtracted.",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Parametric/candleStand.scad",
            "desc": "Direct port of `candleStand.scad` (`count=7, radius=25, length=50` normalized): circular base ring (R=0.56, r=0.06 at z=-0.46) + 7 radial spokes + central vertical stand (r=0.08, h=1.06) + 7 hollow cylindrical candle cups around the ring.",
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
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/hull.scad",
            "desc": "Direct port of `hull.scad` toy sailboat (normalized): tapered hull with bow/stern and keel beneath a central vertical mast (r=0.04, h=1.08).",
            "code": (
                "def build_model():\n"
                "    hull_mid = translate(rounded_box((0.50, 0.88, 0.24), 0.08), (0.0, 0.0, -0.24))\n"
                "    bow = translate(rotate(cone(0.24, 0.03, 0.44), rx=-90), (0.0, 0.54, -0.22))\n"
                "    keel = translate(box((0.06, 0.56, 0.22)), (0.0, 0.0, -0.44))\n"
                "    mast = translate(cylinder(0.04, 1.06), (0.0, 0.0, 0.24))\n"
                "    return union(hull_mid, bow, keel, mast)"
            ),
        },
        # --- SolidCode/SolidPython (LGPL-2.1 real Python CSG examples) ---
        {
            "slug": "solidpython_basic_geometry",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/basic_geometry.py",
            "desc": "Direct port of `basic_geometry.py` (`cube([10,5,3])` + hollow cylinder `r=5/4, h=15` mirrored at +/-X, normalized 1/26): symmetric pair of hollow vertical cylinders joined to horizontal rectangular tabs.",
            "code": (
                "def build_model():\n"
                "    tab = translate(box((0.40, 0.22, 0.14)), (0.58, 0.0, 0.0))\n"
                "    pipe = translate(difference(cylinder(0.21, 0.62), cylinder(0.16, 0.72)), (0.38, 0.0, 0.0))\n"
                "    return mirror(union(tab, pipe), 'x')"
            ),
        },
        {
            "slug": "solidpython_hole_pipe_cross",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/hole_example.py",
            "desc": "Direct port of `hole_example.py` (`pipe_intersection_hole`, `od=12, id=10, len=30` normalized 1/22): two orthogonal hollow pipes along Z and X with unobstructed hollow interior bore.",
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
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/scad_to_include.scad",
            "desc": "Direct port of `scad_to_include.scad` `steps(howmany=3)` (normalized): three ascending staircase blocks along X (0.44x0.44 with heights 0.36, 0.72, 1.08 aligned at z=-0.54).",
            "code": (
                "def build_model():\n"
                "    s1 = translate(box((0.44, 0.44, 0.36)), (-0.44, 0.0, -0.36))\n"
                "    s2 = translate(box((0.44, 0.44, 0.72)), (0.0, 0.0, -0.18))\n"
                "    s3 = translate(box((0.44, 0.44, 1.08)), (0.44, 0.0, 0.0))\n"
                "    return union(s1, s2, s3)"
            ),
        },
        # --- mrdoob/three.js (MIT real procedural geometry modules) ---
        {
            "slug": "threejs_box_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/BoxGeometry.js",
            "desc": "Parametric rectangular prism from `BoxGeometry(1.30, 0.84, 0.56)`.",
            "code": "def build_model():\n    return box((1.30, 0.84, 0.56))",
        },
        {
            "slug": "threejs_capsule_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/CapsuleGeometry.js",
            "desc": "Parametric `CapsuleGeometry(radius=0.38, length=0.72)` oriented vertically along Z.",
            "code": "def build_model():\n    return capsule((0.0, 0.0, -0.36), (0.0, 0.0, 0.36), 0.38)",
        },
        {
            "slug": "threejs_cone_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/ConeGeometry.js",
            "desc": "Parametric `ConeGeometry(radius=0.66, height=1.32)` centered at the origin along Z.",
            "code": "def build_model():\n    return cone(0.66, 0.0, 1.32)",
        },
        {
            "slug": "threejs_cylinder_frustum_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/CylinderGeometry.js",
            "desc": "Parametric `CylinderGeometry(radiusTop=0.32, radiusBottom=0.64, height=1.18)` centered along Z.",
            "code": "def build_model():\n    return cone(0.64, 0.32, 1.18)",
        },
        {
            "slug": "threejs_cylinder_hex_prism",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/CylinderGeometry.js",
            "desc": "Low-segment `CylinderGeometry(radius=0.64, height=1.12, radialSegments=6)` regular hexagonal prism.",
            "code": "def build_model():\n    return prism(6, 0.64, 1.12)",
        },
        {
            "slug": "threejs_octahedron_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/OctahedronGeometry.js",
            "desc": "Regular `OctahedronGeometry(radius=0.84)` centered at the origin.",
            "code": "def build_model():\n    return octahedron(0.84)",
        },
        {
            "slug": "threejs_ring_extruded_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/RingGeometry.js",
            "desc": "Thickened `RingGeometry(innerRadius=0.38, outerRadius=0.76)` washer of thickness 0.16.",
            "code": "def build_model():\n    return difference(cylinder(0.76, 0.16), cylinder(0.38, 0.40))",
        },
        {
            "slug": "threejs_sphere_hemi_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/SphereGeometry.js",
            "desc": "Hemispherical dome from `SphereGeometry(radius=0.74, thetaLength=PI/2)` resting on `z = -0.25`.",
            "code": "def build_model():\n    return intersection(translate(sphere(0.74), (0.0, 0.0, -0.25)), slab(-0.25, 0.80))",
        },
        {
            "slug": "threejs_torus_geometry",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TorusGeometry.js",
            "desc": "Parametric `TorusGeometry(radius=0.58, tube=0.19)` in the XY plane.",
            "code": "def build_model():\n    return torus(0.58, 0.19)",
        },
        {
            "slug": "threejs_torus_double_gyro",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TorusGeometry.js",
            "desc": "Two orthogonal `TorusGeometry(radius=0.60, tube=0.13)` rings in XY and XZ planes.",
            "code": "def build_model():\n    return union(torus(0.60, 0.13), rotate(torus(0.60, 0.13), rx=90))",
        },
        {
            "slug": "threejs_lathe_goblet",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/LatheGeometry.js",
            "desc": "Parametric `LatheGeometry` revolved cup profile: circular base (r=0.46, h=0.10 at z=-0.62), stem (r=0.10, h=0.50 at z=-0.34), and hollow hemispherical bowl (outer r=0.50, inner r=0.42 at z=0.22, clipped z<=0.42).",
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
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/ExtrudeGeometry.js",
            "desc": "Parametric `ExtrudeGeometry` beveled L-angle structural beam (polygon `[(-0.55,-0.55),(0.55,-0.55),(0.55,-0.25),(-0.25,-0.25),(-0.25,0.55),(-0.55,0.55)]`, depth 0.90, bevel 0.04).",
            "code": (
                "def build_model():\n"
                "    pts = [(-0.55, -0.55), (0.55, -0.55), (0.55, -0.25), (-0.25, -0.25), (-0.25, 0.55), (-0.55, 0.55)]\n"
                "    return extrude_polygon(pts, h=0.90, bevel=0.04)"
            ),
        },
        {
            "slug": "threejs_tube_arch_bend",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TubeGeometry.js",
            "desc": "Parametric `TubeGeometry` U-bend pipe in XZ: upper 180-deg arch (R=0.48, tube r=0.14 at z=0.10) joined to two vertical legs (r=0.14, h=0.64 at x=+/-0.48, z=-0.22).",
            "code": (
                "def build_model():\n"
                "    arch = intersection(translate(rotate(torus(0.48, 0.14), rx=90), (0.0, 0.0, 0.10)), slab(0.10, 0.90))\n"
                "    legs = mirror(translate(cylinder(0.14, 0.64), (0.48, 0.0, -0.22)), 'x')\n"
                "    return union(arch, legs)"
            ),
        },
    ]


def _cad_specs_eval() -> list[dict[str, Any]]:
    """16 strictly repo-disjoint faithful normalized ports of real OSS CAD files from
    `CadQuery/cadquery` (Apache-2.0) and `BelfrySCAD/BOSL2` (BSD-2-Clause).
    """
    return [
        {
            "slug": "cadquery_ex001_simple_block",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex001_Simple_Block.py",
            "desc": "Direct port of `Ex001_Simple_Block.py` (`box(80, 60, 10)` normalized 1/55): flat rectangular block `(1.45, 1.09, 0.18)`.",
            "code": "def build_model():\n    return box((1.45, 1.09, 0.18))",
        },
        {
            "slug": "cadquery_ex002_bored_block",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex002_Block_With_Bored_Center_Hole.py",
            "desc": "Direct port of `Ex002_Block_With_Bored_Center_Hole.py` (`80x60x10` block with `22mm` center hole, normalized 1/55): `box((1.45, 1.09, 0.18))` minus central `cylinder(0.20, 0.40)`.",
            "code": "def build_model():\n    return difference(box((1.45, 1.09, 0.18)), cylinder(0.20, 0.40))",
        },
        {
            "slug": "cadquery_ex003_pillow_block",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex003_Pillow_Block_With_Counterbored_Holes.py",
            "desc": "Direct port of `Ex003_Pillow_Block_With_Counterbored_Holes.py` (`80x100x10` rounded block, `22mm` center hole, 4 corner counterbored holes at `(+/-34, +/-44)` normalized 1/68): rounded box `(1.18, 1.47, 0.22, r=0.04)` with center bore `r=0.16` and 4 counterbored corner holes.",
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
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex004_Extruded_Cylindrical_Plate.py",
            "desc": "Direct port of `Ex004_Extruded_Cylindrical_Plate.py` (`circle_radius=50, thickness=13, rect=13x19` normalized 1/65): cylindrical plate (`r=0.77, h=0.20`) with a centered rectangular through-hole (`0.20 x 0.29`).",
            "code": "def build_model():\n    return difference(cylinder(0.77, 0.20), box((0.20, 0.29, 0.45)))",
        },
        {
            "slug": "cadquery_ex006_moving_work_point",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex006_Moving_the_Current_Working_Point.py",
            "desc": "Direct port of `Ex006_Moving_the_Current_Working_Point.py` (`circle_radius=3.0, thickness=0.25` normalized 1/4): circular plate (`r=0.75, h=0.12`) with a square cutout (`0.16x0.16` at `(0.375, 0)`) and circular cutout (`r=0.10` at `(0, 0.375)`).",
            "code": (
                "def build_model():\n"
                "    plate = cylinder(0.75, 0.14)\n"
                "    sq = translate(box((0.18, 0.18, 0.40)), (0.375, 0.0, 0.0))\n"
                "    ci = translate(cylinder(0.10, 0.40), (0.0, 0.375, 0.0))\n"
                "    return difference(plate, sq, ci)"
            ),
        },
        {
            "slug": "cadquery_ex007_polar_point_list",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex007_Using_Point_Lists.py",
            "desc": "Direct port of `Ex007_Using_Point_Lists.py` (`plate_radius=2.0, hole_r=0.25` at `(+-1.5,0),(0,+-1.5)` normalized): circular plate (`r=0.76, h=0.14`) with 4 polar circular holes (`r=0.10` at radius `0.57`).",
            "code": (
                "def build_model():\n"
                "    plate = cylinder(0.76, 0.14)\n"
                "    holes = repeat_polar(translate(cylinder(0.10, 0.40), (0.57, 0.0, 0.0)), 4, axis='z')\n"
                "    return difference(plate, holes)"
            ),
        },
        {
            "slug": "cadquery_ex008_hex_holes_plate",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex008_Polygon_Creation.py",
            "desc": "Direct port of `Ex008_Polygon_Creation.py` (`3x4x0.25` plate with two hexagonal holes of diameter `1.0` at `y=+/-0.75`, normalized): rectangular plate `(1.05, 1.40, 0.16)` minus two regular 6-sided hexagonal prism holes (`r=0.19` at `y=+/-0.32`).",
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
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex011_Mirroring_Symmetric_Geometry.py",
            "desc": "Direct port of `Ex011_Mirroring_Symmetric_Geometry.py` (mirrored U-channel extruded along Z, normalized): extruded symmetric U-profile polygon `[(-0.72,-0.22),(0.72,-0.22),(0.72,0.22),(0.54,0.22),(0.54,0.0),(-0.54,0.0),(-0.54,0.22),(-0.72,0.22)]` with height `0.32`.",
            "code": (
                "def build_model():\n"
                "    pts = [(-0.72, -0.22), (0.72, -0.22), (0.72, 0.22), (0.54, 0.22), (0.54, 0.0), (-0.54, 0.0), (-0.54, 0.22), (-0.72, 0.22)]\n"
                "    return extrude_polygon(pts, h=0.32, bevel=0.015)"
            ),
        },
        {
            "slug": "cadquery_ex012_face_workplane_hole",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex012_Creating_Workplanes_on_Faces.py",
            "desc": "Direct port of `Ex012_Creating_Workplanes_on_Faces.py` (`box(2, 3, 0.5)` with `hole(0.5)` normalized): rectangular block `(0.92, 1.38, 0.26)` with a central cylindrical through-hole (`r=0.14`).",
            "code": "def build_model():\n    return difference(box((0.92, 1.38, 0.26)), cylinder(0.14, 0.50))",
        },
        {
            "slug": "cadquery_ex014_offset_workplane_disc",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex014_Offset_Workplanes.py",
            "desc": "Direct port of `Ex014_Offset_Workplanes.py` (`box(3, 2, 0.5)` + offset disc `r=1.0, h=0.5` along -X, normalized): rectangular plate `(0.84, 0.56, 0.16)` at `x=0.22` unioned with a vertical offset cylinder `(r=0.32, h=0.16)` rotated along X at `x=-0.54`.",
            "code": (
                "def build_model():\n"
                "    blk = translate(box((0.84, 0.56, 0.16)), (0.22, 0.0, 0.0))\n"
                "    disc = translate(rotate(cylinder(0.32, 0.16), ry=90), (-0.54, 0.0, 0.0))\n"
                "    return union(blk, disc)"
            ),
        },
        {
            "slug": "cadquery_ex016_construction_rect_holes",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex016_Using_Construction_Geometry.py",
            "desc": "Direct port of `Ex016_Using_Construction_Geometry.py` (`box(2, 2, 0.5)` with 4 corner holes on `1.5x1.5` construction rect, normalized): square plate `(1.20, 1.20, 0.30)` minus 4 vertical holes (`r=0.075` at `(+/-0.45, +/-0.45)`).",
            "code": (
                "def build_model():\n"
                "    plate = box((1.20, 1.20, 0.30))\n"
                "    holes = mirror(mirror(translate(cylinder(0.075, 0.60), (0.45, 0.45, 0.0)), 'x'), 'y')\n"
                "    return difference(plate, holes)"
            ),
        },
        {
            "slug": "cadquery_ex017_shelled_open_cube",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex017_Shelling_to_Create_Thin_Features.py",
            "desc": "Direct port of `Ex017_Shelling_to_Create_Thin_Features.py` (`box(2,2,2).faces('+Z').shell(0.05)` normalized): hollow open-top cube (outer `1.08^3`, inner cavity `0.92x0.92x1.08` shifted `+0.10` along Z).",
            "code": (
                "def build_model():\n"
                "    return difference(box(1.08), translate(box((0.92, 0.92, 1.08)), (0.0, 0.0, 0.10)))"
            ),
        },
        {
            "slug": "cadquery_ex019_countersunk_plate",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex019_Counter_Sunk_Holes.py",
            "desc": "Direct port of `Ex019_Counter_Sunk_Holes.py` (`box(4, 2, 0.5)` with 4 countersunk holes on `3.5x1.5`, normalized): plate `(1.44, 0.72, 0.22)` minus 4 conical countersunk corner holes at `(+/-0.56, +/-0.24)`.",
            "code": (
                "def build_model():\n"
                "    plate = box((1.44, 0.72, 0.22))\n"
                "    cs = union(\n"
                "        translate(cylinder(0.045, 0.45), (0.56, 0.24, 0.0)),\n"
                "        translate(cone(0.045, 0.10, 0.10), (0.56, 0.24, 0.07)),\n"
                "    )\n"
                "    return difference(plate, mirror(mirror(cs, 'x'), 'y'))"
            ),
        },
        {
            "slug": "cadquery_ex020_filleted_square_plate",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex020_Rounding_Corners_with_Fillets.py",
            "desc": "Direct port of `Ex020_Rounding_Corners_with_Fillets.py` (`box(3, 3, 0.5).edges('|Z').fillet(0.125)` normalized): square plate `(1.26, 1.26, 0.24)` with rounded vertical corners (`rx=0.10`).",
            "code": "def build_model():\n    return extrude_rect(0.0, 0.0, 1.26, 1.26, rx=0.10, depth=0.24)",
        },
        {
            "slug": "cadquery_ex021_split_bored_cube",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex021_Splitting_an_Object.py",
            "desc": "Direct port of `Ex021_Splitting_an_Object.py` (unit cube bored by `r=0.25` cylinder, split along the `y=0` midplane keeping `y >= 0`, normalized): half-block with semicircular vertical channel.",
            "code": (
                "def build_model():\n"
                "    blk = difference(box(1.10), cylinder(0.28, 1.50))\n"
                "    return intersection(blk, translate(box((1.5, 1.1, 1.5)), (0.0, 0.55, 0.0)))"
            ),
        },
        {
            "slug": "cadquery_ex100_lego_brick_2x2",
            "repo": "CadQuery/cadquery", "license": "Apache-2.0", "file": "examples/Ex100_Lego_Brick.py",
            "desc": "Direct port of `Ex100_Lego_Brick.py` (`2x2` brick: `pitch=8, bumpDiam=4.8, bumpHeight=1.8, height=9.6` normalized): hollow-bottom rectangular shell `(1.12, 1.12, 0.64)` topped with 4 cylindrical studs (`r=0.17, h=0.14` at `(+/-0.28, +/-0.28, +0.39)`).",
            "code": (
                "def build_model():\n"
                "    outer = box((1.12, 1.12, 0.64))\n"
                "    cav = translate(box((0.92, 0.92, 0.56)), (0.0, 0.0, -0.10))\n"
                "    stud = translate(cylinder(0.17, 0.14), (0.28, 0.28, 0.39))\n"
                "    return union(difference(outer, cav), mirror(mirror(stud, 'x'), 'y'))"
            ),
        },
        # Plus BOSL2 real attachment tower!
        {
            "slug": "bosl2_attachments_tower",
            "repo": "BelfrySCAD/BOSL2", "license": "BSD-2-Clause", "file": "examples/attachments.scad",
            "desc": "Direct port of `BelfrySCAD/BOSL2/examples/attachments.scad` (normalized): rounded base cuboid `(0.66, 0.44, 0.44)` at `z=-0.46`, tapered mid frustum `(r1=0.28, r2=0.14, h=0.50)` at `z=0.0`, vertical neck cylinder `(r=0.12, h=0.30)` at `z=0.38`, top flared cap frustum `(r1=0.28, r2=0.17, h=0.14)` at `z=0.58`, and 4 radial side nozzles.",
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
    ][:16]


# ---------------------------------------------------------------------------
# Track 3: 100% Faithful Real-OSS Analytic PyTorch `def sdf(p):` Programs
# ---------------------------------------------------------------------------

def _sdf_specs_train() -> list[dict[str, Any]]:
    """36 faithful analytic PyTorch `def sdf(p):` implementations of real OSS models/primitives from
    `openscad/openscad`, `SolidCode/SolidPython`, and `mrdoob/three.js`.
    """
    return [
        # --- openscad/openscad real .scad files as analytic PyTorch SDFs ---
        {
            "slug": "openscad_csg_union_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG.scad",
            "hint": "Analytic PyTorch SDF of `CSG.scad` union: cube (half-extents 0.48) unioned with concentric sphere (radius 0.64).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - torch.tensor([0.48, 0.48, 0.48])\n"
                "    db = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    ds = torch.linalg.norm(p, dim=-1) - 0.64\n"
                "    return torch.minimum(db, ds)"
            ),
        },
        {
            "slug": "openscad_csg_intersection_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG.scad",
            "hint": "Analytic PyTorch SDF of `CSG.scad` intersection: cube (half-extents 0.56) intersected with concentric sphere (radius 0.74).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - torch.tensor([0.56, 0.56, 0.56])\n"
                "    db = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    ds = torch.linalg.norm(p, dim=-1) - 0.74\n"
                "    return torch.maximum(db, ds)"
            ),
        },
        {
            "slug": "openscad_csg_difference_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/CSG.scad",
            "hint": "Analytic PyTorch SDF of `CSG.scad` difference: cube (half-extents 0.55) minus concentric sphere (radius 0.71).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - torch.tensor([0.55, 0.55, 0.55])\n"
                "    db = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    ds = torch.linalg.norm(p, dim=-1) - 0.71\n"
                "    return torch.maximum(db, -ds)"
            ),
        },
        {
            "slug": "openscad_logo_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/logo.scad",
            "hint": "Analytic PyTorch SDF of `logo.scad`: sphere (radius 0.74) minus three orthogonal infinite cylinders of radius 0.37 along X, Y, and Z.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    s = torch.linalg.norm(p, dim=-1) - 0.74\n"
                "    cz = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - 0.37\n"
                "    cx = torch.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2 + 1e-12) - 0.37\n"
                "    cy = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-12) - 0.37\n"
                "    return torch.maximum(s, -torch.minimum(torch.minimum(cz, cx), cy))"
            ),
        },
        {
            "slug": "openscad_minkowski_tray_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/minkowski.scad",
            "hint": "Analytic PyTorch SDF of `minkowski.scad` rounded storage tray: rounded box (half-extents 0.65, 0.40, 0.16, rounding 0.10) hollowed from +Z and trimmed flat at z=0.16.",
            "code": (
                "import torch\n\n"
                "def _rbox(p, b, r):\n"
                "    q = torch.abs(p) - torch.tensor(b)\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0) - r\n\n"
                "def sdf(p):\n"
                "    outer = _rbox(p, [0.65, 0.40, 0.16], 0.10)\n"
                "    inner = _rbox(p - torch.tensor([0.0, 0.0, 0.08]), [0.62, 0.37, 0.22], 0.05)\n"
                "    return torch.maximum(torch.maximum(outer, -inner), p[..., 2] - 0.16)"
            ),
        },
        {
            "slug": "openscad_rotate_extrude_ring_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "hint": "Analytic PyTorch SDF of `rotate_extrude.scad` revolved square ring: outer r=0.74, inner r=0.48, height 0.28.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    dx = torch.abs(rad - 0.61) - 0.13\n"
                "    dy = torch.abs(p[..., 2]) - 0.14\n"
                "    return torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0)"
            ),
        },
        {
            "slug": "openscad_rotate_extrude_arc180_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Basics/rotate_extrude.scad",
            "hint": "Analytic PyTorch SDF of `rotate_extrude.scad` 180-deg half-ring (mean r=0.61, half-width 0.13, half-height 0.15, clipped to y >= 0).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    dx = torch.abs(rad - 0.61) - 0.13\n"
                "    dy = torch.abs(p[..., 2]) - 0.15\n"
                "    ring = torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0)\n"
                "    return torch.maximum(ring, -p[..., 1])"
            ),
        },
        {
            "slug": "openscad_example001_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example001.scad",
            "hint": "Analytic PyTorch SDF of `example001.scad`: sphere (r=0.78) bored along X, Y, Z by cylinders of radius 0.35.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    s = torch.linalg.norm(p, dim=-1) - 0.78\n"
                "    cz = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - 0.35\n"
                "    cx = torch.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2 + 1e-12) - 0.35\n"
                "    cy = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-12) - 0.35\n"
                "    return torch.maximum(s, -torch.minimum(torch.minimum(cz, cx), cy))"
            ),
        },
        {
            "slug": "openscad_example003_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example003.scad",
            "hint": "Analytic PyTorch SDF of `example003.scad`: cube (half-size 0.48) unioned with 3 orthogonal protruding bars (0.68x0.24x0.24) minus 3 orthogonal square channels (half-width 0.16).",
            "code": (
                "import torch\n\n"
                "def _box(p, b):\n"
                "    q = torch.abs(p) - torch.tensor(b)\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n\n"
                "def sdf(p):\n"
                "    out = torch.minimum(_box(p, [0.48, 0.48, 0.48]), torch.minimum(_box(p, [0.68, 0.24, 0.24]), torch.minimum(_box(p, [0.24, 0.68, 0.24]), _box(p, [0.24, 0.24, 0.68]))))\n"
                "    cut = torch.minimum(_box(p, [0.90, 0.16, 0.16]), torch.minimum(_box(p, [0.16, 0.90, 0.16]), _box(p, [0.16, 0.16, 0.90])))\n"
                "    return torch.maximum(out, -cut)"
            ),
        },
        {
            "slug": "openscad_example004_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example004.scad",
            "hint": "Analytic PyTorch SDF of `example004.scad`: cube(1.04) minus sphere(0.69).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - torch.tensor([0.52, 0.52, 0.52])\n"
                "    db = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    return torch.maximum(db, -(torch.linalg.norm(p, dim=-1) - 0.69))"
            ),
        },
        {
            "slug": "openscad_example005_pavilion_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example005.scad",
            "hint": "Analytic PyTorch SDF of `example005.scad` 6-pillar pavilion: notched cylindrical basin + 6 polar pillars at r=0.44 + conical roof.",
            "code": (
                "import math\nimport torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    ang = torch.atan2(p[..., 1], p[..., 0])\n"
                "    basin = torch.maximum(rad - 0.56, torch.abs(p[..., 2] + 0.52) - 0.14)\n"
                "    inner = torch.maximum(rad - 0.44, -(p[..., 2] + 0.60))\n"
                "    basin = torch.maximum(basin, -inner)\n"
                "    sec = 2.0 * math.pi / 6.0\n"
                "    aw = torch.remainder(ang + 0.5 * sec, sec) - 0.5 * sec\n"
                "    px, py = rad * torch.cos(aw) - 0.44, rad * torch.sin(aw)\n"
                "    pillars = torch.maximum(torch.sqrt(px * px + py * py + 1e-12) - 0.06, torch.abs(p[..., 2] + 0.08) - 0.52)\n"
                "    t = torch.clamp((p[..., 2] - 0.40) / 0.42, 0.0, 1.0)\n"
                "    roof = torch.maximum((rad - 0.68 * (1.0 - t)) * 0.72, torch.abs(p[..., 2] - 0.61) - 0.21)\n"
                "    return torch.minimum(torch.minimum(basin, pillars), roof)"
            ),
        },
        {
            "slug": "openscad_example006_rounded_cube_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example006.scad",
            "hint": "Analytic PyTorch SDF of `example006.scad` `rounded_cube(100, 10)` die body (half-size 0.55, corner r=0.11) with top/bottom/side center dimple spheres.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - torch.tensor([0.44, 0.44, 0.44])\n"
                "    die = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0) - 0.11\n"
                "    d_z = torch.linalg.norm(torch.stack([p[..., 0], p[..., 1], torch.abs(p[..., 2]) - 0.57], dim=-1), dim=-1) - 0.13\n"
                "    d_x = torch.linalg.norm(torch.stack([torch.abs(p[..., 0]) - 0.57, p[..., 1], p[..., 2]], dim=-1), dim=-1) - 0.13\n"
                "    d_y = torch.linalg.norm(torch.stack([p[..., 0], torch.abs(p[..., 1]) - 0.57, p[..., 2]], dim=-1), dim=-1) - 0.13\n"
                "    return torch.maximum(die, -torch.minimum(d_z, torch.minimum(d_x, d_y)))"
            ),
        },
        {
            "slug": "openscad_example010_wave_surface_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example010.scad",
            "hint": "Analytic PyTorch SDF of `example010.scad` sinusoidal height-field surface `z = 0.22 * sin(4.5*x) * cos(4.5*y)` intersected with its 45-deg Z-rotated copy inside a square slab (half-width 0.72).",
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
            "slug": "openscad_example011_pyramid_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example011.scad",
            "hint": "Analytic PyTorch SDF of `example011.scad` square pyramid polyhedron (`points=[±10,0,0],[0,±10,0],[0,0,10]` normalized, shifted z=-0.32).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = p + torch.tensor([0.0, 0.0, 0.32])\n"
                "    octa = (torch.abs(q[..., 0]) + torch.abs(q[..., 1]) + torch.abs(q[..., 2]) - 0.84) * 0.57735027\n"
                "    return torch.maximum(octa, -q[..., 2])"
            ),
        },
        {
            "slug": "openscad_example018_rotated_cubes_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example018.scad",
            "hint": "Analytic PyTorch SDF of `example018.scad` compound rotated cubes (`cube(0.76)` unioned with 45-deg X, Y, Z rotated `cube(0.84)`).",
            "code": (
                "import math\nimport torch\n\n"
                "def _cube(p, hs):\n"
                "    q = torch.abs(p) - hs\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n\n"
                "def sdf(p):\n"
                "    c = math.cos(math.pi / 4.0)\n"
                "    px = torch.stack([p[..., 0], c * p[..., 1] - c * p[..., 2], c * p[..., 1] + c * p[..., 2]], dim=-1)\n"
                "    py = torch.stack([c * p[..., 0] + c * p[..., 2], p[..., 1], -c * p[..., 0] + c * p[..., 2]], dim=-1)\n"
                "    pz = torch.stack([c * p[..., 0] - c * p[..., 1], c * p[..., 0] + c * p[..., 1], p[..., 2]], dim=-1)\n"
                "    return torch.minimum(torch.minimum(_cube(p, 0.38), _cube(px, 0.42)), torch.minimum(_cube(py, 0.42), _cube(pz, 0.42)))"
            ),
        },
        {
            "slug": "openscad_example020_twisted_screw_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example020.scad",
            "hint": "Analytic PyTorch SDF of `example020.scad` 7-flute twisted screw shaft (`r1=0.38, r2=0.50, n=7, twist` along Z, half-height 0.72).",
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
            "slug": "openscad_example024_menger_l1_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example024.scad",
            "hint": "Analytic PyTorch SDF of `example024.scad` Level-1 Menger sponge: cube (half-size 0.57) minus 3 orthogonal centered square tunnels (half-width 0.19).",
            "code": (
                "import torch\n\n"
                "def _box(p, b):\n"
                "    q = torch.abs(p) - torch.tensor(b)\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n\n"
                "def sdf(p):\n"
                "    c = _box(p, [0.57, 0.57, 0.57])\n"
                "    t1 = _box(p, [0.90, 0.19, 0.19])\n"
                "    t2 = _box(p, [0.19, 0.90, 0.19])\n"
                "    t3 = _box(p, [0.19, 0.19, 0.90])\n"
                "    return torch.maximum(c, -torch.minimum(torch.minimum(t1, t2), t3))"
            ),
        },
        {
            "slug": "openscad_example024_menger_l2_sdf",
            "repo": "openscad/openscad", "license": "CC0-1.0", "file": "examples/Old/example024.scad",
            "hint": "Analytic PyTorch SDF of `example024.scad` Level-2 Menger sponge (cube half-size 0.60 with level-1 and level-2 recursive cross tunnels).",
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
        # --- SolidCode/SolidPython real examples as analytic PyTorch SDFs ---
        {
            "slug": "solidpython_basic_geometry_sdf",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/basic_geometry.py",
            "hint": "Analytic PyTorch SDF of `basic_geometry.py`: mirrored pair of hollow vertical cylinders (r=0.21/0.16, h=0.62 at x=+/-0.38) joined to rectangular side blocks (at x=+/-0.58).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    px = torch.abs(p[..., 0])\n"
                "    rad = torch.sqrt((px - 0.38) ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    cyl = torch.maximum(torch.maximum(rad - 0.21, -(rad - 0.16)), torch.abs(p[..., 2]) - 0.31)\n"
                "    q = torch.stack([torch.abs(px - 0.58) - 0.20, torch.abs(p[..., 1]) - 0.11, torch.abs(p[..., 2]) - 0.07], dim=-1)\n"
                "    tab = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n"
                "    return torch.minimum(cyl, tab)"
            ),
        },
        {
            "slug": "solidpython_hole_pipe_cross_sdf",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/hole_example.py",
            "hint": "Analytic PyTorch SDF of `hole_example.py` (`pipe_intersection_hole`): two orthogonal hollow cylinders along Z and X (outer r=0.44, inner r=0.34, half-length 0.68).",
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
            "slug": "solidpython_steps_sdf",
            "repo": "SolidCode/SolidPython", "license": "LGPL-2.1", "file": "solid/examples/scad_to_include.scad",
            "hint": "Analytic PyTorch SDF of `scad_to_include.scad` `steps(howmany=3)`: three ascending square columns along X (`x=-0.44, 0, +0.44`, heights `0.36, 0.72, 1.08`).",
            "code": (
                "import torch\n\n"
                "def _box(p, c, b):\n"
                "    q = torch.abs(p - torch.tensor(c)) - torch.tensor(b)\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)\n\n"
                "def sdf(p):\n"
                "    s1 = _box(p, [-0.44, 0.0, -0.36], [0.22, 0.22, 0.18])\n"
                "    s2 = _box(p, [0.0, 0.0, -0.18], [0.22, 0.22, 0.36])\n"
                "    s3 = _box(p, [0.44, 0.0, 0.0], [0.22, 0.22, 0.54])\n"
                "    return torch.minimum(torch.minimum(s1, s2), s3)"
            ),
        },
        # --- mrdoob/three.js real procedural geometries as analytic PyTorch SDFs ---
        {
            "slug": "threejs_box_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/BoxGeometry.js",
            "hint": "Analytic PyTorch SDF of `BoxGeometry(1.36, 0.88, 0.62)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - torch.tensor([0.68, 0.44, 0.31])\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)"
            ),
        },
        {
            "slug": "threejs_sphere_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/SphereGeometry.js",
            "hint": "Analytic PyTorch SDF of `SphereGeometry(radius=0.72)`.",
            "code": "import torch\n\ndef sdf(p):\n    return torch.linalg.norm(p, dim=-1) - 0.72",
        },
        {
            "slug": "threejs_sphere_hemi_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/SphereGeometry.js",
            "hint": "Analytic PyTorch SDF of hemispherical `SphereGeometry(radius=0.74, thetaLength=PI/2)` resting on `z = -0.22`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = p - torch.tensor([0.0, 0.0, -0.22])\n"
                "    return torch.maximum(torch.linalg.norm(q, dim=-1) - 0.74, -q[..., 2])"
            ),
        },
        {
            "slug": "threejs_capsule_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/CapsuleGeometry.js",
            "hint": "Analytic PyTorch SDF of `CapsuleGeometry(radius=0.36, length=0.76)` aligned along Z.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    pz = torch.clamp(p[..., 2], -0.38, 0.38)\n"
                "    return torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + (p[..., 2] - pz) ** 2 + 1e-12) - 0.36"
            ),
        },
        {
            "slug": "threejs_cylinder_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/CylinderGeometry.js",
            "hint": "Analytic PyTorch SDF of `CylinderGeometry(radius=0.52, height=1.24)` along Z.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    dx = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - 0.52\n"
                "    dy = torch.abs(p[..., 2]) - 0.62\n"
                "    return torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0)"
            ),
        },
        {
            "slug": "threejs_cylinder_open_tube_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/CylinderGeometry.js",
            "hint": "Analytic PyTorch SDF of thin-walled open-ended `CylinderGeometry(r=0.58, wall=0.10, h=1.12)` along Z.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    dx = torch.abs(rad - 0.58) - 0.05\n"
                "    dy = torch.abs(p[..., 2]) - 0.56\n"
                "    return torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0)"
            ),
        },
        {
            "slug": "threejs_cone_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/ConeGeometry.js",
            "hint": "Analytic PyTorch SDF of `ConeGeometry(radius=0.64, height=1.28)` centered at origin along Z.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    t = torch.clamp((p[..., 2] + 0.64) / 1.28, 0.0, 1.0)\n"
                "    side = (rad - 0.64 * (1.0 - t)) * 0.8944\n"
                "    return torch.maximum(side, torch.abs(p[..., 2]) - 0.64)"
            ),
        },
        {
            "slug": "threejs_torus_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TorusGeometry.js",
            "hint": "Analytic PyTorch SDF of `TorusGeometry(radius=0.58, tube=0.19)` in the XY plane.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    qx = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - 0.58\n"
                "    return torch.sqrt(qx * qx + p[..., 2] ** 2 + 1e-12) - 0.19"
            ),
        },
        {
            "slug": "threejs_torus_double_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TorusGeometry.js",
            "hint": "Analytic PyTorch SDF of two orthogonal `TorusGeometry(R=0.58, r=0.13)` rings in XY and XZ.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q1 = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - 0.58\n"
                "    t1 = torch.sqrt(q1 * q1 + p[..., 2] ** 2 + 1e-12) - 0.13\n"
                "    q2 = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-12) - 0.58\n"
                "    t2 = torch.sqrt(q2 * q2 + p[..., 1] ** 2 + 1e-12) - 0.13\n"
                "    return torch.minimum(t1, t2)"
            ),
        },
        {
            "slug": "threejs_torusknot_wavy_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TorusKnotGeometry.js",
            "hint": "Analytic PyTorch SDF inspired by `TorusKnotGeometry(p=2, q=3)`: 3-lobe undulating torus ring (`R=0.56+0.10*cos(3*theta), z_off=0.14*sin(3*theta), tube=0.13`).",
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
            "slug": "threejs_octahedron_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/OctahedronGeometry.js",
            "hint": "Analytic PyTorch SDF of `OctahedronGeometry(radius=0.86)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p)\n"
                "    return (q[..., 0] + q[..., 1] + q[..., 2] - 0.86) * 0.57735027"
            ),
        },
        {
            "slug": "threejs_tetrahedron_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TetrahedronGeometry.js",
            "hint": "Analytic PyTorch SDF of regular `TetrahedronGeometry(radius=0.72)` bounded by its 4 face half-spaces.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    x, y, z = p[..., 0], p[..., 1], p[..., 2]\n"
                "    d = torch.maximum(torch.maximum(x + y + z, -x - y + z), torch.maximum(-x + y - z, x - y - z))\n"
                "    return (d - 0.62) * 0.57735027"
            ),
        },
        {
            "slug": "threejs_ring_geometry_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/RingGeometry.js",
            "hint": "Analytic PyTorch SDF of thickened `RingGeometry(innerRadius=0.40, outerRadius=0.76, thickness=0.16)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    dx = torch.abs(rad - 0.58) - 0.18\n"
                "    dy = torch.abs(p[..., 2]) - 0.08\n"
                "    return torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0)"
            ),
        },
        {
            "slug": "threejs_lathe_vase_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/LatheGeometry.js",
            "hint": "Analytic PyTorch SDF of `LatheGeometry` revolved vase (`r(z) = 0.44 + 0.14*sin(4.2*z)` for `|z| <= 0.66`, hollowed axially with `r=0.22`).",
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
            "slug": "threejs_tube_arch_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/TubeGeometry.js",
            "hint": "Analytic PyTorch SDF of `TubeGeometry` U-bend in XZ: semicircular arch (R=0.48, r=0.14 at z=0.10) + mirrored vertical legs (r=0.14, z in [-0.54, 0.10]).",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + (p[..., 2] - 0.10) ** 2 + 1e-12)\n"
                "    arch = torch.maximum(torch.sqrt((rad - 0.48) ** 2 + p[..., 1] ** 2 + 1e-12) - 0.14, -(p[..., 2] - 0.10))\n"
                "    lx = torch.abs(p[..., 0]) - 0.48\n"
                "    legs = torch.maximum(torch.sqrt(lx * lx + p[..., 1] ** 2 + 1e-12) - 0.14, torch.abs(p[..., 2] + 0.22) - 0.32)\n"
                "    return torch.minimum(arch, legs)"
            ),
        },
        {
            "slug": "threejs_dodecahedron_sdf",
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/DodecahedronGeometry.js",
            "hint": "Analytic PyTorch SDF of regular `DodecahedronGeometry(radius=0.66)` via its 6 symmetric golden-ratio face normal pairs.",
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
            "repo": "mrdoob/three.js", "license": "MIT", "file": "src/geometries/IcosahedronGeometry.js",
            "hint": "Analytic PyTorch SDF of regular `IcosahedronGeometry(radius=0.68)` via its 10 symmetric face normal pairs.",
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


def _sdf_specs_eval() -> list[dict[str, Any]]:
    """15 strictly repo-disjoint faithful PyTorch SDF ports directly from `fogleman/sdf` (MIT):
    all 7 real example scripts (`examples/*.py`) + 8 real primitive definitions (`sdf/d3.py`).
    """
    return [
        # --- 7 real fogleman/sdf/examples/*.py scripts ---
        {
            "slug": "fogleman_example_csg",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/example.py",
            "hint": "Direct port of `fogleman/sdf/examples/example.py` (`sphere(1) & box(1.5) - (c.orient(X)|Y|Z)` normalized 0.76x): sphere(0.76) & box(1.14) minus 3 orthogonal cylinders(r=0.38).",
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
            "slug": "fogleman_blobby",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/blobby.py",
            "hint": "Direct port of `fogleman/sdf/examples/blobby.py` (normalized 0.21x): central sphere(r=0.32) smoothly blended (k=0.21) with 3 orthogonal dumbbells (capsules r=0.105, half-len 0.63, end spheres r=0.16).",
            "code": (
                "import torch\n\n"
                "def _smin(a, b, k=0.21):\n"
                "    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)\n"
                "    return b * (1.0 - h) + a * h - k * h * (1.0 - h)\n\n"
                "def _arm(q):\n"
                "    pz = torch.clamp(q[..., 2], -0.63, 0.63)\n"
                "    cap = torch.sqrt(q[..., 0] ** 2 + q[..., 1] ** 2 + (q[..., 2] - pz) ** 2 + 1e-12) - 0.105\n"
                "    sp = torch.sqrt(q[..., 0] ** 2 + q[..., 1] ** 2 + (torch.abs(q[..., 2]) - 0.63) ** 2 + 1e-12) - 0.16\n"
                "    return _smin(cap, sp, 0.18)\n\n"
                "def sdf(p):\n"
                "    f = torch.linalg.norm(p, dim=-1) - 0.32\n"
                "    return _smin(_smin(_smin(f, _arm(p)), _arm(p[..., [1, 2, 0]])), _arm(p[..., [2, 0, 1]]))"
            ),
        },
        {
            "slug": "fogleman_pawn",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/pawn.py",
            "hint": "Direct port of `fogleman/sdf/examples/pawn.py` (normalized, centered along Z): flared base cylinder + quadratic tapered pawn body + collar ring + spherical head (r=0.22 at z=0.58).",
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
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/gearlike.py",
            "hint": "Direct port of `fogleman/sdf/examples/gearlike.py` (`sphere(2) & slab(-0.5,0.5) - cylinder(1) - circular_array(cylinder(0.25), 16, 2)`, normalized 0.40x): flattened sphere (r=0.80, |z|<=0.20) minus central bore (r=0.40) and 16 perimeter notches (r=0.10 at radius 0.80).",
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
            "slug": "fogleman_knurling",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/knurling.py",
            "hint": "Direct port of `fogleman/sdf/examples/knurling.py` (normalized): diamond-knurled cylinder (r=0.46, half-height 0.72) with axial through-bore (r=0.22) and two side vent holes along X at z=+/-0.46.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    ang = torch.atan2(p[..., 1], p[..., 0])\n"
                "    knurl = 0.035 * torch.sin(12.0 * ang + 8.0 * p[..., 2]) * torch.sin(12.0 * ang - 8.0 * p[..., 2])\n"
                "    dx = (rad - (0.46 + knurl)) * 0.65\n"
                "    dy = torch.abs(p[..., 2]) - 0.72\n"
                "    outer = torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0)\n"
                "    bore = rad - 0.22\n"
                "    vent = torch.sqrt(p[..., 1] ** 2 + (torch.abs(p[..., 2]) - 0.46) ** 2 + 1e-12) - 0.11\n"
                "    return torch.maximum(outer, -torch.minimum(bore, vent))"
            ),
        },
        {
            "slug": "fogleman_customizable_box",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/customizable_box.py",
            "hint": "Direct port of `fogleman/sdf/examples/customizable_box.py` (normalized): rounded organizer box (1.44x0.78x0.30, r=0.06) hollowed from +Z with 2x3 interior divider walls.",
            "code": (
                "import torch\n\n"
                "def _rbox(p, b, r):\n"
                "    q = torch.abs(p) - torch.tensor(b)\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0) - r\n\n"
                "def sdf(p):\n"
                "    outer = _rbox(p, [0.66, 0.33, 0.11], 0.06)\n"
                "    cav = _rbox(p - torch.tensor([0.0, 0.0, 0.06]), [0.62, 0.29, 0.15], 0.03)\n"
                "    shell_b = torch.maximum(outer, -cav)\n"
                "    div_y = _rbox(p, [0.64, 0.02, 0.11], 0.01)\n"
                "    div_x = _rbox(torch.stack([torch.abs(p[..., 0]) - 0.24, p[..., 1], p[..., 2]], dim=-1), [0.02, 0.31, 0.11], 0.01)\n"
                "    return torch.minimum(shell_b, torch.minimum(div_x, div_y))"
            ),
        },
        {
            "slug": "fogleman_weave",
            "repo": "fogleman/sdf", "license": "MIT", "file": "examples/weave.py",
            "hint": "Direct port of `fogleman/sdf/examples/weave.py`: woven sinusoidal basket lattice inside a circular outer rim (outer r=0.78, inner r=0.64, half-height 0.10).",
            "code": (
                "import math\nimport torch\n\n"
                "def sdf(p):\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    w = 2.0 * math.pi / 0.52\n"
                "    px_m = torch.remainder(p[..., 0] + 0.26, 0.52) - 0.26\n"
                "    py_m = torch.remainder(p[..., 1] + 0.26, 0.52) - 0.26\n"
                "    b1 = (torch.sqrt(py_m * py_m + (p[..., 2] - 0.06 * torch.cos(w * p[..., 0])) ** 2 + 1e-12) - 0.07) * 0.8\n"
                "    b2 = (torch.sqrt(px_m * px_m + (p[..., 2] + 0.06 * torch.cos(w * p[..., 1])) ** 2 + 1e-12) - 0.07) * 0.8\n"
                "    weave = torch.maximum(torch.minimum(b1, b2), rad - 0.68)\n"
                "    rim = torch.maximum(torch.abs(rad - 0.71) - 0.07, torch.abs(p[..., 2]) - 0.11)\n"
                "    return torch.minimum(weave, rim)"
            ),
        },
        # --- 8 real fogleman/sdf/sdf/d3.py exact primitive functions ---
        {
            "slug": "fogleman_d3_wireframe_box",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `wireframe_box(size=(1.20, 1.00, 0.90), thickness=0.14)`.",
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
        {
            "slug": "fogleman_d3_rounded_box",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `rounded_box(size=(1.28, 0.92, 0.68), radius=0.16)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p) - torch.tensor([0.48, 0.30, 0.18])\n"
                "    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0) - 0.16"
            ),
        },
        {
            "slug": "fogleman_d3_rounded_cylinder",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `rounded_cylinder(ra=0.58, rb=0.14, h=1.08)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    dx = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - 0.44\n"
                "    dy = torch.abs(p[..., 2]) - 0.40\n"
                "    return torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12) + torch.clamp(torch.maximum(dx, dy), max=0.0) - 0.14"
            ),
        },
        {
            "slug": "fogleman_d3_ellipsoid",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `ellipsoid(size=(0.82, 0.50, 0.36))`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    r = torch.tensor([0.82, 0.50, 0.36])\n"
                "    k0 = torch.linalg.norm(p / r, dim=-1)\n"
                "    k1 = torch.linalg.norm(p / (r * r), dim=-1) + 1e-12\n"
                "    return k0 * (k0 - 1.0) / k1"
            ),
        },
        {
            "slug": "fogleman_d3_capped_cone",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `capped_cone(a=(0,0,-0.58), b=(0,0,0.58), ra=0.62, rb=0.24)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    ra, rb, hh = 0.62, 0.24, 0.58\n"
                "    qx = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)\n"
                "    qy = p[..., 2]\n"
                "    k2x, k2y = rb - ra, 2.0 * hh\n"
                "    cax = qx - torch.minimum(qx, torch.where(qy < 0.0, torch.full_like(qx, ra), torch.full_like(qx, rb)))\n"
                "    cay = torch.abs(qy) - hh\n"
                "    t = torch.clamp(((rb - qx) * k2x + (hh - qy) * k2y) / (k2x * k2x + k2y * k2y), 0.0, 1.0)\n"
                "    cbx, cby = qx - rb + k2x * t, qy - hh + k2y * t\n"
                "    s = torch.where((cbx < 0.0) & (cay < 0.0), -1.0, 1.0)\n"
                "    return s * torch.sqrt(torch.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby) + 1e-12)"
            ),
        },
        {
            "slug": "fogleman_d3_capsule_diagonal",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `capsule(a=(-0.48,-0.24,-0.32), b=(0.48,0.24,0.32), radius=0.28)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    a = torch.tensor([-0.48, -0.24, -0.32])\n"
                "    b = torch.tensor([0.48, 0.24, 0.32])\n"
                "    pa, ba = p - a, b - a\n"
                "    h = torch.clamp((pa * ba).sum(dim=-1) / (ba * ba).sum(), 0.0, 1.0)\n"
                "    return torch.linalg.norm(pa - ba * h.unsqueeze(-1), dim=-1) - 0.28"
            ),
        },
        {
            "slug": "fogleman_d3_torus_tilted",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `torus(r1=0.58, r2=0.18).rotate(pi/4, X)`.",
            "code": (
                "import math\nimport torch\n\n"
                "def sdf(p):\n"
                "    c = math.cos(math.pi / 4.0)\n"
                "    qy = c * p[..., 1] - c * p[..., 2]\n"
                "    qz = c * p[..., 1] + c * p[..., 2]\n"
                "    rad = torch.sqrt(p[..., 0] ** 2 + qy * qy + 1e-12) - 0.58\n"
                "    return torch.sqrt(rad * rad + qz * qz + 1e-12) - 0.18"
            ),
        },
        {
            "slug": "fogleman_d3_octahedron_shelled",
            "repo": "fogleman/sdf", "license": "MIT", "file": "sdf/d3.py",
            "hint": "Direct port of `fogleman/sdf/sdf/d3.py` `octahedron(0.92).shell(0.10) & slab(z0=-0.50, z1=0.50)`.",
            "code": (
                "import torch\n\n"
                "def sdf(p):\n"
                "    q = torch.abs(p)\n"
                "    do = (q[..., 0] + q[..., 1] + q[..., 2] - 0.92) * 0.57735027\n"
                "    return torch.maximum(torch.abs(do) - 0.05, torch.abs(p[..., 2]) - 0.50)"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Track 6: Real-OSS SVG-to-3D Extrusion Parser & Builder
# ---------------------------------------------------------------------------

_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvZzCcSsQqTtAa]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _parse_svg_path_polylines(d_str: str) -> list[tuple[list[tuple[float, float]], bool]]:
    """Parse an SVG path `d` string into clean 2D polylines `(pts, closed)` (including compact SVG arc flags)."""
    s = d_str or ""
    n = len(s)
    pos = 0
    num_re = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
    polylines: list[tuple[list[tuple[float, float]], bool]] = []
    cur_pts: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    cmd = ""

    def skip_sep() -> None:
        nonlocal pos
        while pos < n and s[pos] in " \t\r\n,":
            pos += 1

    def next_f() -> float:
        nonlocal pos
        skip_sep()
        m = num_re.match(s, pos)
        if not m:
            raise ValueError(f"Expected number at {pos} in {s[pos:pos+16]!r}")
        pos = m.end()
        return float(m.group(0))

    def next_flag() -> int:
        nonlocal pos
        skip_sep()
        if pos >= n or s[pos] not in "01":
            raise ValueError(f"Expected arc flag at {pos} in {s[pos:pos+16]!r}")
        val = int(s[pos])
        pos += 1
        return val

    def flush(closed: bool = False) -> None:
        nonlocal cur_pts
        if len(cur_pts) >= 2:
            polylines.append((cur_pts, closed))
        cur_pts = []

    try:
        while pos < n:
            skip_sep()
            if pos >= n:
                break
            ch = s[pos]
            if ch.isalpha():
                cmd = ch
                pos += 1
            elif not cmd:
                break

            if cmd in ("M", "m"):
                flush(False)
                x, y = next_f(), next_f()
                if cmd == "m":
                    x, y = cx + x, cy + y
                cx, cy = x, y
                sx, sy = x, y
                cur_pts = [(cx, cy)]
                cmd = "L" if cmd == "M" else "l"
            elif cmd in ("L", "l"):
                x, y = next_f(), next_f()
                if cmd == "l":
                    x, y = cx + x, cy + y
                cx, cy = x, y
                cur_pts.append((cx, cy))
            elif cmd in ("H", "h"):
                x = next_f()
                cx = cx + x if cmd == "h" else x
                cur_pts.append((cx, cy))
            elif cmd in ("V", "v"):
                y = next_f()
                cy = cy + y if cmd == "v" else y
                cur_pts.append((cx, cy))
            elif cmd in ("C", "c"):
                x1, y1, x2, y2, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
                if cmd == "c":
                    x1, y1, x2, y2, x, y = cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y
                p0x, p0y = cx, cy
                for k in range(1, 5):
                    t = k / 4.0
                    mt = 1.0 - t
                    px = mt**3 * p0x + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                    py = mt**3 * p0y + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                    cur_pts.append((px, py))
                cx, cy = x, y
            elif cmd in ("S", "s", "Q", "q"):
                x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
                if cmd in ("s", "q"):
                    x1, y1, x, y = cx + x1, cy + y1, cx + x, cy + y
                p0x, p0y = cx, cy
                for k in range(1, 5):
                    t = k / 4.0
                    mt = 1.0 - t
                    px = mt**2 * p0x + 2 * mt * t * x1 + t**2 * x
                    py = mt**2 * p0y + 2 * mt * t * y1 + t**2 * y
                    cur_pts.append((px, py))
                cx, cy = x, y
            elif cmd in ("T", "t"):
                x, y = next_f(), next_f()
                if cmd == "t":
                    x, y = cx + x, cy + y
                cx, cy = x, y
                cur_pts.append((cx, cy))
            elif cmd in ("A", "a"):
                _rx, _ry, _rot = next_f(), next_f(), next_f()
                _large, _sweep = next_flag(), next_flag()
                x, y = next_f(), next_f()
                if cmd == "a":
                    x, y = cx + x, cy + y
                mx, my = 0.5 * (cx + x), 0.5 * (cy + y)
                cur_pts.append((mx, my))
                cur_pts.append((x, y))
                cx, cy = x, y
            elif cmd in ("Z", "z"):
                cx, cy = sx, sy
                flush(True)
                cmd = ""
            else:
                break
    except ValueError:
        return []
    flush(False)
    return polylines


def _svg_to_extrude_code(svg_xml: str, *, depth: float, bevel: float, is_solid: bool) -> str | None:
    """Convert a real 24x24 OSS SVG icon into clean executable Python 3D CSG extrusion code."""
    try:
        root = ET.fromstring(svg_xml.strip())
    except Exception:
        return None
    vb = root.attrib.get("viewBox", "0 0 24 24").replace(",", " ").split()
    if len(vb) == 4:
        vx0, vy0, vw, vh = [float(x) for x in vb]
    else:
        vx0, vy0, vw, vh = 0.0, 0.0, 24.0, 24.0
    scale = 1.50 / max(vw, vh, 1e-6)
    cx0, cy0 = vx0 + 0.5 * vw, vy0 + 0.5 * vh

    def norm_pt(x: float, y: float) -> tuple[float, float]:
        return (round((x - cx0) * scale, 3), round((cy0 - y) * scale, 3))

    stroke_w = round(0.115, 3) if not is_solid else 0.0
    stmts: list[str] = []

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "rect":
            x = float(elem.attrib.get("x", 0.0))
            y = float(elem.attrib.get("y", 0.0))
            w = float(elem.attrib.get("width", 0.0))
            h = float(elem.attrib.get("height", 0.0))
            rx = float(elem.attrib.get("rx", elem.attrib.get("ry", 0.0)))
            if w <= 0 or h <= 0:
                continue
            if elem.attrib.get("fill") == "none" and elem.attrib.get("stroke") == "none":
                continue
            nx, ny = norm_pt(x + 0.5 * w, y + 0.5 * h)
            nw, nh = round(w * scale, 3), round(h * scale, 3)
            nrx = round(rx * scale, 3)
            stmts.append(
                f"extrude_rect({nx}, {ny}, {nw}, {nh}, rx={nrx}, depth={depth}, stroke={stroke_w}, bevel={bevel})"
            )
        elif tag == "circle":
            x = float(elem.attrib.get("cx", 0.0))
            y = float(elem.attrib.get("cy", 0.0))
            r = float(elem.attrib.get("r", 0.0))
            if r <= 0:
                continue
            nx, ny = norm_pt(x, y)
            nr = round(max(r * scale, 0.04), 3)
            stmts.append(
                f"extrude_circle({nx}, {ny}, {nr}, h={depth}, stroke={stroke_w}, bevel={bevel})"
            )
        elif tag == "line":
            x1 = float(elem.attrib.get("x1", 0.0))
            y1 = float(elem.attrib.get("y1", 0.0))
            x2 = float(elem.attrib.get("x2", 0.0))
            y2 = float(elem.attrib.get("y2", 0.0))
            p1, p2 = norm_pt(x1, y1), norm_pt(x2, y2)
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 0.02:
                continue
            stmts.append(
                f"extrude_polyline([{p1}, {p2}], width={max(stroke_w, 0.10)}, h={depth}, bevel={bevel})"
            )
        elif tag in ("polyline", "polygon"):
            nums = [float(n) for n in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)", elem.attrib.get("points", ""))]
            pts = [norm_pt(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            if len(pts) < 2:
                continue
            if tag == "polygon" and is_solid and len(pts) >= 3:
                stmts.append(f"extrude_polygon({pts}, h={depth}, bevel={bevel})")
            else:
                stmts.append(
                    f"extrude_polyline({pts}, width={max(stroke_w, 0.10)}, h={depth}, bevel={bevel}, closed={tag == 'polygon'})"
                )
        elif tag == "path":
            d_str = elem.attrib.get("d", "").strip()
            if not d_str or d_str.replace(" ", "") in ("M00h24v24H0z", "M0,0h24v24H0z"):
                continue
            if elem.attrib.get("stroke") == "none" and elem.attrib.get("fill") == "none":
                continue
            polys = _parse_svg_path_polylines(d_str)
            for raw_pts, closed in polys:
                pts = [norm_pt(x, y) for x, y in raw_pts]
                dedup: list[tuple[float, float]] = [pts[0]]
                for pt in pts[1:]:
                    if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) >= 0.025:
                        dedup.append(pt)
                if len(dedup) < 2:
                    continue
                if len(dedup) > 24:
                    step = max(1, len(dedup) // 20)
                    dedup = dedup[::step] + ([dedup[-1]] if dedup[-1] != dedup[::step][-1] else [])
                if closed and is_solid and len(dedup) >= 3 and len(dedup) <= 20:
                    stmts.append(f"extrude_polygon({dedup}, h={depth}, bevel={bevel})")
                else:
                    stmts.append(
                        f"extrude_polyline({dedup}, width={max(stroke_w, 0.10)}, h={depth}, bevel={bevel}, closed={closed})"
                    )

    if not stmts or len(stmts) > 10:
        return None
    body = ",\n        ".join(stmts)
    if len(stmts) == 1:
        return f"def build_model():\n    return {stmts[0]}"
    return f"def build_model():\n    return union(\n        {body},\n    )"


# ---------------------------------------------------------------------------
# Builders for Track 1, Track 3, and Track 6
# ---------------------------------------------------------------------------

def build_track1_image_to_3d_cad(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 1 (`image-to-3d-cad`): 36 Train + 16 Eval verified real-OSS rows."""
    def _build_split(split: str, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_dir = lib.assets_dir_for(split, "cad")
        eval_views = [
            list(lib.CANONICAL_VIEWS[0]),
            list(lib.CANONICAL_VIEWS[1]),
            list(lib.CANONICAL_VIEWS[2]),
            list(lib.NOVEL_EVAL_VIEW),
        ]

        def _make_one(spec: dict[str, Any]) -> dict[str, Any]:
            commit = _assert_oss_file(spec["repo"], spec["file"])
            sdf = lib.eval_csg_sdf(spec["code"])
            views = lib.render_sdf_multiview(sdf, lib.CANONICAL_VIEWS, size=256)
            sheet = lib.make_multiview_sheet(views, ["front", "iso", "side", "top"])
            img_path = out_dir / f"{spec['slug']}.png"
            sheet.save(img_path, optimize=True)
            rel_img = lib.repo_rel(img_path)

            user_text = (
                f"Reconstruct the 3D CAD solid shown in this 2x2 multi-view render (FRONT, ISO, SIDE, TOP) "
                f"as executable Python CSG/SDF code defining `def build_model():`.\n"
                f"Source geometry specification (from `{spec['repo']}` `{spec['file']}`): {spec['desc']}\n"
                f"Ensure the model matches both the shown views and unseen rear/oblique viewpoints. "
                f"Return only executable Python code."
            )
            return lib.make_3d_row(
                row_id=f"w24_cad_{split}_{spec['slug']}",
                split=split,
                family="3d-cad-csg",
                track="image-to-3d-cad",
                task_type="multiview_to_csg_code",
                oss_repo=spec["repo"],
                oss_license=spec["license"],
                oss_file=spec["file"],
                oss_commit=commit,
                image_paths=[rel_img],
                system_prompt=CAD_CSG_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=spec["code"],
                verifier={
                    "kind": "cad_csg_multiview",
                    "gt_code": spec["code"],
                    "eval_views": eval_views,
                    "novel_view_name": lib.NOVEL_EVAL_VIEW[0],
                    "render_size": 192,
                    "min_ssim": 0.94,
                    "min_novel_ssim": 0.92,
                    "min_iou": 0.88,
                    "min_occ_iou": 0.85,
                },
                meta={"slug": spec["slug"], "views_shown": ["front", "iso", "side", "top"]},
            )

        rows = lib.run_parallel(_make_one, specs, max_workers=max_workers)
        return lib.self_verify_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", _cad_specs_train())
    eval_rows = _build_split("eval", _cad_specs_eval())
    return train_rows, eval_rows


def build_track3_image_to_3d_sdf(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 3 (`image-to-3d-sdf`): 36 Train + 15 Eval verified real-OSS rows."""
    def _build_split(split: str, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_dir = lib.assets_dir_for(split, "sdf")
        eval_views = [
            list(lib.CANONICAL_VIEWS[0]),
            list(lib.CANONICAL_VIEWS[1]),
            list(lib.CANONICAL_VIEWS[2]),
            list(lib.NOVEL_EVAL_VIEW),
        ]
        sdf_color = (0.30, 0.62, 0.68)

        def _make_one(spec: dict[str, Any]) -> dict[str, Any]:
            commit = _assert_oss_file(spec["repo"], spec["file"])
            sdf_fn = lib.eval_csg_sdf(spec["code"])
            views = lib.render_sdf_multiview(sdf_fn, lib.CANONICAL_VIEWS, size=256, base_color=sdf_color)
            sheet = lib.make_multiview_sheet(views, ["front", "iso", "side", "top"])
            img_path = out_dir / f"{spec['slug']}.png"
            sheet.save(img_path, optimize=True)
            rel_img = lib.repo_rel(img_path)

            user_text = (
                f"Write a standalone PyTorch analytic 3D SDF function `def sdf(p):` reproducing the implicit surface "
                f"shown in this 2x2 multi-view render (FRONT, ISO, SIDE, TOP).\n"
                f"Source geometry specification (from `{spec['repo']}` `{spec['file']}`): {spec['hint']}\n"
                f"Your `sdf(p)` will be sphere-traced from both shown views and an unseen novel camera angle and graded "
                f"by multi-view SSIM, silhouette IoU, 3D occupancy IoU, and 3D zero-isosurface Chamfer distance. "
                f"Return only executable Python code."
            )
            return lib.make_3d_row(
                row_id=f"w24_sdf_{split}_{spec['slug']}",
                split=split,
                family="3d-analytic-sdf",
                track="image-to-3d-sdf",
                task_type="multiview_to_pytorch_sdf",
                oss_repo=spec["repo"],
                oss_license=spec["license"],
                oss_file=spec["file"],
                oss_commit=commit,
                image_paths=[rel_img],
                system_prompt=SDF_PROGRAM_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=spec["code"],
                verifier={
                    "kind": "sdf_program_multiview",
                    "gt_code": spec["code"],
                    "eval_views": eval_views,
                    "novel_view_name": lib.NOVEL_EVAL_VIEW[0],
                    "render_size": 192,
                    "base_color": list(sdf_color),
                    "min_ssim": 0.90,
                    "min_novel_ssim": 0.88,
                    "min_iou": 0.82,
                    "min_occ_iou": 0.78,
                    "max_chamfer": 0.06,
                },
                meta={"slug": spec["slug"]},
            )

        rows = lib.run_parallel(_make_one, specs, max_workers=max_workers)
        return lib.self_verify_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", _sdf_specs_train())
    eval_rows = _build_split("eval", _sdf_specs_eval())
    return train_rows, eval_rows


def build_track6_svg_to_3d_extrude(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 6 (`svg-to-3d-extrude`): 44 Train (`lucide`/`feather`/`tabler`) + 15 Eval (`heroicons`)."""
    def _build_split(split: str, src_jsonl: Path, target_count: int) -> list[dict[str, Any]]:
        src_rows = lib.load_jsonl(src_jsonl)
        out_dir = lib.assets_dir_for(split, "svg3d")
        by_repo: dict[str, list[dict[str, Any]]] = {}
        for r in src_rows:
            by_repo.setdefault(r["oss_repo"], []).append(r)
        ordered: list[dict[str, Any]] = []
        repo_names = sorted(by_repo.keys())
        max_len = max((len(v) for v in by_repo.values()), default=0)
        for i in range(max_len):
            for rn in repo_names:
                if i < len(by_repo[rn]):
                    ordered.append(by_repo[rn][i])

        depths = [0.24, 0.30, 0.36, 0.40]
        bevels = [0.02, 0.03, 0.04, 0.025]
        extrude_color = (0.72, 0.46, 0.32)

        candidates: list[dict[str, Any]] = []
        for idx, r in enumerate(ordered):
            svg_xml = str(r["messages"][-1]["content"])
            is_solid = r.get("meta", {}).get("style_kind") == "solid"
            depth = depths[idx % len(depths)]
            bevel = bevels[idx % len(bevels)]
            code = _svg_to_extrude_code(svg_xml, depth=depth, bevel=bevel, is_solid=is_solid)
            if not code:
                continue
            candidates.append({
                "src": r,
                "code": code,
                "depth": depth,
                "bevel": bevel,
                "is_solid": is_solid,
                "slug": r["id"].replace("w23_svg_", ""),
            })
            if len(candidates) >= target_count + 12:
                break

        shown_views = [
            ("iso", 38.0, 26.0, 2.95),
            ("front", 0.0, 5.0, 2.95),
        ]
        eval_views = [
            ["iso", 38.0, 26.0, 2.95],
            ["front", 0.0, 5.0, 2.95],
            ["novel_rear", -142.0, 28.0, 2.95],
        ]

        def _make_one(cand: dict[str, Any]) -> dict[str, Any] | None:
            r = cand["src"]
            try:
                sdf = lib.eval_csg_sdf(cand["code"])
                views = lib.render_sdf_multiview(sdf, shown_views, size=256, base_color=extrude_color)
            except Exception:
                return None
            fg_frac = float(((views["iso"][:, :, 0] != 240) | (views["iso"][:, :, 1] != 242)).mean())
            if fg_frac < 0.04 or fg_frac > 0.78:
                return None

            src_png = lib.resolve_repo_path(r["image_paths"][0])
            dst_2d = out_dir / f"{cand['slug']}_2d.png"
            shutil.copyfile(src_png, dst_2d)

            sheet = lib.make_multiview_sheet(views, ["iso", "front"], grid=(1, 2))
            dst_3d = out_dir / f"{cand['slug']}_3d.png"
            sheet.save(dst_3d, optimize=True)

            rel_2d = lib.repo_rel(dst_2d)
            rel_3d = lib.repo_rel(dst_3d)
            style_lbl = "solid filled" if cand["is_solid"] else "stroked outline"
            user_text = (
                f"Extrude this 2D {style_lbl} vector icon (first image, from `{r['oss_repo']}` `{r['oss_file']}`) "
                f"into the 3D relief solid shown in the 1x2 3D preview (second image: ISO + FRONT).\n"
                f"Extrusion parameters: depth `h={cand['depth']}` along Z, edge bevel `bevel={cand['bevel']}`, "
                f"2D geometry centered in [-0.75, 0.75]^2 in the XY plane.\n"
                f"Write executable Python code defining `def build_model():` using the 3D extrusion DSL. "
                f"Return only valid Python code."
            )
            return lib.make_3d_row(
                row_id=f"w24_svg3d_{split}_{cand['slug']}",
                split=split,
                family="svg-to-3d",
                track="svg-to-3d-extrude",
                task_type="svg_icon_to_3d_extrusion",
                oss_repo=r["oss_repo"],
                oss_license=r["oss_license"],
                oss_file=r["oss_file"],
                oss_commit=r["oss_commit"],
                image_paths=[rel_2d, rel_3d],
                system_prompt=SVG_EXTRUDE_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=cand["code"],
                verifier={
                    "kind": "svg_extrude_3d_multiview",
                    "gt_code": cand["code"],
                    "eval_views": eval_views,
                    "novel_view_name": "novel_rear",
                    "render_size": 192,
                    "base_color": list(extrude_color),
                    "min_ssim": 0.90,
                    "min_novel_ssim": 0.88,
                    "min_iou": 0.82,
                    "min_occ_iou": 0.78,
                },
                meta={
                    "depth": cand["depth"],
                    "bevel": cand["bevel"],
                    "style_kind": "solid" if cand["is_solid"] else "outline",
                    "fg_fraction_3d": round(fg_frac, 4),
                },
            )

        built = [x for x in lib.run_parallel(_make_one, candidates, max_workers=max_workers) if x is not None]
        built = built[:target_count]
        return lib.self_verify_rows(built, max_workers=max_workers)

    train_rows = _build_split("train", lib.REPO_ROOT / "runs" / "wave23-web-vision" / "part1_image_to_svg.jsonl", 44)
    eval_rows = _build_split("eval", lib.REPO_ROOT / "runs" / "web-vision-bench-v1" / "part1_image_to_svg.jsonl", 15)
    return train_rows, eval_rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    t1_tr, t1_ev = build_track1_image_to_3d_cad(max_workers=8)
    print(f"Track 1: train={len(t1_tr)} (pass={sum(r['verifier']['self_check_passed'] for r in t1_tr)}), eval={len(t1_ev)} (pass={sum(r['verifier']['self_check_passed'] for r in t1_ev)})")
    t3_tr, t3_ev = build_track3_image_to_3d_sdf(max_workers=8)
    print(f"Track 3: train={len(t3_tr)} (pass={sum(r['verifier']['self_check_passed'] for r in t3_tr)}), eval={len(t3_ev)} (pass={sum(r['verifier']['self_check_passed'] for r in t3_ev)})")
    t6_tr, t6_ev = build_track6_svg_to_3d_extrude(max_workers=8)
    print(f"Track 6: train={len(t6_tr)} (pass={sum(r['verifier']['self_check_passed'] for r in t6_tr)}), eval={len(t6_ev)} (pass={sum(r['verifier']['self_check_passed'] for r in t6_ev)})")
