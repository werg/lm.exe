#!/usr/bin/env python3
"""Wave 24B: Native 3D CAD & Mesh Engine Tasks (`trimesh`, `manifold3d`, `shapely`, `scipy`).

Builds 3 real native industry-library 3D tracks (100% real OSS assets, strictly repo-disjoint
between train and eval, zero synthetic toy data):
  - Track A (`native-trimesh-boolean-csg`, 36 train / 14 eval):
      Real solid boolean CSG operations (`mesh.difference`, `mesh.union`, `mesh.intersection`
      via `engine="manifold"`) + `trimesh.creation.{box,cylinder,icosphere}` on watertight real
      OSS meshes from `meshes_manifest.json`. Verified by watertightness, exact volume,
      surface area, bbox, 3D surface Chamfer distance, and multi-view Phong render SSIM/IoU.
  - Track B (`native-mesh-repair-export`, 32 train / 12 eval):
      Real messy mesh repair & multi-format binary export (`trimesh`: merge vertices, remove
      degenerate faces, fill holes, fix inverted normals/winding, compute inertia tensor &
      convex hull ratio, export valid binary `.stl` or `.glb` bytes). Verified by reloading
      the exported bytes with `trimesh.load` + geometric & invariant checks.
  - Track C (`native-svg-shapely-extrude`, 28 train / 12 eval):
      Convert real OSS 2D SVG contours into watertight 3D `.stl` / `trimesh` solids via
      `shapely.geometry` + `trimesh.creation.extrude_polygon`. Verified by reloading binary `.stl`,
      watertightness, exact extruded volume (`area * height`), Z extent, and multi-view SSIM.

Outputs:
  - `runs/wave24b-native-3d/train.jsonl` (96 rows)
  - `runs/3d-model-bench-v1/native-3d-eval.jsonl` (38 rows)
  - `runs/wave24b-native-3d/audit.json`
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import manifold3d
import numpy as np
from PIL import Image
import scipy
import scipy.spatial
import shapely
from shapely.affinity import scale as shapely_scale
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union
import trimesh

_TOOLS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import wave24_3d_lib as lib  # noqa: E402


TRAIN_OUT_DIR = _REPO_ROOT / "runs" / "wave24b-native-3d"
EVAL_OUT_DIR = _REPO_ROOT / "runs" / "3d-model-bench-v1"
TRAIN_JSONL = TRAIN_OUT_DIR / "train.jsonl"
EVAL_JSONL = EVAL_OUT_DIR / "native-3d-eval.jsonl"
AUDIT_JSON = TRAIN_OUT_DIR / "audit.json"

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------

TRACK_A_SYSTEM_PROMPT = """You are an expert 3D CAD & Computational Solid Geometry engineer using `trimesh` and `manifold3d`.
Given two 1x2 studio renders (Image 1: input 3D mesh ISO+FRONT; Image 2: target assembled solid ISO+FRONT) and an exact geometric CSG specification, write clean Python code implementing:
`def build_cad_assembly(mesh):`
which takes a watertight `trimesh.Trimesh` object `mesh`, constructs primitives via `trimesh.creation` (`box`, `cylinder`, `icosphere`) or transforms, executes exact solid boolean operations using `engine="manifold"` (`.difference(..., engine="manifold")`, `.union(..., engine="manifold")`, `.intersection(..., engine="manifold")`), and returns a single watertight `trimesh.Trimesh` solid.
Return only valid executable Python code."""

TRACK_B_SYSTEM_PROMPT = """You are an expert 3D Geometry Processing & Asset Pipeline engineer using `trimesh` and `numpy`.
Given a 1x2 studio render (ISO + FRONT) of a real 3D mesh whose raw file suffers from unmerged triangle-soup vertices, degenerate faces, holes, and/or inverted face windings, write clean Python code implementing:
`def repair_and_export(mesh):`
which repairs the input `trimesh.Trimesh` (`merge_vertices`, deduplicating/filtering faces, `remove_unreferenced_vertices`, `trimesh.repair.fill_holes`, `trimesh.repair.fix_normals`, and ensuring positive outward signed volume), computes exact geometric invariants (`is_watertight`, `num_vertices`, `num_faces`, `volume`, `surface_area`, `convex_hull_ratio`, `inertia_tensor`), and exports valid binary `.stl` or `.glb` bytes via `mesh.export(file_type=...)`.
Note on `trimesh` 5.x API:
- `rep.merge_vertices()`, `rep.update_faces(...)`, `rep.remove_unreferenced_vertices()`, `trimesh.repair.fix_normals(rep)`, and `rep.invert()` mutate the mesh in-place and return `None`; `trimesh.repair.fill_holes(rep)` mutates in-place and returns a `bool` (do not reassign `rep = ...`).
- Legacy trimesh 3/4 methods `remove_degenerate_faces()` and `remove_duplicate_faces()` were REMOVED in trimesh 5.x; instead use `rep.update_faces(rep.nondegenerate_faces())` and `rep.update_faces(rep.unique_faces())`.
Return a dictionary `{"data": bytes, "format": fmt, "metrics": {...}}`. Return only valid executable Python code."""

TRACK_C_SYSTEM_PROMPT = """You are an expert 2D-to-3D CAD Vector Extrusion engineer using `shapely` and `trimesh`.
Given a 2D vector icon PNG (Image 1), a 1x2 3D extruded solid preview PNG (Image 2: ISO + FRONT), and the normalized 2D vector contour / SVG specification, write clean Python code implementing:
`def build_extruded_stl():`
which builds valid 2D `shapely.geometry` polygons (`Polygon`, `LineString(...).buffer(...)`, `Point(...).buffer(...)`, `shapely.box`, `unary_union`, `symmetric_difference`), extrudes each polygon into a watertight 3D solid via `trimesh.creation.extrude_polygon(poly, height=...)`, concatenates multi-part solids, exports valid binary `.stl` bytes via `.export(file_type="stl")`, and returns `(mesh, stl_bytes)`.
Return only valid executable Python code."""


# ---------------------------------------------------------------------------
# Path & Assistant Output Helpers
# ---------------------------------------------------------------------------

def _assets_dir(split: str, subdir: str) -> Path:
    if split == "train":
        target = TRAIN_OUT_DIR / "assets" / subdir
    elif split == "eval":
        target = EVAL_OUT_DIR / "assets" / "native3d" / subdir
    else:
        raise ValueError(f"Unknown split: {split!r}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _make_assistant_parts(thinking: str, code: str) -> list[dict[str, str]]:
    return [
        {"type": "thinking", "thinking": thinking.strip()},
        {"type": "text", "text": code.strip()},
    ]


def _extract_assistant_code(prediction: Any) -> str:
    if isinstance(prediction, list):
        chunks = [
            str(part.get("text", ""))
            for part in prediction
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        raw = "\n".join(chunks).strip()
    else:
        raw = str(prediction or "").strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    return lib.strip_markdown_fences(raw)


# ---------------------------------------------------------------------------
# Sandboxed Native 3D Execution Environment
# ---------------------------------------------------------------------------

_FORBIDDEN_RE = re.compile(
    r"\b(__import__|eval|exec|compile|globals|locals|vars|getattr|setattr|delattr|"
    r"breakpoint|input|__subclasses__|__bases__|__mro__|__globals__|__builtins__|__class__)\b"
    r"|\bopen\s*\("
)

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "bytes": bytes,
    "bytearray": bytearray,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "map": map,
    "filter": filter,
    "slice": slice,
    "repr": repr,
    "callable": callable,
    "hasattr": hasattr,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "AttributeError": AttributeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "NotImplementedError": NotImplementedError,
    "True": True,
    "False": False,
    "None": None,
}

_ALLOWED_MODULES: dict[str, Any] = {
    "trimesh": trimesh,
    "manifold3d": manifold3d,
    "shapely": shapely,
    "scipy": scipy,
    "numpy": np,
    "np": np,
    "math": math,
    "io": io,
    "json": json,
}


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root not in _ALLOWED_MODULES:
        raise ImportError(f"Import not permitted in native 3D sandbox: {name!r}")
    mod = __import__(name, globals_, locals_, fromlist, level)
    return mod


def eval_native_3d_script(prediction: Any) -> dict[str, Any]:
    """Compile and execute sandboxed Python code using trimesh/manifold3d/shapely/scipy."""
    src = _extract_assistant_code(prediction)
    if not src:
        raise ValueError("Empty code prediction")
    if _FORBIDDEN_RE.search(src):
        raise ValueError("Forbidden identifier in candidate native 3D code")

    builtins_copy = dict(_SAFE_BUILTINS)
    builtins_copy["__import__"] = _safe_import
    ns: dict[str, Any] = {
        "__builtins__": builtins_copy,
        "trimesh": trimesh,
        "manifold3d": manifold3d,
        "shapely": shapely,
        "GeometryCollection": GeometryCollection,
        "Polygon": Polygon,
        "MultiPolygon": MultiPolygon,
        "LineString": LineString,
        "Point": Point,
        "unary_union": unary_union,
        "scipy": scipy,
        "np": np,
        "numpy": np,
        "math": math,
        "io": io,
        "json": json,
    }
    exec(compile(src, "<wave24b_native_3d>", "exec"), ns, ns)
    return ns


# ---------------------------------------------------------------------------
# Mesh & Render Helpers
# ---------------------------------------------------------------------------

def _load_clean_watertight(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(mesh)
    trimesh.repair.fix_normals(mesh)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _trimesh_to_vf(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    V = np.asarray(mesh.vertices, dtype=np.float32)
    F = np.asarray(mesh.faces, dtype=np.int32)
    return V, F


def _chamfer_trimesh(m1: trimesh.Trimesh, m2: trimesh.Trimesh, n_pts: int = 1536, seed: int = 17) -> float:
    V1, F1 = _trimesh_to_vf(m1)
    V2, F2 = _trimesh_to_vf(m2)
    pts1 = lib.sample_mesh_surface(V1, F1, n_points=n_pts, seed=seed)
    pts2 = lib.sample_mesh_surface(V2, F2, n_points=n_pts, seed=seed)
    return float(lib.chamfer_distance_3d(pts1, pts2))


def _render_trimesh_views(
    mesh: trimesh.Trimesh,
    views: list[tuple[str, float, float, float]],
    *,
    size: int = 256,
    base_color: tuple[float, float, float] = (0.35, 0.56, 0.78),
) -> dict[str, np.ndarray]:
    V, F = _trimesh_to_vf(mesh)
    return lib.render_mesh_multiview(V, F, views, size=size, base_color=base_color)


# ---------------------------------------------------------------------------
# Track A: `native-trimesh-boolean-csg` (36 Train / 14 Eval)
# ---------------------------------------------------------------------------

def _boolean_recipe_specs(mesh: trimesh.Trimesh, op_kind: str, variant_idx: int) -> dict[str, Any] | None:
    bmin, bmax = mesh.bounds
    ext = bmax - bmin
    mid = 0.5 * (bmin + bmax)
    cx, cy, cz = [float(x) for x in mesh.centroid]
    mx, my, mz = [float(x) for x in mid]

    if op_kind == "through_bore_z":
        r = round(float(min(ext[0], ext[1]) * (0.16 + 0.03 * (variant_idx % 2))), 4)
        h = round(float(ext[2] * 1.45), 4)
        desc = (
            f"Subtract a vertical cylindrical through-bore along Z (`trimesh.creation.cylinder("
            f"radius={r}, height={h}, sections=32)`) translated to `[{cx:.4f}, {cy:.4f}, {mz:.4f}]` "
            f"using `mesh.difference(bore, engine='manifold')`."
        )
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    bore = trimesh.creation.cylinder(radius={r}, height={h}, sections=32)\n"
            f"    bore.apply_translation([{cx:.4f}, {cy:.4f}, {mz:.4f}])\n"
            "    return mesh.difference(bore, engine='manifold')\n"
        )
        thinking = (
            f"Input mesh bounds: min={np.round(bmin, 4).tolist()}, max={np.round(bmax, 4).tolist()}, "
            f"centroid={[round(cx, 4), round(cy, 4), round(cz, 4)]}. "
            f"Construct a Z-aligned cylinder of radius {r} and height {h} centered at ({cx:.4f}, {cy:.4f}, {mz:.4f}) "
            f"so it cleanly spans the full Z extent, then subtract it with manifold boolean difference."
        )
        return {"op_id": op_kind, "desc": desc, "code": code, "thinking": thinking}

    if op_kind == "mounting_plate_union":
        px = round(float(ext[0] * 1.15), 4)
        py = round(float(ext[1] * 1.15), 4)
        pz = 0.14
        tz = round(float(bmin[2] + 0.03), 4)
        desc = (
            f"Create a rectangular mounting base plate (`trimesh.creation.box(extents=[{px}, {py}, {pz}])`) "
            f"translated to `[{mx:.4f}, {my:.4f}, {tz}]` (so it embeds slightly into the mesh base for a manifold weld) "
            f"and combine via `mesh.union(plate, engine='manifold')`."
        )
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    plate = trimesh.creation.box(extents=[{px}, {py}, {pz}])\n"
            f"    plate.apply_translation([{mx:.4f}, {my:.4f}, {tz}])\n"
            "    return mesh.union(plate, engine='manifold')\n"
        )
        thinking = (
            f"To weld a solid base mounting plate without coplanar degeneracy, size the box to "
            f"[{px}, {py}, {pz}] and place its center at Z={tz} (overlapping bmin_z={bmin[2]:.4f}). "
            f"Execute `mesh.union(plate, engine='manifold')` for a watertight result."
        )
        return {"op_id": op_kind, "desc": desc, "code": code, "thinking": thinking}

    if op_kind == "hollow_shell":
        scale_f = round(0.62 + 0.04 * (variant_idx % 2), 3)
        desc = (
            f"Hollow the solid by creating a scaled inner cavity copy: clone `mesh`, translate by `-centroid` "
            f"(`{[-round(cx,4), -round(cy,4), -round(cz,4)]}`), uniformly scale by `{scale_f}`, translate back by "
            f"`+centroid`, and subtract via `mesh.difference(inner, engine='manifold')`."
        )
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            "    c = mesh.centroid.copy()\n"
            "    inner = mesh.copy()\n"
            "    inner.apply_translation(-c)\n"
            f"    inner.apply_scale({scale_f})\n"
            "    inner.apply_translation(c)\n"
            "    return mesh.difference(inner, engine='manifold')\n"
        )
        thinking = (
            f"Copy the watertight input mesh, center at its volume centroid {[round(cx,4), round(cy,4), round(cz,4)]}, "
            f"apply uniform scale {scale_f}, translate back, and subtract using `mesh.difference(inner, engine='manifold')`."
        )
        return {"op_id": op_kind, "desc": desc, "code": code, "thinking": thinking}

    if op_kind == "chamfered_pedestal_mount":
        bw = round(float(max(ext[0], ext[1]) * 1.12), 4)
        bh = 0.14
        cr = round(float(min(ext[0], ext[1]) * 0.36), 4)
        ch = 0.16
        z_base = round(float(bmin[2] - 0.10), 4)
        z_riser = round(float(bmin[2] + 0.02), 4)
        bolt_r = round(float(bw * 0.065), 4)
        off = round(float(bw * 0.36), 4)
        desc = (
            f"Build a two-tier pedestal mount below the part: a square base `box(extents=[{bw}, {bw}, {bh}])` at "
            f"`[{mx:.4f}, {my:.4f}, {z_base}]` unioned with a cylindrical riser `cylinder(radius={cr}, height={ch}, sections=32)` "
            f"at `[{mx:.4f}, {my:.4f}, {z_riser}]`, subtract two corner bolt-hole cylinders of radius `{bolt_r}` and height `{bh*2.0}` "
            f"at `({mx - off:.4f}, {my - off:.4f}, {z_base})` and `({mx + off:.4f}, {my + off:.4f}, {z_base})`, and union with `mesh`."
        )
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    base = trimesh.creation.box(extents=[{bw}, {bw}, {bh}])\n"
            f"    base.apply_translation([{mx:.4f}, {my:.4f}, {z_base}])\n"
            f"    riser = trimesh.creation.cylinder(radius={cr}, height={ch}, sections=32)\n"
            f"    riser.apply_translation([{mx:.4f}, {my:.4f}, {z_riser}])\n"
            "    pedestal = base.union(riser, engine='manifold')\n"
            f"    for sx, sy in [(-1, -1), (1, 1)]:\n"
            f"        hole = trimesh.creation.cylinder(radius={bolt_r}, height={bh * 2.0:.4f}, sections=24)\n"
            f"        hole.apply_translation([{mx:.4f} + sx * {off}, {my:.4f} + sy * {off}, {z_base}])\n"
            "        pedestal = pedestal.difference(hole, engine='manifold')\n"
            "    return mesh.union(pedestal, engine='manifold')\n"
        )
        thinking = (
            f"Assemble a stepped pedestal from a {bw}x{bw}x{bh} base box at Z={z_base} and a radius-{cr} riser at Z={z_riser} "
            f"so it embeds cleanly into bmin_z={bmin[2]:.4f}. Drill two diagonal corner bolt holes of radius {bolt_r}, "
            f"then union the pedestal with the input mesh using `engine='manifold'`."
        )
        return {"op_id": op_kind, "desc": desc, "code": code, "thinking": thinking}

    if op_kind == "spherical_crop_intersection":
        rad = round(float(np.max(ext) * 0.44), 4)
        desc = (
            f"Intersect the mesh with a bounding sphere (`trimesh.creation.icosphere(subdivisions=3, radius={rad})`) "
            f"centered at `[{mx:.4f}, {my:.4f}, {mz:.4f}]` using `mesh.intersection(sph, engine='manifold')`."
        )
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    sph = trimesh.creation.icosphere(subdivisions=3, radius={rad})\n"
            f"    sph.apply_translation([{mx:.4f}, {my:.4f}, {mz:.4f}])\n"
            "    return mesh.intersection(sph, engine='manifold')\n"
        )
        thinking = (
            f"Create a high-resolution icosphere (subdivisions=3, radius={rad}) centered at the mesh bounding-box midpoint "
            f"{[round(mx,4), round(my,4), round(mz,4)]} and compute exact solid intersection via `engine='manifold'`."
        )
        return {"op_id": op_kind, "desc": desc, "code": code, "thinking": thinking}

    if op_kind == "cross_slot_channel":
        sx_w = round(float(ext[0] * 1.35), 4)
        sx_d = round(float(ext[1] * 0.22), 4)
        sy_w = round(float(ext[0] * 0.22), 4)
        sy_d = round(float(ext[1] * 1.35), 4)
        sz = round(float(ext[2] * 0.45), 4)
        tz = round(float(bmax[2] - 0.12 * ext[2]), 4)
        desc = (
            f"Cut two orthogonal top cross-slot channels: subtract `box(extents=[{sx_w}, {sx_d}, {sz}])` and "
            f"`box(extents=[{sy_w}, {sy_d}, {sz}])`, each translated to `[{mx:.4f}, {my:.4f}, {tz}]`, "
            f"via `mesh.difference(..., engine='manifold')`."
        )
        code = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    slot_x = trimesh.creation.box(extents=[{sx_w}, {sx_d}, {sz}])\n"
            f"    slot_x.apply_translation([{mx:.4f}, {my:.4f}, {tz}])\n"
            f"    slot_y = trimesh.creation.box(extents=[{sy_w}, {sy_d}, {sz}])\n"
            f"    slot_y.apply_translation([{mx:.4f}, {my:.4f}, {tz}])\n"
            "    out = mesh.difference(slot_x, engine='manifold')\n"
            "    return out.difference(slot_y, engine='manifold')\n"
        )
        thinking = (
            f"Construct two perpendicular rectangular cutter bars spanning X ({sx_w}) and Y ({sy_d}) positioned at Z={tz} "
            f"near the top of the part, then subtract both sequentially via `engine='manifold'`."
        )
        return {"op_id": op_kind, "desc": desc, "code": code, "thinking": thinking}

    raise ValueError(f"Unknown op_kind: {op_kind!r}")


def build_track_a_boolean_csg(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track A (`native-trimesh-boolean-csg`): 36 Train + 14 Eval."""
    op_kinds = [
        "through_bore_z",
        "mounting_plate_union",
        "hollow_shell",
        "chamfered_pedestal_mount",
        "spherical_crop_intersection",
        "cross_slot_channel",
    ]
    shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]
    eval_views = [
        ["iso", 42.0, 26.0, 3.1],
        ["front", 0.0, 8.0, 3.1],
        ["novel_rear", -138.0, 30.0, 3.1],
    ]

    def _collect_candidates(split: str, manifest_path: Path, target_count: int) -> list[dict[str, Any]]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        wt_entries: list[tuple[dict[str, Any], trimesh.Trimesh]] = []
        for entry in manifest:
            m = _load_clean_watertight(lib.resolve_repo_path(entry["mesh_obj"]))
            if m.is_watertight and m.is_volume and float(m.volume) > 1e-3:
                wt_entries.append((entry, m))

        cands: list[dict[str, Any]] = []
        round_idx = 0
        while len(cands) < target_count + 8 and round_idx < len(op_kinds) + 2:
            for idx, (entry, m) in enumerate(wt_entries):
                op_kind = op_kinds[(idx + round_idx) % len(op_kinds)]
                spec = _boolean_recipe_specs(m, op_kind, round_idx)
                if spec is None:
                    continue
                slug_full = f"{entry['slug']}__{op_kind}_r{round_idx}"
                if any(c["slug"] == slug_full for c in cands):
                    continue
                try:
                    ns = eval_native_3d_script(spec["code"])
                    out_mesh = ns["build_cad_assembly"](m.copy())
                    if (
                        not isinstance(out_mesh, trimesh.Trimesh)
                        or not out_mesh.is_watertight
                        or not out_mesh.is_volume
                        or float(out_mesh.volume) <= 1e-4
                        or len(out_mesh.faces) < 12
                    ):
                        continue
                    # Ensure meaningful boolean change vs input
                    if abs(float(out_mesh.volume) - float(m.volume)) < 1e-3:
                        continue
                except Exception:
                    continue
                cands.append({
                    "entry": entry,
                    "in_mesh": m,
                    "out_mesh": out_mesh,
                    "spec": spec,
                    "slug": slug_full,
                })
                if len(cands) >= target_count:
                    break
            round_idx += 1
        return cands[:target_count]

    def _build_split(split: str, manifest_path: Path, target_count: int) -> list[dict[str, Any]]:
        out_dir = _assets_dir(split, "track_a")
        cands = _collect_candidates(split, manifest_path, target_count)

        def _make_one(cand: dict[str, Any]) -> dict[str, Any]:
            entry = cand["entry"]
            in_mesh = cand["in_mesh"]
            out_mesh = cand["out_mesh"]
            spec = cand["spec"]

            in_views = _render_trimesh_views(in_mesh, shown_views, size=256, base_color=(0.45, 0.52, 0.62))
            out_views = _render_trimesh_views(out_mesh, shown_views, size=256, base_color=(0.30, 0.58, 0.78))
            in_sheet = lib.make_multiview_sheet(in_views, ["iso", "front"], grid=(1, 2))
            out_sheet = lib.make_multiview_sheet(out_views, ["iso", "front"], grid=(1, 2))

            p_in = out_dir / f"{cand['slug']}_in.png"
            p_out = out_dir / f"{cand['slug']}_out.png"
            in_sheet.save(p_in, optimize=True)
            out_sheet.save(p_out, optimize=True)

            rel_in = lib.repo_rel(p_in)
            rel_out = lib.repo_rel(p_out)
            user_text = (
                f"Perform a native `trimesh` + `manifold3d` solid CSG assembly on the real OSS mesh "
                f"`{entry['oss_file']}` from `{entry['oss_repo']}`.\n"
                f"Image 1 shows the input watertight mesh (`ISO` + `FRONT`); Image 2 shows the target assembled solid (`ISO` + `FRONT`).\n"
                f"Operation specification: {spec['desc']}\n"
                f"Implement `def build_cad_assembly(mesh):` returning the resulting watertight `trimesh.Trimesh`."
            )
            return lib.make_3d_row(
                row_id=f"w24b_csg_{split}_{cand['slug']}",
                split=split,
                family="native-3d-csg",
                track="native-trimesh-boolean-csg",
                task_type="trimesh_manifold_boolean_csg",
                oss_repo=entry["oss_repo"],
                oss_license=entry["oss_license"],
                oss_file=entry["oss_file"],
                oss_commit=entry["oss_commit"],
                image_paths=[rel_in, rel_out],
                system_prompt=TRACK_A_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=_make_assistant_parts(spec["thinking"], spec["code"]),  # type: ignore[arg-type]
                verifier={
                    "kind": "native_trimesh_boolean_csg",
                    "op_id": spec["op_id"],
                    "mesh_obj": entry["mesh_obj"],
                    "gt_code": spec["code"],
                    "gt_volume": round(float(out_mesh.volume), 6),
                    "gt_surface_area": round(float(out_mesh.area), 6),
                    "gt_bbox_min": [round(float(x), 6) for x in out_mesh.bounds[0]],
                    "gt_bbox_max": [round(float(x), 6) for x in out_mesh.bounds[1]],
                    "eval_views": eval_views,
                    "render_size": 192,
                    "base_color": [0.30, 0.58, 0.78],
                    "min_ssim": 0.96,
                    "min_iou": 0.92,
                    "max_chamfer": 0.015,
                },
                meta={
                    "slug": cand["slug"],
                    "op_id": spec["op_id"],
                    "input_volume": round(float(in_mesh.volume), 6),
                    "output_volume": round(float(out_mesh.volume), 6),
                    "output_watertight": bool(out_mesh.is_watertight),
                },
            )

        rows = lib.run_parallel(_make_one, cands, max_workers=max_workers)
        return self_verify_native_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", _REPO_ROOT / "runs" / "wave24-3d-modeling" / "meshes_manifest.json", 36)
    eval_rows = _build_split("eval", _REPO_ROOT / "runs" / "3d-model-bench-v1" / "meshes_manifest.json", 14)
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Track B: `native-mesh-repair-export` (32 Train / 12 Eval)
# ---------------------------------------------------------------------------

def _create_messy_mesh(src_path: Path, dst_path: Path, *, drop_one_face: bool) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    m0 = trimesh.load(src_path, force="mesh", process=False)
    V0 = np.asarray(m0.vertices, dtype=np.float32)
    F0 = np.asarray(m0.faces, dtype=np.int32)
    # Unmerge into triangle soup and invert alternating windings
    V_soup = V0[F0.reshape(-1)]
    F_soup = np.arange(len(V_soup), dtype=np.int32).reshape(-1, 3)
    F_soup[::2] = F_soup[::2][:, [0, 2, 1]]
    if drop_one_face and len(F_soup) > 16:
        # Remove one triangle with smallest area to create a clean hole for fill_holes()
        tri = V_soup[F_soup]
        areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        drop_idx = int(np.argmin(areas))
        keep = np.ones(len(F_soup), dtype=bool)
        keep[drop_idx] = False
        F_soup = F_soup[keep]
        V_soup = V_soup[F_soup.reshape(-1)]
        F_soup = np.arange(len(V_soup), dtype=np.int32).reshape(-1, 3)

    lib.save_obj(dst_path, V_soup, F_soup)
    messy = trimesh.load(dst_path, force="mesh", process=False)

    rep = messy.copy()
    rep.merge_vertices()
    rep.update_faces(rep.unique_faces())
    rep.update_faces(rep.nondegenerate_faces())
    rep.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(rep)
    trimesh.repair.fix_normals(rep)
    if rep.volume < 0:
        rep.invert()
    return messy, rep


def _repair_export_code(fmt: str) -> str:
    return (
        "import numpy as np\n"
        "import trimesh\n\n"
        "def repair_and_export(mesh):\n"
        "    rep = mesh.copy()\n"
        "    rep.merge_vertices()\n"
        "    rep.update_faces(rep.unique_faces())\n"
        "    rep.update_faces(rep.nondegenerate_faces())\n"
        "    rep.remove_unreferenced_vertices()\n"
        "    trimesh.repair.fill_holes(rep)\n"
        "    trimesh.repair.fix_normals(rep)\n"
        "    if rep.volume < 0:\n"
        "        rep.invert()\n"
        "    ch_vol = float(rep.convex_hull.volume)\n"
        "    ch_ratio = float(abs(rep.volume) / max(ch_vol, 1e-9))\n"
        f"    data = rep.export(file_type='{fmt}')\n"
        "    return {\n"
        "        'data': data,\n"
        f"        'format': '{fmt}',\n"
        "        'metrics': {\n"
        "            'is_watertight': bool(rep.is_watertight),\n"
        "            'num_vertices': int(len(rep.vertices)),\n"
        "            'num_faces': int(len(rep.faces)),\n"
        "            'volume': float(rep.volume),\n"
        "            'surface_area': float(rep.area),\n"
        "            'convex_hull_ratio': ch_ratio,\n"
        "            'inertia_tensor': [[float(x) for x in row] for row in rep.moment_inertia],\n"
        "        },\n"
        "    }\n"
    )


def build_track_b_mesh_repair_export(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track B (`native-mesh-repair-export`): 32 Train + 12 Eval."""
    shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]

    def _select_entries(split: str, manifest_path: Path, target_count: int) -> list[dict[str, Any]]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if split == "train":
            return manifest[:target_count]
        # Balance eval across both KhronosGroup/glTF-Sample-Assets and mikedh/trimesh
        by_repo: dict[str, list[dict[str, Any]]] = {}
        for item in manifest:
            by_repo.setdefault(item["oss_repo"], []).append(item)
        selected: list[dict[str, Any]] = []
        repos = sorted(by_repo.keys())
        idx = 0
        while len(selected) < target_count:
            added = False
            for r in repos:
                if idx < len(by_repo[r]) and len(selected) < target_count:
                    selected.append(by_repo[r][idx])
                    added = True
            if not added:
                break
            idx += 1
        return selected

    def _build_split(split: str, manifest_path: Path, target_count: int) -> list[dict[str, Any]]:
        entries = _select_entries(split, manifest_path, target_count)
        img_dir = _assets_dir(split, "track_b")
        messy_dir = _assets_dir(split, "messy_meshes")

        def _make_one(idx_entry: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, entry = idx_entry
            fmt = "stl" if idx % 2 == 0 else "glb"
            src_obj = lib.resolve_repo_path(entry["mesh_obj"])
            clean_check = _load_clean_watertight(src_obj)
            drop_one = bool(clean_check.is_watertight)

            messy_obj = messy_dir / f"{entry['slug']}_messy.obj"
            messy, rep = _create_messy_mesh(src_obj, messy_obj, drop_one_face=drop_one)
            code = _repair_export_code(fmt)

            views = _render_trimesh_views(rep, shown_views, size=256, base_color=(0.36, 0.62, 0.58))
            sheet = lib.make_multiview_sheet(views, ["iso", "front"], grid=(1, 2))
            img_path = img_dir / f"{entry['slug']}.png"
            sheet.save(img_path, optimize=True)

            ch_ratio = float(abs(rep.volume) / max(float(rep.convex_hull.volume), 1e-9))
            inertia = [[round(float(x), 6) for x in row] for row in rep.moment_inertia]
            thinking = (
                f"Input messy mesh `{entry['slug']}` has {len(messy.vertices)} unmerged soup vertices and "
                f"{len(messy.faces)} faces with mixed/inverted windings (watertight={messy.is_watertight}). "
                f"First call `merge_vertices()`, prune duplicate/degenerate faces and unreferenced vertices, "
                f"then run `trimesh.repair.fill_holes(rep)` and `trimesh.repair.fix_normals(rep)` plus a negative-volume "
                f"orientation check (`if rep.volume < 0: rep.invert()`). Finally compute `convex_hull_ratio`, "
                f"`moment_inertia`, and export binary `{fmt}` bytes."
            )
            user_text = (
                f"Repair the messy real OSS mesh `{entry['oss_file']}` (from `{entry['oss_repo']}`) whose target clean "
                f"geometry is shown in this 1x2 studio render (ISO + FRONT).\n"
                f"The input `mesh` passed to `repair_and_export(mesh)` has unmerged triangle-soup vertices, "
                f"mixed/inverted face windings, and potential missing triangle holes.\n"
                f"Repair it using `trimesh`, compute exact geometric invariants (`is_watertight`, `num_vertices`, "
                f"`num_faces`, `volume`, `surface_area`, `convex_hull_ratio`, `inertia_tensor`), and export valid "
                f"binary `{fmt.upper()}` bytes (`format='{fmt}'`)."
            )
            return lib.make_3d_row(
                row_id=f"w24b_repair_{split}_{entry['slug']}",
                split=split,
                family="native-3d-repair",
                track="native-mesh-repair-export",
                task_type=f"trimesh_repair_export_{fmt}",
                oss_repo=entry["oss_repo"],
                oss_license=entry["oss_license"],
                oss_file=entry["oss_file"],
                oss_commit=entry["oss_commit"],
                image_paths=[lib.repo_rel(img_path)],
                system_prompt=TRACK_B_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=_make_assistant_parts(thinking, code),  # type: ignore[arg-type]
                verifier={
                    "kind": "native_mesh_repair_export",
                    "messy_mesh_obj": lib.repo_rel(messy_obj),
                    "expected_format": fmt,
                    "gt_code": code,
                    "expected_metrics": {
                        "is_watertight": bool(rep.is_watertight),
                        "num_vertices": int(len(rep.vertices)),
                        "num_faces": int(len(rep.faces)),
                        "volume": round(float(rep.volume), 6),
                        "surface_area": round(float(rep.area), 6),
                        "convex_hull_ratio": round(ch_ratio, 6),
                        "inertia_tensor": inertia,
                    },
                    "max_chamfer": 0.01,
                },
                meta={
                    "slug": entry["slug"],
                    "export_format": fmt,
                    "messy_vertices": int(len(messy.vertices)),
                    "repaired_vertices": int(len(rep.vertices)),
                    "repaired_watertight": bool(rep.is_watertight),
                },
            )

        rows = lib.run_parallel(_make_one, list(enumerate(entries)), max_workers=max_workers)
        return self_verify_native_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", _REPO_ROOT / "runs" / "wave24-3d-modeling" / "meshes_manifest.json", 32)
    eval_rows = _build_split("eval", _REPO_ROOT / "runs" / "3d-model-bench-v1" / "meshes_manifest.json", 12)
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Track C: `native-svg-shapely-extrude` (28 Train / 12 Eval)
# ---------------------------------------------------------------------------

def _sample_svg_arc(
    x0: float, y0: float, rx: float, ry: float, phi_deg: float, large_arc: int, sweep: int, x1: float, y1: float, n_seg: int = 8
) -> list[tuple[float, float]]:
    """Convert an SVG elliptical arc command into polyline sample points."""
    if (x0 == x1 and y0 == y1) or rx == 0.0 or ry == 0.0:
        return [(x1, y1)]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(phi_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = 0.5 * (x0 - x1), 0.5 * (y0 - y1)
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2
    lam = (x1p / rx) ** 2 + (y1p / ry) ** 2
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, (rx * ry) ** 2 - (rx * y1p) ** 2 - (ry * x1p) ** 2)
    den = (rx * y1p) ** 2 + (ry * x1p) ** 2
    coef = math.sqrt(num / max(den, 1e-12))
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p) / ry
    cyp = coef * -(ry * x1p) / rx
    cx = cos_p * cxp - sin_p * cyp + 0.5 * (x0 + x1)
    cy = sin_p * cxp + cos_p * cyp + 0.5 * (y0 + y1)

    def _ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        nrm = math.hypot(ux, uy) * math.hypot(vx, vy)
        c = max(-1.0, min(1.0, dot / max(nrm, 1e-12)))
        ang = math.acos(c)
        return -ang if (ux * vy - uy * vx) < 0 else ang

    theta1 = _ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dtheta = _ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if sweep == 0 and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep == 1 and dtheta < 0:
        dtheta += 2.0 * math.pi

    pts: list[tuple[float, float]] = []
    for k in range(1, n_seg + 1):
        t = theta1 + dtheta * (k / n_seg)
        ct, st = math.cos(t), math.sin(t)
        px = cos_p * rx * ct - sin_p * ry * st + cx
        py = sin_p * rx * ct + cos_p * ry * st + cy
        pts.append((px, py))
    return pts


def _parse_svg_path_highres(d_str: str) -> list[tuple[list[tuple[float, float]], bool]]:
    """Parse SVG path `d` string with smooth Bezier & elliptical arc sampling."""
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
            raise ValueError(f"Expected number at {pos}")
        pos = m.end()
        return float(m.group(0))

    def next_flag() -> int:
        nonlocal pos
        skip_sep()
        if pos >= n or s[pos] not in "01":
            raise ValueError(f"Expected arc flag at {pos}")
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
                for k in range(1, 7):
                    t = k / 6.0
                    mt = 1.0 - t
                    cur_pts.append((
                        mt**3 * p0x + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x,
                        mt**3 * p0y + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y,
                    ))
                cx, cy = x, y
            elif cmd in ("S", "s", "Q", "q"):
                x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
                if cmd in ("s", "q"):
                    x1, y1, x, y = cx + x1, cy + y1, cx + x, cy + y
                p0x, p0y = cx, cy
                for k in range(1, 7):
                    t = k / 6.0
                    mt = 1.0 - t
                    cur_pts.append((
                        mt**2 * p0x + 2 * mt * t * x1 + t**2 * x,
                        mt**2 * p0y + 2 * mt * t * y1 + t**2 * y,
                    ))
                cx, cy = x, y
            elif cmd in ("T", "t"):
                x, y = next_f(), next_f()
                if cmd == "t":
                    x, y = cx + x, cy + y
                cx, cy = x, y
                cur_pts.append((cx, cy))
            elif cmd in ("A", "a"):
                rx, ry, rot = next_f(), next_f(), next_f()
                large, sweep = next_flag(), next_flag()
                x, y = next_f(), next_f()
                if cmd == "a":
                    x, y = cx + x, cy + y
                cur_pts.extend(_sample_svg_arc(cx, cy, rx, ry, rot, large, sweep, x, y, n_seg=8))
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


def _svg_to_shapely_and_code(svg_xml: str, *, is_filled: bool, height: float) -> tuple[list[Polygon], str, str] | None:
    """Parse a real OSS SVG into clean 2D Shapely polygons and executable Shapely+trimesh Python code."""
    try:
        root = ET.fromstring(svg_xml.strip())
    except Exception:
        return None
    vb = root.attrib.get("viewBox", "0 0 24 24").replace(",", " ").split()
    vx0, vy0, vw, vh = [float(x) for x in vb] if len(vb) == 4 else (0.0, 0.0, 24.0, 24.0)
    sc = 1.60 / max(vw, vh, 1e-6)
    cx0, cy0 = vx0 + 0.5 * vw, vy0 + 0.5 * vh
    stroke_r = 0.075

    def norm_pt(x: float, y: float) -> tuple[float, float]:
        return (round((x - cx0) * sc, 4), round((cy0 - y) * sc, 4))

    geoms: list[Any] = []
    stmts: list[str] = []

    for el in root.iter():
        tag = el.tag.split("}")[-1].lower()
        if tag == "rect":
            x = float(el.attrib.get("x", 0.0))
            y = float(el.attrib.get("y", 0.0))
            w = float(el.attrib.get("width", 0.0))
            h = float(el.attrib.get("height", 0.0))
            if w <= 0 or h <= 0:
                continue
            if el.attrib.get("fill") == "none" and el.attrib.get("stroke") == "none":
                continue
            p1, p2 = norm_pt(x, y + h), norm_pt(x + w, y)
            poly = shapely.box(p1[0], p1[1], p2[0], p2[1])
            if is_filled:
                geoms.append(poly)
                stmts.append(f"geoms.append(shapely.box({p1[0]}, {p1[1]}, {p2[0]}, {p2[1]}))")
            else:
                geoms.append(poly.boundary.buffer(stroke_r, cap_style="round", join_style="round"))
                stmts.append(f"geoms.append(shapely.box({p1[0]}, {p1[1]}, {p2[0]}, {p2[1]}).boundary.buffer({stroke_r}, cap_style='round', join_style='round'))")
        elif tag == "circle":
            x = float(el.attrib.get("cx", 0.0))
            y = float(el.attrib.get("cy", 0.0))
            r = float(el.attrib.get("r", 0.0))
            if r <= 0:
                continue
            pt = norm_pt(x, y)
            nr = round(max(r * sc, 0.03), 4)
            circ = Point(pt).buffer(nr, resolution=24)
            if is_filled:
                geoms.append(circ)
                stmts.append(f"geoms.append(Point({pt}).buffer({nr}, resolution=24))")
            else:
                geoms.append(circ.boundary.buffer(stroke_r, cap_style="round", join_style="round"))
                stmts.append(f"geoms.append(Point({pt}).buffer({nr}, resolution=24).boundary.buffer({stroke_r}, cap_style='round', join_style='round'))")
        elif tag == "ellipse":
            x = float(el.attrib.get("cx", 0.0))
            y = float(el.attrib.get("cy", 0.0))
            rx = float(el.attrib.get("rx", 0.0))
            ry = float(el.attrib.get("ry", 0.0))
            if rx <= 0 or ry <= 0:
                continue
            pt = norm_pt(x, y)
            nrx, nry = round(rx * sc, 4), round(ry * sc, 4)
            ell = shapely_scale(Point(pt).buffer(1.0, resolution=24), xfact=nrx, yfact=nry, origin=pt)
            if is_filled:
                geoms.append(ell)
                stmts.append(f"geoms.append(shapely.affinity.scale(Point({pt}).buffer(1.0, resolution=24), xfact={nrx}, yfact={nry}, origin={pt}))")
            else:
                geoms.append(ell.boundary.buffer(stroke_r, cap_style="round", join_style="round"))
                stmts.append(f"geoms.append(shapely.affinity.scale(Point({pt}).buffer(1.0, resolution=24), xfact={nrx}, yfact={nry}, origin={pt}).boundary.buffer({stroke_r}, cap_style='round', join_style='round'))")
        elif tag == "line":
            p1 = norm_pt(float(el.attrib.get("x1", 0.0)), float(el.attrib.get("y1", 0.0)))
            p2 = norm_pt(float(el.attrib.get("x2", 0.0)), float(el.attrib.get("y2", 0.0)))
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 0.01:
                continue
            geoms.append(LineString([p1, p2]).buffer(stroke_r, cap_style="round", join_style="round"))
            stmts.append(f"geoms.append(LineString([{p1}, {p2}]).buffer({stroke_r}, cap_style='round', join_style='round'))")
        elif tag in ("polyline", "polygon"):
            nums = [float(n) for n in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)", el.attrib.get("points", ""))]
            pts = [norm_pt(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            if len(pts) < 2:
                continue
            if tag == "polygon" and is_filled and len(pts) >= 3:
                g = Polygon(pts).buffer(0)
                if not g.is_empty and g.area > 1e-4:
                    geoms.append(g)
                    stmts.append(f"geoms.append(Polygon({pts}).buffer(0))")
            else:
                if tag == "polygon" and pts[0] != pts[-1]:
                    pts = pts + [pts[0]]
                geoms.append(LineString(pts).buffer(stroke_r, cap_style="round", join_style="round"))
                stmts.append(f"geoms.append(LineString({pts}).buffer({stroke_r}, cap_style='round', join_style='round'))")
        elif tag == "path":
            d_str = el.attrib.get("d", "").strip()
            if not d_str or d_str.replace(" ", "") in ("M00h24v24H0z", "M0,0h24v24H0z"):
                continue
            if el.attrib.get("stroke") == "none" and el.attrib.get("fill") == "none":
                continue
            polys_raw = _parse_svg_path_highres(d_str)
            if not polys_raw:
                continue
            if is_filled:
                sub_g: Any = None
                sub_code: list[str] = []
                for raw_pts, closed in polys_raw:
                    pts = [norm_pt(x, y) for x, y in raw_pts]
                    if len(pts) < 3:
                        continue
                    g = Polygon(pts).buffer(0)
                    if g.is_empty or g.area <= 1e-4:
                        continue
                    sub_g = g if sub_g is None else sub_g.symmetric_difference(g)
                    sub_code.append(f"Polygon({pts}).buffer(0)")
                if sub_g is not None and not sub_g.is_empty and sub_g.area > 1e-4:
                    geoms.append(sub_g)
                    if len(sub_code) == 1:
                        stmts.append(f"geoms.append({sub_code[0]})")
                    else:
                        joined = "\n    ".join(
                            [f"_sg = {sub_code[0]}"] + [f"_sg = _sg.symmetric_difference({sc_i})" for sc_i in sub_code[1:]] + ["geoms.append(_sg)"]
                        )
                        stmts.append(joined)
            else:
                for raw_pts, closed in polys_raw:
                    pts = [norm_pt(x, y) for x, y in raw_pts]
                    if len(pts) < 2:
                        continue
                    if closed and pts[0] != pts[-1]:
                        pts = pts + [pts[0]]
                    geoms.append(LineString(pts).buffer(stroke_r, cap_style="round", join_style="round"))
                    stmts.append(f"geoms.append(LineString({pts}).buffer({stroke_r}, cap_style='round', join_style='round'))")

    if not geoms or len(stmts) > 18:
        return None
    u = unary_union([g for g in geoms if g is not None and not g.is_empty])
    raw_polys = [u] if isinstance(u, Polygon) else [g for g in getattr(u, "geoms", []) if isinstance(g, Polygon)]
    clean_polys = [p.simplify(0.004, preserve_topology=True) for p in raw_polys if p.area > 1e-4]
    if not clean_polys:
        return None

    stmt_block = "\n    ".join(stmts)
    code = (
        "import shapely\n"
        "import shapely.affinity\n"
        "from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon\n"
        "from shapely.ops import unary_union\n"
        "import trimesh\n\n"
        "def build_extruded_stl():\n"
        "    geoms = []\n"
        f"    {stmt_block}\n"
        "    merged = unary_union([g for g in geoms if g is not None and not g.is_empty])\n"
        "    if isinstance(merged, Polygon):\n"
        "        polys = [merged]\n"
        "    elif isinstance(merged, (MultiPolygon, GeometryCollection)):\n"
        "        polys = [g for g in merged.geoms if isinstance(g, Polygon)]\n"
        "    else:\n"
        "        polys = []\n"
        "    polys = [p.simplify(0.004, preserve_topology=True) for p in polys if p.area > 1e-4]\n"
        f"    solids = [trimesh.creation.extrude_polygon(p, {height}) for p in polys]\n"
        "    mesh = solids[0] if len(solids) == 1 else trimesh.util.concatenate(solids)\n"
        "    stl_bytes = mesh.export(file_type='stl')\n"
        "    return mesh, stl_bytes\n"
    )
    if len(code) > 6500:
        return None

    total_area = sum(float(p.area) for p in clean_polys)
    n_holes = sum(len(p.interiors) for p in clean_polys)
    contour_summary = (
        f"Normalized 2D vector region (`viewBox=\"{vx0} {vy0} {vw} {vh}\"` mapped to `[-0.8, 0.8]^2`, "
        f"{'solid/evenodd fill' if is_filled else f'rounded stroke radius {stroke_r}'}) yielding "
        f"{len(clean_polys)} polygon(s) with {n_holes} interior hole(s), total 2D area `{total_area:.5f}`."
    )
    return clean_polys, code, contour_summary


def build_track_c_svg_shapely_extrude(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track C (`native-svg-shapely-extrude`): 28 Train + 12 Eval."""
    shown_views = [("iso", 38.0, 26.0, 2.95), ("front", 0.0, 5.0, 2.95)]
    eval_views = [
        ["iso", 38.0, 26.0, 2.95],
        ["front", 0.0, 5.0, 2.95],
        ["novel_rear", -142.0, 28.0, 2.95],
    ]
    extrude_color = (0.72, 0.46, 0.32)
    heights = [0.24, 0.30, 0.36, 0.42]

    def _build_split(split: str, src_jsonl: Path, target_count: int) -> list[dict[str, Any]]:
        src_rows = lib.load_jsonl(src_jsonl)
        out_dir = _assets_dir(split, "track_c")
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

        cands: list[dict[str, Any]] = []
        for idx, r in enumerate(ordered):
            svg_xml = str(r["messages"][-1]["content"])
            style_kind = str(r.get("meta", {}).get("style_kind", "outline"))
            is_filled = style_kind in ("solid", "filled")
            height = heights[idx % len(heights)]
            parsed = _svg_to_shapely_and_code(svg_xml, is_filled=is_filled, height=height)
            if parsed is None:
                continue
            polys, code, contour_summary = parsed
            try:
                ns = eval_native_3d_script(code)
                mesh, stl_bytes = ns["build_extruded_stl"]()
                if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_watertight or not mesh.is_volume:
                    continue
                area_sum = sum(float(p.area) for p in polys)
                expected_vol = area_sum * height
                if abs(float(mesh.volume) - expected_vol) > max(2e-3 * expected_vol, 2e-4):
                    continue
            except Exception:
                continue
            cands.append({
                "src": r,
                "svg_xml": svg_xml,
                "is_filled": is_filled,
                "style_kind": style_kind,
                "height": height,
                "polys": polys,
                "area_sum": sum(float(p.area) for p in polys),
                "mesh": mesh,
                "code": code,
                "contour_summary": contour_summary,
                "slug": r["id"].replace("w23_svg_", ""),
            })
            if len(cands) >= target_count:
                break

        def _make_one(cand: dict[str, Any]) -> dict[str, Any]:
            r = cand["src"]
            mesh = cand["mesh"]
            src_png = lib.resolve_repo_path(r["image_paths"][0])
            dst_2d = out_dir / f"{cand['slug']}_2d.png"
            shutil.copyfile(src_png, dst_2d)

            views = _render_trimesh_views(mesh, shown_views, size=256, base_color=extrude_color)
            sheet = lib.make_multiview_sheet(views, ["iso", "front"], grid=(1, 2))
            dst_3d = out_dir / f"{cand['slug']}_3d.png"
            sheet.save(dst_3d, optimize=True)

            thinking = (
                f"Parse the real `{r['oss_repo']}` SVG (`{r['oss_file']}`, style={cand['style_kind']}) from its viewBox "
                f"into centered [-0.8, 0.8]^2 Shapely geometries ({'evenodd polygon symmetric_difference' if cand['is_filled'] else 'rounded stroke buffer r=0.075'}). "
                f"Merge via `unary_union`, simplify with `preserve_topology=True`, extrude each polygon by `height={cand['height']}` "
                f"via `trimesh.creation.extrude_polygon`, verify exact volume `area * height = {cand['area_sum'] * cand['height']:.5f}`, "
                f"and export binary STL bytes."
            )
            user_text = (
                f"Convert this real OSS 2D vector icon (`{r['oss_repo']}` `{r['oss_file']}`) shown in Image 1 "
                f"into the watertight 3D extruded solid shown in Image 2 (ISO + FRONT) using `shapely` and `trimesh.creation.extrude_polygon`.\n"
                f"Extrusion height: `height={cand['height']}` along +Z. "
                f"{cand['contour_summary']}\n"
                f"Source SVG markup:\n```xml\n{cand['svg_xml'].strip()}\n```\n"
                f"Implement `def build_extruded_stl():` returning `(mesh, stl_bytes)`."
            )
            return lib.make_3d_row(
                row_id=f"w24b_svg_extrude_{split}_{cand['slug']}",
                split=split,
                family="native-svg-extrude",
                track="native-svg-shapely-extrude",
                task_type="svg_shapely_trimesh_extrude_stl",
                oss_repo=r["oss_repo"],
                oss_license=r["oss_license"],
                oss_file=r["oss_file"],
                oss_commit=r["oss_commit"],
                image_paths=[lib.repo_rel(dst_2d), lib.repo_rel(dst_3d)],
                system_prompt=TRACK_C_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=_make_assistant_parts(thinking, cand["code"]),  # type: ignore[arg-type]
                verifier={
                    "kind": "native_svg_shapely_extrude",
                    "gt_code": cand["code"],
                    "height": cand["height"],
                    "expected_area": round(cand["area_sum"], 6),
                    "expected_volume": round(cand["area_sum"] * cand["height"], 6),
                    "eval_views": eval_views,
                    "render_size": 192,
                    "base_color": list(extrude_color),
                    "min_ssim": 0.95,
                    "min_iou": 0.90,
                },
                meta={
                    "slug": cand["slug"],
                    "style_kind": cand["style_kind"],
                    "height": cand["height"],
                    "polygon_area": round(cand["area_sum"], 6),
                    "extruded_volume": round(float(mesh.volume), 6),
                },
            )

        rows = lib.run_parallel(_make_one, cands, max_workers=max_workers)
        return self_verify_native_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", _REPO_ROOT / "runs" / "wave23-web-vision" / "part1_image_to_svg.jsonl", 28)
    eval_rows = _build_split("eval", _REPO_ROOT / "runs" / "web-vision-bench-v1" / "part1_image_to_svg.jsonl", 12)
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier & Self-Check
# ---------------------------------------------------------------------------

def _verify_native_3d_prediction_inproc(row: dict[str, Any], pred_text: Any = None) -> dict[str, Any]:
    """In-process native 3D verification implementation (invoked inside isolated subprocess)."""
    prediction = pred_text if pred_text is not None else row["messages"][-1]["content"]
    v = row["verifier"]
    kind = v["kind"]

    try:
        ns = eval_native_3d_script(prediction)
    except Exception as exc:
        return {"passed": False, "score": 0.0, "reason": f"exec_error:{type(exc).__name__}:{exc}"}

    if kind == "native_trimesh_boolean_csg":
        if "build_cad_assembly" not in ns or not callable(ns["build_cad_assembly"]):
            return {"passed": False, "score": 0.0, "reason": "missing_build_cad_assembly"}
        in_mesh = _load_clean_watertight(lib.resolve_repo_path(v["mesh_obj"]))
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

        gt_ns = eval_native_3d_script(v["gt_code"])
        gt_mesh = gt_ns["build_cad_assembly"](in_mesh.copy())

        gt_vol = float(gt_mesh.volume)
        gt_area = float(gt_mesh.area)
        pr_vol = float(pred_mesh.volume)
        pr_area = float(pred_mesh.area)
        vol_ok = abs(pr_vol - gt_vol) <= max(0.015 * abs(gt_vol), 1e-3)
        area_ok = abs(pr_area - gt_area) <= max(0.02 * abs(gt_area), 2e-3)
        bbox_err = float(np.max(np.abs(pred_mesh.bounds - gt_mesh.bounds)))
        bbox_ok = bbox_err <= 5e-3

        cd = _chamfer_trimesh(pred_mesh, gt_mesh, n_pts=4096, seed=17)
        max_cd = float(v.get("max_chamfer", 0.015))
        views_spec = [(str(it[0]), float(it[1]), float(it[2]), float(it[3])) for it in v["eval_views"]]
        render_size = int(v.get("render_size", 192))
        base_color = tuple(float(c) for c in v.get("base_color", [0.30, 0.58, 0.78]))
        pv = _render_trimesh_views(pred_mesh, views_spec, size=render_size, base_color=base_color)
        gv = _render_trimesh_views(gt_mesh, views_spec, size=render_size, base_color=base_color)
        mv = lib.multiview_ssim_and_iou(pv, gv)

        # Two triangulations of an identical CSG solid (different face orderings) have a ~0.015-0.025
        # Monte Carlo surface-sampling floor; allow up to 0.032 when exact invariants + renders are >=0.995.
        exact_geom_match = (
            vol_ok
            and area_ok
            and bbox_ok
            and mv["mean_ssim"] >= 0.995
            and mv["mean_iou"] >= 0.995
        )
        cd_ok = (cd <= max_cd) or (exact_geom_match and cd <= max(max_cd, 0.032))

        passed = (
            vol_ok
            and area_ok
            and bbox_ok
            and cd_ok
            and mv["mean_ssim"] >= float(v.get("min_ssim", 0.96))
            and mv["mean_iou"] >= float(v.get("min_iou", 0.92))
        )
        inv_score = (int(vol_ok) + int(area_ok) + int(bbox_ok)) / 3.0
        cd_score = max(0.0, 1.0 - cd / max(max_cd * 4.0, 0.05))
        score = 0.45 * mv["mean_ssim"] + 0.25 * mv["mean_iou"] + 0.15 * cd_score + 0.15 * inv_score
        return {
            "passed": bool(passed),
            "score": round(float(score), 6),
            "watertight": bool(pred_mesh.is_watertight),
            "vol_ok": vol_ok,
            "area_ok": area_ok,
            "bbox_err": round(bbox_err, 6),
            "chamfer_3d": round(cd, 6),
            "mean_ssim": mv["mean_ssim"],
            "mean_iou": mv["mean_iou"],
        }

    if kind == "native_mesh_repair_export":
        if "repair_and_export" not in ns or not callable(ns["repair_and_export"]):
            return {"passed": False, "score": 0.0, "reason": "missing_repair_and_export"}
        messy = trimesh.load(lib.resolve_repo_path(v["messy_mesh_obj"]), force="mesh", process=False)
        try:
            res = ns["repair_and_export"](messy.copy())
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"runtime_error:{type(exc).__name__}:{exc}"}
        if not isinstance(res, dict):
            return {"passed": False, "score": 0.0, "reason": "non_dict_output"}
        exp_fmt = str(v["expected_format"])
        if res.get("format") != exp_fmt:
            return {"passed": False, "score": 0.0, "reason": f"wrong_format:{res.get('format')}"}
        raw_data = res.get("data")
        if not isinstance(raw_data, (bytes, bytearray)) or len(raw_data) < 64:
            return {"passed": False, "score": 0.0, "reason": "invalid_export_bytes"}
        raw_bytes = bytes(raw_data)
        if exp_fmt == "glb" and not raw_bytes.startswith(b"glTF"):
            return {"passed": False, "score": 0.0, "reason": "invalid_glb_magic"}
        try:
            reloaded = trimesh.load(io.BytesIO(raw_bytes), file_type=exp_fmt, force="mesh")
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"reload_failed:{type(exc).__name__}:{exc}"}
        if not isinstance(reloaded, trimesh.Trimesh) or len(reloaded.faces) == 0:
            return {"passed": False, "score": 0.0, "reason": "empty_reloaded_mesh"}

        gt_ns = eval_native_3d_script(v["gt_code"])
        gt_res = gt_ns["repair_and_export"](messy.copy())
        gt_mesh = trimesh.load(io.BytesIO(bytes(gt_res["data"])), file_type=exp_fmt, force="mesh")

        exp_m = v["expected_metrics"]
        pm = res.get("metrics")
        if not isinstance(pm, dict):
            return {"passed": False, "score": 0.0, "reason": "missing_metrics_dict"}

        wt_ok = bool(reloaded.is_watertight) == bool(exp_m["is_watertight"]) and bool(pm.get("is_watertight")) == bool(exp_m["is_watertight"])
        vol_ok = abs(float(reloaded.volume) - float(exp_m["volume"])) <= max(0.015 * abs(float(exp_m["volume"])), 1e-3)
        m_vol_ok = abs(float(pm.get("volume", -9999.0)) - float(exp_m["volume"])) <= max(0.015 * abs(float(exp_m["volume"])), 1e-3)
        area_ok = abs(float(pm.get("surface_area", -9999.0)) - float(exp_m["surface_area"])) <= max(0.015 * float(exp_m["surface_area"]), 1e-3)
        ch_ok = abs(float(pm.get("convex_hull_ratio", -9999.0)) - float(exp_m["convex_hull_ratio"])) <= 0.02

        v_ok = abs(int(pm.get("num_vertices", -1)) - int(exp_m["num_vertices"])) <= max(2, int(0.02 * exp_m["num_vertices"]))
        f_ok = abs(int(pm.get("num_faces", -1)) - int(exp_m["num_faces"])) <= max(2, int(0.02 * exp_m["num_faces"]))

        gt_inertia = np.asarray(exp_m["inertia_tensor"], dtype=np.float64)
        try:
            pr_inertia = np.asarray(pm.get("inertia_tensor", []), dtype=np.float64)
            inertia_tol = max(0.02 * float(np.max(np.abs(gt_inertia))), 2e-3)
            inertia_ok = pr_inertia.shape == (3, 3) and float(np.max(np.abs(pr_inertia - gt_inertia))) <= inertia_tol
        except Exception:
            inertia_ok = False

        cd = _chamfer_trimesh(reloaded, gt_mesh, n_pts=1024, seed=17)
        cd_ok = cd <= float(v.get("max_chamfer", 0.01))

        checks = [wt_ok, vol_ok, m_vol_ok, area_ok, ch_ok, v_ok, f_ok, inertia_ok, cd_ok]
        score = sum(checks) / len(checks)
        return {
            "passed": all(checks),
            "score": round(float(score), 6),
            "chamfer_3d": round(cd, 6),
            "wt_ok": wt_ok,
            "vol_ok": vol_ok and m_vol_ok,
            "area_ok": area_ok,
            "ch_ok": ch_ok,
            "inertia_ok": inertia_ok,
        }

    if kind == "native_svg_shapely_extrude":
        if "build_extruded_stl" not in ns or not callable(ns["build_extruded_stl"]):
            return {"passed": False, "score": 0.0, "reason": "missing_build_extruded_stl"}
        try:
            res = ns["build_extruded_stl"]()
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"runtime_error:{type(exc).__name__}:{exc}"}
        if not isinstance(res, tuple) or len(res) != 2:
            return {"passed": False, "score": 0.0, "reason": "expected_tuple_mesh_stl_bytes"}
        pred_mesh, stl_data = res
        if not isinstance(pred_mesh, trimesh.Trimesh) or not isinstance(stl_data, (bytes, bytearray)) or len(stl_data) < 84:
            return {"passed": False, "score": 0.0, "reason": "invalid_mesh_or_stl_bytes"}
        try:
            reloaded = trimesh.load(io.BytesIO(bytes(stl_data)), file_type="stl", force="mesh")
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"stl_reload_error:{type(exc).__name__}:{exc}"}
        if not pred_mesh.is_watertight or not pred_mesh.is_volume or not reloaded.is_watertight:
            return {"passed": False, "score": 0.0, "reason": "non_watertight_extrusion"}

        exp_vol = float(v["expected_volume"])
        exp_h = float(v["height"])
        # Thin SVG stroke buffers have slight area sensitivity (~5-7%) to shapely cap/join/quad_segs
        # choices even when visually identical (SSIM >= 0.995); allow 8% volume tolerance (min 3e-3).
        vol_tol = max(0.08 * exp_vol, 3e-3)
        vol_ok = (
            abs(float(pred_mesh.volume) - exp_vol) <= vol_tol
            and abs(float(reloaded.volume) - exp_vol) <= vol_tol
        )
        z_ext = float(pred_mesh.bounds[1][2] - pred_mesh.bounds[0][2])
        height_ok = abs(z_ext - exp_h) <= 2e-3

        gt_ns = eval_native_3d_script(v["gt_code"])
        gt_mesh, _ = gt_ns["build_extruded_stl"]()

        views_spec = [(str(it[0]), float(it[1]), float(it[2]), float(it[3])) for it in v["eval_views"]]
        render_size = int(v.get("render_size", 192))
        base_color = tuple(float(c) for c in v.get("base_color", [0.72, 0.46, 0.32]))
        pv = _render_trimesh_views(reloaded, views_spec, size=render_size, base_color=base_color)
        gv = _render_trimesh_views(gt_mesh, views_spec, size=render_size, base_color=base_color)
        mv = lib.multiview_ssim_and_iou(pv, gv)

        passed = (
            vol_ok
            and height_ok
            and mv["mean_ssim"] >= float(v.get("min_ssim", 0.95))
            and mv["mean_iou"] >= float(v.get("min_iou", 0.90))
        )
        score = 0.50 * mv["mean_ssim"] + 0.30 * mv["mean_iou"] + 0.20 * (0.5 * int(vol_ok) + 0.5 * int(height_ok))
        return {
            "passed": bool(passed),
            "score": round(float(score), 6),
            "watertight": bool(reloaded.is_watertight),
            "vol_ok": vol_ok,
            "height_ok": height_ok,
            "mean_ssim": mv["mean_ssim"],
            "mean_iou": mv["mean_iou"],
        }

    raise ValueError(f"Unknown native 3D verifier kind: {kind!r}")


_SUBPROC_VERIFY_DRIVER = """
import contextlib, io, json, sys
sys.path.insert(0, sys.argv[1])
import wave24b_native_3d as m
payload = json.loads(sys.stdin.read())
with contextlib.redirect_stdout(sys.stderr):
    res = m._verify_native_3d_prediction_inproc(payload["row"], payload.get("pred_text"))
sys.stdout.write(json.dumps(res, ensure_ascii=False))
"""


def verify_native_3d_prediction(
    row: dict[str, Any],
    pred_text: Any = None,
    *,
    timeout_s: float = 25.0,
    isolated: bool = True,
) -> dict[str, Any]:
    """Deterministically verify a native 3D prediction with subprocess timeout & crash isolation."""
    if not isolated:
        return _verify_native_3d_prediction_inproc(row, pred_text=pred_text)

    tools_dir = str(Path(__file__).resolve().parent)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    payload = json.dumps({"row": row, "pred_text": pred_text}, ensure_ascii=False)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SUBPROC_VERIFY_DRIVER, tools_dir],
            input=payload,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"passed": False, "score": 0.0, "reason": f"timeout:{timeout_s:.1f}s"}
    except Exception as exc:
        return {"passed": False, "score": 0.0, "reason": f"subprocess_error:{type(exc).__name__}:{exc}"}

    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()[-1:] or [""]
        return {
            "passed": False,
            "score": 0.0,
            "reason": f"subprocess_crash:rc={proc.returncode}:{err_tail[0][:200]}",
        }
    try:
        return json.loads(proc.stdout)
    except Exception as exc:
        return {"passed": False, "score": 0.0, "reason": f"subprocess_parse_error:{exc}"}


def self_verify_native_rows(rows: list[dict[str, Any]], max_workers: int = 8) -> list[dict[str, Any]]:
    def _check_one(row: dict[str, Any]) -> dict[str, Any]:
        res = verify_native_3d_prediction(row)
        row["verifier"]["self_check_passed"] = bool(res.get("passed")) and float(res.get("score", 0.0)) >= 0.98
        row["verifier"]["self_check_score"] = float(res.get("score", 0.0))
        row["verifier"]["self_check_details"] = res
        return row

    return lib.run_parallel(_check_one, rows, max_workers=max_workers)


# ---------------------------------------------------------------------------
# Negative Checks, Renderer Dry-Run, & Strict 0-Overlap Audit
# ---------------------------------------------------------------------------

def run_negative_checks(eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert 100% rejection on corrupted / non-watertight / wrong-boolean / forbidden outputs."""
    by_kind: dict[str, dict[str, Any]] = {}
    for r in eval_rows:
        k = r["verifier"]["kind"]
        if k not in by_kind:
            by_kind[k] = r

    results: dict[str, Any] = {}
    all_rejected = True

    for kind, row in sorted(by_kind.items()):
        tests: list[tuple[str, str]] = []
        if kind == "native_trimesh_boolean_csg":
            tests = [
                ("unedited_input_mesh", "def build_cad_assembly(mesh):\n    return mesh"),
                ("wrong_boolean_tiny_box", "import trimesh\ndef build_cad_assembly(mesh):\n    return trimesh.creation.box([0.1, 0.1, 0.1])"),
                ("non_watertight_open_mesh", "import numpy as np\nimport trimesh\ndef build_cad_assembly(mesh):\n    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[:-3], process=False)"),
                ("forbidden_open", "def build_cad_assembly(mesh):\n    open('/etc/passwd')\n    return mesh"),
            ]
        elif kind == "native_mesh_repair_export":
            exp_fmt = row["verifier"]["expected_format"]
            other_fmt = "glb" if exp_fmt == "stl" else "stl"
            tests = [
                (
                    "wrong_export_format",
                    f"def repair_and_export(mesh):\n    return {{'data': mesh.export(file_type='{other_fmt}'), 'format': '{other_fmt}', 'metrics': {{}}}}",
                ),
                (
                    "corrupted_bytes_and_wrong_metrics",
                    f"def repair_and_export(mesh):\n    return {{'data': b'NOT_A_VALID_MESH_' * 10, 'format': '{exp_fmt}', 'metrics': {{'is_watertight': False, 'volume': -1.0}}}}",
                ),
                (
                    "unrepaired_messy_export",
                    f"def repair_and_export(mesh):\n    return {{'data': mesh.export(file_type='{exp_fmt}'), 'format': '{exp_fmt}', 'metrics': {{'is_watertight': bool(mesh.is_watertight), 'num_vertices': int(len(mesh.vertices)), 'num_faces': int(len(mesh.faces)), 'volume': float(mesh.volume), 'surface_area': float(mesh.area), 'convex_hull_ratio': 0.1, 'inertia_tensor': [[0,0,0],[0,0,0],[0,0,0]]}}}}",
                ),
                ("syntax_error", "def repair_and_export(mesh:\n    pass"),
            ]
        elif kind == "native_svg_shapely_extrude":
            tests = [
                (
                    "wrong_height_and_shape",
                    "from shapely.geometry import box\nimport trimesh\ndef build_extruded_stl():\n    m = trimesh.creation.extrude_polygon(box(-0.1, -0.1, 0.1, 0.1), 0.05)\n    return m, m.export(file_type='stl')",
                ),
                (
                    "corrupted_stl_bytes",
                    "from shapely.geometry import box\nimport trimesh\ndef build_extruded_stl():\n    m = trimesh.creation.extrude_polygon(box(-0.4, -0.4, 0.4, 0.4), 0.3)\n    return m, b'bad' * 40",
                ),
                (
                    "non_watertight_mesh",
                    "import trimesh\ndef build_extruded_stl():\n    b = trimesh.creation.box([0.5, 0.5, 0.3])\n    bad = trimesh.Trimesh(vertices=b.vertices, faces=b.faces[:-1], process=False)\n    return bad, bad.export(file_type='stl')",
                ),
            ]

        cases = []
        for label, bad_pred in tests:
            res = verify_native_3d_prediction(row, pred_text=bad_pred)
            rej = not bool(res.get("passed"))
            if not rej:
                all_rejected = False
            cases.append({"case": label, "rejected": rej, "score": res.get("score"), "reason": res.get("reason", "")})
        results[kind] = {"row_id": row["id"], "all_rejected": all(c["rejected"] for c in cases), "cases": cases}

    return {"all_negative_tests_rejected": all_rejected, "per_kind": results}


def run_tml_renderer_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Verify 100% of train & eval rows hydrate + tokenize cleanly via `TmlV0Renderer` (zero API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)
    train_on_what = TrainOnWhat.CUSTOMIZED

    def hydrate(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "image_path":
                        abs_p = lib.resolve_repo_path(blk["path"])
                        with Image.open(abs_p) as im:
                            rgb = im.convert("RGB")
                        parts.append({"type": "image", "image": rgb})
                    else:
                        parts.append(blk)
                new_content: Any = parts
            else:
                new_content = content
            out.append({"role": role, "content": new_content, "trainable": role == "assistant"})
        return out

    summary: dict[str, Any] = {"model": model, "renderer": rname, "max_ctx": max_ctx, "splits": {}}
    all_ok = True
    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lengths: list[int] = []
        trainable_tokens: list[int] = []
        failed: list[dict[str, str]] = []
        for r in rows:
            try:
                msgs = hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                row_tr = 0
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    row_tr = max(row_tr, int((weights > 0).sum()))
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                lengths.append(row_max)
                trainable_tokens.append(row_tr)
            except Exception as exc:
                failed.append({"id": str(r.get("id")), "error": f"{type(exc).__name__}: {exc}"})
        if failed:
            all_ok = False
        lengths_sorted = sorted(lengths)
        p95 = lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))] if lengths_sorted else 0
        summary["splits"][label] = {
            "total": len(rows),
            "ok": len(lengths),
            "failed": len(failed),
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "mean_trainable_tokens": round(sum(trainable_tokens) / max(len(trainable_tokens), 1), 1),
            "sample_failures": failed[:5],
        }
    summary["all_ok"] = all_ok
    return summary


def _audit_split(split: str, rows: list[dict[str, Any]], *, other_split_repos: set[str]) -> dict[str, Any]:
    expected_prefix = "runs/wave24b-native-3d/assets/" if split == "train" else "runs/3d-model-bench-v1/assets/native3d/"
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
        verifier_counts[row["verifier"]["kind"]] += 1

        asst = row["messages"][-1]["content"]
        has_think = isinstance(asst, list) and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking", "")).strip() for p in asst)
        if not has_think:
            missing_thinking.append(rid)

        if row["verifier"].get("self_check_passed"):
            track_pass[track] += 1
        else:
            failed_self_checks.append({"id": rid, "score": row["verifier"].get("self_check_score"), "details": row["verifier"].get("self_check_details")})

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

    overlap = sorted(set(repo_counts.keys()) & other_split_repos)
    passed = (
        len(dup_ids) == 0
        and len(missing_images) == 0
        and len(bad_images) == 0
        and len(cross_split_assets) == 0
        and len(missing_thinking) == 0
        and len(failed_self_checks) == 0
        and len(overlap) == 0
    )
    return {
        "split": split,
        "audit_passed": passed,
        "total_rows": len(rows),
        "unique_oss_repos": len(repo_counts),
        "oss_repos": sorted(repo_counts.keys()),
        "repo_overlap_with_other_split": overlap,
        "unique_images": len(unique_imgs),
        "per_track": {
            t: {"count": track_counts[t], "self_check_passed": track_pass[t], "pass_rate": round(track_pass[t] / max(track_counts[t], 1), 6)}
            for t in sorted(track_counts.keys())
        },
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


def build_all(max_workers: int = 8, skip_dry_run: bool = False) -> dict[str, Any]:
    t0 = time.time()
    print("[wave24b] Building Track A (native-trimesh-boolean-csg)...")
    ta_tr, ta_ev = build_track_a_boolean_csg(max_workers=max_workers)
    print(f"[wave24b] Track A done: train={len(ta_tr)}, eval={len(ta_ev)}")

    print("[wave24b] Building Track B (native-mesh-repair-export)...")
    tb_tr, tb_ev = build_track_b_mesh_repair_export(max_workers=max_workers)
    print(f"[wave24b] Track B done: train={len(tb_tr)}, eval={len(tb_ev)}")

    print("[wave24b] Building Track C (native-svg-shapely-extrude)...")
    tc_tr, tc_ev = build_track_c_svg_shapely_extrude(max_workers=max_workers)
    print(f"[wave24b] Track C done: train={len(tc_tr)}, eval={len(tc_ev)}")

    if len(ta_tr) != 36 or len(ta_ev) != 14:
        raise RuntimeError(f"Track A count mismatch: train={len(ta_tr)}, eval={len(ta_ev)}")
    if len(tb_tr) != 32 or len(tb_ev) != 12:
        raise RuntimeError(f"Track B count mismatch: train={len(tb_tr)}, eval={len(tb_ev)}")
    if len(tc_tr) != 28 or len(tc_ev) != 12:
        raise RuntimeError(f"Track C count mismatch: train={len(tc_tr)}, eval={len(tc_ev)}")

    train_rows = ta_tr + tb_tr + tc_tr
    eval_rows = ta_ev + tb_ev + tc_ev

    lib.save_jsonl(TRAIN_JSONL, train_rows)
    lib.save_jsonl(EVAL_JSONL, eval_rows)

    print("[wave24b] Running negative verification checks...")
    neg = run_negative_checks(eval_rows)

    dry_run: dict[str, Any] | None = None
    if not skip_dry_run:
        print("[wave24b] Running TmlV0Renderer tokenization dry-run (local, zero API calls)...")
        dry_run = run_tml_renderer_dry_run(train_rows, eval_rows, max_ctx=65536)

    train_repos = {r["oss_repo"] for r in train_rows}
    eval_repos = {r["oss_repo"] for r in eval_rows}

    train_audit = _audit_split("train", train_rows, other_split_repos=eval_repos)
    eval_audit = _audit_split("eval", eval_rows, other_split_repos=train_repos)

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
        "train": train_audit,
        "eval": eval_audit,
        "negative_verification": neg,
        "tml_renderer_dry_run": dry_run,
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit Wave 24B Native 3D CAD & Mesh Engine tasks.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-dry-run", action="store_true")
    args = parser.parse_args()

    audit = build_all(max_workers=args.workers, skip_dry_run=args.skip_dry_run)
    print(json.dumps({
        "overall_audit_passed": audit["overall_audit_passed"],
        "elapsed_sec": audit["elapsed_sec"],
        "train_total": audit["train"]["total_rows"],
        "train_per_track": audit["train"]["per_track"],
        "train_overlap": audit["train"]["repo_overlap_with_other_split"],
        "eval_total": audit["eval"]["total_rows"],
        "eval_per_track": audit["eval"]["per_track"],
        "eval_overlap": audit["eval"]["repo_overlap_with_other_split"],
        "all_negative_tests_rejected": audit["negative_verification"]["all_negative_tests_rejected"],
        "dry_run": audit["tml_renderer_dry_run"],
    }, indent=2))
    if not audit["overall_audit_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
