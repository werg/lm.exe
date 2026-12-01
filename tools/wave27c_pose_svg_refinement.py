#!/usr/bin/env python3
"""Wave 27C: Dense 6-DoF 3D Pose Convergence & Precision Multi-Path SVG Refinement (100% Real OSS).

Broadens 3D mesh ingestion (OBJ/OFF/STL/glTF + PLY/GLB across 20+ real OSS 3D repos) and
complex multi-path/multi-color SVG ingestion (across 23 real OSS SVG repos), producing:
  - `runs/wave27c-pose-svg-refinement/train.jsonl` (~260 rows)
      1. `dense-3d-pose-single`      (80 train / 20 eval): Asymmetric real OSS 3D meshes, full 6-DoF
                                      pose + canonical reference axes & silhouette overlay grounding.
      2. `vloop-pose-delta-converge` (60 train / 15 eval): Live 3-turn & 4-turn `VisualLoopEnv`
                                      (`render_pose`) trajectories demonstrating strictly monotonic
                                      small-step Euler & shift convergence with zero overshoot.
      3. `hard-svg-multipath-single` (60 train / 15 eval): Complex multi-path / multi-color real OSS
                                      SVGs (curves/arcs/fills/strokes), Chrome SSIM + IoU + fg_l1 verified.
      4. `vloop-svg-bezier-refine`   (60 train / 15 eval): Live 3-turn & 4-turn `VisualLoopEnv`
                                      (`render_svg`) trajectories diagnosing concrete control-point,
                                      missing-path, palette, and stroke-width discrepancies.
  - `runs/wave27c-pose-svg-refinement/eval.jsonl`  (~65 strictly repo-disjoint eval rows)
  - `runs/wave27c-pose-svg-refinement/audit.json`  (full verification, monotonic lift, negative Turn-1,
                                                    0-repo-overlap across ALL benchmarks, and
                                                    local `TmlV0Renderer` dry-run at max_ctx=65536)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave23_image_to_svg as w23svg  # noqa: E402
import wave23_web_vision_lib as w23  # noqa: E402
import wave23b_verifiers as w23b  # noqa: E402
import wave24_3d_lib as w24  # noqa: E402
from tinker_multimodal.visual_loop import (  # noqa: E402
    VisualLoopEnv,
    compute_visual_diagnostics,
    format_tool_call,
    format_tool_contract,
    parse_tool_call,
    verify_final_answer,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
OUT_DIR = REPO_ROOT / "runs" / "wave27c-pose-svg-refinement"
MESH_CACHE_W27C = Path("/tmp/wave27c_oss_3d_repos")
MESH_CACHE_W24 = Path("/tmp/wave24_oss_repos")
SVG_CACHE_W27C = Path("/tmp/wave27c_oss_svg_repos")
SVG_CACHE_W23 = Path("/tmp/wave23_oss_repos")

# Authoritative existing eval benchmark globs to enforce 0 repo overlap with Wave 27C Train
EXISTING_EVAL_GLOBS: list[str] = [
    "runs/3d-model-bench-v1/*.jsonl",
    "runs/web-vision-bench-v1/*.jsonl",
    "runs/wave25-visual-loop/eval.jsonl",
    "runs/wave26a-hairy-3d/eval.jsonl",
    "runs/wave26b-hairy-web/eval.jsonl",
]

# Asset names from KhronosGroup/glTF-Sample-Assets eval to exclude even in third-party repos
FORBIDDEN_EVAL_MESH_STEMS: frozenset[str] = frozenset({
    "avocado", "barramundifish", "boombox", "cesiummilktruck", "damagedhelmet",
    "duck", "fox", "lantern", "waterbottle",
    # Also skip rotationally ambiguous primitives
    "box", "cube", "sphere", "icosphere", "ico4", "balla", "cylinder", "torus",
    "capsule", "tube", "plane", "quad", "disk", "circle", "cone", "prism",
    "colored_sphere", "uv_sphere", "unit_cube", "cornell_box",
})

# Strictly disjoint Train vs Eval 3D mesh repositories (0 overlap with ALL existing eval repos!)
TRAIN_3D_REPOS: list[tuple[str, str, Path]] = [
    ("mrdoob/three.js", "MIT", MESH_CACHE_W27C),
    ("bulletphysics/bullet3", "Zlib", MESH_CACHE_W27C),
    ("google-deepmind/mujoco_menagerie", "BSD-3-Clause", MESH_CACHE_W27C),
    ("elalish/manifold", "Apache-2.0", MESH_CACHE_W27C),
    ("google/model-viewer", "Apache-2.0", MESH_CACHE_W27C),
    ("playcanvas/engine", "MIT", MESH_CACHE_W27C),
    ("NVIDIAGameWorks/kaolin", "Apache-2.0", MESH_CACHE_W27C),
    ("WoLpH/numpy-stl", "BSD-3-Clause", MESH_CACHE_W27C),
    ("nmwsharp/geometry-central", "MIT", MESH_CACHE_W27C),
    ("tinyobjloader/tinyobjloader", "MIT", MESH_CACHE_W27C),
    ("facebookresearch/pytorch3d", "BSD-3-Clause", MESH_CACHE_W27C),
    ("zeux/meshoptimizer", "MIT", MESH_CACHE_W27C),
    ("alecjacobson/common-3d-test-models", "MIT", MESH_CACHE_W24),
    ("assimp/assimp", "BSD-3-Clause", MESH_CACHE_W24),
    ("libigl/libigl-tutorial-data", "MPL-2.0", MESH_CACHE_W24),
]

EVAL_3D_REPOS: list[tuple[str, str, Path]] = [
    ("CesiumGS/cesium", "Apache-2.0", MESH_CACHE_W27C),
    ("bevyengine/bevy", "MIT/Apache-2.0", MESH_CACHE_W27C),
    ("google-deepmind/mujoco", "Apache-2.0", MESH_CACHE_W27C),
    ("godotengine/godot-demo-projects", "MIT", MESH_CACHE_W27C),
    ("KhronosGroup/glTF-Asset-Generator", "MIT", MESH_CACHE_W27C),
    ("sp4cerat/Fast-Quadric-Mesh-Simplification", "MIT", MESH_CACHE_W27C),
]

# Strictly disjoint Train vs Eval SVG repositories (0 overlap with ALL existing eval repos!)
TRAIN_SVG_REPOS: list[tuple[str, str, Path]] = [
    ("hfg-gmuend/openmoji", "CC-BY-SA-4.0", SVG_CACHE_W27C),
    ("twitter/twemoji", "MIT/CC-BY-4.0", SVG_CACHE_W23),
    ("vscode-icons/vscode-icons", "MIT", SVG_CACHE_W27C),
    ("devicons/devicon", "MIT", SVG_CACHE_W23),
    ("lipis/flag-icons", "MIT", SVG_CACHE_W23),
    ("edent/SuperTinyIcons", "MIT", SVG_CACHE_W27C),
    ("catppuccin/vscode-icons", "MIT", SVG_CACHE_W27C),
    ("bytedance/IconPark", "Apache-2.0", SVG_CACHE_W27C),
    ("lucide-icons/lucide", "ISC", SVG_CACHE_W23),
    ("tabler/tabler-icons", "MIT", SVG_CACHE_W23),
    ("feathericons/feather", "MIT", SVG_CACHE_W23),
    ("phosphor-icons/core", "MIT", SVG_CACHE_W27C),
    ("twbs/icons", "MIT", SVG_CACHE_W27C),
    ("radix-ui/icons", "MIT", SVG_CACHE_W27C),
    ("simple-icons/simple-icons", "CC0-1.0", SVG_CACHE_W27C),
    ("google/material-design-icons", "Apache-2.0", SVG_CACHE_W27C),
    ("FortAwesome/Font-Awesome", "MIT/CC-BY-4.0", SVG_CACHE_W27C),
]

EVAL_SVG_REPOS: list[tuple[str, str, Path]] = [
    ("walkxcode/dashboard-icons", "Apache-2.0", SVG_CACHE_W27C),
    ("PKief/vscode-material-icon-theme", "MIT", SVG_CACHE_W27C),
    ("iconoir-icons/iconoir", "MIT", SVG_CACHE_W27C),
    ("ionic-team/ionicons", "MIT", SVG_CACHE_W27C),
    ("Remix-Design/RemixIcon", "Apache-2.0", SVG_CACHE_W27C),
    ("primer/octicons", "MIT", SVG_CACHE_W27C),
]


# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------

POSE_SINGLE_SYSTEM_PROMPT = (
    "You are an expert 3D computer vision & rigid-body pose estimation engineer. "
    "Given renders of the same 3D mesh from an identical fixed studio camera (Z-up right-handed coordinates; "
    "canonical Image 1 displays the camera-projected RGB axis compass Red=+X, Green=+Y, Blue=+Z and origin reference), "
    "recover the exact 6-DoF rigid + scale pose JSON (`rx_deg`, `ry_deg`, `rz_deg`, `tx`, `ty`, `tz`, `scale`) "
    "applied via `V' = (V * scale) @ (Rz @ Ry @ Rx).T + [tx, ty, tz]` (intrinsic XYZ Euler angles in degrees). "
    "Return only valid JSON."
)

SVG_SINGLE_SYSTEM_PROMPT = (
    "You are an expert vector graphics engineer. Given a 256x256 PNG rendering of a complex multi-path "
    "or multi-color vector illustration/icon on a white background, reconstruct clean, valid, standalone "
    "`<svg>...</svg>` markup preserving every path, Bezier/arc curve, layer order, stroke width, fill, "
    "and gradient accurately. Return only the `<svg>...</svg>` markup."
)

VLOOP_SYSTEM_PROMPT = (
    "You are a multimodal engineering assistant equipped with real visual inspection tools. "
    "Examine the target image(s) carefully, test your draft with the specified render tool, "
    "inspect the returned `TARGET | CANDIDATE | 3x DIFF` comparison image together with the measured "
    "metrics and spatial/color diagnostics (`quadrant_l1`, `fg_bbox_target` vs `fg_bbox_cand`, "
    "`centroid_shift_xy`, and palette hex colors), diagnose concrete discrepancies in your thinking, "
    "and converge monotonically in small damped steps without overshooting. "
    "When calling a tool, emit ONLY `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>`. "
    "When ready to submit your final solution, emit ONLY the clean verified code/JSON with no `<tool_call>`."
)


# ---------------------------------------------------------------------------
# Helpers: Git / JSONL / Existing Eval Blacklist
# ---------------------------------------------------------------------------

def _git_head(repo_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def _load_existing_eval_repos() -> set[str]:
    repos: set[str] = set()
    for pat in EXISTING_EVAL_GLOBS:
        for p in sorted(REPO_ROOT.glob(pat)):
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    row = json.loads(s)
                    if row.get("oss_repo"):
                        repos.add(str(row["oss_repo"]))
    return repos


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _fmt_pose(p: dict[str, float]) -> str:
    ordered = {
        "rx_deg": round(float(p["rx_deg"]), 2),
        "ry_deg": round(float(p["ry_deg"]), 2),
        "rz_deg": round(float(p["rz_deg"]), 2),
        "tx": round(float(p["tx"]), 3),
        "ty": round(float(p["ty"]), 3),
        "tz": round(float(p["tz"]), 3),
        "scale": round(float(p["scale"]), 3),
    }
    return json.dumps(ordered, indent=2)


def _format_diag_summary(res: dict[str, Any]) -> str:
    diag = res.get("diagnostics")
    if not isinstance(diag, dict):
        return ""
    bits: list[str] = []
    ql1 = diag.get("quadrant_l1")
    if isinstance(ql1, dict) and ql1:
        wq, wv = max(ql1.items(), key=lambda kv: float(kv[1]))
        bits.append(f"peak quadrant_l1={wq}({float(wv):.4f})")
    shift = diag.get("centroid_shift_xy")
    if isinstance(shift, list) and len(shift) == 2:
        bits.append(f"centroid_shift_xy=({float(shift[0]):+.3f}, {float(shift[1]):+.3f})")
    tb = diag.get("fg_bbox_target")
    cb = diag.get("fg_bbox_cand")
    if isinstance(tb, list) and isinstance(cb, list) and len(tb) == 4 and len(cb) == 4:
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        bits.append(f"bbox_wh target=({tw:.3f},{th:.3f}) vs cand=({cw:.3f},{ch:.3f})")
    tc = diag.get("top_colors_target")
    cc = diag.get("top_colors_cand")
    if isinstance(tc, list) and isinstance(cc, list) and (tc or cc):
        bits.append(f"top_colors target={tc[:3]} vs cand={cc[:3]}")
    return "; ".join(bits)


# ---------------------------------------------------------------------------
# Part 1: Asymmetric Real OSS 3D Mesh Harvester (OBJ/OFF/STL/glTF/GLB/PLY)
# ---------------------------------------------------------------------------

def _is_asymmetric_mesh(V: np.ndarray, F: np.ndarray) -> bool:
    """Verify mesh is visually asymmetric so 6-DoF Euler poses are unambiguous."""
    cam_az, cam_el, cam_d = 35.0, 22.0, 3.35
    ref = w24.render_mesh_view(V, F, azim_deg=cam_az, elev_deg=cam_el, dist=cam_d, size=128)
    fg = float((np.max(np.abs(ref.astype(np.float32) / 255.0 - w24.STUDIO_BG_FLOAT[None, None, :]), axis=-1) > 0.035).mean())
    if fg < 0.08 or fg > 0.72:
        return False
    # Check 3 distinct rotations; at least 2 must noticeably change appearance (SSIM < 0.925)
    distinct = 0
    for rx, ry, rz in ((0.0, 0.0, 55.0), (40.0, 0.0, 0.0), (0.0, 40.0, -45.0)):
        Vr = w24.apply_pose_to_vertices(V, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        img_r = w24.render_mesh_view(Vr, F, azim_deg=cam_az, elev_deg=cam_el, dist=cam_d, size=128)
        s = w24.compute_ssim(ref, img_r)
        if s < 0.925:
            distinct += 1
    return distinct >= 2


def harvest_3d_meshes(
    repo_specs: list[tuple[str, str, Path]],
    *,
    split: str,
    max_per_repo: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Harvest diverse, asymmetric real OSS 3D meshes (OBJ/OFF/STL/glTF/GLB/PLY) and export normalized .obj."""
    rng = random.Random(seed)
    mesh_out_dir = OUT_DIR / "assets" / split / "meshes"
    mesh_out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".obj", ".ply", ".stl", ".off", ".glb", ".gltf"}
    manifest: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for repo, lic, cache_dir in repo_specs:
        rdir = cache_dir / repo.replace("/", "__")
        if not (rdir / ".git").exists():
            print(f"[warn] 3D repo missing: {repo} at {rdir}", file=sys.stderr)
            continue
        commit = _git_head(rdir)
        raw_files = [
            p for p in sorted(rdir.rglob("*"))
            if p.is_file() and p.suffix.lower() in exts and 200 <= p.stat().st_size <= 4_500_000
        ]
        # Prefer extension diversity (stratify by ext before shuffling)
        by_ext: dict[str, list[Path]] = defaultdict(list)
        for p in raw_files:
            stem_clean = re.sub(r"[^a-z0-9]+", "", p.stem.lower())
            if any(bad == stem_clean or stem_clean.startswith(bad + "_") for bad in FORBIDDEN_EVAL_MESH_STEMS):
                continue
            if "collision" in p.stem.lower() or "degenerate" in p.stem.lower() or "invalid" in p.as_posix().lower():
                continue
            by_ext[p.suffix.lower()].append(p)
        ordered: list[Path] = []
        ext_keys = sorted(by_ext.keys())
        for k in ext_keys:
            rng.shuffle(by_ext[k])
        while any(by_ext.values()):
            for k in ext_keys:
                if by_ext[k]:
                    ordered.append(by_ext[k].pop(0))

        kept_repo = 0
        repo_tag = re.sub(r"[^a-z0-9]+", "_", repo.split("/")[-1].lower()).strip("_")
        for p in ordered:
            if kept_repo >= max_per_repo:
                break
            try:
                V, F = w24.load_mesh(p)
                if len(V) < 24 or len(F) < 28 or len(F) > 140_000:
                    continue
                if not np.isfinite(V).all():
                    continue
                if len(F) > 5500:
                    V, F = w24.simplify_mesh_grid(V, F, grid_res=34)
                Vn, Fn = w24.normalize_mesh(V, F, target_extent=1.60)
                if len(Vn) < 20 or len(Fn) < 24 or not np.isfinite(Vn).all():
                    continue
                ext = Vn.max(axis=0) - Vn.min(axis=0)
                if float(np.min(ext)) < 0.09:
                    continue
                # Deduplicate identical geometry across repos via quantized bbox + counts fingerprint
                st = w24.mesh_stats(Vn, Fn)
                fp = f"{st['num_vertices']}_{st['num_faces']}_{round(st['surface_area'], 2)}_{[round(x, 2) for x in st['extents']]}"
                if fp in seen_hashes:
                    continue
                if not _is_asymmetric_mesh(Vn, Fn):
                    continue
                seen_hashes.add(fp)
            except Exception:
                continue

            stem = re.sub(r"[^a-z0-9]+", "_", p.stem.lower()).strip("_")[:36]
            slug = f"{repo_tag}__{stem}_{kept_repo:02d}"
            obj_path = mesh_out_dir / f"{slug}.obj"
            w24.save_obj(obj_path, Vn, Fn)
            manifest.append({
                "slug": slug,
                "oss_repo": repo,
                "oss_license": lic,
                "oss_file": p.relative_to(rdir).as_posix(),
                "oss_commit": commit,
                "source_ext": p.suffix.lower(),
                "mesh_obj": w24.repo_rel(obj_path),
                "stats": st,
            })
            kept_repo += 1
        print(f"  [3D harvest {split:5s}] {repo:40s} -> {kept_repo} asymmetric meshes", flush=True)

    return manifest


# ---------------------------------------------------------------------------
# Part 2: Canonical Reference + Silhouette Overlay & Dense 6-DoF Pose Rendering
# ---------------------------------------------------------------------------

def _draw_axes_and_crosshair(
    img_u8: np.ndarray,
    cam: dict[str, float],
    *,
    draw_crosshair: bool = True,
) -> Image.Image:
    """Overlay camera-projected RGB XYZ axis compass (Red=+X, Green=+Y, Blue=+Z) + subtle origin crosshair."""
    im = Image.fromarray(img_u8, mode="RGB")
    draw = ImageDraw.Draw(im)
    h, w = img_u8.shape[:2]
    if draw_crosshair:
        cx, cy = w // 2, h // 2
        # Subtle center crosshair + border frame ticks at 25%/50%/75% for precise translation grounding
        tick_col = (180, 188, 200)
        draw.line([(cx - 7, cy), (cx + 7, cy)], fill=tick_col, width=1)
        draw.line([(cx, cy - 7), (cx, cy + 7)], fill=tick_col, width=1)
        for frac in (0.25, 0.50, 0.75):
            tx = int(round(w * frac))
            ty = int(round(h * frac))
            draw.line([(tx, 0), (tx, 4)], fill=tick_col, width=1)
            draw.line([(tx, h - 5), (tx, h - 1)], fill=tick_col, width=1)
            draw.line([(0, ty), (4, ty)], fill=tick_col, width=1)
            draw.line([(w - 5, ty), (w - 1, ty)], fill=tick_col, width=1)

    _eye, right, up, _fwd = w24._camera_basis(float(cam["azim_deg"]), float(cam["elev_deg"]), float(cam["dist"]))
    ox, oy, arm = 30.0, float(h - 32), 20.0
    for vec, col, lbl in (
        (np.array([1.0, 0.0, 0.0], dtype=np.float32), (220, 38, 38), "X"),
        (np.array([0.0, 1.0, 0.0], dtype=np.float32), (22, 163, 74), "Y"),
        (np.array([0.0, 0.0, 1.0], dtype=np.float32), (37, 99, 235), "Z"),
    ):
        dx = float(np.dot(vec, right)) * arm
        dy = -float(np.dot(vec, up)) * arm
        draw.line([(ox, oy), (ox + dx, oy + dy)], fill=col, width=2)
        draw.text((ox + dx + (2 if dx >= 0 else -7), oy + dy + (-6 if dy <= 0 else 1)), lbl, fill=col)
    return im


def _make_canonical_silhouette_overlay(ref_u8: np.ndarray, tgt_u8: np.ndarray, cam: dict[str, float]) -> Image.Image:
    """Create a visual grounding overlay: posed target with crisp crimson contour of canonical reference silhouette + RGB axes."""
    bg = w24.STUDIO_BG_FLOAT[None, None, :]
    ref_fg = np.max(np.abs(ref_u8.astype(np.float32) / 255.0 - bg), axis=-1) > 0.035
    # 1-pixel morphological boundary of canonical silhouette
    padded = np.pad(ref_fg, 1, mode="constant", constant_values=False)
    eroded = (
        padded[:-2, 1:-1] & padded[2:, 1:-1]
        & padded[1:-1, :-2] & padded[1:-1, 2:]
        & ref_fg
    )
    contour = ref_fg & (~eroded)
    out = tgt_u8.copy()
    # Blend crisp dashed-feel amber/coral contour for canonical silhouette outline
    yy, xx = np.nonzero(contour)
    dash = ((xx + yy) % 4) < 3
    out[yy[dash], xx[dash]] = np.array([234, 88, 12], dtype=np.uint8)
    im = _draw_axes_and_crosshair(out, cam, draw_crosshair=True)
    draw = ImageDraw.Draw(im)
    draw.rectangle([5, 5, 146, 21], fill=(28, 34, 46))
    draw.text((10, 8), "POSE + REF OUTLINE", fill=(245, 247, 250))
    return im


def _sample_dense_6dof_pose(V: np.ndarray, F: np.ndarray, cam: dict[str, float], rng: random.Random) -> dict[str, float]:
    """Sample a dense, non-trivial 6-DoF rigid + scale pose keeping the mesh cleanly framed."""
    ref_img = w24.render_mesh_view(
        V, F, azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"], size=128
    )
    for _ in range(30):
        rx = round(rng.uniform(-58.0, 58.0), 1)
        ry = round(rng.uniform(-48.0, 48.0), 1)
        rz = round(rng.uniform(-160.0, 160.0), 1)
        # Avoid near-identity rotations
        if abs(rx) + abs(ry) + abs(rz) < 35.0:
            rz = rng.choice([-75.0, -48.0, 52.0, 95.0, 130.0])
        tx = round(rng.uniform(-0.22, 0.22), 3)
        ty = round(rng.uniform(-0.18, 0.18), 3)
        tz = round(rng.uniform(-0.18, 0.18), 3)
        sc = round(rng.uniform(0.76, 1.16), 3)
        Vp = w24.apply_pose_to_vertices(V, rx_deg=rx, ry_deg=ry, rz_deg=rz, tx=tx, ty=ty, tz=tz, scale=sc)
        img = w24.render_mesh_view(
            Vp, F, azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"], size=128
        )
        fg = np.max(np.abs(img.astype(np.float32) / 255.0 - w24.STUDIO_BG_FLOAT[None, None, :]), axis=-1) > 0.035
        fg_frac = float(fg.mean())
        # Ensure clean framing (no heavy border clipping) and visibly distinct from canonical
        border_touch = float(fg[0, :].mean() + fg[-1, :].mean() + fg[:, 0].mean() + fg[:, -1].mean())
        if 0.06 <= fg_frac <= 0.72 and border_touch < 0.08:
            if w24.compute_ssim(ref_img, img) < 0.92:
                return {"rx_deg": rx, "ry_deg": ry, "rz_deg": rz, "tx": tx, "ty": ty, "tz": tz, "scale": sc}
    # Safe deterministic fallback
    return {"rx_deg": 24.0, "ry_deg": -18.0, "rz_deg": 65.0, "tx": 0.11, "ty": -0.07, "tz": 0.08, "scale": 0.92}


def _pose_single_thinking(
    m: dict[str, Any],
    pose: dict[str, float],
    ref_u8: np.ndarray,
    tgt_u8: np.ndarray,
    cam: dict[str, float],
    has_overlay: bool,
) -> str:
    diag = compute_visual_diagnostics(ref_u8, tgt_u8, include_palette=False)
    shift = diag.get("centroid_shift_xy") or [0.0, 0.0]
    tb = diag.get("fg_bbox_target") or [0.2, 0.2, 0.8, 0.8]
    cb = diag.get("fg_bbox_cand") or [0.2, 0.2, 0.8, 0.8]
    ref_w, ref_h = max(tb[2] - tb[0], 1e-3), max(tb[3] - tb[1], 1e-3)
    tgt_w, tgt_h = max(cb[2] - cb[0], 1e-3), max(cb[3] - cb[1], 1e-3)
    area_ratio = math.sqrt((tgt_w * tgt_h) / (ref_w * ref_h))
    overlay_note = (
        " Using Image 3's orange canonical silhouette outline overlaid on the posed target, "
        if has_overlay
        else " Comparing Image 2 against canonical Image 1 and the bottom-left RGB XYZ axis compass, "
    )
    return (
        f"Analyzing 6-DoF rigid pose for real OSS mesh `{m['oss_file']}` (`{m['oss_repo']}`) from camera "
        f"`azim={cam['azim_deg']} deg, elev={cam['elev_deg']} deg, dist={cam['dist']}`.{overlay_note}"
        f"the projected silhouette centroid shifts by `({shift[0]:+.3f}, {shift[1]:+.3f})` in normalized screen coordinates "
        f"and the apparent span ratio is ~`{area_ratio:.2f}x` (canonical bbox `{ref_w:.2f}x{ref_h:.2f}` -> posed `{tgt_w:.2f}x{tgt_h:.2f}`).\n"
        f"1. **Orientation (`R = Rz @ Ry @ Rx`)**: Tracking the asymmetric silhouette landmarks relative to the Red(+X)/Green(+Y)/Blue(+Z) "
        f"triad indicates intrinsic Euler rotation `rx_deg={pose['rx_deg']}`, `ry_deg={pose['ry_deg']}`, `rz_deg={pose['rz_deg']}`.\n"
        f"2. **Translation & Scale**: Mapping the observed screen offset and depth foreshortening back along camera right/up/forward "
        f"yields `tx={pose['tx']}`, `ty={pose['ty']}`, `tz={pose['tz']}`, and uniform `scale={pose['scale']}`.\n"
        "Outputting the exact 6-DoF pose JSON."
    )


def _round_robin_items(items: list[dict[str, Any]], key: str, count: int, seed: int) -> list[dict[str, Any]]:
    by_k: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_k[str(it[key])].append(it)
    rng = random.Random(seed)
    keys = sorted(by_k.keys())
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(by_k[k])
    out: list[dict[str, Any]] = []
    # Allow cycling if count > len(items) while maximizing repo diversity
    pools = {k: list(v) for k, v in by_k.items()}
    while len(out) < count:
        progressed = False
        for k in keys:
            if not pools[k] and by_k[k]:
                pools[k] = list(by_k[k])
            if pools[k]:
                out.append(pools[k].pop(0))
                progressed = True
                if len(out) >= count:
                    break
        if not progressed:
            break
    return out


def build_track1_dense_pose_single(
    manifest: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
    seed: int,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    cam = {"azim_deg": 35.0, "elev_deg": 22.0, "dist": 3.35}
    palette = [
        (0.45, 0.58, 0.72),
        (0.52, 0.62, 0.56),
        (0.64, 0.54, 0.46),
        (0.48, 0.52, 0.68),
    ]
    img_dir = OUT_DIR / "assets" / split / "pose_single"
    img_dir.mkdir(parents=True, exist_ok=True)
    picked = _round_robin_items(manifest, "oss_repo", target_count, seed)

    def _make_one(idx: int) -> dict[str, Any]:
        m = picked[idx]
        rng = random.Random(seed * 1000 + idx * 31 + 7)
        V, F = w24.load_obj(w24.resolve_repo_path(m["mesh_obj"]))
        base_color = palette[idx % len(palette)]
        pose = _sample_dense_6dof_pose(V, F, cam, rng)

        ref_raw = w24.render_mesh_view(
            V, F, azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"],
            size=256, base_color=base_color,
        )
        ref_im = _draw_axes_and_crosshair(ref_raw, cam, draw_crosshair=True)
        Vp = w24.apply_pose_to_vertices(V, **pose)
        tgt_raw = w24.render_mesh_view(
            Vp, F, azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"],
            size=256, base_color=base_color,
        )

        ref_path = img_dir / f"{split}_p1_{idx:03d}_{m['slug']}_ref.png"
        tgt_path = img_dir / f"{split}_p1_{idx:03d}_{m['slug']}_tgt.png"
        ref_im.save(ref_path, optimize=True)
        Image.fromarray(tgt_raw, mode="RGB").save(tgt_path, optimize=True)

        image_paths = [w24.repo_rel(ref_path), w24.repo_rel(tgt_path)]
        has_overlay = (idx % 2 == 0)
        if has_overlay:
            ov_im = _make_canonical_silhouette_overlay(ref_raw, tgt_raw, cam)
            ov_path = img_dir / f"{split}_p1_{idx:03d}_{m['slug']}_overlay.png"
            ov_im.save(ov_path, optimize=True)
            image_paths.append(w24.repo_rel(ov_path))

        overlay_bullet = (
            "- Image 3 overlays the canonical silhouette outline (orange contour) and RGB axes directly onto the posed target for visual grounding.\n"
            if has_overlay
            else ""
        )
        user_text = (
            f"All 256x256 studio images render the same real OSS 3D mesh (`{m['oss_file']}` from `{m['oss_repo']}`) "
            f"from camera `azim={cam['azim_deg']} deg, elev={cam['elev_deg']} deg, dist={cam['dist']}`.\n"
            "- Image 1 is the canonical reference pose (`rx_deg=0, ry_deg=0, rz_deg=0, tx=0, ty=0, tz=0, scale=1.0`) "
            "with bottom-left RGB XYZ axis compass (Red=+X, Green=+Y, Blue=+Z) and frame crosshair.\n"
            "- Image 2 is the posed target mesh after applying uniform `scale`, intrinsic XYZ Euler rotation `(rx_deg, ry_deg, rz_deg)` "
            "via `R = Rz @ Ry @ Rx`, and translation `(tx, ty, tz)`.\n"
            f"{overlay_bullet}\n"
            "Recover the exact 6-DoF pose JSON (`rx_deg`, `ry_deg`, `rz_deg`, `tx`, `ty`, `tz`, `scale`). Return only valid JSON."
        )
        thinking = _pose_single_thinking(m, pose, ref_raw, tgt_raw, cam, has_overlay)
        gt_json = _fmt_pose(pose)
        row_id = f"w27c_pose_single_{split}_{idx:03d}_{m['slug']}"
        user_parts: list[dict[str, Any]] = [{"type": "image_path", "path": p} for p in image_paths]
        user_parts.append({"type": "text", "text": user_text})
        row = {
            "id": row_id,
            "split": split,
            "family": "wave27c-pose-svg",
            "track": "dense-3d-pose-single",
            "task_type": "dense_6dof_pose_estimation",
            "oss_repo": m["oss_repo"],
            "oss_license": m["oss_license"],
            "oss_file": m["oss_file"],
            "oss_commit": m["oss_commit"],
            "image_paths": image_paths,
            "messages": [
                {"role": "system", "content": POSE_SINGLE_SYSTEM_PROMPT},
                {"role": "user", "content": user_parts},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": gt_json},
                    ],
                },
            ],
            "verifier": {
                "kind": "mesh_pose_rerender",
                "mesh_obj": m["mesh_obj"],
                "target_png": w24.repo_rel(tgt_path),
                "camera": cam,
                "base_color": list(base_color),
                "render_size": 256,
                "min_ssim": 0.90,
                "min_iou": 0.85,
                "gt_pose": pose,
            },
            "meta": {
                "mesh_slug": m["slug"],
                "source_ext": m["source_ext"],
                "has_silhouette_overlay": has_overlay,
                "pose": pose,
            },
        }
        return row

    rows = w24.run_parallel(_make_one, list(range(target_count)), max_workers=max_workers)
    return w24.self_verify_rows(rows, max_workers=max_workers)


# ---------------------------------------------------------------------------
# Part 3: Live 3-Turn & 4-Turn `VisualLoopEnv` (`render_pose`) Convergence
# ---------------------------------------------------------------------------

def _lerp_pose(gt: dict[str, float], err: dict[str, float], alpha: float) -> dict[str, float]:
    """Return `gt + alpha * err` with clean rounded floats and positive scale."""
    return {
        "rx_deg": round(gt["rx_deg"] + alpha * err["rx_deg"], 2),
        "ry_deg": round(gt["ry_deg"] + alpha * err["ry_deg"], 2),
        "rz_deg": round(gt["rz_deg"] + alpha * err["rz_deg"], 2),
        "tx": round(gt["tx"] + alpha * err["tx"], 3),
        "ty": round(gt["ty"] + alpha * err["ty"], 3),
        "tz": round(gt["tz"] + alpha * err["tz"], 3),
        "scale": round(max(0.45, gt["scale"] + alpha * err["scale"]), 3),
    }


def _pose_delta_str(prev_p: dict[str, float], next_p: dict[str, float]) -> str:
    parts: list[str] = []
    for k, unit, fmt in (
        ("rx_deg", "deg", "+.1f"),
        ("ry_deg", "deg", "+.1f"),
        ("rz_deg", "deg", "+.1f"),
        ("tx", "", "+.3f"),
        ("ty", "", "+.3f"),
        ("tz", "", "+.3f"),
        ("scale", "", "+.3f"),
    ):
        d = float(next_p[k]) - float(prev_p[k])
        if abs(d) >= (0.4 if unit == "deg" else 0.004):
            parts.append(f"`{k}` {format(d, fmt)}{unit} (-> {next_p[k]})")
    return ", ".join(parts) if parts else "micro-refinement to exact pose"


def build_track2_vloop_pose_converge(
    manifest: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
    seed: int,
    max_workers: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    cam = {"azim_deg": 35.0, "elev_deg": 22.0, "dist": 3.35}
    pose_color = (0.45, 0.58, 0.72)
    img_dir = OUT_DIR / "assets" / split / "vloop_pose"
    img_dir.mkdir(parents=True, exist_ok=True)
    # Pick extra spares for fault tolerance
    picked = _round_robin_items(manifest, "oss_repo", target_count + 14, seed + 17)

    def _build_one(slot_idx: int, m: dict[str, Any], four_turn: bool) -> dict[str, Any]:
        rng = random.Random(seed * 1000 + slot_idx * 43 + (7 if four_turn else 3))
        V, F = w24.load_obj(w24.resolve_repo_path(m["mesh_obj"]))
        gt_pose = _sample_dense_6dof_pose(V, F, cam, rng)

        ref_raw = w24.render_mesh_view(
            V, F, azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"],
            size=256, base_color=pose_color,
        )
        ref_im = _draw_axes_and_crosshair(ref_raw, cam, draw_crosshair=True)
        Vp = w24.apply_pose_to_vertices(V, **gt_pose)
        tgt_raw = w24.render_mesh_view(
            Vp, F, azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"],
            size=256, base_color=pose_color,
        )

        row_id = f"w27c_vloop_pose_{split}_{slot_idx:03d}_{m['slug']}"
        ref_path = img_dir / f"{row_id}_ref.png"
        tgt_path = img_dir / f"{row_id}_tgt.png"
        ref_im.save(ref_path, optimize=True)
        Image.fromarray(tgt_raw, mode="RGB").save(tgt_path, optimize=True)

        rel_ref = w24.repo_rel(ref_path)
        rel_tgt = w24.repo_rel(tgt_path)
        user_text = (
            f"Both 256x256 images render the same real OSS 3D mesh (`{m['oss_file']}` from `{m['oss_repo']}`) "
            f"from camera `azim={cam['azim_deg']} deg, elev={cam['elev_deg']} deg, dist={cam['dist']}`.\n"
            "- Image 1 is the canonical reference pose (`rx_deg=0, ry_deg=0, rz_deg=0, tx=0, ty=0, tz=0, scale=1.0`) "
            "with bottom-left RGB XYZ axis compass (Red=+X, Green=+Y, Blue=+Z).\n"
            "- Image 2 is the posed target mesh after applying uniform `scale`, intrinsic XYZ Euler rotation "
            "`(rx_deg, ry_deg, rz_deg)` via `R = Rz @ Ry @ Rx`, and translation `(tx, ty, tz)`.\n\n"
            "Recover the exact 6-DoF pose JSON (`rx_deg`, `ry_deg`, `rz_deg`, `tx`, `ty`, `tz`, `scale`) "
            "using `render_pose` to converge monotonically in small damped steps.\n\n"
            f"{format_tool_contract('render_pose', max_turns=4)}"
        )

        # High-precision verifier threshold (>= 0.94 SSIM / 0.90 IoU) so fine Turn-3 (3-8 deg / 0.03)
        # still cleanly motivates the final micro-refinement to PASS >= 0.96 (1.000)!
        verifier = {
            "kind": "mesh_pose_rerender",
            "mesh_obj": m["mesh_obj"],
            "target_png": rel_tgt,
            "camera": cam,
            "base_color": list(pose_color),
            "render_size": 256,
            "min_ssim": 0.94,
            "min_iou": 0.90,
            "gt_pose": gt_pose,
        }
        base_row = {
            "id": row_id,
            "verifier": verifier,
            "messages": [
                {"role": "system", "content": VLOOP_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "path": rel_ref},
                        {"type": "image_path", "path": rel_tgt},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
        }

        env = VisualLoopEnv(base_row, artifact_dir=img_dir, max_turns=4, obs_role="tool", file_prefix=row_id)

        # Search for a strictly monotonic coarse -> medium (-> fine) error schedule verified live!
        chosen_poses: list[dict[str, float]] | None = None
        for attempt in range(18):
            scale_mult = 1.0 + 0.14 * attempt
            s1 = rng.choice([-1.0, 1.0])
            s2 = rng.choice([-1.0, 1.0])
            s3 = rng.choice([-1.0, 1.0])
            base_err = {
                "rx_deg": s1 * rng.uniform(22.0, 36.0) * min(scale_mult, 1.6),
                "ry_deg": s2 * rng.uniform(16.0, 28.0) * min(scale_mult, 1.6),
                "rz_deg": s3 * rng.uniform(34.0, 56.0) * min(scale_mult, 1.6),
                "tx": s1 * rng.uniform(0.11, 0.18),
                "ty": -s2 * rng.uniform(0.08, 0.14),
                "tz": s3 * rng.uniform(0.08, 0.14),
                "scale": (-1.0 if gt_pose["scale"] >= 0.92 else 1.0) * rng.uniform(0.11, 0.17),
            }
            if four_turn:
                # Turn 1 coarse (alpha=1.0), Turn 2 medium (alpha=0.45), Turn 3 fine (3-8 deg, 0.02-0.04 shift)
                p1 = _lerp_pose(gt_pose, base_err, 1.0)
                p2 = _lerp_pose(gt_pose, base_err, 0.44)
                # Explicit fine Turn 3 error strictly in 3-8 deg & 0.02-0.04 shift band!
                fine_err = {
                    "rx_deg": math.copysign(rng.uniform(4.0, 7.5), base_err["rx_deg"]),
                    "ry_deg": math.copysign(rng.uniform(3.0, 6.0), base_err["ry_deg"]),
                    "rz_deg": math.copysign(rng.uniform(4.5, 8.0), base_err["rz_deg"]),
                    "tx": math.copysign(rng.uniform(0.022, 0.038), base_err["tx"]),
                    "ty": math.copysign(rng.uniform(0.015, 0.030), base_err["ty"]),
                    "tz": math.copysign(rng.uniform(0.015, 0.030), base_err["tz"]),
                    "scale": math.copysign(rng.uniform(0.018, 0.032), base_err["scale"]),
                }
                p3 = _lerp_pose(gt_pose, fine_err, 1.0)
                probe_list = [p1, p2, p3]
            else:
                p1 = _lerp_pose(gt_pose, base_err, 1.0)
                fine_err = {
                    "rx_deg": math.copysign(rng.uniform(5.5, 10.0), base_err["rx_deg"]),
                    "ry_deg": math.copysign(rng.uniform(4.0, 8.0), base_err["ry_deg"]),
                    "rz_deg": math.copysign(rng.uniform(6.0, 11.0), base_err["rz_deg"]),
                    "tx": math.copysign(rng.uniform(0.028, 0.048), base_err["tx"]),
                    "ty": math.copysign(rng.uniform(0.020, 0.036), base_err["ty"]),
                    "tz": math.copysign(rng.uniform(0.020, 0.036), base_err["tz"]),
                    "scale": math.copysign(rng.uniform(0.022, 0.040), base_err["scale"]),
                }
                p2 = _lerp_pose(gt_pose, fine_err, 1.0)
                probe_list = [p1, p2]

            scores: list[float] = []
            ok_probe = True
            for pi, cand_p in enumerate(probe_list, start=1):
                res = env.render_pose(cand_p, out_path=img_dir / f"{row_id}__probe_{pi}.png")
                if res.get("passed") or not res.get("image_path"):
                    ok_probe = False
                    break
                scores.append(float(res["score"]))
            # Clean probe files
            for pi in range(1, len(probe_list) + 1):
                (img_dir / f"{row_id}__probe_{pi}.png").unlink(missing_ok=True)
            if not ok_probe:
                continue
            # Require strict monotonic improvement across every turn!
            if four_turn:
                if scores[0] <= 0.80 and (scores[1] - scores[0]) >= 0.05 and (scores[2] - scores[1]) >= 0.025 and scores[2] <= 0.96:
                    chosen_poses = probe_list
                    break
            else:
                if scores[0] <= 0.80 and (scores[1] - scores[0]) >= 0.06 and scores[1] <= 0.96:
                    chosen_poses = probe_list
                    break

        if chosen_poses is None:
            raise RuntimeError(f"{row_id}: failed to find strictly monotonic pose convergence schedule")

        # Execute the trajectory live through VisualLoopEnv.step(...)!
        env.reset()
        all_images = [rel_ref, rel_tgt]
        turn_scores: list[float] = []
        turn_metrics: list[dict[str, Any]] = []

        # Turn 1: Coarse initial pose estimate
        p1 = chosen_poses[0]
        t1_think = (
            f"Comparing canonical Image 1 (with RGB XYZ compass) against posed target Image 2 for `{m['oss_file']}`: "
            f"estimating an initial coarse 6-DoF pose `rx_deg={p1['rx_deg']}, ry_deg={p1['ry_deg']}, rz_deg={p1['rz_deg']}, "
            f"tx={p1['tx']}, ty={p1['ty']}, tz={p1['tz']}, scale={p1['scale']}`. "
            "Calling `render_pose` to inspect the `TARGET | CANDIDATE | 3x DIFF` silhouette overlay and centroid/bbox diagnostics."
        )
        step1 = env.step(format_tool_call("render_pose", {"pose_json": _fmt_pose(p1)}), thinking=t1_think)
        if step1.passed or not step1.tool_result.get("image_path"):
            raise RuntimeError(f"{row_id}: step1 unexpectedly passed or missing image: {step1.tool_result}")
        all_images.append(str(step1.tool_result["image_path"]))
        turn_scores.append(float(step1.tool_result["score"]))
        turn_metrics.append(step1.tool_result)

        prev_p = p1
        prev_res = step1.tool_result

        # Intermediate refinement turns (Turn 2, and Turn 3 if 4-turn)
        for ti, next_p in enumerate(chosen_poses[1:], start=2):
            diag_str = _format_diag_summary(prev_res)
            delta_str = _pose_delta_str(prev_p, next_p)
            is_fine = (ti == len(chosen_poses))
            if ti == 2 and len(chosen_poses) == 3:
                step_label = "medium-step correction (~55% toward target)"
            else:
                step_label = "fine damped small-step refinement (3-8 deg / 0.02-0.04 shift, avoiding overshoot)"
            lift_note = (
                f" Score lifted monotonically from {turn_scores[-2]:.4f} to {turn_scores[-1]:.4f}."
                if len(turn_scores) >= 2
                else ""
            )
            think_i = (
                f"Turn {ti - 1} `render_pose` feedback: ssim={prev_res['ssim']:.4f}, iou={prev_res['iou']:.4f}, "
                f"score={prev_res['score']:.4f}, passed={prev_res['passed']}.{lift_note} "
                f"Diagnostics: {diag_str}. The `3x DIFF` panel shows the remaining silhouette mismatch; "
                f"applying a {step_label}: {delta_str}. Re-checking with `render_pose`."
            )
            step_i = env.step(format_tool_call("render_pose", {"pose_json": _fmt_pose(next_p)}), thinking=think_i)
            if step_i.passed or not step_i.tool_result.get("image_path"):
                raise RuntimeError(f"{row_id}: step{ti} unexpectedly passed or missing image: {step_i.tool_result}")
            all_images.append(str(step_i.tool_result["image_path"]))
            turn_scores.append(float(step_i.tool_result["score"]))
            turn_metrics.append(step_i.tool_result)
            prev_p = next_p
            prev_res = step_i.tool_result

        # Final micro-refinement turn -> exact GT pose with ZERO overshoot!
        final_turn = len(chosen_poses) + 1
        diag_str = _format_diag_summary(prev_res)
        final_delta = _pose_delta_str(prev_p, gt_pose)
        score_chain = " -> ".join(f"{s:.4f}" for s in turn_scores)
        t_final_think = (
            f"Turn {final_turn - 1} `render_pose` feedback: ssim={prev_res['ssim']:.4f}, iou={prev_res['iou']:.4f}, "
            f"score={prev_res['score']:.4f}, passed={prev_res['passed']}. Monotonic score progression so far: {score_chain}. "
            f"Diagnostics: {diag_str}. The silhouette is nearly aligned (`ssim={prev_res['ssim']:.3f}`); "
            f"making the final micro-adjustment without overshooting ({final_delta}) to lock in exact alignment (`PASS >= 0.96`). "
            "Submitting the verified 6-DoF pose JSON now."
        )
        gt_json = _fmt_pose(gt_pose)
        step_final = env.step(gt_json, thinking=t_final_think)
        if not step_final.done or not step_final.passed or float(step_final.reward) < 0.96:
            raise RuntimeError(f"{row_id}: final pose failed or <0.96: {step_final.metrics}")

        # Verify strict monotonicity across the entire trajectory
        full_scores = turn_scores + [float(step_final.reward)]
        if not all(full_scores[i + 1] > full_scores[i] for i in range(len(full_scores) - 1)):
            raise RuntimeError(f"{row_id}: non-monotonic score chain {full_scores}")

        verifier_out = json.loads(json.dumps(verifier))
        verifier_out["self_check_passed"] = bool(step_final.passed)
        verifier_out["self_check_score"] = round(float(step_final.reward), 6)
        verifier_out["self_check_details"] = step_final.metrics

        return {
            "id": row_id,
            "split": split,
            "family": "wave27c-pose-svg",
            "track": "vloop-pose-delta-converge",
            "task_type": "multi_turn_render_pose_converge",
            "oss_repo": m["oss_repo"],
            "oss_license": m["oss_license"],
            "oss_file": m["oss_file"],
            "oss_commit": m["oss_commit"],
            "image_paths": all_images,
            "messages": list(env.messages),
            "verifier": verifier_out,
            "meta": {
                "mesh_slug": m["slug"],
                "source_ext": m["source_ext"],
                "tool_name": "render_pose",
                "num_turns": final_turn,
                "score_progression": [round(s, 6) for s in full_scores],
                "monotonic_lift": round(full_scores[-1] - full_scores[0], 6),
                "strictly_monotonic": True,
                "turn1_score": round(full_scores[0], 6),
                "final_score": round(full_scores[-1], 6),
                "final_metrics": step_final.metrics,
            },
        }

    primary = picked[:target_count]
    spares = list(picked[target_count:])
    rows_out: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def _job(item: tuple[int, dict[str, Any], bool]) -> tuple[int, dict[str, Any] | None, str | None]:
        idx, m, four_t = item
        try:
            return idx, _build_one(idx, m, four_t), None
        except Exception as exc:
            return idx, None, f"{type(exc).__name__}: {exc}"

    jobs = [(i, m, (i % 2 == 0)) for i, m in enumerate(primary)]
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_job, j) for j in jobs]
        for fut in as_completed(futs):
            idx, row, err = fut.result()
            if row is not None:
                rows_out.append(row)
            else:
                errors.append({"split": split, "track": "vloop-pose-delta-converge", "idx": str(idx), "error": str(err)})
                while spares:
                    sp = spares.pop(0)
                    try:
                        rows_out.append(_build_one(idx, sp, (idx % 2 == 0)))
                        break
                    except Exception as exc2:
                        errors.append({"split": split, "track": "vloop-pose-delta-converge", "idx": f"{idx}_spare", "error": str(exc2)})

    rows_out.sort(key=lambda r: r["id"])
    return rows_out, errors


# ---------------------------------------------------------------------------
# Part 4: Complex Multi-Path / Multi-Color Real OSS SVG Harvester
# ---------------------------------------------------------------------------

def harvest_complex_svgs(
    repo_specs: list[tuple[str, str, Path]],
    *,
    split: str,
    max_per_repo: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Harvest complex multi-path, multi-color, Bezier/arc real OSS SVGs across all specified repos."""
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []

    for repo, lic, cache_dir in repo_specs:
        rdir = cache_dir / repo.replace("/", "__")
        if not (rdir / ".git").exists():
            print(f"[warn] SVG repo missing: {repo} at {rdir}", file=sys.stderr)
            continue
        commit = _git_head(rdir)
        all_svgs = sorted(rdir.rglob("*.svg"))
        rng.shuffle(all_svgs)

        tier_a: list[dict[str, Any]] = []  # 8-25 primitives (ideal multi-path!)
        tier_b: list[dict[str, Any]] = []  # 4-7 primitives OR rich compound Bezier/arc paths (>=8 curves)
        seen_names: set[str] = set()

        for p in all_svgs[:1200]:
            if len(tier_a) >= max_per_repo * 2 and len(tier_b) >= max_per_repo:
                break
            try:
                sz = p.stat().st_size
                if sz < 220 or sz > 10_500:
                    continue
                raw = p.read_text(encoding="utf-8", errors="ignore")
                svg = w23svg.clean_svg_markup(raw, max_chars=8200, min_chars=200, ensure_viewbox=True)
                if not svg:
                    continue
                # Avoid external references / text tags that depend on system fonts
                low = svg.lower()
                if "<text" in low or "<tspan" in low or "<use" in low or "<filter" in low or "xlink:href=\"http" in low:
                    continue
                st = w23svg.analyze_svg_structure(svg)
                prims = st["total_primitives"]
                curves = st["bezier_commands"] + st["arc_commands"]
                if prims < 1 or prims > 28:
                    continue
                stem_key = p.stem.lower().split("-")[0]
                if stem_key in seen_names and len(tier_a) + len(tier_b) > max_per_repo:
                    continue
                is_color = (st["num_hex_colors"] >= 2) or (st["gradient_count"] >= 1)
                entry = {
                    "oss_repo": repo,
                    "oss_license": lic,
                    "oss_file": p.relative_to(rdir).as_posix(),
                    "oss_commit": commit,
                    "svg": svg,
                    "stats": st,
                    "is_color": is_color,
                }
                if 8 <= prims <= 25 and (curves >= 2 or is_color or prims >= 9):
                    tier_a.append(entry)
                    seen_names.add(stem_key)
                elif (4 <= prims <= 26 and curves >= 3) or (curves >= 10 and len(svg) >= 400):
                    tier_b.append(entry)
                    seen_names.add(stem_key)
            except Exception:
                continue

        # Prioritize Tier A (8-25 primitives, multi-color first) then Tier B
        tier_a.sort(key=lambda e: (not e["is_color"], -min(e["stats"]["total_primitives"], 18), -e["stats"]["bezier_commands"]))
        tier_b.sort(key=lambda e: (not e["is_color"], -e["stats"]["total_primitives"], -e["stats"]["bezier_commands"]))
        combined = (tier_a + tier_b)[:max_per_repo]
        candidates.extend(combined)
        n_col = sum(1 for e in combined if e["is_color"])
        n_t_a = sum(1 for e in combined if 8 <= e["stats"]["total_primitives"] <= 25)
        print(f"  [SVG harvest {split:5s}] {repo:36s} -> {len(combined):2d} SVGs (color={n_col}, prims_8_25={n_t_a})", flush=True)

    return candidates


def _svg_single_thinking(entry: dict[str, Any]) -> str:
    st = entry["stats"]
    prims_desc = ", ".join(f"{k}:{v}" for k, v in sorted(st["primitive_counts"].items())[:6])
    pal = ", ".join(st["hex_colors"][:6]) if st["hex_colors"] else "currentColor/inherited stroke"
    grad_note = f" Includes {st['gradient_count']} SVG gradient definition(s)." if st["gradient_count"] > 0 else ""
    return (
        f"Inspecting the 256x256 vector render (`{entry['oss_file']}` from `{entry['oss_repo']}`): "
        f"frame uses `viewBox=\"{st['viewBox']}\"` with {st['total_primitives']} vector primitive(s) ({prims_desc}), "
        f"{st['bezier_commands']} Bezier curve command(s), and {st['arc_commands']} elliptical arc command(s). "
        f"Palette uses {st['num_hex_colors']} hex color(s) [{pal}], {st['fill_attrs']} filled element(s), "
        f"and {st['stroke_attrs']} stroked element(s).{grad_note} "
        "Reconstructing layers back-to-front with exact Bezier/arc coordinates, stroke widths, and fills."
    )


def build_track3_hard_svg_single(
    svg_pool: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
    seed: int,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    img_dir = OUT_DIR / "assets" / split / "svg_single"
    img_dir.mkdir(parents=True, exist_ok=True)
    # Round-robin across repos with generous spares in case any SVG renders blank
    picked = _round_robin_items(svg_pool, "oss_repo", min(len(svg_pool), target_count + 24), seed + 31)

    def _make_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
        idx, entry = item
        svg = entry["svg"]
        st = entry["stats"]
        repo_tag = re.sub(r"[^a-z0-9]+", "_", entry["oss_repo"].split("/")[-1].lower()).strip("_")
        stem = re.sub(r"[^a-z0-9]+", "_", Path(entry["oss_file"]).stem.lower()).strip("_")[:32]
        row_id = f"w27c_svg_hard_{split}_{idx:03d}_{repo_tag}_{stem}"
        png_path = img_dir / f"{row_id}.png"
        try:
            w23.render_svg_to_png(svg, png_path, size=256, padding=16, bg="#ffffff")
            arr = w23.load_rgb_float(png_path)
            fg_frac = float((np.min(arr, axis=2) < 0.96).mean())
            if fg_frac < 0.025 or fg_frac > 0.94:
                png_path.unlink(missing_ok=True)
                return None
            div = w23b.measure_png_color_diversity(png_path)
        except Exception:
            png_path.unlink(missing_ok=True)
            return None

        is_color = entry["is_color"] and div["chromatic_ratio"] >= 0.08
        rel_png = w23.repo_rel(png_path)
        vb = st["viewBox"]
        style_note = (
            "Preserve every fill color, gradient, and layer order exactly."
            if is_color
            else "Preserve every path, Bezier/arc curve, stroke width, and fill rule accurately."
        )
        user_text = (
            f"Reconstruct the exact standalone `<svg>...</svg>` markup for this 256x256 complex vector graphic "
            f"(using `viewBox=\"{vb}\"`). {style_note} Output only valid `<svg>...</svg>` XML."
        )
        if is_color:
            verifier: dict[str, Any] = {
                "kind": "svg_color_render_match",
                "ref_png": rel_png,
                "render_size": 256,
                "padding": 16,
                "max_l1": 0.04,
                "max_fg_l1": 0.12,
                "min_ssim": 0.90,
                "min_iou": 0.85,
                "color_preserving": True,
            }
        else:
            verifier = {
                "kind": "svg_render_match",
                "ref_png": rel_png,
                "render_size": 256,
                "padding": 16,
                "min_ssim": 0.90,
                "min_iou": 0.85,
            }

        row = {
            "id": row_id,
            "split": split,
            "family": "wave27c-pose-svg",
            "track": "hard-svg-multipath-single",
            "task_type": "complex_svg_recovery_color" if is_color else "complex_svg_recovery_multipath",
            "oss_repo": entry["oss_repo"],
            "oss_license": entry["oss_license"],
            "oss_file": entry["oss_file"],
            "oss_commit": entry["oss_commit"],
            "image_paths": [rel_png],
            "messages": [
                {"role": "system", "content": SVG_SINGLE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "path": rel_png},
                        {"type": "text", "text": user_text},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": _svg_single_thinking(entry)},
                        {"type": "text", "text": svg},
                    ],
                },
            ],
            "verifier": verifier,
            "meta": {
                "viewBox": vb,
                "total_primitives": st["total_primitives"],
                "bezier_commands": st["bezier_commands"],
                "arc_commands": st["arc_commands"],
                "num_hex_colors": st["num_hex_colors"],
                "gradient_count": st["gradient_count"],
                "is_color_svg": is_color,
                "fg_pixel_fraction": round(fg_frac, 4),
            },
        }
        # Self-verify immediately
        ver = verify_final_answer(row, svg)
        if not ver.get("passed") or float(ver.get("score", 0.0)) < 0.98:
            png_path.unlink(missing_ok=True)
            return None
        row["verifier"]["self_check_passed"] = True
        row["verifier"]["self_check_score"] = round(float(ver["score"]), 6)
        row["verifier"]["self_check_details"] = ver
        return row

    built = w23.run_parallel(_make_one, list(enumerate(picked)), max_workers=max_workers)
    valid = [r for r in built if r is not None]
    # Keep exact target_count and clean unused PNGs
    kept = valid[:target_count]
    kept_pngs = {w23.resolve_repo_path(r["image_paths"][0]).resolve() for r in kept}
    for r in valid[target_count:]:
        w23.resolve_repo_path(r["image_paths"][0]).unlink(missing_ok=True)
    return kept


# ---------------------------------------------------------------------------
# Part 5: Surgical SVG Perturbations & Live 3-/4-Turn `VisualLoopEnv` (`render_svg`)
# ---------------------------------------------------------------------------

def _svg_viewbox_dims(svg: str) -> tuple[float, float, float, float]:
    m = re.search(r'viewBox\s*=\s*["\']([^"\']+)["\']', svg, flags=re.I)
    if m:
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", m.group(1))]
        if len(nums) >= 4 and nums[2] > 0 and nums[3] > 0:
            return nums[0], nums[1], nums[2], nums[3]
    return 0.0, 0.0, 24.0, 24.0


def _shift_hex_controlled(hex_str: str, delta_level: float, seed: int) -> str:
    """Shift a hex color by controlled perceptual magnitude (`delta_level` in [0.25, 1.0])."""
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if delta_level >= 0.7:
        # Large hue shift (channel rotation / strong shift)
        if seed % 2 == 0:
            tr, tg, tb = b, r, g
        else:
            tr, tg, tb = 255 - r, int(g * 0.5 + 40), 255 - b
        if abs(tr - r) + abs(tg - g) + abs(tb - b) < 90:
            tr, tg, tb = (r + 130) % 256, (g + 150) % 256, (b + 100) % 256
    else:
        # Fine shade/saturation error (close to target but visibly off in 3x DIFF)
        dr = int(round(75 * delta_level)) * (1 if r < 140 else -1)
        dg = int(round(55 * delta_level)) * (-1 if g > 110 else 1)
        db = int(round(70 * delta_level)) * (1 if b < 130 else -1)
        tr = max(0, min(255, r + dr))
        tg = max(0, min(255, g + dg))
        tb = max(0, min(255, b + db))
    return f"#{tr:02X}{tg:02X}{tb:02X}"


def _svg_perturb_colors_level(svg: str, *, level: float, seed: int, max_colors: int = 4) -> tuple[str, str]:
    hexes = list(dict.fromkeys(re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", svg)))
    if hexes:
        target_hexes = hexes[:max_colors]
        mapping = {hx: _shift_hex_controlled(hx, level, seed + i) for i, hx in enumerate(target_hexes)}
        out = svg
        for old_hx, new_hx in mapping.items():
            out = re.sub(re.escape(old_hx) + r"(?![0-9a-fA-F])", new_hx, out)
        pairs = ", ".join(f"{k}->{v}" for k, v in list(mapping.items())[:3])
        return out, f"palette mismatch ({pairs})"
    # Monochrome/currentColor icon: perturb stroke-width and/or stroke/fill color
    if re.search(r'stroke-width\s*=\s*["\']([^"\']+)["\']', svg, flags=re.I):
        def _bump_sw(m: re.Match[str]) -> str:
            try:
                v = float(re.findall(r"[\d.]+", m.group(1))[0])
            except Exception:
                v = 2.0
            nv = round(v * (1.0 + 1.15 * level), 2)
            return f'stroke-width="{nv}"'
        out = re.sub(r'stroke-width\s*=\s*["\']([^"\']+)["\']', _bump_sw, svg, flags=re.I)
        if level >= 0.7 and re.search(r'stroke\s*=\s*["\']currentColor["\']', out, flags=re.I):
            out = re.sub(r'stroke\s*=\s*["\']currentColor["\']', 'stroke="#E11D48"', out, flags=re.I)
            return out, f"over-thick stroke-width (+{int(115*level)}%) and wrong stroke color (#E11D48)"
        return out, f"stroke-width mismatch (+{int(115*level)}% thicker than target)"
    # Fallback: root fill tint
    tint = "#DC2626" if level >= 0.7 else "#4B5563"
    out = re.sub(r"<svg\b", f'<svg fill="{tint}"', svg, count=1, flags=re.I)
    return out, f"incorrect fill tint ({tint})"


def _svg_drop_last_primitives(svg: str, drop_k: int) -> tuple[str, str] | None:
    """Remove the last `drop_k` self-closing primitive elements (`<path .../>`, `<circle .../>`, etc.) cleanly."""
    prim_pat = re.compile(r"<(?:path|circle|rect|ellipse|polygon|polyline|line)\b[^>]*/>", flags=re.I | re.S)
    matches = list(prim_pat.finditer(svg))
    if len(matches) < drop_k + 2:
        return None
    to_drop = matches[-drop_k:]
    out = svg
    for m in reversed(to_drop):
        out = out[: m.start()] + out[m.end() :]
    try:
        ET.fromstring(out)
    except Exception:
        return None
    return out, f"missing {drop_k} secondary detail path/primitive layer(s)"


def _svg_perturb_path_geometry(svg: str, *, strength: float, seed: int) -> tuple[str, str]:
    """Perturb Bezier/path coordinates or inner transform by controlled `strength` (in [0.22, 1.3])."""
    x0, y0, vw, vh = _svg_viewbox_dims(svg)
    cx, cy = x0 + 0.5 * vw, y0 + 0.5 * vh

    # Mode A: Directly perturb coordinate numbers inside the longest `<path d="...">` (Bezier/vertex drift!)
    if seed % 2 == 0:
        path_re = re.compile(r'(<path\b[^>]*\bd\s*=\s*["\'])([^"\']+)(["\'])', flags=re.I | re.S)
        matches = list(path_re.finditer(svg))
        if matches:
            # Pick a prominent path with Bezier or multiple coordinates
            best = max(matches, key=lambda m: len(m.group(2)))
            d_str = best.group(2)
            # Tokenize into SVG path commands & numbers; only shift absolute M/L/C/Q/S/T coordinate numbers safely
            tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d_str)
            cur_cmd = ""
            arg_idx = 0
            new_toks: list[str] = []
            shifted_n = 0
            shift_mag = vw * 0.085 * strength
            for tok in tokens:
                if len(tok) == 1 and tok.isalpha():
                    cur_cmd = tok
                    arg_idx = 0
                    new_toks.append(tok)
                    continue
                val = float(tok)
                # Safely shift coordinates of C/c/Q/q/S/s/L/l (skip A/a flags and radii!)
                if cur_cmd in ("C", "Q", "S", "T", "L") and shifted_n < 16:
                    sign = 1.0 if ((arg_idx + seed) % 2 == 0) else -1.0
                    nval = round(val + sign * shift_mag, 2)
                    new_toks.append(f"{nval:g}")
                    shifted_n += 1
                else:
                    new_toks.append(tok)
                arg_idx += 1
            if shifted_n >= 4:
                new_d = " ".join(new_toks)
                cand = svg[: best.start(2)] + new_d + svg[best.end(2) :]
                try:
                    ET.fromstring(cand)
                    return cand, f"Bezier/path control-point drift (~{shift_mag:.2f} viewBox units across {shifted_n} coords)"
                except Exception:
                    pass

    # Mode B: Clean geometric scale/shift/tilt on the inner group
    open_m = re.search(r"<svg\b[^>]*>", svg, flags=re.I | re.S)
    close_idx = svg.lower().rfind("</svg>")
    if not open_m or close_idx < 0:
        return svg, "framing offset"
    head = svg[: open_m.end()]
    body = svg[open_m.end() : close_idx]
    tail = svg[close_idx:]
    if seed % 3 == 0:
        dx = round(vw * 0.11 * strength * (1 if seed % 2 == 0 else -1), 2)
        dy = round(vh * 0.09 * strength * (-1 if seed % 4 == 0 else 1), 2)
        sc = round(max(0.72, 1.0 - 0.14 * strength), 3)
        tx = f"translate({dx} {dy}) translate({cx:.2f} {cy:.2f}) scale({sc}) translate({-cx:.2f} {-cy:.2f})"
        desc = f"geometry offset ({dx:+.2f}, {dy:+.2f}) and scale mismatch ({sc:.2f}x)"
    elif seed % 3 == 1:
        ang = round((14.0 if seed % 2 == 0 else -16.0) * strength, 1)
        dx = round(-vw * 0.06 * strength, 2)
        tx = f"translate({dx} 0) rotate({ang} {cx:.2f} {cy:.2f})"
        desc = f"angular tilt ({ang:+.1f} deg) and horizontal shift ({dx:+.2f})"
    else:
        sx = round(max(0.74, 1.0 - 0.18 * strength), 3)
        sy = round(min(1.18, 1.0 + 0.10 * strength), 3)
        tx = f"translate({cx:.2f} {cy:.2f}) scale({sx} {sy}) translate({-cx:.2f} {-cy:.2f})"
        desc = f"aspect-ratio distortion (scaleX={sx:.2f}, scaleY={sy:.2f})"
    return f'{head}<g transform="{tx}">{body}</g>{tail}', desc


def build_track4_vloop_svg_refine(
    svg_pool: list[dict[str, Any]],
    *,
    split: str,
    target_count: int,
    seed: int,
    max_workers: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    img_dir = OUT_DIR / "assets" / split / "vloop_svg"
    img_dir.mkdir(parents=True, exist_ok=True)
    # Offset seed so Track 4 uses distinct SVGs from Track 3 wherever available
    picked = _round_robin_items(svg_pool, "oss_repo", min(len(svg_pool), target_count + 35), seed + 97)

    def _build_one(slot_idx: int, entry: dict[str, Any], four_turn: bool) -> dict[str, Any]:
        svg = entry["svg"]
        st = entry["stats"]
        repo_tag = re.sub(r"[^a-z0-9]+", "_", entry["oss_repo"].split("/")[-1].lower()).strip("_")
        stem = re.sub(r"[^a-z0-9]+", "_", Path(entry["oss_file"]).stem.lower()).strip("_")[:28]
        row_id = f"w27c_vloop_svg_{split}_{slot_idx:03d}_{repo_tag}_{stem}"
        ref_path = img_dir / f"{row_id}_ref.png"

        w23.render_svg_to_png(svg, ref_path, size=256, padding=16, bg="#ffffff")
        arr = w23.load_rgb_float(ref_path)
        fg_frac = float((np.min(arr, axis=2) < 0.96).mean())
        if fg_frac < 0.025 or fg_frac > 0.94:
            ref_path.unlink(missing_ok=True)
            raise RuntimeError("blank_or_full_svg")
        div = w23b.measure_png_color_diversity(ref_path)
        is_color = entry["is_color"] and div["chromatic_ratio"] >= 0.08
        rel_ref = w23.repo_rel(ref_path)

        # Slightly tighter final threshold so fine Turn-3 polish is genuinely below PASS!
        if is_color:
            verifier: dict[str, Any] = {
                "kind": "svg_color_render_match",
                "ref_png": rel_ref,
                "render_size": 256,
                "padding": 16,
                "max_l1": 0.03,
                "max_fg_l1": 0.09,
                "min_ssim": 0.93,
                "min_iou": 0.90,
                "color_preserving": True,
            }
        else:
            verifier = {
                "kind": "svg_render_match",
                "ref_png": rel_ref,
                "render_size": 256,
                "padding": 16,
                "min_ssim": 0.93,
                "min_iou": 0.90,
            }

        vb = st["viewBox"]
        user_text = (
            f"Reconstruct the exact standalone `<svg>...</svg>` markup for this 256x256 complex vector graphic "
            f"(using `viewBox=\"{vb}\"`). Use `render_svg` to inspect the `TARGET | CANDIDATE | 3x DIFF` heatmap "
            "and spatial/color diagnostics, fixing geometry, Bezier control points, missing layers, stroke widths, "
            "and fill colors iteratively until it passes cleanly.\n\n"
            f"{format_tool_contract('render_svg', max_turns=4)}"
        )
        base_row = {
            "id": row_id,
            "verifier": verifier,
            "messages": [
                {"role": "system", "content": VLOOP_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_path", "path": rel_ref},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
        }

        # Construct monotonic draft ladder: coarse -> medium -> fine (-> final gold)
        draft_ladder_candidates: list[list[tuple[str, str]]] = []
        if four_turn:
            # Ladder A (color/multi-path): Turn 1 geom(1.0)+color(0.95) -> Turn 2 geom(0.45)+color(0.45) -> Turn 3 fine geom(0.26) or fine color(0.35)
            d3_fine_g, desc3_g = _svg_perturb_path_geometry(svg, strength=0.32, seed=slot_idx * 2 + 1)
            d2_med_g, desc2_g = _svg_perturb_path_geometry(svg, strength=0.68, seed=slot_idx * 2 + 1)
            d1_big_g, desc1_g = _svg_perturb_path_geometry(svg, strength=1.20, seed=slot_idx * 2 + 1)

            if is_color:
                d3_col, desc3_c = _svg_perturb_colors_level(svg, level=0.40, seed=slot_idx, max_colors=2)
                d2_col, desc2_c = _svg_perturb_colors_level(svg, level=0.90, seed=slot_idx, max_colors=4)
                d1_both, desc1_b = _svg_perturb_path_geometry(d2_col, strength=1.10, seed=slot_idx * 2)
                draft_ladder_candidates.append([
                    (d1_both, f"{desc1_b}; {desc2_c}"),
                    (d2_col, f"geometry aligned, remaining {desc2_c}"),
                    (d3_col, f"major hues fixed, remaining subtle {desc3_c}"),
                ])
                d2_g_c, desc2_gc = _svg_perturb_path_geometry(d3_col, strength=0.65, seed=slot_idx * 2 + 1)
                draft_ladder_candidates.append([
                    (d1_both, f"{desc1_b}; {desc2_c}"),
                    (d2_g_c, f"coarse offset reduced to {desc2_gc}; {desc3_c}"),
                    (d3_col, f"geometry converged, remaining fine {desc3_c}"),
                ])
            drop2 = _svg_drop_last_primitives(svg, 2)
            if drop2 is not None:
                d3_drop, desc3_d = drop2
                d2_drop_g, desc2_dg = _svg_perturb_path_geometry(d3_drop, strength=0.60, seed=slot_idx * 2 + 1)
                d1_drop_big, desc1_db = _svg_perturb_path_geometry(d3_drop, strength=1.20, seed=slot_idx * 2 + 1)
                draft_ladder_candidates.append([
                    (d1_drop_big, f"{desc1_db}; {desc3_d}"),
                    (d2_drop_g, f"improved framing to {desc2_dg}; {desc3_d}"),
                    (d3_drop, f"framing aligned, remaining {desc3_d}"),
                ])
            # Pure geometry coarse -> medium -> fine ladder (works reliably on every SVG)
            draft_ladder_candidates.append([
                (d1_big_g, desc1_g),
                (d2_med_g, desc2_g),
                (d3_fine_g, desc3_g),
            ])
        else:
            # 3-turn ladder: Turn 1 coarse -> Turn 2 fine -> Turn 3 exact gold
            if is_color:
                d2_col, desc2_c = _svg_perturb_colors_level(svg, level=0.65, seed=slot_idx, max_colors=3)
                d1_both, desc1_b = _svg_perturb_path_geometry(d2_col, strength=1.05, seed=slot_idx * 2)
                draft_ladder_candidates.append([
                    (d1_both, f"{desc1_b}; {desc2_c}"),
                    (d2_col, f"geometry fixed, remaining {desc2_c}"),
                ])
            drop2 = _svg_drop_last_primitives(svg, 2)
            if drop2 is not None:
                d2_drop, desc2_d = drop2
                d1_drop_g, desc1_dg = _svg_perturb_path_geometry(d2_drop, strength=1.05, seed=slot_idx * 2 + 1)
                draft_ladder_candidates.append([
                    (d1_drop_g, f"{desc1_dg}; {desc2_d}"),
                    (d2_drop, f"base framing aligned, remaining {desc2_d}"),
                ])
            d2_fine, desc2_f = _svg_perturb_path_geometry(svg, strength=0.45, seed=slot_idx * 2 + 1)
            d1_big, desc1_b = _svg_perturb_path_geometry(svg, strength=1.15, seed=slot_idx * 2 + 1)
            draft_ladder_candidates.append([
                (d1_big, desc1_b),
                (d2_fine, desc2_f),
            ])

        env = VisualLoopEnv(base_row, artifact_dir=img_dir, max_turns=4, obs_role="tool", file_prefix=row_id)

        # Find the first candidate ladder that is 100% failing on intermediate turns AND strictly monotonic!
        chosen_ladder: list[tuple[str, str]] | None = None
        for ladder in draft_ladder_candidates:
            scores: list[float] = []
            ok = True
            for li, (d_svg, _desc) in enumerate(ladder, start=1):
                res = env.render_svg(d_svg, out_path=img_dir / f"{row_id}__probe_{li}.png")
                if res.get("passed") or not res.get("image_path") or res.get("error"):
                    ok = False
                    break
                scores.append(float(res["score"]))
            for li in range(1, len(ladder) + 1):
                (img_dir / f"{row_id}__probe_{li}.png").unlink(missing_ok=True)
            if not ok:
                continue
            # Strictly monotonic with clear lift between turns
            if all(scores[i + 1] > scores[i] + 0.015 for i in range(len(scores) - 1)) and scores[-1] < 0.96:
                chosen_ladder = ladder
                break

        if chosen_ladder is None:
            ref_path.unlink(missing_ok=True)
            raise RuntimeError(f"{row_id}: no strictly monotonic SVG draft ladder found")

        # Replay cleanly through VisualLoopEnv.step(...)!
        env.reset()
        all_images = [rel_ref]
        turn_scores: list[float] = []
        defects_repaired: list[str] = []

        # Turn 1
        d1_svg, d1_desc = chosen_ladder[0]
        t1_think = (
            f"Inspecting the 256x256 vector graphic (`viewBox=\"{vb}\"`, ~{st['total_primitives']} primitives): "
            "drafting an initial standalone `<svg>` covering the main silhouette and color layers, "
            "then calling `render_svg` to inspect the `TARGET | CANDIDATE | 3x DIFF` heatmap and diagnostics."
        )
        step1 = env.step(format_tool_call("render_svg", {"svg_code": d1_svg}), thinking=t1_think)
        if step1.passed or not step1.tool_result.get("image_path"):
            raise RuntimeError(f"{row_id}: step1 unexpectedly passed or missing image")
        all_images.append(str(step1.tool_result["image_path"]))
        turn_scores.append(float(step1.tool_result["score"]))
        defects_repaired.append(d1_desc)

        prev_res = step1.tool_result
        prev_desc = d1_desc

        for ti, (di_svg, di_desc) in enumerate(chosen_ladder[1:], start=2):
            diag_str = _format_diag_summary(prev_res)
            lift_note = (
                f" Score improved monotonically from {turn_scores[-2]:.4f} to {turn_scores[-1]:.4f}."
                if len(turn_scores) >= 2
                else ""
            )
            think_i = (
                f"Turn {ti - 1} `render_svg` feedback: ssim={prev_res['ssim']:.4f}, iou={prev_res['iou']:.4f}, "
                f"fg_l1={prev_res['fg_l1']:.4f}, score={prev_res['score']:.4f}, passed={prev_res['passed']}.{lift_note} "
                f"Diagnostics: {diag_str}. The `3x DIFF` heatmap reveals concrete discrepancies ({prev_desc}). "
                f"Applying a targeted SVG fix and calling `render_svg` to verify progress before final polish."
            )
            step_i = env.step(format_tool_call("render_svg", {"svg_code": di_svg}), thinking=think_i)
            if step_i.passed or not step_i.tool_result.get("image_path"):
                raise RuntimeError(f"{row_id}: step{ti} unexpectedly passed or missing image")
            all_images.append(str(step_i.tool_result["image_path"]))
            turn_scores.append(float(step_i.tool_result["score"]))
            defects_repaired.append(di_desc)
            prev_res = step_i.tool_result
            prev_desc = di_desc

        # Final verified SVG turn
        final_turn = len(chosen_ladder) + 1
        diag_str = _format_diag_summary(prev_res)
        score_chain = " -> ".join(f"{s:.4f}" for s in turn_scores)
        t_final_think = (
            f"Turn {final_turn - 1} `render_svg` feedback: ssim={prev_res['ssim']:.4f}, iou={prev_res['iou']:.4f}, "
            f"fg_l1={prev_res['fg_l1']:.4f}, score={prev_res['score']:.4f}, passed={prev_res['passed']}. "
            f"Monotonic score progression: {score_chain}. Diagnostics: {diag_str}. "
            f"The `3x DIFF` heatmap pinpoints the final discrepancy ({prev_desc}). "
            "Applying the exact final correction to coordinates, paths, and palette so Chrome SSIM/IoU/fg_l1 match cleanly. "
            "Submitting the final standalone `<svg>` now."
        )
        step_final = env.step(svg, thinking=t_final_think)
        if not step_final.done or not step_final.passed or float(step_final.reward) < 0.98:
            raise RuntimeError(f"{row_id}: final SVG failed verifier: {step_final.metrics}")

        full_scores = turn_scores + [float(step_final.reward)]
        if not all(full_scores[i + 1] > full_scores[i] for i in range(len(full_scores) - 1)):
            raise RuntimeError(f"{row_id}: non-monotonic SVG score chain {full_scores}")

        verifier_out = json.loads(json.dumps(verifier))
        verifier_out["self_check_passed"] = True
        verifier_out["self_check_score"] = round(float(step_final.reward), 6)
        verifier_out["self_check_details"] = step_final.metrics

        return {
            "id": row_id,
            "split": split,
            "family": "wave27c-pose-svg",
            "track": "vloop-svg-bezier-refine",
            "task_type": "multi_turn_render_svg_refine",
            "oss_repo": entry["oss_repo"],
            "oss_license": entry["oss_license"],
            "oss_file": entry["oss_file"],
            "oss_commit": entry["oss_commit"],
            "image_paths": all_images,
            "messages": list(env.messages),
            "verifier": verifier_out,
            "meta": {
                "viewBox": vb,
                "total_primitives": st["total_primitives"],
                "bezier_commands": st["bezier_commands"],
                "arc_commands": st["arc_commands"],
                "is_color_svg": is_color,
                "tool_name": "render_svg",
                "num_turns": final_turn,
                "defects_repaired": defects_repaired,
                "score_progression": [round(s, 6) for s in full_scores],
                "monotonic_lift": round(full_scores[-1] - full_scores[0], 6),
                "strictly_monotonic": True,
                "turn1_score": round(full_scores[0], 6),
                "final_score": round(full_scores[-1], 6),
                "final_metrics": step_final.metrics,
            },
        }

    primary = picked[:target_count]
    spares = list(picked[target_count:])
    rows_out: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def _job(item: tuple[int, dict[str, Any], bool]) -> tuple[int, dict[str, Any] | None, str | None]:
        idx, entry, four_t = item
        try:
            return idx, _build_one(idx, entry, four_t), None
        except Exception as exc:
            return idx, None, f"{type(exc).__name__}: {exc}"

    jobs = [(i, e, (i % 2 == 0)) for i, e in enumerate(primary)]
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_job, j) for j in jobs]
        for fut in as_completed(futs):
            idx, row, err = fut.result()
            if row is not None:
                rows_out.append(row)
            else:
                errors.append({"split": split, "track": "vloop-svg-bezier-refine", "idx": str(idx), "error": str(err)})
                while spares:
                    sp = spares.pop(0)
                    try:
                        rows_out.append(_build_one(idx, sp, (idx % 2 == 0)))
                        break
                    except Exception as exc2:
                        errors.append({"split": split, "track": "vloop-svg-bezier-refine", "idx": f"{idx}_spare", "error": str(exc2)})

    rows_out.sort(key=lambda r: r["id"])
    return rows_out, errors


# ---------------------------------------------------------------------------
# Audits: Negative Turn-1, Monotonic Lift, Repo Disjointness, TmlV0Renderer
# ---------------------------------------------------------------------------

def _extract_turn1_draft(row: dict[str, Any]) -> str:
    msg = row["messages"][2]
    parsed = parse_tool_call(msg)
    if parsed is None:
        raise ValueError(f"Row {row['id']} Turn 1 has no <tool_call>")
    _tname, args = parsed
    for k in ("svg_code", "pose_json"):
        if k in args:
            val = args[k]
            return json.dumps(val) if isinstance(val, dict) else str(val)
    raise ValueError(f"Row {row['id']} Turn 1 missing arg")


def _audit_vloop_negative_and_lift(rows: list[dict[str, Any]], max_workers: int = 6) -> dict[str, Any]:
    vloop_rows = [r for r in rows if r["track"].startswith("vloop-")]

    def _check_one(row: dict[str, Any]) -> dict[str, Any]:
        draft = _extract_turn1_draft(row)
        ver = verify_final_answer(row, draft)
        t1_score = float(ver.get("score", 0.0))
        final_score = float(row["verifier"].get("self_check_score", 0.0))
        prog = row["meta"].get("score_progression") or []
        strictly_mono = bool(len(prog) >= 3 and all(prog[i + 1] > prog[i] for i in range(len(prog) - 1)))
        return {
            "id": row["id"],
            "track": row["track"],
            "rejected": not bool(ver.get("passed")),
            "turn1_score": round(t1_score, 6),
            "final_score": round(final_score, 6),
            "positive_lift": final_score > t1_score,
            "strictly_monotonic": strictly_mono,
        }

    results = w24.run_parallel(_check_one, vloop_rows, max_workers=max_workers)
    rej = sum(1 for x in results if x["rejected"])
    pos = sum(1 for x in results if x["positive_lift"])
    mono = sum(1 for x in results if x["strictly_monotonic"])
    mean_t1 = round(sum(x["turn1_score"] for x in results) / max(len(results), 1), 4)
    mean_fin = round(sum(x["final_score"] for x in results) / max(len(results), 1), 4)
    return {
        "total_vloop_rows": len(results),
        "turn1_rejected": rej,
        "all_turn1_rejected": rej == len(results),
        "positive_lift_count": pos,
        "all_positive_lift": pos == len(results),
        "strictly_monotonic_count": mono,
        "all_strictly_monotonic": mono == len(results),
        "mean_turn1_score": mean_t1,
        "mean_final_score": mean_fin,
        "mean_lift": round(mean_fin - mean_t1, 4),
        "leaks": [x for x in results if not x["rejected"] or not x["positive_lift"] or not x["strictly_monotonic"]][:10],
    }


def _run_tml_v0_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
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
                        abs_p = w23.resolve_repo_path(blk["path"])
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
    overall_max = 0

    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lengths: list[int] = []
        img_counts: list[int] = []
        failed: list[dict[str, str]] = []
        for r in rows:
            try:
                msgs = hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                row_imgs = 0
                min_imgs = 2 if r["track"].startswith("vloop-") else 1
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    n_img = sum(1 for c in mi.chunks if type(c).__name__ == "ImageChunk")
                    row_imgs = max(row_imgs, n_img)
                    if n_img < min_imgs:
                        raise ValueError(f"Expected >={min_imgs} ImageChunks, got {n_img}")
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    if float((weights > 0).sum().item()) <= 0:
                        raise ValueError("zero trainable tokens")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                lengths.append(row_max)
                img_counts.append(row_imgs)
                overall_max = max(overall_max, row_max)
            except Exception as exc:
                failed.append({"id": str(r.get("id")), "error": f"{type(exc).__name__}: {exc}"})
        if failed:
            all_ok = False
        ls = sorted(lengths)
        p95 = ls[int(0.95 * (len(ls) - 1))] if ls else 0
        summary["splits"][label] = {
            "total": len(rows),
            "ok": len(lengths),
            "failed": len(failed),
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "min_image_chunks": min(img_counts) if img_counts else 0,
            "max_image_chunks": max(img_counts) if img_counts else 0,
            "sample_failures": failed[:5],
        }
    summary["overall_max_tokens"] = overall_max
    summary["all_ok"] = all_ok
    return summary


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    track_counts: Counter[str] = Counter()
    track_pass: Counter[str] = Counter()
    turn_dist: Counter[str] = Counter()
    repos_3d: set[str] = set()
    repos_svg: set[str] = set()
    mesh_exts: Counter[str] = Counter()
    missing_imgs = 0
    missing_thinking = 0

    for r in rows:
        tr = str(r["track"])
        track_counts[tr] += 1
        if r["verifier"].get("self_check_passed"):
            track_pass[tr] += 1
        nt = int((r.get("meta") or {}).get("num_turns", 1))
        turn_dist[str(nt)] += 1
        repo = str(r.get("oss_repo") or "")
        if "pose" in tr:
            repos_3d.add(repo)
            ext = str((r.get("meta") or {}).get("source_ext") or "")
            if ext:
                mesh_exts[ext] += 1
        else:
            repos_svg.add(repo)
        for p in r.get("image_paths") or []:
            if not w23.resolve_repo_path(p).is_file():
                missing_imgs += 1
        # Verify every assistant turn has structured thinking + text
        for m in r["messages"]:
            if m.get("role") == "assistant":
                c = m.get("content")
                if not (isinstance(c, list) and any(b.get("type") == "thinking" and str(b.get("thinking", "")).strip() for b in c)):
                    missing_thinking += 1

    all_repos = sorted(repos_3d | repos_svg)
    return {
        "total": len(rows),
        "passed": sum(track_pass.values()),
        "pass_rate": round(sum(track_pass.values()) / max(len(rows), 1), 4),
        "per_track": {
            tr: {
                "count": track_counts[tr],
                "passed": track_pass[tr],
                "pass_rate": round(track_pass[tr] / max(track_counts[tr], 1), 4),
            }
            for tr in sorted(track_counts.keys())
        },
        "turn_distribution": dict(sorted(turn_dist.items())),
        "unique_oss_repos": len(all_repos),
        "unique_3d_repos": len(repos_3d),
        "unique_svg_repos": len(repos_svg),
        "3d_repos": sorted(repos_3d),
        "svg_repos": sorted(repos_svg),
        "mesh_source_extensions": dict(sorted(mesh_exts.items())),
        "missing_images": missing_imgs,
        "missing_thinking_turns": missing_thinking,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & audit Wave 27C Pose Convergence & Precision Multi-Path SVG dataset.")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker threads.")
    parser.add_argument("--max-ctx", type=int, default=65536, help="Max context length for TmlV0Renderer dry-run.")
    parser.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer dry-run.")
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Hard guard: verify 0 overlap with all existing eval repos BEFORE generating anything
    existing_eval_repos = _load_existing_eval_repos()
    planned_train_repos = {r for r, _, _ in TRAIN_3D_REPOS} | {r for r, _, _ in TRAIN_SVG_REPOS}
    planned_eval_repos = {r for r, _, _ in EVAL_3D_REPOS} | {r for r, _, _ in EVAL_SVG_REPOS}
    bad_vs_existing = sorted(planned_train_repos & existing_eval_repos)
    bad_train_eval = sorted(planned_train_repos & planned_eval_repos)
    if bad_vs_existing:
        raise RuntimeError(f"Train repos overlap existing eval benchmarks: {bad_vs_existing}")
    if bad_train_eval:
        raise RuntimeError(f"Train repos overlap Wave 27C eval repos: {bad_train_eval}")

    print("[Wave 27C] Step 1/5: Harvesting diverse asymmetric real OSS 3D meshes (OBJ/OFF/STL/glTF/GLB/PLY)...", flush=True)
    train_meshes = harvest_3d_meshes(TRAIN_3D_REPOS, split="train", max_per_repo=8, seed=2701)
    eval_meshes = harvest_3d_meshes(EVAL_3D_REPOS, split="eval", max_per_repo=8, seed=2702)
    print(f"  -> Harvested 3D meshes: train={len(train_meshes)} across {len({m['oss_repo'] for m in train_meshes})} repos, "
          f"eval={len(eval_meshes)} across {len({m['oss_repo'] for m in eval_meshes})} repos", flush=True)

    print("[Wave 27C] Step 2/5: Harvesting complex multi-path / multi-color real OSS SVGs...", flush=True)
    train_svgs = harvest_complex_svgs(TRAIN_SVG_REPOS, split="train", max_per_repo=12, seed=2703)
    eval_svgs = harvest_complex_svgs(EVAL_SVG_REPOS, split="eval", max_per_repo=14, seed=2704)
    print(f"  -> Harvested complex SVGs: train={len(train_svgs)} across {len({s['oss_repo'] for s in train_svgs})} repos, "
          f"eval={len(eval_svgs)} across {len({s['oss_repo'] for s in eval_svgs})} repos", flush=True)

    print("[Wave 27C] Step 3/5: Building Track 1 (`dense-3d-pose-single`: 80 train / 20 eval) & Track 3 (`hard-svg-multipath-single`: 60 train / 15 eval)...", flush=True)
    t1_train = build_track1_dense_pose_single(train_meshes, split="train", target_count=80, seed=2711, max_workers=args.workers)
    t1_eval = build_track1_dense_pose_single(eval_meshes, split="eval", target_count=20, seed=2712, max_workers=args.workers)
    print(f"  -> dense-3d-pose-single: train={len(t1_train)}, eval={len(t1_eval)}", flush=True)

    t3_train = build_track3_hard_svg_single(train_svgs, split="train", target_count=60, seed=2731, max_workers=args.workers)
    t3_eval = build_track3_hard_svg_single(eval_svgs, split="eval", target_count=15, seed=2732, max_workers=args.workers)
    print(f"  -> hard-svg-multipath-single: train={len(t3_train)}, eval={len(t3_eval)}", flush=True)

    print("[Wave 27C] Step 4/5: Running live 3-turn & 4-turn VisualLoopEnv trajectories (Track 2 Pose: 60/15, Track 4 SVG: 60/15)...", flush=True)
    t2_train, t2_tr_err = build_track2_vloop_pose_converge(train_meshes, split="train", target_count=60, seed=2721, max_workers=args.workers)
    t2_eval, t2_ev_err = build_track2_vloop_pose_converge(eval_meshes, split="eval", target_count=15, seed=2722, max_workers=args.workers)
    print(f"  -> vloop-pose-delta-converge: train={len(t2_train)} (err={len(t2_tr_err)}), eval={len(t2_eval)} (err={len(t2_ev_err)})", flush=True)

    t4_train, t4_tr_err = build_track4_vloop_svg_refine(train_svgs, split="train", target_count=60, seed=2741, max_workers=args.workers)
    t4_eval, t4_ev_err = build_track4_vloop_svg_refine(eval_svgs, split="eval", target_count=15, seed=2742, max_workers=args.workers)
    print(f"  -> vloop-svg-bezier-refine: train={len(t4_train)} (err={len(t4_tr_err)}), eval={len(t4_eval)} (err={len(t4_ev_err)})", flush=True)

    train_rows = t1_train + t2_train + t3_train + t4_train
    eval_rows = t1_eval + t2_eval + t3_eval + t4_eval
    _save_jsonl(OUT_DIR / "train.jsonl", train_rows)
    _save_jsonl(OUT_DIR / "eval.jsonl", eval_rows)

    print("[Wave 27C] Step 5/5: Running strict audits (negative Turn-1, monotonic lift, 0-repo-overlap, TmlV0Renderer dry-run)...", flush=True)
    vloop_audit_train = _audit_vloop_negative_and_lift(train_rows, max_workers=args.workers)
    vloop_audit_eval = _audit_vloop_negative_and_lift(eval_rows, max_workers=args.workers)

    train_stats = _summarize_split(train_rows)
    eval_stats = _summarize_split(eval_rows)
    train_repo_set = set(train_stats["3d_repos"]) | set(train_stats["svg_repos"])
    eval_repo_set = set(eval_stats["3d_repos"]) | set(eval_stats["svg_repos"])
    overlap_w27c = sorted(train_repo_set & eval_repo_set)
    overlap_existing_eval = sorted(train_repo_set & existing_eval_repos)

    dry_run: dict[str, Any] | None = None
    if not args.skip_dry_run:
        dry_run = _run_tml_v0_dry_run(train_rows, eval_rows, max_ctx=args.max_ctx)

    audit = {
        "wave": "wave27c-pose-svg-refinement",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "train": train_stats,
        "eval": eval_stats,
        "repo_disjointness": {
            "train_repos": len(train_repo_set),
            "eval_repos": len(eval_repo_set),
            "w27c_train_vs_eval_overlap": overlap_w27c,
            "w27c_train_vs_all_existing_eval_overlap": overlap_existing_eval,
            "existing_eval_repos_checked": len(existing_eval_repos),
            "clean": (len(overlap_w27c) == 0 and len(overlap_existing_eval) == 0),
        },
        "vloop_convergence_audit": {
            "train": vloop_audit_train,
            "eval": vloop_audit_eval,
            "all_turn1_rejected": bool(vloop_audit_train["all_turn1_rejected"] and vloop_audit_eval["all_turn1_rejected"]),
            "all_positive_lift": bool(vloop_audit_train["all_positive_lift"] and vloop_audit_eval["all_positive_lift"]),
            "all_strictly_monotonic": bool(vloop_audit_train["all_strictly_monotonic"] and vloop_audit_eval["all_strictly_monotonic"]),
        },
        "tml_v0_dry_run": dry_run,
        "build_errors": {
            "vloop_pose_train": t2_tr_err,
            "vloop_pose_eval": t2_ev_err,
            "vloop_svg_train": t4_tr_err,
            "vloop_svg_eval": t4_ev_err,
        },
    }

    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("\n=== Wave 27C Audit Summary ===", flush=True)
    print(f"Train: {train_stats['passed']}/{train_stats['total']} ({train_stats['pass_rate']*100:.1f}%) | "
          f"3D repos={train_stats['unique_3d_repos']} | SVG repos={train_stats['unique_svg_repos']} | "
          f"mesh_exts={train_stats['mesh_source_extensions']} | turns={train_stats['turn_distribution']}")
    print(f"Eval : {eval_stats['passed']}/{eval_stats['total']} ({eval_stats['pass_rate']*100:.1f}%) | "
          f"3D repos={eval_stats['unique_3d_repos']} | SVG repos={eval_stats['unique_svg_repos']} | "
          f"mesh_exts={eval_stats['mesh_source_extensions']} | turns={eval_stats['turn_distribution']}")
    print(f"Repo disjointness: clean={audit['repo_disjointness']['clean']} "
          f"(train_vs_eval={len(overlap_w27c)}, train_vs_existing_eval={len(overlap_existing_eval)} across {len(existing_eval_repos)} eval repos)")
    print(f"VLoop convergence: train turn1_rej={vloop_audit_train['turn1_rejected']}/{vloop_audit_train['total_vloop_rows']} "
          f"mono={vloop_audit_train['strictly_monotonic_count']}/{vloop_audit_train['total_vloop_rows']} "
          f"mean {vloop_audit_train['mean_turn1_score']}->{vloop_audit_train['mean_final_score']} | "
          f"eval turn1_rej={vloop_audit_eval['turn1_rejected']}/{vloop_audit_eval['total_vloop_rows']} "
          f"mono={vloop_audit_eval['strictly_monotonic_count']}/{vloop_audit_eval['total_vloop_rows']} "
          f"mean {vloop_audit_eval['mean_turn1_score']}->{vloop_audit_eval['mean_final_score']}")
    if dry_run is not None:
        print(f"TmlV0Renderer dry-run: all_ok={dry_run['all_ok']} | "
              f"train_max_tok={dry_run['splits']['train']['max_tokens']} | "
              f"eval_max_tok={dry_run['splits']['eval']['max_tokens']} | "
              f"overall_max={dry_run['overall_max_tokens']} (<= {args.max_ctx})")

    ok = (
        train_stats["passed"] == train_stats["total"]
        and eval_stats["passed"] == eval_stats["total"]
        and train_stats["missing_images"] == 0
        and eval_stats["missing_images"] == 0
        and train_stats["missing_thinking_turns"] == 0
        and eval_stats["missing_thinking_turns"] == 0
        and audit["repo_disjointness"]["clean"]
        and audit["vloop_convergence_audit"]["all_turn1_rejected"]
        and audit["vloop_convergence_audit"]["all_positive_lift"]
        and audit["vloop_convergence_audit"]["all_strictly_monotonic"]
        and (dry_run is None or dry_run["all_ok"])
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
