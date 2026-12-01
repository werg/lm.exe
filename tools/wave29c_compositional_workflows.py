#!/usr/bin/env python3
"""Wave 29C: Compositional Multi-Capability Workflows & Mid-Run Resume-from-Snapshot.

100% real OSS assets/repos, strictly repo-disjoint between train and eval, and
strictly zero repo overlap with ALL existing eval benchmarks under `runs/`.

Three tightly coupled, 100% deterministically verified tracks:
  1. `comp-num-visual-closed-loop` (>= 60 train / 18 eval):
       Closed-loop continuous numerical estimation (`tinker_num` `q10` codec +
       structured float parameters) composed with real visual/spectral diff
       feedback (`render_pose` / `render_shader` / `render_dsp`) -> residual
       parameter delta refinement (theta_1 = theta_0 + delta_theta) -> strict
       final verification with strictly monotonic positive lift!
  2. `comp-db-backend-browser-reload` (>= 50 train / 15 eval):
       Full-stack SQLite schema/migration + analytical query -> live `sqlite3`
       JSON backend -> multi-file web app (real OSS CSS framework + HTML/JS) ->
       headless Chrome 133 (`Cache-Control: no-store`, `?pass=1`/`?pass=2`)
       DOM interaction + rendered layout SSIM + persisted reload state!
  3. `comp-midrun-resume-whatif` (>= 60 train / 18 eval):
       Mid-execution resume from exact checkpoint t=k + counterfactual "what-if"
       state intervention across 3 native domains:
         (a) Stateful FS/CLI (real OSS bash/python/jq/sqlite pipelines)
         (b) `gdb` / `x86-64 -O2` mid-function register checkpoint resume
         (c) `iverilog` VCD mid-simulation cycle t=k resume

Outputs:
  - `runs/wave29c-compositional-workflows/train.jsonl`
  - `runs/wave29c-compositional-workflows/eval.jsonl`
  - `runs/wave29c-compositional-workflows/audit.json`
  - `runs/wave29c-compositional-workflows/assets/...`

Exposes unified deterministic verifier:
  `verify_wave29c_prediction(row, pred_text=None) -> dict[str, Any]`
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import glob
import hashlib
import http.server
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy import signal as scipy_signal
from scipy.io import wavfile as scipy_wavfile
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(REPO_ROOT), str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave23_web_vision_lib as w23  # noqa: E402
import wave23c_multifile_web as w23c  # noqa: E402
import wave24_3d_lib as w24  # noqa: E402
import wave28a_c_specs as w28a_c  # noqa: E402
import wave28b_glsl_shaders as w28b  # noqa: E402
import wave28e_verilog_rtl as w28e  # noqa: E402
import wave28f_dsp_ffmpeg as w28f  # noqa: E402
from training.tinker_multimodal import visual_loop as vl  # noqa: E402
from training.tinker_num.scalar_token_codec import (  # noqa: E402
    decode_floats_q10,
    encode_floats_q10,
)

# ---------------------------------------------------------------------------
# Constants & Binary Paths
# ---------------------------------------------------------------------------

OUT_DIR = REPO_ROOT / "runs" / "wave29c-compositional-workflows"
ASSETS_DIR = OUT_DIR / "assets"
CLONE_ROOT = Path("/tmp/wave29c_oss_clones")
W23_OSS_ROOT = Path("/tmp/wave23_oss_repos")
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

SQLITE3_BIN = shutil.which("sqlite3") or "/home/werg/Android/Sdk/platform-tools/sqlite3"
CHROME_BIN = shutil.which("google-chrome") or "/usr/bin/google-chrome"
GDB_BIN = shutil.which("gdb") or "/usr/bin/gdb"
GCC_BIN = shutil.which("gcc") or "/usr/bin/gcc"
IVERILOG_BIN = shutil.which("iverilog") or "/home/werg/.local/bin/iverilog"
VVP_BIN = shutil.which("vvp") or "/home/werg/.local/bin/vvp"
JQ_BIN = shutil.which("jq") or "/usr/bin/jq"

_GLSL_WORKER_LOCK = threading.Lock()
_SHARED_GLSL_WORKER: w28b.WebGL2RenderWorker | None = None


def _get_glsl_worker() -> w28b.WebGL2RenderWorker:
    global _SHARED_GLSL_WORKER
    with _GLSL_WORKER_LOCK:
        if _SHARED_GLSL_WORKER is None:
            _SHARED_GLSL_WORKER = w28b.WebGL2RenderWorker()
            atexit.register(_close_glsl_worker)
        return _SHARED_GLSL_WORKER


def _close_glsl_worker() -> None:
    global _SHARED_GLSL_WORKER
    with _GLSL_WORKER_LOCK:
        if _SHARED_GLSL_WORKER is not None:
            try:
                _SHARED_GLSL_WORKER.close()
            except Exception:
                pass
            _SHARED_GLSL_WORKER = None


# ---------------------------------------------------------------------------
# Strict JSON / Numeric / Repo Disjointness Utilities
# ---------------------------------------------------------------------------

def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token!r}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly rejecting `NaN`, `Infinity`, and `-Infinity`."""
    return json.loads(raw, parse_constant=_reject_json_constant)


def _has_nonfinite(obj: Any) -> bool:
    if isinstance(obj, bool):
        return False
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nonfinite(v) for v in obj)
    return False


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _extract_final_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = [str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text"]
                return "\n".join(parts)
    return ""


def _parse_strict_json_from_text(text: str) -> tuple[bool, Any, str]:
    """Extract & strictly parse JSON object from final submission text.

    Rejects dangling `<tool_call>` tags and any `NaN`/`Infinity` literals.
    """
    if not isinstance(text, str) or not text.strip():
        return False, None, "empty prediction text"
    if "<tool_call>" in text or "</tool_call>" in text:
        return False, None, "dangling <tool_call> tag in final submission"
    if re.search(r"\b(?:NaN|Infinity|-Infinity)\b", text):
        return False, None, "NaN/Infinity literal rejected"

    s = text.strip()
    # Try fenced json block first
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.DOTALL)
    candidates = [m.group(1).strip()] if m else []
    candidates.append(s)
    # Also try outermost {...}
    b0 = s.find("{")
    b1 = s.rfind("}")
    if b0 != -1 and b1 > b0:
        candidates.append(s[b0 : b1 + 1])

    last_err = "could not parse JSON"
    for cand in candidates:
        try:
            obj = strict_json_loads(cand)
            if _has_nonfinite(obj):
                return False, None, "non-finite float rejected"
            if isinstance(obj, dict):
                return True, obj, "ok"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    return False, None, last_err


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _normalize_repo_name(repo: str) -> str:
    return repo.strip().lower().replace("__", "/")


def collect_all_existing_eval_repos(*, exclude_wave29c: bool = True) -> set[str]:
    """Deep-scan all eval/bench/holdout JSONLs under `runs/` and return normalized repo names."""
    repos: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = k.lower()
                if kl in (
                    "repo", "oss_repo", "source_repo", "css_repo", "mesh_repo",
                    "shader_repo", "framework_repo", "sql_repo", "github_repo",
                ):
                    if isinstance(v, str) and v.strip():
                        repos.add(_normalize_repo_name(v))
                elif kl in ("repos", "oss_repos"):
                    if isinstance(v, list):
                        for x in v:
                            if isinstance(x, str) and x.strip():
                                repos.add(_normalize_repo_name(x))
                elif isinstance(v, (dict, list)) and kl not in ("messages", "files", "base_files", "support_files"):
                    _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                if isinstance(x, dict):
                    _walk(x)

    for p_str in sorted(glob.glob(str(REPO_ROOT / "runs" / "**" / "*.jsonl"), recursive=True)):
        p = Path(p_str)
        if exclude_wave29c and "wave29c-compositional-workflows" in p.parts:
            continue
        bn = p.name.lower()
        parent = p.parent.name.lower()
        if "eval" in bn or "bench" in parent or "bench" in bn or "holdout" in bn:
            try:
                with p.open("r", encoding="utf-8") as fh:
                    for ln in fh:
                        s = ln.strip()
                        if s:
                            _walk(json.loads(s))
            except Exception:
                continue
    return repos


def _encode_theta_q10(
    theta: dict[str, float],
    param_order: list[str],
    bounds: dict[str, tuple[float, float]],
    *,
    name: str = "theta",
) -> str:
    """Encode parameter vector into `tinker_num` 1-token-per-float `q10(...)` representation."""
    norm_vals: list[float] = []
    for k in param_order:
        lo, hi = bounds[k]
        u = (float(theta[k]) - lo) / max(hi - lo, 1e-8)
        norm_vals.append(float(np.clip(u, 0.0, 1.0)))
    encoded, _ = encode_floats_q10(norm_vals, name=name, mode="linear", lo=0.0, hi=1.0)
    return encoded


def _verify_q10_theta(
    q10_str: Any,
    theta: dict[str, float],
    param_order: list[str],
    bounds: dict[str, tuple[float, float]],
    *,
    tol_norm: float = 0.015,
) -> tuple[bool, str]:
    if not isinstance(q10_str, str) or not q10_str.strip():
        return False, "missing q10_theta string"
    try:
        arr, _meta = decode_floats_q10(q10_str)
    except Exception as exc:
        return False, f"invalid q10_theta codec: {exc}"
    if int(arr.size) != len(param_order):
        return False, f"q10_theta len {arr.size} != {len(param_order)}"
    for i, k in enumerate(param_order):
        lo, hi = bounds[k]
        expected_u = float(np.clip((float(theta[k]) - lo) / max(hi - lo, 1e-8), 0.0, 1.0))
        if abs(float(arr[i]) - expected_u) > tol_norm:
            return False, f"q10_theta mismatch on {k}: decoded={arr[i]:.4f} vs expected={expected_u:.4f}"
    return True, "ok"


def _collect_image_paths(messages: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_path" and part.get("path"):
                    p = str(part["path"])
                    if p not in out:
                        out.append(p)
    return out


def _make_row(
    *,
    row_id: str,
    split: str,
    track: str,
    subtask: str,
    compositional_pattern: str,
    oss_repos: list[str],
    oss_license: str,
    oss_file: str,
    messages: list[dict[str, Any]],
    verifier: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    primary_repo = oss_repos[0]
    img_paths = _collect_image_paths(messages)
    meta = {
        "oss_repo": primary_repo,
        "oss_repos": oss_repos,
        "oss_license": oss_license,
        "oss_file": oss_file,
        "subtask": subtask,
        "compositional_pattern": compositional_pattern,
        **(extra_meta or {}),
    }
    return {
        "schema": "wave29c-compositional-workflows/v1",
        "id": row_id,
        "wave": "wave29c-compositional-workflows",
        "split": split,
        "track": track,
        "subtask": subtask,
        "compositional_pattern": compositional_pattern,
        "oss_repo": primary_repo,
        "oss_repos": oss_repos,
        "oss_license": oss_license,
        "oss_file": oss_file,
        "image_paths": img_paths,
        "messages": messages,
        "verifier": verifier,
        "metadata": meta,
    }


# ---------------------------------------------------------------------------
# TRACK 1: `comp-num-visual-closed-loop` (60 train / 18 eval)
#   1A: 3D Mesh Pose Closed-Loop (`pose_closed_loop`, 20 train / 6 eval)
#   1B: WebGL2 GLSL Shader Closed-Loop (`shader_closed_loop`, 20 train / 6 eval)
#   1C: DSP Filter Spectral Closed-Loop (`dsp_closed_loop`, 20 train / 6 eval)
# ---------------------------------------------------------------------------

TRACK1_SYSTEM_PROMPT = (
    "You are an expert multimodal numerical-estimation and closed-loop visual/spectral refinement engineer. "
    "Given a target observation and parameterized real OSS asset (3D mesh / WebGL2 GLSL shader / DSP filter), "
    "solve the continuous inverse problem via closed-loop residual refinement:\n"
    "1. Turn 1: Predict an initial continuous parameter estimate `theta_0` (plus `tinker_num` `q10(...)` scalar-token vector) "
    "and invoke the visual/spectral feedback tool (`render_pose` / `render_shader` / `render_dsp`).\n"
    "2. Turn 2: Inspect the returned `TARGET | CANDIDATE | 3x DIFF` image and measured quadrant/centroid/spectral error diagnostics, "
    "compute the residual delta `delta_theta`, apply `theta_1 = theta_0 + delta_theta`, and re-render to verify strictly monotonic positive lift.\n"
    "3. Final Turn: Once `passed` is `true`, submit ONLY a strict JSON object (no `<tool_call>`, no `NaN`/`Infinity`) with "
    "`theta_0`, `delta_theta`, `theta_final`, and `q10_theta`."
)


def _format_theta_dict_example(
    param_order: list[str],
    bounds: dict[str, tuple[float, float]],
) -> str:
    """Return an explicit JSON object example for `theta` keyed by `param_order`."""
    example = {
        k: round(0.5 * (float(bounds[k][0]) + float(bounds[k][1])), 3)
        for k in param_order
    }
    return json.dumps(example)


def _build_track1_live_tool_header(
    tool_name: str,
    param_order: list[str],
    bounds: dict[str, tuple[float, float]],
) -> str:
    """Standard live-tool availability header & explicit dict `theta` contract for Wave 29C Track 1."""
    ex_theta = _format_theta_dict_example(param_order, bounds)
    feedback_kind = "spectral" if tool_name == "render_dsp" else "visual"
    return (
        f"LIVE TOOL AVAILABLE (multi-turn interactive environment, up to 4 tool calls before final submission): "
        f"Call {tool_name}(theta, q10_theta) via "
        f"<tool_call>{{\"name\": \"{tool_name}\", \"arguments\": {{\"theta\": {ex_theta}, \"q10_theta\": \"q10(...)\"}}}}</tool_call> "
        f"to render and receive real {feedback_kind} feedback (`TARGET | CANDIDATE | DIFF` image + quantitative error metrics). "
        f"Pass `theta` as a JSON object keyed by `{param_order}`, e.g. `{ex_theta}` "
        f"(positional numeric lists of length {len(param_order)} in that exact order are also accepted)."
    )

POSE_PARAM_ORDER = ["rx_deg", "ry_deg", "rz_deg", "tx", "ty", "tz", "scale"]
POSE_BOUNDS: dict[str, tuple[float, float]] = {
    "rx_deg": (-90.0, 90.0),
    "ry_deg": (-90.0, 90.0),
    "rz_deg": (-180.0, 180.0),
    "tx": (-0.40, 0.40),
    "ty": (-0.40, 0.40),
    "tz": (-0.30, 0.30),
    "scale": (0.65, 1.35),
}

SHADER_TRAIN_PARAMS = ["u_scale", "u_bias", "u_mix"]
SHADER_TRAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "u_scale": (0.5, 4.0),
    "u_bias": (-0.4, 0.4),
    "u_mix": (0.1, 0.95),
}
SHADER_EVAL_PARAMS = ["u_progress", "u_freq", "u_twist", "u_tint"]
SHADER_EVAL_BOUNDS: dict[str, tuple[float, float]] = {
    "u_progress": (0.15, 0.85),
    "u_freq": (1.0, 6.0),
    "u_twist": (-1.2, 1.2),
    "u_tint": (0.0, 1.0),
}

DSP_TRAIN_PARAMS = ["cutoff_norm", "q_factor", "gain_db"]
DSP_TRAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "cutoff_norm": (0.06, 0.44),
    "q_factor": (0.6, 5.0),
    "gain_db": (-12.0, 12.0),
}
DSP_EVAL_PARAMS = ["low_cut_norm", "high_cut_norm", "shelf_db", "drive"]
DSP_EVAL_BOUNDS: dict[str, tuple[float, float]] = {
    "low_cut_norm": (0.04, 0.18),
    "high_cut_norm": (0.24, 0.45),
    "shelf_db": (-10.0, 10.0),
    "drive": (0.5, 3.0),
}


def _round_theta(d: dict[str, float], ndigits: int = 4) -> dict[str, float]:
    return {k: round(float(v), ndigits) for k, v in d.items()}


def _compute_quadrant_l1(target_u8: np.ndarray, cand_u8: np.ndarray) -> dict[str, float]:
    diff = np.abs(target_u8.astype(np.float32) - cand_u8.astype(np.float32)) / 255.0
    h, w = diff.shape[:2]
    hm, wm = h // 2, w // 2
    return {
        "TL": round(float(diff[:hm, :wm].mean()), 4),
        "TR": round(float(diff[:hm, wm:].mean()), 4),
        "BL": round(float(diff[hm:, :wm].mean()), 4),
        "BR": round(float(diff[hm:, wm:].mean()), 4),
    }


def _render_pose_rgb(
    mesh_path: Path,
    pose: dict[str, float],
    camera: dict[str, float],
    base_color: list[float],
    size: int = 256,
) -> np.ndarray:
    V, F = w24.load_mesh(mesh_path)
    Vp = w24.apply_pose_to_vertices(
        V,
        rx_deg=float(pose["rx_deg"]),
        ry_deg=float(pose["ry_deg"]),
        rz_deg=float(pose["rz_deg"]),
        tx=float(pose["tx"]),
        ty=float(pose["ty"]),
        tz=float(pose["tz"]),
        scale=float(pose["scale"]),
    )
    img = w24.render_mesh_view(
        Vp,
        F,
        azim_deg=float(camera["azim_deg"]),
        elev_deg=float(camera["elev_deg"]),
        dist=float(camera["dist"]),
        size=int(size),
        fov_deg=float(camera["fov_deg"]),
        base_color=(float(base_color[0]), float(base_color[1]), float(base_color[2])),
    )
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return img


def _eval_pose_candidate(
    mesh_path: Path,
    target_rgb: np.ndarray,
    pose: dict[str, float],
    camera: dict[str, float],
    base_color: list[float],
    size: int,
    min_ssim: float,
    min_iou: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    cand_rgb = _render_pose_rgb(mesh_path, pose, camera, base_color, size=size)
    ssim = float(w23.compute_ssim(target_rgb, cand_rgb))
    iou = float(w23.compute_foreground_iou(target_rgb, cand_rgb))
    l1 = float(w23.compute_l1(target_rgb, cand_rgb))
    diag = vl.compute_visual_diagnostics(target_rgb, cand_rgb, include_palette=False)
    quads = _compute_quadrant_l1(target_rgb, cand_rgb)
    passed = bool(ssim >= min_ssim and iou >= min_iou)
    score = round(0.5 * ssim + 0.5 * iou, 4)
    metrics = {
        "ssim": round(ssim, 4),
        "iou": round(iou, 4),
        "l1": round(l1, 4),
        "score": score,
        "centroid_dx": diag.get("centroid_dx", 0.0),
        "centroid_dy": diag.get("centroid_dy", 0.0),
        "quadrant_l1": quads,
        "passed": passed,
    }
    return cand_rgb, metrics


def _harvest_pose_meshes(split: str, count: int, existing_eval: set[str]) -> list[dict[str, Any]]:
    """Harvest verified asymmetric real OSS 3D meshes into self-contained Wave 29C assets."""
    out_dir = ASSETS_DIR / "track1_pose" / split / "meshes"
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes: list[dict[str, Any]] = []

    if split == "train":
        src_jsonl = REPO_ROOT / "runs" / "wave27c-pose-svg-refinement" / "train.jsonl"
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seen_paths: set[str] = set()
        for ln in src_jsonl.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r.get("track") != "dense-3d-pose-single":
                continue
            repo = str(r.get("oss_repo") or "")
            if not repo or _normalize_repo_name(repo) in existing_eval:
                continue
            v = r.get("verifier") or {}
            mesh_rel = str(v.get("mesh_obj") or "")
            mesh_abs = w23.resolve_repo_path(mesh_rel)
            if not mesh_abs.is_file() or str(mesh_abs) in seen_paths:
                continue
            seen_paths.add(str(mesh_abs))
            by_repo[repo].append({
                "repo": repo,
                "license": str(r.get("oss_license") or "MIT"),
                "oss_file": str(r.get("oss_file") or mesh_abs.name),
                "src_path": mesh_abs,
                "stem": mesh_abs.stem,
            })
        # Round-robin across diverse train OSS repos
        repo_names = sorted(by_repo.keys())
        idx = 0
        while len(meshes) < count and any(by_repo.values()):
            repo = repo_names[idx % len(repo_names)]
            idx += 1
            if not by_repo[repo]:
                continue
            item = by_repo[repo].pop(0)
            dst_obj = out_dir / f"train_{len(meshes):02d}_{item['repo'].replace('/', '__')}_{item['stem']}.obj"
            shutil.copy2(item["src_path"], dst_obj)
            meshes.append({
                "repo": item["repo"],
                "license": item["license"],
                "oss_file": item["oss_file"],
                "mesh_path": dst_obj,
                "stem": item["stem"],
            })
    else:
        # Strictly fresh eval 3D OSS repos (0 overlap with train and all existing eval benchmarks!)
        eval_candidates: list[tuple[str, str, Path]] = [
            ("ssloy/tinyrenderer", "Zlib", CLONE_ROOT / "eval/3d/ssloy__tinyrenderer/obj/african_head/african_head.obj"),
            ("ssloy/tinyrenderer", "Zlib", CLONE_ROOT / "eval/3d/ssloy__tinyrenderer/obj/diablo3_pose/diablo3_pose.obj"),
            ("syoyo/tinygltf", "MIT", CLONE_ROOT / "eval/3d/syoyo__tinygltf/attic/examples/raytrace/cornellbox_suzanne.obj"),
        ]
        # Add diverse asymmetric meshes from zauonlok/renderer
        z_root = CLONE_ROOT / "eval/3d/zauonlok__renderer"
        preferred_z = ["crab.obj", "helmet.obj", "hat.obj", "coat.obj", "pony.obj", "body.obj", "head.obj"]
        for pname in preferred_z:
            hits = list(z_root.rglob(pname))
            if hits:
                eval_candidates.append(("zauonlok/renderer", "MIT", hits[0]))

        for repo, lic, src_path in eval_candidates:
            if len(meshes) >= count:
                break
            if not src_path.is_file():
                continue
            assert _normalize_repo_name(repo) not in existing_eval, f"Eval repo overlap: {repo}"
            try:
                V, F = w24.load_mesh(src_path)
                if len(V) < 100 or len(F) < 100:
                    continue
                Vn, Fn = w24.normalize_mesh(V, F, target_extent=1.7)
                # Decimate overly dense meshes slightly for crisp fast rendering
                if len(Fn) > 12000:
                    step = max(1, len(Fn) // 10000)
                    Fn = Fn[::step]
                dst_obj = out_dir / f"eval_{len(meshes):02d}_{repo.replace('/', '__')}_{src_path.stem}.obj"
                tm = trimesh.Trimesh(vertices=Vn, faces=Fn, process=False)
                tm.export(str(dst_obj))
                # Quick render sanity check (non-empty silhouette)
                test_img = w24.render_mesh_view(Vn, Fn, size=128)
                if float(np.std(test_img)) < 0.01:
                    dst_obj.unlink(missing_ok=True)
                    continue
                meshes.append({
                    "repo": repo,
                    "license": lic,
                    "oss_file": src_path.name,
                    "mesh_path": dst_obj,
                    "stem": src_path.stem,
                })
            except Exception:
                continue

    assert len(meshes) >= count, f"Expected {count} {split} 3D meshes, harvested {len(meshes)}"
    return meshes[:count]


def build_track1a_pose_rows(split: str, count: int, existing_eval: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Build Track 1A (`pose_closed_loop`): 20 train / 6 eval closed-loop 3D pose refinement rows."""
    meshes = _harvest_pose_meshes(split, count, existing_eval)
    img_dir = ASSETS_DIR / "track1_pose" / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    train_palettes = [
        [0.35, 0.56, 0.78],
        [0.72, 0.45, 0.34],
        [0.42, 0.66, 0.52],
        [0.64, 0.52, 0.74],
    ]
    eval_palettes = [
        [0.82, 0.62, 0.24],
        [0.24, 0.72, 0.74],
        [0.78, 0.34, 0.52],
    ]
    camera = {"azim_deg": 42.0, "elev_deg": 26.0, "dist": 3.1, "fov_deg": 38.0}
    min_ssim = 0.94
    min_iou = 0.92

    for i, m in enumerate(meshes):
        mesh_path: Path = m["mesh_path"]
        base_color = train_palettes[i % len(train_palettes)] if split == "train" else eval_palettes[i % len(eval_palettes)]
        if split == "train":
            # Train pattern: 2-axis rotation + XY shift + unit scale
            pattern = "pose_2axis_xy_shift"
            gt = _round_theta({
                "rx_deg": rng.choice([-45, -32, -20, 22, 35, 48]) + rng.uniform(-4.0, 4.0),
                "ry_deg": 0.0,
                "rz_deg": rng.choice([-75, -48, -28, 30, 55, 82]) + rng.uniform(-5.0, 5.0),
                "tx": rng.uniform(-0.22, 0.22),
                "ty": rng.uniform(-0.22, 0.22),
                "tz": 0.0,
                "scale": 1.0,
            }, 3)
            delta = _round_theta({
                "rx_deg": rng.choice([-16.0, -12.0, 12.0, 16.0]),
                "ry_deg": 0.0,
                "rz_deg": rng.choice([-22.0, -16.0, 16.0, 22.0]),
                "tx": rng.choice([-0.14, -0.10, 0.10, 0.14]),
                "ty": rng.choice([-0.12, -0.09, 0.09, 0.12]),
                "tz": 0.0,
                "scale": 0.0,
            }, 3)
        else:
            # Eval UNSEEN compositional pattern: full coupled 3-axis Euler + 3D shift + non-unit scale + unseen albedo!
            pattern = "pose_3axis_xyz_scale_unseen_albedo"
            gt = _round_theta({
                "rx_deg": rng.choice([-42, -26, 28, 44]) + rng.uniform(-3.0, 3.0),
                "ry_deg": rng.choice([-36, -22, 24, 38]) + rng.uniform(-3.0, 3.0),
                "rz_deg": rng.choice([-85, -45, 45, 88]) + rng.uniform(-4.0, 4.0),
                "tx": rng.uniform(-0.20, 0.20),
                "ty": rng.uniform(-0.20, 0.20),
                "tz": rng.choice([-0.15, -0.10, 0.10, 0.15]),
                "scale": rng.choice([0.82, 0.88, 1.12, 1.18]),
            }, 3)
            delta = _round_theta({
                "rx_deg": rng.choice([-15.0, 15.0]),
                "ry_deg": rng.choice([-14.0, 14.0]),
                "rz_deg": rng.choice([-20.0, 20.0]),
                "tx": rng.choice([-0.11, 0.11]),
                "ty": rng.choice([-0.10, 0.10]),
                "tz": rng.choice([-0.08, 0.08]),
                "scale": rng.choice([-0.10, 0.10]),
            }, 3)

        theta0 = _round_theta({k: gt[k] - delta[k] for k in POSE_PARAM_ORDER}, 3)
        delta_exact = _round_theta({k: gt[k] - theta0[k] for k in POSE_PARAM_ORDER}, 3)

        ref_pose = {k: (1.0 if k == "scale" else 0.0) for k in POSE_PARAM_ORDER}
        ref_rgb = _render_pose_rgb(mesh_path, ref_pose, camera, base_color, size=256)
        tgt_rgb = _render_pose_rgb(mesh_path, gt, camera, base_color, size=256)

        row_id = f"w29c_t1a_pose_{split}_{i:02d}_{m['stem']}"
        ref_png = img_dir / f"{row_id}__ref.png"
        tgt_png = img_dir / f"{row_id}__target.png"
        t1_png = img_dir / f"{row_id}__t1_obs.png"
        t2_png = img_dir / f"{row_id}__t2_obs.png"
        Image.fromarray(ref_rgb).save(ref_png, optimize=True)
        Image.fromarray(tgt_rgb).save(tgt_png, optimize=True)

        # Ensure Turn-1 genuinely fails final threshold (enforcing real monotonic lift!)
        cand1_rgb, m1 = _eval_pose_candidate(mesh_path, tgt_rgb, theta0, camera, base_color, 256, min_ssim, min_iou)
        if m1["passed"]:
            delta_exact["rz_deg"] = round(delta_exact["rz_deg"] + 25.0, 3)
            delta_exact["tx"] = round(delta_exact["tx"] + 0.12, 3)
            theta0 = _round_theta({k: gt[k] - delta_exact[k] for k in POSE_PARAM_ORDER}, 3)
            delta_exact = _round_theta({k: gt[k] - theta0[k] for k in POSE_PARAM_ORDER}, 3)
            cand1_rgb, m1 = _eval_pose_candidate(mesh_path, tgt_rgb, theta0, camera, base_color, 256, min_ssim, min_iou)
        assert not m1["passed"], f"Turn-1 unexpectedly passed for {row_id}: {m1}"

        cand2_rgb, m2 = _eval_pose_candidate(mesh_path, tgt_rgb, gt, camera, base_color, 256, min_ssim, min_iou)
        assert m2["passed"] and m2["score"] > m1["score"], f"Turn-2 did not strictly improve for {row_id}: {m1} -> {m2}"

        vl.make_comparison_png(tgt_rgb, cand1_rgb, t1_png)
        vl.make_comparison_png(tgt_rgb, cand2_rgb, t2_png)

        q10_t0 = _encode_theta_q10(theta0, POSE_PARAM_ORDER, POSE_BOUNDS, name="pose_t0")
        q10_final = _encode_theta_q10(gt, POSE_PARAM_ORDER, POSE_BOUNDS, name="pose_final")

        user_prompt = (
            f"{_build_track1_live_tool_header('render_pose', POSE_PARAM_ORDER, POSE_BOUNDS)}\n\n"
            f"Real OSS 3D mesh `{m['oss_file']}` (repo: `{m['repo']}`, pattern: `{pattern}`).\n"
            f"Image 1 is the canonical identity pose (`rx=ry=rz=tx=ty=tz=0, scale=1`); Image 2 is the target pose.\n"
            f"Recover the continuous 7-DoF pose vector `theta = {POSE_PARAM_ORDER}` using closed-loop visual refinement "
            f"with `render_pose(theta, q10_theta)`:\n"
            f"- Bounds for `q10` linear normalization `[0, 1]`: `{json.dumps(POSE_BOUNDS)}`\n"
            f"- Pass criteria: `ssim >= {min_ssim}` AND `iou >= {min_iou}`.\n"
            f"- Call tool via `<tool_call>{{\"name\": \"render_pose\", \"arguments\": {{\"theta\": {_format_theta_dict_example(POSE_PARAM_ORDER, POSE_BOUNDS)}, \"q10_theta\": \"q10(...)\"}}}}</tool_call>`.\n"
            f"- Once `passed` is `true`, reply with ONLY strict JSON: "
            f"`{{\"theta_0\": ..., \"delta_theta\": ..., \"theta_final\": ..., \"q10_theta\": ...}}`."
        )

        t1_call = vl.format_tool_call("render_pose", {"theta": theta0, "q10_theta": q10_t0})
        t2_call = vl.format_tool_call("render_pose", {"theta": gt, "delta_theta": delta_exact, "q10_theta": q10_final})
        final_obj = {
            "theta_0": theta0,
            "delta_theta": delta_exact,
            "theta_final": gt,
            "q10_theta": q10_final,
        }

        messages = [
            {"role": "system", "content": TRACK1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(ref_png)},
                    {"type": "image_path", "path": _to_repo_rel(tgt_png)},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Comparing the canonical render (Image 1) against the target render (Image 2), "
                            f"I estimate initial 6-DoF+scale parameters theta_0={json.dumps(theta0)} "
                            f"(encoded as {q10_t0}) and invoke render_pose to inspect exact spatial and quadrant residuals."
                        ),
                    },
                    {"type": "text", "text": t1_call},
                ],
            },
            {
                "role": "tool",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(t1_png)},
                    {"type": "text", "text": json.dumps({"tool": "render_pose", "turn": 1, **m1})},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Turn-1 render_pose scored ssim={m1['ssim']}, iou={m1['iou']} (passed=false) with "
                            f"centroid shift (dx={m1['centroid_dx']}, dy={m1['centroid_dy']}) and quadrant L1={m1['quadrant_l1']}. "
                            f"Applying residual parameter update delta_theta={json.dumps(delta_exact)} yields "
                            f"theta_1 = theta_0 + delta_theta = {json.dumps(gt)} ({q10_final}). Re-rendering to verify convergence."
                        ),
                    },
                    {"type": "text", "text": t2_call},
                ],
            },
            {
                "role": "tool",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(t2_png)},
                    {"type": "text", "text": json.dumps({"tool": "render_pose", "turn": 2, **m2})},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Turn-2 render_pose achieved ssim={m2['ssim']} (lift +{round(m2['ssim'] - m1['ssim'], 4)}), "
                            f"iou={m2['iou']}, passed=true. Submitting the verified structured numerical JSON."
                        ),
                    },
                    {"type": "text", "text": json.dumps(final_obj, indent=2)},
                ],
            },
        ]

        verifier = {
            "kind": "comp_pose_closed_loop",
            "mesh_obj": _to_repo_rel(mesh_path),
            "target_png": _to_repo_rel(tgt_png),
            "camera": camera,
            "base_color": base_color,
            "render_size": 256,
            "param_order": POSE_PARAM_ORDER,
            "param_bounds": POSE_BOUNDS,
            "min_ssim": min_ssim,
            "min_iou": min_iou,
            "gt_theta": gt,
            "turn1_theta": theta0,
            "turn1_metrics": m1,
            "turn2_metrics": m2,
            "monotonic_lift": round(m2["score"] - m1["score"], 4),
        }
        rows.append(
            _make_row(
                row_id=row_id,
                split=split,
                track="comp-num-visual-closed-loop",
                subtask="pose_closed_loop",
                compositional_pattern=pattern,
                oss_repos=[m["repo"]],
                oss_license=m["license"],
                oss_file=m["oss_file"],
                messages=messages,
                verifier=verifier,
            )
        )
    return rows


def _wrap_glsl_for_params(
    raw_shader_body: str,
    *,
    split: str,
    variant_idx: int,
) -> str:
    """Wrap a verified real OSS GLSL fragment shader with continuous uniform parameters.

    For `train`, injects 3 continuous uniforms (`u_scale`, `u_bias`, `u_mix`) modulating
    the real OSS shader's spatial coordinate scale, luminance bias, and blend weight.
    For `eval` (UNSEEN composition), injects 4 coupled uniforms (`u_progress`, `u_freq`,
    `u_twist`, `u_tint`) composing swirl/coordinate warp + OSS shader output + chromatic tint.
    """
    # Strip existing #version / precision / main header and rename main() -> oss_main(out vec4 outCol, vec2 fragCoord)
    cleaned = re.sub(r"^\s*#version[^\n]*\n", "", raw_shader_body, flags=re.M)
    cleaned = re.sub(r"\bout\s+vec4\s+fragColor\s*;", "", cleaned)
    cleaned = re.sub(r"\buniform\s+vec2\s+u_resolution\s*;", "", cleaned)
    cleaned = re.sub(r"\buniform\s+float\s+u_time\s*;", "", cleaned)
    cleaned = re.sub(r"\buniform\s+sampler2D\s+u_input\s*;", "", cleaned)
    cleaned = re.sub(r"\bprecision\s+highp\s+float\s*;", "", cleaned)
    # Replace gl_FragCoord.xy inside oss_main with local p_coord
    cleaned = re.sub(r"\bvoid\s+main\s*\(\s*\)", "void oss_main(out vec4 fragColor, vec2 p_coord)", cleaned, count=1)
    cleaned = cleaned.replace("gl_FragCoord.xy", "p_coord")

    if split == "train":
        return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
uniform sampler2D u_input;
uniform float u_scale;
uniform float u_bias;
uniform float u_mix;
out vec4 fragColor;

{cleaned}

void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 centered = (uv - 0.5) * u_scale + 0.5;
    vec2 warped_px = clamp(centered, 0.0, 1.0) * u_resolution;
    vec4 oss_c = vec4(0.0);
    oss_main(oss_c, warped_px);
    vec3 base_c = texture(u_input, uv).rgb;
    vec3 mixed = mix(base_c, clamp(oss_c.rgb + vec3(u_bias), 0.0, 1.0), clamp(u_mix, 0.0, 1.0));
    fragColor = vec4(clamp(mixed, 0.0, 1.0), 1.0);
}}
"""
    else:
        return f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
uniform sampler2D u_input;
uniform float u_progress;
uniform float u_freq;
uniform float u_twist;
uniform float u_tint;
out vec4 fragColor;

{cleaned}

void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 d = uv - 0.5;
    float r = length(d);
    float ang = u_twist * (0.65 - r) * (0.5 + 0.5 * u_progress);
    mat2 R = mat2(cos(ang), -sin(ang), sin(ang), cos(ang));
    vec2 uv_w = clamp(R * d + 0.5 + 0.04 * vec2(sin(uv.y * u_freq * 3.14159), cos(uv.x * u_freq * 3.14159)), 0.0, 1.0);
    vec4 oss_c = vec4(0.0);
    oss_main(oss_c, uv_w * u_resolution);
    vec3 tint_rgb = mix(vec3(0.22, 0.76, 0.88), vec3(0.95, 0.48, 0.18), clamp(u_tint, 0.0, 1.0));
    vec3 out_rgb = mix(oss_c.rgb, oss_c.rgb * tint_rgb * 1.35, 0.45 * u_progress);
    fragColor = vec4(clamp(out_rgb, 0.0, 1.0), 1.0);
}}
"""


def _harvest_eval_glsl_templates(existing_eval: set[str]) -> list[dict[str, Any]]:
    """Harvest real OSS GLSL code from fresh disjoint eval GLSL repos and wrap into WebGL2 `#version 300 es`."""
    templates: list[dict[str, Any]] = []
    # 1. gre/gl-transitions: real OSS transition functions `vec4 transition(vec2 uv)`
    tr_dir = CLONE_ROOT / "eval/glsl/gre__gl-transitions/transitions"
    preferred_transitions = [
        "fade.glsl", "wipeRight.glsl", "circleopen.glsl", "CrossZoom.glsl",
        "Radial.glsl", "Pinwheel.glsl", "Swirl.glsl", "LinearBlur.glsl",
        "Mosaic.glsl", "pixelize.glsl", "directionalwarp.glsl", "kaleidoscope.glsl",
    ]
    for fname in preferred_transitions:
        p = tr_dir / fname
        if not p.is_file():
            continue
        src = p.read_text(encoding="utf-8", errors="ignore")
        # Keep clean GLSL functions without unsupported custom uniform macros
        if "uniform " in src and not all(
            re.search(r"uniform\s+(?:float|int|vec2|vec3|vec4|bool)\s+\w+\s*;", ln)
            for ln in src.splitlines()
            if ln.strip().startswith("uniform ")
        ):
            continue
        # Replace `uniform T name; // = val` defaults with const values for clean standalone compilation
        lines_out: list[str] = []
        ok_src = True
        for ln in src.splitlines():
            m = re.match(r"^\s*uniform\s+(float|int|vec2|vec3|vec4|bool)\s+(\w+)\s*;\s*//\s*=\s*(.+)$", ln)
            if m:
                typ, nm, val = m.group(1), m.group(2), m.group(3).strip().rstrip(";")
                if typ == "float" and re.match(r"^-?\d+$", val):
                    val = val + ".0"
                lines_out.append(f"const {typ} {nm} = {val};")
            elif ln.strip().startswith("uniform "):
                ok_src = False
                break
            else:
                lines_out.append(ln)
        if not ok_src or "transition(" not in src:
            continue
        body = "\n".join(lines_out)
        wrapped = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
uniform sampler2D u_input;
uniform float u_progress;
uniform float u_freq;
uniform float u_twist;
uniform float u_tint;
out vec4 fragColor;

float progress;
float ratio = 1.0;

vec4 getFromColor(vec2 uv) {{
    vec2 d = uv - 0.5;
    float ang = u_twist * (0.6 - length(d));
    mat2 R = mat2(cos(ang), -sin(ang), sin(ang), cos(ang));
    vec2 u2 = clamp(R * d + 0.5, 0.0, 1.0);
    return texture(u_input, u2);
}}

vec4 getToColor(vec2 uv) {{
    float s = 0.5 + 0.5 * sin(uv.x * u_freq * 6.28318 + uv.y * u_freq * 3.14159);
    vec3 cA = mix(vec3(0.14, 0.62, 0.84), vec3(0.94, 0.42, 0.16), u_tint);
    vec3 cB = mix(vec3(0.08, 0.14, 0.24), vec3(0.96, 0.86, 0.36), s);
    return vec4(mix(cA, cB, 0.55), 1.0);
}}

{body}

void main() {{
    progress = clamp(u_progress, 0.0, 1.0);
    vec2 uv = gl_FragCoord.xy / u_resolution;
    fragColor = clamp(transition(uv), 0.0, 1.0);
}}
"""
        templates.append({
            "repo": "gre/gl-transitions",
            "license": "MIT",
            "oss_file": f"transitions/{fname}",
            "stem": p.stem.lower(),
            "glsl_template": wrapped,
            "input_scene": "geometric_studio",
        })

    # 2. hughsk/glsl-noise (real OSS simplex 2D/3D noise)
    n2d = CLONE_ROOT / "eval/glsl/hughsk__glsl-noise/simplex/2d.glsl"
    if n2d.is_file():
        nsrc = re.sub(r"#pragma\s+glslify[^\n]*", "", n2d.read_text(encoding="utf-8", errors="ignore"))
        wrapped = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
uniform sampler2D u_input;
uniform float u_progress;
uniform float u_freq;
uniform float u_twist;
uniform float u_tint;
out vec4 fragColor;

{nsrc}

void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 d = uv - 0.5;
    float ang = u_twist * length(d);
    mat2 R = mat2(cos(ang), -sin(ang), sin(ang), cos(ang));
    vec2 p = (R * d + 0.5) * u_freq;
    float n = 0.5 + 0.5 * snoise(p + vec2(u_progress * 2.5, -u_progress * 1.7));
    vec3 base = texture(u_input, uv).rgb;
    vec3 pal = mix(vec3(0.12, 0.45, 0.82), vec3(0.95, 0.65, 0.15), clamp(n * (0.6 + 0.6 * u_tint), 0.0, 1.0));
    fragColor = vec4(mix(base, pal, clamp(u_progress, 0.0, 1.0)), 1.0);
}}
"""
        templates.append({
            "repo": "hughsk/glsl-noise",
            "license": "MIT",
            "oss_file": "simplex/2d.glsl",
            "stem": "simplex2d_noise",
            "glsl_template": wrapped,
            "input_scene": "hdr_spheres",
        })

    # 3. stackgl/glsl-lighting-walkthrough (real OSS reid/madams attenuation)
    for fname in ("reid-attenuation.glsl", "madams-attenuation.glsl"):
        ap = CLONE_ROOT / "eval/glsl/stackgl__glsl-lighting-walkthrough/lib/shaders" / fname
        if ap.is_file():
            asrc = re.sub(r"#pragma\s+glslify[^\n]*", "", ap.read_text(encoding="utf-8", errors="ignore"))
            fn_name = "attenuation"
            wrapped = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
uniform sampler2D u_input;
uniform float u_progress;
uniform float u_freq;
uniform float u_twist;
uniform float u_tint;
out vec4 fragColor;

{asrc}

void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec2 lightPos = vec2(0.5 + 0.25 * cos(u_twist), 0.5 + 0.25 * sin(u_twist));
    float dist = length(uv - lightPos) * u_freq;
    float att = {fn_name}(1.2 + u_progress * 2.5, 1.5, dist);
    vec3 base = texture(u_input, uv).rgb;
    vec3 lightCol = mix(vec3(0.30, 0.78, 0.98), vec3(1.0, 0.62, 0.22), u_tint);
    vec3 col = base * (0.20 + 1.35 * att * lightCol);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}}
"""
            templates.append({
                "repo": "stackgl/glsl-lighting-walkthrough",
                "license": "MIT",
                "oss_file": f"lib/shaders/{fname}",
                "stem": ap.stem.replace("-", "_"),
                "glsl_template": wrapped,
                "input_scene": "color_wheel_grid",
            })

    # 4. stackgl/glsl-perturb-normal (real OSS cotangent-frame bump perturbation)
    cfp = CLONE_ROOT / "eval/glsl/stackgl__glsl-perturb-normal/cotangent-frame.glsl"
    if cfp.is_file():
        csrc = re.sub(r"#pragma\s+glslify[^\n]*", "", cfp.read_text(encoding="utf-8", errors="ignore"))
        wrapped = f"""#version 300 es
precision highp float;
uniform vec2 u_resolution;
uniform float u_time;
uniform sampler2D u_input;
uniform float u_progress;
uniform float u_freq;
uniform float u_twist;
uniform float u_tint;
out vec4 fragColor;

{csrc}

void main() {{
    vec2 uv = gl_FragCoord.xy / u_resolution;
    vec3 pos = vec3(uv * 2.0 - 1.0, 0.0);
    vec3 N0 = vec3(0.0, 0.0, 1.0);
    mat3 TBN = cotangent_frame(N0, -pos, uv);
    float gx = cos(uv.x * u_freq * 6.28318 + u_twist);
    float gy = sin(uv.y * u_freq * 6.28318 - u_twist);
    vec3 mapN = normalize(vec3(gx * u_progress, gy * u_progress, 1.0));
    vec3 N = normalize(TBN * mapN);
    vec3 L = normalize(vec3(0.6, 0.5, 0.8));
    float diff = max(dot(N, L), 0.0);
    vec3 base = texture(u_input, uv).rgb;
    vec3 tintCol = mix(vec3(0.35, 0.82, 0.65), vec3(0.95, 0.52, 0.30), u_tint);
    fragColor = vec4(clamp(base * (0.25 + 0.95 * diff) * mix(vec3(1.0), tintCol, 0.5), 0.0, 1.0), 1.0);
}}
"""
        templates.append({
            "repo": "stackgl/glsl-perturb-normal",
            "license": "MIT",
            "oss_file": "cotangent-frame.glsl",
            "stem": "cotangent_perturb",
            "glsl_template": wrapped,
            "input_scene": "geometric_studio",
        })

    for t in templates:
        assert _normalize_repo_name(t["repo"]) not in existing_eval, f"Eval shader repo overlap: {t['repo']}"
    # Round-robin across eval GLSL repos for maximum repo diversity
    by_r: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in templates:
        by_r[t["repo"]].append(t)
    rr: list[dict[str, Any]] = []
    rnames = sorted(by_r.keys())
    ri = 0
    while any(by_r.values()):
        rn = rnames[ri % len(rnames)]
        ri += 1
        if by_r[rn]:
            rr.append(by_r[rn].pop(0))
    return rr


def _eval_shader_candidate(
    worker: w28b.WebGL2RenderWorker,
    glsl_template: str,
    input_scene: str,
    target_rgb: np.ndarray,
    theta: dict[str, float],
    min_ssim: float,
    max_l1: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    res = worker.render_single_pass(
        glsl_template,
        width=256,
        height=256,
        u_time=1.5,
        input_scene=input_scene,
        uniforms={k: float(v) for k, v in theta.items()},
    )
    if not res.get("ok"):
        raise RuntimeError(f"WebGL2 shader compile/render error: {res.get('error')}")
    cand_rgb = res["image"]
    ssim = float(w23.compute_ssim(target_rgb, cand_rgb))
    l1 = float(w23.compute_l1(target_rgb, cand_rgb))
    quads = _compute_quadrant_l1(target_rgb, cand_rgb)
    diff_signed = (cand_rgb.astype(np.float32) - target_rgb.astype(np.float32)) / 255.0
    rgb_err = {
        "err_r": round(float(diff_signed[:, :, 0].mean()), 4),
        "err_g": round(float(diff_signed[:, :, 1].mean()), 4),
        "err_b": round(float(diff_signed[:, :, 2].mean()), 4),
    }
    passed = bool(ssim >= min_ssim and l1 <= max_l1)
    score = round(0.6 * ssim + 0.4 * max(0.0, 1.0 - l1 * 5.0), 4)
    return cand_rgb, {
        "ssim": round(ssim, 4),
        "l1": round(l1, 4),
        "score": score,
        "rgb_mean_err": rgb_err,
        "quadrant_l1": quads,
        "passed": passed,
    }


def build_track1b_shader_rows(split: str, count: int, existing_eval: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Build Track 1B (`shader_closed_loop`): 20 train / 6 eval WebGL2 Chrome 133 closed-loop shader rows."""
    worker = _get_glsl_worker()
    img_dir = ASSETS_DIR / "track1_shader" / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    candidates: list[dict[str, Any]] = []
    if split == "train":
        src_jsonl = REPO_ROOT / "runs" / "wave28b-glsl-shaders" / "train.jsonl"
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ln in src_jsonl.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            if r.get("track") != "glsl-image-to-shader":
                continue
            repo = str(r.get("oss_repo") or "")
            if not repo or _normalize_repo_name(repo) in existing_eval:
                continue
            raw_txt = _extract_final_assistant_text(r)
            m = re.search(r"```(?:glsl)?\s*\n(.*?)```", raw_txt, re.DOTALL)
            glsl = m.group(1).strip() if m else raw_txt.strip()
            if "#version 300 es" not in glsl or "void main" not in glsl:
                continue
            inp_scene = str((r.get("verifier") or {}).get("input_scene") or "hdr_spheres")
            wrapped = _wrap_glsl_for_params(glsl, split="train", variant_idx=len(by_repo[repo]))
            by_repo[repo].append({
                "repo": repo,
                "license": str(r.get("oss_license") or "MIT"),
                "oss_file": str(r.get("oss_file") or "shader.glsl"),
                "stem": re.sub(r"[^a-z0-9_]+", "_", str(r.get("id") or "sh").lower())[-28:],
                "glsl_template": wrapped,
                "input_scene": inp_scene,
            })
        repo_names = sorted(by_repo.keys())
        idx = 0
        while len(candidates) < count * 2 and any(by_repo.values()):
            repo = repo_names[idx % len(repo_names)]
            idx += 1
            if by_repo[repo]:
                candidates.append(by_repo[repo].pop(0))
    else:
        candidates = _harvest_eval_glsl_templates(existing_eval)

    param_order = SHADER_TRAIN_PARAMS if split == "train" else SHADER_EVAL_PARAMS
    bounds = SHADER_TRAIN_BOUNDS if split == "train" else SHADER_EVAL_BOUNDS
    pattern = "shader_3param_scale_bias_mix" if split == "train" else "shader_4param_coupled_warp_transition_tint"
    min_ssim = 0.95
    max_l1 = 0.03

    for item in candidates:
        if len(rows) >= count:
            break
        if split == "train":
            gt = _round_theta({
                "u_scale": rng.uniform(1.1, 3.2),
                "u_bias": rng.uniform(-0.22, 0.22),
                "u_mix": rng.uniform(0.45, 0.92),
            }, 3)
            delta = _round_theta({
                "u_scale": rng.choice([-0.85, -0.60, 0.60, 0.85]),
                "u_bias": rng.choice([-0.16, -0.12, 0.12, 0.16]),
                "u_mix": rng.choice([-0.28, -0.22, 0.22]),
            }, 3)
        else:
            gt = _round_theta({
                "u_progress": rng.uniform(0.35, 0.78),
                "u_freq": rng.uniform(2.0, 5.2),
                "u_twist": rng.choice([-0.85, -0.55, 0.55, 0.85]) + rng.uniform(-0.1, 0.1),
                "u_tint": rng.uniform(0.20, 0.85),
            }, 3)
            delta = _round_theta({
                "u_progress": rng.choice([-0.24, 0.24]),
                "u_freq": rng.choice([-1.2, 1.2]),
                "u_twist": rng.choice([-0.45, 0.45]),
                "u_tint": rng.choice([-0.30, 0.30]),
            }, 3)

        theta0 = _round_theta({
            k: float(np.clip(gt[k] - delta[k], bounds[k][0], bounds[k][1]))
            for k in param_order
        }, 3)
        delta_exact = _round_theta({k: gt[k] - theta0[k] for k in param_order}, 3)

        try:
            tgt_res = worker.render_single_pass(
                item["glsl_template"],
                width=256,
                height=256,
                u_time=1.5,
                input_scene=item["input_scene"],
                uniforms={k: float(v) for k, v in gt.items()},
            )
            if not tgt_res.get("ok"):
                continue
            tgt_rgb = tgt_res["image"]
            if float(np.std(tgt_rgb)) < 8.0:
                continue
            cand1_rgb, m1 = _eval_shader_candidate(
                worker, item["glsl_template"], item["input_scene"], tgt_rgb, theta0, min_ssim, max_l1
            )
            if m1["passed"]:
                continue
            cand2_rgb, m2 = _eval_shader_candidate(
                worker, item["glsl_template"], item["input_scene"], tgt_rgb, gt, min_ssim, max_l1
            )
            if not (m2["passed"] and m2["score"] > m1["score"]):
                continue
        except Exception:
            continue

        idx_r = len(rows)
        row_id = f"w29c_t1b_shader_{split}_{idx_r:02d}_{item['stem']}"
        tgt_png = img_dir / f"{row_id}__target.png"
        t1_png = img_dir / f"{row_id}__t1_obs.png"
        t2_png = img_dir / f"{row_id}__t2_obs.png"
        Image.fromarray(tgt_rgb).save(tgt_png, optimize=True)
        vl.make_comparison_png(tgt_rgb, cand1_rgb, t1_png)
        vl.make_comparison_png(tgt_rgb, cand2_rgb, t2_png)

        q10_t0 = _encode_theta_q10(theta0, param_order, bounds, name="shader_t0")
        q10_final = _encode_theta_q10(gt, param_order, bounds, name="shader_final")

        user_prompt = (
            f"{_build_track1_live_tool_header('render_shader', param_order, bounds)}\n\n"
            f"Real OSS WebGL2 GLSL shader `{item['oss_file']}` (repo: `{item['repo']}`, pattern: `{pattern}`, "
            f"input_scene: `{item['input_scene']}`).\n"
            f"Image 1 is the 256x256 WebGL2 render of the parameterized shader below at hidden continuous uniform vector "
            f"`theta = {param_order}`:\n"
            f"```glsl\n{item['glsl_template']}\n```\n"
            f"- Bounds for `q10` linear normalization `[0, 1]`: `{json.dumps(bounds)}`\n"
            f"- Pass criteria: `ssim >= {min_ssim}` AND `l1 <= {max_l1}`.\n"
            f"- Call `render_shader(theta, q10_theta)` via `<tool_call>`, refine with residual `delta_theta`, then submit ONLY strict JSON: "
            f"`{{\"theta_0\": ..., \"delta_theta\": ..., \"theta_final\": ..., \"q10_theta\": ...}}`."
        )

        t1_call = vl.format_tool_call("render_shader", {"theta": theta0, "q10_theta": q10_t0})
        t2_call = vl.format_tool_call("render_shader", {"theta": gt, "delta_theta": delta_exact, "q10_theta": q10_final})
        final_obj = {
            "theta_0": theta0,
            "delta_theta": delta_exact,
            "theta_final": gt,
            "q10_theta": q10_final,
        }

        messages = [
            {"role": "system", "content": TRACK1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(tgt_png)},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Analyzing the rendered shader color distribution and spatial frequency in Image 1, "
                            f"I initialize continuous uniforms theta_0={json.dumps(theta0)} ({q10_t0}) "
                            f"and call render_shader to measure exact WebGL2 visual/RGB residuals."
                        ),
                    },
                    {"type": "text", "text": t1_call},
                ],
            },
            {
                "role": "tool",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(t1_png)},
                    {"type": "text", "text": json.dumps({"tool": "render_shader", "turn": 1, **m1})},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Turn-1 render_shader gave ssim={m1['ssim']}, l1={m1['l1']} (passed=false), "
                            f"rgb_mean_err={m1['rgb_mean_err']}, quadrant_l1={m1['quadrant_l1']}. "
                            f"Applying residual delta_theta={json.dumps(delta_exact)} yields "
                            f"theta_1={json.dumps(gt)} ({q10_final}). Re-rendering in Chrome WebGL2 to confirm pass."
                        ),
                    },
                    {"type": "text", "text": t2_call},
                ],
            },
            {
                "role": "tool",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(t2_png)},
                    {"type": "text", "text": json.dumps({"tool": "render_shader", "turn": 2, **m2})},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Turn-2 WebGL2 render achieved ssim={m2['ssim']} (lift +{round(m2['ssim'] - m1['ssim'], 4)}), "
                            f"l1={m2['l1']}, passed=true. Submitting the verified structured JSON."
                        ),
                    },
                    {"type": "text", "text": json.dumps(final_obj, indent=2)},
                ],
            },
        ]

        verifier = {
            "kind": "comp_shader_closed_loop",
            "glsl_template": item["glsl_template"],
            "input_scene": item["input_scene"],
            "target_png": _to_repo_rel(tgt_png),
            "param_order": param_order,
            "param_bounds": bounds,
            "min_ssim": min_ssim,
            "max_l1": max_l1,
            "gt_theta": gt,
            "turn1_theta": theta0,
            "turn1_metrics": m1,
            "turn2_metrics": m2,
            "monotonic_lift": round(m2["score"] - m1["score"], 4),
        }
        rows.append(
            _make_row(
                row_id=row_id,
                split=split,
                track="comp-num-visual-closed-loop",
                subtask="shader_closed_loop",
                compositional_pattern=pattern,
                oss_repos=[item["repo"]],
                oss_license=item["license"],
                oss_file=item["oss_file"],
                messages=messages,
                verifier=verifier,
            )
        )

    assert len(rows) >= count, f"Expected {count} {split} Track 1B shader rows, got {len(rows)}"
    return rows[:count]


def _apply_dsp_chain(x: np.ndarray, fs: float, theta: dict[str, float], mode: str) -> np.ndarray:
    """Apply deterministic real `scipy.signal` parametric DSP filter chain."""
    x = np.asarray(x, dtype=np.float64)
    if mode == "train_peaking_biquad":
        fc = float(np.clip(theta["cutoff_norm"], 0.03, 0.46))
        q = float(np.clip(theta["q_factor"], 0.4, 8.0))
        gain_db = float(np.clip(theta["gain_db"], -18.0, 18.0))
        # RBJ audio EQ cookbook peaking filter (exact deterministic biquad)
        w0 = 2.0 * math.pi * fc
        alpha = math.sin(w0) / (2.0 * q)
        A = 10.0 ** (gain_db / 40.0)
        b = np.array([1.0 + alpha * A, -2.0 * math.cos(w0), 1.0 - alpha * A], dtype=np.float64)
        a = np.array([1.0 + alpha / A, -2.0 * math.cos(w0), 1.0 - alpha / A], dtype=np.float64)
        b /= a[0]
        a /= a[0]
        y = scipy_signal.lfilter(b, a, x)
        # Also apply a gentle Butterworth lowpass at min(0.47, fc + 0.14) to make cutoff shift strongly visible
        sos = scipy_signal.butter(3, min(0.47, fc + 0.12), btype="lowpass", output="sos")
        y = scipy_signal.sosfilt(sos, y)
        return y.astype(np.float32)
    elif mode == "eval_cascaded_bp_shelf_drive":
        lo_c = float(np.clip(theta["low_cut_norm"], 0.02, 0.22))
        hi_c = float(np.clip(theta["high_cut_norm"], lo_c + 0.05, 0.47))
        shelf_db = float(np.clip(theta["shelf_db"], -15.0, 15.0))
        drive = float(np.clip(theta["drive"], 0.25, 4.0))
        sos_bp = scipy_signal.butter(2, [lo_c * 2.0, hi_c * 2.0], btype="bandpass", output="sos")
        y = scipy_signal.sosfilt(sos_bp, x)
        # High-shelf biquad at midpoint frequency
        fc_s = 0.5 * (lo_c + hi_c)
        w0 = 2.0 * math.pi * fc_s
        A = 10.0 ** (shelf_db / 40.0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        cw = math.cos(w0)
        sq = 2.0 * math.sqrt(A) * alpha
        b = np.array([
            A * ((A + 1.0) + (A - 1.0) * cw + sq),
            -2.0 * A * ((A - 1.0) + (A + 1.0) * cw),
            A * ((A + 1.0) + (A - 1.0) * cw - sq),
        ], dtype=np.float64)
        a = np.array([
            (A + 1.0) - (A - 1.0) * cw + sq,
            2.0 * ((A - 1.0) - (A + 1.0) * cw),
            (A + 1.0) - (A - 1.0) * cw - sq,
        ], dtype=np.float64)
        y = scipy_signal.lfilter(b / a[0], a / a[0], y)
        # Soft-clip saturation drive
        y = np.tanh(drive * y) / max(math.tanh(drive), 1e-6)
        return y.astype(np.float32)
    raise ValueError(f"Unknown DSP chain mode: {mode}")


def _eval_dsp_candidate(
    x: np.ndarray,
    y_target: np.ndarray,
    fs: float,
    theta: dict[str, float],
    mode: str,
    min_snr_db: float,
    max_fft_l2: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    y_cand = _apply_dsp_chain(x, fs, theta, mode)
    err = y_cand.astype(np.float64) - y_target.astype(np.float64)
    sig_pow = float(np.mean(y_target.astype(np.float64) ** 2)) + 1e-12
    err_pow = float(np.mean(err ** 2)) + 1e-12
    snr_db = float(10.0 * math.log10(sig_pow / err_pow))
    snr_db = min(snr_db, 60.0)

    fft_t = np.abs(np.fft.rfft(y_target.astype(np.float64)))
    fft_c = np.abs(np.fft.rfft(y_cand.astype(np.float64)))
    fft_rel_l2 = float(np.linalg.norm(fft_c - fft_t) / (np.linalg.norm(fft_t) + 1e-12))

    freqs = np.fft.rfftfreq(len(y_target), d=1.0 / fs)
    cent_t = float(np.sum(freqs * fft_t) / (np.sum(fft_t) + 1e-12))
    cent_c = float(np.sum(freqs * fft_c) / (np.sum(fft_c) + 1e-12))

    n_bins = len(fft_t)
    b1, b2 = n_bins // 4, (2 * n_bins) // 3
    def _band_db_err(sl: slice) -> float:
        et = float(np.mean(fft_t[sl] ** 2)) + 1e-12
        ec = float(np.mean(fft_c[sl] ** 2)) + 1e-12
        return round(float(10.0 * math.log10(ec / et)), 3)

    passed = bool(snr_db >= min_snr_db and fft_rel_l2 <= max_fft_l2)
    score = round(min(1.0, max(0.0, snr_db / 40.0)) * 0.6 + max(0.0, 1.0 - fft_rel_l2) * 0.4, 4)
    return y_cand, {
        "snr_db": round(snr_db, 3),
        "fft_rel_l2": round(fft_rel_l2, 4),
        "spectral_centroid_err_hz": round(cent_c - cent_t, 2),
        "subband_db_err": {
            "low_db_err": _band_db_err(slice(1, b1)),
            "mid_db_err": _band_db_err(slice(b1, b2)),
            "high_db_err": _band_db_err(slice(b2, n_bins)),
        },
        "score": score,
        "passed": passed,
    }


def _harvest_dsp_signals(split: str, count: int, existing_eval: set[str]) -> list[dict[str, Any]]:
    """Harvest real OSS audio/timeseries signals into `runs/wave29c-compositional-workflows/assets/track1_dsp/`."""
    out_dir = ASSETS_DIR / "track1_dsp" / split / "signals"
    out_dir.mkdir(parents=True, exist_ok=True)
    signals: list[dict[str, Any]] = []

    if split == "train":
        src_jsonl = REPO_ROOT / "runs" / "wave28f-dsp-ffmpeg" / "train.jsonl"
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seen_npy: set[str] = set()
        for ln in src_jsonl.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            src = r.get("oss_source") or {}
            repo = str(src.get("repo") or "")
            if not repo or _normalize_repo_name(repo) in existing_eval:
                continue
            v = r.get("verifier") or {}
            inp_npy = str(v.get("input_npy") or "")
            if not inp_npy:
                continue
            abs_p = w23.resolve_repo_path(inp_npy)
            if not abs_p.is_file() or str(abs_p) in seen_npy:
                continue
            seen_npy.add(str(abs_p))
            arr = np.load(abs_p).astype(np.float32).ravel()
            if arr.size < 512 or float(np.std(arr)) < 1e-4:
                continue
            arr = arr[:4096]
            arr = (arr - float(np.mean(arr))) / (float(np.max(np.abs(arr))) + 1e-6)
            fs = float(v.get("fs") or 8000.0)
            by_repo[repo].append({
                "repo": repo,
                "license": str(src.get("license") or "MIT"),
                "oss_file": str(src.get("file") or abs_p.name),
                "stem": abs_p.stem[:24],
                "arr": arr,
                "fs": fs,
            })
        repo_names = sorted(by_repo.keys())
        idx = 0
        while len(signals) < count and any(by_repo.values()):
            repo = repo_names[idx % len(repo_names)]
            idx += 1
            if not by_repo[repo]:
                continue
            item = by_repo[repo].pop(0)
            dst_npy = out_dir / f"train_{len(signals):02d}_{item['repo'].replace('/', '__')}_{item['stem']}.npy"
            np.save(dst_npy, item["arr"])
            item["npy_path"] = dst_npy
            signals.append(item)
    else:
        # Fresh disjoint eval OSS audio & real timeseries repos
        eval_sources: list[tuple[str, str, Path, str]] = []
        # 1. Jakobovski/free-spoken-digit-dataset (.wav)
        fsdd = sorted((CLONE_ROOT / "eval/dsp/Jakobovski__free-spoken-digit-dataset/recordings").glob("*.wav"))
        for wp in fsdd[:3]:
            eval_sources.append(("Jakobovski/free-spoken-digit-dataset", "CC-BY-SA-4.0", wp, "wav"))
        # 2. iver56/audiomentations (.wav)
        auds = sorted((CLONE_ROOT / "eval/dsp/iver56__audiomentations/demo").glob("*.wav"))
        for wp in auds[:3]:
            eval_sources.append(("iver56/audiomentations", "MIT", wp, "wav"))
        # 3. datasets/co2-ppm, datasets/global-temp, datasets/oil-prices (.csv real timeseries)
        for repo, relp in [
            ("datasets/co2-ppm", "data/co2-mm-gl.csv"),
            ("datasets/global-temp", "data/monthly.csv"),
            ("datasets/oil-prices", "data/brent-daily.csv"),
        ]:
            cp = CLONE_ROOT / "eval/dsp" / repo.replace("/", "__") / relp
            if cp.is_file():
                eval_sources.append((repo, "PDDL-1.0", cp, "csv"))

        # Round-robin across eval DSP repos for maximum repo diversity
        eval_by_repo: dict[str, list[tuple[str, str, Path, str]]] = defaultdict(list)
        for item in eval_sources:
            eval_by_repo[item[0]].append(item)
        eval_sources_rr: list[tuple[str, str, Path, str]] = []
        rnames_e = sorted(eval_by_repo.keys())
        rie = 0
        while any(eval_by_repo.values()):
            rn = rnames_e[rie % len(rnames_e)]
            rie += 1
            if eval_by_repo[rn]:
                eval_sources_rr.append(eval_by_repo[rn].pop(0))

        for repo, lic, path, kind in eval_sources_rr:
            if len(signals) >= count:
                break
            assert _normalize_repo_name(repo) not in existing_eval, f"Eval DSP repo overlap: {repo}"
            try:
                if kind == "wav":
                    fs_i, data = scipy_wavfile.read(str(path))
                    arr = np.asarray(data, dtype=np.float64)
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    if arr.size < 1024:
                        arr = np.pad(arr, (0, 2048 - arr.size))
                    arr = arr[:4096]
                    fs = float(fs_i)
                else:
                    vals: list[float] = []
                    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
                        parts = [p.strip() for p in ln.split(",")]
                        for p in reversed(parts):
                            try:
                                v = float(p)
                                if math.isfinite(v):
                                    vals.append(v)
                                    break
                            except ValueError:
                                continue
                    if len(vals) < 128:
                        continue
                    # Resample real OSS timeseries to 2048 samples for rich FFT resolution
                    raw_arr = np.asarray(vals[:2048], dtype=np.float64)
                    arr = scipy_signal.resample(raw_arr, 2048)
                    fs = 1000.0
                arr = arr - float(np.mean(arr))
                mx = float(np.max(np.abs(arr)))
                if mx < 1e-6:
                    continue
                arr = (arr / mx).astype(np.float32)
                dst_npy = out_dir / f"eval_{len(signals):02d}_{repo.replace('/', '__')}_{path.stem}.npy"
                np.save(dst_npy, arr)
                signals.append({
                    "repo": repo,
                    "license": lic,
                    "oss_file": path.name,
                    "stem": path.stem[:24],
                    "arr": arr,
                    "fs": fs,
                    "npy_path": dst_npy,
                })
            except Exception:
                continue

    assert len(signals) >= count, f"Expected {count} {split} DSP signals, got {len(signals)}"
    return signals[:count]


def build_track1c_dsp_rows(split: str, count: int, existing_eval: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Build Track 1C (`dsp_closed_loop`): 20 train / 6 eval closed-loop DSP filter refinement rows."""
    sigs = _harvest_dsp_signals(split, count, existing_eval)
    img_dir = ASSETS_DIR / "track1_dsp" / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    mode = "train_peaking_biquad" if split == "train" else "eval_cascaded_bp_shelf_drive"
    pattern = "dsp_single_biquad_eq" if split == "train" else "dsp_cascaded_bandpass_shelf_drive"
    param_order = DSP_TRAIN_PARAMS if split == "train" else DSP_EVAL_PARAMS
    bounds = DSP_TRAIN_BOUNDS if split == "train" else DSP_EVAL_BOUNDS
    min_snr_db = 28.0
    max_fft_l2 = 0.04

    for i, s in enumerate(sigs):
        x = s["arr"]
        fs = float(s["fs"])
        if split == "train":
            gt = _round_theta({
                "cutoff_norm": rng.uniform(0.14, 0.34),
                "q_factor": rng.uniform(1.2, 3.8),
                "gain_db": rng.choice([-9.0, -6.5, 6.5, 9.5]) + rng.uniform(-1.0, 1.0),
            }, 4)
            delta = _round_theta({
                "cutoff_norm": rng.choice([-0.08, 0.08]),
                "q_factor": rng.choice([-0.8, 0.8]),
                "gain_db": rng.choice([-4.5, 4.5]),
            }, 4)
        else:
            gt = _round_theta({
                "low_cut_norm": rng.uniform(0.06, 0.13),
                "high_cut_norm": rng.uniform(0.28, 0.40),
                "shelf_db": rng.choice([-7.5, -5.0, 5.5, 8.0]) + rng.uniform(-0.8, 0.8),
                "drive": rng.uniform(1.2, 2.5),
            }, 4)
            delta = _round_theta({
                "low_cut_norm": rng.choice([-0.03, 0.035]),
                "high_cut_norm": rng.choice([-0.06, 0.06]),
                "shelf_db": rng.choice([-4.0, 4.0]),
                "drive": rng.choice([-0.65, 0.65]),
            }, 4)

        theta0 = _round_theta({
            k: float(np.clip(gt[k] - delta[k], bounds[k][0], bounds[k][1]))
            for k in param_order
        }, 4)
        delta_exact = _round_theta({k: gt[k] - theta0[k] for k in param_order}, 4)

        y_target = _apply_dsp_chain(x, fs, gt, mode)
        y_cand1, m1 = _eval_dsp_candidate(x, y_target, fs, theta0, mode, min_snr_db, max_fft_l2)
        if m1["passed"]:
            # Shift cutoff downward & flip gain/shelf sign so even low-frequency OSS timeseries have real spectral residual!
            for attempt_w in range(4):
                if split == "train":
                    theta0["cutoff_norm"] = round(max(bounds["cutoff_norm"][0], 0.06 + 0.02 * attempt_w), 4)
                    theta0["gain_db"] = round(float(np.clip(-gt["gain_db"], bounds["gain_db"][0], bounds["gain_db"][1])), 4)
                else:
                    theta0["low_cut_norm"] = round(bounds["low_cut_norm"][1] - 0.01 * attempt_w, 4)
                    theta0["high_cut_norm"] = round(bounds["high_cut_norm"][0] + 0.01 * attempt_w, 4)
                    theta0["shelf_db"] = round(float(np.clip(-gt["shelf_db"], bounds["shelf_db"][0], bounds["shelf_db"][1])), 4)
                    theta0["drive"] = round(bounds["drive"][0] if gt["drive"] > 1.5 else bounds["drive"][1], 4)
                delta_exact = _round_theta({k: gt[k] - theta0[k] for k in param_order}, 4)
                y_cand1, m1 = _eval_dsp_candidate(x, y_target, fs, theta0, mode, min_snr_db, max_fft_l2)
                if not m1["passed"]:
                    break
        assert not m1["passed"], f"DSP Turn-1 unexpectedly passed for {s['repo']}/{s['oss_file']}: {m1}"

        y_cand2, m2 = _eval_dsp_candidate(x, y_target, fs, gt, mode, min_snr_db, max_fft_l2)
        assert m2["passed"] and m2["score"] > m1["score"], f"DSP Turn-2 failed lift: {m1} -> {m2}"

        row_id = f"w29c_t1c_dsp_{split}_{i:02d}_{s['stem']}"
        inp_png = img_dir / f"{row_id}__input_spec.png"
        tgt_png = img_dir / f"{row_id}__target_spec.png"
        t1_png = img_dir / f"{row_id}__t1_obs.png"
        t2_png = img_dir / f"{row_id}__t2_obs.png"
        w28f.render_waveform_spectrogram_png(x, fs, inp_png, title="INPUT OSS SIGNAL")
        w28f.render_waveform_spectrogram_png(y_target, fs, tgt_png, title="TARGET FILTERED SIGNAL")
        w28f.render_spectrum_comparison_png(y_target, y_cand1, fs, t1_png)
        w28f.render_spectrum_comparison_png(y_target, y_cand2, fs, t2_png)

        q10_t0 = _encode_theta_q10(theta0, param_order, bounds, name="dsp_t0")
        q10_final = _encode_theta_q10(gt, param_order, bounds, name="dsp_final")

        chain_desc = (
            "RBJ peaking biquad (`cutoff_norm`, `q_factor`, `gain_db`) cascaded with 3rd-order Butterworth lowpass at `min(0.47, cutoff_norm + 0.12)`."
            if split == "train"
            else "Cascaded 2nd-order Butterworth bandpass (`low_cut_norm`, `high_cut_norm`) -> high-shelf biquad (`shelf_db` at midpoint) -> normalized `tanh(drive * y)` saturation."
        )
        user_prompt = (
            f"{_build_track1_live_tool_header('render_dsp', param_order, bounds)}\n\n"
            f"Real OSS signal `{s['oss_file']}` (repo: `{s['repo']}`, fs={fs:.1f} Hz, samples={len(x)}, pattern: `{pattern}`).\n"
            f"Image 1 is the input waveform/spectrogram; Image 2 is the target output after applying the parametric DSP chain:\n"
            f"{chain_desc}\n"
            f"Recover continuous parameter vector `theta = {param_order}` via closed-loop spectral feedback (`render_dsp`):\n"
            f"- Bounds for `q10` linear normalization `[0, 1]`: `{json.dumps(bounds)}`\n"
            f"- Pass criteria: `snr_db >= {min_snr_db}` AND `fft_rel_l2 <= {max_fft_l2}`.\n"
            f"- Submit ONLY strict JSON after `passed: true`: "
            f"`{{\"theta_0\": ..., \"delta_theta\": ..., \"theta_final\": ..., \"q10_theta\": ...}}`."
        )

        t1_call = vl.format_tool_call("render_dsp", {"theta": theta0, "q10_theta": q10_t0})
        t2_call = vl.format_tool_call("render_dsp", {"theta": gt, "delta_theta": delta_exact, "q10_theta": q10_final})
        final_obj = {
            "theta_0": theta0,
            "delta_theta": delta_exact,
            "theta_final": gt,
            "q10_theta": q10_final,
        }

        messages = [
            {"role": "system", "content": TRACK1_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(inp_png)},
                    {"type": "image_path", "path": _to_repo_rel(tgt_png)},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Comparing the input spectrogram (Image 1) with the filtered target spectrogram (Image 2), "
                            f"I estimate initial filter parameters theta_0={json.dumps(theta0)} ({q10_t0}) "
                            f"and invoke render_dsp to inspect sub-band dB and spectral-centroid residuals."
                        ),
                    },
                    {"type": "text", "text": t1_call},
                ],
            },
            {
                "role": "tool",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(t1_png)},
                    {"type": "text", "text": json.dumps({"tool": "render_dsp", "turn": 1, **m1})},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Turn-1 render_dsp achieved snr_db={m1['snr_db']}, fft_rel_l2={m1['fft_rel_l2']} (passed=false), "
                            f"spectral_centroid_err_hz={m1['spectral_centroid_err_hz']}, subband_db_err={m1['subband_db_err']}. "
                            f"Applying residual parameter update delta_theta={json.dumps(delta_exact)} yields "
                            f"theta_1={json.dumps(gt)} ({q10_final}). Re-evaluating with render_dsp."
                        ),
                    },
                    {"type": "text", "text": t2_call},
                ],
            },
            {
                "role": "tool",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(t2_png)},
                    {"type": "text", "text": json.dumps({"tool": "render_dsp", "turn": 2, **m2})},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Turn-2 render_dsp reached snr_db={m2['snr_db']} (lift +{round(m2['snr_db'] - m1['snr_db'], 2)} dB), "
                            f"fft_rel_l2={m2['fft_rel_l2']}, passed=true. Submitting the verified structured JSON."
                        ),
                    },
                    {"type": "text", "text": json.dumps(final_obj, indent=2)},
                ],
            },
        ]

        verifier = {
            "kind": "comp_dsp_closed_loop",
            "input_npy": _to_repo_rel(s["npy_path"]),
            "fs": fs,
            "dsp_mode": mode,
            "param_order": param_order,
            "param_bounds": bounds,
            "min_snr_db": min_snr_db,
            "max_fft_l2": max_fft_l2,
            "gt_theta": gt,
            "turn1_theta": theta0,
            "turn1_metrics": m1,
            "turn2_metrics": m2,
            "monotonic_lift": round(m2["score"] - m1["score"], 4),
        }
        rows.append(
            _make_row(
                row_id=row_id,
                split=split,
                track="comp-num-visual-closed-loop",
                subtask="dsp_closed_loop",
                compositional_pattern=pattern,
                oss_repos=[s["repo"]],
                oss_license=s["license"],
                oss_file=s["oss_file"],
                messages=messages,
                verifier=verifier,
            )
        )
    return rows


def build_track1_all(existing_eval: set[str], seed: int = 2901) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    train_rows = (
        build_track1a_pose_rows("train", 20, existing_eval, rng)
        + build_track1b_shader_rows("train", 20, existing_eval, rng)
        + build_track1c_dsp_rows("train", 20, existing_eval, rng)
    )
    eval_rows = (
        build_track1a_pose_rows("eval", 6, existing_eval, rng)
        + build_track1b_shader_rows("eval", 6, existing_eval, rng)
        + build_track1c_dsp_rows("eval", 6, existing_eval, rng)
    )
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# TRACK 2: `comp-db-backend-browser-reload` (54 train / 18 eval)
#   Full-Stack SQLite Schema -> Backend JSON -> Browser DOM -> Reload Persistence
# ---------------------------------------------------------------------------

TRACK2_SYSTEM_PROMPT = (
    "You are a senior full-stack database and front-end systems engineer. "
    "Given a real OSS SQLite database schema + seed SQL, a v1 backend query, and a multi-file web app "
    "(`index.html`, `styles.css`, `app.js` styled with a real OSS CSS framework `vendor.css`), "
    "implement a coordinated full-stack upgrade covering BOTH:\n"
    "1. `migration_sql` and `query_sql` executed in real `sqlite3 -json` whose JSON output is served at `api/data.json`, AND\n"
    "2. Updated `files` (`index.html`, `styles.css`, `app.js`) that fetch `api/data.json`, render the new backend fields, "
    "support the specified interactive DOM action, and persist user state in `localStorage` across a full Chrome browser reload.\n"
    "Return ONLY a strict JSON object (no `NaN`/`Infinity`, no `<tool_call>`): "
    "`{\"migration_sql\": \"...\", \"query_sql\": \"...\", \"files\": {\"index.html\": \"...\", \"styles.css\": \"...\", \"app.js\": \"...\"}}`."
)


def _sql_lit(v: Any) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(round(v, 4))
    s = str(v).replace("'", "''")
    return f"'{s}'"


def _run_sqlite3_cli_json(base_sql: str, migration_sql: str, query_sql: str) -> tuple[bool, list[dict[str, Any]], str]:
    """Execute base_sql + migration_sql + query_sql in real `sqlite3 -json` binary."""
    with tempfile.TemporaryDirectory(prefix="w29c_sql_") as td:
        db_path = Path(td) / "app.db"
        setup_path = Path(td) / "setup.sql"
        query_path = Path(td) / "query.sql"
        setup_path.write_text(f"{base_sql}\n;\n{migration_sql}\n", encoding="utf-8")
        query_path.write_text(query_sql.strip().rstrip(";") + ";\n", encoding="utf-8")

        cp1 = subprocess.run(
            [SQLITE3_BIN, str(db_path)],
            input=setup_path.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if cp1.returncode != 0:
            return False, [], f"sqlite3 migration failed: {cp1.stderr.strip()[:300]}"

        cp2 = subprocess.run(
            [SQLITE3_BIN, "-json", str(db_path)],
            input=query_path.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if cp2.returncode != 0:
            return False, [], f"sqlite3 query failed: {cp2.stderr.strip()[:300]}"
        out_txt = cp2.stdout.strip()
        if not out_txt:
            return True, [], "ok"
        try:
            rows = strict_json_loads(out_txt)
        except Exception as exc:
            return False, [], f"sqlite3 JSON parse failed: {exc}"
        if not isinstance(rows, list):
            return False, [], "sqlite3 output is not a JSON array"
        if _has_nonfinite(rows):
            return False, [], "sqlite3 output contains non-finite float"
        return True, rows, "ok"


def _load_real_oss_sqlite_datasets(split: str) -> list[dict[str, Any]]:
    """Extract compact, authentic multi-table DDL + real rows from real OSS SQLite repos."""
    datasets: list[dict[str, Any]] = []
    if split == "train":
        # 1. lerocha/chinook-database
        chinook_sql = CLONE_ROOT / "train/sql/lerocha__chinook-database/ChinookDatabase/DataSources/Chinook_Sqlite.sql"
        con = sqlite3.connect(":memory:")
        con.executescript(chinook_sql.read_text(encoding="utf-8", errors="ignore"))
        rows_ch = con.execute(
            """
            SELECT t.TrackId, t.Name, g.Name AS GenreName, a.Title AS AlbumTitle,
                   ar.Name AS ArtistName, t.Milliseconds, t.UnitPrice
            FROM Track t
            JOIN Genre g ON g.GenreId = t.GenreId
            JOIN Album a ON a.AlbumId = t.AlbumId
            JOIN Artist ar ON ar.ArtistId = a.ArtistId
            WHERE g.Name IN ('Rock', 'Jazz', 'Metal', 'Latin')
            ORDER BY t.TrackId
            LIMIT 24
            """
        ).fetchall()
        con.close()
        ddl_lines = [
            "CREATE TABLE Genre (GenreId INTEGER PRIMARY KEY, Name TEXT NOT NULL);",
            "CREATE TABLE Track (TrackId INTEGER PRIMARY KEY, Name TEXT NOT NULL, GenreName TEXT NOT NULL, AlbumTitle TEXT NOT NULL, ArtistName TEXT NOT NULL, Milliseconds INTEGER NOT NULL, UnitPrice REAL NOT NULL);",
        ]
        genres = sorted({r[2] for r in rows_ch})
        for gi, gname in enumerate(genres, 1):
            ddl_lines.append(f"INSERT INTO Genre (GenreId, Name) VALUES ({gi}, {_sql_lit(gname)});")
        for r in rows_ch:
            ddl_lines.append(
                f"INSERT INTO Track (TrackId, Name, GenreName, AlbumTitle, ArtistName, Milliseconds, UnitPrice) "
                f"VALUES ({int(r[0])}, {_sql_lit(r[1])}, {_sql_lit(r[2])}, {_sql_lit(r[3])}, {_sql_lit(r[4])}, {int(r[5])}, {round(float(r[6]), 2)});"
            )
        datasets.append({
            "name": "chinook_tracks",
            "repo": "lerocha/chinook-database",
            "license": "MIT",
            "oss_file": "ChinookDatabase/DataSources/Chinook_Sqlite.sql",
            "base_sql": "\n".join(ddl_lines),
            "table": "Track",
            "id_col": "TrackId",
            "title_col": "Name",
            "group_col": "GenreName",
            "metric_col": "Milliseconds",
            "price_col": "UnitPrice",
            "groups": genres,
            "threshold_default": 250000,
            "app_title": "Chinook Track Catalog",
        })

        # 2. lerocha/chinook-database :: Invoice + Customer schema (distinct tables/entities from Track/Genre)
        con = sqlite3.connect(":memory:")
        con.executescript(chinook_sql.read_text(encoding="utf-8", errors="ignore"))
        rows_inv = con.execute(
            """
            SELECT i.InvoiceId,
                   c.FirstName || ' ' || c.LastName AS CustomerName,
                   i.BillingCountry,
                   CAST(ROUND(i.Total * 100) AS INTEGER) AS TotalCents,
                   COUNT(il.InvoiceLineId) AS LineItems
            FROM Invoice i
            JOIN Customer c ON c.CustomerId = i.CustomerId
            JOIN InvoiceLine il ON il.InvoiceId = i.InvoiceId
            WHERE i.BillingCountry IN ('USA', 'Canada', 'France', 'Brazil')
            GROUP BY i.InvoiceId
            ORDER BY i.InvoiceId
            LIMIT 24
            """
        ).fetchall()
        con.close()
        ddl_lines = [
            "CREATE TABLE CountryRegion (CountryId INTEGER PRIMARY KEY, BillingCountry TEXT NOT NULL);",
            "CREATE TABLE CustomerInvoice (InvoiceId INTEGER PRIMARY KEY, CustomerName TEXT NOT NULL, BillingCountry TEXT NOT NULL, TotalCents INTEGER NOT NULL, LineItems INTEGER NOT NULL);",
        ]
        countries = sorted({r[2] for r in rows_inv})
        for ci, cname in enumerate(countries, 1):
            ddl_lines.append(f"INSERT INTO CountryRegion (CountryId, BillingCountry) VALUES ({ci}, {_sql_lit(cname)});")
        for r in rows_inv:
            ddl_lines.append(
                f"INSERT INTO CustomerInvoice (InvoiceId, CustomerName, BillingCountry, TotalCents, LineItems) "
                f"VALUES ({int(r[0])}, {_sql_lit(r[1])}, {_sql_lit(r[2])}, {int(r[3])}, {int(r[4])});"
            )
        datasets.append({
            "name": "chinook_invoices",
            "repo": "lerocha/chinook-database",
            "license": "MIT",
            "oss_file": "ChinookDatabase/DataSources/Chinook_Sqlite.sql",
            "base_sql": "\n".join(ddl_lines),
            "table": "CustomerInvoice",
            "id_col": "InvoiceId",
            "title_col": "CustomerName",
            "group_col": "BillingCountry",
            "metric_col": "TotalCents",
            "price_col": "LineItems",
            "groups": countries,
            "threshold_default": 600,
            "app_title": "Chinook Billing Ledger",
        })
    else:
        # 1. bradleygrant/sakila-sqlite3
        sak_db = CLONE_ROOT / "eval/sql/bradleygrant__sakila-sqlite3/sakila_master.db"
        con = sqlite3.connect(str(sak_db))
        rows_sk = con.execute(
            """
            SELECT f.film_id, f.title, c.name AS category_name, f.length,
                   CAST(ROUND(f.rental_rate * 100) AS INTEGER) AS rate_cents, f.rating
            FROM film f
            JOIN film_category fc ON fc.film_id = f.film_id
            JOIN category c ON c.category_id = fc.category_id
            WHERE c.name IN ('Action', 'Comedy', 'Documentary', 'Sci-Fi')
            ORDER BY f.film_id
            LIMIT 24
            """
        ).fetchall()
        con.close()
        ddl_lines = [
            "CREATE TABLE category (category_id INTEGER PRIMARY KEY, name TEXT NOT NULL);",
            "CREATE TABLE film (film_id INTEGER PRIMARY KEY, title TEXT NOT NULL, category_name TEXT NOT NULL, length INTEGER NOT NULL, rate_cents INTEGER NOT NULL, rating TEXT NOT NULL);",
        ]
        cats = sorted({r[2] for r in rows_sk})
        for ci, cname in enumerate(cats, 1):
            ddl_lines.append(f"INSERT INTO category (category_id, name) VALUES ({ci}, {_sql_lit(cname)});")
        for r in rows_sk:
            ddl_lines.append(
                f"INSERT INTO film (film_id, title, category_name, length, rate_cents, rating) "
                f"VALUES ({int(r[0])}, {_sql_lit(r[1])}, {_sql_lit(r[2])}, {int(r[3])}, {int(r[4])}, {_sql_lit(r[5])});"
            )
        datasets.append({
            "name": "sakila_films",
            "repo": "bradleygrant/sakila-sqlite3",
            "license": "BSD-3-Clause",
            "oss_file": "sakila_master.db",
            "base_sql": "\n".join(ddl_lines),
            "table": "film",
            "id_col": "film_id",
            "title_col": "title",
            "group_col": "category_name",
            "metric_col": "length",
            "price_col": "rate_cents",
            "groups": cats,
            "threshold_default": 100,
            "app_title": "Sakila Film Archive",
        })

        # 2. NUKnightLab/sql-mysteries
        mys_db = CLONE_ROOT / "eval/sql/NUKnightLab__sql-mysteries/sql-murder-mystery.db"
        con = sqlite3.connect(str(mys_db))
        rows_my = con.execute(
            """
            SELECT p.id, p.name, m.membership_status, d.age, d.height, d.car_make
            FROM get_fit_now_member m
            JOIN person p ON p.id = m.person_id
            JOIN drivers_license d ON d.id = p.license_id
            WHERE m.membership_status IN ('gold', 'silver', 'regular')
            ORDER BY p.id
            LIMIT 24
            """
        ).fetchall()
        con.close()
        ddl_lines = [
            "CREATE TABLE membership_tier (tier_id INTEGER PRIMARY KEY, membership_status TEXT NOT NULL);",
            "CREATE TABLE member_profile (person_id INTEGER PRIMARY KEY, name TEXT NOT NULL, membership_status TEXT NOT NULL, age INTEGER NOT NULL, height INTEGER NOT NULL, car_make TEXT NOT NULL);",
        ]
        tiers = sorted({r[2] for r in rows_my})
        for ti, tname in enumerate(tiers, 1):
            ddl_lines.append(f"INSERT INTO membership_tier (tier_id, membership_status) VALUES ({ti}, {_sql_lit(tname)});")
        for r in rows_my:
            ddl_lines.append(
                f"INSERT INTO member_profile (person_id, name, membership_status, age, height, car_make) "
                f"VALUES ({int(r[0])}, {_sql_lit(r[1])}, {_sql_lit(r[2])}, {int(r[3])}, {int(r[4])}, {_sql_lit(r[5])});"
            )
        datasets.append({
            "name": "mysteries_members",
            "repo": "NUKnightLab/sql-mysteries",
            "license": "MIT",
            "oss_file": "sql-murder-mystery.db",
            "base_sql": "\n".join(ddl_lines),
            "table": "member_profile",
            "id_col": "person_id",
            "title_col": "name",
            "group_col": "membership_status",
            "metric_col": "age",
            "price_col": "height",
            "groups": tiers,
            "threshold_default": 40,
            "app_title": "KnightLab Member Registry",
        })
    return datasets


def _load_real_oss_css_frameworks(split: str, existing_eval: set[str]) -> list[dict[str, Any]]:
    """Load real OSS CSS frameworks strictly disjoint across train/eval and existing evals."""
    specs = (
        [
            ("andybrewer/mvp", "MIT", W23_OSS_ROOT / "andybrewer__mvp/mvp.css"),
            ("dhg/Skeleton", "MIT", W23_OSS_ROOT / "dhg__Skeleton/css/skeleton.css"),
            ("franciscop/picnic", "MIT", W23_OSS_ROOT / "franciscop__picnic/picnic.min.css"),
            ("edwardtufte/tufte-css", "MIT", W23_OSS_ROOT / "edwardtufte__tufte-css/tufte.min.css"),
            ("emareg/classlesscss", "MIT", W23_OSS_ROOT / "emareg__classlesscss/docs/classless-tiny.css"),
            ("louismerlin/concrete.css", "MIT", W23_OSS_ROOT / "louismerlin__concrete.css/concrete.min.css"),
            ("BafS/Gutenberg", "MIT", W23_OSS_ROOT / "BafS__Gutenberg/dist/gutenberg.min.css"),
            ("khang-nd/7.css", "MIT", W23_OSS_ROOT / "khang-nd__7.css/docs/docs.css"),
            ("lowlighter/matcha", "MIT", W23_OSS_ROOT / "lowlighter__matcha/styles/sectioning/mod.css"),
        ]
        if split == "train"
        else [
            ("oxalorg/sakura", "MIT", CLONE_ROOT / "eval/css/oxalorg__sakura/css/sakura-ink.css"),
            ("milligram/milligram", "MIT", CLONE_ROOT / "eval/css/milligram__milligram/dist/milligram.min.css"),
            ("picocss/pico", "MIT", CLONE_ROOT / "eval/css/picocss__pico/css/pico.fluid.classless.jade.min.css"),
            ("dohliam/dropin-minimal-css", "MIT", CLONE_ROOT / "eval/css/dohliam__dropin-minimal-css/min/md-retro.min.css"),
            ("pure-css/pure", "BSD-3-Clause", CLONE_ROOT / "eval/css/pure-css__pure/src/forms/css/forms-r.css"),
        ]
    )
    out: list[dict[str, Any]] = []
    for repo, lic, path in specs:
        assert _normalize_repo_name(repo) not in existing_eval, f"CSS repo overlap: {repo}"
        if path.is_file():
            out.append({
                "repo": repo,
                "license": lic,
                "oss_file": path.name,
                "css_text": path.read_text(encoding="utf-8", errors="ignore"),
            })
    assert len(out) >= 5, f"Expected >=5 CSS frameworks for {split}, got {len(out)}"
    return out


def _build_track2_app_bundle(
    pattern: str,
    ds: dict[str, Any],
    accent_hex: str,
    storage_key: str,
    target_group: str,
    threshold: int,
    variant_idx: int,
) -> dict[str, Any]:
    """Build v1 baseline + v2 gold full-stack SQL + HTML/CSS/JS + 2-pass Chrome harness."""
    tbl = ds["table"]
    id_col = ds["id_col"]
    title_col = ds["title_col"]
    group_col = ds["group_col"]
    metric_col = ds["metric_col"]
    app_title = ds["app_title"]

    v1_query_sql = (
        f"SELECT {id_col} AS item_id, {title_col} AS title, {group_col} AS grp, {metric_col} AS metric "
        f"FROM {tbl} ORDER BY {id_col} ASC LIMIT 12;"
    )
    v1_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{app_title}</title>
  <link rel="stylesheet" href="vendor.css">
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <main class="app-shell">
    <header class="app-header">
      <h1 id="app-title">{app_title}</h1>
      <div id="summary-bar" class="summary-bar">Loading...</div>
    </header>
    <section id="controls" class="controls"></section>
    <section id="list-root" class="list-root"></section>
  </main>
  <script src="app.js"></script>
</body>
</html>
"""
    v1_css = f"""
:root {{ --accent: {accent_hex}; }}
body {{ margin: 0; padding: 16px; background: #f8fafc; color: #0f172a; font-family: system-ui, sans-serif; }}
.app-shell {{ max-width: 680px; margin: 0 auto; background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 16px; }}
.app-header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid var(--accent); padding-bottom: 8px; margin-bottom: 12px; }}
.app-header h1 {{ margin: 0; font-size: 20px; color: #0f172a; }}
.summary-bar {{ font-size: 13px; font-weight: 600; color: var(--accent); }}
.controls {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; align-items: center; }}
.ctrl-btn {{ padding: 6px 12px; border: 1px solid var(--accent); border-radius: 6px; background: #ffffff; color: var(--accent); font-size: 13px; cursor: pointer; }}
.ctrl-btn.active {{ background: var(--accent); color: #ffffff; }}
.item-row {{ display: flex; justify-content: space-between; align-items: center; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; font-size: 13px; }}
.item-title {{ font-weight: 600; color: #0f172a; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: #e2e8f0; color: #1e293b; }}
.badge.hi {{ background: var(--accent); color: #ffffff; }}
"""
    v1_js = """
(async function () {
  const res = await fetch('api/data.json');
  const rows = await res.json();
  document.getElementById('summary-bar').textContent = `Rows: ${rows.length}`;
  const root = document.getElementById('list-root');
  root.innerHTML = rows.map(r => `<div class="item-row"><span class="item-title">${r.title}</span><span class="badge">${r.grp}</span></div>`).join('');
})();
"""

    # Build pattern-specific v2 gold SQL + Frontend + Pass1/Pass2 Chrome verification harnesses
    if pattern == "schema_col_filter_persist":
        migration_sql = (
            f"ALTER TABLE {tbl} ADD COLUMN is_featured INTEGER NOT NULL DEFAULT 0;\n"
            f"UPDATE {tbl} SET is_featured = CASE WHEN {metric_col} >= {threshold} THEN 1 ELSE 0 END;"
        )
        query_sql = (
            f"SELECT {id_col} AS item_id, {title_col} AS title, {group_col} AS grp, "
            f"{metric_col} AS metric, is_featured "
            f"FROM {tbl} ORDER BY is_featured DESC, {metric_col} DESC, {id_col} ASC LIMIT 10;"
        )
        task_spec = (
            f"1. SQLite Migration (`migration_sql`): Add integer column `is_featured INTEGER NOT NULL DEFAULT 0` to `{tbl}` "
            f"and backfill it to `1` where `{metric_col} >= {threshold}` else `0`.\n"
            f"2. SQLite Query (`query_sql`): Return top 10 rows with aliases `(item_id, title, grp, metric, is_featured)` "
            f"ordered by `is_featured DESC, {metric_col} DESC, {id_col} ASC`.\n"
            f"3. Frontend (`index.html`, `styles.css`, `app.js`): Fetch `api/data.json`, render each row with `.item-row` "
            f"and a `.badge.hi` showing `FEATURED` when `is_featured === 1` (else `STANDARD`), provide filter buttons "
            f"`#btn-filter-all` and `#btn-filter-featured` (toggle class `.active`), update `#summary-bar` to `Showing <N> / <TOTAL>`, "
            f"and persist the selected filter (`'all'` or `'featured'`) under `localStorage` key `{storage_key}` so it restores across reload."
        )
        v2_js = f"""
(async function () {{
  const KEY = {json.dumps(storage_key)};
  const res = await fetch('api/data.json', {{ cache: 'no-store' }});
  const allRows = await res.json();
  let mode = localStorage.getItem(KEY) || 'all';
  const controls = document.getElementById('controls');
  controls.innerHTML = `<button id="btn-filter-all" class="ctrl-btn">All</button><button id="btn-filter-featured" class="ctrl-btn">Featured Only</button>`;
  const btnAll = document.getElementById('btn-filter-all');
  const btnFeat = document.getElementById('btn-filter-featured');
  const root = document.getElementById('list-root');
  const summary = document.getElementById('summary-bar');
  function render() {{
    btnAll.classList.toggle('active', mode === 'all');
    btnFeat.classList.toggle('active', mode === 'featured');
    const shown = mode === 'featured' ? allRows.filter(r => Number(r.is_featured) === 1) : allRows;
    summary.textContent = `Showing ${{shown.length}} / ${{allRows.length}}`;
    root.innerHTML = shown.map(r => {{
      const hi = Number(r.is_featured) === 1;
      return `<div class="item-row" data-id="${{r.item_id}}" data-featured="${{r.is_featured}}"><span class="item-title">${{r.title}}</span><span><span class="badge">${{r.grp}}</span> <span class="badge ${{hi ? 'hi' : ''}}">${{hi ? 'FEATURED' : 'STANDARD'}}</span></span></div>`;
    }}).join('');
  }}
  btnAll.addEventListener('click', () => {{ mode = 'all'; localStorage.setItem(KEY, mode); render(); }});
  btnFeat.addEventListener('click', () => {{ mode = 'featured'; localStorage.setItem(KEY, mode); render(); }});
  render();
  window.__APP_READY__ = true;
}})();
"""
        pass1_js = f"""
await new Promise(r => setTimeout(r, 350));
const initCount = document.querySelectorAll('.item-row').length;
const btn = document.getElementById('btn-filter-featured');
if (btn) btn.click();
await new Promise(r => setTimeout(r, 150));
const afterCount = document.querySelectorAll('.item-row').length;
const isFeaturedRow = el => el.dataset?.featured === '1' || Array.from(el.querySelectorAll('.badge')).some(b => /\\bFEATURED\\b/i.test(b.textContent || ''));
const featOnly = Array.from(document.querySelectorAll('.item-row')).every(isFeaturedRow);
const stored = localStorage.getItem({json.dumps(storage_key)});
return {{
  checks: {{
    app_ready: Boolean(window.__APP_READY__) || initCount > 0,
    initial_rows_loaded: initCount === __EXPECTED_TOTAL__,
    filtered_count_exact: afterCount === __EXPECTED_FILTERED__,
    only_featured_shown: featOnly && afterCount > 0,
    storage_saved: stored === 'featured',
    summary_updated: (document.getElementById('summary-bar')?.textContent || '').includes(`Showing ${{afterCount}} / ${{initCount}}`),
  }}
}};
"""
        pass2_js = f"""
await new Promise(r => setTimeout(r, 350));
const afterReloadCount = document.querySelectorAll('.item-row').length;
const featActive = Boolean(document.getElementById('btn-filter-featured')?.classList.contains('active'));
const isFeaturedRow = el => el.dataset?.featured === '1' || Array.from(el.querySelectorAll('.badge')).some(b => /\\bFEATURED\\b/i.test(b.textContent || ''));
const featOnly = Array.from(document.querySelectorAll('.item-row')).every(isFeaturedRow);
return {{
  checks: {{
    reload_persisted_filter: afterReloadCount === __EXPECTED_FILTERED__ && featOnly,
    reload_button_active: featActive,
    reload_storage_kept: localStorage.getItem({json.dumps(storage_key)}) === 'featured',
  }}
}};
"""
    elif pattern == "schema_join_rollup_sort":
        migration_sql = (
            f"CREATE TABLE group_weights (grp TEXT PRIMARY KEY, weight INTEGER NOT NULL);\n"
            + "\n".join(
                f"INSERT INTO group_weights (grp, weight) VALUES ({_sql_lit(g)}, {10 + 5 * (gi % 4)});"
                for gi, g in enumerate(ds["groups"])
            )
        )
        query_sql = (
            f"SELECT t.{group_col} AS grp, COUNT(*) AS item_count, "
            f"CAST(ROUND(AVG(t.{metric_col})) AS INTEGER) AS avg_metric, "
            f"gw.weight AS weight, COUNT(*) * gw.weight AS weighted_score "
            f"FROM {tbl} t JOIN group_weights gw ON gw.grp = t.{group_col} "
            f"GROUP BY t.{group_col}, gw.weight ORDER BY weighted_score DESC, grp ASC;"
        )
        task_spec = (
            f"1. SQLite Migration (`migration_sql`): Create table `group_weights(grp TEXT PRIMARY KEY, weight INTEGER NOT NULL)` "
            f"and insert weights `{[(g, 10 + 5 * (gi % 4)) for gi, g in enumerate(ds['groups'])]}`.\n"
            f"2. SQLite Query (`query_sql`): Join `{tbl}` with `group_weights` grouped by `{group_col}`, returning "
            f"`(grp, item_count, avg_metric, weight, weighted_score)` where `avg_metric = CAST(ROUND(AVG({metric_col})) AS INTEGER)` "
            f"and `weighted_score = COUNT(*) * gw.weight`, ordered by `weighted_score DESC, grp ASC`.\n"
            f"3. Frontend (`index.html`, `styles.css`, `app.js`): Render KPI rows `.item-row` with `data-group` & `data-score`, "
            f"provide `#btn-sort-toggle` flipping sort order (`'desc'` <-> `'asc'`), show `#summary-bar` as `Groups: <N> | Sort: <DIR>`, "
            f"and persist sort order under `localStorage` key `{storage_key}` across reload."
        )
        v2_js = f"""
(async function () {{
  const KEY = {json.dumps(storage_key)};
  const res = await fetch('api/data.json', {{ cache: 'no-store' }});
  const baseRows = await res.json();
  let dir = localStorage.getItem(KEY) || 'desc';
  document.getElementById('controls').innerHTML = `<button id="btn-sort-toggle" class="ctrl-btn">Toggle Sort Order</button>`;
  const btn = document.getElementById('btn-sort-toggle');
  const root = document.getElementById('list-root');
  const summary = document.getElementById('summary-bar');
  function render() {{
    btn.classList.toggle('active', dir === 'asc');
    const sorted = [...baseRows].sort((a, b) => dir === 'asc'
      ? (Number(a.weighted_score) - Number(b.weighted_score)) || a.grp.localeCompare(b.grp)
      : (Number(b.weighted_score) - Number(a.weighted_score)) || a.grp.localeCompare(b.grp));
    summary.textContent = `Groups: ${{sorted.length}} | Sort: ${{dir.toUpperCase()}}`;
    root.innerHTML = sorted.map(r => `<div class="item-row" data-group="${{r.grp}}" data-score="${{r.weighted_score}}"><span class="item-title">${{r.grp}} (${{r.item_count}} items)</span><span><span class="badge">avg ${{r.avg_metric}}</span> <span class="badge hi">score ${{r.weighted_score}}</span></span></div>`).join('');
  }}
  btn.addEventListener('click', () => {{ dir = dir === 'desc' ? 'asc' : 'desc'; localStorage.setItem(KEY, dir); render(); }});
  render();
  window.__APP_READY__ = true;
}})();
"""
        pass1_js = f"""
await new Promise(r => setTimeout(r, 350));
const rowMatchesGroup = (el, grp) => {{
  if (!el) return false;
  if (el.dataset && el.dataset.group) return el.dataset.group === grp;
  return (el.querySelector('.item-title')?.textContent || el.textContent || '').includes(grp);
}};
const initCount = document.querySelectorAll('.item-row').length;
const descMatch = rowMatchesGroup(document.querySelector('.item-row'), __EXPECTED_FIRST_DESC__);
document.getElementById('btn-sort-toggle')?.click();
await new Promise(r => setTimeout(r, 150));
const ascMatch = rowMatchesGroup(document.querySelector('.item-row'), __EXPECTED_FIRST_ASC__);
return {{
  checks: {{
    app_ready: Boolean(window.__APP_READY__) || initCount > 0,
    groups_loaded: document.querySelectorAll('.item-row').length === __EXPECTED_TOTAL__,
    desc_first_exact: descMatch,
    asc_first_exact: ascMatch,
    storage_saved: localStorage.getItem({json.dumps(storage_key)}) === 'asc',
  }}
}};
"""
        pass2_js = f"""
await new Promise(r => setTimeout(r, 350));
const rowMatchesGroup = (el, grp) => {{
  if (!el) return false;
  if (el.dataset && el.dataset.group) return el.dataset.group === grp;
  return (el.querySelector('.item-title')?.textContent || el.textContent || '').includes(grp);
}};
const reloadMatch = rowMatchesGroup(document.querySelector('.item-row'), __EXPECTED_FIRST_ASC__);
return {{
  checks: {{
    reload_persisted_sort: reloadMatch,
    reload_summary_asc: (document.getElementById('summary-bar')?.textContent || '').toUpperCase().includes('ASC'),
    reload_storage_kept: localStorage.getItem({json.dumps(storage_key)}) === 'asc',
  }}
}};
"""
    elif pattern == "schema_computed_status_pin":
        migration_sql = (
            f"ALTER TABLE {tbl} ADD COLUMN tier_label TEXT NOT NULL DEFAULT 'STANDARD';\n"
            f"UPDATE {tbl} SET tier_label = CASE "
            f"WHEN {metric_col} >= {threshold} THEN 'PREMIUM' "
            f"WHEN {group_col} = {_sql_lit(target_group)} THEN 'FOCUS' "
            f"ELSE 'STANDARD' END;"
        )
        query_sql = (
            f"SELECT {id_col} AS item_id, {title_col} AS title, {group_col} AS grp, "
            f"{metric_col} AS metric, tier_label "
            f"FROM {tbl} ORDER BY {id_col} ASC LIMIT 8;"
        )
        task_spec = (
            f"1. SQLite Migration (`migration_sql`): Add column `tier_label TEXT NOT NULL DEFAULT 'STANDARD'` to `{tbl}` and set "
            f"`'PREMIUM'` when `{metric_col} >= {threshold}`, `'FOCUS'` when `{group_col} = '{target_group}'`, else `'STANDARD'`.\n"
            f"2. SQLite Query (`query_sql`): Return first 8 rows with `(item_id, title, grp, metric, tier_label)` ordered by `{id_col} ASC`.\n"
            f"3. Frontend (`index.html`, `styles.css`, `app.js`): Render each row with a `.pin-btn` button (`data-pin-id`), "
            f"show pinned item count in `#summary-bar` as `Pinned: <P> / <N>`, add `.pinned` class to pinned `.item-row`, "
            f"and persist the JSON array of pinned `item_id`s in `localStorage` key `{storage_key}` across reload."
        )
        v2_js = f"""
(async function () {{
  const KEY = {json.dumps(storage_key)};
  const res = await fetch('api/data.json', {{ cache: 'no-store' }});
  const rows = await res.json();
  let pinned = new Set(JSON.parse(localStorage.getItem(KEY) || '[]').map(String));
  const root = document.getElementById('list-root');
  const summary = document.getElementById('summary-bar');
  document.getElementById('controls').innerHTML = `<span class="badge hi">Click Pin to bookmark across reload</span>`;
  function render() {{
    summary.textContent = `Pinned: ${{pinned.size}} / ${{rows.length}}`;
    root.innerHTML = rows.map(r => {{
      const isP = pinned.has(String(r.item_id));
      return `<div class="item-row ${{isP ? 'pinned' : ''}}" data-id="${{r.item_id}}" data-tier="${{r.tier_label}}"><span class="item-title">${{r.title}}</span><span><span class="badge ${{r.tier_label === 'PREMIUM' ? 'hi' : ''}}">${{r.tier_label}}</span> <button class="ctrl-btn pin-btn ${{isP ? 'active' : ''}}" data-pin-id="${{r.item_id}}">${{isP ? 'Pinned' : 'Pin'}}</button></span></div>`;
    }}).join('');
    root.querySelectorAll('.pin-btn').forEach(b => b.addEventListener('click', () => {{
      const id = String(b.dataset.pinId);
      if (pinned.has(id)) pinned.delete(id); else pinned.add(id);
      localStorage.setItem(KEY, JSON.stringify([...pinned]));
      render();
    }}));
  }}
  render();
  window.__APP_READY__ = true;
}})();
"""
        pass1_js = f"""
await new Promise(r => setTimeout(r, 350));
const initCount = document.querySelectorAll('.item-row').length;
const btns = document.querySelectorAll('.pin-btn');
if (btns.length >= 2) {{ btns[0].click(); btns[1].click(); }}
await new Promise(r => setTimeout(r, 150));
const pinnedEls = document.querySelectorAll('.item-row.pinned').length;
const saved = JSON.parse(localStorage.getItem({json.dumps(storage_key)}) || '[]');
return {{
  checks: {{
    app_ready: Boolean(window.__APP_READY__) || initCount > 0,
    rows_loaded: document.querySelectorAll('.item-row').length === __EXPECTED_TOTAL__,
    two_pinned: pinnedEls === 2,
    storage_saved: saved.length === 2,
    summary_updated: (document.getElementById('summary-bar')?.textContent || '').includes('Pinned: 2 /'),
  }}
}};
"""
        pass2_js = f"""
await new Promise(r => setTimeout(r, 350));
const pinnedEls = document.querySelectorAll('.item-row.pinned').length;
return {{
  checks: {{
    reload_persisted_pins: pinnedEls === 2,
    reload_summary_kept: (document.getElementById('summary-bar')?.textContent || '').includes('Pinned: 2 /'),
  }}
}};
"""
    elif pattern == "schema_window_rank_tab":
        migration_sql = (
            f"CREATE INDEX IF NOT EXISTS idx_{tbl}_metric ON {tbl}({metric_col} DESC);"
        )
        query_sql = (
            f"SELECT {id_col} AS item_id, {title_col} AS title, {group_col} AS grp, {metric_col} AS metric, "
            f"DENSE_RANK() OVER (ORDER BY {metric_col} DESC) AS rank_pos "
            f"FROM {tbl} ORDER BY rank_pos ASC, {id_col} ASC LIMIT 10;"
        )
        task_spec = (
            f"1. SQLite Migration (`migration_sql`): Create index `idx_{tbl}_metric` on `{tbl}({metric_col} DESC)`.\n"
            f"2. SQLite Query (`query_sql`): Use `DENSE_RANK() OVER (ORDER BY {metric_col} DESC) AS rank_pos` returning top 10 "
            f"`(item_id, title, grp, metric, rank_pos)` ordered by `rank_pos ASC, {id_col} ASC`.\n"
            f"3. Frontend (`index.html`, `styles.css`, `app.js`): Provide tab buttons `#tab-all` and `#tab-top3` (displaying rows with "
            f"`rank_pos <= 3`), render `#summary-bar` as `Tab: <TAB> | Rows: <N>`, and persist selected tab in `localStorage` key `{storage_key}`."
        )
        v2_js = f"""
(async function () {{
  const KEY = {json.dumps(storage_key)};
  const res = await fetch('api/data.json', {{ cache: 'no-store' }});
  const rows = await res.json();
  let tab = localStorage.getItem(KEY) || 'all';
  document.getElementById('controls').innerHTML = `<button id="tab-all" class="ctrl-btn">All Ranked</button><button id="tab-top3" class="ctrl-btn">Top 3 Only</button>`;
  const bAll = document.getElementById('tab-all');
  const bTop = document.getElementById('tab-top3');
  const root = document.getElementById('list-root');
  const summary = document.getElementById('summary-bar');
  function render() {{
    bAll.classList.toggle('active', tab === 'all');
    bTop.classList.toggle('active', tab === 'top3');
    const shown = tab === 'top3' ? rows.filter(r => Number(r.rank_pos) <= 3) : rows;
    summary.textContent = `Tab: ${{tab.toUpperCase()}} | Rows: ${{shown.length}}`;
    root.innerHTML = shown.map(r => `<div class="item-row" data-rank="${{r.rank_pos}}"><span class="item-title">#${{r.rank_pos}} ${{r.title}}</span><span><span class="badge">${{r.grp}}</span> <span class="badge hi">${{r.metric}}</span></span></div>`).join('');
  }}
  bAll.addEventListener('click', () => {{ tab = 'all'; localStorage.setItem(KEY, tab); render(); }});
  bTop.addEventListener('click', () => {{ tab = 'top3'; localStorage.setItem(KEY, tab); render(); }});
  render();
  window.__APP_READY__ = true;
}})();
"""
        pass1_js = f"""
await new Promise(r => setTimeout(r, 350));
const initCount = document.querySelectorAll('.item-row').length;
document.getElementById('tab-top3')?.click();
await new Promise(r => setTimeout(r, 150));
const shown = document.querySelectorAll('.item-row').length;
const isTop3Row = el => {{
  if (el.dataset && el.dataset.rank !== undefined && el.dataset.rank !== '') {{
    return Number(el.dataset.rank) <= 3;
  }}
  const m = (el.textContent || '').match(/(?:#|rank\\s*[:#]?\\s*)(\\d+)/i);
  return m ? (Number(m[1]) >= 1 && Number(m[1]) <= 3) : true;
}};
const allTop3 = Array.from(document.querySelectorAll('.item-row')).every(isTop3Row);
return {{
  checks: {{
    app_ready: Boolean(window.__APP_READY__) || initCount > 0,
    top3_filtered_exact: shown === __EXPECTED_TOP3__ && allTop3,
    storage_saved: localStorage.getItem({json.dumps(storage_key)}) === 'top3',
  }}
}};
"""
        pass2_js = f"""
await new Promise(r => setTimeout(r, 350));
const shown = document.querySelectorAll('.item-row').length;
return {{
  checks: {{
    reload_persisted_tab: shown === __EXPECTED_TOP3__,
    reload_tab_active: Boolean(document.getElementById('tab-top3')?.classList.contains('active')) || (document.getElementById('summary-bar')?.textContent || '').toUpperCase().includes('TOP3'),
  }}
}};
"""
    elif pattern == "schema_trigger_audit_inline_edit":
        # EVAL UNSEEN COMPOSITIONAL PATTERN 1: SQLite TRIGGER + Audit Log + Inline Note Edit Persistence!
        bump = 5 + (variant_idx % 4)
        migration_sql = (
            f"CREATE TABLE metric_audit (audit_id INTEGER PRIMARY KEY AUTOINCREMENT, item_id INTEGER NOT NULL, old_val INTEGER NOT NULL, new_val INTEGER NOT NULL);\n"
            f"CREATE TRIGGER trg_audit_{tbl} AFTER UPDATE OF {metric_col} ON {tbl} BEGIN "
            f"INSERT INTO metric_audit (item_id, old_val, new_val) VALUES (OLD.{id_col}, OLD.{metric_col}, NEW.{metric_col}); END;\n"
            f"UPDATE {tbl} SET {metric_col} = {metric_col} + {bump} WHERE {group_col} = {_sql_lit(target_group)};"
        )
        query_sql = (
            f"SELECT t.{id_col} AS item_id, t.{title_col} AS title, t.{group_col} AS grp, t.{metric_col} AS metric, "
            f"COALESCE(a.audit_cnt, 0) AS audit_cnt "
            f"FROM {tbl} t LEFT JOIN (SELECT item_id, COUNT(*) AS audit_cnt FROM metric_audit GROUP BY item_id) a "
            f"ON a.item_id = t.{id_col} ORDER BY audit_cnt DESC, t.{id_col} ASC LIMIT 8;"
        )
        task_spec = (
            f"1. SQLite Migration (`migration_sql`): Create `metric_audit(audit_id INTEGER PRIMARY KEY AUTOINCREMENT, item_id INTEGER NOT NULL, old_val INTEGER NOT NULL, new_val INTEGER NOT NULL)` "
            f"and `AFTER UPDATE OF {metric_col}` trigger `trg_audit_{tbl}` logging `(OLD.{id_col}, OLD.{metric_col}, NEW.{metric_col})`, "
            f"then execute `UPDATE {tbl} SET {metric_col} = {metric_col} + {bump} WHERE {group_col} = '{target_group}'`.\n"
            f"2. SQLite Query (`query_sql`): Left-join `{tbl}` with per-item `COUNT(*)` from `metric_audit`, returning top 8 "
            f"`(item_id, title, grp, metric, audit_cnt)` ordered by `audit_cnt DESC, {id_col} ASC`.\n"
            f"3. Frontend (`index.html`, `styles.css`, `app.js`): Render each row with `.audit-badge` (`audit:<audit_cnt>`), "
            f"provide `#note-input` and `#btn-save-note` that attaches a review tag to the first audited row and displays it in `.row-note`, "
            f"and persist the notes map in `localStorage` key `{storage_key}` so both backend audit counts and saved inline note merge cleanly across reload."
        )
        v2_js = f"""
(async function () {{
  const KEY = {json.dumps(storage_key)};
  const res = await fetch('api/data.json', {{ cache: 'no-store' }});
  const rows = await res.json();
  let notes = JSON.parse(localStorage.getItem(KEY) || '{{}}');
  document.getElementById('controls').innerHTML = `<input id="note-input" type="text" placeholder="Add audit note..." style="padding:6px 8px;border:1px solid #cbd5e1;border-radius:6px;font-size:13px;" /><button id="btn-save-note" class="ctrl-btn">Save Note</button>`;
  const inp = document.getElementById('note-input');
  const btn = document.getElementById('btn-save-note');
  const root = document.getElementById('list-root');
  const summary = document.getElementById('summary-bar');
  function render() {{
    const audited = rows.filter(r => Number(r.audit_cnt) > 0).length;
    summary.textContent = `Audited: ${{audited}} | Notes: ${{Object.keys(notes).length}}`;
    root.innerHTML = rows.map(r => {{
      const note = notes[String(r.item_id)] || '';
      return `<div class="item-row" data-id="${{r.item_id}}" data-audit="${{r.audit_cnt}}"><span class="item-title">${{r.title}} <em class="row-note">${{note}}</em></span><span><span class="badge">${{r.grp}}</span> <span class="badge audit-badge ${{Number(r.audit_cnt) > 0 ? 'hi' : ''}}">audit:${{r.audit_cnt}}</span></span></div>`;
    }}).join('');
  }}
  btn.addEventListener('click', () => {{
    const txt = (inp.value || '').trim();
    if (!txt || !rows.length) return;
    notes[String(rows[0].item_id)] = txt;
    localStorage.setItem(KEY, JSON.stringify(notes));
    inp.value = '';
    render();
  }});
  render();
  window.__APP_READY__ = true;
}})();
"""
        pass1_js = f"""
await new Promise(r => setTimeout(r, 350));
const initCount = document.querySelectorAll('.item-row').length;
const inp = document.getElementById('note-input');
if (inp) inp.value = 'verified-trigger-ok';
document.getElementById('btn-save-note')?.click();
await new Promise(r => setTimeout(r, 150));
const noteTxt = document.querySelector('.row-note')?.textContent || '';
const isAuditedRow = el => {{
  if (Number(el.dataset?.audit) > 0) return true;
  const badgeTxt = el.querySelector('.audit-badge')?.textContent || '';
  const m = badgeTxt.match(/audit\\s*:\\s*(\\d+)/i);
  return Boolean(m && Number(m[1]) > 0);
}};
const audited = Array.from(document.querySelectorAll('.item-row')).filter(isAuditedRow).length;
return {{
  checks: {{
    app_ready: Boolean(window.__APP_READY__) || initCount > 0,
    audited_rows_exact: audited === __EXPECTED_AUDITED__,
    note_rendered: noteTxt.includes('verified-trigger-ok'),
    storage_saved: (localStorage.getItem({json.dumps(storage_key)}) || '').includes('verified-trigger-ok'),
  }}
}};
"""
        pass2_js = f"""
await new Promise(r => setTimeout(r, 350));
const noteTxt = document.querySelector('.row-note')?.textContent || '';
const isAuditedRow = el => {{
  if (Number(el.dataset?.audit) > 0) return true;
  const badgeTxt = el.querySelector('.audit-badge')?.textContent || '';
  const m = badgeTxt.match(/audit\\s*:\\s*(\\d+)/i);
  return Boolean(m && Number(m[1]) > 0);
}};
const audited = Array.from(document.querySelectorAll('.item-row')).filter(isAuditedRow).length;
return {{
  checks: {{
    reload_persisted_note: noteTxt.includes('verified-trigger-ok'),
    reload_audited_intact: audited === __EXPECTED_AUDITED__,
  }}
}};
"""
    else:
        # EVAL UNSEEN COMPOSITIONAL PATTERN 2: `schema_cte_pivot_multifilter_theme`
        migration_sql = (
            f"ALTER TABLE {tbl} ADD COLUMN high_flag INTEGER NOT NULL DEFAULT 0;\n"
            f"UPDATE {tbl} SET high_flag = CASE WHEN {metric_col} >= {threshold} THEN 1 ELSE 0 END;"
        )
        query_sql = (
            f"WITH base AS (SELECT {group_col} AS grp, {metric_col} AS metric, high_flag FROM {tbl}), "
            f"agg AS (SELECT grp, COUNT(*) AS total_cnt, SUM(high_flag) AS hi_cnt, "
            f"SUM(CASE WHEN high_flag = 0 THEN 1 ELSE 0 END) AS lo_cnt, "
            f"MAX(metric) AS max_metric FROM base GROUP BY grp) "
            f"SELECT grp, total_cnt, hi_cnt, lo_cnt, max_metric FROM agg ORDER BY hi_cnt DESC, grp ASC;"
        )
        task_spec = (
            f"1. SQLite Migration (`migration_sql`): Add `high_flag INTEGER NOT NULL DEFAULT 0` to `{tbl}` and set `1` where `{metric_col} >= {threshold}`.\n"
            f"2. SQLite Query (`query_sql`): Use a chained `WITH base AS (...), agg AS (...)` CTE computing conditional pivot counts "
            f"`(grp, total_cnt, hi_cnt, lo_cnt, max_metric)` ordered by `hi_cnt DESC, grp ASC`.\n"
            f"3. Frontend (`index.html`, `styles.css`, `app.js`): Render pivot rows `.item-row`, provide BOTH a focus filter button "
            f"`#btn-focus-grp` (filtering to `{target_group}`) AND a layout density toggle `#btn-compact` (toggling `.compact` on `#list-root`), "
            f"and persist BOTH `{{\"focus\": bool, \"compact\": bool}}` in `localStorage` key `{storage_key}` across reload."
        )
        v2_js = f"""
(async function () {{
  const KEY = {json.dumps(storage_key)};
  const FOCUS_GRP = {json.dumps(target_group)};
  const res = await fetch('api/data.json', {{ cache: 'no-store' }});
  const rows = await res.json();
  let st = Object.assign({{ focus: false, compact: false }}, JSON.parse(localStorage.getItem(KEY) || '{{}}'));
  document.getElementById('controls').innerHTML = `<button id="btn-focus-grp" class="ctrl-btn">Focus: ${{FOCUS_GRP}}</button><button id="btn-compact" class="ctrl-btn">Compact Mode</button>`;
  const bF = document.getElementById('btn-focus-grp');
  const bC = document.getElementById('btn-compact');
  const root = document.getElementById('list-root');
  const summary = document.getElementById('summary-bar');
  function render() {{
    bF.classList.toggle('active', Boolean(st.focus));
    bC.classList.toggle('active', Boolean(st.compact));
    root.classList.toggle('compact', Boolean(st.compact));
    const shown = st.focus ? rows.filter(r => r.grp === FOCUS_GRP) : rows;
    summary.textContent = `Pivot Groups: ${{shown.length}} | Density: ${{st.compact ? 'COMPACT' : 'NORMAL'}}`;
    root.innerHTML = shown.map(r => `<div class="item-row" data-group="${{r.grp}}"><span class="item-title">${{r.grp}}</span><span><span class="badge hi">hi:${{r.hi_cnt}}</span> <span class="badge">lo:${{r.lo_cnt}}</span> <span class="badge">max:${{r.max_metric}}</span></span></div>`).join('');
  }}
  bF.addEventListener('click', () => {{ st.focus = !st.focus; localStorage.setItem(KEY, JSON.stringify(st)); render(); }});
  bC.addEventListener('click', () => {{ st.compact = !st.compact; localStorage.setItem(KEY, JSON.stringify(st)); render(); }});
  render();
  window.__APP_READY__ = true;
}})();
"""
        pass1_js = f"""
await new Promise(r => setTimeout(r, 350));
const initCount = document.querySelectorAll('.item-row').length;
document.getElementById('btn-focus-grp')?.click();
document.getElementById('btn-compact')?.click();
await new Promise(r => setTimeout(r, 150));
const shown = document.querySelectorAll('.item-row').length;
const firstRow = document.querySelector('.item-row');
const focusMatches = Boolean(firstRow) && (
  firstRow.dataset?.group
    ? firstRow.dataset.group === {json.dumps(target_group)}
    : (firstRow.querySelector('.item-title')?.textContent || firstRow.textContent || '').includes({json.dumps(target_group)})
);
const isCompact = document.getElementById('list-root')?.classList.contains('compact');
const st = JSON.parse(localStorage.getItem({json.dumps(storage_key)}) || '{{}}');
return {{
  checks: {{
    app_ready: Boolean(window.__APP_READY__) || initCount > 0,
    focus_filtered_one: shown === 1 && focusMatches,
    compact_enabled: Boolean(isCompact),
    both_persisted: Boolean(st.focus && st.compact),
  }}
}};
"""
        pass2_js = f"""
await new Promise(r => setTimeout(r, 350));
const shown = document.querySelectorAll('.item-row').length;
const firstRow = document.querySelector('.item-row');
const focusMatches = Boolean(firstRow) && (
  firstRow.dataset?.group
    ? firstRow.dataset.group === {json.dumps(target_group)}
    : (firstRow.querySelector('.item-title')?.textContent || firstRow.textContent || '').includes({json.dumps(target_group)})
);
const isCompact = document.getElementById('list-root')?.classList.contains('compact');
return {{
  checks: {{
    reload_focus_kept: shown === 1 && focusMatches,
    reload_compact_kept: Boolean(isCompact),
  }}
}};
"""

    return {
        "v1_query_sql": v1_query_sql,
        "v1_files": {"index.html": v1_html, "styles.css": v1_css, "app.js": v1_js},
        "migration_sql": migration_sql,
        "query_sql": query_sql,
        "v2_files": {"index.html": v1_html, "styles.css": v1_css, "app.js": v2_js},
        "task_spec": task_spec,
        "pass1_js_template": pass1_js,
        "pass2_js_template": pass2_js,
    }


def _run_track2_chrome_verify(
    files: dict[str, str],
    vendor_css: str,
    api_data_rows: list[dict[str, Any]],
    pass1_js: str,
    pass2_js: str,
    target_png: Path | None,
    *,
    save_screenshot_to: Path | None = None,
    width: int = 720,
    height: int = 480,
    min_ssim: float = 0.88,
    min_text_f1: float = 0.90,
    expected_visible_text: str | None = None,
) -> dict[str, Any]:
    """Serve multi-file app + live `api/data.json` over HTTP (`Cache-Control: no-store`) and verify 2-pass Chrome reload + SSIM."""
    with tempfile.TemporaryDirectory(prefix="w29c_web_") as td:
        td_p = Path(td)
        app_dir = td_p / "app"
        (app_dir / "api").mkdir(parents=True, exist_ok=True)
        (app_dir / "vendor.css").write_text(vendor_css, encoding="utf-8")
        (app_dir / "api" / "data.json").write_text(json.dumps(api_data_rows), encoding="utf-8")
        for fn in ("index.html", "styles.css", "app.js"):
            if fn not in files or not isinstance(files[fn], str) or not files[fn].strip():
                return {"passed": False, "error": f"missing required file {fn}"}
            (app_dir / fn).write_text(files[fn], encoding="utf-8")

        # 1. Clean initial visual screenshot
        shot_path = save_screenshot_to if save_screenshot_to is not None else (td_p / "cand.png")
        w23c.render_multifile_dir_to_png(app_dir, shot_path, width=width, height=height, virtual_time_ms=1400)

        # 2. Live 2-pass interactive DOM + reload persistence check in headless Chrome 133
        dom_dir = td_p / "dom_app"
        shutil.copytree(app_dir, dom_dir)
        profile_dir = td_p / "chrome_profile"
        srv, port = w23c._start_ephemeral_server(dom_dir)
        console_errors: list[str] = []
        try:
            (dom_dir / "index.html").write_text(
                w23c._inject_test_harness(
                    files["index.html"],
                    "const __r = await (async () => {\n" + pass1_js + "\n})();\n"
                    "return Object.assign({ visible_text: (document.body.innerText || '').trim() }, __r || {});",
                ),
                encoding="utf-8",
            )
            res1 = w23c._run_chrome_dump_url(
                f"http://127.0.0.1:{port}/index.html?pass=1", profile_dir, width=width, height=height, virtual_time_ms=2600
            )
            console_errors.extend(str(e) for e in (res1.get("console_errors") or []))
            if not res1.get("ok"):
                return {"passed": False, "error": f"pass1 chrome failed: {res1.get('error')}", "console_errors": console_errors}

            (dom_dir / "index.html").write_text(
                w23c._inject_test_harness(files["index.html"], pass2_js), encoding="utf-8"
            )
            res2 = w23c._run_chrome_dump_url(
                f"http://127.0.0.1:{port}/index.html?pass=2", profile_dir, width=width, height=height, virtual_time_ms=2400
            )
            console_errors.extend(str(e) for e in (res2.get("console_errors") or []))
            if not res2.get("ok"):
                return {"passed": False, "error": f"pass2 reload chrome failed: {res2.get('error')}", "console_errors": console_errors}
        finally:
            srv.shutdown()
            srv.server_close()

        checks1 = dict((res1.get("data") or {}).get("checks") or {})
        checks2 = dict((res2.get("data") or {}).get("checks") or {})
        all_checks = {f"p1_{k}": bool(v) for k, v in checks1.items()}
        all_checks.update({f"p2_{k}": bool(v) for k, v in checks2.items()})
        failed_checks = [k for k, v in all_checks.items() if not v]

        ssim = 1.0
        if target_png is not None and target_png.is_file():
            with Image.open(target_png) as im_t, Image.open(shot_path) as im_c:
                ssim = float(w23.compute_ssim(np.asarray(im_t.convert("RGB")), np.asarray(im_c.convert("RGB"))))

        # Extract visible text from pass1 DOM dump
        vis_text = str((res1.get("data") or {}).get("visible_text") or "")
        text_f1 = 1.0
        if expected_visible_text is not None and expected_visible_text.strip():
            etoks = Counter(re.findall(r"[a-z0-9]+", expected_visible_text.lower()))
            atoks = Counter(re.findall(r"[a-z0-9]+", vis_text.lower()))
            inter = sum((etoks & atoks).values())
            denom = sum(etoks.values()) + sum(atoks.values())
            text_f1 = float((2.0 * inter / denom) if denom > 0 else 1.0)

        passed = (
            len(all_checks) >= 4
            and len(checks1) >= 2
            and len(checks2) >= 2
            and len(failed_checks) == 0
            and len(console_errors) == 0
            and ssim >= min_ssim
            and text_f1 >= min_text_f1
        )
        return {
            "passed": passed,
            "ssim": round(ssim, 4),
            "text_f1": round(text_f1, 4),
            "checks": all_checks,
            "failed_checks": failed_checks,
            "console_errors": console_errors,
            "visible_text": vis_text,
        }


def build_track2_rows(split: str, count: int, existing_eval: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Build Track 2 (`comp-db-backend-browser-reload`): 54 train / 18 eval rows."""
    datasets = _load_real_oss_sqlite_datasets(split)
    css_list = _load_real_oss_css_frameworks(split, existing_eval)
    img_dir = ASSETS_DIR / "track2_fullstack" / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    patterns = (
        [
            "schema_col_filter_persist",
            "schema_join_rollup_sort",
            "schema_computed_status_pin",
            "schema_window_rank_tab",
        ]
        if split == "train"
        else [
            "schema_trigger_audit_inline_edit",
            "schema_cte_pivot_multifilter_theme",
        ]
    )
    accents = ["#2563eb", "#0f766e", "#b45309", "#7c3aed", "#be123c", "#15803d"]

    jobs: list[dict[str, Any]] = []
    for i in range(count):
        ds = datasets[i % len(datasets)]
        css_fw = css_list[i % len(css_list)]
        pat = patterns[i % len(patterns)]
        accent = accents[i % len(accents)]
        target_group = ds["groups"][(i // len(datasets)) % len(ds["groups"])]
        thr_delta = ((i % 5) - 2) * (15000 if ds["name"] == "chinook_tracks" else (200 if ds["name"] == "northwind_products" else 8))
        # Compute a guaranteed non-degenerate threshold from the real dataset's metric distribution
        ok_m, m_rows, _ = _run_sqlite3_cli_json(
            ds["base_sql"],
            "",
            f"SELECT {ds['metric_col']} AS m FROM {ds['table']} ORDER BY {ds['metric_col']} DESC;",
        )
        m_vals = [int(r["m"]) for r in m_rows] if ok_m else [int(ds["threshold_default"])]
        pick_rank = min(len(m_vals) - 2, max(2, 3 + (i % 4)))
        threshold = int(m_vals[pick_rank]) if len(m_vals) > 4 else max(10, int(ds["threshold_default"] + thr_delta))
        # Avoid ties putting >=10 rows at or above threshold
        if sum(1 for v in m_vals if v >= threshold) >= 9:
            threshold = int(m_vals[2]) + 1
            if sum(1 for v in m_vals if v >= threshold) == 0:
                threshold = int(m_vals[2])
        jobs.append({
            "idx": i,
            "ds": ds,
            "css_fw": css_fw,
            "pattern": pat,
            "accent": accent,
            "target_group": target_group,
            "threshold": threshold,
        })

    def _build_one(job: dict[str, Any]) -> dict[str, Any]:
        i = job["idx"]
        ds = job["ds"]
        css_fw = job["css_fw"]
        pat = job["pattern"]
        row_id = f"w29c_t2_fs_{split}_{i:02d}_{ds['name']}_{pat}"
        storage_key = f"w29c_state_{split}_{i:02d}"

        bundle = _build_track2_app_bundle(
            pat, ds, job["accent"], storage_key, job["target_group"], job["threshold"], i
        )
        ok_sql, gt_rows, sql_err = _run_sqlite3_cli_json(
            ds["base_sql"], bundle["migration_sql"], bundle["query_sql"]
        )
        assert ok_sql and len(gt_rows) >= 2, f"SQLite gold failed for {row_id}: {sql_err}"

        # Populate exact dynamic expectations into pass1/pass2 harnesses from real sqlite3 results!
        p1 = bundle["pass1_js_template"]
        p2 = bundle["pass2_js_template"]
        replacements = {
            "__EXPECTED_TOTAL__": str(len(gt_rows)),
            "__EXPECTED_FILTERED__": str(sum(1 for r in gt_rows if int(r.get("is_featured", 0)) == 1)),
            "__EXPECTED_FIRST_DESC__": json.dumps(str(gt_rows[0].get("grp", ""))),
            "__EXPECTED_FIRST_ASC__": json.dumps(str(sorted(gt_rows, key=lambda r: (int(r.get("weighted_score", 0)), str(r.get("grp", ""))))[0].get("grp", ""))),
            "__EXPECTED_TOP3__": str(sum(1 for r in gt_rows if int(r.get("rank_pos", 99)) <= 3)),
            "__EXPECTED_AUDITED__": str(sum(1 for r in gt_rows if int(r.get("audit_cnt", 0)) > 0)),
        }
        for k, v in replacements.items():
            p1 = p1.replace(k, v)
            p2 = p2.replace(k, v)

        # Verify featured count > 0 for schema_col_filter_persist
        if pat == "schema_col_filter_persist":
            feat_cnt = sum(1 for r in gt_rows if int(r.get("is_featured", 0)) == 1)
            assert feat_cnt > 0 and feat_cnt < len(gt_rows), f"Degenerate featured count {feat_cnt}/{len(gt_rows)} in {row_id}"

        target_png = img_dir / f"{row_id}__target.png"
        ver = _run_track2_chrome_verify(
            bundle["v2_files"],
            css_fw["css_text"],
            gt_rows,
            p1,
            p2,
            target_png=None,
            save_screenshot_to=target_png,
        )
        assert ver["passed"], f"Track 2 gold Chrome verification failed for {row_id}: {ver}"

        gold_obj = {
            "migration_sql": bundle["migration_sql"],
            "query_sql": bundle["query_sql"],
            "files": bundle["v2_files"],
        }
        user_prompt = (
            f"Coordinated Full-Stack SQLite + Browser Reload Upgrade (`{pat}`)\n"
            f"Real OSS SQLite repo: `{ds['repo']}` (`{ds['oss_file']}`)\n"
            f"Real OSS CSS framework (`vendor.css`): `{css_fw['repo']}` (`{css_fw['oss_file']}`)\n"
            f"Image 1 shows the target initial rendered layout at 720x480.\n\n"
            f"### Base SQLite Schema & Seed (`base.sql`)\n```sql\n{ds['base_sql']}\n```\n\n"
            f"### Existing v1 Query (`query.sql`)\n```sql\n{bundle['v1_query_sql']}\n```\n\n"
            f"### Existing v1 Frontend (`index.html`, `styles.css`, `app.js`)\n"
            f"```json\n{json.dumps(bundle['v1_files'], indent=2)}\n```\n\n"
            f"### Required Coordinated v2 Upgrade\n{bundle['task_spec']}\n\n"
            f"Return ONLY strict JSON with keys `migration_sql`, `query_sql`, and `files` (`index.html`, `styles.css`, `app.js`)."
        )
        messages = [
            {"role": "system", "content": TRACK2_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": _to_repo_rel(target_png)},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Coordinating SQLite schema migration and frontend state persistence for `{pat}` on `{ds['repo']}` + `{css_fw['repo']}`. "
                            f"First I write `migration_sql` and `query_sql` so `sqlite3 -json` emits exact rows matching the target backend contract ({len(gt_rows)} rows). "
                            f"Next I update `app.js` to fetch `api/data.json` with `cache: 'no-store'`, render the new badges/controls, and persist state in `localStorage['{storage_key}']` across browser reload."
                        ),
                    },
                    {"type": "text", "text": json.dumps(gold_obj, indent=2)},
                ],
            },
        ]

        verifier = {
            "kind": "comp_db_browser_reload",
            "base_sql": ds["base_sql"],
            "expected_sql_rows": gt_rows,
            "vendor_css": css_fw["css_text"],
            "target_png": _to_repo_rel(target_png),
            "expected_visible_text": ver["visible_text"],
            "pass1_js": p1,
            "pass2_js": p2,
            "width": 720,
            "height": 480,
            "min_ssim": 0.88,
            "min_text_f1": 0.90,
            "storage_key": storage_key,
            "v1_query_sql": bundle["v1_query_sql"],
            "v1_files": bundle["v1_files"],
            "gold_checks": ver["checks"],
        }
        return _make_row(
            row_id=row_id,
            split=split,
            track="comp-db-backend-browser-reload",
            subtask="sqlite_backend_browser_reload",
            compositional_pattern=pat,
            oss_repos=[ds["repo"], css_fw["repo"]],
            oss_license=f"{ds['license']} / {css_fw['license']}",
            oss_file=f"{ds['oss_file']} + {css_fw['oss_file']}",
            messages=messages,
            verifier=verifier,
        )

    rows_by_idx: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_build_one, j): j["idx"] for j in jobs}
        for fut in as_completed(futs):
            idx = futs[fut]
            rows_by_idx[idx] = fut.result()
    return [rows_by_idx[i] for i in range(count)]


# ---------------------------------------------------------------------------
# TRACK 3: `comp-midrun-resume-whatif` (66 train / 21 eval)
#   3A: Stateful FS/CLI Resume & What-If (`midrun_fs_cli_whatif`, 22 train / 7 eval)
#   3B: `gdb` / `x86-64 -O2` Mid-Function Register Checkpoint Resume (`midrun_gdb_x86_resume`, 22 train / 7 eval)
#   3C: `iverilog` VCD Mid-Simulation Cycle t=k Resume (`midrun_iverilog_vcd_resume`, 22 train / 7 eval)
# ---------------------------------------------------------------------------

TRACK3_FS_SYSTEM_PROMPT = (
    "You are an expert systems execution and causal state-analysis engineer. "
    "Given a real OSS multi-step bash/python/jq/sqlite workflow paused mid-execution at checkpoint t=k, "
    "the exact intermediate filesystem & data snapshot at t=k, the remaining continuation commands (t=k+1..T), "
    "and a counterfactual ('what-if') state intervention applied at t=k, predict BOTH:\n"
    "1. `baseline`: exact final `stdout` and `world_state` resuming untouched from checkpoint t=k, AND\n"
    "2. `whatif`: exact counterfactual final `stdout` and `world_state` resuming after the intervention at t=k.\n"
    "Return ONLY strict JSON (exact integers, no `NaN`/`Infinity`, no `<tool_call>`)."
)

TRACK3_GDB_SYSTEM_PROMPT = (
    "You are an expert x86-64 `-O2` systems reverse-engineering and debugger engineer. "
    "Given the real `gcc -O2` Intel-syntax disassembly of a compiled OSS C function paused at a mid-function "
    "`gdb` breakpoint label on hit k, the exact register/flag/memory snapshot at checkpoint hit k, and a "
    "counterfactual `gdb` register mutation (`set $<reg> = <new_val>`) applied before continuing execution, "
    "predict BOTH the baseline return value and the counterfactual return value.\n"
    "Return ONLY strict JSON (exact integers, no `NaN`/`Infinity`, no `<tool_call>`): "
    "`{\"baseline_rax\": int, \"baseline_rax_hex\": \"0x...\", \"whatif_rax\": int, \"whatif_rax_hex\": \"0x...\", \"delta_rax\": int}`."
)

TRACK3_RTL_SYSTEM_PROMPT = (
    "You are an expert Verilog RTL simulation and hardware verification engineer. "
    "Given a real OSS Verilog RTL module, its exact VCD signal snapshot (inputs, outputs, and internal registers) "
    "at clock cycle t=k, the subsequent baseline input stimulus cycles t=k+1..k+m, and a counterfactual ('what-if') "
    "input stimulus override starting at cycle t=k+1, trace the cycle-accurate RTL execution and predict BOTH "
    "the baseline and counterfactual output waveforms.\n"
    "Return ONLY strict JSON (exact integers/bitstrings, no `NaN`/`Infinity`, no `<tool_call>`): "
    "`{\"checkpoint_cycle\": int, \"baseline_cycles\": [...], \"whatif_cycles\": [...], \"final_baseline\": {...}, \"final_whatif\": {...}}`."
)


# ---- 3A: Stateful FS/CLI Resume & What-If ----------------------------------

def _harvest_cli_oss_snippets(split: str, existing_eval: set[str]) -> list[dict[str, Any]]:
    """Harvest real OSS files/excerpts from strictly disjoint CLI/Python/Bash/SQLite repos."""
    items: list[dict[str, Any]] = []
    if split == "train":
        sources = [
            ("pallets/click", "BSD-3-Clause", CLONE_ROOT / "train/cli/pallets__click/src/click/formatting.py", "python"),
            ("pallets/click", "BSD-3-Clause", CLONE_ROOT / "train/cli/pallets__click/src/click/termui.py", "python"),
            ("pallets/click", "BSD-3-Clause", CLONE_ROOT / "train/cli/pallets__click/src/click/utils.py", "python"),
            ("pallets/click", "BSD-3-Clause", CLONE_ROOT / "train/cli/pallets__click/.devcontainer/on-create-command.sh", "bash"),
            ("simonw/sqlite-utils", "Apache-2.0", CLONE_ROOT / "train/sql/simonw__sqlite-utils/sqlite_utils/cli.py", "python"),
            ("simonw/sqlite-utils", "Apache-2.0", CLONE_ROOT / "train/sql/simonw__sqlite-utils/sqlite_utils/db.py", "python"),
            ("simonw/sqlite-utils", "Apache-2.0", CLONE_ROOT / "train/sql/simonw__sqlite-utils/sqlite_utils/recipes.py", "python"),
            ("lerocha/chinook-database", "MIT", CLONE_ROOT / "train/sql/lerocha__chinook-database/ChinookDatabase/DataSources/Chinook_Sqlite.sql", "sql"),
        ]
    else:
        sources = [
            ("simonw/datasette", "Apache-2.0", CLONE_ROOT / "eval/sql/simonw__datasette/datasette/cli.py", "python"),
            ("simonw/datasette", "Apache-2.0", CLONE_ROOT / "eval/sql/simonw__datasette/datasette/database.py", "python"),
            ("simonw/datasette", "Apache-2.0", CLONE_ROOT / "eval/sql/simonw__datasette/datasette/app.py", "python"),
            ("jaraco/path", "MIT", CLONE_ROOT / "eval/cli/jaraco__path/path/classes.py", "python"),
            ("jaraco/path", "MIT", CLONE_ROOT / "eval/cli/jaraco__path/path/__init__.py", "python"),
            ("dylanaraps/neofetch", "MIT", CLONE_ROOT / "eval/cli/dylanaraps__neofetch/neofetch", "bash"),
            ("bradleygrant/sakila-sqlite3", "BSD-3-Clause", CLONE_ROOT / "eval/sql/bradleygrant__sakila-sqlite3/source/sqlite-sakila-schema.sql", "sql"),
        ]
    for repo, lic, path, kind in sources:
        assert _normalize_repo_name(repo) not in existing_eval, f"CLI repo overlap: {repo}"
        if path.is_file():
            raw_lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            code_lines = [ln for ln in raw_lines if len(ln) >= 16 and not ln.startswith(("#", "--", "//", "/*", "*"))]
            comment_lines = [ln for ln in raw_lines if ln.startswith(("#", "--", "//"))]
            # Interleave real code lines + a few comment lines so filtering/thresholds are always active & non-degenerate
            mixed = code_lines[:35] + comment_lines[:5]
            if len(code_lines) >= 6:
                items.append({
                    "repo": repo,
                    "license": lic,
                    "oss_file": path.name,
                    "kind": kind,
                    "sample_lines": mixed,
                })
    assert len(items) >= 5, f"Expected >=5 OSS CLI files for {split}, got {len(items)}"
    return items


def _run_fs_cli_phase(workdir: Path, script: str) -> tuple[str, dict[str, Any]]:
    cp = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"FS/CLI phase failed (rc={cp.returncode}): {cp.stderr.strip()}")
    world: dict[str, Any] = {}
    for p in sorted(workdir.rglob("*")):
        if p.is_file() and not p.name.endswith(".db") and not p.name.endswith(".sh"):
            rel = p.relative_to(workdir).as_posix()
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if rel.endswith(".json"):
                try:
                    world[rel] = strict_json_loads(txt)
                    continue
                except Exception:
                    pass
            world[rel] = txt
    # Also capture any sqlite3 table snapshots if state.db exists
    dbp = workdir / "state.db"
    if dbp.is_file():
        cp_db = subprocess.run(
            [SQLITE3_BIN, "-json", str(dbp), "SELECT * FROM items ORDER BY id ASC;"],
            capture_output=True, text=True, timeout=10,
        )
        if cp_db.returncode == 0 and cp_db.stdout.strip():
            world["state.db:items"] = strict_json_loads(cp_db.stdout.strip())
    return cp.stdout.strip(), world


def build_track3a_fs_cli_rows(split: str, count: int, existing_eval: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Build Track 3A (`midrun_fs_cli_whatif`): 22 train / 7 eval real OSS stateful FS/CLI resume + what-if rows."""
    oss_items = _harvest_cli_oss_snippets(split, existing_eval)
    rows: list[dict[str, Any]] = []

    for i in range(count):
        src = oss_items[i % len(oss_items)]
        # Build real data records directly extracted from real OSS file lines (identifiers, lengths, hashes)
        real_records: list[dict[str, Any]] = []
        for li, ln in enumerate(src["sample_lines"][:10], 1):
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ln)
            key = toks[0] if toks else f"line_{li}"
            real_records.append({
                "id": li,
                "symbol": key[:20],
                "len": len(ln),
                "toks": len(toks),
                "is_comment": 1 if ln.lstrip().startswith(("#", "--", "//")) else 0,
            })

        threshold = 22 + (i % 5) * 6
        bonus = 3 + (i % 4) * 2
        target_id = 2 + (i % 5)

        if split == "train":
            mode = i % 3
            if mode == 0:
                pattern = "cli_jq_json_single_field_whatif"
                init_files = {
                    "records.json": json.dumps(real_records, indent=2),
                    "config.json": json.dumps({"min_len": threshold, "bonus": bonus, "skip_comments": True}, indent=2),
                }
                phase1 = (
                    f"{JQ_BIN} -r --argjson th {threshold} "
                    "'map(select(.is_comment == 0)) | {kept: length, max_len: (map(.len) | max)}' records.json > stage1.json"
                )
                phase2 = (
                    "python3 - << 'PY'\n"
                    "import json\n"
                    "cfg = json.load(open('config.json'))\n"
                    "recs = json.load(open('records.json'))\n"
                    "s1 = json.load(open('stage1.json'))\n"
                    "sel = [r for r in recs if (not cfg['skip_comments'] or r['is_comment'] == 0) and r['len'] >= cfg['min_len']]\n"
                    "total = sum(r['len'] + cfg['bonus'] * r['toks'] for r in sel)\n"
                    "out = {'selected_ids': [r['id'] for r in sel], 'selected_count': len(sel), 'weighted_sum': total, 'stage1_kept': s1['kept']}\n"
                    "open('final_report.json', 'w').write(json.dumps(out, sort_keys=True))\n"
                    "print(f\"SELECTED={len(sel)} SUM={total}\")\n"
                    "PY"
                )
                new_min_len = max(5, threshold - 12)
                def _mutate(wd: Path, _nml: int = new_min_len, _b: int = bonus) -> None:
                    c = json.loads((wd / "config.json").read_text())
                    c["min_len"] = _nml
                    c["bonus"] = _b + 4
                    (wd / "config.json").write_text(json.dumps(c, indent=2))
                whatif_desc = f"At checkpoint t=1, mutate `config.json`: set `min_len` to `{new_min_len}` and `bonus` to `{bonus + 4}`."
            elif mode == 1:
                pattern = "cli_sqlite_row_mutation_whatif"
                sql_init = (
                    "CREATE TABLE items (id INTEGER PRIMARY KEY, symbol TEXT, len INTEGER, toks INTEGER, weight INTEGER);\n"
                    + "\n".join(
                        f"INSERT INTO items VALUES ({r['id']}, {_sql_lit(r['symbol'])}, {r['len']}, {r['toks']}, {r['len'] + r['toks'] * 2});"
                        for r in real_records[:8]
                    )
                )
                init_files = {"seed.sql": sql_init, "params.env": f"MULT={bonus}\nCUTOFF={threshold}\n"}
                phase1 = f"{SQLITE3_BIN} state.db < seed.sql && {SQLITE3_BIN} state.db 'UPDATE items SET weight = weight + {bonus} WHERE toks >= 3;'"
                phase2 = (
                    "source params.env\n"
                    f"{SQLITE3_BIN} state.db \"UPDATE items SET weight = weight * $MULT WHERE len >= $CUTOFF;\"\n"
                    f"{SQLITE3_BIN} -json state.db \"SELECT COUNT(*) AS cnt, SUM(weight) AS total_weight, MAX(weight) AS max_weight FROM items;\" > summary.json\n"
                    f"{JQ_BIN} -r '.[0] | \"CNT=\\(.cnt) TOTAL=\\(.total_weight) MAX=\\(.max_weight)\"' summary.json"
                )
                def _mutate(wd: Path, _tid: int = target_id, _b: int = bonus) -> None:
                    subprocess.run(
                        [SQLITE3_BIN, str(wd / "state.db"), f"UPDATE items SET len = len + 30, weight = weight + {11 + _b} WHERE id = {_tid};"],
                        check=True, capture_output=True,
                    )
                whatif_desc = f"At checkpoint t=1, run SQLite intervention on `state.db`: `UPDATE items SET len = len + 30, weight = weight + {11 + bonus} WHERE id = {target_id};`."
            else:
                pattern = "cli_bash_text_pipeline_whatif"
                manifest_lines = [f"{r['id']},{r['symbol']},{r['len']},{r['toks']}" for r in real_records[:8]]
                init_files = {"manifest.csv": "\n".join(manifest_lines) + "\n", "scale.txt": f"{bonus}\n"}
                phase1 = "awk -F, '$3 >= 15 {print $1 \",\" $2 \",\" ($3 + $4)}' manifest.csv > filtered.csv"
                phase2 = (
                    "SCALE=$(cat scale.txt)\n"
                    "awk -F, -v sc=\"$SCALE\" '{sum += $3 * sc; n += 1} END {print \"ROWS=\" n \" SCORE=\" sum}' filtered.csv | tee result.txt"
                )
                new_scale = bonus + 5
                def _mutate(wd: Path, _ns: int = new_scale) -> None:
                    (wd / "scale.txt").write_text(f"{_ns}\n")
                whatif_desc = f"At checkpoint t=1, mutate `scale.txt` from `{bonus}` to `{new_scale}`."
        else:
            # EVAL UNSEEN COMPOSITIONAL PATTERN: Coupled cross-artifact intervention (JSON + SQLite + file removal/append) across chained jq -> sqlite3 -> python pipeline!
            pattern = "cli_coupled_cross_artifact_jq_sqlite_py_whatif"
            init_files = {
                "records.json": json.dumps(real_records[:8], indent=2),
                "policy.json": json.dumps({"min_toks": 2, "weight_mul": bonus, "drop_id": target_id}, indent=2),
            }
            phase1 = (
                f"{JQ_BIN} -c '.[] | select(.len >= 12)' records.json > active.ndjson\n"
                "python3 - << 'PY'\n"
                "import json, sqlite3\n"
                "con = sqlite3.connect('state.db')\n"
                "con.execute('CREATE TABLE items (id INTEGER PRIMARY KEY, symbol TEXT, len INTEGER, toks INTEGER, score INTEGER)')\n"
                "for ln in open('active.ndjson'):\n"
                "    r = json.loads(ln)\n"
                "    con.execute('INSERT INTO items VALUES (?,?,?,?,?)', (r['id'], r['symbol'], r['len'], r['toks'], r['len'] + 3 * r['toks']))\n"
                "con.commit(); con.close()\n"
                "PY"
            )
            phase2 = (
                "python3 - << 'PY'\n"
                "import json, sqlite3\n"
                "pol = json.load(open('policy.json'))\n"
                "con = sqlite3.connect('state.db')\n"
                "con.execute('DELETE FROM items WHERE id = ?', (pol['drop_id'],))\n"
                "con.execute('UPDATE items SET score = score * ? WHERE toks >= ?', (pol['weight_mul'], pol['min_toks']))\n"
                "con.commit()\n"
                "rows = con.execute('SELECT id, symbol, score FROM items ORDER BY score DESC, id ASC').fetchall()\n"
                "con.close()\n"
                "total = sum(r[2] for r in rows)\n"
                "top_sym = rows[0][1] if rows else 'NONE'\n"
                "rep = {'remaining': len(rows), 'total_score': total, 'top_symbol': top_sym, 'ids': [r[0] for r in rows]}\n"
                "open('final_report.json', 'w').write(json.dumps(rep, sort_keys=True))\n"
                "print(f\"REM={len(rows)} TOTAL={total} TOP={top_sym}\")\n"
                "PY"
            )
            new_mul = bonus + 3
            new_drop = (target_id % 6) + 1
            if new_drop == target_id:
                new_drop = (target_id % 6) + 2
            def _mutate(wd: Path, _nm: int = new_mul, _nd: int = new_drop) -> None:
                p = json.loads((wd / "policy.json").read_text())
                p["weight_mul"] = _nm
                p["drop_id"] = _nd
                (wd / "policy.json").write_text(json.dumps(p, indent=2))
                subprocess.run(
                    [SQLITE3_BIN, str(wd / "state.db"), "INSERT OR REPLACE INTO items VALUES (99, 'injected_hotfix', 42, 4, 54);"],
                    check=True, capture_output=True,
                )
            whatif_desc = (
                f"At checkpoint t=1, apply a COUPLED two-artifact intervention: "
                f"(1) mutate `policy.json` to `weight_mul={new_mul}` and `drop_id={new_drop}`, AND "
                f"(2) insert into `state.db`: `INSERT OR REPLACE INTO items VALUES (99, 'injected_hotfix', 42, 4, 54);`."
            )

        with tempfile.TemporaryDirectory(prefix="w29c_cli_") as td:
            wd_base = Path(td) / "base"
            wd_base.mkdir()
            for fn, content in init_files.items():
                (wd_base / fn).write_text(content, encoding="utf-8")
            # Run Phase 1 -> Checkpoint t=1
            p1_out, ckpt_snapshot = _run_fs_cli_phase(wd_base, phase1)

            # Clone exact checkpoint workspace for counterfactual branch!
            wd_whatif = Path(td) / "whatif"
            shutil.copytree(wd_base, wd_whatif)
            _mutate(wd_whatif)

            # Run Phase 2 on BOTH untouched baseline and counterfactual branch
            base_stdout, base_world = _run_fs_cli_phase(wd_base, phase2)
            whatif_stdout, whatif_world = _run_fs_cli_phase(wd_whatif, phase2)

        assert base_stdout != whatif_stdout or base_world != whatif_world, f"Counterfactual had no effect on {i}"

        # Keep compact deterministic world_state subset (outputs created/mutated by Phase 2)
        keep_keys = [k for k in ("final_report.json", "summary.json", "result.txt", "state.db:items") if k in base_world]
        base_state = {k: base_world[k] for k in keep_keys}
        whatif_state = {k: whatif_world[k] for k in keep_keys}
        assert base_state != whatif_state or base_stdout != whatif_stdout

        gold_obj = {
            "baseline": {"stdout": base_stdout, "world_state": base_state},
            "whatif": {"stdout": whatif_stdout, "world_state": whatif_state},
        }
        row_id = f"w29c_t3a_fscli_{split}_{i:02d}_{pattern}"
        user_prompt = (
            f"Mid-Run Stateful FS/CLI Resume & Counterfactual What-If (`{pattern}`)\n"
            f"Real OSS source repo: `{src['repo']}` (`{src['oss_file']}`)\n\n"
            f"### Exact Checkpoint Snapshot at t=1 (after Phase 1)\n"
            f"```json\n{json.dumps(ckpt_snapshot, indent=2)}\n```\n\n"
            f"### Remaining Phase 2 Continuation Commands (t=2..T)\n"
            f"```bash\n{phase2}\n```\n\n"
            f"### Counterfactual ('What-If') State Intervention at Checkpoint t=1\n"
            f"{whatif_desc}\n\n"
            f"Predict exact JSON with keys `baseline` (`stdout`, `world_state` for keys `{keep_keys}`) and "
            f"`whatif` (`stdout`, `world_state` for keys `{keep_keys}`)."
        )
        messages = [
            {"role": "system", "content": TRACK3_FS_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Tracing Phase 2 from the exact checkpoint t=1 snapshot for `{pattern}` ({src['repo']}). "
                            f"Baseline continuation produces stdout `{base_stdout}`. "
                            f"Applying the counterfactual intervention at t=1 shifts the downstream state to stdout `{whatif_stdout}`. "
                            f"Verifying all exact integer aggregates and keys `{keep_keys}`."
                        ),
                    },
                    {"type": "text", "text": json.dumps(gold_obj, indent=2)},
                ],
            },
        ]
        verifier = {
            "kind": "comp_midrun_fs_cli",
            "expected": gold_obj,
            "world_keys": keep_keys,
        }
        rows.append(
            _make_row(
                row_id=row_id,
                split=split,
                track="comp-midrun-resume-whatif",
                subtask="midrun_fs_cli_whatif",
                compositional_pattern=pattern,
                oss_repos=[src["repo"]],
                oss_license=src["license"],
                oss_file=src["oss_file"],
                messages=messages,
                verifier=verifier,
            )
        )
    return rows


# ---- 3B: `gdb` / `x86-64 -O2` Mid-Function Register Checkpoint Resume ------

def _compile_w29c_c_to_asm(
    c_code: str,
    *,
    include_dirs: list[Path] | None = None,
    extra_cflags: list[str] | None = None,
) -> dict[str, Any] | None:
    """Compile real OSS C source with `gcc -O2 -S -masm=intel` into runnable + display assembly and loop labels."""
    with tempfile.TemporaryDirectory(prefix="w29c_cc_") as td:
        c_path = Path(td) / "unit.c"
        s_path = Path(td) / "unit.s"
        (Path(td) / "miniz_export.h").write_text("#define MINIZ_EXPORT\n", encoding="utf-8")
        full_c = "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n" + c_code
        c_path.write_text(full_c, encoding="utf-8")
        cmd = [
            GCC_BIN, "-O2", "-S",
            "-fno-asynchronous-unwind-tables", "-fno-dwarf2-cfi-asm", "-fno-ident",
            "-fcf-protection=none", "-fno-stack-protector",
            "-fno-tree-loop-distribute-patterns", "-fno-jump-tables",
            "-fno-plt", "-fno-semantic-interposition",
            "-masm=intel",
            f"-I{td}",
        ]
        for inc in (include_dirs or []):
            cmd.append(f"-I{inc}")
        cmd.extend(extra_cflags or [])
        cmd.extend([str(c_path), "-o", str(s_path)])
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if cp.returncode != 0:
            return None
        raw_s = s_path.read_text(encoding="utf-8", errors="ignore")
    # Promote `.L<digits>` labels inside `fn_target` to gdb-breakable symbols `w29c_L<digits>`
    lines = raw_s.splitlines()
    in_fn = False
    fn_lines: list[str] = []
    raw_labels: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s == "fn_target:":
            in_fn = True
        if in_fn:
            fn_lines.append(ln)
            m_lbl = re.match(r"^(\.L\d+):$", s)
            if m_lbl:
                raw_labels.append(m_lbl.group(1))
            if s.startswith(".size\tfn_target,") or s.startswith(".size fn_target,"):
                break
    if not fn_lines or not raw_labels:
        return None
    runnable = raw_s
    display = "\n".join(fn_lines)
    loop_labels: list[str] = []
    for lbl in raw_labels:
        glbl = "w29c_" + lbl[1:]
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(lbl)}(?![A-Za-z0-9_])")
        runnable = pat.sub(glbl, runnable)
        display = pat.sub(glbl, display)
        loop_labels.append(glbl)
    return {
        "runnable_asm": runnable,
        "display_asm": display,
        "loop_labels": loop_labels,
    }


def _collect_track3b_c_specs(split: str, existing_eval: set[str]) -> list[dict[str, Any]]:
    """Collect real OSS C function specs for `train` (from cloned train/c repos) or `eval` (from cloned eval/c repos)."""
    specs: list[dict[str, Any]] = []
    if split == "train":
        train_c_root = CLONE_ROOT / "train/c"
        for sp in w28a_c.get_train_c_specs():
            if _normalize_repo_name(sp.oss_repo) in existing_eval:
                continue
            rdir = train_c_root / sp.oss_repo.replace("/", "__")
            if not rdir.is_dir():
                continue
            inc_dirs = [rdir] + [rdir / d for d in (sp.include_dirs or [])]
            vecs = [{k: v for k, v in ti.items() if k not in ("opt", "syntax")} for ti in sp.trace_inputs]
            specs.append({
                "spec_id": sp.spec_id,
                "oss_repo": sp.oss_repo,
                "license": getattr(sp, "license", "MIT"),
                "source_file": sp.source_file,
                "orig_func": sp.orig_func,
                "abi": sp.abi,
                "c_code": sp.wrapper_c,
                "include_dirs": inc_dirs,
                "extra_cflags": list(sp.extra_cflags or []),
                "vectors": vecs,
            })
        return specs

    # Eval: real OSS C functions harvested directly from fresh disjoint eval C repos!
    def _add(spec_id: str, repo: str, lic: str, src_file: str, orig_fn: str, abi: str, c_code: str, vecs: list[dict[str, Any]]) -> None:
        assert _normalize_repo_name(repo) not in existing_eval, f"Eval C repo overlap: {repo}"
        specs.append({
            "spec_id": spec_id,
            "oss_repo": repo,
            "license": lic,
            "source_file": src_file,
            "orig_func": orig_fn,
            "abi": abi,
            "c_code": c_code,
            "include_dirs": [],
            "extra_cflags": [],
            "vectors": vecs,
        })

    # 1. antirez/rax :: crc16.c
    crc16_src = (CLONE_ROOT / "eval/c/antirez__rax/crc16.c").read_text(encoding="utf-8", errors="ignore")
    m_tbl = re.search(r"static const uint16_t crc16tab\[256\]\s*=\s*\{.*?\};", crc16_src, re.S)
    m_fn = re.search(r"uint16_t crc16\s*\(.*?\n\}", crc16_src, re.S)
    if m_tbl and m_fn:
        _add(
            "ev_rax_crc16", "antirez/rax", "BSD-2-Clause", "crc16.c", "crc16", "u32_from_buf_len",
            m_tbl.group(0) + "\n" + m_fn.group(0) + "\n"
            "uint32_t fn_target(const uint8_t *buf, size_t len) { return (uint32_t)crc16((const char *)buf, (int)len); }\n",
            [{"buf_hex": "313233343536373839"}, {"buf_hex": "72616469782d74726565"}],
        )

    # 2. jwerle/murmurhash.c :: murmurhash.c
    mm_src = (CLONE_ROOT / "eval/c/jwerle__murmurhash.c/murmurhash.c").read_text(encoding="utf-8", errors="ignore")
    mm_clean = re.sub(r'#include\s+"murmurhash\.h"', "", mm_src)
    mm_clean += "\nuint32_t fn_target(const uint8_t *buf, size_t len, uint32_t seed) { return murmurhash((const char *)buf, (uint32_t)len, seed); }\n"
    _add(
        "ev_jwerle_murmurhash", "jwerle/murmurhash.c", "MIT", "murmurhash.c", "murmurhash", "u32_from_buf_len_seed",
        mm_clean,
        [{"buf_hex": "6d75726d757268617368332d74657374", "seed": 42}, {"buf_hex": "6b65792d76616c75652d68617368", "seed": 1337}],
    )

    # 3. (skipped rxi/map — present in an existing eval benchmark; remaining 6 clean disjoint C repos give 7 distinct functions x 2 vectors = 14 candidates)

    # 4. antirez/rax :: rc4rand.c
    rc4_src = (CLONE_ROOT / "eval/c/antirez__rax/rc4rand.c").read_text(encoding="utf-8", errors="ignore")
    rc4_body = re.sub(r'#include\s+"[^"]+"', "", rc4_src)
    _add(
        "ev_rax_rc4rand", "antirez/rax", "BSD-2-Clause", "rc4rand.c", "rc4rand", "u32_from_u32",
        rc4_body + "\n"
        "uint32_t fn_target(uint32_t steps) {\n"
        "  uint32_t acc = 0; uint32_t n = (steps & 7u) + 4u;\n"
        "  for (uint32_t i = 0; i < n; i++) acc = (acc * 131u) ^ (uint32_t)rc4rand();\n"
        "  return acc;\n"
        "}\n",
        [{"a": 5}, {"a": 11}],
    )

    # 5. cesanta/mjson :: src/mjson.c (`mjson_esc`)
    mj_src = (CLONE_ROOT / "eval/c/cesanta__mjson/src/mjson.c").read_text(encoding="utf-8", errors="ignore")
    m_esc = re.search(r"static int mjson_esc\s*\(.*?\n\}", mj_src, re.S)
    if m_esc:
        _add(
            "ev_mjson_esc", "cesanta/mjson", "MIT", "src/mjson.c", "mjson_esc", "u32_from_buf_len",
            m_esc.group(0) + "\n"
            "uint32_t fn_target(const uint8_t *buf, size_t len) {\n"
            "  uint32_t score = 0;\n"
            "  for (size_t i = 0; i < len; i++) {\n"
            "    int e = mjson_esc((int)buf[i], 1);\n"
            "    score = (score * 17u) + (uint32_t)(e ? (e + 100) : buf[i]);\n"
            "  }\n"
            "  return score;\n"
            "}\n",
            [{"buf_hex": "61220a095c62632f64"}, {"buf_hex": "7b226b223a220d0a227d"}],
        )

    # 6. skeeto/pdjson :: pdjson.c (`hexchar`)
    pd_src = (CLONE_ROOT / "eval/c/skeeto__pdjson/pdjson.c").read_text(encoding="utf-8", errors="ignore")
    m_hx = re.search(r"static (?:long|int) hexchar\s*\(.*?\n\}", pd_src, re.S)
    if m_hx:
        _add(
            "ev_pdjson_hexchar", "skeeto/pdjson", "Unlicense", "pdjson.c", "hexchar", "u32_from_buf_len",
            m_hx.group(0) + "\n"
            "uint32_t fn_target(const uint8_t *buf, size_t len) {\n"
            "  uint32_t acc = 0;\n"
            "  for (size_t i = 0; i < len; i++) {\n"
            "    long v = hexchar((int)buf[i]);\n"
            "    acc = (acc * 16u) ^ (uint32_t)(v >= 0 ? (v + 3) : (buf[i] & 0x3fu));\n"
            "  }\n"
            "  return acc;\n"
            "}\n",
            [{"buf_hex": "3139616634324344"}, {"buf_hex": "6465616462656566"}],
        )

    # 7. tidwall/buf.c :: buf.c (`buf_append_byte`)
    buf_h = (CLONE_ROOT / "eval/c/tidwall__buf.c/buf.h").read_text(encoding="utf-8", errors="ignore")
    buf_c = (CLONE_ROOT / "eval/c/tidwall__buf.c/buf.c").read_text(encoding="utf-8", errors="ignore")
    buf_c_clean = re.sub(r'#include\s+"buf\.h"', buf_h, buf_c)
    _add(
        "ev_tidwall_buf", "tidwall/buf.c", "MIT", "buf.c", "buf_append_byte", "u32_from_buf_len",
        "#include <stdlib.h>\n#include <string.h>\n" + buf_c_clean + "\n"
        "uint32_t fn_target(const uint8_t *buf, size_t len) {\n"
        "  struct buf b = {0};\n"
        "  for (size_t i = 0; i < len; i++) { buf_append_byte(&b, (char)(buf[i] ^ (uint8_t)(i * 5u))); }\n"
        "  uint32_t h = 2166136261u;\n"
        "  for (size_t i = 0; i < b.len; i++) { h ^= (uint8_t)b.data[i]; h *= 16777619u; }\n"
        "  buf_clear(&b);\n"
        "  return h;\n"
        "}\n",
        [{"buf_hex": "74696477616c6c2d627566"}, {"buf_hex": "636865636b706f696e74"}],
    )

    # 8. orangeduck/mpc :: mpc.c (`mpc_state_new`)
    mpc_src = (CLONE_ROOT / "eval/c/orangeduck__mpc/mpc.c").read_text(encoding="utf-8", errors="ignore")
    m_st = re.search(r"static mpc_state_t mpc_state_new\s*\(void\)\s*\{.*?\n\}", mpc_src, re.S)
    if m_st:
        _add(
            "ev_mpc_state_track", "orangeduck/mpc", "BSD-2-Clause", "mpc.c", "mpc_state_new", "u32_from_buf_len",
            "typedef struct { long pos; long row; long col; int term; } mpc_state_t;\n"
            + m_st.group(0) + "\n"
            "uint32_t fn_target(const uint8_t *buf, size_t len) {\n"
            "  mpc_state_t s = mpc_state_new();\n"
            "  uint32_t acc = 0;\n"
            "  for (size_t i = 0; i < len; i++) {\n"
            "    s.pos++;\n"
            "    if (buf[i] == '\\n') { s.row++; s.col = 0; } else { s.col++; }\n"
            "    acc = (acc * 29u) + (uint32_t)(s.pos + s.row * 131 + s.col * 17);\n"
            "  }\n"
            "  return acc;\n"
            "}\n",
            [{"buf_hex": "61620a6364650a6667"}, {"buf_hex": "6c696e65310a6c696e6532"}],
        )

    return specs


def _capture_gdb_checkpoint_and_whatif(
    sp: dict[str, Any],
    vec: dict[str, Any],
    *,
    split: str,
    variant_idx: int,
) -> dict[str, Any] | None:
    """Compile OSS C function with `gcc -O2 -S`, pause at mid-function `gdb` breakpoint hit k,
    verify 100% determinism across dual stack padding, and execute a real `gdb` counterfactual
    register mutation (`set $<reg> = <new_val>`) proving `whatif_rax != baseline_rax`!
    """
    asm_info = _compile_w29c_c_to_asm(
        sp["c_code"],
        include_dirs=sp["include_dirs"],
        extra_cflags=sp["extra_cflags"],
    )
    if asm_info is None:
        return None
    loop_labels = asm_info.get("loop_labels") or []
    if not loop_labels:
        return None

    with tempfile.TemporaryDirectory(prefix="w29c_gdb_") as td:
        s_path = Path(td) / "fn.s"
        o_path = Path(td) / "fn.o"
        s_path.write_text(asm_info["runnable_asm"], encoding="utf-8")
        cp1 = subprocess.run([GCC_BIN, "-g", "-c", str(s_path), "-o", str(o_path)], capture_output=True, text=True, timeout=20)
        if cp1.returncode != 0:
            return None

        def _compile_drv(pad_bytes: int) -> Path:
            drv_p = Path(td) / f"drv_{pad_bytes}.c"
            exe_p = Path(td) / f"prog_{pad_bytes}"
            drv_p.write_text(w28a_c.build_c_driver_for_vectors(sp["abi"], [vec], pad_bytes=pad_bytes), encoding="utf-8")
            cp2 = subprocess.run([GCC_BIN, "-O1", "-g", str(drv_p), str(o_path), "-o", str(exe_p)], capture_output=True, text=True, timeout=20)
            if cp2.returncode != 0:
                raise RuntimeError(cp2.stderr)
            return exe_p

        try:
            exe0 = _compile_drv(0)
            exe128 = _compile_drv(128)
        except Exception:
            return None

        regs = ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"]

        def _run_gdb(exe_p: Path, lbl: str, target_hit: int | None = None, mut_reg: str | None = None, mut_val: int | None = None) -> tuple[dict[str, Any], list[dict[str, int]], int]:
            mut_block = ""
            if target_hit is not None and mut_reg is not None and mut_val is not None:
                mut_block = f"  if $hits == {target_hit}\n    set ${mut_reg} = {mut_val}\n  end\n"
            gdb_script = (
                "set pagination off\nset confirm off\nset $hits = 0\n"
                f"b {lbl}\ncommands\n  silent\n  set $hits = $hits + 1\n"
                "  if $hits <= 24\n"
                '    printf "SNAP:%d:rax=0x%lx:rbx=0x%lx:rcx=0x%lx:rdx=0x%lx:rsi=0x%lx:rdi=0x%lx:r8=0x%lx:r9=0x%lx:r10=0x%lx:r11=0x%lx:eflags=0x%x\\n", '
                "$hits, $rax, $rbx, $rcx, $rdx, $rsi, $rdi, $r8, $r9, $r10, $r11, $eflags\n"
                "  end\n"
                + mut_block +
                "  continue\nend\nrun\n"
                'printf "TOTALHITS:%d\\n", $hits\nquit\n'
            )
            gp = Path(td) / f"run_{exe_p.name}_{mut_reg or 'base'}.gdb"
            gp.write_text(gdb_script, encoding="utf-8")
            cp3 = subprocess.run([GDB_BIN, "-batch", "-nx", "-x", str(gp), str(exe_p)], capture_output=True, text=True, timeout=15)
            if cp3.returncode != 0:
                raise RuntimeError(cp3.stderr)
            res = w28a_c._parse_driver_output(sp["abi"], cp3.stdout, 1)[0]
            snaps: list[dict[str, int]] = []
            tot_hits = 0
            for ln in cp3.stdout.splitlines():
                if ln.startswith("SNAP:"):
                    parts = ln.split(":")
                    snaps.append({kv.split("=")[0]: int(kv.split("=")[1], 16) for kv in parts[2:]})
                elif ln.startswith("TOTALHITS:"):
                    tot_hits = int(ln.split(":")[1])
            return res, snaps, tot_hits

        for lbl in loop_labels[:4]:
            try:
                res0, snaps0, hits0 = _run_gdb(exe0, lbl)
                res1, snaps1, hits1 = _run_gdb(exe128, lbl)
            except Exception:
                continue
            if hits0 < 2 or hits0 != hits1 or res0 != res1 or len(snaps0) != len(snaps1) or len(snaps0) < 2:
                continue

            ckpt_hit = 2 if (split == "train" or len(snaps0) < 3) else min(len(snaps0), 3 + (variant_idx % 2))
            s0 = snaps0[ckpt_hit - 1]
            s1 = snaps1[ckpt_hit - 1]
            det_regs: dict[str, int] = {}
            for r in regs:
                if s0[r] == s1[r] and s0[r] < 0x0000400000000000:
                    det_regs[r] = s0[r]
            if len(det_regs) < 2:
                continue

            cand_order = (
                ["rax", "rdx", "r8", "rcx", "rsi", "r9", "r10", "r11"]
                if split == "train"
                else ["rcx", "rdx", "r8", "r9", "rsi", "r10", "rax", "r11"]
            )
            deltas = [1, 7, 0xFF] if split == "train" else [0x35, 0x105, 19]

            base_rax = int(res0["rax"])
            for rname in cand_order:
                if rname not in det_regs:
                    continue
                old_val = det_regs[rname]
                for d_idx, dval in enumerate(deltas):
                    if split == "train":
                        new_val = (old_val ^ dval) if d_idx == 2 else ((old_val + dval) & 0xFFFFFFFF)
                        op_str = f"^ 0x{dval:x}" if d_idx == 2 else f"+ {dval}"
                    else:
                        new_val = (old_val ^ dval) if d_idx != 2 else ((old_val + dval) & 0xFFFFFFFF)
                        op_str = f"^ 0x{dval:x}" if d_idx != 2 else f"+ {dval}"
                    if new_val == old_val:
                        continue
                    try:
                        w_res0, _, _ = _run_gdb(exe0, lbl, ckpt_hit, rname, new_val)
                        w_res1, _, _ = _run_gdb(exe128, lbl, ckpt_hit, rname, new_val)
                    except Exception:
                        continue
                    if w_res0 != w_res1:
                        continue
                    whatif_rax = int(w_res0["rax"])
                    if whatif_rax != base_rax:
                        return {
                            "label": lbl,
                            "checkpoint_hit": ckpt_hit,
                            "total_hits": hits0,
                            "asm_display": asm_info["display_asm"],
                            "det_regs_hex": {k: f"0x{v:x}" for k, v in det_regs.items()},
                            "eflags_hex": f"0x{s0['eflags']:x}",
                            "mut_reg": rname,
                            "old_val_hex": f"0x{old_val:x}",
                            "new_val_hex": f"0x{new_val:x}",
                            "op_desc": op_str,
                            "baseline_rax": base_rax,
                            "baseline_rax_hex": f"0x{base_rax & 0xFFFFFFFFFFFFFFFF:x}",
                            "whatif_rax": whatif_rax,
                            "whatif_rax_hex": f"0x{whatif_rax & 0xFFFFFFFFFFFFFFFF:x}",
                            "delta_rax": whatif_rax - base_rax,
                        }
    return None


def build_track3b_gdb_rows(split: str, count: int, existing_eval: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Build Track 3B (`midrun_gdb_x86_resume`): 22 train / 7 eval real `gdb` x86-64 -O2 checkpoint resume rows."""
    specs = _collect_track3b_c_specs(split, existing_eval)

    pairs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for pass_i in range(3):
        for sp in specs:
            if pass_i < len(sp["vectors"]):
                pairs.append((sp, sp["vectors"][pass_i], pass_i))

    # Capture checkpoints in parallel across ALL candidate pairs!
    cap_results: dict[int, dict[str, Any] | None] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(_capture_gdb_checkpoint_and_whatif, sp, vec, split=split, variant_idx=idx): idx
            for idx, (sp, vec, _p_idx) in enumerate(pairs)
        }
        for fut in as_completed(futs):
            cap_results[futs[fut]] = fut.result()

    rows: list[dict[str, Any]] = []
    pattern = "gdb_o2_accum_hit2_resume" if split == "train" else "gdb_o2_deep_nonaccum_bitflip_resume"

    for idx, (sp, vec, p_idx) in enumerate(pairs):
        if len(rows) >= count:
            break
        cap = cap_results.get(idx)
        if cap is None:
            continue
        i = len(rows)
        row_id = f"w29c_t3b_gdb_{split}_{i:02d}_{sp['spec_id']}"
        gold_obj = {
            "baseline_rax": cap["baseline_rax"],
            "baseline_rax_hex": cap["baseline_rax_hex"],
            "whatif_rax": cap["whatif_rax"],
            "whatif_rax_hex": cap["whatif_rax_hex"],
            "delta_rax": cap["delta_rax"],
        }
        user_prompt = (
            f"Mid-Function `gdb` x86-64 `-O2` Register Checkpoint Resume & Counterfactual (`{pattern}`)\n"
            f"Real OSS C function `{sp['orig_func']}` from `{sp['oss_repo']}` (`{sp['source_file']}`, ABI: `{sp['abi']}`)\n"
            f"Input vector: `{json.dumps(vec)}`\n\n"
            f"### Compiled `gcc -O2 -masm=intel` Disassembly\n```asm\n{cap['asm_display']}\n```\n\n"
            f"### Exact `gdb` Checkpoint Snapshot at Breakpoint `{cap['label']}` (Hit #{cap['checkpoint_hit']} of {cap['total_hits']})\n"
            f"- Deterministic registers: `{json.dumps(cap['det_regs_hex'])}`\n"
            f"- `eflags`: `{cap['eflags_hex']}`\n\n"
            f"### Counterfactual `gdb` Intervention at Hit #{cap['checkpoint_hit']}\n"
            f"`set ${cap['mut_reg']} = {cap['new_val_hex']}` (was `{cap['old_val_hex']}`, op `{cap['op_desc']}`), then `continue`.\n\n"
            f"Predict exact JSON: `{{\"baseline_rax\": int, \"baseline_rax_hex\": \"0x...\", \"whatif_rax\": int, \"whatif_rax_hex\": \"0x...\", \"delta_rax\": int}}`."
        )
        messages = [
            {"role": "system", "content": TRACK3_GDB_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": (
                            f"Resuming `gcc -O2` execution of `{sp['orig_func']}` from breakpoint `{cap['label']}` hit #{cap['checkpoint_hit']} "
                            f"with deterministic registers {cap['det_regs_hex']}. "
                            f"Untouched continuation returns `rax={cap['baseline_rax']}` (`{cap['baseline_rax_hex']}`). "
                            f"Applying `set ${cap['mut_reg']} = {cap['new_val_hex']}` at hit #{cap['checkpoint_hit']} propagates through the remaining loop iterations "
                            f"to return `whatif_rax={cap['whatif_rax']}` (`{cap['whatif_rax_hex']}`, delta={cap['delta_rax']})."
                        ),
                    },
                    {"type": "text", "text": json.dumps(gold_obj, indent=2)},
                ],
            },
        ]
        verifier = {
            "kind": "comp_midrun_gdb_x86",
            "expected": gold_obj,
            "checkpoint_label": cap["label"],
            "checkpoint_hit": cap["checkpoint_hit"],
            "mut_reg": cap["mut_reg"],
        }
        rows.append(
            _make_row(
                row_id=row_id,
                split=split,
                track="comp-midrun-resume-whatif",
                subtask="midrun_gdb_x86_resume",
                compositional_pattern=pattern,
                oss_repos=[sp["oss_repo"]],
                oss_license=sp["license"],
                oss_file=sp["source_file"],
                messages=messages,
                verifier=verifier,
            )
        )

    assert len(rows) >= count, f"Expected {count} {split} Track 3B gdb rows, got {len(rows)}"
    return rows[:count]


# ---- 3C: `iverilog` VCD Mid-Simulation Cycle t=k Resume --------------------

def _run_iverilog_vcd_trace(
    mod_verilog: str,
    tb_verilog: str,
    support_files: dict[str, str],
    iverilog_flags: list[str],
    vcd_filename: str,
    clock_signal: str,
    monitored_signals: list[str],
) -> tuple[bool, list[dict[str, Any]], str]:
    """Compile and simulate a real OSS Verilog module via `iverilog` + `vvp` and sample VCD per clock cycle."""
    from training.tinker_multimodal import rtl_loop as rl
    res = rl.run_verilog_simulation(
        mod_verilog,
        tb_verilog,
        support_files=support_files,
        iverilog_flags=iverilog_flags,
        vcd_filename=vcd_filename,
        clock_signal=clock_signal,
        monitored_signals=monitored_signals,
        sample_edge="posedge",
        timeout_s=15.0,
    )
    if not res.get("compile_ok") or not res.get("sim_ok"):
        return False, [], str(res.get("error") or res.get("stderr") or "iverilog failed")
    raw_samples = list(res.get("samples") or [])
    norm_samples = [
        (dict(s["values"]) if isinstance(s, dict) and isinstance(s.get("values"), dict) else dict(s))
        for s in raw_samples
    ]
    return True, norm_samples, "ok"


def _mutate_tb_stimulus_at_cycle(
    tb_verilog: str,
    ckpt_cycle: int,
    *,
    split: str,
    attempt: int,
) -> tuple[str, str] | None:
    """Create a deterministic counterfactual Verilog testbench by overriding explicit `@(negedge ...)` cycle blocks at `ckpt_cycle + 1`..`ckpt_cycle + 2`."""
    in_regs = re.findall(r"^\s*reg\s+(?:\[\d+:\d+\]\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|;)", tb_verilog, re.M)
    clk_rst_pat = re.compile(r"(?:^|_)(?:clk|clock|rst|reset|arst|srst|areset|sreset|tb_clk)(?:$|_)", re.I)
    data_regs = [r for r in in_regs if not clk_rst_pat.search(r) and r not in ("cycle", "i", "k")]
    if not data_regs:
        return None

    # Split into header + per-cycle `@(negedge ...);` stimulus blocks
    parts = re.split(r"(@\s*\(\s*negedge\s+\w+\s*\)\s*;)", tb_verilog)
    # parts layout: [header, edge0, body0, edge1, body1, ...]
    n_blocks = (len(parts) - 1) // 2
    if n_blocks <= ckpt_cycle + 3:
        return None

    target_r1 = data_regs[attempt % len(data_regs)]
    target_r2 = data_regs[(attempt + 1) % len(data_regs)]

    def _inject_after_block(block_idx: int, stmt: str) -> None:
        # Insert right at the end of body `block_idx` (before next @(negedge))
        bpos = 2 + 2 * block_idx
        parts[bpos] = parts[bpos].rstrip() + f"\n        {stmt}\n        "

    if split == "train" or len(data_regs) < 2:
        _inject_after_block(ckpt_cycle, f"{target_r1} = ~{target_r1};")
        _inject_after_block(ckpt_cycle + 1, f"{target_r1} = ~{target_r1};")
        desc = f"Invert input `{target_r1}` (`{target_r1} = ~{target_r1}`) on cycles `t={ckpt_cycle + 1}` and `t={ckpt_cycle + 2}`."
    else:
        _inject_after_block(ckpt_cycle, f"{target_r1} = ~{target_r1}; {target_r2} = ~{target_r2};")
        _inject_after_block(ckpt_cycle + 1, f"{target_r1} = ~{target_r1}; {target_r2} = {target_r2} ^ 1'b1;")
        desc = (
            f"Coupled multi-signal burst override: at cycle `t={ckpt_cycle + 1}` invert BOTH `{target_r1}` and `{target_r2}`, "
            f"and at cycle `t={ckpt_cycle + 2}` invert `{target_r1}` and flip LSB of `{target_r2}`."
        )

    return "".join(parts), desc


def _harvest_rtl_modules_for_track3c(split: str, existing_eval: set[str]) -> list[dict[str, Any]]:
    """Collect real OSS Verilog modules + verified testbenches (strictly repo-disjoint train vs eval)."""
    mods: list[dict[str, Any]] = []
    if split == "train":
        src_jsonl = REPO_ROOT / "runs" / "wave28e-verilog-rtl" / "train.jsonl"
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seen_mod: set[str] = set()
        for ln in src_jsonl.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            md = r.get("metadata") or {}
            repo = str(md.get("oss_repo") or "")
            if not repo or _normalize_repo_name(repo) in existing_eval:
                continue
            v = r.get("verifier") or {}
            mname = str(v.get("module_name") or "")
            key = f"{repo}::{mname}"
            if key in seen_mod:
                continue
            seen_mod.add(key)
            by_repo[repo].append({
                "repo": repo,
                "license": str(md.get("oss_license") or "MIT"),
                "oss_file": str(md.get("oss_file") or f"{mname}.v"),
                "module_name": mname,
                "verilog": str(v["golden_verilog"]),
                "testbench": str(v["testbench_verilog"]),
                "support_files": dict(v.get("support_files") or {}),
                "iverilog_flags": list(v.get("iverilog_flags") or []),
                "vcd_filename": str(v.get("vcd_filename") or "dump.vcd"),
                "clock_signal": str(v.get("clock_signal") or "tb.clk"),
                "monitored_signals": list(v.get("monitored_signals") or []),
            })
        repo_names = sorted(by_repo.keys())
        idx = 0
        while any(by_repo.values()):
            repo = repo_names[idx % len(repo_names)]
            idx += 1
            if by_repo[repo]:
                mods.append(by_repo[repo].pop(0))
    else:
        orig_root = w28e.OSS_ROOT
        try:
            w28e.OSS_ROOT = CLONE_ROOT / "eval/rtl"
            roster = [
                {"repo": d.name.replace("__", "/"), "license": "BSD-2-Clause"}
                for d in sorted(w28e.OSS_ROOT.iterdir())
                if d.is_dir()
            ]
            parsed = w28e.harvest_oss_modules(roster, max_workers=8)
        finally:
            w28e.OSS_ROOT = orig_root
        for m in parsed:
            assert _normalize_repo_name(m.repo) not in existing_eval, f"Eval RTL repo overlap: {m.repo}"
            mods.append({
                "repo": m.repo,
                "license": m.license,
                "oss_file": m.rel_path,
                "module_name": m.module_name,
                "verilog": m.source,
                "testbench": m.testbench_verilog,
                "support_files": dict(m.support_files or {}),
                "iverilog_flags": list(m.iverilog_flags or []),
                "vcd_filename": "sim.vcd",
                "clock_signal": "tb.tb_clk",
                "monitored_signals": list(m.monitored_signals),
            })
    return mods


def build_track3c_iverilog_rows(split: str, count: int, existing_eval: set[str], rng: random.Random) -> list[dict[str, Any]]:
    """Build Track 3C (`midrun_iverilog_vcd_resume`): 22 train / 7 eval real `iverilog` VCD mid-simulation resume rows."""
    mods = _harvest_rtl_modules_for_track3c(split, existing_eval)
    horizon = 4 if split == "train" else 6
    pattern = "iverilog_vcd_4cyc_single_flip" if split == "train" else "iverilog_vcd_6cyc_coupled_burst_override"
    rows: list[dict[str, Any]] = []

    # Try multiple checkpoint cycles per module if needed to reach target count with strictly causal diffs!
    ckpt_candidates = [10, 14, 18, 22, 26, 30] if split == "train" else [12, 16, 20, 24, 28, 32]

    for c_round, ckpt_k in enumerate(ckpt_candidates):
        for m in mods:
            if len(rows) >= count:
                break
            # Extract all tb.* signals (inputs + outputs) to include exact input stimulus + checkpoint snapshot!
            tb_regs = re.findall(r"^\s*reg\s+(?:\[\d+:\d+\]\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|;)", m["testbench"], re.M)
            tb_inputs = [f"tb.{r}" for r in tb_regs if r not in ("cycle", "cyc", "i", "k") and f"tb.{r}" != m["clock_signal"]]
            out_sigs = list(m["monitored_signals"])[:6]
            all_sigs = list(dict.fromkeys(tb_inputs + out_sigs))
            if not out_sigs:
                continue

            ok_b, base_samples, _ = _run_iverilog_vcd_trace(
                m["verilog"], m["testbench"], m["support_files"], m["iverilog_flags"],
                m["vcd_filename"], m["clock_signal"], all_sigs,
            )
            if not ok_b or len(base_samples) <= ckpt_k + horizon + 1:
                continue

            found_mut = None
            for att in range(min(8, max(1, len(tb_inputs)))):
                mut_pair = _mutate_tb_stimulus_at_cycle(m["testbench"], ckpt_k, split=split, attempt=att + c_round)
                if mut_pair is None:
                    continue
                mut_tb, mut_desc = mut_pair
                ok_w, whatif_samples, _ = _run_iverilog_vcd_trace(
                    m["verilog"], mut_tb, m["support_files"], m["iverilog_flags"],
                    m["vcd_filename"], m["clock_signal"], all_sigs,
                )
                if not ok_w or len(whatif_samples) <= ckpt_k + horizon + 1:
                    continue

                # Extract exact monitored outputs across t=k+1..k+m
                b_win = [
                    {"cycle": ckpt_k + d, "outputs": {s: str(base_samples[ckpt_k + d].get(s, "x")) for s in out_sigs}}
                    for d in range(1, horizon + 1)
                ]
                w_win = [
                    {"cycle": ckpt_k + d, "outputs": {s: str(whatif_samples[ckpt_k + d].get(s, "x")) for s in out_sigs}}
                    for d in range(1, horizon + 1)
                ]
                if b_win != w_win:
                    found_mut = (mut_desc, b_win, w_win, base_samples, whatif_samples)
                    break

            if found_mut is None:
                continue

            mut_desc, b_win, w_win, base_samples, whatif_samples = found_mut
            ckpt_state = {s: str(base_samples[ckpt_k].get(s, "x")) for s in all_sigs}
            base_stim = [
                {"cycle": ckpt_k + d, "inputs": {s: str(base_samples[ckpt_k + d].get(s, "x")) for s in tb_inputs}}
                for d in range(1, horizon + 1)
            ]
            whatif_stim = [
                {"cycle": ckpt_k + d, "inputs": {s: str(whatif_samples[ckpt_k + d].get(s, "x")) for s in tb_inputs}}
                for d in range(1, horizon + 1)
            ]

            gold_obj = {
                "checkpoint_cycle": ckpt_k,
                "baseline_cycles": b_win,
                "whatif_cycles": w_win,
                "final_baseline": b_win[-1]["outputs"],
                "final_whatif": w_win[-1]["outputs"],
            }
            idx_r = len(rows)
            row_id = f"w29c_t3c_rtl_{split}_{idx_r:02d}_{m['module_name']}_k{ckpt_k}"
            verilog_snip = m["verilog"][:7500]
            user_prompt = (
                f"Mid-Simulation `iverilog` VCD Cycle t={ckpt_k} Resume & Counterfactual (`{pattern}`)\n"
                f"Real OSS Verilog module `{m['module_name']}` from `{m['repo']}` (`{m['oss_file']}`)\n"
                f"Clock: `{m['clock_signal']}`, Monitored outputs: `{out_sigs}`, Continuation horizon: `m={horizon}` cycles (`t={ckpt_k+1}..{ckpt_k+horizon}`).\n\n"
                f"### Real OSS Verilog Source\n```verilog\n{verilog_snip}\n```\n\n"
                f"### Exact VCD Signal Snapshot at Cycle t={ckpt_k}\n```json\n{json.dumps(ckpt_state, indent=2)}\n```\n\n"
                f"### Baseline Input Stimulus (Cycles t={ckpt_k+1}..{ckpt_k+horizon})\n```json\n{json.dumps(base_stim, indent=2)}\n```\n\n"
                f"### Counterfactual ('What-If') Input Stimulus Override ({mut_desc})\n```json\n{json.dumps(whatif_stim, indent=2)}\n```\n\n"
                f"Predict exact JSON: `{{\"checkpoint_cycle\": {ckpt_k}, \"baseline_cycles\": [...], \"whatif_cycles\": [...], \"final_baseline\": {{...}}, \"final_whatif\": {{...}}}}`."
            )
            messages = [
                {"role": "system", "content": TRACK3_RTL_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": (
                                f"Stepping real OSS module `{m['module_name']}` forward {horizon} posedge cycles from exact VCD state at cycle t={ckpt_k}. "
                                f"Under baseline stimulus, cycle t={ckpt_k + horizon} outputs reach {gold_obj['final_baseline']}. "
                                f"Under counterfactual stimulus ({mut_desc}), cycle t={ckpt_k + horizon} outputs diverge to {gold_obj['final_whatif']}."
                            ),
                        },
                        {"type": "text", "text": json.dumps(gold_obj, indent=2)},
                    ],
                },
            ]
            verifier = {
                "kind": "comp_midrun_iverilog_vcd",
                "checkpoint_cycle": ckpt_k,
                "horizon": horizon,
                "monitored_signals": out_sigs,
                "expected": gold_obj,
            }
            rows.append(
                _make_row(
                    row_id=row_id,
                    split=split,
                    track="comp-midrun-resume-whatif",
                    subtask="midrun_iverilog_vcd_resume",
                    compositional_pattern=pattern,
                    oss_repos=[m["repo"]],
                    oss_license=m["license"],
                    oss_file=m["oss_file"],
                    messages=messages,
                    verifier=verifier,
                )
            )
        if len(rows) >= count:
            break

    assert len(rows) >= count, f"Expected {count} {split} Track 3C iverilog rows, got {len(rows)}"
    return rows[:count]


def build_track3_all(existing_eval: set[str], seed: int = 2903) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    train_rows = (
        build_track3a_fs_cli_rows("train", 22, existing_eval, rng)
        + build_track3b_gdb_rows("train", 22, existing_eval, rng)
        + build_track3c_iverilog_rows("train", 22, existing_eval, rng)
    )
    eval_rows = (
        build_track3a_fs_cli_rows("eval", 7, existing_eval, rng)
        + build_track3b_gdb_rows("eval", 7, existing_eval, rng)
        + build_track3c_iverilog_rows("eval", 7, existing_eval, rng)
    )
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier: `verify_wave29c_prediction(row, pred_text=None)`
# ---------------------------------------------------------------------------

def _exact_semantic_equal(a: Any, b: Any, *, float_tol: float = 1e-4) -> bool:
    """Strict semantic equality: exact int equality (never bool==int, never float==int),
    strict finite float tolerance, exact string/dict/list structure.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, int) or isinstance(b, int):
        # Reject int vs float type mismatch!
        return False
    if isinstance(a, float) and isinstance(b, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return abs(a - b) <= float_tol
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_exact_semantic_equal(x, y, float_tol=float_tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(
            _exact_semantic_equal(a[k], b[k], float_tol=float_tol) for k in a
        )
    return a is None and b is None


def _world_state_value_equal(a: Any, b: Any, *, float_tol: float = 1e-4) -> bool:
    """Compare two `world_state[k]` values semantically.

    If one side is a JSON-encoded string (e.g. `'{"ids": [6, 7]}'`) and the other side is a
    parsed `dict` or `list` (or both are JSON-encoded strings representing dicts/lists), parse
    strictly (rejecting `NaN`/`Infinity`) and compare via `_exact_semantic_equal` (preserving
    exact int vs bool equality, never allowing `True == 1`).
    """
    if _exact_semantic_equal(a, b, float_tol=float_tol):
        return True
    if isinstance(a, str) and isinstance(b, (dict, list)):
        try:
            parsed = strict_json_loads(a.strip())
        except Exception:
            return False
        if _has_nonfinite(parsed) or not isinstance(parsed, (dict, list)):
            return False
        return _exact_semantic_equal(parsed, b, float_tol=float_tol)
    if isinstance(b, str) and isinstance(a, (dict, list)):
        try:
            parsed = strict_json_loads(b.strip())
        except Exception:
            return False
        if _has_nonfinite(parsed) or not isinstance(parsed, (dict, list)):
            return False
        return _exact_semantic_equal(a, parsed, float_tol=float_tol)
    if isinstance(a, str) and isinstance(b, str):
        sa, sb = a.strip(), b.strip()
        if (sa.startswith("{") and sb.startswith("{")) or (sa.startswith("[") and sb.startswith("[")):
            try:
                pa = strict_json_loads(sa)
                pb = strict_json_loads(sb)
            except Exception:
                return False
            if _has_nonfinite(pa) or _has_nonfinite(pb):
                return False
            if isinstance(pa, (dict, list)) and isinstance(pb, (dict, list)):
                return _exact_semantic_equal(pa, pb, float_tol=float_tol)
    return False


def _world_state_semantic_equal(pred_ws: Any, gold_ws: Any, *, float_tol: float = 1e-4) -> bool:
    """Compare two `world_state` dicts semantically (including JSON-encoded string vs dict/list)."""
    if not isinstance(pred_ws, dict) or not isinstance(gold_ws, dict):
        return False
    if set(pred_ws.keys()) != set(gold_ws.keys()):
        return False
    return all(_world_state_value_equal(pred_ws[k], gold_ws[k], float_tol=float_tol) for k in gold_ws)


def _fs_cli_branch_equal(pred_branch: Any, gold_branch: Any, *, float_tol: float = 1e-4) -> bool:
    """Compare a Track 3A `baseline` or `whatif` branch dict (`stdout` + `world_state`)."""
    if not isinstance(pred_branch, dict) or not isinstance(gold_branch, dict):
        return False
    if set(pred_branch.keys()) != set(gold_branch.keys()):
        return False
    for k in gold_branch:
        if k == "world_state":
            if not _world_state_semantic_equal(pred_branch[k], gold_branch[k], float_tol=float_tol):
                return False
        else:
            if not _exact_semantic_equal(pred_branch[k], gold_branch[k], float_tol=float_tol):
                return False
    return True


def _coerce_theta_mapping(
    raw: Any,
    param_order: list[str],
    *,
    field_name: str = "theta",
) -> tuple[bool, dict[str, float] | None, str]:
    """Coerce a Track 1 parameter vector from EITHER a keyed dict `{k: v}` OR a positional list `[v0, ...]`."""
    if isinstance(raw, dict):
        out: dict[str, float] = {}
        for p in param_order:
            if p not in raw or not _is_finite_num(raw[p]):
                return False, None, f"missing or non-finite `{field_name}.{p}`"
            out[p] = float(raw[p])
        return True, out, "ok"
    if isinstance(raw, (list, tuple)):
        if len(raw) != len(param_order):
            return False, None, f"`{field_name}` list length {len(raw)} != expected {len(param_order)}"
        out = {}
        for idx, p in enumerate(param_order):
            val = raw[idx]
            if not _is_finite_num(val):
                return False, None, f"non-finite or non-numeric `{field_name}[{idx}]` ({p})"
            out[p] = float(val)
        return True, out, "ok"
    return False, None, f"missing dict or list `{field_name}`"


def _validate_track1_structured_theta(
    obj: dict[str, Any],
    param_order: list[str],
    param_bounds: dict[str, tuple[float, float]],
) -> tuple[bool, dict[str, float] | None, str]:
    """Validate `theta_0`, `delta_theta`, `theta_final = theta_0 + delta_theta`, and `q10_theta`.

    Accepts either a keyed JSON object `{param: num, ...}` or a positional numeric list `[v0, ...]`
    of length `len(param_order)` for `theta_0`, `delta_theta`, and `theta_final`.
    """
    parsed: dict[str, dict[str, float]] = {}
    for key in ("theta_0", "delta_theta", "theta_final"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            try:
                val = strict_json_loads(val)
            except Exception as exc:
                return False, None, f"invalid JSON string `{key}`: {exc}"
        ok_m, mapped, err_m = _coerce_theta_mapping(val, param_order, field_name=key)
        if not ok_m or mapped is None:
            return False, None, err_m
        parsed[key] = mapped

    t0 = parsed["theta_0"]
    dt = parsed["delta_theta"]
    tf = parsed["theta_final"]

    for p in param_order:
        if abs((t0[p] + dt[p]) - tf[p]) > 1e-2:
            return False, None, f"inconsistent delta on `{p}`: {t0[p]} + {dt[p]} != {tf[p]}"
        lo, hi = param_bounds[p]
        if tf[p] < lo - 0.5 or tf[p] > hi + 0.5:
            return False, None, f"out-of-bounds `{p}`={tf[p]} not in [{lo}, {hi}]"

    ok_q10, q10_msg = _verify_q10_theta(obj.get("q10_theta"), tf, param_order, param_bounds)
    if not ok_q10:
        return False, None, q10_msg
    return True, tf, "ok"


def verify_wave29c_prediction(
    row: dict[str, Any],
    pred_text: str | None = None,
) -> dict[str, Any]:
    """Unified deterministic verifier covering all 3 Wave 29C tracks (7 sub-verifier kinds)."""
    v = row.get("verifier") or {}
    kind = str(v.get("kind") or "")
    raw_text = _extract_final_assistant_text(row) if pred_text is None else str(pred_text)

    ok_json, obj, err_json = _parse_strict_json_from_text(raw_text)
    if not ok_json or not isinstance(obj, dict):
        return {"passed": False, "score": 0.0, "kind": kind, "error": err_json}

    # ---- Track 1A: 3D Mesh Pose Closed-Loop ----
    if kind == "comp_pose_closed_loop":
        p_order = list(v.get("param_order") or v["param_names"])
        p_bounds = {k: (float(b[0]), float(b[1])) for k, b in v["param_bounds"].items()}
        ok_th, tf, msg = _validate_track1_structured_theta(obj, p_order, p_bounds)
        if not ok_th or tf is None:
            return {"passed": False, "score": 0.0, "kind": kind, "error": msg}
        mesh_path = w23.resolve_repo_path(v["mesh_obj"])
        tgt_path = w23.resolve_repo_path(v["target_png"])
        with Image.open(tgt_path) as im:
            tgt_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        _, metrics = _eval_pose_candidate(
            mesh_path,
            tgt_rgb,
            tf,
            v["camera"],
            v["base_color"],
            int(v.get("render_size", 256)),
            float(v["min_ssim"]),
            float(v["min_iou"]),
        )
        return {"passed": bool(metrics["passed"]), "score": float(metrics["score"]), "kind": kind, "metrics": metrics}

    # ---- Track 1B: WebGL2 GLSL Shader Closed-Loop ----
    if kind == "comp_shader_closed_loop":
        p_order = list(v.get("param_order") or v["param_names"])
        p_bounds = {k: (float(b[0]), float(b[1])) for k, b in v["param_bounds"].items()}
        ok_th, tf, msg = _validate_track1_structured_theta(obj, p_order, p_bounds)
        if not ok_th or tf is None:
            return {"passed": False, "score": 0.0, "kind": kind, "error": msg}
        tgt_path = w23.resolve_repo_path(v["target_png"])
        with Image.open(tgt_path) as im:
            tgt_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        worker = _get_glsl_worker()
        try:
            _, metrics = _eval_shader_candidate(
                worker,
                str(v["glsl_template"]),
                str(v["input_scene"]),
                tgt_rgb,
                tf,
                float(v["min_ssim"]),
                float(v["max_l1"]),
            )
        except Exception as exc:
            return {"passed": False, "score": 0.0, "kind": kind, "error": str(exc)}
        return {"passed": bool(metrics["passed"]), "score": float(metrics["score"]), "kind": kind, "metrics": metrics}

    # ---- Track 1C: DSP Filter Spectral Closed-Loop ----
    if kind == "comp_dsp_closed_loop":
        p_order = list(v.get("param_order") or v["param_names"])
        p_bounds = {k: (float(b[0]), float(b[1])) for k, b in v["param_bounds"].items()}
        ok_th, tf, msg = _validate_track1_structured_theta(obj, p_order, p_bounds)
        if not ok_th or tf is None:
            return {"passed": False, "score": 0.0, "kind": kind, "error": msg}
        inp_path = w23.resolve_repo_path(v["input_npy"])
        x = np.load(inp_path).astype(np.float32)
        fs = float(v["fs"])
        dsp_mode = str(v["dsp_mode"])
        y_target = _apply_dsp_chain(x, fs, v["gt_theta"], dsp_mode)
        try:
            _, metrics = _eval_dsp_candidate(
                x, y_target, fs, tf, dsp_mode, float(v["min_snr_db"]), float(v["max_fft_l2"])
            )
        except Exception as exc:
            return {"passed": False, "score": 0.0, "kind": kind, "error": str(exc)}
        return {"passed": bool(metrics["passed"]), "score": float(metrics["score"]), "kind": kind, "metrics": metrics}

    # ---- Track 2: Full-Stack SQLite -> Backend JSON -> Browser DOM -> Reload ----
    if kind == "comp_db_browser_reload":
        mig_sql = obj.get("migration_sql")
        qry_sql = obj.get("query_sql")
        files = obj.get("files")
        if not isinstance(mig_sql, str) or not isinstance(qry_sql, str) or not isinstance(files, dict):
            return {"passed": False, "score": 0.0, "kind": kind, "error": "missing migration_sql, query_sql, or files dict"}
        for req_f in ("index.html", "styles.css", "app.js"):
            if not isinstance(files.get(req_f), str) or not files[req_f].strip():
                return {"passed": False, "score": 0.0, "kind": kind, "error": f"missing non-empty files[{req_f!r}]"}
        if "api/data.json" not in files["app.js"] or "fetch(" not in files["app.js"]:
            return {"passed": False, "score": 0.0, "kind": kind, "error": "app.js must fetch live backend api/data.json"}

        ok_sql, pred_rows, sql_err = _run_sqlite3_cli_json(str(v["base_sql"]), mig_sql, qry_sql)
        if not ok_sql:
            return {"passed": False, "score": 0.0, "kind": kind, "error": sql_err}
        exp_rows = v["expected_sql_rows"]
        if not _exact_semantic_equal(pred_rows, exp_rows, float_tol=1e-3):
            return {
                "passed": False,
                "score": 0.0,
                "kind": kind,
                "error": f"sqlite3 output mismatch (got {len(pred_rows)} rows vs expected {len(exp_rows)})",
            }
        target_png = w23.resolve_repo_path(v["target_png"])
        web_res = _run_track2_chrome_verify(
            files,
            str(v["vendor_css"]),
            pred_rows,
            str(v["pass1_js"]),
            str(v["pass2_js"]),
            target_png,
            width=int(v.get("width", 720)),
            height=int(v.get("height", 480)),
            min_ssim=float(v.get("min_ssim", 0.88)),
            min_text_f1=float(v.get("min_text_f1", 0.90)),
            expected_visible_text=str(v.get("expected_visible_text") or ""),
        )
        score = round(0.5 * float(web_res.get("ssim", 0.0)) + 0.5 * (1.0 if web_res.get("passed") else 0.0), 4)
        return {"passed": bool(web_res.get("passed")), "score": score, "kind": kind, "metrics": web_res}

    # ---- Track 3A: Mid-Run FS/CLI Resume & What-If ----
    if kind == "comp_midrun_fs_cli":
        exp = v["expected"]
        for branch in ("baseline", "whatif"):
            if not isinstance(obj.get(branch), dict):
                return {"passed": False, "score": 0.0, "kind": kind, "error": f"missing `{branch}` dict"}
        b_ok = _fs_cli_branch_equal(obj["baseline"], exp["baseline"])
        w_ok = _fs_cli_branch_equal(obj["whatif"], exp["whatif"])
        passed = bool(b_ok and w_ok)
        score = (0.5 if b_ok else 0.0) + (0.5 if w_ok else 0.0)
        return {"passed": passed, "score": score, "kind": kind, "baseline_ok": b_ok, "whatif_ok": w_ok}

    # ---- Track 3B: `gdb` x86-64 -O2 Mid-Function Register Checkpoint Resume ----
    if kind == "comp_midrun_gdb_x86":
        exp = v["expected"]
        for ik in ("baseline_rax", "whatif_rax", "delta_rax"):
            if not _is_strict_int(obj.get(ik)):
                return {"passed": False, "score": 0.0, "kind": kind, "error": f"`{ik}` must be strict int"}
        for hk in ("baseline_rax_hex", "whatif_rax_hex"):
            if not isinstance(obj.get(hk), str):
                return {"passed": False, "score": 0.0, "kind": kind, "error": f"`{hk}` must be hex string"}
        b_ok = (
            obj["baseline_rax"] == exp["baseline_rax"]
            and obj["baseline_rax_hex"].strip().lower() == exp["baseline_rax_hex"].lower()
        )
        w_ok = (
            obj["whatif_rax"] == exp["whatif_rax"]
            and obj["whatif_rax_hex"].strip().lower() == exp["whatif_rax_hex"].lower()
        )
        d_ok = (
            obj["delta_rax"] == exp["delta_rax"]
            and obj["delta_rax"] == (obj["whatif_rax"] - obj["baseline_rax"])
        )
        passed = bool(b_ok and w_ok and d_ok)
        return {"passed": passed, "score": 1.0 if passed else 0.0, "kind": kind, "baseline_ok": b_ok, "whatif_ok": w_ok, "delta_ok": d_ok}

    # ---- Track 3C: `iverilog` VCD Mid-Simulation Cycle t=k Resume ----
    if kind == "comp_midrun_iverilog_vcd":
        exp = v["expected"]
        if not _is_strict_int(obj.get("checkpoint_cycle")) or obj["checkpoint_cycle"] != exp["checkpoint_cycle"]:
            return {"passed": False, "score": 0.0, "kind": kind, "error": "checkpoint_cycle mismatch or non-int"}
        b_ok = _exact_semantic_equal(obj.get("baseline_cycles"), exp["baseline_cycles"])
        w_ok = _exact_semantic_equal(obj.get("whatif_cycles"), exp["whatif_cycles"])
        fb_ok = _exact_semantic_equal(obj.get("final_baseline"), exp["final_baseline"])
        fw_ok = _exact_semantic_equal(obj.get("final_whatif"), exp["final_whatif"])
        passed = bool(b_ok and w_ok and fb_ok and fw_ok)
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "kind": kind,
            "baseline_ok": b_ok,
            "whatif_ok": w_ok,
            "final_ok": bool(fb_ok and fw_ok),
        }

    return {"passed": False, "score": 0.0, "kind": kind, "error": f"unknown verifier kind: {kind!r}"}


# ---------------------------------------------------------------------------
# Strict Audit Suite, Negative Rejection Tests, and TmlV0Renderer 65K Dry-Run
# ---------------------------------------------------------------------------

def _make_negative_cases_for_row(row: dict[str, Any]) -> list[tuple[str, str]]:
    """Generate targeted negative predictions (wrong/unmutated/stale/NaN/dangling tool_call) that MUST be rejected."""
    v = row["verifier"]
    kind = v["kind"]
    gold_txt = _extract_final_assistant_text(row)
    gold_obj = strict_json_loads(gold_txt)
    cases: list[tuple[str, str]] = []

    # 1. NaN injection (must be rejected on EVERY track!)
    nan_txt = re.sub(r":\s*-?\d+(?:\.\d+)?", ": NaN", gold_txt, count=1)
    if nan_txt == gold_txt:
        nan_txt = '{"bad": NaN}'
    cases.append(("nan_literal", nan_txt))

    # 2. Dangling <tool_call> in final submission (must be rejected on EVERY track!)
    cases.append(("dangling_tool_call", f"<tool_call>{gold_txt}</tool_call>"))

    # 3. Domain-specific wrong / stale / unmutated negatives
    if kind in ("comp_pose_closed_loop", "comp_shader_closed_loop", "comp_dsp_closed_loop"):
        # Stale Turn-1 unrefined theta_0 submitted as theta_final!
        stale = copy.deepcopy(gold_obj)
        stale["theta_final"] = copy.deepcopy(v["turn1_theta"])
        stale["delta_theta"] = {k: 0.0 for k in v["param_order"]}
        stale["q10_theta"] = _encode_theta_q10(
            v["turn1_theta"],
            list(v["param_order"]),
            {k: (float(b[0]), float(b[1])) for k, b in v["param_bounds"].items()},
        )
        cases.append(("stale_turn1_theta", json.dumps(stale)))
    elif kind == "comp_db_browser_reload":
        # Stale v1 app (missing migration / reload persistence)
        stale_v1 = {
            "migration_sql": "",
            "query_sql": v["v1_query_sql"],
            "files": v["v1_files"],
        }
        cases.append(("stale_v1_unmigrated", json.dumps(stale_v1)))
        # Right SQL but broken localStorage persistence (stripped localStorage.setItem)
        broken_reload = copy.deepcopy(gold_obj)
        broken_reload["files"]["app.js"] = re.sub(r"localStorage\.setItem\([^;]+\);", "// persistence broken", broken_reload["files"]["app.js"])
        cases.append(("broken_reload_persistence", json.dumps(broken_reload)))
    elif kind == "comp_midrun_fs_cli":
        # Unmutated counterfactual (whatif == baseline)
        unmut = copy.deepcopy(gold_obj)
        unmut["whatif"] = copy.deepcopy(gold_obj["baseline"])
        cases.append(("unmutated_whatif_equals_baseline", json.dumps(unmut)))
    elif kind == "comp_midrun_gdb_x86":
        # Unmutated counterfactual (whatif_rax == baseline_rax)
        unmut = copy.deepcopy(gold_obj)
        unmut["whatif_rax"] = gold_obj["baseline_rax"]
        unmut["whatif_rax_hex"] = gold_obj["baseline_rax_hex"]
        unmut["delta_rax"] = 0
        cases.append(("unmutated_gdb_whatif", json.dumps(unmut)))
        # Float instead of exact int (must reject!)
        fl = copy.deepcopy(gold_obj)
        fl["baseline_rax"] = float(gold_obj["baseline_rax"]) + 0.0
        cases.append(("float_instead_of_int", json.dumps(fl)))
    elif kind == "comp_midrun_iverilog_vcd":
        # Unmutated counterfactual (whatif_cycles == baseline_cycles)
        unmut = copy.deepcopy(gold_obj)
        unmut["whatif_cycles"] = copy.deepcopy(gold_obj["baseline_cycles"])
        unmut["final_whatif"] = copy.deepcopy(gold_obj["final_baseline"])
        cases.append(("unmutated_vcd_whatif", json.dumps(unmut)))

    return cases


def run_tml_v0_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Hydrate ImageChunks and tokenize 100% of train & eval rows via `TmlV0Renderer` (zero API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)
    train_on_what = TrainOnWhat.CUSTOMIZED

    def _hydrate(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
        mm_count = 0
        failed: list[dict[str, str]] = []
        for r in rows:
            try:
                msgs = _hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                row_imgs = 0
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    n_img = sum(1 for c in mi.chunks if type(c).__name__ == "ImageChunk")
                    row_imgs = max(row_imgs, n_img)
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    if float((weights > 0).sum().item()) <= 0:
                        raise ValueError("zero trainable tokens")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                if r.get("image_paths") and row_imgs < len(r["image_paths"]):
                    raise ValueError(f"expected >={len(r['image_paths'])} ImageChunks, got {row_imgs}")
                if row_imgs > 0:
                    mm_count += 1
                lengths.append(row_max)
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
            "multimodal_rows": mm_count,
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "sample_failures": failed[:5],
        }

    summary["overall_max_tokens"] = overall_max
    summary["all_ok"] = all_ok
    return summary


def run_full_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    existing_eval_repos: set[str],
    *,
    skip_dry_run: bool = False,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Run 100% gold verification, targeted negative rejection, repo-disjointness, monotonic lift, and 65K TmlV0Renderer dry-run."""
    t0 = time.time()

    # 1. Repo disjointness across train, eval, and ALL existing eval benchmarks under runs/
    train_repos = {_normalize_repo_name(rp) for r in train_rows for rp in (r.get("oss_repos") or [r.get("oss_repo", "")]) if rp}
    eval_repos = {_normalize_repo_name(rp) for r in eval_rows for rp in (r.get("oss_repos") or [r.get("oss_repo", "")]) if rp}
    ov_train_eval = sorted(train_repos & eval_repos)
    ov_train_existing = sorted(train_repos & existing_eval_repos)
    ov_eval_existing = sorted(eval_repos & existing_eval_repos)
    zero_overlap = not (ov_train_eval or ov_train_existing or ov_eval_existing)

    # 2. Compositional holdout disjointness check (eval patterns strictly unseen in train!)
    train_patterns = {str(r["compositional_pattern"]) for r in train_rows}
    eval_patterns = {str(r["compositional_pattern"]) for r in eval_rows}
    pattern_overlap = sorted(train_patterns & eval_patterns)

    # 3. 100% Gold verification (parallelize CPU/Chrome tracks; GLSL worker is thread-safe with lock or sequential)
    def _verify_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
        gold_pass = 0
        gold_fails: list[dict[str, Any]] = []
        # Verify Track 1B shader rows sequentially (shared WebGL2 worker), others in parallel
        shader_rows = [r for r in rows if r["verifier"]["kind"] == "comp_shader_closed_loop"]
        other_rows = [r for r in rows if r["verifier"]["kind"] != "comp_shader_closed_loop"]

        results_map: dict[str, dict[str, Any]] = {}
        for r in shader_rows:
            results_map[r["id"]] = verify_wave29c_prediction(r)
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(verify_wave29c_prediction, r): r["id"] for r in other_rows}
            for fut in as_completed(futs):
                results_map[futs[fut]] = fut.result()

        by_track: dict[str, Counter[str]] = defaultdict(Counter)
        by_subtask: dict[str, Counter[str]] = defaultdict(Counter)
        for r in rows:
            res = results_map[r["id"]]
            by_track[r["track"]]["total"] += 1
            by_subtask[r["subtask"]]["total"] += 1
            if res.get("passed"):
                gold_pass += 1
                by_track[r["track"]]["gold_passed"] += 1
                by_subtask[r["subtask"]]["gold_passed"] += 1
            else:
                gold_fails.append({"id": r["id"], "kind": r["verifier"]["kind"], "error": res.get("error"), "metrics": res.get("metrics")})
        return {
            "total": len(rows),
            "gold_passed": gold_pass,
            "gold_pass_rate": round(gold_pass / max(len(rows), 1), 4),
            "gold_failures": gold_fails[:10],
            "by_track": {k: dict(v) for k, v in sorted(by_track.items())},
            "by_subtask": {k: dict(v) for k, v in sorted(by_subtask.items())},
        }

    print("[Wave 29C] Auditing 100% gold verification on train & eval...", flush=True)
    train_gold = _verify_split(train_rows)
    eval_gold = _verify_split(eval_rows)

    # 4. Track 1 strictly monotonic positive lift & negative Turn-1 audit
    t1_all = [r for r in (train_rows + eval_rows) if r["track"] == "comp-num-visual-closed-loop"]
    t1_monotonic_ok = sum(1 for r in t1_all if float(r["verifier"]["monotonic_lift"]) > 0.0)
    t1_turn1_fail_ok = sum(1 for r in t1_all if not bool(r["verifier"]["turn1_metrics"]["passed"]))
    t1_mean_lift = round(sum(float(r["verifier"]["monotonic_lift"]) for r in t1_all) / max(len(t1_all), 1), 4)

    # 5. Negative rejection suite across EVERY subtask & split!
    print("[Wave 29C] Running negative rejection suite (wrong/unmutated/stale/NaN/dangling tool_call)...", flush=True)
    neg_sample: list[dict[str, Any]] = []
    seen_buckets: Counter[tuple[str, str]] = Counter()
    for r in train_rows + eval_rows:
        b = (r["split"], r["subtask"])
        if seen_buckets[b] < 3:
            seen_buckets[b] += 1
            neg_sample.append(r)

    neg_total = 0
    neg_rejected = 0
    neg_leaks: list[dict[str, Any]] = []
    for r in neg_sample:
        for case_name, bad_txt in _make_negative_cases_for_row(r):
            neg_total += 1
            res = verify_wave29c_prediction(r, pred_text=bad_txt)
            if not res.get("passed"):
                neg_rejected += 1
            else:
                neg_leaks.append({"id": r["id"], "subtask": r["subtask"], "case": case_name, "res": res})

    # 6. TmlV0Renderer 65K tokenization dry-run (local, zero API calls)
    if skip_dry_run:
        dry_run = {"skipped": True, "all_ok": True}
    else:
        print(f"[Wave 29C] Running local TmlV0Renderer 65K dry-run (max_ctx={max_ctx}, zero API calls)...", flush=True)
        dry_run = run_tml_v0_dry_run(train_rows, eval_rows, max_ctx=max_ctx)

    # 7. Overall pass gate
    counts_ok = (
        len(train_rows) >= 170
        and len(eval_rows) >= 51
        and train_gold["by_track"].get("comp-num-visual-closed-loop", {}).get("total", 0) >= 60
        and eval_gold["by_track"].get("comp-num-visual-closed-loop", {}).get("total", 0) >= 18
        and train_gold["by_track"].get("comp-db-backend-browser-reload", {}).get("total", 0) >= 50
        and eval_gold["by_track"].get("comp-db-backend-browser-reload", {}).get("total", 0) >= 15
        and train_gold["by_track"].get("comp-midrun-resume-whatif", {}).get("total", 0) >= 60
        and eval_gold["by_track"].get("comp-midrun-resume-whatif", {}).get("total", 0) >= 18
    )
    overall_passed = bool(
        counts_ok
        and train_gold["gold_passed"] == len(train_rows)
        and eval_gold["gold_passed"] == len(eval_rows)
        and neg_rejected == neg_total
        and neg_total > 0
        and t1_monotonic_ok == len(t1_all)
        and t1_turn1_fail_ok == len(t1_all)
        and zero_overlap
        and len(pattern_overlap) == 0
        and bool(dry_run.get("all_ok"))
    )

    return {
        "schema": "wave29c-compositional-workflows-audit/v1",
        "wave": "wave29c-compositional-workflows",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "passed": overall_passed,
        "unified_verifier": "tools/wave29c_compositional_workflows.py:verify_wave29c_prediction",
        "counts": {
            "train_total": len(train_rows),
            "eval_total": len(eval_rows),
            "train_by_track": {k: v["total"] for k, v in train_gold["by_track"].items()},
            "eval_by_track": {k: v["total"] for k, v in eval_gold["by_track"].items()},
            "train_by_subtask": {k: v["total"] for k, v in train_gold["by_subtask"].items()},
            "eval_by_subtask": {k: v["total"] for k, v in eval_gold["by_subtask"].items()},
            "counts_meet_targets": counts_ok,
        },
        "gold_verification": {
            "train": train_gold,
            "eval": eval_gold,
        },
        "negative_rejection": {
            "total_cases": neg_total,
            "rejected": neg_rejected,
            "rejection_rate": round(neg_rejected / max(neg_total, 1), 4),
            "leaks": neg_leaks,
        },
        "track1_closed_loop_lift": {
            "total_rows": len(t1_all),
            "strictly_monotonic_positive": t1_monotonic_ok,
            "turn1_fails_final_threshold": t1_turn1_fail_ok,
            "mean_positive_lift": t1_mean_lift,
        },
        "compositional_holdout": {
            "train_patterns": sorted(train_patterns),
            "eval_patterns": sorted(eval_patterns),
            "pattern_overlap": pattern_overlap,
            "strictly_unseen_eval_patterns": len(pattern_overlap) == 0,
        },
        "repo_disjointness": {
            "train_repos": sorted(train_repos),
            "eval_repos": sorted(eval_repos),
            "unique_train_repos": len(train_repos),
            "unique_eval_repos": len(eval_repos),
            "existing_eval_repos_scanned": len(existing_eval_repos),
            "overlap_train_vs_eval": ov_train_eval,
            "overlap_train_vs_existing_evals": ov_train_existing,
            "overlap_eval_vs_existing_evals": ov_eval_existing,
            "zero_overlap": zero_overlap,
        },
        "tml_v0_dry_run": dry_run,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit Wave 29C Compositional Workflows dataset.")
    parser.add_argument("--seed", type=int, default=2929)
    parser.add_argument("--max-ctx", type=int, default=65536)
    parser.add_argument("--skip-dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true", help="Audit existing train.jsonl/eval.jsonl without regenerating.")
    args = parser.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_eval = collect_all_existing_eval_repos(exclude_wave29c=True)
    print(f"[Wave 29C] Scanned {len(existing_eval)} unique repos across all existing eval benchmarks under runs/.", flush=True)

    train_path = OUT_DIR / "train.jsonl"
    eval_path = OUT_DIR / "eval.jsonl"
    audit_path = OUT_DIR / "audit.json"

    if args.audit_only:
        train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        print("[Wave 29C] Building Track 1 (comp-num-visual-closed-loop: 60 train / 18 eval)...", flush=True)
        t1_tr, t1_ev = build_track1_all(existing_eval, seed=args.seed + 1)
        print(f"  Track 1 complete: {len(t1_tr)} train / {len(t1_ev)} eval", flush=True)

        print("[Wave 29C] Building Track 2 (comp-db-backend-browser-reload: 54 train / 18 eval)...", flush=True)
        rng2 = random.Random(args.seed + 2)
        t2_tr = build_track2_rows("train", 54, existing_eval, rng2)
        t2_ev = build_track2_rows("eval", 18, existing_eval, rng2)
        print(f"  Track 2 complete: {len(t2_tr)} train / {len(t2_ev)} eval", flush=True)

        print("[Wave 29C] Building Track 3 (comp-midrun-resume-whatif: 66 train / 21 eval)...", flush=True)
        t3_tr, t3_ev = build_track3_all(existing_eval, seed=args.seed + 3)
        print(f"  Track 3 complete: {len(t3_tr)} train / {len(t3_ev)} eval", flush=True)

        train_rows = t1_tr + t2_tr + t3_tr
        eval_rows = t1_ev + t2_ev + t3_ev
        _write_jsonl(train_path, train_rows)
        _write_jsonl(eval_path, eval_rows)
        print(f"[Wave 29C] Wrote {len(train_rows)} train rows -> {train_path}", flush=True)
        print(f"[Wave 29C] Wrote {len(eval_rows)} eval rows  -> {eval_path}", flush=True)

    audit = run_full_audit(
        train_rows,
        eval_rows,
        existing_eval,
        skip_dry_run=args.skip_dry_run,
        max_ctx=args.max_ctx,
    )
    audit["total_pipeline_sec"] = round(time.time() - t_start, 2)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Wave 29C] Wrote audit -> {audit_path} (passed={audit['passed']}, elapsed={audit['total_pipeline_sec']}s)", flush=True)
    if not audit["passed"]:
        print(json.dumps(audit, indent=2)[:4000], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
