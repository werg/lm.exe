#!/usr/bin/env python3
"""Wave 27A: Multi-Turn Error-Recovery Environment Trajectories (100% Real OSS).

Executes real multi-turn error-recovery trajectories live through all 3 interactive
engineering environments:
  1. `WebRepoEnv`    (50 train / 12 eval): 18 real OSS CSS frameworks (train) + 4 fresh
     OSS CSS frameworks (eval), 5 diverse multi-file app architectures (`crud_dashboard`,
     `sortable_data_table`, `multistep_wizard`, `kanban_board`, `settings_live_preview`),
     capturing real Chromium `console_errors`, `failed_checks`, and `TARGET | CANDIDATE | 3x DIFF` PNGs.
  2. `MeshCadEnv`    (50 train / 12 eval): real `.obj`/`.stl`/`.glb`/`.ply`/`.off` OSS meshes
     (train strictly excluding `CadQuery`, `fogleman/sdf`, `KhronosGroup/glTF-Sample-Assets`,
     `mikedh/trimesh`, `BelfrySCAD/BOSL2`; eval from `vcglib`, `PyMesh`, `open3d_downloads`),
     covering multi-defect mesh repair + compound manifold CSG failures with real `inspect_mesh()`,
     `run_cad()` diagnostics, and `TARGET | CANDIDATE | 3x DIFF` renders.
  3. `FormalLoopEnv` (50 train / 12 eval): real OSS Lean 4 & Dafny 4 files (strictly
     repo-disjoint from all eval benchmarks), genuine 2-to-3-turn compiler-error -> diagnose ->
     repair -> re-verify loops backed by real local `lean` v4.36 & `dafny verify` v4.11.

Outputs:
  - `runs/wave27a-multiturn-envs/train.jsonl` (150 rows: 50 per env)
  - `runs/wave27a-multiturn-envs/eval.jsonl`  (36 rows: 12 per env)
  - `runs/wave27a-multiturn-envs/audit.json`
  - `runs/wave27a-multiturn-envs/assets/{train,eval}/{web_repo,mesh_cad,formal_loop}/`
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave22c_formal_native as w22c  # noqa: E402
import wave23_web_vision_lib as w23  # noqa: E402
import wave23c_multifile_web as w23c  # noqa: E402
import wave24_3d_lib as w24  # noqa: E402
import wave24b_native_3d as w24b  # noqa: E402
import wave27a_web_architectures as w27w  # noqa: E402
from tinker_multimodal.formal_loop import FormalLoopEnv  # noqa: E402
from tinker_multimodal.mesh_cad_env import MeshCadEnv  # noqa: E402
from tinker_multimodal.visual_loop import format_tool_call  # noqa: E402
from tinker_multimodal.web_repo_env import WebRepoEnv  # noqa: E402


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
OUT_DIR = REPO_ROOT / "runs" / "wave27a-multiturn-envs"
ASSETS_DIR = OUT_DIR / "assets"

MESH_TRAIN_REPOS: list[tuple[str, str, Path]] = [
    ("alecjacobson/common-3d-test-models", "MIT", Path("/tmp/wave24_oss_repos/alecjacobson__common-3d-test-models")),
    ("assimp/assimp", "BSD-3-Clause", Path("/tmp/wave24_oss_repos/assimp__assimp")),
    ("libigl/libigl-tutorial-data", "MPL-2.0", Path("/tmp/wave24_oss_repos/libigl__libigl-tutorial-data")),
    ("openscad/openscad", "GPL-2.0", Path("/tmp/wave24_oss_repos/openscad__openscad")),
    ("tinyobjloader/tinyobjloader", "MIT", Path("/tmp/wave27a_oss_repos/mesh/tinyobjloader__tinyobjloader")),
    ("syoyo/tinygltf", "MIT", Path("/tmp/wave27a_oss_repos/mesh/syoyo__tinygltf")),
]

MESH_EVAL_REPOS: list[tuple[str, str, Path]] = [
    ("cnr-isti-vclab/vcglib", "GPL-3.0", Path("/tmp/wave27a_oss_repos/mesh/cnr-isti-vclab__vcglib")),
    ("PyMesh/PyMesh", "MPL-2.0", Path("/tmp/wave27a_oss_repos/mesh/PyMesh__PyMesh")),
    ("isl-org/open3d_downloads", "MIT", Path("/tmp/wave27a_oss_repos/mesh/isl-org__open3d_downloads")),
]

WEB_SYSTEM_PROMPT = (
    "You are a senior front-end systems engineer working inside an interactive multi-file web workspace "
    "with live headless Chromium verification (`list_files`, `read_file`, `write_file`, `patch_file`, `browser_check`). "
    "Diagnose cross-file CSS selector/layout regressions, Chromium console errors, DOM test failures, and "
    "`TARGET | CANDIDATE | 3x DIFF` visual mismatches. Repair files cleanly one by one, re-run `browser_check()` "
    "until `passed` is `true` with zero console errors, then reply concisely without `<tool_call>` to submit."
)

MESH_CAD_SYSTEM_PROMPT = (
    "You are an expert 3D CAD & Computational Geometry engineer working inside an interactive native "
    "`trimesh`/`manifold3d`/`shapely` environment (`inspect_mesh`, `run_cad`). Inspect raw mesh topology, "
    "test candidate Python scripts with `run_cad(python_code)`, carefully analyze returned runtime exceptions "
    "(including `trimesh` 5.x API rules), volume/winding/watertightness diagnostics, and `TARGET | CANDIDATE | 3x DIFF` "
    "renders, iterate until `passed` is `true`, then emit ONLY the final verified Python code without `<tool_call>`."
)

FORMAL_SYSTEM_PROMPT = (
    "You are an expert formal verification engineer working inside an interactive native compiler/verifier loop "
    "(`check_lean` / `check_dafny`). Never use `sorry`, `admit`, `axiom`, `assume`, or `{:verify false}`, and always "
    "preserve all theorem/lemma/method signatures and `requires`/`ensures` contracts verbatim. Test candidate repairs "
    "with the verifier tool, analyze the exact compiler error lines and goal states, iterate until `passed` is `true`, "
    "and finally output ONLY the complete verified source file inside a single fenced code block without `<tool_call>`."
)


# ---------------------------------------------------------------------------
# Generic Helpers
# ---------------------------------------------------------------------------

def _git_commit(repo_dir: Path) -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if cp.returncode == 0:
            return cp.stdout.strip()
    except Exception:
        pass
    return ""


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s:
            out.append(json.loads(s))
    return out


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _collect_image_paths_from_messages(messages: list[dict[str, Any]]) -> list[str]:
    paths: list[str] = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_path" and part.get("path"):
                    p = str(part["path"])
                    if p not in paths:
                        paths.append(p)
    return paths


def _collect_all_existing_benchmark_repos() -> tuple[set[str], set[str]]:
    """Return `(existing_eval_repos_lower, existing_train_repos_lower)` across all prior waves."""
    runs = REPO_ROOT / "runs"
    eval_repos: set[str] = set()
    train_repos: set[str] = set()

    def _scan(p: Path) -> set[str]:
        found: set[str] = set()
        if not p.is_file():
            return found
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            for src in (r, r.get("meta") or {}, r.get("metadata") or {}, r.get("task") or {}):
                if isinstance(src, dict):
                    for k in ("oss_repo", "repo", "sourceRepo", "source_repo"):
                        v = src.get(k)
                        if isinstance(v, str) and "/" in v and "\n" not in v:
                            found.add(v.lower())
        return found

    for bd in ("web-vision-bench-v1", "3d-model-bench-v1", "formal-exec-bench-v1"):
        d = runs / bd
        if d.is_dir():
            for jf in d.glob("*.jsonl"):
                eval_repos |= _scan(jf)
    for bd in ("wave25-visual-loop", "wave26a-hairy-3d", "wave26b-hairy-web", "wave26c-hairy-sql-jq-formal"):
        eval_repos |= _scan(runs / bd / "eval.jsonl")
        train_repos |= _scan(runs / bd / "train.jsonl")
    for rel in (
        "wave22c-formal-native/train.jsonl",
        "wave23c-multifile-web/train.jsonl",
        "wave24b-native-3d/train.jsonl",
        "wave23-web-vision/train.jsonl",
        "wave23b-web-vision-diverse/train.jsonl",
        "wave24-3d-modeling/train.jsonl",
    ):
        train_repos |= _scan(runs / rel)
    return eval_repos, train_repos


# ---------------------------------------------------------------------------
# Environment 1: WebRepoEnv (50 Train / 12 Eval)
# ---------------------------------------------------------------------------

def _build_one_web_repo_row(job: dict[str, Any]) -> dict[str, Any]:
    split = job["split"]
    idx = job["idx"]
    fw = job["fw"]
    arch = job["architecture"]
    w, h, vp_label = job["viewport"]
    theme = job["theme"]
    row_id = f"w27a_webrepo_{split}_{idx:03d}"

    art_dir = ASSETS_DIR / split / "web_repo"
    art_dir.mkdir(parents=True, exist_ok=True)

    ws = w27w.build_architecture_workspace(
        architecture=arch, fw=fw, idx=idx, theme=theme, width=w, height=h
    )
    gold_files = dict(ws["files"])
    vendor_css = gold_files.pop("_vendor_css", "")
    target_png = art_dir / f"{row_id}_target.png"

    with tempfile.TemporaryDirectory(prefix="w27a_web_gold_") as td:
        app_d = Path(td)
        if vendor_css:
            (app_d / "vendor.css").write_text(vendor_css, encoding="utf-8")
        for fname, content in gold_files.items():
            (app_d / fname).write_text(content, encoding="utf-8")
        w23c.render_multifile_dir_to_png(app_d, target_png, width=w, height=h)

    broken_files, bug_kind, bug_report = w27w.inject_architecture_bug(arch, gold_files, ws["domain"], idx)
    rel_target_png = w23.repo_rel(target_png)
    exp_vis_text = w23.extract_visible_text(gold_files["index.html"])

    user_prompt = (
        f"Repair the broken 4-file `{arch}` web application (`{ws['domain']['brand']}`, {w}x{h} {theme} mode, "
        f"styled with real OSS framework {fw['label']} from `{fw['repo']}`) in the workspace so it matches the "
        f"attached target screenshot and passes all headless Chromium DOM, API, persistence, and zero-console-error checks.\n\n"
        f"Architecture contract:\n{ws['spec']}\n\n"
        f"Initial QA ticket:\n{bug_report}"
    )

    seed_row: dict[str, Any] = {
        "id": row_id,
        "messages": [
            {"role": "system", "content": WEB_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": rel_target_png},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
        "verifier": {
            "kind": "multifile_web_stateful",
            "architecture": arch,
            "target_png": rel_target_png,
            "width": w,
            "height": h,
            "initial_theme": theme,
            "expected_first_title": ws["expected_first_title"],
            "expected_visible_text": exp_vis_text,
            "vendor_css": vendor_css,
            "pass1_js": ws["pass1_js"],
            "pass2_js": ws["pass2_js"],
            "forbid_console_errors": True,
            "min_ssim": 0.92,
            "min_text_f1": 0.92,
            "base_files": broken_files,
        },
    }

    with WebRepoEnv(seed_row, artifact_dir=art_dir, max_turns=9, file_prefix=row_id) as env:
        # Turn 1: Run browser_check() on the broken workspace to capture REAL Chromium failure + diff PNG
        t1_think = (
            f"First run `browser_check()` against the current broken `{arch}` workspace ({w}x{h} {theme}, {fw['label']}) "
            f"to capture the real `TARGET | CANDIDATE | 3x DIFF` visual render, failing DOM assertions, and any Chromium console errors."
        )
        s1 = env.step(format_tool_call("browser_check", {}), thinking=t1_think)
        r1 = s1.tool_result
        if r1.get("passed"):
            raise RuntimeError(f"{row_id}: Turn-1 broken workspace unexpectedly passed!")
        if not r1.get("image_path") or not w23.resolve_repo_path(r1["image_path"]).is_file():
            raise RuntimeError(f"{row_id}: Turn-1 browser_check did not produce comparison PNG!")

        q1 = (r1.get("diagnostics") or {}).get("quadrant_l1") or {}
        top_quad = max(q1.items(), key=lambda kv: kv[1])[0] if q1 else "layout"
        failed1 = r1.get("failed_checks") or []
        cerr1 = r1.get("console_errors") or []

        # Turn 2: Repair styles.css first (visual selector/layout alignment)
        if broken_files["styles.css"] != gold_files["styles.css"]:
            t2_think = (
                f"Turn-1 `browser_check()` failed (ssim={r1.get('ssim')}, score={r1.get('score')}, worst quadrant=`{top_quad}`, "
                f"failed_checks={failed1}, console_errors={len(cerr1)}). The `3x DIFF` heatmap confirms visual layout breakage "
                f"caused by mismatched CSS selectors in `styles.css`. Restoring canonical selectors and `[hidden]` visibility rules in `styles.css` first."
            )
            sw_css = env.step(
                format_tool_call("write_file", {"path": "styles.css", "content": gold_files["styles.css"]}),
                thinking=t2_think,
            )
            assert sw_css.tool_result.get("ok"), f"{row_id}: write styles.css failed"

        # On every 2nd task, run an intermediate browser_check() after CSS fix to demonstrate multi-stage refinement!
        inter_metrics: dict[str, Any] | None = None
        if idx % 2 == 0 and (broken_files["api.js"] != gold_files["api.js"] or broken_files["app.js"] != gold_files["app.js"]):
            ti_think = (
                "Re-running `browser_check()` after fixing `styles.css` to confirm visual SSIM recovered "
                "and isolate the remaining JavaScript/API/console failures."
            )
            si = env.step(format_tool_call("browser_check", {}), thinking=ti_think)
            inter_metrics = {
                "passed": bool(si.tool_result.get("passed")),
                "ssim": si.tool_result.get("ssim"),
                "failed_checks": si.tool_result.get("failed_checks") or [],
                "console_errors": si.tool_result.get("console_errors") or [],
                "image_path": si.tool_result.get("image_path"),
            }
            if si.tool_result.get("passed"):
                raise RuntimeError(f"{row_id}: Intermediate check after CSS-only fix unexpectedly passed!")

        # Repair api.js if modified
        if broken_files["api.js"] != gold_files["api.js"]:
            t_api_think = (
                f"Next repairing `api.js` for `{arch}`: ensuring HTTP methods (`PATCH`/`POST`/`DELETE`), "
                f"non-2xx `!res.ok` error throwing, and clean JSON error propagation without console errors."
            )
            sw_api = env.step(
                format_tool_call("write_file", {"path": "api.js", "content": gold_files["api.js"]}),
                thinking=t_api_think,
            )
            assert sw_api.tool_result.get("ok"), f"{row_id}: write api.js failed"

        # Repair app.js if modified
        if broken_files["app.js"] != gold_files["app.js"]:
            err_note = f" and eliminating Chromium console error `{cerr1[0][:100]}`" if cerr1 else ""
            t_app_think = (
                f"Repairing `app.js` to resolve remaining failed DOM/state checks ({failed1}){err_note}: "
                f"restoring proper `JSON.stringify` `localStorage` persistence, interactive event handlers, "
                f"and error-banner rollback logic."
            )
            sw_app = env.step(
                format_tool_call("write_file", {"path": "app.js", "content": gold_files["app.js"]}),
                thinking=t_app_think,
            )
            assert sw_app.tool_result.get("ok"), f"{row_id}: write app.js failed"

        # Verification browser_check() -> MUST pass 100% with 0 console errors!
        tv_think = (
            "All affected workspace files have been repaired. Running `browser_check()` to confirm "
            "visual parity (`TARGET | CANDIDATE | 3x DIFF`), 100% 2-pass Chromium DOM/reload checks, and 0 console errors."
        )
        sv = env.step(format_tool_call("browser_check", {}), thinking=tv_think)
        rv = sv.tool_result
        if not rv.get("passed"):
            raise RuntimeError(f"{row_id}: Post-repair browser_check failed: {rv}")

        # Final submission turn (no tool call)
        tf_think = (
            f"Verified cleanly via `browser_check()`: ssim={rv.get('ssim')}, text_f1={rv.get('text_f1')}, "
            f"dom={rv.get('dom_passed')}/{rv.get('dom_total')}, console_errors=0. Submitting final workspace."
        )
        final_text = (
            f"Repaired all visual CSS and runtime JS regressions across the `{arch}` workspace "
            f"(`{ws['domain']['brand']}`, {fw['label']}) and verified 100% pass in headless Chromium "
            f"(SSIM={rv.get('ssim')}, {rv.get('dom_passed')}/{rv.get('dom_total')} DOM/reload checks, 0 console errors)."
        )
        sf = env.step(final_text, thinking=tf_think)
        if not (sf.done and sf.passed):
            raise RuntimeError(f"{row_id}: Final WebRepoEnv submission failed: {sf.metrics}")

        messages = copy.deepcopy(env.messages)
        turn_count = env.turn

    img_paths = _collect_image_paths_from_messages(messages)
    verifier_out = copy.deepcopy(seed_row["verifier"])
    verifier_out["self_check_passed"] = True
    verifier_out["self_check_score"] = float(sf.reward)
    verifier_out["self_check_details"] = sf.metrics

    return {
        "schema": "wave27a-multiturn-env/v1",
        "id": row_id,
        "split": split,
        "family": "wave27a-multiturn-envs",
        "env": "web_repo_env",
        "track": "web-repo-env",
        "task_type": f"multiturn_webrepo_{arch}",
        "oss_repo": fw["repo"],
        "oss_license": fw["license"],
        "oss_file": fw["oss_file"],
        "oss_commit": fw["commit"],
        "image_paths": img_paths,
        "messages": messages,
        "verifier": verifier_out,
        "meta": {
            "architecture": arch,
            "framework": fw["label"],
            "domain": ws["domain"]["slug"],
            "viewport": f"{w}x{h}",
            "viewport_label": vp_label,
            "theme": theme,
            "bug_kind": bug_kind,
            "num_turns": turn_count,
            "turn1_passed": False,
            "turn1_metrics": {
                "ssim": r1.get("ssim"),
                "score": r1.get("score"),
                "failed_checks": failed1,
                "console_errors": cerr1,
                "image_path": r1.get("image_path"),
            },
            "intermediate_metrics": inter_metrics,
            "final_metrics": sf.metrics,
        },
    }


def build_web_repo_split(split: str, count: int, frameworks: list[dict[str, Any]], max_workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    jobs: list[dict[str, Any]] = []
    for idx in range(count):
        fw = frameworks[idx % len(frameworks)]
        arch = w27w.ARCHITECTURES[idx % len(w27w.ARCHITECTURES)]
        vp = w23c.VIEWPORTS[idx % len(w23c.VIEWPORTS)]
        theme = "dark" if (idx // len(w27w.ARCHITECTURES)) % 2 == 1 else "light"
        jobs.append({
            "split": split,
            "idx": idx,
            "fw": fw,
            "architecture": arch,
            "viewport": vp,
            "theme": theme,
        })

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_build_one_web_repo_row, j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                rows.append(fut.result())
            except Exception as exc:
                errors.append(f"web_repo[{split}][{j['idx']}]: {type(exc).__name__}: {exc}")
    rows.sort(key=lambda r: r["id"])
    return rows, errors


# ---------------------------------------------------------------------------
# Environment 2: MeshCadEnv (50 Train / 12 Eval)
# ---------------------------------------------------------------------------

def _normalize_mesh_unit(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    bounds = m.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    ext = bounds[1] - bounds[0]
    scale = 1.6 / max(float(np.max(ext)), 1e-6)
    m.apply_translation(-center)
    m.apply_scale(scale)
    return m


def _harvest_real_oss_meshes(repo_specs: list[tuple[str, str, Path]]) -> list[dict[str, Any]]:
    """Harvest real `.obj`/`.stl`/`.glb`/`.ply`/`.off` meshes from real OSS repos."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for repo, lic, rdir in repo_specs:
        if not rdir.is_dir():
            continue
        commit = _git_commit(rdir)
        for ext in ("*.obj", "*.stl", "*.glb", "*.ply", "*.off"):
            for p in sorted(rdir.rglob(ext)):
                sz = p.stat().st_size
                if sz < 100 or sz > 1_200_000:
                    continue
                rel = p.relative_to(rdir).as_posix()
                try:
                    raw = trimesh.load(p, force="mesh", process=False)
                    if not isinstance(raw, trimesh.Trimesh):
                        continue
                    if len(raw.faces) < 12 or len(raw.faces) > 4000:
                        continue
                    if not np.isfinite(raw.vertices).all():
                        continue
                    ext0 = raw.bounds[1] - raw.bounds[0]
                    if float(np.max(ext0)) <= 1e-6:
                        continue
                    clean = _normalize_mesh_unit(raw)
                    clean.merge_vertices()
                    clean.update_faces(clean.unique_faces())
                    clean.update_faces(clean.nondegenerate_faces())
                    clean.remove_unreferenced_vertices()
                    if len(clean.faces) < 12:
                        continue
                    # Only call fill_holes on near-closed meshes (skip huge open cloth/terrain sheets)
                    edges = np.sort(clean.edges, axis=1)
                    _, ecnts = np.unique(edges, axis=0, return_counts=True)
                    n_bound = int(np.sum(ecnts == 1))
                    if 0 < n_bound <= 64:
                        trimesh.repair.fill_holes(clean)
                    trimesh.repair.fix_normals(clean)
                    if clean.volume < 0:
                        clean.invert()
                    if len(clean.faces) < 12 or float(clean.area) <= 1e-4:
                        continue
                    by_repo[repo].append({
                        "oss_repo": repo,
                        "oss_license": lic,
                        "oss_file": rel,
                        "oss_commit": commit,
                        "ext": p.suffix.lower().lstrip("."),
                        "src_path": p,
                        "clean_mesh": clean,
                        "is_watertight": bool(clean.is_watertight and clean.is_volume and float(clean.volume) > 1e-3),
                    })
                except Exception:
                    continue

    # Round-robin interleave across repos for strong diversity
    interleaved: list[dict[str, Any]] = []
    repos = sorted(by_repo.keys())
    max_len = max((len(v) for v in by_repo.values()), default=0)
    for i in range(max_len):
        for r in repos:
            if i < len(by_repo[r]):
                interleaved.append(by_repo[r][i])
    return interleaved


def _create_multidefect_messy_mesh(
    clean_mesh: trimesh.Trimesh,
    dst_path: Path,
    *,
    drop_one_face: bool,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Create a multi-defect real messy mesh (unmerged soup + dupes + degenerates + orphans + inverted windings + hole)."""
    V0 = np.asarray(clean_mesh.vertices, dtype=np.float32)
    F0 = np.asarray(clean_mesh.faces, dtype=np.int32)
    # 1. Unmerge into triangle soup
    V_soup = V0[F0.reshape(-1)]
    F_soup = np.arange(len(V_soup), dtype=np.int32).reshape(-1, 3)
    # 2. Invert alternating windings
    F_soup[::2] = F_soup[::2][:, [0, 2, 1]]
    # 3. Drop smallest triangle to create a clean fillable hole
    if drop_one_face and len(F_soup) > 16:
        tri = V_soup[F_soup]
        areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        drop_idx = int(np.argmin(areas))
        keep = np.ones(len(F_soup), dtype=bool)
        keep[drop_idx] = False
        F_soup = F_soup[keep]
    # 4. Append 2 duplicate faces + 2 degenerate zero-area sliver faces + 3 orphan vertices
    extra_v_start = len(V_soup)
    dup_faces = F_soup[: min(2, len(F_soup))].copy()
    p_ref = V_soup[0].copy()
    deg_verts = np.array([p_ref, p_ref, p_ref + np.array([1e-5, 0.0, 0.0], dtype=np.float32)], dtype=np.float32)
    orphan_verts = np.array([[9.0, 9.0, 9.0], [-9.0, 9.0, -9.0], [0.0, -9.0, 9.0]], dtype=np.float32)
    V_all = np.vstack([V_soup, deg_verts, orphan_verts])
    deg_faces = np.array(
        [[extra_v_start, extra_v_start + 1, extra_v_start + 2], [extra_v_start, extra_v_start, extra_v_start + 1]],
        dtype=np.int32,
    )
    F_all = np.vstack([F_soup, dup_faces, deg_faces])

    w24.save_obj(dst_path, V_all, F_all)
    messy = trimesh.load(dst_path, force="mesh", process=False)

    # Verify canonical repair produces a clean mesh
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


def _make_buggy_repair_code(fmt: str, defect_mode: str) -> tuple[str, str]:
    if defect_mode == "trimesh5_removed_method":
        code = (
            "import trimesh\n\n"
            "def repair_and_export(mesh):\n"
            "    rep = mesh.copy()\n"
            "    rep.merge_vertices()\n"
            "    rep.remove_duplicate_faces()\n"
            "    rep.remove_degenerate_faces()\n"
            "    trimesh.repair.fill_holes(rep)\n"
            "    trimesh.repair.fix_normals(rep)\n"
            f"    return {{'data': rep.export(file_type='{fmt}'), 'format': '{fmt}', 'metrics': {{}}}}\n"
        )
        return code, "called legacy trimesh 3/4 `remove_duplicate_faces()`/`remove_degenerate_faces()` removed in trimesh 5.x"

    if defect_mode == "inverted_negative_volume":
        code = (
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
            "    if rep.volume > 0:\n"
            "        rep.invert()\n"
            "    ch_ratio = float(rep.volume / max(float(rep.convex_hull.volume), 1e-9))\n"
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
            "            'inertia_tensor': [[float(x) for x in r] for r in rep.moment_inertia],\n"
            "        },\n"
            "    }\n"
        )
        return code, "inverted sign condition (`if rep.volume > 0: rep.invert()`), yielding negative inward signed volume"

    if defect_mode == "non_watertight_no_merge_holes":
        code = (
            "import numpy as np\n"
            "import trimesh\n\n"
            "def repair_and_export(mesh):\n"
            "    rep = mesh.copy()\n"
            "    rep.update_faces(rep.nondegenerate_faces())\n"
            "    trimesh.repair.fix_normals(rep)\n"
            "    ch_ratio = float(abs(rep.volume) / max(float(rep.convex_hull.volume), 1e-9))\n"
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
            "            'inertia_tensor': [[float(x) for x in r] for r in rep.moment_inertia],\n"
            "        },\n"
            "    }\n"
        )
        return code, "omitted `merge_vertices()`, `unique_faces()`, `remove_unreferenced_vertices()`, and `fill_holes()`, leaving a non-watertight soup"

    # inplace_none_reassign
    code = (
        "import trimesh\n\n"
        "def repair_and_export(mesh):\n"
        "    rep = mesh.copy()\n"
        "    rep = rep.merge_vertices()\n"
        "    rep.update_faces(rep.unique_faces())\n"
        f"    return {{'data': rep.export(file_type='{fmt}'), 'format': '{fmt}', 'metrics': {{}}}}\n"
    )
    return code, "reassigned `rep = rep.merge_vertices()`, which mutates in-place and returns `None` in trimesh 5.x"


def _make_buggy_csg_code(in_mesh: trimesh.Trimesh, op_kind: str, gt_code: str, defect_mode: str) -> tuple[str, str]:
    bmin, bmax = in_mesh.bounds
    ext = bmax - bmin
    mid = 0.5 * (bmin + bmax)
    mx, my, mz = [float(x) for x in mid]

    if defect_mode == "wrong_boolean_op":
        if ".difference(" in gt_code:
            bad = gt_code.replace(".difference(", ".union(")
            return bad, "used `.union(..., engine='manifold')` instead of `.difference(..., engine='manifold')`"
        if ".union(" in gt_code:
            bad = gt_code.replace(".union(", ".difference(")
            return bad, "used `.difference(..., engine='manifold')` instead of `.union(..., engine='manifold')`"
        bad = gt_code.replace(".intersection(", ".union(")
        return bad, "used `.union(..., engine='manifold')` instead of `.intersection(..., engine='manifold')`"

    if defect_mode == "wrong_orientation_or_placement":
        if op_kind == "through_bore_z":
            r = round(float(min(ext[0], ext[1]) * 0.18), 4)
            h = round(float(ext[0] * 1.45), 4)
            bad = (
                "import numpy as np\nimport trimesh\n\n"
                "def build_cad_assembly(mesh):\n"
                f"    bore = trimesh.creation.cylinder(radius={r}, height={h}, sections=32)\n"
                "    bore.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))\n"
                f"    bore.apply_translation([{mx:.4f}, {my:.4f}, {mz:.4f}])\n"
                "    return mesh.difference(bore, engine='manifold')\n"
            )
            return bad, "rotated the through-bore cylinder onto the X axis instead of Z"
        if op_kind in ("mounting_plate_union", "chamfered_pedestal_mount"):
            # Shift mounting structure to bmax[2] (top) instead of bmin[2] (bottom)
            bad = gt_code.replace(f"{bmin[2] + 0.03:.4f}", f"{bmax[2] + 0.08:.4f}")
            if bad == gt_code:
                bad = (
                    "import trimesh\n\n"
                    "def build_cad_assembly(mesh):\n"
                    f"    plate = trimesh.creation.box(extents=[{ext[0]*1.15:.4f}, {ext[1]*1.15:.4f}, 0.14])\n"
                    f"    plate.apply_translation([{mx:.4f}, {my:.4f}, {bmax[2] - 0.02:.4f}])\n"
                    "    return mesh.union(plate, engine='manifold')\n"
                )
            return bad, "placed the mounting base at the top (+Z) instead of the bottom (-Z) face"
        # Translate cutter away by +0.35 in X/Z
        bad = gt_code.replace(
            "return ",
            f"_shift = trimesh.creation.box(extents=[{ext[0]*0.65:.4f}, {ext[1]*0.65:.4f}, {ext[2]*0.65:.4f}])\n"
            f"    _shift.apply_translation([{mx + 0.28:.4f}, {my:.4f}, {mz + 0.22:.4f}])\n"
            "    return mesh.union(_shift, engine='manifold') # ",
            1,
        )
        return bad, "misaligned boolean primitive offset along +X/+Z"

    if defect_mode == "wrong_primitive_scale":
        bad = (
            "import trimesh\n\n"
            "def build_cad_assembly(mesh):\n"
            f"    cutter = trimesh.creation.icosphere(subdivisions=2, radius={float(np.max(ext)*0.22):.4f})\n"
            f"    cutter.apply_translation([{mx:.4f}, {my:.4f}, {mz:.4f}])\n"
            "    return mesh.difference(cutter, engine='manifold')\n"
        )
        return bad, "used wrong primitive geometry and undersized radius"

    # non_watertight_open_mesh
    bad = (
        "import trimesh\n\n"
        "def build_cad_assembly(mesh):\n"
        "    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces[:-4], process=False)\n"
    )
    return bad, "sliced faces directly instead of performing a manifold solid boolean, producing a non-watertight open mesh"


def _build_one_mesh_repair_row(job: dict[str, Any]) -> dict[str, Any]:
    split = job["split"]
    idx = job["idx"]
    entry = job["entry"]
    fmt = "stl" if idx % 2 == 0 else "glb"
    defect_modes = (
        "trimesh5_removed_method",
        "inverted_negative_volume",
        "non_watertight_no_merge_holes",
        "inplace_none_reassign",
    )
    defect_mode = defect_modes[idx % len(defect_modes)]
    row_id = f"w27a_mesh_repair_{split}_{idx:03d}"

    art_dir = ASSETS_DIR / split / "mesh_cad"
    art_dir.mkdir(parents=True, exist_ok=True)

    messy_obj = art_dir / f"{row_id}_messy.obj"
    messy, rep = _create_multidefect_messy_mesh(
        entry["clean_mesh"], messy_obj, drop_one_face=bool(entry["is_watertight"])
    )
    gt_code = w24b._repair_export_code(fmt)

    shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]
    views = w24b._render_trimesh_views(rep, shown_views, size=256, base_color=(0.36, 0.62, 0.58))
    sheet = w24.make_multiview_sheet(views, ["iso", "front"], grid=(1, 2))
    target_png = art_dir / f"{row_id}_target.png"
    sheet.save(target_png, optimize=True)

    ch_ratio = float(abs(rep.volume) / max(float(rep.convex_hull.volume), 1e-9))
    inertia = [[round(float(x), 6) for x in r] for r in rep.moment_inertia]
    rel_target_png = w24.repo_rel(target_png)
    rel_messy_obj = w24.repo_rel(messy_obj)

    user_prompt = (
        f"Repair the real OSS mesh `{entry['oss_file']}` (format `.{entry['ext']}`, from `{entry['oss_repo']}`) "
        f"whose clean target geometry is shown in this 1x2 studio render (ISO + FRONT).\n"
        f"The raw mesh suffers from multiple topological defects (unmerged soup vertices, duplicate/degenerate faces, "
        f"unreferenced vertices, inverted face windings, and/or missing-triangle holes).\n"
        f"Implement `def repair_and_export(mesh):` returning `{{'data': bytes, 'format': '{fmt}', 'metrics': "
        f"{{'is_watertight', 'num_vertices', 'num_faces', 'volume', 'surface_area', 'convex_hull_ratio', 'inertia_tensor'}}}}`."
    )

    seed_row: dict[str, Any] = {
        "id": row_id,
        "image_paths": [rel_target_png],
        "messages": [
            {"role": "system", "content": MESH_CAD_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": rel_target_png},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
        "verifier": {
            "kind": "native_mesh_repair_export",
            "messy_mesh_obj": rel_messy_obj,
            "expected_format": fmt,
            "gt_code": gt_code,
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
    }

    buggy_code, bug_desc = _make_buggy_repair_code(fmt, defect_mode)

    with MeshCadEnv(seed_row, artifact_dir=art_dir, max_turns=5, file_prefix=row_id) as env:
        # Turn 1: inspect_mesh()
        t1_think = (
            f"Start by calling `inspect_mesh()` on `{entry['oss_file']}` to measure exact vertex/face counts, "
            f"degenerate/duplicate faces, unreferenced vertices, boundary edges, watertightness, and signed volume."
        )
        s1 = env.step(format_tool_call("inspect_mesh", {}), thinking=t1_think)
        info = s1.tool_result
        assert info.get("ok") and not info.get("is_watertight"), f"{row_id}: inspect_mesh unexpected {info}"

        # Turn 2: buggy run_cad() -> real trimesh 5.x AttributeError / negative volume / non-watertight failure!
        t2_think = (
            f"`inspect_mesh()` reveals {info['num_vertices']} vertices, {info['num_faces']} faces, "
            f"degenerate={info['degenerate_faces']}, duplicate={info['duplicate_faces']}, "
            f"unreferenced={info['unreferenced_vertices']}, boundary_edges={info['boundary_edges']}, "
            f"defects={info['defect_summary']}. Testing an initial `repair_and_export(mesh)` draft with `run_cad`."
        )
        s2 = env.step(format_tool_call("run_cad", {"python_code": buggy_code}), thinking=t2_think)
        r2 = s2.tool_result
        if r2.get("passed"):
            raise RuntimeError(f"{row_id}: Turn-2 buggy repair code unexpectedly passed! ({defect_mode})")

        # Turn 3: diagnose exact Turn-2 failure + repair with clean trimesh 5.x code
        err_summary = r2.get("reason") or (
            f"wt_ok={r2.get('wt_ok')}, vol_ok={r2.get('vol_ok')}, pred_signed_volume={r2.get('pred_signed_volume')}, "
            f"target_volume={r2.get('target_volume')}, chamfer_3d={r2.get('chamfer_3d')}"
        )
        t3_think = (
            f"Turn-2 `run_cad` failed: {err_summary} (root cause: {bug_desc}). "
            f"Applying the full in-place trimesh 5.x repair pipeline: `rep.merge_vertices()`, "
            f"`rep.update_faces(rep.unique_faces())`, `rep.update_faces(rep.nondegenerate_faces())`, "
            f"`rep.remove_unreferenced_vertices()`, `trimesh.repair.fill_holes(rep)`, `trimesh.repair.fix_normals(rep)`, "
            f"and enforcing positive outward volume (`if rep.volume < 0: rep.invert()`) before computing exact metrics and exporting `{fmt}`."
        )
        s3 = env.step(format_tool_call("run_cad", {"python_code": gt_code}), thinking=t3_think)
        r3 = s3.tool_result
        if not r3.get("passed"):
            raise RuntimeError(f"{row_id}: Repaired code failed run_cad: {r3}")

        # Turn 4: final verified Python submission
        t4_think = (
            f"`run_cad` passed 100% (score={r3.get('score')}, wt_ok={r3.get('wt_ok')}, vol_ok={r3.get('vol_ok')}, "
            f"inertia_ok={r3.get('inertia_ok')}, chamfer_3d={r3.get('chamfer_3d')}). Emitting final verified Python script."
        )
        sf = env.step(gt_code, thinking=t4_think)
        if not (sf.done and sf.passed):
            raise RuntimeError(f"{row_id}: Final submission failed: {sf.metrics}")

        messages = copy.deepcopy(env.messages)
        turn_count = env.turn

    img_paths = _collect_image_paths_from_messages(messages)
    verifier_out = copy.deepcopy(seed_row["verifier"])
    verifier_out["self_check_passed"] = True
    verifier_out["self_check_score"] = float(sf.reward)
    verifier_out["self_check_details"] = sf.metrics

    return {
        "schema": "wave27a-multiturn-env/v1",
        "id": row_id,
        "split": split,
        "family": "wave27a-multiturn-envs",
        "env": "mesh_cad_env",
        "track": "mesh-cad-env",
        "task_type": f"multiturn_mesh_repair_{fmt}",
        "oss_repo": entry["oss_repo"],
        "oss_license": entry["oss_license"],
        "oss_file": entry["oss_file"],
        "oss_commit": entry["oss_commit"],
        "image_paths": img_paths,
        "messages": messages,
        "verifier": verifier_out,
        "meta": {
            "subtask": "mesh_repair_export",
            "source_format": entry["ext"],
            "export_format": fmt,
            "turn1_defect_mode": defect_mode,
            "num_turns": turn_count,
            "turn1_passed": False,
            "turn1_metrics": {
                "passed": False,
                "reason": r2.get("reason", ""),
                "score": r2.get("score"),
                "pred_watertight": r2.get("pred_watertight"),
                "pred_signed_volume": r2.get("pred_signed_volume"),
                "image_path": r2.get("image_path"),
            },
            "final_metrics": sf.metrics,
        },
    }


def _build_one_mesh_csg_row(job: dict[str, Any]) -> dict[str, Any]:
    split = job["split"]
    idx = job["idx"]
    entry = job["entry"]
    op_kind = job["op_kind"]
    in_mesh = entry["clean_mesh"]
    row_id = f"w27a_mesh_csg_{split}_{idx:03d}"

    art_dir = ASSETS_DIR / split / "mesh_cad"
    art_dir.mkdir(parents=True, exist_ok=True)

    spec = w24b._boolean_recipe_specs(in_mesh, op_kind, idx)
    if spec is None:
        raise RuntimeError(f"{row_id}: empty CSG spec for {op_kind}")
    gt_code = spec["code"]
    ns = w24b.eval_native_3d_script(gt_code)
    out_mesh = ns["build_cad_assembly"](in_mesh.copy())
    if (
        not isinstance(out_mesh, trimesh.Trimesh)
        or not out_mesh.is_watertight
        or not out_mesh.is_volume
        or float(out_mesh.volume) <= 1e-4
        or abs(float(out_mesh.volume) - float(in_mesh.volume)) < 1e-3
    ):
        raise RuntimeError(f"{row_id}: CSG output invalid or degenerate for {entry['oss_file']} ({op_kind})")

    in_obj = art_dir / f"{row_id}_in.obj"
    w24.save_obj(in_obj, np.asarray(in_mesh.vertices, dtype=np.float32), np.asarray(in_mesh.faces, dtype=np.int32))

    shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]
    eval_views = [["iso", 42.0, 26.0, 3.1], ["front", 0.0, 8.0, 3.1], ["novel_rear", -138.0, 30.0, 3.1]]
    in_sheet = w24.make_multiview_sheet(
        w24b._render_trimesh_views(in_mesh, shown_views, size=256, base_color=(0.45, 0.52, 0.62)),
        ["iso", "front"], grid=(1, 2),
    )
    out_sheet = w24.make_multiview_sheet(
        w24b._render_trimesh_views(out_mesh, shown_views, size=256, base_color=(0.30, 0.58, 0.78)),
        ["iso", "front"], grid=(1, 2),
    )
    p_in = art_dir / f"{row_id}_in.png"
    p_out = art_dir / f"{row_id}_target.png"
    in_sheet.save(p_in, optimize=True)
    out_sheet.save(p_out, optimize=True)
    rel_in = w24.repo_rel(p_in)
    rel_out = w24.repo_rel(p_out)

    user_prompt = (
        f"Perform a native `trimesh` + `manifold3d` solid CSG assembly on the real OSS mesh "
        f"`{entry['oss_file']}` (format `.{entry['ext']}`, from `{entry['oss_repo']}`).\n"
        f"Image 1 shows the input watertight mesh (`ISO` + `FRONT`); Image 2 shows the target assembled solid (`ISO` + `FRONT`).\n"
        f"Operation specification: {spec['desc']}\n"
        f"Implement `def build_cad_assembly(mesh):` returning the resulting watertight `trimesh.Trimesh`."
    )

    seed_row: dict[str, Any] = {
        "id": row_id,
        "image_paths": [rel_in, rel_out],
        "messages": [
            {"role": "system", "content": MESH_CAD_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": rel_in},
                    {"type": "image_path", "path": rel_out},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
        "verifier": {
            "kind": "native_trimesh_boolean_csg",
            "op_id": op_kind,
            "mesh_obj": w24.repo_rel(in_obj),
            "gt_code": gt_code,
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
    }

    defect_modes = (
        "wrong_boolean_op",
        "wrong_orientation_or_placement",
        "wrong_primitive_scale",
        "non_watertight_open_mesh",
    )
    defect_mode = defect_modes[idx % len(defect_modes)]
    buggy_code, bug_desc = _make_buggy_csg_code(in_mesh, op_kind, gt_code, defect_mode)

    with MeshCadEnv(seed_row, artifact_dir=art_dir, max_turns=5, file_prefix=row_id) as env:
        # Optional Turn 1 inspect_mesh on even rows for 4-turn trajectories; direct run_cad on odd rows for 3-turn
        if idx % 2 == 0:
            s_ins = env.step(
                format_tool_call("inspect_mesh", {}),
                thinking=f"Inspecting `{entry['oss_file']}` bounds, extents, centroid, and volume via `inspect_mesh()` before drafting the `{op_kind}` manifold boolean.",
            )
            ins_note = (
                f"Input bounds_min={s_ins.tool_result['bounds_min']}, bounds_max={s_ins.tool_result['bounds_max']}, "
                f"signed_volume={s_ins.tool_result['signed_volume']}. "
            )
        else:
            ins_note = ""

        # Buggy CSG attempt -> MUST fail with real diagnostics + TARGET | CANDIDATE | 3x DIFF render!
        s_bad = env.step(
            format_tool_call("run_cad", {"python_code": buggy_code}),
            thinking=f"{ins_note}Testing an initial `{op_kind}` boolean CSG draft with `run_cad` to check exact volume, bounds, and rendered silhouette against Image 2.",
        )
        rb = s_bad.tool_result
        if rb.get("passed"):
            raise RuntimeError(f"{row_id}: Buggy CSG draft unexpectedly passed! ({op_kind}, {defect_mode})")

        diag_note = rb.get("reason") or (
            f"vol_ok={rb.get('vol_ok')} (pred_vol={rb.get('pred_signed_volume')} vs target={rb.get('target_volume')}), "
            f"mean_ssim={rb.get('mean_ssim')}, mean_iou={rb.get('mean_iou')}, chamfer_3d={rb.get('chamfer_3d')}"
        )
        t_fix_think = (
            f"`run_cad` rejected the initial draft: {diag_note}. Comparing the `TARGET | CANDIDATE | 3x DIFF` render "
            f"shows the defect ({bug_desc}). {spec['thinking']} Re-running `run_cad` with the corrected manifold CSG script."
        )
        s_ok = env.step(format_tool_call("run_cad", {"python_code": gt_code}), thinking=t_fix_think)
        ro = s_ok.tool_result
        if not ro.get("passed"):
            raise RuntimeError(f"{row_id}: Repaired CSG code failed run_cad: {ro}")

        t_fin_think = (
            f"Manifold CSG verification PASSED (score={ro.get('score')}, mean_ssim={ro.get('mean_ssim')}, "
            f"mean_iou={ro.get('mean_iou')}, chamfer_3d={ro.get('chamfer_3d')}). Submitting final verified Python code."
        )
        sf = env.step(gt_code, thinking=t_fin_think)
        if not (sf.done and sf.passed):
            raise RuntimeError(f"{row_id}: Final CSG submission failed: {sf.metrics}")

        messages = copy.deepcopy(env.messages)
        turn_count = env.turn

    img_paths = _collect_image_paths_from_messages(messages)
    verifier_out = copy.deepcopy(seed_row["verifier"])
    verifier_out["self_check_passed"] = True
    verifier_out["self_check_score"] = float(sf.reward)
    verifier_out["self_check_details"] = sf.metrics

    return {
        "schema": "wave27a-multiturn-env/v1",
        "id": row_id,
        "split": split,
        "family": "wave27a-multiturn-envs",
        "env": "mesh_cad_env",
        "track": "mesh-cad-env",
        "task_type": f"multiturn_mesh_csg_{op_kind}",
        "oss_repo": entry["oss_repo"],
        "oss_license": entry["oss_license"],
        "oss_file": entry["oss_file"],
        "oss_commit": entry["oss_commit"],
        "image_paths": img_paths,
        "messages": messages,
        "verifier": verifier_out,
        "meta": {
            "subtask": "boolean_csg",
            "op_id": op_kind,
            "source_format": entry["ext"],
            "turn1_defect_mode": defect_mode,
            "num_turns": turn_count,
            "turn1_passed": False,
            "turn1_metrics": {
                "passed": False,
                "reason": rb.get("reason", ""),
                "score": rb.get("score"),
                "mean_ssim": rb.get("mean_ssim"),
                "mean_iou": rb.get("mean_iou"),
                "pred_signed_volume": rb.get("pred_signed_volume"),
                "target_volume": rb.get("target_volume"),
                "image_path": rb.get("image_path"),
            },
            "final_metrics": sf.metrics,
        },
    }


def build_mesh_cad_split(split: str, count: int, max_workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    repo_specs = MESH_TRAIN_REPOS if split == "train" else MESH_EVAL_REPOS
    all_meshes = _harvest_real_oss_meshes(repo_specs)
    wt_meshes = [m for m in all_meshes if m["is_watertight"]]
    if not all_meshes or not wt_meshes:
        raise RuntimeError(f"No valid meshes harvested for split={split}: all={len(all_meshes)}, wt={len(wt_meshes)}")

    n_repair = count // 2
    n_csg = count - n_repair
    op_kinds = [
        "through_bore_z",
        "mounting_plate_union",
        "hollow_shell",
        "chamfered_pedestal_mount",
        "spherical_crop_intersection",
        "cross_slot_channel",
    ]

    repair_rows: list[dict[str, Any]] = []
    csg_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # Build repair tasks in parallel (prefer watertight/clean meshes first for fast reliable repair)
    repair_pool = wt_meshes + [m for m in all_meshes if not m["is_watertight"]]
    repair_jobs = [
        {"split": split, "idx": i, "entry": repair_pool[i % len(repair_pool)]}
        for i in range(n_repair + 8)
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_build_one_mesh_repair_row, j) for j in repair_jobs]
        for j, fut in zip(repair_jobs, futs):
            if len(repair_rows) >= n_repair:
                continue
            try:
                repair_rows.append(fut.result())
            except Exception as exc:
                errors.append(f"mesh_repair[{split}][{j['idx']}]: {type(exc).__name__}: {exc}")

    # Build CSG tasks across watertight real OSS meshes + diverse op_kinds
    csg_candidates: list[dict[str, Any]] = []
    for round_i in range(len(op_kinds) + 3):
        for mi, entry in enumerate(wt_meshes):
            op = op_kinds[(mi + round_i) % len(op_kinds)]
            csg_candidates.append({"split": split, "idx": len(csg_candidates), "entry": entry, "op_kind": op})
            if len(csg_candidates) >= n_csg + 12:
                break
        if len(csg_candidates) >= n_csg + 12:
            break

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_build_one_mesh_csg_row, j) for j in csg_candidates]
        for j, fut in zip(csg_candidates, futs):
            if len(csg_rows) >= n_csg:
                continue
            try:
                csg_rows.append(fut.result())
            except Exception as exc:
                errors.append(f"mesh_csg[{split}][{j['idx']}]: {type(exc).__name__}: {exc}")

    rows = repair_rows[:n_repair] + csg_rows[:n_csg]
    # Re-index IDs cleanly while keeping persisted filenames intact
    rows.sort(key=lambda r: r["id"])
    return rows, errors


# ---------------------------------------------------------------------------
# Environment 3: FormalLoopEnv (50 Train / 12 Eval)
# ---------------------------------------------------------------------------

def _extract_formal_repo(row: dict[str, Any]) -> str:
    md = row.get("metadata") or {}
    for k in ("oss_repo", "repo", "sourceRepo"):
        if md.get(k):
            return str(md[k])
    if row.get("oss_repo"):
        return str(row["oss_repo"])
    return "unknown/unknown"


def _make_formal_partial_attempts(row: dict[str, Any]) -> list[tuple[str, str]]:
    """Generate 1-2 realistic distinct broken/partial proof attempts (zero cheats, preserving contract)."""
    task = row["task"]
    lang = str(task["language"]).lower()
    target_rel = task["targetFile"]
    broken_src = str(task["files"][target_rel])
    gt_src = str(task["groundTruthFile"])
    attempts: list[tuple[str, str]] = []

    if lang == "lean":
        # Candidate A: try a realistic naive tactic replacement (`by simp` / `by omega` / `by rfl`)
        if "skip\n" in broken_src:
            for tac, desc in (
                ("simp\n", "attempted `by simp` to close the goal directly"),
                ("omega\n", "attempted `by omega` linear arithmetic tactic"),
                ("decide\n", "attempted `by decide` decidable reflection"),
            ):
                cand = broken_src.replace("skip\n", tac)
                if cand != gt_src and cand != broken_src:
                    attempts.append((cand, desc))
        # Candidate B: partial proof (first ~half of differing lines restored from gt_src)
        b_lines = broken_src.splitlines(keepends=True)
        g_lines = gt_src.splitlines(keepends=True)
        decls = w22c.extract_lean_theorems(gt_src)
        for d in decls:
            if d["full"] not in broken_src and d["header"].strip() in broken_src:
                # Try insufficient tactics directly on this decl in gt_src
                for bad_tac in ("by simp", "by rfl", "by omega"):
                    cand = gt_src.replace(d["full"], f"{d['header']}:= {bad_tac}\n{d['indent']}", 1)
                    if cand != gt_src and not w22c.detect_lean_cheats(cand):
                        attempts.append((cand, f"attempted `{bad_tac}` on `{d['name']}`"))
                # Try dropping trailing tactic line(s) for a closer 2nd-turn partial proof!
                bl = d["body"].splitlines(keepends=True)
                ne = [i for i, ln in enumerate(bl) if i > 0 and ln.strip() and not ln.strip().startswith("--")]
                if len(ne) >= 2:
                    cut = ne[-1]
                    partial_body = "".join(bl[:cut]) + "\n"
                    cand_half = gt_src.replace(d["full"], d["header"] + ":=" + partial_body, 1)
                    if cand_half != gt_src and not w22c.detect_lean_cheats(cand_half):
                        attempts.append((cand_half, f"restored prefix of `{d['name']}` proof but omitted closing tactic `{bl[cut].strip()[:60]}`"))
                break
        if not attempts or broken_src != gt_src:
            attempts.append((broken_src, "checked the broken draft file with `check_lean` to inspect exact Lean 4 tactic goal state"))
    else:
        # Dafny 4: try partial proof / empty lemma body / stripped assert/invariant
        decls = w22c.extract_dafny_decls(gt_src)
        for d in decls:
            if d["full"] not in broken_src and d["header"].strip() in broken_src:
                body = d["body"]
                lines = body.splitlines(keepends=True)
                # Variant 1: strip all assert/calc/invariant lines -> realistic partial proof
                kept = [
                    ln for ln in lines
                    if not re.match(r"^\s*(?:assert|invariant|decreases)\b", ln)
                ]
                cand1 = gt_src.replace(d["full"], d["header"] + "".join(kept), 1)
                if cand1 != gt_src and not w22c.detect_dafny_cheats(cand1):
                    attempts.append((cand1, f"drafted `{d['kind']} {d['name']}` body without explicit intermediate assertions/invariants"))
                # Variant 2: restore half the removed lines for a 2nd-turn narrowed failure
                diff_idxs = [
                    i for i, ln in enumerate(lines)
                    if re.match(r"^\s*(?:assert|invariant|decreases)\b", ln)
                ]
                if len(diff_idxs) >= 2:
                    drop_set = set(diff_idxs[len(diff_idxs) // 2 :])
                    kept_half = [ln for i, ln in enumerate(lines) if i not in drop_set]
                    cand2 = gt_src.replace(d["full"], d["header"] + "".join(kept_half), 1)
                    if cand2 != gt_src and cand2 != cand1 and not w22c.detect_dafny_cheats(cand2):
                        attempts.append((cand2, f"restored initial invariants/assertions in `{d['name']}` but omitted trailing proof witness"))
                break
        if broken_src != gt_src:
            attempts.insert(0, (broken_src, "submitted initial broken draft to `check_dafny` to capture exact Z3/Boogie verification counterexample lines"))

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[tuple[str, str]] = []
    for c, d in attempts:
        h = hashlib.sha256(c.encode("utf-8")).hexdigest()
        if h not in seen and c.strip() != gt_src.strip():
            seen.add(h)
            uniq.append((c, d))
    return uniq


def _harvest_plausible_lean_eval_tasks() -> list[dict[str, Any]]:
    """Harvest fresh real Lean 4 tasks from `leanprover-community/plausible` for eval diversity."""
    rdir = Path("/tmp/wave27a_oss_repos/formal/lean/leanprover-community__plausible")
    if not rdir.is_dir():
        return []
    files: dict[str, str] = {}
    for p in sorted(rdir.rglob("*.lean")):
        rel = p.relative_to(rdir).as_posix()
        if ".lake" in rel:
            continue
        files[rel] = p.read_text(encoding="utf-8", errors="ignore")
    commit = _git_commit(rdir)
    out: list[dict[str, Any]] = []
    rel = "PlausibleTest/Tactic.lean"
    if rel not in files:
        return []
    src = files[rel]
    ok0, _ = w22c.run_lean_check(files, rel, timeout_s=20.0, use_olean_cache=True)
    if not ok0:
        return []
    decls = w22c.extract_lean_theorems(src)
    for di, d in enumerate(decls[:3]):
        variants = w22c.make_broken_lean_variants(src, d)
        for mode, broken, desc in variants:
            f_bad = dict(files)
            f_bad[rel] = broken
            ok_bad, diag_bad = w22c.run_lean_check(f_bad, rel, timeout_s=20.0, use_olean_cache=True)
            if not ok_bad and diag_bad.strip():
                ctx_files = {rel: broken}
                out.append({
                    "schema": "tinker-formal-repair/v1",
                    "id": f"w27a_plausible_eval_{di}",
                    "language": "lean",
                    "task": {
                        "id": f"w27a_plausible_eval_{di}",
                        "language": "lean",
                        "targetFile": rel,
                        "files": ctx_files,
                        "diagnostic": diag_bad,
                        "contractCheck": {
                            "declNames": [d["name"]],
                            "verbatimContractHeader": d["header"].strip(),
                            "contractLines": [],
                        },
                        "groundTruthFile": src,
                    },
                    "messages": [
                        {"role": "system", "content": FORMAL_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Repair the failing Lean 4 proof in `{rel}` from real OSS repo `leanprover-community/plausible`.\n\n"
                                f"Target declaration: `{d['name']}`\n\n"
                                f"### Broken Target File `{rel}`\n```lean\n{broken.strip()}\n```"
                            ),
                        },
                    ],
                    "metadata": {
                        "oss_repo": "leanprover-community/plausible",
                        "oss_license": "Apache-2.0",
                        "oss_commit": commit,
                        "targetFile": rel,
                        "declNames": [d["name"]],
                        "failureMode": mode,
                    },
                })
                break
    return out


def _collect_formal_source_pool(split: str) -> dict[str, list[dict[str, Any]]]:
    """Collect deduplicated real OSS Lean 4 and Dafny 4 source tasks for `split`."""
    runs = REPO_ROOT / "runs"
    raw: list[dict[str, Any]] = []
    if split == "train":
        # Strictly train-only sources (0 overlap with ANY eval benchmark!)
        raw.extend(_load_jsonl(runs / "wave26c-hairy-sql-jq-formal" / "train.jsonl"))
        raw.extend(_load_jsonl(runs / "wave22c-formal-native" / "train.jsonl"))
    else:
        # Strictly eval-only sources (0 overlap with ANY train set!)
        raw.extend(_harvest_plausible_lean_eval_tasks())
        raw.extend(_load_jsonl(runs / "wave26c-hairy-sql-jq-formal" / "eval.jsonl"))
        raw.extend(_load_jsonl(runs / "formal-exec-bench-v1" / "formal-repair-eval.jsonl"))

    by_lang: dict[str, list[dict[str, Any]]] = {"lean": [], "dafny": []}
    seen_keys: set[tuple[str, str, str]] = set()
    for r in raw:
        lang = str(r.get("language") or (r.get("task") or {}).get("language") or "").lower()
        if lang not in ("lean", "dafny"):
            continue
        task = r.get("task") or {}
        if not task.get("targetFile") or not task.get("groundTruthFile") or not task.get("contractCheck"):
            continue
        repo = _extract_formal_repo(r)
        key = (
            repo.lower(),
            str(task["targetFile"]),
            str((task["contractCheck"] or {}).get("verbatimContractHeader", ""))[:100],
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        by_lang[lang].append(r)

    # Round-robin stratify each language across oss_repo so every repo is represented
    stratified: dict[str, list[dict[str, Any]]] = {}
    for lang, items in by_lang.items():
        grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            grp[_extract_formal_repo(it)].append(it)
        ordered: list[dict[str, Any]] = []
        repos = sorted(grp.keys())
        max_len = max((len(v) for v in grp.values()), default=0)
        for i in range(max_len):
            for rp in repos:
                if i < len(grp[rp]):
                    ordered.append(grp[rp][i])
        stratified[lang] = ordered
    return stratified


def _build_one_formal_loop_row(job: dict[str, Any]) -> dict[str, Any]:
    split = job["split"]
    idx = job["idx"]
    src_row = job["src_row"]
    lang = str(src_row.get("language") or src_row["task"]["language"]).lower()
    repo = _extract_formal_repo(src_row)
    md = src_row.get("metadata") or {}
    task = copy.deepcopy(src_row["task"])
    target_rel = str(task["targetFile"])
    gt_src = str(task["groundTruthFile"])
    fence = "lean" if lang == "lean" else "dafny"
    tool_name = "check_lean" if lang == "lean" else "check_dafny"
    arg_key = "lean_code" if lang == "lean" else "dafny_code"
    row_id = f"w27a_formal_{lang}_{split}_{idx:03d}"

    # Persist real OSS target source artifact under assets/{split}/formal_loop/
    art_dir = ASSETS_DIR / split / "formal_loop"
    art_dir.mkdir(parents=True, exist_ok=True)
    ext = ".lean" if lang == "lean" else ".dfy"
    art_file = art_dir / f"{row_id}{ext}"
    art_file.write_text(gt_src, encoding="utf-8")

    # Build clean initial prompt (strip trailing assistant from source row)
    user_msgs = [m for m in src_row["messages"] if m.get("role") == "user"]
    user_content = user_msgs[-1]["content"] if user_msgs else f"Repair `{target_rel}`."
    seed_row: dict[str, Any] = {
        "schema": "tinker-formal-repair/v1",
        "id": row_id,
        "language": lang,
        "task": task,
        "messages": [
            {"role": "system", "content": FORMAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }

    attempts = _make_formal_partial_attempts(src_row)
    if not attempts:
        raise RuntimeError(f"{row_id}: no partial broken attempts generated")

    env = FormalLoopEnv(seed_row, max_turns=5)

    # Turn 1: execute a genuine failing partial attempt through live FormalLoopEnv
    turn1_res = None
    turn1_desc = ""
    turn1_src = ""
    remaining_attempts: list[tuple[str, str]] = []
    for ai, (cand_src, cand_desc) in enumerate(attempts):
        # Peek via verifier first only if needed? No — run first attempt directly on env;
        # if it unexpectedly passes (rare!), rebuild env and try next attempt!
        env_try = FormalLoopEnv(seed_row, max_turns=5)
        t1_think = (
            f"Inspecting the {lang.upper()} proof obligation in `{target_rel}` ({repo}). "
            f"Testing an initial candidate repair ({cand_desc}) via `{tool_name}` to observe exact compiler/verifier diagnostics "
            f"while preserving all theorem/method signatures and contracts verbatim."
        )
        s1 = env_try.step(format_tool_call(tool_name, {arg_key: cand_src}), thinking=t1_think)
        if not s1.tool_result.get("passed") and s1.tool_result.get("diagnostic"):
            env = env_try
            turn1_res = s1.tool_result
            turn1_desc = cand_desc
            turn1_src = cand_src
            remaining_attempts = attempts[ai + 1 :]
            break

    if turn1_res is None:
        raise RuntimeError(f"{row_id}: all Turn-1 attempts passed or lacked diagnostic!")

    # Optional Turn 2 intermediate failure (for ~45% of tasks to yield genuine 3-step error recovery!)
    turn2_res: dict[str, Any] | None = None
    if idx % 2 == 0 and remaining_attempts:
        for cand2_src, cand2_desc in remaining_attempts:
            if cand2_src.strip() == turn1_src.strip():
                continue
            # Check if cand2 produces a distinct failure diagnostic before committing step
            ver2 = w22c.verify_formal_repair_prediction(seed_row, f"```{fence}\n{cand2_src}\n```", use_olean_cache=True)
            if not ver2.get("passed") and ver2.get("diagnostic") and ver2["diagnostic"] != turn1_res.get("diagnostic"):
                e1_lines = turn1_res.get("error_lines") or []
                e1_cats = turn1_res.get("error_categories") or []
                t2_think = (
                    f"Turn-1 `{tool_name}` failed ({turn1_res.get('first_error', turn1_res.get('reason'))}; "
                    f"lines={e1_lines}, categories={e1_cats}). Refining the proof ({cand2_desc}) and re-checking via `{tool_name}`."
                )
                s2 = env.step(format_tool_call(tool_name, {arg_key: cand2_src}), thinking=t2_think)
                turn2_res = s2.tool_result
                break

    last_fail = turn2_res if turn2_res is not None else turn1_res
    fail_lines = last_fail.get("error_lines") or []
    fail_cats = last_fail.get("error_categories") or []
    fail_head = last_fail.get("first_error") or last_fail.get("reason") or "verification error"

    # Repair Verification Turn: submit complete zero-sorry/zero-assume proof -> MUST pass!
    tr_think = (
        f"Analyzing the real `{tool_name}` diagnostic: `{fail_head}` (lines={fail_lines}, categories={fail_cats}). "
        f"Contract preserved={last_fail.get('contractPreserved')}, cheatDetected={last_fail.get('cheatDetected')}. "
        f"Constructing the complete, sound proof/invariant restoration in `{target_rel}` with zero `sorry`/`assume` "
        f"and exact verbatim contract headers, then re-verifying with `{tool_name}`."
    )
    sv = env.step(format_tool_call(tool_name, {arg_key: gt_src}), thinking=tr_think)
    rv = sv.tool_result
    if not rv.get("passed"):
        raise RuntimeError(f"{row_id}: Ground truth failed FormalLoopEnv check: {rv}")

    # Final Submission Turn: fenced source block without <tool_call> -> MUST pass with reward=1.0!
    tf_think = (
        f"Native `{tool_name}` returned `passed: true`, `compilerOk: true`, `contractPreserved: true`, "
        f"`cheatDetected: false`. Emitting the final verified ```{fence} ... ``` file."
    )
    sf = env.step(f"```{fence}\n{gt_src.strip()}\n```", thinking=tf_think)
    if not (sf.done and sf.passed and sf.reward == 1.0):
        raise RuntimeError(f"{row_id}: Final FormalLoopEnv submission failed: {sf.metrics}")

    return {
        "schema": "tinker-formal-repair/v1",
        "id": row_id,
        "split": split,
        "family": "wave27a-multiturn-envs",
        "env": "formal_loop_env",
        "track": "formal-loop-env",
        "language": lang,
        "task_type": f"multiturn_formal_{lang}",
        "oss_repo": repo,
        "oss_license": str(md.get("oss_license") or md.get("license") or "OSS"),
        "oss_file": target_rel,
        "oss_commit": str(md.get("oss_commit") or md.get("commit") or ""),
        "image_paths": [],
        "task": task,
        "messages": copy.deepcopy(env.messages),
        "verifier": {
            "kind": "formal_loop_repair",
            "language": lang,
            "self_check_passed": True,
            "self_check_score": 1.0,
            "self_check_details": sf.metrics,
        },
        "meta": {
            "source_id": str(src_row.get("id", "")),
            "language": lang,
            "target_file": target_rel,
            "artifact_file": w23.repo_rel(art_file),
            "num_turns": env.turn,
            "turn1_passed": False,
            "turn1_attempt_desc": turn1_desc,
            "turn1_metrics": {
                "passed": False,
                "reason": turn1_res.get("reason"),
                "error_lines": turn1_res.get("error_lines", []),
                "error_categories": turn1_res.get("error_categories", []),
                "first_error": turn1_res.get("first_error", ""),
            },
            "turn2_metrics": (
                {
                    "passed": bool(turn2_res.get("passed")),
                    "reason": turn2_res.get("reason"),
                    "error_lines": turn2_res.get("error_lines", []),
                    "first_error": turn2_res.get("first_error", ""),
                }
                if turn2_res is not None
                else None
            ),
            "final_metrics": sf.metrics,
        },
    }


def build_formal_loop_split(split: str, count: int, max_workers: int) -> tuple[list[dict[str, Any]], list[str]]:
    pool_by_lang = _collect_formal_source_pool(split)
    n_lean = count // 2
    n_dafny = count - n_lean
    rows: list[dict[str, Any]] = []
    errors: list[str] = []

    for lang, quota in (("lean", n_lean), ("dafny", n_dafny)):
        cands = pool_by_lang[lang]
        built_lang: list[dict[str, Any]] = []
        # Run in bounded parallel batches so we stop cleanly once quota is met
        batch_size = min(len(cands), quota + 12)
        jobs = [{"split": split, "idx": i, "src_row": cands[i]} for i in range(batch_size)]
        with ThreadPoolExecutor(max_workers=min(max_workers, 4)) as pool:
            futs = [pool.submit(_build_one_formal_loop_row, j) for j in jobs]
            for j, fut in zip(jobs, futs):
                if len(built_lang) >= quota:
                    continue
                try:
                    built_lang.append(fut.result())
                except Exception as exc:
                    errors.append(f"formal_{lang}[{split}][{j['idx']}]: {type(exc).__name__}: {exc}")
        rows.extend(built_lang[:quota])

    rows.sort(key=lambda r: r["id"])
    return rows, errors


# ---------------------------------------------------------------------------
# Audits: Thinking Coverage, Turn-1 Negative Check, Overlap, TmlV0Renderer Dry-Run
# ---------------------------------------------------------------------------

def _audit_thinking_and_turn1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_assistant_turns = 0
    turns_with_thinking = 0
    rows_missing_thinking: list[str] = []
    turn1_failed_count = 0
    turn1_bad_rows: list[str] = []
    gold_passed_count = 0

    for r in rows:
        if r.get("verifier", {}).get("self_check_passed"):
            gold_passed_count += 1
        meta = r.get("meta") or {}
        if meta.get("turn1_passed") is False:
            turn1_failed_count += 1
        else:
            turn1_bad_rows.append(str(r.get("id")))

        row_ok_think = True
        for m in r.get("messages") or []:
            if m.get("role") == "assistant":
                total_assistant_turns += 1
                c = m.get("content")
                has_t = (
                    isinstance(c, list)
                    and any(isinstance(b, dict) and b.get("type") == "thinking" and len(str(b.get("thinking", "")).strip()) >= 20 for b in c)
                    and any(isinstance(b, dict) and b.get("type") == "text" and len(str(b.get("text", "")).strip()) >= 5 for b in c)
                )
                if has_t:
                    turns_with_thinking += 1
                else:
                    row_ok_think = False
        if not row_ok_think:
            rows_missing_thinking.append(str(r.get("id")))

    return {
        "total_rows": len(rows),
        "gold_passed": gold_passed_count,
        "gold_pass_rate": round(gold_passed_count / max(len(rows), 1), 6),
        "turn1_negative_failed": turn1_failed_count,
        "turn1_negative_rate": round(turn1_failed_count / max(len(rows), 1), 6),
        "turn1_unexpected_passes": turn1_bad_rows,
        "total_assistant_turns": total_assistant_turns,
        "assistant_turns_with_thinking": turns_with_thinking,
        "thinking_coverage": round(turns_with_thinking / max(total_assistant_turns, 1), 6),
        "rows_missing_thinking": rows_missing_thinking,
    }


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    env_counts: Counter[str] = Counter()
    env_pass: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()
    mesh_subtask_counts: Counter[str] = Counter()
    formal_lang_counts: Counter[str] = Counter()
    turn_dist: Counter[int] = Counter()
    repos: set[str] = set()
    web_frameworks: set[str] = set()
    missing_imgs: list[str] = []

    for r in rows:
        ev = str(r["env"])
        env_counts[ev] += 1
        if r["verifier"].get("self_check_passed"):
            env_pass[ev] += 1
        meta = r.get("meta") or {}
        turn_dist[int(meta.get("num_turns", 0))] += 1
        if r.get("oss_repo"):
            repos.add(str(r["oss_repo"]))
        if ev == "web_repo_env":
            arch_counts[str(meta.get("architecture", ""))] += 1
            if r.get("oss_repo"):
                web_frameworks.add(str(r["oss_repo"]))
        elif ev == "mesh_cad_env":
            mesh_subtask_counts[str(meta.get("subtask", ""))] += 1
        elif ev == "formal_loop_env":
            formal_lang_counts[str(r.get("language", ""))] += 1
        for p in r.get("image_paths") or []:
            if not w23.resolve_repo_path(p).is_file():
                missing_imgs.append(p)

    think_stats = _audit_thinking_and_turn1(rows)
    return {
        "total": len(rows),
        "passed": sum(env_pass.values()),
        "pass_rate": round(sum(env_pass.values()) / max(len(rows), 1), 6),
        "per_env": {
            e: {"count": env_counts[e], "passed": env_pass[e], "pass_rate": round(env_pass[e] / max(env_counts[e], 1), 6)}
            for e in sorted(env_counts.keys())
        },
        "web_architectures": dict(sorted(arch_counts.items())),
        "web_unique_frameworks": len(web_frameworks),
        "mesh_subtasks": dict(sorted(mesh_subtask_counts.items())),
        "formal_languages": dict(sorted(formal_lang_counts.items())),
        "turn_distribution": {str(k): v for k, v in sorted(turn_dist.items())},
        "unique_oss_repos": len(repos),
        "oss_repos": sorted(repos),
        "missing_images": len(missing_imgs),
        "thinking_and_turn1": think_stats,
    }


def _run_tml_v0_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Hydrate & tokenize 100% of train & eval trajectories via TmlV0Renderer (zero API calls)."""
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
        failed: list[dict[str, str]] = []
        multimodal_rows = 0
        for r in rows:
            try:
                msgs = hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                row_img_chunks = 0
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    n_img = sum(1 for c in mi.chunks if type(c).__name__ == "ImageChunk")
                    row_img_chunks = max(row_img_chunks, n_img)
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    if float((weights > 0).sum().item()) <= 0:
                        raise ValueError("zero trainable tokens")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                if row_img_chunks > 0:
                    multimodal_rows += 1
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
            "multimodal_rows": multimodal_rows,
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "sample_failures": failed[:5],
        }

    summary["overall_max_tokens"] = overall_max
    summary["all_ok"] = all_ok
    return summary


# ---------------------------------------------------------------------------
# CLI Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Build & audit Wave 27A Multi-Turn Environment Trajectories.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--train-per-env", type=int, default=50)
    parser.add_argument("--eval-per-env", type=int, default=12)
    parser.add_argument("--max-ctx", type=int, default=65536)
    parser.add_argument("--skip-dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[Wave 27A] Loading broadened 18-train + 4-eval real OSS CSS framework catalog...", flush=True)
    frameworks = w23c.load_extended_frameworks()
    print(f"[Wave 27A] Loaded {len(frameworks['train'])} train + {len(frameworks['eval'])} eval CSS frameworks.", flush=True)

    all_errors: dict[str, list[str]] = {}

    print(f"[Wave 27A] 1/3 Building WebRepoEnv ({args.train_per_env} train / {args.eval_per_env} eval)...", flush=True)
    web_train, e1 = build_web_repo_split("train", args.train_per_env, frameworks["train"], args.workers)
    web_eval, e2 = build_web_repo_split("eval", args.eval_per_env, frameworks["eval"], args.workers)
    all_errors["web_repo_train"] = e1
    all_errors["web_repo_eval"] = e2
    print(f"[Wave 27A] WebRepoEnv done: train={len(web_train)}, eval={len(web_eval)}, errs={len(e1)+len(e2)}", flush=True)

    print(f"[Wave 27A] 2/3 Building MeshCadEnv ({args.train_per_env} train / {args.eval_per_env} eval)...", flush=True)
    mesh_train, e3 = build_mesh_cad_split("train", args.train_per_env, args.workers)
    mesh_eval, e4 = build_mesh_cad_split("eval", args.eval_per_env, args.workers)
    all_errors["mesh_cad_train"] = e3
    all_errors["mesh_cad_eval"] = e4
    print(f"[Wave 27A] MeshCadEnv done: train={len(mesh_train)}, eval={len(mesh_eval)}, errs={len(e3)+len(e4)}", flush=True)

    print(f"[Wave 27A] 3/3 Building FormalLoopEnv ({args.train_per_env} train / {args.eval_per_env} eval)...", flush=True)
    formal_train, e5 = build_formal_loop_split("train", args.train_per_env, args.workers)
    formal_eval, e6 = build_formal_loop_split("eval", args.eval_per_env, args.workers)
    all_errors["formal_loop_train"] = e5
    all_errors["formal_loop_eval"] = e6
    print(f"[Wave 27A] FormalLoopEnv done: train={len(formal_train)}, eval={len(formal_eval)}, errs={len(e5)+len(e6)}", flush=True)

    train_rows = web_train + mesh_train + formal_train
    eval_rows = web_eval + mesh_eval + formal_eval

    train_path = OUT_DIR / "train.jsonl"
    eval_path = OUT_DIR / "eval.jsonl"
    _save_jsonl(train_path, train_rows)
    _save_jsonl(eval_path, eval_rows)

    train_stats = _summarize_split(train_rows)
    eval_stats = _summarize_split(eval_rows)

    existing_eval_repos, existing_train_repos = _collect_all_existing_benchmark_repos()
    tr_low = {r.lower() for r in train_stats["oss_repos"]}
    ev_low = {r.lower() for r in eval_stats["oss_repos"]}

    overlap_tr_vs_ev = sorted(tr_low & ev_low)
    overlap_tr_vs_all_eval = sorted(tr_low & existing_eval_repos)
    overlap_ev_vs_all_train = sorted(ev_low & existing_train_repos)
    disjoint_clean = (
        len(overlap_tr_vs_ev) == 0
        and len(overlap_tr_vs_all_eval) == 0
        and len(overlap_ev_vs_all_train) == 0
    )

    dry_run: dict[str, Any] | None = None
    if not args.skip_dry_run:
        print("[Wave 27A] Running local TmlV0Renderer tokenization dry-run (max_ctx=65536, zero API calls)...", flush=True)
        dry_run = _run_tml_v0_dry_run(train_rows, eval_rows, max_ctx=args.max_ctx)

    audit = {
        "wave": "wave27a-multiturn-envs",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "train": train_stats,
        "eval": eval_stats,
        "repo_disjointness": {
            "train_repos": len(tr_low),
            "eval_repos": len(ev_low),
            "train_vs_eval_overlap": overlap_tr_vs_ev,
            "train_vs_all_heldout_eval_benchmarks_overlap": overlap_tr_vs_all_eval,
            "eval_vs_all_prior_train_overlap": overlap_ev_vs_all_train,
            "clean": disjoint_clean,
        },
        "tml_v0_dry_run": dry_run,
        "skipped_candidate_errors": {k: v[:10] for k, v in all_errors.items() if v},
    }
    audit_path = OUT_DIR / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("\n================ WAVE 27A AUDIT SUMMARY ================", flush=True)
    print(
        f"TRAIN: {train_stats['passed']}/{train_stats['total']} gold pass | "
        f"turn1_neg={train_stats['thinking_and_turn1']['turn1_negative_failed']}/{train_stats['total']} | "
        f"thinking={train_stats['thinking_and_turn1']['thinking_coverage']*100:.1f}% | "
        f"repos={train_stats['unique_oss_repos']} (web_fws={train_stats['web_unique_frameworks']})"
    )
    for ev, info in train_stats["per_env"].items():
        print(f"  [train] {ev:18s} {info['passed']}/{info['count']}")
    print(
        f"EVAL : {eval_stats['passed']}/{eval_stats['total']} gold pass | "
        f"turn1_neg={eval_stats['thinking_and_turn1']['turn1_negative_failed']}/{eval_stats['total']} | "
        f"thinking={eval_stats['thinking_and_turn1']['thinking_coverage']*100:.1f}% | "
        f"repos={eval_stats['unique_oss_repos']} (web_fws={eval_stats['web_unique_frameworks']})"
    )
    for ev, info in eval_stats["per_env"].items():
        print(f"  [eval ] {ev:18s} {info['passed']}/{info['count']}")
    print(
        f"Repo disjointness clean: {disjoint_clean} "
        f"(tr_vs_ev={len(overlap_tr_vs_ev)}, tr_vs_all_eval={len(overlap_tr_vs_all_eval)}, ev_vs_all_tr={len(overlap_ev_vs_all_train)})"
    )
    if dry_run is not None:
        print(
            f"TmlV0Renderer dry-run: all_ok={dry_run['all_ok']} | "
            f"train_max={dry_run['splits']['train']['max_tokens']} | "
            f"eval_max={dry_run['splits']['eval']['max_tokens']} | "
            f"overall_max={dry_run['overall_max_tokens']} (<= {args.max_ctx})"
        )

    ok = (
        train_stats["total"] == args.train_per_env * 3
        and eval_stats["total"] == args.eval_per_env * 3
        and train_stats["passed"] == train_stats["total"]
        and eval_stats["passed"] == eval_stats["total"]
        and train_stats["thinking_and_turn1"]["turn1_negative_failed"] == train_stats["total"]
        and eval_stats["thinking_and_turn1"]["turn1_negative_failed"] == eval_stats["total"]
        and train_stats["thinking_and_turn1"]["thinking_coverage"] == 1.0
        and eval_stats["thinking_and_turn1"]["thinking_coverage"] == 1.0
        and train_stats["missing_images"] == 0
        and eval_stats["missing_images"] == 0
        and disjoint_clean
        and (dry_run is None or dry_run["all_ok"])
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
