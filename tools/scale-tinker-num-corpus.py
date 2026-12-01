#!/usr/bin/env python3
"""Wave 27E Real-OSS Data Broadener & Cacher for `tinker_num` (Tracks 0 & A-F).

Expands the 100% real-OSS backing corpora under `runs/tinker-num-real-data/` while strictly
enforcing train/eval repo & dataset disjointness and preserving all existing eval splits:
  1. `oss_images_manifest.json`: 300+ diverse real OSS train images (UI screenshots, icons,
     emojis, textures from Wave 23/23B/23C + non-eval repos in `/tmp/wave23_oss_repos`) and
     100+ eval images strictly from `runs/web-vision-bench-v1` + eval-only repos.
  2. `meshes_3d_manifest.json` + `meshes_3d_cache/*.npz`: All valid real OSS train 3D meshes
     from `runs/wave24-3d-modeling` + non-eval repos in `/tmp/wave24_oss_repos`, and eval
     meshes strictly from `runs/3d-model-bench-v1` + eval-only repos (`CadQuery`,
     `fogleman/sdf`, `KhronosGroup/glTF-Sample-Assets`, `mikedh/trimesh`, `BelfrySCAD/BOSL2`).
  3. `ml_manifest.json`: Preserves all 55 existing datasets (33 train / 22 eval) and adds
     verified train-only real datasets from local `raw_repos` (`jbrownlee`, `vega`, `seaborn`).
  4. `linalg_qp_real.json`: Preserves all 60 eval problems untouched and expands train
     problems from 120 -> 420 across real ridge, empirical covariance, real kNN graph
     Laplacian SPD, constrained ridge QP, and Markowitz portfolio QP families.
  5. `odebench_real.json`: Preserves all 16 eval trajectories untouched and expands train
     trajectories from 40 -> 400 across the 20 train ODEBench systems via autonomous
     time-shifted windows + DOP853 multi-IC verified integrations.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.integrate import solve_ivp
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_DIR = REPO_ROOT / "runs" / "tinker-num-real-data"

# Strict eval-only 3D mesh repos (NEVER allowed in train!)
EVAL_3D_REPOS: frozenset[str] = frozenset({
    "CadQuery/cadquery",
    "fogleman/sdf",
    "KhronosGroup/glTF-Sample-Assets",
    "mikedh/trimesh",
    "BelfrySCAD/BOSL2",
})


def _norm_repo_name(name: str) -> str:
    return name.strip().replace("__", "/")


def _discover_web_vision_eval_repos() -> set[str]:
    """Collect every OSS repo appearing in `runs/web-vision-bench-v1` so train NEVER touches them."""
    eval_dir = REPO_ROOT / "runs" / "web-vision-bench-v1"
    repos: set[str] = set()
    if eval_dir.is_dir():
        for jl in sorted(eval_dir.glob("*.jsonl")):
            for line in jl.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                for k in ("oss_repo", "repo", "source_repo"):
                    v = rec.get(k)
                    if v:
                        repos.add(_norm_repo_name(str(v)))
    return repos


# ---------------------------------------------------------------------------
# 1. Real-OSS Image Bank (`oss_images_manifest.json`)
# ---------------------------------------------------------------------------

def _is_valid_real_image(path: Path) -> tuple[bool, str, tuple[int, int]]:
    """Verify image opens cleanly, is >= 24px, has real visual variance, and return md5."""
    try:
        with Image.open(path) as raw:
            w, h = raw.size
            if min(w, h) < 24 or max(w, h) > 4096:
                return False, "", (w, h)
            # Composite transparent icons onto neutral light canvas so icons stay crisp
            if raw.mode in ("RGBA", "LA") or ("transparency" in raw.info):
                rgba = raw.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (236, 239, 244, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = raw.convert("RGB")
            thumb = rgb.resize((32, 32), Image.Resampling.BILINEAR)
            arr = np.asarray(thumb, dtype=np.float32) / 255.0
            if float(np.std(arr)) < 0.045:
                return False, "", (w, h)
            digest = hashlib.md5(arr.tobytes()).hexdigest()
            return True, digest, (w, h)
    except Exception:
        return False, "", (0, 0)


def build_oss_images_manifest() -> dict[str, Any]:
    eval_repos = _discover_web_vision_eval_repos()
    rng = np.random.default_rng(2701)

    train_buckets: dict[str, list[tuple[Path, str]]] = {}
    eval_buckets: dict[str, list[tuple[Path, str]]] = {}

    # A) Train rendered OSS web-vision assets (Wave 23 / 23B / 23C — all verified 0 eval repo overlap)
    for bucket_name, rel_dir in [
        ("wave23_web_vision", REPO_ROOT / "runs" / "wave23-web-vision" / "assets"),
        ("wave23b_diverse", REPO_ROOT / "runs" / "wave23b-web-vision-diverse" / "assets"),
        ("wave23c_multifile", REPO_ROOT / "runs" / "wave23c-multifile-web" / "assets"),
    ]:
        if rel_dir.is_dir():
            files = sorted(rel_dir.rglob("*.png"))
            train_buckets[bucket_name] = [(p, bucket_name) for p in files if "eval" not in p.name.lower()]

    # B) Eval rendered OSS web-vision assets (ONLY from web-vision-bench-v1!)
    eval_assets_dir = REPO_ROOT / "runs" / "web-vision-bench-v1" / "assets"
    if eval_assets_dir.is_dir():
        eval_buckets["web_vision_bench_v1"] = [
            (p, "web_vision_bench_v1") for p in sorted(eval_assets_dir.rglob("*.png"))
        ]

    # C) Real OSS raster PNG/JPG assets in `/tmp/wave23_oss_repos` strictly partitioned by repo
    oss_root = Path("/tmp/wave23_oss_repos")
    if oss_root.is_dir():
        for rdir in sorted(oss_root.iterdir()):
            if not rdir.is_dir():
                continue
            repo_norm = _norm_repo_name(rdir.name)
            imgs = sorted(
                list(rdir.rglob("*.png"))
                + list(rdir.rglob("*.jpg"))
                + list(rdir.rglob("*.jpeg"))
            )
            if not imgs:
                continue
            # Deterministically shuffle within each repo so we sample diverse assets (not just first 10)
            perm = rng.permutation(len(imgs))
            imgs = [imgs[int(i)] for i in perm]
            if repo_norm in eval_repos:
                eval_buckets[repo_norm] = [(p, repo_norm) for p in imgs[:30]]
            else:
                # Cap per-repo raw candidates so one giant repo (twemoji) doesn't dominate
                train_buckets[repo_norm] = [(p, repo_norm) for p in imgs[:80]]

    def _collect_stratified(
        buckets: dict[str, list[tuple[Path, str]]],
        split: str,
        target_count: int,
        seen_hashes: set[str],
    ) -> list[dict[str, Any]]:
        # Round-robin across buckets for maximum visual & repo diversity!
        keys = sorted(buckets.keys())
        cursors = {k: 0 for k in keys}
        collected: list[dict[str, Any]] = []
        per_bucket_cap = max(35, target_count // max(1, len(keys)) + 15)
        per_bucket_cnt = {k: 0 for k in keys}

        while len(collected) < target_count:
            progressed = False
            for k in keys:
                if len(collected) >= target_count:
                    break
                if per_bucket_cnt[k] >= per_bucket_cap:
                    continue
                items = buckets[k]
                while cursors[k] < len(items):
                    p, repo = items[cursors[k]]
                    cursors[k] += 1
                    ok, digest, (w, h) = _is_valid_real_image(p)
                    if not ok or digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    try:
                        rel = str(p.relative_to(REPO_ROOT))
                    except ValueError:
                        rel = str(p)
                    collected.append({
                        "split": split,
                        "path": rel,
                        "abs_path": str(p.resolve()),
                        "source_repo": repo,
                        "width": int(w),
                        "height": int(h),
                        "md5": digest,
                    })
                    per_bucket_cnt[k] += 1
                    progressed = True
                    break
            if not progressed:
                break
        return collected

    seen_hashes: set[str] = set()
    # Collect eval FIRST so eval image hashes can NEVER enter train even if identical icon exists across repos
    eval_entries = _collect_stratified(eval_buckets, "eval", target_count=110, seen_hashes=seen_hashes)
    train_entries = _collect_stratified(train_buckets, "train", target_count=340, seen_hashes=seen_hashes)

    tr_repos = {e["source_repo"] for e in train_entries}
    ev_repos = {e["source_repo"] for e in eval_entries}
    assert not (tr_repos & ev_repos), f"Image repo leakage: {tr_repos & ev_repos}"
    assert not ({e["md5"] for e in train_entries} & {e["md5"] for e in eval_entries}), "Image hash leakage!"

    payload = {
        "schema_version": "1.0",
        "num_train": len(train_entries),
        "num_eval": len(eval_entries),
        "train_repos": sorted(tr_repos),
        "eval_repos": sorted(ev_repos),
        "eval_repo_blocklist": sorted(eval_repos),
        "images": train_entries + eval_entries,
    }
    (REAL_DATA_DIR / "oss_images_manifest.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[images] train={len(train_entries)} ({len(tr_repos)} sources), "
        f"eval={len(eval_entries)} ({len(ev_repos)} sources), overlap=0"
    )
    return payload


# ---------------------------------------------------------------------------
# 2. Real-OSS 3D Mesh Bank & Pre-Sampled Surface Cache (`meshes_3d_manifest.json`)
# ---------------------------------------------------------------------------

def _load_mesh_verts_faces(path: Path) -> tuple[np.ndarray, np.ndarray]:
    m = trimesh.load(path, force="mesh")
    if isinstance(m, trimesh.Scene):
        geoms = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) >= 4]
        if not geoms:
            raise ValueError(f"Empty scene: {path}")
        m = trimesh.util.concatenate(geoms)
    V = np.asarray(m.vertices, dtype=np.float32)
    F = np.asarray(m.faces, dtype=np.int32)
    if V.ndim != 2 or V.shape[1] != 3 or V.shape[0] < 8 or F.ndim != 2 or F.shape[1] != 3 or F.shape[0] < 8:
        raise ValueError(f"Degenerate mesh: {path}")
    if not (np.all(np.isfinite(V)) and np.all(F >= 0) and np.all(F < len(V))):
        raise ValueError(f"Non-finite or out-of-bounds mesh: {path}")
    lo, hi = V.min(axis=0), V.max(axis=0)
    span = float(np.max(hi - lo))
    if span < 1e-6:
        raise ValueError(f"Zero-extent mesh: {path}")
    center = 0.5 * (lo + hi)
    V = (V - center) * (1.44 / span)
    return V, F


def _sample_surface_pts_nrm(
    V: np.ndarray,
    F: np.ndarray,
    num_pts: int,
    rng: np.random.Generator,
    *,
    outward_winding_ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=-1)
    total = float(np.sum(areas))
    if total <= 1e-9 or not math.isfinite(total):
        idx = rng.integers(0, V.shape[0], size=num_pts)
        pts = V[idx].copy()
        nrm = pts / np.maximum(np.linalg.norm(pts, axis=-1, keepdims=True), 1e-6)
        return pts.astype(np.float32), nrm.astype(np.float32)
    probs = areas / total
    f_idx = rng.choice(F.shape[0], size=num_pts, replace=True, p=probs)
    u = np.sqrt(rng.uniform(0.0, 1.0, size=(num_pts, 1)).astype(np.float32))
    v = rng.uniform(0.0, 1.0, size=(num_pts, 1)).astype(np.float32)
    pts = (1.0 - u) * v0[f_idx] + u * (1.0 - v) * v1[f_idx] + u * v * v2[f_idx]
    nrm = cross[f_idx] / np.maximum(np.linalg.norm(cross[f_idx], axis=-1, keepdims=True), 1e-6)
    # Orient normals consistently outward if mostly inward
    cent = np.mean(pts, axis=0, keepdims=True)
    outward_frac = float(np.mean(np.sum((pts - cent) * nrm, axis=-1) >= 0.0))
    if outward_winding_ratio < 0.55 or outward_frac < 0.48:
        flip = np.sum((pts - cent) * nrm, axis=-1, keepdims=True) < 0.0
        nrm = np.where(flip, -nrm, nrm)
    return pts.astype(np.float32), nrm.astype(np.float32)


def build_meshes_3d_manifest() -> dict[str, Any]:
    cache_dir = REAL_DATA_DIR / "meshes_3d_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2702)

    entries: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    seen_geom_keys: set[tuple[int, int, str]] = set()

    def _add_mesh(split: str, slug: str, oss_repo: str, path: Path, owr: float = 0.8) -> bool:
        oss_repo = _norm_repo_name(oss_repo)
        if split == "train" and oss_repo in EVAL_3D_REPOS:
            raise AssertionError(f"Attempted to add eval 3D repo {oss_repo} into train!")
        if split == "eval" and oss_repo not in EVAL_3D_REPOS:
            raise AssertionError(f"Attempted to add non-eval 3D repo {oss_repo} into eval!")
        clean_slug = slug.replace("/", "__").replace(" ", "_")
        if clean_slug in seen_slugs:
            return False
        try:
            V, F = _load_mesh_verts_faces(path)
        except Exception:
            return False
        # Deduplicate identical geometry (same vertex count, face count, bbox signature)
        bbox_sig = ",".join(f"{x:.3f}" for x in np.round(V.std(axis=0), 3))
        gkey = (int(len(V)), int(len(F)), bbox_sig)
        if gkey in seen_geom_keys:
            return False
        seen_geom_keys.add(gkey)
        seen_slugs.add(clean_slug)

        pts_hi, nrm_hi = _sample_surface_pts_nrm(V, F, 900, rng, outward_winding_ratio=owr)
        npz_name = f"{split}_{len(entries):03d}_{clean_slug[:48]}.npz"
        np.savez_compressed(cache_dir / npz_name, pts_hi=pts_hi, nrm_hi=nrm_hi)
        try:
            rel_src = str(path.relative_to(REPO_ROOT))
        except ValueError:
            rel_src = str(path)
        entries.append({
            "split": split,
            "slug": clean_slug,
            "oss_repo": oss_repo,
            "source_mesh": rel_src,
            "npz_relpath": f"meshes_3d_cache/{npz_name}",
            "num_vertices": int(len(V)),
            "num_faces": int(len(F)),
            "outward_winding_ratio": float(owr),
        })
        return True

    # 1. Existing Wave 24 eval manifest first (exact eval parity!)
    ev_manifest = REPO_ROOT / "runs" / "3d-model-bench-v1" / "meshes_manifest.json"
    if ev_manifest.is_file():
        for e in json.loads(ev_manifest.read_text(encoding="utf-8")):
            p = REPO_ROOT / e["mesh_obj"]
            if p.is_file():
                _add_mesh(
                    "eval",
                    str(e["slug"]),
                    str(e["oss_repo"]),
                    p,
                    owr=float((e.get("stats") or {}).get("outward_winding_ratio", 0.8)),
                )

    # 2. Existing Wave 24 train manifest (32 curated normalized real OSS meshes)
    tr_manifest = REPO_ROOT / "runs" / "wave24-3d-modeling" / "meshes_manifest.json"
    if tr_manifest.is_file():
        for e in json.loads(tr_manifest.read_text(encoding="utf-8")):
            p = REPO_ROOT / e["mesh_obj"]
            if p.is_file():
                _add_mesh(
                    "train",
                    str(e["slug"]),
                    str(e["oss_repo"]),
                    p,
                    owr=float((e.get("stats") or {}).get("outward_winding_ratio", 0.8)),
                )

    # 3. Broaden from ALL real meshes in `/tmp/wave24_oss_repos` (strictly split by repo!)
    oss3d = Path("/tmp/wave24_oss_repos")
    if oss3d.is_dir():
        for rdir in sorted(oss3d.iterdir()):
            if not rdir.is_dir():
                continue
            repo_norm = _norm_repo_name(rdir.name)
            split = "eval" if repo_norm in EVAL_3D_REPOS else "train"
            files = sorted(
                list(rdir.rglob("*.obj"))
                + list(rdir.rglob("*.stl"))
                + list(rdir.rglob("*.ply"))
                + list(rdir.rglob("*.off"))
                + list(rdir.rglob("*.glb"))
            )
            for f in files:
                stem = f"{rdir.name.split('__')[-1].lower().replace('-', '_')}__{f.stem.lower()}"
                _add_mesh(split, stem, repo_norm, f)

    tr_meshes = [e for e in entries if e["split"] == "train"]
    ev_meshes = [e for e in entries if e["split"] == "eval"]
    tr_repos = {e["oss_repo"] for e in tr_meshes}
    ev_repos = {e["oss_repo"] for e in ev_meshes}
    assert not (tr_repos & ev_repos), f"3D repo leakage: {tr_repos & ev_repos}"
    assert not (tr_repos & EVAL_3D_REPOS), f"Eval 3D repo in train: {tr_repos & EVAL_3D_REPOS}"

    payload = {
        "schema_version": "1.0",
        "num_train": len(tr_meshes),
        "num_eval": len(ev_meshes),
        "train_repos": sorted(tr_repos),
        "eval_repos": sorted(ev_repos),
        "meshes": entries,
    }
    (REAL_DATA_DIR / "meshes_3d_manifest.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[meshes_3d] train={len(tr_meshes)} ({sorted(tr_repos)}), "
        f"eval={len(ev_meshes)} ({sorted(ev_repos)}), overlap=0"
    )
    return payload


# ---------------------------------------------------------------------------
# 3. Broaden Real Train-Only ML Datasets (`ml_manifest.json`)
# ---------------------------------------------------------------------------

def _rank_top_features(X: np.ndarray, y: np.ndarray | None, k: int) -> list[int]:
    d = X.shape[1]
    if d <= k:
        return list(range(d))
    scores: list[tuple[float, int]] = []
    for j in range(d):
        col = X[:, j]
        sd = float(np.std(col))
        if sd < 1e-8:
            scores.append((-1.0, j))
            continue
        if y is not None and len(y) == len(col) and float(np.std(y)) > 1e-8:
            corr = abs(float(np.corrcoef(col, y.astype(np.float64))[0, 1]))
            scores.append((corr if math.isfinite(corr) else 0.0, j))
        else:
            scores.append((sd, j))
    scores.sort(key=lambda t: (-t[0], t[1]))
    return [j for _, j in scores[:k]]


def broaden_ml_manifest() -> dict[str, Any]:
    mp = REAL_DATA_DIR / "ml_manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    existing = {e["name"]: e for e in manifest["datasets"]}
    eval_names = {e["name"] for e in manifest["datasets"] if e["split"] == "eval"}
    ml_dir = REAL_DATA_DIR / "ml-datasets"

    raw_jb = REAL_DATA_DIR / "raw_repos" / "jbrownlee-Datasets"
    raw_vg = REAL_DATA_DIR / "raw_repos" / "vega-datasets" / "data"
    raw_sb = REPO_ROOT / "runs" / "tinker-num-ml-data" / "seaborn-data"

    added: list[str] = []

    def _register_train(
        name: str,
        category: str,
        X: np.ndarray,
        y: np.ndarray | None,
        feat_names: list[str],
        source_repo: str,
        source_file: str,
        license_name: str,
        num_classes: int,
    ) -> None:
        if name in existing or name in eval_names:
            return
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[0] < 32 or not np.all(np.isfinite(X)):
            return
        # Cap huge tables deterministically to 2500 rows for instant npz loading
        if X.shape[0] > 2500:
            rng = np.random.default_rng(abs(hash(name)) % (2**31))
            sel = np.sort(rng.choice(X.shape[0], size=2500, replace=False))
            X = X[sel]
            if y is not None:
                y = y[sel]
        top4 = np.array(_rank_top_features(X, y, 4), dtype=np.int64)
        top2 = np.array(_rank_top_features(X, y, 2), dtype=np.int64)
        npz_name = f"{name}.npz"
        save_kw: dict[str, Any] = {"X": X, "top4_indices": top4, "top2_indices": top2}
        if y is not None:
            save_kw["y"] = y
        np.savez_compressed(ml_dir / npz_name, **save_kw)
        entry = {
            "name": name,
            "category": category,
            "split": "train",
            "source_repo": source_repo,
            "source_file": source_file,
            "license": license_name,
            "num_rows": int(X.shape[0]),
            "num_features": int(X.shape[1]),
            "feature_names": feat_names,
            "num_classes": int(num_classes),
            "npz_relpath": f"ml-datasets/{npz_name}",
        }
        manifest["datasets"].append(entry)
        existing[name] = entry
        added.append(name)

    # Extra train-only real datasets from local raw_repos (ZERO overlap with eval datasets!)
    # 1. german_credit (classification, binary, 1000 rows, 7 numeric features)
    gp = raw_jb / "german.csv"
    if gp.is_file():
        X_rows, y_rows = [], []
        num_cols = [1, 4, 7, 10, 12, 15, 17]
        for line in gp.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 21:
                continue
            try:
                feats = [float(parts[c]) for c in num_cols]
                lbl = 1 if int(parts[-1]) == 2 else 0
                if all(math.isfinite(v) for v in feats):
                    X_rows.append(feats)
                    y_rows.append(lbl)
            except Exception:
                continue
        if len(X_rows) >= 100:
            _register_train(
                "german_credit", "classification",
                np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int64),
                ["duration", "credit_amt", "inst_rate", "residence", "age", "num_credits", "dependents"],
                "jbrownlee/Datasets", "jbrownlee/Datasets/german.csv", "Public-Domain/UCI", 2,
            )

    # 2. healthexp (regression, seaborn-data)
    hp = raw_sb / "healthexp.csv"
    if hp.is_file():
        with hp.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        countries = sorted({r["Country"] for r in rows if r.get("Country")})
        cmap = {c: float(i) for i, c in enumerate(countries)}
        X_rows, y_rows = [], []
        for r in rows:
            try:
                X_rows.append([float(r["Year"]), float(r["Spending_USD"]), cmap[r["Country"]], math.log1p(float(r["Spending_USD"]))])
                y_rows.append(float(r["Life_Expectancy"]))
            except Exception:
                continue
        if len(X_rows) >= 50:
            _register_train(
                "healthexp", "regression",
                np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.float32),
                ["Year", "Spending_USD", "Country_id", "log_Spending_USD"],
                "mwaskom/seaborn-data", "mwaskom/seaborn-data/healthexp.csv", "BSD-3-Clause", 1,
            )

    # 3. fmri_bold (regression, seaborn-data)
    fp = raw_sb / "fmri.csv"
    if fp.is_file():
        with fp.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        X_rows, y_rows = [], []
        for r in rows:
            try:
                subj = float(str(r["subject"]).lstrip("s"))
                tp = float(r["timepoint"])
                ev = 1.0 if r["event"] == "stim" else 0.0
                reg = 1.0 if r["region"] == "parietal" else 0.0
                X_rows.append([subj, tp, ev, reg])
                y_rows.append(float(r["signal"]))
            except Exception:
                continue
        if len(X_rows) >= 100:
            _register_train(
                "fmri_bold", "regression",
                np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.float32),
                ["subject", "timepoint", "event_stim", "region_parietal"],
                "mwaskom/seaborn-data", "mwaskom/seaborn-data/fmri.csv", "BSD-3-Clause", 1,
            )

    # 4. gapminder_health_income (clustering + regression features, vega-datasets)
    gmp = raw_vg / "gapminder-health-income.csv"
    if gmp.is_file():
        with gmp.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        X_rows = []
        for r in rows:
            try:
                inc = math.log1p(max(0.0, float(r["income"])))
                hlth = float(r["health"])
                pop = math.log1p(max(0.0, float(r["population"])))
                X_rows.append([inc, hlth, pop])
            except Exception:
                continue
        if len(X_rows) >= 100:
            _register_train(
                "gapminder_health_income", "clustering",
                np.array(X_rows, dtype=np.float32), None,
                ["log_income", "health", "log_population"],
                "vega/vega-datasets", "vega/vega-datasets/gapminder-health-income.csv", "BSD-3-Clause", 0,
            )

    # 5. flights_2k (clustering, vega-datasets)
    f2p = raw_vg / "flights-2k.json"
    if f2p.is_file():
        data = json.loads(f2p.read_text(encoding="utf-8"))
        X_rows = []
        for r in data:
            try:
                X_rows.append([float(r["delay"]), float(r["distance"])])
            except Exception:
                continue
        if len(X_rows) >= 100:
            _register_train(
                "flights_2k_delay_dist", "clustering",
                np.array(X_rows, dtype=np.float32), None,
                ["delay", "distance"],
                "vega/vega-datasets", "vega/vega-datasets/flights-2k.json", "BSD-3-Clause", 0,
            )

    # 6. dots_neuro (clustering, seaborn-data)
    dp = raw_sb / "dots.csv"
    if dp.is_file():
        with dp.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        X_rows = []
        for r in rows:
            try:
                X_rows.append([float(r["time"]), float(r["coherence"]), float(r["firing_rate"])])
            except Exception:
                continue
        if len(X_rows) >= 100:
            _register_train(
                "dots_neuro", "clustering",
                np.array(X_rows, dtype=np.float32), None,
                ["time", "coherence", "firing_rate"],
                "mwaskom/seaborn-data", "mwaskom/seaborn-data/dots.csv", "BSD-3-Clause", 0,
            )

    # 7. driving_miles_gas (clustering, vega-datasets)
    drp = raw_vg / "driving.json"
    if drp.is_file():
        data = json.loads(drp.read_text(encoding="utf-8"))
        X_rows = []
        for r in data:
            try:
                X_rows.append([float(r["miles"]), float(r["gas"]), float(r["year"])])
            except Exception:
                continue
        if len(X_rows) >= 40:
            _register_train(
                "driving_miles_gas", "clustering",
                np.array(X_rows, dtype=np.float32), None,
                ["miles", "gas", "year"],
                "vega/vega-datasets", "vega/vega-datasets/driving.json", "BSD-3-Clause", 0,
            )

    # 8. iowa_electricity (time_series, vega-datasets)
    iep = raw_vg / "iowa-electricity.csv"
    if iep.is_file():
        with iep.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        by_yr: dict[str, float] = {}
        for r in rows:
            try:
                yr = str(r["year"])
                by_yr[yr] = by_yr.get(yr, 0.0) + float(r["net_generation"])
            except Exception:
                continue
        vals = [by_yr[k] for k in sorted(by_yr.keys())]
        if len(vals) >= 15:
            # Also load per-source series if total is short; wait 17 years * 3 sources = 51 points in csv
            pass
        # Better: wheat.json (53 points) and unemployment-across-industries.json (120+ points!)

    # 9. unemployment_industries (time_series, vega-datasets)
    uip = raw_vg / "unemployment-across-industries.json"
    if uip.is_file():
        data = json.loads(uip.read_text(encoding="utf-8"))
        by_ym: dict[tuple[int, int], float] = {}
        for r in data:
            try:
                k = (int(r["year"]), int(r["month"]))
                by_ym[k] = by_ym.get(k, 0.0) + float(r["count"])
            except Exception:
                continue
        vals = [by_ym[k] for k in sorted(by_ym.keys())]
        if len(vals) >= 60:
            y_arr = np.array(vals, dtype=np.float32)
            X_arr = np.linspace(0.0, 1.0, len(y_arr), dtype=np.float32)[:, None]
            _register_train(
                "unemployment_industries", "time_series",
                X_arr, y_arr, ["time_index"],
                "vega/vega-datasets", "vega/vega-datasets/unemployment-across-industries.json", "BSD-3-Clause", 1,
            )

    # 10. wheat_wages (time_series, vega-datasets)
    whp = raw_vg / "wheat.json"
    if whp.is_file():
        data = json.loads(whp.read_text(encoding="utf-8"))
        vals = [float(r["wheat"]) for r in data if r.get("wheat") is not None]
        if len(vals) >= 40:
            y_arr = np.array(vals, dtype=np.float32)
            X_arr = np.linspace(0.0, 1.0, len(y_arr), dtype=np.float32)[:, None]
            _register_train(
                "wheat_price_history", "time_series",
                X_arr, y_arr, ["time_index"],
                "vega/vega-datasets", "vega/vega-datasets/wheat.json", "BSD-3-Clause", 1,
            )

    # 11. flights_monthly_seaborn (time_series, seaborn-data)
    flp = raw_sb / "flights.csv"
    if flp.is_file():
        with flp.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        vals = [float(r["passengers"]) for r in rows if r.get("passengers")]
        if len(vals) >= 60:
            y_arr = np.array(vals, dtype=np.float32)
            X_arr = np.linspace(0.0, 1.0, len(y_arr), dtype=np.float32)[:, None]
            _register_train(
                "flights_passengers_ts", "time_series",
                X_arr, y_arr, ["time_index"],
                "mwaskom/seaborn-data", "mwaskom/seaborn-data/flights.csv", "BSD-3-Clause", 1,
            )

    manifest["num_datasets"] = len(manifest["datasets"])
    manifest["num_train"] = sum(1 for e in manifest["datasets"] if e["split"] == "train")
    manifest["num_eval"] = sum(1 for e in manifest["datasets"] if e["split"] == "eval")
    tr_names = {e["name"] for e in manifest["datasets"] if e["split"] == "train"}
    ev_names = {e["name"] for e in manifest["datasets"] if e["split"] == "eval"}
    assert not (tr_names & ev_names), f"ML dataset leakage: {tr_names & ev_names}"
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ml_manifest] total={manifest['num_datasets']} (train={manifest['num_train']}, eval={manifest['num_eval']}), added={added}")
    return manifest


# ---------------------------------------------------------------------------
# 4. Expand Real Track A SPD/QP + Graph Laplacian Corpus (`linalg_qp_real.json`)
# ---------------------------------------------------------------------------

def _solve_box_qp_exact_f64(
    Q: np.ndarray,
    c: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_iters: int = 12000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, float]:
    eigvals = np.linalg.eigvalsh(Q)
    L = float(max(eigvals[-1], 1e-6))
    step = 1.0 / L
    x = np.clip(np.zeros_like(c), lower, upper)
    y = x.copy()
    t = 1.0
    for _ in range(max_iters):
        grad = Q @ y + c
        x_next = np.clip(y - step * grad, lower, upper)
        if float(np.dot(y - x_next, x_next - x)) > 0.0:
            t = 1.0
            y = x_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * (x_next - x)
            t = t_next
        x = x_next
        g_cur = Q @ x + c
        kkt = float(np.linalg.norm(x - np.clip(x - step * g_cur, lower, upper)))
        if kkt < tol:
            return x, kkt
    g_cur = Q @ x + c
    kkt = float(np.linalg.norm(x - np.clip(x - step * g_cur, lower, upper)))
    return x, kkt


def broaden_track_a_corpus(ml_manifest: dict[str, Any], target_train: int = 420) -> dict[str, Any]:
    path = REAL_DATA_DIR / "linalg_qp_real.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    eval_probs = [p for p in payload["problems"] if p["split"] == "eval"]
    # Keep original 120 train problems cleanly (deduplicated by task_id if re-run)
    orig_train = [p for p in payload["problems"] if p["split"] == "train" and "-w27e-" not in p["task_id"]]
    eval_sources = {p["source_dataset"] for p in eval_probs}

    # Load ALL train ML datasets with >= 4 features (strictly zero eval overlap!)
    train_tables: list[dict[str, Any]] = []
    for entry in ml_manifest["datasets"]:
        if entry["split"] != "train" or entry["name"] in eval_sources:
            continue
        npz = REAL_DATA_DIR / entry["npz_relpath"]
        if not npz.is_file():
            continue
        with np.load(npz) as d:
            X = d["X"].astype(np.float64)
            y = d["y"].astype(np.float64) if "y" in d else None
        if X.ndim == 2 and X.shape[0] >= 48 and X.shape[1] >= 4:
            train_tables.append({
                "name": str(entry["name"]),
                "X": X,
                "y": y,
                "fnames": list(entry.get("feature_names") or [f"f{i}" for i in range(X.shape[1])]),
                "repo": str(entry.get("source_repo", "")),
                "lic": str(entry.get("license", "")),
            })

    rng = np.random.default_rng(2703)
    target_dims = (4, 6, 8, 12, 16)
    needed_extra = max(0, target_train - len(orig_train))
    extra_train: list[dict[str, Any]] = []

    families = (
        "real_ridge_normal",
        "real_covariance_system",
        "real_graph_laplacian_spd",
        "real_constrained_ridge_qp",
        "real_markowitz_portfolio_qp",
    )

    for k in range(needed_extra):
        dim = target_dims[k % len(target_dims)]
        fam = families[k % len(families)]
        # Graph Laplacian can use ANY train table with >= dim rows (constructs dim x dim kNN similarity Laplacian!)
        if fam == "real_graph_laplacian_spd":
            src = train_tables[k % len(train_tables)]
            X_full = src["X"]
            row_sel = rng.choice(len(X_full), size=dim, replace=False)
            Xs = X_full[row_sel]
            sd = np.where(Xs.std(axis=0, keepdims=True) < 1e-6, 1.0, Xs.std(axis=0, keepdims=True))
            Xs = (Xs - Xs.mean(axis=0, keepdims=True)) / sd
            # Gaussian RBF similarity matrix W -> normalized graph Laplacian L = I - D^-1/2 W D^-1/2 + lam*I
            diff = Xs[:, None, :] - Xs[None, :, :]
            d2 = np.sum(diff ** 2, axis=-1) / max(1.0, float(Xs.shape[1]))
            sigma2 = float(max(np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0, 0.2))
            W = np.exp(-d2 / (2.0 * sigma2))
            np.fill_diagonal(W, 0.0)
            deg = np.sum(W, axis=1)
            inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-4))
            L_norm = np.eye(dim) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
            lam = float(rng.uniform(0.20, 0.65))
            A_mat = 0.5 * (L_norm + L_norm.T) + lam * np.eye(dim)
            # Signal vector from first standardized feature + mild real target projection
            b_vec = Xs[:, 0] * float(rng.uniform(0.6, 1.4))
            if float(np.linalg.norm(b_vec)) < 0.2:
                b_vec = rng.uniform(-1.2, 1.2, size=dim)
            x_star = np.linalg.solve(A_mat, b_vec)
            lower, upper, kind, kkt = None, None, "linear_system", 0.0
            fnames_sub = [f"node_{i}" for i in range(dim)]
            n_obs = dim
        else:
            eligible = [s for s in train_tables if s["X"].shape[1] >= dim]
            src = eligible[k % len(eligible)]
            X_full = src["X"]
            d_full = X_full.shape[1]
            # Sample random feature subset + random observation subsample for high diversity
            cols = sorted(rng.choice(d_full, size=dim, replace=False).tolist())
            n_sub = min(len(X_full), int(rng.integers(48, min(len(X_full), 300) + 1)))
            rows_sel = rng.choice(len(X_full), size=n_sub, replace=False)
            X_sub = X_full[rows_sel][:, cols]
            sd = np.where(X_sub.std(axis=0, keepdims=True) < 1e-6, 1.0, X_sub.std(axis=0, keepdims=True))
            Xn = (X_sub - X_sub.mean(axis=0, keepdims=True)) / sd
            fnames_sub = [src["fnames"][c] for c in cols]
            n_obs = n_sub

            if src["y"] is not None and float(np.std(src["y"][rows_sel])) > 1e-6:
                yv = src["y"][rows_sel]
                yn = (yv - yv.mean()) / max(float(yv.std()), 1e-6)
            else:
                other = [c for c in range(d_full) if c not in cols]
                tc = other[k % len(other)] if other else cols[0]
                yv = X_full[rows_sel, tc]
                yn = (yv - yv.mean()) / max(float(yv.std()), 1e-6)

            Sigma = (Xn.T @ Xn) / max(len(Xn), 1)
            Sigma = 0.5 * (Sigma + Sigma.T)
            if fam == "real_ridge_normal":
                lam = float(rng.uniform(0.15, 0.90))
                A_mat = Sigma + lam * np.eye(dim)
                b_vec = ((Xn.T @ yn) / max(len(Xn), 1)) * float(rng.uniform(1.0, 2.2))
                x_star = np.linalg.solve(A_mat, b_vec)
                lower, upper, kind, kkt = None, None, "linear_system", 0.0
            elif fam == "real_covariance_system":
                lam = float(rng.uniform(0.15, 0.60))
                A_mat = Sigma + lam * np.eye(dim)
                x_true = rng.uniform(-1.5, 1.5, size=dim)
                b_vec = A_mat @ x_true
                x_star = np.linalg.solve(A_mat, b_vec)
                lower, upper, kind, kkt = None, None, "linear_system", 0.0
            elif fam == "real_constrained_ridge_qp":
                lam = float(rng.uniform(0.18, 0.80))
                Q = Sigma + lam * np.eye(dim)
                c = -((Xn.T @ yn) / max(len(Xn), 1)) * float(rng.uniform(1.2, 2.5))
                half = rng.uniform(0.45, 1.25, size=dim)
                lower, upper = -half, half
                x_star, kkt = _solve_box_qp_exact_f64(Q, c, lower, upper)
                A_mat, b_vec, kind = Q, c, "box_qp"
            else:  # real_markowitz_portfolio_qp
                lam = float(rng.uniform(0.12, 0.45))
                Q = Sigma + lam * np.eye(dim)
                c = -((Xn.T @ yn) / max(len(Xn), 1)) * float(rng.uniform(1.2, 2.2)) - rng.uniform(0.1, 0.6, size=dim)
                lower = np.zeros(dim, dtype=np.float64)
                upper = rng.uniform(0.45, 1.35, size=dim)
                x_star, kkt = _solve_box_qp_exact_f64(Q, c, lower, upper)
                A_mat, b_vec, kind = Q, c, "box_qp"

        eigs = np.linalg.eigvalsh(A_mat)
        min_eig, max_eig = float(eigs[0]), float(eigs[-1])
        assert min_eig > 1e-4 and np.all(np.isfinite(A_mat)) and np.all(np.isfinite(x_star))
        rel_res = (
            float(np.linalg.norm(A_mat @ x_star - b_vec) / max(np.linalg.norm(b_vec), 1e-12))
            if kind == "linear_system"
            else 0.0
        )
        assert rel_res < 1e-8 and kkt < 1e-8
        extra_train.append({
            "task_id": f"tracka-real-train-w27e-n{dim:02d}-{k:03d}-{src['name']}",
            "split": "train",
            "kind": kind,
            "family": fam,
            "dim": int(dim),
            "source_dataset": src["name"],
            "source_variant": src["name"],
            "source_repo": src["repo"],
            "license": src["lic"],
            "feature_names": fnames_sub,
            "num_observations": int(n_obs),
            "A": np.round(A_mat, 7).tolist(),
            "b": np.round(b_vec, 7).tolist(),
            "x_star": np.round(x_star, 7).tolist(),
            "lower": None if lower is None else np.round(lower, 7).tolist(),
            "upper": None if upper is None else np.round(upper, 7).tolist(),
            "min_eig": min_eig,
            "max_eig": max_eig,
            "cond_number": float(max_eig / min_eig),
            "sym_err": float(np.max(np.abs(A_mat - A_mat.T))),
            "kkt_residual": kkt if kind == "box_qp" else None,
            "rel_residual": rel_res if kind == "linear_system" else None,
        })

    all_probs = orig_train + extra_train + eval_probs
    tr_sources = {p["source_dataset"] for p in all_probs if p["split"] == "train"}
    ev_sources = {p["source_dataset"] for p in all_probs if p["split"] == "eval"}
    assert not (tr_sources & ev_sources), f"Track A dataset leakage: {tr_sources & ev_sources}"

    out = {
        "schema_version": "1.0",
        "dims": list(target_dims),
        "num_problems": len(all_probs),
        "num_train": sum(1 for p in all_probs if p["split"] == "train"),
        "num_eval": sum(1 for p in all_probs if p["split"] == "eval"),
        "train_sources": sorted(tr_sources),
        "eval_sources": sorted(ev_sources),
        "problems": all_probs,
    }
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[linalg_qp] total={out['num_problems']} (train={out['num_train']}, eval={out['num_eval']}), "
        f"train_sources={len(tr_sources)}, eval_sources={len(ev_sources)}, overlap=0"
    )
    return out


# ---------------------------------------------------------------------------
# 5. Expand Real Track B ODEBench Train Trajectories (`odebench_real.json`)
# ---------------------------------------------------------------------------

def _eval_ode_ast_np(node: ast.AST, x0: float, x1: float) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ode_ast_np(node.body, x0, x1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "x_0":
            return x0
        if node.id == "x_1":
            return x1
        if node.id == "pi":
            return math.pi
        raise ValueError(node.id)
    if isinstance(node, ast.UnaryOp):
        v = _eval_ode_ast_np(node.operand, x0, x1)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a = _eval_ode_ast_np(node.left, x0, x1)
        b = _eval_ode_ast_np(node.right, x0, x1)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / (b if abs(b) > 1e-9 else (1e-9 if b >= 0 else -1e-9))
        if isinstance(node.op, ast.Pow):
            return a ** b
        raise ValueError(type(node.op))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        arg = _eval_ode_ast_np(node.args[0], x0, x1)
        fn = node.func.id
        if fn == "sin":
            return math.sin(arg)
        if fn == "cos":
            return math.cos(arg)
        if fn == "tan":
            return math.tan(arg)
        if fn == "cot":
            s = math.sin(arg)
            return math.cos(arg) / (s if abs(s) > 1e-9 else 1e-9)
        if fn == "sinh":
            return math.sinh(max(-15.0, min(15.0, arg)))
        if fn == "cosh":
            return math.cosh(max(-15.0, min(15.0, arg)))
        if fn == "exp":
            return math.exp(max(-15.0, min(15.0, arg)))
        if fn == "tanh":
            return math.tanh(arg)
        if fn == "log":
            return math.log(max(1e-9, arg))
        if fn == "sqrt":
            return math.sqrt(max(0.0, arg))
        if fn in ("abs", "Abs"):
            return abs(arg)
        raise ValueError(fn)
    raise ValueError(type(node))


def _cheb_basis(tau: np.ndarray, num_modes: int = 8) -> np.ndarray:
    T = np.zeros((len(tau), num_modes), dtype=np.float64)
    T[:, 0] = 1.0
    if num_modes > 1:
        T[:, 1] = tau
    for k in range(2, num_modes):
        T[:, k] = 2.0 * tau * T[:, k - 1] - T[:, k - 2]
    return T


def broaden_odebench_corpus(target_train: int = 400) -> dict[str, Any]:
    path = REAL_DATA_DIR / "odebench_real.json"
    existing = json.loads(path.read_text(encoding="utf-8"))
    eval_ids = set(int(x) for x in existing["eval_system_ids"])
    eval_trajs = [r for r in existing["trajectories"] if r["split"] == "eval"]
    orig_train = [r for r in existing["trajectories"] if r["split"] == "train" and "-w27e-" not in r["task_id"]]

    strogatz_path = REAL_DATA_DIR / "raw_repos" / "sdascoli-odeformer" / "odeformer" / "odebench" / "strogatz_extended.json"
    raw = json.loads(strogatz_path.read_text(encoding="utf-8"))
    train_d2 = [x for x in raw if int(x["dim"]) == 2 and int(x["id"]) not in eval_ids]

    tau_colloc = -np.cos(np.linspace(0.0, math.pi, 33))
    T_mat = _cheb_basis(tau_colloc, 8)
    pinv_T = np.linalg.pinv(T_mat)

    extra_train: list[dict[str, Any]] = []
    # Strategy A: Autonomous time-shifted windows directly from the exact ODEBench 512-pt solution
    windows = [
        (0.0, 2.0), (0.0, 4.5), (0.0, 6.5), (0.0, 8.0),
        (1.0, 2.5), (1.0, 4.0), (1.0, 6.0), (1.0, 8.0),
        (2.0, 3.0), (2.0, 5.0), (2.0, 7.0),
        (3.5, 3.0), (3.5, 5.5),
        (5.0, 2.5), (5.0, 4.5),
    ]
    for eq in train_d2:
        eid = int(eq["id"])
        sol = eq["solutions"][0][0]
        t_full = np.array(sol["t"], dtype=np.float64)
        y_full = np.array(sol["y"], dtype=np.float64)
        for w_idx, (t_start, t_end) in enumerate(windows):
            if t_start + t_end > float(t_full[-1]) + 1e-6:
                continue
            t_grid_local = 0.5 * t_end * (tau_colloc + 1.0)
            t_query = t_start + t_grid_local
            u0 = np.interp(t_query, t_full, y_full[0])
            u1 = np.interp(t_query, t_full, y_full[1])
            u_colloc = np.stack([u0, u1], axis=1)
            if not np.all(np.isfinite(u_colloc)) or float(np.max(np.abs(u_colloc))) > 9.5:
                continue
            cheb_true = (pinv_T @ u_colloc).T
            recon = T_mat @ cheb_true.T
            recon_rmse = float(np.sqrt(np.mean((recon - u_colloc) ** 2)))
            scale = max(float(np.std(u_colloc)), 1.0)
            if recon_rmse / scale > 0.12:
                continue
            extra_train.append({
                "task_id": f"trackb-odebench-train-w27e-id{eid:02d}-win{w_idx:02d}-T{t_end:g}",
                "split": "train",
                "odebench_id": eid,
                "ic_index": 10 + w_idx,
                "t_end": float(t_end),
                "eq_raw": eq["eq"],
                "eq_substituted": eq["substituted"][0],
                "eq_description": eq["eq_description"],
                "var_description": eq["var_description"],
                "source": eq["source"],
                "u0": [float(u_colloc[0, 0]), float(u_colloc[0, 1])],
                "t_grid": np.round(t_grid_local, 7).tolist(),
                "tau_grid": np.round(tau_colloc, 7).tolist(),
                "u_true": np.round(u_colloc, 7).tolist(),
                "cheb_true": np.round(cheb_true, 7).tolist(),
                "cheb_recon_rmse": recon_rmse,
            })

    # Strategy B: Exact DOP853 integration from ODEBench secondary/perturbed ICs!
    rng = np.random.default_rng(2704)
    for eq in train_d2:
        eid = int(eq["id"])
        eq_sub = eq["substituted"][0]
        ast0 = ast.parse(str(eq_sub[0]), mode="eval")
        ast1 = ast.parse(str(eq_sub[1]), mode="eval")

        def _rhs(_t: float, y: np.ndarray) -> list[float]:
            return [_eval_ode_ast_np(ast0, float(y[0]), float(y[1])), _eval_ode_ast_np(ast1, float(y[0]), float(y[1]))]

        inits = list(eq.get("init") or [])
        cand_ics: list[list[float]] = []
        if len(inits) >= 2:
            cand_ics.append([float(inits[1][0]), float(inits[1][1])])
        base_ic = [float(inits[0][0]), float(inits[0][1])]
        for mult in [(0.82, 1.18), (1.18, 0.85), (0.72, 0.78), (1.25, 1.15)]:
            cand_ics.append([base_ic[0] * mult[0] + float(rng.uniform(-0.08, 0.08)), base_ic[1] * mult[1] + float(rng.uniform(-0.08, 0.08))])

        for ic_k, ic in enumerate(cand_ics):
            for t_end in (2.5, 5.0):
                t_grid = 0.5 * t_end * (tau_colloc + 1.0)
                try:
                    sol = solve_ivp(_rhs, (0.0, t_end), ic, method="DOP853", t_eval=t_grid, rtol=1e-8, atol=1e-10)
                    if not sol.success or sol.y.shape != (2, 33):
                        continue
                    u_colloc = sol.y.T
                    if not np.all(np.isfinite(u_colloc)) or float(np.max(np.abs(u_colloc))) > 9.5:
                        continue
                    cheb_true = (pinv_T @ u_colloc).T
                    recon = T_mat @ cheb_true.T
                    recon_rmse = float(np.sqrt(np.mean((recon - u_colloc) ** 2)))
                    scale = max(float(np.std(u_colloc)), 1.0)
                    if recon_rmse / scale > 0.10:
                        continue
                    extra_train.append({
                        "task_id": f"trackb-odebench-train-w27e-id{eid:02d}-ic{ic_k}-T{t_end:g}",
                        "split": "train",
                        "odebench_id": eid,
                        "ic_index": 100 + ic_k,
                        "t_end": float(t_end),
                        "eq_raw": eq["eq"],
                        "eq_substituted": eq_sub,
                        "eq_description": eq["eq_description"],
                        "var_description": eq["var_description"],
                        "source": eq["source"],
                        "u0": [float(ic[0]), float(ic[1])],
                        "t_grid": np.round(t_grid, 7).tolist(),
                        "tau_grid": np.round(tau_colloc, 7).tolist(),
                        "u_true": np.round(u_colloc, 7).tolist(),
                        "cheb_true": np.round(cheb_true, 7).tolist(),
                        "cheb_recon_rmse": recon_rmse,
                    })
                except Exception:
                    continue

    # Stratify extra_train across all 20 train ODEBench systems up to target_train
    by_sys: dict[int, list[dict[str, Any]]] = {}
    for r in extra_train:
        by_sys.setdefault(int(r["odebench_id"]), []).append(r)
    strat: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_sys.values()), default=0)
    for k in range(max_len):
        for sid in sorted(by_sys.keys()):
            if k < len(by_sys[sid]):
                strat.append(by_sys[sid][k])
    need_extra = max(0, target_train - len(orig_train))
    all_trajs = orig_train + strat[:need_extra] + eval_trajs

    tr_ids = {int(r["odebench_id"]) for r in all_trajs if r["split"] == "train"}
    ev_ids = {int(r["odebench_id"]) for r in all_trajs if r["split"] == "eval"}
    assert not (tr_ids & ev_ids), f"ODEBench ID leakage: {tr_ids & ev_ids}"

    out = {
        **existing,
        "num_trajectories": len(all_trajs),
        "num_train_trajectories": sum(1 for r in all_trajs if r["split"] == "train"),
        "num_eval_trajectories": sum(1 for r in all_trajs if r["split"] == "eval"),
        "trajectories": all_trajs,
    }
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[odebench] total={len(all_trajs)} (train={out['num_train_trajectories']}, eval={out['num_eval_trajectories']}), "
        f"train_sys={len(tr_ids)}, eval_sys={len(ev_ids)}, overlap=0"
    )
    return out


def main() -> None:
    build_oss_images_manifest()
    build_meshes_3d_manifest()
    ml = broaden_ml_manifest()
    broaden_track_a_corpus(ml, target_train=420)
    broaden_odebench_corpus(target_train=400)


if __name__ == "__main__":
    main()
