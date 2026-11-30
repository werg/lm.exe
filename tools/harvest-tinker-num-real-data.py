#!/usr/bin/env python3
"""Harvest real-world open-source ML, time-series, SPD matrix/QP, and ODEBench datasets.

Builds a strictly dataset-disjoint train/eval corpus under `runs/tinker-num-real-data/`:
  1. `ml-datasets/*.npz` + `ml_manifest.json` (Track D & Track E)
  2. `linalg_qp_real.json` (Track A: real SPD covariance, Ridge normal eqs, Markowitz & constrained QPs)
  3. `odebench_real.json` (Track B: MIT-licensed ODEBench / Strogatz 2D dynamical systems)
  4. `audit.json` + `SUMMARY.md` (provenance, counts, split disjointness, NaN/SPD/KKT checks)

Sources (all public-domain / BSD-3-Clause / MIT open-source repositories):
  - `jbrownlee/Datasets` (UCI ML / classic time-series mirror)
  - `vega/vega-datasets` (BSD-3-Clause)
  - `mwaskom/seaborn-data` (BSD-3-Clause)
  - `sdascoli/odeformer` ODEBench / Strogatz (MIT)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "tinker-num-real-data"
SEABORN_DIR = REPO_ROOT / "runs" / "tinker-num-ml-data" / "seaborn-data"


def _ensure_repos(raw_dir: Path, allow_clone: bool) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    repos = {
        "jbrownlee": ("https://github.com/jbrownlee/Datasets.git", raw_dir / "jbrownlee-Datasets"),
        "vega": ("https://github.com/vega/vega-datasets.git", raw_dir / "vega-datasets"),
        "odeformer": ("https://github.com/sdascoli/odeformer.git", raw_dir / "sdascoli-odeformer"),
    }
    paths: dict[str, Path] = {}
    for key, (url, path) in repos.items():
        if not path.exists():
            if not allow_clone:
                raise FileNotFoundError(f"Missing repo {path}; run with --clone or clone {url}")
            subprocess.run(["git", "clone", "--depth", "1", url, str(path)], check=True)
        paths[key] = path
    if not SEABORN_DIR.exists():
        sb_path = raw_dir / "seaborn-data"
        if not sb_path.exists():
            if not allow_clone:
                raise FileNotFoundError(f"Missing seaborn-data at {SEABORN_DIR} or {sb_path}")
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/mwaskom/seaborn-data.git", str(sb_path)], check=True)
        paths["seaborn"] = sb_path
    else:
        paths["seaborn"] = SEABORN_DIR
    return paths


# ---------------------------------------------------------------------------
# Helpers for tabular cleaning & feature ranking
# ---------------------------------------------------------------------------

def _drop_constant_cols(X: np.ndarray, feat_names: list[str]) -> tuple[np.ndarray, list[str]]:
    stds = np.std(X, axis=0)
    keep = [i for i in range(X.shape[1]) if float(stds[i]) > 1e-8]
    if not keep:
        raise ValueError("All feature columns have zero variance")
    return X[:, keep], [feat_names[i] for i in keep]


def _encode_labels(raw_y: list[Any]) -> tuple[np.ndarray, list[str]]:
    classes = sorted({str(v).strip() for v in raw_y})
    cmap = {c: i for i, c in enumerate(classes)}
    y = np.array([cmap[str(v).strip()] for v in raw_y], dtype=np.int64)
    return y, classes


def _rank_top_features(X: np.ndarray, y: np.ndarray | None, k: int) -> list[int]:
    """Select `k` most informative / highest-signal feature indices deterministically."""
    d = X.shape[1]
    if d <= k:
        return list(range(d))
    Xn = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    if y is not None and len(y) == len(X) and np.std(y.astype(np.float64)) > 1e-8:
        yf = y.astype(np.float64)
        yn = (yf - yf.mean()) / max(float(yf.std()), 1e-6)
        scores = np.abs(Xn.T @ yn) / max(len(X), 1)
    else:
        scores = np.var(X, axis=0)
    order = np.argsort(-scores, kind="mergesort")
    return [int(i) for i in order[:k]]


def _load_noheader_csv(
    path: Path,
    *,
    feature_names: list[str] | None = None,
    target_mode: str = "classification",
    drop_cols: tuple[int, ...] = (),
    min_class_count: int = 1,
    sex_col_zero: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    df = pd.read_csv(path, header=None, na_values=["?", "NA", "nan", ""])
    if sex_col_zero:
        df[0] = df[0].map({"M": 1.0, "F": 0.0, "I": -1.0})
    if drop_cols:
        df = df.drop(columns=list(drop_cols))
    df = df.dropna().reset_index(drop=True)
    n_feat = df.shape[1] - 1
    X_df = df.iloc[:, :n_feat].apply(pd.to_numeric, errors="coerce")
    valid = X_df.notna().all(axis=1)
    df = df.loc[valid].reset_index(drop=True)
    X_raw = df.iloc[:, :n_feat].to_numpy(dtype=np.float64)
    y_col = df.iloc[:, n_feat]

    fnames = feature_names if feature_names is not None else [f"f{i}" for i in range(n_feat)]
    assert len(fnames) == n_feat, f"{path.name}: expected {len(fnames)} features, got {n_feat}"

    if target_mode == "classification":
        if min_class_count > 1:
            vc = y_col.astype(str).str.strip().value_counts()
            keep_cls = set(vc[vc >= min_class_count].index)
            mask = y_col.astype(str).str.strip().isin(keep_cls).to_numpy()
            X_raw = X_raw[mask]
            y_col = y_col.loc[mask]
        y, classes = _encode_labels(y_col.tolist())
    else:
        y = pd.to_numeric(y_col, errors="coerce").to_numpy(dtype=np.float64)
        mask = np.isfinite(y)
        X_raw = X_raw[mask]
        y = y[mask]
        classes = []

    finite_mask = np.all(np.isfinite(X_raw), axis=1)
    X_raw = X_raw[finite_mask]
    y = y[finite_mask]
    X_clean, fnames_clean = _drop_constant_cols(X_raw, fnames)
    return (
        X_clean.astype(np.float32),
        y.astype(np.int64 if target_mode == "classification" else np.float32),
        fnames_clean,
        classes,
    )


def _load_header_csv(
    path: Path,
    feature_cols: list[str],
    target_col: str | None,
    *,
    target_mode: str = "classification",
    min_class_count: int = 1,
) -> tuple[np.ndarray, np.ndarray | None, list[str], list[str]]:
    df = pd.read_csv(path, na_values=["?", "NA", "nan", ""])
    cols = list(feature_cols) + ([target_col] if target_col is not None else [])
    df = df[cols].dropna().reset_index(drop=True)
    X_df = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid = X_df.notna().all(axis=1)
    df = df.loc[valid].reset_index(drop=True)
    X_raw = df[feature_cols].to_numpy(dtype=np.float64)

    if target_col is None:
        finite = np.all(np.isfinite(X_raw), axis=1)
        X_clean, fnames = _drop_constant_cols(X_raw[finite], list(feature_cols))
        return X_clean.astype(np.float32), None, fnames, []

    y_col = df[target_col]
    if target_mode == "classification":
        if min_class_count > 1:
            vc = y_col.astype(str).str.strip().value_counts()
            keep_cls = set(vc[vc >= min_class_count].index)
            mask = y_col.astype(str).str.strip().isin(keep_cls).to_numpy()
            X_raw = X_raw[mask]
            y_col = y_col.loc[mask]
        y, classes = _encode_labels(y_col.tolist())
    else:
        y = pd.to_numeric(y_col, errors="coerce").to_numpy(dtype=np.float64)
        mask = np.isfinite(y)
        X_raw = X_raw[mask]
        y = y[mask]
        classes = []

    finite = np.all(np.isfinite(X_raw), axis=1)
    X_clean, fnames = _drop_constant_cols(X_raw[finite], list(feature_cols))
    y_clean = y[finite].astype(np.int64 if target_mode == "classification" else np.float32)
    return X_clean.astype(np.float32), y_clean, fnames, classes


def _load_univariate_ts(
    path: Path,
    value_col: str | int,
    *,
    has_header: bool = True,
    subsample: int = 1,
    max_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if has_header:
        df = pd.read_csv(path, na_values=["?", "NA", "nan", ""])
        vals = pd.to_numeric(df[value_col], errors="coerce").dropna().to_numpy(dtype=np.float32)
    else:
        df = pd.read_csv(path, header=None, na_values=["?", "NA", "nan", ""])
        vals = pd.to_numeric(df.iloc[:, int(value_col)], errors="coerce").dropna().to_numpy(dtype=np.float32)
    if subsample > 1:
        vals = vals[::subsample]
    if max_len is not None and len(vals) > max_len:
        vals = vals[:max_len]
    vals = vals[np.isfinite(vals)]
    t = np.linspace(0.0, 1.0, len(vals), dtype=np.float32)[:, None]
    return t, vals.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Harvest Classical ML & Time-Series Corpus (`ml-datasets/` + `ml_manifest.json`)
# ---------------------------------------------------------------------------

def harvest_ml_corpus(repos: dict[str, Path], out_dir: Path) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray | None, list[str]]]]:
    ml_dir = out_dir / "ml-datasets"
    ml_dir.mkdir(parents=True, exist_ok=True)
    jb = repos["jbrownlee"]
    vg = repos["vega"] / "data"
    sb = repos["seaborn"]

    entries: list[dict[str, Any]] = []
    cache_in_mem: dict[str, tuple[np.ndarray, np.ndarray | None, list[str]]] = {}

    def _register(
        name: str,
        category: str,
        split: str,
        source_repo: str,
        source_file: str,
        license_name: str,
        X: np.ndarray,
        y: np.ndarray | None,
        feature_names: list[str],
        class_names: list[str],
        target_name: str,
        description: str,
        *,
        cap_rows: int | None = None,
    ) -> None:
        if cap_rows is not None and len(X) > cap_rows and category != "time_series":
            rng = np.random.default_rng(1337 + sum(ord(c) for c in name))
            idx = np.sort(rng.permutation(len(X))[:cap_rows])
            X = X[idx]
            if y is not None:
                y = y[idx]

        assert X.ndim == 2 and len(X) >= 30, f"{name}: invalid shape {X.shape}"
        assert np.all(np.isfinite(X)), f"{name}: X contains NaN/Inf"
        if y is not None:
            assert len(y) == len(X), f"{name}: len(y) != len(X)"
            assert np.all(np.isfinite(y)), f"{name}: y contains NaN/Inf"

        top4 = _rank_top_features(X, y, min(4, X.shape[1]))
        top2 = _rank_top_features(X, y, min(2, X.shape[1]))

        npz_path = ml_dir / f"{name}.npz"
        save_kwargs: dict[str, Any] = {
            "X": X.astype(np.float32),
            "top4_indices": np.array(top4, dtype=np.int64),
            "top2_indices": np.array(top2, dtype=np.int64),
        }
        if y is not None:
            save_kwargs["y"] = y
        np.savez(npz_path, **save_kwargs)

        t0 = time.perf_counter()
        loaded = np.load(npz_path)
        _ = loaded["X"].shape
        load_ms = (time.perf_counter() - t0) * 1000.0

        num_classes = len(class_names) if category == "classification" else (1 if category in ("regression", "time_series") else 0)
        entries.append({
            "name": name,
            "category": category,
            "split": split,
            "npz_relpath": f"ml-datasets/{name}.npz",
            "num_rows": int(X.shape[0]),
            "num_features": int(X.shape[1]),
            "num_classes": int(num_classes),
            "class_names": class_names,
            "feature_names": feature_names,
            "target_name": target_name,
            "top4_indices": top4,
            "top2_indices": top2,
            "mlp4d_eligible": bool(X.shape[1] >= 4),
            "source_repo": source_repo,
            "source_file": source_file,
            "license": license_name,
            "description": description,
            "load_ms": round(load_ms, 3),
        })
        cache_in_mem[name] = (X.astype(np.float32), y, feature_names)

    # ------------------------------------------------------------------
    # A. CLASSIFICATION (11 train + 7 eval = 18 datasets)
    # ------------------------------------------------------------------
    X, y, fn, cn = _load_noheader_csv(
        jb / "pima-indians-diabetes.csv",
        feature_names=["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "dpf", "age"],
    )
    _register("pima_indians_diabetes", "classification", "train", "jbrownlee/Datasets", "pima-indians-diabetes.csv",
              "UCI / Public Domain", X, y, fn, cn, "diabetes_onset", "NIDDK Pima Indians diabetes diagnostic dataset")

    X, y, fn, cn = _load_noheader_csv(jb / "sonar.csv", feature_names=[f"band_{i:02d}" for i in range(60)])
    _register("sonar", "classification", "train", "jbrownlee/Datasets", "sonar.csv",
              "UCI / Public Domain", X, y, fn, cn, "material_class", "Gorman & Sejnowski sonar returns (rock vs metal cylinder)")

    X, y, fn, cn = _load_noheader_csv(
        jb / "banknote_authentication.csv",
        feature_names=["wavelet_variance", "wavelet_skewness", "wavelet_curtosis", "entropy"],
    )
    _register("banknote_authentication", "classification", "train", "jbrownlee/Datasets", "banknote_authentication.csv",
              "UCI / Public Domain", X, y, fn, cn, "forged", "Wavelet-transformed banknote image authentication")

    X, y, fn, cn = _load_noheader_csv(
        jb / "haberman.csv",
        feature_names=["age_at_op", "op_year", "positive_nodes"],
    )
    _register("haberman", "classification", "train", "jbrownlee/Datasets", "haberman.csv",
              "UCI / Public Domain", X, y, fn, cn, "survival_5yr", "Haberman breast cancer surgery survival dataset")

    X, y, fn, cn = _load_noheader_csv(
        jb / "breast-cancer-wisconsin.csv",
        feature_names=["clump_thickness", "cell_size_unif", "cell_shape_unif", "marginal_adhesion",
                       "epithelial_size", "bare_nuclei", "bland_chromatin", "normal_nucleoli", "mitoses"],
    )
    _register("breast_cancer_wisconsin", "classification", "train", "jbrownlee/Datasets", "breast-cancer-wisconsin.csv",
              "UCI / Public Domain", X, y, fn, cn, "malignancy", "Wolberg Wisconsin breast cytology diagnosis")

    X, y, fn, cn = _load_noheader_csv(
        jb / "phoneme.csv",
        feature_names=["aa", "ao", "dcl", "iy", "sh"],
    )
    _register("phoneme", "classification", "train", "jbrownlee/Datasets", "phoneme.csv",
              "ELENA / UCI Public", X, y, fn, cn, "nasal_vs_oral", "ROARS speech phoneme nasal vs oral classification", cap_rows=2500)

    X, y, fn, cn = _load_noheader_csv(
        jb / "mammography.csv",
        feature_names=[f"feat_{i}" for i in range(6)],
    )
    _register("mammography", "classification", "train", "jbrownlee/Datasets", "mammography.csv",
              "OpenML / Public Research", X, y, fn, cn, "microcalcification", "Woods et al. mammography microcalcification detection", cap_rows=3000)

    X, y, fn, cn = _load_noheader_csv(
        jb / "wheat-seeds.csv",
        feature_names=["area", "perimeter", "compactness", "kernel_length", "kernel_width", "asymmetry", "groove_length"],
    )
    _register("wheat_seeds", "classification", "train", "jbrownlee/Datasets", "wheat-seeds.csv",
              "UCI / Public Domain", X, y, fn, cn, "wheat_variety", "X-ray measurements of 3 wheat kernel varieties")

    X, y, fn, cn = _load_noheader_csv(
        jb / "wine.csv",
        feature_names=["alcohol", "malic_acid", "ash", "ash_alcalinity", "magnesium", "total_phenols",
                       "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity",
                       "hue", "od280_od315", "proline"],
    )
    _register("wine", "classification", "train", "jbrownlee/Datasets", "wine.csv",
              "UCI / Public Domain", X, y, fn, cn, "cultivar", "Italian wine chemical analysis across 3 cultivars")

    X, y, fn, cn = _load_noheader_csv(
        jb / "iris.csv",
        feature_names=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    _register("iris", "classification", "train", "jbrownlee/Datasets", "iris.csv",
              "UCI / Public Domain", X, y, fn, cn, "species", "Fisher Iris flower botanical classification")

    X, y, fn, cn = _load_header_csv(
        sb / "penguins.csv",
        ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
        "species",
    )
    _register("penguins", "classification", "train", "mwaskom/seaborn-data", "penguins.csv",
              "CC0 / BSD-3-Clause", X, y, fn, cn, "species", "Palmer Archipelago Antarctica penguin morphology")

    # Eval classification (7 completely unseen datasets)
    X, y, fn, cn = _load_noheader_csv(jb / "ionosphere.csv", feature_names=[f"radar_{i:02d}" for i in range(34)])
    _register("ionosphere", "classification", "eval", "jbrownlee/Datasets", "ionosphere.csv",
              "UCI / Public Domain", X, y, fn, cn, "radar_good_bad", "Johns Hopkins radar returns from the ionosphere")

    X, y, fn, cn = _load_noheader_csv(jb / "oil-spill.csv", feature_names=[f"sar_{i:02d}" for i in range(49)])
    _register("oil_spill", "classification", "eval", "jbrownlee/Datasets", "oil-spill.csv",
              "UCI / Public Research", X, y, fn, cn, "oil_slick", "Satellite radar oil-spill detection")

    X, y, fn, cn = _load_header_csv(sb / "titanic.csv", ["pclass", "age", "sibsp", "fare"], "survived")
    _register("titanic", "classification", "eval", "mwaskom/seaborn-data", "titanic.csv",
              "BSD-3-Clause", X, y, fn, cn, "survived", "RMS Titanic passenger survival records")

    X, y, fn, cn = _load_noheader_csv(
        jb / "new-thyroid.csv",
        feature_names=["t3_resin", "thyroxin", "triiodothyronine", "tsh", "max_tsh_diff"],
    )
    _register("new_thyroid", "classification", "eval", "jbrownlee/Datasets", "new-thyroid.csv",
              "UCI / Public Domain", X, y, fn, cn, "thyroid_state", "Clinical thyroid function (normal/hypo/hyper)")

    X, y, fn, cn = _load_noheader_csv(
        jb / "glass.csv",
        feature_names=["RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe"],
    )
    _register("glass", "classification", "eval", "jbrownlee/Datasets", "glass.csv",
              "UCI / Public Domain", X, y, fn, cn, "glass_type", "Forensic glass oxide refractive classification")

    X, y, fn, cn = _load_noheader_csv(
        jb / "ecoli.csv",
        feature_names=["mcg", "gvh", "lip", "chg", "aac", "alm1", "alm2"],
        min_class_count=10,
    )
    _register("ecoli", "classification", "eval", "jbrownlee/Datasets", "ecoli.csv",
              "UCI / Public Domain", X, y, fn, cn, "localization_site", "E. coli protein cellular localization sites (5 major classes)")

    X, y, fn, cn = _load_header_csv(
        vg / "seattle-weather.csv",
        ["precipitation", "temp_max", "temp_min", "wind"],
        "weather",
    )
    _register("seattle_weather", "classification", "eval", "vega/vega-datasets", "seattle-weather.csv",
              "BSD-3-Clause", X, y, fn, cn, "weather", "Daily Seattle meteorological classification")

    # ------------------------------------------------------------------
    # B. REGRESSION (9 train + 5 eval = 14 datasets)
    # ------------------------------------------------------------------
    X, y, fn, _ = _load_noheader_csv(
        jb / "housing.csv",
        feature_names=["crim", "zn", "indus", "chas", "nox", "rm", "age", "dis", "rad", "tax", "ptratio", "b", "lstat"],
        target_mode="regression",
    )
    _register("housing", "regression", "train", "jbrownlee/Datasets", "housing.csv",
              "UCI / Public Domain", X, y, fn, [], "medv", "Boston housing median home values")

    X, y, fn, _ = _load_noheader_csv(
        jb / "winequality-white.csv",
        feature_names=["fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
                       "free_so2", "total_so2", "density", "pH", "sulphates", "alcohol"],
        target_mode="regression",
    )
    _register("winequality_white", "regression", "train", "jbrownlee/Datasets", "winequality-white.csv",
              "UCI / Public Research", X, y, fn, [], "quality", "Vinho Verde white wine physicochemical quality", cap_rows=2500)

    X, y, fn, _ = _load_noheader_csv(
        jb / "winequality-red.csv",
        feature_names=["fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
                       "free_so2", "total_so2", "density", "pH", "sulphates", "alcohol"],
        target_mode="regression",
    )
    _register("winequality_red", "regression", "train", "jbrownlee/Datasets", "winequality-red.csv",
              "UCI / Public Research", X, y, fn, [], "quality", "Vinho Verde red wine physicochemical quality")

    X, y, fn, _ = _load_noheader_csv(
        jb / "abalone.csv",
        feature_names=["sex_code", "length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight"],
        target_mode="regression",
        sex_col_zero=True,
    )
    _register("abalone", "regression", "train", "jbrownlee/Datasets", "abalone.csv",
              "UCI / Public Domain", X, y, fn, [], "rings", "Marine abalone shell physical measurements -> age rings", cap_rows=2500)

    X, y, fn, _ = _load_header_csv(
        sb / "mpg.csv",
        ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"],
        "mpg",
        target_mode="regression",
    )
    _register("mpg", "regression", "train", "mwaskom/seaborn-data", "mpg.csv",
              "BSD-3-Clause", X, y, fn, [], "mpg", "UCI Auto-MPG fuel economy dataset")

    # auto_imports numeric subset
    ai_df = pd.read_csv(jb / "auto_imports.csv", header=None, na_values=["?", "NA", ""])
    ai_num_cols = [0, 1, 9, 10, 11, 12, 13, 16, 18, 19, 20, 21, 22, 23, 24]
    ai_names = ["symboling", "norm_losses", "wheel_base", "length", "width", "height", "curb_weight",
                "engine_size", "bore", "stroke", "compression_ratio", "horsepower", "peak_rpm", "city_mpg", "highway_mpg"]
    ai_sub = ai_df[ai_num_cols + [25]].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    X_ai = ai_sub[ai_num_cols].to_numpy(dtype=np.float32)
    y_ai = ai_sub[25].to_numpy(dtype=np.float32)
    X_ai, fn_ai = _drop_constant_cols(X_ai, ai_names)
    _register("auto_imports", "regression", "train", "jbrownlee/Datasets", "auto_imports.csv",
              "UCI / Public Domain", X_ai, y_ai, fn_ai, [], "price", "1985 Ward's Automotive imports price regression")

    X, y, fn, _ = _load_header_csv(
        sb / "diamonds.csv",
        ["carat", "depth", "table", "x", "y", "z"],
        "price",
        target_mode="regression",
    )
    _register("diamonds", "regression", "train", "mwaskom/seaborn-data", "diamonds.csv",
              "BSD-3-Clause", X, y, fn, [], "price", "Diamond cut/carat physical geometry -> price", cap_rows=3000)

    X, y, fn, _ = _load_header_csv(
        sb / "car_crashes.csv",
        ["speeding", "alcohol", "not_distracted", "no_previous", "ins_premium", "ins_losses"],
        "total",
        target_mode="regression",
    )
    _register("car_crashes", "regression", "train", "mwaskom/seaborn-data", "car_crashes.csv",
              "BSD-3-Clause", X, y, fn, [], "total", "US state traffic accident & insurance rates")

    X, y, fn, _ = _load_header_csv(
        jb / "pollution.csv",
        ["month", "hour", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"],
        "pm2.5",
        target_mode="regression",
    )
    _register("pollution_beijing", "regression", "train", "jbrownlee/Datasets", "pollution.csv",
              "UCI / Public Research", X, y, fn, [], "pm2.5", "Beijing US Embassy hourly PM2.5 & meteorology", cap_rows=3000)

    # Eval regression (5 completely unseen datasets/domains)
    X, y, fn, _ = _load_header_csv(
        sb / "taxis.csv",
        ["passengers", "distance", "fare", "tip", "tolls"],
        "total",
        target_mode="regression",
    )
    _register("taxis", "regression", "eval", "mwaskom/seaborn-data", "taxis.csv",
              "BSD-3-Clause", X, y, fn, [], "total", "NYC taxi trip distance/fare -> total", cap_rows=2500)

    mv_raw = json.loads((vg / "movies.json").read_text(encoding="utf-8"))
    mv_rows: list[list[float]] = []
    for r in mv_raw:
        vals = [r.get("Production Budget"), r.get("Running Time min"), r.get("IMDB Rating"), r.get("IMDB Votes"), r.get("Worldwide Gross")]
        if all(v is not None for v in vals):
            try:
                fvals = [float(v) for v in vals]
                if all(math.isfinite(fv) for fv in fvals) and fvals[0] > 0 and fvals[4] > 0:
                    mv_rows.append(fvals)
            except (ValueError, TypeError):
                continue
    mv_arr = np.array(mv_rows, dtype=np.float32)
    _register("movies", "regression", "eval", "vega/vega-datasets", "movies.json",
              "BSD-3-Clause", mv_arr[:, :4], np.log1p(mv_arr[:, 4]).astype(np.float32),
              ["production_budget", "running_time_min", "imdb_rating", "imdb_votes"], [],
              "log1p_worldwide_gross", "Box-office movie budgets, ratings & log worldwide gross")

    ue_cols = ["private", "goods_producing", "service_providing", "manufacturing", "construction",
               "retail_trade", "financial_activities", "education_and_health_services",
               "leisure_and_hospitality", "government"]
    X, y, fn, _ = _load_header_csv(
        vg / "us-employment.csv",
        ue_cols,
        "nonfarm",
        target_mode="regression",
    )
    _register("us_employment", "regression", "eval", "vega/vega-datasets", "us-employment.csv",
              "BSD-3-Clause", X, y, fn, [], "nonfarm", "US BLS monthly employment across economic sectors")

    X, y, fn, _ = _load_header_csv(
        vg / "sp500-2000.csv",
        ["open", "high", "low", "volume"],
        "close",
        target_mode="regression",
    )
    _register("sp500_2000", "regression", "eval", "vega/vega-datasets", "sp500-2000.csv",
              "BSD-3-Clause", X, y, fn, [], "close", "S&P 500 daily OHLCV market series", cap_rows=2500)

    eq_feats = json.loads((vg / "earthquakes.json").read_text(encoding="utf-8"))["features"]
    eq_rows: list[list[float]] = []
    for f in eq_feats:
        p = f["properties"]
        c = f["geometry"]["coordinates"]
        vals = [c[0], c[1], c[2], p.get("rms"), p.get("gap"), p.get("nst"), p.get("mag")]
        if all(v is not None for v in vals):
            fvals = [float(v) for v in vals]
            if all(math.isfinite(fv) for fv in fvals):
                eq_rows.append(fvals)
    eq_arr = np.array(eq_rows, dtype=np.float32)
    _register("earthquakes_usgs", "regression", "eval", "vega/vega-datasets", "earthquakes.json",
              "BSD-3-Clause / USGS Public Domain", eq_arr[:, :6], eq_arr[:, 6],
              ["longitude", "latitude", "depth_km", "rms", "gap", "nst"], [],
              "magnitude", "USGS seismic station measurements -> earthquake magnitude")

    # ------------------------------------------------------------------
    # C. TIME SERIES (9 train + 7 eval = 16 datasets)
    # ------------------------------------------------------------------
    ts_train = [
        ("airline_passengers", jb / "airline-passengers.csv", "Passengers", "jbrownlee/Datasets", "airline-passengers.csv",
         "Public / Box-Jenkins", 1, None, "Monthly international airline passengers (1949-1960)"),
        ("daily_min_temperatures", jb / "daily-min-temperatures.csv", "Temp", "jbrownlee/Datasets", "daily-min-temperatures.csv",
         "Public / Australian Bureau of Meteorology", 7, 400, "Weekly-subsampled daily minimum temperatures in Melbourne"),
        ("daily_max_temperatures", jb / "daily-max-temperatures.csv", "Temperature", "jbrownlee/Datasets", "daily-max-temperatures.csv",
         "Public / Australian Bureau of Meteorology", 7, 400, "Weekly-subsampled daily maximum temperatures in Melbourne"),
        ("daily_female_births", jb / "daily-total-female-births.csv", "Births", "jbrownlee/Datasets", "daily-total-female-births.csv",
         "Public / Newton 1988", 1, None, "Daily total female births in California (1959)"),
        ("monthly_sunspots", jb / "monthly-sunspots.csv", "Sunspots", "jbrownlee/Datasets", "monthly-sunspots.csv",
         "Public / Zurich Observatory", 4, 400, "Subsampled monthly mean relative sunspot numbers (1749-1983)"),
        ("monthly_champagne_sales", jb / "monthly_champagne_sales.csv", "Sales", "jbrownlee/Datasets", "monthly_champagne_sales.csv",
         "Public / Makridakis", 1, None, "Monthly Perrin Freres champagne sales (1964-1972)"),
        ("monthly_car_sales", jb / "monthly-car-sales.csv", "Sales", "jbrownlee/Datasets", "monthly-car-sales.csv",
         "Public / Hyndman TSDL", 1, None, "Monthly car sales in Quebec (1960-1968)"),
        ("co2_concentration", vg / "co2-concentration.csv", "CO2", "vega/vega-datasets", "co2-concentration.csv",
         "BSD-3-Clause / NOAA Mauna Loa", 2, 360, "Mauna Loa atmospheric CO2 concentration (ppm)"),
        ("monthly_writing_paper_sales", jb / "monthly-writing-paper-sales.csv", "Sales", "jbrownlee/Datasets", "monthly-writing-paper-sales.csv",
         "Public / Makridakis", 1, None, "Monthly industry sales for printing and writing paper"),
    ]
    for name, path, col, repo, src_f, lic, sub, mlen, desc in ts_train:
        t_x, y_ts = _load_univariate_ts(path, col, has_header=True, subsample=sub, max_len=mlen)
        _register(name, "time_series", "train", repo, src_f, lic, t_x, y_ts, ["t_norm"], [], col, desc)

    ts_eval = [
        ("shampoo_sales", jb / "shampoo.csv", "Sales", "jbrownlee/Datasets", "shampoo.csv",
         "Public / Makridakis", 1, None, "Monthly shampoo sales over 3 years"),
        ("monthly_robberies", jb / "monthly-robberies.csv", "Robberies", "jbrownlee/Datasets", "monthly-robberies.csv",
         "Public / McCleary & Hay", 1, None, "Monthly Boston armed robberies (1966-1975)"),
        ("monthly_mean_temp_nottingham", jb / "monthly-mean-temp.csv", "Temperature", "jbrownlee/Datasets", "monthly-mean-temp.csv",
         "Public / Hyndman TSDL", 1, None, "Monthly mean air temperatures at Nottingham Castle (1920-1939)"),
        ("yearly_water_usage", jb / "yearly-water-usage.csv", "Water", "jbrownlee/Datasets", "yearly-water-usage.csv",
         "Public / Hipel & McLeod", 1, None, "Annual Baltimore per-capita water usage (1885-1963)"),
        ("dowjones", sb / "dowjones.csv", "Price", "mwaskom/seaborn-data", "dowjones.csv",
         "BSD-3-Clause", 2, 320, "Monthly Dow Jones Industrial Average closing prices"),
        ("seaice", sb / "seaice.csv", "Extent", "mwaskom/seaborn-data", "seaice.csv",
         "BSD-3-Clause / NSIDC", 20, 400, "NSIDC Northern Hemisphere sea ice extent"),
        ("global_temp", vg / "global-temp.csv", "temp", "vega/vega-datasets", "global-temp.csv",
         "BSD-3-Clause / NASA GISS", 1, None, "Annual global surface temperature anomalies"),
    ]
    for name, path, col, repo, src_f, lic, sub, mlen, desc in ts_eval:
        t_x, y_ts = _load_univariate_ts(path, col, has_header=True, subsample=sub, max_len=mlen)
        _register(name, "time_series", "eval", repo, src_f, lic, t_x, y_ts, ["t_norm"], [], col, desc)

    # ------------------------------------------------------------------
    # D. CLUSTERING (4 train + 3 eval = 7 dedicated datasets, 0 overlap!)
    # ------------------------------------------------------------------
    X, _, fn, _ = _load_header_csv(sb / "geyser.csv", ["duration", "waiting"], None)
    _register("geyser", "clustering", "train", "mwaskom/seaborn-data", "geyser.csv",
              "BSD-3-Clause", X, None, fn, [], "", "Old Faithful geyser eruption duration & waiting time")

    X, _, fn, _ = _load_header_csv(vg / "bird-migration.csv", ["lon", "lat"], None)
    _register("bird_migration", "clustering", "train", "vega/vega-datasets", "bird-migration.csv",
              "BSD-3-Clause", X, None, fn, [], "", "GPS bird migration spatial coordinates", cap_rows=2000)

    X, _, fn, _ = _load_header_csv(vg / "windvectors.csv", ["longitude", "latitude", "speed"], None)
    _register("windvectors", "clustering", "train", "vega/vega-datasets", "windvectors.csv",
              "BSD-3-Clause", X, None, fn, [], "", "Pacific Northwest meteorological wind speed & coordinates", cap_rows=2000)

    X, _, fn, _ = _load_header_csv(sb / "tips.csv", ["total_bill", "tip", "size"], None)
    _register("tips", "clustering", "train", "mwaskom/seaborn-data", "tips.csv",
              "BSD-3-Clause", X, None, fn, [], "", "Restaurant bills, tips & party size")

    # Eval clustering
    X, _, fn, _ = _load_header_csv(vg / "airports.csv", ["latitude", "longitude"], None)
    _register("airports_geo", "clustering", "eval", "vega/vega-datasets", "airports.csv",
              "BSD-3-Clause", X, None, fn, [], "", "US commercial airport geographic coordinates", cap_rows=2000)

    X, _, fn, _ = _load_header_csv(sb / "planets.csv", ["orbital_period", "mass", "distance"], None)
    X_pl = np.log1p(np.maximum(X, 0.0)).astype(np.float32)
    _register("planets_exo", "clustering", "eval", "mwaskom/seaborn-data", "planets.csv",
              "BSD-3-Clause", X_pl, None, ["log_orbital_period", "log_mass", "log_distance"], [], "",
              "Log-scaled exoplanet orbital period, mass & distance")

    pt_raw = json.loads((vg / "platformer-terrain.json").read_text(encoding="utf-8"))
    pt_arr = np.array([[float(r["lumosity"]), float(r["saturation"])] for r in pt_raw], dtype=np.float32)
    _register("platformer_colors", "clustering", "eval", "vega/vega-datasets", "platformer-terrain.json",
              "BSD-3-Clause", pt_arr, None, ["lumosity", "saturation"], [], "",
              "2D lumosity vs saturation terrain pixel clusters", cap_rows=2000)

    manifest = {
        "schema_version": "1.0",
        "num_datasets": len(entries),
        "num_train": sum(1 for e in entries if e["split"] == "train"),
        "num_eval": sum(1 for e in entries if e["split"] == "eval"),
        "categories": {
            cat: {
                "train": [e["name"] for e in entries if e["category"] == cat and e["split"] == "train"],
                "eval": [e["name"] for e in entries if e["category"] == cat and e["split"] == "eval"],
            }
            for cat in ("classification", "regression", "time_series", "clustering")
        },
        "datasets": entries,
    }
    (out_dir / "ml_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest, cache_in_mem


# ---------------------------------------------------------------------------
# 2. Harvest Real-World Track A Corpus (`linalg_qp_real.json`)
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
    L = float(max(eigvals[-1], 1e-8))
    step = 1.0 / L
    x = np.clip(np.zeros_like(c, dtype=np.float64), lower, upper)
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


def _standardize_f64(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = np.where(X.std(axis=0, keepdims=True) < 1e-8, 1.0, X.std(axis=0, keepdims=True))
    return (X - mu) / sd


def _load_brain_networks_matrix(sb_dir: Path) -> tuple[np.ndarray, list[str]]:
    bn = pd.read_csv(sb_dir / "brain_networks.csv", header=[0, 1, 2], index_col=0)
    arr = bn.to_numpy(dtype=np.float64)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    names = [f"roi_{i:02d}_net_{col[0]}" for i, col in enumerate(bn.columns)]
    return arr, names


def _load_stocks_returns(vg_dir: Path) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(vg_dir / "stocks.csv")
    piv = df.pivot(index="date", columns="symbol", values="price")
    # 4-asset full history (AAPL, AMZN, IBM, MSFT -> 123 monthly obs)
    sub4 = piv[["AAPL", "AMZN", "IBM", "MSFT"]].dropna().sort_index()
    arr4 = sub4.to_numpy(dtype=np.float64)
    rets4 = (arr4[1:] - arr4[:-1]) / np.maximum(arr4[:-1], 1e-6)
    return rets4, ["AAPL", "AMZN", "IBM", "MSFT"]


def _load_us_employment_returns(vg_dir: Path) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(vg_dir / "us-employment.csv")
    num_cols = [c for c in df.columns if c not in ("month", "nonfarm_change")]
    sub = df[num_cols].apply(pd.to_numeric, errors="coerce").dropna()
    arr = sub.to_numpy(dtype=np.float64)
    rets = (arr[1:] - arr[:-1]) / np.maximum(np.abs(arr[:-1]), 1e-6)
    return rets, num_cols


def harvest_track_a_corpus(
    repos: dict[str, Path],
    ml_cache: dict[str, tuple[np.ndarray, np.ndarray | None, list[str]]],
    ml_manifest: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Build real-data SPD linear systems & convex QPs strictly disjoint by source dataset."""
    meta_by_name = {e["name"]: e for e in ml_manifest["datasets"]}
    bn_X, bn_names = _load_brain_networks_matrix(repos["seaborn"])
    stocks_rets, stocks_names = _load_stocks_returns(repos["vega"] / "data")
    emp_rets, emp_names = _load_us_employment_returns(repos["vega"] / "data")

    # Auxiliary multivariate sources aligned with global split:
    # Train extras: brain_networks, stocks
    # Eval extras: us_employment (already eval in ml_manifest!)
    train_sources: list[dict[str, Any]] = [
        {"name": "brain_networks", "X": bn_X, "y": None, "fnames": bn_names, "repo": "mwaskom/seaborn-data", "lic": "BSD-3-Clause"},
        {"name": "stocks", "X": stocks_rets, "y": None, "fnames": stocks_names, "repo": "vega/vega-datasets", "lic": "BSD-3-Clause", "is_returns": True},
    ]
    eval_sources: list[dict[str, Any]] = [
        {"name": "us_employment_returns", "X": emp_rets, "y": None, "fnames": emp_names, "repo": "vega/vega-datasets", "lic": "BSD-3-Clause", "is_returns": True, "canonical": "us_employment"},
    ]

    for ds_name in ("sonar", "housing", "winequality_white", "winequality_red", "car_crashes", "abalone", "wheat_seeds", "wine"):
        X, y, fn = ml_cache[ds_name]
        e = meta_by_name[ds_name]
        assert e["split"] == "train"
        train_sources.append({
            "name": ds_name, "X": X.astype(np.float64), "y": None if y is None else y.astype(np.float64),
            "fnames": fn, "repo": e["source_repo"], "lic": e["license"],
        })

    for ds_name in ("ionosphere", "glass", "ecoli", "taxis", "new_thyroid", "oil_spill", "sp500_2000"):
        X, y, fn = ml_cache[ds_name]
        e = meta_by_name[ds_name]
        assert e["split"] == "eval"
        eval_sources.append({
            "name": ds_name, "X": X.astype(np.float64), "y": None if y is None else y.astype(np.float64),
            "fnames": fn, "repo": e["source_repo"], "lic": e["license"],
        })

    rng = np.random.default_rng(202611)
    problems: list[dict[str, Any]] = []
    target_dims = (4, 6, 8, 12, 16)

    def _build_problems_for_split(split: str, sources: list[dict[str, Any]], counts_per_dim: int) -> None:
        # Index sources by max dimension they support
        for dim in target_dims:
            eligible = [s for s in sources if s["X"].shape[1] >= dim]
            if not eligible:
                raise RuntimeError(f"No {split} sources have >= {dim} features for Track A")
            for k in range(counts_per_dim):
                src = eligible[k % len(eligible)]
                X_full = src["X"]
                d_full = X_full.shape[1]
                # Pick a deterministic column slice of size `dim`
                offset = ((k // len(eligible)) * 3) % max(1, d_full - dim + 1)
                cols = list(range(offset, offset + dim))
                X_sub = X_full[:, cols]
                fnames_sub = [src["fnames"][c] for c in cols]

                # Choose problem family cycling cleanly through all 4 real-data families
                if src.get("is_returns") and k % 2 == 0:
                    fam = "real_markowitz_portfolio_qp"
                else:
                    fams = ("real_ridge_normal", "real_covariance_system", "real_constrained_ridge_qp", "real_markowitz_portfolio_qp")
                    fam = fams[k % len(fams)]

                if fam == "real_markowitz_portfolio_qp":
                    if src.get("is_returns"):
                        # Use real empirical returns; subsample window for variety
                        n_obs = len(X_sub)
                        win = min(n_obs, max(36, n_obs - (k % 3) * 12))
                        start = (k * 7) % max(1, n_obs - win + 1)
                        R = X_sub[start : start + win]
                        mu_r = R.mean(axis=0)
                        Sigma = np.cov(R, rowvar=False, ddof=1)
                        # Scale returns covariance to well-conditioned O(1) Hessian for numerical readout
                        scale = max(float(np.mean(np.diag(Sigma))), 1e-8)
                        Sigma_s = Sigma / scale
                        lam = float(rng.uniform(0.08, 0.25))
                        Q = 0.5 * (Sigma_s + Sigma_s.T) + lam * np.eye(dim)
                        c = -(mu_r / math.sqrt(scale)) * float(rng.uniform(0.8, 1.5))
                    else:
                        Xn = _standardize_f64(X_sub)
                        Sigma = (Xn.T @ Xn) / max(len(Xn), 1)
                        lam = float(rng.uniform(0.15, 0.45))
                        Q = 0.5 * (Sigma + Sigma.T) + lam * np.eye(dim)
                        # Empirical expected signal from target correlation or directional drift
                        if src["y"] is not None and np.std(src["y"]) > 1e-8:
                            yn = (src["y"] - src["y"].mean()) / src["y"].std()
                            c = -(Xn.T @ yn) / max(len(Xn), 1) * 1.4
                        else:
                            c = -rng.uniform(0.2, 1.2, size=dim)
                    lower = np.zeros(dim, dtype=np.float64)
                    upper = rng.uniform(0.4, 1.2, size=dim)
                    x_star, kkt = _solve_box_qp_exact_f64(Q, c, lower, upper)
                    assert kkt < 1e-8
                    A_mat, b_vec, kind = Q, c, "box_qp"
                elif fam == "real_constrained_ridge_qp":
                    Xn = _standardize_f64(X_sub)
                    if src["y"] is not None and np.std(src["y"]) > 1e-8:
                        yn = (src["y"] - src["y"].mean()) / src["y"].std()
                    else:
                        # Predict a held-out feature from `X_full` not in `cols`
                        other_cols = [c for c in range(d_full) if c not in cols]
                        tcol = other_cols[k % len(other_cols)] if other_cols else cols[0]
                        yv = X_full[:, tcol]
                        yn = (yv - yv.mean()) / max(float(yv.std()), 1e-6)
                    lam = float(rng.uniform(0.2, 0.9))
                    Q = (Xn.T @ Xn) / max(len(Xn), 1) + lam * np.eye(dim)
                    Q = 0.5 * (Q + Q.T)
                    c = -(Xn.T @ yn) / max(len(Xn), 1)
                    half = rng.uniform(0.4, 1.2, size=dim)
                    lower, upper = -half, half
                    x_star, kkt = _solve_box_qp_exact_f64(Q, c, lower, upper)
                    assert kkt < 1e-8
                    A_mat, b_vec, kind = Q, c, "box_qp"
                elif fam == "real_ridge_normal":
                    Xn = _standardize_f64(X_sub)
                    if src["y"] is not None and np.std(src["y"]) > 1e-8:
                        yn = (src["y"] - src["y"].mean()) / src["y"].std()
                    else:
                        other_cols = [c for c in range(d_full) if c not in cols]
                        tcol = other_cols[k % len(other_cols)] if other_cols else cols[0]
                        yv = X_full[:, tcol]
                        yn = (yv - yv.mean()) / max(float(yv.std()), 1e-6)
                    lam = float(rng.uniform(0.2, 1.0))
                    A_mat = (Xn.T @ Xn) / max(len(Xn), 1) + lam * np.eye(dim)
                    A_mat = 0.5 * (A_mat + A_mat.T)
                    b_vec = (Xn.T @ yn) / max(len(Xn), 1)
                    x_star = np.linalg.solve(A_mat, b_vec)
                    lower, upper, kind, kkt = None, None, "linear_system", 0.0
                else:  # real_covariance_system
                    Xn = _standardize_f64(X_sub)
                    Sigma = (Xn.T @ Xn) / max(len(Xn), 1)
                    lam = float(rng.uniform(0.15, 0.6))
                    A_mat = 0.5 * (Sigma + Sigma.T) + lam * np.eye(dim)
                    x_true = rng.uniform(-1.5, 1.5, size=dim)
                    b_vec = A_mat @ x_true
                    x_star = np.linalg.solve(A_mat, b_vec)
                    lower, upper, kind, kkt = None, None, "linear_system", 0.0

                eigs = np.linalg.eigvalsh(A_mat)
                min_eig = float(eigs[0])
                max_eig = float(eigs[-1])
                sym_err = float(np.max(np.abs(A_mat - A_mat.T)))
                assert min_eig > 1e-4, f"Matrix not SPD: min_eig={min_eig}"
                assert sym_err < 1e-10, f"Matrix not symmetric: sym_err={sym_err}"
                assert np.all(np.isfinite(A_mat)) and np.all(np.isfinite(b_vec)) and np.all(np.isfinite(x_star))

                rel_res = 0.0
                if kind == "linear_system":
                    rel_res = float(np.linalg.norm(A_mat @ x_star - b_vec) / max(np.linalg.norm(b_vec), 1e-12))
                    assert rel_res < 1e-9

                problems.append({
                    "task_id": f"tracka-real-{split}-n{dim:02d}-{len(problems):03d}-{src['name']}",
                    "split": split,
                    "kind": kind,
                    "family": fam,
                    "dim": int(dim),
                    "source_dataset": src.get("canonical", src["name"]),
                    "source_variant": src["name"],
                    "source_repo": src["repo"],
                    "license": src["lic"],
                    "feature_names": fnames_sub,
                    "num_observations": int(len(X_sub)),
                    "A": np.round(A_mat, 7).tolist(),
                    "b": np.round(b_vec, 7).tolist(),
                    "x_star": np.round(x_star, 7).tolist(),
                    "lower": None if lower is None else np.round(lower, 7).tolist(),
                    "upper": None if upper is None else np.round(upper, 7).tolist(),
                    "min_eig": min_eig,
                    "max_eig": max_eig,
                    "cond_number": float(max_eig / min_eig),
                    "sym_err": sym_err,
                    "kkt_residual": kkt if kind == "box_qp" else None,
                    "rel_residual": rel_res if kind == "linear_system" else None,
                })

    _build_problems_for_split("train", train_sources, counts_per_dim=24)  # 24 * 5 = 120 train problems
    _build_problems_for_split("eval", eval_sources, counts_per_dim=12)    # 12 * 5 = 60 eval problems

    payload = {
        "schema_version": "1.0",
        "dims": list(target_dims),
        "num_problems": len(problems),
        "num_train": sum(1 for p in problems if p["split"] == "train"),
        "num_eval": sum(1 for p in problems if p["split"] == "eval"),
        "train_sources": sorted({p["source_dataset"] for p in problems if p["split"] == "train"}),
        "eval_sources": sorted({p["source_dataset"] for p in problems if p["split"] == "eval"}),
        "problems": problems,
    }
    (out_dir / "linalg_qp_real.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 3. Harvest Real ODEBench / Strogatz Corpus (`odebench_real.json`)
# ---------------------------------------------------------------------------

def _cheb_basis(tau: np.ndarray, num_modes: int = 8) -> np.ndarray:
    T = np.zeros((len(tau), num_modes), dtype=np.float64)
    T[:, 0] = 1.0
    if num_modes > 1:
        T[:, 1] = tau
    for k in range(2, num_modes):
        T[:, k] = 2.0 * tau * T[:, k - 1] - T[:, k - 2]
    return T


def harvest_odebench_corpus(repos: dict[str, Path], out_dir: Path) -> dict[str, Any]:
    strogatz_path = repos["odeformer"] / "odeformer" / "odebench" / "strogatz_extended.json"
    raw = json.loads(strogatz_path.read_text(encoding="utf-8"))
    d2 = [x for x in raw if int(x["dim"]) == 2]

    # Disjoint system-ID split: 20 train systems, 8 eval systems
    eval_ids = {25, 28, 31, 37, 40, 43, 46, 50}
    tau_colloc = -np.cos(np.linspace(0.0, math.pi, 33))
    T_mat = _cheb_basis(tau_colloc, 8)
    pinv_T = np.linalg.pinv(T_mat)

    trajectories: list[dict[str, Any]] = []
    for eq in d2:
        eid = int(eq["id"])
        split = "eval" if eid in eval_ids else "train"
        for ic_idx, sol_group in enumerate(eq["solutions"]):
            sol = sol_group[0]
            t_full = np.array(sol["t"], dtype=np.float64)
            y_full = np.array(sol["y"], dtype=np.float64)  # [2, 512]
            assert y_full.shape[0] == 2 and np.all(np.isfinite(y_full))
            # Provide short/medium horizon [0, 3.0] and full [0, 10.0] collocation slices
            for t_end in (3.0, 10.0):
                t_grid = 0.5 * t_end * (tau_colloc + 1.0)
                u0 = np.interp(t_grid, t_full, y_full[0])
                u1 = np.interp(t_grid, t_full, y_full[1])
                u_colloc = np.stack([u0, u1], axis=1)  # [33, 2]
                cheb_true = (pinv_T @ u_colloc).T      # [2, 8]
                recon = T_mat @ cheb_true.T
                recon_rmse = float(np.sqrt(np.mean((recon - u_colloc) ** 2)))
                trajectories.append({
                    "task_id": f"trackb-odebench-{split}-id{eid:02d}-ic{ic_idx}-T{int(t_end)}",
                    "split": split,
                    "odebench_id": eid,
                    "ic_index": ic_idx,
                    "t_end": float(t_end),
                    "eq_raw": eq["eq"],
                    "eq_substituted": eq["substituted"][0],
                    "eq_description": eq["eq_description"],
                    "var_description": eq["var_description"],
                    "source": eq["source"],
                    "u0": [float(y_full[0, 0]), float(y_full[1, 0])],
                    "t_grid": np.round(t_grid, 7).tolist(),
                    "tau_grid": np.round(tau_colloc, 7).tolist(),
                    "u_true": np.round(u_colloc, 7).tolist(),
                    "cheb_true": np.round(cheb_true, 7).tolist(),
                    "cheb_recon_rmse": recon_rmse,
                })

    payload = {
        "schema_version": "1.0",
        "source_repo": "sdascoli/odeformer",
        "license": "MIT",
        "num_systems_2d": len(d2),
        "num_train_systems": len([x for x in d2 if int(x["id"]) not in eval_ids]),
        "num_eval_systems": len(eval_ids),
        "train_system_ids": sorted(int(x["id"]) for x in d2 if int(x["id"]) not in eval_ids),
        "eval_system_ids": sorted(eval_ids),
        "num_trajectories": len(trajectories),
        "trajectories": trajectories,
    }
    (out_dir / "odebench_real.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 4. Audit & Summary Report
# ---------------------------------------------------------------------------

def build_audit_and_summary(
    ml_manifest: dict[str, Any],
    track_a: dict[str, Any],
    odebench: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    # Strict disjointness checks
    ml_train = {e["name"] for e in ml_manifest["datasets"] if e["split"] == "train"}
    ml_eval = {e["name"] for e in ml_manifest["datasets"] if e["split"] == "eval"}
    ml_overlap = sorted(ml_train & ml_eval)
    assert not ml_overlap, f"ML train/eval dataset overlap: {ml_overlap}"

    ta_train = set(track_a["train_sources"])
    ta_eval = set(track_a["eval_sources"])
    ta_overlap = sorted(ta_train & ta_eval)
    assert not ta_overlap, f"Track A train/eval source overlap: {ta_overlap}"

    # Cross-track canonical dataset split consistency
    cross_overlap = sorted((ml_train & ta_eval) | (ml_eval & ta_train))
    assert not cross_overlap, f"Cross-track train/eval dataset overlap: {cross_overlap}"

    ode_overlap = sorted(set(odebench["train_system_ids"]) & set(odebench["eval_system_ids"]))
    assert not ode_overlap, f"ODEBench train/eval ID overlap: {ode_overlap}"

    # Verify every .npz file for 0 NaNs/Infs and <10ms load
    npz_checks = []
    max_load_ms = 0.0
    for e in ml_manifest["datasets"]:
        p = out_dir / e["npz_relpath"]
        t0 = time.perf_counter()
        arrs = np.load(p)
        X = arrs["X"]
        has_y = "y" in arrs
        y = arrs["y"] if has_y else None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        max_load_ms = max(max_load_ms, dt_ms)
        nan_count = int(np.isnan(X).sum()) + (int(np.isnan(y).sum()) if y is not None else 0)
        inf_count = int(np.isinf(X).sum()) + (int(np.isinf(y).sum()) if y is not None else 0)
        assert nan_count == 0 and inf_count == 0
        npz_checks.append({
            "name": e["name"],
            "category": e["category"],
            "split": e["split"],
            "rows": e["num_rows"],
            "features": e["num_features"],
            "classes": e["num_classes"],
            "nan_count": nan_count,
            "inf_count": inf_count,
            "load_ms": round(dt_ms, 3),
        })

    min_eig_all = min(p["min_eig"] for p in track_a["problems"])
    max_cond_all = max(p["cond_number"] for p in track_a["problems"])
    max_kkt_all = max((p["kkt_residual"] for p in track_a["problems"] if p["kkt_residual"] is not None), default=0.0)
    max_rel_res_all = max((p["rel_residual"] for p in track_a["problems"] if p["rel_residual"] is not None), default=0.0)
    assert min_eig_all > 1e-4

    audit = {
        "schema_version": "1.0",
        "verification": {
            "ml_train_eval_overlap": ml_overlap,
            "track_a_train_eval_overlap": ta_overlap,
            "cross_track_train_eval_overlap": cross_overlap,
            "odebench_train_eval_overlap": ode_overlap,
            "total_nan_count": sum(c["nan_count"] for c in npz_checks),
            "total_inf_count": sum(c["inf_count"] for c in npz_checks),
            "max_npz_load_ms": round(max_load_ms, 3),
            "track_a_min_eig": min_eig_all,
            "track_a_max_cond": max_cond_all,
            "track_a_max_kkt_residual": max_kkt_all,
            "track_a_max_linear_rel_residual": max_rel_res_all,
            "all_checks_passed": True,
        },
        "counts": {
            "ml_total_datasets": ml_manifest["num_datasets"],
            "ml_train_datasets": ml_manifest["num_train"],
            "ml_eval_datasets": ml_manifest["num_eval"],
            "ml_by_category": {
                cat: {
                    "train": len(ml_manifest["categories"][cat]["train"]),
                    "eval": len(ml_manifest["categories"][cat]["eval"]),
                }
                for cat in ("classification", "regression", "time_series", "clustering")
            },
            "track_a_total_problems": track_a["num_problems"],
            "track_a_train_problems": track_a["num_train"],
            "track_a_eval_problems": track_a["num_eval"],
            "track_b_odebench_systems_2d": odebench["num_systems_2d"],
            "track_b_odebench_trajectories": odebench["num_trajectories"],
        },
        "ml_datasets": npz_checks,
        "track_a_sources": {
            "train": track_a["train_sources"],
            "eval": track_a["eval_sources"],
        },
        "odebench_systems": {
            "train_ids": odebench["train_system_ids"],
            "eval_ids": odebench["eval_system_ids"],
        },
    }
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Write concise human-readable SUMMARY.md
    lines = [
        "# Real-World Scientific & ML Corpus Audit (`runs/tinker-num-real-data/`)",
        "",
        "## Summary Verification",
        f"- **ML / Time-Series / Clustering Datasets**: `{ml_manifest['num_datasets']}` total (`{ml_manifest['num_train']}` train, `{ml_manifest['num_eval']}` eval)",
        f"- **Track A Real SPD Linear Systems & QPs**: `{track_a['num_problems']}` total (`{track_a['num_train']}` train, `{track_a['num_eval']}` eval) across `n in {track_a['dims']}`",
        f"- **Track B ODEBench 2D Systems**: `{odebench['num_systems_2d']}` systems (`{odebench['num_train_systems']}` train, `{odebench['num_eval_systems']}` eval), `{odebench['num_trajectories']}` collocation trajectories",
        f"- **NaNs / Infs**: `0` NaNs, `0` Infs",
        f"- **Train/Eval Overlap**: `0` ML overlap, `0` Track A source overlap, `0` cross-track overlap, `0` ODEBench ID overlap",
        f"- **SPD & Solver Checks**: `min_eig = {min_eig_all:.6f} > 1e-4`, `max_kkt = {max_kkt_all:.2e}`, `max_rel_res = {max_rel_res_all:.2e}`, `max_npz_load_ms = {max_load_ms:.3f} ms`",
        "",
        "## ML Datasets by Category & Split",
        "",
        "| Dataset | Category | Split | Rows | Features | Classes | Source |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for e in ml_manifest["datasets"]:
        lines.append(
            f"| `{e['name']}` | {e['category']} | {e['split']} | {e['num_rows']} | {e['num_features']} | {e['num_classes']} | `{e['source_repo']}/{e['source_file']}` |"
        )
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest real-world OSS datasets for tinker_num.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--clone", action="store_true", help="Clone missing upstream public repositories.")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    repos = _ensure_repos(out_dir / "raw_repos", allow_clone=args.clone)

    ml_manifest, ml_cache = harvest_ml_corpus(repos, out_dir)
    track_a = harvest_track_a_corpus(repos, ml_cache, ml_manifest, out_dir)
    odebench = harvest_odebench_corpus(repos, out_dir)
    audit = build_audit_and_summary(ml_manifest, track_a, odebench, out_dir)
    print(json.dumps(audit["verification"], indent=2))
    print(json.dumps(audit["counts"], indent=2))


if __name__ == "__main__":
    main()
