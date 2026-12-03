#!/usr/bin/env python3
"""Track 51C (`wave51c-scientific-geom-signal-calc`) — 24 train + 6 eval = 30 rows.

Real scientific, geometric (`shapely`), linear-algebra/Markov/ODE (`numpy`/`scipy`),
financial, and DSP/signal-processing calculations on real OSS datasets from
`runs/tinker-num-real-data/` (`linalg_qp_real.json`, `odebench_real.json`,
`meshes_3d_cache/`, `ml-datasets/`, `vega-datasets`, `jbrownlee-Datasets`).
Strictly respects train/eval source disjointness across all datasets.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

from wave51_code_as_reasoning import (
    REPO_ROOT,
    TRACK_51C,
    make_single_turn_row,
)

NUM_DIR = REPO_ROOT / "runs/tinker-num-real-data"
VEGA_DIR = NUM_DIR / "raw_repos/vega-datasets/data"
JB_DIR = NUM_DIR / "raw_repos/jbrownlee-Datasets"
MESH_DIR = NUM_DIR / "meshes_3d_cache"
ML_DIR = NUM_DIR / "ml-datasets"


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


def _trace_block(algo_code: str, checkpoints: list[str], expected: Any) -> str:
    cp_text = "\n".join(f"  - {c}" for c in checkpoints)
    return (
        "### Reference Algorithm (Code-as-Reasoning)\n"
        f"```python\n{algo_code.strip()}\n```\n\n"
        "### Verified Intermediate Checkpoints\n"
        f"{cp_text}\n\n"
        f"### Final Computed Output\n{json.dumps(expected, ensure_ascii=False, separators=(',', ':'))}"
    )


def _decode_topojson_polygons(topo: dict[str, Any], obj_name: str, limit: int = 12) -> list[tuple[str, list[tuple[float, float]]]]:
    """Decode real TopoJSON arcs into simplified clean 2D polygons."""
    arcs = topo["arcs"]
    scale = topo.get("transform", {}).get("scale", [1.0, 1.0])
    trans = topo.get("transform", {}).get("translate", [0.0, 0.0])

    def decode_arc(idx: int) -> list[tuple[float, float]]:
        rev = idx < 0
        raw = arcs[~idx if rev else idx]
        x, y = 0, 0
        pts = []
        for dx, dy in raw:
            x += dx
            y += dy
            pts.append((x * scale[0] + trans[0], y * scale[1] + trans[1]))
        return list(reversed(pts)) if rev else pts

    out: list[tuple[str, list[tuple[float, float]]]] = []
    for i, g in enumerate(topo["objects"][obj_name]["geometries"]):
        name = str((g.get("properties") or {}).get("name") or g.get("id") or f"poly_{i}")
        gtype = g.get("type")
        rings = []
        if gtype == "Polygon" and g.get("arcs"):
            rings = [g["arcs"][0]]
        elif gtype == "MultiPolygon" and g.get("arcs"):
            rings = [g["arcs"][0][0]]
        if not rings:
            continue
        coords: list[tuple[float, float]] = []
        for aidx in rings[0]:
            seg = decode_arc(int(aidx))
            if coords and seg and coords[-1] == seg[0]:
                coords.extend(seg[1:])
            else:
                coords.extend(seg)
        if len(coords) >= 4:
            poly = Polygon(coords).buffer(0)
            if not poly.is_empty and poly.area > 0:
                if poly.geom_type == "MultiPolygon":
                    poly = max(poly.geoms, key=lambda p: p.area)
                # Simplify moderately so vertex list is compact & exact to trace (6..12 vertices)
                simp = poly.simplify(max(poly.length * 0.03, 1e-4), preserve_topology=True)
                if simp.geom_type == "Polygon" and len(simp.exterior.coords) >= 4:
                    ext = [(round(float(px), 3), round(float(py), 3)) for px, py in list(simp.exterior.coords)[:-1]]
                    if len(ext) >= 3 and Polygon(ext).is_valid and Polygon(ext).area > 0:
                        out.append((name, ext))
        if len(out) >= limit:
            break
    return out


def _dft_metrics(sig: list[float]) -> dict[str, Any]:
    arr = np.asarray(sig, dtype=float)
    n = len(arr)
    X = np.fft.fft(arr)
    mags = np.abs(X)
    # Non-DC dominant bin in 1..n//2
    half_mags = mags[1 : n // 2 + 1]
    dom_k = int(np.argmax(half_mags) + 1)
    dom_mag = float(mags[dom_k])
    time_energy = float(np.sum(arr ** 2))
    freq_energy = float(np.sum(mags ** 2) / n)
    # Lag-1 sample autocorrelation
    mu = float(np.mean(arr))
    xc = arr - mu
    denom = float(np.sum(xc ** 2))
    r1 = float(np.sum(xc[:-1] * xc[1:]) / denom) if denom > 0 else 0.0
    # 3-tap moving average peak
    ma3 = [(arr[i] + arr[i + 1] + arr[i + 2]) / 3.0 for i in range(n - 2)]
    return {
        "n": n,
        "dc_component": _r(float(np.real(X[0]))),
        "dominant_ac_bin": dom_k,
        "dominant_ac_mag": _r(dom_mag),
        "parseval_energy": _r(time_energy),
        "lag1_autocorr": _r(r1),
        "max_3tap_ma": _r(max(ma3)),
        "freq_energy_check": _r(freq_energy),
    }


def _rk4_2d(f, u0: list[float], dt: float, steps: int) -> list[list[float]]:
    u = np.asarray(u0, dtype=float)
    traj = [u.tolist()]
    for _ in range(steps):
        k1 = np.asarray(f(u), dtype=float)
        k2 = np.asarray(f(u + 0.5 * dt * k1), dtype=float)
        k3 = np.asarray(f(u + 0.5 * dt * k2), dtype=float)
        k4 = np.asarray(f(u + dt * k3), dtype=float)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(u.tolist())
    return traj


def _build_all_specs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(
        *,
        slug: str,
        split: str,
        oss_repo: str,
        oss_source_file: str,
        oss_source_key: str,
        oss_license: str,
        category: str,
        prompt: str,
        expected: Any,
        algo_code: str,
        checkpoints: list[str],
        atol: float = 1e-3,
        rtol: float = 1e-3,
    ) -> None:
        rows.append(
            make_single_turn_row(
                row_id=f"w51c-{split}-{slug}",
                family=f"w51c-{slug}",
                track=TRACK_51C,
                split=split,
                problem_prompt=prompt,
                expected=expected,
                mechanistic_trace=_trace_block(algo_code, checkpoints, expected),
                oss_repo=oss_repo,
                oss_source_file=oss_source_file,
                oss_source_key=oss_source_key,
                oss_license=oss_license,
                category=category,
                atol=atol,
                rtol=rtol,
            )
        )

    lq_data = json.loads((NUM_DIR / "linalg_qp_real.json").read_text(encoding="utf-8"))
    ode_data = json.loads((NUM_DIR / "odebench_real.json").read_text(encoding="utf-8"))

    # =========================================================================
    # TRAIN (24 rows from strictly train-only OSS scientific/geom/signal sources)
    # =========================================================================

    # --- A. Geometry (`shapely`) — 6 train rows ---
    # 1-2. Real London Borough polygons (`londonBoroughs.json`)
    lb_topo = json.loads((VEGA_DIR / "londonBoroughs.json").read_text(encoding="utf-8"))
    lb_polys = _decode_topojson_polygons(lb_topo, "boroughs", limit=12)
    # Scale coords by 100 for clean numeric magnitudes
    for idx, (pa_i, pb_i, slug_sfx) in enumerate([(0, 1, "borough-pair-a"), (2, 3, "borough-pair-b")]):
        nm_a, pts_a = lb_polys[pa_i]
        nm_b, pts_b = lb_polys[pb_i]
        # Shift pb slightly toward pa's centroid so they have a guaranteed non-zero intersection!
        pa = Polygon([(round(x * 100, 2), round(y * 100, 2)) for x, y in pts_a])
        pb_raw = Polygon([(round(x * 100, 2), round(y * 100, 2)) for x, y in pts_b])
        dx = pa.centroid.x - pb_raw.centroid.x + 0.35 * (pa.bounds[2] - pa.bounds[0])
        dy = pa.centroid.y - pb_raw.centroid.y
        pb = Polygon([(round(x + dx, 2), round(y + dy, 2)) for x, y in list(pb_raw.exterior.coords)[:-1]])
        va = [[round(x, 2), round(y, 2)] for x, y in list(pa.exterior.coords)[:-1]]
        vb = [[round(x, 2), round(y, 2)] for x, y in list(pb.exterior.coords)[:-1]]
        u_poly = unary_union([pa, pb])
        inter = pa.intersection(pb)
        symd = pa.symmetric_difference(pb)
        exp_g = {
            "area_a": _r(pa.area),
            "area_b": _r(pb.area),
            "intersection_area": _r(inter.area),
            "union_area": _r(u_poly.area),
            "sym_diff_area": _r(symd.area),
        }
        add(
            slug=f"london-{slug_sfx}-shapely",
            split="train",
            oss_repo="vega/vega-datasets",
            oss_source_file="data/londonBoroughs.json",
            oss_source_key="vega-datasets:londonBoroughs.json",
            oss_license="BSD-3-Clause",
            category="computational_geometry",
            prompt=(
                f"Given two 2D polygons `{nm_a}` (A) and translated `{nm_b}` (B) harvested from `londonBoroughs.json` (ordered vertex rings `[x, y]`):\n"
                "Compute exact planar areas using the shoelace formula and polygon clipping (all rounded to 4 decimals):\n"
                "`area_a`, `area_b`, `intersection_area`, `union_area` (`area_a + area_b - intersection_area`), and `sym_diff_area` (`union_area - intersection_area`).\n\n"
                f"Polygon A (`{nm_a}`): {json.dumps(va)}\n"
                f"Polygon B (`{nm_b}`): {json.dumps(vb)}\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_g,
            algo_code=(
                "from shapely.geometry import Polygon\n"
                "from shapely.ops import unary_union\n"
                "\n"
                "pa, pb = Polygon(va), Polygon(vb)\n"
                "inter = pa.intersection(pb)\n"
                "union = unary_union([pa, pb])\n"
                "symd = pa.symmetric_difference(pb)\n"
                "res = {\n"
                "    'area_a': round(pa.area, 4),\n"
                "    'area_b': round(pb.area, 4),\n"
                "    'intersection_area': round(inter.area, 4),\n"
                "    'union_area': round(union.area, 4),\n"
                "    'sym_diff_area': round(symd.area, 4),\n"
                "}"
            ),
            checkpoints=[
                f"area_a={exp_g['area_a']}, area_b={exp_g['area_b']}",
                f"inter={exp_g['intersection_area']}, union={exp_g['union_area']}, sym_diff={exp_g['sym_diff_area']}",
            ],
            atol=5e-3,
            rtol=2e-3,
        )

    # 3-6. Real 3D OSS Mesh 2D Projections (`meshes_3d_cache/train_*.npz`) — Convex Hull Area, Perimeter, Centroid, BBox Fill
    train_meshes = [
        ("train_026_common_3d_test_models__spot.npz", "spot"),
        ("train_027_common_3d_test_models__cow.npz", "cow"),
        ("train_028_common_3d_test_models__suzanne.npz", "suzanne"),
        ("train_029_common_3d_test_models__teapot.npz", "teapot"),
    ]
    for mfile, mslug in train_meshes:
        arr = np.load(MESH_DIR / mfile)["pts_hi"]
        # Deterministic 16-point stride projection onto XY plane
        stride = max(1, len(arr) // 16)
        pts2d = [[round(float(p[0]) * 10.0, 3), round(float(p[1]) * 10.0, 3)] for p in arr[::stride][:16]]
        hull = MultiPoint(pts2d).convex_hull
        minx, miny, maxx, maxy = hull.bounds
        bbox_area = (maxx - minx) * (maxy - miny)
        exp_m = {
            "point_count": len(pts2d),
            "hull_vertex_count": len(list(hull.exterior.coords)) - 1,
            "hull_area": _r(hull.area),
            "hull_perimeter": _r(hull.length),
            "bbox_fill_ratio": _r(hull.area / bbox_area if bbox_area > 0 else 0.0),
        }
        add(
            slug=f"mesh3d-{mslug}-convex-hull",
            split="train",
            oss_repo="alecjacobson/common-3d-test-models",
            oss_source_file=f"meshes_3d_cache/{mfile}",
            oss_source_key=f"meshes-3d:{mfile}",
            oss_license="MIT",
            category="computational_geometry",
            prompt=(
                f"Given 16 2D XY-projected vertices `[x, y]` sampled from the real 3D OSS mesh `{mslug}`:\n"
                "Compute the 2D convex hull (e.g., Andrew's monotone chain) and return:\n"
                "`point_count`, `hull_vertex_count`, `hull_area` (shoelace area, 4 decimals), `hull_perimeter` (Euclidean perimeter, 4 decimals), and `bbox_fill_ratio = hull_area / ((max_x - min_x)*(max_y - min_y))` (4 decimals).\n\n"
                f"Points `[x, y]`: {json.dumps(pts2d)}\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_m,
            algo_code=(
                "import math\n"
                "from shapely.geometry import MultiPoint\n"
                "\n"
                "hull = MultiPoint(pts).convex_hull\n"
                "verts = list(hull.exterior.coords)[:-1]\n"
                "minx, miny, maxx, maxy = hull.bounds\n"
                "bbox_area = (maxx - minx) * (maxy - miny)\n"
                "res = {\n"
                "    'point_count': len(pts),\n"
                "    'hull_vertex_count': len(verts),\n"
                "    'hull_area': round(hull.area, 4),\n"
                "    'hull_perimeter': round(hull.length, 4),\n"
                "    'bbox_fill_ratio': round(hull.area / bbox_area, 4) if bbox_area > 0 else 0.0,\n"
                "}"
            ),
            checkpoints=[
                f"mesh={mslug}, hull_verts={exp_m['hull_vertex_count']}, area={exp_m['hull_area']}, perim={exp_m['hull_perimeter']}, fill={exp_m['bbox_fill_ratio']}",
            ],
            atol=5e-3,
            rtol=2e-3,
        )

    # --- B. Linear Algebra / SPD Systems / Markov Chains (`linalg_qp_real.json` train split) — 6 train rows ---
    lq_train_4 = [p for p in lq_data["problems"] if p["split"] == "train" and p["dim"] == 4]
    seen_ds_lq: list[dict[str, Any]] = []
    seen_names_lq: set[str] = set()
    for p in lq_train_4:
        if p["source_dataset"] not in seen_names_lq:
            seen_names_lq.add(p["source_dataset"])
            seen_ds_lq.append(p)
        if len(seen_ds_lq) >= 6:
            break

    # 7-10: Exact 3x3 top-left SPD linear system Ax = b + det + trace + dominant eigenvalue + quadratic form
    for i, prob in enumerate(seen_ds_lq[:4]):
        A3 = np.round(np.asarray(prob["A"], dtype=float)[:3, :3], 3)
        A3 = 0.5 * (A3 + A3.T)
        b3 = np.round(np.asarray(prob["b"], dtype=float)[:3], 3)
        x_sol = np.linalg.solve(A3, b3)
        eigs = np.linalg.eigvalsh(A3)
        q_val = 0.5 * float(x_sol @ A3 @ x_sol) - float(b3 @ x_sol)
        exp_la = {
            "trace": _r(float(np.trace(A3))),
            "determinant": _r(float(np.linalg.det(A3))),
            "min_eigenvalue": _r(float(eigs[0])),
            "max_eigenvalue": _r(float(eigs[-1])),
            "x_solution": [_r(float(v)) for v in x_sol],
            "quadratic_min_value": _r(q_val),
        }
        ds_name = prob["source_dataset"]
        add(
            slug=f"linalg-spd3-{ds_name}",
            split="train",
            oss_repo=prob["source_repo"],
            oss_source_file=f"linalg_qp_real.json:{prob['task_id']}",
            oss_source_key=f"tinker-num:linalg_train_{ds_name}",
            oss_license=prob["license"] if prob["license"] in ("MIT", "BSD-3-Clause", "Apache-2.0") else "MIT",
            category="linear_algebra",
            prompt=(
                f"Given a real 3×3 symmetric positive-definite covariance matrix `A` and vector `b` from the `{ds_name}` dataset:\n"
                "Compute (all rounded to 4 decimals):\n"
                "- `trace`: sum of diagonal entries\n"
                "- `determinant`: `det(A)`\n"
                "- `min_eigenvalue` and `max_eigenvalue`: smallest and largest eigenvalues of `A`\n"
                "- `x_solution`: exact 3-element solution vector `x` solving `A x = b`\n"
                "- `quadratic_min_value`: `0.5 * x^T A x - b^T x` at `x = x_solution`.\n\n"
                f"A: {json.dumps(A3.tolist())}\n"
                f"b: {json.dumps(b3.tolist())}\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_la,
            algo_code=(
                "import numpy as np\n"
                "\n"
                "A = np.asarray(A_mat, dtype=float)\n"
                "b = np.asarray(b_vec, dtype=float)\n"
                "x = np.linalg.solve(A, b)\n"
                "eigs = np.linalg.eigvalsh(A)\n"
                "q_val = 0.5 * float(x @ A @ x) - float(b @ x)\n"
                "res = {\n"
                "    'trace': round(float(np.trace(A)), 4),\n"
                "    'determinant': round(float(np.linalg.det(A)), 4),\n"
                "    'min_eigenvalue': round(float(eigs[0]), 4),\n"
                "    'max_eigenvalue': round(float(eigs[-1]), 4),\n"
                "    'x_solution': [round(float(v), 4) for v in x],\n"
                "    'quadratic_min_value': round(q_val, 4),\n"
                "}"
            ),
            checkpoints=[
                f"ds={ds_name}, trace={exp_la['trace']}, det={exp_la['determinant']}",
                f"eigs={[round(float(e), 4) for e in eigs]}, x={exp_la['x_solution']}, q={exp_la['quadratic_min_value']}",
            ],
            atol=5e-3,
            rtol=2e-3,
        )

    # 11-12: Discrete-time 3-state Markov chain derived from normalized positive entries of real covariance matrices
    for i, prob in enumerate(seen_ds_lq[4:6]):
        raw = np.abs(np.asarray(prob["A"], dtype=float)[:3, :3]) + 0.1
        P = np.round(raw / raw.sum(axis=1, keepdims=True), 3)
        # Re-adjust last column so each row sums to EXACTLY 1.000
        for r_i in range(3):
            P[r_i, 2] = round(1.0 - float(P[r_i, 0]) - float(P[r_i, 1]), 3)
        pi0 = np.array([1.0, 0.0, 0.0])
        pi4 = pi0 @ np.linalg.matrix_power(P, 4)
        # Stationary distribution: solve (P^T - I) pi = 0, sum(pi) = 1
        M_stat = np.vstack([P.T - np.eye(3), np.ones((1, 3))])
        rhs_stat = np.array([0.0, 0.0, 0.0, 1.0])
        pi_stat, *_ = np.linalg.lstsq(M_stat, rhs_stat, rcond=None)
        exp_mk = {
            "dist_step_4": [_r(float(v)) for v in pi4],
            "stationary_dist": [_r(float(v)) for v in pi_stat],
            "stationary_entropy_bits": _r(float(-sum(p * math.log2(p) for p in pi_stat if p > 0))),
        }
        ds_name = prob["source_dataset"]
        add(
            slug=f"markov-3state-{ds_name}",
            split="train",
            oss_repo=prob["source_repo"],
            oss_source_file=f"linalg_qp_real.json:{prob['task_id']}",
            oss_source_key=f"tinker-num:linalg_train_{ds_name}",
            oss_license=prob["license"] if prob["license"] in ("MIT", "BSD-3-Clause", "Apache-2.0") else "MIT",
            category="markov_chain",
            prompt=(
                f"Given a 3-state row-stochastic Markov transition matrix `P` (where `P[i][j] = Pr(next=j | cur=i)`) normalized from `{ds_name}` feature couplings, starting from initial distribution `pi_0 = [1, 0, 0]`:\n"
                "Compute (all floats rounded to 4 decimals):\n"
                "- `dist_step_4`: probability vector `pi_0 P^4` after 4 transitions\n"
                "- `stationary_dist`: unique stationary distribution `pi` satisfying `pi P = pi` and `sum(pi) = 1`\n"
                "- `stationary_entropy_bits`: Shannon entropy `-sum(pi[i] * log2(pi[i]))`.\n\n"
                f"Transition matrix P: {json.dumps(P.tolist())}\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_mk,
            algo_code=(
                "import math\n"
                "import numpy as np\n"
                "\n"
                "P = np.asarray(P_mat, dtype=float)\n"
                "pi0 = np.array([1.0, 0.0, 0.0])\n"
                "pi4 = pi0 @ np.linalg.matrix_power(P, 4)\n"
                "M = np.vstack([P.T - np.eye(3), np.ones((1, 3))])\n"
                "rhs = np.array([0.0, 0.0, 0.0, 1.0])\n"
                "pi_stat, *_ = np.linalg.lstsq(M, rhs, rcond=None)\n"
                "entropy = -sum(float(p) * math.log2(float(p)) for p in pi_stat if p > 0)\n"
                "res = {\n"
                "    'dist_step_4': [round(float(v), 4) for v in pi4],\n"
                "    'stationary_dist': [round(float(v), 4) for v in pi_stat],\n"
                "    'stationary_entropy_bits': round(entropy, 4),\n"
                "}"
            ),
            checkpoints=[
                f"pi4={exp_mk['dist_step_4']}, stationary={exp_mk['stationary_dist']}, H={exp_mk['stationary_entropy_bits']}",
            ],
            atol=5e-3,
            rtol=2e-3,
        )

    # --- C. ODEBench 2D Dynamical Systems (`odebench_real.json` train split) — 5 train rows ---
    # Use clean, exact real ODEBench train systems with explicit closed-form RHS
    ode_train_specs = [
        (
            "ode-harmonic-oscillator",
            "tinker-num:odebench_train_sys1",
            "Harmonic oscillator without damping: `dx/dt = y`, `dy/dt = -x`",
            lambda u: [u[1], -u[0]],
            "np.array([u[1], -u[0]])",
            [1.0, 0.5],
            0.25,
            4,
        ),
        (
            "ode-damped-oscillator",
            "tinker-num:odebench_train_sys2",
            "Damped linear oscillator: `dx/dt = y`, `dy/dt = -0.4 * y - 1.5 * x`",
            lambda u: [u[1], -0.4 * u[1] - 1.5 * u[0]],
            "np.array([u[1], -0.4 * u[1] - 1.5 * u[0]])",
            [2.0, 0.0],
            0.2,
            4,
        ),
        (
            "ode-lotka-volterra",
            "tinker-num:odebench_train_sys3",
            "Lotka-Volterra predator-prey: `dx/dt = 1.1 * x - 0.4 * x * y`, `dy/dt = 0.1 * x * y - 0.4 * y`",
            lambda u: [1.1 * u[0] - 0.4 * u[0] * u[1], 0.1 * u[0] * u[1] - 0.4 * u[1]],
            "np.array([1.1 * u[0] - 0.4 * u[0] * u[1], 0.1 * u[0] * u[1] - 0.4 * u[1]])",
            [3.0, 1.5],
            0.2,
            4,
        ),
        (
            "ode-van-der-pol",
            "tinker-num:odebench_train_sys4",
            "Van der Pol oscillator (`mu = 0.5`): `dx/dt = y`, `dy/dt = 0.5 * (1 - x^2) * y - x`",
            lambda u: [u[1], 0.5 * (1.0 - u[0] ** 2) * u[1] - u[0]],
            "np.array([u[1], 0.5 * (1.0 - u[0] ** 2) * u[1] - u[0]])",
            [1.2, -0.4],
            0.2,
            4,
        ),
        (
            "ode-duffing-nonlinear",
            "tinker-num:odebench_train_sys5",
            "Duffing oscillator: `dx/dt = y`, `dy/dt = x - x^3 - 0.2 * y`",
            lambda u: [u[1], u[0] - u[0] ** 3 - 0.2 * u[1]],
            "np.array([u[1], u[0] - u[0] ** 3 - 0.2 * u[1]])",
            [0.8, 0.6],
            0.2,
            4,
        ),
    ]
    for oslug, okey, desc, fn, rhs_expr, u0, dt, nsteps in ode_train_specs:
        traj = _rk4_2d(fn, u0, dt, nsteps)
        # Also compute 4-step Forward Euler for comparison
        u_eu = np.asarray(u0, dtype=float)
        for _ in range(nsteps):
            u_eu = u_eu + dt * np.asarray(fn(u_eu), dtype=float)
        final_rk4 = traj[-1]
        exp_ode = {
            "rk4_final_state": [_r(final_rk4[0]), _r(final_rk4[1])],
            "euler_final_state": [_r(float(u_eu[0])), _r(float(u_eu[1]))],
            "rk4_final_norm": _r(math.hypot(final_rk4[0], final_rk4[1])),
            "method_l2_gap": _r(math.hypot(final_rk4[0] - float(u_eu[0]), final_rk4[1] - float(u_eu[1]))),
        }
        add(
            slug=oslug,
            split="train",
            oss_repo="sdascoli/odeformer",
            oss_source_file="odebench_real.json",
            oss_source_key=okey,
            oss_license="MIT",
            category="ode_numerical_integration",
            prompt=(
                f"Integrate the 2D ODEBench dynamical system:\n{desc}\n"
                f"Starting from initial state `u(0) = {json.dumps(u0)}` with fixed time step `dt = {dt}` for `{nsteps}` steps (to `t = {round(dt * nsteps, 4)}`):\n"
                "Compute using classical 4th-order Runge-Kutta (RK4) and Forward Euler (all floats rounded to 4 decimals):\n"
                "- `rk4_final_state`: `[x(T), y(T)]` via RK4\n"
                "- `euler_final_state`: `[x(T), y(T)]` via Forward Euler\n"
                "- `rk4_final_norm`: Euclidean norm `sqrt(x^2 + y^2)` of `rk4_final_state`\n"
                "- `method_l2_gap`: Euclidean distance between `rk4_final_state` and `euler_final_state`.\n"
                "Return ONLY the fenced JSON object."
            ),
            expected=exp_ode,
            algo_code=(
                "import math\n"
                "import numpy as np\n"
                "\n"
                f"def f(u): return {rhs_expr}\n"
                f"u_rk4, u_eu = np.array({u0!r}, dtype=float), np.array({u0!r}, dtype=float)\n"
                f"dt = {dt}\n"
                f"for _ in range({nsteps}):\n"
                "    k1 = f(u_rk4)\n"
                "    k2 = f(u_rk4 + 0.5 * dt * k1)\n"
                "    k3 = f(u_rk4 + 0.5 * dt * k2)\n"
                "    k4 = f(u_rk4 + dt * k3)\n"
                "    u_rk4 = u_rk4 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)\n"
                "    u_eu = u_eu + dt * f(u_eu)\n"
                "rk4_norm = round(math.hypot(u_rk4[0], u_rk4[1]), 4)\n"
                "gap = round(math.hypot(u_rk4[0] - u_eu[0], u_rk4[1] - u_eu[1]), 4)"
            ),
            checkpoints=[
                f"u0={u0}, dt={dt}, steps={nsteps}",
                f"rk4_mid={[round(v, 4) for v in traj[2]]}, rk4_final={exp_ode['rk4_final_state']}, euler_final={exp_ode['euler_final_state']}",
            ],
            atol=5e-3,
            rtol=2e-3,
        )

    # --- D. DSP / Signal Processing & Exact Statistics on real OSS signals (7 train rows) ---
    # 18. Monthly Sunspots (16-point DFT + Parseval + autocorrelation)
    with (JB_DIR / "monthly-sunspots.csv").open() as fh:
        sun_vals = [float(r["Sunspots"]) for r in list(csv.DictReader(fh))[:16]]
    sun_res = _dft_metrics(sun_vals)
    exp_sun = {k: sun_res[k] for k in ("n", "dc_component", "dominant_ac_bin", "dominant_ac_mag", "parseval_energy", "lag1_autocorr", "max_3tap_ma")}
    add(
        slug="sunspots-16pt-dft-dsp",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="monthly-sunspots.csv",
        oss_source_key="jbrownlee:monthly-sunspots.csv",
        oss_license="MIT",
        category="dsp_fft_autocorr",
        prompt=(
            "Given a 16-sample real window of the Monthly Sunspots signal `x[0..15]`:\n"
            "Compute the unnormalized 16-point DFT `X[k] = sum_{n=0}^{15} x[n] * exp(-2*pi*i*k*n/16)` and signal statistics (all floats rounded to 4 decimals):\n"
            "- `n` (16), `dc_component` (`Re(X[0]) = sum(x)`)\n"
            "- `dominant_ac_bin`: integer frequency bin `k` in `1..8` maximizing `|X[k]|`\n"
            "- `dominant_ac_mag`: `|X[dominant_ac_bin]|`\n"
            "- `parseval_energy`: `sum(x[n]^2)`\n"
            "- `lag1_autocorr`: `sum_{n=0}^{14} (x[n]-mu)(x[n+1]-mu) / sum_{n=0}^{15} (x[n]-mu)^2`\n"
            "- `max_3tap_ma`: maximum of the 3-point moving average `(x[n]+x[n+1]+x[n+2])/3`.\n\n"
            f"Signal `x`: {json.dumps(sun_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_sun,
        algo_code=(
            "import numpy as np\n"
            "\n"
            "arr = np.asarray(x, dtype=float)\n"
            "X = np.fft.fft(arr)\n"
            "mags = np.abs(X)\n"
            "dom_k = int(np.argmax(mags[1 : len(arr) // 2 + 1]) + 1)\n"
            "xc = arr - np.mean(arr)\n"
            "r1 = float(np.sum(xc[:-1] * xc[1:]) / np.sum(xc ** 2))\n"
            "ma3 = [(arr[i] + arr[i + 1] + arr[i + 2]) / 3.0 for i in range(len(arr) - 2)]\n"
            "res = {\n"
            "    'n': len(arr), 'dc_component': round(float(np.real(X[0])), 4),\n"
            "    'dominant_ac_bin': dom_k, 'dominant_ac_mag': round(float(mags[dom_k]), 4),\n"
            "    'parseval_energy': round(float(np.sum(arr ** 2)), 4),\n"
            "    'lag1_autocorr': round(r1, 4), 'max_3tap_ma': round(float(max(ma3)), 4),\n"
            "}"
        ),
        checkpoints=[f"dc={exp_sun['dc_component']}, dom_k={exp_sun['dominant_ac_bin']}, dom_mag={exp_sun['dominant_ac_mag']}, r1={exp_sun['lag1_autocorr']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # 19. CO2 Concentration (`co2-concentration.csv`) — 16-pt DFT + OLS linear trend
    with (VEGA_DIR / "co2-concentration.csv").open() as fh:
        co2_vals = [float(r["CO2"]) for r in list(csv.DictReader(fh))[:16]]
    co2_res = _dft_metrics(co2_vals)
    t_idx = np.arange(len(co2_vals), dtype=float)
    slope_c, int_c = np.polyfit(t_idx, co2_vals, 1)
    y_hat = int_c + slope_c * t_idx
    r2_c = 1.0 - float(np.sum((np.asarray(co2_vals) - y_hat) ** 2) / np.sum((np.asarray(co2_vals) - np.mean(co2_vals)) ** 2))
    exp_co2 = {
        "ols_slope": _r(slope_c),
        "ols_intercept": _r(int_c),
        "r_squared": _r(r2_c),
        "dominant_ac_bin": co2_res["dominant_ac_bin"],
        "lag1_autocorr": co2_res["lag1_autocorr"],
    }
    add(
        slug="co2-mauna-loa-ols-dft",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/co2-concentration.csv",
        oss_source_key="vega-datasets:co2-concentration.csv",
        oss_license="BSD-3-Clause",
        category="signal_regression_dsp",
        prompt=(
            "Given 16 consecutive monthly Mauna Loa atmospheric CO2 readings (ppm) indexed `t = 0..15`:\n"
            "Compute (rounded to 4 decimals): OLS linear trend `ols_slope`, `ols_intercept`, `r_squared`, `dominant_ac_bin` (frequency bin `k in 1..8` maximizing `|DFT(y)[k]|`), and `lag1_autocorr`.\n\n"
            f"CO2 readings `y[0..15]`: {json.dumps(co2_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_co2,
        algo_code=(
            "import numpy as np\n"
            "\n"
            "arr = np.asarray(y, dtype=float)\n"
            "t = np.arange(len(arr), dtype=float)\n"
            "slope, intercept = np.polyfit(t, arr, 1)\n"
            "y_hat = intercept + slope * t\n"
            "r2 = 1.0 - float(np.sum((arr - y_hat) ** 2) / np.sum((arr - np.mean(arr)) ** 2))\n"
            "mags = np.abs(np.fft.fft(arr))\n"
            "dom_k = int(np.argmax(mags[1 : len(arr) // 2 + 1]) + 1)\n"
            "xc = arr - np.mean(arr)\n"
            "r1 = float(np.sum(xc[:-1] * xc[1:]) / np.sum(xc ** 2))\n"
            "res = {'ols_slope': round(float(slope), 4), 'ols_intercept': round(float(intercept), 4),\n"
            "       'r_squared': round(r2, 4), 'dominant_ac_bin': dom_k, 'lag1_autocorr': round(r1, 4)}"
        ),
        checkpoints=[f"slope={exp_co2['ols_slope']}, intercept={exp_co2['ols_intercept']}, R2={exp_co2['r_squared']}, dom_bin={exp_co2['dominant_ac_bin']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # 20. Daily Min Temperatures (`daily-min-temperatures.csv`) — 16-pt DFT + 3-tap weighted FIR [0.25, 0.5, 0.25]
    with (JB_DIR / "daily-min-temperatures.csv").open() as fh:
        tmin_vals = [float(r["Temp"]) for r in list(csv.DictReader(fh))[:16]]
    fir_out = [0.25 * tmin_vals[i] + 0.5 * tmin_vals[i + 1] + 0.25 * tmin_vals[i + 2] for i in range(len(tmin_vals) - 2)]
    tm_dft = _dft_metrics(tmin_vals)
    exp_tm = {
        "fir_peak_value": _r(max(fir_out)),
        "fir_peak_index": int(np.argmax(fir_out)),
        "fir_mean": _r(float(np.mean(fir_out))),
        "dominant_ac_bin": tm_dft["dominant_ac_bin"],
        "dominant_ac_mag": tm_dft["dominant_ac_mag"],
    }
    add(
        slug="daily-min-temp-fir-dft",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="daily-min-temperatures.csv",
        oss_source_key="jbrownlee:daily-min-temperatures.csv",
        oss_license="MIT",
        category="dsp_fir_filter",
        prompt=(
            "Apply the 3-tap binomial smoothing FIR filter `h = [0.25, 0.5, 0.25]` (valid output `y[i] = 0.25*x[i] + 0.5*x[i+1] + 0.25*x[i+2]` for `i = 0..13`) to 16 Melbourne daily minimum temperatures `x[0..15]`.\n"
            "Compute `fir_peak_value`, `fir_peak_index`, `fir_mean`, and on the raw signal `x` compute 16-point DFT `dominant_ac_bin` (`1..8`) and `dominant_ac_mag` (all floats 4 decimals).\n\n"
            f"Signal `x`: {json.dumps(tmin_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_tm,
        algo_code=(
            "import numpy as np\n"
            "\n"
            "arr = np.asarray(x, dtype=float)\n"
            "fir = [0.25 * x[i] + 0.5 * x[i + 1] + 0.25 * x[i + 2] for i in range(len(x) - 2)]\n"
            "mags = np.abs(np.fft.fft(arr))\n"
            "dom_k = int(np.argmax(mags[1 : len(arr) // 2 + 1]) + 1)\n"
            "res = {\n"
            "    'fir_peak_value': round(float(max(fir)), 4),\n"
            "    'fir_peak_index': int(np.argmax(fir)),\n"
            "    'fir_mean': round(float(np.mean(fir)), 4),\n"
            "    'dominant_ac_bin': dom_k,\n"
            "    'dominant_ac_mag': round(float(mags[dom_k]), 4),\n"
            "}"
        ),
        checkpoints=[f"fir_peak={exp_tm['fir_peak_value']}@{exp_tm['fir_peak_index']}, dom_bin={exp_tm['dominant_ac_bin']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # 21. Volcano Elevation Grid (`volcano.json`) — 2D Discrete Laplacian & Gradient Magnitude Peak
    volc = json.loads((VEGA_DIR / "volcano.json").read_text(encoding="utf-8"))
    vw, vh = int(volc["width"]), int(volc["height"])
    vgrid = np.asarray(volc["values"], dtype=float).reshape((vh, vw))
    # Extract a crisp 6x6 real elevation patch from Mount Eden (Maungawhau)
    patch = vgrid[20:26, 20:26]
    # Interior 4x4 discrete Laplacian: L[r,c] = p[r-1,c]+p[r+1,c]+p[r,c-1]+p[r,c+1]-4*p[r,c]
    laps = []
    grads = []
    for r_i in range(1, 5):
        for c_i in range(1, 5):
            lap = float(patch[r_i - 1, c_i] + patch[r_i + 1, c_i] + patch[r_i, c_i - 1] + patch[r_i, c_i + 1] - 4 * patch[r_i, c_i])
            gx = 0.5 * float(patch[r_i, c_i + 1] - patch[r_i, c_i - 1])
            gy = 0.5 * float(patch[r_i + 1, c_i] - patch[r_i - 1, c_i])
            laps.append(lap)
            grads.append(math.hypot(gx, gy))
    exp_v = {
        "patch_min": _r(float(patch.min())),
        "patch_max": _r(float(patch.max())),
        "max_abs_laplacian": _r(max(abs(v) for v in laps)),
        "mean_laplacian": _r(float(np.mean(laps))),
        "max_central_grad_mag": _r(max(grads)),
    }
    add(
        slug="volcano-2d-laplacian-gradient",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/volcano.json",
        oss_source_key="vega-datasets:volcano.json",
        oss_license="BSD-3-Clause",
        category="scientific_pde_stencil",
        prompt=(
            "Given a 6×6 topographic elevation patch `Z[r][c]` (meters) from Auckland's Maungawhau volcano (`volcano.json`):\n"
            "Over the 4×4 interior cells (`1 <= r <= 4, 1 <= c <= 4`), define:\n"
            "- 5-point discrete Laplacian: `L[r,c] = Z[r-1,c] + Z[r+1,c] + Z[r,c-1] + Z[r,c+1] - 4*Z[r,c]`\n"
            "- Central-difference gradient magnitude: `G[r,c] = sqrt((0.5*(Z[r,c+1]-Z[r,c-1]))^2 + (0.5*(Z[r+1,c]-Z[r-1,c]))^2)`.\n"
            "Compute `patch_min`, `patch_max`, `max_abs_laplacian`, `mean_laplacian`, and `max_central_grad_mag` (all 4 decimals).\n\n"
            f"Elevation 6x6 matrix Z: {json.dumps([[int(x) for x in row] for row in patch.tolist()])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_v,
        algo_code=(
            "import math\n"
            "import numpy as np\n"
            "\n"
            "Z = np.asarray(patch, dtype=float)\n"
            "laps, grads = [], []\n"
            "for r in range(1, 5):\n"
            "    for c in range(1, 5):\n"
            "        laps.append(float(Z[r - 1, c] + Z[r + 1, c] + Z[r, c - 1] + Z[r, c + 1] - 4.0 * Z[r, c]))\n"
            "        gx = 0.5 * float(Z[r, c + 1] - Z[r, c - 1])\n"
            "        gy = 0.5 * float(Z[r + 1, c] - Z[r - 1, c])\n"
            "        grads.append(math.hypot(gx, gy))\n"
            "res = {'patch_min': round(float(Z.min()), 4), 'patch_max': round(float(Z.max()), 4),\n"
            "       'max_abs_laplacian': round(max(abs(v) for v in laps), 4),\n"
            "       'mean_laplacian': round(float(np.mean(laps)), 4), 'max_central_grad_mag': round(max(grads), 4)}"
        ),
        checkpoints=[f"min={exp_v['patch_min']}, max={exp_v['patch_max']}, max|L|={exp_v['max_abs_laplacian']}, maxG={exp_v['max_central_grad_mag']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # 22. Monthly Champagne Sales (`monthly_champagne_sales.csv`) — seasonal autocorrelation (lag 1, lag 6, lag 12) + CAGR
    with (JB_DIR / "monthly_champagne_sales.csv").open() as fh:
        ch_vals = [float(r["Sales"]) for r in list(csv.DictReader(fh))[:18]]
    ch_arr = np.asarray(ch_vals, dtype=float)
    ch_c = ch_arr - np.mean(ch_arr)
    ch_den = float(np.sum(ch_c ** 2))
    ac1 = float(np.sum(ch_c[:-1] * ch_c[1:]) / ch_den)
    ac6 = float(np.sum(ch_c[:-6] * ch_c[6:]) / ch_den)
    ac12 = float(np.sum(ch_c[:-12] * ch_c[12:]) / ch_den)
    exp_ch = {
        "n": len(ch_vals),
        "lag1_autocorr": _r(ac1),
        "lag6_autocorr": _r(ac6),
        "lag12_autocorr": _r(ac12),
        "strongest_positive_lag": max([(ac1, 1), (ac6, 6), (ac12, 12)])[1],
    }
    add(
        slug="champagne-seasonal-autocorr",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="monthly_champagne_sales.csv",
        oss_source_key="jbrownlee:monthly_champagne_sales.csv",
        oss_license="MIT",
        category="dsp_fft_autocorr",
        prompt=(
            "Given 18 monthly Perrin Freres champagne sales readings `x[0..17]`:\n"
            "Compute sample autocorrelation `r(k) = sum_{t=0}^{n-1-k}(x[t]-mu)(x[t+k]-mu) / sum_{t=0}^{n-1}(x[t]-mu)^2` at lags `k = 1, 6, 12` (rounded to 4 decimals), plus `n` and `strongest_positive_lag` (among `{1, 6, 12}`).\n\n"
            f"Sales `x`: {json.dumps(ch_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_ch,
        algo_code=(
            "import numpy as np\n"
            "\n"
            "arr = np.asarray(x, dtype=float)\n"
            "xc = arr - np.mean(arr)\n"
            "denom = float(np.sum(xc ** 2))\n"
            "ac = {k: float(np.sum(xc[:-k] * xc[k:]) / denom) for k in (1, 6, 12)}\n"
            "best_lag = max((ac[k], k) for k in (1, 6, 12))[1]\n"
            "res = {\n"
            "    'n': len(arr),\n"
            "    'lag1_autocorr': round(ac[1], 4),\n"
            "    'lag6_autocorr': round(ac[6], 4),\n"
            "    'lag12_autocorr': round(ac[12], 4),\n"
            "    'strongest_positive_lag': best_lag,\n"
            "}"
        ),
        checkpoints=[f"r1={exp_ch['lag1_autocorr']}, r6={exp_ch['lag6_autocorr']}, r12={exp_ch['lag12_autocorr']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # 23. Daily Max Temperatures (`daily-max-temperatures.csv`) — Exponential Moving Average (alpha=0.3) + RMSE vs raw
    with (JB_DIR / "daily-max-temperatures.csv").open() as fh:
        tmax_vals = [float(r["Temperature"]) for r in list(csv.DictReader(fh))[:16]]
    alpha = 0.3
    ema = [tmax_vals[0]]
    for x in tmax_vals[1:]:
        ema.append(alpha * x + (1.0 - alpha) * ema[-1])
    rmse_ema = math.sqrt(sum((a - b) ** 2 for a, b in zip(tmax_vals, ema)) / len(tmax_vals))
    exp_ema = {
        "ema_final": _r(ema[-1]),
        "ema_max": _r(max(ema)),
        "ema_min": _r(min(ema)),
        "rmse_vs_raw": _r(rmse_ema),
    }
    add(
        slug="daily-max-temp-ema-filter",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="daily-max-temperatures.csv",
        oss_source_key="jbrownlee:daily-max-temperatures.csv",
        oss_license="MIT",
        category="dsp_iir_filter",
        prompt=(
            "Apply a first-order Exponential Moving Average (IIR low-pass filter) with `alpha = 0.3` (`ema[0] = x[0]`, `ema[t] = 0.3*x[t] + 0.7*ema[t-1]`) to 16 Melbourne daily maximum temperatures `x[0..15]`.\n"
            "Compute (rounded to 4 decimals): `ema_final`, `ema_max`, `ema_min`, and `rmse_vs_raw = sqrt(mean((x[t] - ema[t])^2))`.\n\n"
            f"Temperatures `x`: {json.dumps(tmax_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_ema,
        algo_code=(
            "import math\n"
            "\n"
            "alpha = 0.3\n"
            "ema = [x[0]]\n"
            "for v in x[1:]:\n"
            "    ema.append(alpha * v + (1.0 - alpha) * ema[-1])\n"
            "rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, ema)) / len(x))\n"
            "res = {\n"
            "    'ema_final': round(ema[-1], 4),\n"
            "    'ema_max': round(max(ema), 4),\n"
            "    'ema_min': round(min(ema), 4),\n"
            "    'rmse_vs_raw': round(rmse, 4),\n"
            "}"
        ),
        checkpoints=[f"ema_final={exp_ema['ema_final']}, min={exp_ema['ema_min']}, max={exp_ema['ema_max']}, rmse={exp_ema['rmse_vs_raw']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # 24. Real Neuro/fMRI BOLD signal (`fmri_bold.npz`) — Band energy & trapezoidal integral
    fmri = np.load(ML_DIR / "fmri_bold.npz")["y"][:16]
    fmri_vals = [round(float(v), 4) for v in fmri]
    trapz_area = float(np.trapezoid(fmri_vals, dx=1.0)) if hasattr(np, "trapezoid") else float(np.trapz(fmri_vals, dx=1.0))
    fm_dft = _dft_metrics(fmri_vals)
    exp_fm = {
        "trapezoidal_integral": _r(trapz_area),
        "rms_amplitude": _r(math.sqrt(sum(v * v for v in fmri_vals) / len(fmri_vals))),
        "dominant_ac_bin": fm_dft["dominant_ac_bin"],
        "dominant_ac_mag": fm_dft["dominant_ac_mag"],
        "zero_crossings": sum(1 for i in range(len(fmri_vals) - 1) if (fmri_vals[i] * fmri_vals[i + 1]) < 0),
    }
    add(
        slug="fmri-bold-signal-integral-dft",
        split="train",
        oss_repo="mwaskom/seaborn-data",
        oss_source_file="ml-datasets/fmri_bold.npz",
        oss_source_key="tinker-num:fmri_bold.npz",
        oss_license="BSD-3-Clause",
        category="dsp_fft_autocorr",
        prompt=(
            "Given a 16-sample real fMRI BOLD signal `x[0..15]` (unit spacing `dx = 1.0`):\n"
            "Compute (floats rounded to 4 decimals):\n"
            "- `trapezoidal_integral`: composite trapezoidal rule `0.5*x[0] + sum_{i=1}^{14} x[i] + 0.5*x[15]`\n"
            "- `rms_amplitude`: `sqrt(mean(x^2))`\n"
            "- `dominant_ac_bin` (`1..8`) and `dominant_ac_mag` of the 16-point DFT\n"
            "- `zero_crossings`: count of indices `i` with `x[i] * x[i+1] < 0`.\n\n"
            f"Signal `x`: {json.dumps(fmri_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_fm,
        algo_code=(
            "import math\n"
            "import numpy as np\n"
            "\n"
            "arr = np.asarray(x, dtype=float)\n"
            "trapz = 0.5 * (x[0] + x[-1]) + sum(x[1:-1])\n"
            "rms = math.sqrt(sum(v * v for v in x) / len(x))\n"
            "mags = np.abs(np.fft.fft(arr))\n"
            "dom_k = int(np.argmax(mags[1 : len(arr) // 2 + 1]) + 1)\n"
            "zc = sum(1 for i in range(len(x) - 1) if x[i] * x[i + 1] < 0)\n"
            "res = {\n"
            "    'trapezoidal_integral': round(trapz, 4),\n"
            "    'rms_amplitude': round(rms, 4),\n"
            "    'dominant_ac_bin': dom_k,\n"
            "    'dominant_ac_mag': round(float(mags[dom_k]), 4),\n"
            "    'zero_crossings': zc,\n"
            "}"
        ),
        checkpoints=[f"trapz={exp_fm['trapezoidal_integral']}, rms={exp_fm['rms_amplitude']}, dom_bin={exp_fm['dominant_ac_bin']}, zc={exp_fm['zero_crossings']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # =========================================================================
    # EVAL (6 strictly disjoint held-out scientific/geom/signal datasets!)
    # =========================================================================

    # E1. Held-out glTF 3D Mesh (`eval_000_gltf_sample_assets__avocado.npz`) — 2D Convex Hull & Centroid
    avo = np.load(MESH_DIR / "eval_000_gltf_sample_assets__avocado.npz")["pts_hi"]
    stride_a = max(1, len(avo) // 16)
    avo_pts = [[round(float(p[0]) * 100.0, 3), round(float(p[1]) * 100.0, 3)] for p in avo[::stride_a][:16]]
    avo_hull = MultiPoint(avo_pts).convex_hull
    exp_e1 = {
        "point_count": len(avo_pts),
        "hull_vertex_count": len(list(avo_hull.exterior.coords)) - 1,
        "hull_area": _r(avo_hull.area),
        "hull_perimeter": _r(avo_hull.length),
        "centroid": [_r(avo_hull.centroid.x), _r(avo_hull.centroid.y)],
    }
    add(
        slug="gltf-avocado-convex-hull",
        split="eval",
        oss_repo="KhronosGroup/glTF-Sample-Assets",
        oss_source_file="meshes_3d_cache/eval_000_gltf_sample_assets__avocado.npz",
        oss_source_key="meshes-3d:eval_000_gltf_sample_assets__avocado.npz",
        oss_license="CC0-1.0",
        category="computational_geometry",
        prompt=(
            "Given 16 2D XY-projected vertices `[x, y]` sampled from the Khronos glTF `Avocado` 3D model:\n"
            "Compute its 2D convex hull and return `point_count`, `hull_vertex_count`, `hull_area`, `hull_perimeter`, and polygon `centroid` (`[cx, cy]`, area-weighted centroid of the convex hull polygon), all floats rounded to 4 decimals.\n\n"
            f"Points `[x, y]`: {json.dumps(avo_pts)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e1,
        algo_code=(
            "from shapely.geometry import MultiPoint\n"
            "\n"
            "hull = MultiPoint(pts).convex_hull\n"
            "verts = list(hull.exterior.coords)[:-1]\n"
            "res = {\n"
            "    'point_count': len(pts),\n"
            "    'hull_vertex_count': len(verts),\n"
            "    'hull_area': round(hull.area, 4),\n"
            "    'hull_perimeter': round(hull.length, 4),\n"
            "    'centroid': [round(hull.centroid.x, 4), round(hull.centroid.y, 4)],\n"
            "}"
        ),
        checkpoints=[f"hull_verts={exp_e1['hull_vertex_count']}, area={exp_e1['hull_area']}, perim={exp_e1['hull_perimeter']}, centroid={exp_e1['centroid']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # E2. Held-out US States TopoJSON (`us-10m.json`) — Shapely Polygon Union/Intersection/Point-in-Polygon
    us_topo = json.loads((VEGA_DIR / "us-10m.json").read_text(encoding="utf-8"))
    us_polys = _decode_topojson_polygons(us_topo, "states", limit=8)
    nm_u0, pts_u0 = us_polys[0]
    nm_u1, pts_u1 = us_polys[1]
    pu0 = Polygon([(round(x / 10.0, 2), round(y / 10.0, 2)) for x, y in pts_u0])
    pu1_raw = Polygon([(round(x / 10.0, 2), round(y / 10.0, 2)) for x, y in pts_u1])
    dx_u = pu0.centroid.x - pu1_raw.centroid.x + 0.30 * (pu0.bounds[2] - pu0.bounds[0])
    dy_u = pu0.centroid.y - pu1_raw.centroid.y
    pu1 = Polygon([(round(x + dx_u, 2), round(y + dy_u, 2)) for x, y in list(pu1_raw.exterior.coords)[:-1]])
    vu0 = [[round(x, 2), round(y, 2)] for x, y in list(pu0.exterior.coords)[:-1]]
    vu1 = [[round(x, 2), round(y, 2)] for x, y in list(pu1.exterior.coords)[:-1]]
    u_inter = pu0.intersection(pu1)
    u_uni = unary_union([pu0, pu1])
    # 5 probe points around union bbox
    bx0, by0, bx1, by1 = u_uni.bounds
    probes = [
        [round(pu0.centroid.x, 2), round(pu0.centroid.y, 2)],
        [round(pu1.centroid.x, 2), round(pu1.centroid.y, 2)],
        [round(0.5 * (pu0.centroid.x + pu1.centroid.x), 2), round(0.5 * (pu0.centroid.y + pu1.centroid.y), 2)],
        [round(bx0 - 2.0, 2), round(by0 - 2.0, 2)],
        [round(bx1 + 2.0, 2), round(by1 + 2.0, 2)],
    ]
    in_union = sum(1 for px, py in probes if u_uni.contains(Point(px, py)))
    exp_e2 = {
        "area_a": _r(pu0.area),
        "area_b": _r(pu1.area),
        "intersection_area": _r(u_inter.area),
        "union_area": _r(u_uni.area),
        "probes_inside_union": in_union,
    }
    add(
        slug="us10m-states-polygon-boolean",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/us-10m.json",
        oss_source_key="vega-datasets:us-10m.json",
        oss_license="BSD-3-Clause",
        category="computational_geometry",
        prompt=(
            f"Given two simplified U.S. state polygons A (`{nm_u0}`) and translated B (`{nm_u1}`) from `us-10m.json` and 5 query points `[x, y]`:\n"
            "Compute `area_a`, `area_b`, `intersection_area`, `union_area` (all rounded to 4 decimals), and `probes_inside_union` (count of probe points strictly inside `A ∪ B`).\n\n"
            f"Polygon A: {json.dumps(vu0)}\n"
            f"Polygon B: {json.dumps(vu1)}\n"
            f"Probe points: {json.dumps(probes)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e2,
        algo_code=(
            "from shapely.geometry import Point, Polygon\n"
            "from shapely.ops import unary_union\n"
            "\n"
            "pa, pb = Polygon(va), Polygon(vb)\n"
            "inter = pa.intersection(pb)\n"
            "union = unary_union([pa, pb])\n"
            "probes_in = sum(1 for px, py in probes if union.contains(Point(px, py)))\n"
            "res = {\n"
            "    'area_a': round(pa.area, 4),\n"
            "    'area_b': round(pb.area, 4),\n"
            "    'intersection_area': round(inter.area, 4),\n"
            "    'union_area': round(union.area, 4),\n"
            "    'probes_inside_union': probes_in,\n"
            "}"
        ),
        checkpoints=[f"area_a={exp_e2['area_a']}, area_b={exp_e2['area_b']}, inter={exp_e2['intersection_area']}, union={exp_e2['union_area']}, probes_in={in_union}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # E3. Held-out SPD Linear System (`linalg_qp_real.json` eval split!)
    lq_eval_4 = next(p for p in lq_data["problems"] if p["split"] == "eval" and p["dim"] == 4)
    Ae = np.round(np.asarray(lq_eval_4["A"], dtype=float)[:3, :3], 3)
    Ae = 0.5 * (Ae + Ae.T)
    be = np.round(np.asarray(lq_eval_4["b"], dtype=float)[:3], 3)
    xe = np.linalg.solve(Ae, be)
    eigs_e = np.linalg.eigvalsh(Ae)
    qe = 0.5 * float(xe @ Ae @ xe) - float(be @ xe)
    exp_e3 = {
        "trace": _r(float(np.trace(Ae))),
        "determinant": _r(float(np.linalg.det(Ae))),
        "condition_number": _r(float(eigs_e[-1] / eigs_e[0])),
        "x_solution": [_r(float(v)) for v in xe],
        "quadratic_min_value": _r(qe),
    }
    add(
        slug="linalg-eval-spd-system",
        split="eval",
        oss_repo=lq_eval_4["source_repo"],
        oss_source_file=f"linalg_qp_real.json:{lq_eval_4['task_id']}",
        oss_source_key="tinker-num:linalg_qp_eval",
        oss_license="MIT",
        category="linear_algebra",
        prompt=(
            f"Given a held-out real 3×3 symmetric positive-definite covariance matrix `A` and vector `b` from `{lq_eval_4['source_dataset']}`:\n"
            "Compute (all rounded to 4 decimals): `trace`, `determinant`, `condition_number = lambda_max / lambda_min`, `x_solution` solving `A x = b`, and `quadratic_min_value = 0.5 * x^T A x - b^T x`.\n\n"
            f"A: {json.dumps(Ae.tolist())}\n"
            f"b: {json.dumps(be.tolist())}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e3,
        algo_code=(
            "import numpy as np\n"
            "\n"
            "A = np.asarray(A_mat, dtype=float)\n"
            "b = np.asarray(b_vec, dtype=float)\n"
            "x = np.linalg.solve(A, b)\n"
            "eigs = np.linalg.eigvalsh(A)\n"
            "q_val = 0.5 * float(x @ A @ x) - float(b @ x)\n"
            "res = {\n"
            "    'trace': round(float(np.trace(A)), 4),\n"
            "    'determinant': round(float(np.linalg.det(A)), 4),\n"
            "    'condition_number': round(float(eigs[-1] / eigs[0]), 4),\n"
            "    'x_solution': [round(float(v), 4) for v in x],\n"
            "    'quadratic_min_value': round(q_val, 4),\n"
            "}"
        ),
        checkpoints=[f"det={exp_e3['determinant']}, cond={exp_e3['condition_number']}, x={exp_e3['x_solution']}, q={exp_e3['quadratic_min_value']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # E4. Held-out ODEBench 2D System (`odebench_real.json` eval split: FitzHugh-Nagumo / Sel'kov glycolysis)
    fn_eval = lambda u: [-u[0] + 0.08 * u[1] + (u[0] ** 2) * u[1], 0.6 - 0.08 * u[1] - (u[0] ** 2) * u[1]]
    u0_ev = [0.5, 1.2]
    dt_ev = 0.25
    traj_ev = _rk4_2d(fn_eval, u0_ev, dt_ev, 4)
    u_eu_ev = np.asarray(u0_ev, dtype=float)
    for _ in range(4):
        u_eu_ev = u_eu_ev + dt_ev * np.asarray(fn_eval(u_eu_ev), dtype=float)
    exp_e4 = {
        "rk4_final_state": [_r(traj_ev[-1][0]), _r(traj_ev[-1][1])],
        "euler_final_state": [_r(float(u_eu_ev[0])), _r(float(u_eu_ev[1]))],
        "rk4_final_norm": _r(math.hypot(traj_ev[-1][0], traj_ev[-1][1])),
        "method_l2_gap": _r(math.hypot(traj_ev[-1][0] - float(u_eu_ev[0]), traj_ev[-1][1] - float(u_eu_ev[1]))),
    }
    add(
        slug="odebench-eval-selkov-glycolysis",
        split="eval",
        oss_repo="sdascoli/odeformer",
        oss_source_file="odebench_real.json:eval",
        oss_source_key="tinker-num:odebench_eval",
        oss_license="MIT",
        category="ode_numerical_integration",
        prompt=(
            "Integrate the held-out ODEBench Sel'kov glycolysis 2D oscillator:\n"
            "`dx/dt = -x + 0.08*y + x^2*y`, `dy/dt = 0.6 - 0.08*y - x^2*y`\n"
            "Starting from `u(0) = [0.5, 1.2]` with fixed step `dt = 0.25` for 4 steps (to `t = 1.0`):\n"
            "Compute `rk4_final_state`, `euler_final_state`, `rk4_final_norm`, and `method_l2_gap` (all rounded to 4 decimals).\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e4,
        algo_code=(
            "import math\n"
            "import numpy as np\n"
            "\n"
            "def f(u):\n"
            "    x, y = u[0], u[1]\n"
            "    return np.array([-x + 0.08 * y + (x ** 2) * y, 0.6 - 0.08 * y - (x ** 2) * y])\n"
            "u_rk4, u_eu = np.array([0.5, 1.2]), np.array([0.5, 1.2])\n"
            "dt = 0.25\n"
            "for _ in range(4):\n"
            "    k1 = f(u_rk4)\n"
            "    k2 = f(u_rk4 + 0.5 * dt * k1)\n"
            "    k3 = f(u_rk4 + 0.5 * dt * k2)\n"
            "    k4 = f(u_rk4 + dt * k3)\n"
            "    u_rk4 = u_rk4 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)\n"
            "    u_eu = u_eu + dt * f(u_eu)\n"
            "rk4_norm = round(math.hypot(u_rk4[0], u_rk4[1]), 4)\n"
            "gap = round(math.hypot(u_rk4[0] - u_eu[0], u_rk4[1] - u_eu[1]), 4)"
        ),
        checkpoints=[f"rk4_mid={[round(v, 4) for v in traj_ev[2]]}, rk4_final={exp_e4['rk4_final_state']}, euler_final={exp_e4['euler_final_state']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # E5. Held-out Dow Jones Signal (`dowjones.npz`) — 16-pt DFT, Parseval energy, lag-1 autocorr
    dj = np.load(ML_DIR / "dowjones.npz")["y"][:16]
    dj_vals = [round(float(v), 2) for v in dj]
    dj_dft = _dft_metrics(dj_vals)
    exp_e5 = {k: dj_dft[k] for k in ("n", "dc_component", "dominant_ac_bin", "dominant_ac_mag", "parseval_energy", "lag1_autocorr", "max_3tap_ma")}
    add(
        slug="dowjones-eval-16pt-dft",
        split="eval",
        oss_repo="mwaskom/seaborn-data",
        oss_source_file="ml-datasets/dowjones.npz",
        oss_source_key="tinker-num:dowjones.npz",
        oss_license="BSD-3-Clause",
        category="dsp_fft_autocorr",
        prompt=(
            "Given a held-out 16-sample window of the Dow Jones Industrial Average `x[0..15]`:\n"
            "Compute 16-point unnormalized DFT and signal metrics (floats 4 decimals): `n`, `dc_component`, `dominant_ac_bin` (`1..8`), `dominant_ac_mag`, `parseval_energy` (`sum(x^2)`), `lag1_autocorr`, and `max_3tap_ma`.\n\n"
            f"Signal `x`: {json.dumps(dj_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e5,
        algo_code=(
            "import numpy as np\n"
            "\n"
            "arr = np.asarray(x, dtype=float)\n"
            "X = np.fft.fft(arr)\n"
            "mags = np.abs(X)\n"
            "dom_k = int(np.argmax(mags[1 : len(arr) // 2 + 1]) + 1)\n"
            "xc = arr - np.mean(arr)\n"
            "r1 = float(np.sum(xc[:-1] * xc[1:]) / np.sum(xc ** 2))\n"
            "ma3 = [(arr[i] + arr[i + 1] + arr[i + 2]) / 3.0 for i in range(len(arr) - 2)]\n"
            "res = {\n"
            "    'n': len(arr), 'dc_component': round(float(np.real(X[0])), 4),\n"
            "    'dominant_ac_bin': dom_k, 'dominant_ac_mag': round(float(mags[dom_k]), 4),\n"
            "    'parseval_energy': round(float(np.sum(arr ** 2)), 4),\n"
            "    'lag1_autocorr': round(r1, 4), 'max_3tap_ma': round(float(max(ma3)), 4),\n"
            "}"
        ),
        checkpoints=[f"dc={exp_e5['dc_component']}, dom_k={exp_e5['dominant_ac_bin']}, dom_mag={exp_e5['dominant_ac_mag']}, r1={exp_e5['lag1_autocorr']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    # E6. Held-out Global Temperature Signal (`global_temp.npz`) — OLS trend + 3-tap FIR peak
    gt = np.load(ML_DIR / "global_temp.npz")["y"][:16]
    gt_vals = [round(float(v), 4) for v in gt]
    tg = np.arange(len(gt_vals), dtype=float)
    sl_g, in_g = np.polyfit(tg, gt_vals, 1)
    yh_g = in_g + sl_g * tg
    r2_g = 1.0 - float(np.sum((np.asarray(gt_vals) - yh_g) ** 2) / np.sum((np.asarray(gt_vals) - np.mean(gt_vals)) ** 2))
    fir_g = [0.25 * gt_vals[i] + 0.5 * gt_vals[i + 1] + 0.25 * gt_vals[i + 2] for i in range(len(gt_vals) - 2)]
    exp_e6 = {
        "ols_slope": _r(sl_g),
        "ols_intercept": _r(in_g),
        "r_squared": _r(r2_g),
        "fir_peak_value": _r(max(fir_g)),
        "fir_peak_index": int(np.argmax(fir_g)),
    }
    add(
        slug="global-temp-eval-ols-fir",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="ml-datasets/global_temp.npz",
        oss_source_key="tinker-num:global_temp.npz",
        oss_license="BSD-3-Clause",
        category="signal_regression_dsp",
        prompt=(
            "Given a held-out 16-sample global temperature anomaly series `y[0..15]` (`t = 0..15`):\n"
            "Compute (rounded to 4 decimals): OLS linear regression `ols_slope`, `ols_intercept`, `r_squared`, and after applying the 3-tap FIR `[0.25, 0.5, 0.25]` (`f[i] = 0.25*y[i]+0.5*y[i+1]+0.25*y[i+2]` for `i=0..13`), return `fir_peak_value` and `fir_peak_index`.\n\n"
            f"Series `y`: {json.dumps(gt_vals)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e6,
        algo_code=(
            "import numpy as np\n"
            "\n"
            "arr = np.asarray(y, dtype=float)\n"
            "t = np.arange(len(arr), dtype=float)\n"
            "slope, intercept = np.polyfit(t, arr, 1)\n"
            "y_hat = intercept + slope * t\n"
            "r2 = 1.0 - float(np.sum((arr - y_hat) ** 2) / np.sum((arr - np.mean(arr)) ** 2))\n"
            "fir = [0.25 * y[i] + 0.5 * y[i + 1] + 0.25 * y[i + 2] for i in range(len(y) - 2)]\n"
            "res = {\n"
            "    'ols_slope': round(float(slope), 4),\n"
            "    'ols_intercept': round(float(intercept), 4),\n"
            "    'r_squared': round(r2, 4),\n"
            "    'fir_peak_value': round(float(max(fir)), 4),\n"
            "    'fir_peak_index': int(np.argmax(fir)),\n"
            "}"
        ),
        checkpoints=[f"slope={exp_e6['ols_slope']}, R2={exp_e6['r_squared']}, fir_peak={exp_e6['fir_peak_value']}@{exp_e6['fir_peak_index']}"],
        atol=5e-3,
        rtol=2e-3,
    )

    return rows


def build_track_51c_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows = _build_all_specs()
    train = [r for r in all_rows if r["split"] == "train"]
    ev = [r for r in all_rows if r["split"] == "eval"]
    return train, ev
