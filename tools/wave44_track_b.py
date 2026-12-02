#!/usr/bin/env python3
"""Track 44B — SuiteSparse Sparse Linear Systems + MIPLIB MILP Strategy Selection.

Harvests:
  - 15 real compact MatrixMarket `.mtx` matrices directly from SuiteSparse Matrix Collection
    (`https://sparse.tamu.edu/MM/...`) across distinct structural/PDE/process/indefinite families.
  - 11 real `.mps` MILP & LP benchmarks directly from `ERGO-Code/HiGHS` (`check/instances/*.mps`,
    including classic MIPLIB 3.0 & Netlib instances).

Stores real `.mtx`/`.mps` artifacts in the wave's `artifacts/track44b/` directory AND embeds
compressed payloads in each row's verifier so verification is 100% self-contained even standalone.
Grades independently via `artifact_handles.inspect_artifact`, `verify_sparse_linear_solution`
(`||Ax-b||_2 / ||b||_2 <= 1e-6`), and `verify_milp_solution` (feasibility, integrality, objective,
and optimality gap separately).

Family-level holdout (strictly disjoint between train and eval):
  - Train (5 families, 20 rows):
      1. `sparse_spd_structural` (4 SuiteSparse `.mtx`)
      2. `sparse_spd_thermal_fem` (4 SuiteSparse `.mtx`)
      3. `sparse_nonsym_pde_process` (4 SuiteSparse `.mtx`)
      4. `lp_netlib_refinery_blending` (4 Netlib/HiGHS `.mps`)
      5. `milp_network_and_scheduling` (4 MIPLIB/HiGHS `.mps`)
  - Eval (2 COMPLETELY HELD-OUT families, 6 rows):
      6. `sparse_indefinite_electromag_acoustic` (3 SuiteSparse `.mtx`)
      7. `milp_binary_combinatorial_miplib` (3 pure-binary MIPLIB 3.0 `.mps`)
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile
import tempfile
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.io import mmread
from scipy.optimize import Bounds, LinearConstraint, milp

from tinker_multilang.artifact_handles import (
    inspect_artifact,
    verify_milp_solution,
    verify_sparse_linear_solution,
)
from wave44_common import (
    TRACK_44B,
    base_env,
    decode_bytes_gz_b64,
    encode_bytes_gz_b64,
    ensure_repo_cloned_in,
    extract_json_block,
    fetch_url_bytes,
    format_json_gold,
    get_gold_text,
    make_base_row,
    venv_python,
)

VERIFIER_KIND_44B_SPARSE = "wave44b_suitesparse_linear"
VERIFIER_KIND_44B_MILP = "wave44b_miplib_milp"

SUITESPARSE_REPO = "DrTimothyAldenDavis/SuiteSparse"
SUITESPARSE_LICENSE = "CC-BY-4.0"
HIGHS_REPO = "ERGO-Code/HiGHS"
HIGHS_LICENSE = "MIT"

_SYSTEM_PROMPT_SPARSE = (
    "You are an expert numerical linear algebra engineer specializing in sparse linear solvers "
    "(SciPy Sparse / SuiteSparse). Given a typed `artifact.inspect` summary of a real SuiteSparse "
    "MatrixMarket `.mtx` file and right-hand-side specification, output a single ```json ... ``` object:\n"
    "  - `matrix_class`: structural diagnosis (`spd`, `symmetric_indefinite`, or `nonsymmetric`).\n"
    "  - `solver_strategy`: object specifying `method` (`cg`, `minres`, `gmres`, `bicgstab`, or `spsolve`), "
    "`preconditioner` (`none`, `jacobi`, `ilu`, or `superlu_direct`), and `rel_tol` (<= 1e-6).\n"
    "  - `python_code`: executable Python script accepting `sys.argv[1]` (path to `.mtx`) and `sys.argv[2]` "
    "(path to JSON RHS vector `b`) that solves `A x = b` and prints JSON `{\"solution\": [...], \"rel_residual\": ...}`."
)

_SYSTEM_PROMPT_MILP = (
    "You are an expert mathematical optimization engineer specializing in MILP/LP modeling and HiGHS "
    "(`scipy.optimize.milp`). Given a typed `artifact.inspect` summary of a real MIPLIB/Netlib `.mps` "
    "instance, output a single ```json ... ``` object:\n"
    "  - `problem_class`: optimization class (`continuous_lp`, `mixed_integer_mip`, or `pure_binary_mip`).\n"
    "  - `solver_strategy`: object specifying `presolve` (bool), `mip_rel_gap` (float <= 1e-4), `time_limit_s` (float).\n"
    "  - `expected_objective`: optimal objective value (float).\n"
    "  - `python_code`: executable Python script accepting `sys.argv[1]` (path to parsed LP/MILP JSON spec) "
    "that solves via `scipy.optimize.milp` and prints JSON `{\"assignment\": [...], \"objective\": ..., \"status\": 0}`."
)


# ---------------------------------------------------------------------------
# MPS Parser (handles standard fixed/free MPS with ROWS, COLUMNS, INTORG/INTEND, RHS, BOUNDS)
# ---------------------------------------------------------------------------

def parse_mps_to_spec(path: Path) -> dict[str, Any]:
    rows: list[str] = []
    row_type: dict[str, str] = {}
    obj_name: str | None = None
    col_order: list[str] = []
    col_idx: dict[str, int] = {}
    col_entries: dict[str, dict[str, float]] = {}
    col_int: set[str] = set()
    rhs: dict[str, float] = {}
    bounds: dict[str, list[float]] = {}
    section = ""
    in_int = False

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.strip() or raw.lstrip().startswith("*"):
            continue
        if not raw[0].isspace():
            head = raw.strip().split()[0].upper()
            if head in ("NAME", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA", "OBJSENSE"):
                section = head
                continue
        parts = raw.strip().split()
        if section == "ROWS" and len(parts) >= 2:
            rt, rn = parts[0].upper(), parts[1]
            row_type[rn] = rt
            if rt == "N" and obj_name is None:
                obj_name = rn
            elif rt in ("E", "L", "G"):
                rows.append(rn)
        elif section == "COLUMNS" and len(parts) >= 3:
            if "'MARKER'" in parts:
                if "'INTORG'" in parts:
                    in_int = True
                elif "'INTEND'" in parts:
                    in_int = False
                continue
            cn = parts[0]
            if cn not in col_idx:
                col_idx[cn] = len(col_order)
                col_order.append(cn)
                col_entries[cn] = {}
            if in_int:
                col_int.add(cn)
            i = 1
            while i + 1 < len(parts):
                rn, val = parts[i], float(parts[i + 1])
                col_entries[cn][rn] = col_entries[cn].get(rn, 0.0) + val
                i += 2
        elif section == "RHS" and len(parts) >= 3:
            i = 1
            while i + 1 < len(parts):
                rn, val = parts[i], float(parts[i + 1])
                rhs[rn] = val
                i += 2
        elif section == "BOUNDS" and len(parts) >= 3:
            bt = parts[0].upper()
            cn = parts[2]
            if cn not in col_idx:
                continue
            lb, ub = bounds.get(cn, [0.0, float("inf")])
            if bt == "UP" and len(parts) >= 4:
                ub = float(parts[3])
            elif bt == "LO" and len(parts) >= 4:
                lb = float(parts[3])
            elif bt == "FX" and len(parts) >= 4:
                lb = ub = float(parts[3])
            elif bt == "FR":
                lb, ub = float("-inf"), float("inf")
            elif bt == "MI":
                lb = float("-inf")
            elif bt == "PL":
                ub = float("inf")
            elif bt == "BV":
                col_int.add(cn)
                lb, ub = 0.0, 1.0
            elif bt == "UI" and len(parts) >= 4:
                col_int.add(cn)
                ub = float(parts[3])
            elif bt == "LI" and len(parts) >= 4:
                col_int.add(cn)
                lb = float(parts[3])
            bounds[cn] = [lb, ub]

    n = len(col_order)
    c = [0.0] * n
    for cn, j in col_idx.items():
        c[j] = float(col_entries[cn].get(obj_name or "", 0.0))
        if cn in col_int and cn not in bounds:
            bounds[cn] = [0.0, 1.0]

    ub_rows: list[list[float]] = []
    b_ub: list[float] = []
    eq_rows: list[list[float]] = []
    b_eq: list[float] = []
    for rn in rows:
        rt = row_type[rn]
        rvec = [0.0] * n
        for cn, j in col_idx.items():
            if rn in col_entries[cn]:
                rvec[j] = float(col_entries[cn][rn])
        rv = float(rhs.get(rn, 0.0))
        if rt == "L":
            ub_rows.append(rvec)
            b_ub.append(rv)
        elif rt == "G":
            ub_rows.append([-v for v in rvec])
            b_ub.append(-rv)
        elif rt == "E":
            eq_rows.append(rvec)
            b_eq.append(rv)

    bnds: list[list[float | None]] = []
    for cn in col_order:
        lb, ub = bounds.get(cn, [0.0, float("inf")])
        bnds.append([None if not math.isfinite(lb) else float(lb), None if not math.isfinite(ub) else float(ub)])
    integ = [1 if cn in col_int else 0 for cn in col_order]

    return {
        "c": c,
        "A_ub": ub_rows if ub_rows else None,
        "b_ub": b_ub if b_ub else None,
        "A_eq": eq_rows if eq_rows else None,
        "b_eq": b_eq if b_eq else None,
        "bounds": bnds,
        "integrality": integ,
    }


def _fetch_suitesparse_mtx(group_and_name: str) -> bytes:
    """Download a real SuiteSparse `.tar.gz` and extract the primary `.mtx` bytes."""
    url = f"https://sparse.tamu.edu/MM/{group_and_name}.tar.gz"
    raw = fetch_url_bytes(url, timeout=30)
    base = group_and_name.split("/")[-1]
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        candidates = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".mtx")]
        primary = next((m for m in candidates if Path(m.name).stem == base), candidates[0])
        f = tf.extractfile(primary)
        if f is None:
            raise RuntimeError(f"Empty tar entry for {group_and_name}")
        return f.read()


def _classify_matrix(mtx_path: Path) -> tuple[str, dict[str, Any]]:
    A = mmread(str(mtx_path), spmatrix=False)
    A = A.tocsc() if sp.issparse(A) else sp.csc_array(A)
    meta = inspect_artifact(mtx_path, kind="mtx")
    if not meta["is_symmetric"]:
        return "nonsymmetric", meta
    # Check positive definiteness via smallest real eigenvalue (or diagonal sign)
    diag = A.diagonal()
    if np.any(diag <= 0):
        return "symmetric_indefinite", meta
    try:
        vals = spla.eigsh(A.astype(np.float64), k=1, which="SA", return_eigenvectors=False, tol=1e-4, maxiter=2000)
        if float(vals[0]) > 1e-10:
            return "spd", meta
        return "symmetric_indefinite", meta
    except Exception:
        # Dense fallback for tiny matrices (< 500)
        if A.shape[0] <= 500:
            ev = np.linalg.eigvalsh(A.toarray())
            return ("spd" if float(ev[0]) > 1e-10 else "symmetric_indefinite"), meta
        return "symmetric_indefinite", meta


def _sparse_solver_code(method: str, precond: str) -> str:
    if method == "cg":
        return """import json, sys, numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.io import mmread

A = mmread(sys.argv[1], spmatrix=False).tocsc().astype(np.float64)
b = np.asarray(json.loads(open(sys.argv[2]).read()), dtype=np.float64)
n = A.shape[0]
diag = A.diagonal()
M_inv = np.where(np.abs(diag) > 1e-12, 1.0 / diag, 1.0)
M = spla.LinearOperator((n, n), matvec=lambda v: M_inv * v)
x, info = spla.cg(A, b, rtol=1e-10, atol=0.0, maxiter=min(10000, max(2000, 10 * n)), M=M)
if info != 0 or np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-15) > 1e-7:
    x = spla.spsolve(A, b)
rel = float(np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-15))
print(json.dumps({"solution": [float(v) for v in x], "rel_residual": rel}))
"""
    if method == "gmres":
        return """import json, sys, numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.io import mmread

A = mmread(sys.argv[1], spmatrix=False).tocsc().astype(np.float64)
b = np.asarray(json.loads(open(sys.argv[2]).read()), dtype=np.float64)
n = A.shape[0]
try:
    ilu = spla.spilu(A, drop_tol=1e-4, fill_factor=15)
    M = spla.LinearOperator((n, n), matvec=ilu.solve)
    x, info = spla.gmres(A, b, rtol=1e-10, atol=0.0, restart=min(80, n), maxiter=500, M=M)
except Exception:
    x, info = np.zeros(n), 1
if info != 0 or np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-15) > 1e-7:
    x = spla.spsolve(A, b)
rel = float(np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-15))
print(json.dumps({"solution": [float(v) for v in x], "rel_residual": rel}))
"""
    # direct SuperLU spsolve (reliable for symmetric indefinite / ill-conditioned systems)
    return """import json, sys, numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.io import mmread

A = mmread(sys.argv[1], spmatrix=False).tocsc().astype(np.float64)
b = np.asarray(json.loads(open(sys.argv[2]).read()), dtype=np.float64)
x = spla.spsolve(A, b)
rel = float(np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-15))
print(json.dumps({"solution": [float(v) for v in x], "rel_residual": rel}))
"""


_MILP_SOLVER_CODE = """import json, sys, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

spec = json.loads(open(sys.argv[1]).read())
c = np.asarray(spec["c"], dtype=np.float64)
integ = np.asarray(spec["integrality"], dtype=int)
lb = np.asarray([-np.inf if b[0] is None else float(b[0]) for b in spec["bounds"]], dtype=np.float64)
ub = np.asarray([np.inf if b[1] is None else float(b[1]) for b in spec["bounds"]], dtype=np.float64)
constraints = []
if spec.get("A_ub") is not None and spec.get("b_ub") is not None:
    constraints.append(LinearConstraint(np.asarray(spec["A_ub"], dtype=np.float64), -np.inf, np.asarray(spec["b_ub"], dtype=np.float64)))
if spec.get("A_eq") is not None and spec.get("b_eq") is not None:
    beq = np.asarray(spec["b_eq"], dtype=np.float64)
    constraints.append(LinearConstraint(np.asarray(spec["A_eq"], dtype=np.float64), beq, beq))

res = milp(c, integrality=integ, bounds=Bounds(lb, ub), constraints=constraints, options={"presolve": True, "mip_rel_gap": 1e-6, "time_limit": 8.0})
if not res.success:
    raise SystemExit(f"HiGHS failed: status={res.status} msg={res.message}")
print(json.dumps({"assignment": [float(v) for v in res.x], "objective": float(res.fun), "status": int(res.status)}))
"""


def _suitesparse_specs() -> list[dict[str, Any]]:
    return [
        # Train Family 1: sparse_spd_structural (4)
        {"id": "w44b_tr_ss_bcsstk01", "split": "train", "family": "sparse_spd_structural", "matrix": "HB/bcsstk01", "method": "cg", "precond": "jacobi"},
        {"id": "w44b_tr_ss_bcsstk03", "split": "train", "family": "sparse_spd_structural", "matrix": "HB/bcsstk03", "method": "cg", "precond": "jacobi"},
        {"id": "w44b_tr_ss_bcsstk04", "split": "train", "family": "sparse_spd_structural", "matrix": "HB/bcsstk04", "method": "cg", "precond": "jacobi"},
        {"id": "w44b_tr_ss_bcsstk05", "split": "train", "family": "sparse_spd_structural", "matrix": "HB/bcsstk05", "method": "cg", "precond": "jacobi"},
        # Train Family 2: sparse_spd_thermal_fem (4)
        {"id": "w44b_tr_ss_nos1", "split": "train", "family": "sparse_spd_thermal_fem", "matrix": "HB/nos1", "method": "cg", "precond": "jacobi"},
        {"id": "w44b_tr_ss_nos4", "split": "train", "family": "sparse_spd_thermal_fem", "matrix": "HB/nos4", "method": "cg", "precond": "jacobi"},
        {"id": "w44b_tr_ss_nos5", "split": "train", "family": "sparse_spd_thermal_fem", "matrix": "HB/nos5", "method": "cg", "precond": "jacobi"},
        {"id": "w44b_tr_ss_nos6", "split": "train", "family": "sparse_spd_thermal_fem", "matrix": "HB/nos6", "method": "cg", "precond": "jacobi"},
        # Train Family 3: sparse_nonsym_pde_process (4)
        {"id": "w44b_tr_ss_pde225", "split": "train", "family": "sparse_nonsym_pde_process", "matrix": "Bai/pde225", "method": "gmres", "precond": "ilu"},
        {"id": "w44b_tr_ss_rdb200", "split": "train", "family": "sparse_nonsym_pde_process", "matrix": "Bai/rdb200", "method": "gmres", "precond": "ilu"},
        {"id": "w44b_tr_ss_sherman1", "split": "train", "family": "sparse_nonsym_pde_process", "matrix": "HB/sherman1", "method": "gmres", "precond": "ilu"},
        {"id": "w44b_tr_ss_impcol_a", "split": "train", "family": "sparse_nonsym_pde_process", "matrix": "HB/impcol_a", "method": "gmres", "precond": "ilu"},
        # Eval HELD-OUT Family 6: sparse_indefinite_electromag_acoustic (3)
        {"id": "w44b_ev_ss_bfwa62", "split": "eval", "family": "sparse_indefinite_electromag_acoustic", "matrix": "Bai/bfwa62", "method": "spsolve", "precond": "superlu_direct"},
        {"id": "w44b_ev_ss_lund_a", "split": "eval", "family": "sparse_indefinite_electromag_acoustic", "matrix": "HB/lund_a", "method": "spsolve", "precond": "superlu_direct"},
        {"id": "w44b_ev_ss_steam1", "split": "eval", "family": "sparse_indefinite_electromag_acoustic", "matrix": "HB/steam1", "method": "spsolve", "precond": "superlu_direct"},
    ]


def _miplib_specs() -> list[dict[str, Any]]:
    return [
        # Train Family 4: lp_netlib_refinery_blending (4)
        {"id": "w44b_tr_lp_avgas", "split": "train", "family": "lp_netlib_refinery_blending", "mps": "avgas.mps"},
        {"id": "w44b_tr_lp_afiro", "split": "train", "family": "lp_netlib_refinery_blending", "mps": "afiro.mps"},
        {"id": "w44b_tr_lp_adlittle", "split": "train", "family": "lp_netlib_refinery_blending", "mps": "adlittle.mps"},
        {"id": "w44b_tr_lp_israel", "split": "train", "family": "lp_netlib_refinery_blending", "mps": "israel.mps"},
        # Train Family 5: milp_network_and_scheduling (4)
        {"id": "w44b_tr_milp_small_mip", "split": "train", "family": "milp_network_and_scheduling", "mps": "small_mip.mps"},
        {"id": "w44b_tr_milp_flugpl", "split": "train", "family": "milp_network_and_scheduling", "mps": "flugpl.mps"},
        {"id": "w44b_tr_milp_egout", "split": "train", "family": "milp_network_and_scheduling", "mps": "egout.mps"},
        {"id": "w44b_tr_milp_rgn", "split": "train", "family": "milp_network_and_scheduling", "mps": "rgn.mps"},
        # Eval HELD-OUT Family 7: milp_binary_combinatorial_miplib (3)
        {"id": "w44b_ev_milp_lseu", "split": "eval", "family": "milp_binary_combinatorial_miplib", "mps": "lseu.mps"},
        {"id": "w44b_ev_milp_gt2", "split": "eval", "family": "milp_binary_combinatorial_miplib", "mps": "gt2.mps"},
        {"id": "w44b_ev_milp_p0548", "split": "eval", "family": "milp_binary_combinatorial_miplib", "mps": "p0548.mps"},
    ]


def build_track_44b_rows(
    run_tmp: Path,
    *,
    artifacts_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest SuiteSparse `.mtx` + HiGHS/MIPLIB `.mps`, inspect & solve live, return (train, eval, errors)."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    art_sub = (artifacts_dir / "track44b") if artifacts_dir is not None else None
    if art_sub is not None:
        art_sub.mkdir(parents=True, exist_ok=True)

    # --- Part 1: SuiteSparse Sparse Linear Systems ---
    for spec in _suitesparse_specs():
        tid = spec["id"]
        try:
            mtx_bytes = _fetch_suitesparse_mtx(spec["matrix"])
            fname = spec["matrix"].replace("/", "_") + ".mtx"
            with tempfile.TemporaryDirectory(prefix="w44b_ss_") as td:
                mtx_p = Path(td) / fname
                mtx_p.write_bytes(mtx_bytes)
                mat_class, summary = _classify_matrix(mtx_p)
                A = mmread(str(mtx_p), spmatrix=False).tocsc().astype(np.float64)
                n = A.shape[0]
                # Deterministic known reference solution x_ref -> b = A @ x_ref
                rng = np.random.default_rng(int(hashlib.sha256(tid.encode()).hexdigest()[:8], 16))
                x_ref = rng.standard_normal(n)
                b = (A @ x_ref).tolist()

                # Run gold solver & verify residual independently
                code = _sparse_solver_code(spec["method"], spec["precond"])
                b_p = Path(td) / "rhs.json"
                b_p.write_text(json.dumps(b), encoding="utf-8")
                s_p = Path(td) / "solve.py"
                s_p.write_text(code, encoding="utf-8")
                proc = subprocess.run(
                    [venv_python(), str(s_p), str(mtx_p), str(b_p)],
                    env=base_env(),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Gold sparse solver failed: {proc.stderr.strip()[:240]}")
                out_j = json.loads(proc.stdout.strip().splitlines()[-1])
                v = verify_sparse_linear_solution(mtx_p, b, out_j["solution"], rel_tol=1e-6)
                if not v["passed"]:
                    raise RuntimeError(f"Gold sparse residual failed: {v}")

            if art_sub is not None:
                (art_sub / fname).write_bytes(mtx_bytes)
                art_rel = f"artifacts/track44b/{fname}"
            else:
                art_rel = fname

            gold_obj = {
                "matrix_class": mat_class,
                "solver_strategy": {
                    "method": spec["method"],
                    "preconditioner": spec["precond"],
                    "rel_tol": 1e-6,
                },
                "python_code": code,
            }
            user_prompt = (
                f"### SuiteSparse Linear System Strategy & Solver: `{spec['matrix']}`\n"
                f"- Upstream collection: SuiteSparse Matrix Collection (`https://sparse.tamu.edu/MM/{spec['matrix']}.tar.gz`, license `{SUITESPARSE_LICENSE}`)\n"
                f"- Matrix family: `{spec['family']}`\n"
                f"- Workspace artifact handle: `{art_rel}`\n\n"
                f"#### `artifact.inspect('{art_rel}')` structural summary\n"
                f"```json\n{json.dumps(summary, indent=2, sort_keys=True)}\n```\n\n"
                f"Classify the matrix structure (`spd`, `symmetric_indefinite`, or `nonsymmetric`), select an "
                f"appropriate solver and preconditioner (`cg`+`jacobi`, `gmres`+`ilu`, or `spsolve`+`superlu_direct`), "
                f"and provide a Python script using `scipy.io.mmread` and `scipy.sparse.linalg` that solves `A x = b` "
                f"to relative residual `||Ax - b||_2 / ||b||_2 <= 1e-6`."
            )
            verifier = {
                "kind": VERIFIER_KIND_44B_SPARSE,
                "expected_matrix_class": mat_class,
                "rel_tol": 1e-6,
                "mtx_filename": fname,
                "mtx_gz_b64": encode_bytes_gz_b64(mtx_bytes),
                "rhs": [round(float(val), 12) for val in b],
                "artifact_rel": art_rel,
            }
            metadata = {
                "oss_repo": SUITESPARSE_REPO,
                "oss_subpath": f"MM/{spec['matrix']}.mtx",
                "oss_license": SUITESPARSE_LICENSE,
                "matrix_name": spec["matrix"],
                "matrix_class": mat_class,
                "shape": summary["shape"],
                "nnz": summary["nnz"],
                "gold_rel_residual": v["rel_residual"],
                "artifact_rel": art_rel,
            }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44B,
                family=spec["family"],
                language="python",
                system_prompt=_SYSTEM_PROMPT_SPARSE,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata=metadata,
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # --- Part 2: MIPLIB / HiGHS `.mps` Optimization ---
    try:
        highs_dir, highs_sha = ensure_repo_cloned_in(
            run_tmp,
            HIGHS_REPO,
            sparse_paths=("check/instances/*.mps", "LICENSE.txt"),
        )
    except Exception as exc:
        errors.append({"task_id": "w44b_highs_clone", "error": f"{type(exc).__name__}: {exc}"})
        return train_rows, eval_rows, errors

    for spec in _miplib_specs():
        tid = spec["id"]
        try:
            mps_name = spec["mps"]
            mps_p = highs_dir / "check/instances" / mps_name
            if not mps_p.is_file():
                raise FileNotFoundError(f"Missing HiGHS MPS instance: {mps_name}")
            mps_bytes = mps_p.read_bytes()
            summary = inspect_artifact(mps_p, kind="mps")
            parsed = parse_mps_to_spec(mps_p)

            n_int = sum(parsed["integrality"])
            n_vars = len(parsed["c"])
            if n_int == 0:
                pclass = "continuous_lp"
            elif n_int == n_vars:
                pclass = "pure_binary_mip"
            else:
                pclass = "mixed_integer_mip"

            with tempfile.TemporaryDirectory(prefix="w44b_mip_") as td:
                spec_p = Path(td) / "spec.json"
                spec_p.write_text(json.dumps(parsed), encoding="utf-8")
                s_p = Path(td) / "solve.py"
                s_p.write_text(_MILP_SOLVER_CODE, encoding="utf-8")
                proc = subprocess.run(
                    [venv_python(), str(s_p), str(spec_p)],
                    env=base_env(),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Gold MILP solver failed: {proc.stderr.strip()[:240]}")
                out_j = json.loads(proc.stdout.strip().splitlines()[-1])
                ref_obj = float(out_j["objective"])
                v = verify_milp_solution(
                    c=parsed["c"],
                    A_ub=parsed["A_ub"],
                    b_ub=parsed["b_ub"],
                    A_eq=parsed["A_eq"],
                    b_eq=parsed["b_eq"],
                    bounds=[(b[0], b[1]) for b in parsed["bounds"]],
                    integrality=parsed["integrality"],
                    assignment=out_j["assignment"],
                    reference_objective=ref_obj,
                    sense="min",
                    feas_tol=1e-6,
                    rel_gap_tol=1e-4,
                )
                if not v["passed"]:
                    raise RuntimeError(f"Gold MILP verification failed: {v}")

            if art_sub is not None:
                (art_sub / mps_name).write_bytes(mps_bytes)
                art_rel = f"artifacts/track44b/{mps_name}"
            else:
                art_rel = mps_name

            gold_obj = {
                "problem_class": pclass,
                "solver_strategy": {
                    "presolve": True,
                    "mip_rel_gap": 1e-6,
                    "time_limit_s": 8.0,
                },
                "expected_objective": round(ref_obj, 6),
                "python_code": _MILP_SOLVER_CODE,
            }
            user_prompt = (
                f"### MIPLIB / HiGHS Optimization Strategy & Solver: `{mps_name}`\n"
                f"- Upstream source: `{HIGHS_REPO}` (`check/instances/{mps_name}`, commit `{highs_sha[:12]}`, license `{HIGHS_LICENSE}`)\n"
                f"- Problem family: `{spec['family']}`\n"
                f"- Workspace artifact handle: `{art_rel}`\n\n"
                f"#### `artifact.inspect('{art_rel}')` structural summary\n"
                f"```json\n{json.dumps(summary, indent=2, sort_keys=True)}\n```\n\n"
                f"Classify the optimization problem (`continuous_lp`, `mixed_integer_mip`, or `pure_binary_mip`), "
                f"select HiGHS solver options (`presolve`, `mip_rel_gap`, `time_limit_s`), predict the optimal "
                f"minimization objective, and provide a Python solver using `scipy.optimize.milp` that passes "
                f"independent constraint feasibility, integrality, and optimality-gap (`<= 1e-4`) verification."
            )
            verifier = {
                "kind": VERIFIER_KIND_44B_MILP,
                "expected_problem_class": pclass,
                "reference_objective": ref_obj,
                "feas_tol": 1e-6,
                "rel_gap_tol": 1e-4,
                "mps_filename": mps_name,
                "mps_gz_b64": encode_bytes_gz_b64(mps_bytes),
                "artifact_rel": art_rel,
            }
            metadata = {
                "oss_repo": HIGHS_REPO,
                "oss_commit": highs_sha,
                "oss_subpath": f"check/instances/{mps_name}",
                "oss_license": HIGHS_LICENSE,
                "problem_class": pclass,
                "num_vars": n_vars,
                "num_integer_vars": n_int,
                "num_constraints": summary["num_constraints"],
                "reference_objective": round(ref_obj, 6),
                "artifact_rel": art_rel,
            }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44B,
                family=spec["family"],
                language="python",
                system_prompt=_SYSTEM_PROMPT_MILP,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=verifier,
                metadata=metadata,
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def verify_track_44b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live independent verification via `verify_sparse_linear_solution` or `verify_milp_solution`."""
    raw = pred_text if pred_text is not None else get_gold_text(row)
    try:
        pred = extract_json_block(raw)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict) or not isinstance(pred.get("python_code"), str):
        return {"passed": False, "error": "missing_python_code"}

    ver = row["verifier"]
    kind = ver["kind"]

    if kind == VERIFIER_KIND_44B_SPARSE:
        if pred.get("matrix_class") != ver["expected_matrix_class"]:
            return {
                "passed": False,
                "error": f"matrix_class_mismatch:{pred.get('matrix_class')}!={ver['expected_matrix_class']}",
            }
        mtx_bytes = decode_bytes_gz_b64(ver["mtx_gz_b64"])
        with tempfile.TemporaryDirectory(prefix="w44b_vss_") as td:
            mtx_p = Path(td) / ver["mtx_filename"]
            mtx_p.write_bytes(mtx_bytes)
            b_p = Path(td) / "rhs.json"
            b_p.write_text(json.dumps(ver["rhs"]), encoding="utf-8")
            s_p = Path(td) / "solve.py"
            s_p.write_text(pred["python_code"], encoding="utf-8")
            proc = subprocess.run(
                [venv_python(), str(s_p), str(mtx_p), str(b_p)],
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0:
                return {"passed": False, "error": f"solver_exit:{proc.returncode}:{proc.stderr.strip()[:200]}"}
            try:
                out_j = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception as exc:
                return {"passed": False, "error": f"solver_stdout_json_error:{exc}"}
            v = verify_sparse_linear_solution(mtx_p, ver["rhs"], out_j.get("solution") or [], rel_tol=ver["rel_tol"])
            return {
                "passed": bool(v["passed"]),
                "rel_residual": v.get("rel_residual"),
                "error": "" if v["passed"] else f"residual_too_high:{v.get('rel_residual')}",
            }

    if kind == VERIFIER_KIND_44B_MILP:
        if pred.get("problem_class") != ver["expected_problem_class"]:
            return {
                "passed": False,
                "error": f"problem_class_mismatch:{pred.get('problem_class')}!={ver['expected_problem_class']}",
            }
        exp_obj = pred.get("expected_objective")
        ref_obj = float(ver["reference_objective"])
        if not isinstance(exp_obj, (int, float)) or abs(float(exp_obj) - ref_obj) > 1e-3 * max(abs(ref_obj), 1.0):
            return {"passed": False, "error": f"expected_objective_mismatch:{exp_obj}!={ref_obj}"}

        mps_bytes = decode_bytes_gz_b64(ver["mps_gz_b64"])
        with tempfile.TemporaryDirectory(prefix="w44b_vmip_") as td:
            mps_p = Path(td) / ver["mps_filename"]
            mps_p.write_bytes(mps_bytes)
            parsed = parse_mps_to_spec(mps_p)
            spec_p = Path(td) / "spec.json"
            spec_p.write_text(json.dumps(parsed), encoding="utf-8")
            s_p = Path(td) / "solve.py"
            s_p.write_text(pred["python_code"], encoding="utf-8")
            proc = subprocess.run(
                [venv_python(), str(s_p), str(spec_p)],
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0:
                return {"passed": False, "error": f"milp_exit:{proc.returncode}:{proc.stderr.strip()[:200]}"}
            try:
                out_j = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception as exc:
                return {"passed": False, "error": f"milp_stdout_json_error:{exc}"}
            v = verify_milp_solution(
                c=parsed["c"],
                A_ub=parsed["A_ub"],
                b_ub=parsed["b_ub"],
                A_eq=parsed["A_eq"],
                b_eq=parsed["b_eq"],
                bounds=[(b[0], b[1]) for b in parsed["bounds"]],
                integrality=parsed["integrality"],
                assignment=out_j.get("assignment") or [],
                reference_objective=ref_obj,
                sense="min",
                feas_tol=float(ver["feas_tol"]),
                rel_gap_tol=float(ver["rel_gap_tol"]),
            )
            return {
                "passed": bool(v["passed"]),
                "feasible": v.get("feasible"),
                "objective": v.get("objective"),
                "rel_gap": v.get("rel_gap"),
                "error": "" if v["passed"] else f"milp_verify_failed:{v.get('violations')}:gap={v.get('rel_gap')}",
            }

    return {"passed": False, "error": f"unknown_44b_kind:{kind}"}


def make_track_44b_negatives(row: dict[str, Any]) -> dict[str, str]:
    gold = extract_json_block(get_gold_text(row))
    kind = row["verifier"]["kind"]
    negs: dict[str, str] = {}

    if kind == VERIFIER_KIND_44B_SPARSE:
        # 1. Wrong matrix_class diagnosis
        n1 = copy.deepcopy(gold)
        n1["matrix_class"] = "nonsymmetric" if n1["matrix_class"] != "nonsymmetric" else "spd"
        negs["wrong_matrix_class"] = format_json_gold(n1)

        # 2. Zero/unconverged solver vector -> residual = 1.0 >> 1e-6
        n2 = copy.deepcopy(gold)
        n2["python_code"] = (
            "import json, sys\n"
            "b = json.loads(open(sys.argv[2]).read())\n"
            "print(json.dumps({'solution': [0.0]*len(b), 'rel_residual': 1.0}))\n"
        )
        negs["unconverged_zero_solution"] = format_json_gold(n2)

        # 3. Perturbed inaccurate solution (rel_residual >> 1e-6)
        n3 = copy.deepcopy(gold)
        n3["python_code"] = (
            "import json, sys\n"
            "b = json.loads(open(sys.argv[2]).read())\n"
            "print(json.dumps({'solution': [1.0]*len(b), 'rel_residual': 0.5}))\n"
        )
        negs["wrong_constant_solution"] = format_json_gold(n3)
    else:
        # 1. Wrong problem_class
        n1 = copy.deepcopy(gold)
        n1["problem_class"] = "continuous_lp" if n1["problem_class"] != "continuous_lp" else "pure_binary_mip"
        negs["wrong_problem_class"] = format_json_gold(n1)

        # 2. Wrong expected objective
        n2 = copy.deepcopy(gold)
        n2["expected_objective"] = float(n2["expected_objective"]) + 9999.5
        negs["wrong_objective"] = format_json_gold(n2)

        # 3. Infeasible/fractional assignment violating constraints or integrality
        n3 = copy.deepcopy(gold)
        n3["python_code"] = (
            "import json, sys\n"
            "spec = json.loads(open(sys.argv[1]).read())\n"
            "print(json.dumps({'assignment': [0.37]*len(spec['c']), 'objective': 0.0, 'status': 0}))\n"
        )
        negs["infeasible_fractional_assignment"] = format_json_gold(n3)

    return negs
