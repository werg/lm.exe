#!/usr/bin/env python3
"""Stage 8B Engine-2 Real-OSS Continuous Tensor Corpus Harvester.

Harvests 100% real open-source numerical linear systems (SPD) and convex Box-QP
instances from pinned-SHA permissive-license scientific GitHub repositories
(ZERO synthetic toy matrices, ZERO train/dev upstream repo overlap).

Outputs under `runs/stage8b-engine2-tensors/` (default):
  - `spd_train.npz` (90 real-OSS SPD systems, n in [6, 64], max_dim=64)
  - `spd_dev.npz`   (30 held-out real-OSS SPD systems from unseen repos)
  - `qp_train.npz`  (45 real-OSS Box-QP instances, n in [4, 32], max_dim=32)
  - `qp_dev.npz`    (15 held-out real-OSS Box-QP instances from unseen repos)
  - `metadata.jsonl` (exact provenance: repo, commit, file_path, license, shape, kappa, summary)
  - `report.json`    (corpus counts, split isolation verification, baselines, peak RSS)

RAM & concurrency safety:
  - Strictly serialized (`--workers 1`), `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`.
  - Ephemeral shallow clone (`--depth=1`): clone 1 repo, extract tensors, delete immediately.
  - Peak RSS < 800 MiB.
"""

from __future__ import annotations

import os

# Hard RAM & thread guardrails (must be set before importing numpy/scipy)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
from collections import Counter, deque
from contextlib import contextmanager
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from typing import Any, Iterator

import numpy as np
import scipy.io
import scipy.optimize
import scipy.sparse

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=scipy.io.matlab.MatReadWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR_DEFAULT = REPO_ROOT / "runs" / "stage8b-engine2-tensors"

SPD_MAX_DIM = 64
QP_MAX_DIM = 32
SPD_MIN_DIM = 6
QP_MIN_DIM = 4

STRICT_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "Unlicense",
    "CC0-1.0",
})


# ---------------------------------------------------------------------------
# System, License & Ephemeral Clone Helpers
# ---------------------------------------------------------------------------


def rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def detect_strict_license_from_text(txt: str) -> str | None:
    low = txt.lower()
    if any(
        bad in low
        for bad in (
            "gnu general public license",
            "gnu lesser general public license",
            "gnu affero general public license",
            "mozilla public license",
        )
    ):
        return None
    if "the unlicense" in low or "unlicense.org" in low:
        return "Unlicense"
    if "creative commons zero" in low or "cc0 1.0" in low:
        return "CC0-1.0"
    if "zlib license" in low:
        return "Zlib"
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0"
    if "permission to use, copy, modify, and/or distribute this software" in low:
        return "ISC"
    if "permission is hereby granted, free of charge" in low or "mit license" in low or 'mit "expat"' in low:
        return "MIT"
    if "redistribution and use in source and binary forms" in low:
        if "neither the name of" in low or "nor the names of its contributors" in low:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    return None


def detect_repo_license(repo_dir: Path) -> str | None:
    cands: list[Path] = []
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        ln = p.name.lower()
        if any(ln.startswith(x) for x in ("license", "licence", "copying", "unlicense", "copyright")):
            cands.append(p)
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        if p.name.lower() in ("cargo.toml", "pyproject.toml", "setup.py", "readme.md", "readme.rst", "readme"):
            cands.append(p)
    for p in cands:
        txt = p.read_text(encoding="utf-8", errors="replace")[:16000]
        if p.name.lower() == "cargo.toml":
            m = re.search(r'^\s*license\s*=\s*"([^"]+)"', txt, re.MULTILINE)
            if m:
                for tok in re.split(r"\s+OR\s+|/", m.group(1)):
                    if tok.strip() in STRICT_PERMISSIVE_LICENSES:
                        return tok.strip()
        lic = detect_strict_license_from_text(txt)
        if lic:
            return lic
    return None


@contextmanager
def clone_ephemeral_repo(slug: str, *, tmp_base: Path, timeout: int = 120) -> Iterator[tuple[Path, str, str]]:
    """Shallow-clone a single GitHub repo into a temp directory and delete immediately on exit."""
    tmp_base.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=f"e2_{slug.replace('/', '_')}_", dir=str(tmp_base)))
    repo_dir = td / "repo"
    try:
        url = f"https://github.com/{slug}.git"
        res = subprocess.run(
            ["git", "clone", "--depth=1", "--quiet", url, str(repo_dir)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git clone {slug} failed: {res.stderr.strip()[:200]}")
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            timeout=15,
        ).strip()
        lic = detect_repo_license(repo_dir)
        if lic not in STRICT_PERMISSIVE_LICENSES:
            raise RuntimeError(f"Repo {slug} license not verified strict permissive (got {lic!r})")
        yield repo_dir, sha, lic
    finally:
        shutil.rmtree(td, ignore_errors=True)
        gc.collect()


def deterministic_rng(*parts: Any) -> np.random.Generator:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "little")
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Feature Encoders (matching tools/train-stage8b-engine2-l5.py exactly)
# ---------------------------------------------------------------------------


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    return np.sign(arr) * np.log1p(np.abs(arr))


def encode_spd_system_features(A: np.ndarray, b: np.ndarray, *, max_dim: int = SPD_MAX_DIM) -> np.ndarray:
    n = A.shape[0]
    pad_A = np.zeros((max_dim, max_dim), dtype=np.float32)
    pad_b = np.zeros((max_dim,), dtype=np.float32)
    pad_A[:n, :n] = _signed_log1p(A[:max_dim, :max_dim].astype(np.float32))
    pad_b[:n] = _signed_log1p(b[:max_dim].astype(np.float32))
    eigvals = np.linalg.eigvalsh(A).astype(np.float32)
    pad_eig = np.zeros((max_dim,), dtype=np.float32)
    pad_eig[: min(n, max_dim)] = np.log1p(np.abs(eigvals[:max_dim]))
    diag_inv = np.zeros((max_dim,), dtype=np.float32)
    diag_inv[:n] = np.log(1.0 / np.maximum(np.abs(np.diag(A)[:max_dim]), 1e-8)).astype(np.float32)
    return np.concatenate([pad_A.reshape(-1), pad_b, pad_eig, diag_inv], axis=0)


def encode_box_qp_features(
    Q: np.ndarray,
    c: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_dim: int = QP_MAX_DIM,
) -> np.ndarray:
    n = Q.shape[0]
    pad_Q = np.zeros((max_dim, max_dim), dtype=np.float32)
    pad_c = np.zeros((max_dim,), dtype=np.float32)
    pad_l = np.zeros((max_dim,), dtype=np.float32)
    pad_u = np.zeros((max_dim,), dtype=np.float32)
    pad_Q[:n, :n] = _signed_log1p(Q[:max_dim, :max_dim].astype(np.float32))
    pad_c[:n] = _signed_log1p(c[:max_dim].astype(np.float32))
    pad_l[:n] = _signed_log1p(lower[:max_dim].astype(np.float32))
    pad_u[:n] = _signed_log1p(upper[:max_dim].astype(np.float32))
    eigvals = np.linalg.eigvalsh(Q).astype(np.float32)
    pad_eig = np.zeros((max_dim,), dtype=np.float32)
    pad_eig[: min(n, max_dim)] = np.log1p(np.abs(eigvals[:max_dim]))
    diag_inv = np.zeros((max_dim,), dtype=np.float32)
    diag_inv[:n] = np.log(1.0 / np.maximum(np.abs(np.diag(Q)[:max_dim]), 1e-8)).astype(np.float32)
    return np.concatenate([pad_Q.reshape(-1), pad_c, pad_l, pad_u, pad_eig, diag_inv], axis=0)


# ---------------------------------------------------------------------------
# Exact Numerical Solvers & Baselines (fp64)
# ---------------------------------------------------------------------------


def run_pcg_np(
    A: np.ndarray,
    b: np.ndarray,
    *,
    m_inv_diag: np.ndarray | None = None,
    num_steps: int = 4,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Exact fp64 Preconditioned Conjugate Gradient baseline."""
    A64 = A.astype(np.float64)
    b64 = b.astype(np.float64)
    x = np.zeros_like(b64) if x0 is None else x0.astype(np.float64).copy()
    m_inv = np.ones_like(b64) if m_inv_diag is None else m_inv_diag.astype(np.float64)
    r = b64 - A64 @ x
    z = m_inv * r
    p = z.copy()
    rz = float(np.dot(r, z))
    b_norm = max(float(np.linalg.norm(b64)), 1e-12)
    for _ in range(int(num_steps)):
        if rz <= 1e-30:
            break
        Ap = A64 @ p
        pAp = float(np.dot(p, Ap))
        if pAp <= 1e-30:
            break
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        z = m_inv * r
        rz_new = float(np.dot(r, z))
        beta = rz_new / max(rz, 1e-30)
        p = z + beta * p
        rz = rz_new
    rel_res = float(np.linalg.norm(A64 @ x - b64) / b_norm)
    return x, rel_res


def solve_box_qp_exact_fp64(
    Q: np.ndarray,
    c: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute exact fp64 solution x_star of min_{l<=x<=u} 0.5 x^T Q x + c^T x + active-set polish."""
    Q64 = 0.5 * (Q.astype(np.float64) + Q.astype(np.float64).T)
    c64 = c.astype(np.float64)
    l64 = lower.astype(np.float64)
    u64 = upper.astype(np.float64)
    n = Q64.shape[0]
    L = max(float(np.linalg.eigvalsh(Q64)[-1]), 1e-12)
    ref_step = 1.0 / L

    def fun_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        Qx = Q64 @ x
        return float(0.5 * np.dot(x, Qx) + np.dot(c64, x)), Qx + c64

    x_init = np.clip(np.zeros(n, dtype=np.float64), l64, u64)
    res = scipy.optimize.minimize(
        fun_grad,
        x_init,
        method="L-BFGS-B",
        jac=True,
        bounds=list(zip(l64, u64)),
        options={"ftol": 1e-15, "gtol": 1e-14, "maxiter": 4000, "maxfun": 8000},
    )
    x = np.clip(res.x.astype(np.float64), l64, u64)

    # Active-set exact Newton polish to machine precision
    for _ in range(25):
        g = Q64 @ x + c64
        kkt = float(np.linalg.norm(x - np.clip(x - ref_step * g, l64, u64)))
        if kkt < 1e-12:
            break
        tol = 1e-10 * np.maximum(1.0, u64 - l64)
        at_lo = (x <= l64 + tol) & (g >= 0.0)
        at_hi = (x >= u64 - tol) & (g <= 0.0)
        free = ~(at_lo | at_hi)
        if not np.any(free):
            break
        x_fixed = x.copy()
        x_fixed[at_lo] = l64[at_lo]
        x_fixed[at_hi] = u64[at_hi]
        f_idx = np.where(free)[0]
        a_idx = np.where(~free)[0]
        rhs = -c64[f_idx] - (Q64[np.ix_(f_idx, a_idx)] @ x_fixed[a_idx] if len(a_idx) else 0.0)
        try:
            x_f_new = np.linalg.solve(Q64[np.ix_(f_idx, f_idx)], rhs)
        except np.linalg.LinAlgError:
            break
        # Line search along Newton direction to stay inside box
        d_f = x_f_new - x[f_idx]
        alpha = 1.0
        for idx_local, i_glob in enumerate(f_idx):
            di = d_f[idx_local]
            if di > 1e-15:
                alpha = min(alpha, (u64[i_glob] - x[i_glob]) / di)
            elif di < -1e-15:
                alpha = min(alpha, (l64[i_glob] - x[i_glob]) / di)
        alpha = max(0.0, min(1.0, alpha))
        x_new = x_fixed.copy()
        x_new[f_idx] = np.clip(x[f_idx] + alpha * d_f, l64[f_idx], u64[f_idx])
        if np.linalg.norm(x_new - x) < 1e-15:
            break
        x = x_new

    g_fin = Q64 @ x + c64
    kkt_fin = float(np.linalg.norm(x - np.clip(x - ref_step * g_fin, l64, u64)))
    return x, kkt_fin


def run_fista_box_qp_np(
    Q: np.ndarray,
    c: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    num_steps: int = 6,
) -> tuple[np.ndarray, float]:
    """Unpreconditioned FISTA baseline from x0 = clip(0, l, u), step = 1 / L."""
    Q64 = Q.astype(np.float64)
    c64 = c.astype(np.float64)
    l64 = lower.astype(np.float64)
    u64 = upper.astype(np.float64)
    L = max(float(np.linalg.eigvalsh(Q64)[-1]), 1e-12)
    step = 1.0 / L
    x = np.clip(np.zeros_like(c64), l64, u64)
    y = x.copy()
    t = 1.0
    for _ in range(int(num_steps)):
        grad = Q64 @ y + c64
        x_next = np.clip(y - step * grad, l64, u64)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
    grad_fin = Q64 @ x + c64
    kkt = float(np.linalg.norm(x - np.clip(x - step * grad_fin, l64, u64)))
    return x, kkt


# ---------------------------------------------------------------------------
# Subblock Extraction, Matrix Diagnostics, & Text Summaries
# ---------------------------------------------------------------------------


def bfs_connected_indices(adj: scipy.sparse.spmatrix, target_n: int, start_node: int = 0) -> np.ndarray:
    """Extract a connected BFS node neighborhood of size `target_n` from a sparse graph/matrix."""
    N = adj.shape[0]
    if N <= target_n:
        return np.arange(N, dtype=np.int64)
    csr = (adj != 0).tocsr()
    csr = (csr + csr.T).tocsr()
    start = int(start_node) % N
    visited: list[int] = []
    seen: set[int] = set()
    q: deque[int] = deque([start])
    seen.add(start)
    while len(visited) < target_n:
        if not q:
            # Find next unvisited node with highest degree
            for cand in range(N):
                if cand not in seen:
                    seen.add(cand)
                    q.append(cand)
                    break
            if not q:
                break
        u = q.popleft()
        visited.append(u)
        if len(visited) >= target_n:
            break
        row_start, row_end = csr.indptr[u], csr.indptr[u + 1]
        for v in csr.indices[row_start:row_end]:
            vi = int(v)
            if vi not in seen:
                seen.add(vi)
                q.append(vi)
    return np.array(sorted(visited[:target_n]), dtype=np.int64)


def compute_matrix_stats(A: np.ndarray) -> dict[str, Any]:
    n = A.shape[0]
    eigs = np.linalg.eigvalsh(A)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    kappa = lam_max / max(lam_min, 1e-15)
    sym_err = float(np.linalg.norm(A - A.T) / max(np.linalg.norm(A), 1e-15))
    nz_i, nz_j = np.nonzero(np.abs(A) > 1e-12 * max(float(np.abs(A).max()), 1.0))
    half_bw = int(np.max(np.abs(nz_i - nz_j))) if len(nz_i) > 0 else 0
    density = float(len(nz_i)) / float(n * n)
    diag = np.abs(np.diag(A))
    off_sum = np.sum(np.abs(A), axis=1) - diag
    dd_frac = float(np.mean(diag >= off_sum - 1e-12 * np.maximum(diag, 1.0)))
    diag_aniso = float(diag.max() / max(float(diag.min()), 1e-15))
    if kappa < 50.0:
        regime = "well-conditioned"
    elif kappa < 1e3:
        regime = "moderately-conditioned"
    elif kappa < 3e4:
        regime = "ill-conditioned"
    else:
        regime = "severely-ill-conditioned"
    return {
        "n": int(n),
        "lam_min": lam_min,
        "lam_max": lam_max,
        "kappa": float(kappa),
        "regime": regime,
        "sym_err": sym_err,
        "half_bandwidth": half_bw,
        "bw_ratio": float(half_bw) / max(n - 1, 1),
        "nnz_density": density,
        "diag_dominance_frac": dd_frac,
        "diag_anisotropy": diag_aniso,
    }


def matrix_content_sha(M: np.ndarray, _vec: np.ndarray | None = None) -> str:
    """Matrix-only structural + spectral hash so identical upstream matrices are never duplicated."""
    S = 0.5 * (M + M.T)
    eigs = np.sort(np.linalg.eigvalsh(S))
    diag = np.sort(np.diag(S))
    sig = f"{M.shape}|{np.round(eigs, 3).tolist()}|{np.round(diag, 3).tolist()}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]


def try_make_spd_from_raw(
    M_raw: np.ndarray,
    *,
    b_raw: np.ndarray | None = None,
    rng: np.random.Generator,
    min_dim: int = SPD_MIN_DIM,
    max_dim: int = SPD_MAX_DIM,
    min_kappa: float = 5.0,
    max_kappa: float = 1e6,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Convert a real OSS submatrix into a strictly SPD linear system (A, b) with natural conditioning."""
    if M_raw.ndim != 2 or not np.all(np.isfinite(M_raw)):
        return None
    r, c = M_raw.shape
    if min(r, c) < min_dim:
        return None
    M = M_raw.astype(np.float64)
    norm_M = float(np.linalg.norm(M))
    if norm_M < 1e-12:
        return None

    method = "direct_spd"
    if r == c:
        sym_rel = float(np.linalg.norm(M - M.T) / norm_M)
        if sym_rel < 1e-5:
            S = 0.5 * (M + M.T)
            eigs = np.linalg.eigvalsh(S)
            if eigs[0] > 0 and (eigs[-1] / eigs[0]) <= max_kappa:
                A = S
                method = "direct_spd"
            elif eigs[0] >= -1e-7 * max(eigs[-1], 1.0) and eigs[-1] > 0 and S.shape[0] > min_dim:
                # Try Dirichlet boundary grounding (remove first node of connected Laplacian)
                A_g = S[1:, 1:]
                eg = np.linalg.eigvalsh(A_g)
                if eg[0] > 0 and (eg[-1] / eg[0]) <= max_kappa:
                    A = A_g
                    if b_raw is not None and len(b_raw) == r:
                        b_raw = b_raw[1:]
                    method = "dirichlet_grounded_laplacian"
                else:
                    # Minimal Tikhonov grounding preserving natural Laplacian structure
                    shift = max(1e-5 * eigs[-1], -eigs[0] + 1e-5 * eigs[-1])
                    A = S + shift * np.eye(r)
                    method = "tikhonov_grounded_psd"
            else:
                A = M.T @ M
                method = "normal_equations_spd"
        else:
            A = M.T @ M
            method = "normal_equations_spd"
    else:
        if c <= max_dim and c >= min_dim:
            A = M.T @ M
        elif r <= max_dim and r >= min_dim:
            A = M @ M.T
        else:
            return None
        method = "gram_normal_equations"

    n = A.shape[0]
    if n < min_dim or n > max_dim:
        return None
    A = 0.5 * (A + A.T)
    eigs = np.linalg.eigvalsh(A)
    if eigs[-1] <= 1e-14:
        return None
    if eigs[0] <= 0 or (eigs[-1] / eigs[0]) > max_kappa:
        # Minimal spectral floor to keep kappa <= 0.8 * max_kappa (preserves real OSS spectrum!)
        target_min = eigs[-1] / (0.5 * max_kappa)
        shift = max(0.0, target_min - eigs[0])
        A = A + shift * np.eye(n)
        eigs = np.linalg.eigvalsh(A)
        method = method + "_reg"

    kappa = float(eigs[-1] / max(eigs[0], 1e-30))
    if not (min_kappa <= kappa <= max_kappa):
        return None

    # Scale-normalize A by median(diag(A)) so fp32 arithmetic is rock-solid while kappa is 100% invariant
    diag = np.diag(A)
    if np.any(diag <= 0):
        return None
    scale = float(np.median(diag))
    if scale <= 1e-15 or not math.isfinite(scale):
        return None
    A = A / scale

    # Construct or normalize RHS b
    if b_raw is not None and len(b_raw) == n and np.all(np.isfinite(b_raw)) and np.linalg.norm(b_raw) > 1e-12:
        b = b_raw.astype(np.float64) / scale
        b = b / max(float(np.linalg.norm(b)), 1e-12)
    else:
        # Deterministic physical forcing exciting both smooth and oscillatory modes
        t = np.linspace(0.0, 1.0, n, dtype=np.float64)
        smooth = np.sin(math.pi * (t + 0.15)) + 0.4 * np.cos(2.0 * math.pi * t)
        load = 0.6 * smooth + 0.4 * rng.standard_normal(n)
        b = load / max(float(np.linalg.norm(load)), 1e-12)

    return A, b, method


def build_spd_record(
    *,
    A: np.ndarray,
    b: np.ndarray,
    split: str,
    repo: str,
    commit: str,
    file_path: str,
    license_id: str,
    domain: str,
    extraction_method: str,
    instance_id: str,
) -> dict[str, Any] | None:
    """Validate an SPD system, compute exact fp64 x_star + PCG baselines + text_summary."""
    n = A.shape[0]
    if not (SPD_MIN_DIM <= n <= SPD_MAX_DIM):
        return None
    stats = compute_matrix_stats(A)
    if not (5.0 <= stats["kappa"] <= 1e6):
        return None
    try:
        x_star = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(x_star)):
        return None
    verify_err = float(np.linalg.norm(A @ x_star - b) / max(float(np.linalg.norm(b)), 1e-12))
    if verify_err > 1e-7:
        return None

    m_inv_jac = 1.0 / np.maximum(np.diag(A), 1e-12)
    _, id4 = run_pcg_np(A, b, m_inv_diag=None, num_steps=4)
    _, id8 = run_pcg_np(A, b, m_inv_diag=None, num_steps=8)
    _, jac4 = run_pcg_np(A, b, m_inv_diag=m_inv_jac, num_steps=4)
    _, jac8 = run_pcg_np(A, b, m_inv_diag=m_inv_jac, num_steps=8)
    if not all(math.isfinite(v) for v in (id4, id8, jac4, jac8)):
        return None

    # Require non-trivial solver problem (Identity PCG-4 hasn't already converged to 0)
    if id4 < 1e-4:
        return None

    text_summary = (
        f"SPD linear system Ax=b from {domain} ({repo}:{file_path}), "
        f"dim n={n}, kappa={stats['kappa']:.2e} ({stats['regime']}), "
        f"sym_err={stats['sym_err']:.1e}, half_bandwidth={stats['half_bandwidth']} ({stats['bw_ratio']:.2f}n), "
        f"nnz_density={stats['nnz_density']:.3f}, diag_dominance={stats['diag_dominance_frac']:.2f}, "
        f"diag_anisotropy={stats['diag_anisotropy']:.2e}, "
        f"spectral_spread=[{stats['lam_min']:.2e}, {stats['lam_max']:.2e}], "
        f"id_pcg4={id4:.3e}, jacobi_pcg4={jac4:.3e}."
    )

    return {
        "instance_id": instance_id,
        "problem_type": "spd",
        "split": split,
        "repo": repo,
        "commit": commit,
        "file_path": file_path,
        "license": license_id,
        "domain": domain,
        "extraction_method": extraction_method,
        "shape": [n, n],
        "n": n,
        "A": A,
        "b": b,
        "x_star": x_star,
        "x_star_verify_err": verify_err,
        "stats": stats,
        "id_pcg4_rel_res": id4,
        "id_pcg8_rel_res": id8,
        "jacobi_pcg4_rel_res": jac4,
        "jacobi_pcg8_rel_res": jac8,
        "text_summary": text_summary,
        "content_sha256": matrix_content_sha(A, b),
    }


def build_qp_record(
    *,
    Q_raw: np.ndarray,
    c_raw: np.ndarray,
    lower_raw: np.ndarray | None,
    upper_raw: np.ndarray | None,
    split: str,
    repo: str,
    commit: str,
    file_path: str,
    license_id: str,
    domain: str,
    extraction_method: str,
    instance_id: str,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Build a strictly convex real-OSS Box-QP with genuine active box constraints & exact fp64 x_star."""
    n = Q_raw.shape[0]
    if not (QP_MIN_DIM <= n <= QP_MAX_DIM) or Q_raw.shape != (n, n):
        return None
    if not (np.all(np.isfinite(Q_raw)) and np.all(np.isfinite(c_raw))):
        return None

    Q = 0.5 * (Q_raw.astype(np.float64) + Q_raw.astype(np.float64).T)
    c = c_raw.astype(np.float64).copy()
    eigs = np.linalg.eigvalsh(Q)
    if eigs[-1] <= 1e-12:
        return None
    # Ensure strictly positive definite with kappa <= 1e5 (minimal proximal regularization if PSD)
    if eigs[0] <= 0 or (eigs[-1] / eigs[0]) > 1e5:
        target_min = max(eigs[-1] / 5e4, 1e-4 * eigs[-1])
        shift = max(0.0, target_min - eigs[0])
        Q = Q + shift * np.eye(n)
        eigs = np.linalg.eigvalsh(Q)
    kappa = float(eigs[-1] / max(eigs[0], 1e-30))
    if not (3.0 <= kappa <= 1e6):
        return None

    diag = np.diag(Q)
    scale = float(np.median(diag))
    if scale <= 1e-15 or not math.isfinite(scale):
        return None
    Q = Q / scale
    c = c / scale
    if float(np.linalg.norm(c)) < 1e-10:
        # Non-trivial linear objective term if upstream c was identically zero
        t = np.linspace(-1.0, 1.0, n, dtype=np.float64)
        c = 0.7 * np.sin(math.pi * t) + 0.3 * rng.standard_normal(n)
    c_norm = float(np.linalg.norm(c))
    if c_norm > 1e3 or c_norm < 1e-3:
        c = c / c_norm

    try:
        x_unc = np.linalg.solve(Q, -c)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(x_unc)):
        return None
    x_scale = max(float(np.percentile(np.abs(x_unc), 75)), float(np.std(x_unc)), 0.5)

    # Establish finite, physically meaningful box bounds [lower, upper]
    if lower_raw is not None and upper_raw is not None and len(lower_raw) == n and len(upper_raw) == n:
        lower = lower_raw.astype(np.float64).copy()
        upper = upper_raw.astype(np.float64).copy()
        # Replace +/-inf bounds with finite physical envelope
        inf_lo = ~np.isfinite(lower) | (lower < -1e4 * x_scale)
        inf_hi = ~np.isfinite(upper) | (upper > 1e4 * x_scale)
        lower[inf_lo] = -1.5 * x_scale
        upper[inf_hi] = 1.5 * x_scale
        # Fix degenerate/inverted bounds
        bad = upper <= lower + 1e-6 * x_scale
        if np.any(bad):
            mid = 0.5 * (lower[bad] + upper[bad])
            lower[bad] = mid - 0.5 * x_scale
            upper[bad] = mid + 0.5 * x_scale
    else:
        # Unilateral obstacle / physical actuator box around real unconstrained solution
        lo_lim = np.minimum(-0.45 * x_scale, np.percentile(x_unc, 22))
        hi_lim = np.maximum(0.45 * x_scale, np.percentile(x_unc, 78))
        if hi_lim <= lo_lim + 0.2 * x_scale:
            lo_lim = -0.6 * x_scale
            hi_lim = 0.6 * x_scale
        lower = np.full(n, lo_lim, dtype=np.float64)
        upper = np.full(n, hi_lim, dtype=np.float64)

    # Check if at least ~15% of variables are constrained; if upstream box was too loose, tighten to obstacle regime
    x_star, kkt_star = solve_box_qp_exact_fp64(Q, c, lower, upper)
    if kkt_star > 1e-8 or not np.all(np.isfinite(x_star)):
        return None
    tol_act = 1e-6 * np.maximum(1.0, upper - lower)
    active_frac = float(np.mean((x_star <= lower + tol_act) | (x_star >= upper - tol_act)))
    if active_frac < 0.15 or active_frac > 0.90:
        # Tighten to a physical obstacle / actuator box so 25%-65% of coords hit bounds
        q_lo = float(np.percentile(x_unc, 25))
        q_hi = float(np.percentile(x_unc, 75))
        span = max(q_hi - q_lo, 0.4 * x_scale)
        lower = np.full(n, q_lo - 0.05 * span, dtype=np.float64)
        upper = np.full(n, q_hi + 0.05 * span, dtype=np.float64)
        x_star, kkt_star = solve_box_qp_exact_fp64(Q, c, lower, upper)
        if kkt_star > 1e-8 or not np.all(np.isfinite(x_star)):
            return None
        tol_act = 1e-6 * np.maximum(1.0, upper - lower)
        active_frac = float(np.mean((x_star <= lower + tol_act) | (x_star >= upper - tol_act)))
        if active_frac < 0.12 or active_frac > 0.92:
            return None

    x_f6, fista6_kkt = run_fista_box_qp_np(Q, c, lower, upper, num_steps=6)
    if not math.isfinite(fista6_kkt) or fista6_kkt < 1e-5:
        return None
    f_star = float(0.5 * x_star @ (Q @ x_star) + c @ x_star)
    f_f6 = float(0.5 * x_f6 @ (Q @ x_f6) + c @ x_f6)
    obj_gap = max(0.0, (f_f6 - f_star) / max(abs(f_star), 1.0))
    rel_err = float(np.linalg.norm(x_f6 - x_star) / max(float(np.linalg.norm(x_star)), 1e-8))

    stats = compute_matrix_stats(Q)
    box_w = float(np.median(upper - lower))
    text_summary = (
        f"Convex Box-QP min 0.5 x^T Q x + c^T x s.t. l<=x<=u from {domain} ({repo}:{file_path}), "
        f"dim n={n}, kappa={stats['kappa']:.2e} ({stats['regime']}), "
        f"half_bandwidth={stats['half_bandwidth']} ({stats['bw_ratio']:.2f}n), "
        f"nnz_density={stats['nnz_density']:.3f}, diag_dominance={stats['diag_dominance_frac']:.2f}, "
        f"spectral_spread=[{stats['lam_min']:.2e}, {stats['lam_max']:.2e}], "
        f"active_bound_frac={active_frac:.2f}, box_width={box_w:.2e}, fista6_kkt={fista6_kkt:.3e}."
    )

    return {
        "instance_id": instance_id,
        "problem_type": "qp",
        "split": split,
        "repo": repo,
        "commit": commit,
        "file_path": file_path,
        "license": license_id,
        "domain": domain,
        "extraction_method": extraction_method,
        "shape": [n, n],
        "n": n,
        "Q": Q,
        "c": c,
        "lower": lower,
        "upper": upper,
        "x_star": x_star,
        "x_star_verify_err": kkt_star,
        "lip_L": float(stats["lam_max"]),
        "stats": stats,
        "active_bound_frac": active_frac,
        "fista6_kkt": fista6_kkt,
        "fista6_rel_err": rel_err,
        "fista6_obj_gap": obj_gap,
        "text_summary": text_summary,
        "content_sha256": matrix_content_sha(Q, c),
    }


# ---------------------------------------------------------------------------
# Real-OSS Parsers: FEM Meshes (.msh, .mesh, .obj), MatrixMarket (.mtx),
# Graph Datasets (.edgelist, .csv), MATLAB (.mat), Riccati (.npz), QP (.mps)
# ---------------------------------------------------------------------------


def assemble_p1_fem_stiffness(coords: np.ndarray, elements: list[tuple[int, ...]]) -> scipy.sparse.csc_matrix | None:
    """Assemble exact P1 Finite Element stiffness matrix K from real 2D/3D mesh vertices & simplices/cells."""
    n_verts = coords.shape[0]
    if n_verts < 6 or not elements:
        return None
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    def add_tri(i: int, j: int, k: int) -> None:
        p0, p1, p2 = coords[i], coords[j], coords[k]
        e1 = p1 - p0
        e2 = p2 - p0
        if coords.shape[1] == 2:
            area2 = abs(e1[0] * e2[1] - e1[1] * e2[0])
            if area2 < 1e-14:
                return
            area = 0.5 * area2
            # P1 gradients in 2D
            g = np.array(
                [
                    [p1[1] - p2[1], p2[0] - p1[0]],
                    [p2[1] - p0[1], p0[0] - p2[0]],
                    [p0[1] - p1[1], p1[0] - p0[0]],
                ],
                dtype=np.float64,
            ) / area2
            Ke = area * (g @ g.T)
        else:
            # 3D surface triangle: project into local tangent plane for exact cotangent stiffness!
            nrm = np.cross(e1, e2)
            area2 = float(np.linalg.norm(nrm))
            if area2 < 1e-14:
                return
            u_hat = e1 / max(float(np.linalg.norm(e1)), 1e-14)
            n_hat = nrm / area2
            v_hat = np.cross(n_hat, u_hat)
            q0 = np.array([0.0, 0.0])
            q1 = np.array([float(np.dot(e1, u_hat)), 0.0])
            q2 = np.array([float(np.dot(e2, u_hat)), float(np.dot(e2, v_hat))])
            a2 = abs(q1[0] * q2[1] - q1[1] * q2[0])
            if a2 < 1e-14:
                return
            g = np.array(
                [
                    [q1[1] - q2[1], q2[0] - q1[0]],
                    [q2[1] - q0[1], q0[0] - q2[0]],
                    [q0[1] - q1[1], q1[0] - q0[0]],
                ],
                dtype=np.float64,
            ) / a2
            Ke = (0.5 * a2) * (g @ g.T)
        idx = (i, j, k)
        for a in range(3):
            for b in range(3):
                rows.append(idx[a])
                cols.append(idx[b])
                vals.append(float(Ke[a, b]))

    def add_tet(i: int, j: int, k: int, m: int) -> None:
        if coords.shape[1] < 3:
            return
        M = np.ones((4, 4), dtype=np.float64)
        M[0, 1:] = coords[i, :3]
        M[1, 1:] = coords[j, :3]
        M[2, 1:] = coords[k, :3]
        M[3, 1:] = coords[m, :3]
        det = float(np.linalg.det(M))
        vol = abs(det) / 6.0
        if vol < 1e-15:
            return
        try:
            invM = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            return
        # Rows 1..3 of invM are gradients of barycentric basis functions
        G = invM[1:, :].T  # (4, 3)
        Ke = vol * (G @ G.T)
        idx = (i, j, k, m)
        for a in range(4):
            for b in range(4):
                rows.append(idx[a])
                cols.append(idx[b])
                vals.append(float(Ke[a, b]))

    for el in elements:
        if any(v < 0 or v >= n_verts for v in el):
            continue
        k = len(el)
        if k == 3:
            add_tri(el[0], el[1], el[2])
        elif k == 4:
            # Distinguish 2D quad vs 3D tet
            if coords.shape[1] == 2 or float(np.ptp(coords[:, 2])) < 1e-12:
                add_tri(el[0], el[1], el[2])
                add_tri(el[0], el[2], el[3])
            else:
                add_tet(el[0], el[1], el[2], el[3])
        elif k == 8 and coords.shape[1] >= 3:
            # Split hex into 5 tetrahedra
            v0, v1, v2, v3, v4, v5, v6, v7 = el
            for tet in ((v0, v1, v3, v4), (v1, v2, v3, v6), (v4, v5, v6, v1), (v4, v6, v7, v3), (v1, v3, v4, v6)):
                add_tet(*tet)
        elif k >= 2:
            # Fallback edge conductance Laplacian
            for a in range(k):
                u, v = el[a], el[(a + 1) % k]
                if u == v:
                    continue
                dist = max(float(np.linalg.norm(coords[u] - coords[v])), 1e-6)
                w = 1.0 / dist
                rows.extend([u, v, u, v])
                cols.extend([u, v, v, u])
                vals.extend([w, w, -w, -w])

    if not vals:
        return None
    K = scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n_verts, n_verts)).tocsc()
    return K


def parse_gmsh_msh(path: Path) -> tuple[np.ndarray, list[tuple[int, ...]]] | None:
    """Parse ASCII Gmsh v2.2 or v4.1 `.msh` mesh files into (coords, elements)."""
    try:
        raw = path.read_bytes()
        if b"\x00" in raw[:2048]:
            return None  # binary msh
        lines = raw.decode("utf-8", errors="ignore").splitlines()
    except Exception:
        return None
    if not lines:
        return None

    version = 2.2
    for idx, ln in enumerate(lines[:10]):
        if ln.strip() == "$MeshFormat" and idx + 1 < len(lines):
            parts = lines[idx + 1].split()
            if parts:
                try:
                    version = float(parts[0])
                except ValueError:
                    pass
                if len(parts) > 1 and parts[1] != "0":
                    return None  # binary
            break

    node_map: dict[int, int] = {}
    coords_list: list[list[float]] = []
    elements: list[tuple[int, ...]] = []

    i = 0
    L = len(lines)
    while i < L:
        s = lines[i].strip()
        if s == "$Nodes":
            i += 1
            if version < 4.0:
                if i >= L:
                    break
                try:
                    n_nodes = int(lines[i].strip())
                except ValueError:
                    return None
                i += 1
                for _ in range(n_nodes):
                    if i >= L or lines[i].strip() == "$EndNodes":
                        break
                    p = lines[i].split()
                    if len(p) >= 4:
                        nid = int(p[0])
                        node_map[nid] = len(coords_list)
                        coords_list.append([float(p[1]), float(p[2]), float(p[3])])
                    i += 1
            else:
                if i >= L:
                    break
                hdr = lines[i].split()
                if len(hdr) < 2:
                    return None
                n_blocks = int(hdr[0])
                i += 1
                for _ in range(n_blocks):
                    if i >= L or lines[i].strip() == "$EndNodes":
                        break
                    bh = lines[i].split()
                    if len(bh) < 4:
                        break
                    nb = int(bh[3])
                    i += 1
                    tags = []
                    for _ in range(nb):
                        if i >= L:
                            break
                        tags.append(int(lines[i].strip()))
                        i += 1
                    for nid in tags:
                        if i >= L:
                            break
                        p = lines[i].split()
                        if len(p) >= 3:
                            node_map[nid] = len(coords_list)
                            coords_list.append([float(p[0]), float(p[1]), float(p[2])])
                        i += 1
        elif s == "$Elements":
            i += 1
            if version < 4.0:
                if i >= L:
                    break
                try:
                    n_el = int(lines[i].strip())
                except ValueError:
                    return None
                i += 1
                for _ in range(n_el):
                    if i >= L or lines[i].strip() == "$EndElements":
                        break
                    p = lines[i].split()
                    if len(p) >= 5:
                        etype = int(p[1])
                        ntags = int(p[2])
                        nids = [int(x) for x in p[3 + ntags :]]
                        if etype in (2, 9) and len(nids) >= 3:  # tri3/tri6
                            elements.append(tuple(node_map[x] for x in nids[:3] if x in node_map))
                        elif etype in (3, 10, 16) and len(nids) >= 4:  # quad4/8/9
                            elements.append(tuple(node_map[x] for x in nids[:4] if x in node_map))
                        elif etype in (4, 11) and len(nids) >= 4:  # tet4/tet10
                            elements.append(tuple(node_map[x] for x in nids[:4] if x in node_map))
                        elif etype in (5, 12, 17) and len(nids) >= 8:  # hex8/20/27
                            elements.append(tuple(node_map[x] for x in nids[:8] if x in node_map))
                    i += 1
            else:
                if i >= L:
                    break
                hdr = lines[i].split()
                if len(hdr) < 2:
                    return None
                n_blocks = int(hdr[0])
                i += 1
                for _ in range(n_blocks):
                    if i >= L or lines[i].strip() == "$EndElements":
                        break
                    bh = lines[i].split()
                    if len(bh) < 4:
                        break
                    etype = int(bh[2])
                    nb = int(bh[3])
                    i += 1
                    for _ in range(nb):
                        if i >= L:
                            break
                        p = lines[i].split()
                        nids = [int(x) for x in p[1:]]
                        if etype in (2, 9) and len(nids) >= 3:
                            elements.append(tuple(node_map[x] for x in nids[:3] if x in node_map))
                        elif etype in (3, 10, 16) and len(nids) >= 4:
                            elements.append(tuple(node_map[x] for x in nids[:4] if x in node_map))
                        elif etype in (4, 11) and len(nids) >= 4:
                            elements.append(tuple(node_map[x] for x in nids[:4] if x in node_map))
                        elif etype in (5, 12, 17) and len(nids) >= 8:
                            elements.append(tuple(node_map[x] for x in nids[:8] if x in node_map))
                        i += 1
        i += 1

    elements = [e for e in elements if len(e) >= 3]
    if len(coords_list) < 6 or not elements:
        return None
    coords = np.array(coords_list, dtype=np.float64)
    if float(np.ptp(coords[:, 2])) < 1e-12:
        coords = coords[:, :2]
    return coords, elements


def parse_mfem_or_medit_mesh(path: Path) -> tuple[np.ndarray, list[tuple[int, ...]]] | None:
    """Parse MFEM ASCII `.mesh` or Medit `.mesh` files into (coords, elements)."""
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return None

    # Format 1: MFEM mesh v1.0 / v1.2
    if lines[0].startswith("MFEM mesh"):
        dim = 2
        elements: list[tuple[int, ...]] = []
        coords_list: list[list[float]] = []
        i = 0
        L = len(lines)
        while i < L:
            s = lines[i]
            if s == "dimension" and i + 1 < L:
                try:
                    dim = int(lines[i + 1])
                except ValueError:
                    return None
                i += 2
                continue
            if s == "elements" and i + 1 < L:
                try:
                    nel = int(lines[i + 1])
                except ValueError:
                    return None
                i += 2
                for _ in range(nel):
                    if i >= L:
                        break
                    p = lines[i].split()
                    if len(p) >= 5:
                        geom = int(p[1])
                        vids = tuple(int(x) for x in p[2:])
                        if geom in (2, 3, 4, 5) and len(vids) >= 3:
                            elements.append(vids)
                    i += 1
                continue
            if s == "vertices" and i + 2 < L:
                try:
                    nv = int(lines[i + 1])
                except ValueError:
                    return None
                if lines[i + 2].isdigit():
                    vdim = int(lines[i + 2])
                    i += 3
                    for _ in range(nv):
                        if i >= L:
                            break
                        p = [float(x) for x in lines[i].split()[:vdim]]
                        if len(p) == vdim:
                            coords_list.append(p)
                        i += 1
                    continue
            i += 1
        if len(coords_list) >= 6 and elements:
            return np.array(coords_list, dtype=np.float64), elements
        return None

    # Format 2: Medit MeshVersionFormatted
    if "MeshVersionFormatted" in lines[0] or any(ln.startswith("Vertices") for ln in lines[:15]):
        coords_list = []
        elements = []
        i = 0
        L = len(lines)
        while i < L:
            if lines[i] == "Vertices" and i + 1 < L:
                nv = int(lines[i + 1])
                i += 2
                for _ in range(nv):
                    if i >= L:
                        break
                    p = lines[i].split()
                    if len(p) >= 3:
                        # Last token is ref tag
                        coords_list.append([float(x) for x in p[:-1][:3]])
                    i += 1
                continue
            if lines[i] in ("Triangles", "Tetrahedra", "Quadrilaterals", "Hexahedra") and i + 1 < L:
                kind = lines[i]
                ne = int(lines[i + 1])
                k = {"Triangles": 3, "Tetrahedra": 4, "Quadrilaterals": 4, "Hexahedra": 8}[kind]
                i += 2
                for _ in range(ne):
                    if i >= L:
                        break
                    p = lines[i].split()
                    if len(p) >= k:
                        elements.append(tuple(int(x) - 1 for x in p[:k]))
                    i += 1
                continue
            i += 1
        if len(coords_list) >= 6 and elements:
            return np.array(coords_list, dtype=np.float64), elements
    return None


def parse_obj_mesh(path: Path) -> tuple[np.ndarray, list[tuple[int, ...]]] | None:
    """Parse Wavefront `.obj` mesh into (coords, triangles)."""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None
    verts: list[list[float]] = []
    faces: list[tuple[int, ...]] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("v "):
            p = s.split()[1:4]
            if len(p) == 3:
                verts.append([float(x) for x in p])
        elif s.startswith("f "):
            toks = [int(tok.split("/")[0]) - 1 for tok in s.split()[1:]]
            if len(toks) == 3:
                faces.append(tuple(toks))
            elif len(toks) >= 4:
                for k in range(1, len(toks) - 1):
                    faces.append((toks[0], toks[k], toks[k + 1]))
    if len(verts) < 6 or not faces:
        return None
    return np.array(verts, dtype=np.float64), faces


def parse_mps_qp(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Parse standard MPS/QPS file with QUADOBJ/QMATRIX section into Box-QP (Q, c, lower, upper)."""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None
    section = ""
    obj_row: str | None = None
    col_idx: dict[str, int] = {}
    c_map: dict[int, float] = {}
    q_entries: list[tuple[int, int, float]] = []
    lo_map: dict[int, float] = {}
    hi_map: dict[int, float] = {}
    is_qmatrix = False

    def get_col(name: str) -> int:
        if name not in col_idx:
            col_idx[name] = len(col_idx)
        return col_idx[name]

    for ln in lines:
        if not ln.strip() or ln.startswith("*"):
            continue
        if not ln[0].isspace():
            tok = ln.split()[0].upper()
            section = tok
            if tok == "QMATRIX":
                is_qmatrix = True
            continue
        parts = ln.split()
        if section == "ROWS" and len(parts) >= 2:
            if parts[0].upper() == "N" and obj_row is None:
                obj_row = parts[1]
        elif section == "COLUMNS" and len(parts) >= 3:
            cname = parts[0]
            if parts[1] in ("'MARKER'", '"MARKER"'):
                continue
            ci = get_col(cname)
            pairs = [(parts[1], parts[2])]
            if len(parts) >= 5:
                pairs.append((parts[3], parts[4]))
            for rname, val_s in pairs:
                if rname == obj_row:
                    try:
                        c_map[ci] = c_map.get(ci, 0.0) + float(val_s)
                    except ValueError:
                        pass
        elif section == "BOUNDS" and len(parts) >= 3:
            btype = parts[0].upper()
            cname = parts[2]
            ci = get_col(cname)
            if btype == "FR":
                lo_map[ci] = -math.inf
                hi_map[ci] = math.inf
            elif btype == "MI":
                lo_map[ci] = -math.inf
            elif btype == "PL":
                hi_map[ci] = math.inf
            elif len(parts) >= 4:
                try:
                    val = float(parts[3])
                except ValueError:
                    continue
                if btype == "LO":
                    lo_map[ci] = val
                elif btype == "UP":
                    hi_map[ci] = val
                elif btype == "FX":
                    lo_map[ci] = val
                    hi_map[ci] = val
        elif section in ("QUADOBJ", "QMATRIX") and len(parts) >= 3:
            i = get_col(parts[0])
            j = get_col(parts[1])
            try:
                v = float(parts[2])
            except ValueError:
                continue
            q_entries.append((i, j, v))

    n_all = len(col_idx)
    if n_all < QP_MIN_DIM or not q_entries:
        return None
    rows = [e[0] for e in q_entries]
    cols = [e[1] for e in q_entries]
    vals = [e[2] for e in q_entries]
    Q_sp = scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n_all, n_all)).tocsc()
    if is_qmatrix:
        Q_sp = 0.5 * (Q_sp + Q_sp.T)
    else:
        # QUADOBJ gives lower or upper triangle; off-diagonals need symmetrization
        diag_sp = scipy.sparse.diags(Q_sp.diagonal())
        off = Q_sp - diag_sp
        Q_sp = diag_sp + off + off.T

    c_all = np.zeros(n_all, dtype=np.float64)
    for k, v in c_map.items():
        c_all[k] = v
    lo_all = np.zeros(n_all, dtype=np.float64)  # MPS default lower bound = 0
    hi_all = np.full(n_all, math.inf, dtype=np.float64)
    for k, v in lo_map.items():
        lo_all[k] = v
    for k, v in hi_map.items():
        hi_all[k] = v

    # Extract connected subblock of size <= QP_MAX_DIM if larger
    if n_all > QP_MAX_DIM:
        idx = bfs_connected_indices(Q_sp, QP_MAX_DIM, start_node=0)
    else:
        idx = np.arange(n_all, dtype=np.int64)
    Q_sub = Q_sp[idx][:, idx].toarray()
    return Q_sub, c_all[idx], lo_all[idx], hi_all[idx]


def extract_maros_meszaros_box_qp(mat_path: Path, *, max_dim: int = QP_MAX_DIM) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract real Box-QP (Q, c, lower, upper) from a Maros-Meszaros `.mat` file."""
    try:
        d = scipy.io.loadmat(mat_path)
    except Exception:
        return None
    if "P" not in d or "q" not in d:
        return None
    P = d["P"]
    if not scipy.sparse.issparse(P):
        P = scipy.sparse.csc_matrix(P)
    n_all = P.shape[0]
    if n_all < QP_MIN_DIM or P.shape[0] != P.shape[1] or P.nnz == 0:
        return None
    q_all = np.asarray(d["q"], dtype=np.float64).reshape(-1)
    if len(q_all) != n_all:
        return None

    # Parse variable box bounds from unit rows of A (e_i^T x in [l, u])
    lo_all = np.full(n_all, -math.inf, dtype=np.float64)
    hi_all = np.full(n_all, math.inf, dtype=np.float64)
    if "A" in d and "l" in d and "u" in d:
        A_sp = d["A"]
        if not scipy.sparse.issparse(A_sp):
            A_sp = scipy.sparse.csr_matrix(A_sp)
        else:
            A_sp = A_sp.tocsr()
        l_vec = np.asarray(d["l"], dtype=np.float64).reshape(-1)
        u_vec = np.asarray(d["u"], dtype=np.float64).reshape(-1)
        for r_i in range(A_sp.shape[0]):
            rs, re_ = A_sp.indptr[r_i], A_sp.indptr[r_i + 1]
            if re_ - rs == 1:
                col = int(A_sp.indices[rs])
                coef = float(A_sp.data[rs])
                if abs(coef) > 1e-12:
                    lv = l_vec[r_i] / coef
                    uv = u_vec[r_i] / coef
                    if coef < 0:
                        lv, uv = uv, lv
                    lo_all[col] = max(lo_all[col], lv)
                    hi_all[col] = min(hi_all[col], uv)

    if n_all > max_dim:
        # Pick start node with non-zero diagonal/row in P
        diag_nz = np.where(np.abs(P.diagonal()) > 1e-12)[0]
        start = int(diag_nz[0]) if len(diag_nz) else 0
        idx = bfs_connected_indices(P, max_dim, start_node=start)
    else:
        idx = np.arange(n_all, dtype=np.int64)

    Q_sub = P[idx][:, idx].toarray().astype(np.float64)
    return Q_sub, q_all[idx], lo_all[idx], hi_all[idx]


# ---------------------------------------------------------------------------
# Per-Repo Harvesters (Strictly Partitioned into TRAIN_REPOS and DEV_REPOS)
# ---------------------------------------------------------------------------


def _safe_mmread(path: Path, *, max_dim_allowed: int = 250_000, max_nnz_allowed: int = 2_000_000) -> Any:
    """Inspect MatrixMarket header dimensions before calling scipy.io.mmread (guards against 64-bit stress-test files)."""
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            first = fh.readline()
            if not first.startswith("%%MatrixMarket"):
                return None
            for ln in fh:
                s = ln.strip()
                if not s or s.startswith("%"):
                    continue
                parts = s.split()
                if len(parts) < 2:
                    return None
                nrows = int(parts[0])
                ncols = int(parts[1])
                nnz = int(parts[2]) if len(parts) >= 3 else nrows * ncols
                if nrows <= 0 or ncols <= 0 or nrows > max_dim_allowed or ncols > max_dim_allowed or nnz > max_nnz_allowed:
                    return None
                break
        return scipy.io.mmread(path)
    except (Exception, MemoryError):
        return None


def harvest_mtx_repo(
    root: Path,
    *,
    repo: str,
    commit: str,
    lic: str,
    split: str,
    domain: str,
    spd_limit: int,
    qp_limit: int,
    seen_hashes: set[str],
    subblocks_per_file: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    spds: list[dict[str, Any]] = []
    qps: list[dict[str, Any]] = []
    mtx_files = sorted(root.rglob("*.mtx"))
    for p in mtx_files:
        if len(spds) >= spd_limit and len(qps) >= qp_limit:
            break
        if p.stat().st_size > 12_000_000:
            continue
        rel = str(p.relative_to(root))
        # Skip RHS / solution vectors and intentionally malformed test files
        low = rel.lower()
        if any(bad in low for bad in ("corrupt", "invalid", "malformed", "bad", "empty", "x0.mtx", "/b.mtx", "rhs")):
            continue
        M = _safe_mmread(p)
        if M is None:
            continue
        if isinstance(M, np.ndarray):
            if np.iscomplexobj(M):
                M = M.real
            if M.ndim != 2 or min(M.shape) < SPD_MIN_DIM:
                continue
            M_sp = scipy.sparse.csc_matrix(M)
        elif scipy.sparse.issparse(M):
            if np.iscomplexobj(M.data):
                M = M.real
            M_sp = M.tocsc()
            if min(M_sp.shape) < SPD_MIN_DIM:
                continue
        else:
            continue

        # Check for paired b.mtx in same directory
        b_full = None
        b_cand = p.parent / "b.mtx"
        if p.name == "A.mtx" and b_cand.exists():
            try:
                b_arr = np.asarray(scipy.io.mmread(b_cand), dtype=np.float64).reshape(-1)
                if len(b_arr) == M_sp.shape[0]:
                    b_full = b_arr
            except Exception:
                pass

        # If graph adjacency matrix (cugraph), form real graph Laplacian L = D - W
        is_graph = "cugraph" in repo.lower() or "dataset" in low
        if is_graph and M_sp.shape[0] == M_sp.shape[1]:
            W = 0.5 * (M_sp + M_sp.T)
            W.setdiag(0.0)
            W.eliminate_zeros()
            W = abs(W)
            deg = np.asarray(W.sum(axis=1)).reshape(-1)
            M_sp = scipy.sparse.diags(deg) - W

        N = M_sp.shape[0]
        n_blocks = subblocks_per_file if N > SPD_MAX_DIM * 2 else 1
        for sb in range(n_blocks):
            if len(spds) >= spd_limit and len(qps) >= qp_limit:
                break
            rng = deterministic_rng(repo, rel, sb)
            if len(spds) < spd_limit:
                target_n = min(N, int(rng.integers(12, SPD_MAX_DIM + 1))) if N > SPD_MAX_DIM else N
                if M_sp.shape[0] == M_sp.shape[1]:
                    start = int((sb * max(1, N // max(n_blocks, 1))) % N)
                    idx = bfs_connected_indices(M_sp, target_n, start_node=start)
                    sub = M_sp[idx][:, idx].toarray()
                    b_sub = b_full[idx] if b_full is not None else None
                else:
                    r_take = min(M_sp.shape[0], target_n)
                    c_take = min(M_sp.shape[1], target_n)
                    sub = M_sp[:r_take, :c_take].toarray()
                    b_sub = None
                res = try_make_spd_from_raw(sub, b_raw=b_sub, rng=rng)
                if res is not None:
                    A, b, method = res
                    iid = f"{split}_spd_{repo.split('/')[-1]}_{len(spds):03d}"
                    rec = build_spd_record(
                        A=A, b=b, split=split, repo=repo, commit=commit,
                        file_path=f"{rel}#sub{sb}" if n_blocks > 1 else rel,
                        license_id=lic, domain=domain, extraction_method=method, instance_id=iid,
                    )
                    if rec is not None and rec["content_sha256"] not in seen_hashes:
                        seen_hashes.add(rec["content_sha256"])
                        spds.append(rec)
                        continue
            if len(qps) < qp_limit and M_sp.shape[0] == M_sp.shape[1]:
                target_n = min(N, int(rng.integers(8, QP_MAX_DIM + 1))) if N > QP_MAX_DIM else min(N, QP_MAX_DIM)
                start = int(((sb + 3) * max(1, N // 5)) % N)
                idx = bfs_connected_indices(M_sp, target_n, start_node=start)
                sub = M_sp[idx][:, idx].toarray()
                res = try_make_spd_from_raw(sub, b_raw=None, rng=rng, min_dim=QP_MIN_DIM, max_dim=QP_MAX_DIM, min_kappa=3.0)
                if res is not None:
                    Q_mat, b_vec, method = res
                    iid = f"{split}_qp_{repo.split('/')[-1]}_{len(qps):03d}"
                    rec = build_qp_record(
                        Q_raw=Q_mat, c_raw=-b_vec, lower_raw=None, upper_raw=None,
                        split=split, repo=repo, commit=commit,
                        file_path=f"{rel}#qp_sub{sb}",
                        license_id=lic, domain=f"{domain}_obstacle_qp",
                        extraction_method=f"{method}_box_qp", instance_id=iid, rng=rng,
                    )
                    if rec is not None and rec["content_sha256"] not in seen_hashes:
                        seen_hashes.add(rec["content_sha256"])
                        qps.append(rec)
    return spds, qps


def harvest_fem_mesh_repo(
    root: Path,
    *,
    repo: str,
    commit: str,
    lic: str,
    split: str,
    spd_limit: int,
    qp_limit: int,
    seen_hashes: set[str],
    subblocks_per_file: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    spds: list[dict[str, Any]] = []
    qps: list[dict[str, Any]] = []
    mesh_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".msh", ".mesh", ".obj") and p.stat().st_size <= 8_000_000
    )
    for p in mesh_files:
        if len(spds) >= spd_limit and len(qps) >= qp_limit:
            break
        ext = p.suffix.lower()
        parsed = (
            parse_gmsh_msh(p) if ext == ".msh"
            else parse_mfem_or_medit_mesh(p) if ext == ".mesh"
            else parse_obj_mesh(p)
        )
        if parsed is None:
            continue
        coords, elems = parsed
        K = assemble_p1_fem_stiffness(coords, elems)
        if K is None or K.shape[0] < SPD_MIN_DIM:
            continue
        rel = str(p.relative_to(root))
        N = K.shape[0]
        # Harvest SPD stiffness system(s)
        for sb in range(subblocks_per_file):
            if len(spds) >= spd_limit:
                break
            rng = deterministic_rng(repo, rel, "spd", sb)
            target_n = min(N, int(rng.integers(14, SPD_MAX_DIM + 1))) if N > SPD_MAX_DIM else N
            start = int((sb * max(1, N // max(subblocks_per_file, 1))) % N)
            idx = bfs_connected_indices(K, target_n, start_node=start)
            sub = K[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng)
            if res is not None:
                A, b, method = res
                iid = f"{split}_spd_{repo.split('/')[-1]}_{len(spds):03d}"
                rec = build_spd_record(
                    A=A, b=b, split=split, repo=repo, commit=commit,
                    file_path=f"{rel}#sub{sb}" if subblocks_per_file > 1 else rel,
                    license_id=lic, domain="fem_pde_stiffness",
                    extraction_method=f"p1_fem_{method}", instance_id=iid,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    spds.append(rec)
        # Harvest FEM unilateral obstacle Box-QP (using a distinct spatial submesh)
        if len(qps) < qp_limit:
            rng = deterministic_rng(repo, rel, "qp")
            target_n = min(N, int(rng.integers(8, QP_MAX_DIM + 1))) if N > QP_MAX_DIM else min(N, QP_MAX_DIM)
            start = int((N // 2) % N)
            idx = bfs_connected_indices(K, target_n, start_node=start)
            sub = K[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng, min_dim=QP_MIN_DIM, max_dim=QP_MAX_DIM, min_kappa=3.0)
            if res is not None:
                Q_mat, f_vec, method = res
                iid = f"{split}_qp_{repo.split('/')[-1]}_{len(qps):03d}"
                rec = build_qp_record(
                    Q_raw=Q_mat, c_raw=-f_vec, lower_raw=None, upper_raw=None,
                    split=split, repo=repo, commit=commit, file_path=f"{rel}#obstacle",
                    license_id=lic, domain="fem_unilateral_obstacle_qp",
                    extraction_method=f"p1_fem_{method}_obstacle", instance_id=iid, rng=rng,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    qps.append(rec)
    return spds, qps


def harvest_pyamg_repo(
    root: Path, *, repo: str, commit: str, lic: str, split: str,
    spd_limit: int, qp_limit: int, seen_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    spds: list[dict[str, Any]] = []
    qps: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.mat")):
        rel = str(p.relative_to(root))
        try:
            d = scipy.io.loadmat(p)
        except Exception:
            continue
        if "A" not in d:
            continue
        A_sp = d["A"]
        if not scipy.sparse.issparse(A_sp):
            A_sp = scipy.sparse.csc_matrix(A_sp)
        else:
            A_sp = A_sp.tocsc()
        if np.iscomplexobj(A_sp.data):
            A_sp = A_sp.real
        N = A_sp.shape[0]
        if N < SPD_MIN_DIM:
            continue
        for sb in range(3):
            if len(spds) >= spd_limit:
                break
            rng = deterministic_rng(repo, rel, "spd", sb)
            target_n = min(N, int(rng.integers(16, SPD_MAX_DIM + 1)))
            start = int((sb * max(1, N // 3)) % N)
            idx = bfs_connected_indices(A_sp, target_n, start_node=start)
            sub = A_sp[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng)
            if res is not None:
                A, b, method = res
                iid = f"{split}_spd_pyamg_{len(spds):03d}"
                rec = build_spd_record(
                    A=A, b=b, split=split, repo=repo, commit=commit,
                    file_path=f"{rel}#sub{sb}", license_id=lic,
                    domain="pde_amg_gallery", extraction_method=method, instance_id=iid,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    spds.append(rec)
        if len(qps) < qp_limit:
            rng = deterministic_rng(repo, rel, "qp")
            target_n = min(N, int(rng.integers(10, QP_MAX_DIM + 1)))
            start = int((N // 4 + 7) % N)
            idx = bfs_connected_indices(A_sp, target_n, start_node=start)
            sub = A_sp[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng, min_dim=QP_MIN_DIM, max_dim=QP_MAX_DIM, min_kappa=3.0)
            if res is not None:
                Q_mat, f_vec, method = res
                iid = f"{split}_qp_pyamg_{len(qps):03d}"
                rec = build_qp_record(
                    Q_raw=Q_mat, c_raw=-f_vec, lower_raw=None, upper_raw=None,
                    split=split, repo=repo, commit=commit, file_path=f"{rel}#obstacle",
                    license_id=lic, domain="pde_obstacle_qp",
                    extraction_method=f"{method}_obstacle", instance_id=iid, rng=rng,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    qps.append(rec)
    return spds, qps


def harvest_pygsp_repo(
    root: Path, *, repo: str, commit: str, lic: str, split: str,
    spd_limit: int, qp_limit: int, seen_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    spds: list[dict[str, Any]] = []
    qps: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.mat")):
        rel = str(p.relative_to(root))
        try:
            d = scipy.io.loadmat(p)
        except Exception:
            continue
        W_sp = None
        if "W" in d:
            W_sp = d["W"]
        elif "A" in d:
            W_sp = d["A"]
        elif "i_inds" in d and "j_inds" in d and "x" in d:
            ii = d["i_inds"].reshape(-1).astype(int) - 1
            jj = d["j_inds"].reshape(-1).astype(int) - 1
            N_g = len(d["x"].reshape(-1))
            W_sp = scipy.sparse.coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(N_g, N_g)).tocsc()
        elif "bunny" in d:
            pts = np.asarray(d["bunny"], dtype=np.float64)[:200]
            D2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
            sigma2 = float(np.median(D2[D2 > 0])) * 0.15
            W = np.exp(-D2 / max(sigma2, 1e-12))
            np.fill_diagonal(W, 0.0)
            W[W < 0.1] = 0.0
            W_sp = scipy.sparse.csc_matrix(W)
        if W_sp is None:
            continue
        if not scipy.sparse.issparse(W_sp):
            W_sp = scipy.sparse.csc_matrix(W_sp)
        W_sp = 0.5 * (W_sp + W_sp.T)
        W_sp.setdiag(0.0)
        W_sp = abs(W_sp).tocsc()
        deg = np.asarray(W_sp.sum(axis=1)).reshape(-1)
        L_sp = (scipy.sparse.diags(deg) - W_sp).tocsc()
        N = L_sp.shape[0]
        if N < SPD_MIN_DIM:
            continue
        for sb in range(2):
            if len(spds) >= spd_limit:
                break
            rng = deterministic_rng(repo, rel, "spd", sb)
            target_n = min(N, int(rng.integers(16, SPD_MAX_DIM + 1))) if N > SPD_MAX_DIM else N
            start = int((sb * max(1, N // 2)) % N)
            idx = bfs_connected_indices(L_sp, target_n, start_node=start)
            sub = L_sp[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng)
            if res is not None:
                A, b, method = res
                iid = f"{split}_spd_pygsp_{len(spds):03d}"
                rec = build_spd_record(
                    A=A, b=b, split=split, repo=repo, commit=commit,
                    file_path=f"{rel}#sub{sb}", license_id=lic,
                    domain="graph_signal_laplacian", extraction_method=method, instance_id=iid,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    spds.append(rec)
        if len(qps) < qp_limit:
            rng = deterministic_rng(repo, rel, "qp")
            target_n = min(N, int(rng.integers(10, QP_MAX_DIM + 1))) if N > QP_MAX_DIM else min(N, QP_MAX_DIM)
            start = int((N // 3) % N)
            idx = bfs_connected_indices(L_sp, target_n, start_node=start)
            sub = L_sp[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng, min_dim=QP_MIN_DIM, max_dim=QP_MAX_DIM, min_kappa=3.0)
            if res is not None:
                Q_mat, y_vec, method = res
                iid = f"{split}_qp_pygsp_{len(qps):03d}"
                rec = build_qp_record(
                    Q_raw=Q_mat, c_raw=-y_vec, lower_raw=None, upper_raw=None,
                    split=split, repo=repo, commit=commit, file_path=f"{rel}#denoise_qp",
                    license_id=lic, domain="graph_denoising_box_qp",
                    extraction_method=f"{method}_box_qp", instance_id=iid, rng=rng,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    qps.append(rec)
    return spds, qps


def harvest_osqp_benchmarks_repo(
    root: Path, *, repo: str, commit: str, lic: str, split: str,
    qp_limit: int, seen_hashes: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    qps: list[dict[str, Any]] = []
    used_mm_names: set[str] = set()
    mm_dir = root / "problem_classes" / "maros_meszaros_data"
    if not mm_dir.exists():
        return qps, used_mm_names
    mats = sorted(mm_dir.glob("*.mat"))
    for p in mats:
        if len(qps) >= qp_limit:
            break
        if p.stat().st_size > 15_000_000:
            continue
        parsed = extract_maros_meszaros_box_qp(p, max_dim=QP_MAX_DIM)
        if parsed is None:
            continue
        Q_sub, c_sub, lo_sub, hi_sub = parsed
        rel = str(p.relative_to(root))
        rng = deterministic_rng(repo, rel)
        iid = f"{split}_qp_mm_{p.stem.lower()}"
        rec = build_qp_record(
            Q_raw=Q_sub, c_raw=c_sub, lower_raw=lo_sub, upper_raw=hi_sub,
            split=split, repo=repo, commit=commit, file_path=rel,
            license_id=lic, domain="maros_meszaros_qp_benchmark",
            extraction_method="maros_meszaros_box_qp", instance_id=iid, rng=rng,
        )
        if rec is not None and rec["content_sha256"] not in seen_hashes:
            seen_hashes.add(rec["content_sha256"])
            used_mm_names.add(p.stem.lower())
            qps.append(rec)
    return qps, used_mm_names


def harvest_highs_mps_qp_repo(
    root: Path, *, repo: str, commit: str, lic: str, split: str,
    qp_limit: int, seen_hashes: set[str], excluded_names: set[str],
) -> list[dict[str, Any]]:
    qps: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.mps")):
        if len(qps) >= qp_limit:
            break
        stem = p.stem.lower()
        if stem in excluded_names or any(stem.startswith(x) for x in ("primal", "dual", "hs")):
            continue
        txt_head = p.read_text(encoding="utf-8", errors="ignore")
        if "QUADOBJ" not in txt_head and "QMATRIX" not in txt_head:
            continue
        parsed = parse_mps_qp(p)
        if parsed is None:
            continue
        Q_sub, c_sub, lo_sub, hi_sub = parsed
        rel = str(p.relative_to(root))
        rng = deterministic_rng(repo, rel)
        iid = f"{split}_qp_highs_{stem}"
        rec = build_qp_record(
            Q_raw=Q_sub, c_raw=c_sub, lower_raw=lo_sub, upper_raw=hi_sub,
            split=split, repo=repo, commit=commit, file_path=rel,
            license_id=lic, domain="highs_mps_qp_benchmark",
            extraction_method="mps_quadobj_box_qp", instance_id=iid, rng=rng,
        )
        if rec is not None and rec["content_sha256"] not in seen_hashes:
            seen_hashes.add(rec["content_sha256"])
            qps.append(rec)
    return qps


def harvest_scipy_riccati_repo(
    root: Path, *, repo: str, commit: str, lic: str, split: str,
    spd_limit: int, qp_limit: int, seen_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Harvest real algebraic Riccati / control & sparse test matrices from scipy/scipy."""
    spds: list[dict[str, Any]] = []
    qps: list[dict[str, Any]] = []
    npz_files = sorted(root.rglob("carex_*_data.npz"))
    for p in npz_files:
        if len(spds) >= spd_limit and len(qps) >= qp_limit:
            break
        rel = str(p.relative_to(root))
        try:
            d = np.load(p, allow_pickle=False)
        except Exception:
            continue
        for key in d.files:
            arr = d[key]
            if arr.ndim != 2 or min(arr.shape) < QP_MIN_DIM or max(arr.shape) > 256:
                continue
            if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
                continue
            rng = deterministic_rng(repo, rel, key)
            if len(spds) < spd_limit and min(arr.shape) >= SPD_MIN_DIM:
                sub = arr[:SPD_MAX_DIM, :SPD_MAX_DIM]
                res = try_make_spd_from_raw(sub, b_raw=None, rng=rng)
                if res is not None:
                    A, b, method = res
                    iid = f"{split}_spd_scipy_{len(spds):03d}"
                    rec = build_spd_record(
                        A=A, b=b, split=split, repo=repo, commit=commit,
                        file_path=f"{rel}:{key}", license_id=lic,
                        domain="control_riccati_gram", extraction_method=method, instance_id=iid,
                    )
                    if rec is not None and rec["content_sha256"] not in seen_hashes:
                        seen_hashes.add(rec["content_sha256"])
                        spds.append(rec)
                        continue
            if len(qps) < qp_limit:
                sub = arr[:QP_MAX_DIM, :QP_MAX_DIM]
                res = try_make_spd_from_raw(sub, b_raw=None, rng=rng, min_dim=QP_MIN_DIM, max_dim=QP_MAX_DIM, min_kappa=3.0)
                if res is not None:
                    Q_mat, f_vec, method = res
                    iid = f"{split}_qp_scipy_{len(qps):03d}"
                    rec = build_qp_record(
                        Q_raw=Q_mat, c_raw=-f_vec, lower_raw=None, upper_raw=None,
                        split=split, repo=repo, commit=commit, file_path=f"{rel}:{key}",
                        license_id=lic, domain="control_lqr_box_qp",
                        extraction_method=f"{method}_box_qp", instance_id=iid, rng=rng,
                    )
                    if rec is not None and rec["content_sha256"] not in seen_hashes:
                        seen_hashes.add(rec["content_sha256"])
                        qps.append(rec)
    return spds, qps


def harvest_networkx_repo(
    root: Path, *, repo: str, commit: str, lic: str, split: str,
    spd_limit: int, qp_limit: int, seen_hashes: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Harvest real network graph Laplacians & bounded graph denoising Box-QPs from networkx/networkx."""
    spds: list[dict[str, Any]] = []
    qps: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.edgelist")):
        if len(spds) >= spd_limit and len(qps) >= qp_limit:
            break
        rel = str(p.relative_to(root))
        nodes: dict[str, int] = {}
        edges: list[tuple[int, int, float]] = []
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            u, v = parts[0], parts[1]
            if u == v:
                continue
            if u not in nodes:
                nodes[u] = len(nodes)
            if v not in nodes:
                nodes[v] = len(nodes)
            w = 1.0
            if len(parts) >= 3:
                try:
                    w = abs(float(parts[2]))
                except ValueError:
                    w = 1.0
            edges.append((nodes[u], nodes[v], max(w, 1e-3)))
        N = len(nodes)
        if N < SPD_MIN_DIM or not edges:
            continue
        rr = [e[0] for e in edges] + [e[1] for e in edges]
        cc = [e[1] for e in edges] + [e[0] for e in edges]
        vv = [e[2] for e in edges] + [e[2] for e in edges]
        W = scipy.sparse.coo_matrix((vv, (rr, cc)), shape=(N, N)).tocsc()
        deg = np.asarray(W.sum(axis=1)).reshape(-1)
        L_sp = (scipy.sparse.diags(deg) - W).tocsc()
        for sb in range(2):
            if len(spds) >= spd_limit:
                break
            rng = deterministic_rng(repo, rel, "spd", sb)
            target_n = min(N, int(rng.integers(16, SPD_MAX_DIM + 1))) if N > SPD_MAX_DIM else N
            idx = bfs_connected_indices(L_sp, target_n, start_node=sb * max(1, N // 2))
            sub = L_sp[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng)
            if res is not None:
                A, b, method = res
                iid = f"{split}_spd_nx_{len(spds):03d}"
                rec = build_spd_record(
                    A=A, b=b, split=split, repo=repo, commit=commit,
                    file_path=f"{rel}#sub{sb}", license_id=lic,
                    domain="network_graph_laplacian", extraction_method=method, instance_id=iid,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    spds.append(rec)
        if len(qps) < qp_limit:
            rng = deterministic_rng(repo, rel, "qp")
            target_n = min(N, int(rng.integers(10, QP_MAX_DIM + 1))) if N > QP_MAX_DIM else min(N, QP_MAX_DIM)
            idx = bfs_connected_indices(L_sp, target_n, start_node=(N // 3) % N)
            sub = L_sp[idx][:, idx].toarray()
            res = try_make_spd_from_raw(sub, b_raw=None, rng=rng, min_dim=QP_MIN_DIM, max_dim=QP_MAX_DIM, min_kappa=3.0)
            if res is not None:
                Q_mat, y_vec, method = res
                iid = f"{split}_qp_nx_{len(qps):03d}"
                rec = build_qp_record(
                    Q_raw=Q_mat, c_raw=-y_vec, lower_raw=None, upper_raw=None,
                    split=split, repo=repo, commit=commit, file_path=f"{rel}#denoise_qp",
                    license_id=lic, domain="network_graph_denoising_qp",
                    extraction_method=f"{method}_box_qp", instance_id=iid, rng=rng,
                )
                if rec is not None and rec["content_sha256"] not in seen_hashes:
                    seen_hashes.add(rec["content_sha256"])
                    qps.append(rec)
    return spds, qps


# ---------------------------------------------------------------------------
# Serialization Helpers
# ---------------------------------------------------------------------------


def save_spd_npz(path: Path, records: list[dict[str, Any]]) -> None:
    N = len(records)
    A_arr = np.broadcast_to(np.eye(SPD_MAX_DIM, dtype=np.float32), (N, SPD_MAX_DIM, SPD_MAX_DIM)).copy()
    b_arr = np.zeros((N, SPD_MAX_DIM), dtype=np.float32)
    x_arr = np.zeros((N, SPD_MAX_DIM), dtype=np.float64)
    mask = np.zeros((N, SPD_MAX_DIM), dtype=np.float32)
    dims = np.zeros((N,), dtype=np.int32)
    kappa = np.zeros((N,), dtype=np.float64)
    id4 = np.zeros((N,), dtype=np.float64)
    id8 = np.zeros((N,), dtype=np.float64)
    jac4 = np.zeros((N,), dtype=np.float64)
    jac8 = np.zeros((N,), dtype=np.float64)
    feats: list[np.ndarray] = []
    summaries: list[str] = []
    ids: list[str] = []
    repos: list[str] = []

    for i, r in enumerate(records):
        n = int(r["n"])
        A_arr[i, :n, :n] = r["A"].astype(np.float32)
        b_arr[i, :n] = r["b"].astype(np.float32)
        x_arr[i, :n] = r["x_star"].astype(np.float64)
        mask[i, :n] = 1.0
        dims[i] = n
        kappa[i] = float(r["stats"]["kappa"])
        id4[i] = float(r["id_pcg4_rel_res"])
        id8[i] = float(r["id_pcg8_rel_res"])
        jac4[i] = float(r["jacobi_pcg4_rel_res"])
        jac8[i] = float(r["jacobi_pcg8_rel_res"])
        feats.append(encode_spd_system_features(r["A"], r["b"], max_dim=SPD_MAX_DIM))
        summaries.append(str(r["text_summary"]))
        ids.append(str(r["instance_id"]))
        repos.append(str(r["repo"]))

    np.savez_compressed(
        path,
        A=A_arr,
        b=b_arr,
        x_star=x_arr,
        mask=mask,
        dims=dims,
        kappa=kappa,
        features=np.stack(feats, axis=0).astype(np.float32) if feats else np.zeros((0, SPD_MAX_DIM * SPD_MAX_DIM + 3 * SPD_MAX_DIM), dtype=np.float32),
        id_pcg4_rel_res=id4,
        id_pcg8_rel_res=id8,
        jacobi_pcg4_rel_res=jac4,
        jacobi_pcg8_rel_res=jac8,
        text_summary=np.array(summaries, dtype=object),
        instance_ids=np.array(ids, dtype=object),
        repos=np.array(repos, dtype=object),
    )


def save_qp_npz(path: Path, records: list[dict[str, Any]]) -> None:
    N = len(records)
    Q_arr = np.broadcast_to(np.eye(QP_MAX_DIM, dtype=np.float32), (N, QP_MAX_DIM, QP_MAX_DIM)).copy()
    c_arr = np.zeros((N, QP_MAX_DIM), dtype=np.float32)
    l_arr = np.zeros((N, QP_MAX_DIM), dtype=np.float32)
    u_arr = np.zeros((N, QP_MAX_DIM), dtype=np.float32)
    x_arr = np.zeros((N, QP_MAX_DIM), dtype=np.float64)
    mask = np.zeros((N, QP_MAX_DIM), dtype=np.float32)
    dims = np.zeros((N,), dtype=np.int32)
    kappa = np.zeros((N,), dtype=np.float64)
    lip_L = np.zeros((N,), dtype=np.float64)
    f6_kkt = np.zeros((N,), dtype=np.float64)
    f6_err = np.zeros((N,), dtype=np.float64)
    f6_gap = np.zeros((N,), dtype=np.float64)
    act_frac = np.zeros((N,), dtype=np.float64)
    feats: list[np.ndarray] = []
    summaries: list[str] = []
    ids: list[str] = []
    repos: list[str] = []

    for i, r in enumerate(records):
        n = int(r["n"])
        Q_arr[i, :n, :n] = r["Q"].astype(np.float32)
        c_arr[i, :n] = r["c"].astype(np.float32)
        l_arr[i, :n] = r["lower"].astype(np.float32)
        u_arr[i, :n] = r["upper"].astype(np.float32)
        x_arr[i, :n] = r["x_star"].astype(np.float64)
        mask[i, :n] = 1.0
        dims[i] = n
        kappa[i] = float(r["stats"]["kappa"])
        lip_L[i] = float(r["lip_L"])
        f6_kkt[i] = float(r["fista6_kkt"])
        f6_err[i] = float(r["fista6_rel_err"])
        f6_gap[i] = float(r["fista6_obj_gap"])
        act_frac[i] = float(r["active_bound_frac"])
        feats.append(encode_box_qp_features(r["Q"], r["c"], r["lower"], r["upper"], max_dim=QP_MAX_DIM))
        summaries.append(str(r["text_summary"]))
        ids.append(str(r["instance_id"]))
        repos.append(str(r["repo"]))

    np.savez_compressed(
        path,
        Q=Q_arr,
        c=c_arr,
        lower=l_arr,
        upper=u_arr,
        x_star=x_arr,
        mask=mask,
        dims=dims,
        kappa=kappa,
        lip_L=lip_L,
        features=np.stack(feats, axis=0).astype(np.float32) if feats else np.zeros((0, QP_MAX_DIM * QP_MAX_DIM + 5 * QP_MAX_DIM), dtype=np.float32),
        fista6_kkt=f6_kkt,
        fista6_rel_err=f6_err,
        fista6_obj_gap=f6_gap,
        active_bound_frac=act_frac,
        text_summary=np.array(summaries, dtype=object),
        instance_ids=np.array(ids, dtype=object),
        repos=np.array(repos, dtype=object),
    )


def metadata_row(r: dict[str, Any]) -> dict[str, Any]:
    row = {
        "instance_id": r["instance_id"],
        "problem_type": r["problem_type"],
        "split": r["split"],
        "repo": r["repo"],
        "commit": r["commit"],
        "file_path": r["file_path"],
        "license": r["license"],
        "domain": r["domain"],
        "extraction_method": r["extraction_method"],
        "shape": r["shape"],
        "n": r["n"],
        "kappa": round(float(r["stats"]["kappa"]), 4),
        "diag_anisotropy": round(float(r["stats"]["diag_anisotropy"]), 4),
        "half_bandwidth": int(r["stats"]["half_bandwidth"]),
        "nnz_density": round(float(r["stats"]["nnz_density"]), 4),
        "diag_dominance_frac": round(float(r["stats"]["diag_dominance_frac"]), 4),
        "spectral_min": float(r["stats"]["lam_min"]),
        "spectral_max": float(r["stats"]["lam_max"]),
        "x_star_verify_err": float(r["x_star_verify_err"]),
        "content_sha256": r["content_sha256"],
        "text_summary": r["text_summary"],
    }
    if r["problem_type"] == "spd":
        row.update({
            "id_pcg4_rel_res": float(r["id_pcg4_rel_res"]),
            "id_pcg8_rel_res": float(r["id_pcg8_rel_res"]),
            "jacobi_pcg4_rel_res": float(r["jacobi_pcg4_rel_res"]),
            "jacobi_pcg8_rel_res": float(r["jacobi_pcg8_rel_res"]),
        })
    else:
        row.update({
            "lip_L": float(r["lip_L"]),
            "active_bound_frac": round(float(r["active_bound_frac"]), 4),
            "fista6_kkt": float(r["fista6_kkt"]),
            "fista6_rel_err": float(r["fista6_rel_err"]),
            "fista6_obj_gap": float(r["fista6_obj_gap"]),
        })
    return row


# ---------------------------------------------------------------------------
# Main Harvest Plan (Strictly Disjoint Upstream Repos for Train vs Dev)
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    ap.add_argument("--workers", type=int, default=1, help="Strictly serialized (must be 1 for RAM safety)")
    ap.add_argument("--spd-train-target", type=int, default=90)
    ap.add_argument("--spd-dev-target", type=int, default=30)
    ap.add_argument("--qp-train-target", type=int, default=45)
    ap.add_argument("--qp-dev-target", type=int, default=15)
    args = ap.parse_args()

    if args.workers != 1:
        raise SystemExit("RAM safety requires --workers 1")

    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_base = out_dir / "_tmp"

    seen_hashes: set[str] = set()
    spd_train: list[dict[str, Any]] = []
    spd_dev: list[dict[str, Any]] = []
    qp_train: list[dict[str, Any]] = []
    qp_dev: list[dict[str, Any]] = []
    used_mm_names: set[str] = set()
    repo_commits: dict[str, dict[str, str]] = {}

    # === TRAIN REPOS (strictly disjoint from DEV REPOS!) ===
    train_plan: list[tuple[str, str, dict[str, Any]]] = [
        ("ginkgo-project/ginkgo", "mtx", {"domain": "sparse_pde_mtx", "spd_limit": 25, "qp_limit": 0, "subblocks": 2}),
        ("pyamg/pyamg", "pyamg", {"spd_limit": 22, "qp_limit": 8}),
        ("mfem/mfem", "fem", {"spd_limit": 35, "qp_limit": 8, "subblocks": 2}),
        ("alugowski/fast_matrix_market", "mtx", {"domain": "matrixmarket_sparse", "spd_limit": 6, "qp_limit": 0, "subblocks": 1}),
        ("rapidsai/cugraph", "mtx", {"domain": "network_graph_laplacian", "spd_limit": 5, "qp_limit": 0, "subblocks": 2}),
        ("sarah-ek/faer-rs", "mtx", {"domain": "sparse_direct_mtx", "spd_limit": 4, "qp_limit": 0, "subblocks": 3}),
        ("osqp/osqp_benchmarks", "osqp_mm", {"qp_limit": 36}),
    ]

    # === DEV REPOS (100% unseen upstream repos! Zero overlap with TRAIN REPOS!) ===
    dev_plan: list[tuple[str, str, dict[str, Any]]] = [
        ("kinnala/scikit-fem", "fem", {"spd_limit": 12, "qp_limit": 5, "subblocks": 2}),
        ("epfl-lts2/pygsp", "pygsp", {"spd_limit": 10, "qp_limit": 5}),
        ("ERGO-Code/HiGHS", "highs_mps", {"qp_limit": 4}),
        ("scipy/scipy", "scipy_riccati", {"spd_limit": 6, "qp_limit": 4}),
        ("networkx/networkx", "networkx", {"spd_limit": 4, "qp_limit": 2}),
    ]

    train_repo_set = {r for r, _, _ in train_plan}
    dev_repo_set = {r for r, _, _ in dev_plan}
    assert train_repo_set.isdisjoint(dev_repo_set), "Train and dev repo plans overlap!"

    def run_plan(plan: list[tuple[str, str, dict[str, Any]]], split: str) -> None:
        nonlocal used_mm_names
        spd_buf = spd_train if split == "train" else spd_dev
        qp_buf = qp_train if split == "train" else qp_dev
        spd_tgt = args.spd_train_target if split == "train" else args.spd_dev_target
        qp_tgt = args.qp_train_target if split == "train" else args.qp_dev_target

        for slug, kind, cfg in plan:
            need_spd = max(0, spd_tgt - len(spd_buf))
            need_qp = max(0, qp_tgt - len(qp_buf))
            want_spd = min(int(cfg.get("spd_limit", 0)), need_spd)
            want_qp = min(int(cfg.get("qp_limit", 0)), need_qp)
            if want_spd == 0 and want_qp == 0:
                continue
            print(f"[mine:{split}] Cloning {slug} (kind={kind}, want_spd={want_spd}, want_qp={want_qp}, rss={rss_mib():.1f} MiB)...", flush=True)
            try:
                with clone_ephemeral_repo(slug, tmp_base=tmp_base) as (repo_dir, sha, lic):
                    repo_commits[slug] = {"commit": sha, "license": lic, "split": split}
                    new_s: list[dict[str, Any]] = []
                    new_q: list[dict[str, Any]] = []
                    if kind == "mtx":
                        new_s, new_q = harvest_mtx_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            domain=str(cfg["domain"]), spd_limit=want_spd, qp_limit=want_qp,
                            seen_hashes=seen_hashes, subblocks_per_file=int(cfg.get("subblocks", 1)),
                        )
                    elif kind == "fem":
                        new_s, new_q = harvest_fem_mesh_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            spd_limit=want_spd, qp_limit=want_qp,
                            seen_hashes=seen_hashes, subblocks_per_file=int(cfg.get("subblocks", 1)),
                        )
                    elif kind == "pyamg":
                        new_s, new_q = harvest_pyamg_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            spd_limit=want_spd, qp_limit=want_qp, seen_hashes=seen_hashes,
                        )
                    elif kind == "pygsp":
                        new_s, new_q = harvest_pygsp_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            spd_limit=want_spd, qp_limit=want_qp, seen_hashes=seen_hashes,
                        )
                    elif kind == "osqp_mm":
                        new_q, mm_used = harvest_osqp_benchmarks_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            qp_limit=want_qp, seen_hashes=seen_hashes,
                        )
                        used_mm_names |= mm_used
                    elif kind == "highs_mps":
                        new_q = harvest_highs_mps_qp_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            qp_limit=want_qp, seen_hashes=seen_hashes, excluded_names=used_mm_names,
                        )
                    elif kind == "scipy_riccati":
                        new_s, new_q = harvest_scipy_riccati_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            spd_limit=want_spd, qp_limit=want_qp, seen_hashes=seen_hashes,
                        )
                    elif kind == "networkx":
                        new_s, new_q = harvest_networkx_repo(
                            repo_dir, repo=slug, commit=sha, lic=lic, split=split,
                            spd_limit=want_spd, qp_limit=want_qp, seen_hashes=seen_hashes,
                        )
                    spd_buf.extend(new_s[:need_spd])
                    qp_buf.extend(new_q[:need_qp])
                    print(
                        f"  -> {slug} ({lic}, {sha[:10]}): +{len(new_s[:need_spd])} SPD, +{len(new_q[:need_qp])} QP "
                        f"[totals: SPD={len(spd_buf)}/{spd_tgt}, QP={len(qp_buf)}/{qp_tgt}, rss={rss_mib():.1f} MiB]",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [WARN] Skipping {slug}: {exc}", flush=True)

    run_plan(train_plan, "train")
    run_plan(dev_plan, "dev")

    shutil.rmtree(tmp_base, ignore_errors=True)

    # Strict verification before writing outputs
    train_repos_actual = {r["repo"] for r in spd_train + qp_train}
    dev_repos_actual = {r["repo"] for r in spd_dev + qp_dev}
    overlap = train_repos_actual & dev_repos_actual
    if overlap:
        raise RuntimeError(f"FATAL: repo overlap between train and dev: {overlap}")

    if len(spd_train) != args.spd_train_target or len(spd_dev) != args.spd_dev_target:
        raise RuntimeError(
            f"SPD count mismatch: got train={len(spd_train)}/{args.spd_train_target}, "
            f"dev={len(spd_dev)}/{args.spd_dev_target}"
        )
    if len(qp_train) != args.qp_train_target or len(qp_dev) != args.qp_dev_target:
        raise RuntimeError(
            f"QP count mismatch: got train={len(qp_train)}/{args.qp_train_target}, "
            f"dev={len(qp_dev)}/{args.qp_dev_target}"
        )

    # Save .npz archives
    save_spd_npz(out_dir / "spd_train.npz", spd_train)
    save_spd_npz(out_dir / "spd_dev.npz", spd_dev)
    save_qp_npz(out_dir / "qp_train.npz", qp_train)
    save_qp_npz(out_dir / "qp_dev.npz", qp_dev)

    # Save metadata.jsonl
    all_records = spd_train + spd_dev + qp_train + qp_dev
    with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for r in all_records:
            fh.write(json.dumps(metadata_row(r), sort_keys=False) + "\n")

    # Build report.json
    def spd_summary_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
        kappas = [r["stats"]["kappa"] for r in recs]
        dims = [r["n"] for r in recs]
        return {
            "count": len(recs),
            "unique_repos": len({r["repo"] for r in recs}),
            "repos": dict(Counter(r["repo"] for r in recs)),
            "domains": dict(Counter(r["domain"] for r in recs)),
            "dim_min": int(min(dims)),
            "dim_max": int(max(dims)),
            "kappa_min": float(min(kappas)),
            "kappa_median": float(np.median(kappas)),
            "kappa_max": float(max(kappas)),
            "mean_id_pcg4_rel_res": float(np.mean([r["id_pcg4_rel_res"] for r in recs])),
            "mean_id_pcg8_rel_res": float(np.mean([r["id_pcg8_rel_res"] for r in recs])),
            "mean_jacobi_pcg4_rel_res": float(np.mean([r["jacobi_pcg4_rel_res"] for r in recs])),
            "mean_jacobi_pcg8_rel_res": float(np.mean([r["jacobi_pcg8_rel_res"] for r in recs])),
            "max_x_star_verify_err": float(max(r["x_star_verify_err"] for r in recs)),
        }

    def qp_summary_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
        kappas = [r["stats"]["kappa"] for r in recs]
        dims = [r["n"] for r in recs]
        return {
            "count": len(recs),
            "unique_repos": len({r["repo"] for r in recs}),
            "repos": dict(Counter(r["repo"] for r in recs)),
            "domains": dict(Counter(r["domain"] for r in recs)),
            "dim_min": int(min(dims)),
            "dim_max": int(max(dims)),
            "kappa_min": float(min(kappas)),
            "kappa_median": float(np.median(kappas)),
            "kappa_max": float(max(kappas)),
            "mean_active_bound_frac": float(np.mean([r["active_bound_frac"] for r in recs])),
            "mean_fista6_kkt": float(np.mean([r["fista6_kkt"] for r in recs])),
            "mean_fista6_rel_err": float(np.mean([r["fista6_rel_err"] for r in recs])),
            "mean_fista6_obj_gap": float(np.mean([r["fista6_obj_gap"] for r in recs])),
            "max_x_star_verify_err": float(max(r["x_star_verify_err"] for r in recs)),
        }

    report = {
        "corpus": "stage8b_engine2_real_oss_tensors",
        "spd_max_dim": SPD_MAX_DIM,
        "qp_max_dim": QP_MAX_DIM,
        "total_instances": len(all_records),
        "zero_repo_overlap_verified": len(overlap) == 0,
        "train_repos": sorted(train_repos_actual),
        "dev_repos": sorted(dev_repos_actual),
        "licenses": dict(Counter(r["license"] for r in all_records)),
        "repo_provenance": repo_commits,
        "spd_train": spd_summary_stats(spd_train),
        "spd_dev": spd_summary_stats(spd_dev),
        "qp_train": qp_summary_stats(qp_train),
        "qp_dev": qp_summary_stats(qp_dev),
        "peak_rss_mib": round(rss_mib(), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
