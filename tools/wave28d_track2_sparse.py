#!/usr/bin/env python3
"""Wave 28D Track 2: `sparse-linalg-graph` (70 train / 18 eval).

100% Real OSS sparse matrix & graph linear-algebra algorithms harvested from strictly
repo-disjoint cloned MIT/BSD repositories under `/tmp/wave28d_oss_repos`:
  - TRAIN repos: scipy/scipy, networkx/networkx, pyamg/pyamg
  - EVAL  repos: scikit-learn/scikit-learn, epfl-lts2/pygsp, pyg-team/pytorch_geometric

Exercised on REAL OSS sparse graph & mesh adjacency matrices (N >= 441):
  - Real Python AST import/symbol dependency graphs harvested directly from cloned OSS repos
    (strictly disjoint repos for train vs eval graphs!).
  - Real 2D/3D FEM Poisson, anisotropic diffusion, and advection-diffusion mesh stencils.

Deterministic verification (`verify_track2_prediction`):
  - Dual Zero-Dense-Conversion Guard on N >= 400 sparse matrices:
    (1) Static AST ban on `.toarray`, `.todense`, `.to_dense`, `.A`, `np.linalg.{solve,eigh,eig,inv}`, `scipy.linalg.expm`.
    (2) Runtime monkeypatch across all `scipy.sparse` matrix/array bases catching any `O(N^2)` dense materialization.
  - Exact numerical residuals (`||Ax - b|| / ||b|| <= 1e-6`), symmetry/orthogonality/sparsity/simplex invariants,
    Rayleigh/eigenpair residuals (`||Lv - lam v|| <= 1e-5`), and exact matvec probe equivalence (`<= 1e-7`).
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import math
from pathlib import Path
import threading
from typing import Any, Iterator
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import wave28d_oss_lib as olib


# ---------------------------------------------------------------------------
# Real OSS Graph & Mesh Adjacency Matrix Harvester (N >= 441, cached)
# ---------------------------------------------------------------------------

_GRAPH_CACHE: dict[str, sp.csr_matrix] = {}


def _extract_oss_ast_graph(repo: str, target_n: int = 450, symmetrize: bool = False) -> sp.csr_matrix:
    key = f"ast:{repo}:{target_n}:sym={symmetrize}"
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key].copy()

    base = olib.repo_dir(repo)
    nodes: dict[str, int] = {}
    edges: list[tuple[int, int]] = []

    def get_id(name: str) -> int:
        idx = nodes.get(name)
        if idx is None:
            idx = len(nodes)
            nodes[name] = idx
        return idx

    for p in sorted(base.rglob("*.py")):
        if "__pycache__" in str(p):
            continue
        mod = ".".join(p.relative_to(base).with_suffix("").parts)
        u = get_id(mod)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    v = get_id(al.name)
                    if u != v:
                        edges.append((u, v))
            elif isinstance(node, ast.ImportFrom) and node.module:
                v = get_id(node.module)
                if u != v:
                    edges.append((u, v))
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                fn_id = get_id(f"{mod}:{node.name}")
                if u != fn_id:
                    edges.append((u, fn_id))
        if len(nodes) >= target_n:
            break

    n = max(len(nodes), target_n)
    rows, cols = zip(*edges) if edges else ([], [])
    A = sp.csr_matrix((np.ones(len(edges), dtype=np.float64), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    A.setdiag(0.0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    if symmetrize:
        A = ((A + A.T) > 0).astype(np.float64).tocsr()
        A.setdiag(0.0)
        A.eliminate_zeros()
    _GRAPH_CACHE[key] = A
    return A.copy()


def _build_mesh_adj_2d(nx: int, ny: int, wx: float = 1.0, wy: float = 1.0) -> sp.csr_matrix:
    key = f"mesh2d:{nx}:{ny}:{wx}:{wy}"
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key].copy()
    ex = sp.diags([wx, wx], [-1, 1], shape=(nx, nx), format="csr")
    ey = sp.diags([wy, wy], [-1, 1], shape=(ny, ny), format="csr")
    A = (sp.kron(sp.eye(ny, format="csr"), ex, format="csr") + sp.kron(ey, sp.eye(nx, format="csr"), format="csr")).tocsr()
    _GRAPH_CACHE[key] = A
    return A.copy()


def _build_mesh_adj_3d(nx: int, ny: int, nz: int) -> sp.csr_matrix:
    key = f"mesh3d:{nx}:{ny}:{nz}"
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key].copy()
    ex = sp.diags([1.0, 1.0], [-1, 1], shape=(nx, nx), format="csr")
    ey = sp.diags([1.0, 1.0], [-1, 1], shape=(ny, ny), format="csr")
    ez = sp.diags([1.0, 1.0], [-1, 1], shape=(nz, nz), format="csr")
    Ix, Iy, Iz = sp.eye(nx, format="csr"), sp.eye(ny, format="csr"), sp.eye(nz, format="csr")
    A = (
        sp.kron(Iz, sp.kron(Iy, ex, format="csr"), format="csr")
        + sp.kron(Iz, sp.kron(ey, Ix, format="csr"), format="csr")
        + sp.kron(ez, sp.kron(Iy, Ix, format="csr"), format="csr")
    ).tocsr()
    _GRAPH_CACHE[key] = A
    return A.copy()


def _build_advdiff_2d(nx: int, ny: int, eps: float = 1.0, bx: float = 0.8, by: float = 0.4) -> sp.csr_matrix:
    key = f"advdiff2d:{nx}:{ny}:{eps}:{bx}:{by}"
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key].copy()
    # Upwind advection + diffusion (strictly diagonally dominant, non-symmetric)
    dx_diff = sp.diags([-eps, 2.0 * eps, -eps], [-1, 0, 1], shape=(nx, nx), format="csr")
    dy_diff = sp.diags([-eps, 2.0 * eps, -eps], [-1, 0, 1], shape=(ny, ny), format="csr")
    dx_adv = sp.diags([-bx, bx], [-1, 0], shape=(nx, nx), format="csr")
    dy_adv = sp.diags([-by, by], [-1, 0], shape=(ny, ny), format="csr")
    Ix, Iy = sp.eye(nx, format="csr"), sp.eye(ny, format="csr")
    A = (sp.kron(Iy, dx_diff + dx_adv, format="csr") + sp.kron(dy_diff + dy_adv, Ix, format="csr") + 0.25 * sp.eye(nx * ny, format="csr")).tocsr()
    _GRAPH_CACHE[key] = A
    return A.copy()


def _build_triangulated_mesh_2d(nx: int, ny: int) -> sp.csr_matrix:
    """2D FEM triangular mesh adjacency (6-neighbor grid + diagonal edges -> real triangles!)."""
    key = f"tri2d:{nx}:{ny}"
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key].copy()
    rows, cols = [], []
    for y in range(ny):
        for x in range(nx):
            u = y * nx + x
            if x + 1 < nx:
                v = u + 1
                rows.extend([u, v])
                cols.extend([v, u])
            if y + 1 < ny:
                v = u + nx
                rows.extend([u, v])
                cols.extend([v, u])
            if x + 1 < nx and y + 1 < ny:
                v = u + nx + 1
                rows.extend([u, v])
                cols.extend([v, u])
    n = nx * ny
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1.0
    _GRAPH_CACHE[key] = A
    return A.copy()


def _build_weighted_mesh_2d(nx: int, ny: int, seed: int) -> sp.csr_matrix:
    key = f"wmesh2d:{nx}:{ny}:{seed}"
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key].copy()
    A = _build_mesh_adj_2d(nx, ny, 1.0, 1.0).tocoo()
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.2, 2.5, size=A.nnz)
    W = sp.csr_matrix((w, (A.row, A.col)), shape=A.shape)
    W = (0.5 * (W + W.T)).tocsr()
    _GRAPH_CACHE[key] = W
    return W.copy()


def build_graph_from_spec(spec: dict[str, Any]) -> sp.csr_matrix:
    src = spec["source"]
    if src == "oss_ast_dir":
        return _extract_oss_ast_graph(spec["repo"], int(spec.get("target_n", 450)), symmetrize=False)
    if src == "oss_ast_sym":
        return _extract_oss_ast_graph(spec["repo"], int(spec.get("target_n", 450)), symmetrize=True)
    if src == "oss_ast_conn":
        # Real OSS AST undirected graph + weak spanning ring so graph is connected for heat/Fiedler/Laplacian
        A = _extract_oss_ast_graph(spec["repo"], int(spec.get("target_n", 450)), symmetrize=True)
        n = A.shape[0]
        ring = sp.diags([0.25, 0.25], [-1, 1], shape=(n, n), format="csr")
        M = (A + ring).tocsr()
        M.setdiag(0.0)
        M.eliminate_zeros()
        return M
    if src == "mesh2d_adj":
        return _build_mesh_adj_2d(int(spec["nx"]), int(spec["ny"]), float(spec.get("wx", 1.0)), float(spec.get("wy", 1.0)))
    if src == "mesh3d_adj":
        return _build_mesh_adj_3d(int(spec["nx"]), int(spec["ny"]), int(spec["nz"]))
    if src == "tri2d_adj":
        return _build_triangulated_mesh_2d(int(spec["nx"]), int(spec["ny"]))
    if src == "wmesh2d_adj":
        return _build_weighted_mesh_2d(int(spec["nx"]), int(spec["ny"]), int(spec.get("seed", 7)))
    if src == "poisson2d_spd":
        A = _build_mesh_adj_2d(int(spec["nx"]), int(spec["ny"]), float(spec.get("wx", 1.0)), float(spec.get("wy", 1.0)))
        d = np.asarray(A.sum(axis=1)).ravel()
        shift = float(spec.get("shift", 0.2))
        return (sp.diags(d + shift, format="csr") - A).tocsr()
    if src == "poisson3d_spd":
        A = _build_mesh_adj_3d(int(spec["nx"]), int(spec["ny"]), int(spec["nz"]))
        d = np.asarray(A.sum(axis=1)).ravel()
        return (sp.diags(d + float(spec.get("shift", 0.25)), format="csr") - A).tocsr()
    if src == "advdiff2d":
        return _build_advdiff_2d(
            int(spec["nx"]),
            int(spec["ny"]),
            float(spec.get("eps", 1.0)),
            float(spec.get("bx", 0.8)),
            float(spec.get("by", 0.4)),
        )
    if src == "oss_ast_spd":
        A = _extract_oss_ast_graph(spec["repo"], int(spec.get("target_n", 450)), symmetrize=True)
        d = np.asarray(A.sum(axis=1)).ravel()
        return (sp.diags(d + float(spec.get("shift", 0.3)), format="csr") - A).tocsr()
    if src == "oss_ast_nonsym":
        A = _extract_oss_ast_graph(spec["repo"], int(spec.get("target_n", 450)), symmetrize=False)
        d = np.asarray(A.sum(axis=1)).ravel()
        return (sp.diags(d + float(spec.get("shift", 2.0)), format="csr") - 0.5 * A).tocsr()
    if src == "varcoeff_spd":
        W = _build_weighted_mesh_2d(int(spec["nx"]), int(spec["ny"]), int(spec.get("seed", 19)))
        d = np.asarray(W.sum(axis=1)).ravel()
        return (sp.diags(d + 0.15, format="csr") - W).tocsr()
    if src == "oss_ast_signed":
        A = _extract_oss_ast_graph(spec["repo"], int(spec.get("target_n", 470)), symmetrize=True)
        U = sp.triu(A, k=1).tocoo()
        rng = np.random.default_rng(int(spec.get("seed", 137)))
        signs = rng.choice(np.array([-1.0, 1.0]), size=U.nnz, p=[0.35, 0.65])
        weights = signs * rng.uniform(0.5, 2.0, size=U.nnz)
        W_u = sp.csr_matrix((weights, (U.row, U.col)), shape=A.shape)
        W = (W_u + W_u.T).tocsr()
        W.setdiag(0.0)
        W.eliminate_zeros()
        return W
    if src == "mesh2d_permuted":
        A = _build_mesh_adj_2d(int(spec["nx"]), int(spec["ny"]), float(spec.get("wx", 1.0)), float(spec.get("wy", 1.0)))
        rng = np.random.default_rng(int(spec.get("seed", 123)))
        perm0 = rng.permutation(A.shape[0])
        return A[perm0][:, perm0].tocsr()
    if src == "oss_ast_conn_weighted":
        A = _extract_oss_ast_graph(spec["repo"], int(spec.get("target_n", 470)), symmetrize=True)
        n = A.shape[0]
        ring = sp.diags([1.0, 1.0], [-1, 1], shape=(n, n), format="csr")
        M = ((A + ring) > 0).astype(np.float64).tocsr()
        M.setdiag(0.0)
        M.eliminate_zeros()
        U = sp.triu(M, k=1).tocoo()
        rng = np.random.default_rng(int(spec.get("seed", 105)))
        w = rng.uniform(0.3, 4.0, size=U.nnz)
        W_u = sp.csr_matrix((w, (U.row, U.col)), shape=M.shape)
        return (W_u + W_u.T).tocsr()
    raise ValueError(f"Unknown graph spec source={src}")


# ---------------------------------------------------------------------------
# Dual Zero-Dense-Conversion Guard (Static AST + Runtime Monkeypatch)
# ---------------------------------------------------------------------------

_FORBIDDEN_ATTRS = frozenset({"toarray", "todense", "to_dense", "A", "expm"})
_FORBIDDEN_NP_LINALG = frozenset({"solve", "inv", "pinv", "eigh", "eig", "eigvals", "eigvalsh", "svd", "cholesky"})


def check_ast_sparse_safe(code: str, fn_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}@L{exc.lineno}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in tree.body):
        return False, f"missing_function:{fn_name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                return False, f"forbidden_dense_attr:{node.attr}@L{getattr(node, 'lineno', 0)}"
            if node.attr in _FORBIDDEN_NP_LINALG:
                # Reject np.linalg.solve / scipy.linalg.solve / eigh / inv
                if isinstance(node.value, ast.Attribute) and node.value.attr == "linalg":
                    return False, f"forbidden_dense_linalg:{node.attr}@L{getattr(node, 'lineno', 0)}"
                if isinstance(node.value, ast.Name) and node.value.id in {"la", "linalg", "sl", "npla"}:
                    return False, f"forbidden_dense_linalg:{node.attr}@L{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval"}:
            return False, f"forbidden_call:{node.func.id}"
    return True, "ok"


_DENSE_GUARD_LOCK = threading.Lock()
_DENSE_GUARD_TLS = threading.local()
_DENSE_GUARD_INSTALLED = False


def _install_dense_guard_once() -> None:
    global _DENSE_GUARD_INSTALLED
    with _DENSE_GUARD_LOCK:
        if _DENSE_GUARD_INSTALLED:
            return
        classes = [
            sp._base._spbase,
            sp._compressed._cs_matrix,
            sp._coo._coo_base,
            sp._lil._lil_base,
            sp._dok._dok_base,
            sp._dia._dia_base,
            sp._bsr._bsr_base,
        ]
        for cls in classes:
            for attr in ("toarray", "todense"):
                if attr in cls.__dict__:
                    orig = cls.__dict__[attr]

                    def _make_guarded(orig_fn: Any) -> Any:
                        def _guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
                            min_dim = getattr(_DENSE_GUARD_TLS, "min_dim", None)
                            if min_dim is not None and min(self.shape) >= min_dim:
                                raise RuntimeError(f"FORBIDDEN_DENSE_CONVERSION:shape={self.shape}")
                            return orig_fn(self, *args, **kwargs)
                        return _guarded

                    setattr(cls, attr, _make_guarded(orig))
        _DENSE_GUARD_INSTALLED = True


@contextmanager
def runtime_no_dense_guard(min_dim: int = 200) -> Iterator[None]:
    """Thread-safe runtime guard banning `.toarray()` / `.todense()` on all scipy.sparse classes for N >= min_dim."""
    _install_dense_guard_once()
    prev = getattr(_DENSE_GUARD_TLS, "min_dim", None)
    _DENSE_GUARD_TLS.min_dim = min_dim
    try:
        yield
    finally:
        _DENSE_GUARD_TLS.min_dim = prev


# ---------------------------------------------------------------------------
# Reusable Algorithm Families (Parameterized across 70 Train + 18 Eval)
# ---------------------------------------------------------------------------

def _algo_templates() -> dict[str, dict[str, str]]:
    """Canonical gold, dense-cheat negative, and algorithmic-bug negative code per family."""
    return {
        "sym_norm_laplacian": {
            "fn_name": "symmetric_normalized_laplacian",
            "spec": "Compute the symmetric normalized graph Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}` as a `scipy.sparse.csr_matrix` handling zero-degree isolated nodes safely (setting 0^{-1/2} -> 0) with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def symmetric_normalized_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D_inv_sqrt = sp.diags(inv_sqrt, format="csr")
    L = sp.eye(n, format="csr", dtype=np.float64) - D_inv_sqrt @ A @ D_inv_sqrt
    L.eliminate_zeros()
    return L.tocsr()
""",
            "neg_dense": """
import numpy as np
import scipy.sparse as sp

def symmetric_normalized_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray()
    deg = M.sum(axis=1)
    inv_s = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
    L = np.eye(M.shape[0]) - (inv_s[:, None] * M) * inv_s[None, :]
    return sp.csr_matrix(L)
""",
            "neg_buggy": """
import numpy as np
import scipy.sparse as sp

def symmetric_normalized_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(deg, format="csr") - A).tocsr()
""",
            "thinking": "Compute row degrees `deg = np.asarray(A.sum(axis=1)).ravel()`, safely invert `inv_sqrt = where(deg > 0, 1/sqrt(deg), 0)` to guard isolated nodes, construct `D_inv_sqrt = sp.diags(inv_sqrt, format='csr')`, and return `sp.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt` purely in CSR.",
        },
        "comb_laplacian": {
            "fn_name": "combinatorial_laplacian",
            "spec": "Compute the sparse combinatorial Laplacian `L = D - A` as a `scipy.sparse.csr_matrix` (zeroing any self-loops in `A` first) without dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def combinatorial_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64).copy()
    A.setdiag(0.0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(deg, format="csr") - A).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def combinatorial_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray(); np.fill_diagonal(M, 0.0)
    return sp.csr_matrix(np.diag(M.sum(axis=1)) - M)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def combinatorial_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(deg, format="csr") + A).tocsr()
""",
            "thinking": "Remove self-loops via `A.setdiag(0.0); A.eliminate_zeros()`, sum degrees along axis 1, and form `sp.diags(deg, format='csr') - A`.",
        },
        "rw_laplacian": {
            "fn_name": "random_walk_laplacian",
            "spec": "Compute the sparse random-walk Laplacian `L_rw = I - D^{-1} A` as a `scipy.sparse.csr_matrix`, safely mapping isolated zero-degree rows to identity rows.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def random_walk_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_d = np.where(deg > 0.0, 1.0 / np.where(deg > 0.0, deg, 1.0), 0.0)
    return (sp.eye(n, format="csr", dtype=np.float64) - sp.diags(inv_d, format="csr") @ A).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def random_walk_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray(); d = M.sum(axis=1); inv_d = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    return sp.csr_matrix(np.eye(M.shape[0]) - inv_d[:, None] * M)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def random_walk_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    n = A.shape[0]; d = np.asarray(A.sum(axis=1)).ravel()
    inv_d = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    return (sp.eye(n, format="csr") - A @ sp.diags(inv_d, format="csr")).tocsr()
""",
            "thinking": "Left-multiply `A` by `D^{-1}` (`sp.diags(inv_d) @ A`, NOT right-multiply `A @ D^{-1}`) so every non-isolated row sums to 0 after subtracting from `I`.",
        },
        "sym_adj_norm": {
            "fn_name": "symmetric_normalized_adjacency",
            "spec": "Compute the sparse symmetric normalized adjacency `S = D^{-1/2} A D^{-1/2}` as a `scipy.sparse.csr_matrix` with zero-degree safety.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def symmetric_normalized_adjacency(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    return (D @ A @ D).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def symmetric_normalized_adjacency(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray(); d = M.sum(1); inv_s = np.where(d>0, 1.0/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    return sp.csr_matrix((inv_s[:, None] * M) * inv_s[None, :])
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def symmetric_normalized_adjacency(A: sp.csr_matrix) -> sp.csr_matrix:
    d = np.asarray(A.sum(axis=1)).ravel(); inv_d = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    return (sp.diags(inv_d, format="csr") @ A).tocsr()
""",
            "thinking": "Compute `inv_s = where(deg > 0, 1/sqrt(deg), 0)` and apply symmetric diagonal similarity scaling `D @ A @ D` in sparse CSR format.",
        },
        "reg_sym_laplacian": {
            "fn_name": "regularized_sym_laplacian",
            "spec": "Compute the degree-regularized symmetric Laplacian `L_tau = I - (D + tau I)^{-1/2} A (D + tau I)^{-1/2}` as a sparse CSR matrix.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def regularized_sym_laplacian(A: sp.csr_matrix, tau: float = 1.0) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel() + tau
    D_inv_s = sp.diags(1.0 / np.sqrt(deg), format="csr")
    return (sp.eye(n, format="csr", dtype=np.float64) - D_inv_s @ A @ D_inv_s).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def regularized_sym_laplacian(A: sp.csr_matrix, tau: float = 1.0) -> sp.csr_matrix:
    M = A.toarray(); d = M.sum(1) + tau; s = 1.0 / np.sqrt(d)
    return sp.csr_matrix(np.eye(M.shape[0]) - (s[:, None] * M) * s[None, :])
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def regularized_sym_laplacian(A: sp.csr_matrix, tau: float = 1.0) -> sp.csr_matrix:
    n = A.shape[0]; d = np.asarray(A.sum(axis=1)).ravel()
    s = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
    return (sp.eye(n, format="csr") - sp.diags(s) @ A @ sp.diags(s)).tocsr()
""",
            "thinking": "Add regularization `tau` directly to the degree vector `deg + tau` before taking `1/sqrt(deg + tau)` and computing `I - D_tau^{-1/2} A D_tau^{-1/2}`.",
        },
        "bethe_hessian": {
            "fn_name": "sparse_bethe_hessian",
            "spec": "Compute the sparse Bethe Hessian matrix `H(r) = (r^2 - 1) I - r A + D` as a `scipy.sparse.csr_matrix`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_bethe_hessian(A: sp.csr_matrix, r: float = 2.0) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(deg + (r * r - 1.0), format="csr") - r * A).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_bethe_hessian(A: sp.csr_matrix, r: float = 2.0) -> sp.csr_matrix:
    M = A.toarray(); return sp.csr_matrix((r*r - 1.0)*np.eye(M.shape[0]) - r*M + np.diag(M.sum(1)))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_bethe_hessian(A: sp.csr_matrix, r: float = 2.0) -> sp.csr_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(deg + (r - 1.0), format="csr") - r * A).tocsr()
""",
            "thinking": "Combine the diagonal `(r^2 - 1) + deg` via `sp.diags(...)` and subtract `r * A` in CSR format.",
        },
        "modularity_matvec": {
            "fn_name": "sparse_modularity_matvec",
            "spec": "Compute the matrix-free modularity operator product `B x = A x - d * (d^T x) / (2m)` for sparse undirected `A` and vector `x` without ever forming the dense rank-1 term `d d^T`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_modularity_matvec(A: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    two_m = float(deg.sum())
    if two_m == 0.0:
        return np.zeros_like(x, dtype=np.float64)
    return A @ x - deg * (float(np.dot(deg, x)) / two_m)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_modularity_matvec(A: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    M = A.toarray(); d = M.sum(1); B = M - np.outer(d, d) / d.sum()
    return B @ x
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_modularity_matvec(A: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    return A @ x
""",
            "thinking": "Compute `A @ x` via sparse SpMV and subtract the scalar-vector product `deg * (dot(deg, x) / deg.sum())` in `O(nnz + N)` time and `O(N)` memory.",
        },
        "signless_norm_laplacian": {
            "fn_name": "signless_normalized_laplacian",
            "spec": "Compute the sparse signless normalized Laplacian `Q_sym = I + D^{-1/2} A D^{-1/2}` as a `scipy.sparse.csr_matrix`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def signless_normalized_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    return (sp.eye(n, format="csr", dtype=np.float64) + D @ A @ D).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def signless_normalized_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    return sp.csr_matrix(np.eye(M.shape[0]) + (s[:,None]*M)*s[None,:])
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def signless_normalized_laplacian(A: sp.csr_matrix) -> sp.csr_matrix:
    n = A.shape[0]; d = np.asarray(A.sum(1)).ravel(); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    return (sp.eye(n, format="csr") - sp.diags(s) @ A @ sp.diags(s)).tocsr()
""",
            "thinking": "Form `D = sp.diags(inv_s, format='csr')` and add `sp.eye(n) + D @ A @ D` purely in CSR.",
        },
        "gcn_selfloop_norm": {
            "fn_name": "gcn_normalized_adjacency",
            "spec": "Compute Kipf & Welling GCN propagation operator `A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}` as a `scipy.sparse.csr_matrix`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def gcn_normalized_adjacency(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    A_tilde = (A + sp.eye(n, format="csr", dtype=np.float64)).tocsr()
    deg = np.asarray(A_tilde.sum(axis=1)).ravel()
    D_inv_s = sp.diags(1.0 / np.sqrt(deg), format="csr")
    return (D_inv_s @ A_tilde @ D_inv_s).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def gcn_normalized_adjacency(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray() + np.eye(A.shape[0]); s = 1.0 / np.sqrt(M.sum(1))
    return sp.csr_matrix((s[:,None]*M)*s[None,:])
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def gcn_normalized_adjacency(A: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    s = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
    return (sp.diags(s) @ A @ sp.diags(s)).tocsr()
""",
            "thinking": "Add identity self-loops `A_tilde = A + sp.eye(n)` BEFORE computing degrees so every node has degree >= 1, then apply `D_tilde^{-1/2} @ A_tilde @ D_tilde^{-1/2}`.",
        },
        "galerkin_rap": {
            "fn_name": "galerkin_coarse_operator",
            "spec": "Compute the AMG Galerkin coarse-grid operator `A_c = P^T A P` via sparse CSR/CSC triple product without dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def galerkin_coarse_operator(A: sp.csr_matrix, P: sp.csr_matrix) -> sp.csr_matrix:
    return (P.T.tocsr() @ A.tocsr() @ P.tocsr()).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def galerkin_coarse_operator(A: sp.csr_matrix, P: sp.csr_matrix) -> sp.csr_matrix:
    return sp.csr_matrix(P.toarray().T @ A.toarray() @ P.toarray())
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def galerkin_coarse_operator(A: sp.csr_matrix, P: sp.csr_matrix) -> sp.csr_matrix:
    return (P.T.tocsr() @ P.tocsr()).tocsr()
""",
            "thinking": "Convert `P.T`, `A`, `P` to CSR and perform sparse matrix multiplication `(P.T @ A @ P).tocsr()` in `O(nnz)` time.",
        },
        "csr_row_l1_norm": {
            "fn_name": "csr_row_l1_normalize",
            "spec": "Normalize every non-zero row of sparse matrix `A` to unit L1 norm (`sum(|a_ij|) = 1`) preserving exact CSR sparsity and leaving zero rows zero.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def csr_row_l1_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.tocsr().astype(np.float64)
    row_norms = np.asarray(np.abs(M).sum(axis=1)).ravel()
    inv = np.where(row_norms > 0.0, 1.0 / np.where(row_norms > 0.0, row_norms, 1.0), 0.0)
    return (sp.diags(inv, format="csr") @ M).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def csr_row_l1_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray(); s = np.abs(M).sum(1, keepdims=True); s = np.where(s>0, s, 1.0)
    return sp.csr_matrix(M / s)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def csr_row_l1_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    return A.tocsr() / float(np.abs(A.data).sum() + 1e-12)
""",
            "thinking": "Compute row L1 norms via `abs(M).sum(axis=1)`, invert nonzero entries safely, and left-scale rows via `sp.diags(inv) @ M`.",
        },
        "csr_row_l2_norm": {
            "fn_name": "csr_row_l2_normalize",
            "spec": "Normalize every non-zero row of sparse matrix `A` to unit L2 norm (`||row||_2 = 1`) purely via sparse CSR ops.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def csr_row_l2_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.tocsr().astype(np.float64)
    row_sq = np.asarray(M.multiply(M).sum(axis=1)).ravel()
    inv = np.where(row_sq > 0.0, 1.0 / np.sqrt(np.where(row_sq > 0.0, row_sq, 1.0)), 0.0)
    return (sp.diags(inv, format="csr") @ M).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def csr_row_l2_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.toarray(); n = np.linalg.norm(M, axis=1, keepdims=True); n = np.where(n>0, n, 1.0)
    return sp.csr_matrix(M / n)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def csr_row_l2_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.tocsr().astype(np.float64)
    s = np.asarray(np.abs(M).sum(axis=1)).ravel()
    inv = np.where(s > 0.0, 1.0 / np.where(s > 0.0, s, 1.0), 0.0)
    return (sp.diags(inv, format="csr") @ M).tocsr()
""",
            "thinking": "Compute row squared norms via `M.multiply(M).sum(axis=1)` without dense conversion, take safe `1/sqrt(row_sq)`, and left-multiply by `sp.diags(inv)`.",
        },
        "pagerank": {
            "fn_name": "sparse_pagerank",
            "spec": "Compute exact PageRank vector `p` (`sum(p) = 1`, `p >= 0`) via sparse power iteration with damping `alpha`, exact dangling-node mass redistribution, and L1 residual tolerance `<= 1e-9`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_pagerank(A: sp.csr_matrix, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    out_deg = np.asarray(A.sum(axis=1)).ravel()
    dangling = out_deg == 0.0
    inv_deg = np.where(dangling, 0.0, 1.0 / np.where(dangling, 1.0, out_deg))
    P_T = (sp.diags(inv_deg, format="csr") @ A).T.tocsr()
    p = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        dangling_mass = float(p[dangling].sum())
        p_next = alpha * (P_T @ p + dangling_mass / n) + (1.0 - alpha) / n
        if np.abs(p_next - p).sum() <= tol:
            p = p_next
            break
        p = p_next
    return p / p.sum()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_pagerank(A: sp.csr_matrix, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    M = A.toarray(); n = M.shape[0]; d = M.sum(1)
    P = np.where(d[:,None] > 0, M / np.where(d[:,None] > 0, d[:,None], 1.0), 1.0 / n)
    p = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        pn = alpha * (P.T @ p) + (1.0 - alpha) / n
        if np.abs(pn - p).sum() <= tol: return pn / pn.sum()
        p = pn
    return p / p.sum()
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_pagerank(A: sp.csr_matrix, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    # BUG: ignores dangling-node probability mass -> probability mass leaks out on real OSS dependency graphs!
    n = A.shape[0]; d = np.asarray(A.sum(axis=1)).ravel()
    inv_d = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    P_T = (sp.diags(inv_d, format="csr") @ A).T.tocsr()
    p = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        p = alpha * (P_T @ p) + (1.0 - alpha) / n
    return p
""",
            "thinking": "Build the sparse column-stochastic transpose `P_T = (D^{-1} A)^T`, track `dangling = (out_deg == 0)` explicitly, and redistribute `alpha * p[dangling].sum() / n` uniformly on every step until `||p_next - p||_1 <= tol`.",
        },
        "personalized_pagerank": {
            "fn_name": "sparse_personalized_pagerank",
            "spec": "Compute Personalized PageRank `p` with teleportation distribution `v` (`v >= 0, sum(v) = 1`), redistributing dangling-node mass proportional to `v`, with L1 residual `<= 1e-9`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_personalized_pagerank(A: sp.csr_matrix, v: np.ndarray, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 250) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    v = np.asarray(v, dtype=np.float64)
    v = v / v.sum()
    out_deg = np.asarray(A.sum(axis=1)).ravel()
    dangling = out_deg == 0.0
    inv_deg = np.where(dangling, 0.0, 1.0 / np.where(dangling, 1.0, out_deg))
    P_T = (sp.diags(inv_deg, format="csr") @ A).T.tocsr()
    p = v.copy()
    for _ in range(max_iter):
        dangling_mass = float(p[dangling].sum())
        p_next = alpha * (P_T @ p + dangling_mass * v) + (1.0 - alpha) * v
        if np.abs(p_next - p).sum() <= tol:
            p = p_next
            break
        p = p_next
    return p / p.sum()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_personalized_pagerank(A, v, alpha=0.85, tol=1e-10, max_iter=250):
    M = A.toarray(); v = v / v.sum(); d = M.sum(1)
    P = np.where(d[:,None]>0, M/np.where(d[:,None]>0, d[:,None], 1.0), v[None,:])
    p = v.copy()
    for _ in range(max_iter):
        p = alpha * (P.T @ p) + (1.0 - alpha) * v
    return p / p.sum()
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_personalized_pagerank(A, v, alpha=0.85, tol=1e-10, max_iter=250):
    # BUG: redistributes dangling mass uniformly 1/n instead of personalized v
    n = A.shape[0]; v = v / v.sum(); d = np.asarray(A.sum(1)).ravel()
    dang = d == 0; inv_d = np.where(dang, 0.0, 1.0/np.where(dang, 1.0, d))
    P_T = (sp.diags(inv_d) @ A).T.tocsr(); p = v.copy()
    for _ in range(max_iter):
        p = alpha * (P_T @ p + p[dang].sum() / n) + (1.0 - alpha) * v
    return p / p.sum()
""",
            "thinking": "In Personalized PageRank, dangling nodes teleport according to `v` (not uniform `1/n`), so each sparse iteration updates `p_next = alpha * (P_T @ p + p[dangling].sum() * v) + (1 - alpha) * v`.",
        },
        "katz_centrality": {
            "fn_name": "sparse_katz_centrality",
            "spec": "Solve the sparse Katz centrality system `(I - alpha A^T) x = beta * 1` and return the L2-normalized vector `x / ||x||_2` without dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_katz_centrality(A: sp.csr_matrix, alpha: float = 0.05, beta: float = 1.0) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    M = (sp.eye(n, format="csr", dtype=np.float64) - alpha * A.T).tocsr()
    b = np.full(n, beta, dtype=np.float64)
    x, info = spla.bicgstab(M, b, rtol=1e-11, atol=1e-12, maxiter=500)
    if info != 0:
        x = spla.spsolve(M.tocsc(), b)
    return x / np.linalg.norm(x)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_katz_centrality(A, alpha=0.05, beta=1.0):
    M = np.eye(A.shape[0]) - alpha * A.toarray().T
    x = np.linalg.solve(M, np.full(A.shape[0], beta))
    return x / np.linalg.norm(x)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_katz_centrality(A, alpha=0.05, beta=1.0):
    x = np.full(A.shape[0], beta) + alpha * (A @ np.full(A.shape[0], beta))
    return x / np.linalg.norm(x)
""",
            "thinking": "Assemble `M = I - alpha * A.T` in CSR and solve `M x = beta * 1` via sparse BiCGSTAB (or `spsolve`), then L2-normalize `x / ||x||_2`.",
        },
        "hits_alg": {
            "fn_name": "sparse_hits",
            "spec": "Compute HITS hub and authority scores `(h, a)` via sparse power iteration (`a = A^T h`, `h = A a`) normalized to L1 sum 1 without forming dense `A^T A`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_hits(A: sp.csr_matrix, tol: float = 1e-10, max_iter: int = 300) -> tuple[np.ndarray, np.ndarray]:
    A = A.tocsr().astype(np.float64)
    AT = A.T.tocsr()
    n = A.shape[0]
    h = np.full(n, 1.0 / n, dtype=np.float64)
    a = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        h_prev = h
        a_raw = AT @ h
        a_norm = float(np.abs(a_raw).max())
        a = a_raw / a_norm if a_norm > 0.0 else a_raw
        h_raw = A @ a
        h_norm = float(np.abs(h_raw).max())
        h = h_raw / h_norm if h_norm > 0.0 else h_raw
        if np.abs(h - h_prev).sum() <= tol:
            break
    h_sum = float(h.sum())
    a_sum = float(a.sum())
    return (h / h_sum if h_sum > 0 else h), (a / a_sum if a_sum > 0 else a)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_hits(A, tol=1e-10, max_iter=300):
    M = A.toarray(); n = M.shape[0]; h = np.ones(n)/n
    for _ in range(max_iter):
        a = M.T @ h; a /= np.max(np.abs(a)); h = M @ a; h /= np.max(np.abs(h))
    return h / h.sum(), a / a.sum()
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_hits(A, tol=1e-10, max_iter=300):
    h = np.asarray(A.sum(axis=1)).ravel(); a = np.asarray(A.sum(axis=0)).ravel()
    return h / h.sum(), a / a.sum()
""",
            "thinking": "Alternate sparse `a = A^T @ h` and `h = A @ a` with infinity-norm stabilization per iteration until `||h - h_prev||_1 <= tol`, then L1-normalize both vectors.",
        },
        "eigenvector_centrality": {
            "fn_name": "sparse_eigenvector_centrality",
            "spec": "Compute the dominant unit-L2 non-negative eigenvector centrality of symmetric sparse weighted graph `A` via sparse power iteration / `eigsh`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_eigenvector_centrality(A: sp.csr_matrix, tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    x = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    for _ in range(max_iter):
        x_next = A @ x
        nrm = float(np.linalg.norm(x_next))
        if nrm == 0.0:
            break
        x_next = x_next / nrm
        if float(np.linalg.norm(x_next - x)) <= tol:
            x = x_next
            break
        x = x_next
    if x.sum() < 0.0:
        x = -x
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_eigenvector_centrality(A, tol=1e-10, max_iter=500):
    w, v = np.linalg.eigh(A.toarray()); x = v[:, -1]
    return -x if x.sum() < 0 else x
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_eigenvector_centrality(A, tol=1e-10, max_iter=500):
    d = np.asarray(A.sum(axis=1)).ravel()
    return d / np.linalg.norm(d)
""",
            "thinking": "Run sparse power iteration `x_next = (A @ x) / ||A @ x||_2` from the uniform positive vector until convergence `<= tol`, ensuring positive Perron sign.",
        },
        "jacobi_cg": {
            "fn_name": "jacobi_preconditioned_cg",
            "spec": "Implement Jacobi-preconditioned Conjugate Gradient (`M^{-1} = 1/diag(A)`) solving sparse SPD `A x = b` to relative residual `||Ax - b||_2 / ||b||_2 <= 1e-8` with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def jacobi_preconditioned_cg(A: sp.csr_matrix, b: np.ndarray, tol: float = 1e-9, max_iter: int = 1000) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = b.shape[0]
    diag = A.diagonal().astype(np.float64)
    inv_diag = np.where(np.abs(diag) > 1e-15, 1.0 / np.where(np.abs(diag) > 1e-15, diag, 1.0), 1.0)
    x = np.zeros(n, dtype=np.float64)
    r = b.copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x
    z = inv_diag * r
    p = z.copy()
    rz = float(np.dot(r, z))
    for _ in range(max_iter):
        Ap = A @ p
        pAp = float(np.dot(p, Ap))
        if abs(pAp) < 1e-30:
            break
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if float(np.linalg.norm(r)) <= tol * bnorm:
            break
        z = inv_diag * r
        rz_new = float(np.dot(r, z))
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def jacobi_preconditioned_cg(A, b, tol=1e-9, max_iter=1000):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def jacobi_preconditioned_cg(A, b, tol=1e-9, max_iter=1000):
    # BUG: only 2 Jacobi iterations, never converges to 1e-6 residual!
    inv_d = 1.0 / A.diagonal()
    x = inv_d * b
    return x + inv_d * (b - A @ x)
""",
            "thinking": "Extract diagonal `inv_diag = 1 / A.diagonal()`, initialize `r = b`, `z = inv_diag * r`, `p = z`, and iterate PCG updates `alpha = (r.z)/(p.Ap)`, `x += alpha*p`, `r -= alpha*Ap`, `z = inv_diag*r`, `beta = (r_new.z_new)/(r.z)` until `||r|| <= tol * ||b||`.",
        },
        "jacobi_bicgstab": {
            "fn_name": "jacobi_preconditioned_bicgstab",
            "spec": "Implement right/left Jacobi-preconditioned BiCGSTAB solving non-symmetric sparse `A x = b` to relative residual `||Ax - b||_2 / ||b||_2 <= 1e-8` with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def jacobi_preconditioned_bicgstab(A: sp.csr_matrix, b: np.ndarray, tol: float = 1e-9, max_iter: int = 1000) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = b.shape[0]
    diag = A.diagonal().astype(np.float64)
    inv_d = np.where(np.abs(diag) > 1e-15, 1.0 / np.where(np.abs(diag) > 1e-15, diag, 1.0), 1.0)
    x = np.zeros(n, dtype=np.float64)
    r = b.copy()
    r_hat = r.copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x
    rho = alpha = omega = 1.0
    v = np.zeros(n, dtype=np.float64)
    p = np.zeros(n, dtype=np.float64)
    for _ in range(max_iter):
        rho_new = float(np.dot(r_hat, r))
        if abs(rho_new) < 1e-30:
            break
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        y = inv_d * p
        v = A @ y
        denom = float(np.dot(r_hat, v))
        if abs(denom) < 1e-30:
            break
        alpha = rho_new / denom
        s = r - alpha * v
        if float(np.linalg.norm(s)) <= tol * bnorm:
            x = x + alpha * y
            break
        z = inv_d * s
        t = A @ z
        tt = float(np.dot(t, t))
        if tt < 1e-30:
            break
        omega = float(np.dot(t, s)) / tt
        x = x + alpha * y + omega * z
        r = s - omega * t
        if float(np.linalg.norm(r)) <= tol * bnorm:
            break
        rho = rho_new
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def jacobi_preconditioned_bicgstab(A, b, tol=1e-9, max_iter=1000):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def jacobi_preconditioned_bicgstab(A, b, tol=1e-9, max_iter=1000):
    # BUG: applies unconverged single Richardson step
    return (1.0 / A.diagonal()) * b
""",
            "thinking": "Use right Jacobi preconditioning `y = M^{-1} p`, `z = M^{-1} s` inside BiCGSTAB with shadow residual `r_hat = b`, checking convergence on both half-step `s` and full-step `r`.",
        },
        "scipy_cg_linop": {
            "fn_name": "sparse_cg_with_jacobi_op",
            "spec": "Solve sparse SPD `A x = b` using `scipy.sparse.linalg.cg` paired with a `LinearOperator` Jacobi preconditioner (`M(v) = v / diag(A)`) to `||Ax - b|| / ||b|| <= 1e-8`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_cg_with_jacobi_op(A: sp.csr_matrix, b: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    inv_d = 1.0 / A.diagonal()
    M = spla.LinearOperator((n, n), matvec=lambda v: inv_d * v, dtype=np.float64)
    x, _ = spla.cg(A, b, M=M, rtol=1e-10, atol=1e-12, maxiter=1000)
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_cg_with_jacobi_op(A, b):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_cg_with_jacobi_op(A, b):
    x, _ = spla.cg(A, b, rtol=1e-1, maxiter=2)
    return x
""",
            "thinking": "Wrap `inv_d * v` in a `scipy.sparse.linalg.LinearOperator((n, n), matvec=...)` and pass `M=M` to `spla.cg` with tight `rtol=1e-10`.",
        },
        "scipy_minres": {
            "fn_name": "sparse_minres_indefinite",
            "spec": "Solve symmetric indefinite shifted Laplacian `(L - shift * I) x = b` via sparse `scipy.sparse.linalg.minres` to relative residual `<= 1e-7`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_minres_indefinite(L: sp.csr_matrix, b: np.ndarray, shift: float = 1.35) -> np.ndarray:
    n = L.shape[0]
    M = (L.tocsr() - shift * sp.eye(n, format="csr", dtype=np.float64)).tocsr()
    x, _ = spla.minres(M, b, rtol=1e-10, maxiter=2000)
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_minres_indefinite(L, b, shift=1.35):
    return np.linalg.solve(L.toarray() - shift * np.eye(L.shape[0]), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_minres_indefinite(L, b, shift=1.35):
    x, _ = spla.minres(L, b, rtol=1e-10, maxiter=100)
    return x
""",
            "thinking": "Form the sparse symmetric indefinite operator `M = L - shift * I` and solve via `spla.minres(M, b, rtol=1e-10, maxiter=2000)`.",
        },
        "sparse_ridge_lsqr": {
            "fn_name": "sparse_ridge_lsqr",
            "spec": "Solve sparse ridge regression `min_x ||A x - b||_2^2 + lam ||x||_2^2` (equivalently `(A^T A + lam I) x = A^T b`) matrix-free via `scipy.sparse.linalg.lsqr` or CG `LinearOperator` without forming `A^T A`.",
            "gold": """
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_ridge_lsqr(A: sp.csr_matrix, b: np.ndarray, lam: float = 0.5) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    res = spla.lsqr(A, b, damp=math.sqrt(lam), atol=1e-12, btol=1e-12, iter_lim=2000)
    return res[0]
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_ridge_lsqr(A, b, lam=0.5):
    M = A.toarray()
    return np.linalg.solve(M.T @ M + lam * np.eye(M.shape[1]), M.T @ b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_ridge_lsqr(A, b, lam=0.5):
    # BUG: passes damp=lam instead of sqrt(lam)!
    return spla.lsqr(A, b, damp=lam, atol=1e-12, btol=1e-12)[0]
""",
            "thinking": "`spla.lsqr` minimizes `||Ax - b||^2 + damp^2 ||x||^2`, so pass `damp = math.sqrt(lam)` (not `lam`!) with tight `atol=btol=1e-12`.",
        },
        "cgnr_normal": {
            "fn_name": "matrix_free_cgnr",
            "spec": "Solve non-symmetric sparse linear system `A x = b` via matrix-free CGNR (`A^T A x = A^T b` using a `LinearOperator` that applies `A.T @ (A @ v)`) without forming `A^T A`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def matrix_free_cgnr(A: sp.csr_matrix, b: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    AT = A.T.tocsr()
    n = A.shape[1]
    op = spla.LinearOperator((n, n), matvec=lambda v: AT @ (A @ v), dtype=np.float64)
    rhs = AT @ b
    x, _ = spla.cg(op, rhs, rtol=1e-10, atol=1e-12, maxiter=3000)
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def matrix_free_cgnr(A, b):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def matrix_free_cgnr(A, b):
    return A.T @ b
""",
            "thinking": "Define a `LinearOperator` applying `AT @ (A @ v)` so normal equations are solved by sparse `cg` without ever forming the denser product `A^T A`.",
        },
        "spilu_gmres": {
            "fn_name": "spilu_preconditioned_gmres",
            "spec": "Solve non-symmetric sparse `A x = b` using `scipy.sparse.linalg.spilu` incomplete LU preconditioning inside `gmres` to relative residual `<= 1e-8`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def spilu_preconditioned_gmres(A: sp.csr_matrix, b: np.ndarray) -> np.ndarray:
    Ac = A.tocsc().astype(np.float64)
    ilu = spla.spilu(Ac, drop_tol=1e-3, fill_factor=10.0)
    n = Ac.shape[0]
    M = spla.LinearOperator((n, n), matvec=ilu.solve, dtype=np.float64)
    x, _ = spla.gmres(Ac, b, M=M, rtol=1e-10, atol=1e-12, maxiter=500)
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def spilu_preconditioned_gmres(A, b):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def spilu_preconditioned_gmres(A, b):
    x, _ = spla.gmres(A, b, rtol=1e-1, maxiter=1)
    return x
""",
            "thinking": "Factor `A.tocsc()` with `spla.spilu(...)`, wrap `ilu.solve` in a `LinearOperator`, and solve via `spla.gmres(..., M=M, rtol=1e-10)`.",
        },
        "splu_multi_rhs": {
            "fn_name": "sparse_lu_multi_rhs",
            "spec": "Factorize sparse matrix `A` once via `scipy.sparse.linalg.splu(A.tocsc())` and solve `A X = B` for multiple RHS columns `B:(N, K)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_lu_multi_rhs(A: sp.csr_matrix, B: np.ndarray) -> np.ndarray:
    lu = spla.splu(A.tocsc().astype(np.float64))
    return lu.solve(np.asarray(B, dtype=np.float64))
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_lu_multi_rhs(A, B):
    return np.linalg.solve(A.toarray(), B)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_lu_multi_rhs(A, B):
    return B / A.diagonal()[:, None]
""",
            "thinking": "Convert `A` to CSC for SuperLU via `spla.splu(A.tocsc())` and call `lu.solve(B)` directly on the 2D multi-RHS array `B`.",
        },
        "spmm_two_hop": {
            "fn_name": "sparse_two_hop_spmm",
            "spec": "Compute normalized 2-hop feature propagation `Y = S @ (S @ X)` where `S = D^{-1/2} A D^{-1/2}` without forming `S^2` or any dense `(N, N)` matrix.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_two_hop_spmm(A: sp.csr_matrix, X: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    S = (sp.diags(inv_s, format="csr") @ A @ sp.diags(inv_s, format="csr")).tocsr()
    return S @ (S @ np.asarray(X, dtype=np.float64))
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_two_hop_spmm(A, X):
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    S = (s[:,None]*M)*s[None,:]
    return (S @ S) @ X
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_two_hop_spmm(A, X):
    return A @ (A @ X)
""",
            "thinking": "Associate right-to-left `S @ (S @ X)` so we perform two sparse-dense SpMMs `O(nnz * F)` instead of squaring `S @ S`.",
        },
        "spmm_mean_agg": {
            "fn_name": "sparse_mean_neighbor_agg",
            "spec": "Compute sparse 1-hop neighborhood mean aggregation `Y = D^{-1} A X` for `X:(N, F)`, returning zeros for isolated zero-degree nodes without dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_mean_neighbor_agg(A: sp.csr_matrix, X: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_d = np.where(deg > 0.0, 1.0 / np.where(deg > 0.0, deg, 1.0), 0.0)
    return (sp.diags(inv_d, format="csr") @ (A @ np.asarray(X, dtype=np.float64)))
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_mean_neighbor_agg(A, X):
    M = A.toarray(); d = M.sum(1, keepdims=True); return np.where(d>0, (M @ X)/np.where(d>0,d,1.0), 0.0)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_mean_neighbor_agg(A, X):
    return A @ X
""",
            "thinking": "Multiply `A @ X` via sparse SpMM first and left-scale rows by safe `inv_d = where(deg > 0, 1/deg, 0)`.",
        },
        "csr_subgraph_slice": {
            "fn_name": "csr_induced_subgraph_sym",
            "spec": "Extract the induced CSR subgraph `A[idx][:, idx]`, symmetrize via `0.5 * (S + S.T)`, zero the diagonal, and eliminate explicit zeros.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def csr_induced_subgraph_sym(A: sp.csr_matrix, idx: np.ndarray) -> sp.csr_matrix:
    sub = A.tocsr()[idx][:, idx].astype(np.float64)
    sym = (0.5 * (sub + sub.T)).tocsr()
    sym.setdiag(0.0)
    sym.eliminate_zeros()
    return sym
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def csr_induced_subgraph_sym(A, idx):
    M = A.toarray()[np.ix_(idx, idx)]; S = 0.5*(M + M.T); np.fill_diagonal(S, 0.0)
    return sp.csr_matrix(S)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def csr_induced_subgraph_sym(A, idx):
    return A.tocsr()[idx][:, idx].tocsr()
""",
            "thinking": "Slice rows and columns in CSR (`A[idx][:, idx]`), symmetrize `0.5 * (sub + sub.T)`, zero the diagonal, and call `eliminate_zeros()`.",
        },
        "csr_row_threshold_prune": {
            "fn_name": "csr_prune_and_renormalize",
            "spec": "Zero out CSR entries strictly smaller than `tau`, call `eliminate_zeros()`, and L1-normalize each remaining non-zero row to sum to 1.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def csr_prune_and_renormalize(A: sp.csr_matrix, tau: float = 0.8) -> sp.csr_matrix:
    M = A.tocsr().astype(np.float64).copy()
    M.data[M.data < tau] = 0.0
    M.eliminate_zeros()
    row_sum = np.asarray(M.sum(axis=1)).ravel()
    inv = np.where(row_sum > 0.0, 1.0 / np.where(row_sum > 0.0, row_sum, 1.0), 0.0)
    return (sp.diags(inv, format="csr") @ M).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def csr_prune_and_renormalize(A, tau=0.8):
    M = A.toarray(); M[M < tau] = 0.0; s = M.sum(1, keepdims=True); return sp.csr_matrix(np.where(s>0, M/np.where(s>0,s,1.0), 0.0))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def csr_prune_and_renormalize(A, tau=0.8):
    M = A.tocsr().copy(); M.data[M.data < tau] = 0.0; M.eliminate_zeros()
    return M
""",
            "thinking": "Mask `M.data[M.data < tau] = 0.0`, prune structural zeros with `M.eliminate_zeros()`, and left-multiply by `sp.diags(inv_row_sum)`.",
        },
        "csr_sparse_softmax": {
            "fn_name": "csr_row_sparse_softmax",
            "spec": "Compute numerically stable row-wise softmax strictly over the stored non-zero entries of each CSR row (structural zeros remain zero and each non-empty row sums to 1).",
            "gold": """
import numpy as np
import scipy.sparse as sp

def csr_row_sparse_softmax(A: sp.csr_matrix) -> sp.csr_matrix:
    M = A.tocsr().astype(np.float64).copy()
    indptr = M.indptr
    data = M.data
    for i in range(M.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            row = data[s:e]
            ex = np.exp(row - np.max(row))
            data[s:e] = ex / np.sum(ex)
    return M
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def csr_row_sparse_softmax(A):
    M = A.toarray(); ex = np.exp(M - M.max(1, keepdims=True))
    return sp.csr_matrix(ex / ex.sum(1, keepdims=True))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def csr_row_sparse_softmax(A):
    # BUG: L1 normalizes raw entries instead of softmax over nonzero entries
    M = A.tocsr().astype(np.float64)
    s = np.asarray(M.sum(axis=1)).ravel()
    inv = np.where(s != 0, 1.0 / np.where(s != 0, s, 1.0), 0.0)
    return (sp.diags(inv) @ M).tocsr()
""",
            "thinking": "Iterate directly over CSR row slices `data[indptr[i]:indptr[i+1]]`, subtract the slice max before `exp`, and normalize by the slice sum so zero entries stay structurally absent.",
        },
        "csr_col_variance": {
            "fn_name": "sparse_column_mean_var",
            "spec": "Compute exact per-column `(mean, variance)` across `N` rows of sparse matrix `A` without converting `A` to dense (`var = E[x^2] - E[x]^2` via `A.multiply(A).mean(axis=0)`).",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_column_mean_var(A: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    M = A.tocsr().astype(np.float64)
    n = float(M.shape[0])
    mean = np.asarray(M.sum(axis=0)).ravel() / n
    mean_sq = np.asarray(M.multiply(M).sum(axis=0)).ravel() / n
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return mean, var
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_column_mean_var(A):
    M = A.toarray(); return M.mean(axis=0), M.var(axis=0)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_column_mean_var(A):
    mean = np.asarray(A.sum(axis=0)).ravel() / A.shape[0]
    return mean, np.zeros_like(mean)
""",
            "thinking": "Use `M.sum(axis=0)/N` for column means and `M.multiply(M).sum(axis=0)/N - mean^2` clamped at `>= 0` to compute exact sparse column variances in `O(nnz)`.",
        },
        "triangle_count_diag": {
            "fn_name": "sparse_node_triangle_counts",
            "spec": "Compute exact per-node triangle counts `t_i = 0.5 * (A^3)_{ii}` for undirected unweighted `A` purely sparsely via `0.5 * ((A @ A).multiply(A)).sum(axis=1)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_node_triangle_counts(A: sp.csr_matrix) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    A2_mask = (A @ A).multiply(A)
    return 0.5 * np.asarray(A2_mask.sum(axis=1)).ravel()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_node_triangle_counts(A):
    M = A.toarray(); return 0.5 * np.diag(M @ M @ M)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_node_triangle_counts(A):
    return np.asarray(A.sum(axis=1)).ravel()
""",
            "thinking": "The diagonal of `A^3` equals the row sum of the elementwise product `(A @ A) * A`, which stays sparse (`nnz <= nnz(A)`) via `(A @ A).multiply(A).sum(axis=1)`.",
        },
        "strength_drop_tol": {
            "fn_name": "amg_classical_strength",
            "spec": "Compute PyAMG classical strength-of-connection sparse boolean/float matrix: keep off-diagonal entries `(i, j)` with `|a_ij| >= theta * max_{k != i} |a_ik|` in CSR format.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def amg_classical_strength(A: sp.csr_matrix, theta: float = 0.5) -> sp.csr_matrix:
    M = A.tocsr().astype(np.float64).copy()
    M.setdiag(0.0)
    M.eliminate_zeros()
    out_data = np.zeros_like(M.data)
    indptr = M.indptr
    for i in range(M.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if e > s:
            vals = np.abs(M.data[s:e])
            rmax = float(np.max(vals))
            mask = vals >= theta * rmax
            out_data[s:e] = np.where(mask, M.data[s:e], 0.0)
    S = sp.csr_matrix((out_data, M.indices.copy(), M.indptr.copy()), shape=M.shape)
    S.eliminate_zeros()
    return S
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def amg_classical_strength(A, theta=0.5):
    M = A.toarray(); np.fill_diagonal(M, 0.0)
    rmax = np.abs(M).max(axis=1, keepdims=True)
    return sp.csr_matrix(np.where(np.abs(M) >= theta * rmax, M, 0.0))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def amg_classical_strength(A, theta=0.5):
    M = A.tocsr().copy(); M.setdiag(0.0); M.eliminate_zeros()
    return M
""",
            "thinking": "Zero out the diagonal, inspect each CSR row slice `M.data[indptr[i]:indptr[i+1]]`, keep entries satisfying `|a_ij| >= theta * max_row`, and call `eliminate_zeros()`.",
        },
        "heat_expm": {
            "fn_name": "sparse_heat_diffusion",
            "spec": "Compute exact sparse heat kernel diffusion `u(t) = exp(-t * L_sym) x` on connected graph `A` using `scipy.sparse.linalg.expm_multiply` without forming dense `exp(-t L)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_heat_diffusion(A: sp.csr_matrix, x: np.ndarray, t: float = 0.5) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    L_sym = (sp.eye(n, format="csr", dtype=np.float64) - D @ A @ D).tocsr()
    return spla.expm_multiply(-t * L_sym, np.asarray(x, dtype=np.float64))
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
def sparse_heat_diffusion(A, x, t=0.5):
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    L = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    return sla.expm(-t * L) @ x
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_heat_diffusion(A, x, t=0.5):
    # BUG: 1st-order Euler approximation fails exact exp(-t L) tolerance
    n = A.shape[0]; d = np.asarray(A.sum(1)).ravel(); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    L = sp.eye(n, format="csr") - sp.diags(s) @ A @ sp.diags(s)
    return x - t * (L @ x)
""",
            "thinking": "Assemble sparse `L_sym = I - D^{-1/2} A D^{-1/2}` and compute the action of the matrix exponential directly on `x` via `scipy.sparse.linalg.expm_multiply(-t * L_sym, x)`.",
        },
        "chebyshev_heat": {
            "fn_name": "chebyshev_heat_kernel_filter",
            "spec": "Approximate `exp(-t * L_sym) x` on `[0, 2]` using an order-`K` Chebyshev polynomial expansion (3-term recurrence `T_0 = x`, `T_1 = L_tilde x`, `T_k = 2 L_tilde T_{k-1} - T_{k-2}` with `L_tilde = L_sym - I`) and Bessel coefficients `c_k = 2 (-1)^k e^{-t} I_k(t)` (`c_0 = e^{-t} I_0(t)`).",
            "gold": """
import numpy as np
import scipy.sparse as sp
from scipy.special import iv

def chebyshev_heat_kernel_filter(A: sp.csr_matrix, x: np.ndarray, t: float = 1.0, K: int = 12) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    # Since L_sym = I - D^{-1/2} A D^{-1/2} has spectrum in [0, 2], L_tilde = L_sym - I = -D^{-1/2} A D^{-1/2}
    L_tilde = -(D @ A @ D).tocsr()
    t0 = np.asarray(x, dtype=np.float64).copy()
    t1 = L_tilde @ t0
    out = np.exp(-t) * iv(0, t) * t0 + 2.0 * (-1.0) * np.exp(-t) * iv(1, t) * t1
    for k in range(2, K + 1):
        tk = 2.0 * (L_tilde @ t1) - t0
        ck = 2.0 * ((-1.0) ** k) * np.exp(-t) * iv(k, t)
        out = out + ck * tk
        t0, t1 = t1, tk
    return out
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
def chebyshev_heat_kernel_filter(A, x, t=1.0, K=12):
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    L = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    return sla.expm(-t * L) @ x
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
from scipy.special import iv
def chebyshev_heat_kernel_filter(A, x, t=1.0, K=12):
    # BUG: missing alternating sign (-1)^k in Chebyshev-Bessel expansion!
    d = np.asarray(A.sum(1)).ravel(); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    Lt = -(sp.diags(s) @ A @ sp.diags(s)).tocsr()
    t0 = x.copy(); t1 = Lt @ t0
    out = np.exp(-t)*iv(0,t)*t0 + 2.0*np.exp(-t)*iv(1,t)*t1
    for k in range(2, K + 1):
        tk = 2.0*(Lt @ t1) - t0; out += 2.0*np.exp(-t)*iv(k,t)*tk; t0, t1 = t1, tk
    return out
""",
            "thinking": "Map `L_sym` from `[0, 2]` to `[-1, 1]` via `L_tilde = L_sym - I = -D^{-1/2} A D^{-1/2}`, evaluate Chebyshev polynomials `T_k(L_tilde) x` via 3-term sparse recurrence, and accumulate with exact Jacobi-Anger coefficients `c_k = 2 (-1)^k exp(-t) I_k(t)` (`c_0 = exp(-t) I_0(t)`).",
        },
        "backward_euler_heat": {
            "fn_name": "backward_euler_diffusion_step",
            "spec": "Compute one implicit Backward Euler diffusion step solving `(I + dt * L_comb) u1 = u0` via sparse CG without dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def backward_euler_diffusion_step(A: sp.csr_matrix, u0: np.ndarray, dt: float = 0.25) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsr()
    M = (sp.eye(n, format="csr", dtype=np.float64) + dt * L).tocsr()
    inv_d = 1.0 / M.diagonal()
    P = spla.LinearOperator((n, n), matvec=lambda v: inv_d * v, dtype=np.float64)
    u1, _ = spla.cg(M, np.asarray(u0, dtype=np.float64), M=P, rtol=1e-10, atol=1e-12, maxiter=1000)
    return u1
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def backward_euler_diffusion_step(A, u0, dt=0.25):
    M = A.toarray(); L = np.diag(M.sum(1)) - M
    return np.linalg.solve(np.eye(M.shape[0]) + dt * L, u0)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def backward_euler_diffusion_step(A, u0, dt=0.25):
    deg = np.asarray(A.sum(1)).ravel(); L = sp.diags(deg) - A
    return u0 - dt * (L @ u0)
""",
            "thinking": "Assemble SPD `M = I + dt * (D - A)` in CSR and solve `M u1 = u0` using Jacobi-preconditioned `spla.cg`.",
        },
        "crank_nicolson_heat": {
            "fn_name": "crank_nicolson_diffusion_step",
            "spec": "Compute one Crank-Nicolson diffusion step `(I + 0.5*dt*L) u1 = (I - 0.5*dt*L) u0` purely via sparse CSR/CSC solver.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def crank_nicolson_diffusion_step(A: sp.csr_matrix, u0: np.ndarray, dt: float = 0.4) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsr()
    I = sp.eye(n, format="csr", dtype=np.float64)
    lhs = (I + 0.5 * dt * L).tocsc()
    rhs = (I - 0.5 * dt * L) @ np.asarray(u0, dtype=np.float64)
    return spla.spsolve(lhs, rhs)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def crank_nicolson_diffusion_step(A, u0, dt=0.4):
    M = A.toarray(); L = np.diag(M.sum(1)) - M; I = np.eye(M.shape[0])
    return np.linalg.solve(I + 0.5*dt*L, (I - 0.5*dt*L) @ u0)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def crank_nicolson_diffusion_step(A, u0, dt=0.4):
    n = A.shape[0]; L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    return spla.spsolve((sp.eye(n) + dt * L).tocsc(), u0)
""",
            "thinking": "Compute the explicit right-hand side `(I - 0.5*dt*L) @ u0` and solve `(I + 0.5*dt*L) u1 = rhs` via `spla.spsolve`.",
        },
        "biharmonic_linop": {
            "fn_name": "matrix_free_biharmonic_solve",
            "spec": "Solve the graph biharmonic smoothing system `(I + alpha * L^2) u = f` using a matrix-free `LinearOperator` (`v + alpha * (L @ (L @ v))`) inside `spla.cg` without ever forming `L^2`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def matrix_free_biharmonic_solve(A: sp.csr_matrix, f: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsr()
    op = spla.LinearOperator((n, n), matvec=lambda v: v + alpha * (L @ (L @ v)), dtype=np.float64)
    u, _ = spla.cg(op, np.asarray(f, dtype=np.float64), rtol=1e-10, atol=1e-12, maxiter=2000)
    return u
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def matrix_free_biharmonic_solve(A, f, alpha=0.1):
    M = A.toarray(); L = np.diag(M.sum(1)) - M
    return np.linalg.solve(np.eye(M.shape[0]) + alpha * (L @ L), f)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def matrix_free_biharmonic_solve(A, f, alpha=0.1):
    n = A.shape[0]; L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    u, _ = spla.cg(sp.eye(n) + alpha * L, f, rtol=1e-10)
    return u
""",
            "thinking": "Wrap `v -> v + alpha * (L @ (L @ v))` in a `LinearOperator` so `spla.cg` solves `(I + alpha L^2) u = f` using only two sparse SpMVs per iteration.",
        },
        "lazy_rw_multistep": {
            "fn_name": "lazy_random_walk_diffusion",
            "spec": "Apply `K` steps of lazy random-walk diffusion `W = 0.5 * (I + D^{-1} A)` to signal `x` via sparse SpMV without forming `W^K`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def lazy_random_walk_diffusion(A: sp.csr_matrix, x: np.ndarray, steps: int = 8) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_d = np.where(deg > 0.0, 1.0 / np.where(deg > 0.0, deg, 1.0), 0.0)
    P = (sp.diags(inv_d, format="csr") @ A).tocsr()
    u = np.asarray(x, dtype=np.float64).copy()
    for _ in range(steps):
        u = 0.5 * u + 0.5 * (P @ u)
    return u
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def lazy_random_walk_diffusion(A, x, steps=8):
    M = A.toarray(); d = M.sum(1); inv_d = np.where(d>0, 1/np.where(d>0,d,1.0), 0.0)
    W = 0.5 * (np.eye(M.shape[0]) + inv_d[:,None] * M)
    return np.linalg.matrix_power(W, steps) @ x
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def lazy_random_walk_diffusion(A, x, steps=8):
    d = np.asarray(A.sum(1)).ravel(); inv_d = np.where(d>0, 1/np.where(d>0,d,1.0), 0.0)
    return (sp.diags(inv_d) @ A) @ x
""",
            "thinking": "Build sparse `P = D^{-1} A` once and apply `u = 0.5 * u + 0.5 * (P @ u)` iteratively for `steps` iterations.",
        },
        "fiedler_comb": {
            "fn_name": "sparse_fiedler_pair",
            "spec": "Compute the exact Fiedler algebraic connectivity `lambda_2` and unit Fiedler eigenvector `v_2` (`||v_2||_2 = 1`, `v_2 ⊥ 1`, `L v_2 = lambda_2 v_2`) of the connected combinatorial Laplacian `L = D - A` via Lanczos `eigsh` (shift-invert `sigma=-1e-6`).",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_fiedler_pair(A: sp.csr_matrix) -> tuple[float, np.ndarray]:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsr()
    vals, vecs = spla.eigsh(L, k=2, sigma=-1e-5, which="LM", tol=1e-10)
    order = np.argsort(vals)
    lam2 = float(vals[order[1]])
    v2 = vecs[:, order[1]].astype(np.float64)
    v2 = v2 - v2.mean()
    v2 = v2 / np.linalg.norm(v2)
    return lam2, v2
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_fiedler_pair(A):
    M = A.toarray(); L = np.diag(M.sum(1)) - M
    w, v = np.linalg.eigh(L)
    return float(w[1]), v[:, 1]
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_fiedler_pair(A):
    # BUG: returns largest eigenpair instead of Fiedler (second smallest)!
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    w, v = spla.eigsh(L, k=2, which="LA")
    return float(w[0]), v[:, 0]
""",
            "thinking": "Use shift-invert Lanczos `spla.eigsh(L, k=2, sigma=-1e-5, which='LM', tol=1e-10)` for fast, exact convergence on the smallest two eigenvalues, sort ascending, take index 1, project orthogonal to `1`, and unit-normalize.",
        },
        "fiedler_norm": {
            "fn_name": "sparse_normalized_fiedler_pair",
            "spec": "Compute the Fiedler eigenvalue `lambda_2` and unit eigenvector `v_2` (`v_2 ⊥ d^{1/2}`) of the symmetric normalized Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}` via sparse `eigsh`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_normalized_fiedler_pair(A: sp.csr_matrix) -> tuple[float, np.ndarray]:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = 1.0 / np.sqrt(deg)
    D = sp.diags(inv_s, format="csr")
    L_sym = (sp.eye(n, format="csr", dtype=np.float64) - D @ A @ D).tocsr()
    vals, vecs = spla.eigsh(L_sym, k=2, sigma=-1e-5, which="LM", tol=1e-10)
    order = np.argsort(vals)
    lam2 = float(vals[order[1]])
    v2 = vecs[:, order[1]].astype(np.float64)
    nullv = np.sqrt(deg)
    nullv = nullv / np.linalg.norm(nullv)
    v2 = v2 - float(np.dot(v2, nullv)) * nullv
    v2 = v2 / np.linalg.norm(v2)
    return lam2, v2
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_normalized_fiedler_pair(A):
    M = A.toarray(); s = 1/np.sqrt(M.sum(1)); L = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    w, v = np.linalg.eigh(L); return float(w[1]), v[:, 1]
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_normalized_fiedler_pair(A):
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    w, v = spla.eigsh(L, k=2, sigma=-1e-5, which="LM")
    o = np.argsort(w); return float(w[o[1]]), v[:, o[1]]
""",
            "thinking": "Build `L_sym = I - D^{-1/2} A D^{-1/2}`, run shift-invert `spla.eigsh(L_sym, k=2, sigma=-1e-5, which='LM')`, take the second eigenpair, and orthogonalize against the exact nullvector `sqrt(deg)`.",
        },
        "spectral_embed_k3": {
            "fn_name": "sparse_spectral_embedding",
            "spec": "Compute the `k=3` smallest nontrivial orthonormal eigenvectors of `L_sym = I - D^{-1/2} A D^{-1/2}` (returning `(vals, V)` with `V` shape `(N, 3)`, `V^T V = I_3`, `V^T d^{1/2} = 0`) via sparse `eigsh`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_spectral_embedding(A: sp.csr_matrix, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    D = sp.diags(1.0 / np.sqrt(deg), format="csr")
    L_sym = (sp.eye(n, format="csr", dtype=np.float64) - D @ A @ D).tocsr()
    vals, vecs = spla.eigsh(L_sym, k=k + 1, sigma=-1e-5, which="LM", tol=1e-10)
    order = np.argsort(vals)
    return vals[order[1 : k + 1]].astype(np.float64), vecs[:, order[1 : k + 1]].astype(np.float64)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_spectral_embedding(A, k=3):
    M = A.toarray(); s = 1/np.sqrt(M.sum(1)); L = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    w, v = np.linalg.eigh(L); return w[1:k+1], v[:, 1:k+1]
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_spectral_embedding(A, k=3):
    n = A.shape[0]; d = np.asarray(A.sum(1)).ravel(); D = sp.diags(1/np.sqrt(d))
    L = sp.eye(n) - D @ A @ D
    w, v = spla.eigsh(L, k=k, which="LA")
    return w, v
""",
            "thinking": "Compute the `k + 1` smallest eigenpairs of `L_sym` via shift-invert `spla.eigsh(..., sigma=-1e-5, which='LM')`, sort ascending, and drop the trivial `lambda_1 = 0` mode.",
        },
        "dominant_eigenpair": {
            "fn_name": "sparse_dominant_eigenpair",
            "spec": "Compute the largest algebraic eigenvalue and unit eigenvector `(lam_max, v_max)` of sparse symmetric `A` via `scipy.sparse.linalg.eigsh`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_dominant_eigenpair(A: sp.csr_matrix) -> tuple[float, np.ndarray]:
    A = A.tocsr().astype(np.float64)
    vals, vecs = spla.eigsh(A, k=1, which="LA", tol=1e-10)
    v = vecs[:, 0].astype(np.float64)
    v = v / np.linalg.norm(v)
    return float(vals[0]), v
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_dominant_eigenpair(A):
    w, v = np.linalg.eigh(A.toarray()); return float(w[-1]), v[:, -1]
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_dominant_eigenpair(A):
    w, v = spla.eigsh(A, k=1, which="SA")
    return float(w[0]), v[:, 0]
""",
            "thinking": "Invoke `spla.eigsh(A, k=1, which='LA', tol=1e-10)` directly on the CSR symmetric adjacency matrix and unit-normalize the eigenvector.",
        },
        "svds_topk": {
            "fn_name": "sparse_top_singular_values",
            "spec": "Compute the top `k=4` singular values of sparse directed matrix `A` in descending order via `scipy.sparse.linalg.svds` without dense SVD.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_top_singular_values(A: sp.csr_matrix, k: int = 4) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    s = spla.svds(A, k=k, return_singular_vectors=False, tol=1e-10)
    return np.sort(np.asarray(s, dtype=np.float64))[::-1]
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_top_singular_values(A, k=4):
    return np.linalg.svd(A.toarray(), compute_uv=False)[:k]
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_top_singular_values(A, k=4):
    s = spla.svds(A, k=k, which="SM", return_singular_vectors=False)
    return np.sort(s)[::-1]
""",
            "thinking": "Call `spla.svds(A, k=k, return_singular_vectors=False, tol=1e-10)` and sort descending (`[::-1]`).",
        },
        "normalized_cut": {
            "fn_name": "sparse_normalized_cut_value",
            "spec": "Given undirected sparse adjacency `A` and binary partition indicator `s` in `{0, 1}^N`, compute the exact 2-way Normalized Cut `Ncut(S, V\\S) = cut(S, V\\S) * (1/vol(S) + 1/vol(V\\S))` via sparse SpMV.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_normalized_cut_value(A: sp.csr_matrix, s: np.ndarray) -> float:
    A = A.tocsr().astype(np.float64)
    s = np.asarray(s, dtype=np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsr()
    cut = float(np.dot(s, L @ s))
    vol_s = float(np.dot(deg, s))
    vol_c = float(np.dot(deg, 1.0 - s))
    return cut * (1.0 / vol_s + 1.0 / vol_c)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_normalized_cut_value(A, s):
    M = A.toarray(); s = s.astype(float); cut = float(s @ (np.diag(M.sum(1)) - M) @ s)
    d = M.sum(1); return cut * (1.0/np.dot(d, s) + 1.0/np.dot(d, 1.0-s))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_normalized_cut_value(A, s):
    # BUG: computes ratio cut (using |S| instead of vol(S))!
    deg = np.asarray(A.sum(1)).ravel(); cut = float(np.dot(s, (sp.diags(deg) - A) @ s))
    return cut * (1.0 / float(s.sum()) + 1.0 / float((1.0 - s).sum()))
""",
            "thinking": "Use the exact quadratic-form identity `cut(S, V\\S) = s^T L s` via sparse SpMV `L @ s`, and compute volumes `vol(S) = d^T s`, `vol(V\\S) = d^T (1 - s)`.",
        },
        "dirichlet_rayleigh": {
            "fn_name": "sparse_dirichlet_and_rayleigh",
            "spec": "Compute `(dirichlet_energy, norm_rayleigh)` = `(x^T L x, (x^T L_sym x) / (x^T x))` for sparse undirected `A` and signal `x` via sparse SpMV.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_dirichlet_and_rayleigh(A: sp.csr_matrix, x: np.ndarray) -> tuple[float, float]:
    A = A.tocsr().astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsr()
    dirichlet = float(np.dot(x, L @ x))
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    L_sym = (sp.eye(n, format="csr", dtype=np.float64) - D @ A @ D).tocsr()
    rayleigh = float(np.dot(x, L_sym @ x)) / float(np.dot(x, x))
    return dirichlet, rayleigh
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_dirichlet_and_rayleigh(A, x):
    M = A.toarray(); d = M.sum(1); L = np.diag(d) - M
    s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    Ls = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    return float(x @ L @ x), float(x @ Ls @ x) / float(x @ x)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_dirichlet_and_rayleigh(A, x):
    return float(np.dot(x, A @ x)), float(np.dot(x, A @ x)) / float(np.dot(x, x))
""",
            "thinking": "Evaluate `x^T (D - A) x` and `(x^T (I - D^{-1/2} A D^{-1/2}) x) / (x^T x)` using two sparse SpMVs.",
        },
        "sparse_diag_scale_both": {
            "fn_name": "sparse_bilateral_diag_scale",
            "spec": "Compute sparse bilateral diagonal scaling `sp.diags(dl) @ A @ sp.diags(dr)` returning a `scipy.sparse.csr_matrix`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_bilateral_diag_scale(A: sp.csr_matrix, dl: np.ndarray, dr: np.ndarray) -> sp.csr_matrix:
    return (sp.diags(np.asarray(dl, dtype=np.float64), format="csr") @ A.tocsr().astype(np.float64) @ sp.diags(np.asarray(dr, dtype=np.float64), format="csr")).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_bilateral_diag_scale(A, dl, dr):
    return sp.csr_matrix((dl[:, None] * A.toarray()) * dr[None, :])
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_bilateral_diag_scale(A, dl, dr):
    return (sp.diags(dr, format="csr") @ A.tocsr() @ sp.diags(dl, format="csr")).tocsr()
""",
            "thinking": "Apply `sp.diags(dl, format='csr') @ A @ sp.diags(dr, format='csr')` keeping CSR format and exact left/right order.",
        },
        "sparse_sym_skew_decomp": {
            "fn_name": "sparse_sym_skew_decompose",
            "spec": "Decompose directed sparse matrix `A` into its symmetric and skew-symmetric parts `(S, K) = (0.5*(A + A^T), 0.5*(A - A^T))` as CSR matrices.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_sym_skew_decompose(A: sp.csr_matrix) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    M = A.tocsr().astype(np.float64)
    MT = M.T.tocsr()
    S = (0.5 * (M + MT)).tocsr()
    K = (0.5 * (M - MT)).tocsr()
    S.eliminate_zeros()
    K.eliminate_zeros()
    return S, K
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_sym_skew_decompose(A):
    M = A.toarray(); return sp.csr_matrix(0.5*(M+M.T)), sp.csr_matrix(0.5*(M-M.T))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_sym_skew_decompose(A):
    M = A.tocsr().astype(np.float64)
    return M, M - M
""",
            "thinking": "Compute `MT = M.T.tocsr()` once and return `(0.5*(M + MT), 0.5*(M - MT))` in CSR with explicit zeros eliminated.",
        },
        "sparse_kron_grid_lap": {
            "fn_name": "sparse_kron_grid_laplacian",
            "spec": "Construct the sparse 2D `nx x ny` grid combinatorial Laplacian via Kronecker sum `sp.kron(Iy, Lx) + sp.kron(Ly, Ix)` returning a CSR matrix (no dense conversion).",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_kron_grid_laplacian(A_dummy: sp.csr_matrix, nx: int = 22, ny: int = 22) -> sp.csr_matrix:
    def _path_lap(n: int) -> sp.csr_matrix:
        adj = sp.diags([1.0, 1.0], [-1, 1], shape=(n, n), format="csr")
        deg = np.asarray(adj.sum(axis=1)).ravel()
        return (sp.diags(deg, format="csr") - adj).tocsr()
    Lx = _path_lap(nx)
    Ly = _path_lap(ny)
    return (sp.kron(sp.eye(ny, format="csr"), Lx, format="csr") + sp.kron(Ly, sp.eye(nx, format="csr"), format="csr")).tocsr()
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_kron_grid_laplacian(A_dummy, nx=22, ny=22):
    M = A_dummy.toarray()
    return sp.csr_matrix(np.diag(M.sum(1)) - M)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_kron_grid_laplacian(A_dummy, nx=22, ny=22):
    return sp.eye(nx * ny, format="csr")
""",
            "thinking": "Build 1D path Laplacians `Lx, Ly` in CSR and take their sparse Kronecker sum `sp.kron(Iy, Lx) + sp.kron(Ly, Ix)`.",
        },
        "sparse_norms_bundle": {
            "fn_name": "sparse_matrix_norms",
            "spec": "Compute `(frobenius_norm, trace_ata, max_row_l1)` for sparse matrix `A` directly from CSR storage without dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_matrix_norms(A: sp.csr_matrix) -> tuple[float, float, float]:
    M = A.tocsr().astype(np.float64)
    trace_ata = float(np.dot(M.data, M.data))
    frob = float(np.sqrt(trace_ata))
    max_row_l1 = float(np.asarray(np.abs(M).sum(axis=1)).ravel().max())
    return frob, trace_ata, max_row_l1
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_matrix_norms(A):
    M = A.toarray(); return float(np.linalg.norm(M, "fro")), float(np.sum(M*M)), float(np.abs(M).sum(1).max())
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_matrix_norms(A):
    return float(A.nnz), float(A.nnz), 1.0
""",
            "thinking": "Use `np.dot(M.data, M.data)` for exact `tr(A^T A) = ||A||_F^2`, `sqrt` for Frobenius norm, and `abs(M).sum(axis=1).max()` for the induced infinity norm.",
        },
        "wave_leapfrog": {
            "fn_name": "sparse_graph_wave_step",
            "spec": "Compute one explicit leapfrog step of the graph wave equation `u_next = 2 u_curr - u_prev - dt^2 * (L_sym @ u_curr)` purely via sparse SpMV.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_graph_wave_step(A: sp.csr_matrix, u_curr: np.ndarray, u_prev: np.ndarray, dt: float = 0.25) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    L_sym = (sp.eye(n, format="csr", dtype=np.float64) - D @ A @ D).tocsr()
    return 2.0 * u_curr - u_prev - (dt * dt) * (L_sym @ u_curr)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_graph_wave_step(A, u_curr, u_prev, dt=0.25):
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    L = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    return 2.0*u_curr - u_prev - (dt*dt)*(L @ u_curr)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_graph_wave_step(A, u_curr, u_prev, dt=0.25):
    return 2.0 * u_curr - u_prev - dt * (A @ u_curr)
""",
            "thinking": "Assemble sparse `L_sym = I - D^{-1/2} A D^{-1/2}` and advance `2*u_curr - u_prev - dt^2 * (L_sym @ u_curr)`.",
        },
        "damped_jacobi_solve": {
            "fn_name": "sparse_damped_jacobi_solve",
            "spec": "Solve diagonally dominant sparse SPD `A x = b` via damped Jacobi iteration (`omega = 0.75`) until relative residual `||Ax - b||_2 / ||b||_2 <= 1e-8`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_damped_jacobi_solve(A: sp.csr_matrix, b: np.ndarray, omega: float = 0.75, tol: float = 1e-9, max_iter: int = 4000) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    b = np.asarray(b, dtype=np.float64)
    inv_d = 1.0 / A.diagonal()
    x = np.zeros_like(b)
    bnorm = float(np.linalg.norm(b))
    for _ in range(max_iter):
        r = b - A @ x
        if float(np.linalg.norm(r)) <= tol * bnorm:
            break
        x = x + omega * (inv_d * r)
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_damped_jacobi_solve(A, b, omega=0.75, tol=1e-9, max_iter=4000):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_damped_jacobi_solve(A, b, omega=0.75, tol=1e-9, max_iter=4000):
    return omega * (b / A.diagonal())
""",
            "thinking": "Iterate `x += omega * (inv_d * (b - A @ x))` using sparse SpMV until `||r||_2 <= tol * ||b||_2`.",
        },
        "conjugate_residual": {
            "fn_name": "sparse_conjugate_residual",
            "spec": "Implement Conjugate Residual (CR) solving sparse SPD `A x = b` (minimizing `||r_k||_2` in the Krylov subspace) to relative residual `<= 1e-8`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_conjugate_residual(A: sp.csr_matrix, b: np.ndarray, tol: float = 1e-9, max_iter: int = 1200) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = np.zeros_like(b)
    r = b.copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x
    p = r.copy()
    Ar = A @ r
    Ap = Ar.copy()
    rAr = float(np.dot(r, Ar))
    for _ in range(max_iter):
        ApAp = float(np.dot(Ap, Ap))
        if ApAp < 1e-30:
            break
        alpha = rAr / ApAp
        x = x + alpha * p
        r = r - alpha * Ap
        if float(np.linalg.norm(r)) <= tol * bnorm:
            break
        Ar = A @ r
        rAr_new = float(np.dot(r, Ar))
        beta = rAr_new / rAr
        p = r + beta * p
        Ap = Ar + beta * Ap
        rAr = rAr_new
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_conjugate_residual(A, b, tol=1e-9, max_iter=1200):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_conjugate_residual(A, b, tol=1e-9, max_iter=1200):
    return b / (A.diagonal() + 1.0)
""",
            "thinking": "Track both `p` and `Ap` using `alpha = (r.Ar)/(Ap.Ap)`, `beta = (r_new.Ar_new)/(r.Ar)`, updating `Ap = Ar + beta * Ap` with only one SpMV `Ar = A @ r` per step.",
        },
        "ppr_linear_solve": {
            "fn_name": "sparse_ppr_diffusion_solve",
            "spec": "Solve the screened graph Poisson / personalized diffusion equation `(I + alpha * L_sym) u = x` via sparse Jacobi-preconditioned CG to relative residual `<= 1e-8`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_ppr_diffusion_solve(A: sp.csr_matrix, x: np.ndarray, alpha: float = 2.0) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    L_sym = (sp.eye(n, format="csr", dtype=np.float64) - D @ A @ D).tocsr()
    M = (sp.eye(n, format="csr", dtype=np.float64) + alpha * L_sym).tocsr()
    inv_d = 1.0 / M.diagonal()
    P = spla.LinearOperator((n, n), matvec=lambda v: inv_d * v, dtype=np.float64)
    u, _ = spla.cg(M, np.asarray(x, dtype=np.float64), M=P, rtol=1e-10, atol=1e-12, maxiter=1000)
    return u
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_ppr_diffusion_solve(A, x, alpha=2.0):
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    L = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    return np.linalg.solve(np.eye(M.shape[0]) + alpha * L, x)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_ppr_diffusion_solve(A, x, alpha=2.0):
    return x / (1.0 + alpha)
""",
            "thinking": "Assemble SPD `M = I + alpha * L_sym` in CSR and solve via Jacobi-preconditioned `spla.cg`.",
        },
        # -------------------------------------------------------------------
        # Eval-only Unseen Algorithms (15 new distinct sparse algorithms;
        # 0 overlap with train algo_keys or gold solutions!)
        # -------------------------------------------------------------------
        "signed_graph_norm_laplacian": {
            "fn_name": "signed_normalized_laplacian",
            "spec": "Compute the Kunegis signed-graph symmetric normalized Laplacian `L_bar = I - D_abs^{-1/2} W D_abs^{-1/2}` where `D_abs = diag(sum_j |W_ij|)` for sparse symmetric signed adjacency `W` (containing both positive and negative edge weights), safely handling zero-degree isolated nodes (`0^{-1/2} -> 0`), eliminating explicit zeros, and returning a `scipy.sparse.csr_matrix` with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def signed_normalized_laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    W = W.tocsr().astype(np.float64)
    n = W.shape[0]
    abs_deg = np.asarray(np.abs(W).sum(axis=1)).ravel()
    inv_sqrt = np.where(abs_deg > 0.0, 1.0 / np.sqrt(np.where(abs_deg > 0.0, abs_deg, 1.0)), 0.0)
    D_inv = sp.diags(inv_sqrt, format="csr")
    L_bar = (sp.eye(n, format="csr", dtype=np.float64) - D_inv @ W @ D_inv).tocsr()
    L_bar.eliminate_zeros()
    return L_bar
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def signed_normalized_laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    M = W.toarray()
    d = np.abs(M).sum(axis=1)
    s = np.where(d > 0.0, 1.0 / np.sqrt(np.where(d > 0.0, d, 1.0)), 0.0)
    return sp.csr_matrix(np.eye(M.shape[0]) - (s[:, None] * M) * s[None, :])
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def signed_normalized_laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    # BUG: uses signed row sum instead of absolute-weight degree D_abs!
    W = W.tocsr().astype(np.float64)
    n = W.shape[0]
    deg = np.maximum(np.asarray(W.sum(axis=1)).ravel(), 0.0)
    s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(s, format="csr")
    return (sp.eye(n, format="csr", dtype=np.float64) - D @ W @ D).tocsr()
""",
            "thinking": "For a signed graph `W` with negative weights, compute the unsigned absolute degree `abs_deg = np.abs(W).sum(axis=1)` so `D_abs` is non-negative and `L_bar = I - D_abs^{-1/2} W D_abs^{-1/2}` is symmetric positive semidefinite purely in CSR.",
        },
        "sinkhorn_knopp_scaling": {
            "fn_name": "sparse_sinkhorn_scaling",
            "spec": "Given nonnegative sparse matrix `A`, form the regularized matrix `M = A + gamma * I` and compute positive Sinkhorn-Knopp diagonal scaling vectors `(r, c)` (`r > 0`, `c > 0`) and doubly-stochastic sparse CSR matrix `P = sp.diags(r) @ M @ sp.diags(c)` satisfying `max(||P 1 - 1||_inf, ||P^T 1 - 1||_inf) <= 1e-6` purely via sparse SpMV without dense conversion. Return `(r, c, P)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_sinkhorn_scaling(
    A: sp.csr_matrix,
    gamma: float = 2.0,
    tol: float = 1e-10,
    max_iter: int = 1200,
) -> tuple[np.ndarray, np.ndarray, sp.csr_matrix]:
    M = (A.tocsr().astype(np.float64) + gamma * sp.eye(A.shape[0], format="csr", dtype=np.float64)).tocsr()
    MT = M.T.tocsr()
    n = M.shape[0]
    r = np.ones(n, dtype=np.float64)
    c = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        r = 1.0 / (M @ c)
        c = 1.0 / (MT @ r)
        row_err = float(np.max(np.abs(r * (M @ c) - 1.0)))
        col_err = float(np.max(np.abs(c * (MT @ r) - 1.0)))
        if max(row_err, col_err) <= tol:
            break
    P = (sp.diags(r, format="csr") @ M @ sp.diags(c, format="csr")).tocsr()
    return r, c, P
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_sinkhorn_scaling(A, gamma=2.0, tol=1e-10, max_iter=1200):
    M = A.toarray() + gamma * np.eye(A.shape[0])
    r = np.ones(M.shape[0]); c = np.ones(M.shape[0])
    for _ in range(max_iter):
        r = 1.0 / (M @ c); c = 1.0 / (M.T @ r)
    return r, c, sp.csr_matrix((r[:, None] * M) * c[None, :])
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_sinkhorn_scaling(A, gamma=2.0, tol=1e-10, max_iter=1200):
    # BUG: performs only a single row/column scaling sweep (not doubly stochastic!)
    M = (A.tocsr().astype(np.float64) + gamma * sp.eye(A.shape[0], format="csr")).tocsr()
    r = 1.0 / np.asarray(M.sum(axis=1)).ravel()
    c = 1.0 / (M.T @ r)
    P = (sp.diags(r, format="csr") @ M @ sp.diags(c, format="csr")).tocsr()
    return r, c, P
""",
            "thinking": "Adding `gamma * I` guarantees strictly positive diagonal (total support), so alternating sparse SpMV updates `r = 1 / (M @ c)` and `c = 1 / (M.T @ r)` converge cleanly to doubly-stochastic `P = diag(r) M diag(c)` in `O(nnz)` per step.",
        },
        "rcm_bandwidth_reorder": {
            "fn_name": "sparse_rcm_reorder",
            "spec": "Compute a Reverse Cuthill-McKee (RCM) bandwidth-reducing symmetric permutation `perm` of sparse symmetric matrix `A` using `scipy.sparse.csgraph.reverse_cuthill_mckee(A, symmetric_mode=True)`, assemble the symmetrically permuted sparse CSR matrix `P = A[perm][:, perm].tocsr()`, and compute exact half-bandwidths `bw_orig = max_{a_ij != 0} |i - j|` and `bw_new = max_{p_ij != 0} |i - j|` from COO coordinates without dense conversion. Return `(perm, P, bw_orig, bw_new)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee

def sparse_rcm_reorder(A: sp.csr_matrix) -> tuple[np.ndarray, sp.csr_matrix, int, int]:
    M = A.tocsr().astype(np.float64)
    M.eliminate_zeros()
    coo_orig = M.tocoo()
    bw_orig = int(np.max(np.abs(coo_orig.row - coo_orig.col))) if coo_orig.nnz > 0 else 0
    perm = np.asarray(reverse_cuthill_mckee(M, symmetric_mode=True), dtype=np.int64)
    P = M[perm][:, perm].tocsr()
    P.eliminate_zeros()
    coo_new = P.tocoo()
    bw_new = int(np.max(np.abs(coo_new.row - coo_new.col))) if coo_new.nnz > 0 else 0
    return perm, P, bw_orig, bw_new
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
def sparse_rcm_reorder(A):
    M = A.toarray()
    r0, c0 = np.nonzero(M)
    bw0 = int(np.max(np.abs(r0 - c0)))
    perm = reverse_cuthill_mckee(A, symmetric_mode=True)
    P = M[np.ix_(perm, perm)]
    r1, c1 = np.nonzero(P)
    return perm, sp.csr_matrix(P), bw0, int(np.max(np.abs(r1 - c1)))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_rcm_reorder(A):
    # BUG: identity permutation achieves zero bandwidth reduction!
    M = A.tocsr().astype(np.float64)
    coo = M.tocoo()
    bw = int(np.max(np.abs(coo.row - coo.col))) if coo.nnz > 0 else 0
    return np.arange(M.shape[0], dtype=np.int64), M, bw, bw
""",
            "thinking": "Compute original half-bandwidth directly from `M.tocoo()` indices `max(|row - col|)`, run `reverse_cuthill_mckee(M, symmetric_mode=True)`, apply symmetric CSR slicing `P = M[perm][:, perm].tocsr()`, and measure `bw_new` from `P.tocoo()`.",
        },
        "sparse_sssp_dijkstra": {
            "fn_name": "sparse_weighted_sssp_harmonic",
            "spec": "Given connected undirected positive-weighted sparse graph `A` and source indices `sources` (shape `(K,)`), compute the exact multi-source weighted shortest-path distance matrix `D` of shape `(K, N)` via `scipy.sparse.csgraph.dijkstra(A, directed=False, indices=sources)` and per-source harmonic closeness centrality `h[k] = sum_{j != sources[k]} 1.0 / D[k, j]` without dense conversion. Return `(D, h)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

def sparse_weighted_sssp_harmonic(A: sp.csr_matrix, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M = A.tocsr().astype(np.float64)
    src = np.asarray(sources, dtype=np.int64)
    dist = np.asarray(dijkstra(M, directed=False, indices=src), dtype=np.float64)
    inv_dist = np.where(dist > 0.0, 1.0 / np.where(dist > 0.0, dist, 1.0), 0.0)
    harmonic = inv_dist.sum(axis=1)
    return dist, harmonic
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
def sparse_weighted_sssp_harmonic(A, sources):
    dist = dijkstra(A.toarray(), directed=False, indices=sources)
    inv_d = np.where(dist > 0.0, 1.0 / np.where(dist > 0.0, dist, 1.0), 0.0)
    return dist, inv_d.sum(axis=1)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
def sparse_weighted_sssp_harmonic(A, sources):
    # BUG: ignores edge weights via unweighted=True!
    dist = np.asarray(dijkstra(A.tocsr(), directed=False, indices=sources, unweighted=True), dtype=np.float64)
    inv_d = np.where(dist > 0.0, 1.0 / np.where(dist > 0.0, dist, 1.0), 0.0)
    return dist, inv_d.sum(axis=1)
""",
            "thinking": "Invoke `scipy.sparse.csgraph.dijkstra(M, directed=False, indices=src)` directly on the CSR weighted adjacency matrix so only `K` sources are explored, then safely invert positive distances `dist > 0` and sum along `axis=1` for harmonic centrality.",
        },
        "hutchinson_trace_rademacher": {
            "fn_name": "sparse_hutchinson_trace_inv",
            "spec": "Given sparse SPD matrix `A: (N, N)` and deterministic Rademacher probe matrix `Z: (N, m)` with entries in `{-1, +1}`, factorize `A` once via `scipy.sparse.linalg.splu(A.tocsc())`, solve `A Y = Z` sparsely, and compute the Hutchinson diagonal estimator `diag_est = mean(Z * Y, axis=1)` and trace estimator `trace_est = float(np.sum(diag_est))` of `A^{-1}` without forming dense `A^{-1}`. Return `(trace_est, diag_est)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_hutchinson_trace_inv(A: sp.csr_matrix, Z: np.ndarray) -> tuple[float, np.ndarray]:
    lu = spla.splu(A.tocsc().astype(np.float64))
    Z_arr = np.asarray(Z, dtype=np.float64)
    Y = lu.solve(Z_arr)
    diag_est = np.mean(Z_arr * Y, axis=1)
    trace_est = float(np.sum(diag_est))
    return trace_est, diag_est
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_hutchinson_trace_inv(A, Z):
    Y = np.linalg.inv(A.toarray()) @ Z
    diag_est = np.mean(Z * Y, axis=1)
    return float(np.sum(diag_est)), diag_est
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_hutchinson_trace_inv(A, Z):
    # BUG: applies A @ Z instead of solving A Y = Z (estimates tr(A) instead of tr(A^{-1}))!
    Y = A.tocsr() @ Z
    diag_est = np.mean(Z * Y, axis=1)
    return float(np.sum(diag_est)), diag_est
""",
            "thinking": "Factor `A.tocsc()` once with SuperLU (`spla.splu`), solve all `m` Rademacher RHS probes simultaneously via `Y = lu.solve(Z)`, and form `diag_est = np.mean(Z * Y, axis=1)` and `trace_est = float(np.sum(diag_est))`.",
        },
        "chebyshev_bandpass_filter": {
            "fn_name": "chebyshev_bandpass_graph_filter",
            "spec": "Approximate the Gaussian spectral bandpass graph filter `g(L_sym) x` with `g(lam) = exp(-((lam - mu) / sigma)^2)` on `[0, 2]` via an order-`K` Chebyshev polynomial expansion: compute Gauss-Chebyshev quadrature coefficients `c_k = (2 / M) sum_{j=0}^{M-1} g(1 + cos(theta_j)) cos(k theta_j)` with `M = K + 1`, `theta_j = pi * (j + 0.5) / M`, and evaluate `0.5 * c_0 T_0 + sum_{k=1}^K c_k T_k(L_sym - I) x` via 3-term sparse SpMV recurrence (`L_tilde = -D^{-1/2} A D^{-1/2}`) without dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def chebyshev_bandpass_graph_filter(
    A: sp.csr_matrix,
    x: np.ndarray,
    mu: float = 1.0,
    sigma: float = 0.35,
    K: int = 24,
) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    L_tilde = -(D @ A @ D).tocsr()
    m = K + 1
    j = np.arange(m, dtype=np.float64)
    theta = np.pi * (j + 0.5) / float(m)
    lam_j = 1.0 + np.cos(theta)
    g_j = np.exp(-(((lam_j - mu) / sigma) ** 2))
    ks = np.arange(K + 1, dtype=np.float64)[:, None]
    c = (2.0 / float(m)) * (np.cos(ks * theta[None, :]) @ g_j)
    t0 = np.asarray(x, dtype=np.float64).copy()
    t1 = L_tilde @ t0
    out = 0.5 * c[0] * t0 + c[1] * t1
    for k in range(2, K + 1):
        tk = 2.0 * (L_tilde @ t1) - t0
        out = out + c[k] * tk
        t0, t1 = t1, tk
    return out
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def chebyshev_bandpass_graph_filter(A, x, mu=1.0, sigma=0.35, K=24):
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    L = np.eye(M.shape[0]) - (s[:,None]*M)*s[None,:]
    w, V = np.linalg.eigh(L)
    return V @ (np.exp(-(((w - mu) / sigma) ** 2)) * (V.T @ x))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def chebyshev_bandpass_graph_filter(A, x, mu=1.0, sigma=0.35, K=24):
    # BUG: forgets 0.5 factor on c[0] in Chebyshev series!
    d = np.asarray(A.sum(1)).ravel(); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    Lt = -(sp.diags(s, format="csr") @ A @ sp.diags(s, format="csr")).tocsr()
    m = K + 1; theta = np.pi * (np.arange(m) + 0.5) / m
    g_j = np.exp(-(((1.0 + np.cos(theta) - mu) / sigma) ** 2))
    c = (2.0 / m) * (np.cos(np.arange(K + 1)[:, None] * theta[None, :]) @ g_j)
    t0 = x.copy(); t1 = Lt @ t0; out = c[0] * t0 + c[1] * t1
    for k in range(2, K + 1):
        tk = 2.0 * (Lt @ t1) - t0; out = out + c[k] * tk; t0, t1 = t1, tk
    return out
""",
            "thinking": "Compute exact Gauss-Chebyshev coefficients `c_k` for `g(1 + cos(theta))` on `[-1, 1]`, map `L_sym` to `L_tilde = L_sym - I = -D^{-1/2} A D^{-1/2}`, and accumulate `0.5 * c[0] * T_0 + sum_{k>=1} c[k] * T_k(L_tilde) x` via sparse 3-term recurrence.",
        },
        "katz_expm_communicability": {
            "fn_name": "sparse_communicability_action",
            "spec": "Compute the Estrada matrix-exponential communicability action `y = exp(beta * S) x` via `scipy.sparse.linalg.expm_multiply(beta * S, x)` where `S = D^{-1/2} A D^{-1/2}` is the symmetric normalized adjacency, extract the strictly >= 2-hop communicability contribution `z = y - x - beta * (S @ x)`, and compute the normalized communicability energy `energy = float(np.dot(x, y) / np.dot(x, x))`. Return `(z, energy)` with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_communicability_action(A: sp.csr_matrix, x: np.ndarray, beta: float = 0.4) -> tuple[np.ndarray, float]:
    A = A.tocsr().astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0.0, 1.0 / np.sqrt(np.where(deg > 0.0, deg, 1.0)), 0.0)
    D = sp.diags(inv_s, format="csr")
    S = (D @ A @ D).tocsr()
    y = spla.expm_multiply(beta * S, x)
    z = y - x - beta * (S @ x)
    energy = float(np.dot(x, y) / np.dot(x, x))
    return z, energy
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
def sparse_communicability_action(A, x, beta=0.4):
    M = A.toarray(); d = M.sum(1); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    S = (s[:,None]*M)*s[None,:]
    y = sla.expm(beta * S) @ x
    return y - x - beta * (S @ x), float(np.dot(x, y) / np.dot(x, x))
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_communicability_action(A, x, beta=0.4):
    # BUG: truncates exp(beta * S) at 2nd order, missing >= 3-hop terms!
    d = np.asarray(A.sum(1)).ravel(); s = np.where(d>0, 1/np.sqrt(np.where(d>0,d,1.0)), 0.0)
    S = (sp.diags(s, format="csr") @ A @ sp.diags(s, format="csr")).tocsr()
    Sx = S @ x
    z = 0.5 * (beta * beta) * (S @ Sx)
    y = x + beta * Sx + z
    return z, float(np.dot(x, y) / np.dot(x, x))
""",
            "thinking": "Assemble sparse `S = D^{-1/2} A D^{-1/2}`, evaluate `y = spla.expm_multiply(beta * S, x)` without forming dense `exp(beta S)`, subtract `x + beta * (S @ x)` for >= 2-hop communicability, and compute the Rayleigh communicability energy `x^T y / x^T x`.",
        },
        "lanczos_tridiag_ritz": {
            "fn_name": "sparse_lanczos_ritz_values",
            "spec": "Perform `m`-step Lanczos tridiagonalization of the combinatorial Laplacian `L = D - A` starting from `q_0 = v0 / ||v0||_2` with two-pass classical Gram-Schmidt full reorthogonalization against `Q[:, :k+1]` to prevent ghost Ritz values. Return `(alpha, beta, ritz)` where `alpha` (len `m`) is the tridiagonal diagonal, `beta` (len `m - 1`, `beta >= 0`) is the subdiagonal, and `ritz` (len `m`) are the ascending Ritz eigenvalues computed via `scipy.linalg.eigh_tridiagonal(alpha, beta, eigvals_only=True)` with zero dense `N x N` conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh_tridiagonal

def sparse_lanczos_ritz_values(
    A: sp.csr_matrix,
    v0: np.ndarray,
    m: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A).tocsr()
    Q = np.zeros((n, m), dtype=np.float64)
    alpha = np.zeros(m, dtype=np.float64)
    beta = np.zeros(m - 1, dtype=np.float64)
    q = np.asarray(v0, dtype=np.float64)
    q = q / np.linalg.norm(q)
    Q[:, 0] = q
    for k in range(m):
        w = L @ q
        if k > 0:
            w = w - beta[k - 1] * Q[:, k - 1]
        ak = float(np.dot(q, w))
        alpha[k] = ak
        w = w - ak * q
        for _ in range(2):
            h = Q[:, : k + 1].T @ w
            w = w - Q[:, : k + 1] @ h
        if k + 1 < m:
            bk = float(np.linalg.norm(w))
            beta[k] = bk
            if bk > 1e-15:
                q = w / bk
                Q[:, k + 1] = q
            else:
                break
    ritz = np.sort(np.asarray(eigh_tridiagonal(alpha, beta, eigvals_only=True), dtype=np.float64))
    return alpha, beta, ritz
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_lanczos_ritz_values(A, v0, m=25):
    M = A.toarray(); L = np.diag(M.sum(1)) - M
    w = np.linalg.eigh(L)[0][:m]
    return w, np.zeros(m - 1), w
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
from scipy.linalg import eigh_tridiagonal
def sparse_lanczos_ritz_values(A, v0, m=25):
    # BUG: omits beta[k-1] * Q[:, k-1] subtraction in Lanczos recurrence!
    A = A.tocsr().astype(np.float64); n = A.shape[0]
    L = (sp.diags(np.asarray(A.sum(1)).ravel(), format="csr") - A).tocsr()
    alpha = np.zeros(m); beta = np.zeros(m - 1)
    q = v0 / np.linalg.norm(v0)
    for k in range(m):
        w = L @ q; ak = float(np.dot(q, w)); alpha[k] = ak; w = w - ak * q
        if k + 1 < m:
            bk = float(np.linalg.norm(w)); beta[k] = bk; q = w / bk
    return alpha, beta, np.sort(eigh_tridiagonal(alpha, beta, eigvals_only=True))
""",
            "thinking": "Build sparse `L = D - A`, maintain only the thin `(N, m)` Krylov basis `Q`, apply `w = L @ q - beta_{k-1} q_{k-1} - alpha_k q_k`, reorthogonalize twice against `Q[:, :k+1]` for `O(1e-15)` orthogonality, and diagonalize the tiny `m x m` tridiagonal `(alpha, beta)` via `eigh_tridiagonal`.",
        },
        "ssor_preconditioned_cg": {
            "fn_name": "ssor_preconditioned_cg",
            "spec": "Implement Symmetric Successive Over-Relaxation (SSOR) preconditioned Conjugate Gradient for sparse SPD `A x = b`: split `A = D + L + U` (`L = sp.tril(A, k=-1)`), apply the symmetric SPD preconditioner `M^{-1} r = (D + omega U)^{-1} (omega (2 - omega) D) (D + omega L)^{-1} r` via two sparse triangular solves (`scipy.sparse.linalg.spsolve_triangular`), and iterate PCG to relative residual `||A x - b||_2 / ||b||_2 <= 1e-8` with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def ssor_preconditioned_cg(
    A: sp.csr_matrix,
    b: np.ndarray,
    omega: float = 1.25,
    tol: float = 1e-9,
    max_iter: int = 500,
) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = b.shape[0]
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return np.zeros(n, dtype=np.float64)
    d = A.diagonal().astype(np.float64)
    L_low = sp.tril(A, k=-1).tocsr()
    DL = (sp.diags(d, format="csr") + omega * L_low).tocsr()
    DU = (sp.diags(d, format="csr") + omega * L_low.T).tocsr()
    scale = omega * (2.0 - omega) * d

    def apply_precond(v: np.ndarray) -> np.ndarray:
        y = spla.spsolve_triangular(DL, v, lower=True)
        return spla.spsolve_triangular(DU, scale * y, lower=False)

    x = np.zeros(n, dtype=np.float64)
    r = b.copy()
    z = apply_precond(r)
    p = z.copy()
    rz = float(np.dot(r, z))
    for _ in range(max_iter):
        Ap = A @ p
        pAp = float(np.dot(p, Ap))
        if abs(pAp) < 1e-30:
            break
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if float(np.linalg.norm(r)) <= tol * bnorm:
            break
        z = apply_precond(r)
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def ssor_preconditioned_cg(A, b, omega=1.25, tol=1e-9, max_iter=500):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def ssor_preconditioned_cg(A, b, omega=1.25, tol=1e-9, max_iter=500):
    # BUG: applies a single SSOR sweep without PCG iterations!
    d = A.diagonal().astype(np.float64)
    DL = (sp.diags(d, format="csr") + omega * sp.tril(A, k=-1)).tocsr()
    DU = (sp.diags(d, format="csr") + omega * sp.triu(A, k=1)).tocsr()
    y = spla.spsolve_triangular(DL, b, lower=True)
    return spla.spsolve_triangular(DU, (omega * (2.0 - omega) * d) * y, lower=False)
""",
            "thinking": "Factor the SSOR split into sparse lower triangular `D + omega L` and upper triangular `D + omega U`, apply `spsolve_triangular` forward and backward with central scaling `omega (2 - omega) D` so `M^{-1}` is SPD, and drive PCG to `||r|| <= tol * ||b||`.",
        },
        "sparse_lgmres_solve": {
            "fn_name": "sparse_lgmres_equilibrated",
            "spec": "Solve non-symmetric sparse linear system `A x = b` using `scipy.sparse.linalg.lgmres` (`inner_m=25`, `outer_k=4`) paired with a row-L2 equilibrated diagonal `LinearOperator` preconditioner `M(v) = v / ||A[i,:]||_2` (safely handling zero rows) to relative residual `||A x - b||_2 / ||b||_2 <= 1e-8` with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_lgmres_equilibrated(A: sp.csr_matrix, b: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = A.shape[0]
    row_norms = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    inv_rn = np.where(row_norms > 1e-15, 1.0 / np.where(row_norms > 1e-15, row_norms, 1.0), 1.0)
    M = spla.LinearOperator((n, n), matvec=lambda v: inv_rn * v, dtype=np.float64)
    x, _ = spla.lgmres(A, b, M=M, inner_m=25, outer_k=4, rtol=1e-10, atol=1e-12, maxiter=200)
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_lgmres_equilibrated(A, b):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_lgmres_equilibrated(A, b):
    # BUG: tiny inner_m=2 and maxiter=1 never converges!
    x, _ = spla.lgmres(A, b, inner_m=2, maxiter=1, rtol=1e-1)
    return x
""",
            "thinking": "Compute sparse row L2 norms via `sqrt(A.multiply(A).sum(axis=1))`, wrap `v -> inv_rn * v` in a `LinearOperator`, and solve via augmented Krylov `spla.lgmres(..., M=M, inner_m=25, outer_k=4, rtol=1e-10)`.",
        },
        "graph_tv_irls_denoise": {
            "fn_name": "sparse_graph_tv_denoise",
            "spec": "Perform `n_iters` iterations of Iteratively Reweighted Least Squares (IRLS) for edge-preserving Huber Graph Total Variation denoising minimizing `E(u) = 0.5 ||u - y||_2^2 + 0.5 * lam * sum_{i,j} A_ij sqrt((u_i - u_j)^2 + eps^2)`. Starting from `u = y.copy()`, at each iteration compute reweighted sparse edge weights `w_ij = A_ij / sqrt((u_i - u_j)^2 + eps^2)` directly on COO edge arrays `(row, col)`, build the weighted Laplacian `L_t = D_t - W_t`, and solve `(I + lam * L_t) u = y` via Jacobi-preconditioned `spla.cg` (warm-started at `x0=u`) with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_graph_tv_denoise(
    A: sp.csr_matrix,
    y: np.ndarray,
    lam: float = 0.35,
    eps: float = 0.01,
    n_iters: int = 8,
) -> np.ndarray:
    coo = A.tocsr().astype(np.float64).tocoo()
    y = np.asarray(y, dtype=np.float64)
    n = y.shape[0]
    u = y.copy()
    I = sp.eye(n, format="csr", dtype=np.float64)
    for _ in range(n_iters):
        diff = u[coo.row] - u[coo.col]
        w = coo.data / np.sqrt(diff * diff + eps * eps)
        W = sp.csr_matrix((w, (coo.row, coo.col)), shape=(n, n))
        deg = np.asarray(W.sum(axis=1)).ravel()
        L = (sp.diags(deg, format="csr") - W).tocsr()
        M = (I + lam * L).tocsr()
        inv_d = 1.0 / M.diagonal()
        P = spla.LinearOperator((n, n), matvec=lambda v, d=inv_d: d * v, dtype=np.float64)
        u, _ = spla.cg(M, y, x0=u, M=P, rtol=1e-10, atol=1e-12, maxiter=1000)
    return u
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_graph_tv_denoise(A, y, lam=0.35, eps=0.01, n_iters=8):
    M = A.toarray(); n = M.shape[0]; u = y.copy()
    for _ in range(n_iters):
        W = M / np.sqrt((u[:, None] - u[None, :]) ** 2 + eps * eps)
        L = np.diag(W.sum(1)) - W
        u = np.linalg.solve(np.eye(n) + lam * L, y)
    return u
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_graph_tv_denoise(A, y, lam=0.35, eps=0.01, n_iters=8):
    # BUG: solves static linear Tikhonov without IRLS Huber edge reweighting!
    n = A.shape[0]; deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg, format="csr") - A.tocsr()).tocsr()
    u, _ = spla.cg((sp.eye(n, format="csr") + lam * L).tocsr(), y, rtol=1e-10)
    return u
""",
            "thinking": "Evaluate edge differences `u[coo.row] - u[coo.col]` in `O(nnz)` directly on COO arrays, reweight `w = coo.data / sqrt(diff^2 + eps^2)` to form the Huber-TV sparse Laplacian `L_t`, and warm-start Jacobi-preconditioned `spla.cg` on `(I + lam * L_t) u = y` for `n_iters` steps.",
        },
        "sparse_clustering_coeff": {
            "fn_name": "sparse_clustering_coefficients",
            "spec": "Given undirected sparse graph `A`, remove self-loops and binarize (`B` with 0/1 entries), compute per-node triangle counts via sparse Hadamard product `two_tris = ((B @ B).multiply(B)).sum(axis=1)`, local clustering coefficients `c_i = two_tris_i / (d_i * (d_i - 1))` (0 when `d_i < 2`), and global transitivity `T = sum(two_tris) / sum(d_i * (d_i - 1))` purely via sparse CSR ops. Return `(c, T)`.",
            "gold": """
import numpy as np
import scipy.sparse as sp

def sparse_clustering_coefficients(A: sp.csr_matrix) -> tuple[np.ndarray, float]:
    B = A.tocsr().astype(np.float64).copy()
    B.setdiag(0.0)
    B.eliminate_zeros()
    B.data[:] = 1.0
    deg = np.asarray(B.sum(axis=1)).ravel()
    two_tris = np.asarray((B @ B).multiply(B).sum(axis=1)).ravel()
    wedges = deg * (deg - 1.0)
    local_c = np.where(wedges > 0.0, two_tris / np.where(wedges > 0.0, wedges, 1.0), 0.0)
    total_wedges = float(wedges.sum())
    transitivity = float(two_tris.sum()) / total_wedges if total_wedges > 0.0 else 0.0
    return local_c, transitivity
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_clustering_coefficients(A):
    M = (A.toarray() > 0).astype(float); np.fill_diagonal(M, 0.0)
    d = M.sum(1); two_t = np.diag(M @ M @ M); w = d * (d - 1.0)
    c = np.where(w > 0, two_t / np.where(w > 0, w, 1.0), 0.0)
    return c, float(two_t.sum() / w.sum())
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_clustering_coefficients(A):
    # BUG: forgets factor of 2 (divides 0.5*two_tris by d*(d-1) instead of 2*t/(d*(d-1)))!
    B = A.tocsr().astype(np.float64).copy(); B.setdiag(0.0); B.eliminate_zeros(); B.data[:] = 1.0
    d = np.asarray(B.sum(1)).ravel()
    t = 0.5 * np.asarray((B @ B).multiply(B).sum(1)).ravel()
    w = d * (d - 1.0)
    c = np.where(w > 0, t / np.where(w > 0, w, 1.0), 0.0)
    return c, float(t.sum() / w.sum())
""",
            "thinking": "Zero self-loops and binarize `B`, compute `(B^3)_{ii} = 2 * t_i` sparsely via `(B @ B).multiply(B).sum(axis=1)`, and divide safely by `d_i * (d_i - 1)` for both local clustering coefficients and global transitivity.",
        },
        "amg_twogrid_vcycle": {
            "fn_name": "sparse_twogrid_vcycle_solve",
            "spec": "Solve sparse SPD `A x = b` using a 2-grid Algebraic Multigrid (AMG) V-cycle given sparse prolongation `P: (N, N_c)`: assemble Galerkin coarse operator `A_c = (P^T A P).tocsc()`, factor once via `spla.splu(A_c)`, and iterate V-cycles (`nu` pre-smoothing damped Jacobi sweeps `x += omega * (b - A x) / diag(A)` -> restrict residual `r_c = P^T (b - A x)` -> exact sparse coarse solve `e_c = lu_c.solve(r_c)` -> prolongate & correct `x += P @ e_c` -> `nu` post-smoothing damped Jacobi sweeps) until `||b - A x||_2 / ||b||_2 <= tol`, with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_twogrid_vcycle_solve(
    A: sp.csr_matrix,
    P: sp.csr_matrix,
    b: np.ndarray,
    omega: float = 0.67,
    nu: int = 2,
    tol: float = 1e-9,
    max_cycles: int = 80,
) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    P = P.tocsr().astype(np.float64)
    PT = P.T.tocsr()
    b = np.asarray(b, dtype=np.float64)
    bnorm = float(np.linalg.norm(b))
    x = np.zeros_like(b)
    if bnorm == 0.0:
        return x
    inv_d = 1.0 / A.diagonal().astype(np.float64)
    lu_c = spla.splu((PT @ A @ P).tocsc())
    for _ in range(max_cycles):
        for _ in range(nu):
            x = x + omega * inv_d * (b - A @ x)
        rc = PT @ (b - A @ x)
        x = x + P @ lu_c.solve(rc)
        for _ in range(nu):
            x = x + omega * inv_d * (b - A @ x)
        if float(np.linalg.norm(b - A @ x)) <= tol * bnorm:
            break
    return x
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_twogrid_vcycle_solve(A, P, b, omega=0.67, nu=2, tol=1e-9, max_cycles=80):
    return np.linalg.solve(A.toarray(), b)
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp
def sparse_twogrid_vcycle_solve(A, P, b, omega=0.67, nu=2, tol=1e-9, max_cycles=80):
    # BUG: omits coarse-grid correction (pure damped Jacobi stalls on low-frequency modes)!
    inv_d = 1.0 / A.diagonal().astype(np.float64)
    x = np.zeros_like(b, dtype=np.float64)
    for _ in range(max_cycles * 2 * nu):
        x = x + omega * inv_d * (b - A @ x)
    return x
""",
            "thinking": "Factor Galerkin `A_c = P^T A P` once in CSC via `spla.splu`, pair `nu` damped-Jacobi pre/post smoothing sweeps (eliminating high-frequency error) with exact coarse-grid error correction `x += P @ lu_c.solve(P^T @ (b - A @ x))` (eliminating smooth modes).",
        },
        "saddle_point_uzawa": {
            "fn_name": "sparse_saddle_point_schur_solve",
            "spec": "Solve the sparse KKT saddle-point system `A u + B^T p = f`, `B u = g` for sparse SPD `A: (N, N)` and full-row-rank sparse constraint matrix `B: (M, N)` via matrix-free Schur-complement CG: factor `A` once with `lu_a = spla.splu(A.tocsc())`, define `LinearOperator` `S(p) = B @ lu_a.solve(B^T @ p)`, solve `S p = B @ lu_a.solve(f) - g` via `spla.cg`, and recover `u = lu_a.solve(f - B^T @ p)`. Return `(u, p)` with zero dense conversion.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_saddle_point_schur_solve(
    A: sp.csr_matrix,
    B: sp.csr_matrix,
    f: np.ndarray,
    g: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    A_csc = A.tocsc().astype(np.float64)
    B = B.tocsr().astype(np.float64)
    BT = B.T.tocsr()
    f = np.asarray(f, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    m = B.shape[0]
    lu_a = spla.splu(A_csc)
    S_op = spla.LinearOperator((m, m), matvec=lambda p: B @ lu_a.solve(BT @ p), dtype=np.float64)
    rhs_p = B @ lu_a.solve(f) - g
    p, _ = spla.cg(S_op, rhs_p, rtol=1e-11, atol=1e-12, maxiter=500)
    u = lu_a.solve(f - BT @ p)
    return u, p
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_saddle_point_schur_solve(A, B, f, g):
    Ad = A.toarray(); Bd = B.toarray(); m = Bd.shape[0]
    K = np.block([[Ad, Bd.T], [Bd, np.zeros((m, m))]])
    sol = np.linalg.solve(K, np.concatenate([f, g]))
    return sol[: Ad.shape[0]], sol[Ad.shape[0] :]
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_saddle_point_schur_solve(A, B, f, g):
    # BUG: ignores equality constraint B u = g (sets Lagrange multiplier p = 0)!
    u = spla.spsolve(A.tocsc().astype(np.float64), np.asarray(f, dtype=np.float64))
    return u, np.zeros(B.shape[0], dtype=np.float64)
""",
            "thinking": "Eliminate `u = A^{-1}(f - B^T p)` using a single sparse SuperLU factorization `lu_a = spla.splu(A.tocsc())`, wrap the SPD Schur complement `S(p) = B @ lu_a.solve(B^T @ p)` in a `LinearOperator`, solve `S p = B @ lu_a.solve(f) - g` via `spla.cg`, and back-substitute for `u`.",
        },
        "kronecker_sylvester_cg": {
            "fn_name": "sparse_sylvester_matrix_free",
            "spec": "Solve the sparse SPD Sylvester equation `A X + X B = C` (`A: (N, N)` sparse SPD, `B: (M, M)` sparse SPD, `C: (N, M)`) matrix-free via `scipy.sparse.linalg.cg` using a `LinearOperator` applying `V -> A @ V + (B @ V.T).T` and a Kronecker-sum diagonal Jacobi preconditioner `1 / (diag(A)[:, None] + diag(B)[None, :])` without ever forming the `(NM x NM)` Kronecker matrix or dense `A`. Return `X: (N, M)` with `||A X + X B - C||_F / ||C||_F <= 1e-8`.",
            "gold": """
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def sparse_sylvester_matrix_free(A: sp.csr_matrix, B: sp.csr_matrix, C: np.ndarray) -> np.ndarray:
    A = A.tocsr().astype(np.float64)
    B = B.tocsr().astype(np.float64)
    C = np.asarray(C, dtype=np.float64)
    n, m = C.shape
    inv_diag = (1.0 / (A.diagonal().astype(np.float64)[:, None] + B.diagonal().astype(np.float64)[None, :])).ravel()

    def matvec(v: np.ndarray) -> np.ndarray:
        V = v.reshape(n, m)
        return (A @ V + (B @ V.T).T).ravel()

    op = spla.LinearOperator((n * m, n * m), matvec=matvec, dtype=np.float64)
    M_op = spla.LinearOperator((n * m, n * m), matvec=lambda v: inv_diag * v, dtype=np.float64)
    x_vec, _ = spla.cg(op, C.ravel(), M=M_op, rtol=1e-10, atol=1e-12, maxiter=1000)
    return x_vec.reshape(n, m)
""",
            "neg_dense": """
import numpy as np, scipy.sparse as sp
def sparse_sylvester_matrix_free(A, B, C):
    n, m = C.shape
    K = np.kron(np.eye(m), A.toarray()) + np.kron(B.toarray().T, np.eye(n))
    return np.linalg.solve(K, C.ravel(order="F")).reshape(n, m, order="F")
""",
            "neg_buggy": """
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
def sparse_sylvester_matrix_free(A, B, C):
    # BUG: solves A X = C ignoring the + X B coupling term!
    return spla.splu(A.tocsc().astype(np.float64)).solve(np.asarray(C, dtype=np.float64))
""",
            "thinking": "Represent `(I_m kron A + B^T kron I_n)` matrix-free on flattened `(N, M)` arrays via `A @ V + (B @ V.T).T` using sparse SpMM, precondition with exact Kronecker-sum inverse diagonal `1 / (diag(A)[:, None] + diag(B)[None, :])`, and solve with `spla.cg`.",
        },
    }


ALGOS = _algo_templates()


def _build_track2_catalog() -> list[dict[str, Any]]:
    """Build 70 Train (scipy/networkx/pyamg) + 18 Eval (sklearn/pygsp/pyg) Track 2 tasks."""
    # Each entry: (task_id, split, algo_key, oss_repo, oss_file, oss_symbol, graph_spec, extra_kwargs, title)
    raw_specs: list[tuple[str, str, str, str, str, str | None, dict[str, Any], dict[str, Any], str]] = [
        # ---------------- TRAIN (70 tasks) ----------------
        # Group A: Laplacians & Sparse Operators (14)
        ("scipy_sym_norm_laplacian_ast", "train", "sym_norm_laplacian", "scipy/scipy", "scipy/sparse/csgraph/_laplacian.py", "laplacian", {"source": "oss_ast_sym", "repo": "scipy/scipy", "target_n": 450}, {}, "Symmetric Normalized Laplacian on SciPy AST Graph"),
        ("scipy_comb_laplacian_sympy", "train", "comb_laplacian", "scipy/scipy", "scipy/sparse/csgraph/_laplacian.py", "laplacian", {"source": "oss_ast_sym", "repo": "sympy/sympy", "target_n": 460}, {}, "Combinatorial Laplacian on SymPy AST Graph"),
        ("scipy_rw_laplacian_kornia", "train", "rw_laplacian", "scipy/scipy", "scipy/sparse/csgraph/_laplacian.py", "_laplacian_sparse", {"source": "oss_ast_sym", "repo": "kornia/kornia", "target_n": 450}, {}, "Random-Walk Laplacian on Kornia AST Graph"),
        ("scipy_sym_adj_statsmodels", "train", "sym_adj_norm", "scipy/scipy", "scipy/sparse/_compressed.py", "_cs_matrix", {"source": "oss_ast_sym", "repo": "statsmodels/statsmodels", "target_n": 460}, {}, "Symmetric Normalized Adjacency on Statsmodels AST Graph"),
        ("nx_norm_laplacian_nx_ast", "train", "sym_norm_laplacian", "networkx/networkx", "networkx/linalg/laplacianmatrix.py", "normalized_laplacian_matrix", {"source": "oss_ast_sym", "repo": "networkx/networkx", "target_n": 450}, {}, "Normalized Laplacian with Isolated-Node Safety on NetworkX AST Graph"),
        ("nx_reg_laplacian_scipy", "train", "reg_sym_laplacian", "networkx/networkx", "networkx/linalg/laplacianmatrix.py", "directed_laplacian_matrix", {"source": "oss_ast_sym", "repo": "scipy/scipy", "target_n": 450}, {"tau": 1.0}, "Degree-Regularized Symmetric Laplacian on SciPy Graph"),
        ("nx_bethe_hessian_mesh", "train", "bethe_hessian", "networkx/networkx", "networkx/linalg/bethehessianmatrix.py", "bethe_hessian_matrix", {"source": "mesh2d_adj", "nx": 21, "ny": 21}, {"r": 2.0}, "Sparse Bethe Hessian Operator on 21x21 Mesh"),
        ("nx_modularity_matvec_sm", "train", "modularity_matvec", "networkx/networkx", "networkx/linalg/modularitymatrix.py", "modularity_matrix", {"source": "oss_ast_sym", "repo": "statsmodels/statsmodels", "target_n": 460}, {}, "Matrix-Free Sparse Modularity Operator on Statsmodels Graph"),
        ("nx_signless_laplacian_sympy", "train", "signless_norm_laplacian", "networkx/networkx", "networkx/linalg/laplacianmatrix.py", "laplacian_matrix", {"source": "oss_ast_sym", "repo": "sympy/sympy", "target_n": 460}, {}, "Signless Normalized Laplacian on SymPy AST Graph"),
        ("pyamg_gcn_selfloop_mesh", "train", "gcn_selfloop_norm", "pyamg/pyamg", "pyamg/graph.py", "maximal_independent_set", {"source": "mesh2d_adj", "nx": 22, "ny": 22}, {}, "Self-Loop Renormalized Propagation Operator on 22x22 Mesh"),
        ("pyamg_galerkin_rap_mesh", "train", "galerkin_rap", "pyamg/pyamg", "pyamg/strength.py", "symmetric_strength_of_connection", {"source": "poisson2d_spd", "nx": 22, "ny": 22, "shift": 0.1}, {}, "AMG Galerkin Coarse-Grid Triple Product P^T A P"),
        ("pyamg_reg_laplacian_aniso", "train", "reg_sym_laplacian", "pyamg/pyamg", "pyamg/gallery/diffusion.py", "diffusion_stencil_2d", {"source": "mesh2d_adj", "nx": 22, "ny": 22, "wx": 3.0, "wy": 1.0}, {"tau": 0.5}, "Regularized Anisotropic Diffusion Laplacian"),
        ("scipy_csr_row_l1_sympy", "train", "csr_row_l1_norm", "scipy/scipy", "scipy/sparse/_compressed.py", "_cs_matrix", {"source": "oss_ast_dir", "repo": "sympy/sympy", "target_n": 460}, {}, "CSR Row-Stochastic L1 Normalization on SymPy AST Graph"),
        ("scipy_csr_row_l2_scipy", "train", "csr_row_l2_norm", "scipy/scipy", "scipy/sparse/_data.py", "_data_matrix", {"source": "oss_ast_dir", "repo": "scipy/scipy", "target_n": 450}, {}, "CSR Row Unit-L2 Normalization on SciPy AST Graph"),

        # Group B: PageRank, PPR, Katz, HITS, Eigenvector Centrality (12)
        ("nx_pagerank_scipy_ast", "train", "pagerank", "networkx/networkx", "networkx/algorithms/link_analysis/pagerank_alg.py", "pagerank", {"source": "oss_ast_dir", "repo": "scipy/scipy", "target_n": 450}, {"alpha": 0.85}, "PageRank with Dangling-Node Redistribution on SciPy AST Graph"),
        ("nx_pagerank_sympy_ast", "train", "pagerank", "networkx/networkx", "networkx/algorithms/link_analysis/pagerank_alg.py", "pagerank", {"source": "oss_ast_dir", "repo": "sympy/sympy", "target_n": 460}, {"alpha": 0.90}, "PageRank (alpha=0.90) on SymPy AST Dependency Graph"),
        ("nx_pagerank_kornia_ast", "train", "pagerank", "networkx/networkx", "networkx/algorithms/link_analysis/pagerank_alg.py", "pagerank", {"source": "oss_ast_dir", "repo": "kornia/kornia", "target_n": 450}, {"alpha": 0.80}, "PageRank (alpha=0.80) on Kornia AST Dependency Graph"),
        ("nx_pagerank_statsmodels_ast", "train", "pagerank", "networkx/networkx", "networkx/algorithms/link_analysis/pagerank_alg.py", "pagerank", {"source": "oss_ast_dir", "repo": "statsmodels/statsmodels", "target_n": 460}, {"alpha": 0.85}, "PageRank on Statsmodels AST Dependency Graph"),
        ("nx_ppr_scipy_ast", "train", "personalized_pagerank", "networkx/networkx", "networkx/algorithms/link_analysis/pagerank_alg.py", "pagerank", {"source": "oss_ast_dir", "repo": "scipy/scipy", "target_n": 450}, {"alpha": 0.85}, "Personalized PageRank on SciPy AST Graph"),
        ("nx_ppr_nx_ast", "train", "personalized_pagerank", "networkx/networkx", "networkx/algorithms/link_analysis/pagerank_alg.py", "pagerank", {"source": "oss_ast_dir", "repo": "networkx/networkx", "target_n": 450}, {"alpha": 0.80}, "Personalized PageRank on NetworkX AST Graph"),
        ("nx_katz_scipy_ast", "train", "katz_centrality", "networkx/networkx", "networkx/algorithms/centrality/katz.py", "katz_centrality", {"source": "oss_ast_dir", "repo": "scipy/scipy", "target_n": 450}, {"alpha": 0.04, "beta": 1.0}, "Sparse Katz Centrality on SciPy AST Graph"),
        ("nx_katz_sympy_ast", "train", "katz_centrality", "networkx/networkx", "networkx/algorithms/centrality/katz.py", "katz_centrality_numpy", {"source": "oss_ast_dir", "repo": "sympy/sympy", "target_n": 460}, {"alpha": 0.03, "beta": 1.0}, "Sparse Katz Centrality on SymPy AST Graph"),
        ("nx_hits_scipy_ast", "train", "hits_alg", "networkx/networkx", "networkx/algorithms/link_analysis/hits_alg.py", "hits", {"source": "oss_ast_dir", "repo": "scipy/scipy", "target_n": 450}, {}, "Sparse HITS Hubs & Authorities on SciPy AST Graph"),
        ("nx_hits_kornia_ast", "train", "hits_alg", "networkx/networkx", "networkx/algorithms/link_analysis/hits_alg.py", "hits", {"source": "oss_ast_dir", "repo": "kornia/kornia", "target_n": 450}, {}, "Sparse HITS Hubs & Authorities on Kornia AST Graph"),
        ("nx_eigcent_weighted_mesh", "train", "eigenvector_centrality", "networkx/networkx", "networkx/algorithms/centrality/eigenvector.py", "eigenvector_centrality", {"source": "wmesh2d_adj", "nx": 21, "ny": 21, "seed": 11}, {}, "Sparse Eigenvector Centrality on Weighted 21x21 Mesh"),
        ("nx_ppr_kornia_ast", "train", "personalized_pagerank", "networkx/networkx", "networkx/algorithms/link_analysis/pagerank_alg.py", "pagerank", {"source": "oss_ast_dir", "repo": "kornia/kornia", "target_n": 450}, {"alpha": 0.88}, "Personalized PageRank on Kornia AST Graph"),

        # Group C: Iterative Krylov & Preconditioned Linear Solvers (16)
        ("pyamg_jcg_poisson2d", "train", "jacobi_cg", "pyamg/pyamg", "pyamg/krylov/_cg.py", "cg", {"source": "poisson2d_spd", "nx": 21, "ny": 21, "shift": 0.15}, {}, "Jacobi-Preconditioned CG on 2D Poisson SPD (N=441)"),
        ("pyamg_jcg_aniso2d", "train", "jacobi_cg", "pyamg/pyamg", "pyamg/krylov/_cg.py", "cg", {"source": "poisson2d_spd", "nx": 22, "ny": 22, "wx": 5.0, "wy": 1.0, "shift": 0.2}, {}, "Jacobi-Preconditioned CG on Anisotropic 5:1 Diffusion (N=484)"),
        ("pyamg_jcg_poisson3d", "train", "jacobi_cg", "pyamg/pyamg", "pyamg/gallery/laplacian.py", "poisson", {"source": "poisson3d_spd", "nx": 8, "ny": 8, "nz": 8, "shift": 0.2}, {}, "Jacobi-Preconditioned CG on 3D 8x8x8 Poisson SPD (N=512)"),
        ("pyamg_jcg_scipy_ast", "train", "jacobi_cg", "pyamg/pyamg", "pyamg/krylov/_cg.py", "cg", {"source": "oss_ast_spd", "repo": "scipy/scipy", "target_n": 450, "shift": 0.25}, {}, "Jacobi-Preconditioned CG on Shifted SciPy Graph Laplacian"),
        ("pyamg_jbicgstab_advdiff", "train", "jacobi_bicgstab", "pyamg/pyamg", "pyamg/krylov/_bicgstab.py", "bicgstab", {"source": "advdiff2d", "nx": 21, "ny": 21, "eps": 1.0, "bx": 0.8, "by": 0.4}, {}, "Jacobi-Preconditioned BiCGSTAB on 2D Advection-Diffusion"),
        ("pyamg_jbicgstab_sympy_dir", "train", "jacobi_bicgstab", "pyamg/pyamg", "pyamg/krylov/_bicgstab.py", "bicgstab", {"source": "oss_ast_nonsym", "repo": "sympy/sympy", "target_n": 460, "shift": 2.0}, {}, "Jacobi-Preconditioned BiCGSTAB on Directed SymPy Graph Operator"),
        ("pyamg_jbicgstab_upwind22", "train", "jacobi_bicgstab", "pyamg/pyamg", "pyamg/gallery/advection.py", "advection_2d", {"source": "advdiff2d", "nx": 22, "ny": 22, "eps": 0.5, "bx": 1.2, "by": 0.7}, {}, "Jacobi-Preconditioned BiCGSTAB on Strong-Advection 22x22 Mesh"),
        ("scipy_cg_varcoeff_spd", "train", "scipy_cg_linop", "scipy/scipy", "scipy/sparse/linalg/_isolve/iterative.py", "cg", {"source": "varcoeff_spd", "nx": 23, "ny": 23, "seed": 23}, {}, "SciPy CG + Jacobi LinearOperator on Variable-Coeff SPD (N=529)"),
        ("scipy_jbicgstab_kornia_dir", "train", "jacobi_bicgstab", "scipy/scipy", "scipy/sparse/linalg/_isolve/iterative.py", "bicgstab", {"source": "oss_ast_nonsym", "repo": "kornia/kornia", "target_n": 450, "shift": 2.2}, {}, "Jacobi-Preconditioned BiCGSTAB on Directed Kornia Operator"),
        ("scipy_minres_indef_21", "train", "scipy_minres", "scipy/scipy", "scipy/sparse/linalg/_isolve/minres.py", "minres", {"source": "poisson2d_spd", "nx": 21, "ny": 21, "shift": 0.0}, {"shift": 1.35}, "Sparse MINRES on Symmetric Indefinite Shifted Laplacian"),
        ("scipy_lsqr_ridge_scipy", "train", "sparse_ridge_lsqr", "scipy/scipy", "scipy/sparse/linalg/_isolve/lsqr.py", "lsqr", {"source": "oss_ast_dir", "repo": "scipy/scipy", "target_n": 450}, {"lam": 0.5}, "Matrix-Free Sparse Ridge Regression via LSQR on SciPy Graph"),
        ("pyamg_cgnr_advdiff", "train", "cgnr_normal", "pyamg/pyamg", "pyamg/krylov/_cgnr.py", "cgnr", {"source": "advdiff2d", "nx": 21, "ny": 21, "eps": 1.0, "bx": 0.5, "by": 0.3}, {}, "Matrix-Free CGNR Normal-Equation Solver on Advection-Diffusion"),
        ("pyamg_cr_nx_spd", "train", "conjugate_residual", "pyamg/pyamg", "pyamg/krylov/_cr.py", "cr", {"source": "oss_ast_spd", "repo": "networkx/networkx", "target_n": 450, "shift": 0.4}, {}, "Conjugate Residual (CR) Solver on NetworkX Graph Laplacian"),
        ("pyamg_damped_jacobi_spd", "train", "damped_jacobi_solve", "pyamg/pyamg", "pyamg/relaxation/relaxation.py", "jacobi", {"source": "oss_ast_spd", "repo": "kornia/kornia", "target_n": 450, "shift": 2.0}, {"omega": 0.75}, "Damped Jacobi Relaxation Solver on Diagonally Dominant SPD"),
        ("scipy_spilu_gmres_23", "train", "spilu_gmres", "scipy/scipy", "scipy/sparse/linalg/_dsolve/linsolve.py", "spilu", {"source": "advdiff2d", "nx": 23, "ny": 23, "eps": 0.4, "bx": 1.5, "by": 0.9}, {}, "Incomplete-LU (spilu) Preconditioned GMRES on 23x23 Advection"),
        ("scipy_splu_multirhs_22", "train", "splu_multi_rhs", "scipy/scipy", "scipy/sparse/linalg/_dsolve/linsolve.py", "splu", {"source": "advdiff2d", "nx": 22, "ny": 22, "eps": 1.0, "bx": 0.6, "by": 0.5}, {}, "Sparse SuperLU Multi-RHS Solve A X = B (N=484, K=6)"),

        # Group D: SpMM/SpMV, CSR Slicing, Transpose & Structural Ops (10)
        ("scipy_spmm_2hop_sympy", "train", "spmm_two_hop", "scipy/scipy", "scipy/sparse/_compressed.py", "_cs_matrix", {"source": "oss_ast_sym", "repo": "sympy/sympy", "target_n": 460}, {}, "2-Hop Normalized Sparse SpMM S @ (S @ X) on SymPy Graph"),
        ("scipy_csr_subgraph_sm", "train", "csr_subgraph_slice", "scipy/scipy", "scipy/sparse/_index.py", "IndexMixin", {"source": "oss_ast_dir", "repo": "statsmodels/statsmodels", "target_n": 460}, {}, "CSR Induced Subgraph Slicing & Symmetrization on Statsmodels"),
        ("scipy_sym_skew_scipy", "train", "sparse_sym_skew_decomp", "scipy/scipy", "scipy/sparse/_compressed.py", "_cs_matrix", {"source": "oss_ast_dir", "repo": "scipy/scipy", "target_n": 450}, {}, "Sparse Symmetric/Skew-Symmetric Decomposition on SciPy AST"),
        ("scipy_csr_prune_wmesh", "train", "csr_row_threshold_prune", "scipy/scipy", "scipy/sparse/_compressed.py", "eliminate_zeros", {"source": "wmesh2d_adj", "nx": 22, "ny": 22, "seed": 41}, {"tau": 0.8}, "CSR Threshold Pruning + Row L1 Renormalization on Weighted Mesh"),
        ("scipy_diag_scale_sm", "train", "sparse_diag_scale_both", "scipy/scipy", "scipy/sparse/_construct.py", "diags", {"source": "oss_ast_sym", "repo": "statsmodels/statsmodels", "target_n": 460}, {}, "Sparse Bilateral Diagonal Scaling D_l A D_r"),
        ("scipy_kron_lap_22", "train", "sparse_kron_grid_lap", "scipy/scipy", "scipy/sparse/_construct.py", "kron", {"source": "mesh2d_adj", "nx": 22, "ny": 22}, {"nx": 22, "ny": 22}, "Kronecker-Sum 2D Sparse Grid Laplacian Assembly (N=484)"),
        ("scipy_triangle_tri2d", "train", "triangle_count_diag", "scipy/scipy", "scipy/sparse/_matrix.py", "spmatrix", {"source": "tri2d_adj", "nx": 21, "ny": 21}, {}, "Sparse Per-Node Triangle Counting on 2D Triangulated FEM Mesh"),
        ("scipy_norms_sympy", "train", "sparse_norms_bundle", "scipy/scipy", "scipy/sparse/linalg/_norm.py", "norm", {"source": "oss_ast_dir", "repo": "sympy/sympy", "target_n": 460}, {}, "Sparse Frobenius Norm, tr(A^T A) & Row-L1 Norm on SymPy AST"),
        ("pyamg_strength_wmesh", "train", "strength_drop_tol", "pyamg/pyamg", "pyamg/strength.py", "classical_strength_of_connection", {"source": "wmesh2d_adj", "nx": 22, "ny": 22, "seed": 55}, {"theta": 0.55}, "Classical AMG Strength-of-Connection Sparse Filter"),
        ("scipy_spmm_mean_kornia", "train", "spmm_mean_agg", "scipy/scipy", "scipy/sparse/_compressed.py", "_cs_matrix", {"source": "oss_ast_sym", "repo": "kornia/kornia", "target_n": 450}, {}, "Sparse Mean Neighborhood SpMM Aggregation on Kornia Graph"),

        # Group E: Heat Kernel, Graph Diffusion & Spectral Filters (10)
        ("scipy_heat_expm_mesh21", "train", "heat_expm", "scipy/scipy", "scipy/sparse/linalg/_expm_multiply.py", "expm_multiply", {"source": "mesh2d_adj", "nx": 21, "ny": 21}, {"t": 0.5}, "Exact Sparse Heat Diffusion exp(-t L_sym) x on 21x21 Mesh"),
        ("scipy_heat_expm_ast", "train", "heat_expm", "scipy/scipy", "scipy/sparse/linalg/_expm_multiply.py", "expm_multiply", {"source": "oss_ast_conn", "repo": "scipy/scipy", "target_n": 450}, {"t": 0.35}, "Exact Sparse Heat Diffusion on Connected SciPy AST Graph"),
        ("scipy_heat_expm_3d", "train", "heat_expm", "scipy/scipy", "scipy/sparse/linalg/_expm_multiply.py", "expm_multiply", {"source": "mesh3d_adj", "nx": 8, "ny": 8, "nz": 8}, {"t": 0.4}, "Exact Sparse 3D Heat Diffusion on 8x8x8 Mesh (N=512)"),
        ("scipy_back_euler_21", "train", "backward_euler_heat", "scipy/scipy", "scipy/sparse/linalg/_isolve/iterative.py", "cg", {"source": "mesh2d_adj", "nx": 21, "ny": 21}, {"dt": 0.25}, "Implicit Backward Euler Graph Diffusion Step via Sparse CG"),
        ("scipy_crank_nicolson_22", "train", "crank_nicolson_heat", "scipy/scipy", "scipy/sparse/linalg/_dsolve/linsolve.py", "spsolve", {"source": "mesh2d_adj", "nx": 22, "ny": 22}, {"dt": 0.4}, "Crank-Nicolson Sparse Graph Diffusion Step (N=484)"),
        ("scipy_ppr_diff_scipy", "train", "ppr_linear_solve", "scipy/scipy", "scipy/sparse/linalg/_isolve/iterative.py", "cg", {"source": "oss_ast_conn", "repo": "scipy/scipy", "target_n": 450}, {"alpha": 2.0}, "Screened Poisson / PPR Graph Diffusion (I + alpha L_sym) u = x"),
        ("scipy_cheb_heat_21", "train", "chebyshev_heat", "scipy/scipy", "scipy/sparse/linalg/_interface.py", "LinearOperator", {"source": "mesh2d_adj", "nx": 21, "ny": 21}, {"t": 1.0, "K": 12}, "Order-12 Chebyshev Heat Kernel Filter on 21x21 Mesh"),
        ("scipy_wave_leapfrog_22", "train", "wave_leapfrog", "scipy/scipy", "scipy/sparse/_compressed.py", "_cs_matrix", {"source": "mesh2d_adj", "nx": 22, "ny": 22}, {"dt": 0.25}, "Sparse Graph Wave Equation Leapfrog Step (N=484)"),
        ("scipy_biharmonic_21", "train", "biharmonic_linop", "scipy/scipy", "scipy/sparse/linalg/_isolve/iterative.py", "cg", {"source": "mesh2d_adj", "nx": 21, "ny": 21}, {"alpha": 0.1}, "Matrix-Free Biharmonic Smoothing (I + alpha L^2) u = f"),
        ("scipy_lazy_rw_sm", "train", "lazy_rw_multistep", "scipy/scipy", "scipy/sparse/_compressed.py", "_cs_matrix", {"source": "oss_ast_sym", "repo": "statsmodels/statsmodels", "target_n": 460}, {"steps": 8}, "8-Step Sparse Lazy Random Walk Diffusion on Statsmodels Graph"),

        # Group F: Fiedler Algebraic Connectivity & Sparse Spectral (8)
        ("nx_fiedler_mesh_21", "train", "fiedler_comb", "networkx/networkx", "networkx/linalg/algebraicconnectivity.py", "algebraic_connectivity", {"source": "mesh2d_adj", "nx": 21, "ny": 21}, {}, "Fiedler Algebraic Connectivity & Vector on 21x21 Mesh"),
        ("nx_fiedler_norm_22", "train", "fiedler_norm", "networkx/networkx", "networkx/linalg/algebraicconnectivity.py", "fiedler_vector", {"source": "mesh2d_adj", "nx": 22, "ny": 22}, {}, "Normalized Laplacian Fiedler Pair on 22x22 Mesh"),
        ("nx_fiedler_mesh_3d", "train", "fiedler_comb", "networkx/networkx", "networkx/linalg/algebraicconnectivity.py", "algebraic_connectivity", {"source": "mesh3d_adj", "nx": 8, "ny": 8, "nz": 8}, {}, "Fiedler Algebraic Connectivity on 3D 8x8x8 Mesh (N=512)"),
        ("nx_fiedler_aniso_21", "train", "fiedler_comb", "networkx/networkx", "networkx/linalg/algebraicconnectivity.py", "fiedler_vector", {"source": "mesh2d_adj", "nx": 21, "ny": 22, "wx": 3.0, "wy": 1.0}, {}, "Fiedler Pair on Anisotropic 21x22 FEM Mesh"),
        ("scipy_dom_eig_scipy_ast", "train", "dominant_eigenpair", "scipy/scipy", "scipy/sparse/linalg/_eigen/arpack/arpack.py", "eigsh", {"source": "oss_ast_sym", "repo": "scipy/scipy", "target_n": 450}, {}, "Dominant Sparse Eigenpair of Symmetrized SciPy AST Graph"),
        ("scipy_spectral_k3_mesh", "train", "spectral_embed_k3", "scipy/scipy", "scipy/sparse/linalg/_eigen/lobpcg/lobpcg.py", "lobpcg", {"source": "tri2d_adj", "nx": 21, "ny": 21}, {"k": 3}, "Smallest 3 Nontrivial Spectral Modes of Triangulated Mesh"),
        ("scipy_svds_k4_sympy", "train", "svds_topk", "scipy/scipy", "scipy/sparse/linalg/_eigen/_svds.py", "svds", {"source": "oss_ast_dir", "repo": "sympy/sympy", "target_n": 460}, {"k": 4}, "Top-4 Sparse Singular Values of Directed SymPy AST Matrix"),
        ("nx_rayleigh_kornia", "train", "dirichlet_rayleigh", "networkx/networkx", "networkx/linalg/spectrum.py", "laplacian_spectrum", {"source": "oss_ast_sym", "repo": "kornia/kornia", "target_n": 450}, {}, "Sparse Dirichlet Energy & Normalized Rayleigh Quotient on Kornia"),

        # ---------------- EVAL (18 tasks — strictly disjoint repos, graphs & 18 unseen algo_keys!) ----------------
        ("sklearn_signed_norm_laplacian", "eval", "signed_graph_norm_laplacian", "scikit-learn/scikit-learn", "sklearn/manifold/_spectral_embedding.py", "spectral_embedding", {"source": "oss_ast_signed", "repo": "scikit-learn/scikit-learn", "target_n": 470, "seed": 137}, {}, "Kunegis Signed-Graph Normalized Laplacian on Scikit-Learn AST Graph"),
        ("sklearn_sinkhorn_knopp_bistochastic", "eval", "sinkhorn_knopp_scaling", "scikit-learn/scikit-learn", "sklearn/utils/sparsefuncs.py", "inplace_row_scale", {"source": "oss_ast_sym", "repo": "scikit-learn/scikit-learn", "target_n": 470}, {"gamma": 2.0}, "Sparse Sinkhorn-Knopp Doubly-Stochastic Scaling on Scikit-Learn AST"),
        ("sklearn_csr_col_var", "eval", "csr_col_variance", "scikit-learn/scikit-learn", "sklearn/utils/sparsefuncs.py", "mean_variance_axis", {"source": "oss_ast_dir", "repo": "scikit-learn/scikit-learn", "target_n": 470}, {}, "Sparse Per-Column Mean & Variance on Scikit-Learn AST Matrix"),
        ("sklearn_rcm_bandwidth_reduction", "eval", "rcm_bandwidth_reorder", "scikit-learn/scikit-learn", "sklearn/cluster/_spectral.py", "spectral_clustering", {"source": "mesh2d_permuted", "nx": 21, "ny": 22, "seed": 123}, {}, "Reverse Cuthill-McKee Sparse Bandwidth Reduction & Reordering (N=462)"),
        ("sklearn_sparse_weighted_sssp", "eval", "sparse_sssp_dijkstra", "scikit-learn/scikit-learn", "sklearn/utils/graph.py", "single_source_shortest_path_length", {"source": "oss_ast_conn_weighted", "repo": "scikit-learn/scikit-learn", "target_n": 470, "seed": 105}, {}, "Multi-Source Weighted Sparse Dijkstra SSSP & Harmonic Centrality"),
        ("sklearn_hutchinson_trace_estimator", "eval", "hutchinson_trace_rademacher", "scikit-learn/scikit-learn", "sklearn/utils/_sparse.py", "_align_api_if_sparse", {"source": "oss_ast_spd", "repo": "scikit-learn/scikit-learn", "target_n": 470, "shift": 0.5}, {}, "Deterministic Rademacher Hutchinson Estimator for tr(A^-1) & diag(A^-1)"),
        ("pygsp_chebyshev_bandpass_filter", "eval", "chebyshev_bandpass_filter", "epfl-lts2/pygsp", "pygsp/filters/approximations.py", "compute_cheby_coeff", {"source": "mesh2d_adj", "nx": 21, "ny": 22}, {"mu": 1.0, "sigma": 0.35, "K": 24}, "PyGSP Order-24 Gauss-Chebyshev Bandpass Graph Filter (N=462)"),
        ("pygsp_matrix_exp_communicability", "eval", "katz_expm_communicability", "epfl-lts2/pygsp", "pygsp/filters/heat.py", "Heat", {"source": "oss_ast_conn", "repo": "epfl-lts2/pygsp", "target_n": 470}, {"beta": 0.4}, "Estrada Matrix-Exponential Communicability Action on PyGSP AST Graph"),
        ("pygsp_lanczos_tridiag_ritz", "eval", "lanczos_tridiag_ritz", "epfl-lts2/pygsp", "pygsp/graphs/graph.py", "Graph", {"source": "mesh2d_adj", "nx": 21, "ny": 22}, {"m": 25}, "Reorthogonalized 25-Step Lanczos Tridiagonalization & Ritz Values (N=462)"),
        ("pygsp_ssor_preconditioned_cg", "eval", "ssor_preconditioned_cg", "epfl-lts2/pygsp", "pygsp/features.py", "compute_tig", {"source": "poisson2d_spd", "nx": 21, "ny": 22, "shift": 0.15}, {"omega": 1.25}, "SSOR-Preconditioned Conjugate Gradient via Sparse Triangular Solves"),
        ("pygsp_lgmres_nonsym_solve", "eval", "sparse_lgmres_solve", "epfl-lts2/pygsp", "pygsp/filters/filter.py", "Filter", {"source": "oss_ast_nonsym", "repo": "epfl-lts2/pygsp", "target_n": 470, "shift": 2.0}, {}, "Row-Equilibrated LGMRES Non-Symmetric Solver on PyGSP AST Operator"),
        ("pygsp_graph_tv_irls_denoise", "eval", "graph_tv_irls_denoise", "epfl-lts2/pygsp", "pygsp/features.py", "compute_avg_adj_deg", {"source": "oss_ast_conn", "repo": "epfl-lts2/pygsp", "target_n": 470}, {"lam": 0.35, "eps": 0.01, "n_iters": 8}, "Edge-Preserving Huber Graph Total-Variation IRLS Denoising on PyGSP AST"),
        ("pyg_local_clustering_coefficients", "eval", "sparse_clustering_coeff", "pyg-team/pytorch_geometric", "torch_geometric/utils/_normalize_edge_index.py", "normalize_edge_index", {"source": "tri2d_adj", "nx": 21, "ny": 22}, {}, "Sparse Local Clustering Coefficients & Global Transitivity via A^3 Hadamard"),
        ("pyg_sparse_row_softmax", "eval", "csr_sparse_softmax", "pyg-team/pytorch_geometric", "torch_geometric/utils/_softmax.py", "softmax", {"source": "wmesh2d_adj", "nx": 21, "ny": 22, "seed": 91}, {}, "Sparse CSR Neighborhood Row-Wise Softmax"),
        ("pyg_normalized_cut_21x22", "eval", "normalized_cut", "pyg-team/pytorch_geometric", "torch_geometric/utils/_normalized_cut.py", "normalized_cut", {"source": "mesh2d_adj", "nx": 21, "ny": 22}, {}, "Sparse 2-Way Normalized Cut via Quadratic Form (N=462)"),
        ("pyg_amg_twogrid_vcycle_solver", "eval", "amg_twogrid_vcycle", "pyg-team/pytorch_geometric", "torch_geometric/utils/_spmm.py", "spmm", {"source": "poisson2d_spd", "nx": 21, "ny": 22, "shift": 0.05}, {"omega": 0.67, "nu": 2}, "Two-Grid Algebraic Multigrid (AMG) V-Cycle Solver with Jacobi Smoother"),
        ("pyg_saddle_point_schur_uzawa", "eval", "saddle_point_uzawa", "pyg-team/pytorch_geometric", "torch_geometric/utils/_degree.py", "degree", {"source": "oss_ast_spd", "repo": "jax-ml/jax", "target_n": 500, "shift": 0.5}, {}, "Matrix-Free Schur-Complement KKT Saddle-Point Solver on JAX AST Graph"),
        ("pyg_kronecker_sylvester_solver", "eval", "kronecker_sylvester_cg", "pyg-team/pytorch_geometric", "torch_geometric/utils/_subgraph.py", "subgraph", {"source": "oss_ast_spd", "repo": "pydy/pydy", "target_n": 480, "shift": 0.5}, {}, "Matrix-Free Sparse Kronecker Sylvester Equation Solver AX + XB = C on PyDy AST"),
    ]

    tasks: list[dict[str, Any]] = []
    for tid, split, algo_key, repo, rel_file, sym, gspec, extra, title in raw_specs:
        tpl = ALGOS[algo_key]
        tasks.append(
            {
                "task_id": tid,
                "split": split,
                "algo_key": algo_key,
                "oss_repo": repo,
                "oss_file": rel_file,
                "oss_symbol": sym,
                "graph_spec": gspec,
                "extra_kwargs": extra,
                "title": title,
                "fn_name": tpl["fn_name"],
                "spec_desc": tpl["spec"],
                "gold_code": tpl["gold"].strip(),
                "neg_dense_code": tpl["neg_dense"].strip(),
                "neg_buggy_code": tpl["neg_buggy"].strip(),
                "thinking_points": tpl["thinking"].strip(),
            }
        )
    return tasks


TRACK2_CATALOG: list[dict[str, Any]] = _build_track2_catalog()


# ---------------------------------------------------------------------------
# Deterministic Track 2 Verifier (Residuals, Invariants, Zero-Dense Guard)
# ---------------------------------------------------------------------------


def _make_extra_args(
    algo_key: str,
    A: sp.csr_matrix,
    extra: dict[str, Any],
    seed: int,
    graph_spec: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    pos: list[Any] = [A.copy()]
    kw: dict[str, Any] = dict(extra)

    if algo_key in {
        "modularity_matvec",
        "heat_expm",
        "chebyshev_heat",
        "backward_euler_heat",
        "crank_nicolson_heat",
        "biharmonic_linop",
        "lazy_rw_multistep",
        "dirichlet_rayleigh",
        "ppr_linear_solve",
        "chebyshev_bandpass_filter",
        "katz_expm_communicability",
        "lanczos_tridiag_ritz",
        "graph_tv_irls_denoise",
    }:
        pos.append(rng.standard_normal(n))
    elif algo_key in {
        "jacobi_cg",
        "jacobi_bicgstab",
        "scipy_cg_linop",
        "scipy_minres",
        "sparse_ridge_lsqr",
        "cgnr_normal",
        "spilu_gmres",
        "damped_jacobi_solve",
        "conjugate_residual",
        "ssor_preconditioned_cg",
        "sparse_lgmres_solve",
    }:
        pos.append(rng.standard_normal(n))
    elif algo_key == "personalized_pagerank":
        v = np.zeros(n, dtype=np.float64)
        seeds = rng.choice(n, size=max(10, n // 20), replace=False)
        v[seeds] = rng.uniform(0.5, 2.0, size=seeds.shape[0])
        v /= v.sum()
        pos.append(v)
    elif algo_key == "galerkin_rap":
        # 2x2 piecewise-constant coarsening prolongation operator P: (n, n//4)
        nc = n // 4
        rows = np.arange(n)
        cols = np.minimum(rows // 4, nc - 1)
        P = sp.csr_matrix((np.full(n, 0.5, dtype=np.float64), (rows, cols)), shape=(n, nc))
        pos.append(P)
    elif algo_key == "splu_multi_rhs":
        pos.append(rng.standard_normal((n, 6)))
    elif algo_key in {"spmm_two_hop", "spmm_mean_agg"}:
        pos.append(rng.standard_normal((n, 8)))
    elif algo_key == "csr_subgraph_slice":
        idx = np.sort(rng.choice(n, size=max(200, n // 2), replace=False))
        pos.append(idx)
    elif algo_key == "sparse_diag_scale_both":
        pos.append(rng.uniform(0.5, 2.5, size=n))
        pos.append(rng.uniform(0.5, 2.5, size=n))
    elif algo_key == "wave_leapfrog":
        pos.append(rng.standard_normal(n))
        pos.append(rng.standard_normal(n))
    elif algo_key == "normalized_cut":
        s = np.zeros(n, dtype=np.float64)
        s[: n // 2] = 1.0
        pos.append(s)
    elif algo_key == "sparse_sssp_dijkstra":
        sources = np.sort(rng.choice(n, size=8, replace=False)).astype(np.int64)
        pos.append(sources)
    elif algo_key == "hutchinson_trace_rademacher":
        Z = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n, 16))
        pos.append(Z)
    elif algo_key == "amg_twogrid_vcycle":
        gs = graph_spec or {}
        if "nx" in gs and "ny" in gs and int(gs["nx"]) * int(gs["ny"]) == n:
            nx, ny = int(gs["nx"]), int(gs["ny"])
            cx, cy = (nx + 1) // 2, (ny + 1) // 2
            nc = cx * cy
            rows_p = np.arange(n, dtype=np.int64)
            cols_p = np.array([(y // 2) * cx + (x // 2) for y in range(ny) for x in range(nx)], dtype=np.int64)
            P = sp.csr_matrix((np.ones(n, dtype=np.float64), (rows_p, cols_p)), shape=(n, nc))
        else:
            nc = max(4, n // 4)
            rows_p = np.arange(n, dtype=np.int64)
            cols_p = np.minimum(rows_p // 4, nc - 1)
            P = sp.csr_matrix((np.ones(n, dtype=np.float64), (rows_p, cols_p)), shape=(n, nc))
        pos.append(P)
        pos.append(rng.standard_normal(n))
    elif algo_key == "saddle_point_uzawa":
        m = 32
        cols_b = np.arange(n, dtype=np.int64)
        rows_b = cols_b % m
        vals_b = rng.uniform(0.5, 1.5, size=n)
        B = sp.csr_matrix((vals_b, (rows_b, cols_b)), shape=(m, n))
        pos.append(B)
        pos.append(rng.standard_normal(n))
        pos.append(rng.standard_normal(m))
    elif algo_key == "kronecker_sylvester_cg":
        m = 12
        eB = sp.diags([1.0, 1.0], [-1, 1], shape=(m, m), format="csr")
        dB = np.asarray(eB.sum(axis=1)).ravel()
        B_syl = (sp.diags(dB + 0.5, format="csr") - eB).tocsr()
        pos.append(B_syl)
        pos.append(rng.standard_normal((n, m)))
    return pos, kw


def _exec_sparse_fn(code: str, fn_name: str) -> tuple[Any | None, str | None]:
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, f"<wave28d_t2:{fn_name}>", "exec"), ns, ns)
    except Exception as exc:
        return None, f"exec_error:{type(exc).__name__}:{exc}"
    fn = ns.get(fn_name)
    if not callable(fn):
        return None, f"missing_callable:{fn_name}"
    return fn, None


def verify_track2_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministic verifier for `sparse_linalg_graph`."""
    verifier = row["verifier"]
    fn_name = str(verifier["fn_name"])
    algo_key = str(verifier["algo_key"])
    graph_spec = dict(verifier["graph_spec"])
    extra_kwargs = dict(verifier.get("extra_kwargs") or {})
    gold_code = str(verifier["gold_code"])
    seed = int(verifier.get("seed", 2001))

    cand_code = olib.extract_python_code(pred_text) if pred_text is not None else olib.extract_assistant_text(row)
    if not cand_code:
        return {"passed": False, "score": 0.0, "reason": "empty_code", "kind": "sparse_linalg_graph"}

    # 1. Static AST zero-dense check
    ast_ok, ast_msg = check_ast_sparse_safe(cand_code, fn_name)
    if not ast_ok:
        return {"passed": False, "score": 0.0, "reason": ast_msg, "dense_free": False, "kind": "sparse_linalg_graph"}

    cand_fn, cerr = _exec_sparse_fn(cand_code, fn_name)
    if cerr is not None or cand_fn is None:
        return {"passed": False, "score": 0.0, "reason": cerr or "exec_failed", "kind": "sparse_linalg_graph"}

    ref_fn, rerr = _exec_sparse_fn(gold_code, fn_name)
    if rerr is not None or ref_fn is None:
        return {"passed": False, "score": 0.0, "reason": f"ref_{rerr}", "kind": "sparse_linalg_graph"}

    A = build_graph_from_spec(graph_spec)
    n = A.shape[0]
    assert n >= 400, f"Track 2 requires large sparse N >= 400, got {n}"

    pos_ref, kw_ref = _make_extra_args(algo_key, A, extra_kwargs, seed, graph_spec=graph_spec)
    pos_cand, kw_cand = _make_extra_args(algo_key, A, extra_kwargs, seed, graph_spec=graph_spec)

    # Execute reference and candidate under runtime zero-dense guard!
    try:
        with runtime_no_dense_guard(min_dim=200):
            ref_out = ref_fn(*pos_ref, **kw_ref)
    except Exception as exc:
        return {"passed": False, "score": 0.0, "reason": f"ref_runtime_error:{type(exc).__name__}:{exc}", "kind": "sparse_linalg_graph"}

    try:
        with runtime_no_dense_guard(min_dim=200):
            cand_out = cand_fn(*pos_cand, **kw_cand)
    except RuntimeError as exc:
        if "FORBIDDEN_DENSE_CONVERSION" in str(exc):
            return {"passed": False, "score": 0.0, "reason": str(exc), "dense_free": False, "kind": "sparse_linalg_graph"}
        return {"passed": False, "score": 0.1, "reason": f"runtime_error:{exc}", "kind": "sparse_linalg_graph"}
    except Exception as exc:
        return {"passed": False, "score": 0.1, "reason": f"runtime_error:{type(exc).__name__}:{exc}", "kind": "sparse_linalg_graph"}

    rng = np.random.default_rng(seed + 777)

    # 2. Family-specific exact numerical residuals & structural invariants
    # --- Sparse Matrix Output families ---
    if sp.issparse(ref_out):
        if not sp.issparse(cand_out):
            return {"passed": False, "score": 0.1, "reason": "output_not_sparse", "kind": "sparse_linalg_graph"}
        if cand_out.shape != ref_out.shape:
            return {"passed": False, "score": 0.1, "reason": f"shape_mismatch:{cand_out.shape}!={ref_out.shape}", "kind": "sparse_linalg_graph"}
        cand_csr = cand_out.tocsr()
        if cand_csr.nnz > 0 and not np.all(np.isfinite(cand_csr.data)):
            return {"passed": False, "score": 0.1, "reason": "sparse_output_nonfinite", "kind": "sparse_linalg_graph"}
        # Check exact structural difference & 4 random matvec probes
        diff = (cand_csr - ref_out.tocsr()).tocsr()
        diff.eliminate_zeros()
        max_diff = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        probes = rng.standard_normal((ref_out.shape[1], 4))
        rel_err = float(np.linalg.norm(cand_csr @ probes - ref_out @ probes) / max(np.linalg.norm(ref_out @ probes), 1e-12))
        if not (math.isfinite(rel_err) and math.isfinite(max_diff)) or rel_err > 1e-6 or max_diff > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"sparse_op_mismatch:rel_err={rel_err:.3e},max_diff={max_diff:.3e}", "kind": "sparse_linalg_graph"}
        # Symmetry invariant for symmetric operators
        if algo_key in {
            "sym_norm_laplacian",
            "comb_laplacian",
            "sym_adj_norm",
            "reg_sym_laplacian",
            "bethe_hessian",
            "signless_norm_laplacian",
            "gcn_selfloop_norm",
            "galerkin_rap",
            "csr_subgraph_slice",
            "sparse_kron_grid_lap",
            "signed_graph_norm_laplacian",
        }:
            asym = (cand_csr - cand_csr.T).tocsr()
            asym.eliminate_zeros()
            asym_err = float(np.max(np.abs(asym.data))) if asym.nnz > 0 else 0.0
            if not math.isfinite(asym_err) or asym_err > 1e-9:
                return {"passed": False, "score": 0.3, "reason": f"symmetry_violated:{asym_err:.3e}", "kind": "sparse_linalg_graph"}
        if algo_key == "signed_graph_norm_laplacian":
            # Kunegis signed normalized Laplacian is symmetric PSD: v^T L_bar v >= 0
            quad = np.einsum("ij,ij->j", probes, cand_csr @ probes)
            if not np.all(np.isfinite(quad)) or float(np.min(quad)) < -1e-9:
                return {"passed": False, "score": 0.3, "reason": f"signed_laplacian_not_psd:{float(np.min(quad)):.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "nnz": int(cand_csr.nnz), "rel_err": round(rel_err, 12), "dense_free": True}

    # --- Sparse Sym/Skew tuple ---
    if algo_key == "sparse_sym_skew_decomp":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2 and sp.issparse(cand_out[0]) and sp.issparse(cand_out[1])):
            return {"passed": False, "score": 0.1, "reason": "expected_sparse_tuple", "kind": "sparse_linalg_graph"}
        S_c, K_c = cand_out[0].tocsr(), cand_out[1].tocsr()
        S_r, K_r = ref_out
        if S_c.shape != S_r.shape or K_c.shape != K_r.shape:
            return {"passed": False, "score": 0.1, "reason": "decomp_shape_mismatch", "kind": "sparse_linalg_graph"}
        if (S_c.nnz > 0 and not np.all(np.isfinite(S_c.data))) or (K_c.nnz > 0 and not np.all(np.isfinite(K_c.data))):
            return {"passed": False, "score": 0.1, "reason": "decomp_nonfinite", "kind": "sparse_linalg_graph"}
        dS = (S_c - S_r).tocsr(); dS.eliminate_zeros()
        dK = (K_c - K_r).tocsr(); dK.eliminate_zeros()
        e1 = float(np.max(np.abs(dS.data))) if dS.nnz else 0.0
        e2 = float(np.max(np.abs(dK.data))) if dK.nnz else 0.0
        if not (math.isfinite(e1) and math.isfinite(e2)) or max(e1, e2) > 1e-7:
            return {"passed": False, "score": 0.2, "reason": f"decomp_mismatch:{max(e1, e2):.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "dense_free": True}

    # --- Sinkhorn-Knopp Doubly-Stochastic Scaling ---
    if algo_key == "sinkhorn_knopp_scaling":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 3 and sp.issparse(cand_out[2])):
            return {"passed": False, "score": 0.1, "reason": "expected_sinkhorn_tuple", "kind": "sparse_linalg_graph"}
        r_c = np.asarray(cand_out[0], dtype=np.float64)
        c_c = np.asarray(cand_out[1], dtype=np.float64)
        P_c = cand_out[2].tocsr()
        if r_c.shape != (n,) or c_c.shape != (n,) or P_c.shape != (n, n):
            return {"passed": False, "score": 0.1, "reason": "bad_sinkhorn_shape", "kind": "sparse_linalg_graph"}
        if not (np.all(np.isfinite(r_c)) and np.all(np.isfinite(c_c))) or (P_c.nnz > 0 and not np.all(np.isfinite(P_c.data))):
            return {"passed": False, "score": 0.1, "reason": "sinkhorn_nonfinite", "kind": "sparse_linalg_graph"}
        if float(r_c.min()) <= 0.0 or float(c_c.min()) <= 0.0:
            return {"passed": False, "score": 0.2, "reason": "sinkhorn_nonpositive_scaling", "kind": "sparse_linalg_graph"}
        gamma = float(extra_kwargs.get("gamma", 2.0))
        M_reg = (A + gamma * sp.eye(n, format="csr", dtype=np.float64)).tocsr()
        P_expected = (sp.diags(r_c, format="csr") @ M_reg @ sp.diags(c_c, format="csr")).tocsr()
        ones = np.ones(n, dtype=np.float64)
        row_err = float(np.max(np.abs(P_c @ ones - 1.0)))
        col_err = float(np.max(np.abs(P_c.T @ ones - 1.0)))
        probes = rng.standard_normal((n, 4))
        struct_err = float(np.linalg.norm(P_c @ probes - P_expected @ probes) / max(np.linalg.norm(P_expected @ probes), 1e-12))
        ref_P = ref_out[2].tocsr()
        ref_err = float(np.linalg.norm(P_c @ probes - ref_P @ probes) / max(np.linalg.norm(ref_P @ probes), 1e-12))
        if not all(math.isfinite(v) for v in (row_err, col_err, struct_err, ref_err)):
            return {"passed": False, "score": 0.1, "reason": "sinkhorn_err_nonfinite", "kind": "sparse_linalg_graph"}
        if max(row_err, col_err) > 1e-6 or struct_err > 1e-6 or ref_err > 1e-5:
            return {"passed": False, "score": 0.25, "reason": f"sinkhorn_err:row={row_err:.3e},col={col_err:.3e},struct={struct_err:.3e},ref={ref_err:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "residual": round(max(row_err, col_err), 12), "dense_free": True}

    # --- Reverse Cuthill-McKee Bandwidth Reduction ---
    if algo_key == "rcm_bandwidth_reorder":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 4 and sp.issparse(cand_out[1])):
            return {"passed": False, "score": 0.1, "reason": "expected_rcm_tuple", "kind": "sparse_linalg_graph"}
        perm_c = np.asarray(cand_out[0])
        P_c = cand_out[1].tocsr()
        try:
            bw_orig_c = int(cand_out[2])
            bw_new_c = int(cand_out[3])
        except Exception:
            return {"passed": False, "score": 0.1, "reason": "rcm_bad_bw_int", "kind": "sparse_linalg_graph"}
        if perm_c.shape != (n,) or P_c.shape != (n, n):
            return {"passed": False, "score": 0.1, "reason": "rcm_shape_mismatch", "kind": "sparse_linalg_graph"}
        if not np.issubdtype(perm_c.dtype, np.integer) or not np.array_equal(np.sort(perm_c), np.arange(n)):
            return {"passed": False, "score": 0.1, "reason": "rcm_invalid_permutation", "kind": "sparse_linalg_graph"}
        if P_c.nnz > 0 and not np.all(np.isfinite(P_c.data)):
            return {"passed": False, "score": 0.1, "reason": "rcm_matrix_nonfinite", "kind": "sparse_linalg_graph"}
        P_exp = A[perm_c][:, perm_c].tocsr()
        diff = (P_c - P_exp).tocsr()
        diff.eliminate_zeros()
        max_diff = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        if not math.isfinite(max_diff) or max_diff > 1e-10:
            return {"passed": False, "score": 0.2, "reason": f"rcm_perm_matrix_mismatch:{max_diff:.3e}", "kind": "sparse_linalg_graph"}
        coo_a = A.tocoo()
        true_bw_orig = int(np.max(np.abs(coo_a.row - coo_a.col))) if coo_a.nnz > 0 else 0
        P_clean = P_c.copy()
        P_clean.eliminate_zeros()
        coo_p = P_clean.tocoo()
        true_bw_new = int(np.max(np.abs(coo_p.row - coo_p.col))) if coo_p.nnz > 0 else 0
        ref_bw_new = int(ref_out[3])
        if bw_orig_c != true_bw_orig or bw_new_c != true_bw_new:
            return {"passed": False, "score": 0.2, "reason": f"rcm_bw_mismatch:got=({bw_orig_c},{bw_new_c}),true=({true_bw_orig},{true_bw_new})", "kind": "sparse_linalg_graph"}
        if bw_new_c > max(int(ref_bw_new * 1.25), ref_bw_new + 4) or bw_new_c >= true_bw_orig // 2:
            return {"passed": False, "score": 0.25, "reason": f"rcm_bw_not_reduced:new={bw_new_c},ref={ref_bw_new},orig={true_bw_orig}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "bw_orig": true_bw_orig, "bw_new": true_bw_new, "dense_free": True}

    # --- Multi-Source Weighted Dijkstra SSSP & Harmonic Centrality ---
    if algo_key == "sparse_sssp_dijkstra":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2):
            return {"passed": False, "score": 0.1, "reason": "expected_sssp_tuple", "kind": "sparse_linalg_graph"}
        dist_c = np.asarray(cand_out[0], dtype=np.float64)
        harm_c = np.asarray(cand_out[1], dtype=np.float64)
        dist_r = np.asarray(ref_out[0], dtype=np.float64)
        harm_r = np.asarray(ref_out[1], dtype=np.float64)
        sources = np.asarray(pos_cand[1], dtype=np.int64)
        if dist_c.shape != dist_r.shape or harm_c.shape != harm_r.shape:
            return {"passed": False, "score": 0.1, "reason": "sssp_shape_mismatch", "kind": "sparse_linalg_graph"}
        if not (np.all(np.isfinite(dist_c)) and np.all(np.isfinite(harm_c))):
            return {"passed": False, "score": 0.1, "reason": "sssp_nonfinite", "kind": "sparse_linalg_graph"}
        if float(dist_c.min()) < -1e-12 or float(np.max(np.abs(dist_c[np.arange(len(sources)), sources]))) > 1e-12:
            return {"passed": False, "score": 0.2, "reason": "sssp_invalid_distances", "kind": "sparse_linalg_graph"}
        coo_e = A.tocoo()
        tri_viol = float(np.max(dist_c[:, coo_e.col] - (dist_c[:, coo_e.row] + coo_e.data[None, :]))) if coo_e.nnz > 0 else 0.0
        err_d = float(np.linalg.norm(dist_c - dist_r) / max(np.linalg.norm(dist_r), 1e-12))
        err_h = float(np.linalg.norm(harm_c - harm_r) / max(np.linalg.norm(harm_r), 1e-12))
        if not all(math.isfinite(v) for v in (tri_viol, err_d, err_h)) or tri_viol > 1e-8 or err_d > 1e-6 or err_h > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"sssp_mismatch:d={err_d:.3e},h={err_h:.3e},tri={tri_viol:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(max(err_d, err_h), 12), "dense_free": True}

    # --- Hutchinson Rademacher Trace & Diagonal Estimator ---
    if algo_key == "hutchinson_trace_rademacher":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2):
            return {"passed": False, "score": 0.1, "reason": "expected_hutchinson_tuple", "kind": "sparse_linalg_graph"}
        tr_c = float(cand_out[0])
        diag_c = np.asarray(cand_out[1], dtype=np.float64)
        tr_r = float(ref_out[0])
        diag_r = np.asarray(ref_out[1], dtype=np.float64)
        if not math.isfinite(tr_c) or diag_c.shape != (n,) or not np.all(np.isfinite(diag_c)):
            return {"passed": False, "score": 0.1, "reason": "hutchinson_shape_or_nan", "kind": "sparse_linalg_graph"}
        sum_err = abs(tr_c - float(np.sum(diag_c))) / max(abs(tr_r), 1.0)
        tr_err = abs(tr_c - tr_r) / max(abs(tr_r), 1e-12)
        diag_err = float(np.linalg.norm(diag_c - diag_r) / max(np.linalg.norm(diag_r), 1e-12))
        if not all(math.isfinite(v) for v in (sum_err, tr_err, diag_err)) or sum_err > 1e-6 or tr_err > 1e-6 or diag_err > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"hutchinson_err:tr={tr_err:.3e},diag={diag_err:.3e},sum={sum_err:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(max(tr_err, diag_err), 12), "dense_free": True}

    # --- Chebyshev Bandpass Graph Filter ---
    if algo_key == "chebyshev_bandpass_filter":
        y_c = np.asarray(cand_out, dtype=np.float64)
        y_r = np.asarray(ref_out, dtype=np.float64)
        if y_c.shape != (n,) or not np.all(np.isfinite(y_c)):
            return {"passed": False, "score": 0.1, "reason": "bandpass_shape_or_nan", "kind": "sparse_linalg_graph"}
        rel_err = float(np.linalg.norm(y_c - y_r) / max(np.linalg.norm(y_r), 1e-12))
        if not math.isfinite(rel_err) or rel_err > 1e-5:
            return {"passed": False, "score": 0.25, "reason": f"bandpass_mismatch:{rel_err:.3e}", "kind": "sparse_linalg_graph"}
        # Verify bandpass strongly attenuates the zero-frequency null mode d^{1/2}
        deg = np.asarray(A.sum(axis=1)).ravel()
        nullv = np.sqrt(np.maximum(deg, 0.0))
        nullv = nullv / max(float(np.linalg.norm(nullv)), 1e-12)
        try:
            with runtime_no_dense_guard(min_dim=200):
                null_out = np.asarray(cand_fn(A.copy(), nullv, **kw_cand), dtype=np.float64)
        except Exception as exc:
            return {"passed": False, "score": 0.1, "reason": f"bandpass_null_probe_err:{exc}", "kind": "sparse_linalg_graph"}
        if null_out.shape != (n,) or not np.all(np.isfinite(null_out)):
            return {"passed": False, "score": 0.1, "reason": "bandpass_null_nonfinite", "kind": "sparse_linalg_graph"}
        null_gain = float(np.linalg.norm(null_out))
        if not math.isfinite(null_gain) or null_gain > 0.02:
            return {"passed": False, "score": 0.25, "reason": f"bandpass_dc_not_attenuated:{null_gain:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(rel_err, 12), "dense_free": True}

    # --- Estrada Matrix-Exponential Communicability Action ---
    if algo_key == "katz_expm_communicability":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2):
            return {"passed": False, "score": 0.1, "reason": "expected_comm_tuple", "kind": "sparse_linalg_graph"}
        z_c = np.asarray(cand_out[0], dtype=np.float64)
        e_c = float(cand_out[1])
        z_r = np.asarray(ref_out[0], dtype=np.float64)
        e_r = float(ref_out[1])
        if z_c.shape != (n,) or not np.all(np.isfinite(z_c)) or not math.isfinite(e_c):
            return {"passed": False, "score": 0.1, "reason": "comm_shape_or_nan", "kind": "sparse_linalg_graph"}
        err_z = float(np.linalg.norm(z_c - z_r) / max(np.linalg.norm(z_r), 1e-12))
        err_e = abs(e_c - e_r) / max(abs(e_r), 1e-12)
        if not (math.isfinite(err_z) and math.isfinite(err_e)) or err_z > 1e-5 or err_e > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"comm_mismatch:z={err_z:.3e},e={err_e:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(max(err_z, err_e), 12), "dense_free": True}

    # --- Reorthogonalized Lanczos Tridiagonalization & Ritz Values ---
    if algo_key == "lanczos_tridiag_ritz":
        from scipy.linalg import eigh_tridiagonal
        if not (isinstance(cand_out, tuple) and len(cand_out) == 3):
            return {"passed": False, "score": 0.1, "reason": "expected_lanczos_tuple", "kind": "sparse_linalg_graph"}
        m = int(extra_kwargs.get("m", 25))
        al_c = np.asarray(cand_out[0], dtype=np.float64)
        be_c = np.asarray(cand_out[1], dtype=np.float64)
        rz_c = np.asarray(cand_out[2], dtype=np.float64)
        al_r = np.asarray(ref_out[0], dtype=np.float64)
        be_r = np.asarray(ref_out[1], dtype=np.float64)
        rz_r = np.asarray(ref_out[2], dtype=np.float64)
        if al_c.shape != (m,) or be_c.shape != (m - 1,) or rz_c.shape != (m,):
            return {"passed": False, "score": 0.1, "reason": "lanczos_shape_mismatch", "kind": "sparse_linalg_graph"}
        if not (np.all(np.isfinite(al_c)) and np.all(np.isfinite(be_c)) and np.all(np.isfinite(rz_c))):
            return {"passed": False, "score": 0.1, "reason": "lanczos_nonfinite", "kind": "sparse_linalg_graph"}
        if float(be_c.min()) < -1e-12:
            return {"passed": False, "score": 0.2, "reason": "lanczos_negative_beta", "kind": "sparse_linalg_graph"}
        rz_from_t = np.sort(np.asarray(eigh_tridiagonal(al_c, be_c, eigvals_only=True), dtype=np.float64))
        err_t = float(np.linalg.norm(rz_c - rz_from_t) / max(np.linalg.norm(rz_from_t), 1e-12))
        err_al = float(np.linalg.norm(al_c - al_r) / max(np.linalg.norm(al_r), 1e-12))
        err_be = float(np.linalg.norm(be_c - be_r) / max(np.linalg.norm(be_r), 1e-12))
        err_rz = float(np.linalg.norm(rz_c - rz_r) / max(np.linalg.norm(rz_r), 1e-12))
        deg = np.asarray(A.sum(axis=1)).ravel()
        L = (sp.diags(deg, format="csr") - A).tocsr()
        q0 = np.asarray(pos_cand[1], dtype=np.float64)
        q0 = q0 / np.linalg.norm(q0)
        rq = float(np.dot(q0, L @ q0))
        if not all(math.isfinite(v) for v in (err_t, err_al, err_be, err_rz, rq)):
            return {"passed": False, "score": 0.1, "reason": "lanczos_err_nonfinite", "kind": "sparse_linalg_graph"}
        if max(err_t, err_al, err_be, err_rz) > 1e-5 or rq < rz_c[0] - 1e-6 or rq > rz_c[-1] + 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"lanczos_err:t={err_t:.3e},a={err_al:.3e},b={err_be:.3e},r={err_rz:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(max(err_t, err_al, err_be, err_rz), 12), "dense_free": True}

    # --- Graph Total-Variation IRLS Denoising ---
    if algo_key == "graph_tv_irls_denoise":
        u_c = np.asarray(cand_out, dtype=np.float64)
        u_r = np.asarray(ref_out, dtype=np.float64)
        y = np.asarray(pos_cand[1], dtype=np.float64)
        if u_c.shape != (n,) or not np.all(np.isfinite(u_c)):
            return {"passed": False, "score": 0.1, "reason": "tv_shape_or_nan", "kind": "sparse_linalg_graph"}
        lam = float(extra_kwargs.get("lam", 0.35))
        eps = float(extra_kwargs.get("eps", 0.01))
        coo = A.tocoo()
        def _tv_energy(vec: np.ndarray) -> float:
            df = vec[coo.row] - vec[coo.col]
            return 0.5 * float(np.dot(vec - y, vec - y)) + 0.5 * lam * float(np.sum(coo.data * np.sqrt(df * df + eps * eps)))
        e_cand = _tv_energy(u_c)
        e_init = _tv_energy(y)
        rel_err = float(np.linalg.norm(u_c - u_r) / max(np.linalg.norm(u_r), 1e-12))
        if not all(math.isfinite(v) for v in (e_cand, e_init, rel_err)) or e_cand >= e_init or rel_err > 1e-5:
            return {"passed": False, "score": 0.25, "reason": f"tv_mismatch:rel={rel_err:.3e},E={e_cand:.4f},E0={e_init:.4f}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(rel_err, 12), "dense_free": True}

    # --- Sparse Clustering Coefficients & Global Transitivity ---
    if algo_key == "sparse_clustering_coeff":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2):
            return {"passed": False, "score": 0.1, "reason": "expected_clustering_tuple", "kind": "sparse_linalg_graph"}
        c_c = np.asarray(cand_out[0], dtype=np.float64)
        t_c = float(cand_out[1])
        c_r = np.asarray(ref_out[0], dtype=np.float64)
        t_r = float(ref_out[1])
        if c_c.shape != (n,) or not np.all(np.isfinite(c_c)) or not math.isfinite(t_c):
            return {"passed": False, "score": 0.1, "reason": "clustering_shape_or_nan", "kind": "sparse_linalg_graph"}
        if float(c_c.min()) < -1e-9 or float(c_c.max()) > 1.0 + 1e-9 or t_c < -1e-9 or t_c > 1.0 + 1e-9:
            return {"passed": False, "score": 0.2, "reason": "clustering_out_of_unit_range", "kind": "sparse_linalg_graph"}
        err_c = float(np.linalg.norm(c_c - c_r) / max(np.linalg.norm(c_r), 1e-12))
        err_t = abs(t_c - t_r) / max(abs(t_r), 1e-12)
        if not (math.isfinite(err_c) and math.isfinite(err_t)) or err_c > 1e-6 or err_t > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"clustering_mismatch:c={err_c:.3e},t={err_t:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(max(err_c, err_t), 12), "dense_free": True}

    # --- 2-Grid AMG V-Cycle Solver ---
    if algo_key == "amg_twogrid_vcycle":
        x_c = np.asarray(cand_out, dtype=np.float64)
        b = np.asarray(pos_cand[2], dtype=np.float64)
        if x_c.shape != b.shape or not np.all(np.isfinite(x_c)):
            return {"passed": False, "score": 0.1, "reason": "bad_amg_shape_or_nan", "kind": "sparse_linalg_graph"}
        res = float(np.linalg.norm(A @ x_c - b) / max(np.linalg.norm(b), 1e-12))
        if not math.isfinite(res) or res > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"amg_residual_high:{res:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "residual": round(res, 12), "dense_free": True}

    # --- Sparse KKT Saddle-Point Schur-Complement Solver ---
    if algo_key == "saddle_point_uzawa":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2):
            return {"passed": False, "score": 0.1, "reason": "expected_saddle_tuple", "kind": "sparse_linalg_graph"}
        B_mat = pos_cand[1]
        f_vec = np.asarray(pos_cand[2], dtype=np.float64)
        g_vec = np.asarray(pos_cand[3], dtype=np.float64)
        u_c = np.asarray(cand_out[0], dtype=np.float64)
        p_c = np.asarray(cand_out[1], dtype=np.float64)
        if u_c.shape != f_vec.shape or p_c.shape != g_vec.shape or not (np.all(np.isfinite(u_c)) and np.all(np.isfinite(p_c))):
            return {"passed": False, "score": 0.1, "reason": "saddle_shape_or_nan", "kind": "sparse_linalg_graph"}
        res_p = float(np.linalg.norm(A @ u_c + B_mat.T @ p_c - f_vec) / max(np.linalg.norm(f_vec), 1e-12))
        res_d = float(np.linalg.norm(B_mat @ u_c - g_vec) / max(np.linalg.norm(g_vec), 1e-12))
        if not (math.isfinite(res_p) and math.isfinite(res_d)) or res_p > 1e-6 or res_d > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"saddle_residual:primal={res_p:.3e},dual={res_d:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "residual": round(max(res_p, res_d), 12), "dense_free": True}

    # --- Matrix-Free Sparse Kronecker Sylvester Solver AX + XB = C ---
    if algo_key == "kronecker_sylvester_cg":
        B_syl = pos_cand[1]
        C_rhs = np.asarray(pos_cand[2], dtype=np.float64)
        X_c = np.asarray(cand_out, dtype=np.float64)
        if X_c.shape != C_rhs.shape or not np.all(np.isfinite(X_c)):
            return {"passed": False, "score": 0.1, "reason": "sylvester_shape_or_nan", "kind": "sparse_linalg_graph"}
        res = float(np.linalg.norm(A @ X_c + (B_syl @ X_c.T).T - C_rhs) / max(np.linalg.norm(C_rhs), 1e-12))
        if not math.isfinite(res) or res > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"sylvester_residual_high:{res:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "residual": round(res, 12), "dense_free": True}

    # --- Linear Solvers: verify exact residual ||Ax - b|| / ||b|| <= 1e-6 ---
    if algo_key in {
        "jacobi_cg",
        "jacobi_bicgstab",
        "scipy_cg_linop",
        "cgnr_normal",
        "spilu_gmres",
        "splu_multi_rhs",
        "damped_jacobi_solve",
        "conjugate_residual",
        "ssor_preconditioned_cg",
        "sparse_lgmres_solve",
    }:
        x_c = np.asarray(cand_out, dtype=np.float64)
        b = np.asarray(pos_cand[1], dtype=np.float64)
        if x_c.shape != b.shape or not np.all(np.isfinite(x_c)):
            return {"passed": False, "score": 0.1, "reason": "bad_solution_shape_or_nan", "kind": "sparse_linalg_graph"}
        res = float(np.linalg.norm(A @ x_c - b) / max(np.linalg.norm(b), 1e-12))
        if not math.isfinite(res) or res > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"residual_too_high:{res:.3e}", "residual": res, "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "residual": round(res, 12), "dense_free": True}

    if algo_key == "scipy_minres":
        x_c = np.asarray(cand_out, dtype=np.float64)
        b = np.asarray(pos_cand[1], dtype=np.float64)
        if x_c.shape != b.shape or not np.all(np.isfinite(x_c)):
            return {"passed": False, "score": 0.1, "reason": "bad_minres_shape_or_nan", "kind": "sparse_linalg_graph"}
        sh = float(extra_kwargs.get("shift", 1.35))
        M = (A - sh * sp.eye(n, format="csr")).tocsr()
        res = float(np.linalg.norm(M @ x_c - b) / max(np.linalg.norm(b), 1e-12))
        if not math.isfinite(res) or res > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"minres_residual_high:{res:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "residual": round(res, 12), "dense_free": True}

    if algo_key == "sparse_ridge_lsqr":
        x_c = np.asarray(cand_out, dtype=np.float64)
        b = np.asarray(pos_cand[1], dtype=np.float64)
        if x_c.shape != b.shape or not np.all(np.isfinite(x_c)):
            return {"passed": False, "score": 0.1, "reason": "bad_ridge_shape_or_nan", "kind": "sparse_linalg_graph"}
        lam = float(extra_kwargs.get("lam", 0.5))
        rhs = A.T @ b
        lhs = A.T @ (A @ x_c) + lam * x_c
        res = float(np.linalg.norm(lhs - rhs) / max(np.linalg.norm(rhs), 1e-12))
        if not math.isfinite(res) or res > 1e-6:
            return {"passed": False, "score": 0.25, "reason": f"ridge_normal_residual:{res:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "residual": round(res, 12), "dense_free": True}

    # --- PageRank / Personalized PageRank ---
    if algo_key in {"pagerank", "personalized_pagerank"}:
        p_c = np.asarray(cand_out, dtype=np.float64)
        p_r = np.asarray(ref_out, dtype=np.float64)
        if p_c.shape != (n,) or not np.all(np.isfinite(p_c)):
            return {"passed": False, "score": 0.1, "reason": "bad_pr_shape_or_nan", "kind": "sparse_linalg_graph"}
        if abs(float(p_c.sum()) - 1.0) > 1e-6 or float(p_c.min()) < -1e-9:
            return {"passed": False, "score": 0.2, "reason": "pr_simplex_violated", "kind": "sparse_linalg_graph"}
        # Exact fixed-point residual check!
        alpha = float(extra_kwargs.get("alpha", 0.85))
        v = np.asarray(pos_cand[1], dtype=np.float64) if algo_key == "personalized_pagerank" else np.full(n, 1.0 / n)
        v = v / v.sum()
        out_deg = np.asarray(A.sum(axis=1)).ravel()
        dang = out_deg == 0.0
        inv_d = np.where(dang, 0.0, 1.0 / np.where(dang, 1.0, out_deg))
        P_T = (sp.diags(inv_d, format="csr") @ A).T.tocsr()
        fp_res = float(np.abs(p_c - (alpha * (P_T @ p_c + float(p_c[dang].sum()) * v) + (1.0 - alpha) * v)).sum())
        l1_err = float(np.abs(p_c - p_r).sum())
        if not (math.isfinite(fp_res) and math.isfinite(l1_err)) or fp_res > 1e-6 or l1_err > 1e-5:
            return {"passed": False, "score": 0.25, "reason": f"pr_fixed_point_err:{fp_res:.3e},l1={l1_err:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "fp_residual": round(fp_res, 12), "dense_free": True}

    # --- Fiedler Eigenpairs (sign-invariant eigenvector check!) ---
    if algo_key in {"fiedler_comb", "fiedler_norm", "dominant_eigenpair"}:
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2):
            return {"passed": False, "score": 0.1, "reason": "expected_eigenpair_tuple", "kind": "sparse_linalg_graph"}
        lam_c, v_c = float(cand_out[0]), np.asarray(cand_out[1], dtype=np.float64)
        lam_r, _ = float(ref_out[0]), np.asarray(ref_out[1], dtype=np.float64)
        if not math.isfinite(lam_c) or v_c.shape != (n,) or not np.all(np.isfinite(v_c)):
            return {"passed": False, "score": 0.1, "reason": "bad_eigvec_or_nan", "kind": "sparse_linalg_graph"}
        if abs(float(np.linalg.norm(v_c)) - 1.0) > 1e-5:
            return {"passed": False, "score": 0.2, "reason": "eigvec_not_unit", "kind": "sparse_linalg_graph"}
        if abs(lam_c - lam_r) > 1e-5 * max(1.0, abs(lam_r)):
            return {"passed": False, "score": 0.2, "reason": f"eigval_mismatch:{lam_c:.6f}!={lam_r:.6f}", "kind": "sparse_linalg_graph"}
        deg = np.asarray(A.sum(axis=1)).ravel()
        if algo_key == "fiedler_comb":
            op = (sp.diags(deg, format="csr") - A).tocsr()
            null_dot = abs(float(v_c.sum()) / math.sqrt(n))
        elif algo_key == "fiedler_norm":
            D = sp.diags(1.0 / np.sqrt(deg), format="csr")
            op = (sp.eye(n, format="csr") - D @ A @ D).tocsr()
            nv = np.sqrt(deg); nv /= np.linalg.norm(nv)
            null_dot = abs(float(np.dot(v_c, nv)))
        else:
            op = A
            null_dot = 0.0
        eig_res = float(np.linalg.norm(op @ v_c - lam_c * v_c))
        if not (math.isfinite(eig_res) and math.isfinite(null_dot)) or eig_res > 1e-5 or null_dot > 1e-5:
            return {"passed": False, "score": 0.3, "reason": f"eig_res={eig_res:.3e},null_dot={null_dot:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "eig_residual": round(eig_res, 12), "dense_free": True}

    # --- Spectral Embedding k=3 (subspace + eigenvalue + orthonormality check!) ---
    if algo_key == "spectral_embed_k3":
        if not (isinstance(cand_out, tuple) and len(cand_out) == 2):
            return {"passed": False, "score": 0.1, "reason": "expected_spectral_tuple", "kind": "sparse_linalg_graph"}
        w_c, V_c = np.asarray(cand_out[0], dtype=np.float64), np.asarray(cand_out[1], dtype=np.float64)
        w_r, _ = np.asarray(ref_out[0], dtype=np.float64), np.asarray(ref_out[1], dtype=np.float64)
        k = w_r.shape[0]
        if w_c.shape != (k,) or V_c.shape != (n, k) or not (np.all(np.isfinite(w_c)) and np.all(np.isfinite(V_c))):
            return {"passed": False, "score": 0.1, "reason": "bad_spectral_shape_or_nan", "kind": "sparse_linalg_graph"}
        if not np.allclose(np.sort(w_c), np.sort(w_r), atol=1e-5, rtol=1e-5):
            return {"passed": False, "score": 0.2, "reason": "spectral_eigvals_mismatch", "kind": "sparse_linalg_graph"}
        ortho_err = float(np.linalg.norm(V_c.T @ V_c - np.eye(k)))
        deg = np.asarray(A.sum(axis=1)).ravel()
        D = sp.diags(1.0 / np.sqrt(deg), format="csr")
        L_sym = (sp.eye(n, format="csr") - D @ A @ D).tocsr()
        res_err = float(np.linalg.norm(L_sym @ V_c - V_c * w_c[None, :]))
        if not (math.isfinite(ortho_err) and math.isfinite(res_err)) or ortho_err > 1e-5 or res_err > 1e-5:
            return {"passed": False, "score": 0.3, "reason": f"spectral_ortho={ortho_err:.3e},res={res_err:.3e}", "kind": "sparse_linalg_graph"}
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "eig_residual": round(res_err, 12), "dense_free": True}

    # --- Tuples of arrays/scalars (HITS, col_var, norms, dirichlet) ---
    if isinstance(ref_out, tuple):
        if not (isinstance(cand_out, tuple) and len(cand_out) == len(ref_out)):
            return {"passed": False, "score": 0.1, "reason": "tuple_len_mismatch", "kind": "sparse_linalg_graph"}
        max_rel = 0.0
        for rc, rr in zip(cand_out, ref_out):
            ac = np.asarray(rc, dtype=np.float64)
            ar = np.asarray(rr, dtype=np.float64)
            if ac.shape != ar.shape or not np.all(np.isfinite(ac)):
                return {"passed": False, "score": 0.1, "reason": "tuple_elem_shape_or_nan", "kind": "sparse_linalg_graph"}
            err = float(np.linalg.norm(ac - ar) / max(np.linalg.norm(ar), 1e-12))
            if not math.isfinite(err) or err > 1e-5:
                return {"passed": False, "score": 0.25, "reason": f"tuple_val_mismatch:{err:.3e}", "kind": "sparse_linalg_graph"}
            max_rel = max(max_rel, err)
        return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(max_rel, 12), "dense_free": True}

    # --- Dense vector/matrix/scalar output (Heat, Chebyshev, SpMM, Katz, SVDs, Ncut, etc.) ---
    ac = np.asarray(cand_out, dtype=np.float64)
    ar = np.asarray(ref_out, dtype=np.float64)
    if ac.shape != ar.shape or not np.all(np.isfinite(ac)):
        return {"passed": False, "score": 0.1, "reason": f"output_shape_or_nan:{ac.shape}!={ar.shape}", "kind": "sparse_linalg_graph"}
    rel_err = float(np.linalg.norm(ac - ar) / max(np.linalg.norm(ar), 1e-12))
    if not math.isfinite(rel_err) or rel_err > 1e-5:
        return {"passed": False, "score": 0.25, "reason": f"value_mismatch:rel_err={rel_err:.3e}", "rel_err": rel_err, "kind": "sparse_linalg_graph"}
    return {"passed": True, "score": 1.0, "reason": "ok", "kind": "sparse_linalg_graph", "n": n, "rel_err": round(rel_err, 12), "dense_free": True}


# ---------------------------------------------------------------------------
# Row Builder
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TRACK2 = (
    "You are an expert sparse linear algebra, numerical PDE, and spectral graph theory engineer. "
    "Implement algorithms purely using `scipy.sparse` (CSR/CSC/DIA), `scipy.sparse.linalg` "
    "(`LinearOperator`, `cg`, `bicgstab`, `minres`, `gmres`, `lsqr`, `spsolve`, `splu`, `spilu`, "
    "`eigsh`, `svds`, `expm_multiply`), and 1D/thin `numpy` vectors. NEVER convert a large sparse "
    "matrix to dense (`.toarray()`, `.todense()`, `.A`, `np.linalg.solve`, `np.linalg.eigh`). "
    "Output a single clean ```python``` block."
)


def build_track2_rows(split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    subset = [t for t in TRACK2_CATALOG if t["split"] == split]
    for idx, t in enumerate(subset, start=1):
        excerpt, source_sha = olib.extract_oss_excerpt(t["oss_repo"], t["oss_file"], t["oss_symbol"], max_lines=22)
        commit_sha = olib.get_repo_commit(t["oss_repo"])
        A = build_graph_from_spec(t["graph_spec"])
        n, nnz = int(A.shape[0]), int(A.nnz)
        density = nnz / float(n * n)

        user_prompt = (
            f"## {t['title']}\n\n"
            f"**Real OSS Source Context**: `{t['oss_repo']}` (`{t['oss_file']}`, commit `{commit_sha}`)\n"
            f"```python\n{excerpt}\n```\n\n"
            f"### Sparse Graph / Matrix Instance\n"
            f"- Source spec: `{t['graph_spec']}` (`N = {n}`, `nnz = {nnz}`, density `{density:.4%}`)\n"
            f"- Function to implement: `{t['fn_name']}`\n"
            f"- Extra parameters (defaults): `{t['extra_kwargs']}`\n\n"
            f"### Specification\n{t['spec_desc']}\n\n"
            f"**Strict Verification Constraints**:\n"
            f"- **Zero dense `O(N^2)` conversion** on `N >= 400` sparse inputs (both AST and runtime guards reject `.toarray()`, `.todense()`, `.A`, `np.linalg.solve`, `np.linalg.eigh`, `scipy.linalg.expm`).\n"
            f"- Must satisfy exact numerical residuals (`<= 1e-6`), symmetry/orthogonality/simplex/sparsity invariants, and exact agreement with the reference operator."
        )

        thinking = (
            f"Task: Implement `{t['fn_name']}` ({t['title']}) grounded in `{t['oss_repo']}` (`{t['oss_file']}`) "
            f"for a real sparse graph/matrix of size `N = {n}`, `nnz = {nnz}` (density `{density:.4%}`).\n"
            f"1. Memory & complexity constraint: converting `N = {n}` to a dense `N x N` array is strictly forbidden. "
            f"All matrix operations must stay in `O(nnz)` CSR/CSC storage or matrix-free `LinearOperator` products.\n"
            f"2. Algorithmic derivation: {t['thinking_points']}\n"
            f"3. Invariant verification: ensure zero-degree/dangling-node safety, preserve CSR sparsity where applicable, "
            f"and tighten iterative tolerances (`tol <= 1e-9`) so residuals easily beat `1e-6`."
        )

        row_id = f"wave28d-{split}-t2-{idx:03d}-{t['task_id']}"
        row = {
            "id": row_id,
            "schema": "wave28d-tensor-sparse-symbolic/v1",
            "split": split,
            "track": "sparse-linalg-graph",
            "language": "python",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_TRACK2},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": f"```python\n{t['gold_code']}\n```"},
                    ],
                },
            ],
            "verifier": {
                "kind": "sparse_linalg_graph",
                "fn_name": t["fn_name"],
                "algo_key": t["algo_key"],
                "graph_spec": t["graph_spec"],
                "extra_kwargs": t["extra_kwargs"],
                "seed": 20000 + (0 if split == "train" else 5000) + idx * 37,
                "gold_code": t["gold_code"],
            },
            "metadata": {
                "oss_repo": t["oss_repo"],
                "oss_file": t["oss_file"],
                "oss_commit": commit_sha,
                "oss_license": olib.REPO_LICENSES[t["oss_repo"]],
                "module_name": t["task_id"],
                "algo_key": t["algo_key"],
                "graph_n": n,
                "graph_nnz": nnz,
                "source_sha": source_sha,
                "neg_dense_code": t["neg_dense_code"],
                "neg_buggy_code": t["neg_buggy_code"],
            },
        }
        rows.append(row)
    return rows


if __name__ == "__main__":
    olib.set_lean_thread_env()
    for sp_name in ("train", "eval"):
        rows = build_track2_rows(sp_name)
        gold_ok = dense_rej = bug_rej = 0
        fails = []
        for r in rows:
            g = verify_track2_prediction(r)
            nd = verify_track2_prediction(r, f"```python\n{r['metadata']['neg_dense_code']}\n```")
            nb = verify_track2_prediction(r, f"```python\n{r['metadata']['neg_buggy_code']}\n```")
            if g["passed"]:
                gold_ok += 1
            else:
                fails.append((r["id"], "GOLD_FAIL", g))
            if not nd["passed"]:
                dense_rej += 1
            else:
                fails.append((r["id"], "DENSE_NOT_REJ", nd))
            if not nb["passed"]:
                bug_rej += 1
            else:
                fails.append((r["id"], "BUG_NOT_REJ", nb))
        print(f"[Track 2 {sp_name}] total={len(rows)} gold={gold_ok}/{len(rows)} dense_rej={dense_rej}/{len(rows)} bug_rej={bug_rej}/{len(rows)}")
        for f in fails[:10]:
            print("  FAIL:", f)
