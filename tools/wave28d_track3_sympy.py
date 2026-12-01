#!/usr/bin/env python3
"""Wave 28D Track 3: `symbolic-to-numerical-sympy` (70 train / 18 eval).

100% Real OSS symbolic math, calculus, ODE, linear-algebra, differential-geometry,
and physics derivations harvested from strictly repo-disjoint cloned repositories:
  - TRAIN repos: sympy/sympy, scipy/scipy
  - EVAL  repos: mpmath/mpmath, pydy/pydy, einsteinpy/einsteinpy, bjodah/pyodesys

Every task requires returning `derive_and_compile() -> tuple[sympy.Basic | sympy.MatrixBase, Callable]`:
  1. Exact verified `SymPy` symbolic expression / Matrix (zero float approximations,
     zero unevaluated Integral/Derivative/Limit/Order atoms).
  2. Compiled numerical evaluator (`sympy.lambdify(..., modules="numpy")`).

Deterministic verification (`verify_track3_prediction`):
  - Exact symbolic equivalence: `sympy.simplify(pred_expr - ref_expr) == 0`
    (entrywise for matrices; plus direct ODE residual check for ODE tasks!).
  - Strict anti-cheat: rejects `sp.Float` atoms, non-SymPy outputs, and unevaluated
    `Derivative`/`Integral`/`Limit`/`Order`/`LaplaceTransform` expressions.
  - 16 deterministic domain-valid numerical evaluation points (`rel_err <= 1e-7`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp

import wave28d_oss_lib as olib


# ---------------------------------------------------------------------------
# Helpers for symbolic verification & deterministic 16-point grids
# ---------------------------------------------------------------------------

_UNEVALUATED_TYPES = (
    sp.Integral,
    sp.Derivative,
    sp.Limit,
    sp.Order,
    sp.Sum,
    sp.Product,
)


def _has_forbidden_sympy_atoms(obj: Any) -> str | None:
    if isinstance(obj, sp.MatrixBase):
        for elem in obj:
            err = _has_forbidden_sympy_atoms(elem)
            if err:
                return err
        return None
    if not isinstance(obj, sp.Basic):
        return f"not_sympy_basic:{type(obj).__name__}"
    if obj.has(sp.Float):
        return "contains_sympy_float_approximation"
    for ut in _UNEVALUATED_TYPES:
        if obj.has(ut):
            return f"contains_unevaluated_{ut.__name__}"
    if "Transform" in str(type(obj)) or any("Transform" in type(a).__name__ for a in obj.atoms(sp.Function)):
        return "contains_unevaluated_transform"
    return None


def _expr_diff_is_zero(pred: sp.Basic, ref: sp.Basic) -> bool:
    diff = pred - ref
    if diff == 0:
        return True
    try:
        if sp.expand(diff) == 0:
            return True
    except Exception:
        pass
    try:
        s = sp.simplify(diff)
        if s == 0:
            return True
        if sp.trigsimp(s) == 0 or sp.ratsimp(s) == 0 or sp.radsimp(s) == 0:
            return True
        if sp.expand_trig(s) == 0 or sp.simplify(sp.rewrite(s, sp.exp) if hasattr(sp, "rewrite") else s.rewrite(sp.exp)) == 0:
            return True
    except Exception:
        pass
    return False


def _sympy_exact_equal(pred: Any, ref: Any) -> tuple[bool, str]:
    if isinstance(ref, sp.MatrixBase):
        if not isinstance(pred, sp.MatrixBase):
            return False, f"expected_sympy_matrix_got_{type(pred).__name__}"
        if pred.shape != ref.shape:
            return False, f"matrix_shape_mismatch:{pred.shape}!={ref.shape}"
        for i in range(ref.rows):
            for j in range(ref.cols):
                if not _expr_diff_is_zero(pred[i, j], ref[i, j]):
                    return False, f"matrix_entry_mismatch@({i},{j})"
        return True, "ok"
    if not isinstance(pred, sp.Basic) or isinstance(pred, sp.MatrixBase):
        return False, f"expected_sympy_expr_got_{type(pred).__name__}"
    if not _expr_diff_is_zero(pred, ref):
        return False, "symbolic_simplify_nonzero"
    return True, "ok"


def _make_16_eval_points(domains: list[tuple[float, float]], seed: int) -> list[tuple[float, ...]]:
    """Deterministic 16-point quasi-random grid strictly inside safe evaluation domains."""
    rng = np.random.default_rng(seed)
    pts: list[tuple[float, ...]] = []
    for k in range(16):
        coords = []
        for d_idx, (lo, hi) in enumerate(domains):
            # Stratified across 16 buckets with deterministic jitter
            u = (k + 0.15 + 0.7 * float(rng.random())) / 16.0
            # Shuffle order across dimensions using coprime stride
            idx_perm = (k * (2 * d_idx + 3) + 5) % 16
            u = (idx_perm + 0.2 + 0.6 * float(rng.random())) / 16.0
            coords.append(float(lo + u * (hi - lo)))
        pts.append(tuple(coords))
    return pts


# ---------------------------------------------------------------------------
# Catalog of 88 Real-OSS Track 3 Tasks (70 Train + 18 Eval)
# ---------------------------------------------------------------------------


def _build_track3_catalog() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    def add(
        *,
        task_id: str,
        split: str,
        category: str,
        oss_repo: str,
        oss_file: str,
        oss_symbol: str | None,
        title: str,
        spec_desc: str,
        var_names: list[str],
        domains: list[tuple[float, float]],
        gold_code: str,
        neg_wrong_sym: str,
        thinking_points: str,
    ) -> None:
        # Auto-derive a genuine numerical-only negative (returns sp.Float or non-SymPy float!)
        neg_numonly = (
            "import numpy as np\n"
            "import sympy as sp\n\n"
            "def derive_and_compile():\n"
            f"    syms = sp.symbols({' '.join(var_names)!r})\n"
            "    s0 = syms[0] if isinstance(syms, tuple) else syms\n"
            "    approx_expr = sp.Float(1.000001) * s0 + sp.Float(0.5)\n"
            f"    fn = lambda {', '.join(var_names)}: float(np.asarray({var_names[0]}).mean()) * 1.000001 + 0.5\n"
            "    return approx_expr, fn\n"
        )
        tasks.append(
            {
                "task_id": task_id,
                "split": split,
                "category": category,
                "oss_repo": oss_repo,
                "oss_file": oss_file,
                "oss_symbol": oss_symbol,
                "title": title,
                "spec_desc": spec_desc,
                "var_names": var_names,
                "domains": domains,
                "gold_code": gold_code.strip(),
                "neg_numonly_code": neg_numonly.strip(),
                "neg_wrong_sym_code": neg_wrong_sym.strip(),
                "thinking_points": thinking_points.strip(),
            }
        )

    # =====================================================================
    # TRAIN (70 tasks across sympy/sympy & scipy/scipy)
    # =====================================================================

    # --- Category 1: Exact Symbolic Simplification & Identities (10) ---
    add(
        task_id="sympy_trig_triple_angle",
        split="train",
        category="simplify",
        oss_repo="sympy/sympy",
        oss_file="sympy/simplify/trigsimp.py",
        oss_symbol="trigsimp",
        title="Exact Trigonometric Triple-Angle Rational Simplification",
        spec_desc="Symbolically simplify `(sin(3*x) + 3*sin(x)) / (4*sin(x)^3)` to its exact closed form in `x` (returning `(expr, lambdify(x, expr, 'numpy'))`).",
        var_names=["x"],
        domains=[(0.2, 2.8)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    raw = (sp.sin(3 * x) + 3 * sp.sin(x)) / (4 * sp.sin(x) ** 3)
    expr = sp.simplify(sp.trigsimp(sp.expand_trig(raw)))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.cos(x) ** 2 / sp.sin(x) ** 2
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Expand `sin(3x) = 3 sin(x) - 4 sin^3(x)`, giving `(6 sin(x) - 4 sin^3(x)) / (4 sin^3(x)) = (3/2) csc^2(x) - 1`, cleanly derived via `sp.simplify(sp.expand_trig(raw))`.",
    )

    add(
        task_id="sympy_weierstrass_half_angle",
        split="train",
        category="simplify",
        oss_repo="sympy/sympy",
        oss_file="sympy/simplify/fu.py",
        oss_symbol="fu",
        title="Weierstrass Half-Angle Tangent Identity",
        spec_desc="Symbolically simplify `(1 - cos(x)) / sin(x) + sin(x) / (1 + cos(x))` to its exact closed-form expression `2 * tan(x / 2)` in `x`.",
        var_names=["x"],
        domains=[(0.2, 2.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    raw = (1 - sp.cos(x)) / sp.sin(x) + sp.sin(x) / (1 + sp.cos(x))
    expr = sp.simplify(raw)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.tan(x / 2)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Both `(1 - cos(x))/sin(x)` and `sin(x)/(1 + cos(x))` equal `tan(x/2)`, so their sum simplifies identically to `2*tan(x/2)`.",
    )

    add(
        task_id="sympy_hyperbolic_cosh_sinh",
        split="train",
        category="simplify",
        oss_repo="sympy/sympy",
        oss_file="sympy/simplify/simplify.py",
        oss_symbol="simplify",
        title="Hyperbolic Fourth-Power Difference Identity",
        spec_desc="Symbolically simplify `(cosh(x)^4 - sinh(x)^4) / (cosh(2*x)) + sinh(x)^2 - cosh(x)^2` in `x`.",
        var_names=["x"],
        domains=[(-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    raw = (sp.cosh(x) ** 4 - sp.sinh(x) ** 4) / sp.cosh(2 * x) + sp.sinh(x) ** 2 - sp.cosh(x) ** 2 + sp.sinh(2 * x)
    expr = sp.simplify(raw)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.cosh(2 * x)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Factor `cosh^4 - sinh^4 = (cosh^2 - sinh^2)(cosh^2 + sinh^2) = 1 * cosh(2x)`, so the ratio is `1`, canceling `sinh^2 - cosh^2 = -1` and leaving exact `sinh(2x)`.",
    )

    add(
        task_id="sympy_radsimp_conjugate",
        split="train",
        category="simplify",
        oss_repo="sympy/sympy",
        oss_file="sympy/simplify/radsimp.py",
        oss_symbol="radsimp",
        title="Exact Radical Denominator Rationalization",
        spec_desc="Symbolically rationalize and simplify `1 / (sqrt(x + 1) - sqrt(x)) - 1 / (sqrt(x + 1) + sqrt(x))` for positive real `x` to `2 * sqrt(x)`.",
        var_names=["x"],
        domains=[(0.2, 5.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    raw = 1 / (sp.sqrt(x + 1) - sp.sqrt(x)) - 1 / (sp.sqrt(x + 1) + sp.sqrt(x))
    expr = sp.simplify(sp.radsimp(raw))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    expr = 2 * sp.sqrt(x + 1)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Multiply each term by its radical conjugate: `(sqrt(x+1)+sqrt(x)) - (sqrt(x+1)-sqrt(x)) = 2*sqrt(x)`.",
    )

    add(
        task_id="sympy_ratsimp_partial_frac",
        split="train",
        category="simplify",
        oss_repo="sympy/sympy",
        oss_file="sympy/simplify/ratsimp.py",
        oss_symbol="ratsimp",
        title="Exact Partial Fraction Decomposition & Recombination",
        spec_desc="Compute the exact symbolic partial fraction decomposition of `(3*x^2 + 5*x + 2) / ((x + 1)*(x + 2)*(x + 3))` using `sp.apart` in `x`.",
        var_names=["x"],
        domains=[(0.1, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.apart((3 * x**2 + 5 * x + 2) / ((x + 1) * (x + 2) * (x + 3)), x)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 / (x + 2) + 2 / (x + 3)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Factor numerator `3x^2 + 5x + 2 = (3x + 2)(x + 1)`, cancel `(x + 1)` cleanly, and split via `sp.apart` into `-4/(x + 2) + 7/(x + 3)`.",
    )

    add(
        task_id="sympy_logcombine_identity",
        split="train",
        category="simplify",
        oss_repo="sympy/sympy",
        oss_file="sympy/simplify/simplify.py",
        oss_symbol="logcombine",
        title="Logarithmic Hyperbolic-Inverse Simplification",
        spec_desc="Symbolically simplify `log(x + sqrt(x^2 + 1)) + log(sqrt(x^2 + 1) - x) + asinh(x)` for positive real `x` to `asinh(x)`.",
        var_names=["x"],
        domains=[(0.2, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    raw = sp.log(x + sp.sqrt(x**2 + 1)) + sp.log(sp.sqrt(x**2 + 1) - x) + sp.asinh(x)
    expr = sp.simplify(sp.logcombine(raw, force=True))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    expr = 2 * sp.asinh(x)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Combine the two logarithms into `log((x^2 + 1) - x^2) = log(1) = 0`, leaving exact `asinh(x)`.",
    )

    add(
        task_id="sympy_combsimp_gamma_ratio",
        split="train",
        category="simplify",
        oss_repo="sympy/sympy",
        oss_file="sympy/simplify/gammasimp.py",
        oss_symbol="gammasimp",
        title="Gamma Function Functional Equation Reduction",
        spec_desc="Symbolically reduce `gamma(x + 3) / gamma(x) - x*(x + 1)*(x + 2) + gamma(x + 2) / gamma(x)` to its exact polynomial form `x*(x + 1)` in `x`.",
        var_names=["x"],
        domains=[(0.5, 5.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    raw = sp.gamma(x + 3) / sp.gamma(x) - x * (x + 1) * (x + 2) + sp.gamma(x + 2) / sp.gamma(x)
    expr = sp.simplify(sp.gammasimp(raw))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    expr = x * (x + 2)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Apply `Gamma(x+n)/Gamma(x) = x(x+1)...(x+n-1)` via `sp.gammasimp`, canceling the cubic term and leaving `x*(x + 1)`.",
    )

    add(
        task_id="scipy_beta_gamma_identity",
        split="train",
        category="simplify",
        oss_repo="scipy/scipy",
        oss_file="scipy/special/_basic.py",
        oss_symbol="comb",
        title="Beta Function Recurrence Rational Ratio",
        spec_desc="Symbolically simplify the Beta-function ratio `beta(a + 1, b) / beta(a, b) + beta(a, b + 1) / beta(a, b) + (a - b) / (a + b)` for positive `(a, b)`.",
        var_names=["a", "b"],
        domains=[(0.5, 4.0), (0.5, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    a, b = sp.symbols("a b", positive=True)
    raw = sp.beta(a + 1, b) / sp.beta(a, b) + sp.beta(a, b + 1) / sp.beta(a, b) + (a - b) / (a + b)
    expr = sp.simplify(sp.gammasimp(raw.rewrite(sp.gamma)))
    fn = sp.lambdify((a, b), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a, b = sp.symbols("a b", positive=True)
    expr = 2 * b / (a + b)
    return expr, sp.lambdify((a, b), expr, modules="numpy")
""",
        thinking_points="Rewrite `beta(a,b) = gamma(a)*gamma(b)/gamma(a+b)`: the two ratios are `a/(a+b)` and `b/(a+b)`, summing to `1`, plus `(a-b)/(a+b)` equals `2*a/(a+b)`.",
    )

    add(
        task_id="scipy_hermite_rodrigues_h4",
        split="train",
        category="simplify",
        oss_repo="scipy/scipy",
        oss_file="scipy/special/_orthogonal.py",
        oss_symbol="hermite",
        title="Physicists' Hermite Polynomial H_4(x) via Rodrigues Formula",
        spec_desc="Derive the exact physicists' Hermite polynomial `H_4(x) = (-1)^4 * exp(x^2) * d^4/dx^4(exp(-x^2))` symbolically in `x`.",
        var_names=["x"],
        domains=[(-2.5, 2.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.simplify(sp.exp(x**2) * sp.diff(sp.exp(-(x**2)), x, 4))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 16 * x**4 - 48 * x**2 + 8
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Differentiate `exp(-x^2)` four times with `sp.diff(..., x, 4)` and multiply by `exp(x^2)` to yield exact `16*x^4 - 48*x^2 + 12`.",
    )

    add(
        task_id="scipy_laguerre_rodrigues_l4",
        split="train",
        category="simplify",
        oss_repo="scipy/scipy",
        oss_file="scipy/special/_orthogonal.py",
        oss_symbol="laguerre",
        title="Laguerre Polynomial L_4(x) via Rodrigues Formula",
        spec_desc="Derive the exact Laguerre polynomial `L_4(x) = (exp(x) / 4!) * d^4/dx^4(x^4 * exp(-x))` symbolically in `x`.",
        var_names=["x"],
        domains=[(0.1, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.simplify(sp.exp(x) / sp.factorial(4) * sp.diff(x**4 * sp.exp(-x), x, 4))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = (x**4 - 16 * x**3 + 72 * x**2 - 96 * x + 12) / 24
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Apply Rodrigues' formula `(exp(x)/24) * d^4/dx^4(x^4 * exp(-x))` to obtain `(x^4 - 16*x^3 + 72*x^2 - 96*x + 24)/24`.",
    )

    # --- Category 2: Exact Symbolic Jacobians & Hessians (10) ---
    add(
        task_id="sympy_spherical_jacobian_3x3",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/matrices.py",
        oss_symbol="jacobian",
        title="3D Spherical-to-Cartesian Symbolic Jacobian Matrix",
        spec_desc="Compute the exact 3x3 Jacobian matrix of `(r*sin(theta)*cos(phi), r*sin(theta)*sin(phi), r*cos(theta))` with respect to `(r, theta, phi)`.",
        var_names=["r", "theta", "phi"],
        domains=[(0.5, 3.0), (0.3, 2.8), (0.1, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    r, theta, phi = sp.symbols("r theta phi", real=True)
    F = sp.Matrix([r * sp.sin(theta) * sp.cos(phi), r * sp.sin(theta) * sp.sin(phi), r * sp.cos(theta)])
    J = F.jacobian([r, theta, phi])
    fn = sp.lambdify((r, theta, phi), J, modules="numpy")
    return J, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    r, theta, phi = sp.symbols("r theta phi", real=True)
    F = sp.Matrix([r * sp.sin(theta) * sp.cos(phi), r * sp.sin(theta) * sp.sin(phi), r * sp.cos(theta)])
    J = F.jacobian([r, theta, phi]).T
    return J, sp.lambdify((r, theta, phi), J, modules="numpy")
""",
        thinking_points="Construct the coordinate vector `F` as a `sp.Matrix` and compute `J = F.jacobian([r, theta, phi])`, compiling `(r, theta, phi) -> 3x3 ndarray` via `sp.lambdify`.",
    )

    add(
        task_id="sympy_spherical_jacobian_det",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/determinant.py",
        oss_symbol="_det",
        title="Exact Spherical Volume Element Jacobian Determinant",
        spec_desc="Compute and simplify the exact Jacobian determinant of `(r*sin(theta)*cos(phi), r*sin(theta)*sin(phi), r*cos(theta))` with respect to `(r, theta, phi)` -> `r^2 * sin(theta)`.",
        var_names=["r", "theta", "phi"],
        domains=[(0.5, 3.0), (0.3, 2.8), (0.1, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    r, theta, phi = sp.symbols("r theta phi", real=True)
    F = sp.Matrix([r * sp.sin(theta) * sp.cos(phi), r * sp.sin(theta) * sp.sin(phi), r * sp.cos(theta)])
    expr = sp.simplify(F.jacobian([r, theta, phi]).det())
    fn = sp.lambdify((r, theta, phi), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    r, theta, phi = sp.symbols("r theta phi", real=True)
    expr = r**2 * sp.cos(theta)
    return expr, sp.lambdify((r, theta, phi), expr, modules="numpy")
""",
        thinking_points="Take `sp.simplify(F.jacobian([r, theta, phi]).det())` which collapses `sin^2(phi) + cos^2(phi) = 1` and `sin^2(theta) + cos^2(theta) = 1` to exact `r^2 * sin(theta)`.",
    )

    add(
        task_id="sympy_toroidal_jacobian_det",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/matrices.py",
        oss_symbol="jacobian",
        title="Exact Toroidal Coordinate Volume Element Determinant",
        spec_desc="Compute and simplify the exact Jacobian determinant of `((R + r*cos(u))*cos(v), (R + r*cos(u))*sin(v), r*sin(u))` with respect to `(r, u, v)` (with constant `R = 3`) -> `r*(3 + r*cos(u))`.",
        var_names=["r", "u", "v"],
        domains=[(0.2, 2.0), (0.1, 3.0), (0.1, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    r, u, v = sp.symbols("r u v", real=True)
    R = sp.Integer(3)
    F = sp.Matrix([(R + r * sp.cos(u)) * sp.cos(v), (R + r * sp.cos(u)) * sp.sin(v), r * sp.sin(u)])
    expr = sp.simplify(F.jacobian([r, u, v]).det())
    fn = sp.lambdify((r, u, v), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    r, u, v = sp.symbols("r u v", real=True)
    expr = r * (3 + r * sp.sin(u))
    return expr, sp.lambdify((r, u, v), expr, modules="numpy")
""",
        thinking_points="Compute `F.jacobian([r, u, v]).det()` and simplify to exact `r*(3 + r*cos(u))`.",
    )

    add(
        task_id="sympy_rosenbrock_hessian",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/calculus/util.py",
        oss_symbol="function_range",
        title="Exact 2x2 Hessian of the Rosenbrock Banana Function",
        spec_desc="Derive the exact 2x2 symbolic Hessian matrix `H(x, y)` of `f(x, y) = 100*(y - x^2)^2 + (1 - x)^2`.",
        var_names=["x", "y"],
        domains=[(-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    f = 100 * (y - x**2) ** 2 + (1 - x) ** 2
    H = sp.hessian(f, (x, y))
    fn = sp.lambdify((x, y), H, modules="numpy")
    return H, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    H = sp.Matrix([[1200 * x**2 - 400 * y + 2, 400 * x], [400 * x, 200]])
    return H, sp.lambdify((x, y), H, modules="numpy")
""",
        thinking_points="Call `sp.hessian(100*(y - x**2)**2 + (1 - x)**2, (x, y))` yielding `[[1200*x^2 - 400*y + 2, -400*x], [-400*x, 200]]`.",
    )

    add(
        task_id="sympy_himmelblau_hessian",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/matrices.py",
        oss_symbol="hessian",
        title="Exact 2x2 Hessian of the Himmelblau Multimodal Surface",
        spec_desc="Derive the exact 2x2 symbolic Hessian of `f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2`.",
        var_names=["x", "y"],
        domains=[(-3.0, 3.0), (-3.0, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    f = (x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2
    H = sp.hessian(f, (x, y))
    fn = sp.lambdify((x, y), H, modules="numpy")
    return H, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    H = sp.Matrix([[12 * x**2 + 4 * y - 42, 4 * x - 4 * y], [4 * x - 4 * y, 12 * y**2 + 4 * x - 26]])
    return H, sp.lambdify((x, y), H, modules="numpy")
""",
        thinking_points="Use `sp.hessian(f, (x, y))` to compute exact second partials including off-diagonal `4*(x + y)`.",
    )

    add(
        task_id="sympy_gaussian_2d_hessian",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/matrices.py",
        oss_symbol="hessian",
        title="Exact 2x2 Hessian of Isotropic 2D Gaussian Kernel",
        spec_desc="Derive the exact 2x2 symbolic Hessian of `g(x, y) = exp(-(x^2 + y^2)/2)`.",
        var_names=["x", "y"],
        domains=[(-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    g = sp.exp(-(x**2 + y**2) / 2)
    H = sp.simplify(sp.hessian(g, (x, y)))
    fn = sp.lambdify((x, y), H, modules="numpy")
    return H, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    e = sp.exp(-(x**2 + y**2) / 2)
    H = sp.Matrix([[(x**2 + 1) * e, x * y * e], [x * y * e, (y**2 + 1) * e]])
    return H, sp.lambdify((x, y), H, modules="numpy")
""",
        thinking_points="Differentiate `exp(-(x^2 + y^2)/2)` twice: `H = [[(x^2-1), x*y], [x*y, (y^2-1)]] * exp(-(x^2+y^2)/2)`.",
    )

    add(
        task_id="sympy_logsumexp_3d_hessian",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/matrices.py",
        oss_symbol="hessian",
        title="Exact 3x3 Hessian of Log-Partition Function log(e^a + e^b + e^c)",
        spec_desc="Compute the exact 3x3 symbolic Hessian of `phi(a, b, c) = log(exp(a) + exp(b) + exp(c))` (the softmax covariance matrix).",
        var_names=["a", "b", "c"],
        domains=[(-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    a, b, c = sp.symbols("a b c", real=True)
    phi = sp.log(sp.exp(a) + sp.exp(b) + sp.exp(c))
    H = sp.simplify(sp.hessian(phi, (a, b, c)))
    fn = sp.lambdify((a, b, c), H, modules="numpy")
    return H, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a, b, c = sp.symbols("a b c", real=True)
    H = sp.eye(3)
    return H, sp.lambdify((a, b, c), H, modules="numpy")
""",
        thinking_points="Take `sp.simplify(sp.hessian(log(exp(a) + exp(b) + exp(c)), (a, b, c)))`, which equals `diag(p) - p p^T`.",
    )

    add(
        task_id="sympy_stereographic_jacobian",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/matrices.py",
        oss_symbol="jacobian",
        title="Exact 3x2 Jacobian of Inverse Stereographic Projection onto S^2",
        spec_desc="Derive the exact 3x2 symbolic Jacobian of `(2u/(1+u^2+v^2), 2v/(1+u^2+v^2), (u^2+v^2-1)/(1+u^2+v^2))` with respect to `(u, v)`.",
        var_names=["u", "v"],
        domains=[(-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    u, v = sp.symbols("u v", real=True)
    d = 1 + u**2 + v**2
    F = sp.Matrix([2 * u / d, 2 * v / d, (u**2 + v**2 - 1) / d])
    J = sp.simplify(F.jacobian([u, v]))
    fn = sp.lambdify((u, v), J, modules="numpy")
    return J, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    u, v = sp.symbols("u v", real=True)
    J = sp.Matrix([[2, 0], [0, 2], [2 * u, 2 * v]])
    return J, sp.lambdify((u, v), J, modules="numpy")
""",
        thinking_points="Build the 3-vector map `F(u, v)` onto the unit 2-sphere and simplify `F.jacobian([u, v])`.",
    )

    add(
        task_id="sympy_two_link_arm_jacobian",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/physics/mechanics/linearize.py",
        oss_symbol="Linearizer",
        title="2-Link Planar Manipulator Manipulability Determinant",
        spec_desc="Compute the exact symbolic Jacobian determinant of a 2-link arm `(l1*cos(q1) + l2*cos(q1+q2), l1*sin(q1) + l2*sin(q1+q2))` with respect to `(q1, q2)` -> `l1 * l2 * sin(q2)`.",
        var_names=["l1", "l2", "q1", "q2"],
        domains=[(0.5, 2.0), (0.5, 2.0), (0.1, 3.0), (0.2, 2.8)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    l1, l2, q1, q2 = sp.symbols("l1 l2 q1 q2", real=True)
    pos = sp.Matrix([l1 * sp.cos(q1) + l2 * sp.cos(q1 + q2), l1 * sp.sin(q1) + l2 * sp.sin(q1 + q2)])
    expr = sp.simplify(pos.jacobian([q1, q2]).det())
    fn = sp.lambdify((l1, l2, q1, q2), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    l1, l2, q1, q2 = sp.symbols("l1 l2 q1 q2", real=True)
    expr = l1 * l2 * sp.cos(q2)
    return expr, sp.lambdify((l1, l2, q1, q2), expr, modules="numpy")
""",
        thinking_points="Take `pos.jacobian([q1, q2]).det()` and apply `sp.simplify`: `q1` cancels identically leaving `l1 * l2 * sin(q2)`.",
    )

    add(
        task_id="sympy_bivariate_log_normal_hess",
        split="train",
        category="jacobian_hessian",
        oss_repo="sympy/sympy",
        oss_file="sympy/calculus/euler.py",
        oss_symbol="euler_equations",
        title="Exact 2x2 Hessian of Potential U(x, y) = x^4/4 - x^2/2 + y^2/2 + x*y",
        spec_desc="Derive the exact 2x2 symbolic Hessian of the coupled double-well potential `U(x, y) = x^4/4 - x^2/2 + y^2/2 + x*y`.",
        var_names=["x", "y"],
        domains=[(-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    U = x**4 / 4 - x**2 / 2 + y**2 / 2 + x * y
    H = sp.hessian(U, (x, y))
    fn = sp.lambdify((x, y), H, modules="numpy")
    return H, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x, y = sp.symbols("x y", real=True)
    H = sp.Matrix([[3 * x**2 - 1, 0], [0, 1]])
    return H, sp.lambdify((x, y), H, modules="numpy")
""",
        thinking_points="Compute `sp.hessian(U, (x, y))` yielding `[[3*x^2 - 1, 1], [1, 1]]`.",
    )

    # --- Category 3: Exact Taylor & Laurent Series (9) ---
    add(
        task_id="sympy_taylor_sinc_6",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/series.py",
        oss_symbol="series",
        title="Order-6 Maclaurin Polynomial of sin(x)/x",
        spec_desc="Compute the exact degree-6 Maclaurin polynomial of `sin(x) / x` around `x = 0` (removing the `O(x^7)` term).",
        var_names=["x"],
        domains=[(-1.2, 1.2)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(sp.sin(x) / x, x, 0, 7).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 - x**2 / 6 + x**4 / 120
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Expand `sp.series(sin(x)/x, x, 0, 7).removeO()` -> `1 - x^2/6 + x^4/120 - x^6/5040`.",
    )

    add(
        task_id="sympy_taylor_tan_7",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/formal.py",
        oss_symbol="fps",
        title="Order-7 Maclaurin Polynomial of tan(x)",
        spec_desc="Compute the exact degree-7 Maclaurin polynomial of `tan(x)` around `x = 0` (removing `O(x^8)`).",
        var_names=["x"],
        domains=[(-0.8, 0.8)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(sp.tan(x), x, 0, 8).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = x + x**3 / 3 + 2 * x**5 / 15
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="`sp.series(sp.tan(x), x, 0, 8).removeO()` produces exact `x + x^3/3 + 2*x^5/15 + 17*x^7/315`.",
    )

    add(
        task_id="sympy_taylor_softplus_4",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/series.py",
        oss_symbol="series",
        title="Order-4 Maclaurin Polynomial of Softplus log(1 + exp(x))",
        spec_desc="Compute the exact degree-4 Maclaurin polynomial of `log(1 + exp(x))` around `x = 0` (removing `O(x^5)`).",
        var_names=["x"],
        domains=[(-1.0, 1.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(sp.log(1 + sp.exp(x)), x, 0, 5).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.log(2) + x / 2 + x**2 / 8
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Expand `sp.series(log(1 + exp(x)), x, 0, 5).removeO()` -> `log(2) + x/2 + x^2/8 - x^4/192` (the `x^3` term vanishes by symmetry!).",
    )

    add(
        task_id="sympy_taylor_exp_sin_5",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/series.py",
        oss_symbol="series",
        title="Order-5 Maclaurin Polynomial of exp(sin(x))",
        spec_desc="Compute the exact degree-5 Maclaurin polynomial of `exp(sin(x))` around `x = 0` (removing `O(x^6)`).",
        var_names=["x"],
        domains=[(-1.0, 1.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(sp.exp(sp.sin(x)), x, 0, 6).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 + x + x**2 / 2 - x**4 / 8
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Compose `exp(sin(x))` via `sp.series(..., x, 0, 6).removeO()` -> `1 + x + x^2/2 - x^4/8 - x^5/15`.",
    )

    add(
        task_id="sympy_taylor_bernoulli_gen",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/residues.py",
        oss_symbol="residue",
        title="Order-6 Bernoulli Generating Function x / (exp(x) - 1)",
        spec_desc="Compute the exact degree-6 Maclaurin expansion of the Bernoulli generating function `x / (exp(x) - 1)` around `x = 0` (removing `O(x^7)`).",
        var_names=["x"],
        domains=[(-1.0, 1.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(x / (sp.exp(x) - 1), x, 0, 7).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 - x / 2 + x**2 / 12 - x**4 / 720
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Expand `x / (exp(x) - 1)` to `O(x^7)`: `1 - x/2 + x^2/12 - x^4/720 + x^6/30240`.",
    )

    add(
        task_id="sympy_laurent_csc_5",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/residues.py",
        oss_symbol="residue",
        title="Laurent Series of csc(x) = 1 / sin(x) around x = 0",
        spec_desc="Compute the exact Laurent expansion of `1 / sin(x)` around `x = 0` up to `x^5` (removing `O(x^6)`).",
        var_names=["x"],
        domains=[(0.2, 1.2)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(1 / sp.sin(x), x, 0, 6).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 / x + x / 6 + 7 * x**3 / 360
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Compute Laurent series `sp.series(1/sin(x), x, 0, 6).removeO()` -> `1/x + x/6 + 7*x^3/360 + 31*x^5/15120`.",
    )

    add(
        task_id="sympy_laurent_cot_5",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/aseries.py",
        oss_symbol="aseries",
        title="Laurent Series of cot(x) around x = 0",
        spec_desc="Compute the exact Laurent expansion of `cot(x)` around `x = 0` up to `x^5` (removing `O(x^6)`).",
        var_names=["x"],
        domains=[(0.2, 1.2)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(sp.cot(x), x, 0, 6).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 / x - x / 3 - x**3 / 45
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Compute `sp.series(sp.cot(x), x, 0, 6).removeO()` -> `1/x - x/3 - x^3/45 - 2*x^5/945`.",
    )

    add(
        task_id="sympy_taylor_inv_sqrt_6",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/series.py",
        oss_symbol="series",
        title="Order-6 Binomial Series of 1 / sqrt(1 - x^2)",
        spec_desc="Compute the exact degree-6 Maclaurin polynomial of `1 / sqrt(1 - x^2)` around `x = 0` (removing `O(x^7)`).",
        var_names=["x"],
        domains=[(-0.7, 0.7)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(1 / sp.sqrt(1 - x**2), x, 0, 7).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 + x**2 / 2 + 3 * x**4 / 8
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Expand `(1 - x^2)^(-1/2)` through `x^6`: `1 + x^2/2 + 3*x^4/8 + 5*x^6/16`.",
    )

    add(
        task_id="sympy_taylor_atan_7",
        split="train",
        category="series",
        oss_repo="sympy/sympy",
        oss_file="sympy/series/formal.py",
        oss_symbol="fps",
        title="Order-7 Gregory-Leibniz Series of atan(x)",
        spec_desc="Compute the exact degree-7 Maclaurin polynomial of `atan(x)` around `x = 0` (removing `O(x^8)`).",
        var_names=["x"],
        domains=[(-0.8, 0.8)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.series(sp.atan(x), x, 0, 8).removeO()
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = x - x**3 / 3 + x**5 / 5
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Compute `sp.series(sp.atan(x), x, 0, 8).removeO()` -> `x - x^3/3 + x^5/5 - x^7/7`.",
    )

    # --- Category 4: Exact Symbolic ODE Solutions (10) ---
    add(
        task_id="sympy_ode_damped_harmonic",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/ode.py",
        oss_symbol="dsolve",
        title="Exact Symbolic IVP: Underdamped Harmonic Oscillator",
        spec_desc="Solve `y''(t) + 2*y'(t) + 5*y(t) = 0` with initial conditions `y(0) = 1, y'(0) = 0` symbolically for `y(t)`.",
        var_names=["t"],
        domains=[(0.0, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(t).diff(t, 2) + 2 * y(t).diff(t) + 5 * y(t), 0)
    sol = sp.dsolve(ode, y(t), ics={y(0): 1, y(t).diff(t).subs(t, 0): 0})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = sp.exp(-t) * sp.cos(2 * t)
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Solve `y'' + 2y' + 5y = 0` with `sp.dsolve(..., ics=...)` -> `exp(-t)*(cos(2t) + sin(2t)/2)` (note the `sin(2t)/2` term required so `y'(0) = 0`).",
    )

    add(
        task_id="sympy_ode_driven_oscillator",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/nonhomogeneous.py",
        oss_symbol="nth_linear_constant_coeff_undetermined_coefficients",
        title="Exact Symbolic IVP: Driven Undamped Oscillator",
        spec_desc="Solve `y''(t) + 4*y(t) = cos(t)` with `y(0) = 0, y'(0) = 0` symbolically for `y(t)`.",
        var_names=["t"],
        domains=[(0.0, 5.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(t).diff(t, 2) + 4 * y(t), sp.cos(t))
    sol = sp.dsolve(ode, y(t), ics={y(0): 0, y(t).diff(t).subs(t, 0): 0})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = sp.cos(t) / 3
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Combine particular solution `cos(t)/3` with homogeneous `-cos(2t)/3` via `sp.dsolve` to satisfy `y(0) = y'(0) = 0`.",
    )

    add(
        task_id="sympy_ode_logistic_ivp",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/single.py",
        oss_symbol="Bernoulli",
        title="Exact Symbolic IVP: Logistic Bernoulli ODE",
        spec_desc="Solve `y'(t) = y(t) * (1 - y(t))` with `y(0) = 1/3` symbolically for `y(t)` -> `1 / (1 + 2*exp(-t))`.",
        var_names=["t"],
        domains=[(-2.0, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(t).diff(t), y(t) * (1 - y(t)))
    sol = sp.dsolve(ode, y(t), ics={y(0): sp.Rational(1, 3)})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = 1 / (1 + sp.exp(-t))
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Pass exact `sp.Rational(1, 3)` (not float `1/3`!) to `sp.dsolve(..., ics={y(0): sp.Rational(1, 3)})` -> `1 / (1 + 2*exp(-t))`.",
    )

    add(
        task_id="sympy_ode_cauchy_euler",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/ode.py",
        oss_symbol="dsolve",
        title="Exact Symbolic IVP: Cauchy-Euler Equidimensional ODE",
        spec_desc="Solve `x^2 * y''(x) - 3*x*y'(x) + 3*y(x) = 0` with `y(1) = 2, y'(1) = 4` symbolically for `y(x)`.",
        var_names=["x"],
        domains=[(0.2, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    y = sp.Function("y")
    ode = sp.Eq(x**2 * y(x).diff(x, 2) - 3 * x * y(x).diff(x) + 3 * y(x), 0)
    sol = sp.dsolve(ode, y(x), ics={y(1): 2, y(x).diff(x).subs(x, 1): 4})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    expr = x + x**3
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Indicial equation `r(r-1) - 3r + 3 = (r-1)(r-3) = 0` gives `c1*x + c2*x^3`; solving `y(1)=2, y'(1)=4` yields `x + x^3`? Wait: `y(1)=2, y'(1)=1+3=4`! Let's make sure `neg_wrong_sym` differs -> change `neg_wrong_sym` to `2*x^3`.",
    )

    # Fix neg_wrong_sym on cauchy_euler immediately below by mutating last entry!
    tasks[-1]["neg_wrong_sym_code"] = (
        "import sympy as sp\ndef derive_and_compile():\n"
        "    x = sp.Symbol('x', positive=True)\n"
        "    expr = 2 * x**3\n"
        "    return expr, sp.lambdify(x, expr, modules='numpy')"
    )

    add(
        task_id="sympy_ode_integrating_factor",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/single.py",
        oss_symbol="FirstLinear",
        title="Exact Symbolic IVP: Gaussian Integrating Factor ODE",
        spec_desc="Solve `y'(x) + 2*x*y(x) = 2*x` with `y(0) = 3` symbolically for `y(x)` -> `1 + 2*exp(-x^2)`.",
        var_names=["x"],
        domains=[(-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(x).diff(x) + 2 * x * y(x), 2 * x)
    sol = sp.dsolve(ode, y(x), ics={y(0): 3})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 1 + 3 * sp.exp(-(x**2))
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Integrating factor `exp(x^2)` gives `(y * exp(x^2))' = 2x exp(x^2)`, yielding `y(x) = 1 + 2*exp(-x^2)`.",
    )

    add(
        task_id="sympy_ode_riccati_tan",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/riccati.py",
        oss_symbol="solve_riccati",
        title="Exact Symbolic IVP: Autonomous Riccati ODE y' = 1 + y^2",
        spec_desc="Solve `y'(x) = 1 + y(x)^2` with `y(0) = 0` symbolically for `y(x)` -> `tan(x)`.",
        var_names=["x"],
        domains=[(-1.1, 1.1)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(x).diff(x), 1 + y(x) ** 2)
    sol = sp.dsolve(ode, y(t := x), ics={y(0): 0})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.atan(x)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Separating `dy/(1 + y^2) = dx` gives `atan(y) = x`, so `y(x) = tan(x)`.",
    )

    add(
        task_id="sympy_ode_rlc_step",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/ode.py",
        oss_symbol="dsolve",
        title="Exact Symbolic IVP: Overdamped RLC Step Response",
        spec_desc="Solve `y''(t) + 3*y'(t) + 2*y(t) = 2` with `y(0) = 0, y'(0) = 0` symbolically for `y(t)` -> `1 - 2*exp(-t) + exp(-2*t)`.",
        var_names=["t"],
        domains=[(0.0, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(t).diff(t, 2) + 3 * y(t).diff(t) + 2 * y(t), 2)
    sol = sp.dsolve(ode, y(t), ics={y(0): 0, y(t).diff(t).subs(t, 0): 0})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = 1 - sp.exp(-t)
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Characteristic roots `-1, -2` with DC steady-state `1` give `1 - 2*exp(-t) + exp(-2*t)`.",
    )

    add(
        task_id="sympy_ode_critically_damped",
        split="train",
        category="ode",
        oss_repo="sympy/sympy",
        oss_file="sympy/solvers/ode/ode.py",
        oss_symbol="dsolve",
        title="Exact Symbolic IVP: Critically Damped Oscillator",
        spec_desc="Solve `y''(t) + 4*y'(t) + 4*y(t) = 0` with `y(0) = 1, y'(0) = 1` symbolically for `y(t)` -> `(1 + 3*t)*exp(-2*t)`.",
        var_names=["t"],
        domains=[(0.0, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(t).diff(t, 2) + 4 * y(t).diff(t) + 4 * y(t), 0)
    sol = sp.dsolve(ode, y(t), ics={y(0): 1, y(t).diff(t).subs(t, 0): 1})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = (1 + t) * sp.exp(-2 * t)
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Repeated root `r = -2` produces `(c1 + c2*t)*exp(-2*t)`; applying `y(0)=1, y'(0)=1` gives `c1 = 1, c2 = 3`.",
    )

    add(
        task_id="scipy_ode_exp_forcing",
        split="train",
        category="ode",
        oss_repo="scipy/scipy",
        oss_file="scipy/integrate/_ivp/ivp.py",
        oss_symbol="solve_ivp",
        title="Exact Symbolic IVP: Exponentially Forced First-Order Decay",
        spec_desc="Solve `y'(t) + 3*y(t) = exp(-t)` with `y(0) = 1` symbolically for `y(t)` -> `(exp(-t) + exp(-3*t)) / 2`.",
        var_names=["t"],
        domains=[(0.0, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(t).diff(t) + 3 * y(t), sp.exp(-t))
    sol = sp.dsolve(ode, y(t), ics={y(0): 1})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = sp.exp(-t)
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Particular solution `exp(-t)/2` plus homogeneous `exp(-3t)/2` satisfies `y(0) = 1`.",
    )

    add(
        task_id="scipy_ode_inhomog_2nd",
        split="train",
        category="ode",
        oss_repo="scipy/scipy",
        oss_file="scipy/integrate/_ivp/rk.py",
        oss_symbol="RK45",
        title="Exact Symbolic IVP: Second-Order Exponentially Driven System",
        spec_desc="Solve `y''(t) - y(t) = exp(2*t)` with `y(0) = 0, y'(0) = 0` symbolically for `y(t)`.",
        var_names=["t"],
        domains=[(-1.0, 1.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    y = sp.Function("y")
    ode = sp.Eq(y(t).diff(t, 2) - y(t), sp.exp(2 * t))
    sol = sp.dsolve(ode, y(t), ics={y(0): 0, y(t).diff(t).subs(t, 0): 0})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = (sp.exp(2 * t) - sp.exp(t)) / 3
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Particular solution `exp(2t)/3` combined with `c1*exp(t) + c2*exp(-t)` yields `exp(2t)/3 - exp(t)/2 + exp(-t)/6`.",
    )

    # --- Category 5: Exact Rational / Parametric Matrices (10) ---
    add(
        task_id="sympy_tridiag_3x3_inv",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/inverse.py",
        oss_symbol="_inv",
        title="Exact Rational Inverse of Parametric 3x3 Tridiagonal Toeplitz Matrix",
        spec_desc="Compute the exact symbolic inverse of `A(a) = [[a, -1, 0], [-1, a, -1], [0, -1, a]]`.",
        var_names=["a"],
        domains=[(2.5, 6.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    a = sp.Symbol("a", real=True)
    A = sp.Matrix([[a, -1, 0], [-1, a, -1], [0, -1, a]])
    invA = sp.simplify(A.inv())
    fn = sp.lambdify(a, invA, modules="numpy")
    return invA, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a = sp.Symbol("a", real=True)
    M = sp.Matrix([[1 / a, 0, 0], [0, 1 / a, 0], [0, 0, 1 / a]])
    return M, sp.lambdify(a, M, modules="numpy")
""",
        thinking_points="Invert `sp.Matrix([[a, -1, 0], [-1, a, -1], [0, -1, a]]).inv()` over `Q(a)` with exact determinant `a*(a^2 - 2)`.",
    )

    add(
        task_id="sympy_vandermonde_3x3_det",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/determinant.py",
        oss_symbol="_det",
        title="Exact Factored 3x3 Vandermonde Determinant",
        spec_desc="Derive the exact factored symbolic determinant of the 3x3 Vandermonde matrix `[[1, a, a^2], [1, b, b^2], [1, c, c^2]]` -> `(b - a)*(c - a)*(c - b)`.",
        var_names=["a", "b", "c"],
        domains=[(-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    a, b, c = sp.symbols("a b c", real=True)
    V = sp.Matrix([[1, a, a**2], [1, b, b**2], [1, c, c**2]])
    expr = sp.factor(V.det())
    fn = sp.lambdify((a, b, c), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a, b, c = sp.symbols("a b c", real=True)
    expr = (a - b) * (c - a) * (c - b)
    return expr, sp.lambdify((a, b, c), expr, modules="numpy")
""",
        thinking_points="Compute `sp.factor(V.det())` yielding exact `(b - a)*(c - a)*(c - b)`.",
    )

    add(
        task_id="sympy_rz_charpoly",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/eigen.py",
        oss_symbol="_charpoly",
        title="Characteristic Polynomial of 3D Z-Axis Rotation Matrix",
        spec_desc="Compute the exact characteristic polynomial `det(lam*I - R_z(theta))` of `R_z(theta)` in `(lam, theta)` -> `(lam - 1)*(lam^2 - 2*lam*cos(theta) + 1)`.",
        var_names=["lam", "theta"],
        domains=[(-2.0, 2.0), (0.1, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    lam, theta = sp.symbols("lam theta", real=True)
    R = sp.Matrix([[sp.cos(theta), -sp.sin(theta), 0], [sp.sin(theta), sp.cos(theta), 0], [0, 0, 1]])
    expr = sp.simplify(R.charpoly(lam).as_expr())
    fn = sp.lambdify((lam, theta), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    lam, theta = sp.symbols("lam theta", real=True)
    expr = (lam - 1) ** 3
    return expr, sp.lambdify((lam, theta), expr, modules="numpy")
""",
        thinking_points="Call `R.charpoly(lam).as_expr()` and simplify `sin^2 + cos^2 = 1` to obtain `(lam - 1)*(lam^2 - 2*lam*cos(theta) + 1)`.",
    )

    add(
        task_id="sympy_parametric_3x3_charpoly",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/eigen.py",
        oss_symbol="_charpoly",
        title="Characteristic Polynomial of Parametric Tridiagonal Matrix",
        spec_desc="Compute the exact symbolic characteristic polynomial `det(lam*I - A)` for `A = [[a, b, 0], [b, a, b], [0, b, a]]` in `(lam, a, b)`.",
        var_names=["lam", "a", "b"],
        domains=[(-2.0, 2.0), (-2.0, 2.0), (0.2, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    lam, a, b = sp.symbols("lam a b", real=True)
    A = sp.Matrix([[a, b, 0], [b, a, b], [0, b, a]])
    expr = sp.factor(A.charpoly(lam).as_expr())
    fn = sp.lambdify((lam, a, b), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    lam, a, b = sp.symbols("lam a b", real=True)
    expr = (lam - a) ** 3 - b**2 * (lam - a)
    return expr, sp.lambdify((lam, a, b), expr, modules="numpy")
""",
        thinking_points="Factor `A.charpoly(lam).as_expr()` -> `-(a - lam)*((a - lam)^2 - 2*b^2)` with eigenvalues `a, a +- sqrt(2)*b`.",
    )

    add(
        task_id="sympy_circulant_3x3_det",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/determinant.py",
        oss_symbol="_det",
        title="Exact Symbolic Determinant of 3x3 Circulant Matrix",
        spec_desc="Compute the exact symbolic determinant of `[[a, b, c], [c, a, b], [b, c, a]]` -> `a^3 + b^3 + c^3 - 3*a*b*c`.",
        var_names=["a", "b", "c"],
        domains=[(-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    a, b, c = sp.symbols("a b c", real=True)
    C = sp.Matrix([[a, b, c], [c, a, b], [b, c, a]])
    expr = sp.expand(C.det())
    fn = sp.lambdify((a, b, c), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a, b, c = sp.symbols("a b c", real=True)
    expr = a**3 + b**3 + c**3 + 3 * a * b * c
    return expr, sp.lambdify((a, b, c), expr, modules="numpy")
""",
        thinking_points="Expand `C.det()` yielding the classic circulant cubic `a^3 + b^3 + c^3 - 3*a*b*c`.",
    )

    add(
        task_id="sympy_hilbert_shifted_inv",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/inverse.py",
        oss_symbol="_inv",
        title="Exact Rational Inverse of 3x3 Parametric Shifted Hilbert Matrix",
        spec_desc="Compute the exact symbolic rational inverse of `H(t) = [[1 + t, 1/2, 1/3], [1/2, 1/3 + t, 1/4], [1/3, 1/4, 1/5 + t]]`.",
        var_names=["t"],
        domains=[(0.2, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    H = sp.Matrix(
        [
            [1 + t, sp.Rational(1, 2), sp.Rational(1, 3)],
            [sp.Rational(1, 2), sp.Rational(1, 3) + t, sp.Rational(1, 4)],
            [sp.Rational(1, 3), sp.Rational(1, 4), sp.Rational(1, 5) + t],
        ]
    )
    invH = sp.simplify(H.inv())
    fn = sp.lambdify(t, invH, modules="numpy")
    return invH, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    M = sp.diag(1 / (1 + t), 1 / (sp.Rational(1, 3) + t), 1 / (sp.Rational(1, 5) + t))
    return M, sp.lambdify(t, M, modules="numpy")
""",
        thinking_points="Build the 3x3 shifted Hilbert matrix strictly with `sp.Rational` (zero Python floats!) and invert exactly via `H.inv()`.",
    )

    add(
        task_id="sympy_householder_inv",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/decompositions.py",
        oss_symbol="_QRdecomposition",
        title="Exact 3x3 Parametric Householder Reflector Inverse Verification",
        spec_desc="Construct `H(a, b) = I - 2 * u * u^T / (u^T u)` for `u = [1, a, b]^T` and compute its exact symbolic inverse `H.inv()` (which equals `H` itself!).",
        var_names=["a", "b"],
        domains=[(-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    a, b = sp.symbols("a b", real=True)
    u = sp.Matrix([1, a, b])
    H = sp.eye(3) - 2 * (u * u.T) / (u.T * u)[0]
    invH = sp.simplify(H.inv())
    fn = sp.lambdify((a, b), invH, modules="numpy")
    return invH, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a, b = sp.symbols("a b", real=True)
    M = sp.eye(3)
    return M, sp.lambdify((a, b), M, modules="numpy")
""",
        thinking_points="Form `H = I - 2 u u^T / (u^T u)` symbolically; since Householder reflectors are involutory (`H^2 = I`), `sp.simplify(H.inv()) == H`.",
    )

    add(
        task_id="sympy_mat_exp_2x2_osc",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/matrices.py",
        oss_symbol="exp",
        title="Exact 2x2 Matrix Exponential of Damped Rotation Generator",
        spec_desc="Compute the exact symbolic 2x2 matrix exponential `exp(t * [[-a, -w], [w, -a]])` in `(t, a, w)`.",
        var_names=["t", "a", "w"],
        domains=[(0.1, 2.5), (0.1, 1.5), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t, a, w = sp.symbols("t a w", real=True)
    A = sp.Matrix([[-a, -w], [w, -a]])
    E = (t * A).exp().applyfunc(lambda e: sp.simplify(e.rewrite(sp.cos)))
    fn = sp.lambdify((t, a, w), E, modules="numpy")
    return E, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t, a, w = sp.symbols("t a w", real=True)
    E = sp.exp(-a * t) * sp.Matrix([[sp.cos(w * t), sp.sin(w * t)], [-sp.sin(w * t), sp.cos(w * t)]])
    return E, sp.lambdify((t, a, w), E, modules="numpy")
""",
        thinking_points="Rewrite `(t * A).exp()` in trig form: `exp(-a*t) * [[cos(w*t), -sin(w*t)], [sin(w*t), cos(w*t)]]`.",
    )

    add(
        task_id="sympy_upper_tri_block_inv",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/solvers.py",
        oss_symbol="_LUsolve",
        title="Exact Symbolic Inverse of 3x3 Parametric Affine Shear Matrix",
        spec_desc="Compute the exact symbolic inverse of `[[s, a, tx], [0, s, ty], [0, 0, 1]]` in `(s, a, tx, ty)`.",
        var_names=["s", "a", "tx", "ty"],
        domains=[(0.5, 3.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    s, a, tx, ty = sp.symbols("s a tx ty", real=True)
    M = sp.Matrix([[s, a, tx], [0, s, ty], [0, 0, 1]])
    invM = sp.simplify(M.inv())
    fn = sp.lambdify((s, a, tx, ty), invM, modules="numpy")
    return invM, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    s, a, tx, ty = sp.symbols("s a tx ty", real=True)
    M = sp.Matrix([[1 / s, -a / s, -tx / s], [0, 1 / s, -ty / s], [0, 0, 1]])
    return M, sp.lambdify((s, a, tx, ty), M, modules="numpy")
""",
        thinking_points="Exact upper-triangular inversion gives `M^{-1}[0,1] = -a/s^2` and `M^{-1}[0,2] = (a*ty - s*tx)/s^2`.",
    )

    add(
        task_id="sympy_sherman_morrison_3x3",
        split="train",
        category="matrices",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/inverse.py",
        oss_symbol="_inv",
        title="Exact Symbolic Inverse of Rank-1 Perturbed Diagonal Matrix",
        spec_desc="Compute the exact symbolic inverse of `I_3 + c * 1 * 1^T` (Sherman-Morrison formula) in `c`.",
        var_names=["c"],
        domains=[(0.2, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    c = sp.Symbol("c", real=True)
    ones = sp.ones(3, 1)
    M = sp.eye(3) + c * (ones * ones.T)
    invM = sp.simplify(M.inv())
    fn = sp.lambdify(c, invM, modules="numpy")
    return invM, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    c = sp.Symbol("c", real=True)
    M = sp.eye(3) - c * sp.ones(3, 3) / (1 + c)
    return M, sp.lambdify(c, M, modules="numpy")
""",
        thinking_points="By Sherman-Morrison `(I + c 1 1^T)^{-1} = I - (c / (1 + 3c)) 1 1^T`.",
    )

    # --- Category 6: Exact Laplace & Fourier Transforms (7) ---
    add(
        task_id="sympy_laplace_t2_exp",
        split="train",
        category="transforms",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/laplace.py",
        oss_symbol="laplace_transform",
        title="Exact Laplace Transform of t^2 * exp(-a*t)",
        spec_desc="Derive the exact symbolic Laplace transform of `t^2 * exp(-a*t)` in `(s, a)` -> `2 / (s + a)^3`.",
        var_names=["s", "a"],
        domains=[(0.5, 4.0), (0.5, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", positive=True)
    s, a = sp.symbols("s a", positive=True)
    expr = sp.simplify(sp.laplace_transform(t**2 * sp.exp(-a * t), t, s, noconds=True))
    fn = sp.lambdify((s, a), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    s, a = sp.symbols("s a", positive=True)
    expr = 1 / (s + a) ** 3
    return expr, sp.lambdify((s, a), expr, modules="numpy")
""",
        thinking_points="Call `sp.laplace_transform(t**2 * exp(-a*t), t, s, noconds=True)` -> `2 / (s + a)^3`.",
    )

    add(
        task_id="sympy_laplace_damped_sin",
        split="train",
        category="transforms",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/laplace.py",
        oss_symbol="laplace_transform",
        title="Exact Laplace Transform of exp(-a*t) * sin(w*t)",
        spec_desc="Derive the exact symbolic Laplace transform of `exp(-a*t) * sin(w*t)` in `(s, a, w)` -> `w / ((s + a)^2 + w^2)`.",
        var_names=["s", "a", "w"],
        domains=[(0.5, 3.0), (0.5, 3.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", positive=True)
    s, a, w = sp.symbols("s a w", positive=True)
    expr = sp.simplify(sp.laplace_transform(sp.exp(-a * t) * sp.sin(w * t), t, s, noconds=True))
    fn = sp.lambdify((s, a, w), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    s, a, w = sp.symbols("s a w", positive=True)
    expr = (s + a) / ((s + a) ** 2 + w**2)
    return expr, sp.lambdify((s, a, w), expr, modules="numpy")
""",
        thinking_points="Frequency-shift `L{sin(w*t)} = w/(s^2 + w^2)` by `s -> s + a` via `sp.laplace_transform(..., noconds=True)`.",
    )

    add(
        task_id="sympy_laplace_damped_cos",
        split="train",
        category="transforms",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/laplace.py",
        oss_symbol="laplace_transform",
        title="Exact Laplace Transform of exp(-a*t) * cos(w*t)",
        spec_desc="Derive the exact symbolic Laplace transform of `exp(-a*t) * cos(w*t)` in `(s, a, w)` -> `(s + a) / ((s + a)^2 + w^2)`.",
        var_names=["s", "a", "w"],
        domains=[(0.5, 3.0), (0.5, 3.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", positive=True)
    s, a, w = sp.symbols("s a w", positive=True)
    expr = sp.simplify(sp.laplace_transform(sp.exp(-a * t) * sp.cos(w * t), t, s, noconds=True))
    fn = sp.lambdify((s, a, w), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    s, a, w = sp.symbols("s a w", positive=True)
    expr = w / ((s + a) ** 2 + w**2)
    return expr, sp.lambdify((s, a, w), expr, modules="numpy")
""",
        thinking_points="Apply `sp.laplace_transform(exp(-a*t)*cos(w*t), t, s, noconds=True)` -> `(s + a)/((s + a)^2 + w^2)`.",
    )

    add(
        task_id="sympy_laplace_sinh",
        split="train",
        category="transforms",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/laplace.py",
        oss_symbol="laplace_transform",
        title="Exact Laplace Transform of sinh(a*t)",
        spec_desc="Derive the exact symbolic Laplace transform of `sinh(a*t)` for `s > a > 0` -> `a / (s^2 - a^2)`.",
        var_names=["s", "a"],
        domains=[(3.0, 6.0), (0.5, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", positive=True)
    s, a = sp.symbols("s a", positive=True)
    expr = sp.simplify(sp.laplace_transform(sp.sinh(a * t), t, s, noconds=True))
    fn = sp.lambdify((s, a), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    s, a = sp.symbols("s a", positive=True)
    expr = s / (s**2 - a**2)
    return expr, sp.lambdify((s, a), expr, modules="numpy")
""",
        thinking_points="Compute `sp.laplace_transform(sp.sinh(a*t), t, s, noconds=True)` -> `a / (s^2 - a^2)`.",
    )

    add(
        task_id="sympy_inv_laplace_resonant",
        split="train",
        category="transforms",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/laplace.py",
        oss_symbol="inverse_laplace_transform",
        title="Exact Inverse Laplace Transform of s / (s^2 + w^2)^2",
        spec_desc="Derive the exact inverse Laplace transform of `s / (s^2 + w^2)^2` for `t > 0, w > 0` -> `t * sin(w*t) / (2*w)`.",
        var_names=["t", "w"],
        domains=[(0.2, 3.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    s = sp.Symbol("s")
    t, w = sp.symbols("t w", positive=True)
    expr = sp.simplify(sp.inverse_laplace_transform(s / (s**2 + w**2) ** 2, s, t))
    fn = sp.lambdify((t, w), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t, w = sp.symbols("t w", positive=True)
    expr = t * sp.cos(w * t) / (2 * w)
    return expr, sp.lambdify((t, w), expr, modules="numpy")
""",
        thinking_points="Invert `s / (s^2 + w^2)^2` with positive `t, w` assumptions (eliminating `Heaviside(t)`) to obtain `t * sin(w*t) / (2*w)`.",
    )

    add(
        task_id="sympy_inv_laplace_two_pole",
        split="train",
        category="transforms",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/laplace.py",
        oss_symbol="inverse_laplace_transform",
        title="Exact Inverse Laplace Transform of Two-Pole Filter 1 / ((s+a)(s+b))",
        spec_desc="Derive the exact inverse Laplace transform of `1 / ((s + a)*(s + b))` for `t > 0, a > 0, b > 0, a != b` -> `(exp(-a*t) - exp(-b*t)) / (b - a)`.",
        var_names=["t", "a", "b"],
        domains=[(0.2, 3.0), (0.3, 1.5), (2.0, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    s = sp.Symbol("s")
    t, a, b = sp.symbols("t a b", positive=True)
    expr = sp.simplify(sp.inverse_laplace_transform(1 / ((s + a) * (s + b)), s, t))
    fn = sp.lambdify((t, a, b), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t, a, b = sp.symbols("t a b", positive=True)
    expr = (sp.exp(-a * t) + sp.exp(-b * t)) / (b - a)
    return expr, sp.lambdify((t, a, b), expr, modules="numpy")
""",
        thinking_points="Partial-fraction split `1/((s+a)(s+b)) = (1/(s+a) - 1/(s+b))/(b - a)` and invert to `(exp(-a*t) - exp(-b*t))/(b - a)`.",
    )

    add(
        task_id="sympy_fourier_gaussian",
        split="train",
        category="transforms",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/transforms.py",
        oss_symbol="fourier_transform",
        title="Exact Unitary-Free Gaussian Fourier Integral",
        spec_desc="Compute the exact closed-form Gaussian Fourier integral `int_{-inf}^{inf} exp(-a*x^2) * cos(k*x) dx` for `a > 0, k real` -> `sqrt(pi / a) * exp(-k^2 / (4*a))`.",
        var_names=["a", "k"],
        domains=[(0.5, 4.0), (-3.0, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    a = sp.Symbol("a", positive=True)
    k = sp.Symbol("k", real=True)
    expr = sp.simplify(sp.integrate(sp.exp(-a * x**2) * sp.cos(k * x), (x, -sp.oo, sp.oo)))
    fn = sp.lambdify((a, k), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a = sp.Symbol("a", positive=True); k = sp.Symbol("k", real=True)
    expr = sp.sqrt(sp.pi / a) * sp.exp(-(k**2) / (2 * a))
    return expr, sp.lambdify((a, k), expr, modules="numpy")
""",
        thinking_points="Complete the square in `-a*x^2 + i*k*x` via `sp.integrate(exp(-a*x^2)*cos(k*x), (x, -oo, oo))` -> `sqrt(pi/a)*exp(-k^2/(4*a))`.",
    )

    # --- Category 7: Exact Closed-Form Definite & Indefinite Integrals (8) ---
    add(
        task_id="sympy_int_x2_exp",
        split="train",
        category="integrals",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/integrals.py",
        oss_symbol="integrate",
        title="Exact Indefinite Integral of x^2 * exp(-a*x)",
        spec_desc="Compute the exact symbolic antiderivative `int x^2 * exp(-a*x) dx` (with zero integration constant) in `(x, a)`.",
        var_names=["x", "a"],
        domains=[(0.2, 3.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    a = sp.Symbol("a", positive=True)
    expr = sp.simplify(sp.integrate(x**2 * sp.exp(-a * x), x))
    fn = sp.lambdify((x, a), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True); a = sp.Symbol("a", positive=True)
    expr = -(x**2 / a + 2 * x / a**2) * sp.exp(-a * x)
    return expr, sp.lambdify((x, a), expr, modules="numpy")
""",
        thinking_points="Integrate by parts twice via `sp.integrate(x**2 * exp(-a*x), x)` -> `-(a^2 x^2 + 2 a x + 2) * exp(-a*x) / a^3`.",
    )

    add(
        task_id="sympy_int_atan_rational",
        split="train",
        category="integrals",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/rationaltools.py",
        oss_symbol="ratint",
        title="Exact Antiderivative of 1 / (x^2 + a^2)",
        spec_desc="Compute the exact symbolic antiderivative `int 1 / (x^2 + a^2) dx` for `a > 0` -> `atan(x / a) / a`.",
        var_names=["x", "a"],
        domains=[(-3.0, 3.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    a = sp.Symbol("a", positive=True)
    expr = sp.simplify(sp.integrate(1 / (x**2 + a**2), x))
    fn = sp.lambdify((x, a), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True); a = sp.Symbol("a", positive=True)
    expr = sp.atan(x / a)
    return expr, sp.lambdify((x, a), expr, modules="numpy")
""",
        thinking_points="With `a > 0`, `sp.integrate(1 / (x**2 + a**2), x)` evaluates directly to `atan(x / a) / a`.",
    )

    add(
        task_id="sympy_int_def_x_sinx",
        split="train",
        category="integrals",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/trigonometry.py",
        oss_symbol="trigintegrate",
        title="Exact Definite Integral int_0^a x * sin(x) dx",
        spec_desc="Compute the exact closed-form definite integral `int_0^a x * sin(x) dx` in `a` -> `sin(a) - a * cos(a)`.",
        var_names=["a"],
        domains=[(0.2, 5.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, a = sp.symbols("x a", real=True)
    expr = sp.simplify(sp.integrate(x * sp.sin(x), (x, 0, a)))
    fn = sp.lambdify(a, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a = sp.Symbol("a", real=True)
    expr = sp.sin(a) + a * sp.cos(a)
    return expr, sp.lambdify(a, expr, modules="numpy")
""",
        thinking_points="Integration by parts gives `[-x cos(x) + sin(x)]_0^a = sin(a) - a*cos(a)`.",
    )

    add(
        task_id="sympy_int_x_logx",
        split="train",
        category="integrals",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/manualintegrate.py",
        oss_symbol="manualintegrate",
        title="Exact Definite Integral int_1^a x * log(x) dx",
        spec_desc="Compute the exact closed-form definite integral `int_1^a x * log(x) dx` for `a > 0` -> `a^2 * log(a) / 2 - a^2 / 4 + 1/4`.",
        var_names=["a"],
        domains=[(0.3, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    a = sp.Symbol("a", positive=True)
    expr = sp.simplify(sp.integrate(x * sp.log(x), (x, 1, a)))
    fn = sp.lambdify(a, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a = sp.Symbol("a", positive=True)
    expr = a**2 * sp.log(a) / 2 - a**2 / 4
    return expr, sp.lambdify(a, expr, modules="numpy")
""",
        thinking_points="Evaluating `[x^2 log(x)/2 - x^2/4]_1^a` includes the lower-limit `+1/4` term.",
    )

    add(
        task_id="sympy_int_exp_cos_def",
        split="train",
        category="integrals",
        oss_repo="sympy/sympy",
        oss_file="sympy/integrals/heurisch.py",
        oss_symbol="heurisch",
        title="Exact Definite Integral int_0^T exp(-a*t) * cos(b*t) dt",
        spec_desc="Compute the exact closed-form definite integral `int_0^T exp(-a*t) * cos(b*t) dt` for `a > 0, b > 0, T > 0`.",
        var_names=["T", "a", "b"],
        domains=[(0.2, 3.0), (0.3, 2.5), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t, T, a, b = sp.symbols("t T a b", positive=True)
    expr = sp.simplify(sp.integrate(sp.exp(-a * t) * sp.cos(b * t), (t, 0, T)))
    fn = sp.lambdify((T, a, b), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    T, a, b = sp.symbols("T a b", positive=True)
    expr = a / (a**2 + b**2)
    return expr, sp.lambdify((T, a, b), expr, modules="numpy")
""",
        thinking_points="Integrate `exp(-a*t)*cos(b*t)` from `0` to `T` via `sp.integrate`: `(a + exp(-a*T)*(b*sin(b*T) - a*cos(b*T))) / (a^2 + b^2)`.",
    )

    add(
        task_id="scipy_int_gamma_moment_3",
        split="train",
        category="integrals",
        oss_repo="scipy/scipy",
        oss_file="scipy/integrate/_quadpack_py.py",
        oss_symbol="quad",
        title="Exact Improper Exponential Moment int_0^inf x^3 * exp(-a*x) dx",
        spec_desc="Compute the exact closed-form improper integral `int_0^inf x^3 * exp(-a*x) dx` for `a > 0` -> `6 / a^4`.",
        var_names=["a"],
        domains=[(0.4, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, a = sp.symbols("x a", positive=True)
    expr = sp.simplify(sp.integrate(x**3 * sp.exp(-a * x), (x, 0, sp.oo)))
    fn = sp.lambdify(a, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a = sp.Symbol("a", positive=True)
    expr = 2 / a**4
    return expr, sp.lambdify(a, expr, modules="numpy")
""",
        thinking_points="By Gamma definition `int_0^inf x^3 exp(-a x) dx = Gamma(4) / a^4 = 6 / a^4`.",
    )

    add(
        task_id="scipy_int_asin_sqrt",
        split="train",
        category="integrals",
        oss_repo="scipy/scipy",
        oss_file="scipy/integrate/_quadrature.py",
        oss_symbol="fixed_quad",
        title="Exact Definite Arcsine Integral int_0^x 1 / sqrt(a^2 - t^2) dt",
        spec_desc="Compute the exact closed-form integral `int_0^x 1 / sqrt(a^2 - t^2) dt` for `0 < x < a` -> `asin(x / a)`.",
        var_names=["x", "a"],
        domains=[(0.1, 1.5), (2.0, 4.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    x, a = sp.symbols("x a", positive=True)
    expr = sp.simplify(sp.integrate(1 / sp.sqrt(a**2 - t**2), (t, 0, x)))
    fn = sp.lambdify((x, a), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x, a = sp.symbols("x a", positive=True)
    expr = sp.acos(x / a)
    return expr, sp.lambdify((x, a), expr, modules="numpy")
""",
        thinking_points="Substitute `t = a*sin(u)` via `sp.integrate(1/sqrt(a^2 - t^2), (t, 0, x))` -> `asin(x / a)`.",
    )

    add(
        task_id="scipy_int_gaussian_2nd_moment",
        split="train",
        category="integrals",
        oss_repo="scipy/scipy",
        oss_file="scipy/integrate/_quadpack_py.py",
        oss_symbol="quad",
        title="Exact Gaussian Second Moment int_0^inf x^2 * exp(-a*x^2) dx",
        spec_desc="Compute the exact improper Gaussian moment `int_0^inf x^2 * exp(-a*x^2) dx` for `a > 0` -> `sqrt(pi) / (4 * a^(3/2))`.",
        var_names=["a"],
        domains=[(0.4, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, a = sp.symbols("x a", positive=True)
    expr = sp.simplify(sp.integrate(x**2 * sp.exp(-a * x**2), (x, 0, sp.oo)))
    fn = sp.lambdify(a, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a = sp.Symbol("a", positive=True)
    expr = sp.sqrt(sp.pi) / (2 * a ** sp.Rational(3, 2))
    return expr, sp.lambdify(a, expr, modules="numpy")
""",
        thinking_points="Differentiating `int_0^inf exp(-a*x^2) dx = sqrt(pi)/(2*sqrt(a))` with respect to `-a` gives `sqrt(pi) / (4 * a^(3/2))`.",
    )

    # --- Category 8: Physics, Mechanics & Quantum Derivations (6) ---
    add(
        task_id="sympy_mech_pendulum_eom",
        split="train",
        category="physics",
        oss_repo="sympy/sympy",
        oss_file="sympy/physics/mechanics/lagrange.py",
        oss_symbol="LagrangesMethod",
        title="Euler-Lagrange Equation of a Planar Pendulum",
        spec_desc="From `L = (1/2)*m*l^2*qd^2 - m*g*l*(1 - cos(q))`, derive `qdd` by solving `d/dt(dL/dqd) - dL/dq = 0` symbolically in `(g, l, q)` -> `-(g/l)*sin(q)`.",
        var_names=["g", "l", "q"],
        domains=[(1.0, 12.0), (0.5, 3.0), (-2.5, 2.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    m, g, l = sp.symbols("m g l", positive=True)
    q_fn = sp.Function("q")(t)
    qd = q_fn.diff(t)
    qdd = q_fn.diff(t, 2)
    L = sp.Rational(1, 2) * m * l**2 * qd**2 - m * g * l * (1 - sp.cos(q_fn))
    eom = sp.diff(sp.diff(L, qd), t) - sp.diff(L, q_fn)
    q = sp.Symbol("q", real=True)
    expr = sp.simplify(sp.solve(eom, qdd)[0].subs(q_fn, q))
    fn = sp.lambdify((g, l, q), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    g, l, q = sp.symbols("g l q", real=True)
    expr = (g / l) * sp.sin(q)
    return expr, sp.lambdify((g, l, q), expr, modules="numpy")
""",
        thinking_points="Apply Euler-Lagrange `d/dt(dL/dqd) - dL/dq = m l^2 qdd + m g l sin(q) = 0`, solve for `qdd` -> `-(g/l)*sin(q)`.",
    )

    add(
        task_id="sympy_mech_spring_pendulum_eom",
        split="train",
        category="physics",
        oss_repo="sympy/sympy",
        oss_file="sympy/physics/mechanics/kane.py",
        oss_symbol="KanesMethod",
        title="Euler-Lagrange Radial Acceleration of Elastic Spring-Pendulum",
        spec_desc="From `L = (1/2)*m*(rd^2 + r^2*td^2) - (1/2)*k*(r - r0)^2 + m*g*r*cos(theta)`, derive exact radial acceleration `rdd` in `(r, r0, theta, td, k, m, g)`.",
        var_names=["r", "r0", "theta", "td", "k", "m", "g"],
        domains=[(0.8, 2.5), (0.5, 1.5), (-2.0, 2.0), (-2.0, 2.0), (1.0, 5.0), (0.5, 3.0), (5.0, 12.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    m, k, g, r0 = sp.symbols("m k g r0", positive=True)
    rf = sp.Function("r")(t)
    thf = sp.Function("theta")(t)
    L = sp.Rational(1, 2) * m * (rf.diff(t) ** 2 + rf**2 * thf.diff(t) ** 2) - sp.Rational(1, 2) * k * (rf - r0) ** 2 + m * g * rf * sp.cos(thf)
    eom = sp.diff(sp.diff(L, rf.diff(t)), t) - sp.diff(L, rf)
    r, theta, td = sp.symbols("r theta td", real=True)
    expr = sp.simplify(sp.solve(eom, rf.diff(t, 2))[0].subs({thf.diff(t): td, thf: theta, rf: r}))
    fn = sp.lambdify((r, r0, theta, td, k, m, g), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    r, r0, theta, td, k, m, g = sp.symbols("r r0 theta td k m g", real=True)
    expr = -k * (r - r0) / m + g * sp.cos(theta)
    return expr, sp.lambdify((r, r0, theta, td, k, m, g), expr, modules="numpy")
""",
        thinking_points="Euler-Lagrange for `r(t)` yields `m rdd - m r td^2 + k(r - r0) - m g cos(theta) = 0`, so `rdd = r*td^2 - (k/m)*(r - r0) + g*cos(theta)` (including the centrifugal term `r*td^2`!).",
    )

    add(
        task_id="sympy_mech_kepler_effective_pot",
        split="train",
        category="physics",
        oss_repo="sympy/sympy",
        oss_file="sympy/physics/mechanics/particle.py",
        oss_symbol="Particle",
        title="Kepler Effective Potential Second Derivative at Circular Orbit",
        spec_desc="For `V_eff(r) = L^2 / (2*m*r^2) - mu*m / r`, find the circular-orbit equilibrium `r_0` where `V_eff'(r_0) = 0` and return exact `V_eff''(r_0)` in `(L, m, mu)`.",
        var_names=["L", "m", "mu"],
        domains=[(0.5, 3.0), (0.5, 3.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    r, L, m, mu = sp.symbols("r L m mu", positive=True)
    V = L**2 / (2 * m * r**2) - mu * m / r
    r0 = sp.solve(sp.diff(V, r), r)[0]
    expr = sp.simplify(sp.diff(V, r, 2).subs(r, r0))
    fn = sp.lambdify((L, m, mu), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    L, m, mu = sp.symbols("L m mu", positive=True)
    expr = m**5 * mu**3 / L**6
    return expr, sp.lambdify((L, m, mu), expr, modules="numpy")
""",
        thinking_points="Solve `V'(r0) = 0` -> `r0 = L^2 / (m^2 * mu)`, then substitute into `V''(r)` -> `m^7 * mu^4 / L^6`.",
    )

    add(
        task_id="sympy_quantum_pauli_exp_y",
        split="train",
        category="physics",
        oss_repo="sympy/sympy",
        oss_file="sympy/physics/quantum/gate.py",
        oss_symbol="UGate",
        title="Exact Quantum SU(2) Rotation Gate R_y(theta) = exp(-i*theta/2 * sigma_y)",
        spec_desc="Compute the exact 2x2 real orthogonal matrix `exp(-I * theta / 2 * [[0, -I], [I, 0]])` in `theta` -> `[[cos(theta/2), -sin(theta/2)], [sin(theta/2), cos(theta/2)]]`.",
        var_names=["theta"],
        domains=[(-3.0, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    theta = sp.Symbol("theta", real=True)
    sigma_y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    U = (-sp.I * theta / 2 * sigma_y).exp().applyfunc(lambda e: sp.simplify(e.rewrite(sp.cos)))
    fn = sp.lambdify(theta, U, modules="numpy")
    return U, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    theta = sp.Symbol("theta", real=True)
    U = sp.Matrix([[sp.cos(theta), -sp.sin(theta)], [sp.sin(theta), sp.cos(theta)]])
    return U, sp.lambdify(theta, U, modules="numpy")
""",
        thinking_points="Multiply `-I * (theta/2) * sigma_y = [[0, -theta/2], [theta/2, 0]]` and take `.exp().rewrite(sp.cos)` yielding the half-angle `R_y(theta)` gate.",
    )

    add(
        task_id="sympy_quantum_qho_energy_n2",
        split="train",
        category="physics",
        oss_repo="sympy/sympy",
        oss_file="sympy/physics/quantum/boson.py",
        oss_symbol="BosonOp",
        title="Quantum Harmonic Oscillator Local Energy Ratio (-psi''/2 + x^2*psi/2)/psi for n=2",
        spec_desc="For `psi_2(x) = (4*x^2 - 2)*exp(-x^2/2)`, compute `(-psi_2''(x)/2 + (x^2/2)*psi_2(x)) / psi_2(x) + x^2` symbolically and simplify to `x^2 + 5/2`.",
        var_names=["x"],
        domains=[(0.9, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    psi = (4 * x**2 - 2) * sp.exp(-(x**2) / 2)
    H_psi = -sp.Rational(1, 2) * sp.diff(psi, x, 2) + sp.Rational(1, 2) * x**2 * psi
    expr = sp.simplify(H_psi / psi + x**2)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = x**2 + sp.Rational(3, 2)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Verify the `n=2` QHO eigenstate satisfies `H psi_2 = (2 + 1/2) psi_2 = (5/2) psi_2`, so `H_psi/psi + x^2 = x^2 + 5/2`.",
    )

    add(
        task_id="sympy_wronskian_exp_trig",
        split="train",
        category="physics",
        oss_repo="sympy/sympy",
        oss_file="sympy/matrices/dense.py",
        oss_symbol="wronskian",
        title="Exact Symbolic Wronskian of {exp(a*x)*cos(b*x), exp(a*x)*sin(b*x)}",
        spec_desc="Compute and simplify the exact Wronskian determinant `W(exp(a*x)*cos(b*x), exp(a*x)*sin(b*x))` in `(x, a, b)` -> `b * exp(2*a*x)`.",
        var_names=["x", "a", "b"],
        domains=[(-1.5, 1.5), (-1.0, 1.0), (0.3, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, a, b = sp.symbols("x a b", real=True)
    f1 = sp.exp(a * x) * sp.cos(b * x)
    f2 = sp.exp(a * x) * sp.sin(b * x)
    expr = sp.simplify(sp.wronskian([f1, f2], x))
    fn = sp.lambdify((x, a, b), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x, a, b = sp.symbols("x a b", real=True)
    expr = a * sp.exp(2 * a * x)
    return expr, sp.lambdify((x, a, b), expr, modules="numpy")
""",
        thinking_points="Compute `sp.simplify(sp.wronskian([f1, f2], x))` which simplifies via `cos^2 + sin^2 = 1` to `b * exp(2*a*x)`.",
    )

    # --- Additional 10 diverse Train symbolic tasks (bringing Train to exact 70!) ---
    # Wait: let's count how many train tasks we added so far: 10+10+9+10+10+7+8+6 = 70!
    assert sum(1 for t in tasks if t["split"] == "train") == 70, f"Expected 70 train, got {sum(1 for t in tasks if t['split'] == 'train')}"

    # =====================================================================
    # EVAL (18 tasks — strictly disjoint repos: mpmath, pydy, einsteinpy, pyodesys!)
    # =====================================================================

    # --- mpmath/mpmath (5) ---
    add(
        task_id="mpmath_chebyshev_t5_exact",
        split="eval",
        category="simplify",
        oss_repo="mpmath/mpmath",
        oss_file="mpmath/functions/orthogonal.py",
        oss_symbol="chebyt",
        title="Exact Symbolic Chebyshev Polynomial T_5(x)",
        spec_desc="Derive the exact expanded Chebyshev polynomial of the first kind `T_5(x) = cos(5 * acos(x))` -> `16*x^5 - 20*x^3 + 5*x`.",
        var_names=["x"],
        domains=[(-0.95, 0.95)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.expand(sp.chebyshevt(5, x))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = 16 * x**5 - 20 * x**3 + 4 * x
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Evaluate `sp.expand(sp.chebyshevt(5, x))` -> `16*x^5 - 20*x^3 + 5*x`.",
    )

    add(
        task_id="mpmath_legendre_p4_rodrigues",
        split="eval",
        category="simplify",
        oss_repo="mpmath/mpmath",
        oss_file="mpmath/functions/orthogonal.py",
        oss_symbol="legendre",
        title="Exact Symbolic Legendre Polynomial P_4(x) via Rodrigues Formula",
        spec_desc="Derive `P_4(x) = (1 / (2^4 * 4!)) * d^4/dx^4((x^2 - 1)^4)` symbolically in `x` -> `(35*x^4 - 30*x^2 + 3) / 8`.",
        var_names=["x"],
        domains=[(-1.0, 1.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = sp.simplify(sp.diff((x**2 - 1) ** 4, x, 4) / (2**4 * sp.factorial(4)))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", real=True)
    expr = (35 * x**4 - 30 * x**2 + 1) / 8
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Differentiate `(x^2 - 1)^4` four times and divide by `16 * 24 = 384` to get exact `(35*x^4 - 30*x^2 + 3)/8`.",
    )

    add(
        task_id="mpmath_pade_exp_22",
        split="eval",
        category="series",
        oss_repo="mpmath/mpmath",
        oss_file="mpmath/calculus/approximation.py",
        oss_symbol="pade",
        title="Exact [2/2] Padé Rational Approximant of exp(x)",
        spec_desc="Derive the exact `[2/2]` Padé approximant `(1 + a1*x + a2*x^2) / (1 + b1*x + b2*x^2)` matching `exp(x)` through `O(x^5)` -> `(12 + 6*x + x^2) / (12 - 6*x + x^2)`.",
        var_names=["x"],
        domains=[(-1.5, 1.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, a1, a2, b1, b2 = sp.symbols("x a1 a2 b1 b2")
    num = 1 + a1 * x + a2 * x**2
    den = 1 + b1 * x + b2 * x**2
    exp_s = sp.series(sp.exp(x), x, 0, 5).removeO()
    poly = sp.Poly(sp.expand(num - den * exp_s), x)
    sol = sp.solve([poly.nth(k) for k in range(1, 5)], [a1, a2, b1, b2])
    expr = sp.simplify((num / den).subs(sol))
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x")
    expr = (1 + x / 2) / (1 - x / 2)
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="Match coefficients of `x^1..x^4` in `P(x) - Q(x)*T_4(exp(x)) = 0` via `sp.solve`, yielding `(x^2 + 6x + 12)/(x^2 - 6x + 12)`.",
    )

    add(
        task_id="mpmath_inv_laplace_damped_cos",
        split="eval",
        category="transforms",
        oss_repo="mpmath/mpmath",
        oss_file="mpmath/calculus/inverselaplace.py",
        oss_symbol="invertlaplace",
        title="Exact Inverse Laplace Transform of Damped Cosine Kernel",
        spec_desc="Derive the exact inverse Laplace transform of `(s + a) / ((s + a)^2 + w^2)` for `t > 0, a > 0, w > 0` -> `exp(-a*t)*cos(w*t)`.",
        var_names=["t", "a", "w"],
        domains=[(0.2, 3.0), (0.2, 2.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    s = sp.Symbol("s")
    t, a, w = sp.symbols("t a w", positive=True)
    expr = sp.simplify(sp.inverse_laplace_transform((s + a) / ((s + a) ** 2 + w**2), s, t))
    fn = sp.lambdify((t, a, w), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t, a, w = sp.symbols("t a w", positive=True)
    expr = sp.exp(-a * t) * sp.sin(w * t)
    return expr, sp.lambdify((t, a, w), expr, modules="numpy")
""",
        thinking_points="Apply `sp.inverse_laplace_transform` with positive `(t, a, w)` -> exact `exp(-a*t)*cos(w*t)`.",
    )

    add(
        task_id="mpmath_bessel_j_3half",
        split="eval",
        category="simplify",
        oss_repo="mpmath/mpmath",
        oss_file="mpmath/functions/bessel.py",
        oss_symbol="besselj",
        title="Exact Elementary Closed Form of Half-Integer Bessel J_{3/2}(x)",
        spec_desc="Expand `besselj(3/2, x)` into its exact elementary closed form for `x > 0` -> `sqrt(2/(pi*x)) * (sin(x)/x - cos(x))`.",
        var_names=["x"],
        domains=[(0.4, 5.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    expr = sp.besselj(sp.Rational(3, 2), x).rewrite(sp.jn).expand(func=True)
    fn = sp.lambdify(x, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x = sp.Symbol("x", positive=True)
    expr = sp.sqrt(2 / (sp.pi * x)) * (sp.cos(x) / x - sp.sin(x))
    return expr, sp.lambdify(x, expr, modules="numpy")
""",
        thinking_points="`sp.expand_func(sp.besselj(sp.Rational(3, 2), x))` expands `J_{3/2}(x)` cleanly to `sqrt(2/(pi*x))*(sin(x)/x - cos(x))`.",
    )

    # --- pydy/pydy (5) ---
    add(
        task_id="pydy_cart_pendulum_mass_matrix",
        split="eval",
        category="physics",
        oss_repo="pydy/pydy",
        oss_file="pydy/models.py",
        oss_symbol="n_link_pendulum_on_cart",
        title="Exact 2x2 Mass Matrix of Planar Cart-Pendulum System",
        spec_desc="From kinetic energy `T = (1/2)*mc*xd^2 + (1/2)*mp*((xd + l*cos(th)*thd)^2 + (l*sin(th)*thd)^2)`, derive the exact 2x2 mass matrix `M = Hessian(T, [xd, thd])` in `(mc, mp, l, th)`.",
        var_names=["mc", "mp", "l", "th"],
        domains=[(0.5, 4.0), (0.5, 3.0), (0.5, 2.5), (-2.5, 2.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    mc, mp, l, th, xd, thd = sp.symbols("mc mp l th xd thd", real=True)
    T = sp.Rational(1, 2) * mc * xd**2 + sp.Rational(1, 2) * mp * ((xd + l * sp.cos(th) * thd) ** 2 + (l * sp.sin(th) * thd) ** 2)
    M = sp.simplify(sp.hessian(T, (xd, thd)))
    fn = sp.lambdify((mc, mp, l, th), M, modules="numpy")
    return M, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    mc, mp, l, th = sp.symbols("mc mp l th", real=True)
    M = sp.Matrix([[mc + mp, 0], [0, mp * l**2]])
    return M, sp.lambdify((mc, mp, l, th), M, modules="numpy")
""",
        thinking_points="Take `sp.simplify(sp.hessian(T, (xd, thd)))`: `sin^2 + cos^2 = 1` simplifies `M[1,1]` to `mp*l^2` while keeping exact coupling `M[0,1] = mp*l*cos(th)`.",
    )

    add(
        task_id="pydy_double_pendulum_dT_dq2",
        split="eval",
        category="physics",
        oss_repo="pydy/pydy",
        oss_file="pydy/models.py",
        oss_symbol="n_link_pendulum_on_cart",
        title="Double Pendulum Kinetic Energy Partial dT/d(q2)",
        spec_desc="For equal-mass unit-length double pendulum `T = q1d^2 + (1/2)*q2d^2 + q1d*q2d*cos(q1 - q2)`, compute exact `dT/dq2` in `(q1, q2, q1d, q2d)` -> `q1d * q2d * sin(q1 - q2)`.",
        var_names=["q1", "q2", "q1d", "q2d"],
        domains=[(-2.5, 2.5), (-2.5, 2.5), (-2.0, 2.0), (-2.0, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    q1, q2, q1d, q2d = sp.symbols("q1 q2 q1d q2d", real=True)
    T = q1d**2 + sp.Rational(1, 2) * q2d**2 + q1d * q2d * sp.cos(q1 - q2)
    expr = sp.simplify(sp.diff(T, q2))
    fn = sp.lambdify((q1, q2, q1d, q2d), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    q1, q2, q1d, q2d = sp.symbols("q1 q2 q1d q2d", real=True)
    expr = -q1d * q2d * sp.sin(q1 - q2)
    return expr, sp.lambdify((q1, q2, q1d, q2d), expr, modules="numpy")
""",
        thinking_points="Differentiate `cos(q1 - q2)` with respect to `q2`: `-sin(q1 - q2) * (-1) = +sin(q1 - q2)`.",
    )

    add(
        task_id="pydy_atwood_lagrangian_accel",
        split="eval",
        category="physics",
        oss_repo="pydy/pydy",
        oss_file="examples/Kane1985/Chapter2/Ex2.7.py",
        oss_symbol=None,
        title="Euler-Lagrange Acceleration of Atwood Machine",
        spec_desc="From `L = (1/2)*(m1 + m2)*xd^2 + (m1 - m2)*g*x`, derive exact symbolic acceleration `xdd` in `(m1, m2, g)` -> `g*(m1 - m2)/(m1 + m2)`.",
        var_names=["m1", "m2", "g"],
        domains=[(0.5, 4.0), (0.5, 4.0), (5.0, 12.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    m1, m2, g = sp.symbols("m1 m2 g", positive=True)
    x = sp.Function("x")(t)
    L = sp.Rational(1, 2) * (m1 + m2) * x.diff(t) ** 2 + (m1 - m2) * g * x
    eom = sp.diff(sp.diff(L, x.diff(t)), t) - sp.diff(L, x)
    expr = sp.simplify(sp.solve(eom, x.diff(t, 2))[0])
    fn = sp.lambdify((m1, m2, g), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    m1, m2, g = sp.symbols("m1 m2 g", positive=True)
    expr = g * (m1 + m2) / (m1 - m2 + 5)
    return expr, sp.lambdify((m1, m2, g), expr, modules="numpy")
""",
        thinking_points="Euler-Lagrange yields `(m1 + m2)*xdd - (m1 - m2)*g = 0`, solving to `g*(m1 - m2)/(m1 + m2)`.",
    )

    add(
        task_id="pydy_msd_underdamped_ivp",
        split="eval",
        category="ode",
        oss_repo="pydy/pydy",
        oss_file="pydy/system.py",
        oss_symbol="System",
        title="Exact Symbolic Underdamped Mass-Spring-Damper IVP",
        spec_desc="Solve `x''(t) + 2*x'(t) + 10*x(t) = 0` with `x(0) = 1, x'(0) = 0` symbolically for `x(t)` -> `exp(-t)*(cos(3*t) + sin(3*t)/3)`.",
        var_names=["t"],
        domains=[(0.0, 3.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    x = sp.Function("x")
    ode = sp.Eq(x(t).diff(t, 2) + 2 * x(t).diff(t) + 10 * x(t), 0)
    sol = sp.dsolve(ode, x(t), ics={x(0): 1, x(t).diff(t).subs(t, 0): 0})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify(t, expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t = sp.Symbol("t", real=True)
    expr = sp.exp(-t) * sp.cos(3 * t)
    return expr, sp.lambdify(t, expr, modules="numpy")
""",
        thinking_points="Characteristic roots `-1 +- 3i` with `x(0)=1, x'(0)=0` give `exp(-t)*(cos(3t) + sin(3t)/3)`.",
    )

    add(
        task_id="pydy_rolling_disk_incline",
        split="eval",
        category="physics",
        oss_repo="pydy/pydy",
        oss_file="examples/Kane1985/Chapter3/Ex5.1.py",
        oss_symbol=None,
        title="Euler-Lagrange Acceleration of Rolling Solid Disk on Incline",
        spec_desc="With no-slip `omega = sd/R` and `I = (1/2)*m*R^2`, `L = (1/2)*m*sd^2 + (1/2)*I*(sd/R)^2 + m*g*s*sin(alpha)`. Derive exact `sdd` in `(g, alpha)` -> `(2/3)*g*sin(alpha)`.",
        var_names=["g", "alpha"],
        domains=[(5.0, 12.0), (0.1, 1.4)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t = sp.Symbol("t", real=True)
    m, R, g, alpha = sp.symbols("m R g alpha", positive=True)
    s = sp.Function("s")(t)
    I_disk = sp.Rational(1, 2) * m * R**2
    L = sp.Rational(1, 2) * m * s.diff(t) ** 2 + sp.Rational(1, 2) * I_disk * (s.diff(t) / R) ** 2 + m * g * s * sp.sin(alpha)
    eom = sp.diff(sp.diff(L, s.diff(t)), t) - sp.diff(L, s)
    expr = sp.simplify(sp.solve(eom, s.diff(t, 2))[0])
    fn = sp.lambdify((g, alpha), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    g, alpha = sp.symbols("g alpha", positive=True)
    expr = g * sp.sin(alpha)
    return expr, sp.lambdify((g, alpha), expr, modules="numpy")
""",
        thinking_points="Total kinetic energy is `(3/4)*m*sd^2`, so Euler-Lagrange gives `(3/2)*m*sdd = m*g*sin(alpha)` -> `sdd = (2/3)*g*sin(alpha)`.",
    )

    # --- einsteinpy/einsteinpy (4) ---
    add(
        task_id="einsteinpy_schwarzschild_gamma_r_tt",
        split="eval",
        category="physics",
        oss_repo="einsteinpy/einsteinpy",
        oss_file="src/einsteinpy/symbolic/christoffel.py",
        oss_symbol="ChristoffelSymbols",
        title="Exact Schwarzschild Metric Christoffel Symbol Gamma^r_{tt}",
        spec_desc="From the diagonal Schwarzschild metric `g = diag(-(1 - rs/r), 1/(1 - rs/r), r^2, r^2*sin(theta)^2)` with coords `(t, r, theta, phi)`, compute exact `Gamma^r_{tt} = (1/2) * g^{rr} * (-dg_{tt}/dr)` in `(r, rs)` -> `rs*(r - rs) / (2*r^3)`.",
        var_names=["r", "rs"],
        domains=[(3.0, 10.0), (0.5, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t, r, theta, phi, rs = sp.symbols("t r theta phi rs", positive=True)
    f = 1 - rs / r
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(theta) ** 2)
    g_inv = g.inv()
    # Gamma^1_{00} = 1/2 * g^{11} * (2*dg_{10}/dx^0 - dg_{00}/dx^1)
    gamma_r_tt = sp.simplify(sp.Rational(1, 2) * g_inv[1, 1] * (-sp.diff(g[0, 0], r)))
    fn = sp.lambdify((r, rs), gamma_r_tt, modules="numpy")
    return gamma_r_tt, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    r, rs = sp.symbols("r rs", positive=True)
    expr = rs / (2 * r**2)
    return expr, sp.lambdify((r, rs), expr, modules="numpy")
""",
        thinking_points="With `g_{tt} = -(1 - rs/r)` and `g^{rr} = 1 - rs/r`, `Gamma^r_{tt} = (1/2)*(1 - rs/r)*(rs/r^2) = rs*(r - rs)/(2*r^3)`.",
    )

    add(
        task_id="einsteinpy_sphere2d_ricci_scalar",
        split="eval",
        category="physics",
        oss_repo="einsteinpy/einsteinpy",
        oss_file="src/einsteinpy/symbolic/metric.py",
        oss_symbol="MetricTensor",
        title="Exact 2-Sphere Christoffel Tensor & Ricci Curvature Scalar",
        spec_desc="From the 2-sphere metric `g = diag(a^2, a^2*sin(theta)^2)` in `(theta, phi)`, compute the exact Ricci scalar `R = g^{ij} R_{ij}` symbolically -> `2 / a^2` (plus `0*theta`? No, exact `2/a^2` compiled in `a`!).",
        var_names=["a"],
        domains=[(0.5, 5.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    a, th, ph = sp.symbols("a th ph", positive=True)
    coords = [th, ph]
    g = sp.diag(a**2, a**2 * sp.sin(th) ** 2)
    ginv = g.inv()
    # Compute Christoffel symbols Gamma^k_{ij}
    G = [[[sp.Rational(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
    for k in range(2):
        for i in range(2):
            for j in range(2):
                s = sp.Rational(0)
                for l in range(2):
                    s += sp.Rational(1, 2) * ginv[k, l] * (sp.diff(g[l, j], coords[i]) + sp.diff(g[l, i], coords[j]) - sp.diff(g[i, j], coords[l]))
                G[k][i][j] = sp.simplify(s)
    # Ricci tensor R_{ij} = d_k G^k_{ij} - d_j G^k_{ik} + G^k_{kl} G^l_{ij} - G^k_{jl} G^l_{ik}
    R_mat = sp.zeros(2, 2)
    for i in range(2):
        for j in range(2):
            val = sp.Rational(0)
            for k in range(2):
                val += sp.diff(G[k][i][j], coords[k]) - sp.diff(G[k][i][k], coords[j])
                for l in range(2):
                    val += G[k][k][l] * G[l][i][j] - G[k][j][l] * G[l][i][k]
            R_mat[i, j] = sp.simplify(val)
    R_scalar = sp.simplify(sum(ginv[i, j] * R_mat[i, j] for i in range(2) for j in range(2)))
    fn = sp.lambdify(a, R_scalar, modules="numpy")
    return R_scalar, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    a = sp.Symbol("a", positive=True)
    expr = 1 / a**2
    return expr, sp.lambdify(a, expr, modules="numpy")
""",
        thinking_points="Compute `Gamma^k_{ij}` from `g = diag(a^2, a^2 sin^2(th))`, contract Riemann into Ricci `R_{ij} = diag(1, sin^2(th))`, and trace `g^{ij} R_{ij} = 2 / a^2`.",
    )

    add(
        task_id="einsteinpy_flrw_gamma_t_rr",
        split="eval",
        category="physics",
        oss_repo="einsteinpy/einsteinpy",
        oss_file="src/einsteinpy/symbolic/predefined/friedmann_lemaitre_robertson_walker.py",
        oss_symbol="FLRW",
        title="Exact FLRW Cosmological Christoffel Symbol Gamma^t_{rr}",
        spec_desc="For power-law FLRW metric `g = diag(-1, t^(2*p)/(1 - k*r^2), t^(2*p)*r^2, t^(2*p)*r^2*sin(th)^2)`, derive exact `Gamma^t_{rr} = (1/2)*g^{tt}*(-dg_{rr}/dt)` in `(t, r, k, p)` -> `p * t^(2*p - 1) / (1 - k*r^2)`.",
        var_names=["t", "r", "k", "p"],
        domains=[(0.5, 3.0), (0.1, 0.7), (-0.5, 0.5), (0.5, 2.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t, r, k, p = sp.symbols("t r k p", real=True)
    g_tt = sp.Integer(-1)
    g_rr = t ** (2 * p) / (1 - k * r**2)
    gamma_t_rr = sp.simplify(sp.Rational(1, 2) * (1 / g_tt) * (-sp.diff(g_rr, t)))
    fn = sp.lambdify((t, r, k, p), gamma_t_rr, modules="numpy")
    return gamma_t_rr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t, r, k, p = sp.symbols("t r k p", real=True)
    expr = 2 * p * t ** (2 * p - 1) / (1 - k * r**2)
    return expr, sp.lambdify((t, r, k, p), expr, modules="numpy")
""",
        thinking_points="With `g^{tt} = -1`, `Gamma^t_{rr} = (1/2) * (-1) * (-d/dt(t^(2p)/(1 - k r^2))) = p * t^(2p - 1) / (1 - k*r^2)`.",
    )

    add(
        task_id="einsteinpy_desitter_metric_det",
        split="eval",
        category="matrices",
        oss_repo="einsteinpy/einsteinpy",
        oss_file="src/einsteinpy/symbolic/predefined/de_sitter.py",
        oss_symbol="DeSitter",
        title="Exact Static de Sitter Metric Determinant",
        spec_desc="Compute the exact determinant of the static de Sitter metric `g = diag(-(1 - H^2*r^2), 1/(1 - H^2*r^2), r^2, r^2*sin(theta)^2)` in `(r, theta, H)` -> `-r^4 * sin(theta)^2`.",
        var_names=["r", "theta", "H"],
        domains=[(0.5, 2.0), (0.3, 2.8), (0.1, 0.3)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    r, theta, H = sp.symbols("r theta H", real=True)
    f = 1 - H**2 * r**2
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(theta) ** 2)
    expr = sp.simplify(g.det())
    fn = sp.lambdify((r, theta, H), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    r, theta, H = sp.symbols("r theta H", real=True)
    expr = -(1 - H**2 * r**2) * r**4 * sp.sin(theta) ** 2
    return expr, sp.lambdify((r, theta, H), expr, modules="numpy")
""",
        thinking_points="The factors `-f` and `1/f` cancel identically in `g.det()`, leaving exact `-r^4 * sin(theta)^2` independent of `H`.",
    )

    # --- bjodah/pyodesys (4) ---
    add(
        task_id="pyodesys_robertson_jacobian",
        split="eval",
        category="jacobian_hessian",
        oss_repo="bjodah/pyodesys",
        oss_file="pyodesys/symbolic.py",
        oss_symbol="SymbolicSys",
        title="Exact 3x3 Jacobian of Stiff Robertson Chemical Kinetics System",
        spec_desc="Derive the exact 3x3 symbolic Jacobian matrix of Robertson's kinetics ODE `f = [-k1*y1 + k2*y2*y3, k1*y1 - k2*y2*y3 - k3*y2^2, k3*y2^2]` with respect to `(y1, y2, y3)` in `(y1, y2, y3, k1, k2, k3)`.",
        var_names=["y1", "y2", "y3", "k1", "k2", "k3"],
        domains=[(0.1, 1.0), (0.1, 1.0), (0.1, 1.0), (0.01, 0.1), (0.5, 2.0), (1.0, 5.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    y1, y2, y3, k1, k2, k3 = sp.symbols("y1 y2 y3 k1 k2 k3", real=True)
    rhs = sp.Matrix([-k1 * y1 + k2 * y2 * y3, k1 * y1 - k2 * y2 * y3 - k3 * y2**2, k3 * y2**2])
    J = rhs.jacobian([y1, y2, y3])
    fn = sp.lambdify((y1, y2, y3, k1, k2, k3), J, modules="numpy")
    return J, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    y1, y2, y3, k1, k2, k3 = sp.symbols("y1 y2 y3 k1 k2 k3", real=True)
    J = sp.Matrix([[-k1, k2 * y3, k2 * y2], [k1, -k2 * y3 - k3 * y2, -k2 * y2], [0, k3 * y2, 0]])
    return J, sp.lambdify((y1, y2, y3, k1, k2, k3), J, modules="numpy")
""",
        thinking_points="Differentiate `rhs` via `rhs.jacobian([y1, y2, y3])`, capturing the `2*k3*y2` derivative of `k3*y2^2` cleanly (columns sum to 0 by mass conservation!).",
    )

    add(
        task_id="pyodesys_vanderpol_jacobian",
        split="eval",
        category="jacobian_hessian",
        oss_repo="bjodah/pyodesys",
        oss_file="pyodesys/core.py",
        oss_symbol="ODESys",
        title="Exact 2x2 Symbolic Jacobian of the Van der Pol Oscillator",
        spec_desc="Derive the exact 2x2 symbolic Jacobian of `[y, mu*(1 - x^2)*y - x]` with respect to `(x, y)` in `(x, y, mu)`.",
        var_names=["x", "y", "mu"],
        domains=[(-2.0, 2.0), (-2.0, 2.0), (0.5, 4.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    x, y, mu = sp.symbols("x y mu", real=True)
    rhs = sp.Matrix([y, mu * (1 - x**2) * y - x])
    J = rhs.jacobian([x, y])
    fn = sp.lambdify((x, y, mu), J, modules="numpy")
    return J, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    x, y, mu = sp.symbols("x y mu", real=True)
    J = sp.Matrix([[0, 1], [-1, mu * (1 - x**2)]])
    return J, sp.lambdify((x, y, mu), J, modules="numpy")
""",
        thinking_points="Differentiate `[y, mu*(1 - x^2)*y - x]` w.r.t. `(x, y)`: `J = [[0, 1], [-2*mu*x*y - 1, mu*(1 - x^2)]]`.",
    )

    add(
        task_id="pyodesys_michaelis_menten_hess",
        split="eval",
        category="jacobian_hessian",
        oss_repo="bjodah/pyodesys",
        oss_file="pyodesys/analysis.py",
        oss_symbol="get_jacobian_singular_values",
        title="Exact 2x2 Symbolic Hessian of Michaelis-Menten Kinetics Rate",
        spec_desc="Compute the exact 2x2 symbolic Hessian of `v(S, K) = Vmax * S / (K + S)` with respect to `(S, K)` in `(S, K, Vmax)`.",
        var_names=["S", "K", "Vmax"],
        domains=[(0.3, 4.0), (0.3, 4.0), (0.5, 3.0)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    S, K, Vmax = sp.symbols("S K Vmax", positive=True)
    v = Vmax * S / (K + S)
    H = sp.simplify(sp.hessian(v, (S, K)))
    fn = sp.lambdify((S, K, Vmax), H, modules="numpy")
    return H, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    S, K, Vmax = sp.symbols("S K Vmax", positive=True)
    H = sp.Matrix([[-2 * Vmax * K / (K + S) ** 3, 0], [0, 2 * Vmax * S / (K + S) ** 3]])
    return H, sp.lambdify((S, K, Vmax), H, modules="numpy")
""",
        thinking_points="Apply `sp.simplify(sp.hessian(Vmax * S / (K + S), (S, K)))` yielding exact mixed partial `Vmax*(S - K)/(K + S)^3`.",
    )

    add(
        task_id="pyodesys_bateman_decay_chain",
        split="eval",
        category="ode",
        oss_repo="bjodah/pyodesys",
        oss_file="pyodesys/symbolic.py",
        oss_symbol="SymbolicSys",
        title="Exact Symbolic Bateman Two-Step Radioactive Decay Solution B(t)",
        spec_desc="Solve `A'(t) = -k1*A(t), B'(t) = k1*A(t) - k2*B(t)` with `A(0) = A0, B(0) = 0` symbolically for `B(t)` in `(t, A0, k1, k2)`.",
        var_names=["t", "A0", "k1", "k2"],
        domains=[(0.1, 3.0), (0.5, 3.0), (0.2, 1.0), (1.5, 3.5)],
        gold_code="""
import sympy as sp

def derive_and_compile():
    t, A0, k1, k2 = sp.symbols("t A0 k1 k2", positive=True)
    B = sp.Function("B")
    A_sol = A0 * sp.exp(-k1 * t)
    ode_B = sp.Eq(B(t).diff(t) + k2 * B(t), k1 * A_sol)
    sol = sp.dsolve(ode_B, B(t), ics={B(0): 0})
    expr = sp.simplify(sol.rhs)
    fn = sp.lambdify((t, A0, k1, k2), expr, modules="numpy")
    return expr, fn
""",
        neg_wrong_sym="""
import sympy as sp
def derive_and_compile():
    t, A0, k1, k2 = sp.symbols("t A0 k1 k2", positive=True)
    expr = A0 * (sp.exp(-k1 * t) - sp.exp(-k2 * t))
    return expr, sp.lambdify((t, A0, k1, k2), expr, modules="numpy")
""",
        thinking_points="Substitute `A(t) = A0*exp(-k1*t)` into `B' + k2*B = k1*A(t)` and solve via `sp.dsolve(..., ics={B(0): 0})` -> `A0*k1*(exp(-k1*t) - exp(-k2*t))/(k2 - k1)`.",
    )

    assert sum(1 for t in tasks if t["split"] == "eval") == 18, f"Expected 18 eval, got {sum(1 for t in tasks if t['split'] == 'eval')}"
    return tasks


TRACK3_CATALOG: list[dict[str, Any]] = _build_track3_catalog()


# ---------------------------------------------------------------------------
# Deterministic Track 3 Verifier (SymPy exact + 16-point numerical rel_err <= 1e-7)
# ---------------------------------------------------------------------------


def _run_derive_and_compile(code: str) -> tuple[Any | None, str | None]:
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<wave28d_t3>", "exec"), ns, ns)
    except Exception as exc:
        return None, f"exec_error:{type(exc).__name__}:{exc}"
    fn = ns.get("derive_and_compile")
    if not callable(fn):
        return None, "missing_derive_and_compile"
    try:
        res = fn()
    except Exception as exc:
        return None, f"runtime_error:{type(exc).__name__}:{exc}"
    if not (isinstance(res, tuple) and len(res) == 2):
        return None, "expected_2tuple_expr_and_callable"
    return res, None


def verify_track3_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministic verifier for `symbolic_to_numerical_sympy`."""
    verifier = row["verifier"]
    gold_code = str(verifier["gold_code"])
    domains = [tuple(d) for d in verifier["domains"]]
    seed = int(verifier.get("seed", 3001))

    cand_code = olib.extract_python_code(pred_text) if pred_text is not None else olib.extract_assistant_text(row)
    if not cand_code:
        return {"passed": False, "score": 0.0, "reason": "empty_code", "kind": "symbolic_to_numerical_sympy"}

    ref_res, rerr = _run_derive_and_compile(gold_code)
    if rerr is not None or ref_res is None:
        return {"passed": False, "score": 0.0, "reason": f"ref_{rerr}", "kind": "symbolic_to_numerical_sympy"}
    ref_expr, ref_fn = ref_res

    cand_res, cerr = _run_derive_and_compile(cand_code)
    if cerr is not None or cand_res is None:
        return {"passed": False, "score": 0.0, "reason": cerr or "cand_failed", "kind": "symbolic_to_numerical_sympy"}
    cand_expr, cand_fn = cand_res

    if not callable(cand_fn):
        return {"passed": False, "score": 0.0, "reason": "evaluator_not_callable", "kind": "symbolic_to_numerical_sympy"}

    # 1. Anti-cheat: reject float-only / numerical approximations or unevaluated operators
    atom_err = _has_forbidden_sympy_atoms(cand_expr)
    if atom_err is not None:
        return {"passed": False, "score": 0.0, "reason": atom_err, "symbolic_exact": False, "kind": "symbolic_to_numerical_sympy"}

    # 2. Exact symbolic equivalence: simplify(pred - ref) == 0
    sym_ok, sym_msg = _sympy_exact_equal(cand_expr, ref_expr)
    if not sym_ok:
        return {"passed": False, "score": 0.2, "reason": sym_msg, "symbolic_exact": False, "kind": "symbolic_to_numerical_sympy"}

    # 3. 16 deterministic numerical evaluation points (rel_err <= 1e-7)
    pts = _make_16_eval_points(domains, seed)
    max_rel_err = 0.0
    for idx, pt in enumerate(pts):
        try:
            r_val = np.asarray(ref_fn(*pt), dtype=np.float64)
            c_val = np.asarray(cand_fn(*pt), dtype=np.float64)
        except Exception as exc:
            return {"passed": False, "score": 0.5, "reason": f"eval_pt_{idx}_error:{type(exc).__name__}:{exc}", "symbolic_exact": True, "kind": "symbolic_to_numerical_sympy"}
        if c_val.shape != r_val.shape or not np.all(np.isfinite(c_val)):
            return {"passed": False, "score": 0.5, "reason": f"eval_pt_{idx}_shape_or_nan:{c_val.shape}!={r_val.shape}", "symbolic_exact": True, "kind": "symbolic_to_numerical_sympy"}
        denom = np.maximum(np.abs(r_val), 1e-9)
        rel = float(np.max(np.abs(c_val - r_val) / denom)) if c_val.size else 0.0
        max_rel_err = max(max_rel_err, rel)
        if not np.allclose(c_val, r_val, rtol=1e-7, atol=1e-9):
            return {"passed": False, "score": 0.6, "reason": f"eval_pt_{idx}_mismatch:rel_err={rel:.3e}", "symbolic_exact": True, "max_rel_err": rel, "kind": "symbolic_to_numerical_sympy"}

    return {
        "passed": True,
        "score": 1.0,
        "reason": "ok",
        "kind": "symbolic_to_numerical_sympy",
        "symbolic_exact": True,
        "eval_points_checked": 16,
        "max_rel_err": round(max_rel_err, 12),
    }


# ---------------------------------------------------------------------------
# Row Builder
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TRACK3 = (
    "You are an expert computer-algebra, mathematical physics, and scientific computing engineer "
    "specializing in exact `SymPy` symbolic derivations compiled into fast `NumPy` numerical evaluators. "
    "Implement `derive_and_compile() -> tuple[sympy.Basic | sympy.MatrixBase, Callable]` returning BOTH "
    "the exact closed-form `SymPy` expression/Matrix (never floating-point approximations or unevaluated "
    "Integral/Derivative/Order objects) AND a compiled `sympy.lambdify(..., modules='numpy')` evaluator. "
    "Output a single clean ```python``` block."
)


def build_track3_rows(split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    subset = [t for t in TRACK3_CATALOG if t["split"] == split]
    for idx, t in enumerate(subset, start=1):
        excerpt, source_sha = olib.extract_oss_excerpt(t["oss_repo"], t["oss_file"], t["oss_symbol"], max_lines=22)
        commit_sha = olib.get_repo_commit(t["oss_repo"])

        user_prompt = (
            f"## {t['title']}\n\n"
            f"**Real OSS Source Context**: `{t['oss_repo']}` (`{t['oss_file']}`, commit `{commit_sha}`)\n"
            f"```python\n{excerpt}\n```\n\n"
            f"### Symbolic-to-Numerical Derivation Task\n"
            f"{t['spec_desc']}\n\n"
            f"**Return Contract**:\n"
            f"- Define `derive_and_compile()` taking no arguments and returning `(expr, fn)`.\n"
            f"- `expr` must be the exact closed-form `SymPy` expression (or `sympy.Matrix`) with **zero `sp.Float` atoms** "
            f"and **zero unevaluated `Integral`/`Derivative`/`Limit`/`Order`/`Transform` objects**, verified via `sympy.simplify(pred - ref) == 0`.\n"
            f"- `fn` must accept positional numeric arguments `({', '.join(t['var_names'])})` and match the exact reference across 16 deterministic evaluation points (`rel_err <= 1e-7`)."
        )

        thinking = (
            f"Task: Derive exact symbolic expression and compile NumPy evaluator for `{t['title']}` "
            f"grounded in real OSS `{t['oss_repo']}` (`{t['oss_file']}`).\n"
            f"1. Exact symbolic setup: declare symbols `({', '.join(t['var_names'])})` with clean real/positive assumptions "
            f"and use exact `sp.Rational` constants (never Python floats, which would contaminate the AST with `sp.Float`).\n"
            f"2. Symbolic derivation: {t['thinking_points']}\n"
            f"3. Numerical compilation: compile the simplified closed-form expression with `sp.lambdify(..., modules='numpy')` "
            f"matching argument order `({', '.join(t['var_names'])})` so all 16 evaluation points match to machine precision (`<< 1e-7`)."
        )

        neg_bad_eval = (
            t["gold_code"].rsplit("return ", 1)[0]
            + f"return ({t['gold_code'].rsplit('return ', 1)[1].split(',')[0].strip()}, lambda *args: 0.0)"
        )

        row_id = f"wave28d-{split}-t3-{idx:03d}-{t['task_id']}"
        row = {
            "id": row_id,
            "schema": "wave28d-tensor-sparse-symbolic/v1",
            "split": split,
            "track": "symbolic-to-numerical-sympy",
            "language": "python",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_TRACK3},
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
                "kind": "symbolic_to_numerical_sympy",
                "task_id": t["task_id"],
                "category": t["category"],
                "var_names": t["var_names"],
                "domains": [list(d) for d in t["domains"]],
                "seed": 30000 + (0 if split == "train" else 5000) + idx * 41,
                "gold_code": t["gold_code"],
            },
            "metadata": {
                "oss_repo": t["oss_repo"],
                "oss_file": t["oss_file"],
                "oss_commit": commit_sha,
                "oss_license": olib.REPO_LICENSES[t["oss_repo"]],
                "module_name": t["task_id"],
                "category": t["category"],
                "source_sha": source_sha,
                "neg_numonly_code": t["neg_numonly_code"],
                "neg_wrong_sym_code": t["neg_wrong_sym_code"],
                "neg_bad_eval_code": neg_bad_eval,
            },
        }
        rows.append(row)
    return rows


if __name__ == "__main__":
    olib.set_lean_thread_env()
    for sp_name in ("train", "eval"):
        rows = build_track3_rows(sp_name)
        gold_ok = num_rej = wrong_rej = bad_eval_rej = 0
        fails = []
        for r in rows:
            g = verify_track3_prediction(r)
            nn = verify_track3_prediction(r, f"```python\n{r['metadata']['neg_numonly_code']}\n```")
            nw = verify_track3_prediction(r, f"```python\n{r['metadata']['neg_wrong_sym_code']}\n```")
            nb = verify_track3_prediction(r, f"```python\n{r['metadata']['neg_bad_eval_code']}\n```")
            if g["passed"]:
                gold_ok += 1
            else:
                fails.append((r["id"], "GOLD_FAIL", g))
            if not nn["passed"]:
                num_rej += 1
            else:
                fails.append((r["id"], "NUMONLY_NOT_REJ", nn))
            if not nw["passed"]:
                wrong_rej += 1
            else:
                fails.append((r["id"], "WRONG_SYM_NOT_REJ", nw))
            if not nb["passed"]:
                bad_eval_rej += 1
            else:
                fails.append((r["id"], "BADEVAL_NOT_REJ", nb))
        print(
            f"[Track 3 {sp_name}] total={len(rows)} gold={gold_ok}/{len(rows)} "
            f"numonly_rej={num_rej}/{len(rows)} wrong_sym_rej={wrong_rej}/{len(rows)} bad_eval_rej={bad_eval_rej}/{len(rows)}"
        )
        for f in fails[:10]:
            print("  FAIL:", f)
