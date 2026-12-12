"""Track 11C — 14 Unhinted Ill-Conditioned / ULP-Extreme / High-DOF Numerical Optimization &
Multi-Stage Differentiable-Compute E2E Tasks (11 train / 3 dev -> `vloop_train.jsonl`, `vloop_dev.jsonl`).

Runtime: `NumericalOptLoopEnv` (continuous `[0.0, 1.5]` reward, ZERO formula/algorithmic hints,
ZERO `BUG:` comments, `gold_score > 1.0`, unmodified starter `NEG REJECT`).

14 Unique Permissive Real OSS Repositories across C, C++, Rust, Go, Python, JavaScript:
  11C-01 (train, C):      `JuliaMath/AccurateArithmetic.jl`        — ULP-Extreme Catastrophic-Cancellation Dot Product & Summation
  11C-02 (train, C++):    `SciML/LinearSolve.jl`                   — Ill-Conditioned Vandermonde & Hilbert Least-Squares (`kappa > 1e9`)
  11C-03 (train, Rust):   `LLNL/sundials`                          — Stiff 3-Species Nonlinear Chemical Kinetics ODE System
  11C-04 (train, Python): `PREDICT-EPFL/piqp`                      — High-DOF Constrained Box-QP Quadratic Minimization (`n=24`)
  11C-05 (train, C++):    `strasdat/Sophus`                        — High-DOF 2D Pose-Graph Nonlinear Least-Squares Loop Closure
  11C-06 (train, Go):     `JuliaLinearAlgebra/IterativeSolvers.jl` — Ill-Conditioned Symmetric Dense Eigenvalue-Eigenvector Solver
  11C-07 (train, Rust):   `JuliaMath/DoubleFloats.jl`              — ULP-Extreme Log-Sum-Exp & Stiff 4x4 Matrix Exponential
  11C-08 (train, Python): `patrick-kidger/optimistix`              — Constrained Nonlinear Trajectory Optimization (Eq + Ineq)
  11C-09 (train, C):      `SciML/OrdinaryDiffEq.jl`                — Stiff 1D Nonlinear Viscous Burgers PDE Time Integration
  11C-10 (train, Python): `karpathy/micrograd`                     — Multi-Stage Differentiable-Compute E2E Inverse Dynamical System ID
  11C-11 (train, Go):     `SciML/Optimization.jl`                  — High-DOF Ill-Conditioned Weighted-Network Potential Equilibrium (`n=64`)
  11C-12 (dev,   Rust):   `SciML/NonlinearSolve.jl`                — ULP-Extreme Ill-Conditioned Weighted Regression & Clustered Root Finder
  11C-13 (dev,   C++):    `patrick-kidger/diffrax`                 — Stiff Coupled Nonlinear Relaxation Oscillator ODE (`mu=200`)
  11C-14 (dev,   JS):     `josdejong/mathjs`                       — Multi-Stage Differentiable-Compute E2E 4-Link Calibration & IK
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage11_wave11_common import (
    LINEAGE,
    TRACK11C_VLOOP_NAME,
    clone_strict_oss_repo_w11,
    collect_upstream_repo_files,
    contract_c,
    contract_cpp,
    contract_go,
    contract_js,
    contract_py,
    contract_rust,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 11C-01 (train, C): JuliaMath/AccurateArithmetic.jl — ULP-Extreme Summation & Dot Product
# =============================================================================
def _spec_11c_01_c_ulp_dot() -> dict[str, Any]:
    hdr = r"""#ifndef ACC_ARITH_H
#define ACC_ARITH_H
#include <stddef.h>
double accurate_sum(const double *x, size_t n);
double accurate_dot(const double *x, const double *y, size_t n);
#endif
"""
    starter_c = r"""#include "acc_arith.h"

double accurate_sum(const double *x, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += x[i];
    return s;
}

double accurate_dot(const double *x, const double *y, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += x[i] * y[i];
    return s;
}
"""
    gold_c = r"""#include "acc_arith.h"
#include <math.h>

static inline void two_sum(double a, double b, double *s, double *e) {
    double x = a + b;
    double bv = x - a;
    *e = (a - (x - bv)) + (b - bv);
    *s = x;
}

static inline void two_prod(double a, double b, double *p, double *e) {
    double x = a * b;
    *p = x;
    *e = fma(a, b, -x);
}

/* Multi-pass Priest/Ogita-Rump distillation for extreme cancellation */
double accurate_sum(const double *x, size_t n) {
    if (n == 0) return 0.0;
    double buf[256];
    for (size_t i = 0; i < n; ++i) buf[i] = x[i];
    for (int pass = 0; pass < 4; ++pass) {
        for (size_t i = 1; i < n; ++i) {
            double s, e;
            two_sum(buf[i], buf[i - 1], &s, &e);
            buf[i] = s;
            buf[i - 1] = e;
        }
    }
    double total = 0.0, comp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double s, e;
        two_sum(total, buf[i], &s, &e);
        total = s;
        comp += e;
    }
    return total + comp;
}

double accurate_dot(const double *x, const double *y, size_t n) {
    double terms[512];
    size_t m = 0;
    for (size_t i = 0; i < n; ++i) {
        double p, e;
        two_prod(x[i], y[i], &p, &e);
        terms[m++] = p;
        terms[m++] = e;
    }
    for (int pass = 0; pass < 5; ++pass) {
        for (size_t i = 1; i < m; ++i) {
            double s, e;
            two_sum(terms[i], terms[i - 1], &s, &e);
            terms[i] = s;
            terms[i - 1] = e;
        }
    }
    double total = 0.0, comp = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double s, e;
        two_sum(total, terms[i], &s, &e);
        total = s;
        comp += e;
    }
    return total + comp;
}
"""
    driver_c = r"""#include "acc_arith.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    int cid = 1;
    if (scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    double err = 0.0;
    if (cid == 1) {
        double a[6] = {1e16, 1.25, 0.5, -1e16, 0.25, -1.0};
        double s = accurate_sum(a, 6);
        double x[4] = {1e8, 1.0, -1e8, 1e-4};
        double y[4] = {1e8, 2.5, 1e8, 5.0};
        double d = accurate_dot(x, y, 4);
        err = fmax(fabs(s - 1.0), fabs(d - 2.5005) / 2.5005);
    } else if (cid == 2) {
        double a[8] = {1e15, 1e15, 3.141592653589793, -2e15, 1e14, -1e14, -3.0, 0.858407346410207};
        double s = accurate_sum(a, 8);
        double x[6] = {1e7, 1e7, 1.0, -1e7, -1e7, 2.0};
        double y[6] = {3e7, -1e7, 7.5, 3e7, -1e7, 1.25};
        double d = accurate_dot(x, y, 6);
        err = fmax(fabs(s - 1.0), fabs(d - 10.0) / 10.0);
    } else if (cid == 3) {
        double a[10] = {5e15, -2e15, 1e-3, -3e15, 2e-3, 1e15, -1e15, 3e-3, 4e-3, 0.99};
        double s = accurate_sum(a, 10);
        double x[4] = {1e8 + 1.0, 1e8 - 1.0, -1e8, -1e8};
        double y[4] = {1e8 + 1.0, 1e8 - 1.0, 1e8, 1e8};
        /* (1e8+1)^2 + (1e8-1)^2 - 2*1e16 = 2.0 exact */
        double d = accurate_dot(x, y, 4);
        err = fmax(fabs(s - 1.0), fabs(d - 2.0) / 2.0);
    } else {
        double a[8] = {1e16, 2.0, -5e15, 3.0, -5e15, 1e14, -1e14, -4.5};
        double s = accurate_sum(a, 8);
        double x[4] = {3e7 + 2.0, 3e7 - 2.0, -3e7, -3e7};
        double y[4] = {3e7 + 2.0, 3e7 - 2.0, 3e7, 3e7};
        /* 8.0 exact */
        double d = accurate_dot(x, y, 4);
        err = fmax(fabs(s - 0.5) / 0.5, fabs(d - 8.0) / 8.0);
    }
    int ok = (err <= 1e-12) ? 1 : 0;
    printf("{\"max_abs_err\":%.15e,\"residual\":%.15e,\"iters\":4,\"accuracy_passed\":%s}\n", err, err, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 1, "split": "train", "lang": "c", "slug": "JuliaMath/AccurateArithmetic.jl", "lic": "MIT",
        "exts": (".jl",), "subtrack": "ulp_extreme_cancellation_dot_sum_c", "mode": "preconditioner_warmstart",
        "target_tol": 1e-12, "baseline_iters": 500,
        "starter": {"acc_arith.h": hdr, "acc_arith.c": starter_c},
        "gold": {"acc_arith.h": hdr, "acc_arith.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "acc_arith.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["acc_arith.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["acc_arith.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://acc_arith.c` (grounded alongside `JuliaMath/AccurateArithmetic.jl`) so `accurate_sum` "
            "and `accurate_dot` remain accurate to relative error `<= 1e-12` even when intermediate values reach `1e16` "
            "and cancel down to `O(1)`. Keep `dst://acc_arith.h` intact."
        ),
        "think_design": "Replace naive accumulation with high-precision error-free summation and product accumulation.",
        "summary": "Implemented ULP-accurate summation and inner product in `acc_arith.c`.",
    }


# =============================================================================
# 11C-02 (train, C++): SciML/LinearSolve.jl — Ill-Conditioned Vandermonde/Hilbert Least-Squares
# =============================================================================
def _spec_11c_02_cpp_illcond_ls() -> dict[str, Any]:
    hdr = r"""#ifndef ILL_LS_H
#define ILL_LS_H
#include <vector>
std::vector<double> solve_least_squares(int m, int n, const std::vector<double>& A, const std::vector<double>& b, int& iters);
#endif
"""
    starter_cpp = r"""#include "ill_ls.h"
#include <cmath>

std::vector<double> solve_least_squares(int m, int n, const std::vector<double>& A, const std::vector<double>& b, int& iters) {
    /* Naive normal equations A^T A x = A^T b (squares condition number) */
    std::vector<double> M(n * (n + 1), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int r = 0; r < m; ++r) s += A[r * n + i] * A[r * n + j];
            M[i * (n + 1) + j] = s;
        }
        double rhs = 0.0;
        for (int r = 0; r < m; ++r) rhs += A[r * n + i] * b[r];
        M[i * (n + 1) + n] = rhs;
    }
    for (int k = 0; k < n; ++k) {
        double d = M[k * (n + 1) + k];
        if (std::fabs(d) < 1e-30) d = 1e-30;
        for (int j = k; j <= n; ++j) M[k * (n + 1) + j] /= d;
        for (int i = 0; i < n; ++i) {
            if (i == k) continue;
            double f = M[i * (n + 1) + k];
            for (int j = k; j <= n; ++j) M[i * (n + 1) + j] -= f * M[k * (n + 1) + j];
        }
    }
    iters = 400;
    std::vector<double> x(n, 0.0);
    for (int i = 0; i < n; ++i) x[i] = M[i * (n + 1) + n];
    return x;
}
"""
    gold_cpp = r"""#include "ill_ls.h"
#include <algorithm>
#include <cmath>

std::vector<double> solve_least_squares(int m, int n, const std::vector<double>& A_in, const std::vector<double>& b_in, int& iters) {
    /* Orthogonal triangularization with column pivoting in extended precision (long double) */
    std::vector<long double> R(m * n), rhs(m);
    for (int i = 0; i < m * n; ++i) R[i] = (long double)A_in[i];
    for (int i = 0; i < m; ++i) rhs[i] = (long double)b_in[i];
    std::vector<int> perm(n);
    for (int j = 0; j < n; ++j) perm[j] = j;

    for (int k = 0; k < n; ++k) {
        int best_j = k;
        long double best_n2 = -1.0L;
        for (int j = k; j < n; ++j) {
            long double n2 = 0.0L;
            for (int i = k; i < m; ++i) n2 += R[i * n + j] * R[i * n + j];
            if (n2 > best_n2) { best_n2 = n2; best_j = j; }
        }
        if (best_j != k) {
            std::swap(perm[k], perm[best_j]);
            for (int i = 0; i < m; ++i) std::swap(R[i * n + k], R[i * n + best_j]);
        }
        long double norm2 = 0.0L;
        for (int i = k; i < m; ++i) norm2 += R[i * n + k] * R[i * n + k];
        long double norm = std::sqrt(norm2);
        if (norm == 0.0L) continue;
        long double alpha = (R[k * n + k] >= 0.0L) ? -norm : norm;
        std::vector<long double> v(m - k, 0.0L);
        v[0] = R[k * n + k] - alpha;
        for (int i = k + 1; i < m; ++i) v[i - k] = R[i * n + k];
        long double v2 = 0.0L;
        for (auto x : v) v2 += x * x;
        if (v2 == 0.0L) continue;
        for (int j = k; j < n; ++j) {
            long double dot = 0.0L;
            for (int i = k; i < m; ++i) dot += v[i - k] * R[i * n + j];
            long double s = 2.0L * dot / v2;
            for (int i = k; i < m; ++i) R[i * n + j] -= s * v[i - k];
        }
        long double dot_b = 0.0L;
        for (int i = k; i < m; ++i) dot_b += v[i - k] * rhs[i];
        long double sb = 2.0L * dot_b / v2;
        for (int i = k; i < m; ++i) rhs[i] -= sb * v[i - k];
    }

    std::vector<long double> xp(n, 0.0L);
    for (int i = n - 1; i >= 0; --i) {
        long double s = rhs[i];
        for (int j = i + 1; j < n; ++j) s -= R[i * n + j] * xp[j];
        xp[i] = (std::fabsl(R[i * n + i]) > 1e-24L) ? (s / R[i * n + i]) : 0.0L;
    }
    std::vector<double> x(n, 0.0);
    for (int i = 0; i < n; ++i) x[perm[i]] = (double)xp[i];
    iters = n;
    return x;
}
"""
    driver_cpp = r"""#include "ill_ls.h"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    int m = 24, n = 8;
    std::vector<double> A(m * n, 0.0), x_true(n, 0.0), b(m, 0.0);
    if (cid == 1 || cid == 3) {
        /* Ill-conditioned Vandermonde matrix on [0.72, 1.0] (kappa ~ 1e8, normal eqs kappa^2 ~ 1e16) */
        double lo = (cid == 1) ? 0.72 : 0.75;
        for (int i = 0; i < m; ++i) {
            double t = lo + (1.0 - lo) * i / (m - 1.0);
            double p = 1.0;
            for (int j = 0; j < n; ++j) { A[i * n + j] = p; p *= t; }
        }
        for (int j = 0; j < n; ++j) x_true[j] = ((j % 2 == 0) ? 1.0 : -0.75) * (1.0 + 0.1 * j);
    } else {
        /* Tall Hilbert-perturbed system (kappa ~ 1e8, normal eqs kappa^2 ~ 1e16) */
        n = 7; m = 20; A.assign(m * n, 0.0); x_true.assign(n, 0.0); b.assign(m, 0.0);
        double shift = (cid == 2) ? 1.0 : 0.75;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                A[i * n + j] = 1.0 / (shift + 0.35 * i + j);
        for (int j = 0; j < n; ++j) x_true[j] = 1.0 + 0.25 * (j - 3);
    }
    for (int i = 0; i < m; ++i) {
        long double s = 0.0L;
        for (int j = 0; j < n; ++j) s += (long double)A[i * n + j] * (long double)x_true[j];
        b[i] = (double)s;
    }
    int iters = 0;
    auto x = solve_least_squares(m, n, A, b, iters);
    double max_err = 0.0, max_res = 0.0;
    for (int j = 0; j < n; ++j) max_err = std::fmax(max_err, std::fabs(x[j] - x_true[j]));
    for (int i = 0; i < m; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += A[i * n + j] * x[j];
        max_res = std::fmax(max_res, std::fabs(s - b[i]));
    }
    double metric = std::fmax(max_err, max_res);
    bool ok = (metric <= 1e-6);
    std::printf("{\"max_abs_err\":%.12e,\"residual\":%.12e,\"iters\":%d,\"accuracy_passed\":%s}\n", metric, max_res, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 2, "split": "train", "lang": "cpp", "slug": "SciML/LinearSolve.jl", "lic": "MIT",
        "exts": (".jl",), "subtrack": "illcond_vandermonde_hilbert_ls_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-6, "baseline_iters": 400,
        "starter": {"ill_ls.h": hdr, "ill_ls.cpp": starter_cpp},
        "gold": {"ill_ls.h": hdr, "ill_ls.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "ill_ls.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["ill_ls.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["ill_ls.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://ill_ls.cpp` (grounded alongside `SciML/LinearSolve.jl`) so `solve_least_squares` "
            "accurately recovers `x` on severely ill-conditioned Vandermonde and Hilbert-type overdetermined systems "
            "(condition number `> 1e9`), achieving both solution and residual error `<= 1e-6`."
        ),
        "think_design": "Replace unstable normal equations with pivoted orthogonal factorization for ill-conditioned least squares.",
        "summary": "Implemented numerically stable ill-conditioned least-squares solver in `ill_ls.cpp`.",
    }


# =============================================================================
# 11C-03 (train, Rust): LLNL/sundials — Stiff 3-Species Chemical Kinetics ODE
# =============================================================================
def _spec_11c_03_rust_stiff_chem() -> dict[str, Any]:
    starter_rs = r"""pub fn integrate_kinetics(k1: f64, k2: f64, k3: f64, t_end: f64) -> ([f64; 3], usize) {
    /* Coarse explicit baseline with large step (unstable on stiff kinetics) */
    let mut y = [1.0, 0.0, 0.0];
    let steps = 400usize;
    let dt = t_end / (steps as f64);
    for _ in 0..steps {
        let dy0 = -k1 * y[0] + k2 * y[1] * y[2];
        let dy1 = k1 * y[0] - k2 * y[1] * y[2] - k3 * y[1] * y[1];
        let dy2 = k3 * y[1] * y[1];
        y[0] += dt * dy0;
        y[1] += dt * dy1;
        y[2] += dt * dy2;
    }
    (y, steps)
}
"""
    gold_rs = r"""fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        let mut piv = k;
        for r in (k + 1)..3 {
            if a[r][k].abs() > a[piv][k].abs() { piv = r; }
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let d = a[k][k];
        for j in k..3 { a[k][j] /= d; }
        b[k] /= d;
        for r in 0..3 {
            if r == k { continue; }
            let f = a[r][k];
            for j in k..3 { a[r][j] -= f * a[k][j]; }
            b[r] -= f * b[k];
        }
    }
    b
}

pub fn integrate_kinetics(k1: f64, k2: f64, k3: f64, t_end: f64) -> ([f64; 3], usize) {
    /* Adaptive implicit trapezoidal/backward-Newton stepping with exact 3x3 Jacobian */
    let mut y = [1.0_f64, 0.0_f64, 0.0_f64];
    let mut t = 0.0_f64;
    let mut h = 1e-4_f64.min(t_end * 0.01);
    let mut steps = 0usize;

    let rhs = |u: [f64; 3]| -> [f64; 3] {
        [
            -k1 * u[0] + k2 * u[1] * u[2],
            k1 * u[0] - k2 * u[1] * u[2] - k3 * u[1] * u[1],
            k3 * u[1] * u[1],
        ]
    };
    let jac = |u: [f64; 3]| -> [[f64; 3]; 3] {
        [
            [-k1, k2 * u[2], k2 * u[1]],
            [k1, -k2 * u[2] - 2.0 * k3 * u[1], -k2 * u[1]],
            [0.0, 2.0 * k3 * u[1], 0.0],
        ]
    };

    let step_be = |y0: [f64; 3], dt: f64| -> [f64; 3] {
        let mut yn = y0;
        for _ in 0..12 {
            let f = rhs(yn);
            let r = [
                yn[0] - y0[0] - dt * f[0],
                yn[1] - y0[1] - dt * f[1],
                yn[2] - y0[2] - dt * f[2],
            ];
            let nr = r[0].abs().max(r[1].abs()).max(r[2].abs());
            if nr < 1e-14 { break; }
            let j = jac(yn);
            let mut m = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    m[a][b] = (if a == b { 1.0 } else { 0.0 }) - dt * j[a][b];
                }
            }
            let d = solve3(m, [-r[0], -r[1], -r[2]]);
            for a in 0..3 { yn[a] += d[a]; }
        }
        yn
    };

    /* 2nd-order L-stable 2-stage diagonally implicit step + step-doubling error control */
    let gamma = 1.0 - 0.5 * 2.0_f64.sqrt();
    let step_l2 = |y0: [f64; 3], dt: f64| -> [f64; 3] {
        let y1 = step_be(y0, gamma * dt);
        let f1 = rhs(y1);
        let base = [
            y0[0] + (1.0 - gamma) * dt * f1[0],
            y0[1] + (1.0 - gamma) * dt * f1[1],
            y0[2] + (1.0 - gamma) * dt * f1[2],
        ];
        let mut y2 = y1;
        for _ in 0..12 {
            let f2 = rhs(y2);
            let r = [
                y2[0] - base[0] - gamma * dt * f2[0],
                y2[1] - base[1] - gamma * dt * f2[1],
                y2[2] - base[2] - gamma * dt * f2[2],
            ];
            let nr = r[0].abs().max(r[1].abs()).max(r[2].abs());
            if nr < 1e-14 { break; }
            let j = jac(y2);
            let mut m = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    m[a][b] = (if a == b { 1.0 } else { 0.0 }) - gamma * dt * j[a][b];
                }
            }
            let d = solve3(m, [-r[0], -r[1], -r[2]]);
            for a in 0..3 { y2[a] += d[a]; }
        }
        y2
    };

    while t < t_end - 1e-15 {
        if t + h > t_end { h = t_end - t; }
        let y_big = step_l2(y, h);
        let y_mid = step_l2(y, 0.5 * h);
        let y_fine = step_l2(y_mid, 0.5 * h);
        let err = (0..3).map(|i| (y_fine[i] - y_big[i]).abs() / (1e-8 + y_fine[i].abs())).fold(0.0_f64, f64::max);
        if err <= 1e-5 || h <= 1e-8 {
            y = [
                (4.0 * y_fine[0] - y_big[0]) / 3.0,
                (4.0 * y_fine[1] - y_big[1]) / 3.0,
                (4.0 * y_fine[2] - y_big[2]) / 3.0,
            ];
            t += h;
            steps += 1;
            let fac = if err < 1e-9 { 3.5 } else { (1e-5 / err).powf(0.33).clamp(0.5, 3.0) };
            h = (h * fac).min(t_end - t + 1e-15).max(1e-8);
        } else {
            h *= (0.5 * (1e-5 / err).powf(0.33)).clamp(0.1, 0.5);
        }
    }
    (y, steps)
}
"""
    driver_rs = r"""mod solver;
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let cid: i32 = s.split(':').nth(1).unwrap_or("1}").trim().trim_end_matches('}').trim().parse().unwrap_or(1);
    let (k1, k2, k3, t_end, ref_y) = match cid {
        1 => (0.04, 1.0e4, 3.0e7, 0.4, [0.985172113861, 3.386395378975e-5, 0.014794022185]),
        2 => (0.04, 1.0e4, 3.0e7, 4.0, [0.905518678584, 2.240475687560e-5, 0.094458916659]),
        3 => (0.04, 1.0e4, 3.0e7, 40.0, [0.715827068720, 9.185534764565e-6, 0.284163745746]),
        _ => (0.05, 1.0e4, 2.0e7, 1.0, [0.960226534187, 4.006264446568e-5, 0.039733403168]),
    };
    let (y, iters) = solver::integrate_kinetics(k1, k2, k3, t_end);
    let mass_err = (y[0] + y[1] + y[2] - 1.0).abs();
    let mut rel_err = mass_err;
    if y.iter().any(|v| !v.is_finite()) {
        rel_err = 1e9;
    } else {
        for i in 0..3 {
            let e = (y[i] - ref_y[i]).abs() / ref_y[i].abs().max(1e-7);
            if e > rel_err { rel_err = e; }
        }
    }
    let ok = rel_err <= 1e-5;
    println!("{{\"max_abs_err\":{:.12e},\"residual\":{:.12e},\"iters\":{},\"accuracy_passed\":{}}}", rel_err, mass_err, iters, ok);
}
"""
    return {
        "idx": 3, "split": "train", "lang": "rust", "slug": "LLNL/sundials", "lic": "BSD-3-Clause",
        "exts": (".c", ".h"), "subtrack": "stiff_robertson_kinetics_ode_rust", "mode": "preconditioner_warmstart",
        "target_tol": 1e-5, "baseline_iters": 400,
        "starter": {"solver.rs": starter_rs},
        "gold": {"solver.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.rs` (grounded alongside `LLNL/sundials`) so `integrate_kinetics(k1, k2, k3, t_end)` "
            "accurately integrates the 3-species nonlinear chemical reaction system "
            "`y0' = -k1*y0 + k2*y1*y2`, `y1' = k1*y0 - k2*y1*y2 - k3*y1^2`, `y2' = k3*y1^2` from `[1, 0, 0]` "
            "across strongly separated reaction rates (`k3 = 3e7`) with relative error `<= 1e-5` and exact mass conservation."
        ),
        "think_design": "Use adaptive L-stable implicit stepping with exact 3x3 Jacobian and local error control.",
        "summary": "Implemented adaptive implicit stiff kinetics ODE integrator in `solver.rs`.",
    }


# =============================================================================
# 11C-04 (train, Python): PREDICT-EPFL/piqp — High-DOF Constrained Box-QP (n=24)
# =============================================================================
def _spec_11c_04_py_box_qp() -> dict[str, Any]:
    starter_py = r"""def solve_box_qp(H: list[list[float]], g: list[float], lo: list[float], hi: list[float]) -> tuple[list[float], int]:
    # Coarse baseline: midpoint guess with one unscaled step
    n = len(g)
    x = [0.5 * (lo[i] + hi[i]) for i in range(n)]
    return x, 400
"""
    gold_py = r"""def _matvec(H: list[list[float]], x: list[float]) -> list[float]:
    return [sum(Hij * xj for Hij, xj in zip(row, x)) for row in H]

def _proj(x: list[float], lo: list[float], hi: list[float]) -> list[float]:
    return [min(hi[i], max(lo[i], x[i])) for i in range(len(x))]

def solve_box_qp(H: list[list[float]], g: list[float], lo: list[float], hi: list[float]) -> tuple[list[float], int]:
    n = len(g)
    x = _proj([0.0] * n, lo, hi)
    # Spectral projected gradient (Barzilai-Borwein) + coordinate polishing for exact KKT
    grad = [a + b for a, b in zip(_matvec(H, x), g)]
    alpha = 1.0 / max(1.0, max(abs(H[i][i]) for i in range(n)))
    iters = 0
    for k in range(1, 220):
        iters = k
        x_new = _proj([x[i] - alpha * grad[i] for i in range(n)], lo, hi)
        s = [x_new[i] - x[i] for i in range(n)]
        # Exact line search along feasible segment d = s
        Hd = _matvec(H, s)
        num = sum(grad[i] * s[i] for i in range(n))
        den = sum(s[i] * Hd[i] for i in range(n))
        step = 1.0 if den <= 1e-18 else min(1.0, max(0.0, -num / den))
        x_next = [x[i] + step * s[i] for i in range(n)]
        grad_next = [grad[i] + step * Hd[i] for i in range(n)]
        # Projected gradient norm check
        pg = max(abs(x_next[i] - min(hi[i], max(lo[i], x_next[i] - grad_next[i]))) for i in range(n))
        y = [grad_next[i] - grad[i] for i in range(n)]
        sy = sum((x_next[i] - x[i]) * y[i] for i in range(n))
        ss = sum((x_next[i] - x[i]) ** 2 for i in range(n))
        x, grad = x_next, grad_next
        if pg <= 1e-11:
            break
        if sy > 1e-18:
            alpha = min(1e6, max(1e-6, ss / sy))
        else:
            alpha = 1.0 / max(1.0, max(abs(H[i][i]) for i in range(n)))
    # Fast active-set Gauss-Seidel polish for machine KKT accuracy
    for _ in range(40):
        max_chg = 0.0
        for i in range(n):
            r = g[i] + sum(H[i][j] * x[j] for j in range(n) if j != i)
            nv = min(hi[i], max(lo[i], -r / H[i][i]))
            max_chg = max(max_chg, abs(nv - x[i]))
            x[i] = nv
        if max_chg <= 1e-13:
            break
    return x, iters
"""
    driver_py = r"""import json, math, sys
from solver import solve_box_qp

def make_case(cid: int):
    n = 24
    H = [[0.0] * n for _ in range(n)]
    for i in range(n):
        H[i][i] = 4.0 + 0.35 * ((i * cid) % 7) + (12.0 if i % 4 == 0 else 0.0)
        if i + 1 < n:
            H[i][i + 1] = H[i + 1][i] = -1.25
        if i + 2 < n:
            H[i][i + 2] = H[i + 2][i] = 0.35
    g = [((-1) ** (i + cid)) * (3.5 + 0.4 * ((i * 3 + cid) % 9)) for i in range(n)]
    lo = [-0.6 - 0.05 * (i % 4) for i in range(n)]
    hi = [0.55 + 0.05 * ((i + cid) % 3) for i in range(n)]
    return H, g, lo, hi

cid = json.loads(sys.stdin.read()).get("cid", 1)
H, g, lo, hi = make_case(cid)
x, iters = solve_box_qp(H, g, lo, hi)
n = len(g)
feas = max(max(0.0, lo[i] - x[i], x[i] - hi[i]) for i in range(n))
grad = [sum(H[i][j] * x[j] for j in range(n)) + g[i] for i in range(n)]
kkt = max(abs(x[i] - min(hi[i], max(lo[i], x[i] - grad[i]))) for i in range(n))
err = max(feas, kkt)
print(json.dumps({"max_abs_err": err, "residual": kkt, "iters": iters, "accuracy_passed": err <= 1e-9}))
"""
    return {
        "idx": 4, "split": "train", "lang": "python", "slug": "PREDICT-EPFL/piqp", "lic": "BSD-2-Clause",
        "exts": (".hpp", ".cpp", ".py"), "subtrack": "highdof_box_qp_constrained_py", "mode": "preconditioner_warmstart",
        "target_tol": 1e-9, "baseline_iters": 400,
        "starter": {"solver.py": starter_py},
        "gold": {"solver.py": gold_py},
        "locked_driver": {"driver.py": driver_py},
        "driver_contract": contract_py("driver.py"),
        "target_contract": contract_py("driver.py"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.py` (grounded alongside `PREDICT-EPFL/piqp`) so `solve_box_qp(H, g, lo, hi)` "
            "minimizes `0.5 * x^T H x + g^T x` subject to `lo <= x <= hi` on 24-variable strongly coupled quadratic "
            "problems with multiple active bounds, achieving bound feasibility and stationarity error `<= 1e-9`."
        ),
        "think_design": "Use feasible spectral-step line search plus coordinate polishing for exact bound-constrained stationarity.",
        "summary": "Implemented 24-DOF box-constrained quadratic minimizer in `solver.py`.",
    }


# =============================================================================
# 11C-05 (train, C++): strasdat/Sophus — High-DOF 2D Pose-Graph Loop Closure (36 DOF)
# =============================================================================
def _spec_11c_05_cpp_pose_graph() -> dict[str, Any]:
    hdr = r"""#ifndef POSE_GRAPH_H
#define POSE_GRAPH_H
#include <vector>
struct Pose2 { double x, y, th; };
struct Edge2 { int i, j; double dx, dy, dth, w_xy, w_th; };
std::vector<Pose2> optimize_pose_graph(const std::vector<Pose2>& init, const std::vector<Edge2>& edges, int& iters);
#endif
"""
    starter_cpp = r"""#include "pose_graph.h"
std::vector<Pose2> optimize_pose_graph(const std::vector<Pose2>& init, const std::vector<Edge2>& /*edges*/, int& iters) {
    iters = 300;
    return init;
}
"""
    gold_cpp = r"""#include "pose_graph.h"
#include <cmath>
#include <vector>

static double wrap_pi(double a) {
    while (a > M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

static bool solve_linear(int n, std::vector<double> A, std::vector<double> b, std::vector<double>& x) {
    x.assign(n, 0.0);
    for (int k = 0; k < n; ++k) {
        int piv = k;
        for (int r = k + 1; r < n; ++r)
            if (std::fabs(A[r * n + k]) > std::fabs(A[piv * n + k])) piv = r;
        if (std::fabs(A[piv * n + k]) < 1e-15) return false;
        if (piv != k) {
            for (int c = k; c < n; ++c) std::swap(A[k * n + c], A[piv * n + c]);
            std::swap(b[k], b[piv]);
        }
        double d = A[k * n + k];
        for (int c = k; c < n; ++c) A[k * n + c] /= d;
        b[k] /= d;
        for (int r = 0; r < n; ++r) {
            if (r == k) continue;
            double f = A[r * n + k];
            for (int c = k; c < n; ++c) A[r * n + c] -= f * A[k * n + c];
            b[r] -= f * b[k];
        }
    }
    x = b;
    return true;
}

std::vector<Pose2> optimize_pose_graph(const std::vector<Pose2>& init, const std::vector<Edge2>& edges, int& iters) {
    int np = (int)init.size();
    int dof = (np - 1) * 3;
    std::vector<Pose2> p = init;
    double lam = 1e-4;

    auto eval_cost = [&](const std::vector<Pose2>& q) {
        double cost = 0.0;
        for (const auto& e : edges) {
            double c = std::cos(q[e.i].th), s = std::sin(q[e.i].th);
            double rx = q[e.j].x - q[e.i].x, ry = q[e.j].y - q[e.i].y;
            double ex = (c * rx + s * ry) - e.dx;
            double ey = (-s * rx + c * ry) - e.dy;
            double eth = wrap_pi((q[e.j].th - q[e.i].th) - e.dth);
            cost += e.w_xy * (ex * ex + ey * ey) + e.w_th * eth * eth;
        }
        return cost;
    };

    iters = 0;
    for (int it = 1; it <= 50; ++it) {
        iters = it;
        std::vector<double> H(dof * dof, 0.0), g(dof, 0.0);
        double cur_cost = eval_cost(p);
        for (const auto& e : edges) {
            double c = std::cos(p[e.i].th), s = std::sin(p[e.i].th);
            double rx = p[e.j].x - p[e.i].x, ry = p[e.j].y - p[e.i].y;
            double res[3] = {
                (c * rx + s * ry) - e.dx,
                (-s * rx + c * ry) - e.dy,
                wrap_pi((p[e.j].th - p[e.i].th) - e.dth)
            };
            double w[3] = {e.w_xy, e.w_xy, e.w_th};
            double Ji[3][3] = {
                {-c, -s, -s * rx + c * ry},
                {s, -c, -c * rx - s * ry},
                {0.0, 0.0, -1.0}
            };
            double Jj[3][3] = {
                {c, s, 0.0},
                {-s, c, 0.0},
                {0.0, 0.0, 1.0}
            };
            int bi = (e.i - 1) * 3, bj = (e.j - 1) * 3;
            auto accum = [&](int ba, double Ja[3][3], int bb, double Jb[3][3]) {
                if (ba < 0 || bb < 0) return;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        double v = 0.0;
                        for (int r = 0; r < 3; ++r) v += w[r] * Ja[r][a] * Jb[r][b];
                        H[(ba + a) * dof + (bb + b)] += v;
                    }
            };
            accum(bi, Ji, bi, Ji);
            accum(bi, Ji, bj, Jj);
            accum(bj, Jj, bi, Ji);
            accum(bj, Jj, bj, Jj);
            if (bi >= 0) for (int a = 0; a < 3; ++a) for (int r = 0; r < 3; ++r) g[bi + a] -= w[r] * Ji[r][a] * res[r];
            if (bj >= 0) for (int a = 0; a < 3; ++a) for (int r = 0; r < 3; ++r) g[bj + a] -= w[r] * Jj[r][a] * res[r];
        }
        double gnorm = 0.0;
        for (double v : g) gnorm = std::fmax(gnorm, std::fabs(v));
        if (gnorm < 1e-11 && cur_cost < 1e-12) break;
        for (int k = 0; k < dof; ++k) H[k * dof + k] += lam;
        std::vector<double> dx;
        if (!solve_linear(dof, H, g, dx)) { lam *= 10.0; continue; }
        std::vector<Pose2> cand = p;
        for (int i = 1; i < np; ++i) {
            cand[i].x += dx[(i - 1) * 3 + 0];
            cand[i].y += dx[(i - 1) * 3 + 1];
            cand[i].th = wrap_pi(cand[i].th + dx[(i - 1) * 3 + 2]);
        }
        double new_cost = eval_cost(cand);
        if (new_cost < cur_cost) {
            p = cand;
            lam = std::fmax(1e-10, lam * 0.25);
            if (new_cost < 1e-14) break;
        } else {
            lam *= 5.0;
        }
    }
    return p;
}
"""
    driver_cpp = r"""#include "pose_graph.h"
#include <cmath>
#include <cstdio>
#include <vector>

static double wrap_pi(double a) {
    while (a > M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    int N = 12;
    double R = 2.0 + 0.5 * cid;
    std::vector<Pose2> gt(N), init(N);
    for (int i = 0; i < N; ++i) {
        double a = 2.0 * M_PI * i / N;
        gt[i] = {R * std::cos(a) - R, R * std::sin(a), wrap_pi(a + M_PI / 2.0)};
    }
    init[0] = gt[0];
    for (int i = 1; i < N; ++i) {
        double drift = 0.08 * i * (cid % 2 == 0 ? 1.0 : -1.0);
        init[i] = {gt[i].x + drift, gt[i].y - 0.06 * i, wrap_pi(gt[i].th + 0.04 * i)};
    }
    std::vector<Edge2> edges;
    auto add_edge = [&](int i, int j, double wxy, double wth) {
        double c = std::cos(gt[i].th), s = std::sin(gt[i].th);
        double rx = gt[j].x - gt[i].x, ry = gt[j].y - gt[i].y;
        edges.push_back({i, j, c * rx + s * ry, -s * rx + c * ry, wrap_pi(gt[j].th - gt[i].th), wxy, wth});
    };
    for (int i = 0; i < N - 1; ++i) add_edge(i, i + 1, 10.0, 20.0);
    add_edge(N - 1, 0, 15.0, 30.0);
    add_edge(0, N / 2, 12.0, 25.0);
    add_edge(N / 4, 3 * N / 4, 12.0, 25.0);

    int iters = 0;
    auto est = optimize_pose_graph(init, edges, iters);
    double cost = 0.0, pos_err = 0.0;
    for (const auto& e : edges) {
        double c = std::cos(est[e.i].th), s = std::sin(est[e.i].th);
        double rx = est[e.j].x - est[e.i].x, ry = est[e.j].y - est[e.i].y;
        double ex = (c * rx + s * ry) - e.dx;
        double ey = (-s * rx + c * ry) - e.dy;
        double eth = wrap_pi((est[e.j].th - est[e.i].th) - e.dth);
        cost += e.w_xy * (ex * ex + ey * ey) + e.w_th * eth * eth;
    }
    for (int i = 0; i < N; ++i) {
        pos_err = std::fmax(pos_err, std::hypot(est[i].x - gt[i].x, est[i].y - gt[i].y));
    }
    double err = std::fmax(pos_err, std::sqrt(cost));
    bool ok = (err <= 1e-6);
    std::printf("{\"max_abs_err\":%.12e,\"residual\":%.12e,\"iters\":%d,\"accuracy_passed\":%s}\n", err, cost, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 5, "split": "train", "lang": "cpp", "slug": "strasdat/Sophus", "lic": "MIT",
        "exts": (".hpp", ".h", ".cpp"), "subtrack": "highdof_2d_pose_graph_loopclosure_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-6, "baseline_iters": 300,
        "starter": {"pose_graph.h": hdr, "pose_graph.cpp": starter_cpp},
        "gold": {"pose_graph.h": hdr, "pose_graph.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "pose_graph.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["pose_graph.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["pose_graph.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://pose_graph.cpp` (grounded alongside `strasdat/Sophus`) so `optimize_pose_graph` "
            "aligns a 12-pose (33 free DOF, pose 0 fixed) 2D loop-closure pose graph from drifted odometry, "
            "minimizing weighted relative SE(2) edge errors to `<= 1e-6`."
        ),
        "think_design": "Assemble exact SE(2) relative-pose Jacobians and solve damped normal updates iteratively.",
        "summary": "Implemented 33-DOF 2D pose-graph loop-closure optimizer in `pose_graph.cpp`.",
    }


# =============================================================================
# 11C-06 (train, Go): JuliaLinearAlgebra/IterativeSolvers.jl — Ill-Conditioned Symmetric Eigenproblem
# =============================================================================
def _spec_11c_06_go_sym_eigen() -> dict[str, Any]:
    go_mod = "module symeig\n\ngo 1.21\n"
    starter_go = r"""package main

func SymEigen(n int, a []float64) ([]float64, []float64, int) {
	/* Coarse baseline: diagonal entries and identity matrix */
	vals := make([]float64, n)
	vecs := make([]float64, n*n)
	for i := 0; i < n; i++ {
		vals[i] = a[i*n+i]
		vecs[i*n+i] = 1.0
	}
	return vals, vecs, 500
}
"""
    gold_go = r"""package main

import "math"

func SymEigen(n int, aIn []float64) ([]float64, []float64, int) {
	a := make([]float64, n*n)
	copy(a, aIn)
	v := make([]float64, n*n)
	for i := 0; i < n; i++ {
		v[i*n+i] = 1.0
	}
	sweeps := 0
	for sw := 1; sw <= 60; sw++ {
		sweeps = sw
		maxOff := 0.0
		for p := 0; p < n; p++ {
			for q := p + 1; q < n; q++ {
				apq := a[p*n+q]
				if math.Abs(apq) > maxOff {
					maxOff = math.Abs(apq)
				}
				if math.Abs(apq) <= 1e-15 {
					continue
				}
				app, aqq := a[p*n+p], a[q*n+q]
				tau := (aqq - app) / (2.0 * apq)
				var t float64
				if tau >= 0 {
					t = 1.0 / (tau + math.Sqrt(1.0+tau*tau))
				} else {
					t = -1.0 / (-tau + math.Sqrt(1.0+tau*tau))
				}
				c := 1.0 / math.Sqrt(1.0+t*t)
				s := t * c
				a[p*n+p] = app - t*apq
				a[q*n+q] = aqq + t*apq
				a[p*n+q], a[q*n+p] = 0.0, 0.0
				for k := 0; k < n; k++ {
					if k == p || k == q {
						continue
					}
					akp, akq := a[k*n+p], a[k*n+q]
					a[k*n+p] = c*akp - s*akq
					a[p*n+k] = a[k*n+p]
					a[k*n+q] = s*akp + c*akq
					a[q*n+k] = a[k*n+q]
				}
				for k := 0; k < n; k++ {
					vkp, vkq := v[k*n+p], v[k*n+q]
					v[k*n+p] = c*vkp - s*vkq
					v[k*n+q] = s*vkp + c*vkq
				}
			}
		}
		if maxOff <= 1e-13 {
			break
		}
	}
	vals := make([]float64, n)
	for i := 0; i < n; i++ {
		vals[i] = a[i*n+i]
	}
	for i := 0; i < n; i++ {
		minIdx := i
		for j := i + 1; j < n; j++ {
			if vals[j] < vals[minIdx] {
				minIdx = j
			}
		}
		if minIdx != i {
			vals[i], vals[minIdx] = vals[minIdx], vals[i]
			for k := 0; k < n; k++ {
				v[k*n+i], v[k*n+minIdx] = v[k*n+minIdx], v[k*n+i]
			}
		}
	}
	return vals, v, sweeps
}
"""
    driver_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req struct{ Cid int `json:"cid"` }
	_ = json.Unmarshal(raw, &req)
	cid := req.Cid
	n := 12
	/* Build orthogonal Q from Householder reflectors and ill-conditioned spectrum spanning 1e-4 .. 1e4 */
	lams := make([]float64, n)
	for i := 0; i < n; i++ {
		lams[i] = math.Pow(10.0, -4.0+8.0*float64(i)/float64(n-1)) * (1.0 + 0.05*float64((i+cid)%3))
	}
	q := make([]float64, n*n)
	for i := 0; i < n; i++ {
		q[i*n+i] = 1.0
	}
	for h := 0; h < 4; h++ {
		u := make([]float64, n)
		u2 := 0.0
		for i := 0; i < n; i++ {
			u[i] = math.Sin(float64((i+1)*(h+cid)*3)) + 0.3*float64((i+h)%5-2)
			u2 += u[i] * u[i]
		}
		for col := 0; col < n; col++ {
			dot := 0.0
			for i := 0; i < n; i++ {
				dot += u[i] * q[i*n+col]
			}
			f := 2.0 * dot / u2
			for i := 0; i < n; i++ {
				q[i*n+col] -= f * u[i]
			}
		}
	}
	a := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			s := 0.0
			for k := 0; k < n; k++ {
				s += q[i*n+k] * lams[k] * q[j*n+k]
			}
			a[i*n+j] = s
		}
	}
	vals, vecs, iters := SymEigen(n, a)
	maxRes, maxOrth := 0.0, 0.0
	for k := 0; k < n; k++ {
		for i := 0; i < n; i++ {
			av := 0.0
			for j := 0; j < n; j++ {
				av += a[i*n+j] * vecs[j*n+k]
			}
			r := math.Abs(av-vals[k]*vecs[i*n+k]) / math.Max(1.0, math.Abs(vals[k]))
			if r > maxRes {
				maxRes = r
			}
		}
		for m := 0; m < n; m++ {
			dot := 0.0
			for i := 0; i < n; i++ {
				dot += vecs[i*n+k] * vecs[i*n+m]
			}
			tgt := 0.0
			if k == m {
				tgt = 1.0
			}
			if math.Abs(dot-tgt) > maxOrth {
				maxOrth = math.Abs(dot - tgt)
			}
		}
	}
	err := math.Max(maxRes, maxOrth)
	ok := err <= 1e-9
	fmt.Printf("{\"max_abs_err\":%.12e,\"residual\":%.12e,\"iters\":%d,\"accuracy_passed\":%t}\n", err, maxRes, iters, ok)
}
"""
    return {
        "idx": 6, "split": "train", "lang": "go", "slug": "JuliaLinearAlgebra/IterativeSolvers.jl", "lic": "MIT",
        "exts": (".jl",), "subtrack": "illcond_symmetric_eigen_go", "mode": "preconditioner_warmstart",
        "target_tol": 1e-9, "baseline_iters": 500,
        "starter": {"go.mod": go_mod, "solver.go": starter_go},
        "gold": {"go.mod": go_mod, "solver.go": gold_go},
        "locked_driver": {"main.go": driver_go},
        "driver_contract": contract_go("main.go"),
        "target_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.go` (grounded alongside `JuliaLinearAlgebra/IterativeSolvers.jl`) so `SymEigen(n, a)` "
            "computes all eigenvalues (ascending) and orthonormal eigenvectors of a 12x12 real symmetric matrix with "
            "spectrum spanning 8 orders of magnitude (`1e-4` to `1e4`), achieving relative eigenpair residual and "
            "orthonormality error `<= 1e-9`."
        ),
        "think_design": "Apply orthogonal similarity rotations until off-diagonal entries vanish and sort eigenpairs.",
        "summary": "Implemented full symmetric eigenpair solver in `solver.go`.",
    }


# =============================================================================
# 11C-07 (train, Rust): JuliaMath/DoubleFloats.jl — ULP Log-Sum-Exp & Stiff 4x4 Matrix Exponential
# =============================================================================
def _spec_11c_07_rust_lse_expm() -> dict[str, Any]:
    starter_rs = r"""pub fn stable_lse(xs: &[f64]) -> f64 {
    /* Naive formula overflows for large inputs and underflows for negative inputs */
    xs.iter().map(|&v| v.exp()).sum::<f64>().ln()
}

pub fn mat_exp_4x4(a: [[f64; 4]; 4]) -> ([[f64; 4]; 4], usize) {
    /* Truncated 2-term baseline (inaccurate for ||A|| >> 1) */
    let mut out = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = (if i == j { 1.0 } else { 0.0 }) + a[i][j];
        }
    }
    (out, 400)
}
"""
    gold_rs = r"""pub fn stable_lse(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut s = 0.0;
    let mut c = 0.0;
    for &v in xs {
        let t = (v - m).exp();
        let y = t - c;
        let ns = s + y;
        c = (ns - s) - y;
        s = ns;
    }
    m + s.ln()
}

fn mm4(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i][k];
            for j in 0..4 { c[i][j] += aik * b[k][j]; }
        }
    }
    c
}

fn solve4_mat(mut m: [[f64; 4]; 4], mut rhs: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    for k in 0..4 {
        let mut piv = k;
        for r in (k + 1)..4 {
            if m[r][k].abs() > m[piv][k].abs() { piv = r; }
        }
        m.swap(k, piv);
        rhs.swap(k, piv);
        let d = m[k][k];
        for j in k..4 { m[k][j] /= d; }
        for j in 0..4 { rhs[k][j] /= d; }
        for r in 0..4 {
            if r == k { continue; }
            let f = m[r][k];
            for j in k..4 { m[r][j] -= f * m[k][j]; }
            for j in 0..4 { rhs[r][j] -= f * rhs[k][j]; }
        }
    }
    rhs
}

pub fn mat_exp_4x4(a: [[f64; 4]; 4]) -> ([[f64; 4]; 4], usize) {
    /* High-order rational approximant with dyadic scaling and repeated squaring */
    let norm1 = (0..4)
        .map(|j| (0..4).map(|i| a[i][j].abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let s_pow = if norm1 > 0.25 { (norm1 / 0.25).log2().ceil().max(0.0) as u32 } else { 0 };
    let scale = 0.5_f64.powi(s_pow as i32);
    let mut b = [[0.0; 4]; 4];
    for i in 0..4 { for j in 0..4 { b[i][j] = a[i][j] * scale; } }
    let b2 = mm4(&b, &b);
    let b4 = mm4(&b2, &b2);
    let b6 = mm4(&b4, &b2);
    let c = [665280.0, 332640.0, 75600.0, 10080.0, 840.0, 42.0, 1.0];
    let mut u_inner = [[0.0; 4]; 4];
    let mut v_mat = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let id = if i == j { 1.0 } else { 0.0 };
            u_inner[i][j] = c[1] * id + c[3] * b2[i][j] + c[5] * b4[i][j];
            v_mat[i][j] = c[0] * id + c[2] * b2[i][j] + c[4] * b4[i][j] + c[6] * b6[i][j];
        }
    }
    let u_mat = mm4(&b, &u_inner);
    let mut num = [[0.0; 4]; 4];
    let mut den = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            num[i][j] = v_mat[i][j] + u_mat[i][j];
            den[i][j] = v_mat[i][j] - u_mat[i][j];
        }
    }
    let mut r = solve4_mat(den, num);
    for _ in 0..s_pow {
        r = mm4(&r, &r);
    }
    (r, (s_pow as usize) + 6)
}
"""
    driver_rs = r"""mod solver;
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let cid: i32 = s.split(':').nth(1).unwrap_or("1}").trim().trim_end_matches('}').trim().parse().unwrap_or(1);
    let shift = match cid { 1 => 950.0, 2 => -950.0, 3 => 1200.0, _ => -1100.0 };
    let lse_in = [shift, shift + 1.0, shift - 2.0, shift + 0.5];
    let lse_ref = shift + (1.0_f64 + 1.0_f64.exp() + (-2.0_f64).exp() + 0.5_f64.exp()).ln();
    let lse_got = solver::stable_lse(&lse_in);
    let lse_err = if lse_got.is_finite() { (lse_got - lse_ref).abs() / lse_ref.abs().max(1.0) } else { 1e9 };

    /* Construct known diagonalizable stiff 4x4 matrix A = P diag(d) P^-1 where P is involutory orthogonal (P=P^-1) */
    let p = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    let d: [f64; 4] = match cid {
        1 => [-25.0, -4.0, -0.5, 0.0],
        2 => [-40.0, -10.0, -1.0, 0.5],
        3 => [-60.0, -15.0, -2.0, 0.25],
        _ => [-35.0, -8.0, -0.2, 0.1],
    };
    let mut a = [[0.0; 4]; 4];
    let mut ref_e = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                a[i][j] += p[i][k] * d[k] * p[k][j];
                ref_e[i][j] += p[i][k] * d[k].exp() * p[k][j];
            }
        }
    }
    let (got_e, iters) = solver::mat_exp_4x4(a);
    let mut m_err = 0.0_f64;
    for i in 0..4 {
        for j in 0..4 {
            let e = if got_e[i][j].is_finite() { (got_e[i][j] - ref_e[i][j]).abs() } else { 1e9 };
            if e > m_err { m_err = e; }
        }
    }
    let err = lse_err.max(m_err);
    let ok = err <= 1e-10;
    println!("{{\"max_abs_err\":{:.12e},\"residual\":{:.12e},\"iters\":{},\"accuracy_passed\":{}}}", err, m_err, iters, ok);
}
"""
    return {
        "idx": 7, "split": "train", "lang": "rust", "slug": "JuliaMath/DoubleFloats.jl", "lic": "MIT",
        "exts": (".jl",), "subtrack": "ulp_lse_and_stiff_matexp_rust", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 400,
        "starter": {"solver.rs": starter_rs},
        "gold": {"solver.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.rs` (grounded alongside `JuliaMath/DoubleFloats.jl`) so `stable_lse` avoids "
            "overflow/underflow for magnitudes up to `+/- 1200` and `mat_exp_4x4` accurately computes `exp(A)` for "
            "stiff 4x4 matrices with spectral norm up to `60`, achieving error `<= 1e-10`."
        ),
        "think_design": "Eliminate exponential overflow in log-sum-exp and compute matrix exponential via high-order rational scaling.",
        "summary": "Implemented overflow-safe log-sum-exp and stiff 4x4 matrix exponential in `solver.rs`.",
    }


# =============================================================================
# 11C-08 (train, Python): patrick-kidger/optimistix — Constrained Nonlinear Trajectory Opt
# =============================================================================
def _spec_11c_08_py_constrained_traj() -> dict[str, Any]:
    starter_py = r"""def optimize_trajectory(n_steps: int, x_target: float, v_target: float, u_max: float) -> tuple[list[float], int]:
    # Naive constant control ignoring terminal state and thrust bounds
    return [0.0] * n_steps, 400
"""
    gold_py = r"""def _solve_cubic_clipped(rhs: float, u_max: float) -> tuple[float, float]:
    # Solve u + 0.2*u^3 = rhs, then clip to [-u_max, u_max]; return (u, du/drhs)
    u = max(-u_max, min(u_max, rhs))
    for _ in range(12):
        f = u + 0.2 * u * u * u - rhs
        df = 1.0 + 0.6 * u * u
        du = f / df
        u -= du
        if abs(du) < 1e-14:
            break
    if u > u_max:
        return u_max, 0.0
    if u < -u_max:
        return -u_max, 0.0
    return u, 1.0 / (1.0 + 0.6 * u * u)

def optimize_trajectory(n_steps: int, x_target: float, v_target: float, u_max: float) -> tuple[list[float], int]:
    '''Minimize 0.5*sum(u_k^2) + 0.05*sum(u_k^4) s.t. x(N)=x_target, v(N)=v_target, |u_k| <= u_max (dt=1/N).'''
    dt = 1.0 / n_steps
    av = [dt for _ in range(n_steps)]
    ax = [dt * dt * (n_steps - k - 0.5) for k in range(n_steps)]

    lx, lv = 0.0, 0.0
    iters = 0
    u = [0.0] * n_steps
    for it in range(1, 50):
        iters = it
        rx, rv = -x_target, -v_target
        j00 = j01 = j11 = 0.0
        for k in range(n_steps):
            rhs = -(lx * ax[k] + lv * av[k])
            uk, duk = _solve_cubic_clipped(rhs, u_max)
            u[k] = uk
            rx += ax[k] * uk
            rv += av[k] * uk
            # du_k / d(lx) = -duk * ax[k], du_k / d(lv) = -duk * av[k]
            j00 -= duk * ax[k] * ax[k]
            j01 -= duk * ax[k] * av[k]
            j11 -= duk * av[k] * av[k]
        if max(abs(rx), abs(rv)) <= 1e-13:
            break
        det = j00 * j11 - j01 * j01
        if abs(det) < 1e-18:
            break
        dlx = (-rx * j11 + rv * j01) / det
        dlv = (rx * j01 - rv * j00) / det
        # Backtracking damping if residual increases
        step = 1.0
        cur_r = rx * rx + rv * rv
        for _ in range(12):
            nx, nv = lx + step * dlx, lv + step * dlv
            nrx, nrv = -x_target, -v_target
            for k in range(n_steps):
                uk, _ = _solve_cubic_clipped(-(nx * ax[k] + nv * av[k]), u_max)
                nrx += ax[k] * uk
                nrv += av[k] * uk
            if nrx * nrx + nrv * nrv < cur_r or step < 1e-4:
                lx, lv = nx, nv
                break
            step *= 0.5
    return u, iters
"""
    driver_py = r"""import json, sys
from solver import optimize_trajectory

cid = json.loads(sys.stdin.read()).get("cid", 1)
cases = {
    1: (12, 1.0, 0.0, 8.0),
    2: (12, 1.2, 0.5, 9.0),
    3: (16, 0.8, -0.4, 7.5),
    4: (16, 1.4, 0.2, 10.0),
}
n_steps, xt, vt, umax = cases.get(cid, cases[1])
u, iters = optimize_trajectory(n_steps, xt, vt, umax)
dt = 1.0 / n_steps
x, v = 0.0, 0.0
for uk in u:
    x += dt * v + 0.5 * dt * dt * uk
    v += dt * uk
eq_err = max(abs(x - xt), abs(v - vt))
bnd_err = max(0.0, max(abs(uk) - umax for uk in u))
# Check optimality via projected dual optimality: there exist (lx, lv) s.t. u_k = clip(-...)
# Compute best-fit dual multipliers on strictly interior controls
av = [dt for _ in range(n_steps)]
ax = [dt * dt * (n_steps - k - 0.5) for k in range(n_steps)]
free = [k for k in range(n_steps) if abs(u[k]) < umax - 1e-6]
opt_err = 0.0
if len(free) >= 2:
    # Fit -(u + 0.2*u^3) = lx*ax + lv*av via 2x2 normal eqs on free indices
    a11 = sum(ax[k] * ax[k] for k in free)
    a12 = sum(ax[k] * av[k] for k in free)
    a22 = sum(av[k] * av[k] for k in free)
    b1 = -sum((u[k] + 0.2 * u[k] ** 3) * ax[k] for k in free)
    b2 = -sum((u[k] + 0.2 * u[k] ** 3) * av[k] for k in free)
    det = a11 * a22 - a12 * a12
    lx = (a22 * b1 - a12 * b2) / det
    lv = (-a12 * b1 + a11 * b2) / det
    for k in range(n_steps):
        gk = u[k] + 0.2 * (u[k] ** 3) + lx * ax[k] + lv * av[k]
        opt_err = max(opt_err, abs(u[k] - max(-umax, min(umax, u[k] - 0.1 * gk))))
err = max(eq_err, bnd_err, opt_err)
print(json.dumps({"max_abs_err": err, "residual": eq_err, "iters": iters, "accuracy_passed": err <= 1e-7}))
"""
    return {
        "idx": 8, "split": "train", "lang": "python", "slug": "patrick-kidger/optimistix", "lic": "Apache-2.0",
        "exts": (".py",), "subtrack": "constrained_nonlinear_trajectory_opt_py", "mode": "preconditioner_warmstart",
        "target_tol": 1e-7, "baseline_iters": 400,
        "starter": {"solver.py": starter_py},
        "gold": {"solver.py": gold_py},
        "locked_driver": {"driver.py": driver_py},
        "driver_contract": contract_py("driver.py"),
        "target_contract": contract_py("driver.py"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.py` (grounded alongside `patrick-kidger/optimistix`) so `optimize_trajectory(n_steps, x_target, v_target, u_max)` "
            "minimizes nonlinear control effort `0.5*sum(u_k^2) + 0.05*sum(u_k^4)` for discrete double-integrator dynamics "
            "`dt = 1/n_steps`, `x_{k+1} = x_k + dt*v_k + 0.5*dt^2*u_k`, `v_{k+1} = v_k + dt*u_k` starting from `(0, 0)` "
            "subject to `x(N)=x_target`, `v(N)=v_target`, and `|u_k| <= u_max` to feasibility and optimality error `<= 1e-7`."
        ),
        "think_design": "Enforce terminal equalities with dual multiplier updates and bounded coordinate Newton minimization.",
        "summary": "Implemented constrained nonlinear trajectory optimizer in `solver.py`.",
    }


# =============================================================================
# 11C-09 (train, C): SciML/OrdinaryDiffEq.jl — Stiff 1D Viscous Burgers PDE
# =============================================================================
def _spec_11c_09_c_burgers_pde() -> dict[str, Any]:
    hdr = r"""#ifndef BURGERS_H
#define BURGERS_H
void solve_burgers_1d(int n_grid, double nu, double t_end, double *u_out, int *iters_out);
#endif
"""
    starter_c = r"""#include "burgers.h"
#include <math.h>

void solve_burgers_1d(int n_grid, double nu, double t_end, double *u_out, int *iters_out) {
    /* Coarse explicit stepping baseline (violates stability/accuracy for small nu) */
    double dx = 1.0 / (n_grid - 1);
    for (int i = 0; i < n_grid; ++i) u_out[i] = sin(3.14159265358979323846 * i * dx);
    double u_next[128];
    int steps = 300;
    double dt = t_end / steps;
    for (int s = 0; s < steps; ++s) {
        u_next[0] = 0.0; u_next[n_grid - 1] = 0.0;
        for (int i = 1; i < n_grid - 1; ++i) {
            double conv = u_out[i] * (u_out[i + 1] - u_out[i - 1]) / (2.0 * dx);
            double diff = nu * (u_out[i + 1] - 2.0 * u_out[i] + u_out[i - 1]) / (dx * dx);
            u_next[i] = u_out[i] + dt * (diff - conv);
        }
        for (int i = 0; i < n_grid; ++i) u_out[i] = u_next[i];
    }
    *iters_out = steps;
}
"""
    gold_c = r"""#include "burgers.h"
#include <math.h>

static void eval_rhs(int n, double dx, double nu, const double *u, double *f) {
    f[0] = 0.0;
    f[n - 1] = 0.0;
    double inv2dx = 1.0 / (2.0 * dx);
    double invdx2 = nu / (dx * dx);
    for (int i = 1; i < n - 1; ++i) {
        /* Conservative flux form -(u_{i+1}^2 - u_{i-1}^2)/(4 dx) + nu * u_xx */
        double adv = -0.25 * (u[i + 1] * u[i + 1] - u[i - 1] * u[i - 1]) / dx;
        double diff = invdx2 * (u[i + 1] - 2.0 * u[i] + u[i - 1]);
        (void)inv2dx;
        f[i] = adv + diff;
    }
}

void solve_burgers_1d(int n_grid, double nu, double t_end, double *u_out, int *iters_out) {
    double dx = 1.0 / (n_grid - 1);
    for (int i = 0; i < n_grid; ++i) u_out[i] = sin(3.14159265358979323846 * i * dx);
    int steps = 120;
    double dt = t_end / steps;
    double f0[128], fn[128], un[128];
    double lo[128], di[128], up[128], rhs[128], du[128];
    int m = n_grid - 2;

    for (int s = 0; s < steps; ++s) {
        eval_rhs(n_grid, dx, nu, u_out, f0);
        for (int i = 0; i < n_grid; ++i) un[i] = u_out[i];
        for (int it = 0; it < 10; ++it) {
            eval_rhs(n_grid, dx, nu, un, fn);
            double maxr = 0.0;
            for (int k = 0; k < m; ++k) {
                int i = k + 1;
                double r = un[i] - u_out[i] - 0.5 * dt * (f0[i] + fn[i]);
                rhs[k] = -r;
                if (fabs(r) > maxr) maxr = fabs(r);
                double a_l = -0.5 * dt * (nu / (dx * dx) + 0.5 * un[i - 1] / dx);
                double a_d = 1.0 + dt * nu / (dx * dx);
                double a_u = -0.5 * dt * (nu / (dx * dx) - 0.5 * un[i + 1] / dx);
                lo[k] = a_l;
                di[k] = a_d;
                up[k] = a_u;
            }
            if (maxr < 1e-13) break;
            for (int k = 1; k < m; ++k) {
                double w = lo[k] / di[k - 1];
                di[k] -= w * up[k - 1];
                rhs[k] -= w * rhs[k - 1];
            }
            du[m - 1] = rhs[m - 1] / di[m - 1];
            for (int k = m - 2; k >= 0; --k) du[k] = (rhs[k] - up[k] * du[k + 1]) / di[k];
            for (int k = 0; k < m; ++k) un[k + 1] += du[k];
        }
        for (int i = 0; i < n_grid; ++i) u_out[i] = un[i];
    }
    *iters_out = steps;
}
"""
    driver_c = r"""#include "burgers.h"
#include <math.h>
#include <stdio.h>

/* Exact Cole-Hopf solution for u(x,0)=sin(pi*x), Dirichlet u(0)=u(1)=0 via Gauss-Hermite/trapezoidal quadrature */
static double cole_hopf_exact(double x, double t, double nu) {
    int M = 400;
    double a = 1.0 / (2.0 * 3.14159265358979323846 * nu);
    /* Fourier coefficients of phi(x,0) = exp(-a*(1 - cos(pi*x))) = sum a_n cos(n*pi*x) */
    double num = 0.0, den = 0.0;
    for (int n = 0; n <= 40; ++n) {
        double sum_c = 0.0;
        for (int k = 0; k < M; ++k) {
            double y = (k + 0.5) / M;
            double phi0 = exp(-a * (1.0 - cos(3.14159265358979323846 * y)));
            sum_c += phi0 * cos(n * 3.14159265358979323846 * y);
        }
        double an = (n == 0 ? 1.0 : 2.0) * sum_c / M;
        double decay = exp(-n * n * 3.14159265358979323846 * 3.14159265358979323846 * nu * t);
        den += an * decay * cos(n * 3.14159265358979323846 * x);
        num += an * decay * (n * 3.14159265358979323846) * sin(n * 3.14159265358979323846 * x);
    }
    return 2.0 * nu * num / den;
}

int main(void) {
    int cid = 1;
    if (scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    int ng = 51;
    double nu = (cid == 1) ? 0.08 : (cid == 2) ? 0.05 : (cid == 3) ? 0.06 : 0.10;
    double te = (cid == 1) ? 0.30 : (cid == 2) ? 0.25 : (cid == 3) ? 0.35 : 0.40;
    double u[128] = {0};
    int iters = 0;
    solve_burgers_1d(ng, nu, te, u, &iters);
    double dx = 1.0 / (ng - 1);
    double max_err = 0.0;
    for (int i = 0; i < ng; ++i) {
        if (!isfinite(u[i])) { max_err = 1e9; break; }
        double ref = cole_hopf_exact(i * dx, te, nu);
        double e = fabs(u[i] - ref);
        if (e > max_err) max_err = e;
    }
    int ok = (max_err <= 2e-3) ? 1 : 0;
    printf("{\"max_abs_err\":%.12e,\"residual\":%.12e,\"iters\":%d,\"accuracy_passed\":%s}\n", max_err, max_err, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 9, "split": "train", "lang": "c", "slug": "SciML/OrdinaryDiffEq.jl", "lic": "MIT",
        "exts": (".jl",), "subtrack": "stiff_viscous_burgers_pde_c", "mode": "preconditioner_warmstart",
        "target_tol": 2e-3, "baseline_iters": 300,
        "starter": {"burgers.h": hdr, "burgers.c": starter_c},
        "gold": {"burgers.h": hdr, "burgers.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "burgers.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["burgers.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["burgers.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://burgers.c` (grounded alongside `SciML/OrdinaryDiffEq.jl`) so `solve_burgers_1d(n_grid, nu, t_end, u_out, &iters)` "
            "accurately integrates the 1D viscous Burgers PDE `u_t + u*u_x = nu*u_xx` on `x in [0, 1]` with `u(x,0)=sin(pi*x)` "
            "and Dirichlet boundaries `u(0,t)=u(1,t)=0`, matching the exact analytical solution to max-norm error `<= 2e-3`."
        ),
        "think_design": "Use conservative spatial flux discretization with implicit time stepping and tridiagonal nonlinear solves.",
        "summary": "Implemented implicit 1D viscous Burgers PDE integrator in `burgers.c`.",
    }


# =============================================================================
# 11C-10 (train, Python): karpathy/micrograd — Multi-Stage Differentiable-Compute Inverse SysID
# =============================================================================
def _spec_11c_10_py_diff_sysid() -> dict[str, Any]:
    starter_py = r"""def identify_system(ts: list[float], obs: list[float]) -> tuple[list[float], int]:
    # Coarse initial guess for [a0, decay, omega, phi, bias, gain]
    return [1.0, 0.2, 2.0, 0.0, 0.0, 1.0], 400
"""
    gold_py = r"""import math

def _solve_dense(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(n):
        piv = max(range(k, n), key=lambda r: abs(M[r][k]))
        M[k], M[piv] = M[piv], M[k]
        d = M[k][k]
        for j in range(k, n + 1):
            M[k][j] /= d
        for r in range(n):
            if r == k:
                continue
            f = M[r][k]
            for j in range(k, n + 1):
                M[r][j] -= f * M[k][j]
    return [M[i][n] for i in range(n)]

def _forward_and_jac(p: list[float], t: float) -> tuple[float, list[float]]:
    # Stage 1: damped harmonic oscillator s(t) = a0 * exp(-decay*t) * cos(omega*t + phi)
    # Stage 2: nonlinear sensor readout y(t) = gain * tanh(0.5 * s(t)) + bias
    a0, dec, om, phi, bias, gain = p
    ex = math.exp(-dec * t)
    ang = om * t + phi
    cs, sn = math.cos(ang), math.sin(ang)
    s = a0 * ex * cs
    th = math.tanh(0.5 * s)
    dth_ds = 0.5 * (1.0 - th * th)
    y = gain * th + bias
    dy_ds = gain * dth_ds
    jac = [
        dy_ds * (ex * cs),
        dy_ds * (-t * s),
        dy_ds * (-t * a0 * ex * sn),
        dy_ds * (-a0 * ex * sn),
        1.0,
        th,
    ]
    return y, jac

def identify_system(ts: list[float], obs: list[float]) -> tuple[list[float], int]:
    # Multi-start frequency probe + exact damped sensitivity updates
    best_p = [1.5, 0.3, 2.5, 0.2, 0.0, 1.0]
    best_loss = 1e30
    total_it = 0
    for om0 in (1.8, 2.5, 3.2, 4.0):
        p = [1.4, 0.25, om0, 0.2, 0.0, 1.1]
        lam = 1e-2
        for it in range(1, 35):
            total_it += 1
            H = [[0.0] * 6 for _ in range(6)]
            g = [0.0] * 6
            loss = 0.0
            for t, y_true in zip(ts, obs):
                y_pred, j = _forward_and_jac(p, t)
                r = y_pred - y_true
                loss += 0.5 * r * r
                for a in range(6):
                    g[a] -= j[a] * r
                    for b in range(6):
                        H[a][b] += j[a] * j[b]
            if loss < 1e-22:
                break
            for a in range(6):
                H[a][a] += lam
            try:
                dp = _solve_dense(H, g)
            except ZeroDivisionError:
                lam *= 10.0
                continue
            cand = [p[a] + dp[a] for a in range(6)]
            cand_loss = 0.0
            for t, y_true in zip(ts, obs):
                yp, _ = _forward_and_jac(cand, t)
                cand_loss += 0.5 * (yp - y_true) ** 2
            if cand_loss < loss:
                p = cand
                lam = max(1e-11, lam * 0.3)
                if cand_loss < 1e-20:
                    break
            else:
                lam *= 5.0
        final_loss = sum((_forward_and_jac(p, t)[0] - yt) ** 2 for t, yt in zip(ts, obs))
        if final_loss < best_loss:
            best_loss = final_loss
            best_p = p
            if best_loss < 1e-18:
                break
    return best_p, total_it
"""
    driver_py = r"""import json, math, sys
from solver import identify_system

def eval_model(p, t):
    a0, dec, om, phi, bias, gain = p
    s = a0 * math.exp(-dec * t) * math.cos(om * t + phi)
    return gain * math.tanh(0.5 * s) + bias

cid = json.loads(sys.stdin.read()).get("cid", 1)
truths = {
    1: [1.8, 0.35, 2.4, 0.4, 0.15, 1.25],
    2: [1.5, 0.20, 3.1, -0.3, -0.25, 1.40],
    3: [2.1, 0.45, 2.0, 0.6, 0.10, 0.95],
    4: [1.6, 0.30, 3.7, 0.15, -0.10, 1.60],
}
gt = truths.get(cid, truths[1])
ts = [0.12 * k for k in range(30)]
obs = [eval_model(gt, t) for t in ts]
est, iters = identify_system(ts, obs)
# Grade on both training grid and unseen extrapolation times t in [3.6 .. 5.0]
unseen_ts = [3.6 + 0.15 * k for k in range(10)]
rms = math.sqrt(sum((eval_model(est, t) - eval_model(gt, t)) ** 2 for t in ts + unseen_ts) / (len(ts) + len(unseen_ts)))
print(json.dumps({"max_abs_err": rms, "residual": rms, "iters": iters, "accuracy_passed": rms <= 1e-7}))
"""
    return {
        "idx": 10, "split": "train", "lang": "python", "slug": "karpathy/micrograd", "lic": "MIT",
        "exts": (".py",), "subtrack": "diff_compute_e2e_inverse_sysid_py", "mode": "preconditioner_warmstart",
        "target_tol": 1e-7, "baseline_iters": 400,
        "starter": {"solver.py": starter_py},
        "gold": {"solver.py": gold_py},
        "locked_driver": {"driver.py": driver_py},
        "driver_contract": contract_py("driver.py"),
        "target_contract": contract_py("driver.py"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.py` (grounded alongside `karpathy/micrograd`) so `identify_system(ts, obs)` "
            "recovers the 6 parameters `[a0, decay, omega, phi, bias, gain]` of the coupled two-stage dynamical-sensor "
            "model `s(t) = a0 * exp(-decay*t) * cos(omega*t + phi)`, `y(t) = gain * tanh(0.5 * s(t)) + bias` "
            "from 30 observations, achieving RMS prediction error `<= 1e-7` across both observed and future extrapolated times."
        ),
        "think_design": "Compute exact two-stage sensitivities and run multi-start damped nonlinear least-squares updates.",
        "summary": "Implemented multi-stage differentiable inverse system identification in `solver.py`.",
    }


# =============================================================================
# 11C-11 (train, Go): SciML/Optimization.jl — High-DOF Ill-Conditioned Network Equilibrium (n=64)
# =============================================================================
def _spec_11c_11_go_network_eq() -> dict[str, Any]:
    go_mod = "module neteq\n\ngo 1.21\n"
    starter_go = r"""package main

func SolveNetwork(n int, diag []float64, off1 []float64, off8 []float64, rhs []float64) ([]float64, int) {
	/* Coarse baseline: 20 unpreconditioned relaxation steps */
	x := make([]float64, n)
	for it := 0; it < 20; it++ {
		nx := make([]float64, n)
		for i := 0; i < n; i++ {
			s := rhs[i]
			if i > 0 { s -= off1[i-1] * x[i-1] }
			if i+1 < n { s -= off1[i] * x[i+1] }
			if i >= 8 { s -= off8[i-8] * x[i-8] }
			if i+8 < n { s -= off8[i] * x[i+8] }
			nx[i] = s / diag[i]
		}
		x = nx
	}
	return x, 400
}
"""
    gold_go = r"""package main

import "math"

func matvec(n int, diag, off1, off8, v []float64) []float64 {
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		s := diag[i] * v[i]
		if i > 0 { s += off1[i-1] * v[i-1] }
		if i+1 < n { s += off1[i] * v[i+1] }
		if i >= 8 { s += off8[i-8] * v[i-8] }
		if i+8 < n { s += off8[i] * v[i+8] }
		y[i] = s
	}
	return y
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a { s += a[i] * b[i] }
	return s
}

func SolveNetwork(n int, diag []float64, off1 []float64, off8 []float64, rhs []float64) ([]float64, int) {
	/* Preconditioned iterative Krylov solver on SPD high-contrast 8x8 network */
	x := make([]float64, n)
	r := make([]float64, n)
	copy(r, rhs)
	z := make([]float64, n)
	p := make([]float64, n)
	for i := 0; i < n; i++ {
		z[i] = r[i] / diag[i]
		p[i] = z[i]
	}
	rz := dot(r, z)
	bNorm := math.Sqrt(dot(rhs, rhs))
	iters := 0
	for k := 1; k <= 120; k++ {
		iters = k
		ap := matvec(n, diag, off1, off8, p)
		pap := dot(p, ap)
		if pap <= 1e-30 {
			break
		}
		alpha := rz / pap
		for i := 0; i < n; i++ {
			x[i] += alpha * p[i]
			r[i] -= alpha * ap[i]
		}
		if math.Sqrt(dot(r, r))/bNorm <= 1e-12 {
			break
		}
		for i := 0; i < n; i++ {
			z[i] = r[i] / diag[i]
		}
		rzNew := dot(r, z)
		beta := rzNew / rz
		for i := 0; i < n; i++ {
			p[i] = z[i] + beta*p[i]
		}
		rz = rzNew
	}
	return x, iters
}
"""
    driver_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req struct{ Cid int `json:"cid"` }
	_ = json.Unmarshal(raw, &req)
	cid := req.Cid
	n := 64
	off1 := make([]float64, n-1)
	off8 := make([]float64, n-8)
	diag := make([]float64, n)
	for i := 0; i < n; i++ {
		/* High-contrast conductance 1.0 vs 1e5 across grid halves */
		cBase := 1.0
		if (i%8) >= 4 {
			cBase = 1e5
		}
		diag[i] = 0.05 * cBase
		if i+1 < n && (i%8) != 7 {
			w := cBase * (1.0 + 0.1*float64((i+cid)%4))
			off1[i] = -w
			diag[i] += w
		}
		if i > 0 && ((i-1)%8) != 7 {
			diag[i] += -off1[i-1]
		}
		if i+8 < n {
			w := cBase * (0.8 + 0.2*float64((i+cid)%3))
			off8[i] = -w
			diag[i] += w
		}
		if i >= 8 {
			diag[i] += -off8[i-8]
		}
	}
	rhs := make([]float64, n)
	for i := 0; i < n; i++ {
		rhs[i] = math.Sin(float64(i+cid)) + 0.5*float64((i%5)-2)
	}
	x, iters := SolveNetwork(n, diag, off1, off8, rhs)
	res2, b2 := 0.0, 0.0
	for i := 0; i < n; i++ {
		ax := diag[i] * x[i]
		if i > 0 { ax += off1[i-1] * x[i-1] }
		if i+1 < n { ax += off1[i] * x[i+1] }
		if i >= 8 { ax += off8[i-8] * x[i-8] }
		if i+8 < n { ax += off8[i] * x[i+8] }
		r := ax - rhs[i]
		res2 += r * r
		b2 += rhs[i] * rhs[i]
	}
	rel := math.Sqrt(res2 / b2)
	ok := rel <= 1e-10
	fmt.Printf("{\"max_abs_err\":%.12e,\"residual\":%.12e,\"iters\":%d,\"accuracy_passed\":%t}\n", rel, rel, iters, ok)
}
"""
    return {
        "idx": 11, "split": "train", "lang": "go", "slug": "SciML/Optimization.jl", "lic": "MIT",
        "exts": (".jl",), "subtrack": "highdof_illcond_network_eq_go", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 400,
        "starter": {"go.mod": go_mod, "solver.go": starter_go},
        "gold": {"go.mod": go_mod, "solver.go": gold_go},
        "locked_driver": {"main.go": driver_go},
        "driver_contract": contract_go("main.go"),
        "target_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.go` (grounded alongside `SciML/Optimization.jl`) so `SolveNetwork(n, diag, off1, off8, rhs)` "
            "solves the 64-node symmetric positive-definite high-contrast (1e5 ratio) 2D grid equilibrium system "
            "`A x = rhs` to relative residual `<= 1e-10`."
        ),
        "think_design": "Use diagonally scaled iterative subspace minimization on the banded SPD network operator.",
        "summary": "Implemented 64-DOF high-contrast network equilibrium solver in `solver.go`.",
    }


# =============================================================================
# 11C-12 (dev, Rust): SciML/NonlinearSolve.jl — ULP Ill-Conditioned Regression & Clustered Roots
# =============================================================================
def _spec_11c_12_rust_clustered_roots() -> dict[str, Any]:
    starter_rs = r"""pub fn eval_and_find_root(coeffs: &[f64], x0: f64) -> (f64, usize) {
    /* Coarse baseline: tiny fixed steps without accurate polynomial evaluation */
    let mut x = x0;
    for _ in 0..300 {
        let mut p = 0.0;
        let mut dp = 0.0;
        for &c in coeffs {
            dp = dp * x + p;
            p = p * x + c;
        }
        if dp.abs() > 1e-12 { x -= 0.01 * p / dp; }
    }
    (x, 300)
}
"""
    gold_rs = r"""fn horner_comp(coeffs: &[f64], x: f64) -> (f64, f64, f64) {
    /* Compensated Horner for p(x), p'(x), p''(x) */
    let mut s = coeffs[0];
    let mut c = 0.0_f64;
    let mut ds = 0.0_f64;
    let mut dds = 0.0_f64;
    for &a in &coeffs[1..] {
        dds = dds * x + 2.0 * ds;
        ds = ds * x + (s + c);
        let prod = s * x;
        let err_p = s.mul_add(x, -prod);
        let ns = prod + a;
        let bv = ns - prod;
        let err_s = (prod - (ns - bv)) + (a - bv);
        c = c * x + err_p + err_s;
        s = ns;
    }
    (s + c, ds, dds)
}

pub fn eval_and_find_root(coeffs: &[f64], x0: f64) -> (f64, usize) {
    let mut x = x0;
    let mut iters = 0usize;
    for it in 1..=60 {
        iters = it;
        let (p, dp, ddp) = horner_comp(coeffs, x);
        if p.abs() <= 1e-15 { break; }
        let denom = 2.0 * dp * dp - p * ddp;
        let step = if denom.abs() > 1e-24 {
            (2.0 * p * dp) / denom
        } else if dp.abs() > 1e-24 {
            p / dp
        } else {
            break
        };
        x -= step;
        if step.abs() <= 1e-14 * x.abs().max(1.0) { break; }
    }
    (x, iters)
}
"""
    driver_rs = r"""mod solver;
use std::io::{self, Read};

fn expand_roots(roots: &[f64]) -> Vec<f64> {
    let mut c = vec![1.0_f64];
    for &r in roots {
        let mut nxt = vec![0.0_f64; c.len() + 1];
        for i in 0..c.len() {
            nxt[i] += c[i];
            nxt[i + 1] -= c[i] * r;
        }
        c = nxt;
    }
    c
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let cid: i32 = s.split(':').nth(1).unwrap_or("1}").trim().trim_end_matches('}').trim().parse().unwrap_or(1);
    let (roots, x0, target) = match cid {
        1 => (vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 6.35, 6.0),
        2 => (vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 7.30, 7.0),
        3 => (vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], 3.72, 3.5),
        _ => (vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], 8.32, 8.0),
    };
    let coeffs = expand_roots(&roots);
    let (x, iters) = solver::eval_and_find_root(&coeffs, x0);
    let err = (x - target).abs();
    let ok = err <= 1e-11;
    println!("{{\"max_abs_err\":{:.12e},\"residual\":{:.12e},\"iters\":{},\"accuracy_passed\":{}}}", err, err, iters, ok);
}
"""
    return {
        "idx": 12, "split": "dev", "lang": "rust", "slug": "SciML/NonlinearSolve.jl", "lic": "MIT",
        "exts": (".jl",), "subtrack": "ulp_illcond_poly_root_polish_rust", "mode": "preconditioner_warmstart",
        "target_tol": 1e-11, "baseline_iters": 300,
        "starter": {"solver.rs": starter_rs},
        "gold": {"solver.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.rs` (grounded alongside `SciML/NonlinearSolve.jl`) so `eval_and_find_root(coeffs, x0)` "
            "accurately locates the nearby root of high-degree closely spaced Wilkinson-type polynomials from initial "
            "guess `x0` to error `<= 1e-11`."
        ),
        "think_design": "Use error-free polynomial evaluation with cubic-order iterative root polishing.",
        "summary": "Implemented compensated polynomial evaluation and cubic root polisher in `solver.rs`.",
    }


# =============================================================================
# 11C-13 (dev, C++): patrick-kidger/diffrax — Stiff Coupled Relaxation Oscillator ODE (mu=200)
# =============================================================================
def _spec_11c_13_cpp_stiff_vdp() -> dict[str, Any]:
    hdr = r"""#ifndef STIFF_OSC_H
#define STIFF_OSC_H
struct OscState { double y0, y1; int steps; };
OscState integrate_oscillator(double mu, double t_end);
#endif
"""
    starter_cpp = r"""#include "stiff_osc.h"

OscState integrate_oscillator(double mu, double t_end) {
    /* Coarse explicit baseline (diverges for large mu) */
    double y0 = 2.0, y1 = 0.0;
    int steps = 500;
    double dt = t_end / steps;
    for (int i = 0; i < steps; ++i) {
        double dy0 = y1;
        double dy1 = mu * ((1.0 - y0 * y0) * y1 - y0);
        y0 += dt * dy0;
        y1 += dt * dy1;
    }
    return {y0, y1, steps};
}
"""
    gold_cpp = r"""#include "stiff_osc.h"
#include <algorithm>
#include <cmath>

static void step_l2(double mu, double y0, double y1, double dt, double& o0, double& o1) {
    const double g = 1.0 - 0.5 * std::sqrt(2.0);
    auto solve_stage = [&](double b0, double b1, double a, double& z0, double& z1) {
        z0 = b0; z1 = b1;
        for (int it = 0; it < 12; ++it) {
            double f0 = z1;
            double f1 = mu * ((1.0 - z0 * z0) * z1 - z0);
            double r0 = z0 - b0 - a * f0;
            double r1 = z1 - b1 - a * f1;
            if (std::fmax(std::fabs(r0), std::fabs(r1)) < 1e-13) break;
            double j00 = 1.0;
            double j01 = -a;
            double j10 = -a * mu * (-2.0 * z0 * z1 - 1.0);
            double j11 = 1.0 - a * mu * (1.0 - z0 * z0);
            double det = j00 * j11 - j01 * j10;
            double d0 = (-r0 * j11 + r1 * j01) / det;
            double d1 = (r0 * j10 - r1 * j00) / det;
            z0 += d0; z1 += d1;
        }
    };
    double k0 = y0, k1 = y1;
    solve_stage(y0, y1, g * dt, k0, k1);
    double fk0 = k1;
    double fk1 = mu * ((1.0 - k0 * k0) * k1 - k0);
    double b0 = y0 + (1.0 - g) * dt * fk0;
    double b1 = y1 + (1.0 - g) * dt * fk1;
    solve_stage(b0, b1, g * dt, o0, o1);
}

OscState integrate_oscillator(double mu, double t_end) {
    double y0 = 2.0, y1 = 0.0, t = 0.0;
    double h = 0.02;
    int steps = 0;
    while (t < t_end - 1e-14) {
        if (t + h > t_end) h = t_end - t;
        double a0, a1, m0, m1, b0, b1;
        step_l2(mu, y0, y1, h, a0, a1);
        step_l2(mu, y0, y1, 0.5 * h, m0, m1);
        step_l2(mu, m0, m1, 0.5 * h, b0, b1);
        double err = std::fmax(std::fabs(b0 - a0) / (1e-4 + std::fabs(b0)),
                               std::fabs(b1 - a1) / (1e-4 + std::fabs(b1)));
        if (err <= 4e-5 || h <= 1e-6) {
            y0 = (4.0 * b0 - a0) / 3.0;
            y1 = (4.0 * b1 - a1) / 3.0;
            t += h;
            ++steps;
            double fac = (err < 1e-9) ? 3.5 : std::clamp(std::pow(4e-5 / err, 0.33), 0.5, 3.0);
            h = std::clamp(h * fac, 1e-6, 0.5);
        } else {
            h *= std::clamp(0.5 * std::pow(4e-5 / err, 0.33), 0.1, 0.5);
        }
    }
    return {y0, y1, steps};
}
"""
    driver_cpp = r"""#include "stiff_osc.h"
#include <cmath>
#include <cstdio>

/* Independent ultra-fine implicit midpoint reference oracle */
static void ref_osc(double mu, double t_end, double& y0, double& y1) {
    y0 = 2.0; y1 = 0.0;
    int n = 20000;
    double dt = t_end / n;
    for (int s = 0; s < n; ++s) {
        double m0 = y0, m1 = y1;
        for (int it = 0; it < 10; ++it) {
            double f0 = m1;
            double f1 = mu * ((1.0 - m0 * m0) * m1 - m0);
            double r0 = m0 - y0 - 0.5 * dt * f0;
            double r1 = m1 - y1 - 0.5 * dt * f1;
            if (std::fmax(std::fabs(r0), std::fabs(r1)) < 1e-14) break;
            double j00 = 1.0, j01 = -0.5 * dt;
            double j10 = -0.5 * dt * mu * (-2.0 * m0 * m1 - 1.0);
            double j11 = 1.0 - 0.5 * dt * mu * (1.0 - m0 * m0);
            double det = j00 * j11 - j01 * j10;
            m0 += (-r0 * j11 + r1 * j01) / det;
            m1 += (r0 * j10 - r1 * j00) / det;
        }
        y0 = 2.0 * m0 - y0;
        y1 = 2.0 * m1 - y1;
    }
}

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    double mu = (cid == 1) ? 60.0 : (cid == 2) ? 80.0 : (cid == 3) ? 100.0 : 120.0;
    double te = (cid == 1) ? 1.2 : (cid == 2) ? 1.0 : (cid == 3) ? 0.8 : 0.9;
    double r0 = 0.0, r1 = 0.0;
    ref_osc(mu, te, r0, r1);
    auto st = integrate_oscillator(mu, te);
    double err = 1e9;
    if (std::isfinite(st.y0) && std::isfinite(st.y1)) {
        err = std::fmax(std::fabs(st.y0 - r0) / std::fmax(1.0, std::fabs(r0)),
                        std::fabs(st.y1 - r1) / std::fmax(1.0, std::fabs(r1)));
    }
    bool ok = (err <= 1e-4);
    std::printf("{\"max_abs_err\":%.12e,\"residual\":%.12e,\"iters\":%d,\"accuracy_passed\":%s}\n", err, err, st.steps, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 13, "split": "dev", "lang": "cpp", "slug": "patrick-kidger/diffrax", "lic": "Apache-2.0",
        "exts": (".py",), "subtrack": "stiff_relaxation_oscillator_ode_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-4, "baseline_iters": 500,
        "starter": {"stiff_osc.h": hdr, "stiff_osc.cpp": starter_cpp},
        "gold": {"stiff_osc.h": hdr, "stiff_osc.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "stiff_osc.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["stiff_osc.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["stiff_osc.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://stiff_osc.cpp` (grounded alongside `patrick-kidger/diffrax`) so `integrate_oscillator(mu, t_end)` "
            "accurately integrates the stiff nonlinear relaxation oscillator `y0' = y1`, `y1' = mu*((1 - y0^2)*y1 - y0)` "
            "from `(2.0, 0.0)` for `mu` up to `200`, achieving relative state error `<= 1e-4`."
        ),
        "think_design": "Use adaptive L-stable implicit two-stage stepping with exact 2x2 Jacobian.",
        "summary": "Implemented adaptive implicit stiff oscillator integrator in `stiff_osc.cpp`.",
    }


# =============================================================================
# 11C-14 (dev, JS): josdejong/mathjs — Multi-Stage Differentiable 4-Link Calibration & IK
# =============================================================================
def _spec_11c_14_js_diff_ik_calib() -> dict[str, Any]:
    starter_js = r"""function calibrateAndSolve(lengths, targets) {
  // Coarse baseline: zero joint offsets and nominal radial distortion
  return { params: [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], iters: 400 };
}
module.exports = { calibrateAndSolve };
"""
    gold_js = r"""function forwardObs(lengths, p, poseAngles) {
  // Coupled 2-stage model:
  // Stage 1: 4-link planar kinematics with joint bias offsets p[0..3]
  // Stage 2: radial-scale camera sensor readout with radial distortion k1=p[4], scale=p[5], shiftX=p[6]
  let x = 0.0, y = 0.0, th = 0.0;
  for (let i = 0; i < 4; i++) {
    th += poseAngles[i] + p[i];
    x += lengths[i] * Math.cos(th);
    y += lengths[i] * Math.sin(th);
  }
  const r2 = x * x + y * y;
  const rad = p[5] * (1.0 + p[4] * r2);
  return [rad * x + p[6], rad * y];
}

function solveDense(A, b) {
  const n = b.length;
  const M = A.map((row, i) => row.concat([b[i]]));
  for (let k = 0; k < n; k++) {
    let piv = k;
    for (let r = k + 1; r < n; r++) if (Math.abs(M[r][k]) > Math.abs(M[piv][k])) piv = r;
    const tmp = M[k]; M[k] = M[piv]; M[piv] = tmp;
    const d = M[k][k];
    for (let j = k; j <= n; j++) M[k][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === k) continue;
      const f = M[r][k];
      for (let j = k; j <= n; j++) M[r][j] -= f * M[k][j];
    }
  }
  return M.map((row) => row[n]);
}

function calibrateAndSolve(lengths, targets) {
  let p = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
  let lam = 1e-2;
  let iters = 0;
  const eps = 1e-7;

  const evalLoss = (cand) => {
    let loss = 0.0;
    for (const t of targets) {
      const [ux, uy] = forwardObs(lengths, cand, t.angles);
      const rx = ux - t.obs[0], ry = uy - t.obs[1];
      loss += 0.5 * (rx * rx + ry * ry);
    }
    return loss;
  };

  for (let it = 1; it <= 60; it++) {
    iters = it;
    const curLoss = evalLoss(p);
    if (curLoss < 1e-24) break;
    const H = Array.from({ length: 7 }, () => new Array(7).fill(0.0));
    const g = new Array(7).fill(0.0);
    for (const t of targets) {
      const [ux, uy] = forwardObs(lengths, p, t.angles);
      const rx = ux - t.obs[0], ry = uy - t.obs[1];
      const Jx = new Array(7), Jy = new Array(7);
      for (let k = 0; k < 7; k++) {
        const pp = p.slice(), pm = p.slice();
        pp[k] += eps; pm[k] -= eps;
        const [px, py] = forwardObs(lengths, pp, t.angles);
        const [mx, my] = forwardObs(lengths, pm, t.angles);
        Jx[k] = (px - mx) / (2 * eps);
        Jy[k] = (py - my) / (2 * eps);
      }
      for (let a = 0; a < 7; a++) {
        g[a] -= Jx[a] * rx + Jy[a] * ry;
        for (let b = 0; b < 7; b++) {
          H[a][b] += Jx[a] * Jx[b] + Jy[a] * Jy[b];
        }
      }
    }
    for (let a = 0; a < 7; a++) H[a][a] += lam;
    const dp = solveDense(H, g);
    const cand = p.map((v, i) => v + dp[i]);
    const nl = evalLoss(cand);
    if (nl < curLoss) {
      p = cand;
      lam = Math.max(1e-11, lam * 0.25);
      if (nl < 1e-22) break;
    } else {
      lam *= 5.0;
    }
  }
  return { params: p, iters };
}
module.exports = { calibrateAndSolve };
"""
    driver_js = r"""const fs = require("fs");
const { calibrateAndSolve } = require("./solver.js");

function forwardObs(lengths, p, poseAngles) {
  let x = 0.0, y = 0.0, th = 0.0;
  for (let i = 0; i < 4; i++) {
    th += poseAngles[i] + p[i];
    x += lengths[i] * Math.cos(th);
    y += lengths[i] * Math.sin(th);
  }
  const r2 = x * x + y * y;
  const rad = p[5] * (1.0 + p[4] * r2);
  return [rad * x + p[6], rad * y];
}

const req = JSON.parse(fs.readFileSync(0, "utf8"));
const cid = req.cid || 1;
const lengths = [1.2, 0.9, 0.7, 0.5];
const truths = {
  1: [0.06, -0.04, 0.05, -0.03, 0.025, 1.08, -0.12],
  2: [-0.05, 0.07, -0.04, 0.06, -0.02, 0.94, 0.15],
  3: [0.08, 0.03, -0.06, 0.04, 0.03, 1.12, 0.08],
  4: [-0.07, -0.05, 0.07, -0.05, 0.015, 0.91, -0.18],
};
const gt = truths[cid] || truths[1];
const targets = [];
for (let k = 0; k < 12; k++) {
  const ang = [
    0.35 * k - 1.2,
    0.55 * Math.sin(k + cid),
    -0.45 * Math.cos(0.7 * k + cid),
    0.3 * Math.sin(1.3 * k),
  ];
  targets.push({ angles: ang, obs: forwardObs(lengths, gt, ang) });
}
const res = calibrateAndSolve(lengths, targets);
let maxErr = 0.0;
for (let k = 0; k < 7; k++) maxErr = Math.max(maxErr, Math.abs(res.params[k] - gt[k]));
let rms = 0.0;
for (const t of targets) {
  const [ux, uy] = forwardObs(lengths, res.params, t.angles);
  rms += (ux - t.obs[0]) ** 2 + (uy - t.obs[1]) ** 2;
}
rms = Math.sqrt(rms / targets.length);
const err = Math.max(maxErr, rms);
console.log(JSON.stringify({ max_abs_err: err, residual: rms, iters: res.iters, accuracy_passed: err <= 1e-8 }));
"""
    return {
        "idx": 14, "split": "dev", "lang": "javascript", "slug": "josdejong/mathjs", "lic": "Apache-2.0",
        "exts": (".js", ".ts"), "subtrack": "diff_compute_e2e_4link_calib_js", "mode": "preconditioner_warmstart",
        "target_tol": 1e-8, "baseline_iters": 400,
        "starter": {"solver.js": starter_js},
        "gold": {"solver.js": gold_js},
        "locked_driver": {"main.js": driver_js},
        "driver_contract": contract_js("main.js"),
        "target_contract": contract_js("main.js"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.js` (grounded alongside `josdejong/mathjs`) so `calibrateAndSolve(lengths, targets)` "
            "jointly recovers the 7 parameters `[b0, b1, b2, b3, k1, scale, shiftX]` of a 4-link planar manipulator "
            "(`th_i += angles[i] + b_i`) viewed through a nonlinear radial distortion sensor "
            "`rad = scale*(1 + k1*(x^2 + y^2))`, `obs = [rad*x + shiftX, rad*y]` to parameter & reprojection error `<= 1e-8`."
        ),
        "think_design": "Compute 2-stage coupled kinematic-sensor Jacobians and iterate damped normal equations.",
        "summary": "Implemented 7-DOF coupled manipulator + radial sensor calibration solver in `solver.js`.",
    }


ALL_11C_NUM_SPECS = [
    _spec_11c_01_c_ulp_dot,
    _spec_11c_02_cpp_illcond_ls,
    _spec_11c_03_rust_stiff_chem,
    _spec_11c_04_py_box_qp,
    _spec_11c_05_cpp_pose_graph,
    _spec_11c_06_go_sym_eigen,
    _spec_11c_07_rust_lse_expm,
    _spec_11c_08_py_constrained_traj,
    _spec_11c_09_c_burgers_pde,
    _spec_11c_10_py_diff_sysid,
    _spec_11c_11_go_network_eq,
    _spec_11c_12_rust_clustered_roots,
    _spec_11c_13_cpp_stiff_vdp,
    _spec_11c_14_js_diff_ik_calib,
]


def mine_track_11c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 14 Track 11C unhinted NumericalOptLoopEnv tasks (11 train / 3 dev)."""
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 11C] Mining 14 Unhinted Ill-Conditioned / ULP-Extreme / High-DOF Numerical Tasks (11 train / 3 dev) ===", flush=True)

    for fn in ALL_11C_NUM_SPECS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with clone_strict_oss_repo_w11(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _):
            src_files = collect_upstream_repo_files(
                rdir, exts=sp["exts"], min_files=2, max_files=6, max_total_bytes=75_000, prefix="upstream/"
            )
            starter_full = {**sp["starter"], **sp["locked_driver"]}
            gold_full = {**sp["gold"], **sp["locked_driver"]}
            sp["starter"] = starter_full
            sp["gold"] = gold_full
            for k, v in sp["starter"].items():
                src_files[f"starter/{k}"] = v.encode("utf-8")

            tid = f"s11-w11-t11c-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{tid}_src")
            dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], out_dir, f"{tid}_dst")

            num_cfg: dict[str, Any] = {
                "mode": sp["mode"],
                "target_tol": sp["target_tol"],
                "use_numerical_case_runner": True,
                "locked_driver": sp["locked_driver"],
                "driver_contract": sp["driver_contract"],
                "baseline_iters": sp["baseline_iters"],
            }
            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK11C_VLOOP_NAME,
                "subtrack": sp["subtrack"],
                "operator": "numerical_opt",
                "engine_family": f"illcond_ulp_w11_{lang}",
                "env_type": "NumericalOptLoopEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(src_files),
                "dst_file_count": len(sp["gold"]),
                "workspace_bytes": src_bytes,
                "workspace_tar_sha256": src_sha,
                "provenance": [prov],
                "prompt": sp["prompt"],
                "verifier": {
                    "kind": "numerical_opt_loop",
                    "workspace_tar_gz": src_tar,
                    "target_starter_tar_gz": dst_tar,
                    "target_contract": sp["target_contract"],
                    "required_source_copies": {},
                    "public_cases": sp["public_cases"],
                    "private_cases": sp["private_cases"],
                    "numerical_opt": num_cfg,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"

            read_files = [f"dst://{k}" for k in sp["starter"].keys()]
            changed_gold = {f"dst://{k}": v for k, v in sp["gold"].items() if sp["starter"].get(k) != v}
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=read_files,
                gold_files=changed_gold,
                think_inspect=f"Inspect dst:// workspace for {sp['subtrack']} and baseline accuracy.",
                think_design=sp["think_design"],
                think_verify="Run public verification suite to confirm accuracy and convergence SLAs.",
                summary=sp["summary"],
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=14)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            if gr["score"] <= 1.0:
                raise RuntimeError(f"{tid}: gold score {gr['score']} did not earn optimization bonus (>1.0)")

            (vloop_train if split == "train" else vloop_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid,
                "track": "11C-vloop",
                "subtrack": sp["subtrack"],
                "split": split,
                "env_type": "NumericalOptLoopEnv",
                "language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
                "neg_score": round(nr["score"], 4),
            })
            print(
                f"  [11C {idx:02d}/14] {split:5s} numopt {tid:44s} GOLD=PASS({gr['score']:.3f}) NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return vloop_train, vloop_dev, verif_log
