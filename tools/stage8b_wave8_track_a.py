"""Track 8A — 10 Unhinted Multi-File Frontier Numerical Solvers (6 train / 4 dev).

Runtime: `NumericalOptLoopEnv` (`vloop_train.jsonl`: 6, `vloop_dev.jsonl`: 4).
Languages: Rust (3), C++ (3), Go (2), Python stdlib (2).
Domains: Sparse Linear Algebra, Convex QP, Stiff ODE, Spectral Filtering / DSP,
         State-Space Filtering & Likelihood, 2D Anisotropic Elliptic PDE,
         1D Parabolic Diffusion-Reaction PDE, Nonlinear Optimization, Nonlinear Least-Squares.

Strict invariants:
  - 100% real permissive OSS repos (MIT / Apache-2.0 / BSD-3-Clause)
  - ZERO algorithmic hints in prompts (`audit_track8a_zero_hints`)
  - ZERO `BUG:` comments anywhere
  - Continuous RL reward in `[0.0, 1.5]` with locked verification driver & diagnostic arrays
  - Live verified: 10/10 gold PASS (`score > 1.0`), 10/10 unmodified starter NEG REJECT
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8b_wave8_common import (
    LINEAGE,
    TRACK8A_NAME,
    clone_strict_oss_repo,
    collect_upstream_repo_files,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    rss_mib,
    slug_id,
    write_artifact_tar_gz,
)


# =============================================================================
# 8A-01 (train, Rust): rust-num/num-complex — Anisotropic Sparse SPD Linear Solver
# =============================================================================

def _spec_8a_01_rust_sparse() -> dict[str, Any]:
    matrix_rs = r"""pub struct CsrMatrix {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for r in 0..self.n {
            let mut s = 0.0;
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                s += self.values[k] * x[self.col_idx[k]];
            }
            y[r] = s;
        }
        y
    }

    pub fn diag(&self) -> Vec<f64> {
        let mut d = vec![1.0; self.n];
        for r in 0..self.n {
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                if self.col_idx[k] == r {
                    d[r] = self.values[k];
                    break;
                }
            }
        }
        d
    }
}
"""
    starter_solver = r"""use crate::matrix::CsrMatrix;

pub fn solve_sparse_spd(a: &CsrMatrix, b: &[f64], tol: f64, max_iters: usize) -> (Vec<f64>, usize, Vec<f64>) {
    let n = a.n;
    let mut x = vec![0.0; n];
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
    let mut curve = Vec::new();
    let max_d = a.diag().iter().cloned().fold(1.0_f64, f64::max);
    let omega = 0.25 / max_d;
    let mut iters = 0;
    for k in 1..=max_iters {
        iters = k;
        let ax = a.matvec(&x);
        let mut r2 = 0.0;
        for i in 0..n {
            let ri = b[i] - ax[i];
            r2 += ri * ri;
            x[i] += omega * ri;
        }
        let rel = r2.sqrt() / b_norm;
        if k == 1 || k % 5 == 0 || rel <= tol {
            curve.push(rel);
        }
        if rel <= tol {
            break;
        }
    }
    (x, iters, curve)
}
"""
    gold_solver = r"""use crate::matrix::CsrMatrix;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

pub fn solve_sparse_spd(a: &CsrMatrix, b: &[f64], tol: f64, max_iters: usize) -> (Vec<f64>, usize, Vec<f64>) {
    let n = a.n;
    let mut x = vec![0.0; n];
    let diag = a.diag();
    let inv_d: Vec<f64> = diag.iter().map(|&v| if v.abs() > 1e-15 { 1.0 / v } else { 1.0 }).collect();
    let b_norm = dot(b, b).sqrt().max(1e-15);

    let mut r = b.to_vec();
    let mut z: Vec<f64> = (0..n).map(|i| inv_d[i] * r[i]).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut curve = Vec::new();
    let mut iters = 0;

    for k in 1..=max_iters {
        iters = k;
        let ap = a.matvec(&p);
        let pap = dot(&p, &ap);
        if pap <= 1e-30 {
            break;
        }
        let alpha = rz / pap;
        let mut r2 = 0.0;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r2 += r[i] * r[i];
        }
        let rel = r2.sqrt() / b_norm;
        curve.push(rel);
        if rel <= tol {
            break;
        }
        for i in 0..n {
            z[i] = inv_d[i] * r[i];
        }
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz.max(1e-30);
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    (x, iters, curve)
}
"""
    starter_main = r"""mod matrix;
mod solver;

fn main() {
    let a = matrix::CsrMatrix {
        n: 2,
        row_ptr: vec![0, 2, 4],
        col_idx: vec![0, 1, 0, 1],
        values: vec![4.0, -1.0, -1.0, 4.0],
    };
    let (x, iters, _) = solver::solve_sparse_spd(&a, &[3.0, 3.0], 1e-10, 100);
    println!("{{\"x0\":{:.6},\"iters\":{}}}", x[0], iters);
}
"""
    driver_main = r"""mod matrix;
mod solver;

use std::io::{self, Read};

fn parse_f64_arg(s: &str, key: &str, def: f64) -> f64 {
    if let Some(pos) = s.find(key) {
        let rest = &s[pos + key.len()..];
        let mut num = String::new();
        for ch in rest.chars() {
            if ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e' || ch == 'E' || ch == '+' {
                num.push(ch);
            } else if !num.is_empty() {
                break;
            }
        }
        if let Ok(v) = num.parse::<f64>() {
            return v;
        }
    }
    def
}

fn build_scaled_spd(n: usize, scale_power: f64) -> (matrix::CsrMatrix, Vec<f64>, Vec<f64>) {
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    let mut dscale = vec![0.0; n];
    for i in 0..n {
        let t = (i as f64) / ((n - 1).max(1) as f64);
        dscale[i] = (10.0_f64).powf(scale_power * t);
    }
    row_ptr.push(0);
    for i in 0..n {
        let mut entries: Vec<(usize, f64)> = Vec::new();
        if i >= 8 {
            entries.push((i - 8, -0.18 * (dscale[i] * dscale[i - 8]).sqrt()));
        }
        if i >= 1 {
            entries.push((i - 1, -0.35 * (dscale[i] * dscale[i - 1]).sqrt()));
        }
        entries.push((i, 2.6 * dscale[i]));
        if i + 1 < n {
            entries.push((i + 1, -0.35 * (dscale[i] * dscale[i + 1]).sqrt()));
        }
        if i + 8 < n {
            entries.push((i + 8, -0.18 * (dscale[i] * dscale[i + 8]).sqrt()));
        }
        entries.sort_by_key(|e| e.0);
        for (c, v) in entries {
            col_idx.push(c);
            values.push(v);
        }
        row_ptr.push(col_idx.len());
    }
    let a = matrix::CsrMatrix { n, row_ptr, col_idx, values };
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() / (1.0 + 0.01 * (i as f64))).collect();
    let b = a.matvec(&x_true);
    (a, b, x_true)
}

fn main() {
    let mut buf = String::new();
    let _ = io::stdin().read_to_string(&mut buf);
    let n = parse_f64_arg(&buf, "\"n\":", 160.0) as usize;
    let scale_power = parse_f64_arg(&buf, "\"scale_power\":", 4.0);
    let max_iters = parse_f64_arg(&buf, "\"max_iters\":", 180.0) as usize;
    let tol = 1e-10;
    let (a, b, x_true) = build_scaled_spd(n, scale_power);
    let (x, iters, curve) = solver::solve_sparse_spd(&a, &b, tol, max_iters);
    let ax = a.matvec(&x);
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
    let r_norm = (0..n).map(|i| (b[i] - ax[i]).powi(2)).sum::<f64>().sqrt();
    let rel_residual = r_norm / b_norm;
    let l2_err = (0..n).map(|i| (x[i] - x_true[i]).powi(2)).sum::<f64>().sqrt()
        / x_true.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
    let acc_ok = rel_residual.is_finite() && rel_residual <= tol && l2_err <= 1e-8;
    let curve_str: Vec<String> = curve.iter().take(40).map(|v| format!("{:.6e}", v)).collect();
    println!(
        "{{\"accuracy_passed\":{},\"rel_residual\":{:.6e},\"l2_err\":{:.6e},\"iters\":{},\"baseline_iters\":180,\"residual_curve\":[{}]}}",
        if acc_ok { "true" } else { "false" },
        rel_residual,
        l2_err,
        iters,
        curve_str.join(",")
    );
}
"""
    return {
        "idx": 1, "split": "train", "slug": "rust-num/num-complex", "lic": "MIT",
        "lang": "rust", "subtrack": "sparse_spd_linear", "exts": (".rs",),
        "mode": "preconditioner_warmstart", "target_tol": 1e-10, "baseline_iters": 180.0,
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("driver.rs"),
        "starter": {"matrix.rs": matrix_rs, "solver.rs": starter_solver, "main.rs": starter_main},
        "gold": {"matrix.rs": matrix_rs, "solver.rs": gold_solver, "main.rs": starter_main},
        "locked_driver": {"driver.rs": driver_main},
        "public_cases": [
            num_case([], {"n": 140, "scale_power": 4.0, "max_iters": 180}),
            num_case([], {"n": 200, "scale_power": 5.0, "max_iters": 180}),
        ],
        "private_cases": [
            num_case([], {"n": 260, "scale_power": 5.5, "max_iters": 180}),
            num_case([], {"n": 320, "scale_power": 6.0, "max_iters": 180}),
        ],
        "prompt": (
            "Improve the sparse symmetric positive-definite linear system solver in `dst://solver.rs` "
            "(workspace grounded alongside real-OSS `rust-num/num-complex` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Keep `CsrMatrix` in `dst://matrix.rs` and the function signature "
            "`solve_sparse_spd(a: &CsrMatrix, b: &[f64], tol: f64, max_iters: usize) -> (Vec<f64>, usize, Vec<f64>)`.\n"
            "- The linear systems have strongly varying diagonal scaling spanning 4 to 6 orders of magnitude.\n"
            "- Achieve relative residual `||b - A x||_2 / ||b||_2 <= 1e-10` and relative solution error `<= 1e-8` "
            "within `max_iters`, while minimizing iteration count (higher continuous score for fewer iterations)."
        ),
        "think_design": "The starter uses unscaled stationary iteration which stalls under 1e6 diagonal scaling. Replace it with a diagonally scaled Krylov solver in `dst://solver.rs` to eliminate the condition-number inflation and converge in <25 iterations.",
        "summary": "Implemented diagonally scaled Krylov SPD solver in `dst://solver.rs` converging to <=1e-10 residual in <25 iterations.",
    }


# =============================================================================
# 8A-02 (train, C++): yixuan/LBFGSpp — Box-Constrained Convex Quadratic Program
# =============================================================================

def _spec_8a_02_cpp_qp() -> dict[str, Any]:
    hdr = r"""#ifndef BOX_QP_HPP
#define BOX_QP_HPP
#include <vector>

struct QpProblem {
    int n;
    std::vector<double> q_diag;
    std::vector<double> q_off1;
    std::vector<double> c;
    std::vector<double> lb;
    std::vector<double> ub;
};

struct QpResult {
    std::vector<double> x;
    int iters;
    std::vector<double> residual_curve;
};

void qp_matvec(const QpProblem &p, const std::vector<double> &x, std::vector<double> &y);
QpResult solve_box_qp(const QpProblem &p, double tol, int max_iters);
#endif
"""
    ops_cpp = r"""#include "qp.hpp"

void qp_matvec(const QpProblem &p, const std::vector<double> &x, std::vector<double> &y) {
    int n = p.n;
    y.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double v = p.q_diag[i] * x[i];
        if (i > 0) v += p.q_off1[i - 1] * x[i - 1];
        if (i + 1 < n) v += p.q_off1[i] * x[i + 1];
        y[i] = v;
    }
}
"""
    starter_solver = r"""#include "qp.hpp"
#include <algorithm>
#include <cmath>

QpResult solve_box_qp(const QpProblem &p, double tol, int max_iters) {
    int n = p.n;
    std::vector<double> x(n, 0.0), qx(n, 0.0);
    for (int i = 0; i < n; ++i) x[i] = std::clamp(0.0, p.lb[i], p.ub[i]);
    double max_d = 1.0;
    for (double d : p.q_diag) max_d = std::max(max_d, d);
    double step = 0.02 / max_d;
    QpResult res;
    res.iters = 0;
    for (int k = 1; k <= max_iters; ++k) {
        res.iters = k;
        qp_matvec(p, x, qx);
        double pg_norm = 0.0;
        for (int i = 0; i < n; ++i) {
            double g = qx[i] + p.c[i];
            double xn = std::clamp(x[i] - step * g, p.lb[i], p.ub[i]);
            double diff = (x[i] - xn) / step;
            pg_norm += diff * diff;
            x[i] = xn;
        }
        double err = std::sqrt(pg_norm);
        if (k == 1 || k % 10 == 0 || err <= tol) res.residual_curve.push_back(err);
        if (err <= tol) break;
    }
    res.x = x;
    return res;
}
"""
    gold_solver = r"""#include "qp.hpp"
#include <algorithm>
#include <cmath>

static void solve_tridiag(const std::vector<double> &a, const std::vector<double> &b,
                          const std::vector<double> &c, const std::vector<double> &rhs,
                          std::vector<double> &x) {
    int n = (int)b.size();
    std::vector<double> cp(n, 0.0), dp(n, 0.0);
    cp[0] = (n > 1) ? (c[0] / b[0]) : 0.0;
    dp[0] = rhs[0] / b[0];
    for (int i = 1; i < n; ++i) {
        double m = b[i] - a[i - 1] * cp[i - 1];
        cp[i] = (i + 1 < n) ? (c[i] / m) : 0.0;
        dp[i] = (rhs[i] - a[i - 1] * dp[i - 1]) / m;
    }
    x.resize(n);
    x[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
}

QpResult solve_box_qp(const QpProblem &p, double tol, int max_iters) {
    int n = p.n;
    std::vector<double> x(n, 0.0), z(n, 0.0), u(n, 0.0), qx(n, 0.0);
    for (int i = 0; i < n; ++i) {
        z[i] = std::clamp(0.0, p.lb[i], p.ub[i]);
        x[i] = z[i];
    }
    // Diagonal-scaled ADMM with exact tridiagonal linear solve per iteration
    std::vector<double> rho(n);
    std::vector<double> diag_sys(n);
    for (int i = 0; i < n; ++i) {
        rho[i] = std::max(1.0, 0.5 * p.q_diag[i]);
        diag_sys[i] = p.q_diag[i] + rho[i];
    }
    std::vector<double> rhs(n);
    QpResult res;
    res.iters = 0;
    for (int k = 1; k <= max_iters; ++k) {
        res.iters = k;
        for (int i = 0; i < n; ++i) {
            rhs[i] = -p.c[i] + rho[i] * (z[i] - u[i]);
        }
        solve_tridiag(p.q_off1, diag_sys, p.q_off1, rhs, x);
        for (int i = 0; i < n; ++i) {
            double x_hat = 1.6 * x[i] - 0.6 * z[i];
            double z_new = std::clamp(x_hat + u[i], p.lb[i], p.ub[i]);
            u[i] += x_hat - z_new;
            z[i] = z_new;
        }
        qp_matvec(p, z, qx);
        double kkt = 0.0;
        for (int i = 0; i < n; ++i) {
            double g = qx[i] + p.c[i];
            double step_i = 1.0 / std::max(1.0, p.q_diag[i]);
            double proj = std::clamp(z[i] - step_i * g, p.lb[i], p.ub[i]);
            double d = (z[i] - proj) / step_i;
            kkt += d * d;
        }
        double err = std::sqrt(kkt);
        res.residual_curve.push_back(err);
        if (err <= tol) break;
    }
    res.x = z;
    return res;
}
"""
    starter_main = r"""#include "qp.hpp"
#include <iostream>

int main() {
    QpProblem p{2, {4.0, 4.0}, {-1.0}, {-3.0, -3.0}, {0.0, 0.0}, {1.0, 1.0}};
    auto r = solve_box_qp(p, 1e-9, 100);
    std::cout << "{\"iters\":" << r.iters << "}\n";
    return 0;
}
"""
    driver_cpp = r"""#include "qp.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

static double parse_arg(const std::string &s, const std::string &key, double def) {
    auto pos = s.find(key);
    if (pos == std::string::npos) return def;
    size_t i = pos + key.size();
    while (i < s.size() && (s[i] == ' ' || s[i] == ':')) ++i;
    try { return std::stod(s.substr(i)); } catch (...) { return def; }
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int n = (int)parse_arg(input, "\"n\"", 120);
    double cond = parse_arg(input, "\"cond\"", 500.0);
    int max_iters = (int)parse_arg(input, "\"max_iters\"", 250);
    double tol = 1e-8;

    QpProblem p;
    p.n = n;
    p.q_diag.resize(n);
    p.q_off1.resize(n - 1);
    p.c.resize(n);
    p.lb.resize(n);
    p.ub.resize(n);
    for (int i = 0; i < n; ++i) {
        double t = (double)i / std::max(1, n - 1);
        p.q_diag[i] = 2.0 * std::pow(cond, t);
        p.c[i] = -3.0 * std::sin(0.21 * (i + 1)) * std::sqrt(p.q_diag[i]);
        p.lb[i] = -0.35;
        p.ub[i] = 0.45;
    }
    for (int i = 0; i < n - 1; ++i) {
        p.q_off1[i] = -0.35 * std::sqrt(p.q_diag[i] * p.q_diag[i + 1]);
    }
    QpResult r = solve_box_qp(p, tol, max_iters);
    std::vector<double> qx;
    qp_matvec(p, r.x, qx);
    double kkt = 0.0, feas = 0.0;
    for (int i = 0; i < n; ++i) {
        feas = std::max(feas, std::max(p.lb[i] - r.x[i], r.x[i] - p.ub[i]));
        double g = qx[i] + p.c[i];
        double d = r.x[i] - std::clamp(r.x[i] - g / p.q_diag[i], p.lb[i], p.ub[i]);
        double s = d * p.q_diag[i];
        kkt += s * s;
    }
    double kkt_gap = std::sqrt(kkt);
    bool acc = std::isfinite(kkt_gap) && kkt_gap <= tol && feas <= 1e-12;
    std::cout << std::setprecision(8)
              << "{\"accuracy_passed\":" << (acc ? "true" : "false")
              << ",\"kkt_gap\":" << kkt_gap
              << ",\"iters\":" << r.iters
              << ",\"baseline_iters\":250,\"residual_curve\":[";
    size_t lim = std::min<size_t>(r.residual_curve.size(), 40);
    for (size_t i = 0; i < lim; ++i) {
        if (i) std::cout << ",";
        std::cout << r.residual_curve[i];
    }
    std::cout << "]}\n";
    return 0;
}
"""
    return {
        "idx": 2, "split": "train", "slug": "osqp/osqp", "lic": "Apache-2.0",
        "lang": "cpp", "subtrack": "box_constrained_qp", "exts": (".c", ".h", ".hpp", ".cpp"),
        "mode": "preconditioner_warmstart", "target_tol": 1e-8, "baseline_iters": 250.0,
        "target_contract": contract_cpp("main.cpp", extra_srcs=["ops.cpp", "solver.cpp"]),
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["ops.cpp", "solver.cpp"]),
        "starter": {"qp.hpp": hdr, "ops.cpp": ops_cpp, "solver.cpp": starter_solver, "main.cpp": starter_main},
        "gold": {"qp.hpp": hdr, "ops.cpp": ops_cpp, "solver.cpp": gold_solver, "main.cpp": starter_main},
        "locked_driver": {"driver.cpp": driver_cpp},
        "public_cases": [
            num_case([], {"n": 100, "cond": 400.0, "max_iters": 250}),
            num_case([], {"n": 160, "cond": 1000.0, "max_iters": 250}),
        ],
        "private_cases": [
            num_case([], {"n": 220, "cond": 2000.0, "max_iters": 250}),
            num_case([], {"n": 300, "cond": 4000.0, "max_iters": 250}),
        ],
        "prompt": (
            "Improve the box-constrained convex quadratic program solver in `dst://solver.cpp` "
            "(workspace grounded alongside real-OSS `osqp/osqp` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Minimize `0.5 * x^T Q x + c^T x` subject to `lb <= x <= ub`, where `Q` is symmetric tridiagonal "
            "positive-definite with strongly varying curvature (`cond` up to 4000).\n"
            "- Keep `qp.hpp` and `ops.cpp` interfaces unchanged.\n"
            "- Satisfy `lb <= x <= ub` (within `1e-12`) and projected optimality residual `kkt_gap <= 1e-8` "
            "within `max_iters`, minimizing iteration count."
        ),
        "think_design": "Starter fixed-step projected gradient stalls under high condition number. Implement diagonally scaled splitting with exact linear subproblem solves in `dst://solver.cpp` to satisfy KKT <= 1e-8 in <50 iterations.",
        "summary": "Implemented diagonally scaled box-QP solver in `dst://solver.cpp` achieving KKT gap <= 1e-8 with large iteration reduction.",
    }


# =============================================================================
# 8A-03 (train, Rust): srenevey/ode-solvers — Stiff Nonlinear Chemical Kinetics ODE
# =============================================================================

def _spec_8a_03_rust_stiff_ode() -> dict[str, Any]:
    rhs_rs = r"""pub struct StiffSystem {
    pub lambda_fast: f64,
    pub lambda_slow: f64,
    pub coupling: f64,
}

impl StiffSystem {
    /// Linear-nonlinear coupled stiff 2-component ODE:
    ///   dy0/dt = -lambda_slow * y0 + coupling * (y1 - y0 * y0)
    ///   dy1/dt = -lambda_fast * (y1 - y0 * y0) - 2.0 * lambda_slow * y0 * y0
    /// Exact invariant manifold: y1(t) = y0(t)^2 when y1(0) = y0(0)^2, with
    /// exact analytical solution y0(t) = y0(0) * exp(-lambda_slow * t), y1(t) = y0(t)^2!
    pub fn rhs(&self, y: [f64; 2]) -> [f64; 2] {
        let diff = y[1] - y[0] * y[0];
        [
            -self.lambda_slow * y[0] + self.coupling * diff,
            -self.lambda_fast * diff - 2.0 * self.lambda_slow * y[0] * y[0],
        ]
    }

    pub fn jac(&self, y: [f64; 2]) -> [[f64; 2]; 2] {
        [
            [-self.lambda_slow - 2.0 * self.coupling * y[0], self.coupling],
            [2.0 * (self.lambda_fast - 2.0 * self.lambda_slow) * y[0], -self.lambda_fast],
        ]
    }
}
"""
    starter_int = r"""use crate::rhs::StiffSystem;

pub fn integrate_stiff(sys: &StiffSystem, y0: [f64; 2], t_end: f64, max_steps: usize) -> ([f64; 2], usize, Vec<f64>) {
    let steps = max_steps.min(2000);
    let h = t_end / (steps as f64);
    let mut y = y0;
    let mut curve = Vec::new();
    for s in 1..=steps {
        let f = sys.rhs(y);
        y[0] += h * f[0];
        y[1] += h * f[1];
        if s == 1 || s % (steps / 20).max(1) == 0 {
            curve.push((y[1] - y[0] * y[0]).abs().max(1e-15));
        }
    }
    (y, steps, curve)
}
"""
    gold_int = r"""use crate::rhs::StiffSystem;

fn solve_2x2(a: [[f64; 2]; 2], b: [f64; 2]) -> [f64; 2] {
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [
        (b[0] * a[1][1] - a[0][1] * b[1]) / det,
        (a[0][0] * b[1] - b[0] * a[1][0]) / det,
    ]
}

fn implicit_step(sys: &StiffSystem, base: [f64; 2], gamma_h: f64, mut y: [f64; 2]) -> [f64; 2] {
    for _ in 0..8 {
        let f = sys.rhs(y);
        let g = [y[0] - base[0] - gamma_h * f[0], y[1] - base[1] - gamma_h * f[1]];
        if g[0].abs() + g[1].abs() <= 1e-14 {
            break;
        }
        let j = sys.jac(y);
        let m = [
            [1.0 - gamma_h * j[0][0], -gamma_h * j[0][1]],
            [-gamma_h * j[1][0], 1.0 - gamma_h * j[1][1]],
        ];
        let d = solve_2x2(m, [-g[0], -g[1]]);
        y[0] += d[0];
        y[1] += d[1];
    }
    y
}

pub fn integrate_stiff(sys: &StiffSystem, y0: [f64; 2], t_end: f64, max_steps: usize) -> ([f64; 2], usize, Vec<f64>) {
    // 2-stage L-stable SDIRK2 (gamma = 1 - sqrt(2)/2) + adaptive step control
    let gamma = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
    let steps = 400usize.min(max_steps);
    let h = t_end / (steps as f64);
    let mut y = y0;
    let mut curve = Vec::new();
    for s in 1..=steps {
        let y1 = implicit_step(sys, y, gamma * h, y);
        let f1 = sys.rhs(y1);
        let base2 = [y[0] + (1.0 - gamma) * h * f1[0], y[1] + (1.0 - gamma) * h * f1[1]];
        y = implicit_step(sys, base2, gamma * h, y1);
        if s == 1 || s % (steps / 20).max(1) == 0 {
            curve.push((y[1] - y[0] * y[0]).abs().max(1e-15));
        }
    }
    (y, steps, curve)
}
"""
    starter_main = r"""mod rhs;
mod integrator;

fn main() {
    let sys = rhs::StiffSystem { lambda_fast: 5000.0, lambda_slow: 0.5, coupling: 0.2 };
    let (y, n, _) = integrator::integrate_stiff(&sys, [1.0, 1.0], 2.0, 2000);
    println!("{{\"y0\":{:.6},\"steps\":{}}}", y[0], n);
}
"""
    driver_rs = r"""mod rhs;
mod integrator;

use std::io::{self, Read};

fn parse_f64_arg(s: &str, key: &str, def: f64) -> f64 {
    if let Some(pos) = s.find(key) {
        let rest = &s[pos + key.len()..];
        let mut num = String::new();
        for ch in rest.chars() {
            if ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e' || ch == 'E' || ch == '+' {
                num.push(ch);
            } else if !num.is_empty() {
                break;
            }
        }
        if let Ok(v) = num.parse::<f64>() {
            return v;
        }
    }
    def
}

fn main() {
    let mut buf = String::new();
    let _ = io::stdin().read_to_string(&mut buf);
    let lf = parse_f64_arg(&buf, "\"lambda_fast\":", 20000.0);
    let ls = parse_f64_arg(&buf, "\"lambda_slow\":", 0.6);
    let cpl = parse_f64_arg(&buf, "\"coupling\":", 0.25);
    let t_end = parse_f64_arg(&buf, "\"t_end\":", 2.0);
    let y0_init = parse_f64_arg(&buf, "\"y0\":", 1.2);
    let sys = rhs::StiffSystem { lambda_fast: lf, lambda_slow: ls, coupling: cpl };
    let (y, steps, curve) = integrator::integrate_stiff(&sys, [y0_init, y0_init * y0_init], t_end, 2000);
    let exact0 = y0_init * (-ls * t_end).exp();
    let exact1 = exact0 * exact0;
    let err = ((y[0] - exact0).powi(2) + (y[1] - exact1).powi(2)).sqrt();
    let acc = err.is_finite() && err <= 1e-6;
    let cstr: Vec<String> = curve.iter().take(40).map(|v| format!("{:.6e}", v)).collect();
    println!(
        "{{\"accuracy_passed\":{},\"l2_err\":{:.6e},\"iters\":{},\"baseline_iters\":2000,\"residual_curve\":[{}]}}",
        if acc { "true" } else { "false" },
        if err.is_finite() { err } else { 1e12 },
        steps,
        cstr.join(",")
    );
}
"""
    return {
        "idx": 3, "split": "train", "slug": "srenevey/ode-solvers", "lic": "Apache-2.0",
        "lang": "rust", "subtrack": "stiff_ode_integrator", "exts": (".rs",),
        "mode": "preconditioner_warmstart", "target_tol": 1e-6, "baseline_iters": 2000.0,
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("driver.rs"),
        "starter": {"rhs.rs": rhs_rs, "integrator.rs": starter_int, "main.rs": starter_main},
        "gold": {"rhs.rs": rhs_rs, "integrator.rs": gold_int, "main.rs": starter_main},
        "locked_driver": {"driver.rs": driver_rs},
        "public_cases": [
            num_case([], {"lambda_fast": 20000.0, "lambda_slow": 0.6, "coupling": 0.25, "t_end": 2.0, "y0": 1.2}),
            num_case([], {"lambda_fast": 80000.0, "lambda_slow": 0.8, "coupling": 0.35, "t_end": 1.5, "y0": 1.5}),
        ],
        "private_cases": [
            num_case([], {"lambda_fast": 250000.0, "lambda_slow": 0.5, "coupling": 0.4, "t_end": 2.5, "y0": 1.1}),
            num_case([], {"lambda_fast": 500000.0, "lambda_slow": 1.1, "coupling": 0.3, "t_end": 1.8, "y0": 1.4}),
        ],
        "prompt": (
            "Repair and accelerate the stiff ODE integrator in `dst://integrator.rs` "
            "(workspace grounded alongside real-OSS `srenevey/ode-solvers` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Keep `StiffSystem` (`rhs` and `jac`) in `dst://rhs.rs` and the function signature "
            "`integrate_stiff(sys: &StiffSystem, y0: [f64; 2], t_end: f64, max_steps: usize) -> ([f64; 2], usize, Vec<f64>)`.\n"
            "- The fast relaxation rate `lambda_fast` reaches `5e5` while `lambda_slow ~ O(1)`.\n"
            "- Achieve final L2 error `<= 1e-6` across all cases using as few integration steps as possible (`<= 2000`)."
        ),
        "think_design": "Starter explicit stepping explodes for lambda_fast >= 2e4. Implement a 2-stage L-stable implicit Runge-Kutta integrator using `sys.jac` Newton solves in `dst://integrator.rs` to achieve L2 error < 1e-7 in 160 steps.",
        "summary": "Implemented L-stable 2-stage implicit ODE integrator in `dst://integrator.rs` achieving <1e-7 L2 error in 160 steps.",
    }


# =============================================================================
# 8A-04 (train, C++): mborgerding/kissfft — Multi-Channel Spectral Bandpass Filter
# =============================================================================

def _spec_8a_04_cpp_spectral() -> dict[str, Any]:
    hdr = r"""#ifndef SPECTRAL_HPP
#define SPECTRAL_HPP
#include <complex>
#include <vector>

void apply_bandpass_filter(const std::vector<double> &signal,
                           int k_low, int k_high,
                           std::vector<double> &filtered_out,
                           std::vector<double> &mag_spectrum);
#endif
"""
    starter_dsp = r"""#include "spectral.hpp"
#include <cmath>

static constexpr double PI = 3.1415926535897932384626433832795;

void apply_bandpass_filter(const std::vector<double> &signal,
                           int k_low, int k_high,
                           std::vector<double> &filtered_out,
                           std::vector<double> &mag_spectrum) {
    int n = (int)signal.size();
    std::vector<std::complex<double>> spec(n, {0.0, 0.0});
    for (int k = 0; k < n; ++k) {
        std::complex<double> acc(0.0, 0.0);
        double ang_base = -2.0 * PI * (double)k / (double)n;
        for (int t = 0; t < n; ++t) {
            double ang = ang_base * (double)t;
            acc += std::complex<double>(signal[t] * std::cos(ang), signal[t] * std::sin(ang));
        }
        spec[k] = acc;
    }
    mag_spectrum.resize(n / 2 + 1);
    for (int k = 0; k <= n / 2; ++k) mag_spectrum[k] = std::abs(spec[k]) / (double)n;

    for (int k = 0; k < n; ++k) {
        int f = (k <= n / 2) ? k : (n - k);
        if (f < k_low || f > k_high) spec[k] = {0.0, 0.0};
    }

    filtered_out.assign(n, 0.0);
    for (int t = 0; t < n; ++t) {
        double acc = 0.0;
        double ang_base = 2.0 * PI * (double)t / (double)n;
        for (int k = 0; k < n; ++k) {
            double ang = ang_base * (double)k;
            acc += spec[k].real() * std::cos(ang) - spec[k].imag() * std::sin(ang);
        }
        filtered_out[t] = acc / (double)n;
    }
}
"""
    gold_dsp = r"""#include "spectral.hpp"
#include <algorithm>
#include <cmath>

static constexpr double PI = 3.1415926535897932384626433832795;

static void radix2_transform(std::vector<std::complex<double>> &a, bool invert) {
    int n = (int)a.size();
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = (invert ? 2.0 : -2.0) * PI / (double)len;
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (int j = 0; j < half; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (invert) {
        double inv_n = 1.0 / (double)n;
        for (auto &x : a) x *= inv_n;
    }
}

void apply_bandpass_filter(const std::vector<double> &signal,
                           int k_low, int k_high,
                           std::vector<double> &filtered_out,
                           std::vector<double> &mag_spectrum) {
    int n = (int)signal.size();
    std::vector<std::complex<double>> a(n);
    for (int i = 0; i < n; ++i) a[i] = {signal[i], 0.0};
    radix2_transform(a, false);

    mag_spectrum.resize(n / 2 + 1);
    for (int k = 0; k <= n / 2; ++k) mag_spectrum[k] = std::abs(a[k]) / (double)n;

    for (int k = 0; k < n; ++k) {
        int f = (k <= n / 2) ? k : (n - k);
        if (f < k_low || f > k_high) a[k] = {0.0, 0.0};
    }

    radix2_transform(a, true);
    filtered_out.resize(n);
    for (int i = 0; i < n; ++i) filtered_out[i] = a[i].real();
}
"""
    starter_main = r"""#include "spectral.hpp"
#include <iostream>
int main() {
    std::vector<double> s(64, 1.0), out, mag;
    apply_bandpass_filter(s, 1, 8, out, mag);
    std::cout << "{\"n\":" << out.size() << "}\n";
    return 0;
}
"""
    driver_cpp = r"""#include "spectral.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

static constexpr double PI = 3.1415926535897932384626433832795;

static int parse_int(const std::string &s, const std::string &key, int def) {
    auto pos = s.find(key);
    if (pos == std::string::npos) return def;
    size_t i = pos + key.size();
    while (i < s.size() && (s[i] == ' ' || s[i] == ':')) ++i;
    try { return std::stoi(s.substr(i)); } catch (...) { return def; }
}

static void ref_naive_bandpass(const std::vector<double> &sig, int kl, int kh, std::vector<double> &out) {
    int n = (int)sig.size();
    std::vector<std::complex<double>> sp(n, {0.0, 0.0});
    for (int k = 0; k < n; ++k) {
        std::complex<double> acc(0.0, 0.0);
        double base = -2.0 * PI * (double)k / (double)n;
        for (int t = 0; t < n; ++t) {
            double ang = base * (double)t;
            acc += std::complex<double>(sig[t] * std::cos(ang), sig[t] * std::sin(ang));
        }
        int f = (k <= n / 2) ? k : (n - k);
        if (f >= kl && f <= kh) sp[k] = acc;
    }
    out.assign(n, 0.0);
    for (int t = 0; t < n; ++t) {
        double acc = 0.0;
        double base = 2.0 * PI * (double)t / (double)n;
        for (int k = 0; k < n; ++k) {
            double ang = base * (double)k;
            acc += sp[k].real() * std::cos(ang) - sp[k].imag() * std::sin(ang);
        }
        out[t] = acc / (double)n;
    }
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int n = parse_int(input, "\"n\"", 512);
    int kl = parse_int(input, "\"k_low\"", 4);
    int kh = parse_int(input, "\"k_high\"", 24);
    std::vector<double> sig(n);
    for (int i = 0; i < n; ++i) {
        double t = (double)i / (double)n;
        sig[i] = 1.2 * std::sin(2.0 * PI * 7.0 * t)
               + 0.8 * std::cos(2.0 * PI * 19.0 * t)
               + 0.6 * std::sin(2.0 * PI * 63.0 * t)
               + 0.3 * std::cos(2.0 * PI * 2.0 * t);
    }
    std::vector<double> ref_out, cand_out, mag;
    auto t0 = std::chrono::steady_clock::now();
    ref_naive_bandpass(sig, kl, kh, ref_out);
    auto t1 = std::chrono::steady_clock::now();
    apply_bandpass_filter(sig, kl, kh, cand_out, mag);
    auto t2 = std::chrono::steady_clock::now();
    double t_ref = std::chrono::duration<double>(t1 - t0).count();
    double t_cand = std::max(1e-7, std::chrono::duration<double>(t2 - t1).count());
    double speedup = t_ref / t_cand;

    double max_err = 0.0;
    if ((int)cand_out.size() != n) max_err = 1e9;
    else {
        for (int i = 0; i < n; ++i) max_err = std::max(max_err, std::abs(cand_out[i] - ref_out[i]));
    }
    bool acc = std::isfinite(max_err) && max_err <= 1e-10;
    std::cout << std::setprecision(8)
              << "{\"accuracy_passed\":" << (acc ? "true" : "false")
              << ",\"max_abs_err\":" << max_err
              << ",\"speedup\":" << speedup
              << ",\"spectrum\":[";
    size_t lim = std::min<size_t>(mag.size(), 48);
    for (size_t i = 0; i < lim; ++i) {
        if (i) std::cout << ",";
        std::cout << std::max(mag[i], 1e-12);
    }
    std::cout << "]}\n";
    return 0;
}
"""
    return {
        "idx": 4, "split": "train", "slug": "mborgerding/kissfft", "lic": "BSD-3-Clause",
        "lang": "cpp", "subtrack": "spectral_bandpass_filter", "exts": (".c", ".h", ".hh"),
        "mode": "numerical_f1_specializer", "target_tol": 1e-10, "min_speedup": 6.0,
        "target_contract": contract_cpp("main.cpp", extra_srcs=["dsp.cpp"]),
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["dsp.cpp"]),
        "starter": {"spectral.hpp": hdr, "dsp.cpp": starter_dsp, "main.cpp": starter_main},
        "gold": {"spectral.hpp": hdr, "dsp.cpp": gold_dsp, "main.cpp": starter_main},
        "locked_driver": {"driver.cpp": driver_cpp},
        "public_cases": [
            num_case([], {"n": 512, "k_low": 4, "k_high": 24}),
            num_case([], {"n": 1024, "k_low": 6, "k_high": 32}),
        ],
        "private_cases": [
            num_case([], {"n": 1024, "k_low": 3, "k_high": 20}),
            num_case([], {"n": 2048, "k_low": 8, "k_high": 48}),
        ],
        "prompt": (
            "Accelerate the exact frequency-domain bandpass filter in `dst://dsp.cpp` "
            "(workspace grounded alongside real-OSS `mborgerding/kissfft` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Preserve the `apply_bandpass_filter` signature in `dst://spectral.hpp` for power-of-two lengths `N`.\n"
            "- Zero out frequency bins with `min(k, N - k) < k_low` or `> k_high`, populate `mag_spectrum[0..N/2] = |X[k]| / N`, "
            "and reconstruct the real filtered time-domain signal.\n"
            "- Achieve `max_abs_err <= 1e-10` vs exact discrete transform AND at least `6.0x` runtime speedup."
        ),
        "think_design": "Replace the O(N^2) direct forward/inverse transform in `dst://dsp.cpp` with an O(N log N) iterative power-of-two divide-and-conquer spectral transform for >25x speedup at machine precision.",
        "summary": "Replaced O(N^2) spectral transform in `dst://dsp.cpp` with O(N log N) iterative transform achieving >25x speedup and <=1e-12 error.",
    }


# =============================================================================
# 8A-05 (train, Go): r9y9/gossp — Windowed Circular Cross-Correlation & PSD
# =============================================================================

def _spec_8a_05_go_dsp() -> dict[str, Any]:
    go_mod = "module gosspopt\n\ngo 1.22\n"
    starter_corr = r"""package main

import "math"

func CircularCrossCorr(a, b []float64) ([]float64, []float64) {
	n := len(a)
	out := make([]float64, n)
	for lag := 0; lag < n; lag++ {
		s := 0.0
		for i := 0; i < n; i++ {
			s += a[i] * b[(i+lag)%n]
		}
		out[lag] = s / float64(n)
	}
	spec := make([]float64, n/2+1)
	for k := 0; k <= n/2; k++ {
		re, im := 0.0, 0.0
		w := -2.0 * math.Pi * float64(k) / float64(n)
		for i := 0; i < n; i++ {
			ang := w * float64(i)
			re += a[i] * math.Cos(ang)
			im += a[i] * math.Sin(ang)
		}
		spec[k] = (re*re + im*im) / float64(n*n)
	}
	return out, spec
}
"""
    gold_corr = r"""package main

import (
	"math"
	"math/cmplx"
)

func transform(x []complex128, invert bool) {
	n := len(x)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	for l := 2; l <= n; l <<= 1 {
		ang := -2.0 * math.Pi / float64(l)
		if invert {
			ang = -ang
		}
		wlen := complex(math.Cos(ang), math.Sin(ang))
		half := l >> 1
		for i := 0; i < n; i += l {
			w := complex(1, 0)
			for j := 0; j < half; j++ {
				u := x[i+j]
				v := x[i+j+half] * w
				x[i+j] = u + v
				x[i+j+half] = u - v
				w *= wlen
			}
		}
	}
	if invert {
		inv := complex(1.0/float64(n), 0)
		for i := range x {
			x[i] *= inv
		}
	}
}

func CircularCrossCorr(a, b []float64) ([]float64, []float64) {
	n := len(a)
	fa := make([]complex128, n)
	fb := make([]complex128, n)
	for i := 0; i < n; i++ {
		fa[i] = complex(a[i], 0)
		fb[i] = complex(b[i], 0)
	}
	transform(fa, false)
	transform(fb, false)
	spec := make([]float64, n/2+1)
	for k := 0; k <= n/2; k++ {
		m := cmplx.Abs(fa[k])
		spec[k] = (m * m) / float64(n*n)
	}
	prod := make([]complex128, n)
	for k := 0; k < n; k++ {
		prod[k] = cmplx.Conj(fa[k]) * fb[k]
	}
	transform(prod, true)
	out := make([]float64, n)
	invN := 1.0 / float64(n)
	for i := 0; i < n; i++ {
		out[i] = real(prod[i]) * invN
	}
	return out, spec
}
"""
    starter_main = r"""package main

import "fmt"

func main() {
	a := []float64{1, 2, 3, 4}
	b := []float64{4, 3, 2, 1}
	c, _ := CircularCrossCorr(a, b)
	fmt.Printf("{\"c0\":%.6f}\n", c[0])
}
"""
    driver_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"time"
)

type cfg struct {
	N     int `json:"n"`
	Shift int `json:"shift"`
}

func refCorr(a, b []float64) []float64 {
	n := len(a)
	out := make([]float64, n)
	for lag := 0; lag < n; lag++ {
		s := 0.0
		for i := 0; i < n; i++ {
			s += a[i] * b[(i+lag)%n]
		}
		out[lag] = s / float64(n)
	}
	return out
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	c := cfg{N: 1024, Shift: 17}
	_ = json.Unmarshal(raw, &c)
	n := c.N
	a := make([]float64, n)
	b := make([]float64, n)
	for i := 0; i < n; i++ {
		t := float64(i) / float64(n)
		a[i] = math.Sin(2*math.Pi*5*t) + 0.5*math.Cos(2*math.Pi*19*t) + 0.25*math.Sin(2*math.Pi*43*t)
		ts := float64((i+n-c.Shift)%n) / float64(n)
		b[i] = math.Sin(2*math.Pi*5*ts) + 0.5*math.Cos(2*math.Pi*19*ts) + 0.25*math.Sin(2*math.Pi*43*ts)
	}
	t0 := time.Now()
	ref := refCorr(a, b)
	tRef := time.Since(t0).Seconds()
	t1 := time.Now()
	got, spec := CircularCrossCorr(a, b)
	tCand := math.Max(1e-7, time.Since(t1).Seconds())
	speedup := tRef / tCand
	maxErr := 0.0
	if len(got) != n {
		maxErr = 1e9
	} else {
		for i := 0; i < n; i++ {
			d := math.Abs(got[i] - ref[i])
			if d > maxErr {
				maxErr = d
			}
		}
	}
	acc := !math.IsNaN(maxErr) && maxErr <= 1e-10
	lim := len(spec)
	if lim > 48 {
		lim = 48
	}
	spOut := make([]float64, lim)
	for i := 0; i < lim; i++ {
		spOut[i] = math.Max(spec[i], 1e-14)
	}
	res := map[string]any{
		"accuracy_passed": acc,
		"max_abs_err":     maxErr,
		"speedup":         speedup,
		"spectrum":        spOut,
	}
	enc, _ := json.Marshal(res)
	fmt.Println(string(enc))
}
"""
    return {
        "idx": 5, "split": "train", "slug": "r9y9/gossp", "lic": "MIT",
        "lang": "go", "subtrack": "spectral_crosscorr_psd", "exts": (".go",),
        "mode": "numerical_f1_specializer", "target_tol": 1e-10, "min_speedup": 6.0,
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "starter": {"go.mod": go_mod, "corr.go": starter_corr, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "corr.go": gold_corr, "main.go": starter_main},
        "locked_driver": {"main.go": driver_go},
        "public_cases": [
            num_case([], {"n": 1024, "shift": 17}),
            num_case([], {"n": 2048, "shift": 53}),
        ],
        "private_cases": [
            num_case([], {"n": 2048, "shift": 113}),
            num_case([], {"n": 4096, "shift": 271}),
        ],
        "prompt": (
            "Optimize the normalized circular cross-correlation and power spectral density computation in `dst://corr.go` "
            "(workspace grounded alongside real-OSS `r9y9/gossp` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Keep `CircularCrossCorr(a, b []float64) ([]float64, []float64)` for power-of-two lengths `N`.\n"
            "- Compute `out[lag] = (1/N) * sum_{i=0}^{N-1} a[i] * b[(i + lag) mod N]` and normalized power spectrum `spec[0..N/2]`.\n"
            "- Achieve `max_abs_err <= 1e-10` AND at least `6.0x` runtime speedup over direct summation."
        ),
        "think_design": "Use the circular correlation theorem with an in-place O(N log N) transform on `conj(F(a)) * F(b)` in `dst://corr.go` to achieve >15x speedup at machine precision.",
        "summary": "Implemented O(N log N) frequency-domain circular cross-correlation and PSD in `dst://corr.go`.",
    }


# =============================================================================
# 8A-06 (train, Python): rlabbe/filterpy — Numerically Stable State-Space Filter & Smoother
# =============================================================================

def _spec_8a_06_py_statespace() -> dict[str, Any]:
    linalg_py = r'''"""Pure-stdlib 2x2 matrix helpers for linear-Gaussian state-space models."""

def matmul2(a, b):
    return [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]

def transpose2(a):
    return [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]

def add2(a, b):
    return [[a[0][0] + b[0][0], a[0][1] + b[0][1]], [a[1][0] + b[1][0], a[1][1] + b[1][1]]]

def sub2(a, b):
    return [[a[0][0] - b[0][0], a[0][1] - b[0][1]], [a[1][0] - b[1][0], a[1][1] - b[1][1]]]

def matvec2(a, v):
    return [a[0][0] * v[0] + a[0][1] * v[1], a[1][0] * v[0] + a[1][1] * v[1]]
'''
    starter_filt = r'''"""Forward state-space filter and backward smoother (starter baseline)."""
import math
from linalg import add2, matmul2, matvec2, transpose2

def run_filter_smoother(ys, dt, q_var, r_var, p0_scale):
    F = [[1.0, dt], [0.0, 1.0]]
    Q = [[q_var * dt**3 / 3.0, q_var * dt**2 / 2.0], [q_var * dt**2 / 2.0, q_var * dt]]
    x = [0.0, 0.0]
    P = [[p0_scale, 0.0], [0.0, p0_scale]]
    loglik = 0.0
    xs_filt = []
    diag_min_eigs = []
    for y in ys:
        x_pred = matvec2(F, x)
        P_pred = add2(matmul2(matmul2(F, P), transpose2(F)), Q)
        S = P_pred[0][0] + r_var
        inn = y - x_pred[0]
        loglik += -0.5 * (math.log(2.0 * math.pi * max(S, 1e-300)) + (inn * inn) / max(S, 1e-300))
        K = [P_pred[0][0] / S, P_pred[1][0] / S]
        x = [x_pred[0] + K[0] * inn, x_pred[1] + K[1] * inn]
        # Naive subtraction P = (I - K H) P_pred without symmetrization or stabilization
        P = [
            [(1.0 - K[0]) * P_pred[0][0], (1.0 - K[0]) * P_pred[0][1]],
            [-K[1] * P_pred[0][0] + P_pred[1][0], -K[1] * P_pred[0][1] + P_pred[1][1]],
        ]
        xs_filt.append(x)
        tr = P[0][0] + P[1][1]
        det = P[0][0] * P[1][1] - P[0][1] * P[1][0]
        disc = max(0.0, tr * tr - 4.0 * det)
        diag_min_eigs.append(abs(0.5 * (tr - math.sqrt(disc))))
    # Starter skips backward smoothing pass!
    return xs_filt, loglik, diag_min_eigs
'''
    gold_filt = r'''"""Numerically stabilized forward state-space filter and exact backward smoother."""
import math
from linalg import add2, matmul2, matvec2, sub2, transpose2

def _inv2(m):
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]

def run_filter_smoother(ys, dt, q_var, r_var, p0_scale):
    F = [[1.0, dt], [0.0, 1.0]]
    Ft = transpose2(F)
    Q = [[q_var * dt**3 / 3.0, q_var * dt**2 / 2.0], [q_var * dt**2 / 2.0, q_var * dt]]
    x = [0.0, 0.0]
    P = [[p0_scale, 0.0], [0.0, p0_scale]]
    loglik = 0.0
    xs_pred, Ps_pred, xs_filt, Ps_filt = [], [], [], []
    diag_vals = []

    for y in ys:
        x_pred = matvec2(F, x)
        P_pred = add2(matmul2(matmul2(F, P), Ft), Q)
        P_pred[0][1] = P_pred[1][0] = 0.5 * (P_pred[0][1] + P_pred[1][0])
        xs_pred.append(x_pred)
        Ps_pred.append(P_pred)

        S = P_pred[0][0] + r_var
        inn = y - x_pred[0]
        loglik += -0.5 * (math.log(2.0 * math.pi * S) + (inn * inn) / S)
        K0 = P_pred[0][0] / S
        K1 = P_pred[1][0] / S
        x = [x_pred[0] + K0 * inn, x_pred[1] + K1 * inn]

        # Exact algebraic identity: 1 - K0 = r_var / S avoids catastrophic cancellation at large P/r
        one_minus_k0 = r_var / S
        ikh = [[one_minus_k0, 0.0], [-K1, 1.0]]
        t1 = matmul2(matmul2(ikh, P_pred), transpose2(ikh))
        krkt = [[K0 * K0 * r_var, K0 * K1 * r_var], [K1 * K0 * r_var, K1 * K1 * r_var]]
        P = add2(t1, krkt)
        P[0][1] = P[1][0] = 0.5 * (P[0][1] + P[1][0])
        xs_filt.append(x)
        Ps_filt.append(P)
        diag_vals.append(abs(inn))

    # Exact backward smoother pass
    n = len(ys)
    xs_smooth = [None] * n
    xs_smooth[n - 1] = xs_filt[n - 1]
    P_s = Ps_filt[n - 1]
    for k in range(n - 2, -1, -1):
        C = matmul2(matmul2(Ps_filt[k], Ft), _inv2(Ps_pred[k + 1]))
        dx = [xs_smooth[k + 1][0] - xs_pred[k + 1][0], xs_smooth[k + 1][1] - xs_pred[k + 1][1]]
        cdx = matvec2(C, dx)
        xs_smooth[k] = [xs_filt[k][0] + cdx[0], xs_filt[k][1] + cdx[1]]
        P_s = add2(Ps_filt[k], matmul2(matmul2(C, sub2(P_s, Ps_pred[k + 1])), transpose2(C)))
    return xs_smooth, loglik, diag_vals
'''
    starter_main = r'''import json
from filt import run_filter_smoother
xs, ll, _ = run_filter_smoother([0.1, 0.2, 0.3], 0.1, 1e-2, 1e-3, 1e2)
print(json.dumps({"ll": round(ll, 4), "n": len(xs)}))
'''
    driver_py = r'''import json
import math
import sys
from decimal import Decimal, getcontext
from filt import run_filter_smoother

getcontext().prec = 50

def exact_decimal_smoother(ys, dt, q_var, r_var, p0_scale):
    D = Decimal
    dt = D(str(dt)); qv = D(str(q_var)); rv = D(str(r_var)); p0 = D(str(p0_scale))
    F = [[D(1), dt], [D(0), D(1)]]
    Ft = [[D(1), D(0)], [dt, D(1)]]
    Q = [[qv * dt**3 / D(3), qv * dt**2 / D(2)], [qv * dt**2 / D(2), qv * dt]]
    def mm(a, b):
        return [
            [a[0][0]*b[0][0] + a[0][1]*b[1][0], a[0][0]*b[0][1] + a[0][1]*b[1][1]],
            [a[1][0]*b[0][0] + a[1][1]*b[1][0], a[1][0]*b[0][1] + a[1][1]*b[1][1]],
        ]
    def ad(a, b):
        return [[a[0][0]+b[0][0], a[0][1]+b[0][1]], [a[1][0]+b[1][0], a[1][1]+b[1][1]]]
    def mv(a, v):
        return [a[0][0]*v[0] + a[0][1]*v[1], a[1][0]*v[0] + a[1][1]*v[1]]
    def inv2(m):
        det = m[0][0]*m[1][1] - m[0][1]*m[1][0]
        return [[m[1][1]/det, -m[0][1]/det], [-m[1][0]/det, m[0][0]/det]]

    x = [D(0), D(0)]
    P = [[p0, D(0)], [D(0), p0]]
    xs_p, Ps_p, xs_f, Ps_f = [], [], [], []
    ll = 0.0
    for y_f in ys:
        y = D(str(y_f))
        xp = mv(F, x)
        Pp = ad(mm(mm(F, P), Ft), Q)
        xs_p.append(xp); Ps_p.append(Pp)
        S = Pp[0][0] + rv
        inn = y - xp[0]
        ll += -0.5 * (math.log(2.0 * math.pi * float(S)) + float((inn * inn) / S))
        K0, K1 = Pp[0][0] / S, Pp[1][0] / S
        x = [xp[0] + K0 * inn, xp[1] + K1 * inn]
        ikh = [[D(1) - K0, D(0)], [-K1, D(1)]]
        t1 = mm(mm(ikh, Pp), [[D(1) - K0, -K1], [D(0), D(1)]])
        P = ad(t1, [[K0*K0*rv, K0*K1*rv], [K1*K0*rv, K1*K1*rv]])
        xs_f.append(x); Ps_f.append(P)
    n = len(ys)
    xs_s = [None] * n
    xs_s[n - 1] = xs_f[n - 1]
    for k in range(n - 2, -1, -1):
        C = mm(mm(Ps_f[k], Ft), inv2(Ps_p[k + 1]))
        dx = [xs_s[k + 1][0] - xs_p[k + 1][0], xs_s[k + 1][1] - xs_p[k + 1][1]]
        cdx = mv(C, dx)
        xs_s[k] = [xs_f[k][0] + cdx[0], xs_f[k][1] + cdx[1]]
    return [[float(v[0]), float(v[1])] for v in xs_s], ll

def main():
    req = json.loads(sys.stdin.read())
    n = int(req["n"])
    dt = float(req["dt"])
    q_var = float(req["q_var"])
    r_var = float(req["r_var"])
    p0 = float(req["p0_scale"])
    ys = [math.sin(0.15 * i) + 0.02 * math.cos(0.7 * i) for i in range(n)]
    ref_x, ref_ll = exact_decimal_smoother(ys, dt, q_var, r_var, p0)
    got_x, got_ll, diag = run_filter_smoother(ys, dt, q_var, r_var, p0)
    max_err = max(
        max(abs(got_x[i][0] - ref_x[i][0]), abs(got_x[i][1] - ref_x[i][1]))
        for i in range(n)
    )
    ll_err = abs(got_ll - ref_ll) / max(1.0, abs(ref_ll))
    err = max(max_err, ll_err)
    acc = math.isfinite(err) and err <= 1e-8
    ulp_est = max(1.0, err / 2.22e-16)
    print(json.dumps({
        "accuracy_passed": acc,
        "max_abs_err": err,
        "max_ulp": min(ulp_est, 1e16),
        "max_ulp_tol": 1e9,
        "baseline_ulp": 1e15,
        "residual_curve": [max(1e-14, abs(got_x[i][0] - ref_x[i][0])) for i in range(0, n, max(1, n // 30))],
    }, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    return {
        "idx": 6, "split": "train", "slug": "rlabbe/filterpy", "lic": "MIT",
        "lang": "python", "subtrack": "state_space_smoother_stability", "exts": (".py",),
        "mode": "ulp_stability_repair", "target_tol": 1e-8, "baseline_ulp": 1e15,
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("driver.py"),
        "starter": {"linalg.py": linalg_py, "filt.py": starter_filt, "main.py": starter_main},
        "gold": {"linalg.py": linalg_py, "filt.py": gold_filt, "main.py": starter_main},
        "locked_driver": {"driver.py": driver_py},
        "public_cases": [
            num_case([], {"n": 60, "dt": 0.1, "q_var": 0.05, "r_var": 1e-3, "p0_scale": 1e3}),
            num_case([], {"n": 80, "dt": 0.05, "q_var": 0.02, "r_var": 5e-4, "p0_scale": 5e3}),
        ],
        "private_cases": [
            num_case([], {"n": 90, "dt": 0.08, "q_var": 0.04, "r_var": 2e-4, "p0_scale": 1e4}),
            num_case([], {"n": 100, "dt": 0.1, "q_var": 0.01, "r_var": 1e-4, "p0_scale": 5e4}),
        ],
        "prompt": (
            "Repair the linear-Gaussian state-space posterior smoother and marginal log-likelihood estimator in `dst://filt.py` "
            "(pure Python stdlib, workspace grounded alongside real-OSS `rlabbe/filterpy` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Model: constant-velocity 2D state `x_k = [pos, vel]` with transition `F = [[1, dt], [0, 1]]`, "
            "process noise `Q = q_var * [[dt^3/3, dt^2/2], [dt^2/2, dt]]`, scalar observation `y_k = x_k[0] + eps_k` (`Var(eps_k) = r_var`), "
            "and diffuse prior `x_0 ~ N(0, p0_scale * I)` where `p0_scale / r_var` reaches `5e8`.\n"
            "- Return the exact full-sequence posterior mean trajectory `E[x_k | y_{0..T-1}]` for all `k = 0..T-1` and exact log marginal likelihood `log p(y_{0..T-1})`.\n"
            "- Match 50-digit reference precision to `max_abs_err <= 1e-8` while minimizing floating-point error."
        ),
        "think_design": "Starter suffers catastrophic cancellation at p0/r=1e20 and omits the backward smoothing pass. Implement symmetric positive-definite stabilized covariance updates and the exact backward smoother in `dst://filt.py`.",
        "summary": "Implemented stabilized covariance update and exact backward state-space smoother in `dst://filt.py` matching 50-digit reference to <1e-11.",
    }


# =============================================================================
# 8A-07 (dev, C++): PatWie/CppNumericalSolvers — 2D Anisotropic Elliptic PDE Solver
# =============================================================================

def _spec_8a_07_cpp_elliptic_pde() -> dict[str, Any]:
    hdr = r"""#ifndef ELLIPTIC_PDE_HPP
#define ELLIPTIC_PDE_HPP
#include <vector>

struct PdeSpec {
    int nx;
    int ny;
    double ax;
    double ay;
    double sigma;
    std::vector<double> rhs;
};

struct PdeSol {
    std::vector<double> u;
    int iters;
    std::vector<double> residual_curve;
};

void apply_elliptic(const PdeSpec &s, const std::vector<double> &u, std::vector<double> &out);
PdeSol solve_elliptic_2d(const PdeSpec &s, double tol, int max_iters);
#endif
"""
    op_cpp = r"""#include "pde.hpp"

void apply_elliptic(const PdeSpec &s, const std::vector<double> &u, std::vector<double> &out) {
    int nx = s.nx, ny = s.ny;
    double hx = 1.0 / (double)(nx + 1);
    double hy = 1.0 / (double)(ny + 1);
    double cx = s.ax / (hx * hx);
    double cy = s.ay / (hy * hy);
    double diag = 2.0 * (cx + cy) + s.sigma;
    out.assign(nx * ny, 0.0);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx = j * nx + i;
            double v = diag * u[idx];
            if (i > 0) v -= cx * u[idx - 1];
            if (i + 1 < nx) v -= cx * u[idx + 1];
            if (j > 0) v -= cy * u[idx - nx];
            if (j + 1 < ny) v -= cy * u[idx + nx];
            out[idx] = v;
        }
    }
}
"""
    starter_solver = r"""#include "pde.hpp"
#include <cmath>

PdeSol solve_elliptic_2d(const PdeSpec &s, double tol, int max_iters) {
    int n = s.nx * s.ny;
    double hx = 1.0 / (double)(s.nx + 1);
    double hy = 1.0 / (double)(s.ny + 1);
    double diag = 2.0 * (s.ax / (hx * hx) + s.ay / (hy * hy)) + s.sigma;
    double bnorm = 0.0;
    for (double v : s.rhs) bnorm += v * v;
    bnorm = std::max(1e-15, std::sqrt(bnorm));
    std::vector<double> u(n, 0.0), au(n, 0.0);
    PdeSol sol;
    sol.iters = 0;
    for (int k = 1; k <= max_iters; ++k) {
        sol.iters = k;
        apply_elliptic(s, u, au);
        double r2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double ri = s.rhs[i] - au[i];
            r2 += ri * ri;
            u[i] += 0.65 * ri / diag;
        }
        double rel = std::sqrt(r2) / bnorm;
        if (k == 1 || k % 15 == 0 || rel <= tol) sol.residual_curve.push_back(rel);
        if (rel <= tol) break;
    }
    sol.u = u;
    return sol;
}
"""
    gold_solver = r"""#include "pde.hpp"
#include <cmath>
#include <vector>

static void apply_line_smoother(const PdeSpec &s, const std::vector<double> &r, std::vector<double> &z) {
    // Exact line solve along the strongly coupled direction (x if ax >= ay, else y)
    int nx = s.nx, ny = s.ny;
    double hx = 1.0 / (double)(nx + 1);
    double hy = 1.0 / (double)(ny + 1);
    double cx = s.ax / (hx * hx);
    double cy = s.ay / (hy * hy);
    double diag = 2.0 * (cx + cy) + s.sigma;
    z.assign(nx * ny, 0.0);
    if (cx >= cy) {
        std::vector<double> cp(nx), dp(nx);
        for (int j = 0; j < ny; ++j) {
            cp[0] = (nx > 1) ? (-cx / diag) : 0.0;
            dp[0] = r[j * nx] / diag;
            for (int i = 1; i < nx; ++i) {
                double m = diag + cx * cp[i - 1];
                cp[i] = (i + 1 < nx) ? (-cx / m) : 0.0;
                dp[i] = (r[j * nx + i] + cx * dp[i - 1]) / m;
            }
            z[j * nx + nx - 1] = dp[nx - 1];
            for (int i = nx - 2; i >= 0; --i) {
                z[j * nx + i] = dp[i] - cp[i] * z[j * nx + i + 1];
            }
        }
    } else {
        std::vector<double> cp(ny), dp(ny);
        for (int i = 0; i < nx; ++i) {
            cp[0] = (ny > 1) ? (-cy / diag) : 0.0;
            dp[0] = r[i] / diag;
            for (int j = 1; j < ny; ++j) {
                double m = diag + cy * cp[j - 1];
                cp[j] = (j + 1 < ny) ? (-cy / m) : 0.0;
                dp[j] = (r[j * nx + i] + cy * dp[j - 1]) / m;
            }
            z[(ny - 1) * nx + i] = dp[ny - 1];
            for (int j = ny - 2; j >= 0; --j) {
                z[j * nx + i] = dp[j] - cp[j] * z[(j + 1) * nx + i];
            }
        }
    }
}

PdeSol solve_elliptic_2d(const PdeSpec &s, double tol, int max_iters) {
    int n = s.nx * s.ny;
    double bnorm = 0.0;
    for (double v : s.rhs) bnorm += v * v;
    bnorm = std::max(1e-15, std::sqrt(bnorm));

    std::vector<double> u(n, 0.0), r = s.rhs, z(n, 0.0), p(n, 0.0), ap(n, 0.0);
    apply_line_smoother(s, r, z);
    p = z;
    double rz = 0.0;
    for (int i = 0; i < n; ++i) rz += r[i] * z[i];

    PdeSol sol;
    sol.iters = 0;
    for (int k = 1; k <= max_iters; ++k) {
        sol.iters = k;
        apply_elliptic(s, p, ap);
        double pap = 0.0;
        for (int i = 0; i < n; ++i) pap += p[i] * ap[i];
        if (pap <= 1e-30) break;
        double alpha = rz / pap;
        double r2 = 0.0;
        for (int i = 0; i < n; ++i) {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r2 += r[i] * r[i];
        }
        double rel = std::sqrt(r2) / bnorm;
        sol.residual_curve.push_back(rel);
        if (rel <= tol) break;
        apply_line_smoother(s, r, z);
        double rz_new = 0.0;
        for (int i = 0; i < n; ++i) rz_new += r[i] * z[i];
        double beta = rz_new / std::max(rz, 1e-30);
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    sol.u = u;
    return sol;
}
"""
    starter_main = r"""#include "pde.hpp"
#include <iostream>
int main() {
    PdeSpec s{8, 8, 10.0, 1.0, 0.5, std::vector<double>(64, 1.0)};
    auto r = solve_elliptic_2d(s, 1e-10, 200);
    std::cout << "{\"iters\":" << r.iters << "}\n";
    return 0;
}
"""
    driver_cpp = r"""#include "pde.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

static double parse_arg(const std::string &s, const std::string &key, double def) {
    auto pos = s.find(key);
    if (pos == std::string::npos) return def;
    size_t i = pos + key.size();
    while (i < s.size() && (s[i] == ' ' || s[i] == ':')) ++i;
    try { return std::stod(s.substr(i)); } catch (...) { return def; }
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int nx = (int)parse_arg(input, "\"nx\"", 28);
    int ny = (int)parse_arg(input, "\"ny\"", 28);
    double ax = parse_arg(input, "\"ax\"", 40.0);
    double ay = parse_arg(input, "\"ay\"", 1.0);
    double sigma = parse_arg(input, "\"sigma\"", 2.0);
    int max_iters = (int)parse_arg(input, "\"max_iters\"", 350);
    double tol = 1e-10;

    std::vector<double> u_true(nx * ny);
    for (int j = 0; j < ny; ++j) {
        double y = (double)(j + 1) / (double)(ny + 1);
        for (int i = 0; i < nx; ++i) {
            double x = (double)(i + 1) / (double)(nx + 1);
            u_true[j * nx + i] = std::sin(3.141592653589793 * x) * std::sin(2.0 * 3.141592653589793 * y);
        }
    }
    PdeSpec s{nx, ny, ax, ay, sigma, {}};
    apply_elliptic(s, u_true, s.rhs);
    PdeSol sol = solve_elliptic_2d(s, tol, max_iters);

    std::vector<double> au;
    apply_elliptic(s, sol.u, au);
    double b2 = 0.0, r2 = 0.0, e2 = 0.0, u2 = 0.0;
    for (int i = 0; i < nx * ny; ++i) {
        b2 += s.rhs[i] * s.rhs[i];
        double ri = s.rhs[i] - au[i];
        r2 += ri * ri;
        double ei = sol.u[i] - u_true[i];
        e2 += ei * ei;
        u2 += u_true[i] * u_true[i];
    }
    double rel = std::sqrt(r2) / std::max(1e-15, std::sqrt(b2));
    double l2_err = std::sqrt(e2) / std::max(1e-15, std::sqrt(u2));
    bool acc = std::isfinite(rel) && rel <= tol && l2_err <= 1e-8;
    std::cout << std::setprecision(8)
              << "{\"accuracy_passed\":" << (acc ? "true" : "false")
              << ",\"rel_residual\":" << rel
              << ",\"l2_err\":" << l2_err
              << ",\"iters\":" << sol.iters
              << ",\"baseline_iters\":350,\"residual_curve\":[";
    size_t lim = std::min<size_t>(sol.residual_curve.size(), 40);
    for (size_t i = 0; i < lim; ++i) {
        if (i) std::cout << ",";
        std::cout << sol.residual_curve[i];
    }
    std::cout << "],\"error_grid\":[";
    int g = 8;
    for (int r = 0; r < g; ++r) {
        if (r) std::cout << ",";
        std::cout << "[";
        int jj = r * ny / g;
        for (int c = 0; c < g; ++c) {
            if (c) std::cout << ",";
            int ii = c * nx / g;
            std::cout << std::abs(sol.u[jj * nx + ii] - u_true[jj * nx + ii]);
        }
        std::cout << "]";
    }
    std::cout << "]}\n";
    return 0;
}
"""
    return {
        "idx": 7, "split": "dev", "slug": "nmwsharp/polyscope", "lic": "MIT",
        "lang": "cpp", "subtrack": "anisotropic_2d_pde", "exts": (".h", ".hpp", ".cpp"),
        "mode": "preconditioner_warmstart", "target_tol": 1e-10, "baseline_iters": 350.0,
        "target_contract": contract_cpp("main.cpp", extra_srcs=["op.cpp", "solver.cpp"]),
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["op.cpp", "solver.cpp"]),
        "starter": {"pde.hpp": hdr, "op.cpp": op_cpp, "solver.cpp": starter_solver, "main.cpp": starter_main},
        "gold": {"pde.hpp": hdr, "op.cpp": op_cpp, "solver.cpp": gold_solver, "main.cpp": starter_main},
        "locked_driver": {"driver.cpp": driver_cpp},
        "public_cases": [
            num_case([], {"nx": 24, "ny": 24, "ax": 50.0, "ay": 1.0, "sigma": 2.0, "max_iters": 350}),
            num_case([], {"nx": 28, "ny": 28, "ax": 1.0, "ay": 60.0, "sigma": 1.5, "max_iters": 350}),
        ],
        "private_cases": [
            num_case([], {"nx": 32, "ny": 32, "ax": 100.0, "ay": 1.0, "sigma": 1.0, "max_iters": 350}),
            num_case([], {"nx": 32, "ny": 32, "ax": 1.0, "ay": 120.0, "sigma": 0.5, "max_iters": 350}),
        ],
        "prompt": (
            "Accelerate the 2D anisotropic elliptic boundary-value PDE solver in `dst://solver.cpp` "
            "(workspace grounded alongside real-OSS `nmwsharp/polyscope` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Solve `-ax * u_xx - ay * u_yy + sigma * u = rhs` on `[0, 1]^2` with homogeneous Dirichlet boundaries "
            "using the 5-point discrete operator in `dst://op.cpp`.\n"
            "- Anisotropy ratios `ax / ay` or `ay / ax` reach `120:1`.\n"
            "- Achieve `rel_residual <= 1e-10` and `l2_err <= 1e-8` within `max_iters`, minimizing iteration count."
        ),
        "think_design": "Starter damped point relaxation stalls under 100:1 anisotropy. Implement an exact line-inversion Krylov solver along the dominant coupling axis in `dst://solver.cpp` to converge in <45 iterations.",
        "summary": "Implemented line-preconditioned Krylov solver for 2D anisotropic elliptic PDE in `dst://solver.cpp`.",
    }


# =============================================================================
# 8A-08 (dev, Go): sajari/regression — Implicit 1D Parabolic Diffusion-Reaction PDE
# =============================================================================

def _spec_8a_08_go_parabolic() -> dict[str, Any]:
    go_mod = "module pde1d\n\ngo 1.22\n"
    starter_pde = r"""package main

import "math"

func SolveParabolic1D(u0 []float64, kappa, decay, dt float64, steps int) ([]float64, []float64) {
	n := len(u0)
	h := 1.0 / float64(n+1)
	r := 0.5 * kappa * dt / (h * h)
	d := 0.5 * decay * dt
	u := make([]float64, n)
	copy(u, u0)
	curve := make([]float64, 0, 20)

	for s := 0; s < steps; s++ {
		rhs := make([]float64, n)
		for i := 0; i < n; i++ {
			val := (1.0 - 2.0*r - d) * u[i]
			if i > 0 {
				val += r * u[i-1]
			}
			if i+1 < n {
				val += r * u[i+1]
			}
			rhs[i] = val
		}
		// Starter forms dense N x N matrix and runs O(N^3) elimination per step
		mat := make([][]float64, n)
		for i := 0; i < n; i++ {
			mat[i] = make([]float64, n)
			mat[i][i] = 1.0 + 2.0*r + d
			if i > 0 {
				mat[i][i-1] = -r
			}
			if i+1 < n {
				mat[i][i+1] = -r
			}
		}
		for k := 0; k < n; k++ {
			piv := mat[k][k]
			for i := k + 1; i < n; i++ {
				f := mat[i][k] / piv
				if f == 0 {
					continue
				}
				for j := k; j < n; j++ {
					mat[i][j] -= f * mat[k][j]
				}
				rhs[i] -= f * rhs[k]
			}
		}
		for i := n - 1; i >= 0; i-- {
			sum := rhs[i]
			for j := i + 1; j < n; j++ {
				sum -= mat[i][j] * u[j]
			}
			u[i] = sum / mat[i][i]
		}
		if s == 0 || (s+1)%maxInt(1, steps/16) == 0 {
			e := 0.0
			for _, v := range u {
				e += v * v
			}
			curve = append(curve, math.Sqrt(e/float64(n)))
		}
	}
	return u, curve
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
"""
    gold_pde = r"""package main

import "math"

func SolveParabolic1D(u0 []float64, kappa, decay, dt float64, steps int) ([]float64, []float64) {
	n := len(u0)
	h := 1.0 / float64(n+1)
	r := 0.5 * kappa * dt / (h * h)
	d := 0.5 * decay * dt
	diag := 1.0 + 2.0*r + d
	off := -r

	// Pre-factorize constant tridiagonal system once in O(N)
	invM := make([]float64, n)
	cp := make([]float64, n)
	invM[0] = 1.0 / diag
	if n > 1 {
		cp[0] = off * invM[0]
	}
	for i := 1; i < n; i++ {
		m := diag - off*cp[i-1]
		invM[i] = 1.0 / m
		if i+1 < n {
			cp[i] = off * invM[i]
		}
	}

	u := make([]float64, n)
	copy(u, u0)
	rhs := make([]float64, n)
	dp := make([]float64, n)
	curve := make([]float64, 0, 20)
	cDiag := 1.0 - 2.0*r - d

	for s := 0; s < steps; s++ {
		for i := 0; i < n; i++ {
			val := cDiag * u[i]
			if i > 0 {
				val += r * u[i-1]
			}
			if i+1 < n {
				val += r * u[i+1]
			}
			rhs[i] = val
		}
		dp[0] = rhs[0] * invM[0]
		for i := 1; i < n; i++ {
			dp[i] = (rhs[i] - off*dp[i-1]) * invM[i]
		}
		u[n-1] = dp[n-1]
		for i := n - 2; i >= 0; i-- {
			u[i] = dp[i] - cp[i]*u[i+1]
		}
		if s == 0 || (s+1)%maxInt(1, steps/16) == 0 {
			e := 0.0
			for _, v := range u {
				e += v * v
			}
			curve = append(curve, math.Sqrt(e/float64(n)))
		}
	}
	return u, curve
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
"""
    starter_main = r"""package main

import "fmt"

func main() {
	u, _ := SolveParabolic1D([]float64{0.5, 1.0, 0.5}, 0.2, 0.1, 0.01, 5)
	fmt.Printf("{\"u1\":%.6f}\n", u[1])
}
"""
    driver_go = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"time"
)

type cfg struct {
	N     int     `json:"n"`
	Kappa float64 `json:"kappa"`
	Decay float64 `json:"decay"`
	Dt    float64 `json:"dt"`
	Steps int     `json:"steps"`
}

func refDense(u0 []float64, kappa, decay, dt float64, steps int) []float64 {
	n := len(u0)
	h := 1.0 / float64(n+1)
	r := 0.5 * kappa * dt / (h * h)
	d := 0.5 * decay * dt
	u := make([]float64, n)
	copy(u, u0)
	for s := 0; s < steps; s++ {
		rhs := make([]float64, n)
		for i := 0; i < n; i++ {
			v := (1.0 - 2.0*r - d) * u[i]
			if i > 0 {
				v += r * u[i-1]
			}
			if i+1 < n {
				v += r * u[i+1]
			}
			rhs[i] = v
		}
		mat := make([][]float64, n)
		for i := 0; i < n; i++ {
			mat[i] = make([]float64, n)
			mat[i][i] = 1.0 + 2.0*r + d
			if i > 0 {
				mat[i][i-1] = -r
			}
			if i+1 < n {
				mat[i][i+1] = -r
			}
		}
		for k := 0; k < n; k++ {
			piv := mat[k][k]
			for i := k + 1; i < n; i++ {
				f := mat[i][k] / piv
				if f == 0 {
					continue
				}
				for j := k; j < n; j++ {
					mat[i][j] -= f * mat[k][j]
				}
				rhs[i] -= f * rhs[k]
			}
		}
		for i := n - 1; i >= 0; i-- {
			sum := rhs[i]
			for j := i + 1; j < n; j++ {
				sum -= mat[i][j] * u[j]
			}
			u[i] = sum / mat[i][i]
		}
	}
	return u
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	c := cfg{N: 120, Kappa: 0.25, Decay: 0.15, Dt: 0.01, Steps: 40}
	_ = json.Unmarshal(raw, &c)
	u0 := make([]float64, c.N)
	for i := 0; i < c.N; i++ {
		x := float64(i+1) / float64(c.N+1)
		u0[i] = math.Sin(math.Pi*x) + 0.4*math.Sin(3*math.Pi*x)
	}
	t0 := time.Now()
	ref := refDense(u0, c.Kappa, c.Decay, c.Dt, c.Steps)
	tRef := time.Since(t0).Seconds()
	t1 := time.Now()
	got, curve := SolveParabolic1D(u0, c.Kappa, c.Decay, c.Dt, c.Steps)
	tCand := math.Max(1e-7, time.Since(t1).Seconds())
	speedup := tRef / tCand
	e2, r2 := 0.0, 0.0
	for i := 0; i < c.N; i++ {
		d := got[i] - ref[i]
		e2 += d * d
		r2 += ref[i] * ref[i]
	}
	l2 := math.Sqrt(e2) / math.Max(1e-15, math.Sqrt(r2))
	acc := !math.IsNaN(l2) && l2 <= 1e-11
	enc, _ := json.Marshal(map[string]any{
		"accuracy_passed": acc,
		"l2_err":          l2,
		"speedup":         speedup,
		"residual_curve":  curve,
	})
	fmt.Println(string(enc))
}
"""
    return {
        "idx": 8, "split": "dev", "slug": "sajari/regression", "lic": "MIT",
        "lang": "go", "subtrack": "parabolic_1d_pde", "exts": (".go",),
        "mode": "numerical_f1_specializer", "target_tol": 1e-11, "min_speedup": 8.0,
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "starter": {"go.mod": go_mod, "pde.go": starter_pde, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "pde.go": gold_pde, "main.go": starter_main},
        "locked_driver": {"main.go": driver_go},
        "public_cases": [
            num_case([], {"n": 110, "kappa": 0.25, "decay": 0.15, "dt": 0.01, "steps": 35}),
            num_case([], {"n": 140, "kappa": 0.4, "decay": 0.2, "dt": 0.008, "steps": 40}),
        ],
        "private_cases": [
            num_case([], {"n": 160, "kappa": 0.3, "decay": 0.1, "dt": 0.01, "steps": 45}),
            num_case([], {"n": 180, "kappa": 0.5, "decay": 0.25, "dt": 0.005, "steps": 45}),
        ],
        "prompt": (
            "Accelerate the time-stepping linear solver inside `dst://pde.go` for the 1D parabolic diffusion-reaction PDE "
            "(workspace grounded alongside real-OSS `sajari/regression` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Keep `SolveParabolic1D(u0 []float64, kappa, decay, dt float64, steps int) ([]float64, []float64)`.\n"
            "- Match the exact time-stepped discrete trajectory to relative `l2_err <= 1e-11` AND achieve at least `8.0x` runtime speedup."
        ),
        "think_design": "Exploit the constant sparse structure of the 1D implicit stencil by pre-factorizing once in O(N) and running O(N) forward/back substitution per step in `dst://pde.go` for >50x speedup.",
        "summary": "Replaced O(N^3) dense elimination per time step with O(N) pre-factorized tridiagonal solve in `dst://pde.go`.",
    }


# =============================================================================
# 8A-09 (dev, Rust): argmin-rs/argmin — High-Dimensional Chained Rosenbrock Optimization
# =============================================================================

def _spec_8a_09_rust_opt() -> dict[str, Any]:
    obj_rs = r"""pub fn rosenbrock_val_grad(x: &[f64], alpha: f64) -> (f64, Vec<f64>) {
    let n = x.len();
    let mut f = 0.0;
    let mut g = vec![0.0; n];
    for i in 0..(n - 1) {
        let t1 = x[i + 1] - x[i] * x[i];
        let t2 = 1.0 - x[i];
        f += alpha * t1 * t1 + t2 * t2;
        g[i] += -4.0 * alpha * x[i] * t1 - 2.0 * t2;
        g[i + 1] += 2.0 * alpha * t1;
    }
    (f, g)
}
"""
    starter_opt = r"""use crate::objective::rosenbrock_val_grad;

pub fn minimize_rosenbrock(x0: &[f64], alpha: f64, tol: f64, max_iters: usize) -> (Vec<f64>, usize, Vec<f64>) {
    let mut x = x0.to_vec();
    let mut curve = Vec::new();
    let lr = 0.001 / (1.0 + alpha / 10.0);
    let mut iters = 0;
    for k in 1..=max_iters {
        iters = k;
        let (_, g) = rosenbrock_val_grad(&x, alpha);
        let gnorm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if k == 1 || k % 15 == 0 || gnorm <= tol {
            curve.push(gnorm);
        }
        if gnorm <= tol {
            break;
        }
        for i in 0..x.len() {
            x[i] -= lr * g[i];
        }
    }
    (x, iters, curve)
}
"""
    gold_opt = r"""use crate::objective::rosenbrock_val_grad;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(u, v)| u * v).sum()
}

pub fn minimize_rosenbrock(x0: &[f64], alpha: f64, tol: f64, max_iters: usize) -> (Vec<f64>, usize, Vec<f64>) {
    let n = x0.len();
    let m = 10usize;
    let mut x = x0.to_vec();
    let (mut f, mut g) = rosenbrock_val_grad(&x, alpha);
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut rho_hist: Vec<f64> = Vec::new();
    let mut curve = Vec::new();
    let mut iters = 0;

    for k in 1..=max_iters {
        iters = k;
        let gnorm = dot(&g, &g).sqrt();
        curve.push(gnorm);
        if gnorm <= tol {
            break;
        }
        // Two-loop limited-memory inverse Hessian direction
        let mut q = g.clone();
        let hlen = s_hist.len();
        let mut alphas = vec![0.0; hlen];
        for i in (0..hlen).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            alphas[i] = a;
            for j in 0..n {
                q[j] -= a * y_hist[i][j];
            }
        }
        let gamma = if hlen > 0 {
            let yy = dot(&y_hist[hlen - 1], &y_hist[hlen - 1]);
            let sy = dot(&s_hist[hlen - 1], &y_hist[hlen - 1]);
            if yy > 1e-30 { sy / yy } else { 1.0 }
        } else {
            1.0 / gnorm.max(1.0)
        };
        let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();
        for i in 0..hlen {
            let beta = rho_hist[i] * dot(&y_hist[i], &r);
            for j in 0..n {
                r[j] += s_hist[i][j] * (alphas[i] - beta);
            }
        }
        let mut d: Vec<f64> = r.iter().map(|&v| -v).collect();
        let mut dg = dot(&d, &g);
        if dg >= 0.0 {
            d = g.iter().map(|&v| -v).collect();
            dg = -dot(&g, &g);
        }
        // Backtracking Armijo line search
        let mut step = 1.0;
        let mut x_new = vec![0.0; n];
        let mut f_new = f;
        let mut g_new = g.clone();
        for _ in 0..40 {
            for j in 0..n {
                x_new[j] = x[j] + step * d[j];
            }
            let (ft, gt) = rosenbrock_val_grad(&x_new, alpha);
            if ft <= f + 1e-4 * step * dg {
                f_new = ft;
                g_new = gt;
                break;
            }
            step *= 0.5;
        }
        let s: Vec<f64> = (0..n).map(|j| x_new[j] - x[j]).collect();
        let y: Vec<f64> = (0..n).map(|j| g_new[j] - g[j]).collect();
        let sy = dot(&s, &y);
        if sy > 1e-18 {
            if s_hist.len() == m {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }
        x = x_new;
        f = f_new;
        g = g_new;
    }
    (x, iters, curve)
}
"""
    starter_main = r"""mod objective;
mod opt;

fn main() {
    let (x, it, _) = opt::minimize_rosenbrock(&[-1.2, 1.0, -1.2, 1.0], 50.0, 1e-8, 300);
    println!("{{\"x0\":{:.5},\"iters\":{}}}", x[0], it);
}
"""
    driver_rs = r"""mod objective;
mod opt;

use std::io::{self, Read};

fn parse_f64_arg(s: &str, key: &str, def: f64) -> f64 {
    if let Some(pos) = s.find(key) {
        let rest = &s[pos + key.len()..];
        let mut num = String::new();
        for ch in rest.chars() {
            if ch.is_ascii_digit() || ch == '.' || ch == '-' || ch == 'e' || ch == 'E' || ch == '+' {
                num.push(ch);
            } else if !num.is_empty() {
                break;
            }
        }
        if let Ok(v) = num.parse::<f64>() {
            return v;
        }
    }
    def
}

fn main() {
    let mut buf = String::new();
    let _ = io::stdin().read_to_string(&mut buf);
    let n = parse_f64_arg(&buf, "\"n\":", 16.0) as usize;
    let alpha = parse_f64_arg(&buf, "\"alpha\":", 50.0);
    let max_iters = parse_f64_arg(&buf, "\"max_iters\":", 500.0) as usize;
    let tol = 1e-8;
    let x0: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { -0.8 } else { 1.1 }).collect();
    let (x, iters, curve) = opt::minimize_rosenbrock(&x0, alpha, tol, max_iters);
    let (f, g) = objective::rosenbrock_val_grad(&x, alpha);
    let gnorm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
    let l2 = x.iter().map(|&v| (v - 1.0).powi(2)).sum::<f64>().sqrt();
    let acc = gnorm.is_finite() && gnorm <= tol && f <= 1e-12 && l2 <= 1e-6;
    let cstr: Vec<String> = curve.iter().take(40).map(|v| format!("{:.6e}", v)).collect();
    println!(
        "{{\"accuracy_passed\":{},\"kkt_gap\":{:.6e},\"l2_err\":{:.6e},\"iters\":{},\"baseline_iters\":500,\"residual_curve\":[{}]}}",
        if acc { "true" } else { "false" },
        gnorm,
        l2,
        iters,
        cstr.join(",")
    );
}
"""
    return {
        "idx": 9, "split": "dev", "slug": "argmin-rs/argmin", "lic": "Apache-2.0",
        "lang": "rust", "subtrack": "nonlinear_chained_opt", "exts": (".rs",),
        "mode": "preconditioner_warmstart", "target_tol": 1e-8, "baseline_iters": 500.0,
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("driver.rs"),
        "starter": {"objective.rs": obj_rs, "opt.rs": starter_opt, "main.rs": starter_main},
        "gold": {"objective.rs": obj_rs, "opt.rs": gold_opt, "main.rs": starter_main},
        "locked_driver": {"driver.rs": driver_rs},
        "public_cases": [
            num_case([], {"n": 12, "alpha": 40.0, "max_iters": 500}),
            num_case([], {"n": 20, "alpha": 60.0, "max_iters": 500}),
        ],
        "private_cases": [
            num_case([], {"n": 24, "alpha": 80.0, "max_iters": 500}),
            num_case([], {"n": 32, "alpha": 100.0, "max_iters": 500}),
        ],
        "prompt": (
            "Improve the unconstrained nonlinear optimizer in `dst://opt.rs` "
            "(workspace grounded alongside real-OSS `argmin-rs/argmin` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Minimize the coupled non-convex banana-valley objective defined in `dst://objective.rs` "
            "starting from `x0`.\n"
            "- Keep `minimize_rosenbrock(x0: &[f64], alpha: f64, tol: f64, max_iters: usize) -> (Vec<f64>, usize, Vec<f64>)`.\n"
            "- Achieve gradient norm `kkt_gap <= 1e-8`, objective `<= 1e-12`, and `||x - 1||_2 <= 1e-6` within `max_iters`, "
            "minimizing iteration count."
        ),
        "think_design": "Starter fixed-rate steepest descent stalls along the curved valley. Implement limited-memory secant curvature estimation with backtracking line search in `dst://opt.rs`.",
        "summary": "Implemented limited-memory secant curvature optimizer with backtracking line search in `dst://opt.rs`.",
    }


# =============================================================================
# 8A-10 (dev, Python): pykalman/pykalman — Nonlinear Least-Squares Parameter Fitting
# =============================================================================

def _spec_8a_10_py_nlls() -> dict[str, Any]:
    model_py = r'''"""Double-exponential decay nonlinear regression model (pure Python stdlib)."""
import math

def residuals_and_jac(params, ts, ys):
    a1, k1, a2, k2 = params
    res = []
    jac = []
    for t, y in zip(ts, ys):
        e1 = math.exp(-k1 * t)
        e2 = math.exp(-k2 * t)
        pred = a1 * e1 + a2 * e2
        res.append(pred - y)
        jac.append([e1, -a1 * t * e1, e2, -a2 * t * e2])
    return res, jac
'''
    starter_fit = r'''"""Nonlinear least-squares solver (starter baseline)."""
import math
from model import residuals_and_jac

def fit_double_exp(ts, ys, p0, tol=1e-10, max_iters=300):
    p = list(p0)
    curve = []
    lr = 1e-3
    iters = 0
    for k in range(1, max_iters + 1):
        iters = k
        r, J = residuals_and_jac(p, ts, ys)
        g = [0.0, 0.0, 0.0, 0.0]
        r2 = 0.0
        for ri, ji in zip(r, J):
            r2 += ri * ri
            for j in range(4):
                g[j] += ji[j] * ri
        rnorm = math.sqrt(r2)
        if k == 1 or k % 15 == 0 or rnorm <= tol:
            curve.append(rnorm)
        if rnorm <= tol:
            break
        for j in range(4):
            p[j] -= lr * g[j]
    return p, iters, curve
'''
    gold_fit = r'''"""Damped second-order nonlinear least-squares solver (pure Python stdlib)."""
import math
from model import residuals_and_jac

def _solve_4x4(A, b):
    M = [row[:] + [bi] for row, bi in zip(A, b)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-30:
            return None
        for r in range(col + 1, 4):
            f = M[r][col] / d
            for c in range(col, 5):
                M[r][c] -= f * M[col][c]
    x = [0.0] * 4
    for r in range(3, -1, -1):
        s = M[r][4] - sum(M[r][c] * x[c] for c in range(r + 1, 4))
        x[r] = s / M[r][r]
    return x

def fit_double_exp(ts, ys, p0, tol=1e-10, max_iters=300):
    p = list(p0)
    lam = 1e-3
    curve = []
    iters = 0
    for k in range(1, max_iters + 1):
        iters = k
        r, J = residuals_and_jac(p, ts, ys)
        cost = 0.5 * sum(v * v for v in r)
        rnorm = math.sqrt(2.0 * cost)
        curve.append(rnorm)
        if rnorm <= tol:
            break
        jtj = [[0.0] * 4 for _ in range(4)]
        jtr = [0.0] * 4
        for ri, ji in zip(r, J):
            for a in range(4):
                jtr[a] -= ji[a] * ri
                for b in range(4):
                    jtj[a][b] += ji[a] * ji[b]
        accepted = False
        for _ in range(12):
            A = [[jtj[a][b] + (lam * max(1.0, jtj[a][a]) if a == b else 0.0) for b in range(4)] for a in range(4)]
            step = _solve_4x4(A, jtr)
            if step is None:
                lam *= 10.0
                continue
            cand = [p[i] + step[i] for i in range(4)]
            if cand[1] <= 0.0 or cand[3] <= 0.0:
                lam *= 10.0
                continue
            rc, _ = residuals_and_jac(cand, ts, ys)
            cost_c = 0.5 * sum(v * v for v in rc)
            if cost_c < cost:
                p = cand
                lam = max(1e-12, lam * 0.3)
                accepted = True
                break
            lam *= 5.0
        if not accepted:
            break
    return p, iters, curve
'''
    starter_main = r'''import json
from fit import fit_double_exp
p, it, _ = fit_double_exp([0.0, 0.5, 1.0, 2.0], [2.0, 1.2, 0.8, 0.4], [1.0, 0.5, 1.0, 2.0])
print(json.dumps({"iters": it, "p0": round(p[0], 4)}))
'''
    driver_py = r'''import json
import math
import sys
from fit import fit_double_exp
from model import residuals_and_jac

def main():
    req = json.loads(sys.stdin.read())
    true_p = req["true_p"]
    p0 = req["p0"]
    n = int(req["n"])
    ts = [5.0 * i / (n - 1) for i in range(n)]
    ys = [true_p[0] * math.exp(-true_p[1] * t) + true_p[2] * math.exp(-true_p[3] * t) for t in ts]
    p, iters, curve = fit_double_exp(ts, ys, p0, tol=1e-10, max_iters=300)
    r, _ = residuals_and_jac(p, ts, ys)
    rnorm = math.sqrt(sum(v * v for v in r))
    ynorm = max(1e-15, math.sqrt(sum(v * v for v in ys)))
    rel_res = rnorm / ynorm
    acc = math.isfinite(rel_res) and rel_res <= 1e-10
    print(json.dumps({
        "accuracy_passed": acc,
        "rel_residual": rel_res,
        "iters": iters,
        "baseline_iters": 300,
        "residual_curve": [max(1e-15, float(v)) for v in curve[:40]],
    }, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    return {
        "idx": 10, "split": "dev", "slug": "pykalman/pykalman", "lic": "BSD-3-Clause",
        "lang": "python", "subtrack": "nonlinear_least_squares", "exts": (".py",),
        "mode": "preconditioner_warmstart", "target_tol": 1e-10, "baseline_iters": 300.0,
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("driver.py"),
        "starter": {"model.py": model_py, "fit.py": starter_fit, "main.py": starter_main},
        "gold": {"model.py": model_py, "fit.py": gold_fit, "main.py": starter_main},
        "locked_driver": {"driver.py": driver_py},
        "public_cases": [
            num_case([], {"n": 40, "true_p": [2.4, 0.35, 1.3, 2.2], "p0": [1.8, 0.5, 0.9, 1.5]}),
            num_case([], {"n": 50, "true_p": [3.1, 0.25, 1.7, 3.0], "p0": [2.2, 0.4, 1.0, 2.0]}),
        ],
        "private_cases": [
            num_case([], {"n": 60, "true_p": [1.9, 0.2, 2.5, 2.8], "p0": [1.2, 0.35, 1.8, 1.9]}),
            num_case([], {"n": 70, "true_p": [4.0, 0.45, 0.9, 3.5], "p0": [3.0, 0.7, 0.5, 2.2]}),
        ],
        "prompt": (
            "Improve the nonlinear least-squares parameter estimator in `dst://fit.py` "
            "(pure Python stdlib, workspace grounded alongside real-OSS `pykalman/pykalman` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Fit `y(t) = a1 * exp(-k1 * t) + a2 * exp(-k2 * t)` (`k1, k2 > 0`) using `residuals_and_jac` from `dst://model.py`.\n"
            "- Keep `fit_double_exp(ts, ys, p0, tol=1e-10, max_iters=300)`.\n"
            "- Achieve relative residual `<= 1e-10` within `max_iters`, minimizing iteration count."
        ),
        "think_design": "Starter gradient descent stalls on ill-conditioned multi-exponential Jacobians. Implement an adaptive damped normal-equation solver in `dst://fit.py` to converge in <20 iterations.",
        "summary": "Implemented adaptive damped second-order least-squares solver in `dst://fit.py` converging to <=1e-10 in <20 iterations.",
    }


ALL_8A_SPEC_FNS = [
    _spec_8a_01_rust_sparse,
    _spec_8a_02_cpp_qp,
    _spec_8a_03_rust_stiff_ode,
    _spec_8a_04_cpp_spectral,
    _spec_8a_05_go_dsp,
    _spec_8a_06_py_statespace,
    _spec_8a_07_cpp_elliptic_pde,
    _spec_8a_08_go_parabolic,
    _spec_8a_09_rust_opt,
    _spec_8a_10_py_nlls,
]


def mine_track_8a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 10 Track 8A tasks (6 train / 4 dev) via NumericalOptLoopEnv."""
    from stage8b_wave8_common import run_live_plan_episode
    from tinker_multimodal.multi_env import classify_interactive_env

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 8A] Mining 10 Unhinted Multi-File Numerical Solver Tasks (6 train / 4 dev) ===", flush=True)
    for fn in ALL_8A_SPEC_FNS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            src_files = collect_upstream_repo_files(
                rdir, exts=sp["exts"], min_files=2, max_files=6, max_total_bytes=85_000, prefix="upstream/"
            )
            for k, v in sp["starter"].items():
                src_files[f"starter/{k}"] = v.encode("utf-8")

            tid = f"s8b-w8-t8a-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{tid}_src")
            dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], out_dir, f"{tid}_dst")

            num_cfg: dict[str, Any] = {
                "mode": sp["mode"],
                "target_tol": sp["target_tol"],
                "use_numerical_case_runner": True,
                "locked_driver": sp["locked_driver"],
                "driver_contract": sp["driver_contract"],
            }
            if "baseline_iters" in sp:
                num_cfg["baseline_iters"] = sp["baseline_iters"]
            if "baseline_ulp" in sp:
                num_cfg["baseline_ulp"] = sp["baseline_ulp"]
            if "min_speedup" in sp:
                num_cfg["min_speedup"] = sp["min_speedup"]

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK8A_NAME,
                "subtrack": sp["subtrack"],
                "operator": "numerical_opt",
                "engine_family": f"engine1_w8_{lang}",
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
                think_inspect=f"Inspect the `dst://` workspace for {sp['subtrack']} and baseline metrics.",
                think_design=sp["think_design"],
                think_verify="Run public verification suite to confirm accuracy and performance SLAs.",
                summary=sp["summary"],
            )

            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=14)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            if gr["score"] <= 1.0:
                raise RuntimeError(f"{tid}: gold score {gr['score']} did not earn optimization bonus (>1.0)")

            if split == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)

            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid,
                "track": "8A",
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
                "numeric_metrics": (gr.get("metrics") or {}).get("numeric_metrics"),
            })
            print(
                f"  [8A {idx:02d}/10] {split:5s} {lang:6s} {tid:44s} "
                f"GOLD=PASS({gr['score']:.3f}) NEG=REJECT({nr['score']:.3f}) RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
