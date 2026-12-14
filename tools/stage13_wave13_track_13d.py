"""Track 13D — 7 Unhinted Coupled Multi-Stage Scientific/HPC/Optimization Numerical Tasks
(`5` train / `2` dev -> `vloop_train.jsonl`, `vloop_dev.jsonl`).

Runtime: `NumericalOptLoopEnv` (continuous `[0.0, 1.5]` reward, ZERO algorithmic/formula hints,
ZERO `BUG:` comments, `gold_score >= 1.35`, unmodified starter `100% NEG REJECT`).

7 Unique Pinned-SHA Real OSS Scientific/HPC/Optimization Repos across C, C++, Rust, Python, Go:
  13D-01 (train, C,      BSD-2-Clause): `petsc/petsc`       — Coupled 2D Anisotropic Reaction-Diffusion Sparse Assembly & Solver
  13D-02 (train, C++,    Apache-2.0):   `hypre-space/hypre` — Coupled Variable-Coefficient 2D Elliptic PDE Sparse Assembly & Solver
  13D-03 (train, Rust,   LGPL-3.0):     `FEniCS/dolfinx`    — Coupled 2D Advection-Diffusion Nonsymmetric Sparse Assembly & Solver
  13D-04 (train, Python, LGPL-2.1):     `su2code/SU2`       — Coupled 1D Nonlinear Elliptic BVP & Distributed-Control Optimization
  13D-05 (train, Go,     GPL-2.0):      `lammps/lammps`     — Coupled 2D Anharmonic Elastic Lattice Energy-Minimization Equilibrium
  13D-06 (dev,   C++,    LGPL-3.0):     `precice/precice`   — Partitioned Coupled Two-Subdomain Thermal-Interface Equilibrium
  13D-07 (dev,   C,      LGPL-2.1):     `stevengj/nlopt`    — Coupled Discrete-PDE-Constrained Nonlinear Optimization
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage13_wave13_common import (
    LINEAGE,
    TRACK13D_NAME,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    sparse_clone_oss_repo,
    track_peak_rss,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 13D-01 (train, C, BSD-2-Clause): petsc/petsc
# Coupled 2D Anisotropic Reaction-Diffusion Sparse CSR Assembly & Solver
# =============================================================================
def _spec_13d_01_petsc_c() -> dict[str, Any]:
    hdr = r"""#ifndef PETSC_ANISO_H
#define PETSC_ANISO_H
int solve_aniso_rd(int nx, int ny, double ax, double ay, double sigma,
                   const double *rhs, double *u_out, int *iters_out);
#endif
"""
    starter_c = r"""#include "petsc_aniso.h"
#include <math.h>
#include <stdlib.h>

int solve_aniso_rd(int nx, int ny, double ax, double ay, double sigma,
                   const double *rhs, double *u_out, int *iters_out) {
    int n = nx * ny;
    double hx = 1.0 / (nx + 1.0);
    double hy = 1.0 / (ny + 1.0);
    double cx = ax / (hx * hx);
    double cy = ay / (hy * hy);
    double diag = 2.0 * cx + 2.0 * cy + sigma;
    double *tmp = (double *)calloc((size_t)n, sizeof(double));
    for (int i = 0; i < n; ++i) u_out[i] = 0.0;
    int max_it = 40;
    for (int it = 0; it < max_it; ++it) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int idx = j * nx + i;
                double s = rhs[idx];
                if (i > 0) s += cx * u_out[idx - 1];
                if (i + 1 < nx) s += cx * u_out[idx + 1];
                if (j > 0) s += cy * u_out[idx - nx];
                if (j + 1 < ny) s += cy * u_out[idx + nx];
                tmp[idx] = s / diag;
            }
        }
        for (int i = 0; i < n; ++i) u_out[i] = tmp[i];
    }
    free(tmp);
    *iters_out = 600;
    return 0;
}
"""
    gold_c = r"""#include "petsc_aniso.h"
#include <math.h>
#include <stdlib.h>

typedef struct {
    int n;
    int *row_ptr;
    int *col_idx;
    double *val;
    double *diag;
} CSR;

static CSR assemble_csr(int nx, int ny, double ax, double ay, double sigma) {
    int n = nx * ny;
    double hx = 1.0 / (nx + 1.0);
    double hy = 1.0 / (ny + 1.0);
    double cx = ax / (hx * hx);
    double cy = ay / (hy * hy);
    double d = 2.0 * cx + 2.0 * cy + sigma;
    CSR a;
    a.n = n;
    a.row_ptr = (int *)malloc((size_t)(n + 1) * sizeof(int));
    a.col_idx = (int *)malloc((size_t)(5 * n) * sizeof(int));
    a.val = (double *)malloc((size_t)(5 * n) * sizeof(double));
    a.diag = (double *)malloc((size_t)n * sizeof(double));
    int nnz = 0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int row = j * nx + i;
            a.row_ptr[row] = nnz;
            if (j > 0)      { a.col_idx[nnz] = row - nx; a.val[nnz++] = -cy; }
            if (i > 0)      { a.col_idx[nnz] = row - 1;  a.val[nnz++] = -cx; }
            a.col_idx[nnz] = row; a.val[nnz++] = d; a.diag[row] = d;
            if (i + 1 < nx) { a.col_idx[nnz] = row + 1;  a.val[nnz++] = -cx; }
            if (j + 1 < ny) { a.col_idx[nnz] = row + nx; a.val[nnz++] = -cy; }
        }
    }
    a.row_ptr[n] = nnz;
    return a;
}

static void csr_matvec(const CSR *a, const double *x, double *y) {
    for (int i = 0; i < a->n; ++i) {
        double s = 0.0;
        for (int k = a->row_ptr[i]; k < a->row_ptr[i + 1]; ++k) s += a->val[k] * x[a->col_idx[k]];
        y[i] = s;
    }
}

static void apply_ssor(const CSR *a, const double *r, double *z, double omega) {
    int n = a->n;
    for (int i = 0; i < n; ++i) {
        double s = r[i];
        for (int k = a->row_ptr[i]; k < a->row_ptr[i + 1]; ++k) {
            int c = a->col_idx[k];
            if (c < i) s -= omega * a->val[k] * z[c];
        }
        z[i] = s / a->diag[i];
    }
    for (int i = 0; i < n; ++i) z[i] *= a->diag[i];
    for (int i = n - 1; i >= 0; --i) {
        double s = z[i];
        for (int k = a->row_ptr[i]; k < a->row_ptr[i + 1]; ++k) {
            int c = a->col_idx[k];
            if (c > i) s -= omega * a->val[k] * z[c];
        }
        z[i] = s / a->diag[i];
    }
}

static double dot(int n, const double *a, const double *b) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

int solve_aniso_rd(int nx, int ny, double ax, double ay, double sigma,
                   const double *rhs, double *u_out, int *iters_out) {
    CSR a = assemble_csr(nx, ny, ax, ay, sigma);
    int n = a.n;
    double *r = (double *)malloc((size_t)n * sizeof(double));
    double *z = (double *)malloc((size_t)n * sizeof(double));
    double *p = (double *)malloc((size_t)n * sizeof(double));
    double *ap = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) { u_out[i] = 0.0; r[i] = rhs[i]; }
    double bnorm = sqrt(dot(n, rhs, rhs));
    if (bnorm < 1e-30) bnorm = 1.0;
    double omega = 1.45;
    apply_ssor(&a, r, z, omega);
    for (int i = 0; i < n; ++i) p[i] = z[i];
    double rz = dot(n, r, z);
    int it = 0;
    for (it = 1; it <= 500; ++it) {
        csr_matvec(&a, p, ap);
        double pap = dot(n, p, ap);
        double alpha = rz / pap;
        for (int i = 0; i < n; ++i) {
            u_out[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if (sqrt(dot(n, r, r)) / bnorm <= 1e-12) break;
        apply_ssor(&a, r, z, omega);
        double rz_new = dot(n, r, z);
        double beta = rz_new / rz;
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    *iters_out = it;
    free(a.row_ptr); free(a.col_idx); free(a.val); free(a.diag);
    free(r); free(z); free(p); free(ap);
    return 0;
}
"""
    driver_c = r"""#include "petsc_aniso.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    int cid = 1;
    if (scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    int nx = 24, ny = 24;
    double ax = 40.0, ay = 1.0, sigma = 2.5;
    if (cid == 2) { nx = 28; ny = 24; ax = 1.0; ay = 65.0; sigma = 0.8; }
    else if (cid == 3) { nx = 30; ny = 30; ax = 120.0; ay = 1.0; sigma = 1.2; }
    else if (cid == 4) { nx = 32; ny = 28; ax = 2.0; ay = 150.0; sigma = 4.0; }

    int n = nx * ny;
    double hx = 1.0 / (nx + 1.0), hy = 1.0 / (ny + 1.0);
    double cx = ax / (hx * hx), cy = ay / (hy * hy), d = 2.0 * cx + 2.0 * cy + sigma;
    double *u_true = (double *)malloc((size_t)n * sizeof(double));
    double *rhs = (double *)malloc((size_t)n * sizeof(double));
    double *u = (double *)malloc((size_t)n * sizeof(double));
    const double PI = 3.14159265358979323846;
    for (int j = 0; j < ny; ++j) {
        double y = (j + 1) * hy;
        for (int i = 0; i < nx; ++i) {
            double x = (i + 1) * hx;
            u_true[j * nx + i] = sin(PI * x) * sin(2.0 * PI * y) + 0.3 * sin(3.0 * PI * x) * sin(PI * y);
        }
    }
    double bnorm2 = 0.0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx = j * nx + i;
            double v = d * u_true[idx];
            if (i > 0) v -= cx * u_true[idx - 1];
            if (i + 1 < nx) v -= cx * u_true[idx + 1];
            if (j > 0) v -= cy * u_true[idx - nx];
            if (j + 1 < ny) v -= cy * u_true[idx + nx];
            rhs[idx] = v;
            bnorm2 += v * v;
        }
    }
    int iters = 0;
    solve_aniso_rd(nx, ny, ax, ay, sigma, rhs, u, &iters);
    double res2 = 0.0, max_err = 0.0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx = j * nx + i;
            double v = d * u[idx];
            if (i > 0) v -= cx * u[idx - 1];
            if (i + 1 < nx) v -= cx * u[idx + 1];
            if (j > 0) v -= cy * u[idx - nx];
            if (j + 1 < ny) v -= cy * u[idx + nx];
            double r = v - rhs[idx];
            res2 += r * r;
            double e = fabs(u[idx] - u_true[idx]);
            if (e > max_err) max_err = e;
        }
    }
    double rel_res = sqrt(res2) / sqrt(bnorm2);
    int ok = (rel_res <= 1e-10 && max_err <= 1e-9) ? 1 : 0;
    printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
           rel_res, max_err, iters, ok ? "true" : "false");
    free(u_true); free(rhs); free(u);
    return 0;
}
"""
    return {
        "idx": 1, "split": "train", "lang": "c", "slug": "petsc/petsc", "lic": "BSD-2-Clause",
        "exts": (".c", ".h"), "prefs": ("src/ksp/ksp/", "src/ksp/pc/"),
        "subtrack": "coupled_petsc_aniso_rd_sparse_c", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 600,
        "starter": {"petsc_aniso.h": hdr, "petsc_aniso.c": starter_c},
        "gold": {"petsc_aniso.h": hdr, "petsc_aniso.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "petsc_aniso.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["petsc_aniso.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["petsc_aniso.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://petsc_aniso.c` (grounded in `petsc/petsc` under `src://upstream/`) to solve the "
            "strongly anisotropic 2D Dirichlet reaction-diffusion system `(-ax * d^2/dx^2 - ay * d^2/dy^2 + sigma) u = rhs` "
            "on an `nx x ny` interior grid (`hx = 1/(nx+1)`, `hy = 1/(ny+1)`). Reach relative residual `<= 1e-10` and "
            "pointwise error `<= 1e-9` with minimal solver iterations reported in `*iters_out`. Keep `dst://petsc_aniso.h` intact."
        ),
        "think_design": "Assemble the sparse 5-point CSR operator and pair a symmetric splitting with an orthogonal Krylov iteration.",
        "summary": "Implemented sparse CSR assembly and preconditioned iterative solver in `petsc_aniso.c`.",
    }


# =============================================================================
# 13D-02 (train, C++, Apache-2.0): hypre-space/hypre
# Coupled Variable-Coefficient 2D Elliptic PDE Sparse Assembly & Solver
# =============================================================================
def _spec_13d_02_hypre_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef HYPRE_VARCOEF_H
#define HYPRE_VARCOEF_H
#include <vector>
struct VarEllipticOut {
    std::vector<double> u;
    int iters;
};
VarEllipticOut solve_var_elliptic(int nx, int ny, double contrast,
                                  const std::vector<double> &kappa,
                                  const std::vector<double> &rhs);
#endif
"""
    starter_cpp = r"""#include "hypre_varcoef.h"
#include <cmath>

VarEllipticOut solve_var_elliptic(int nx, int ny, double contrast,
                                  const std::vector<double> &kappa,
                                  const std::vector<double> &rhs) {
    (void)contrast;
    int n = nx * ny;
    double h = 1.0 / (nx + 1.0);
    double invh2 = 1.0 / (h * h);
    std::vector<double> u(n, 0.0), tmp(n, 0.0);
    for (int it = 0; it < 30; ++it) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int idx = j * nx + i;
                double kc = kappa[idx];
                double kw = (i > 0) ? 0.5 * (kc + kappa[idx - 1]) : kc;
                double ke = (i + 1 < nx) ? 0.5 * (kc + kappa[idx + 1]) : kc;
                double ks = (j > 0) ? 0.5 * (kc + kappa[idx - nx]) : kc;
                double kn = (j + 1 < ny) ? 0.5 * (kc + kappa[idx + nx]) : kc;
                double d = (kw + ke + ks + kn) * invh2;
                double s = rhs[idx];
                if (i > 0) s += kw * invh2 * u[idx - 1];
                if (i + 1 < nx) s += ke * invh2 * u[idx + 1];
                if (j > 0) s += ks * invh2 * u[idx - nx];
                if (j + 1 < ny) s += kn * invh2 * u[idx + nx];
                tmp[idx] = s / d;
            }
        }
        u.swap(tmp);
    }
    return {u, 600};
}
"""
    gold_cpp = r"""#include "hypre_varcoef.h"
#include <cmath>

VarEllipticOut solve_var_elliptic(int nx, int ny, double contrast,
                                  const std::vector<double> &kappa,
                                  const std::vector<double> &rhs) {
    (void)contrast;
    int n = nx * ny;
    double h = 1.0 / (nx + 1.0);
    double invh2 = 1.0 / (h * h);
    std::vector<int> rp(n + 1, 0), ci;
    std::vector<double> val, diag(n, 0.0);
    ci.reserve(5 * n); val.reserve(5 * n);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int r = j * nx + i;
            rp[r] = (int)ci.size();
            double kc = kappa[r];
            double kw = (i > 0) ? 0.5 * (kc + kappa[r - 1]) : kc;
            double ke = (i + 1 < nx) ? 0.5 * (kc + kappa[r + 1]) : kc;
            double ks = (j > 0) ? 0.5 * (kc + kappa[r - nx]) : kc;
            double kn = (j + 1 < ny) ? 0.5 * (kc + kappa[r + nx]) : kc;
            double d = (kw + ke + ks + kn) * invh2;
            diag[r] = d;
            if (j > 0)      { ci.push_back(r - nx); val.push_back(-ks * invh2); }
            if (i > 0)      { ci.push_back(r - 1);  val.push_back(-kw * invh2); }
            ci.push_back(r); val.push_back(d);
            if (i + 1 < nx) { ci.push_back(r + 1);  val.push_back(-ke * invh2); }
            if (j + 1 < ny) { ci.push_back(r + nx); val.push_back(-kn * invh2); }
        }
    }
    rp[n] = (int)ci.size();

    auto matvec = [&](const std::vector<double> &x, std::vector<double> &y) {
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int k = rp[i]; k < rp[i + 1]; ++k) s += val[k] * x[ci[k]];
            y[i] = s;
        }
    };
    auto apply_pre = [&](const std::vector<double> &r, std::vector<double> &z) {
        const double w = 1.4;
        for (int i = 0; i < n; ++i) {
            double s = r[i];
            for (int k = rp[i]; k < rp[i + 1]; ++k) {
                int c = ci[k];
                if (c < i) s -= w * val[k] * z[c];
            }
            z[i] = s / diag[i];
        }
        for (int i = 0; i < n; ++i) z[i] *= diag[i];
        for (int i = n - 1; i >= 0; --i) {
            double s = z[i];
            for (int k = rp[i]; k < rp[i + 1]; ++k) {
                int c = ci[k];
                if (c > i) s -= w * val[k] * z[c];
            }
            z[i] = s / diag[i];
        }
    };
    auto dot = [&](const std::vector<double> &a, const std::vector<double> &b) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    };

    std::vector<double> u(n, 0.0), r = rhs, z(n, 0.0), p(n, 0.0), ap(n, 0.0);
    double bnorm = std::sqrt(dot(rhs, rhs));
    if (bnorm < 1e-30) bnorm = 1.0;
    apply_pre(r, z);
    p = z;
    double rz = dot(r, z);
    int it = 0;
    for (it = 1; it <= 500; ++it) {
        matvec(p, ap);
        double alpha = rz / dot(p, ap);
        for (int i = 0; i < n; ++i) {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if (std::sqrt(dot(r, r)) / bnorm <= 1e-12) break;
        apply_pre(r, z);
        double rz2 = dot(r, z);
        double beta = rz2 / rz;
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz = rz2;
    }
    return {u, it};
}
"""
    driver_cpp = r"""#include "hypre_varcoef.h"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    int nx = 22, ny = 22;
    double contrast = 25.0;
    if (cid == 2) { nx = 24; ny = 24; contrast = 80.0; }
    else if (cid == 3) { nx = 26; ny = 26; contrast = 150.0; }
    else if (cid == 4) { nx = 28; ny = 28; contrast = 300.0; }

    int n = nx * ny;
    double h = 1.0 / (nx + 1.0), invh2 = 1.0 / (h * h);
    const double PI = 3.14159265358979323846;
    std::vector<double> kappa(n), u_true(n), rhs(n);
    for (int j = 0; j < ny; ++j) {
        double y = (j + 1) * h;
        for (int i = 0; i < nx; ++i) {
            double x = (i + 1) * h;
            int idx = j * nx + i;
            kappa[idx] = 1.0 + (contrast - 1.0) * (0.5 + 0.5 * std::sin(2.0 * PI * x) * std::cos(2.0 * PI * y));
            u_true[idx] = std::sin(PI * x) * std::sin(PI * y) + 0.25 * std::sin(2.0 * PI * x) * std::sin(3.0 * PI * y);
        }
    }
    double b2 = 0.0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx = j * nx + i;
            double kc = kappa[idx];
            double kw = (i > 0) ? 0.5 * (kc + kappa[idx - 1]) : kc;
            double ke = (i + 1 < nx) ? 0.5 * (kc + kappa[idx + 1]) : kc;
            double ks = (j > 0) ? 0.5 * (kc + kappa[idx - nx]) : kc;
            double kn = (j + 1 < ny) ? 0.5 * (kc + kappa[idx + nx]) : kc;
            double v = (kw + ke + ks + kn) * invh2 * u_true[idx];
            if (i > 0) v -= kw * invh2 * u_true[idx - 1];
            if (i + 1 < nx) v -= ke * invh2 * u_true[idx + 1];
            if (j > 0) v -= ks * invh2 * u_true[idx - nx];
            if (j + 1 < ny) v -= kn * invh2 * u_true[idx + nx];
            rhs[idx] = v; b2 += v * v;
        }
    }
    auto out = solve_var_elliptic(nx, ny, contrast, kappa, rhs);
    double r2 = 0.0, me = 0.0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx = j * nx + i;
            double kc = kappa[idx];
            double kw = (i > 0) ? 0.5 * (kc + kappa[idx - 1]) : kc;
            double ke = (i + 1 < nx) ? 0.5 * (kc + kappa[idx + 1]) : kc;
            double ks = (j > 0) ? 0.5 * (kc + kappa[idx - nx]) : kc;
            double kn = (j + 1 < ny) ? 0.5 * (kc + kappa[idx + nx]) : kc;
            double v = (kw + ke + ks + kn) * invh2 * out.u[idx];
            if (i > 0) v -= kw * invh2 * out.u[idx - 1];
            if (i + 1 < nx) v -= ke * invh2 * out.u[idx + 1];
            if (j > 0) v -= ks * invh2 * out.u[idx - nx];
            if (j + 1 < ny) v -= kn * invh2 * out.u[idx + nx];
            double d = v - rhs[idx];
            r2 += d * d;
            double e = std::fabs(out.u[idx] - u_true[idx]);
            if (e > me) me = e;
        }
    }
    double rel = std::sqrt(r2) / std::sqrt(b2);
    bool ok = (rel <= 1e-10 && me <= 1e-9);
    std::printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
                rel, me, out.iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 2, "split": "train", "lang": "cpp", "slug": "hypre-space/hypre", "lic": "Apache-2.0",
        "exts": (".c", ".h"), "prefs": ("src/parcsr_ls/", "src/struct_ls/"),
        "subtrack": "coupled_hypre_varcoef_elliptic_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 600,
        "starter": {"hypre_varcoef.h": hdr, "hypre_varcoef.cpp": starter_cpp},
        "gold": {"hypre_varcoef.h": hdr, "hypre_varcoef.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "hypre_varcoef.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["hypre_varcoef.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["hypre_varcoef.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://hypre_varcoef.cpp` (grounded in `hypre-space/hypre` under `src://upstream/`) to assemble and "
            "solve the high-contrast variable-coefficient 2D elliptic operator `-div(kappa grad u) = rhs` with face "
            "conductivities averaged from adjacent cells and homogeneous Dirichlet boundary conditions on an `nx x ny` grid "
            "(`h = 1/(nx+1)`). Achieve relative residual `<= 1e-10` and pointwise error `<= 1e-9` with minimal iteration count "
            "in `VarEllipticOut.iters`. Keep `dst://hypre_varcoef.h` intact."
        ),
        "think_design": "Assemble the variable-coefficient sparse CSR system and solve it with a fast preconditioned symmetric iterative method.",
        "summary": "Implemented sparse CSR assembly and high-contrast elliptic solver in `hypre_varcoef.cpp`.",
    }


# =============================================================================
# 13D-03 (train, Rust, LGPL-3.0): FEniCS/dolfinx
# Coupled 2D Advection-Diffusion Nonsymmetric Sparse Assembly & Solver
# =============================================================================
def _spec_13d_03_dolfinx_rs() -> dict[str, Any]:
    starter_rs = r'''pub fn solve_adv_diff(nx: usize, ny: usize, eps: f64, bx: f64, by: f64, rhs: &[f64]) -> (Vec<f64>, usize) {
    let n = nx * ny;
    let h = 1.0 / ((nx + 1) as f64);
    let diff = eps / (h * h);
    let ax = bx / h;
    let ay = by / h;
    let d = 4.0 * diff + ax.abs() + ay.abs();
    let mut u = vec![0.0; n];
    let mut tmp = vec![0.0; n];
    for _ in 0..35 {
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                let mut s = rhs[idx];
                if i > 0 { s += (diff + ax.max(0.0)) * u[idx - 1]; }
                if i + 1 < nx { s += (diff + (-ax).max(0.0)) * u[idx + 1]; }
                if j > 0 { s += (diff + ay.max(0.0)) * u[idx - nx]; }
                if j + 1 < ny { s += (diff + (-ay).max(0.0)) * u[idx + nx]; }
                tmp[idx] = s / d;
            }
        }
        std::mem::swap(&mut u, &mut tmp);
    }
    (u, 500)
}
'''
    gold_rs = r'''pub fn solve_adv_diff(nx: usize, ny: usize, eps: f64, bx: f64, by: f64, rhs: &[f64]) -> (Vec<f64>, usize) {
    let n = nx * ny;
    let h = 1.0 / ((nx + 1) as f64);
    let diff = eps / (h * h);
    let ax = bx / h;
    let ay = by / h;
    let cw = -(diff + ax.max(0.0));
    let ce = -(diff + (-ax).max(0.0));
    let cs = -(diff + ay.max(0.0));
    let cn = -(diff + (-ay).max(0.0));
    let diag = 4.0 * diff + ax.abs() + ay.abs();

    let mut rp = vec![0usize; n + 1];
    let mut ci = Vec::with_capacity(5 * n);
    let mut val = Vec::with_capacity(5 * n);
    for j in 0..ny {
        for i in 0..nx {
            let r = j * nx + i;
            rp[r] = ci.len();
            if j > 0 { ci.push(r - nx); val.push(cs); }
            if i > 0 { ci.push(r - 1); val.push(cw); }
            ci.push(r); val.push(diag);
            if i + 1 < nx { ci.push(r + 1); val.push(ce); }
            if j + 1 < ny { ci.push(r + nx); val.push(cn); }
        }
    }
    rp[n] = ci.len();

    let matvec = |x: &[f64], y: &mut [f64]| {
        for i in 0..n {
            let mut s = 0.0;
            for k in rp[i]..rp[i + 1] { s += val[k] * x[ci[k]]; }
            y[i] = s;
        }
    };
    let apply_pre = |r: &[f64], z: &mut [f64]| {
        for i in 0..n {
            let mut s = r[i];
            for k in rp[i]..rp[i + 1] {
                let c = ci[k];
                if c < i { s -= val[k] * z[c]; }
            }
            z[i] = s / diag;
        }
        for i in 0..n { z[i] *= diag; }
        for i in (0..n).rev() {
            let mut s = z[i];
            for k in rp[i]..rp[i + 1] {
                let c = ci[k];
                if c > i { s -= val[k] * z[c]; }
            }
            z[i] = s / diag;
        }
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };

    let mut u = vec![0.0; n];
    let mut r = rhs.to_vec();
    let rhat = r.clone();
    let mut p = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    let bnorm = dot(rhs, rhs).sqrt().max(1e-30);

    let mut rho_prev = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut iters = 0usize;
    for it in 1..=400 {
        iters = it;
        let rho = dot(&rhat, &r);
        if rho.abs() < 1e-30 { break; }
        let beta = (rho / rho_prev) * (alpha / omega);
        for i in 0..n { p[i] = r[i] + beta * (p[i] - omega * v[i]); }
        apply_pre(&p, &mut y);
        matvec(&y, &mut v);
        alpha = rho / dot(&rhat, &v);
        for i in 0..n { s[i] = r[i] - alpha * v[i]; }
        if dot(&s, &s).sqrt() / bnorm <= 1e-11 {
            for i in 0..n { u[i] += alpha * y[i]; }
            break;
        }
        apply_pre(&s, &mut z);
        matvec(&z, &mut t);
        let tt = dot(&t, &t);
        omega = if tt > 1e-30 { dot(&t, &s) / tt } else { 0.0 };
        for i in 0..n {
            u[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        if dot(&r, &r).sqrt() / bnorm <= 1e-11 { break; }
        rho_prev = rho;
    }
    (u, iters)
}
'''
    driver_rs = r'''mod solver;
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let cid: i32 = s.split(':').nth(1).and_then(|t| t.trim().trim_end_matches('}').parse().ok()).unwrap_or(1);
    let (nx, ny, eps, bx, by) = match cid {
        2 => (24usize, 24usize, 0.04, -3.5, 2.2),
        3 => (26usize, 26usize, 0.02, 5.0, -4.0),
        4 => (28usize, 28usize, 0.015, 6.0, 4.5),
        _ => (22usize, 22usize, 0.05, 3.0, 2.0),
    };
    let n = nx * ny;
    let h = 1.0 / ((nx + 1) as f64);
    let diff = eps / (h * h);
    let ax = bx / h;
    let ay = by / h;
    let cw = -(diff + ax.max(0.0));
    let ce = -(diff + (-ax).max(0.0));
    let cs = -(diff + ay.max(0.0));
    let cn = -(diff + (-ay).max(0.0));
    let diag = 4.0 * diff + ax.abs() + ay.abs();
    let pi = std::f64::consts::PI;

    let mut u_true = vec![0.0; n];
    for j in 0..ny {
        let y = ((j + 1) as f64) * h;
        for i in 0..nx {
            let x = ((i + 1) as f64) * h;
            u_true[j * nx + i] = (pi * x).sin() * (pi * y).sin() * (1.0 + 0.4 * x - 0.3 * y);
        }
    }
    let mut rhs = vec![0.0; n];
    let mut b2 = 0.0;
    for j in 0..ny {
        for i in 0..nx {
            let idx = j * nx + i;
            let mut v = diag * u_true[idx];
            if i > 0 { v += cw * u_true[idx - 1]; }
            if i + 1 < nx { v += ce * u_true[idx + 1]; }
            if j > 0 { v += cs * u_true[idx - nx]; }
            if j + 1 < ny { v += cn * u_true[idx + nx]; }
            rhs[idx] = v;
            b2 += v * v;
        }
    }
    let (u, iters) = solver::solve_adv_diff(nx, ny, eps, bx, by, &rhs);
    let mut r2 = 0.0;
    let mut me = 0.0f64;
    for j in 0..ny {
        for i in 0..nx {
            let idx = j * nx + i;
            let mut v = diag * u[idx];
            if i > 0 { v += cw * u[idx - 1]; }
            if i + 1 < nx { v += ce * u[idx + 1]; }
            if j > 0 { v += cs * u[idx - nx]; }
            if j + 1 < ny { v += cn * u[idx + nx]; }
            let d = v - rhs[idx];
            r2 += d * d;
            me = me.max((u[idx] - u_true[idx]).abs());
        }
    }
    let rel = r2.sqrt() / b2.sqrt();
    let ok = rel <= 1e-10 && me <= 1e-9;
    println!("{{\"rel_residual\":{:.15e},\"max_abs_err\":{:.15e},\"iters\":{},\"accuracy_passed\":{}}}",
             rel, me, iters, if ok { "true" } else { "false" });
}
'''
    return {
        "idx": 3, "split": "train", "lang": "rust", "slug": "FEniCS/dolfinx", "lic": "LGPL-3.0",
        "exts": (".cpp", ".h", ".py"), "prefs": ("cpp/dolfinx/fem/", "cpp/dolfinx/la/"),
        "subtrack": "coupled_dolfinx_advdiff_nonsym_rs", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 500,
        "starter": {"solver.rs": starter_rs},
        "gold": {"solver.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.rs` (grounded in `FEniCS/dolfinx` under `src://upstream/`) to assemble and solve "
            "the nonsymmetric 2D upwind advection-diffusion system `-eps * laplacian(u) + (bx, by) . grad(u) = rhs` "
            "on an `nx x ny` uniform interior grid (`h = 1/(nx+1)`) with homogeneous Dirichlet boundary conditions. "
            "Reach relative residual `<= 1e-10` and pointwise error `<= 1e-9` in minimal iterations."
        ),
        "think_design": "Assemble the nonsymmetric upwind sparse matrix and solve it with a preconditioned stabilized Krylov method.",
        "summary": "Implemented nonsymmetric upwind sparse assembly and iterative solver in `solver.rs`.",
    }


# =============================================================================
# 13D-04 (train, Python, LGPL-2.1): su2code/SU2
# Coupled 1D Nonlinear Elliptic BVP & Distributed Source-Control Optimization
# =============================================================================
def _spec_13d_04_su2_py() -> dict[str, Any]:
    starter_py = r'''import math

def solve_control_opt(n: int, alpha: float, beta_nl: float, y_target: list[float]) -> tuple[list[float], list[float], int]:
    """Minimize J(u) = 0.5 * sum_i (y_i(u) - y_target_i)^2 * h + 0.5 * alpha * sum_i u_i^2 * h
    subject to discrete BVP: (-D2 y)_i + beta_nl * y_i^3 = u_i, y(0)=y(1)=0.
    """
    u = [0.0] * n
    y = [0.0] * n
    return u, y, 400
'''
    gold_py = r'''import math

def _solve_tridiag(a: list[float], b: list[float], c: list[float], d: list[float]) -> list[float]:
    n = len(d)
    cp = [0.0] * n
    dp = [0.0] * n
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = 1.0 / (b[i] - a[i] * cp[i - 1])
        cp[i] = c[i] * m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) * m
    x = [0.0] * n
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x

def _forward_state(u: list[float], beta_nl: float) -> list[float]:
    n = len(u)
    h = 1.0 / (n + 1)
    invh2 = 1.0 / (h * h)
    y = [0.0] * n
    a = [-invh2] * n
    c = [-invh2] * n
    for _ in range(25):
        r = [0.0] * n
        b = [0.0] * n
        max_r = 0.0
        for i in range(n):
            ym = y[i - 1] if i > 0 else 0.0
            yp = y[i + 1] if i + 1 < n else 0.0
            ri = (2.0 * y[i] - ym - yp) * invh2 + beta_nl * (y[i] ** 3) - u[i]
            r[i] = -ri
            b[i] = 2.0 * invh2 + 3.0 * beta_nl * (y[i] ** 2)
            if abs(ri) > max_r:
                max_r = abs(ri)
        if max_r <= 1e-13:
            break
        dy = _solve_tridiag(a, b, c, r)
        for i in range(n):
            y[i] += dy[i]
    return y

def _adjoint_grad(u: list[float], y: list[float], y_target: list[float], alpha: float, beta_nl: float) -> tuple[float, list[float]]:
    n = len(u)
    h = 1.0 / (n + 1)
    invh2 = 1.0 / (h * h)
    a = [-invh2] * n
    c = [-invh2] * n
    b = [2.0 * invh2 + 3.0 * beta_nl * (y[i] ** 2) for i in range(n)]
    rhs = [h * (y[i] - y_target[i]) for i in range(n)]
    lam = _solve_tridiag(a, b, c, rhs)
    grad = [h * alpha * u[i] + lam[i] for i in range(n)]
    obj = 0.5 * h * sum((y[i] - y_target[i]) ** 2 + alpha * (u[i] ** 2) for i in range(n))
    return obj, grad

def solve_control_opt(n: int, alpha: float, beta_nl: float, y_target: list[float]) -> tuple[list[float], list[float], int]:
    u = [0.0] * n
    y = _forward_state(u, beta_nl)
    obj, g = _adjoint_grad(u, y, y_target, alpha, beta_nl)
    s_hist: list[list[float]] = []
    y_hist: list[list[float]] = []
    m_mem = 8
    iters = 0
    for it in range(1, 120):
        iters = it
        gnorm = math.sqrt(sum(v * v for v in g))
        if gnorm <= 1e-11:
            break
        # Two-loop quasi-Newton search direction
        q = list(g)
        rhos = []
        alphas = []
        for sk, yk in zip(reversed(s_hist), reversed(y_hist)):
            sy = sum(a * b for a, b in zip(sk, yk))
            rho = 1.0 / sy
            rhos.append(rho)
            al = rho * sum(a * b for a, b in zip(sk, q))
            alphas.append(al)
            q = [qi - al * yki for qi, yki in zip(q, yk)]
        if s_hist:
            sy = sum(a * b for a, b in zip(s_hist[-1], y_hist[-1]))
            yy = sum(b * b for b in y_hist[-1])
            gamma = sy / max(yy, 1e-30)
            r = [gamma * qi for qi in q]
        else:
            r = [qi / max(alpha / (n + 1), 1e-3) for qi in q]
        for (sk, yk), rho, al in zip(zip(s_hist, y_hist), reversed(rhos), reversed(alphas)):
            bt = rho * sum(a * b for a, b in zip(yk, r))
            r = [ri + sk[i] * (al - bt) for i, ri in enumerate(r)]
        d = [-ri for ri in r]
        gd = sum(gi * di for gi, di in zip(g, d))
        if gd >= 0.0:
            d = [-gi for gi in g]
            gd = -gnorm * gnorm
        step = 1.0
        while step > 1e-12:
            u_new = [u[i] + step * d[i] for i in range(n)]
            y_new = _forward_state(u_new, beta_nl)
            obj_new, g_new = _adjoint_grad(u_new, y_new, y_target, alpha, beta_nl)
            if obj_new <= obj + 1e-4 * step * gd:
                break
            step *= 0.5
        sk = [u_new[i] - u[i] for i in range(n)]
        yk = [g_new[i] - g[i] for i in range(n)]
        if sum(a * b for a, b in zip(sk, yk)) > 1e-24:
            s_hist.append(sk); y_hist.append(yk)
            if len(s_hist) > m_mem:
                s_hist.pop(0); y_hist.pop(0)
        u, y, obj, g = u_new, y_new, obj_new, g_new
    return u, y, iters
'''
    driver_py = r'''import json, math, sys
from control_opt import solve_control_opt

def solve_tridiag(a, b, c, d):
    n = len(d)
    cp, dp = [0.0]*n, [0.0]*n
    cp[0] = c[0]/b[0]; dp[0] = d[0]/b[0]
    for i in range(1, n):
        m = 1.0/(b[i] - a[i]*cp[i-1])
        cp[i] = c[i]*m if i < n-1 else 0.0
        dp[i] = (d[i] - a[i]*dp[i-1])*m
    x = [0.0]*n; x[n-1] = dp[n-1]
    for i in range(n-2, -1, -1): x[i] = dp[i] - cp[i]*x[i+1]
    return x

cfg = json.loads(sys.stdin.read() or '{"cid":1}')
cid = int(cfg.get("cid", 1))
if cid == 1: n, alpha, beta_nl = 40, 1e-2, 2.0
elif cid == 2: n, alpha, beta_nl = 48, 5e-3, 4.0
elif cid == 3: n, alpha, beta_nl = 56, 2e-3, 6.0
else: n, alpha, beta_nl = 64, 1e-3, 8.0

h = 1.0 / (n + 1)
invh2 = 1.0 / (h * h)
y_target = [math.sin(math.pi * (i + 1) * h) + 0.35 * math.sin(3.0 * math.pi * (i + 1) * h) for i in range(n)]
u, y, iters = solve_control_opt(n, alpha, beta_nl, y_target)

# Verify forward PDE residual
pde_res = 0.0
for i in range(n):
    ym = y[i - 1] if i > 0 else 0.0
    yp = y[i + 1] if i + 1 < n else 0.0
    ri = (2.0 * y[i] - ym - yp) * invh2 + beta_nl * (y[i] ** 3) - u[i]
    pde_res = max(pde_res, abs(ri))

# Verify KKT optimality residual via exact discrete adjoint
a = [-invh2]*n; c = [-invh2]*n
b = [2.0*invh2 + 3.0*beta_nl*(y[i]**2) for i in range(n)]
lam = solve_tridiag(a, b, c, [h*(y[i] - y_target[i]) for i in range(n)])
grad = [h * alpha * u[i] + lam[i] for i in range(n)]
kkt_err = math.sqrt(sum(g * g for g in grad))
err = max(pde_res, kkt_err)
ok = (pde_res <= 1e-10 and kkt_err <= 1e-10)
print(json.dumps({"rel_residual": err, "max_abs_err": err, "iters": int(iters), "accuracy_passed": ok}))
'''
    return {
        "idx": 4, "split": "train", "lang": "python", "slug": "su2code/SU2", "lic": "LGPL-2.1",
        "exts": (".cpp", ".hpp", ".py"), "prefs": ("SU2_CFD/src/solvers/", "SU2_PY/"),
        "subtrack": "coupled_su2_nonlinear_bvp_control_py", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 400,
        "starter": {"control_opt.py": starter_py},
        "gold": {"control_opt.py": gold_py},
        "locked_driver": {"driver.py": driver_py},
        "driver_contract": contract_py("driver.py"),
        "target_contract": contract_py("driver.py"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://control_opt.py` (grounded in `su2code/SU2` under `src://upstream/`) to solve the "
            "coupled 1D nonlinear elliptic optimal-control problem minimizing "
            "`J(u) = 0.5 * h * sum((y_i - y_target_i)^2 + alpha * u_i^2)` subject to the discrete boundary-value "
            "equation `(2*y_i - y_{i-1} - y_{i+1})/h^2 + beta_nl * y_i^3 = u_i` with `y_0 = y_{n+1} = 0` and `h = 1/(n+1)`. "
            "Satisfy both the nonlinear state residual `<= 1e-10` and first-order optimality gradient norm `<= 1e-10` "
            "with minimal outer iterations."
        ),
        "think_design": "Couple exact nonlinear state solves with discrete sensitivity evaluation and curvature-aware outer updates.",
        "summary": "Implemented coupled forward/sensitivity optimization in `control_opt.py`.",
    }


# =============================================================================
# 13D-05 (train, Go, GPL-2.0): lammps/lammps
# Coupled 2D Anharmonic Elastic Lattice Energy-Minimization Equilibrium
# =============================================================================
def _spec_13d_05_lammps_go() -> dict[str, Any]:
    starter_go = r'''package main

func relaxLattice(nx, ny int, k2, k4 float64, fext []float64) ([]float64, int) {
	n := nx * ny
	u := make([]float64, n)
	for it := 0; it < 20; it++ {
		for i := 0; i < n; i++ {
			u[i] += 1e-3 * fext[i]
		}
	}
	return u, 400
}
'''
    gold_go = r'''package main

import "math"

func relaxLattice(nx, ny int, k2, k4 float64, fext []float64) ([]float64, int) {
	n := nx * ny
	u := make([]float64, n)
	g := make([]float64, n)
	// Evaluate gradient of E(u) = sum_edges (0.5*k2*d^2 + 0.25*k4*d^4) - sum_i fext_i * u_i
	// with clamped boundary u = 0 outside [0..nx-1] x [0..ny-1].
	evalGrad := func(x, out []float64) {
		for i := 0; i < n; i++ {
			out[i] = -fext[i]
		}
		for j := 0; j < ny; j++ {
			for i := 0; i < nx; i++ {
				idx := j*nx + i
				ui := x[idx]
				nbrs := [4]float64{0, 0, 0, 0}
				if i > 0 { nbrs[0] = x[idx-1] }
				if i+1 < nx { nbrs[1] = x[idx+1] }
				if j > 0 { nbrs[2] = x[idx-nx] }
				if j+1 < ny { nbrs[3] = x[idx+nx] }
				for _, nb := range nbrs {
					d := ui - nb
					out[idx] += k2*d + k4*d*d*d
				}
			}
		}
	}
	evalEnergy := func(x []float64) float64 {
		e := 0.0
		for j := 0; j < ny; j++ {
			for i := 0; i < nx; i++ {
				idx := j*nx + i
				ui := x[idx]
				e -= fext[idx] * ui
				// Left/top boundary edges + internal right/down edges (count each bond once)
				if i == 0 {
					e += 0.5*k2*ui*ui + 0.25*k4*ui*ui*ui*ui
				}
				if j == 0 {
					e += 0.5*k2*ui*ui + 0.25*k4*ui*ui*ui*ui
				}
				ur := 0.0
				if i+1 < nx { ur = x[idx+1] }
				dr := ui - ur
				e += 0.5*k2*dr*dr + 0.25*k4*dr*dr*dr*dr
				ud := 0.0
				if j+1 < ny { ud = x[idx+nx] }
				dd := ui - ud
				e += 0.5*k2*dd*dd + 0.25*k4*dd*dd*dd*dd
			}
		}
		return e
	}

	// Sparse Hessian-vector + SSOR-preconditioned linear solve inside damped Newton
	rp := make([]int, n+1)
	ci := make([]int, 0, 5*n)
	val := make([]float64, 0, 5*n)
	diag := make([]float64, n)

	solveH := func(x, rhs []float64) []float64 {
		ci = ci[:0]; val = val[:0]
		for j := 0; j < ny; j++ {
			for i := 0; i < nx; i++ {
				r := j*nx + i
				rp[r] = len(ci)
				ui := x[r]
				uw, ue, us, un := 0.0, 0.0, 0.0, 0.0
				if i > 0 { uw = x[r-1] }
				if i+1 < nx { ue = x[r+1] }
				if j > 0 { us = x[r-nx] }
				if j+1 < ny { un = x[r+nx] }
				kw := k2 + 3.0*k4*(ui-uw)*(ui-uw)
				ke := k2 + 3.0*k4*(ui-ue)*(ui-ue)
				ks := k2 + 3.0*k4*(ui-us)*(ui-us)
				kn := k2 + 3.0*k4*(ui-un)*(ui-un)
				d := kw + ke + ks + kn
				diag[r] = d
				if j > 0 { ci = append(ci, r-nx); val = append(val, -ks) }
				if i > 0 { ci = append(ci, r-1); val = append(val, -kw) }
				ci = append(ci, r); val = append(val, d)
				if i+1 < nx { ci = append(ci, r+1); val = append(val, -ke) }
				if j+1 < ny { ci = append(ci, r+nx); val = append(val, -kn) }
			}
		}
		rp[n] = len(ci)
		mv := func(vx, vy []float64) {
			for i := 0; i < n; i++ {
				s := 0.0
				for k := rp[i]; k < rp[i+1]; k++ { s += val[k] * vx[ci[k]] }
				vy[i] = s
			}
		}
		pre := func(rr, zz []float64) {
			const w = 1.35
			for i := 0; i < n; i++ {
				s := rr[i]
				for k := rp[i]; k < rp[i+1]; k++ {
					c := ci[k]
					if c < i { s -= w * val[k] * zz[c] }
				}
				zz[i] = s / diag[i]
			}
			for i := 0; i < n; i++ { zz[i] *= diag[i] }
			for i := n - 1; i >= 0; i-- {
				s := zz[i]
				for k := rp[i]; k < rp[i+1]; k++ {
					c := ci[k]
					if c > i { s -= w * val[k] * zz[c] }
				}
				zz[i] = s / diag[i]
			}
		}
		dot := func(a, b []float64) float64 {
			s := 0.0
			for i := 0; i < n; i++ { s += a[i] * b[i] }
			return s
		}
		sol := make([]float64, n)
		r := append([]float64(nil), rhs...)
		z := make([]float64, n)
		p := make([]float64, n)
		ap := make([]float64, n)
		bn := math.Sqrt(dot(rhs, rhs))
		if bn < 1e-30 { return sol }
		pre(r, z)
		copy(p, z)
		rz := dot(r, z)
		for it := 0; it < 200; it++ {
			mv(p, ap)
			al := rz / dot(p, ap)
			for i := 0; i < n; i++ {
				sol[i] += al * p[i]
				r[i] -= al * ap[i]
			}
			if math.Sqrt(dot(r, r))/bn <= 1e-12 { break }
			pre(r, z)
			rz2 := dot(r, z)
			bt := rz2 / rz
			for i := 0; i < n; i++ { p[i] = z[i] + bt*p[i] }
			rz = rz2
		}
		return sol
	}

	iters := 0
	gnew := make([]float64, n)
	for it := 1; it <= 50; it++ {
		iters = it
		evalGrad(u, g)
		gn := 0.0
		for i := 0; i < n; i++ { gn += g[i] * g[i] }
		gnorm := math.Sqrt(gn)
		if gnorm <= 1e-12 { break }
		negG := make([]float64, n)
		for i := 0; i < n; i++ { negG[i] = -g[i] }
		stepDir := solveH(u, negG)
		e0 := evalEnergy(u)
		gd := 0.0
		for i := 0; i < n; i++ { gd += g[i] * stepDir[i] }
		al := 1.0
		unew := make([]float64, n)
		for al > 1e-10 {
			for i := 0; i < n; i++ { unew[i] = u[i] + al*stepDir[i] }
			evalGrad(unew, gnew)
			gn2 := 0.0
			for i := 0; i < n; i++ { gn2 += gnew[i] * gnew[i] }
			if evalEnergy(unew) <= e0+1e-4*al*gd || math.Sqrt(gn2) < 0.9*gnorm { break }
			al *= 0.5
		}
		copy(u, unew)
	}
	return u, iters
}
'''
    driver_go = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var cfg struct{ Cid int `json:"cid"` }
	_ = json.Unmarshal(raw, &cfg)
	if cfg.Cid == 0 { cfg.Cid = 1 }
	nx, ny, k2, k4 := 16, 16, 1.0, 2.5
	if cfg.Cid == 2 { nx, ny, k2, k4 = 18, 18, 0.5, 6.0 }
	if cfg.Cid == 3 { nx, ny, k2, k4 = 20, 20, 0.25, 10.0 }
	if cfg.Cid == 4 { nx, ny, k2, k4 = 22, 20, 0.2, 15.0 }

	n := nx * ny
	fext := make([]float64, n)
	for j := 0; j < ny; j++ {
		y := float64(j+1) / float64(ny+1)
		for i := 0; i < nx; i++ {
			x := float64(i+1) / float64(nx+1)
			fext[j*nx+i] = 2.5*math.Sin(math.Pi*x)*math.Sin(math.Pi*y) + 0.8*math.Sin(2*math.Pi*x)
		}
	}
	u, iters := relaxLattice(nx, ny, k2, k4, fext)
	g2, f2, gmax := 0.0, 0.0, 0.0
	for j := 0; j < ny; j++ {
		for i := 0; i < nx; i++ {
			idx := j*nx + i
			ui := u[idx]
			gi := -fext[idx]
			nbrs := [4]float64{0, 0, 0, 0}
			if i > 0 { nbrs[0] = u[idx-1] }
			if i+1 < nx { nbrs[1] = u[idx+1] }
			if j > 0 { nbrs[2] = u[idx-nx] }
			if j+1 < ny { nbrs[3] = u[idx+nx] }
			for _, nb := range nbrs {
				d := ui - nb
				gi += k2*d + k4*d*d*d
			}
			g2 += gi * gi
			f2 += fext[idx] * fext[idx]
			if math.Abs(gi) > gmax { gmax = math.Abs(gi) }
		}
	}
	rel := math.Sqrt(g2) / math.Sqrt(f2)
	ok := rel <= 1e-10 && gmax <= 1e-10
	fmt.Printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%t}\n",
		rel, gmax, iters, ok)
}
'''
    return {
        "idx": 5, "split": "train", "lang": "go", "slug": "lammps/lammps", "lic": "GPL-2.0",
        "exts": (".cpp", ".h"), "prefs": ("src/min_cg.cpp", "src/min_fire.cpp", "src/"),
        "subtrack": "coupled_lammps_anharmonic_lattice_go", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 400,
        "starter": {"go.mod": "module lattice\n\ngo 1.21\n", "relax.go": starter_go},
        "gold": {"go.mod": "module lattice\n\ngo 1.21\n", "relax.go": gold_go},
        "locked_driver": {"go.mod": "module lattice\n\ngo 1.21\n", "main.go": driver_go},
        "driver_contract": contract_go("main.go"),
        "target_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://relax.go` (grounded in `lammps/lammps` under `src://upstream/`) to compute the minimum-energy "
            "equilibrium displacement field `u` of a clamped 2D anharmonic spring lattice (`u = 0` outside the `nx x ny` "
            "interior grid) with total potential energy `E(u) = sum_bonds (0.5*k2*d^2 + 0.25*k4*d^4) - sum_i fext_i * u_i` "
            "over nearest-neighbor horizontal and vertical bonds. Reduce the relative force residual and max force error "
            "to `<= 1e-10` in minimal outer iterations."
        ),
        "think_design": "Assemble the exact sparse second-derivative operator of the anharmonic lattice and solve damped equilibrium steps.",
        "summary": "Implemented coupled sparse-Hessian lattice relaxation in `relax.go`.",
    }


# =============================================================================
# 13D-06 (dev, C++, LGPL-3.0): precice/precice
# Partitioned Coupled Two-Subdomain Thermal-Interface Equilibrium
# =============================================================================
def _spec_13d_06_precice_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef PRECICE_COUPLED_H
#define PRECICE_COUPLED_H
#include <vector>
struct CoupledOut {
    std::vector<double> u_left;
    std::vector<double> u_right;
    std::vector<double> gamma;
    int iters;
};
CoupledOut solve_partitioned_thermal(int nx, int ny, double k_left, double k_right,
                                     const std::vector<double> &f_left,
                                     const std::vector<double> &f_right);
#endif
"""
    starter_cpp = r"""#include "precice_coupled.h"

CoupledOut solve_partitioned_thermal(int nx, int ny, double k_left, double k_right,
                                     const std::vector<double> &f_left,
                                     const std::vector<double> &f_right) {
    (void)k_left; (void)k_right; (void)f_left; (void)f_right;
    int n = nx * ny;
    return {std::vector<double>(n, 0.0), std::vector<double>(n, 0.0), std::vector<double>(ny, 0.0), 300};
}
"""
    gold_cpp = r"""#include "precice_coupled.h"
#include <cmath>

// Exact 2D subdomain Dirichlet solver for -k * laplacian(u) = f on nx x ny interior,
// with u = 0 on outer boundaries and u = gamma[j] on the shared interface.
// side=0: interface on right (i = nx), side=1: interface on left (i = -1).
static std::vector<double> solve_subdomain(int nx, int ny, double k, int side,
                                           const std::vector<double> &f,
                                           const std::vector<double> &gamma) {
    int n = nx * ny;
    double h = 1.0 / (nx + 1.0);
    double c = k / (h * h);
    double d = 4.0 * c;
    std::vector<double> rhs = f;
    for (int j = 0; j < ny; ++j) {
        if (side == 0) rhs[j * nx + (nx - 1)] += c * gamma[j];
        else           rhs[j * nx + 0]        += c * gamma[j];
    }
    auto matvec = [&](const std::vector<double> &x, std::vector<double> &y) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int idx = j * nx + i;
                double v = d * x[idx];
                if (i > 0) v -= c * x[idx - 1];
                if (i + 1 < nx) v -= c * x[idx + 1];
                if (j > 0) v -= c * x[idx - nx];
                if (j + 1 < ny) v -= c * x[idx + nx];
                y[idx] = v;
            }
        }
    };
    auto pre = [&](const std::vector<double> &r, std::vector<double> &z) {
        const double w = 1.35;
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int idx = j * nx + i;
                double s = r[idx];
                if (j > 0) s += w * c * z[idx - nx];
                if (i > 0) s += w * c * z[idx - 1];
                z[idx] = s / d;
            }
        }
        for (int idx = 0; idx < n; ++idx) z[idx] *= d;
        for (int j = ny - 1; j >= 0; --j) {
            for (int i = nx - 1; i >= 0; --i) {
                int idx = j * nx + i;
                double s = z[idx];
                if (j + 1 < ny) s += w * c * z[idx + nx];
                if (i + 1 < nx) s += w * c * z[idx + 1];
                z[idx] = s / d;
            }
        }
    };
    auto dot = [&](const std::vector<double> &a, const std::vector<double> &b) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    };
    std::vector<double> u(n, 0.0), r = rhs, z(n, 0.0), p(n, 0.0), ap(n, 0.0);
    double bn = std::sqrt(dot(rhs, rhs));
    if (bn < 1e-30) return u;
    pre(r, z);
    p = z;
    double rz = dot(r, z);
    for (int it = 0; it < 300; ++it) {
        matvec(p, ap);
        double al = rz / dot(p, ap);
        for (int i = 0; i < n; ++i) { u[i] += al * p[i]; r[i] -= al * ap[i]; }
        if (std::sqrt(dot(r, r)) / bn <= 1e-13) break;
        pre(r, z);
        double rz2 = dot(r, z);
        double bt = rz2 / rz;
        for (int i = 0; i < n; ++i) p[i] = z[i] + bt * p[i];
        rz = rz2;
    }
    return u;
}

CoupledOut solve_partitioned_thermal(int nx, int ny, double k_left, double k_right,
                                     const std::vector<double> &f_left,
                                     const std::vector<double> &f_right) {
    // Interface equation S * gamma = rhs_g (SPD Schur complement on interface of size ny):
    // Flux balance: k_left*(gamma_j - uL_{nx-1,j})/h + k_right*(gamma_j - uR_{0,j})/h +
    //               0.5*(k_left+k_right)*(2*gamma_j - gamma_{j-1} - gamma_{j+1})/h = 0
    // where uL(gamma) = uL0 + L_op(gamma), uR(gamma) = uR0 + R_op(gamma).
    double h = 1.0 / (nx + 1.0);
    std::vector<double> zero_g(ny, 0.0);
    std::vector<double> uL0 = solve_subdomain(nx, ny, k_left, 0, f_left, zero_g);
    std::vector<double> uR0 = solve_subdomain(nx, ny, k_right, 1, f_right, zero_g);
    std::vector<double> zero_f(nx * ny, 0.0);

    std::vector<double> rhs_g(ny, 0.0);
    for (int j = 0; j < ny; ++j) {
        rhs_g[j] = (k_left * uL0[j * nx + (nx - 1)] + k_right * uR0[j * nx + 0]) / h;
    }

    auto apply_S = [&](const std::vector<double> &g, std::vector<double> &out) {
        auto uL = solve_subdomain(nx, ny, k_left, 0, zero_f, g);
        auto uR = solve_subdomain(nx, ny, k_right, 1, zero_f, g);
        double km = 0.5 * (k_left + k_right);
        for (int j = 0; j < ny; ++j) {
            double gm = (j > 0) ? g[j - 1] : 0.0;
            double gp = (j + 1 < ny) ? g[j + 1] : 0.0;
            out[j] = (k_left * (g[j] - uL[j * nx + (nx - 1)])
                    + k_right * (g[j] - uR[j * nx + 0])
                    + km * (2.0 * g[j] - gm - gp)) / h;
        }
    };
    auto dot = [&](const std::vector<double> &a, const std::vector<double> &b) {
        double s = 0.0;
        for (int i = 0; i < ny; ++i) s += a[i] * b[i];
        return s;
    };

    std::vector<double> g(ny, 0.0), r = rhs_g, p = rhs_g, ap(ny, 0.0);
    double bn = std::sqrt(dot(rhs_g, rhs_g));
    if (bn < 1e-30) bn = 1.0;
    double rr = dot(r, r);
    int it = 0;
    for (it = 1; it <= ny + 5; ++it) {
        apply_S(p, ap);
        double al = rr / dot(p, ap);
        for (int j = 0; j < ny; ++j) { g[j] += al * p[j]; r[j] -= al * ap[j]; }
        if (std::sqrt(dot(r, r)) / bn <= 1e-12) break;
        double rr2 = dot(r, r);
        double bt = rr2 / rr;
        for (int j = 0; j < ny; ++j) p[j] = r[j] + bt * p[j];
        rr = rr2;
    }
    auto uL = solve_subdomain(nx, ny, k_left, 0, f_left, g);
    auto uR = solve_subdomain(nx, ny, k_right, 1, f_right, g);
    return {uL, uR, g, it};
}
"""
    driver_cpp = r"""#include "precice_coupled.h"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    int nx = 14, ny = 14;
    double kL = 1.0, kR = 12.0;
    if (cid == 2) { nx = 16; ny = 16; kL = 25.0; kR = 1.0; }
    else if (cid == 3) { nx = 16; ny = 18; kL = 1.0; kR = 50.0; }
    else if (cid == 4) { nx = 18; ny = 18; kL = 80.0; kR = 1.5; }

    int n = nx * ny;
    double h = 1.0 / (nx + 1.0);
    const double PI = 3.14159265358979323846;
    std::vector<double> fL(n), fR(n);
    for (int j = 0; j < ny; ++j) {
        double y = (j + 1) * h;
        for (int i = 0; i < nx; ++i) {
            double x = (i + 1) * h;
            fL[j * nx + i] = 10.0 * std::sin(PI * x) * std::sin(PI * y) + 2.0 * y;
            fR[j * nx + i] = 4.0 * std::cos(0.5 * PI * x) * std::sin(2.0 * PI * y);
        }
    }
    auto out = solve_partitioned_thermal(nx, ny, kL, kR, fL, fR);
    // Verify interior residuals on both subdomains AND interface flux balance
    double cL = kL / (h * h), cR = kR / (h * h);
    double rL2 = 0.0, bL2 = 0.0, rR2 = 0.0, bR2 = 0.0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            int idx = j * nx + i;
            double vL = 4.0 * cL * out.u_left[idx];
            if (i > 0) vL -= cL * out.u_left[idx - 1];
            if (i + 1 < nx) vL -= cL * out.u_left[idx + 1]; else vL -= cL * out.gamma[j];
            if (j > 0) vL -= cL * out.u_left[idx - nx];
            if (j + 1 < ny) vL -= cL * out.u_left[idx + nx];
            double dL = vL - fL[idx];
            rL2 += dL * dL; bL2 += fL[idx] * fL[idx];

            double vR = 4.0 * cR * out.u_right[idx];
            if (i > 0) vR -= cR * out.u_right[idx - 1]; else vR -= cR * out.gamma[j];
            if (i + 1 < nx) vR -= cR * out.u_right[idx + 1];
            if (j > 0) vR -= cR * out.u_right[idx - nx];
            if (j + 1 < ny) vR -= cR * out.u_right[idx + nx];
            double dR = vR - fR[idx];
            rR2 += dR * dR; bR2 += fR[idx] * fR[idx];
        }
    }
    double km = 0.5 * (kL + kR);
    double fg2 = 0.0, bg2 = 0.0;
    for (int j = 0; j < ny; ++j) {
        double gm = (j > 0) ? out.gamma[j - 1] : 0.0;
        double gp = (j + 1 < ny) ? out.gamma[j + 1] : 0.0;
        double flx = (kL * (out.gamma[j] - out.u_left[j * nx + (nx - 1)])
                    + kR * (out.gamma[j] - out.u_right[j * nx + 0])
                    + km * (2.0 * out.gamma[j] - gm - gp)) / h;
        fg2 += flx * flx;
        double ref = (kL * std::fabs(out.u_left[j * nx + (nx - 1)]) + kR * std::fabs(out.u_right[j * nx + 0])) / h + 1e-12;
        bg2 += ref * ref;
    }
    double eL = std::sqrt(rL2) / std::sqrt(bL2);
    double eR = std::sqrt(rR2) / std::sqrt(bR2);
    double eG = std::sqrt(fg2) / std::sqrt(bg2);
    double err = std::fmax(eG, std::fmax(eL, eR));
    bool ok = (err <= 1e-10);
    std::printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
                err, err, out.iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 6, "split": "dev", "lang": "cpp", "slug": "precice/precice", "lic": "LGPL-3.0",
        "exts": (".cpp", ".hpp"), "prefs": ("src/acceleration/", "src/cplscheme/"),
        "subtrack": "coupled_precice_partitioned_thermal_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 300,
        "starter": {"precice_coupled.h": hdr, "precice_coupled.cpp": starter_cpp},
        "gold": {"precice_coupled.h": hdr, "precice_coupled.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "precice_coupled.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["precice_coupled.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["precice_coupled.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://precice_coupled.cpp` (grounded in `precice/precice` under `src://upstream/`) to solve the "
            "partitioned two-subdomain 2D steady thermal coupling problem (`-k_left * laplacian(u_left) = f_left`, "
            "`-k_right * laplacian(u_right) = f_right`, each `nx x ny` with `h = 1/(nx+1)`, zero outer boundary) coupled "
            "across the shared vertical interface `gamma[0..ny-1]` satisfying interface flux balance "
            "`k_left*(gamma_j - u_left_{nx-1,j})/h + k_right*(gamma_j - u_right_{0,j})/h + 0.5*(k_left+k_right)*(2*gamma_j - gamma_{j-1} - gamma_{j+1})/h = 0`. "
            "Achieve subdomain and interface relative residuals `<= 1e-10` with minimal coupling iterations. Keep `dst://precice_coupled.h` intact."
        ),
        "think_design": "Eliminate the interior subdomain fields onto the interface operator and solve the symmetric positive-definite interface problem directly.",
        "summary": "Implemented partitioned two-subdomain interface coupling solver in `precice_coupled.cpp`.",
    }


# =============================================================================
# 13D-07 (dev, C, LGPL-2.1): stevengj/nlopt
# Coupled Discrete-PDE-Constrained Nonlinear Optimization
# =============================================================================
def _spec_13d_07_nlopt_c() -> dict[str, Any]:
    hdr = r"""#ifndef NLOPT_PDE_H
#define NLOPT_PDE_H
int solve_pde_nlopt(int n, double alpha, double gamma_reg, const double *y_des,
                    double *u_out, double *y_out, int *iters_out);
#endif
"""
    starter_c = r"""#include "nlopt_pde.h"

int solve_pde_nlopt(int n, double alpha, double gamma_reg, const double *y_des,
                    double *u_out, double *y_out, int *iters_out) {
    (void)alpha; (void)gamma_reg; (void)y_des;
    for (int i = 0; i < n; ++i) { u_out[i] = 0.0; y_out[i] = 0.0; }
    *iters_out = 400;
    return 0;
}
"""
    gold_c = r"""#include "nlopt_pde.h"
#include <math.h>
#include <stdlib.h>

/* Coupled system:
 *   State:  A y = u,  where (A y)_i = (2 y_i - y_{i-1} - y_{i+1})/h^2 + y_i, h = 1/(n+1)
 *   Objective: J(u) = 0.5*h*sum((y_i - y_des_i)^2) + 0.5*h*alpha*sum(u_i^2) + 0.25*h*gamma_reg*sum(u_i^4)
 *   Optimality: grad_u J = h*alpha*u + h*gamma_reg*u^3 + p = 0, where A p = h*(y - y_des).
 */
static void solve_A(int n, const double *rhs, double *x) {
    double h = 1.0 / (n + 1.0);
    double invh2 = 1.0 / (h * h);
    double d = 2.0 * invh2 + 1.0;
    double o = -invh2;
    double *cp = (double *)malloc((size_t)n * sizeof(double));
    double *dp = (double *)malloc((size_t)n * sizeof(double));
    cp[0] = o / d;
    dp[0] = rhs[0] / d;
    for (int i = 1; i < n; ++i) {
        double m = 1.0 / (d - o * cp[i - 1]);
        cp[i] = (i + 1 < n) ? o * m : 0.0;
        dp[i] = (rhs[i] - o * dp[i - 1]) * m;
    }
    x[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; --i) x[i] = dp[i] - cp[i] * x[i + 1];
    free(cp); free(dp);
}

static double eval_obj_grad(int n, double alpha, double gamma_reg, const double *y_des,
                            const double *u, double *y, double *p, double *g) {
    double h = 1.0 / (n + 1.0);
    solve_A(n, u, y);
    double *rhs = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) rhs[i] = h * (y[i] - y_des[i]);
    solve_A(n, rhs, p);
    free(rhs);
    double obj = 0.0;
    for (int i = 0; i < n; ++i) {
        double dy = y[i] - y_des[i];
        double ui = u[i];
        obj += 0.5 * h * dy * dy + 0.5 * h * alpha * ui * ui + 0.25 * h * gamma_reg * ui * ui * ui * ui;
        g[i] = h * (alpha * ui + gamma_reg * ui * ui * ui) + p[i];
    }
    return obj;
}

static void apply_hess(int n, double alpha, double gamma_reg, const double *u,
                       const double *v, double *hv, double *tmp) {
    double h = 1.0 / (n + 1.0);
    solve_A(n, v, tmp);
    for (int i = 0; i < n; ++i) tmp[i] *= h;
    solve_A(n, tmp, hv);
    for (int i = 0; i < n; ++i) {
        hv[i] += h * (alpha + 3.0 * gamma_reg * u[i] * u[i]) * v[i];
    }
}

int solve_pde_nlopt(int n, double alpha, double gamma_reg, const double *y_des,
                    double *u_out, double *y_out, int *iters_out) {
    double h = 1.0 / (n + 1.0);
    double *p = (double *)malloc((size_t)n * sizeof(double));
    double *g = (double *)malloc((size_t)n * sizeof(double));
    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *r = (double *)malloc((size_t)n * sizeof(double));
    double *z = (double *)malloc((size_t)n * sizeof(double));
    double *q = (double *)malloc((size_t)n * sizeof(double));
    double *hq = (double *)malloc((size_t)n * sizeof(double));
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    double *unew = (double *)malloc((size_t)n * sizeof(double));
    double *ynew = (double *)malloc((size_t)n * sizeof(double));
    double *pnew = (double *)malloc((size_t)n * sizeof(double));
    double *gnew = (double *)malloc((size_t)n * sizeof(double));

    for (int i = 0; i < n; ++i) u_out[i] = 0.0;
    double obj = eval_obj_grad(n, alpha, gamma_reg, y_des, u_out, y_out, p, g);
    int it = 0;
    for (it = 1; it <= 50; ++it) {
        double g2 = 0.0;
        for (int i = 0; i < n; ++i) g2 += g[i] * g[i];
        if (sqrt(g2) <= 1e-12) break;
        /* Solve H d = -g with diagonally scaled inner Krylov */
        for (int i = 0; i < n; ++i) { d[i] = 0.0; r[i] = -g[i]; }
        double rz = 0.0;
        for (int i = 0; i < n; ++i) {
            double diag = h * (alpha + 3.0 * gamma_reg * u_out[i] * u_out[i]);
            z[i] = r[i] / diag;
            q[i] = z[i];
            rz += r[i] * z[i];
        }
        double bn = sqrt(g2);
        for (int k = 0; k < n + 4; ++k) {
            apply_hess(n, alpha, gamma_reg, u_out, q, hq, tmp);
            double qhq = 0.0;
            for (int i = 0; i < n; ++i) qhq += q[i] * hq[i];
            double al = rz / qhq;
            double r2 = 0.0;
            for (int i = 0; i < n; ++i) {
                d[i] += al * q[i];
                r[i] -= al * hq[i];
                r2 += r[i] * r[i];
            }
            if (sqrt(r2) / bn <= 1e-12) break;
            double rz2 = 0.0;
            for (int i = 0; i < n; ++i) {
                double diag = h * (alpha + 3.0 * gamma_reg * u_out[i] * u_out[i]);
                z[i] = r[i] / diag;
                rz2 += r[i] * z[i];
            }
            double bt = rz2 / rz;
            for (int i = 0; i < n; ++i) q[i] = z[i] + bt * q[i];
            rz = rz2;
        }
        double gd = 0.0;
        for (int i = 0; i < n; ++i) gd += g[i] * d[i];
        double step = 1.0;
        double obj2 = obj;
        while (step > 1e-10) {
            for (int i = 0; i < n; ++i) unew[i] = u_out[i] + step * d[i];
            obj2 = eval_obj_grad(n, alpha, gamma_reg, y_des, unew, ynew, pnew, gnew);
            if (obj2 <= obj + 1e-4 * step * gd) break;
            step *= 0.5;
        }
        obj = obj2;
        for (int i = 0; i < n; ++i) {
            u_out[i] = unew[i]; y_out[i] = ynew[i]; p[i] = pnew[i]; g[i] = gnew[i];
        }
    }
    *iters_out = it;
    free(p); free(g); free(d); free(r); free(z); free(q); free(hq);
    free(tmp); free(unew); free(ynew); free(pnew); free(gnew);
    return 0;
}
"""
    driver_c = r"""#include "nlopt_pde.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void solve_A_ref(int n, const double *rhs, double *x) {
    double h = 1.0 / (n + 1.0);
    double invh2 = 1.0 / (h * h);
    double d = 2.0 * invh2 + 1.0, o = -invh2;
    double *cp = (double *)malloc((size_t)n * sizeof(double));
    double *dp = (double *)malloc((size_t)n * sizeof(double));
    cp[0] = o / d; dp[0] = rhs[0] / d;
    for (int i = 1; i < n; ++i) {
        double m = 1.0 / (d - o * cp[i - 1]);
        cp[i] = (i + 1 < n) ? o * m : 0.0;
        dp[i] = (rhs[i] - o * dp[i - 1]) * m;
    }
    x[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; --i) x[i] = dp[i] - cp[i] * x[i + 1];
    free(cp); free(dp);
}

int main(void) {
    int cid = 1;
    if (scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    int n = 48; double alpha = 1e-2, gamma_reg = 5e-3;
    if (cid == 2) { n = 56; alpha = 4e-3; gamma_reg = 2e-2; }
    else if (cid == 3) { n = 64; alpha = 2e-3; gamma_reg = 5e-2; }
    else if (cid == 4) { n = 72; alpha = 1e-3; gamma_reg = 1e-1; }

    double h = 1.0 / (n + 1.0), invh2 = 1.0 / (h * h);
    const double PI = 3.14159265358979323846;
    double *y_des = (double *)malloc((size_t)n * sizeof(double));
    double *u = (double *)malloc((size_t)n * sizeof(double));
    double *y = (double *)malloc((size_t)n * sizeof(double));
    double *rhs = (double *)malloc((size_t)n * sizeof(double));
    double *p = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double x = (i + 1) * h;
        y_des[i] = sin(PI * x) + 0.5 * sin(2.0 * PI * x);
    }
    int iters = 0;
    solve_pde_nlopt(n, alpha, gamma_reg, y_des, u, y, &iters);

    double pde_err = 0.0;
    for (int i = 0; i < n; ++i) {
        double ym = (i > 0) ? y[i - 1] : 0.0;
        double yp = (i + 1 < n) ? y[i + 1] : 0.0;
        double r = (2.0 * y[i] - ym - yp) * invh2 + y[i] - u[i];
        if (fabs(r) > pde_err) pde_err = fabs(r);
        rhs[i] = h * (y[i] - y_des[i]);
    }
    solve_A_ref(n, rhs, p);
    double g2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double gi = h * (alpha * u[i] + gamma_reg * u[i] * u[i] * u[i]) + p[i];
        g2 += gi * gi;
    }
    double kkt = sqrt(g2);
    double err = fmax(pde_err, kkt);
    int ok = (pde_err <= 1e-10 && kkt <= 1e-10) ? 1 : 0;
    printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
           err, err, iters, ok ? "true" : "false");
    free(y_des); free(u); free(y); free(rhs); free(p);
    return 0;
}
"""
    return {
        "idx": 7, "split": "dev", "lang": "c", "slug": "stevengj/nlopt", "lic": "LGPL-2.1",
        "exts": (".c", ".h"), "prefs": ("src/algs/luksan/", "src/algs/slsqp/", "src/api/"),
        "subtrack": "coupled_nlopt_pde_quartic_opt_c", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 400,
        "starter": {"nlopt_pde.h": hdr, "nlopt_pde.c": starter_c},
        "gold": {"nlopt_pde.h": hdr, "nlopt_pde.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "nlopt_pde.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["nlopt_pde.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["nlopt_pde.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://nlopt_pde.c` (grounded in `stevengj/nlopt` under `src://upstream/`) to minimize "
            "`J(u) = 0.5*h*sum((y_i - y_des_i)^2) + 0.5*h*alpha*sum(u_i^2) + 0.25*h*gamma_reg*sum(u_i^4)` "
            "coupled to the 1D discrete boundary-value constraint `(2*y_i - y_{i-1} - y_{i+1})/h^2 + y_i = u_i` "
            "(`y_0 = y_{n+1} = 0`, `h = 1/(n+1)`). Satisfy state residual `<= 1e-10` and first-order optimality norm "
            "`<= 1e-10` in minimal outer iterations reported in `*iters_out`. Keep `dst://nlopt_pde.h` intact."
        ),
        "think_design": "Combine exact state and sensitivity solves with matrix-free second-order outer steps.",
        "summary": "Implemented coupled PDE-constrained nonlinear optimizer in `nlopt_pde.c`.",
    }


ALL_13D_SPECS = (
    _spec_13d_01_petsc_c,
    _spec_13d_02_hypre_cpp,
    _spec_13d_03_dolfinx_rs,
    _spec_13d_04_su2_py,
    _spec_13d_05_lammps_go,
    _spec_13d_06_precice_cpp,
    _spec_13d_07_nlopt_c,
)


def mine_track_13d(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 13D (7 unhinted coupled multi-stage NumericalOptLoopEnv tasks: 5 train / 2 dev, gold >= 1.35)."""
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 13D] Mining 7 Unhinted Coupled Multi-Stage Scientific/HPC Numerical Tasks (5 train / 2 dev, gold >= 1.35) ===", flush=True)
    for fn in ALL_13D_SPECS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with sparse_clone_oss_repo(
            slug,
            sp["lic"],
            exts=sp["exts"],
            preferred_prefixes=sp.get("prefs", ()),
            min_files=3,
            max_files=6,
            max_file_bytes=8_000,
            max_total_bytes=75_000,
            out_dir=out_dir,
            used_repos=used_repos,
            prefix="upstream/",
        ) as (src_files, prov):
            starter_full = {**sp["starter"], **sp["locked_driver"]}
            gold_full = {**sp["gold"], **sp["locked_driver"]}
            for k, v in starter_full.items():
                src_files[f"starter/{k}"] = v.encode("utf-8")

            tid = f"s13-w13-t13d-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{tid}_src")
            dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(starter_full, out_dir, f"{tid}_dst")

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
                "track": TRACK13D_NAME,
                "subtrack": sp["subtrack"],
                "operator": "numerical_opt",
                "engine_family": f"w13_coupled_numopt_{lang}",
                "env_type": "NumericalOptLoopEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(src_files),
                "dst_file_count": len(gold_full),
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

            read_files = [f"dst://{k}" for k in starter_full.keys()]
            changed_gold = {f"dst://{k}": v for k, v in gold_full.items() if starter_full.get(k) != v}
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=read_files,
                gold_files=changed_gold,
                think_inspect=f"Inspect dst:// workspace for {sp['subtrack']} and baseline metrics.",
                think_design=sp["think_design"],
                think_verify="Run public verification suite to confirm accuracy and rapid convergence.",
                summary=sp["summary"],
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=14)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            if gr["score"] < 1.35:
                raise RuntimeError(f"{tid}: gold score {gr['score']:.4f} < 1.35 required threshold!")

            (vloop_train if split == "train" else vloop_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            track_peak_rss()
            verif_log.append({
                "id": tid,
                "track": "13D-coupled-numopt",
                "subtrack": sp["subtrack"],
                "split": split,
                "env_type": "NumericalOptLoopEnv",
                "language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "file_count": len(src_files),
                "upstream_source_files": prov["upstream_source_files"],
                "temp_clone_mib": prov["temp_clone_mib"],
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
                "neg_score": round(nr["score"], 4),
            })
            print(
                f"  [13D {idx:02d}/07] {split:5s} {tid:44s} lic={prov['license']:12s} "
                f"GOLD=PASS({gr['score']:.3f}) NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return vloop_train, vloop_dev, verif_log
