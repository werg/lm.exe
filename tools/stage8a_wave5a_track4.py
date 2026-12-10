"""Track 4: Hardware-Aware Numerical Kernels, Mixed Precision & Einsum/Tensor Code-Gen (8 tasks: 6 train / 2 dev).

- 5 tasks (`4a`–`4e`) use `NumericalOptLoopEnv` (mixed precision, memory-bounded attention, blocked GEMM).
- 3 tasks (`4f`–`4h`) use `TransformRepoEnv` (Futamura F2/F3 einsum/tensor contraction compilers in Python/Go/Rust).
ZERO algorithmic hints in prompts.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5a_common import (
    TRACK4_NAME,
    build_numerical_record,
    build_transform_record,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    num_case,
)


# =============================================================================
# Task 25 (4a, train, C): icl-utk-edu/plasma — Mixed-Precision Dense Linear Solver
# =============================================================================

def _spec_4a_c_plasma() -> dict[str, Any]:
    header = """#ifndef DENSE_MP_H
#define DENSE_MP_H

int factor_lu_f32(int n, const double *A, float *LU, int *piv);
void solve_lu_f32(int n, const float *LU, const int *piv, const double *rhs, double *x);
int solve_dense_fast(int n, const double *A, const double *b, double *x);

#endif
"""
    starter_f32 = """#include "lin.h"

int factor_lu_f32(int n, const double *A, float *LU, int *piv) {
    (void)n; (void)A; (void)LU; (void)piv;
    return -1;
}

void solve_lu_f32(int n, const float *LU, const int *piv, const double *rhs, double *x) {
    (void)n; (void)LU; (void)piv; (void)rhs; (void)x;
}
"""
    starter_solve = """#include "lin.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int solve_dense_fast(int n, const double *A, const double *b, double *x) {
    // Naive unblocked fp64 Gaussian elimination baseline
    double *M = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *rhs = (double *)malloc((size_t)n * sizeof(double));
    memcpy(M, A, (size_t)n * (size_t)n * sizeof(double));
    memcpy(rhs, b, (size_t)n * sizeof(double));
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double mx = fabs(M[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = fabs(M[(size_t)i * n + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1e-15) { free(M); free(rhs); return -1; }
        if (piv != k) {
            for (int j = 0; j < n; ++j) {
                double t = M[(size_t)k * n + j];
                M[(size_t)k * n + j] = M[(size_t)piv * n + j];
                M[(size_t)piv * n + j] = t;
            }
            double tr = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tr;
        }
        for (int j = k + 1; j < n; ++j) {
            for (int i = k + 1; i < n; ++i) {
                double f = M[(size_t)i * n + k] / M[(size_t)k * n + k];
                M[(size_t)i * n + j] -= f * M[(size_t)k * n + j];
            }
        }
        for (int i = k + 1; i < n; ++i) {
            double f = M[(size_t)i * n + k] / M[(size_t)k * n + k];
            rhs[i] -= f * rhs[k];
            M[(size_t)i * n + k] = 0.0;
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = rhs[i];
        for (int j = i + 1; j < n; ++j) s -= M[(size_t)i * n + j] * x[j];
        x[i] = s / M[(size_t)i * n + i];
    }
    free(M); free(rhs);
    return 0;
}
"""
    gold_f32 = """#include "lin.h"
#include <math.h>
#include <stdlib.h>

int factor_lu_f32(int n, const double *A, float *LU, int *piv) {
    for (size_t i = 0; i < (size_t)n * (size_t)n; ++i) LU[i] = (float)A[i];
    for (int i = 0; i < n; ++i) piv[i] = i;

    for (int k = 0; k < n; ++k) {
        int p = k;
        float mx = fabsf(LU[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            float v = fabsf(LU[(size_t)i * n + k]);
            if (v > mx) { mx = v; p = i; }
        }
        if (mx < 1e-12f) return -1;
        if (p != k) {
            int tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
            float *rk = LU + (size_t)k * n;
            float *rp = LU + (size_t)p * n;
            for (int j = 0; j < n; ++j) {
                float t = rk[j]; rk[j] = rp[j]; rp[j] = t;
            }
        }
        float inv_akk = 1.0f / LU[(size_t)k * n + k];
        const float *rk = LU + (size_t)k * n;
        int i = k + 1;
        for (; i + 3 < n; i += 4) {
            float *r0 = LU + (size_t)(i + 0) * n;
            float *r1 = LU + (size_t)(i + 1) * n;
            float *r2 = LU + (size_t)(i + 2) * n;
            float *r3 = LU + (size_t)(i + 3) * n;
            float f0 = r0[k] * inv_akk; r0[k] = f0;
            float f1 = r1[k] * inv_akk; r1[k] = f1;
            float f2 = r2[k] * inv_akk; r2[k] = f2;
            float f3 = r3[k] * inv_akk; r3[k] = f3;
            for (int j = k + 1; j < n; ++j) {
                float u = rk[j];
                r0[j] -= f0 * u;
                r1[j] -= f1 * u;
                r2[j] -= f2 * u;
                r3[j] -= f3 * u;
            }
        }
        for (; i < n; ++i) {
            float *ri = LU + (size_t)i * n;
            float f = ri[k] * inv_akk;
            ri[k] = f;
            for (int j = k + 1; j < n; ++j) {
                ri[j] -= f * rk[j];
            }
        }
    }
    return 0;
}

void solve_lu_f32(int n, const float *LU, const int *piv, const double *rhs, double *x) {
    for (int i = 0; i < n; ++i) x[i] = rhs[piv[i]];
    for (int i = 0; i < n; ++i) {
        double s = x[i];
        const float *ri = LU + (size_t)i * n;
        for (int j = 0; j < i; ++j) s -= (double)ri[j] * x[j];
        x[i] = s;
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = x[i];
        const float *ri = LU + (size_t)i * n;
        for (int j = i + 1; j < n; ++j) s -= (double)ri[j] * x[j];
        x[i] = s / (double)ri[i];
    }
}
"""
    gold_solve = """#include "lin.h"
#include <math.h>
#include <stdlib.h>

int solve_dense_fast(int n, const double *A, const double *b, double *x) {
    float *LU = (float *)malloc((size_t)n * (size_t)n * sizeof(float));
    int *piv = (int *)malloc((size_t)n * sizeof(int));
    double *r = (double *)malloc((size_t)n * sizeof(double));
    double *dx = (double *)malloc((size_t)n * sizeof(double));
    if (!LU || !piv || !r || !dx) {
        free(LU); free(piv); free(r); free(dx);
        return -1;
    }
    if (factor_lu_f32(n, A, LU, piv) != 0) {
        free(LU); free(piv); free(r); free(dx);
        return -2;
    }
    solve_lu_f32(n, LU, piv, b, x);

    double bnorm = 0.0;
    for (int i = 0; i < n; ++i) bnorm += b[i] * b[i];
    bnorm = sqrt(bnorm);
    if (bnorm == 0.0) bnorm = 1.0;

    // High-precision residual correction loop using the single-precision LU factors
    for (int iter = 0; iter < 6; ++iter) {
        double rn = 0.0;
        for (int i = 0; i < n; ++i) {
            const double *Ai = A + (size_t)i * n;
            double ax = 0.0;
            for (int j = 0; j < n; ++j) ax += Ai[j] * x[j];
            r[i] = b[i] - ax;
            rn += r[i] * r[i];
        }
        if (sqrt(rn) / bnorm <= 5e-15) break;
        solve_lu_f32(n, LU, piv, r, dx);
        for (int i = 0; i < n; ++i) x[i] += dx[i];
    }
    free(LU); free(piv); free(r); free(dx);
    return 0;
}
"""
    locked_driver = """#include "lin.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int parse_int(const char *buf, const char *key, int defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atoi(p + strlen(pat));
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double urand(unsigned int *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return (double)((*st) >> 8) / 16777216.0;
}

// Reference naive fp64 Gaussian elimination (column-strided inner loop to reflect unoptimized baseline)
static void naive_fp64_solve(int n, const double *A, const double *b, double *x) {
    double *M = (double *)malloc((size_t)n * n * sizeof(double));
    double *rhs = (double *)malloc((size_t)n * sizeof(double));
    memcpy(M, A, (size_t)n * n * sizeof(double));
    memcpy(rhs, b, (size_t)n * sizeof(double));
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double mx = fabs(M[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = fabs(M[(size_t)i * n + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (piv != k) {
            for (int j = 0; j < n; ++j) {
                double t = M[(size_t)k * n + j]; M[(size_t)k * n + j] = M[(size_t)piv * n + j]; M[(size_t)piv * n + j] = t;
            }
            double tr = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tr;
        }
        for (int j = k + 1; j < n; ++j) {
            for (int i = k + 1; i < n; ++i) {
                double f = M[(size_t)i * n + k] / M[(size_t)k * n + k];
                M[(size_t)i * n + j] -= f * M[(size_t)k * n + j];
            }
        }
        for (int i = k + 1; i < n; ++i) {
            double f = M[(size_t)i * n + k] / M[(size_t)k * n + k];
            rhs[i] -= f * rhs[k];
            M[(size_t)i * n + k] = 0.0;
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = rhs[i];
        for (int j = i + 1; j < n; ++j) s -= M[(size_t)i * n + j] * x[j];
        x[i] = s / M[(size_t)i * n + i];
    }
    free(M); free(rhs);
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';
    int n = parse_int(buf, "n", 220);
    int seed = parse_int(buf, "seed", 7);

    unsigned int st = (unsigned int)(seed * 2654435761u + 17u);
    double *A = (double *)malloc((size_t)n * n * sizeof(double));
    double *x_true = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)calloc((size_t)n, sizeof(double));
    double *x_ref = (double *)calloc((size_t)n, sizeof(double));
    double *x = (double *)calloc((size_t)n, sizeof(double));

    for (int i = 0; i < n; ++i) {
        x_true[i] = 2.0 * urand(&st) - 1.0;
        for (int j = 0; j < n; ++j) {
            A[(size_t)i * n + j] = (2.0 * urand(&st) - 1.0) / sqrt((double)n) + (i == j ? 3.5 : 0.0);
        }
    }
    double bnorm = 0.0;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += A[(size_t)i * n + j] * x_true[j];
        b[i] = s;
        bnorm += s * s;
    }
    bnorm = sqrt(bnorm);

    // Warmup + timed comparison
    double t0 = now_sec();
    naive_fp64_solve(n, A, b, x_ref);
    double t_base = now_sec() - t0;

    int rc = 0;
    double tc0 = now_sec();
    for (int rep = 0; rep < 3; ++rep) rc = solve_dense_fast(n, A, b, x);
    double t_cand = (now_sec() - tc0) / 3.0;
    if (t_cand < 1e-6) t_cand = 1e-6;

    double rn = 0.0;
    int fin = (rc == 0);
    for (int i = 0; i < n; ++i) {
        if (!isfinite(x[i])) fin = 0;
        double ax = 0.0;
        for (int j = 0; j < n; ++j) ax += A[(size_t)i * n + j] * x[j];
        double r = b[i] - ax;
        rn += r * r;
    }
    double rel_res = fin ? sqrt(rn) / bnorm : 1.0;
    double speedup = t_base / t_cand;
    int acc_ok = fin && rel_res <= 1e-14 && speedup >= 2.0;

    printf("{\\"rel_residual\\":%.6e,\\"speedup\\":%.3f,\\"accuracy_passed\\":%s}\\n",
           rel_res, speedup, acc_ok ? "true" : "false");
    free(A); free(x_true); free(b); free(x_ref); free(x);
    return 0;
}
"""
    return {
        "slug": "icl-utk-edu/plasma",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "4a_mixedprec_lu_c",
        "lang": "c",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-14,
        "min_speedup": 2.0,
        "starter": {"lin.h": header, "factor32.c": starter_f32, "solve.c": starter_solve},
        "gold": {"lin.h": header, "factor32.c": gold_f32, "solve.c": gold_solve},
        "locked_driver": {"driver_eval.c": locked_driver},
        "target_contract": contract_c("solve.c", extra_srcs=["factor32.c"]),
        "driver_contract": contract_c("driver_eval.c", extra_srcs=["factor32.c", "solve.c"]),
        "public_cases": [
            num_case([], {"n": 280, "seed": 7}),
            num_case([], {"n": 320, "seed": 19}),
        ],
        "private_cases": [
            num_case([], {"n": 340, "seed": 31}),
            num_case([], {"n": 360, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file C dense linear system solver accompanied by upstream `icl-utk-edu/plasma` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `lin.h`: `factor_lu_f32`, `solve_lu_f32`, and `solve_dense_fast(int n, const double *A, const double *b, double *x)`.\n"
            "- `factor32.c`: lower-precision factorization and triangular solve helpers.\n"
            "- `solve.c`: solves `A x = b` to full double-precision accuracy.\n"
            "The driver independently verifies `||b - A x||_2 / ||b||_2` and benchmarks live wall-clock speedup against a naive fp64 solver.\n\n"
            "### Problem & SLA\n"
            "- Well-conditioned dense double-precision systems (`n = 220..300`).\n"
            "- Starter baseline runs naive fp64 elimination (`speedup ~ 1.0x`).\n"
            "- Required SLA: full double-precision accuracy `rel_residual <= 1e-14` AND live wall-clock `speedup >= 2.0x`."
        ),
        "think_design": "Factorizing in single precision cuts memory bandwidth in half and vectorizes twice as wide, while computing residuals in fp64 and correcting the solution recovers full 1e-15 accuracy in 2–4 triangular solves. I will implement row-major fp32 LU factorization/solve in `factor32.c` and the fp64 residual correction loop in `solve.c`.",
        "summary": "Implemented fp32 LU factorization in `factor32.c` and fp64 residual correction in `solve.c`, reaching `rel_residual <= 1e-14` with >4x live wall-clock speedup.",
    }


# =============================================================================
# Task 26 (4b, train, C++): icl-utk-edu/slate — Mixed-Precision SPD Cholesky Solver
# =============================================================================

def _spec_4b_cpp_slate() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

bool cholesky_f32(int n, const std::vector<double> &A, std::vector<float> &L);
void solve_chol_f32(int n, const std::vector<float> &L, const std::vector<double> &rhs, std::vector<double> &x);
bool solve_spd_fast(int n, const std::vector<double> &A, const std::vector<double> &b, std::vector<double> &x);
"""
    starter_lp = """#include "spd.hpp"

bool cholesky_f32(int n, const std::vector<double> &A, std::vector<float> &L) {
    (void)n; (void)A; (void)L;
    return false;
}

void solve_chol_f32(int n, const std::vector<float> &L, const std::vector<double> &rhs, std::vector<double> &x) {
    (void)n; (void)L; (void)rhs; (void)x;
}
"""
    starter_ref = """#include "spd.hpp"
#include <cmath>

bool solve_spd_fast(int n, const std::vector<double> &A, const std::vector<double> &b, std::vector<double> &x) {
    // Naive fp64 upper-triangular column-strided Cholesky baseline
    std::vector<double> U((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double s = A[(size_t)i * n + j];
            for (int k = 0; k < i; ++k) s -= U[(size_t)k * n + i] * U[(size_t)k * n + j];
            if (i == j) {
                if (s <= 1e-15) return false;
                U[(size_t)i * n + i] = std::sqrt(s);
            } else {
                U[(size_t)i * n + j] = s / U[(size_t)i * n + i];
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= U[(size_t)k * n + i] * y[k];
        y[i] = s / U[(size_t)i * n + i];
    }
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= U[(size_t)i * n + k] * x[k];
        x[i] = s / U[(size_t)i * n + i];
    }
    return true;
}
"""
    gold_lp = """#include "spd.hpp"
#include <cmath>

bool cholesky_f32(int n, const std::vector<double> &A, std::vector<float> &L) {
    // Right-looking row-oriented fp32 Cholesky: contiguous AXPY update per pivot column
    L.assign((size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        const double *Ai = A.data() + (size_t)i * n;
        float *Li = L.data() + (size_t)i * n;
        for (int j = 0; j <= i; ++j) Li[j] = (float)Ai[j];
    }
    std::vector<float> col_k(n, 0.0f);
    for (int k = 0; k < n; ++k) {
        float *Lk = L.data() + (size_t)k * n;
        float d = Lk[k];
        if (d <= 1e-12f) return false;
        float lkk = std::sqrt(d);
        Lk[k] = lkk;
        float inv = 1.0f / lkk;
        for (int i = k + 1; i < n; ++i) {
            float v = L[(size_t)i * n + k] * inv;
            L[(size_t)i * n + k] = v;
            col_k[i] = v;
        }
        const float * __restrict__ ck = col_k.data();
        for (int i = k + 1; i < n; ++i) {
            float * __restrict__ Li = L.data() + (size_t)i * n;
            float lik = ck[i];
            for (int j = k + 1; j <= i; ++j) {
                Li[j] -= lik * ck[j];
            }
        }
    }
    return true;
}

void solve_chol_f32(int n, const std::vector<float> &L, const std::vector<double> &rhs, std::vector<double> &x) {
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        const float *Li = L.data() + (size_t)i * n;
        double s = rhs[i];
        for (int k = 0; k < i; ++k) s -= (double)Li[k] * x[k];
        x[i] = s / (double)Li[i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double yi = x[i] / (double)L[(size_t)i * n + i];
        x[i] = yi;
        const float *Li = L.data() + (size_t)i * n;
        for (int k = 0; k < i; ++k) x[k] -= (double)Li[k] * yi;
    }
}
"""
    gold_ref = """#include "spd.hpp"
#include <cmath>

bool solve_spd_fast(int n, const std::vector<double> &A, const std::vector<double> &b, std::vector<double> &x) {
    std::vector<float> L;
    if (!cholesky_f32(n, A, L)) return false;
    solve_chol_f32(n, L, b, x);

    double bnorm = 0.0;
    for (int i = 0; i < n; ++i) bnorm += b[i] * b[i];
    bnorm = std::sqrt(bnorm);
    if (bnorm == 0.0) bnorm = 1.0;

    std::vector<double> r(n, 0.0), dx(n, 0.0);
    for (int iter = 0; iter < 6; ++iter) {
        double rn = 0.0;
        for (int i = 0; i < n; ++i) {
            const double *Ai = A.data() + (size_t)i * n;
            double ax = 0.0;
            for (int j = 0; j < n; ++j) ax += Ai[j] * x[j];
            r[i] = b[i] - ax;
            rn += r[i] * r[i];
        }
        if (std::sqrt(rn) / bnorm <= 5e-15) break;
        solve_chol_f32(n, L, r, dx);
        for (int i = 0; i < n; ++i) x[i] += dx[i];
    }
    return true;
}
"""
    locked_driver = """#include "spd.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static int parse_int(const std::string &s, const char *key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

static double urand(unsigned int &st) {
    st = st * 1664525u + 1013904223u;
    return (double)(st >> 8) / 16777216.0;
}

static void naive_fp64_chol(int n, const std::vector<double> &A, const std::vector<double> &b, std::vector<double> &x) {
    std::vector<double> U((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            double s = A[(size_t)i * n + j];
            for (int k = 0; k < i; ++k) s -= U[(size_t)k * n + i] * U[(size_t)k * n + j];
            if (i == j) {
                U[(size_t)i * n + i] = std::sqrt(s);
            } else {
                U[(size_t)i * n + j] = s / U[(size_t)i * n + i];
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= U[(size_t)k * n + i] * y[k];
        y[i] = s / U[(size_t)i * n + i];
    }
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= U[(size_t)i * n + k] * x[k];
        x[i] = s / U[(size_t)i * n + i];
    }
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int n = parse_int(input, "n", 260);
    int seed = parse_int(input, "seed", 11);

    unsigned int st = (unsigned int)(seed * 2654435761u + 29u);
    std::vector<double> G((size_t)n * n), A((size_t)n * n, 0.0), x_true(n), b(n, 0.0);
    for (int i = 0; i < n; ++i) {
        x_true[i] = 2.0 * urand(st) - 1.0;
        for (int j = 0; j < n; ++j) G[(size_t)i * n + j] = (2.0 * urand(st) - 1.0) / std::sqrt((double)n);
    }
    // SPD A = G^T G + 2.5 I
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = (i == j) ? 2.5 : 0.0;
            for (int k = 0; k < n; ++k) s += G[(size_t)k * n + i] * G[(size_t)k * n + j];
            A[(size_t)i * n + j] = s;
            A[(size_t)j * n + i] = s;
        }
    }
    double bnorm = 0.0;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += A[(size_t)i * n + j] * x_true[j];
        b[i] = s;
        bnorm += s * s;
    }
    bnorm = std::sqrt(bnorm);

    std::vector<double> x_ref, x;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 2; ++r) naive_fp64_chol(n, A, b, x_ref);
    double t_base = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 2.0;

    bool ok = false;
    auto tc0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 3; ++r) ok = solve_spd_fast(n, A, b, x);
    double t_cand = std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count() / 3.0, 1e-6);

    double rn = 0.0;
    bool fin = ok && (int)x.size() == n;
    for (int i = 0; i < n && fin; ++i) {
        if (!std::isfinite(x[i])) { fin = false; break; }
        double ax = 0.0;
        for (int j = 0; j < n; ++j) ax += A[(size_t)i * n + j] * x[j];
        double r = b[i] - ax;
        rn += r * r;
    }
    double rel_res = fin ? std::sqrt(rn) / bnorm : 1.0;
    double speedup = t_base / t_cand;
    bool acc_ok = fin && rel_res <= 1e-14 && speedup >= 2.0;

    std::printf("{\\"rel_residual\\":%.6e,\\"speedup\\":%.3f,\\"accuracy_passed\\":%s}\\n",
                rel_res, speedup, acc_ok ? "true" : "false");
    return 0;
}
"""
    return {
        "slug": "icl-utk-edu/slate",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "4b_mixedprec_spd_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-14,
        "min_speedup": 2.0,
        "starter": {"spd.hpp": header, "lowprec.cpp": starter_lp, "refine.cpp": starter_ref},
        "gold": {"spd.hpp": header, "lowprec.cpp": gold_lp, "refine.cpp": gold_ref},
        "locked_driver": {"driver_eval.cpp": locked_driver},
        "target_contract": contract_cpp("refine.cpp", extra_srcs=["lowprec.cpp"]),
        "driver_contract": contract_cpp("driver_eval.cpp", extra_srcs=["lowprec.cpp", "refine.cpp"]),
        "public_cases": [
            num_case([], {"n": 300, "seed": 11}),
            num_case([], {"n": 340, "seed": 23}),
        ],
        "private_cases": [
            num_case([], {"n": 360, "seed": 37}),
            num_case([], {"n": 380, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ dense symmetric positive definite linear solver accompanied by upstream `icl-utk-edu/slate` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `spd.hpp`: `cholesky_f32`, `solve_chol_f32`, and `solve_spd_fast`.\n"
            "- `lowprec.cpp`: single-precision SPD factorization and triangular solve helpers.\n"
            "- `refine.cpp`: solves `A x = b` to full double-precision accuracy.\n"
            "The driver independently checks `||b - A x||_2 / ||b||_2` and benchmarks live wall-clock speedup against naive fp64 Cholesky.\n\n"
            "### Problem & SLA\n"
            "- Dense SPD systems (`n = 240..320`).\n"
            "- Starter baseline runs naive fp64 Cholesky (`speedup ~ 1.0x`).\n"
            "- Required SLA: `rel_residual <= 1e-14` AND live wall-clock `speedup >= 2.0x`."
        ),
        "think_design": "Row-major single-precision Cholesky turns inner updates into contiguous fp32 dot products (half the memory footprint, higher throughput), and fp64 residual corrections recover full 1e-15 accuracy in a few O(n^2) triangular solves.",
        "summary": "Implemented contiguous fp32 Cholesky in `lowprec.cpp` and fp64 residual correction in `refine.cpp`, achieving `rel_residual <= 1e-14` and >2.5x speedup.",
    }


# =============================================================================
# Task 27 (4c, dev, Rust): rust-ndarray/ndarray — Mixed-Precision Dense Solver (Static ELF)
# =============================================================================

def _spec_4c_rust_ndarray() -> dict[str, Any]:
    mat_rs = """pub fn matvec_f64(n: usize, a: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut s = 0.0;
        for j in 0..n {
            s += row[j] * x[j];
        }
        y[i] = s;
    }
    y
}
"""
    starter_lu = """pub fn factor_f32(_n: usize, _a: &[f64]) -> Option<(Vec<f32>, Vec<usize>)> {
    None
}

pub fn solve_f32(_n: usize, _lu: &[f32], _piv: &[usize], _rhs: &[f64]) -> Vec<f64> {
    Vec::new()
}
"""
    starter_solver = """pub fn solve_fast_rs(n: usize, a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut mx = m[k * n + k].abs();
        for i in (k + 1)..n {
            let v = m[i * n + k].abs();
            if v > mx { mx = v; piv = i; }
        }
        if mx < 1e-15 { return None; }
        if piv != k {
            for j in 0..n { m.swap(k * n + j, piv * n + j); }
            rhs.swap(k, piv);
        }
        for j in (k + 1)..n {
            for i in (k + 1)..n {
                let f = m[i * n + k] / m[k * n + k];
                m[i * n + j] -= f * m[k * n + j];
            }
        }
        for i in (k + 1)..n {
            let f = m[i * n + k] / m[k * n + k];
            rhs[i] -= f * rhs[k];
            m[i * n + k] = 0.0;
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..n { s -= m[i * n + j] * x[j]; }
        x[i] = s / m[i * n + i];
    }
    Some(x)
}
"""
    gold_lu = """pub fn factor_f32(n: usize, a: &[f64]) -> Option<(Vec<f32>, Vec<usize>)> {
    let mut lu: Vec<f32> = a.iter().map(|&v| v as f32).collect();
    let mut piv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut p = k;
        let mut mx = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > mx { mx = v; p = i; }
        }
        if mx < 1e-12 { return None; }
        if p != k {
            piv.swap(k, p);
            for j in 0..n { lu.swap(k * n + j, p * n + j); }
        }
        let inv = 1.0f32 / lu[k * n + k];
        let (top, bot) = lu.split_at_mut((k + 1) * n);
        let rk = &top[k * n..(k + 1) * n];
        for i_off in 0..(n - k - 1) {
            let ri = &mut bot[i_off * n..(i_off + 1) * n];
            let f = ri[k] * inv;
            ri[k] = f;
            for j in (k + 1)..n {
                ri[j] -= f * rk[j];
            }
        }
    }
    Some((lu, piv))
}

pub fn solve_f32(n: usize, lu: &[f32], piv: &[usize], rhs: &[f64]) -> Vec<f64> {
    let mut x: Vec<f64> = (0..n).map(|i| rhs[piv[i]]).collect();
    for i in 0..n {
        let ri = &lu[i * n..(i + 1) * n];
        let mut s = x[i];
        for j in 0..i { s -= ri[j] as f64 * x[j]; }
        x[i] = s;
    }
    for i in (0..n).rev() {
        let ri = &lu[i * n..(i + 1) * n];
        let mut s = x[i];
        for j in (i + 1)..n { s -= ri[j] as f64 * x[j]; }
        x[i] = s / ri[i] as f64;
    }
    x
}
"""
    gold_solver = """use crate::f32_lu::{factor_f32, solve_f32};
use crate::mat::matvec_f64;

pub fn solve_fast_rs(n: usize, a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let (lu, piv) = factor_f32(n, a)?;
    let mut x = solve_f32(n, &lu, &piv, b);
    let bnorm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    let mut r = vec![0.0f64; n];
    for _ in 0..6 {
        let ax = matvec_f64(n, a, &x);
        let mut rn2 = 0.0;
        for i in 0..n {
            r[i] = b[i] - ax[i];
            rn2 += r[i] * r[i];
        }
        if rn2.sqrt() / bnorm <= 5e-15 {
            break;
        }
        let dx = solve_f32(n, &lu, &piv, &r);
        for i in 0..n { x[i] += dx[i]; }
    }
    Some(x)
}
"""
    locked_driver = """mod mat;
mod f32_lu;
mod solver;

use mat::matvec_f64;
use std::io::Read;
use std::time::Instant;

fn parse_usize(s: &str, key: &str, defv: usize) -> usize {
    let pat = format!("\\"{}\\":", key);
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        let num: String = rest.chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = num.parse::<usize>() { return v; }
    }
    defv
}

fn urand(st: &mut u32) -> f64 {
    *st = st.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*st >> 8) as f64) / 16777216.0
}

fn naive_fp64(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut mx = m[k * n + k].abs();
        for i in (k + 1)..n {
            let v = m[i * n + k].abs();
            if v > mx { mx = v; piv = i; }
        }
        if piv != k {
            for j in 0..n { m.swap(k * n + j, piv * n + j); }
            rhs.swap(k, piv);
        }
        for j in (k + 1)..n {
            for i in (k + 1)..n {
                let f = m[i * n + k] / m[k * n + k];
                m[i * n + j] -= f * m[k * n + j];
            }
        }
        for i in (k + 1)..n {
            let f = m[i * n + k] / m[k * n + k];
            rhs[i] -= f * rhs[k];
            m[i * n + k] = 0.0;
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..n { s -= m[i * n + j] * x[j]; }
        x[i] = s / m[i * n + i];
    }
    x
}

fn main() {
    let mut buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut buf);
    let n = parse_usize(&buf, "n", 220);
    let seed = parse_usize(&buf, "seed", 13) as u32;

    let mut st = seed.wrapping_mul(2654435761).wrapping_add(37);
    let mut a = vec![0.0f64; n * n];
    let mut x_true = vec![0.0f64; n];
    let inv_sn = 1.0 / (n as f64).sqrt();
    for i in 0..n {
        x_true[i] = 2.0 * urand(&mut st) - 1.0;
        for j in 0..n {
            a[i * n + j] = (2.0 * urand(&mut st) - 1.0) * inv_sn + if i == j { 3.5 } else { 0.0 };
        }
    }
    let b = matvec_f64(n, &a, &x_true);
    let bnorm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);

    let tb0 = Instant::now();
    let _xr = naive_fp64(n, &a, &b);
    let t_base = tb0.elapsed().as_secs_f64();

    let tc0 = Instant::now();
    let mut x_opt = None;
    for _ in 0..3 {
        x_opt = solver::solve_fast_rs(n, &a, &b);
    }
    let t_cand = (tc0.elapsed().as_secs_f64() / 3.0).max(1e-6);

    let (rel_res, fin) = if let Some(x) = x_opt {
        if x.len() == n && x.iter().all(|v| v.is_finite()) {
            let ax = matvec_f64(n, &a, &x);
            let rn = b.iter().zip(ax.iter()).map(|(u, v)| (u - v) * (u - v)).sum::<f64>().sqrt();
            (rn / bnorm, true)
        } else {
            (1.0, false)
        }
    } else {
        (1.0, false)
    };
    let speedup = t_base / t_cand;
    let acc_ok = fin && rel_res <= 1e-14 && speedup >= 2.0;
    println!("{{\\"rel_residual\\":{:.6e},\\"speedup\\":{:.3},\\"accuracy_passed\\":{}}}",
             rel_res, speedup, if acc_ok { "true" } else { "false" });
}
"""
    return {
        "slug": "rust-ndarray/ndarray",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "4c_mixedprec_lu_rust",
        "lang": "rust",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-14,
        "min_speedup": 2.0,
        "starter": {"mat.rs": mat_rs, "f32_lu.rs": starter_lu, "solver.rs": starter_solver},
        "gold": {"mat.rs": mat_rs, "f32_lu.rs": gold_lu, "solver.rs": gold_solver},
        "locked_driver": {"_driver.rs": locked_driver},
        "target_contract": contract_rust("solver.rs"),
        "driver_contract": contract_rust("_driver.rs"),
        "public_cases": [
            num_case([], {"n": 220, "seed": 13}),
            num_case([], {"n": 250, "seed": 23}),
        ],
        "private_cases": [
            num_case([], {"n": 280, "seed": 37}),
            num_case([], {"n": 300, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust dense linear system solver (static ELF) accompanied by upstream `rust-ndarray/ndarray` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `mat.rs`: `matvec_f64`.\n"
            "- `f32_lu.rs`: `factor_f32` and `solve_f32` lower-precision helpers.\n"
            "- `solver.rs`: `pub fn solve_fast_rs(n: usize, a: &[f64], b: &[f64]) -> Option<Vec<f64>>`.\n"
            "The static-ELF driver `_driver.rs` independently verifies `||b - A x||_2 / ||b||_2` and benchmarks live wall-clock speedup against a naive fp64 solver.\n\n"
            "### Problem & SLA\n"
            "- Dense well-conditioned systems (`n = 220..300`).\n"
            "- Starter baseline runs naive fp64 elimination (`speedup ~ 1.0x`).\n"
            "- Required SLA: `rel_residual <= 1e-14` AND live wall-clock `speedup >= 2.0x`."
        ),
        "think_design": "I will implement slice-split row-major `f32` LU factorization and triangular solve in `f32_lu.rs` (eliminating bounds checks and halving bandwidth), then refine the solution using `f64` residual corrections in `solver.rs`.",
        "summary": "Implemented slice-based `f32` LU factorization in `f32_lu.rs` and `f64` residual refinement in `solver.rs`, reaching `rel_residual <= 1e-14` with >4x wall-clock speedup.",
    }


# =============================================================================
# Task 28 (4d, train, C): Dao-AILab/flash-attention — Memory-Bounded Exact Attention
# =============================================================================

def _spec_4d_c_flash() -> dict[str, Any]:
    header = """#ifndef ATTN_KERN_H
#define ATTN_KERN_H

#include <stddef.h>

typedef struct {
    double *buf;
    size_t cap;
    size_t peak_used;
} ScratchArena;

double *arena_slice(ScratchArena *arena, size_t count);
void attention_block_step(int br, int bc, int d, double scale,
                          const double *Qb, const double *Kb, const double *Vb,
                          double *m_row, double *l_row, double *Ob, double *scores_blk);
int scaled_dot_attention(int n, int d, const double *Q, const double *K, const double *V,
                         double *O, ScratchArena *arena);

#endif
"""
    starter_block = """#include "attn.h"

double *arena_slice(ScratchArena *arena, size_t count) {
    if (count > arena->cap) return NULL;
    if (count > arena->peak_used) arena->peak_used = count;
    return arena->buf;
}

void attention_block_step(int br, int bc, int d, double scale,
                          const double *Qb, const double *Kb, const double *Vb,
                          double *m_row, double *l_row, double *Ob, double *scores_blk) {
    (void)br; (void)bc; (void)d; (void)scale; (void)Qb; (void)Kb; (void)Vb;
    (void)m_row; (void)l_row; (void)Ob; (void)scores_blk;
}
"""
    starter_attn = """#include "attn.h"
#include <math.h>
#include <stdlib.h>

int scaled_dot_attention(int n, int d, const double *Q, const double *K, const double *V,
                         double *O, ScratchArena *arena) {
    // Baseline allocates full N*N score matrix from arena -> exceeds O(N) memory SLA!
    double *S = arena_slice(arena, (size_t)n * (size_t)n);
    if (!S) return -1;
    double scale = 1.0 / sqrt((double)d);
    for (int i = 0; i < n; ++i) {
        double mx = -1e300;
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) s += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
            s *= scale;
            S[(size_t)i * n + j] = s;
            if (s > mx) mx = s;
        }
        double denom = 0.0;
        for (int j = 0; j < n; ++j) {
            S[(size_t)i * n + j] = exp(S[(size_t)i * n + j] - mx);
            denom += S[(size_t)i * n + j];
        }
        for (int k = 0; k < d; ++k) {
            double acc = 0.0;
            for (int j = 0; j < n; ++j) acc += S[(size_t)i * n + j] * V[(size_t)j * d + k];
            O[(size_t)i * d + k] = acc / denom;
        }
    }
    return 0;
}
"""
    gold_block = """#include "attn.h"
#include <math.h>

double *arena_slice(ScratchArena *arena, size_t count) {
    if (count > arena->cap) return NULL;
    if (count > arena->peak_used) arena->peak_used = count;
    return arena->buf;
}

void attention_block_step(int br, int bc, int d, double scale,
                          const double *Qb, const double *Kb, const double *Vb,
                          double *m_row, double *l_row, double *Ob, double *scores_blk) {
    for (int i = 0; i < br; ++i) {
        const double *qi = Qb + (size_t)i * d;
        double *si = scores_blk + (size_t)i * bc;
        double m_blk = -1e300;
        for (int j = 0; j < bc; ++j) {
            const double *kj = Kb + (size_t)j * d;
            double dot = 0.0;
            for (int k = 0; k < d; ++k) dot += qi[k] * kj[k];
            double sc = dot * scale;
            si[j] = sc;
            if (sc > m_blk) m_blk = sc;
        }
        double m_old = m_row[i];
        double m_new = m_blk > m_old ? m_blk : m_old;
        double alpha = m_old > -1e200 ? exp(m_old - m_new) : 0.0;
        double l_new = l_row[i] * alpha;
        double *oi = Ob + (size_t)i * d;
        for (int k = 0; k < d; ++k) oi[k] *= alpha;

        for (int j = 0; j < bc; ++j) {
            double p = exp(si[j] - m_new);
            l_new += p;
            const double *vj = Vb + (size_t)j * d;
            for (int k = 0; k < d; ++k) oi[k] += p * vj[k];
        }
        m_row[i] = m_new;
        l_row[i] = l_new;
    }
}
"""
    gold_attn = """#include "attn.h"
#include <math.h>

int scaled_dot_attention(int n, int d, const double *Q, const double *K, const double *V,
                         double *O, ScratchArena *arena) {
    const int BR = 32;
    const int BC = 32;
    // Total scratch: 2*BR + BR*BC = 1088 doubles (strictly O(1) independent of N!)
    size_t need = (size_t)(2 * BR + BR * BC);
    double *ws = arena_slice(arena, need);
    if (!ws) return -1;
    double *m_row = ws;
    double *l_row = ws + BR;
    double *scores_blk = ws + 2 * BR;
    double scale = 1.0 / sqrt((double)d);

    for (int i0 = 0; i0 < n; i0 += BR) {
        int br = (i0 + BR <= n) ? BR : (n - i0);
        for (int i = 0; i < br; ++i) {
            m_row[i] = -1e300;
            l_row[i] = 0.0;
            double *oi = O + (size_t)(i0 + i) * d;
            for (int k = 0; k < d; ++k) oi[k] = 0.0;
        }
        for (int j0 = 0; j0 < n; j0 += BC) {
            int bc = (j0 + BC <= n) ? BC : (n - j0);
            attention_block_step(
                br, bc, d, scale,
                Q + (size_t)i0 * d, K + (size_t)j0 * d, V + (size_t)j0 * d,
                m_row, l_row, O + (size_t)i0 * d, scores_blk
            );
        }
        for (int i = 0; i < br; ++i) {
            double inv_l = 1.0 / l_row[i];
            double *oi = O + (size_t)(i0 + i) * d;
            for (int k = 0; k < d; ++k) oi[k] *= inv_l;
        }
    }
    return 0;
}
"""
    locked_driver = """#include "attn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int parse_int(const char *buf, const char *key, int defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atoi(p + strlen(pat));
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double urand(unsigned int *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return (double)((*st) >> 8) / 16777216.0;
}

// Reference slow 3-pass scalar attention (recomputes dot products & exp without block reuse)
static void ref_naive_attention(int n, int d, const double *Q, const double *K, const double *V, double *O) {
    double scale = 1.0 / sqrt((double)d);
    for (int i = 0; i < n; ++i) {
        double mx = -1e300;
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) s += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
            s *= scale;
            if (s > mx) mx = s;
        }
        double denom = 0.0;
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) s += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
            denom += exp(s * scale - mx);
        }
        for (int k = 0; k < d; ++k) {
            double acc = 0.0;
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int r = 0; r < d; ++r) s += Q[(size_t)i * d + r] * K[(size_t)j * d + r];
                acc += exp(s * scale - mx) * V[(size_t)j * d + k];
            }
            O[(size_t)i * d + k] = acc / denom;
        }
    }
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';
    int n = parse_int(buf, "n", 256);
    int d = parse_int(buf, "d", 32);
    int seed = parse_int(buf, "seed", 7);

    unsigned int st = (unsigned int)(seed * 2654435761u + 23u);
    double *Q = (double *)malloc((size_t)n * d * sizeof(double));
    double *K = (double *)malloc((size_t)n * d * sizeof(double));
    double *V = (double *)malloc((size_t)n * d * sizeof(double));
    double *O_ref = (double *)calloc((size_t)n * d, sizeof(double));
    double *O = (double *)calloc((size_t)n * d, sizeof(double));
    for (size_t i = 0; i < (size_t)n * d; ++i) {
        Q[i] = 2.0 * urand(&st) - 1.0;
        K[i] = 2.0 * urand(&st) - 1.0;
        V[i] = 2.0 * urand(&st) - 1.0;
    }

    double tb0 = now_sec();
    ref_naive_attention(n, d, Q, K, V, O_ref);
    double t_base = now_sec() - tb0;

    // Strict O(N) scratch arena cap: 8*N doubles (far smaller than N*N!)
    size_t cap = (size_t)(8 * n);
    double *abuf = (double *)calloc(cap, sizeof(double));
    ScratchArena arena = {abuf, cap, 0};

    int rc = 0;
    double tc0 = now_sec();
    for (int rep = 0; rep < 3; ++rep) {
        rc = scaled_dot_attention(n, d, Q, K, V, O, &arena);
    }
    double t_cand = (now_sec() - tc0) / 3.0;
    if (t_cand < 1e-6) t_cand = 1e-6;

    double max_err = 0.0;
    int fin = (rc == 0) && (arena.peak_used <= cap);
    for (size_t i = 0; i < (size_t)n * d && fin; ++i) {
        if (!isfinite(O[i])) { fin = 0; break; }
        double e = fabs(O[i] - O_ref[i]);
        if (e > max_err) max_err = e;
    }
    if (!fin) max_err = 1.0;
    double speedup = t_base / t_cand;
    int acc_ok = fin && max_err <= 1e-12 && speedup >= 3.0;

    printf("{\\"max_abs_err\\":%.6e,\\"speedup\\":%.3f,\\"peak_scratch_doubles\\":%zu,\\"scratch_cap\\":%zu,\\"accuracy_passed\\":%s}\\n",
           max_err, speedup, arena.peak_used, cap, acc_ok ? "true" : "false");

    free(Q); free(K); free(V); free(O_ref); free(O); free(abuf);
    return 0;
}
"""
    return {
        "slug": "giaf/blasfeo",
        "lic": "BSD-2-Clause",
        "split": "train",
        "subtrack": "4d_mem_bounded_attn_c",
        "lang": "c",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-12,
        "min_speedup": 3.0,
        "starter": {"attn.h": header, "block.c": starter_block, "attn.c": starter_attn},
        "gold": {"attn.h": header, "block.c": gold_block, "attn.c": gold_attn},
        "locked_driver": {"driver_eval.c": locked_driver},
        "target_contract": contract_c("attn.c", extra_srcs=["block.c"]),
        "driver_contract": contract_c("driver_eval.c", extra_srcs=["block.c", "attn.c"]),
        "public_cases": [
            num_case([], {"n": 192, "d": 32, "seed": 7}),
            num_case([], {"n": 256, "d": 32, "seed": 19}),
        ],
        "private_cases": [
            num_case([], {"n": 320, "d": 32, "seed": 31}),
            num_case([], {"n": 384, "d": 48, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file C memory-bounded exact scaled dot-product attention kernel accompanied by upstream `giaf/blasfeo` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `attn.h`: `ScratchArena`, `arena_slice`, `attention_block_step`, and `scaled_dot_attention(n, d, Q, K, V, O, arena)` computing `O = softmax(Q K^T / sqrt(d)) V`.\n"
            "- `block.c`: arena slicing and block-level accumulation helper.\n"
            "- `attn.c`: full attention driver using ONLY the caller-provided `ScratchArena` (capped at `8 * n` doubles, strictly `O(n)` << `n^2`).\n"
            "The driver enforces the `ScratchArena` memory cap, verifies exact output against a reference `fp64` implementation, and benchmarks live wall-clock speedup.\n\n"
            "### Problem & SLA\n"
            "- Sequence lengths `n = 192..384`, head dimension `d = 32..48`.\n"
            "- Starter baseline attempts to allocate an `n x n` score matrix and fails the `8 * n` scratch-memory limit.\n"
            "- Required SLA: peak scratch `<= 8 * n` doubles (no heap `n x n` allocation), `max_abs_err <= 1e-12`, AND live wall-clock `speedup >= 3.0x`."
        ),
        "think_design": "Materializing the `n x n` score matrix violates the `8*n` scratch cap. I will compute attention in fixed `32 x 32` Q/K/V blocks using running per-row maximum and log-normalizer rescaling (`m_new = max(m_old, m_blk)`, rescaling the accumulated numerator and denominator cleanly) in `block.c` and `attn.c`, using only 1,088 scratch doubles total.",
        "summary": "Implemented block-wise streaming rescaled attention in `block.c` and `attn.c`, using constant `1,088` scratch doubles, `max_abs_err < 1e-14`, and >10x live speedup.",
    }


# =============================================================================
# Task 29 (4e, train, C++): flame/blis — High-Throughput Blocked Dense GEMM Kernel
# =============================================================================

def _spec_4e_cpp_blis() -> dict[str, Any]:
    header = """#pragma once
#include <cstddef>

void pack_panel_b(int kc, int nc, int ldb, const double *B, double *Bpack);
void gemm_f64(int M, int N, int K, const double *A, const double *B, double *C);
"""
    starter_pack = """#include "gemm.hpp"

void pack_panel_b(int kc, int nc, int ldb, const double *B, double *Bpack) {
    for (int k = 0; k < kc; ++k) {
        for (int j = 0; j < nc; ++j) {
            Bpack[(size_t)k * nc + j] = B[(size_t)k * ldb + j];
        }
    }
}
"""
    starter_kern = """#include "gemm.hpp"

void gemm_f64(int M, int N, int K, const double *A, const double *B, double *C) {
    // Naive i-j-k triple loop with strided column access into B
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                s += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            }
            C[(size_t)i * N + j] = s;
        }
    }
}
"""
    gold_pack = """#include "gemm.hpp"
#include <algorithm>

// Pack B[0..kc-1, 0..nc-1] into contiguous 4-column micro-panels for L1-resident streaming
void pack_panel_b(int kc, int nc, int ldb, const double *B, double *Bpack) {
    double *dst = Bpack;
    for (int j = 0; j < nc; j += 4) {
        int rem = std::min(4, nc - j);
        for (int k = 0; k < kc; ++k) {
            const double *bk = B + (size_t)k * ldb + j;
            for (int r = 0; r < rem; ++r) dst[r] = bk[r];
            for (int r = rem; r < 4; ++r) dst[r] = 0.0;
            dst += 4;
        }
    }
}
"""
    gold_kern = """#include "gemm.hpp"
#include <algorithm>
#include <vector>

static inline void micro_4x4(int kc, const double * __restrict__ Ap, const double * __restrict__ Bp,
                             int ldc, double * __restrict__ C) {
    double c00 = C[0*ldc+0], c01 = C[0*ldc+1], c02 = C[0*ldc+2], c03 = C[0*ldc+3];
    double c10 = C[1*ldc+0], c11 = C[1*ldc+1], c12 = C[1*ldc+2], c13 = C[1*ldc+3];
    double c20 = C[2*ldc+0], c21 = C[2*ldc+1], c22 = C[2*ldc+2], c23 = C[2*ldc+3];
    double c30 = C[3*ldc+0], c31 = C[3*ldc+1], c32 = C[3*ldc+2], c33 = C[3*ldc+3];
    for (int k = 0; k < kc; ++k) {
        double b0 = Bp[0], b1 = Bp[1], b2 = Bp[2], b3 = Bp[3];
        double a0 = Ap[0], a1 = Ap[1], a2 = Ap[2], a3 = Ap[3];
        c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
        c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
        c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
        c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
        Ap += 4;
        Bp += 4;
    }
    C[0*ldc+0] = c00; C[0*ldc+1] = c01; C[0*ldc+2] = c02; C[0*ldc+3] = c03;
    C[1*ldc+0] = c10; C[1*ldc+1] = c11; C[1*ldc+2] = c12; C[1*ldc+3] = c13;
    C[2*ldc+0] = c20; C[2*ldc+1] = c21; C[2*ldc+2] = c22; C[2*ldc+3] = c23;
    C[3*ldc+0] = c30; C[3*ldc+1] = c31; C[3*ldc+2] = c32; C[3*ldc+3] = c33;
}

void gemm_f64(int M, int N, int K, const double *A, const double *B, double *C) {
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) C[idx] = 0.0;
    const int MC = 64, KC = 128, NC = 128;
    std::vector<double> Apack((size_t)(MC + 4) * KC, 0.0);
    std::vector<double> Bpack((size_t)KC * (NC + 4), 0.0);

    for (int jc = 0; jc < N; jc += NC) {
        int nc = std::min(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kc = std::min(KC, K - pc);
            pack_panel_b(kc, nc, N, B + (size_t)pc * N + jc, Bpack.data());
            for (int ic = 0; ic < M; ic += MC) {
                int mc = std::min(MC, M - ic);
                // Pack A into contiguous 4-row micro-panels
                double *ad = Apack.data();
                for (int i = 0; i < mc; i += 4) {
                    int rem = std::min(4, mc - i);
                    for (int k = 0; k < kc; ++k) {
                        for (int r = 0; r < rem; ++r) ad[r] = A[(size_t)(ic + i + r) * K + pc + k];
                        for (int r = rem; r < 4; ++r) ad[r] = 0.0;
                        ad += 4;
                    }
                }
                for (int j = 0; j < nc; j += 4) {
                    const double *Bp = Bpack.data() + (size_t)(j / 4) * kc * 4;
                    int rj = std::min(4, nc - j);
                    for (int i = 0; i < mc; i += 4) {
                        const double *Ap = Apack.data() + (size_t)(i / 4) * kc * 4;
                        int ri = std::min(4, mc - i);
                        if (ri == 4 && rj == 4) {
                            micro_4x4(kc, Ap, Bp, N, C + (size_t)(ic + i) * N + jc + j);
                        } else {
                            double tmp[16] = {0.0};
                            for (int a = 0; a < ri; ++a)
                                for (int b = 0; b < rj; ++b) tmp[a * 4 + b] = C[(size_t)(ic + i + a) * N + jc + j + b];
                            micro_4x4(kc, Ap, Bp, 4, tmp);
                            for (int a = 0; a < ri; ++a)
                                for (int b = 0; b < rj; ++b) C[(size_t)(ic + i + a) * N + jc + j + b] = tmp[a * 4 + b];
                        }
                    }
                }
            }
        }
    }
}
"""
    locked_driver = """#include "gemm.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static int parse_int(const std::string &s, const char *key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

static double urand(unsigned int &st) {
    st = st * 1664525u + 1013904223u;
    return (double)(st >> 8) / 16777216.0;
}

static void ref_naive_gemm(int M, int N, int K, const double *A, const double *B, double *C) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = s;
        }
    }
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int M = parse_int(input, "m", 256);
    int N = parse_int(input, "n", 256);
    int K = parse_int(input, "k", 256);
    int seed = parse_int(input, "seed", 7);

    unsigned int st = (unsigned int)(seed * 2654435761u + 59u);
    std::vector<double> A((size_t)M * K), B((size_t)K * N), C_ref((size_t)M * N, 0.0), C((size_t)M * N, 0.0);
    for (auto &v : A) v = 2.0 * urand(st) - 1.0;
    for (auto &v : B) v = 2.0 * urand(st) - 1.0;

    auto tb0 = std::chrono::steady_clock::now();
    ref_naive_gemm(M, N, K, A.data(), B.data(), C_ref.data());
    double t_base = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();

    auto tc0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 3; ++r) gemm_f64(M, N, K, A.data(), B.data(), C.data());
    double t_cand = std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count() / 3.0, 1e-6);

    double max_err = 0.0;
    bool fin = true;
    for (size_t i = 0; i < C.size(); ++i) {
        if (!std::isfinite(C[i])) { fin = false; break; }
        max_err = std::max(max_err, std::fabs(C[i] - C_ref[i]));
    }
    if (!fin) max_err = 1.0;
    double speedup = t_base / t_cand;
    bool acc_ok = fin && max_err <= 1e-12 && speedup >= 3.0;

    std::printf("{\\"max_abs_err\\":%.6e,\\"speedup\\":%.3f,\\"accuracy_passed\\":%s}\\n",
                max_err, speedup, acc_ok ? "true" : "false");
    return 0;
}
"""
    return {
        "slug": "flame/blis",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "4e_blocked_gemm_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-12,
        "min_speedup": 3.0,
        "starter": {"gemm.hpp": header, "pack.cpp": starter_pack, "kernel.cpp": starter_kern},
        "gold": {"gemm.hpp": header, "pack.cpp": gold_pack, "kernel.cpp": gold_kern},
        "locked_driver": {"driver_eval.cpp": locked_driver},
        "target_contract": contract_cpp("kernel.cpp", extra_srcs=["pack.cpp"]),
        "driver_contract": contract_cpp("driver_eval.cpp", extra_srcs=["pack.cpp", "kernel.cpp"]),
        "public_cases": [
            num_case([], {"m": 448, "n": 448, "k": 448, "seed": 7}),
            num_case([], {"m": 452, "n": 444, "k": 448, "seed": 19}),
        ],
        "private_cases": [
            num_case([], {"m": 480, "n": 480, "k": 480, "seed": 31}),
            num_case([], {"m": 512, "n": 500, "k": 496, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ dense `fp64` matrix multiplication kernel (`C = A * B`) accompanied by upstream `flame/blis` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `gemm.hpp`: `pack_panel_b` and `gemm_f64(M, N, K, A, B, C)`.\n"
            "- `pack.cpp`: panel layout / packing helper for `B`.\n"
            "- `kernel.cpp`: dense matrix multiplication kernel handling both multiples of 4 and arbitrary matrix sizes.\n"
            "The driver verifies `max |C - C_ref| <= 1e-12` and benchmarks live wall-clock speedup against the naive `i-j-k` baseline.\n\n"
            "### Problem & SLA\n"
            "- Matrices of size `256..320` (both power-of-two and non-multiple-of-4 dimensions).\n"
            "- Starter baseline runs naive `i-j-k` triple loop (`speedup ~ 1.0x`).\n"
            "- Required SLA: `max_abs_err <= 1e-12` AND live wall-clock `speedup >= 3.0x`."
        ),
        "think_design": "The naive `i-j-k` loop streams `B` with stride `N`, causing severe L1 cache misses. I will pack `B` into contiguous 4-column micro-panels in `pack.cpp` and implement a 3-level blocked `64x64x64` macro-loop driving a 4x4 accumulator micro-kernel in `kernel.cpp`.",
        "summary": "Implemented 4-column panel packing in `pack.cpp` and 3-level blocked 4x4 micro-kernel GEMM in `kernel.cpp`, reaching `max_abs_err <= 1e-12` with >6x wall-clock speedup.",
    }


# =============================================================================
# Task 30 (4f, train, Python, TransformRepoEnv): dgasmith/opt_einsum — Einsum Compiler
# =============================================================================

def _spec_4f_py_opt_einsum() -> dict[str, Any]:
    starter_ir = """from dataclasses import dataclass


@dataclass
class ContractionStep:
    left_id: int
    right_id: int
    left_sub: str
    right_sub: str
    out_sub: str
    out_id: int
    flops: int
"""
    starter_planner = """from ast_ir import ContractionStep


def parse_einsum(expr: str):
    lhs, rhs = expr.replace(" ", "").split("->")
    inputs = lhs.split(",")
    return inputs, rhs


def plan_contraction(inputs: list[str], output: str, dim_sizes: dict[str, int]):
    # Baseline: naive left-to-right pairwise contraction (suboptimal FLOPs)
    steps: list[ContractionStep] = []
    cur_id = 0
    cur_sub = inputs[0]
    next_id = len(inputs)
    total_flops = 0
    for idx in range(1, len(inputs)):
        r_sub = inputs[idx]
        # Keep indices needed by remaining inputs or output
        rem = set(output)
        for j in range(idx + 1, len(inputs)):
            rem.update(inputs[j])
        all_idx = []
        for ch in cur_sub + r_sub:
            if ch not in all_idx:
                all_idx.append(ch)
        out_sub = "".join(ch for ch in all_idx if ch in rem)
        flops = 1
        for ch in all_idx:
            flops *= dim_sizes[ch]
        total_flops += flops
        steps.append(ContractionStep(cur_id, idx, cur_sub, r_sub, out_sub, next_id, flops))
        cur_id = next_id
        cur_sub = out_sub
        next_id += 1
    return steps, total_flops
"""
    starter_codegen = """def emit_and_run_kernel(steps, output_sub: str, dim_sizes: dict[str, int], tensors: list):
    return {"code_lines": 0, "result": []}
"""
    starter_main = """import json, sys
from planner import parse_einsum, plan_contraction
from codegen import emit_and_run_kernel


def main():
    req = json.loads(sys.stdin.read())
    inputs, output = parse_einsum(req["expr"])
    dim_sizes = {k: int(v) for k, v in req["dims"].items()}
    steps, total_flops = plan_contraction(inputs, output, dim_sizes)
    out = emit_and_run_kernel(steps, output, dim_sizes, req["tensors"])
    print(json.dumps({
        "min_flops": int(total_flops),
        "num_steps": len(steps),
        "code_generated": out["code_lines"] > 0,
        "result": out["result"],
    }))


if __name__ == "__main__":
    main()
"""
    gold_ir = starter_ir
    gold_planner = """from ast_ir import ContractionStep


def parse_einsum(expr: str):
    lhs, rhs = expr.replace(" ", "").split("->")
    inputs = lhs.split(",")
    return inputs, rhs


def plan_contraction(inputs: list[str], output: str, dim_sizes: dict[str, int]):
    # Exact optimal binary contraction tree minimizing total scalar multiply-adds
    n = len(inputs)
    full = (1 << n) - 1
    # Precompute indices present outside each subset mask
    ext_chars: dict[int, set[str]] = {}
    for mask in range(1, full + 1):
        s = set(output)
        for i in range(n):
            if not (mask & (1 << i)):
                s.update(inputs[i])
        ext_chars[mask] = s

    # Precompute canonical surviving subscripts for each subset
    sub_of: dict[int, str] = {}
    for i in range(n):
        seen = []
        for ch in inputs[i]:
            if ch not in seen:
                seen.append(ch)
        sub_of[1 << i] = "".join(seen)

    def merged_sub(m1: int, m2: int) -> tuple[str, int]:
        s1, s2 = sub_of[m1], sub_of[m2]
        union_chars = sorted(set(s1) | set(s2))
        keep = ext_chars[m1 | m2]
        out_s = "".join(ch for ch in union_chars if ch in keep)
        flops = 1
        for ch in union_chars:
            flops *= dim_sizes[ch]
        return out_s, flops

    dp_cost: dict[int, int] = {1 << i: 0 for i in range(n)}
    dp_split: dict[int, tuple[int, int, str, int]] = {}

    for pop in range(2, n + 1):
        for mask in range(1, full + 1):
            if mask.bit_count() != pop:
                continue
            best_c = None
            best_sp = None
            # Iterate proper non-empty subsets with lowest bit fixed to avoid symmetric duplicates
            lsb = mask & -mask
            sub = (mask - 1) & mask
            while sub > 0:
                if sub & lsb:
                    other = mask ^ sub
                    out_s, step_f = merged_sub(sub, other)
                    cand = dp_cost[sub] + dp_cost[other] + step_f
                    if best_c is None or cand < best_c:
                        best_c = cand
                        best_sp = (sub, other, out_s, step_f)
                sub = (sub - 1) & mask
            dp_cost[mask] = best_c
            dp_split[mask] = best_sp
            sub_of[mask] = best_sp[2]

    steps: list[ContractionStep] = []
    next_id = n

    def emit(mask: int) -> int:
        nonlocal next_id
        if mask.bit_count() == 1:
            return mask.bit_length() - 1
        m1, m2, out_s, step_f = dp_split[mask]
        lid = emit(m1)
        rid = emit(m2)
        oid = next_id
        next_id += 1
        steps.append(ContractionStep(lid, rid, sub_of[m1], sub_of[m2], out_s, oid, step_f))
        return oid

    emit(full)
    return steps, dp_cost[full]
"""
    gold_codegen = """def _flatten(t):
    if not isinstance(t, list):
        return [float(t)]
    out = []
    for x in t:
        out.extend(_flatten(x))
    return out


def _unflatten(flat: list[float], shape: list[int]):
    if not shape:
        return round(flat[0], 6)
    if len(shape) == 1:
        return [round(v, 6) for v in flat]
    stride = 1
    for s in shape[1:]:
        stride *= s
    return [_unflatten(flat[i * stride:(i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _strides(sub: str, dims: dict[str, int]) -> list[tuple[str, int]]:
    st = []
    prod = 1
    for ch in reversed(sub):
        st.append((ch, prod))
        prod *= dims[ch]
    st.reverse()
    return st


def emit_and_run_kernel(steps, output_sub: str, dim_sizes: dict[str, int], tensors: list):
    # Generate explicit nested-loop Python source for the specialized contraction plan, then execute it
    lines = ["def run_plan(bufs):"]
    for step in steps:
        all_chars = sorted(set(step.left_sub) | set(step.right_sub))
        out_size = 1
        for ch in step.out_sub:
            out_size *= dim_sizes[ch]
        lines.append(f"    b_{step.out_id} = [0.0] * {out_size}")
        l_st = _strides(step.left_sub, dim_sizes)
        r_st = _strides(step.right_sub, dim_sizes)
        o_st = _strides(step.out_sub, dim_sizes)
        indent = "    "
        for ch in all_chars:
            lines.append(f"{indent}for i_{ch} in range({dim_sizes[ch]}):")
            indent += "    "
        l_idx = " + ".join(f"i_{c}*{s}" for c, s in l_st) if l_st else "0"
        r_idx = " + ".join(f"i_{c}*{s}" for c, s in r_st) if r_st else "0"
        o_idx = " + ".join(f"i_{c}*{s}" for c, s in o_st) if o_st else "0"
        l_ref = f"bufs[{step.left_id}]" if step.left_id < len(tensors) else f"b_{step.left_id}"
        r_ref = f"bufs[{step.right_id}]" if step.right_id < len(tensors) else f"b_{step.right_id}"
        lines.append(f"{indent}b_{step.out_id}[{o_idx}] += {l_ref}[{l_idx}] * {r_ref}[{r_idx}]")

    final_step = steps[-1]
    final_ref = f"b_{final_step.out_id}"
    if final_step.out_sub != output_sub:
        # Final transpose to exact requested output subscript order
        out_size = 1
        for ch in output_sub:
            out_size *= dim_sizes[ch]
        lines.append(f"    b_final = [0.0] * {out_size}")
        s_st = _strides(final_step.out_sub, dim_sizes)
        d_st = _strides(output_sub, dim_sizes)
        indent = "    "
        for ch in output_sub:
            lines.append(f"{indent}for i_{ch} in range({dim_sizes[ch]}):")
            indent += "    "
        s_idx = " + ".join(f"i_{c}*{s}" for c, s in s_st) if s_st else "0"
        d_idx = " + ".join(f"i_{c}*{s}" for c, s in d_st) if d_st else "0"
        lines.append(f"{indent}b_final[{d_idx}] = {final_ref}[{s_idx}]")
        lines.append("    return b_final")
    else:
        lines.append(f"    return {final_ref}")

    src = "\\n".join(lines)
    ns = {}
    exec(compile(src, "<einsum_kernel>", "exec"), ns)
    flat_in = [_flatten(t) for t in tensors]
    flat_out = ns["run_plan"](flat_in)
    out_shape = [dim_sizes[ch] for ch in output_sub]
    return {"code_lines": len(lines), "result": _unflatten(flat_out, out_shape)}
"""
    gold_main = starter_main

    def _mk_tensor(shape: list[int], seed: int):
        st = seed * 2654435761 + 17
        def build(sh):
            nonlocal st
            if not sh:
                st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
                return round(((st >> 16) % 21 - 10) * 0.25, 2)
            return [build(sh[1:]) for _ in range(sh[0])]
        return build(shape)

    def _case(expr: str, dims: dict[str, int], seed: int) -> dict[str, Any]:
        lhs = expr.split("->")[0].split(",")
        tensors = [_mk_tensor([dims[c] for c in sub], seed + i * 13) for i, sub in enumerate(lhs)]
        return {"expr": expr, "dims": dims, "tensors": tensors}

    pub_inputs = [
        _case("ab,bc,cd->ad", {"a": 6, "b": 2, "c": 7, "d": 2}, 7),
        _case("ij,jk,kl,lm->im", {"i": 5, "j": 2, "k": 6, "l": 2, "m": 4}, 19),
    ]
    priv_inputs = [
        _case("ab,bc,ca->", {"a": 5, "b": 3, "c": 4}, 31),
        _case("ab,bc,cd,de->ea", {"a": 6, "b": 2, "c": 8, "d": 2, "e": 5}, 47),
    ]
    return {
        "slug": "dgasmith/opt_einsum",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4f_einsum_codegen_py",
        "lang": "python",
        "starter": {"ast_ir.py": starter_ir, "planner.py": starter_planner, "codegen.py": starter_codegen, "main.py": starter_main},
        "gold": {"ast_ir.py": gold_ir, "planner.py": gold_planner, "codegen.py": gold_codegen, "main.py": gold_main},
        "contract": contract_py("main.py"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-file Python multi-tensor einsum contraction planner and loop-nest code generator accompanied by upstream `dgasmith/opt_einsum` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `ast_ir.py`: `ContractionStep` dataclass representing each binary tensor contraction.\n"
            "- `planner.py`: `parse_einsum(expr)` and `plan_contraction(inputs, output, dim_sizes)` returning `(steps, min_flops)` where `min_flops` is the exact minimum total scalar multiply-add count over all binary parenthesizations (where each binary contraction's cost is the product of all distinct index dimensions appearing in its two operands).\n"
            "- `codegen.py`: `emit_and_run_kernel(steps, output_sub, dim_sizes, tensors)` generating specialized nested-loop Python code for the planned tree, executing it on the tensors, and returning `{\"code_lines\": int, \"result\": nested_list_rounded_6dp}` (or scalar float rounded to 6 decimals when `output_sub == \"\"`).\n"
            "- `main.py`: reads JSON `{expr, dims, tensors}` and prints JSON `{min_flops, num_steps, code_generated, result}`.\n\n"
            "### Requirements\n"
            "- Must find the exact global minimum FLOP count across arbitrary contraction topologies (chains, cyclic traces, transposed outputs).\n"
            "- Must actually generate and execute explicit specialized nested-loop code (`code_generated == true`) producing exact results rounded to 6 decimal places."
        ),
        "think_design": "The starter uses a left-to-right contraction order (suboptimal FLOPs) and stubbed codegen. I will implement subset-based exact minimum-FLOP binary tree optimization in `planner.py` and emit explicit flat-indexed nested Python loops (plus final output permutation if needed) compiled and executed in `codegen.py`.",
        "summary": "Implemented exact minimum-FLOP binary contraction planner in `planner.py` and nested-loop code generator/executor in `codegen.py`, passing all chain, trace, and transposed einsum workloads.",
    }


# =============================================================================
# Task 31 (4g, train, Go, TransformRepoEnv): gorgonia/tensor — Contraction Schedule & Buffer Reuse
# =============================================================================

def _spec_4g_go_gorgonia() -> dict[str, Any]:
    ir_go = """package main

type ContractionOp struct {
	LeftSlot  int    // < NumInputs means input tensor, >= NumInputs means temp slot
	RightSlot int
	OutSlot   int
	LeftSub   string
	RightSub  string
	OutSub    string
	Flops     int
	OutElems  int
}

type PlanIR struct {
	Ops             []ContractionOp
	MinFlops        int
	SlotCount       int
	PeakBufferElems int
}
"""
    starter_sched = """package main

func BuildSchedule(inputs []string, output string, dims map[string]int) PlanIR {
	return PlanIR{}
}
"""
    starter_cg = """package main

func ExecutePlan(plan PlanIR, inputs [][]float64, outputSub string, dims map[string]int) []float64 {
	return []float64{}
}
"""
    starter_main = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

type reqIn struct {
	Expr    string         `json:"expr"`
	Dims    map[string]int `json:"dims"`
	Tensors [][]float64    `json:"tensors"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)
	parts := strings.Split(strings.ReplaceAll(req.Expr, " ", ""), "->")
	inputs := strings.Split(parts[0], ",")
	output := ""
	if len(parts) > 1 {
		output = parts[1]
	}
	plan := BuildSchedule(inputs, output, req.Dims)
	vals := ExecutePlan(plan, req.Tensors, output, req.Dims)
	rounded := make([]float64, len(vals))
	for i, v := range vals {
		rounded[i] = math.Round(v*1e6) / 1e6
	}
	out := map[string]any{
		"min_flops":         plan.MinFlops,
		"slot_count":        plan.SlotCount,
		"peak_buffer_elems": plan.PeakBufferElems,
		"values":            rounded,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    gold_sched = """package main

import (
	"math/bits"
	"sort"
)

func uniqueSorted(s string) string {
	seen := make(map[byte]bool)
	var arr []byte
	for i := 0; i < len(s); i++ {
		if !seen[s[i]] {
			seen[s[i]] = true
			arr = append(arr, s[i])
		}
	}
	sort.Slice(arr, func(i, j int) bool { return arr[i] < arr[j] })
	return string(arr)
}

func BuildSchedule(inputs []string, output string, dims map[string]int) PlanIR {
	n := len(inputs)
	full := (1 << n) - 1
	ext := make([]map[byte]bool, full+1)
	for m := 1; m <= full; m++ {
		s := make(map[byte]bool)
		for k := 0; k < len(output); k++ {
			s[output[k]] = true
		}
		for i := 0; i < n; i++ {
			if (m & (1 << i)) == 0 {
				for k := 0; k < len(inputs[i]); k++ {
					s[inputs[i][k]] = true
				}
			}
		}
		ext[m] = s
	}

	subOf := make([]string, full+1)
	for i := 0; i < n; i++ {
		subOf[1<<i] = inputs[i]
	}

	merge := func(m1, m2 int) (string, int, int) {
		u := uniqueSorted(subOf[m1] + subOf[m2])
		keep := ext[m1|m2]
		var outB []byte
		flops := 1
		outElems := 1
		for k := 0; k < len(u); k++ {
			ch := u[k]
			d := dims[string(ch)]
			flops *= d
			if keep[ch] {
				outB = append(outB, ch)
				outElems *= d
			}
		}
		return string(outB), flops, outElems
	}

	dpCost := make([]int, full+1)
	type splitInfo struct {
		m1, m2, flops, outElems int
		outSub                  string
	}
	dpSplit := make([]splitInfo, full+1)

	for pop := 2; pop <= n; pop++ {
		for m := 1; m <= full; m++ {
			if bits.OnesCount(uint(m)) != pop {
				continue
			}
			bestC := -1
			var bestSp splitInfo
			lsb := m & -m
			for sub := (m - 1) & m; sub > 0; sub = (sub - 1) & m {
				if (sub & lsb) == 0 {
					continue
				}
				other := m ^ sub
				outS, fl, oe := merge(sub, other)
				cand := dpCost[sub] + dpCost[other] + fl
				if bestC < 0 || cand < bestC {
					bestC = cand
					bestSp = splitInfo{m1: sub, m2: other, flops: fl, outElems: oe, outSub: outS}
				}
			}
			dpCost[m] = bestC
			dpSplit[m] = bestSp
			subOf[m] = bestSp.outSub
		}
	}

	// Emit post-order tree with immediate liveness-based buffer slot reuse!
	// Always evaluate the larger-buffer child first (Sethi-Ullman style) to minimize live temp slots.
	var ops []ContractionOp
	var freeSlots []int
	liveElems := make(map[int]int)
	nextSlot := n
	peakElems := 0

	allocSlot := func(elems int) int {
		var sl int
		if len(freeSlots) > 0 {
			sort.Ints(freeSlots)
			sl = freeSlots[0]
			freeSlots = freeSlots[1:]
		} else {
			sl = nextSlot
			nextSlot++
		}
		liveElems[sl] = elems
		tot := 0
		for _, v := range liveElems {
			tot += v
		}
		if tot > peakElems {
			peakElems = tot
		}
		return sl
	}
	releaseSlot := func(sl int) {
		if sl >= n {
			delete(liveElems, sl)
			freeSlots = append(freeSlots, sl)
		}
	}

	var emit func(m int) int
	emit = func(m int) int {
		if bits.OnesCount(uint(m)) == 1 {
			return bits.TrailingZeros(uint(m))
		}
		sp := dpSplit[m]
		a, b := sp.m1, sp.m2
		if bits.OnesCount(uint(b)) > bits.OnesCount(uint(a)) {
			a, b = b, a
		}
		ls := emit(a)
		rs := emit(b)
		oslot := allocSlot(sp.outElems)
		ops = append(ops, ContractionOp{
			LeftSlot:  ls,
			RightSlot: rs,
			OutSlot:   oslot,
			LeftSub:   subOf[a],
			RightSub:  subOf[b],
			OutSub:    sp.outSub,
			Flops:     sp.flops,
			OutElems:  sp.outElems,
		})
		releaseSlot(ls)
		releaseSlot(rs)
		return oslot
	}
	emit(full)
	return PlanIR{
		Ops:             ops,
		MinFlops:        dpCost[full],
		SlotCount:       nextSlot - n,
		PeakBufferElems: peakElems,
	}
}
"""
    gold_cg = """package main

func buildStrides(sub string, dims map[string]int) ([]byte, []int) {
	n := len(sub)
	chars := make([]byte, n)
	strides := make([]int, n)
	prod := 1
	for i := n - 1; i >= 0; i-- {
		chars[i] = sub[i]
		strides[i] = prod
		prod *= dims[string(sub[i])]
	}
	return chars, strides
}

func contractTwo(lBuf, rBuf []float64, lSub, rSub, oSub string, dims map[string]int) []float64 {
	allStr := uniqueSorted(lSub + rSub)
	k := len(allStr)
	allDims := make([]int, k)
	charIdx := make(map[byte]int, k)
	for i := 0; i < k; i++ {
		charIdx[allStr[i]] = i
		allDims[i] = dims[string(allStr[i])]
	}
	oElems := 1
	for i := 0; i < len(oSub); i++ {
		oElems *= dims[string(oSub[i])]
	}
	out := make([]float64, oElems)

	lC, lS := buildStrides(lSub, dims)
	rC, rS := buildStrides(rSub, dims)
	oC, oS := buildStrides(oSub, dims)

	lStr := make([]int, k)
	rStr := make([]int, k)
	oStr := make([]int, k)
	for i, ch := range lC { lStr[charIdx[ch]] += lS[i] }
	for i, ch := range rC { rStr[charIdx[ch]] += rS[i] }
	for i, ch := range oC { oStr[charIdx[ch]] += oS[i] }

	coords := make([]int, k)
	var rec func(depth, li, ri, oi int)
	rec = func(depth, li, ri, oi int) {
		if depth == k {
			out[oi] += lBuf[li] * rBuf[ri]
			return
		}
		lim := allDims[depth]
		dl, dr, do_ := lStr[depth], rStr[depth], oStr[depth]
		for v := 0; v < lim; v++ {
			coords[depth] = v
			rec(depth+1, li+v*dl, ri+v*dr, oi+v*do_)
		}
	}
	rec(0, 0, 0, 0)
	return out
}

func ExecutePlan(plan PlanIR, inputs [][]float64, outputSub string, dims map[string]int) []float64 {
	numIn := len(inputs)
	slots := make([][]float64, numIn+plan.SlotCount)
	for i := 0; i < numIn; i++ {
		slots[i] = inputs[i]
	}
	lastSlot := 0
	lastSub := ""
	for _, op := range plan.Ops {
		slots[op.OutSlot] = contractTwo(slots[op.LeftSlot], slots[op.RightSlot], op.LeftSub, op.RightSub, op.OutSub, dims)
		lastSlot = op.OutSlot
		lastSub = op.OutSub
	}
	res := slots[lastSlot]
	if lastSub == outputSub {
		return res
	}
	// Final transpose to requested outputSub order
	oElems := 1
	for i := 0; i < len(outputSub); i++ {
		oElems *= dims[string(outputSub[i])]
	}
	out := make([]float64, oElems)
	k := len(outputSub)
	sC, sS := buildStrides(lastSub, dims)
	dC, dS := buildStrides(outputSub, dims)
	cIdx := make(map[byte]int, k)
	allDims := make([]int, k)
	for i := 0; i < k; i++ {
		cIdx[outputSub[i]] = i
		allDims[i] = dims[string(outputSub[i])]
	}
	sStr := make([]int, k)
	dStr := make([]int, k)
	for i, ch := range sC { sStr[cIdx[ch]] += sS[i] }
	for i, ch := range dC { dStr[cIdx[ch]] += dS[i] }
	var rec func(depth, si, di int)
	rec = func(depth, si, di int) {
		if depth == k {
			out[di] = res[si]
			return
		}
		for v := 0; v < allDims[depth]; v++ {
			rec(depth+1, si+v*sStr[depth], di+v*dStr[depth])
		}
	}
	rec(0, 0, 0)
	return out
}
"""
    gold_main = starter_main

    def _mk_flat(n_elems: int, seed: int) -> list[float]:
        st = seed * 2654435761 + 29
        out = []
        for _ in range(n_elems):
            st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
            out.append(round(((st >> 16) % 17 - 8) * 0.25, 2))
        return out

    def _gcase(expr: str, dims: dict[str, int], seed: int) -> dict[str, Any]:
        lhs = expr.split("->")[0].split(",")
        tensors = []
        for i, sub in enumerate(lhs):
            sz = 1
            for c in sub:
                sz *= dims[c]
            tensors.append(_mk_flat(sz, seed + i * 19))
        return {"expr": expr, "dims": dims, "tensors": tensors}

    pub_inputs = [
        _gcase("ab,bc,cd,de->ae", {"a": 5, "b": 2, "c": 6, "d": 2, "e": 4}, 7),
        _gcase("ab,bc,cd->da", {"a": 6, "b": 2, "c": 7, "d": 2}, 19),
    ]
    priv_inputs = [
        _gcase("ab,bc,cd,de,ef->af", {"a": 4, "b": 2, "c": 6, "d": 2, "e": 5, "f": 2}, 31),
        _gcase("ij,jk,ki->", {"i": 5, "j": 4, "k": 3}, 47),
    ]
    return {
        "slug": "gorgonia/tensor",
        "lic": "Apache-2.0",
        "split": "train",
        "subtrack": "4g_tensor_sched_go",
        "lang": "go",
        "starter": {"ir.go": ir_go, "schedule.go": starter_sched, "codegen.go": starter_cg, "main.go": starter_main},
        "gold": {"ir.go": ir_go, "schedule.go": gold_sched, "codegen.go": gold_cg, "main.go": gold_main},
        "contract": contract_go("main.go"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-file Go tensor contraction scheduler and buffer-reuse code generator accompanied by upstream `gorgonia/tensor` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `ir.go`: `ContractionOp` and `PlanIR{Ops, MinFlops, SlotCount, PeakBufferElems}`.\n"
            "- `schedule.go`: `BuildSchedule(inputs []string, output string, dims map[string]int) PlanIR` finding the exact minimum-FLOP binary contraction tree AND assigning temporary intermediate outputs to reusable buffer slots (releasing dead slots immediately after use, evaluating larger subtrees first to minimize `SlotCount` and `PeakBufferElems`).\n"
            "- `codegen.go`: `ExecutePlan(plan PlanIR, inputs [][]float64, outputSub string, dims map[string]int) []float64` executing the scheduled IR with strided loops and any final output axis transpose.\n"
            "- `main.go`: reads JSON `{expr, dims, tensors}` and prints JSON `{min_flops, slot_count, peak_buffer_elems, values}` (rounded to 6 decimals).\n\n"
            "### Requirements\n"
            "- Exact minimum `min_flops`, exact minimal buffer slot reuse (`slot_count`, `peak_buffer_elems`), and exact numerical contraction results across chain, trace, and transposed workloads."
        ),
        "think_design": "I will implement exact subset-based minimum-FLOP contraction planning with post-order liveness slot reuse in `schedule.go`, and a strided-index contraction + transpose IR executor in `codegen.go`.",
        "summary": "Implemented minimum-FLOP contraction planning with liveness buffer-slot reuse in `schedule.go` and strided-loop IR execution in `codegen.go`, passing all public and private tensor workloads.",
    }


# =============================================================================
# Task 32 (4h, dev, Rust, TransformRepoEnv): jcmgray/cotengra — Einsum Specializer (Static ELF)
# =============================================================================

def _spec_4h_rust_cotengra() -> dict[str, Any]:
    expr_rs = """use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct EinsumSpec {
    pub inputs: Vec<String>,
    pub output: String,
    pub dims: BTreeMap<char, usize>,
}

#[derive(Clone, Debug)]
pub struct KernelStep {
    pub left_id: usize,
    pub right_id: usize,
    pub out_id: usize,
    pub left_sub: String,
    pub right_sub: String,
    pub out_sub: String,
    pub flops: usize,
}
"""
    starter_cost = """use crate::expr::{EinsumSpec, KernelStep};

pub fn compile_optimal_plan(_spec: &EinsumSpec) -> (Vec<KernelStep>, usize) {
    (Vec::new(), 0)
}
"""
    starter_exec = """use crate::expr::{EinsumSpec, KernelStep};

pub fn run_kernel_steps(_spec: &EinsumSpec, _steps: &[KernelStep], _tensors: &[Vec<f64>]) -> Vec<f64> {
    Vec::new()
}
"""
    starter_main = """mod expr;
mod cost;
mod exec;

use expr::EinsumSpec;
use std::collections::BTreeMap;
use std::io::Read;

// Minimal line-oriented parser:
// Line 1: expr (e.g. ab,bc,cd->ad)
// Line 2: dims (e.g. a=5 b=2 c=6 d=2)
// Lines 3..: one flat whitespace-separated float tensor per input
fn main() {
    let mut raw = String::new();
    let _ = std::io::stdin().read_to_string(&mut raw);
    let mut lines = raw.lines().map(|l| l.trim()).filter(|l| !l.is_empty());
    let expr_line = lines.next().unwrap_or("");
    let dim_line = lines.next().unwrap_or("");

    let mut sp = expr_line.split("->");
    let lhs = sp.next().unwrap_or("");
    let output = sp.next().unwrap_or("").to_string();
    let inputs: Vec<String> = lhs.split(',').map(|s| s.trim().to_string()).collect();

    let mut dims = BTreeMap::new();
    for tok in dim_line.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            if let (Some(ch), Ok(sz)) = (k.chars().next(), v.parse::<usize>()) {
                dims.insert(ch, sz);
            }
        }
    }
    let mut tensors = Vec::new();
    for line in lines {
        let vals: Vec<f64> = line.split_whitespace().filter_map(|t| t.parse::<f64>().ok()).collect();
        tensors.push(vals);
    }

    let spec = EinsumSpec { inputs, output, dims };
    let (steps, min_flops) = cost::compile_optimal_plan(&spec);
    let out_vals = exec::run_kernel_steps(&spec, &steps, &tensors);
    let out_shape: Vec<usize> = spec.output.chars().map(|c| *spec.dims.get(&c).unwrap_or(&1)).collect();

    print!("{{\\"min_flops\\":{},\\"num_steps\\":{},\\"output_shape\\":[", min_flops, steps.len());
    for (i, d) in out_shape.iter().enumerate() {
        print!("{}{}", if i > 0 { "," } else { "" }, d);
    }
    print!("],\\"values\\":[");
    for (i, v) in out_vals.iter().enumerate() {
        let rv = (v * 1e6).round() / 1e6;
        let rv = if rv == 0.0 { 0.0 } else { rv };
        print!("{}{:.6}", if i > 0 { "," } else { "" }, rv);
    }
    println!("]}}");
}
"""
    gold_cost = """use crate::expr::{EinsumSpec, KernelStep};
use std::collections::BTreeSet;

fn unique_sorted(s: &str) -> String {
    let set: BTreeSet<char> = s.chars().collect();
    set.into_iter().collect()
}

pub fn compile_optimal_plan(spec: &EinsumSpec) -> (Vec<KernelStep>, usize) {
    let n = spec.inputs.len();
    let full = (1usize << n) - 1;
    let mut ext: Vec<BTreeSet<char>> = vec![BTreeSet::new(); full + 1];
    for m in 1..=full {
        let mut s: BTreeSet<char> = spec.output.chars().collect();
        for i in 0..n {
            if (m & (1 << i)) == 0 {
                for ch in spec.inputs[i].chars() {
                    s.insert(ch);
                }
            }
        }
        ext[m] = s;
    }
    let mut sub_of: Vec<String> = vec![String::new(); full + 1];
    for i in 0..n {
        sub_of[1 << i] = spec.inputs[i].clone();
    }

    let mut dp_cost = vec![usize::MAX; full + 1];
    let mut dp_split: Vec<(usize, usize, String, usize)> = vec![(0, 0, String::new(), 0); full + 1];
    for i in 0..n {
        dp_cost[1 << i] = 0;
    }

    for pop in 2..=n {
        for m in 1..=full {
            if m.count_ones() as usize != pop {
                continue;
            }
            let lsb = m & (!m + 1);
            let mut sub = (m - 1) & m;
            while sub > 0 {
                if (sub & lsb) != 0 {
                    let other = m ^ sub;
                    let comb = unique_sorted(&format!("{}{}", sub_of[sub], sub_of[other]));
                    let mut out_s = String::new();
                    let mut flops = 1usize;
                    for ch in comb.chars() {
                        flops *= spec.dims[&ch];
                        if ext[m].contains(&ch) {
                            out_s.push(ch);
                        }
                    }
                    let cand = dp_cost[sub] + dp_cost[other] + flops;
                    if cand < dp_cost[m] {
                        dp_cost[m] = cand;
                        dp_split[m] = (sub, other, out_s, flops);
                    }
                }
                sub = (sub - 1) & m;
            }
            sub_of[m] = dp_split[m].2.clone();
        }
    }

    let mut steps = Vec::new();
    let mut next_id = n;
    fn emit(
        m: usize,
        dp_split: &[(usize, usize, String, usize)],
        sub_of: &[String],
        steps: &mut Vec<KernelStep>,
        next_id: &mut usize,
    ) -> usize {
        if m.count_ones() == 1 {
            return m.trailing_zeros() as usize;
        }
        let (m1, m2, ref out_s, flops) = dp_split[m];
        let lid = emit(m1, dp_split, sub_of, steps, next_id);
        let rid = emit(m2, dp_split, sub_of, steps, next_id);
        let oid = *next_id;
        *next_id += 1;
        steps.push(KernelStep {
            left_id: lid,
            right_id: rid,
            out_id: oid,
            left_sub: sub_of[m1].clone(),
            right_sub: sub_of[m2].clone(),
            out_sub: out_s.clone(),
            flops,
        });
        oid
    }
    emit(full, &dp_split, &sub_of, &mut steps, &mut next_id);
    (steps, dp_cost[full])
}
"""
    gold_exec = """use crate::expr::{EinsumSpec, KernelStep};
use std::collections::{BTreeMap, BTreeSet};

fn strides_for(sub: &str, dims: &BTreeMap<char, usize>) -> Vec<(char, usize)> {
    let chars: Vec<char> = sub.chars().collect();
    let mut out = vec![(' ', 0usize); chars.len()];
    let mut prod = 1usize;
    for i in (0..chars.len()).rev() {
        out[i] = (chars[i], prod);
        prod *= dims[&chars[i]];
    }
    out
}

fn contract_step(lbuf: &[f64], rbuf: &[f64], step: &KernelStep, dims: &BTreeMap<char, usize>) -> Vec<f64> {
    let mut all_set: BTreeSet<char> = step.left_sub.chars().collect();
    for ch in step.right_sub.chars() {
        all_set.insert(ch);
    }
    let all_chars: Vec<char> = all_set.into_iter().collect();
    let k = all_chars.len();
    let all_dims: Vec<usize> = all_chars.iter().map(|c| dims[c]).collect();
    let mut cidx = BTreeMap::new();
    for (i, &c) in all_chars.iter().enumerate() {
        cidx.insert(c, i);
    }
    let out_elems: usize = step.out_sub.chars().map(|c| dims[&c]).product();
    let mut out = vec![0.0f64; out_elems.max(1)];

    let mut lstr = vec![0usize; k];
    let mut rstr = vec![0usize; k];
    let mut ostr = vec![0usize; k];
    for (c, s) in strides_for(&step.left_sub, dims) { lstr[cidx[&c]] += s; }
    for (c, s) in strides_for(&step.right_sub, dims) { rstr[cidx[&c]] += s; }
    for (c, s) in strides_for(&step.out_sub, dims) { ostr[cidx[&c]] += s; }

    fn rec(
        depth: usize, li: usize, ri: usize, oi: usize,
        all_dims: &[usize], lstr: &[usize], rstr: &[usize], ostr: &[usize],
        lbuf: &[f64], rbuf: &[f64], out: &mut [f64],
    ) {
        if depth == all_dims.len() {
            out[oi] += lbuf[li] * rbuf[ri];
            return;
        }
        let lim = all_dims[depth];
        let (dl, dr, do_) = (lstr[depth], rstr[depth], ostr[depth]);
        for v in 0..lim {
            rec(depth + 1, li + v * dl, ri + v * dr, oi + v * do_, all_dims, lstr, rstr, ostr, lbuf, rbuf, out);
        }
    }
    rec(0, 0, 0, 0, &all_dims, &lstr, &rstr, &ostr, lbuf, rbuf, &mut out);
    out
}

pub fn run_kernel_steps(spec: &EinsumSpec, steps: &[KernelStep], tensors: &[Vec<f64>]) -> Vec<f64> {
    let mut bufs: Vec<Vec<f64>> = tensors.to_vec();
    for step in steps {
        let res = contract_step(&bufs[step.left_id], &bufs[step.right_id], step, &spec.dims);
        if bufs.len() <= step.out_id {
            bufs.resize(step.out_id + 1, Vec::new());
        }
        bufs[step.out_id] = res;
    }
    let last = steps.last().unwrap();
    let res = &bufs[last.out_id];
    if last.out_sub == spec.output {
        return res.clone();
    }
    let out_elems: usize = spec.output.chars().map(|c| spec.dims[&c]).product();
    let mut out = vec![0.0f64; out_elems.max(1)];
    let all_chars: Vec<char> = spec.output.chars().collect();
    let k = all_chars.len();
    let all_dims: Vec<usize> = all_chars.iter().map(|c| spec.dims[c]).collect();
    let mut cidx = BTreeMap::new();
    for (i, &c) in all_chars.iter().enumerate() { cidx.insert(c, i); }
    let mut sstr = vec![0usize; k];
    let mut dstr = vec![0usize; k];
    for (c, s) in strides_for(&last.out_sub, &spec.dims) { sstr[cidx[&c]] += s; }
    for (c, s) in strides_for(&spec.output, &spec.dims) { dstr[cidx[&c]] += s; }
    fn trec(depth: usize, si: usize, di: usize, all_dims: &[usize], sstr: &[usize], dstr: &[usize], src: &[f64], dst: &mut [f64]) {
        if depth == all_dims.len() { dst[di] = src[si]; return; }
        for v in 0..all_dims[depth] {
            trec(depth + 1, si + v * sstr[depth], di + v * dstr[depth], all_dims, sstr, dstr, src, dst);
        }
    }
    trec(0, 0, 0, &all_dims, &sstr, &dstr, res, &mut out);
    out
}
"""
    gold_main = starter_main

    def _mk_rcase(expr: str, dims: dict[str, int], seed: int) -> str:
        lines = [expr, " ".join(f"{k}={v}" for k, v in dims.items())]
        st = seed * 2654435761 + 43
        for sub in expr.split("->")[0].split(","):
            sz = 1
            for c in sub:
                sz *= dims[c]
            vals = []
            for _ in range(sz):
                st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
                vals.append(f"{(((st >> 16) % 17) - 8) * 0.25:.2f}")
            lines.append(" ".join(vals))
        return "\n".join(lines) + "\n"

    pub_inputs = [
        _mk_rcase("ab,bc,cd->ad", {"a": 5, "b": 2, "c": 7, "d": 2}, 7),
        _mk_rcase("ab,bc,cd,de->ea", {"a": 6, "b": 2, "c": 5, "d": 2, "e": 4}, 19),
    ]
    priv_inputs = [
        _mk_rcase("ij,jk,kl,lm->im", {"i": 4, "j": 2, "k": 6, "l": 2, "m": 5}, 31),
        _mk_rcase("ab,bc,ca->", {"a": 4, "b": 5, "c": 3}, 47),
    ]
    return {
        "slug": "jcmgray/cotengra",
        "lic": "Apache-2.0",
        "split": "dev",
        "subtrack": "4h_einsum_specializer_rust",
        "lang": "rust",
        "raw_stdin": True,
        "starter": {"expr.rs": expr_rs, "cost.rs": starter_cost, "exec.rs": starter_exec, "main.rs": starter_main},
        "gold": {"expr.rs": expr_rs, "cost.rs": gold_cost, "exec.rs": gold_exec, "main.rs": gold_main},
        "contract": contract_rust("main.rs"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-file Rust static-shape einsum contraction planner and specialized tensor kernel executor (static ELF) accompanied by upstream `jcmgray/cotengra` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `expr.rs`: `EinsumSpec` and `KernelStep`.\n"
            "- `cost.rs`: `pub fn compile_optimal_plan(spec: &EinsumSpec) -> (Vec<KernelStep>, usize)` returning the exact minimum-FLOP binary contraction tree and its scalar multiply-add count.\n"
            "- `exec.rs`: `pub fn run_kernel_steps(spec: &EinsumSpec, steps: &[KernelStep], tensors: &[Vec<f64>]) -> Vec<f64>` executing the specialized strided-index contraction steps and any final axis transpose.\n"
            "- `main.rs`: parses the line-oriented einsum specification + tensors from stdin and emits JSON `{min_flops, num_steps, output_shape, values}`.\n\n"
            "### Requirements\n"
            "- Exact minimum `min_flops` across chains, traces, and transposed outputs.\n"
            "- Exact floating-point outputs rounded to 6 decimal places."
        ),
        "think_design": "I will implement exact subset-based minimum-FLOP binary tree compilation in `cost.rs` and strided-index recursive loop-nest execution with final axis transposition in `exec.rs`.",
        "summary": "Implemented exact minimum-FLOP einsum planner in `cost.rs` and specialized strided tensor executor in `exec.rs`, passing all static-ELF contraction workloads.",
    }


def mine_track4(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    num_builders = [
        _spec_4a_c_plasma,
        _spec_4b_cpp_slate,
        _spec_4c_rust_ndarray,
        _spec_4d_c_flash,
        _spec_4e_cpp_blis,
    ]
    tr_builders = [
        _spec_4f_py_opt_einsum,
        _spec_4g_go_gorgonia,
        _spec_4h_rust_cotengra,
    ]
    records: list[dict[str, Any]] = []
    idx = 0
    for fn in num_builders:
        idx += 1
        rec = build_numerical_record(
            sp=fn(),
            track_name=TRACK4_NAME,
            track_tag="t4",
            idx=idx,
            total_in_track=8,
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    for fn in tr_builders:
        idx += 1
        rec = build_transform_record(
            sp=fn(),
            track_name=TRACK4_NAME,
            track_tag="t4",
            idx=idx,
            total_in_track=8,
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    return records
