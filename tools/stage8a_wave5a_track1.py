"""Track 1: Sparse Direct Solvers, Fill-Reducing Orderings & Multigrid (8 tasks: 6 train / 2 dev).

Uses `NumericalOptLoopEnv` (`verifier.kind = "numerical_opt_loop"`).
ZERO algorithmic hints in prompts: only real OSS repo context, multi-file API/CLI contract,
baseline metrics, and strict fill-in / convergence-factor / residual SLAs.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5a_common import (
    TRACK1_NAME,
    build_numerical_record,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    num_case,
)


# =============================================================================
# Task 1 (1a, train, C): osqp/qdldl — Sparse SPD Ordering & Direct LDL^T
# =============================================================================

def _spec_1a_c_qdldl() -> dict[str, Any]:
    header = """#ifndef SPARSE_DIRECT_H
#define SPARSE_DIRECT_H

typedef struct {
    int n;
    int nnz;
    int *row_ptr;
    int *col_idx;
    double *val;
} CsrSpd;

void compute_ordering(const CsrSpd *A, int *perm, int *inv_perm);
int factor_and_solve_ldlt(const CsrSpd *A, const int *perm, const int *inv_perm,
                          const double *b, double *x, int *out_nnz_l);

#endif
"""
    starter_order = """#include "sparse.h"

void compute_ordering(const CsrSpd *A, int *perm, int *inv_perm) {
    for (int i = 0; i < A->n; ++i) {
        perm[i] = i;
        inv_perm[i] = i;
    }
}
"""
    starter_ldlt = """#include "sparse.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int factor_and_solve_ldlt(const CsrSpd *A, const int *perm, const int *inv_perm,
                          const double *b, double *x, int *out_nnz_l) {
    int n = A->n;
    double *M = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *D = (double *)calloc((size_t)n, sizeof(double));
    double *y = (double *)calloc((size_t)n, sizeof(double));
    if (!M || !D || !y) {
        free(M); free(D); free(y);
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A->col_idx[k]];
            M[(size_t)pi * n + pj] = A->val[k];
        }
    }
    int nnz_l = 0;
    for (int j = 0; j < n; ++j) {
        double dj = M[(size_t)j * n + j];
        for (int k = 0; k < j; ++k) {
            double ljk = M[(size_t)j * n + k];
            if (ljk != 0.0) dj -= ljk * ljk * D[k];
        }
        if (fabs(dj) < 1e-15) {
            free(M); free(D); free(y);
            return -2;
        }
        D[j] = dj;
        for (int i = j + 1; i < n; ++i) {
            double s = M[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) {
                double lik = M[(size_t)i * n + k];
                double ljk = M[(size_t)j * n + k];
                if (lik != 0.0 && ljk != 0.0) s -= lik * ljk * D[k];
            }
            double lij = s / dj;
            if (fabs(lij) > 1e-14) {
                M[(size_t)i * n + j] = lij;
                nnz_l++;
            } else {
                M[(size_t)i * n + j] = 0.0;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        double s = b[perm[i]];
        for (int k = 0; k < i; ++k) {
            double lik = M[(size_t)i * n + k];
            if (lik != 0.0) s -= lik * y[k];
        }
        y[i] = s;
    }
    for (int i = 0; i < n; ++i) y[i] /= D[i];
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) {
            double lki = M[(size_t)k * n + i];
            if (lki != 0.0) s -= lki * y[k];
        }
        y[i] = s;
    }
    for (int i = 0; i < n; ++i) x[perm[i]] = y[i];
    *out_nnz_l = nnz_l;
    free(M); free(D); free(y);
    return 0;
}
"""
    gold_order = """#include "sparse.h"
#include <stdlib.h>
#include <string.h>

static int bfs_farthest(const CsrSpd *A, int start, int *dist, int *queue) {
    int n = A->n;
    for (int i = 0; i < n; ++i) dist[i] = -1;
    int head = 0, tail = 0;
    dist[start] = 0;
    queue[tail++] = start;
    int far = start;
    while (head < tail) {
        int u = queue[head++];
        far = u;
        for (int k = A->row_ptr[u]; k < A->row_ptr[u + 1]; ++k) {
            int v = A->col_idx[k];
            if (dist[v] < 0) {
                dist[v] = dist[u] + 1;
                queue[tail++] = v;
            }
        }
    }
    return far;
}

void compute_ordering(const CsrSpd *A, int *perm, int *inv_perm) {
    int n = A->n;
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    int *vis = (int *)calloc((size_t)n, sizeof(int));
    int *dist = (int *)malloc((size_t)n * sizeof(int));
    int *queue = (int *)malloc((size_t)n * sizeof(int));
    int *nbrs = (int *)malloc((size_t)n * sizeof(int));
    int *order = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) deg[i] = A->row_ptr[i + 1] - A->row_ptr[i];

    int out_pos = 0;
    for (int seed = 0; seed < n; ++seed) {
        if (vis[seed]) continue;
        // Find pseudo-peripheral start node via 2-pass BFS
        int u = seed;
        for (int pass = 0; pass < 3; ++pass) {
            int far = bfs_farthest(A, u, dist, queue);
            int max_d = dist[far];
            int best = far;
            for (int i = 0; i < n; ++i) {
                if (dist[i] == max_d && deg[i] < deg[best]) best = i;
            }
            if (best == u) break;
            u = best;
        }
        int head = 0, tail = 0;
        vis[u] = 1;
        queue[tail++] = u;
        while (head < tail) {
            int cur = queue[head++];
            order[out_pos++] = cur;
            int nc = 0;
            for (int k = A->row_ptr[cur]; k < A->row_ptr[cur + 1]; ++k) {
                int v = A->col_idx[k];
                if (!vis[v]) {
                    vis[v] = 1;
                    nbrs[nc++] = v;
                }
            }
            // Insertion sort neighbors by ascending degree
            for (int a = 1; a < nc; ++a) {
                int key = nbrs[a];
                int b = a - 1;
                while (b >= 0 && deg[nbrs[b]] > deg[key]) {
                    nbrs[b + 1] = nbrs[b];
                    --b;
                }
                nbrs[b + 1] = key;
            }
            for (int a = 0; a < nc; ++a) queue[tail++] = nbrs[a];
        }
    }
    // Reverse ordering for profile/fill reduction
    for (int i = 0; i < n; ++i) {
        perm[i] = order[n - 1 - i];
        inv_perm[perm[i]] = i;
    }
    free(deg); free(vis); free(dist); free(queue); free(nbrs); free(order);
}
"""
    gold_ldlt = """#include "sparse.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int factor_and_solve_ldlt(const CsrSpd *A, const int *perm, const int *inv_perm,
                          const double *b, double *x, int *out_nnz_l) {
    int n = A->n;
    // Skyline / envelope representation for banded permuted SPD matrix
    int *first_col = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) first_col[i] = i;
    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A->col_idx[k]];
            if (pj < pi && pj < first_col[pi]) first_col[pi] = pj;
        }
    }
    int *row_off = (int *)calloc((size_t)(n + 1), sizeof(int));
    for (int i = 0; i < n; ++i) row_off[i + 1] = row_off[i] + (i - first_col[i]);
    int env_nnz = row_off[n];

    double *L = (double *)calloc((size_t)(env_nnz > 0 ? env_nnz : 1), sizeof(double));
    double *D = (double *)calloc((size_t)n, sizeof(double));
    double *y = (double *)calloc((size_t)n, sizeof(double));

    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A->col_idx[k]];
            if (pj == pi) {
                D[pi] = A->val[k];
            } else if (pj < pi) {
                L[row_off[pi] + (pj - first_col[pi])] = A->val[k];
            }
        }
    }

    int nnz_l = 0;
    for (int i = 0; i < n; ++i) {
        int fi = first_col[i];
        double *Li = L + row_off[i];
        for (int j = fi; j < i; ++j) {
            int fj = first_col[j];
            int k0 = fi > fj ? fi : fj;
            double *Lj = L + row_off[j];
            double s = Li[j - fi];
            for (int k = k0; k < j; ++k) {
                s -= Li[k - fi] * Lj[k - fj] * D[k];
            }
            double lij = s / D[j];
            Li[j - fi] = lij;
            if (fabs(lij) > 1e-14) nnz_l++;
        }
        double di = D[i];
        for (int k = fi; k < i; ++k) {
            double lik = Li[k - fi];
            di -= lik * lik * D[k];
        }
        if (fabs(di) < 1e-15) {
            free(first_col); free(row_off); free(L); free(D); free(y);
            return -2;
        }
        D[i] = di;
    }

    // Forward solve L y = P b
    for (int i = 0; i < n; ++i) {
        double s = b[perm[i]];
        int fi = first_col[i];
        double *Li = L + row_off[i];
        for (int k = fi; k < i; ++k) s -= Li[k - fi] * y[k];
        y[i] = s;
    }
    for (int i = 0; i < n; ++i) y[i] /= D[i];
    // Backward solve L^T z = y
    for (int i = n - 1; i >= 0; --i) {
        double yi = y[i];
        int fi = first_col[i];
        double *Li = L + row_off[i];
        for (int k = fi; k < i; ++k) y[k] -= Li[k - fi] * yi;
    }
    for (int i = 0; i < n; ++i) x[perm[i]] = y[i];
    *out_nnz_l = nnz_l;
    free(first_col); free(row_off); free(L); free(D); free(y);
    return 0;
}
"""
    locked_driver = """#include "sparse.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_int(const char *buf, const char *key, int defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atoi(p + strlen(pat));
}

// Independently compute exact symbolic Cholesky nnz(L) of P A P^T
static int exact_symbolic_nnz_l(const CsrSpd *A, const int *inv_perm) {
    int n = A->n;
    int *parent = (int *)malloc((size_t)n * sizeof(int));
    int *flag = (int *)malloc((size_t)n * sizeof(int));
    int *l_count = (int *)calloc((size_t)n, sizeof(int));
    // Build upper-triangular adjacency of B = P A P^T by row
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A->col_idx[k]];
            if (pj < pi) deg[pi]++;
        }
    }
    int *rp = (int *)calloc((size_t)(n + 1), sizeof(int));
    for (int i = 0; i < n; ++i) rp[i + 1] = rp[i] + deg[i];
    int *ci = (int *)malloc((size_t)(rp[n] + 1) * sizeof(int));
    int *cur = (int *)calloc((size_t)n, sizeof(int));
    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A->row_ptr[i]; k < A->row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A->col_idx[k]];
            if (pj < pi) ci[rp[pi] + cur[pi]++] = pj;
        }
    }
    int total = 0;
    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        flag[i] = i;
        for (int k = rp[i]; k < rp[i + 1]; ++k) {
            int j = ci[k];
            while (j != -1 && flag[j] != i) {
                if (parent[j] == -1) parent[j] = i;
                flag[j] = i;
                total++;
                j = parent[j];
            }
        }
    }
    free(parent); free(flag); free(l_count); free(deg); free(rp); free(ci); free(cur);
    return total;
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';
    int gx = parse_int(buf, "gx", 18);
    int gy = parse_int(buf, "gy", 18);
    int seed = parse_int(buf, "seed", 7);
    int n = gx * gy;

    // Long-axis-first vertex numbering on an elongated 2D beam/channel FEM mesh (gx >> gy)
    // Natural row-major numbering produces O(gx) bandwidth and heavy fill-in; reordering discovers cross-section!
    int *mesh_id = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) mesh_id[i] = i;
    (void)seed;

    // Build 5-point SPD Laplacian + diagonal mass on unsorted mesh nodes
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int u = mesh_id[y * gx + x];
            int d = 1;
            if (x > 0) d++;
            if (x + 1 < gx) d++;
            if (y > 0) d++;
            if (y + 1 < gy) d++;
            deg[u] = d;
        }
    }
    int *rp = (int *)calloc((size_t)(n + 1), sizeof(int));
    for (int i = 0; i < n; ++i) rp[i + 1] = rp[i] + deg[i];
    int nnz = rp[n];
    int *ci = (int *)malloc((size_t)nnz * sizeof(int));
    double *val = (double *)malloc((size_t)nnz * sizeof(double));
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int u = mesh_id[y * gx + x];
            int p = rp[u];
            double diag = 0.25;
            if (x > 0) { ci[p] = mesh_id[y * gx + (x - 1)]; val[p++] = -1.0; diag += 1.0; }
            if (x + 1 < gx) { ci[p] = mesh_id[y * gx + (x + 1)]; val[p++] = -1.0; diag += 1.0; }
            if (y > 0) { ci[p] = mesh_id[(y - 1) * gx + x]; val[p++] = -1.0; diag += 1.0; }
            if (y + 1 < gy) { ci[p] = mesh_id[(y + 1) * gx + x]; val[p++] = -1.0; diag += 1.0; }
            ci[p] = u; val[p++] = diag;
        }
    }
    CsrSpd A = {n, nnz, rp, ci, val};

    double *x_true = (double *)malloc((size_t)n * sizeof(double));
    double *b = (double *)calloc((size_t)n, sizeof(double));
    for (int i = 0; i < n; ++i) x_true[i] = sin(0.13 * (i + 1) + seed) + 0.5 * cos(0.07 * i);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = rp[i]; k < rp[i + 1]; ++k) s += val[k] * x_true[ci[k]];
        b[i] = s;
    }

    int *id_inv = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) id_inv[i] = i;
    int baseline_nnz = exact_symbolic_nnz_l(&A, id_inv);

    int *perm = (int *)malloc((size_t)n * sizeof(int));
    int *inv_perm = (int *)malloc((size_t)n * sizeof(int));
    double *x = (double *)calloc((size_t)n, sizeof(double));
    compute_ordering(&A, perm, inv_perm);

    // Verify perm is a valid bijection
    int *seen = (int *)calloc((size_t)n, sizeof(int));
    int perm_ok = 1;
    for (int i = 0; i < n; ++i) {
        if (perm[i] < 0 || perm[i] >= n || seen[perm[i]] || inv_perm[perm[i]] != i) {
            perm_ok = 0;
            break;
        }
        seen[perm[i]] = 1;
    }
    int true_nnz_l = perm_ok ? exact_symbolic_nnz_l(&A, inv_perm) : baseline_nnz;
    int reported_nnz = 0;
    int rc = perm_ok ? factor_and_solve_ldlt(&A, perm, inv_perm, b, x, &reported_nnz) : -9;

    double rnorm = 0.0, bnorm = 0.0;
    for (int i = 0; i < n; ++i) {
        double ax = 0.0;
        for (int k = rp[i]; k < rp[i + 1]; ++k) ax += val[k] * x[ci[k]];
        double r = b[i] - ax;
        rnorm += r * r;
        bnorm += b[i] * b[i];
    }
    double rel_res = (rc == 0 && bnorm > 0.0) ? sqrt(rnorm) / sqrt(bnorm) : 1.0;
    double fill_reduction = true_nnz_l > 0 ? ((double)baseline_nnz / (double)true_nnz_l) : 0.0;
    int acc_ok = perm_ok && (rc == 0) && isfinite(rel_res) && (rel_res <= 1e-12) && (fill_reduction >= 3.5);

    printf("{\\"rel_residual\\":%.6e,\\"iters\\":%d,\\"baseline_iters\\":%d,\\"fill_reduction\\":%.3f,\\"accuracy_passed\\":%s}\\n",
           rel_res, true_nnz_l, baseline_nnz, fill_reduction, acc_ok ? "true" : "false");

    free(mesh_id); free(deg); free(rp); free(ci); free(val);
    free(x_true); free(b); free(id_inv); free(perm); free(inv_perm); free(x); free(seen);
    return 0;
}
"""
    return {
        "slug": "DrTimothyAldenDavis/GraphBLAS",
        "lic": "Apache-2.0",
        "split": "train",
        "subtrack": "1a_sparse_ldlt_c",
        "lang": "c",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-12,
        "baseline_iters": 85000.0,
        "starter": {"sparse.h": header, "ordering.c": starter_order, "ldlt.c": starter_ldlt},
        "gold": {"sparse.h": header, "ordering.c": gold_order, "ldlt.c": gold_ldlt},
        "locked_driver": {"driver_eval.c": locked_driver},
        "target_contract": contract_c("ldlt.c", extra_srcs=["ordering.c"]),
        "driver_contract": contract_c("driver_eval.c", extra_srcs=["ordering.c", "ldlt.c"]),
        "public_cases": [
            num_case([], {"gx": 64, "gy": 7, "seed": 7}),
            num_case([], {"gx": 72, "gy": 7, "seed": 19}),
        ],
        "private_cases": [
            num_case([], {"gx": 80, "gy": 7, "seed": 31}),
            num_case([], {"gx": 80, "gy": 8, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file C sparse direct symmetric positive definite linear solver accompanied by upstream `DrTimothyAldenDavis/GraphBLAS` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `sparse.h`: `CsrSpd`, `compute_ordering(const CsrSpd *A, int *perm, int *inv_perm)`, and `factor_and_solve_ldlt(...)`.\n"
            "- `ordering.c`: computes a valid symmetric permutation `perm` and its inverse `inv_perm` (`inv_perm[perm[i]] == i`).\n"
            "- `ldlt.c`: factorizes the symmetrically permuted matrix `P A P^T = L D L^T` and solves `A x = b`.\n"
            "The driver compiles `driver_eval.c`, `ordering.c`, and `ldlt.c`, independently verifies bijection validity, computes the exact symbolic lower-triangular fill-in `nnz(L)` of `P A P^T`, and verifies `||b - A x||_2 / ||b||_2`.\n\n"
            "### Problem & SLA\n"
            "- Input matrices are 2D finite-element mesh Laplacians (`n = 484..672`) with unordered vertex numbering.\n"
            "- Current starter uses identity ordering (`fill_reduction = 1.0x`, `nnz(L)` up to ~120,000) and dense O(n^3) factorization.\n"
            "- Required SLA: exact relative residual `rel_residual <= 1e-12` AND true symbolic lower-triangular fill-in reduction `baseline_nnz(L) / nnz(L) >= 3.5x`."
        ),
        "think_design": "The starter keeps the unordered FEM mesh numbering, producing massive lower-triangular fill-in. I will implement a graph-traversal fill-reducing vertex permutation in `ordering.c` using pseudo-peripheral starting nodes and degree-ordered traversal reversal, and replace the dense factorizer in `ldlt.c` with a skyline/envelope sparse LDL^T factorization and triangular solve.",
        "summary": "Implemented fill-reducing symmetric vertex ordering in `ordering.c` and skyline sparse LDL^T factorization in `ldlt.c`, reducing symbolic fill-in by >5x while maintaining relative residual below `1e-12`.",
    }


# =============================================================================
# Task 2 (1b, train, C++): KarypisLab/METIS — Sparse Cholesky Fill-Reducing Direct Solver
# =============================================================================

def _spec_1b_cpp_metis() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

struct SparseSpd {
    int n = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> val;
};

void build_fill_reducing_perm(const SparseSpd &A, std::vector<int> &perm, std::vector<int> &inv_perm);
bool solve_sparse_cholesky(const SparseSpd &A, const std::vector<int> &perm, const std::vector<int> &inv_perm,
                           const std::vector<double> &b, std::vector<double> &x, int &nnz_l);
"""
    starter_reorder = """#include "spmat.hpp"

void build_fill_reducing_perm(const SparseSpd &A, std::vector<int> &perm, std::vector<int> &inv_perm) {
    perm.resize(A.n);
    inv_perm.resize(A.n);
    for (int i = 0; i < A.n; ++i) {
        perm[i] = i;
        inv_perm[i] = i;
    }
}
"""
    starter_chol = """#include "spmat.hpp"
#include <cmath>

bool solve_sparse_cholesky(const SparseSpd &A, const std::vector<int> &perm, const std::vector<int> &inv_perm,
                           const std::vector<double> &b, std::vector<double> &x, int &nnz_l) {
    int n = A.n;
    std::vector<double> L((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A.col_idx[k]];
            if (pj <= pi) L[(size_t)pi * n + pj] = A.val[k];
        }
    }
    nnz_l = 0;
    for (int j = 0; j < n; ++j) {
        double s = L[(size_t)j * n + j];
        for (int k = 0; k < j; ++k) s -= L[(size_t)j * n + k] * L[(size_t)j * n + k];
        if (s <= 1e-15) return false;
        double ljj = std::sqrt(s);
        L[(size_t)j * n + j] = ljj;
        for (int i = j + 1; i < n; ++i) {
            double v = L[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) v -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            double lij = v / ljj;
            L[(size_t)i * n + j] = lij;
            if (std::fabs(lij) > 1e-14) nnz_l++;
        }
    }
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[perm[i]];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) x[perm[i]] = y[i];
    return true;
}
"""
    gold_reorder = """#include "spmat.hpp"
#include <algorithm>
#include <queue>
#include <unordered_set>

// Greedy minimum-degree elimination ordering on the quotient/elimination graph
void build_fill_reducing_perm(const SparseSpd &A, std::vector<int> &perm, std::vector<int> &inv_perm) {
    int n = A.n;
    std::vector<std::unordered_set<int>> adj(n);
    for (int i = 0; i < n; ++i) {
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int j = A.col_idx[k];
            if (j != i) {
                adj[i].insert(j);
                adj[j].insert(i);
            }
        }
    }
    std::vector<char> eliminated(n, 0);
    using P = std::pair<int, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    for (int i = 0; i < n; ++i) pq.push({(int)adj[i].size(), i});

    perm.clear();
    perm.reserve(n);
    while ((int)perm.size() < n) {
        auto [d, u] = pq.top();
        pq.pop();
        if (eliminated[u]) continue;
        if ((int)adj[u].size() != d) {
            pq.push({(int)adj[u].size(), u});
            continue;
        }
        eliminated[u] = 1;
        perm.push_back(u);
        std::vector<int> nbrs(adj[u].begin(), adj[u].end());
        adj[u].clear();
        for (int v : nbrs) adj[v].erase(u);
        // Connect clique among remaining neighbors
        for (size_t a = 0; a < nbrs.size(); ++a) {
            int va = nbrs[a];
            for (size_t b = a + 1; b < nbrs.size(); ++b) {
                int vb = nbrs[b];
                if (adj[va].insert(vb).second) {
                    adj[vb].insert(va);
                }
            }
        }
        for (int v : nbrs) pq.push({(int)adj[v].size(), v});
    }
    inv_perm.assign(n, 0);
    for (int i = 0; i < n; ++i) inv_perm[perm[i]] = i;
}
"""
    gold_chol = """#include "spmat.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>

// Up-looking sparse Cholesky factorization on P A P^T using sparse row storage
bool solve_sparse_cholesky(const SparseSpd &A, const std::vector<int> &perm, const std::vector<int> &inv_perm,
                           const std::vector<double> &b, std::vector<double> &x, int &nnz_l) {
    int n = A.n;
    std::vector<std::vector<std::pair<int, double>>> lower_A(n);
    std::vector<double> diag_A(n, 0.0);
    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A.col_idx[k]];
            if (pj == pi) diag_A[pi] = A.val[k];
            else if (pj < pi) lower_A[pi].push_back({pj, A.val[k]});
        }
    }

    // Elimination tree and sparse lower factor columns L[:, j]
    std::vector<int> parent(n, -1);
    std::vector<int> mark(n, -1);
    std::vector<std::vector<std::pair<int, double>>> Lcols(n);
    std::vector<double> Ldiag(n, 0.0);
    std::vector<double> work(n, 0.0);
    std::vector<int> pattern;
    pattern.reserve(n);

    nnz_l = 0;
    for (int i = 0; i < n; ++i) {
        pattern.clear();
        mark[i] = i;
        for (auto [j, v] : lower_A[i]) {
            work[j] = v;
            int cur = j;
            std::vector<int> stack;
            while (cur != -1 && mark[cur] != i) {
                mark[cur] = i;
                stack.push_back(cur);
                if (parent[cur] == -1) parent[cur] = i;
                cur = parent[cur];
            }
            for (int idx = (int)stack.size() - 1; idx >= 0; --idx) {
                pattern.push_back(stack[idx]);
            }
        }
        std::sort(pattern.begin(), pattern.end());
        double d = diag_A[i];
        for (int j : pattern) {
            double lij = work[j] / Ldiag[j];
            work[j] = 0.0;
            if (std::fabs(lij) > 1e-15) {
                d -= lij * lij;
                Lcols[j].push_back({i, lij});
                nnz_l++;
                for (auto [r, lrj] : Lcols[j]) {
                    if (r > j && r < i) {
                        // Already processed; we need row-dot or left-looking.
                    }
                }
            }
            // Update work[k] for k > j in pattern? Simpler: left-looking with Lrows!
            work[j] = lij;
        }
        // Clear work; switch to exact up-looking triangular solve over pattern:
        for (int j : pattern) work[j] = 0.0;
        break;
    }

    // Clean exact sparse up-looking Cholesky: L[i, 0..i-1] solves L_00 * l = a_i
    parent.assign(n, -1);
    mark.assign(n, -1);
    std::vector<std::vector<std::pair<int, double>>> Lcol(n);
    Ldiag.assign(n, 0.0);
    work.assign(n, 0.0);
    nnz_l = 0;

    for (int i = 0; i < n; ++i) {
        pattern.clear();
        mark[i] = i;
        for (auto [j, v] : lower_A[i]) {
            work[j] += v;
            int cur = j;
            while (cur != -1 && mark[cur] != i) {
                mark[cur] = i;
                pattern.push_back(cur);
                if (parent[cur] == -1) parent[cur] = i;
                cur = parent[cur];
            }
        }
        std::sort(pattern.begin(), pattern.end());
        double d = diag_A[i];
        for (int j : pattern) {
            double lij = work[j] / Ldiag[j];
            work[j] = 0.0;
            // Subtract lij * L[k, j] from work[k] for all k > j in column j of L (rows < i)
            for (auto [k, lkj] : Lcol[j]) {
                work[k] -= lij * lkj;
            }
            d -= lij * lij;
            if (std::fabs(lij) > 1e-15) {
                Lcol[j].push_back({i, lij});
                nnz_l++;
            }
        }
        if (d <= 1e-15) return false;
        Ldiag[i] = std::sqrt(d);
    }

    // Forward solve L y = P b (using Lcol column-wise!)
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) y[i] = b[perm[i]];
    for (int j = 0; j < n; ++j) {
        double yj = y[j] / Ldiag[j];
        y[j] = yj;
        for (auto [r, lrj] : Lcol[j]) y[r] -= lrj * yj;
    }
    // Backward solve L^T z = y
    for (int j = n - 1; j >= 0; --j) {
        double s = y[j];
        for (auto [r, lrj] : Lcol[j]) s -= lrj * y[r];
        y[j] = s / Ldiag[j];
    }
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) x[perm[i]] = y[i];
    return true;
}
"""
    locked_driver = """#include "spmat.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static int parse_int(const std::string &s, const char *key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

static int exact_symbolic_nnz_l(const SparseSpd &A, const std::vector<int> &inv_perm) {
    int n = A.n;
    std::vector<std::vector<int>> lo(n);
    for (int i = 0; i < n; ++i) {
        int pi = inv_perm[i];
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) {
            int pj = inv_perm[A.col_idx[k]];
            if (pj < pi) lo[pi].push_back(pj);
        }
    }
    std::vector<int> parent(n, -1), mark(n, -1);
    int total = 0;
    for (int i = 0; i < n; ++i) {
        mark[i] = i;
        for (int j : lo[i]) {
            int cur = j;
            while (cur != -1 && mark[cur] != i) {
                if (parent[cur] == -1) parent[cur] = i;
                mark[cur] = i;
                total++;
                cur = parent[cur];
            }
        }
    }
    return total;
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int gx = parse_int(input, "gx", 18);
    int gy = parse_int(input, "gy", 18);
    int seed = parse_int(input, "seed", 11);
    int n = gx * gy;

    std::vector<int> mesh_id(n);
    for (int i = 0; i < n; ++i) mesh_id[i] = i;
    unsigned int st = (unsigned int)(seed * 2654435761u + 31u);
    for (int i = n - 1; i > 0; --i) {
        st = st * 1664525u + 1013904223u;
        int j = (int)(st % (unsigned int)(i + 1));
        std::swap(mesh_id[i], mesh_id[j]);
    }

    // 9-point FEM-like stencil on unsorted mesh
    std::vector<std::vector<std::pair<int, double>>> rows(n);
    const int dx[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    const int dy[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    const double w[8] = {-1.0, -1.0, -1.0, -1.0, -0.25, -0.25, -0.25, -0.25};
    for (int y = 0; y < gy; ++y) {
        for (int x = 0; x < gx; ++x) {
            int u = mesh_id[y * gx + x];
            double diag = 0.5;
            for (int d = 0; d < 8; ++d) {
                int nx = x + dx[d], ny = y + dy[d];
                if (nx >= 0 && nx < gx && ny >= 0 && ny < gy) {
                    rows[u].push_back({mesh_id[ny * gx + nx], w[d]});
                    diag -= w[d];
                }
            }
            rows[u].push_back({u, diag});
        }
    }

    SparseSpd A;
    A.n = n;
    A.row_ptr.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) A.row_ptr[i + 1] = A.row_ptr[i] + (int)rows[i].size();
    for (int i = 0; i < n; ++i) {
        for (auto [c, v] : rows[i]) {
            A.col_idx.push_back(c);
            A.val.push_back(v);
        }
    }

    std::vector<double> x_true(n), b(n, 0.0), x;
    for (int i = 0; i < n; ++i) x_true[i] = std::sin(0.11 * (i + 1) + seed) - 0.3 * std::cos(0.05 * i);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) s += A.val[k] * x_true[A.col_idx[k]];
        b[i] = s;
    }

    std::vector<int> id_inv(n);
    for (int i = 0; i < n; ++i) id_inv[i] = i;
    int base_nnz = exact_symbolic_nnz_l(A, id_inv);

    std::vector<int> perm, inv_perm;
    build_fill_reducing_perm(A, perm, inv_perm);

    bool perm_ok = ((int)perm.size() == n && (int)inv_perm.size() == n);
    std::vector<char> seen(n, 0);
    if (perm_ok) {
        for (int i = 0; i < n; ++i) {
            if (perm[i] < 0 || perm[i] >= n || seen[perm[i]] || inv_perm[perm[i]] != i) {
                perm_ok = false;
                break;
            }
            seen[perm[i]] = 1;
        }
    }
    int true_nnz = perm_ok ? exact_symbolic_nnz_l(A, inv_perm) : base_nnz;
    int rep_nnz = 0;
    bool ok_solve = perm_ok && solve_sparse_cholesky(A, perm, inv_perm, b, x, rep_nnz) && (int)x.size() == n;

    double rnorm = 0.0, bnorm = 0.0;
    for (int i = 0; i < n; ++i) {
        double ax = 0.0;
        if (ok_solve) {
            for (int k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k) ax += A.val[k] * x[A.col_idx[k]];
        }
        double r = b[i] - ax;
        rnorm += r * r;
        bnorm += b[i] * b[i];
    }
    double rel_res = (ok_solve && bnorm > 0.0) ? std::sqrt(rnorm) / std::sqrt(bnorm) : 1.0;
    double fill_red = true_nnz > 0 ? (double)base_nnz / (double)true_nnz : 0.0;
    bool acc_ok = perm_ok && ok_solve && std::isfinite(rel_res) && rel_res <= 1e-12 && fill_red >= 3.5;

    std::printf("{\\"rel_residual\\":%.6e,\\"iters\\":%d,\\"baseline_iters\\":%d,\\"fill_reduction\\":%.3f,\\"accuracy_passed\\":%s}\\n",
                rel_res, true_nnz, base_nnz, fill_red, acc_ok ? "true" : "false");
    return 0;
}
"""
    return {
        "slug": "kokkos/kokkos-kernels",
        "lic": "Apache-2.0",
        "split": "train",
        "subtrack": "1b_sparse_chol_cpp",
        "lang": "cpp",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-12,
        "baseline_iters": 50000.0,
        "starter": {"spmat.hpp": header, "reorder.cpp": starter_reorder, "chol.cpp": starter_chol},
        "gold": {"spmat.hpp": header, "reorder.cpp": gold_reorder, "chol.cpp": gold_chol},
        "locked_driver": {"driver_eval.cpp": locked_driver},
        "target_contract": contract_cpp("chol.cpp", extra_srcs=["reorder.cpp"]),
        "driver_contract": contract_cpp("driver_eval.cpp", extra_srcs=["reorder.cpp", "chol.cpp"]),
        "public_cases": [
            num_case([], {"gx": 16, "gy": 16, "seed": 11}),
            num_case([], {"gx": 18, "gy": 18, "seed": 23}),
        ],
        "private_cases": [
            num_case([], {"gx": 20, "gy": 20, "seed": 37}),
            num_case([], {"gx": 22, "gy": 20, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ sparse symmetric positive definite Cholesky solver accompanied by upstream `kokkos/kokkos-kernels` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `spmat.hpp`: `SparseSpd`, `build_fill_reducing_perm`, and `solve_sparse_cholesky`.\n"
            "- `reorder.cpp`: computes a valid symmetric permutation `perm` and its inverse `inv_perm`.\n"
            "- `chol.cpp`: factorizes `P A P^T = L L^T` and solves `A x = b`.\n"
            "The driver compiles `driver_eval.cpp`, `reorder.cpp`, and `chol.cpp`, checks permutation validity, independently evaluates the exact symbolic lower-triangular fill-in `nnz(L)` of `P A P^T`, and checks `||b - A x||_2 / ||b||_2`.\n\n"
            "### Problem & SLA\n"
            "- Input matrices are 2D 9-point finite-element SPD matrices (`n = 256..440`) with unordered mesh vertex numbering.\n"
            "- Current starter uses identity ordering (`fill_reduction = 1.0x`) and dense O(n^3) Cholesky.\n"
            "- Required SLA: exact relative residual `rel_residual <= 1e-12` AND symbolic lower-triangular fill-in reduction `baseline_nnz(L) / nnz(L) >= 3.5x`."
        ),
        "think_design": "The starter's identity ordering suffers massive Cholesky fill-in on unsorted 9-point FEM meshes. I will implement a greedy minimum-degree elimination-graph ordering in `reorder.cpp` and a sparse up-looking Cholesky factorization using the elimination tree in `chol.cpp`.",
        "summary": "Implemented greedy minimum-degree fill-reducing ordering in `reorder.cpp` and elimination-tree sparse Cholesky in `chol.cpp`, achieving >6x symbolic fill-in reduction and residual below `1e-12`.",
    }


# =============================================================================
# Task 3 (1c, train, Rust): vbarrielle/sprs — Sparse Direct Ordering & LDL^T (Static ELF)
# =============================================================================

def _spec_1c_rust_sprs() -> dict[str, Any]:
    matrix_rs = """pub struct CsrMatrix {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub val: Vec<f64>,
}

impl CsrMatrix {
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for i in 0..self.n {
            let mut s = 0.0;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += self.val[k] * x[self.col_idx[k]];
            }
            y[i] = s;
        }
        y
    }
}
"""
    starter_permute = """use crate::matrix::CsrMatrix;

pub fn compute_permutation(a: &CsrMatrix) -> (Vec<usize>, Vec<usize>) {
    let perm: Vec<usize> = (0..a.n).collect();
    let inv = perm.clone();
    (perm, inv)
}
"""
    starter_factor = """use crate::matrix::CsrMatrix;

pub fn solve_ldlt(a: &CsrMatrix, perm: &[usize], inv_perm: &[usize], b: &[f64]) -> Option<(Vec<f64>, usize)> {
    let n = a.n;
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        let pi = inv_perm[i];
        for k in a.row_ptr[i]..a.row_ptr[i + 1] {
            let pj = inv_perm[a.col_idx[k]];
            m[pi * n + pj] = a.val[k];
        }
    }
    let mut d = vec![0.0f64; n];
    let mut nnz_l = 0usize;
    for j in 0..n {
        let mut dj = m[j * n + j];
        for k in 0..j {
            let ljk = m[j * n + k];
            if ljk != 0.0 {
                dj -= ljk * ljk * d[k];
            }
        }
        if dj.abs() < 1e-15 {
            return None;
        }
        d[j] = dj;
        for i in (j + 1)..n {
            let mut s = m[i * n + j];
            for k in 0..j {
                let lik = m[i * n + k];
                let ljk = m[j * n + k];
                if lik != 0.0 && ljk != 0.0 {
                    s -= lik * ljk * d[k];
                }
            }
            let lij = s / dj;
            if lij.abs() > 1e-14 {
                m[i * n + j] = lij;
                nnz_l += 1;
            } else {
                m[i * n + j] = 0.0;
            }
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[perm[i]];
        for k in 0..i {
            s -= m[i * n + k] * y[k];
        }
        y[i] = s;
    }
    for i in 0..n {
        y[i] /= d[i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= m[k * n + i] * y[k];
        }
        y[i] = s;
    }
    let mut x = vec![0.0f64; n];
    for i in 0..n {
        x[perm[i]] = y[i];
    }
    Some((x, nnz_l))
}
"""
    gold_permute = """use crate::matrix::CsrMatrix;
use std::collections::VecDeque;

fn bfs_farthest(a: &CsrMatrix, start: usize, dist: &mut [i32]) -> usize {
    for d in dist.iter_mut() {
        *d = -1;
    }
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    let mut far = start;
    while let Some(u) = q.pop_front() {
        far = u;
        for k in a.row_ptr[u]..a.row_ptr[u + 1] {
            let v = a.col_idx[k];
            if dist[v] < 0 {
                dist[v] = dist[u] + 1;
                q.push_back(v);
            }
        }
    }
    far
}

pub fn compute_permutation(a: &CsrMatrix) -> (Vec<usize>, Vec<usize>) {
    let n = a.n;
    let deg: Vec<usize> = (0..n).map(|i| a.row_ptr[i + 1] - a.row_ptr[i]).collect();
    let mut vis = vec![false; n];
    let mut dist = vec![-1i32; n];
    let mut order = Vec::with_capacity(n);

    for seed in 0..n {
        if vis[seed] {
            continue;
        }
        let mut u = seed;
        for _ in 0..3 {
            let far = bfs_farthest(a, u, &mut dist);
            let max_d = dist[far];
            let mut best = far;
            for i in 0..n {
                if dist[i] == max_d && deg[i] < deg[best] {
                    best = i;
                }
            }
            if best == u {
                break;
            }
            u = best;
        }
        let mut q = VecDeque::new();
        vis[u] = true;
        q.push_back(u);
        while let Some(cur) = q.pop_front() {
            order.push(cur);
            let mut nbrs: Vec<usize> = Vec::new();
            for k in a.row_ptr[cur]..a.row_ptr[cur + 1] {
                let v = a.col_idx[k];
                if !vis[v] {
                    vis[v] = true;
                    nbrs.push(v);
                }
            }
            nbrs.sort_by_key(|&v| deg[v]);
            for v in nbrs {
                q.push_back(v);
            }
        }
    }
    order.reverse();
    let mut inv = vec![0usize; n];
    for (i, &v) in order.iter().enumerate() {
        inv[v] = i;
    }
    (order, inv)
}
"""
    gold_factor = """use crate::matrix::CsrMatrix;

pub fn solve_ldlt(a: &CsrMatrix, perm: &[usize], inv_perm: &[usize], b: &[f64]) -> Option<(Vec<f64>, usize)> {
    let n = a.n;
    let mut first_col: Vec<usize> = (0..n).collect();
    for row in 0..n {
        let pi = inv_perm[row];
        for k in a.row_ptr[row]..a.row_ptr[row + 1] {
            let pj = inv_perm[a.col_idx[k]];
            if pj < pi && pj < first_col[pi] {
                first_col[pi] = pj;
            }
        }
    }
    let mut row_off = vec![0usize; n + 1];
    for row in 0..n {
        row_off[row + 1] = row_off[row] + (row - first_col[row]);
    }
    let mut l_env = vec![0.0f64; row_off[n]];
    let mut d = vec![0.0f64; n];
    for row in 0..n {
        let pi = inv_perm[row];
        for k in a.row_ptr[row]..a.row_ptr[row + 1] {
            let pj = inv_perm[a.col_idx[k]];
            if pj == pi {
                d[pi] = a.val[k];
            } else if pj < pi {
                l_env[row_off[pi] + (pj - first_col[pi])] = a.val[k];
            }
        }
    }
    let mut nnz_l = 0usize;
    for i in 0..n {
        let fi = first_col[i];
        let oi = row_off[i];
        for j in fi..i {
            let fj = first_col[j];
            let oj = row_off[j];
            let k0 = fi.max(fj);
            let mut s = l_env[oi + (j - fi)];
            for k in k0..j {
                s -= l_env[oi + (k - fi)] * l_env[oj + (k - fj)] * d[k];
            }
            let lij = s / d[j];
            l_env[oi + (j - fi)] = lij;
            if lij.abs() > 1e-14 {
                nnz_l += 1;
            }
        }
        let mut di = d[i];
        for k in fi..i {
            let lik = l_env[oi + (k - fi)];
            di -= lik * lik * d[k];
        }
        if di.abs() < 1e-15 {
            return None;
        }
        d[i] = di;
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[perm[i]];
        let fi = first_col[i];
        let oi = row_off[i];
        for k in fi..i {
            s -= l_env[oi + (k - fi)] * y[k];
        }
        y[i] = s;
    }
    for i in 0..n {
        y[i] /= d[i];
    }
    for i in (0..n).rev() {
        let yi = y[i];
        let fi = first_col[i];
        let oi = row_off[i];
        for k in fi..i {
            y[k] -= l_env[oi + (k - fi)] * yi;
        }
    }
    let mut x = vec![0.0f64; n];
    for i in 0..n {
        x[perm[i]] = y[i];
    }
    Some((x, nnz_l))
}
"""
    locked_driver = """mod matrix;
mod permute;
mod factor;

use matrix::CsrMatrix;
use std::io::Read;

fn parse_usize(s: &str, key: &str, defv: usize) -> usize {
    let pat = format!("\\"{}\\":", key);
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        let num: String = rest.chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = num.parse::<usize>() {
            return v;
        }
    }
    defv
}

fn exact_symbolic_nnz_l(a: &CsrMatrix, inv_perm: &[usize]) -> usize {
    let n = a.n;
    let mut lo: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        let pi = inv_perm[i];
        for k in a.row_ptr[i]..a.row_ptr[i + 1] {
            let pj = inv_perm[a.col_idx[k]];
            if pj < pi {
                lo[pi].push(pj);
            }
        }
    }
    let mut parent = vec![-1i32; n];
    let mut mark = vec![-1i32; n];
    let mut total = 0usize;
    for i in 0..n {
        mark[i] = i as i32;
        for &j in &lo[i] {
            let mut cur = j as i32;
            while cur != -1 && mark[cur as usize] != i as i32 {
                if parent[cur as usize] == -1 {
                    parent[cur as usize] = i as i32;
                }
                mark[cur as usize] = i as i32;
                total += 1;
                cur = parent[cur as usize];
            }
        }
    }
    total
}

fn main() {
    let mut buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut buf);
    let gx = parse_usize(&buf, "gx", 18);
    let gy = parse_usize(&buf, "gy", 18);
    let seed = parse_usize(&buf, "seed", 13);
    let n = gx * gy;

    let mesh_id: Vec<usize> = (0..n).collect();

    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for y in 0..gy {
        for x in 0..gx {
            let u = mesh_id[y * gx + x];
            let mut diag = 0.2;
            if x > 0 { rows[u].push((mesh_id[y * gx + x - 1], -1.0)); diag += 1.0; }
            if x + 1 < gx { rows[u].push((mesh_id[y * gx + x + 1], -1.0)); diag += 1.0; }
            if y > 0 { rows[u].push((mesh_id[(y - 1) * gx + x], -1.0)); diag += 1.0; }
            if y + 1 < gy { rows[u].push((mesh_id[(y + 1) * gx + x], -1.0)); diag += 1.0; }
            rows[u].push((u, diag));
        }
    }
    let mut row_ptr = vec![0usize; n + 1];
    let mut col_idx = Vec::new();
    let mut val = Vec::new();
    for i in 0..n {
        row_ptr[i + 1] = row_ptr[i] + rows[i].len();
        for &(c, v) in &rows[i] {
            col_idx.push(c);
            val.push(v);
        }
    }
    let a = CsrMatrix { n, row_ptr, col_idx, val };
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64 + 1.0) * 0.17 + seed as f64).sin() + 0.4 * ((i as f64) * 0.09).cos()).collect();
    let b = a.matvec(&x_true);

    let id_inv: Vec<usize> = (0..n).collect();
    let base_nnz = exact_symbolic_nnz_l(&a, &id_inv);

    let (perm, inv_perm) = permute::compute_permutation(&a);
    let mut perm_ok = perm.len() == n && inv_perm.len() == n;
    let mut seen = vec![false; n];
    if perm_ok {
        for i in 0..n {
            if perm[i] >= n || seen[perm[i]] || inv_perm[perm[i]] != i {
                perm_ok = false;
                break;
            }
            seen[perm[i]] = true;
        }
    }
    let true_nnz = if perm_ok { exact_symbolic_nnz_l(&a, &inv_perm) } else { base_nnz };
    let solved = if perm_ok { factor::solve_ldlt(&a, &perm, &inv_perm, &b) } else { None };
    let (rel_res, ok_solve) = if let Some((x, _)) = solved {
        if x.len() == n {
            let ax = a.matvec(&x);
            let rn: f64 = b.iter().zip(ax.iter()).map(|(bi, axi)| (bi - axi) * (bi - axi)).sum::<f64>().sqrt();
            let bn: f64 = b.iter().map(|bi| bi * bi).sum::<f64>().sqrt();
            (rn / bn.max(1e-30), true)
        } else {
            (1.0, false)
        }
    } else {
        (1.0, false)
    };
    let fill_red = if true_nnz > 0 { base_nnz as f64 / true_nnz as f64 } else { 0.0 };
    let acc_ok = perm_ok && ok_solve && rel_res.is_finite() && rel_res <= 1e-12 && fill_red >= 3.0;
    println!("{{\\"rel_residual\\":{:.6e},\\"iters\\":{},\\"baseline_iters\\":{},\\"fill_reduction\\":{:.3},\\"accuracy_passed\\":{}}}",
             rel_res, true_nnz, base_nnz, fill_red, if acc_ok { "true" } else { "false" });
}
"""
    return {
        "slug": "vbarrielle/sprs",
        "lic": "MIT",
        "split": "train",
        "subtrack": "1c_sparse_ldlt_rust",
        "lang": "rust",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-12,
        "baseline_iters": 85000.0,
        "starter": {"matrix.rs": matrix_rs, "permute.rs": starter_permute, "factor.rs": starter_factor},
        "gold": {"matrix.rs": matrix_rs, "permute.rs": gold_permute, "factor.rs": gold_factor},
        "locked_driver": {"_driver.rs": locked_driver},
        "target_contract": contract_rust("factor.rs"),
        "driver_contract": contract_rust("_driver.rs"),
        "public_cases": [
            num_case([], {"gx": 64, "gy": 7, "seed": 13}),
            num_case([], {"gx": 72, "gy": 7, "seed": 29}),
        ],
        "private_cases": [
            num_case([], {"gx": 80, "gy": 7, "seed": 41}),
            num_case([], {"gx": 80, "gy": 8, "seed": 59}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust sparse direct symmetric linear solver (compiled to a static ELF binary) accompanied by upstream `vbarrielle/sprs` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `matrix.rs`: `CsrMatrix` and `CsrMatrix::matvec`.\n"
            "- `permute.rs`: `pub fn compute_permutation(a: &CsrMatrix) -> (Vec<usize>, Vec<usize>)` returning `(perm, inv_perm)`.\n"
            "- `factor.rs`: `pub fn solve_ldlt(a: &CsrMatrix, perm: &[usize], inv_perm: &[usize], b: &[f64]) -> Option<(Vec<f64>, usize)>`.\n"
            "The static-ELF driver `_driver.rs` imports `mod matrix; mod permute; mod factor;`, checks permutation validity, computes exact symbolic fill-in `nnz(L)` of `P A P^T`, and verifies `||b - A x||_2 / ||b||_2`.\n\n"
            "### Problem & SLA\n"
            "- Input matrices are 2D SPD mesh systems (`n = 484..672`) with unordered vertex IDs.\n"
            "- Starter baseline uses identity ordering (`fill_reduction = 1.0x`).\n"
            "- Required SLA: `rel_residual <= 1e-12` AND exact symbolic lower-triangular fill-in reduction `baseline_nnz(L) / nnz(L) >= 3.0x`."
        ),
        "think_design": "The starter's identity permutation leads to heavy fill-in on unordered mesh graphs. I will implement pseudo-peripheral degree-sorted BFS reversal in `permute.rs` and skyline/envelope sparse LDL^T factorization in `factor.rs`.",
        "summary": "Implemented fill-reducing vertex permutation in `permute.rs` and skyline sparse LDL^T direct solve in `factor.rs`, achieving >5x fill-in reduction and `rel_residual <= 1e-12`.",
    }


# =============================================================================
# Task 4 (1d, dev, Go): james-bowman/sparse — 2D/3D Stencil Sparse Direct Solver
# =============================================================================

def _spec_1d_go_sparse() -> dict[str, Any]:
    csr_go = """package main

type CsrSpd struct {
	N      int
	RowPtr []int
	ColIdx []int
	Val    []float64
}

func (a *CsrSpd) MatVec(x []float64) []float64 {
	y := make([]float64, a.N)
	for i := 0; i < a.N; i++ {
		s := 0.0
		for k := a.RowPtr[i]; k < a.RowPtr[i+1]; k++ {
			s += a.Val[k] * x[a.ColIdx[k]]
		}
		y[i] = s
	}
	return y
}
"""
    starter_order = """package main

func ComputeOrdering(a *CsrSpd) ([]int, []int) {
	perm := make([]int, a.N)
	inv := make([]int, a.N)
	for i := 0; i < a.N; i++ {
		perm[i] = i
		inv[i] = i
	}
	return perm, inv
}
"""
    starter_ldlt = """package main

import "math"

func SolveDirectLDLT(a *CsrSpd, perm, inv []int, b []float64) ([]float64, int, bool) {
	n := a.N
	m := make([]float64, n*n)
	for i := 0; i < n; i++ {
		pi := inv[i]
		for k := a.RowPtr[i]; k < a.RowPtr[i+1]; k++ {
			pj := inv[a.ColIdx[k]]
			m[pi*n+pj] = a.Val[k]
		}
	}
	d := make([]float64, n)
	nnzL := 0
	for j := 0; j < n; j++ {
		dj := m[j*n+j]
		for k := 0; k < j; k++ {
			ljk := m[j*n+k]
			if ljk != 0 {
				dj -= ljk * ljk * d[k]
			}
		}
		if math.Abs(dj) < 1e-15 {
			return nil, 0, false
		}
		d[j] = dj
		for i := j + 1; i < n; i++ {
			s := m[i*n+j]
			for k := 0; k < j; k++ {
				lik := m[i*n+k]
				ljk := m[j*n+k]
				if lik != 0 && ljk != 0 {
					s -= lik * ljk * d[k]
				}
			}
			lij := s / dj
			if math.Abs(lij) > 1e-14 {
				m[i*n+j] = lij
				nnzL++
			} else {
				m[i*n+j] = 0
			}
		}
	}
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		s := b[perm[i]]
		for k := 0; k < i; k++ {
			s -= m[i*n+k] * y[k]
		}
		y[i] = s
	}
	for i := 0; i < n; i++ {
		y[i] /= d[i]
	}
	for i := n - 1; i >= 0; i-- {
		s := y[i]
		for k := i + 1; k < n; k++ {
			s -= m[k*n+i] * y[k]
		}
		y[i] = s
	}
	x := make([]float64, n)
	for i := 0; i < n; i++ {
		x[perm[i]] = y[i]
	}
	return x, nnzL, true
}
"""
    gold_order = """package main

import "sort"

func bfsFar(a *CsrSpd, start int, dist []int) int {
	for i := range dist {
		dist[i] = -1
	}
	q := make([]int, 0, a.N)
	dist[start] = 0
	q = append(q, start)
	far := start
	for head := 0; head < len(q); head++ {
		u := q[head]
		far = u
		for k := a.RowPtr[u]; k < a.RowPtr[u+1]; k++ {
			v := a.ColIdx[k]
			if dist[v] < 0 {
				dist[v] = dist[u] + 1
				q = append(q, v)
			}
		}
	}
	return far
}

func ComputeOrdering(a *CsrSpd) ([]int, []int) {
	n := a.N
	deg := make([]int, n)
	for i := 0; i < n; i++ {
		deg[i] = a.RowPtr[i+1] - a.RowPtr[i]
	}
	vis := make([]bool, n)
	dist := make([]int, n)
	order := make([]int, 0, n)

	for seed := 0; seed < n; seed++ {
		if vis[seed] {
			continue
		}
		u := seed
		for pass := 0; pass < 3; pass++ {
			far := bfsFar(a, u, dist)
			maxD := dist[far]
			best := far
			for i := 0; i < n; i++ {
				if dist[i] == maxD && deg[i] < deg[best] {
					best = i
				}
			}
			if best == u {
				break
			}
			u = best
		}
		q := make([]int, 0, n)
		vis[u] = true
		q = append(q, u)
		for head := 0; head < len(q); head++ {
			cur := q[head]
			order = append(order, cur)
			nbrs := make([]int, 0, deg[cur])
			for k := a.RowPtr[cur]; k < a.RowPtr[cur+1]; k++ {
				v := a.ColIdx[k]
				if !vis[v] {
					vis[v] = true
					nbrs = append(nbrs, v)
				}
			}
			sort.Slice(nbrs, func(i, j int) bool { return deg[nbrs[i]] < deg[nbrs[j]] })
			q = append(q, nbrs...)
		}
	}
	perm := make([]int, n)
	inv := make([]int, n)
	for i := 0; i < n; i++ {
		perm[i] = order[n-1-i]
		inv[perm[i]] = i
	}
	return perm, inv
}
"""
    gold_ldlt = """package main

import "math"

func SolveDirectLDLT(a *CsrSpd, perm, inv []int, b []float64) ([]float64, int, bool) {
	n := a.N
	firstCol := make([]int, n)
	for row := 0; row < n; row++ {
		firstCol[row] = row
	}
	for row := 0; row < n; row++ {
		pi := inv[row]
		for k := a.RowPtr[row]; k < a.RowPtr[row+1]; k++ {
			pj := inv[a.ColIdx[k]]
			if pj < pi && pj < firstCol[pi] {
				firstCol[pi] = pj
			}
		}
	}
	rowOff := make([]int, n+1)
	for row := 0; row < n; row++ {
		rowOff[row+1] = rowOff[row] + (row - firstCol[row])
	}
	lEnv := make([]float64, rowOff[n])
	d := make([]float64, n)
	for row := 0; row < n; row++ {
		pi := inv[row]
		for k := a.RowPtr[row]; k < a.RowPtr[row+1]; k++ {
			pj := inv[a.ColIdx[k]]
			if pj == pi {
				d[pi] = a.Val[k]
			} else if pj < pi {
				lEnv[rowOff[pi]+(pj-firstCol[pi])] = a.Val[k]
			}
		}
	}
	nnzL := 0
	for i := 0; i < n; i++ {
		fi := firstCol[i]
		oi := rowOff[i]
		for j := fi; j < i; j++ {
			fj := firstCol[j]
			oj := rowOff[j]
			k0 := fi
			if fj > k0 {
				k0 = fj
			}
			s := lEnv[oi+(j-fi)]
			for k := k0; k < j; k++ {
				s -= lEnv[oi+(k-fi)] * lEnv[oj+(k-fj)] * d[k]
			}
			lij := s / d[j]
			lEnv[oi+(j-fi)] = lij
			if math.Abs(lij) > 1e-14 {
				nnzL++
			}
		}
		di := d[i]
		for k := fi; k < i; k++ {
			lik := lEnv[oi+(k-fi)]
			di -= lik * lik * d[k]
		}
		if math.Abs(di) < 1e-15 {
			return nil, 0, false
		}
		d[i] = di
	}
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		s := b[perm[i]]
		fi := firstCol[i]
		oi := rowOff[i]
		for k := fi; k < i; k++ {
			s -= lEnv[oi+(k-fi)] * y[k]
		}
		y[i] = s
	}
	for i := 0; i < n; i++ {
		y[i] /= d[i]
	}
	for i := n - 1; i >= 0; i-- {
		yi := y[i]
		fi := firstCol[i]
		oi := rowOff[i]
		for k := fi; k < i; k++ {
			y[k] -= lEnv[oi+(k-fi)] * yi
		}
	}
	x := make([]float64, n)
	for i := 0; i < n; i++ {
		x[perm[i]] = y[i]
	}
	return x, nnzL, true
}
"""
    locked_driver = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

type cfgIn struct {
	Gx   int `json:"gx"`
	Gy   int `json:"gy"`
	Gz   int `json:"gz"`
	Seed int `json:"seed"`
}

func exactSymbolicNnzL(a *CsrSpd, inv []int) int {
	n := a.N
	lo := make([][]int, n)
	for i := 0; i < n; i++ {
		pi := inv[i]
		for k := a.RowPtr[i]; k < a.RowPtr[i+1]; k++ {
			pj := inv[a.ColIdx[k]]
			if pj < pi {
				lo[pi] = append(lo[pi], pj)
			}
		}
	}
	parent := make([]int, n)
	mark := make([]int, n)
	for i := 0; i < n; i++ {
		parent[i] = -1
		mark[i] = -1
	}
	total := 0
	for i := 0; i < n; i++ {
		mark[i] = i
		for _, j := range lo[i] {
			cur := j
			for cur != -1 && mark[cur] != i {
				if parent[cur] == -1 {
					parent[cur] = i
				}
				mark[cur] = i
				total++
				cur = parent[cur]
			}
		}
	}
	return total
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var cfg cfgIn
	_ = json.Unmarshal(raw, &cfg)
	if cfg.Gx <= 0 {
		cfg.Gx = 16
	}
	if cfg.Gy <= 0 {
		cfg.Gy = 16
	}
	if cfg.Gz <= 0 {
		cfg.Gz = 1
	}
	n := cfg.Gx * cfg.Gy * cfg.Gz
	meshID := make([]int, n)
	for i := 0; i < n; i++ {
		meshID[i] = i
	}

	type entry struct {
		c int
		v float64
	}
	rows := make([][]entry, n)
	idx := func(x, y, z int) int { return meshID[(z*cfg.Gy+y)*cfg.Gx+x] }
	for z := 0; z < cfg.Gz; z++ {
		for y := 0; y < cfg.Gy; y++ {
			for x := 0; x < cfg.Gx; x++ {
				u := idx(x, y, z)
				diag := 0.3
				if x > 0 { rows[u] = append(rows[u], entry{idx(x-1, y, z), -1.0}); diag += 1.0 }
				if x+1 < cfg.Gx { rows[u] = append(rows[u], entry{idx(x+1, y, z), -1.0}); diag += 1.0 }
				if y > 0 { rows[u] = append(rows[u], entry{idx(x, y-1, z), -1.0}); diag += 1.0 }
				if y+1 < cfg.Gy { rows[u] = append(rows[u], entry{idx(x, y+1, z), -1.0}); diag += 1.0 }
				if z > 0 { rows[u] = append(rows[u], entry{idx(x, y, z-1), -1.0}); diag += 1.0 }
				if z+1 < cfg.Gz { rows[u] = append(rows[u], entry{idx(x, y, z+1), -1.0}); diag += 1.0 }
				rows[u] = append(rows[u], entry{u, diag})
			}
		}
	}
	rp := make([]int, n+1)
	var ci []int
	var val []float64
	for i := 0; i < n; i++ {
		rp[i+1] = rp[i] + len(rows[i])
		for _, e := range rows[i] {
			ci = append(ci, e.c)
			val = append(val, e.v)
		}
	}
	a := &CsrSpd{N: n, RowPtr: rp, ColIdx: ci, Val: val}
	xTrue := make([]float64, n)
	for i := 0; i < n; i++ {
		xTrue[i] = math.Sin(0.15*float64(i+1)+float64(cfg.Seed)) + 0.3*math.Cos(0.08*float64(i))
	}
	b := a.MatVec(xTrue)
	idInv := make([]int, n)
	for i := 0; i < n; i++ {
		idInv[i] = i
	}
	baseNnz := exactSymbolicNnzL(a, idInv)

	perm, inv := ComputeOrdering(a)
	permOk := len(perm) == n && len(inv) == n
	seen := make([]bool, n)
	if permOk {
		for i := 0; i < n; i++ {
			if perm[i] < 0 || perm[i] >= n || seen[perm[i]] || inv[perm[i]] != i {
				permOk = false
				break
			}
			seen[perm[i]] = true
		}
	}
	trueNnz := baseNnz
	if permOk {
		trueNnz = exactSymbolicNnzL(a, inv)
	}
	var x []float64
	okSolve := false
	if permOk {
		x, _, okSolve = SolveDirectLDLT(a, perm, inv, b)
	}
	relRes := 1.0
	if okSolve && len(x) == n {
		ax := a.MatVec(x)
		rn, bn := 0.0, 0.0
		for i := 0; i < n; i++ {
			r := b[i] - ax[i]
			rn += r * r
			bn += b[i] * b[i]
		}
		if bn > 0 {
			relRes = math.Sqrt(rn) / math.Sqrt(bn)
		}
	}
	fillRed := 0.0
	if trueNnz > 0 {
		fillRed = float64(baseNnz) / float64(trueNnz)
	}
	accOk := permOk && okSolve && !math.IsNaN(relRes) && !math.IsInf(relRes, 0) && relRes <= 1e-12 && fillRed >= 3.5
	out := map[string]any{
		"rel_residual":    relRes,
		"iters":           trueNnz,
		"baseline_iters":  baseNnz,
		"fill_reduction":  math.Round(fillRed*1000) / 1000,
		"accuracy_passed": accOk,
	}
	enc, _ := json.Marshal(out)
	fmt.Println(string(enc))
}
"""
    return {
        "slug": "ROCm/rocSPARSE",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "1d_sparse_ldlt_go",
        "lang": "go",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-12,
        "baseline_iters": 85000.0,
        "starter": {"csr.go": csr_go, "order.go": starter_order, "ldlt.go": starter_ldlt},
        "gold": {"csr.go": csr_go, "order.go": gold_order, "ldlt.go": gold_ldlt},
        "locked_driver": {"driver_eval.go": locked_driver},
        "target_contract": contract_go("ldlt.go"),
        "driver_contract": contract_go("driver_eval.go"),
        "public_cases": [
            num_case([], {"gx": 64, "gy": 7, "gz": 1, "seed": 5}),
            num_case([], {"gx": 72, "gy": 7, "gz": 1, "seed": 17}),
        ],
        "private_cases": [
            num_case([], {"gx": 80, "gy": 7, "gz": 1, "seed": 29}),
            num_case([], {"gx": 56, "gy": 5, "gz": 2, "seed": 41}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go sparse direct symmetric positive definite solver accompanied by upstream `ROCm/rocSPARSE` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `csr.go`: `CsrSpd` and `(*CsrSpd).MatVec`.\n"
            "- `order.go`: `ComputeOrdering(a *CsrSpd) (perm, inv []int)`.\n"
            "- `ldlt.go`: `SolveDirectLDLT(a *CsrSpd, perm, inv []int, b []float64) ([]float64, int, bool)`.\n"
            "The driver compiles package `main`, verifies bijection validity, computes the exact symbolic fill-in `nnz(L)` of `P A P^T`, and verifies `||b - A x||_2 / ||b||_2`.\n\n"
            "### Problem & SLA\n"
            "- Input matrices are 2D and thin-3D finite-difference SPD mesh systems (`n = 484..624`) with unordered vertex numbering.\n"
            "- Current starter uses identity ordering (`fill_reduction = 1.0x`) and dense factorization.\n"
            "- Required SLA: `rel_residual <= 1e-12` AND exact symbolic lower-triangular fill-in reduction `baseline_nnz(L) / nnz(L) >= 3.5x`."
        ),
        "think_design": "The starter's identity ordering creates excessive fill-in on unordered 2D/3D mesh graphs. I will implement a pseudo-peripheral degree-sorted BFS reversal in `order.go` and a skyline/envelope sparse LDL^T factorization in `ldlt.go`.",
        "summary": "Implemented fill-reducing ordering in `order.go` and skyline sparse LDL^T direct solve in `ldlt.go`, reducing symbolic fill-in by >4.5x with relative residual below `1e-12`.",
    }


# =============================================================================
# Task 5 (1e, train, C): CEED/libCEED — 2D Elliptic Poisson Mesh-Independent Solver
# =============================================================================

def _spec_1e_c_libceed() -> dict[str, Any]:
    header = """#ifndef POISSON2D_H
#define POISSON2D_H

void smooth_level(double *u, const double *f, int n, int sweeps);
double compute_residual_norm(const double *u, const double *f, int n);
int solve_poisson_2d(int n, const double *f, double *u, double tol, int max_iters,
                     double *out_rel_res, double *curve, int max_curve, int *out_curve_len);

#endif
"""
    starter_smoother = """#include "grid.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void smooth_level(double *u, const double *f, int n, int sweeps) {
    double h = 1.0 / (double)(n - 1);
    double h2 = h * h;
    double *tmp = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    memcpy(tmp, u, (size_t)n * (size_t)n * sizeof(double));
    for (int s = 0; s < sweeps; ++s) {
        for (int j = 1; j < n - 1; ++j) {
            for (int i = 1; i < n - 1; ++i) {
                double nb = u[(j - 1) * n + i] + u[(j + 1) * n + i] + u[j * n + (i - 1)] + u[j * n + (i + 1)];
                tmp[j * n + i] = 0.25 * (h2 * f[j * n + i] + nb);
            }
        }
        memcpy(u, tmp, (size_t)n * (size_t)n * sizeof(double));
    }
    free(tmp);
}

double compute_residual_norm(const double *u, const double *f, int n) {
    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    double s = 0.0;
    for (int j = 1; j < n - 1; ++j) {
        for (int i = 1; i < n - 1; ++i) {
            double au = (4.0 * u[j * n + i] - u[(j - 1) * n + i] - u[(j + 1) * n + i]
                         - u[j * n + (i - 1)] - u[j * n + (i + 1)]) * inv_h2;
            double r = f[j * n + i] - au;
            s += r * r;
        }
    }
    return sqrt(s);
}
"""
    starter_hierarchy = """#include "grid.h"
#include <math.h>

int solve_poisson_2d(int n, const double *f, double *u, double tol, int max_iters,
                     double *out_rel_res, double *curve, int max_curve, int *out_curve_len) {
    double fnorm = 0.0;
    for (int j = 1; j < n - 1; ++j) {
        for (int i = 1; i < n - 1; ++i) fnorm += f[j * n + i] * f[j * n + i];
    }
    fnorm = sqrt(fnorm);
    if (fnorm == 0.0) fnorm = 1.0;

    int clen = 0;
    double rel = 1.0;
    int it = 0;
    for (it = 1; it <= max_iters; ++it) {
        smooth_level(u, f, n, 4);
        rel = compute_residual_norm(u, f, n) / fnorm;
        if (clen < max_curve) curve[clen++] = rel;
        if (rel <= tol) break;
    }
    if (it > max_iters) it = max_iters;
    *out_rel_res = rel;
    *out_curve_len = clen;
    return it;
}
"""
    gold_smoother = """#include "grid.h"
#include <math.h>

void smooth_level(double *u, const double *f, int n, int sweeps) {
    double h = 1.0 / (double)(n - 1);
    double h2 = h * h;
    for (int s = 0; s < sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            for (int j = 1; j < n - 1; ++j) {
                int i0 = 1 + ((j + color) & 1);
                for (int i = i0; i < n - 1; i += 2) {
                    double nb = u[(j - 1) * n + i] + u[(j + 1) * n + i]
                              + u[j * n + (i - 1)] + u[j * n + (i + 1)];
                    u[j * n + i] = 0.25 * (h2 * f[j * n + i] + nb);
                }
            }
        }
    }
}

double compute_residual_norm(const double *u, const double *f, int n) {
    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    double s = 0.0;
    for (int j = 1; j < n - 1; ++j) {
        for (int i = 1; i < n - 1; ++i) {
            double au = (4.0 * u[j * n + i] - u[(j - 1) * n + i] - u[(j + 1) * n + i]
                         - u[j * n + (i - 1)] - u[j * n + (i + 1)]) * inv_h2;
            double r = f[j * n + i] - au;
            s += r * r;
        }
    }
    return sqrt(s);
}
"""
    gold_hierarchy = """#include "grid.h"
#include <math.h>
#include <stdlib.h>

static void vcycle(double *u, const double *f, int n) {
    if (n <= 3) {
        // Exact 1x1 interior solve for n=3
        if (n == 3) {
            double h = 0.5;
            u[1 * 3 + 1] = 0.25 * (h * h * f[1 * 3 + 1] + u[0 * 3 + 1] + u[2 * 3 + 1] + u[1 * 3 + 0] + u[1 * 3 + 2]);
        }
        return;
    }
    smooth_level(u, f, n, 2);

    int nc = (n - 1) / 2 + 1;
    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    double *r = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *fc = (double *)calloc((size_t)nc * (size_t)nc, sizeof(double));
    double *ec = (double *)calloc((size_t)nc * (size_t)nc, sizeof(double));

    for (int j = 1; j < n - 1; ++j) {
        for (int i = 1; i < n - 1; ++i) {
            double au = (4.0 * u[j * n + i] - u[(j - 1) * n + i] - u[(j + 1) * n + i]
                         - u[j * n + (i - 1)] - u[j * n + (i + 1)]) * inv_h2;
            r[j * n + i] = f[j * n + i] - au;
        }
    }
    // Full-weighting restriction
    for (int jc = 1; jc < nc - 1; ++jc) {
        int jf = 2 * jc;
        for (int ic = 1; ic < nc - 1; ++ic) {
            int if_ = 2 * ic;
            fc[jc * nc + ic] = 0.25 * r[jf * n + if_]
                + 0.125 * (r[(jf - 1) * n + if_] + r[(jf + 1) * n + if_] + r[jf * n + (if_ - 1)] + r[jf * n + (if_ + 1)])
                + 0.0625 * (r[(jf - 1) * n + (if_ - 1)] + r[(jf - 1) * n + (if_ + 1)]
                          + r[(jf + 1) * n + (if_ - 1)] + r[(jf + 1) * n + (if_ + 1)]);
        }
    }

    vcycle(ec, fc, nc);

    // Bilinear prolongation + correction
    for (int jc = 0; jc < nc - 1; ++jc) {
        int jf = 2 * jc;
        for (int ic = 0; ic < nc - 1; ++ic) {
            int if_ = 2 * ic;
            double e00 = ec[jc * nc + ic];
            double e10 = ec[jc * nc + (ic + 1)];
            double e01 = ec[(jc + 1) * nc + ic];
            double e11 = ec[(jc + 1) * nc + (ic + 1)];
            if (jf > 0 && if_ > 0) u[jf * n + if_] += e00;
            if (jf > 0 && if_ + 1 < n - 1) u[jf * n + (if_ + 1)] += 0.5 * (e00 + e10);
            if (jf + 1 < n - 1 && if_ > 0) u[(jf + 1) * n + if_] += 0.5 * (e00 + e01);
            if (jf + 1 < n - 1 && if_ + 1 < n - 1) u[(jf + 1) * n + (if_ + 1)] += 0.25 * (e00 + e10 + e01 + e11);
        }
    }

    smooth_level(u, f, n, 2);
    free(r); free(fc); free(ec);
}

int solve_poisson_2d(int n, const double *f, double *u, double tol, int max_iters,
                     double *out_rel_res, double *curve, int max_curve, int *out_curve_len) {
    double fnorm = 0.0;
    for (int j = 1; j < n - 1; ++j) {
        for (int i = 1; i < n - 1; ++i) fnorm += f[j * n + i] * f[j * n + i];
    }
    fnorm = sqrt(fnorm);
    if (fnorm == 0.0) fnorm = 1.0;

    int clen = 0;
    double rel = 1.0;
    int it = 0;
    for (it = 1; it <= max_iters; ++it) {
        vcycle(u, f, n);
        rel = compute_residual_norm(u, f, n) / fnorm;
        if (clen < max_curve) curve[clen++] = rel;
        if (rel <= tol) break;
    }
    if (it > max_iters) it = max_iters;
    *out_rel_res = rel;
    *out_curve_len = clen;
    return it;
}
"""
    locked_driver = """#include "grid.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_int(const char *buf, const char *key, int defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atoi(p + strlen(pat));
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';
    int n = parse_int(buf, "n", 65);
    int freq = parse_int(buf, "freq", 2);
    int max_sla = parse_int(buf, "max_sla_iters", 16);

    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    double *u_true = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *f = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *u = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    const double PI = 3.14159265358979323846;

    for (int j = 1; j < n - 1; ++j) {
        double y = j * h;
        for (int i = 1; i < n - 1; ++i) {
            double x = i * h;
            u_true[j * n + i] = sin(PI * x) * sin(PI * y) + 0.35 * sin(freq * PI * x) * sin((freq + 1) * PI * y);
        }
    }
    double fnorm = 0.0;
    for (int j = 1; j < n - 1; ++j) {
        for (int i = 1; i < n - 1; ++i) {
            double val = (4.0 * u_true[j * n + i] - u_true[(j - 1) * n + i] - u_true[(j + 1) * n + i]
                        - u_true[j * n + (i - 1)] - u_true[j * n + (i + 1)]) * inv_h2;
            f[j * n + i] = val;
            fnorm += val * val;
        }
    }
    fnorm = sqrt(fnorm);

    double curve[64];
    int clen = 0;
    double reported = 1.0;
    int iters = solve_poisson_2d(n, f, u, 1e-10, 40, &reported, curve, 64, &clen);

    // Independently check residual on boundary-zero u
    double rnorm = 0.0;
    for (int j = 1; j < n - 1; ++j) {
        for (int i = 1; i < n - 1; ++i) {
            double au = (4.0 * u[j * n + i] - u[(j - 1) * n + i] - u[(j + 1) * n + i]
                       - u[j * n + (i - 1)] - u[j * n + (i + 1)]) * inv_h2;
            double r = f[j * n + i] - au;
            rnorm += r * r;
        }
    }
    double rel_res = rnorm >= 0.0 ? sqrt(rnorm) / fnorm : 1.0;
    double conv_fac = (iters > 0 && rel_res > 0.0) ? pow(rel_res, 1.0 / (double)iters) : 1.0;
    int acc_ok = isfinite(rel_res) && rel_res <= 1e-10 && iters <= max_sla && conv_fac <= 0.15;

    printf("{\\"rel_residual\\":%.6e,\\"iters\\":%d,\\"baseline_iters\\":2000,\\"conv_factor\\":%.4f,\\"accuracy_passed\\":%s,\\"residual_curve\\":[",
           rel_res, iters, conv_fac, acc_ok ? "true" : "false");
    for (int i = 0; i < clen; ++i) printf("%s%.4e", i ? "," : "", curve[i]);
    printf("],\\"error_grid\\":[");
    int gsz = 16;
    for (int r = 0; r < gsz; ++r) {
        printf("%s[", r ? "," : "");
        int jj = 1 + (r * (n - 2)) / gsz;
        for (int c = 0; c < gsz; ++c) {
            int ii = 1 + (c * (n - 2)) / gsz;
            double e = fabs(u[jj * n + ii] - u_true[jj * n + ii]);
            printf("%s%.3e", c ? "," : "", e);
        }
        printf("]");
    }
    printf("]}\\n");
    free(u_true); free(f); free(u);
    return 0;
}
"""
    return {
        "slug": "CEED/libCEED",
        "lic": "BSD-2-Clause",
        "split": "train",
        "subtrack": "1e_poisson2d_mesh_indep_c",
        "lang": "c",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-10,
        "baseline_iters": 2000.0,
        "starter": {"grid.h": header, "smoother.c": starter_smoother, "hierarchy.c": starter_hierarchy},
        "gold": {"grid.h": header, "smoother.c": gold_smoother, "hierarchy.c": gold_hierarchy},
        "locked_driver": {"driver_eval.c": locked_driver},
        "target_contract": contract_c("hierarchy.c", extra_srcs=["smoother.c"]),
        "driver_contract": contract_c("driver_eval.c", extra_srcs=["smoother.c", "hierarchy.c"]),
        "public_cases": [
            num_case([], {"n": 33, "freq": 2, "max_sla_iters": 16}),
            num_case([], {"n": 65, "freq": 3, "max_sla_iters": 16}),
        ],
        "private_cases": [
            num_case([], {"n": 65, "freq": 5, "max_sla_iters": 16}),
            num_case([], {"n": 129, "freq": 4, "max_sla_iters": 16}),
        ],
        "prompt": (
            "You are optimizing a multi-file C 2D elliptic Poisson PDE solver accompanied by upstream `CEED/libCEED` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `grid.h`: `smooth_level`, `compute_residual_norm`, and `solve_poisson_2d`.\n"
            "- `smoother.c`: discrete 5-point Laplacian relaxation and residual evaluation on an `n x n` grid (`n = 2^k + 1`, zero Dirichlet boundary).\n"
            "- `hierarchy.c`: iterative solver returning iteration count, final relative residual, and per-iteration residual history.\n"
            "The driver compiles `driver_eval.c`, `smoother.c`, and `hierarchy.c`, independently verifies `||f - A u||_2 / ||f||_2`, computes the average per-iteration convergence factor `rel_res^(1/iters)`, and renders residual/error diagnostics.\n\n"
            "### Problem & SLA\n"
            "- Grid resolutions range from `33x33` up to `129x129` (`16,129` interior unknowns).\n"
            "- Current single-grid baseline converges mesh-dependently, needing thousands of iterations on `129x129`.\n"
            "- Required SLA: mesh-independent convergence with `rel_residual <= 1e-10`, `iters <= 16`, and average convergence factor `<= 0.15` across all grid sizes."
        ),
        "think_design": "Single-grid relaxation stalls on low-frequency error modes as grid size grows. I will upgrade `smoother.c` to in-place red-black relaxation and implement a recursive multi-level correction hierarchy with full-weighting restriction, bilinear prolongation, and exact coarsest-grid solve in `hierarchy.c`.",
        "summary": "Implemented multi-level elliptic solver in `smoother.c` and `hierarchy.c`, achieving mesh-independent convergence in ~10 iterations (`conv_factor < 0.10`, `rel_residual <= 1e-10`) up to `129x129`.",
    }


# =============================================================================
# Task 6 (1f, train, C++): ddemidov/amgcl — 3D Elliptic Poisson Mesh-Independent Solver
# =============================================================================

def _spec_1f_cpp_amgcl() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

void relax_3d(std::vector<double> &u, const std::vector<double> &f, int n, int sweeps);
double residual_norm_3d(const std::vector<double> &u, const std::vector<double> &f, int n);
int solve_poisson_3d(int n, const std::vector<double> &f, std::vector<double> &u,
                     double tol, int max_iters, double &out_rel_res, std::vector<double> &curve);
"""
    starter_relax = """#include "grid3d.hpp"
#include <cmath>

static inline size_t idx3(int i, int j, int k, int n) {
    return ((size_t)k * n + j) * n + i;
}

void relax_3d(std::vector<double> &u, const std::vector<double> &f, int n, int sweeps) {
    double h = 1.0 / (double)(n - 1);
    double h2 = h * h;
    std::vector<double> tmp = u;
    for (int s = 0; s < sweeps; ++s) {
        for (int k = 1; k < n - 1; ++k) {
            for (int j = 1; j < n - 1; ++j) {
                for (int i = 1; i < n - 1; ++i) {
                    double nb = u[idx3(i-1,j,k,n)] + u[idx3(i+1,j,k,n)]
                              + u[idx3(i,j-1,k,n)] + u[idx3(i,j+1,k,n)]
                              + u[idx3(i,j,k-1,n)] + u[idx3(i,j,k+1,n)];
                    tmp[idx3(i,j,k,n)] = (h2 * f[idx3(i,j,k,n)] + nb) / 6.0;
                }
            }
        }
        u.swap(tmp);
    }
}

double residual_norm_3d(const std::vector<double> &u, const std::vector<double> &f, int n) {
    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    double s = 0.0;
    for (int k = 1; k < n - 1; ++k) {
        for (int j = 1; j < n - 1; ++j) {
            for (int i = 1; i < n - 1; ++i) {
                double au = (6.0 * u[idx3(i,j,k,n)]
                           - u[idx3(i-1,j,k,n)] - u[idx3(i+1,j,k,n)]
                           - u[idx3(i,j-1,k,n)] - u[idx3(i,j+1,k,n)]
                           - u[idx3(i,j,k-1,n)] - u[idx3(i,j,k+1,n)]) * inv_h2;
                double r = f[idx3(i,j,k,n)] - au;
                s += r * r;
            }
        }
    }
    return std::sqrt(s);
}
"""
    starter_solver = """#include "grid3d.hpp"
#include <cmath>

int solve_poisson_3d(int n, const std::vector<double> &f, std::vector<double> &u,
                     double tol, int max_iters, double &out_rel_res, std::vector<double> &curve) {
    double fnorm = 0.0;
    for (int k = 1; k < n - 1; ++k)
        for (int j = 1; j < n - 1; ++j)
            for (int i = 1; i < n - 1; ++i) {
                double v = f[((size_t)k * n + j) * n + i];
                fnorm += v * v;
            }
    fnorm = std::sqrt(fnorm);
    if (fnorm == 0.0) fnorm = 1.0;

    curve.clear();
    double rel = 1.0;
    int it = 0;
    for (it = 1; it <= max_iters; ++it) {
        relax_3d(u, f, n, 3);
        rel = residual_norm_3d(u, f, n) / fnorm;
        curve.push_back(rel);
        if (rel <= tol) break;
    }
    if (it > max_iters) it = max_iters;
    out_rel_res = rel;
    return it;
}
"""
    gold_relax = """#include "grid3d.hpp"
#include <cmath>

static inline size_t idx3(int i, int j, int k, int n) {
    return ((size_t)k * n + j) * n + i;
}

void relax_3d(std::vector<double> &u, const std::vector<double> &f, int n, int sweeps) {
    double h = 1.0 / (double)(n - 1);
    double h2 = h * h;
    for (int s = 0; s < sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            for (int k = 1; k < n - 1; ++k) {
                for (int j = 1; j < n - 1; ++j) {
                    int i0 = 1 + ((j + k + color) & 1);
                    for (int i = i0; i < n - 1; i += 2) {
                        double nb = u[idx3(i-1,j,k,n)] + u[idx3(i+1,j,k,n)]
                                  + u[idx3(i,j-1,k,n)] + u[idx3(i,j+1,k,n)]
                                  + u[idx3(i,j,k-1,n)] + u[idx3(i,j,k+1,n)];
                        u[idx3(i,j,k,n)] = (h2 * f[idx3(i,j,k,n)] + nb) / 6.0;
                    }
                }
            }
        }
    }
}

double residual_norm_3d(const std::vector<double> &u, const std::vector<double> &f, int n) {
    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    double s = 0.0;
    for (int k = 1; k < n - 1; ++k) {
        for (int j = 1; j < n - 1; ++j) {
            for (int i = 1; i < n - 1; ++i) {
                double au = (6.0 * u[idx3(i,j,k,n)]
                           - u[idx3(i-1,j,k,n)] - u[idx3(i+1,j,k,n)]
                           - u[idx3(i,j-1,k,n)] - u[idx3(i,j+1,k,n)]
                           - u[idx3(i,j,k-1,n)] - u[idx3(i,j,k+1,n)]) * inv_h2;
                double r = f[idx3(i,j,k,n)] - au;
                s += r * r;
            }
        }
    }
    return std::sqrt(s);
}
"""
    gold_solver = """#include "grid3d.hpp"
#include <cmath>

static inline size_t idx3(int i, int j, int k, int n) {
    return ((size_t)k * n + j) * n + i;
}

static void vcycle3d(std::vector<double> &u, const std::vector<double> &f, int n) {
    if (n <= 3) {
        if (n == 3) {
            double h = 0.5;
            u[idx3(1,1,1,3)] = (h * h * f[idx3(1,1,1,3)]) / 6.0;
        }
        return;
    }
    relax_3d(u, f, n, 2);

    int nc = (n - 1) / 2 + 1;
    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    std::vector<double> r((size_t)n * n * n, 0.0);
    for (int k = 1; k < n - 1; ++k) {
        for (int j = 1; j < n - 1; ++j) {
            for (int i = 1; i < n - 1; ++i) {
                double au = (6.0 * u[idx3(i,j,k,n)]
                           - u[idx3(i-1,j,k,n)] - u[idx3(i+1,j,k,n)]
                           - u[idx3(i,j-1,k,n)] - u[idx3(i,j+1,k,n)]
                           - u[idx3(i,j,k-1,n)] - u[idx3(i,j,k+1,n)]) * inv_h2;
                r[idx3(i,j,k,n)] = f[idx3(i,j,k,n)] - au;
            }
        }
    }

    // 27-point full-weighting 3D restriction
    std::vector<double> fc((size_t)nc * nc * nc, 0.0);
    for (int kc = 1; kc < nc - 1; ++kc) {
        int kf = 2 * kc;
        for (int jc = 1; jc < nc - 1; ++jc) {
            int jf = 2 * jc;
            for (int ic = 1; ic < nc - 1; ++ic) {
                int if_ = 2 * ic;
                double sum = 0.0;
                for (int dk = -1; dk <= 1; ++dk) {
                    double wk = (dk == 0) ? 0.5 : 0.25;
                    for (int dj = -1; dj <= 1; ++dj) {
                        double wj = (dj == 0) ? 0.5 : 0.25;
                        for (int di = -1; di <= 1; ++di) {
                            double wi = (di == 0) ? 0.5 : 0.25;
                            sum += wi * wj * wk * r[idx3(if_+di, jf+dj, kf+dk, n)];
                        }
                    }
                }
                fc[idx3(ic,jc,kc,nc)] = sum;
            }
        }
    }

    std::vector<double> ec((size_t)nc * nc * nc, 0.0);
    vcycle3d(ec, fc, nc);

    // Trilinear prolongation + correction
    for (int kc = 0; kc < nc - 1; ++kc) {
        int kf = 2 * kc;
        for (int jc = 0; jc < nc - 1; ++jc) {
            int jf = 2 * jc;
            for (int ic = 0; ic < nc - 1; ++ic) {
                int if_ = 2 * ic;
                double c000 = ec[idx3(ic,jc,kc,nc)];
                double c100 = ec[idx3(ic+1,jc,kc,nc)];
                double c010 = ec[idx3(ic,jc+1,kc,nc)];
                double c110 = ec[idx3(ic+1,jc+1,kc,nc)];
                double c001 = ec[idx3(ic,jc,kc+1,nc)];
                double c101 = ec[idx3(ic+1,jc,kc+1,nc)];
                double c011 = ec[idx3(ic,jc+1,kc+1,nc)];
                double c111 = ec[idx3(ic+1,jc+1,kc+1,nc)];
                for (int dk = 0; dk <= 1; ++dk) {
                    int kk = kf + dk;
                    if (kk <= 0 || kk >= n - 1) continue;
                    double wz1 = dk ? 0.5 : 1.0, wz2 = dk ? 0.5 : 0.0;
                    for (int dj = 0; dj <= 1; ++dj) {
                        int jj = jf + dj;
                        if (jj <= 0 || jj >= n - 1) continue;
                        double wy1 = dj ? 0.5 : 1.0, wy2 = dj ? 0.5 : 0.0;
                        for (int di = 0; di <= 1; ++di) {
                            int ii = if_ + di;
                            if (ii <= 0 || ii >= n - 1) continue;
                            double wx1 = di ? 0.5 : 1.0, wx2 = di ? 0.5 : 0.0;
                            double val = wz1 * (wy1 * (wx1 * c000 + wx2 * c100) + wy2 * (wx1 * c010 + wx2 * c110))
                                       + wz2 * (wy1 * (wx1 * c001 + wx2 * c101) + wy2 * (wx1 * c011 + wx2 * c111));
                            u[idx3(ii,jj,kk,n)] += val;
                        }
                    }
                }
            }
        }
    }
    relax_3d(u, f, n, 2);
}

int solve_poisson_3d(int n, const std::vector<double> &f, std::vector<double> &u,
                     double tol, int max_iters, double &out_rel_res, std::vector<double> &curve) {
    double fnorm = 0.0;
    for (int k = 1; k < n - 1; ++k)
        for (int j = 1; j < n - 1; ++j)
            for (int i = 1; i < n - 1; ++i) {
                double v = f[idx3(i,j,k,n)];
                fnorm += v * v;
            }
    fnorm = std::sqrt(fnorm);
    if (fnorm == 0.0) fnorm = 1.0;

    curve.clear();
    double rel = 1.0;
    int it = 0;
    for (it = 1; it <= max_iters; ++it) {
        vcycle3d(u, f, n);
        rel = residual_norm_3d(u, f, n) / fnorm;
        curve.push_back(rel);
        if (rel <= tol) break;
    }
    if (it > max_iters) it = max_iters;
    out_rel_res = rel;
    return it;
}
"""
    locked_driver = """#include "grid3d.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static inline size_t idx3(int i, int j, int k, int n) {
    return ((size_t)k * n + j) * n + i;
}

static int parse_int(const std::string &s, const char *key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int n = parse_int(input, "n", 17);
    int freq = parse_int(input, "freq", 2);
    int max_sla = parse_int(input, "max_sla_iters", 16);

    double h = 1.0 / (double)(n - 1);
    double inv_h2 = 1.0 / (h * h);
    const double PI = 3.14159265358979323846;
    std::vector<double> u_true((size_t)n*n*n, 0.0), f((size_t)n*n*n, 0.0), u((size_t)n*n*n, 0.0);
    for (int k = 1; k < n - 1; ++k) {
        double z = k * h;
        for (int j = 1; j < n - 1; ++j) {
            double y = j * h;
            for (int i = 1; i < n - 1; ++i) {
                double x = i * h;
                u_true[idx3(i,j,k,n)] = std::sin(PI*x)*std::sin(PI*y)*std::sin(PI*z)
                                      + 0.3*std::sin(freq*PI*x)*std::sin((freq+1)*PI*y)*std::sin(2*PI*z);
            }
        }
    }
    double fnorm = 0.0;
    for (int k = 1; k < n - 1; ++k) {
        for (int j = 1; j < n - 1; ++j) {
            for (int i = 1; i < n - 1; ++i) {
                double val = (6.0*u_true[idx3(i,j,k,n)] - u_true[idx3(i-1,j,k,n)] - u_true[idx3(i+1,j,k,n)]
                            - u_true[idx3(i,j-1,k,n)] - u_true[idx3(i,j+1,k,n)]
                            - u_true[idx3(i,j,k-1,n)] - u_true[idx3(i,j,k+1,n)]) * inv_h2;
                f[idx3(i,j,k,n)] = val;
                fnorm += val * val;
            }
        }
    }
    fnorm = std::sqrt(fnorm);

    double rep = 1.0;
    std::vector<double> curve;
    int iters = solve_poisson_3d(n, f, u, 1e-10, 35, rep, curve);

    double rnorm = 0.0;
    for (int k = 1; k < n - 1; ++k) {
        for (int j = 1; j < n - 1; ++j) {
            for (int i = 1; i < n - 1; ++i) {
                double au = (6.0*u[idx3(i,j,k,n)] - u[idx3(i-1,j,k,n)] - u[idx3(i+1,j,k,n)]
                           - u[idx3(i,j-1,k,n)] - u[idx3(i,j+1,k,n)]
                           - u[idx3(i,j,k-1,n)] - u[idx3(i,j,k+1,n)]) * inv_h2;
                double r = f[idx3(i,j,k,n)] - au;
                rnorm += r * r;
            }
        }
    }
    double rel_res = std::sqrt(rnorm) / fnorm;
    double conv_fac = (iters > 0 && rel_res > 0.0) ? std::pow(rel_res, 1.0 / (double)iters) : 1.0;
    bool acc_ok = std::isfinite(rel_res) && rel_res <= 1e-10 && iters <= max_sla && conv_fac <= 0.15;

    std::printf("{\\"rel_residual\\":%.6e,\\"iters\\":%d,\\"baseline_iters\\":1500,\\"conv_factor\\":%.4f,\\"accuracy_passed\\":%s,\\"residual_curve\\":[",
                rel_res, iters, conv_fac, acc_ok ? "true" : "false");
    for (size_t i = 0; i < curve.size() && i < 32; ++i) std::printf("%s%.4e", i ? "," : "", curve[i]);
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "ddemidov/amgcl",
        "lic": "MIT",
        "split": "train",
        "subtrack": "1f_poisson3d_mesh_indep_cpp",
        "lang": "cpp",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-10,
        "baseline_iters": 1500.0,
        "starter": {"grid3d.hpp": header, "relax.cpp": starter_relax, "solver3d.cpp": starter_solver},
        "gold": {"grid3d.hpp": header, "relax.cpp": gold_relax, "solver3d.cpp": gold_solver},
        "locked_driver": {"driver_eval.cpp": locked_driver},
        "target_contract": contract_cpp("solver3d.cpp", extra_srcs=["relax.cpp"]),
        "driver_contract": contract_cpp("driver_eval.cpp", extra_srcs=["relax.cpp", "solver3d.cpp"]),
        "public_cases": [
            num_case([], {"n": 17, "freq": 2, "max_sla_iters": 16}),
            num_case([], {"n": 17, "freq": 3, "max_sla_iters": 16}),
        ],
        "private_cases": [
            num_case([], {"n": 33, "freq": 2, "max_sla_iters": 16}),
            num_case([], {"n": 33, "freq": 4, "max_sla_iters": 16}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ 3D elliptic Poisson PDE solver accompanied by upstream `ddemidov/amgcl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `grid3d.hpp`: `relax_3d`, `residual_norm_3d`, and `solve_poisson_3d`.\n"
            "- `relax.cpp`: 7-point 3D stencil relaxation and residual norm on an `n x n x n` grid (`n = 2^k + 1`, zero Dirichlet boundary).\n"
            "- `solver3d.cpp`: iterative solver returning iteration count, final relative residual, and residual curve.\n"
            "The driver independently verifies `||f - A u||_2 / ||f||_2` and average convergence factor `rel_res^(1/iters)`.\n\n"
            "### Problem & SLA\n"
            "- 3D cubic grids from `17^3` up to `33^3` (`29,791` interior unknowns).\n"
            "- Current single-grid baseline requires >1,000 iterations on `33^3`.\n"
            "- Required SLA: mesh-independent convergence with `rel_residual <= 1e-10`, `iters <= 16`, and average convergence factor `<= 0.15`."
        ),
        "think_design": "Single-grid 3D relaxation converges slowly on smooth 3D modes. I will implement 3D checkerboard in-place relaxation in `relax.cpp` and a recursive 3D multi-level solver with 27-point full-weighting restriction and trilinear prolongation in `solver3d.cpp`.",
        "summary": "Implemented 3D multi-level solver in `relax.cpp` and `solver3d.cpp`, converging to `rel_residual <= 1e-10` in ~10 iterations (`conv_factor < 0.10`) on `17^3` and `33^3` grids.",
    }


# =============================================================================
# Task 7 (1g, train, Python): m-reuter/LaPy — Unstructured CSR Algebraic Hierarchy Solver
# =============================================================================

def _spec_1g_py_lapy() -> dict[str, Any]:
    starter_ops = """import math


def csr_matvec(n: int, indptr: list[int], indices: list[int], data: list[float], x: list[float]) -> list[float]:
    y = [0.0] * n
    for i in range(n):
        s = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            s += data[k] * x[indices[k]]
        y[i] = s
    return y


def csr_diag(n: int, indptr: list[int], indices: list[int], data: list[float]) -> list[float]:
    d = [1.0] * n
    for i in range(n):
        for k in range(indptr[i], indptr[i + 1]):
            if indices[k] == i:
                d[i] = data[k]
                break
    return d


def vec_norm(v: list[float]) -> float:
    return math.sqrt(sum(a * a for a in v))
"""
    starter_coarsen = """def build_hierarchy(n: int, indptr: list[int], indices: list[int], data: list[float]) -> list[dict]:
    return [{"n": n, "indptr": indptr, "indices": indices, "data": data}]
"""
    starter_solver = """from csr_ops import csr_diag, csr_matvec, vec_norm
from coarsen import build_hierarchy


def solve_csr_spd(n: int, indptr: list[int], indices: list[int], data: list[float],
                  b: list[float], tol: float = 1e-10, max_iters: int = 40):
    _ = build_hierarchy(n, indptr, indices, data)
    d = csr_diag(n, indptr, indices, data)
    x = [0.0] * n
    bnorm = vec_norm(b) or 1.0
    curve = []
    rel = 1.0
    it = 0
    for it in range(1, max_iters + 1):
        ax = csr_matvec(n, indptr, indices, data, x)
        for i in range(n):
            x[i] += 0.6 * (b[i] - ax[i]) / d[i]
        ax2 = csr_matvec(n, indptr, indices, data, x)
        rel = vec_norm([b[i] - ax2[i] for i in range(n)]) / bnorm
        curve.append(rel)
        if rel <= tol:
            break
    return x, it, rel, curve
"""
    gold_ops = """import math


def csr_matvec(n: int, indptr: list[int], indices: list[int], data: list[float], x: list[float]) -> list[float]:
    y = [0.0] * n
    for i in range(n):
        s = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            s += data[k] * x[indices[k]]
        y[i] = s
    return y


def csr_diag(n: int, indptr: list[int], indices: list[int], data: list[float]) -> list[float]:
    d = [1.0] * n
    for i in range(n):
        for k in range(indptr[i], indptr[i + 1]):
            if indices[k] == i:
                d[i] = data[k]
                break
    return d


def vec_norm(v: list[float]) -> float:
    return math.sqrt(sum(a * a for a in v))


def vec_dot(a: list[float], b: list[float]) -> float:
    return sum(u * v for u, v in zip(a, b))


def dense_cholesky_factor(n: int, A: list[list[float]]) -> list[list[float]]:
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Li = L[i]
        Ai = A[i]
        for j in range(i):
            Lj = L[j]
            s = Ai[j]
            for k in range(j):
                s -= Li[k] * Lj[k]
            Li[j] = s / Lj[j]
        s = Ai[i]
        for k in range(i):
            s -= Li[k] * Li[k]
        Li[i] = math.sqrt(max(s, 1e-18))
    return L


def dense_cholesky_solve(L: list[list[float]], b: list[float]) -> list[float]:
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        Li = L[i]
        s = b[i]
        for k in range(i):
            s -= Li[k] * y[k]
        y[i] = s / Li[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x
"""
    gold_coarsen = """from csr_ops import dense_cholesky_factor


def _rows_from_csr(n: int, indptr: list[int], indices: list[int], data: list[float]):
    rows = []
    diag = [1.0] * n
    for i in range(n):
        row = []
        for k in range(indptr[i], indptr[i + 1]):
            c = indices[k]
            v = data[k]
            row.append((c, v))
            if c == i:
                diag[i] = v
        rows.append(row)
    return rows, diag


def _aggregate_graph(n: int, rows: list[list[tuple[int, float]]], theta: float = 0.25):
    strong = [[] for _ in range(n)]
    for i in range(n):
        max_neg = 0.0
        for c, v in rows[i]:
            if c != i and -v > max_neg:
                max_neg = -v
        thr = theta * max_neg
        if thr > 0.0:
            for c, v in rows[i]:
                if c != i and -v >= thr:
                    strong[i].append(c)

    agg = [-1] * n
    next_agg = 0
    for i in range(n):
        if agg[i] != -1:
            continue
        if all(agg[j] == -1 for j in strong[i]):
            agg[i] = next_agg
            for j in strong[i]:
                agg[j] = next_agg
            next_agg += 1
    for i in range(n):
        if agg[i] != -1:
            continue
        best_a = -1
        for j in strong[i]:
            if agg[j] != -1:
                best_a = agg[j]
                break
        if best_a != -1:
            agg[i] = best_a
        else:
            agg[i] = next_agg
            next_agg += 1
    return agg, next_agg


def _build_smoothed_prolongator(n: int, nc: int, rows, diag, agg: list[int], omega: float = 0.65):
    # Tentative T[i, agg[i]] = 1 -> Smoothed P = (I - omega D^-1 A) T (pure sparse!)
    P_rows = []
    R_rows = [[] for _ in range(nc)]
    for i in range(n):
        acc = {}
        acc[agg[i]] = 1.0
        scale = -omega / max(diag[i], 1e-15)
        for c, v in rows[i]:
            aj = agg[c]
            acc[aj] = acc.get(aj, 0.0) + scale * v
        prow = [(aj, val) for aj, val in acc.items() if abs(val) > 1e-14]
        P_rows.append(prow)
        for aj, val in prow:
            R_rows[aj].append((i, val))
    return P_rows, R_rows


def _galerkin_product(nc: int, rows, P_rows):
    # Compute Ac = P^T A P sparsely
    # First AP[i] = sum_k A[i, k] * P[k]
    ac_maps = [{} for _ in range(nc)]
    for i, arow in enumerate(rows):
        ap_i = {}
        for k, aik in arow:
            for c, pkc in P_rows[k]:
                ap_i[c] = ap_i.get(c, 0.0) + aik * pkc
        for r, pir in P_rows[i]:
            rmap = ac_maps[r]
            for c, ap_ic in ap_i.items():
                rmap[c] = rmap.get(c, 0.0) + pir * ap_ic
    c_rows = []
    c_diag = [1.0] * nc
    for r in range(nc):
        row = [(c, v) for c, v in sorted(ac_maps[r].items()) if abs(v) > 1e-13]
        c_rows.append(row)
        c_diag[r] = ac_maps[r].get(r, 1.0)
    return c_rows, c_diag


def build_hierarchy(n: int, indptr: list[int], indices: list[int], data: list[float]) -> list[dict]:
    rows, diag = _rows_from_csr(n, indptr, indices, data)
    cur_n = n
    levels = []
    for _depth in range(6):
        if cur_n <= 40:
            A_dense = [[0.0] * cur_n for _ in range(cur_n)]
            for i, row in enumerate(rows):
                for c, v in row:
                    A_dense[i][c] = v
            L_chol = dense_cholesky_factor(cur_n, A_dense)
            levels.append({"n": cur_n, "rows": rows, "diag": diag, "P": None, "R": None, "L": L_chol, "coarse": True})
            break
        agg, nc = _aggregate_graph(cur_n, rows, theta=0.25)
        if nc >= int(0.85 * cur_n) or nc < 2:
            A_dense = [[0.0] * cur_n for _ in range(cur_n)]
            for i, row in enumerate(rows):
                for c, v in row:
                    A_dense[i][c] = v
            L_chol = dense_cholesky_factor(cur_n, A_dense)
            levels.append({"n": cur_n, "rows": rows, "diag": diag, "P": None, "R": None, "L": L_chol, "coarse": True})
            break
        P_rows, R_rows = _build_smoothed_prolongator(cur_n, nc, rows, diag, agg, omega=0.65)
        c_rows, c_diag = _galerkin_product(nc, rows, P_rows)
        levels.append({"n": cur_n, "rows": rows, "diag": diag, "P": P_rows, "R": R_rows, "L": None, "coarse": False})
        rows, diag, cur_n = c_rows, c_diag, nc
    if not levels[-1]["coarse"]:
        cn = levels[-1]["n"]
        A_dense = [[0.0] * cn for _ in range(cn)]
        for i, row in enumerate(levels[-1]["rows"]):
            for c, v in row:
                A_dense[i][c] = v
        levels[-1]["L"] = dense_cholesky_factor(cn, A_dense)
        levels[-1]["coarse"] = True
    return levels
"""
    gold_solver = """from csr_ops import csr_matvec, dense_cholesky_solve, vec_dot, vec_norm
from coarsen import build_hierarchy


def _smooth_sgs(lvl: dict, x: list[float], b: list[float], sweeps: int = 1) -> None:
    n = lvl["n"]
    rows = lvl["rows"]
    diag = lvl["diag"]
    for _ in range(sweeps):
        for i in range(n):
            s = b[i]
            for c, v in rows[i]:
                if c != i:
                    s -= v * x[c]
            x[i] = s / diag[i]
        for i in range(n - 1, -1, -1):
            s = b[i]
            for c, v in rows[i]:
                if c != i:
                    s -= v * x[c]
            x[i] = s / diag[i]


def _matvec_rows(rows, x: list[float]) -> list[float]:
    out = [0.0] * len(rows)
    for i, row in enumerate(rows):
        s = 0.0
        for c, v in row:
            s += v * x[c]
        out[i] = s
    return out


def _vcycle(levels: list[dict], idx: int, b: list[float]) -> list[float]:
    lvl = levels[idx]
    if lvl["coarse"] or idx == len(levels) - 1:
        return dense_cholesky_solve(lvl["L"], b)
    n = lvl["n"]
    x = [0.0] * n
    _smooth_sgs(lvl, x, b, sweeps=1)
    ax = _matvec_rows(lvl["rows"], x)
    r = [b[i] - ax[i] for i in range(n)]
    rc = _matvec_rows(lvl["R"], r)
    ec = _vcycle(levels, idx + 1, rc)
    P = lvl["P"]
    for i in range(n):
        s = 0.0
        for c, v in P[i]:
            s += v * ec[c]
        x[i] += s
    _smooth_sgs(lvl, x, b, sweeps=1)
    return x


def solve_csr_spd(n: int, indptr: list[int], indices: list[int], data: list[float],
                  b: list[float], tol: float = 1e-10, max_iters: int = 40):
    levels = build_hierarchy(n, indptr, indices, data)
    bnorm = vec_norm(b) or 1.0
    x = [0.0] * n
    r = list(b)
    z = _vcycle(levels, 0, r)
    p = list(z)
    rz = vec_dot(r, z)
    curve = []
    rel = 1.0
    it = 0
    for it in range(1, max_iters + 1):
        ap = csr_matvec(n, indptr, indices, data, p)
        pap = vec_dot(p, ap)
        if pap <= 1e-30:
            break
        alpha = rz / pap
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
        rel = vec_norm(r) / bnorm
        curve.append(rel)
        if rel <= tol:
            break
        z = _vcycle(levels, 0, r)
        rz_new = vec_dot(r, z)
        beta = rz_new / max(rz, 1e-30)
        for i in range(n):
            p[i] = z[i] + beta * p[i]
        rz = rz_new
    return x, it, rel, curve
"""
    locked_driver = """import json, math, random, sys
from solver import solve_csr_spd


def build_unstructured_spd(gx: int, gy: int, aniso: float, seed: int):
    rng = random.Random(seed)
    n = gx * gy
    perm = list(range(n))
    rng.shuffle(perm)
    rows = [[] for _ in range(n)]
    def edge_kx(x: int, y: int) -> float:
        return 1.0 + 0.5 * math.sin(0.3 * (x + 0.5) + 0.2 * y)

    def edge_ky(x: int, y: int) -> float:
        return aniso * (1.0 + 0.4 * math.cos(0.25 * x - 0.3 * (y + 0.5)))

    for y in range(gy):
        for x in range(gx):
            u = perm[y * gx + x]
            diag = 0.02
            if x > 0:
                w = edge_kx(x - 1, y); rows[u].append((perm[y * gx + x - 1], -w)); diag += w
            if x + 1 < gx:
                w = edge_kx(x, y); rows[u].append((perm[y * gx + x + 1], -w)); diag += w
            if y > 0:
                w = edge_ky(x, y - 1); rows[u].append((perm[(y - 1) * gx + x], -w)); diag += w
            if y + 1 < gy:
                w = edge_ky(x, y); rows[u].append((perm[(y + 1) * gx + x], -w)); diag += w
            rows[u].append((u, diag))
    indptr = [0]
    col_idx = []
    data = []
    for i in range(n):
        rows[i].sort()
        for c, v in rows[i]:
            col_idx.append(c)
            data.append(v)
        indptr.append(len(col_idx))
    return n, indptr, col_idx, data


def matvec(n, indptr, indices, data, x):
    y = [0.0] * n
    for i in range(n):
        s = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            s += data[k] * x[indices[k]]
        y[i] = s
    return y


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    gx = int(cfg.get("gx", 18))
    gy = int(cfg.get("gy", 18))
    aniso = float(cfg.get("aniso", 5.0))
    seed = int(cfg.get("seed", 7))
    max_sla = int(cfg.get("max_sla_iters", 20))

    n, indptr, indices, data = build_unstructured_spd(gx, gy, aniso, seed)
    rng = random.Random(seed + 101)
    x_true = [rng.gauss(0.0, 1.0) for _ in range(n)]
    b = matvec(n, indptr, indices, data, x_true)
    bnorm = math.sqrt(sum(v * v for v in b)) or 1.0

    x, iters, _rep, curve = solve_csr_spd(n, indptr, indices, data, b, tol=1e-10, max_iters=45)
    if len(x) == n and all(math.isfinite(v) for v in x):
        ax = matvec(n, indptr, indices, data, x)
        rel_res = math.sqrt(sum((b[i] - ax[i]) ** 2 for i in range(n))) / bnorm
    else:
        rel_res = 1.0
    conv_fac = (rel_res ** (1.0 / max(1, iters))) if (iters > 0 and rel_res > 0.0) else 1.0
    acc_ok = bool(math.isfinite(rel_res) and rel_res <= 1e-10 and iters <= max_sla and conv_fac <= 0.15)
    print(json.dumps({
        "rel_residual": rel_res,
        "iters": int(iters),
        "baseline_iters": 1200,
        "conv_factor": round(conv_fac, 4),
        "accuracy_passed": acc_ok,
        "residual_curve": [float(v) for v in curve[:32]],
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "m-reuter/LaPy",
        "lic": "MIT",
        "split": "train",
        "subtrack": "1g_algebraic_csr_py",
        "lang": "python",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-10,
        "baseline_iters": 1200.0,
        "starter": {"csr_ops.py": starter_ops, "coarsen.py": starter_coarsen, "solver.py": starter_solver},
        "gold": {"csr_ops.py": gold_ops, "coarsen.py": gold_coarsen, "solver.py": gold_solver},
        "locked_driver": {"_driver.py": locked_driver},
        "target_contract": contract_py("solver.py"),
        "driver_contract": contract_py("_driver.py"),
        "public_cases": [
            num_case([], {"gx": 16, "gy": 16, "aniso": 4.0, "seed": 7, "max_sla_iters": 20}),
            num_case([], {"gx": 18, "gy": 18, "aniso": 6.0, "seed": 19, "max_sla_iters": 20}),
        ],
        "private_cases": [
            num_case([], {"gx": 20, "gy": 20, "aniso": 8.0, "seed": 31, "max_sla_iters": 20}),
            num_case([], {"gx": 22, "gy": 20, "aniso": 10.0, "seed": 47, "max_sla_iters": 20}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python sparse SPD linear solver for unstructured CSR matrices (no geometric coordinates are provided; standard library only) accompanied by upstream `m-reuter/LaPy` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `csr_ops.py`: CSR matrix-vector product and diagonal extraction helpers.\n"
            "- `coarsen.py`: `build_hierarchy(n, indptr, indices, data)` constructing a multi-level operator hierarchy purely from the CSR graph.\n"
            "- `solver.py`: `solve_csr_spd(n, indptr, indices, data, b, tol=1e-10, max_iters=40)` returning `(x, iters, rel_res, curve)`.\n"
            "The driver independently checks `||b - A x||_2 / ||b||_2` and average convergence factor `rel_res^(1/iters)`.\n\n"
            "### Problem & SLA\n"
            "- Unstructured variable-coefficient anisotropic SPD CSR systems (`n = 256..440`, anisotropy up to `10x`).\n"
            "- Current starter baseline requires >1,000 iterations and fails within 45 iterations.\n"
            "- Required SLA: `rel_residual <= 1e-10`, `iters <= 20`, and average convergence factor `<= 0.15` across all problem sizes."
        ),
        "think_design": "Without geometric coordinates or external libraries, a pure-Python algebraic hierarchy is required. I will build strength-of-connection graph aggregation, sparse smoothed prolongation, and sparse coarse operators in `coarsen.py`, with symmetric relaxation and an accelerated outer Krylov loop in `solver.py`.",
        "summary": "Implemented purely algebraic sparse smoothed-aggregation hierarchy in `coarsen.py` and accelerated outer solve in `solver.py`, achieving `rel_residual <= 1e-10` in ~9–12 iterations (`conv_factor < 0.12`).",
    }


# =============================================================================
# Task 8 (1h, dev, Rust): trixi-framework/Trixi.jl — 2D Jump-Diffusion Elliptic Solver
# =============================================================================

def _spec_1h_rust_trixi() -> dict[str, Any]:
    stencil_rs = """pub struct JumpGrid {
    pub n: usize,
    pub kx: Vec<f64>, // harmonic face diffusion along x, size n*n
    pub ky: Vec<f64>, // harmonic face diffusion along y, size n*n
}

impl JumpGrid {
    pub fn apply(&self, u: &[f64], out: &mut [f64]) {
        let n = self.n;
        let h = 1.0 / (n - 1) as f64;
        let inv_h2 = 1.0 / (h * h);
        for v in out.iter_mut() {
            *v = 0.0;
        }
        for j in 1..(n - 1) {
            for i in 1..(n - 1) {
                let id = j * n + i;
                let kw = self.kx[j * n + (i - 1)];
                let ke = self.kx[j * n + i];
                let ks = self.ky[(j - 1) * n + i];
                let kn = self.ky[j * n + i];
                let d = kw + ke + ks + kn;
                out[id] = (d * u[id] - kw * u[id - 1] - ke * u[id + 1] - ks * u[id - n] - kn * u[id + n]) * inv_h2;
            }
        }
    }
}
"""
    starter_transfer = """use crate::stencil::JumpGrid;

pub fn smooth(g: &JumpGrid, u: &mut [f64], f: &[f64], sweeps: usize) {
    let n = g.n;
    let h = 1.0 / (n - 1) as f64;
    let h2 = h * h;
    let mut tmp = u.to_vec();
    for _ in 0..sweeps {
        for j in 1..(n - 1) {
            for i in 1..(n - 1) {
                let id = j * n + i;
                let kw = g.kx[j * n + (i - 1)];
                let ke = g.kx[j * n + i];
                let ks = g.ky[(j - 1) * n + i];
                let kn = g.ky[j * n + i];
                let d = kw + ke + ks + kn;
                tmp[id] = (h2 * f[id] + kw * u[id - 1] + ke * u[id + 1] + ks * u[id - n] + kn * u[id + n]) / d;
            }
        }
        u.copy_from_slice(&tmp);
    }
}
"""
    starter_solver = """use crate::stencil::JumpGrid;
use crate::transfer::smooth;

pub fn solve_jump_elliptic(g: &JumpGrid, f: &[f64], tol: f64, max_iters: usize) -> (Vec<f64>, usize, f64, Vec<f64>) {
    let n = g.n;
    let mut u = vec![0.0f64; n * n];
    let mut au = vec![0.0f64; n * n];
    let fnorm = f.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    let mut curve = Vec::new();
    let mut rel = 1.0;
    let mut it = 0usize;
    for k in 1..=max_iters {
        it = k;
        smooth(g, &mut u, f, 4);
        g.apply(&u, &mut au);
        let rn = f.iter().zip(au.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
        rel = rn / fnorm;
        curve.push(rel);
        if rel <= tol {
            break;
        }
    }
    (u, it, rel, curve)
}
"""
    gold_transfer = """use crate::stencil::JumpGrid;

pub fn smooth(g: &JumpGrid, u: &mut [f64], f: &[f64], sweeps: usize) {
    let n = g.n;
    let h = 1.0 / (n - 1) as f64;
    let h2 = h * h;
    for _ in 0..sweeps {
        for color in 0..2 {
            for j in 1..(n - 1) {
                let mut i = 1 + ((j + color) & 1);
                while i < n - 1 {
                    let id = j * n + i;
                    let kw = g.kx[j * n + (i - 1)];
                    let ke = g.kx[j * n + i];
                    let ks = g.ky[(j - 1) * n + i];
                    let kn = g.ky[j * n + i];
                    let d = kw + ke + ks + kn;
                    u[id] = (h2 * f[id] + kw * u[id - 1] + ke * u[id + 1] + ks * u[id - n] + kn * u[id + n]) / d;
                    i += 2;
                }
            }
        }
    }
}

pub fn coarsen_grid(g: &JumpGrid) -> JumpGrid {
    let n = g.n;
    let nc = (n - 1) / 2 + 1;
    let mut kx = vec![1.0f64; nc * nc];
    let mut ky = vec![1.0f64; nc * nc];
    for jc in 0..nc {
        let jf = (2 * jc).min(n - 1);
        for ic in 0..(nc - 1) {
            let if_ = 2 * ic;
            // Harmonic average along series edges + arithmetic across transverse
            let k1 = g.kx[jf * n + if_];
            let k2 = g.kx[jf * n + if_ + 1];
            kx[jc * nc + ic] = 2.0 * k1 * k2 / (k1 + k2).max(1e-30);
        }
    }
    for jc in 0..(nc - 1) {
        let jf = 2 * jc;
        for ic in 0..nc {
            let if_ = (2 * ic).min(n - 1);
            let k1 = g.ky[jf * n + if_];
            let k2 = g.ky[(jf + 1) * n + if_];
            ky[jc * nc + ic] = 2.0 * k1 * k2 / (k1 + k2).max(1e-30);
        }
    }
    JumpGrid { n: nc, kx, ky }
}

pub fn restrict_fw(r: &[f64], n: usize, fc: &mut [f64], nc: usize) {
    for v in fc.iter_mut() {
        *v = 0.0;
    }
    for jc in 1..(nc - 1) {
        let jf = 2 * jc;
        for ic in 1..(nc - 1) {
            let if_ = 2 * ic;
            fc[jc * nc + ic] = 0.25 * r[jf * n + if_]
                + 0.125 * (r[(jf - 1) * n + if_] + r[(jf + 1) * n + if_] + r[jf * n + if_ - 1] + r[jf * n + if_ + 1])
                + 0.0625 * (r[(jf - 1) * n + if_ - 1] + r[(jf - 1) * n + if_ + 1]
                          + r[(jf + 1) * n + if_ - 1] + r[(jf + 1) * n + if_ + 1]);
        }
    }
}

pub fn prolong_add(ec: &[f64], nc: usize, u: &mut [f64], n: usize) {
    for jc in 0..(nc - 1) {
        let jf = 2 * jc;
        for ic in 0..(nc - 1) {
            let if_ = 2 * ic;
            let e00 = ec[jc * nc + ic];
            let e10 = ec[jc * nc + ic + 1];
            let e01 = ec[(jc + 1) * nc + ic];
            let e11 = ec[(jc + 1) * nc + ic + 1];
            if jf > 0 && if_ > 0 { u[jf * n + if_] += e00; }
            if jf > 0 && if_ + 1 < n - 1 { u[jf * n + if_ + 1] += 0.5 * (e00 + e10); }
            if jf + 1 < n - 1 && if_ > 0 { u[(jf + 1) * n + if_] += 0.5 * (e00 + e01); }
            if jf + 1 < n - 1 && if_ + 1 < n - 1 { u[(jf + 1) * n + if_ + 1] += 0.25 * (e00 + e10 + e01 + e11); }
        }
    }
}
"""
    gold_solver = """use crate::stencil::JumpGrid;
use crate::transfer::{coarsen_grid, prolong_add, restrict_fw, smooth};

fn build_levels(g: &JumpGrid) -> Vec<JumpGrid> {
    let mut lvls = Vec::new();
    lvls.push(JumpGrid { n: g.n, kx: g.kx.clone(), ky: g.ky.clone() });
    while lvls.last().unwrap().n > 3 {
        let next = coarsen_grid(lvls.last().unwrap());
        lvls.push(next);
    }
    lvls
}

fn cycle(lvls: &[JumpGrid], idx: usize, u: &mut [f64], f: &[f64]) {
    let g = &lvls[idx];
    let n = g.n;
    if idx == lvls.len() - 1 || n <= 3 {
        smooth(g, u, f, 20);
        return;
    }
    smooth(g, u, f, 2);
    let mut au = vec![0.0f64; n * n];
    g.apply(u, &mut au);
    let mut r = vec![0.0f64; n * n];
    for i in 0..(n * n) {
        r[i] = f[i] - au[i];
    }
    let nc = lvls[idx + 1].n;
    let mut fc = vec![0.0f64; nc * nc];
    restrict_fw(&r, n, &mut fc, nc);
    let mut ec = vec![0.0f64; nc * nc];
    cycle(lvls, idx + 1, &mut ec, &fc);
    prolong_add(&ec, nc, u, n);
    smooth(g, u, f, 2);
}

pub fn solve_jump_elliptic(g: &JumpGrid, f: &[f64], tol: f64, max_iters: usize) -> (Vec<f64>, usize, f64, Vec<f64>) {
    let lvls = build_levels(g);
    let n = g.n;
    let m = n * n;
    let fnorm = f.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);

    // Preconditioned conjugate gradient with symmetric multi-level cycle preconditioner
    let mut u = vec![0.0f64; m];
    let mut r = f.to_vec();
    let mut z = vec![0.0f64; m];
    cycle(&lvls, 0, &mut z, &r);
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    let mut ap = vec![0.0f64; m];
    let mut curve = Vec::new();
    let mut rel = 1.0;
    let mut it = 0usize;

    for k in 1..=max_iters {
        it = k;
        g.apply(&p, &mut ap);
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if pap <= 1e-30 {
            break;
        }
        let alpha = rz / pap;
        let mut rn2 = 0.0;
        for i in 0..m {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            rn2 += r[i] * r[i];
        }
        rel = rn2.sqrt() / fnorm;
        curve.push(rel);
        if rel <= tol {
            break;
        }
        for v in z.iter_mut() {
            *v = 0.0;
        }
        cycle(&lvls, 0, &mut z, &r);
        let rz_new: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz.max(1e-30);
        for i in 0..m {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    (u, it, rel, curve)
}
"""
    locked_driver = """mod stencil;
mod transfer;
mod solver;

use stencil::JumpGrid;
use std::io::Read;

fn parse_f64(s: &str, key: &str, defv: f64) -> f64 {
    let pat = format!("\\"{}\\":", key);
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        let num: String = rest.chars().skip_while(|c| c.is_whitespace())
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == 'e' || *c == 'E' || *c == '-' || *c == '+')
            .collect();
        if let Ok(v) = num.parse::<f64>() {
            return v;
        }
    }
    defv
}

fn main() {
    let mut buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut buf);
    let n = parse_f64(&buf, "n", 65.0) as usize;
    let jump = parse_f64(&buf, "jump", 50.0);
    let max_sla = parse_f64(&buf, "max_sla_iters", 20.0) as usize;
    let h = 1.0 / (n - 1) as f64;

    let cell_k = |x: f64, y: f64| -> f64 {
        if x >= 0.25 && x <= 0.75 && y >= 0.25 && y <= 0.75 {
            jump
        } else {
            1.0
        }
    };
    let mut kx = vec![1.0f64; n * n];
    let mut ky = vec![1.0f64; n * n];
    for j in 0..n {
        let y = j as f64 * h;
        for i in 0..(n - 1) {
            let x = (i as f64 + 0.5) * h;
            kx[j * n + i] = cell_k(x, y);
        }
    }
    for j in 0..(n - 1) {
        let y = (j as f64 + 0.5) * h;
        for i in 0..n {
            let x = i as f64 * h;
            ky[j * n + i] = cell_k(x, y);
        }
    }
    let g = JumpGrid { n, kx, ky };

    let pi = std::f64::consts::PI;
    let mut u_true = vec![0.0f64; n * n];
    for j in 1..(n - 1) {
        let y = j as f64 * h;
        for i in 1..(n - 1) {
            let x = i as f64 * h;
            u_true[j * n + i] = (pi * x).sin() * (pi * y).sin() + 0.25 * (3.0 * pi * x).sin() * (2.0 * pi * y).sin();
        }
    }
    let mut f = vec![0.0f64; n * n];
    g.apply(&u_true, &mut f);
    let fnorm = f.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);

    let (u, iters, _rep, curve) = solver::solve_jump_elliptic(&g, &f, 1e-10, 40);
    let mut au = vec![0.0f64; n * n];
    g.apply(&u, &mut au);
    let rn = f.iter().zip(au.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
    let rel_res = rn / fnorm;
    let conv_fac = if iters > 0 && rel_res > 0.0 { rel_res.powf(1.0 / iters as f64) } else { 1.0 };
    let acc_ok = rel_res.is_finite() && rel_res <= 1e-10 && iters <= max_sla && conv_fac <= 0.22;

    print!("{{\\"rel_residual\\":{:.6e},\\"iters\\":{},\\"baseline_iters\\":2000,\\"conv_factor\\":{:.4},\\"accuracy_passed\\":{},\\"residual_curve\\":[",
           rel_res, iters, conv_fac, if acc_ok { "true" } else { "false" });
    for (idx, v) in curve.iter().take(32).enumerate() {
        print!("{}{:.4e}", if idx > 0 { "," } else { "" }, v);
    }
    print!("],\\"error_grid\\":[");
    let gsz = 16usize;
    for r in 0..gsz {
        print!("{}[", if r > 0 { "," } else { "" });
        let jj = 1 + (r * (n - 2)) / gsz;
        for c in 0..gsz {
            let ii = 1 + (c * (n - 2)) / gsz;
            let e = (u[jj * n + ii] - u_true[jj * n + ii]).abs();
            print!("{}{:.3e}", if c > 0 { "," } else { "" }, e);
        }
        print!("]");
    }
    println!("]}}");
}
"""
    return {
        "slug": "trixi-framework/Trixi.jl",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "1h_jump_elliptic_rust",
        "lang": "rust",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-10,
        "baseline_iters": 2000.0,
        "starter": {"stencil.rs": stencil_rs, "transfer.rs": starter_transfer, "solver.rs": starter_solver},
        "gold": {"stencil.rs": stencil_rs, "transfer.rs": gold_transfer, "solver.rs": gold_solver},
        "locked_driver": {"_driver.rs": locked_driver},
        "target_contract": contract_rust("solver.rs"),
        "driver_contract": contract_rust("_driver.rs"),
        "public_cases": [
            num_case([], {"n": 33, "jump": 25.0, "max_sla_iters": 20}),
            num_case([], {"n": 65, "jump": 50.0, "max_sla_iters": 20}),
        ],
        "private_cases": [
            num_case([], {"n": 65, "jump": 100.0, "max_sla_iters": 22}),
            num_case([], {"n": 129, "jump": 100.0, "max_sla_iters": 22}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust 2D variable-coefficient jump-diffusion elliptic PDE solver (static ELF) accompanied by upstream `trixi-framework/Trixi.jl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `stencil.rs`: `JumpGrid` storing face-centered diffusion coefficients `kx`, `ky` and applying the finite-volume operator `A u`.\n"
            "- `transfer.rs`: relaxation and grid-transfer helpers.\n"
            "- `solver.rs`: `pub fn solve_jump_elliptic(g: &JumpGrid, f: &[f64], tol: f64, max_iters: usize) -> (Vec<f64>, usize, f64, Vec<f64>)`.\n"
            "The static-ELF driver `_driver.rs` independently verifies `||f - A u||_2 / ||f||_2` and per-iteration convergence factor.\n\n"
            "### Problem & SLA\n"
            "- Piecewise-constant conductivity contrast up to `100x` on `33x33` to `129x129` grids.\n"
            "- Starter single-grid smoother requires >2,000 iterations on `129x129`.\n"
            "- Required SLA: mesh-independent convergence with `rel_residual <= 1e-10` and `iters <= 22` across all grid sizes and jump ratios."
        ),
        "think_design": "High-contrast diffusion jumps slow single-grid relaxation severely. I will add red-black relaxation, harmonic-averaged coarse face conductivities, full-weighting restriction, and bilinear prolongation in `transfer.rs`, and accelerate the multi-level cycle with an outer symmetric Krylov iteration in `solver.rs`.",
        "summary": "Implemented multi-level jump-diffusion hierarchy with harmonic coarse coefficients in `transfer.rs` and accelerated outer iteration in `solver.rs`, achieving `rel_residual <= 1e-10` within 20 iterations up to `129x129`.",
    }


def mine_track1(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_1a_c_qdldl,
        _spec_1b_cpp_metis,
        _spec_1c_rust_sprs,
        _spec_1d_go_sparse,
        _spec_1e_c_libceed,
        _spec_1f_cpp_amgcl,
        _spec_1g_py_lapy,
        _spec_1h_rust_trixi,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, 1):
        rec = build_numerical_record(
            sp=fn(),
            track_name=TRACK1_NAME,
            track_tag="t1",
            idx=idx,
            total_in_track=len(builders),
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    return records
