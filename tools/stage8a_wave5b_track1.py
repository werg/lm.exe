"""Track 1: Randomized NLA, Large-Scale Eigen/SVD & Tensor Decomposition (6 tasks: 4 train / 2 dev).

Uses `NumericalOptLoopEnv` (`verifier.kind = "numerical_opt_loop"`).
ZERO algorithmic hints in prompts: only real OSS repo context, multi-file API/CLI contract,
baseline metrics, and strict accuracy / speedup / iteration-reduction SLAs.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5b_common import (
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
# Task 1 (1a, train, C++): erichson/ristretto — Low-Rank SVD Approximation
# =============================================================================

def _spec_1a_cpp_ristretto() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

struct LowRankSvd {
    int m = 0;
    int n = 0;
    int k = 0;
    std::vector<double> U; // m x k row-major
    std::vector<double> S; // k
    std::vector<double> V; // n x k row-major
};

// Build an orthonormal column basis Q (m x l, row-major) approximating the column space of A (m x n).
std::vector<double> build_orthonormal_basis(const std::vector<double>& A, int m, int n, int k, int oversample, unsigned int seed);

// Compute a rank-k SVD approximation A ~= U diag(S) V^T.
LowRankSvd compute_low_rank_svd(const std::vector<double>& A, int m, int n, int k, unsigned int seed);
"""
    starter_sketch = """#include "lowrank.hpp"
#include <cmath>

std::vector<double> build_orthonormal_basis(const std::vector<double>& A, int m, int n, int k, int oversample, unsigned int seed) {
    (void)A; (void)n; (void)oversample; (void)seed;
    int l = k < m ? k : m;
    std::vector<double> Q((size_t)m * l, 0.0);
    for (int i = 0; i < l; ++i) Q[(size_t)i * l + i] = 1.0;
    return Q;
}
"""
    starter_proj = """#include "lowrank.hpp"
#include <algorithm>
#include <cmath>

static void jacobi_sym_eig(int n, std::vector<double>& M, std::vector<double>& eigvals, std::vector<double>& eigvecs) {
    eigvecs.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) eigvecs[(size_t)i * n + i] = 1.0;
    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += M[(size_t)p * n + q] * M[(size_t)p * n + q];
        if (std::sqrt(off) < 1e-13) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = M[(size_t)p * n + q];
                if (std::fabs(apq) < 1e-15) continue;
                double app = M[(size_t)p * n + p];
                double aqq = M[(size_t)q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                M[(size_t)p * n + p] = app - t * apq;
                M[(size_t)q * n + q] = aqq + t * apq;
                M[(size_t)p * n + q] = 0.0;
                M[(size_t)q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = M[(size_t)r * n + p];
                    double arq = M[(size_t)r * n + q];
                    M[(size_t)r * n + p] = M[(size_t)p * n + r] = c * arp - s * arq;
                    M[(size_t)r * n + q] = M[(size_t)q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vp = eigvecs[(size_t)r * n + p];
                    double vq = eigvecs[(size_t)r * n + q];
                    eigvecs[(size_t)r * n + p] = c * vp - s * vq;
                    eigvecs[(size_t)r * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    eigvals.resize(n);
    for (int i = 0; i < n; ++i) eigvals[i] = M[(size_t)i * n + i];
}

LowRankSvd compute_low_rank_svd(const std::vector<double>& A, int m, int n, int k, unsigned int seed) {
    (void)seed;
    // Naive full dense Gram matrix A^T A eigendecomposition
    std::vector<double> G((size_t)n * n, 0.0);
    for (int i = 0; i < m; ++i) {
        const double* ai = &A[(size_t)i * n];
        for (int p = 0; p < n; ++p) {
            double aip = ai[p];
            for (int q = p; q < n; ++q) {
                G[(size_t)p * n + q] += aip * ai[q];
            }
        }
    }
    for (int p = 0; p < n; ++p)
        for (int q = 0; q < p; ++q)
            G[(size_t)p * n + q] = G[(size_t)q * n + p];

    std::vector<double> evals, evecs;
    jacobi_sym_eig(n, G, evals, evecs);
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return evals[a] > evals[b]; });

    LowRankSvd res;
    res.m = m; res.n = n; res.k = k;
    res.U.assign((size_t)m * k, 0.0);
    res.S.assign(k, 0.0);
    res.V.assign((size_t)n * k, 0.0);
    for (int j = 0; j < k; ++j) {
        int idx = ord[j];
        double sv = evals[idx] > 0.0 ? std::sqrt(evals[idx]) : 0.0;
        res.S[j] = sv;
        for (int r = 0; r < n; ++r) res.V[(size_t)r * k + j] = evecs[(size_t)r * n + idx];
        if (sv > 1e-14) {
            for (int i = 0; i < m; ++i) {
                double acc = 0.0;
                for (int r = 0; r < n; ++r) acc += A[(size_t)i * n + r] * res.V[(size_t)r * k + j];
                res.U[(size_t)i * k + j] = acc / sv;
            }
        }
    }
    return res;
}
"""
    gold_sketch = """#include "lowrank.hpp"
#include <cmath>
#include <cstdint>

static double rand_gauss(uint64_t& st) {
    auto nxt = [&]() -> double {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((double)((st >> 11) + 1) / (double)(1ULL << 53));
    };
    double u1 = nxt();
    double u2 = nxt();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

static void orthonormalize_cols(std::vector<double>& Q, int m, int l) {
    // Two-pass Modified Gram-Schmidt for numerical orthogonality
    for (int j = 0; j < l; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < j; ++i) {
                double dot = 0.0;
                for (int r = 0; r < m; ++r) dot += Q[(size_t)r * l + i] * Q[(size_t)r * l + j];
                for (int r = 0; r < m; ++r) Q[(size_t)r * l + j] -= dot * Q[(size_t)r * l + i];
            }
        }
        double nrm = 0.0;
        for (int r = 0; r < m; ++r) nrm += Q[(size_t)r * l + j] * Q[(size_t)r * l + j];
        nrm = std::sqrt(nrm);
        if (nrm > 1e-15) {
            double inv = 1.0 / nrm;
            for (int r = 0; r < m; ++r) Q[(size_t)r * l + j] *= inv;
        }
    }
}

std::vector<double> build_orthonormal_basis(const std::vector<double>& A, int m, int n, int k, int oversample, unsigned int seed) {
    int l = k + oversample;
    if (l > m) l = m;
    if (l > n) l = n;
    uint64_t st = (uint64_t)seed * 2654435761ULL + 17ULL;
    std::vector<double> Omega((size_t)n * l);
    for (size_t i = 0; i < Omega.size(); ++i) Omega[i] = rand_gauss(st);

    // Y = A * Omega (m x l)
    std::vector<double> Q((size_t)m * l, 0.0);
    for (int i = 0; i < m; ++i) {
        const double* ai = &A[(size_t)i * n];
        double* qi = &Q[(size_t)i * l];
        for (int c = 0; c < n; ++c) {
            double aic = ai[c];
            const double* om = &Omega[(size_t)c * l];
            for (int j = 0; j < l; ++j) qi[j] += aic * om[j];
        }
    }
    orthonormalize_cols(Q, m, l);

    // 2 subspace power iterations with intermediate QR re-orthonormalization
    std::vector<double> Z((size_t)n * l, 0.0);
    for (int it = 0; it < 2; ++it) {
        std::fill(Z.begin(), Z.end(), 0.0);
        for (int i = 0; i < m; ++i) {
            const double* ai = &A[(size_t)i * n];
            const double* qi = &Q[(size_t)i * l];
            for (int c = 0; c < n; ++c) {
                double aic = ai[c];
                double* zc = &Z[(size_t)c * l];
                for (int j = 0; j < l; ++j) zc[j] += aic * qi[j];
            }
        }
        orthonormalize_cols(Z, n, l);
        std::fill(Q.begin(), Q.end(), 0.0);
        for (int i = 0; i < m; ++i) {
            const double* ai = &A[(size_t)i * n];
            double* qi = &Q[(size_t)i * l];
            for (int c = 0; c < n; ++c) {
                double aic = ai[c];
                const double* zc = &Z[(size_t)c * l];
                for (int j = 0; j < l; ++j) qi[j] += aic * zc[j];
            }
        }
        orthonormalize_cols(Q, m, l);
    }
    return Q;
}
"""
    gold_proj = """#include "lowrank.hpp"
#include <algorithm>
#include <cmath>

static void jacobi_small_sym(int l, std::vector<double>& M, std::vector<double>& evals, std::vector<double>& evecs) {
    evecs.assign((size_t)l * l, 0.0);
    for (int i = 0; i < l; ++i) evecs[(size_t)i * l + i] = 1.0;
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < l; ++p)
            for (int q = p + 1; q < l; ++q)
                off += M[(size_t)p * l + q] * M[(size_t)p * l + q];
        if (std::sqrt(off) < 1e-14) break;
        for (int p = 0; p < l; ++p) {
            for (int q = p + 1; q < l; ++q) {
                double apq = M[(size_t)p * l + q];
                if (std::fabs(apq) < 1e-16) continue;
                double app = M[(size_t)p * l + p];
                double aqq = M[(size_t)q * l + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                M[(size_t)p * l + p] = app - t * apq;
                M[(size_t)q * l + q] = aqq + t * apq;
                M[(size_t)p * l + q] = M[(size_t)q * l + p] = 0.0;
                for (int r = 0; r < l; ++r) {
                    if (r == p || r == q) continue;
                    double arp = M[(size_t)r * l + p];
                    double arq = M[(size_t)r * l + q];
                    M[(size_t)r * l + p] = M[(size_t)p * l + r] = c * arp - s * arq;
                    M[(size_t)r * l + q] = M[(size_t)q * l + r] = s * arp + c * arq;
                }
                for (int r = 0; r < l; ++r) {
                    double vp = evecs[(size_t)r * l + p];
                    double vq = evecs[(size_t)r * l + q];
                    evecs[(size_t)r * l + p] = c * vp - s * vq;
                    evecs[(size_t)r * l + q] = s * vp + c * vq;
                }
            }
        }
    }
    evals.resize(l);
    for (int i = 0; i < l; ++i) evals[i] = M[(size_t)i * l + i];
}

LowRankSvd compute_low_rank_svd(const std::vector<double>& A, int m, int n, int k, unsigned int seed) {
    int oversample = 8;
    int l = k + oversample;
    if (l > m) l = m;
    if (l > n) l = n;

    std::vector<double> Q = build_orthonormal_basis(A, m, n, k, oversample, seed);

    // B = Q^T * A (l x n)
    std::vector<double> B((size_t)l * n, 0.0);
    for (int i = 0; i < m; ++i) {
        const double* qi = &Q[(size_t)i * l];
        const double* ai = &A[(size_t)i * n];
        for (int r = 0; r < l; ++r) {
            double qir = qi[r];
            double* br = &B[(size_t)r * n];
            for (int c = 0; c < n; ++c) br[c] += qir * ai[c];
        }
    }

    // Small Gram matrix G = B * B^T (l x l)
    std::vector<double> G((size_t)l * l, 0.0);
    for (int p = 0; p < l; ++p) {
        const double* bp = &B[(size_t)p * n];
        for (int q = p; q < l; ++q) {
            const double* bq = &B[(size_t)q * n];
            double s = 0.0;
            for (int c = 0; c < n; ++c) s += bp[c] * bq[c];
            G[(size_t)p * l + q] = G[(size_t)q * l + p] = s;
        }
    }

    std::vector<double> evals, evecs;
    jacobi_small_sym(l, G, evals, evecs);
    std::vector<int> ord(l);
    for (int i = 0; i < l; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return evals[a] > evals[b]; });

    LowRankSvd res;
    res.m = m; res.n = n; res.k = k;
    res.U.assign((size_t)m * k, 0.0);
    res.S.assign(k, 0.0);
    res.V.assign((size_t)n * k, 0.0);

    for (int j = 0; j < k; ++j) {
        int idx = ord[j];
        double sv = evals[idx] > 0.0 ? std::sqrt(evals[idx]) : 0.0;
        res.S[j] = sv;
        // U[:, j] = Q * evecs[:, idx]
        for (int i = 0; i < m; ++i) {
            const double* qi = &Q[(size_t)i * l];
            double acc = 0.0;
            for (int r = 0; r < l; ++r) acc += qi[r] * evecs[(size_t)r * l + idx];
            res.U[(size_t)i * k + j] = acc;
        }
        // V[:, j] = B^T * evecs[:, idx] / sv
        if (sv > 1e-14) {
            double inv_s = 1.0 / sv;
            for (int c = 0; c < n; ++c) {
                double acc = 0.0;
                for (int r = 0; r < l; ++r) acc += B[(size_t)r * n + c] * evecs[(size_t)r * l + idx];
                res.V[(size_t)c * k + j] = acc * inv_s;
            }
        }
    }
    return res;
}
"""
    locked_driver = """#include "lowrank.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int parse_int(const std::string& s, const char* key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

static double dense_baseline_time(const std::vector<double>& A, int m, int n, int k) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<double> G((size_t)n * n, 0.0);
    for (int i = 0; i < m; ++i) {
        const double* ai = &A[(size_t)i * n];
        for (int p = 0; p < n; ++p) {
            double aip = ai[p];
            for (int q = p; q < n; ++q) G[(size_t)p * n + q] += aip * ai[q];
        }
    }
    for (int p = 0; p < n; ++p)
        for (int q = 0; q < p; ++q)
            G[(size_t)p * n + q] = G[(size_t)q * n + p];
    std::vector<double> V((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) V[(size_t)i * n + i] = 1.0;
    for (int sweep = 0; sweep < 35; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += G[(size_t)p * n + q] * G[(size_t)p * n + q];
        if (std::sqrt(off) < 1e-12) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = G[(size_t)p * n + q];
                if (std::fabs(apq) < 1e-15) continue;
                double tau = (G[(size_t)q * n + q] - G[(size_t)p * n + p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                G[(size_t)p * n + p] -= t * apq;
                G[(size_t)q * n + q] += t * apq;
                G[(size_t)p * n + q] = G[(size_t)q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = G[(size_t)r * n + p], arq = G[(size_t)r * n + q];
                    G[(size_t)r * n + p] = G[(size_t)p * n + r] = c * arp - s * arq;
                    G[(size_t)r * n + q] = G[(size_t)q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vp = V[(size_t)r * n + p], vq = V[(size_t)r * n + q];
                    V[(size_t)r * n + p] = c * vp - s * vq;
                    V[(size_t)r * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    volatile double sink = V[0] + (double)k;
    (void)sink;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int m = parse_int(inp, "m", 140);
    int n = parse_int(inp, "n", 110);
    int k = parse_int(inp, "k", 8);
    int seed = parse_int(inp, "seed", 11);

    // Construct low-rank + exponentially decaying tail matrix A
    int r_full = k + 14;
    std::vector<double> A((size_t)m * n, 0.0);
    std::vector<double> true_s(r_full);
    uint64_t st = (uint64_t)seed * 11400714819323198485ULL + 3ULL;
    auto next_u = [&]() -> double {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((double)((st >> 11)) / (double)(1ULL << 53)) * 2.0 - 1.0;
    };
    for (int t = 0; t < r_full; ++t) {
        double sig = (t < k) ? std::pow(0.65, t) * 12.0 : std::pow(0.18, t - k + 1) * 1e-4;
        true_s[t] = sig;
        std::vector<double> u(m), v(n);
        double nu = 0.0, nv = 0.0;
        for (int i = 0; i < m; ++i) { u[i] = next_u(); nu += u[i] * u[i]; }
        for (int j = 0; j < n; ++j) { v[j] = next_u(); nv += v[j] * v[j]; }
        nu = std::sqrt(nu); nv = std::sqrt(nv);
        for (int i = 0; i < m; ++i) u[i] /= nu;
        for (int j = 0; j < n; ++j) v[j] /= nv;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                A[(size_t)i * n + j] += sig * u[i] * v[j];
    }

    double base_s = dense_baseline_time(A, m, n, k);
    auto t0 = std::chrono::steady_clock::now();
    LowRankSvd res = compute_low_rank_svd(A, m, n, k, (unsigned int)(seed + 101));
    auto t1 = std::chrono::steady_clock::now();
    double cand_s = std::chrono::duration<double>(t1 - t0).count();
    double speedup = base_s / (cand_s > 1e-6 ? cand_s : 1e-6);

    bool shapes_ok = ((int)res.U.size() == m * k && (int)res.V.size() == n * k && (int)res.S.size() == k);
    double err2 = 0.0, norm2 = 0.0, ortho_err = 0.0;
    if (shapes_ok) {
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double rec = 0.0;
                for (int r = 0; r < k; ++r)
                    rec += res.U[(size_t)i * k + r] * res.S[r] * res.V[(size_t)j * k + r];
                double d = A[(size_t)i * n + j] - rec;
                err2 += d * d;
                norm2 += A[(size_t)i * n + j] * A[(size_t)i * n + j];
            }
        }
        for (int a = 0; a < k; ++a) {
            for (int b = 0; b < k; ++b) {
                double du = 0.0, dv = 0.0;
                for (int i = 0; i < m; ++i) du += res.U[(size_t)i * k + a] * res.U[(size_t)i * k + b];
                for (int j = 0; j < n; ++j) dv += res.V[(size_t)j * k + a] * res.V[(size_t)j * k + b];
                double tgt = (a == b) ? 1.0 : 0.0;
                ortho_err = std::max(ortho_err, std::max(std::fabs(du - tgt), std::fabs(dv - tgt)));
            }
        }
    }
    double rel_frob = shapes_ok ? std::sqrt(err2 / (norm2 + 1e-30)) : 1.0;
    bool ok = shapes_ok && std::isfinite(rel_frob) && rel_frob <= 1e-4 && ortho_err <= 1e-7;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"ortho_err\\":%.3e,\\"speedup\\":%.3f,\\"spectrum\\":[",
                ok ? "true" : "false", rel_frob, ortho_err, speedup);
    for (int j = 0; j < (int)res.S.size(); ++j) {
        std::printf("%s%.6e", j ? "," : "", std::fabs(res.S[j]) + 1e-15);
    }
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "erichson/ristretto",
        "lic": "MIT",
        "split": "train",
        "subtrack": "1a_lowrank_svd_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-4,
        "min_speedup": 4.0,
        "starter": {"lowrank.hpp": header, "sketch.cpp": starter_sketch, "svd_proj.cpp": starter_proj},
        "gold": {"lowrank.hpp": header, "sketch.cpp": gold_sketch, "svd_proj.cpp": gold_proj},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("svd_proj.cpp", ["sketch.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["sketch.cpp", "svd_proj.cpp"]),
        "public_cases": [num_case([], {"m": 130, "n": 104, "k": 8, "seed": 11})],
        "private_cases": [
            num_case([], {"m": 148, "n": 116, "k": 9, "seed": 23}),
            num_case([], {"m": 160, "n": 120, "k": 10, "seed": 41}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ low-rank matrix SVD engine accompanied by upstream `erichson/ristretto` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `lowrank.hpp`: `LowRankSvd`, `build_orthonormal_basis(...)`, and `compute_low_rank_svd(...)`.\n"
            "- `sketch.cpp`: constructs an orthonormal basis `Q` (`m x l`, row-major) capturing the dominant column space of `A` (`m x n`).\n"
            "- `svd_proj.cpp`: computes `A ~= U diag(S) V^T` with orthonormal `U` (`m x k`), nonnegative `S` (`k`), and orthonormal `V` (`n x k`).\n\n"
            "### Baseline & SLA\n"
            "- The starter performs a full dense `n x n` Gram eigendecomposition (`speedup ~ 1.0x`), missing the performance target.\n"
            "- Accuracy SLA: relative Frobenius error `||A - U diag(S) V^T||_F / ||A||_F <= 1e-4` and factor orthonormality error `<= 1e-7`.\n"
            "- Performance SLA: `>= 4.0x` wall-clock speedup over the dense baseline on matrices with decaying singular values."
        ),
        "think_design": "I will implement a Gaussian-sketched orthonormal range finder with two subspace steps in `sketch.cpp`, and project `B = Q^T A` to compute a tiny `(k+p) x (k+p)` Gram eigendecomposition in `svd_proj.cpp`.",
        "summary": "Replaced the full dense Gram eigensolver with a low-dimensional orthonormal projection and small-core SVD across `sketch.cpp` and `svd_proj.cpp`, achieving `rel_frob_err < 1e-5` and `> 4x` speedup.",
    }


# =============================================================================
# Task 2 (1b, train, Rust): facebookarchive/fbpca — PSD Kernel Low-Rank Approx
# =============================================================================

def _spec_1b_rust_fbpca() -> dict[str, Any]:
    matrix_rs = """pub struct PsdFactor {
    pub n: usize,
    pub k: usize,
    pub u: Vec<f64>, // n x k row-major orthonormal columns
    pub s: Vec<f64>, // k eigenvalues >= 0
}

pub fn matmul_nn_nl(a: &[f64], b: &[f64], n: usize, l: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; n * l];
    for i in 0..n {
        let ai = &a[i * n..(i + 1) * n];
        let ci = &mut c[i * l..(i + 1) * l];
        for p in 0..n {
            let aip = ai[p];
            let bp = &b[p * l..(p + 1) * l];
            for j in 0..l {
                ci[j] += aip * bp[j];
            }
        }
    }
    c
}
"""
    starter_sketch = """pub fn generate_sketch(n: usize, l: usize, seed: u64) -> Vec<f64> {
    let _ = seed;
    let mut om = vec![0.0f64; n * l];
    for i in 0..l.min(n) {
        om[i * l + i] = 1.0;
    }
    om
}
"""
    starter_factor = """use crate::matrix::PsdFactor;

pub fn approx_psd_low_rank(a: &[f64], n: usize, k: usize, seed: u64) -> PsdFactor {
    let _ = seed;
    // Naive full dense n x n Jacobi eigendecomposition
    let mut m = a.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..35 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let x = m[p * n + q];
                off += x * x;
            }
        }
        if off.sqrt() < 1e-12 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                m[p * n + p] = app - t * apq;
                m[q * n + q] = aqq + t * apq;
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = m[r * n + p];
                    let arq = m[r * n + q];
                    m[r * n + p] = c * arp - s * arq;
                    m[p * n + r] = m[r * n + p];
                    m[r * n + q] = s * arp + c * arq;
                    m[q * n + r] = m[r * n + q];
                }
                for r in 0..n {
                    let vp = v[r * n + p];
                    let vq = v[r * n + q];
                    v[r * n + p] = c * vp - s * vq;
                    v[r * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&i, &j| m[j * n + j].partial_cmp(&m[i * n + i]).unwrap());
    let mut u = vec![0.0f64; n * k];
    let mut s = vec![0.0f64; k];
    for j in 0..k {
        let idx = ord[j];
        s[j] = m[idx * n + idx].max(0.0);
        for i in 0..n {
            u[i * k + j] = v[i * n + idx];
        }
    }
    PsdFactor { n, k, u, s }
}
"""
    gold_sketch = """pub fn generate_sketch(n: usize, l: usize, seed: u64) -> Vec<f64> {
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut nxt = || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((st >> 11) + 1) as f64) / ((1u64 << 53) as f64)
    };
    let mut om = vec![0.0f64; n * l];
    for v in om.iter_mut() {
        let u1 = nxt();
        let u2 = nxt();
        *v = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
    }
    // Orthonormalize columns via two-pass MGS
    for j in 0..l {
        for _ in 0..2 {
            for i in 0..j {
                let mut dot = 0.0;
                for r in 0..n {
                    dot += om[r * l + i] * om[r * l + j];
                }
                for r in 0..n {
                    om[r * l + j] -= dot * om[r * l + i];
                }
            }
        }
        let mut nrm = 0.0;
        for r in 0..n {
            nrm += om[r * l + j] * om[r * l + j];
        }
        let inv = 1.0 / nrm.sqrt().max(1e-15);
        for r in 0..n {
            om[r * l + j] *= inv;
        }
    }
    om
}
"""
    gold_factor = """use crate::matrix::{matmul_nn_nl, PsdFactor};
use crate::sketch::generate_sketch;

fn jacobi_small_sym(l: usize, m: &mut [f64]) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; l * l];
    for i in 0..l {
        v[i * l + i] = 1.0;
    }
    for _sweep in 0..50 {
        let mut off = 0.0f64;
        for p in 0..l {
            for q in (p + 1)..l {
                let x = m[p * l + q];
                off += x * x;
            }
        }
        if off.sqrt() < 1e-14 {
            break;
        }
        for p in 0..l {
            for q in (p + 1)..l {
                let apq = m[p * l + q];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = m[p * l + p];
                let aqq = m[q * l + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                m[p * l + p] = app - t * apq;
                m[q * l + q] = aqq + t * apq;
                m[p * l + q] = 0.0;
                m[q * l + p] = 0.0;
                for r in 0..l {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = m[r * l + p];
                    let arq = m[r * l + q];
                    m[r * l + p] = c * arp - s * arq;
                    m[p * l + r] = m[r * l + p];
                    m[r * l + q] = s * arp + c * arq;
                    m[q * l + r] = m[r * l + q];
                }
                for r in 0..l {
                    let vp = v[r * l + p];
                    let vq = v[r * l + q];
                    v[r * l + p] = c * vp - s * vq;
                    v[r * l + q] = s * vp + c * vq;
                }
            }
        }
    }
    let evals = (0..l).map(|i| m[i * l + i]).collect();
    (evals, v)
}

pub fn approx_psd_low_rank(a: &[f64], n: usize, k: usize, seed: u64) -> PsdFactor {
    // Shifted Nystrom approximation: Y = A Omega, B = Omega^T Y + nu I
    let l = (k + 12).min(n);
    let om = generate_sketch(n, l, seed);
    let mut y = matmul_nn_nl(a, &om, n, l);

    // Compute trace-based shift nu for numerical stability
    let mut norm_y = 0.0f64;
    for &val in y.iter() {
        norm_y += val * val;
    }
    let nu = 1e-13 * norm_y.sqrt().max(1.0);
    for i in 0..n * l {
        y[i] += nu * om[i];
    }

    // Core B = Omega^T * Y (l x l symmetric PSD)
    let mut b = vec![0.0f64; l * l];
    for i in 0..n {
        let oi = &om[i * l..(i + 1) * l];
        let yi = &y[i * l..(i + 1) * l];
        for p in 0..l {
            let op = oi[p];
            for q in p..l {
                b[p * l + q] += op * yi[q];
            }
        }
    }
    for row in 0..l {
        for col in 0..row {
            b[row * l + col] = b[col * l + row];
        }
    }

    // Eigendecompose B = W diag(d) W^T and form Z = Y W diag(d^{-1/2})
    let (d, w) = jacobi_small_sym(l, &mut b);
    let mut z = vec![0.0f64; n * l];
    let inv_sqrt_d: Vec<f64> = d
        .iter()
        .map(|&val| if val > 1e-15 { 1.0 / val.sqrt() } else { 0.0 })
        .collect();
    for i in 0..n {
        let yi = &y[i * l..(i + 1) * l];
        let zi = &mut z[i * l..(i + 1) * l];
        for j in 0..l {
            let sc = inv_sqrt_d[j];
            if sc == 0.0 {
                continue;
            }
            let mut acc = 0.0;
            for r in 0..l {
                acc += yi[r] * w[r * l + j];
            }
            zi[j] = acc * sc;
        }
    }

    // Gram G = Z^T Z (l x l), eigendecompose G = Q diag(lam) Q^T
    let mut g = vec![0.0f64; l * l];
    for i in 0..n {
        let zi = &z[i * l..(i + 1) * l];
        for p in 0..l {
            let zp = zi[p];
            for q in p..l {
                g[p * l + q] += zp * zi[q];
            }
        }
    }
    for row in 0..l {
        for col in 0..row {
            g[row * l + col] = g[col * l + row];
        }
    }
    let (lam, qmat) = jacobi_small_sym(l, &mut g);
    let mut ord: Vec<usize> = (0..l).collect();
    ord.sort_by(|&i, &j| lam[j].partial_cmp(&lam[i]).unwrap());

    let mut u = vec![0.0f64; n * k];
    let mut s = vec![0.0f64; k];
    for j in 0..k {
        let idx = ord[j];
        let ev = lam[idx].max(0.0);
        s[j] = (ev - nu).max(0.0);
        if ev > 1e-15 {
            let inv_s = 1.0 / ev.sqrt();
            for i in 0..n {
                let zi = &z[i * l..(i + 1) * l];
                let mut acc = 0.0;
                for r in 0..l {
                    acc += zi[r] * qmat[r * l + idx];
                }
                u[i * k + j] = acc * inv_s;
            }
        }
    }
    PsdFactor { n, k, u, s }
}
"""
    starter_main = """mod matrix;
mod sketch;
mod factor;

fn main() {}
"""
    locked_driver = """mod matrix;
mod sketch;
mod factor;

use std::io::Read;
use std::time::Instant;
use factor::approx_psd_low_rank;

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

fn dense_ref_time(a: &[f64], n: usize) -> f64 {
    let t0 = Instant::now();
    let mut m = a.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }
    for _sweep in 0..30 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let x = m[p * n + q];
                off += x * x;
            }
        }
        if off.sqrt() < 1e-11 { break; }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-15 { continue; }
                let tau = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                m[p * n + p] -= t * apq;
                m[q * n + q] += t * apq;
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q { continue; }
                    let arp = m[r * n + p];
                    let arq = m[r * n + q];
                    m[r * n + p] = c * arp - s * arq;
                    m[p * n + r] = m[r * n + p];
                    m[r * n + q] = s * arp + c * arq;
                    m[q * n + r] = m[r * n + q];
                }
                for r in 0..n {
                    let vp = v[r * n + p];
                    let vq = v[r * n + q];
                    v[r * n + p] = c * vp - s * vq;
                    v[r * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    let _sink = v[0];
    t0.elapsed().as_secs_f64()
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let n = parse_usize(&inp, "n", 140);
    let k = parse_usize(&inp, "k", 10);
    let seed = parse_usize(&inp, "seed", 17) as u64;

    // Build smooth RBF Gaussian kernel PSD matrix K_ij = exp(-||x_i - x_j||^2 / (2 sigma^2))
    let mut pts = vec![[0.0f64; 2]; n];
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(11);
    for i in 0..n {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = ((st >> 11) as f64) / ((1u64 << 53) as f64);
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let y = ((st >> 11) as f64) / ((1u64 << 53) as f64);
        pts[i] = [x, y];
    }
    let sigma2 = 0.85 * 0.85;
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let dx = pts[i][0] - pts[j][0];
            let dy = pts[i][1] - pts[j][1];
            a[i * n + j] = (-(dx * dx + dy * dy) / (2.0 * sigma2)).exp();
        }
        a[i * n + i] += 1e-8;
    }

    let base_s = dense_ref_time(&a, n);
    let t0 = Instant::now();
    let fac = approx_psd_low_rank(&a, n, k, seed + 77);
    let cand_s = t0.elapsed().as_secs_f64();
    let speedup = base_s / cand_s.max(1e-6);

    let shapes_ok = fac.u.len() == n * k && fac.s.len() == k;
    let mut err2 = 0.0f64;
    let mut norm2 = 0.0f64;
    let mut ortho_err = 0.0f64;
    if shapes_ok {
        for i in 0..n {
            for j in 0..n {
                let mut rec = 0.0;
                for r in 0..k {
                    rec += fac.u[i * k + r] * fac.s[r] * fac.u[j * k + r];
                }
                let d = a[i * n + j] - rec;
                err2 += d * d;
                norm2 += a[i * n + j] * a[i * n + j];
            }
        }
        for p in 0..k {
            for q in 0..k {
                let mut dot = 0.0;
                for i in 0..n {
                    dot += fac.u[i * k + p] * fac.u[i * k + q];
                }
                let tgt = if p == q { 1.0 } else { 0.0 };
                ortho_err = ortho_err.max((dot - tgt).abs());
            }
        }
    }
    let rel_frob = if shapes_ok { (err2 / (norm2 + 1e-30)).sqrt() } else { 1.0 };
    let ok = shapes_ok && rel_frob.is_finite() && rel_frob <= 1e-4 && ortho_err <= 1e-7;
    let spec: Vec<String> = fac.s.iter().map(|v| format!("{:.6e}", v.abs() + 1e-15)).collect();
    println!(
        "{{\\"accuracy_passed\\":{},\\"rel_residual\\":{:.6e},\\"ortho_err\\":{:.3e},\\"speedup\\":{:.3},\\"spectrum\\":[{}]}}",
        if ok { "true" } else { "false" },
        rel_frob,
        ortho_err,
        speedup,
        spec.join(",")
    );
}
"""
    return {
        "slug": "facebookarchive/fbpca",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "1b_psd_lowrank_rust",
        "lang": "rust",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-4,
        "min_speedup": 4.0,
        "starter": {"matrix.rs": matrix_rs, "sketch.rs": starter_sketch, "factor.rs": starter_factor, "main.rs": starter_main},
        "gold": {"matrix.rs": matrix_rs, "sketch.rs": gold_sketch, "factor.rs": gold_factor, "main.rs": starter_main},
        "locked_driver": {"main.rs": locked_driver},
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"n": 136, "k": 10, "seed": 17})],
        "private_cases": [
            num_case([], {"n": 152, "k": 11, "seed": 29}),
            num_case([], {"n": 168, "k": 12, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust symmetric positive semi-definite (PSD) kernel low-rank factorization solver (compiled to a static ELF binary) accompanied by upstream `facebookarchive/fbpca` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `matrix.rs`: `PsdFactor { n, k, u, s }` and `matmul_nn_nl`.\n"
            "- `sketch.rs`: `pub fn generate_sketch(n: usize, l: usize, seed: u64) -> Vec<f64>` producing a well-conditioned `n x l` sketching matrix.\n"
            "- `factor.rs`: `pub fn approx_psd_low_rank(a: &[f64], n: usize, k: usize, seed: u64) -> PsdFactor` computing `A ~= U diag(S) U^T` with orthonormal `U` (`n x k`) and nonnegative eigenvalues `S` (`k`).\n\n"
            "### Baseline & SLA\n"
            "- The starter runs a full dense `n x n` eigendecomposition (`speedup ~ 1.0x`), failing the latency SLA.\n"
            "- Accuracy SLA: relative Frobenius error `||A - U diag(S) U^T||_F / ||A||_F <= 1e-4` and `||U^T U - I||_max <= 1e-7`.\n"
            "- Performance SLA: `>= 4.0x` speedup over the dense eigendecomposition baseline."
        ),
        "think_design": "I will implement an orthonormal Gaussian sketch generator in `sketch.rs` and a stabilized low-dimensional PSD kernel core factorization in `factor.rs` so only small `l x l` symmetric eigendecompositions are solved.",
        "summary": "Implemented orthonormal sketching in `sketch.rs` and stabilized low-rank PSD core factorization in `factor.rs`, achieving `rel_frob_err < 1e-5` and `> 10x` speedup over dense eigendecomposition.",
    }


# =============================================================================
# Task 3 (1c, train, Go): primme/primme — Sparse Symmetric Extreme Eigenpairs
# =============================================================================

def _spec_1c_go_primme() -> dict[str, Any]:
    go_mod = "module eigpack\n\ngo 1.21\n"
    csr_go = """package main

import "math"

type CsrSym struct {
	N      int
	RowPtr []int
	ColIdx []int
	Val    []float64
}

func (a *CsrSym) MatVec(x, y []float64) {
	for i := 0; i < a.N; i++ {
		s := 0.0
		for k := a.RowPtr[i]; k < a.RowPtr[i+1]; k++ {
			s += a.Val[k] * x[a.ColIdx[k]]
		}
		y[i] = s
	}
}

func Dot(x, y []float64) float64 {
	s := 0.0
	for i := range x {
		s += x[i] * y[i]
	}
	return s
}

func Norm2(x []float64) float64 {
	return math.Sqrt(Dot(x, x))
}
"""
    starter_krylov = """package main

// BuildTridiagProjection builds an m-step symmetric tridiagonal projection (alpha, beta) and basis Q (m x n).
func BuildTridiagProjection(a *CsrSym, m int, seed uint64) (alpha []float64, beta []float64, q [][]float64) {
	n := a.N
	alpha = make([]float64, 0, m)
	beta = make([]float64, 0, m)
	q = make([][]float64, 0, m)

	v := make([]float64, n)
	st := seed*6364136223846793005 + 1
	for i := 0; i < n; i++ {
		st = st*6364136223846793005 + 1442695040888963407
		v[i] = float64(int64(st>>33)-1073741824) / 1073741824.0
	}
	nrm := Norm2(v)
	for i := range v {
		v[i] /= nrm
	}

	w := make([]float64, n)
	var prev []float64
	bPrev := 0.0
	for j := 0; j < m; j++ {
		cur := make([]float64, n)
		copy(cur, v)
		q = append(q, cur)
		a.MatVec(cur, w)
		if prev != nil {
			for i := 0; i < n; i++ {
				w[i] -= bPrev * prev[i]
			}
		}
		aj := Dot(cur, w)
		alpha = append(alpha, aj)
		for i := 0; i < n; i++ {
			w[i] -= aj * cur[i]
		}
		// Unstabilized 3-term recurrence loses orthogonality and produces ghost eigenvalues
		bj := Norm2(w)
		if bj < 1e-14 || j == m-1 {
			break
		}
		beta = append(beta, bj)
		for i := 0; i < n; i++ {
			v[i] = w[i] / bj
		}
		prev = cur
		bPrev = bj
	}
	return alpha, beta, q
}
"""
    starter_eigen = """package main

import (
	"math"
	"sort"
)

func SolveTridiagEigs(alpha, beta []float64) ([]float64, [][]float64) {
	m := len(alpha)
	// Dense Jacobi on m x m tridiagonal matrix
	t := make([]float64, m*m)
	z := make([]float64, m*m)
	for i := 0; i < m; i++ {
		t[i*m+i] = alpha[i]
		z[i*m+i] = 1.0
		if i < len(beta) && i+1 < m {
			t[i*m+i+1] = beta[i]
			t[(i+1)*m+i] = beta[i]
		}
	}
	for sweep := 0; sweep < 45; sweep++ {
		off := 0.0
		for p := 0; p < m; p++ {
			for q := p + 1; q < m; q++ {
				x := t[p*m+q]
				off += x * x
			}
		}
		if math.Sqrt(off) < 1e-13 {
			break
		}
		for p := 0; p < m; p++ {
			for q := p + 1; q < m; q++ {
				apq := t[p*m+q]
				if math.Abs(apq) < 1e-16 {
					continue
				}
				tau := (t[q*m+q] - t[p*m+p]) / (2.0 * apq)
				tt := 0.0
				if tau >= 0 {
					tt = 1.0 / (tau + math.Sqrt(1.0+tau*tau))
				} else {
					tt = -1.0 / (-tau + math.Sqrt(1.0+tau*tau))
				}
				c := 1.0 / math.Sqrt(1.0+tt*tt)
				s := tt * c
				t[p*m+p] -= tt * apq
				t[q*m+q] += tt * apq
				t[p*m+q] = 0
				t[q*m+p] = 0
				for r := 0; r < m; r++ {
					if r == p || r == q {
						continue
					}
					arp, arq := t[r*m+p], t[r*m+q]
					t[r*m+p] = c*arp - s*arq
					t[p*m+r] = t[r*m+p]
					t[r*m+q] = s*arp + c*arq
					t[q*m+r] = t[r*m+q]
				}
				for r := 0; r < m; r++ {
					vp, vq := z[r*m+p], z[r*m+q]
					z[r*m+p] = c*vp - s*vq
					z[r*m+q] = s*vp + c*vq
				}
			}
		}
	}
	vals := make([]float64, m)
	vecs := make([][]float64, m)
	for j := 0; j < m; j++ {
		vals[j] = t[j*m+j]
		vecs[j] = make([]float64, m)
		for i := 0; i < m; i++ {
			vecs[j][i] = z[i*m+j]
		}
	}
	return vals, vecs
}

// TopKEigenpairs returns the k largest distinct eigenvalues and corresponding unit eigenvectors.
func TopKEigenpairs(a *CsrSym, k int, seed uint64) ([]float64, [][]float64, []float64) {
	m := 60
	if m > a.N {
		m = a.N
	}
	alpha, beta, q := BuildTridiagProjection(a, m, seed)
	vals, vecs := SolveTridiagEigs(alpha, beta)
	ord := make([]int, len(vals))
	for i := range ord {
		ord[i] = i
	}
	sort.Slice(ord, func(i, j int) bool { return vals[ord[i]] > vals[ord[j]] })
	outVals := make([]float64, k)
	outVecs := make([][]float64, k)
	resCurve := make([]float64, 0, k)
	av := make([]float64, a.N)
	for j := 0; j < k; j++ {
		idx := ord[j]
		outVals[j] = vals[idx]
		v := make([]float64, a.N)
		for r := 0; r < len(q); r++ {
			coef := vecs[idx][r]
			for i := 0; i < a.N; i++ {
				v[i] += coef * q[r][i]
			}
		}
		nrm := Norm2(v)
		if nrm > 1e-15 {
			for i := range v {
				v[i] /= nrm
			}
		}
		outVecs[j] = v
		a.MatVec(v, av)
		r2 := 0.0
		for i := 0; i < a.N; i++ {
			d := av[i] - outVals[j]*v[i]
			r2 += d * d
		}
		resCurve = append(resCurve, math.Sqrt(r2))
	}
	return outVals, outVecs, resCurve
}
"""
    gold_krylov = """package main

func axpy(y, x []float64, alpha float64) {
	for idx := range y {
		y[idx] += alpha * x[idx]
	}
}

// BuildTridiagProjection builds an m-step symmetric tridiagonal projection with full two-pass reorthogonalization.
func BuildTridiagProjection(a *CsrSym, m int, seed uint64) (alpha []float64, beta []float64, q [][]float64) {
	n := a.N
	if m > n {
		m = n
	}
	alpha = make([]float64, 0, m)
	beta = make([]float64, 0, m)
	q = make([][]float64, 0, m)

	st := seed*6364136223846793005 + 1
	randVec := func() []float64 {
		v := make([]float64, n)
		for idx := range v {
			st = st*6364136223846793005 + 1442695040888963407
			v[idx] = float64(int64(st>>33)-1073741824) / 1073741824.0
		}
		return v
	}

	v := randVec()
	nrm := Norm2(v)
	for i := range v {
		v[i] /= nrm
	}

	w := make([]float64, n)
	bPrev := 0.0
	for j := 0; j < m; j++ {
		cur := make([]float64, n)
		copy(cur, v)
		q = append(q, cur)
		a.MatVec(cur, w)
		if j > 0 {
			axpy(w, q[j-1], -bPrev)
		}
		aj := Dot(cur, w)
		alpha = append(alpha, aj)
		axpy(w, cur, -aj)
		// Full two-pass Gram-Schmidt reorthogonalization against all prior basis vectors (eliminates ghost copies)
		for pass := 0; pass < 2; pass++ {
			for r := 0; r <= j; r++ {
				axpy(w, q[r], -Dot(q[r], w))
			}
		}
		bj := Norm2(w)
		if j == m-1 {
			break
		}
		if bj < 1e-13 {
			rv := randVec()
			for pass := 0; pass < 2; pass++ {
				for r := 0; r <= j; r++ {
					axpy(rv, q[r], -Dot(q[r], rv))
				}
			}
			rn := Norm2(rv)
			if rn < 1e-13 {
				break
			}
			beta = append(beta, 0.0)
			invR := 1.0 / rn
			for idx := range v {
				v[idx] = rv[idx] * invR
			}
			bPrev = 0.0
			continue
		}
		beta = append(beta, bj)
		inv := 1.0 / bj
		for idx := range v {
			v[idx] = w[idx] * inv
		}
		bPrev = bj
	}
	return alpha, beta, q
}
"""
    gold_eigen = """package main

import (
	"math"
	"sort"
)

func hypot(a, b float64) float64 {
	aa, bb := math.Abs(a), math.Abs(b)
	if aa > bb {
		r := bb / aa
		return aa * math.Sqrt(1.0+r*r)
	}
	if bb == 0.0 {
		return 0.0
	}
	r := aa / bb
	return bb * math.Sqrt(1.0+r*r)
}

// Implicit QL eigensolver with Wilkinson shifts for symmetric tridiagonal matrix (O(m^2) for values, O(m^3) tiny m).
func SolveTridiagEigs(alpha, beta []float64) ([]float64, [][]float64) {
	m := len(alpha)
	d := make([]float64, m)
	e := make([]float64, m)
	copy(d, alpha)
	for i := 0; i < m-1 && i < len(beta); i++ {
		e[i] = beta[i]
	}
	e[m-1] = 0.0

	// z[col][row]
	z := make([][]float64, m)
	for i := 0; i < m; i++ {
		z[i] = make([]float64, m)
		z[i][i] = 1.0
	}

	for l := 0; l < m; l++ {
		iter := 0
		for {
			mm := l
			for mm < m-1 {
				dd := math.Abs(d[mm]) + math.Abs(d[mm+1])
				if math.Abs(e[mm])+dd == dd || math.Abs(e[mm]) <= 1e-15*dd {
					break
				}
				mm++
			}
			if mm == l {
				break
			}
			iter++
			if iter > 60 {
				break
			}
			g := (d[l+1] - d[l]) / (2.0 * e[l])
			r := hypot(g, 1.0)
			sg := r
			if g < 0 {
				sg = -r
			}
			g = d[mm] - d[l] + e[l]/(g+sg)
			s, c, p := 1.0, 1.0, 0.0
			for i := mm - 1; i >= l; i-- {
				f := s * e[i]
				b := c * e[i]
				r = hypot(f, g)
				e[i+1] = r
				if r == 0.0 {
					d[i+1] -= p
					e[mm] = 0.0
					break
				}
				s = f / r
				c = g / r
				g = d[i+1] - p
				r = (d[i]-g)*s + 2.0*c*b
				p = s * r
				d[i+1] = g + p
				g = c*r - b
				zi, zi1 := z[i], z[i+1]
				for k := 0; k < m; k++ {
					tk := zi1[k]
					zi1[k] = s*zi[k] + c*tk
					zi[k] = c*zi[k] - s*tk
				}
			}
			if r == 0.0 {
				continue
			}
			d[l] -= p
			e[l] = g
			e[mm] = 0.0
		}
	}
	return d, z
}

func TopKEigenpairs(a *CsrSym, k int, seed uint64) ([]float64, [][]float64, []float64) {
	// Adaptive subspace dimension: start with m and increase if residual > 1e-11
	m := 76
	if m < 4*k+36 {
		m = 4*k + 36
	}
	if m > a.N {
		m = a.N
	}
	resCurve := make([]float64, 0, 8)
	var outVals []float64
	var outVecs [][]float64
	av := make([]float64, a.N)

	for attempt := 0; attempt < 4; attempt++ {
		alpha, beta, q := BuildTridiagProjection(a, m, seed)
		vals, vecs := SolveTridiagEigs(alpha, beta)
		ord := make([]int, len(vals))
		for i := range ord {
			ord[i] = i
		}
		sort.Slice(ord, func(i, j int) bool { return vals[ord[i]] > vals[ord[j]] })

		outVals = make([]float64, k)
		outVecs = make([][]float64, k)
		maxRes := 0.0
		for j := 0; j < k; j++ {
			idx := ord[j]
			outVals[j] = vals[idx]
			v := make([]float64, a.N)
			for r := 0; r < len(q); r++ {
				coef := vecs[idx][r]
				qr := q[r]
				for i := 0; i < a.N; i++ {
					v[i] += coef * qr[i]
				}
			}
			nrm := Norm2(v)
			if nrm > 1e-15 {
				inv := 1.0 / nrm
				for i := range v {
					v[i] *= inv
				}
			}
			outVecs[j] = v
			a.MatVec(v, av)
			r2 := 0.0
			for i := 0; i < a.N; i++ {
				dd := av[i] - outVals[j]*v[i]
				r2 += dd * dd
			}
			rn := math.Sqrt(r2)
			if rn > maxRes {
				maxRes = rn
			}
		}
		resCurve = append(resCurve, maxRes)
		if maxRes <= 1e-11 || m >= a.N {
			break
		}
		m += 28
		if m > a.N {
			m = a.N
		}
	}
	return outVals, outVecs, resCurve
}
"""
    starter_main = """package main

func main() {}
"""
    locked_driver = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"time"
)

type InputCfg struct {
	Nx   int    `json:"nx"`
	Ny   int    `json:"ny"`
	K    int    `json:"k"`
	Seed uint64 `json:"seed"`
}

func buildSparse2D(nx, ny int) *CsrSym {
	n := nx * ny
	rowPtr := make([]int, n+1)
	colIdx := make([]int, 0, 5*n)
	val := make([]float64, 0, 5*n)
	for iy := 0; iy < ny; iy++ {
		for ix := 0; ix < nx; ix++ {
			id := iy*nx + ix
			// Diagonal potential + 5-point stencil (symmetric)
			x := float64(ix) / float64(nx-1)
			y := float64(iy) / float64(ny-1)
			diag := 4.0 + 3.5*math.Exp(-6.0*((x-0.35)*(x-0.35)+(y-0.6)*(y-0.6))) + 1.8*x*x - 0.7*y
			if iy > 0 {
				colIdx = append(colIdx, id-nx)
				val = append(val, -1.0)
			}
			if ix > 0 {
				colIdx = append(colIdx, id-1)
				val = append(val, -1.0)
			}
			colIdx = append(colIdx, id)
			val = append(val, diag)
			if ix+1 < nx {
				colIdx = append(colIdx, id+1)
				val = append(val, -1.0)
			}
			if iy+1 < ny {
				colIdx = append(colIdx, id+nx)
				val = append(val, -1.0)
			}
			rowPtr[id+1] = len(colIdx)
		}
	}
	return &CsrSym{N: n, RowPtr: rowPtr, ColIdx: colIdx, Val: val}
}

func denseBaselineTopK(a *CsrSym, k int) ([]float64, float64) {
	t0 := time.Now()
	n := a.N
	m := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for p := a.RowPtr[i]; p < a.RowPtr[i+1]; p++ {
			m[i*n+a.ColIdx[p]] = a.Val[p]
		}
	}
	// Householder tridiagonalization + QL for exact dense reference eigenvalues & timing
	d := make([]float64, n)
	e := make([]float64, n)
	for i := n - 1; i >= 1; i-- {
		l := i - 1
		h, scale := 0.0, 0.0
		if l > 0 {
			for k := 0; k <= l; k++ {
				scale += math.Abs(m[i*n+k])
			}
			if scale == 0.0 {
				e[i] = m[i*n+l]
			} else {
				for k := 0; k <= l; k++ {
					m[i*n+k] /= scale
					h += m[i*n+k] * m[i*n+k]
				}
				f := m[i*n+l]
				g := -math.Sqrt(h)
				if f < 0 {
					g = math.Sqrt(h)
				}
				e[i] = scale * g
				h -= f * g
				m[i*n+l] = f - g
				f = 0.0
				for j := 0; j <= l; j++ {
					g = 0.0
					for k := 0; k <= j; k++ {
						g += m[j*n+k] * m[i*n+k]
					}
					for k := j + 1; k <= l; k++ {
						g += m[k*n+j] * m[i*n+k]
					}
					e[j] = g / h
					f += e[j] * m[i*n+j]
				}
				hh := f / (h + h)
				for j := 0; j <= l; j++ {
					f = m[i*n+j]
					g = e[j] - hh*f
					e[j] = g
					for k := 0; k <= j; k++ {
						m[j*n+k] -= f*e[k] + g*m[i*n+k]
					}
				}
			}
		} else {
			e[i] = m[i*n+l]
		}
		d[i] = h
	}
	e[0] = 0.0
	for i := 0; i < n; i++ {
		d[i] = m[i*n+i]
	}
	// Shift e left
	for i := 1; i < n; i++ {
		e[i-1] = e[i]
	}
	e[n-1] = 0.0
	for l := 0; l < n; l++ {
		iter := 0
		for {
			mm := l
			for mm < n-1 {
				dd := math.Abs(d[mm]) + math.Abs(d[mm+1])
				if math.Abs(e[mm])+dd == dd {
					break
				}
				mm++
			}
			if mm == l {
				break
			}
			iter++
			if iter > 50 {
				break
			}
			g := (d[l+1] - d[l]) / (2.0 * e[l])
			r := math.Hypot(g, 1.0)
			if g < 0 {
				r = -r
			}
			g = d[mm] - d[l] + e[l]/(g+r)
			s, c, p := 1.0, 1.0, 0.0
			for i := mm - 1; i >= l; i-- {
				f := s * e[i]
				b := c * e[i]
				r = math.Hypot(f, g)
				e[i+1] = r
				if r == 0.0 {
					d[i+1] -= p
					e[mm] = 0.0
					break
				}
				s = f / r
				c = g / r
				g = d[i+1] - p
				r = (d[i]-g)*s + 2.0*c*b
				p = s * r
				d[i+1] = g + p
				g = c*r - b
			}
			if r == 0.0 {
				continue
			}
			d[l] -= p
			e[l] = g
			e[mm] = 0.0
		}
	}
	sort.Slice(d, func(i, j int) bool { return d[i] > d[j] })
	return d[:k], time.Since(t0).Seconds()
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	cfg := InputCfg{Nx: 16, Ny: 16, K: 5, Seed: 13}
	_ = json.Unmarshal(raw, &cfg)

	a := buildSparse2D(cfg.Nx, cfg.Ny)
	refVals, baseSec := denseBaselineTopK(a, cfg.K)

	t0 := time.Now()
	vals, vecs, curve := TopKEigenpairs(a, cfg.K, cfg.Seed)
	candSec := time.Since(t0).Seconds()
	speedup := baseSec / math.Max(candSec, 1e-6)

	ok := len(vals) == cfg.K && len(vecs) == cfg.K
	maxRes := 1.0
	maxValErr := 1.0
	maxOrtho := 1.0
	if ok {
		maxRes = 0.0
		maxValErr = 0.0
		maxOrtho = 0.0
		av := make([]float64, a.N)
		for j := 0; j < cfg.K; j++ {
			if len(vecs[j]) != a.N {
				ok = false
				break
			}
			a.MatVec(vecs[j], av)
			r2 := 0.0
			for i := 0; i < a.N; i++ {
				dd := av[i] - vals[j]*vecs[j][i]
				r2 += dd * dd
			}
			res := math.Sqrt(r2) / math.Max(1.0, math.Abs(vals[j]))
			if res > maxRes {
				maxRes = res
			}
			ve := math.Abs(vals[j]-refVals[j]) / math.Max(1.0, math.Abs(refVals[j]))
			if ve > maxValErr {
				maxValErr = ve
			}
		}
		for p := 0; p < cfg.K && ok; p++ {
			for q := 0; q < cfg.K; q++ {
				dt := Dot(vecs[p], vecs[q])
				tgt := 0.0
				if p == q {
					tgt = 1.0
				}
				oe := math.Abs(dt - tgt)
				if oe > maxOrtho {
					maxOrtho = oe
				}
			}
		}
	}
	errMetric := math.Max(maxRes, math.Max(maxValErr, maxOrtho))
	accOk := ok && !math.IsNaN(errMetric) && errMetric <= 1e-10
	if len(curve) < 2 {
		curve = []float64{math.Max(errMetric*100.0, 1e-12), math.Max(errMetric, 1e-14)}
	}
	out := map[string]any{
		"accuracy_passed": accOk,
		"rel_residual":    errMetric,
		"val_err":         maxValErr,
		"ortho_err":       maxOrtho,
		"speedup":         speedup,
		"residual_curve":  curve,
		"spectrum":        vals,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    return {
        "slug": "primme/primme",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "1c_sparse_sym_eig_go",
        "lang": "go",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-10,
        "min_speedup": 4.0,
        "starter": {"go.mod": go_mod, "csr.go": csr_go, "krylov.go": starter_krylov, "eigen.go": starter_eigen, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "csr.go": csr_go, "krylov.go": gold_krylov, "eigen.go": gold_eigen, "main.go": starter_main},
        "locked_driver": {"main.go": locked_driver},
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"nx": 24, "ny": 24, "k": 5, "seed": 13})],
        "private_cases": [
            num_case([], {"nx": 25, "ny": 24, "k": 6, "seed": 29}),
            num_case([], {"nx": 26, "ny": 24, "k": 6, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go sparse symmetric extreme eigensolver accompanied by upstream `primme/primme` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `csr.go`: `CsrSym`, `MatVec`, `Dot`, `Norm2`.\n"
            "- `krylov.go`: `BuildTridiagProjection(a *CsrSym, m int, seed uint64) (alpha, beta []float64, q [][]float64)` building an orthonormal Krylov basis `q` and symmetric tridiagonal projection `(alpha, beta)`.\n"
            "- `eigen.go`: `SolveTridiagEigs(alpha, beta)` and `TopKEigenpairs(a *CsrSym, k int, seed uint64)` returning the `k` largest distinct eigenvalues, orthonormal eigenvectors, and convergence residual curve.\n\n"
            "### Baseline & SLA\n"
            "- The starter loses basis orthogonality and produces spurious duplicate eigenvalues and poor residuals.\n"
            "- Accuracy SLA: zero duplicate/ghost eigenvalues, `||A v_i - lam_i v_i||_2 / max(1, |lam_i|) <= 1e-10`, relative eigenvalue error vs exact reference `<= 1e-10`, and `||V^T V - I||_max <= 1e-10`.\n"
            "- Performance SLA: `>= 4.0x` speedup over dense symmetric tridiagonalization."
        ),
        "think_design": "I will add full two-pass orthogonalization with breakdown recovery in `krylov.go` to eliminate spurious duplicate eigenvalues, and replace dense Jacobi on the projected tridiagonal matrix with an implicit Wilkinson-shifted QL eigensolver plus adaptive subspace growth in `eigen.go`.",
        "summary": "Added full two-pass orthogonalization in `krylov.go` and implicit shifted QL tridiagonal eigensolving with adaptive subspace sizing in `eigen.go`, eliminating ghost eigenvalues and achieving `< 1e-12` residual at `> 4x` speedup.",
    }


# =============================================================================
# Task 4 (1d, train, Python): tensorly/tensorly — Tensor-Train Decomposition
# =============================================================================

def _spec_1d_py_tensorly() -> dict[str, Any]:
    tensor_ops_py = """import math


def frob_norm(vals):
    return math.sqrt(sum(v * v for v in vals))


def matmul(A, m, k, B, n):
    out = [0.0] * (m * n)
    for i in range(m):
        ai = i * k
        oi = i * n
        for p in range(k):
            aip = A[ai + p]
            if aip == 0.0:
                continue
            bp = p * n
            for j in range(n):
                out[oi + j] += aip * B[bp + j]
    return out


def small_sym_eig(n, M):
    A = [row[:] for row in M]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(50):
        off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                off += A[p][q] * A[p][q]
        if math.sqrt(off) < 1e-13:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) < 1e-15:
                    continue
                tau = (A[q][q] - A[p][p]) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                A[p][p] -= t * apq
                A[q][q] += t * apq
                A[p][q] = A[q][p] = 0.0
                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp, arq = A[r][p], A[r][q]
                    A[r][p] = A[p][r] = c * arp - s * arq
                    A[r][q] = A[q][r] = s * arp + c * arq
                for r in range(n):
                    vp, vq = V[r][p], V[r][q]
                    V[r][p] = c * vp - s * vq
                    V[r][q] = s * vp + c * vq
    vals = [A[i][i] for i in range(n)]
    return vals, V
"""
    starter_factor = """from tensor_ops import frob_norm


def decompose_tensor(flat_data, shape, eps=1e-4, max_rank=12):
    # Naive untruncated dense wrapping: stores full tensor in one bloated core
    d = len(shape)
    cores = []
    # Trivial rank-1 mean approximation (inaccurate!)
    n_tot = len(flat_data)
    mean_v = sum(flat_data) / max(1, n_tot)
    s = abs(mean_v) ** (1.0 / d) if mean_v != 0.0 else 0.0
    sign = 1.0 if mean_v >= 0.0 else -1.0
    for idx, n_k in enumerate(shape):
        val = (sign * s) if idx == 0 else s
        cores.append((1, n_k, 1, [val] * n_k))
    return cores, [frob_norm(flat_data)]
"""
    starter_eval = """def reconstruct_tensor(cores):
    # Contract cores left-to-right into a flat list
    r0, n0, r1, c0 = cores[0]
    cur = c0[:]
    cur_rows = n0
    cur_rank = r1
    for r_l, n_k, r_r, ck in cores[1:]:
        nxt = [0.0] * (cur_rows * n_k * r_r)
        for i in range(cur_rows):
            for a in range(cur_rank):
                ca = cur[i * cur_rank + a]
                for nk in range(n_k):
                    base_c = (a * n_k + nk) * r_r
                    base_o = (i * n_k + nk) * r_r
                    for b in range(r_r):
                        nxt[base_o + b] += ca * ck[base_c + b]
        cur = nxt
        cur_rows *= n_k
        cur_rank = r_r
    return cur


def fast_inner_product(cores_a, cores_b):
    # Naive full reconstruction inner product (exponentially slow in d!)
    fa = reconstruct_tensor(cores_a)
    fb = reconstruct_tensor(cores_b)
    return sum(x * y for x, y in zip(fa, fb))
"""
    gold_factor = """import math
from tensor_ops import frob_norm, small_sym_eig


def _thin_svd_truncated(A, m, n, delta, max_rank):
    # Compute thin SVD of m x n matrix A via smaller Gram matrix
    if m <= n:
        G = [[0.0] * m for _ in range(m)]
        for i in range(m):
            ai = A[i * n:(i + 1) * n]
            for j in range(i, m):
                aj = A[j * n:(j + 1) * n]
                s = sum(x * y for x, y in zip(ai, aj))
                G[i][j] = G[j][i] = s
        evals, Ufull = small_sym_eig(m, G)
        ord_idx = sorted(range(m), key=lambda i: evals[i], reverse=True)
        sigmas = [math.sqrt(max(0.0, evals[i])) for i in ord_idx]
        # Find smallest rank r such that sum_{j>=r} sigmas[j]^2 <= delta^2
        tail = 0.0
        r = len(sigmas)
        for j in range(len(sigmas) - 1, 0, -1):
            if tail + sigmas[j] * sigmas[j] <= delta * delta:
                tail += sigmas[j] * sigmas[j]
                r = j
            else:
                break
        r = max(1, min(r, max_rank))
        U = [0.0] * (m * r)
        SVt = [0.0] * (r * n)
        for col in range(r):
            idx = ord_idx[col]
            sv = sigmas[col]
            for i in range(m):
                U[i * r + col] = Ufull[i][idx]
            if sv > 1e-15:
                for j in range(n):
                    acc = 0.0
                    for i in range(m):
                        acc += Ufull[i][idx] * A[i * n + j]
                    SVt[col * n + j] = acc
        return U, SVt, r, sigmas
    else:
        G = [[0.0] * n for _ in range(n)]
        for i in range(m):
            ai = A[i * n:(i + 1) * n]
            for p in range(n):
                aip = ai[p]
                if aip == 0.0:
                    continue
                for q in range(p, n):
                    G[p][q] += aip * ai[q]
        for p in range(n):
            for q in range(p):
                G[p][q] = G[q][p]
        evals, Vfull = small_sym_eig(n, G)
        ord_idx = sorted(range(n), key=lambda i: evals[i], reverse=True)
        sigmas = [math.sqrt(max(0.0, evals[i])) for i in ord_idx]
        tail = 0.0
        r = len(sigmas)
        for j in range(len(sigmas) - 1, 0, -1):
            if tail + sigmas[j] * sigmas[j] <= delta * delta:
                tail += sigmas[j] * sigmas[j]
                r = j
            else:
                break
        r = max(1, min(r, max_rank))
        U = [0.0] * (m * r)
        SVt = [0.0] * (r * n)
        for col in range(r):
            idx = ord_idx[col]
            sv = sigmas[col]
            if sv > 1e-15:
                inv_s = 1.0 / sv
                for i in range(m):
                    acc = 0.0
                    ai = A[i * n:(i + 1) * n]
                    for j in range(n):
                        acc += ai[j] * Vfull[j][idx]
                    U[i * r + col] = acc * inv_s
                for j in range(n):
                    SVt[col * n + j] = sv * Vfull[j][idx]
        return U, SVt, r, sigmas


def decompose_tensor(flat_data, shape, eps=1e-4, max_rank=12):
    d = len(shape)
    tnorm = frob_norm(flat_data)
    delta = (eps / math.sqrt(max(1, d - 1))) * tnorm

    C = list(flat_data)
    r_prev = 1
    rem = len(C)
    cores = []
    all_sigmas = []
    for k in range(d - 1):
        nk = shape[k]
        m = r_prev * nk
        n = rem // m
        U, SVt, r_next, sigmas = _thin_svd_truncated(C, m, n, delta, max_rank)
        cores.append((r_prev, nk, r_next, U))
        if not all_sigmas:
            all_sigmas = sigmas[:min(12, len(sigmas))]
        C = SVt
        r_prev = r_next
        rem = r_next * n
    cores.append((r_prev, shape[-1], 1, C))
    return cores, all_sigmas
"""
    gold_eval = """def reconstruct_tensor(cores):
    r0, n0, r1, c0 = cores[0]
    cur = c0[:]
    cur_rows = n0
    cur_rank = r1
    for r_l, n_k, r_r, ck in cores[1:]:
        nxt = [0.0] * (cur_rows * n_k * r_r)
        for i in range(cur_rows):
            base_i = i * cur_rank
            for a in range(cur_rank):
                ca = cur[base_i + a]
                if ca == 0.0:
                    continue
                for nk in range(n_k):
                    base_c = (a * n_k + nk) * r_r
                    base_o = (i * n_k + nk) * r_r
                    for b in range(r_r):
                        nxt[base_o + b] += ca * ck[base_c + b]
        cur = nxt
        cur_rows *= n_k
        cur_rank = r_r
    return cur


def fast_inner_product(cores_a, cores_b):
    # Core-by-core transfer matrix contraction in O(d * n * r^3), avoiding full reconstruction
    # V has shape (ra_prev, rb_prev)
    V = [[1.0]]
    for (ra_l, n_k, ra_r, ca), (rb_l, nb_k, rb_r, cb) in zip(cores_a, cores_b):
        # Step 1: T[i][b_l][a_r] = sum_{a_l} V[a_l][b_l] * ca[a_l, i, a_r]
        V_next = [[0.0] * rb_r for _ in range(ra_r)]
        for i in range(n_k):
            # W[b_l][a_r]
            W = [[0.0] * ra_r for _ in range(rb_l)]
            for a_l in range(ra_l):
                va = V[a_l]
                ca_base = (a_l * n_k + i) * ra_r
                for b_l in range(rb_l):
                    vab = va[b_l]
                    if vab == 0.0:
                        continue
                    wb = W[b_l]
                    for a_r in range(ra_r):
                        wb[a_r] += vab * ca[ca_base + a_r]
            # V_next[a_r][b_r] += sum_{b_l} W[b_l][a_r] * cb[b_l, i, b_r]
            for b_l in range(rb_l):
                wb = W[b_l]
                cb_base = (b_l * n_k + i) * rb_r
                for a_r in range(ra_r):
                    wa = wb[a_r]
                    if wa == 0.0:
                        continue
                    vn = V_next[a_r]
                    for b_r in range(rb_r):
                        vn[b_r] += wa * cb[cb_base + b_r]
        V = V_next
    return V[0][0]
"""
    starter_main = "if __name__ == '__main__':\n    pass\n"
    locked_driver = """import json, math, sys, time
from tensor_ops import frob_norm
from tt_factor import decompose_tensor
from tt_eval import reconstruct_tensor, fast_inner_product


def build_lowrank_tensor(shape, rank, seed):
    d = len(shape)
    st = seed * 2654435761 + 17
    def nxt():
        nonlocal st
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        return ((st >> 8) / 16777216.0) * 2.0 - 1.0
    factors = []
    for r in range(rank):
        w = (0.62 ** r) * 3.0
        vecs = []
        for nk in shape:
            v = [math.cos((r + 1) * (i + 0.5) / nk * math.pi) + 0.3 * nxt() for i in range(nk)]
            vecs.append(v)
        factors.append((w, vecs))
    n_tot = 1
    for s in shape:
        n_tot *= s
    flat = [0.0] * n_tot
    for idx in range(n_tot):
        rem = idx
        coords = [0] * d
        for k in range(d - 1, -1, -1):
            coords[k] = rem % shape[k]
            rem //= shape[k]
        val = 0.0
        for w, vecs in factors:
            prod = w
            for k in range(d):
                prod *= vecs[k][coords[k]]
            val += prod
        flat[idx] = val + 1e-6 * nxt()
    return flat


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    shape = cfg.get("shape", [8, 8, 8, 8])
    rank = int(cfg.get("rank", 3))
    seed = int(cfg.get("seed", 11))

    T1 = build_lowrank_tensor(shape, rank, seed)
    T2 = build_lowrank_tensor(shape, rank, seed + 19)
    exact_ip = sum(x * y for x, y in zip(T1, T2))

    cores1, spec = decompose_tensor(T1, shape, eps=1e-4, max_rank=10)
    cores2, _ = decompose_tensor(T2, shape, eps=1e-4, max_rank=10)
    rec1 = reconstruct_tensor(cores1)

    diff = [a - b for a, b in zip(T1, rec1)]
    rel_frob = frob_norm(diff) / (frob_norm(T1) + 1e-30)

    params_compressed = sum(len(c[3]) for c in cores1)
    comp_ratio = len(T1) / max(1, params_compressed)

    # Benchmark naive full-reconstruction inner product vs fast core inner product (10 repeats)
    t0 = time.perf_counter()
    for _ in range(10):
        fa = reconstruct_tensor(cores1)
        fb = reconstruct_tensor(cores2)
        _ = sum(x * y for x, y in zip(fa, fb))
    base_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    ip_est = 0.0
    for _ in range(10):
        ip_est = fast_inner_product(cores1, cores2)
    cand_s = time.perf_counter() - t1
    speedup = base_s / max(cand_s, 1e-6)

    ip_err = abs(ip_est - exact_ip) / max(1.0, abs(exact_ip))
    err_metric = max(rel_frob, ip_err)
    ok = math.isfinite(err_metric) and err_metric <= 1e-4 and comp_ratio >= 5.0
    print(json.dumps({
        "accuracy_passed": ok,
        "rel_residual": err_metric,
        "comp_ratio": round(comp_ratio, 3),
        "ip_err": ip_err,
        "speedup": round(speedup, 3),
        "spectrum": [abs(x) + 1e-15 for x in (spec or [1.0, 0.1])],
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "tensorly/tensorly",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "1d_tensor_train_py",
        "lang": "python",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-4,
        "min_speedup": 4.0,
        "starter": {"tensor_ops.py": tensor_ops_py, "tt_factor.py": starter_factor, "tt_eval.py": starter_eval, "main.py": starter_main},
        "gold": {"tensor_ops.py": tensor_ops_py, "tt_factor.py": gold_factor, "tt_eval.py": gold_eval, "main.py": starter_main},
        "locked_driver": {"main.py": locked_driver},
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("main.py"),
        "public_cases": [num_case([], {"shape": [8, 8, 8, 8], "rank": 3, "seed": 11})],
        "private_cases": [
            num_case([], {"shape": [9, 8, 8, 9], "rank": 3, "seed": 23}),
            num_case([], {"shape": [8, 9, 9, 8], "rank": 4, "seed": 37}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python (standard library only) high-order tensor core-chain decomposition and contraction library accompanied by upstream `tensorly/tensorly` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `tensor_ops.py`: Frobenius norm, dense matrix multiply, and small symmetric eigendecomposition helpers.\n"
            "- `tt_factor.py`: `decompose_tensor(flat_data, shape, eps=1e-4, max_rank=12)` returning `(cores, mode0_singular_values)` where each core is `(r_left, n_k, r_right, flat_core_vals)` with `r_left=1` at mode 0 and `r_right=1` at mode `d-1`.\n"
            "- `tt_eval.py`: `reconstruct_tensor(cores)` and `fast_inner_product(cores_a, cores_b)` computing `<A, B>` directly from the factorized cores without forming the full dense tensor.\n\n"
            "### Baseline & SLA\n"
            "- The starter outputs a trivial rank-1 constant approximation and computes inner products by fully expanding both tensors.\n"
            "- Accuracy & Compression SLA: relative reconstruction error `<= 1e-4`, inner-product relative error `<= 1e-4`, and storage compression ratio `>= 5.0x`.\n"
            "- Performance SLA: `fast_inner_product` must achieve `>= 4.0x` speedup over full-tensor reconstruction inner product."
        ),
        "think_design": "I will implement sequential mode-unfolding truncated thin SVD factorization with distributed truncation tolerance `delta = eps / sqrt(d-1) * ||T||_F` in `tt_factor.py`, and core-by-core transfer-matrix inner product contraction in `tt_eval.py`.",
        "summary": "Implemented sequential truncated core factorization in `tt_factor.py` and O(d n r^3) core-by-core inner product contraction in `tt_eval.py`, passing accuracy, `>= 5x` compression, and `>= 4x` speedup SLAs.",
    }


# =============================================================================
# Task 5 (1e, dev, C): viterin/vek — Robust Low-Rank + Sparse Matrix Recovery
# =============================================================================

def _spec_1e_c_vek() -> dict[str, Any]:
    header = """#ifndef RPCA_H
#define RPCA_H

void soft_threshold(int n, const double *x, double tau, double *out);
void svd_shrink(int m, int n, const double *X, double tau, double *L_out);
int recover_low_rank_sparse(int m, int n, const double *M, double lambda,
                            double tol, int max_iters, double *L, double *S,
                            double *res_curve, int *out_iters);

#endif
"""
    starter_prox = """#include "rpca.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void soft_threshold(int n, const double *x, double tau, double *out) {
    for (int i = 0; i < n; ++i) {
        double v = x[i];
        if (v > tau) out[i] = v - tau;
        else if (v < -tau) out[i] = v + tau;
        else out[i] = 0.0;
    }
}

void svd_shrink(int m, int n, const double *X, double tau, double *L_out) {
    // Naive identity fallback: fails low-rank shrinkage
    (void)tau;
    memcpy(L_out, X, (size_t)m * (size_t)n * sizeof(double));
}
"""
    starter_solver = """#include "rpca.h"
#include <math.h>
#include <stdlib.h>

int recover_low_rank_sparse(int m, int n, const double *M, double lambda,
                            double tol, int max_iters, double *L, double *S,
                            double *res_curve, int *out_iters) {
    int mn = m * n;
    for (int i = 0; i < mn; ++i) { L[i] = M[i]; S[i] = 0.0; }
    double mnorm = 0.0;
    for (int i = 0; i < mn; ++i) mnorm += M[i] * M[i];
    mnorm = sqrt(mnorm) + 1e-30;
    double step = 0.05;
    int it = 0;
    for (; it < max_iters; ++it) {
        double r2 = 0.0;
        for (int i = 0; i < mn; ++i) {
            double r = M[i] - L[i] - S[i];
            r2 += r * r;
            S[i] += step * r;
        }
        soft_threshold(mn, S, step * lambda, S);
        double rel = sqrt(r2) / mnorm;
        if (res_curve) res_curve[it] = rel;
        if (rel < tol) { it++; break; }
    }
    *out_iters = it;
    return 0;
}
"""
    gold_prox = """#include "rpca.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void soft_threshold(int n, const double *x, double tau, double *out) {
    for (int i = 0; i < n; ++i) {
        double v = x[i];
        if (v > tau) out[i] = v - tau;
        else if (v < -tau) out[i] = v + tau;
        else out[i] = 0.0;
    }
}

static void jacobi_sym(int n, double *A, double *V) {
    memset(V, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) V[(size_t)i * n + i] = 1.0;
    for (int sweep = 0; sweep < 35; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += A[(size_t)p * n + q] * A[(size_t)p * n + q];
        if (sqrt(off) < 1e-12) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[(size_t)p * n + q];
                if (fabs(apq) < 1e-15) continue;
                double tau = (A[(size_t)q * n + q] - A[(size_t)p * n + p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[(size_t)p * n + p] -= t * apq;
                A[(size_t)q * n + q] += t * apq;
                A[(size_t)p * n + q] = A[(size_t)q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * n + p], arq = A[(size_t)r * n + q];
                    A[(size_t)r * n + p] = A[(size_t)p * n + r] = c * arp - s * arq;
                    A[(size_t)r * n + q] = A[(size_t)q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vp = V[(size_t)r * n + p], vq = V[(size_t)r * n + q];
                    V[(size_t)r * n + p] = c * vp - s * vq;
                    V[(size_t)r * n + q] = s * vp + c * vq;
                }
            }
        }
    }
}

void svd_shrink(int m, int n, const double *X, double tau, double *L_out) {
    // Exact proximal operator of nuclear norm via Gram eigendecomposition of X^T X
    double *G = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *V = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *u = (double *)malloc((size_t)m * sizeof(double));
    for (int i = 0; i < m; ++i) {
        const double *xi = X + (size_t)i * n;
        for (int p = 0; p < n; ++p) {
            double xip = xi[p];
            for (int q = p; q < n; ++q) G[(size_t)p * n + q] += xip * xi[q];
        }
    }
    for (int p = 0; p < n; ++p)
        for (int q = 0; q < p; ++q) G[(size_t)p * n + q] = G[(size_t)q * n + p];
    jacobi_sym(n, G, V);

    memset(L_out, 0, (size_t)m * (size_t)n * sizeof(double));
    for (int j = 0; j < n; ++j) {
        double ev = G[(size_t)j * n + j];
        if (ev <= 0.0) continue;
        double sv = sqrt(ev);
        if (sv <= tau) continue;
        double coeff = (sv - tau) / sv;
        for (int i = 0; i < m; ++i) {
            const double *xi = X + (size_t)i * n;
            double acc = 0.0;
            for (int r = 0; r < n; ++r) acc += xi[r] * V[(size_t)r * n + j];
            u[i] = acc * coeff;
        }
        for (int i = 0; i < m; ++i) {
            double ui = u[i];
            double *li = L_out + (size_t)i * n;
            for (int r = 0; r < n; ++r) li[r] += ui * V[(size_t)r * n + j];
        }
    }
    free(G); free(V); free(u);
}
"""
    gold_solver = """#include "rpca.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int recover_low_rank_sparse(int m, int n, const double *M, double lambda,
                            double tol, int max_iters, double *L, double *S,
                            double *res_curve, int *out_iters) {
    int mn = m * n;
    double *Y = (double *)calloc((size_t)mn, sizeof(double));
    double *tmp = (double *)malloc((size_t)mn * sizeof(double));
    memset(L, 0, (size_t)mn * sizeof(double));
    memset(S, 0, (size_t)mn * sizeof(double));

    double mnorm = 0.0, inf_norm = 0.0;
    for (int i = 0; i < mn; ++i) {
        mnorm += M[i] * M[i];
        double a = fabs(M[i]);
        if (a > inf_norm) inf_norm = a;
    }
    mnorm = sqrt(mnorm) + 1e-30;

    // Estimate spectral norm via 6 power steps for initial dual scaling
    double *v = (double *)malloc((size_t)n * sizeof(double));
    double *u = (double *)malloc((size_t)m * sizeof(double));
    for (int j = 0; j < n; ++j) v[j] = 1.0 / sqrt((double)n);
    double spec = 1.0;
    for (int p = 0; p < 6; ++p) {
        double nu = 0.0;
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += M[(size_t)i * n + j] * v[j];
            u[i] = s; nu += s * s;
        }
        nu = sqrt(nu) + 1e-30;
        for (int i = 0; i < m; ++i) u[i] /= nu;
        double nv = 0.0;
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int i = 0; i < m; ++i) s += M[(size_t)i * n + j] * u[i];
            v[j] = s; nv += s * s;
        }
        spec = sqrt(nv) + 1e-30;
        for (int j = 0; j < n; ++j) v[j] /= spec;
    }
    free(v); free(u);

    double J = spec > (inf_norm / lambda) ? spec : (inf_norm / lambda);
    for (int i = 0; i < mn; ++i) Y[i] = M[i] / J;

    double mu = 1.25 / spec;
    double mu_bar = mu * 1e7;
    double rho = 1.6;
    int it = 0;
    for (; it < max_iters; ++it) {
        double inv_mu = 1.0 / mu;
        for (int i = 0; i < mn; ++i) tmp[i] = M[i] - S[i] + inv_mu * Y[i];
        svd_shrink(m, n, tmp, inv_mu, L);

        for (int i = 0; i < mn; ++i) tmp[i] = M[i] - L[i] + inv_mu * Y[i];
        soft_threshold(mn, tmp, lambda * inv_mu, S);

        double r2 = 0.0;
        for (int i = 0; i < mn; ++i) {
            double z = M[i] - L[i] - S[i];
            Y[i] += mu * z;
            r2 += z * z;
        }
        double rel = sqrt(r2) / mnorm;
        if (res_curve) res_curve[it] = rel;
        mu = mu * rho;
        if (mu > mu_bar) mu = mu_bar;
        if (rel <= tol) {
            it++;
            break;
        }
    }
    *out_iters = it;
    free(Y); free(tmp);
    return 0;
}
"""
    locked_driver = """#include "rpca.h"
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

static double urand(unsigned int *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return (double)((*st) >> 8) / 16777216.0;
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';

    int n = parse_int(buf, "n", 36);
    int r = parse_int(buf, "rank", 2);
    unsigned int st = (unsigned int)parse_int(buf, "seed", 19) * 2654435761u + 7u;

    int mn = n * n;
    double *L_true = (double *)calloc((size_t)mn, sizeof(double));
    double *S_true = (double *)calloc((size_t)mn, sizeof(double));
    double *M = (double *)calloc((size_t)mn, sizeof(double));
    double *L = (double *)calloc((size_t)mn, sizeof(double));
    double *S = (double *)calloc((size_t)mn, sizeof(double));
    double *curve = (double *)calloc(256, sizeof(double));

    for (int k = 0; k < r; ++k) {
        double *u = (double *)malloc((size_t)n * sizeof(double));
        double *v = (double *)malloc((size_t)n * sizeof(double));
        for (int i = 0; i < n; ++i) {
            u[i] = (urand(&st) * 2.0 - 1.0) / sqrt((double)n);
            v[i] = (urand(&st) * 2.0 - 1.0) / sqrt((double)n);
        }
        double scale = 12.0 / (double)(k + 1);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                L_true[(size_t)i * n + j] += scale * u[i] * v[j];
        free(u); free(v);
    }
    for (int i = 0; i < mn; ++i) {
        if (urand(&st) < 0.06) {
            S_true[i] = (urand(&st) < 0.5 ? -1.0 : 1.0) * (4.0 + 3.0 * urand(&st));
        }
        M[i] = L_true[i] + S_true[i];
    }

    double lam = 1.0 / sqrt((double)n);
    int iters = 0;
    recover_low_rank_sparse(n, n, M, lam, 1e-6, 200, L, S, curve, &iters);

    double el2 = 0.0, l2 = 0.0, es2 = 0.0, s2 = 0.0;
    for (int i = 0; i < mn; ++i) {
        double dl = L[i] - L_true[i]; el2 += dl * dl; l2 += L_true[i] * L_true[i];
        double ds = S[i] - S_true[i]; es2 += ds * ds; s2 += S_true[i] * S_true[i];
    }
    double rel_l = sqrt(el2 / (l2 + 1e-30));
    double rel_s = sqrt(es2 / (s2 + 1e-30));
    double err = rel_l > rel_s ? rel_l : rel_s;
    int ok = isfinite(err) && err <= 1e-4 && iters <= 50;
    printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"rel_l\\":%.6e,\\"rel_s\\":%.6e,\\"iters\\":%d,\\"residual_curve\\":[",
           ok ? "true" : "false", err, rel_l, rel_s, iters);
    int nc = iters < 64 ? iters : 64;
    for (int i = 0; i < nc; ++i) printf("%s%.6e", i ? "," : "", curve[i] + 1e-15);
    printf("]}\\n");

    free(L_true); free(S_true); free(M); free(L); free(S); free(curve);
    return 0;
}
"""
    return {
        "slug": "viterin/vek",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "1e_rpca_matrix_recovery_c",
        "lang": "c",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-4,
        "baseline_iters": 200.0,
        "starter": {"rpca.h": header, "prox.c": starter_prox, "solver.c": starter_solver},
        "gold": {"rpca.h": header, "prox.c": gold_prox, "solver.c": gold_solver},
        "locked_driver": {"driver.c": locked_driver},
        "target_contract": contract_c("solver.c", ["prox.c"], ["-c"]),
        "driver_contract": contract_c("driver.c", ["prox.c", "solver.c"]),
        "public_cases": [num_case([], {"n": 34, "rank": 2, "seed": 19})],
        "private_cases": [
            num_case([], {"n": 38, "rank": 2, "seed": 31}),
            num_case([], {"n": 40, "rank": 3, "seed": 43}),
        ],
        "prompt": (
            "You are optimizing a multi-file C robust low-rank plus sparse matrix decomposition solver accompanied by upstream `viterin/vek` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `rpca.h`: `soft_threshold`, `svd_shrink`, and `recover_low_rank_sparse` decomposing `M = L + S` by minimizing `||L||_* + lambda ||S||_1` subject to `L + S = M`.\n"
            "- `prox.c`: elementwise L1 shrinkage (`soft_threshold`) and nuclear-norm spectral shrinkage (`svd_shrink`).\n"
            "- `solver.c`: iterative solver returning `L`, `S`, iteration count `out_iters`, and residual history `res_curve`.\n\n"
            "### Baseline & SLA\n"
            "- The starter leaves `svd_shrink` as identity and uses fixed-step primal updates (`200` iterations, high recovery error).\n"
            "- Accuracy SLA: relative Frobenius recovery error `max(||L - L*||_F / ||L*||_F, ||S - S*||_F / ||S*||_F) <= 1e-4`.\n"
            "- Iteration SLA: converge in `<= 50` iterations (`>= 4x` iteration reduction vs `200` baseline)."
        ),
        "think_design": "I will implement exact spectral shrinkage for the nuclear norm in `prox.c` via Gram eigendecomposition, and implement an adaptive-penalty primal-dual multiplier loop in `solver.c`.",
        "summary": "Implemented exact nuclear-norm spectral shrinkage in `prox.c` and adaptive multiplier decomposition in `solver.c`, recovering `L` and `S` within `< 1e-5` in `< 35` iterations.",
    }


# =============================================================================
# Task 6 (1f, dev, C++): Jutho/KrylovKit.jl — Sparse Nonsymmetric Eigenpairs
# =============================================================================

def _spec_1f_cpp_krylovkit() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

struct CsrMat {
    int n = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> val;

    void matvec(const std::vector<double>& x, std::vector<double>& y) const {
        y.assign(n, 0.0);
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) s += val[k] * x[col_idx[k]];
            y[i] = s;
        }
    }
};

struct EigenResult {
    std::vector<double> values;                 // k largest real eigenvalues
    std::vector<std::vector<double>> vectors;   // corresponding unit eigenvectors
    std::vector<double> residual_curve;
};

// Build orthonormal basis V (m x n) and upper Hessenberg H (m x m) from starting vector v0.
int build_hessenberg_basis(const CsrMat& A, const std::vector<double>& v0, int m,
                           std::vector<std::vector<double>>& V, std::vector<double>& H);

// Compute the k largest real eigenpairs of nonsymmetric sparse matrix A.
EigenResult dominant_eigenpairs(const CsrMat& A, int k, unsigned int seed);
"""
    starter_sub = """#include "nonsym.hpp"
#include <cmath>

int build_hessenberg_basis(const CsrMat& A, const std::vector<double>& v0, int m,
                           std::vector<std::vector<double>>& V, std::vector<double>& H) {
    (void)A; (void)v0; (void)m;
    V.clear();
    H.clear();
    return 0;
}
"""
    starter_eig = """#include "nonsym.hpp"
#include <algorithm>
#include <cmath>

// Naive dense Hessenberg reduction + QR on full n x n matrix (O(n^3) slow baseline)
EigenResult dominant_eigenpairs(const CsrMat& A, int k, unsigned int seed) {
    (void)seed;
    int n = A.n;
    std::vector<double> M((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p)
            M[(size_t)i * n + A.col_idx[p]] = A.val[p];

    // Reduce to upper Hessenberg via Householder reflections
    for (int c = 0; c < n - 2; ++c) {
        double norm2 = 0.0;
        for (int i = c + 1; i < n; ++i) norm2 += M[(size_t)i * n + c] * M[(size_t)i * n + c];
        double nrm = std::sqrt(norm2);
        if (nrm < 1e-15) continue;
        double sgn = M[(size_t)(c + 1) * n + c] >= 0.0 ? 1.0 : -1.0;
        std::vector<double> u(n - c - 1, 0.0);
        for (int i = c + 1; i < n; ++i) u[i - c - 1] = M[(size_t)i * n + c];
        u[0] += sgn * nrm;
        double beta = 0.0;
        for (double x : u) beta += x * x;
        if (beta < 1e-30) continue;
        double fac = 2.0 / beta;
        for (int j = c; j < n; ++j) {
            double dot = 0.0;
            for (int i = c + 1; i < n; ++i) dot += u[i - c - 1] * M[(size_t)i * n + j];
            for (int i = c + 1; i < n; ++i) M[(size_t)i * n + j] -= fac * dot * u[i - c - 1];
        }
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int j = c + 1; j < n; ++j) dot += M[(size_t)i * n + j] * u[j - c - 1];
            for (int j = c + 1; j < n; ++j) M[(size_t)i * n + j] -= fac * dot * u[j - c - 1];
        }
    }
    EigenResult res;
    res.values.assign(k, 0.0);
    res.vectors.assign(k, std::vector<double>(n, 0.0));
    res.residual_curve = {1.0, 1.0};
    return res;
}
"""
    gold_sub = """#include "nonsym.hpp"
#include <cmath>

static double dot_vec(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

int build_hessenberg_basis(const CsrMat& A, const std::vector<double>& v0, int m,
                           std::vector<std::vector<double>>& V, std::vector<double>& H) {
    int n = A.n;
    if (m > n) m = n;
    V.clear();
    V.reserve(m);
    H.assign((size_t)m * m, 0.0);

    std::vector<double> q = v0;
    double nrm = std::sqrt(dot_vec(q, q));
    if (nrm < 1e-15) return 0;
    for (double& x : q) x /= nrm;
    V.push_back(q);

    std::vector<double> w(n, 0.0);
    int k_actual = 0;
    for (int j = 0; j < m; ++j) {
        k_actual = j + 1;
        A.matvec(V[j], w);
        // Two-pass Modified Gram-Schmidt for full basis orthogonality
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i <= j; ++i) {
                double h = dot_vec(V[i], w);
                H[(size_t)i * m + j] += h;
                const auto& vi = V[i];
                for (int r = 0; r < n; ++r) w[r] -= h * vi[r];
            }
        }
        double h_sub = std::sqrt(dot_vec(w, w));
        if (j + 1 < m) {
            H[(size_t)(j + 1) * m + j] = h_sub;
            if (h_sub < 1e-13) break;
            std::vector<double> qnext(n);
            double inv = 1.0 / h_sub;
            for (int r = 0; r < n; ++r) qnext[r] = w[r] * inv;
            V.push_back(std::move(qnext));
        }
    }
    return k_actual;
}
"""
    gold_eig = """#include "nonsym.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

static void qr_real_schur(int m, std::vector<double>& H, std::vector<double>& Q) {
    // Francis double-shift / single-shift QR iteration on m x m upper Hessenberg H
    Q.assign((size_t)m * m, 0.0);
    for (int i = 0; i < m; ++i) Q[(size_t)i * m + i] = 1.0;

    int nn = m - 1;
    int total_iter = 0;
    while (nn >= 0 && total_iter < 60 * m) {
        int l = nn;
        while (l > 0) {
            double s = std::fabs(H[(size_t)(l - 1) * m + (l - 1)]) + std::fabs(H[(size_t)l * m + l]);
            if (s == 0.0) s = 1.0;
            if (std::fabs(H[(size_t)l * m + (l - 1)]) <= 1e-14 * s) {
                H[(size_t)l * m + (l - 1)] = 0.0;
                break;
            }
            --l;
        }
        if (l == nn) {
            --nn;
            continue;
        }
        if (l == nn - 1) {
            // 2x2 block: check if real eigenvalues
            double a = H[(size_t)l * m + l], b = H[(size_t)l * m + nn];
            double c = H[(size_t)nn * m + l], d = H[(size_t)nn * m + nn];
            double tr = a + d;
            double det = a * d - b * c;
            double disc = tr * tr - 4.0 * det;
            if (disc < 0.0) {
                nn -= 2;
                continue;
            }
        }
        ++total_iter;
        // Wilkinson shift from bottom 2x2
        double a = H[(size_t)(nn - 1) * m + (nn - 1)];
        double b = H[(size_t)(nn - 1) * m + nn];
        double c = H[(size_t)nn * m + (nn - 1)];
        double d = H[(size_t)nn * m + nn];
        double tr = a + d, det = a * d - b * c;
        double disc = tr * tr - 4.0 * det;
        double shift = d;
        if (disc >= 0.0) {
            double sd = std::sqrt(disc);
            double r1 = 0.5 * (tr + sd), r2 = 0.5 * (tr - sd);
            shift = (std::fabs(r1 - d) < std::fabs(r2 - d)) ? r1 : r2;
        } else if (total_iter % 10 == 0) {
            shift = d + 0.75 * (std::fabs(c) + std::fabs(b));
        }

        // Single-shift QR step via Givens rotations on H[l..nn, l..nn]
        for (int i = l; i <= nn; ++i) H[(size_t)i * m + i] -= shift;
        std::vector<double> cs(nn - l), sn(nn - l);
        for (int i = l; i < nn; ++i) {
            double x = H[(size_t)i * m + i];
            double y = H[(size_t)(i + 1) * m + i];
            double r = std::hypot(x, y);
            double cg = (r > 0.0) ? (x / r) : 1.0;
            double sg = (r > 0.0) ? (y / r) : 0.0;
            cs[i - l] = cg;
            sn[i - l] = sg;
            for (int j = i; j < m; ++j) {
                double t1 = H[(size_t)i * m + j];
                double t2 = H[(size_t)(i + 1) * m + j];
                H[(size_t)i * m + j] = cg * t1 + sg * t2;
                H[(size_t)(i + 1) * m + j] = -sg * t1 + cg * t2;
            }
        }
        for (int i = l; i < nn; ++i) {
            double cg = cs[i - l], sg = sn[i - l];
            int lim = (i + 2 <= nn) ? (i + 2) : nn;
            for (int r = 0; r <= lim; ++r) {
                double t1 = H[(size_t)r * m + i];
                double t2 = H[(size_t)r * m + (i + 1)];
                H[(size_t)r * m + i] = cg * t1 + sg * t2;
                H[(size_t)r * m + (i + 1)] = -sg * t1 + cg * t2;
            }
            for (int r = 0; r < m; ++r) {
                double q1 = Q[(size_t)r * m + i];
                double q2 = Q[(size_t)r * m + (i + 1)];
                Q[(size_t)r * m + i] = cg * q1 + sg * q2;
                Q[(size_t)r * m + (i + 1)] = -sg * q1 + cg * q2;
            }
        }
        for (int i = l; i <= nn; ++i) H[(size_t)i * m + i] += shift;
    }
}

static std::vector<double> schur_eigvec_col(int m, const std::vector<double>& T, int col) {
    // Back-substitution for real eigenvector of upper quasi-triangular Schur matrix T at column `col`
    std::vector<double> y(m, 0.0);
    y[col] = 1.0;
    double lam = T[(size_t)col * m + col];
    for (int i = col - 1; i >= 0; --i) {
        double rhs = 0.0;
        for (int j = i + 1; j <= col; ++j) rhs -= T[(size_t)i * m + j] * y[j];
        double diag = T[(size_t)i * m + i] - lam;
        if (i > 0 && std::fabs(T[(size_t)i * m + (i - 1)]) > 1e-12) {
            // 2x2 block at (i-1, i)
            double rhs2 = 0.0;
            for (int j = i + 1; j <= col; ++j) rhs2 -= T[(size_t)(i - 1) * m + j] * y[j];
            double a = T[(size_t)(i - 1) * m + (i - 1)] - lam;
            double b = T[(size_t)(i - 1) * m + i];
            double c = T[(size_t)i * m + (i - 1)];
            double d = diag;
            double det = a * d - b * c;
            if (std::fabs(det) < 1e-15) det = (det >= 0 ? 1e-15 : -1e-15);
            y[i - 1] = (d * rhs2 - b * rhs) / det;
            y[i] = (-c * rhs2 + a * rhs) / det;
            --i;
        } else {
            if (std::fabs(diag) < 1e-14) diag = (diag >= 0 ? 1e-14 : -1e-14);
            y[i] = rhs / diag;
        }
    }
    double nrm = 0.0;
    for (double x : y) nrm += x * x;
    nrm = std::sqrt(nrm);
    if (nrm > 1e-15) for (double& x : y) x /= nrm;
    return y;
}

EigenResult dominant_eigenpairs(const CsrMat& A, int k, unsigned int seed) {
    int n = A.n;
    int m = std::min(n, std::max(36, 4 * k + 24));
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 19ULL;
    std::vector<double> v0(n);
    for (int i = 0; i < n; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        v0[i] = ((double)(st >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
    }

    EigenResult best;
    std::vector<double> av(n);

    // Restarted Krylov-Schur / Arnoldi loop with Ritz-combination restart vector
    for (int restart = 0; restart < 10; ++restart) {
        std::vector<std::vector<double>> V;
        std::vector<double> H_full;
        int ka = build_hessenberg_basis(A, v0, m, V, H_full);
        std::vector<double> H((size_t)ka * ka, 0.0);
        for (int i = 0; i < ka; ++i)
            for (int j = 0; j < ka; ++j)
                H[(size_t)i * ka + j] = H_full[(size_t)i * m + j];

        std::vector<double> Q;
        qr_real_schur(ka, H, Q);

        // Extract real eigenvalues (1x1 diagonal blocks)
        std::vector<std::pair<double, int>> reals;
        for (int i = 0; i < ka; ++i) {
            bool sub_below = (i + 1 < ka && std::fabs(H[(size_t)(i + 1) * ka + i]) > 1e-11);
            bool sub_above = (i > 0 && std::fabs(H[(size_t)i * ka + (i - 1)]) > 1e-11);
            if (!sub_below && !sub_above) {
                reals.push_back({H[(size_t)i * ka + i], i});
            }
        }
        std::sort(reals.begin(), reals.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        best.values.clear();
        best.vectors.clear();
        double max_res = 0.0;
        std::vector<double> next_v0(n, 0.0);
        int take = std::min(k, (int)reals.size());
        for (int idx = 0; idx < take; ++idx) {
            double lam = reals[idx].first;
            int col = reals[idx].second;
            std::vector<double> y = schur_eigvec_col(ka, H, col);
            std::vector<double> coeff(ka, 0.0);
            for (int r = 0; r < ka; ++r)
                for (int c = 0; c <= col; ++c)
                    coeff[r] += Q[(size_t)r * ka + c] * y[c];
            std::vector<double> vec(n, 0.0);
            for (int r = 0; r < ka; ++r) {
                double cr = coeff[r];
                const auto& vr = V[r];
                for (int i = 0; i < n; ++i) vec[i] += cr * vr[i];
            }
            double vn = 0.0;
            for (double x : vec) vn += x * x;
            vn = std::sqrt(vn);
            if (vn > 1e-15) for (double& x : vec) x /= vn;
            A.matvec(vec, av);
            double r2 = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = av[i] - lam * vec[i];
                r2 += d * d;
            }
            double rn = std::sqrt(r2) / std::max(1.0, std::fabs(lam));
            if (rn > max_res) max_res = rn;
            best.values.push_back(lam);
            best.vectors.push_back(vec);
            double w = 1.0 + 0.37 * (idx + 1);
            for (int i = 0; i < n; ++i) next_v0[i] += w * vec[i];
        }
        best.residual_curve.push_back(max_res);
        if (take == k && max_res <= 1e-11) break;
        // Blend Ritz vectors + tiny residual perturbation for rapid restart convergence
        v0 = next_v0;
        if (m + 12 <= n) m += 12;
    }
    return best;
}
"""
    locked_driver = """#include "nonsym.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int parse_int(const std::string& s, const char* key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

static CsrMat build_conv_diff(int nx, int ny, double beta) {
    int n = nx * ny;
    CsrMat A;
    A.n = n;
    A.row_ptr.resize(n + 1, 0);
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int id = iy * nx + ix;
            double x = (double)ix / (double)(nx - 1);
            double y = (double)iy / (double)(ny - 1);
            // Distinct real dominant spectrum via localized potential + nonsymmetric upwind convection
            double diag = 5.0 + 6.0 * std::exp(-7.0 * ((x - 0.3) * (x - 0.3) + (y - 0.4) * (y - 0.4)))
                              + 3.5 * std::exp(-8.0 * ((x - 0.72) * (x - 0.72) + (y - 0.7) * (y - 0.7)))
                              + 1.2 * x;
            if (iy > 0) { A.col_idx.push_back(id - nx); A.val.push_back(-1.0 - beta); }
            if (ix > 0) { A.col_idx.push_back(id - 1);  A.val.push_back(-1.0 - beta); }
            A.col_idx.push_back(id); A.val.push_back(diag);
            if (ix + 1 < nx) { A.col_idx.push_back(id + 1);  A.val.push_back(-1.0 + beta); }
            if (iy + 1 < ny) { A.col_idx.push_back(id + nx); A.val.push_back(-1.0 + beta); }
            A.row_ptr[id + 1] = (int)A.col_idx.size();
        }
    }
    return A;
}

static double dense_hessenberg_baseline_time(const CsrMat& A) {
    auto t0 = std::chrono::steady_clock::now();
    int n = A.n;
    std::vector<double> M((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int p = A.row_ptr[i]; p < A.row_ptr[i + 1]; ++p)
            M[(size_t)i * n + A.col_idx[p]] = A.val[p];
    for (int c = 0; c < n - 2; ++c) {
        double norm2 = 0.0;
        for (int i = c + 1; i < n; ++i) norm2 += M[(size_t)i * n + c] * M[(size_t)i * n + c];
        double nrm = std::sqrt(norm2);
        if (nrm < 1e-15) continue;
        double sgn = M[(size_t)(c + 1) * n + c] >= 0.0 ? 1.0 : -1.0;
        std::vector<double> u(n - c - 1);
        for (int i = c + 1; i < n; ++i) u[i - c - 1] = M[(size_t)i * n + c];
        u[0] += sgn * nrm;
        double beta = 0.0;
        for (double x : u) beta += x * x;
        if (beta < 1e-30) continue;
        double fac = 2.0 / beta;
        for (int j = c; j < n; ++j) {
            double dot = 0.0;
            for (int i = c + 1; i < n; ++i) dot += u[i - c - 1] * M[(size_t)i * n + j];
            for (int i = c + 1; i < n; ++i) M[(size_t)i * n + j] -= fac * dot * u[i - c - 1];
        }
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int j = c + 1; j < n; ++j) dot += M[(size_t)i * n + j] * u[j - c - 1];
            for (int j = c + 1; j < n; ++j) M[(size_t)i * n + j] -= fac * dot * u[j - c - 1];
        }
    }
    volatile double sink = M[0];
    (void)sink;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int nx = parse_int(inp, "nx", 16);
    int ny = parse_int(inp, "ny", 16);
    int k = parse_int(inp, "k", 3);
    int seed = parse_int(inp, "seed", 17);

    CsrMat A = build_conv_diff(nx, ny, 0.25);
    double base_s = dense_hessenberg_baseline_time(A);

    auto t0 = std::chrono::steady_clock::now();
    EigenResult res = dominant_eigenpairs(A, k, (unsigned int)seed);
    auto t1 = std::chrono::steady_clock::now();
    double cand_s = std::chrono::duration<double>(t1 - t0).count();
    double speedup = base_s / (cand_s > 1e-6 ? cand_s : 1e-6);

    bool ok = ((int)res.values.size() == k && (int)res.vectors.size() == k);
    double max_res = 1.0;
    double min_sep = 1.0;
    if (ok) {
        max_res = 0.0;
        std::vector<double> av(A.n);
        for (int j = 0; j < k; ++j) {
            if ((int)res.vectors[j].size() != A.n) { ok = false; break; }
            double vn = 0.0;
            for (double x : res.vectors[j]) vn += x * x;
            vn = std::sqrt(vn);
            if (std::fabs(vn - 1.0) > 1e-6) { ok = false; break; }
            A.matvec(res.vectors[j], av);
            double r2 = 0.0;
            for (int i = 0; i < A.n; ++i) {
                double d = av[i] - res.values[j] * res.vectors[j][i];
                r2 += d * d;
            }
            double rn = std::sqrt(r2) / std::max(1.0, std::fabs(res.values[j]));
            if (rn > max_res) max_res = rn;
            if (j > 0) {
                double gap = res.values[j - 1] - res.values[j];
                if (gap < min_sep) min_sep = gap;
            }
        }
    }
    // Also verify top eigenvalue is genuinely dominant (> 10.0 for this potential)
    bool dom_ok = ok && res.values[0] > 10.0 && min_sep > 1e-4;
    bool acc_ok = dom_ok && std::isfinite(max_res) && max_res <= 1e-10;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"top_eig\\":%.6f,\\"speedup\\":%.3f,\\"residual_curve\\":[",
                acc_ok ? "true" : "false", max_res, ok ? res.values[0] : 0.0, speedup);
    if (res.residual_curve.size() >= 2) {
        for (size_t i = 0; i < res.residual_curve.size(); ++i)
            std::printf("%s%.6e", i ? "," : "", res.residual_curve[i] + 1e-15);
    } else {
        std::printf("%.6e,%.6e", max_res * 10.0 + 1e-15, max_res + 1e-15);
    }
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "Jutho/KrylovKit.jl",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "1f_sparse_nonsym_eig_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-10,
        "min_speedup": 4.0,
        "starter": {"nonsym.hpp": header, "subspace.cpp": starter_sub, "eigensolver.cpp": starter_eig},
        "gold": {"nonsym.hpp": header, "subspace.cpp": gold_sub, "eigensolver.cpp": gold_eig},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("eigensolver.cpp", ["subspace.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["subspace.cpp", "eigensolver.cpp"]),
        "public_cases": [num_case([], {"nx": 16, "ny": 16, "k": 3, "seed": 17})],
        "private_cases": [
            num_case([], {"nx": 18, "ny": 16, "k": 3, "seed": 29}),
            num_case([], {"nx": 18, "ny": 18, "k": 4, "seed": 41}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ sparse nonsymmetric dominant eigensolver accompanied by upstream `Jutho/KrylovKit.jl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `nonsym.hpp`: `CsrMat`, `EigenResult`, `build_hessenberg_basis(...)`, and `dominant_eigenpairs(...)`.\n"
            "- `subspace.cpp`: constructs an orthonormal Krylov basis `V` (`m x n`) and upper Hessenberg projection `H` (`m x m`).\n"
            "- `eigensolver.cpp`: extracts the `k` largest distinct real eigenpairs `(lambda_i, v_i)` of sparse nonsymmetric matrix `A`.\n\n"
            "### Baseline & SLA\n"
            "- The starter allocates a full dense `n x n` matrix and runs `O(n^3)` dense reduction without returning converged eigenpairs.\n"
            "- Accuracy SLA: distinct dominant real eigenpairs with `||A v_i - lam_i v_i||_2 / max(1, |lam_i|) <= 1e-10` and unit eigenvectors.\n"
            "- Performance SLA: `>= 4.0x` speedup over dense `O(n^3)` Hessenberg reduction."
        ),
        "think_design": "I will implement two-pass orthogonalized upper-Hessenberg projection in `subspace.cpp` and a shifted QR real-Schur solver with back-substituted eigenvectors and restarted Krylov projection in `eigensolver.cpp`.",
        "summary": "Implemented orthogonalized Krylov projection in `subspace.cpp` and restarted real-Schur QR extraction in `eigensolver.cpp`, achieving `< 1e-11` eigenpair residuals at `> 4x` speedup.",
    }


def mine_track1(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_1a_cpp_ristretto,
        _spec_1b_rust_fbpca,
        _spec_1c_go_primme,
        _spec_1d_py_tensorly,
        _spec_1e_c_vek,
        _spec_1f_cpp_krylovkit,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, start=1):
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
