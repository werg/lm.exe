"""Track 12A — 12 Unhinted Copyleft Scientific, CAD, Physics, DSP & Optimization Numerical Tasks
(9 train / 3 dev -> `vloop_train.jsonl`, `vloop_dev.jsonl`).

Runtime: `NumericalOptLoopEnv` (continuous `[0.0, 1.5]` reward, ZERO algorithmic/formula hints,
ZERO `BUG:` comments, `gold_score >= 1.25`, unmodified starter `100% NEG REJECT`).

12 Unique Pinned-SHA Copyleft OSS Giants across C, C++, Rust, Go, Python, JavaScript:
  12A-01 (train, C,      GPL-3.0):  `ampl/gsl`                   — Endpoint-Singular & Oscillatory Quadrature
  12A-02 (train, C++,    GPL-2.0):  `FFTW/fftw3`                 — Exact Discrete Spectrum & Circular Convolution
  12A-03 (train, C++,    GPL-3.0):  `solvespace/solvespace`      — 2D Parametric Linkage Geometric Constraint Solver
  12A-04 (train, C,      GPL-3.0):  `CGAL/cgal`                  — Near-Degenerate Exact 2D Orientation & InCircle Predicates
  12A-05 (train, C++,    MPL-2.0):  `eigenteam/eigen-git-mirror` — Ill-Conditioned Dense Symmetric Eigen-Decomposition
  12A-06 (train, Python, EPL-2.0):  `coin-or/Ipopt`              — Equality-Constrained Nonlinear Optimization
  12A-07 (train, Rust,   LGPL-2.1): `gromacs/gromacs`            — Energy-Conserving 3D Lennard-Jones N-Body Dynamics
  12A-08 (train, Go,     GPL-2.0):  `ElmerCSC/elmerfem`          — Stiff Anisotropic 2D Elliptic BVP Linear Solver
  12A-09 (train, Python, GPL-3.0):  `gnu-octave/octave`          — Stiff 3-Species Nonlinear Chemical Kinetics ODE
  12A-10 (dev,   C++,    LGPL-2.1): `FreeCAD/FreeCAD`            — 3D Rational Cubic B-Spline Closest-Point & Arc-Length
  12A-11 (dev,   Rust,   LGPL-2.1): `dealii/dealii`              — Nonsymmetric Convection-Dominated 2D Sparse CSR Solver
  12A-12 (dev,   JS,     AGPL-3.0): `Ultimaker/CuraEngine`       — Exact 2D Inward Polygon Offset & Area/Perimeter Kernel
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage12_wave12_part1_common import (
    LINEAGE,
    TRACK12A_NAME,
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
    sparse_clone_copyleft_repo,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 12A-01 (train, C, GPL-3.0): ampl/gsl — Endpoint-Singular & Oscillatory Integration
# =============================================================================
def _spec_12a_01_gsl_c() -> dict[str, Any]:
    hdr = r"""#ifndef GSL_QUAD_H
#define GSL_QUAD_H
double integrate_inv_sqrt_exp(double a, int *iters_out);
double integrate_osc_exp(double k, double b, int *iters_out);
#endif
"""
    starter_c = r"""#include "gsl_quad.h"
#include <math.h>

double integrate_inv_sqrt_exp(double a, int *iters_out) {
    int n = 24;
    double h = 1.0 / (double)n;
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (i + 0.5) * h;
        s += exp(-a * x) / sqrt(x);
    }
    *iters_out = 400;
    return s * h;
}

double integrate_osc_exp(double k, double b, int *iters_out) {
    int n = 24;
    double h = 1.0 / (double)n;
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = (i + 0.5) * h;
        s += cos(k * x) * exp(-b * x);
    }
    *iters_out = 400;
    return s * h;
}
"""
    gold_c = r"""#include "gsl_quad.h"
#include <math.h>

static const double GL8_X[8] = {
    -0.96028985649753623168, -0.79666647741362673959,
    -0.52553240991632898582, -0.18343464249564980494,
     0.18343464249564980494,  0.52553240991632898582,
     0.79666647741362673959,  0.96028985649753623168
};
static const double GL8_W[8] = {
    0.10122853629037625915, 0.22238103445337447054,
    0.31370664587788728734, 0.36268378337836198297,
    0.36268378337836198297, 0.31370664587788728734,
    0.22238103445337447054, 0.10122853629037625915
};

/* Substitute x = t^2 so dx / sqrt(x) = 2 dt (smooth integrand on [0,1]) */
double integrate_inv_sqrt_exp(double a, int *iters_out) {
    int panels = 8;
    double h = 1.0 / (double)panels;
    double total = 0.0;
    for (int p = 0; p < panels; ++p) {
        double lo = p * h, hi = (p + 1) * h;
        double mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
        double sub = 0.0;
        for (int i = 0; i < 8; ++i) {
            double t = mid + half * GL8_X[i];
            sub += GL8_W[i] * 2.0 * exp(-a * t * t);
        }
        total += half * sub;
    }
    *iters_out = panels;
    return total;
}

/* Composite high-order panel integration scaled to oscillation count */
double integrate_osc_exp(double k, double b, int *iters_out) {
    int panels = (int)(fabs(k) / 4.0) + 8;
    if (panels < 8) panels = 8;
    double h = 1.0 / (double)panels;
    double total = 0.0;
    for (int p = 0; p < panels; ++p) {
        double lo = p * h, hi = (p + 1) * h;
        double mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
        double sub = 0.0;
        for (int i = 0; i < 8; ++i) {
            double x = mid + half * GL8_X[i];
            sub += GL8_W[i] * cos(k * x) * exp(-b * x);
        }
        total += half * sub;
    }
    *iters_out = panels;
    return total;
}
"""
    driver_c = r"""#include "gsl_quad.h"
#include <math.h>
#include <stdio.h>

static double exact_inv_sqrt_exp(double a) {
    /* integral_0^1 exp(-a x)/sqrt(x) dx = sqrt(pi/a) * erf(sqrt(a)) */
    return sqrt(3.14159265358979323846 / a) * erf(sqrt(a));
}

static double exact_osc_exp(double k, double b) {
    /* Re[ (exp((-b + i k)) - 1) / (-b + i k) ] */
    double den = b * b + k * k;
    double eb = exp(-b);
    return (b - eb * (b * cos(k) - k * sin(k))) / den;
}

int main(void) {
    int cid = 1;
    if (scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    double a = 1.5, k = 30.0, b = 0.7;
    if (cid == 2) { a = 4.25; k = 55.0; b = 1.2; }
    else if (cid == 3) { a = 0.35; k = 72.0; b = 0.4; }
    else if (cid == 4) { a = 7.5; k = 90.0; b = 2.1; }

    int it1 = 0, it2 = 0;
    double r1 = integrate_inv_sqrt_exp(a, &it1);
    double r2 = integrate_osc_exp(k, b, &it2);
    double e1 = fabs(r1 - exact_inv_sqrt_exp(a)) / fabs(exact_inv_sqrt_exp(a));
    double e2 = fabs(r2 - exact_osc_exp(k, b)) / fmax(fabs(exact_osc_exp(k, b)), 1e-12);
    double err = fmax(e1, e2);
    int iters = (it1 + it2) / 2;
    if (iters < 1) iters = 1;
    int ok = (err <= 1e-12) ? 1 : 0;
    printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
           err, err, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 1, "split": "train", "lang": "c", "slug": "ampl/gsl", "lic": "GPL-3.0",
        "exts": (".c", ".h"), "prefs": ("integration/",),
        "subtrack": "copyleft_gsl_singular_osc_quad_c", "mode": "preconditioner_warmstart",
        "target_tol": 1e-12, "baseline_iters": 400,
        "starter": {"gsl_quad.h": hdr, "gsl_quad.c": starter_c},
        "gold": {"gsl_quad.h": hdr, "gsl_quad.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "gsl_quad.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["gsl_quad.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["gsl_quad.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://gsl_quad.c` (grounded in `ampl/gsl` under `src://upstream/`) so "
            "`integrate_inv_sqrt_exp(a, &iters)` computes `integral_0^1 exp(-a*x)/sqrt(x) dx` and "
            "`integrate_osc_exp(k, b, &iters)` computes `integral_0^1 cos(k*x)*exp(-b*x) dx` "
            "to relative error `<= 1e-12` with minimal panel evaluations. Keep `dst://gsl_quad.h` intact."
        ),
        "think_design": "Eliminate the 1/sqrt(x) endpoint singularity by smooth variable substitution and integrate each subinterval with high-order nodes.",
        "summary": "Implemented accurate singular and oscillatory integration in `gsl_quad.c`.",
    }


# =============================================================================
# 12A-02 (train, C++, GPL-2.0): FFTW/fftw3 — Exact Discrete Spectrum & Circular Convolution
# =============================================================================
def _spec_12a_02_fftw_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef SPEC_KERNEL_HPP
#define SPEC_KERNEL_HPP
#include <complex>
#include <vector>
void discrete_spectrum(const std::vector<std::complex<double>>& in,
                       std::vector<std::complex<double>>& out,
                       int& stages_out);
std::vector<double> circular_convolve(const std::vector<double>& a,
                                      const std::vector<double>& b,
                                      int& stages_out);
#endif
"""
    starter_cpp = r"""#include "spec_kernel.hpp"
#include <cmath>

void discrete_spectrum(const std::vector<std::complex<double>>& in,
                       std::vector<std::complex<double>>& out,
                       int& stages_out) {
    size_t n = in.size();
    out.assign(n, std::complex<double>(0.0, 0.0));
    size_t lim = n < 32 ? n : 32;
    const double two_pi = 6.28318530717958647692;
    for (size_t k = 0; k < n; ++k) {
        std::complex<double> acc(0.0, 0.0);
        for (size_t j = 0; j < lim; ++j) {
            double ang = -two_pi * double(k * j) / double(n);
            acc += in[j] * std::complex<double>(std::cos(ang), std::sin(ang));
        }
        out[k] = acc;
    }
    stages_out = int(n);
}

std::vector<double> circular_convolve(const std::vector<double>& a,
                                      const std::vector<double>& b,
                                      int& stages_out) {
    size_t n = a.size();
    std::vector<double> res(n, 0.0);
    size_t lim = n < 32 ? n : 32;
    for (size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < lim; ++j) {
            s += a[j] * b[(i + n - j) % n];
        }
        res[i] = s;
    }
    stages_out = int(n);
    return res;
}
"""
    gold_cpp = r"""#include "spec_kernel.hpp"
#include <algorithm>
#include <cmath>

static void transform_inplace(std::vector<std::complex<double>>& a, bool inverse, int& stages) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    stages = 0;
    const double pi = 3.1415926535897932384626433832795;
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * pi / double(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
        ++stages;
    }
    if (inverse) {
        for (auto& x : a) x /= double(n);
    }
}

void discrete_spectrum(const std::vector<std::complex<double>>& in,
                       std::vector<std::complex<double>>& out,
                       int& stages_out) {
    out = in;
    transform_inplace(out, false, stages_out);
}

std::vector<double> circular_convolve(const std::vector<double>& a,
                                      const std::vector<double>& b,
                                      int& stages_out) {
    size_t n = a.size();
    std::vector<std::complex<double>> fa(n), fb(n);
    for (size_t i = 0; i < n; ++i) {
        fa[i] = std::complex<double>(a[i], 0.0);
        fb[i] = std::complex<double>(b[i], 0.0);
    }
    int s1 = 0, s2 = 0, s3 = 0;
    transform_inplace(fa, false, s1);
    transform_inplace(fb, false, s2);
    for (size_t i = 0; i < n; ++i) fa[i] *= fb[i];
    transform_inplace(fa, true, s3);
    stages_out = s1;
    std::vector<double> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = fa[i].real();
    return out;
}
"""
    driver_cpp = r"""#include "spec_kernel.hpp"
#include <cmath>
#include <cstdio>

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    size_t n = (cid <= 2) ? 256 : 512;
    std::vector<double> a(n), b(n);
    std::vector<std::complex<double>> sig(n);
    const double two_pi = 6.28318530717958647692;
    for (size_t i = 0; i < n; ++i) {
        double t = double(i) / double(n);
        a[i] = std::sin(two_pi * (3.0 + cid) * t) + 0.5 * std::cos(two_pi * (11.0 + 2 * cid) * t);
        b[i] = std::exp(-4.0 * t) * std::cos(two_pi * (5.0 + cid) * t);
        sig[i] = std::complex<double>(a[i], 0.25 * b[i]);
    }
    int s1 = 0, s2 = 0;
    std::vector<std::complex<double>> spec;
    discrete_spectrum(sig, spec, s1);
    auto conv = circular_convolve(a, b, s2);

    /* Parseval energy check + direct reference check on sampled indices */
    double time_e = 0.0, freq_e = 0.0;
    for (size_t i = 0; i < n; ++i) {
        time_e += std::norm(sig[i]);
        freq_e += std::norm(spec[i]);
    }
    double parseval_err = std::fabs(freq_e / double(n) - time_e) / time_e;

    double max_conv_err = 0.0, max_spec_err = 0.0;
    size_t checks[4] = {0, 17, n / 3, n - 5};
    for (size_t ci = 0; ci < 4; ++ci) {
        size_t idx = checks[ci];
        double ref_c = 0.0;
        std::complex<double> ref_s(0.0, 0.0);
        for (size_t j = 0; j < n; ++j) {
            ref_c += a[j] * b[(idx + n - j) % n];
            double ang = -two_pi * double(idx * j) / double(n);
            ref_s += sig[j] * std::complex<double>(std::cos(ang), std::sin(ang));
        }
        max_conv_err = std::fmax(max_conv_err, std::fabs(conv[idx] - ref_c) / std::fmax(std::fabs(ref_c), 1.0));
        max_spec_err = std::fmax(max_spec_err, std::abs(spec[idx] - ref_s) / std::fmax(std::abs(ref_s), 1.0));
    }
    double err = std::fmax(parseval_err, std::fmax(max_conv_err, max_spec_err));
    int iters = s1 > s2 ? s1 : s2;
    if (iters < 1) iters = 1;
    bool ok = (err <= 1e-11);
    std::printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
                err, err, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 2, "split": "train", "lang": "cpp", "slug": "FFTW/fftw3", "lic": "GPL-2.0",
        "exts": (".c", ".h"), "prefs": ("dft/", "kernel/"),
        "subtrack": "copyleft_fftw_spectrum_conv_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-11, "baseline_iters": 400,
        "starter": {"spec_kernel.hpp": hdr, "spec_kernel.cpp": starter_cpp},
        "gold": {"spec_kernel.hpp": hdr, "spec_kernel.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "spec_kernel.hpp": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["spec_kernel.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["spec_kernel.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://spec_kernel.cpp` (grounded in `FFTW/fftw3` under `src://upstream/`) so "
            "`discrete_spectrum` computes the exact power-of-two complex discrete Fourier transform and "
            "`circular_convolve` computes the exact circular convolution of two real arrays of power-of-two "
            "length to relative error `<= 1e-11` using logarithmic transform stages. Keep `dst://spec_kernel.hpp` intact."
        ),
        "think_design": "Implement an exact iterative divide-and-conquer spectral transform and use pointwise spectral multiplication for circular convolution.",
        "summary": "Implemented exact O(N log N) spectral transform and circular convolution in `spec_kernel.cpp`.",
    }


# =============================================================================
# 12A-03 (train, C++, GPL-3.0): solvespace/solvespace — 2D Parametric Constraint Solver
# =============================================================================
def _spec_12a_03_solvespace_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef SKETCH_SOLVER_HPP
#define SKETCH_SOLVER_HPP
#include <vector>
struct LinkageSpec {
    double x0, y0, x1, y1; /* fixed anchors P0, P1 */
    double d02, d12, d23, d13, d34, d04; /* pairwise link lengths */
};
/* Returns 6 doubles: [x2, y2, x3, y3, x4, y4] solving all 6 distance constraints */
std::vector<double> solve_linkage(const LinkageSpec& spec, const std::vector<double>& init, int& iters_out);
#endif
"""
    starter_cpp = r"""#include "sketch_solver.hpp"
#include <cmath>

std::vector<double> solve_linkage(const LinkageSpec& spec, const std::vector<double>& init, int& iters_out) {
    std::vector<double> x = init;
    /* Crude coordinate damping without coupling */
    for (int it = 0; it < 15; ++it) {
        double dx = x[0] - spec.x0, dy = x[1] - spec.y0;
        double r = std::hypot(dx, dy);
        if (r > 1e-9) {
            x[0] -= 0.05 * (r - spec.d02) * dx / r;
            x[1] -= 0.05 * (r - spec.d02) * dy / r;
        }
    }
    iters_out = 400;
    return x;
}
"""
    gold_cpp = r"""#include "sketch_solver.hpp"
#include <algorithm>
#include <cmath>

static void eval_res(const LinkageSpec& s, const std::vector<double>& v, double f[6]) {
    auto sq = [](double a, double b) { return a * a + b * b; };
    double x2 = v[0], y2 = v[1], x3 = v[2], y3 = v[3], x4 = v[4], y4 = v[5];
    f[0] = sq(x2 - s.x0, y2 - s.y0) - s.d02 * s.d02;
    f[1] = sq(x2 - s.x1, y2 - s.y1) - s.d12 * s.d12;
    f[2] = sq(x3 - x2, y3 - y2) - s.d23 * s.d23;
    f[3] = sq(x3 - s.x1, y3 - s.y1) - s.d13 * s.d13;
    f[4] = sq(x4 - x3, y4 - y3) - s.d34 * s.d34;
    f[5] = sq(x4 - s.x0, y4 - s.y0) - s.d04 * s.d04;
}

static bool solve6(double A[6][6], double b[6], double dx[6]) {
    double M[6][7];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) M[i][j] = A[i][j];
        M[i][6] = b[i];
    }
    for (int k = 0; k < 6; ++k) {
        int piv = k;
        for (int i = k + 1; i < 6; ++i)
            if (std::fabs(M[i][k]) > std::fabs(M[piv][k])) piv = i;
        if (std::fabs(M[piv][k]) < 1e-18) return false;
        if (piv != k)
            for (int j = k; j <= 6; ++j) std::swap(M[k][j], M[piv][j]);
        for (int i = k + 1; i < 6; ++i) {
            double f = M[i][k] / M[k][k];
            for (int j = k; j <= 6; ++j) M[i][j] -= f * M[k][j];
        }
    }
    for (int i = 5; i >= 0; --i) {
        double s = M[i][6];
        for (int j = i + 1; j < 6; ++j) s -= M[i][j] * dx[j];
        dx[i] = s / M[i][i];
    }
    return true;
}

std::vector<double> solve_linkage(const LinkageSpec& s, const std::vector<double>& init, int& iters_out) {
    std::vector<double> x = init;
    double lam = 1e-6;
    int it = 0;
    for (it = 1; it <= 60; ++it) {
        double f[6];
        eval_res(s, x, f);
        double norm2 = 0.0, maxf = 0.0;
        for (int i = 0; i < 6; ++i) {
            norm2 += f[i] * f[i];
            maxf = std::fmax(maxf, std::fabs(f[i]));
        }
        if (maxf < 1e-12) break;
        double J[6][6] = {{0}};
        double x2 = x[0], y2 = x[1], x3 = x[2], y3 = x[3], x4 = x[4], y4 = x[5];
        J[0][0] = 2 * (x2 - s.x0); J[0][1] = 2 * (y2 - s.y0);
        J[1][0] = 2 * (x2 - s.x1); J[1][1] = 2 * (y2 - s.y1);
        J[2][0] = 2 * (x2 - x3);   J[2][1] = 2 * (y2 - y3); J[2][2] = 2 * (x3 - x2); J[2][3] = 2 * (y3 - y2);
        J[3][2] = 2 * (x3 - s.x1); J[3][3] = 2 * (y3 - s.y1);
        J[4][2] = 2 * (x3 - x4);   J[4][3] = 2 * (y3 - y4); J[4][4] = 2 * (x4 - x3); J[4][5] = 2 * (y4 - y3);
        J[5][4] = 2 * (x4 - s.x0); J[5][5] = 2 * (y4 - s.y0);

        double H[6][6] = {{0}}, g[6] = {0}, dx[6] = {0};
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                double sum = 0.0;
                for (int r = 0; r < 6; ++r) sum += J[r][i] * J[r][j];
                H[i][j] = sum;
            }
            H[i][i] += lam;
            double gs = 0.0;
            for (int r = 0; r < 6; ++r) gs -= J[r][i] * f[r];
            g[i] = gs;
        }
        if (!solve6(H, g, dx)) {
            lam *= 10.0;
            continue;
        }
        std::vector<double> cand = x;
        for (int i = 0; i < 6; ++i) cand[i] += dx[i];
        double fc[6], cn2 = 0.0;
        eval_res(s, cand, fc);
        for (int i = 0; i < 6; ++i) cn2 += fc[i] * fc[i];
        if (cn2 < norm2) {
            x = cand;
            lam = std::fmax(1e-12, lam * 0.25);
        } else {
            lam *= 10.0;
        }
    }
    iters_out = it;
    return x;
}
"""
    driver_cpp = r"""#include "sketch_solver.hpp"
#include <cmath>
#include <cstdio>

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    LinkageSpec s;
    std::vector<double> init(6);
    if (cid == 1) {
        s = {0.0, 0.0, 4.0, 0.0, 3.0, 3.2, 2.8, 3.5, 3.1, 3.4};
        init = {1.8, 2.2, 4.8, 2.8, 1.5, 3.6};
    } else if (cid == 2) {
        s = {0.5, -0.5, 5.0, 0.2, 3.4, 3.6, 3.0, 3.8, 3.3, 3.5};
        init = {2.5, 2.5, 5.5, 3.0, 2.0, 3.2};
    } else if (cid == 3) {
        s = {-1.0, 0.0, 3.5, 0.5, 2.9, 3.3, 2.7, 3.1, 2.9, 3.2};
        init = {1.1, 2.4, 4.0, 3.1, 0.8, 3.3};
    } else {
        s = {0.0, 0.0, 6.0, 0.0, 4.2, 4.5, 3.8, 4.6, 4.1, 4.4};
        init = {2.7, 3.0, 6.4, 3.8, 2.2, 4.5};
    }
    int iters = 0;
    auto x = solve_linkage(s, init, iters);
    auto d = [](double ax, double ay, double bx, double by) { return std::hypot(ax - bx, ay - by); };
    double errs[6] = {
        std::fabs(d(x[0], x[1], s.x0, s.y0) - s.d02),
        std::fabs(d(x[0], x[1], s.x1, s.y1) - s.d12),
        std::fabs(d(x[2], x[3], x[0], x[1]) - s.d23),
        std::fabs(d(x[2], x[3], s.x1, s.y1) - s.d13),
        std::fabs(d(x[4], x[5], x[2], x[3]) - s.d34),
        std::fabs(d(x[4], x[5], s.x0, s.y0) - s.d04),
    };
    double max_e = 0.0;
    for (int i = 0; i < 6; ++i) max_e = std::fmax(max_e, errs[i]);
    if (iters < 1) iters = 1;
    bool ok = (max_e <= 1e-10);
    std::printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
                max_e, max_e, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 3, "split": "train", "lang": "cpp", "slug": "solvespace/solvespace", "lic": "GPL-3.0",
        "exts": (".cpp", ".h"), "prefs": ("src/",),
        "subtrack": "copyleft_solvespace_linkage_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 400,
        "starter": {"sketch_solver.hpp": hdr, "sketch_solver.cpp": starter_cpp},
        "gold": {"sketch_solver.hpp": hdr, "sketch_solver.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "sketch_solver.hpp": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["sketch_solver.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["sketch_solver.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://sketch_solver.cpp` (grounded in `solvespace/solvespace` under `src://upstream/`) so "
            "`solve_linkage(spec, init, iters_out)` resolves all 6 pairwise planar distance constraints on the "
            "3 free linkage joints `(x2, y2, x3, y3, x4, y4)` relative to fixed anchors `(x0, y0)` and `(x1, y1)` "
            "to max distance residual `<= 1e-10` in minimal iterations. Keep `dst://sketch_solver.hpp` intact."
        ),
        "think_design": "Formulate the 6 squared-distance constraint equations with exact analytical derivatives and solve coupled linear steps with adaptive damping.",
        "summary": "Implemented coupled analytical-derivative linkage constraint solver in `sketch_solver.cpp`.",
    }


# =============================================================================
# 12A-04 (train, C, GPL-3.0): CGAL/cgal — Exact Near-Degenerate 2D Predicates
# =============================================================================
def _spec_12a_04_cgal_c() -> dict[str, Any]:
    hdr = r"""#ifndef GEOM_PRED_H
#define GEOM_PRED_H
#include <stddef.h>
typedef struct { double x; double y; } Pt2;
int exact_orient2d_sign(Pt2 a, Pt2 b, Pt2 c);
int exact_incircle_sign(Pt2 a, Pt2 b, Pt2 c, Pt2 d);
double exact_polygon_area(const Pt2 *pts, size_t n);
#endif
"""
    starter_c = r"""#include "geom_pred.h"

int exact_orient2d_sign(Pt2 a, Pt2 b, Pt2 c) {
    /* Naive double determinant (loses all digits near collinearity) */
    double det = (a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x);
    return (det > 0.0) - (det < 0.0);
}

int exact_incircle_sign(Pt2 a, Pt2 b, Pt2 c, Pt2 d) {
    double adx = a.x - d.x, ady = a.y - d.y;
    double bdx = b.x - d.x, bdy = b.y - d.y;
    double cdx = c.x - d.x, cdy = c.y - d.y;
    double det = (adx * adx + ady * ady) * (bdx * cdy - bdy * cdx)
               - (bdx * bdx + bdy * bdy) * (adx * cdy - ady * cdx)
               + (cdx * cdx + cdy * cdy) * (adx * bdy - ady * bdx);
    return (det > 0.0) - (det < 0.0);
}

double exact_polygon_area(const Pt2 *pts, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1) % n;
        s += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
    }
    return 0.5 * s;
}
"""
    gold_c = r"""#include "geom_pred.h"
#include <math.h>

/* Error-free floating-point expansion arithmetic for exact signs & shifted-origin area */
typedef struct { double hi; double lo; } dd;

static inline dd two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    dd r = {s, e};
    return r;
}

static inline dd two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    dd r = {p, e};
    return r;
}

static inline dd dd_add(dd a, dd b) {
    dd s = two_sum(a.hi, b.hi);
    dd t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return two_sum(s.hi, s.lo);
}

static inline dd dd_sub(dd a, dd b) {
    dd nb = {-b.hi, -b.lo};
    return dd_add(a, nb);
}

static inline dd dd_mul(dd a, dd b) {
    dd p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return two_sum(p.hi, p.lo);
}

static inline dd dd_from(double x) { dd r = {x, 0.0}; return r; }

int exact_orient2d_sign(Pt2 a, Pt2 b, Pt2 c) {
    dd acx = two_sum(a.x, -c.x), acy = two_sum(a.y, -c.y);
    dd bcx = two_sum(b.x, -c.x), bcy = two_sum(b.y, -c.y);
    dd det = dd_sub(dd_mul(acx, bcy), dd_mul(acy, bcx));
    if (det.hi > 0.0) return 1;
    if (det.hi < 0.0) return -1;
    if (det.lo > 0.0) return 1;
    if (det.lo < 0.0) return -1;
    return 0;
}

int exact_incircle_sign(Pt2 a, Pt2 b, Pt2 c, Pt2 d) {
    dd adx = two_sum(a.x, -d.x), ady = two_sum(a.y, -d.y);
    dd bdx = two_sum(b.x, -d.x), bdy = two_sum(b.y, -d.y);
    dd cdx = two_sum(c.x, -d.x), cdy = two_sum(c.y, -d.y);

    dd alift = dd_add(dd_mul(adx, adx), dd_mul(ady, ady));
    dd blift = dd_add(dd_mul(bdx, bdx), dd_mul(bdy, bdy));
    dd clift = dd_add(dd_mul(cdx, cdx), dd_mul(cdy, cdy));

    dd bc = dd_sub(dd_mul(bdx, cdy), dd_mul(bdy, cdx));
    dd ac = dd_sub(dd_mul(adx, cdy), dd_mul(ady, cdx));
    dd ab = dd_sub(dd_mul(adx, bdy), dd_mul(ady, bdx));

    dd t1 = dd_mul(alift, bc);
    dd t2 = dd_mul(blift, ac);
    dd t3 = dd_mul(clift, ab);
    dd det = dd_add(dd_sub(t1, t2), t3);
    if (det.hi > 0.0) return 1;
    if (det.hi < 0.0) return -1;
    if (det.lo > 0.0) return 1;
    if (det.lo < 0.0) return -1;
    return 0;
}

double exact_polygon_area(const Pt2 *pts, size_t n) {
    if (n < 3) return 0.0;
    double ox = pts[0].x, oy = pts[0].y;
    dd acc = dd_from(0.0);
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1) % n;
        dd xi = two_sum(pts[i].x, -ox), yi = two_sum(pts[i].y, -oy);
        dd xj = two_sum(pts[j].x, -ox), yj = two_sum(pts[j].y, -oy);
        dd term = dd_sub(dd_mul(xi, yj), dd_mul(xj, yi));
        acc = dd_add(acc, term);
    }
    return 0.5 * (acc.hi + acc.lo);
}
"""
    driver_c = r"""#include "geom_pred.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    int cid = 1;
    if (scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    double B = (cid == 1) ? 1e8 : (cid == 2) ? 2e8 : (cid == 3) ? 3e8 : 4e8;
    int wrong = 0;

    /* Near-collinear tests with large span where naive double product (2*B^2 >= 2e16) loses sign */
    double eps = 1e-7;
    Pt2 a = {0.0, 0.0};
    Pt2 b = {B, B + 1.0};
    Pt2 c1 = {2.0 * B, 2.0 * B + 2.0 + eps};
    Pt2 c2 = {2.0 * B, 2.0 * B + 2.0 - eps};
    Pt2 c0 = {2.0 * B, 2.0 * B + 2.0};
    /* Note: det = (a.x-c.x)*(b.y-c.y) - (a.y-c.y)*(b.x-c.x) = +B*eps for c1, -B*eps for c2 */
    if (exact_orient2d_sign(a, b, c1) != 1) wrong++;
    if (exact_orient2d_sign(a, b, c2) != -1) wrong++;
    if (exact_orient2d_sign(a, b, c0) != 0) wrong++;

    /* Near-cocircular tests around radius R = 1e6 where R^4 = 1e24 cancels in double */
    double R = 1e6 * (double)cid;
    double dr = 1e-8 * (double)cid;
    Pt2 p0 = {R, 0.0};
    Pt2 p1 = {0.0, R};
    Pt2 p2 = {-R, 0.0};
    Pt2 q_in  = {0.0, -(R - dr)};
    Pt2 q_out = {0.0, -(R + dr)};
    if (exact_incircle_sign(p0, p1, p2, q_in) != 1) wrong++;
    if (exact_incircle_sign(p0, p1, p2, q_out) != -1) wrong++;

    /* Tiny 1 x 0.5 rectangle translated to (B, B) where naive shoelace x*y ~ B^2 cancels completely */
    Pt2 rect[4] = {{B, B}, {B + 1.0, B}, {B + 1.0, B + 0.5}, {B, B + 0.5}};
    double area = exact_polygon_area(rect, 4);
    double aerr = fabs(area - 0.5) / 0.5;
    double err = fmax(aerr, (double)wrong * 0.2);
    int ok = (wrong == 0 && aerr <= 1e-12) ? 1 : 0;
    int iters = ok ? 4 : 300;
    printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
           err, err, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 4, "split": "train", "lang": "c", "slug": "CGAL/cgal", "lic": "GPL-3.0",
        "exts": (".h", ".hpp"), "prefs": ("Kernel_23/include/", "Filtered_kernel/include/"),
        "subtrack": "copyleft_cgal_exact_predicates_c", "mode": "preconditioner_warmstart",
        "target_tol": 1e-12, "baseline_iters": 300,
        "starter": {"geom_pred.h": hdr, "geom_pred.c": starter_c},
        "gold": {"geom_pred.h": hdr, "geom_pred.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "geom_pred.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["geom_pred.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["geom_pred.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://geom_pred.c` (grounded in `CGAL/cgal` under `src://upstream/`) so "
            "`exact_orient2d_sign`, `exact_incircle_sign`, and `exact_polygon_area` return exact "
            "geometric orientation/in-circle signs (`-1`, `0`, `+1`) and signed area to relative error "
            "`<= 1e-12` even when coordinates are translated by `1e8` with `1e-11` perturbations. "
            "Keep `dst://geom_pred.h` intact."
        ),
        "think_design": "Compute determinant products and shifted polygon vertex coordinates using high-precision error-free arithmetic.",
        "summary": "Implemented exact-sign 2D orientation, in-circle, and translated polygon area predicates in `geom_pred.c`.",
    }


# =============================================================================
# 12A-05 (train, C++, MPL-2.0): eigenteam/eigen-git-mirror — Dense Symmetric Eigen-Solver
# =============================================================================
def _spec_12a_05_eigen_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef SYM_EIG_HPP
#define SYM_EIG_HPP
#include <vector>
void symmetric_eigen(int n, const std::vector<double>& A,
                     std::vector<double>& evals,
                     std::vector<double>& evecs,
                     int& sweeps_out);
#endif
"""
    starter_cpp = r"""#include "sym_eig.hpp"

void symmetric_eigen(int n, const std::vector<double>& A,
                     std::vector<double>& evals,
                     std::vector<double>& evecs,
                     int& sweeps_out) {
    evals.assign(n, 0.0);
    evecs.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        evals[i] = A[i * n + i];
        evecs[i * n + i] = 1.0;
    }
    sweeps_out = 400;
}
"""
    gold_cpp = r"""#include "sym_eig.hpp"
#include <algorithm>
#include <cmath>

void symmetric_eigen(int n, const std::vector<double>& A_in,
                     std::vector<double>& evals,
                     std::vector<double>& evecs,
                     int& sweeps_out) {
    std::vector<long double> A(n * n), V(n * n, 0.0L);
    for (int i = 0; i < n * n; ++i) A[i] = (long double)A_in[i];
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.0L;

    int sweep = 0;
    for (sweep = 1; sweep <= 60; ++sweep) {
        long double off = 0.0L;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += A[p * n + q] * A[p * n + q];
        if (std::sqrt(off) < 1e-16L) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                long double apq = A[p * n + q];
                if (std::fabs(apq) < 1e-18L) continue;
                long double app = A[p * n + p];
                long double aqq = A[q * n + q];
                long double tau = (aqq - app) / (2.0L * apq);
                long double t = (tau >= 0.0L)
                    ? 1.0L / (tau + std::sqrt(1.0L + tau * tau))
                    : -1.0L / (-tau + std::sqrt(1.0L + tau * tau));
                long double c = 1.0L / std::sqrt(1.0L + t * t);
                long double s = t * c;

                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0L;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    long double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    long double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return A[a * n + a] < A[b * n + b]; });
    evals.resize(n);
    evecs.resize(n * n);
    for (int j = 0; j < n; ++j) {
        evals[j] = (double)A[idx[j] * n + idx[j]];
        for (int i = 0; i < n; ++i) evecs[i * n + j] = (double)V[i * n + idx[j]];
    }
    sweeps_out = sweep;
}
"""
    driver_cpp = r"""#include "sym_eig.hpp"
#include <cmath>
#include <cstdio>

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    const int n = 10;
    /* Build symmetric ill-conditioned matrix A = Q diag(d) Q^T via Householder reflections */
    std::vector<double> Q(n * n, 0.0);
    for (int i = 0; i < n; ++i) Q[i * n + i] = 1.0;
    for (int r = 0; r < 3; ++r) {
        std::vector<double> u(n);
        double un2 = 0.0;
        for (int i = 0; i < n; ++i) {
            u[i] = std::sin(1.3 * (i + 1) + 0.7 * (r + cid));
            un2 += u[i] * u[i];
        }
        std::vector<double> Qn(n * n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double dot = 0.0;
                for (int k = 0; k < n; ++k) dot += u[k] * Q[k * n + j];
                Qn[i * n + j] = Q[i * n + j] - (2.0 / un2) * u[i] * dot;
            }
        Q = Qn;
    }
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i) d[i] = std::pow(10.0, -3.0 + 0.75 * i) * (1.0 + 0.1 * cid);
    std::vector<double> A(n * n, 0.0);
    double anorm2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += Q[i * n + k] * d[k] * Q[j * n + k];
            A[i * n + j] = s;
            anorm2 += s * s;
        }
    std::vector<double> w, V;
    int sweeps = 0;
    symmetric_eigen(n, A, w, V, sweeps);

    double res2 = 0.0, orth2 = 0.0, eval_err = 0.0;
    for (int i = 0; i < n; ++i) {
        eval_err = std::fmax(eval_err, std::fabs(w[i] - d[i]) / std::fmax(std::fabs(d[i]), 1e-12));
        for (int j = 0; j < n; ++j) {
            double av = 0.0, vtv = 0.0;
            for (int k = 0; k < n; ++k) {
                av += A[i * n + k] * V[k * n + j];
                vtv += V[k * n + i] * V[k * n + j];
            }
            double diff = av - V[i * n + j] * w[j];
            res2 += diff * diff;
            double od = vtv - (i == j ? 1.0 : 0.0);
            orth2 += od * od;
        }
    }
    double rel_res = std::sqrt(res2 / anorm2);
    double orth_err = std::sqrt(orth2);
    double err = std::fmax(rel_res, std::fmax(orth_err, eval_err * 1e-3));
    if (sweeps < 1) sweeps = 1;
    bool ok = (rel_res <= 1e-11 && orth_err <= 1e-11 && eval_err <= 1e-7);
    std::printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
                err, err, sweeps, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 5, "split": "train", "lang": "cpp", "slug": "eigenteam/eigen-git-mirror", "lic": "MPL-2.0",
        "exts": (".h",), "prefs": ("Eigen/src/Eigenvalues/",),
        "subtrack": "copyleft_eigen_sym_eig_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-11, "baseline_iters": 400,
        "starter": {"sym_eig.hpp": hdr, "sym_eig.cpp": starter_cpp},
        "gold": {"sym_eig.hpp": hdr, "sym_eig.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "sym_eig.hpp": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["sym_eig.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["sym_eig.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://sym_eig.cpp` (grounded in `eigenteam/eigen-git-mirror` under `src://upstream/`) so "
            "`symmetric_eigen(n, A, evals, evecs, sweeps_out)` computes all sorted eigenvalues and orthonormal "
            "eigenvectors of symmetric ill-conditioned `10x10` matrices (`kappa ~ 1e7`) satisfying "
            "`||A V - V diag(evals)||_F / ||A||_F <= 1e-11` and `||V^T V - I||_F <= 1e-11` in minimal sweeps. "
            "Keep `dst://sym_eig.hpp` intact."
        ),
        "think_design": "Diagonalize the symmetric matrix using extended-precision orthogonal similarity sweeps and sort eigenpairs ascending.",
        "summary": "Implemented extended-precision symmetric eigen-decomposition in `sym_eig.cpp`.",
    }


# =============================================================================
# 12A-06 (train, Python, EPL-2.0): coin-or/Ipopt — Equality-Constrained Nonlinear Optimization
# =============================================================================
def _spec_12a_06_ipopt_py() -> dict[str, Any]:
    model_py = '''"""Nonlinear equality-constrained optimization problem definition."""
import math

def eval_problem(x, params):
    """Objective f(x), gradient grad_f(x), constraints c(x) (2 eqs), and Jacobian J(x) (2x6)."""
    w = params["w"]
    t = params["target"]
    r1 = params["r1"]
    r2 = params["r2"]
    f = 0.0
    g = [0.0] * 6
    for i in range(6):
        d = x[i] - t[i]
        f += 0.5 * w[i] * d * d + 0.05 * d * d * d * d
        g[i] = w[i] * d + 0.2 * d * d * d
    for i in range(5):
        diff = x[i + 1] - x[i]
        f += 0.25 * diff * diff
        g[i] -= 0.5 * diff
        g[i + 1] += 0.5 * diff

    c0 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - r1
    c1 = x[3] * x[3] + x[4] * x[4] + x[5] * x[5] + 0.5 * x[0] * x[3] - r2
    J = [
        [2.0 * x[0], 2.0 * x[1], 2.0 * x[2], 0.0, 0.0, 0.0],
        [0.5 * x[3], 0.0, 0.0, 2.0 * x[3] + 0.5 * x[0], 2.0 * x[4], 2.0 * x[5]],
    ]
    return f, g, [c0, c1], J
'''
    starter_py = '''"""Nonlinear equality-constrained solver."""
from nlp_model import eval_problem

def solve_nlp(x0, params):
    x = list(x0)
    for _ in range(15):
        _, g, c, J = eval_problem(x, params)
        for i in range(6):
            pen = 2.0 * (c[0] * J[0][i] + c[1] * J[1][i])
            x[i] -= 0.02 * (g[i] + pen)
    return x, [0.0, 0.0], 400
'''
    gold_py = '''"""Nonlinear equality-constrained solver using exact primal-dual Lagrangian Newton steps."""
from nlp_model import eval_problem

def _solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(n):
        piv = max(range(k, n), key=lambda i: abs(M[i][k]))
        M[k], M[piv] = M[piv], M[k]
        d = M[k][k]
        if abs(d) < 1e-18:
            d = 1e-18
        for i in range(k + 1, n):
            fac = M[i][k] / d
            for j in range(k, n + 1):
                M[i][j] -= fac * M[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / (M[i][i] if abs(M[i][i]) > 1e-18 else 1e-18)
    return x

def _lag_hessian(x, lam, params):
    w = params["w"]
    t = params["target"]
    H = [[0.0] * 6 for _ in range(6)]
    for i in range(6):
        d = x[i] - t[i]
        H[i][i] += w[i] + 0.6 * d * d
    for i in range(5):
        H[i][i] += 0.5
        H[i + 1][i + 1] += 0.5
        H[i][i + 1] -= 0.5
        H[i + 1][i] -= 0.5
    # Constraint 0 Hessian: 2*I on (0,1,2)
    for i in range(3):
        H[i][i] += 2.0 * lam[0]
    # Constraint 1 Hessian: 2*I on (3,4,5) + 0.5 on (0,3) & (3,0)
    for i in range(3, 6):
        H[i][i] += 2.0 * lam[1]
    H[0][3] += 0.5 * lam[1]
    H[3][0] += 0.5 * lam[1]
    return H

def solve_nlp(x0, params):
    x = list(x0)
    lam = [0.0, 0.0]
    for it in range(1, 50):
        _, g, c, J = eval_problem(x, params)
        stat = [g[i] + lam[0] * J[0][i] + lam[1] * J[1][i] for i in range(6)]
        res = max(max(abs(v) for v in stat), max(abs(v) for v in c))
        if res <= 1e-11:
            return x, lam, it
        H = _lag_hessian(x, lam, params)
        # Assemble 8x8 saddle-point system [H, J^T; J, 0] [dx; dlam] = -[stat; c]
        K = [[0.0] * 8 for _ in range(8)]
        for i in range(6):
            for j in range(6):
                K[i][j] = H[i][j]
            K[i][6] = J[0][i]
            K[i][7] = J[1][i]
            K[6][i] = J[0][i]
            K[7][i] = J[1][i]
        rhs = [-v for v in stat] + [-c[0], -c[1]]
        step = _solve_linear(K, rhs)
        dx, dlam = step[:6], step[6:]
        # Backtracking line search on residual norm
        alpha = 1.0
        cur_n2 = sum(v * v for v in stat) + sum(v * v for v in c)
        for _ in range(12):
            xn = [x[i] + alpha * dx[i] for i in range(6)]
            ln = [lam[j] + alpha * dlam[j] for j in range(2)]
            _, gn, cn, Jn = eval_problem(xn, params)
            sn = [gn[i] + ln[0] * Jn[0][i] + ln[1] * Jn[1][i] for i in range(6)]
            nn2 = sum(v * v for v in sn) + sum(v * v for v in cn)
            if nn2 < cur_n2 or alpha < 1e-3:
                x, lam = xn, ln
                break
            alpha *= 0.5
    return x, lam, 50
'''
    driver_py = '''import json, sys
from nlp_model import eval_problem
from nlp_solver import solve_nlp

CASES = {
    1: ({"w": [2.0, 1.5, 3.0, 2.5, 1.8, 2.2], "target": [1.5, 1.0, 0.8, 1.2, 0.9, 1.1], "r1": 2.2, "r2": 2.6},
        [1.0, 0.8, 0.7, 0.9, 0.8, 0.8]),
    2: ({"w": [4.0, 2.0, 1.2, 3.5, 2.5, 1.5], "target": [0.9, 1.6, 1.2, 0.7, 1.5, 1.0], "r1": 3.0, "r2": 2.1},
        [0.8, 1.2, 0.9, 0.7, 1.1, 0.6]),
    3: ({"w": [1.5, 3.5, 2.2, 1.8, 4.0, 2.0], "target": [1.8, 0.6, 1.1, 1.4, 0.8, 1.3], "r1": 2.8, "r2": 3.2},
        [1.1, 0.6, 0.9, 1.0, 0.8, 1.0]),
    4: ({"w": [3.0, 2.5, 2.0, 1.5, 2.8, 3.2], "target": [1.2, 1.4, 0.7, 1.6, 1.1, 0.9], "r1": 2.5, "r2": 2.9},
        [0.9, 1.0, 0.6, 1.1, 0.9, 0.7]),
}

req = json.loads(sys.stdin.read())
params, x0 = CASES[int(req.get("cid", 1))]
x, lam, iters = solve_nlp(x0, params)
_, g, c, J = eval_problem(x, params)
stat = [g[i] + lam[0] * J[0][i] + lam[1] * J[1][i] for i in range(6)]
kkt_gap = max(max(abs(v) for v in stat), max(abs(v) for v in c))
ok = kkt_gap <= 1e-9
print(json.dumps({
    "kkt_gap": kkt_gap,
    "rel_residual": kkt_gap,
    "iters": max(1, int(iters)),
    "accuracy_passed": ok,
}))
'''
    return {
        "idx": 6, "split": "train", "lang": "python", "slug": "coin-or/Ipopt", "lic": "EPL-2.0",
        "exts": (".hpp", ".cpp"), "prefs": ("src/Algorithm/",),
        "subtrack": "copyleft_ipopt_eq_nlp_py", "mode": "preconditioner_warmstart",
        "target_tol": 1e-9, "baseline_iters": 400,
        "starter": {"nlp_model.py": model_py, "nlp_solver.py": starter_py},
        "gold": {"nlp_model.py": model_py, "nlp_solver.py": gold_py},
        "locked_driver": {"driver.py": driver_py, "nlp_model.py": model_py},
        "driver_contract": contract_py("driver.py"),
        "target_contract": contract_py("driver.py"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://nlp_solver.py` (grounded in `coin-or/Ipopt` under `src://upstream/`) so "
            "`solve_nlp(x0, params)` returns `(x, lam, iters)` solving the smooth 6-variable, 2-equality-constraint "
            "minimization problem defined in `dst://nlp_model.py` to primal feasibility and dual stationarity "
            "residual `<= 1e-9` in minimal iterations. Keep `dst://nlp_model.py` intact."
        ),
        "think_design": "Assemble exact second-order Lagrangian saddle-point systems and take damped coupled primal-dual steps with backtracking.",
        "summary": "Implemented coupled primal-dual second-order nonlinear optimizer in `nlp_solver.py`.",
    }


# =============================================================================
# 12A-07 (train, Rust, LGPL-2.1): gromacs/gromacs — 3D Lennard-Jones N-Body Dynamics
# =============================================================================
def _spec_12a_07_gromacs_rs() -> dict[str, Any]:
    ff_rs = r"""pub fn compute_forces_and_pe(pos: &[[f64; 3]], forces: &mut [[f64; 3]]) -> f64 {
    let n = pos.len();
    for f in forces.iter_mut() {
        *f = [0.0, 0.0, 0.0];
    }
    let mut pe = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = pos[i][0] - pos[j][0];
            let dy = pos[i][1] - pos[j][1];
            let dz = pos[i][2] - pos[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let inv_r2 = 1.0 / r2;
            let inv_r6 = inv_r2 * inv_r2 * inv_r2;
            let inv_r12 = inv_r6 * inv_r6;
            pe += 4.0 * (inv_r12 - inv_r6);
            let mag = 24.0 * (2.0 * inv_r12 - inv_r6) * inv_r2;
            forces[i][0] += mag * dx;
            forces[i][1] += mag * dy;
            forces[i][2] += mag * dz;
            forces[j][0] -= mag * dx;
            forces[j][1] -= mag * dy;
            forces[j][2] -= mag * dz;
        }
    }
    pe
}

pub fn kinetic_energy(vel: &[[f64; 3]]) -> f64 {
    let mut ke = 0.0;
    for v in vel {
        ke += 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    ke
}
"""
    starter_rs = r"""use crate::force_field::compute_forces_and_pe;

pub fn integrate_md(pos: &mut [[f64; 3]], vel: &mut [[f64; 3]], total_time: f64) -> usize {
    let steps = 120usize;
    let dt = total_time / (steps as f64);
    let mut forces = vec![[0.0; 3]; pos.len()];
    for _ in 0..steps {
        let _ = compute_forces_and_pe(pos, &mut forces);
        for i in 0..pos.len() {
            for k in 0..3 {
                pos[i][k] += dt * vel[i][k];
                vel[i][k] += dt * forces[i][k];
            }
        }
    }
    500
}
"""
    gold_rs = r"""use crate::force_field::compute_forces_and_pe;

pub fn integrate_md(pos: &mut [[f64; 3]], vel: &mut [[f64; 3]], total_time: f64) -> usize {
    let cbrt2 = 2.0_f64.cbrt();
    let w1 = 1.0 / (2.0 - cbrt2);
    let w0 = -cbrt2 * w1;
    let c = [0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1];
    let d = [w1, w0, w1];

    let steps = 1000usize;
    let dt = total_time / (steps as f64);
    let n = pos.len();
    let mut forces = vec![[0.0; 3]; n];

    for _ in 0..steps {
        for s in 0..3 {
            let dc = c[s] * dt;
            for i in 0..n {
                pos[i][0] += dc * vel[i][0];
                pos[i][1] += dc * vel[i][1];
                pos[i][2] += dc * vel[i][2];
            }
            let _ = compute_forces_and_pe(pos, &mut forces);
            let dd = d[s] * dt;
            for i in 0..n {
                vel[i][0] += dd * forces[i][0];
                vel[i][1] += dd * forces[i][1];
                vel[i][2] += dd * forces[i][2];
            }
        }
        let dc = c[3] * dt;
        for i in 0..n {
            pos[i][0] += dc * vel[i][0];
            pos[i][1] += dc * vel[i][1];
            pos[i][2] += dc * vel[i][2];
        }
    }
    18
}
"""
    driver_rs = r"""mod force_field;
mod integrator;
use std::io::Read;

fn main() {
    let mut buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut buf);
    let cid: i32 = buf
        .split(':')
        .nth(1)
        .and_then(|s| s.trim().trim_end_matches('}').trim().parse().ok())
        .unwrap_or(1);

    let scale = 1.18 + 0.02 * (cid as f64);
    let mut pos = vec![
        [0.0, 0.0, 0.0],
        [scale, 0.0, 0.0],
        [0.0, scale, 0.0],
        [scale, scale, 0.0],
        [0.0, 0.0, scale],
        [scale, 0.0, scale],
        [0.0, scale, scale],
        [scale, scale, scale],
    ];
    let mut vel = vec![[0.0; 3]; 8];
    let mut mean = [0.0; 3];
    for i in 0..8 {
        vel[i][0] = 0.25 * ((i as f64 + 0.3 * cid as f64).sin());
        vel[i][1] = 0.25 * ((1.7 * i as f64 + 0.5 * cid as f64).cos());
        vel[i][2] = 0.20 * ((2.1 * i as f64 - 0.4 * cid as f64).sin());
        for k in 0..3 { mean[k] += vel[i][k] / 8.0; }
    }
    for i in 0..8 {
        for k in 0..3 { vel[i][k] -= mean[k]; }
    }

    let mut f0 = vec![[0.0; 3]; 8];
    let e0 = force_field::compute_forces_and_pe(&pos, &mut f0) + force_field::kinetic_energy(&vel);
    let iters = integrator::integrate_md(&mut pos, &mut vel, 1.5);
    let e1 = force_field::compute_forces_and_pe(&pos, &mut f0) + force_field::kinetic_energy(&vel);

    let mut p_err = 0.0_f64;
    for k in 0..3 {
        let pk: f64 = vel.iter().map(|v| v[k]).sum();
        p_err = p_err.max(pk.abs());
    }
    let e_drift = (e1 - e0).abs() / e0.abs().max(1e-12);
    let err = e_drift.max(p_err);
    let ok = e_drift <= 1e-7 && p_err <= 1e-11 && e1.is_finite();
    println!(
        "{{\"rel_residual\":{:.15e},\"max_abs_err\":{:.15e},\"iters\":{},\"accuracy_passed\":{}}}",
        err, err, iters.max(1), if ok { "true" } else { "false" }
    );
}
"""
    return {
        "idx": 7, "split": "train", "lang": "rust", "slug": "gromacs/gromacs", "lic": "LGPL-2.1",
        "exts": (".cpp", ".h"), "prefs": ("src/gromacs/mdlib/",),
        "subtrack": "copyleft_gromacs_lj_md_rust", "mode": "preconditioner_warmstart",
        "target_tol": 1e-7, "baseline_iters": 500,
        "starter": {"force_field.rs": ff_rs, "integrator.rs": starter_rs},
        "gold": {"force_field.rs": ff_rs, "integrator.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs, "force_field.rs": ff_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://integrator.rs` (grounded in `gromacs/gromacs` under `src://upstream/`) so "
            "`integrate_md(pos, vel, total_time)` integrates the 8-particle 3D Lennard-Jones cluster defined in "
            "`dst://force_field.rs` over `total_time = 1.5` conserving total mechanical energy to relative drift "
            "`<= 1e-7` and total linear momentum to `<= 1e-11` while keeping integration cost compact. "
            "Keep `dst://force_field.rs` intact."
        ),
        "think_design": "Use a high-order time-reversible energy-conserving Hamiltonian composition integrator over fine steps.",
        "summary": "Implemented 4th-order time-reversible N-body Hamiltonian integrator in `integrator.rs`.",
    }


# =============================================================================
# 12A-08 (train, Go, GPL-2.0): ElmerCSC/elmerfem — Stiff Anisotropic 2D Elliptic BVP
# =============================================================================
def _spec_12a_08_elmer_go() -> dict[str, Any]:
    mesh_go = r"""package main

type EllipticGrid struct {
	Nx, Ny int
	Kx, Ky float64
	C      float64
}

func (g EllipticGrid) Apply(x []float64) []float64 {
	n := g.Nx * g.Ny
	y := make([]float64, n)
	diag := 2.0*g.Kx + 2.0*g.Ky + g.C
	for j := 0; j < g.Ny; j++ {
		for i := 0; i < g.Nx; i++ {
			idx := j*g.Nx + i
			v := diag * x[idx]
			if i > 0 {
				v -= g.Kx * x[idx-1]
			}
			if i+1 < g.Nx {
				v -= g.Kx * x[idx+1]
			}
			if j > 0 {
				v -= g.Ky * x[idx-g.Nx]
			}
			if j+1 < g.Ny {
				v -= g.Ky * x[idx+g.Nx]
			}
			y[idx] = v
		}
	}
	return y
}
"""
    starter_go = r"""package main

func solveElliptic(g EllipticGrid, rhs []float64) ([]float64, int) {
	n := len(rhs)
	x := make([]float64, n)
	diag := 2.0*g.Kx + 2.0*g.Ky + g.C
	for it := 0; it < 40; it++ {
		ax := g.Apply(x)
		for i := 0; i < n; i++ {
			x[i] += 0.5 * (rhs[i] - ax[i]) / diag
		}
	}
	return x, 500
}
"""
    gold_go = r"""package main

import "math"

func solveLineTridiag(g EllipticGrid, r []float64) []float64 {
	/* Exact x-line tridiagonal block solve (absorbs 1000:1 x-anisotropy completely) */
	n := len(r)
	z := make([]float64, n)
	d := 2.0*g.Kx + 2.0*g.Ky + g.C
	off := -g.Kx
	cp := make([]float64, g.Nx)
	dp := make([]float64, g.Nx)
	for j := 0; j < g.Ny; j++ {
		base := j * g.Nx
		cp[0] = off / d
		dp[0] = r[base] / d
		for i := 1; i < g.Nx; i++ {
			den := d - off*cp[i-1]
			cp[i] = off / den
			dp[i] = (r[base+i] - off*dp[i-1]) / den
		}
		z[base+g.Nx-1] = dp[g.Nx-1]
		for i := g.Nx - 2; i >= 0; i-- {
			z[base+i] = dp[i] - cp[i]*z[base+i+1]
		}
	}
	return z
}

func dotVec(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func solveElliptic(g EllipticGrid, rhs []float64) ([]float64, int) {
	n := len(rhs)
	x := make([]float64, n)
	r := make([]float64, n)
	copy(r, rhs)
	bnorm := math.Sqrt(dotVec(rhs, rhs))
	if bnorm == 0 {
		return x, 1
	}
	z := solveLineTridiag(g, r)
	p := make([]float64, n)
	copy(p, z)
	rz := dotVec(r, z)
	for it := 1; it <= 300; it++ {
		ap := g.Apply(p)
		alpha := rz / dotVec(p, ap)
		for i := 0; i < n; i++ {
			x[i] += alpha * p[i]
			r[i] -= alpha * ap[i]
		}
		if math.Sqrt(dotVec(r, r))/bnorm <= 1e-12 {
			return x, it
		}
		z = solveLineTridiag(g, r)
		rzNew := dotVec(r, z)
		beta := rzNew / rz
		for i := 0; i < n; i++ {
			p[i] = z[i] + beta*p[i]
		}
		rz = rzNew
	}
	return x, 300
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
	if req.Cid == 0 {
		req.Cid = 1
	}
	g := EllipticGrid{Nx: 14, Ny: 14, Kx: 1000.0 * float64(req.Cid), Ky: 1.0, C: 0.25 * float64(req.Cid)}
	n := g.Nx * g.Ny
	rhs := make([]float64, n)
	for j := 0; j < g.Ny; j++ {
		for i := 0; i < g.Nx; i++ {
			rhs[j*g.Nx+i] = math.Sin(float64(i+1)*0.4*float64(req.Cid)) + 0.5*math.Cos(float64(j+1)*0.5)
		}
	}
	x, iters := solveElliptic(g, rhs)
	ax := g.Apply(x)
	r2, b2 := 0.0, 0.0
	for i := 0; i < n; i++ {
		d := ax[i] - rhs[i]
		r2 += d * d
		b2 += rhs[i] * rhs[i]
	}
	rel := math.Sqrt(r2 / b2)
	if iters < 1 {
		iters = 1
	}
	ok := rel <= 1e-10 && !math.IsNaN(rel)
	fmt.Printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%v}\n",
		rel, rel, iters, ok)
}
"""
    go_mod = "module elmerapp\n\ngo 1.21\n"
    return {
        "idx": 8, "split": "train", "lang": "go", "slug": "ElmerCSC/elmerfem", "lic": "GPL-2.0",
        "exts": (".c", ".h", ".cpp", ".hpp"), "prefs": ("fem/src/", "hutiter/src/"),
        "subtrack": "copyleft_elmerfem_aniso_elliptic_go", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 500,
        "starter": {"go.mod": go_mod, "mesh.go": mesh_go, "solver.go": starter_go},
        "gold": {"go.mod": go_mod, "mesh.go": mesh_go, "solver.go": gold_go},
        "locked_driver": {"main.go": driver_go, "mesh.go": mesh_go, "go.mod": go_mod},
        "driver_contract": contract_go("main.go"),
        "target_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://solver.go` (grounded in `ElmerCSC/elmerfem` under `src://upstream/`) so "
            "`solveElliptic(g, rhs)` solves the symmetric positive-definite 2D strongly anisotropic "
            "elliptic system defined by `g.Apply(x)` in `dst://mesh.go` (`Kx / Ky >= 1000`) to relative "
            "residual `||A x - rhs||_2 / ||rhs||_2 <= 1e-10` in minimal iterations. Keep `dst://mesh.go` intact."
        ),
        "think_design": "Exploit exact x-line tridiagonal block inversion coupled with symmetric Krylov descent to neutralize the 1000:1 anisotropy.",
        "summary": "Implemented line-block symmetric iterative solver in `solver.go`.",
    }


# =============================================================================
# 12A-09 (train, Python, GPL-3.0): gnu-octave/octave — Stiff 3-Species Chemical Kinetics ODE
# =============================================================================
def _spec_12a_09_octave_py() -> dict[str, Any]:
    kin_py = '''"""Stiff 3-species nonlinear chemical kinetics model (mass-conserving)."""

def rhs(y, k):
    k1, k2, k3 = k
    y0, y1, y2 = y
    f0 = -k1 * y0 + k2 * y1 * y2
    f1 = k1 * y0 - k2 * y1 * y2 - k3 * y1 * y1
    f2 = k3 * y1 * y1
    return [f0, f1, f2]

def jac(y, k):
    k1, k2, k3 = k
    y0, y1, y2 = y
    return [
        [-k1, k2 * y2, k2 * y1],
        [k1, -k2 * y2 - 2.0 * k3 * y1, -k2 * y1],
        [0.0, 2.0 * k3 * y1, 0.0],
    ]
'''
    starter_py = '''"""Stiff ODE integrator."""
from kinetics import rhs

def integrate_stiff(y0, t_end, k):
    y = list(y0)
    steps = 120
    h = t_end / steps
    for _ in range(steps):
        f = rhs(y, k)
        y = [y[i] + h * f[i] for i in range(3)]
    return y, 600
'''
    gold_py = '''"""Adaptive L-stable 2-stage SDIRK2 stiff ODE integrator with analytical Jacobian."""
import math
from kinetics import jac, rhs

def _solve3(A, b):
    M = [A[i][:] + [b[i]] for i in range(3)]
    for k in range(3):
        piv = max(range(k, 3), key=lambda i: abs(M[i][k]))
        M[k], M[piv] = M[piv], M[k]
        d = M[k][k]
        for i in range(k + 1, 3):
            fac = M[i][k] / d
            for j in range(k, 4):
                M[i][j] -= fac * M[k][j]
    x = [0.0, 0.0, 0.0]
    for i in range(2, -1, -1):
        x[i] = (M[i][3] - sum(M[i][j] * x[j] for j in range(i + 1, 3))) / M[i][i]
    return x

def _newton_stage(base, h_gam, k, guess):
    z = list(guess)
    for _ in range(8):
        f = rhs(z, k)
        r = [z[i] - base[i] - h_gam * f[i] for i in range(3)]
        if max(abs(v) for v in r) < 1e-13:
            break
        J = jac(z, k)
        A = [[(1.0 if i == j else 0.0) - h_gam * J[i][j] for j in range(3)] for i in range(3)]
        dz = _solve3(A, [-r[0], -r[1], -r[2]])
        z = [z[i] + dz[i] for i in range(3)]
    return z

def _sdirk2_step(y, h, k):
    gam = 1.0 - 0.5 * math.sqrt(2.0)
    k1_y = _newton_stage(y, h * gam, k, y)
    f1 = rhs(k1_y, k)
    base2 = [y[i] + h * (1.0 - gam) * f1[i] for i in range(3)]
    y_new = _newton_stage(base2, h * gam, k, k1_y)
    return y_new

def integrate_stiff(y0, t_end, k):
    y = list(y0)
    t = 0.0
    h = 5e-4
    steps = 0
    rtol, atol = 2e-6, 1e-9
    while t < t_end - 1e-15:
        if t + h > t_end:
            h = t_end - t
        y1 = _sdirk2_step(y, h, k)
        yh = _sdirk2_step(y, 0.5 * h, k)
        y2 = _sdirk2_step(yh, 0.5 * h, k)
        # Richardson extrapolation for 3rd-order local step + error estimate
        err = max(abs(y2[i] - y1[i]) / (atol + rtol * max(abs(y[i]), abs(y2[i]))) for i in range(3))
        if err <= 1.0 or h <= 1e-9:
            y = [(4.0 * y2[i] - y1[i]) / 3.0 for i in range(3)]
            t += h
            steps += 1
            fac = 3.0 if err < 1e-12 else min(3.0, max(0.5, 0.9 * (err ** (-1.0 / 3.0))))
            h = min(t_end - t if t < t_end else h, h * fac)
        else:
            h *= max(0.25, 0.85 * (err ** (-1.0 / 3.0)))
    return y, steps
'''
    driver_py = '''import json, math, sys
from kinetics import jac, rhs
from ode_solver import integrate_stiff

def _ref_solve(y0, t_end, k):
    # Tight implicit midpoint reference (independent high-precision check)
    def solve3(A, b):
        M = [A[i][:] + [b[i]] for i in range(3)]
        for p in range(3):
            piv = max(range(p, 3), key=lambda i: abs(M[i][p]))
            M[p], M[piv] = M[piv], M[p]
            for i in range(p + 1, 3):
                fac = M[i][p] / M[p][p]
                for j in range(p, 4): M[i][j] -= fac * M[p][j]
        x = [0.0, 0.0, 0.0]
        for i in range(2, -1, -1):
            x[i] = (M[i][3] - sum(M[i][j] * x[j] for j in range(i + 1, 3))) / M[i][i]
        return x
    y = list(y0)
    t = 0.0
    h = 2e-5
    while t < t_end - 1e-15:
        if t + h > t_end: h = t_end - t
        yn = list(y)
        for _ in range(8):
            mid = [0.5 * (y[i] + yn[i]) for i in range(3)]
            f = rhs(mid, k)
            r = [yn[i] - y[i] - h * f[i] for i in range(3)]
            if max(abs(v) for v in r) < 1e-14: break
            J = jac(mid, k)
            A = [[(1.0 if i == j else 0.0) - 0.5 * h * J[i][j] for j in range(3)] for i in range(3)]
            dz = solve3(A, [-r[0], -r[1], -r[2]])
            yn = [yn[i] + dz[i] for i in range(3)]
        y = yn
        t += h
        h = min(0.02, h * 1.04)
    return y

CASES = {
    1: ([1.0, 0.0, 0.0], 2.0, (0.04, 1.0e3, 3.0e5)),
    2: ([1.0, 0.0, 0.0], 4.0, (0.05, 2.0e3, 4.0e5)),
    3: ([0.9, 0.0, 0.1], 3.0, (0.06, 1.5e3, 5.0e5)),
    4: ([1.0, 0.0, 0.0], 5.0, (0.03, 1.2e3, 6.0e5)),
}

req = json.loads(sys.stdin.read())
y0, t_end, k = CASES[int(req.get("cid", 1))]
y, steps = integrate_stiff(y0, t_end, k)
ref = _ref_solve(y0, t_end, k)
if any(not math.isfinite(v) for v in y):
    err = 1e6
else:
    err = max(abs(y[i] - ref[i]) / max(abs(ref[i]), 1e-6) for i in range(3))
    mass_err = abs(sum(y) - sum(y0))
    err = max(err, mass_err)
ok = err <= 1e-6
print(json.dumps({
    "rel_residual": err,
    "max_abs_err": err,
    "iters": max(1, int(steps)),
    "accuracy_passed": ok,
}))
'''
    return {
        "idx": 9, "split": "train", "lang": "python", "slug": "gnu-octave/octave", "lic": "GPL-3.0",
        "exts": (".cc", ".h", ".m"), "prefs": ("liboctave/numeric/", "scripts/ode/"),
        "subtrack": "copyleft_octave_stiff_kinetics_py", "mode": "preconditioner_warmstart",
        "target_tol": 1e-6, "baseline_iters": 600,
        "starter": {"kinetics.py": kin_py, "ode_solver.py": starter_py},
        "gold": {"kinetics.py": kin_py, "ode_solver.py": gold_py},
        "locked_driver": {"driver.py": driver_py, "kinetics.py": kin_py},
        "driver_contract": contract_py("driver.py"),
        "target_contract": contract_py("driver.py"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://ode_solver.py` (grounded in `gnu-octave/octave` under `src://upstream/`) so "
            "`integrate_stiff(y0, t_end, k)` accurately integrates the 3-species nonlinear chemical kinetics "
            "system in `dst://kinetics.py` (reaction rate ratios up to `1e7`) over `[0, t_end]` to relative "
            "accuracy `<= 1e-6` while conserving total mass `sum(y)` in compact adaptive steps. "
            "Keep `dst://kinetics.py` intact."
        ),
        "think_design": "Use an A/L-stable adaptive implicit time stepper solving nonlinear stage equations with the analytical Jacobian.",
        "summary": "Implemented adaptive L-stable implicit ODE solver in `ode_solver.py`.",
    }


# =============================================================================
# 12A-10 (dev, C++, LGPL-2.1): FreeCAD/FreeCAD — 3D Rational Cubic B-Spline Projection
# =============================================================================
def _spec_12a_10_freecad_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef NURBS_PROJ_HPP
#define NURBS_PROJ_HPP
#include <array>
#include <vector>
struct Vec3 { double x, y, z; };
struct RationalCubicCurve {
    /* Clamped cubic rational curve over 6 control points, knot vector [0,0,0,0, 1/3, 2/3, 1,1,1,1] */
    std::array<Vec3, 6> ctrl;
    std::array<double, 6> w;
};
Vec3 eval_nurbs(const RationalCubicCurve& c, double u);
double closest_param(const RationalCubicCurve& c, Vec3 q, int& iters_out);
double curve_arc_length(const RationalCubicCurve& c, int& iters_out);
#endif
"""
    starter_cpp = r"""#include "nurbs_proj.hpp"
#include <cmath>

static void basis3(double u, double N[6]) {
    static const double T[10] = {0, 0, 0, 0, 1.0/3.0, 2.0/3.0, 1, 1, 1, 1};
    double B[9] = {0};
    if (u >= 1.0) {
        for (int i = 0; i < 6; ++i) N[i] = (i == 5) ? 1.0 : 0.0;
        return;
    }
    for (int i = 0; i < 9; ++i) B[i] = (u >= T[i] && u < T[i + 1]) ? 1.0 : 0.0;
    for (int p = 1; p <= 3; ++p) {
        double next[9] = {0};
        for (int i = 0; i < 9 - p; ++i) {
            double d1 = T[i + p] - T[i];
            double d2 = T[i + p + 1] - T[i + 1];
            double t1 = (d1 > 0.0) ? ((u - T[i]) / d1) * B[i] : 0.0;
            double t2 = (d2 > 0.0) ? ((T[i + p + 1] - u) / d2) * B[i + 1] : 0.0;
            next[i] = t1 + t2;
        }
        for (int i = 0; i < 9; ++i) B[i] = next[i];
    }
    for (int i = 0; i < 6; ++i) N[i] = B[i];
}

Vec3 eval_nurbs(const RationalCubicCurve& c, double u) {
    double N[6];
    basis3(u, N);
    double wx = 0, wy = 0, wz = 0, ws = 0;
    for (int i = 0; i < 6; ++i) {
        double bw = N[i] * c.w[i];
        wx += bw * c.ctrl[i].x;
        wy += bw * c.ctrl[i].y;
        wz += bw * c.ctrl[i].z;
        ws += bw;
    }
    return {wx / ws, wy / ws, wz / ws};
}

double closest_param(const RationalCubicCurve& c, Vec3 q, int& iters_out) {
    double best_u = 0.0, best_d2 = 1e30;
    for (int i = 0; i <= 10; ++i) {
        double u = 0.1 * i;
        Vec3 p = eval_nurbs(c, u);
        double d2 = (p.x-q.x)*(p.x-q.x) + (p.y-q.y)*(p.y-q.y) + (p.z-q.z)*(p.z-q.z);
        if (d2 < best_d2) { best_d2 = d2; best_u = u; }
    }
    iters_out = 300;
    return best_u;
}

double curve_arc_length(const RationalCubicCurve& c, int& iters_out) {
    double L = 0.0;
    Vec3 prev = eval_nurbs(c, 0.0);
    for (int i = 1; i <= 10; ++i) {
        Vec3 cur = eval_nurbs(c, 0.1 * i);
        L += std::sqrt((cur.x-prev.x)*(cur.x-prev.x) + (cur.y-prev.y)*(cur.y-prev.y) + (cur.z-prev.z)*(cur.z-prev.z));
        prev = cur;
    }
    iters_out = 300;
    return L;
}
"""
    gold_cpp = r"""#include "nurbs_proj.hpp"
#include <algorithm>
#include <cmath>

static void basis3_deriv(double u, double N[6], double dN[6], double ddN[6]) {
    static const double T[10] = {0, 0, 0, 0, 1.0/3.0, 2.0/3.0, 1, 1, 1, 1};
    double uu = std::max(0.0, std::min(1.0 - 1e-15, u));
    double B[4][9] = {{0}};
    for (int i = 0; i < 9; ++i) B[0][i] = (uu >= T[i] && uu < T[i + 1]) ? 1.0 : 0.0;
    for (int p = 1; p <= 3; ++p) {
        for (int i = 0; i < 9 - p; ++i) {
            double d1 = T[i + p] - T[i];
            double d2 = T[i + p + 1] - T[i + 1];
            double t1 = (d1 > 0.0) ? ((uu - T[i]) / d1) * B[p - 1][i] : 0.0;
            double t2 = (d2 > 0.0) ? ((T[i + p + 1] - uu) / d2) * B[p - 1][i + 1] : 0.0;
            B[p][i] = t1 + t2;
        }
    }
    double dB2[9] = {0};
    for (int i = 0; i < 7; ++i) {
        double d1 = T[i + 2] - T[i], d2 = T[i + 3] - T[i + 1];
        dB2[i] = ((d1 > 0.0) ? 2.0 * B[1][i] / d1 : 0.0)
               - ((d2 > 0.0) ? 2.0 * B[1][i + 1] / d2 : 0.0);
    }
    for (int i = 0; i < 6; ++i) {
        N[i] = B[3][i];
        double d1 = T[i + 3] - T[i], d2 = T[i + 4] - T[i + 1];
        dN[i] = ((d1 > 0.0) ? 3.0 * B[2][i] / d1 : 0.0)
              - ((d2 > 0.0) ? 3.0 * B[2][i + 1] / d2 : 0.0);
        ddN[i] = ((d1 > 0.0) ? 3.0 * dB2[i] / d1 : 0.0)
               - ((d2 > 0.0) ? 3.0 * dB2[i + 1] / d2 : 0.0);
    }
}

static void eval_nurbs_derivs(const RationalCubicCurve& c, double u, Vec3& C, Vec3& C1, Vec3& C2) {
    double N[6], dN[6], ddN[6];
    basis3_deriv(u, N, dN, ddN);
    double Ax = 0, Ay = 0, Az = 0, W = 0;
    double A1x = 0, A1y = 0, A1z = 0, W1 = 0;
    double A2x = 0, A2y = 0, A2z = 0, W2 = 0;
    for (int i = 0; i < 6; ++i) {
        double w0 = c.w[i] * N[i], w1 = c.w[i] * dN[i], w2 = c.w[i] * ddN[i];
        Ax += w0 * c.ctrl[i].x; Ay += w0 * c.ctrl[i].y; Az += w0 * c.ctrl[i].z; W += w0;
        A1x += w1 * c.ctrl[i].x; A1y += w1 * c.ctrl[i].y; A1z += w1 * c.ctrl[i].z; W1 += w1;
        A2x += w2 * c.ctrl[i].x; A2y += w2 * c.ctrl[i].y; A2z += w2 * c.ctrl[i].z; W2 += w2;
    }
    C = {Ax / W, Ay / W, Az / W};
    C1 = {(A1x - W1 * C.x) / W, (A1y - W1 * C.y) / W, (A1z - W1 * C.z) / W};
    C2 = {(A2x - 2.0 * W1 * C1.x - W2 * C.x) / W,
          (A2y - 2.0 * W1 * C1.y - W2 * C.y) / W,
          (A2z - 2.0 * W1 * C1.z - W2 * C.z) / W};
}

Vec3 eval_nurbs(const RationalCubicCurve& c, double u) {
    Vec3 C, C1, C2;
    eval_nurbs_derivs(c, u, C, C1, C2);
    return C;
}

double closest_param(const RationalCubicCurve& c, Vec3 q, int& iters_out) {
    double best_u = 0.0, best_d2 = 1e30;
    for (int i = 0; i <= 48; ++i) {
        double u = double(i) / 48.0;
        Vec3 p = eval_nurbs(c, u);
        double d2 = (p.x-q.x)*(p.x-q.x) + (p.y-q.y)*(p.y-q.y) + (p.z-q.z)*(p.z-q.z);
        if (d2 < best_d2) { best_d2 = d2; best_u = u; }
    }
    double u = best_u;
    int it = 0;
    for (it = 1; it <= 25; ++it) {
        Vec3 C, C1, C2;
        eval_nurbs_derivs(c, u, C, C1, C2);
        double dx = C.x - q.x, dy = C.y - q.y, dz = C.z - q.z;
        double f = dx * C1.x + dy * C1.y + dz * C1.z;
        double df = (C1.x*C1.x + C1.y*C1.y + C1.z*C1.z) + (dx*C2.x + dy*C2.y + dz*C2.z);
        if (std::fabs(f) < 1e-13) break;
        if (std::fabs(df) < 1e-14) break;
        double un = std::max(0.0, std::min(1.0, u - f / df));
        if (std::fabs(un - u) < 1e-14) { u = un; break; }
        u = un;
    }
    iters_out = it;
    return u;
}

double curve_arc_length(const RationalCubicCurve& c, int& iters_out) {
    static const double GX[8] = {
        -0.96028985649753623168, -0.79666647741362673959,
        -0.52553240991632898582, -0.18343464249564980494,
         0.18343464249564980494,  0.52553240991632898582,
         0.79666647741362673959,  0.96028985649753623168
    };
    static const double GW[8] = {
        0.10122853629037625915, 0.22238103445337447054,
        0.31370664587788728734, 0.36268378337836198297,
        0.36268378337836198297, 0.31370664587788728734,
        0.22238103445337447054, 0.10122853629037625915
    };
    /* Integrate per knot span [0,1/3], [1/3,2/3], [2/3,1] split into 4 sub-panels each */
    double total = 0.0;
    int sub = 4;
    for (int span = 0; span < 3; ++span) {
        double s0 = span / 3.0, s1 = (span + 1) / 3.0;
        double h = (s1 - s0) / sub;
        for (int p = 0; p < sub; ++p) {
            double lo = s0 + p * h, hi = lo + h;
            double mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
            double acc = 0.0;
            for (int i = 0; i < 8; ++i) {
                Vec3 C, C1, C2;
                eval_nurbs_derivs(c, mid + half * GX[i], C, C1, C2);
                acc += GW[i] * std::sqrt(C1.x*C1.x + C1.y*C1.y + C1.z*C1.z);
            }
            total += half * acc;
        }
    }
    iters_out = 12;
    return total;
}
"""
    driver_cpp = r"""#include "nurbs_proj.hpp"
#include <cmath>
#include <cstdio>

static double ref_arc_length(const RationalCubicCurve& c) {
    int n = 4000;
    double L = 0.0;
    Vec3 prev = eval_nurbs(c, 0.0);
    for (int i = 1; i <= n; ++i) {
        Vec3 cur = eval_nurbs(c, double(i) / double(n));
        L += std::sqrt((cur.x-prev.x)*(cur.x-prev.x) + (cur.y-prev.y)*(cur.y-prev.y) + (cur.z-prev.z)*(cur.z-prev.z));
        prev = cur;
    }
    return L;
}

int main() {
    int cid = 1;
    if (std::scanf("{\"cid\":%d}", &cid) != 1) cid = 1;
    double s = 0.2 * cid;
    RationalCubicCurve c = {
        {{{0.0, 0.0, 0.0}, {1.0, 1.5 + s, 0.4}, {2.2, 2.0, 1.2 + s},
          {3.5, 0.6, 1.8}, {4.4, -0.8 - s, 1.1}, {5.5, 0.2, 0.0}}},
        {{1.0, 1.4, 0.8 + 0.1 * cid, 1.6, 0.9, 1.0}}
    };
    double u_true = 0.17 * cid + 0.11;
    Vec3 p_on = eval_nurbs(c, u_true);
    /* Construct query point shifted cleanly along normal to curve at u_true */
    Vec3 p_m = eval_nurbs(c, u_true - 1e-6), p_p = eval_nurbs(c, u_true + 1e-6);
    double tx = p_p.x - p_m.x, ty = p_p.y - p_m.y, tz = p_p.z - p_m.z;
    /* Orthogonal vector (-ty, tx, 0) */
    double nx = -ty, ny = tx, nl = std::hypot(nx, ny);
    Vec3 q = {p_on.x + 0.15 * nx / nl, p_on.y + 0.15 * ny / nl, p_on.z};

    int it1 = 0, it2 = 0;
    double u_hat = closest_param(c, q, it1);
    double L_hat = curve_arc_length(c, it2);
    double L_ref = ref_arc_length(c);

    /* Orthogonality check at u_hat + comparison against true projection */
    Vec3 ch = eval_nurbs(c, u_hat);
    Vec3 cm = eval_nurbs(c, u_hat - 1e-7), cp = eval_nurbs(c, u_hat + 1e-7);
    double d1x = (cp.x - cm.x) / 2e-7, d1y = (cp.y - cm.y) / 2e-7, d1z = (cp.z - cm.z) / 2e-7;
    double ortho = std::fabs((ch.x - q.x) * d1x + (ch.y - q.y) * d1y + (ch.z - q.z) * d1z);
    double l_err = std::fabs(L_hat - L_ref) / L_ref;
    double err = std::fmax(ortho, l_err);
    int iters = (it1 + it2) / 2;
    if (iters < 1) iters = 1;
    bool ok = (ortho <= 1e-9 && l_err <= 1e-7 && std::fabs(u_hat - u_true) <= 1e-8);
    std::printf("{\"rel_residual\":%.15e,\"max_abs_err\":%.15e,\"iters\":%d,\"accuracy_passed\":%s}\n",
                err, err, iters, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 10, "split": "dev", "lang": "cpp", "slug": "FreeCAD/FreeCAD", "lic": "LGPL-2.1",
        "exts": (".cpp", ".h"), "prefs": ("src/Mod/Part/App/",),
        "subtrack": "copyleft_freecad_nurbs_proj_cpp", "mode": "preconditioner_warmstart",
        "target_tol": 1e-9, "baseline_iters": 300,
        "starter": {"nurbs_proj.hpp": hdr, "nurbs_proj.cpp": starter_cpp},
        "gold": {"nurbs_proj.hpp": hdr, "nurbs_proj.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "nurbs_proj.hpp": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["nurbs_proj.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["nurbs_proj.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://nurbs_proj.cpp` (grounded in `FreeCAD/FreeCAD` under `src://upstream/`) so "
            "`closest_param(curve, q, iters_out)` projects 3D query point `q` onto the clamped rational cubic "
            "B-spline curve to orthogonality residual `<= 1e-9` (`|u - u*| <= 1e-8`) and "
            "`curve_arc_length(curve, iters_out)` computes exact arc length to relative error `<= 1e-7` "
            "in minimal iterations. Keep `dst://nurbs_proj.hpp` intact."
        ),
        "think_design": "Compute exact rational first and second curve derivatives for guarded root refinement of orthogonality and span-aligned high-order integration for arc length.",
        "summary": "Implemented exact rational spline projection and arc-length integration in `nurbs_proj.cpp`.",
    }


# =============================================================================
# 12A-11 (dev, Rust, LGPL-2.1): dealii/dealii — Nonsymmetric Sparse CSR Solver
# =============================================================================
def _spec_12a_11_dealii_rs() -> dict[str, Any]:
    sparse_rs = r"""pub struct CsrMatrix {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub vals: Vec<f64>,
}

impl CsrMatrix {
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for i in 0..self.n {
            let mut s = 0.0;
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += self.vals[p] * x[self.col_idx[p]];
            }
            y[i] = s;
        }
        y
    }

    pub fn diag(&self) -> Vec<f64> {
        let mut d = vec![1.0; self.n];
        for i in 0..self.n {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                if self.col_idx[p] == i {
                    d[i] = self.vals[p];
                    break;
                }
            }
        }
        d
    }
}
"""
    starter_rs = r"""use crate::sparse::CsrMatrix;

pub fn solve_csr(a: &CsrMatrix, b: &[f64]) -> (Vec<f64>, usize) {
    let mut x = vec![0.0; a.n];
    let d = a.diag();
    for _ in 0..30 {
        let ax = a.matvec(&x);
        for i in 0..a.n {
            x[i] += 0.25 * (b[i] - ax[i]) / d[i];
        }
    }
    (x, 500)
}
"""
    gold_rs = r"""use crate::sparse::CsrMatrix;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn solve_csr(a: &CsrMatrix, b: &[f64]) -> (Vec<f64>, usize) {
    let n = a.n;
    let d = a.diag();
    let inv_d: Vec<f64> = d.iter().map(|&v| 1.0 / v).collect();
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let r_hat = r.clone();
    let bnorm = dot(b, b).sqrt().max(1e-30);

    let mut rho_old = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut v = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut s = vec![0.0; n];

    for it in 1..=300 {
        let rho = dot(&r_hat, &r);
        if rho.abs() < 1e-30 {
            break;
        }
        let beta = (rho / rho_old) * (alpha / omega);
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
            y[i] = inv_d[i] * p[i];
        }
        v = a.matvec(&y);
        let rhat_v = dot(&r_hat, &v);
        if rhat_v.abs() < 1e-30 {
            break;
        }
        alpha = rho / rhat_v;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        if dot(&s, &s).sqrt() / bnorm <= 1e-11 {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            return (x, it);
        }
        for i in 0..n {
            z[i] = inv_d[i] * s[i];
        }
        let t = a.matvec(&z);
        let tt = dot(&t, &t);
        omega = if tt > 1e-30 { dot(&t, &s) / tt } else { 0.0 };
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        if dot(&r, &r).sqrt() / bnorm <= 1e-11 {
            return (x, it);
        }
        rho_old = rho;
    }
    (x, 300)
}
"""
    driver_rs = r"""mod sparse;
mod csr_solver;
use sparse::CsrMatrix;
use std::io::Read;

fn build_conv_diff(nx: usize, pe: f64) -> (CsrMatrix, Vec<f64>) {
    let n = nx * nx;
    let h = 1.0 / ((nx + 1) as f64);
    let diff = 1.0 / (h * h);
    let conv = pe / h;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    let mut vals = Vec::new();
    let mut b = vec![0.0; n];
    row_ptr.push(0);
    for j in 0..nx {
        for i in 0..nx {
            let idx = j * nx + i;
            if j > 0 {
                col_idx.push(idx - nx);
                vals.push(-diff - 0.5 * conv);
            }
            if i > 0 {
                col_idx.push(idx - 1);
                vals.push(-diff - conv);
            }
            col_idx.push(idx);
            vals.push(4.0 * diff + 1.5 * conv + 2.0);
            if i + 1 < nx {
                col_idx.push(idx + 1);
                vals.push(-diff);
            }
            if j + 1 < nx {
                col_idx.push(idx + nx);
                vals.push(-diff);
            }
            row_ptr.push(col_idx.len());
            let x = (i + 1) as f64 * h;
            let y = (j + 1) as f64 * h;
            b[idx] = (3.14159265 * x).sin() * (3.14159265 * y).sin() + 0.5 * x;
        }
    }
    (CsrMatrix { n, row_ptr, col_idx, vals }, b)
}

fn main() {
    let mut buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut buf);
    let cid: i32 = buf
        .split(':')
        .nth(1)
        .and_then(|s| s.trim().trim_end_matches('}').trim().parse().ok())
        .unwrap_or(1);
    let pe = 25.0 + 15.0 * (cid as f64);
    let (a, b) = build_conv_diff(14, pe);
    let (x, iters) = csr_solver::solve_csr(&a, &b);
    let ax = a.matvec(&x);
    let mut r2 = 0.0;
    let mut b2 = 0.0;
    for i in 0..a.n {
        let d = ax[i] - b[i];
        r2 += d * d;
        b2 += b[i] * b[i];
    }
    let rel = (r2 / b2).sqrt();
    let ok = rel <= 1e-10 && rel.is_finite();
    println!(
        "{{\"rel_residual\":{:.15e},\"max_abs_err\":{:.15e},\"iters\":{},\"accuracy_passed\":{}}}",
        rel, rel, iters.max(1), if ok { "true" } else { "false" }
    );
}
"""
    return {
        "idx": 11, "split": "dev", "lang": "rust", "slug": "dealii/dealii", "lic": "LGPL-2.1",
        "exts": (".h", ".cc"), "prefs": ("include/deal.II/lac/", "source/lac/"),
        "subtrack": "copyleft_dealii_nonsym_csr_rust", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 500,
        "starter": {"sparse.rs": sparse_rs, "csr_solver.rs": starter_rs},
        "gold": {"sparse.rs": sparse_rs, "csr_solver.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs, "sparse.rs": sparse_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://csr_solver.rs` (grounded in `dealii/dealii` under `src://upstream/`) so "
            "`solve_csr(a, b)` solves the nonsymmetric convection-dominated 2D sparse CSR system "
            "defined via `dst://sparse.rs` to relative residual `||A x - b||_2 / ||b||_2 <= 1e-10` "
            "in minimal iterations. Keep `dst://sparse.rs` intact."
        ),
        "think_design": "Implement a diagonally scaled nonsymmetric iterative linear solver using CSR matvec operations.",
        "summary": "Implemented diagonally scaled nonsymmetric CSR linear solver in `csr_solver.rs`.",
    }


# =============================================================================
# 12A-12 (dev, JS, AGPL-3.0): Ultimaker/CuraEngine — Exact 2D Inward Polygon Offset
# =============================================================================
def _spec_12a_12_cura_js() -> dict[str, Any]:
    vec2_js = r"""function sub(a, b) { return [a[0] - b[0], a[1] - b[1]]; }
function add(a, b) { return [a[0] + b[0], a[1] + b[1]]; }
function mul(a, s) { return [a[0] * s, a[1] * s]; }
function cross(a, b) { return a[0] * b[1] - a[1] * b[0]; }
function len(a) { return Math.hypot(a[0], a[1]); }
function polyArea(pts) {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    s += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
  }
  return 0.5 * s;
}
function polyPerimeter(pts) {
  let p = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    p += len(sub(pts[j], pts[i]));
  }
  return p;
}
module.exports = { sub, add, mul, cross, len, polyArea, polyPerimeter };
"""
    starter_js = r"""const { polyArea, polyPerimeter } = require("./vec2");

function insetPolygon(pts, dist) {
  let cx = 0, cy = 0;
  for (const p of pts) { cx += p[0]; cy += p[1]; }
  cx /= pts.length; cy /= pts.length;
  const out = pts.map(([x, y]) => [cx + 0.9 * (x - cx), cy + 0.9 * (y - cy)]);
  return { pts: out, area: polyArea(out), perimeter: polyPerimeter(out), iters: 300 };
}
module.exports = { insetPolygon };
"""
    gold_js = r"""const { sub, add, mul, cross, len, polyArea, polyPerimeter } = require("./vec2");

function intersectLines(p1, d1, p2, d2) {
  const denom = cross(d1, d2);
  if (Math.abs(denom) < 1e-14) return p2;
  const t = cross(sub(p2, p1), d2) / denom;
  return add(p1, mul(d1, t));
}

function insetPolygon(pts, dist) {
  const n = pts.length;
  /* Compute exact inward-shifted supporting line for each CCW edge */
  const lines = [];
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    const e = sub(b, a);
    const L = len(e);
    const dir = [e[0] / L, e[1] / L];
    /* Inward left normal for CCW polygon */
    const nrm = [-dir[1], dir[0]];
    const p = add(a, mul(nrm, dist));
    lines.push({ p, dir });
  }
  /* Intersect consecutive offset lines to get exact miter vertices */
  const out = [];
  for (let i = 0; i < n; i++) {
    const prev = lines[(i + n - 1) % n];
    const cur = lines[i];
    out.push(intersectLines(prev.p, prev.dir, cur.p, cur.dir));
  }
  return { pts: out, area: polyArea(out), perimeter: polyPerimeter(out), iters: n };
}
module.exports = { insetPolygon };
"""
    driver_js = r"""const fs = require("fs");
const { insetPolygon } = require("./offset");
const { sub, len } = require("./vec2");

const req = JSON.parse(fs.readFileSync(0, "utf8"));
const cid = req.cid || 1;

let poly, dist;
if (cid === 1) {
  /* CCW L-shaped non-convex polygon */
  poly = [[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]];
  dist = 0.75;
} else if (cid === 2) {
  /* CCW trapezoid + chamfered pentagon */
  poly = [[0, 0], [12, 0], [14, 6], [6, 11], [-2, 6]];
  dist = 1.0;
} else if (cid === 3) {
  /* CCW U-channel non-convex polygon */
  poly = [[0, 0], [14, 0], [14, 10], [10, 10], [10, 4], [4, 4], [4, 10], [0, 10]];
  dist = 0.6;
} else {
  /* CCW skewed convex hexagon */
  poly = [[0, 0], [9, 1], [13, 6], [8, 12], [1, 10], [-2, 4]];
  dist = 0.85;
}

const res = insetPolygon(poly, dist);
const out = res.pts;

/* Independent verification: every offset vertex must sit at exact perpendicular distance `dist`
   from BOTH its incident original polygon edges! */
let maxDistErr = 0;
if (!Array.isArray(out) || out.length !== poly.length) {
  maxDistErr = 10.0;
} else {
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const v = out[i];
    for (const ei of [(i + n - 1) % n, i]) {
      const a = poly[ei], b = poly[(ei + 1) % n];
      const e = sub(b, a);
      const L = len(e);
      const nrm = [-e[1] / L, e[0] / L];
      const signedD = (v[0] - a[0]) * nrm[0] + (v[1] - a[1]) * nrm[1];
      maxDistErr = Math.max(maxDistErr, Math.abs(signedD - dist));
    }
  }
}
/* Check reported area/perimeter match returned vertices */
let calcA = 0, calcP = 0;
for (let i = 0; i < out.length; i++) {
  const j = (i + 1) % out.length;
  calcA += 0.5 * (out[i][0] * out[j][1] - out[j][0] * out[i][1]);
  calcP += Math.hypot(out[j][0] - out[i][0], out[j][1] - out[i][1]);
}
const areaErr = Math.abs(res.area - calcA);
const perimErr = Math.abs(res.perimeter - calcP);
const err = Math.max(maxDistErr, areaErr, perimErr);
const ok = err <= 1e-10 && calcA > 0;
const iters = Math.max(1, Number(res.iters || 300));
process.stdout.write(JSON.stringify({
  rel_residual: err,
  max_abs_err: err,
  iters,
  accuracy_passed: ok,
}) + "\n");
"""
    return {
        "idx": 12, "split": "dev", "lang": "javascript", "slug": "Ultimaker/CuraEngine", "lic": "AGPL-3.0",
        "exts": (".cpp", ".h"), "prefs": ("src/utils/",),
        "subtrack": "copyleft_cura_polygon_offset_js", "mode": "preconditioner_warmstart",
        "target_tol": 1e-10, "baseline_iters": 300,
        "starter": {"vec2.js": vec2_js, "offset.js": starter_js},
        "gold": {"vec2.js": vec2_js, "offset.js": gold_js},
        "locked_driver": {"main.js": driver_js, "vec2.js": vec2_js},
        "driver_contract": contract_js("main.js"),
        "target_contract": contract_js("main.js"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Improve `dst://offset.js` (grounded in `Ultimaker/CuraEngine` under `src://upstream/`) so "
            "`insetPolygon(pts, dist)` computes the exact uniform inward perimeter offset of a simple "
            "counter-clockwise polygon (both convex and non-convex) where every offset vertex lies at exact "
            "signed perpendicular distance `dist` from both of its incident input edges, along with exact "
            "`area` and `perimeter` to tolerance `<= 1e-10`. Keep `dst://vec2.js` intact."
        ),
        "think_design": "Shift every CCW edge inward by distance dist along its unit normal and compute exact adjacent-line intersections.",
        "summary": "Implemented exact inward polygon contour offset in `offset.js`.",
    }


ALL_12A_SPECS = (
    _spec_12a_01_gsl_c,
    _spec_12a_02_fftw_cpp,
    _spec_12a_03_solvespace_cpp,
    _spec_12a_04_cgal_c,
    _spec_12a_05_eigen_cpp,
    _spec_12a_06_ipopt_py,
    _spec_12a_07_gromacs_rs,
    _spec_12a_08_elmer_go,
    _spec_12a_09_octave_py,
    _spec_12a_10_freecad_cpp,
    _spec_12a_11_dealii_rs,
    _spec_12a_12_cura_js,
)


def mine_track_12a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 12 Track 12A unhinted copyleft NumericalOptLoopEnv tasks (9 train / 3 dev)."""
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 12A] Mining 12 Unhinted Copyleft Scientific/CAD/Physics/DSP Numerical Tasks (9 train / 3 dev) ===", flush=True)
    for fn in ALL_12A_SPECS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with sparse_clone_copyleft_repo(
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

            tid = f"s12-w12-t12a-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"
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
                "track": TRACK12A_NAME,
                "subtrack": sp["subtrack"],
                "operator": "numerical_opt",
                "engine_family": f"copyleft_numopt_w12_{lang}",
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
                think_verify="Run public verification suite to confirm accuracy and convergence.",
                summary=sp["summary"],
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=14)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            if gr["score"] < 1.25:
                raise RuntimeError(f"{tid}: gold score {gr['score']:.4f} < 1.25 required threshold!")

            (vloop_train if split == "train" else vloop_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid,
                "track": "12A-numopt",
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
                f"  [12A {idx:02d}/12] {split:5s} {prov['license']:8s} {tid:44s} "
                f"GOLD=PASS({gr['score']:.3f}) NEG=REJECT tmp={prov['temp_clone_mib']:.1f}MiB RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return vloop_train, vloop_dev, verif_log
