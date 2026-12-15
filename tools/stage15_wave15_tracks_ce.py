"""Wave 15 Tracks 15C (Superoptimization / E-Graph / Symbolic Synthesis) &
15E (Engine-1 PolyBench / OpenBLAS / Highway / SLEEF / libflame / GGML HPC Optimization).

Both tracks produce interactive `vloop` tasks (`NumericalOptLoopEnv`, continuous reward `[0.0, 1.5]`,
accuracy-gated optimization bonus, 100% GOLD PASS `score >= 1.30`, 100% NEG REJECT on unmodified starter).

Track 15C (`stage15_w15_superopt_symbolic_synth`, 6 repos: 4 train / 2 dev -> `vloop`):
  15C-01 (train, C,      Apache-2.0): `google/souper`        — Branchless 64-bit bitvector superoptimization
  15C-02 (train, Rust,   MIT):        `egraphs-good/egg`     — E-graph algebraic & Horner polynomial CSE rewrite
  15C-03 (train, C++,    MIT):        `halide/Halide`        — Schedule-fused separable 2D 5x5 Gaussian blur kernel
  15C-04 (train, Python, MIT):        `symengine/symengine`  — Symbolic rational derivative & CSE evaluation graph
  15C-05 (dev,   C,      MIT):        `AliveToolkit/alive2`  — LLVM InstCombine UB-free branchless bitvector peepholes
  15C-06 (dev,   Rust,   MIT):        `egraphs-good/egglog`  — E-graph tensor contraction & trace reassociation

Track 15E (`stage15_w15_engine1_polybench_clbg_hpc`, 6 repos: 4 train / 2 dev -> `vloop`, UNHINTED):
  15E-01 (train, C,      MIT):          `MatthiasJReisinger/PolyBenchC-4.2.1` — PolyBench 2mm rectangular chain contraction
  15E-02 (train, C,      BSD-3-Clause): `OpenMathLib/OpenBLAS`                — Lower-triangular multi-RHS solve & symmetric rank-k update
  15E-03 (train, C++,    Apache-2.0):   `google/highway`                      — Batched softmax + row-L2-norm + cosine Gram matrix
  15E-04 (train, C,      BSL-1.0):      `shibatch/sleef`                      — High-accuracy fast batch exp(x) kernel
  15E-05 (dev,   C,      BSD-3-Clause): `flame/libflame`                      — Banded SPD Cholesky factorization & solve
  15E-06 (dev,   C++,    MIT):          `ggerganov/ggml`                      — Quantized Q8_0 block-32 MatVec + RMSNorm kernel
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage15_wave15_common import (
    LINEAGE,
    TRACK15C_NAME,
    TRACK15E_NAME,
    contract_c,
    contract_cpp,
    contract_py,
    contract_rust,
    has_bug_comment,
    has_unhinted_leak,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    sparse_clone_wave15_repo,
    track_peak_rss,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# TRACK 15C SPECS (6 repos: 4 train / 2 dev)
# =============================================================================

def _spec_15c_01_souper_c() -> dict[str, Any]:
    hdr = r"""#ifndef SOUPER_BITOPS_H
#define SOUPER_BITOPS_H
#include <stdint.h>
uint32_t bv_popcount64(uint64_t x);
uint64_t bv_next_pow2(uint64_t x);
uint64_t bv_sat_add_u64(uint64_t a, uint64_t b);
uint64_t bv_bitrev64(uint64_t x);
uint32_t bv_parity64(uint64_t x);
#endif
"""
    starter_c = r"""#include "souper_bitops.h"

uint32_t bv_popcount64(uint64_t x) {
    uint32_t c = 0;
    for (int i = 0; i < 64; ++i) {
        if ((x >> i) & 1ULL) c++;
    }
    return c;
}

uint64_t bv_next_pow2(uint64_t x) {
    if (x <= 1ULL) return 1ULL;
    uint64_t p = 1ULL;
    while (p < x && p < (1ULL << 63)) p <<= 1;
    return (p < x) ? 0ULL : p;
}

uint64_t bv_sat_add_u64(uint64_t a, uint64_t b) {
    if (a > UINT64_MAX - b) return UINT64_MAX;
    return a + b;
}

uint64_t bv_bitrev64(uint64_t x) {
    uint64_t r = 0;
    for (int i = 0; i < 64; ++i) {
        r = (r << 1) | ((x >> i) & 1ULL);
    }
    return r;
}

uint32_t bv_parity64(uint64_t x) {
    uint32_t p = 0;
    for (int i = 0; i < 64; ++i) {
        p ^= (uint32_t)((x >> i) & 1ULL);
    }
    return p;
}
"""
    gold_c = r"""#include "souper_bitops.h"

uint32_t bv_popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
}

uint64_t bv_next_pow2(uint64_t x) {
    if (x <= 1ULL) return 1ULL;
    if (x > (1ULL << 63)) return 0ULL;
    uint64_t v = x - 1ULL;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1ULL;
}

uint64_t bv_sat_add_u64(uint64_t a, uint64_t b) {
    uint64_t c = a + b;
    return c | -(uint64_t)(c < a);
}

uint64_t bv_bitrev64(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0f0f0f0f0f0f0f0fULL) | ((x & 0x0f0f0f0f0f0f0f0fULL) << 4);
    x = ((x >> 8) & 0x00ff00ff00ff00ffULL) | ((x & 0x00ff00ff00ff00ffULL) << 8);
    x = ((x >> 16) & 0x0000ffff0000ffffULL) | ((x & 0x0000ffff0000ffffULL) << 16);
    return (x >> 32) | (x << 32);
}

uint32_t bv_parity64(uint64_t x) {
    x ^= x >> 32;
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return (uint32_t)(x & 1ULL);
}
"""
    driver_c = r"""#include "souper_bitops.h"
#include <stdio.h>
#include <stdint.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t ref_pop(uint64_t x) { uint32_t c = 0; for (int i = 0; i < 64; ++i) if ((x >> i) & 1ULL) c++; return c; }
static uint64_t ref_np2(uint64_t x) {
    if (x <= 1ULL) return 1ULL;
    uint64_t p = 1ULL;
    while (p < x && p < (1ULL << 63)) p <<= 1;
    return (p < x) ? 0ULL : p;
}
static uint64_t ref_sat(uint64_t a, uint64_t b) { return (a > UINT64_MAX - b) ? UINT64_MAX : a + b; }
static uint64_t ref_rev(uint64_t x) { uint64_t r = 0; for (int i = 0; i < 64; ++i) r = (r << 1) | ((x >> i) & 1ULL); return r; }
static uint32_t ref_par(uint64_t x) { uint32_t p = 0; for (int i = 0; i < 64; ++i) p ^= (uint32_t)((x >> i) & 1ULL); return p; }

int main(void) {
    int cid = 1;
    scanf("{\"cid\":%d}", &cid);
    uint64_t edges[16] = {
        0ULL, 1ULL, 2ULL, 3ULL, 7ULL, 8ULL, 9ULL, 63ULL, 64ULL,
        0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL,
        (1ULL << 63) - 1ULL, 1ULL << 63, (1ULL << 63) + 1ULL,
        UINT64_MAX - 1ULL, UINT64_MAX
    };
    int mismatches = 0;
    uint64_t s = 0x9e3779b97f4a7c15ULL * (uint64_t)(cid + 3);
    for (int i = 0; i < 2048; ++i) {
        uint64_t x = (i < 16) ? edges[i] : s;
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t y = (i < 16) ? edges[15 - i] : s;
        if (bv_popcount64(x) != ref_pop(x)) mismatches++;
        if (bv_next_pow2(x) != ref_np2(x)) mismatches++;
        if (bv_sat_add_u64(x, y) != ref_sat(x, y)) mismatches++;
        if (bv_bitrev64(x) != ref_rev(x)) mismatches++;
        if (bv_parity64(x) != ref_par(x)) mismatches++;
    }
    const int REPS = 250000;
    volatile uint64_t sink = 0;
    double t_ref = 0.0, t_cand = 0.0;
    for (int round = 0; round < 2; ++round) {
        uint64_t a = 0x123456789abcdef0ULL + (uint64_t)cid;
        double t0 = now_sec();
        uint64_t acc = 0;
        for (int i = 0; i < REPS; ++i) {
            a = a * 2862933555777941757ULL + 3037000493ULL;
            acc ^= (uint64_t)ref_pop(a) ^ ref_rev(a) ^ (uint64_t)ref_par(a) ^ ref_np2(a);
        }
        t_ref += now_sec() - t0;
        sink ^= acc;

        a = 0x123456789abcdef0ULL + (uint64_t)cid;
        t0 = now_sec();
        acc = 0;
        for (int i = 0; i < REPS; ++i) {
            a = a * 2862933555777941757ULL + 3037000493ULL;
            acc ^= (uint64_t)bv_popcount64(a) ^ bv_bitrev64(a) ^ (uint64_t)bv_parity64(a) ^ bv_next_pow2(a);
        }
        t_cand += now_sec() - t0;
        sink ^= acc;
    }
    double sp = t_ref / (t_cand > 1e-9 ? t_cand : 1e-9);
    int ok = (mismatches == 0) ? 1 : 0;
    printf("{\"max_abs_err\":%.1f,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
           (double)mismatches, sp, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 1, "split": "train", "lang": "c", "slug": "google/souper", "lic": "Apache-2.0",
        "exts": (".cpp", ".h"), "prefs": ("lib/Inst/", "lib/Infer/", "include/souper/"),
        "subtrack": "souper_bitvector_superopt_c", "mode": "numerical_f1_specializer",
        "target_tol": 1e-12, "min_speedup": 2.5,
        "starter": {"souper_bitops.h": hdr, "souper_bitops.c": starter_c},
        "gold": {"souper_bitops.h": hdr, "souper_bitops.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "souper_bitops.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["souper_bitops.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["souper_bitops.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Superoptimize `dst://souper_bitops.c` (grounded in `google/souper` under `src://upstream/`) by replacing "
            "the naive bit-by-bit loops with semantically equivalent constant-time branchless/SWAR 64-bit bitvector "
            "implementations for `bv_popcount64`, `bv_next_pow2`, `bv_sat_add_u64`, `bv_bitrev64`, and `bv_parity64`. "
            "Must match all edge cases (`0`, `1`, `1<<63`, `UINT64_MAX`) with zero mismatches and achieve >= 2.5x speedup."
        ),
        "think_design": "Replace 64-step loops with SWAR parallel bit-count, bit-reverse, fold-parity, power-of-two smear, and branchless saturation.",
        "summary": "Superoptimized 64-bit bitvector operations in `souper_bitops.c`.",
    }


def _spec_15c_02_egg_rust() -> dict[str, Any]:
    starter_rs = r"""pub fn eval_poly_batch(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(xs.len());
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        // Expanded unfactored expression with redundant powers & repeated trig/exp subterms
        let mut s = 0.0;
        for _rep in 0..1 {
            let p1 = x.powi(6) + 6.0 * x.powi(5) * y + 15.0 * x.powi(4) * y.powi(2)
                + 20.0 * x.powi(3) * y.powi(3) + 15.0 * x.powi(2) * y.powi(4)
                + 6.0 * x * y.powi(5) + y.powi(6);
            let p2 = (x.sin() * x.sin() + x.cos() * x.cos()) * (x.powi(4) - 4.0 * x.powi(3) * y
                + 6.0 * x.powi(2) * y.powi(2) - 4.0 * x * y.powi(3) + y.powi(4));
            let p3 = (x * x - y * y) * (x * x + y * y) - x.powi(4) + y.powi(4);
            let p4 = 1.0 + 2.0 * (x + y) + 3.0 * (x + y).powi(2) + 4.0 * (x + y).powi(3)
                + 5.0 * (x + y).powi(4) + 6.0 * (x + y).powi(5);
            s = p1 + p2 + p3 + p4;
        }
        out.push(s);
    }
    out
}
"""
    gold_rs = r"""pub fn eval_poly_batch(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(xs.len());
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let u = x + y;
        let d = x - y;
        let u2 = u * u;
        let d2 = d * d;
        // (x+y)^6 + (x-y)^4 + 0 + Horner(1 + 2u + 3u^2 + 4u^3 + 5u^4 + 6u^5)
        let p1 = u2 * u2 * u2;
        let p2 = d2 * d2;
        let p4 = 1.0 + u * (2.0 + u * (3.0 + u * (4.0 + u * (5.0 + 6.0 * u))));
        out.push(p1 + p2 + p4);
    }
    out
}
"""
    driver_rs = r"""mod kernel;
use std::io::Read;
use std::time::Instant;

fn ref_eval(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(xs.len());
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let p1 = x.powi(6) + 6.0 * x.powi(5) * y + 15.0 * x.powi(4) * y.powi(2)
            + 20.0 * x.powi(3) * y.powi(3) + 15.0 * x.powi(2) * y.powi(4)
            + 6.0 * x * y.powi(5) + y.powi(6);
        let p2 = (x.sin() * x.sin() + x.cos() * x.cos()) * (x.powi(4) - 4.0 * x.powi(3) * y
            + 6.0 * x.powi(2) * y.powi(2) - 4.0 * x * y.powi(3) + y.powi(4));
        let p3 = (x * x - y * y) * (x * x + y * y) - x.powi(4) + y.powi(4);
        let p4 = 1.0 + 2.0 * (x + y) + 3.0 * (x + y).powi(2) + 4.0 * (x + y).powi(3)
            + 5.0 * (x + y).powi(4) + 6.0 * (x + y).powi(5);
        out.push(p1 + p2 + p3 + p4);
    }
    out
}

fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let cid: usize = s.split(':').nth(1).and_then(|t| t.trim().trim_end_matches('}').parse().ok()).unwrap_or(1);
    let n = 8192usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let t = ((i as f64) / (n as f64)) * 2.0 - 1.0;
        xs.push(t + 0.07 * (cid as f64));
        ys.push(-0.6 * t + 0.11 * (cid as f64));
    }
    let ref_v = ref_eval(&xs, &ys);
    let got_v = kernel::eval_poly_batch(&xs, &ys);
    let mut max_err = 0.0f64;
    if got_v.len() != ref_v.len() {
        max_err = 1e9;
    } else {
        for (&a, &b) in ref_v.iter().zip(got_v.iter()) {
            let e = (a - b).abs() / (1.0 + a.abs());
            if !e.is_finite() || e > max_err { max_err = e; }
        }
    }
    let mut t_ref = 0.0f64;
    let mut t_cand = 0.0f64;
    let mut sink = 0.0f64;
    for _ in 0..16 {
        let t0 = Instant::now();
        let r = ref_eval(&xs, &ys);
        t_ref += t0.elapsed().as_secs_f64();
        sink += r[0];
        let t1 = Instant::now();
        let g = kernel::eval_poly_batch(&xs, &ys);
        t_cand += t1.elapsed().as_secs_f64();
        sink += g[0];
    }
    if sink == 1e300 { eprintln!("{}", sink); }
    let sp = t_ref / t_cand.max(1e-9);
    let ok = max_err <= 1e-11;
    println!("{{\"rel_residual\":{:.15e},\"speedup\":{:.4},\"accuracy_passed\":{}}}",
             max_err, sp, if ok { "true" } else { "false" });
}
"""
    return {
        "idx": 2, "split": "train", "lang": "rust", "slug": "egraphs-good/egg", "lic": "MIT",
        "exts": (".rs",), "prefs": ("src/",),
        "subtrack": "egg_egraph_algebraic_rewrite_rs", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 2.5,
        "starter": {"kernel.rs": starter_rs},
        "gold": {"kernel.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Rewrite and algebraically simplify `dst://kernel.rs` (grounded in `egraphs-good/egg` under `src://upstream/`). "
            "Apply algebraic/trigonometric identities, binomial factoring, cancellation, and CSE/Horner evaluation to "
            "preserve exact numerical equivalence (`rel_residual <= 1e-11`) while achieving >= 2.5x wall-clock speedup."
        ),
        "think_design": "Apply Pythagorean identity sin^2+cos^2=1, difference-of-squares cancellation, binomial factoring (x+y)^6 and (x-y)^4, and Horner form.",
        "summary": "Algebraically simplified polynomial & trig expression via e-graph identities and Horner form in `kernel.rs`.",
    }


def _spec_15c_03_halide_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef HALIDE_BLUR_H
#define HALIDE_BLUR_H
#include <vector>
std::vector<double> blur5x5(const std::vector<double> &img, int H, int W);
#endif
"""
    starter_cpp = r"""#include "halide_blur.h"
#include <algorithm>

std::vector<double> blur5x5(const std::vector<double> &img, int H, int W) {
    static const double k[5] = {1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0};
    std::vector<double> out((size_t)H * W, 0.0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double s = 0.0;
            for (int dy = -2; dy <= 2; ++dy) {
                int yy = std::max(0, std::min(H - 1, y + dy));
                for (int dx = -2; dx <= 2; ++dx) {
                    int xx = std::max(0, std::min(W - 1, x + dx));
                    s += k[dy + 2] * k[dx + 2] * img[(size_t)yy * W + xx];
                }
            }
            out[(size_t)y * W + x] = s;
        }
    }
    return out;
}
"""
    gold_cpp = r"""#include "halide_blur.h"
#include <algorithm>

std::vector<double> blur5x5(const std::vector<double> &img, int H, int W) {
    std::vector<double> tmp((size_t)H * W, 0.0);
    std::vector<double> out((size_t)H * W, 0.0);
    const double inv16 = 0.0625;
    // Horizontal pass with split interior (branchless) & boundary
    for (int y = 0; y < H; ++y) {
        const double *row = img.data() + (size_t)y * W;
        double *trow = tmp.data() + (size_t)y * W;
        for (int x = 0; x < std::min(2, W); ++x) {
            int xm2 = std::max(0, x - 2), xm1 = std::max(0, x - 1);
            int xp1 = std::min(W - 1, x + 1), xp2 = std::min(W - 1, x + 2);
            trow[x] = (row[xm2] + 4.0 * row[xm1] + 6.0 * row[x] + 4.0 * row[xp1] + row[xp2]) * inv16;
        }
        for (int x = 2; x < W - 2; ++x) {
            trow[x] = (row[x - 2] + 4.0 * row[x - 1] + 6.0 * row[x] + 4.0 * row[x + 1] + row[x + 2]) * inv16;
        }
        for (int x = std::max(2, W - 2); x < W; ++x) {
            int xm2 = std::max(0, x - 2), xm1 = std::max(0, x - 1);
            int xp1 = std::min(W - 1, x + 1), xp2 = std::min(W - 1, x + 2);
            trow[x] = (row[xm2] + 4.0 * row[xm1] + 6.0 * row[x] + 4.0 * row[xp1] + row[xp2]) * inv16;
        }
    }
    // Vertical pass with row pointers
    for (int y = 0; y < H; ++y) {
        const double *r0 = tmp.data() + (size_t)std::max(0, y - 2) * W;
        const double *r1 = tmp.data() + (size_t)std::max(0, y - 1) * W;
        const double *r2 = tmp.data() + (size_t)y * W;
        const double *r3 = tmp.data() + (size_t)std::min(H - 1, y + 1) * W;
        const double *r4 = tmp.data() + (size_t)std::min(H - 1, y + 2) * W;
        double *orow = out.data() + (size_t)y * W;
        for (int x = 0; x < W; ++x) {
            orow[x] = (r0[x] + 4.0 * r1[x] + 6.0 * r2[x] + 4.0 * r3[x] + r4[x]) * inv16;
        }
    }
    return out;
}
"""
    driver_cpp = r"""#include "halide_blur.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>

static std::vector<double> ref_blur(const std::vector<double> &img, int H, int W) {
    static const double k[5] = {1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0};
    std::vector<double> out((size_t)H * W, 0.0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double s = 0.0;
            for (int dy = -2; dy <= 2; ++dy) {
                int yy = std::max(0, std::min(H - 1, y + dy));
                for (int dx = -2; dx <= 2; ++dx) {
                    int xx = std::max(0, std::min(W - 1, x + dx));
                    s += k[dy + 2] * k[dx + 2] * img[(size_t)yy * W + xx];
                }
            }
            out[(size_t)y * W + x] = s;
        }
    }
    return out;
}

int main() {
    int cid = 1;
    std::scanf("{\"cid\":%d}", &cid);
    int H = 192, W = 192;
    std::vector<double> img((size_t)H * W);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            img[(size_t)y * W + x] = std::sin(0.13 * x + 0.07 * y + cid) + 0.5 * std::cos(0.05 * x * y);
    auto ref_v = ref_blur(img, H, W);
    auto got_v = blur5x5(img, H, W);
    double max_err = 0.0;
    if (got_v.size() != ref_v.size()) max_err = 1e9;
    else {
        for (size_t i = 0; i < ref_v.size(); ++i) {
            double e = std::fabs(got_v[i] - ref_v[i]);
            if (e > max_err) max_err = e;
        }
    }
    double t_ref = 0.0, t_cand = 0.0, sink = 0.0;
    for (int r = 0; r < 6; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        auto a = ref_blur(img, H, W);
        t_ref += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        sink += a[0];
        auto t1 = std::chrono::steady_clock::now();
        auto b = blur5x5(img, H, W);
        t_cand += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        sink += b[0];
    }
    if (sink == 1e300) std::fprintf(stderr, "%f", sink);
    double sp = t_ref / (t_cand > 1e-9 ? t_cand : 1e-9);
    bool ok = (max_err <= 1e-12);
    std::printf("{\"max_abs_err\":%.15e,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
                max_err, sp, ok ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 3, "split": "train", "lang": "cpp", "slug": "halide/Halide", "lic": "MIT",
        "exts": (".cpp", ".h"), "prefs": ("src/", "apps/blur/"),
        "subtrack": "halide_separable_schedule_cpp", "mode": "numerical_f1_specializer",
        "target_tol": 1e-12, "min_speedup": 2.5,
        "starter": {"halide_blur.h": hdr, "halide_blur.cpp": starter_cpp},
        "gold": {"halide_blur.h": hdr, "halide_blur.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "halide_blur.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["halide_blur.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["halide_blur.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Optimize `dst://halide_blur.cpp` (grounded in `halide/Halide` under `src://upstream/`) to compute the "
            "exact 5x5 binomial Gaussian blur (`[1,4,6,4,1]/16` outer product with clamped borders) using a separated "
            "two-pass schedule with branchless interior loops. Achieve `max_abs_err <= 1e-12` and >= 2.5x speedup."
        ),
        "think_design": "Factor the 25-tap 2D convolution into separable horizontal and vertical 5-tap passes with branchless interior loops.",
        "summary": "Implemented separated branchless-interior 5x5 blur schedule in `halide_blur.cpp`.",
    }


def _spec_15c_04_symengine_py() -> dict[str, Any]:
    starter_py = r'''import math

def eval_rational_and_deriv(xs: list[float]) -> list[tuple[float, float]]:
    """Evaluate f(x) = (x^4 - 1) / (x^2 + 1) + (x^3 + 3x^2 + 3x + 1) / (x + 1) and f'(x).
    Starter uses redundant expansion + slow central finite differences (inaccurate & slow).
    """
    out = []
    eps = 1e-5
    def f(x: float) -> float:
        t1 = (x**4 - 1.0) / (x**2 + 1.0)
        t2 = (x**3 + 3.0*x**2 + 3.0*x + 1.0) / (x + 1.0)
        # Redundant repeated sub-calls simulating unsimplified symbolic tree
        r = 0.0
        for k in range(1, 5):
            r += (math.sin(x * k)**2 + math.cos(x * k)**2)
        return t1 + t2 + (r - 4.0)
    for x in xs:
        val = f(x)
        der = (f(x + eps) - f(x - eps)) / (2.0 * eps)
        out.append((val, der))
    return out
'''
    gold_py = r'''def eval_rational_and_deriv(xs: list[float]) -> list[tuple[float, float]]:
    """Symbolically simplified exact evaluation:
    (x^4 - 1)/(x^2 + 1) = x^2 - 1
    (x^3 + 3x^2 + 3x + 1)/(x + 1) = (x + 1)^2 = x^2 + 2x + 1
    Sum of sin^2 + cos^2 - 4 = 0
    Therefore f(x) = 2*x^2 + 2*x and f'(x) = 4*x + 2!
    """
    return [(2.0 * x * (x + 1.0), 4.0 * x + 2.0) for x in xs]
'''
    driver_py = r'''import json, math, sys, time
from sym_kernel import eval_rational_and_deriv

def ref_slow(xs):
    out = []
    for x in xs:
        r = 0.0
        for k in range(1, 5):
            r += (math.sin(x * k)**2 + math.cos(x * k)**2)
        v = (x**4 - 1.0) / (x**2 + 1.0) + (x**3 + 3.0*x**2 + 3.0*x + 1.0) / (x + 1.0) + (r - 4.0)
        d = 4.0 * x + 2.0
        out.append((v, d))
    return out

raw = sys.stdin.read().strip()
cid = json.loads(raw)["cid"] if raw else 1
xs = [-2.3 + 0.0017 * i + 0.13 * cid for i in range(4000) if abs((-2.3 + 0.0017 * i + 0.13 * cid) + 1.0) > 0.05]

ref_v = ref_slow(xs)
got_v = eval_rational_and_deriv(xs)
max_err = 0.0
if len(got_v) != len(ref_v):
    max_err = 1e9
else:
    for (rv, rd), (gv, gd) in zip(ref_v, got_v):
        e = max(abs(rv - gv) / (1.0 + abs(rv)), abs(rd - gd) / (1.0 + abs(rd)))
        if not math.isfinite(e) or e > max_err:
            max_err = e

t_ref = 0.0
t_cand = 0.0
for _ in range(4):
    t0 = time.perf_counter()
    _ = ref_slow(xs)
    t_ref += time.perf_counter() - t0
    t1 = time.perf_counter()
    _ = eval_rational_and_deriv(xs)
    t_cand += time.perf_counter() - t1

sp = t_ref / max(t_cand, 1e-9)
ok = (max_err <= 1e-11)
print(json.dumps({"rel_residual": max_err, "speedup": round(sp, 4), "accuracy_passed": ok}))
'''
    return {
        "idx": 4, "split": "train", "lang": "python", "slug": "symengine/symengine", "lic": "MIT",
        "exts": (".cpp", ".h", ".py"), "prefs": ("symengine/",),
        "subtrack": "symengine_rational_symbolic_deriv_py", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 4.0,
        "starter": {"sym_kernel.py": starter_py},
        "gold": {"sym_kernel.py": gold_py},
        "locked_driver": {"driver.py": driver_py},
        "driver_contract": contract_py("driver.py"),
        "target_contract": contract_py("driver.py"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Symbolically simplify `dst://sym_kernel.py` (grounded in `symengine/symengine` under `src://upstream/`). "
            "Cancel rational polynomial factors, eliminate trig identities, and compute the exact analytical derivative "
            "instead of finite differences. Must satisfy `rel_residual <= 1e-11` and achieve >= 4.0x speedup."
        ),
        "think_design": "Factor (x^4-1)/(x^2+1)=x^2-1 and (x+1)^3/(x+1)=x^2+2x+1, drop zero trig residual, differentiate analytically to 4x+2.",
        "summary": "Symbolically simplified rational function and exact derivative in `sym_kernel.py`.",
    }


def _spec_15c_05_alive2_c() -> dict[str, Any]:
    hdr = r"""#ifndef ALIVE2_PEEPHOLE_H
#define ALIVE2_PEEPHOLE_H
#include <stdint.h>
uint32_t udiv_const7(uint32_t x);
uint32_t uavg_floor(uint32_t a, uint32_t b);
int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi);
int32_t sext_12bit(uint32_t x);
uint32_t abs_i32_to_u32(int32_t x);
#endif
"""
    starter_c = r"""#include "alive2_peephole.h"

uint32_t udiv_const7(uint32_t x) {
    uint32_t q = 0;
    while (x >= 7U) { x -= 7U; q++; }
    return q;
}

uint32_t uavg_floor(uint32_t a, uint32_t b) {
    // Overflows for large a + b!
    return (a + b) / 2U;
}

int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

int32_t sext_12bit(uint32_t x) {
    x &= 0xFFFU;
    if (x & 0x800U) return (int32_t)(x | 0xFFFFF000U);
    return (int32_t)x;
}

uint32_t abs_i32_to_u32(int32_t x) {
    // Signed overflow UB on INT32_MIN!
    return (uint32_t)(x < 0 ? -x : x);
}
"""
    gold_c = r"""#include "alive2_peephole.h"

uint32_t udiv_const7(uint32_t x) {
    // Exact Granlund-Montgomery magic multiplier for unsigned 32-bit div by 7
    uint64_t t = ((uint64_t)x * 0x24924925ULL) >> 32;
    return (uint32_t)((t + ((x - (uint32_t)t) >> 1)) >> 2);
}

uint32_t uavg_floor(uint32_t a, uint32_t b) {
    // Exact overflow-free SWAR average floor((a+b)/2)
    return (a & b) + ((a ^ b) >> 1);
}

int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    int32_t t = (x < lo) ? lo : x;
    return (t > hi) ? hi : t;
}

int32_t sext_12bit(uint32_t x) {
    uint32_t v = x & 0xFFFU;
    return (int32_t)((v ^ 0x800U) - 0x800U);
}

uint32_t abs_i32_to_u32(int32_t x) {
    uint32_t ux = (uint32_t)x;
    uint32_t mask = (uint32_t)(-(int32_t)(ux >> 31));
    return (ux ^ mask) - mask;
}
"""
    driver_c = r"""#include "alive2_peephole.h"
#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t slow_udiv7(uint32_t x) {
    uint32_t q = 0;
    while (x >= 7U) { x -= 7U; q++; }
    return q;
}

int main(void) {
    int cid = 1;
    scanf("{\"cid\":%d}", &cid);
    int errs = 0;
    // Exhaustive edge vectors including INT32_MIN, INT32_MAX, UINT32_MAX
    uint32_t uedges[12] = {0U, 1U, 6U, 7U, 8U, 49U, 1000U, 0x7fffffffU, 0x80000000U, 0xfffffff8U, 0xfffffffeU, 0xffffffffU};
    for (int i = 0; i < 12; ++i) {
        uint32_t x = uedges[i];
        if (udiv_const7(x) != x / 7U) errs++;
        for (int j = 0; j < 12; ++j) {
            uint32_t y = uedges[j];
            uint32_t ref_avg = (uint32_t)(((uint64_t)x + (uint64_t)y) >> 1);
            if (uavg_floor(x, y) != ref_avg) errs++;
        }
    }
    int32_t iedges[8] = {INT32_MIN, INT32_MIN + 1, -1000, -1, 0, 1, 1000, INT32_MAX};
    for (int i = 0; i < 8; ++i) {
        int32_t v = iedges[i];
        uint32_t ref_abs = (v == INT32_MIN) ? 0x80000000U : (uint32_t)(v < 0 ? -v : v);
        if (abs_i32_to_u32(v) != ref_abs) errs++;
        int32_t ref_cl = (v < -500) ? -500 : ((v > 500) ? 500 : v);
        if (clamp_i32(v, -500, 500) != ref_cl) errs++;
    }
    for (uint32_t b = 0; b < 4096U; ++b) {
        int32_t ref_s = (b & 0x800U) ? (int32_t)(b | 0xFFFFF000U) : (int32_t)b;
        if (sext_12bit(b | (0xABC000U)) != ref_s) errs++;
    }
    // Paired benchmark on udiv_const7 + uavg_floor + abs
    double t_ref = 0.0, t_cand = 0.0;
    volatile uint32_t sink = 0;
    for (int round = 0; round < 2; ++round) {
        double t0 = now_sec();
        uint32_t acc = 0;
        for (uint32_t i = 0; i < 12000U; ++i) {
            uint32_t v = (i * 13U + (uint32_t)cid * 17U) & 0x3FFFU;
            acc ^= slow_udiv7(v);
        }
        t_ref += now_sec() - t0;
        sink ^= acc;

        t0 = now_sec();
        acc = 0;
        for (uint32_t i = 0; i < 12000U; ++i) {
            uint32_t v = (i * 13U + (uint32_t)cid * 17U) & 0x3FFFU;
            acc ^= udiv_const7(v);
        }
        t_cand += now_sec() - t0;
        sink ^= acc;
    }
    double sp = t_ref / (t_cand > 1e-9 ? t_cand : 1e-9);
    printf("{\"max_abs_err\":%.1f,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
           (double)errs, sp, (errs == 0) ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 5, "split": "dev", "lang": "c", "slug": "AliveToolkit/alive2", "lic": "MIT",
        "exts": (".cpp", ".h"), "prefs": ("ir/", "smt/", "tv/"),
        "subtrack": "alive2_instcombine_ubfree_c", "mode": "numerical_f1_specializer",
        "target_tol": 1e-12, "min_speedup": 4.0,
        "starter": {"alive2_peephole.h": hdr, "alive2_peephole.c": starter_c},
        "gold": {"alive2_peephole.h": hdr, "alive2_peephole.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "alive2_peephole.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["alive2_peephole.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["alive2_peephole.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Synthesize UB-free, overflow-safe, branchless InstCombine equivalents in `dst://alive2_peephole.c` "
            "(grounded in `AliveToolkit/alive2` under `src://upstream/`) for `udiv_const7`, `uavg_floor`, "
            "`clamp_i32`, `sext_12bit`, and `abs_i32_to_u32`. Must pass all exhaustive edge cases including "
            "`INT32_MIN` and `UINT32_MAX` with zero errors and achieve >= 4.0x speedup."
        ),
        "think_design": "Use magic-multiplier unsigned div-by-7, SWAR overflow-free average, branchless 12-bit sign extension, and UB-free unsigned abs.",
        "summary": "Implemented UB-free branchless InstCombine peephole equivalents in `alive2_peephole.c`.",
    }


def _spec_15c_06_egglog_rust() -> dict[str, Any]:
    starter_rs = r"""pub fn contract_chain(a: &[f64], b: &[f64], v: &[f64], n: usize) -> (Vec<f64>, f64) {
    // Naive O(N^3) contraction: explicitly materializes M = A * B first, then computes M*v and trace(A^T * M)
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a[i * n + k] * b[k * n + j];
            }
            m[i * n + j] = s;
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += m[i * n + j] * v[j];
        }
        y[i] = s;
    }
    // trace(v * v^T * M) = v^T * M * v, naively computed via outer product O = v*v^T and full O*M
    let mut tr = 0.0;
    for i in 0..n {
        for j in 0..n {
            tr += (v[i] * v[j]) * m[j * n + i];
        }
    }
    (y, tr)
}
"""
    gold_rs = r"""pub fn contract_chain(a: &[f64], b: &[f64], v: &[f64], n: usize) -> (Vec<f64>, f64) {
    // E-graph reassociation: (A * B) * v == A * (B * v) in O(N^2),
    // and trace((v * v^T) * (A * B)) == v^T * (A * (B * v)) == dot(v, y) in O(N)!
    let mut bv = vec![0.0f64; n];
    for i in 0..n {
        let row = &b[i * n..(i + 1) * n];
        let mut s = 0.0;
        for j in 0..n {
            s += row[j] * v[j];
        }
        bv[i] = s;
    }
    let mut y = vec![0.0f64; n];
    let mut tr = 0.0;
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut s = 0.0;
        for k in 0..n {
            s += row[k] * bv[k];
        }
        y[i] = s;
        tr += v[i] * s;
    }
    (y, tr)
}
"""
    driver_rs = r"""mod kernel;
use std::io::Read;
use std::time::Instant;

fn ref_contract(a: &[f64], b: &[f64], v: &[f64], n: usize) -> (Vec<f64>, f64) {
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n { s += a[i * n + k] * b[k * n + j]; }
            m[i * n + j] = s;
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n { s += m[i * n + j] * v[j]; }
        y[i] = s;
    }
    let mut tr = 0.0;
    for i in 0..n {
        for j in 0..n { tr += (v[i] * v[j]) * m[j * n + i]; }
    }
    (y, tr)
}

fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let cid: usize = s.split(':').nth(1).and_then(|t| t.trim().trim_end_matches('}').parse().ok()).unwrap_or(1);
    let n = 112usize;
    let mut a = vec![0.0f64; n * n];
    let mut b = vec![0.0f64; n * n];
    let mut v = vec![0.0f64; n];
    for i in 0..n {
        v[i] = ((i as f64) * 0.17 + cid as f64).sin();
        for j in 0..n {
            a[i * n + j] = ((i * 7 + j * 3 + cid) as f64 * 0.11).cos() * 0.2;
            b[i * n + j] = ((i * 5 + j * 11 + cid) as f64 * 0.09).sin() * 0.2;
        }
    }
    let (ry, rtr) = ref_contract(&a, &b, &v, n);
    let (gy, gtr) = kernel::contract_chain(&a, &b, &v, n);
    let mut max_err = (rtr - gtr).abs() / (1.0 + rtr.abs());
    if gy.len() != ry.len() { max_err = 1e9; }
    else {
        for (&x, &y) in ry.iter().zip(gy.iter()) {
            let e = (x - y).abs() / (1.0 + x.abs());
            if e > max_err { max_err = e; }
        }
    }
    let mut t_ref = 0.0f64;
    let mut t_cand = 0.0f64;
    let mut sink = 0.0f64;
    for _ in 0..6 {
        let t0 = Instant::now();
        let (_, tr0) = ref_contract(&a, &b, &v, n);
        t_ref += t0.elapsed().as_secs_f64();
        sink += tr0;
        let t1 = Instant::now();
        let (_, tr1) = kernel::contract_chain(&a, &b, &v, n);
        t_cand += t1.elapsed().as_secs_f64();
        sink += tr1;
    }
    if sink == 1e300 { eprintln!("{}", sink); }
    let sp = t_ref / t_cand.max(1e-9);
    let ok = max_err <= 1e-11;
    println!("{{\"rel_residual\":{:.15e},\"speedup\":{:.4},\"accuracy_passed\":{}}}",
             max_err, sp, if ok { "true" } else { "false" });
}
"""
    return {
        "idx": 6, "split": "dev", "lang": "rust", "slug": "egraphs-good/egglog", "lic": "MIT",
        "exts": (".rs",), "prefs": ("src/",),
        "subtrack": "egglog_tensor_contraction_reassoc_rs", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 5.0,
        "starter": {"kernel.rs": starter_rs},
        "gold": {"kernel.rs": gold_rs},
        "locked_driver": {"main.rs": driver_rs},
        "driver_contract": contract_rust("main.rs"),
        "target_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Rewrite `dst://kernel.rs` (grounded in `egraphs-good/egglog` under `src://upstream/`) to eliminate the "
            "unnecessary cubic intermediate matrix contraction using associative tensor & cyclic-trace identities. "
            "Must preserve `rel_residual <= 1e-11` and achieve >= 5.0x speedup."
        ),
        "think_design": "Reassociate (A*B)*v -> A*(B*v) in O(N^2) and trace((v v^T)(A B)) -> dot(v, y) in O(N).",
        "summary": "Reassociated tensor contraction & cyclic trace in `kernel.rs`.",
    }


# =============================================================================
# TRACK 15E SPECS (6 repos: 4 train / 2 dev, 100% UNHINTED NumericalOptLoopEnv)
# =============================================================================

def _spec_15e_01_polybench_2mm_c() -> dict[str, Any]:
    hdr = r"""#ifndef POLY_2MM_H
#define POLY_2MM_H
void kernel_2mm(int ni, int nj, int nk, int nl,
                double alpha, double beta,
                const double *A, const double *B, const double *C, double *D);
#endif
"""
    starter_c = r"""#include "poly_2mm.h"
#include <stdlib.h>

void kernel_2mm(int ni, int nj, int nk, int nl,
                double alpha, double beta,
                const double *A, const double *B, const double *C, double *D) {
    double *tmp = (double *)calloc((size_t)ni * nj, sizeof(double));
    for (int i = 0; i < ni; ++i) {
        for (int j = 0; j < nj; ++j) {
            double s = 0.0;
            for (int k = 0; k < nk; ++k) {
                s += alpha * A[i * nk + k] * B[k * nj + j];
            }
            tmp[i * nj + j] = s;
        }
    }
    for (int i = 0; i < ni; ++i) {
        for (int l = 0; l < nl; ++l) {
            double s = beta * D[i * nl + l];
            for (int j = 0; j < nj; ++j) {
                s += tmp[i * nj + j] * C[j * nl + l];
            }
            D[i * nl + l] = s;
        }
    }
    free(tmp);
}
"""
    gold_c = r"""#include "poly_2mm.h"
#include <stdlib.h>

void kernel_2mm(int ni, int nj, int nk, int nl,
                double alpha, double beta,
                const double *A, const double *B, const double *C, double *D) {
    /* When nl << ni, contract BC = B * C (nk x nl) first, then D = alpha * A * BC + beta * D */
    double *bc = (double *)calloc((size_t)nk * nl, sizeof(double));
    for (int k = 0; k < nk; ++k) {
        const double *brow = B + (size_t)k * nj;
        double *bcrow = bc + (size_t)k * nl;
        for (int j = 0; j < nj; ++j) {
            double bkj = alpha * brow[j];
            const double *crow = C + (size_t)j * nl;
            for (int l = 0; l < nl; ++l) {
                bcrow[l] += bkj * crow[l];
            }
        }
    }
    for (int i = 0; i < ni; ++i) {
        const double *arow = A + (size_t)i * nk;
        double *drow = D + (size_t)i * nl;
        for (int l = 0; l < nl; ++l) drow[l] *= beta;
        for (int k = 0; k < nk; ++k) {
            double aik = arow[k];
            const double *bcrow = bc + (size_t)k * nl;
            for (int l = 0; l < nl; ++l) {
                drow[l] += aik * bcrow[l];
            }
        }
    }
    free(bc);
}
"""
    driver_c = r"""#include "poly_2mm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ref_2mm(int ni, int nj, int nk, int nl,
                    double alpha, double beta,
                    const double *A, const double *B, const double *C, double *D) {
    double *tmp = (double *)calloc((size_t)ni * nj, sizeof(double));
    for (int i = 0; i < ni; ++i)
        for (int j = 0; j < nj; ++j) {
            double s = 0.0;
            for (int k = 0; k < nk; ++k) s += alpha * A[i * nk + k] * B[k * nj + j];
            tmp[i * nj + j] = s;
        }
    for (int i = 0; i < ni; ++i)
        for (int l = 0; l < nl; ++l) {
            double s = beta * D[i * nl + l];
            for (int j = 0; j < nj; ++j) s += tmp[i * nj + j] * C[j * nl + l];
            D[i * nl + l] = s;
        }
    free(tmp);
}

int main(void) {
    int cid = 1;
    scanf("{\"cid\":%d}", &cid);
    int ni = 128, nj = 128, nk = 128, nl = 6;
    double alpha = 1.5, beta = 1.2;
    double *A = malloc((size_t)ni * nk * sizeof(double));
    double *B = malloc((size_t)nk * nj * sizeof(double));
    double *C = malloc((size_t)nj * nl * sizeof(double));
    double *D0 = malloc((size_t)ni * nl * sizeof(double));
    double *Dref = malloc((size_t)ni * nl * sizeof(double));
    double *Dgot = malloc((size_t)ni * nl * sizeof(double));
    for (int i = 0; i < ni * nk; ++i) A[i] = sin(0.01 * i + cid) * 0.5;
    for (int i = 0; i < nk * nj; ++i) B[i] = cos(0.013 * i - cid) * 0.5;
    for (int i = 0; i < nj * nl; ++i) C[i] = sin(0.02 * i + 2 * cid) * 0.5;
    for (int i = 0; i < ni * nl; ++i) D0[i] = Dref[i] = Dgot[i] = 0.1 * ((i % 7) - 3);

    ref_2mm(ni, nj, nk, nl, alpha, beta, A, B, C, Dref);
    kernel_2mm(ni, nj, nk, nl, alpha, beta, A, B, C, Dgot);
    double max_err = 0.0;
    for (int i = 0; i < ni * nl; ++i) {
        double e = fabs(Dgot[i] - Dref[i]) / (1.0 + fabs(Dref[i]));
        if (e > max_err) max_err = e;
    }
    double t_ref = 0.0, t_cand = 0.0;
    for (int r = 0; r < 6; ++r) {
        for (int i = 0; i < ni * nl; ++i) Dref[i] = D0[i];
        double t0 = now_sec();
        ref_2mm(ni, nj, nk, nl, alpha, beta, A, B, C, Dref);
        t_ref += now_sec() - t0;
        for (int i = 0; i < ni * nl; ++i) Dgot[i] = D0[i];
        t0 = now_sec();
        kernel_2mm(ni, nj, nk, nl, alpha, beta, A, B, C, Dgot);
        t_cand += now_sec() - t0;
    }
    double sp = t_ref / (t_cand > 1e-9 ? t_cand : 1e-9);
    printf("{\"rel_residual\":%.15e,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
           max_err, sp, (max_err <= 1e-11) ? "true" : "false");
    free(A); free(B); free(C); free(D0); free(Dref); free(Dgot);
    return 0;
}
"""
    return {
        "idx": 1, "split": "train", "lang": "c",
        "slug": "MatthiasJReisinger/PolyBenchC-4.2.1", "lic": "MIT",
        "exts": (".c", ".h"), "prefs": ("linear-algebra/kernels/2mm/", "linear-algebra/kernels/gemm/"),
        "subtrack": "polybench_2mm_kernel_c", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 4.0,
        "starter": {"poly_2mm.h": hdr, "poly_2mm.c": starter_c},
        "gold": {"poly_2mm.h": hdr, "poly_2mm.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "poly_2mm.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["poly_2mm.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["poly_2mm.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Optimize `dst://poly_2mm.c` (grounded in `MatthiasJReisinger/PolyBenchC-4.2.1` under `src://upstream/`) "
            "computing `D = alpha * A * B * C + beta * D` for rectangular dimensions `(ni, nj, nk, nl)`. "
            "Keep `dst://poly_2mm.h` intact, satisfy `rel_residual <= 1e-11`, and beat the baseline by >= 4.0x wall-clock speedup."
        ),
        "think_design": "Exploit rectangular chain dimensions by computing B*C first and streaming contiguous inner loops.",
        "summary": "Optimized `kernel_2mm` in `poly_2mm.c`.",
    }


def _spec_15e_02_openblas_dtrsm_c() -> dict[str, Any]:
    hdr = r"""#ifndef OPENBLAS_TRSM_H
#define OPENBLAS_TRSM_H
void solve_lower_multi_rhs(int n, int nrhs, const double *L, const double *B, double *X);
#endif
"""
    starter_c = r"""#include "openblas_trsm.h"
#include <stdlib.h>

void solve_lower_multi_rhs(int n, int nrhs, const double *L, const double *B, double *X) {
    /* Baseline: dense Gauss-Jordan inversion of full matrix followed by dense multiply */
    double *aug = (double *)calloc((size_t)n * (2 * n), sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug[i * (2 * n) + j] = (j <= i) ? L[i * n + j] : 0.0;
        aug[i * (2 * n) + (n + i)] = 1.0;
    }
    for (int col = 0; col < n; ++col) {
        double piv = aug[col * (2 * n) + col];
        for (int j = 0; j < 2 * n; ++j) aug[col * (2 * n) + j] /= piv;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = aug[r * (2 * n) + col];
            if (f == 0.0) continue;
            for (int j = 0; j < 2 * n; ++j) aug[r * (2 * n) + j] -= f * aug[col * (2 * n) + j];
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int r = 0; r < nrhs; ++r) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += aug[i * (2 * n) + (n + k)] * B[k * nrhs + r];
            X[i * nrhs + r] = s;
        }
    }
    free(aug);
}
"""
    gold_c = r"""#include "openblas_trsm.h"
#include <stddef.h>

void solve_lower_multi_rhs(int n, int nrhs, const double *L, const double *B, double *X) {
    for (int i = 0; i < n; ++i) {
        const double *lrow = L + (size_t)i * n;
        double *xrow = X + (size_t)i * nrhs;
        const double *brow = B + (size_t)i * nrhs;
        for (int r = 0; r < nrhs; ++r) xrow[r] = brow[r];
        for (int k = 0; k < i; ++k) {
            double lik = lrow[k];
            const double *xk = X + (size_t)k * nrhs;
            for (int r = 0; r < nrhs; ++r) xrow[r] -= lik * xk[r];
        }
        double invd = 1.0 / lrow[i];
        for (int r = 0; r < nrhs; ++r) xrow[r] *= invd;
    }
}
"""
    driver_c = r"""#include "openblas_trsm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ref_slow(int n, int nrhs, const double *L, const double *B, double *X) {
    double *aug = (double *)calloc((size_t)n * (2 * n), sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug[i * (2 * n) + j] = (j <= i) ? L[i * n + j] : 0.0;
        aug[i * (2 * n) + (n + i)] = 1.0;
    }
    for (int col = 0; col < n; ++col) {
        double piv = aug[col * (2 * n) + col];
        for (int j = 0; j < 2 * n; ++j) aug[col * (2 * n) + j] /= piv;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = aug[r * (2 * n) + col];
            if (f == 0.0) continue;
            for (int j = 0; j < 2 * n; ++j) aug[r * (2 * n) + j] -= f * aug[col * (2 * n) + j];
        }
    }
    for (int i = 0; i < n; ++i)
        for (int r = 0; r < nrhs; ++r) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += aug[i * (2 * n) + (n + k)] * B[k * nrhs + r];
            X[i * nrhs + r] = s;
        }
    free(aug);
}

int main(void) {
    int cid = 1;
    scanf("{\"cid\":%d}", &cid);
    int n = 128, nrhs = 16;
    double *L = calloc((size_t)n * n, sizeof(double));
    double *B = malloc((size_t)n * nrhs * sizeof(double));
    double *Xref = malloc((size_t)n * nrhs * sizeof(double));
    double *Xgot = malloc((size_t)n * nrhs * sizeof(double));
    for (int i = 0; i < n; ++i) {
        L[i * n + i] = 3.0 + 0.01 * ((i + cid) % 13);
        for (int j = 0; j < i; ++j) L[i * n + j] = 0.02 * sin(0.1 * i - 0.07 * j + cid);
    }
    for (int i = 0; i < n * nrhs; ++i) B[i] = cos(0.05 * i + cid);
    ref_slow(n, nrhs, L, B, Xref);
    solve_lower_multi_rhs(n, nrhs, L, B, Xgot);
    double res2 = 0.0, b2 = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int r = 0; r < nrhs; ++r) {
            double lx = 0.0;
            for (int k = 0; k <= i; ++k) lx += L[i * n + k] * Xgot[k * nrhs + r];
            double diff = lx - B[i * nrhs + r];
            res2 += diff * diff;
            b2 += B[i * nrhs + r] * B[i * nrhs + r];
        }
    }
    double rel = sqrt(res2 / (b2 > 1e-30 ? b2 : 1.0));
    double t_ref = 0.0, t_cand = 0.0;
    for (int rep = 0; rep < 4; ++rep) {
        double t0 = now_sec();
        ref_slow(n, nrhs, L, B, Xref);
        t_ref += now_sec() - t0;
        t0 = now_sec();
        solve_lower_multi_rhs(n, nrhs, L, B, Xgot);
        t_cand += now_sec() - t0;
    }
    double sp = t_ref / (t_cand > 1e-9 ? t_cand : 1e-9);
    printf("{\"rel_residual\":%.15e,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
           rel, sp, (rel <= 1e-11) ? "true" : "false");
    free(L); free(B); free(Xref); free(Xgot);
    return 0;
}
"""
    return {
        "idx": 2, "split": "train", "lang": "c",
        "slug": "OpenMathLib/OpenBLAS", "lic": "BSD-3-Clause",
        "exts": (".c", ".h"), "prefs": ("driver/level3/", "kernel/generic/"),
        "subtrack": "openblas_dtrsm_lower_c", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 5.0,
        "starter": {"openblas_trsm.h": hdr, "openblas_trsm.c": starter_c},
        "gold": {"openblas_trsm.h": hdr, "openblas_trsm.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "openblas_trsm.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["openblas_trsm.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["openblas_trsm.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Optimize `dst://openblas_trsm.c` (grounded in `OpenMathLib/OpenBLAS` under `src://upstream/`) solving "
            "`L * X = B` for a nonsingular lower-triangular matrix `L (n x n)` and multi-RHS matrix `B (n x nrhs)`. "
            "Keep `dst://openblas_trsm.h` intact, satisfy `rel_residual <= 1e-11`, and achieve >= 5.0x speedup over baseline."
        ),
        "think_design": "Replace dense inversion with direct row-major forward substitution over all RHS columns simultaneously.",
        "summary": "Optimized lower-triangular multi-RHS solve in `openblas_trsm.c`.",
    }


def _spec_15e_03_highway_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef HWY_COSINE_H
#define HWY_COSINE_H
#include <vector>
std::vector<double> softmax_cosine_gram(const std::vector<double> &X, int B, int D);
#endif
"""
    starter_cpp = r"""#include "hwy_cosine.h"
#include <cmath>

static double row_softmax_val(const std::vector<double> &X, int r, int j, int D) {
    double mx = X[(size_t)r * D];
    for (int d = 1; d < D; ++d) if (X[(size_t)r * D + d] > mx) mx = X[(size_t)r * D + d];
    double s = 0.0;
    for (int d = 0; d < D; ++d) s += std::exp(X[(size_t)r * D + d] - mx);
    return std::exp(X[(size_t)r * D + j] - mx) / s;
}

std::vector<double> softmax_cosine_gram(const std::vector<double> &X, int B, int D) {
    std::vector<double> G((size_t)B * B, 0.0);
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < B; ++j) {
            double dot = 0.0, ni = 0.0, nj = 0.0;
            for (int d = 0; d < D; ++d) {
                double pi = row_softmax_val(X, i, d, D);
                double pj = row_softmax_val(X, j, d, D);
                dot += pi * pj;
                ni += pi * pi;
                nj += pj * pj;
            }
            G[(size_t)i * B + j] = dot / (std::sqrt(ni) * std::sqrt(nj));
        }
    }
    return G;
}
"""
    gold_cpp = r"""#include "hwy_cosine.h"
#include <cmath>

std::vector<double> softmax_cosine_gram(const std::vector<double> &X, int B, int D) {
    std::vector<double> P((size_t)B * D, 0.0);
    for (int i = 0; i < B; ++i) {
        const double *xrow = X.data() + (size_t)i * D;
        double *prow = P.data() + (size_t)i * D;
        double mx = xrow[0];
        for (int d = 1; d < D; ++d) if (xrow[d] > mx) mx = xrow[d];
        double s = 0.0;
        for (int d = 0; d < D; ++d) {
            double e = std::exp(xrow[d] - mx);
            prow[d] = e;
            s += e;
        }
        double inv_s = 1.0 / s;
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) {
            prow[d] *= inv_s;
            n2 += prow[d] * prow[d];
        }
        double inv_n = 1.0 / std::sqrt(n2);
        for (int d = 0; d < D; ++d) prow[d] *= inv_n;
    }
    std::vector<double> G((size_t)B * B, 0.0);
    for (int i = 0; i < B; ++i) {
        const double *pi = P.data() + (size_t)i * D;
        G[(size_t)i * B + i] = 1.0;
        for (int j = i + 1; j < B; ++j) {
            const double *pj = P.data() + (size_t)j * D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += pi[d] * pj[d];
            G[(size_t)i * B + j] = dot;
            G[(size_t)j * B + i] = dot;
        }
    }
    return G;
}
"""
    driver_cpp = r"""#include "hwy_cosine.h"
#include <cmath>
#include <cstdio>
#include <chrono>

static std::vector<double> ref_slow(const std::vector<double> &X, int B, int D) {
    std::vector<double> G((size_t)B * B, 0.0);
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < B; ++j) {
            double dot = 0.0, ni = 0.0, nj = 0.0;
            for (int d = 0; d < D; ++d) {
                double mxi = X[(size_t)i * D], mxj = X[(size_t)j * D];
                for (int k = 1; k < D; ++k) {
                    if (X[(size_t)i * D + k] > mxi) mxi = X[(size_t)i * D + k];
                    if (X[(size_t)j * D + k] > mxj) mxj = X[(size_t)j * D + k];
                }
                double si = 0.0, sj = 0.0;
                for (int k = 0; k < D; ++k) {
                    si += std::exp(X[(size_t)i * D + k] - mxi);
                    sj += std::exp(X[(size_t)j * D + k] - mxj);
                }
                double pi = std::exp(X[(size_t)i * D + d] - mxi) / si;
                double pj = std::exp(X[(size_t)j * D + d] - mxj) / sj;
                dot += pi * pj; ni += pi * pi; nj += pj * pj;
            }
            G[(size_t)i * B + j] = dot / (std::sqrt(ni) * std::sqrt(nj));
        }
    }
    return G;
}

int main() {
    int cid = 1;
    std::scanf("{\"cid\":%d}", &cid);
    int B = 24, D = 32;
    std::vector<double> X((size_t)B * D);
    for (int i = 0; i < B * D; ++i) X[i] = std::sin(0.11 * i + cid) * 1.5;
    double t0 = 0.0, t1 = 0.0;
    auto s0 = std::chrono::steady_clock::now();
    auto R = ref_slow(X, B, D);
    t0 = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
    auto s1 = std::chrono::steady_clock::now();
    auto G = softmax_cosine_gram(X, B, D);
    t1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - s1).count();
    double max_err = 0.0;
    if (G.size() != R.size()) max_err = 1e9;
    else for (size_t i = 0; i < R.size(); ++i) {
        double e = std::fabs(G[i] - R[i]);
        if (e > max_err) max_err = e;
    }
    double sp = t0 / (t1 > 1e-9 ? t1 : 1e-9);
    std::printf("{\"max_abs_err\":%.15e,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
                max_err, sp, (max_err <= 1e-11) ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 3, "split": "train", "lang": "cpp",
        "slug": "google/highway", "lic": "Apache-2.0",
        "exts": (".h", ".cc"), "prefs": ("hwy/contrib/dot/", "hwy/contrib/math/", "hwy/"),
        "subtrack": "highway_softmax_cosine_gram_cpp", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 5.0,
        "starter": {"hwy_cosine.h": hdr, "hwy_cosine.cpp": starter_cpp},
        "gold": {"hwy_cosine.h": hdr, "hwy_cosine.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "hwy_cosine.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["hwy_cosine.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["hwy_cosine.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Optimize `dst://hwy_cosine.cpp` (grounded in `google/highway` under `src://upstream/`) computing the "
            "pairwise cosine similarity Gram matrix of row-wise softmax probability vectors for an input matrix `X (B x D)`. "
            "Keep `dst://hwy_cosine.h` intact, maintain `max_abs_err <= 1e-11`, and beat baseline by >= 5.0x speedup."
        ),
        "think_design": "Precompute row-normalized softmax vectors once in O(B*D) and exploit Gram symmetry for O(B^2*D/2) dot products.",
        "summary": "Optimized softmax cosine Gram matrix computation in `hwy_cosine.cpp`.",
    }


def _spec_15e_04_sleef_exp_c() -> dict[str, Any]:
    hdr = r"""#ifndef SLEEF_EXP_H
#define SLEEF_EXP_H
void batch_exp(int n, const double *x, double *y);
#endif
"""
    starter_c = r"""#include "sleef_exp.h"
#include <math.h>

void batch_exp(int n, const double *x, double *y) {
    /* Baseline: high-order naive Taylor series without range reduction */
    for (int i = 0; i < n; ++i) {
        double v = x[i];
        double sum = 1.0, term = 1.0;
        for (int k = 1; k <= 60; ++k) {
            term *= v / (double)k;
            sum += term;
        }
        y[i] = sum;
    }
}
"""
    gold_c = r"""#include "sleef_exp.h"
#include <math.h>

void batch_exp(int n, const double *x, double *y) {
    const double INV_LN2 = 1.44269504088896340736;
    const double LN2_HI  = 0.69314718036912381649;
    const double LN2_LO  = 1.90821492927058770002e-10;
    for (int i = 0; i < n; ++i) {
        double v = x[i];
        double kd = floor(v * INV_LN2 + 0.5);
        int k = (int)kd;
        double r = (v - kd * LN2_HI) - kd * LN2_LO;
        /* Degree-11 polynomial on |r| <= ln(2)/2 ~= 0.3466 achieves < 1e-15 rel error */
        double p = 1.0 / 39916800.0;
        p = p * r + 1.0 / 3628800.0;
        p = p * r + 1.0 / 362880.0;
        p = p * r + 1.0 / 40320.0;
        p = p * r + 1.0 / 5040.0;
        p = p * r + 1.0 / 720.0;
        p = p * r + 1.0 / 120.0;
        p = p * r + 1.0 / 24.0;
        p = p * r + 1.0 / 6.0;
        p = p * r + 0.5;
        p = p * r + 1.0;
        p = p * r + 1.0;
        y[i] = ldexp(p, k);
    }
}
"""
    driver_c = r"""#include "sleef_exp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ref_slow(int n, const double *x, double *y) {
    for (int i = 0; i < n; ++i) {
        double v = x[i];
        double sum = 1.0, term = 1.0;
        for (int k = 1; k <= 60; ++k) {
            term *= v / (double)k;
            sum += term;
        }
        y[i] = sum;
    }
}

int main(void) {
    int cid = 1;
    scanf("{\"cid\":%d}", &cid);
    int n = 16384;
    double *x = malloc((size_t)n * sizeof(double));
    double *y = malloc((size_t)n * sizeof(double));
    double *yslow = malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        x[i] = -12.0 + 24.0 * ((double)i / (double)(n - 1)) + 0.03 * cid;
    }
    batch_exp(n, x, y);
    double max_rel = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = exp(x[i]);
        double e = fabs(y[i] - r) / (r > 1e-300 ? r : 1.0);
        if (!isfinite(e) || e > max_rel) max_rel = e;
    }
    double t_ref = 0.0, t_cand = 0.0;
    volatile double sink = 0.0;
    for (int rep = 0; rep < 4; ++rep) {
        double t0 = now_sec();
        ref_slow(n, x, yslow);
        t_ref += now_sec() - t0;
        sink += yslow[0];
        t0 = now_sec();
        batch_exp(n, x, y);
        t_cand += now_sec() - t0;
        sink += y[0];
    }
    double sp = t_ref / (t_cand > 1e-9 ? t_cand : 1e-9);
    printf("{\"rel_residual\":%.15e,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
           max_rel, sp, (max_rel <= 1e-12) ? "true" : "false");
    free(x); free(y); free(yslow);
    return 0;
}
"""
    return {
        "idx": 4, "split": "train", "lang": "c",
        "slug": "shibatch/sleef", "lic": "BSL-1.0",
        "exts": (".c", ".h"), "prefs": ("src/libm/", "src/common/"),
        "subtrack": "sleef_batch_exp_c", "mode": "numerical_f1_specializer",
        "target_tol": 1e-12, "min_speedup": 3.0,
        "starter": {"sleef_exp.h": hdr, "sleef_exp.c": starter_c},
        "gold": {"sleef_exp.h": hdr, "sleef_exp.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "sleef_exp.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["sleef_exp.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["sleef_exp.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Optimize `dst://sleef_exp.c` (grounded in `shibatch/sleef` under `src://upstream/`) evaluating "
            "`y[i] = exp(x[i])` over `[-12, 12]` with relative error `<= 1e-12` across all points and >= 3.0x speedup "
            "over the baseline. Keep `dst://sleef_exp.h` intact."
        ),
        "think_design": "Reduce x mod ln(2) into [-ln(2)/2, ln(2)/2] with split high/low constants, evaluate compact polynomial, and scale via ldexp.",
        "summary": "Implemented range-reduced fast accurate `batch_exp` in `sleef_exp.c`.",
    }


def _spec_15e_05_libflame_banded_chol_c() -> dict[str, Any]:
    hdr = r"""#ifndef LIBFLAME_BAND_H
#define LIBFLAME_BAND_H
void solve_banded_spd(int n, int bw, const double *A, const double *b, double *x);
#endif
"""
    starter_c = r"""#include "libflame_band.h"
#include <math.h>
#include <stdlib.h>

void solve_banded_spd(int n, int bw, const double *A, const double *b, double *x) {
    (void)bw;
    /* Baseline: dense O(n^3) Cholesky ignoring banded zero structure */
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = (i == j) ? sqrt(s) : s / L[j * n + j];
        }
    }
    double *y = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    free(L); free(y);
}
"""
    gold_c = r"""#include "libflame_band.h"
#include <math.h>
#include <stdlib.h>

void solve_banded_spd(int n, int bw, const double *A, const double *b, double *x) {
    /* Banded Cholesky: L[i, j] stored in compact (n x (bw+1)) where col = i - j in [0..bw] */
    int stride = bw + 1;
    double *Lb = (double *)calloc((size_t)n * stride, sizeof(double));
    for (int i = 0; i < n; ++i) {
        int j0 = (i - bw > 0) ? (i - bw) : 0;
        for (int j = j0; j <= i; ++j) {
            double s = A[(size_t)i * n + j];
            int k0 = (i - bw > 0) ? (i - bw) : 0;
            for (int k = k0; k < j; ++k) {
                s -= Lb[(size_t)i * stride + (i - k)] * Lb[(size_t)j * stride + (j - k)];
            }
            if (i == j) {
                Lb[(size_t)i * stride + 0] = sqrt(s);
            } else {
                Lb[(size_t)i * stride + (i - j)] = s / Lb[(size_t)j * stride + 0];
            }
        }
    }
    double *y = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        int k0 = (i - bw > 0) ? (i - bw) : 0;
        for (int k = k0; k < i; ++k) s -= Lb[(size_t)i * stride + (i - k)] * y[k];
        y[i] = s / Lb[(size_t)i * stride + 0];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        int k1 = (i + bw < n - 1) ? (i + bw) : (n - 1);
        for (int k = i + 1; k <= k1; ++k) s -= Lb[(size_t)k * stride + (k - i)] * x[k];
        x[i] = s / Lb[(size_t)i * stride + 0];
    }
    free(Lb); free(y);
}
"""
    driver_c = r"""#include "libflame_band.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ref_slow(int n, const double *A, const double *b, double *x) {
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = (i == j) ? sqrt(s) : s / L[j * n + j];
        }
    double *y = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    free(L); free(y);
}

int main(void) {
    int cid = 1;
    scanf("{\"cid\":%d}", &cid);
    int n = 224, bw = 6;
    double *A = calloc((size_t)n * n, sizeof(double));
    double *b = malloc((size_t)n * sizeof(double));
    double *xref = malloc((size_t)n * sizeof(double));
    double *xgot = malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        A[i * n + i] = 10.0 + 0.1 * ((i + cid) % 9);
        for (int d = 1; d <= bw && i + d < n; ++d) {
            double v = 0.25 * cos(0.3 * i + d + cid) / (double)d;
            A[i * n + (i + d)] = v;
            A[(i + d) * n + i] = v;
        }
        b[i] = sin(0.17 * i + cid);
    }
    solve_banded_spd(n, bw, A, b, xgot);
    double r2 = 0.0, b2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double ax = 0.0;
        int j0 = (i - bw > 0) ? i - bw : 0;
        int j1 = (i + bw < n - 1) ? i + bw : n - 1;
        for (int j = j0; j <= j1; ++j) ax += A[i * n + j] * xgot[j];
        double diff = ax - b[i];
        r2 += diff * diff; b2 += b[i] * b[i];
    }
    double rel = sqrt(r2 / (b2 > 1e-30 ? b2 : 1.0));
    double t_ref = 0.0, t_cand = 0.0;
    for (int rep = 0; rep < 3; ++rep) {
        double t0 = now_sec();
        ref_slow(n, A, b, xref);
        t_ref += now_sec() - t0;
        t0 = now_sec();
        solve_banded_spd(n, bw, A, b, xgot);
        t_cand += now_sec() - t0;
    }
    double sp = t_ref / (t_cand > 1e-9 ? t_cand : 1e-9);
    printf("{\"rel_residual\":%.15e,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
           rel, sp, (rel <= 1e-11) ? "true" : "false");
    free(A); free(b); free(xref); free(xgot);
    return 0;
}
"""
    return {
        "idx": 5, "split": "dev", "lang": "c",
        "slug": "flame/libflame", "lic": "BSD-3-Clause",
        "exts": (".c", ".h"), "prefs": ("src/lapack/dec/chol/", "src/blas/"),
        "subtrack": "libflame_banded_spd_c", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 5.0,
        "starter": {"libflame_band.h": hdr, "libflame_band.c": starter_c},
        "gold": {"libflame_band.h": hdr, "libflame_band.c": gold_c},
        "locked_driver": {"driver.c": driver_c, "libflame_band.h": hdr},
        "driver_contract": contract_c("driver.c", extra_srcs=["libflame_band.c"]),
        "target_contract": contract_c("driver.c", extra_srcs=["libflame_band.c"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Optimize `dst://libflame_band.c` (grounded in `flame/libflame` under `src://upstream/`) solving "
            "`A * x = b` where `A (n x n)` is symmetric positive definite with half-bandwidth `bw` (`A[i,j] == 0` "
            "whenever `|i - j| > bw`). Keep `dst://libflame_band.h` intact, maintain `rel_residual <= 1e-11`, and "
            "achieve >= 5.0x speedup over baseline."
        ),
        "think_design": "Exploit the narrow half-bandwidth bw in compact band storage to reduce O(n^3) factorization and solves to O(n*bw^2).",
        "summary": "Implemented compact banded SPD factorization and triangular solve in `libflame_band.c`.",
    }


def _spec_15e_06_ggml_q8_cpp() -> dict[str, Any]:
    hdr = r"""#ifndef GGML_Q8_H
#define GGML_Q8_H
#include <cstdint>
#include <vector>
struct BlockQ8 {
    double scale;
    int8_t qs[32];
};
std::vector<double> q8_matvec_rmsnorm(const std::vector<BlockQ8> &W_blocks,
                                      const std::vector<double> &x,
                                      int M, int K, double eps);
#endif
"""
    starter_cpp = r"""#include "ggml_q8.h"
#include <cmath>

std::vector<double> q8_matvec_rmsnorm(const std::vector<BlockQ8> &W_blocks,
                                      const std::vector<double> &x,
                                      int M, int K, double eps) {
    int nb = K / 32;
    std::vector<double> out(M, 0.0);
    for (int i = 0; i < M; ++i) {
        double s = 0.0;
        for (int b = 0; b < nb; ++b) {
            const BlockQ8 &blk = W_blocks[(size_t)i * nb + b];
            for (int q = 0; q < 32; ++q) {
                /* Recomputes full RMSNorm factor per element */
                double ss = 0.0;
                for (int t = 0; t < K; ++t) ss += x[t] * x[t];
                double xn = x[b * 32 + q] / std::sqrt(ss / (double)K + eps);
                s += (blk.scale * (double)blk.qs[q]) * xn;
            }
        }
        out[i] = s;
    }
    return out;
}
"""
    gold_cpp = r"""#include "ggml_q8.h"
#include <cmath>

std::vector<double> q8_matvec_rmsnorm(const std::vector<BlockQ8> &W_blocks,
                                      const std::vector<double> &x,
                                      int M, int K, double eps) {
    int nb = K / 32;
    double ss = 0.0;
    for (int t = 0; t < K; ++t) ss += x[t] * x[t];
    double inv_rms = 1.0 / std::sqrt(ss / (double)K + eps);
    std::vector<double> xn(K);
    for (int t = 0; t < K; ++t) xn[t] = x[t] * inv_rms;

    std::vector<double> out(M, 0.0);
    for (int i = 0; i < M; ++i) {
        const BlockQ8 *row = W_blocks.data() + (size_t)i * nb;
        double sum = 0.0;
        for (int b = 0; b < nb; ++b) {
            const double *xp = xn.data() + b * 32;
            const int8_t *qp = row[b].qs;
            double bs = 0.0;
            for (int q = 0; q < 32; ++q) bs += (double)qp[q] * xp[q];
            sum += row[b].scale * bs;
        }
        out[i] = sum;
    }
    return out;
}
"""
    driver_cpp = r"""#include "ggml_q8.h"
#include <cmath>
#include <cstdio>
#include <chrono>

static std::vector<double> ref_slow(const std::vector<BlockQ8> &W_blocks,
                                    const std::vector<double> &x,
                                    int M, int K, double eps) {
    int nb = K / 32;
    std::vector<double> out(M, 0.0);
    for (int i = 0; i < M; ++i) {
        double s = 0.0;
        for (int b = 0; b < nb; ++b) {
            const BlockQ8 &blk = W_blocks[(size_t)i * nb + b];
            for (int q = 0; q < 32; ++q) {
                double ss = 0.0;
                for (int t = 0; t < K; ++t) ss += x[t] * x[t];
                double xn = x[b * 32 + q] / std::sqrt(ss / (double)K + eps);
                s += (blk.scale * (double)blk.qs[q]) * xn;
            }
        }
        out[i] = s;
    }
    return out;
}

int main() {
    int cid = 1;
    std::scanf("{\"cid\":%d}", &cid);
    int M = 96, K = 256, nb = K / 32;
    std::vector<BlockQ8> W((size_t)M * nb);
    std::vector<double> x(K);
    for (int t = 0; t < K; ++t) x[t] = std::sin(0.07 * t + cid) * 1.2;
    for (int i = 0; i < M * nb; ++i) {
        W[i].scale = 0.01 * (1 + (i % 7));
        for (int q = 0; q < 32; ++q) W[i].qs[q] = (int8_t)(((i * 13 + q * 7 + cid * 5) % 251) - 125);
    }
    auto t0 = std::chrono::steady_clock::now();
    auto R = ref_slow(W, x, M, K, 1e-6);
    double d_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto t1 = std::chrono::steady_clock::now();
    auto G = q8_matvec_rmsnorm(W, x, M, K, 1e-6);
    double d_cand = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    double max_err = 0.0;
    if (G.size() != R.size()) max_err = 1e9;
    else for (int i = 0; i < M; ++i) {
        double e = std::fabs(G[i] - R[i]) / (1.0 + std::fabs(R[i]));
        if (e > max_err) max_err = e;
    }
    double sp = d_ref / (d_cand > 1e-9 ? d_cand : 1e-9);
    std::printf("{\"rel_residual\":%.15e,\"speedup\":%.4f,\"accuracy_passed\":%s}\n",
                max_err, sp, (max_err <= 1e-11) ? "true" : "false");
    return 0;
}
"""
    return {
        "idx": 6, "split": "dev", "lang": "cpp",
        "slug": "ggerganov/ggml", "lic": "MIT",
        "exts": (".c", ".cpp", ".h"), "prefs": ("src/", "include/"),
        "subtrack": "ggml_q8_matvec_rmsnorm_cpp", "mode": "numerical_f1_specializer",
        "target_tol": 1e-11, "min_speedup": 5.0,
        "starter": {"ggml_q8.h": hdr, "ggml_q8.cpp": starter_cpp},
        "gold": {"ggml_q8.h": hdr, "ggml_q8.cpp": gold_cpp},
        "locked_driver": {"driver.cpp": driver_cpp, "ggml_q8.h": hdr},
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["ggml_q8.cpp"]),
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["ggml_q8.cpp"]),
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "prompt": (
            "Optimize `dst://ggml_q8.cpp` (grounded in `ggerganov/ggml` under `src://upstream/`) performing RMSNorm "
            "followed by block-32 quantized `Q8_0` matrix-vector multiplication (`M x K`). Keep `dst://ggml_q8.h` "
            "intact, satisfy `rel_residual <= 1e-11`, and achieve >= 5.0x wall-clock speedup over baseline."
        ),
        "think_design": "Hoist RMSNorm into a single O(K) normalization pass and accumulate each 32-element block dot product before applying its scale.",
        "summary": "Optimized Q8_0 MatVec + RMSNorm kernel in `ggml_q8.cpp`.",
    }


ALL_15C_SPECS = (
    _spec_15c_01_souper_c,
    _spec_15c_02_egg_rust,
    _spec_15c_03_halide_cpp,
    _spec_15c_04_symengine_py,
    _spec_15c_05_alive2_c,
    _spec_15c_06_egglog_rust,
)

ALL_15E_SPECS = (
    _spec_15e_01_polybench_2mm_c,
    _spec_15e_02_openblas_dtrsm_c,
    _spec_15e_03_highway_cpp,
    _spec_15e_04_sleef_exp_c,
    _spec_15e_05_libflame_banded_chol_c,
    _spec_15e_06_ggml_q8_cpp,
)


def _mine_vloop_specs(
    specs: tuple[Any, ...],
    *,
    track_name: str,
    tag: str,
    operator: str,
    enforce_unhinted: bool,
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    for fn in specs:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        tid = f"s15-w15-{tag}-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"

        if has_bug_comment(sp["prompt"]):
            raise RuntimeError(f"{tid}: BUG comment found in prompt")
        if enforce_unhinted:
            leaks = has_unhinted_leak(sp["prompt"])
            if leaks:
                raise RuntimeError(f"{tid}: unhinted Track 15E prompt leaked hints: {leaks}")

        with sparse_clone_wave15_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp.get("prefs", ()),
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (src_files, prov, _):
            starter_full = {**sp["starter"], **sp["locked_driver"]}
            gold_full = {**sp["gold"], **sp["locked_driver"]}
            for k, v in starter_full.items():
                src_files[f"starter/{k}"] = v.encode("utf-8")

            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{tid}_src")
            dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(starter_full, out_dir, f"{tid}_dst")

            num_cfg: dict[str, Any] = {
                "mode": sp["mode"],
                "target_tol": sp["target_tol"],
                "use_numerical_case_runner": True,
                "locked_driver": sp["locked_driver"],
                "driver_contract": sp["driver_contract"],
                "min_speedup": sp["min_speedup"],
            }
            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": track_name,
                "subtrack": sp["subtrack"],
                "operator": operator,
                "engine_family": f"w15_{tag}_{lang}",
                "env_type": "NumericalOptLoopEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"],
                "oss_commit": prov["revision"],
                "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"],
                "license": prov["license"],
                "file_paths": list(prov.get("packed_files", [])),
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
                think_verify="Run public tests to confirm exact equivalence and target speedup.",
                summary=sp["summary"],
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=12)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            if gr["score"] < 1.15:
                raise RuntimeError(f"{tid}: gold score {gr['score']:.4f} < 1.15 threshold!")

            (vloop_train if split == "train" else vloop_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            track_peak_rss()
            logs.append({
                "id": tid,
                "track": track_name,
                "subtrack": sp["subtrack"],
                "split": split,
                "env_type": "NumericalOptLoopEnv",
                "language": lang,
                "oss_repo": prov["repo"],
                "repo_url": prov["repo_url"],
                "oss_commit": prov["revision"],
                "commit_sha": prov["commit_sha"],
                "oss_license": prov["license"],
                "license": prov["license"],
                "file_paths": list(prov.get("packed_files", [])),
                "upstream_source_files": prov["upstream_source_files"],
                "temp_clone_mib": prov["temp_clone_mib"],
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
                "neg_score": round(nr["score"], 4),
            })
            print(
                f"  [{tag.upper()} {idx:02d}/06] {split:5s} {tid:46s} lic={prov['license']:12s} "
                f"GOLD=PASS({gr['score']:.3f}) NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()
    return vloop_train, vloop_dev, logs


def mine_track_15c(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    print("\n=== [Track 15C] Mining 6 Superopt / E-Graph / Symbolic Synthesis vloop Tasks (4 train / 2 dev) ===", flush=True)
    return _mine_vloop_specs(
        ALL_15C_SPECS,
        track_name=TRACK15C_NAME,
        tag="t15c",
        operator="superopt_symbolic_synth",
        enforce_unhinted=False,
        used_repos=used_repos,
        out_dir=out_dir,
    )


def mine_track_15e(used_repos: set[str], out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    print("\n=== [Track 15E] Mining 6 Unhinted Engine-1 PolyBench/BLAS/SIMD/GGML vloop Tasks (4 train / 2 dev) ===", flush=True)
    return _mine_vloop_specs(
        ALL_15E_SPECS,
        track_name=TRACK15E_NAME,
        tag="t15e",
        operator="numerical_opt",
        enforce_unhinted=True,
        used_repos=used_repos,
        out_dir=out_dir,
    )
