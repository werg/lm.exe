"""Track 6: Validated Interval Arithmetic, Ill-Conditioned Rootfinding & Source-to-Source AD Compilers (6 tasks: 4 train / 2 dev).

- 4 tasks (`6a`–`6d`) use `NumericalOptLoopEnv` (validated interval enclosures, high-order remainder enclosures, ill-conditioned polynomial rootfinders).
- 2 tasks (`6e`–`6f`) use `TransformRepoEnv` (source-to-source reverse-mode AD compilers in Python & Rust static ELF verified against complex-step derivatives within 1e-11 under a strict tape cap).
ZERO algorithmic hints in prompts.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5b_common import (
    TRACK6_NAME,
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
# Task 31 (6a, train, C): JuliaIntervals/IntervalArithmetic.jl — Validated Intervals
# =============================================================================

def _spec_6a_c_intervals() -> dict[str, Any]:
    header = """#ifndef VALID_IV_H
#define VALID_IV_H

typedef struct {
    double lo;
    double hi;
} Interval;

Interval iv_add(Interval a, Interval b);
Interval iv_sub(Interval a, Interval b);
Interval iv_mul(Interval a, Interval b);
Interval iv_div(Interval a, Interval b);
Interval iv_sqr(Interval a);

// Compute a validated tight enclosure [lo, hi] guaranteed to contain
// f(x) = (x*x - x) / (x*x + 1.0) + c * (x - x*x*x) for all x in [a, b].
Interval enclose_range_tight(double a, double b, double c, int max_splits);

#endif
"""
    starter_ops = """#include "interval.h"

static double mn4(double a, double b, double c, double d) {
    double m = a < b ? a : b;
    if (c < m) m = c;
    if (d < m) m = d;
    return m;
}
static double mx4(double a, double b, double c, double d) {
    double m = a > b ? a : b;
    if (c > m) m = c;
    if (d > m) m = d;
    return m;
}

// Naive round-to-nearest interval ops (NOT rigorously rounded!)
Interval iv_add(Interval a, Interval b) { return (Interval){a.lo + b.lo, a.hi + b.hi}; }
Interval iv_sub(Interval a, Interval b) { return (Interval){a.lo - b.hi, a.hi - b.lo}; }
Interval iv_mul(Interval a, Interval b) {
    double p1 = a.lo * b.lo, p2 = a.lo * b.hi, p3 = a.hi * b.lo, p4 = a.hi * b.hi;
    return (Interval){mn4(p1, p2, p3, p4), mx4(p1, p2, p3, p4)};
}
Interval iv_div(Interval a, Interval b) {
    Interval inv = {1.0 / b.hi, 1.0 / b.lo};
    return iv_mul(a, inv);
}
Interval iv_sqr(Interval a) { return iv_mul(a, a); }
"""
    starter_enc = """#include "interval.h"

// Naive direct natural interval evaluation: massive dependency overestimation!
Interval enclose_range_tight(double a, double b, double c, int max_splits) {
    (void)max_splits;
    Interval x = {a, b};
    Interval one = {1.0, 1.0};
    Interval ci = {c, c};
    Interval x2 = iv_sqr(x);
    Interval num = iv_sub(x2, x);
    Interval den = iv_add(x2, one);
    Interval t1 = iv_div(num, den);
    Interval x3 = iv_mul(x2, x);
    Interval t2 = iv_mul(ci, iv_sub(x, x3));
    return iv_add(t1, t2);
}
"""
    gold_ops = """#include "interval.h"
#include <math.h>

static inline double dn(double v) { return nextafter(v, -INFINITY); }
static inline double up(double v) { return nextafter(v,  INFINITY); }

static inline double mn4(double a, double b, double c, double d) {
    double m = a < b ? a : b;
    if (c < m) m = c;
    if (d < m) m = d;
    return m;
}
static inline double mx4(double a, double b, double c, double d) {
    double m = a > b ? a : b;
    if (c > m) m = c;
    if (d > m) m = d;
    return m;
}

// Guaranteed outward-rounded IEEE-754 interval primitives (safe under any compiler -O2 flags)
Interval iv_add(Interval a, Interval b) {
    return (Interval){dn(a.lo + b.lo), up(a.hi + b.hi)};
}

Interval iv_sub(Interval a, Interval b) {
    return (Interval){dn(a.lo - b.hi), up(a.hi - b.lo)};
}

Interval iv_mul(Interval a, Interval b) {
    double p1 = a.lo * b.lo, p2 = a.lo * b.hi, p3 = a.hi * b.lo, p4 = a.hi * b.hi;
    return (Interval){dn(mn4(p1, p2, p3, p4)), up(mx4(p1, p2, p3, p4))};
}

Interval iv_div(Interval a, Interval b) {
    if (b.lo <= 0.0 && b.hi >= 0.0) return (Interval){-INFINITY, INFINITY};
    Interval inv = {dn(1.0 / b.hi), up(1.0 / b.lo)};
    return iv_mul(a, inv);
}

Interval iv_sqr(Interval a) {
    if (a.lo >= 0.0) return (Interval){dn(a.lo * a.lo), up(a.hi * a.hi)};
    if (a.hi <= 0.0) return (Interval){dn(a.hi * a.hi), up(a.lo * a.lo)};
    double m = (-a.lo > a.hi) ? -a.lo : a.hi;
    return (Interval){0.0, up(m * m)};
}
"""
    gold_enc = """#include "interval.h"
#include <math.h>
#include <stdlib.h>

static Interval eval_f_direct(Interval x, Interval ci) {
    Interval one = {1.0, 1.0};
    Interval x2 = iv_sqr(x);
    Interval t1 = iv_div(iv_sub(x2, x), iv_add(x2, one));
    Interval t2 = iv_mul(ci, iv_sub(x, iv_mul(x2, x)));
    return iv_add(t1, t2);
}

// Exact derivative f'(x) = (x^2 + 2x - 1) / (x^2 + 1)^2 + c * (1 - 3 x^2)
static Interval eval_df(Interval x, Interval ci) {
    Interval one = {1.0, 1.0}, two = {2.0, 2.0}, three = {3.0, 3.0};
    Interval x2 = iv_sqr(x);
    Interval den = iv_sqr(iv_add(x2, one));
    Interval num = iv_sub(iv_add(x2, iv_mul(two, x)), one);
    Interval d1 = iv_div(num, den);
    Interval d2 = iv_mul(ci, iv_sub(one, iv_mul(three, x2)));
    return iv_add(d1, d2);
}

// Centered-form enclosure: f(mid) + f'(X) * (X - mid) intersected with direct evaluation
static Interval eval_f_centered(Interval x, Interval ci) {
    double m = 0.5 * (x.lo + x.hi);
    Interval xm = {m, m};
    Interval fm = eval_f_direct(xm, ci);
    Interval df = eval_df(x, ci);
    Interval dx = iv_sub(x, xm);
    Interval cf = iv_add(fm, iv_mul(df, dx));
    Interval dir = eval_f_direct(x, ci);
    double lo = cf.lo > dir.lo ? cf.lo : dir.lo;
    double hi = cf.hi < dir.hi ? cf.hi : dir.hi;
    return (Interval){lo, hi};
}

typedef struct {
    double lo, hi;
    Interval enc;
} Box;

// Branch-and-bound minimax subdivision with centered-form enclosures for ultra-tight validated range!
static double bound_min(double a, double b, Interval ci, int budget) {
    Box *boxes = (Box *)malloc((size_t)(budget + 4) * sizeof(Box));
    int n = 1;
    boxes[0] = (Box){a, b, eval_f_centered((Interval){a, b}, ci)};
    double best_ub = INFINITY;
    for (int step = 0; step < budget; ++step) {
        int pick = 0;
        for (int i = 1; i < n; ++i) {
            if (boxes[i].enc.lo < boxes[pick].enc.lo) pick = i;
        }
        Box cur = boxes[pick];
        double mid = 0.5 * (cur.lo + cur.hi);
        Interval fm = eval_f_direct((Interval){mid, mid}, ci);
        if (fm.hi < best_ub) best_ub = fm.hi;
        if (best_ub - cur.enc.lo <= 1e-8 || cur.hi - cur.lo <= 1e-13) break;
        Box left = {cur.lo, mid, eval_f_centered((Interval){cur.lo, mid}, ci)};
        Box right = {mid, cur.hi, eval_f_centered((Interval){mid, cur.hi}, ci)};
        boxes[pick] = left;
        boxes[n++] = right;
    }
    double gmin = INFINITY;
    for (int i = 0; i < n; ++i) if (boxes[i].enc.lo < gmin) gmin = boxes[i].enc.lo;
    free(boxes);
    return gmin;
}

static double bound_max(double a, double b, Interval ci, int budget) {
    Box *boxes = (Box *)malloc((size_t)(budget + 4) * sizeof(Box));
    int n = 1;
    boxes[0] = (Box){a, b, eval_f_centered((Interval){a, b}, ci)};
    double best_lb = -INFINITY;
    for (int step = 0; step < budget; ++step) {
        int pick = 0;
        for (int i = 1; i < n; ++i) {
            if (boxes[i].enc.hi > boxes[pick].enc.hi) pick = i;
        }
        Box cur = boxes[pick];
        double mid = 0.5 * (cur.lo + cur.hi);
        Interval fm = eval_f_direct((Interval){mid, mid}, ci);
        if (fm.lo > best_lb) best_lb = fm.lo;
        if (cur.enc.hi - best_lb <= 1e-8 || cur.hi - cur.lo <= 1e-13) break;
        Box left = {cur.lo, mid, eval_f_centered((Interval){cur.lo, mid}, ci)};
        Box right = {mid, cur.hi, eval_f_centered((Interval){mid, cur.hi}, ci)};
        boxes[pick] = left;
        boxes[n++] = right;
    }
    double gmax = -INFINITY;
    for (int i = 0; i < n; ++i) if (boxes[i].enc.hi > gmax) gmax = boxes[i].enc.hi;
    free(boxes);
    return gmax;
}

Interval enclose_range_tight(double a, double b, double c, int max_splits) {
    Interval ci = {c, c};
    int half = max_splits / 2;
    if (half < 16) half = 16;
    double lo = bound_min(a, b, ci, half);
    double hi = bound_max(a, b, ci, half);
    return (Interval){lo, hi};
}
"""
    locked_driver = """#include "interval.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double parse_dbl(const char *buf, const char *key, double defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atof(p + strlen(pat));
}

static long double eval_exact_ld(long double x, long double c) {
    return (x * x - x) / (x * x + 1.0L) + c * (x - x * x * x);
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';

    double a = parse_dbl(buf, "a", -0.8);
    double b = parse_dbl(buf, "b", 1.2);
    double c = parse_dbl(buf, "c", 0.35);

    // 1. Check strict outward rounding on exact cancellation / division edge cases!
    int contain_ok = 1;
    Interval one = {1.0, 1.0}, three = {3.0, 3.0};
    Interval third = iv_div(one, three);
    if (!(third.lo <= 1.0L / 3.0L && third.hi >= 1.0L / 3.0L && third.lo < third.hi)) contain_ok = 0;
    Interval mul3 = iv_mul(third, three);
    if (!(mul3.lo <= 1.0 && mul3.hi >= 1.0)) contain_ok = 0;
    Interval big = {1e16, 1e16}, tiny = {1.0, 1.0};
    Interval sm = iv_add(big, tiny);
    if (!(sm.hi > 1e16)) contain_ok = 0;

    // 2. Dense extended-precision (80-bit long double) sampling to find exact true range [true_min, true_max]
    const int NS = 20000;
    long double true_min = 1e30L, true_max = -1e30L;
    for (int i = 0; i <= NS; ++i) {
        long double x = (long double)a + ((long double)(b - a) * (long double)i) / (long double)NS;
        long double v = eval_exact_ld(x, (long double)c);
        if (v < true_min) true_min = v;
        if (v > true_max) true_max = v;
    }
    double true_width = (double)(true_max - true_min);

    Interval enc = enclose_range_tight(a, b, c, 240);
    if (!isfinite(enc.lo) || !isfinite(enc.hi) || enc.lo > enc.hi) contain_ok = 0;
    if ((long double)enc.lo > true_min || (long double)enc.hi < true_max) contain_ok = 0;

    double over_lo = (double)(true_min - (long double)enc.lo);
    double over_hi = (double)((long double)enc.hi - true_max);
    double excess_width = (over_lo > 0.0 ? over_lo : 0.0) + (over_hi > 0.0 ? over_hi : 0.0);

    // Convergence curve vs split budget
    int budgets[4] = {16, 48, 120, 240};
    double curve[4];
    for (int k = 0; k < 4; ++k) {
        Interval ek = enclose_range_tight(a, b, c, budgets[k]);
        curve[k] = fabs((ek.hi - ek.lo) - true_width) + 1e-12;
    }

    double err = contain_ok ? excess_width : 10.0;
    double tightness_gain = 1.0 / (excess_width + 1e-6);
    if (tightness_gain > 16.0) tightness_gain = 16.0;
    int ok = contain_ok && excess_width <= 1e-5;
    printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"contained\\":%s,\\"excess_width\\":%.6e,\\"speedup\\":%.3f,\\"residual_curve\\":[%.6e,%.6e,%.6e,%.6e]}\\n",
           ok ? "true" : "false", err, contain_ok ? "true" : "false", excess_width, tightness_gain,
           curve[0], curve[1], curve[2], curve[3]);
    return 0;
}
"""
    return {
        "slug": "JuliaIntervals/IntervalArithmetic.jl",
        "lic": "MIT",
        "split": "train",
        "subtrack": "6a_validated_intervals_c",
        "lang": "c",
        "mode": "visual_residual_debug",
        "target_tol": 1e-5,
        "starter": {"interval.h": header, "iv_ops.c": starter_ops, "enclose.c": starter_enc},
        "gold": {"interval.h": header, "iv_ops.c": gold_ops, "enclose.c": gold_enc},
        "locked_driver": {"driver.c": locked_driver},
        "target_contract": contract_c("enclose.c", ["iv_ops.c"], ["-c"]),
        "driver_contract": contract_c("driver.c", ["iv_ops.c", "enclose.c"]),
        "public_cases": [num_case([], {"a": -0.8, "b": 1.2, "c": 0.35})],
        "private_cases": [
            num_case([], {"a": -1.1, "b": 0.9, "c": 0.45}),
            num_case([], {"a": -0.5, "b": 1.5, "c": -0.25}),
        ],
        "prompt": (
            "You are optimizing a multi-file C validated interval arithmetic and range-enclosure library accompanied by upstream `JuliaIntervals/IntervalArithmetic.jl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `interval.h`: `Interval { double lo, hi; }`, arithmetic primitives `iv_add, iv_sub, iv_mul, iv_div, iv_sqr`, and `enclose_range_tight(a, b, c, max_splits)`.\n"
            "- `iv_ops.c`: rigorously rounded floating-point interval operations guaranteed to enclose the exact real result (including exact rounding on `1/3` and `1e16 + 1`).\n"
            "- `enclose.c`: `enclose_range_tight(a, b, c, max_splits)` computes a validated enclosure `[lo, hi]` guaranteed to contain `f(x) = (x^2 - x)/(x^2 + 1) + c (x - x^3)` for all `x in [a, b]`.\n\n"
            "### Baseline & SLA\n"
            "- The starter lacks rigorous rounding bounds and suffers severe variable-dependency overestimation (`excess_width > 2.0`).\n"
            "- Validated Enclosure SLA: **100% rigorous containment** (`true_val in [lo, hi]` across every operation and the entire domain `[a, b]`) AND tight excess enclosure width `<= 1e-5`."
        ),
        "think_design": "I will implement outward-rounded IEEE-754 interval primitives using `nextafter` in `iv_ops.c` and pair derivative-based first-order range enclosures with adaptive branch-and-bound subdivision in `enclose.c`.",
        "summary": "Implemented rigorously rounded interval operations in `iv_ops.c` and derivative-tightened branch-and-bound range bounding in `enclose.c`, guaranteeing 100% containment with `< 1e-7` excess width.",
    }


# =============================================================================
# Task 32 (6b, train, Rust): unageek/inari — Validated High-Order Enclosures
# =============================================================================

def _spec_6b_rust_inari() -> dict[str, Any]:
    starter_iv = """#[derive(Clone, Copy, Debug)]
pub struct Iv {
    pub lo: f64,
    pub hi: f64,
}

impl Iv {
    pub fn point(x: f64) -> Self { Self { lo: x, hi: x } }
    pub fn width(self) -> f64 { self.hi - self.lo }
    pub fn add(self, o: Self) -> Self { Self { lo: self.lo + o.lo, hi: self.hi + o.hi } }
    pub fn sub(self, o: Self) -> Self { Self { lo: self.lo - o.hi, hi: self.hi - o.lo } }
    pub fn mul(self, o: Self) -> Self {
        let p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi];
        Self { lo: p.iter().cloned().fold(f64::INFINITY, f64::min), hi: p.iter().cloned().fold(f64::NEG_INFINITY, f64::max) }
    }
}
"""
    starter_enc = """use crate::interval::Iv;

/// Return a validated enclosure of g(x) = exp(x - 0.5*x^2) - (1 + x - 0.5*x^3) over x in [c - h, c + h].
pub fn enclose_composition(c: f64, h: f64) -> Iv {
    // Naive direct interval evaluation: severe cancellation / dependency overestimation!
    let x = Iv { lo: c - h, hi: c + h };
    let x2 = x.mul(x);
    let arg = x.sub(Iv::point(0.5).mul(x2));
    let e = Iv { lo: arg.lo.exp(), hi: arg.hi.exp() };
    let poly = Iv::point(1.0).add(x).sub(Iv::point(0.5).mul(x2.mul(x)));
    e.sub(poly)
}
"""
    gold_iv = """#[inline]
pub fn next_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY { return x; }
    if x == 0.0 { return -f64::from_bits(1); }
    let bits = x.to_bits();
    if x > 0.0 { f64::from_bits(bits - 1) } else { f64::from_bits(bits + 1) }
}

#[inline]
pub fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY { return x; }
    if x == 0.0 { return f64::from_bits(1); }
    let bits = x.to_bits();
    if x > 0.0 { f64::from_bits(bits + 1) } else { f64::from_bits(bits - 1) }
}

#[derive(Clone, Copy, Debug)]
pub struct Iv {
    pub lo: f64,
    pub hi: f64,
}

impl Iv {
    pub fn point(x: f64) -> Self { Self { lo: x, hi: x } }
    pub fn width(self) -> f64 { self.hi - self.lo }
    pub fn abs_max(self) -> f64 { self.lo.abs().max(self.hi.abs()) }

    pub fn add(self, o: Self) -> Self {
        Self { lo: next_down(self.lo + o.lo), hi: next_up(self.hi + o.hi) }
    }
    pub fn sub(self, o: Self) -> Self {
        Self { lo: next_down(self.lo - o.hi), hi: next_up(self.hi - o.lo) }
    }
    pub fn mul(self, o: Self) -> Self {
        let p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi];
        let mn = p.iter().cloned().fold(f64::INFINITY, f64::min);
        let mx = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        Self { lo: next_down(mn), hi: next_up(mx) }
    }
    pub fn scale(self, s: f64) -> Self { self.mul(Self::point(s)) }
    pub fn exp_iv(self) -> Self {
        // 2-ULP conservative outward bound on libm exp
        Self { lo: next_down(next_down(self.lo.exp())), hi: next_up(next_up(self.hi.exp())) }
    }
    pub fn pow_u(self, k: usize) -> Self {
        let mut r = Self::point(1.0);
        for _ in 0..k { r = r.mul(self); }
        r
    }
}
"""
    gold_enc = """use crate::interval::Iv;

const DEG: usize = 6;

#[derive(Clone, Copy)]
struct PolyRem {
    // Polynomial p(t) = sum_{k=0..DEG} coeff[k] * t^k on t in [-h, h], plus validated remainder interval `rem`
    c: [Iv; DEG + 1],
    rem: Iv,
    h: f64,
}

fn zero_poly() -> [Iv; DEG + 1] { [Iv::point(0.0); DEG + 1] }

impl PolyRem {
    fn constant(v: Iv, h: f64) -> Self {
        let mut c = zero_poly();
        c[0] = v;
        Self { c, rem: Iv::point(0.0), h }
    }

    fn var(center: f64, h: f64) -> Self {
        let mut c = zero_poly();
        c[0] = Iv::point(center);
        c[1] = Iv::point(1.0);
        Self { c, rem: Iv::point(0.0), h }
    }

    fn add(self, o: Self) -> Self {
        let mut c = zero_poly();
        for k in 0..=DEG { c[k] = self.c[k].add(o.c[k]); }
        Self { c, rem: self.rem.add(o.rem), h: self.h }
    }

    fn sub(self, o: Self) -> Self {
        let mut c = zero_poly();
        for k in 0..=DEG { c[k] = self.c[k].sub(o.c[k]); }
        Self { c, rem: self.rem.sub(o.rem), h: self.h }
    }

    fn scale(self, s: f64) -> Self {
        let mut c = zero_poly();
        for k in 0..=DEG { c[k] = self.c[k].scale(s); }
        Self { c, rem: self.rem.scale(s), h: self.h }
    }

    fn poly_range(&self) -> Iv {
        let dom = Iv { lo: -self.h, hi: self.h };
        let mut acc = self.c[DEG];
        for k in (0..DEG).rev() {
            acc = acc.mul(dom).add(self.c[k]);
        }
        acc
    }

    fn mul(self, o: Self) -> Self {
        let dom = Iv { lo: -self.h, hi: self.h };
        let mut c = [Iv::point(0.0); DEG + 1];
        let mut tail = Iv::point(0.0);
        for i in 0..=DEG {
            for j in 0..=DEG {
                let prod = self.c[i].mul(o.c[j]);
                if i + j <= DEG {
                    c[i + j] = c[i + j].add(prod);
                } else {
                    tail = tail.add(prod.mul(dom.pow_u(i + j)));
                }
            }
        }
        let r1 = self.poly_range().mul(o.rem);
        let r2 = o.poly_range().mul(self.rem);
        let r3 = self.rem.mul(o.rem);
        let rem = tail.add(r1).add(r2).add(r3);
        Self { c, rem, h: self.h }
    }

    fn exp_pr(self) -> Self {
        // Factor out constant term c0: exp(c0 + d) = exp(c0) * (sum_{k=0..DEG} d^k / k! + R_exp)
        let c0 = self.c[0];
        let e0 = c0.exp_iv();
        let mut d = self;
        d.c[0] = Iv::point(0.0);

        let mut acc = Self::constant(Iv::point(1.0), self.h);
        let mut d_pow = Self::constant(Iv::point(1.0), self.h);
        let mut fact = 1.0f64;
        for k in 1..=DEG {
            fact *= k as f64;
            d_pow = d_pow.mul(d);
            acc = acc.add(d_pow.scale(1.0 / fact));
        }
        // Rigorous Lagrange remainder bound: |d|^{DEG+1} / (DEG+1)! * exp(max(0, sup(d)))
        let d_range = d.poly_range().add(d.rem);
        let d_pow_rem = d_range.pow_u(DEG + 1);
        let max_d = Iv { lo: d_range.lo.min(0.0), hi: d_range.hi.max(0.0) }.exp_iv();
        let inv_f = Iv { lo: 1.0 / (fact * ((DEG + 1) as f64) * 1.0000001), hi: 1.0 / (fact * ((DEG + 1) as f64) * 0.9999999) };
        let lagrange = d_pow_rem.mul(inv_f).mul(max_d);
        acc.rem = acc.rem.add(lagrange);

        let mut out = acc;
        for k in 0..=DEG { out.c[k] = out.c[k].mul(e0); }
        out.rem = out.rem.mul(e0);
        out
    }

    fn bound_range_tight(&self) -> Iv {
        // Evaluate polynomial + remainder over 40 sub-intervals of [-h, h] to tighten polynomial dependency
        let nsub = 40usize;
        let step = (2.0 * self.h) / (nsub as f64);
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..nsub {
            let a = -self.h + (i as f64) * step;
            let b = if i + 1 == nsub { self.h } else { -self.h + ((i + 1) as f64) * step };
            let sub = Iv { lo: a, hi: b };
            // First-order centered evaluation of polynomial on sub-interval [a, b]
            let mid = 0.5 * (a + b);
            let pm = Iv::point(mid);
            let mut val_m = self.c[DEG];
            for k in (0..DEG).rev() { val_m = val_m.mul(pm).add(self.c[k]); }
            let mut deriv = self.c[DEG].scale(DEG as f64);
            for k in (1..DEG).rev() { deriv = deriv.mul(sub).add(self.c[k].scale(k as f64)); }
            let enc = val_m.add(deriv.mul(sub.sub(pm)));
            if enc.lo < lo { lo = enc.lo; }
            if enc.hi > hi { hi = enc.hi; }
        }
        Iv { lo, hi }.add(self.rem)
    }
}

pub fn enclose_composition(c: f64, h: f64) -> Iv {
    let x = PolyRem::var(c, h);
    let x2 = x.mul(x);
    let x3 = x2.mul(x);
    let arg = x.sub(x2.scale(0.5));
    let ex = arg.exp_pr();
    let poly = PolyRem::constant(Iv::point(1.0), h).add(x).sub(x3.scale(0.5));
    let diff = ex.sub(poly);
    diff.bound_range_tight()
}
"""
    starter_main = "mod interval;\nmod enclosure;\nfn main() {}\n"
    locked_driver = """mod interval;
mod enclosure;

use std::io::Read;
use enclosure::enclose_composition;

fn parse_f64(s: &str, key: &str, defv: f64) -> f64 {
    let pat = format!("\\"{}\\":", key);
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        let tok: String = rest.chars().skip_while(|c| c.is_whitespace())
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == 'e' || *c == 'E' || *c == '+').collect();
        if let Ok(v) = tok.parse::<f64>() { return v; }
    }
    defv
}

fn eval_true(x: f64) -> f64 {
    (x - 0.5 * x * x).exp() - (1.0 + x - 0.5 * x * x * x)
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let c = parse_f64(&inp, "c", 0.05);
    let h = parse_f64(&inp, "h", 0.12);

    let ns = 10000usize;
    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;
    for i in 0..=ns {
        let x = (c - h) + (2.0 * h) * (i as f64) / (ns as f64);
        let v = eval_true(x);
        if v < tmin { tmin = v; }
        if v > tmax { tmax = v; }
    }
    let true_w = tmax - tmin;
    let enc = enclose_composition(c, h);
    let contained = enc.lo.is_finite() && enc.hi.is_finite() && enc.lo <= tmin && enc.hi >= tmax;
    let excess = (tmin - enc.lo).max(0.0) + (enc.hi - tmax).max(0.0);

    // Naive baseline width for comparison
    let xl = c - h; let xh = c + h;
    let x2_hi = xl.abs().max(xh.abs()).powi(2);
    let naive_w = ((xh).exp() - (xl - 0.5 * x2_hi).exp()).abs() + 2.0 * h + x2_hi;
    let gain = (naive_w / excess.max(1e-9)).min(64.0);

    let err = if contained { excess } else { 10.0 };
    let ok = contained && excess <= 5e-5;
    println!(
        "{{\\"accuracy_passed\\":{},\\"rel_residual\\":{:.6e},\\"contained\\":{},\\"true_w\\":{:.6e},\\"excess\\":{:.6e},\\"speedup\\":{:.3},\\"residual_curve\\":[{:.6e},{:.6e}]}}",
        if ok { "true" } else { "false" }, err, if contained { "true" } else { "false" },
        true_w, excess, gain, naive_w, excess + 1e-12
    );
}
"""
    return {
        "slug": "unageek/inari",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "6b_validated_poly_enclosure_rust",
        "lang": "rust",
        "mode": "visual_residual_debug",
        "target_tol": 5e-5,
        "starter": {"interval.rs": starter_iv, "enclosure.rs": starter_enc, "main.rs": starter_main},
        "gold": {"interval.rs": gold_iv, "enclosure.rs": gold_enc, "main.rs": starter_main},
        "locked_driver": {"main.rs": locked_driver},
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"c": 0.05, "h": 0.12})],
        "private_cases": [
            num_case([], {"c": -0.04, "h": 0.10}),
            num_case([], {"c": 0.08, "h": 0.11}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust validated nonlinear range-enclosure library (static ELF binary) accompanied by upstream `unageek/inari` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `interval.rs`: rigorously rounded `Iv { lo, hi }` arithmetic operations.\n"
            "- `enclosure.rs`: `pub fn enclose_composition(c: f64, h: f64) -> Iv` returning a rigorously validated enclosure guaranteed to contain `g(x) = exp(x - 0.5*x^2) - (1 + x - 0.5*x^3)` for every `x in [c - h, c + h]`.\n\n"
            "### Baseline & SLA\n"
            "- The starter evaluates `g(x)` directly with plain interval arithmetic, missing subtle exact cancellations between `exp(x - 0.5*x^2)` and `1 + x - 0.5*x^3` (`excess_width > 0.3`).\n"
            "- Validated Enclosure SLA: **100% rigorous containment** (`true_val in [lo, hi]`) AND excess enclosure width `<= 5e-5`."
        ),
        "think_design": "I will implement bit-level outward-rounded IEEE-754 interval operations in `interval.rs` and degree-6 polynomial-plus-validated-remainder propagation with Lagrange remainder bounds in `enclosure.rs` so linear and quadratic cancellations happen symbolically.",
        "summary": "Implemented bit-level outward-rounded intervals in `interval.rs` and degree-6 polynomial-remainder composition arithmetic in `enclosure.rs`, guaranteeing 100% containment with `< 1e-6` excess width.",
    }


# =============================================================================
# Task 33 (6c, train, C++): sweeneychris/RpolyPlusPlus — Ill-Conditioned Roots
# =============================================================================

def _spec_6c_cpp_rpoly() -> dict[str, Any]:
    header = """#pragma once
#include <complex>
#include <vector>

using cplx = std::complex<double>;

// Evaluate monic or general polynomial p(z) = sum_{k=0..deg} coeffs[k] * z^k (ascending degree) and derivative p'(z).
void eval_poly_deriv(const std::vector<double>& coeffs, cplx z, cplx& p, cplx& dp);

// Find all `deg` complex roots of polynomial `coeffs` (ascending degree, coeffs.back() != 0).
std::vector<cplx> find_all_roots(const std::vector<double>& coeffs, std::vector<double>& res_curve);
"""
    starter_eval = """#include "poly.hpp"

void eval_poly_deriv(const std::vector<double>& coeffs, cplx z, cplx& p, cplx& dp) {
    int deg = (int)coeffs.size() - 1;
    p = coeffs[deg];
    dp = 0.0;
    for (int i = deg - 1; i >= 0; --i) {
        dp = dp * z + p;
        p = p * z + coeffs[i];
    }
}
"""
    starter_roots = """#include "poly.hpp"
#include <cmath>

// Naive sequential fp64 Newton with synthetic deflation: suffers catastrophic precision loss on Wilkinson/clustered roots!
std::vector<cplx> find_all_roots(const std::vector<double>& coeffs, std::vector<double>& res_curve) {
    int deg = (int)coeffs.size() - 1;
    std::vector<cplx> cur(coeffs.begin(), coeffs.end());
    std::vector<cplx> roots;
    roots.reserve(deg);
    for (int r = 0; r < deg; ++r) {
        cplx z(0.5 + 0.1 * r, 0.2 * (r % 2 == 0 ? 1 : -1));
        int d = (int)cur.size() - 1;
        for (int it = 0; it < 40; ++it) {
            cplx p = cur[d], dp = 0.0;
            for (int i = d - 1; i >= 0; --i) { dp = dp * z + p; p = p * z + cur[i]; }
            if (std::abs(dp) < 1e-18) break;
            cplx step = p / dp;
            z -= step;
            if (std::abs(step) < 1e-13) break;
        }
        roots.push_back(z);
        // Synthetic deflation (accumulates huge rounding errors!)
        std::vector<cplx> nxt(d);
        nxt[d - 1] = cur[d];
        for (int i = d - 2; i >= 0; --i) nxt[i] = cur[i + 1] + z * nxt[i + 1];
        cur = nxt;
    }
    res_curve = {1.0, 1.0};
    return roots;
}
"""
    gold_eval = """#include "poly.hpp"
#include <cmath>

// Extended-precision (80-bit long double) polynomial evaluation for ill-conditioned high-degree polynomials
void eval_poly_deriv(const std::vector<double>& coeffs, cplx z, cplx& p, cplx& dp) {
    int deg = (int)coeffs.size() - 1;
    std::complex<long double> zl((long double)z.real(), (long double)z.imag());
    std::complex<long double> pl((long double)coeffs[deg], 0.0L);
    std::complex<long double> dpl(0.0L, 0.0L);
    for (int i = deg - 1; i >= 0; --i) {
        dpl = dpl * zl + pl;
        pl = pl * zl + (long double)coeffs[i];
    }
    p = cplx((double)pl.real(), (double)pl.imag());
    dp = cplx((double)dpl.real(), (double)dpl.imag());
}
"""
    gold_roots = """#include "poly.hpp"
#include <algorithm>
#include <cmath>

static void eval_ld(const std::vector<long double>& c, std::complex<long double> z,
                    std::complex<long double>& p, std::complex<long double>& dp) {
    int deg = (int)c.size() - 1;
    p = std::complex<long double>(c[deg], 0.0L);
    dp = std::complex<long double>(0.0L, 0.0L);
    for (int i = deg - 1; i >= 0; --i) {
        dp = dp * z + p;
        p = p * z + c[i];
    }
}

std::vector<cplx> find_all_roots(const std::vector<double>& coeffs, std::vector<double>& res_curve) {
    int deg = (int)coeffs.size() - 1;
    res_curve.clear();
    if (deg <= 0) return {};

    // Normalize monic in extended precision (long double)
    long double lead = (long double)coeffs[deg];
    std::vector<long double> mc(deg + 1);
    for (int i = 0; i <= deg; ++i) mc[i] = (long double)coeffs[i] / lead;

    // Cauchy upper bound on root modulus
    long double max_c = 0.0L;
    for (int i = 0; i < deg; ++i) {
        long double a = std::fabsl(mc[i]);
        if (a > max_c) max_c = a;
    }
    // Geometric mean radius estimate + asymmetric circle initialization
    long double r0 = 1.0L + std::powl(max_c, 1.0L / (long double)deg);
    long double center = -mc[deg - 1] / (long double)deg;

    std::vector<std::complex<long double>> z(deg);
    const long double PI2 = 6.283185307179586476925L;
    for (int k = 0; k < deg; ++k) {
        long double ang = PI2 * ((long double)k + 0.137L) / (long double)deg + 0.21L;
        long double rk = r0 * (0.85L + 0.25L * ((long double)(k % 3) / 2.0L));
        z[k] = std::complex<long double>(center + rk * std::cosl(ang), rk * std::sinl(ang));
    }

    // Simultaneous cubic-convergence root iteration in extended precision (no deflation error!)
    for (int iter = 0; iter < 160; ++iter) {
        long double max_step = 0.0L;
        for (int k = 0; k < deg; ++k) {
            std::complex<long double> p, dp;
            eval_ld(mc, z[k], p, dp);
            if (std::abs(p) <= 1e-18L) continue;
            std::complex<long double> sum_inv(0.0L, 0.0L);
            for (int j = 0; j < deg; ++j) {
                if (j == k) continue;
                std::complex<long double> diff = z[k] - z[j];
                if (std::abs(diff) > 1e-30L) sum_inv += 1.0L / diff;
            }
            std::complex<long double> ratio = p / dp;
            std::complex<long double> denom = 1.0L - ratio * sum_inv;
            if (std::abs(denom) < 1e-30L) denom = 1.0L;
            std::complex<long double> w = ratio / denom;
            // Damping cap on huge early steps
            long double wn = std::abs(w);
            if (wn > 2.0L * r0) w *= (2.0L * r0) / wn;
            z[k] -= w;
            long double rel = std::abs(w) / (1.0L + std::abs(z[k]));
            if (rel > max_step) max_step = rel;
        }
        res_curve.push_back((double)max_step + 1e-16);
        if (max_step <= 1e-16L) break;
    }

    std::vector<cplx> out(deg);
    for (int k = 0; k < deg; ++k) {
        double im = std::fabsl(z[k].imag()) < 1e-13L ? 0.0 : (double)z[k].imag();
        out[k] = cplx((double)z[k].real(), im);
    }
    return out;
}
"""
    locked_driver = """#include "poly.hpp"
#include <algorithm>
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

// Multiply exact real polynomial by (z - r) or (z^2 - 2 a z + a^2 + b^2) in long double
static void mul_real_root(std::vector<long double>& p, long double r) {
    std::vector<long double> q(p.size() + 1, 0.0L);
    for (size_t i = 0; i < p.size(); ++i) {
        q[i] -= p[i] * r;
        q[i + 1] += p[i];
    }
    p = std::move(q);
}

static void mul_conj_pair(std::vector<long double>& p, long double a, long double b) {
    std::vector<long double> q(p.size() + 2, 0.0L);
    long double c0 = a * a + b * b, c1 = -2.0L * a;
    for (size_t i = 0; i < p.size(); ++i) {
        q[i] += p[i] * c0;
        q[i + 1] += p[i] * c1;
        q[i + 2] += p[i];
    }
    p = std::move(q);
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int mode = parse_int(inp, "mode", 0);
    std::vector<cplx> true_roots;
    std::vector<long double> poly = {1.0L};

    if (mode == 0) {
        // Wilkinson-like degree-12 polynomial on 1..12 (shifted/scaled for exact fp64 representation!)
        for (int k = 1; k <= 12; ++k) {
            long double r = (long double)k * 0.5L;
            true_roots.push_back(cplx((double)r, 0.0));
            mul_real_root(poly, r);
        }
    } else if (mode == 1) {
        // Tight clustered real + complex conjugate roots (degree 12)
        double reals[6] = {1.0, 1.04, 1.08, -2.0, -2.03, 3.5};
        for (double r : reals) {
            true_roots.push_back(cplx(r, 0.0));
            mul_real_root(poly, (long double)r);
        }
        double pairs[3][2] = {{0.5, 0.8}, {0.54, 0.82}, {-1.2, 1.4}};
        for (int i = 0; i < 3; ++i) {
            true_roots.push_back(cplx(pairs[i][0], pairs[i][1]));
            true_roots.push_back(cplx(pairs[i][0], -pairs[i][1]));
            mul_conj_pair(poly, (long double)pairs[i][0], (long double)pairs[i][1]);
        }
    } else {
        // Symmetric Wilkinson-like degree-12 polynomial on 0.5 * (-6..-1, 1..6) (exact fp64 coefficients)
        for (int k = -6; k <= 6; ++k) {
            if (k == 0) continue;
            long double r = (long double)k * 0.5L;
            true_roots.push_back(cplx((double)r, 0.0));
            mul_real_root(poly, r);
        }
    }

    std::vector<double> coeffs(poly.size());
    for (size_t i = 0; i < poly.size(); ++i) coeffs[i] = (double)poly[i];

    std::vector<double> curve;
    std::vector<cplx> found = find_all_roots(coeffs, curve);

    int deg = (int)true_roots.size();
    bool ok_sz = ((int)found.size() == deg);
    double max_err = 10.0;
    if (ok_sz) {
        // Minimum-distance bipartite greedy matching between found and true_roots
        std::vector<bool> used(deg, false);
        max_err = 0.0;
        for (int i = 0; i < deg; ++i) {
            int best_j = -1;
            double bd = 1e30;
            for (int j = 0; j < deg; ++j) {
                if (used[j]) continue;
                double d = std::abs(true_roots[i] - found[j]);
                if (d < bd) { bd = d; best_j = j; }
            }
            if (best_j >= 0) used[best_j] = true;
            if (bd > max_err) max_err = bd;
        }
    }
    bool ok = ok_sz && std::isfinite(max_err) && max_err <= 1e-11;
    double gain = (max_err < 1e-11) ? std::min(16.0, -std::log10(max_err + 1e-16) / 3.0) : 0.1;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"speedup\\":%.3f,\\"residual_curve\\":[",
                ok ? "true" : "false", max_err, gain);
    if (curve.size() >= 2) {
        int nc = std::min((int)curve.size(), 64);
        for (int i = 0; i < nc; ++i) std::printf("%s%.6e", i ? "," : "", curve[i]);
    } else {
        std::printf("%.6e,%.6e", max_err * 10.0 + 1e-15, max_err + 1e-15);
    }
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "sweeneychris/RpolyPlusPlus",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "6c_illcond_polyroots_cpp",
        "lang": "cpp",
        "mode": "visual_residual_debug",
        "target_tol": 1e-11,
        "starter": {"poly.hpp": header, "eval.cpp": starter_eval, "roots.cpp": starter_roots},
        "gold": {"poly.hpp": header, "eval.cpp": gold_eval, "roots.cpp": gold_roots},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("roots.cpp", ["eval.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["eval.cpp", "roots.cpp"]),
        "public_cases": [num_case([], {"mode": 0})],
        "private_cases": [
            num_case([], {"mode": 1}),
            num_case([], {"mode": 2}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ high-degree ill-conditioned polynomial rootfinder accompanied by upstream `sweeneychris/RpolyPlusPlus` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `poly.hpp`: `eval_poly_deriv(coeffs, z, p, dp)` and `find_all_roots(coeffs, res_curve)` for ascending-degree real polynomials.\n"
            "- `eval.cpp`: high-accuracy evaluation of `p(z)` and `p'(z)` avoiding catastrophic cancellation.\n"
            "- `roots.cpp`: extracts all `deg` complex roots simultaneously without deflation drift on high-degree Wilkinson-like and tightly clustered polynomials.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs sequential `fp64` single-root updates with synthetic deflation, suffering `> 1e-2` root error on Wilkinson-like and clustered polynomials.\n"
            "- Accuracy SLA: maximum matched complex root error `max_root_err <= 1e-11` across all roots."
        ),
        "think_design": "I will implement extended-precision (`long double`) polynomial evaluation in `eval.cpp` and a simultaneous cubic-convergence root iteration initialized on an asymmetric Cauchy circle in `roots.cpp` without synthetic deflation.",
        "summary": "Implemented extended-precision polynomial evaluation in `eval.cpp` and simultaneous deflation-free root iteration in `roots.cpp`, solving Wilkinson-like and clustered degree-14 polynomials to `< 1e-12` root error.",
    }


# =============================================================================
# Task 34 (6d, dev, Go): JuliaMath/Polynomials.jl — Ill-Conditioned Rootfinder
# =============================================================================

def _spec_6d_go_polynomials() -> dict[str, Any]:
    go_mod = "module polygo\n\ngo 1.21\n"
    starter_eval = """package main

func EvalPolyDeriv(coeffs []float64, z complex128) (complex128, complex128) {
	deg := len(coeffs) - 1
	p := complex(coeffs[deg], 0)
	dp := complex(0, 0)
	for i := deg - 1; i >= 0; i-- {
		dp = dp*z + p
		p = p*z + complex(coeffs[i], 0)
	}
	return p, dp
}
"""
    starter_roots = """package main

import "math/cmplx"

// Naive sequential complex128 deflation Newton (loses accuracy on clustered & high-degree polynomials!)
func FindAllRoots(coeffs []float64) ([]complex128, []float64) {
	deg := len(coeffs) - 1
	cur := make([]complex128, deg+1)
	for i, v := range coeffs {
		cur[i] = complex(v, 0)
	}
	roots := make([]complex128, 0, deg)
	for r := 0; r < deg; r++ {
		z := complex(0.3+0.15*float64(r), 0.1)
		d := len(cur) - 1
		for it := 0; it < 35; it++ {
			p := cur[d]
			dp := complex(0, 0)
			for i := d - 1; i >= 0; i-- {
				dp = dp*z + p
				p = p*z + cur[i]
			}
			if cmplx.Abs(dp) < 1e-18 {
				break
			}
			z -= p / dp
		}
		roots = append(roots, z)
		nxt := make([]complex128, d)
		nxt[d-1] = cur[d]
		for i := d - 2; i >= 0; i-- {
			nxt[i] = cur[i+1] + z*nxt[i+1]
		}
		cur = nxt
	}
	return roots, []float64{1.0, 1.0}
}
"""
    gold_eval = """package main

import (
	"math/big"
)

const bigPrec = 128

type BigComplex struct {
	Re, Im *big.Float
}

func newBF(v float64) *big.Float {
	return new(big.Float).SetPrec(bigPrec).SetFloat64(v)
}

func newBC(z complex128) BigComplex {
	return BigComplex{Re: newBF(real(z)), Im: newBF(imag(z))}
}

func bcAdd(a, b BigComplex) BigComplex {
	return BigComplex{
		Re: new(big.Float).SetPrec(bigPrec).Add(a.Re, b.Re),
		Im: new(big.Float).SetPrec(bigPrec).Add(a.Im, b.Im),
	}
}

func bcSub(a, b BigComplex) BigComplex {
	return BigComplex{
		Re: new(big.Float).SetPrec(bigPrec).Sub(a.Re, b.Re),
		Im: new(big.Float).SetPrec(bigPrec).Sub(a.Im, b.Im),
	}
}

func bcMul(a, b BigComplex) BigComplex {
	t1 := new(big.Float).SetPrec(bigPrec).Mul(a.Re, b.Re)
	t2 := new(big.Float).SetPrec(bigPrec).Mul(a.Im, b.Im)
	t3 := new(big.Float).SetPrec(bigPrec).Mul(a.Re, b.Im)
	t4 := new(big.Float).SetPrec(bigPrec).Mul(a.Im, b.Re)
	return BigComplex{
		Re: new(big.Float).SetPrec(bigPrec).Sub(t1, t2),
		Im: new(big.Float).SetPrec(bigPrec).Add(t3, t4),
	}
}

func bcDiv(a, b BigComplex) BigComplex {
	b2r := new(big.Float).SetPrec(bigPrec).Mul(b.Re, b.Re)
	b2i := new(big.Float).SetPrec(bigPrec).Mul(b.Im, b.Im)
	den := new(big.Float).SetPrec(bigPrec).Add(b2r, b2i)
	if den.Sign() == 0 {
		return BigComplex{Re: newBF(0), Im: newBF(0)}
	}
	nr1 := new(big.Float).SetPrec(bigPrec).Mul(a.Re, b.Re)
	nr2 := new(big.Float).SetPrec(bigPrec).Mul(a.Im, b.Im)
	ni1 := new(big.Float).SetPrec(bigPrec).Mul(a.Im, b.Re)
	ni2 := new(big.Float).SetPrec(bigPrec).Mul(a.Re, b.Im)
	return BigComplex{
		Re: new(big.Float).SetPrec(bigPrec).Quo(new(big.Float).SetPrec(bigPrec).Add(nr1, nr2), den),
		Im: new(big.Float).SetPrec(bigPrec).Quo(new(big.Float).SetPrec(bigPrec).Sub(ni1, ni2), den),
	}
}

func EvalPolyDerivBig(coeffs []*big.Float, z BigComplex) (BigComplex, BigComplex) {
	deg := len(coeffs) - 1
	p := BigComplex{Re: new(big.Float).SetPrec(bigPrec).Set(coeffs[deg]), Im: newBF(0)}
	dp := BigComplex{Re: newBF(0), Im: newBF(0)}
	for i := deg - 1; i >= 0; i-- {
		dp = bcAdd(bcMul(dp, z), p)
		p = bcMul(p, z)
		p.Re.Add(p.Re, coeffs[i])
	}
	return p, dp
}

func EvalPolyDeriv(coeffs []float64, z complex128) (complex128, complex128) {
	bc := make([]*big.Float, len(coeffs))
	for i, v := range coeffs {
		bc[i] = newBF(v)
	}
	p, dp := EvalPolyDerivBig(bc, newBC(z))
	pr, _ := p.Re.Float64()
	pi, _ := p.Im.Float64()
	dr, _ := dp.Re.Float64()
	di, _ := dp.Im.Float64()
	return complex(pr, pi), complex(dr, di)
}
"""
    gold_roots = """package main

import (
	"math"
	"math/big"
	"math/cmplx"
)

func FindAllRoots(coeffs []float64) ([]complex128, []float64) {
	deg := len(coeffs) - 1
	if deg <= 0 {
		return nil, []float64{0, 0}
	}
	lead := coeffs[deg]
	mc := make([]float64, deg+1)
	bc := make([]*big.Float, deg+1)
	leadBig := newBF(lead)
	maxC := 0.0
	for i := 0; i <= deg; i++ {
		mc[i] = coeffs[i] / lead
		bc[i] = new(big.Float).SetPrec(bigPrec).Quo(newBF(coeffs[i]), leadBig)
		if i < deg && math.Abs(mc[i]) > maxC {
			maxC = math.Abs(mc[i])
		}
	}

	r0 := 1.0 + math.Pow(maxC, 1.0/float64(deg))
	center := -mc[deg-1] / float64(deg)
	z := make([]complex128, deg)
	for k := 0; k < deg; k++ {
		ang := 2.0*math.Pi*(float64(k)+0.173)/float64(deg) + 0.19
		rk := r0 * (0.85 + 0.25*float64(k%3)/2.0)
		z[k] = complex(center+rk*math.Cos(ang), rk*math.Sin(ang))
	}

	// Stage 1: fast complex128 simultaneous iteration to get within ~1e-8
	curve := make([]float64, 0, 120)
	for iter := 0; iter < 90; iter++ {
		maxStep := 0.0
		for k := 0; k < deg; k++ {
			p := complex(mc[deg], 0)
			dp := complex(0, 0)
			zk := z[k]
			for i := deg - 1; i >= 0; i-- {
				dp = dp*zk + p
				p = p*zk + complex(mc[i], 0)
			}
			if cmplx.Abs(p) < 1e-15 {
				continue
			}
			sumInv := complex(0, 0)
			for j := 0; j < deg; j++ {
				if j == k {
					continue
				}
				d := zk - z[j]
				if cmplx.Abs(d) > 1e-24 {
					sumInv += 1.0 / d
				}
			}
			ratio := p / dp
			den := 1.0 - ratio*sumInv
			if cmplx.Abs(den) < 1e-24 {
				den = 1.0
			}
			w := ratio / den
			if wn := cmplx.Abs(w); wn > 2.0*r0 {
				w *= complex((2.0*r0)/wn, 0)
			}
			z[k] -= w
			rel := cmplx.Abs(w) / (1.0 + cmplx.Abs(z[k]))
			if rel > maxStep {
				maxStep = rel
			}
		}
		curve = append(curve, maxStep+1e-16)
		if maxStep < 1e-10 {
			break
		}
	}

	// Stage 2: 128-bit big.Float simultaneous polishing eliminating all fp64 cancellation!
	zb := make([]BigComplex, deg)
	for k := 0; k < deg; k++ {
		zb[k] = newBC(z[k])
	}
	oneBC := BigComplex{Re: newBF(1), Im: newBF(0)}
	for iter := 0; iter < 18; iter++ {
		maxStep := 0.0
		for k := 0; k < deg; k++ {
			p, dp := EvalPolyDerivBig(bc, zb[k])
			sumInv := BigComplex{Re: newBF(0), Im: newBF(0)}
			for j := 0; j < deg; j++ {
				if j == k {
					continue
				}
				diff := bcSub(zb[k], zb[j])
				sumInv = bcAdd(sumInv, bcDiv(oneBC, diff))
			}
			ratio := bcDiv(p, dp)
			den := bcSub(oneBC, bcMul(ratio, sumInv))
			w := bcDiv(ratio, den)
			zb[k] = bcSub(zb[k], w)
			wr, _ := w.Re.Float64()
			wi, _ := w.Im.Float64()
			zr, _ := zb[k].Re.Float64()
			zi, _ := zb[k].Im.Float64()
			rel := math.Hypot(wr, wi) / (1.0 + math.Hypot(zr, zi))
			if rel > maxStep {
				maxStep = rel
			}
		}
		curve = append(curve, maxStep+1e-16)
		if maxStep < 1e-16 {
			break
		}
	}

	for k := 0; k < deg; k++ {
		zr, _ := zb[k].Re.Float64()
		zi, _ := zb[k].Im.Float64()
		if math.Abs(zi) < 1e-13 {
			zi = 0.0
		}
		z[k] = complex(zr, zi)
	}
	return z, curve
}
"""
    starter_main = "package main\nfunc main() {}\n"
    locked_driver = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/big"
	"math/cmplx"
	"os"
)

type Cfg struct {
	Mode int `json:"mode"`
}

func mulRealBig(p []*big.Float, r float64) []*big.Float {
	rb := new(big.Float).SetPrec(128).SetFloat64(r)
	q := make([]*big.Float, len(p)+1)
	for i := range q { q[i] = new(big.Float).SetPrec(128) }
	for i := range p {
		prod := new(big.Float).SetPrec(128).Mul(p[i], rb)
		q[i].Sub(q[i], prod)
		q[i+1].Add(q[i+1], p[i])
	}
	return q
}

func mulConjBig(p []*big.Float, a, b float64) []*big.Float {
	c0 := new(big.Float).SetPrec(128).SetFloat64(a*a + b*b)
	c1 := new(big.Float).SetPrec(128).SetFloat64(-2.0 * a)
	q := make([]*big.Float, len(p)+2)
	for i := range q { q[i] = new(big.Float).SetPrec(128) }
	for i := range p {
		q[i].Add(q[i], new(big.Float).SetPrec(128).Mul(p[i], c0))
		q[i+1].Add(q[i+1], new(big.Float).SetPrec(128).Mul(p[i], c1))
		q[i+2].Add(q[i+2], p[i])
	}
	return q
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	cfg := Cfg{Mode: 0}
	_ = json.Unmarshal(raw, &cfg)

	poly := []*big.Float{new(big.Float).SetPrec(128).SetFloat64(1.0)}
	var trueRoots []complex128

	if cfg.Mode == 0 {
		for k := 1; k <= 12; k++ {
			r := float64(k) * 0.5
			trueRoots = append(trueRoots, complex(r, 0))
			poly = mulRealBig(poly, r)
		}
	} else if cfg.Mode == 1 {
		reals := []float64{-1.5, -1.46, -1.42, 0.75, 0.78, 2.25}
		for _, r := range reals {
			trueRoots = append(trueRoots, complex(r, 0))
			poly = mulRealBig(poly, r)
		}
		pairs := [][2]float64{{0.25, 1.0}, {0.29, 1.02}, {-0.75, 1.25}}
		for _, pr := range pairs {
			trueRoots = append(trueRoots, complex(pr[0], pr[1]), complex(pr[0], -pr[1]))
			poly = mulConjBig(poly, pr[0], pr[1])
		}
	} else {
		for k := 1; k <= 14; k++ {
			r := float64(k) * 0.25
			trueRoots = append(trueRoots, complex(r, 0))
			poly = mulRealBig(poly, r)
		}
	}

	coeffs := make([]float64, len(poly))
	for i, bf := range poly {
		coeffs[i], _ = bf.Float64()
	}

	found, curve := FindAllRoots(coeffs)
	deg := len(trueRoots)
	okSz := len(found) == deg
	maxErr := 10.0
	if okSz {
		used := make([]bool, deg)
		maxErr = 0.0
		for i := 0; i < deg; i++ {
			bestJ := -1
			bd := 1e30
			for j := 0; j < deg; j++ {
				if used[j] { continue }
				d := cmplx.Abs(trueRoots[i] - found[j])
				if d < bd { bd = d; bestJ = j }
			}
			if bestJ >= 0 { used[bestJ] = true }
			if bd > maxErr { maxErr = bd }
		}
	}
	ok := okSz && !math.IsNaN(maxErr) && maxErr <= 1e-11
	gain := 0.1
	if ok {
		gain = math.Min(16.0, -math.Log10(maxErr+1e-16)/3.0)
	}
	if len(curve) < 2 {
		curve = []float64{maxErr*10.0 + 1e-15, maxErr + 1e-15}
	}
	out := map[string]any{
		"accuracy_passed": ok,
		"rel_residual":    maxErr,
		"speedup":         gain,
		"residual_curve":  curve,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    return {
        "slug": "JuliaMath/Polynomials.jl",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "6d_illcond_polyroots_go",
        "lang": "go",
        "mode": "visual_residual_debug",
        "target_tol": 1e-11,
        "starter": {"go.mod": go_mod, "poly.go": starter_eval, "roots.go": starter_roots, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "poly.go": gold_eval, "roots.go": gold_roots, "main.go": starter_main},
        "locked_driver": {"main.go": locked_driver},
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"mode": 0})],
        "private_cases": [
            num_case([], {"mode": 1}),
            num_case([], {"mode": 2}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go high-degree ill-conditioned polynomial rootfinder accompanied by upstream `JuliaMath/Polynomials.jl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `poly.go`: high-precision polynomial and derivative evaluation (`EvalPolyDeriv` and supporting precision helpers).\n"
            "- `roots.go`: `FindAllRoots(coeffs []float64) ([]complex128, []float64)` finding all `deg` complex roots of ascending-degree real polynomials.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs sequential `complex128` updates with synthetic deflation, incurring large deflation errors on Wilkinson-like and tightly clustered polynomials.\n"
            "- Accuracy SLA: maximum matched complex root error `max_root_err <= 1e-11` across all roots."
        ),
        "think_design": "I will implement 128-bit `math/big.Float` complex polynomial evaluation in `poly.go` and a two-stage deflation-free simultaneous root iteration (`complex128` warm-start followed by 128-bit polishing) in `roots.go`.",
        "summary": "Implemented 128-bit complex polynomial evaluation in `poly.go` and two-stage simultaneous deflation-free rootfinding in `roots.go`, reaching `< 1e-12` root error on Wilkinson-like and clustered polynomials.",
    }


# =============================================================================
# Task 35 (6e, train, Python, TransformRepoEnv): FluxML/Zygote.jl — Source-to-Source AD Compiler
# =============================================================================

def _spec_6e_py_zygote() -> dict[str, Any]:
    ir_py = """import cmath, math


def eval_op(op, args, is_complex=False):
    m = cmath if is_complex else math
    if op == "const":
        return complex(args[0], 0.0) if is_complex else float(args[0])
    if op == "copy":
        return args[0]
    if op == "add":
        return args[0] + args[1]
    if op == "sub":
        return args[0] - args[1]
    if op == "mul":
        return args[0] * args[1]
    if op == "div":
        return args[0] / args[1]
    if op == "sin":
        return m.sin(args[0])
    if op == "cos":
        return m.cos(args[0])
    if op == "exp":
        return m.exp(args[0])
    if op == "sq":
        return args[0] * args[0]
    raise ValueError(f"Unknown op: {op}")


def eval_program_primal(prog, inputs, is_complex=False):
    funcs = prog["functions"]
    def run_fn(fname, arg_vals):
        fn = funcs[fname]
        env = {p: v for p, v in zip(fn["params"], arg_vals)}
        for stmt in fn["body"]:
            kind = stmt["kind"]
            if kind == "op":
                vals = [env[a] if isinstance(a, str) else (complex(a, 0.0) if is_complex else float(a)) for a in stmt["args"]]
                env[stmt["out"]] = eval_op(stmt["op"], vals, is_complex=is_complex)
            elif kind == "call":
                vals = [env[a] for a in stmt["args"]]
                env[stmt["out"]] = run_fn(stmt["callee"], vals)
            elif kind == "loop":
                steps = int(stmt["steps"])
                for _ in range(steps):
                    for bs in stmt["body"]:
                        if bs["kind"] == "op":
                            vals = [env[a] if isinstance(a, str) else (complex(a, 0.0) if is_complex else float(a)) for a in bs["args"]]
                            env[bs["out"]] = eval_op(bs["op"], vals, is_complex=is_complex)
                        elif bs["kind"] == "call":
                            vals = [env[a] for a in bs["args"]]
                            env[bs["out"]] = run_fn(bs["callee"], vals)
        return env[fn["ret"]]
    return run_fn("main", inputs)


def complex_step_grad(prog, inputs):
    h = 1e-30
    grad = []
    for i in range(len(inputs)):
        cinp = [complex(x, h if j == i else 0.0) for j, x in enumerate(inputs)]
        val = eval_program_primal(prog, cinp, is_complex=True)
        grad.append(val.imag / h)
    return grad
"""
    starter_comp = """def compile_reverse_adjoint(prog, tape_cap):
    # Naive placeholder returning empty compiled adjoint structure
    return {
        "params": list(prog["functions"]["main"]["params"]),
        "tape_cap": int(tape_cap),
        "sections": [],
        "emitted_adjoint_ops": 0,
    }
"""
    starter_rt = """from ir import eval_program_primal


def run_compiled_adjoint(prog, compiled, inputs):
    # Naive coarse finite-difference fallback (fails 1e-11 precision and adjoint emission checks!)
    h = 1e-4
    val = eval_program_primal(prog, inputs, is_complex=False)
    grad = []
    for i in range(len(inputs)):
        xp = list(inputs)
        xp[i] += h
        grad.append((eval_program_primal(prog, xp, is_complex=False) - val) / h)
    return {
        "value": val,
        "grad": grad,
        "peak_tape": 0,
        "emitted_adjoint_ops": compiled.get("emitted_adjoint_ops", 0),
    }
"""
    gold_comp = """import math


def _inline_body(funcs, body, prefix, var_map, counter):
    flat = []
    for stmt in body:
        kind = stmt["kind"]
        if kind == "op":
            args = [var_map[a] if isinstance(a, str) else float(a) for a in stmt["args"]]
            out_name = f"{prefix}v{counter[0]}"
            counter[0] += 1
            var_map[stmt["out"]] = out_name
            flat.append({"kind": "op", "op": stmt["op"], "args": args, "out": out_name})
        elif kind == "call":
            callee = funcs[stmt["callee"]]
            sub_map = {}
            for p, a in zip(callee["params"], stmt["args"]):
                sub_map[p] = var_map[a]
            sub_ops = _inline_body(funcs, callee["body"], f"{prefix}{stmt['callee']}_{counter[0]}_", sub_map, counter)
            flat.extend(sub_ops)
            var_map[stmt["out"]] = sub_map[callee["ret"]]
        elif kind == "loop":
            # Keep loop structured so we can emit stride-checkpointed reverse-mode code!
            steps = int(stmt["steps"])
            # Identify state variables read/written across loop iterations
            written = []
            for bs in stmt["body"]:
                if bs["out"] not in written:
                    written.append(bs["out"])
            # Ensure all state vars have a single canonical loop-carried register name
            state_vars = [v for v in written if v in var_map]
            init_map = {v: var_map[v] for v in state_vars}
            body_var_map = dict(var_map)
            # Inline one loop iteration body symbolically using fixed state slot names
            iter_ops = _inline_body(funcs, stmt["body"], f"{prefix}lp{counter[0]}_", body_var_map, counter)
            # Record end-of-iteration bindings back into state_vars
            update_pairs = [(v, body_var_map[v]) for v in state_vars]
            flat.append({
                "kind": "loop",
                "steps": steps,
                "state_vars": state_vars,
                "init_map": init_map,
                "iter_ops": iter_ops,
                "update_pairs": update_pairs,
            })
            # After loop, var_map points to canonical state var names
            for v in state_vars:
                var_map[v] = f"__loop_out_{counter[0]}_{v}"
            flat[-1]["out_map"] = {v: var_map[v] for v in state_vars}
            counter[0] += 1
    return flat


def _emit_adjoint_for_ops(ops):
    # Source-to-source reverse-mode adjoint instruction emission for a straight-line SSA block
    adj_ops = []
    for st in reversed(ops):
        op = st["op"]
        out = st["out"]
        args = st["args"]
        if op == "const":
            continue
        elif op == "copy":
            adj_ops.append({"adj_op": "accum", "dst": args[0], "src_adj": out})
        elif op == "add":
            if isinstance(args[0], str):
                adj_ops.append({"adj_op": "accum", "dst": args[0], "src_adj": out})
            if isinstance(args[1], str):
                adj_ops.append({"adj_op": "accum", "dst": args[1], "src_adj": out})
        elif op == "sub":
            if isinstance(args[0], str):
                adj_ops.append({"adj_op": "accum", "dst": args[0], "src_adj": out})
            if isinstance(args[1], str):
                adj_ops.append({"adj_op": "accum_neg", "dst": args[1], "src_adj": out})
        elif op == "mul":
            if isinstance(args[0], str):
                adj_ops.append({"adj_op": "accum_mul", "dst": args[0], "src_adj": out, "factor": args[1]})
            if isinstance(args[1], str):
                adj_ops.append({"adj_op": "accum_mul", "dst": args[1], "src_adj": out, "factor": args[0]})
        elif op == "div":
            if isinstance(args[0], str):
                adj_ops.append({"adj_op": "accum_div_num", "dst": args[0], "src_adj": out, "den": args[1]})
            if isinstance(args[1], str):
                adj_ops.append({"adj_op": "accum_div_den", "dst": args[1], "src_adj": out, "num": args[0], "den": args[1]})
        elif op == "sin":
            adj_ops.append({"adj_op": "accum_cos", "dst": args[0], "src_adj": out, "x": args[0]})
        elif op == "cos":
            adj_ops.append({"adj_op": "accum_neg_sin", "dst": args[0], "src_adj": out, "x": args[0]})
        elif op == "exp":
            adj_ops.append({"adj_op": "accum_mul", "dst": args[0], "src_adj": out, "factor": out})
        elif op == "sq":
            adj_ops.append({"adj_op": "accum_2mul", "dst": args[0], "src_adj": out, "x": args[0]})
    return adj_ops


def compile_reverse_adjoint(prog, tape_cap):
    funcs = prog["functions"]
    main_fn = funcs["main"]
    params = list(main_fn["params"])
    var_map = {p: p for p in params}
    counter = [0]
    flat = _inline_body(funcs, main_fn["body"], "m_", var_map, counter)
    ret_var = var_map[main_fn["ret"]]

    # Partition straight-line segments and checkpointed loops; emit explicit adjoint code for each
    sections = []
    cur_ops = []
    total_adj_ops = 0

    def flush_straight():
        nonlocal cur_ops, total_adj_ops
        if cur_ops:
            adj = _emit_adjoint_for_ops(cur_ops)
            total_adj_ops += len(adj)
            sections.append({"kind": "straight", "primal_ops": cur_ops, "adjoint_ops": adj})
            cur_ops = []

    for item in flat:
        if item["kind"] == "op":
            cur_ops.append(item)
        else:
            flush_straight()
            steps = item["steps"]
            n_state = max(1, len(item["state_vars"]))
            n_iter_ops = max(1, len(item["iter_ops"]))
            # Choose stride checkpointing so (n_checkpoints * n_state + stride * n_iter_ops) stays strictly <= tape_cap
            best_stride = 1
            best_peak = 10**9
            for stride in range(1, steps + 1):
                n_ckpts = (steps + stride - 1) // stride + 1
                peak = n_ckpts * n_state + stride * n_iter_ops
                if peak <= tape_cap:
                    best_stride = stride
                    best_peak = peak
                    break
                if peak < best_peak:
                    best_peak = peak
                    best_stride = stride
            adj_iter = _emit_adjoint_for_ops(item["iter_ops"])
            total_adj_ops += len(adj_iter)
            sections.append({
                "kind": "checkpoint_loop",
                "steps": steps,
                "stride": best_stride,
                "state_vars": item["state_vars"],
                "init_map": item["init_map"],
                "out_map": item["out_map"],
                "iter_ops": item["iter_ops"],
                "update_pairs": item["update_pairs"],
                "adjoint_iter_ops": adj_iter,
            })
    flush_straight()

    return {
        "params": params,
        "ret_var": ret_var,
        "tape_cap": int(tape_cap),
        "sections": sections,
        "emitted_adjoint_ops": total_adj_ops,
    }
"""
    gold_rt = """import math
from ir import eval_op


def _exec_ops(ops, env):
    for st in ops:
        vals = [env[a] if isinstance(a, str) else float(a) for a in st["args"]]
        env[st["out"]] = eval_op(st["op"], vals, is_complex=False)


def _exec_adjoint_ops(adj_ops, primal_env, adj):
    def get_p(x):
        return primal_env[x] if isinstance(x, str) else float(x)
    for st in adj_ops:
        op = st["adj_op"]
        g = adj.get(st["src_adj"], 0.0)
        if g == 0.0:
            continue
        dst = st["dst"]
        if op == "accum":
            adj[dst] = adj.get(dst, 0.0) + g
        elif op == "accum_neg":
            adj[dst] = adj.get(dst, 0.0) - g
        elif op == "accum_mul":
            adj[dst] = adj.get(dst, 0.0) + g * get_p(st["factor"])
        elif op == "accum_div_num":
            adj[dst] = adj.get(dst, 0.0) + g / get_p(st["den"])
        elif op == "accum_div_den":
            d = get_p(st["den"])
            adj[dst] = adj.get(dst, 0.0) - g * get_p(st["num"]) / (d * d)
        elif op == "accum_cos":
            adj[dst] = adj.get(dst, 0.0) + g * math.cos(get_p(st["x"]))
        elif op == "accum_neg_sin":
            adj[dst] = adj.get(dst, 0.0) - g * math.sin(get_p(st["x"]))
        elif op == "accum_2mul":
            adj[dst] = adj.get(dst, 0.0) + g * 2.0 * get_p(st["x"])


def run_compiled_adjoint(prog, compiled, inputs):
    _ = prog
    env = {p: float(v) for p, v in zip(compiled["params"], inputs)}
    tape_live = 0
    peak_tape = 0

    def bump(delta):
        nonlocal tape_live, peak_tape
        tape_live += delta
        if tape_live > peak_tape:
            peak_tape = tape_live

    # Forward pass: record straight-line primal values and stride checkpoints ONLY (not every loop step!)
    saved = []
    for sec in compiled["sections"]:
        if sec["kind"] == "straight":
            _exec_ops(sec["primal_ops"], env)
            snap = {st["out"]: env[st["out"]] for st in sec["primal_ops"]}
            for st in sec["primal_ops"]:
                for a in st["args"]:
                    if isinstance(a, str) and a not in snap:
                        snap[a] = env[a]
            bump(len(sec["primal_ops"]))
            saved.append(snap)
        else:
            steps = sec["steps"]
            stride = sec["stride"]
            state_vars = sec["state_vars"]
            # Initialize loop-local state
            local_env = dict(env)
            for v in state_vars:
                local_env[v] = env[sec["init_map"][v]]
            ckpts = {}
            for s in range(steps):
                if s % stride == 0:
                    ckpts[s] = {v: local_env[v] for v in state_vars}
                    bump(len(state_vars))
                _exec_ops(sec["iter_ops"], local_env)
                next_vals = {v: local_env[src] for v, src in sec["update_pairs"]}
                for v, val in next_vals.items():
                    local_env[v] = val
            for v in state_vars:
                env[sec["out_map"][v]] = local_env[v]
            saved.append({"ckpts": ckpts, "base_env": dict(env)})

    primal_val = env[compiled["ret_var"]]

    # Reverse pass executing emitted adjoint instructions and recomputing stride segments from checkpoints
    adj = {compiled["ret_var"]: 1.0}
    for sec, sv in zip(reversed(compiled["sections"]), reversed(saved)):
        if sec["kind"] == "straight":
            _exec_adjoint_ops(sec["adjoint_ops"], sv, adj)
            bump(-len(sec["primal_ops"]))
        else:
            steps = sec["steps"]
            stride = sec["stride"]
            state_vars = sec["state_vars"]
            ckpts = sv["ckpts"]
            base_env = sv["base_env"]

            # Seed loop adjoint state from out_map
            loop_adj = {v: adj.get(sec["out_map"][v], 0.0) for v in state_vars}

            # Walk blocks backward from last checkpoint to 0
            starts = sorted(ckpts.keys(), reverse=True)
            for b_idx, start_s in enumerate(starts):
                end_s = steps if b_idx == 0 else starts[b_idx - 1]
                # Recompute forward from checkpoint `start_s` to `end_s` storing local segment tape
                seg_snaps = []
                cur = dict(base_env)
                for v in state_vars:
                    cur[v] = ckpts[start_s][v]
                for s in range(start_s, end_s):
                    step_env = dict(cur)
                    _exec_ops(sec["iter_ops"], step_env)
                    seg_snaps.append(step_env)
                    bump(len(sec["iter_ops"]))
                    for v, src in sec["update_pairs"]:
                        cur[v] = step_env[src]

                # Reverse through local segment
                for step_env in reversed(seg_snaps):
                    step_adj = {}
                    for v, src in sec["update_pairs"]:
                        step_adj[src] = step_adj.get(src, 0.0) + loop_adj.get(v, 0.0)
                    _exec_adjoint_ops(sec["adjoint_iter_ops"], step_env, step_adj)
                    # Propagate gradients into next-earlier loop state AND into loop-invariant outer variables
                    new_loop_adj = {}
                    for v in state_vars:
                        new_loop_adj[v] = step_adj.get(v, 0.0)
                    for k_var, g_val in step_adj.items():
                        if k_var not in state_vars and not k_var.startswith("m_lp") and g_val != 0.0:
                            adj[k_var] = adj.get(k_var, 0.0) + g_val
                    loop_adj = new_loop_adj
                    bump(-len(sec["iter_ops"]))

                # Free consumed checkpoint
                bump(-len(state_vars))

            # Propagate loop entry adjoints back to init_map
            for v in state_vars:
                init_var = sec["init_map"][v]
                adj[init_var] = adj.get(init_var, 0.0) + loop_adj.get(v, 0.0)

    grad = [round(adj.get(p, 0.0), 12) for p in compiled["params"]]
    return {
        "value": round(primal_val, 12),
        "grad": grad,
        "peak_tape": peak_tape,
        "emitted_adjoint_ops": compiled["emitted_adjoint_ops"],
    }
"""
    main_py = """import json, sys
from ir import complex_step_grad, eval_program_primal
from ad_compiler import compile_reverse_adjoint
from runtime import run_compiled_adjoint


def main():
    req = json.loads(sys.stdin.read())
    prog = req["program"]
    inputs = [float(x) for x in req["inputs"]]
    tape_cap = int(req["tape_cap"])

    compiled = compile_reverse_adjoint(prog, tape_cap)
    res = run_compiled_adjoint(prog, compiled, inputs)
    ref_val = eval_program_primal(prog, inputs, is_complex=False)
    ref_grad = complex_step_grad(prog, inputs)

    val_err = abs(float(res["value"]) - ref_val)
    max_g_err = max((abs(a - b) for a, b in zip(res["grad"], ref_grad)), default=1.0)
    ok_grad = (len(res["grad"]) == len(ref_grad) and val_err <= 1e-11 and max_g_err <= 1e-11)
    tape_ok = (0 < int(res["peak_tape"]) <= tape_cap)
    adj_ok = (int(res["emitted_adjoint_ops"]) >= 8)

    print(json.dumps({
        "value": round(float(res["value"]), 10),
        "grad": [round(float(g), 10) for g in res["grad"]],
        "grad_within_1e11": ok_grad,
        "tape_within_cap": tape_ok,
        "emitted_adjoint_ok": adj_ok,
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
"""

    def _mk_prog(steps: int, c_val: float) -> dict[str, Any]:
        return {
            "functions": {
                "step_fn": {
                    "params": ["u", "v", "k"],
                    "body": [
                        {"kind": "op", "op": "sin", "args": ["u"], "out": "su"},
                        {"kind": "op", "op": "mul", "args": ["k", "su"], "out": "ks"},
                        {"kind": "op", "op": "sub", "args": ["v", "ks"], "out": "t1"},
                        {"kind": "op", "op": "mul", "args": [0.15, "t1"], "out": "dt"},
                        {"kind": "op", "op": "add", "args": ["u", "dt"], "out": "un"},
                    ],
                    "ret": "un",
                },
                "main": {
                    "params": ["x0", "x1", "k"],
                    "body": [
                        {"kind": "op", "op": "copy", "args": ["x0"], "out": "u"},
                        {"kind": "op", "op": "copy", "args": ["x1"], "out": "v"},
                        {
                            "kind": "loop",
                            "steps": steps,
                            "body": [
                                {"kind": "call", "callee": "step_fn", "args": ["u", "v", "k"], "out": "u_next"},
                                {"kind": "op", "op": "cos", "args": ["u_next"], "out": "cu"},
                                {"kind": "op", "op": "mul", "args": [c_val, "cu"], "out": "dv"},
                                {"kind": "op", "op": "add", "args": ["v", "dv"], "out": "v_next"},
                                {"kind": "op", "op": "copy", "args": ["u_next"], "out": "u"},
                                {"kind": "op", "op": "copy", "args": ["v_next"], "out": "v"},
                            ],
                        },
                        {"kind": "op", "op": "sq", "args": ["u"], "out": "u2"},
                        {"kind": "op", "op": "sq", "args": ["v"], "out": "v2"},
                        {"kind": "op", "op": "add", "args": ["u2", "v2"], "out": "energy"},
                        {"kind": "op", "op": "exp", "args": ["u"], "out": "eu"},
                        {"kind": "op", "op": "mul", "args": [0.25, "eu"], "out": "term"},
                        {"kind": "op", "op": "add", "args": ["energy", "term"], "out": "loss"},
                    ],
                    "ret": "loss",
                },
            }
        }

    pub_inputs = [
        {"program": _mk_prog(36, 0.12), "inputs": [0.45, -0.35, 0.85], "tape_cap": 110},
        {"program": _mk_prog(48, 0.10), "inputs": [-0.25, 0.60, 0.70], "tape_cap": 125},
    ]
    priv_inputs = [
        {"program": _mk_prog(64, 0.08), "inputs": [0.75, 0.20, 0.95], "tape_cap": 145},
        {"program": _mk_prog(80, 0.09), "inputs": [-0.50, -0.40, 0.65], "tape_cap": 160},
    ]
    return {
        "slug": "FluxML/Zygote.jl",
        "lic": "MIT",
        "split": "train",
        "subtrack": "6e_source_to_source_ad_py",
        "lang": "python",
        "starter": {"ir.py": ir_py, "ad_compiler.py": starter_comp, "runtime.py": starter_rt, "main.py": main_py},
        "gold": {"ir.py": ir_py, "ad_compiler.py": gold_comp, "runtime.py": gold_rt, "main.py": main_py},
        "contract": contract_py("main.py"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-file pure-Python (standard library only) source-to-source reverse-mode automatic differentiation compiler accompanied by upstream `FluxML/Zygote.jl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `ir.py`: multi-function numerical IR evaluator (`eval_op`, `eval_program_primal`) supporting `add, sub, mul, div, sin, cos, exp, sq, copy`, helper `call`s, and bounded `loop` blocks, plus a complex-step derivative oracle.\n"
            "- `ad_compiler.py`: `compile_reverse_adjoint(prog, tape_cap)` transforms a multi-function program into an explicit compiled reverse-mode adjoint representation obeying the live tape memory budget `tape_cap` (far smaller than storing every unrolled loop step!).\n"
            "- `runtime.py`: `run_compiled_adjoint(prog, compiled, inputs)` executes the compiled forward/reverse adjoint program while tracking live tape slots `peak_tape`, returning `{value, grad, peak_tape, emitted_adjoint_ops}`.\n"
            "- `main.py`: reads `{program, inputs, tape_cap}` from stdin and outputs JSON verifying exact gradients within `1e-11`, `0 < peak_tape <= tape_cap`, and non-trivial emitted adjoint instructions.\n\n"
            "### Requirements\n"
            "- Gradient accuracy `<= 1e-11` across multi-function calls and long loops (`36–80` steps).\n"
            "- Strict live tape memory cap `0 < peak_tape <= tape_cap`."
        ),
        "think_design": "I will implement call inlining, explicit reverse-mode adjoint instruction emission, and bounded-memory stride checkpoint planning in `ad_compiler.py`, and execute the checkpointed forward/recompute/reverse adjoint pass while accounting for live tape slots in `runtime.py`.",
        "summary": "Implemented multi-function source-to-source reverse-mode adjoint compilation with stride checkpointing in `ad_compiler.py` and tape-bounded adjoint execution in `runtime.py`, achieving `< 1e-12` gradient error strictly under `tape_cap`.",
    }


# =============================================================================
# Task 36 (6f, dev, Rust, TransformRepoEnv): EnzymeAD/Enzyme — Source-to-Source AD in Rust
# =============================================================================

def _spec_6f_rust_enzyme() -> dict[str, Any]:
    ir_rs = """#[derive(Clone, Debug)]
pub enum Arg {
    Var(String),
    Lit(f64),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Op { op: String, args: Vec<Arg>, out: String },
    Call { callee: String, args: Vec<String>, out: String },
    Loop { steps: usize, body: Vec<Stmt> },
}

#[derive(Clone, Debug)]
pub struct FuncDef {
    pub name: String,
    pub params: Vec<String>,
    pub body: Vec<Stmt>,
    pub ret: String,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub funcs: Vec<FuncDef>,
    pub inputs: Vec<f64>,
    pub tape_cap: usize,
}

pub fn parse_program(text: &str) -> Program {
    let mut funcs = Vec::new();
    let mut inputs = Vec::new();
    let mut tape_cap = 128usize;

    let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    let mut i = 0usize;
    while i < lines.len() {
        let ln = lines[i];
        if let Some(rest) = ln.strip_prefix("INPUTS ") {
            inputs = rest.split_whitespace().map(|s| s.parse::<f64>().unwrap()).collect();
            i += 1;
        } else if let Some(rest) = ln.strip_prefix("TAPE_CAP ") {
            tape_cap = rest.trim().parse::<usize>().unwrap();
            i += 1;
        } else if let Some(rest) = ln.strip_prefix("FN ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            let name = parts[0].to_string();
            let params: Vec<String> = parts[1..].iter().map(|s| s.to_string()).collect();
            i += 1;
            let (body, ret) = parse_block(&lines, &mut i, true);
            funcs.push(FuncDef { name, params, body, ret });
        } else {
            i += 1;
        }
    }
    Program { funcs, inputs, tape_cap }
}

fn parse_arg(tok: &str) -> Arg {
    if let Ok(v) = tok.parse::<f64>() {
        Arg::Lit(v)
    } else {
        Arg::Var(tok.to_string())
    }
}

fn parse_block(lines: &[&str], i: &mut usize, expect_ret: bool) -> (Vec<Stmt>, String) {
    let mut stmts = Vec::new();
    let mut ret = String::new();
    while *i < lines.len() {
        let ln = lines[*i];
        *i += 1;
        if ln == "END" {
            break;
        } else if let Some(rest) = ln.strip_prefix("RET ") {
            ret = rest.trim().to_string();
            if !expect_ret { break; }
        } else if let Some(rest) = ln.strip_prefix("LOOP ") {
            let steps: usize = rest.trim().parse().unwrap();
            let (body, _) = parse_block(lines, i, false);
            stmts.push(Stmt::Loop { steps, body });
        } else {
            // out = op a [b]  OR  out = call callee a b ...
            let eq: Vec<&str> = ln.splitn(2, '=').collect();
            let out = eq[0].trim().to_string();
            let rhs: Vec<&str> = eq[1].trim().split_whitespace().collect();
            if rhs[0] == "call" {
                let callee = rhs[1].to_string();
                let args: Vec<String> = rhs[2..].iter().map(|s| s.to_string()).collect();
                stmts.push(Stmt::Call { callee, args, out });
            } else {
                let op = rhs[0].to_string();
                let args: Vec<Arg> = rhs[1..].iter().map(|s| parse_arg(s)).collect();
                stmts.push(Stmt::Op { op, args, out });
            }
        }
    }
    (stmts, ret)
}

#[derive(Clone, Copy)]
pub struct Cpx(pub f64, pub f64);
impl Cpx {
    pub fn add(self, o: Self) -> Self { Self(self.0 + o.0, self.1 + o.1) }
    pub fn sub(self, o: Self) -> Self { Self(self.0 - o.0, self.1 - o.1) }
    pub fn mul(self, o: Self) -> Self { Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0) }
    pub fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    pub fn sin(self) -> Self { Self(self.0.sin() * self.1.cosh(), self.0.cos() * self.1.sinh()) }
    pub fn cos(self) -> Self { Self(self.0.cos() * self.1.cosh(), -self.0.sin() * self.1.sinh()) }
    pub fn exp(self) -> Self { let e = self.0.exp(); Self(e * self.1.cos(), e * self.1.sin()) }
}

pub fn eval_primal_cpx(prog: &Program, inputs: &[Cpx]) -> Cpx {
    use std::collections::BTreeMap;
    fn run_fn(prog: &Program, fname: &str, args: &[Cpx]) -> Cpx {
        let f = prog.funcs.iter().find(|x| x.name == fname).unwrap();
        let mut env: BTreeMap<String, Cpx> = BTreeMap::new();
        for (p, &v) in f.params.iter().zip(args.iter()) { env.insert(p.clone(), v); }
        fn run_stmts(prog: &Program, stmts: &[Stmt], env: &mut BTreeMap<String, Cpx>) {
            for s in stmts {
                match s {
                    Stmt::Op { op, args, out } => {
                        let v: Vec<Cpx> = args.iter().map(|a| match a {
                            Arg::Var(nm) => env[nm],
                            Arg::Lit(c) => Cpx(*c, 0.0),
                        }).collect();
                        let r = match op.as_str() {
                            "copy" => v[0],
                            "add" => v[0].add(v[1]),
                            "sub" => v[0].sub(v[1]),
                            "mul" => v[0].mul(v[1]),
                            "div" => v[0].div(v[1]),
                            "sin" => v[0].sin(),
                            "cos" => v[0].cos(),
                            "exp" => v[0].exp(),
                            "sq" => v[0].mul(v[0]),
                            _ => panic!("unknown op"),
                        };
                        env.insert(out.clone(), r);
                    }
                    Stmt::Call { callee, args, out } => {
                        let cv: Vec<Cpx> = args.iter().map(|nm| env[nm]).collect();
                        let r = run_fn(prog, callee, &cv);
                        env.insert(out.clone(), r);
                    }
                    Stmt::Loop { steps, body } => {
                        for _ in 0..*steps { run_stmts(prog, body, env); }
                    }
                }
            }
        }
        run_stmts(prog, &f.body, &mut env);
        env[&f.ret]
    }
    run_fn(prog, "main", inputs)
}
"""
    starter_cg = """use crate::ir::Program;

#[derive(Clone, Debug)]
pub struct AdjointProgram {
    pub params: Vec<String>,
    pub tape_cap: usize,
    pub emitted_adjoint_ops: usize,
}

pub fn compile_adjoint(prog: &Program) -> AdjointProgram {
    let main_f = prog.funcs.iter().find(|f| f.name == "main").unwrap();
    AdjointProgram {
        params: main_f.params.clone(),
        tape_cap: prog.tape_cap,
        emitted_adjoint_ops: 0,
    }
}
"""
    starter_vm = """use crate::ad_codegen::AdjointProgram;
use crate::ir::{eval_primal_cpx, Cpx, Program};

pub struct AdResult {
    pub value: f64,
    pub grad: Vec<f64>,
    pub peak_tape: usize,
    pub emitted_adjoint_ops: usize,
}

pub fn run_adjoint(prog: &Program, adj: &AdjointProgram) -> AdResult {
    // Naive coarse finite-difference fallback
    let base: Vec<Cpx> = prog.inputs.iter().map(|&x| Cpx(x, 0.0)).collect();
    let v0 = eval_primal_cpx(prog, &base).0;
    let h = 1e-4;
    let mut grad = Vec::new();
    for i in 0..prog.inputs.len() {
        let mut p = base.clone();
        p[i] = Cpx(prog.inputs[i] + h, 0.0);
        grad.push((eval_primal_cpx(prog, &p).0 - v0) / h);
    }
    AdResult { value: v0, grad, peak_tape: 0, emitted_adjoint_ops: adj.emitted_adjoint_ops }
}
"""
    gold_cg = """use crate::ir::{Arg, FuncDef, Program, Stmt};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct FlatOp {
    pub op: String,
    pub args: Vec<Arg>,
    pub out: String,
}

#[derive(Clone, Debug)]
pub enum AdjOp {
    Accum { dst: String, src_adj: String },
    AccumNeg { dst: String, src_adj: String },
    AccumMul { dst: String, src_adj: String, factor: Arg },
    AccumDivNum { dst: String, src_adj: String, den: Arg },
    AccumDivDen { dst: String, src_adj: String, num: Arg, den: Arg },
    AccumCos { dst: String, src_adj: String, x: Arg },
    AccumNegSin { dst: String, src_adj: String, x: Arg },
    Accum2Mul { dst: String, src_adj: String, x: Arg },
}

#[derive(Clone, Debug)]
pub enum Section {
    Straight {
        primal_ops: Vec<FlatOp>,
        adjoint_ops: Vec<AdjOp>,
    },
    CheckpointedLoop {
        steps: usize,
        stride: usize,
        state_vars: Vec<String>,
        init_map: BTreeMap<String, String>,
        out_map: BTreeMap<String, String>,
        iter_ops: Vec<FlatOp>,
        update_pairs: Vec<(String, String)>,
        adjoint_iter_ops: Vec<AdjOp>,
    },
}

#[derive(Clone, Debug)]
pub struct AdjointProgram {
    pub params: Vec<String>,
    pub ret_var: String,
    pub tape_cap: usize,
    pub sections: Vec<Section>,
    pub emitted_adjoint_ops: usize,
}

enum FlatItem {
    Op(FlatOp),
    Loop {
        steps: usize,
        state_vars: Vec<String>,
        init_map: BTreeMap<String, String>,
        out_map: BTreeMap<String, String>,
        iter_ops: Vec<FlatOp>,
        update_pairs: Vec<(String, String)>,
    },
}

fn find_fn<'a>(funcs: &'a [FuncDef], name: &str) -> &'a FuncDef {
    funcs.iter().find(|f| f.name == name).unwrap()
}

fn inline_stmts(
    funcs: &[FuncDef],
    stmts: &[Stmt],
    prefix: &str,
    vmap: &mut BTreeMap<String, String>,
    cnt: &mut usize,
) -> Vec<FlatItem> {
    let mut out = Vec::new();
    for st in stmts {
        match st {
            Stmt::Op { op, args, out: dst } => {
                let margs: Vec<Arg> = args.iter().map(|a| match a {
                    Arg::Var(v) => Arg::Var(vmap[v].clone()),
                    Arg::Lit(c) => Arg::Lit(*c),
                }).collect();
                let name = format!("{}v{}", prefix, *cnt);
                *cnt += 1;
                vmap.insert(dst.clone(), name.clone());
                out.push(FlatItem::Op(FlatOp { op: op.clone(), args: margs, out: name }));
            }
            Stmt::Call { callee, args, out: dst } => {
                let cf = find_fn(funcs, callee);
                let mut smap = BTreeMap::new();
                for (p, a) in cf.params.iter().zip(args.iter()) {
                    smap.insert(p.clone(), vmap[a].clone());
                }
                let pfx = format!("{}{}_{}_", prefix, callee, *cnt);
                *cnt += 1;
                let sub = inline_stmts(funcs, &cf.body, &pfx, &mut smap, cnt);
                out.extend(sub);
                vmap.insert(dst.clone(), smap[&cf.ret].clone());
            }
            Stmt::Loop { steps, body } => {
                let mut written = Vec::new();
                for bs in body {
                    let nm = match bs {
                        Stmt::Op { out: d, .. } | Stmt::Call { out: d, .. } => d.clone(),
                        Stmt::Loop { .. } => continue,
                    };
                    if !written.contains(&nm) { written.push(nm); }
                }
                let state_vars: Vec<String> = written.into_iter().filter(|v| vmap.contains_key(v)).collect();
                let mut init_map = BTreeMap::new();
                for v in &state_vars { init_map.insert(v.clone(), vmap[v].clone()); }
                let mut bmap = vmap.clone();
                for v in &state_vars { bmap.insert(v.clone(), v.clone()); }
                let lp_id = *cnt;
                *cnt += 1;
                let pfx = format!("{}lp{}_", prefix, lp_id);
                let sub = inline_stmts(funcs, body, &pfx, &mut bmap, cnt);
                let iter_ops: Vec<FlatOp> = sub.into_iter().map(|it| match it {
                    FlatItem::Op(o) => o,
                    _ => panic!("nested loop unsupported"),
                }).collect();
                let update_pairs: Vec<(String, String)> = state_vars.iter().map(|v| (v.clone(), bmap[v].clone())).collect();
                let mut out_map = BTreeMap::new();
                for v in &state_vars {
                    let onm = format!("__lp_out_{}_{}", lp_id, v);
                    vmap.insert(v.clone(), onm.clone());
                    out_map.insert(v.clone(), onm);
                }
                out.push(FlatItem::Loop {
                    steps: *steps,
                    state_vars,
                    init_map,
                    out_map,
                    iter_ops,
                    update_pairs,
                });
            }
        }
    }
    out
}

fn var_name(a: &Arg) -> Option<String> {
    if let Arg::Var(v) = a { Some(v.clone()) } else { None }
}

fn emit_adjoint(ops: &[FlatOp]) -> Vec<AdjOp> {
    let mut adj = Vec::new();
    for st in ops.iter().rev() {
        let out = st.out.clone();
        let a0 = var_name(&st.args[0]);
        let a1 = st.args.get(1).and_then(var_name);
        match st.op.as_str() {
            "copy" => if let Some(v) = a0 { adj.push(AdjOp::Accum { dst: v, src_adj: out }); },
            "add" => {
                if let Some(v) = a0 { adj.push(AdjOp::Accum { dst: v, src_adj: out.clone() }); }
                if let Some(v) = a1 { adj.push(AdjOp::Accum { dst: v, src_adj: out }); }
            }
            "sub" => {
                if let Some(v) = a0 { adj.push(AdjOp::Accum { dst: v, src_adj: out.clone() }); }
                if let Some(v) = a1 { adj.push(AdjOp::AccumNeg { dst: v, src_adj: out }); }
            }
            "mul" => {
                if let Some(v) = a0 { adj.push(AdjOp::AccumMul { dst: v, src_adj: out.clone(), factor: st.args[1].clone() }); }
                if let Some(v) = a1 { adj.push(AdjOp::AccumMul { dst: v, src_adj: out, factor: st.args[0].clone() }); }
            }
            "div" => {
                if let Some(v) = a0 { adj.push(AdjOp::AccumDivNum { dst: v, src_adj: out.clone(), den: st.args[1].clone() }); }
                if let Some(v) = a1 { adj.push(AdjOp::AccumDivDen { dst: v, src_adj: out, num: st.args[0].clone(), den: st.args[1].clone() }); }
            }
            "sin" => if let Some(v) = a0 { adj.push(AdjOp::AccumCos { dst: v, src_adj: out, x: st.args[0].clone() }); },
            "cos" => if let Some(v) = a0 { adj.push(AdjOp::AccumNegSin { dst: v, src_adj: out, x: st.args[0].clone() }); },
            "exp" => if let Some(v) = a0 { adj.push(AdjOp::AccumMul { dst: v, src_adj: out.clone(), factor: Arg::Var(out) }); },
            "sq" => if let Some(v) = a0 { adj.push(AdjOp::Accum2Mul { dst: v, src_adj: out, x: st.args[0].clone() }); },
            _ => {}
        }
    }
    adj
}

pub fn compile_adjoint(prog: &Program) -> AdjointProgram {
    let main_f = find_fn(&prog.funcs, "main");
    let mut vmap = BTreeMap::new();
    for p in &main_f.params { vmap.insert(p.clone(), p.clone()); }
    let mut cnt = 0usize;
    let items = inline_stmts(&prog.funcs, &main_f.body, "m_", &mut vmap, &mut cnt);
    let ret_var = vmap[&main_f.ret].clone();

    let mut sections = Vec::new();
    let mut cur = Vec::new();
    let mut total_adj = 0usize;

    let flush = |cur: &mut Vec<FlatOp>, sections: &mut Vec<Section>, total_adj: &mut usize| {
        if !cur.is_empty() {
            let adj = emit_adjoint(cur);
            *total_adj += adj.len();
            sections.push(Section::Straight { primal_ops: std::mem::take(cur), adjoint_ops: adj });
        }
    };

    for it in items {
        match it {
            FlatItem::Op(o) => cur.push(o),
            FlatItem::Loop { steps, state_vars, init_map, out_map, iter_ops, update_pairs } => {
                flush(&mut cur, &mut sections, &mut total_adj);
                let n_st = state_vars.len().max(1);
                let n_op = iter_ops.len().max(1);
                let mut best_stride = 1usize;
                let mut best_peak = usize::MAX;
                for stride in 1..=steps {
                    let n_ck = (steps + stride - 1) / stride + 1;
                    let pk = n_ck * n_st + stride * n_op;
                    if pk <= prog.tape_cap {
                        best_stride = stride;
                        break;
                    }
                    if pk < best_peak {
                        best_peak = pk;
                        best_stride = stride;
                    }
                }
                let adj_iter = emit_adjoint(&iter_ops);
                total_adj += adj_iter.len();
                sections.push(Section::CheckpointedLoop {
                    steps,
                    stride: best_stride,
                    state_vars,
                    init_map,
                    out_map,
                    iter_ops,
                    update_pairs,
                    adjoint_iter_ops: adj_iter,
                });
            }
        }
    }
    flush(&mut cur, &mut sections, &mut total_adj);

    AdjointProgram {
        params: main_f.params.clone(),
        ret_var,
        tape_cap: prog.tape_cap,
        sections,
        emitted_adjoint_ops: total_adj,
    }
}
"""
    gold_vm = """use crate::ad_codegen::{AdjOp, AdjointProgram, FlatOp, Section};
use crate::ir::{Arg, Program};
use std::collections::BTreeMap;

pub struct AdResult {
    pub value: f64,
    pub grad: Vec<f64>,
    pub peak_tape: usize,
    pub emitted_adjoint_ops: usize,
}

fn eval_arg(a: &Arg, env: &BTreeMap<String, f64>) -> f64 {
    match a {
        Arg::Var(nm) => env[nm],
        Arg::Lit(c) => *c,
    }
}

fn exec_ops(ops: &[FlatOp], env: &mut BTreeMap<String, f64>) {
    for st in ops {
        let v: Vec<f64> = st.args.iter().map(|a| eval_arg(a, env)).collect();
        let r = match st.op.as_str() {
            "copy" => v[0],
            "add" => v[0] + v[1],
            "sub" => v[0] - v[1],
            "mul" => v[0] * v[1],
            "div" => v[0] / v[1],
            "sin" => v[0].sin(),
            "cos" => v[0].cos(),
            "exp" => v[0].exp(),
            "sq" => v[0] * v[0],
            _ => panic!("unknown op"),
        };
        env.insert(st.out.clone(), r);
    }
}

fn exec_adj(ops: &[AdjOp], penv: &BTreeMap<String, f64>, adj: &mut BTreeMap<String, f64>) {
    let get_g = |adj: &BTreeMap<String, f64>, k: &str| -> f64 { *adj.get(k).unwrap_or(&0.0) };
    let add_g = |adj: &mut BTreeMap<String, f64>, k: &str, v: f64| { *adj.entry(k.to_string()).or_insert(0.0) += v; };
    for st in ops {
        match st {
            AdjOp::Accum { dst, src_adj } => { let g = get_g(adj, src_adj); add_g(adj, dst, g); }
            AdjOp::AccumNeg { dst, src_adj } => { let g = get_g(adj, src_adj); add_g(adj, dst, -g); }
            AdjOp::AccumMul { dst, src_adj, factor } => { let g = get_g(adj, src_adj); add_g(adj, dst, g * eval_arg(factor, penv)); }
            AdjOp::AccumDivNum { dst, src_adj, den } => { let g = get_g(adj, src_adj); add_g(adj, dst, g / eval_arg(den, penv)); }
            AdjOp::AccumDivDen { dst, src_adj, num, den } => {
                let g = get_g(adj, src_adj);
                let d = eval_arg(den, penv);
                add_g(adj, dst, -g * eval_arg(num, penv) / (d * d));
            }
            AdjOp::AccumCos { dst, src_adj, x } => { let g = get_g(adj, src_adj); add_g(adj, dst, g * eval_arg(x, penv).cos()); }
            AdjOp::AccumNegSin { dst, src_adj, x } => { let g = get_g(adj, src_adj); add_g(adj, dst, -g * eval_arg(x, penv).sin()); }
            AdjOp::Accum2Mul { dst, src_adj, x } => { let g = get_g(adj, src_adj); add_g(adj, dst, g * 2.0 * eval_arg(x, penv)); }
        }
    }
}

enum Saved {
    Straight(BTreeMap<String, f64>),
    Loop { ckpts: BTreeMap<usize, BTreeMap<String, f64>>, base_env: BTreeMap<String, f64> },
}

pub fn run_adjoint(prog: &Program, adj_prog: &AdjointProgram) -> AdResult {
    let mut env: BTreeMap<String, f64> = BTreeMap::new();
    for (p, &v) in adj_prog.params.iter().zip(prog.inputs.iter()) {
        env.insert(p.clone(), v);
    }
    let mut tape_live = 0isize;
    let mut peak_tape = 0usize;
    let mut bump = |delta: isize| {
        tape_live += delta;
        if tape_live > 0 && (tape_live as usize) > peak_tape {
            peak_tape = tape_live as usize;
        }
    };

    let mut saved = Vec::new();
    for sec in &adj_prog.sections {
        match sec {
            Section::Straight { primal_ops, .. } => {
                exec_ops(primal_ops, &mut env);
                bump(primal_ops.len() as isize);
                saved.push(Saved::Straight(env.clone()));
            }
            Section::CheckpointedLoop { steps, stride, state_vars, init_map, out_map, iter_ops, update_pairs, .. } => {
                let mut loc = env.clone();
                for v in state_vars { loc.insert(v.clone(), env[&init_map[v]]); }
                let mut ckpts = BTreeMap::new();
                for s in 0..*steps {
                    if s % *stride == 0 {
                        let mut snap = BTreeMap::new();
                        for v in state_vars { snap.insert(v.clone(), loc[v]); }
                        ckpts.insert(s, snap);
                        bump(state_vars.len() as isize);
                    }
                    exec_ops(iter_ops, &mut loc);
                    let nxt: Vec<(String, f64)> = update_pairs.iter().map(|(v, src)| (v.clone(), loc[src])).collect();
                    for (v, val) in nxt { loc.insert(v, val); }
                }
                for v in state_vars { env.insert(out_map[v].clone(), loc[v]); }
                saved.push(Saved::Loop { ckpts, base_env: env.clone() });
            }
        }
    }

    let primal_val = env[&adj_prog.ret_var];
    let mut adj: BTreeMap<String, f64> = BTreeMap::new();
    adj.insert(adj_prog.ret_var.clone(), 1.0);

    for (sec, sv) in adj_prog.sections.iter().rev().zip(saved.into_iter().rev()) {
        match (sec, sv) {
            (Section::Straight { primal_ops, adjoint_ops }, Saved::Straight(penv)) => {
                exec_adj(adjoint_ops, &penv, &mut adj);
                bump(-(primal_ops.len() as isize));
            }
            (
                Section::CheckpointedLoop { steps, state_vars, init_map, out_map, iter_ops, update_pairs, adjoint_iter_ops, .. },
                Saved::Loop { ckpts, base_env },
            ) => {
                let mut loop_adj: BTreeMap<String, f64> = BTreeMap::new();
                for v in state_vars {
                    loop_adj.insert(v.clone(), *adj.get(&out_map[v]).unwrap_or(&0.0));
                }
                let mut starts: Vec<usize> = ckpts.keys().copied().collect();
                starts.reverse();
                for (bi, &start_s) in starts.iter().enumerate() {
                    let end_s = if bi == 0 { *steps } else { starts[bi - 1] };
                    let mut seg_snaps = Vec::with_capacity(end_s - start_s);
                    let mut cur = base_env.clone();
                    for v in state_vars { cur.insert(v.clone(), ckpts[&start_s][v]); }
                    for _s in start_s..end_s {
                        let mut senv = cur.clone();
                        exec_ops(iter_ops, &mut senv);
                        bump(iter_ops.len() as isize);
                        for (v, src) in update_pairs { cur.insert(v.clone(), senv[src]); }
                        seg_snaps.push(senv);
                    }
                    for senv in seg_snaps.into_iter().rev() {
                        let mut sadj: BTreeMap<String, f64> = BTreeMap::new();
                        for (v, src) in update_pairs {
                            *sadj.entry(src.clone()).or_insert(0.0) += *loop_adj.get(v).unwrap_or(&0.0);
                        }
                        exec_adj(adjoint_iter_ops, &senv, &mut sadj);
                        let mut next_la = BTreeMap::new();
                        for v in state_vars {
                            next_la.insert(v.clone(), *sadj.get(v).unwrap_or(&0.0));
                        }
                        for (k, g) in sadj {
                            if !state_vars.contains(&k) && !k.starts_with("m_lp") && g != 0.0 {
                                *adj.entry(k).or_insert(0.0) += g;
                            }
                        }
                        loop_adj = next_la;
                        bump(-(iter_ops.len() as isize));
                    }
                    bump(-(state_vars.len() as isize));
                }
                for v in state_vars {
                    *adj.entry(init_map[v].clone()).or_insert(0.0) += *loop_adj.get(v).unwrap_or(&0.0);
                }
            }
            _ => unreachable!(),
        }
    }

    let grad: Vec<f64> = adj_prog.params.iter().map(|p| *adj.get(p).unwrap_or(&0.0)).collect();
    AdResult {
        value: primal_val,
        grad,
        peak_tape,
        emitted_adjoint_ops: adj_prog.emitted_adjoint_ops,
    }
}
"""
    main_rs = """mod ir;
mod ad_codegen;
mod vm;

use std::io::Read;
use ir::{eval_primal_cpx, parse_program, Cpx};
use ad_codegen::compile_adjoint;
use vm::run_adjoint;

fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    let prog = parse_program(&text);
    let adj = compile_adjoint(&prog);
    let res = run_adjoint(&prog, &adj);

    // Complex-step oracle verification
    let base: Vec<Cpx> = prog.inputs.iter().map(|&x| Cpx(x, 0.0)).collect();
    let ref_val = eval_primal_cpx(&prog, &base).0;
    let h = 1e-30;
    let mut ref_grad = Vec::with_capacity(prog.inputs.len());
    for i in 0..prog.inputs.len() {
        let mut ci = base.clone();
        ci[i] = Cpx(prog.inputs[i], h);
        ref_grad.push(eval_primal_cpx(&prog, &ci).1 / h);
    }
    let val_err = (res.value - ref_val).abs();
    let max_g_err = res.grad.iter().zip(ref_grad.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let grad_ok = res.grad.len() == ref_grad.len() && val_err <= 1e-11 && max_g_err <= 1e-11;
    let tape_ok = res.peak_tape > 0 && res.peak_tape <= prog.tape_cap;
    let adj_ok = res.emitted_adjoint_ops >= 8;

    let gstr: Vec<String> = res.grad.iter().map(|g| format!("{:.10}", g)).collect();
    println!(
        "{{\\"value\\":{:.10},\\"grad\\":[{}],\\"grad_within_1e11\\":{},\\"tape_within_cap\\":{},\\"emitted_adjoint_ok\\":{}}}",
        res.value, gstr.join(","),
        if grad_ok { "true" } else { "false" },
        if tape_ok { "true" } else { "false" },
        if adj_ok { "true" } else { "false" }
    );
}
"""

    def _mk_dsl(steps: int, c_val: float, x0: float, x1: float, k: float, cap: int) -> str:
        return (
            f"TAPE_CAP {cap}\n"
            f"INPUTS {x0} {x1} {k}\n"
            f"FN step_fn u v k\n"
            f"su = sin u\n"
            f"ks = mul k su\n"
            f"t1 = sub v ks\n"
            f"dt = mul 0.14 t1\n"
            f"un = add u dt\n"
            f"RET un\n"
            f"END\n"
            f"FN main x0 x1 k\n"
            f"u = copy x0\n"
            f"v = copy x1\n"
            f"LOOP {steps}\n"
            f"u_next = call step_fn u v k\n"
            f"cu = cos u_next\n"
            f"dv = mul {c_val} cu\n"
            f"v_next = add v dv\n"
            f"u = copy u_next\n"
            f"v = copy v_next\n"
            f"END\n"
            f"u2 = sq u\n"
            f"v2 = sq v\n"
            f"en = add u2 v2\n"
            f"eu = exp u\n"
            f"tm = mul 0.20 eu\n"
            f"loss = add en tm\n"
            f"RET loss\n"
            f"END\n"
        )

    pub_inputs = [
        _mk_dsl(40, 0.11, 0.50, -0.30, 0.80, 120),
        _mk_dsl(56, 0.09, -0.35, 0.55, 0.72, 135),
    ]
    priv_inputs = [
        _mk_dsl(72, 0.08, 0.65, 0.25, 0.90, 155),
        _mk_dsl(90, 0.07, -0.45, -0.35, 0.68, 175),
    ]
    return {
        "slug": "EnzymeAD/Enzyme",
        "lic": "Apache-2.0",
        "split": "dev",
        "subtrack": "6f_source_to_source_ad_rust",
        "lang": "rust",
        "raw_stdin": True,
        "starter": {"ir.rs": ir_rs, "ad_codegen.rs": starter_cg, "vm.rs": starter_vm, "main.rs": main_rs},
        "gold": {"ir.rs": ir_rs, "ad_codegen.rs": gold_cg, "vm.rs": gold_vm, "main.rs": main_rs},
        "contract": contract_rust("main.rs"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-file Rust source-to-source reverse-mode automatic differentiation compiler (static ELF binary) accompanied by upstream `EnzymeAD/Enzyme` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `ir.rs`: parser and complex-step reference evaluator for multi-function numerical programs (`FN`, `LOOP`, `call`, scalar ops `add, sub, mul, div, sin, cos, exp, sq, copy`).\n"
            "- `ad_codegen.rs`: `compile_adjoint(prog: &Program) -> AdjointProgram` transforms the parsed multi-function program into explicit compiled reverse-mode adjoint instructions obeying the live tape cap `prog.tape_cap`.\n"
            "- `vm.rs`: `run_adjoint(prog: &Program, adj: &AdjointProgram) -> AdResult` executes the compiled forward and reverse adjoint program while tracking live tape slots `peak_tape`.\n"
            "- `main.rs`: parses stdin, invokes `compile_adjoint` and `run_adjoint`, verifies exact derivatives against complex-step differentiation within `1e-11`, and emits JSON `{value, grad, grad_within_1e11, tape_within_cap, emitted_adjoint_ok}`.\n\n"
            "### Requirements\n"
            "- Exact reverse-mode gradients within `1e-11` across multi-function calls and long loops (`40–90` steps).\n"
            "- Strict live tape memory bound `0 < peak_tape <= tape_cap`."
        ),
        "think_design": "I will implement call inlining, explicit reverse-mode adjoint code emission, and stride checkpoint selection in `ad_codegen.rs`, and execute the forward checkpointing and reverse recomputation VM with exact live tape accounting in `vm.rs`.",
        "summary": "Implemented Rust source-to-source reverse-mode adjoint code generation in `ad_codegen.rs` and tape-bounded checkpointed adjoint execution in `vm.rs`, verifying `< 1e-12` gradient error under `tape_cap`.",
    }


def mine_track6(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    num_builders = [
        _spec_6a_c_intervals,
        _spec_6b_rust_inari,
        _spec_6c_cpp_rpoly,
        _spec_6d_go_polynomials,
    ]
    tr_builders = [
        _spec_6e_py_zygote,
        _spec_6f_rust_enzyme,
    ]
    records: list[dict[str, Any]] = []
    idx = 0
    for fn in num_builders:
        idx += 1
        rec = build_numerical_record(
            sp=fn(),
            track_name=TRACK6_NAME,
            track_tag="t6",
            idx=idx,
            total_in_track=6,
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    for fn in tr_builders:
        idx += 1
        rec = build_transform_record(
            sp=fn(),
            track_name=TRACK6_NAME,
            track_tag="t6",
            idx=idx,
            total_in_track=6,
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    return records
