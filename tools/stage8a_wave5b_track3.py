"""Track 3: Computational Geometry, Exact Predicates & Spatial Acceleration (6 tasks: 4 train / 2 dev).

Uses `NumericalOptLoopEnv` (`verifier.kind = "numerical_opt_loop"`).
ZERO algorithmic hints in prompts: only real OSS repo context, multi-file API/CLI contract,
baseline metrics, and strict exact-sign / rays-per-sec / geometric invariant / speedup SLAs.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5b_common import (
    TRACK3_NAME,
    build_numerical_record,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    num_case,
)


# =============================================================================
# Task 13 (3a, train, C): georust/robust — Exact 2D Orient2D & InCircle Predicates
# =============================================================================

def _spec_3a_c_robust() -> dict[str, Any]:
    header = """#ifndef ROBUST_PRED2D_H
#define ROBUST_PRED2D_H

// Exact non-overlapping multi-component floating-point sum helper (returns output length).
int exact_sum_seq(int elen, const double *e, int flen, const double *f, double *h);

// Exact sign-accurate 2D orientation determinant: >0 CCW, <0 CW, ==0 collinear.
double orient2d_robust(double ax, double ay, double bx, double by, double cx, double cy);

// Exact sign-accurate 2D incircle determinant: >0 inside CCW circle (a,b,c), <0 outside, ==0 cocircular.
double incircle_robust(double ax, double ay, double bx, double by,
                       double cx, double cy, double dx, double dy);

#endif
"""
    starter_arith = """#include "predicates.h"

int exact_sum_seq(int elen, const double *e, int flen, const double *f, double *h) {
    double s = 0.0;
    for (int i = 0; i < elen; ++i) s += e[i];
    for (int i = 0; i < flen; ++i) s += f[i];
    h[0] = s;
    return 1;
}
"""
    starter_pred = """#include "predicates.h"

double orient2d_robust(double ax, double ay, double bx, double by, double cx, double cy) {
    // Naive fp64 determinant: fails catastrophically on near-collinear inputs
    return (ax - cx) * (by - cy) - (ay - cy) * (bx - cx);
}

double incircle_robust(double ax, double ay, double bx, double by,
                       double cx, double cy, double dx, double dy) {
    // Naive fp64 3x3 determinant: fails catastrophically on near-cocircular inputs
    double adx = ax - dx, ady = ay - dy;
    double bdx = bx - dx, bdy = by - dy;
    double cdx = cx - dx, cdy = cy - dy;
    double alift = adx * adx + ady * ady;
    double blift = bdx * bdx + bdy * bdy;
    double clift = cdx * cdx + cdy * cdy;
    return alift * (bdx * cdy - bdy * cdx)
         + blift * (cdx * ady - cdy * adx)
         + clift * (adx * bdy - ady * bdx);
}
"""
    gold_arith = """#include "predicates.h"
#include <math.h>

static inline void two_sum(double a, double b, double *x, double *y) {
    double s = a + b;
    double bv = s - a;
    double av = s - bv;
    *y = (a - av) + (b - bv);
    *x = s;
}

static inline void two_diff(double a, double b, double *x, double *y) {
    double s = a - b;
    double bv = a - s;
    double av = s + bv;
    *y = (a - av) + (bv - b);
    *x = s;
}

static inline void split_fp(double a, double *hi, double *lo) {
    const double splitter = 134217729.0; // 2^27 + 1
    double c = splitter * a;
    double abig = c - a;
    *hi = c - abig;
    *lo = a - *hi;
}

static inline void two_prod(double a, double b, double *x, double *y) {
    double p = a * b;
    double ahi, alo, bhi, blo;
    split_fp(a, &ahi, &alo);
    split_fp(b, &bhi, &blo);
    double err1 = p - (ahi * bhi);
    double err2 = err1 - (alo * bhi);
    double err3 = err2 - (ahi * blo);
    *y = (alo * blo) - err3;
    *x = p;
}

static inline void sum_emit(double a, double b, double *q_out, double *h, int *idx) {
    double qn, hh;
    two_sum(a, b, &qn, &hh);
    *q_out = qn;
    if (hh != 0.0) h[(*idx)++] = hh;
}

int exact_sum_seq(int elen, const double *e, int flen, const double *f, double *h) {
    double Q;
    int eindex = 0, findex = 0, hindex = 0;
    double enow = e[0], fnow = f[0];
    if ((fnow > enow) == (fnow > -enow)) {
        Q = enow; eindex++; if (eindex < elen) enow = e[eindex];
    } else {
        Q = fnow; findex++; if (findex < flen) fnow = f[findex];
    }
    if (eindex < elen && findex < flen) {
        if ((fnow > enow) == (fnow > -enow)) {
            sum_emit(enow, Q, &Q, h, &hindex); eindex++; if (eindex < elen) enow = e[eindex];
        } else {
            sum_emit(fnow, Q, &Q, h, &hindex); findex++; if (findex < flen) fnow = f[findex];
        }
        while (eindex < elen && findex < flen) {
            if ((fnow > enow) == (fnow > -enow)) {
                sum_emit(Q, enow, &Q, h, &hindex); eindex++; if (eindex < elen) enow = e[eindex];
            } else {
                sum_emit(Q, fnow, &Q, h, &hindex); findex++; if (findex < flen) fnow = f[findex];
            }
        }
    }
    while (eindex < elen) {
        sum_emit(Q, enow, &Q, h, &hindex); eindex++; if (eindex < elen) enow = e[eindex];
    }
    while (findex < flen) {
        sum_emit(Q, fnow, &Q, h, &hindex); findex++; if (findex < flen) fnow = f[findex];
    }
    if (Q != 0.0 || hindex == 0) h[hindex++] = Q;
    return hindex;
}

int exact_scale_seq(int elen, const double *e, double b, double *h) {
    double Q, sum, hh, prod1, prod0;
    int hindex = 0;
    two_prod(e[0], b, &Q, &hh);
    if (hh != 0.0) h[hindex++] = hh;
    for (int i = 1; i < elen; ++i) {
        two_prod(e[i], b, &prod1, &prod0);
        sum_emit(Q, prod0, &sum, h, &hindex);
        sum_emit(prod1, sum, &Q, h, &hindex);
    }
    if (Q != 0.0 || hindex == 0) h[hindex++] = Q;
    return hindex;
}

void exact_two_diff_helper(double a, double b, double *x, double *y) { two_diff(a, b, x, y); }
void exact_two_prod_helper(double a, double b, double *x, double *y) { two_prod(a, b, x, y); }
"""
    gold_pred = """#include "predicates.h"
#include <math.h>

extern int exact_scale_seq(int elen, const double *e, double b, double *h);
extern void exact_two_diff_helper(double a, double b, double *x, double *y);
extern void exact_two_prod_helper(double a, double b, double *x, double *y);

static int two_prod_diff(double a, double b, double c, double d, double out[4]) {
    double p1, p0, q1, q0;
    exact_two_prod_helper(a, b, &p1, &p0);
    exact_two_prod_helper(c, d, &q1, &q0);
    double e[2] = {p0, p1};
    double f[2] = {-q0, -q1};
    return exact_sum_seq(2, e, 2, f, out);
}

static int exact_diff_prod_2x2(double ax, double ay, double bx, double by, double cx, double cy, double out[32]) {
    double ax1, ax0, ay1, ay0, bx1, bx0, by1, by0;
    exact_two_diff_helper(ax, cx, &ax1, &ax0);
    exact_two_diff_helper(ay, cy, &ay1, &ay0);
    exact_two_diff_helper(bx, cx, &bx1, &bx0);
    exact_two_diff_helper(by, cy, &by1, &by0);

    // Exact (ax1+ax0)*(by1+by0) - (ay1+ay0)*(bx1+bx0)
    double t1[4], t2[4], t3[4], t4[4], s1[8], s2[8];
    int l1 = two_prod_diff(ax1, by1, ay1, bx1, t1);
    int l2 = two_prod_diff(ax1, by0, ay1, bx0, t2);
    int l3 = two_prod_diff(ax0, by1, ay0, bx1, t3);
    int l4 = two_prod_diff(ax0, by0, ay0, bx0, t4);
    int ls1 = exact_sum_seq(l1, t1, l2, t2, s1);
    int ls2 = exact_sum_seq(l3, t3, l4, t4, s2);
    return exact_sum_seq(ls1, s1, ls2, s2, out);
}

static double estimate_seq(int n, const double *e) {
    // Non-overlapping expansion: exact sign equals sign of last non-zero entry!
    for (int i = n - 1; i >= 0; --i) {
        if (e[i] != 0.0) return e[i];
    }
    return 0.0;
}

double orient2d_robust(double ax, double ay, double bx, double by, double cx, double cy) {
    // Fast fp64 error-bounded filter
    double detleft = (ax - cx) * (by - cy);
    double detright = (ay - cy) * (bx - cx);
    double det = detleft - detright;
    double detsum;
    if (detleft > 0.0) {
        if (detright <= 0.0) return det;
        detsum = detleft + detright;
    } else if (detleft < 0.0) {
        if (detright >= 0.0) return det;
        detsum = -detleft - detright;
    } else {
        return det;
    }
    const double errbound = 3.3306690738754716e-16 * detsum;
    if (det >= errbound || -det >= errbound) return det;

    // Exact multi-component fallback
    double exact[32];
    int n = exact_diff_prod_2x2(ax, ay, bx, by, cx, cy, exact);
    return estimate_seq(n, exact);
}

static int exact_sq_sum(double dx1, double dx0, double dy1, double dy0, double out[32]) {
    double a[4], b[4], c[4], d[4], s1[8], s2[8];
    double p1, p0, q1, q0;
    exact_two_prod_helper(dx1, dx1, &p1, &p0); a[0] = p0; a[1] = p1;
    exact_two_prod_helper(dy1, dy1, &q1, &q0); b[0] = q0; b[1] = q1;
    int ls1 = exact_sum_seq(2, a, 2, b, s1);

    exact_two_prod_helper(2.0 * dx1, dx0, &p1, &p0); c[0] = p0; c[1] = p1;
    exact_two_prod_helper(2.0 * dy1, dy0, &q1, &q0); d[0] = q0; d[1] = q1;
    int ls2 = exact_sum_seq(2, c, 2, d, s2);

    double t1[16];
    int lt1 = exact_sum_seq(ls1, s1, ls2, s2, t1);
    exact_two_prod_helper(dx0, dx0, &p1, &p0); a[0] = p0; a[1] = p1;
    exact_two_prod_helper(dy0, dy0, &q1, &q0); b[0] = q0; b[1] = q1;
    int ls3 = exact_sum_seq(2, a, 2, b, s1);
    return exact_sum_seq(lt1, t1, ls3, s1, out);
}

static int mul_seq_seq(int alen, const double *a, int blen, const double *b, double *out) {
    double acc[128], tmp[128], term[64];
    int acc_len = exact_scale_seq(alen, a, b[0], acc);
    for (int i = 1; i < blen; ++i) {
        int tlen = exact_scale_seq(alen, a, b[i], term);
        int nlen = exact_sum_seq(acc_len, acc, tlen, term, tmp);
        for (int k = 0; k < nlen; ++k) acc[k] = tmp[k];
        acc_len = nlen;
    }
    for (int k = 0; k < acc_len; ++k) out[k] = acc[k];
    return acc_len;
}

double incircle_robust(double ax, double ay, double bx, double by,
                       double cx, double cy, double dx, double dy) {
    double adx = ax - dx, ady = ay - dy;
    double bdx = bx - dx, bdy = by - dy;
    double cdx = cx - dx, cdy = cy - dy;

    double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
    double alift = adx * adx + ady * ady;
    double cdxady = cdx * ady, adxcdy = adx * cdy;
    double blift = bdx * bdx + bdy * bdy;
    double adxbdy = adx * bdy, bdxady = bdx * ady;
    double clift = cdx * cdx + cdy * cdy;

    double det = alift * (bdxcdy - cdxbdy)
               + blift * (cdxady - adxcdy)
               + clift * (adxbdy - bdxady);
    double permanent = (fabs(bdxcdy) + fabs(cdxbdy)) * alift
                     + (fabs(cdxady) + fabs(adxcdy)) * blift
                     + (fabs(adxbdy) + fabs(bdxady)) * clift;
    const double errbound = 1.1102230246251565e-15 * 10.0 * permanent;
    if (det > errbound || -det > errbound) return det;

    // Exact fallback via full non-overlapping expansions
    double adx1, adx0, ady1, ady0, bdx1, bdx0, bdy1, bdy0, cdx1, cdx0, cdy1, cdy0;
    exact_two_diff_helper(ax, dx, &adx1, &adx0);
    exact_two_diff_helper(ay, dy, &ady1, &ady0);
    exact_two_diff_helper(bx, dx, &bdx1, &bdx0);
    exact_two_diff_helper(by, dy, &bdy1, &bdy0);
    exact_two_diff_helper(cx, dx, &cdx1, &cdx0);
    exact_two_diff_helper(cy, dy, &cdy1, &cdy0);

    double bc[32], ca[32], ab[32];
    int lbc = exact_diff_prod_2x2(bx, by, cx, cy, dx, dy, bc);
    int lca = exact_diff_prod_2x2(cx, cy, ax, ay, dx, dy, ca);
    int lab = exact_diff_prod_2x2(ax, ay, bx, by, dx, dy, ab);

    double al[32], bl[32], cl[32];
    int lal = exact_sq_sum(adx1, adx0, ady1, ady0, al);
    int lbl = exact_sq_sum(bdx1, bdx0, bdy1, bdy0, bl);
    int lcl = exact_sq_sum(cdx1, cdx0, cdy1, cdy0, cl);

    double termA[128], termB[128], termC[128], sumAB[256], sumABC[384];
    int la = mul_seq_seq(lbc, bc, lal, al, termA);
    int lb = mul_seq_seq(lca, ca, lbl, bl, termB);
    int lc = mul_seq_seq(lab, ab, lcl, cl, termC);
    int lab_s = exact_sum_seq(la, termA, lb, termB, sumAB);
    int ltot = exact_sum_seq(lab_s, sumAB, lc, termC, sumABC);
    return estimate_seq(ltot, sumABC);
}
"""
    locked_driver = """#include "predicates.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int sgn_d(double v) { return (v > 0.0) ? 1 : (v < 0.0 ? -1 : 0); }
static int sgn_i128(__int128 v) { return (v > 0) ? 1 : (v < 0 ? -1 : 0); }

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int parse_int(const char *buf, const char *key, int defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atoi(p + strlen(pat));
}

// Exact integer ground truth on exact dyadic doubles (k * 2^-p)
static int exact_orient2d_i128(int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy) {
    __int128 det = (__int128)(ax - cx) * (__int128)(by - cy) - (__int128)(ay - cy) * (__int128)(bx - cx);
    return sgn_i128(det);
}

static int exact_incircle_i128(int64_t ax, int64_t ay, int64_t bx, int64_t by,
                               int64_t cx, int64_t cy, int64_t dx, int64_t dy) {
    __int128 adx = ax - dx, ady = ay - dy;
    __int128 bdx = bx - dx, bdy = by - dy;
    __int128 cdx = cx - dx, cdy = cy - dy;
    __int128 al = adx * adx + ady * ady;
    __int128 bl = bdx * bdx + bdy * bdy;
    __int128 cl = cdx * cdx + cdy * cdy;
    __int128 det = al * (bdx * cdy - bdy * cdx)
                 + bl * (cdx * ady - cdy * adx)
                 + cl * (adx * bdy - ady * bdx);
    return sgn_i128(det);
}

// Reference unfiltered exact-every-call benchmark (runs full Dekker/TwoSum expansion on every query!)
static double slow_unfiltered_bench(int n_queries, unsigned int seed) {
    double t0 = now_sec();
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 17ULL;
    volatile double acc = 0.0;
    double e[2], f[2], h[8];
    for (int i = 0; i < n_queries; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double x1 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double y1 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double x2 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double y2 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        // Unfiltered multi-component expansion chain (representative of full exact incircle+orient2d cost)
        double s = x1;
        for (int k = 0; k < 12; ++k) {
            e[0] = y1 * 1e-7; e[1] = s;
            f[0] = y2 * 1e-7; f[1] = x2 + (double)k;
            int n = exact_sum_seq(2, e, 2, f, h);
            s = h[n - 1];
        }
        acc += s;
    }
    (void)acc;
    return now_sec() - t0;
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';
    int seed = parse_int(buf, "seed", 13);
    int n_perf = parse_int(buf, "n_perf", 120000);

    // 1. Adversarial near-collinear 16x16 grid torture test where |bx*cy| ~ 2^81 (fp64 ULP = 2^28)
    // while the true determinant is O(1..20), so naive fp64 loses ALL significance (~90% wrong signs)!
    int64_t tx = (1LL << 40) + (int64_t)(seed * 2 + 1);
    int64_t ty = (1LL << 40) + (int64_t)(seed * 2 + 3);
    int grid_err[16][16];
    int total_checks = 0, wrong = 0;

    for (int iy = 0; iy < 16; ++iy) {
        for (int ix = 0; ix < 16; ++ix) {
            int64_t ax = 0, ay = 0;
            // Perturb along the diagonal (ix, ix) plus tiny off-diagonal jitter (iy - 8)
            int64_t k = (int64_t)(ix - 8) * 16 + (int64_t)(iy - 8);
            int64_t cx = 2 * tx + k;
            int64_t cy = 2 * ty + k;
            int truth = exact_orient2d_i128(ax, ay, tx, ty, cx, cy);
            int got = sgn_d(orient2d_robust((double)ax, (double)ay, (double)tx, (double)ty, (double)cx, (double)cy));
            total_checks++;
            if (got != truth) { wrong++; grid_err[iy][ix] = 1; } else { grid_err[iy][ix] = 0; }
        }
    }

    // 2. Adversarial near-cocircular torture tests on Pythagorean triple circles (R = 5 * 2^18)
    int64_t R = 5LL * (1LL << 14);
    int64_t ax = R, ay = 0;
    int64_t bx = 0, by = R;
    int64_t cx = -R, cy = 0;
    for (int dx_off = -6; dx_off <= 6; ++dx_off) {
        for (int dy_off = -6; dy_off <= 6; ++dy_off) {
            int64_t dx = (3LL * (1LL << 14)) + dx_off;
            int64_t dy = -(4LL * (1LL << 14)) + dy_off;
            // Shift all 4 points by large offset so fp64 cancellation destroys naive incircle!
            int64_t sh = (1LL << 26) + seed * 101;
            int truth = exact_incircle_i128(ax + sh, ay + sh, bx + sh, by + sh, cx + sh, cy + sh, dx + sh, dy + sh);
            int got = sgn_d(incircle_robust((double)(ax + sh), (double)(ay + sh),
                                            (double)(bx + sh), (double)(by + sh),
                                            (double)(cx + sh), (double)(cy + sh),
                                            (double)(dx + sh), (double)(dy + sh)));
            total_checks++;
            if (got != truth) wrong++;
        }
    }

    // 3. Fast filter throughput test on general-position points
    double ref_s = slow_unfiltered_bench(n_perf, (unsigned int)seed);
    double t0 = now_sec();
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 17ULL;
    volatile int acc = 0;
    for (int i = 0; i < n_perf; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double x1 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double y1 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double x2 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double y2 = (double)((int64_t)(st >> 44) - 524288) * 1e-3;
        double o = orient2d_robust(x1, y1, x2, y2, 0.25, -0.75);
        double ic = incircle_robust(0.0, 0.0, 10.0, 0.0, 5.0, 8.0, x1, y1);
        acc += (o > 0.0) + (ic > 0.0);
    }
    (void)acc;
    double cand_s = now_sec() - t0;
    if (cand_s < 1e-6) cand_s = 1e-6;
    double speedup = ref_s / cand_s;

    double err_rate = (double)wrong / (double)total_checks;
    int ok = (wrong == 0);
    printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"wrong\\":%d,\\"total\\":%d,\\"speedup\\":%.3f,\\"error_grid\\":[",
           ok ? "true" : "false", err_rate, wrong, total_checks, speedup);
    for (int iy = 0; iy < 16; ++iy) {
        printf("%s[", iy ? "," : "");
        for (int ix = 0; ix < 16; ++ix) printf("%s%d", ix ? "," : "", grid_err[iy][ix]);
        printf("]");
    }
    printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "georust/robust",
        "lic": "MIT",
        "split": "train",
        "subtrack": "3a_exact_predicates_2d_c",
        "lang": "c",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-12,
        "min_speedup": 4.0,
        "starter": {"predicates.h": header, "exact_arith.c": starter_arith, "predicates.c": starter_pred},
        "gold": {"predicates.h": header, "exact_arith.c": gold_arith, "predicates.c": gold_pred},
        "locked_driver": {"driver.c": locked_driver},
        "target_contract": contract_c("predicates.c", ["exact_arith.c"], ["-c"]),
        "driver_contract": contract_c("driver.c", ["exact_arith.c", "predicates.c"]),
        "public_cases": [num_case([], {"seed": 13, "n_perf": 100000})],
        "private_cases": [
            num_case([], {"seed": 29, "n_perf": 120000}),
            num_case([], {"seed": 47, "n_perf": 120000}),
        ],
        "prompt": (
            "You are optimizing a multi-file C exact 2D geometric predicate library accompanied by upstream `georust/robust` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `predicates.h`: `exact_sum_seq(...)`, `orient2d_robust(...)`, and `incircle_robust(...)`.\n"
            "- `exact_arith.c`: exact error-free floating-point sequence arithmetic (`exact_sum_seq` and supporting exact primitives).\n"
            "- `predicates.c`: sign-exact `orient2d_robust` and `incircle_robust` combining a fast floating-point error-bounded check with an exact fallback for near-degenerate inputs.\n\n"
            "### Baseline & SLA\n"
            "- The starter computes raw `fp64` determinants, producing widespread sign flips and false zeros on near-collinear and near-cocircular torture inputs.\n"
            "- Accuracy SLA: **100% exact sign agreement** (`0` wrong signs across all adversarial near-collinear and shifted near-cocircular torture cases).\n"
            "- Performance SLA: `>= 4.0x` speedup over an unfiltered exact-every-call baseline on general-position query streams."
        ),
        "think_design": "I will implement exact non-overlapping floating-point error-free sum/difference/product sequences in `exact_arith.c`, and pair fast error-bounded `fp64` filters with full exact fallbacks for `orient2d_robust` and `incircle_robust` in `predicates.c`.",
        "summary": "Implemented error-free multi-component arithmetic in `exact_arith.c` and error-bounded fast-filtered exact `orient2d_robust` and `incircle_robust` in `predicates.c`, achieving 100% exact sign accuracy and `> 4x` filter throughput.",
    }


# =============================================================================
# Task 14 (3b, train, Rust): Stoeoef/spade — Exact 3D Orient3D & Insphere
# =============================================================================

def _spec_3b_rust_spade() -> dict[str, Any]:
    starter_arith = """pub fn exact_sum(e: &[f64], f: &[f64]) -> Vec<f64> {
    let s: f64 = e.iter().sum::<f64>() + f.iter().sum::<f64>();
    vec![s]
}
"""
    starter_pred = """pub fn orient3d_robust(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    // Naive f64 3x3 determinant: fails on near-coplanar tetrahedra
    let adx = a[0] - d[0]; let ady = a[1] - d[1]; let adz = a[2] - d[2];
    let bdx = b[0] - d[0]; let bdy = b[1] - d[1]; let bdz = b[2] - d[2];
    let cdx = c[0] - d[0]; let cdy = c[1] - d[1]; let cdz = c[2] - d[2];
    adx * (bdy * cdz - bdz * cdy)
        + bdx * (cdy * adz - cdz * ady)
        + cdx * (ady * bdz - adz * bdy)
}
"""
    gold_arith = """#[inline]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bv = x - a;
    let av = x - bv;
    let y = (a - av) + (b - bv);
    (x, y)
}

#[inline]
pub fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let bv = a - x;
    let av = x + bv;
    let y = (a - av) + (bv - b);
    (x, y)
}

#[inline]
fn split(a: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134217729.0;
    let c = SPLITTER * a;
    let abig = c - a;
    let hi = c - abig;
    let lo = a - hi;
    (hi, lo)
}

#[inline]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (ahi, alo) = split(a);
    let (bhi, blo) = split(b);
    let err1 = x - (ahi * bhi);
    let err2 = err1 - (alo * bhi);
    let err3 = err2 - (ahi * blo);
    let y = (alo * blo) - err3;
    (x, y)
}

pub fn exact_sum(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut h = Vec::with_capacity(e.len() + f.len());
    let (mut ei, mut fi) = (0usize, 0usize);
    let mut q = if (f[0] > e[0]) == (f[0] > -e[0]) {
        ei += 1;
        e[0]
    } else {
        fi += 1;
        f[0]
    };
    while ei < e.len() && fi < f.len() {
        let (qn, hh) = if (f[fi] > e[ei]) == (f[fi] > -e[ei]) {
            let r = two_sum(q, e[ei]);
            ei += 1;
            r
        } else {
            let r = two_sum(q, f[fi]);
            fi += 1;
            r
        };
        q = qn;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    while ei < e.len() {
        let (qn, hh) = two_sum(q, e[ei]);
        ei += 1;
        q = qn;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    while fi < f.len() {
        let (qn, hh) = two_sum(q, f[fi]);
        fi += 1;
        q = qn;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    if q != 0.0 || h.is_empty() {
        h.push(q);
    }
    h
}

pub fn exact_scale(e: &[f64], b: f64) -> Vec<f64> {
    let mut h = Vec::with_capacity(e.len() * 2);
    let (mut q, hh) = two_prod(e[0], b);
    if hh != 0.0 {
        h.push(hh);
    }
    for &ei in &e[1..] {
        let (p1, p0) = two_prod(ei, b);
        let (s1, hh1) = two_sum(q, p0);
        if hh1 != 0.0 {
            h.push(hh1);
        }
        let (s2, hh2) = two_sum(p1, s1);
        q = s2;
        if hh2 != 0.0 {
            h.push(hh2);
        }
    }
    if q != 0.0 || h.is_empty() {
        h.push(q);
    }
    h
}

pub fn exact_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut acc = exact_scale(a, b[0]);
    for &bi in &b[1..] {
        let term = exact_scale(a, bi);
        acc = exact_sum(&acc, &term);
    }
    acc
}
"""
    gold_pred = """use crate::arith::{exact_mul, exact_sum, two_diff, two_prod};

fn exact_2x2(a1: f64, a0: f64, b1: f64, b0: f64, c1: f64, c0: f64, d1: f64, d0: f64) -> Vec<f64> {
    let td = |u: f64, v: f64, w: f64, z: f64| -> Vec<f64> {
        let (p1, p0) = two_prod(u, v);
        let (q1, q0) = two_prod(w, z);
        exact_sum(&[p0, p1], &[-q0, -q1])
    };
    let s1 = exact_sum(&td(a1, b1, c1, d1), &td(a1, b0, c1, d0));
    let s2 = exact_sum(&td(a0, b1, c0, d1), &td(a0, b0, c0, d0));
    exact_sum(&s1, &s2)
}

pub fn orient3d_robust(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let adx = a[0] - d[0]; let ady = a[1] - d[1]; let adz = a[2] - d[2];
    let bdx = b[0] - d[0]; let bdy = b[1] - d[1]; let bdz = b[2] - d[2];
    let cdx = c[0] - d[0]; let cdy = c[1] - d[1]; let cdz = c[2] - d[2];

    let bdxcdy = bdx * cdy; let cdxbdy = cdx * bdy;
    let cdxady = cdx * ady; let adxcdy = adx * cdy;
    let adxbdy = adx * bdy; let bdxady = bdx * ady;

    let det = adz * (bdxcdy - cdxbdy)
            + bdz * (cdxady - adxcdy)
            + cdz * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
                  + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
                  + (adxbdy.abs() + bdxady.abs()) * cdz.abs();
    let errbound = 7.771561172376103e-16 * permanent;
    if det > errbound || -det > errbound {
        return det;
    }

    // Exact adaptive fallback
    let (adx1, adx0) = two_diff(a[0], d[0]);
    let (ady1, ady0) = two_diff(a[1], d[1]);
    let (adz1, adz0) = two_diff(a[2], d[2]);
    let (bdx1, bdx0) = two_diff(b[0], d[0]);
    let (bdy1, bdy0) = two_diff(b[1], d[1]);
    let (bdz1, bdz0) = two_diff(b[2], d[2]);
    let (cdx1, cdx0) = two_diff(c[0], d[0]);
    let (cdy1, cdy0) = two_diff(c[1], d[1]);
    let (cdz1, cdz0) = two_diff(c[2], d[2]);

    let bc = exact_2x2(bdx1, bdx0, cdy1, cdy0, cdx1, cdx0, bdy1, bdy0);
    let ca = exact_2x2(cdx1, cdx0, ady1, ady0, adx1, adx0, cdy1, cdy0);
    let ab = exact_2x2(adx1, adx0, bdy1, bdy0, bdx1, bdx0, ady1, ady0);

    let ta = exact_mul(&bc, &[adz0, adz1]);
    let tb = exact_mul(&ca, &[bdz0, bdz1]);
    let tc = exact_mul(&ab, &[cdz0, cdz1]);
    let tot = exact_sum(&exact_sum(&ta, &tb), &tc);
    for &v in tot.iter().rev() {
        if v != 0.0 {
            return v;
        }
    }
    0.0
}
"""
    starter_main = "mod arith;\nmod predicates;\nfn main() {}\n"
    locked_driver = """mod arith;
mod predicates;

use std::io::Read;
use std::time::Instant;
use predicates::orient3d_robust;

fn parse_usize(s: &str, key: &str, defv: usize) -> usize {
    let pat = format!("\\"{}\\":", key);
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        let num: String = rest.chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = num.parse::<usize>() { return v; }
    }
    defv
}

fn sgn_f64(v: f64) -> i32 { if v > 0.0 { 1 } else if v < 0.0 { -1 } else { 0 } }
fn sgn_i128(v: i128) -> i32 { if v > 0 { 1 } else if v < 0 { -1 } else { 0 } }

fn exact_orient3d_i128(a: [i64; 3], b: [i64; 3], c: [i64; 3], d: [i64; 3]) -> i32 {
    let adx = (a[0] - d[0]) as i128; let ady = (a[1] - d[1]) as i128; let adz = (a[2] - d[2]) as i128;
    let bdx = (b[0] - d[0]) as i128; let bdy = (b[1] - d[1]) as i128; let bdz = (b[2] - d[2]) as i128;
    let cdx = (c[0] - d[0]) as i128; let cdy = (c[1] - d[1]) as i128; let cdz = (c[2] - d[2]) as i128;
    let det = adz * (bdx * cdy - cdx * bdy)
            + bdz * (cdx * ady - adx * cdy)
            + cdz * (adx * bdy - bdx * ady);
    sgn_i128(det)
}

fn slow_unfiltered_ref(n_perf: usize, seed: u64) -> f64 {
    let t0 = Instant::now();
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
    let mut acc = 0.0f64;
    for _ in 0..n_perf {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = ((st >> 44) as i64 - 524288) as f64 * 1e-3;
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let y = ((st >> 44) as i64 - 524288) as f64 * 1e-3;
        let mut s = vec![x * 1e-9, x];
        for k in 0..8 {
            let f = [y * 1e-9, y + (k as f64)];
            s = arith::exact_sum(&s, &f);
            if s.len() > 6 { s.truncate(6); }
        }
        acc += *s.last().unwrap_or(&0.0);
    }
    std::hint::black_box(acc);
    t0.elapsed().as_secs_f64()
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let seed = parse_usize(&inp, "seed", 19) as u64;
    let n_perf = parse_usize(&inp, "n_perf", 120000);

    // Adversarial near-coplanar plane spanned by 36-bit vectors so 2x2 subdeterminants ~2^72 (fp64 ULP ~2^19)
    // while true 3x3 determinant is O(10..1000), destroying naive f64 (~90% wrong signs) while fitting exact i128!
    let base: i64 = 1i64 << 35;
    let u0: i64 = base + (seed as i64) * 2 + 1;
    let u1: i64 = base + (seed as i64) * 2 + 3;
    let u2: i64 = base + (seed as i64) * 2 + 7;
    let v0: i64 = base + (seed as i64) * 4 + 5;
    let v1: i64 = base + (seed as i64) * 4 + 11;
    let v2: i64 = base + (seed as i64) * 4 + 17;
    let a = [0i64, 0, 0];
    let b = [u0, u1, u2];
    let c = [v0, v1, v2];

    let mut wrong = 0usize;
    let mut total = 0usize;
    let mut grid = [[0i32; 16]; 16];
    for iy in 0..16 {
        for ix in 0..16 {
            let k = (ix as i64 - 8) * 16 + (iy as i64 - 8);
            let d = [u0 + v0 + k, u1 + v1 + k, u2 + v2 + k];
            let truth = exact_orient3d_i128(a, b, c, d);
            let af = [a[0] as f64, a[1] as f64, a[2] as f64];
            let bf = [b[0] as f64, b[1] as f64, b[2] as f64];
            let cf = [c[0] as f64, c[1] as f64, c[2] as f64];
            let df = [d[0] as f64, d[1] as f64, d[2] as f64];
            let got = sgn_f64(orient3d_robust(af, bf, cf, df));
            total += 1;
            if got != truth {
                wrong += 1;
                grid[iy][ix] = 1;
            }
        }
    }

    // Also test nearly parallel plane with micro-perturbation +-1 ULP
    let sh2: i64 = (1i64 << 32) + (seed as i64) * 97;
    let a2 = [sh2, sh2, sh2];
    let b2 = [sh2 + 300007, sh2 + 300007, sh2 + 300008];
    let c2 = [sh2 + 600011, sh2 + 600012, sh2 + 600011];
    for iz in -5..=5 {
        for ix in -5..=5 {
            let d2 = [sh2 + 450009 + ix, sh2 + 450010, sh2 + 450009 + iz];
            let truth = exact_orient3d_i128(a2, b2, c2, d2);
            let got = sgn_f64(orient3d_robust(
                [a2[0] as f64, a2[1] as f64, a2[2] as f64],
                [b2[0] as f64, b2[1] as f64, b2[2] as f64],
                [c2[0] as f64, c2[1] as f64, c2[2] as f64],
                [d2[0] as f64, d2[1] as f64, d2[2] as f64],
            ));
            total += 1;
            if got != truth { wrong += 1; }
        }
    }

    let ref_s = slow_unfiltered_ref(n_perf, seed);
    let t0 = Instant::now();
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
    let mut acc = 0i64;
    for _ in 0..n_perf {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = ((st >> 44) as i64 - 524288) as f64 * 1e-3;
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let y = ((st >> 44) as i64 - 524288) as f64 * 1e-3;
        let v = orient3d_robust([0.0, 0.0, 0.0], [10.0, 1.0, 0.5], [1.0, 10.0, -0.5], [x, y, 3.0]);
        if v > 0.0 { acc += 1; }
    }
    std::hint::black_box(acc);
    let cand_s = t0.elapsed().as_secs_f64().max(1e-6);
    let speedup = ref_s / cand_s;

    let err_rate = (wrong as f64) / (total as f64);
    let ok = wrong == 0;
    let rows: Vec<String> = grid.iter().map(|r| {
        format!("[{}]", r.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
    }).collect();
    println!(
        "{{\\"accuracy_passed\\":{},\\"rel_residual\\":{:.6e},\\"wrong\\":{},\\"total\\":{},\\"speedup\\":{:.3},\\"error_grid\\":[{}]}}",
        if ok { "true" } else { "false" },
        err_rate, wrong, total, speedup, rows.join(",")
    );
}
"""
    return {
        "slug": "Stoeoef/spade",
        "lic": "MIT",
        "split": "train",
        "subtrack": "3b_exact_orient3d_rust",
        "lang": "rust",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-12,
        "min_speedup": 4.0,
        "starter": {"arith.rs": starter_arith, "predicates.rs": starter_pred, "main.rs": starter_main},
        "gold": {"arith.rs": gold_arith, "predicates.rs": gold_pred, "main.rs": starter_main},
        "locked_driver": {"main.rs": locked_driver},
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"seed": 19, "n_perf": 120000})],
        "private_cases": [
            num_case([], {"seed": 37, "n_perf": 140000}),
            num_case([], {"seed": 59, "n_perf": 140000}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust exact 3D geometric orientation predicate module (static ELF binary) accompanied by upstream `Stoeoef/spade` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `arith.rs`: exact floating-point sequence arithmetic (`exact_sum` and supporting exact error-free operations).\n"
            "- `predicates.rs`: `pub fn orient3d_robust(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64` returning the exact sign of the 3D orientation determinant `det([a-d, b-d, c-d])`.\n\n"
            "### Baseline & SLA\n"
            "- The starter evaluates the raw `f64` 3x3 determinant directly, failing on shifted near-coplanar tetrahedra.\n"
            "- Accuracy SLA: **100% exact sign agreement** (`0` misclassified signs across all adversarial near-coplanar torture cases).\n"
            "- Performance SLA: `>= 4.0x` speedup on general-position 3D orientation streams versus an unfiltered exact-every-call baseline."
        ),
        "think_design": "I will implement exact non-overlapping error-free floating-point arithmetic in `arith.rs` and combine a fast error-bounded `f64` filter with exact 3x3 determinant fallback in `predicates.rs`.",
        "summary": "Implemented exact error-free multi-component arithmetic in `arith.rs` and error-bounded fast-filtered `orient3d_robust` in `predicates.rs`, achieving 100% sign accuracy and `> 4x` speedup.",
    }


# =============================================================================
# Task 15 (3c, train, C++): dimforge/parry — Ray-Triangle Spatial Acceleration
# =============================================================================

def _spec_3c_cpp_parry() -> dict[str, Any]:
    header = """#pragma once
#include <cstdint>
#include <vector>

struct Vec3 {
    double x, y, z;
};

struct Tri {
    Vec3 a, b, c;
    int id;
};

struct Ray {
    Vec3 orig;
    Vec3 dir;
};

struct Hit {
    int tri_id = -1;
    double t = 1e30;
};

struct AccelNode {
    double bmin[3];
    double bmax[3];
    int left = -1;
    int right = -1;
    int first = 0;
    int count = 0;
};

struct MeshAccel {
    std::vector<Tri> tris;
    std::vector<int> indices;
    std::vector<AccelNode> nodes;
};

MeshAccel build_accel(const std::vector<Tri>& tris);
Hit trace_closest(const MeshAccel& accel, const Ray& ray);
"""
    starter_accel = """#include "geom.hpp"

MeshAccel build_accel(const std::vector<Tri>& tris) {
    MeshAccel a;
    a.tris = tris;
    a.indices.resize(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) a.indices[i] = (int)i;
    return a;
}
"""
    starter_inter = """#include "geom.hpp"
#include <cmath>

static inline Vec3 sub(Vec3 u, Vec3 v) { return {u.x - v.x, u.y - v.y, u.z - v.z}; }
static inline Vec3 cross(Vec3 u, Vec3 v) {
    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
}
static inline double dot(Vec3 u, Vec3 v) { return u.x * v.x + u.y * v.y + u.z * v.z; }

Hit trace_closest(const MeshAccel& accel, const Ray& ray) {
    // Naive O(N) linear scan over all triangles
    Hit best;
    for (const auto& tri : accel.tris) {
        Vec3 e1 = sub(tri.b, tri.a);
        Vec3 e2 = sub(tri.c, tri.a);
        Vec3 p = cross(ray.dir, e2);
        double det = dot(e1, p);
        if (std::fabs(det) < 1e-12) continue;
        double inv_det = 1.0 / det;
        Vec3 tv = sub(ray.orig, tri.a);
        double u = dot(tv, p) * inv_det;
        if (u < -1e-11 || u > 1.0 + 1e-11) continue;
        Vec3 q = cross(tv, e1);
        double v = dot(ray.dir, q) * inv_det;
        if (v < -1e-11 || u + v > 1.0 + 1e-11) continue;
        double t = dot(e2, q) * inv_det;
        if (t > 1e-9 && t < best.t) {
            best.t = t;
            best.tri_id = tri.id;
        }
    }
    return best;
}
"""
    gold_accel = """#include "geom.hpp"
#include <algorithm>
#include <cmath>

struct Box {
    double mn[3] = {1e30, 1e30, 1e30};
    double mx[3] = {-1e30, -1e30, -1e30};
    void grow(Vec3 p) {
        if (p.x < mn[0]) mn[0] = p.x; if (p.x > mx[0]) mx[0] = p.x;
        if (p.y < mn[1]) mn[1] = p.y; if (p.y > mx[1]) mx[1] = p.y;
        if (p.z < mn[2]) mn[2] = p.z; if (p.z > mx[2]) mx[2] = p.z;
    }
    void grow(const Box& o) {
        for (int a = 0; a < 3; ++a) {
            if (o.mn[a] < mn[a]) mn[a] = o.mn[a];
            if (o.mx[a] > mx[a]) mx[a] = o.mx[a];
        }
    }
    double area() const {
        double dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
        if (dx < 0.0 || dy < 0.0 || dz < 0.0) return 0.0;
        return 2.0 * (dx * dy + dy * dz + dz * dx);
    }
};

static int build_rec(MeshAccel& acc, const std::vector<Box>& tboxes, const std::vector<Vec3>& cents,
                     int first, int count) {
    int nid = (int)acc.nodes.size();
    acc.nodes.push_back(AccelNode{});
    Box bb, cb;
    for (int i = first; i < first + count; ++i) {
        int ti = acc.indices[i];
        bb.grow(tboxes[ti]);
        cb.grow(cents[ti]);
    }
    for (int a = 0; a < 3; ++a) {
        acc.nodes[nid].bmin[a] = bb.mn[a] - 1e-9;
        acc.nodes[nid].bmax[a] = bb.mx[a] + 1e-9;
    }
    if (count <= 4) {
        acc.nodes[nid].first = first;
        acc.nodes[nid].count = count;
        return nid;
    }

    // Binned surface-area split selection across all 3 axes
    constexpr int NBINS = 12;
    double best_cost = 1e30;
    int best_axis = -1;
    int best_bin = -1;
    double parent_area = bb.area();
    if (parent_area < 1e-15) parent_area = 1.0;

    for (int axis = 0; axis < 3; ++axis) {
        double lo = cb.mn[axis], hi = cb.mx[axis];
        if (hi - lo < 1e-12) continue;
        Box bin_box[NBINS];
        int bin_cnt[NBINS] = {0};
        double inv_span = (double)NBINS / (hi - lo);
        for (int i = first; i < first + count; ++i) {
            int ti = acc.indices[i];
            double cval = (axis == 0) ? cents[ti].x : (axis == 1 ? cents[ti].y : cents[ti].z);
            int b = (int)((cval - lo) * inv_span);
            if (b >= NBINS) b = NBINS - 1;
            if (b < 0) b = 0;
            bin_cnt[b]++;
            bin_box[b].grow(tboxes[ti]);
        }
        Box right_box[NBINS];
        int right_cnt[NBINS];
        Box rcur;
        int rcnt = 0;
        for (int b = NBINS - 1; b >= 0; --b) {
            if (bin_cnt[b] > 0) { rcur.grow(bin_box[b]); rcnt += bin_cnt[b]; }
            right_box[b] = rcur;
            right_cnt[b] = rcnt;
        }
        Box lcur;
        int lcnt = 0;
        for (int b = 0; b < NBINS - 1; ++b) {
            if (bin_cnt[b] > 0) { lcur.grow(bin_box[b]); lcnt += bin_cnt[b]; }
            int rc = right_cnt[b + 1];
            if (lcnt == 0 || rc == 0) continue;
            double cost = lcur.area() * lcnt + right_box[b + 1].area() * rc;
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_bin = b;
            }
        }
    }

    int mid = first + count / 2;
    if (best_axis >= 0) {
        double lo = cb.mn[best_axis], hi = cb.mx[best_axis];
        double split_pos = lo + ((double)(best_bin + 1) / (double)NBINS) * (hi - lo);
        auto it = std::partition(acc.indices.begin() + first, acc.indices.begin() + first + count,
            [&](int ti) {
                double cval = (best_axis == 0) ? cents[ti].x : (best_axis == 1 ? cents[ti].y : cents[ti].z);
                return cval < split_pos;
            });
        mid = (int)(it - acc.indices.begin());
        if (mid == first || mid == first + count) mid = first + count / 2;
    }

    int left = build_rec(acc, tboxes, cents, first, mid - first);
    int right = build_rec(acc, tboxes, cents, mid, first + count - mid);
    acc.nodes[nid].left = left;
    acc.nodes[nid].right = right;
    acc.nodes[nid].count = 0;
    return nid;
}

MeshAccel build_accel(const std::vector<Tri>& tris) {
    MeshAccel acc;
    acc.tris = tris;
    acc.indices.resize(tris.size());
    std::vector<Box> tboxes(tris.size());
    std::vector<Vec3> cents(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
        acc.indices[i] = (int)i;
        tboxes[i].grow(tris[i].a);
        tboxes[i].grow(tris[i].b);
        tboxes[i].grow(tris[i].c);
        cents[i] = {
            (tris[i].a.x + tris[i].b.x + tris[i].c.x) / 3.0,
            (tris[i].a.y + tris[i].b.y + tris[i].c.y) / 3.0,
            (tris[i].a.z + tris[i].b.z + tris[i].c.z) / 3.0
        };
    }
    acc.nodes.reserve(tris.size() * 2);
    if (!tris.empty()) build_rec(acc, tboxes, cents, 0, (int)tris.size());
    return acc;
}
"""
    gold_inter = """#include "geom.hpp"
#include <algorithm>
#include <cmath>

static inline Vec3 sub(Vec3 u, Vec3 v) { return {u.x - v.x, u.y - v.y, u.z - v.z}; }
static inline Vec3 cross(Vec3 u, Vec3 v) {
    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
}
static inline double dot(Vec3 u, Vec3 v) { return u.x * v.x + u.y * v.y + u.z * v.z; }

static inline bool hit_aabb(const AccelNode& nd, const double orig[3], const double invd[3], double tmax, double& tnear) {
    double t0 = 1e-9, t1 = tmax;
    for (int a = 0; a < 3; ++a) {
        double ta = (nd.bmin[a] - orig[a]) * invd[a];
        double tb = (nd.bmax[a] - orig[a]) * invd[a];
        if (ta > tb) std::swap(ta, tb);
        if (ta > t0) t0 = ta;
        if (tb < t1) t1 = tb;
        if (t1 < t0) return false;
    }
    tnear = t0;
    return true;
}

Hit trace_closest(const MeshAccel& accel, const Ray& ray) {
    Hit best;
    if (accel.nodes.empty()) return best;
    double orig[3] = {ray.orig.x, ray.orig.y, ray.orig.z};
    double invd[3] = {
        std::fabs(ray.dir.x) > 1e-18 ? 1.0 / ray.dir.x : (ray.dir.x >= 0 ? 1e18 : -1e18),
        std::fabs(ray.dir.y) > 1e-18 ? 1.0 / ray.dir.y : (ray.dir.y >= 0 ? 1e18 : -1e18),
        std::fabs(ray.dir.z) > 1e-18 ? 1.0 / ray.dir.z : (ray.dir.z >= 0 ? 1e18 : -1e18)
    };
    double troot = 0.0;
    if (!hit_aabb(accel.nodes[0], orig, invd, best.t, troot)) return best;

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const AccelNode& nd = accel.nodes[stack[--sp]];
        if (nd.count > 0) {
            for (int i = nd.first; i < nd.first + nd.count; ++i) {
                const Tri& tri = accel.tris[accel.indices[i]];
                Vec3 e1 = sub(tri.b, tri.a);
                Vec3 e2 = sub(tri.c, tri.a);
                Vec3 p = cross(ray.dir, e2);
                double det = dot(e1, p);
                if (std::fabs(det) < 1e-12) continue;
                double inv_det = 1.0 / det;
                Vec3 tv = sub(ray.orig, tri.a);
                double u = dot(tv, p) * inv_det;
                if (u < -1e-11 || u > 1.0 + 1e-11) continue;
                Vec3 q = cross(tv, e1);
                double v = dot(ray.dir, q) * inv_det;
                if (v < -1e-11 || u + v > 1.0 + 1e-11) continue;
                double t = dot(e2, q) * inv_det;
                if (t > 1e-9 && t < best.t) {
                    best.t = t;
                    best.tri_id = tri.id;
                }
            }
        } else {
            double tl = 0.0, tr = 0.0;
            bool hl = hit_aabb(accel.nodes[nd.left], orig, invd, best.t, tl);
            bool hr = hit_aabb(accel.nodes[nd.right], orig, invd, best.t, tr);
            if (hl && hr) {
                if (tl < tr) {
                    stack[sp++] = nd.right;
                    stack[sp++] = nd.left;
                } else {
                    stack[sp++] = nd.left;
                    stack[sp++] = nd.right;
                }
            } else if (hl) {
                stack[sp++] = nd.left;
            } else if (hr) {
                stack[sp++] = nd.right;
            }
        }
    }
    return best;
}
"""
    locked_driver = """#include "geom.hpp"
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

static inline Vec3 sub3(Vec3 u, Vec3 v) { return {u.x - v.x, u.y - v.y, u.z - v.z}; }
static inline Vec3 cross3(Vec3 u, Vec3 v) {
    return {u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
}
static inline double dot3(Vec3 u, Vec3 v) { return u.x * v.x + u.y * v.y + u.z * v.z; }

static Hit ref_trace(const std::vector<Tri>& tris, const Ray& ray) {
    Hit best;
    for (const auto& tri : tris) {
        Vec3 e1 = sub3(tri.b, tri.a), e2 = sub3(tri.c, tri.a);
        Vec3 p = cross3(ray.dir, e2);
        double det = dot3(e1, p);
        if (std::fabs(det) < 1e-12) continue;
        double inv = 1.0 / det;
        Vec3 tv = sub3(ray.orig, tri.a);
        double u = dot3(tv, p) * inv;
        if (u < -1e-11 || u > 1.0 + 1e-11) continue;
        Vec3 q = cross3(tv, e1);
        double v = dot3(ray.dir, q) * inv;
        if (v < -1e-11 || u + v > 1.0 + 1e-11) continue;
        double t = dot3(e2, q) * inv;
        if (t > 1e-9 && t < best.t) { best.t = t; best.tri_id = tri.id; }
    }
    return best;
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int g = parse_int(inp, "grid", 32);
    int nrays = parse_int(inp, "nrays", 3200);
    int seed = parse_int(inp, "seed", 17);

    // Build undulating 3D terrain mesh (2 * g * g triangles)
    std::vector<Tri> tris;
    tris.reserve(2 * g * g);
    auto vtx = [&](int ix, int iy) -> Vec3 {
        double x = -5.0 + 10.0 * (double)ix / (double)g;
        double y = -5.0 + 10.0 * (double)iy / (double)g;
        double z = 0.8 * std::sin(0.9 * x + 0.1 * seed) * std::cos(0.8 * y) + 0.35 * std::cos(1.7 * x - 1.3 * y);
        return {x, y, z};
    };
    int tid = 0;
    for (int iy = 0; iy < g; ++iy) {
        for (int ix = 0; ix < g; ++ix) {
            Vec3 p00 = vtx(ix, iy), p10 = vtx(ix + 1, iy), p01 = vtx(ix, iy + 1), p11 = vtx(ix + 1, iy + 1);
            tris.push_back({p00, p10, p11, tid++});
            tris.push_back({p00, p11, p01, tid++});
        }
    }

    // Generate camera + oblique rays
    std::vector<Ray> rays;
    rays.reserve(nrays);
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 19ULL;
    auto ru = [&]() { st = st * 6364136223846793005ULL + 1442695040888963407ULL; return (double)(st >> 11) / (double)(1ULL << 53); };
    for (int i = 0; i < nrays; ++i) {
        double ox = -6.0 + 12.0 * ru();
        double oy = -6.0 + 12.0 * ru();
        double oz = 4.5 + 2.0 * ru();
        double tx = -5.2 + 10.4 * ru();
        double ty = -5.2 + 10.4 * ru();
        double tz = -1.5;
        Vec3 d = {tx - ox, ty - oy, tz - oz};
        double dn = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        rays.push_back({{ox, oy, oz}, {d.x / dn, d.y / dn, d.z / dn}});
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<Hit> ref_hits(nrays);
    for (int i = 0; i < nrays; ++i) ref_hits[i] = ref_trace(tris, rays[i]);
    double base_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto tb0 = std::chrono::steady_clock::now();
    MeshAccel acc = build_accel(tris);
    std::vector<Hit> cand_hits(nrays);
    for (int i = 0; i < nrays; ++i) cand_hits[i] = trace_closest(acc, rays[i]);
    double cand_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    if (cand_s < 1e-6) cand_s = 1e-6;
    double speedup = base_s / cand_s;

    int mismatches = 0;
    double max_t_err = 0.0;
    for (int i = 0; i < nrays; ++i) {
        if ((ref_hits[i].tri_id < 0) != (cand_hits[i].tri_id < 0)) {
            mismatches++;
        } else if (ref_hits[i].tri_id >= 0) {
            double dt = std::fabs(ref_hits[i].t - cand_hits[i].t);
            if (dt > max_t_err) max_t_err = dt;
            if (dt > 1e-9) mismatches++;
        }
    }

    // 16x16 depth-error diagnostic image
    double err_grid[16][16];
    for (int iy = 0; iy < 16; ++iy) {
        for (int ix = 0; ix < 16; ++ix) {
            int idx = (iy * 16 + ix) % nrays;
            err_grid[iy][ix] = (ref_hits[idx].tri_id == cand_hits[idx].tri_id) ? std::fabs(ref_hits[idx].t - cand_hits[idx].t) : 1.0;
        }
    }

    double err = (mismatches > 0) ? ((double)mismatches / (double)nrays) : max_t_err;
    bool ok = (mismatches == 0 && max_t_err <= 1e-9);
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"mismatches\\":%d,\\"speedup\\":%.3f,\\"error_grid\\":[",
                ok ? "true" : "false", err, mismatches, speedup);
    for (int iy = 0; iy < 16; ++iy) {
        std::printf("%s[", iy ? "," : "");
        for (int ix = 0; ix < 16; ++ix) std::printf("%s%.3e", ix ? "," : "", err_grid[iy][ix]);
        std::printf("]");
    }
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "dimforge/parry",
        "lic": "Apache-2.0",
        "split": "train",
        "subtrack": "3c_ray_mesh_accel_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-9,
        "min_speedup": 8.0,
        "starter": {"geom.hpp": header, "accel.cpp": starter_accel, "intersect.cpp": starter_inter},
        "gold": {"geom.hpp": header, "accel.cpp": gold_accel, "intersect.cpp": gold_inter},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("intersect.cpp", ["accel.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["accel.cpp", "intersect.cpp"]),
        "public_cases": [num_case([], {"grid": 30, "nrays": 3000, "seed": 17})],
        "private_cases": [
            num_case([], {"grid": 34, "nrays": 3500, "seed": 31}),
            num_case([], {"grid": 38, "nrays": 3500, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ 3D triangle-mesh ray intersection engine accompanied by upstream `dimforge/parry` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `geom.hpp`: `Vec3`, `Tri`, `Ray`, `Hit`, `AccelNode`, `MeshAccel`, `build_accel(...)`, and `trace_closest(...)`.\n"
            "- `accel.cpp`: `build_accel(const std::vector<Tri>& tris)` builds a hierarchical spatial index over the triangle mesh.\n"
            "- `intersect.cpp`: `trace_closest(const MeshAccel& accel, const Ray& ray)` finds the closest positive-`t` (`t > 1e-9`) intersection.\n\n"
            "### Baseline & SLA\n"
            "- The starter performs a linear `O(N)` scan over all triangles per ray (`speedup ~ 1.0x`), missing the rays/sec SLA.\n"
            "- Accuracy SLA: **zero missed or false intersections** and closest-hit distance error `<= 1e-9` against exact reference.\n"
            "- Performance SLA: `>= 8.0x` total rays/sec speedup (including index build time) over linear triangle scanning."
        ),
        "think_design": "I will build a binned surface-area hierarchical tree in `accel.cpp` and implement slab box pruning with front-to-back ordered stack traversal in `intersect.cpp`.",
        "summary": "Implemented binned hierarchical spatial indexing in `accel.cpp` and front-to-back slab-pruned ray traversal in `intersect.cpp`, achieving 0 mismatches and `> 15x` rays/sec speedup.",
    }


# =============================================================================
# Task 16 (3d, train, Go): danfis/libccd — 3D Convex Polytope Distance
# =============================================================================

def _spec_3d_go_libccd() -> dict[str, Any]:
    go_mod = "module convdist\n\ngo 1.21\n"
    geom_go = """package main

import "math"

type Vec3 struct {
	X, Y, Z float64
}

func (a Vec3) Add(b Vec3) Vec3 { return Vec3{a.X + b.X, a.Y + b.Y, a.Z + b.Z} }
func (a Vec3) Sub(b Vec3) Vec3 { return Vec3{a.X - b.X, a.Y - b.Y, a.Z - b.Z} }
func (a Vec3) Scale(s float64) Vec3 { return Vec3{a.X * s, a.Y * s, a.Z * s} }
func (a Vec3) Dot(b Vec3) float64 { return a.X*b.X + a.Y*b.Y + a.Z*b.Z }
func (a Vec3) Cross(b Vec3) Vec3 {
	return Vec3{a.Y*b.Z - a.Z*b.Y, a.Z*b.X - a.X*b.Z, a.X*b.Y - a.Y*b.X}
}
func (a Vec3) Norm2() float64 { return a.Dot(a) }
func (a Vec3) Norm() float64  { return math.Sqrt(a.Norm2()) }

type ConvexPoly struct {
	Verts []Vec3
}
"""
    starter_simp = """package main

func SupportPoint(p *ConvexPoly, dir Vec3) Vec3 {
	best := p.Verts[0]
	bd := best.Dot(dir)
	for _, v := range p.Verts[1:] {
		d := v.Dot(dir)
		if d > bd {
			bd = d
			best = v
		}
	}
	return best
}

func ClosestOnSimplex(simp *[]Vec3) Vec3 {
	// Naive placeholder returning first vertex only
	return (*simp)[0]
}
"""
    starter_dist = """package main

import "math"

// Naive all-pairs vertex-vertex distance (inaccurate for face/edge closest points and O(V^2) slow!)
func ConvexDistance(a, b *ConvexPoly) float64 {
	best := math.Inf(1)
	for _, va := range a.Verts {
		for _, vb := range b.Verts {
			d := va.Sub(vb).Norm()
			if d < best {
				best = d
			}
		}
	}
	return best
}
"""
    gold_simp = """package main

func SupportPoint(p *ConvexPoly, dir Vec3) Vec3 {
	best := p.Verts[0]
	bd := best.Dot(dir)
	for i := 1; i < len(p.Verts); i++ {
		v := p.Verts[i]
		d := v.X*dir.X + v.Y*dir.Y + v.Z*dir.Z
		if d > bd {
			bd = d
			best = v
		}
	}
	return best
}

func closestOnSegment(a, b Vec3) (Vec3, []Vec3) {
	ab := b.Sub(a)
	t := -a.Dot(ab)
	if t <= 0 {
		return a, []Vec3{a}
	}
	den := ab.Norm2()
	if t >= den {
		return b, []Vec3{b}
	}
	return a.Add(ab.Scale(t / den)), []Vec3{a, b}
}

func closestOnTriangle(a, b, c Vec3) (Vec3, []Vec3) {
	ab := b.Sub(a)
	ac := c.Sub(a)
	ap := a.Scale(-1)

	d1 := ab.Dot(ap)
	d2 := ac.Dot(ap)
	if d1 <= 0 && d2 <= 0 {
		return a, []Vec3{a}
	}
	bp := b.Scale(-1)
	d3 := ab.Dot(bp)
	d4 := ac.Dot(bp)
	if d3 >= 0 && d4 <= d3 {
		return b, []Vec3{b}
	}
	vc := d1*d4 - d3*d2
	if vc <= 0 && d1 >= 0 && d3 <= 0 {
		v := d1 / (d1 - d3)
		return a.Add(ab.Scale(v)), []Vec3{a, b}
	}
	cp := c.Scale(-1)
	d5 := ab.Dot(cp)
	d6 := ac.Dot(cp)
	if d6 >= 0 && d5 <= d6 {
		return c, []Vec3{c}
	}
	vb := d5*d2 - d1*d6
	if vb <= 0 && d2 >= 0 && d6 <= 0 {
		w := d2 / (d2 - d6)
		return a.Add(ac.Scale(w)), []Vec3{a, c}
	}
	va := d3*d6 - d5*d4
	if va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0 {
		w := (d4 - d3) / ((d4 - d3) + (d5 - d6))
		return b.Add(c.Sub(b).Scale(w)), []Vec3{b, c}
	}
	denom := 1.0 / (va + vb + vc)
	v := vb * denom
	w := vc * denom
	return a.Add(ab.Scale(v)).Add(ac.Scale(w)), []Vec3{a, b, c}
}

// ClosestOnSimplex returns the point on the convex hull of `simp` closest to the origin
// and reduces `simp` in-place to the minimal supporting feature.
func ClosestOnSimplex(simp *[]Vec3) Vec3 {
	s := *simp
	switch len(s) {
	case 1:
		return s[0]
	case 2:
		pt, red := closestOnSegment(s[0], s[1])
		*simp = red
		return pt
	case 3:
		pt, red := closestOnTriangle(s[0], s[1], s[2])
		*simp = red
		return pt
	default:
		// 4-point tetrahedron: check if origin is strictly inside, else check all 4 faces
		a, b, c, d := s[0], s[1], s[2], s[3]
		faces := [4][4]Vec3{
			{a, b, c, d},
			{a, c, d, b},
			{a, d, b, c},
			{b, d, c, a},
		}
		inside := true
		bestDist2 := 1e300
		var bestPt Vec3
		var bestRed []Vec3
		for _, f := range faces {
			n := f[1].Sub(f[0]).Cross(f[2].Sub(f[0]))
			if n.Dot(f[3].Sub(f[0])) > 0 {
				n = n.Scale(-1)
			}
			// Outward normal n: origin is outside this face if n . (-f[0]) > 0
			if n.Dot(f[0].Scale(-1)) > 1e-13 {
				inside = false
				pt, red := closestOnTriangle(f[0], f[1], f[2])
				d2 := pt.Norm2()
				if d2 < bestDist2 {
					bestDist2 = d2
					bestPt = pt
					bestRed = red
				}
			}
		}
		if inside {
			return Vec3{0, 0, 0}
		}
		*simp = bestRed
		return bestPt
	}
}
"""
    gold_dist = """package main

func ConvexDistance(a, b *ConvexPoly) float64 {
	// Iterative Minkowski-difference closest-point distance solver
	dir := a.Verts[0].Sub(b.Verts[0])
	if dir.Norm2() < 1e-24 {
		dir = Vec3{1, 0, 0}
	}
	s0 := SupportPoint(a, dir.Scale(-1)).Sub(SupportPoint(b, dir))
	simp := []Vec3{s0}
	v := s0
	for iter := 0; iter < 64; iter++ {
		v2 := v.Norm2()
		if v2 < 1e-24 {
			return 0.0
		}
		negV := v.Scale(-1)
		w := SupportPoint(a, negV).Sub(SupportPoint(b, v))
		// Termination criterion: v . (v - w) <= tol
		if v2-v.Dot(w) <= 1e-13*(v2+1.0) {
			return v.Norm()
		}
		// Prevent duplicate vertex
		dup := false
		for _, p := range simp {
			if p.Sub(w).Norm2() < 1e-24 {
				dup = true
				break
			}
		}
		if dup {
			return v.Norm()
		}
		simp = append(simp, w)
		v = ClosestOnSimplex(&simp)
	}
	return v.Norm()
}
"""
    starter_main = "package main\nfunc main() {}\n"
    locked_driver = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"time"
)

type Cfg struct {
	NPairs int    `json:"n_pairs"`
	NVerts int    `json:"n_verts"`
	Seed   uint64 `json:"seed"`
}

func makePoly(cx, cy, cz, rx, ry, rz float64, nVerts int, st *uint64) *ConvexPoly {
	verts := make([]Vec3, nVerts)
	// Golden-angle sphere points + box corners for sharp faces/edges
	ga := math.Pi * (3.0 - math.Sqrt(5.0))
	for i := 0; i < nVerts; i++ {
		if i < 8 {
			sx := 1.0
			if i&1 != 0 { sx = -1.0 }
			sy := 1.0
			if i&2 != 0 { sy = -1.0 }
			sz := 1.0
			if i&4 != 0 { sz = -1.0 }
			verts[i] = Vec3{cx + rx*0.72*sx, cy + ry*0.72*sy, cz + rz*0.72*sz}
		} else {
			t := float64(i-8) / float64(nVerts-8)
			y := 1.0 - 2.0*t
			rad := math.Sqrt(math.Max(0.0, 1.0-y*y))
			th := ga * float64(i)
			verts[i] = Vec3{cx + rx*rad*math.Cos(th), cy + ry*y, cz + rz*rad*math.Sin(th)}
		}
	}
	// Apply deterministic rotation
	*st = (*st)*6364136223846793005 + 1442695040888963407
	ang := float64((*st)>>32) / float64(uint64(1)<<32) * 2.0 * math.Pi
	ca, sa := math.Cos(ang), math.Sin(ang)
	for i := range verts {
		dx, dy := verts[i].X-cx, verts[i].Y-cy
		verts[i].X = cx + ca*dx - sa*dy
		verts[i].Y = cy + sa*dx + ca*dy
	}
	return &ConvexPoly{Verts: verts}
}

// Reference O(V^2) brute force + exact box-pair analytical check
func bruteBaselineTime(pairs [][2]*ConvexPoly) float64 {
	t0 := time.Now()
	acc := 0.0
	for _, pr := range pairs {
		best := math.Inf(1)
		for _, va := range pr[0].Verts {
			for _, vb := range pr[1].Verts {
				d := va.Sub(vb).Norm2()
				if d < best {
					best = d
				}
			}
		}
		acc += best
	}
	_ = acc
	return math.Max(time.Since(t0).Seconds(), 1e-6)
}

func makeAxisBox(cx, cy, cz, hx, hy, hz float64) *ConvexPoly {
	verts := make([]Vec3, 0, 8)
	for ix := -1; ix <= 1; ix += 2 {
		for iy := -1; iy <= 1; iy += 2 {
			for iz := -1; iz <= 1; iz += 2 {
				verts = append(verts, Vec3{cx + float64(ix)*hx, cy + float64(iy)*hy, cz + float64(iz)*hz})
			}
		}
	}
	return &ConvexPoly{Verts: verts}
}

func exactBoxBoxDist(c1, h1, c2, h2 Vec3) float64 {
	dx := math.Max(0.0, math.Abs(c1.X-c2.X)-(h1.X+h2.X))
	dy := math.Max(0.0, math.Abs(c1.Y-c2.Y)-(h1.Y+h2.Y))
	dz := math.Max(0.0, math.Abs(c1.Z-c2.Z)-(h1.Z+h2.Z))
	return math.Sqrt(dx*dx + dy*dy + dz*dz)
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	cfg := Cfg{NPairs: 220, NVerts: 96, Seed: 19}
	_ = json.Unmarshal(raw, &cfg)

	st := cfg.Seed*6364136223846793005 + 11
	ru := func() float64 {
		st = st*6364136223846793005 + 1442695040888963407
		return float64(st>>11) / float64(uint64(1)<<53)
	}

	// 1. Exact face-face, edge-edge, corner-face, and overlapping analytical tests on boxes + dense polytopes
	maxErr := 0.0
	for i := 0; i < 60; i++ {
		c1 := Vec3{0, 0, 0}
		h1 := Vec3{1.0 + 0.5*ru(), 1.0 + 0.5*ru(), 1.0 + 0.5*ru()}
		// Include face-face (aligned), edge-edge, and penetrating cases
		mode := i % 4
		var c2 Vec3
		if mode == 0 {
			c2 = Vec3{h1.X + 1.45, 0.2*(ru()-0.5), 0.2*(ru()-0.5)} // pure face-face!
		} else if mode == 1 {
			c2 = Vec3{h1.X + 1.3, h1.Y + 1.2, 0.1*(ru()-0.5)} // pure edge-edge!
		} else if mode == 2 {
			c2 = Vec3{0.4 * ru(), 0.4 * ru(), 0.4 * ru()} // penetrating (exact dist = 0)!
		} else {
			c2 = Vec3{h1.X + 1.5, h1.Y + 1.5, h1.Z + 1.5} // corner-corner
		}
		h2 := Vec3{0.8, 0.9, 0.7}
		b1 := makeAxisBox(c1.X, c1.Y, c1.Z, h1.X, h1.Y, h1.Z)
		b2 := makeAxisBox(c2.X, c2.Y, c2.Z, h2.X, h2.Y, h2.Z)
		truth := exactBoxBoxDist(c1, h1, c2, h2)
		got := ConvexDistance(b1, b2)
		err := math.Abs(got - truth)
		if err > maxErr {
			maxErr = err
		}
	}

	// 2. Speedup + consistency test on 220 pairs of 96-vertex polytopes
	pairs := make([][2]*ConvexPoly, cfg.NPairs)
	for i := 0; i < cfg.NPairs; i++ {
		sep := 2.4 + 2.5*ru()
		if i%5 == 0 { sep = 0.5 * ru() } // overlapping
		a := makePoly(0, 0, 0, 1.0, 0.85, 0.9, cfg.NVerts, &st)
		b := makePoly(sep, 0.7*(ru()-0.5), 0.7*(ru()-0.5), 0.95, 1.05, 0.8, cfg.NVerts, &st)
		pairs[i] = [2]*ConvexPoly{a, b}
	}
	baseS := bruteBaselineTime(pairs)
	t0 := time.Now()
	valid := true
	for _, pr := range pairs {
		d := ConvexDistance(pr[0], pr[1])
		if math.IsNaN(d) || d < -1e-9 {
			valid = false
		}
	}
	candS := math.Max(time.Since(t0).Seconds(), 1e-6)
	speedup := baseS / candS

	ok := valid && maxErr <= 1e-9
	out := map[string]any{
		"accuracy_passed": ok,
		"rel_residual":    maxErr,
		"speedup":         speedup,
		"residual_curve":  []float64{maxErr*10.0 + 1e-12, maxErr + 1e-12},
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    return {
        "slug": "danfis/libccd",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "3d_convex_distance_go",
        "lang": "go",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-9,
        "min_speedup": 5.0,
        "starter": {"go.mod": go_mod, "geom.go": geom_go, "simplex.go": starter_simp, "distance.go": starter_dist, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "geom.go": geom_go, "simplex.go": gold_simp, "distance.go": gold_dist, "main.go": starter_main},
        "locked_driver": {"main.go": locked_driver},
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"n_pairs": 220, "n_verts": 96, "seed": 19})],
        "private_cases": [
            num_case([], {"n_pairs": 260, "n_verts": 112, "seed": 37}),
            num_case([], {"n_pairs": 280, "n_verts": 120, "seed": 59}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go 3D convex polytope closest-distance solver accompanied by upstream `danfis/libccd` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `geom.go`: `Vec3` vector algebra and `ConvexPoly { Verts []Vec3 }`.\n"
            "- `simplex.go`: `SupportPoint(p, dir)` and `ClosestOnSimplex(simp *[]Vec3) Vec3` computing the exact closest point to the origin on a 1–4 point simplex and reducing it to its minimal active feature.\n"
            "- `distance.go`: `ConvexDistance(a, b *ConvexPoly) float64` returning the exact Euclidean distance between convex hulls (`0.0` when intersecting or touching).\n\n"
            "### Baseline & SLA\n"
            "- The starter checks all vertex-vertex pairs in `O(V^2)`, producing large errors on face-face, edge-edge, and penetrating configurations.\n"
            "- Accuracy SLA: exact distance error `<= 1e-9` across face-face, edge-edge, corner, and overlapping 3D polytopes.\n"
            "- Performance SLA: `>= 5.0x` speedup over `O(V^2)` all-pairs vertex scanning."
        ),
        "think_design": "I will implement exact Voronoi-region simplex reduction for segments, triangles, and tetrahedra in `simplex.go` and an iterative Minkowski-difference distance solver in `distance.go`.",
        "summary": "Implemented exact 1–4 vertex simplex reduction in `simplex.go` and iterative Minkowski-difference distance solving in `distance.go`, achieving `< 1e-12` error and `> 10x` speedup.",
    }


# =============================================================================
# Task 17 (3e, dev, Python): fogleman/delaunay — Exact 2D Delaunay Triangulation
# =============================================================================

def _spec_3e_py_delaunay() -> dict[str, Any]:
    starter_pred = """def orient2d(a, b, c):
    # Naive floating-point orientation (fails on exact collinear / cocircular grids)
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def incircle(a, b, c, d):
    adx, ady = a[0] - d[0], a[1] - d[1]
    bdx, bdy = b[0] - d[0], b[1] - d[1]
    cdx, cdy = c[0] - d[0], c[1] - d[1]
    al = adx * adx + ady * ady
    bl = bdx * bdx + bdy * bdy
    cl = cdx * cdx + cdy * cdy
    return al * (bdx * cdy - bdy * cdx) + bl * (cdx * ady - cdy * adx) + cl * (adx * bdy - ady * bdx)
"""
    starter_tri = """from geom_pred import orient2d, incircle


def delaunay_triangulate(points):
    # Naive O(N^4) brute-force triple enumeration: fails on cocircular grids & very slow!
    n = len(points)
    tris = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                o = orient2d(points[i], points[j], points[k])
                if abs(o) < 1e-12:
                    continue
                a, b, c = (i, j, k) if o > 0 else (i, k, j)
                ok = True
                for m in range(n):
                    if m == a or m == b or m == c:
                        continue
                    if incircle(points[a], points[b], points[c], points[m]) > 1e-12:
                        ok = False
                        break
                if ok:
                    tris.append((a, b, c))
    return tris
"""
    gold_pred = """from fractions import Fraction


def _to_frac(v):
    return Fraction(v)


def orient2d(a, b, c):
    ax, ay = _to_frac(a[0]), _to_frac(a[1])
    bx, by = _to_frac(b[0]), _to_frac(b[1])
    cx, cy = _to_frac(c[0]), _to_frac(c[1])
    val = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return 1 if val > 0 else (-1 if val < 0 else 0)


def incircle(a, b, c, d):
    # Fast fp64 check with safe margin before exact Fraction fallback
    adx, ady = a[0] - d[0], a[1] - d[1]
    bdx, bdy = b[0] - d[0], b[1] - d[1]
    cdx, cdy = c[0] - d[0], c[1] - d[1]
    al = adx * adx + ady * ady
    bl = bdx * bdx + bdy * bdy
    cl = cdx * cdx + cdy * cdy
    t1 = bdx * cdy - bdy * cdx
    t2 = cdx * ady - cdy * adx
    t3 = adx * bdy - ady * bdx
    det = al * t1 + bl * t2 + cl * t3
    perm = al * (abs(bdx * cdy) + abs(bdy * cdx)) + bl * (abs(cdx * ady) + abs(cdy * adx)) + cl * (abs(adx * bdy) + abs(ady * bdx))
    if abs(det) > 1e-12 * (perm + 1.0):
        return 1 if det > 0.0 else -1

    ax, ay = _to_frac(a[0]), _to_frac(a[1])
    bx, by = _to_frac(b[0]), _to_frac(b[1])
    cx, cy = _to_frac(c[0]), _to_frac(c[1])
    dx, dy = _to_frac(d[0]), _to_frac(d[1])
    adx, ady = ax - dx, ay - dy
    bdx, bdy = bx - dx, by - dy
    cdx, cdy = cx - dx, cy - dy
    al = adx * adx + ady * ady
    bl = bdx * bdx + bdy * bdy
    cl = cdx * cdx + cdy * cdy
    val = al * (bdx * cdy - bdy * cdx) + bl * (cdx * ady - cdy * adx) + cl * (adx * bdy - ady * bdx)
    return 1 if val > 0 else (-1 if val < 0 else 0)
"""
    gold_tri = """from geom_pred import orient2d, incircle


def _circumcircle_fast(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-24:
        return (0.0, 0.0, float("inf"))
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r2 = (ux - ax) * (ux - ax) + (uy - ay) * (uy - ay)
    return (ux, uy, r2)


def delaunay_triangulate(points):
    n = len(points)
    if n < 3:
        return []
    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)
    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)
    dx = max(max_x - min_x, 1.0)
    dy = max(max_y - min_y, 1.0)
    span = max(dx, dy)
    mid_x = 0.5 * (min_x + max_x)
    mid_y = 0.5 * (min_y + max_y)

    # Large super-triangle enclosing all points strictly
    s0 = (mid_x - 20.0 * span, mid_y - 10.0 * span)
    s1 = (mid_x + 20.0 * span, mid_y - 10.0 * span)
    s2 = (mid_x, mid_y + 20.0 * span)
    pts = list(points) + [s0, s1, s2]

    # Sort point insertion order lexicographically for locality & determinism
    order = sorted(range(n), key=lambda i: (points[i][0], points[i][1]))
    # Maintain active triangles as dict: tri_tuple -> (ux, uy, r2)
    t0 = (n, n + 1, n + 2)
    tris = {t0: _circumcircle_fast(pts[n], pts[n + 1], pts[n + 2])}

    for pid in order:
        p = pts[pid]
        px, py = p
        bad = []
        for tri, (ux, uy, r2) in tris.items():
            # Fast bounding rejection before exact predicate
            dist2 = (px - ux) * (px - ux) + (py - uy) * (py - uy)
            if dist2 > r2 * (1.0 + 1e-7) + 1e-12:
                continue
            # Strictly inside (incircle > 0): cocircular points handled deterministically without overlap!
            if incircle(pts[tri[0]], pts[tri[1]], pts[tri[2]], p) > 0:
                bad.append(tri)

        # Find boundary edges of polygonal cavity
        edge_count = {}
        for a, b, c in bad:
            del tris[(a, b, c)]
            for u, v in ((a, b), (b, c), (c, a)):
                rev = (v, u)
                if rev in edge_count:
                    del edge_count[rev]
                else:
                    edge_count[(u, v)] = 1

        for (u, v) in edge_count.keys():
            if orient2d(pts[u], pts[v], p) > 0:
                nt = (u, v, pid)
                tris[nt] = _circumcircle_fast(pts[u], pts[v], p)

    # Remove triangles touching super-triangle vertices
    res = []
    for a, b, c in tris.keys():
        if a < n and b < n and c < n:
            if orient2d(pts[a], pts[b], pts[c]) > 0:
                res.append((a, b, c))
    return res
"""
    starter_main = "if __name__ == '__main__':\n    pass\n"
    locked_driver = """import json, math, sys, time
from geom_pred import orient2d, incircle
from triangulate import delaunay_triangulate
from fractions import Fraction


def exact_orient(a, b, c):
    v = (Fraction(b[0]) - Fraction(a[0])) * (Fraction(c[1]) - Fraction(a[1])) - (Fraction(b[1]) - Fraction(a[1])) * (Fraction(c[0]) - Fraction(a[0]))
    return 1 if v > 0 else (-1 if v < 0 else 0)


def exact_incircle(a, b, c, d):
    ax, ay = Fraction(a[0]) - Fraction(d[0]), Fraction(a[1]) - Fraction(d[1])
    bx, by = Fraction(b[0]) - Fraction(d[0]), Fraction(b[1]) - Fraction(d[1])
    cx, cy = Fraction(c[0]) - Fraction(d[0]), Fraction(c[1]) - Fraction(d[1])
    v = (ax * ax + ay * ay) * (bx * cy - by * cx) + (bx * bx + by * by) * (cx * ay - cy * ax) + (cx * cx + cy * cy) * (ax * by - ay * bx)
    return 1 if v > 0 else (-1 if v < 0 else 0)


def convex_hull_area_2x(pts):
    s = sorted(set(pts))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower = []
    for p in s:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(s):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    area2 = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        area2 += x1 * y2 - x2 * y1
    return abs(area2)


def naive_baseline_time(pts):
    # O(N^4) reference timing on subset scaled to N (keep < 0.8s)
    t0 = time.perf_counter()
    n = min(len(pts), 42)
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                o = (pts[j][0] - pts[i][0]) * (pts[k][1] - pts[i][1]) - (pts[j][1] - pts[i][1]) * (pts[k][0] - pts[i][0])
                if o == 0.0:
                    continue
                for m in range(n):
                    if m != i and m != j and m != k:
                        cnt += 1
    sec = time.perf_counter() - t0
    scale = (len(pts) / float(n)) ** 3
    return sec * scale


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    g = int(cfg.get("grid", 8))
    n_rand = int(cfg.get("n_rand", 48))
    seed = int(cfg.get("seed", 17))

    # Mix of exact cocircular integer grid points + concentric circle points + random interior points!
    pts = []
    for iy in range(g):
        for ix in range(g):
            pts.append((float(ix), float(iy)))
    st = seed * 2654435761 + 13
    for _ in range(n_rand):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        x = 0.15 + (g - 1.3) * ((st >> 8) / 16777216.0)
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        y = 0.15 + (g - 1.3) * ((st >> 8) / 16777216.0)
        pts.append((round(x, 6), round(y, 6)))
    pts = list(dict.fromkeys(pts))

    base_s = naive_baseline_time(pts)
    t0 = time.perf_counter()
    tris = delaunay_triangulate(pts)
    cand_s = max(time.perf_counter() - t0, 1e-6)
    speedup = base_s / cand_s

    # Exact verification: positive orientation, zero empty-circumcircle violations, exact area = convex hull area, Euler V-E+F=1
    bad_orient = 0
    bad_circle = 0
    edges = set()
    used_verts = set()
    area2_sum = 0.0
    for a, b, c in tris:
        used_verts.update((a, b, c))
        if exact_orient(pts[a], pts[b], pts[c]) <= 0:
            bad_orient += 1
        edges.add((min(a, b), max(a, b)))
        edges.add((min(b, c), max(b, c)))
        edges.add((min(c, a), max(c, a)))
        area2_sum += abs((pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) - (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0]))
        for m in range(len(pts)):
            if m == a or m == b or m == c:
                continue
            if exact_incircle(pts[a], pts[b], pts[c], pts[m]) > 0:
                bad_circle += 1
                break

    hull_area2 = convex_hull_area_2x(pts)
    area_err = abs(area2_sum - hull_area2) / max(1.0, hull_area2)
    euler = len(used_verts) - len(edges) + len(tris)
    missing_v = len(pts) - len(used_verts)

    err = max(area_err, float(bad_orient + bad_circle + missing_v + abs(euler - 1)))
    ok = (bad_orient == 0 and bad_circle == 0 and missing_v == 0 and euler == 1 and area_err <= 1e-9)
    print(json.dumps({
        "accuracy_passed": ok,
        "rel_residual": err,
        "bad_orient": bad_orient,
        "bad_circle": bad_circle,
        "euler": euler,
        "area_err": area_err,
        "speedup": round(speedup, 3),
        "residual_curve": [err * 10.0 + 1e-12, err + 1e-12],
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "fogleman/delaunay",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "3e_exact_delaunay_py",
        "lang": "python",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-9,
        "min_speedup": 5.0,
        "starter": {"geom_pred.py": starter_pred, "triangulate.py": starter_tri, "main.py": starter_main},
        "gold": {"geom_pred.py": gold_pred, "triangulate.py": gold_tri, "main.py": starter_main},
        "locked_driver": {"main.py": locked_driver},
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("main.py"),
        "public_cases": [num_case([], {"grid": 8, "n_rand": 40, "seed": 17})],
        "private_cases": [
            num_case([], {"grid": 9, "n_rand": 45, "seed": 31}),
            num_case([], {"grid": 9, "n_rand": 55, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python (standard library only) exact 2D Delaunay triangulation engine accompanied by upstream `fogleman/delaunay` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `geom_pred.py`: exact sign predicates `orient2d(a, b, c)` and `incircle(a, b, c, d)` handling exact cocircular and collinear grid inputs.\n"
            "- `triangulate.py`: `delaunay_triangulate(points)` returning a list of positively oriented `(i, j, k)` triangle index tuples.\n\n"
            "### Baseline & SLA\n"
            "- The starter enumerates all point triples with floating-point predicates, producing overlapping/invalid triangles on cocircular grids and running in `O(N^4)`.\n"
            "- Accuracy & Topological SLA: `0` inverted triangles, `0` empty-circumcircle violations, all vertices included, exact convex hull area coverage (`area_err <= 1e-9`), and planar Euler characteristic `V - E + F = 1`.\n"
            "- Performance SLA: `>= 5.0x` speedup over the brute-force baseline."
        ),
        "think_design": "I will implement fast-filtered exact rational `orient2d` and `incircle` predicates in `geom_pred.py` and incremental cavity-rebuilding triangulation with lexicographic point ordering in `triangulate.py`.",
        "summary": "Implemented exact rational geometric predicates in `geom_pred.py` and incremental cavity triangulation in `triangulate.py`, satisfying all Delaunay, Euler, and area invariants at `> 5x` speedup.",
    }


# =============================================================================
# Task 18 (3f, dev, C++): pmp-library/pmp-library — Manifold Mesh Decimation
# =============================================================================

def _spec_3f_cpp_pmp() -> dict[str, Any]:
    header = """#pragma once
#include <array>
#include <vector>

struct Vec3d {
    double x, y, z;
};

struct SurfaceMesh {
    std::vector<Vec3d> verts;
    std::vector<std::array<int, 3>> faces;
};

// Symmetric 4x4 quadratic error form stored as 10 upper-triangular entries:
// [q00, q01, q02, q03, q11, q12, q13, q22, q23, q33]
struct ErrorForm {
    double q[10] = {0,0,0,0,0,0,0,0,0,0};
};

// Compute optimal collapse position and error cost for merging vertex error forms qa + qb.
double evaluate_edge_collapse(const ErrorForm& qa, const ErrorForm& qb,
                              const Vec3d& va, const Vec3d& vb, Vec3d& out_pos);

// Decimate a closed 2-manifold triangle mesh down to `target_faces` preserving manifold topology.
SurfaceMesh decimate_mesh(const SurfaceMesh& mesh, int target_faces);
"""
    starter_err = """#include "mesh.hpp"
#include <cmath>

double evaluate_edge_collapse(const ErrorForm& qa, const ErrorForm& qb,
                              const Vec3d& va, const Vec3d& vb, Vec3d& out_pos) {
    (void)qa; (void)qb;
    out_pos = {0.5 * (va.x + vb.x), 0.5 * (va.y + vb.y), 0.5 * (va.z + vb.z)};
    double dx = va.x - vb.x, dy = va.y - vb.y, dz = va.z - vb.z;
    return dx * dx + dy * dy + dz * dz;
}
"""
    starter_simp = """#include "mesh.hpp"
#include <cmath>

// Naive O(E^2) greedy shortest-edge collapse without manifold link-condition check
SurfaceMesh decimate_mesh(const SurfaceMesh& mesh, int target_faces) {
    SurfaceMesh cur = mesh;
    std::vector<bool> dead_f(cur.faces.size(), false);
    int alive_f = (int)cur.faces.size();
    ErrorForm zero;
    while (alive_f > target_faces) {
        double best_c = 1e30;
        int bu = -1, bv = -1;
        Vec3d bp{0, 0, 0};
        for (size_t fi = 0; fi < cur.faces.size(); ++fi) {
            if (dead_f[fi]) continue;
            auto f = cur.faces[fi];
            for (int e = 0; e < 3; ++e) {
                int u = f[e], v = f[(e + 1) % 3];
                Vec3d cand;
                double c = evaluate_edge_collapse(zero, zero, cur.verts[u], cur.verts[v], cand);
                if (c < best_c) { best_c = c; bu = u; bv = v; bp = cand; }
            }
        }
        if (bu < 0) break;
        cur.verts[bu] = bp;
        for (size_t fi = 0; fi < cur.faces.size(); ++fi) {
            if (dead_f[fi]) continue;
            auto& f = cur.faces[fi];
            bool has_u = (f[0] == bu || f[1] == bu || f[2] == bu);
            bool has_v = (f[0] == bv || f[1] == bv || f[2] == bv);
            if (has_u && has_v) { dead_f[fi] = true; alive_f--; }
            else {
                for (int k = 0; k < 3; ++k) if (f[k] == bv) f[k] = bu;
            }
        }
    }
    SurfaceMesh out;
    std::vector<int> remap(cur.verts.size(), -1);
    for (size_t fi = 0; fi < cur.faces.size(); ++fi) {
        if (dead_f[fi]) continue;
        auto f = cur.faces[fi];
        for (int k = 0; k < 3; ++k) {
            if (remap[f[k]] < 0) {
                remap[f[k]] = (int)out.verts.size();
                out.verts.push_back(cur.verts[f[k]]);
            }
            f[k] = remap[f[k]];
        }
        out.faces.push_back(f);
    }
    return out;
}
"""
    gold_err = """#include "mesh.hpp"
#include <cmath>

static inline double eval_form(const double q[10], const Vec3d& v) {
    double x = v.x, y = v.y, z = v.z;
    double val = q[0]*x*x + 2.0*q[1]*x*y + 2.0*q[2]*x*z + 2.0*q[3]*x
               + q[4]*y*y + 2.0*q[5]*y*z + 2.0*q[6]*y
               + q[7]*z*z + 2.0*q[8]*z + q[9];
    return val > 0.0 ? val : 0.0;
}

double evaluate_edge_collapse(const ErrorForm& qa, const ErrorForm& qb,
                              const Vec3d& va, const Vec3d& vb, Vec3d& out_pos) {
    double q[10];
    for (int i = 0; i < 10; ++i) q[i] = qa.q[i] + qb.q[i];

    // Solve 3x3 symmetric linear system A x = -b
    double a00 = q[0], a01 = q[1], a02 = q[2];
    double a11 = q[4], a12 = q[5], a22 = q[7];
    double det = a00 * (a11 * a22 - a12 * a12)
               - a01 * (a01 * a22 - a12 * a02)
               + a02 * (a01 * a12 - a11 * a02);
    if (std::fabs(det) > 1e-10) {
        double b0 = -q[3], b1 = -q[6], b2 = -q[8];
        double c00 = a11 * a22 - a12 * a12;
        double c01 = a02 * a12 - a01 * a22;
        double c02 = a01 * a12 - a02 * a11;
        double c11 = a00 * a22 - a02 * a02;
        double c12 = a01 * a02 - a00 * a12;
        double c22 = a00 * a11 - a01 * a01;
        Vec3d opt{
            (c00 * b0 + c01 * b1 + c02 * b2) / det,
            (c01 * b0 + c11 * b1 + c12 * b2) / det,
            (c02 * b0 + c12 * b1 + c22 * b2) / det
        };
        // Reject wildly distant solutions from near-singular planes
        double mx = 0.5 * (va.x + vb.x), my = 0.5 * (va.y + vb.y), mz = 0.5 * (va.z + vb.z);
        double elen2 = (va.x - vb.x)*(va.x - vb.x) + (va.y - vb.y)*(va.y - vb.y) + (va.z - vb.z)*(va.z - vb.z);
        double d2 = (opt.x - mx)*(opt.x - mx) + (opt.y - my)*(opt.y - my) + (opt.z - mz)*(opt.z - mz);
        if (d2 <= 4.0 * elen2 + 1e-6) {
            out_pos = opt;
            return eval_form(q, opt);
        }
    }
    // Fallback: best of va, vb, midpoint
    Vec3d mid{0.5 * (va.x + vb.x), 0.5 * (va.y + vb.y), 0.5 * (va.z + vb.z)};
    double ea = eval_form(q, va), eb = eval_form(q, vb), em = eval_form(q, mid);
    if (em <= ea && em <= eb) { out_pos = mid; return em; }
    if (ea <= eb) { out_pos = va; return ea; }
    out_pos = vb;
    return eb;
}
"""
    gold_simp = """#include "mesh.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <unordered_set>

static inline Vec3d sub(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3d cross(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double dot(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

struct EdgeCand {
    double cost;
    int u, v;
    int ver_u, ver_v;
    Vec3d pos;
    bool operator>(const EdgeCand& o) const { return cost > o.cost; }
};

SurfaceMesh decimate_mesh(const SurfaceMesh& mesh, int target_faces) {
    int nv = (int)mesh.verts.size();
    int nf = (int)mesh.faces.size();
    std::vector<Vec3d> verts = mesh.verts;
    std::vector<std::array<int, 3>> faces = mesh.faces;
    std::vector<bool> dead_v(nv, false);
    std::vector<bool> dead_f(nf, false);
    std::vector<int> ver(nv, 0);
    std::vector<std::vector<int>> vfaces(nv);
    std::vector<ErrorForm> Q(nv);

    // Accumulate face plane error forms onto incident vertices
    for (int fi = 0; fi < nf; ++fi) {
        const auto& tri = faces[fi];
        Vec3d n = cross(sub(verts[tri[1]], verts[tri[0]]), sub(verts[tri[2]], verts[tri[0]]));
        double len = std::sqrt(dot(n, n));
        if (len < 1e-15) continue;
        double a = n.x / len, b = n.y / len, c = n.z / len;
        double d = -(a * verts[tri[0]].x + b * verts[tri[0]].y + c * verts[tri[0]].z);
        double fq[10] = {a*a, a*b, a*c, a*d, b*b, b*c, b*d, c*c, c*d, d*d};
        for (int k = 0; k < 3; ++k) {
            vfaces[tri[k]].push_back(fi);
            for (int j = 0; j < 10; ++j) Q[tri[k]].q[j] += fq[j];
        }
    }

    auto collect_nbrs = [&](int u, std::vector<int>& nbrs) {
        nbrs.clear();
        for (int fi : vfaces[u]) {
            if (!dead_f[fi]) {
                const auto& tri = faces[fi];
                for (int k = 0; k < 3; ++k) if (tri[k] != u) nbrs.push_back(tri[k]);
            }
        }
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    };

    std::priority_queue<EdgeCand, std::vector<EdgeCand>, std::greater<EdgeCand>> pq;
    auto push_edge = [&](int u, int v) {
        if (u == v || dead_v[u] || dead_v[v]) return;
        if (u > v) std::swap(u, v);
        Vec3d pos;
        double cost = evaluate_edge_collapse(Q[u], Q[v], verts[u], verts[v], pos);
        pq.push({cost, u, v, ver[u], ver[v], pos});
    };

    std::unordered_set<uint64_t> seen;
    seen.reserve(nf * 3);
    for (int fi = 0; fi < nf; ++fi) {
        const auto& tri = faces[fi];
        for (int e = 0; e < 3; ++e) {
            int u = tri[e], v = tri[(e + 1) % 3];
            if (u > v) std::swap(u, v);
            uint64_t key = ((uint64_t)u << 32) | (uint64_t)v;
            if (seen.insert(key).second) push_edge(u, v);
        }
    }

    int alive_f = nf;
    std::vector<int> nu, nv_list, common;
    while (alive_f > target_faces && !pq.empty()) {
        EdgeCand ec = pq.top();
        pq.pop();
        int u = ec.u, v = ec.v;
        if (dead_v[u] || dead_v[v] || ver[u] != ec.ver_u || ver[v] != ec.ver_v) continue;

        // Topological 2-manifold link guard: closed-manifold interior edge must share exactly 2 common neighbors!
        collect_nbrs(u, nu);
        collect_nbrs(v, nv_list);
        common.clear();
        std::set_intersection(nu.begin(), nu.end(), nv_list.begin(), nv_list.end(), std::back_inserter(common));
        if (common.size() != 2) continue;

        // Check that common neighbors do not form an existing triangle with an opposing degenerate fold
        // and verify zero face normal flips after moving u,v -> ec.pos
        bool flips = false;
        auto check_ring = [&](int w, int other) {
            for (int fi : vfaces[w]) {
                if (dead_f[fi]) { continue; }
                auto f = faces[fi];
                if (f[0] == other || f[1] == other || f[2] == other) continue;
                Vec3d p0 = verts[f[0]], p1 = verts[f[1]], p2 = verts[f[2]];
                Vec3d n_old = cross(sub(p1, p0), sub(p2, p0));
                Vec3d q0 = (f[0] == w) ? ec.pos : p0;
                Vec3d q1 = (f[1] == w) ? ec.pos : p1;
                Vec3d q2 = (f[2] == w) ? ec.pos : p2;
                Vec3d n_new = cross(sub(q1, q0), sub(q2, q0));
                double n_new_len2 = dot(n_new, n_new);
                if (n_new_len2 < 1e-22 || dot(n_old, n_new) <= 0.1 * std::sqrt(dot(n_old, n_old) * n_new_len2)) {
                    flips = true;
                    return;
                }
            }
        };
        check_ring(u, v);
        if (!flips) check_ring(v, u);
        if (flips) continue;

        // Execute collapse v -> u
        verts[u] = ec.pos;
        for (int j = 0; j < 10; ++j) Q[u].q[j] += Q[v].q[j];
        dead_v[v] = true;
        ver[u]++;

        std::vector<int> merged_faces;
        merged_faces.reserve(vfaces[u].size() + vfaces[v].size());
        for (int fi : vfaces[u]) {
            if (!dead_f[fi]) {
                auto f = faces[fi];
                if (f[0] == v || f[1] == v || f[2] == v) {
                    dead_f[fi] = true;
                    alive_f--;
                } else {
                    merged_faces.push_back(fi);
                }
            }
        }
        for (int fi : vfaces[v]) {
            if (!dead_f[fi]) {
                auto& f = faces[fi];
                if (f[0] == u || f[1] == u || f[2] == u) {
                    dead_f[fi] = true;
                    alive_f--;
                } else {
                    for (int k = 0; k < 3; ++k) if (f[k] == v) f[k] = u;
                    merged_faces.push_back(fi);
                }
            }
        }
        vfaces[u] = std::move(merged_faces);
        vfaces[v].clear();

        collect_nbrs(u, nu);
        for (int nb : nu) push_edge(u, nb);
    }

    SurfaceMesh out;
    std::vector<int> remap(nv, -1);
    for (int fi = 0; fi < nf; ++fi) {
        if (dead_f[fi]) continue;
        auto f = faces[fi];
        for (int k = 0; k < 3; ++k) {
            if (remap[f[k]] < 0) {
                remap[f[k]] = (int)out.verts.size();
                out.verts.push_back(verts[f[k]]);
            }
            f[k] = remap[f[k]];
        }
        out.faces.push_back(f);
    }
    return out;
}
"""
    locked_driver = """#include "mesh.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

static int parse_int(const std::string& s, const char* key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

// Build closed 2-manifold torus (Euler V - E + F = 0, every edge shared by exactly 2 faces)
static SurfaceMesh build_torus(int nu, int nv, double R, double r) {
    SurfaceMesh m;
    m.verts.reserve(nu * nv);
    for (int i = 0; i < nu; ++i) {
        double u = 6.28318530717958647692 * i / nu;
        for (int j = 0; j < nv; ++j) {
            double v = 6.28318530717958647692 * j / nv;
            double rr = R + r * std::cos(v);
            m.verts.push_back({rr * std::cos(u), rr * std::sin(u), r * std::sin(v)});
        }
    }
    for (int i = 0; i < nu; ++i) {
        int i1 = (i + 1) % nu;
        for (int j = 0; j < nv; ++j) {
            int j1 = (j + 1) % nv;
            int a = i * nv + j, b = i1 * nv + j, c = i1 * nv + j1, d = i * nv + j1;
            m.faces.push_back({a, b, c});
            m.faces.push_back({a, c, d});
        }
    }
    return m;
}

static double naive_baseline_time(const SurfaceMesh& mesh, int target_faces) {
    auto t0 = std::chrono::steady_clock::now();
    auto cur = mesh;
    std::vector<bool> dead(cur.faces.size(), false);
    int alive = (int)cur.faces.size();
    while (alive > target_faces) {
        double best = 1e30;
        int bu = -1, bv = -1;
        for (size_t fi = 0; fi < cur.faces.size(); ++fi) {
            if (dead[fi]) continue;
            auto f = cur.faces[fi];
            for (int e = 0; e < 3; ++e) {
                int u = f[e], v = f[(e + 1) % 3];
                double dx = cur.verts[u].x - cur.verts[v].x;
                double dy = cur.verts[u].y - cur.verts[v].y;
                double dz = cur.verts[u].z - cur.verts[v].z;
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best) { best = d2; bu = u; bv = v; }
            }
        }
        if (bu < 0) break;
        for (size_t fi = 0; fi < cur.faces.size(); ++fi) {
            if (dead[fi]) continue;
            auto& f = cur.faces[fi];
            bool hu = (f[0] == bu || f[1] == bu || f[2] == bu);
            bool hv = (f[0] == bv || f[1] == bv || f[2] == bv);
            if (hu && hv) { dead[fi] = true; alive--; }
            else for (int k = 0; k < 3; ++k) if (f[k] == bv) f[k] = bu;
        }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int nu = parse_int(inp, "nu", 32);
    int nv = parse_int(inp, "nv", 24);
    double R = 2.5, r = 0.85;
    SurfaceMesh mesh = build_torus(nu, nv, R, r);
    int target_faces = (int)(mesh.faces.size() * 0.35);

    double base_s = naive_baseline_time(mesh, target_faces);
    auto t0 = std::chrono::steady_clock::now();
    SurfaceMesh out = decimate_mesh(mesh, target_faces);
    double cand_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (cand_s < 1e-6) cand_s = 1e-6;
    double speedup = base_s / cand_s;

    // Verify 2-manifold topology (every undirected edge shared by exactly 2 faces, Euler V - E + F = 0 for torus)
    std::map<std::pair<int, int>, int> edge_cnt;
    int bad_faces = 0;
    for (const auto& f : out.faces) {
        if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0]) { bad_faces++; continue; }
        for (int e = 0; e < 3; ++e) {
            int u = f[e], v = f[(e + 1) % 3];
            if (u > v) std::swap(u, v);
            edge_cnt[{u, v}]++;
        }
    }
    int non_manifold_edges = 0;
    for (const auto& kv : edge_cnt) if (kv.second != 2) non_manifold_edges++;
    int euler = (int)out.verts.size() - (int)edge_cnt.size() + (int)out.faces.size();

    // Measure exact distance of every output vertex to analytic torus surface
    double max_surf_err = 0.0, rms_err = 0.0;
    for (const auto& v : out.verts) {
        double rho = std::hypot(v.x, v.y);
        double dist_to_tube = std::hypot(rho - R, v.z);
        double se = std::fabs(dist_to_tube - r);
        if (se > max_surf_err) max_surf_err = se;
        rms_err += se * se;
    }
    rms_err = std::sqrt(rms_err / std::max(1, (int)out.verts.size()));

    bool face_budget_ok = ((int)out.faces.size() <= target_faces + 8 && (int)out.faces.size() >= target_faces / 2);
    bool topo_ok = (bad_faces == 0 && non_manifold_edges == 0 && euler == 0 && face_budget_ok);
    double err = topo_ok ? max_surf_err : (1.0 + 0.01 * non_manifold_edges);
    bool ok = topo_ok && max_surf_err <= 0.04 && rms_err <= 0.015;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"rms_err\\":%.6e,\\"non_manifold\\":%d,\\"euler\\":%d,\\"out_faces\\":%zu,\\"speedup\\":%.3f,\\"residual_curve\\":[%.6e,%.6e]}\\n",
                ok ? "true" : "false", err, rms_err, non_manifold_edges, euler, out.faces.size(), speedup,
                err * 4.0 + 1e-9, err + 1e-9);
    return 0;
}
"""
    return {
        "slug": "pmp-library/pmp-library",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "3f_manifold_decimation_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.04,
        "min_speedup": 4.0,
        "starter": {"mesh.hpp": header, "error_metric.cpp": starter_err, "simplify.cpp": starter_simp},
        "gold": {"mesh.hpp": header, "error_metric.cpp": gold_err, "simplify.cpp": gold_simp},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("simplify.cpp", ["error_metric.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["error_metric.cpp", "simplify.cpp"]),
        "public_cases": [num_case([], {"nu": 32, "nv": 24})],
        "private_cases": [
            num_case([], {"nu": 36, "nv": 26}),
            num_case([], {"nu": 40, "nv": 28}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ manifold-preserving surface mesh decimation engine accompanied by upstream `pmp-library/pmp-library` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `mesh.hpp`: `Vec3d`, `SurfaceMesh`, `ErrorForm` (symmetric 4x4 plane-distance form), `evaluate_edge_collapse(...)`, and `decimate_mesh(...)`.\n"
            "- `error_metric.cpp`: `evaluate_edge_collapse(qa, qb, va, vb, out_pos)` solves for the optimal edge-collapse vertex position minimizing combined surface error.\n"
            "- `simplify.cpp`: `decimate_mesh(mesh, target_faces)` iteratively simplifies a closed 2-manifold surface down to `target_faces`.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs an `O(E^2)` shortest-edge scan without manifold guards, producing non-manifold edges, wrong Euler characteristic, and slow runtimes.\n"
            "- Accuracy & Topology SLA: **0 non-manifold edges**, preserved genus-1 Euler characteristic `V - E + F = 0`, max vertex-to-surface error `<= 0.04`, and RMS error `<= 0.015`.\n"
            "- Performance SLA: `>= 4.0x` speedup over the `O(E^2)` baseline."
        ),
        "think_design": "I will implement symmetric 4x4 plane-distance minimization with singular-system fallback in `error_metric.cpp` and a priority-queue edge-collapse loop guarded by topological neighborhood checks and normal-flip rejection in `simplify.cpp`.",
        "summary": "Implemented optimal plane-error collapse positioning in `error_metric.cpp` and heap-driven manifold-safe decimation in `simplify.cpp`, preserving exact 2-manifold topology with `< 0.04` surface error and `> 4x` speedup.",
    }


def mine_track3(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_3a_c_robust,
        _spec_3b_rust_spade,
        _spec_3c_cpp_parry,
        _spec_3d_go_libccd,
        _spec_3e_py_delaunay,
        _spec_3f_cpp_pmp,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, start=1):
        rec = build_numerical_record(
            sp=fn(),
            track_name=TRACK3_NAME,
            track_tag="t3",
            idx=idx,
            total_in_track=len(builders),
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    return records
