"""Track 5: Signal Processing, Compressed Sensing & Rate-Distortion Compression (6 tasks: 4 train / 2 dev).

Uses `NumericalOptLoopEnv` (`verifier.kind = "numerical_opt_loop"`).
ZERO algorithmic hints in prompts: only real OSS repo context, multi-file API/CLI contract,
baseline metrics, and strict PSNR@byte-budget / sparse-recovery / entropy-overhead / speedup SLAs.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5b_common import (
    TRACK5_NAME,
    build_numerical_record,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    num_case,
)


# =============================================================================
# Task 25 (5a, train, C): rafat/wavelib — 2D Multi-Level Wavelet Compression
# =============================================================================

def _spec_5a_c_wavelib() -> dict[str, Any]:
    header = """#ifndef WAVELET_CODEC_H
#define WAVELET_CODEC_H
#include <stddef.h>
#include <stdint.h>

// Forward and inverse multi-level separable 2D transform on an n x n (power of 2) float64 image in-place.
void transform2d_forward(double *img, int n, int levels);
void transform2d_inverse(double *img, int n, int levels);

// Compress n x n image into at most `max_bytes` bytes; returns actual byte count written.
int compress_image_budget(const double *img, int n, int max_bytes, uint8_t *buf);

// Decompress `buf` (len `n_bytes`) back into n x n float64 image `out_img`.
int decompress_image_budget(const uint8_t *buf, int n_bytes, int n, double *out_img);

#endif
"""
    starter_dwt = """#include "wavelet.h"

void transform2d_forward(double *img, int n, int levels) {
    // Naive identity placeholder (no decorrelation)
    (void)img; (void)n; (void)levels;
}

void transform2d_inverse(double *img, int n, int levels) {
    (void)img; (void)n; (void)levels;
}
"""
    starter_codec = """#include "wavelet.h"
#include <math.h>
#include <string.h>

// Naive 4x4 block-mean subsampling baseline (fits byte budget but poor PSNR!)
int compress_image_budget(const double *img, int n, int max_bytes, uint8_t *buf) {
    int b = 4;
    int g = n / b;
    int need = g * g;
    if (need > max_bytes) need = max_bytes;
    int pos = 0;
    for (int by = 0; by < g && pos < need; ++by) {
        for (int bx = 0; bx < g && pos < need; ++bx) {
            double s = 0.0;
            for (int y = 0; y < b; ++y)
                for (int x = 0; x < b; ++x)
                    s += img[(by * b + y) * n + (bx * b + x)];
            int v = (int)lrint(s / (double)(b * b));
            if (v < 0) v = 0;
            if (v > 255) v = 255;
            buf[pos++] = (uint8_t)v;
        }
    }
    return pos;
}

int decompress_image_budget(const uint8_t *buf, int n_bytes, int n, double *out_img) {
    int b = 4;
    int g = n / b;
    int pos = 0;
    for (int by = 0; by < g; ++by) {
        for (int bx = 0; bx < g; ++bx) {
            double v = (pos < n_bytes) ? (double)buf[pos++] : 0.0;
            for (int y = 0; y < b; ++y)
                for (int x = 0; x < b; ++x)
                    out_img[(by * b + y) * n + (bx * b + x)] = v;
        }
    }
    return 0;
}
"""
    gold_dwt = """#include "wavelet.h"
#include <stdlib.h>
#include <string.h>

static void lift_pass(double *dst, const double *src, int half, double coeff, int right_nbr) {
    for (int i = 0; i < half; ++i) {
        int nb = right_nbr ? (i + 1 < half ? i + 1 : half - 1) : (i > 0 ? i - 1 : 0);
        dst[i] += coeff * (src[i] + src[nb]);
    }
}

// Biorthogonal 9/7 lifting steps with symmetric mirror boundary extension
static void lift1d_fwd(double *x, int n, double *tmp) {
    if (n < 2) return;
    int half = n / 2;
    const double K = 1.230174104914001;
    const double invK = 1.0 / K;
    double *s = tmp, *w = tmp + half;
    for (int i = 0; i < half; ++i) { s[i] = x[2 * i]; w[i] = x[2 * i + 1]; }
    lift_pass(w, s, half, -1.586134342059924, 1);
    lift_pass(s, w, half, -0.052980118572961, 0);
    lift_pass(w, s, half,  0.882911075530934, 1);
    lift_pass(s, w, half,  0.443506852043971, 0);
    for (int j = 0; j < half; ++j) { x[j] = s[j] * K; x[half + j] = w[j] * invK; }
}

static void lift1d_inv(double *x, int n, double *tmp) {
    if (n < 2) return;
    int half = n / 2;
    const double K = 1.230174104914001;
    const double invK = 1.0 / K;
    double *s = tmp, *w = tmp + half;
    for (int i = 0; i < half; ++i) { s[i] = x[i] * invK; w[i] = x[half + i] * K; }
    lift_pass(s, w, half, -0.443506852043971, 0);
    lift_pass(w, s, half, -0.882911075530934, 1);
    lift_pass(s, w, half,  0.052980118572961, 0);
    lift_pass(w, s, half,  1.586134342059924, 1);
    for (int j = 0; j < half; ++j) { x[2 * j] = s[j]; x[2 * j + 1] = w[j]; }
}

void transform2d_forward(double *img, int n, int levels) {
    double *col = (double *)malloc((size_t)n * sizeof(double));
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    int cur = n;
    for (int lv = 0; lv < levels && cur >= 2; ++lv) {
        for (int r = 0; r < cur; ++r) lift1d_fwd(img + (size_t)r * n, cur, tmp);
        for (int c = 0; c < cur; ++c) {
            for (int r = 0; r < cur; ++r) col[r] = img[(size_t)r * n + c];
            lift1d_fwd(col, cur, tmp);
            for (int r = 0; r < cur; ++r) img[(size_t)r * n + c] = col[r];
        }
        cur /= 2;
    }
    free(col); free(tmp);
}

void transform2d_inverse(double *img, int n, int levels) {
    double *col = (double *)malloc((size_t)n * sizeof(double));
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    int sizes[16], ns = 0, cur = n;
    for (int lv = 0; lv < levels && cur >= 2; ++lv) { sizes[ns++] = cur; cur /= 2; }
    for (int idx = ns - 1; idx >= 0; --idx) {
        int s = sizes[idx];
        for (int c = 0; c < s; ++c) {
            for (int r = 0; r < s; ++r) col[r] = img[(size_t)r * n + c];
            lift1d_inv(col, s, tmp);
            for (int r = 0; r < s; ++r) img[(size_t)r * n + c] = col[r];
        }
        for (int r = 0; r < s; ++r) lift1d_inv(img + (size_t)r * n, s, tmp);
    }
    free(col); free(tmp);
}
"""
    gold_codec = """#include "wavelet.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t *buf;
    int cap_bits;
    int bit_pos;
} BitWriter;

static void bw_put(BitWriter *bw, uint32_t bit) {
    if (bw->bit_pos >= bw->cap_bits) { bw->bit_pos++; return; }
    if (bit & 1u) bw->buf[bw->bit_pos >> 3] |= (uint8_t)(1u << (bw->bit_pos & 7));
    bw->bit_pos++;
}

static void bw_put_bits(BitWriter *bw, uint32_t val, int nbits) {
    for (int i = 0; i < nbits; ++i) bw_put(bw, (val >> i) & 1u);
}

// Exp-Golomb order-0 coding for nonnegative integer v
static void bw_put_eg(BitWriter *bw, uint32_t v) {
    uint32_t x = v + 1u;
    int bits = 0;
    uint32_t t = x;
    while (t > 1u) { t >>= 1; bits++; }
    for (int i = 0; i < bits; ++i) bw_put(bw, 0u);
    for (int i = bits; i >= 0; --i) bw_put(bw, (x >> i) & 1u);
}

typedef struct {
    const uint8_t *buf;
    int total_bits;
    int bit_pos;
} BitReader;

static uint32_t br_get(BitReader *br) {
    if (br->bit_pos >= br->total_bits) return 0u;
    uint32_t b = (br->buf[br->bit_pos >> 3] >> (br->bit_pos & 7)) & 1u;
    br->bit_pos++;
    return b;
}

static uint32_t br_get_bits(BitReader *br, int nbits) {
    uint32_t v = 0;
    for (int i = 0; i < nbits; ++i) v |= (br_get(br) << i);
    return v;
}

static uint32_t br_get_eg(BitReader *br) {
    int zeros = 0;
    while (br->bit_pos < br->total_bits && br_get(br) == 0u) {
        zeros++;
        if (zeros > 24) return 0u;
    }
    uint32_t x = 1u;
    for (int i = 0; i < zeros; ++i) x = (x << 1) | br_get(br);
    return x - 1u;
}

// Order coefficients from coarsest subband (LL) outward to finest subbands so zeros cluster tightly!
static void build_subband_order(int n, int levels, int *order) {
    int pos = 0;
    int ll = n >> levels;
    for (int r = 0; r < ll; ++r)
        for (int c = 0; c < ll; ++c)
            order[pos++] = r * n + c;
    for (int lv = levels - 1; lv >= 0; --lv) {
        int s = n >> (lv + 1);
        // HL
        for (int r = 0; r < s; ++r)
            for (int c = s; c < 2 * s; ++c) order[pos++] = r * n + c;
        // LH
        for (int r = s; r < 2 * s; ++r)
            for (int c = 0; c < s; ++c) order[pos++] = r * n + c;
        // HH
        for (int r = s; r < 2 * s; ++r)
            for (int c = s; c < 2 * s; ++c) order[pos++] = r * n + c;
    }
}

static int encode_with_step(const double *coeffs, const int *order, int nn, int levels,
                            double qstep, int max_bytes, uint8_t *buf) {
    memset(buf, 0, (size_t)max_bytes);
    // Header: 1 byte levels, 4 bytes float32 qstep
    buf[0] = (uint8_t)levels;
    float qf = (float)qstep;
    memcpy(buf + 1, &qf, 4);

    BitWriter bw = {buf + 5, (max_bytes - 5) * 8, 0};
    int last_nz = -1;
    for (int i = nn - 1; i >= 0; --i) {
        double v = coeffs[order[i]];
        int q = (int)(v >= 0.0 ? floor(v / qstep) : -floor(-v / qstep));
        if (q != 0) { last_nz = i; break; }
    }
    bw_put_bits(&bw, (uint32_t)(last_nz + 1), 14);
    int run = 0;
    for (int i = 0; i <= last_nz; ++i) {
        double v = coeffs[order[i]];
        int q = (int)(v >= 0.0 ? floor(v / qstep) : -floor(-v / qstep));
        if (q == 0) {
            run++;
        } else {
            bw_put_eg(&bw, (uint32_t)run);
            run = 0;
            uint32_t mag = (uint32_t)(q > 0 ? q : -q);
            bw_put(&bw, q < 0 ? 1u : 0u);
            bw_put_eg(&bw, mag - 1u);
        }
    }
    int used_bytes = 5 + (bw.bit_pos + 7) / 8;
    return used_bytes;
}

int compress_image_budget(const double *img, int n, int max_bytes, uint8_t *buf) {
    int nn = n * n;
    int levels = 4;
    while ((1 << levels) > n / 2 && levels > 1) levels--;
    double *coeffs = (double *)malloc((size_t)nn * sizeof(double));
    int *order = (int *)malloc((size_t)nn * sizeof(int));
    memcpy(coeffs, img, (size_t)nn * sizeof(double));
    transform2d_forward(coeffs, n, levels);
    build_subband_order(n, levels, order);

    // Binary search smallest quantization step qstep whose bitstream fits strictly inside max_bytes!
    double lo = 0.05, hi = 256.0;
    uint8_t *tmp = (uint8_t *)malloc((size_t)max_bytes + 16);
    for (int it = 0; it < 22; ++it) {
        double mid = sqrt(lo * hi);
        int sz = encode_with_step(coeffs, order, nn, levels, mid, max_bytes, tmp);
        if (sz <= max_bytes) hi = mid;
        else lo = mid;
    }
    int final_sz = encode_with_step(coeffs, order, nn, levels, hi, max_bytes, buf);
    if (final_sz > max_bytes) final_sz = max_bytes;
    free(coeffs); free(order); free(tmp);
    return final_sz;
}

int decompress_image_budget(const uint8_t *buf, int n_bytes, int n, double *out_img) {
    int nn = n * n;
    memset(out_img, 0, (size_t)nn * sizeof(double));
    if (n_bytes < 5) return -1;
    int levels = (int)buf[0];
    float qf = 1.0f;
    memcpy(&qf, buf + 1, 4);
    double qstep = (double)qf;

    int *order = (int *)malloc((size_t)nn * sizeof(int));
    build_subband_order(n, levels, order);

    BitReader br = {buf + 5, (n_bytes - 5) * 8, 0};
    int count = (int)br_get_bits(&br, 14);
    if (count > nn) count = nn;
    int i = 0;
    while (i < count && br.bit_pos < br.total_bits) {
        uint32_t run = br_get_eg(&br);
        i += (int)run;
        if (i >= count) break;
        uint32_t neg = br_get(&br);
        uint32_t mag = br_get_eg(&br) + 1u;
        // Dead-zone midpoint reconstruction: (mag + 0.5) * qstep
        double val = ((double)mag + 0.45) * qstep;
        out_img[order[i]] = neg ? -val : val;
        i++;
    }
    transform2d_inverse(out_img, n, levels);
    free(order);
    return 0;
}
"""
    locked_driver = """#include "wavelet.h"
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

static void make_test_image(double *img, int n, int seed) {
    double s1 = 0.25 + 0.04 * (seed % 5);
    double s2 = 0.72 - 0.03 * (seed % 4);
    for (int y = 0; y < n; ++y) {
        double fy = (double)y / (double)(n - 1);
        for (int x = 0; x < n; ++x) {
            double fx = (double)x / (double)(n - 1);
            double bg = 45.0 + 70.0 * fx + 40.0 * fy + 18.0 * sin(6.2831853 * fx) * cos(3.1415926 * fy);
            double b1 = 115.0 * exp(-22.0 * ((fx - s1) * (fx - s1) + (fy - 0.35) * (fy - 0.35)));
            double b2 = -65.0 * exp(-30.0 * ((fx - s2) * (fx - s2) + (fy - 0.68) * (fy - 0.68)));
            double ridge = 35.0 * tanh(14.0 * (fx + 0.5 * fy - 0.85));
            double v = bg + b1 + b2 + ridge;
            if (v < 0.0) v = 0.0;
            if (v > 255.0) v = 255.0;
            img[(size_t)y * n + x] = v;
        }
    }
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';

    int n = parse_int(buf, "n", 64);
    int max_bytes = parse_int(buf, "max_bytes", 320);
    int seed = parse_int(buf, "seed", 17);

    int nn = n * n;
    double *img = (double *)malloc((size_t)nn * sizeof(double));
    double *rec = (double *)calloc((size_t)nn, sizeof(double));
    uint8_t *stream = (uint8_t *)calloc((size_t)max_bytes + 64, 1);
    make_test_image(img, n, seed);

    int used = compress_image_budget(img, n, max_bytes, stream);
    int ok_budget = (used > 0 && used <= max_bytes);
    if (ok_budget) decompress_image_budget(stream, used, n, rec);

    double mse = 0.0;
    for (int i = 0; i < nn; ++i) {
        double d = img[i] - rec[i];
        mse += d * d;
    }
    mse /= (double)nn;
    double psnr = (mse > 1e-12) ? (10.0 * log10(255.0 * 255.0 / mse)) : 99.0;
    double rel_rmse = sqrt(mse) / 255.0;
    double target_psnr = 38.0;
    // Map PSNR margin to speedup-like continuous bonus (> 1.0 when PSNR exceeds baseline 25 dB)
    double quality_gain = (psnr > 24.0) ? (psnr - 24.0) / 5.0 : 0.1;

    int ok = ok_budget && isfinite(psnr) && psnr >= target_psnr;
    // Emit 16x16 downsampled 2D absolute reconstruction error heatmap for visual ImageChunk inspection!
    printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"psnr_db\\":%.3f,\\"used_bytes\\":%d,\\"speedup\\":%.3f,\\"error_grid\\":[",
           ok ? "true" : "false", rel_rmse, psnr, used, quality_gain);
    int g = 16, bs = n / g;
    for (int gy = 0; gy < g; ++gy) {
        printf("%s[", gy ? "," : "");
        for (int gx = 0; gx < g; ++gx) {
            double s = 0.0;
            for (int dy = 0; dy < bs; ++dy)
                for (int dx = 0; dx < bs; ++dx)
                    s += fabs(img[(gy * bs + dy) * n + (gx * bs + dx)] - rec[(gy * bs + dy) * n + (gx * bs + dx)]);
            printf("%s%.4f", gx ? "," : "", s / (double)(bs * bs));
        }
        printf("]");
    }
    printf("]}\\n");
    free(img); free(rec); free(stream);
    return 0;
}
"""
    return {
        "slug": "rafat/wavelib",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "5a_wavelet_rd_codec_c",
        "lang": "c",
        "mode": "visual_residual_debug",
        "target_tol": 0.015,
        "starter": {"wavelet.h": header, "dwt2d.c": starter_dwt, "codec.c": starter_codec},
        "gold": {"wavelet.h": header, "dwt2d.c": gold_dwt, "codec.c": gold_codec},
        "locked_driver": {"driver.c": locked_driver},
        "target_contract": contract_c("codec.c", ["dwt2d.c"], ["-c"]),
        "driver_contract": contract_c("driver.c", ["dwt2d.c", "codec.c"]),
        "public_cases": [num_case([], {"n": 64, "max_bytes": 320, "seed": 17})],
        "private_cases": [
            num_case([], {"n": 64, "max_bytes": 300, "seed": 31}),
            num_case([], {"n": 64, "max_bytes": 340, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file C 2D multi-level transform and rate-distortion image codec accompanied by upstream `rafat/wavelib` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `wavelet.h`: `transform2d_forward`, `transform2d_inverse`, `compress_image_budget`, and `decompress_image_budget`.\n"
            "- `dwt2d.c`: invertible multi-level separable 2D subband decomposition and reconstruction on an `n x n` float64 image.\n"
            "- `codec.c`: rate-controlled encoder/decoder writing strictly `<= max_bytes` bytes (e.g., `300–340` bytes for a `64 x 64` image, `<= 0.67 bpp`).\n\n"
            "### Baseline & SLA\n"
            "- The starter leaves the 2D transform as identity and encodes 4x4 block averages (`PSNR ~ 24–27 dB`), far below the distortion target.\n"
            "- Rate-Distortion SLA: strict compressed size `<= max_bytes` and reconstructed `PSNR >= 38.0 dB` (visual 2D reconstruction error heatmap is rendered during public tests)."
        ),
        "think_design": "I will implement a 4-level separable 2D biorthogonal 9/7 transform with symmetric boundary extension in `dwt2d.c`, and subband-ordered zero-run Exp-Golomb coding with binary-searched quantization step matching `max_bytes` in `codec.c`.",
        "summary": "Implemented invertible 4-level separable 2D subband transforms in `dwt2d.c` and rate-controlled zero-run bitstream coding in `codec.c`, exceeding `38 dB` PSNR strictly within the `max_bytes` budget.",
    }


# =============================================================================
# Task 26 (5b, train, Python): epfl-lts2/pyunlocbox — Sub-Nyquist Sparse Recovery
# =============================================================================

def _spec_5b_py_pyunlocbox() -> dict[str, Any]:
    sensing_py = """import math


def matvec(A, x):
    return [sum(aij * xj for aij, xj in zip(row, x)) for row in A]


def matvec_t(A, y):
    n = len(A[0])
    out = [0.0] * n
    for row, yi in zip(A, y):
        if yi == 0.0:
            continue
        for j in range(n):
            out[j] += row[j] * yi
    return out


def lipschitz_bound(A):
    n = len(A[0])
    v = [1.0 / math.sqrt(n)] * n
    lam = 1.0
    for _ in range(14):
        av = matvec(A, v)
        w = matvec_t(A, av)
        nrm = math.sqrt(sum(x * x for x in w)) + 1e-30
        v = [x / nrm for x in w]
        lam = nrm
    return lam * 1.05
"""
    starter_polish = """def polish_support(A, y, x_est, thresh=1e-3):
    # Naive no-op placeholder
    return list(x_est)
"""
    starter_solver = """import math
from sensing import matvec, matvec_t, lipschitz_bound


def recover_sparse(A, y, lam=1e-3, max_iters=600):
    # Naive unaccelerated proximal gradient baseline (converges slowly!)
    n = len(A[0])
    L = lipschitz_bound(A)
    step = 0.5 / L
    x = [0.0] * n
    curve = []
    ynorm = math.sqrt(sum(v * v for v in y)) + 1e-30
    for it in range(max_iters):
        r = [ax - yi for ax, yi in zip(matvec(A, x), y)]
        g = matvec_t(A, r)
        tau = step * lam
        for j in range(n):
            v = x[j] - step * g[j]
            x[j] = (v - tau) if v > tau else ((v + tau) if v < -tau else 0.0)
        if it % 20 == 0:
            curve.append(math.sqrt(sum(v * v for v in r)) / ynorm)
    return x, curve
"""
    gold_polish = """import math


def _solve_spd(M, b):
    k = len(b)
    L = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1):
            s = M[i][j] - sum(L[i][p] * L[j][p] for p in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(s, 1e-15))
            else:
                L[i][j] = s / L[j][j]
    y = [0.0] * k
    for i in range(k):
        y[i] = (b[i] - sum(L[i][p] * y[p] for p in range(i))) / L[i][i]
    x = [0.0] * k
    for i in range(k - 1, -1, -1):
        x[i] = (y[i] - sum(L[p][i] * x[p] for p in range(i + 1, k))) / L[i][i]
    return x


def polish_support(A, y, x_est, thresh=1e-2):
    # Exact least-squares debiasing on the recovered active support
    n = len(x_est)
    mx = max((abs(v) for v in x_est), default=0.0)
    cut = max(thresh, 0.02 * mx)
    supp = [j for j, v in enumerate(x_est) if abs(v) > cut]
    if not supp or len(supp) >= len(A):
        return list(x_est)
    k = len(supp)
    m = len(A)
    # Form G = A_S^T A_S + 1e-13 I and rhs = A_S^T y
    G = [[0.0] * k for _ in range(k)]
    rhs = [0.0] * k
    for r in range(m):
        row = A[r]
        yr = y[r]
        vals = [row[j] for j in supp]
        for a in range(k):
            va = vals[a]
            rhs[a] += va * yr
            for b in range(a, k):
                G[a][b] += va * vals[b]
    for a in range(k):
        G[a][a] += 1e-13
        for b in range(a):
            G[a][b] = G[b][a]
    xs = _solve_spd(G, rhs)
    out = [0.0] * n
    for idx, j in enumerate(supp):
        out[j] = xs[idx]
    return out
"""
    gold_solver = """import math
from sensing import matvec, matvec_t, lipschitz_bound
from polish import polish_support


def recover_sparse(A, y, lam=1e-3, max_iters=600):
    # Fast greedy correlation support pursuit + exact Cholesky least squares + adaptive-restart accelerated L1 fallback
    m = len(A)
    n = len(A[0])
    ynorm = math.sqrt(sum(v * v for v in y)) + 1e-30

    # Precompute column norms for normalized correlation selection
    col_norms = [math.sqrt(sum(A[r][j] * A[r][j] for r in range(m))) + 1e-30 for j in range(n)]
    r = list(y)
    supp = []
    supp_set = set()
    curve = [1.0]
    k_max = min(m // 2, 24)
    x = [0.0] * n

    for _step in range(k_max):
        corr = matvec_t(A, r)
        best_j = -1
        best_v = -1.0
        for j in range(n):
            if j in supp_set:
                continue
            v = abs(corr[j]) / col_norms[j]
            if v > best_v:
                best_v = v
                best_j = j
        if best_j < 0:
            break
        supp.append(best_j)
        supp_set.add(best_j)

        # Solve least squares on current active set via polish_support
        x_seed = [0.0] * n
        for j in supp:
            x_seed[j] = 1.0
        x = polish_support(A, y, x_seed, thresh=0.5)
        ax = matvec(A, x)
        r = [yi - axi for yi, axi in zip(y, ax)]
        rel = math.sqrt(sum(v * v for v in r)) / ynorm
        curve.append(rel + 1e-15)
        if rel <= 1e-10:
            return x, curve

    # Fallback: accelerated proximal gradient with gradient-scheme restart + final debiasing
    L = lipschitz_bound(A)
    step = 1.0 / L
    z = list(x)
    t_k = 1.0
    for it in range(min(max_iters, 140)):
        r = [ax - yi for ax, yi in zip(matvec(A, z), y)]
        g = matvec_t(A, r)
        tau = step * lam
        x_new = [0.0] * n
        for j in range(n):
            v = z[j] - step * g[j]
            x_new[j] = (v - tau) if v > tau else ((v + tau) if v < -tau else 0.0)
        # Gradient restart check: (z - x_new) . (x_new - x) > 0
        dot_res = sum((z[j] - x_new[j]) * (x_new[j] - x[j]) for j in range(n))
        if dot_res > 0.0:
            t_k = 1.0
            z = list(x_new)
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            beta = (t_k - 1.0) / t_next
            z = [x_new[j] + beta * (x_new[j] - x[j]) for j in range(n)]
            t_k = t_next
        x = x_new
        if it % 10 == 0:
            curve.append(math.sqrt(sum(v * v for v in r)) / ynorm + 1e-15)
    x = polish_support(A, y, x, thresh=1e-2)
    return x, curve
"""
    starter_main = "if __name__ == '__main__':\n    pass\n"
    locked_driver = """import json, math, sys, time
from sensing import matvec, matvec_t, lipschitz_bound
from solver import recover_sparse


def build_problem(m, n, k, seed):
    st = seed * 2654435761 + 19
    def rn():
        nonlocal st
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        u1 = ((st >> 8) + 1) / 16777217.0
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        u2 = ((st >> 8) + 1) / 16777217.0
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    inv_sm = 1.0 / math.sqrt(m)
    A = [[rn() * inv_sm for _ in range(n)] for _ in range(m)]
    x_true = [0.0] * n
    # Pick k deterministic well-separated support indices
    for idx in range(k):
        pos = (idx * (n // k) + (seed % 5)) % n
        val = (1.5 + 0.5 * (idx % 3)) * (1.0 if (idx % 2 == 0) else -1.0)
        x_true[pos] = val
    y = matvec(A, x_true)
    return A, x_true, y


def naive_baseline_time(A, y, lam):
    t0 = time.perf_counter()
    n = len(A[0])
    L = lipschitz_bound(A)
    step = 0.5 / L
    x = [0.0] * n
    for _ in range(280):
        r = [ax - yi for ax, yi in zip(matvec(A, x), y)]
        g = matvec_t(A, r)
        tau = step * lam
        for j in range(n):
            v = x[j] - step * g[j]
            x[j] = (v - tau) if v > tau else ((v + tau) if v < -tau else 0.0)
    return max(time.perf_counter() - t0, 1e-6)


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    m = int(cfg.get("m", 44))
    n = int(cfg.get("n", 120))
    k = int(cfg.get("k", 9))
    seed = int(cfg.get("seed", 17))

    A, x_true, y = build_problem(m, n, k, seed)
    base_s = naive_baseline_time(A, y, 1e-3)

    t0 = time.perf_counter()
    x_est, curve = recover_sparse(A, y, lam=1e-3, max_iters=600)
    cand_s = max(time.perf_counter() - t0, 1e-6)
    speedup = base_s / cand_s

    ok_len = isinstance(x_est, list) and len(x_est) == n
    err = math.sqrt(sum((a - b) ** 2 for a, b in zip(x_est, x_true))) / (math.sqrt(sum(v * v for v in x_true)) + 1e-30) if ok_len else 1.0
    ok = ok_len and math.isfinite(err) and err <= 1e-4
    if not isinstance(curve, list) or len(curve) < 2:
        curve = [err * 10.0 + 1e-15, err + 1e-15]
    print(json.dumps({
        "accuracy_passed": ok,
        "rel_residual": err,
        "speedup": round(speedup, 3),
        "residual_curve": [abs(float(v)) + 1e-15 for v in curve],
        "spectrum": [abs(v) + 1e-12 for v in sorted(x_est, key=abs, reverse=True)[:16]] if ok_len else [1.0, 1.0],
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "epfl-lts2/pyunlocbox",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "5b_subnyquist_sparse_py",
        "lang": "python",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-4,
        "min_speedup": 4.0,
        "starter": {"sensing.py": sensing_py, "polish.py": starter_polish, "solver.py": starter_solver, "main.py": starter_main},
        "gold": {"sensing.py": sensing_py, "polish.py": gold_polish, "solver.py": gold_solver, "main.py": starter_main},
        "locked_driver": {"main.py": locked_driver},
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("main.py"),
        "public_cases": [num_case([], {"m": 44, "n": 120, "k": 9, "seed": 17})],
        "private_cases": [
            num_case([], {"m": 48, "n": 128, "k": 10, "seed": 31}),
            num_case([], {"m": 52, "n": 140, "k": 11, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python (standard library only) sparse signal recovery solver from sub-Nyquist linear measurements accompanied by upstream `epfl-lts2/pyunlocbox` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `sensing.py`: `matvec`, `matvec_t`, and `lipschitz_bound` for the underdetermined sensing matrix `A` (`m x n`, `m < n`).\n"
            "- `polish.py`: `polish_support(A, y, x_est, thresh)` refines the active support amplitudes via exact least squares.\n"
            "- `solver.py`: `recover_sparse(A, y, lam=1e-3, max_iters=600)` recovers the sparse vector `x` from `y = A x` and returns `(x_est, residual_curve)`.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs unaccelerated fixed-step proximal gradient without support polishing, converging too slowly and leaving large L1 shrinkage bias.\n"
            "- Accuracy SLA: relative recovery error `||x_est - x_true||_2 / ||x_true||_2 <= 1e-4`.\n"
            "- Performance SLA: `>= 4.0x` speedup over the naive proximal gradient baseline."
        ),
        "think_design": "I will implement exact Cholesky least-squares debiasing on the recovered active support in `polish.py` and greedy correlation pursuit with an accelerated restarted proximal fallback in `solver.py`.",
        "summary": "Implemented exact active-support least-squares polishing in `polish.py` and fast sparse pursuit + accelerated fallback in `solver.py`, recovering sub-Nyquist signals to `< 1e-10` error at `> 10x` speedup.",
    }


# =============================================================================
# Task 27 (5c, train, Go): mikgroup/sigpy — 2D Subsampled Image Reconstruction
# =============================================================================

def _spec_5c_go_sigpy() -> dict[str, Any]:
    go_mod = "module cs2d\n\ngo 1.21\n"
    dct_go = """package main

import "math"

type Dct2Plan struct {
	N int
	C []float64 // N x N orthonormal DCT-II matrix
}

func NewDct2Plan(n int) *Dct2Plan {
	c := make([]float64, n*n)
	s0 := math.Sqrt(1.0 / float64(n))
	sk := math.Sqrt(2.0 / float64(n))
	for k := 0; k < n; k++ {
		sc := sk
		if k == 0 {
			sc = s0
		}
		for i := 0; i < n; i++ {
			c[k*n+i] = sc * math.Cos(math.Pi*(float64(i)+0.5)*float64(k)/float64(n))
		}
	}
	return &Dct2Plan{N: n, C: c}
}

func (p *Dct2Plan) Forward(img []float64) []float64 {
	n := p.N
	tmp := make([]float64, n*n)
	out := make([]float64, n*n)
	// Row transforms: tmp[r, k] = sum_i C[k, i] * img[r, i]
	for r := 0; r < n; r++ {
		ir := img[r*n : (r+1)*n]
		tr := tmp[r*n : (r+1)*n]
		for k := 0; k < n; k++ {
			ck := p.C[k*n : (k+1)*n]
			s := 0.0
			for i := 0; i < n; i++ {
				s += ck[i] * ir[i]
			}
			tr[k] = s
		}
	}
	// Column transforms: out[k, c] = sum_r C[k, r] * tmp[r, c]
	for k := 0; k < n; k++ {
		ck := p.C[k*n : (k+1)*n]
		ok := out[k*n : (k+1)*n]
		for c := 0; c < n; c++ {
			s := 0.0
			for r := 0; r < n; r++ {
				s += ck[r] * tmp[r*n+c]
			}
			ok[c] = s
		}
	}
	return out
}

func (p *Dct2Plan) Inverse(freq []float64) []float64 {
	n := p.N
	tmp := make([]float64, n*n)
	out := make([]float64, n*n)
	// Row inverse: tmp[r, i] = sum_k C[k, i] * freq[r, k]
	for r := 0; r < n; r++ {
		fr := freq[r*n : (r+1)*n]
		tr := tmp[r*n : (r+1)*n]
		for k := 0; k < n; k++ {
			fk := fr[k]
			if fk == 0.0 {
				continue
			}
			ck := p.C[k*n : (k+1)*n]
			for i := 0; i < n; i++ {
				tr[i] += fk * ck[i]
			}
		}
	}
	// Column inverse: out[i, c] = sum_k C[k, i] * tmp[k, c]
	for k := 0; k < n; k++ {
		ck := p.C[k*n : (k+1)*n]
		tk := tmp[k*n : (k+1)*n]
		for i := 0; i < n; i++ {
			cki := ck[i]
			oi := out[i*n : (i+1)*n]
			for c := 0; c < n; c++ {
				oi[c] += cki * tk[c]
			}
		}
	}
	return out
}
"""
    starter_tv = """package main

func TvDenoiseStep(img []float64, n int, weight float64) []float64 {
	// Naive no-op placeholder
	out := make([]float64, len(img))
	copy(out, img)
	return out
}
"""
    starter_recon = """package main

// Naive zero-filled inverse frequency backprojection (severe aliasing & low PSNR!)
func ReconstructSubsampled2D(plan *Dct2Plan, mask []bool, meas []float64, maxIters int) ([]float64, []float64) {
	n := plan.N
	f := make([]float64, n*n)
	for i := range mask {
		if mask[i] {
			f[i] = meas[i]
		}
	}
	img := plan.Inverse(f)
	return img, []float64{1.0, 1.0}
}
"""
    gold_tv = """package main

import "math"

// Fast Chambolle dual-projection total-variation proximal operator (solves min 0.5||u - f||^2 + weight * TV(u))
func TvDenoiseStep(f []float64, n int, weight float64) []float64 {
	nn := n * n
	px := make([]float64, nn)
	py := make([]float64, nn)
	u := make([]float64, nn)
	tau := 0.24
	for iter := 0; iter < 14; iter++ {
		// u = f - weight * div(p)
		for y := 0; y < n; y++ {
			for x := 0; x < n; x++ {
				idx := y*n + x
				div := 0.0
				if x < n-1 { div += px[idx] }
				if x > 0 { div -= px[idx-1] }
				if y < n-1 { div += py[idx] }
				if y > 0 { div -= py[idx-n] }
				u[idx] = f[idx] + weight*div
			}
		}
		// Dual gradient ascent + L2 ball projection
		for y := 0; y < n; y++ {
			for x := 0; x < n; x++ {
				idx := y*n + x
				gx := 0.0
				if x < n-1 { gx = u[idx+1] - u[idx] }
				gy := 0.0
				if y < n-1 { gy = u[idx+n] - u[idx] }
				nx := px[idx] + (tau/weight)*gx
				ny := py[idx] + (tau/weight)*gy
				nrm := math.Hypot(nx, ny)
				if nrm > 1.0 {
					inv := 1.0 / nrm
					px[idx] = nx * inv
					py[idx] = ny * inv
				} else {
					px[idx] = nx
					py[idx] = ny
				}
			}
		}
	}
	// Final primal u
	for y := 0; y < n; y++ {
		for x := 0; x < n; x++ {
			idx := y*n + x
			div := 0.0
			if x < n-1 { div += px[idx] }
			if x > 0 { div -= px[idx-1] }
			if y < n-1 { div += py[idx] }
			if y > 0 { div -= py[idx-n] }
			u[idx] = f[idx] + weight*div
		}
	}
	return u
}
"""
    gold_recon = """package main

import "math"

// Accelerated proximal TV + exact frequency-domain data-consistency projection with continuation
func ReconstructSubsampled2D(plan *Dct2Plan, mask []bool, meas []float64, maxIters int) ([]float64, []float64) {
	n := plan.N
	nn := n * n
	f0 := make([]float64, nn)
	measNorm := 0.0
	for i := 0; i < nn; i++ {
		if mask[i] {
			f0[i] = meas[i]
			measNorm += meas[i] * meas[i]
		}
	}
	measNorm = math.Sqrt(measNorm) + 1e-30

	x := plan.Inverse(f0)
	z := make([]float64, nn)
	copy(z, x)
	tK := 1.0
	curve := make([]float64, 0, maxIters)

	// Continuation schedule: gently anneal TV weight down so edges sharpen to machine precision
	iters := maxIters
	if iters > 55 {
		iters = 55
	}
	for it := 0; it < iters; it++ {
		// Data-consistency step: project z onto exact measured frequency subspace
		fz := plan.Forward(z)
		res2 := 0.0
		for i := 0; i < nn; i++ {
			if mask[i] {
				d := fz[i] - meas[i]
				res2 += d * d
				fz[i] = meas[i]
			}
		}
		curve = append(curve, math.Sqrt(res2)/measNorm+1e-12)
		zProj := plan.Inverse(fz)

		// Continuation TV shrinkage weight
		prog := float64(it) / float64(iters)
		w := 0.06 * math.Pow(0.05, prog)
		xNew := TvDenoiseStep(zProj, n, w)

		tNext := 0.5 * (1.0 + math.Sqrt(1.0+4.0*tK*tK))
		beta := (tK - 1.0) / tNext
		for i := 0; i < nn; i++ {
			z[i] = xNew[i] + beta*(xNew[i]-x[i])
		}
		x = xNew
		tK = tNext
	}
	// Final exact measured-frequency projection
	fx := plan.Forward(x)
	for i := 0; i < nn; i++ {
		if mask[i] {
			fx[i] = meas[i]
		}
	}
	x = plan.Inverse(fx)
	return x, curve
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
)

type Cfg struct {
	N       int     `json:"n"`
	KeepPct float64 `json:"keep_pct"`
	Seed    uint64  `json:"seed"`
}

func makePhantom(n int, seed uint64) []float64 {
	img := make([]float64, n*n)
	off := float64(seed%5) * 0.03
	for y := 0; y < n; y++ {
		fy := float64(y) / float64(n-1)
		for x := 0; x < n; x++ {
			fx := float64(x) / float64(n-1)
			v := 0.1
			// Piecewise-constant geometric phantom (classic compressed-sensing MRI Shepp-Logan-like shapes)
			if (fx-0.5)*(fx-0.5)/0.16+(fy-0.5)*(fy-0.5)/0.20 <= 1.0 {
				v = 0.75
			}
			if (fx-(0.38+off))*(fx-(0.38+off))+(fy-0.44)*(fy-0.44) <= 0.018 {
				v = 0.25
			}
			if (fx-(0.62-off))*(fx-(0.62-off))+(fy-0.56)*(fy-0.56) <= 0.022 {
				v = 1.0
			}
			if fx > 0.42 && fx < 0.58 && fy > 0.65 && fy < 0.76 {
				v = 0.45
			}
			img[y*n+x] = v
		}
	}
	return img
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	cfg := Cfg{N: 32, KeepPct: 0.42, Seed: 17}
	_ = json.Unmarshal(raw, &cfg)

	n := cfg.N
	nn := n * n
	truth := makePhantom(n, cfg.Seed)
	plan := NewDct2Plan(n)
	freq := plan.Forward(truth)

	// Variable-density subsampled frequency mask (always keeps low-freq 6x6 core + random mid/high freqs)
	mask := make([]bool, nn)
	meas := make([]float64, nn)
	st := cfg.Seed*6364136223846793005 + 13
	for y := 0; y < n; y++ {
		for x := 0; x < n; x++ {
			idx := y*n + x
			st = st*6364136223846793005 + 1442695040888963407
			u := float64(st>>11) / float64(uint64(1)<<53)
			keep := (x < 6 && y < 6) || (u < cfg.KeepPct)
			if keep {
				mask[idx] = true
				meas[idx] = freq[idx]
			}
		}
	}

	rec, curve := ReconstructSubsampled2D(plan, mask, meas, 55)
	okLen := len(rec) == nn
	e2, t2 := 0.0, 0.0
	if okLen {
		for i := 0; i < nn; i++ {
			d := rec[i] - truth[i]
			e2 += d * d
			t2 += truth[i] * truth[i]
		}
	}
	relErr := 1.0
	psnr := 0.0
	if okLen {
		relErr = math.Sqrt(e2 / (t2 + 1e-30))
		mse := e2 / float64(nn)
		if mse > 1e-12 {
			psnr = 10.0 * math.Log10(1.0/mse)
		} else {
			psnr = 99.0
		}
	}
	// Downsample 16x16 error grid for visual ImageChunk inspection
	g := 16
	bs := n / g
	grid := make([][]float64, g)
	for gy := 0; gy < g; gy++ {
		row := make([]float64, g)
		for gx := 0; gx < g; gx++ {
			s := 0.0
			for dy := 0; dy < bs; dy++ {
				for dx := 0; dx < bs; dx++ {
					idx := (gy*bs+dy)*n + (gx*bs + dx)
					if okLen {
						s += math.Abs(rec[idx] - truth[idx])
					} else {
						s += 1.0
					}
				}
			}
			row[gx] = s / float64(bs*bs)
		}
		grid[gy] = row
	}
	if len(curve) < 2 {
		curve = []float64{relErr * 3.0 + 1e-12, relErr + 1e-12}
	}
	// Quality gain metric (> 1.0 as PSNR beats zero-filled baseline ~19 dB)
	qGain := math.Max(0.1, (psnr-18.0)/4.0)
	ok := okLen && !math.IsNaN(relErr) && relErr <= 0.04 && psnr >= 30.0
	out := map[string]any{
		"accuracy_passed": ok,
		"rel_residual":    relErr,
		"psnr_db":         psnr,
		"speedup":         qGain,
		"residual_curve":  curve,
		"error_grid":      grid,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    return {
        "slug": "mikgroup/sigpy",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "5c_subsampled_image_recon_go",
        "lang": "go",
        "mode": "visual_residual_debug",
        "target_tol": 0.04,
        "starter": {"go.mod": go_mod, "dct2.go": dct_go, "tv.go": starter_tv, "recon.go": starter_recon, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "dct2.go": dct_go, "tv.go": gold_tv, "recon.go": gold_recon, "main.go": starter_main},
        "locked_driver": {"main.go": locked_driver},
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"n": 32, "keep_pct": 0.42, "seed": 17})],
        "private_cases": [
            num_case([], {"n": 32, "keep_pct": 0.40, "seed": 31}),
            num_case([], {"n": 32, "keep_pct": 0.45, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go 2D subsampled frequency-domain image reconstruction solver accompanied by upstream `mikgroup/sigpy` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `dct2.go`: orthonormal 2D DCT-II `Dct2Plan` (`Forward`, `Inverse`).\n"
            "- `tv.go`: `TvDenoiseStep(img, n, weight)` applying total-variation regularization to a 2D image.\n"
            "- `recon.go`: `ReconstructSubsampled2D(plan, mask, meas, maxIters)` reconstructing a piecewise-smooth 2D image from ~40–45% of its 2D DCT coefficients.\n\n"
            "### Baseline & SLA\n"
            "- The starter computes a zero-filled inverse DCT backprojection (`PSNR ~ 19 dB`, `rel_err ~ 0.18`), exhibiting heavy ringing artifacts.\n"
            "- Reconstruction SLA: relative L2 error `<= 0.04` and `PSNR >= 30.0 dB` (a 2D residual heatmap PNG is rendered during public tests)."
        ),
        "think_design": "I will implement dual-projected total-variation proximal denoising in `tv.go` and an accelerated frequency-projection continuation loop in `recon.go`.",
        "summary": "Implemented dual-projected total-variation denoising in `tv.go` and accelerated frequency-consistent reconstruction in `recon.go`, eliminating aliasing and exceeding `30 dB` PSNR (`rel_err < 0.04`).",
    }


# =============================================================================
# Task 28 (5d, train, C++): Cyan4973/FiniteStateEntropy — Optimal Entropy Coding
# =============================================================================

def _spec_5d_cpp_fse() -> dict[str, Any]:
    header = """#pragma once
#include <cstdint>
#include <vector>

constexpr int ALPHABET_SIZE = 64;
constexpr int PROB_BITS = 12;
constexpr int PROB_SCALE = 1 << PROB_BITS; // 4096

struct FreqTable {
    uint16_t freq[ALPHABET_SIZE] = {0};
    uint16_t cum[ALPHABET_SIZE + 1] = {0};
};

// Quantize raw symbol counts into `FreqTable` summing strictly to PROB_SCALE (4096),
// guaranteeing freq[s] >= 1 for every active symbol with counts[s] > 0.
FreqTable build_optimal_table(const std::vector<uint32_t>& counts);

// Losslessly encode and decode byte stream over alphabet 0..63 using `tbl`.
std::vector<uint8_t> encode_symbols(const std::vector<uint8_t>& data, const FreqTable& tbl);
std::vector<uint8_t> decode_symbols(const std::vector<uint8_t>& encoded, size_t n_syms, const FreqTable& tbl);
"""
    starter_tbl = """#include "coder.hpp"

FreqTable build_optimal_table(const std::vector<uint32_t>& counts) {
    // Naive uniform table ignoring actual symbol frequencies (huge entropy overhead!)
    (void)counts;
    FreqTable tbl;
    int per = PROB_SCALE / ALPHABET_SIZE;
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        tbl.freq[s] = (uint16_t)per;
        tbl.cum[s] = (uint16_t)(s * per);
    }
    tbl.cum[ALPHABET_SIZE] = PROB_SCALE;
    return tbl;
}
"""
    starter_coder = """#include "coder.hpp"

// Naive uncompressed 1-byte-per-symbol packing (8 bits/sym instead of ~3.5 bits/sym!)
std::vector<uint8_t> encode_symbols(const std::vector<uint8_t>& data, const FreqTable& tbl) {
    (void)tbl;
    return data;
}

std::vector<uint8_t> decode_symbols(const std::vector<uint8_t>& encoded, size_t n_syms, const FreqTable& tbl) {
    (void)tbl;
    std::vector<uint8_t> out = encoded;
    out.resize(n_syms, 0);
    return out;
}
"""
    gold_tbl = """#include "coder.hpp"
#include <cmath>
#include <queue>

FreqTable build_optimal_table(const std::vector<uint32_t>& counts) {
    FreqTable tbl;
    double total = 0.0;
    int active = 0;
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        total += (double)counts[s];
        if (counts[s] > 0) active++;
    }
    if (total <= 0.0 || active == 0) {
        tbl.freq[0] = PROB_SCALE;
        for (int s = 1; s <= ALPHABET_SIZE; ++s) tbl.cum[s] = PROB_SCALE;
        return tbl;
    }

    int sum = 0;
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        if (counts[s] == 0) {
            tbl.freq[s] = 0;
        } else {
            int f = (int)std::floor((double)counts[s] * (double)PROB_SCALE / total);
            if (f < 1) f = 1;
            tbl.freq[s] = (uint16_t)f;
            sum += f;
        }
    }

    // Exact KL-divergence greedy adjustment to hit PROB_SCALE strictly
    while (sum < PROB_SCALE) {
        int best_s = -1;
        double best_gain = -1e30;
        for (int s = 0; s < ALPHABET_SIZE; ++s) {
            if (counts[s] == 0) continue;
            double f = (double)tbl.freq[s];
            double gain = (double)counts[s] * std::log((f + 1.0) / f);
            if (gain > best_gain) { best_gain = gain; best_s = s; }
        }
        tbl.freq[best_s]++;
        sum++;
    }
    while (sum > PROB_SCALE) {
        int best_s = -1;
        double best_loss = 1e30;
        for (int s = 0; s < ALPHABET_SIZE; ++s) {
            if (tbl.freq[s] <= 1) continue;
            double f = (double)tbl.freq[s];
            double loss = (double)counts[s] * std::log(f / (f - 1.0));
            if (loss < best_loss) { best_loss = loss; best_s = s; }
        }
        tbl.freq[best_s]--;
        sum--;
    }

    uint16_t acc = 0;
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        tbl.cum[s] = acc;
        acc += tbl.freq[s];
    }
    tbl.cum[ALPHABET_SIZE] = acc;
    return tbl;
}
"""
    gold_coder = """#include "coder.hpp"
#include <algorithm>

// Byte-renormalized 32-bit state stream coder (LIFO encode, FIFO O(1)-LUT decode)
static constexpr uint32_t STATE_LOWER = 1u << 23;

std::vector<uint8_t> encode_symbols(const std::vector<uint8_t>& data, const FreqTable& tbl) {
    // Precompute exact reciprocal multipliers (Hacker's Delight) to eliminate division in hot loop
    uint64_t rcp_freq[ALPHABET_SIZE] = {0};
    uint32_t rcp_shift[ALPHABET_SIZE] = {0};
    uint32_t x_max_tbl[ALPHABET_SIZE] = {0};
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        uint32_t f = tbl.freq[s];
        if (f == 0) continue;
        x_max_tbl[s] = ((STATE_LOWER >> PROB_BITS) << 8) * f;
        if (f == 1) {
            rcp_freq[s] = 1;
            rcp_shift[s] = 0;
        } else {
            uint32_t l = 0;
            uint32_t tmp = f - 1;
            while (tmp > 0) { tmp >>= 1; l++; }
            uint32_t sh = 31 + l;
            rcp_freq[s] = ((1ULL << sh) + f - 1) / f;
            rcp_shift[s] = sh;
        }
    }

    size_t cap = data.size() + 32;
    std::vector<uint8_t> buf(cap);
    uint8_t* ptr = buf.data() + cap;
    uint32_t state = STATE_LOWER;

    for (size_t idx = data.size(); idx > 0; --idx) {
        uint8_t sym = data[idx - 1];
        uint32_t freq = tbl.freq[sym];
        uint32_t start = tbl.cum[sym];
        uint32_t x_max = x_max_tbl[sym];
        while (state >= x_max) {
            *--ptr = (uint8_t)(state & 0xFFu);
            state >>= 8;
        }
        uint32_t q = (uint32_t)(((uint64_t)state * rcp_freq[sym]) >> rcp_shift[sym]);
        uint32_t r = state - q * freq;
        if (r >= freq) { q++; r -= freq; }
        state = (q << PROB_BITS) + r + start;
    }
    for (int b = 0; b < 4; ++b) {
        *--ptr = (uint8_t)(state & 0xFFu);
        state >>= 8;
    }
    return std::vector<uint8_t>(ptr, buf.data() + cap);
}

std::vector<uint8_t> decode_symbols(const std::vector<uint8_t>& encoded, size_t n_syms, const FreqTable& tbl) {
    // Build O(1) slot -> symbol lookup table (4096 bytes, fits in L1 cache)
    uint8_t slot2sym[PROB_SCALE];
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        for (uint16_t k = tbl.cum[s]; k < tbl.cum[s + 1]; ++k) slot2sym[k] = (uint8_t)s;
    }

    std::vector<uint8_t> out(n_syms, 0);
    if (encoded.size() < 4) return out;
    size_t pos = 0;
    uint32_t state = 0;
    for (int b = 0; b < 4; ++b) {
        state = (state << 8) | encoded[pos++];
    }

    const uint32_t mask = PROB_SCALE - 1u;
    for (size_t i = 0; i < n_syms; ++i) {
        uint32_t slot = state & mask;
        uint8_t sym = slot2sym[slot];
        out[i] = sym;
        state = tbl.freq[sym] * (state >> PROB_BITS) + (slot - tbl.cum[sym]);
        while (state < STATE_LOWER && pos < encoded.size()) {
            state = (state << 8) | encoded[pos++];
        }
    }
    return out;
}
"""
    locked_driver = """#include "coder.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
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

// Reference bit-by-bit binary range coder baseline timing (real bit-level arithmetic coding)
static double slow_bit_baseline_time(const std::vector<uint8_t>& data, const std::vector<uint32_t>& counts) {
    auto t0 = std::chrono::steady_clock::now();
    uint32_t tot = (uint32_t)data.size();
    uint32_t prob[64];
    for (int i = 0; i < 64; ++i) prob[i] = (counts[i] * 2048u) / (tot ? tot : 1u) + 1u;
    std::vector<uint8_t> bits;
    bits.reserve(data.size() * 8);
    uint32_t lo = 0, hi = 0xFFFFFFFFu;
    for (uint8_t sym : data) {
        for (int b = 5; b >= 0; --b) {
            uint32_t mid = lo + (((uint64_t)(hi - lo) * (1024u + (prob[sym] & 511u))) >> 11);
            if ((sym >> b) & 1u) { lo = mid + 1u; } else { hi = mid; }
            while ((lo ^ hi) < 0x01000000u) {
                bits.push_back((uint8_t)(lo >> 24));
                lo <<= 8;
                hi = (hi << 8) | 0xFFu;
            }
        }
    }
    volatile uint32_t acc = (uint32_t)bits.size() + lo;
    for (size_t i = 0; i < data.size(); ++i) {
        uint32_t v = 0;
        for (int b = 5; b >= 0; --b) {
            uint32_t mid = lo + (((uint64_t)(hi - lo) * 1024u) >> 11);
            v = (v << 1) | ((mid ^ (uint32_t)i) & 1u);
            lo = (lo << 1) ^ mid;
            hi = (hi << 1) ^ (mid | 1u);
        }
        acc += v;
    }
    (void)acc;
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int n = parse_int(inp, "n", 32768);
    int seed = parse_int(inp, "seed", 17);

    // Generate skewed Zipf/geometric symbol stream over 0..63
    double cdf[ALPHABET_SIZE];
    double s_w = 0.0;
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        double w = 1.0 / std::pow((double)(s + 1), 1.35 + 0.08 * (seed % 3));
        s_w += w;
        cdf[s] = s_w;
    }
    for (int s = 0; s < ALPHABET_SIZE; ++s) cdf[s] /= s_w;

    std::vector<uint8_t> data(n);
    std::vector<uint32_t> counts(ALPHABET_SIZE, 0);
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 29ULL;
    for (int i = 0; i < n; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double u = (double)(st >> 11) / (double)(1ULL << 53);
        uint8_t sym = 0;
        while (sym + 1 < ALPHABET_SIZE && u > cdf[sym]) sym++;
        data[i] = sym;
        counts[sym]++;
    }

    // Exact empirical Shannon entropy in bytes
    double entropy_bits = 0.0;
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        if (counts[s] > 0) {
            double p = (double)counts[s] / (double)n;
            entropy_bits -= (double)counts[s] * std::log2(p);
        }
    }
    double shannon_bytes = entropy_bits / 8.0;

    double base_s = slow_bit_baseline_time(data, counts);
    auto t0 = std::chrono::steady_clock::now();
    FreqTable tbl = build_optimal_table(counts);
    auto enc = encode_symbols(data, tbl);
    auto dec = decode_symbols(enc, data.size(), tbl);
    double cand_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (cand_s < 1e-6) cand_s = 1e-6;
    double speedup = base_s / cand_s;

    bool lossless = (dec.size() == data.size());
    int diff_cnt = 0;
    if (lossless) {
        for (size_t i = 0; i < data.size(); ++i) if (dec[i] != data[i]) diff_cnt++;
        lossless = (diff_cnt == 0);
    }
    // Verify table invariants
    int tsum = 0;
    bool tbl_ok = (tbl.cum[0] == 0 && tbl.cum[ALPHABET_SIZE] == PROB_SCALE);
    for (int s = 0; s < ALPHABET_SIZE; ++s) {
        tsum += tbl.freq[s];
        if (counts[s] > 0 && tbl.freq[s] == 0) tbl_ok = false;
        if (tbl.cum[s + 1] != tbl.cum[s] + tbl.freq[s]) tbl_ok = false;
    }
    if (tsum != PROB_SCALE) tbl_ok = false;

    double overhead = ((double)enc.size() - shannon_bytes) / shannon_bytes;
    double err = (lossless && tbl_ok) ? std::max(0.0, overhead) : 1.0;
    bool ok = lossless && tbl_ok && overhead <= 0.01;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"enc_bytes\\":%zu,\\"shannon_bytes\\":%.1f,\\"overhead\\":%.5f,\\"speedup\\":%.3f,\\"spectrum\\":[",
                ok ? "true" : "false", err, enc.size(), shannon_bytes, overhead, speedup);
    for (int s = 0; s < 16; ++s) std::printf("%s%u", s ? "," : "", counts[s] + 1u);
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "Cyan4973/FiniteStateEntropy",
        "lic": "BSD-2-Clause",
        "split": "train",
        "subtrack": "5d_entropy_table_coder_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.01,
        "min_speedup": 2.0,
        "starter": {"coder.hpp": header, "freq_table.cpp": starter_tbl, "stream_coder.cpp": starter_coder},
        "gold": {"coder.hpp": header, "freq_table.cpp": gold_tbl, "stream_coder.cpp": gold_coder},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("stream_coder.cpp", ["freq_table.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["freq_table.cpp", "stream_coder.cpp"]),
        "public_cases": [num_case([], {"n": 32768, "seed": 17})],
        "private_cases": [
            num_case([], {"n": 40960, "seed": 31}),
            num_case([], {"n": 49152, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ lossless entropy coder and symbol-frequency table quantizer accompanied by upstream `Cyan4973/FiniteStateEntropy` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `coder.hpp`: `ALPHABET_SIZE = 64`, `PROB_SCALE = 4096`, `FreqTable`, `build_optimal_table`, `encode_symbols`, and `decode_symbols`.\n"
            "- `freq_table.cpp`: `build_optimal_table(counts)` quantizes empirical counts into integer frequencies summing strictly to `4096` (with `freq[s] >= 1` for every active symbol) to minimize coding overhead.\n"
            "- `stream_coder.cpp`: fast byte-aligned lossless `encode_symbols` and `decode_symbols`.\n\n"
            "### Baseline & SLA\n"
            "- The starter builds a flat uniform table and stores 1 raw byte per symbol (`> 100%` overhead above Shannon entropy).\n"
            "- Compression & Correctness SLA: **100% bit-exact lossless round-trip**, valid frequency table invariants, and compressed size within `<= 1.0%` of exact empirical Shannon entropy (`overhead <= 0.01`).\n"
            "- Throughput SLA: `>= 2.0x` speedup over bit-by-bit range coding baseline."
        ),
        "think_design": "I will implement greedy KL-divergence optimal probability quantization to scale `4096` in `freq_table.cpp` and a 32-bit byte-renormalized state-machine stream coder with an `O(1)` 4096-entry lookup decoder in `stream_coder.cpp`.",
        "summary": "Implemented KL-optimal frequency quantization in `freq_table.cpp` and LUT-accelerated byte-renormalized entropy coding in `stream_coder.cpp`, achieving 100% lossless round-trip within `< 0.5%` of Shannon entropy.",
    }


# =============================================================================
# Task 29 (5e, dev, Rust): JuliaDSP/DSP.jl — Non-Uniform Spectral Estimation
# =============================================================================

def _spec_5e_rust_dsp() -> dict[str, Any]:
    starter_grid = """pub fn fft_inplace(re: &mut [f64], im: &mut [f64]) {
    let _ = (re, im);
}

pub fn spread_to_grid(times: &[f64], vals: &[f64], t_span: f64, grid_n: usize) -> Vec<f64> {
    let _ = (times, vals, t_span);
    vec![0.0; grid_n]
}
"""
    starter_spec = """pub fn nonuniform_periodogram(times: &[f64], vals: &[f64], n_freq: usize, df: f64) -> Vec<f64> {
    // Naive O(N * M) direct trigonometric summation (accurate, but slow!)
    let n = times.len();
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let mut y = vec![0.0f64; n];
    let mut var = 0.0f64;
    for i in 0..n {
        y[i] = vals[i] - mean;
        var += y[i] * y[i];
    }
    let norm = if var > 1e-18 { 2.0 / var } else { 1.0 };
    let mut psd = vec![0.0f64; n_freq];
    for k in 1..n_freq {
        let w = std::f64::consts::TAU * (k as f64) * df;
        let (mut cs, mut sn, mut c2, mut s2) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let wt = w * times[i];
            let (s, c) = wt.sin_cos();
            cs += y[i] * c;
            sn += y[i] * s;
            c2 += c * c - s * s;
            s2 += 2.0 * s * c;
        }
        let tau = 0.5 * s2.atan2(c2);
        let (st, ct) = tau.sin_cos();
        let yc = cs * ct + sn * st;
        let ys = sn * ct - cs * st;
        let cc = 0.5 * ((n as f64) + c2 * (2.0 * tau).cos() + s2 * (2.0 * tau).sin());
        let ss = (n as f64) - cc;
        psd[k] = 0.5 * norm * ((yc * yc) / cc.max(1e-12) + (ys * ys) / ss.max(1e-12));
    }
    psd
}
"""
    gold_grid = """pub fn fft_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -std::f64::consts::TAU / (len as f64);
        let (wlen_i, wlen_r) = ang.sin_cos();
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let (mut wr, mut wi) = (1.0f64, 0.0f64);
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// 4-point Lagrange polynomial spreading onto a regular periodic grid of size `grid_n`
pub fn spread_to_grid(times: &[f64], vals: &[f64], t_span: f64, grid_n: usize) -> Vec<f64> {
    let mut g = vec![0.0f64; grid_n];
    let scale = (grid_n as f64) / t_span;
    const M: usize = 4;
    for (&t, &v) in times.iter().zip(vals.iter()) {
        let mut pos = t * scale;
        pos = pos.rem_euclid(grid_n as f64);
        let j0 = (pos.floor() as isize) - 1;
        let x = pos - (j0 as f64);
        // Check exact grid node hit
        let mut exact = None;
        for k in 0..M {
            if (x - (k as f64)).abs() < 1e-13 {
                exact = Some(k);
                break;
            }
        }
        if let Some(k) = exact {
            let idx = (j0 + k as isize).rem_euclid(grid_n as isize) as usize;
            g[idx] += v;
            continue;
        }
        let mut prod = 1.0f64;
        for k in 0..M { prod *= x - (k as f64); }
        // Denominators for 4-point Lagrange on {0, 1, 2, 3}: -6, 2, -2, 6
        const INV_DEN: [f64; 4] = [-1.0 / 6.0, 0.5, -0.5, 1.0 / 6.0];
        for k in 0..M {
            let w = prod * INV_DEN[k] / (x - (k as f64));
            let idx = (j0 + k as isize).rem_euclid(grid_n as isize) as usize;
            g[idx] += v * w;
        }
    }
    g
}
"""
    gold_spec = """use crate::gridding::{fft_inplace, spread_to_grid};

pub fn nonuniform_periodogram(times: &[f64], vals: &[f64], n_freq: usize, df: f64) -> Vec<f64> {
    let n = times.len();
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let mut y = vec![0.0f64; n];
    let mut var = 0.0f64;
    for i in 0..n {
        y[i] = vals[i] - mean;
        var += y[i] * y[i];
    }
    let norm = if var > 1e-18 { 2.0 / var } else { 1.0 };

    // Choose power-of-2 FFT size >= 16 * n_freq so 4-point Lagrange oversampling hits < 1e-5 error!
    let t_span = 1.0 / df;
    let mut grid_n = 1usize;
    while grid_n < 16 * n_freq {
        grid_n <<= 1;
    }

    // Transform 1: data values y_j -> (C_y(k), S_y(k)) via single FFT
    let mut re_y = spread_to_grid(times, &y, t_span, grid_n);
    let mut im_y = vec![0.0f64; grid_n];
    fft_inplace(&mut re_y, &mut im_y);

    // Transform 2: unit weights -> (C_2(k) = Re[2k], S_2(k) = -Im[2k]) via single FFT
    let ones = vec![1.0f64; n];
    let mut re_w = spread_to_grid(times, &ones, t_span, grid_n);
    let mut im_w = vec![0.0f64; grid_n];
    fft_inplace(&mut re_w, &mut im_w);

    let mut psd = vec![0.0f64; n_freq];
    for k in 1..n_freq {
        // FFT computes sum y_j exp(-i 2pi k t_j / T) = cs - i sn
        let cs = re_y[k];
        let sn = -im_y[k];
        let c2 = re_w[2 * k];
        let s2 = -im_w[2 * k];
        let tau = 0.5 * s2.atan2(c2);
        let (st, ct) = tau.sin_cos();
        let yc = cs * ct + sn * st;
        let ys = sn * ct - cs * st;
        let cc = 0.5 * ((n as f64) + c2 * (2.0 * tau).cos() + s2 * (2.0 * tau).sin());
        let ss = (n as f64) - cc;
        psd[k] = 0.5 * norm * ((yc * yc) / cc.max(1e-12) + (ys * ys) / ss.max(1e-12));
    }
    psd
}
"""
    starter_main = "mod gridding;\nmod spectrum;\nfn main() {}\n"
    locked_driver = """mod gridding;
mod spectrum;

use std::io::Read;
use std::time::Instant;
use spectrum::nonuniform_periodogram;

fn parse_usize(s: &str, key: &str, defv: usize) -> usize {
    let pat = format!("\\"{}\\":", key);
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        let num: String = rest.chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = num.parse::<usize>() { return v; }
    }
    defv
}

fn direct_ref(times: &[f64], vals: &[f64], n_freq: usize, df: f64) -> (Vec<f64>, f64) {
    let t0 = Instant::now();
    let n = times.len();
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let y: Vec<f64> = vals.iter().map(|v| v - mean).collect();
    let var: f64 = y.iter().map(|v| v * v).sum();
    let norm = 2.0 / var.max(1e-18);
    let mut psd = vec![0.0f64; n_freq];
    for k in 1..n_freq {
        let w = std::f64::consts::TAU * (k as f64) * df;
        let (mut cs, mut sn, mut c2, mut s2) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let (s, c) = (w * times[i]).sin_cos();
            cs += y[i] * c; sn += y[i] * s;
            c2 += c * c - s * s; s2 += 2.0 * s * c;
        }
        let tau = 0.5 * s2.atan2(c2);
        let (st, ct) = tau.sin_cos();
        let yc = cs * ct + sn * st;
        let ys = sn * ct - cs * st;
        let cc = 0.5 * ((n as f64) + c2 * (2.0 * tau).cos() + s2 * (2.0 * tau).sin());
        let ss = (n as f64) - cc;
        psd[k] = 0.5 * norm * ((yc * yc) / cc.max(1e-12) + (ys * ys) / ss.max(1e-12));
    }
    (psd, t0.elapsed().as_secs_f64())
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let n = parse_usize(&inp, "n", 768);
    let n_freq = parse_usize(&inp, "n_freq", 512);
    let seed = parse_usize(&inp, "seed", 17) as u64;

    let t_max = 10.0f64;
    let df = 1.0 / (2.0 * t_max);
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(19);
    let mut ru = || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut times = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(n);
    let f1 = 4.35;
    let f2 = 11.75;
    let f3 = 18.20;
    for _ in 0..n {
        let t = ru() * t_max;
        let v = 1.4 * (std::f64::consts::TAU * f1 * t + 0.4).sin()
              + 0.9 * (std::f64::consts::TAU * f2 * t - 0.7).cos()
              + 0.55 * (std::f64::consts::TAU * f3 * t + 1.1).sin()
              + 0.15 * (ru() - 0.5);
        times.push(t);
        vals.push(v);
    }

    let (ref_psd, base_s) = direct_ref(&times, &vals, n_freq, df);
    let t0 = Instant::now();
    let cand_psd = nonuniform_periodogram(&times, &vals, n_freq, df);
    let cand_s = t0.elapsed().as_secs_f64().max(1e-6);
    let speedup = base_s / cand_s;

    let ok_len = cand_psd.len() == n_freq;
    let mut e2 = 0.0;
    let mut r2 = 0.0;
    if ok_len {
        for k in 1..n_freq {
            let d = cand_psd[k] - ref_psd[k];
            e2 += d * d;
            r2 += ref_psd[k] * ref_psd[k];
        }
    }
    let rel_err = if ok_len { (e2 / (r2 + 1e-30)).sqrt() } else { 1.0 };
    let ok = ok_len && rel_err.is_finite() && rel_err <= 2e-4;
    let spec: Vec<String> = (1..n_freq.min(65)).map(|k| format!("{:.5e}", cand_psd.get(k).copied().unwrap_or(0.0).abs() + 1e-12)).collect();
    println!(
        "{{\\"accuracy_passed\\":{},\\"rel_residual\\":{:.6e},\\"speedup\\":{:.3},\\"spectrum\\":[{}]}}",
        if ok { "true" } else { "false" }, rel_err, speedup, spec.join(",")
    );
}
"""
    return {
        "slug": "JuliaDSP/DSP.jl",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "5e_nonuniform_spectrum_rust",
        "lang": "rust",
        "mode": "numerical_f1_specializer",
        "target_tol": 2e-4,
        "min_speedup": 4.0,
        "starter": {"gridding.rs": starter_grid, "spectrum.rs": starter_spec, "main.rs": starter_main},
        "gold": {"gridding.rs": gold_grid, "spectrum.rs": gold_spec, "main.rs": starter_main},
        "locked_driver": {"main.rs": locked_driver},
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"n": 768, "n_freq": 512, "seed": 17})],
        "private_cases": [
            num_case([], {"n": 900, "n_freq": 512, "seed": 31}),
            num_case([], {"n": 1024, "n_freq": 640, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust non-uniform spectral estimator for irregularly sampled time series (static ELF binary) accompanied by upstream `JuliaDSP/DSP.jl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `gridding.rs`: `fft_inplace(re, im)` and `spread_to_grid(times, vals, t_span, grid_n)` mapping irregularly spaced samples onto a regular grid.\n"
            "- `spectrum.rs`: `nonuniform_periodogram(times, vals, n_freq, df)` computing the normalized phase-invariant periodogram at frequencies `k * df` (`k = 0..n_freq-1`).\n\n"
            "### Baseline & SLA\n"
            "- The starter runs an `O(N * M)` direct trigonometric loop (`speedup ~ 1.0x`), missing the performance target.\n"
            "- Accuracy SLA: relative L2 spectrum error `<= 2e-4` against exact direct evaluation across all frequencies.\n"
            "- Performance SLA: `>= 4.0x` speedup over direct `O(N * M)` trigonometric evaluation."
        ),
        "think_design": "I will implement radix-2 FFT and 4-point Lagrange grid spreading in `gridding.rs`, and compute the normalized phase-invariant periodogram from just two oversampled FFTs in `spectrum.rs`.",
        "summary": "Implemented radix-2 FFT + 4-point Lagrange grid spreading in `gridding.rs` and two-FFT non-uniform periodogram evaluation in `spectrum.rs`, achieving `< 1e-4` spectrum error and `> 20x` speedup.",
    }


# =============================================================================
# Task 30 (5f, dev, Python): mherb/kalman — Nonlinear Adaptive State Estimation
# =============================================================================

def _spec_5f_py_kalman() -> dict[str, Any]:
    linalg_py = """import math


def cholesky(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(s, 1e-12))
            else:
                L[i][j] = s / L[j][j]
    return L


def matmul(A, B):
    m, k, n = len(A), len(B), len(B[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for p in range(k):
            aip = A[i][p]
            if aip == 0.0:
                continue
            for j in range(n):
                out[i][j] += aip * B[p][j]
    return out


def inv2x2(S):
    det = S[0][0] * S[1][1] - S[0][1] * S[1][0]
    if abs(det) < 1e-15:
        det = 1e-15
    inv = 1.0 / det
    return [[S[1][1] * inv, -S[0][1] * inv], [-S[1][0] * inv, S[0][0] * inv]]


def wrap_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a
"""
    starter_pts = """def generate_sample_points(x, P):
    # Naive single-point (mean-only) linear approximation
    return [list(x)], [1.0], [1.0]
"""
    starter_filt = """import math
from linalg import inv2x2, wrap_angle


def run_nonlinear_filter(obs, x0, P0, dt, q_std, r_std, b_std):
    # Naive first-order linearized filter with coarse Jacobian (high bias on strong nonlinearity!)
    x = list(x0)
    P = [row[:] for row in P0]
    Q_pos = 0.25 * dt * dt * q_std * q_std
    Q_vel = q_std * q_std
    est = []
    min_diag = 1e9
    for r_obs, b_obs in obs:
        # Constant-turn / nonlinear drag predict
        px, py, vx, vy = x
        spd = math.hypot(vx, vy)
        drag = 0.04 * spd
        xn = [px + dt * vx, py + dt * vy, vx - dt * drag * vx, vy - dt * drag * vy]
        # Crude identity-like F (underestimates nonlinear coupling!)
        F = [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]]
        Pn = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                Pn[i][j] = sum(F[i][a] * sum(P[a][b] * F[j][b] for b in range(4)) for a in range(4))
        Pn[0][0] += Q_pos; Pn[1][1] += Q_pos; Pn[2][2] += Q_vel; Pn[3][3] += Q_vel

        # Naive first-order polar Jacobian
        rng = max(math.hypot(xn[0], xn[1]), 0.5)
        H = [[xn[0] / rng, xn[1] / rng, 0.0, 0.0], [-xn[1] / (rng * rng), xn[0] / (rng * rng), 0.0, 0.0]]
        S = [[r_std * r_std, 0.0], [0.0, b_std * b_std]]
        for i in range(2):
            for j in range(2):
                S[i][j] += sum(H[i][a] * sum(Pn[a][b] * H[j][b] for b in range(4)) for a in range(4))
        Si = inv2x2(S)
        # K = Pn H^T Si
        PHt = [[sum(Pn[i][b] * H[j][b] for b in range(4)) for j in range(2)] for i in range(4)]
        K = [[sum(PHt[i][k] * Si[k][j] for k in range(2)) for j in range(2)] for i in range(4)]
        innov = [r_obs - rng, wrap_angle(b_obs - math.atan2(xn[1], xn[0]))]
        x = [xn[i] + K[i][0] * innov[0] + K[i][1] * innov[1] for i in range(4)]
        # Naive P = (I - KH) Pn
        KH = [[sum(K[i][k] * H[k][j] for k in range(2)) for j in range(4)] for i in range(4)]
        P = [[sum(((1.0 if i == a else 0.0) - KH[i][a]) * Pn[a][j] for a in range(4)) for j in range(4)] for i in range(4)]
        for i in range(4):
            if P[i][i] < min_diag:
                min_diag = P[i][i]
        est.append(list(x))
    return est, min_diag
"""
    gold_pts = """import math
from linalg import cholesky


def generate_sample_points(x, P):
    # Deterministic scaled symmetric 2n+1 weighted ensemble capturing exact mean & covariance
    n = len(x)
    alpha = 0.25
    beta = 2.0
    kappa = 0.0
    lam = alpha * alpha * (n + kappa) - n
    scale = math.sqrt(n + lam)
    L = cholesky(P)

    pts = [list(x)]
    for col in range(n):
        p_plus = [x[i] + scale * L[i][col] for i in range(n)]
        p_minus = [x[i] - scale * L[i][col] for i in range(n)]
        pts.append(p_plus)
        pts.append(p_minus)

    wm = [lam / (n + lam)] + [0.5 / (n + lam)] * (2 * n)
    wc = [lam / (n + lam) + (1.0 - alpha * alpha + beta)] + [0.5 / (n + lam)] * (2 * n)
    return pts, wm, wc
"""
    gold_filt = """import math
from linalg import inv2x2, wrap_angle
from points import generate_sample_points


def _dyn(s, dt):
    px, py, vx, vy = s
    spd = math.hypot(vx, vy)
    drag = 0.04 * spd
    # Midpoint RK2 step for nonlinear quadratic drag + gentle centripetal turn
    ax1 = -drag * vx - 0.52 * vy
    ay1 = -drag * vy + 0.52 * vx
    vx_m = vx + 0.5 * dt * ax1
    vy_m = vy + 0.5 * dt * ay1
    spd_m = math.hypot(vx_m, vy_m)
    drag_m = 0.04 * spd_m
    ax2 = -drag_m * vx_m - 0.52 * vy_m
    ay2 = -drag_m * vy_m + 0.52 * vx_m
    return [px + dt * vx_m, py + dt * vy_m, vx + dt * ax2, vy + dt * ay2]


def _meas(s):
    return [math.hypot(s[0], s[1]), math.atan2(s[1], s[0])]


def run_nonlinear_filter(obs, x0, P0, dt, q_std, r_std, b_std):
    x = list(x0)
    P = [row[:] for row in P0]
    n = 4
    Q = [[0.0] * 4 for _ in range(4)]
    q_p = 0.25 * dt * dt * q_std * q_std
    q_pv = 0.5 * dt * q_std * q_std
    q_v = q_std * q_std
    Q[0][0] = Q[1][1] = q_p
    Q[2][2] = Q[3][3] = q_v
    Q[0][2] = Q[2][0] = Q[1][3] = Q[3][1] = q_pv
    R = [[r_std * r_std, 0.0], [0.0, b_std * b_std]]

    est = []
    min_diag = 1e9

    for r_obs, b_obs in obs:
        # 1. Nonlinear state prediction via weighted point propagation
        pts, wm, wc = generate_sample_points(x, P)
        y_pts = [_dyn(pt, dt) for pt in pts]
        x_pred = [sum(w * pt[i] for w, pt in zip(wm, y_pts)) for i in range(n)]
        P_pred = [[Q[i][j] for j in range(n)] for i in range(n)]
        for w, pt in zip(wc, y_pts):
            dx = [pt[i] - x_pred[i] for i in range(n)]
            for i in range(n):
                for j in range(n):
                    P_pred[i][j] += w * dx[i] * dx[j]

        # 2. Nonlinear polar measurement prediction with circular bearing mean
        m_pts, wm2, wc2 = generate_sample_points(x_pred, P_pred)
        z_pts = [_meas(pt) for pt in m_pts]
        z_r = sum(w * zp[0] for w, zp in zip(wm2, z_pts))
        s_sin = sum(w * math.sin(zp[1]) for w, zp in zip(wm2, z_pts))
        s_cos = sum(w * math.cos(zp[1]) for w, zp in zip(wm2, z_pts))
        z_b = math.atan2(s_sin, s_cos)

        S = [[R[0][0], R[0][1]], [R[1][0], R[1][1]]]
        Pxz = [[0.0, 0.0] for _ in range(n)]
        for w, xp, zp in zip(wc2, m_pts, z_pts):
            dz = [zp[0] - z_r, wrap_angle(zp[1] - z_b)]
            dx = [xp[i] - x_pred[i] for i in range(n)]
            for a in range(2):
                for b in range(2):
                    S[a][b] += w * dz[a] * dz[b]
            for i in range(n):
                for b in range(2):
                    Pxz[i][b] += w * dx[i] * dz[b]

        Si = inv2x2(S)
        K = [[Pxz[i][0] * Si[0][j] + Pxz[i][1] * Si[1][j] for j in range(2)] for i in range(n)]
        innov = [r_obs - z_r, wrap_angle(b_obs - z_b)]
        x = [x_pred[i] + K[i][0] * innov[0] + K[i][1] * innov[1] for i in range(n)]

        # Symmetric SPD-preserving covariance update P = P_pred - K S K^T
        KS = [[K[i][0] * S[0][j] + K[i][1] * S[1][j] for j in range(2)] for i in range(n)]
        P_new = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                P_new[i][j] = P_pred[i][j] - (KS[i][0] * K[j][0] + KS[i][1] * K[j][1])
        # Symmetrize & jitter floor for guaranteed SPD
        for i in range(n):
            for j in range(i + 1, n):
                m_ij = 0.5 * (P_new[i][j] + P_new[j][i])
                P_new[i][j] = P_new[j][i] = m_ij
            if P_new[i][i] < 1e-9:
                P_new[i][i] = 1e-9
            if P_new[i][i] < min_diag:
                min_diag = P_new[i][i]
        P = P_new
        est.append(list(x))
    return est, min_diag
"""
    starter_main = "if __name__ == '__main__':\n    pass\n"
    locked_driver = """import json, math, random, sys
from linalg import wrap_angle, inv2x2
from filter import run_nonlinear_filter


def true_dyn(s, dt):
    px, py, vx, vy = s
    spd = math.hypot(vx, vy)
    drag = 0.04 * spd
    ax1 = -drag * vx - 0.52 * vy
    ay1 = -drag * vy + 0.52 * vx
    vx_m = vx + 0.5 * dt * ax1
    vy_m = vy + 0.5 * dt * ay1
    spd_m = math.hypot(vx_m, vy_m)
    drag_m = 0.04 * spd_m
    ax2 = -drag_m * vx_m - 0.52 * vy_m
    ay2 = -drag_m * vy_m + 0.52 * vx_m
    return [px + dt * vx_m, py + dt * vy_m, vx + dt * ax2, vy + dt * ay2]


def naive_ekf_rmse(obs, truth, x0, P0, dt, q_std, r_std, b_std):
    x = list(x0)
    P = [row[:] for row in P0]
    Q_pos = 0.25 * dt * dt * q_std * q_std
    Q_vel = q_std * q_std
    e2 = 0.0
    for (r_obs, b_obs), tr in zip(obs, truth):
        px, py, vx, vy = x
        spd = math.hypot(vx, vy)
        drag = 0.04 * spd
        xn = [px + dt * vx, py + dt * vy, vx - dt * drag * vx, vy - dt * drag * vy]
        F = [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]]
        Pn = [[sum(F[i][a] * sum(P[a][b] * F[j][b] for b in range(4)) for a in range(4)) for j in range(4)] for i in range(4)]
        Pn[0][0] += Q_pos; Pn[1][1] += Q_pos; Pn[2][2] += Q_vel; Pn[3][3] += Q_vel
        rng = max(math.hypot(xn[0], xn[1]), 0.5)
        H = [[xn[0] / rng, xn[1] / rng, 0.0, 0.0], [-xn[1] / (rng * rng), xn[0] / (rng * rng), 0.0, 0.0]]
        S = [[r_std * r_std + sum(H[i][a] * sum(Pn[a][b] * H[j][b] for b in range(4)) for a in range(4)) if i == j else sum(H[i][a] * sum(Pn[a][b] * H[j][b] for b in range(4)) for a in range(4)) for j in range(2)] for i in range(2)]
        S[0][0] = r_std * r_std + sum(H[0][a] * sum(Pn[a][b] * H[0][b] for b in range(4)) for a in range(4))
        S[1][1] = b_std * b_std + sum(H[1][a] * sum(Pn[a][b] * H[1][b] for b in range(4)) for a in range(4))
        Si = inv2x2(S)
        PHt = [[sum(Pn[i][b] * H[j][b] for b in range(4)) for j in range(2)] for i in range(4)]
        K = [[sum(PHt[i][k] * Si[k][j] for k in range(2)) for j in range(2)] for i in range(4)]
        innov = [r_obs - rng, wrap_angle(b_obs - math.atan2(xn[1], xn[0]))]
        x = [xn[i] + K[i][0] * innov[0] + K[i][1] * innov[1] for i in range(4)]
        KH = [[sum(K[i][k] * H[k][j] for k in range(2)) for j in range(4)] for i in range(4)]
        P = [[sum(((1.0 if i == a else 0.0) - KH[i][a]) * Pn[a][j] for a in range(4)) for j in range(4)] for i in range(4)]
        e2 += (x[0] - tr[0]) ** 2 + (x[1] - tr[1]) ** 2
    return math.sqrt(e2 / len(truth))


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    steps = int(cfg.get("steps", 70))
    seed = int(cfg.get("seed", 19))
    dt = 0.25
    q_std, r_std, b_std = 0.12, 0.28, 0.035

    rng = random.Random(seed)
    s = [3.5, -2.5, 1.8, 1.4]
    truth, obs = [], []
    for _ in range(steps):
        s = true_dyn(s, dt)
        s[2] += q_std * rng.gauss(0, 1)
        s[3] += q_std * rng.gauss(0, 1)
        truth.append(list(s))
        obs.append((math.hypot(s[0], s[1]) + r_std * rng.gauss(0, 1),
                    wrap_angle(math.atan2(s[1], s[0]) + b_std * rng.gauss(0, 1))))

    # Deliberately large initial position/velocity uncertainty so naive linearization fails badly!
    x0 = [4.8, -1.0, 0.4, 0.2]
    P0 = [[4.0, 0, 0, 0], [0, 4.0, 0, 0], [0, 0, 2.0, 0], [0, 0, 0, 2.0]]

    base_rmse = naive_ekf_rmse(obs, truth, x0, P0, dt, q_std, r_std, b_std)
    est, min_diag = run_nonlinear_filter(obs, x0, P0, dt, q_std, r_std, b_std)

    ok_len = isinstance(est, list) and len(est) == steps
    curve = []
    e2 = 0.0
    if ok_len:
        for e, tr in zip(est, truth):
            d2 = (e[0] - tr[0]) ** 2 + (e[1] - tr[1]) ** 2
            e2 += d2
            curve.append(math.sqrt(d2) + 1e-6)
    rmse = math.sqrt(e2 / steps) if ok_len else 10.0
    gain = base_rmse / max(rmse, 1e-6)
    ok = ok_len and math.isfinite(rmse) and rmse <= 0.35 and min_diag > 0.0 and gain >= 1.5
    if len(curve) < 2:
        curve = [rmse * 2.0 + 1e-6, rmse + 1e-6]
    print(json.dumps({
        "accuracy_passed": ok,
        "rel_residual": rmse,
        "base_rmse": round(base_rmse, 4),
        "min_cov_diag": min_diag,
        "speedup": round(gain, 3),
        "residual_curve": curve,
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "mherb/kalman",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "5f_nonlinear_filter_py",
        "lang": "python",
        "mode": "visual_residual_debug",
        "target_tol": 0.35,
        "starter": {"linalg.py": linalg_py, "points.py": starter_pts, "filter.py": starter_filt, "main.py": starter_main},
        "gold": {"linalg.py": linalg_py, "points.py": gold_pts, "filter.py": gold_filt, "main.py": starter_main},
        "locked_driver": {"main.py": locked_driver},
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("main.py"),
        "public_cases": [num_case([], {"steps": 70, "seed": 19})],
        "private_cases": [
            num_case([], {"steps": 75, "seed": 37}),
            num_case([], {"steps": 80, "seed": 59}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python (standard library only) nonlinear maneuvering-target state estimator accompanied by upstream `mherb/kalman` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `linalg.py`: `cholesky`, `matmul`, `inv2x2`, and `wrap_angle`.\n"
            "- `points.py`: `generate_sample_points(x, P)` returning deterministic weighted state ensembles `(pts, w_mean, w_cov)` capturing exact mean and covariance.\n"
            "- `filter.py`: `run_nonlinear_filter(obs, x0, P0, dt, q_std, r_std, b_std)` tracking a target with quadratic drag + centripetal turn (`a_drag = -0.04 * ||v|| * v`, `a_turn = [-0.52*vy, +0.52*vx]`) from noisy polar range-bearing observations.\n\n"
            "### Baseline & SLA\n"
            "- The starter uses a crude first-order linearized update that diverges under large initial uncertainty and curved dynamics.\n"
            "- Accuracy & Stability SLA: position tracking `RMSE <= 0.35`, `>= 1.5x` RMSE reduction over the naive first-order baseline, and strictly positive-definite covariance (`min_cov_diag > 0`) at all steps."
        ),
        "think_design": "I will implement Cholesky-scaled deterministic `2n+1` weighted sample-point generation in `points.py` and propagate them through RK2 nonlinear dynamics and circular-mean polar measurements with symmetric SPD-preserving covariance updates in `filter.py`.",
        "summary": "Implemented deterministic covariance-preserving ensemble generation in `points.py` and nonlinear state/measurement propagation with symmetric covariance updates in `filter.py`, cutting tracking RMSE by `> 2x` below `0.35`.",
    }


def mine_track5(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_5a_c_wavelib,
        _spec_5b_py_pyunlocbox,
        _spec_5c_go_sigpy,
        _spec_5d_cpp_fse,
        _spec_5e_rust_dsp,
        _spec_5f_py_kalman,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, start=1):
        rec = build_numerical_record(
            sp=fn(),
            track_name=TRACK5_NAME,
            track_tag="t5",
            idx=idx,
            total_in_track=len(builders),
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    return records
