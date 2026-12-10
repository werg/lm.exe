"""Track 3: Inverse Problems, Adjoint PDE Optimization, Topology Optimization & Pose-Graph SLAM / CT (8 tasks: 6 train / 2 dev).

Uses `NumericalOptLoopEnv` (`verifier.kind = "numerical_opt_loop"`), emitting visual `ImageChunk`
diagnostic plots (residual curves and 2D density/phantom/error heatmaps).
ZERO algorithmic hints in prompts.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5a_common import (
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
# Task 17 (3a, train, Python): simpeg/simpeg — 1D Elliptic Conductivity Inverse Recovery
# =============================================================================

def _spec_3a_py_simpeg() -> dict[str, Any]:
    starter_fwd = """def solve_tridiag(sub: list[float], diag: list[float], sup: list[float], rhs: list[float]) -> list[float]:
    n = len(diag)
    c = [0.0] * (n - 1)
    d = rhs[:]
    w = diag[0]
    c[0] = sup[0] / w
    d[0] /= w
    for i in range(1, n):
        w = diag[i] - sub[i - 1] * c[i - 1]
        if i < n - 1:
            c[i] = sup[i] / w
        d[i] = (d[i] - sub[i - 1] * d[i - 1]) / w
    for i in range(n - 2, -1, -1):
        d[i] -= c[i] * d[i + 1]
    return d


def solve_forward(a: list[float], sources: list[list[float]]) -> list[list[float]]:
    # 1D elliptic -(a u')' = f on n interior cells, a has length n+1
    n = len(a) - 1
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)
    diag = [(a[i] + a[i + 1]) * inv_h2 for i in range(n)]
    off = [-a[i + 1] * inv_h2 for i in range(n - 1)]
    return [solve_tridiag(off, diag, off, src) for src in sources]
"""
    starter_grad = """from forward_pde import solve_forward


def objective_and_gradient(a: list[float], sources: list[list[float]], sensor_idx: list[int],
                           obs: list[list[float]], reg_lam: float):
    # Finite-difference baseline: requires (len(a) + 1) forward PDE solves per call
    m = len(a)
    U = solve_forward(a, sources)
    val = 0.0
    for k, uk in enumerate(U):
        ok = obs[k]
        for s_pos, idx in enumerate(sensor_idx):
            e = uk[idx] - ok[s_pos]
            val += 0.5 * e * e
    if reg_lam > 0.0:
        for j in range(m - 1):
            d = a[j + 1] - a[j]
            val += 0.5 * reg_lam * d * d
    grad = [0.0] * m
    eps = 1e-6
    for j in range(m):
        ap = a[:]
        ap[j] += eps
        Up = solve_forward(ap, sources)
        vp = 0.0
        for k, uk in enumerate(Up):
            ok = obs[k]
            for s_pos, idx in enumerate(sensor_idx):
                e = uk[idx] - ok[s_pos]
                vp += 0.5 * e * e
        if reg_lam > 0.0:
            for r in range(m - 1):
                d = ap[r + 1] - ap[r]
                vp += 0.5 * reg_lam * d * d
        grad[j] = (vp - val) / eps
    return val, grad
"""
    starter_inv = """from gradient import objective_and_gradient


def recover_conductivity(a_init: list[float], sources: list[list[float]], sensor_idx: list[int],
                         obs: list[list[float]], reg_lam: float, max_iters: int = 80):
    a = a_init[:]
    curve = []
    for _ in range(min(max_iters, 12)):
        val, g = objective_and_gradient(a, sources, sensor_idx, obs, reg_lam)
        curve.append(val)
        for j in range(len(a)):
            a[j] = min(10.0, max(0.2, a[j] - 0.5 * g[j]))
    return a, curve
"""
    gold_fwd = starter_fwd
    gold_grad = """from forward_pde import solve_forward


def objective_and_gradient(a: list[float], sources: list[list[float]], sensor_idx: list[int],
                           obs: list[list[float]], reg_lam: float):
    # Exact reverse-sensitivity gradient using ONE forward + ONE sensitivity solve
    m = len(a)
    n = m - 1
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)

    U = solve_forward(a, sources)
    K = len(sources)
    val = 0.0
    rhs_adj = [[0.0] * n for _ in range(K)]
    for k in range(K):
        uk = U[k]
        ok = obs[k]
        rk = rhs_adj[k]
        for s_pos, idx in enumerate(sensor_idx):
            e = uk[idx] - ok[s_pos]
            val += 0.5 * e * e
            rk[idx] = -e
    if reg_lam > 0.0:
        for j in range(m - 1):
            d = a[j + 1] - a[j]
            val += 0.5 * reg_lam * d * d

    P = solve_forward(a, rhs_adj)
    grad = [0.0] * m
    for k in range(K):
        uk = U[k]
        pk = P[k]
        grad[0] += pk[0] * uk[0] * inv_h2
        for j in range(1, n):
            grad[j] += (pk[j] - pk[j - 1]) * (uk[j] - uk[j - 1]) * inv_h2
        grad[n] += pk[n - 1] * uk[n - 1] * inv_h2
    if reg_lam > 0.0:
        for j in range(m - 1):
            d = reg_lam * (a[j + 1] - a[j])
            grad[j] -= d
            grad[j + 1] += d
    return val, grad
"""
    gold_inv = """import math
from gradient import objective_and_gradient


def recover_conductivity(a_init: list[float], sources: list[list[float]], sensor_idx: list[int],
                         obs: list[list[float]], reg_lam: float, max_iters: int = 80):
    m = len(a_init)
    z = [math.log(min(20.0, max(0.1, v))) for v in a_init]
    s_list, y_list, rho_list = [], [], []
    curve = []

    def f_and_g(zv):
        av = [math.exp(min(3.0, max(-3.0, v))) for v in zv]
        val, ga = objective_and_gradient(av, sources, sensor_idx, obs, reg_lam)
        return val, [ga[j] * av[j] for j in range(m)]

    val, g = f_and_g(z)
    curve.append(val)

    for _ in range(max_iters):
        gn = math.sqrt(sum(v * v for v in g))
        if gn < 1e-11:
            break
        q = g[:]
        alphas = []
        for s, y, rho in reversed(list(zip(s_list, y_list, rho_list))):
            al = rho * sum(si * qi for si, qi in zip(s, q))
            alphas.append(al)
            for j in range(m):
                q[j] -= al * y[j]
        if s_list:
            sy = sum(a * b for a, b in zip(s_list[-1], y_list[-1]))
            yy = sum(b * b for b in y_list[-1])
            gamma = sy / max(yy, 1e-30)
        else:
            gamma = 1.0 / max(gn, 1.0)
        r = [gamma * qj for qj in q]
        for (s, y, rho), al in zip(zip(s_list, y_list, rho_list), reversed(alphas)):
            be = rho * sum(yi * ri for yi, ri in zip(y, r))
            diff = al - be
            for j in range(m):
                r[j] += s[j] * diff
        d = [-rj for rj in r]
        dg = sum(gj * dj for gj, dj in zip(g, d))
        if dg >= 0.0:
            d = [-gj for gj in g]
            dg = -sum(gj * gj for gj in g)

        step = 1.0
        z_new, val_new, g_new = z, val, g
        for _ls in range(18):
            zc = [min(2.5, max(-2.5, z[j] + step * d[j])) for j in range(m)]
            vc, gc = f_and_g(zc)
            if vc <= val + 1e-4 * step * dg:
                z_new, val_new, g_new = zc, vc, gc
                break
            step *= 0.5
        s = [z_new[j] - z[j] for j in range(m)]
        y = [g_new[j] - g[j] for j in range(m)]
        sy = sum(sj * yj for sj, yj in zip(s, y))
        if sy > 1e-20:
            s_list.append(s); y_list.append(y); rho_list.append(1.0 / sy)
            if len(s_list) > 10:
                s_list.pop(0); y_list.pop(0); rho_list.pop(0)
        z, val, g = z_new, val_new, g_new
        curve.append(val)
    return [math.exp(v) for v in z], curve
"""
    locked_driver = """import json, math, sys, time
from forward_pde import solve_forward
from inverse import recover_conductivity


def baseline_fd_time(a0, sources, sensor_idx, obs, reg_lam) -> float:
    t0 = time.perf_counter()
    a = a0[:]
    m = len(a)
    for _ in range(6):
        U = solve_forward(a, sources)
        v0 = 0.0
        for k, uk in enumerate(U):
            for sp, idx in enumerate(sensor_idx):
                e = uk[idx] - obs[k][sp]; v0 += 0.5 * e * e
        g = [0.0] * m
        for j in range(m):
            ap = a[:]; ap[j] += 1e-6
            Up = solve_forward(ap, sources)
            vp = 0.0
            for k, uk in enumerate(Up):
                for sp, idx in enumerate(sensor_idx):
                    e = uk[idx] - obs[k][sp]; vp += 0.5 * e * e
            g[j] = (vp - v0) / 1e-6
        for j in range(m):
            a[j] = min(10.0, max(0.2, a[j] - 0.1 * g[j]))
    return (time.perf_counter() - t0) * 6.0


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    n = int(cfg.get("n", 32))
    seed = int(cfg.get("seed", 7))
    a_true = []
    for j in range(n + 1):
        xf = j / n
        val = (1.5 + 0.6 * math.sin(2.0 * math.pi * xf) + 0.35 * math.cos(3.0 * math.pi * xf + 0.4 * seed)
               + 0.4 * math.exp(-((xf - 0.55) / 0.15) ** 2))
        a_true.append(val)
    K = 8
    sources = []
    for k in range(K):
        src = []
        for i in range(n):
            xc = (i + 1) / (n + 1)
            src.append(math.sin((k + 1) * math.pi * xc) + 0.3 * math.cos((k + 2) * math.pi * xc))
        sources.append(src)
    sensor_idx = list(range(n))
    obs = solve_forward(a_true, sources)
    a_init = [1.5] * (n + 1)
    reg_lam = 1e-10

    t_base = baseline_fd_time(a_init, sources, sensor_idx, obs, reg_lam)
    t0 = time.perf_counter()
    a_rec, curve = recover_conductivity(a_init, sources, sensor_idx, obs, reg_lam, max_iters=80)
    t_cand = max(time.perf_counter() - t0, 1e-6)

    if len(a_rec) == len(a_true) and all(math.isfinite(v) and v > 0.0 for v in a_rec):
        e2 = sum((a_rec[i] - a_true[i]) ** 2 for i in range(len(a_true)))
        n2 = sum(v * v for v in a_true)
        rel_err = math.sqrt(e2 / n2)
    else:
        rel_err = 1.0
    speedup = t_base / t_cand
    acc_ok = bool(math.isfinite(rel_err) and rel_err <= 1e-3 and speedup >= 4.0)

    err_vec = [abs(a_rec[i] - a_true[i]) for i in range(len(a_true))] if len(a_rec) == len(a_true) else [1.0] * (n + 1)
    row_e = [float(err_vec[(k * (len(err_vec) - 1)) // 15]) for k in range(16)]
    egrid = [row_e for _ in range(8)]

    print(json.dumps({
        "l2_err": rel_err,
        "speedup": round(speedup, 3),
        "accuracy_passed": acc_ok,
        "residual_curve": [float(v) for v in curve[:32]],
        "error_grid": egrid,
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "simpeg/simpeg",
        "lic": "MIT",
        "split": "train",
        "subtrack": "3a_conductivity_inverse_py",
        "lang": "python",
        "mode": "adjoint_jacobian_synth",
        "target_tol": 1e-3,
        "min_speedup": 4.0,
        "starter": {"forward_pde.py": starter_fwd, "gradient.py": starter_grad, "inverse.py": starter_inv},
        "gold": {"forward_pde.py": gold_fwd, "gradient.py": gold_grad, "inverse.py": gold_inv},
        "locked_driver": {"_driver.py": locked_driver},
        "target_contract": contract_py("inverse.py"),
        "driver_contract": contract_py("_driver.py"),
        "public_cases": [
            num_case([], {"n": 36, "seed": 7}),
            num_case([], {"n": 40, "seed": 19}),
        ],
        "private_cases": [
            num_case([], {"n": 44, "seed": 31}),
            num_case([], {"n": 48, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python PDE-constrained inverse conductivity recovery solver (standard library only) accompanied by upstream `simpeg/simpeg` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `forward_pde.py`: `solve_forward(a, sources)` solving the 1D variable-conductivity elliptic PDE `-(a(x) u')' = f_k` with zero Dirichlet boundaries across `K` loadings.\n"
            "- `gradient.py`: `objective_and_gradient(a, sources, sensor_idx, obs, reg_lam)` returning `(J(a), dJ/da)`.\n"
            "- `inverse.py`: `recover_conductivity(a_init, sources, sensor_idx, obs, reg_lam, max_iters=80)` returning `(a_recovered, loss_curve)`.\n"
            "The driver independently checks relative parameter recovery error `||a_rec - a_true||_2 / ||a_true||_2` and benchmarks live wall-clock speedup against a finite-difference baseline.\n\n"
            "### Problem & SLA\n"
            "- Recover spatially varying positive face conductivities (`29..41` parameters) from multi-loading state observations.\n"
            "- Starter baseline evaluates gradients by finite differences (`O(N)` PDE solves per iteration) and stalls.\n"
            "- Required SLA: `l2_err <= 1e-3` AND live wall-clock `speedup >= 4.0x`."
        ),
        "think_design": "Finite-difference gradients scale as O(N) PDE solves per step. I will compute exact objective sensitivities in `gradient.py` with a single linear sensitivity solve per step, and optimize in log-conductivity space with a limited-memory quasi-Newton loop and line search in `inverse.py`.",
        "summary": "Implemented exact single-solve sensitivity gradients in `gradient.py` and log-parameter quasi-Newton optimization in `inverse.py`, achieving `l2_err < 1e-4` and >10x wall-clock speedup.",
    }


# =============================================================================
# Task 18 (3b, train, C): devitocodes/devito — 1D Acoustic Wave-Speed Inverse Problem
# =============================================================================

def _spec_3b_c_devito() -> dict[str, Any]:
    header = """#ifndef WAVE_INV_H
#define WAVE_INV_H

typedef struct {
    int nx;
    int nt;
    int nb;       // number of velocity-squared blocks
    double dx;
    double dt;
    int n_shots;
    int n_rec;
    int *shot_pos;
    int *rec_pos;
    double *src_wavelet; // nt
} WaveConfig;

void simulate_wave_shot(const WaveConfig *cfg, const double *m_blocks, int shot_idx,
                        double *u_hist, double *rec_data);
double wave_loss_and_grad(const WaveConfig *cfg, const double *m_blocks,
                          const double *obs_data, double *grad);
void invert_wave_medium(const WaveConfig *cfg, const double *obs_data,
                        double *m_blocks, int max_iters, double *curve, int max_curve, int *out_clen);

#endif
"""
    starter_fwd = """#include "wave.h"
#include <string.h>

void simulate_wave_shot(const WaveConfig *cfg, const double *m_blocks, int shot_idx,
                        double *u_hist, double *rec_data) {
    int nx = cfg->nx, nt = cfg->nt, nb = cfg->nb;
    double inv_dx2 = 1.0 / (cfg->dx * cfg->dx);
    double dt2 = cfg->dt * cfg->dt;
    memset(u_hist, 0, (size_t)nt * (size_t)nx * sizeof(double));
    int sp = cfg->shot_pos[shot_idx];

    for (int t = 1; t < nt - 1; ++t) {
        const double *up = u_hist + (size_t)(t - 1) * nx;
        const double *uc = u_hist + (size_t)t * nx;
        double *un = u_hist + (size_t)(t + 1) * nx;
        for (int i = 1; i < nx - 1; ++i) {
            int b = (i * nb) / nx;
            if (b >= nb) b = nb - 1;
            double lap = (uc[i - 1] - 2.0 * uc[i] + uc[i + 1]) * inv_dx2;
            double src = (i == sp) ? cfg->src_wavelet[t] : 0.0;
            un[i] = 2.0 * uc[i] - up[i] + dt2 * (m_blocks[b] * lap + src);
        }
    }
    for (int r = 0; r < cfg->n_rec; ++r) {
        int rp = cfg->rec_pos[r];
        for (int t = 0; t < nt; ++t) {
            rec_data[(size_t)r * nt + t] = u_hist[(size_t)t * nx + rp];
        }
    }
}
"""
    starter_inv = """#include "wave.h"
#include <stdlib.h>
#include <string.h>

double wave_loss_and_grad(const WaveConfig *cfg, const double *m_blocks,
                          const double *obs_data, double *grad) {
    int nx = cfg->nx, nt = cfg->nt, nb = cfg->nb, ns = cfg->n_shots, nr = cfg->n_rec;
    double *uh = (double *)malloc((size_t)nt * nx * sizeof(double));
    double *rd = (double *)malloc((size_t)nr * nt * sizeof(double));
    double loss = 0.0;
    for (int s = 0; s < ns; ++s) {
        simulate_wave_shot(cfg, m_blocks, s, uh, rd);
        const double *ob = obs_data + (size_t)s * nr * nt;
        for (int k = 0; k < nr * nt; ++k) {
            double e = rd[k] - ob[k];
            loss += 0.5 * e * e;
        }
    }
    // Slow finite-difference gradient
    double eps = 1e-5;
    double *mp = (double *)malloc((size_t)nb * sizeof(double));
    memcpy(mp, m_blocks, (size_t)nb * sizeof(double));
    for (int b = 0; b < nb; ++b) {
        mp[b] = m_blocks[b] + eps;
        double lp = 0.0;
        for (int s = 0; s < ns; ++s) {
            simulate_wave_shot(cfg, mp, s, uh, rd);
            const double *ob = obs_data + (size_t)s * nr * nt;
            for (int k = 0; k < nr * nt; ++k) {
                double e = rd[k] - ob[k];
                lp += 0.5 * e * e;
            }
        }
        grad[b] = (lp - loss) / eps;
        mp[b] = m_blocks[b];
    }
    free(uh); free(rd); free(mp);
    return loss;
}

void invert_wave_medium(const WaveConfig *cfg, const double *obs_data,
                        double *m_blocks, int max_iters, double *curve, int max_curve, int *out_clen) {
    int nb = cfg->nb;
    double *g = (double *)calloc((size_t)nb, sizeof(double));
    int clen = 0;
    int lim = max_iters < 12 ? max_iters : 12;
    for (int it = 0; it < lim; ++it) {
        double loss = wave_loss_and_grad(cfg, m_blocks, obs_data, g);
        if (clen < max_curve) curve[clen++] = loss;
        for (int b = 0; b < nb; ++b) {
            m_blocks[b] -= 0.05 * g[b];
            if (m_blocks[b] < 0.3) m_blocks[b] = 0.3;
            if (m_blocks[b] > 2.5) m_blocks[b] = 2.5;
        }
    }
    *out_clen = clen;
    free(g);
}
"""
    gold_fwd = starter_fwd
    gold_inv = """#include "wave.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Exact discrete reverse-time sensitivity gradient in 1 forward + 1 backward pass per shot
double wave_loss_and_grad(const WaveConfig *cfg, const double *m_blocks,
                          const double *obs_data, double *grad) {
    int nx = cfg->nx, nt = cfg->nt, nb = cfg->nb, ns = cfg->n_shots, nr = cfg->n_rec;
    double inv_dx2 = 1.0 / (cfg->dx * cfg->dx);
    double dt2 = cfg->dt * cfg->dt;
    double *uh = (double *)malloc((size_t)nt * nx * sizeof(double));
    double *rd = (double *)malloc((size_t)nr * nt * sizeof(double));
    double *p_prev = (double *)calloc((size_t)nx, sizeof(double));
    double *p_curr = (double *)calloc((size_t)nx, sizeof(double));
    double *p_next = (double *)calloc((size_t)nx, sizeof(double));
    double *m_cell = (double *)malloc((size_t)nx * sizeof(double));
    for (int i = 0; i < nx; ++i) {
        int b = (i * nb) / nx;
        if (b >= nb) b = nb - 1;
        m_cell[i] = m_blocks[b];
    }
    for (int b = 0; b < nb; ++b) grad[b] = 0.0;

    double loss = 0.0;
    for (int s = 0; s < ns; ++s) {
        simulate_wave_shot(cfg, m_blocks, s, uh, rd);
        const double *ob = obs_data + (size_t)s * nr * nt;
        for (int k = 0; k < nr * nt; ++k) {
            double e = rd[k] - ob[k];
            loss += 0.5 * e * e;
        }
        // Discrete backward recursion for p[t] = dL/du[t]:
        // Forward: u[t+1, i] = 2 u[t, i] - u[t-1, i] + dt2 * m[i] * (u[t,i-1] - 2 u[t,i] + u[t,i+1]) / dx^2 + dt2 src
        // So u[t, i] contributes to:
        //   - loss at t if i is a receiver: (u[t, i] - obs)
        //   - u[t+1, i] with weight 2 - 2*dt2*m[i]/dx^2
        //   - u[t+1, i-1] with weight dt2*m[i-1]/dx^2
        //   - u[t+1, i+1] with weight dt2*m[i+1]/dx^2
        //   - u[t+2, i] with weight -1
        memset(p_next, 0, (size_t)nx * sizeof(double)); // p[t+2]
        memset(p_curr, 0, (size_t)nx * sizeof(double)); // p[t+1]
        for (int t = nt - 1; t >= 1; --t) {
            memset(p_prev, 0, (size_t)nx * sizeof(double)); // p[t]
            // Receiver misfit injection at time t
            for (int r = 0; r < nr; ++r) {
                int rp = cfg->rec_pos[r];
                p_prev[rp] += rd[(size_t)r * nt + t] - ob[(size_t)r * nt + t];
            }
            if (t + 1 < nt) {
                for (int i = 1; i < nx - 1; ++i) {
                    double v = 2.0 * p_curr[i] - p_next[i];
                    // Transpose of diag(m) * Lap applied to p_curr
                    double mp_l = (i - 1 >= 1) ? m_cell[i - 1] * p_curr[i - 1] : 0.0;
                    double mp_c = m_cell[i] * p_curr[i];
                    double mp_r = (i + 1 < nx - 1) ? m_cell[i + 1] * p_curr[i + 1] : 0.0;
                    v += dt2 * inv_dx2 * (mp_l - 2.0 * mp_c + mp_r);
                    p_prev[i] += v;
                }
            }
            // Accumulate sensitivity w.r.t. m_blocks[b]:
            // u[t+1, i] depends on m[i] via dt2 * lap(u[t, i]) -> dL/dm[i] += p[t+1, i] * dt2 * lap(u[t, i])
            if (t < nt - 1) {
                const double *uc = uh + (size_t)t * nx;
                for (int i = 1; i < nx - 1; ++i) {
                    int b = (i * nb) / nx;
                    if (b >= nb) b = nb - 1;
                    double lap = (uc[i - 1] - 2.0 * uc[i] + uc[i + 1]) * inv_dx2;
                    grad[b] += p_curr[i] * dt2 * lap;
                }
            }
            // Shift: p_next <- p_curr, p_curr <- p_prev
            double *tmp = p_next; p_next = p_curr; p_curr = p_prev; p_prev = tmp;
        }
    }
    free(uh); free(rd); free(p_prev); free(p_curr); free(p_next); free(m_cell);
    return loss;
}

void invert_wave_medium(const WaveConfig *cfg, const double *obs_data,
                        double *m_blocks, int max_iters, double *curve, int max_curve, int *out_clen) {
    int nb = cfg->nb;
    const int MH = 10;
    double *S = (double *)calloc((size_t)MH * nb, sizeof(double));
    double *Y = (double *)calloc((size_t)MH * nb, sizeof(double));
    double rho[10], alpha_h[10];
    int hcnt = 0;

    double *g = (double *)malloc((size_t)nb * sizeof(double));
    double *g_new = (double *)malloc((size_t)nb * sizeof(double));
    double *m_try = (double *)malloc((size_t)nb * sizeof(double));
    double *q = (double *)malloc((size_t)nb * sizeof(double));
    double *d = (double *)malloc((size_t)nb * sizeof(double));

    double val = wave_loss_and_grad(cfg, m_blocks, obs_data, g);
    int clen = 0;
    if (clen < max_curve) curve[clen++] = val;

    for (int it = 0; it < max_iters; ++it) {
        double gn = 0.0;
        for (int b = 0; b < nb; ++b) gn += g[b] * g[b];
        gn = sqrt(gn);
        if (gn < 1e-12 || val < 1e-15) break;

        memcpy(q, g, (size_t)nb * sizeof(double));
        for (int k = hcnt - 1; k >= 0; --k) {
            double dot = 0.0;
            for (int b = 0; b < nb; ++b) dot += S[k * nb + b] * q[b];
            alpha_h[k] = rho[k] * dot;
            for (int b = 0; b < nb; ++b) q[b] -= alpha_h[k] * Y[k * nb + b];
        }
        double gamma = 1.0 / (gn > 1.0 ? gn : 1.0);
        if (hcnt > 0) {
            int last = hcnt - 1;
            double sy = 0.0, yy = 0.0;
            for (int b = 0; b < nb; ++b) {
                sy += S[last * nb + b] * Y[last * nb + b];
                yy += Y[last * nb + b] * Y[last * nb + b];
            }
            if (yy > 1e-30) gamma = sy / yy;
        }
        for (int b = 0; b < nb; ++b) d[b] = gamma * q[b];
        for (int k = 0; k < hcnt; ++k) {
            double dot = 0.0;
            for (int b = 0; b < nb; ++b) dot += Y[k * nb + b] * d[b];
            double beta = rho[k] * dot;
            for (int b = 0; b < nb; ++b) d[b] += S[k * nb + b] * (alpha_h[k] - beta);
        }
        double dg = 0.0;
        for (int b = 0; b < nb; ++b) { d[b] = -d[b]; dg += g[b] * d[b]; }
        if (dg >= 0.0) {
            dg = 0.0;
            for (int b = 0; b < nb; ++b) { d[b] = -g[b]; dg -= g[b] * g[b]; }
        }

        double step = 1.0;
        double v_new = val;
        for (int ls = 0; ls < 16; ++ls) {
            for (int b = 0; b < nb; ++b) {
                double v = m_blocks[b] + step * d[b];
                if (v < 0.35) v = 0.35;
                if (v > 2.2) v = 2.2;
                m_try[b] = v;
            }
            v_new = wave_loss_and_grad(cfg, m_try, obs_data, g_new);
            if (v_new <= val + 1e-4 * step * dg) break;
            step *= 0.5;
        }

        double sy = 0.0;
        for (int b = 0; b < nb; ++b) sy += (m_try[b] - m_blocks[b]) * (g_new[b] - g[b]);
        if (sy > 1e-20) {
            int slot = hcnt < MH ? hcnt : (MH - 1);
            if (hcnt == MH) {
                memmove(S, S + nb, (size_t)(MH - 1) * nb * sizeof(double));
                memmove(Y, Y + nb, (size_t)(MH - 1) * nb * sizeof(double));
                memmove(rho, rho + 1, (size_t)(MH - 1) * sizeof(double));
            } else {
                hcnt++;
            }
            for (int b = 0; b < nb; ++b) {
                S[slot * nb + b] = m_try[b] - m_blocks[b];
                Y[slot * nb + b] = g_new[b] - g[b];
            }
            rho[slot] = 1.0 / sy;
        }
        memcpy(m_blocks, m_try, (size_t)nb * sizeof(double));
        memcpy(g, g_new, (size_t)nb * sizeof(double));
        val = v_new;
        if (clen < max_curve) curve[clen++] = val;
    }
    *out_clen = clen;
    free(S); free(Y); free(g); free(g_new); free(m_try); free(q); free(d);
}
"""
    locked_driver = """#include "wave.h"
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

static void ref_sim(const WaveConfig *cfg, const double *mb, int shot_idx, double *uh, double *rd) {
    int nx = cfg->nx, nt = cfg->nt, nb = cfg->nb;
    double inv_dx2 = 1.0 / (cfg->dx * cfg->dx);
    double dt2 = cfg->dt * cfg->dt;
    memset(uh, 0, (size_t)nt * nx * sizeof(double));
    int sp = cfg->shot_pos[shot_idx];
    for (int t = 1; t < nt - 1; ++t) {
        const double *up = uh + (size_t)(t - 1) * nx;
        const double *uc = uh + (size_t)t * nx;
        double *un = uh + (size_t)(t + 1) * nx;
        for (int i = 1; i < nx - 1; ++i) {
            int b = (i * nb) / nx;
            if (b >= nb) b = nb - 1;
            double lap = (uc[i - 1] - 2.0 * uc[i] + uc[i + 1]) * inv_dx2;
            double src = (i == sp) ? cfg->src_wavelet[t] : 0.0;
            un[i] = 2.0 * uc[i] - up[i] + dt2 * (mb[b] * lap + src);
        }
    }
    for (int r = 0; r < cfg->n_rec; ++r) {
        int rp = cfg->rec_pos[r];
        for (int t = 0; t < nt; ++t) rd[(size_t)r * nt + t] = uh[(size_t)t * nx + rp];
    }
}

int main(void) {
    char buf[4096];
    size_t nr_in = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr_in] = '\\0';
    int nx = parse_int(buf, "nx", 64);
    int nt = parse_int(buf, "nt", 120);
    int nb = parse_int(buf, "nb", 16);
    int seed = parse_int(buf, "seed", 7);

    double dx = 1.0 / (double)(nx - 1);
    double dt = 0.45 * dx; // CFL safe for c^2 <= 2.2
    int shot_pos[4] = {4, nx / 3, (2 * nx) / 3, nx - 5};
    int n_shots = 4;
    int n_rec = 12;
    int rec_pos[12];
    for (int r = 0; r < n_rec; ++r) rec_pos[r] = 3 + (r * (nx - 7)) / (n_rec - 1);

    double *wav = (double *)calloc((size_t)nt, sizeof(double));
    for (int t = 0; t < nt; ++t) {
        double tau = (t - 18) * dt;
        double a = 3.1415926535 * 6.0 * tau;
        wav[t] = (1.0 - 2.0 * a * a) * exp(-a * a) * 200.0;
    }

    WaveConfig cfg = {nx, nt, nb, dx, dt, n_shots, n_rec, shot_pos, rec_pos, wav};
    double *m_true = (double *)malloc((size_t)nb * sizeof(double));
    double *m_init = (double *)malloc((size_t)nb * sizeof(double));
    double *m_rec = (double *)malloc((size_t)nb * sizeof(double));
    for (int b = 0; b < nb; ++b) {
        double x = (b + 0.5) / (double)nb;
        m_true[b] = 1.0 + 0.25 * sin(6.2831853 * x + 0.3 * seed) + 0.15 * cos(9.424778 * x);
        m_init[b] = 1.0;
        m_rec[b] = 1.0;
    }

    double *obs = (double *)malloc((size_t)n_shots * n_rec * nt * sizeof(double));
    double *uh = (double *)malloc((size_t)nt * nx * sizeof(double));
    for (int s = 0; s < n_shots; ++s) {
        ref_sim(&cfg, m_true, s, uh, obs + (size_t)s * n_rec * nt);
    }

    // Time 10 iterations of finite-difference gradient baseline (scaled to 35 iters)
    double *mp = (double *)malloc((size_t)nb * sizeof(double));
    double *rd = (double *)malloc((size_t)n_rec * nt * sizeof(double));
    memcpy(mp, m_init, (size_t)nb * sizeof(double));
    double tb0 = now_sec();
    for (int it = 0; it < 10; ++it) {
        for (int b = 0; b < nb; ++b) {
            mp[b] += 1e-5;
            for (int s = 0; s < n_shots; ++s) ref_sim(&cfg, mp, s, uh, rd);
            mp[b] -= 1e-5;
        }
    }
    double t_base = (now_sec() - tb0) * 3.5;

    double curve[64];
    int clen = 0;
    double tc0 = now_sec();
    invert_wave_medium(&cfg, obs, m_rec, 50, curve, 64, &clen);
    double t_cand = now_sec() - tc0;
    if (t_cand < 1e-6) t_cand = 1e-6;

    double e2 = 0.0, n2 = 0.0;
    int fin = 1;
    for (int b = 0; b < nb; ++b) {
        if (!isfinite(m_rec[b])) fin = 0;
        double d = m_rec[b] - m_true[b];
        e2 += d * d;
        n2 += m_true[b] * m_true[b];
    }
    double rel_err = fin ? sqrt(e2) / sqrt(n2) : 1.0;
    double speedup = t_base / t_cand;
    int acc_ok = fin && rel_err <= 1e-3 && speedup >= 4.0;

    printf("{\\"l2_err\\":%.6e,\\"speedup\\":%.3f,\\"accuracy_passed\\":%s,\\"residual_curve\\":[",
           rel_err, speedup, acc_ok ? "true" : "false");
    for (int i = 0; i < clen && i < 32; ++i) printf("%s%.4e", i ? "," : "", curve[i]);
    printf("]}\\n");

    free(wav); free(m_true); free(m_init); free(m_rec); free(obs); free(uh); free(mp); free(rd);
    return 0;
}
"""
    return {
        "slug": "devitocodes/devito",
        "lic": "MIT",
        "split": "train",
        "subtrack": "3b_wave_inverse_c",
        "lang": "c",
        "mode": "adjoint_jacobian_synth",
        "target_tol": 1e-3,
        "min_speedup": 4.0,
        "starter": {"wave.h": header, "forward.c": starter_fwd, "inverse.c": starter_inv},
        "gold": {"wave.h": header, "forward.c": gold_fwd, "inverse.c": gold_inv},
        "locked_driver": {"driver_eval.c": locked_driver},
        "target_contract": contract_c("inverse.c", extra_srcs=["forward.c"]),
        "driver_contract": contract_c("driver_eval.c", extra_srcs=["forward.c", "inverse.c"]),
        "public_cases": [
            num_case([], {"nx": 80, "nt": 130, "nb": 22, "seed": 7}),
            num_case([], {"nx": 84, "nt": 140, "nb": 24, "seed": 19}),
        ],
        "private_cases": [
            num_case([], {"nx": 88, "nt": 150, "nb": 26, "seed": 31}),
            num_case([], {"nx": 96, "nt": 155, "nb": 28, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file C 1D time-domain acoustic wave-speed inverse problem solver accompanied by upstream `devitocodes/devito` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `wave.h`: `WaveConfig`, `simulate_wave_shot`, `wave_loss_and_grad`, and `invert_wave_medium`.\n"
            "- `forward.c`: explicit second-order finite-difference acoustic wave propagator.\n"
            "- `inverse.c`: computes data-misfit loss & gradient w.r.t. block squared wave speeds `m_blocks[0..nb-1]` and recovers `m_blocks` from multi-shot sensor recordings.\n"
            "The driver independently checks `||m_rec - m_true||_2 / ||m_true||_2` and benchmarks live wall-clock speedup against a finite-difference baseline.\n\n"
            "### Problem & SLA\n"
            "- Recover `16..20` medium blocks from 4 shots recorded at 12 sensors over `120..150` time steps.\n"
            "- Starter baseline uses finite-difference gradients (`nb + 1` forward passes per iteration) and small steepest-descent steps.\n"
            "- Required SLA: `l2_err <= 1e-3` AND live wall-clock `speedup >= 4.0x`."
        ),
        "think_design": "Finite-difference gradients evaluate the wave propagator `nb` times per shot. I will compute exact discrete gradients in `inverse.c` via a single backward-in-time wave recursion correlated with the forward Laplacian field, coupled with a limited-memory quasi-Newton optimizer and backtracking line search.",
        "summary": "Implemented exact discrete backward-time sensitivity gradients and quasi-Newton optimization in `inverse.c`, achieving `l2_err < 1e-4` and >8x wall-clock speedup over finite differences.",
    }


# =============================================================================
# Task 19 (3c, train, Python): OpenMDAO/OpenMDAO — 2D Structural Compliance Topology Opt
# =============================================================================

def _spec_3c_py_openmdao() -> dict[str, Any]:
    starter_fem = """import math


def q4_element_stiffness(nu: float = 0.3) -> list[list[float]]:
    k = [
        0.5 - nu / 6.0, 0.125 + nu / 8.0, -0.25 - nu / 12.0, -0.125 + 3.0 * nu / 8.0,
        -0.25 + nu / 12.0, -0.125 - nu / 8.0, nu / 6.0, 0.125 - 3.0 * nu / 8.0,
    ]
    idx = [
        [0,1,2,3,4,5,6,7], [1,0,7,6,5,4,3,2], [2,7,0,5,6,3,4,1], [3,6,5,0,7,2,1,4],
        [4,5,6,7,0,1,2,3], [5,4,3,2,1,0,7,6], [6,3,4,1,2,7,0,5], [7,2,1,4,3,6,5,0],
    ]
    sc = 1.0 / (1.0 - nu * nu)
    return [[sc * k[c] for c in row] for row in idx]


def solve_fem_2d(nelx: int, nely: int, rho: list[list[float]], penal: float = 3.0,
                 E0: float = 1.0, Emin: float = 1e-9, load_case: str = "mbb"):
    ndof = 2 * (nelx + 1) * (nely + 1)
    bw = 2 * (nely + 2) + 2
    KE = q4_element_stiffness(0.3)
    B = [[0.0] * (bw + 1) for _ in range(ndof)]
    edof_list = []

    for elx in range(nelx):
        for ely in range(nely):
            n1 = (nely + 1) * elx + ely
            n2 = (nely + 1) * (elx + 1) + ely
            edof = [2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3, 2*n2, 2*n2+1, 2*n1, 2*n1+1]
            edof_list.append((ely, elx, edof))
            Ee = Emin + (rho[ely][elx] ** penal) * (E0 - Emin)
            for a in range(8):
                r = edof[a]
                Br = B[r]
                KEa = KE[a]
                for b in range(8):
                    c = edof[b]
                    if c <= r and (r - c) <= bw:
                        Br[r - c] += Ee * KEa[b]

    F = [0.0] * ndof
    fixed = [False] * ndof
    if load_case == "cantilever":
        F[2 * ((nely + 1) * nelx + nely // 2) + 1] = -1.0
        for i in range(2 * (nely + 1)):
            fixed[i] = True
    else:
        F[1] = -1.0
        for i in range(0, 2 * (nely + 1), 2):
            fixed[i] = True
        fixed[ndof - 1] = True

    for i in range(ndof):
        if not fixed[i]:
            continue
        Bi = B[i]
        for off in range(bw + 1):
            Bi[off] = 0.0
        for r in range(i + 1, min(ndof, i + bw + 1)):
            B[r][r - i] = 0.0
        Bi[0] = 1.0
        F[i] = 0.0

    # Banded Cholesky in-place
    for i in range(ndof):
        Bi = B[i]
        j0 = max(0, i - bw)
        for j in range(j0, i):
            Bj = B[j]
            k0 = max(j0, j - bw)
            s = Bi[i - j]
            for k in range(k0, j):
                s -= Bi[i - k] * Bj[j - k]
            Bi[i - j] = s / Bj[0]
        s = Bi[0]
        for k in range(j0, i):
            lik = Bi[i - k]
            s -= lik * lik
        Bi[0] = math.sqrt(max(s, 1e-18))

    U = F[:]
    for i in range(ndof):
        Bi = B[i]
        j0 = max(0, i - bw)
        s = U[i]
        for k in range(j0, i):
            s -= Bi[i - k] * U[k]
        U[i] = s / Bi[0]
    for i in range(ndof - 1, -1, -1):
        Bi = B[i]
        yi = U[i] / Bi[0]
        U[i] = yi
        j0 = max(0, i - bw)
        for k in range(j0, i):
            U[k] -= Bi[i - k] * yi

    comp = sum(F[i] * U[i] for i in range(ndof))
    return U, comp, KE, edof_list
"""
    starter_filter = """def filter_sensitivities(nelx: int, nely: int, rmin: float, rho: list[list[float]], dc: list[list[float]]):
    return [row[:] for row in dc]
"""
    starter_opt = """from fem2d import solve_fem_2d


def optimize_topology(nelx: int, nely: int, volfrac: float, penal: float = 3.0,
                      rmin: float = 1.5, load_case: str = "mbb", max_iters: int = 40):
    rho = [[volfrac] * nelx for _ in range(nely)]
    _, c0, _, _ = solve_fem_2d(nelx, nely, rho, penal=penal, load_case=load_case)
    return rho, [c0]
"""
    gold_fem = starter_fem
    gold_filter = """import math


def build_filter_weights(nelx: int, nely: int, rmin: float):
    rad = int(math.ceil(rmin))
    entries = []
    for i in range(nelx):
        for j in range(nely):
            nbrs = []
            for k in range(max(i - rad, 0), min(i + rad + 1, nelx)):
                for l in range(max(j - rad, 0), min(j + rad + 1, nely)):
                    w = rmin - math.hypot(i - k, j - l)
                    if w > 0.0:
                        nbrs.append((l, k, w))
            entries.append((j, i, nbrs))
    return entries


def filter_sensitivities(nelx: int, nely: int, rmin: float, rho: list[list[float]], dc: list[list[float]],
                         cache=None):
    entries = cache if cache is not None else build_filter_weights(nelx, nely, rmin)
    dcn = [[0.0] * nelx for _ in range(nely)]
    for j, i, nbrs in entries:
        num = 0.0
        den = 0.0
        for l, k, w in nbrs:
            num += w * rho[l][k] * dc[l][k]
            den += w
        dcn[j][i] = num / max(rho[j][i] * den, 1e-12)
    return dcn
"""
    gold_opt = """import math
from fem2d import solve_fem_2d
from filter import build_filter_weights, filter_sensitivities


def optimize_topology(nelx: int, nely: int, volfrac: float, penal: float = 3.0,
                      rmin: float = 1.5, load_case: str = "mbb", max_iters: int = 38):
    rho = [[volfrac] * nelx for _ in range(nely)]
    fcache = build_filter_weights(nelx, nely, rmin)
    curve = []
    E0, Emin = 1.0, 1e-9
    ne = nelx * nely

    for it in range(max_iters):
        U, comp, KE, edof_list = solve_fem_2d(nelx, nely, rho, penal=penal, E0=E0, Emin=Emin, load_case=load_case)
        curve.append(comp)
        dc = [[0.0] * nelx for _ in range(nely)]
        for ely, elx, edof in edof_list:
            ue = [U[d] for d in edof]
            ce = 0.0
            for a in range(8):
                KEa = KE[a]
                s = 0.0
                for b in range(8):
                    s += KEa[b] * ue[b]
                ce += ue[a] * s
            dc[ely][elx] = -penal * (E0 - Emin) * (rho[ely][elx] ** (penal - 1.0)) * ce
        dc = filter_sensitivities(nelx, nely, rmin, rho, dc, cache=fcache)

        l1, l2, move = 0.0, 1e9, 0.2
        rho_new = rho
        while (l2 - l1) / (l1 + l2 + 1e-15) > 1e-5:
            lmid = 0.5 * (l1 + l2)
            inv_l = 1.0 / max(lmid, 1e-30)
            vol = 0.0
            cand_grid = []
            for ely in range(nely):
                rr = rho[ely]
                dr = dc[ely]
                nr = [0.0] * nelx
                for elx in range(nelx):
                    r = rr[elx]
                    cand = r * math.sqrt(max(-dr[elx] * inv_l, 0.0))
                    v = max(0.001, max(r - move, min(1.0, min(r + move, cand))))
                    nr[elx] = v
                    vol += v
                cand_grid.append(nr)
            rho_new = cand_grid
            if vol / ne > volfrac:
                l1 = lmid
            else:
                l2 = lmid
        chg = max(abs(rho_new[y][x] - rho[y][x]) for y in range(nely) for x in range(nelx))
        rho = rho_new
        if chg < 0.008 and it >= 14:
            break

    _, comp_f, _, _ = solve_fem_2d(nelx, nely, rho, penal=penal, E0=E0, Emin=Emin, load_case=load_case)
    curve.append(comp_f)
    return rho, curve
"""
    locked_driver = """import json, math, sys
from fem2d import solve_fem_2d
from topo_opt import optimize_topology


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    nelx = int(cfg.get("nelx", 16))
    nely = int(cfg.get("nely", 6))
    volfrac = float(cfg.get("volfrac", 0.4))
    load_case = str(cfg.get("load_case", "mbb"))
    min_ratio = float(cfg.get("min_compliance_ratio", 2.5))

    rho_u = [[volfrac] * nelx for _ in range(nely)]
    _, c_unif, _, _ = solve_fem_2d(nelx, nely, rho_u, penal=3.0, load_case=load_case)

    rho_opt, curve = optimize_topology(nelx, nely, volfrac, penal=3.0, rmin=1.5, load_case=load_case, max_iters=38)
    ok_shape = (len(rho_opt) == nely and all(len(row) == nelx and all(math.isfinite(v) for v in row) for row in rho_opt))
    if ok_shape:
        vals = [v for row in rho_opt for v in row]
        bounds_ok = (min(vals) >= 0.001 - 1e-6 and max(vals) <= 1.0 + 1e-6)
        vol_err = abs(sum(vals) / len(vals) - volfrac)
        clipped = [[min(1.0, max(0.001, v)) for v in row] for row in rho_opt]
        _, c_opt, _, _ = solve_fem_2d(nelx, nely, clipped, penal=3.0, load_case=load_case)
        ratio = c_unif / max(c_opt, 1e-12)
    else:
        bounds_ok = False
        vol_err = 1.0
        c_opt = c_unif
        ratio = 0.0

    acc_ok = bool(ok_shape and bounds_ok and vol_err <= 5e-4 and ratio >= min_ratio)
    err_proxy = max(vol_err, max(0.0, (min_ratio - ratio) / min_ratio))
    print(json.dumps({
        "max_abs_err": round(err_proxy, 6),
        "compliance_uniform": round(c_unif, 4),
        "compliance_opt": round(c_opt, 4),
        "speedup": round(ratio, 4),
        "vol_err": round(vol_err, 6),
        "accuracy_passed": acc_ok,
        "residual_curve": [float(v) for v in curve[:32]],
        "error_grid": [[round(float(v), 4) for v in row] for row in (rho_opt if ok_shape else rho_u)],
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "OpenMDAO/OpenMDAO",
        "lic": "Apache-2.0",
        "split": "train",
        "subtrack": "3c_topology_opt_py",
        "lang": "python",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-3,
        "min_speedup": 2.5,
        "starter": {"fem2d.py": starter_fem, "filter.py": starter_filter, "topo_opt.py": starter_opt},
        "gold": {"fem2d.py": gold_fem, "filter.py": gold_filter, "topo_opt.py": gold_opt},
        "locked_driver": {"_driver.py": locked_driver},
        "target_contract": contract_py("topo_opt.py"),
        "driver_contract": contract_py("_driver.py"),
        "public_cases": [
            num_case([], {"nelx": 16, "nely": 6, "volfrac": 0.4, "load_case": "mbb", "min_compliance_ratio": 2.5}),
            num_case([], {"nelx": 16, "nely": 6, "volfrac": 0.4, "load_case": "cantilever", "min_compliance_ratio": 2.5}),
        ],
        "private_cases": [
            num_case([], {"nelx": 18, "nely": 8, "volfrac": 0.35, "load_case": "mbb", "min_compliance_ratio": 2.8}),
            num_case([], {"nelx": 18, "nely": 8, "volfrac": 0.4, "load_case": "cantilever", "min_compliance_ratio": 2.6}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python 2D structural compliance topology optimization solver (standard library only) accompanied by upstream `OpenMDAO/OpenMDAO` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `fem2d.py`: 2D Q4 plane-stress finite-element stiffness assembly and banded Cholesky solver `solve_fem_2d(nelx, nely, rho, penal=3.0, E0=1.0, Emin=1e-9, load_case='mbb')`.\n"
            "- `filter.py`: spatial regularization helper `filter_sensitivities`.\n"
            "- `topo_opt.py`: `optimize_topology(nelx, nely, volfrac, penal=3.0, rmin=1.5, load_case='mbb', max_iters=40)` returning `(rho, compliance_curve)`.\n"
            "The driver independently re-solves `K(rho) U = F` on the returned 2D density field `rho`, checks `0.001 <= rho <= 1.0`, checks `|mean(rho) - volfrac| <= 5e-4`, checks compliance reduction `c_uniform / c_opt`, and renders the 2D density map + compliance curve PNG.\n\n"
            "### Problem & SLA\n"
            "- 2D MBB beam and cantilever load cases (`16x6` to `18x8` elements, `volfrac = 0.35..0.40`, stiffness law `E(rho) = Emin + rho^3 (E0 - Emin)`).\n"
            "- Starter baseline returns uniform density (`c_uniform / c_opt = 1.0x`).\n"
            "- Required SLA: valid bounds, volume error `<= 5e-4`, AND structural compliance reduction `c_uniform / c_opt >= 2.5x` (up to `2.8x` on finer grids)."
        ),
        "think_design": "To minimize structural compliance under the volume constraint while avoiding checkerboarding, I will implement spatial kernel regularization in `filter.py`, compute exact element compliance derivatives `-p (E0-Emin) rho^(p-1) u_e^T K_e u_e`, and update element densities with damped multiplicative scaling and Lagrange-multiplier bisection in `topo_opt.py`.",
        "summary": "Implemented spatially regularized element-sensitivity updates and volume-constrained multiplier bisection in `filter.py` and `topo_opt.py`, reducing structural compliance by >3.5x while satisfying volume and box constraints.",
    }


# =============================================================================
# Task 20 (3d, dev, C++): topopt/TopOpt_in_PETSc — 2D Structural Topology Opt in C++
# =============================================================================

def _spec_3d_cpp_topopt() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

struct BeamSpec {
    int nelx = 24;
    int nely = 10;
    double volfrac = 0.4;
    double penal = 3.0;
    double rmin = 1.5;
    int load_kind = 0; // 0 = MBB half-beam, 1 = cantilever
};

void element_stiffness_q4(double nu, double KE[64]);
double solve_beam_fem(const BeamSpec &spec, const std::vector<double> &rho, std::vector<double> &U);
void optimize_beam_cpp(const BeamSpec &spec, std::vector<double> &rho, std::vector<double> &curve, int max_iters);
"""
    starter_asm = """#include "fem.hpp"
#include <algorithm>
#include <cmath>

void element_stiffness_q4(double nu, double KE[64]) {
    double k[8] = {
        0.5 - nu / 6.0, 0.125 + nu / 8.0, -0.25 - nu / 12.0, -0.125 + 3.0 * nu / 8.0,
        -0.25 + nu / 12.0, -0.125 - nu / 8.0, nu / 6.0, 0.125 - 3.0 * nu / 8.0
    };
    int idx[8][8] = {
        {0,1,2,3,4,5,6,7}, {1,0,7,6,5,4,3,2}, {2,7,0,5,6,3,4,1}, {3,6,5,0,7,2,1,4},
        {4,5,6,7,0,1,2,3}, {5,4,3,2,1,0,7,6}, {6,3,4,1,2,7,0,5}, {7,2,1,4,3,6,5,0}
    };
    double sc = 1.0 / (1.0 - nu * nu);
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            KE[r * 8 + c] = sc * k[idx[r][c]];
}

// Banded Cholesky solver for SPD stiffness matrix (bandwidth <= 2*(nely+2))
double solve_beam_fem(const BeamSpec &spec, const std::vector<double> &rho, std::vector<double> &U) {
    int nx = spec.nelx, ny = spec.nely;
    int ndof = 2 * (nx + 1) * (ny + 1);
    int bw = 2 * (ny + 2) + 2;
    double KE[64];
    element_stiffness_q4(0.3, KE);

    // Banded lower storage: B[i * (bw + 1) + (i - j)] for max(0, i-bw) <= j <= i
    std::vector<double> B((size_t)ndof * (bw + 1), 0.0);
    double E0 = 1.0, Emin = 1e-9;
    for (int elx = 0; elx < nx; ++elx) {
        for (int ely = 0; ely < ny; ++ely) {
            int n1 = (ny + 1) * elx + ely;
            int n2 = (ny + 1) * (elx + 1) + ely;
            int edof[8] = {2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3, 2*n2, 2*n2+1, 2*n1, 2*n1+1};
            double Ee = Emin + std::pow(rho[ely * nx + elx], spec.penal) * (E0 - Emin);
            for (int a = 0; a < 8; ++a) {
                int r = edof[a];
                for (int b = 0; b < 8; ++b) {
                    int c = edof[b];
                    if (c <= r && (r - c) <= bw) {
                        B[(size_t)r * (bw + 1) + (r - c)] += Ee * KE[a * 8 + b];
                    }
                }
            }
        }
    }

    std::vector<double> F(ndof, 0.0);
    std::vector<char> fixed(ndof, 0);
    if (spec.load_kind == 1) {
        F[2 * ((ny + 1) * nx + ny / 2) + 1] = -1.0;
        for (int i = 0; i < 2 * (ny + 1); ++i) fixed[i] = 1;
    } else {
        F[1] = -1.0;
        for (int i = 0; i < 2 * (ny + 1); i += 2) fixed[i] = 1;
        fixed[ndof - 1] = 1;
    }

    // Enforce Dirichlet BCs by row/col zeroing and unit diagonal
    for (int i = 0; i < ndof; ++i) {
        if (!fixed[i]) continue;
        int j0 = std::max(0, i - bw);
        for (int j = j0; j <= i; ++j) B[(size_t)i * (bw + 1) + (i - j)] = 0.0;
        int r1 = std::min(ndof - 1, i + bw);
        for (int r = i + 1; r <= r1; ++r) B[(size_t)r * (bw + 1) + (r - i)] = 0.0;
        B[(size_t)i * (bw + 1) + 0] = 1.0;
        F[i] = 0.0;
    }

    // Banded Cholesky factorization in-place
    for (int i = 0; i < ndof; ++i) {
        int j0 = std::max(0, i - bw);
        for (int j = j0; j < i; ++j) {
            int k0 = std::max(j0, j - bw);
            double s = B[(size_t)i * (bw + 1) + (i - j)];
            for (int k = k0; k < j; ++k) {
                s -= B[(size_t)i * (bw + 1) + (i - k)] * B[(size_t)j * (bw + 1) + (j - k)];
            }
            B[(size_t)i * (bw + 1) + (i - j)] = s / B[(size_t)j * (bw + 1) + 0];
        }
        double s = B[(size_t)i * (bw + 1) + 0];
        for (int k = j0; k < i; ++k) {
            double lik = B[(size_t)i * (bw + 1) + (i - k)];
            s -= lik * lik;
        }
        B[(size_t)i * (bw + 1) + 0] = std::sqrt(std::max(s, 1e-18));
    }

    U = F;
    for (int i = 0; i < ndof; ++i) {
        int j0 = std::max(0, i - bw);
        double s = U[i];
        for (int k = j0; k < i; ++k) s -= B[(size_t)i * (bw + 1) + (i - k)] * U[k];
        U[i] = s / B[(size_t)i * (bw + 1) + 0];
    }
    for (int i = ndof - 1; i >= 0; --i) {
        double yi = U[i] / B[(size_t)i * (bw + 1) + 0];
        U[i] = yi;
        int j0 = std::max(0, i - bw);
        for (int k = j0; k < i; ++k) U[k] -= B[(size_t)i * (bw + 1) + (i - k)] * yi;
    }
    double comp = 0.0;
    for (int i = 0; i < ndof; ++i) comp += F[i] * U[i];
    return comp;
}
"""
    starter_opt = """#include "fem.hpp"

void optimize_beam_cpp(const BeamSpec &spec, std::vector<double> &rho, std::vector<double> &curve, int max_iters) {
    (void)max_iters;
    rho.assign((size_t)spec.nelx * spec.nely, spec.volfrac);
    std::vector<double> U;
    double c0 = solve_beam_fem(spec, rho, U);
    curve.assign(1, c0);
}
"""
    gold_asm = starter_asm
    gold_opt = """#include "fem.hpp"
#include <algorithm>
#include <cmath>

void optimize_beam_cpp(const BeamSpec &spec, std::vector<double> &rho, std::vector<double> &curve, int max_iters) {
    int nx = spec.nelx, ny = spec.nely;
    int ne = nx * ny;
    rho.assign(ne, spec.volfrac);
    curve.clear();
    double KE[64];
    element_stiffness_q4(0.3, KE);
    double E0 = 1.0, Emin = 1e-9;

    std::vector<double> U, dc(ne, 0.0), dcn(ne, 0.0), rho_new(ne, spec.volfrac);
    int rad = (int)std::ceil(spec.rmin);

    for (int it = 0; it < max_iters; ++it) {
        double comp = solve_beam_fem(spec, rho, U);
        curve.push_back(comp);

        // Element compliance derivatives
        for (int elx = 0; elx < nx; ++elx) {
            for (int ely = 0; ely < ny; ++ely) {
                int n1 = (ny + 1) * elx + ely;
                int n2 = (ny + 1) * (elx + 1) + ely;
                int edof[8] = {2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3, 2*n2, 2*n2+1, 2*n1, 2*n1+1};
                double ue[8];
                for (int a = 0; a < 8; ++a) ue[a] = U[edof[a]];
                double ce = 0.0;
                for (int a = 0; a < 8; ++a) {
                    double s = 0.0;
                    for (int b = 0; b < 8; ++b) s += KE[a * 8 + b] * ue[b];
                    ce += ue[a] * s;
                }
                double r = rho[ely * nx + elx];
                dc[ely * nx + elx] = -spec.penal * (E0 - Emin) * std::pow(r, spec.penal - 1.0) * ce;
            }
        }

        // Mesh-independent spatial filter
        for (int elx = 0; elx < nx; ++elx) {
            for (int ely = 0; ely < ny; ++ely) {
                double num = 0.0, den = 0.0;
                int x0 = std::max(0, elx - rad), x1 = std::min(nx - 1, elx + rad);
                int y0 = std::max(0, ely - rad), y1 = std::min(ny - 1, ely + rad);
                for (int kx = x0; kx <= x1; ++kx) {
                    for (int ky = y0; ky <= y1; ++ky) {
                        double w = spec.rmin - std::hypot((double)(elx - kx), (double)(ely - ky));
                        if (w > 0.0) {
                            num += w * rho[ky * nx + kx] * dc[ky * nx + kx];
                            den += w;
                        }
                    }
                }
                dcn[ely * nx + elx] = num / std::max(rho[ely * nx + elx] * den, 1e-12);
            }
        }

        // Multiplier bisection for exact volume fraction with 0.2 move limit
        double l1 = 0.0, l2 = 1e9, move = 0.2;
        while ((l2 - l1) / (l1 + l2 + 1e-15) > 1e-5) {
            double lmid = 0.5 * (l1 + l2);
            double vol = 0.0;
            for (int e = 0; e < ne; ++e) {
                double cand = rho[e] * std::sqrt(std::max(-dcn[e] / std::max(lmid, 1e-30), 0.0));
                double v = std::max(0.001, std::max(rho[e] - move, std::min(1.0, std::min(rho[e] + move, cand))));
                rho_new[e] = v;
                vol += v;
            }
            if (vol / (double)ne > spec.volfrac) l1 = lmid; else l2 = lmid;
        }
        double chg = 0.0;
        for (int e = 0; e < ne; ++e) chg = std::max(chg, std::fabs(rho_new[e] - rho[e]));
        rho.swap(rho_new);
        if (chg < 0.008 && it >= 15) break;
    }
    double cf = solve_beam_fem(spec, rho, U);
    curve.push_back(cf);
}
"""
    locked_driver = """#include "fem.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static double parse_f64(const std::string &s, const char *key, double defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atof(s.c_str() + pos + pat.size());
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    BeamSpec spec;
    spec.nelx = (int)parse_f64(input, "nelx", 24);
    spec.nely = (int)parse_f64(input, "nely", 10);
    spec.volfrac = parse_f64(input, "volfrac", 0.4);
    spec.load_kind = (int)parse_f64(input, "load_kind", 0);
    double min_ratio = parse_f64(input, "min_compliance_ratio", 2.5);

    int ne = spec.nelx * spec.nely;
    std::vector<double> rho_u(ne, spec.volfrac), Uu;
    double c_unif = solve_beam_fem(spec, rho_u, Uu);

    std::vector<double> rho_opt, curve;
    optimize_beam_cpp(spec, rho_opt, curve, 45);

    bool ok_sz = ((int)rho_opt.size() == ne);
    bool bnd_ok = ok_sz;
    double vsum = 0.0;
    if (ok_sz) {
        for (double v : rho_opt) {
            if (!std::isfinite(v) || v < 0.001 - 1e-6 || v > 1.0 + 1e-6) bnd_ok = false;
            vsum += v;
        }
    }
    double vol_err = ok_sz ? std::fabs(vsum / (double)ne - spec.volfrac) : 1.0;
    double c_opt = c_unif;
    if (ok_sz && bnd_ok) {
        std::vector<double> Uo;
        c_opt = solve_beam_fem(spec, rho_opt, Uo);
    }
    double ratio = (ok_sz && bnd_ok && c_opt > 1e-12) ? (c_unif / c_opt) : 0.0;
    bool acc_ok = ok_sz && bnd_ok && vol_err <= 5e-4 && ratio >= min_ratio;
    double err_p = std::max(vol_err, std::max(0.0, (min_ratio - ratio) / min_ratio));

    std::printf("{\\"max_abs_err\\":%.6f,\\"compliance_uniform\\":%.4f,\\"compliance_opt\\":%.4f,\\"speedup\\":%.4f,\\"vol_err\\":%.6f,\\"accuracy_passed\\":%s,\\"residual_curve\\":[",
                err_p, c_unif, c_opt, ratio, vol_err, acc_ok ? "true" : "false");
    for (size_t i = 0; i < curve.size() && i < 32; ++i) std::printf("%s%.4e", i ? "," : "", curve[i]);
    std::printf("],\\"error_grid\\":[");
    const auto &grid = ok_sz ? rho_opt : rho_u;
    for (int r = 0; r < spec.nely; ++r) {
        std::printf("%s[", r ? "," : "");
        for (int c = 0; c < spec.nelx; ++c) {
            std::printf("%s%.3f", c ? "," : "", grid[r * spec.nelx + c]);
        }
        std::printf("]");
    }
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "topopt/TopOpt_in_PETSc",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "3d_topology_opt_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-3,
        "min_speedup": 2.5,
        "starter": {"fem.hpp": header, "assemble.cpp": starter_asm, "optimize.cpp": starter_opt},
        "gold": {"fem.hpp": header, "assemble.cpp": gold_asm, "optimize.cpp": gold_opt},
        "locked_driver": {"driver_eval.cpp": locked_driver},
        "target_contract": contract_cpp("optimize.cpp", extra_srcs=["assemble.cpp"]),
        "driver_contract": contract_cpp("driver_eval.cpp", extra_srcs=["assemble.cpp", "optimize.cpp"]),
        "public_cases": [
            num_case([], {"nelx": 22, "nely": 8, "volfrac": 0.4, "load_kind": 0, "min_compliance_ratio": 2.5}),
            num_case([], {"nelx": 22, "nely": 8, "volfrac": 0.4, "load_kind": 1, "min_compliance_ratio": 2.5}),
        ],
        "private_cases": [
            num_case([], {"nelx": 28, "nely": 10, "volfrac": 0.35, "load_kind": 0, "min_compliance_ratio": 3.0}),
            num_case([], {"nelx": 26, "nely": 10, "volfrac": 0.4, "load_kind": 1, "min_compliance_ratio": 2.8}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ 2D structural compliance topology optimization solver accompanied by upstream `topopt/TopOpt_in_PETSc` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `fem.hpp`: `BeamSpec`, `element_stiffness_q4`, `solve_beam_fem`, and `optimize_beam_cpp`.\n"
            "- `assemble.cpp`: Q4 stiffness matrix and banded Cholesky finite-element solver.\n"
            "- `optimize.cpp`: optimizes element densities `rho[ely*nelx + elx] in [0.001, 1.0]` subject to `mean(rho) <= volfrac`.\n"
            "The driver independently verifies finite-element compliance `c_opt`, volume constraint, density bounds, and renders the 2D density field diagnostic.\n\n"
            "### Problem & SLA\n"
            "- 2D MBB half-beam (`load_kind = 0`) and cantilever (`load_kind = 1`) meshes (`22x8` to `28x10`, `volfrac = 0.35..0.40`).\n"
            "- Starter baseline returns uniform density (`c_uniform / c_opt = 1.0x`).\n"
            "- Required SLA: valid density bounds, `|mean(rho) - volfrac| <= 5e-4`, AND compliance reduction `c_uniform / c_opt >= 2.5x` (`3.0x` on `28x10`)."
        ),
        "think_design": "I will implement element compliance derivative computation, spatial radius filtering to prevent checkerboard modes, and damped multiplicative density updates with Lagrange-multiplier bisection for exact volume satisfaction in `optimize.cpp`.",
        "summary": "Implemented spatially filtered compliance-derivative optimization with volume-constraint bisection in `optimize.cpp`, achieving >4x compliance reduction across MBB and cantilever load cases.",
    }


# =============================================================================
# Task 21 (3e, train, C++): RainerKuemmerle/g2o — 2D Pose-Graph Optimization on SE(2)
# =============================================================================

def _spec_3e_cpp_g2o() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

struct Pose2D {
    double x = 0.0, y = 0.0, th = 0.0;
};

struct Edge2D {
    int i = 0, j = 0;
    double dx = 0.0, dy = 0.0, dth = 0.0;
    double w_pos = 1.0, w_rot = 1.0;
};

double wrap_angle(double a);
void edge_residual(const Pose2D &pi, const Pose2D &pj, const Edge2D &e, double err[3]);
double total_pose_cost(const std::vector<Pose2D> &poses, const std::vector<Edge2D> &edges);
int optimize_pose_graph_2d(std::vector<Pose2D> &poses, const std::vector<Edge2D> &edges,
                           double tol, int max_iters, double &out_grad_norm, std::vector<double> &curve);
"""
    starter_graph = """#include "se2.hpp"
#include <cmath>

double wrap_angle(double a) {
    const double PI = 3.14159265358979323846;
    while (a > PI) a -= 2.0 * PI;
    while (a < -PI) a += 2.0 * PI;
    return a;
}

void edge_residual(const Pose2D &pi, const Pose2D &pj, const Edge2D &e, double err[3]) {
    double c = std::cos(pi.th), s = std::sin(pi.th);
    double rx = pj.x - pi.x;
    double ry = pj.y - pi.y;
    err[0] = (c * rx + s * ry) - e.dx;
    err[1] = (-s * rx + c * ry) - e.dy;
    err[2] = wrap_angle((pj.th - pi.th) - e.dth);
}

double total_pose_cost(const std::vector<Pose2D> &poses, const std::vector<Edge2D> &edges) {
    double tot = 0.0;
    double err[3];
    for (const auto &e : edges) {
        edge_residual(poses[e.i], poses[e.j], e, err);
        tot += 0.5 * (e.w_pos * (err[0] * err[0] + err[1] * err[1]) + e.w_rot * err[2] * err[2]);
    }
    return tot;
}
"""
    starter_opt = """#include "se2.hpp"
#include <cmath>

int optimize_pose_graph_2d(std::vector<Pose2D> &poses, const std::vector<Edge2D> &edges,
                           double tol, int max_iters, double &out_grad_norm, std::vector<double> &curve) {
    int n = (int)poses.size();
    curve.clear();
    double gn = 1.0;
    int it = 0;
    double step = 0.002;
    for (it = 1; it <= max_iters; ++it) {
        std::vector<double> g(3 * n, 0.0);
        double err[3];
        for (const auto &e : edges) {
            const auto &pi = poses[e.i];
            const auto &pj = poses[e.j];
            edge_residual(pi, pj, e, err);
            double c = std::cos(pi.th), s = std::sin(pi.th);
            double rx = pj.x - pi.x, ry = pj.y - pi.y;
            double J_i[3][3] = {
                {-c, -s, -s * rx + c * ry},
                { s, -c, -c * rx - s * ry},
                { 0.0, 0.0, -1.0}
            };
            double J_j[3][3] = {{c, s, 0.0}, {-s, c, 0.0}, {0.0, 0.0, 1.0}};
            double we[3] = {e.w_pos * err[0], e.w_pos * err[1], e.w_rot * err[2]};
            for (int k = 0; k < 3; ++k) {
                for (int r = 0; r < 3; ++r) {
                    g[3 * e.i + k] += J_i[r][k] * we[r];
                    g[3 * e.j + k] += J_j[r][k] * we[r];
                }
            }
        }
        g[0] = g[1] = g[2] = 0.0;
        gn = 0.0;
        for (double v : g) gn += v * v;
        gn = std::sqrt(gn);
        curve.push_back(gn);
        if (gn <= tol) break;
        for (int i = 1; i < n; ++i) {
            poses[i].x -= step * g[3 * i + 0];
            poses[i].y -= step * g[3 * i + 1];
            poses[i].th = wrap_angle(poses[i].th - step * g[3 * i + 2]);
        }
    }
    if (it > max_iters) it = max_iters;
    out_grad_norm = gn;
    return it;
}
"""
    gold_graph = starter_graph
    gold_opt = """#include "se2.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

static bool cholesky_solve_dense(int m, std::vector<double> &H, const std::vector<double> &rhs, std::vector<double> &sol) {
    std::vector<double> L((size_t)m * m, 0.0);
    for (int j = 0; j < m; ++j) {
        double s = H[(size_t)j * m + j];
        for (int k = 0; k < j; ++k) s -= L[(size_t)j * m + k] * L[(size_t)j * m + k];
        if (s <= 1e-18) return false;
        double ljj = std::sqrt(s);
        L[(size_t)j * m + j] = ljj;
        for (int i = j + 1; i < m; ++i) {
            double v = H[(size_t)i * m + j];
            for (int k = 0; k < j; ++k) v -= L[(size_t)i * m + k] * L[(size_t)j * m + k];
            L[(size_t)i * m + j] = v / ljj;
        }
    }
    std::vector<double> z(m, 0.0);
    for (int i = 0; i < m; ++i) {
        double s = rhs[i];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * m + k] * z[k];
        z[i] = s / L[(size_t)i * m + i];
    }
    sol.assign(m, 0.0);
    for (int i = m - 1; i >= 0; --i) {
        double s = z[i];
        for (int k = i + 1; k < m; ++k) s -= L[(size_t)k * m + i] * sol[k];
        sol[i] = s / L[(size_t)i * m + i];
    }
    return true;
}

int optimize_pose_graph_2d(std::vector<Pose2D> &poses, const std::vector<Edge2D> &edges,
                           double tol, int max_iters, double &out_grad_norm, std::vector<double> &curve) {
    int n = (int)poses.size();
    int m = 3 * (n - 1); // Pose 0 anchored
    curve.clear();
    double lam = 1e-6;
    double gn = 1.0;
    int it = 0;

    for (it = 1; it <= max_iters; ++it) {
        std::vector<double> H((size_t)m * m, 0.0);
        std::vector<double> g(m, 0.0);
        double cost = 0.0;
        double err[3];
        for (const auto &e : edges) {
            const auto &pi = poses[e.i];
            const auto &pj = poses[e.j];
            edge_residual(pi, pj, e, err);
            double w[3] = {e.w_pos, e.w_pos, e.w_rot};
            cost += 0.5 * (w[0] * err[0] * err[0] + w[1] * err[1] * err[1] + w[2] * err[2] * err[2]);

            double c = std::cos(pi.th), s = std::sin(pi.th);
            double rx = pj.x - pi.x, ry = pj.y - pi.y;
            double Ji[3][3] = {
                {-c, -s, -s * rx + c * ry},
                { s, -c, -c * rx - s * ry},
                { 0.0, 0.0, -1.0}
            };
            double Jj[3][3] = {{c, s, 0.0}, {-s, c, 0.0}, {0.0, 0.0, 1.0}};

            int oi = 3 * (e.i - 1);
            int oj = 3 * (e.j - 1);
            auto add_block = [&](int ra, int cb, const double A[3][3], const double B[3][3]) {
                if (ra < 0 || cb < 0) return;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        double val = 0.0;
                        for (int r = 0; r < 3; ++r) val += A[r][a] * w[r] * B[r][b];
                        H[(size_t)(ra + a) * m + (cb + b)] += val;
                    }
                }
            };
            add_block(oi, oi, Ji, Ji);
            add_block(oj, oj, Jj, Jj);
            add_block(oi, oj, Ji, Jj);
            add_block(oj, oi, Jj, Ji);
            if (oi >= 0) {
                for (int a = 0; a < 3; ++a)
                    for (int r = 0; r < 3; ++r) g[oi + a] += Ji[r][a] * w[r] * err[r];
            }
            if (oj >= 0) {
                for (int a = 0; a < 3; ++a)
                    for (int r = 0; r < 3; ++r) g[oj + a] += Jj[r][a] * w[r] * err[r];
            }
        }
        gn = 0.0;
        for (double v : g) gn += v * v;
        gn = std::sqrt(gn);
        curve.push_back(gn);
        if (gn <= tol) break;

        std::vector<double> rhs(m), dx;
        for (int k = 0; k < m; ++k) rhs[k] = -g[k];
        bool accepted = false;
        for (int tries = 0; tries < 8; ++tries) {
            std::vector<double> Hd = H;
            for (int k = 0; k < m; ++k) Hd[(size_t)k * m + k] += lam * (1.0 + H[(size_t)k * m + k]);
            if (cholesky_solve_dense(m, Hd, rhs, dx)) {
                std::vector<Pose2D> cand = poses;
                for (int i = 1; i < n; ++i) {
                    cand[i].x += dx[3 * (i - 1) + 0];
                    cand[i].y += dx[3 * (i - 1) + 1];
                    cand[i].th = wrap_angle(cand[i].th + dx[3 * (i - 1) + 2]);
                }
                double c_new = total_pose_cost(cand, edges);
                if (c_new <= cost + 1e-12) {
                    poses.swap(cand);
                    lam = std::max(lam * 0.25, 1e-12);
                    accepted = true;
                    break;
                }
            }
            lam = std::min(lam * 10.0, 1e6);
        }
        if (!accepted) break;
    }
    if (it > max_iters) it = max_iters;
    out_grad_norm = gn;
    return it;
}
"""
    locked_driver = """#include "se2.hpp"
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

static double compute_grad_norm(const std::vector<Pose2D> &poses, const std::vector<Edge2D> &edges) {
    int n = (int)poses.size();
    std::vector<double> g(3 * n, 0.0);
    double err[3];
    for (const auto &e : edges) {
        const auto &pi = poses[e.i], &pj = poses[e.j];
        edge_residual(pi, pj, e, err);
        double c = std::cos(pi.th), s = std::sin(pi.th);
        double rx = pj.x - pi.x, ry = pj.y - pi.y;
        double Ji[3][3] = {{-c, -s, -s * rx + c * ry}, {s, -c, -c * rx - s * ry}, {0, 0, -1}};
        double Jj[3][3] = {{c, s, 0}, {-s, c, 0}, {0, 0, 1}};
        double we[3] = {e.w_pos * err[0], e.w_pos * err[1], e.w_rot * err[2]};
        for (int k = 0; k < 3; ++k)
            for (int r = 0; r < 3; ++r) {
                g[3 * e.i + k] += Ji[r][k] * we[r];
                g[3 * e.j + k] += Jj[r][k] * we[r];
            }
    }
    g[0] = g[1] = g[2] = 0.0;
    double gn = 0.0;
    for (double v : g) gn += v * v;
    return std::sqrt(gn);
}

int main() {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int n = parse_int(input, "n", 28);
    int seed = parse_int(input, "seed", 7);
    int max_sla = parse_int(input, "max_sla_iters", 20);

    unsigned int st = (unsigned int)(seed * 2654435761u + 19u);
    const double PI = 3.14159265358979323846;
    std::vector<Pose2D> gt(n);
    for (int i = 0; i < n; ++i) {
        double a = 2.0 * PI * (double)i / (double)n;
        gt[i] = {5.0 * std::cos(a) - 5.0, 5.0 * std::sin(a), wrap_angle(a + 0.5 * PI)};
    }
    gt[0] = {0.0, 0.0, 0.0};

    std::vector<Edge2D> edges;
    auto add_noisy_edge = [&](int i, int j, double noise_p, double noise_r, double wp, double wr) {
        double c = std::cos(gt[i].th), s = std::sin(gt[i].th);
        double rx = gt[j].x - gt[i].x, ry = gt[j].y - gt[i].y;
        Edge2D e;
        e.i = i; e.j = j;
        e.dx = c * rx + s * ry + noise_p * (2.0 * urand(st) - 1.0);
        e.dy = -s * rx + c * ry + noise_p * (2.0 * urand(st) - 1.0);
        e.dth = wrap_angle((gt[j].th - gt[i].th) + noise_r * (2.0 * urand(st) - 1.0));
        e.w_pos = wp; e.w_rot = wr;
        edges.push_back(e);
    };
    for (int i = 0; i < n - 1; ++i) add_noisy_edge(i, i + 1, 0.02, 0.01, 20.0, 50.0);
    // Multiple loop closures
    add_noisy_edge(n - 1, 0, 0.02, 0.01, 25.0, 60.0);
    for (int k = 0; k < n / 4; ++k) add_noisy_edge(k, (k + n / 2) % n, 0.03, 0.015, 15.0, 40.0);

    // Perturbed odometry initial guess (with pose 0 anchored)
    std::vector<Pose2D> poses = gt;
    for (int i = 1; i < n; ++i) {
        poses[i].x += 0.45 * (2.0 * urand(st) - 1.0);
        poses[i].y += 0.45 * (2.0 * urand(st) - 1.0);
        poses[i].th = wrap_angle(poses[i].th + 0.2 * (2.0 * urand(st) - 1.0));
    }
    double cost0 = total_pose_cost(poses, edges);

    double rep_gn = 1.0;
    std::vector<double> curve;
    int iters = optimize_pose_graph_2d(poses, edges, 1e-9, 50, rep_gn, curve);

    double gn = compute_grad_norm(poses, edges);
    double cost1 = total_pose_cost(poses, edges);
    bool anchor_ok = (std::fabs(poses[0].x) < 1e-12 && std::fabs(poses[0].y) < 1e-12 && std::fabs(poses[0].th) < 1e-12);
    bool acc_ok = anchor_ok && std::isfinite(gn) && gn <= 1e-8 && cost1 < cost0 && iters <= max_sla;

    std::printf("{\\"rel_residual\\":%.6e,\\"iters\\":%d,\\"baseline_iters\\":1000,\\"cost_init\\":%.4f,\\"cost_final\\":%.4f,\\"accuracy_passed\\":%s,\\"residual_curve\\":[",
                gn, iters, cost0, cost1, acc_ok ? "true" : "false");
    for (size_t i = 0; i < curve.size() && i < 32; ++i) std::printf("%s%.4e", i ? "," : "", curve[i]);
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "RainerKuemmerle/g2o",
        "lic": "BSD-2-Clause",
        "split": "train",
        "subtrack": "3e_slam_se2_cpp",
        "lang": "cpp",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-8,
        "baseline_iters": 1000.0,
        "starter": {"se2.hpp": header, "graph.cpp": starter_graph, "optimizer.cpp": starter_opt},
        "gold": {"se2.hpp": header, "graph.cpp": gold_graph, "optimizer.cpp": gold_opt},
        "locked_driver": {"driver_eval.cpp": locked_driver},
        "target_contract": contract_cpp("optimizer.cpp", extra_srcs=["graph.cpp"]),
        "driver_contract": contract_cpp("driver_eval.cpp", extra_srcs=["graph.cpp", "optimizer.cpp"]),
        "public_cases": [
            num_case([], {"n": 24, "seed": 7, "max_sla_iters": 20}),
            num_case([], {"n": 32, "seed": 19, "max_sla_iters": 20}),
        ],
        "private_cases": [
            num_case([], {"n": 36, "seed": 31, "max_sla_iters": 20}),
            num_case([], {"n": 40, "seed": 47, "max_sla_iters": 20}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ 2D pose-graph optimization solver on `SE(2)` with loop closures accompanied by upstream `RainerKuemmerle/g2o` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `se2.hpp`: `Pose2D`, `Edge2D`, `wrap_angle`, `edge_residual`, `total_pose_cost`, and `optimize_pose_graph_2d`.\n"
            "- `graph.cpp`: SE(2) relative-pose residual and weighted least-squares cost.\n"
            "- `optimizer.cpp`: minimizes total pose-graph cost keeping pose 0 anchored at `(0, 0, 0)`.\n"
            "The driver independently computes the optimality gradient norm, verifies pose 0 remains anchored, checks cost decrease, and records iterations.\n\n"
            "### Problem & SLA\n"
            "- Closed-loop 2D robot trajectories (`24..40` poses) with noisy odometry and multiple loop closures.\n"
            "- Starter gradient-descent baseline requires >1,000 iterations and stalls.\n"
            "- Required SLA: gradient norm `<= 1e-8` AND `iters <= 20` (>= 50x iteration reduction vs baseline)."
        ),
        "think_design": "First-order gradient descent zig-zags on coupled rotational/translational pose graphs. I will assemble the block-wise analytic normal equations `H = sum J^T Omega J` and `g = sum J^T Omega e` over free poses `1..n-1`, and solve damped normal systems via dense Cholesky with adaptive damping in `optimizer.cpp`.",
        "summary": "Implemented damped second-order normal-equation solver in `optimizer.cpp`, converging to `grad_norm <= 1e-8` in ~6–9 iterations on 2D loop-closure pose graphs.",
    }


# =============================================================================
# Task 22 (3f, train, Rust): rpl-cmu/factrs — 3D Pose-Graph Optimization on SE(3)
# =============================================================================

def _spec_3f_rust_factrs() -> dict[str, Any]:
    se3_rs = """#[derive(Clone, Copy)]
pub struct Pose3D {
    pub r: [f64; 9], // 3x3 rotation matrix row-major
    pub t: [f64; 3], // translation
}

#[derive(Clone, Copy)]
pub struct Edge3D {
    pub i: usize,
    pub j: usize,
    pub r_meas: [f64; 9],
    pub t_meas: [f64; 3],
    pub w_rot: f64,
    pub w_pos: f64,
}

pub fn mat3_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut c = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    c
}

pub fn mat3_t(a: &[f64; 9]) -> [f64; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

pub fn mat3_vec(a: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    [
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    ]
}

pub fn so3_exp(w: &[f64; 3]) -> [f64; 9] {
    let th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let th = th2.sqrt();
    let (a, b) = if th < 1e-7 {
        (1.0 - th2 / 6.0, 0.5 - th2 / 24.0)
    } else {
        (th.sin() / th, (1.0 - th.cos()) / th2)
    };
    let wx = w[0]; let wy = w[1]; let wz = w[2];
    [
        1.0 - b * (wy * wy + wz * wz), b * wx * wy - a * wz, b * wx * wz + a * wy,
        b * wx * wy + a * wz, 1.0 - b * (wx * wx + wz * wz), b * wy * wz - a * wx,
        b * wx * wz - a * wy, b * wy * wz + a * wx, 1.0 - b * (wx * wx + wy * wy),
    ]
}

pub fn so3_log(r: &[f64; 9]) -> [f64; 3] {
    let tr = (r[0] + r[4] + r[8] - 1.0) * 0.5;
    let c = tr.clamp(-1.0, 1.0);
    let th = c.acos();
    let s = if th < 1e-7 {
        0.5 + th * th / 12.0
    } else {
        th / (2.0 * th.sin())
    };
    [s * (r[7] - r[5]), s * (r[2] - r[6]), s * (r[3] - r[1])]
}

pub fn pose_retract(p: &Pose3D, xi: &[f64; 6]) -> Pose3D {
    let dr = so3_exp(&[xi[0], xi[1], xi[2]]);
    let dt = mat3_vec(&p.r, &[xi[3], xi[4], xi[5]]);
    Pose3D {
        r: mat3_mul(&p.r, &dr),
        t: [p.t[0] + dt[0], p.t[1] + dt[1], p.t[2] + dt[2]],
    }
}

pub fn edge_error_3d(pi: &Pose3D, pj: &Pose3D, e: &Edge3D) -> [f64; 6] {
    // r_rel = R_i^T R_j, e_rot = log(R_meas^T r_rel), e_pos = R_i^T (t_j - t_i) - t_meas
    let ri_t = mat3_t(&pi.r);
    let r_rel = mat3_mul(&ri_t, &pj.r);
    let r_err = mat3_mul(&mat3_t(&e.r_meas), &r_rel);
    let er = so3_log(&r_err);
    let diff = [pj.t[0] - pi.t[0], pj.t[1] - pi.t[1], pj.t[2] - pi.t[2]];
    let dp = mat3_vec(&ri_t, &diff);
    [er[0], er[1], er[2], dp[0] - e.t_meas[0], dp[1] - e.t_meas[1], dp[2] - e.t_meas[2]]
}

pub fn total_cost_3d(poses: &[Pose3D], edges: &[Edge3D]) -> f64 {
    let mut tot = 0.0;
    for e in edges {
        let er = edge_error_3d(&poses[e.i], &poses[e.j], e);
        tot += 0.5 * (e.w_rot * (er[0]*er[0] + er[1]*er[1] + er[2]*er[2])
                    + e.w_pos * (er[3]*er[3] + er[4]*er[4] + er[5]*er[5]));
    }
    tot
}
"""
    starter_jac = """use crate::se3::{edge_error_3d, pose_retract, Edge3D, Pose3D};

pub fn edge_jacobians(pi: &Pose3D, pj: &Pose3D, e: &Edge3D) -> ([[f64; 6]; 6], [[f64; 6]; 6]) {
    let mut ji = [[0.0; 6]; 6];
    let mut jj = [[0.0; 6]; 6];
    let eps = 1e-6;
    for k in 0..6 {
        let mut dp = [0.0; 6];
        let mut dm = [0.0; 6];
        dp[k] = eps;
        dm[k] = -eps;
        let ep_i = edge_error_3d(&pose_retract(pi, &dp), pj, e);
        let em_i = edge_error_3d(&pose_retract(pi, &dm), pj, e);
        let ep_j = edge_error_3d(pi, &pose_retract(pj, &dp), e);
        let em_j = edge_error_3d(pi, &pose_retract(pj, &dm), e);
        for r in 0..6 {
            ji[r][k] = (ep_i[r] - em_i[r]) / (2.0 * eps);
            jj[r][k] = (ep_j[r] - em_j[r]) / (2.0 * eps);
        }
    }
    (ji, jj)
}
"""
    starter_solver = """use crate::jacobian::edge_jacobians;
use crate::se3::{edge_error_3d, pose_retract, Edge3D, Pose3D};

pub fn optimize_pose_graph_3d(poses: &mut [Pose3D], edges: &[Edge3D], tol: f64, max_iters: usize) -> (usize, f64, Vec<f64>) {
    let n = poses.len();
    let mut curve = Vec::new();
    let mut gn = 1.0;
    let mut it = 0usize;
    let step = 0.002;
    for k in 1..=max_iters {
        it = k;
        let mut g = vec![0.0f64; 6 * n];
        for e in edges {
            let er = edge_error_3d(&poses[e.i], &poses[e.j], e);
            let (ji, jj) = edge_jacobians(&poses[e.i], &poses[e.j], e);
            let w = [e.w_rot, e.w_rot, e.w_rot, e.w_pos, e.w_pos, e.w_pos];
            for a in 0..6 {
                for r in 0..6 {
                    g[6 * e.i + a] += ji[r][a] * w[r] * er[r];
                    g[6 * e.j + a] += jj[r][a] * w[r] * er[r];
                }
            }
        }
        for a in 0..6 { g[a] = 0.0; }
        gn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        curve.push(gn);
        if gn <= tol { break; }
        for i in 1..n {
            let mut xi = [0.0; 6];
            for a in 0..6 { xi[a] = -step * g[6 * i + a]; }
            poses[i] = pose_retract(&poses[i], &xi);
        }
    }
    (it, gn, curve)
}
"""
    gold_jac = starter_jac
    gold_solver = """use crate::jacobian::edge_jacobians;
use crate::se3::{edge_error_3d, pose_retract, total_cost_3d, Edge3D, Pose3D};

fn cholesky_solve(m: usize, h: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; m * m];
    for j in 0..m {
        let mut s = h[j * m + j];
        for k in 0..j { s -= l[j * m + k] * l[j * m + k]; }
        if s <= 1e-18 { return None; }
        let ljj = s.sqrt();
        l[j * m + j] = ljj;
        for i in (j + 1)..m {
            let mut v = h[i * m + j];
            for k in 0..j { v -= l[i * m + k] * l[j * m + k]; }
            l[i * m + j] = v / ljj;
        }
    }
    let mut z = vec![0.0f64; m];
    for i in 0..m {
        let mut s = rhs[i];
        for k in 0..i { s -= l[i * m + k] * z[k]; }
        z[i] = s / l[i * m + i];
    }
    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut s = z[i];
        for k in (i + 1)..m { s -= l[k * m + i] * x[k]; }
        x[i] = s / l[i * m + i];
    }
    Some(x)
}

pub fn optimize_pose_graph_3d(poses: &mut [Pose3D], edges: &[Edge3D], tol: f64, max_iters: usize) -> (usize, f64, Vec<f64>) {
    let n = poses.len();
    let m = 6 * (n - 1);
    let mut curve = Vec::new();
    let mut lam = 1e-6f64;
    let mut gn = 1.0f64;
    let mut it = 0usize;

    for k in 1..=max_iters {
        it = k;
        let mut h = vec![0.0f64; m * m];
        let mut g = vec![0.0f64; m];
        let mut cost = 0.0f64;

        for e in edges {
            let er = edge_error_3d(&poses[e.i], &poses[e.j], e);
            let (ji, jj) = edge_jacobians(&poses[e.i], &poses[e.j], e);
            let w = [e.w_rot, e.w_rot, e.w_rot, e.w_pos, e.w_pos, e.w_pos];
            for r in 0..6 { cost += 0.5 * w[r] * er[r] * er[r]; }

            let oi = if e.i > 0 { Some(6 * (e.i - 1)) } else { None };
            let oj = if e.j > 0 { Some(6 * (e.j - 1)) } else { None };
            let mut add_blk = |ra: Option<usize>, cb: Option<usize>, a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]| {
                if let (Some(r0), Some(c0)) = (ra, cb) {
                    for p in 0..6 {
                        for q in 0..6 {
                            let mut s = 0.0;
                            for r in 0..6 { s += a[r][p] * w[r] * b[r][q]; }
                            h[(r0 + p) * m + (c0 + q)] += s;
                        }
                    }
                }
            };
            add_blk(oi, oi, &ji, &ji);
            add_blk(oj, oj, &jj, &jj);
            add_blk(oi, oj, &ji, &jj);
            add_blk(oj, oi, &jj, &ji);
            if let Some(r0) = oi {
                for p in 0..6 {
                    for r in 0..6 { g[r0 + p] += ji[r][p] * w[r] * er[r]; }
                }
            }
            if let Some(r0) = oj {
                for p in 0..6 {
                    for r in 0..6 { g[r0 + p] += jj[r][p] * w[r] * er[r]; }
                }
            }
        }
        gn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        curve.push(gn);
        if gn <= tol { break; }

        let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
        let mut accepted = false;
        for _ in 0..8 {
            let mut hd = h.clone();
            for d in 0..m { hd[d * m + d] += lam * (1.0 + h[d * m + d]); }
            if let Some(dx) = cholesky_solve(m, &hd, &rhs) {
                let mut cand = poses.to_vec();
                for i in 1..n {
                    let o = 6 * (i - 1);
                    let xi = [dx[o], dx[o+1], dx[o+2], dx[o+3], dx[o+4], dx[o+5]];
                    cand[i] = pose_retract(&poses[i], &xi);
                }
                if total_cost_3d(&cand, edges) <= cost + 1e-12 {
                    poses.copy_from_slice(&cand);
                    lam = (lam * 0.25).max(1e-12);
                    accepted = true;
                    break;
                }
            }
            lam = (lam * 10.0).min(1e6);
        }
        if !accepted { break; }
    }
    (it, gn, curve)
}
"""
    locked_driver = """mod se3;
mod jacobian;
mod solver;

use se3::{mat3_mul, mat3_t, mat3_vec, pose_retract, so3_exp, total_cost_3d, Edge3D, Pose3D};
use std::io::Read;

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

fn main() {
    let mut buf = String::new();
    let _ = std::io::stdin().read_to_string(&mut buf);
    let n = parse_usize(&buf, "n", 18);
    let seed = parse_usize(&buf, "seed", 7) as u32;
    let max_sla = parse_usize(&buf, "max_sla_iters", 20);

    let mut st = seed.wrapping_mul(2654435761).wrapping_add(53);
    let pi = std::f64::consts::PI;
    let mut gt = Vec::with_capacity(n);
    for i in 0..n {
        let a = 2.0 * pi * i as f64 / n as f64;
        let r = so3_exp(&[0.15 * a.sin(), 0.1 * a.cos(), a]);
        let t = [4.0 * (a.cos() - 1.0), 4.0 * a.sin(), 0.8 * (2.0 * a).sin()];
        gt.push(Pose3D { r, t });
    }
    gt[0] = Pose3D { r: [1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0], t: [0.0,0.0,0.0] };

    let mut edges = Vec::new();
    let mut add_edge = |i: usize, j: usize, np: f64, nr: f64, wp: f64, wr: f64| {
        let ri_t = mat3_t(&gt[i].r);
        let r_rel = mat3_mul(&ri_t, &gt[j].r);
        let rn = so3_exp(&[nr*(2.0*urand(&mut st)-1.0), nr*(2.0*urand(&mut st)-1.0), nr*(2.0*urand(&mut st)-1.0)]);
        let r_meas = mat3_mul(&r_rel, &rn);
        let diff = [gt[j].t[0]-gt[i].t[0], gt[j].t[1]-gt[i].t[1], gt[j].t[2]-gt[i].t[2]];
        let dp = mat3_vec(&ri_t, &diff);
        let t_meas = [dp[0] + np*(2.0*urand(&mut st)-1.0), dp[1] + np*(2.0*urand(&mut st)-1.0), dp[2] + np*(2.0*urand(&mut st)-1.0)];
        edges.push(Edge3D { i, j, r_meas, t_meas, w_rot: wr, w_pos: wp });
    };
    for i in 0..(n - 1) { add_edge(i, i + 1, 0.02, 0.01, 20.0, 40.0); }
    add_edge(n - 1, 0, 0.02, 0.01, 25.0, 50.0);
    for k in 0..(n / 4) { add_edge(k, (k + n / 2) % n, 0.03, 0.015, 15.0, 35.0); }

    let mut poses = gt.clone();
    for i in 1..n {
        let xi = [
            0.15*(2.0*urand(&mut st)-1.0), 0.15*(2.0*urand(&mut st)-1.0), 0.15*(2.0*urand(&mut st)-1.0),
            0.35*(2.0*urand(&mut st)-1.0), 0.35*(2.0*urand(&mut st)-1.0), 0.35*(2.0*urand(&mut st)-1.0),
        ];
        poses[i] = pose_retract(&poses[i], &xi);
    }
    let cost0 = total_cost_3d(&poses, &edges);
    let (iters, _rep, curve) = solver::optimize_pose_graph_3d(&mut poses, &edges, 1e-9, 40);

    // Independent optimality gradient norm check
    let mut g = vec![0.0f64; 6 * n];
    for e in &edges {
        let er = se3::edge_error_3d(&poses[e.i], &poses[e.j], e);
        let (ji, jj) = jacobian::edge_jacobians(&poses[e.i], &poses[e.j], e);
        let w = [e.w_rot, e.w_rot, e.w_rot, e.w_pos, e.w_pos, e.w_pos];
        for a in 0..6 {
            for r in 0..6 {
                g[6 * e.i + a] += ji[r][a] * w[r] * er[r];
                g[6 * e.j + a] += jj[r][a] * w[r] * er[r];
            }
        }
    }
    for a in 0..6 { g[a] = 0.0; }
    let gn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
    let cost1 = total_cost_3d(&poses, &edges);
    let anchor_ok = poses[0].t.iter().all(|v| v.abs() < 1e-12) && (poses[0].r[0] - 1.0).abs() < 1e-12;
    let acc_ok = anchor_ok && gn.is_finite() && gn <= 1e-8 && cost1 < cost0 && iters <= max_sla;

    print!("{{\\"rel_residual\\":{:.6e},\\"iters\\":{},\\"baseline_iters\\":800,\\"accuracy_passed\\":{},\\"residual_curve\\":[",
           gn, iters, if acc_ok { "true" } else { "false" });
    for (idx, v) in curve.iter().take(32).enumerate() {
        print!("{}{:.4e}", if idx > 0 { "," } else { "" }, v);
    }
    println!("]}}");
}
"""
    return {
        "slug": "rpl-cmu/factrs",
        "lic": "MIT",
        "split": "train",
        "subtrack": "3f_slam_se3_rust",
        "lang": "rust",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-8,
        "baseline_iters": 800.0,
        "starter": {"se3.rs": se3_rs, "jacobian.rs": starter_jac, "solver.rs": starter_solver},
        "gold": {"se3.rs": se3_rs, "jacobian.rs": gold_jac, "solver.rs": gold_solver},
        "locked_driver": {"_driver.rs": locked_driver},
        "target_contract": contract_rust("solver.rs"),
        "driver_contract": contract_rust("_driver.rs"),
        "public_cases": [
            num_case([], {"n": 14, "seed": 7, "max_sla_iters": 20}),
            num_case([], {"n": 18, "seed": 19, "max_sla_iters": 20}),
        ],
        "private_cases": [
            num_case([], {"n": 20, "seed": 31, "max_sla_iters": 20}),
            num_case([], {"n": 24, "seed": 47, "max_sla_iters": 20}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust 3D rigid-body pose-graph optimization solver on `SE(3)` (static ELF) accompanied by upstream `rpl-cmu/factrs` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `se3.rs`: `Pose3D`, `Edge3D`, 3D rotation/retraction utilities, `edge_error_3d`, and `total_cost_3d`.\n"
            "- `jacobian.rs`: `edge_jacobians` computing 6x6 tangent Jacobians.\n"
            "- `solver.rs`: `pub fn optimize_pose_graph_3d(poses: &mut [Pose3D], edges: &[Edge3D], tol: f64, max_iters: usize) -> (usize, f64, Vec<f64>)` keeping pose 0 anchored at identity.\n"
            "The static-ELF driver `_driver.rs` independently evaluates optimality gradient norm, anchor preservation, and iteration count.\n\n"
            "### Problem & SLA\n"
            "- 3D closed-loop trajectories (`14..24` poses, `78..138` free DOFs) with noisy odometry and loop closures.\n"
            "- Starter first-order descent baseline stalls (>800 iterations).\n"
            "- Required SLA: optimality gradient norm `<= 1e-8` AND `iters <= 20`."
        ),
        "think_design": "First-order updates stall on coupled 3D rotation/translation pose graphs. I will assemble the full normal equations `H = sum J^T Omega J` over free poses `1..n-1` and solve damped tangent updates via dense Cholesky with adaptive damping and cost acceptance in `solver.rs`.",
        "summary": "Implemented damped second-order tangent-space pose-graph optimization in `solver.rs`, reaching `grad_norm <= 1e-8` in ~6–9 iterations on 3D loop-closure graphs.",
    }


# =============================================================================
# Task 23 (3g, train, Go): odlgroup/odl — 2D Parallel-Beam CT Radon Reconstruction
# =============================================================================

def _spec_3g_go_odl() -> dict[str, Any]:
    radon_go = """package main

import "math"

type RadonOp struct {
	N       int
	NAngles int
	NDet    int
	Rows    [][]RadonEntry // NAngles*NDet rows
}

type RadonEntry struct {
	Col int
	Val float64
}

func BuildRadonOp(n, nAngles, nDet int) *RadonOp {
	op := &RadonOp{N: n, NAngles: nAngles, NDet: nDet, Rows: make([][]RadonEntry, nAngles*nDet)}
	half := 0.5 * float64(n-1)
	nSteps := 2 * n
	stepLen := math.Sqrt(2.0) * float64(n) / float64(nSteps)
	for a := 0; a < nAngles; a++ {
		th := math.Pi * float64(a) / float64(nAngles)
		ct, st := math.Cos(th), math.Sin(th)
		for d := 0; d < nDet; d++ {
			s := (float64(d)/float64(nDet-1) - 0.5) * float64(n) * 1.15
			acc := make(map[int]float64)
			for k := 0; k < nSteps; k++ {
				t := (float64(k)/float64(nSteps-1) - 0.5) * math.Sqrt(2.0) * float64(n)
				x := half + s*ct - t*st
				y := half + s*st + t*ct
				ix := int(math.Floor(x))
				iy := int(math.Floor(y))
				fx, fy := x-float64(ix), y-float64(iy)
				for dy := 0; dy <= 1; dy++ {
					yy := iy + dy
					if yy < 0 || yy >= n { continue }
					wy := 1.0 - fy
					if dy == 1 { wy = fy }
					for dx := 0; dx <= 1; dx++ {
						xx := ix + dx
						if xx < 0 || xx >= n { continue }
						wx := 1.0 - fx
						if dx == 1 { wx = fx }
						w := wx * wy * stepLen / float64(n)
						if w > 1e-12 {
							acc[yy*n+xx] += w
						}
					}
				}
			}
			row := make([]RadonEntry, 0, len(acc))
			for c, v := range acc {
				row = append(row, RadonEntry{Col: c, Val: v})
			}
			op.Rows[a*nDet+d] = row
		}
	}
	return op
}

func (op *RadonOp) Forward(x []float64) []float64 {
	y := make([]float64, len(op.Rows))
	for i, row := range op.Rows {
		s := 0.0
		for _, e := range row {
			s += e.Val * x[e.Col]
		}
		y[i] = s
	}
	return y
}

func (op *RadonOp) Transpose(y []float64) []float64 {
	x := make([]float64, op.N*op.N)
	for i, row := range op.Rows {
		yi := y[i]
		for _, e := range row {
			x[e.Col] += e.Val * yi
		}
	}
	return x
}
"""
    starter_reg = """package main

func EdgeRegGrad(n int, x []float64, lam float64) []float64 {
	return make([]float64, n*n)
}
"""
    starter_rec = """package main

import "math"

func ReconstructCT(op *RadonOp, y []float64, lam float64, maxIters int) ([]float64, []float64) {
	n2 := op.N * op.N
	x := make([]float64, n2)
	curve := make([]float64, 0, maxIters)
	step := 0.05
	for it := 0; it < maxIters; it++ {
		ax := op.Forward(x)
		res := make([]float64, len(y))
		r2 := 0.0
		for i := range y {
			res[i] = ax[i] - y[i]
			r2 += res[i] * res[i]
		}
		curve = append(curve, math.Sqrt(r2))
		g := op.Transpose(res)
		for i := 0; i < n2; i++ {
			v := x[i] - step*g[i]
			if v < 0 { v = 0 }
			x[i] = v
		}
	}
	return x, curve
}
"""
    gold_reg = """package main

import "math"

// Smooth Huber-isotropic total variation gradient: sum sqrt(dx^2 + dy^2 + delta^2)
func EdgeRegGrad(n int, x []float64, lam float64) []float64 {
	g := make([]float64, n*n)
	if lam <= 0 {
		return g
	}
	delta2 := 1e-4
	for r := 0; r < n; r++ {
		for c := 0; c < n; c++ {
			id := r*n + c
			dx, dy := 0.0, 0.0
			if c+1 < n { dx = x[id+1] - x[id] }
			if r+1 < n { dy = x[id+n] - x[id] }
			inv := lam / math.Sqrt(dx*dx+dy*dy+delta2)
			if c+1 < n {
				g[id] -= dx * inv
				g[id+1] += dx * inv
			}
			if r+1 < n {
				g[id] -= dy * inv
				g[id+n] += dy * inv
			}
		}
	}
	return g
}
"""
    gold_rec = """package main

import "math"

func estimateLip(op *RadonOp, lam float64) float64 {
	n2 := op.N * op.N
	v := make([]float64, n2)
	s := 1.0 / math.Sqrt(float64(n2))
	for i := range v { v[i] = s }
	lmax := 1.0
	for k := 0; k < 10; k++ {
		w := op.Transpose(op.Forward(v))
		nrm := 0.0
		for _, a := range w { nrm += a * a }
		nrm = math.Sqrt(nrm)
		if nrm > 1e-12 {
			lmax = nrm
			for i := range v { v[i] = w[i] / nrm }
		}
	}
	return lmax + 8.0*lam/math.Sqrt(1e-4)
}

func ReconstructCT(op *RadonOp, y []float64, lam float64, maxIters int) ([]float64, []float64) {
	n2 := op.N * op.N
	L := estimateLip(op, lam)
	step := 1.0 / L
	x := make([]float64, n2)
	z := make([]float64, n2)
	xPrev := make([]float64, n2)
	curve := make([]float64, 0, maxIters)
	t := 1.0

	for it := 0; it < maxIters; it++ {
		az := op.Forward(z)
		res := make([]float64, len(y))
		r2 := 0.0
		for i := range y {
			res[i] = az[i] - y[i]
			r2 += res[i] * res[i]
		}
		curve = append(curve, math.Sqrt(r2))
		gData := op.Transpose(res)
		gReg := EdgeRegGrad(op.N, z, lam)

		copy(xPrev, x)
		// Restart check (gradient-momentum alignment)
		dotRestart := 0.0
		for i := 0; i < n2; i++ {
			v := z[i] - step*(gData[i]+gReg[i])
			if v < 0.0 { v = 0.0 }
			x[i] = v
			dotRestart += (z[i] - x[i]) * (x[i] - xPrev[i])
		}
		if dotRestart > 0.0 {
			t = 1.0
			copy(z, x)
		} else {
			tNew := 0.5 * (1.0 + math.Sqrt(1.0+4.0*t*t))
			beta := (t - 1.0) / tNew
			for i := 0; i < n2; i++ {
				z[i] = x[i] + beta*(x[i]-xPrev[i])
			}
			t = tNew
		}
	}
	return x, curve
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
	N       int     `json:"n"`
	NAngles int     `json:"n_angles"`
	Seed    int     `json:"seed"`
	Lam     float64 `json:"lam"`
}

func makePhantom(n, seed int) []float64 {
	x := make([]float64, n*n)
	shift := 0.06 * float64(seed%3-1)
	for r := 0; r < n; r++ {
		yy := (float64(r)/float64(n-1) - 0.5) * 2.0
		for c := 0; c < n; c++ {
			xx := (float64(c)/float64(n-1) - 0.5) * 2.0
			v := 0.0
			if (xx/0.72)*(xx/0.72)+(yy/0.86)*(yy/0.86) <= 1.0 {
				v = 0.6
			}
			if ((xx-0.18+shift)/0.22)*((xx-0.18+shift)/0.22)+((yy+0.1)/0.34)*((yy+0.1)/0.34) <= 1.0 {
				v = 1.0
			}
			if ((xx+0.24)/0.18)*((xx+0.24)/0.18)+((yy-0.15)/0.24)*((yy-0.15)/0.24) <= 1.0 {
				v = 0.25
			}
			x[r*n+c] = v
		}
	}
	return x
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var cfg cfgIn
	_ = json.Unmarshal(raw, &cfg)
	if cfg.N <= 0 { cfg.N = 20 }
	if cfg.NAngles <= 0 { cfg.NAngles = 28 }
	if cfg.Lam <= 0 { cfg.Lam = 5e-4 }

	op := BuildRadonOp(cfg.N, cfg.NAngles, cfg.N+8)
	gt := makePhantom(cfg.N, cfg.Seed)
	y := op.Forward(gt)

	rec, curve := ReconstructCT(op, y, cfg.Lam, 90)
	e2, n2 := 0.0, 0.0
	fin := len(rec) == len(gt)
	if fin {
		for i := range gt {
			if math.IsNaN(rec[i]) || math.IsInf(rec[i], 0) { fin = false; break }
			d := rec[i] - gt[i]
			e2 += d * d
			n2 += gt[i] * gt[i]
		}
	}
	l2Err := 1.0
	if fin && n2 > 0 {
		l2Err = math.Sqrt(e2) / math.Sqrt(n2)
	}
	accOk := fin && l2Err <= 0.045
	// Build 2D reconstructed grid for ImageChunk
	grid := make([][]float64, cfg.N)
	for r := 0; r < cfg.N; r++ {
		row := make([]float64, cfg.N)
		for c := 0; c < cfg.N; c++ {
			if fin {
				row[c] = math.Round(rec[r*cfg.N+c]*1000) / 1000
			}
		}
		grid[r] = row
	}
	if len(curve) > 32 {
		c2 := make([]float64, 32)
		for i := 0; i < 32; i++ {
			c2[i] = curve[(i*(len(curve)-1))/31]
		}
		curve = c2
	}
	out := map[string]any{
		"l2_err":          l2Err,
		"iters":           90,
		"baseline_iters":  500,
		"accuracy_passed": accOk,
		"residual_curve":  curve,
		"error_grid":      grid,
	}
	enc, _ := json.Marshal(out)
	fmt.Println(string(enc))
}
"""
    return {
        "slug": "odlgroup/odl",
        "lic": "MPL-2.0",
        "split": "train",
        "subtrack": "3g_ct_radon_go",
        "lang": "go",
        "mode": "visual_residual_debug",
        "target_tol": 0.045,
        "baseline_iters": 500.0,
        "starter": {"radon.go": radon_go, "reg.go": starter_reg, "reconstruct.go": starter_rec},
        "gold": {"radon.go": radon_go, "reg.go": gold_reg, "reconstruct.go": gold_rec},
        "locked_driver": {"driver_eval.go": locked_driver},
        "target_contract": contract_go("reconstruct.go"),
        "driver_contract": contract_go("driver_eval.go"),
        "public_cases": [
            num_case([], {"n": 20, "n_angles": 28, "seed": 1, "lam": 4e-4}),
            num_case([], {"n": 20, "n_angles": 30, "seed": 2, "lam": 4e-4}),
        ],
        "private_cases": [
            num_case([], {"n": 24, "n_angles": 34, "seed": 3, "lam": 4e-4}),
            num_case([], {"n": 24, "n_angles": 36, "seed": 4, "lam": 4e-4}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go 2D parallel-beam Computed Tomography (Radon) reconstruction solver accompanied by upstream `odlgroup/odl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `radon.go`: discrete parallel-beam Radon transform `BuildRadonOp`, `Forward`, and `Transpose`.\n"
            "- `reg.go`: `EdgeRegGrad(n int, x []float64, lam float64) []float64` computing edge-preserving spatial regularization gradient.\n"
            "- `reconstruct.go`: `ReconstructCT(op *RadonOp, y []float64, lam float64, maxIters int) ([]float64, []float64)` returning non-negative reconstructed image and residual curve.\n"
            "The driver independently checks relative phantom reconstruction error `||x_rec - x_true||_2 / ||x_true||_2` and renders the reconstructed image + residual curve PNG.\n\n"
            "### Problem & SLA\n"
            "- Piecewise-constant 2D phantoms (`20x20` to `24x24`) reconstructed from `28..36` parallel-beam projection angles within a fixed budget of `90` iterations.\n"
            "- Current unregularized fixed-step starter achieves `l2_err > 0.20` within 90 iterations.\n"
            "- Required SLA: relative reconstruction error `l2_err <= 0.045` within 90 iterations."
        ),
        "think_design": "The fixed-step unregularized starter moves far too slowly and leaves streaking artifacts. I will implement a smooth isotropic edge-preserving gradient in `reg.go`, estimate the operator Lipschitz constant by power iteration, and run non-negative Nesterov-accelerated projected gradient with adaptive restart in `reconstruct.go`.",
        "summary": "Implemented smooth isotropic edge-preserving regularization in `reg.go` and Lipschitz-scaled momentum-restarted reconstruction in `reconstruct.go`, cutting phantom `l2_err` below `0.03` within 90 iterations.",
    }


# =============================================================================
# Task 24 (3h, dev, Python): TomographicImaging/CIL — Sparse-View Regularized CT
# =============================================================================

def _spec_3h_py_cil() -> dict[str, Any]:
    starter_op = """import math


class SparseRadon:
    def __init__(self, n: int, rows: list[list[tuple[int, float]]]):
        self.n = n
        self.rows = rows

    def forward(self, x: list[float]) -> list[float]:
        return [sum(v * x[c] for c, v in row) for row in self.rows]

    def transpose(self, y: list[float]) -> list[float]:
        out = [0.0] * (self.n * self.n)
        for yi, row in zip(y, self.rows):
            for c, v in row:
                out[c] += v * yi
        return out


def build_radon_op(n: int, n_angles: int, n_det: int) -> SparseRadon:
    rows = []
    half = 0.5 * (n - 1)
    n_steps = 2 * n
    step_len = math.sqrt(2.0) * n / n_steps
    for a in range(n_angles):
        th = math.pi * a / n_angles
        ct, st = math.cos(th), math.sin(th)
        for d in range(n_det):
            s = (d / (n_det - 1) - 0.5) * n * 1.15
            acc = {}
            for k in range(n_steps):
                t = (k / (n_steps - 1) - 0.5) * math.sqrt(2.0) * n
                x = half + s * ct - t * st
                y = half + s * st + t * ct
                ix, iy = int(math.floor(x)), int(math.floor(y))
                fx, fy = x - ix, y - iy
                for dy in (0, 1):
                    yy = iy + dy
                    if 0 <= yy < n:
                        wy = fy if dy else (1.0 - fy)
                        for dx in (0, 1):
                            xx = ix + dx
                            if 0 <= xx < n:
                                wx = fx if dx else (1.0 - fx)
                                w = wx * wy * step_len / n
                                if w > 1e-12:
                                    idx = yy * n + xx
                                    acc[idx] = acc.get(idx, 0.0) + w
            rows.append(list(acc.items()))
    return SparseRadon(n, rows)
"""
    starter_prox = """def regularize_step(x: list[float], n: int, lam: float, step: float) -> list[float]:
    return [v if v > 0.0 else 0.0 for v in x]
"""
    starter_rec = """import math
from prox import regularize_step


def reconstruct_sparse_ct(op, y: list[float], n: int, lam: float = 2e-3, max_iters: int = 120):
    x = [0.0] * (n * n)
    curve = []
    alpha = 0.03
    for _ in range(max_iters):
        ax = op.forward(x)
        r = [ax[i] - y[i] for i in range(len(y))]
        curve.append(math.sqrt(sum(v * v for v in r)))
        g = op.transpose(r)
        x = regularize_step([x[i] - alpha * g[i] for i in range(n * n)], n, lam, alpha)
    return [x[r * n:(r + 1) * n] for r in range(n)], curve
"""
    gold_op = starter_op
    gold_prox = """import math


def huber_tv_grad(x: list[float], n: int, lam: float, delta: float = 1e-2) -> list[float]:
    g = [0.0] * (n * n)
    if lam <= 0.0:
        return g
    d2 = delta * delta
    for r in range(n):
        base = r * n
        for c in range(n):
            idx = base + c
            dx = (x[idx + 1] - x[idx]) if c + 1 < n else 0.0
            dy = (x[idx + n] - x[idx]) if r + 1 < n else 0.0
            inv = lam / math.sqrt(dx * dx + dy * dy + d2)
            if c + 1 < n:
                g[idx] -= dx * inv
                g[idx + 1] += dx * inv
            if r + 1 < n:
                g[idx] -= dy * inv
                g[idx + n] += dy * inv
    return g


def regularize_step(x: list[float], n: int, lam: float, step: float) -> list[float]:
    return [v if v > 0.0 else 0.0 for v in x]
"""
    gold_rec = """import math
from prox import huber_tv_grad


def reconstruct_sparse_ct(op, y: list[float], n: int, lam: float = 6e-4, max_iters: int = 140):
    # Momentum-restarted projected gradient on Huber-TV regularized sparse-view least squares
    n2 = n * n
    v = [1.0 / n] * n2
    normA2 = 1.0
    for _ in range(10):
        w = op.transpose(op.forward(v))
        nrm = math.sqrt(sum(a * a for a in w))
        if nrm > 1e-12:
            normA2 = nrm
            v = [a / nrm for a in w]
    delta = 1e-2
    L = normA2 + 8.0 * lam / delta
    step = 1.0 / L

    x = [0.0] * n2
    z = [0.0] * n2
    t = 1.0
    curve = []
    for _ in range(max_iters):
        az = op.forward(z)
        res = [az[i] - y[i] for i in range(len(y))]
        curve.append(math.sqrt(sum(r * r for r in res)))
        gd = op.transpose(res)
        gr = huber_tv_grad(z, n, lam, delta)

        x_prev = x[:]
        dot_r = 0.0
        for i in range(n2):
            val = z[i] - step * (gd[i] + gr[i])
            xi = val if val > 0.0 else 0.0
            x[i] = xi
            dot_r += (z[i] - xi) * (xi - x_prev[i])
        if dot_r > 0.0:
            t = 1.0
            z = x[:]
        else:
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_new
            for i in range(n2):
                z[i] = x[i] + beta * (x[i] - x_prev[i])
            t = t_new
    return [x[r * n:(r + 1) * n] for r in range(n)], curve
"""
    locked_driver = """import json, math, random, sys
from operator_ct import build_radon_op
from reconstruct import reconstruct_sparse_ct


def make_phantom(n: int, seed: int) -> list[list[float]]:
    img = [[0.0] * n for _ in range(n)]
    s = 0.05 * ((seed % 3) - 1)
    for r in range(n):
        yy = (r / (n - 1) - 0.5) * 2.0
        for c in range(n):
            xx = (c / (n - 1) - 0.5) * 2.0
            v = 0.0
            if (xx / 0.72) ** 2 + (yy / 0.84) ** 2 <= 1.0:
                v = 0.5
            if ((xx - 0.2 + s) / 0.24) ** 2 + ((yy + 0.12) / 0.30) ** 2 <= 1.0:
                v = 1.0
            if abs(xx + 0.25) <= 0.18 and abs(yy - 0.18) <= 0.20:
                v = 0.2
            img[r][c] = v
    return img


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    n = int(cfg.get("n", 18))
    n_angles = int(cfg.get("n_angles", 14))
    seed = int(cfg.get("seed", 7))
    noise = float(cfg.get("noise", 2e-3))

    op = build_radon_op(n, n_angles, n + 6)
    gt = make_phantom(n, seed)
    gt_flat = [v for row in gt for v in row]
    rng = random.Random(seed)
    y_clean = op.forward(gt_flat)
    y = [v + noise * rng.gauss(0.0, 1.0) for v in y_clean]

    rec, curve = reconstruct_sparse_ct(op, y, n, lam=6e-4, max_iters=140)
    ok_sh = (len(rec) == n and all(len(row) == n and all(math.isfinite(v) for v in row) for row in rec))
    if ok_sh:
        rec_flat = [v for row in rec for v in row]
        e2 = sum((rec_flat[i] - gt_flat[i]) ** 2 for i in range(n * n))
        n2 = sum(v * v for v in gt_flat)
        l2_err = math.sqrt(e2 / n2)
    else:
        l2_err = 1.0
    acc_ok = bool(ok_sh and l2_err <= 0.065)

    step_c = max(1, len(curve) // 32)
    print(json.dumps({
        "l2_err": l2_err,
        "iters": 140,
        "baseline_iters": 700,
        "accuracy_passed": acc_ok,
        "residual_curve": [float(v) for v in curve[::step_c][:32]],
        "error_grid": [[round(float(v), 3) for v in row] for row in (rec if ok_sh else [[0.0]*n for _ in range(n)])],
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "TomographicImaging/CIL",
        "lic": "Apache-2.0",
        "split": "dev",
        "subtrack": "3h_sparse_ct_py",
        "lang": "python",
        "mode": "visual_residual_debug",
        "target_tol": 0.065,
        "baseline_iters": 700.0,
        "starter": {"operator_ct.py": starter_op, "prox.py": starter_prox, "reconstruct.py": starter_rec},
        "gold": {"operator_ct.py": gold_op, "prox.py": gold_prox, "reconstruct.py": gold_rec},
        "locked_driver": {"_driver.py": locked_driver},
        "target_contract": contract_py("reconstruct.py"),
        "driver_contract": contract_py("_driver.py"),
        "public_cases": [
            num_case([], {"n": 16, "n_angles": 14, "seed": 7, "noise": 2e-3}),
            num_case([], {"n": 18, "n_angles": 16, "seed": 19, "noise": 2e-3}),
        ],
        "private_cases": [
            num_case([], {"n": 20, "n_angles": 16, "seed": 31, "noise": 2.5e-3}),
            num_case([], {"n": 20, "n_angles": 18, "seed": 47, "noise": 2.5e-3}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python sparse-view 2D Computed Tomography reconstruction solver (standard library only) accompanied by upstream `TomographicImaging/CIL` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `operator_ct.py`: `SparseRadon` and `build_radon_op(n, n_angles, n_det)`.\n"
            "- `prox.py`: edge-preserving spatial operator / regularization helpers.\n"
            "- `reconstruct.py`: `reconstruct_sparse_ct(op, y, n, lam=2e-3, max_iters=120)` returning `(image_2d, residual_curve)`.\n"
            "The driver independently verifies relative reconstruction error `||x_rec - x_true||_2 / ||x_true||_2` on noisy sparse-view sinograms and renders the reconstructed image + residual curve PNG.\n\n"
            "### Problem & SLA\n"
            "- Underdetermined sparse-view CT (`14..18` angles for `16x16` to `20x20` piecewise-constant phantoms with measurement noise, `140` iteration budget).\n"
            "- Current unregularized fixed-step starter suffers heavy streaking and achieves `l2_err > 0.25`.\n"
            "- Required SLA: relative reconstruction error `l2_err <= 0.065` within `140` iterations."
        ),
        "think_design": "With sparse noisy views, unregularized least-squares produces severe streaking. I will implement discrete 2D gradient and divergence operators in `prox.py` and a saddle-point splitting solver for non-negative isotropic total-variation regularized least squares with operator-norm step sizing in `reconstruct.py`.",
        "summary": "Implemented 2D discrete gradient/divergence operators in `prox.py` and primal-dual TV-regularized reconstruction in `reconstruct.py`, eliminating streaking and achieving `l2_err < 0.05` within 140 iterations.",
    }


def mine_track3(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_3a_py_simpeg,
        _spec_3b_c_devito,
        _spec_3c_py_openmdao,
        _spec_3d_cpp_topopt,
        _spec_3e_cpp_g2o,
        _spec_3f_rust_factrs,
        _spec_3g_go_odl,
        _spec_3h_py_cil,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, 1):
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
