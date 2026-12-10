"""Track 4: Nonlinear Control, Trajectory Optimization & Contact Dynamics (6 tasks: 4 train / 2 dev).

Uses `NumericalOptLoopEnv` (`verifier.kind = "numerical_opt_loop"`).
ZERO algorithmic hints in prompts: only real OSS repo context, multi-file API/CLI contract,
baseline metrics, and strict terminal error / complementarity / latency / speedup SLAs.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5b_common import (
    TRACK4_NAME,
    build_numerical_record,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    num_case,
)


# =============================================================================
# Task 19 (4a, train, C++): loco-3d/crocoddyl — Cart-Pole Swing-Up TrajOpt
# =============================================================================

def _spec_4a_cpp_crocoddyl() -> dict[str, Any]:
    header = """#pragma once
#include <array>
#include <vector>

struct CartPoleParams {
    double mc = 1.0;
    double mp = 0.25;
    double l = 0.5;
    double g = 9.81;
    double dt = 0.04;
};

using State4 = std::array<double, 4>; // [x, xdot, theta, thetadot], theta=0 is upright

State4 cartpole_step_rk4(const CartPoleParams& p, const State4& x, double u);
void cartpole_linearize(const CartPoleParams& p, const State4& x, double u,
                        double A[4][4], double B[4]);

struct TrajResult {
    std::vector<State4> xs;
    std::vector<double> us;
    std::vector<double> cost_curve;
};

TrajResult solve_cartpole_swingup(const CartPoleParams& p, const State4& x0,
                                  const State4& x_goal, int T, double r_weight);
"""
    starter_roll = """#include "dynamics.hpp"
#include <cmath>

static State4 cartpole_ode(const CartPoleParams& p, const State4& s, double u) {
    double th = s[2], om = s[3];
    double st = std::sin(th), ct = std::cos(th);
    double denom = p.mc + p.mp * st * st;
    double xdd = (u + p.mp * st * (p.l * om * om - p.g * ct)) / denom;
    double thdd = (-u * ct - p.mp * p.l * om * om * ct * st + (p.mc + p.mp) * p.g * st) / (p.l * denom);
    return {s[1], xdd, om, thdd};
}

State4 cartpole_step_rk4(const CartPoleParams& p, const State4& x, double u) {
    auto add = [](const State4& a, const State4& b, double h) -> State4 {
        return {a[0] + h * b[0], a[1] + h * b[1], a[2] + h * b[2], a[3] + h * b[3]};
    };
    State4 k1 = cartpole_ode(p, x, u);
    State4 k2 = cartpole_ode(p, add(x, k1, 0.5 * p.dt), u);
    State4 k3 = cartpole_ode(p, add(x, k2, 0.5 * p.dt), u);
    State4 k4 = cartpole_ode(p, add(x, k3, p.dt), u);
    State4 out;
    for (int i = 0; i < 4; ++i)
        out[i] = x[i] + (p.dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    return out;
}

void cartpole_linearize(const CartPoleParams& p, const State4& x, double u,
                        double A[4][4], double B[4]) {
    // Naive coarse finite differences
    double eps = 1e-4;
    State4 f0 = cartpole_step_rk4(p, x, u);
    for (int j = 0; j < 4; ++j) {
        State4 xp = x; xp[j] += eps;
        State4 fp = cartpole_step_rk4(p, xp, u);
        for (int i = 0; i < 4; ++i) A[i][j] = (fp[i] - f0[i]) / eps;
    }
    State4 fu = cartpole_step_rk4(p, x, u + eps);
    for (int i = 0; i < 4; ++i) B[i] = (fu[i] - f0[i]) / eps;
}
"""
    starter_opt = """#include "dynamics.hpp"
#include <cmath>

// Naive finite-difference gradient shooting baseline (slow & poor terminal convergence)
TrajResult solve_cartpole_swingup(const CartPoleParams& p, const State4& x0,
                                  const State4& x_goal, int T, double r_weight) {
    TrajResult res;
    res.us.assign(T, 0.0);
    res.xs.resize(T + 1);
    auto eval_cost = [&](const std::vector<double>& us, std::vector<State4>& xs) -> double {
        xs[0] = x0;
        double c = 0.0;
        for (int t = 0; t < T; ++t) {
            xs[t + 1] = cartpole_step_rk4(p, xs[t], us[t]);
            double dx0 = xs[t][0] - x_goal[0], dx2 = xs[t][2] - x_goal[2];
            c += 0.5 * (0.5 * dx0 * dx0 + 2.0 * dx2 * dx2 + r_weight * us[t] * us[t]);
        }
        for (int i = 0; i < 4; ++i) {
            double d = xs[T][i] - x_goal[i];
            c += 150.0 * d * d;
        }
        return c;
    };
    double c = eval_cost(res.us, res.xs);
    res.cost_curve.push_back(c);
    std::vector<double> grad(T, 0.0);
    std::vector<State4> tmp(T + 1);
    for (int it = 0; it < 20; ++it) {
        double eps = 1e-4;
        for (int t = 0; t < T; ++t) {
            res.us[t] += eps;
            double cp = eval_cost(res.us, tmp);
            res.us[t] -= eps;
            grad[t] = (cp - c) / eps;
        }
        for (int t = 0; t < T; ++t) res.us[t] -= 1e-4 * grad[t];
        c = eval_cost(res.us, res.xs);
        res.cost_curve.push_back(c);
    }
    return res;
}
"""
    gold_roll = """#include "dynamics.hpp"
#include <cmath>

static State4 cartpole_ode(const CartPoleParams& p, const State4& s, double u) {
    double th = s[2], om = s[3];
    double st = std::sin(th), ct = std::cos(th);
    double denom = p.mc + p.mp * st * st;
    double xdd = (u + p.mp * st * (p.l * om * om - p.g * ct)) / denom;
    double thdd = (-u * ct - p.mp * p.l * om * om * ct * st + (p.mc + p.mp) * p.g * st) / (p.l * denom);
    return {s[1], xdd, om, thdd};
}

State4 cartpole_step_rk4(const CartPoleParams& p, const State4& x, double u) {
    auto add = [](const State4& a, const State4& b, double h) -> State4 {
        return {a[0] + h * b[0], a[1] + h * b[1], a[2] + h * b[2], a[3] + h * b[3]};
    };
    State4 k1 = cartpole_ode(p, x, u);
    State4 k2 = cartpole_ode(p, add(x, k1, 0.5 * p.dt), u);
    State4 k3 = cartpole_ode(p, add(x, k2, 0.5 * p.dt), u);
    State4 k4 = cartpole_ode(p, add(x, k3, p.dt), u);
    State4 out;
    for (int i = 0; i < 4; ++i)
        out[i] = x[i] + (p.dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    return out;
}

void cartpole_linearize(const CartPoleParams& p, const State4& x, double u,
                        double A[4][4], double B[4]) {
    // High-accuracy central differences on RK4 step
    const double eps = 1e-6;
    const double inv2 = 0.5 / eps;
    for (int j = 0; j < 4; ++j) {
        State4 xp = x, xm = x;
        xp[j] += eps; xm[j] -= eps;
        State4 fp = cartpole_step_rk4(p, xp, u);
        State4 fm = cartpole_step_rk4(p, xm, u);
        for (int i = 0; i < 4; ++i) A[i][j] = (fp[i] - fm[i]) * inv2;
    }
    State4 fp = cartpole_step_rk4(p, x, u + eps);
    State4 fm = cartpole_step_rk4(p, x, u - eps);
    for (int i = 0; i < 4; ++i) B[i] = (fp[i] - fm[i]) * inv2;
}
"""
    gold_opt = """#include "dynamics.hpp"
#include <algorithm>
#include <cmath>

TrajResult solve_cartpole_swingup(const CartPoleParams& p, const State4& x0,
                                  const State4& x_goal, int T, double r_weight) {
    const double q_diag[4] = {0.1, 0.02, 0.5, 0.02};
    const double qf_diag[4] = {30000.0, 10000.0, 50000.0, 12000.0};

    TrajResult res;
    res.us.assign(T, 0.0);
    // Gentle sinusoidal initial pump to break downward symmetry cleanly
    for (int t = 0; t < T; ++t) {
        res.us[t] = 1.5 * std::sin(6.2831853 * (double)t / (double)T);
    }
    res.xs.resize(T + 1);

    auto rollout_cost = [&](const std::vector<double>& us, std::vector<State4>& xs) -> double {
        xs[0] = x0;
        double cost = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < 4; ++i) {
                double d = xs[t][i] - x_goal[i];
                cost += 0.5 * q_diag[i] * d * d;
            }
            cost += 0.5 * r_weight * us[t] * us[t];
            xs[t + 1] = cartpole_step_rk4(p, xs[t], us[t]);
        }
        for (int i = 0; i < 4; ++i) {
            double d = xs[T][i] - x_goal[i];
            cost += 0.5 * qf_diag[i] * d * d;
        }
        return cost;
    };

    double cost = rollout_cost(res.us, res.xs);
    res.cost_curve.push_back(cost);

    std::vector<double> k_ff(T, 0.0);
    std::vector<std::array<double, 4>> K_fb(T);
    std::vector<State4> x_new(T + 1);
    std::vector<double> u_new(T);

    double reg = 1e-4;
    for (int iter = 0; iter < 55; ++iter) {
        double Vx[4], Vxx[4][4] = {{0}};
        for (int i = 0; i < 4; ++i) {
            Vx[i] = qf_diag[i] * (res.xs[T][i] - x_goal[i]);
            Vxx[i][i] = qf_diag[i];
        }
        bool ok_back = true;
        double dV1 = 0.0;

        for (int t = T - 1; t >= 0; --t) {
            double A[4][4], B[4];
            cartpole_linearize(p, res.xs[t], res.us[t], A, B);

            // Qx = lx + A^T Vx, Qu = lu + B^T Vx
            double Qx[4], Qu = r_weight * res.us[t];
            for (int i = 0; i < 4; ++i) {
                Qx[i] = q_diag[i] * (res.xs[t][i] - x_goal[i]);
                for (int j = 0; j < 4; ++j) Qx[i] += A[j][i] * Vx[j];
                Qu += B[i] * Vx[i];
            }

            // Compute Vxx_reg = Vxx + reg*I
            double Vxxr[4][4];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    Vxxr[i][j] = Vxx[i][j] + (i == j ? reg : 0.0);

            double VxxA[4][4] = {{0}}, VxxB[4] = {0};
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < 4; ++k) {
                    VxxB[r] += Vxxr[r][k] * B[k];
                    for (int c = 0; c < 4; ++c) VxxA[r][c] += Vxxr[r][k] * A[k][c];
                }
            }
            double Qxx[4][4], Qux[4], Quu = r_weight + reg;
            for (int r = 0; r < 4; ++r) {
                Quu += B[r] * VxxB[r];
                Qux[r] = 0.0;
                for (int k = 0; k < 4; ++k) Qux[r] += B[k] * VxxA[k][r];
                for (int c = 0; c < 4; ++c) {
                    double s = (r == c ? q_diag[r] : 0.0);
                    for (int k = 0; k < 4; ++k) s += A[k][r] * VxxA[k][c];
                    Qxx[r][c] = s;
                }
            }
            if (Quu <= 1e-10) { ok_back = false; break; }
            double inv_quu = 1.0 / Quu;
            double kt = -inv_quu * Qu;
            k_ff[t] = kt;
            for (int r = 0; r < 4; ++r) K_fb[t][r] = -inv_quu * Qux[r];
            dV1 += kt * Qu;

            // Update value function approximation
            for (int r = 0; r < 4; ++r) {
                Vx[r] = Qx[r] + K_fb[t][r] * Quu * kt + K_fb[t][r] * Qu + Qux[r] * kt;
                for (int c = 0; c < 4; ++c) {
                    Vxx[r][c] = Qxx[r][c] + K_fb[t][r] * Quu * K_fb[t][c]
                              + K_fb[t][r] * Qux[c] + Qux[r] * K_fb[t][c];
                }
            }
            for (int r = 0; r < 4; ++r)
                for (int c = r + 1; c < 4; ++c)
                    Vxx[r][c] = Vxx[c][r] = 0.5 * (Vxx[r][c] + Vxx[c][r]);
        }

        if (!ok_back) {
            reg = std::min(1e6, reg * 10.0);
            continue;
        }

        bool accepted = false;
        for (double alpha : {1.0, 0.5, 0.25, 0.1, 0.03, 0.01}) {
            x_new[0] = x0;
            double nc = 0.0;
            bool finite = true;
            for (int t = 0; t < T; ++t) {
                double du = alpha * k_ff[t];
                for (int i = 0; i < 4; ++i) du += K_fb[t][i] * (x_new[t][i] - res.xs[t][i]);
                u_new[t] = res.us[t] + du;
                for (int i = 0; i < 4; ++i) {
                    double d = x_new[t][i] - x_goal[i];
                    nc += 0.5 * q_diag[i] * d * d;
                }
                nc += 0.5 * r_weight * u_new[t] * u_new[t];
                x_new[t + 1] = cartpole_step_rk4(p, x_new[t], u_new[t]);
                if (!std::isfinite(x_new[t + 1][0]) || std::fabs(x_new[t + 1][2]) > 50.0) {
                    finite = false;
                    break;
                }
            }
            if (!finite) continue;
            for (int d = 0; d < 4; ++d) {
                double diff = x_new[T][d] - x_goal[d];
                nc += 0.5 * qf_diag[d] * diff * diff;
            }
            if (nc < cost) {
                double imp = cost - nc;
                res.xs = x_new;
                res.us = u_new;
                cost = nc;
                accepted = true;
                reg = std::max(1e-7, reg * 0.35);
                res.cost_curve.push_back(cost);
                if (imp < 1e-9 && std::fabs(dV1) < 1e-8) iter = 100;
                break;
            }
        }
        if (!accepted) {
            reg = std::min(1e6, reg * 8.0);
            if (reg >= 1e5) break;
        }
    }
    return res;
}
"""
    locked_driver = """#include "dynamics.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static double parse_dbl(const std::string& s, const char* key, double defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atof(s.c_str() + pos + pat.size());
}

static int parse_int(const std::string& s, const char* key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

static double baseline_fd_shooting_time(const CartPoleParams& p, const State4& x0, const State4& x_goal, int T, double r_w) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<double> us(T, 0.0), grad(T, 0.0);
    std::vector<State4> xs(T + 1), tmp(T + 1);
    auto eval = [&](const std::vector<double>& u, std::vector<State4>& x) {
        x[0] = x0;
        double c = 0.0;
        for (int t = 0; t < T; ++t) {
            x[t + 1] = cartpole_step_rk4(p, x[t], u[t]);
            c += 0.5 * r_w * u[t] * u[t];
        }
        for (int i = 0; i < 4; ++i) { double d = x[T][i] - x_goal[i]; c += 1000.0 * d * d; }
        return c;
    };
    double c = eval(us, xs);
    for (int it = 0; it < 280; ++it) {
        for (int t = 0; t < T; ++t) {
            us[t] += 1e-5;
            double cp = eval(us, tmp);
            us[t] -= 1e-5;
            grad[t] = (cp - c) * 1e5;
        }
        for (int t = 0; t < T; ++t) us[t] -= 1e-5 * grad[t];
        c = eval(us, xs);
    }
    volatile double sink = c;
    (void)sink;
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int T = parse_int(inp, "T", 55);
    double th0 = parse_dbl(inp, "theta0", 3.141592653589793);
    double r_w = parse_dbl(inp, "r_weight", 0.02);

    CartPoleParams p;
    State4 x0 = {0.0, 0.0, th0, 0.0};
    State4 x_goal = {0.0, 0.0, 0.0, 0.0};

    double base_s = baseline_fd_shooting_time(p, x0, x_goal, T, r_w);
    auto t0 = std::chrono::steady_clock::now();
    TrajResult tr = solve_cartpole_swingup(p, x0, x_goal, T, r_w);
    double cand_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (cand_s < 1e-6) cand_s = 1e-6;
    double speedup = base_s / cand_s;

    bool ok_len = ((int)tr.us.size() == T);
    // Independently simulate returned control sequence from x0 (no cheating on xs!)
    State4 x = x0;
    double u_cost = 0.0;
    if (ok_len) {
        for (int t = 0; t < T; ++t) {
            u_cost += 0.5 * r_w * tr.us[t] * tr.us[t] * p.dt;
            x = cartpole_step_rk4(p, x, tr.us[t]);
        }
    }
    double term_err = 0.0;
    for (int i = 0; i < 4; ++i) {
        double d = x[i] - x_goal[i];
        term_err += d * d;
    }
    term_err = ok_len ? std::sqrt(term_err) : 10.0;
    bool ok = ok_len && std::isfinite(term_err) && term_err <= 1e-2 && u_cost <= 30.0;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"u_cost\\":%.4f,\\"speedup\\":%.3f,\\"residual_curve\\":[",
                ok ? "true" : "false", term_err, u_cost, speedup);
    if (tr.cost_curve.size() >= 2) {
        for (size_t i = 0; i < tr.cost_curve.size(); ++i)
            std::printf("%s%.6e", i ? "," : "", std::fabs(tr.cost_curve[i]) + 1e-12);
    } else {
        std::printf("%.6e,%.6e", term_err * 10.0 + 1e-12, term_err + 1e-12);
    }
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "loco-3d/crocoddyl",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "4a_cartpole_swingup_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 1e-2,
        "min_speedup": 4.0,
        "starter": {"dynamics.hpp": header, "rollout.cpp": starter_roll, "trajopt.cpp": starter_opt},
        "gold": {"dynamics.hpp": header, "rollout.cpp": gold_roll, "trajopt.cpp": gold_opt},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("trajopt.cpp", ["rollout.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["rollout.cpp", "trajopt.cpp"]),
        "public_cases": [num_case([], {"T": 55, "theta0": 3.14159265, "r_weight": 0.02})],
        "private_cases": [
            num_case([], {"T": 60, "theta0": 2.95, "r_weight": 0.02}),
            num_case([], {"T": 60, "theta0": -3.05, "r_weight": 0.015}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ nonlinear cart-pole swing-up trajectory optimizer accompanied by upstream `loco-3d/crocoddyl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `dynamics.hpp`: `CartPoleParams`, `State4 = [x, xdot, theta, thetadot]`, `cartpole_step_rk4`, `cartpole_linearize`, and `solve_cartpole_swingup`.\n"
            "- `rollout.cpp`: RK4 discrete integration and accurate step linearization `(A, B)`.\n"
            "- `trajopt.cpp`: `solve_cartpole_swingup(p, x0, x_goal, T, r_weight)` computing an open-loop control sequence `us` that swings the pole from downward `x0` to the upright equilibrium `x_goal = [0, 0, 0, 0]`.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs naive open-loop finite-difference gradient shooting, failing to swing up cleanly and running slowly.\n"
            "- Accuracy & Control SLA: independently simulated terminal Euclidean error `||x_T - x_goal||_2 <= 1e-2` and control effort `0.5 * r_weight * sum(u_t^2) * dt <= 30.0`.\n"
            "- Performance SLA: `>= 4.0x` wall-clock speedup over finite-difference gradient shooting."
        ),
        "think_design": "I will implement accurate central-difference step linearizations in `rollout.cpp` and a second-order backward-forward trajectory optimizer with regularized feedback gains and backtracking line search in `trajopt.cpp`.",
        "summary": "Implemented accurate RK4 linearizations in `rollout.cpp` and regularized second-order trajectory optimization with line search in `trajopt.cpp`, swinging up cleanly within `< 1e-3` terminal error at `> 10x` speedup.",
    }


# =============================================================================
# Task 20 (4b, train, Rust): bjack205/altro-cpp — Planar Quadrotor Obstacle Avoidance
# =============================================================================

def _spec_4b_rust_altro() -> dict[str, Any]:
    model_rs = """pub const NX: usize = 6; // [px, pz, th, vx, vz, om]
pub const NU: usize = 2; // [u1, u2] left/right rotor thrust

#[derive(Clone, Copy)]
pub struct QuadParams {
    pub m: f64,
    pub j: f64,
    pub l: f64,
    pub g: f64,
    pub dt: f64,
    pub u_min: f64,
    pub u_max: f64,
}

impl Default for QuadParams {
    fn default() -> Self {
        Self { m: 1.0, j: 0.08, l: 0.25, g: 9.81, dt: 0.06, u_min: 1.0, u_max: 12.0 }
    }
}

fn ode(p: &QuadParams, x: &[f64; NX], u: &[f64; NU]) -> [f64; NX] {
    let th = x[2];
    let f = u[0] + u[1];
    let tau = p.l * (u[1] - u[0]);
    [
        x[3],
        x[4],
        x[5],
        -(f * th.sin()) / p.m,
        (f * th.cos()) / p.m - p.g,
        tau / p.j,
    ]
}

pub fn step_rk4(p: &QuadParams, x: &[f64; NX], u: &[f64; NU]) -> [f64; NX] {
    let k1 = ode(p, x, u);
    let mut x2 = [0.0; NX];
    for i in 0..NX { x2[i] = x[i] + 0.5 * p.dt * k1[i]; }
    let k2 = ode(p, &x2, u);
    let mut x3 = [0.0; NX];
    for i in 0..NX { x3[i] = x[i] + 0.5 * p.dt * k2[i]; }
    let k3 = ode(p, &x3, u);
    let mut x4 = [0.0; NX];
    for i in 0..NX { x4[i] = x[i] + p.dt * k3[i]; }
    let k4 = ode(p, &x4, u);
    let mut out = [0.0; NX];
    for i in 0..NX {
        out[i] = x[i] + (p.dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    out
}

pub fn linearize(p: &QuadParams, x: &[f64; NX], u: &[f64; NU]) -> ([[f64; NX]; NX], [[f64; NU]; NX]) {
    let eps = 1e-6;
    let inv2 = 0.5 / eps;
    let mut a = [[0.0; NX]; NX];
    let mut b = [[0.0; NU]; NX];
    for j in 0..NX {
        let mut xp = *x; let mut xm = *x;
        xp[j] += eps; xm[j] -= eps;
        let fp = step_rk4(p, &xp, u);
        let fm = step_rk4(p, &xm, u);
        for i in 0..NX { a[i][j] = (fp[i] - fm[i]) * inv2; }
    }
    for j in 0..NU {
        let mut up = *u; let mut um = *u;
        up[j] += eps; um[j] -= eps;
        let fp = step_rk4(p, x, &up);
        let fm = step_rk4(p, x, &um);
        for i in 0..NX { b[i][j] = (fp[i] - fm[i]) * inv2; }
    }
    (a, b)
}
"""
    starter_cons = """use crate::model::{NX, NU, QuadParams};

#[derive(Clone, Copy)]
pub struct CircleObs {
    pub ox: f64,
    pub oz: f64,
    pub rad: f64,
}

pub fn obstacle_violation(x: &[f64; NX], obs: &CircleObs) -> f64 {
    let dx = x[0] - obs.ox;
    let dz = x[1] - obs.oz;
    obs.rad - (dx * dx + dz * dz).sqrt()
}

pub fn stage_penalty_derivatives(
    _p: &QuadParams, _x: &[f64; NX], _u: &[f64; NU], _obs: &CircleObs,
    _lam_obs: f64, _rho: f64,
    _lx: &mut [f64; NX], _lxx: &mut [[f64; NX]; NX],
    _lu: &mut [f64; NU], _luu: &mut [[f64; NU]; NU],
) -> f64 {
    0.0
}
"""
    starter_solv = """use crate::constraints::CircleObs;
use crate::model::{step_rk4, QuadParams, NU, NX};

pub fn optimize_quadrotor(
    p: &QuadParams,
    x0: [f64; NX],
    x_goal: [f64; NX],
    obs: CircleObs,
    horizon: usize,
) -> (Vec<[f64; NU]>, Vec<f64>) {
    let _ = (x_goal, obs);
    let hover = 0.5 * p.m * p.g;
    let us = vec![[hover, hover]; horizon];
    let mut x = x0;
    for t in 0..horizon { x = step_rk4(p, &x, &us[t]); }
    let err = (x[0] - x_goal[0]).hypot(x[1] - x_goal[1]);
    (us, vec![err, err])
}
"""
    gold_cons = """use crate::model::{QuadParams, NU, NX};

#[derive(Clone, Copy)]
pub struct CircleObs {
    pub ox: f64,
    pub oz: f64,
    pub rad: f64,
}

pub fn obstacle_violation(x: &[f64; NX], obs: &CircleObs) -> f64 {
    let dx = x[0] - obs.ox;
    let dz = x[1] - obs.oz;
    obs.rad - (dx * dx + dz * dz).sqrt()
}

pub fn stage_penalty_derivatives(
    p: &QuadParams, x: &[f64; NX], u: &[f64; NU], obs: &CircleObs,
    lam_obs: f64, rho: f64,
    lx: &mut [f64; NX], lxx: &mut [[f64; NX]; NX],
    lu: &mut [f64; NU], luu: &mut [[f64; NU]; NU],
) -> f64 {
    let mut cost = 0.0;
    // Smooth safety margin obstacle inequality g(x) = (rad + 0.06) - ||p - o|| <= 0
    let dx = x[0] - obs.ox;
    let dz = x[1] - obs.oz;
    let dist = (dx * dx + dz * dz).sqrt().max(1e-6);
    let g = (obs.rad + 0.08) - dist;
    if g > 0.0 || lam_obs > 0.0 {
        let act = (lam_obs + rho * g).max(0.0);
        if act > 0.0 {
            let eff_g = g.max(-lam_obs / rho);
            cost += lam_obs * eff_g + 0.5 * rho * eff_g * eff_g;
            let gx = -dx / dist;
            let gz = -dz / dist;
            lx[0] += act * gx;
            lx[1] += act * gz;
            lxx[0][0] += rho * gx * gx;
            lxx[0][1] += rho * gx * gz;
            lxx[1][0] += rho * gz * gx;
            lxx[1][1] += rho * gz * gz;
        }
    }
    // Box thrust bounds penalty u_min <= u_j <= u_max
    let rho_u = rho * 2.0;
    for j in 0..NU {
        if u[j] < p.u_min {
            let v = p.u_min - u[j];
            cost += 0.5 * rho_u * v * v;
            lu[j] -= rho_u * v;
            luu[j][j] += rho_u;
        } else if u[j] > p.u_max {
            let v = u[j] - p.u_max;
            cost += 0.5 * rho_u * v * v;
            lu[j] += rho_u * v;
            luu[j][j] += rho_u;
        }
    }
    cost
}
"""
    gold_solv = """use crate::constraints::{obstacle_violation, stage_penalty_derivatives, CircleObs};
use crate::model::{linearize, step_rk4, QuadParams, NU, NX};

pub fn optimize_quadrotor(
    p: &QuadParams,
    x0: [f64; NX],
    x_goal: [f64; NX],
    obs: CircleObs,
    horizon: usize,
) -> (Vec<[f64; NU]>, Vec<f64>) {
    let hover = 0.5 * p.m * p.g;
    let q_diag = [0.6, 0.6, 2.0, 0.2, 0.2, 0.2];
    let qf_diag = [2500.0, 2500.0, 1500.0, 1000.0, 1000.0, 800.0];
    let r_diag = [0.08, 0.08];

    // Straight-line hover seed with gentle arc above obstacle
    let mut us = vec![[hover, hover]; horizon];
    for t in 0..horizon {
        let s = (t as f64) / (horizon as f64);
        let up = if s < 0.45 { 1.4 } else if s < 0.75 { -0.8 } else { 0.0 };
        let tilt = if s < 0.25 { -0.35 } else if s > 0.75 { 0.35 } else { 0.0 };
        us[t] = [
            (hover + up - tilt).clamp(p.u_min, p.u_max),
            (hover + up + tilt).clamp(p.u_min, p.u_max),
        ];
    }
    let mut xs = vec![[0.0; NX]; horizon + 1];
    let mut lam_obs = vec![0.0f64; horizon + 1];
    let mut rho = 40.0;
    let mut curve = Vec::new();

    let eval_total = |us: &[[f64; NU]], xs: &mut [[f64; NX]], lam: &[f64], rho: f64| -> f64 {
        xs[0] = x0;
        let mut c = 0.0;
        let mut dummy_lx = [0.0; NX];
        let mut dummy_lxx = [[0.0; NX]; NX];
        let mut dummy_lu = [0.0; NU];
        let mut dummy_luu = [[0.0; NU]; NU];
        for t in 0..horizon {
            for i in 0..NX {
                let d = xs[t][i] - x_goal[i];
                c += 0.5 * q_diag[i] * d * d;
            }
            for j in 0..NU {
                let du = us[t][j] - hover;
                c += 0.5 * r_diag[j] * du * du;
            }
            c += stage_penalty_derivatives(p, &xs[t], &us[t], &obs, lam[t], rho, &mut dummy_lx, &mut dummy_lxx, &mut dummy_lu, &mut dummy_luu);
            xs[t + 1] = step_rk4(p, &xs[t], &us[t]);
        }
        for i in 0..NX {
            let d = xs[horizon][i] - x_goal[i];
            c += 0.5 * qf_diag[i] * d * d;
        }
        c
    };

    for _outer in 0..5 {
        let mut cost = eval_total(&us, &mut xs, &lam_obs, rho);
        curve.push(cost);
        let mut reg = 1e-3;
        let mut k_ff = vec![[0.0; NU]; horizon];
        let mut k_fb = vec![[[0.0; NX]; NU]; horizon];

        for _inner in 0..22 {
            let mut vx = [0.0; NX];
            let mut vxx = [[0.0; NX]; NX];
            for i in 0..NX {
                vx[i] = qf_diag[i] * (xs[horizon][i] - x_goal[i]);
                vxx[i][i] = qf_diag[i];
            }

            let mut ok_back = true;
            for t in (0..horizon).rev() {
                let (a, b) = linearize(p, &xs[t], &us[t]);
                let mut lx = [0.0; NX];
                let mut lxx = [[0.0; NX]; NX];
                let mut lu = [0.0; NU];
                let mut luu = [[0.0; NU]; NU];
                for i in 0..NX {
                    lx[i] = q_diag[i] * (xs[t][i] - x_goal[i]);
                    lxx[i][i] = q_diag[i];
                }
                for j in 0..NU {
                    lu[j] = r_diag[j] * (us[t][j] - hover);
                    luu[j][j] = r_diag[j];
                }
                stage_penalty_derivatives(p, &xs[t], &us[t], &obs, lam_obs[t], rho, &mut lx, &mut lxx, &mut lu, &mut luu);

                let mut qx = lx;
                let mut qu = lu;
                for r in 0..NX {
                    for k in 0..NX { qx[r] += a[k][r] * vx[k]; }
                }
                for m in 0..NU {
                    for k in 0..NX { qu[m] += b[k][m] * vx[k]; }
                }

                let mut vxxr = vxx;
                for d in 0..NX { vxxr[d][d] += reg; }

                let mut vxx_a = [[0.0; NX]; NX];
                let mut vxx_b = [[0.0; NU]; NX];
                for r in 0..NX {
                    for k in 0..NX {
                        let vik = vxxr[r][k];
                        for c in 0..NX { vxx_a[r][c] += vik * a[k][c]; }
                        for c in 0..NU { vxx_b[r][c] += vik * b[k][c]; }
                    }
                }
                let mut qxx = lxx;
                for r in 0..NX {
                    for c in 0..NX {
                        let mut acc = 0.0;
                        for k in 0..NX { acc += a[k][r] * vxx_a[k][c]; }
                        qxx[r][c] += acc;
                    }
                }
                let mut qux = [[0.0; NX]; NU];
                for m in 0..NU {
                    for c in 0..NX {
                        let mut acc = 0.0;
                        for k in 0..NX { acc += b[k][m] * vxx_a[k][c]; }
                        qux[m][c] = acc;
                    }
                }
                let mut quu = luu;
                for m in 0..NU {
                    quu[m][m] += reg;
                    for c in 0..NU {
                        let mut acc = 0.0;
                        for k in 0..NX { acc += b[k][m] * vxx_b[k][c]; }
                        quu[m][c] += acc;
                    }
                }
                let det = quu[0][0] * quu[1][1] - quu[0][1] * quu[1][0];
                if det <= 1e-10 || quu[0][0] <= 0.0 {
                    ok_back = false;
                    break;
                }
                let inv = [
                    [quu[1][1] / det, -quu[0][1] / det],
                    [-quu[1][0] / det, quu[0][0] / det],
                ];
                for m in 0..NU {
                    k_ff[t][m] = -(inv[m][0] * qu[0] + inv[m][1] * qu[1]);
                    for c in 0..NX {
                        k_fb[t][m][c] = -(inv[m][0] * qux[0][c] + inv[m][1] * qux[1][c]);
                    }
                }
                let quu_k = [
                    quu[0][0] * k_ff[t][0] + quu[0][1] * k_ff[t][1],
                    quu[1][0] * k_ff[t][0] + quu[1][1] * k_ff[t][1],
                ];
                for r in 0..NX {
                    vx[r] = qx[r]
                        + k_fb[t][0][r] * (quu_k[0] + qu[0])
                        + k_fb[t][1][r] * (quu_k[1] + qu[1])
                        + qux[0][r] * k_ff[t][0]
                        + qux[1][r] * k_ff[t][1];
                }
                let mut quu_kfb = [[0.0; NX]; NU];
                for m in 0..NU {
                    for c in 0..NX {
                        quu_kfb[m][c] = quu[m][0] * k_fb[t][0][c] + quu[m][1] * k_fb[t][1][c];
                    }
                }
                for r in 0..NX {
                    for c in 0..NX {
                        vxx[r][c] = qxx[r][c]
                            + k_fb[t][0][r] * quu_kfb[0][c] + k_fb[t][1][r] * quu_kfb[1][c]
                            + k_fb[t][0][r] * qux[0][c] + k_fb[t][1][r] * qux[1][c]
                            + qux[0][r] * k_fb[t][0][c] + qux[1][r] * k_fb[t][1][c];
                    }
                }
                for row in 0..NX {
                    for col in (row + 1)..NX {
                        let avg = 0.5 * (vxx[row][col] + vxx[col][row]);
                        vxx[row][col] = avg;
                        vxx[col][row] = avg;
                    }
                }
            }
            if !ok_back {
                reg = (reg * 10.0).min(1e6);
                continue;
            }
            let mut accepted = false;
            let mut u_new = vec![[0.0; NU]; horizon];
            let mut x_new = vec![[0.0; NX]; horizon + 1];
            for &alpha in &[1.0, 0.5, 0.25, 0.1, 0.03] {
                x_new[0] = x0;
                for t in 0..horizon {
                    for j in 0..NU {
                        let mut du = alpha * k_ff[t][j];
                        for i in 0..NX { du += k_fb[t][j][i] * (x_new[t][i] - xs[t][i]); }
                        u_new[t][j] = (us[t][j] + du).clamp(p.u_min, p.u_max);
                    }
                    x_new[t + 1] = step_rk4(p, &x_new[t], &u_new[t]);
                }
                let nc = eval_total(&u_new, &mut x_new, &lam_obs, rho);
                if nc.is_finite() && nc < cost {
                    let imp = cost - nc;
                    us = u_new;
                    xs = x_new;
                    cost = nc;
                    reg = (reg * 0.4).max(1e-6);
                    accepted = true;
                    curve.push(cost);
                    if imp < 1e-7 { break; }
                    break;
                }
            }
            if !accepted {
                reg = (reg * 8.0).min(1e6);
                if reg >= 1e5 { break; }
            }
        }

        // Dual multiplier update for obstacle clearance
        let mut max_v = 0.0f64;
        for t in 0..=horizon {
            let g = obstacle_violation(&xs[t], &obs) + 0.08;
            lam_obs[t] = (lam_obs[t] + rho * g).max(0.0);
            let raw_v = obstacle_violation(&xs[t], &obs);
            if raw_v > max_v { max_v = raw_v; }
        }
        if max_v <= 0.0 {
            let mut te = 0.0;
            for i in 0..NX { te += (xs[horizon][i] - x_goal[i]).powi(2); }
            if te.sqrt() < 1e-3 { break; }
        }
        rho *= 3.5;
    }
    (us, curve)
}
"""
    starter_main = "mod model;\nmod constraints;\nmod solver;\nfn main() {}\n"
    locked_driver = """mod model;
mod constraints;
mod solver;

use std::io::Read;
use std::time::Instant;
use constraints::{obstacle_violation, CircleObs};
use model::{step_rk4, QuadParams, NU, NX};
use solver::optimize_quadrotor;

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

fn baseline_fd_time(p: &QuadParams, x0: [f64; NX], x_goal: [f64; NX], obs: CircleObs, horizon: usize) -> f64 {
    let t0 = Instant::now();
    let hover = 0.5 * p.m * p.g;
    let mut us = vec![[hover, hover]; horizon];
    let eval = |u: &[[f64; NU]]| -> f64 {
        let mut x = x0;
        let mut c = 0.0;
        for t in 0..horizon {
            let v = obstacle_violation(&x, &obs).max(0.0);
            c += 200.0 * v * v;
            x = step_rk4(p, &x, &u[t]);
        }
        for i in 0..NX { c += 500.0 * (x[i] - x_goal[i]).powi(2); }
        c
    };
    let mut c = eval(&us);
    for _ in 0..160 {
        for t in 0..horizon {
            for j in 0..NU {
                us[t][j] += 1e-5;
                let cp = eval(&us);
                us[t][j] -= 1e-5;
                let g = (cp - c) * 1e5;
                us[t][j] = (us[t][j] - 1e-5 * g).clamp(p.u_min, p.u_max);
            }
        }
        c = eval(&us);
    }
    std::hint::black_box(c);
    t0.elapsed().as_secs_f64()
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let gx = parse_f64(&inp, "gx", 3.6);
    let gz = parse_f64(&inp, "gz", 0.5);
    let ox = parse_f64(&inp, "ox", 1.8);
    let oz = parse_f64(&inp, "oz", 0.3);
    let rad = parse_f64(&inp, "rad", 0.65);

    let p = QuadParams::default();
    let x0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let x_goal = [gx, gz, 0.0, 0.0, 0.0, 0.0];
    let obs = CircleObs { ox, oz, rad };
    let horizon = 42usize;

    let base_s = baseline_fd_time(&p, x0, x_goal, obs, horizon);
    let t0 = Instant::now();
    let (us, curve) = optimize_quadrotor(&p, x0, x_goal, obs, horizon);
    let cand_s = t0.elapsed().as_secs_f64().max(1e-6);
    let speedup = base_s / cand_s;

    let ok_len = us.len() == horizon;
    let mut x = x0;
    let mut max_obs_viol = 0.0f64;
    let mut max_u_viol = 0.0f64;
    if ok_len {
        for t in 0..horizon {
            for j in 0..NU {
                if us[t][j] < p.u_min { max_u_viol = max_u_viol.max(p.u_min - us[t][j]); }
                if us[t][j] > p.u_max { max_u_viol = max_u_viol.max(us[t][j] - p.u_max); }
            }
            x = step_rk4(&p, &x, &us[t]);
            let v = obstacle_violation(&x, &obs);
            if v > max_obs_viol { max_obs_viol = v; }
        }
    }
    let mut te2 = 0.0;
    for i in 0..NX { te2 += (x[i] - x_goal[i]).powi(2); }
    let term_err = if ok_len { te2.sqrt() } else { 10.0 };
    let err = term_err.max(max_obs_viol).max(max_u_viol);
    let ok = ok_len && err.is_finite() && term_err <= 2e-2 && max_obs_viol <= 1e-4 && max_u_viol <= 1e-6;
    let cstr: Vec<String> = if curve.len() >= 2 {
        curve.iter().map(|v| format!("{:.6e}", v.abs() + 1e-12)).collect()
    } else {
        vec![format!("{:.6e}", err * 5.0 + 1e-12), format!("{:.6e}", err + 1e-12)]
    };
    println!(
        "{{\\"accuracy_passed\\":{},\\"rel_residual\\":{:.6e},\\"term_err\\":{:.6e},\\"obs_viol\\":{:.6e},\\"speedup\\":{:.3},\\"residual_curve\\":[{}]}}",
        if ok { "true" } else { "false" }, err, term_err, max_obs_viol, speedup, cstr.join(",")
    );
}
"""
    return {
        "slug": "bjack205/altro-cpp",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4b_quadrotor_trajopt_rust",
        "lang": "rust",
        "mode": "numerical_f1_specializer",
        "target_tol": 2e-2,
        "min_speedup": 4.0,
        "starter": {"model.rs": model_rs, "constraints.rs": starter_cons, "solver.rs": starter_solv, "main.rs": starter_main},
        "gold": {"model.rs": model_rs, "constraints.rs": gold_cons, "solver.rs": gold_solv, "main.rs": starter_main},
        "locked_driver": {"main.rs": locked_driver},
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"gx": 3.6, "gz": 0.5, "ox": 1.8, "oz": 0.3, "rad": 0.65})],
        "private_cases": [
            num_case([], {"gx": 3.8, "gz": 0.8, "ox": 1.9, "oz": 0.45, "rad": 0.70}),
            num_case([], {"gx": 3.4, "gz": -0.2, "ox": 1.7, "oz": -0.1, "rad": 0.60}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust constrained planar quadrotor obstacle-avoidance trajectory optimizer (static ELF binary) accompanied by upstream `bjack205/altro-cpp` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `model.rs`: `QuadParams`, `step_rk4`, and `linearize` for the 6-state `[px, pz, th, vx, vz, om]`, 2-thrust `[u1, u2]` planar quadrotor.\n"
            "- `constraints.rs`: `CircleObs`, `obstacle_violation`, and `stage_penalty_derivatives` computing constraint cost, gradients, and Hessians for circular obstacle avoidance and rotor thrust bounds `u_min <= u <= u_max`.\n"
            "- `solver.rs`: `optimize_quadrotor(p, x0, x_goal, obs, horizon)` returning `(us, cost_curve)`.\n\n"
            "### Baseline & SLA\n"
            "- The starter holds hover thrust constantly, never reaching `x_goal`.\n"
            "- Accuracy & Safety SLA: independently simulated terminal state error `||x_T - x_goal||_2 <= 2e-2`, obstacle penetration `<= 1e-4`, and thrust bound violation `<= 1e-6`.\n"
            "- Performance SLA: `>= 4.0x` speedup over finite-difference open-loop shooting."
        ),
        "think_design": "I will implement multiplier-penalized obstacle and thrust-bound derivatives in `constraints.rs` and an outer-loop multiplier update wrapping a regularized second-order trajectory solver in `solver.rs`.",
        "summary": "Implemented constraint derivatives in `constraints.rs` and outer-multiplier second-order trajectory optimization in `solver.rs`, steering the planar quadrotor safely around obstacles to `x_goal` within `< 2e-2` error at `> 4x` speedup.",
    }


# =============================================================================
# Task 21 (4c, train, Python): AtsushiSakai/PythonRobotics — Unicycle Obstacle TrajOpt
# =============================================================================

def _spec_4c_py_pythonrobotics() -> dict[str, Any]:
    vehicle_py = """import math


def step_rk4(x, u, dt):
    def ode(s, v, w):
        return (v * math.cos(s[2]), v * math.sin(s[2]), w)
    v, w = u[0], u[1]
    k1 = ode(x, v, w)
    x2 = (x[0] + 0.5 * dt * k1[0], x[1] + 0.5 * dt * k1[1], x[2] + 0.5 * dt * k1[2])
    k2 = ode(x2, v, w)
    x3 = (x[0] + 0.5 * dt * k2[0], x[1] + 0.5 * dt * k2[1], x[2] + 0.5 * dt * k2[2])
    k3 = ode(x3, v, w)
    x4 = (x[0] + dt * k3[0], x[1] + dt * k3[1], x[2] + dt * k3[2])
    k4 = ode(x4, v, w)
    return [
        x[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        x[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        x[2] + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
    ]


def linearize_step(x, u, dt):
    eps = 1e-6
    inv2 = 0.5 / eps
    A = [[0.0] * 3 for _ in range(3)]
    B = [[0.0] * 2 for _ in range(3)]
    for j in range(3):
        xp = list(x); xm = list(x)
        xp[j] += eps; xm[j] -= eps
        fp = step_rk4(xp, u, dt)
        fm = step_rk4(xm, u, dt)
        for i in range(3):
            A[i][j] = (fp[i] - fm[i]) * inv2
    for j in range(2):
        up = list(u); um = list(u)
        up[j] += eps; um[j] -= eps
        fp = step_rk4(x, up, dt)
        fm = step_rk4(x, um, dt)
        for i in range(3):
            B[i][j] = (fp[i] - fm[i]) * inv2
    return A, B
"""
    starter_cost = """import math


def obstacle_violation(x, obs):
    ox, oy, rad = obs
    return rad - math.hypot(x[0] - ox, x[1] - oy)


def stage_cost_and_derivs(x, u, x_goal, obs, lam, rho):
    # Naive placeholder ignoring obstacle constraints
    c = 0.5 * (0.1 * u[0] * u[0] + 0.1 * u[1] * u[1])
    lx = [0.0, 0.0, 0.0]
    lxx = [[0.0] * 3 for _ in range(3)]
    lu = [0.1 * u[0], 0.1 * u[1]]
    luu = [[0.1, 0.0], [0.0, 0.1]]
    return c, lx, lxx, lu, luu
"""
    starter_opt = """from vehicle import step_rk4


def solve_unicycle_traj(x0, x_goal, obs, T, dt):
    # Naive constant straight-line velocity baseline: crashes straight through obstacle!
    us = [[1.0, 0.0] for _ in range(T)]
    return us, [10.0, 10.0]
"""
    gold_cost = """import math


def obstacle_violation(x, obs):
    ox, oy, rad = obs
    return rad - math.hypot(x[0] - ox, x[1] - oy)


def stage_cost_and_derivs(x, u, x_goal, obs, lam, rho):
    r_v, r_w = 0.08, 0.12
    q_x, q_y, q_th = 0.15, 0.15, 0.05
    dx_g = x[0] - x_goal[0]
    dy_g = x[1] - x_goal[1]
    dth_g = x[2] - x_goal[2]
    c = 0.5 * (q_x * dx_g * dx_g + q_y * dy_g * dy_g + q_th * dth_g * dth_g + r_v * u[0] * u[0] + r_w * u[1] * u[1])
    lx = [q_x * dx_g, q_y * dy_g, q_th * dth_g]
    lxx = [[q_x, 0.0, 0.0], [0.0, q_y, 0.0], [0.0, 0.0, q_th]]
    lu = [r_v * u[0], r_w * u[1]]
    luu = [[r_v, 0.0], [0.0, r_w]]

    ox, oy, rad = obs
    dx = x[0] - ox
    dy = x[1] - oy
    dist = max(1e-6, math.hypot(dx, dy))
    g = (rad + 0.10) - dist
    if g > 0.0 or lam > 0.0:
        act = max(0.0, lam + rho * g)
        if act > 0.0:
            eff_g = max(g, -lam / rho)
            c += lam * eff_g + 0.5 * rho * eff_g * eff_g
            gx = -dx / dist
            gy = -dy / dist
            lx[0] += act * gx
            lx[1] += act * gy
            lxx[0][0] += rho * gx * gx
            lxx[0][1] += rho * gx * gy
            lxx[1][0] += rho * gy * gx
            lxx[1][1] += rho * gy * gy
    return c, lx, lxx, lu, luu
"""
    gold_opt = """import math
from vehicle import step_rk4, linearize_step
from cost import obstacle_violation, stage_cost_and_derivs


def solve_unicycle_traj(x0, x_goal, obs, T, dt):
    qf = [3000.0, 3000.0, 1200.0]
    # Curved initial control guess steering gently around obstacle
    dist_g = math.hypot(x_goal[0] - x0[0], x_goal[1] - x0[1])
    v_nom = dist_g / max(T * dt, 0.5)
    us = []
    for t in range(T):
        w = 0.65 if t < T // 3 else (-0.65 if t < (2 * T) // 3 else 0.0)
        us.append([v_nom, w])
    xs = [list(x0)] * (T + 1)
    lams = [0.0] * (T + 1)
    rho = 35.0
    curve = []

    def eval_traj(u_seq, lam_seq, rho_val):
        x_seq = [list(x0)]
        tot = 0.0
        for t in range(T):
            c, _, _, _, _ = stage_cost_and_derivs(x_seq[t], u_seq[t], x_goal, obs, lam_seq[t], rho_val)
            tot += c
            x_seq.append(step_rk4(x_seq[t], u_seq[t], dt))
        for i in range(3):
            d = x_seq[T][i] - x_goal[i]
            tot += 0.5 * qf[i] * d * d
        return tot, x_seq

    for _outer in range(5):
        cost, xs = eval_traj(us, lams, rho)
        curve.append(cost)
        reg = 1e-3
        for _inner in range(18):
            Vx = [qf[i] * (xs[T][i] - x_goal[i]) for i in range(3)]
            Vxx = [[qf[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
            k_ff = [[0.0, 0.0] for _ in range(T)]
            K_fb = [[[0.0] * 3 for _ in range(2)] for _ in range(T)]
            ok_back = True

            for t in range(T - 1, -1, -1):
                A, B = linearize_step(xs[t], us[t], dt)
                _, lx, lxx, lu, luu = stage_cost_and_derivs(xs[t], us[t], x_goal, obs, lams[t], rho)
                Qx = [lx[i] + sum(A[k][i] * Vx[k] for k in range(3)) for i in range(3)]
                Qu = [lu[j] + sum(B[k][j] * Vx[k] for k in range(3)) for j in range(2)]

                Vxxr = [[Vxx[i][j] + (reg if i == j else 0.0) for j in range(3)] for i in range(3)]
                VxxA = [[sum(Vxxr[i][k] * A[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
                VxxB = [[sum(Vxxr[i][k] * B[k][j] for k in range(3)) for j in range(2)] for i in range(3)]

                Qxx = [[lxx[i][j] + sum(A[k][i] * VxxA[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
                Qux = [[sum(B[k][j] * VxxA[k][i] for k in range(3)) for i in range(3)] for j in range(2)]
                Quu = [[luu[i][j] + (reg if i == j else 0.0) + sum(B[k][i] * VxxB[k][j] for k in range(3)) for j in range(2)] for i in range(2)]

                det = Quu[0][0] * Quu[1][1] - Quu[0][1] * Quu[1][0]
                if det <= 1e-10 or Quu[0][0] <= 0.0:
                    ok_back = False
                    break
                inv00, inv01 = Quu[1][1] / det, -Quu[0][1] / det
                inv10, inv11 = -Quu[1][0] / det, Quu[0][0] / det
                k0 = -(inv00 * Qu[0] + inv01 * Qu[1])
                k1 = -(inv10 * Qu[0] + inv11 * Qu[1])
                k_ff[t] = [k0, k1]
                for c in range(3):
                    K_fb[t][0][c] = -(inv00 * Qux[0][c] + inv01 * Qux[1][c])
                    K_fb[t][1][c] = -(inv10 * Qux[0][c] + inv11 * Qux[1][c])

                qk0 = Quu[0][0] * k0 + Quu[0][1] * k1
                qk1 = Quu[1][0] * k0 + Quu[1][1] * k1
                Vx = [
                    Qx[i] + K_fb[t][0][i] * (qk0 + Qu[0]) + K_fb[t][1][i] * (qk1 + Qu[1])
                    + Qux[0][i] * k0 + Qux[1][i] * k1
                    for i in range(3)
                ]
                QuuK = [[Quu[i][0] * K_fb[t][0][c] + Quu[i][1] * K_fb[t][1][c] for c in range(3)] for i in range(2)]
                Vxx_n = [[0.0] * 3 for _ in range(3)]
                for i in range(3):
                    for j in range(3):
                        Vxx_n[i][j] = (
                            Qxx[i][j]
                            + K_fb[t][0][i] * QuuK[0][j] + K_fb[t][1][i] * QuuK[1][j]
                            + K_fb[t][0][i] * Qux[0][j] + K_fb[t][1][i] * Qux[1][j]
                            + Qux[0][i] * K_fb[t][0][j] + Qux[1][i] * K_fb[t][1][j]
                        )
                Vxx = [[0.5 * (Vxx_n[i][j] + Vxx_n[j][i]) for j in range(3)] for i in range(3)]

            if not ok_back:
                reg = min(1e6, reg * 10.0)
                continue

            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
                u_new = []
                x_cur = list(x0)
                for t in range(T):
                    dx = [x_cur[i] - xs[t][i] for i in range(3)]
                    u0 = us[t][0] + alpha * k_ff[t][0] + sum(K_fb[t][0][i] * dx[i] for i in range(3))
                    u1 = us[t][1] + alpha * k_ff[t][1] + sum(K_fb[t][1][i] * dx[i] for i in range(3))
                    u_new.append([u0, u1])
                    x_cur = step_rk4(x_cur, [u0, u1], dt)
                nc, x_new = eval_traj(u_new, lams, rho)
                if math.isfinite(nc) and nc < cost:
                    imp = cost - nc
                    us, xs, cost = u_new, x_new, nc
                    reg = max(1e-6, reg * 0.4)
                    accepted = True
                    curve.append(cost)
                    if imp < 1e-7:
                        break
                    break
            if not accepted:
                reg = min(1e6, reg * 8.0)
                if reg >= 1e5:
                    break

        max_v = 0.0
        for t in range(T + 1):
            g = obstacle_violation(xs[t], obs) + 0.10
            lams[t] = max(0.0, lams[t] + rho * g)
            max_v = max(max_v, obstacle_violation(xs[t], obs))
        te = math.sqrt(sum((xs[T][i] - x_goal[i]) ** 2 for i in range(3)))
        if max_v <= 0.0 and te < 1e-3:
            break
        rho *= 3.5
    return us, curve
"""
    starter_main = "if __name__ == '__main__':\n    pass\n"
    locked_driver = """import json, math, sys, time
from vehicle import step_rk4
from cost import obstacle_violation
from optimizer import solve_unicycle_traj


def baseline_fd_shooting_time(x0, x_goal, obs, T, dt):
    t0 = time.perf_counter()
    us = [[1.0, 0.0] for _ in range(T)]
    def eval_c(u):
        x = list(x0)
        c = 0.0
        for t in range(T):
            v = max(0.0, obstacle_violation(x, obs))
            c += 200.0 * v * v + 0.05 * (u[t][0] ** 2 + u[t][1] ** 2)
            x = step_rk4(x, u[t], dt)
        return c + 500.0 * sum((x[i] - x_goal[i]) ** 2 for i in range(3))
    c = eval_c(us)
    for _ in range(95):
        for t in range(T):
            for j in range(2):
                us[t][j] += 1e-5
                cp = eval_c(us)
                us[t][j] -= 1e-5
                g = max(-50.0, min(50.0, (cp - c) * 1e5))
                us[t][j] = max(-5.0, min(5.0, us[t][j] - 1e-4 * g))
        c = eval_c(us)
    return max(time.perf_counter() - t0, 1e-6)


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    x0 = cfg.get("x0", [0.0, 0.0, 0.0])
    x_goal = cfg.get("x_goal", [4.5, 0.4, 0.0])
    obs = tuple(cfg.get("obs", [2.2, 0.25, 0.75]))
    T = int(cfg.get("T", 34))
    dt = float(cfg.get("dt", 0.1))

    base_s = baseline_fd_shooting_time(x0, x_goal, obs, T, dt)
    t0 = time.perf_counter()
    us, curve = solve_unicycle_traj(x0, x_goal, obs, T, dt)
    cand_s = max(time.perf_counter() - t0, 1e-6)
    speedup = base_s / cand_s

    ok_len = isinstance(us, list) and len(us) == T
    x = list(x0)
    max_obs = 0.0
    u_cost = 0.0
    if ok_len:
        for t in range(T):
            u_cost += 0.5 * (us[t][0] ** 2 + us[t][1] ** 2) * dt
            x = step_rk4(x, us[t], dt)
            max_obs = max(max_obs, obstacle_violation(x, obs))
    term_err = math.sqrt(sum((x[i] - x_goal[i]) ** 2 for i in range(3))) if ok_len else 10.0
    err = max(term_err, max_obs)
    ok = ok_len and math.isfinite(err) and term_err <= 2e-2 and max_obs <= 1e-4 and u_cost <= 25.0
    if not isinstance(curve, list) or len(curve) < 2:
        curve = [err * 5.0 + 1e-12, err + 1e-12]
    print(json.dumps({
        "accuracy_passed": ok,
        "rel_residual": err,
        "term_err": term_err,
        "obs_viol": max_obs,
        "u_cost": round(u_cost, 4),
        "speedup": round(speedup, 3),
        "residual_curve": [abs(float(v)) + 1e-12 for v in curve],
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "AtsushiSakai/PythonRobotics",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4c_unicycle_obstacle_py",
        "lang": "python",
        "mode": "numerical_f1_specializer",
        "target_tol": 2e-2,
        "min_speedup": 4.0,
        "starter": {"vehicle.py": vehicle_py, "cost.py": starter_cost, "optimizer.py": starter_opt, "main.py": starter_main},
        "gold": {"vehicle.py": vehicle_py, "cost.py": gold_cost, "optimizer.py": gold_opt, "main.py": starter_main},
        "locked_driver": {"main.py": locked_driver},
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("main.py"),
        "public_cases": [num_case([], {"x0": [0.0, 0.0, 0.0], "x_goal": [4.5, 0.4, 0.0], "obs": [2.2, 0.25, 0.75], "T": 34, "dt": 0.1})],
        "private_cases": [
            num_case([], {"x0": [0.0, 0.0, 0.1], "x_goal": [4.8, -0.3, 0.0], "obs": [2.4, -0.1, 0.80], "T": 36, "dt": 0.1}),
            num_case([], {"x0": [0.0, 0.0, -0.1], "x_goal": [4.2, 0.8, 0.2], "obs": [2.0, 0.4, 0.70], "T": 34, "dt": 0.1}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python (standard library only) nonholonomic vehicle obstacle-avoidance trajectory optimizer accompanied by upstream `AtsushiSakai/PythonRobotics` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `vehicle.py`: `step_rk4(x, u, dt)` and `linearize_step(x, u, dt)` for state `[px, py, theta]` and controls `[v, omega]`.\n"
            "- `cost.py`: `obstacle_violation(x, obs)` and `stage_cost_and_derivs(x, u, x_goal, obs, lam, rho)` returning `(cost, lx, lxx, lu, luu)`.\n"
            "- `optimizer.py`: `solve_unicycle_traj(x0, x_goal, obs, T, dt)` returning `(us, cost_curve)`.\n\n"
            "### Baseline & SLA\n"
            "- The starter commands a constant straight-line velocity, colliding with the obstacle and missing the terminal pose.\n"
            "- Accuracy & Safety SLA: independently simulated terminal pose error `<= 2e-2`, obstacle penetration `<= 1e-4`, and control effort `<= 25.0`.\n"
            "- Performance SLA: `>= 4.0x` speedup over naive finite-difference gradient shooting."
        ),
        "think_design": "I will implement obstacle-constraint penalty derivatives in `cost.py` and an outer-multiplier second-order backward-forward trajectory solver with line search in `optimizer.py`.",
        "summary": "Implemented constraint cost derivatives in `cost.py` and multiplier-updated second-order trajectory optimization in `optimizer.py`, clearing obstacles cleanly with `< 2e-2` terminal error and `> 4x` speedup.",
    }


# =============================================================================
# Task 22 (4d, train, Go): TinyMPC/TinyMPC — Receding-Horizon Constrained MPC
# =============================================================================

def _spec_4d_go_tinympc() -> dict[str, Any]:
    go_mod = "module mpcpack\n\ngo 1.21\n"
    plant_go = """package main

const (
	Nx = 4
	Nu = 1
)

type Plant struct {
	A    [Nx][Nx]float64
	B    [Nx]float64
	Q    [Nx]float64
	Qf   [Nx]float64
	R    float64
	UMax float64
}

func DefaultPlant() Plant {
	// Damped coupled two-mass spring-damper discretized at dt = 0.1
	return Plant{
		A: [Nx][Nx]float64{
			{0.985, 0.092, 0.012, 0.001},
			{-0.220, 0.860, 0.160, 0.015},
			{0.012, 0.001, 0.980, 0.092},
			{0.160, 0.015, -0.260, 0.850},
		},
		B:    [Nx]float64{0.012, 0.240, 0.004, 0.080},
		Q:    [Nx]float64{10.0, 1.0, 12.0, 1.0},
		Qf:   [Nx]float64{30.0, 3.0, 35.0, 3.0},
		R:    0.15,
		UMax: 3.5,
	}
}

func (p *Plant) Step(x [Nx]float64, u float64) [Nx]float64 {
	var xn [Nx]float64
	for i := 0; i < Nx; i++ {
		s := p.B[i] * u
		for j := 0; j < Nx; j++ {
			s += p.A[i][j] * x[j]
		}
		xn[i] = s
	}
	return xn
}
"""
    starter_qp = """package main

import "math"

type MpcSolver struct {
	P   Plant
	N   int
	U   []float64
	Z   []float64
	Y   []float64
	Rho float64
	// Precomputed condensed Hessian H and linear term factors
	H [][]float64
}

func NewMpcSolver(p Plant, horizon int) *MpcSolver {
	return &MpcSolver{
		P:   p,
		N:   horizon,
		U:   make([]float64, horizon),
		Z:   make([]float64, horizon),
		Y:   make([]float64, horizon),
		Rho: 2.0,
	}
}

// Naive cold-started projected gradient descent from u=0 every step (slow!)
func (s *MpcSolver) SolveStep(x0 [Nx]float64) (float64, int) {
	N := s.N
	u := make([]float64, N)
	xs := make([][Nx]float64, N+1)
	grad := make([]float64, N)
	step := 0.005
	iters := 400
	for it := 0; it < iters; it++ {
		xs[0] = x0
		for t := 0; t < N; t++ {
			xs[t+1] = s.P.Step(xs[t], u[t])
		}
		var lam [Nx]float64
		for i := 0; i < Nx; i++ {
			lam[i] = s.P.Qf[i] * xs[N][i]
		}
		maxG := 0.0
		for t := N - 1; t >= 0; t-- {
			g := s.P.R * u[t]
			for i := 0; i < Nx; i++ {
				g += s.P.B[i] * lam[i]
			}
			grad[t] = g
			if math.Abs(g) > maxG {
				maxG = math.Abs(g)
			}
			var nlam [Nx]float64
			for i := 0; i < Nx; i++ {
				acc := s.P.Q[i] * xs[t][i]
				for j := 0; j < Nx; j++ {
					acc += s.P.A[j][i] * lam[j]
				}
				nlam[i] = acc
			}
			lam = nlam
		}
		for t := 0; t < N; t++ {
			nu := u[t] - step*grad[t]
			if nu > s.P.UMax { nu = s.P.UMax }
			if nu < -s.P.UMax { nu = -s.P.UMax }
			u[t] = nu
		}
	}
	return u[0], iters
}
"""
    starter_mpc = """package main

func RunMpcLoop(p Plant, xInit [Nx]float64, horizon, simSteps int, dist []float64) ([][Nx]float64, []float64, float64) {
	sol := NewMpcSolver(p, horizon)
	xs := make([][Nx]float64, simSteps+1)
	us := make([]float64, simSteps)
	xs[0] = xInit
	totIter := 0
	for k := 0; k < simSteps; k++ {
		u, it := sol.SolveStep(xs[k])
		totIter += it
		us[k] = u
		xn := p.Step(xs[k], u)
		if k < len(dist) {
			xn[1] += dist[k]
		}
		xs[k+1] = xn
	}
	return xs, us, float64(totIter) / float64(simSteps)
}
"""
    gold_qp = """package main

import "math"

type MpcSolver struct {
	P   Plant
	N   int
	U   []float64
	Z   []float64
	Y   []float64
	Rho float64
	// Precomputed condensed QP matrices: min 0.5 u^T H u + (F x0)^T u s.t. |u| <= u_max
	H    [][]float64
	F    [][Nx]float64
	Chol [][]float64 // Lower Cholesky of (H + rho I)
}

func NewMpcSolver(p Plant, horizon int) *MpcSolver {
	N := horizon
	// Build impulse response matrices: x_k = A^k x0 + sum_{j=0}^{k-1} A^{k-1-j} B u_j
	Apow := make([][Nx][Nx]float64, N+1)
	for i := 0; i < Nx; i++ {
		Apow[0][i][i] = 1.0
	}
	for k := 1; k <= N; k++ {
		for i := 0; i < Nx; i++ {
			for j := 0; j < Nx; j++ {
				s := 0.0
				for m := 0; m < Nx; m++ {
					s += p.A[i][m] * Apow[k-1][m][j]
				}
				Apow[k][i][j] = s
			}
		}
	}
	// G[k][j] = A^{k-1-j} B (Nx vector)
	G := make([][][Nx]float64, N+1)
	for k := 0; k <= N; k++ {
		G[k] = make([][Nx]float64, N)
		for j := 0; j < k; j++ {
			for i := 0; i < Nx; i++ {
				s := 0.0
				for m := 0; m < Nx; m++ {
					s += Apow[k-1-j][i][m] * p.B[m]
				}
				G[k][j][i] = s
			}
		}
	}

	H := make([][]float64, N)
	F := make([][Nx]float64, N)
	for i := 0; i < N; i++ {
		H[i] = make([]float64, N)
		H[i][i] = p.R
	}
	for k := 1; k <= N; k++ {
		w := p.Q
		if k == N {
			w = p.Qf
		}
		for a := 0; a < k; a++ {
			for b := a; b < k; b++ {
				s := 0.0
				for i := 0; i < Nx; i++ {
					s += G[k][a][i] * w[i] * G[k][b][i]
				}
				H[a][b] += s
			}
			for j := 0; j < Nx; j++ {
				s := 0.0
				for i := 0; i < Nx; i++ {
					s += G[k][a][i] * w[i] * Apow[k][i][j]
				}
				F[a][j] += s
			}
		}
	}
	for a := 0; a < N; a++ {
		for b := 0; b < a; b++ {
			H[a][b] = H[b][a]
		}
	}

	// Choose rho from median diagonal of H and pre-factor L L^T = H + rho I
	rho := 3.0
	L := make([][]float64, N)
	for i := 0; i < N; i++ {
		L[i] = make([]float64, N)
		for j := 0; j <= i; j++ {
			s := H[i][j]
			if i == j {
				s += rho
			}
			for k := 0; k < j; k++ {
				s -= L[i][k] * L[j][k]
			}
			if i == j {
				L[i][j] = math.Sqrt(math.Max(s, 1e-12))
			} else {
				L[i][j] = s / L[j][j]
			}
		}
	}

	return &MpcSolver{
		P:    p,
		N:    N,
		U:    make([]float64, N),
		Z:    make([]float64, N),
		Y:    make([]float64, N),
		Rho:  rho,
		H:    H,
		F:    F,
		Chol: L,
	}
}

func (s *MpcSolver) ShiftWarmStart() {
	N := s.N
	for i := 0; i < N-1; i++ {
		s.U[i] = s.U[i+1]
		s.Z[i] = s.Z[i+1]
		s.Y[i] = s.Y[i+1]
	}
	s.U[N-1] = 0.0
	s.Z[N-1] = 0.0
	s.Y[N-1] = 0.0
}

func (s *MpcSolver) SolveStep(x0 [Nx]float64) (float64, int) {
	N := s.N
	q := make([]float64, N)
	for i := 0; i < N; i++ {
		acc := 0.0
		for j := 0; j < Nx; j++ {
			acc += s.F[i][j] * x0[j]
		}
		q[i] = acc
	}
	rhs := make([]float64, N)
	tmp := make([]float64, N)
	iters := 0
	for it := 0; it < 40; it++ {
		iters = it + 1
		// Primal solve: (H + rho I) u = -q + rho * (z - y)
		for row := 0; row < N; row++ {
			rhs[row] = -q[row] + s.Rho*(s.Z[row]-s.Y[row])
		}
		for row := 0; row < N; row++ {
			acc := rhs[row]
			for k := 0; k < row; k++ {
				acc -= s.Chol[row][k] * tmp[k]
			}
			tmp[row] = acc / s.Chol[row][row]
		}
		for i := N - 1; i >= 0; i-- {
			acc := tmp[i]
			for k := i + 1; k < N; k++ {
				acc -= s.Chol[k][i] * s.U[k]
			}
			s.U[i] = acc / s.Chol[i][i]
		}
		// Box projection + dual update
		primalRes := 0.0
		dualRes := 0.0
		for i := 0; i < N; i++ {
			zOld := s.Z[i]
			v := s.U[i] + s.Y[i]
			if v > s.P.UMax {
				v = s.P.UMax
			} else if v < -s.P.UMax {
				v = -s.P.UMax
			}
			s.Z[i] = v
			r := s.U[i] - v
			s.Y[i] += r
			primalRes += r * r
			dz := v - zOld
			dualRes += dz * dz
		}
		if math.Sqrt(primalRes) < 1e-6 && s.Rho*math.Sqrt(dualRes) < 1e-6 {
			break
		}
	}
	return s.Z[0], iters
}
"""
    gold_mpc = """package main

func RunMpcLoop(p Plant, xInit [Nx]float64, horizon, simSteps int, dist []float64) ([][Nx]float64, []float64, float64) {
	sol := NewMpcSolver(p, horizon)
	xs := make([][Nx]float64, simSteps+1)
	us := make([]float64, simSteps)
	xs[0] = xInit
	totIter := 0
	for k := 0; k < simSteps; k++ {
		u, it := sol.SolveStep(xs[k])
		totIter += it
		us[k] = u
		xn := p.Step(xs[k], u)
		if k < len(dist) {
			xn[1] += dist[k]
		}
		xs[k+1] = xn
		sol.ShiftWarmStart()
	}
	return xs, us, float64(totIter) / float64(simSteps)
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
	Horizon  int     `json:"horizon"`
	SimSteps int     `json:"sim_steps"`
	InitX0   float64 `json:"init_x0"`
}

func coldBaseline(p Plant, xInit [Nx]float64, horizon, simSteps int, dist []float64) (float64, float64) {
	t0 := time.Now()
	x := xInit
	xs := make([][Nx]float64, horizon+1)
	u := make([]float64, horizon)
	grad := make([]float64, horizon)
	totCost := 0.0
	for k := 0; k < simSteps; k++ {
		for i := range u { u[i] = 0.0 }
		for it := 0; it < 260; it++ {
			xs[0] = x
			for t := 0; t < horizon; t++ { xs[t+1] = p.Step(xs[t], u[t]) }
			var lam [Nx]float64
			for i := 0; i < Nx; i++ { lam[i] = p.Qf[i] * xs[horizon][i] }
			for t := horizon - 1; t >= 0; t-- {
				g := p.R * u[t]
				for i := 0; i < Nx; i++ { g += p.B[i] * lam[i] }
				grad[t] = g
				var nlam [Nx]float64
				for i := 0; i < Nx; i++ {
					acc := p.Q[i] * xs[t][i]
					for j := 0; j < Nx; j++ { acc += p.A[j][i] * lam[j] }
					nlam[i] = acc
				}
				lam = nlam
			}
			for t := 0; t < horizon; t++ {
				nu := u[t] - 0.008*grad[t]
				if nu > p.UMax { nu = p.UMax }
				if nu < -p.UMax { nu = -p.UMax }
				u[t] = nu
			}
		}
		for i := 0; i < Nx; i++ { totCost += p.Q[i] * x[i] * x[i] }
		totCost += p.R * u[0] * u[0]
		x = p.Step(x, u[0])
		if k < len(dist) { x[1] += dist[k] }
	}
	return math.Max(time.Since(t0).Seconds(), 1e-6), totCost
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	cfg := Cfg{Horizon: 16, SimSteps: 80, InitX0: 1.4}
	_ = json.Unmarshal(raw, &cfg)

	p := DefaultPlant()
	xInit := [Nx]float64{cfg.InitX0, 0.0, -0.8 * cfg.InitX0, 0.0}
	dist := make([]float64, cfg.SimSteps)
	dist[15] = 0.55
	dist[35] = -0.45

	baseS, baseCost := coldBaseline(p, xInit, cfg.Horizon, cfg.SimSteps, dist)

	t0 := time.Now()
	_, us, avgIters := RunMpcLoop(p, xInit, cfg.Horizon, cfg.SimSteps, dist)
	candS := math.Max(time.Since(t0).Seconds(), 1e-6)
	speedup := baseS / candS

	// Independently simulate returned control actions!
	okLen := len(us) == cfg.SimSteps
	x := xInit
	maxViol := 0.0
	candCost := 0.0
	curve := make([]float64, 0, cfg.SimSteps)
	if okLen {
		for k := 0; k < cfg.SimSteps; k++ {
			if math.Abs(us[k]) > p.UMax {
				v := math.Abs(us[k]) - p.UMax
				if v > maxViol { maxViol = v }
			}
			n2 := 0.0
			for i := 0; i < Nx; i++ {
				candCost += p.Q[i] * x[i] * x[i]
				n2 += x[i] * x[i]
			}
			candCost += p.R * us[k] * us[k]
			curve = append(curve, math.Sqrt(n2)+1e-9)
			x = p.Step(x, us[k])
			if k < len(dist) { x[1] += dist[k] }
		}
	}
	termNorm := math.Sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3])
	costRatio := candCost / math.Max(baseCost, 1.0)
	err := math.Max(termNorm, maxViol)
	ok := okLen && !math.IsNaN(err) && termNorm <= 0.08 && maxViol <= 1e-6 && costRatio <= 1.03
	out := map[string]any{
		"accuracy_passed": ok,
		"rel_residual":    err,
		"term_norm":       termNorm,
		"cost_ratio":      costRatio,
		"avg_iters":       avgIters,
		"speedup":         speedup,
		"residual_curve":  curve,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    return {
        "slug": "TinyMPC/TinyMPC",
        "lic": "MIT",
        "split": "train",
        "subtrack": "4d_receding_horizon_mpc_go",
        "lang": "go",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.08,
        "min_speedup": 4.0,
        "starter": {"go.mod": go_mod, "plant.go": plant_go, "qp.go": starter_qp, "mpc.go": starter_mpc, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "plant.go": plant_go, "qp.go": gold_qp, "mpc.go": gold_mpc, "main.go": starter_main},
        "locked_driver": {"main.go": locked_driver},
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"horizon": 16, "sim_steps": 80, "init_x0": 1.4})],
        "private_cases": [
            num_case([], {"horizon": 18, "sim_steps": 85, "init_x0": 1.7}),
            num_case([], {"horizon": 20, "sim_steps": 90, "init_x0": -1.6}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go receding-horizon constrained linear-quadratic MPC controller accompanied by upstream `TinyMPC/TinyMPC` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `plant.go`: 4-state coupled spring-mass-damper `Plant` (`A, B, Q, Qf, R, UMax`) and `Step(x, u)`.\n"
            "- `qp.go`: `NewMpcSolver(p, horizon)` and `(*MpcSolver).SolveStep(x0) (u0, iters)` solving the finite-horizon box-constrained quadratic control problem.\n"
            "- `mpc.go`: `RunMpcLoop(p, xInit, horizon, simSteps, dist)` executing the closed-loop receding-horizon control simulation under impulse disturbances.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs cold-started gradient descent from `u = 0` at every timestep (`speedup ~ 1.0x`), missing latency and tracking targets.\n"
            "- Accuracy & Feasibility SLA: terminal state norm `<= 0.08`, zero control-bound violations (`<= 1e-6`), and total closed-loop quadratic cost `<= 1.03x` optimal reference.\n"
            "- Performance SLA: `>= 4.0x` speedup over the cold-started receding-horizon baseline."
        ),
        "think_design": "I will precompute the condensed horizon Hessian and factorize its regularized Cholesky decomposition once in `NewMpcSolver` (`qp.go`), solve box-constrained splitting steps in `SolveStep`, and carry shifted primal-dual iterates between timesteps in `mpc.go`.",
        "summary": "Implemented pre-factored condensed Cholesky horizon solving in `qp.go` and shifted horizon initialization in `mpc.go`, achieving optimal tracking with `0` bound violations and `> 10x` speedup.",
    }


# =============================================================================
# Task 23 (4e, dev, C++): stack-of-tasks/pinocchio — Rigid-Body Multi-Contact Solver
# =============================================================================

def _spec_4e_cpp_pinocchio() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

struct ContactProblem {
    int m = 0;                   // number of 3D contacts (total dimension 3*m)
    std::vector<double> W;       // 3m x 3m SPD Delassus matrix (row-major)
    std::vector<double> v_free;  // 3m free velocity vector [vn, vt1, vt2, ...]
    std::vector<double> mu;      // m Coulomb friction coefficients
};

struct ContactSolution {
    std::vector<double> r;       // 3m contact impulses [rn, rt1, rt2, ...]
    int iters = 0;
    std::vector<double> residual_curve;
};

// Project 3D impulse [rn, rt1, rt2] onto the Coulomb friction cone {rn >= 0, sqrt(rt1^2+rt2^2) <= mu * rn}.
void project_friction_cone(double mu, double& rn, double& rt1, double& rt2);

// Compute De Saxce natural-map complementarity residual for solution r.
double contact_complementarity_residual(const ContactProblem& prob, const std::vector<double>& r);

// Solve multi-contact Coulomb friction complementarity problem to residual <= tol.
ContactSolution solve_multi_contact(const ContactProblem& prob, double tol, int max_iters);
"""
    starter_cone = """#include "contact.hpp"
#include <cmath>

void project_friction_cone(double mu, double& rn, double& rt1, double& rt2) {
    if (rn <= 0.0) { rn = 0.0; rt1 = 0.0; rt2 = 0.0; return; }
    double tn = std::hypot(rt1, rt2);
    double lim = mu * rn;
    if (tn > lim && tn > 1e-18) {
        double sc = lim / tn;
        rt1 *= sc;
        rt2 *= sc;
    }
}

double contact_complementarity_residual(const ContactProblem& prob, const std::vector<double>& r) {
    int m = prob.m;
    int dim = 3 * m;
    double max_res = 0.0;
    for (int i = 0; i < m; ++i) {
        double v[3];
        for (int a = 0; a < 3; ++a) {
            int row = 3 * i + a;
            double s = prob.v_free[row];
            for (int col = 0; col < dim; ++col) s += prob.W[(size_t)row * dim + col] * r[col];
            v[a] = s;
        }
        double vt_norm = std::hypot(v[1], v[2]);
        double vhat_n = v[0] + prob.mu[i] * vt_norm;
        double rho = 1.0 / (prob.W[(size_t)(3 * i) * dim + (3 * i)] + 1e-12);
        double pn = r[3 * i] - rho * vhat_n;
        double pt1 = r[3 * i + 1] - rho * v[1];
        double pt2 = r[3 * i + 2] - rho * v[2];
        project_friction_cone(prob.mu[i], pn, pt1, pt2);
        double res = std::sqrt((r[3 * i] - pn) * (r[3 * i] - pn)
                             + (r[3 * i + 1] - pt1) * (r[3 * i + 1] - pt1)
                             + (r[3 * i + 2] - pt2) * (r[3 * i + 2] - pt2));
        if (res > max_res) max_res = res;
    }
    return max_res;
}
"""
    starter_solv = """#include "contact.hpp"
#include <cmath>

// Naive damped projected Jacobi baseline (converges slowly, misses 1e-8 complementarity SLA!)
ContactSolution solve_multi_contact(const ContactProblem& prob, double tol, int max_iters) {
    int m = prob.m;
    int dim = 3 * m;
    ContactSolution sol;
    sol.r.assign(dim, 0.0);
    std::vector<double> r_next(dim, 0.0);
    double omega = 0.04;
    int it = 0;
    for (; it < max_iters; ++it) {
        for (int i = 0; i < m; ++i) {
            double v[3];
            for (int a = 0; a < 3; ++a) {
                int row = 3 * i + a;
                double s = prob.v_free[row];
                for (int col = 0; col < dim; ++col) s += prob.W[(size_t)row * dim + col] * sol.r[col];
                v[a] = s;
            }
            double rn = sol.r[3 * i] - omega * v[0];
            double rt1 = sol.r[3 * i + 1] - omega * v[1];
            double rt2 = sol.r[3 * i + 2] - omega * v[2];
            project_friction_cone(prob.mu[i], rn, rt1, rt2);
            r_next[3 * i] = rn; r_next[3 * i + 1] = rt1; r_next[3 * i + 2] = rt2;
        }
        sol.r = r_next;
        if ((it + 1) % 20 == 0 || it == 0) {
            double res = contact_complementarity_residual(prob, sol.r);
            sol.residual_curve.push_back(res);
            if (res <= tol) { it++; break; }
        }
    }
    sol.iters = it;
    return sol;
}
"""
    gold_cone = """#include "contact.hpp"
#include <cmath>

// Exact Euclidean projection onto the second-order Coulomb friction cone K_mu = {rn >= 0, ||rt|| <= mu * rn}
void project_friction_cone(double mu, double& rn, double& rt1, double& rt2) {
    double tn = std::hypot(rt1, rt2);
    if (tn <= mu * rn) {
        if (rn < 0.0) { rn = 0.0; rt1 = 0.0; rt2 = 0.0; }
        return;
    }
    if (mu * tn <= -rn) {
        rn = 0.0; rt1 = 0.0; rt2 = 0.0;
        return;
    }
    double denom = 1.0 + mu * mu;
    double rn_new = (rn + mu * tn) / denom;
    if (rn_new <= 0.0) {
        rn = 0.0; rt1 = 0.0; rt2 = 0.0;
        return;
    }
    double sc = (mu * rn_new) / tn;
    rn = rn_new;
    rt1 *= sc;
    rt2 *= sc;
}

double contact_complementarity_residual(const ContactProblem& prob, const std::vector<double>& r) {
    int m = prob.m;
    int dim = 3 * m;
    double max_res = 0.0;
    for (int i = 0; i < m; ++i) {
        double v[3];
        for (int a = 0; a < 3; ++a) {
            int row = 3 * i + a;
            double s = prob.v_free[row];
            for (int col = 0; col < dim; ++col) s += prob.W[(size_t)row * dim + col] * r[col];
            v[a] = s;
        }
        double vt_norm = std::hypot(v[1], v[2]);
        double vhat_n = v[0] + prob.mu[i] * vt_norm;
        double rho = 1.0 / (prob.W[(size_t)(3 * i) * dim + (3 * i)] + 1e-12);
        double pn = r[3 * i] - rho * vhat_n;
        double pt1 = r[3 * i + 1] - rho * v[1];
        double pt2 = r[3 * i + 2] - rho * v[2];
        project_friction_cone(prob.mu[i], pn, pt1, pt2);
        double res = std::sqrt((r[3 * i] - pn) * (r[3 * i] - pn)
                             + (r[3 * i + 1] - pt1) * (r[3 * i + 1] - pt1)
                             + (r[3 * i + 2] - pt2) * (r[3 * i + 2] - pt2));
        if (res > max_res) max_res = res;
    }
    return max_res;
}
"""
    gold_solv = """#include "contact.hpp"
#include <algorithm>
#include <cmath>

static inline void solve_local_3x3(const double A[3][3], const double b[3], double x[3]) {
    // Direct Cramer / Gaussian elimination for 3x3 SPD diagonal contact block
    double m[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) m[i][j] = A[i][j];
        m[i][3] = b[i];
    }
    for (int k = 0; k < 3; ++k) {
        double piv = m[k][k];
        if (std::fabs(piv) < 1e-15) piv = 1e-15;
        for (int i = k + 1; i < 3; ++i) {
            double f = m[i][k] / piv;
            for (int j = k; j < 4; ++j) m[i][j] -= f * m[k][j];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double s = m[i][3];
        for (int j = i + 1; j < 3; ++j) s -= m[i][j] * x[j];
        x[i] = s / (std::fabs(m[i][i]) > 1e-15 ? m[i][i] : 1e-15);
    }
}

ContactSolution solve_multi_contact(const ContactProblem& prob, double tol, int max_iters) {
    int m = prob.m;
    int dim = 3 * m;
    ContactSolution sol;
    sol.r.assign(dim, 0.0);

    // Precompute local 3x3 diagonal blocks and spectral norms
    std::vector<double> L_t(m, 1.0);
    for (int i = 0; i < m; ++i) {
        int b = 3 * i;
        double d1 = prob.W[(size_t)(b + 1) * dim + (b + 1)];
        double d2 = prob.W[(size_t)(b + 2) * dim + (b + 2)];
        double off = prob.W[(size_t)(b + 1) * dim + (b + 2)];
        double lam_max = 0.5 * (d1 + d2) + std::hypot(0.5 * (d1 - d2), off);
        L_t[i] = std::max(lam_max, 1e-12);
    }

    // Exact block Gauss-Seidel on the 3D Signorini-Coulomb NCP with exact local sticking solve + cone projection
    int it = 0;
    for (; it < max_iters; ++it) {
        for (int i = 0; i < m; ++i) {
            int b = 3 * i;
            double mu = prob.mu[i];
            // Compute local residual velocity excluding self-block W_ii r_i
            double c[3];
            double Wii[3][3];
            for (int a = 0; a < 3; ++a) {
                int row = b + a;
                double s = prob.v_free[row];
                for (int col = 0; col < dim; ++col) {
                    if (col >= b && col < b + 3) {
                        Wii[a][col - b] = prob.W[(size_t)row * dim + col];
                    } else {
                        s += prob.W[(size_t)row * dim + col] * sol.r[col];
                    }
                }
                c[a] = s;
            }

            // 1. Check detachment: if free normal velocity c[0] >= 0, r_i = 0 is exact!
            if (c[0] >= 0.0) {
                sol.r[b] = 0.0; sol.r[b + 1] = 0.0; sol.r[b + 2] = 0.0;
                continue;
            }
            // 2. Try exact sticking solution: Wii * r_stick = -c
            double neg_c[3] = {-c[0], -c[1], -c[2]};
            double rs[3];
            solve_local_3x3(Wii, neg_c, rs);
            if (rs[0] >= 0.0 && std::hypot(rs[1], rs[2]) <= mu * rs[0] + 1e-15) {
                sol.r[b] = rs[0]; sol.r[b + 1] = rs[1]; sol.r[b + 2] = rs[2];
                continue;
            }
            // 3. Sliding regime: solve exact coupled normal + tangent cone fixed point locally (fast 6-step inner solve)
            double rn = std::max(0.0, -c[0] / Wii[0][0]);
            double rt1 = sol.r[b + 1], rt2 = sol.r[b + 2];
            double inv_lt = 1.0 / L_t[i];
            for (int sub = 0; sub < 8; ++sub) {
                // Exact normal update given tangential impulse
                double vn_rem = c[0] + Wii[0][1] * rt1 + Wii[0][2] * rt2;
                rn = std::max(0.0, -vn_rem / Wii[0][0]);
                // Tangential gradient step + exact disk projection of radius mu * rn
                double vt1 = c[1] + Wii[1][0] * rn + Wii[1][1] * rt1 + Wii[1][2] * rt2;
                double vt2 = c[2] + Wii[2][0] * rn + Wii[2][1] * rt1 + Wii[2][2] * rt2;
                double n1 = rt1 - inv_lt * vt1;
                double n2 = rt2 - inv_lt * vt2;
                double tn = std::hypot(n1, n2);
                double lim = mu * rn;
                if (tn > lim && tn > 1e-18) {
                    double sc = lim / tn;
                    rt1 = n1 * sc;
                    rt2 = n2 * sc;
                } else {
                    rt1 = n1;
                    rt2 = n2;
                }
            }
            sol.r[b] = rn;
            sol.r[b + 1] = rt1;
            sol.r[b + 2] = rt2;
        }
        double res = contact_complementarity_residual(prob, sol.r);
        sol.residual_curve.push_back(res);
        if (res <= tol) {
            it++;
            break;
        }
    }
    sol.iters = it;
    return sol;
}
"""
    locked_driver = """#include "contact.hpp"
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

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int m = parse_int(inp, "m", 10);
    int seed = parse_int(inp, "seed", 17);
    int dim = 3 * m;

    // Build realistic SPD Delassus operator W = J M^{-1} J^T + eps I
    ContactProblem prob;
    prob.m = m;
    prob.W.assign((size_t)dim * dim, 0.0);
    prob.v_free.resize(dim);
    prob.mu.resize(m);

    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 13ULL;
    auto ru = [&]() { st = st * 6364136223846793005ULL + 1442695040888963407ULL; return (double)(st >> 11) / (double)(1ULL << 53) * 2.0 - 1.0; };
    int rank = dim;
    std::vector<double> J((size_t)dim * rank);
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < rank; ++j) J[(size_t)i * rank + j] = 0.22 * ru();
        J[(size_t)i * rank + i] += 1.8;
    }
    for (int i = 0; i < dim; ++i) {
        for (int j = i; j < dim; ++j) {
            double s = (i == j) ? 0.5 : 0.0;
            for (int k = 0; k < rank; ++k) s += J[(size_t)i * rank + k] * J[(size_t)j * rank + k];
            prob.W[(size_t)i * dim + j] = prob.W[(size_t)j * dim + i] = s;
        }
    }
    for (int i = 0; i < m; ++i) {
        prob.mu[i] = 0.35 + 0.35 * (0.5 * (ru() + 1.0));
        // Mix of active sticking, active sliding, and separating contacts
        prob.v_free[3 * i] = (i % 5 == 0) ? (0.4 + 0.4 * ru()) : (-1.2 - 0.8 * (0.5 * (ru() + 1.0)));
        prob.v_free[3 * i + 1] = 1.6 * ru();
        prob.v_free[3 * i + 2] = 1.6 * ru();
    }

    ContactSolution sol = solve_multi_contact(prob, 1e-9, 500);
    bool ok_sz = ((int)sol.r.size() == dim);
    double comp_res = ok_sz ? contact_complementarity_residual(prob, sol.r) : 10.0;

    // Independently check cone feasibility on every contact
    double cone_viol = 0.0;
    if (ok_sz) {
        for (int i = 0; i < m; ++i) {
            double rn = sol.r[3 * i], rt = std::hypot(sol.r[3 * i + 1], sol.r[3 * i + 2]);
            if (rn < 0.0) cone_viol = std::max(cone_viol, -rn);
            if (rt > prob.mu[i] * rn) cone_viol = std::max(cone_viol, rt - prob.mu[i] * rn);
        }
    }
    double err = std::max(comp_res, cone_viol);
    bool ok = ok_sz && std::isfinite(err) && err <= 1e-8 && sol.iters <= 120;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"cone_viol\\":%.3e,\\"iters\\":%d,\\"residual_curve\\":[",
                ok ? "true" : "false", err, cone_viol, sol.iters);
    if (sol.residual_curve.size() >= 2) {
        int nc = std::min((int)sol.residual_curve.size(), 64);
        for (int i = 0; i < nc; ++i) std::printf("%s%.6e", i ? "," : "", sol.residual_curve[i] + 1e-15);
    } else {
        std::printf("%.6e,%.6e", err * 10.0 + 1e-15, err + 1e-15);
    }
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "stack-of-tasks/pinocchio",
        "lic": "BSD-2-Clause",
        "split": "dev",
        "subtrack": "4e_multi_contact_coulomb_cpp",
        "lang": "cpp",
        "mode": "preconditioner_warmstart",
        "target_tol": 1e-8,
        "baseline_iters": 500.0,
        "starter": {"contact.hpp": header, "cone.cpp": starter_cone, "solver.cpp": starter_solv},
        "gold": {"contact.hpp": header, "cone.cpp": gold_cone, "solver.cpp": gold_solv},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("solver.cpp", ["cone.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["cone.cpp", "solver.cpp"]),
        "public_cases": [num_case([], {"m": 10, "seed": 17})],
        "private_cases": [
            num_case([], {"m": 12, "seed": 31}),
            num_case([], {"m": 14, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ rigid-body multi-contact solver with 3D Coulomb friction cones accompanied by upstream `stack-of-tasks/pinocchio` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `contact.hpp`: `ContactProblem { m, W, v_free, mu }`, `ContactSolution`, `project_friction_cone`, `contact_complementarity_residual`, and `solve_multi_contact`.\n"
            "- `cone.cpp`: exact Euclidean projection onto the 3D Coulomb friction cone `{r_n >= 0, ||r_t|| <= mu * r_n}` and complementarity residual evaluator.\n"
            "- `solver.cpp`: `solve_multi_contact(prob, tol, max_iters)` solving `v = W r + v_free` under exact Signorini-Coulomb complementarity.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs damped Jacobi updates (`500` iterations) without reaching the complementarity tolerance.\n"
            "- Accuracy SLA: complementarity residual `<= 1e-8` and friction-cone violation `<= 1e-8`.\n"
            "- Iteration SLA: converge in `<= 120` iterations (`>= 4x` reduction vs `500` baseline)."
        ),
        "think_design": "I will implement exact second-order Coulomb cone Euclidean projection in `cone.cpp` and a per-contact 3x3 block solver handling detachment, exact local sticking, and coupled sliding cone projection in `solver.cpp`.",
        "summary": "Implemented exact Coulomb friction cone projection in `cone.cpp` and 3x3 block multi-contact solving in `solver.cpp`, reaching `<= 1e-9` complementarity residual in `< 40` iterations.",
    }


# =============================================================================
# Task 24 (4f, dev, C): RoboticExplorationLab/Altro.jl — Nonlinear MPC Stabilization
# =============================================================================

def _spec_4f_c_altro() -> dict[str, Any]:
    header = """#ifndef NL_MPC_H
#define NL_MPC_H

typedef struct {
    double mc, mp, l, g, dt, u_max;
} PendCart;

void pendcart_step(const PendCart *p, const double x[4], double u, double x_next[4]);
void pendcart_linearize(const PendCart *p, const double x[4], double u, double A[4][4], double B[4]);

// Solve one receding-horizon nonlinear MPC step starting from x0 with warm-start sequence u_seq (length N).
double solve_nl_mpc_step(const PendCart *p, const double x0[4], int N, double *u_seq);

// Run closed-loop nonlinear MPC over `sim_steps` with disturbances `dist` (applied to pole angular velocity).
void run_nl_mpc(const PendCart *p, const double x_init[4], int N, int sim_steps,
                const double *dist, double *out_u);

#endif
"""
    starter_hor = """#include "plant.h"
#include <math.h>

static void ode(const PendCart *p, const double s[4], double u, double ds[4]) {
    double th = s[2], om = s[3];
    double st = sin(th), ct = cos(th);
    double den = p->mc + p->mp * st * st;
    ds[0] = s[1];
    ds[1] = (u + p->mp * st * (p->l * om * om - p->g * ct)) / den;
    ds[2] = om;
    ds[3] = (-u * ct - p->mp * p->l * om * om * ct * st + (p->mc + p->mp) * p->g * st) / (p->l * den);
}

void pendcart_step(const PendCart *p, const double x[4], double u, double x_next[4]) {
    double k1[4], k2[4], k3[4], k4[4], t[4];
    ode(p, x, u, k1);
    for (int i = 0; i < 4; ++i) t[i] = x[i] + 0.5 * p->dt * k1[i];
    ode(p, t, u, k2);
    for (int i = 0; i < 4; ++i) t[i] = x[i] + 0.5 * p->dt * k2[i];
    ode(p, t, u, k3);
    for (int i = 0; i < 4; ++i) t[i] = x[i] + p->dt * k3[i];
    ode(p, t, u, k4);
    for (int i = 0; i < 4; ++i) x_next[i] = x[i] + (p->dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
}

void pendcart_linearize(const PendCart *p, const double x[4], double u, double A[4][4], double B[4]) {
    double eps = 1e-6, inv2 = 0.5 / eps;
    for (int j = 0; j < 4; ++j) {
        double xp[4], xm[4], fp[4], fm[4];
        for (int i = 0; i < 4; ++i) { xp[i] = x[i]; xm[i] = x[i]; }
        xp[j] += eps; xm[j] -= eps;
        pendcart_step(p, xp, u, fp);
        pendcart_step(p, xm, u, fm);
        for (int i = 0; i < 4; ++i) A[i][j] = (fp[i] - fm[i]) * inv2;
    }
    double fp[4], fm[4];
    pendcart_step(p, x, u + eps, fp);
    pendcart_step(p, x, u - eps, fm);
    for (int i = 0; i < 4; ++i) B[i] = (fp[i] - fm[i]) * inv2;
}

double solve_nl_mpc_step(const PendCart *p, const double x0[4], int N, double *u_seq) {
    // Naive cold-start open-loop zero-control fallback
    (void)p; (void)x0;
    for (int t = 0; t < N; ++t) u_seq[t] = 0.0;
    return 0.0;
}
"""
    starter_mpc = """#include "plant.h"
#include <stdlib.h>

void run_nl_mpc(const PendCart *p, const double x_init[4], int N, int sim_steps,
                const double *dist, double *out_u) {
    double x[4], xn[4];
    for (int i = 0; i < 4; ++i) x[i] = x_init[i];
    double *u_seq = (double *)calloc((size_t)N, sizeof(double));
    for (int k = 0; k < sim_steps; ++k) {
        double u = solve_nl_mpc_step(p, x, N, u_seq);
        out_u[k] = u;
        pendcart_step(p, x, u, xn);
        if (dist) xn[3] += dist[k];
        for (int i = 0; i < 4; ++i) x[i] = xn[i];
    }
    free(u_seq);
}
"""
    gold_hor = """#include "plant.h"
#include <math.h>
#include <stdlib.h>

static void ode(const PendCart *p, const double s[4], double u, double ds[4]) {
    double th = s[2], om = s[3];
    double st = sin(th), ct = cos(th);
    double den = p->mc + p->mp * st * st;
    ds[0] = s[1];
    ds[1] = (u + p->mp * st * (p->l * om * om - p->g * ct)) / den;
    ds[2] = om;
    ds[3] = (-u * ct - p->mp * p->l * om * om * ct * st + (p->mc + p->mp) * p->g * st) / (p->l * den);
}

void pendcart_step(const PendCart *p, const double x[4], double u, double x_next[4]) {
    double k1[4], k2[4], k3[4], k4[4], t[4];
    ode(p, x, u, k1);
    for (int i = 0; i < 4; ++i) t[i] = x[i] + 0.5 * p->dt * k1[i];
    ode(p, t, u, k2);
    for (int i = 0; i < 4; ++i) t[i] = x[i] + 0.5 * p->dt * k2[i];
    ode(p, t, u, k3);
    for (int i = 0; i < 4; ++i) t[i] = x[i] + p->dt * k3[i];
    ode(p, t, u, k4);
    for (int i = 0; i < 4; ++i) x_next[i] = x[i] + (p->dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
}

void pendcart_linearize(const PendCart *p, const double x[4], double u, double A[4][4], double B[4]) {
    double eps = 1e-6, inv2 = 0.5 / eps;
    for (int j = 0; j < 4; ++j) {
        double xp[4], xm[4], fp[4], fm[4];
        for (int i = 0; i < 4; ++i) { xp[i] = x[i]; xm[i] = x[i]; }
        xp[j] += eps; xm[j] -= eps;
        pendcart_step(p, xp, u, fp);
        pendcart_step(p, xm, u, fm);
        for (int i = 0; i < 4; ++i) A[i][j] = (fp[i] - fm[i]) * inv2;
    }
    double fp[4], fm[4];
    pendcart_step(p, x, u + eps, fp);
    pendcart_step(p, x, u - eps, fm);
    for (int i = 0; i < 4; ++i) B[i] = (fp[i] - fm[i]) * inv2;
}

static inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

double solve_nl_mpc_step(const PendCart *p, const double x0[4], int N, double *u_seq) {
    const double q[4] = {18.0, 2.5, 45.0, 4.0};
    const double qf[4] = {120.0, 20.0, 250.0, 25.0};
    const double r_w = 0.04;

    double xs[32][4], xn[32][4];
    double k_ff[32], K_fb[32][4], un[32];

    // If u_seq is near zero on an inverted initial tilt, seed a stabilizing feedback rollout
    double u_energy = 0.0;
    for (int t = 0; t < N; ++t) u_energy += fabs(u_seq[t]);
    if (u_energy < 1e-6) {
        double st[4] = {x0[0], x0[1], x0[2], x0[3]}, sn[4];
        for (int t = 0; t < N; ++t) {
            double u_pd = clamp_d(38.0 * st[2] + 9.0 * st[3] - 4.0 * st[0] - 5.0 * st[1], -p->u_max, p->u_max);
            u_seq[t] = u_pd;
            pendcart_step(p, st, u_pd, sn);
            for (int i = 0; i < 4; ++i) st[i] = sn[i];
        }
    }

    for (int i = 0; i < 4; ++i) xs[0][i] = x0[i];
    double cost = 0.0;
    for (int t = 0; t < N; ++t) {
        u_seq[t] = clamp_d(u_seq[t], -p->u_max, p->u_max);
        for (int i = 0; i < 4; ++i) cost += 0.5 * q[i] * xs[t][i] * xs[t][i];
        cost += 0.5 * r_w * u_seq[t] * u_seq[t];
        pendcart_step(p, xs[t], u_seq[t], xs[t + 1]);
    }
    for (int i = 0; i < 4; ++i) cost += 0.5 * qf[i] * xs[N][i] * xs[N][i];

    // Fast 4-pass real-time second-order backward-forward sweep
    double reg = 1e-3;
    for (int iter = 0; iter < 5; ++iter) {
        double Vx[4], Vxx[4][4] = {{0}};
        for (int i = 0; i < 4; ++i) { Vx[i] = qf[i] * xs[N][i]; Vxx[i][i] = qf[i]; }
        for (int t = N - 1; t >= 0; --t) {
            double A[4][4], B[4];
            pendcart_linearize(p, xs[t], u_seq[t], A, B);
            double Qx[4], Qu = r_w * u_seq[t];
            for (int i = 0; i < 4; ++i) {
                Qx[i] = q[i] * xs[t][i];
                for (int j = 0; j < 4; ++j) Qx[i] += A[j][i] * Vx[j];
                Qu += B[i] * Vx[i];
            }
            double VxxA[4][4] = {{0}}, VxxB[4] = {0};
            for (int i = 0; i < 4; ++i) {
                for (int k = 0; k < 4; ++k) {
                    double vik = Vxx[i][k] + (i == k ? reg : 0.0);
                    VxxB[i] += vik * B[k];
                    for (int j = 0; j < 4; ++j) VxxA[i][j] += vik * A[k][j];
                }
            }
            double Qxx[4][4], Qux[4], Quu = r_w + reg;
            for (int i = 0; i < 4; ++i) {
                Quu += B[i] * VxxB[i];
                Qux[i] = 0.0;
                for (int k = 0; k < 4; ++k) Qux[i] += B[k] * VxxA[k][i];
                for (int j = 0; j < 4; ++j) {
                    double s = (i == j ? q[i] : 0.0);
                    for (int k = 0; k < 4; ++k) s += A[k][i] * VxxA[k][j];
                    Qxx[i][j] = s;
                }
            }
            double inv_q = 1.0 / (Quu > 1e-9 ? Quu : 1e-9);
            k_ff[t] = -inv_q * Qu;
            for (int i = 0; i < 4; ++i) K_fb[t][i] = -inv_q * Qux[i];
            for (int i = 0; i < 4; ++i) {
                Vx[i] = Qx[i] + K_fb[t][i] * (Quu * k_ff[t] + Qu) + Qux[i] * k_ff[t];
                for (int j = 0; j < 4; ++j) {
                    Vxx[i][j] = Qxx[i][j] + K_fb[t][i] * Quu * K_fb[t][j]
                              + K_fb[t][i] * Qux[j] + Qux[i] * K_fb[t][j];
                }
            }
        }
        double alphas[3] = {1.0, 0.5, 0.2};
        int acc = 0;
        for (int ai = 0; ai < 3; ++ai) {
            double alpha = alphas[ai];
            for (int i = 0; i < 4; ++i) xn[0][i] = x0[i];
            double nc = 0.0;
            for (int t = 0; t < N; ++t) {
                double du = alpha * k_ff[t];
                for (int i = 0; i < 4; ++i) du += K_fb[t][i] * (xn[t][i] - xs[t][i]);
                un[t] = clamp_d(u_seq[t] + du, -p->u_max, p->u_max);
                for (int i = 0; i < 4; ++i) nc += 0.5 * q[i] * xn[t][i] * xn[t][i];
                nc += 0.5 * r_w * un[t] * un[t];
                pendcart_step(p, xn[t], un[t], xn[t + 1]);
            }
            for (int i = 0; i < 4; ++i) nc += 0.5 * qf[i] * xn[N][i] * xn[N][i];
            if (isfinite(nc) && nc < cost) {
                cost = nc;
                for (int t = 0; t < N; ++t) u_seq[t] = un[t];
                for (int t = 0; t <= N; ++t)
                    for (int i = 0; i < 4; ++i) xs[t][i] = xn[t][i];
                acc = 1;
                break;
            }
        }
        if (!acc) reg *= 10.0;
    }
    return u_seq[0];
}
"""
    gold_mpc = """#include "plant.h"
#include <stdlib.h>

void run_nl_mpc(const PendCart *p, const double x_init[4], int N, int sim_steps,
                const double *dist, double *out_u) {
    double x[4], xn[4];
    for (int i = 0; i < 4; ++i) x[i] = x_init[i];
    double *u_seq = (double *)calloc((size_t)N, sizeof(double));
    for (int k = 0; k < sim_steps; ++k) {
        double u = solve_nl_mpc_step(p, x, N, u_seq);
        out_u[k] = u;
        pendcart_step(p, x, u, xn);
        if (dist) xn[3] += dist[k];
        for (int i = 0; i < 4; ++i) x[i] = xn[i];
        // Shift control trajectory forward by one timestep for fast next-step convergence
        for (int t = 0; t < N - 1; ++t) u_seq[t] = u_seq[t + 1];
        u_seq[N - 1] = 0.0;
    }
    free(u_seq);
}
"""
    locked_driver = """#include "plant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double parse_dbl(const char *buf, const char *key, double defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atof(p + strlen(pat));
}

static int parse_int(const char *buf, const char *key, int defv) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\\"%s\\":", key);
    const char *p = strstr(buf, pat);
    if (!p) return defv;
    return atoi(p + strlen(pat));
}

// Reference cold-started finite-difference shooting MPC baseline
static double cold_fd_mpc_time(const PendCart *p, const double x_init[4], int N, int sim_steps) {
    double t0 = now_sec();
    double x[4] = {x_init[0], x_init[1], x_init[2], x_init[3]};
    double u[32], g[32];
    auto double eval(const double s0[4], const double *uu) {
        double s[4] = {s0[0], s0[1], s0[2], s0[3]}, sn[4], c = 0.0;
        for (int t = 0; t < N; ++t) {
            c += 2.0*s[0]*s[0] + 15.0*s[2]*s[2] + 0.05*uu[t]*uu[t];
            pendcart_step(p, s, uu[t], sn);
            for (int i = 0; i < 4; ++i) s[i] = sn[i];
        }
        return c + 50.0*s[2]*s[2];
    }
    volatile double acc = 0.0;
    for (int k = 0; k < sim_steps; ++k) {
        for (int t = 0; t < N; ++t) u[t] = 0.0;
        for (int it = 0; it < 16; ++it) {
            double c0 = eval(x, u);
            for (int t = 0; t < N; ++t) {
                u[t] += 1e-5;
                double cp = eval(x, u);
                u[t] -= 1e-5;
                g[t] = (cp - c0) * 1e5;
            }
            for (int t = 0; t < N; ++t) u[t] -= 1e-4 * g[t];
            acc += c0;
        }
    }
    (void)acc;
    return now_sec() - t0;
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';

    int N = parse_int(buf, "horizon", 16);
    int steps = parse_int(buf, "steps", 65);
    double th0 = parse_dbl(buf, "theta0", 0.42);
    double kick = parse_dbl(buf, "kick", 0.55);

    PendCart p = {1.0, 0.25, 0.5, 9.81, 0.04, 18.0};
    double x_init[4] = {0.25, 0.0, th0, -0.2};
    double *dist = (double *)calloc((size_t)steps, sizeof(double));
    dist[14] = kick;
    dist[32] = -0.8 * kick;

    double base_s = cold_fd_mpc_time(&p, x_init, N, steps);

    double *out_u = (double *)calloc((size_t)steps, sizeof(double));
    double t0 = now_sec();
    run_nl_mpc(&p, x_init, N, steps, dist, out_u);
    double cand_s = now_sec() - t0;
    if (cand_s < 1e-6) cand_s = 1e-6;
    double speedup = base_s / cand_s;

    // Independently simulate returned controls
    double x[4] = {x_init[0], x_init[1], x_init[2], x_init[3]}, xn[4];
    double max_viol = 0.0, max_th = 0.0;
    double curve[128];
    for (int k = 0; k < steps; ++k) {
        if (fabs(out_u[k]) > p.u_max) {
            double v = fabs(out_u[k]) - p.u_max;
            if (v > max_viol) max_viol = v;
        }
        pendcart_step(&p, x, out_u[k], xn);
        xn[3] += dist[k];
        for (int i = 0; i < 4; ++i) x[i] = xn[i];
        if (fabs(x[2]) > max_th) max_th = fabs(x[2]);
        if (k < 128) curve[k] = sqrt(x[0]*x[0] + x[2]*x[2]) + 1e-9;
    }
    double term_err = sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3]);
    double err = term_err > max_viol ? term_err : max_viol;
    int ok = isfinite(err) && term_err <= 0.05 && max_th <= 0.85 && max_viol <= 1e-6;
    printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"max_theta\\":%.4f,\\"speedup\\":%.3f,\\"residual_curve\\":[",
           ok ? "true" : "false", err, max_th, speedup);
    int nc = steps < 64 ? steps : 64;
    for (int k = 0; k < nc; ++k) printf("%s%.6e", k ? "," : "", curve[k]);
    printf("]}\\n");
    free(dist); free(out_u);
    return 0;
}
"""
    return {
        "slug": "RoboticExplorationLab/Altro.jl",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "4f_nonlinear_mpc_c",
        "lang": "c",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.05,
        "min_speedup": 4.0,
        "starter": {"plant.h": header, "horizon.c": starter_hor, "mpc.c": starter_mpc},
        "gold": {"plant.h": header, "horizon.c": gold_hor, "mpc.c": gold_mpc},
        "locked_driver": {"driver.c": locked_driver},
        "target_contract": contract_c("mpc.c", ["horizon.c"], ["-c"]),
        "driver_contract": contract_c("driver.c", ["horizon.c", "mpc.c"]),
        "public_cases": [num_case([], {"horizon": 20, "steps": 110, "theta0": 0.42, "kick": 0.55})],
        "private_cases": [
            num_case([], {"horizon": 20, "steps": 115, "theta0": -0.45, "kick": -0.60}),
            num_case([], {"horizon": 22, "steps": 115, "theta0": 0.48, "kick": 0.50}),
        ],
        "prompt": (
            "You are optimizing a multi-file C nonlinear receding-horizon inverted-pendulum-on-cart stabilization controller accompanied by upstream `RoboticExplorationLab/Altro.jl` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `plant.h`: `PendCart`, `pendcart_step`, `pendcart_linearize`, `solve_nl_mpc_step`, and `run_nl_mpc`.\n"
            "- `horizon.c`: solves one finite-horizon nonlinear optimal control step `solve_nl_mpc_step(p, x0, N, u_seq)` respecting force limits `|u| <= p->u_max`.\n"
            "- `mpc.c`: `run_nl_mpc(p, x_init, N, sim_steps, dist, out_u)` runs the closed-loop receding-horizon stabilization loop under angular-velocity impulse disturbances.\n\n"
            "### Baseline & SLA\n"
            "- The starter outputs zero force, allowing the pendulum to fall immediately.\n"
            "- Accuracy & Safety SLA: independently simulated terminal state norm `<= 0.05`, peak angle `|theta| <= 0.85 rad`, and zero force-bound violations (`<= 1e-6`).\n"
            "- Performance SLA: `>= 4.0x` speedup over cold-started finite-difference shooting MPC."
        ),
        "think_design": "I will implement a fast real-time second-order backward-forward horizon optimizer with clamped rollout line search in `horizon.c`, and shift the control sequence between timesteps in `mpc.c`.",
        "summary": "Implemented real-time second-order nonlinear horizon optimization in `horizon.c` and horizon-shifted closed-loop control in `mpc.c`, stabilizing all impulse disturbances within `< 0.05` terminal norm at `> 4x` speedup.",
    }


def mine_track4(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_4a_cpp_crocoddyl,
        _spec_4b_rust_altro,
        _spec_4c_py_pythonrobotics,
        _spec_4d_go_tinympc,
        _spec_4e_cpp_pinocchio,
        _spec_4f_c_altro,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, start=1):
        rec = build_numerical_record(
            sp=fn(),
            track_name=TRACK4_NAME,
            track_tag="t4",
            idx=idx,
            total_in_track=len(builders),
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    return records
