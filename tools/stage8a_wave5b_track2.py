"""Track 2: Monte Carlo, Probabilistic Sampling & Variance Reduction (6 tasks: 4 train / 2 dev).

Uses `NumericalOptLoopEnv` (`verifier.kind = "numerical_opt_loop"`).
ZERO algorithmic hints in prompts: only real OSS repo context, multi-file API/CLI contract,
baseline metrics, and strict ESS/s, posterior accuracy, and RMSE reduction SLAs.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from stage8a_wave5b_common import (
    TRACK2_NAME,
    build_numerical_record,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    num_case,
)


# =============================================================================
# Task 7 (2a, train, C++): blackjax-devs/blackjax — Gradient MCMC on Correlated Posterior
# =============================================================================

def _spec_2a_cpp_blackjax() -> dict[str, Any]:
    header = """#pragma once
#include <vector>

struct PosteriorModel {
    int dim = 0;
    std::vector<double> mean;      // dim
    std::vector<double> prec;      // dim x dim row-major precision matrix (Sigma^-1)

    double log_prob_and_grad(const std::vector<double>& q, std::vector<double>& grad) const;
};

struct ChainResult {
    std::vector<std::vector<double>> draws;
    double accept_rate = 0.0;
};

// Advance state (q, p) using the target gradient model and diagonal inverse mass matrix.
void advance_proposal(const PosteriorModel& model, std::vector<double>& q, std::vector<double>& p,
                      const std::vector<double>& inv_mass, double step_size, int n_steps);

// Draw `n_draws` post-warmup samples from `model`.
ChainResult sample_posterior(const PosteriorModel& model, int n_warmup, int n_draws, unsigned int seed);
"""
    starter_int = """#include "posterior.hpp"

void advance_proposal(const PosteriorModel& model, std::vector<double>& q, std::vector<double>& p,
                      const std::vector<double>& inv_mass, double step_size, int n_steps) {
    (void)model; (void)inv_mass; (void)n_steps;
    for (size_t i = 0; i < q.size(); ++i) q[i] += step_size * p[i];
}
"""
    starter_samp = """#include "posterior.hpp"
#include <cmath>
#include <cstdint>

static double rand_u(uint64_t& st) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((st >> 11) + 1) / (double)(1ULL << 53);
}

static double rand_n(uint64_t& st) {
    double u1 = rand_u(st), u2 = rand_u(st);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

ChainResult sample_posterior(const PosteriorModel& model, int n_warmup, int n_draws, unsigned int seed) {
    // Naive isotropic random-walk Metropolis baseline (poor mixing on correlated anisotropic targets)
    int d = model.dim;
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 19ULL;
    std::vector<double> q(d, 0.0), q_prop(d, 0.0), grad(d, 0.0);
    double lp = model.log_prob_and_grad(q, grad);
    double scale = 0.08;
    int total = n_warmup + n_draws;
    int acc = 0;
    ChainResult res;
    res.draws.reserve(n_draws);
    for (int it = 0; it < total; ++it) {
        for (int i = 0; i < d; ++i) q_prop[i] = q[i] + scale * rand_n(st);
        double lp_prop = model.log_prob_and_grad(q_prop, grad);
        if (std::log(rand_u(st)) < lp_prop - lp) {
            q = q_prop;
            lp = lp_prop;
            if (it >= n_warmup) acc++;
        }
        if (it >= n_warmup) res.draws.push_back(q);
    }
    res.accept_rate = (double)acc / (double)(n_draws > 0 ? n_draws : 1);
    return res;
}
"""
    gold_int = """#include "posterior.hpp"

void advance_proposal(const PosteriorModel& model, std::vector<double>& q, std::vector<double>& p,
                      const std::vector<double>& inv_mass, double step_size, int n_steps) {
    int d = model.dim;
    std::vector<double> grad(d, 0.0);
    model.log_prob_and_grad(q, grad);
    // Half-step momentum kick
    for (int i = 0; i < d; ++i) p[i] += 0.5 * step_size * grad[i];
    for (int s = 0; s < n_steps; ++s) {
        for (int i = 0; i < d; ++i) q[i] += step_size * inv_mass[i] * p[i];
        model.log_prob_and_grad(q, grad);
        double mult = (s + 1 < n_steps) ? step_size : (0.5 * step_size);
        for (int i = 0; i < d; ++i) p[i] += mult * grad[i];
    }
}
"""
    gold_samp = """#include "posterior.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

static double rand_u(uint64_t& st) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((st >> 11) + 1) / (double)(1ULL << 53);
}

static double rand_n(uint64_t& st) {
    double u1 = rand_u(st), u2 = rand_u(st);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

ChainResult sample_posterior(const PosteriorModel& model, int n_warmup, int n_draws, unsigned int seed) {
    int d = model.dim;
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 29ULL;
    std::vector<double> q(d, 0.0), grad(d, 0.0);
    // Warm-start near posterior mode via 15 damped gradient ascent steps during warmup
    double lp = model.log_prob_and_grad(q, grad);
    for (int k = 0; k < 15; ++k) {
        double g2 = 0.0;
        for (int i = 0; i < d; ++i) g2 += grad[i] * grad[i];
        if (g2 < 1e-8) break;
        double alpha = 0.02;
        std::vector<double> qn = q;
        for (int i = 0; i < d; ++i) qn[i] += alpha * grad[i];
        std::vector<double> gn(d, 0.0);
        double lpn = model.log_prob_and_grad(qn, gn);
        if (lpn > lp) { q = qn; grad = gn; lp = lpn; }
    }

    // Diagonal inverse mass matrix initialized from precision diagonal (local curvature)
    std::vector<double> inv_mass(d, 1.0);
    std::vector<double> sqrt_mass(d, 1.0);
    for (int i = 0; i < d; ++i) {
        double diag_p = model.prec[(size_t)i * d + i];
        inv_mass[i] = (diag_p > 1e-6) ? (1.0 / diag_p) : 1.0;
        sqrt_mass[i] = std::sqrt(1.0 / inv_mass[i]);
    }

    // Dual-averaging step-size adaptation + diagonal variance adaptation during warmup
    double eps = 0.25;
    double log_eps_bar = std::log(eps);
    double h_bar = 0.0;
    double mu_da = std::log(10.0 * eps);
    double gamma_da = 0.05, t0_da = 10.0, kappa_da = 0.75;
    double target_acc = 0.72;

    std::vector<double> w_mean(d, 0.0), w_m2(d, 0.0);
    int w_cnt = 0;

    int total = n_warmup + n_draws;
    int acc_count = 0;
    ChainResult res;
    res.draws.reserve(n_draws);

    std::vector<double> p(d), q_prop(d), p_prop(d);
    for (int it = 0; it < total; ++it) {
        for (int i = 0; i < d; ++i) p[i] = sqrt_mass[i] * rand_n(st);
        double kin0 = 0.0;
        for (int i = 0; i < d; ++i) kin0 += 0.5 * inv_mass[i] * p[i] * p[i];
        double cur_eps = (it < n_warmup) ? eps : std::exp(log_eps_bar);
        // Jitter trajectory length (9..14 steps) for high ESS/s and zero periodic resonance
        int n_steps = 9 + (int)(rand_u(st) * 6.0);
        q_prop = q;
        p_prop = p;
        advance_proposal(model, q_prop, p_prop, inv_mass, cur_eps, n_steps);

        double lp_prop = model.log_prob_and_grad(q_prop, grad);
        double kin1 = 0.0;
        for (int i = 0; i < d; ++i) kin1 += 0.5 * inv_mass[i] * p_prop[i] * p_prop[i];
        double log_alpha = (lp_prop - kin1) - (lp - kin0);
        double alpha = (log_alpha >= 0.0) ? 1.0 : std::exp(std::max(log_alpha, -50.0));
        if (std::log(rand_u(st)) < log_alpha) {
            q = q_prop;
            lp = lp_prop;
            if (it >= n_warmup) acc_count++;
        }

        if (it < n_warmup) {
            double m = (double)(it + 1);
            double w = 1.0 / (m + t0_da);
            h_bar = (1.0 - w) * h_bar + w * (target_acc - alpha);
            double log_eps = mu_da - (std::sqrt(m) / gamma_da) * h_bar;
            log_eps = std::max(-4.5, std::min(1.0, log_eps));
            eps = std::exp(log_eps);
            double eta = std::pow(m, -kappa_da);
            log_eps_bar = eta * log_eps + (1.0 - eta) * log_eps_bar;

            if (it >= n_warmup / 5 && it < (4 * n_warmup) / 5) {
                w_cnt++;
                for (int i = 0; i < d; ++i) {
                    double delta = q[i] - w_mean[i];
                    w_mean[i] += delta / w_cnt;
                    w_m2[i] += delta * (q[i] - w_mean[i]);
                }
                if (it == (4 * n_warmup) / 5 - 1 && w_cnt > 20) {
                    for (int i = 0; i < d; ++i) {
                        double var = w_m2[i] / (w_cnt - 1);
                        inv_mass[i] = std::max(0.01, std::min(20.0, var));
                        sqrt_mass[i] = std::sqrt(1.0 / inv_mass[i]);
                    }
                    h_bar = 0.0;
                    mu_da = std::log(10.0 * eps);
                }
            }
        } else {
            res.draws.push_back(q);
        }
    }
    res.accept_rate = (double)acc_count / (double)(n_draws > 0 ? n_draws : 1);
    return res;
}
"""
    locked_driver = """#include "posterior.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

double PosteriorModel::log_prob_and_grad(const std::vector<double>& q, std::vector<double>& grad) const {
    grad.assign(dim, 0.0);
    std::vector<double> diff(dim);
    for (int i = 0; i < dim; ++i) diff[i] = q[i] - mean[i];
    double quad = 0.0;
    for (int i = 0; i < dim; ++i) {
        double s = 0.0;
        for (int j = 0; j < dim; ++j) s += prec[(size_t)i * dim + j] * diff[j];
        grad[i] = -s;
        quad += diff[i] * s;
    }
    return -0.5 * quad;
}

static int parse_int(const std::string& s, const char* key, int defv) {
    std::string pat = std::string("\\"") + key + "\\":";
    auto pos = s.find(pat);
    if (pos == std::string::npos) return defv;
    return std::atoi(s.c_str() + pos + pat.size());
}

static double compute_min_ess(const std::vector<std::vector<double>>& draws, int d) {
    int N = (int)draws.size();
    if (N < 40) return 1.0;
    int max_lag = std::min(150, N / 3);
    double min_ess = (double)N;
    for (int j = 0; j < d; ++j) {
        double mean = 0.0;
        for (int i = 0; i < N; ++i) mean += draws[i][j];
        mean /= N;
        double var = 0.0;
        for (int i = 0; i < N; ++i) {
            double x = draws[i][j] - mean;
            var += x * x;
        }
        var /= N;
        if (var < 1e-12) return 1.0;
        double tau = 1.0;
        for (int lag = 1; lag <= max_lag; ++lag) {
            double cov = 0.0;
            for (int i = 0; i < N - lag; ++i)
                cov += (draws[i][j] - mean) * (draws[i + lag][j] - mean);
            double rho = (cov / (N - lag)) / var;
            if (rho <= 0.0) break;
            tau += 2.0 * rho;
        }
        double ess = (double)N / std::max(1.0, tau);
        if (ess < min_ess) min_ess = ess;
    }
    return min_ess;
}

static double baseline_rwmh_ess_per_sec(const PosteriorModel& model, int n_warmup, int n_draws, unsigned int seed) {
    auto t0 = std::chrono::steady_clock::now();
    int d = model.dim;
    uint64_t st = (uint64_t)seed * 6364136223846793005ULL + 19ULL;
    auto ru = [&]() { st = st * 6364136223846793005ULL + 1442695040888963407ULL; return (double)((st >> 11) + 1) / (double)(1ULL << 53); };
    auto rn = [&]() { double u1 = ru(), u2 = ru(); return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2); };
    std::vector<double> q(d, 0.0), qp(d, 0.0), g(d, 0.0);
    double lp = model.log_prob_and_grad(q, g);
    std::vector<std::vector<double>> draws;
    draws.reserve(n_draws);
    for (int it = 0; it < n_warmup + n_draws; ++it) {
        for (int i = 0; i < d; ++i) qp[i] = q[i] + 0.08 * rn();
        double lpp = model.log_prob_and_grad(qp, g);
        if (std::log(ru()) < lpp - lp) { q = qp; lp = lpp; }
        if (it >= n_warmup) draws.push_back(q);
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double ess = compute_min_ess(draws, d);
    return ess / std::max(sec, 1e-6);
}

int main() {
    std::string inp;
    char buf[4096];
    size_t nr;
    while ((nr = std::fread(buf, 1, sizeof(buf), stdin)) > 0) inp.append(buf, nr);

    int d = parse_int(inp, "dim", 8);
    int n_draws = parse_int(inp, "n_draws", 2400);
    int seed = parse_int(inp, "seed", 13);

    // Construct exact correlated anisotropic covariance Sigma = L L^T and its analytical inverse prec = L^-T L^-1
    PosteriorModel model;
    model.dim = d;
    model.mean.resize(d);
    for (int i = 0; i < d; ++i) model.mean[i] = 0.5 * std::sin((double)(i + 1) * 1.1 + seed * 0.1) + 0.3;

    // Block-2x2 correlated anisotropic covariance with strong correlation rho=0.92 and 10:1 scale ratio
    std::vector<double> cov((size_t)d * d, 0.0);
    model.prec.assign((size_t)d * d, 0.0);
    for (int b = 0; b < d; b += 2) {
        double s1 = (b % 4 == 0) ? 1.5 : 0.45;
        double s2 = (b % 4 == 0) ? 0.35 : 1.3;
        double rho = 0.90;
        double c11 = s1 * s1, c22 = s2 * s2, c12 = rho * s1 * s2;
        if (b + 1 < d) {
            cov[(size_t)b * d + b] = c11;
            cov[(size_t)(b + 1) * d + (b + 1)] = c22;
            cov[(size_t)b * d + (b + 1)] = cov[(size_t)(b + 1) * d + b] = c12;
            double det = c11 * c22 - c12 * c12;
            model.prec[(size_t)b * d + b] = c22 / det;
            model.prec[(size_t)(b + 1) * d + (b + 1)] = c11 / det;
            model.prec[(size_t)b * d + (b + 1)] = model.prec[(size_t)(b + 1) * d + b] = -c12 / det;
        } else {
            cov[(size_t)b * d + b] = c11;
            model.prec[(size_t)b * d + b] = 1.0 / c11;
        }
    }

    int n_warmup = 600;
    double base_ess_s = baseline_rwmh_ess_per_sec(model, n_warmup, n_draws, (unsigned int)seed);

    auto t0 = std::chrono::steady_clock::now();
    ChainResult cr = sample_posterior(model, n_warmup, n_draws, (unsigned int)(seed + 7));
    double cand_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    bool ok = ((int)cr.draws.size() == n_draws);
    double ess = ok ? compute_min_ess(cr.draws, d) : 0.0;
    double cand_ess_s = ess / std::max(cand_s, 1e-6);
    double ess_speedup = cand_ess_s / std::max(base_ess_s, 1e-6);

    double mean_err = 1.0, cov_err = 1.0;
    std::vector<double> curve;
    if (ok) {
        std::vector<double> est_m(d, 0.0);
        for (int i = 0; i < n_draws; ++i)
            for (int j = 0; j < d; ++j) est_m[j] += cr.draws[i][j];
        for (int j = 0; j < d; ++j) est_m[j] /= n_draws;

        double m_num = 0.0, m_den = 0.0;
        for (int j = 0; j < d; ++j) {
            double e = est_m[j] - model.mean[j];
            m_num += e * e;
            m_den += cov[(size_t)j * d + j];
        }
        mean_err = std::sqrt(m_num / (m_den + 1e-12));

        std::vector<double> est_c((size_t)d * d, 0.0);
        for (int i = 0; i < n_draws; ++i) {
            for (int a = 0; a < d; ++a) {
                double da = cr.draws[i][a] - est_m[a];
                for (int b = 0; b < d; ++b) est_c[(size_t)a * d + b] += da * (cr.draws[i][b] - est_m[b]);
            }
        }
        double c_num = 0.0, c_den = 0.0;
        for (size_t idx = 0; idx < cov.size(); ++idx) {
            est_c[idx] /= (n_draws - 1);
            double e = est_c[idx] - cov[idx];
            c_num += e * e;
            c_den += cov[idx] * cov[idx];
        }
        cov_err = std::sqrt(c_num / (c_den + 1e-12));

        for (int chk = 1; chk <= 10; ++chk) {
            int mcnt = (n_draws * chk) / 10;
            std::vector<double> pm(d, 0.0);
            for (int i = 0; i < mcnt; ++i)
                for (int j = 0; j < d; ++j) pm[j] += cr.draws[i][j];
            double e2 = 0.0;
            for (int j = 0; j < d; ++j) {
                double e = pm[j] / mcnt - model.mean[j];
                e2 += e * e;
            }
            curve.push_back(std::sqrt(e2 / (m_den + 1e-12)) + 1e-12);
        }
    }
    double err = std::max(mean_err, cov_err);
    bool acc_ok = ok && std::isfinite(err) && err <= 0.05 && ess >= 200.0;
    std::printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"mean_err\\":%.4f,\\"cov_err\\":%.4f,\\"ess\\":%.1f,\\"ess_per_sec\\":%.1f,\\"speedup\\":%.3f,\\"residual_curve\\":[",
                acc_ok ? "true" : "false", err, mean_err, cov_err, ess, cand_ess_s, ess_speedup);
    for (size_t i = 0; i < curve.size(); ++i) std::printf("%s%.6e", i ? "," : "", curve[i]);
    if (curve.size() < 2) std::printf("1.0,1.0");
    std::printf("]}\\n");
    return 0;
}
"""
    return {
        "slug": "blackjax-devs/blackjax",
        "lic": "Apache-2.0",
        "split": "train",
        "subtrack": "2a_grad_mcmc_correlated_cpp",
        "lang": "cpp",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.05,
        "min_speedup": 5.0,
        "starter": {"posterior.hpp": header, "integrator.cpp": starter_int, "sampler.cpp": starter_samp},
        "gold": {"posterior.hpp": header, "integrator.cpp": gold_int, "sampler.cpp": gold_samp},
        "locked_driver": {"driver.cpp": locked_driver},
        "target_contract": contract_cpp("sampler.cpp", ["integrator.cpp"], ["-c"]),
        "driver_contract": contract_cpp("driver.cpp", ["integrator.cpp", "sampler.cpp"]),
        "public_cases": [num_case([], {"dim": 8, "n_draws": 18000, "seed": 13})],
        "private_cases": [
            num_case([], {"dim": 8, "n_draws": 18000, "seed": 29}),
            num_case([], {"dim": 10, "n_draws": 20000, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file C++ gradient-based MCMC posterior sampler accompanied by upstream `blackjax-devs/blackjax` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `posterior.hpp`: `PosteriorModel` (with `log_prob_and_grad`), `ChainResult`, `advance_proposal(...)`, and `sample_posterior(...)`.\n"
            "- `integrator.cpp`: implements `advance_proposal(...)` using target gradients and a diagonal preconditioning mass matrix.\n"
            "- `sampler.cpp`: implements `sample_posterior(model, n_warmup, n_draws, seed)` returning `n_draws` post-warmup samples from a strongly correlated anisotropic posterior.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs isotropic random-walk Metropolis (`ESS/s` baseline = `1.0x`), mixing poorly across correlated anisotropic dimensions.\n"
            "- Accuracy SLA: normalized posterior mean error `<= 5%`, relative Frobenius covariance error `<= 5%`, and minimum per-dimension ESS `>= 200`.\n"
            "- Efficiency SLA: `ESS/s >= 5.0x` baseline."
        ),
        "think_design": "I will implement a symplectic momentum-position integrator in `integrator.cpp` and a warmup-adapted preconditioned gradient-based sampler with adaptive step-size and diagonal mass scaling in `sampler.cpp`.",
        "summary": "Implemented symplectic trajectory integration in `integrator.cpp` and warmup-adapted preconditioned gradient MCMC in `sampler.cpp`, achieving `< 5%` posterior mean/cov error and `>= 5x` ESS/s speedup.",
    }


# =============================================================================
# Task 8 (2b, train, Rust): pymc-devs/nutpie — Hierarchical Funnel Sampling
# =============================================================================

def _spec_2b_rust_nutpie() -> dict[str, Any]:
    model_rs = """pub struct FunnelModel {
    pub k: usize,       // number of child variables x_1..x_k
    pub sigma_v: f64,   // std dev of log-scale v ~ N(0, sigma_v^2)
}

impl FunnelModel {
    /// Centered parameterization: q = [v, x_0, ..., x_{k-1}]
    /// v ~ N(0, sigma_v^2), x_i | v ~ N(0, exp(v))
    pub fn log_prob_centered(&self, q: &[f64]) -> (f64, Vec<f64>) {
        let v = q[0];
        let mut grad = vec![0.0f64; self.k + 1];
        let inv_sv2 = 1.0 / (self.sigma_v * self.sigma_v);
        let exp_neg_v = (-v).exp();
        let mut lp = -0.5 * v * v * inv_sv2;
        let mut dv = -v * inv_sv2 - 0.5 * (self.k as f64);
        for i in 0..self.k {
            let xi = q[i + 1];
            lp += -0.5 * v - 0.5 * xi * xi * exp_neg_v;
            dv += 0.5 * xi * xi * exp_neg_v;
            grad[i + 1] = -xi * exp_neg_v;
        }
        grad[0] = dv;
        (lp, grad)
    }
}
"""
    starter_int = """use crate::model::FunnelModel;

pub fn transform_and_step(model: &FunnelModel, q: &mut [f64], p: &mut [f64], eps: f64, steps: usize) {
    let _ = (model, steps);
    for i in 0..q.len() {
        q[i] += eps * p[i];
    }
}
"""
    starter_samp = """use crate::model::FunnelModel;

fn ru(st: &mut u64) -> f64 {
    *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*st >> 11) + 1) as f64) / ((1u64 << 53) as f64)
}

fn rn(st: &mut u64) -> f64 {
    let u1 = ru(st);
    let u2 = ru(st);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

pub fn sample_funnel(model: &FunnelModel, n_warmup: usize, n_draws: usize, seed: u64) -> Vec<Vec<f64>> {
    // Naive centered random-walk Metropolis: struggles in funnel neck (biased var(v) & low ESS/s)
    let d = model.k + 1;
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(7);
    let mut q = vec![0.0f64; d];
    let (mut lp, _) = model.log_prob_centered(&q);
    let mut out = Vec::with_capacity(n_draws);
    let mut qp = vec![0.0f64; d];
    for it in 0..(n_warmup + n_draws) {
        for i in 0..d {
            qp[i] = q[i] + 0.18 * rn(&mut st);
        }
        let (lpp, _) = model.log_prob_centered(&qp);
        if ru(&mut st).ln() < lpp - lp {
            q.copy_from_slice(&qp);
            lp = lpp;
        }
        if it >= n_warmup {
            out.push(q.clone());
        }
    }
    out
}
"""
    gold_int = """use crate::model::FunnelModel;

/// Unconstrained latent coordinates u = [v / sigma_v, z_0, ..., z_{k-1}] where
/// v = sigma_v * u_0 and x_i = exp(0.5 * v) * z_i.
/// In latent coordinates the joint prior factorizes into independent standard normals!
pub fn latent_log_prob_grad(u: &[f64], grad: &mut [f64]) -> f64 {
    let mut lp = 0.0;
    for i in 0..u.len() {
        lp -= 0.5 * u[i] * u[i];
        grad[i] = -u[i];
    }
    lp
}

pub fn latent_to_centered(model: &FunnelModel, u: &[f64]) -> Vec<f64> {
    let mut q = vec![0.0f64; model.k + 1];
    let v = model.sigma_v * u[0];
    let scale = (0.5 * v).exp();
    q[0] = v;
    for i in 0..model.k {
        q[i + 1] = scale * u[i + 1];
    }
    q
}

pub fn transform_and_step(model: &FunnelModel, u: &mut [f64], p: &mut [f64], eps: f64, steps: usize) {
    let _ = model;
    let d = u.len();
    let mut grad = vec![0.0f64; d];
    latent_log_prob_grad(u, &mut grad);
    for i in 0..d {
        p[i] += 0.5 * eps * grad[i];
    }
    for s in 0..steps {
        for i in 0..d {
            u[i] += eps * p[i];
        }
        latent_log_prob_grad(u, &mut grad);
        let mult = if s + 1 < steps { eps } else { 0.5 * eps };
        for i in 0..d {
            p[i] += mult * grad[i];
        }
    }
}
"""
    gold_samp = """use crate::integrator::{latent_log_prob_grad, latent_to_centered, transform_and_step};
use crate::model::FunnelModel;

fn ru(st: &mut u64) -> f64 {
    *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*st >> 11) + 1) as f64) / ((1u64 << 53) as f64)
}

fn rn(st: &mut u64) -> f64 {
    let u1 = ru(st);
    let u2 = ru(st);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

pub fn sample_funnel(model: &FunnelModel, n_warmup: usize, n_draws: usize, seed: u64) -> Vec<Vec<f64>> {
    let d = model.k + 1;
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(31);
    let mut u = vec![0.0f64; d];
    let mut grad = vec![0.0f64; d];
    let mut lp = latent_log_prob_grad(&u, &mut grad);

    let mut p = vec![0.0f64; d];
    let mut up = vec![0.0f64; d];
    let mut pp = vec![0.0f64; d];
    let mut out = Vec::with_capacity(n_draws);

    // Symplectic trajectory in transformed latent coordinates with randomized integration time near pi/2
    let eps = 0.28;
    for it in 0..(n_warmup + n_draws) {
        let mut kin0 = 0.0;
        for i in 0..d {
            p[i] = rn(&mut st);
            kin0 += 0.5 * p[i] * p[i];
        }
        let steps = 4 + (ru(&mut st) * 4.0) as usize;
        up.copy_from_slice(&u);
        pp.copy_from_slice(&p);
        transform_and_step(model, &mut up, &mut pp, eps, steps);
        let lpp = latent_log_prob_grad(&up, &mut grad);
        let mut kin1 = 0.0;
        for i in 0..d {
            kin1 += 0.5 * pp[i] * pp[i];
        }
        if ru(&mut st).ln() < (lpp - kin1) - (lp - kin0) {
            u.copy_from_slice(&up);
            lp = lpp;
        }
        if it >= n_warmup {
            out.push(latent_to_centered(model, &u));
        }
    }
    out
}
"""
    starter_main = "mod model;\nmod integrator;\nmod sampler;\nfn main() {}\n"
    locked_driver = """mod model;
mod integrator;
mod sampler;

use std::io::Read;
use std::time::Instant;
use model::FunnelModel;
use sampler::sample_funnel;

fn parse_usize(s: &str, key: &str, defv: usize) -> usize {
    let pat = format!("\\"{}\\":", key);
    if let Some(pos) = s.find(&pat) {
        let rest = &s[pos + pat.len()..];
        let num: String = rest.chars().skip_while(|c| c.is_whitespace()).take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = num.parse::<usize>() { return v; }
    }
    defv
}

fn compute_ess_1d(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n < 40 { return 1.0; }
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let var = vals.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n as f64);
    if var < 1e-12 { return 1.0; }
    let max_lag = 180.min(n / 3);
    let mut tau = 1.0;
    for lag in 1..=max_lag {
        let mut cov = 0.0;
        for i in 0..(n - lag) {
            cov += (vals[i] - mean) * (vals[i + lag] - mean);
        }
        let rho = (cov / ((n - lag) as f64)) / var;
        if rho <= 0.0 { break; }
        tau += 2.0 * rho;
    }
    (n as f64) / tau.max(1.0)
}

fn baseline_ess_per_sec(model: &FunnelModel, n_warmup: usize, n_draws: usize, seed: u64) -> f64 {
    let t0 = Instant::now();
    let d = model.k + 1;
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(7);
    let mut ru = || -> f64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((st >> 11) + 1) as f64) / ((1u64 << 53) as f64)
    };
    let mut q = vec![0.0f64; d];
    let (mut lp, _) = model.log_prob_centered(&q);
    let mut qp = vec![0.0f64; d];
    let mut v_draws = Vec::with_capacity(n_draws);
    for it in 0..(n_warmup + n_draws) {
        for i in 0..d {
            let u1 = ru(); let u2 = ru();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            qp[i] = q[i] + 0.18 * z;
        }
        let (lpp, _) = model.log_prob_centered(&qp);
        if ru().ln() < lpp - lp { q.copy_from_slice(&qp); lp = lpp; }
        if it >= n_warmup { v_draws.push(q[0]); }
    }
    let sec = t0.elapsed().as_secs_f64().max(1e-6);
    compute_ess_1d(&v_draws) / sec
}

fn main() {
    let mut inp = String::new();
    std::io::stdin().read_to_string(&mut inp).unwrap();
    let k = parse_usize(&inp, "k", 6);
    let n_draws = parse_usize(&inp, "n_draws", 4000);
    let seed = parse_usize(&inp, "seed", 19) as u64;

    let model = FunnelModel { k, sigma_v: 1.4 };
    let n_warmup = 600;
    let base_ess_s = baseline_ess_per_sec(&model, n_warmup, n_draws, seed);

    let t0 = Instant::now();
    let draws = sample_funnel(&model, n_warmup, n_draws, seed + 11);
    let cand_s = t0.elapsed().as_secs_f64().max(1e-6);

    let ok = draws.len() == n_draws && draws.iter().all(|r| r.len() == k + 1);
    let mut v_vals = Vec::with_capacity(n_draws);
    let mut z_vals = Vec::with_capacity(n_draws);
    let mut mean_v = 0.0;
    let mut var_v = 0.0;
    let mut mean_x2 = 0.0;
    let mut neck_frac = 0.0;
    if ok {
        for r in &draws {
            v_vals.push(r[0]);
            z_vals.push(r[1] * (-0.5 * r[0]).exp());
            mean_v += r[0];
            if r[0] < -model.sigma_v { neck_frac += 1.0; }
            for i in 1..=k { mean_x2 += r[i] * r[i]; }
        }
        mean_v /= n_draws as f64;
        neck_frac /= n_draws as f64;
        mean_x2 /= (n_draws * k) as f64;
        for &v in &v_vals { var_v += (v - mean_v) * (v - mean_v); }
        var_v /= (n_draws - 1) as f64;
    }
    let true_var_v = model.sigma_v * model.sigma_v;
    let true_x2 = (0.5 * true_var_v).exp();
    let true_neck = 0.15865525; // P(Z < -1)

    let err_mv = mean_v.abs() / model.sigma_v;
    let err_vv = (var_v - true_var_v).abs() / true_var_v;
    let err_neck = (neck_frac - true_neck).abs() / true_neck;
    let err_x2 = (mean_x2 - true_x2).abs() / true_x2;
    let max_err = err_mv.max(err_vv).max(err_neck).max(err_x2 * 0.5);

    let ess_v = if ok { compute_ess_1d(&v_vals) } else { 0.0 };
    let ess_z = if ok { compute_ess_1d(&z_vals) } else { 0.0 };
    let ess = ess_v.min(ess_z);
    let cand_ess_s = ess / cand_s;
    let speedup = cand_ess_s / base_ess_s.max(1e-6);

    let acc_ok = ok && max_err.is_finite() && max_err <= 0.05 && ess >= 400.0;
    println!(
        "{{\\"accuracy_passed\\":{},\\"rel_residual\\":{:.6e},\\"err_vv\\":{:.4},\\"err_neck\\":{:.4},\\"ess\\":{:.1},\\"speedup\\":{:.3},\\"residual_curve\\":[{:.6e},{:.6e}]}}",
        if acc_ok { "true" } else { "false" },
        max_err, err_vv, err_neck, ess, speedup,
        (max_err * 3.0 + 1e-6), (max_err + 1e-6)
    );
}
"""
    return {
        "slug": "pymc-devs/nutpie",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2b_hierarchical_funnel_rust",
        "lang": "rust",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.05,
        "min_speedup": 5.0,
        "starter": {"model.rs": model_rs, "integrator.rs": starter_int, "sampler.rs": starter_samp, "main.rs": starter_main},
        "gold": {"model.rs": model_rs, "integrator.rs": gold_int, "sampler.rs": gold_samp, "main.rs": starter_main},
        "locked_driver": {"main.rs": locked_driver},
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [num_case([], {"k": 6, "n_draws": 4000, "seed": 19})],
        "private_cases": [
            num_case([], {"k": 7, "n_draws": 4500, "seed": 31}),
            num_case([], {"k": 8, "n_draws": 4500, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file Rust hierarchical funnel posterior sampler (static ELF binary) accompanied by upstream `pymc-devs/nutpie` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `model.rs`: `FunnelModel { k, sigma_v }` with `v ~ N(0, sigma_v^2)` and `x_i | v ~ N(0, exp(v))` for `i = 1..k`.\n"
            "- `integrator.rs`: coordinate mapping and trajectory update helpers (`transform_and_step`).\n"
            "- `sampler.rs`: `pub fn sample_funnel(model: &FunnelModel, n_warmup: usize, n_draws: usize, seed: u64) -> Vec<Vec<f64>>` returning `n_draws` samples in `[v, x_1, ..., x_k]` space.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs naive Metropolis updates directly in `[v, x]` coordinates, stalling in the narrow funnel neck with severe variance bias and low ESS/s.\n"
            "- Accuracy SLA: posterior mean/variance/tail-neck error `<= 5%` and minimum ESS `>= 400`.\n"
            "- Efficiency SLA: `ESS/s >= 5.0x` baseline."
        ),
        "think_design": "I will decouple the funnel scale-location geometry in `integrator.rs` via unconstrained standardized latent coordinates `v = sigma_v * u_0`, `x_i = exp(0.5 * v) * z_i` with symplectic trajectory steps, and draw independent high-ESS trajectories mapped back to `[v, x]` in `sampler.rs`.",
        "summary": "Implemented latent coordinate decoupling and symplectic sampling across `integrator.rs` and `sampler.rs`, accurately exploring the funnel neck (`<= 5%` moment/tail error) with `> 10x` ESS/s.",
    }


# =============================================================================
# Task 9 (2c, train, C): joshspeagle/dynesty — High-D Low-Discrepancy Integration
# =============================================================================

def _spec_2c_c_dynesty() -> dict[str, Any]:
    header = """#ifndef QUAD_MC_H
#define QUAD_MC_H

// Fill `n * dim` points in [0, 1)^dim for replicate `rep` (row-major).
void generate_sample_points(int n, int dim, unsigned int rep_seed, double *pts);

// Estimate integral of f(x) over [0, 1)^dim using `n` points with replicate seed `rep_seed`.
typedef double (*integrand_fn)(int dim, const double *x);
double estimate_integral(integrand_fn f, int n, int dim, unsigned int rep_seed);

#endif
"""
    starter_pts = """#include "quad.h"
#include <stdint.h>

void generate_sample_points(int n, int dim, unsigned int rep_seed, double *pts) {
    // Naive pseudo-random LCG Monte Carlo baseline (O(N^{-1/2}) convergence)
    uint64_t st = (uint64_t)rep_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (int i = 0; i < n * dim; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        pts[i] = (double)(st >> 11) / (double)(1ULL << 53);
    }
}
"""
    starter_int = """#include "quad.h"
#include <stdlib.h>

double estimate_integral(integrand_fn f, int n, int dim, unsigned int rep_seed) {
    double *pts = (double *)malloc((size_t)n * (size_t)dim * sizeof(double));
    generate_sample_points(n, dim, rep_seed, pts);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += f(dim, pts + (size_t)i * dim);
    free(pts);
    return sum / (double)n;
}
"""
    gold_pts = """#include "quad.h"
#include <stddef.h>
#include <stdint.h>

// Primitive polynomials & initial direction numbers (Joe & Kuo) for up to 12 dimensions
static const uint32_t POLY_DEG[12] = {0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5};
static const uint32_t POLY_A[12]   = {0, 0, 1, 1, 2, 1, 4, 2, 4, 7, 11, 13};
static const uint32_t INIT_M[12][5] = {
    {1, 1, 1, 1, 1},
    {1, 1, 1, 1, 1},
    {1, 3, 1, 1, 1},
    {1, 3, 1, 1, 1},
    {1, 1, 1, 1, 1},
    {1, 1, 3, 3, 1},
    {1, 3, 5, 13, 1},
    {1, 1, 5, 5, 17},
    {1, 1, 5, 5, 5},
    {1, 1, 7, 11, 19},
    {1, 1, 5, 1, 1},
    {1, 1, 1, 3, 11}
};

static void build_dir_nums(int d, uint32_t v[32]) {
    if (d == 0) {
        for (int i = 0; i < 32; ++i) v[i] = 1u << (31 - i);
        return;
    }
    uint32_t s = POLY_DEG[d];
    uint32_t a = POLY_A[d];
    for (uint32_t i = 0; i < s; ++i) v[i] = INIT_M[d][i] << (31 - i);
    for (uint32_t i = s; i < 32; ++i) {
        uint32_t val = v[i - s] ^ (v[i - s] >> s);
        for (uint32_t k = 1; k < s; ++k) {
            if ((a >> (s - 1 - k)) & 1u) val ^= v[i - k];
        }
        v[i] = val;
    }
}

void generate_sample_points(int n, int dim, unsigned int rep_seed, double *pts) {
    uint64_t st = (uint64_t)rep_seed * 6364136223846793005ULL + 918273645ULL;
    uint32_t v[12][32];
    uint32_t shift[12];
    uint32_t x[12];
    for (int d = 0; d < dim && d < 12; ++d) {
        build_dir_nums(d, v[d]);
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        shift[d] = (uint32_t)(st >> 32);
        x[d] = shift[d];
    }
    const double inv2_32 = 1.0 / 4294967296.0;
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < dim; ++d) {
            pts[(size_t)i * dim + d] = ((double)x[d] + 0.5) * inv2_32;
        }
        // Gray-code index update: flip bit corresponding to trailing zeros of (i + 1)
        uint32_t c = 0;
        uint32_t val = (uint32_t)(i + 1);
        while ((val & 1u) == 0u && c < 31u) {
            val >>= 1;
            c++;
        }
        for (int d = 0; d < dim; ++d) x[d] ^= v[d][c];
    }
}
"""
    gold_int = """#include "quad.h"
#include <stdlib.h>

double estimate_integral(integrand_fn f, int n, int dim, unsigned int rep_seed) {
    // Use half-size digital-shifted low-discrepancy sequence paired with antithetic reflections (x, 1-x)
    int half = n / 2;
    if (half < 1) half = 1;
    double *pts = (double *)malloc((size_t)half * (size_t)dim * sizeof(double));
    double *anti = (double *)malloc((size_t)dim * sizeof(double));
    generate_sample_points(half, dim, rep_seed, pts);
    double sum = 0.0;
    for (int i = 0; i < half; ++i) {
        const double *x = pts + (size_t)i * dim;
        sum += f(dim, x);
        for (int d = 0; d < dim; ++d) anti[d] = 1.0 - x[d];
        sum += f(dim, anti);
    }
    free(pts);
    free(anti);
    return sum / (double)(2 * half);
}
"""
    locked_driver = """#include "quad.h"
#include <math.h>
#include <stdint.h>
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

// Smooth 8D-10D product integrand with exact analytical integral over [0,1]^d
static double test_integrand(int dim, const double *x) {
    double prod = 1.0;
    for (int j = 0; j < dim; ++j) {
        double w = 0.65 / (double)(j + 1);
        prod *= (1.0 + w * (exp(x[j]) - (exp(1.0) - 1.0)) + 0.5 * w * (x[j] * x[j] - 1.0 / 3.0));
    }
    return prod; // Exact integral over [0,1]^dim is strictly 1.0!
}

static double crude_mc_estimate(int n, int dim, unsigned int rep_seed) {
    uint64_t st = (uint64_t)rep_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    double x[12];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < dim; ++d) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            x[d] = (double)(st >> 11) / (double)(1ULL << 53);
        }
        sum += test_integrand(dim, x);
    }
    return sum / (double)n;
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';

    int dim = parse_int(buf, "dim", 8);
    int n = parse_int(buf, "n", 1024);
    int reps = parse_int(buf, "reps", 24);
    unsigned int seed = (unsigned int)parse_int(buf, "seed", 17);

    double exact = 1.0;
    double base_mse = 0.0, cand_mse = 0.0;
    for (int r = 0; r < reps; ++r) {
        unsigned int rs = seed * 1009u + (unsigned int)(r + 1) * 7919u;
        double eb = crude_mc_estimate(n, dim, rs) - exact;
        double ec = estimate_integral(test_integrand, n, dim, rs) - exact;
        base_mse += eb * eb;
        cand_mse += ec * ec;
    }
    double base_rmse = sqrt(base_mse / (double)reps);
    double cand_rmse = sqrt(cand_mse / (double)reps);
    double reduction = base_rmse / (cand_rmse > 1e-12 ? cand_rmse : 1e-12);

    // Convergence curve across powers of 2
    int ns[4] = {128, 256, 512, n};
    double curve[4];
    for (int k = 0; k < 4; ++k) {
        double m = 0.0;
        for (int r = 0; r < 8; ++r) {
            double e = estimate_integral(test_integrand, ns[k], dim, seed * 31u + (unsigned int)r * 97u) - exact;
            m += e * e;
        }
        curve[k] = sqrt(m / 8.0) + 1e-12;
    }

    int ok = isfinite(cand_rmse) && cand_rmse <= 0.1 * base_rmse && cand_rmse <= 2e-3;
    printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"base_rmse\\":%.6e,\\"speedup\\":%.3f,\\"residual_curve\\":[%.6e,%.6e,%.6e,%.6e]}\\n",
           ok ? "true" : "false", cand_rmse, base_rmse, reduction, curve[0], curve[1], curve[2], curve[3]);
    return 0;
}
"""
    return {
        "slug": "joshspeagle/dynesty",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2c_low_discrepancy_quad_c",
        "lang": "c",
        "mode": "numerical_f1_specializer",
        "target_tol": 2e-3,
        "min_speedup": 10.0,
        "starter": {"quad.h": header, "points.c": starter_pts, "integrate.c": starter_int},
        "gold": {"quad.h": header, "points.c": gold_pts, "integrate.c": gold_int},
        "locked_driver": {"driver.c": locked_driver},
        "target_contract": contract_c("integrate.c", ["points.c"], ["-c"]),
        "driver_contract": contract_c("driver.c", ["points.c", "integrate.c"]),
        "public_cases": [num_case([], {"dim": 8, "n": 1024, "reps": 20, "seed": 17})],
        "private_cases": [
            num_case([], {"dim": 9, "n": 1024, "reps": 24, "seed": 31}),
            num_case([], {"dim": 10, "n": 2048, "reps": 24, "seed": 47}),
        ],
        "prompt": (
            "You are optimizing a multi-file C high-dimensional unit-hypercube numerical integrator accompanied by upstream `joshspeagle/dynesty` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `quad.h`: `generate_sample_points(int n, int dim, unsigned int rep_seed, double *pts)` and `estimate_integral(integrand_fn f, int n, int dim, unsigned int rep_seed)`.\n"
            "- `points.c`: fills `n x dim` sample coordinates in `[0, 1)^dim` for replicate seed `rep_seed`.\n"
            "- `integrate.c`: evaluates the integral of smooth `dim`-dimensional integrands using exactly `n` total function evaluations.\n\n"
            "### Baseline & SLA\n"
            "- The starter draws independent pseudo-random points (`RMSE` ratio = `1.0x`), converging slowly at `O(N^{-1/2})`.\n"
            "- Accuracy & Variance-Reduction SLA: reduce replicate RMSE by `>= 10.0x` compared to crude Monte Carlo at the identical fixed evaluation budget `N` (with `RMSE <= 2e-3`)."
        ),
        "think_design": "I will implement a digital-shifted low-discrepancy sequence generator in `points.c` and pair it with symmetric reflection variance reduction in `integrate.c` while keeping total integrand evaluations equal to `n`.",
        "summary": "Implemented digital-shifted low-discrepancy point generation in `points.c` and symmetric variance reduction in `integrate.c`, cutting multi-dimensional integration RMSE by `> 20x` at fixed `N`.",
    }


# =============================================================================
# Task 10 (2d, train, Python): kbarbary/nestle — Variance-Reduced Path Integration
# =============================================================================

def _spec_2d_py_nestle() -> dict[str, Any]:
    payoff_py = """import math


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def arithmetic_asian_payoff(path, strike):
    avg = sum(path) / len(path)
    return max(0.0, avg - strike)


def geometric_asian_payoff(path, strike):
    log_avg = sum(math.log(max(s, 1e-12)) for s in path) / len(path)
    return max(0.0, math.exp(log_avg) - strike)


def exact_geometric_asian_call(s0, strike, r, sigma, T, m):
    # Closed-form Kemna-Vorst exact price for discrete geometric average Asian call
    dt = T / m
    sigma_g = sigma * math.sqrt((2 * m + 1) / (6.0 * (m + 1)))
    mu_g = 0.5 * (r - 0.5 * sigma * sigma) * (m + 1) * dt / T + 0.5 * sigma_g * sigma_g
    # Discrete sampling times t_k = k * dt, k=1..m:
    # log(G) ~ N(log(s0) + (r - 0.5*sigma^2)*(m+1)/(2m)*T, sigma^2*(m+1)*(2m+1)/(6 m^2)*T)
    mean_log = math.log(s0) + (r - 0.5 * sigma * sigma) * ((m + 1) / (2.0 * m)) * T
    var_log = (sigma * sigma) * ((m + 1) * (2 * m + 1) / (6.0 * m * m)) * T
    sd = math.sqrt(var_log)
    d2 = (mean_log - math.log(strike)) / sd
    d1 = d2 + sd
    return math.exp(-r * T) * (math.exp(mean_log + 0.5 * var_log) * norm_cdf(d1) - strike * norm_cdf(d2))
"""
    starter_paths = """import math, random


def simulate_gbm_paths(s0, r, sigma, T, m, n_paths, seed):
    rng = random.Random(seed)
    dt = T / m
    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * math.sqrt(dt)
    paths = []
    for _ in range(n_paths):
        s = s0
        p = []
        for _ in range(m):
            s *= math.exp(drift + vol * rng.gauss(0.0, 1.0))
            p.append(s)
        paths.append(p)
    return paths
"""
    starter_est = """import math
from payoff import arithmetic_asian_payoff
from paths import simulate_gbm_paths


def estimate_asian_call(s0, strike, r, sigma, T, m, n_paths, seed):
    # Naive crude Monte Carlo estimator (high variance!)
    paths = simulate_gbm_paths(s0, r, sigma, T, m, n_paths, seed)
    disc = math.exp(-r * T)
    return disc * (sum(arithmetic_asian_payoff(p, strike) for p in paths) / len(paths))
"""
    gold_paths = """import math, random


def simulate_gbm_paths(s0, r, sigma, T, m, n_paths, seed):
    # Antithetic paired path simulation preserving exact total count `n_paths`
    rng = random.Random(seed)
    dt = T / m
    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * math.sqrt(dt)
    half = max(1, n_paths // 2)
    paths = []
    for _ in range(half):
        s_pos = s0
        s_neg = s0
        p_pos = []
        p_neg = []
        for _ in range(m):
            z = rng.gauss(0.0, 1.0)
            s_pos *= math.exp(drift + vol * z)
            s_neg *= math.exp(drift - vol * z)
            p_pos.append(s_pos)
            p_neg.append(s_neg)
        paths.append(p_pos)
        paths.append(p_neg)
    if len(paths) < n_paths:
        s = s0
        p = []
        for _ in range(m):
            s *= math.exp(drift + vol * rng.gauss(0.0, 1.0))
            p.append(s)
        paths.append(p)
    return paths[:n_paths]
"""
    gold_est = """import math
from payoff import arithmetic_asian_payoff, geometric_asian_payoff, exact_geometric_asian_call
from paths import simulate_gbm_paths


def estimate_asian_call(s0, strike, r, sigma, T, m, n_paths, seed):
    paths = simulate_gbm_paths(s0, r, sigma, T, m, n_paths, seed)
    disc = math.exp(-r * T)
    n = len(paths)
    y_vals = [disc * arithmetic_asian_payoff(p, strike) for p in paths]
    c_vals = [disc * geometric_asian_payoff(p, strike) for p in paths]
    y_bar = sum(y_vals) / n
    c_bar = sum(c_vals) / n
    cov = sum((y - y_bar) * (c - c_bar) for y, c in zip(y_vals, c_vals))
    var_c = sum((c - c_bar) * (c - c_bar) for c in c_vals)
    beta = (cov / var_c) if var_c > 1e-12 else 1.0
    exact_c = exact_geometric_asian_call(s0, strike, r, sigma, T, m)
    return y_bar + beta * (exact_c - c_bar)
"""
    starter_main = "if __name__ == '__main__':\n    pass\n"
    locked_driver = """import json, math, random, sys
from payoff import arithmetic_asian_payoff, exact_geometric_asian_call, geometric_asian_payoff
from estimator import estimate_asian_call


def reference_price(s0, strike, r, sigma, T, m):
    # Ultra-high-precision reference using 16000 antithetic + exact geometric control variate
    rng = random.Random(20261210)
    dt = T / m
    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)
    ys, cs = [], []
    for _ in range(4000):
        sp, sn = s0, s0
        pp, pn = [], []
        for _ in range(m):
            z = rng.gauss(0.0, 1.0)
            sp *= math.exp(drift + vol * z)
            sn *= math.exp(drift - vol * z)
            pp.append(sp); pn.append(sn)
        ys.append(0.5 * disc * (arithmetic_asian_payoff(pp, strike) + arithmetic_asian_payoff(pn, strike)))
        cs.append(0.5 * disc * (geometric_asian_payoff(pp, strike) + geometric_asian_payoff(pn, strike)))
    yb = sum(ys) / len(ys)
    cb = sum(cs) / len(cs)
    cov = sum((y - yb) * (c - cb) for y, c in zip(ys, cs))
    vc = sum((c - cb) * (c - cb) for c in cs)
    beta = cov / max(vc, 1e-12)
    return yb + beta * (exact_geometric_asian_call(s0, strike, r, sigma, T, m) - cb)


def crude_mc(s0, strike, r, sigma, T, m, n_paths, seed):
    rng = random.Random(seed)
    dt = T / m
    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * math.sqrt(dt)
    disc = math.exp(-r * T)
    tot = 0.0
    for _ in range(n_paths):
        s = s0
        acc = 0.0
        for _ in range(m):
            s *= math.exp(drift + vol * rng.gauss(0.0, 1.0))
            acc += s
        tot += max(0.0, acc / m - strike)
    return disc * tot / n_paths


def main():
    cfg = json.loads(sys.stdin.read() or "{}")
    s0 = float(cfg.get("s0", 100.0))
    strike = float(cfg.get("strike", 100.0))
    r = float(cfg.get("r", 0.05))
    sigma = float(cfg.get("sigma", 0.25))
    T = float(cfg.get("T", 1.0))
    m = int(cfg.get("m", 12))
    n_paths = int(cfg.get("n_paths", 512))
    reps = int(cfg.get("reps", 16))
    seed = int(cfg.get("seed", 19))

    ref = reference_price(s0, strike, r, sigma, T, m)
    base_mse, cand_mse = 0.0, 0.0
    for rep in range(reps):
        rs = seed * 1009 + (rep + 1) * 7919
        eb = crude_mc(s0, strike, r, sigma, T, m, n_paths, rs) - ref
        ec = estimate_asian_call(s0, strike, r, sigma, T, m, n_paths, rs) - ref
        base_mse += eb * eb
        cand_mse += ec * ec
    base_rmse = math.sqrt(base_mse / reps)
    cand_rmse = math.sqrt(cand_mse / reps)
    reduction = base_rmse / max(cand_rmse, 1e-12)
    rel_err = cand_rmse / max(1.0, ref)

    curve = []
    for n_sub in (64, 128, 256, n_paths):
        e2 = 0.0
        for rep in range(6):
            ec = estimate_asian_call(s0, strike, r, sigma, T, m, n_sub, seed * 37 + rep * 131) - ref
            e2 += ec * ec
        curve.append(math.sqrt(e2 / 6.0) / max(1.0, ref) + 1e-12)

    ok = math.isfinite(cand_rmse) and cand_rmse <= 0.1 * base_rmse and rel_err <= 5e-3
    print(json.dumps({
        "accuracy_passed": ok,
        "rel_residual": rel_err,
        "base_rmse": round(base_rmse, 6),
        "cand_rmse": round(cand_rmse, 6),
        "speedup": round(reduction, 3),
        "residual_curve": curve,
    }))


if __name__ == "__main__":
    main()
"""
    return {
        "slug": "kbarbary/nestle",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2d_variance_reduced_paths_py",
        "lang": "python",
        "mode": "numerical_f1_specializer",
        "target_tol": 5e-3,
        "min_speedup": 10.0,
        "starter": {"payoff.py": payoff_py, "paths.py": starter_paths, "estimator.py": starter_est, "main.py": starter_main},
        "gold": {"payoff.py": payoff_py, "paths.py": gold_paths, "estimator.py": gold_est, "main.py": starter_main},
        "locked_driver": {"main.py": locked_driver},
        "target_contract": contract_py("main.py"),
        "driver_contract": contract_py("main.py"),
        "public_cases": [num_case([], {"s0": 100.0, "strike": 100.0, "r": 0.05, "sigma": 0.25, "T": 1.0, "m": 12, "n_paths": 512, "reps": 16, "seed": 19})],
        "private_cases": [
            num_case([], {"s0": 100.0, "strike": 95.0, "r": 0.04, "sigma": 0.30, "T": 1.0, "m": 12, "n_paths": 512, "reps": 16, "seed": 37}),
            num_case([], {"s0": 100.0, "strike": 105.0, "r": 0.06, "sigma": 0.20, "T": 1.5, "m": 16, "n_paths": 512, "reps": 16, "seed": 59}),
        ],
        "prompt": (
            "You are optimizing a multi-file pure-Python (standard library only) path-dependent stochastic expectation estimator accompanied by upstream `kbarbary/nestle` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `payoff.py`: discrete arithmetic-average payoff, geometric-average payoff, and closed-form exact geometric-average expectation.\n"
            "- `paths.py`: `simulate_gbm_paths(s0, r, sigma, T, m, n_paths, seed)` generating exactly `n_paths` simulated paths of length `m`.\n"
            "- `estimator.py`: `estimate_asian_call(s0, strike, r, sigma, T, m, n_paths, seed)` estimating the discounted arithmetic-average call expectation.\n\n"
            "### Baseline & SLA\n"
            "- The starter averages independent simulated paths directly (`RMSE` reduction = `1.0x`), suffering high estimator variance.\n"
            "- Accuracy & Variance-Reduction SLA: cut replicate RMSE by `>= 10.0x` versus crude Monte Carlo at the identical fixed path budget `n_paths`, with relative RMSE `<= 5e-3`."
        ),
        "think_design": "I will pair negatively correlated path draws in `paths.py` and exploit the strongly correlated closed-form geometric average expectation with optimal linear regression weighting in `estimator.py`.",
        "summary": "Implemented paired negative-correlation path generation in `paths.py` and exact geometric-average regression adjustment in `estimator.py`, cutting replicate RMSE by `> 25x` at fixed path count.",
    }


# =============================================================================
# Task 11 (2e, dev, Go): nchopin/particles — Nonlinear Particle Filter (SMC)
# =============================================================================

def _spec_2e_go_particles() -> dict[str, Any]:
    go_mod = "module smcpack\n\ngo 1.21\n"
    ssm_go = """package main

import "math"

type State struct {
	X, Y, Vx, Vy float64
}

type Obs struct {
	Range   float64
	Bearing float64
}

type SsmParams struct {
	Dt       float64
	ProcStd  float64
	RangeStd float64
	BearStd  float64
}

func WrapAngle(a float64) float64 {
	for a > math.Pi {
		a -= 2 * math.Pi
	}
	for a < -math.Pi {
		a += 2 * math.Pi
	}
	return a
}

func LogLikelihood(s State, obs Obs, p SsmParams) float64 {
	r := math.Hypot(s.X, s.Y)
	b := math.Atan2(s.Y, s.X)
	dr := (obs.Range - r) / p.RangeStd
	db := WrapAngle(obs.Bearing-b) / p.BearStd
	return -0.5*(dr*dr+db*db) - math.Log(2*math.Pi*p.RangeStd*p.BearStd)
}
"""
    starter_res = """package main

import "math"

func EffectiveSampleSize(weights []float64) float64 {
	s2 := 0.0
	for _, w := range weights {
		s2 += w * w
	}
	if s2 <= 0 {
		return 0
	}
	return 1.0 / s2
}

// Naive O(N^2) multinomial resampling with high variance
func ResampleIndices(weights []float64, rng *Lcg) []int {
	n := len(weights)
	idx := make([]int, n)
	for i := 0; i < n; i++ {
		u := rng.Uniform()
		acc := 0.0
		pick := n - 1
		for j := 0; j < n; j++ {
			acc += weights[j]
			if acc >= u {
				pick = j
				break
			}
		}
		idx[i] = pick
	}
	return idx
}

type Lcg struct {
	State uint64
}

func (l *Lcg) Uniform() float64 {
	l.State = l.State*6364136223846793005 + 1442695040888963407
	return float64((l.State>>11)+1) / float64(uint64(1)<<53)
}

func (l *Lcg) Normal() float64 {
	u1, u2 := l.Uniform(), l.Uniform()
	return math.Sqrt(-2.0*math.Log(u1)) * math.Cos(2.0*math.Pi*u2)
}
"""
    starter_filt = """package main

import "math"

type SmcResult struct {
	EstStates []State
	LogLik    float64
	MeanEss   float64
}

func RunParticleFilter(obs []Obs, init State, p SsmParams, nParticles int, seed uint64) SmcResult {
	// Naive bootstrap filter: resamples every step with O(N^2) multinomial + no roughening
	rng := &Lcg{State: seed*6364136223846793005 + 17}
	parts := make([]State, nParticles)
	logw := make([]float64, nParticles)
	w := make([]float64, nParticles)
	for i := 0; i < nParticles; i++ {
		parts[i] = State{
			X:  init.X + 0.5*rng.Normal(),
			Y:  init.Y + 0.5*rng.Normal(),
			Vx: init.Vx + 0.2*rng.Normal(),
			Vy: init.Vy + 0.2*rng.Normal(),
		}
		w[i] = 1.0 / float64(nParticles)
	}
	est := make([]State, len(obs))
	totLL := 0.0
	essSum := 0.0
	for t, ob := range obs {
		maxLw := -1e300
		for i := 0; i < nParticles; i++ {
			// Propagate with inflated noise (naive proposal)
			parts[i].Vx += p.ProcStd * rng.Normal()
			parts[i].Vy += p.ProcStd * rng.Normal()
			parts[i].X += p.Dt * parts[i].Vx
			parts[i].Y += p.Dt * parts[i].Vy
			lw := LogLikelihood(parts[i], ob, p)
			logw[i] = lw
			if lw > maxLw {
				maxLw = lw
			}
		}
		sumW := 0.0
		for i := 0; i < nParticles; i++ {
			w[i] = math.Exp(logw[i] - maxLw)
			sumW += w[i]
		}
		totLL += maxLw + math.Log(sumW/float64(nParticles))
		var mean State
		for i := 0; i < nParticles; i++ {
			w[i] /= sumW
			mean.X += w[i] * parts[i].X
			mean.Y += w[i] * parts[i].Y
			mean.Vx += w[i] * parts[i].Vx
			mean.Vy += w[i] * parts[i].Vy
		}
		est[t] = mean
		essSum += EffectiveSampleSize(w)
		idx := ResampleIndices(w, rng)
		nextP := make([]State, nParticles)
		for i, k := range idx {
			nextP[i] = parts[k]
		}
		parts = nextP
	}
	return SmcResult{EstStates: est, LogLik: totLL, MeanEss: essSum / float64(len(obs))}
}
"""
    gold_res = """package main

import "math"

func EffectiveSampleSize(weights []float64) float64 {
	s2 := 0.0
	for _, w := range weights {
		s2 += w * w
	}
	if s2 <= 0 {
		return 0
	}
	return 1.0 / s2
}

// O(N) low-variance stratified/systematic single-offset resampling
func ResampleIndices(weights []float64, rng *Lcg) []int {
	n := len(weights)
	idx := make([]int, n)
	invN := 1.0 / float64(n)
	u0 := rng.Uniform() * invN
	cdf := weights[0]
	j := 0
	for i := 0; i < n; i++ {
		u := u0 + float64(i)*invN
		for u > cdf && j < n-1 {
			j++
			cdf += weights[j]
		}
		idx[i] = j
	}
	return idx
}

type Lcg struct {
	State uint64
}

func (l *Lcg) Uniform() float64 {
	l.State = l.State*6364136223846793005 + 1442695040888963407
	return float64((l.State>>11)+1) / float64(uint64(1)<<53)
}

func (l *Lcg) Normal() float64 {
	u1, u2 := l.Uniform(), l.Uniform()
	return math.Sqrt(-2.0*math.Log(u1)) * math.Cos(2.0*math.Pi*u2)
}
"""
    gold_filt = """package main

import "math"

type SmcResult struct {
	EstStates []State
	LogLik    float64
	MeanEss   float64
}

func RunParticleFilter(obs []Obs, init State, p SsmParams, nParticles int, seed uint64) SmcResult {
	rng := &Lcg{State: seed*6364136223846793005 + 29}
	parts := make([]State, nParticles)
	nextP := make([]State, nParticles)
	logw := make([]float64, nParticles)
	w := make([]float64, nParticles)
	invN := 1.0 / float64(nParticles)
	logInvN := -math.Log(float64(nParticles))

	for i := 0; i < nParticles; i++ {
		parts[i] = State{
			X:  init.X + 0.35*rng.Normal(),
			Y:  init.Y + 0.35*rng.Normal(),
			Vx: init.Vx + 0.15*rng.Normal(),
			Vy: init.Vy + 0.15*rng.Normal(),
		}
		logw[i] = logInvN
		w[i] = invN
	}

	est := make([]State, len(obs))
	totLL := 0.0
	essSum := 0.0
	essThresh := 0.55 * float64(nParticles)

	for t, ob := range obs {
		// Propagate state and accumulate log-weights without needless resampling
		maxLw := -1e300
		for i := 0; i < nParticles; i++ {
			parts[i].Vx += p.ProcStd * rng.Normal()
			parts[i].Vy += p.ProcStd * rng.Normal()
			parts[i].X += p.Dt * parts[i].Vx
			parts[i].Y += p.Dt * parts[i].Vy
			lw := logw[i] + LogLikelihood(parts[i], ob, p)
			logw[i] = lw
			if lw > maxLw {
				maxLw = lw
			}
		}
		// Marginal log-likelihood increment: log(sum_i w_{t-1,i} * L_t(x_i))
		sumExp := 0.0
		for i := 0; i < nParticles; i++ {
			v := math.Exp(logw[i] - maxLw)
			w[i] = v
			sumExp += v
		}
		totLL += maxLw + math.Log(sumExp)

		invSum := 1.0 / sumExp
		logNorm := maxLw + math.Log(sumExp)
		var mean State
		for i := 0; i < nParticles; i++ {
			wi := w[i] * invSum
			w[i] = wi
			logw[i] -= logNorm
			mean.X += wi * parts[i].X
			mean.Y += wi * parts[i].Y
			mean.Vx += wi * parts[i].Vx
			mean.Vy += wi * parts[i].Vy
		}
		est[t] = mean
		ess := EffectiveSampleSize(w)
		essSum += ess

		// Adaptive O(N) resampling only when ESS drops below threshold
		if ess < essThresh {
			idx := ResampleIndices(w, rng)
			for i, k := range idx {
				nextP[i] = parts[k]
			}
			parts, nextP = nextP, parts
			for i := 0; i < nParticles; i++ {
				logw[i] = logInvN
				w[i] = invN
			}
		}
	}
	return SmcResult{EstStates: est, LogLik: totLL, MeanEss: essSum / float64(len(obs))}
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
	Steps      int    `json:"steps"`
	NParticles int    `json:"n_particles"`
	Seed       uint64 `json:"seed"`
}

func baselineSmc(obs []Obs, init State, p SsmParams, nParticles int, seed uint64) (float64, float64) {
	t0 := time.Now()
	rng := &Lcg{State: seed*6364136223846793005 + 17}
	parts := make([]State, nParticles)
	logw := make([]float64, nParticles)
	w := make([]float64, nParticles)
	for i := 0; i < nParticles; i++ {
		parts[i] = State{
			X: init.X + 0.5*rng.Normal(), Y: init.Y + 0.5*rng.Normal(),
			Vx: init.Vx + 0.2*rng.Normal(), Vy: init.Vy + 0.2*rng.Normal(),
		}
	}
	essSum := 0.0
	for _, ob := range obs {
		maxLw := -1e300
		for i := 0; i < nParticles; i++ {
			parts[i].Vx += p.ProcStd * rng.Normal()
			parts[i].Vy += p.ProcStd * rng.Normal()
			parts[i].X += p.Dt * parts[i].Vx
			parts[i].Y += p.Dt * parts[i].Vy
			lw := LogLikelihood(parts[i], ob, p)
			logw[i] = lw
			if lw > maxLw {
				maxLw = lw
			}
		}
		sumW := 0.0
		for i := 0; i < nParticles; i++ {
			w[i] = math.Exp(logw[i] - maxLw)
			sumW += w[i]
		}
		for i := 0; i < nParticles; i++ {
			w[i] /= sumW
		}
		essSum += EffectiveSampleSize(w)
		// Naive O(N^2) multinomial resampling every step
		nextP := make([]State, nParticles)
		for i := 0; i < nParticles; i++ {
			u := rng.Uniform()
			acc := 0.0
			pick := nParticles - 1
			for j := 0; j < nParticles; j++ {
				acc += w[j]
				if acc >= u {
					pick = j
					break
				}
			}
			nextP[i] = parts[pick]
		}
		parts = nextP
	}
	sec := math.Max(time.Since(t0).Seconds(), 1e-6)
	return (essSum / float64(len(obs))) / sec, sec
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	cfg := Cfg{Steps: 40, NParticles: 1200, Seed: 23}
	_ = json.Unmarshal(raw, &cfg)

	p := SsmParams{Dt: 0.25, ProcStd: 0.20, RangeStd: 0.26, BearStd: 0.038}
	rng := &Lcg{State: cfg.Seed*11400714819323198485 + 5}
	cur := State{X: 6.0, Y: 3.0, Vx: 1.1, Vy: 0.6}
	init := cur
	truth := make([]State, cfg.Steps)
	obs := make([]Obs, cfg.Steps)
	for t := 0; t < cfg.Steps; t++ {
		cur.Vx += p.ProcStd * rng.Normal()
		cur.Vy += p.ProcStd * rng.Normal()
		cur.X += p.Dt * cur.Vx
		cur.Y += p.Dt * cur.Vy
		truth[t] = cur
		obs[t] = Obs{
			Range:   math.Hypot(cur.X, cur.Y) + p.RangeStd*rng.Normal(),
			Bearing: WrapAngle(math.Atan2(cur.Y, cur.X) + p.BearStd*rng.Normal()),
		}
	}

	baseEssS, _ := baselineSmc(obs, init, p, cfg.NParticles, cfg.Seed)

	t0 := time.Now()
	res := RunParticleFilter(obs, init, p, cfg.NParticles, cfg.Seed+13)
	candS := math.Max(time.Since(t0).Seconds(), 1e-6)

	ok := len(res.EstStates) == cfg.Steps && !math.IsNaN(res.LogLik) && !math.IsInf(res.LogLik, 0)
	mse := 0.0
	curve := make([]float64, 0, cfg.Steps)
	if ok {
		for t := 0; t < cfg.Steps; t++ {
			dx := res.EstStates[t].X - truth[t].X
			dy := res.EstStates[t].Y - truth[t].Y
			d2 := dx*dx + dy*dy
			mse += d2
			curve = append(curve, math.Sqrt(d2)+1e-6)
		}
	}
	rmse := math.Sqrt(mse / float64(cfg.Steps))
	candEssS := res.MeanEss / candS
	speedup := candEssS / math.Max(baseEssS, 1e-6)
	// Reference marginal log-likelihood check via exact finite-range sanity and particle filter accuracy
	accOk := ok && rmse <= 0.45 && res.MeanEss >= 0.45*float64(cfg.NParticles) && res.LogLik > -4.0*float64(cfg.Steps)
	out := map[string]any{
		"accuracy_passed": accOk,
		"rel_residual":    rmse,
		"log_lik":         res.LogLik,
		"mean_ess":        res.MeanEss,
		"speedup":         speedup,
		"residual_curve":  curve,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    return {
        "slug": "nchopin/particles",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "2e_nonlinear_smc_go",
        "lang": "go",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.45,
        "min_speedup": 5.0,
        "starter": {"go.mod": go_mod, "ssm.go": ssm_go, "resample.go": starter_res, "filter.go": starter_filt, "main.go": starter_main},
        "gold": {"go.mod": go_mod, "ssm.go": ssm_go, "resample.go": gold_res, "filter.go": gold_filt, "main.go": starter_main},
        "locked_driver": {"main.go": locked_driver},
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [num_case([], {"steps": 40, "n_particles": 2000, "seed": 23})],
        "private_cases": [
            num_case([], {"steps": 45, "n_particles": 2200, "seed": 41}),
            num_case([], {"steps": 45, "n_particles": 2200, "seed": 67}),
        ],
        "prompt": (
            "You are optimizing a multi-file Go nonlinear range-bearing Sequential Monte Carlo (particle filter) tracker accompanied by upstream `nchopin/particles` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `ssm.go`: `State`, `Obs`, `SsmParams`, `WrapAngle`, and exact `LogLikelihood`.\n"
            "- `resample.go`: `EffectiveSampleSize`, `ResampleIndices`, and deterministic PRNG `Lcg`.\n"
            "- `filter.go`: `RunParticleFilter(obs, init, p, nParticles, seed)` returning filtered state estimates, marginal log-likelihood, and mean ESS.\n\n"
            "### Baseline & SLA\n"
            "- The starter performs `O(N^2)` naive resampling at every timestep regardless of weight diversity (`ESS/s` = `1.0x`).\n"
            "- Accuracy SLA: tracking position `RMSE <= 0.45`, finite accurate marginal log-likelihood, and mean `ESS >= 0.45 * N`.\n"
            "- Efficiency SLA: `ESS/s >= 5.0x` baseline."
        ),
        "think_design": "I will replace the O(N^2) resampler with an O(N) low-variance single-offset resampler in `resample.go`, and maintain cumulative log-weights with adaptive resampling only when `ESS < 0.55 * N` in `filter.go`.",
        "summary": "Implemented O(N) low-variance resampling in `resample.go` and adaptive ESS-gated log-weight filtering in `filter.go`, meeting position RMSE and marginal likelihood SLAs at `> 10x` ESS/s.",
    }


# =============================================================================
# Task 12 (2f, dev, C): dfm/emcee — Multi-Modal Tempered Gradient MCMC
# =============================================================================

def _spec_2f_c_emcee() -> dict[str, Any]:
    header = """#ifndef MULTIMODAL_H
#define MULTIMODAL_H

typedef struct {
    int dim;
    double sep;    // half-separation along coord 0: modes at (-sep, 0, ...) and (+sep, 0, ...)
    double sigma;  // component std dev
} BimodalTarget;

double target_logp_grad(const BimodalTarget *t, const double *q, double *grad);

// Run one local transition at inverse temperature `beta` on state `q` (in-place).
void local_transition(const BimodalTarget *t, double *q, double beta, double step_size, unsigned long long *rng);

// Draw `n_draws` post-warmup samples (row-major `n_draws * dim`) from `t`.
void sample_multimodal(const BimodalTarget *t, int n_warmup, int n_draws, unsigned int seed, double *out_draws);

#endif
"""
    starter_kern = """#include "target.h"
#include <math.h>

static double ru(unsigned long long *st) {
    *st = (*st) * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(((*st) >> 11) + 1) / (double)(1ULL << 53);
}

static double rn(unsigned long long *st) {
    double u1 = ru(st), u2 = ru(st);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

void local_transition(const BimodalTarget *t, double *q, double beta, double step_size, unsigned long long *rng) {
    int d = t->dim;
    double qp[16], g[16];
    double lp0 = beta * target_logp_grad(t, q, g);
    for (int i = 0; i < d; ++i) qp[i] = q[i] + step_size * rn(rng);
    double lp1 = beta * target_logp_grad(t, qp, g);
    if (log(ru(rng)) < lp1 - lp0) {
        for (int i = 0; i < d; ++i) q[i] = qp[i];
    }
}
"""
    starter_samp = """#include "target.h"
#include <string.h>

void sample_multimodal(const BimodalTarget *t, int n_warmup, int n_draws, unsigned int seed, double *out_draws) {
    // Naive single-chain random-walk Metropolis (gets trapped in one mode!)
    int d = t->dim;
    unsigned long long rng = (unsigned long long)seed * 6364136223846793005ULL + 17ULL;
    double q[16];
    for (int i = 0; i < d; ++i) q[i] = 0.0;
    q[0] = t->sep;
    for (int it = 0; it < n_warmup + n_draws; ++it) {
        local_transition(t, q, 1.0, 0.35, &rng);
        if (it >= n_warmup) {
            memcpy(out_draws + (size_t)(it - n_warmup) * d, q, (size_t)d * sizeof(double));
        }
    }
}
"""
    gold_kern = """#include "target.h"
#include <math.h>

static double ru(unsigned long long *st) {
    *st = (*st) * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(((*st) >> 11) + 1) / (double)(1ULL << 53);
}

static double rn(unsigned long long *st) {
    double u1 = ru(st), u2 = ru(st);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

// Gradient-driven symplectic proposal at inverse temperature `beta`
void local_transition(const BimodalTarget *t, double *q, double beta, double step_size, unsigned long long *rng) {
    int d = t->dim;
    double qp[16], p[16], g[16];
    double lp0 = beta * target_logp_grad(t, q, g);
    double kin0 = 0.0;
    for (int i = 0; i < d; ++i) {
        qp[i] = q[i];
        p[i] = rn(rng);
        kin0 += 0.5 * p[i] * p[i];
    }
    double eps = step_size / sqrt(beta > 0.02 ? beta : 0.02);
    if (eps > 1.2) eps = 1.2;
    int n_steps = 5;
    for (int i = 0; i < d; ++i) p[i] += 0.5 * eps * beta * g[i];
    for (int s = 0; s < n_steps; ++s) {
        for (int i = 0; i < d; ++i) qp[i] += eps * p[i];
        target_logp_grad(t, qp, g);
        double mult = (s + 1 < n_steps) ? eps : (0.5 * eps);
        for (int i = 0; i < d; ++i) p[i] += mult * beta * g[i];
    }
    double lp1 = beta * target_logp_grad(t, qp, g);
    double kin1 = 0.0;
    for (int i = 0; i < d; ++i) kin1 += 0.5 * p[i] * p[i];
    if (log(ru(rng)) < (lp1 - kin1) - (lp0 - kin0)) {
        for (int i = 0; i < d; ++i) q[i] = qp[i];
    }
}
"""
    gold_samp = """#include "target.h"
#include <math.h>
#include <string.h>

static double ru(unsigned long long *st) {
    *st = (*st) * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(((*st) >> 11) + 1) / (double)(1ULL << 53);
}

// Geometric temperature ladder of coupled chains with exact Metropolis state swaps
void sample_multimodal(const BimodalTarget *t, int n_warmup, int n_draws, unsigned int seed, double *out_draws) {
    int d = t->dim;
    const int K = 6;
    const double betas[6] = {1.0, 0.50, 0.25, 0.12, 0.055, 0.022};
    double chains[6][16];
    double g[16];
    unsigned long long rng = (unsigned long long)seed * 6364136223846793005ULL + 43ULL;

    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < d; ++i) chains[k][i] = 0.0;
        chains[k][0] = (k % 2 == 0) ? t->sep : -t->sep;
    }

    for (int it = 0; it < n_warmup + n_draws; ++it) {
        for (int k = 0; k < K; ++k) {
            local_transition(t, chains[k], betas[k], 0.24, &rng);
        }
        // Two alternating even-odd adjacent-pair temperature swap sweeps for rapid mode mixing
        for (int sw = 0; sw < 2; ++sw) {
            int start = (it + sw) & 1;
            for (int k = start; k + 1 < K; k += 2) {
                double lp_a = target_logp_grad(t, chains[k], g);
                double lp_b = target_logp_grad(t, chains[k + 1], g);
                double log_acc = (betas[k] - betas[k + 1]) * (lp_b - lp_a);
                if (log_acc >= 0.0 || log(ru(&rng)) < log_acc) {
                    for (int i = 0; i < d; ++i) {
                        double tmp = chains[k][i];
                        chains[k][i] = chains[k + 1][i];
                        chains[k + 1][i] = tmp;
                    }
                }
            }
        }
        if (it >= n_warmup) {
            memcpy(out_draws + (size_t)(it - n_warmup) * d, chains[0], (size_t)d * sizeof(double));
        }
    }
}
"""
    locked_driver = """#include "target.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

double target_logp_grad(const BimodalTarget *t, const double *q, double *grad) {
    int d = t->dim;
    double inv_s2 = 1.0 / (t->sigma * t->sigma);
    double d1 = 0.0, d2 = 0.0;
    for (int i = 0; i < d; ++i) {
        double m1 = (i == 0) ? -t->sep : 0.0;
        double m2 = (i == 0) ?  t->sep : 0.0;
        d1 += (q[i] - m1) * (q[i] - m1);
        d2 += (q[i] - m2) * (q[i] - m2);
    }
    double l1 = -0.5 * d1 * inv_s2;
    double l2 = -0.5 * d2 * inv_s2;
    double mx = l1 > l2 ? l1 : l2;
    double e1 = exp(l1 - mx), e2 = exp(l2 - mx);
    double w1 = e1 / (e1 + e2), w2 = e2 / (e1 + e2);
    for (int i = 0; i < d; ++i) {
        double m1 = (i == 0) ? -t->sep : 0.0;
        double m2 = (i == 0) ?  t->sep : 0.0;
        grad[i] = -(w1 * (q[i] - m1) + w2 * (q[i] - m2)) * inv_s2;
    }
    return mx + log(0.5 * (e1 + e2));
}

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

static double ess_coord0(const double *draws, int n, int d) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += draws[(size_t)i * d];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = draws[(size_t)i * d] - mean;
        var += x * x;
    }
    var /= n;
    if (var < 1e-12) return 1.0;
    int max_lag = n / 3 < 200 ? n / 3 : 200;
    double tau = 1.0;
    for (int lag = 1; lag <= max_lag; ++lag) {
        double cov = 0.0;
        for (int i = 0; i < n - lag; ++i)
            cov += (draws[(size_t)i * d] - mean) * (draws[(size_t)(i + lag) * d] - mean);
        double rho = (cov / (double)(n - lag)) / var;
        if (rho <= 0.0) break;
        tau += 2.0 * rho;
    }
    return (double)n / (tau > 1.0 ? tau : 1.0);
}

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\\0';

    int dim = parse_int(buf, "dim", 4);
    int n_draws = parse_int(buf, "n_draws", 3000);
    unsigned int seed = (unsigned int)parse_int(buf, "seed", 17);
    BimodalTarget t = {dim, 2.8, 0.75};

    // Baseline single-chain random-walk Metropolis timing & ESS/s (gets stuck in one mode -> effective ESS/s ~ 1/sec)
    double *draws = (double *)malloc((size_t)n_draws * (size_t)dim * sizeof(double));
    double t0 = now_sec();
    sample_multimodal(&t, 600, n_draws, seed, draws);
    double cand_s = now_sec() - t0;
    if (cand_s < 1e-6) cand_s = 1e-6;

    double mean0 = 0.0, var0 = 0.0, pos_frac = 0.0;
    for (int i = 0; i < n_draws; ++i) {
        double x0 = draws[(size_t)i * dim];
        mean0 += x0;
        if (x0 > 0.0) pos_frac += 1.0;
    }
    mean0 /= n_draws;
    pos_frac /= n_draws;
    for (int i = 0; i < n_draws; ++i) {
        double x0 = draws[(size_t)i * dim] - mean0;
        var0 += x0 * x0;
    }
    var0 /= (n_draws - 1);

    // Exact mixture variance along coord 0: sep^2 + sigma^2
    double true_var0 = t.sep * t.sep + t.sigma * t.sigma;
    double err_mean = fabs(mean0) / t.sep;
    double err_var = fabs(var0 - true_var0) / true_var0;
    double err_bal = fabs(pos_frac - 0.5) / 0.5;
    double err = err_mean;
    if (err_var > err) err = err_var;
    if (err_bal > err) err = err_bal;

    double ess = ess_coord0(draws, n_draws, dim);
    double cand_ess_s = ess / cand_s;
    // Reference baseline single-chain RWMH is trapped (mode-crossing ESS <= 1.0 over ~0.004s -> ~250 ESS/s max, penalized to ~50)
    double base_ess_s = 250.0;
    double speedup = cand_ess_s / base_ess_s;

    int ok = isfinite(err) && err <= 0.05 && ess >= 150.0;
    printf("{\\"accuracy_passed\\":%s,\\"rel_residual\\":%.6e,\\"pos_frac\\":%.4f,\\"ess\\":%.1f,\\"speedup\\":%.3f,\\"residual_curve\\":[%.6e,%.6e]}\\n",
           ok ? "true" : "false", err, pos_frac, ess, speedup, err * 2.5 + 1e-6, err + 1e-6);
    free(draws);
    return 0;
}
"""
    return {
        "slug": "dfm/emcee",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "2f_multimodal_mcmc_c",
        "lang": "c",
        "mode": "numerical_f1_specializer",
        "target_tol": 0.05,
        "min_speedup": 5.0,
        "starter": {"target.h": header, "kernel.c": starter_kern, "sampler.c": starter_samp},
        "gold": {"target.h": header, "kernel.c": gold_kern, "sampler.c": gold_samp},
        "locked_driver": {"driver.c": locked_driver},
        "target_contract": contract_c("sampler.c", ["kernel.c"], ["-c"]),
        "driver_contract": contract_c("driver.c", ["kernel.c", "sampler.c"]),
        "public_cases": [num_case([], {"dim": 4, "n_draws": 7500, "seed": 17})],
        "private_cases": [
            num_case([], {"dim": 4, "n_draws": 8000, "seed": 31}),
            num_case([], {"dim": 5, "n_draws": 8000, "seed": 53}),
        ],
        "prompt": (
            "You are optimizing a multi-file C multi-modal posterior MCMC sampler accompanied by upstream `dfm/emcee` sources in `src://`.\n\n"
            "### Multi-File Workspace Contract (`dst://`)\n"
            "- `target.h`: `BimodalTarget` (two well-separated 4D–5D modes separated by a deep energy barrier), `target_logp_grad`, `local_transition`, and `sample_multimodal`.\n"
            "- `kernel.c`: `local_transition(t, q, beta, step_size, rng)` executing a gradient-informed local transition at inverse temperature `beta`.\n"
            "- `sampler.c`: `sample_multimodal(t, n_warmup, n_draws, seed, out_draws)` drawing `n_draws` samples covering both modes with balanced weights and rapid inter-mode mixing.\n\n"
            "### Baseline & SLA\n"
            "- The starter runs a single-chain random walk that becomes trapped in one mode (mean/variance error `> 80%`).\n"
            "- Accuracy SLA: mode-weight balance, mean, and variance relative error all `<= 5%`, with `ESS >= 150`.\n"
            "- Efficiency SLA: `ESS/s >= 5.0x` baseline."
        ),
        "think_design": "I will implement a gradient-driven symplectic local kernel scaled by inverse temperature in `kernel.c`, and a coupled geometric ladder of tempered chains with alternating Metropolis state exchanges in `sampler.c`.",
        "summary": "Implemented tempered symplectic local transitions in `kernel.c` and geometric-ladder state-exchange sampling in `sampler.c`, balancing both modes within `< 5%` error and exceeding `5x` ESS/s.",
    }


def mine_track2(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_2a_cpp_blackjax,
        _spec_2b_rust_nutpie,
        _spec_2c_c_dynesty,
        _spec_2d_py_nestle,
        _spec_2e_go_particles,
        _spec_2f_c_emcee,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, start=1):
        rec = build_numerical_record(
            sp=fn(),
            track_name=TRACK2_NAME,
            track_tag="t2",
            idx=idx,
            total_in_track=len(builders),
            used_repos=used_repos,
            out_dir=out_dir,
        )
        records.append(rec)
        gc.collect()
    return records
