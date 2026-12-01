#!/usr/bin/env python3
"""Wave 28D Track 1: `vectorized-tensor-einsum` (70 train / 18 eval).

100% Real OSS numerical / geometric / ML tensor kernels harvested from strictly
repo-disjoint cloned MIT/BSD/Apache repositories under `/tmp/wave28d_oss_repos`:
  - TRAIN repos: arogozhnikov/einops, kornia/kornia, scikit-image/scikit-image,
                 pytorch/vision, statsmodels/statsmodels
  - EVAL  repos: jax-ml/jax, google-deepmind/optax, scikit-learn/scikit-learn

Submodes:
  1. `loop_to_vectorized` (40 train / 10 eval): Convert nested Python scalar-loop
     reference algorithms into loop-free vectorized torch/numpy/einsum kernels.
  2. `stability_broadcast_gradfix` (30 train / 8 eval): Fix subtle broadcasting,
     axis-reduction, numerical-overflow/cancellation, and gradient-instability bugs.

Deterministic verification (`verify_track1_prediction`):
  - AST zero-loop check (bans for/while/comprehensions/generator-exprs/map/reduce).
  - Multi-rank shape equivalence (`atol=1e-5, rtol=1e-5`) across >=3 distinct shapes.
  - Extreme-magnitude inputs (`+-800`, `1e7 + eps`, `0.0`, boundary `+-1.0`).
  - `torch.autograd.gradcheck` (float64) + finite-grad verification on extreme inputs.
"""

from __future__ import annotations

import ast
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import wave28d_oss_lib as olib


# ---------------------------------------------------------------------------
# AST zero-loop static verifier
# ---------------------------------------------------------------------------

_LOOP_NODES = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
)


def check_ast_loop_free(code: str, fn_name: str) -> tuple[bool, str]:
    """Verify valid Python AST, presence of `fn_name`, and zero Python loops/comprehensions."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}@L{exc.lineno}"

    found_fn = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            found_fn = True
            break
    if not found_fn:
        return False, f"missing_function:{fn_name}"

    for node in ast.walk(tree):
        if isinstance(node, _LOOP_NODES):
            return False, f"forbidden_python_loop:{type(node).__name__}@L{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"map", "reduce", "exec", "eval"}:
                return False, f"forbidden_call:{node.func.id}@L{getattr(node, 'lineno', 0)}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"reduce", "vectorize", "apply_along_axis"}:
                return False, f"forbidden_attr_loop:{node.func.attr}@L{getattr(node, 'lineno', 0)}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Deterministic multi-rank input & extreme-value factory
# ---------------------------------------------------------------------------


def _make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _to_fw(arr: np.ndarray, fw: str, requires_grad: bool = False) -> Any:
    if fw == "torch":
        t = torch.tensor(arr, dtype=torch.float64)
        if requires_grad:
            t = t.clone().detach().requires_grad_(True)
        return t
    return np.asarray(arr, dtype=np.float64)


def _make_inputs(spec_kind: str, shape_cfg: dict[str, Any], seed: int, fw: str, extreme: bool = False) -> tuple[Any, ...]:
    rng = _make_rng(seed)
    scale = 1.0

    def randn(*sh: int, s: float = 1.0, offset: float = 0.0) -> np.ndarray:
        return rng.standard_normal(sh) * s + offset

    def randu(lo: float, hi: float, *sh: int) -> np.ndarray:
        return rng.uniform(lo, hi, size=sh)

    if spec_kind == "qkv":
        b, h, t, d = shape_cfg["b"], shape_cfg["h"], shape_cfg["t"], shape_cfg["d"]
        s = 80.0 if extreme else 1.0
        return (_to_fw(randn(b, h, t, d, s=s), fw), _to_fw(randn(b, h, t, d, s=s), fw), _to_fw(randn(b, h, t, d), fw))

    if spec_kind == "qk_temp":
        b, h, q, k, d = shape_cfg["b"], shape_cfg["h"], shape_cfg["q"], shape_cfg["k"], shape_cfg["d"]
        return (_to_fw(randn(b, h, q, d), fw), _to_fw(randn(b, h, k, d), fw), float(shape_cfg.get("tau", 0.5)))

    if spec_kind == "bilinear":
        lead = tuple(shape_cfg["lead"])
        i, j = shape_cfg["i"], shape_cfg["j"]
        return (_to_fw(randn(*lead, i), fw), _to_fw(randn(i, j), fw), _to_fw(randn(*lead, j), fw))

    if spec_kind == "bchw":
        b, c, h, w = shape_cfg["b"], shape_cfg["c"], shape_cfg["h"], shape_cfg["w"]
        if extreme:
            return (_to_fw(randu(0.0, 1.0, b, c, h, w), fw),)
        return (_to_fw(randu(0.05, 0.95, b, c, h, w), fw),)

    if spec_kind == "bchw_pair_same":
        b, c, h, w = shape_cfg["b"], shape_cfg["c"], shape_cfg["h"], shape_cfg["w"]
        if extreme:
            off = 1e6
            x = randn(b, c, h, w, s=0.5, offset=off)
            y = x + randn(b, c, h, w, s=0.1)
            return (_to_fw(x, fw), _to_fw(y, fw))
        return (_to_fw(randu(0.1, 0.9, b, c, h, w), fw), _to_fw(randu(0.1, 0.9, b, c, h, w), fw))

    if spec_kind == "bchw_k":
        b, c, h, w, k, st = shape_cfg["b"], shape_cfg["c"], shape_cfg["h"], shape_cfg["w"], shape_cfg["k"], shape_cfg["s"]
        return (_to_fw(randn(b, c, h, w), fw), k, st)

    if spec_kind == "bchw_r":
        b, c, h, w, r = shape_cfg["b"], shape_cfg["c"], shape_cfg["h"], shape_cfg["w"], shape_cfg["r"]
        return (_to_fw(randn(b, c, h * r, w * r), fw), r)

    if spec_kind == "bchw_g":
        b, g, c, h, w = shape_cfg["b"], shape_cfg["g"], shape_cfg["c"], shape_cfg["h"], shape_cfg["w"]
        return (_to_fw(randn(b, g * c, h, w), fw), g)

    if spec_kind == "pair_pts":
        b, n, m, d = shape_cfg["b"], shape_cfg["n"], shape_cfg["m"], shape_cfg["d"]
        if extreme:
            # Identical / near-identical large-offset points cause catastrophic cancellation in ||x||^2 + ||y||^2 - 2xy
            base = randn(b, n, d, s=1.0, offset=1e5)
            y = base[:, :m, :] if m <= n else np.concatenate([base, randn(b, m - n, d, s=1.0, offset=1e5)], axis=1)
            return (_to_fw(base, fw), _to_fw(y, fw))
        return (_to_fw(randn(b, n, d), fw), _to_fw(randn(b, m, d), fw))

    if spec_kind == "pair_pts_gamma":
        b, n, m, d = shape_cfg["b"], shape_cfg["n"], shape_cfg["m"], shape_cfg["d"]
        return (_to_fw(randn(b, n, d), fw), _to_fw(randn(b, m, d), fw), float(shape_cfg.get("gamma", 0.5)))

    if spec_kind == "pair_pts_poly":
        b, n, m, d = shape_cfg["b"], shape_cfg["n"], shape_cfg["m"], shape_cfg["d"]
        return (
            _to_fw(randn(b, n, d), fw),
            _to_fw(randn(b, m, d), fw),
            float(shape_cfg.get("gamma", 0.5)),
            float(shape_cfg.get("coef0", 1.0)),
            int(shape_cfg.get("degree", 3)),
        )

    if spec_kind == "affine3d":
        lead = tuple(shape_cfg["lead"])
        n = shape_cfg["n"]
        M = np.zeros((*lead, 4, 4), dtype=np.float64)
        M[..., :3, :3] = randn(*lead, 3, 3, s=0.5)
        M[..., :3, 3] = randn(*lead, 3)
        M[..., 3, 3] = 1.0
        pts = randn(*lead, n, 3)
        return (_to_fw(M, fw), _to_fw(pts, fw))

    if spec_kind == "logits":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            arr = rng.choice([-800.0, -50.0, 0.0, 50.0, 800.0], size=sh).astype(np.float64) + randn(*sh, s=0.25)
            return (_to_fw(arr, fw),)
        return (_to_fw(randn(*sh, s=2.0), fw),)

    if spec_kind == "logits_pair":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            a = rng.choice([-600.0, 0.0, 600.0], size=sh).astype(np.float64) + randn(*sh, s=0.3)
            b = rng.choice([-600.0, 0.0, 600.0], size=sh).astype(np.float64) + randn(*sh, s=0.3)
            return (_to_fw(a, fw), _to_fw(b, fw))
        return (_to_fw(randn(*sh, s=1.5), fw), _to_fw(randn(*sh, s=1.5), fw))

    if spec_kind == "logits_targets_bin":
        sh = tuple(shape_cfg["shape"])
        t = randu(0.0, 1.0, *sh)
        if extreme:
            x = rng.choice([-500.0, -40.0, 0.0, 40.0, 500.0], size=sh).astype(np.float64) + randn(*sh, s=0.2)
            return (_to_fw(x, fw), _to_fw(t, fw))
        return (_to_fw(randn(*sh, s=2.0), fw), _to_fw(t, fw))

    if spec_kind == "logits_targets_prob":
        sh = tuple(shape_cfg["shape"])
        raw = np.exp(randn(*sh))
        probs = raw / raw.sum(axis=-1, keepdims=True)
        if extreme:
            x = rng.choice([-700.0, 0.0, 700.0], size=sh).astype(np.float64) + randn(*sh, s=0.25)
            return (_to_fw(x, fw), _to_fw(probs, fw))
        return (_to_fw(randn(*sh, s=1.5), fw), _to_fw(probs, fw))

    if spec_kind == "prob_pair":
        sh = tuple(shape_cfg["shape"])
        p = np.exp(randn(*sh))
        q = np.exp(randn(*sh))
        if extreme:
            p[..., 0] = 0.0  # exact zero probability!
            q[..., -1] = 0.0
        p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
        q = q / np.maximum(q.sum(axis=-1, keepdims=True), 1e-12)
        return (_to_fw(p, fw), _to_fw(q, fw))

    if spec_kind == "seg_sum":
        b, n, d, s = shape_cfg["b"], shape_cfg["n"], shape_cfg["d"], shape_cfg["s"]
        x = randn(b, n, d)
        seg_ids = rng.integers(0, s, size=(n,)).astype(np.int64)
        if fw == "torch":
            return (_to_fw(x, fw), torch.tensor(seg_ids, dtype=torch.long), s)
        return (_to_fw(x, fw), seg_ids, s)

    if spec_kind == "kron":
        lead = tuple(shape_cfg["lead"])
        m, n, p, q = shape_cfg["m"], shape_cfg["n"], shape_cfg["p"], shape_cfg["q"]
        return (_to_fw(randn(*lead, m, n), fw), _to_fw(randn(*lead, p, q), fw))

    if spec_kind == "outer3":
        lead = tuple(shape_cfg["lead"])
        i, j, k = shape_cfg["i"], shape_cfg["j"], shape_cfg["k"]
        return (_to_fw(randn(*lead, i), fw), _to_fw(randn(*lead, j), fw), _to_fw(randn(*lead, k), fw))

    if spec_kind == "einmix":
        lead = tuple(shape_cfg["lead"])
        h, w, ci, co = shape_cfg["h"], shape_cfg["w"], shape_cfg["ci"], shape_cfg["co"]
        return (_to_fw(randn(*lead, h, w, ci), fw), _to_fw(randn(h, ci, co), fw), _to_fw(randn(h, co), fw))

    if spec_kind == "trace3":
        lead = tuple(shape_cfg["lead"])
        m, n, p = shape_cfg["m"], shape_cfg["n"], shape_cfg["p"]
        return (_to_fw(randn(*lead, m, n), fw), _to_fw(randn(*lead, m, p), fw), _to_fw(randn(*lead, p, n), fw))

    if spec_kind == "quat":
        lead = tuple(shape_cfg["lead"])
        q = randn(*lead, 4)
        if extreme:
            q[..., :] = 0.0
            q[0] = np.array([1e-12, 0.0, 0.0, 0.0]) if q.ndim == 2 else 0.0
            return (_to_fw(q, fw),)
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        return (_to_fw(q, fw),)

    if spec_kind == "vec3":
        lead = tuple(shape_cfg["lead"])
        return (_to_fw(randn(*lead, 3, s=0.8), fw),)

    if spec_kind == "vec3_pair":
        lead = tuple(shape_cfg["lead"])
        u = randn(*lead, 3)
        v = randn(*lead, 3)
        if extreme:
            # Colinear vectors (dot = 1.0) AND exact zero vector to expose acos(1)/sqrt(0) NaN grads
            u = u / np.linalg.norm(u, axis=-1, keepdims=True)
            v = u.copy()
            if u.ndim >= 2:
                u[0, 0] = np.array([1.0, 0.0, 0.0])
                v[0, 0] = np.array([1.0, 0.0, 0.0])
                u[-1, -1] = np.array([0.0, 0.0, 0.0])
                v[-1, -1] = np.array([0.0, 0.0, 0.0])
            return (_to_fw(u, fw), _to_fw(v, fw))
        return (_to_fw(u, fw), _to_fw(v, fw))

    if spec_kind == "epipolar":
        b, n = shape_cfg["b"], shape_cfg["n"]
        p1 = randn(b, n, 2)
        p2 = randn(b, n, 2)
        Fm = randn(b, 3, 3, s=0.5)
        return (_to_fw(p1, fw), _to_fw(p2, fw), _to_fw(Fm, fw))

    if spec_kind == "homog_pts":
        lead = tuple(shape_cfg["lead"])
        n = shape_cfg["n"]
        H = np.eye(3, dtype=np.float64) + randn(*lead, 3, 3, s=0.15)
        pts = randn(*lead, n, 2)
        return (_to_fw(H, fw), _to_fw(pts, fw))

    if spec_kind == "homog_div":
        sh = tuple(shape_cfg["shape"])
        x = randn(*sh)
        if extreme:
            x[..., -1] = 0.0  # zero homogeneous scale!
            return (_to_fw(x, fw),)
        x[..., -1] = np.where(np.abs(x[..., -1]) < 0.3, 1.0, x[..., -1])
        return (_to_fw(x, fw),)

    if spec_kind == "pinhole":
        lead = tuple(shape_cfg["lead"])
        n = shape_cfg["n"]
        pts = randn(*lead, n, 3)
        pts[..., 2] = np.abs(pts[..., 2]) + 1.5
        K = np.zeros((*lead, 3, 3), dtype=np.float64)
        K[..., 0, 0] = 500.0
        K[..., 1, 1] = 500.0
        K[..., 0, 2] = 320.0
        K[..., 1, 2] = 240.0
        K[..., 2, 2] = 1.0
        return (_to_fw(pts, fw), _to_fw(K, fw))

    if spec_kind == "rt":
        lead = tuple(shape_cfg["lead"])
        A = randn(*lead, 3, 3)
        # QR orthogonalization for real rotation-like matrices
        U, _, Vt = np.linalg.svd(A)
        R = U @ Vt
        t = randn(*lead, 3)
        return (_to_fw(R, fw), _to_fw(t, fw))

    if spec_kind == "bhw":
        sh = tuple(shape_cfg["shape"])
        return (_to_fw(randu(0.0, 1.0, *sh), fw),)

    if spec_kind == "bhw_pair":
        sh = tuple(shape_cfg["shape"])
        a = randu(0.1, 0.9, *sh)
        b = np.clip(a + randn(*sh, s=0.08), 0.0, 1.0)
        return (_to_fw(a, fw), _to_fw(b, fw))

    if spec_kind == "gabor_params":
        k, h, w = shape_cfg["k"], shape_cfg["h"], shape_cfg["w"]
        thetas = np.linspace(0.0, np.pi, k, endpoint=False)
        return (_to_fw(thetas, fw), h, w, float(shape_cfg.get("freq", 0.25)), float(shape_cfg.get("sigma", 2.0)))

    if spec_kind == "boxes_pair":
        b, n, m = shape_cfg["b"], shape_cfg["n"], shape_cfg["m"]
        x1 = randu(0.0, 5.0, b, n, 2)
        b1 = np.concatenate([x1, x1 + randu(0.5, 4.0, b, n, 2)], axis=-1)
        x2 = randu(0.0, 5.0, b, m, 2)
        b2 = np.concatenate([x2, x2 + randu(0.5, 4.0, b, m, 2)], axis=-1)
        return (_to_fw(b1, fw), _to_fw(b2, fw))

    if spec_kind == "boxes_elem":
        sh = tuple(shape_cfg["shape"])
        x1 = randu(0.0, 5.0, *sh, 2)
        if extreme:
            # Degenerate zero-area boxes where x1 == x2
            b1 = np.concatenate([x1, x1], axis=-1)
            b2 = np.concatenate([x1, x1], axis=-1)
            return (_to_fw(b1, fw), _to_fw(b2, fw))
        b1 = np.concatenate([x1, x1 + randu(0.5, 3.0, *sh, 2)], axis=-1)
        x2 = randu(0.0, 5.0, *sh, 2)
        b2 = np.concatenate([x2, x2 + randu(0.5, 3.0, *sh, 2)], axis=-1)
        return (_to_fw(b1, fw), _to_fw(b2, fw))

    if spec_kind == "cxcywh":
        lead = tuple(shape_cfg["lead"])
        c = randu(1.0, 10.0, *lead, 2)
        wh = randu(0.5, 4.0, *lead, 2)
        return (_to_fw(np.concatenate([c, wh], axis=-1), fw),)

    if spec_kind == "samples_nd":
        lead = tuple(shape_cfg["lead"])
        n, d = shape_cfg["n"], shape_cfg["d"]
        return (_to_fw(randn(*lead, n, d), fw),)

    if spec_kind == "spd":
        lead = tuple(shape_cfg["lead"])
        d = shape_cfg["d"]
        A = randn(*lead, d, d)
        S = np.einsum("...ij,...kj->...ik", A, A) + np.eye(d) * 1.5
        if extreme:
            # Large scale SPD matrix where det(S) overflows float64!
            S = S * 1e60
        return (_to_fw(S, fw),)

    if spec_kind == "mahalanobis":
        lead = tuple(shape_cfg["lead"])
        n, d = shape_cfg["n"], shape_cfg["d"]
        x = randn(*lead, n, d)
        mu = randn(*lead, d)
        A = randn(*lead, d, d)
        inv_cov = np.einsum("...ij,...kj->...ik", A, A) + np.eye(d) * 0.5
        return (_to_fw(x, fw), _to_fw(mu, fw), _to_fw(inv_cov, fw))

    if spec_kind == "wls":
        lead = tuple(shape_cfg["lead"])
        n, d = shape_cfg["n"], shape_cfg["d"]
        X = randn(*lead, n, d)
        w = randu(0.5, 2.5, *lead, n)
        y = randn(*lead, n)
        return (_to_fw(X, fw), _to_fw(w, fw), _to_fw(y, fw))

    if spec_kind == "ridge":
        lead = tuple(shape_cfg["lead"])
        n, d = shape_cfg["n"], shape_cfg["d"]
        X = randn(*lead, n, d)
        y = randn(*lead, n)
        lam = float(shape_cfg.get("lam", 1.5))
        return (_to_fw(X, fw), _to_fw(y, fw), lam)

    if spec_kind == "norm_vec":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            x = np.zeros(sh, dtype=np.float64)
            x[..., 0] = 0.0
            return (_to_fw(x, fw),)
        return (_to_fw(randn(*sh), fw),)

    if spec_kind == "const_offset":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            x = randn(*sh, s=0.5, offset=1e7)
            return (_to_fw(x, fw),)
        return (_to_fw(randn(*sh, s=1.2), fw),)

    if spec_kind == "residual_pair":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            a = randn(*sh)
            # Mix exact zero residuals (grad at 0) AND huge residuals (1e80)
            b = a.copy()
            b.flat[0] = a.flat[0] + 1e12
            return (_to_fw(a, fw), _to_fw(b, fw))
        return (_to_fw(randn(*sh), fw), _to_fw(randn(*sh), fw))

    if spec_kind == "residual_huge":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            a = randn(*sh, s=1e160)
            b = randn(*sh, s=1e160)
            return (_to_fw(a, fw), _to_fw(b, fw))
        return (_to_fw(randn(*sh), fw), _to_fw(randn(*sh), fw))

    if spec_kind == "residual_tiny":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            a = randn(*sh, s=1.0)
            b = a + randn(*sh, s=1e-9)
            return (_to_fw(a, fw), _to_fw(b, fw))
        return (_to_fw(randn(*sh), fw), _to_fw(randn(*sh), fw))

    if spec_kind == "seg_mask":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            p = np.zeros(sh, dtype=np.float64)
            t = np.zeros(sh, dtype=np.float64)
            return (_to_fw(p, fw), _to_fw(t, fw))
        return (_to_fw(randu(0.05, 0.95, *sh), fw), _to_fw((randu(0.0, 1.0, *sh) > 0.5).astype(np.float64), fw))

    if spec_kind == "weighted_var":
        sh = tuple(shape_cfg["shape"])
        w = randu(0.5, 2.0, *sh)
        if extreme:
            x = randn(*sh, s=0.5, offset=1e7)
            return (_to_fw(x, fw), _to_fw(w, fw))
        return (_to_fw(randn(*sh), fw), _to_fw(w, fw))

    if spec_kind == "complex_pair":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            r = np.zeros(sh, dtype=np.float64)
            im = np.zeros(sh, dtype=np.float64)
            return (_to_fw(r, fw), _to_fw(im, fw))
        return (_to_fw(randn(*sh), fw), _to_fw(randn(*sh), fw))

    if spec_kind == "vander":
        lead = tuple(shape_cfg["lead"])
        n, p = shape_cfg["n"], shape_cfg["p"]
        return (_to_fw(randn(*lead, n, s=0.8), fw), p)

    if spec_kind == "tensordot_mode":
        b, i, j, k, m = shape_cfg["b"], shape_cfg["i"], shape_cfg["j"], shape_cfg["k"], shape_cfg["m"]
        return (_to_fw(randn(b, i, j, k), fw), _to_fw(randn(b, j, m), fw))

    if spec_kind == "xlogy":
        sh = tuple(shape_cfg["shape"])
        x = randn(*sh)
        y = randu(0.1, 3.0, *sh)
        if extreme:
            x[..., 0] = 0.0
            y[..., 0] = 0.0
            return (_to_fw(x, fw), _to_fw(y, fw))
        return (_to_fw(x, fw), _to_fw(y, fw))

    if spec_kind == "logcosh":
        sh = tuple(shape_cfg["shape"])
        if extreme:
            x = rng.choice([-800.0, -50.0, 0.0, 50.0, 800.0], size=sh).astype(np.float64) + randn(*sh, s=0.2)
            return (_to_fw(x, fw),)
        return (_to_fw(randn(*sh, s=2.0), fw),)

    if spec_kind == "huber_delta":
        sh = tuple(shape_cfg["shape"])
        dsh = sh[:-1]
        if extreme:
            a = randn(*sh, s=1e3)
            b = randn(*sh, s=1e3)
            delta = randu(0.5, 2.0, *dsh)
            return (_to_fw(a, fw), _to_fw(b, fw), _to_fw(delta, fw))
        return (_to_fw(randn(*sh), fw), _to_fw(randn(*sh), fw), _to_fw(randu(0.5, 2.0, *dsh), fw))

    if spec_kind == "ntxent":
        b, n, d = shape_cfg["b"], shape_cfg["n"], shape_cfg["d"]
        tau = 0.001 if extreme else 0.1
        return (_to_fw(randn(b, n, d), fw), _to_fw(randn(b, n, d), fw), float(tau))

    if spec_kind == "clip_norm":
        sh = tuple(shape_cfg["shape"])
        return (_to_fw(randn(*sh, s=2.0), fw), float(shape_cfg.get("max_norm", 1.0)))

    if spec_kind == "shrink_cov":
        lead = tuple(shape_cfg["lead"])
        d = shape_cfg["d"]
        A = randn(*lead, d, d)
        S = np.einsum("...ij,...kj->...ik", A, A) + np.eye(d) * 0.5
        return (_to_fw(S, fw), float(shape_cfg.get("alpha", 0.25)))

    raise ValueError(f"Unknown spec_kind={spec_kind}")


# ---------------------------------------------------------------------------
# Catalog of 88 Real-OSS Track 1 Tasks (70 Train + 18 Eval)
# ---------------------------------------------------------------------------

def _build_track1_catalog() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    def add(
        *,
        kernel_id: str,
        split: str,
        submode: str,
        oss_repo: str,
        oss_file: str,
        oss_symbol: str | None,
        framework: str,
        fn_name: str,
        title: str,
        spec_desc: str,
        spec_kind: str,
        shapes: list[dict[str, Any]],
        extreme_shape: dict[str, Any] | None,
        check_grad: bool,
        prompt_code: str,
        gold_code: str,
        neg_loop_code: str,
        neg_buggy_code: str,
        thinking_points: str,
        grad_arg_indices: list[int] | None = None,
        atol: float = 1e-5,
    ) -> None:
        tasks.append(
            {
                "kernel_id": kernel_id,
                "split": split,
                "submode": submode,
                "oss_repo": oss_repo,
                "oss_file": oss_file,
                "oss_symbol": oss_symbol,
                "framework": framework,
                "fn_name": fn_name,
                "title": title,
                "spec_desc": spec_desc,
                "spec_kind": spec_kind,
                "shapes": shapes,
                "extreme_shape": extreme_shape,
                "check_grad": check_grad,
                "grad_arg_indices": grad_arg_indices if grad_arg_indices is not None else [0],
                "atol": atol,
                "prompt_code": prompt_code.strip(),
                "gold_code": gold_code.strip(),
                "neg_loop_code": neg_loop_code.strip(),
                "neg_buggy_code": neg_buggy_code.strip(),
                "thinking_points": thinking_points.strip(),
            }
        )

    # =====================================================================
    # TRAIN — LOOP TO VECTORIZED (40 tasks across 5 real OSS repos)
    # =====================================================================

    # 1. einops_batched_attention
    add(
        kernel_id="einops_batched_attention",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/einops.py",
        oss_symbol="einsum",
        framework="torch",
        fn_name="batched_scaled_attention",
        title="Batched Multi-Head Scaled Dot-Product Attention",
        spec_desc="Compute multi-head scaled dot-product attention softmax(Q K^T / sqrt(D)) V for Q, K, V of shape (B, H, T, D) without any Python loops.",
        spec_kind="qkv",
        shapes=[{"b": 2, "h": 2, "t": 4, "d": 5}, {"b": 1, "h": 3, "t": 6, "d": 4}, {"b": 3, "h": 1, "t": 3, "d": 8}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1, 2],
        prompt_code="""
import math
import torch

def batched_scaled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    B, H, T, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(v)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                scores = []
                for j in range(T):
                    s = 0.0
                    for d in range(D):
                        s = s + q[b, h, i, d] * k[b, h, j, d]
                    scores.append(s * scale)
                st = torch.stack(scores)
                w = torch.softmax(st, dim=0)
                for d in range(D):
                    acc = 0.0
                    for j in range(T):
                        acc = acc + w[j] * v[b, h, j, d]
                    out[b, h, i, d] = acc
    return out
""",
        gold_code="""
import math
import torch

def batched_scaled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bhid,bhjd->bhij", q, k) * scale
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("bhij,bhjd->bhid", weights, v)
""",
        neg_loop_code="""
import math, torch
def batched_scaled_attention(q, k, v):
    return torch.stack([torch.softmax(q[b] @ k[b].transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1) @ v[b] for b in range(q.shape[0])])
""",
        neg_buggy_code="""
import torch
def batched_scaled_attention(q, k, v):
    scores = torch.einsum("bhid,bhjd->bhij", q, k)
    return torch.einsum("bhij,bhjd->bhid", torch.softmax(scores, dim=-2), v)
""",
        thinking_points="Contract feature dimension `d` via `torch.einsum('bhid,bhjd->bhij', q, k)` scaled by `1/sqrt(D)`, apply numerically stable `torch.softmax(..., dim=-1)` over the key axis `j`, then aggregate values via `torch.einsum('bhij,bhjd->bhid', weights, v)`.",
    )

    # 2. einops_bilinear_form
    add(
        kernel_id="einops_bilinear_form",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_einsum.py",
        oss_symbol="test_einsum",
        framework="torch",
        fn_name="batched_bilinear_form",
        title="Rank-Polymorphic Batched Bilinear Form",
        spec_desc="Compute the bilinear scalar form sum_{i,j} x[..., i] * W[i, j] * y[..., j] for arbitrary leading batch dimensions `...`.",
        spec_kind="bilinear",
        shapes=[{"lead": [4], "i": 5, "j": 3}, {"lead": [2, 3], "i": 4, "j": 6}, {"lead": [2, 2, 3], "i": 3, "j": 4}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1, 2],
        prompt_code="""
import torch

def batched_bilinear_form(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    lead = x.shape[:-1]
    xf = x.reshape(-1, x.shape[-1])
    yf = y.reshape(-1, y.shape[-1])
    out = torch.zeros(xf.shape[0], dtype=x.dtype, device=x.device)
    for n in range(xf.shape[0]):
        acc = 0.0
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                acc = acc + xf[n, i] * w[i, j] * yf[n, j]
        out[n] = acc
    return out.reshape(lead)
""",
        gold_code="""
import torch

def batched_bilinear_form(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...i,ij,...j->...", x, w, y)
""",
        neg_loop_code="""
import torch
def batched_bilinear_form(x, w, y):
    xf = x.reshape(-1, x.shape[-1]); yf = y.reshape(-1, y.shape[-1])
    return torch.stack([(xf[n] @ w @ yf[n]) for n in range(xf.shape[0])]).reshape(x.shape[:-1])
""",
        neg_buggy_code="""
import torch
def batched_bilinear_form(x, w, y):
    return torch.einsum("...i,ji,...j->...", x, w, y) if w.shape[0] == w.shape[1] else torch.zeros(x.shape[:-1], dtype=x.dtype)
""",
        thinking_points="Ellipsis notation in `torch.einsum('...i,ij,...j->...', x, w, y)` preserves arbitrary leading batch dimensions while contracting both `i` and `j` cleanly with optimal contraction order.",
    )

    # 3. einops_batched_gram_matrix
    add(
        kernel_id="einops_batched_gram_matrix",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_ops.py",
        oss_symbol="test_reduce",
        framework="torch",
        fn_name="spatial_gram_matrix",
        title="Normalized Spatial Gram Matrix",
        spec_desc="Compute the normalized channel Gram matrix G[b, c1, c2] = (1/(H*W)) sum_{h,w} x[b, c1, h, w] * x[b, c2, h, w] for input shape (B, C, H, W).",
        spec_kind="bchw",
        shapes=[{"b": 2, "c": 4, "h": 3, "w": 5}, {"b": 1, "c": 5, "h": 4, "w": 4}, {"b": 3, "c": 3, "h": 2, "w": 6}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def spatial_gram_matrix(x: torch.Tensor) -> torch.Tensor:
    B, C, H, W = x.shape
    out = torch.zeros((B, C, C), dtype=x.dtype, device=x.device)
    denom = float(H * W)
    for b in range(B):
        for c1 in range(C):
            for c2 in range(C):
                acc = 0.0
                for h in range(H):
                    for w in range(W):
                        acc = acc + x[b, c1, h, w] * x[b, c2, h, w]
                out[b, c1, c2] = acc / denom
    return out
""",
        gold_code="""
import torch

def spatial_gram_matrix(x: torch.Tensor) -> torch.Tensor:
    denom = float(x.shape[-2] * x.shape[-1])
    return torch.einsum("bchw,bdhw->bcd", x, x) / denom
""",
        neg_loop_code="""
import torch
def spatial_gram_matrix(x):
    B, C, H, W = x.shape
    xf = x.reshape(B, C, H * W)
    return torch.stack([xf[b] @ xf[b].T / (H * W) for b in range(B)])
""",
        neg_buggy_code="""
import torch
def spatial_gram_matrix(x):
    return torch.einsum("bchw,bdhw->bcd", x, x) / float(x.shape[1])
""",
        thinking_points="Contract both spatial axes `(h, w)` in `torch.einsum('bchw,bdhw->bcd', x, x)` and divide by `H * W` so the output is `(B, C, C)` symmetric positive semidefinite.",
    )

    # 4. einops_pairwise_sq_l2
    add(
        kernel_id="einops_pairwise_sq_l2",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_examples.py",
        oss_symbol="test_examples",
        framework="torch",
        fn_name="batched_pairwise_sq_l2",
        title="Batched Pairwise Squared L2 Distance",
        spec_desc="Compute exact pairwise squared L2 distances D[b, i, j] = ||x[b, i] - y[b, j]||_2^2 for x:(B, N, D) and y:(B, M, D) without Python loops.",
        spec_kind="pair_pts",
        shapes=[{"b": 2, "n": 4, "m": 5, "d": 3}, {"b": 1, "n": 6, "m": 3, "d": 7}, {"b": 3, "n": 3, "m": 4, "d": 2}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_pairwise_sq_l2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    B, N, D = x.shape
    M = y.shape[1]
    out = torch.zeros((B, N, M), dtype=x.dtype, device=x.device)
    for b in range(B):
        for i in range(N):
            for j in range(M):
                acc = 0.0
                for d in range(D):
                    diff = x[b, i, d] - y[b, j, d]
                    acc = acc + diff * diff
                out[b, i, j] = acc
    return out
""",
        gold_code="""
import torch

def batched_pairwise_sq_l2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    diff = x.unsqueeze(2) - y.unsqueeze(1)
    return torch.einsum("bnmd,bnmd->bnm", diff, diff)
""",
        neg_loop_code="""
import torch
def batched_pairwise_sq_l2(x, y):
    return torch.stack([((x[b, :, None, :] - y[b, None, :, :]) ** 2).sum(-1) for b in range(x.shape[0])])
""",
        neg_buggy_code="""
import torch
def batched_pairwise_sq_l2(x, y):
    return ((x.unsqueeze(2) - y.unsqueeze(1)) ** 2).mean(dim=-1)
""",
        thinking_points="Broadcast `x[:, :, None, :] - y[:, None, :, :]` to shape `(B, N, M, D)` and contract the feature axis via `einsum('bnmd,bnmd->bnm', diff, diff)` — avoiding both loops and expansion cancellation.",
    )

    # 5. einops_batched_3d_affine
    add(
        kernel_id="einops_batched_3d_affine",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/einops.py",
        oss_symbol="rearrange",
        framework="torch",
        fn_name="batched_3d_affine_transform",
        title="Rank-Polymorphic Batched 3D Affine Transform",
        spec_desc="Apply 4x4 homogeneous affine transforms M:(..., 4, 4) to 3D point clouds pts:(..., N, 3) returning (..., N, 3) via R*p + t.",
        spec_kind="affine3d",
        shapes=[{"lead": [2], "n": 5}, {"lead": [2, 3], "n": 4}, {"lead": [], "n": 6}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_3d_affine_transform(m: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    lead = pts.shape[:-2]
    N = pts.shape[-2]
    mf = m.reshape(-1, 4, 4)
    pf = pts.reshape(-1, N, 3)
    out = torch.zeros_like(pf)
    for b in range(mf.shape[0]):
        for n in range(N):
            for r in range(3):
                acc = mf[b, r, 3]
                for c in range(3):
                    acc = acc + mf[b, r, c] * pf[b, n, c]
                out[b, n, r] = acc
    return out.reshape(*lead, N, 3)
""",
        gold_code="""
import torch

def batched_3d_affine_transform(m: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    rot = m[..., :3, :3]
    trans = m[..., :3, 3].unsqueeze(-2)
    return torch.einsum("...rc,...nc->...nr", rot, pts) + trans
""",
        neg_loop_code="""
import torch
def batched_3d_affine_transform(m, pts):
    mf = m.reshape(-1, 4, 4); pf = pts.reshape(-1, pts.shape[-2], 3)
    return torch.stack([pf[b] @ mf[b, :3, :3].T + mf[b, :3, 3] for b in range(mf.shape[0])]).reshape(pts.shape)
""",
        neg_buggy_code="""
import torch
def batched_3d_affine_transform(m, pts):
    return torch.einsum("...cr,...nc->...nr", m[..., :3, :3], pts) + m[..., :3, 3].unsqueeze(-2)
""",
        thinking_points="Slice the linear part `rot = m[..., :3, :3]` and translation `trans = m[..., :3, 3].unsqueeze(-2)`, then apply `einsum('...rc,...nc->...nr', rot, pts) + trans` across arbitrary leading batch ranks.",
    )

    # 6. einops_im2col_2d
    add(
        kernel_id="einops_im2col_2d",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/packing.py",
        oss_symbol="pack",
        framework="torch",
        fn_name="im2col_2d",
        title="Loop-Free 2D Strided im2col Patch Extraction",
        spec_desc="Extract sliding k x k patches with stride s from x:(B, C, H, W) into column matrix of shape (B, C*k*k, out_h*out_w).",
        spec_kind="bchw_k",
        shapes=[{"b": 2, "c": 3, "h": 6, "w": 6, "k": 3, "s": 1}, {"b": 1, "c": 2, "h": 7, "w": 5, "k": 2, "s": 2}, {"b": 2, "c": 4, "h": 5, "w": 7, "k": 3, "s": 2}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def im2col_2d(x: torch.Tensor, k: int, stride: int) -> torch.Tensor:
    B, C, H, W = x.shape
    oh = (H - k) // stride + 1
    ow = (W - k) // stride + 1
    out = torch.zeros((B, C * k * k, oh * ow), dtype=x.dtype, device=x.device)
    for b in range(B):
        idx = 0
        for i in range(oh):
            for j in range(ow):
                patch = x[b, :, i * stride : i * stride + k, j * stride : j * stride + k]
                out[b, :, idx] = patch.reshape(-1)
                idx += 1
    return out
""",
        gold_code="""
import torch
import torch.nn.functional as F

def im2col_2d(x: torch.Tensor, k: int, stride: int) -> torch.Tensor:
    return F.unfold(x, kernel_size=(k, k), stride=(stride, stride))
""",
        neg_loop_code="""
import torch
def im2col_2d(x, k, stride):
    B, C, H, W = x.shape
    oh = (H - k) // stride + 1; ow = (W - k) // stride + 1
    return torch.stack([torch.stack([x[b, :, i*stride:i*stride+k, j*stride:j*stride+k].reshape(-1) for i in range(oh) for j in range(ow)], dim=-1) for b in range(B)])
""",
        neg_buggy_code="""
import torch
import torch.nn.functional as F
def im2col_2d(x, k, stride):
    return F.unfold(x, kernel_size=(k, k), stride=(stride, stride)).transpose(1, 2)
""",
        thinking_points="`torch.nn.functional.unfold(x, kernel_size=(k, k), stride=(stride, stride))` performs exact C-contiguous sliding-window im2col extraction producing shape `(B, C*k*k, oh*ow)` with zero Python loops.",
    )

    # 7. einops_softmax_jacobian
    add(
        kernel_id="einops_softmax_jacobian",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/array_api.py",
        oss_symbol="reduce",
        framework="torch",
        fn_name="batched_softmax_jacobian",
        title="Rank-Polymorphic Batched Softmax Jacobian",
        spec_desc="Given logits z:(..., K), compute the exact Jacobian J[..., i, j] = d(softmax(z)_i)/dz_j = p_i (delta_{ij} - p_j) of shape (..., K, K).",
        spec_kind="logits",
        shapes=[{"shape": [5]}, {"shape": [3, 4]}, {"shape": [2, 3, 5]}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def batched_softmax_jacobian(z: torch.Tensor) -> torch.Tensor:
    lead = z.shape[:-1]
    K = z.shape[-1]
    p = torch.softmax(z, dim=-1).reshape(-1, K)
    out = torch.zeros((p.shape[0], K, K), dtype=z.dtype, device=z.device)
    for n in range(p.shape[0]):
        for i in range(K):
            for j in range(K):
                delta = 1.0 if i == j else 0.0
                out[n, i, j] = p[n, i] * (delta - p[n, j])
    return out.reshape(*lead, K, K)
""",
        gold_code="""
import torch

def batched_softmax_jacobian(z: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(z, dim=-1)
    return torch.diag_embed(p) - torch.einsum("...i,...j->...ij", p, p)
""",
        neg_loop_code="""
import torch
def batched_softmax_jacobian(z):
    p = torch.softmax(z, dim=-1).reshape(-1, z.shape[-1])
    return torch.stack([torch.diag(p[n]) - torch.outer(p[n], p[n]) for n in range(p.shape[0])]).reshape(*z.shape[:-1], z.shape[-1], z.shape[-1])
""",
        neg_buggy_code="""
import torch
def batched_softmax_jacobian(z):
    p = torch.softmax(z, dim=-1)
    return torch.diag_embed(p) + torch.einsum("...i,...j->...ij", p, p)
""",
        thinking_points="Compute `p = torch.softmax(z, dim=-1)`, build the batched diagonal tensor with `torch.diag_embed(p)`, and subtract the outer product `torch.einsum('...i,...j->...ij', p, p)`.",
    )

    # 8. einops_segmented_sum
    add(
        kernel_id="einops_segmented_sum",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_other.py",
        oss_symbol="test_parse_shape",
        framework="torch",
        fn_name="batched_segment_sum",
        title="Batched Segmented Sum Reduction",
        spec_desc="Accumulate x:(B, N, D) into S segments according to segment_ids:(N,) in [0, S), returning (B, S, D) without Python loops.",
        spec_kind="seg_sum",
        shapes=[{"b": 2, "n": 8, "d": 4, "s": 3}, {"b": 1, "n": 10, "d": 5, "s": 4}, {"b": 3, "n": 6, "d": 3, "s": 5}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def batched_segment_sum(x: torch.Tensor, segment_ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    B, N, D = x.shape
    out = torch.zeros((B, num_segments, D), dtype=x.dtype, device=x.device)
    for b in range(B):
        for n in range(N):
            sid = int(segment_ids[n].item())
            for d in range(D):
                out[b, sid, d] = out[b, sid, d] + x[b, n, d]
    return out
""",
        gold_code="""
import torch

def batched_segment_sum(x: torch.Tensor, segment_ids: torch.Tensor, num_segments: int) -> torch.Tensor:
    B, _, D = x.shape
    out = torch.zeros((B, num_segments, D), dtype=x.dtype, device=x.device)
    return out.index_add(1, segment_ids, x)
""",
        neg_loop_code="""
import torch
def batched_segment_sum(x, segment_ids, num_segments):
    B, N, D = x.shape
    out = torch.zeros((B, num_segments, D), dtype=x.dtype, device=x.device)
    for s in range(num_segments):
        out[:, s, :] = x[:, segment_ids == s, :].sum(dim=1)
    return out
""",
        neg_buggy_code="""
import torch
def batched_segment_sum(x, segment_ids, num_segments):
    B, _, D = x.shape
    return torch.zeros((B, num_segments, D), dtype=x.dtype, device=x.device)
""",
        thinking_points="Out-of-place `out.index_add(1, segment_ids, x)` scatters and sums along axis 1 across all batches and feature dims simultaneously while remaining autograd-differentiable.",
    )

    # 9. einops_kronecker_batched
    add(
        kernel_id="einops_kronecker_batched",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/layers/_einmix.py",
        oss_symbol="_EinmixMixin",
        framework="torch",
        fn_name="batched_kronecker",
        title="Rank-Polymorphic Batched Kronecker Product",
        spec_desc="Compute the batched Kronecker product kron(A, B) for A:(..., M, N) and B:(..., P, Q) returning (..., M*P, N*Q) without Python loops.",
        spec_kind="kron",
        shapes=[{"lead": [2], "m": 2, "n": 3, "p": 3, "q": 2}, {"lead": [2, 2], "m": 3, "n": 2, "p": 2, "q": 3}, {"lead": [], "m": 2, "n": 2, "p": 4, "q": 3}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_kronecker(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lead = a.shape[:-2]
    M, N = a.shape[-2], a.shape[-1]
    P, Q = b.shape[-2], b.shape[-1]
    af = a.reshape(-1, M, N)
    bf = b.reshape(-1, P, Q)
    out = torch.zeros((af.shape[0], M * P, N * Q), dtype=a.dtype, device=a.device)
    for k in range(af.shape[0]):
        for i in range(M):
            for j in range(N):
                for p in range(P):
                    for q in range(Q):
                        out[k, i * P + p, j * Q + q] = af[k, i, j] * bf[k, p, q]
    return out.reshape(*lead, M * P, N * Q)
""",
        gold_code="""
import torch

def batched_kronecker(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lead = a.shape[:-2]
    M, N = a.shape[-2], a.shape[-1]
    P, Q = b.shape[-2], b.shape[-1]
    prod = torch.einsum("...mn,...pq->...mpnq", a, b)
    return prod.reshape(*lead, M * P, N * Q)
""",
        neg_loop_code="""
import torch
def batched_kronecker(a, b):
    af = a.reshape(-1, a.shape[-2], a.shape[-1]); bf = b.reshape(-1, b.shape[-2], b.shape[-1])
    return torch.stack([torch.kron(af[k], bf[k]) for k in range(af.shape[0])]).reshape(*a.shape[:-2], a.shape[-2]*b.shape[-2], a.shape[-1]*b.shape[-1])
""",
        neg_buggy_code="""
import torch
def batched_kronecker(a, b):
    lead = a.shape[:-2]
    return torch.einsum("...mn,...pq->...mnpq", a, b).reshape(*lead, a.shape[-2]*b.shape[-2], a.shape[-1]*b.shape[-1])
""",
        thinking_points="Compute the 4-way outer product `einsum('...mn,...pq->...mpnq', a, b)` so row axes `(m, p)` and column axes `(n, q)` are adjacent, then merge via `reshape(*lead, M*P, N*Q)`.",
    )

    # 10. einops_space_to_depth
    add(
        kernel_id="einops_space_to_depth",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/layers/torch.py",
        oss_symbol="Rearrange",
        framework="torch",
        fn_name="space_to_depth_2d",
        title="Space-to-Depth (Pixel Unshuffle) Rearrangement",
        spec_desc="Fold spatial blocks of size r x r into channels: (B, C, H*r, W*r) -> (B, C*r*r, H, W) matching `einops.rearrange(x, 'b c (h r1) (w r2) -> b (c r1 r2) h w')`.",
        spec_kind="bchw_r",
        shapes=[{"b": 2, "c": 3, "h": 3, "w": 4, "r": 2}, {"b": 1, "c": 2, "h": 2, "w": 3, "r": 3}, {"b": 3, "c": 1, "h": 4, "w": 2, "r": 2}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def space_to_depth_2d(x: torch.Tensor, r: int) -> torch.Tensor:
    B, C, HR, WR = x.shape
    H, W = HR // r, WR // r
    out = torch.zeros((B, C * r * r, H, W), dtype=x.dtype, device=x.device)
    for b in range(B):
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    for r1 in range(r):
                        for r2 in range(r):
                            out[b, (c * r + r1) * r + r2, h, w] = x[b, c, h * r + r1, w * r + r2]
    return out
""",
        gold_code="""
import torch

def space_to_depth_2d(x: torch.Tensor, r: int) -> torch.Tensor:
    B, C, HR, WR = x.shape
    H, W = HR // r, WR // r
    return x.reshape(B, C, H, r, W, r).permute(0, 1, 3, 5, 2, 4).reshape(B, C * r * r, H, W)
""",
        neg_loop_code="""
import torch
def space_to_depth_2d(x, r):
    B, C, HR, WR = x.shape; H, W = HR // r, WR // r
    return torch.stack([x[b].reshape(C, H, r, W, r).permute(0, 2, 4, 1, 3).reshape(C*r*r, H, W) for b in range(B)])
""",
        neg_buggy_code="""
import torch
def space_to_depth_2d(x, r):
    B, C, HR, WR = x.shape
    return x.reshape(B, C * r * r, HR // r, WR // r)
""",
        thinking_points="Factor spatial dims into `(B, C, H, r, W, r)`, permute to `(0, 1, 3, 5, 2, 4)` so `(c, r1, r2)` are contiguous, and reshape to `(B, C*r*r, H, W)`.",
    )

    # 11. einops_grouped_channel_shuffle
    add(
        kernel_id="einops_grouped_channel_shuffle",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_layers.py",
        oss_symbol="test_torch",
        framework="torch",
        fn_name="grouped_channel_shuffle",
        title="ShuffleNet Grouped Channel Permutation",
        spec_desc="Transpose group and per-group channel axes on x:(B, G*C, H, W) -> (B, C*G, H, W) so channel `c*G + g` receives input channel `g*C + c`.",
        spec_kind="bchw_g",
        shapes=[{"b": 2, "g": 3, "c": 4, "h": 3, "w": 3}, {"b": 1, "g": 2, "c": 5, "h": 4, "w": 2}, {"b": 3, "g": 4, "c": 2, "h": 2, "w": 5}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def grouped_channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    B, GC, H, W = x.shape
    C = GC // groups
    out = torch.zeros_like(x)
    for b in range(B):
        for g in range(groups):
            for c in range(C):
                out[b, c * groups + g] = x[b, g * C + c]
    return out
""",
        gold_code="""
import torch

def grouped_channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    B, GC, H, W = x.shape
    C = GC // groups
    return x.reshape(B, groups, C, H, W).transpose(1, 2).reshape(B, GC, H, W)
""",
        neg_loop_code="""
import torch
def grouped_channel_shuffle(x, groups):
    B, GC, H, W = x.shape; C = GC // groups
    return torch.stack([x[b].reshape(groups, C, H, W).transpose(0, 1).reshape(GC, H, W) for b in range(B)])
""",
        neg_buggy_code="""
import torch
def grouped_channel_shuffle(x, groups):
    return x.flip(dims=[1])
""",
        thinking_points="Reshape `(B, G*C, H, W)` to `(B, G, C, H, W)`, swap axes 1 and 2 via `.transpose(1, 2)`, and flatten back to `(B, C*G, H, W)`.",
    )

    # 12. einops_batched_outer_product
    add(
        kernel_id="einops_batched_outer_product",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_einsum.py",
        oss_symbol="test_einsum",
        framework="numpy",
        fn_name="batched_outer_3way",
        title="Rank-Polymorphic 3-Way Tensor Outer Product",
        spec_desc="Compute the 3-way outer product out[..., i, j, k] = a[..., i] * b[..., j] * c[..., k] across arbitrary leading batch axes using NumPy.",
        spec_kind="outer3",
        shapes=[{"lead": [2], "i": 3, "j": 4, "k": 2}, {"lead": [2, 2], "i": 2, "j": 3, "k": 4}, {"lead": [], "i": 4, "j": 3, "k": 5}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_outer_3way(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    lead = a.shape[:-1]
    I, J, K = a.shape[-1], b.shape[-1], c.shape[-1]
    af = a.reshape(-1, I)
    bf = b.reshape(-1, J)
    cf = c.reshape(-1, K)
    out = np.zeros((af.shape[0], I, J, K), dtype=a.dtype)
    for n in range(af.shape[0]):
        for i in range(I):
            for j in range(J):
                for k in range(K):
                    out[n, i, j, k] = af[n, i] * bf[n, j] * cf[n, k]
    return out.reshape(*lead, I, J, K)
""",
        gold_code="""
import numpy as np

def batched_outer_3way(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...j,...k->...ijk", a, b, c)
""",
        neg_loop_code="""
import numpy as np
def batched_outer_3way(a, b, c):
    af = a.reshape(-1, a.shape[-1]); bf = b.reshape(-1, b.shape[-1]); cf = c.reshape(-1, c.shape[-1])
    return np.stack([np.einsum("i,j,k->ijk", af[n], bf[n], cf[n]) for n in range(af.shape[0])]).reshape(*a.shape[:-1], a.shape[-1], b.shape[-1], c.shape[-1])
""",
        neg_buggy_code="""
import numpy as np
def batched_outer_3way(a, b, c):
    return np.einsum("...i,...j,...k->...kji", a, b, c)
""",
        thinking_points="A single `np.einsum('...i,...j,...k->...ijk', a, b, c)` computes the 3-way outer product cleanly for 0D, 1D, 2D, or higher-rank leading batch dimensions.",
    )

    # 13. einops_einmix_tensor_linear
    add(
        kernel_id="einops_einmix_tensor_linear",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/layers/_einmix.py",
        oss_symbol="_EinmixMixin",
        framework="torch",
        fn_name="einmix_spatial_channel",
        title="EinMix Per-Row Channel Linear Mixing",
        spec_desc="Compute per-height-row channel projection out[..., h, w, o] = sum_c x[..., h, w, c] * weight[h, c, o] + bias[h, o].",
        spec_kind="einmix",
        shapes=[{"lead": [2], "h": 3, "w": 4, "ci": 5, "co": 4}, {"lead": [2, 2], "h": 2, "w": 3, "ci": 4, "co": 6}, {"lead": [], "h": 4, "w": 3, "ci": 3, "co": 5}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1, 2],
        prompt_code="""
import torch

def einmix_spatial_channel(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    lead = x.shape[:-3]
    H, W, CI = x.shape[-3], x.shape[-2], x.shape[-1]
    CO = weight.shape[-1]
    xf = x.reshape(-1, H, W, CI)
    out = torch.zeros((xf.shape[0], H, W, CO), dtype=x.dtype, device=x.device)
    for n in range(xf.shape[0]):
        for h in range(H):
            for w in range(W):
                for o in range(CO):
                    acc = bias[h, o]
                    for c in range(CI):
                        acc = acc + xf[n, h, w, c] * weight[h, c, o]
                    out[n, h, w, o] = acc
    return out.reshape(*lead, H, W, CO)
""",
        gold_code="""
import torch

def einmix_spatial_channel(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...hwc,hco->...hwo", x, weight) + bias.unsqueeze(-2)
""",
        neg_loop_code="""
import torch
def einmix_spatial_channel(x, weight, bias):
    return torch.stack([x[..., h, :, :] @ weight[h] + bias[h] for h in range(weight.shape[0])], dim=-3)
""",
        neg_buggy_code="""
import torch
def einmix_spatial_channel(x, weight, bias):
    return torch.einsum("...hwc,hco->...hwo", x, weight)
""",
        thinking_points="`torch.einsum('...hwc,hco->...hwo', x, weight)` preserves row index `h` while contracting `c` into `o`, and `bias.unsqueeze(-2)` broadcasts `(H, 1, CO)` over `W` and leading dims.",
    )

    # 14. einops_batched_trace_quad
    add(
        kernel_id="einops_batched_trace_quad",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_array_api.py",
        oss_symbol="test_reduce",
        framework="numpy",
        fn_name="batched_trace_atbc",
        title="Batched Cyclic Trace tr(A^T B C)",
        spec_desc="Compute tr(A^T B C) = sum_{m,n,p} A[..., m, n] * B[..., m, p] * C[..., p, n] across arbitrary leading batch axes.",
        spec_kind="trace3",
        shapes=[{"lead": [3], "m": 4, "n": 3, "p": 5}, {"lead": [2, 2], "m": 3, "n": 4, "p": 3}, {"lead": [], "m": 5, "n": 4, "p": 6}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_trace_atbc(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    lead = a.shape[:-2]
    M, N = a.shape[-2], a.shape[-1]
    P = b.shape[-1]
    af = a.reshape(-1, M, N)
    bf = b.reshape(-1, M, P)
    cf = c.reshape(-1, P, N)
    out = np.zeros(af.shape[0], dtype=a.dtype)
    for k in range(af.shape[0]):
        acc = 0.0
        for m in range(M):
            for n in range(N):
                for p in range(P):
                    acc += af[k, m, n] * bf[k, m, p] * cf[k, p, n]
        out[k] = acc
    return out.reshape(lead)
""",
        gold_code="""
import numpy as np

def batched_trace_atbc(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.einsum("...mn,...mp,...pn->...", a, b, c)
""",
        neg_loop_code="""
import numpy as np
def batched_trace_atbc(a, b, c):
    af = a.reshape(-1, *a.shape[-2:]); bf = b.reshape(-1, *b.shape[-2:]); cf = c.reshape(-1, *c.shape[-2:])
    return np.array([np.trace(af[k].T @ bf[k] @ cf[k]) for k in range(af.shape[0])]).reshape(a.shape[:-2])
""",
        neg_buggy_code="""
import numpy as np
def batched_trace_atbc(a, b, c):
    return np.einsum("...mn,...mp,...pn->...n", a, b, c)
""",
        thinking_points="Write `tr(A^T B C)` in index form `A_{mn} B_{mp} C_{pn}` so `np.einsum('...mn,...mp,...pn->...', a, b, c)` contracts all three matrix indices directly without allocating intermediate `N x N` matrices.",
    )

    # 15. kornia_quaternion_to_rotmat
    add(
        kernel_id="kornia_quaternion_to_rotmat",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/conversions.py",
        oss_symbol="quaternion_to_rotation_matrix",
        framework="torch",
        fn_name="quaternion_to_rotmat",
        title="Rank-Polymorphic Quaternion to SO(3) Rotation Matrix",
        spec_desc="Convert unit quaternions q=(w, x, y, z) of shape (..., 4) to 3x3 rotation matrices (..., 3, 3) following Kornia's wxyz convention.",
        spec_kind="quat",
        shapes=[{"lead": [4]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def quaternion_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    lead = q.shape[:-1]
    qf = q.reshape(-1, 4)
    out = torch.zeros((qf.shape[0], 3, 3), dtype=q.dtype, device=q.device)
    for i in range(qf.shape[0]):
        w, x, y, z = qf[i, 0], qf[i, 1], qf[i, 2], qf[i, 3]
        n = w * w + x * x + y * y + z * z
        s = 2.0 / n
        out[i, 0, 0] = 1.0 - s * (y * y + z * z)
        out[i, 0, 1] = s * (x * y - z * w)
        out[i, 0, 2] = s * (x * z + y * w)
        out[i, 1, 0] = s * (x * y + z * w)
        out[i, 1, 1] = 1.0 - s * (x * x + z * z)
        out[i, 1, 2] = s * (y * z - x * w)
        out[i, 2, 0] = s * (x * z - y * w)
        out[i, 2, 1] = s * (y * z + x * w)
        out[i, 2, 2] = 1.0 - s * (x * x + y * y)
    return out.reshape(*lead, 3, 3)
""",
        gold_code="""
import torch

def quaternion_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(dim=-1)
    s = 2.0 / (w * w + x * x + y * y + z * z)
    r00 = 1.0 - s * (y * y + z * z)
    r01 = s * (x * y - z * w)
    r02 = s * (x * z + y * w)
    r10 = s * (x * y + z * w)
    r11 = 1.0 - s * (x * x + z * z)
    r12 = s * (y * z - x * w)
    r20 = s * (x * z - y * w)
    r21 = s * (y * z + x * w)
    r22 = 1.0 - s * (x * x + y * y)
    return torch.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), dim=-1).reshape(*q.shape[:-1], 3, 3)
""",
        neg_loop_code="""
import torch
def quaternion_to_rotmat(q):
    qf = q.reshape(-1, 4)
    rows = []
    for i in range(qf.shape[0]):
        w, x, y, z = qf[i]; s = 2.0 / (w*w+x*x+y*y+z*z)
        rows.append(torch.stack([1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w), s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w), s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)]).reshape(3,3))
    return torch.stack(rows).reshape(*q.shape[:-1], 3, 3)
""",
        neg_buggy_code="""
import torch
def quaternion_to_rotmat(q):
    w, x, y, z = q.unbind(dim=-1)
    s = 2.0 / (w * w + x * x + y * y + z * z)
    return torch.stack((1 - s*(y*y+z*z), s*(x*y+z*w), s*(x*z-y*w), s*(x*y-z*w), 1 - s*(x*x+z*z), s*(y*z+x*w), s*(x*z+y*w), s*(y*z-x*w), 1 - s*(x*x+y*y)), dim=-1).reshape(*q.shape[:-1], 3, 3)
""",
        thinking_points="Unbind `w, x, y, z = q.unbind(dim=-1)`, compute all 9 SO(3) entries elementwise across arbitrary leading dims, stack along `-1`, and reshape to `(*q.shape[:-1], 3, 3)`.",
    )

    # 16. kornia_skew_symmetric
    add(
        kernel_id="kornia_skew_symmetric",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/epipolar/numeric.py",
        oss_symbol="cross_product_matrix",
        framework="torch",
        fn_name="skew_symmetric_matrix",
        title="Rank-Polymorphic Skew-Symmetric Cross-Product Matrix",
        spec_desc="Map 3-vectors v:(..., 3) to skew-symmetric matrices [v]_x of shape (..., 3, 3) such that [v]_x u = v x u.",
        spec_kind="vec3",
        shapes=[{"lead": [5]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def skew_symmetric_matrix(v: torch.Tensor) -> torch.Tensor:
    lead = v.shape[:-1]
    vf = v.reshape(-1, 3)
    out = torch.zeros((vf.shape[0], 3, 3), dtype=v.dtype, device=v.device)
    for i in range(vf.shape[0]):
        x, y, z = vf[i, 0], vf[i, 1], vf[i, 2]
        out[i, 0, 1] = -z
        out[i, 0, 2] = y
        out[i, 1, 0] = z
        out[i, 1, 2] = -x
        out[i, 2, 0] = -y
        out[i, 2, 1] = x
    return out.reshape(*lead, 3, 3)
""",
        gold_code="""
import torch

def skew_symmetric_matrix(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*v.shape[:-1], 3, 3)
""",
        neg_loop_code="""
import torch
def skew_symmetric_matrix(v):
    vf = v.reshape(-1, 3); out = torch.zeros(vf.shape[0], 3, 3, dtype=v.dtype)
    for i in range(vf.shape[0]):
        out[i, 0, 1], out[i, 0, 2], out[i, 1, 0], out[i, 1, 2], out[i, 2, 0], out[i, 2, 1] = -vf[i,2], vf[i,1], vf[i,2], -vf[i,0], -vf[i,1], vf[i,0]
    return out.reshape(*v.shape[:-1], 3, 3)
""",
        neg_buggy_code="""
import torch
def skew_symmetric_matrix(v):
    x, y, z = v.unbind(dim=-1); zero = torch.zeros_like(x)
    return torch.stack((zero, z, -y, -z, zero, x, y, -x, zero), dim=-1).reshape(*v.shape[:-1], 3, 3)
""",
        thinking_points="Unbind `(x, y, z)`, create `zero = torch.zeros_like(x)`, and stack the 9 entries `(0, -z, y, z, 0, -x, -y, x, 0)` before reshaping to `(*v.shape[:-1], 3, 3)`.",
    )

    # 17. kornia_rodrigues_axis_angle
    add(
        kernel_id="kornia_rodrigues_axis_angle",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/conversions.py",
        oss_symbol="axis_angle_to_rotation_matrix",
        framework="torch",
        fn_name="axis_angle_to_rotmat",
        title="Batched Rodrigues Axis-Angle to SO(3)",
        spec_desc="Convert axis-angle vectors w:(..., 3) to SO(3) rotation matrices R = I + (sin(theta)/theta)[w]_x + ((1-cos(theta))/theta^2)[w]_x^2 with Taylor fallback for small theta.",
        spec_kind="vec3",
        shapes=[{"lead": [4]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def axis_angle_to_rotmat(w: torch.Tensor) -> torch.Tensor:
    lead = w.shape[:-1]
    wf = w.reshape(-1, 3)
    out = torch.zeros((wf.shape[0], 3, 3), dtype=w.dtype, device=w.device)
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    for i in range(wf.shape[0]):
        x, y, z = wf[i, 0], wf[i, 1], wf[i, 2]
        theta2 = x * x + y * y + z * z
        K = torch.zeros((3, 3), dtype=w.dtype, device=w.device)
        K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -z, y, z, -x, -y, x
        if theta2 > 1e-8:
            theta = torch.sqrt(theta2)
            a = torch.sin(theta) / theta
            b = (1.0 - torch.cos(theta)) / theta2
        else:
            a = 1.0 - theta2 / 6.0
            b = 0.5 - theta2 / 24.0
        out[i] = eye + a * K + b * (K @ K)
    return out.reshape(*lead, 3, 3)
""",
        gold_code="""
import torch

def axis_angle_to_rotmat(w: torch.Tensor) -> torch.Tensor:
    x, y, z = w.unbind(dim=-1)
    zero = torch.zeros_like(x)
    K = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*w.shape[:-1], 3, 3)
    theta2 = (w * w).sum(dim=-1)
    small = theta2 <= 1e-8
    safe_t2 = torch.where(small, torch.ones_like(theta2), theta2)
    theta = torch.sqrt(safe_t2)
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)[..., None, None]
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / safe_t2)[..., None, None]
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    return eye + a * K + b * (K @ K)
""",
        neg_loop_code="""
import torch
def axis_angle_to_rotmat(w):
    wf = w.reshape(-1, 3); eye = torch.eye(3, dtype=w.dtype)
    res = []
    for i in range(wf.shape[0]):
        x, y, z = wf[i]; t2 = x*x+y*y+z*z; t = torch.sqrt(t2 + 1e-12)
        K = torch.tensor([[0,-z,y],[z,0,-x],[-y,x,0]], dtype=w.dtype)
        res.append(eye + (torch.sin(t)/t)*K + ((1-torch.cos(t))/(t2+1e-12))*(K@K))
    return torch.stack(res).reshape(*w.shape[:-1], 3, 3)
""",
        neg_buggy_code="""
import torch
def axis_angle_to_rotmat(w):
    x, y, z = w.unbind(dim=-1); zero = torch.zeros_like(x)
    K = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*w.shape[:-1], 3, 3)
    return torch.eye(3, dtype=w.dtype, device=w.device) + K
""",
        thinking_points="Build the batched skew matrix `K`, compute `theta2 = sum(w^2)`, guard small angles cleanly via `torch.where` with a safe denominator before `sqrt`, and combine `I + a*K + b*(K @ K)`.",
    )

    # 18. kornia_sampson_epipolar_dist
    add(
        kernel_id="kornia_sampson_epipolar_dist",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/epipolar/_metrics.py",
        oss_symbol="sampson_epipolar_distance",
        framework="torch",
        fn_name="sampson_epipolar_dist",
        title="Batched Sampson Epipolar Distance",
        spec_desc="Compute Sampson distance (x2^T F x1)^2 / ((F x1)_0^2 + (F x1)_1^2 + (F^T x2)_0^2 + (F^T x2)_1^2 + eps) for 2D correspondences pts1, pts2:(B, N, 2) and F:(B, 3, 3).",
        spec_kind="epipolar",
        shapes=[{"b": 2, "n": 5}, {"b": 1, "n": 8}, {"b": 3, "n": 4}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1, 2],
        prompt_code="""
import torch

def sampson_epipolar_dist(pts1: torch.Tensor, pts2: torch.Tensor, fmat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B, N, _ = pts1.shape
    out = torch.zeros((B, N), dtype=pts1.dtype, device=pts1.device)
    for b in range(B):
        F = fmat[b]
        for n in range(N):
            x1 = torch.stack([pts1[b, n, 0], pts1[b, n, 1], torch.ones((), dtype=pts1.dtype, device=pts1.device)])
            x2 = torch.stack([pts2[b, n, 0], pts2[b, n, 1], torch.ones((), dtype=pts1.dtype, device=pts1.device)])
            fx1 = F @ x1
            ftx2 = F.T @ x2
            num = (x2 * fx1).sum() ** 2
            den = fx1[0] ** 2 + fx1[1] ** 2 + ftx2[0] ** 2 + ftx2[1] ** 2 + eps
            out[b, n] = num / den
    return out
""",
        gold_code="""
import torch

def sampson_epipolar_dist(pts1: torch.Tensor, pts2: torch.Tensor, fmat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    ones = torch.ones_like(pts1[..., :1])
    x1 = torch.cat((pts1, ones), dim=-1)
    x2 = torch.cat((pts2, ones), dim=-1)
    fx1 = torch.einsum("bij,bnj->bni", fmat, x1)
    ftx2 = torch.einsum("bji,bnj->bni", fmat, x2)
    num = (x2 * fx1).sum(dim=-1) ** 2
    den = fx1[..., 0] ** 2 + fx1[..., 1] ** 2 + ftx2[..., 0] ** 2 + ftx2[..., 1] ** 2 + eps
    return num / den
""",
        neg_loop_code="""
import torch
def sampson_epipolar_dist(pts1, pts2, fmat, eps=1e-8):
    ones = torch.ones_like(pts1[..., :1]); x1 = torch.cat([pts1, ones], -1); x2 = torch.cat([pts2, ones], -1)
    return torch.stack([(((x2[b] * (x1[b] @ fmat[b].T)).sum(-1))**2) / (((x1[b] @ fmat[b].T)[:, :2]**2).sum(-1) + ((x2[b] @ fmat[b])[:, :2]**2).sum(-1) + eps) for b in range(pts1.shape[0])])
""",
        neg_buggy_code="""
import torch
def sampson_epipolar_dist(pts1, pts2, fmat, eps=1e-8):
    ones = torch.ones_like(pts1[..., :1]); x1 = torch.cat((pts1, ones), dim=-1); x2 = torch.cat((pts2, ones), dim=-1)
    fx1 = torch.einsum("bij,bnj->bni", fmat, x1)
    return (x2 * fx1).sum(dim=-1) ** 2
""",
        thinking_points="Homogenize `pts1` and `pts2` by concatenating ones along `-1`, compute epipolar lines `fx1 = einsum('bij,bnj->bni', fmat, x1)` and `ftx2 = einsum('bji,bnj->bni', fmat, x2)`, and evaluate `num / den` elementwise.",
    )

    # 19. kornia_symmetrical_epipolar_dist
    add(
        kernel_id="kornia_symmetrical_epipolar_dist",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/epipolar/_metrics.py",
        oss_symbol="symmetrical_epipolar_distance",
        framework="torch",
        fn_name="symmetrical_epipolar_dist",
        title="Batched Symmetrical Epipolar Distance",
        spec_desc="Compute symmetrical epipolar distance (x2^T F x1)^2 * (1/((F x1)_0^2+(F x1)_1^2+eps) + 1/((F^T x2)_0^2+(F^T x2)_1^2+eps)).",
        spec_kind="epipolar",
        shapes=[{"b": 2, "n": 4}, {"b": 1, "n": 7}, {"b": 3, "n": 5}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1, 2],
        prompt_code="""
import torch

def symmetrical_epipolar_dist(pts1: torch.Tensor, pts2: torch.Tensor, fmat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B, N, _ = pts1.shape
    out = torch.zeros((B, N), dtype=pts1.dtype, device=pts1.device)
    for b in range(B):
        F = fmat[b]
        for n in range(N):
            x1 = torch.stack([pts1[b, n, 0], pts1[b, n, 1], torch.ones((), dtype=pts1.dtype, device=pts1.device)])
            x2 = torch.stack([pts2[b, n, 0], pts2[b, n, 1], torch.ones((), dtype=pts1.dtype, device=pts1.device)])
            fx1 = F @ x1
            ftx2 = F.T @ x2
            num = (x2 * fx1).sum() ** 2
            d1 = fx1[0] ** 2 + fx1[1] ** 2 + eps
            d2 = ftx2[0] ** 2 + ftx2[1] ** 2 + eps
            out[b, n] = num * (1.0 / d1 + 1.0 / d2)
    return out
""",
        gold_code="""
import torch

def symmetrical_epipolar_dist(pts1: torch.Tensor, pts2: torch.Tensor, fmat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    ones = torch.ones_like(pts1[..., :1])
    x1 = torch.cat((pts1, ones), dim=-1)
    x2 = torch.cat((pts2, ones), dim=-1)
    fx1 = torch.einsum("bij,bnj->bni", fmat, x1)
    ftx2 = torch.einsum("bji,bnj->bni", fmat, x2)
    num = (x2 * fx1).sum(dim=-1) ** 2
    d1 = fx1[..., 0] ** 2 + fx1[..., 1] ** 2 + eps
    d2 = ftx2[..., 0] ** 2 + ftx2[..., 1] ** 2 + eps
    return num * (1.0 / d1 + 1.0 / d2)
""",
        neg_loop_code="""
import torch
def symmetrical_epipolar_dist(pts1, pts2, fmat, eps=1e-8):
    ones = torch.ones_like(pts1[..., :1]); x1 = torch.cat((pts1, ones), -1); x2 = torch.cat((pts2, ones), -1)
    return torch.stack([(((x2[b] * (x1[b] @ fmat[b].T)).sum(-1))**2) * (1.0/(((x1[b]@fmat[b].T)[:,:2]**2).sum(-1)+eps) + 1.0/(((x2[b]@fmat[b])[:,:2]**2).sum(-1)+eps)) for b in range(pts1.shape[0])])
""",
        neg_buggy_code="""
import torch
def symmetrical_epipolar_dist(pts1, pts2, fmat, eps=1e-8):
    ones = torch.ones_like(pts1[..., :1]); x1 = torch.cat((pts1, ones), dim=-1); x2 = torch.cat((pts2, ones), dim=-1)
    fx1 = torch.einsum("bij,bnj->bni", fmat, x1); ftx2 = torch.einsum("bji,bnj->bni", fmat, x2)
    return ((x2 * fx1).sum(dim=-1) ** 2) / (fx1[..., 0] ** 2 + fx1[..., 1] ** 2 + ftx2[..., 0] ** 2 + ftx2[..., 1] ** 2 + eps)
""",
        thinking_points="Unlike Sampson distance which sums `d1 + d2` in one denominator, symmetrical epipolar distance multiplies `(x2^T F x1)^2` by `(1/d1 + 1/d2)` where `d1, d2` are squared epipolar line norms.",
    )

    # 20. kornia_homography_warp_points
    add(
        kernel_id="kornia_homography_warp_points",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/linalg.py",
        oss_symbol="transform_points",
        framework="torch",
        fn_name="homography_transform_points",
        title="Rank-Polymorphic 2D Homography Point Projection",
        spec_desc="Project 2D points pts:(..., N, 2) through homographies H:(..., 3, 3) using homogeneous division with safe `eps` guard.",
        spec_kind="homog_pts",
        shapes=[{"lead": [2], "n": 5}, {"lead": [2, 2], "n": 4}, {"lead": [], "n": 6}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def homography_transform_points(H: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    lead = pts.shape[:-2]
    N = pts.shape[-2]
    Hf = H.reshape(-1, 3, 3)
    pf = pts.reshape(-1, N, 2)
    out = torch.zeros_like(pf)
    for b in range(Hf.shape[0]):
        for n in range(N):
            x, y = pf[b, n, 0], pf[b, n, 1]
            u = Hf[b, 0, 0] * x + Hf[b, 0, 1] * y + Hf[b, 0, 2]
            v = Hf[b, 1, 0] * x + Hf[b, 1, 1] * y + Hf[b, 1, 2]
            w = Hf[b, 2, 0] * x + Hf[b, 2, 1] * y + Hf[b, 2, 2]
            out[b, n, 0] = u / w
            out[b, n, 1] = v / w
    return out.reshape(*lead, N, 2)
""",
        gold_code="""
import torch

def homography_transform_points(H: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    ones = torch.ones_like(pts[..., :1])
    p_h = torch.cat((pts, ones), dim=-1)
    q_h = torch.einsum("...ij,...nj->...ni", H, p_h)
    return q_h[..., :2] / q_h[..., 2:3]
""",
        neg_loop_code="""
import torch
def homography_transform_points(H, pts):
    Hf = H.reshape(-1, 3, 3); pf = pts.reshape(-1, pts.shape[-2], 2)
    ones = torch.ones_like(pf[..., :1]); ph = torch.cat([pf, ones], -1)
    return torch.stack([(ph[b] @ Hf[b].T)[:, :2] / (ph[b] @ Hf[b].T)[:, 2:3] for b in range(Hf.shape[0])]).reshape(pts.shape)
""",
        neg_buggy_code="""
import torch
def homography_transform_points(H, pts):
    ones = torch.ones_like(pts[..., :1])
    q_h = torch.einsum("...ij,...nj->...ni", H, torch.cat((pts, ones), dim=-1))
    return q_h[..., :2]
""",
        thinking_points="Append homogeneous 1s, contract `einsum('...ij,...nj->...ni', H, p_h)`, and divide `q_h[..., :2]` by `q_h[..., 2:3]` keeping the trailing singleton dim for clean broadcasting.",
    )

    # 21. kornia_rgb_to_yuv_tensor
    add(
        kernel_id="kornia_rgb_to_yuv_tensor",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/color/yuv.py",
        oss_symbol="rgb_to_yuv",
        framework="torch",
        fn_name="rgb_to_yuv_batch",
        title="Batched BT.470 RGB to YUV Color Transform",
        spec_desc="Convert RGB images (B, 3, H, W) to YUV using exact Kornia BT.470 coefficients without Python loops.",
        spec_kind="bchw",
        shapes=[{"b": 2, "c": 3, "h": 4, "w": 5}, {"b": 1, "c": 3, "h": 6, "w": 3}, {"b": 3, "c": 3, "h": 3, "w": 3}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def rgb_to_yuv_batch(img: torch.Tensor) -> torch.Tensor:
    B, _, H, W = img.shape
    out = torch.zeros_like(img)
    for b in range(B):
        for h in range(H):
            for w in range(W):
                r, g, bl = img[b, 0, h, w], img[b, 1, h, w], img[b, 2, h, w]
                out[b, 0, h, w] = 0.299 * r + 0.587 * g + 0.114 * bl
                out[b, 1, h, w] = -0.14714119 * r - 0.28886916 * g + 0.43601035 * bl
                out[b, 2, h, w] = 0.61497538 * r - 0.51496512 * g - 0.10001026 * bl
    return out
""",
        gold_code="""
import torch

def rgb_to_yuv_batch(img: torch.Tensor) -> torch.Tensor:
    mat = img.new_tensor(
        [
            [0.299, 0.587, 0.114],
            [-0.14714119, -0.28886916, 0.43601035],
            [0.61497538, -0.51496512, -0.10001026],
        ]
    )
    return torch.einsum("oc,bchw->bohw", mat, img)
""",
        neg_loop_code="""
import torch
def rgb_to_yuv_batch(img):
    mat = img.new_tensor([[0.299, 0.587, 0.114], [-0.14714119, -0.28886916, 0.43601035], [0.61497538, -0.51496512, -0.10001026]])
    return torch.stack([torch.einsum("oc,chw->ohw", mat, img[b]) for b in range(img.shape[0])])
""",
        neg_buggy_code="""
import torch
def rgb_to_yuv_batch(img):
    mat = img.new_tensor([[0.299, 0.587, 0.114], [-0.14714119, -0.28886916, 0.43601035], [0.61497538, -0.51496512, -0.10001026]])
    return torch.einsum("co,bchw->bohw", mat, img)
""",
        thinking_points="Store the 3x3 BT.470 conversion matrix using `img.new_tensor(...)` (matching dtype/device) and contract the channel axis with `torch.einsum('oc,bchw->bohw', mat, img)`.",
    )

    # 22. kornia_rgb_to_xyz_tensor
    add(
        kernel_id="kornia_rgb_to_xyz_tensor",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/color/xyz.py",
        oss_symbol="rgb_to_xyz",
        framework="torch",
        fn_name="rgb_to_xyz_batch",
        title="Batched Linear RGB to CIE XYZ Transform",
        spec_desc="Transform linear RGB tensors (B, 3, H, W) to CIE 1931 XYZ using Kornia's 3x3 D65 matrix via einsum.",
        spec_kind="bchw",
        shapes=[{"b": 2, "c": 3, "h": 4, "w": 4}, {"b": 1, "c": 3, "h": 5, "w": 3}, {"b": 3, "c": 3, "h": 2, "w": 6}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def rgb_to_xyz_batch(img: torch.Tensor) -> torch.Tensor:
    B, _, H, W = img.shape
    out = torch.zeros_like(img)
    for b in range(B):
        for h in range(H):
            for w in range(W):
                r, g, bl = img[b, 0, h, w], img[b, 1, h, w], img[b, 2, h, w]
                out[b, 0, h, w] = 0.412453 * r + 0.357580 * g + 0.180423 * bl
                out[b, 1, h, w] = 0.212671 * r + 0.715160 * g + 0.072169 * bl
                out[b, 2, h, w] = 0.019334 * r + 0.119193 * g + 0.950227 * bl
    return out
""",
        gold_code="""
import torch

def rgb_to_xyz_batch(img: torch.Tensor) -> torch.Tensor:
    mat = img.new_tensor(
        [
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227],
        ]
    )
    return torch.einsum("oc,bchw->bohw", mat, img)
""",
        neg_loop_code="""
import torch
def rgb_to_xyz_batch(img):
    r, g, b = img[:, 0], img[:, 1], img[:, 2]
    return torch.stack([torch.stack([0.412453*r[i]+0.35758*g[i]+0.180423*b[i], 0.212671*r[i]+0.71516*g[i]+0.072169*b[i], 0.019334*r[i]+0.119193*g[i]+0.950227*b[i]]) for i in range(img.shape[0])])
""",
        neg_buggy_code="""
import torch
def rgb_to_xyz_batch(img):
    return img * 0.5
""",
        thinking_points="Apply the D65 linear RGB-to-XYZ 3x3 matrix across the channel dimension via `torch.einsum('oc,bchw->bohw', mat, img)`.",
    )

    # 23. kornia_sepia_matrix
    add(
        kernel_id="kornia_sepia_matrix",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/color/sepia.py",
        oss_symbol="sepia_from_rgb",
        framework="torch",
        fn_name="sepia_from_rgb_batch",
        title="Batched Sepia Tone Projection with Clamping",
        spec_desc="Project RGB images (B, 3, H, W) using Kornia's sepia matrix and clamp outputs to [0, 1].",
        spec_kind="bchw",
        shapes=[{"b": 2, "c": 3, "h": 4, "w": 4}, {"b": 1, "c": 3, "h": 3, "w": 5}, {"b": 3, "c": 3, "h": 5, "w": 2}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def sepia_from_rgb_batch(img: torch.Tensor) -> torch.Tensor:
    B, _, H, W = img.shape
    out = torch.zeros_like(img)
    for b in range(B):
        for h in range(H):
            for w in range(W):
                r, g, bl = img[b, 0, h, w], img[b, 1, h, w], img[b, 2, h, w]
                out[b, 0, h, w] = torch.clamp(0.393 * r + 0.769 * g + 0.189 * bl, 0.0, 1.0)
                out[b, 1, h, w] = torch.clamp(0.349 * r + 0.686 * g + 0.168 * bl, 0.0, 1.0)
                out[b, 2, h, w] = torch.clamp(0.272 * r + 0.534 * g + 0.131 * bl, 0.0, 1.0)
    return out
""",
        gold_code="""
import torch

def sepia_from_rgb_batch(img: torch.Tensor) -> torch.Tensor:
    mat = img.new_tensor(
        [
            [0.393, 0.769, 0.189],
            [0.349, 0.686, 0.168],
            [0.272, 0.534, 0.131],
        ]
    )
    return torch.clamp(torch.einsum("oc,bchw->bohw", mat, img), 0.0, 1.0)
""",
        neg_loop_code="""
import torch
def sepia_from_rgb_batch(img):
    mat = img.new_tensor([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]])
    return torch.stack([torch.clamp(torch.einsum("oc,chw->ohw", mat, img[b]), 0.0, 1.0) for b in range(img.shape[0])])
""",
        neg_buggy_code="""
import torch
def sepia_from_rgb_batch(img):
    mat = img.new_tensor([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]])
    return torch.einsum("oc,bchw->bohw", mat, img)
""",
        thinking_points="Combine the 3x3 sepia projection via `einsum('oc,bchw->bohw', mat, img)` followed by vectorized `torch.clamp(..., 0.0, 1.0)`.",
    )

    # 24. kornia_depth_smoothness_tv
    add(
        kernel_id="kornia_depth_smoothness_tv",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/total_variation.py",
        oss_symbol="total_variation",
        framework="torch",
        fn_name="anisotropic_total_variation",
        title="Batched Anisotropic 2D Total Variation",
        spec_desc="Compute per-image anisotropic 2D total variation sum(|x[..., 1:, :] - x[..., :-1, :]|) + sum(|x[..., :, 1:] - x[..., :, :-1]|) for (B, C, H, W) -> (B,).",
        spec_kind="bchw",
        shapes=[{"b": 2, "c": 3, "h": 5, "w": 4}, {"b": 1, "c": 2, "h": 4, "w": 6}, {"b": 3, "c": 1, "h": 3, "w": 5}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def anisotropic_total_variation(img: torch.Tensor) -> torch.Tensor:
    B, C, H, W = img.shape
    out = torch.zeros((B,), dtype=img.dtype, device=img.device)
    for b in range(B):
        acc = 0.0
        for c in range(C):
            for h in range(H - 1):
                for w in range(W):
                    acc = acc + torch.abs(img[b, c, h + 1, w] - img[b, c, h, w])
            for h in range(H):
                for w in range(W - 1):
                    acc = acc + torch.abs(img[b, c, h, w + 1] - img[b, c, h, w])
        out[b] = acc
    return out
""",
        gold_code="""
import torch

def anisotropic_total_variation(img: torch.Tensor) -> torch.Tensor:
    dh = torch.abs(img[..., 1:, :] - img[..., :-1, :]).sum(dim=(-3, -2, -1))
    dw = torch.abs(img[..., :, 1:] - img[..., :, :-1]).sum(dim=(-3, -2, -1))
    return dh + dw
""",
        neg_loop_code="""
import torch
def anisotropic_total_variation(img):
    return torch.stack([torch.abs(img[b, :, 1:, :] - img[b, :, :-1, :]).sum() + torch.abs(img[b, :, :, 1:] - img[b, :, :, :-1]).sum() for b in range(img.shape[0])])
""",
        neg_buggy_code="""
import torch
def anisotropic_total_variation(img):
    return (torch.abs(img[..., 1:, :] - img[..., :-1, :]) + torch.abs(img[..., :-1, 1:] - img[..., :-1, :-1])).sum(dim=(-3, -2, -1)) if img.shape[-2] == img.shape[-1] else img.sum(dim=(-3, -2, -1))
""",
        thinking_points="Compute vertical differences `img[..., 1:, :] - img[..., :-1, :]` and horizontal differences `img[..., :, 1:] - img[..., :, :-1]` separately (since their shapes differ!) and reduce over `dim=(-3, -2, -1)`.",
    )

    # 25. kornia_pinhole_project_points
    add(
        kernel_id="kornia_pinhole_project_points",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/camera/perspective.py",
        oss_symbol="project_points",
        framework="torch",
        fn_name="pinhole_project_points",
        title="Rank-Polymorphic Pinhole 3D-to-2D Projection",
        spec_desc="Project 3D camera-frame points pts:(..., N, 3) using intrinsics K:(..., 3, 3) to 2D pixel coordinates (..., N, 2).",
        spec_kind="pinhole",
        shapes=[{"lead": [2], "n": 5}, {"lead": [2, 2], "n": 4}, {"lead": [], "n": 6}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def pinhole_project_points(pts: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    lead = pts.shape[:-2]
    N = pts.shape[-2]
    pf = pts.reshape(-1, N, 3)
    Kf = K.reshape(-1, 3, 3)
    out = torch.zeros((pf.shape[0], N, 2), dtype=pts.dtype, device=pts.device)
    for b in range(pf.shape[0]):
        for n in range(N):
            p = Kf[b] @ pf[b, n]
            out[b, n, 0] = p[0] / p[2]
            out[b, n, 1] = p[1] / p[2]
    return out.reshape(*lead, N, 2)
""",
        gold_code="""
import torch

def pinhole_project_points(pts: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    proj = torch.einsum("...ij,...nj->...ni", K, pts)
    return proj[..., :2] / proj[..., 2:3]
""",
        neg_loop_code="""
import torch
def pinhole_project_points(pts, K):
    pf = pts.reshape(-1, pts.shape[-2], 3); Kf = K.reshape(-1, 3, 3)
    return torch.stack([(pf[b] @ Kf[b].T)[:, :2] / (pf[b] @ Kf[b].T)[:, 2:3] for b in range(pf.shape[0])]).reshape(*pts.shape[:-1], 2)
""",
        neg_buggy_code="""
import torch
def pinhole_project_points(pts, K):
    proj = torch.einsum("...ji,...nj->...ni", K, pts)
    return proj[..., :2] / proj[..., 2:3]
""",
        thinking_points="Contract intrinsics with 3D points via `einsum('...ij,...nj->...ni', K, pts)` and perform perspective division `proj[..., :2] / proj[..., 2:3]`.",
    )

    # 26. kornia_essential_from_rt
    add(
        kernel_id="kornia_essential_from_rt",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/epipolar/essential.py",
        oss_symbol="essential_from_Rt",
        framework="torch",
        fn_name="essential_from_rt",
        title="Batched Essential Matrix E = [t]_x R",
        spec_desc="Compute essential matrices E = [t]_x @ R from rotations R:(..., 3, 3) and translations t:(..., 3) across arbitrary batch dims.",
        spec_kind="rt",
        shapes=[{"lead": [3]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def essential_from_rt(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    lead = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    tf = t.reshape(-1, 3)
    out = torch.zeros_like(Rf)
    for b in range(Rf.shape[0]):
        tx, ty, tz = tf[b, 0], tf[b, 1], tf[b, 2]
        S = torch.zeros((3, 3), dtype=R.dtype, device=R.device)
        S[0, 1], S[0, 2], S[1, 0], S[1, 2], S[2, 0], S[2, 1] = -tz, ty, tz, -tx, -ty, tx
        out[b] = S @ Rf[b]
    return out.reshape(*lead, 3, 3)
""",
        gold_code="""
import torch

def essential_from_rt(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    tx, ty, tz = t.unbind(dim=-1)
    z = torch.zeros_like(tx)
    S = torch.stack((z, -tz, ty, tz, z, -tx, -ty, tx, z), dim=-1).reshape(*t.shape[:-1], 3, 3)
    return torch.einsum("...ij,...jk->...ik", S, R)
""",
        neg_loop_code="""
import torch
def essential_from_rt(R, t):
    Rf = R.reshape(-1, 3, 3); tf = t.reshape(-1, 3)
    return torch.stack([torch.tensor([[0,-tf[b,2],tf[b,1]],[tf[b,2],0,-tf[b,0]],[-tf[b,1],tf[b,0],0]], dtype=R.dtype) @ Rf[b] for b in range(Rf.shape[0])]).reshape(R.shape)
""",
        neg_buggy_code="""
import torch
def essential_from_rt(R, t):
    tx, ty, tz = t.unbind(dim=-1); z = torch.zeros_like(tx)
    S = torch.stack((z, -tz, ty, tz, z, -tx, -ty, tx, z), dim=-1).reshape(*t.shape[:-1], 3, 3)
    return torch.einsum("...ij,...jk->...ik", R, S)
""",
        thinking_points="Construct the batched skew-symmetric matrix `[t]_x` from `t.unbind(-1)` and left-multiply `R` via `torch.einsum('...ij,...jk->...ik', S, R)` (order matters: `[t]_x R != R [t]_x`).",
    )

    # 27. skimage_sobel_grad_mag
    add(
        kernel_id="skimage_sobel_grad_mag",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/filters/edges.py",
        oss_symbol="sobel",
        framework="numpy",
        fn_name="batched_sobel_magnitude",
        title="Vectorized Valid-Region 2D Sobel Gradient Magnitude",
        spec_desc="Compute valid-region 3x3 Sobel gradient magnitude sqrt((Gx/8)^2 + (Gy/8)^2) for batched 2D images (..., H, W) -> (..., H-2, W-2) in NumPy without Python loops.",
        spec_kind="bhw",
        shapes=[{"shape": [2, 6, 7]}, {"shape": [1, 8, 5]}, {"shape": [5, 6]}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_sobel_magnitude(img: np.ndarray) -> np.ndarray:
    lead = img.shape[:-2]
    H, W = img.shape[-2], img.shape[-1]
    imf = img.reshape(-1, H, W)
    out = np.zeros((imf.shape[0], H - 2, W - 2), dtype=np.float64)
    for b in range(imf.shape[0]):
        for i in range(H - 2):
            for j in range(W - 2):
                p = imf[b, i : i + 3, j : j + 3]
                gx = (-p[0, 0] + p[0, 2] - 2.0 * p[1, 0] + 2.0 * p[1, 2] - p[2, 0] + p[2, 2]) / 8.0
                gy = (-p[0, 0] - 2.0 * p[0, 1] - p[0, 2] + p[2, 0] + 2.0 * p[2, 1] + p[2, 2]) / 8.0
                out[b, i, j] = np.hypot(gx, gy)
    return out.reshape(*lead, H - 2, W - 2)
""",
        gold_code="""
import numpy as np

def batched_sobel_magnitude(img: np.ndarray) -> np.ndarray:
    gx = (
        -img[..., :-2, :-2] + img[..., :-2, 2:]
        - 2.0 * img[..., 1:-1, :-2] + 2.0 * img[..., 1:-1, 2:]
        - img[..., 2:, :-2] + img[..., 2:, 2:]
    ) / 8.0
    gy = (
        -img[..., :-2, :-2] - 2.0 * img[..., :-2, 1:-1] - img[..., :-2, 2:]
        + img[..., 2:, :-2] + 2.0 * img[..., 2:, 1:-1] + img[..., 2:, 2:]
    ) / 8.0
    return np.hypot(gx, gy)
""",
        neg_loop_code="""
import numpy as np
def batched_sobel_magnitude(img):
    imf = img.reshape(-1, img.shape[-2], img.shape[-1])
    return np.stack([np.hypot((-imf[b,:-2,:-2]+imf[b,:-2,2:]-2*imf[b,1:-1,:-2]+2*imf[b,1:-1,2:]-imf[b,2:,:-2]+imf[b,2:,2:])/8.0, (-imf[b,:-2,:-2]-2*imf[b,:-2,1:-1]-imf[b,:-2,2:]+imf[b,2:,:-2]+2*imf[b,2:,1:-1]+imf[b,2:,2:])/8.0) for b in range(imf.shape[0])]).reshape(*img.shape[:-2], img.shape[-2]-2, img.shape[-1]-2)
""",
        neg_buggy_code="""
import numpy as np
def batched_sobel_magnitude(img):
    gx = img[..., 1:-1, 2:] - img[..., 1:-1, :-2]
    gy = img[..., 2:, 1:-1] - img[..., :-2, 1:-1]
    return np.hypot(gx, gy)
""",
        thinking_points="Replace the 3x3 stencil loops with 9 shifted ellipsis slices (`img[..., :-2, :-2]`, etc.) to compute normalized `gx` and `gy` across arbitrary batch ranks, then combine via `np.hypot(gx, gy)`.",
    )

    # 28. skimage_structure_tensor_2d
    add(
        kernel_id="skimage_structure_tensor_2d",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/feature/corner.py",
        oss_symbol="corner_harris",
        framework="numpy",
        fn_name="harris_response_valid",
        title="Vectorized 2D Harris Corner Response",
        spec_desc="Compute central-difference gradients (gx, gy), 3x3 box-averaged structure tensor (Axx, Axy, Ayy), and Harris response det(A) - k * tr(A)^2 on (..., H, W) -> (..., H-4, W-4).",
        spec_kind="bhw",
        shapes=[{"shape": [2, 8, 9]}, {"shape": [1, 7, 7]}, {"shape": [9, 8]}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def harris_response_valid(img: np.ndarray, k: float = 0.05) -> np.ndarray:
    lead = img.shape[:-2]
    H, W = img.shape[-2], img.shape[-1]
    imf = img.reshape(-1, H, W)
    out = np.zeros((imf.shape[0], H - 4, W - 4), dtype=np.float64)
    for b in range(imf.shape[0]):
        gx = 0.5 * (imf[b, 1:-1, 2:] - imf[b, 1:-1, :-2])
        gy = 0.5 * (imf[b, 2:, 1:-1] - imf[b, :-2, 1:-1])
        ixx, ixy, iyy = gx * gx, gx * gy, gy * gy
        for i in range(H - 4):
            for j in range(W - 4):
                axx = ixx[i : i + 3, j : j + 3].mean()
                axy = ixy[i : i + 3, j : j + 3].mean()
                ayy = iyy[i : i + 3, j : j + 3].mean()
                det = axx * ayy - axy * axy
                tr = axx + ayy
                out[b, i, j] = det - k * tr * tr
    return out.reshape(*lead, H - 4, W - 4)
""",
        gold_code="""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def harris_response_valid(img: np.ndarray, k: float = 0.05) -> np.ndarray:
    gx = 0.5 * (img[..., 1:-1, 2:] - img[..., 1:-1, :-2])
    gy = 0.5 * (img[..., 2:, 1:-1] - img[..., :-2, 1:-1])
    axx = sliding_window_view(gx * gx, (3, 3), axis=(-2, -1)).mean(axis=(-2, -1))
    axy = sliding_window_view(gx * gy, (3, 3), axis=(-2, -1)).mean(axis=(-2, -1))
    ayy = sliding_window_view(gy * gy, (3, 3), axis=(-2, -1)).mean(axis=(-2, -1))
    det = axx * ayy - axy * axy
    tr = axx + ayy
    return det - k * tr * tr
""",
        neg_loop_code="""
import numpy as np
def harris_response_valid(img, k=0.05):
    gx = 0.5*(img[...,1:-1,2:]-img[...,1:-1,:-2]); gy = 0.5*(img[...,2:,1:-1]-img[...,:-2,1:-1])
    ixx, ixy, iyy = gx*gx, gx*gy, gy*gy
    H, W = ixx.shape[-2], ixx.shape[-1]
    out = np.zeros((*img.shape[:-2], H-2, W-2))
    for i in range(H-2):
        for j in range(W-2):
            axx = ixx[..., i:i+3, j:j+3].mean((-2,-1)); axy = ixy[..., i:i+3, j:j+3].mean((-2,-1)); ayy = iyy[..., i:i+3, j:j+3].mean((-2,-1))
            out[..., i, j] = axx*ayy - axy*axy - k*(axx+ayy)**2
    return out
""",
        neg_buggy_code="""
import numpy as np
def harris_response_valid(img, k=0.05):
    gx = 0.5 * (img[..., 1:-1, 2:] - img[..., 1:-1, :-2])
    gy = 0.5 * (img[..., 2:, 1:-1] - img[..., :-2, 1:-1])
    return (gx * gx * gy * gy - k * (gx * gx + gy * gy) ** 2)[..., 1:-1, 1:-1]
""",
        thinking_points="Compute central differences `gx, gy`, then use `numpy.lib.stride_tricks.sliding_window_view(..., (3, 3), axis=(-2, -1)).mean(axis=(-2, -1))` to form the 3x3 averaged structure tensor components cleanly.",
    )

    # 29. skimage_integral_image_2d
    add(
        kernel_id="skimage_integral_image_2d",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/transform/integral.py",
        oss_symbol="integral_image",
        framework="numpy",
        fn_name="batched_integral_image",
        title="Rank-Polymorphic 2D Integral Image (Summed-Area Table)",
        spec_desc="Compute the 2D summed-area table S[..., i, j] = sum_{p<=i, q<=j} img[..., p, q] across arbitrary leading dimensions.",
        spec_kind="bhw",
        shapes=[{"shape": [2, 5, 6]}, {"shape": [2, 2, 4, 4]}, {"shape": [6, 5]}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_integral_image(img: np.ndarray) -> np.ndarray:
    lead = img.shape[:-2]
    H, W = img.shape[-2], img.shape[-1]
    imf = img.reshape(-1, H, W)
    out = np.zeros_like(imf)
    for b in range(imf.shape[0]):
        for i in range(H):
            for j in range(W):
                out[b, i, j] = imf[b, : i + 1, : j + 1].sum()
    return out.reshape(*lead, H, W)
""",
        gold_code="""
import numpy as np

def batched_integral_image(img: np.ndarray) -> np.ndarray:
    return np.cumsum(np.cumsum(img, axis=-2), axis=-1)
""",
        neg_loop_code="""
import numpy as np
def batched_integral_image(img):
    imf = img.reshape(-1, img.shape[-2], img.shape[-1])
    return np.stack([imf[b].cumsum(0).cumsum(1) for b in range(imf.shape[0])]).reshape(img.shape)
""",
        neg_buggy_code="""
import numpy as np
def batched_integral_image(img):
    return np.cumsum(img, axis=-1)
""",
        thinking_points="2D integral integration separates into two sequential prefix sums: `np.cumsum(np.cumsum(img, axis=-2), axis=-1)` preserving all leading axes.",
    )

    # 30. skimage_psnr_batch
    add(
        kernel_id="skimage_psnr_batch",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/metrics/simple_metrics.py",
        oss_symbol="peak_signal_noise_ratio",
        framework="numpy",
        fn_name="batched_psnr",
        title="Batched Peak Signal-to-Noise Ratio",
        spec_desc="Compute per-image PSNR = 10 * log10(data_range^2 / mean((a - b)^2)) across trailing (H, W) axes for (..., H, W) inputs.",
        spec_kind="bhw_pair",
        shapes=[{"shape": [3, 6, 6]}, {"shape": [2, 2, 5, 4]}, {"shape": [8, 8]}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> np.ndarray:
    lead = a.shape[:-2]
    H, W = a.shape[-2], a.shape[-1]
    af = a.reshape(-1, H, W)
    bf = b.reshape(-1, H, W)
    out = np.zeros(af.shape[0], dtype=np.float64)
    for k in range(af.shape[0]):
        mse = 0.0
        for i in range(H):
            for j in range(W):
                d = af[k, i, j] - bf[k, i, j]
                mse += d * d
        mse /= float(H * W)
        out[k] = 10.0 * np.log10((data_range * data_range) / mse)
    return out.reshape(lead)
""",
        gold_code="""
import numpy as np

def batched_psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> np.ndarray:
    mse = np.mean((a - b) ** 2, axis=(-2, -1))
    return 10.0 * np.log10((data_range * data_range) / mse)
""",
        neg_loop_code="""
import numpy as np
def batched_psnr(a, b, data_range=1.0):
    af = a.reshape(-1, *a.shape[-2:]); bf = b.reshape(-1, *b.shape[-2:])
    return np.array([10.0 * np.log10(data_range**2 / np.mean((af[k]-bf[k])**2)) for k in range(af.shape[0])]).reshape(a.shape[:-2])
""",
        neg_buggy_code="""
import numpy as np
def batched_psnr(a, b, data_range=1.0):
    return 10.0 * np.log10((data_range * data_range) / np.mean((a - b) ** 2))
""",
        thinking_points="Reduce squared error strictly over spatial axes `axis=(-2, -1)` so each image in the batch gets its own PSNR scalar.",
    )

    # 31. skimage_nrmse_batch
    add(
        kernel_id="skimage_nrmse_batch",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/metrics/simple_metrics.py",
        oss_symbol="normalized_root_mse",
        framework="numpy",
        fn_name="batched_nrmse_euclidean",
        title="Batched Normalized Root-MSE (Euclidean)",
        spec_desc="Compute per-image Euclidean NRMSE = sqrt(mean((a - b)^2)) / sqrt(mean(a^2)) across trailing (H, W) dimensions.",
        spec_kind="bhw_pair",
        shapes=[{"shape": [3, 5, 5]}, {"shape": [2, 3, 4, 6]}, {"shape": [7, 6]}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_nrmse_euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lead = a.shape[:-2]
    H, W = a.shape[-2], a.shape[-1]
    af = a.reshape(-1, H, W)
    bf = b.reshape(-1, H, W)
    out = np.zeros(af.shape[0], dtype=np.float64)
    for k in range(af.shape[0]):
        num = 0.0
        den = 0.0
        for i in range(H):
            for j in range(W):
                d = af[k, i, j] - bf[k, i, j]
                num += d * d
                den += af[k, i, j] * af[k, i, j]
        out[k] = np.sqrt(num / (H * W)) / np.sqrt(den / (H * W))
    return out.reshape(lead)
""",
        gold_code="""
import numpy as np

def batched_nrmse_euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sqrt(np.mean((a - b) ** 2, axis=(-2, -1)))
    den = np.sqrt(np.mean(a ** 2, axis=(-2, -1)))
    return num / den
""",
        neg_loop_code="""
import numpy as np
def batched_nrmse_euclidean(a, b):
    af = a.reshape(-1, *a.shape[-2:]); bf = b.reshape(-1, *b.shape[-2:])
    return np.array([np.linalg.norm(af[k]-bf[k]) / np.linalg.norm(af[k]) for k in range(af.shape[0])]).reshape(a.shape[:-2])
""",
        neg_buggy_code="""
import numpy as np
def batched_nrmse_euclidean(a, b):
    return np.sqrt(np.mean((a - b) ** 2, axis=(-2, -1))) / np.mean(a, axis=(-2, -1))
""",
        thinking_points="Compute `sqrt(mean((a - b)^2, axis=(-2, -1))) / sqrt(mean(a^2, axis=(-2, -1)))` cleanly across trailing spatial dims.",
    )

    # 32. skimage_gabor_kernel_2d
    add(
        kernel_id="skimage_gabor_kernel_2d",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/filters/_gabor.py",
        oss_symbol="gabor_kernel",
        framework="numpy",
        fn_name="gabor_real_filter_bank",
        title="Vectorized Multi-Orientation 2D Gabor Filter Bank",
        spec_desc="Generate a bank of K real 2D Gabor kernels (K, H, W) centered at (0,0) for orientation angles `thetas:(K,)` without Python loops.",
        spec_kind="gabor_params",
        shapes=[{"k": 4, "h": 5, "w": 5, "freq": 0.25, "sigma": 1.5}, {"k": 6, "h": 7, "w": 5, "freq": 0.3, "sigma": 2.0}, {"k": 3, "h": 5, "w": 7, "freq": 0.2, "sigma": 1.2}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def gabor_real_filter_bank(thetas: np.ndarray, h: int, w: int, freq: float, sigma: float) -> np.ndarray:
    K = thetas.shape[0]
    out = np.zeros((K, h, w), dtype=np.float64)
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    norm = 1.0 / (2.0 * np.pi * sigma * sigma)
    for k in range(K):
        ct = np.cos(thetas[k])
        st = np.sin(thetas[k])
        for i in range(h):
            y = i - cy
            for j in range(w):
                x = j - cx
                xr = x * ct + y * st
                yr = -x * st + y * ct
                env = norm * np.exp(-0.5 * (xr * xr + yr * yr) / (sigma * sigma))
                out[k, i, j] = env * np.cos(2.0 * np.pi * freq * xr)
    return out
""",
        gold_code="""
import numpy as np

def gabor_real_filter_bank(thetas: np.ndarray, h: int, w: int, freq: float, sigma: float) -> np.ndarray:
    y = np.arange(h, dtype=np.float64) - (h - 1) / 2.0
    x = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    yy = y[None, :, None]
    xx = x[None, None, :]
    ct = np.cos(thetas)[:, None, None]
    st = np.sin(thetas)[:, None, None]
    xr = xx * ct + yy * st
    yr = -xx * st + yy * ct
    norm = 1.0 / (2.0 * np.pi * sigma * sigma)
    return norm * np.exp(-0.5 * (xr * xr + yr * yr) / (sigma * sigma)) * np.cos(2.0 * np.pi * freq * xr)
""",
        neg_loop_code="""
import numpy as np
def gabor_real_filter_bank(thetas, h, w, freq, sigma):
    yy, xx = np.mgrid[0:h, 0:w]; yy = yy - (h-1)/2.0; xx = xx - (w-1)/2.0
    norm = 1.0 / (2.0*np.pi*sigma*sigma)
    return np.stack([norm * np.exp(-0.5*((xx*np.cos(t)+yy*np.sin(t))**2+(-xx*np.sin(t)+yy*np.cos(t))**2)/(sigma**2)) * np.cos(2*np.pi*freq*(xx*np.cos(t)+yy*np.sin(t))) for t in thetas])
""",
        neg_buggy_code="""
import numpy as np
def gabor_real_filter_bank(thetas, h, w, freq, sigma):
    y = np.arange(h, dtype=np.float64) - (h - 1) / 2.0
    x = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    xr = x[None, None, :] * np.cos(thetas)[:, None, None] + y[None, :, None] * np.sin(thetas)[:, None, None]
    return np.exp(-0.5 * (xr * xr) / (sigma * sigma)) * np.cos(2.0 * np.pi * freq * xr)
""",
        thinking_points="Broadcast 1D axes `thetas[:, None, None]`, `y[None, :, None]`, and `x[None, None, :]` into `(K, H, W)` to rotate coordinates `(xr, yr)` and evaluate the Gaussian-modulated cosine carrier in one shot.",
    )

    # 33. torchvision_box_iou_pairwise
    add(
        kernel_id="torchvision_box_iou_pairwise",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/boxes.py",
        oss_symbol="box_iou",
        framework="torch",
        fn_name="batched_box_iou",
        title="Batched Pairwise Box IoU",
        spec_desc="Compute pairwise Intersection-over-Union (B, N, M) between xyxy bounding boxes b1:(B, N, 4) and b2:(B, M, 4).",
        spec_kind="boxes_pair",
        shapes=[{"b": 2, "n": 4, "m": 5}, {"b": 1, "n": 6, "m": 3}, {"b": 3, "n": 3, "m": 4}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_box_iou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    B, N, _ = b1.shape
    M = b2.shape[1]
    out = torch.zeros((B, N, M), dtype=b1.dtype, device=b1.device)
    for b in range(B):
        for i in range(N):
            a1 = (b1[b, i, 2] - b1[b, i, 0]) * (b1[b, i, 3] - b1[b, i, 1])
            for j in range(M):
                a2 = (b2[b, j, 2] - b2[b, j, 0]) * (b2[b, j, 3] - b2[b, j, 1])
                lx = torch.maximum(b1[b, i, 0], b2[b, j, 0])
                ly = torch.maximum(b1[b, i, 1], b2[b, j, 1])
                rx = torch.minimum(b1[b, i, 2], b2[b, j, 2])
                ry = torch.minimum(b1[b, i, 3], b2[b, j, 3])
                iw = torch.clamp(rx - lx, min=0.0)
                ih = torch.clamp(ry - ly, min=0.0)
                inter = iw * ih
                out[b, i, j] = inter / (a1 + a2 - inter)
    return out
""",
        gold_code="""
import torch

def batched_box_iou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    a1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    a2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    lt = torch.maximum(b1[:, :, None, :2], b2[:, None, :, :2])
    rb = torch.minimum(b1[:, :, None, 2:], b2[:, None, :, 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (a1[:, :, None] + a2[:, None, :] - inter)
""",
        neg_loop_code="""
import torch
def batched_box_iou(b1, b2):
    out = []
    for b in range(b1.shape[0]):
        a1 = (b1[b,:,2]-b1[b,:,0])*(b1[b,:,3]-b1[b,:,1]); a2 = (b2[b,:,2]-b2[b,:,0])*(b2[b,:,3]-b2[b,:,1])
        lt = torch.maximum(b1[b,:,None,:2], b2[b,None,:,:2]); rb = torch.minimum(b1[b,:,None,2:], b2[b,None,:,2:])
        wh = torch.clamp(rb - lt, min=0.0); inter = wh[...,0]*wh[...,1]
        out.append(inter / (a1[:,None] + a2[None,:] - inter))
    return torch.stack(out)
""",
        neg_buggy_code="""
import torch
def batched_box_iou(b1, b2):
    a1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    a2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    lt = torch.maximum(b1[:, :, None, :2], b2[:, None, :, :2])
    rb = torch.minimum(b1[:, :, None, 2:], b2[:, None, :, 2:])
    wh = rb - lt
    inter = wh[..., 0] * wh[..., 1]
    return inter / (a1[:, :, None] + a2[:, None, :] - inter)
""",
        thinking_points="Broadcast top-left `lt = maximum(b1[:,:,None,:2], b2[:,None,:,:2])` and bottom-right `rb = minimum(b1[:,:,None,2:], b2[:,None,:,2:])`, clamp `rb - lt` at 0, and divide by `a1[:,:,None] + a2[:,None,:] - inter`.",
    )

    # 34. torchvision_giou_pairwise
    add(
        kernel_id="torchvision_giou_pairwise",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/boxes.py",
        oss_symbol="generalized_box_iou",
        framework="torch",
        fn_name="batched_generalized_box_iou",
        title="Batched Pairwise Generalized Box IoU (GIoU)",
        spec_desc="Compute pairwise Generalized IoU = IoU - (enclosing_area - union) / enclosing_area for b1:(B, N, 4), b2:(B, M, 4).",
        spec_kind="boxes_pair",
        shapes=[{"b": 2, "n": 4, "m": 5}, {"b": 1, "n": 5, "m": 4}, {"b": 3, "n": 3, "m": 3}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_generalized_box_iou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    B, N, _ = b1.shape
    M = b2.shape[1]
    out = torch.zeros((B, N, M), dtype=b1.dtype, device=b1.device)
    for b in range(B):
        for i in range(N):
            a1 = (b1[b, i, 2] - b1[b, i, 0]) * (b1[b, i, 3] - b1[b, i, 1])
            for j in range(M):
                a2 = (b2[b, j, 2] - b2[b, j, 0]) * (b2[b, j, 3] - b2[b, j, 1])
                lt = torch.maximum(b1[b, i, :2], b2[b, j, :2])
                rb = torch.minimum(b1[b, i, 2:], b2[b, j, 2:])
                wh = torch.clamp(rb - lt, min=0.0)
                inter = wh[0] * wh[1]
                union = a1 + a2 - inter
                iou = inter / union
                lti = torch.minimum(b1[b, i, :2], b2[b, j, :2])
                rbi = torch.maximum(b1[b, i, 2:], b2[b, j, 2:])
                whi = torch.clamp(rbi - lti, min=0.0)
                c_area = whi[0] * whi[1]
                out[b, i, j] = iou - (c_area - union) / c_area
    return out
""",
        gold_code="""
import torch

def batched_generalized_box_iou(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    a1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    a2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    lt = torch.maximum(b1[:, :, None, :2], b2[:, None, :, :2])
    rb = torch.minimum(b1[:, :, None, 2:], b2[:, None, :, 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = a1[:, :, None] + a2[:, None, :] - inter
    iou = inter / union
    lti = torch.minimum(b1[:, :, None, :2], b2[:, None, :, :2])
    rbi = torch.maximum(b1[:, :, None, 2:], b2[:, None, :, 2:])
    whi = torch.clamp(rbi - lti, min=0.0)
    c_area = whi[..., 0] * whi[..., 1]
    return iou - (c_area - union) / c_area
""",
        neg_loop_code="""
import torch
def batched_generalized_box_iou(b1, b2):
    out = []
    for b in range(b1.shape[0]):
        a1 = (b1[b,:,2]-b1[b,:,0])*(b1[b,:,3]-b1[b,:,1]); a2 = (b2[b,:,2]-b2[b,:,0])*(b2[b,:,3]-b2[b,:,1])
        lt = torch.maximum(b1[b,:,None,:2], b2[b,None,:,:2]); rb = torch.minimum(b1[b,:,None,2:], b2[b,None,:,2:])
        inter = torch.clamp(rb-lt, min=0.0).prod(-1); union = a1[:,None]+a2[None,:]-inter
        lti = torch.minimum(b1[b,:,None,:2], b2[b,None,:,:2]); rbi = torch.maximum(b1[b,:,None,2:], b2[b,None,:,2:])
        ca = torch.clamp(rbi-lti, min=0.0).prod(-1)
        out.append(inter/union - (ca - union)/ca)
    return torch.stack(out)
""",
        neg_buggy_code="""
import torch
def batched_generalized_box_iou(b1, b2):
    a1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    a2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    lt = torch.maximum(b1[:, :, None, :2], b2[:, None, :, :2])
    rb = torch.minimum(b1[:, :, None, 2:], b2[:, None, :, 2:])
    inter = torch.clamp(rb - lt, min=0.0).prod(dim=-1)
    return inter / (a1[:, :, None] + a2[:, None, :] - inter)
""",
        thinking_points="Vectorize both intersection `(maximum(lt), minimum(rb))` and convex enclosing box `(minimum(lt), maximum(rb))` over `(B, N, M, 2)` and return `iou - (c_area - union) / c_area`.",
    )

    # 35. torchvision_diou_pairwise
    add(
        kernel_id="torchvision_diou_pairwise",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/boxes.py",
        oss_symbol="distance_box_iou",
        framework="torch",
        fn_name="batched_distance_box_iou",
        title="Batched Pairwise Distance Box IoU (DIoU)",
        spec_desc="Compute pairwise DIoU = IoU - d_center^2 / (diag_enclosing^2 + eps) for b1:(B, N, 4), b2:(B, M, 4).",
        spec_kind="boxes_pair",
        shapes=[{"b": 2, "n": 4, "m": 5}, {"b": 1, "n": 5, "m": 3}, {"b": 3, "n": 3, "m": 4}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_distance_box_iou(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    B, N, _ = b1.shape
    M = b2.shape[1]
    out = torch.zeros((B, N, M), dtype=b1.dtype, device=b1.device)
    for b in range(B):
        for i in range(N):
            a1 = (b1[b, i, 2] - b1[b, i, 0]) * (b1[b, i, 3] - b1[b, i, 1])
            cx1 = 0.5 * (b1[b, i, 0] + b1[b, i, 2])
            cy1 = 0.5 * (b1[b, i, 1] + b1[b, i, 3])
            for j in range(M):
                a2 = (b2[b, j, 2] - b2[b, j, 0]) * (b2[b, j, 3] - b2[b, j, 1])
                cx2 = 0.5 * (b2[b, j, 0] + b2[b, j, 2])
                cy2 = 0.5 * (b2[b, j, 1] + b2[b, j, 3])
                lt = torch.maximum(b1[b, i, :2], b2[b, j, :2])
                rb = torch.minimum(b1[b, i, 2:], b2[b, j, 2:])
                wh = torch.clamp(rb - lt, min=0.0)
                inter = wh[0] * wh[1]
                iou = inter / (a1 + a2 - inter + eps)
                lti = torch.minimum(b1[b, i, :2], b2[b, j, :2])
                rbi = torch.maximum(b1[b, i, 2:], b2[b, j, 2:])
                whi = torch.clamp(rbi - lti, min=0.0)
                c2 = whi[0] ** 2 + whi[1] ** 2 + eps
                d2 = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
                out[b, i, j] = iou - d2 / c2
    return out
""",
        gold_code="""
import torch

def batched_distance_box_iou(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    a1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    a2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    lt = torch.maximum(b1[:, :, None, :2], b2[:, None, :, :2])
    rb = torch.minimum(b1[:, :, None, 2:], b2[:, None, :, 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    iou = inter / (a1[:, :, None] + a2[:, None, :] - inter + eps)
    lti = torch.minimum(b1[:, :, None, :2], b2[:, None, :, :2])
    rbi = torch.maximum(b1[:, :, None, 2:], b2[:, None, :, 2:])
    whi = torch.clamp(rbi - lti, min=0.0)
    c2 = whi[..., 0] ** 2 + whi[..., 1] ** 2 + eps
    c1 = 0.5 * (b1[..., :2] + b1[..., 2:])
    c2_pt = 0.5 * (b2[..., :2] + b2[..., 2:])
    d2 = ((c1[:, :, None, :] - c2_pt[:, None, :, :]) ** 2).sum(dim=-1)
    return iou - d2 / c2
""",
        neg_loop_code="""
import torch
def batched_distance_box_iou(b1, b2, eps=1e-7):
    res = []
    for b in range(b1.shape[0]):
        a1=(b1[b,:,2]-b1[b,:,0])*(b1[b,:,3]-b1[b,:,1]); a2=(b2[b,:,2]-b2[b,:,0])*(b2[b,:,3]-b2[b,:,1])
        lt=torch.maximum(b1[b,:,None,:2],b2[b,None,:,:2]); rb=torch.minimum(b1[b,:,None,2:],b2[b,None,:,2:])
        inter=torch.clamp(rb-lt,min=0.0).prod(-1); iou=inter/(a1[:,None]+a2[None,:]-inter+eps)
        lti=torch.minimum(b1[b,:,None,:2],b2[b,None,:,:2]); rbi=torch.maximum(b1[b,:,None,2:],b2[b,None,:,2:])
        c2=(torch.clamp(rbi-lti,min=0.0)**2).sum(-1)+eps
        d2=((0.5*(b1[b,:,:2]+b1[b,:,2:])[:,None,:]-0.5*(b2[b,:,:2]+b2[b,:,2:])[None,:,:])**2).sum(-1)
        res.append(iou - d2/c2)
    return torch.stack(res)
""",
        neg_buggy_code="""
import torch
def batched_distance_box_iou(b1, b2, eps=1e-7):
    c1 = 0.5 * (b1[..., :2] + b1[..., 2:])
    c2_pt = 0.5 * (b2[..., :2] + b2[..., 2:])
    return -((c1[:, :, None, :] - c2_pt[:, None, :, :]) ** 2).sum(dim=-1)
""",
        thinking_points="Compute pairwise IoU, squared enclosing diagonal `c2 = whi_w^2 + whi_h^2 + eps`, and squared center distance `d2` via `(B, N, 1, 2) - (B, 1, M, 2)` broadcasting.",
    )

    # 36. torchvision_box_cxcywh_to_xyxy
    add(
        kernel_id="torchvision_box_cxcywh_to_xyxy",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/_box_convert.py",
        oss_symbol="_box_cxcywh_to_xyxy",
        framework="torch",
        fn_name="box_cxcywh_to_xyxy",
        title="Rank-Polymorphic Box Format Conversion cxcywh -> xyxy",
        spec_desc="Convert bounding boxes (..., 4) from (cx, cy, w, h) to (x1, y1, x2, y2) without Python loops.",
        spec_kind="cxcywh",
        shapes=[{"lead": [5]}, {"lead": [2, 4]}, {"lead": []}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    lead = boxes.shape[:-1]
    bf = boxes.reshape(-1, 4)
    out = torch.zeros_like(bf)
    for i in range(bf.shape[0]):
        cx, cy, w, h = bf[i, 0], bf[i, 1], bf[i, 2], bf[i, 3]
        out[i, 0] = cx - 0.5 * w
        out[i, 1] = cy - 0.5 * h
        out[i, 2] = cx + 0.5 * w
        out[i, 3] = cy + 0.5 * h
    return out.reshape(*lead, 4)
""",
        gold_code="""
import torch

def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack((cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h), dim=-1)
""",
        neg_loop_code="""
import torch
def box_cxcywh_to_xyxy(boxes):
    bf = boxes.reshape(-1, 4)
    return torch.stack([torch.stack([bf[i,0]-0.5*bf[i,2], bf[i,1]-0.5*bf[i,3], bf[i,0]+0.5*bf[i,2], bf[i,1]+0.5*bf[i,3]]) for i in range(bf.shape[0])]).reshape(boxes.shape)
""",
        neg_buggy_code="""
import torch
def box_cxcywh_to_xyxy(boxes):
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack((cx - w, cy - h, cx + w, cy + h), dim=-1)
""",
        thinking_points="Unbind the 4 coordinates along `-1` and re-stack `(cx - 0.5*w, cy - 0.5*h, cx + 0.5*w, cy + 0.5*h)` along `dim=-1`.",
    )

    # 37. statsmodels_batched_covariance
    add(
        kernel_id="statsmodels_batched_covariance",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/stats/covariance.py",
        oss_symbol="cov_hc0",
        framework="numpy",
        fn_name="batched_sample_covariance",
        title="Rank-Polymorphic Batched Sample Covariance Matrix",
        spec_desc="Compute unbiased sample covariance (ddof=1) for sample batches X:(..., N, D) -> (..., D, D) using NumPy einsum without Python loops.",
        spec_kind="samples_nd",
        shapes=[{"lead": [3], "n": 8, "d": 4}, {"lead": [2, 2], "n": 6, "d": 3}, {"lead": [], "n": 10, "d": 5}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_sample_covariance(x: np.ndarray) -> np.ndarray:
    lead = x.shape[:-2]
    N, D = x.shape[-2], x.shape[-1]
    xf = x.reshape(-1, N, D)
    out = np.zeros((xf.shape[0], D, D), dtype=np.float64)
    for b in range(xf.shape[0]):
        mu = xf[b].mean(axis=0)
        for i in range(D):
            for j in range(D):
                acc = 0.0
                for n in range(N):
                    acc += (xf[b, n, i] - mu[i]) * (xf[b, n, j] - mu[j])
                out[b, i, j] = acc / float(N - 1)
    return out.reshape(*lead, D, D)
""",
        gold_code="""
import numpy as np

def batched_sample_covariance(x: np.ndarray) -> np.ndarray:
    xc = x - np.mean(x, axis=-2, keepdims=True)
    return np.einsum("...ni,...nj->...ij", xc, xc) / float(x.shape[-2] - 1)
""",
        neg_loop_code="""
import numpy as np
def batched_sample_covariance(x):
    xf = x.reshape(-1, *x.shape[-2:])
    return np.stack([np.cov(xf[b], rowvar=False) for b in range(xf.shape[0])]).reshape(*x.shape[:-2], x.shape[-1], x.shape[-1])
""",
        neg_buggy_code="""
import numpy as np
def batched_sample_covariance(x):
    xc = x - np.mean(x, axis=-2, keepdims=True)
    return np.einsum("...ni,...nj->...ij", xc, xc) / float(x.shape[-2])
""",
        thinking_points="Center samples along axis `-2` with `keepdims=True`, contract the sample dimension via `np.einsum('...ni,...nj->...ij', xc, xc)`, and divide by `N - 1`.",
    )

    # 38. statsmodels_cov_to_corr
    add(
        kernel_id="statsmodels_cov_to_corr",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/stats/moment_helpers.py",
        oss_symbol="cov2corr",
        framework="numpy",
        fn_name="batched_cov_to_corr",
        title="Rank-Polymorphic Batched Covariance to Correlation Matrix",
        spec_desc="Convert batched SPD covariance matrices cov:(..., D, D) to correlation matrices corr[..., i, j] = cov[..., i, j] / sqrt(cov[..., i, i] * cov[..., j, j]).",
        spec_kind="spd",
        shapes=[{"lead": [3], "d": 4}, {"lead": [2, 2], "d": 3}, {"lead": [], "d": 5}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_cov_to_corr(cov: np.ndarray) -> np.ndarray:
    lead = cov.shape[:-2]
    D = cov.shape[-1]
    cf = cov.reshape(-1, D, D)
    out = np.zeros_like(cf)
    for b in range(cf.shape[0]):
        std = np.sqrt(np.diag(cf[b]))
        for i in range(D):
            for j in range(D):
                out[b, i, j] = cf[b, i, j] / (std[i] * std[j])
    return out.reshape(*lead, D, D)
""",
        gold_code="""
import numpy as np

def batched_cov_to_corr(cov: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    return cov / (std[..., :, None] * std[..., None, :])
""",
        neg_loop_code="""
import numpy as np
def batched_cov_to_corr(cov):
    cf = cov.reshape(-1, cov.shape[-1], cov.shape[-1])
    return np.stack([cf[b] / np.outer(np.sqrt(np.diag(cf[b])), np.sqrt(np.diag(cf[b]))) for b in range(cf.shape[0])]).reshape(cov.shape)
""",
        neg_buggy_code="""
import numpy as np
def batched_cov_to_corr(cov):
    std = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    return cov / std[..., :, None]
""",
        thinking_points="Extract batched diagonals with `np.diagonal(cov, axis1=-2, axis2=-1)`, take `sqrt`, and divide by the broadcasted outer product `std[..., :, None] * std[..., None, :]`.",
    )

    # 39. statsmodels_mahalanobis_batch
    add(
        kernel_id="statsmodels_mahalanobis_batch",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/stats/multivariate.py",
        oss_symbol="test_mvmean",
        framework="torch",
        fn_name="batched_sq_mahalanobis",
        title="Rank-Polymorphic Batched Squared Mahalanobis Distance",
        spec_desc="Compute (x[..., n] - mu[...])^T inv_cov[...] (x[..., n] - mu[...]) for x:(..., N, D), mu:(..., D), inv_cov:(..., D, D).",
        spec_kind="mahalanobis",
        shapes=[{"lead": [2], "n": 5, "d": 4}, {"lead": [2, 2], "n": 4, "d": 3}, {"lead": [], "n": 6, "d": 4}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1, 2],
        prompt_code="""
import torch

def batched_sq_mahalanobis(x: torch.Tensor, mu: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
    lead = x.shape[:-2]
    N, D = x.shape[-2], x.shape[-1]
    xf = x.reshape(-1, N, D)
    mf = mu.reshape(-1, D)
    icf = inv_cov.reshape(-1, D, D)
    out = torch.zeros((xf.shape[0], N), dtype=x.dtype, device=x.device)
    for b in range(xf.shape[0]):
        for n in range(N):
            diff = xf[b, n] - mf[b]
            acc = 0.0
            for i in range(D):
                for j in range(D):
                    acc = acc + diff[i] * icf[b, i, j] * diff[j]
            out[b, n] = acc
    return out.reshape(*lead, N)
""",
        gold_code="""
import torch

def batched_sq_mahalanobis(x: torch.Tensor, mu: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
    diff = x - mu.unsqueeze(-2)
    return torch.einsum("...ni,...ij,...nj->...n", diff, inv_cov, diff)
""",
        neg_loop_code="""
import torch
def batched_sq_mahalanobis(x, mu, inv_cov):
    xf = x.reshape(-1, *x.shape[-2:]); mf = mu.reshape(-1, mu.shape[-1]); icf = inv_cov.reshape(-1, *inv_cov.shape[-2:])
    return torch.stack([((xf[b]-mf[b]) @ icf[b] * (xf[b]-mf[b])).sum(-1) for b in range(xf.shape[0])]).reshape(*x.shape[:-1])
""",
        neg_buggy_code="""
import torch
def batched_sq_mahalanobis(x, mu, inv_cov):
    diff = x - mu.unsqueeze(-2)
    return (diff ** 2).sum(dim=-1)
""",
        thinking_points="Subtract `mu.unsqueeze(-2)` to center each batch's `N` observations and evaluate the quadratic form with a single `torch.einsum('...ni,...ij,...nj->...n', diff, inv_cov, diff)`.",
    )

    # 40. statsmodels_weighted_ols_normal
    add(
        kernel_id="statsmodels_weighted_ols_normal",
        split="train",
        submode="loop_to_vectorized",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/regression/linear_model.py",
        oss_symbol="WLS",
        framework="torch",
        fn_name="batched_wls_solve",
        title="Rank-Polymorphic Batched Weighted Least Squares",
        spec_desc="Solve batched WLS normal equations (X^T diag(w) X) beta = X^T diag(w) y for X:(..., N, D), w:(..., N), y:(..., N) without Python loops.",
        spec_kind="wls",
        shapes=[{"lead": [2], "n": 8, "d": 3}, {"lead": [2, 2], "n": 7, "d": 4}, {"lead": [], "n": 10, "d": 4}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1, 2],
        prompt_code="""
import torch

def batched_wls_solve(X: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    lead = X.shape[:-2]
    N, D = X.shape[-2], X.shape[-1]
    Xf = X.reshape(-1, N, D)
    wf = w.reshape(-1, N)
    yf = y.reshape(-1, N)
    out = torch.zeros((Xf.shape[0], D), dtype=X.dtype, device=X.device)
    for b in range(Xf.shape[0]):
        xtwx = torch.zeros((D, D), dtype=X.dtype, device=X.device)
        xtwy = torch.zeros((D,), dtype=X.dtype, device=X.device)
        for n in range(N):
            for i in range(D):
                xtwy[i] = xtwy[i] + Xf[b, n, i] * wf[b, n] * yf[b, n]
                for j in range(D):
                    xtwx[i, j] = xtwx[i, j] + Xf[b, n, i] * wf[b, n] * Xf[b, n, j]
        out[b] = torch.linalg.solve(xtwx, xtwy)
    return out.reshape(*lead, D)
""",
        gold_code="""
import torch

def batched_wls_solve(X: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xtwx = torch.einsum("...ni,...n,...nj->...ij", X, w, X)
    xtwy = torch.einsum("...ni,...n,...n->...i", X, w, y)
    return torch.linalg.solve(xtwx, xtwy)
""",
        neg_loop_code="""
import torch
def batched_wls_solve(X, w, y):
    Xf = X.reshape(-1, *X.shape[-2:]); wf = w.reshape(-1, w.shape[-1]); yf = y.reshape(-1, y.shape[-1])
    return torch.stack([torch.linalg.solve((Xf[b].T * wf[b]) @ Xf[b], (Xf[b].T * wf[b]) @ yf[b]) for b in range(Xf.shape[0])]).reshape(*X.shape[:-2], X.shape[-1])
""",
        neg_buggy_code="""
import torch
def batched_wls_solve(X, w, y):
    xtx = torch.einsum("...ni,...nj->...ij", X, X)
    xty = torch.einsum("...ni,...n->...i", X, y)
    return torch.linalg.solve(xtx, xty)
""",
        thinking_points="Form weighted Gram matrices `xtwx = einsum('...ni,...n,...nj->...ij', X, w, X)` and RHS `xtwy = einsum('...ni,...n,...n->...i', X, w, y)`, then solve all systems in parallel with `torch.linalg.solve(xtwx, xtwy)`.",
    )

    # =====================================================================
    # TRAIN — STABILITY / BROADCAST / GRADFIX (30 tasks across 5 OSS repos)
    # =====================================================================

    # 41. einops_stable_logsumexp
    add(
        kernel_id="einops_stable_logsumexp",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/array_api.py",
        oss_symbol="reduce",
        framework="torch",
        fn_name="stable_logsumexp",
        title="Numerically Stable Rank-Polymorphic LogSumExp",
        spec_desc="Fix overflow/underflow in `log(sum(exp(x), dim=-1))` for arbitrary rank tensors x:(..., K) so inputs around +-800 stay finite and pass `torch.autograd.gradcheck`.",
        spec_kind="logits",
        shapes=[{"shape": [6]}, {"shape": [3, 5]}, {"shape": [2, 3, 4]}],
        extreme_shape={"shape": [2, 3, 5]},
        check_grad=True,
        prompt_code="""
import torch

def stable_logsumexp(x: torch.Tensor) -> torch.Tensor:
    # BUG: overflows to +inf for x > 709 and underflows to -inf for x < -745
    return torch.log(torch.sum(torch.exp(x), dim=-1))
""",
        gold_code="""
import torch

def stable_logsumexp(x: torch.Tensor) -> torch.Tensor:
    m = torch.amax(x, dim=-1, keepdim=True)
    return m.squeeze(-1) + torch.log(torch.sum(torch.exp(x - m), dim=-1))
""",
        neg_loop_code="""
import torch
def stable_logsumexp(x):
    xf = x.reshape(-1, x.shape[-1])
    return torch.stack([torch.logsumexp(xf[i], dim=-1) for i in range(xf.shape[0])]).reshape(x.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_logsumexp(x):
    return torch.log(torch.sum(torch.exp(x), dim=-1))
""",
        thinking_points="Subtract the per-slice maximum `m = amax(x, dim=-1, keepdim=True)` before exponentiating so all exponents lie in `(-inf, 0]` with at least one `exp(0) = 1`, then add back `m.squeeze(-1)`.",
    )

    # 42. einops_stable_log_softmax
    add(
        kernel_id="einops_stable_log_softmax",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/einops.py",
        oss_symbol="reduce",
        framework="torch",
        fn_name="stable_log_softmax",
        title="Stable Log-Softmax (Fix Overflow & Broadcast Dim)",
        spec_desc="Fix both overflow (`exp(x)`) and missing `keepdim=True` broadcast bug in `stable_log_softmax(x)` over `dim=-1`.",
        spec_kind="logits",
        shapes=[{"shape": [5]}, {"shape": [3, 4]}, {"shape": [2, 3, 5]}],
        extreme_shape={"shape": [2, 4, 5]},
        check_grad=True,
        prompt_code="""
import torch

def stable_log_softmax(x: torch.Tensor) -> torch.Tensor:
    # BUG: exp overflows on large logits AND missing keepdim causes broadcast failure/corruption
    ex = torch.exp(x)
    return torch.log(ex / torch.sum(ex, dim=-1))
""",
        gold_code="""
import torch

def stable_log_softmax(x: torch.Tensor) -> torch.Tensor:
    m = torch.amax(x, dim=-1, keepdim=True)
    shifted = x - m
    lse = torch.log(torch.sum(torch.exp(shifted), dim=-1, keepdim=True))
    return shifted - lse
""",
        neg_loop_code="""
import torch
def stable_log_softmax(x):
    xf = x.reshape(-1, x.shape[-1])
    return torch.stack([torch.log_softmax(xf[i], dim=-1) for i in range(xf.shape[0])]).reshape(x.shape)
""",
        neg_buggy_code="""
import torch
def stable_log_softmax(x):
    ex = torch.exp(x)
    return torch.log(ex / torch.sum(ex, dim=-1, keepdim=True))
""",
        thinking_points="Shift by `m = amax(x, dim=-1, keepdim=True)` and subtract `log(sum(exp(x - m), dim=-1, keepdim=True))` directly without ever taking `log(exp(...))`.",
    )

    # 43. einops_stable_attention_weights
    add(
        kernel_id="einops_stable_attention_weights",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_einsum.py",
        oss_symbol="test_einsum",
        framework="torch",
        fn_name="stable_attention_weights",
        title="Stable Scaled Dot-Product Attention Weights",
        spec_desc="Fix overflow (`exp(scores)`), missing `1/sqrt(D)` scaling, and wrong softmax axis in multi-head attention weights `(B, H, T, T)`.",
        spec_kind="qkv",
        shapes=[{"b": 2, "h": 2, "t": 4, "d": 4}, {"b": 1, "h": 3, "t": 5, "d": 6}, {"b": 2, "h": 1, "t": 3, "d": 8}],
        extreme_shape={"b": 2, "h": 2, "t": 4, "d": 6},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_attention_weights(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # BUG: missing 1/sqrt(D), naive exp overflows on large Q/K, and sum over dim=-2 instead of dim=-1
    scores = torch.einsum("bhid,bhjd->bhij", q, k)
    ex = torch.exp(scores)
    return ex / torch.sum(ex, dim=-2, keepdim=True)
""",
        gold_code="""
import math
import torch

def stable_attention_weights(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scores = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(q.shape[-1])
    m = torch.amax(scores, dim=-1, keepdim=True)
    ex = torch.exp(scores - m)
    return ex / torch.sum(ex, dim=-1, keepdim=True)
""",
        neg_loop_code="""
import math, torch
def stable_attention_weights(q, k, v):
    return torch.stack([torch.softmax(q[b] @ k[b].transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1) for b in range(q.shape[0])])
""",
        neg_buggy_code="""
import math, torch
def stable_attention_weights(q, k, v):
    scores = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(q.shape[-1])
    ex = torch.exp(scores)
    return ex / torch.sum(ex, dim=-1, keepdim=True)
""",
        thinking_points="Scale dot products by `1/sqrt(D)`, subtract `amax(scores, dim=-1, keepdim=True)` before `exp`, and normalize along the key axis `dim=-1`.",
    )

    # 44. einops_stable_batch_norm_1d
    add(
        kernel_id="einops_stable_batch_norm_1d",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/layers/torch.py",
        oss_symbol="Rearrange",
        framework="torch",
        fn_name="stable_layer_norm",
        title="Stable Layer Normalization (Fix Cancellation & Zero-Var Grad)",
        spec_desc="Fix catastrophic cancellation `mean(x^2) - mean(x)^2`, missing `keepdim=True`, and zero-variance `sqrt(0)` NaN gradient in LayerNorm over `dim=-1`.",
        spec_kind="const_offset",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 6]}, {"shape": [2, 2, 4, 5]}],
        extreme_shape={"shape": [2, 3, 5]},
        check_grad=True,
        prompt_code="""
import torch

def stable_layer_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    # BUG: E[x^2] - E[x]^2 suffers catastrophic cancellation on large offset 1e7 + noise, and lacks keepdim
    mu = x.mean(dim=-1)
    var = (x * x).mean(dim=-1) - mu * mu
    return (x - mu) / torch.sqrt(var)
""",
        gold_code="""
import torch

def stable_layer_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(dim=-1, keepdim=True)
    return xc / torch.sqrt(var + eps)
""",
        neg_loop_code="""
import torch
def stable_layer_norm(x, eps=1e-5):
    xf = x.reshape(-1, x.shape[-1])
    return torch.stack([(xf[i]-xf[i].mean())/torch.sqrt(((xf[i]-xf[i].mean())**2).mean()+eps) for i in range(xf.shape[0])]).reshape(x.shape)
""",
        neg_buggy_code="""
import torch
def stable_layer_norm(x, eps=1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    var = (x * x).mean(dim=-1, keepdim=True) - mu * mu
    return (x - mu) / torch.sqrt(torch.clamp(var, min=0.0) + eps)
""",
        thinking_points="Compute centered residuals `xc = x - x.mean(dim=-1, keepdim=True)` before squaring so large constant offsets (`1e7`) cancel exactly, then divide by `sqrt(var + eps)`.",
    )

    # 45. einops_stable_l2_normalize
    add(
        kernel_id="einops_stable_l2_normalize",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="arogozhnikov/einops",
        oss_file="einops/tests/test_ops.py",
        oss_symbol="test_reduce",
        framework="torch",
        fn_name="stable_l2_normalize",
        title="Gradient-Safe L2 Normalization",
        spec_desc="Fix zero-vector NaN gradient (`sqrt(0)` derivative = inf) and missing `keepdim=True` in L2 normalization `x / sqrt(sum(x^2) + eps^2)`.",
        spec_kind="norm_vec",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 4, 3]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 3, 4]},
        check_grad=True,
        prompt_code="""
import torch

def stable_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: sqrt(sum(x^2)) has NaN gradient at x=0 and missing keepdim breaks broadcasting
    norm = torch.sqrt(torch.sum(x * x, dim=-1))
    return x / (norm + eps)
""",
        gold_code="""
import torch

def stable_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps * eps)
    return x / norm
""",
        neg_loop_code="""
import torch
def stable_l2_normalize(x, eps=1e-6):
    xf = x.reshape(-1, x.shape[-1])
    return torch.stack([xf[i] / torch.sqrt((xf[i]**2).sum() + eps*eps) for i in range(xf.shape[0])]).reshape(x.shape)
""",
        neg_buggy_code="""
import torch
def stable_l2_normalize(x, eps=1e-6):
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True))
    return x / (norm + eps)
""",
        thinking_points="Put `+ eps * eps` *inside* `torch.sqrt(...)` with `keepdim=True` so the backward derivative `x / norm` stays finite and smooth even at exact `x == 0`.",
    )

    # 46. kornia_stable_safe_acos_angle
    add(
        kernel_id="kornia_stable_safe_acos_angle",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/vector.py",
        oss_symbol="Vector3",
        framework="torch",
        fn_name="stable_angle_between_3d",
        title="Gradient-Safe 3D Angle via atan2(||u x v||, u . v)",
        spec_desc="Fix `acos(dot / (||u|| ||v||))` NaN gradient at colinear vectors (angle=0 or pi) using `atan2(sqrt(||u x v||^2 + eps^2), u . v)`.",
        spec_kind="vec3_pair",
        shapes=[{"lead": [4]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape={"lead": [2, 3]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_angle_between_3d(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    # BUG: acos has infinite derivative at +-1 (colinear u, v) -> NaN gradients
    dot = (u * v).sum(dim=-1)
    nu = torch.sqrt((u * u).sum(dim=-1))
    nv = torch.sqrt((v * v).sum(dim=-1))
    return torch.acos(torch.clamp(dot / (nu * nv + eps), -1.0, 1.0))
""",
        gold_code="""
import torch

def stable_angle_between_3d(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    cross = torch.linalg.cross(u, v, dim=-1)
    cross_norm = torch.sqrt((cross * cross).sum(dim=-1) + eps * eps)
    dot = (u * v).sum(dim=-1)
    return torch.atan2(cross_norm, dot)
""",
        neg_loop_code="""
import torch
def stable_angle_between_3d(u, v, eps=1e-7):
    uf = u.reshape(-1, 3); vf = v.reshape(-1, 3)
    return torch.stack([torch.atan2(torch.sqrt((torch.linalg.cross(uf[i], vf[i])**2).sum() + eps*eps), (uf[i]*vf[i]).sum()) for i in range(uf.shape[0])]).reshape(u.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_angle_between_3d(u, v, eps=1e-7):
    dot = (u * v).sum(dim=-1)
    nu = torch.sqrt((u * u).sum(dim=-1))
    nv = torch.sqrt((v * v).sum(dim=-1))
    return torch.acos(torch.clamp(dot / (nu * nv), -1.0, 1.0))
""",
        thinking_points="Replace `acos(cos_theta)` with `atan2(sqrt(||u x v||^2 + eps^2), u . v)`: `atan2` has bounded finite derivatives everywhere including exact colinear vectors where `u x v == 0`.",
    )

    # 47. kornia_stable_charbonnier_loss
    add(
        kernel_id="kornia_stable_charbonnier_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/charbonnier.py",
        oss_symbol="charbonnier_loss",
        framework="torch",
        fn_name="stable_charbonnier_loss",
        title="Gradient-Safe Charbonnier Loss",
        spec_desc="Fix `sqrt((a - b)^2)` NaN gradient at `a == b` using `sqrt((a - b)^2 + eps^2) - eps` reduced over `dim=-1`.",
        spec_kind="residual_pair",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 4, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    # BUG: sqrt(diff^2) produces NaN gradient when pred == target, and misses subtracting eps
    diff = pred - target
    return (torch.sqrt(diff * diff) + eps).mean(dim=-1)
""",
        gold_code="""
import torch

def stable_charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return (torch.sqrt(diff * diff + eps * eps) - eps).mean(dim=-1)
""",
        neg_loop_code="""
import torch
def stable_charbonnier_loss(pred, target, eps=1e-3):
    pf = pred.reshape(-1, pred.shape[-1]); tf = target.reshape(-1, target.shape[-1])
    return torch.stack([(torch.sqrt((pf[i]-tf[i])**2 + eps*eps) - eps).mean() for i in range(pf.shape[0])]).reshape(pred.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_charbonnier_loss(pred, target, eps=1e-3):
    diff = pred - target
    return torch.sqrt(diff * diff).mean(dim=-1)
""",
        thinking_points="Place `eps * eps` inside `sqrt(diff^2 + eps^2)` so the derivative `diff / sqrt(diff^2 + eps^2)` smoothly vanishes at `diff == 0`, then subtract `eps` so loss(0) = 0.",
    )

    # 48. kornia_stable_cauchy_loss
    add(
        kernel_id="kornia_stable_cauchy_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/cauchy.py",
        oss_symbol="cauchy_loss",
        framework="torch",
        fn_name="stable_cauchy_loss",
        title="Overflow-Safe Cauchy Robust Loss",
        spec_desc="Fix overflow in `log(1 + (r/c)^2)` for huge residuals (`|r| ~ 1e80`) using `2 * log(hypot(c, r) / c)` or `log1p((r/c)^2)` with safe large-magnitude scaling.",
        spec_kind="residual_huge",
        shapes=[{"shape": [3, 4]}, {"shape": [2, 3, 5]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_cauchy_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    # BUG: squaring (pred - target)/scale overflows to inf when |r| > 1e154 (or huge scaled values)
    r = (pred - target) / scale
    return (0.5 * scale * scale * torch.log(1.0 + r * r)).mean(dim=-1)
""",
        gold_code="""
import torch

def stable_cauchy_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    r = torch.abs(pred - target) / scale
    # log(1 + r^2) = 2*log(hypot(1, r)) avoids r*r overflow; use smooth logaddexp(0, 2*log(r)) for large r
    large = r > 1e4
    safe_r = torch.where(large, r, torch.ones_like(r))
    small_r = torch.where(large, torch.zeros_like(r), r)
    val = torch.where(large, 2.0 * torch.log(safe_r) + torch.log1p(1.0 / (safe_r * safe_r)), torch.log1p(small_r * small_r))
    return (0.5 * scale * scale * val).mean(dim=-1)
""",
        neg_loop_code="""
import torch
def stable_cauchy_loss(pred, target, scale=1.0):
    pf = pred.reshape(-1, pred.shape[-1]); tf = target.reshape(-1, target.shape[-1])
    return torch.stack([(0.5*scale*scale*2.0*torch.log(torch.hypot(torch.ones_like(pf[i]), (pf[i]-tf[i])/scale))).mean() for i in range(pf.shape[0])]).reshape(pred.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_cauchy_loss(pred, target, scale=1.0):
    r = (pred - target) / scale
    return (0.5 * scale * scale * torch.log1p(r * r)).mean(dim=-1)
""",
        thinking_points="When `|r| ~ 1e80`, `r*r` is `1e160` and backward `2*r/(1+r^2)` overflows `r^2`; branching via `torch.where(r > 1e4, 2*log(r) + log1p(1/r^2), log1p(r^2))` with double-where guarding keeps both forward values and float64 gradients exact and overflow-free.",
    )

    # 49. kornia_stable_welsch_loss
    add(
        kernel_id="kornia_stable_welsch_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/welsch.py",
        oss_symbol="welsch_loss",
        framework="torch",
        fn_name="stable_welsch_loss",
        title="Cancellation-Safe Welsch Loss via expm1",
        spec_desc="Fix catastrophic cancellation in `1 - exp(-0.5*(r/c)^2)` for tiny residuals (`1e-9`) using `-torch.expm1(-0.5*(r/c)^2)` and correct axis reduction.",
        spec_kind="residual_tiny",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        atol=1e-22,
        prompt_code="""
import torch

def stable_welsch_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    # BUG: 1.0 - exp(-u) loses all precision for u ~ 1e-18 (evaluates to exact 0.0) and reduces wrong dim
    u = 0.5 * ((pred - target) / scale) ** 2
    return (1.0 - torch.exp(-u)).mean(dim=0)
""",
        gold_code="""
import torch

def stable_welsch_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    u = 0.5 * ((pred - target) / scale) ** 2
    return (-torch.expm1(-u)).mean(dim=-1)
""",
        neg_loop_code="""
import torch
def stable_welsch_loss(pred, target, scale=1.0):
    pf = pred.reshape(-1, pred.shape[-1]); tf = target.reshape(-1, target.shape[-1])
    return torch.stack([(-torch.expm1(-0.5*((pf[i]-tf[i])/scale)**2)).mean() for i in range(pf.shape[0])]).reshape(pred.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_welsch_loss(pred, target, scale=1.0):
    u = 0.5 * ((pred - target) / scale) ** 2
    return (1.0 - torch.exp(-u)).mean(dim=-1)
""",
        thinking_points="Replace `1 - exp(-u)` with `-torch.expm1(-u)` so tiny residuals (`u ~ 1e-18`) retain full 53-bit precision instead of cancelling to zero, and reduce along `dim=-1`.",
    )

    # 50. kornia_stable_geman_mcclure
    add(
        kernel_id="kornia_stable_geman_mcclure",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/geman_mcclure.py",
        oss_symbol="geman_mcclure_loss",
        framework="torch",
        fn_name="stable_geman_mcclure_loss",
        title="Overflow-Safe Geman-McClure Loss",
        spec_desc="Fix `inf/inf = NaN` in `2 * r^2 / (r^2 + 4*c^2)` for huge residuals (`|r| ~ 1e80`) by rewriting as `2 / (1 + (2*c/r)^2)` for large `|r|`.",
        spec_kind="residual_huge",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_geman_mcclure_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    # BUG: r^2 overflows to inf on huge residuals giving inf/inf = NaN, and wrong dim reduction
    r2 = (pred - target) ** 2
    return (2.0 * r2 / (r2 + 4.0 * scale * scale)).mean(dim=0)
""",
        gold_code="""
import torch

def stable_geman_mcclure_loss(pred: torch.Tensor, target: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    r = torch.abs(pred - target)
    large = r > 1e4 * scale
    safe_big = torch.where(large, r, torch.ones_like(r))
    safe_small = torch.where(large, torch.zeros_like(r), r)
    inv = (2.0 * scale) / safe_big
    val_big = 2.0 / (1.0 + inv * inv)
    r2 = safe_small * safe_small
    val_small = (2.0 * r2) / (r2 + 4.0 * scale * scale)
    return torch.where(large, val_big, val_small).mean(dim=-1)
""",
        neg_loop_code="""
import torch
def stable_geman_mcclure_loss(pred, target, scale=1.0):
    pf = pred.reshape(-1, pred.shape[-1]); tf = target.reshape(-1, target.shape[-1])
    return torch.stack([torch.where(torch.abs(pf[i]-tf[i])>1e4*scale, 2.0/(1.0+(2*scale/torch.where(torch.abs(pf[i]-tf[i])>1e4*scale, pf[i]-tf[i], torch.ones_like(pf[i])))**2), 2*(pf[i]-tf[i])**2/((pf[i]-tf[i])**2+4*scale*scale)).mean() for i in range(pf.shape[0])]).reshape(pred.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_geman_mcclure_loss(pred, target, scale=1.0):
    r2 = (pred - target) ** 2
    return (2.0 * r2 / (r2 + 4.0 * scale * scale)).mean(dim=-1)
""",
        thinking_points="Divide numerator and denominator by `r^2` when `|r| > 1e4 * scale` (`2 / (1 + (2*scale/r)^2)`) with double-`torch.where` guarding so neither forward nor backward sees `inf/inf`.",
    )

    # 51. kornia_stable_dice_loss
    add(
        kernel_id="kornia_stable_dice_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/dice.py",
        oss_symbol="dice_loss",
        framework="torch",
        fn_name="stable_soft_dice_loss",
        title="Stable Soft Dice Loss (Fix Spatial Reduction & Zero-Mask NaN)",
        spec_desc="Compute per-sample per-channel soft Dice loss `1 - (2*sum(p*t) + eps) / (sum(p) + sum(t) + eps)` over spatial dims `(-2, -1)` for `(B, C, H, W) -> (B, C)`.",
        spec_kind="seg_mask",
        shapes=[{"shape": [2, 3, 4, 4]}, {"shape": [1, 2, 5, 3]}, {"shape": [3, 2, 3, 5]}],
        extreme_shape={"shape": [2, 2, 4, 4]},
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def stable_soft_dice_loss(probs: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: 0/0 NaN on empty masks (no eps) and reduces over wrong axes (dim=(0, 1))
    inter = (probs * target).sum(dim=(0, 1))
    denom = probs.sum(dim=(0, 1)) + target.sum(dim=(0, 1))
    return 1.0 - (2.0 * inter) / denom
""",
        gold_code="""
import torch

def stable_soft_dice_loss(probs: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return 1.0 - (2.0 * inter + eps) / (denom + eps)
""",
        neg_loop_code="""
import torch
def stable_soft_dice_loss(probs, target, eps=1e-6):
    return torch.stack([1.0 - (2*(probs[b]*target[b]).sum((-2,-1))+eps)/(probs[b].sum((-2,-1))+target[b].sum((-2,-1))+eps) for b in range(probs.shape[0])])
""",
        neg_buggy_code="""
import torch
def stable_soft_dice_loss(probs, target, eps=1e-6):
    inter = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return 1.0 - (2.0 * inter) / denom
""",
        thinking_points="Reduce over spatial axes `dim=(-2, -1)` and add `eps` to both numerator and denominator so empty masks yield exact `0.0` loss and finite gradients.",
    )

    # 52. kornia_stable_tversky_loss
    add(
        kernel_id="kornia_stable_tversky_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/tversky.py",
        oss_symbol="tversky_loss",
        framework="torch",
        fn_name="stable_tversky_loss",
        title="Stable Soft Tversky Loss",
        spec_desc="Fix zero-mask `0/0` NaN and wrong spatial axis reduction in Tversky loss `1 - (TP + eps) / (TP + alpha*FP + beta*FN + eps)` over `(-2, -1)`.",
        spec_kind="seg_mask",
        shapes=[{"shape": [2, 3, 4, 4]}, {"shape": [1, 2, 5, 4]}, {"shape": [3, 2, 3, 3]}],
        extreme_shape={"shape": [2, 2, 4, 4]},
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def stable_tversky_loss(probs: torch.Tensor, target: torch.Tensor, alpha: float = 0.3, beta: float = 0.7, eps: float = 1e-6) -> torch.Tensor:
    # BUG: missing eps causes 0/0 NaN on empty mask, and wrong reduction dim
    tp = (probs * target).sum(dim=1)
    fp = (probs * (1.0 - target)).sum(dim=1)
    fn = ((1.0 - probs) * target).sum(dim=1)
    return 1.0 - tp / (tp + alpha * fp + beta * fn)
""",
        gold_code="""
import torch

def stable_tversky_loss(probs: torch.Tensor, target: torch.Tensor, alpha: float = 0.3, beta: float = 0.7, eps: float = 1e-6) -> torch.Tensor:
    tp = (probs * target).sum(dim=(-2, -1))
    fp = (probs * (1.0 - target)).sum(dim=(-2, -1))
    fn = ((1.0 - probs) * target).sum(dim=(-2, -1))
    return 1.0 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)
""",
        neg_loop_code="""
import torch
def stable_tversky_loss(probs, target, alpha=0.3, beta=0.7, eps=1e-6):
    return torch.stack([1.0 - ((probs[b]*target[b]).sum((-2,-1))+eps)/((probs[b]*target[b]).sum((-2,-1))+alpha*(probs[b]*(1-target[b])).sum((-2,-1))+beta*((1-probs[b])*target[b]).sum((-2,-1))+eps) for b in range(probs.shape[0])])
""",
        neg_buggy_code="""
import torch
def stable_tversky_loss(probs, target, alpha=0.3, beta=0.7, eps=1e-6):
    tp = (probs * target).sum(dim=(-2, -1))
    fp = (probs * (1.0 - target)).sum(dim=(-2, -1))
    fn = ((1.0 - probs) * target).sum(dim=(-2, -1))
    return 1.0 - tp / (tp + alpha * fp + beta * fn)
""",
        thinking_points="Sum `tp, fp, fn` strictly over spatial dimensions `dim=(-2, -1)` and smooth both numerator and denominator with `+ eps`.",
    )

    # 53. kornia_stable_js_divergence
    add(
        kernel_id="kornia_stable_js_divergence",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/divergence.py",
        oss_symbol="js_div_loss_2d",
        framework="torch",
        fn_name="stable_js_divergence",
        title="Zero-Safe Jensen-Shannon Divergence",
        spec_desc="Fix `0 * log(0)` NaN in Jensen-Shannon divergence `0.5 * KL(p || m) + 0.5 * KL(q || m)` with `m = 0.5*(p + q)` over `dim=-1`.",
        spec_kind="prob_pair",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    # BUG: p=0 or q=0 produces 0 * (-inf) = NaN
    m = 0.5 * (p + q)
    kl_pm = (p * torch.log(p / m)).sum(dim=-1)
    kl_qm = (q * torch.log(q / m)).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)
""",
        gold_code="""
import torch

def stable_js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = 0.5 * (p + q)
    safe_m = torch.where(m > 0.0, m, torch.ones_like(m))
    safe_p = torch.where(p > 0.0, p, torch.ones_like(p))
    safe_q = torch.where(q > 0.0, q, torch.ones_like(q))
    t1 = torch.where(p > 0.0, p * (torch.log(safe_p) - torch.log(safe_m)), torch.zeros_like(p))
    t2 = torch.where(q > 0.0, q * (torch.log(safe_q) - torch.log(safe_m)), torch.zeros_like(q))
    return 0.5 * (t1.sum(dim=-1) + t2.sum(dim=-1))
""",
        neg_loop_code="""
import torch
def stable_js_divergence(p, q):
    pf = p.reshape(-1, p.shape[-1]); qf = q.reshape(-1, q.shape[-1])
    out = []
    for i in range(pf.shape[0]):
        m = 0.5*(pf[i]+qf[i]); sm = torch.where(m>0, m, torch.ones_like(m))
        sp = torch.where(pf[i]>0, pf[i], torch.ones_like(m)); sq = torch.where(qf[i]>0, qf[i], torch.ones_like(m))
        out.append(0.5*(torch.where(pf[i]>0, pf[i]*torch.log(sp/sm), torch.zeros_like(m)).sum() + torch.where(qf[i]>0, qf[i]*torch.log(sq/sm), torch.zeros_like(m)).sum()))
    return torch.stack(out).reshape(p.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_js_divergence(p, q):
    m = 0.5 * (p + q)
    return 0.5 * ((p * torch.log(p / m)).sum(dim=-1) + (q * torch.log(q / m)).sum(dim=-1))
""",
        thinking_points="Use double-`torch.where` guarding (`safe_p`, `safe_q`, `safe_m`) before `torch.log` so exact zero probabilities contribute `0.0` with finite gradients instead of `0 * -inf = NaN`.",
    )

    # 54. kornia_stable_kl_div_logits
    add(
        kernel_id="kornia_stable_kl_div_logits",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/divergence.py",
        oss_symbol="kl_div_loss_2d",
        framework="torch",
        fn_name="stable_kl_from_logits",
        title="Overflow-Safe KL Divergence Between Logits",
        spec_desc="Fix overflow in `KL(softmax(p_logits) || softmax(q_logits))` for extreme logits (+-600) over `dim=-1`.",
        spec_kind="logits_pair",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_kl_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    # BUG: naive exp overflows on logits +-600 and log(p/q) underflows to NaN
    p = torch.exp(p_logits) / torch.exp(p_logits).sum(dim=-1, keepdim=True)
    q = torch.exp(q_logits) / torch.exp(q_logits).sum(dim=-1, keepdim=True)
    return (p * torch.log(p / q)).sum(dim=-1)
""",
        gold_code="""
import torch
import torch.nn.functional as F

def stable_kl_from_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    p = torch.exp(log_p)
    return (p * (log_p - log_q)).sum(dim=-1)
""",
        neg_loop_code="""
import torch, torch.nn.functional as F
def stable_kl_from_logits(p_logits, q_logits):
    pf = p_logits.reshape(-1, p_logits.shape[-1]); qf = q_logits.reshape(-1, q_logits.shape[-1])
    return torch.stack([(torch.exp(F.log_softmax(pf[i], -1))*(F.log_softmax(pf[i], -1)-F.log_softmax(qf[i], -1))).sum() for i in range(pf.shape[0])]).reshape(p_logits.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_kl_from_logits(p_logits, q_logits):
    p = torch.exp(p_logits) / torch.exp(p_logits).sum(dim=-1, keepdim=True)
    q = torch.exp(q_logits) / torch.exp(q_logits).sum(dim=-1, keepdim=True)
    return (p * torch.log(p / q)).sum(dim=-1)
""",
        thinking_points="Compute `log_p = F.log_softmax(p_logits, dim=-1)` and `log_q = F.log_softmax(q_logits, dim=-1)`, then evaluate `(exp(log_p) * (log_p - log_q)).sum(dim=-1)` avoiding both exp overflow and `log(0)`.",
    )

    # 55. kornia_stable_focal_logits
    add(
        kernel_id="kornia_stable_focal_logits",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/losses/focal.py",
        oss_symbol="binary_focal_loss_with_logits",
        framework="torch",
        fn_name="stable_binary_focal_logits",
        title="Overflow-Safe Binary Focal Loss from Logits",
        spec_desc="Fix `log(sigmoid(x))` and `log(1 - sigmoid(x))` `-inf`/NaN overflow on extreme logits (+-500) in binary focal loss `(1 - p_t)^gamma * BCE(x, y)`.",
        spec_kind="logits_targets_bin",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def stable_binary_focal_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    # BUG: log(sigmoid(logits)) produces -inf and 0*(-inf)=NaN at |logits| = 500
    p = 1.0 / (1.0 + torch.exp(-logits))
    loss_pos = -targets * ((1.0 - p) ** gamma) * torch.log(p)
    loss_neg = -(1.0 - targets) * (p ** gamma) * torch.log(1.0 - p)
    return (loss_pos + loss_neg).mean(dim=-1)
""",
        gold_code="""
import torch
import torch.nn.functional as F

def stable_binary_focal_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    log_p = F.logsigmoid(logits)
    log_1mp = F.logsigmoid(-logits)
    loss_pos = -targets * ((1.0 - p) ** gamma) * log_p
    loss_neg = -(1.0 - targets) * (p ** gamma) * log_1mp
    return (loss_pos + loss_neg).mean(dim=-1)
""",
        neg_loop_code="""
import torch, torch.nn.functional as F
def stable_binary_focal_logits(logits, targets, gamma=2.0):
    lf = logits.reshape(-1, logits.shape[-1]); tf = targets.reshape(-1, targets.shape[-1])
    return torch.stack([(-tf[i]*((1-torch.sigmoid(lf[i]))**gamma)*F.logsigmoid(lf[i]) - (1-tf[i])*(torch.sigmoid(lf[i])**gamma)*F.logsigmoid(-lf[i])).mean() for i in range(lf.shape[0])]).reshape(logits.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_binary_focal_logits(logits, targets, gamma=2.0):
    p = torch.sigmoid(logits)
    return (-targets * ((1.0 - p) ** gamma) * torch.log(p) - (1.0 - targets) * (p ** gamma) * torch.log(1.0 - p)).mean(dim=-1)
""",
        thinking_points="Replace `log(sigmoid(x))` with `F.logsigmoid(x)` and `log(1 - sigmoid(x))` with `F.logsigmoid(-x)` so large positive/negative logits never underflow to `log(0) = -inf`.",
    )

    # 56. kornia_stable_quat_normalize
    add(
        kernel_id="kornia_stable_quat_normalize",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/conversions.py",
        oss_symbol="normalize_quaternion",
        framework="torch",
        fn_name="stable_normalize_quaternion",
        title="Gradient-Safe Quaternion Normalization",
        spec_desc="Fix missing `keepdim=True` broadcast bug and zero-quaternion `sqrt(0)` NaN gradient in `q / sqrt(sum(q^2) + eps^2)`.",
        spec_kind="quat",
        shapes=[{"lead": [4]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape={"lead": [2, 3]},
        check_grad=True,
        prompt_code="""
import torch

def stable_normalize_quaternion(q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: missing keepdim breaks rank-polymorphic broadcasting AND sqrt(0) has NaN grad at q=0
    norm = torch.sqrt((q * q).sum(dim=-1))
    return q / (norm + eps)
""",
        gold_code="""
import torch

def stable_normalize_quaternion(q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    norm = torch.sqrt((q * q).sum(dim=-1, keepdim=True) + eps * eps)
    return q / norm
""",
        neg_loop_code="""
import torch
def stable_normalize_quaternion(q, eps=1e-6):
    qf = q.reshape(-1, 4)
    return torch.stack([qf[i] / torch.sqrt((qf[i]*qf[i]).sum() + eps*eps) for i in range(qf.shape[0])]).reshape(q.shape)
""",
        neg_buggy_code="""
import torch
def stable_normalize_quaternion(q, eps=1e-6):
    norm = torch.sqrt((q * q).sum(dim=-1, keepdim=True))
    return q / (norm + eps)
""",
        thinking_points="Keep trailing dim with `keepdim=True` and add `eps * eps` inside `torch.sqrt(...)` so backward derivatives remain smooth and finite at `q == 0`.",
    )

    # 57. kornia_stable_homog_div
    add(
        kernel_id="kornia_stable_homog_div",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/conversions.py",
        oss_symbol="convert_points_from_homogeneous",
        framework="torch",
        fn_name="stable_from_homogeneous",
        title="Sign-Preserving Homogeneous Coordinate Division",
        spec_desc="Fix division-by-zero (`z=0`) and missing singleton broadcast dim when converting homogeneous points (..., D+1) -> (..., D) with `z_safe = where(|z| > eps, z, where(z >= 0, eps, -eps))`.",
        spec_kind="homog_div",
        shapes=[{"shape": [4, 3]}, {"shape": [2, 5, 4]}, {"shape": [3]}],
        extreme_shape={"shape": [2, 4, 3]},
        check_grad=True,
        prompt_code="""
import torch

def stable_from_homogeneous(pts: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: z = pts[..., -1] drops last dim (broadcast error!) and dividing by z=0 yields NaN/Inf
    z = pts[..., -1]
    return pts[..., :-1] / z
""",
        gold_code="""
import torch

def stable_from_homogeneous(pts: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    z = pts[..., -1:]
    sign = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
    z_safe = torch.where(torch.abs(z) > eps, z, sign * eps)
    return pts[..., :-1] / z_safe
""",
        neg_loop_code="""
import torch
def stable_from_homogeneous(pts, eps=1e-6):
    pf = pts.reshape(-1, pts.shape[-1])
    return torch.stack([pf[i, :-1] / (pf[i, -1] if abs(pf[i, -1]) > eps else (eps if pf[i, -1] >= 0 else -eps)) for i in range(pf.shape[0])]).reshape(*pts.shape[:-1], pts.shape[-1]-1)
""",
        neg_buggy_code="""
import torch
def stable_from_homogeneous(pts, eps=1e-6):
    return pts[..., :-1] / pts[..., -1:]
""",
        thinking_points="Slice `z = pts[..., -1:]` to preserve the trailing singleton dim for broadcasting, and guard `|z| <= eps` with a sign-preserving `+-eps` clamp via `torch.where`.",
    )

    # 58. kornia_stable_cosine_dist_3d
    add(
        kernel_id="kornia_stable_cosine_dist_3d",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="kornia/kornia",
        oss_file="kornia/geometry/linalg.py",
        oss_symbol="vector_normalize",
        framework="torch",
        fn_name="stable_cosine_distance",
        title="Gradient-Safe Batched Cosine Distance",
        spec_desc="Fix zero-vector `sqrt(0)` NaN grad and wrong broadcast axis in cosine distance `1 - (u.v) / (sqrt(||u||^2 + eps^2) * sqrt(||v||^2 + eps^2))`.",
        spec_kind="vec3_pair",
        shapes=[{"lead": [4]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape={"lead": [2, 3]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_cosine_distance(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: wrong reduction axis dim=0 and unguarded sqrt(0)
    dot = (u * v).sum(dim=0)
    nu = torch.sqrt((u * u).sum(dim=0))
    nv = torch.sqrt((v * v).sum(dim=0))
    return 1.0 - dot / (nu * nv)
""",
        gold_code="""
import torch

def stable_cosine_distance(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dot = (u * v).sum(dim=-1)
    nu = torch.sqrt((u * u).sum(dim=-1) + eps * eps)
    nv = torch.sqrt((v * v).sum(dim=-1) + eps * eps)
    return 1.0 - dot / (nu * nv)
""",
        neg_loop_code="""
import torch
def stable_cosine_distance(u, v, eps=1e-6):
    uf = u.reshape(-1, u.shape[-1]); vf = v.reshape(-1, v.shape[-1])
    return torch.stack([1.0 - (uf[i]*vf[i]).sum()/(torch.sqrt((uf[i]**2).sum()+eps*eps)*torch.sqrt((vf[i]**2).sum()+eps*eps)) for i in range(uf.shape[0])]).reshape(u.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_cosine_distance(u, v, eps=1e-6):
    dot = (u * v).sum(dim=-1)
    nu = torch.sqrt((u * u).sum(dim=-1))
    nv = torch.sqrt((v * v).sum(dim=-1))
    return 1.0 - dot / (nu * nv)
""",
        thinking_points="Reduce along feature axis `dim=-1` and include `+ eps * eps` inside both `sqrt(...)` norms so colinear and zero-norm inputs stay smooth and finite.",
    )

    # 59. torchvision_stable_sigmoid_focal
    add(
        kernel_id="torchvision_stable_sigmoid_focal",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/focal_loss.py",
        oss_symbol="sigmoid_focal_loss",
        framework="torch",
        fn_name="stable_alpha_sigmoid_focal",
        title="Overflow-Safe Alpha-Balanced Sigmoid Focal Loss",
        spec_desc="Fix overflow/NaN on extreme logits (+-500) in torchvision's alpha-balanced sigmoid focal loss using `F.binary_cross_entropy_with_logits`.",
        spec_kind="logits_targets_bin",
        shapes=[{"shape": [3, 4]}, {"shape": [2, 3, 5]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def stable_alpha_sigmoid_focal(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    # BUG: log(p) and log(1-p) produce -inf -> NaN on large |logits| = 500
    p = torch.sigmoid(logits)
    ce = -(targets * torch.log(p) + (1.0 - targets) * torch.log(1.0 - p))
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * ((1.0 - p_t) ** gamma) * ce).mean(dim=-1)
""",
        gold_code="""
import torch
import torch.nn.functional as F

def stable_alpha_sigmoid_focal(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * ((1.0 - p_t) ** gamma) * ce).mean(dim=-1)
""",
        neg_loop_code="""
import torch, torch.nn.functional as F
def stable_alpha_sigmoid_focal(logits, targets, alpha=0.25, gamma=2.0):
    lf = logits.reshape(-1, logits.shape[-1]); tf = targets.reshape(-1, targets.shape[-1])
    return torch.stack([((alpha*tf[i]+(1-alpha)*(1-tf[i]))*((1-(torch.sigmoid(lf[i])*tf[i]+(1-torch.sigmoid(lf[i]))*(1-tf[i])))**gamma)*F.binary_cross_entropy_with_logits(lf[i], tf[i], reduction="none")).mean() for i in range(lf.shape[0])]).reshape(logits.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_alpha_sigmoid_focal(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = -(targets * torch.log(p) + (1.0 - targets) * torch.log(1.0 - p))
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * ((1.0 - p_t) ** gamma) * ce).mean(dim=-1)
""",
        thinking_points="Replace explicit `-(t*log(p) + (1-t)*log(1-p))` with `F.binary_cross_entropy_with_logits(logits, targets, reduction='none')`, which uses the stable `max(x,0) - x*y + log1p(exp(-|x|))` identity.",
    )

    # 60. torchvision_stable_giou_loss
    add(
        kernel_id="torchvision_stable_giou_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/giou_loss.py",
        oss_symbol="generalized_box_iou_loss",
        framework="torch",
        fn_name="stable_giou_loss",
        title="Degenerate-Box-Safe Generalized IoU Loss",
        spec_desc="Fix `0/0` NaN on degenerate zero-area boxes in elementwise GIoU loss `1 - (inter/(union+eps) - (c_area - union)/(c_area + eps))`.",
        spec_kind="boxes_elem",
        shapes=[{"shape": [4]}, {"shape": [2, 5]}, {"shape": [2, 2, 3]}],
        extreme_shape={"shape": [2, 3]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_giou_loss(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    # BUG: zero-area boxes cause union=0 and c_area=0 -> 0/0 NaN!
    lt = torch.maximum(b1[..., :2], b2[..., :2])
    rb = torch.minimum(b1[..., 2:], b2[..., 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    a1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    a2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    union = a1 + a2 - inter
    lti = torch.minimum(b1[..., :2], b2[..., :2])
    rbi = torch.maximum(b1[..., 2:], b2[..., 2:])
    whi = torch.clamp(rbi - lti, min=0.0)
    c_area = whi[..., 0] * whi[..., 1]
    return 1.0 - (inter / union - (c_area - union) / c_area)
""",
        gold_code="""
import torch

def stable_giou_loss(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    lt = torch.maximum(b1[..., :2], b2[..., :2])
    rb = torch.minimum(b1[..., 2:], b2[..., 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    a1 = torch.clamp(b1[..., 2] - b1[..., 0], min=0.0) * torch.clamp(b1[..., 3] - b1[..., 1], min=0.0)
    a2 = torch.clamp(b2[..., 2] - b2[..., 0], min=0.0) * torch.clamp(b2[..., 3] - b2[..., 1], min=0.0)
    union = a1 + a2 - inter + eps
    lti = torch.minimum(b1[..., :2], b2[..., :2])
    rbi = torch.maximum(b1[..., 2:], b2[..., 2:])
    whi = torch.clamp(rbi - lti, min=0.0)
    c_area = whi[..., 0] * whi[..., 1] + eps
    giou = inter / union - (c_area - union) / c_area
    return 1.0 - giou
""",
        neg_loop_code="""
import torch
def stable_giou_loss(b1, b2, eps=1e-7):
    f1 = b1.reshape(-1, 4); f2 = b2.reshape(-1, 4)
    out = []
    for i in range(f1.shape[0]):
        wh = torch.clamp(torch.minimum(f1[i,2:],f2[i,2:]) - torch.maximum(f1[i,:2],f2[i,:2]), min=0.0)
        inter = wh[0]*wh[1]
        u = torch.clamp(f1[i,2]-f1[i,0],min=0.0)*torch.clamp(f1[i,3]-f1[i,1],min=0.0)+torch.clamp(f2[i,2]-f2[i,0],min=0.0)*torch.clamp(f2[i,3]-f2[i,1],min=0.0)-inter+eps
        whi = torch.clamp(torch.maximum(f1[i,2:],f2[i,2:]) - torch.minimum(f1[i,:2],f2[i,:2]), min=0.0)
        ca = whi[0]*whi[1]+eps
        out.append(1.0 - (inter/u - (ca-u)/ca))
    return torch.stack(out).reshape(b1.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_giou_loss(b1, b2, eps=1e-7):
    lt = torch.maximum(b1[..., :2], b2[..., :2]); rb = torch.minimum(b1[..., 2:], b2[..., 2:])
    inter = torch.clamp(rb - lt, min=0.0).prod(dim=-1)
    union = (b1[...,2]-b1[...,0])*(b1[...,3]-b1[...,1]) + (b2[...,2]-b2[...,0])*(b2[...,3]-b2[...,1]) - inter
    c_area = torch.clamp(torch.maximum(b1[..., 2:], b2[..., 2:]) - torch.minimum(b1[..., :2], b2[..., :2]), min=0.0).prod(dim=-1)
    return 1.0 - (inter / union - (c_area - union) / c_area)
""",
        thinking_points="Clamp box widths/heights non-negative and add `+ eps` to both `union` and `c_area` denominators so degenerate zero-area boxes yield finite loss and finite gradients.",
    )

    # 61. torchvision_stable_diou_loss
    add(
        kernel_id="torchvision_stable_diou_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/diou_loss.py",
        oss_symbol="distance_box_iou_loss",
        framework="torch",
        fn_name="stable_diou_loss",
        title="Degenerate-Box-Safe Distance IoU Loss",
        spec_desc="Fix `0/0` NaN on coincident zero-area boxes (`c2=0, union=0`) in elementwise DIoU loss `1 - (inter/(union+eps) - d2/(c2+eps))`.",
        spec_kind="boxes_elem",
        shapes=[{"shape": [4]}, {"shape": [2, 5]}, {"shape": [2, 2, 3]}],
        extreme_shape={"shape": [2, 3]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_diou_loss(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    # BUG: zero enclosing diagonal c2=0 and union=0 produce 0/0 NaN!
    lt = torch.maximum(b1[..., :2], b2[..., :2])
    rb = torch.minimum(b1[..., 2:], b2[..., 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1]) + (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1]) - inter
    whi = torch.clamp(torch.maximum(b1[..., 2:], b2[..., 2:]) - torch.minimum(b1[..., :2], b2[..., :2]), min=0.0)
    c2 = whi[..., 0] ** 2 + whi[..., 1] ** 2
    d2 = ((0.5 * (b1[..., :2] + b1[..., 2:]) - 0.5 * (b2[..., :2] + b2[..., 2:])) ** 2).sum(dim=-1)
    return 1.0 - (inter / union - d2 / c2)
""",
        gold_code="""
import torch

def stable_diou_loss(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    lt = torch.maximum(b1[..., :2], b2[..., :2])
    rb = torch.minimum(b1[..., 2:], b2[..., 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    a1 = torch.clamp(b1[..., 2] - b1[..., 0], min=0.0) * torch.clamp(b1[..., 3] - b1[..., 1], min=0.0)
    a2 = torch.clamp(b2[..., 2] - b2[..., 0], min=0.0) * torch.clamp(b2[..., 3] - b2[..., 1], min=0.0)
    union = a1 + a2 - inter + eps
    whi = torch.clamp(torch.maximum(b1[..., 2:], b2[..., 2:]) - torch.minimum(b1[..., :2], b2[..., :2]), min=0.0)
    c2 = whi[..., 0] ** 2 + whi[..., 1] ** 2 + eps
    c1_pt = 0.5 * (b1[..., :2] + b1[..., 2:])
    c2_pt = 0.5 * (b2[..., :2] + b2[..., 2:])
    d2 = ((c1_pt - c2_pt) ** 2).sum(dim=-1)
    return 1.0 - (inter / union - d2 / c2)
""",
        neg_loop_code="""
import torch
def stable_diou_loss(b1, b2, eps=1e-7):
    f1=b1.reshape(-1,4); f2=b2.reshape(-1,4); out=[]
    for i in range(f1.shape[0]):
        inter=torch.clamp(torch.minimum(f1[i,2:],f2[i,2:])-torch.maximum(f1[i,:2],f2[i,:2]),min=0.0).prod()
        u=torch.clamp(f1[i,2]-f1[i,0],min=0.0)*torch.clamp(f1[i,3]-f1[i,1],min=0.0)+torch.clamp(f2[i,2]-f2[i,0],min=0.0)*torch.clamp(f2[i,3]-f2[i,1],min=0.0)-inter+eps
        c2=(torch.clamp(torch.maximum(f1[i,2:],f2[i,2:])-torch.minimum(f1[i,:2],f2[i,:2]),min=0.0)**2).sum()+eps
        d2=((0.5*(f1[i,:2]+f1[i,2:])-0.5*(f2[i,:2]+f2[i,2:]))**2).sum()
        out.append(1.0-(inter/u - d2/c2))
    return torch.stack(out).reshape(b1.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_diou_loss(b1, b2, eps=1e-7):
    lt = torch.maximum(b1[..., :2], b2[..., :2]); rb = torch.minimum(b1[..., 2:], b2[..., 2:])
    inter = torch.clamp(rb - lt, min=0.0).prod(dim=-1)
    union = (b1[...,2]-b1[...,0])*(b1[...,3]-b1[...,1]) + (b2[...,2]-b2[...,0])*(b2[...,3]-b2[...,1]) - inter
    c2 = (torch.clamp(torch.maximum(b1[..., 2:], b2[..., 2:]) - torch.minimum(b1[..., :2], b2[..., :2]), min=0.0) ** 2).sum(dim=-1)
    d2 = ((0.5*(b1[...,:2]+b1[...,2:]) - 0.5*(b2[...,:2]+b2[...,2:])) ** 2).sum(dim=-1)
    return 1.0 - (inter / union - d2 / c2)
""",
        thinking_points="Stabilize both `union + eps` and enclosing squared diagonal `c2 + eps` so degenerate zero-area boxes never divide by zero.",
    )

    # 62. torchvision_stable_ciou_loss
    add(
        kernel_id="torchvision_stable_ciou_loss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="pytorch/vision",
        oss_file="torchvision/ops/ciou_loss.py",
        oss_symbol="complete_box_iou_loss",
        framework="torch",
        fn_name="stable_ciou_loss",
        title="Degenerate-Safe Complete Box IoU Loss (CIoU)",
        spec_desc="Fix `atan(w / 0)` and `0/0` NaNs on zero-height/zero-area boxes in Complete IoU loss using `atan2(w, h + eps)` and `+ eps` denominator guards.",
        spec_kind="boxes_elem",
        shapes=[{"shape": [4]}, {"shape": [2, 4]}, {"shape": [2, 2, 3]}],
        extreme_shape={"shape": [2, 3]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import math
import torch

def stable_ciou_loss(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    # BUG: w/h divides by zero on flat boxes, union=0 and c2=0 produce NaN
    inter = torch.clamp(torch.minimum(b1[..., 2:], b2[..., 2:]) - torch.maximum(b1[..., :2], b2[..., :2]), min=0.0).prod(dim=-1)
    w1, h1 = b1[..., 2] - b1[..., 0], b1[..., 3] - b1[..., 1]
    w2, h2 = b2[..., 2] - b2[..., 0], b2[..., 3] - b2[..., 1]
    union = w1 * h1 + w2 * h2 - inter
    iou = inter / union
    c2 = (torch.clamp(torch.maximum(b1[..., 2:], b2[..., 2:]) - torch.minimum(b1[..., :2], b2[..., :2]), min=0.0) ** 2).sum(dim=-1)
    d2 = ((0.5 * (b1[..., :2] + b1[..., 2:]) - 0.5 * (b2[..., :2] + b2[..., 2:])) ** 2).sum(dim=-1)
    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    alpha = v / (1.0 - iou + v)
    return 1.0 - iou + d2 / c2 + alpha * v
""",
        gold_code="""
import math
import torch

def stable_ciou_loss(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    lt = torch.maximum(b1[..., :2], b2[..., :2])
    rb = torch.minimum(b1[..., 2:], b2[..., 2:])
    wh = torch.clamp(rb - lt, min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    w1 = torch.clamp(b1[..., 2] - b1[..., 0], min=0.0)
    h1 = torch.clamp(b1[..., 3] - b1[..., 1], min=0.0)
    w2 = torch.clamp(b2[..., 2] - b2[..., 0], min=0.0)
    h2 = torch.clamp(b2[..., 3] - b2[..., 1], min=0.0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    whi = torch.clamp(torch.maximum(b1[..., 2:], b2[..., 2:]) - torch.minimum(b1[..., :2], b2[..., :2]), min=0.0)
    c2 = whi[..., 0] ** 2 + whi[..., 1] ** 2 + eps
    d2 = ((0.5 * (b1[..., :2] + b1[..., 2:]) - 0.5 * (b2[..., :2] + b2[..., 2:])) ** 2).sum(dim=-1)
    v = (4.0 / (math.pi ** 2)) * (torch.atan2(w2, h2 + eps) - torch.atan2(w1, h1 + eps)) ** 2
    alpha = v / (1.0 - iou + v + eps)
    return 1.0 - iou + d2 / c2 + alpha * v
""",
        neg_loop_code="""
import math, torch
def stable_ciou_loss(b1, b2, eps=1e-7):
    f1=b1.reshape(-1,4); f2=b2.reshape(-1,4); out=[]
    for i in range(f1.shape[0]):
        inter=torch.clamp(torch.minimum(f1[i,2:],f2[i,2:])-torch.maximum(f1[i,:2],f2[i,:2]),min=0.0).prod()
        w1,h1=torch.clamp(f1[i,2]-f1[i,0],min=0.0),torch.clamp(f1[i,3]-f1[i,1],min=0.0)
        w2,h2=torch.clamp(f2[i,2]-f2[i,0],min=0.0),torch.clamp(f2[i,3]-f2[i,1],min=0.0)
        u=w1*h1+w2*h2-inter+eps; iou=inter/u
        c2=(torch.clamp(torch.maximum(f1[i,2:],f2[i,2:])-torch.minimum(f1[i,:2],f2[i,:2]),min=0.0)**2).sum()+eps
        d2=((0.5*(f1[i,:2]+f1[i,2:])-0.5*(f2[i,:2]+f2[i,2:]))**2).sum()
        v=(4.0/(math.pi**2))*(torch.atan2(w2,h2+eps)-torch.atan2(w1,h1+eps))**2
        out.append(1.0-iou+d2/c2+(v/(1.0-iou+v+eps))*v)
    return torch.stack(out).reshape(b1.shape[:-1])
""",
        neg_buggy_code="""
import math, torch
def stable_ciou_loss(b1, b2, eps=1e-7):
    inter = torch.clamp(torch.minimum(b1[..., 2:], b2[..., 2:]) - torch.maximum(b1[..., :2], b2[..., :2]), min=0.0).prod(dim=-1)
    w1, h1 = b1[..., 2] - b1[..., 0], b1[..., 3] - b1[..., 1]
    w2, h2 = b2[..., 2] - b2[..., 0], b2[..., 3] - b2[..., 1]
    union = w1 * h1 + w2 * h2 - inter
    iou = inter / union
    c2 = (torch.clamp(torch.maximum(b1[..., 2:], b2[..., 2:]) - torch.minimum(b1[..., :2], b2[..., :2]), min=0.0) ** 2).sum(dim=-1)
    d2 = ((0.5 * (b1[..., :2] + b1[..., 2:]) - 0.5 * (b2[..., :2] + b2[..., 2:])) ** 2).sum(dim=-1)
    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    return 1.0 - iou + d2 / c2 + (v / (1.0 - iou + v)) * v
""",
        thinking_points="Replace `atan(w / h)` with `atan2(w, h + eps)` and add `+ eps` to `union`, `c2`, and `1 - iou + v` so zero-width/zero-height boxes remain differentiable and NaN-free.",
    )

    # 63. skimage_stable_ssim_contrast
    add(
        kernel_id="skimage_stable_ssim_contrast",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/metrics/_structural_similarity.py",
        oss_symbol="structural_similarity",
        framework="torch",
        fn_name="stable_ssim_contrast_structure",
        title="Cancellation-Safe SSIM Contrast-Structure Term",
        spec_desc="Fix catastrophic cancellation in naive `E[x^2] - E[x]^2` and `E[xy] - E[x]E[y]` when images have a large DC offset (`1e6 + noise`), computing `(2*cov + c2) / (var_x + var_y + c2)` over `(-2, -1)`.",
        spec_kind="bchw_pair_same",
        shapes=[{"b": 2, "c": 2, "h": 4, "w": 4}, {"b": 1, "c": 3, "h": 5, "w": 3}, {"b": 2, "c": 1, "h": 3, "w": 5}],
        extreme_shape={"b": 2, "c": 2, "h": 4, "w": 4},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_ssim_contrast_structure(x: torch.Tensor, y: torch.Tensor, c2: float = 0.0009) -> torch.Tensor:
    # BUG: E[x^2] - E[x]^2 loses all precision when x, y ~ 1e6 + noise!
    mx = x.mean(dim=(-2, -1))
    my = y.mean(dim=(-2, -1))
    vx = (x * x).mean(dim=(-2, -1)) - mx * mx
    vy = (y * y).mean(dim=(-2, -1)) - my * my
    cxy = (x * y).mean(dim=(-2, -1)) - mx * my
    return (2.0 * cxy + c2) / (vx + vy + c2)
""",
        gold_code="""
import torch

def stable_ssim_contrast_structure(x: torch.Tensor, y: torch.Tensor, c2: float = 0.0009) -> torch.Tensor:
    dx = x - x.mean(dim=(-2, -1), keepdim=True)
    dy = y - y.mean(dim=(-2, -1), keepdim=True)
    vx = (dx * dx).mean(dim=(-2, -1))
    vy = (dy * dy).mean(dim=(-2, -1))
    cxy = (dx * dy).mean(dim=(-2, -1))
    return (2.0 * cxy + c2) / (vx + vy + c2)
""",
        neg_loop_code="""
import torch
def stable_ssim_contrast_structure(x, y, c2=0.0009):
    xf = x.reshape(-1, *x.shape[-2:]); yf = y.reshape(-1, *y.shape[-2:])
    out = []
    for i in range(xf.shape[0]):
        dx = xf[i] - xf[i].mean(); dy = yf[i] - yf[i].mean()
        out.append((2.0*(dx*dy).mean() + c2)/((dx*dx).mean() + (dy*dy).mean() + c2))
    return torch.stack(out).reshape(x.shape[:-2])
""",
        neg_buggy_code="""
import torch
def stable_ssim_contrast_structure(x, y, c2=0.0009):
    mx = x.mean(dim=(-2, -1)); my = y.mean(dim=(-2, -1))
    vx = (x * x).mean(dim=(-2, -1)) - mx * mx
    vy = (y * y).mean(dim=(-2, -1)) - my * my
    cxy = (x * y).mean(dim=(-2, -1)) - mx * my
    return (2.0 * cxy + c2) / (vx + vy + c2)
""",
        thinking_points="Center `dx = x - x.mean((-2,-1), keepdim=True)` and `dy = y - y.mean((-2,-1), keepdim=True)` before multiplying so large constant DC offsets cancel exactly without precision loss.",
    )

    # 64. skimage_stable_cosine_sim_patch
    add(
        kernel_id="skimage_stable_cosine_sim_patch",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/feature/template.py",
        oss_symbol="match_template",
        framework="torch",
        fn_name="stable_zncc_patch",
        title="Cancellation- & Zero-Safe Normalized Cross-Correlation",
        spec_desc="Fix catastrophic cancellation and zero-variance `sqrt(0)` NaN gradient in patch Zero-Mean Normalized Cross-Correlation over `(-2, -1)`.",
        spec_kind="bchw_pair_same",
        shapes=[{"b": 2, "c": 2, "h": 4, "w": 4}, {"b": 1, "c": 2, "h": 5, "w": 4}, {"b": 2, "c": 3, "h": 3, "w": 3}],
        extreme_shape={"b": 2, "c": 2, "h": 4, "w": 4},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_zncc_patch(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: uncentered E[xy]-E[x]E[y] cancels on 1e6 DC offset and sqrt(0) gives NaN grad
    mx, my = x.mean(dim=(-2, -1)), y.mean(dim=(-2, -1))
    vx = (x * x).mean(dim=(-2, -1)) - mx * mx
    vy = (y * y).mean(dim=(-2, -1)) - my * my
    cov = (x * y).mean(dim=(-2, -1)) - mx * my
    return cov / torch.sqrt(vx * vy)
""",
        gold_code="""
import torch

def stable_zncc_patch(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dx = x - x.mean(dim=(-2, -1), keepdim=True)
    dy = y - y.mean(dim=(-2, -1), keepdim=True)
    num = (dx * dy).sum(dim=(-2, -1))
    nx = torch.sqrt((dx * dx).sum(dim=(-2, -1)) + eps * eps)
    ny = torch.sqrt((dy * dy).sum(dim=(-2, -1)) + eps * eps)
    return num / (nx * ny)
""",
        neg_loop_code="""
import torch
def stable_zncc_patch(x, y, eps=1e-6):
    xf = x.reshape(-1, *x.shape[-2:]); yf = y.reshape(-1, *y.shape[-2:])
    out = []
    for i in range(xf.shape[0]):
        dx = xf[i]-xf[i].mean(); dy = yf[i]-yf[i].mean()
        out.append((dx*dy).sum() / (torch.sqrt((dx*dx).sum()+eps*eps)*torch.sqrt((dy*dy).sum()+eps*eps)))
    return torch.stack(out).reshape(x.shape[:-2])
""",
        neg_buggy_code="""
import torch
def stable_zncc_patch(x, y, eps=1e-6):
    mx, my = x.mean(dim=(-2, -1)), y.mean(dim=(-2, -1))
    vx = (x * x).mean(dim=(-2, -1)) - mx * mx
    vy = (y * y).mean(dim=(-2, -1)) - my * my
    cov = (x * y).mean(dim=(-2, -1)) - mx * my
    return cov / torch.sqrt(torch.clamp(vx * vy, min=0.0) + eps * eps)
""",
        thinking_points="Subtract spatial means with `keepdim=True` first so large constant offsets cancel exactly, then compute `(dx*dy).sum / (sqrt(sum(dx^2)+eps^2) * sqrt(sum(dy^2)+eps^2))`.",
    )

    # 65. skimage_stable_log_gabor_resp
    add(
        kernel_id="skimage_stable_log_gabor_resp",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="scikit-image/scikit-image",
        oss_file="src/skimage/filters/_gabor.py",
        oss_symbol="gabor",
        framework="torch",
        fn_name="stable_complex_magnitude",
        title="Gradient-Safe Complex Gabor Response Magnitude",
        spec_desc="Fix `sqrt(re^2 + im^2)` NaN gradient at `(0, 0)` using `sqrt(re^2 + im^2 + eps^2)`.",
        spec_kind="complex_pair",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 4, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_complex_magnitude(real: torch.Tensor, imag: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: sqrt(0) has infinite derivative -> NaN gradient when real == imag == 0
    return torch.sqrt(real * real + imag * imag)
""",
        gold_code="""
import torch

def stable_complex_magnitude(real: torch.Tensor, imag: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt(real * real + imag * imag + eps * eps)
""",
        neg_loop_code="""
import torch
def stable_complex_magnitude(real, imag, eps=1e-6):
    rf = real.reshape(-1); imf = imag.reshape(-1)
    return torch.stack([torch.sqrt(rf[i]*rf[i] + imf[i]*imf[i] + eps*eps) for i in range(rf.shape[0])]).reshape(real.shape)
""",
        neg_buggy_code="""
import torch
def stable_complex_magnitude(real, imag, eps=1e-6):
    return torch.sqrt(real * real + imag * imag) + eps
""",
        thinking_points="Adding `eps * eps` *inside* `torch.sqrt(real*real + imag*imag + eps*eps)` guarantees bounded derivatives `real / r` and `imag / r` at `(0, 0)`.",
    )

    # 66. statsmodels_stable_logit_bce
    add(
        kernel_id="statsmodels_stable_logit_bce",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/stats/gof.py",
        oss_symbol="gof_chisquare_discrete",
        framework="torch",
        fn_name="stable_logistic_nll",
        title="Overflow-Safe Logistic Regression Negative Log-Likelihood",
        spec_desc="Fix overflow/NaN in `-(y*log(sig(x)) + (1-y)*log(1-sig(x)))` for extreme logits `|x| ~ 500` via `clamp(x, min=0) - x*y + log1p(exp(-|x|))`.",
        spec_kind="logits_targets_bin",
        shapes=[{"shape": [4, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 5]},
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def stable_logistic_nll(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # BUG: log(sigmoid(logits)) overflows/underflows to -inf/NaN at |logits| = 500
    p = 1.0 / (1.0 + torch.exp(-logits))
    return -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p)).mean(dim=-1)
""",
        gold_code="""
import torch

def stable_logistic_nll(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    nll = torch.clamp(logits, min=0.0) - logits * y + torch.log1p(torch.exp(-torch.abs(logits)))
    return nll.mean(dim=-1)
""",
        neg_loop_code="""
import torch
def stable_logistic_nll(logits, y):
    lf = logits.reshape(-1, logits.shape[-1]); yf = y.reshape(-1, y.shape[-1])
    return torch.stack([(torch.clamp(lf[i],min=0.0)-lf[i]*yf[i]+torch.log1p(torch.exp(-torch.abs(lf[i])))).mean() for i in range(lf.shape[0])]).reshape(logits.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_logistic_nll(logits, y):
    p = 1.0 / (1.0 + torch.exp(-logits))
    return -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p)).mean(dim=-1)
""",
        thinking_points="Algebraically rewrite `-y*log(sig(x)) - (1-y)*log(1-sig(x))` as `max(x, 0) - x*y + log1p(exp(-|x|))`, where `exp(-|x|) <= 1` for all real `x`.",
    )

    # 67. statsmodels_stable_log_lik_gauss
    add(
        kernel_id="statsmodels_stable_log_lik_gauss",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/stats/covariance.py",
        oss_symbol="cov_hc0",
        framework="torch",
        fn_name="stable_spd_logdet",
        title="Overflow-Safe Batched SPD Log-Determinant via Cholesky",
        spec_desc="Fix `log(det(Sigma))` overflow (`det(1e60 * I_5) = 1e300 -> inf`) for batched SPD matrices `(..., D, D)` using Cholesky `2 * sum(log(diag(L)))`.",
        spec_kind="spd",
        shapes=[{"lead": [3], "d": 4}, {"lead": [2, 2], "d": 3}, {"lead": [], "d": 5}],
        extreme_shape={"lead": [2], "d": 6},
        check_grad=True,
        prompt_code="""
import torch

def stable_spd_logdet(sigma: torch.Tensor) -> torch.Tensor:
    # BUG: det(sigma) overflows float64 to +inf when scale is 1e60 and D=6 (det ~ 1e360)
    return torch.log(torch.linalg.det(sigma))
""",
        gold_code="""
import torch

def stable_spd_logdet(sigma: torch.Tensor) -> torch.Tensor:
    _, logabsdet = torch.linalg.slogdet(sigma)
    return logabsdet
""",
        neg_loop_code="""
import torch
def stable_spd_logdet(sigma):
    sf = sigma.reshape(-1, sigma.shape[-1], sigma.shape[-1])
    return torch.stack([torch.linalg.slogdet(sf[i])[1] for i in range(sf.shape[0])]).reshape(sigma.shape[:-2])
""",
        neg_buggy_code="""
import torch
def stable_spd_logdet(sigma):
    return torch.log(torch.linalg.det(sigma))
""",
        thinking_points="Compute `_, logabsdet = torch.linalg.slogdet(sigma)` (LU-based log-determinant) so determinants exceeding `1e308` never overflow float64 and backward gradients stay exact with respect to all matrix entries.",
    )

    # 68. statsmodels_stable_softmax_ce
    add(
        kernel_id="statsmodels_stable_softmax_ce",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/stats/contingency_tables.py",
        oss_symbol="SquareTable",
        framework="torch",
        fn_name="stable_soft_cross_entropy",
        title="Overflow-Safe Soft-Target Cross-Entropy",
        spec_desc="Fix overflow on extreme logits (+-700) and wrong reduction axis in `-sum(targets * log_softmax(logits, dim=-1), dim=-1)`.",
        spec_kind="logits_targets_prob",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def stable_soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # BUG: exp(logits) overflows at +-700 and reduces wrong dim=0
    p = torch.exp(logits) / torch.exp(logits).sum(dim=0, keepdim=True)
    return -(targets * torch.log(p)).sum(dim=0)
""",
        gold_code="""
import torch
import torch.nn.functional as F

def stable_soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1)
""",
        neg_loop_code="""
import torch, torch.nn.functional as F
def stable_soft_cross_entropy(logits, targets):
    lf = logits.reshape(-1, logits.shape[-1]); tf = targets.reshape(-1, targets.shape[-1])
    return torch.stack([-(tf[i] * F.log_softmax(lf[i], dim=-1)).sum() for i in range(lf.shape[0])]).reshape(logits.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_soft_cross_entropy(logits, targets):
    p = torch.exp(logits) / torch.exp(logits).sum(dim=-1, keepdim=True)
    return -(targets * torch.log(p)).sum(dim=-1)
""",
        thinking_points="Use `F.log_softmax(logits, dim=-1)` (max-shifted in log space) and contract against soft probabilities along `dim=-1`.",
    )

    # 69. statsmodels_stable_weighted_var
    add(
        kernel_id="statsmodels_stable_weighted_var",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/stats/weightstats.py",
        oss_symbol="DescrStatsW",
        framework="torch",
        fn_name="stable_weighted_variance",
        title="Cancellation-Safe Batched Weighted Variance",
        spec_desc="Fix catastrophic cancellation in `sum(w*x^2)/sum(w) - mean_w^2` for large constant offset `1e7 + noise` using two-pass centered `sum(w * (x - mu)^2) / sum(w)` over `dim=-1`.",
        spec_kind="weighted_var",
        shapes=[{"shape": [3, 6]}, {"shape": [2, 3, 5]}, {"shape": [8]}],
        extreme_shape={"shape": [2, 6]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_weighted_variance(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # BUG: one-pass sum(w*x^2)/W - mu^2 loses all digits when x ~ 1e7 + noise!
    wsum = w.sum(dim=-1)
    mu = (w * x).sum(dim=-1) / wsum
    return (w * x * x).sum(dim=-1) / wsum - mu * mu
""",
        gold_code="""
import torch

def stable_weighted_variance(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    wsum = w.sum(dim=-1, keepdim=True)
    mu = (w * x).sum(dim=-1, keepdim=True) / wsum
    diff = x - mu
    return (w * diff * diff).sum(dim=-1) / wsum.squeeze(-1)
""",
        neg_loop_code="""
import torch
def stable_weighted_variance(x, w):
    xf = x.reshape(-1, x.shape[-1]); wf = w.reshape(-1, w.shape[-1])
    return torch.stack([(wf[i]*((xf[i]-(wf[i]*xf[i]).sum()/wf[i].sum())**2)).sum()/wf[i].sum() for i in range(xf.shape[0])]).reshape(x.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_weighted_variance(x, w):
    wsum = w.sum(dim=-1)
    mu = (w * x).sum(dim=-1) / wsum
    return (w * x * x).sum(dim=-1) / wsum - mu * mu
""",
        thinking_points="Compute `mu` with `keepdim=True`, subtract `diff = x - mu` before squaring so `1e7` offsets cancel exactly, then return `(w * diff^2).sum(-1) / wsum`.",
    )

    # 70. statsmodels_stable_ridge_solve
    add(
        kernel_id="statsmodels_stable_ridge_solve",
        split="train",
        submode="stability_broadcast_gradfix",
        oss_repo="statsmodels/statsmodels",
        oss_file="statsmodels/regression/linear_model.py",
        oss_symbol="OLS",
        framework="torch",
        fn_name="stable_batched_ridge_solve",
        title="Batched Ridge Regression (Fix Scalar-vs-Identity Broadcast Bug)",
        spec_desc="Fix the subtle broadcast bug `xtx + lam` (which adds `lam` to ALL entries of `X^T X` instead of ONLY the diagonal `lam * I`) for X:(..., N, D), y:(..., N).",
        spec_kind="ridge",
        shapes=[{"lead": [2], "n": 8, "d": 4, "lam": 1.5}, {"lead": [2, 2], "n": 6, "d": 3, "lam": 0.75}, {"lead": [], "n": 9, "d": 4, "lam": 2.0}],
        extreme_shape={"lead": [2], "n": 5, "d": 4, "lam": 1.25},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_batched_ridge_solve(X: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    # BUG: adding scalar `lam` broadcasts to every entry of X^T X instead of lam * I!
    xtx = torch.einsum("...ni,...nj->...ij", X, X) + lam
    xty = torch.einsum("...ni,...n->...i", X, y)
    return torch.linalg.solve(xtx, xty)
""",
        gold_code="""
import torch

def stable_batched_ridge_solve(X: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    d = X.shape[-1]
    eye = torch.eye(d, dtype=X.dtype, device=X.device)
    xtx = torch.einsum("...ni,...nj->...ij", X, X) + lam * eye
    xty = torch.einsum("...ni,...n->...i", X, y)
    return torch.linalg.solve(xtx, xty)
""",
        neg_loop_code="""
import torch
def stable_batched_ridge_solve(X, y, lam):
    Xf = X.reshape(-1, *X.shape[-2:]); yf = y.reshape(-1, y.shape[-1]); eye = torch.eye(X.shape[-1], dtype=X.dtype)
    return torch.stack([torch.linalg.solve(Xf[i].T @ Xf[i] + lam * eye, Xf[i].T @ yf[i]) for i in range(Xf.shape[0])]).reshape(*X.shape[:-2], X.shape[-1])
""",
        neg_buggy_code="""
import torch
def stable_batched_ridge_solve(X, y, lam):
    xtx = torch.einsum("...ni,...nj->...ij", X, X) + lam
    xty = torch.einsum("...ni,...n->...i", X, y)
    return torch.linalg.solve(xtx, xty)
""",
        thinking_points="Construct `eye = torch.eye(X.shape[-1], dtype=X.dtype, device=X.device)` and add `lam * eye` so Tikhonov regularization penalizes only the diagonal of `X^T X` across all leading batch dims.",
    )

    # =====================================================================
    # EVAL — STRICTLY DISJOINT REPOS (18 tasks: 10 loop_to_vec + 8 gradfix)
    # Repos: jax-ml/jax, google-deepmind/optax, scikit-learn/scikit-learn
    # =====================================================================

    # E1. jax_scaled_dot_general
    add(
        kernel_id="jax_scaled_dot_general",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="jax-ml/jax",
        oss_file="jax/_src/nn/functions.py",
        oss_symbol="scaled_dot_general",
        framework="torch",
        fn_name="scaled_dot_general_scores",
        title="Batched Scaled Dot-General Logit Contraction",
        spec_desc="Compute temperature-scaled batched bilinear query-key scores `(1 / (tau * sqrt(D))) * sum_d q[b,h,i,d] * k[b,h,j,d]` for q:(B,H,Q,D), k:(B,H,K,D) without Python loops.",
        spec_kind="qk_temp",
        shapes=[{"b": 2, "h": 2, "q": 4, "k": 5, "d": 6, "tau": 0.5}, {"b": 1, "h": 3, "q": 3, "k": 4, "d": 5, "tau": 1.2}, {"b": 3, "h": 1, "q": 5, "k": 3, "d": 4, "tau": 0.8}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import math
import torch

def scaled_dot_general_scores(q: torch.Tensor, k: torch.Tensor, tau: float) -> torch.Tensor:
    B, H, Q, D = q.shape
    K = k.shape[2]
    scale = 1.0 / (tau * math.sqrt(D))
    out = torch.zeros((B, H, Q, K), dtype=q.dtype, device=q.device)
    for b in range(B):
        for h in range(H):
            for i in range(Q):
                for j in range(K):
                    acc = 0.0
                    for d in range(D):
                        acc = acc + q[b, h, i, d] * k[b, h, j, d]
                    out[b, h, i, j] = acc * scale
    return out
""",
        gold_code="""
import math
import torch

def scaled_dot_general_scores(q: torch.Tensor, k: torch.Tensor, tau: float) -> torch.Tensor:
    scale = 1.0 / (tau * math.sqrt(q.shape[-1]))
    return torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
""",
        neg_loop_code="""
import math, torch
def scaled_dot_general_scores(q, k, tau):
    scale = 1.0 / (tau * math.sqrt(q.shape[-1]))
    return torch.stack([q[b] @ k[b].transpose(-1, -2) * scale for b in range(q.shape[0])])
""",
        neg_buggy_code="""
import math, torch
def scaled_dot_general_scores(q, k, tau):
    return torch.einsum("bhqd,bhkd->bhqk", q, k) * (tau / math.sqrt(q.shape[-1]))
""",
        thinking_points="Contract the trailing feature axis `d` with `torch.einsum('bhqd,bhkd->bhqk', q, k)` and multiply by `1.0 / (tau * sqrt(D))`.",
    )

    # E2. jax_batched_vander
    add(
        kernel_id="jax_batched_vander",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="jax-ml/jax",
        oss_file="jax/_src/numpy/array_creation.py",
        oss_symbol="vander",
        framework="numpy",
        fn_name="batched_vandermonde",
        title="Rank-Polymorphic Batched Vandermonde Matrix",
        spec_desc="Build decreasing-power Vandermonde matrices V[..., i, j] = x[..., i] ** (P - 1 - j) for x:(..., N) and integer degree count P.",
        spec_kind="vander",
        shapes=[{"lead": [3], "n": 5, "p": 4}, {"lead": [2, 2], "n": 4, "p": 3}, {"lead": [], "n": 6, "p": 5}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_vandermonde(x: np.ndarray, p: int) -> np.ndarray:
    lead = x.shape[:-1]
    N = x.shape[-1]
    xf = x.reshape(-1, N)
    out = np.zeros((xf.shape[0], N, p), dtype=np.float64)
    for b in range(xf.shape[0]):
        for i in range(N):
            for j in range(p):
                out[b, i, j] = xf[b, i] ** (p - 1 - j)
    return out.reshape(*lead, N, p)
""",
        gold_code="""
import numpy as np

def batched_vandermonde(x: np.ndarray, p: int) -> np.ndarray:
    exps = np.arange(p - 1, -1, -1, dtype=np.float64)
    return x[..., None] ** exps
""",
        neg_loop_code="""
import numpy as np
def batched_vandermonde(x, p):
    xf = x.reshape(-1, x.shape[-1])
    return np.stack([np.vander(xf[b], N=p) for b in range(xf.shape[0])]).reshape(*x.shape, p)
""",
        neg_buggy_code="""
import numpy as np
def batched_vandermonde(x, p):
    exps = np.arange(0, p, dtype=np.float64)
    return x[..., None] ** exps
""",
        thinking_points="Broadcast `x[..., None]` against decreasing integer exponents `np.arange(p - 1, -1, -1)` to produce shape `(*x.shape, p)` across arbitrary leading dims.",
    )

    # E3. jax_batched_cross_3d
    add(
        kernel_id="jax_batched_cross_3d",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="jax-ml/jax",
        oss_file="jax/_src/numpy/linalg.py",
        oss_symbol="cross",
        framework="torch",
        fn_name="batched_cross_product_3d",
        title="Rank-Polymorphic 3D Cross Product via Levi-Civita / Unbind",
        spec_desc="Compute the 3D cross product u x v for u, v:(..., 3) across arbitrary batch ranks without Python loops.",
        spec_kind="vec3_pair",
        shapes=[{"lead": [4]}, {"lead": [2, 3]}, {"lead": []}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_cross_product_3d(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    lead = u.shape[:-1]
    uf = u.reshape(-1, 3)
    vf = v.reshape(-1, 3)
    out = torch.zeros_like(uf)
    for i in range(uf.shape[0]):
        out[i, 0] = uf[i, 1] * vf[i, 2] - uf[i, 2] * vf[i, 1]
        out[i, 1] = uf[i, 2] * vf[i, 0] - uf[i, 0] * vf[i, 2]
        out[i, 2] = uf[i, 0] * vf[i, 1] - uf[i, 1] * vf[i, 0]
    return out.reshape(*lead, 3)
""",
        gold_code="""
import torch

def batched_cross_product_3d(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    ux, uy, uz = u.unbind(dim=-1)
    vx, vy, vz = v.unbind(dim=-1)
    return torch.stack((uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx), dim=-1)
""",
        neg_loop_code="""
import torch
def batched_cross_product_3d(u, v):
    uf = u.reshape(-1, 3); vf = v.reshape(-1, 3)
    return torch.stack([torch.linalg.cross(uf[i], vf[i]) for i in range(uf.shape[0])]).reshape(u.shape)
""",
        neg_buggy_code="""
import torch
def batched_cross_product_3d(u, v):
    ux, uy, uz = u.unbind(dim=-1); vx, vy, vz = v.unbind(dim=-1)
    return torch.stack((uy * vz - uz * vy, ux * vz - uz * vx, ux * vy - uy * vx), dim=-1)
""",
        thinking_points="Unbind the 3 Cartesian components of `u` and `v` along `dim=-1` and stack `(uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx)` preserving all leading dims.",
    )

    # E4. jax_tensor_dot_contraction
    add(
        kernel_id="jax_tensor_dot_contraction",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="jax-ml/jax",
        oss_file="jax/_src/numpy/tensor_contractions.py",
        oss_symbol="tensordot",
        framework="torch",
        fn_name="batched_mode2_contraction",
        title="Batched Mode-2 Tucker Tensor Contraction",
        spec_desc="Compute batched mode-2 tensor-matrix product out[b, i, m, k] = sum_j T[b, i, j, k] * U[b, j, m] for T:(B,I,J,K) and U:(B,J,M).",
        spec_kind="tensordot_mode",
        shapes=[{"b": 2, "i": 3, "j": 4, "k": 3, "m": 5}, {"b": 1, "i": 4, "j": 3, "k": 5, "m": 2}, {"b": 3, "i": 2, "j": 5, "k": 4, "m": 3}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_mode2_contraction(T: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    B, I, J, K = T.shape
    M = U.shape[-1]
    out = torch.zeros((B, I, M, K), dtype=T.dtype, device=T.device)
    for b in range(B):
        for i in range(I):
            for m in range(M):
                for k in range(K):
                    acc = 0.0
                    for j in range(J):
                        acc = acc + T[b, i, j, k] * U[b, j, m]
                    out[b, i, m, k] = acc
    return out
""",
        gold_code="""
import torch

def batched_mode2_contraction(T: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bijk,bjm->bimk", T, U)
""",
        neg_loop_code="""
import torch
def batched_mode2_contraction(T, U):
    return torch.stack([torch.einsum("ijk,jm->imk", T[b], U[b]) for b in range(T.shape[0])])
""",
        neg_buggy_code="""
import torch
def batched_mode2_contraction(T, U):
    return torch.einsum("bijk,bjm->bikm", T, U)
""",
        thinking_points="A single batched Tucker mode-2 contraction `torch.einsum('bijk,bjm->bimk', T, U)` contracts `j` and places `m` in mode 2.",
    )

    # E5. optax_batched_cosine_sim_matrix
    add(
        kernel_id="optax_batched_cosine_sim_matrix",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="google-deepmind/optax",
        oss_file="optax/losses/_regression.py",
        oss_symbol="cosine_similarity",
        framework="torch",
        fn_name="batched_cosine_sim_matrix",
        title="Batched All-Pairs Cosine Similarity Matrix",
        spec_desc="Compute all-pairs cosine similarity (B, N, M) between x:(B, N, D) and y:(B, M, D) with safe `eps` norm guard.",
        spec_kind="pair_pts",
        shapes=[{"b": 2, "n": 4, "m": 5, "d": 4}, {"b": 1, "n": 5, "m": 3, "d": 6}, {"b": 3, "n": 3, "m": 4, "d": 3}],
        extreme_shape=None,
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def batched_cosine_sim_matrix(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B, N, D = x.shape
    M = y.shape[1]
    out = torch.zeros((B, N, M), dtype=x.dtype, device=x.device)
    for b in range(B):
        for i in range(N):
            nx = torch.sqrt((x[b, i] ** 2).sum() + eps * eps)
            for j in range(M):
                ny = torch.sqrt((y[b, j] ** 2).sum() + eps * eps)
                out[b, i, j] = (x[b, i] * y[b, j]).sum() / (nx * ny)
    return out
""",
        gold_code="""
import torch

def batched_cosine_sim_matrix(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    xn = x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps * eps)
    yn = y / torch.sqrt((y * y).sum(dim=-1, keepdim=True) + eps * eps)
    return torch.einsum("bnd,bmd->bnm", xn, yn)
""",
        neg_loop_code="""
import torch
def batched_cosine_sim_matrix(x, y, eps=1e-8):
    xn = x / torch.sqrt((x*x).sum(-1, keepdim=True) + eps*eps); yn = y / torch.sqrt((y*y).sum(-1, keepdim=True) + eps*eps)
    return torch.stack([xn[b] @ yn[b].T for b in range(x.shape[0])])
""",
        neg_buggy_code="""
import torch
def batched_cosine_sim_matrix(x, y, eps=1e-8):
    return torch.einsum("bnd,bmd->bnm", x, y)
""",
        thinking_points="L2-normalize both `x` and `y` along `dim=-1` with `+ eps*eps` inside `sqrt`, then contract with `torch.einsum('bnd,bmd->bnm', xn, yn)`.",
    )

    # E6. optax_simplex_projection_sort
    add(
        kernel_id="optax_simplex_projection_sort",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="google-deepmind/optax",
        oss_file="optax/projections/_projections.py",
        oss_symbol="projection_simplex",
        framework="torch",
        fn_name="batched_project_simplex",
        title="Batched Euclidean Projection onto Probability Simplex",
        spec_desc="Project vectors v:(..., D) onto the unit probability simplex {p >= 0, sum(p) = 1} using Duchi et al. vectorized descending sort + cumsum.",
        spec_kind="logits",
        shapes=[{"shape": [6]}, {"shape": [3, 5]}, {"shape": [2, 3, 4]}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def batched_project_simplex(v: torch.Tensor) -> torch.Tensor:
    lead = v.shape[:-1]
    D = v.shape[-1]
    vf = v.reshape(-1, D)
    out = torch.zeros_like(vf)
    for b in range(vf.shape[0]):
        u, _ = torch.sort(vf[b], descending=True)
        cssv = torch.cumsum(u, dim=0) - 1.0
        rho = 0
        for j in range(D):
            if u[j] - cssv[j] / float(j + 1) > 0:
                rho = j
        theta = cssv[rho] / float(rho + 1)
        out[b] = torch.clamp(vf[b] - theta, min=0.0)
    return out.reshape(*lead, D)
""",
        gold_code="""
import torch

def batched_project_simplex(v: torch.Tensor) -> torch.Tensor:
    D = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, D + 1, dtype=v.dtype, device=v.device)
    cond = u - cssv / ind > 0
    rho = cond.to(torch.long).sum(dim=-1, keepdim=True) - 1
    theta = torch.gather(cssv, dim=-1, index=rho) / (rho.to(v.dtype) + 1.0)
    return torch.clamp(v - theta, min=0.0)
""",
        neg_loop_code="""
import torch
def batched_project_simplex(v):
    vf = v.reshape(-1, v.shape[-1]); ind = torch.arange(1, v.shape[-1]+1, dtype=v.dtype)
    out = []
    for i in range(vf.shape[0]):
        u, _ = torch.sort(vf[i], descending=True); cs = torch.cumsum(u, 0) - 1.0
        rho = int((u - cs/ind > 0).sum().item()) - 1
        out.append(torch.clamp(vf[i] - cs[rho]/(rho+1), min=0.0))
    return torch.stack(out).reshape(v.shape)
""",
        neg_buggy_code="""
import torch
def batched_project_simplex(v):
    return torch.softmax(v, dim=-1)
""",
        thinking_points="Sort descending along `dim=-1`, compute `cssv = cumsum(u, -1) - 1`, find the active support size `rho = sum(u - cssv/ind > 0, -1, keepdim=True) - 1`, gather the threshold `theta`, and return `clamp(v - theta, min=0)`.",
    )

    # E7. optax_global_l2_clip
    add(
        kernel_id="optax_global_l2_clip",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="google-deepmind/optax",
        oss_file="optax/_src/linear_algebra.py",
        oss_symbol="global_norm",
        framework="torch",
        fn_name="batched_l2_clip",
        title="Rank-Polymorphic Per-Sample L2 Norm Clipping",
        spec_desc="Scale each vector x[..., :] so its L2 norm does not exceed `max_norm`, without Python loops.",
        spec_kind="clip_norm",
        shapes=[{"shape": [5], "max_norm": 1.0}, {"shape": [3, 6], "max_norm": 1.5}, {"shape": [2, 3, 4], "max_norm": 0.8}],
        extreme_shape=None,
        check_grad=True,
        prompt_code="""
import torch

def batched_l2_clip(x: torch.Tensor, max_norm: float, eps: float = 1e-8) -> torch.Tensor:
    lead = x.shape[:-1]
    D = x.shape[-1]
    xf = x.reshape(-1, D)
    out = torch.zeros_like(xf)
    for i in range(xf.shape[0]):
        n = torch.sqrt((xf[i] * xf[i]).sum() + eps * eps)
        scale = torch.minimum(torch.ones_like(n), max_norm / n)
        out[i] = xf[i] * scale
    return out.reshape(*lead, D)
""",
        gold_code="""
import torch

def batched_l2_clip(x: torch.Tensor, max_norm: float, eps: float = 1e-8) -> torch.Tensor:
    norm = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps * eps)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return x * scale
""",
        neg_loop_code="""
import torch
def batched_l2_clip(x, max_norm, eps=1e-8):
    xf = x.reshape(-1, x.shape[-1])
    return torch.stack([xf[i] * torch.clamp(max_norm / torch.sqrt((xf[i]**2).sum()+eps*eps), max=1.0) for i in range(xf.shape[0])]).reshape(x.shape)
""",
        neg_buggy_code="""
import torch
def batched_l2_clip(x, max_norm, eps=1e-8):
    return torch.clamp(x, -max_norm, max_norm)
""",
        thinking_points="Compute per-vector norm `sqrt(sum(x^2, dim=-1, keepdim=True) + eps^2)` and multiply `x` by `clamp(max_norm / norm, max=1.0)`.",
    )

    # E8. sklearn_rbf_kernel_batch
    add(
        kernel_id="sklearn_rbf_kernel_batch",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="scikit-learn/scikit-learn",
        oss_file="sklearn/metrics/pairwise.py",
        oss_symbol="rbf_kernel",
        framework="numpy",
        fn_name="batched_rbf_kernel",
        title="Batched Radial Basis Function (Gaussian) Kernel Matrix",
        spec_desc="Compute K[b, i, j] = exp(-gamma * ||x[b, i] - y[b, j]||_2^2) for x:(B, N, D) and y:(B, M, D) without Python loops.",
        spec_kind="pair_pts_gamma",
        shapes=[{"b": 2, "n": 4, "m": 5, "d": 3, "gamma": 0.5}, {"b": 1, "n": 6, "m": 3, "d": 4, "gamma": 1.0}, {"b": 3, "n": 3, "m": 4, "d": 5, "gamma": 0.25}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    B, N, D = x.shape
    M = y.shape[1]
    out = np.zeros((B, N, M), dtype=np.float64)
    for b in range(B):
        for i in range(N):
            for j in range(M):
                sq = 0.0
                for d in range(D):
                    diff = x[b, i, d] - y[b, j, d]
                    sq += diff * diff
                out[b, i, j] = np.exp(-gamma * sq)
    return out
""",
        gold_code="""
import numpy as np

def batched_rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    diff = x[:, :, None, :] - y[:, None, :, :]
    sq = np.einsum("bnmd,bnmd->bnm", diff, diff)
    return np.exp(-gamma * sq)
""",
        neg_loop_code="""
import numpy as np
def batched_rbf_kernel(x, y, gamma):
    return np.stack([np.exp(-gamma * ((x[b,:,None,:]-y[b,None,:,:])**2).sum(-1)) for b in range(x.shape[0])])
""",
        neg_buggy_code="""
import numpy as np
def batched_rbf_kernel(x, y, gamma):
    return np.exp(-gamma * np.einsum("bnd,bmd->bnm", x, y))
""",
        thinking_points="Broadcast pairwise differences `diff = x[:, :, None, :] - y[:, None, :, :]`, square-sum via `np.einsum('bnmd,bnmd->bnm', diff, diff)`, and exponentiate `np.exp(-gamma * sq)`.",
    )

    # E9. sklearn_polynomial_kernel_batch
    add(
        kernel_id="sklearn_polynomial_kernel_batch",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="scikit-learn/scikit-learn",
        oss_file="sklearn/metrics/pairwise.py",
        oss_symbol="polynomial_kernel",
        framework="numpy",
        fn_name="batched_polynomial_kernel",
        title="Batched Polynomial Kernel Matrix",
        spec_desc="Compute K[b, i, j] = (gamma * <x[b, i], y[b, j]> + coef0) ** degree for x:(B, N, D), y:(B, M, D).",
        spec_kind="pair_pts_poly",
        shapes=[{"b": 2, "n": 4, "m": 5, "d": 3, "gamma": 0.5, "coef0": 1.0, "degree": 3}, {"b": 1, "n": 5, "m": 4, "d": 4, "gamma": 0.25, "coef0": 0.5, "degree": 2}, {"b": 3, "n": 3, "m": 3, "d": 5, "gamma": 0.4, "coef0": 1.5, "degree": 3}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_polynomial_kernel(x: np.ndarray, y: np.ndarray, gamma: float, coef0: float, degree: int) -> np.ndarray:
    B, N, D = x.shape
    M = y.shape[1]
    out = np.zeros((B, N, M), dtype=np.float64)
    for b in range(B):
        for i in range(N):
            for j in range(M):
                dot = 0.0
                for d in range(D):
                    dot += x[b, i, d] * y[b, j, d]
                out[b, i, j] = (gamma * dot + coef0) ** degree
    return out
""",
        gold_code="""
import numpy as np

def batched_polynomial_kernel(x: np.ndarray, y: np.ndarray, gamma: float, coef0: float, degree: int) -> np.ndarray:
    dots = np.einsum("bnd,bmd->bnm", x, y)
    return (gamma * dots + coef0) ** degree
""",
        neg_loop_code="""
import numpy as np
def batched_polynomial_kernel(x, y, gamma, coef0, degree):
    return np.stack([(gamma * (x[b] @ y[b].T) + coef0) ** degree for b in range(x.shape[0])])
""",
        neg_buggy_code="""
import numpy as np
def batched_polynomial_kernel(x, y, gamma, coef0, degree):
    return np.einsum("bnd,bmd->bnm", x, y) ** degree + coef0
""",
        thinking_points="Contract all pairwise inner products via `np.einsum('bnd,bmd->bnm', x, y)`, apply affine scaling `gamma * dots + coef0`, and raise to `degree`.",
    )

    # E10. sklearn_ledoit_wolf_shrink_batch
    add(
        kernel_id="sklearn_ledoit_wolf_shrink_batch",
        split="eval",
        submode="loop_to_vectorized",
        oss_repo="scikit-learn/scikit-learn",
        oss_file="sklearn/covariance/_shrunk_covariance.py",
        oss_symbol="shrunk_covariance",
        framework="numpy",
        fn_name="batched_shrunk_covariance",
        title="Rank-Polymorphic Batched Linear Covariance Shrinkage",
        spec_desc="Shrink batched covariance matrices S:(..., D, D) toward the isotropic target `(tr(S)/D) * I`: `(1 - alpha)*S + alpha*(tr(S)/D)*I`.",
        spec_kind="shrink_cov",
        shapes=[{"lead": [3], "d": 4, "alpha": 0.25}, {"lead": [2, 2], "d": 3, "alpha": 0.4}, {"lead": [], "d": 5, "alpha": 0.15}],
        extreme_shape=None,
        check_grad=False,
        prompt_code="""
import numpy as np

def batched_shrunk_covariance(cov: np.ndarray, alpha: float) -> np.ndarray:
    lead = cov.shape[:-2]
    D = cov.shape[-1]
    cf = cov.reshape(-1, D, D)
    out = np.zeros_like(cf)
    eye = np.eye(D, dtype=np.float64)
    for b in range(cf.shape[0]):
        mu = np.trace(cf[b]) / float(D)
        out[b] = (1.0 - alpha) * cf[b] + alpha * mu * eye
    return out.reshape(*lead, D, D)
""",
        gold_code="""
import numpy as np

def batched_shrunk_covariance(cov: np.ndarray, alpha: float) -> np.ndarray:
    D = cov.shape[-1]
    mu = np.trace(cov, axis1=-2, axis2=-1) / float(D)
    eye = np.eye(D, dtype=cov.dtype)
    return (1.0 - alpha) * cov + alpha * mu[..., None, None] * eye
""",
        neg_loop_code="""
import numpy as np
def batched_shrunk_covariance(cov, alpha):
    cf = cov.reshape(-1, cov.shape[-1], cov.shape[-1]); D = cov.shape[-1]
    return np.stack([(1-alpha)*cf[b] + alpha*(np.trace(cf[b])/D)*np.eye(D) for b in range(cf.shape[0])]).reshape(cov.shape)
""",
        neg_buggy_code="""
import numpy as np
def batched_shrunk_covariance(cov, alpha):
    D = cov.shape[-1]
    mu = np.trace(cov, axis1=-2, axis2=-1) / float(D)
    return (1.0 - alpha) * cov + alpha * mu[..., None, None]
""",
        thinking_points="Compute batched trace `np.trace(cov, axis1=-2, axis2=-1) / D`, expand with `[..., None, None]`, and multiply by `np.eye(D)` so shrinkage only adds to the diagonal.",
    )

    # E11. jax_stable_logmeanexp
    add(
        kernel_id="jax_stable_logmeanexp",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="jax-ml/jax",
        oss_file="jax/_src/nn/functions.py",
        oss_symbol="logmeanexp",
        framework="torch",
        fn_name="stable_logmeanexp",
        title="Overflow-Safe LogMeanExp",
        spec_desc="Fix overflow/underflow in `log(mean(exp(x), dim=-1))` for extreme inputs (+-800) so outputs and float64 gradients stay exact and finite.",
        spec_kind="logits",
        shapes=[{"shape": [5]}, {"shape": [3, 4]}, {"shape": [2, 3, 5]}],
        extreme_shape={"shape": [2, 4, 5]},
        check_grad=True,
        prompt_code="""
import torch

def stable_logmeanexp(x: torch.Tensor) -> torch.Tensor:
    # BUG: exp overflows at +800 and underflows at -800
    return torch.log(torch.mean(torch.exp(x), dim=-1))
""",
        gold_code="""
import math
import torch

def stable_logmeanexp(x: torch.Tensor) -> torch.Tensor:
    m = torch.amax(x, dim=-1, keepdim=True)
    return m.squeeze(-1) + torch.log(torch.mean(torch.exp(x - m), dim=-1))
""",
        neg_loop_code="""
import math, torch
def stable_logmeanexp(x):
    xf = x.reshape(-1, x.shape[-1])
    return torch.stack([torch.logsumexp(xf[i], dim=-1) - math.log(xf.shape[-1]) for i in range(xf.shape[0])]).reshape(x.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_logmeanexp(x):
    return torch.log(torch.mean(torch.exp(x), dim=-1))
""",
        thinking_points="Shift by `m = amax(x, dim=-1, keepdim=True)` before taking `exp(x - m)` and `mean(..., dim=-1)`, then add back `m.squeeze(-1)`.",
    )

    # E12. jax_stable_standardize
    add(
        kernel_id="jax_stable_standardize",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="jax-ml/jax",
        oss_file="jax/_src/nn/functions.py",
        oss_symbol="standardize",
        framework="torch",
        fn_name="stable_standardize",
        title="Cancellation-Safe Tensor Standardization",
        spec_desc="Fix catastrophic cancellation `mean(x^2) - mean(x)^2`, missing `keepdim=True`, and zero-variance `sqrt(0)` NaN gradient in `standardize(x, eps)` along `dim=-1`.",
        spec_kind="const_offset",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 3, 5]},
        check_grad=True,
        prompt_code="""
import torch

def stable_standardize(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    # BUG: E[x^2] - E[x]^2 cancels on 1e7 DC offset and lacks keepdim
    mu = x.mean(dim=-1)
    var = (x * x).mean(dim=-1) - mu * mu
    return (x - mu) / torch.sqrt(var)
""",
        gold_code="""
import torch

def stable_standardize(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(dim=-1, keepdim=True)
    return xc / torch.sqrt(var + eps)
""",
        neg_loop_code="""
import torch
def stable_standardize(x, eps=1e-5):
    xf = x.reshape(-1, x.shape[-1])
    return torch.stack([(xf[i]-xf[i].mean())/torch.sqrt(((xf[i]-xf[i].mean())**2).mean()+eps) for i in range(xf.shape[0])]).reshape(x.shape)
""",
        neg_buggy_code="""
import torch
def stable_standardize(x, eps=1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    var = (x * x).mean(dim=-1, keepdim=True) - mu * mu
    return (x - mu) / torch.sqrt(torch.clamp(var, min=0.0) + eps)
""",
        thinking_points="Center `xc = x - x.mean(dim=-1, keepdim=True)` before computing variance `(xc * xc).mean(dim=-1, keepdim=True)` and divide by `sqrt(var + eps)`.",
    )

    # E13. jax_stable_xlogy
    add(
        kernel_id="jax_stable_xlogy",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="jax-ml/jax",
        oss_file="jax/_src/scipy/special.py",
        oss_symbol="xlogy",
        framework="torch",
        fn_name="stable_xlogy",
        title="Double-Where Zero-Safe x * log(y)",
        spec_desc="Fix `0 * log(0) = NaN` and backward NaN gradient in `x * log(y)` when `x == 0, y == 0` using double-`torch.where` guarding.",
        spec_kind="xlogy",
        shapes=[{"shape": [5]}, {"shape": [3, 4]}, {"shape": [2, 3, 4]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_xlogy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # BUG: evaluates log(0) = -inf -> 0 * (-inf) = NaN, and naive single torch.where leaks NaN in backward!
    return x * torch.log(y)
""",
        gold_code="""
import torch

def stable_xlogy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    zero_x = x == 0.0
    safe_y = torch.where(zero_x, torch.ones_like(y), y)
    return torch.where(zero_x, torch.zeros_like(x), x * torch.log(safe_y))
""",
        neg_loop_code="""
import torch
def stable_xlogy(x, y):
    xf = x.reshape(-1); yf = y.reshape(-1)
    return torch.stack([torch.zeros_like(xf[i]) if xf[i]==0 else xf[i]*torch.log(yf[i]) for i in range(xf.shape[0])]).reshape(x.shape)
""",
        neg_buggy_code="""
import torch
def stable_xlogy(x, y):
    return torch.where(x == 0.0, torch.zeros_like(x), x * torch.log(y))
""",
        thinking_points="A single `torch.where(x == 0, 0, x * log(y))` still evaluates `d/dy log(y) = 1/0 = inf` on the masked branch (`0 * inf = NaN` in backward!). Double-where (`safe_y = where(x == 0, 1, y)`) keeps both forward and backward strictly finite.",
    )

    # E14. optax_stable_log_cosh
    add(
        kernel_id="optax_stable_log_cosh",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="google-deepmind/optax",
        oss_file="optax/losses/_regression.py",
        oss_symbol="log_cosh",
        framework="torch",
        fn_name="stable_log_cosh",
        title="Overflow-Safe Log-Cosh Regression Loss",
        spec_desc="Fix overflow in `log(cosh(x))` for `|x| ~ 500` using the exact identity `|x| + softplus(-2|x|) - log(2)`.",
        spec_kind="logcosh",
        shapes=[{"shape": [5]}, {"shape": [3, 4]}, {"shape": [2, 3, 5]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        prompt_code="""
import torch

def stable_log_cosh(x: torch.Tensor) -> torch.Tensor:
    # BUG: cosh(x) overflows to +inf for |x| > 710 (or large x) and exp(|x|) overflows!
    return torch.log(torch.cosh(x))
""",
        gold_code="""
import math
import torch
import torch.nn.functional as F

def stable_log_cosh(x: torch.Tensor) -> torch.Tensor:
    ax = torch.abs(x)
    return ax + F.softplus(-2.0 * ax) - math.log(2.0)
""",
        neg_loop_code="""
import math, torch, torch.nn.functional as F
def stable_log_cosh(x):
    xf = x.reshape(-1)
    return torch.stack([torch.abs(xf[i]) + F.softplus(-2.0*torch.abs(xf[i])) - math.log(2.0) for i in range(xf.shape[0])]).reshape(x.shape)
""",
        neg_buggy_code="""
import torch
def stable_log_cosh(x):
    return torch.log(0.5 * (torch.exp(x) + torch.exp(-x)))
""",
        thinking_points="Factor out `exp(|x|)` from `cosh(x) = 0.5 * exp(|x|) * (1 + exp(-2|x|))`, yielding `|x| + log1p(exp(-2|x|)) - log(2) = |x| + softplus(-2|x|) - log(2)` which never overflows.",
    )

    # E15. optax_stable_kl_from_logits
    add(
        kernel_id="optax_stable_kl_from_logits",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="google-deepmind/optax",
        oss_file="optax/losses/_classification.py",
        oss_symbol="kl_divergence",
        framework="torch",
        fn_name="stable_kl_div_targets",
        title="Overflow-Safe KL Divergence KL(targets || softmax(logits))",
        spec_desc="Fix overflow on extreme logits (+-700) and `0*log(0)` NaN in `sum(targets * (log(targets) - log_softmax(logits)), dim=-1)`.",
        spec_kind="logits_targets_prob",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [6]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0],
        prompt_code="""
import torch

def stable_kl_div_targets(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # BUG: exp(logits) overflows at +-700 and log(0) produces NaN when target=0
    p = torch.exp(logits) / torch.exp(logits).sum(dim=-1, keepdim=True)
    return (targets * (torch.log(targets) - torch.log(p))).sum(dim=-1)
""",
        gold_code="""
import torch
import torch.nn.functional as F

def stable_kl_div_targets(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(logits, dim=-1)
    pos = targets > 0.0
    safe_t = torch.where(pos, targets, torch.ones_like(targets))
    term = torch.where(pos, targets * (torch.log(safe_t) - log_p), torch.zeros_like(targets))
    return term.sum(dim=-1)
""",
        neg_loop_code="""
import torch, torch.nn.functional as F
def stable_kl_div_targets(logits, targets):
    lf = logits.reshape(-1, logits.shape[-1]); tf = targets.reshape(-1, targets.shape[-1])
    return torch.stack([torch.where(tf[i]>0, tf[i]*(torch.log(torch.where(tf[i]>0,tf[i],torch.ones_like(tf[i])))-F.log_softmax(lf[i],-1)), torch.zeros_like(tf[i])).sum() for i in range(lf.shape[0])]).reshape(logits.shape[:-1])
""",
        neg_buggy_code="""
import torch
def stable_kl_div_targets(logits, targets):
    p = torch.exp(logits) / torch.exp(logits).sum(dim=-1, keepdim=True)
    return (targets * (torch.log(targets) - torch.log(p))).sum(dim=-1)
""",
        thinking_points="Combine `F.log_softmax(logits, dim=-1)` with double-`torch.where` guarding on `targets > 0` so both extreme logits and zero targets remain finite.",
    )

    # E16. optax_stable_huber_loss
    add(
        kernel_id="optax_stable_huber_loss",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="google-deepmind/optax",
        oss_file="optax/losses/_regression.py",
        oss_symbol="huber_loss",
        framework="torch",
        fn_name="stable_per_sample_huber",
        title="Broadcast-Fixed Per-Sample Huber Loss",
        spec_desc="Fix broadcast mismatch between residuals `(..., D)` and per-sample threshold `delta:(...,)` (missing `unsqueeze(-1)`) in Huber loss reduced by `mean(dim=-1)`.",
        spec_kind="huber_delta",
        shapes=[{"shape": [3, 5]}, {"shape": [2, 3, 4]}, {"shape": [4, 4]}],
        extreme_shape={"shape": [2, 4]},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_per_sample_huber(pred: torch.Tensor, target: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    # BUG: delta has shape (...,) while diff has shape (..., D) -> silent wrong broadcast when shape[-2]==shape[-1] or RuntimeError!
    abs_err = torch.abs(pred - target)
    quad = torch.minimum(abs_err, delta)
    lin = abs_err - quad
    return (0.5 * quad * quad + delta * lin).mean(dim=-1)
""",
        gold_code="""
import torch

def stable_per_sample_huber(pred: torch.Tensor, target: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    d = delta.unsqueeze(-1)
    abs_err = torch.abs(pred - target)
    quad = torch.minimum(abs_err, d)
    lin = abs_err - quad
    return (0.5 * quad * quad + d * lin).mean(dim=-1)
""",
        neg_loop_code="""
import torch
def stable_per_sample_huber(pred, target, delta):
    pf=pred.reshape(-1,pred.shape[-1]); tf=target.reshape(-1,target.shape[-1]); df=delta.reshape(-1)
    return torch.stack([(0.5*torch.minimum(torch.abs(pf[i]-tf[i]),df[i])**2 + df[i]*(torch.abs(pf[i]-tf[i])-torch.minimum(torch.abs(pf[i]-tf[i]),df[i]))).mean() for i in range(pf.shape[0])]).reshape(delta.shape)
""",
        neg_buggy_code="""
import torch
def stable_per_sample_huber(pred, target, delta):
    abs_err = torch.abs(pred - target)
    quad = torch.minimum(abs_err, delta)
    lin = abs_err - quad
    return (0.5 * quad * quad + delta * lin).mean(dim=-1)
""",
        thinking_points="Unsqueeze `d = delta.unsqueeze(-1)` so `(..., 1)` aligns cleanly with `(..., D)` even on square `(4, 4)` tensors where unaligned broadcasting silently mis-broadcasts across the wrong axis.",
    )

    # E17. optax_stable_ntxent_loss
    add(
        kernel_id="optax_stable_ntxent_loss",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="google-deepmind/optax",
        oss_file="optax/losses/_self_supervised.py",
        oss_symbol="ntxent",
        framework="torch",
        fn_name="stable_infonce_contrastive",
        title="Overflow-Safe Batched InfoNCE / NT-Xent Loss",
        spec_desc="Fix `exp(sim / tau)` overflow at small temperature `tau = 0.001` in batched symmetric InfoNCE contrastive loss between normalized views z1, z2:(B, N, D).",
        spec_kind="ntxent",
        shapes=[{"b": 2, "n": 4, "d": 5}, {"b": 1, "n": 6, "d": 4}, {"b": 3, "n": 3, "d": 6}],
        extreme_shape={"b": 2, "n": 4, "d": 5},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_infonce_contrastive(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    # BUG: exp(sim / tau) overflows float64 to +inf when tau = 0.001 (sim/tau ~ 1000)!
    u1 = z1 / torch.sqrt((z1 * z1).sum(dim=-1, keepdim=True) + 1e-8)
    u2 = z2 / torch.sqrt((z2 * z2).sum(dim=-1, keepdim=True) + 1e-8)
    logits = torch.einsum("bnd,bmd->bnm", u1, u2) / tau
    ex = torch.exp(logits)
    pos = torch.diagonal(ex, dim1=-2, dim2=-1)
    return -torch.log(pos / ex.sum(dim=-1)).mean(dim=-1)
""",
        gold_code="""
import torch
import torch.nn.functional as F

def stable_infonce_contrastive(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    u1 = z1 / torch.sqrt((z1 * z1).sum(dim=-1, keepdim=True) + 1e-8)
    u2 = z2 / torch.sqrt((z2 * z2).sum(dim=-1, keepdim=True) + 1e-8)
    logits = torch.einsum("bnd,bmd->bnm", u1, u2) / tau
    log_probs = F.log_softmax(logits, dim=-1)
    pos_log_probs = torch.diagonal(log_probs, dim1=-2, dim2=-1)
    return -pos_log_probs.mean(dim=-1)
""",
        neg_loop_code="""
import torch, torch.nn.functional as F
def stable_infonce_contrastive(z1, z2, tau):
    u1 = z1 / torch.sqrt((z1*z1).sum(-1,keepdim=True)+1e-8); u2 = z2 / torch.sqrt((z2*z2).sum(-1,keepdim=True)+1e-8)
    return torch.stack([-torch.diag(F.log_softmax((u1[b]@u2[b].T)/tau, dim=-1)).mean() for b in range(z1.shape[0])])
""",
        neg_buggy_code="""
import torch
def stable_infonce_contrastive(z1, z2, tau):
    u1 = z1 / torch.sqrt((z1 * z1).sum(dim=-1, keepdim=True) + 1e-8)
    u2 = z2 / torch.sqrt((z2 * z2).sum(dim=-1, keepdim=True) + 1e-8)
    logits = torch.einsum("bnd,bmd->bnm", u1, u2) / tau
    ex = torch.exp(logits)
    pos = torch.diagonal(ex, dim1=-2, dim2=-1)
    return -torch.log(pos / ex.sum(dim=-1)).mean(dim=-1)
""",
        thinking_points="Compute `log_probs = F.log_softmax(logits, dim=-1)` in log-space (max-shifted) and extract the positive pair diagonals via `torch.diagonal(log_probs, dim1=-2, dim2=-1)` so `tau = 0.001` never overflows `exp`.",
    )

    # E18. sklearn_stable_sqeuclidean_dist
    add(
        kernel_id="sklearn_stable_sqeuclidean_dist",
        split="eval",
        submode="stability_broadcast_gradfix",
        oss_repo="scikit-learn/scikit-learn",
        oss_file="sklearn/metrics/pairwise.py",
        oss_symbol="euclidean_distances",
        framework="torch",
        fn_name="stable_pairwise_euclidean",
        title="Cancellation- & Gradient-Safe Pairwise Euclidean Distance",
        spec_desc="Fix catastrophic cancellation in `sqrt(||x||^2 + ||y||^2 - 2 x.y)` (which produces negative values -> NaN on identical large-offset `1e5` vectors) using direct differences `sqrt(sum((x_i - y_j)^2) + eps^2)`.",
        spec_kind="pair_pts",
        shapes=[{"b": 2, "n": 4, "m": 5, "d": 3}, {"b": 1, "n": 5, "m": 3, "d": 4}, {"b": 2, "n": 3, "m": 4, "d": 5}],
        extreme_shape={"b": 2, "n": 4, "m": 4, "d": 4},
        check_grad=True,
        grad_arg_indices=[0, 1],
        prompt_code="""
import torch

def stable_pairwise_euclidean(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # BUG: ||x||^2 + ||y||^2 - 2 x.y cancels catastrophically at offset 1e5 -> negative values under sqrt -> NaN!
    xx = (x * x).sum(dim=-1, keepdim=True)
    yy = (y * y).sum(dim=-1).unsqueeze(-2)
    sq = xx + yy - 2.0 * torch.einsum("bnd,bmd->bnm", x, y)
    return torch.sqrt(sq)
""",
        gold_code="""
import torch

def stable_pairwise_euclidean(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    diff = x.unsqueeze(2) - y.unsqueeze(1)
    sq = torch.einsum("bnmd,bnmd->bnm", diff, diff)
    return torch.sqrt(sq + eps * eps)
""",
        neg_loop_code="""
import torch
def stable_pairwise_euclidean(x, y, eps=1e-6):
    return torch.stack([torch.sqrt(((x[b,:,None,:]-y[b,None,:,:])**2).sum(-1) + eps*eps) for b in range(x.shape[0])])
""",
        neg_buggy_code="""
import torch
def stable_pairwise_euclidean(x, y, eps=1e-6):
    xx = (x * x).sum(dim=-1, keepdim=True)
    yy = (y * y).sum(dim=-1).unsqueeze(-2)
    sq = xx + yy - 2.0 * torch.einsum("bnd,bmd->bnm", x, y)
    return torch.sqrt(sq)
""",
        thinking_points="Subtract `x.unsqueeze(2) - y.unsqueeze(1)` directly before squaring so large common offsets (`1e5`) cancel before any square is formed, and add `eps * eps` inside `sqrt` for smooth gradients at zero distance.",
    )

    return tasks


TRACK1_CATALOG: list[dict[str, Any]] = _build_track1_catalog()


# ---------------------------------------------------------------------------
# Unified Track 1 Verifier
# ---------------------------------------------------------------------------


def _exec_fn(code: str, fn_name: str) -> tuple[Any | None, str | None]:
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, f"<wave28d_t1:{fn_name}>", "exec"), ns, ns)
    except Exception as exc:
        return None, f"exec_error:{type(exc).__name__}:{exc}"
    fn = ns.get(fn_name)
    if not callable(fn):
        return None, f"missing_callable:{fn_name}"
    return fn, None


def _as_numpy(val: Any) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy().astype(np.float64)
    return np.asarray(val, dtype=np.float64)


def verify_track1_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministic verifier for `vectorized_tensor_einsum`."""
    verifier = row["verifier"]
    fn_name = str(verifier["fn_name"])
    fw = str(verifier["framework"])
    spec_kind = str(verifier["spec_kind"])
    shapes = list(verifier["shapes"])
    extreme_shape = verifier.get("extreme_shape")
    check_grad = bool(verifier.get("check_grad", False))
    grad_arg_indices = list(verifier.get("grad_arg_indices", [0]))
    atol = float(verifier.get("atol", 1e-5))
    gold_code = str(verifier["gold_code"])
    base_seed = int(verifier.get("seed", 1001))

    cand_code = olib.extract_python_code(pred_text) if pred_text is not None else olib.extract_assistant_text(row)
    if not cand_code:
        return {"passed": False, "score": 0.0, "reason": "empty_code", "kind": "vectorized_tensor_einsum"}

    # 1. Strict AST zero-loop check
    loop_ok, loop_msg = check_ast_loop_free(cand_code, fn_name)
    if not loop_ok:
        return {"passed": False, "score": 0.0, "reason": loop_msg, "ast_loop_free": False, "kind": "vectorized_tensor_einsum"}

    cand_fn, cand_err = _exec_fn(cand_code, fn_name)
    if cand_err is not None or cand_fn is None:
        return {"passed": False, "score": 0.0, "reason": cand_err or "exec_failed", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}

    ref_fn, ref_err = _exec_fn(gold_code, fn_name)
    if ref_err is not None or ref_fn is None:
        return {"passed": False, "score": 0.0, "reason": f"ref_{ref_err}", "kind": "vectorized_tensor_einsum"}

    # 2. Multi-rank numerical equivalence checks
    max_abs_err = 0.0
    for idx, sh in enumerate(shapes):
        inp = _make_inputs(spec_kind, sh, base_seed + idx * 17, fw, extreme=False)
        try:
            ref_out = _as_numpy(ref_fn(*inp))
            cand_out = _as_numpy(cand_fn(*inp))
        except Exception as exc:
            return {"passed": False, "score": 0.1, "reason": f"runtime_error_shape_{idx}:{type(exc).__name__}:{exc}", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}
        if cand_out.shape != ref_out.shape:
            return {"passed": False, "score": 0.1, "reason": f"shape_mismatch:{cand_out.shape}!={ref_out.shape}", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}
        if not np.all(np.isfinite(cand_out)):
            return {"passed": False, "score": 0.1, "reason": f"non_finite_output_shape_{idx}", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}
        err = float(np.max(np.abs(cand_out - ref_out))) if cand_out.size else 0.0
        max_abs_err = max(max_abs_err, err)
        if not np.allclose(cand_out, ref_out, atol=atol, rtol=1e-5):
            return {"passed": False, "score": 0.2, "reason": f"numerical_mismatch_shape_{idx}:max_err={err:.3e}", "max_abs_err": err, "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}

    # 3. Extreme-magnitude stability & extreme-gradient check
    extreme_checked = False
    if extreme_shape is not None:
        extreme_checked = True
        ext_in = _make_inputs(spec_kind, extreme_shape, base_seed + 999, fw, extreme=True)
        try:
            ref_ext = _as_numpy(ref_fn(*ext_in))
            cand_ext = _as_numpy(cand_fn(*ext_in))
        except Exception as exc:
            return {"passed": False, "score": 0.3, "reason": f"extreme_runtime_error:{type(exc).__name__}:{exc}", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}
        if cand_ext.shape != ref_ext.shape:
            return {"passed": False, "score": 0.3, "reason": f"extreme_shape_mismatch:{cand_ext.shape}!={ref_ext.shape}", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}
        if not np.all(np.isfinite(cand_ext)):
            return {"passed": False, "score": 0.3, "reason": "extreme_non_finite_output", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}
        ext_err = float(np.max(np.abs(cand_ext - ref_ext))) if cand_ext.size else 0.0
        max_abs_err = max(max_abs_err, ext_err)
        if not np.allclose(cand_ext, ref_ext, atol=atol, rtol=1e-4):
            return {"passed": False, "score": 0.35, "reason": f"extreme_mismatch:max_err={ext_err:.3e}", "max_abs_err": ext_err, "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}

        # Check finite gradients on extreme inputs for torch kernels
        if fw == "torch" and check_grad:
            g_in = list(ext_in)
            for gi in grad_arg_indices:
                if isinstance(g_in[gi], torch.Tensor) and g_in[gi].is_floating_point():
                    g_in[gi] = g_in[gi].clone().detach().requires_grad_(True)
            try:
                out_g = cand_fn(*g_in)
                out_g.sum().backward()
                for gi in grad_arg_indices:
                    if isinstance(g_in[gi], torch.Tensor) and g_in[gi].requires_grad:
                        if g_in[gi].grad is None or not torch.all(torch.isfinite(g_in[gi].grad)):
                            return {"passed": False, "score": 0.4, "reason": f"extreme_non_finite_grad_arg_{gi}", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}
            except Exception as exc:
                return {"passed": False, "score": 0.4, "reason": f"extreme_backward_error:{type(exc).__name__}:{exc}", "ast_loop_free": True, "kind": "vectorized_tensor_einsum"}

    # 4. torch.autograd.gradcheck on float64 inputs
    gradcheck_ok = None
    if fw == "torch" and check_grad:
        gc_in = list(_make_inputs(spec_kind, shapes[0], base_seed + 313, "torch", extreme=False))
        diff_tensors = []
        for gi in grad_arg_indices:
            if isinstance(gc_in[gi], torch.Tensor) and gc_in[gi].is_floating_point():
                t = gc_in[gi].clone().detach().requires_grad_(True)
                gc_in[gi] = t
                diff_tensors.append((gi, t))

        def _wrapped(*diff_args: torch.Tensor) -> torch.Tensor:
            full = list(gc_in)
            for (gi, _), arg in zip(diff_tensors, diff_args):
                full[gi] = arg
            return cand_fn(*full)

        try:
            gradcheck_ok = bool(
                torch.autograd.gradcheck(
                    _wrapped,
                    tuple(t for _, t in diff_tensors),
                    eps=1e-6,
                    atol=1e-4,
                    rtol=1e-3,
                    raise_exception=True,
                )
            )
        except Exception as exc:
            return {"passed": False, "score": 0.5, "reason": f"gradcheck_failed:{type(exc).__name__}:{str(exc)[:180]}", "ast_loop_free": True, "gradcheck_ok": False, "kind": "vectorized_tensor_einsum"}

    return {
        "passed": True,
        "score": 1.0,
        "reason": "ok",
        "kind": "vectorized_tensor_einsum",
        "ast_loop_free": True,
        "shapes_checked": len(shapes),
        "extreme_checked": extreme_checked,
        "gradcheck_ok": gradcheck_ok,
        "max_abs_err": round(max_abs_err, 12),
    }


# ---------------------------------------------------------------------------
# Row Builder with Real OSS Excerpts & Rich Thinking Traces
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TRACK1 = (
    "You are an expert numerical computing and tensor compiler engineer specializing in "
    "rank-polymorphic PyTorch/NumPy vectorization, Einstein summation (`einsum`), "
    "broadcasting geometry, IEEE-754 numerical stability, and smooth autograd gradients. "
    "Always write clean, self-contained, strictly loop-free Python code (no `for`/`while` loops "
    "or comprehensions) inside a single ```python``` block."
)


def build_track1_rows(split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    subset = [t for t in TRACK1_CATALOG if t["split"] == split]
    for idx, t in enumerate(subset, start=1):
        excerpt, source_sha = olib.extract_oss_excerpt(t["oss_repo"], t["oss_file"], t["oss_symbol"], max_lines=22)
        commit_sha = olib.get_repo_commit(t["oss_repo"])
        fw = t["framework"]
        submode = t["submode"]

        if submode == "loop_to_vectorized":
            task_instruction = (
                f"Convert the nested Python scalar-loop reference implementation of `{t['fn_name']}` "
                f"into a **loop-free vectorized `{fw}` / `einsum` kernel**.\n\n"
                f"**Requirements**:\n"
                f"- Exact numerical equivalence (`atol={t['atol']}`) across arbitrary multi-rank batch shapes.\n"
                f"- **Zero Python loops**: no `for`, `while`, list/dict/set comprehensions, generator expressions, or `map`/`reduce`.\n"
                f"- Preserve exact function name `{t['fn_name']}` and argument signature."
                + ("\n- Must be cleanly differentiable with `torch.autograd.gradcheck` in float64." if t["check_grad"] else "")
            )
            code_heading = "### Slow Scalar-Loop Reference Implementation"
            thinking = (
                f"Task: Vectorize `{t['fn_name']}` ({t['title']}) derived from real OSS `{t['oss_repo']}` "
                f"(`{t['oss_file']}`).\n"
                f"1. Inspect the loop nests and rank-polymorphic tensor axes in the reference implementation. "
                f"We must preserve arbitrary leading batch dimensions `...` and eliminate all Python `for`/`while` loops and comprehensions.\n"
                f"2. Tensor contraction & broadcasting design: {t['thinking_points']}\n"
                f"3. Verification check: verify output shape matches across 2D/3D/4D batched inputs, "
                f"dtypes/devices are preserved via `new_tensor`/`zeros_like`, and gradients remain smooth."
            )
        else:
            task_instruction = (
                f"Fix the subtle **numerical stability, broadcasting, axis-reduction, and/or gradient-instability bug(s)** "
                f"in `{t['fn_name']}`.\n\n"
                f"**Requirements**:\n"
                f"- Must remain strictly **loop-free** vectorized `{fw}` code (no Python loops or comprehensions).\n"
                f"- Must match the exact mathematical specification (`atol={t['atol']}`) on BOTH standard multi-rank inputs "
                f"AND extreme-magnitude / boundary inputs (e.g., `+-800` logits, `1e7` constant offsets, `0.0` vectors, degenerate zero-area boxes, colinear vectors).\n"
                f"- Must pass `torch.autograd.gradcheck` in float64 AND produce finite (non-NaN, non-Inf) gradients on extreme inputs."
            )
            code_heading = "### Buggy Kernel to Fix"
            thinking = (
                f"Task: Debug and stabilize `{t['fn_name']}` ({t['title']}) anchored in real OSS `{t['oss_repo']}` "
                f"(`{t['oss_file']}`).\n"
                f"1. Diagnose failure modes in the buggy implementation: identify where naive `exp`/`log`/`det`/`sqrt(0)`/`acos` "
                f"or unaligned broadcasting causes float64 overflow, catastrophic cancellation, silent shape corruption, or NaN gradients.\n"
                f"2. Exact algebraic & broadcasting fix: {t['thinking_points']}\n"
                f"3. Sanity-check both forward precision on extreme inputs and backward smoothness under `torch.autograd.gradcheck` while keeping the implementation 100% loop-free."
            )

        user_prompt = (
            f"## {t['title']}\n\n"
            f"**Real OSS Source Context**: `{t['oss_repo']}` (`{t['oss_file']}`, commit `{commit_sha}`)\n"
            f"```python\n{excerpt}\n```\n\n"
            f"### Specification\n{t['spec_desc']}\n\n"
            f"{task_instruction}\n\n"
            f"{code_heading}\n"
            f"```python\n{t['prompt_code']}\n```"
        )

        row_id = f"wave28d-{split}-t1-{idx:03d}-{t['kernel_id']}"
        row = {
            "id": row_id,
            "schema": "wave28d-tensor-sparse-symbolic/v1",
            "split": split,
            "track": "vectorized-tensor-einsum",
            "language": "python",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_TRACK1},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": f"```python\n{t['gold_code']}\n```"},
                    ],
                },
            ],
            "verifier": {
                "kind": "vectorized_tensor_einsum",
                "fn_name": t["fn_name"],
                "framework": t["framework"],
                "submode": t["submode"],
                "spec_kind": t["spec_kind"],
                "shapes": t["shapes"],
                "extreme_shape": t["extreme_shape"],
                "check_grad": t["check_grad"],
                "grad_arg_indices": t["grad_arg_indices"],
                "atol": t["atol"],
                "seed": 10000 + (0 if split == "train" else 5000) + idx * 31,
                "gold_code": t["gold_code"],
            },
            "metadata": {
                "oss_repo": t["oss_repo"],
                "oss_file": t["oss_file"],
                "oss_commit": commit_sha,
                "oss_license": olib.REPO_LICENSES[t["oss_repo"]],
                "module_name": t["kernel_id"],
                "submode": t["submode"],
                "framework": t["framework"],
                "source_sha": source_sha,
                "neg_loop_code": t["neg_loop_code"],
                "neg_buggy_code": t["neg_buggy_code"],
            },
        }
        rows.append(row)
    return rows


if __name__ == "__main__":
    olib.set_lean_thread_env()
    for sp in ("train", "eval"):
        rows = build_track1_rows(sp)
        gold_ok = loop_rej = bug_rej = 0
        fails = []
        for r in rows:
            g = verify_track1_prediction(r)
            nl = verify_track1_prediction(r, f"```python\n{r['metadata']['neg_loop_code']}\n```")
            nb = verify_track1_prediction(r, f"```python\n{r['metadata']['neg_buggy_code']}\n```")
            if g["passed"]:
                gold_ok += 1
            else:
                fails.append((r["id"], "GOLD_FAIL", g))
            if not nl["passed"]:
                loop_rej += 1
            else:
                fails.append((r["id"], "LOOP_NOT_REJ", nl))
            if not nb["passed"]:
                bug_rej += 1
            else:
                fails.append((r["id"], "BUG_NOT_REJ", nb))
        print(f"[Track 1 {sp}] total={len(rows)} gold={gold_ok}/{len(rows)} loop_rej={loop_rej}/{len(rows)} bug_rej={bug_rej}/{len(rows)}")
        for f in fails[:10]:
            print("  FAIL:", f)
