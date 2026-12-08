#!/usr/bin/env python3
"""Zero-Gradient Multi-Slot Ridge Readout Probe on Tinker API (`tinker_num`).

Tests whether Inkling-2-Mini's frozen final-layer hidden states (extracted in ONE
prefill pass via `M` readout marker slots x `D=19` partition-cancelled log-odds)
already contain rich linearly-decodable continuous numerical features for:
  - Track 0: `calib_q10_decode`, `calib_visual_readback`, `calib_visual_spectral`
  - Track A: `box_qp`, `linear_system`
  - Track B: `ode_cheb`

Compares `z=0` baseline vs current `log_odds_head` vs closed-form Ridge heads at
`M=1 (19d)`, `M=4 (76d)`, and `M=8 (152d)` (choosing Ridge `lambda` strictly via
5-fold train-only CV, evaluating exact differentiable task losses on disjoint eval).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_num.log_odds_head import (
    LogOddsReadoutSpec,
    SAFE_UNUSED_SPECIAL_IDS,
    build_prompt_with_readout_slots,
    readout_single_prefill,
)
from tinker_num.train_prototype import _build_datasets, _compute_any_loss, _task_track_name


def _target_vector(task: Any) -> np.ndarray:
    if hasattr(task, "target_vec"):
        return np.asarray(task.target_vec, dtype=np.float32).reshape(-1)
    if hasattr(task, "x_star"):
        return np.asarray(task.x_star, dtype=np.float32).reshape(-1)
    if hasattr(task, "cheb_true"):
        return np.asarray(task.cheb_true, dtype=np.float32).reshape(-1)
    raise ValueError(f"Unsupported task type for Ridge target: {type(task).__name__}")


def _pad_targets(vecs: list[np.ndarray], max_dim: int) -> np.ndarray:
    out = np.zeros((len(vecs), max_dim), dtype=np.float64)
    for i, v in enumerate(vecs):
        out[i, : len(v)] = v
    return out


def _fit_ridge_cv(X: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit masked multi-output Ridge regression with bias, selecting lambda via 5-fold train CV."""
    n, d = X.shape
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xn = (X - mu) / sd
    Xa = np.concatenate([Xn, np.ones((n, 1), dtype=np.float64)], axis=1)

    lambdas = [1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    k_folds = min(5, max(2, n // 4))
    best_lam = 10.0
    best_mse = float("inf")
    reg_eye = np.eye(d + 1, dtype=np.float64)
    reg_eye[-1, -1] = 0.0  # do not regularize bias

    for lam in lambdas:
        val_errs: list[float] = []
        for f in range(k_folds):
            val_idx = np.arange(f, n, k_folds)
            tr_idx = np.setdiff1d(np.arange(n), val_idx)
            Xt, Yt = Xa[tr_idx], Y[tr_idx]
            Xv, Yv, Mv = Xa[val_idx], Y[val_idx], mask[val_idx]
            W = np.linalg.solve(Xt.T @ Xt + lam * reg_eye, Xt.T @ Yt)
            pred = Xv @ W
            diff = (pred - Yv) * Mv
            mse = float((diff ** 2).sum() / max(1.0, float(Mv.sum())))
            val_errs.append(mse)
        mean_mse = float(np.mean(val_errs))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_lam = lam

    W_full = np.linalg.solve(Xa.T @ Xa + best_lam * reg_eye, Xa.T @ Y)
    return W_full, np.concatenate([mu.reshape(-1), sd.reshape(-1)]), best_lam


def _predict_ridge(X: np.ndarray, W: np.ndarray, stats: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    mu = stats[:d].reshape(1, d)
    sd = stats[d:].reshape(1, d)
    Xn = (X - mu) / sd
    Xa = np.concatenate([Xn, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)
    return Xa @ W


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument(
        "--checkpoint",
        default="tinker://c5e6d3c8-be96-5882-b296-489b363f6de3:train:0/sampler_weights/stage17b-rl-final-000024",
    )
    ap.add_argument("--tracks", default="0,a,b")
    ap.add_argument("--num-train", type=int, default=48)
    ap.add_argument("--num-eval", type=int, default=12)
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--output", type=Path, default=Path("runs/tinker-num-ridge-probe/results.json"))
    args = ap.parse_args()

    import tinker
    from tinker_js.adapter import TinkerAdapter

    t0 = time.monotonic()
    tracks = {t.strip().lower() for t in args.tracks.split(",") if t.strip()}
    train_tasks, eval_tasks = _build_datasets(
        tracks,
        num_train=args.num_train,
        num_eval=args.num_eval,
        allow_fallback_images=False,
        scaled=False,
    )
    print(f"[ridge-probe] Loaded train={len(train_tasks)} eval={len(eval_tasks)} across tracks={sorted(tracks)}", flush=True)

    # Use 20 safe unused special tokens (D=19 log-odds per slot) shared across M=8 slots -> 1 prefill call!
    cand_pool = tuple(SAFE_UNUSED_SPECIAL_IDS[20:40])
    probe_spec = LogOddsReadoutSpec(
        num_slots=args.max_slots,
        floats_per_slot=19,
        candidate_pool=cand_pool,
        shared_candidate_ids=True,
        logit_scale=1.0,
    )
    # Also match our existing trained head candidate pool (`SAFE_UNUSED_SPECIAL_IDS[25:42]`, scale=0.2)
    head_pool = tuple(SAFE_UNUSED_SPECIAL_IDS[25:42])

    sc = tinker.ServiceClient()
    sampler = (
        sc.create_sampling_client(base_model=args.model).result()
        if args.checkpoint == "base"
        else sc.create_sampling_client(model_path=args.checkpoint).result()
    )
    adapter = TinkerAdapter({"model": args.model, "max_context_tokens": 65536, "max_tokens": 1024})
    renderer = adapter._sdk().renderer

    def _extract_features(task: Any) -> tuple[np.ndarray, np.ndarray | None]:
        img = getattr(task, "input_image", None)
        imgs = [img] if img is not None else None
        mi, pos = build_prompt_with_readout_slots(renderer, task.prompt, probe_spec, images=imgs, effort=0.0)
        feat = readout_single_prefill(sampler, mi, pos, probe_spec).cpu().numpy().astype(np.float64)
        return feat, None

    def _extract_current_head(task: Any) -> np.ndarray:
        img = getattr(task, "input_image", None)
        imgs = [img] if img is not None else None
        base_spec = task.readout_spec
        spec = LogOddsReadoutSpec(
            num_slots=base_spec.num_slots,
            floats_per_slot=base_spec.floats_per_slot,
            output_dim=base_spec.output_dim,
            candidate_pool=head_pool,
            shared_candidate_ids=True,
            logit_scale=0.2,
        )
        mi, pos = build_prompt_with_readout_slots(renderer, task.prompt, spec, images=imgs, effort=0.0)
        return readout_single_prefill(sampler, mi, pos, spec).cpu().numpy().astype(np.float64)

    all_tasks = list(train_tasks) + list(eval_tasks)
    print(f"[ridge-probe] Extracting {args.max_slots}x19={args.max_slots*19}d frozen features for {len(all_tasks)} tasks (1 prefill/task)...", flush=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        feats = list(ex.map(lambda t: _extract_features(t)[0], all_tasks))
        cur_eval_preds = list(ex.map(_extract_current_head, eval_tasks))

    X_train_all = feats[: len(train_tasks)]
    X_eval_all = feats[len(train_tasks) :]

    # Group by subtrack
    by_sub_tr: dict[str, list[tuple[Any, np.ndarray]]] = {}
    by_sub_ev: dict[str, list[tuple[Any, np.ndarray, np.ndarray]]] = {}
    for t, x in zip(train_tasks, X_train_all):
        by_sub_tr.setdefault(_task_track_name(t), []).append((t, x))
    for t, x, cp in zip(eval_tasks, X_eval_all, cur_eval_preds):
        by_sub_ev.setdefault(_task_track_name(t), []).append((t, x, cp))

    slot_widths = [s for s in (1, 4, 8) if s <= args.max_slots]
    report: dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "elapsed_extract_s": round(time.monotonic() - t0, 1),
        "subtracks": {},
    }

    print(f"\n{'SUBTRACK':34s} {'ZERO':>8s} {'CUR_HD':>8s} {'RIDGE_1':>8s} {'RIDGE_4':>8s} {'RIDGE_8':>8s} {'BEST/Z':>7s}  EXTRA")
    for sub in sorted(by_sub_ev):
        tr_rows = by_sub_tr[sub]
        ev_rows = by_sub_ev[sub]
        max_dim = max(len(_target_vector(t)) for t, _ in tr_rows + [(t, x) for t, x, _ in ev_rows])
        Y_tr = _pad_targets([_target_vector(t) for t, _ in tr_rows], max_dim)
        M_tr = np.zeros_like(Y_tr)
        for i, (t, _) in enumerate(tr_rows):
            M_tr[i, : len(_target_vector(t))] = 1.0

        # Evaluate zero baseline and current trained head
        zero_losses, cur_losses = [], []
        for t, _x, cp in ev_rows:
            d = t.readout_spec.effective_dim
            with torch.no_grad():
                zl, _ = _compute_any_loss(torch.zeros(d, dtype=torch.float32), t)
                cl, _ = _compute_any_loss(torch.tensor(cp[:d], dtype=torch.float32), t)
            zero_losses.append(float(zl.item()))
            cur_losses.append(float(cl.item()))

        sub_out: dict[str, Any] = {
            "n_train": len(tr_rows),
            "n_eval": len(ev_rows),
            "zero_loss": round(float(np.mean(zero_losses)), 5),
            "current_head_loss": round(float(np.mean(cur_losses)), 5),
            "ridge": {},
        }
        ridge_means: dict[int, float] = {}
        best_extra = {}
        for m in slot_widths:
            fdim = m * 19
            Xtr = np.stack([x[:fdim] for _, x in tr_rows], axis=0)
            Xev = np.stack([x[:fdim] for _, x, _ in ev_rows], axis=0)
            W, stats, lam = _fit_ridge_cv(Xtr, Y_tr, M_tr)
            Pev = _predict_ridge(Xev, W, stats)
            losses, extra_acc = [], {}
            for i, (t, _x, _cp) in enumerate(ev_rows):
                d = t.readout_spec.effective_dim
                with torch.no_grad():
                    rl, rm = _compute_any_loss(torch.tensor(Pev[i, :d], dtype=torch.float32), t)
                losses.append(float(rl.item()))
                for k, v in rm.items():
                    if isinstance(v, (int, float)):
                        extra_acc.setdefault(k, []).append(float(v))
            mean_l = float(np.mean(losses))
            ridge_means[m] = mean_l
            sub_out["ridge"][f"M={m}"] = {
                "feat_dim": fdim,
                "best_lambda": lam,
                "loss": round(mean_l, 5),
                "ratio_vs_zero": round(mean_l / max(sub_out["zero_loss"], 1e-9), 4),
                "metrics": {k: round(float(np.mean(vs)), 4) for k, vs in extra_acc.items()},
            }
            if m == max(slot_widths):
                best_extra = sub_out["ridge"][f"M={m}"]["metrics"]

        best_r = min(ridge_means.values())
        ratio = best_r / max(sub_out["zero_loss"], 1e-9)
        report["subtracks"][sub] = sub_out
        print(
            f"{sub:34s} {sub_out['zero_loss']:8.4f} {sub_out['current_head_loss']:8.4f} "
            f"{ridge_means.get(1, float('nan')):8.4f} {ridge_means.get(4, float('nan')):8.4f} "
            f"{ridge_means.get(8, float('nan')):8.4f} {ratio:7.3f}  {best_extra}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ridge-probe] Saved -> {args.output} (total elapsed={time.monotonic() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
