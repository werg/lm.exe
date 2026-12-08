#!/usr/bin/env python3
"""Tinker-Native Numerical Computing Spin (`tinker_num` v2):

Tests 4 concrete Tinker-API upgrades on `thinkingmachines/Inkling-2-Mini:peft:65536:free`:
  1. Exact `zero_baseline_loss` normalization across all subtracks (eliminates the 510x
     ode_cheb vs box_qp gradient imbalance).
  2. `P = 8` latent compute / pause tokens (`SAFE_UNUSED_SPECIAL_IDS[12:20]`) prepended
     right before the readout marker slots so Inkling-2-Mini's 3x looped middle layers
     get 8 extra sequential latent compute positions in 1 prefill pass.
  3. Proper numerical optimization (`lr=2e-4` cosine, `logit_scale=0.5`, stratified
     subtrack batches, no 0.25 grad-clip choke, `scaled=True` 10x real-OSS corpus).
  4. Online 2-Pass Differentiable Residual Refinement (Learned Newton / KKT Step) on
     `linear_system`, `box_qp`, and `ode_cheb`, evaluated at 1-pass, 2-pass, and 3-pass!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_num.log_odds_head import (
    LogOddsReadoutSpec,
    SAFE_UNUSED_SPECIAL_IDS,
    build_multislot_datum,
    extract_multislot_log_odds,
    readout_single_prefill,
)
from tinker_num.train_prototype import _build_datasets, _compute_any_loss, _task_track_name


PAUSE_TOKEN_IDS: tuple[int, ...] = SAFE_UNUSED_SPECIAL_IDS[12:20]  # 8 latent compute tokens
CANDIDATE_POOL: tuple[int, ...] = SAFE_UNUSED_SPECIAL_IDS[25:42]   # 17 shared candidate IDs (D=16)


def _spec_for_task(task: Any, *, logit_scale: float = 0.5) -> LogOddsReadoutSpec:
    base = task.readout_spec
    return LogOddsReadoutSpec(
        num_slots=base.num_slots,
        floats_per_slot=base.floats_per_slot,
        output_dim=base.output_dim,
        candidate_pool=CANDIDATE_POOL,
        shared_candidate_ids=True,
        logit_scale=logit_scale,
    )


def _build_mi_with_pause(
    renderer: Any,
    text_prompt: str,
    spec: LogOddsReadoutSpec,
    *,
    images: Sequence[Any] | None = None,
    num_pause_tokens: int = 8,
    use_pretrained_markers: bool = False,
    tokenizer: Any = None,
) -> tuple[Any, list[int]]:
    from tinker import types

    messages: list[dict[str, Any]] = []
    if images:
        parts: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        parts.append({"type": "text", "text": text_prompt})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": text_prompt})

    base_mi = renderer.build_generation_prompt(messages, effort=0.0)
    base_len = int(base_mi.length)
    if use_pretrained_markers and tokenizer is not None:
        # Use well-conditioned pretrained ASCII single-token IDs (never frozen uninitialized <|unused_*|>!)
        dot_ids = tokenizer.encode(" .", add_special_tokens=False)
        eq_ids = tokenizer.encode(" =", add_special_tokens=False)
        pause_tok = int(dot_ids[-1])
        marker_tok = int(eq_ids[-1])
        pause_ids = [pause_tok] * max(0, int(num_pause_tokens))
        marker_ids = [marker_tok] * spec.num_slots
    else:
        pause_ids = list(PAUSE_TOKEN_IDS[: max(0, min(len(PAUSE_TOKEN_IDS), num_pause_tokens))])
        marker_ids = spec.slot_marker_ids()
    chunks = list(base_mi.chunks)
    chunks.append(types.EncodedTextChunk(tokens=pause_ids + marker_ids))
    full_mi = types.ModelInput(chunks=chunks)
    start = base_len + len(pause_ids)
    readout_positions = [start + i for i in range(spec.num_slots)]
    return full_mi, readout_positions


def _fmt_short_vec(v: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(x):.4g}" for x in v.reshape(-1)) + "]"


def _build_residual_refinement_prompt(task: Any, x_cur: np.ndarray) -> tuple[str, float]:
    """Build exact physics-residual feedback prompt for Pass 2/3 learned Newton correction."""
    tname = _task_track_name(task)
    if tname == "track_a/linear_system":
        r = task.A @ x_cur - task.b
        rel_r = float(np.linalg.norm(r) / max(float(np.linalg.norm(task.b)), 1e-8))
        extra = (
            f"\n\n[ITERATIVE NEWTON CORRECTION]\n"
            f"Current iterate x_cur = {_fmt_short_vec(x_cur)}\n"
            f"Exact residual r = A @ x_cur - b = {_fmt_short_vec(r)} (rel_res={rel_r:.4g})\n"
            f"Output ONLY the additive Newton correction delta_x such that x_next = x_cur + delta_x solves A x = b."
        )
        return task.prompt + extra, rel_r
    if tname == "track_a/box_qp":
        x_proj = np.clip(x_cur, task.lower, task.upper)
        grad = task.A @ x_proj + task.b
        eigmax = float(max(np.linalg.eigvalsh(task.A)[-1], 1e-6))
        step = 1.0 / eigmax
        kkt_vec = x_proj - np.clip(x_proj - step * grad, task.lower, task.upper)
        kkt_norm = float(np.linalg.norm(kkt_vec))
        extra = (
            f"\n\n[ITERATIVE PROJECTED-KKT CORRECTION]\n"
            f"Current projected iterate x_cur = {_fmt_short_vec(x_proj)}\n"
            f"Gradient g = Q @ x_cur + c = {_fmt_short_vec(grad)}\n"
            f"Projected KKT step -kkt_vec = {_fmt_short_vec(-kkt_vec)} (kkt_norm={kkt_norm:.4g})\n"
            f"Output ONLY the additive correction delta_x such that x_next = x_cur + delta_x minimizes the box-QP."
        )
        return task.prompt + extra, kkt_norm
    if tname == "track_b/ode_cheb":
        from tinker_num.track_b_ode_pde import eval_cheb_trajectory_torch

        with torch.no_grad():
            u_pred, du_pred = eval_cheb_trajectory_torch(
                torch.tensor(x_cur, dtype=torch.float32),
                float(task.t_end),
            )
            u_np = u_pred.cpu().numpy()
            du_np = du_pred.cpu().numpy()
            ic_err = u_np[0] - task.u0
        extra = (
            f"\n\n[ITERATIVE CHEBYSHEV ODE CORRECTION]\n"
            f"Current Chebyshev coeffs c_cur = {_fmt_short_vec(x_cur)}\n"
            f"Predicted u(0) - u0 = {_fmt_short_vec(ic_err)}, u_mid = {_fmt_short_vec(u_np[len(u_np)//2])}, "
            f"du_mid = {_fmt_short_vec(du_np[len(du_np)//2])}\n"
            f"Output ONLY the additive Chebyshev coefficient correction delta_c so c_next = c_cur + delta_c satisfies the ODE and IC."
        )
        return task.prompt + extra, float(np.linalg.norm(ic_err))
    return task.prompt, 0.0


def _zero_loss_for_task(task: Any) -> float:
    d = task.readout_spec.effective_dim
    with torch.no_grad():
        zl, _ = _compute_any_loss(torch.zeros(d, dtype=torch.float32), task)
    return max(float(zl.item()), 1e-4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument(
        "--init-checkpoint",
        default="tinker://c5e6d3c8-be96-5882-b296-489b363f6de3:train:0/weights/stage17b-rl-final-000024",
        help="Training weights URI to fork from, or 'base'",
    )
    ap.add_argument("--tracks", default="0,a,b,c,d,f")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--grad-clip-norm", type=float, default=1.0)
    ap.add_argument("--logit-scale", type=float, default=0.5)
    ap.add_argument("--pause-tokens", type=int, default=8)
    ap.add_argument("--use-pretrained-markers", action="store_true")
    ap.add_argument("--num-train", type=int, default=36)
    ap.add_argument("--num-eval", type=int, default=12)
    ap.add_argument("--scaled", action="store_true", default=True)
    ap.add_argument("--no-scaled", action="store_false", dest="scaled")
    ap.add_argument("--newton-every", type=int, default=2, help="Run online 2-pass residual Newton batch every N steps")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/tinker-num-spin-v1"))
    ap.add_argument("--prune-checkpoint", action="store_true", help="Delete remote training weights after eval (keep sampler only)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tracks = {t.strip().lower() for t in args.tracks.split(",") if t.strip()}
    train_tasks, eval_tasks = _build_datasets(
        tracks,
        num_train=args.num_train,
        num_eval=args.num_eval,
        allow_fallback_images=False,
        scaled=args.scaled,
    )

    # Precompute exact zero_baseline_loss for every train & eval task for exact 1.00 loss balancing!
    train_zero: list[float] = [_zero_loss_for_task(t) for t in train_tasks]
    eval_zero: list[float] = [_zero_loss_for_task(t) for t in eval_tasks]

    by_sub_tr: dict[str, list[int]] = {}
    for i, t in enumerate(train_tasks):
        by_sub_tr.setdefault(_task_track_name(t), []).append(i)
    subtracks = sorted(by_sub_tr.keys())
    newton_subtracks = [s for s in ("track_a/linear_system", "track_a/box_qp", "track_b/ode_cheb") if s in by_sub_tr]

    print(
        f"[num-spin] Loaded train={len(train_tasks)} eval={len(eval_tasks)} across {len(subtracks)} subtracks "
        f"(pause={args.pause_tokens}, lr={args.lr}, scale={args.logit_scale}, newton={newton_subtracks})",
        flush=True,
    )
    if args.dry_run:
        # Verify residual prompt builder locally on 1 task of each Newton subtrack
        for s in newton_subtracks:
            t = train_tasks[by_sub_tr[s][0]]
            d = t.readout_spec.effective_dim
            rp, rn = _build_residual_refinement_prompt(t, np.zeros(d, dtype=np.float32))
            print(f"  [dry-run] {s}: zero_loss={train_zero[by_sub_tr[s][0]]:.4f}, res_norm={rn:.4g}, prompt_tail={rp[-120:]!r}")
        return 0

    import tinker
    from tinker import types
    from tinker_js.adapter import TinkerAdapter

    sc = tinker.ServiceClient()
    if args.init_checkpoint == "base":
        tc = sc.create_lora_training_client(
            base_model=args.model, rank=32, seed=42, train_mlp=True, train_attn=True, train_unembed=True
        ).result()
    else:
        tc = sc.create_training_client_from_state(args.init_checkpoint).result()

    adapter = TinkerAdapter({"model": args.model, "max_context_tokens": 65536, "max_tokens": 1024})
    renderer = adapter._sdk().renderer
    tokenizer = adapter._sdk().tokenizer

    def _prep_one(task: Any, zloss: float, prompt_override: str | None = None):
        img = getattr(task, "input_image", None)
        imgs = [img] if img is not None else None
        spec = _spec_for_task(task, logit_scale=args.logit_scale)
        mi, pos = _build_mi_with_pause(
            renderer,
            prompt_override if prompt_override is not None else task.prompt,
            spec,
            images=imgs,
            num_pause_tokens=args.pause_tokens,
            use_pretrained_markers=args.use_pretrained_markers,
            tokenizer=tokenizer,
        )
        datum = build_multislot_datum(mi, pos, spec)
        return task, spec, mi, pos, datum, zloss

    # Pre-render eval tasks once; render train tasks lazily with cache (avoids huge RAM on scaled=True!)
    prep_cache: dict[int, tuple[Any, ...]] = {}

    def _get_train_item(idx: int):
        if idx not in prep_cache:
            prep_cache[idx] = _prep_one(train_tasks[idx], train_zero[idx])
        return prep_cache[idx]

    prepared_eval = [_prep_one(t, zl) for t, zl in zip(eval_tasks, eval_zero)]

    rng = np.random.default_rng(42)
    history: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        warmup = max(2, args.steps // 8)
        if step <= warmup:
            cur_lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            cur_lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))

        # Stratified balanced batch across ALL subtracks!
        chosen_idxs: list[int] = []
        perm_subs = list(subtracks)
        rng.shuffle(perm_subs)
        while len(chosen_idxs) < args.batch_size:
            for s in perm_subs:
                if len(chosen_idxs) >= args.batch_size:
                    break
                pool = by_sub_tr[s]
                chosen_idxs.append(int(pool[int(rng.integers(0, len(pool)))]))

        batch_items = [_get_train_item(i) for i in chosen_idxs]
        datums = [it[4] for it in batch_items]

        step_norm_losses: dict[str, list[float]] = {}
        pass1_preds: list[tuple[Any, np.ndarray, float]] = []

        def _pass1_loss(_data, lp_list):
            total = torch.tensor(0.0)
            for (task, spec, _mi, pos, _d, zloss), lp in zip(batch_items, lp_list):
                z = extract_multislot_log_odds(lp, pos, spec)
                raw_loss, _m = _compute_any_loss(z, task)
                norm_loss = torch.log1p(torch.clamp(raw_loss / zloss, max=20.0))
                total = total + norm_loss
                tname = _task_track_name(task)
                step_norm_losses.setdefault(tname, []).append(float((raw_loss / zloss).detach().item()))
                if tname in newton_subtracks:
                    pass1_preds.append((task, z.detach().cpu().numpy().astype(np.float32), zloss))
            total = total / max(1, len(lp_list))
            return total, {"norm_loss": float(total.detach().item())}

        tc.forward_backward_custom(datums, _pass1_loss).result()

        # Optional Pass-2 online differentiable Newton residual refinement in the SAME step!
        newton_ratios: dict[str, list[float]] = {}
        if args.newton_every > 0 and step % args.newton_every == 0 and pass1_preds:
            p2_items = []
            for task, x0, zloss in pass1_preds:
                # Mix 50% on-policy x0 and 50% perturbed x_star so Newton corrector learns both coarse & fine steps!
                if float(rng.random()) < 0.5:
                    x_base = x0
                else:
                    x_true = np.asarray(
                        task.x_star if hasattr(task, "x_star") else task.cheb_true, dtype=np.float32
                    ).reshape(-1)
                    noise_scale = float(rng.choice([0.05, 0.15, 0.35]))
                    x_base = x_true + rng.normal(0.0, noise_scale * max(float(np.std(x_true)), 0.2), size=x_true.shape).astype(np.float32)
                p2_prompt, _rn = _build_residual_refinement_prompt(task, x_base)
                p2_it = _prep_one(task, zloss, prompt_override=p2_prompt)
                p2_items.append((p2_it, x_base))

            p2_datums = [it[0][4] for it in p2_items]

            def _pass2_loss(_data, lp_list):
                total = torch.tensor(0.0)
                for ((task, spec, _mi, pos, _d, zloss), x_base), lp in zip(p2_items, lp_list):
                    delta_z = extract_multislot_log_odds(lp, pos, spec)
                    x_next = torch.tensor(x_base, dtype=torch.float32) + delta_z
                    raw_loss, _m = _compute_any_loss(x_next, task)
                    norm_loss = torch.log1p(torch.clamp(raw_loss / zloss, max=20.0))
                    total = total + 0.5 * norm_loss
                    newton_ratios.setdefault(_task_track_name(task), []).append(float((raw_loss / zloss).detach().item()))
                total = total / max(1, len(lp_list))
                return total, {"newton_norm_loss": float(total.detach().item())}

            tc.forward_backward_custom(p2_datums, _pass2_loss).result()

        tc.optim_step(
            types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, grad_clip_norm=args.grad_clip_norm)
        ).result()
        mean_all = float(np.mean([v for vs in step_norm_losses.values() for v in vs]))
        row = {
            "step": step,
            "lr": round(cur_lr, 7),
            "mean_ratio_vs_zero": round(mean_all, 4),
            "by_subtrack_ratio": {k: round(float(np.mean(v)), 4) for k, v in sorted(step_norm_losses.items())},
            "newton_pass2_ratio": {k: round(float(np.mean(v)), 4) for k, v in sorted(newton_ratios.items())},
        }
        history.append(row)
        if step == 1 or step % 5 == 0 or step == args.steps:
            n_str = f" newton={row['newton_pass2_ratio']}" if row["newton_pass2_ratio"] else ""
            print(f"[num-spin] step {step:2d}/{args.steps} lr={cur_lr:.2e} mean_ratio={mean_all:.4f}{n_str}", flush=True)

    # Save sampler & evaluate held-out eval (Pass 1 + Pass 2 + Pass 3 iterated Newton!)
    sampler_saved = tc.save_weights_for_sampler(name="tinker-num-spin-v1-final").result()
    sampler = sc.create_sampling_client(model_path=sampler_saved.path).result()
    print(f"[num-spin] Evaluating {len(prepared_eval)} held-out eval tasks on {sampler_saved.path}...", flush=True)

    def _eval_one(item):
        task, spec, mi, pos, _d, zloss = item
        tname = _task_track_name(task)
        z1 = readout_single_prefill(sampler, mi, pos, spec)
        with torch.no_grad():
            l1, m1 = _compute_any_loss(z1, task)
        out = {
            "subtrack": tname,
            "zero_loss": zloss,
            "pass1_loss": float(l1.item()),
            "pass1_ratio": float(l1.item()) / zloss,
            "pass1_metrics": {k: float(v) for k, v in m1.items() if isinstance(v, (int, float))},
        }
        if tname in newton_subtracks:
            x_cur = z1.detach().cpu().numpy().astype(np.float32)
            for p_idx in (2, 3):
                p_prompt, _rn = _build_residual_refinement_prompt(task, x_cur)
                img = getattr(task, "input_image", None)
                imgs = [img] if img is not None else None
                mi_p, pos_p = _build_mi_with_pause(
                    renderer,
                    p_prompt,
                    spec,
                    images=imgs,
                    num_pause_tokens=args.pause_tokens,
                    use_pretrained_markers=args.use_pretrained_markers,
                    tokenizer=tokenizer,
                )
                dz = readout_single_prefill(sampler, mi_p, pos_p, spec).detach().cpu().numpy().astype(np.float32)
                x_cur = x_cur + dz
                with torch.no_grad():
                    lp, mp = _compute_any_loss(torch.tensor(x_cur, dtype=torch.float32), task)
                out[f"pass{p_idx}_loss"] = float(lp.item())
                out[f"pass{p_idx}_ratio"] = float(lp.item()) / zloss
                out[f"pass{p_idx}_metrics"] = {k: float(v) for k, v in mp.items() if isinstance(v, (int, float))}
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        eval_rows = list(ex.map(_eval_one, prepared_eval))

    by_sub_eval: dict[str, list[dict[str, Any]]] = {}
    for r in eval_rows:
        by_sub_eval.setdefault(r["subtrack"], []).append(r)

    eval_summary: dict[str, Any] = {}
    print(f"\n{'SUBTRACK':34s} {'ZERO':>8s} {'PASS1':>8s} {'P1/Z':>7s} {'PASS2':>8s} {'PASS3':>8s}  EXTRA")
    beat_count = 0
    for sub in sorted(by_sub_eval):
        rows = by_sub_eval[sub]
        z_m = float(np.mean([r["zero_loss"] for r in rows]))
        p1_m = float(np.mean([r["pass1_loss"] for r in rows]))
        p1_r = p1_m / max(z_m, 1e-9)
        p2_m = float(np.mean([r["pass2_loss"] for r in rows])) if "pass2_loss" in rows[0] else None
        p3_m = float(np.mean([r["pass3_loss"] for r in rows])) if "pass3_loss" in rows[0] else None
        best_l = min(x for x in (p1_m, p2_m, p3_m) if x is not None)
        if best_l < z_m:
            beat_count += 1
        m_keys = list(rows[0]["pass1_metrics"].keys())
        extra = {k: round(float(np.mean([r["pass1_metrics"][k] for r in rows])), 4) for k in m_keys}
        if p3_m is not None:
            extra_p3 = {k: round(float(np.mean([r["pass3_metrics"][k] for r in rows])), 4) for k in rows[0]["pass3_metrics"]}
        else:
            extra_p3 = None
        eval_summary[sub] = {
            "count": len(rows),
            "zero_loss": round(z_m, 5),
            "pass1_loss": round(p1_m, 5),
            "pass1_ratio_vs_zero": round(p1_r, 4),
            "pass2_loss": round(p2_m, 5) if p2_m is not None else None,
            "pass2_ratio_vs_zero": round(p2_m / max(z_m, 1e-9), 4) if p2_m is not None else None,
            "pass3_loss": round(p3_m, 5) if p3_m is not None else None,
            "pass3_ratio_vs_zero": round(p3_m / max(z_m, 1e-9), 4) if p3_m is not None else None,
            "pass1_metrics": extra,
            "pass3_metrics": extra_p3,
        }
        p2_s = f"{p2_m:8.4f}" if p2_m is not None else "       -"
        p3_s = f"{p3_m:8.4f}" if p3_m is not None else "       -"
        print(f"{sub:34s} {z_m:8.4f} {p1_m:8.4f} {p1_r:7.3f} {p2_s} {p3_s}  {extra_p3 or extra}")

    print(f"\n[num-spin] Subtracks beating zero baseline: {beat_count}/{len(by_sub_eval)} | elapsed={time.monotonic() - t0:.1f}s", flush=True)
    summary = {
        "model": args.model,
        "init_checkpoint": args.init_checkpoint,
        "sampler_checkpoint": sampler_saved.path,
        "steps": args.steps,
        "lr": args.lr,
        "pause_tokens": args.pause_tokens,
        "logit_scale": args.logit_scale,
        "beat_zero": f"{beat_count}/{len(by_sub_eval)}",
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "eval_summary": eval_summary,
        "history": history,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.prune_checkpoint:
        try:
            tinker.RestClient().delete_checkpoint_from_tinker_path(sampler_saved.path).result()
            print(f"[num-spin] Pruned experimental sampler {sampler_saved.path}", flush=True)
        except Exception as exc:
            print(f"[num-spin] Warning: failed to prune {sampler_saved.path}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
