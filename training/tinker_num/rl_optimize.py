#!/usr/bin/env python3
"""Stage 2 End-to-End Continuous-Action RL (Antithetic GRPO / REINFORCE) for `tinker_num`.

After Stage 1 differentiable SFT warm-starts the Log-Odds Cancellation Head (`train_prototype.py`),
this module optimizes ANY non-differentiable or global reward `R(a, task)` (held-out 0-1 ML
accuracy, F1, sparse KKT feasibility, black-box optimization objective, or visual SSIM) directly
inside Tinker's `forward_backward_custom`:

  1. Model produces continuous action mean `mu = extract_multislot_log_odds(lp, pos, spec)`.
  2. Sample `G` antithetic Gaussian exploration actions `a_g = mu.detach() +/- sigma * eps_g`.
  3. Grade all `G` actions locally against exact non-differentiable reward `r_g = R(a_g, task)`.
  4. Group-normalize advantages `A_g = (r_g - mean(r)) / (std(r) + 1e-6)` (GRPO).
  5. Exact Gaussian policy-gradient surrogate loss + optional KL anchor to Stage 1 reference:
       L_pg(mu) = (1 / G) * sum_g A_g * (||a_g - mu||^2 / (2 * sigma^2))
                + kl_coef * ||mu - mu_ref||^2

Zero Tinker sampling round-trips per RL step: `G=16` continuous rollouts execute on local CPUs
inside a single `forward_backward_custom` step!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_num.log_odds_head import (  # noqa: E402
    build_multislot_datum,
    build_prompt_with_readout_slots,
    extract_multislot_log_odds,
    readout_single_prefill,
)
from tinker_num.train_prototype import (  # noqa: E402
    DEFAULT_MODEL,
    _build_datasets,
    _task_track_name,
    compute_any_rl_reward,
)


def continuous_grpo_step_loss(
    mu: torch.Tensor,
    task: Any,
    *,
    reward_fn: Callable[[torch.Tensor, Any], float] = compute_any_rl_reward,
    group_size: int = 16,
    sigma: float = 0.15,
    kl_coef: float = 0.02,
    mu_ref: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact Antithetic Continuous-Action GRPO surrogate loss around `mu`."""
    half_g = max(1, group_size // 2)
    dim = mu.shape[0]
    eps_half = torch.randn((half_g, dim), dtype=mu.dtype, device=mu.device, generator=generator)
    eps = torch.cat([eps_half, -eps_half], dim=0)  # [2 * half_g, dim] antithetic variance reduction
    mu_det = mu.detach()

    actions: list[torch.Tensor] = []
    rewards: list[float] = []
    for g in range(eps.shape[0]):
        a_g = mu_det + sigma * eps[g]
        r_g = float(reward_fn(a_g, task))
        actions.append(a_g)
        rewards.append(r_g if math.isfinite(r_g) else 0.0)

    r_center = float(reward_fn(mu_det, task))
    r_arr = torch.tensor(rewards, dtype=mu.dtype, device=mu.device)
    r_mean = float(r_arr.mean().item())
    r_std = float(r_arr.std(unbiased=False).item())

    if r_std < 1e-8:
        # Flat reward group -> zero PG gradient (pure KL anchor if present)
        pg_loss = (mu * 0.0).sum()
    else:
        adv = (r_arr - r_arr.mean()) / (r_arr.std(unbiased=False) + 1e-6)  # [G]
        act_mat = torch.stack(actions, dim=0)                               # [G, dim]
        # Note: gradient of (adv * ||a_g - mu||^2 / (2 sigma^2)) w.r.t. mu is
        # -adv * (a_g - mu) / sigma^2, which moves mu TOWARD positive-advantage actions!
        sq_dist = torch.sum((act_mat - mu.unsqueeze(0)) ** 2, dim=-1)       # [G]
        pg_loss = torch.mean(adv * (sq_dist / (2.0 * sigma * sigma)))

    kl_loss = torch.tensor(0.0, dtype=mu.dtype, device=mu.device)
    if mu_ref is not None and kl_coef > 0.0:
        kl_loss = kl_coef * torch.mean((mu - mu_ref.to(dtype=mu.dtype, device=mu.device)) ** 2)

    return pg_loss + kl_loss, {
        "center_reward": r_center,
        "group_mean_reward": r_mean,
        "group_best_reward": float(max(rewards)),
        "group_std_reward": r_std,
    }


def run_local_rl_dry_run(tracks: set[str], steps: int = 30, group_size: int = 16) -> dict[str, Any]:
    """Verify Antithetic Continuous-Action GRPO increases non-differentiable rewards on local CPU."""
    train_tasks, _ = _build_datasets(tracks, num_train=12, num_eval=4, allow_fallback_images=True)
    reps: dict[str, Any] = {}
    for t in train_tasks:
        reps.setdefault(_task_track_name(t), t)

    gen = torch.Generator().manual_seed(77)
    report: dict[str, Any] = {"mode": "rl-dry-run-local", "group_size": group_size, "subtracks": {}}
    for name, task in sorted(reps.items()):
        spec = task.readout_spec
        T = spec.num_slots + 2
        positions = list(range(2, 2 + spec.num_slots))
        logits = torch.zeros((T, spec.k_width), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.08)

        with torch.no_grad():
            z0 = extract_multislot_log_odds(torch.log_softmax(logits, dim=-1), positions, spec)
            init_reward = compute_any_rl_reward(z0, task)

        best_reward = init_reward
        for s in range(steps):
            opt.zero_grad()
            mu = extract_multislot_log_odds(torch.log_softmax(logits, dim=-1), positions, spec)
            sigma = 0.25 * (0.4 + 0.6 * (1.0 - s / max(1, steps)))
            loss, m = continuous_grpo_step_loss(mu, task, group_size=group_size, sigma=sigma, kl_coef=0.0, generator=gen)
            loss.backward()
            assert logits.grad is not None and torch.isfinite(logits.grad).all()
            opt.step()
            best_reward = max(best_reward, m["center_reward"])

        with torch.no_grad():
            zf = extract_multislot_log_odds(torch.log_softmax(logits, dim=-1), positions, spec)
            final_reward = compute_any_rl_reward(zf, task)
        report["subtracks"][name] = {
            "initial_reward": round(init_reward, 4),
            "final_reward": round(final_reward, 4),
            "best_reward": round(max(best_reward, final_reward), 4),
            "gain": round(final_reward - init_reward, 4),
        }
    return report


def run_live_tinker_rl(
    *,
    checkpoint: str,
    tracks: set[str],
    steps: int,
    batch_size: int,
    group_size: int,
    sigma: float,
    lr: float,
    output_dir: Path,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run Stage 2 End-to-End Continuous-Action GRPO on Tinker starting from a Stage 1 checkpoint."""
    import tinker
    from tinker import types
    from tinker_js.adapter import TinkerAdapter

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    train_tasks, eval_tasks = _build_datasets(tracks, num_train=36, num_eval=12, allow_fallback_images=False)

    sc = tinker.ServiceClient()
    try:
        tc = sc.create_training_client_from_state_with_optimizer(path=checkpoint, base_model=model).result()
        adapter = TinkerAdapter({"model": model, "max_context_tokens": 65536, "max_tokens": 1024})
        renderer = adapter._sdk().renderer

        def _prep(task: Any):
            img = getattr(task, "input_image", None)
            imgs = [img] if img is not None else None
            mi, pos = build_prompt_with_readout_slots(renderer, task.prompt, task.readout_spec, images=imgs, effort=0.0)
            datum = build_multislot_datum(mi, pos, task.readout_spec)
            return task, mi, pos, datum

        prepared_train = [_prep(t) for t in train_tasks]
        prepared_eval = [_prep(t) for t in eval_tasks]

        rng = np.random.default_rng(123)
        gen = torch.Generator().manual_seed(123)
        history: list[dict[str, Any]] = []

        for step in range(1, steps + 1):
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps))))
            cur_sigma = sigma * (0.35 + 0.65 * (1.0 - (step - 1) / max(1, steps)))
            idxs = rng.choice(len(prepared_train), size=min(batch_size, len(prepared_train)), replace=False)
            batch_items = [prepared_train[int(i)] for i in idxs]
            datums = [item[3] for item in batch_items]

            step_rews: dict[str, list[float]] = {}

            def _rl_loss(data, lp_list):
                total = torch.tensor(0.0)
                for (task, _mi, pos, _d), lp in zip(batch_items, lp_list):
                    mu = extract_multislot_log_odds(lp, pos, task.readout_spec)
                    l_i, m_i = continuous_grpo_step_loss(
                        mu, task, group_size=group_size, sigma=cur_sigma, kl_coef=0.0, generator=gen
                    )
                    total = total + l_i
                    step_rews.setdefault(_task_track_name(task), []).append(m_i["center_reward"])
                return total / max(1, len(lp_list)), {"rl_loss": float((total / max(1, len(lp_list))).detach().item())}

            tc.forward_backward_custom(datums, _rl_loss).result()
            tc.optim_step(types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95)).result()
            row = {
                "step": step,
                "lr": round(cur_lr, 7),
                "sigma": round(cur_sigma, 4),
                "mean_reward": {k: round(float(np.mean(v)), 4) for k, v in sorted(step_rews.items())},
            }
            history.append(row)
            if step == 1 or step % 5 == 0 or step == steps:
                print(f"[tinker_num_rl] step {step:3d}/{steps} {row['mean_reward']}", flush=True)

        saved = tc.save_state(name="tinker-num-rl-final").result()
        sampler_saved = tc.save_weights_for_sampler(name="tinker-num-rl-final").result()
        sampler = sc.create_sampling_client(model_path=sampler_saved.path).result()

        eval_rews: dict[str, list[float]] = {}
        for task, mi, pos, _d in prepared_eval:
            z_inf = readout_single_prefill(sampler, mi, pos, task.readout_spec)
            eval_rews.setdefault(_task_track_name(task), []).append(compute_any_rl_reward(z_inf, task))

        summary = {
            "model": model,
            "origin_checkpoint": checkpoint,
            "training_checkpoint": saved.path,
            "sampler_checkpoint": sampler_saved.path,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "eval_mean_reward": {k: round(float(np.mean(v)), 4) for k, v in sorted(eval_rews.items())},
            "history": history,
        }
        (output_dir / "rl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        try:
            sc.close("success", "tinker-num-rl").result()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", default="a,b,c,d,e,f")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "runs" / "tinker-num-prototype")
    ap.add_argument("--dry-run-local", action="store_true")
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args(argv)

    tracks = {p.strip().lower() for p in args.tracks.split(",") if p.strip()}
    if args.dry_run_local or not args.live:
        print(json.dumps(run_local_rl_dry_run(tracks, steps=args.steps, group_size=args.group_size), indent=2))
        return 0
    if not args.checkpoint:
        raise ValueError("--checkpoint is required for --live RL")
    res = run_live_tinker_rl(
        checkpoint=args.checkpoint,
        tracks=tracks,
        steps=args.steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        sigma=args.sigma,
        lr=args.lr,
        output_dir=args.output_dir,
    )
    print(json.dumps(res["eval_mean_reward"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
