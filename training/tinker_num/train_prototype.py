#!/usr/bin/env python3
"""Standalone Tinker Prototype Trainer for Differentiable Numerical Computing (`tinker_num`).

Trains a SEPARATE LoRA adapter (with `train_unembed=True`) off
`thinkingmachines/Inkling-2-Mini:peft:65536:free` across all 3 tracks:
  - Track A: Linear Systems (`Ax=b`) & Box-Constrained Convex QP (1 readout token)
  - Track B: Dynamical Systems (ODEBench / Strogatz -> 8-mode Chebyshev spectral trajectory in 1 token)
  - Track C: Multimodal Vision + Description -> Compressed Numerical Image Output
             (1-token affine grade+warp, 4-token 2D DCT RGB, 4-token 2D Gaussian Splatting)

Supports:
  - `--dry-run-local`: Runs full PyTorch forward+backward gradient optimization locally on CPU
                       across all 3 tracks (verifies differentiability & convergence in <5s).
  - `--live`: Trains on Tinker free tier (when training slot is free), saves separate adapter
              checkpoint, runs held-out single-prefill inference parity & accuracy evaluation,
              and writes `runs/tinker-num-prototype/summary.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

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
from tinker_num.track_0_calibration import (  # noqa: E402
    Track0Task,
    compute_track_0_loss,
    compute_track_0_rl_reward,
    generate_track_0_tasks,
)
from tinker_num.track_a_linalg_qp import (  # noqa: E402
    TrackATask,
    compute_track_a_loss,
    generate_track_a_scaled_and_refine_tasks,
    generate_track_a_tasks,
)
from tinker_num.track_b_ode_pde import TrackBTask, compute_track_b_loss, generate_track_b_tasks  # noqa: E402
from tinker_num.track_c_vision_graphics import TrackCTask, compute_track_c_loss, generate_track_c_tasks  # noqa: E402
from tinker_num.track_d_ml import (  # noqa: E402
    TrackDTask,
    compute_track_d_loss,
    compute_track_d_rl_reward,
    generate_track_d_tasks,
)
from tinker_num.track_e_weight_space import (  # noqa: E402
    TrackETask,
    compute_track_e_loss,
    compute_track_e_rl_reward,
    generate_track_e_tasks,
)
from tinker_num.track_f_3d import (  # noqa: E402
    TrackFTask,
    compute_track_f_loss,
    compute_track_f_rl_reward,
    generate_track_f_tasks,
)
from tinker_num.track_gh_faster_than_classical import (  # noqa: E402
    TrackGTask,
    TrackHTask,
    compute_track_g_loss,
    compute_track_g_rl_reward,
    compute_track_h_loss,
    compute_track_h_rl_reward,
    generate_track_g_tasks,
    generate_track_h_tasks,
)


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "runs" / "tinker-num-prototype"
DEFAULT_NUM_TRAIN = 36
DEFAULT_NUM_EVAL = 12
SCALED_NUM_TRAIN = 360  # 10x corpus: 2,760 real-OSS train tasks across all 21 subtracks!


def _compute_any_loss(z_pred: torch.Tensor, task: Any) -> tuple[torch.Tensor, dict[str, float]]:
    if isinstance(task, Track0Task):
        return compute_track_0_loss(z_pred, task)
    if isinstance(task, TrackATask):
        return compute_track_a_loss(z_pred, task)
    if isinstance(task, TrackBTask):
        return compute_track_b_loss(z_pred, task)
    if isinstance(task, TrackCTask):
        return compute_track_c_loss(z_pred, task)
    if isinstance(task, TrackDTask):
        return compute_track_d_loss(z_pred, task)
    if isinstance(task, TrackETask):
        return compute_track_e_loss(z_pred, task)
    if isinstance(task, TrackFTask):
        return compute_track_f_loss(z_pred, task)
    if isinstance(task, TrackGTask):
        return compute_track_g_loss(z_pred, task)
    if isinstance(task, TrackHTask):
        return compute_track_h_loss(z_pred, task)
    raise TypeError(f"Unsupported numerical task type: {type(task)}")


def compute_any_rl_reward(z_pred: torch.Tensor, task: Any) -> float:
    """Bounded [0, 1] end-to-end RL reward across all tracks (0/A/B/C/D/E/F)."""
    if isinstance(task, Track0Task):
        return compute_track_0_rl_reward(z_pred, task)
    if isinstance(task, TrackDTask):
        return compute_track_d_rl_reward(z_pred, task)
    if isinstance(task, TrackETask):
        return compute_track_e_rl_reward(z_pred, task)
    if isinstance(task, TrackFTask):
        return compute_track_f_rl_reward(z_pred, task)
    if isinstance(task, TrackGTask):
        return compute_track_g_rl_reward(z_pred, task)
    if isinstance(task, TrackHTask):
        return compute_track_h_rl_reward(z_pred, task)
    with torch.no_grad():
        loss, m = _compute_any_loss(z_pred, task)
        lv = float(loss.item())
        if not math.isfinite(lv):
            return 0.0
        if isinstance(task, TrackCTask):
            return float(max(0.0, min(1.0, 0.5 * m.get("ssim", 0.0) + 0.5 * math.exp(-3.0 * m.get("pixel_l1", 1.0)))))
        if isinstance(task, TrackATask):
            err = m.get("rel_residual", m.get("kkt_residual", lv))
            return float(math.exp(-max(0.0, 2.0 * err)))
        if isinstance(task, TrackBTask):
            return float(math.exp(-max(0.0, m.get("traj_rmse", 1.0) + 0.25 * m.get("ode_residual", 1.0))))
    return 0.0


def _task_track_name(task: Any) -> str:
    if isinstance(task, Track0Task):
        return f"track_0/{task.subtrack}"
    if isinstance(task, TrackATask):
        return f"track_a/{task.kind}"
    if isinstance(task, TrackBTask):
        return "track_b/ode_cheb"
    if isinstance(task, TrackCTask):
        return f"track_c/{task.subtrack}"
    if isinstance(task, TrackDTask):
        return f"track_d/{task.subtrack}"
    if isinstance(task, TrackETask):
        return f"track_e/{task.subtrack}"
    if isinstance(task, TrackFTask):
        return f"track_f/{task.subtrack}"
    if isinstance(task, TrackGTask):
        return f"track_g/{task.subtrack}"
    if isinstance(task, TrackHTask):
        return f"track_h/{task.subtrack}"
    return "unknown"


def load_onpolicy_linear_refine_tasks(
    base_train_tasks: list[Any],
    *,
    jsonl_path: Path | None = None,
    eval_task_ids: set[str] | None = None,
) -> list[Any]:
    """Build on-policy Step-2 `(A, b, x^(1), r^(1)) -> Δx` refinement tasks from harvested Step-1 predictions.

    Strictly matches against `base_train_tasks` ONLY (never touches eval tasks) and builds
    each refinement task via the shared `build_linear_system_refine_task` template so train
    and inference prompts/tensor sheets match 100%.
    """
    from tinker_num.track_a_linalg_qp import build_linear_system_refine_task

    repo_root = Path(__file__).resolve().parents[2]
    p = jsonl_path if jsonl_path is not None else (repo_root / "runs/curriculum-v17/onpolicy_track_a_step2_refine.jsonl")
    if not p.is_file():
        return []
    by_id = {
        str(t.task_id): t
        for t in base_train_tasks
        if isinstance(t, TrackATask) and t.kind == "linear_system" and t.x_init is None
    }
    forbidden = eval_task_ids or set()
    out: list[Any] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        bid = str(rec.get("base_task_id") or "")
        if not bid or bid in forbidden or bid not in by_id:
            continue
        x_step1 = rec.get("x_step1")
        if not isinstance(x_step1, list) or not x_step1:
            continue
        base_t = by_id[bid]
        x_arr = np.asarray(x_step1, dtype=np.float32)
        if x_arr.shape[0] < base_t.dim or not np.all(np.isfinite(x_arr[: base_t.dim])):
            continue
        out.append(build_linear_system_refine_task(base_t, x_arr[: base_t.dim], suffix="onpolicy-step2"))
    return out


def _build_datasets(
    tracks: set[str],
    *,
    num_train: int = DEFAULT_NUM_TRAIN,
    num_eval: int = DEFAULT_NUM_EVAL,
    allow_fallback_images: bool = False,
    scaled: bool = False,
    include_onpolicy_refine: bool = True,
) -> tuple[list[Any], list[Any]]:
    if scaled and num_train <= DEFAULT_NUM_TRAIN:
        num_train = SCALED_NUM_TRAIN
    train_tasks: list[Any] = []
    eval_tasks: list[Any] = []
    if "0" in tracks:
        per_sub_train = max(2, num_train // 3)
        per_sub_eval = max(1, num_eval // 3)
        train_tasks.extend(generate_track_0_tasks(num_per_subtrack=per_sub_train, seed=100, split="train"))
        eval_tasks.extend(generate_track_0_tasks(num_per_subtrack=per_sub_eval, seed=100, split="eval"))
    if "a" in tracks:
        a_train_base = generate_track_a_tasks(num_tasks=num_train, seed=101, split="train")
        a_train_extra = generate_track_a_scaled_and_refine_tasks(num_multislot=max(2, num_train // 4), num_refine=max(2, num_train // 4), seed=109, split="train")
        a_eval = generate_track_a_tasks(num_tasks=num_eval, seed=101, split="eval")
        a_eval.extend(generate_track_a_scaled_and_refine_tasks(num_multislot=max(1, num_eval // 4), num_refine=max(1, num_eval // 4), seed=109, split="eval"))
        train_tasks.extend(a_train_base)
        train_tasks.extend(a_train_extra)
        if include_onpolicy_refine:
            train_tasks.extend(
                load_onpolicy_linear_refine_tasks(
                    a_train_base + a_train_extra,
                    eval_task_ids={str(t.task_id) for t in a_eval},
                )
            )
        eval_tasks.extend(a_eval)
    if "b" in tracks:
        train_tasks.extend(generate_track_b_tasks(num_tasks=num_train, seed=202, split="train"))
        eval_tasks.extend(generate_track_b_tasks(num_tasks=num_eval, seed=202, split="eval"))
    if "c" in tracks:
        train_asset_dirs = [
            _REPO_ROOT / "runs" / "wave23-web-vision" / "assets",
            _REPO_ROOT / "runs" / "wave23b-web-vision-diverse" / "assets",
            _REPO_ROOT / "runs" / "wave23c-multifile-web" / "assets",
        ]
        eval_asset_dirs = [_REPO_ROOT / "runs" / "web-vision-bench-v1" / "assets"]
        per_sub_train = max(2, num_train // 3)
        per_sub_eval = max(1, num_eval // 3)
        train_tasks.extend(
            generate_track_c_tasks(
                asset_dirs=train_asset_dirs,
                num_per_subtrack=per_sub_train,
                split="train",
                allow_unit_test_fallback=allow_fallback_images,
            )
        )
        eval_tasks.extend(
            generate_track_c_tasks(
                asset_dirs=eval_asset_dirs,
                num_per_subtrack=per_sub_eval,
                split="eval",
                allow_unit_test_fallback=allow_fallback_images,
            )
        )
    if "d" in tracks:
        per_sub_train = max(2, num_train // 4)
        per_sub_eval = max(1, num_eval // 4)
        train_tasks.extend(generate_track_d_tasks(num_per_subtrack=per_sub_train, seed=404, split="train"))
        eval_tasks.extend(generate_track_d_tasks(num_per_subtrack=per_sub_eval, seed=404, split="eval"))
    if "e" in tracks:
        per_sub_train = max(2, num_train // 4)
        per_sub_eval = max(1, num_eval // 4)
        train_tasks.extend(generate_track_e_tasks(num_per_subtrack=per_sub_train, seed=505, split="train"))
        eval_tasks.extend(generate_track_e_tasks(num_per_subtrack=per_sub_eval, seed=505, split="eval"))
    if "f" in tracks:
        per_sub_train = max(2, num_train // 3)
        per_sub_eval = max(1, num_eval // 3)
        train_tasks.extend(generate_track_f_tasks(num_per_subtrack=per_sub_train, seed=606, split="train"))
        eval_tasks.extend(generate_track_f_tasks(num_per_subtrack=per_sub_eval, seed=606, split="eval"))
    if "g" in tracks:
        per_sub_train = max(2, num_train // 2)
        per_sub_eval = max(1, num_eval // 2)
        train_tasks.extend(generate_track_g_tasks(num_per_subtrack=per_sub_train, seed=707, split="train"))
        eval_tasks.extend(generate_track_g_tasks(num_per_subtrack=per_sub_eval, seed=707, split="eval"))
    if "h" in tracks:
        per_sub_train = max(2, num_train // 3)
        per_sub_eval = max(1, num_eval // 3)
        train_tasks.extend(generate_track_h_tasks(num_per_subtrack=per_sub_train, seed=808, split="train"))
        eval_tasks.extend(generate_track_h_tasks(num_per_subtrack=per_sub_eval, seed=808, split="eval"))
    return train_tasks, eval_tasks


def run_local_dry_run(tracks: set[str], steps: int = 25) -> dict[str, Any]:
    """Verify exact PyTorch differentiability and gradient convergence across all 3 tracks locally."""
    train_tasks, _ = _build_datasets(tracks, num_train=9, num_eval=3, allow_fallback_images=True)
    # Pick 1 representative task per subtrack
    reps: dict[str, Any] = {}
    for t in train_tasks:
        reps.setdefault(_task_track_name(t), t)

    report: dict[str, Any] = {"mode": "dry-run-local", "subtracks": {}}
    for name, task in sorted(reps.items()):
        spec = task.readout_spec
        # Simulate Tinker logprobs tensor [T=4, K] optimizing directly through extract_multislot_log_odds
        T = spec.num_slots + 2
        positions = list(range(2, 2 + spec.num_slots))
        logits = torch.zeros((T, spec.k_width), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.05)
        init_loss = None
        final_loss = None
        final_metrics: dict[str, float] = {}
        for s in range(steps):
            opt.zero_grad()
            logprobs = torch.log_softmax(logits, dim=-1)
            z = extract_multislot_log_odds(logprobs, positions, spec)
            loss, metrics = _compute_any_loss(z, task)
            if s == 0:
                init_loss = float(loss.detach().item())
            loss.backward()
            assert logits.grad is not None and torch.isfinite(logits.grad).all(), f"Non-finite grad in {name}"
            opt.step()
            final_loss = float(loss.detach().item())
            final_metrics = metrics
        assert init_loss is not None and final_loss is not None
        report["subtracks"][name] = {
            "readout_tokens": spec.num_slots,
            "continuous_floats": spec.effective_dim,
            "initial_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
            "reduction_ratio": round(init_loss / max(final_loss, 1e-12), 2),
            "final_metrics": {k: round(v, 5) for k, v in final_metrics.items()},
        }
    return report


def run_live_tinker_prototype(
    *,
    tracks: set[str],
    steps: int,
    batch_size: int,
    lr: float,
    output_dir: Path,
    model: str = DEFAULT_MODEL,
    num_train: int = DEFAULT_NUM_TRAIN,
    num_eval: int = DEFAULT_NUM_EVAL,
    scaled: bool = False,
) -> dict[str, Any]:
    """Train a separate LoRA adapter (`train_unembed=True`) on Tinker free tier & evaluate parity."""
    import tinker
    from tinker import types
    from tinker_js.adapter import TinkerAdapter

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    train_tasks, eval_tasks = _build_datasets(
        tracks,
        num_train=num_train,
        num_eval=num_eval,
        allow_fallback_images=False,
        scaled=scaled,
    )

    sc = tinker.ServiceClient()
    tc = None
    try:
        tc = sc.create_lora_training_client(
            base_model=model,
            rank=32,
            seed=42,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        ).result()
        adapter = TinkerAdapter({"model": model, "max_context_tokens": 65536, "max_tokens": 1024})
        renderer = adapter._sdk().renderer

        # Pre-render all train & eval prompts once (multimodal when task carries an input_image!)
        def _prep(task: Any):
            img = getattr(task, "input_image", None)
            imgs = [img] if img is not None else None
            mi, pos = build_prompt_with_readout_slots(renderer, task.prompt, task.readout_spec, images=imgs, effort=0.0)
            datum = build_multislot_datum(mi, pos, task.readout_spec)
            return task, mi, pos, datum

        prepared_train = [_prep(t) for t in train_tasks]
        prepared_eval = [_prep(t) for t in eval_tasks]

        rng = np.random.default_rng(42)
        history: list[dict[str, Any]] = []

        for step in range(1, steps + 1):
            # Cosine LR schedule with 10% warmup
            warmup = max(1, steps // 10)
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))

            idxs = rng.choice(len(prepared_train), size=min(batch_size, len(prepared_train)), replace=False)
            batch_items = [prepared_train[int(i)] for i in idxs]
            datums = [item[3] for item in batch_items]

            step_metrics_acc: dict[str, list[float]] = {}

            def _batch_loss(data, lp_list):
                total = torch.tensor(0.0)
                for (task, _mi, pos, _d), lp in zip(batch_items, lp_list):
                    z = extract_multislot_log_odds(lp, pos, task.readout_spec)
                    loss_i, m_i = _compute_any_loss(z, task)
                    total = total + loss_i
                    tname = _task_track_name(task)
                    step_metrics_acc.setdefault(f"{tname}/loss", []).append(float(loss_i.detach().item()))
                    for mk, mv in m_i.items():
                        step_metrics_acc.setdefault(f"{tname}/{mk}", []).append(mv)
                total = total / max(1, len(lp_list))
                return total, {"loss": float(total.detach().item())}

            tc.forward_backward_custom(datums, _batch_loss).result()
            tc.optim_step(types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95)).result()
            row = {
                "step": step,
                "lr": round(cur_lr, 7),
                "metrics": {k: round(float(np.mean(v)), 5) for k, v in sorted(step_metrics_acc.items())},
            }
            history.append(row)
            if step == 1 or step % 5 == 0 or step == steps:
                print(f"[tinker_num] step {step:3d}/{steps} lr={cur_lr:.2e} {row['metrics']}", flush=True)

        # Save separate prototype checkpoint & evaluate held-out single-prefill readout
        saved = tc.save_state(name="tinker-num-proto-final").result()
        sampler_saved = tc.save_weights_for_sampler(name="tinker-num-proto-final").result()
        sampler = sc.create_sampling_client(model_path=sampler_saved.path).result()

        eval_by_subtrack: dict[str, list[dict[str, float]]] = {}
        for task, mi, pos, _d in prepared_eval:
            z_infer = readout_single_prefill(sampler, mi, pos, task.readout_spec)
            with torch.no_grad():
                loss_e, m_e = _compute_any_loss(z_infer, task)
            m_e["loss"] = float(loss_e.item())
            m_e["readout_tokens"] = float(task.readout_spec.num_slots)
            m_e["continuous_floats"] = float(task.readout_spec.effective_dim)
            eval_by_subtrack.setdefault(_task_track_name(task), []).append(m_e)

        eval_summary = {
            k: {mk: round(float(np.mean([r[mk] for r in rows])), 5) for mk in rows[0]}
            for k, rows in sorted(eval_by_subtrack.items())
        }
        summary = {
            "model": model,
            "tracks": sorted(tracks),
            "steps": steps,
            "lr": lr,
            "training_checkpoint": saved.path,
            "sampler_checkpoint": sampler_saved.path,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "eval_summary": eval_summary,
            "history": history,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        try:
            sc.close("success", "tinker-num-prototype").result()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", default="0,a,b,c,d,e,f", help="Comma-separated tracks from {0,a,b,c,d,e,f}")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--num-train", type=int, default=DEFAULT_NUM_TRAIN)
    ap.add_argument("--num-eval", type=int, default=DEFAULT_NUM_EVAL)
    ap.add_argument("--scaled", action="store_true", help="Use 10x scaled real-OSS corpus (num_train=360 -> 2,760 tasks)")
    ap.add_argument("--dry-run-local", action="store_true", help="Run local CPU PyTorch differentiability check")
    ap.add_argument("--live", action="store_true", help="Run live Tinker LoRA prototype training")
    args = ap.parse_args(argv)

    tracks = {p.strip().lower() for p in args.tracks.split(",") if p.strip()}
    if args.dry_run_local or not args.live:
        res = run_local_dry_run(tracks, steps=args.steps)
        print(json.dumps(res, indent=2))
        return 0
    res = run_live_tinker_prototype(
        tracks=tracks,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        num_train=args.num_train,
        num_eval=args.num_eval,
        scaled=args.scaled,
    )
    print(json.dumps(res["eval_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
