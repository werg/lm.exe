#!/usr/bin/env python3
"""Standalone Full Held-Out `tinker_num` Evaluator (all 92 tasks across Tracks 0 & A-F).

Evaluates any Tinker sampler checkpoint (and optional comparison baseline) using
`readout_single_prefill()` with automatic multi-slot chunking for disjoint-ID specs
and single-prefill readout for 1-slot and shared-ID specs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import (  # noqa: E402
    SAFE_UNUSED_SPECIAL_IDS,
    Stage17MixConfig,
    build_num_datasets,
    compute_num_loss,
    format_comparison_markdown,
    num_task_track_name,
    prepare_num_task_datum,
    readout_linear_system_iterative,
    readout_single_prefill,
    select_safe_candidate_pool,
)


def evaluate_tinker_num_checkpoint(
    *,
    config_path: Path,
    checkpoint: str | None,
    output_dir: Path,
    label: str,
    concurrency: int = 4,
    limit: int = 0,
    iterative_linear_steps: int = 1,
    residual_guard: bool = True,
) -> dict[str, Any]:
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = Stage17MixConfig(
        model=str(raw_cfg.get("model", Stage17MixConfig.model)),
        shared_candidate_ids=bool(raw_cfg.get("shared_candidate_ids", False)),
        num_logit_scale=float(raw_cfg.get("num_logit_scale", 1.0)),
        num_tracks=tuple(raw_cfg.get("num_tracks", Stage17MixConfig.num_tracks)),
    )
    tok = tokenizer_utils.get_tokenizer(cfg.model)
    rname = model_info.get_recommended_renderer_name(cfg.model)
    renderer = renderers.get_renderer(rname, tok)
    if cfg.shared_candidate_ids:
        candidate_pool = tuple(SAFE_UNUSED_SPECIAL_IDS[25:42])
    else:
        candidate_pool = select_safe_candidate_pool(tok, num_slots=24, floats_per_slot=16)

    _num_train, num_eval = build_num_datasets(
        set(cfg.num_tracks),
        num_train=36,
        num_eval=12,
        allow_fallback_images=False,
    )
    if limit > 0:
        num_eval = num_eval[:limit]

    # Compute deterministic z=0 constant baseline locally on the exact same eval tasks
    zero_by_track: dict[str, list[dict[str, float]]] = {}
    for t in num_eval:
        z0 = torch.zeros(t.readout_spec.effective_dim, dtype=torch.float32)
        with torch.no_grad():
            loss_0, m_0 = compute_num_loss(z0, t)
        zm = {k: float(v) for k, v in m_0.items()}
        zm["loss"] = float(loss_0.item())
        zero_by_track.setdefault(num_task_track_name(t), []).append(zm)
    zero_baseline_summary = {
        k: {
            "count": len(rows),
            **{mk: round(float(np.mean([row[mk] for row in rows])), 5) for mk in rows[0]},
        }
        for k, rows in sorted(zero_by_track.items())
    }

    print(
        f"[eval-num] label={label} tasks={len(num_eval)} shared_ids={cfg.shared_candidate_ids} "
        f"logit_scale={cfg.num_logit_scale} checkpoint={checkpoint or cfg.model}",
        flush=True,
    )
    prepared = [
        (
            t,
            *prepare_num_task_datum(
                renderer,
                t,
                candidate_pool,
                shared_candidate_ids=cfg.shared_candidate_ids,
                logit_scale=cfg.num_logit_scale,
            ),
        )
        for t in num_eval
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    sc = tinker.ServiceClient()
    try:
        if checkpoint:
            sampler = sc.create_sampling_client(model_path=checkpoint).result()
        else:
            sampler = sc.create_sampling_client(base_model=cfg.model).result()

        def _eval_one(idx_item: tuple[int, Any]) -> dict[str, Any]:
            idx, (task, mi, pos, safe_spec, _d) = idx_item
            st = time.monotonic()
            track = num_task_track_name(task)
            try:
                if int(iterative_linear_steps) > 1 and track == "track_a/linear_system":
                    z_infer, iter_info = readout_linear_system_iterative(
                        sampler,
                        renderer,
                        task,
                        mi,
                        pos,
                        safe_spec,
                        candidate_pool,
                        iterative_steps=int(iterative_linear_steps),
                        residual_guard=bool(residual_guard),
                        shared_candidate_ids=cfg.shared_candidate_ids,
                        logit_scale=cfg.num_logit_scale,
                    )
                else:
                    z_infer = readout_single_prefill(sampler, mi, pos, safe_spec)
                    iter_info = {
                        "iterative_used": False,
                        "steps_run": 1,
                        "accepted_steps": 0,
                        "total_readout_tokens": int(safe_spec.num_slots),
                    }
                with torch.no_grad():
                    loss_e, m_e = compute_num_loss(z_infer, task)
                metrics = {k: float(v) for k, v in m_e.items()}
                metrics["loss"] = float(loss_e.item())
                metrics["readout_tokens"] = float(iter_info.get("total_readout_tokens", safe_spec.num_slots))
                metrics["continuous_floats"] = float(safe_spec.effective_dim)
                return {
                    "idx": idx,
                    "task_id": str(task.task_id),
                    "track": track,
                    "ok": True,
                    "error": None,
                    "metrics": metrics,
                    "iterative_info": iter_info,
                    "elapsed_s": round(time.monotonic() - st, 2),
                }
            except Exception as exc:
                return {
                    "idx": idx,
                    "task_id": str(task.task_id),
                    "track": track,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "metrics": {},
                    "iterative_info": {},
                    "elapsed_s": round(time.monotonic() - st, 2),
                }

        records: list[dict[str, Any]] = []
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = [ex.submit(_eval_one, (i, item)) for i, item in enumerate(prepared)]
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                done += 1
                if not rec["ok"] or done % 10 == 0 or done == len(prepared):
                    status = "OK" if rec["ok"] else f"ERR({rec['error']})"
                    print(
                        f"[eval-num] {done:3d}/{len(prepared)} {rec['track']} {rec['task_id']} "
                        f"{status} ({rec['elapsed_s']}s)",
                        flush=True,
                    )

        records.sort(key=lambda r: r["idx"])
        with (output_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")

        by_track: dict[str, list[dict[str, float]]] = {}
        ok_count = 0
        for r in records:
            if r["ok"]:
                ok_count += 1
                by_track.setdefault(r["track"], []).append(r["metrics"])

        eval_num_summary = {}
        beats_zero_count = 0
        for k, rows in sorted(by_track.items()):
            entry = {
                "count": len(rows),
                **{mk: round(float(np.mean([row[mk] for row in rows])), 5) for mk in rows[0]},
            }
            z0_entry = zero_baseline_summary.get(k)
            if z0_entry:
                z0_loss = float(z0_entry["loss"])
                entry["zero_baseline_loss"] = z0_loss
                entry["beats_zero"] = bool(entry["loss"] < z0_loss)
                if entry["beats_zero"]:
                    beats_zero_count += 1
                for km in ("mv_ssim", "ssim", "nrmse", "kkt_residual", "traj_rmse", "val_acc"):
                    if km in z0_entry:
                        entry[f"zero_baseline_{km}"] = float(z0_entry[km])
                        break
            eval_num_summary[k] = entry

        md = format_comparison_markdown(eval_num_summary)
        z_lines = [
            "",
            f"## Constant-Zero (`z=0`) Baseline Comparison ({beats_zero_count}/{len(eval_num_summary)} subtracks beat `z=0`)",
            "",
            "| Subtrack | Model Loss | `z=0` Loss | Beats `z=0`? |",
            "|---|---:|---:|:---:|",
        ]
        for k, entry in sorted(eval_num_summary.items()):
            z_lines.append(
                f"| `{k}` | {entry['loss']:.4f} | {entry.get('zero_baseline_loss', float('nan')):.4f} | "
                f"{'YES' if entry.get('beats_zero') else 'NO'} |"
            )
        iter_recs = [
            r["iterative_info"]
            for r in records
            if r.get("ok") and isinstance(r.get("iterative_info"), dict) and r["iterative_info"].get("iterative_used")
        ]
        iterative_summary: dict[str, Any] = {}
        if iter_recs:
            iterative_summary = {
                "count": len(iter_recs),
                "iterative_linear_steps": int(iterative_linear_steps),
                "residual_guard": bool(residual_guard),
                "accepted_any_rate": round(float(np.mean([1.0 if r.get("accepted_steps", 0) > 0 else 0.0 for r in iter_recs])), 4),
                "mean_one_shot_loss": round(float(np.mean([r["one_shot_loss"] for r in iter_recs])), 5),
                "mean_raw_final_loss": round(float(np.mean([r["raw_final_loss"] for r in iter_recs])), 5),
                "mean_final_loss": round(float(np.mean([r["final_loss"] for r in iter_recs])), 5),
                "mean_one_shot_rel_residual": round(float(np.mean([r["one_shot_rel_residual"] for r in iter_recs])), 5),
                "mean_raw_final_rel_residual": round(float(np.mean([r["raw_final_rel_residual"] for r in iter_recs])), 5),
                "mean_final_rel_residual": round(float(np.mean([r["final_rel_residual"] for r in iter_recs])), 5),
            }
            z_lines.extend([
                "",
                f"## Iterative Residual-Feedback Readout (`track_a/linear_system`, steps={iterative_linear_steps}, guard={residual_guard})",
                "",
                f"- **Tasks Refined**: `{iterative_summary['count']}` | **Accepted Improvement Rate**: `{iterative_summary['accepted_any_rate']*100:.1f}%`",
                f"- **Mean Loss**: 1-shot `{iterative_summary['mean_one_shot_loss']:.4f}` → raw {iterative_linear_steps}-step `{iterative_summary['mean_raw_final_loss']:.4f}` → guarded `{iterative_summary['mean_final_loss']:.4f}`",
                f"- **Mean Rel Residual**: 1-shot `{iterative_summary['mean_one_shot_rel_residual']:.4f}` → raw `{iterative_summary['mean_raw_final_rel_residual']:.4f}` → guarded `{iterative_summary['mean_final_rel_residual']:.4f}`",
            ])

        (output_dir / "num_scoreboard_full.md").write_text(md + "\n" + "\n".join(z_lines) + "\n", encoding="utf-8")

        summary = {
            "label": label,
            "model": cfg.model,
            "checkpoint": checkpoint,
            "config": str(config_path),
            "total_tasks": len(records),
            "evaluated_ok": ok_count,
            "errors": len(records) - ok_count,
            "subtracks_beating_zero": beats_zero_count,
            "subtracks_total": len(eval_num_summary),
            "iterative_linear_steps": int(iterative_linear_steps),
            "residual_guard": bool(residual_guard),
            "iterative_summary": iterative_summary,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "eval_num_summary": eval_num_summary,
            "zero_baseline_summary": zero_baseline_summary,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[eval-num] DONE {label}: {ok_count}/{len(records)} ok in {summary['elapsed_seconds']}s -> {output_dir}",
            flush=True,
        )
        return summary
    finally:
        try:
            sc.close("success", f"eval-num-{label}").result()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", type=str, default="eval-num")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--iterative-linear-steps",
        type=int,
        default=1,
        help="Number of iterative residual-feedback readout steps for track_a/linear_system (1=single-prefill, 2=x0 -> r0=b-Ax0 -> dx).",
    )
    ap.add_argument(
        "--no-residual-guard",
        action="store_true",
        help="Disable observable physics-residual accept/reject guard during iterative refinement.",
    )
    args = ap.parse_args(argv)
    evaluate_tinker_num_checkpoint(
        config_path=args.config,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        label=args.label,
        concurrency=args.concurrency,
        limit=args.limit,
        iterative_linear_steps=args.iterative_linear_steps,
        residual_guard=not args.no_residual_guard,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
