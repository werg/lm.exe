#!/usr/bin/env python3
"""Harvest on-policy Step-1 predictions `x^(1)` on Track A `linear_system` TRAIN split ONLY.

Produces `runs/curriculum-v17/onpolicy_track_a_step2_refine.jsonl` so Stage 4/5 consolidation
trains 2-step iterative residual-feedback refinement (`build_linear_system_refine_task`) directly
from the frozen model's ACTUAL Step-1 error distribution `(A, b, x^(1), r^(1)) -> Δx = x* - x^(1)`,
eliminating the off-distribution Step-2 overshoot observed when trained only on synthetic `x0`.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.multimodal_stage17 import (
    SAFE_UNUSED_SPECIAL_IDS,
    prepare_num_task_datum,
    readout_single_prefill,
)
from tinker_num.track_a_linalg_qp import evaluate_linear_system_residual
from tinker_num.train_prototype import _build_datasets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument(
        "--checkpoint",
        default="tinker://93e45dbb-f195-52d8-81b2-8c05aa1c39b0:train:0/sampler_weights/stage17b-rl-final-000010",
    )
    ap.add_argument(
        "--output",
        default="runs/curriculum-v17/onpolicy_track_a_step2_refine.jsonl",
    )
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tr, ev = _build_datasets({"a"}, scaled=True)
    eval_ids = {t.task_id for t in ev}
    eval_datasets = {getattr(t, "source_dataset", "") for t in ev if getattr(t, "source_dataset", "")}
    base_train = [
        t
        for t in tr
        if getattr(t, "kind", "") == "linear_system" and getattr(t, "x_init", None) is None
    ]
    # Hard anti-leakage assertion
    for t in base_train:
        assert t.task_id not in eval_ids, f"Eval ID leaked into train: {t.task_id}"
        assert getattr(t, "source_dataset", "") not in eval_datasets, (
            f"Eval source_dataset leaked into train: {getattr(t, 'source_dataset', '')}"
        )
    if args.limit > 0:
        base_train = base_train[: args.limit]

    tokenizer = get_tokenizer(args.model)
    renderer = get_renderer(model_info.get_recommended_renderer_name(args.model), tokenizer)
    candidate_pool = tuple(SAFE_UNUSED_SPECIAL_IDS[25:42])
    sc = tinker.ServiceClient()
    sampler = sc.create_sampling_client(model_path=args.checkpoint)

    t0 = time.monotonic()
    print(
        f"[harvest-step2] harvesting on-policy Step-1 x^(1) for {len(base_train)} TRAIN linear_system tasks "
        f"from {args.checkpoint} (concurrency={args.concurrency})...",
        flush=True,
    )

    def _run_one(task: Any) -> dict[str, Any]:
        mi, pos, safe_spec, _ = prepare_num_task_datum(
            renderer,
            task,
            candidate_pool,
            include_autonomous_trigger_prefix=True,
            effort=0.0,
            shared_candidate_ids=True,
            logit_scale=0.2,
        )
        z_pred = readout_single_prefill(sampler, mi, pos, safe_spec)
        x_step1 = z_pred.detach().cpu().numpy().astype(np.float32)[: task.dim]
        rel_res = evaluate_linear_system_residual(task, x_step1)
        mse = float(np.mean((x_step1 - np.asarray(task.x_star, dtype=np.float32)[: task.dim]) ** 2))
        return {
            "base_task_id": str(task.task_id),
            "source_dataset": str(getattr(task, "source_dataset", "")),
            "dim": int(task.dim),
            "checkpoint": args.checkpoint,
            "x_step1": [round(float(v), 6) for v in x_step1.tolist()],
            "rel_residual_step1": round(float(rel_res), 6),
            "mse_step1": round(float(mse), 6),
        }

    records: list[dict[str, Any]] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = {pool.submit(_run_one, t): t for t in base_train}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            try:
                rec = fut.result()
                records.append(rec)
            except Exception as exc:
                errors += 1
                print(f"[harvest-step2] WARN {t.task_id}: {exc}", flush=True)
            if i % 50 == 0 or i == len(base_train):
                mean_r = float(np.mean([r["rel_residual_step1"] for r in records])) if records else 0.0
                print(
                    f"[harvest-step2] {i}/{len(base_train)} ok={len(records)} err={errors} "
                    f"mean_step1_rel_res={mean_r:.4f} elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

    records.sort(key=lambda r: r["base_task_id"])
    out_p = REPO_ROOT / args.output
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[harvest-step2] DONE: wrote {len(records)} on-policy Step-2 targets -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
