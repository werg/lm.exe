#!/usr/bin/env python3
"""Best-of-Run Optimal Trajectory Extractor for Specialist -> Generalist Distillation.

Reads one or more specialist `distill_trajectories.jsonl` files, enforces strict hygiene
(`passed=True`, `truncated=False`, `loop_detected=False`, clean non-looping CoT), and
keeps strictly the top-`k` (`default=1`) highest-optimality verified trajectory per
`task_id` ranked by `(score, reward, -generated_tokens)` so earlier suboptimal feasible
rollouts never dilute the shared generalist during Stage 4 consolidation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_js.stage17b_unified_rl import _is_clean_replay_row  # noqa: E402


def filter_best_optimality_trajectories(
    rows: list[dict[str, Any]],
    *,
    top_k_per_task: int = 1,
    min_score: float = 0.70,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter specialist trajectories down to the top-`k` highest-optimality clean verified winners per task."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    rejected_hygiene = 0
    rejected_score = 0
    for r in rows:
        if not isinstance(r, dict):
            rejected_hygiene += 1
            continue
        if r.get("passed") is not True or not _is_clean_replay_row(r):
            rejected_hygiene += 1
            continue
        sc = float(r.get("score") if r.get("score") is not None else 1.0)
        if sc < float(min_score):
            rejected_score += 1
            continue
        tid = str(r.get("task_id") or r.get("id") or "").strip()
        if not tid:
            rejected_hygiene += 1
            continue
        by_task.setdefault(tid, []).append(r)

    selected: list[dict[str, Any]] = []
    k = max(1, int(top_k_per_task))
    for tid in sorted(by_task.keys()):
        cands = by_task[tid]
        cands.sort(
            key=lambda x: (
                float(x.get("score") if x.get("score") is not None else 1.0),
                float(x.get("reward") if x.get("reward") is not None else 0.0),
                -int(x.get("generated_tokens") or 0),
            ),
            reverse=True,
        )
        selected.extend(cands[:k])

    mean_score = (
        round(sum(float(x.get("score") or 1.0) for x in selected) / len(selected), 5)
        if selected
        else 0.0
    )
    stats = {
        "input_rows": len(rows),
        "rejected_hygiene": rejected_hygiene,
        "rejected_below_min_score": rejected_score,
        "unique_tasks_kept": len(by_task),
        "output_rows": len(selected),
        "mean_selected_score": mean_score,
    }
    return selected, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--min-score", type=float, default=0.70)
    args = ap.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for p in args.input:
        if p.is_file():
            with p.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        rows.append(json.loads(ln))
    selected, stats = filter_best_optimality_trajectories(
        rows, top_k_per_task=args.top_k, min_score=args.min_score
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[best-opt-distill] {json.dumps(stats)} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
