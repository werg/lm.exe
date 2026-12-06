#!/usr/bin/env python3
"""Build balanced, zero-leakage Stage 5 Unified Consolidation pools & loop-free specialist distill.

Combines all four audited Stage 5 higher-order operator courses (`transpile`, `pseudo`,
`specialize`, `interpreter`) with our anti-lopsidedness caps/exclusions into per-operator JSONL
shards under `runs/curriculum-v17/stage5_consolidate/` so `stage17b_unified_rl.py` can route
every operator task directly to its verified Stage 5B specialist teacher via
`specialist_teacher_checkpoints: {"source:stage5_<op>_...": ...}`.

Also filters all completed Stage 5B specialist `distill_trajectories.jsonl` files into a strictly
loop-free, verified-passing replay shard (`runs/curriculum-v17/stage5_spec_clean_distill.jsonl`).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tinker_js.stage17b_unified_rl import _include_operator_course, load_weighted_sft_pool  # noqa: E402
from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402


OPERATORS = ("transpile", "pseudo", "specialize", "interpreter")
MANIFEST = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
OUT_DIR = REPO_ROOT / "runs/curriculum-v17/stage5_consolidate"


def _row_has_loop(row: dict[str, Any]) -> bool:
    if row.get("loop_detected"):
        return True
    for m in row.get("messages", []):
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        texts: list[str] = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    if part.get("thinking"):
                        texts.append(str(part["thinking"]))
                    if part.get("text"):
                        texts.append(str(part["text"]))
        elif isinstance(content, str):
            texts.append(content)
        joined = "\n".join(texts)
        if joined and bool(detect_repetition_loop(joined).get("is_loop")):
            return True
    return False


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            fh.write(json.dumps(clean, ensure_ascii=True) + "\n")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"operators": {}, "distill": {}}

    for op in OPERATORS:
        cfg_path = REPO_ROOT / f"training/configs/inkling-v17-stage5-spec-{op}.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        _include_operator_course(raw, MANIFEST, op)
        op_counts: dict[str, int] = {}
        for pool_key, short in (
            ("likelihood_rl_sources", "ll"),
            ("single_turn_sources", "single"),
            ("visual_loop_sources", "vloop"),
        ):
            sources = raw.get(pool_key) or []
            if not sources:
                continue
            rows = load_weighted_sft_pool(sources)
            # Deduplicate by id while preserving order
            seen: set[str] = set()
            deduped: list[dict[str, Any]] = []
            for idx, r in enumerate(rows):
                rid = str(r.get("id") or f"{op}:{short}:{idx}")
                if rid in seen:
                    continue
                seen.add(rid)
                deduped.append(r)
            out_path = OUT_DIR / f"stage5_{op}_{short}.jsonl"
            _write_jsonl(out_path, deduped)
            op_counts[short] = len(deduped)
        summary["operators"][op] = op_counts

    # Harvest strictly loop-free verified passing distill trajectories from all completed Stage 5B & Turbo specialists
    clean_distill: list[dict[str, Any]] = []
    seen_distill_ids: set[str] = set()
    distill_sources: list[tuple[str, Path]] = [
        *((op, REPO_ROOT / f"runs/inkling-v17-stage5-spec-{op}/distill_trajectories.jsonl") for op in OPERATORS),
        ("turbo_a_spec_pseudo_f23", REPO_ROOT / "runs/inkling-v17-stage5b-v2-turbo-spec-pseudo-f23/distill_trajectories.jsonl"),
        ("turbo_b_transpile_interp_w54", REPO_ROOT / "runs/inkling-v17-stage5b-v2-turbo-transpile-interp-w54/distill_trajectories.jsonl"),
    ]
    for op, dp in distill_sources:
        if not dp.exists():
            summary["distill"][op] = {"raw": 0, "kept": 0}
            continue
        raw_n = 0
        kept_n = 0
        with dp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                raw_n += 1
                row = json.loads(line)
                if row.get("passed") is False:
                    continue
                if row.get("truncated"):
                    continue
                if _row_has_loop(row):
                    continue
                tid = f"{op}::{row.get('task_id') or row.get('id') or raw_n}"
                # Keep at most 2 distinct passing trajectories per task_id to prevent duplication bloat
                k1, k2 = f"{tid}#1", f"{tid}#2"
                key = k1 if k1 not in seen_distill_ids else (k2 if k2 not in seen_distill_ids else None)
                if key is None:
                    continue
                seen_distill_ids.add(key)
                clean_distill.append(row)
                kept_n += 1
        summary["distill"][op] = {"raw": raw_n, "kept": kept_n}

    distill_out = REPO_ROOT / "runs/curriculum-v17/stage5_spec_clean_distill.jsonl"
    _write_jsonl(distill_out, clean_distill)
    summary["distill_total_kept"] = len(clean_distill)

    # Assemble strictly train-only Frontier S1-S5 + Stage 6 pools cleanly split by env type
    from tinker_multimodal.multi_env import classify_interactive_env

    frontier_vloop_paths = [
        REPO_ROOT / "runs/stage6-frontier-higher-order/train.jsonl",
        REPO_ROOT / "runs/frontier-s1-compositional-futamura/train.jsonl",
        REPO_ROOT / "runs/frontier-s2-executable-pseudocode/train_interactive.jsonl",
        REPO_ROOT / "runs/frontier-s3-unified-revival/train.jsonl",
        REPO_ROOT / "runs/frontier-s4-untouched-frontiers/train.jsonl",
        REPO_ROOT / "runs/frontier-s5-stretch-streaming/train.jsonl",
    ]
    frontier_vloop: list[dict[str, Any]] = []
    seen_fv: set[str] = set()
    for p in frontier_vloop_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if classify_interactive_env(r) is None:
                continue
            rid = str(r.get("id") or r.get("task_id") or "")
            if rid and rid in seen_fv:
                continue
            if rid:
                seen_fv.add(rid)
            frontier_vloop.append(r)
    _write_jsonl(OUT_DIR / "frontier_s1_s5_stage6_vloop.jsonl", frontier_vloop)

    frontier_teacher_paths = [
        REPO_ROOT / "runs/stage6-frontier-higher-order/teacher.jsonl",
        REPO_ROOT / "runs/frontier-s1-compositional-futamura/teacher.jsonl",
        REPO_ROOT / "runs/frontier-s2-executable-pseudocode/teacher.jsonl",
        REPO_ROOT / "runs/frontier-s3-unified-revival/teacher.jsonl",
        REPO_ROOT / "runs/frontier-s3-unified-revival/parallel_batch_demos.jsonl",
        REPO_ROOT / "runs/frontier-s4-untouched-frontiers/teacher.jsonl",
        REPO_ROOT / "runs/frontier-s5-stretch-streaming/teacher.jsonl",
    ]
    frontier_teachers: list[dict[str, Any]] = []
    seen_ft: set[str] = set()
    for p in frontier_teacher_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if _row_has_loop(r):
                continue
            rid = str(r.get("id") or "")
            if rid and rid in seen_ft:
                continue
            if rid:
                seen_ft.add(rid)
            frontier_teachers.append(r)
    _write_jsonl(OUT_DIR / "frontier_s1_s5_stage6_teachers.jsonl", frontier_teachers)
    summary["frontier_vloop_total"] = len(frontier_vloop)
    summary["frontier_teachers_total"] = len(frontier_teachers)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
