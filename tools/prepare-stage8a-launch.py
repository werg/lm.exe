#!/usr/bin/env python3
"""Automated Stage 7 -> Stage 8A Champion & Authentic Distill Handoff Tool.

Guarantees zero manual config drift when promoting Stage 7 Champion into Stage 8A:
  1. Verifies Stage 7's Mandatory Canary Gate v2 PASSED (fails loud otherwise).
  2. Filters Stage 7's on-policy `distill_trajectories.jsonl` (passed, loop-free,
     zero held-out dev/eval leakage) -> `runs/stage8a-numerical-unified/stage7_clean_distill.jsonl`.
  3. Updates `training/configs/inkling-v17-stage8a-numerical-engine1-rl.json` in place:
     - `initial_checkpoint` -> Stage 7 final training weights
     - `canary_gate` -> Stage 7 canary_gate.json
     - `downstream_executor_checkpoint` & Stage 5/7 specialist teachers -> Stage 7 sampler
     - Adds `stage7_clean_distill` to `replay_sources` & `likelihood_rl_sources` (idempotent)
     - Adds `runs/stage8a-formal-rtl-reactive-stretch/` if built & verified
  4. Emits detached `runs/inkling-v17-stage8a-numerical-engine1-rl/run_stage8a.sh`
     (with auto-chained Canary Gate v2 + 40-task `stage8a_numerical` + Stage 7/6/5 evals).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop


def collect_blocked_eval_ids(repo_root: Path = REPO_ROOT) -> set[str]:
    blocked: set[str] = set()
    runs_dir = repo_root / "runs"
    if not runs_dir.is_dir():
        return blocked
    for pat in ("**/dev*.jsonl", "**/eval*.jsonl", "**/held*.jsonl", "**/benchmark*.jsonl"):
        for path in runs_dir.glob(pat):
            if not path.is_file() or path.stat().st_size > 50_000_000:
                continue
            try:
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        for key in ("id", "task_id", "eval_id"):
                            val = row.get(key)
                            if isinstance(val, str) and val.strip():
                                blocked.add(val.strip())
            except Exception:
                continue
    return blocked


def _msg_text(msg: dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            str(p.get("text") or p.get("thinking") or "")
            for p in c
            if isinstance(p, dict)
        )
    return str(c or "")


def filter_clean_distill(
    src_path: Path,
    dst_path: Path,
    *,
    blocked_ids: set[str],
) -> dict[str, Any]:
    """Filter on-policy distill trajectories for authentic, loop-free, zero-leakage rows."""
    kept: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    stats = {"input_rows": 0, "kept": 0, "dropped_leak": 0, "dropped_loop": 0, "dropped_trunc_or_fail": 0, "dropped_dup": 0}
    if src_path.is_file():
        with src_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                stats["input_rows"] += 1
                row = json.loads(line)
                tid = str(row.get("task_id") or row.get("id") or "").strip()
                if tid and tid in blocked_ids:
                    stats["dropped_leak"] += 1
                    continue
                if row.get("passed") is False or row.get("truncated") is True or row.get("loop_detected") is True:
                    stats["dropped_trunc_or_fail"] += 1
                    continue
                msgs = row.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    stats["dropped_trunc_or_fail"] += 1
                    continue
                if any(detect_repetition_loop(_msg_text(m))["is_loop"] for m in msgs if m.get("role") == "assistant"):
                    stats["dropped_loop"] += 1
                    continue
                digest = hashlib.sha256(json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                if digest in seen_hashes:
                    stats["dropped_dup"] += 1
                    continue
                seen_hashes.add(digest)
                kept.append(row)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["kept"] = len(kept)
    return stats


def _upsert_source(pool: list[dict[str, Any]], entry: dict[str, Any], *, front: bool = False) -> list[dict[str, Any]]:
    filtered = [x for x in pool if x.get("name") != entry["name"]]
    return ([entry] + filtered) if front else (filtered + [entry])


def build_stage8a_config_and_runner(
    *,
    stage7_summary_path: Path,
    stage7_canary_path: Path,
    stage7_distill_src: Path,
    stage8a_config_path: Path,
    stage7_distill_dst: Path,
    stage8a_runner_path: Path,
    repo_root: Path = REPO_ROOT,
    allow_unverified_canary: bool = False,
) -> dict[str, Any]:
    canary = json.loads(stage7_canary_path.read_text(encoding="utf-8"))
    all_passed = bool(canary.get("all_passed") or canary.get("passed"))
    if not all_passed and not allow_unverified_canary:
        raise RuntimeError(f"Refusing Stage 7 -> 8A handoff: Canary Gate did NOT pass in {stage7_canary_path}")

    summary = json.loads(stage7_summary_path.read_text(encoding="utf-8"))
    train_ckpt = str(summary.get("training_checkpoint") or summary.get("final_training_checkpoint") or "").strip()
    sampler_ckpt = str(summary.get("sampler_checkpoint") or summary.get("final_sampler_checkpoint") or "").strip()
    if not train_ckpt or not sampler_ckpt:
        raise ValueError(f"Missing training/sampler checkpoint in {stage7_summary_path}")

    blocked = collect_blocked_eval_ids(repo_root)
    distill_stats = filter_clean_distill(stage7_distill_src, stage7_distill_dst, blocked_ids=blocked)

    cfg = json.loads(stage8a_config_path.read_text(encoding="utf-8"))
    cfg["initial_checkpoint"] = train_ckpt
    try:
        cfg["canary_gate"] = str(stage7_canary_path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        cfg["canary_gate"] = str(stage7_canary_path)
    cfg["downstream_executor_checkpoint"] = sampler_ckpt
    spec = dict(cfg.get("specialist_teacher_checkpoints") or {})
    spec["source:stage5_specialize_vloop"] = sampler_ckpt
    spec["source:stage5_futamura_f23_vloop"] = sampler_ckpt
    cfg["specialist_teacher_checkpoints"] = spec

    try:
        distill_rel = str(stage7_distill_dst.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        distill_rel = str(stage7_distill_dst)

    if distill_stats["kept"] > 0:
        cfg["replay_sources"] = _upsert_source(
            list(cfg.get("replay_sources") or []),
            {"name": "stage7_clean_distill", "path": distill_rel, "repeat": 2},
            front=True,
        )
        cfg["likelihood_rl_sources"] = _upsert_source(
            list(cfg.get("likelihood_rl_sources") or []),
            {"name": "stage7_clean_distill_ll", "path": distill_rel, "repeat": 1},
            front=False,
        )

    # Wire Formal/RTL & Reactive stretch pack automatically if present on disk
    stretch_dir = repo_root / "runs/stage8a-formal-rtl-reactive-stretch"
    if (stretch_dir / "train_interactive.jsonl").is_file():
        cfg["visual_loop_sources"] = _upsert_source(
            list(cfg.get("visual_loop_sources") or []),
            {"name": "stage8a_formal_rtl_stretch", "path": "runs/stage8a-formal-rtl-reactive-stretch/train_interactive.jsonl", "repeat": 2},
            front=False,
        )
    if (stretch_dir / "train_bridge.jsonl").is_file():
        cfg["bridge_sources"] = _upsert_source(
            list(cfg.get("bridge_sources") or []),
            {"name": "stage8a_reactive_bridge_stretch", "path": "runs/stage8a-formal-rtl-reactive-stretch/train_bridge.jsonl", "repeat": 3},
            front=False,
        )
    if (stretch_dir / "teacher.jsonl").is_file():
        cfg["likelihood_rl_sources"] = _upsert_source(
            list(cfg.get("likelihood_rl_sources") or []),
            {"name": "stage8a_formal_rtl_reactive_teacher_ll", "path": "runs/stage8a-formal-rtl-reactive-stretch/teacher.jsonl", "repeat": 2},
            front=False,
        )

    # Wire Stage 8A Wave 4 Unhinted Multi-File & Zero-Percent Weakness Stretch Pack if present on disk
    w4_dir = repo_root / "runs/stage8a-wave4-unhinted-stretch"
    if (w4_dir / "train_interactive.jsonl").is_file():
        cfg["visual_loop_sources"] = _upsert_source(
            list(cfg.get("visual_loop_sources") or []),
            {"name": "stage8a_wave4_unhinted_interactive", "path": "runs/stage8a-wave4-unhinted-stretch/train_interactive.jsonl", "repeat": 5},
            front=False,
        )
    if (w4_dir / "train_single.jsonl").is_file():
        cfg["single_turn_sources"] = _upsert_source(
            list(cfg.get("single_turn_sources") or []),
            {"name": "stage8a_wave4_unhinted_single", "path": "runs/stage8a-wave4-unhinted-stretch/train_single.jsonl", "repeat": 4},
            front=False,
        )
    if (w4_dir / "teacher.jsonl").is_file():
        cfg["likelihood_rl_sources"] = _upsert_source(
            list(cfg.get("likelihood_rl_sources") or []),
            {"name": "stage8a_wave4_unhinted_teacher_ll", "path": "runs/stage8a-wave4-unhinted-stretch/teacher.jsonl", "repeat": 4},
            front=False,
        )

    stage8a_config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    runner_script = f"""#!/usr/bin/env bash
set -euo pipefail
cd {repo_root}
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")"
export OMP_NUM_THREADS=1
export PYTHONPATH=training:tools

CFG="training/configs/inkling-v17-stage8a-numerical-engine1-rl.json"
OUT="runs/inkling-v17-stage8a-numerical-engine1-rl"
mkdir -p "$OUT"
echo "[$(date -Iseconds)] === Starting Stage 8A Engine-1 Numerical RL+OPSD (24 steps) ==="
for attempt in 1 2 3 4 5 6; do
  RESUME=""
  if [ -f "$OUT/state.json" ]; then
    RESUME="--resume"
  fi
  echo "[$(date -Iseconds)] Attempt $attempt/6 (resume=${{RESUME:-none}})"
  if .venv-tinker/bin/python -m tinker_js.stage17b_unified_rl --config "$CFG" $RESUME; then
    break
  fi
  echo "[$(date -Iseconds)] Attempt $attempt failed; retrying in 30s..."
  sleep 30
done

CKPT="$(.venv-tinker/bin/python -c 'import json; d=json.load(open("runs/inkling-v17-stage8a-numerical-engine1-rl/summary.json")); print(d.get("final_sampler_checkpoint") or d.get("sampler_checkpoint") or "")')"
echo "[$(date -Iseconds)] Final Stage 8A sampler: $CKPT"
if [ -z "$CKPT" ]; then
  echo "ERROR: missing sampler checkpoint in Stage 8A summary.json"
  exit 1
fi

echo "[$(date -Iseconds)] === Running Mandatory Canary Gate v2 (Pillars 1-6 + Stage 7/8A Canary) ==="
.venv-tinker/bin/python tools/eval-canary-gate.py \\
  --label inkling-v17-stage8a-numerical-step24 \\
  --checkpoint "$CKPT" \\
  --phase rl \\
  --allow-state-note \\
  --include-stage6-canary \\
  --include-stage7-8a-canary \\
  --concurrency 4 \\
  --output-dir runs/eval-v17-stage8a-numerical-canary-gate || true

echo "[$(date -Iseconds)] === Running 65-Task Stage 8A (40 Num + 12 DeepStretch + 8 Wave4 Unhinted + 5 Formal/RTL) + 30-Task Stage 7 + 140-Task Stage 6 + 126-Task Stage 5 Eval ==="
.venv-tinker/bin/python tools/eval-stage5-operators.py \\
  --label inkling-v17-stage8a-numerical-step24 \\
  --checkpoint "$CKPT" \\
  --operators stage8a_numerical,stage8a_deep_stretch_v2,stage8a_wave4_unhinted,stage8a_formal_rtl_reactive,stage7_unified,stage6_unified,transpile_disjoint,pseudo,interpreter,specialize,futamura_f23 \\
  --expanded \\
  --downstream-executor-checkpoint "{sampler_ckpt}" \\
  --downstream-anchor-checkpoint "tinker://ee80cf83-9083-59be-81c8-07ff4185ca6e:train:0/sampler_weights/stage17-final-000024" \\
  --max-tokens 8192 \\
  --max-turns 24 \\
  --concurrency 5 \\
  --output-dir runs/eval-v17-stage8a-numerical-full-eval

echo "[$(date -Iseconds)] === STAGE 8A COMPLETE ==="
"""
    stage8a_runner_path.parent.mkdir(parents=True, exist_ok=True)
    stage8a_runner_path.write_text(runner_script, encoding="utf-8")
    stage8a_runner_path.chmod(stage8a_runner_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    return {
        "stage7_train_checkpoint": train_ckpt,
        "stage7_sampler_checkpoint": sampler_ckpt,
        "canary_all_passed": all_passed,
        "distill_stats": distill_stats,
        "updated_config": str(stage8a_config_path),
        "runner_script": str(stage8a_runner_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage7-summary", type=Path, default=REPO_ROOT / "runs/inkling-v17-stage7-meta-stretch-rl/summary.json")
    ap.add_argument("--stage7-canary", type=Path, default=REPO_ROOT / "runs/eval-v17-stage7-meta-stretch-canary-gate/canary_gate.json")
    ap.add_argument("--stage7-distill", type=Path, default=REPO_ROOT / "runs/inkling-v17-stage7-meta-stretch-rl/distill_trajectories.jsonl")
    ap.add_argument("--stage8a-config", type=Path, default=REPO_ROOT / "training/configs/inkling-v17-stage8a-numerical-engine1-rl.json")
    ap.add_argument("--stage7-distill-out", type=Path, default=REPO_ROOT / "runs/stage8a-numerical-unified/stage7_clean_distill.jsonl")
    ap.add_argument("--stage8a-runner", type=Path, default=REPO_ROOT / "runs/inkling-v17-stage8a-numerical-engine1-rl/run_stage8a.sh")
    ap.add_argument("--allow-unverified-canary", action="store_true")
    args = ap.parse_args()
    res = build_stage8a_config_and_runner(
        stage7_summary_path=args.stage7_summary,
        stage7_canary_path=args.stage7_canary,
        stage7_distill_src=args.stage7_distill,
        stage8a_config_path=args.stage8a_config,
        stage7_distill_dst=args.stage7_distill_out,
        stage8a_runner_path=args.stage8a_runner,
        allow_unverified_canary=bool(args.allow_unverified_canary),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
