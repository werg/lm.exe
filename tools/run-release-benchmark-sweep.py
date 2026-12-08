#!/usr/bin/env python3
"""Unified Post-Stage & Full-Release Frozen Benchmark Sweep Orchestrator for `lm.exe`.

Modes:
  - `post-stage7`:  Canary Gate v2 (Pillars 1-6) + 296-task Stage 7/6/5 + 40-task Stage 8A baseline + Wave 54/55 (48)
  - `post-stage8a`: Canary Gate v2 (Pillars 1-7) + 336-task Stage 8A/7/6/5 + Wave 54/55 (48)
  - `full-release`: Everything in `post-stage8a` PLUS full frozen broad suites:
                    RealPolyglotBench v2 (150), Wave 26-29 Formal/RTL/Shaders/DSP/Counterfactual/Inspect,
                    VisualLoopEnv (40), and AlienLangBench v1 (50).

Use `--dry-run` to validate every benchmark dataset path & emit the exact command manifest without API spend.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_ANCHOR = "tinker://ee80cf83-9083-59be-81c8-07ff4185ca6e:train:0/sampler_weights/stage17-final-000024"


def build_sweep_plan(
    *,
    mode: str,
    label: str,
    model: str,
    checkpoint: str | None,
    output_dir: Path,
    concurrency: int = 4,
    downstream_executor: str | None = None,
    downstream_anchor: str | None = DEFAULT_ANCHOR,
    py: str | None = None,
) -> list[dict[str, Any]]:
    python_bin = py or str(REPO_ROOT / ".venv-tinker/bin/python")
    ckpt_args = ["--checkpoint", checkpoint] if checkpoint else []
    exec_ckpt = downstream_executor or checkpoint
    dual_arm_args: list[str] = []
    if exec_ckpt:
        dual_arm_args += ["--downstream-executor-checkpoint", exec_ckpt]
    if downstream_anchor:
        dual_arm_args += ["--downstream-anchor-checkpoint", downstream_anchor]

    plan: list[dict[str, Any]] = []

    # 1. Mandatory Canary Gate v2
    canary_cmd = [
        python_bin, "tools/eval-canary-gate.py",
        "--label", f"{label}-canary-gate",
        "--model", model, *ckpt_args,
        "--phase", "rl",
        "--allow-state-note",
        "--include-stage6-canary",
        *(["--include-stage7-8a-canary"] if mode in ("post-stage8a", "full-release") else []),
        "--concurrency", str(concurrency),
        "--output-dir", str(output_dir / "canary_gate"),
    ]
    plan.append({"name": "canary_gate_v2", "required_files": ["runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl"], "cmd": canary_cmd})

    # 2. Expanded Zero-Overlap Stage 5 + 6 + 7 (+ 8A) Panel
    ops = (
        "stage7_unified,stage6_unified,transpile_disjoint,pseudo,interpreter,specialize,futamura_f23"
        if mode == "post-stage7"
        else "stage8a_numerical,stage7_unified,stage6_unified,transpile_disjoint,pseudo,interpreter,specialize,futamura_f23"
    )
    plan.append({
        "name": "expanded_stage_operators",
        "required_files": [
            "runs/stage7-unified-clean/dev_interactive.jsonl",
            "runs/stage7-unified-clean/dev_free_pseudo.jsonl",
            "runs/stage8a-numerical-unified/dev.jsonl",
        ],
        "cmd": [
            python_bin, "tools/eval-stage5-operators.py",
            "--label", f"{label}-operators",
            "--model", model, *ckpt_args,
            "--operators", ops,
            "--expanded",
            *dual_arm_args,
            "--max-tokens", "6144",
            "--max-turns", "24",
            "--concurrency", str(concurrency),
            "--output-dir", str(output_dir / "operators_eval"),
        ],
    })

    if mode == "post-stage7":
        plan.append({
            "name": "stage8a_numerical_baseline",
            "required_files": ["runs/stage8a-numerical-unified/dev.jsonl"],
            "cmd": [
                python_bin, "tools/eval-stage5-operators.py",
                "--label", f"{label}-s8a-baseline",
                "--model", model, *ckpt_args,
                "--operators", "stage8a_numerical",
                "--max-tokens", "6144",
                "--max-turns", "24",
                "--concurrency", str(concurrency),
                "--output-dir", str(output_dir / "stage8a_baseline"),
            ],
        })

    # 3. Wave 54 & Wave 55 Hard C/Bash/WASM & Stateful Concurrent Evals (48 tasks)
    for wname, bpath in (
        ("wave54_hard_cbw", "runs/wave54-hard-c-bash-wasm-compressed/eval.jsonl"),
        ("wave55_stateful_cbw", "runs/wave55-stateful-concurrent-cbw/eval.jsonl"),
    ):
        plan.append({
            "name": wname,
            "required_files": [bpath],
            "cmd": [
                python_bin, "tools/eval-polyglot-bench.py", "run",
                "--model", model, *ckpt_args,
                "--benchmark", bpath,
                "--label", f"{label}-{wname}",
                "--handover-pressure-tokens", "4096",
                "--concurrency", str(min(4, concurrency)),
                "--resume",
                "--output-dir", str(output_dir / wname),
            ],
        })

    # 4. Full Frozen Release Suites
    if mode == "full-release":
        plan.append({
            "name": "real_polyglot_bench_v2_full",
            "required_files": ["runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl"],
            "cmd": [
                python_bin, "tools/eval-polyglot-bench.py", "run",
                "--model", model, *ckpt_args,
                "--benchmark", "runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl",
                "--label", f"{label}-polyglot-v2-full",
                "--handover-pressure-tokens", "4096",
                "--concurrency", str(min(4, concurrency)),
                "--resume",
                "--output-dir", str(output_dir / "polyglot_v2_full"),
            ],
        })
        plan.append({
            "name": "wave26_29_formal_rtl_dsp_inspect_suite",
            "required_files": [
                "runs/wave27d-deep-formal/eval.jsonl",
                "runs/wave28c-constraints-logic/eval.jsonl",
                "runs/wave28e-verilog-rtl/eval.jsonl",
            ],
            "cmd": [
                python_bin, "tools/eval-wave26-29-suite.py",
                "--model", model, *ckpt_args,
                "--suites", "wave26a,wave26b,wave26c,wave27d,wave28a,wave28b,wave28c,wave28d,wave28e,wave28f,wave29a_cues,wave29a_triplets,wave29b_inspect",
                "--allow-state-note",
                "--concurrency", str(concurrency),
                "--resume",
                "--label", f"{label}-wave26-29",
                "--output-dir", str(output_dir / "wave26_29_suite"),
            ],
        })
        plan.append({
            "name": "visual_loop_env_eval",
            "required_files": ["runs/wave25-visual-loop/eval.jsonl"],
            "cmd": [
                python_bin, "tools/eval-visual-loop.py",
                "--model", model, *ckpt_args,
                "--dataset", "runs/wave25-visual-loop/eval.jsonl",
                "--label", f"{label}-visual-loop",
                "--concurrency", str(concurrency),
                "--output-dir", str(output_dir / "visual_loop_eval"),
            ],
        })

    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("post-stage7", "post-stage8a", "full-release"), required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--downstream-executor-checkpoint", default=None)
    ap.add_argument("--downstream-anchor-checkpoint", default=DEFAULT_ANCHOR)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    plan = build_sweep_plan(
        mode=args.mode,
        label=args.label,
        model=args.model,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        concurrency=args.concurrency,
        downstream_executor=args.downstream_executor_checkpoint,
        downstream_anchor=args.downstream_anchor_checkpoint,
    )

    missing: list[str] = []
    for step in plan:
        for rf in step["required_files"]:
            if not (REPO_ROOT / rf).is_file():
                missing.append(rf)
    if missing:
        raise FileNotFoundError(f"Missing required benchmark files: {missing}")

    if args.dry_run:
        print(json.dumps({"mode": args.mode, "steps": len(plan), "missing_files": 0, "plan": plan}, indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'training'}:{REPO_ROOT / 'tools'}"
    if not env.get("TINKER_API_KEY"):
        kf = Path.home() / "tinker"
        if kf.is_file():
            env["TINKER_API_KEY"] = kf.read_text(encoding="utf-8").strip()

    statuses: dict[str, int] = {}
    for step in plan:
        print(f"[release-sweep] === Running {step['name']} ===", flush=True)
        proc = subprocess.run(step["cmd"], cwd=str(REPO_ROOT), env=env)
        statuses[step["name"]] = int(proc.returncode)
    (args.output_dir / "sweep_manifest.json").write_text(
        json.dumps({"mode": args.mode, "label": args.label, "statuses": statuses, "plan": plan}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if all(rc == 0 for rc in statuses.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
