#!/usr/bin/env python3
"""Mandatory 5-Pillar Fast Canary Gate for lm.exe checkpoints (~10-15 min).

Never stack a new training stage onto a checkpoint that fails this gate!
Evaluates any Tinker sampler checkpoint (or Base model) across 5 orthogonal pillars
plus explicit Chain-of-Thought health diagnostics:
  1. Core Bridge Polyglot: stratified 16-task 8-language slice of `RealPolyglotBench v2`
     (`cpp`, `java`, `rust`, `c`, `jq`, `sql`, `bash`, `wasm` — 2 tasks each).
  2. Base Generalization / Zero-Regression: `Wave 30B` (Ruby/PHP, 12 tasks) +
     `Wave 34` (Network/Concurrency/Security, 12 tasks).
  3. Unseen Language Transfer: `AlienLangBench v1` Pillar B (`novel_spec`, 36 tasks).
  4. Frontier Paradigms: `Wave 31` (SWI-Prolog, Forth, OCaml, Erlang, 12 tasks).
  5. Continuous Numerical Readout: `tinker_num` 92-task 1-prefill held-out eval (21 subtracks).

Plus CoT Health Diagnostics across all 72 single-turn tasks (Pillars 2+3+4):
  - `empty_think_pct` (HARD FAIL if > 5.0% — catches `effort=0.0` leakage!)
  - `cap_trunc_pct` (HARD FAIL if > 25.0% — catches GRPO CoT bloat!)
  - `loop_rep_pct` (HARD FAIL if > 10.0% — catches obsessive re-checking loops!)
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON = _REPO_ROOT / ".venv-tinker" / "bin" / "python"

CANARY_POLYGLOT_TRACKS: tuple[str, ...] = (
    "cpp-messy-io",
    "java-messy-io",
    "rust-messy-io",
    "c-messy-io",
    "jq-messy-io",
    "sql-oss-schema",
    "bash-messy-io",
    "wasm-oss-real",
)

BASE_REFERENCE: dict[str, Any] = {
    "wave30b_acc": 11 / 12,        # 91.7%
    "wave34_acc": 32 / 36,         # 88.9%
    "alien_pillar_b_acc": 20 / 36, # 55.6%
    "wave31_acc": 4 / 12,          # 33.3%
    "stage17b_polyglot_v2_acc": 93 / 150,  # 62.0%
}

PHASE_THRESHOLDS: dict[str, dict[str, float]] = {
    "bootstrap": {
        "polyglot_min_acc": 0.30,
        "base_retention_min_acc": 0.75,
        "alien_pillar_b_min_acc": 0.44,
        "wave31_min_acc": 0.25,
        "num_min_subtracks_beat_zero": 10,
        "max_empty_think_pct": 0.05,
        "max_cap_trunc_pct": 0.25,
        "max_loop_rep_pct": 0.10,
    },
    "rl": {
        "polyglot_min_acc": 0.50,
        "base_retention_min_acc": 0.78,
        "alien_pillar_b_min_acc": 0.47,
        "wave31_min_acc": 0.33,
        "num_min_subtracks_beat_zero": 12,
        "max_empty_think_pct": 0.05,
        "max_cap_trunc_pct": 0.22,
        "max_loop_rep_pct": 0.08,
    },
}


def build_stratified_polyglot_canary(
    src_benchmark: Path,
    dst_canary: Path,
    *,
    tracks: tuple[str, ...] = CANARY_POLYGLOT_TRACKS,
    per_track: int = 2,
) -> int:
    """Extract a deterministic stratified slice (`per_track` tasks per track) from RealPolyglotBench v2."""
    by_track: dict[str, list[dict[str, Any]]] = {t: [] for t in tracks}
    for line in src_benchmark.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tr = str(row.get("track") or "")
        if tr in by_track and len(by_track[tr]) < per_track:
            by_track[tr].append(row)
    selected: list[dict[str, Any]] = []
    for t in tracks:
        selected.extend(by_track[t])
    dst_canary.parent.mkdir(parents=True, exist_ok=True)
    with dst_canary.open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row) + "\n")
    return len(selected)


def analyze_cot_health(prediction_files: list[Path], *, max_tokens: int = 8192) -> dict[str, Any]:
    """Compute CoT health diagnostics (`empty_think_pct`, `cap_trunc_pct`, `loop_rep_pct`, `median_tokens`)."""
    total = 0
    empty_think = 0
    cap_trunc = 0
    loop_rep = 0
    toks_all: list[int] = []
    toks_pass: list[int] = []
    finished_total = 0
    finished_pass = 0

    for pf in prediction_files:
        if not pf.is_file():
            continue
        for line in pf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            total += 1
            ntok = int(rec.get("gen_tokens") or rec.get("generated_tokens") or rec.get("tokens") or 0)
            toks_all.append(ntok)
            passed = bool(rec.get("passed"))
            if passed:
                toks_pass.append(ntok)

            # Check truncation
            is_trunc = bool(rec.get("truncated")) or (ntok >= max_tokens - 16)
            if is_trunc:
                cap_trunc += 1
            else:
                finished_total += 1
                if passed:
                    finished_pass += 1

            # Check explicit telemetry first (`think_chars`, `loop_top_line_cnt`), then raw `thinking` text
            if rec.get("think_chars") is not None:
                if int(rec["think_chars"]) == 0:
                    empty_think += 1
                if int(rec.get("loop_top_line_cnt") or 0) >= 8:
                    loop_rep += 1
                continue

            th = rec.get("thinking")
            if th is None and isinstance(rec.get("raw_thinking"), str):
                th = rec.get("raw_thinking")
            if th is None and isinstance(rec.get("messages"), list):
                for m in reversed(rec["messages"]):
                    if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), list):
                        parts = [
                            str(p.get("thinking") or "")
                            for p in m["content"]
                            if isinstance(p, dict) and p.get("type") == "thinking"
                        ]
                        th = "\n".join(parts)
                        break
            if isinstance(th, str):
                th_s = th.strip()
                if len(th_s) == 0:
                    empty_think += 1
                else:
                    lines = [
                        re.sub(r"\s+", " ", ln.strip())
                        for ln in th_s.splitlines()
                        if len(ln.strip()) >= 12
                    ]
                    if lines:
                        top_cnt = Counter(lines).most_common(1)[0][1]
                        if top_cnt >= 8:
                            loop_rep += 1
            elif ntok > 0 and ntok < 220 and not passed:
                # Fallback heuristic when a predictions.jsonl doesn't serialize raw thinking separately
                vis = str(rec.get("prediction") or rec.get("visible") or "")
                if len(vis) >= 0.75 * (ntok * 3.5):
                    empty_think += 1

    return {
        "total_tasks": total,
        "empty_think_count": empty_think,
        "empty_think_pct": round(empty_think / max(1, total), 4),
        "cap_trunc_count": cap_trunc,
        "cap_trunc_pct": round(cap_trunc / max(1, total), 4),
        "loop_rep_count": loop_rep,
        "loop_rep_pct": round(loop_rep / max(1, total), 4),
        "median_tokens": round(float(statistics.median(toks_all)), 1) if toks_all else 0.0,
        "median_pass_tokens": round(float(statistics.median(toks_pass)), 1) if toks_pass else 0.0,
        "finished_precision": round(finished_pass / max(1, finished_total), 4) if finished_total else 0.0,
        "finished_passed": finished_pass,
        "finished_total": finished_total,
    }


def evaluate_gate_verdict(
    metrics: dict[str, Any],
    *,
    phase: str = "bootstrap",
    skip_num: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    """Evaluate all hard gates and return `(all_passed, list_of_checks)`."""
    th = PHASE_THRESHOLDS[phase]
    checks: list[dict[str, Any]] = []

    def _add(name: str, actual: float | int, op: str, limit: float | int) -> None:
        ok = (actual >= limit) if op == ">=" else (actual <= limit)
        checks.append({"check": name, "actual": actual, "op": op, "threshold": limit, "passed": bool(ok)})

    if "polyglot_acc" in metrics:
        _add("pillar1_polyglot_bridge_acc", round(float(metrics["polyglot_acc"]), 4), ">=", th["polyglot_min_acc"])
    if "base_retention_acc" in metrics:
        _add("pillar2_base_retention_acc", round(float(metrics["base_retention_acc"]), 4), ">=", th["base_retention_min_acc"])
    if "alien_pillar_b_acc" in metrics:
        _add("pillar3_alien_pillar_b_acc", round(float(metrics["alien_pillar_b_acc"]), 4), ">=", th["alien_pillar_b_min_acc"])
    if "wave31_acc" in metrics:
        _add("pillar4_wave31_frontier_acc", round(float(metrics["wave31_acc"]), 4), ">=", th["wave31_min_acc"])
    if (not skip_num) and ("num_subtracks_beat_zero" in metrics):
        _add("pillar5_tinker_num_beat_zero", int(metrics["num_subtracks_beat_zero"]), ">=", int(th["num_min_subtracks_beat_zero"]))

    cot = metrics.get("cot_health") or {}
    if cot.get("total_tasks", 0) > 0:
        _add("cot_empty_think_pct", float(cot["empty_think_pct"]), "<=", th["max_empty_think_pct"])
        _add("cot_cap_trunc_pct", float(cot["cap_trunc_pct"]), "<=", th["max_cap_trunc_pct"])
        _add("cot_loop_rep_pct", float(cot["loop_rep_pct"]), "<=", th["max_loop_rep_pct"])

    return all(c["passed"] for c in checks), checks


def _run_subproc(cmd: list[str], env: dict[str, str], label: str) -> None:
    print(f"[canary-gate] >>> {label}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, cwd=str(_REPO_ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Canary pillar '{label}' failed with exit code {res.returncode}")


def format_canary_markdown(
    *,
    label: str,
    model: str,
    checkpoint: str | None,
    phase: str,
    passed: bool,
    metrics: dict[str, Any],
    checks: list[dict[str, Any]],
    elapsed_s: float,
) -> str:
    verdict = "PASS" if passed else "FAIL"
    cot = metrics.get("cot_health") or {}
    lines = [
        f"# Canary Gate Report — `{label}` (**{verdict}**)",
        "",
        f"- **Model**: `{model}`",
        f"- **Checkpoint**: `{checkpoint or '(base)'}`",
        f"- **Gate Profile**: `{phase}` | **Elapsed**: `{elapsed_s:.1f}s`",
        "",
        "## 5-Pillar Summary vs. Base `Inkling-2-Mini`",
        "",
        "| Pillar | Score | Accuracy | Reference |",
        "|---|---:|---:|---|",
        f"| 1. Core Bridge Polyglot (`RealPolyglotBench v2` 8-lang canary) | {metrics.get('polyglot_passed', '-')}/{metrics.get('polyglot_total', '-')} | {100.0 * float(metrics.get('polyglot_acc', 0.0)):.1f}% | Stage 17B full: 62.0% |",
        f"| 2. Base Retention (`Wave 30B` + `Wave 34`) | {metrics.get('base_retention_passed', '-')}/{metrics.get('base_retention_total', '-')} | {100.0 * float(metrics.get('base_retention_acc', 0.0)):.1f}% | Base: ~90.3% (W30B 91.7%, W34 88.9%) |",
        f"| 3. Unseen Transfer (`AlienLangBench v1` Pillar B) | {metrics.get('alien_pillar_b_passed', '-')}/{metrics.get('alien_pillar_b_total', '-')} | {100.0 * float(metrics.get('alien_pillar_b_acc', 0.0)):.1f}% | Base: 55.6% (20/36) |",
        f"| 4. Frontier Paradigms (`Wave 31` Prolog/Forth/OCaml/Erlang) | {metrics.get('wave31_passed', '-')}/{metrics.get('wave31_total', '-')} | {100.0 * float(metrics.get('wave31_acc', 0.0)):.1f}% | Base: 33.3% (4/12) |",
        f"| 5. Continuous `tinker_num` (21 subtracks beating `z=0`) | {metrics.get('num_subtracks_beat_zero', '-')}/{metrics.get('num_subtracks_total', '-')} | - | Target >= 10/21 (bootstrap), >= 12/21 (RL) |",
        "",
        "## CoT Health Diagnostics (72 Single-Turn Tasks)",
        "",
        f"- **Empty Thinking**: `{cot.get('empty_think_count', 0)}/{cot.get('total_tasks', 0)}` (`{100.0 * float(cot.get('empty_think_pct', 0.0)):.1f}%`)",
        f"- **Cap Truncated (`>= max_tokens - 16`)**: `{cot.get('cap_trunc_count', 0)}/{cot.get('total_tasks', 0)}` (`{100.0 * float(cot.get('cap_trunc_pct', 0.0)):.1f}%`)",
        f"- **Repetition Loops (`top_line >= 8`)**: `{cot.get('loop_rep_count', 0)}/{cot.get('total_tasks', 0)}` (`{100.0 * float(cot.get('loop_rep_pct', 0.0)):.1f}%`)",
        f"- **Finished Precision**: `{cot.get('finished_passed', 0)}/{cot.get('finished_total', 0)}` (`{100.0 * float(cot.get('finished_precision', 0.0)):.1f}%`)",
        f"- **Median Tokens**: `{cot.get('median_tokens', 0.0)}` (pass median: `{cot.get('median_pass_tokens', 0.0)}`)",
        "",
        "## Gate Checks",
        "",
        "| Check | Actual | Rule | Status |",
        "|---|---:|---:|:---:|",
    ]
    for c in checks:
        st = "PASS" if c["passed"] else "**FAIL**"
        lines.append(f"| `{c['check']}` | `{c['actual']}` | `{c['op']} {c['threshold']}` | {st} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--checkpoint", default=None, help="Tinker sampler checkpoint URI (omit for Base model)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="canary-gate")
    ap.add_argument("--phase", choices=("bootstrap", "rl"), default="bootstrap")
    ap.add_argument("--num-config", type=Path, default=_REPO_ROOT / "training/configs/inkling-v16-clean-slate-phase1-bootstrap.json")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--polyglot-per-track", type=int, default=2)
    ap.add_argument("--skip-num", action="store_true")
    ap.add_argument("--skip-polyglot", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    out_dir = args.output_dir if args.output_dir.is_absolute() else (_REPO_ROOT / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    polyglot_src = _REPO_ROOT / "runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl"
    canary_polyglot = out_dir / "polyglot_v2_canary.jsonl"
    n_poly = build_stratified_polyglot_canary(
        polyglot_src,
        canary_polyglot,
        per_track=args.polyglot_per_track,
    )

    if args.dry_run:
        info = {
            "mode": "dry_run",
            "polyglot_canary_tasks": n_poly,
            "polyglot_tracks": list(CANARY_POLYGLOT_TRACKS),
            "wave_suites": ["wave30b", "wave34", "wave31"],
            "alien_pillar": "B",
            "num_config_exists": args.num_config.is_file(),
            "phase": args.phase,
            "thresholds": PHASE_THRESHOLDS[args.phase],
        }
        print(json.dumps(info, indent=2))
        return 0

    t0 = time.monotonic()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'training'}:{_REPO_ROOT / 'tools'}"
    home = str(Path.home())
    env["PATH"] = f"{home}/.local/bin:{home}/.local/go/bin:{home}/.nix-profile/bin:" + env.get("PATH", "")
    if not env.get("TINKER_API_KEY"):
        key_file = Path.home() / "tinker"
        if key_file.is_file():
            env["TINKER_API_KEY"] = key_file.read_text(encoding="utf-8").strip()

    ckpt_args = ["--checkpoint", args.checkpoint] if args.checkpoint else []
    py = str(_PYTHON if _PYTHON.is_file() else sys.executable)

    metrics: dict[str, Any] = {}

    # Pillar 1: Core Bridge Polyglot (RealPolyglotBench v2 8-lang stratified canary)
    if not args.skip_polyglot:
        p1_dir = out_dir / "pillar1_polyglot"
        _run_subproc(
            [
                py,
                "tools/eval-polyglot-bench.py",
                "run",
                "--model",
                args.model,
                *ckpt_args,
                "--benchmark",
                str(canary_polyglot),
                "--tracks",
                ",".join(CANARY_POLYGLOT_TRACKS),
                "--output-dir",
                str(p1_dir),
                "--label",
                f"{args.label}-polyglot",
                "--concurrency",
                str(min(4, args.concurrency)),
                "--resume",
            ],
            env,
            "Pillar 1: Core Bridge Polyglot Canary",
        )
        p1_sum = json.loads((p1_dir / "summary.json").read_text(encoding="utf-8"))
        overall_p1 = p1_sum.get("overall") if isinstance(p1_sum.get("overall"), dict) else p1_sum
        p1_passed = int(overall_p1.get("passed") or overall_p1.get("successes") or 0)
        p1_total = int(overall_p1.get("total") or overall_p1.get("tasks") or n_poly)
        metrics["polyglot_passed"] = p1_passed
        metrics["polyglot_total"] = p1_total
        metrics["polyglot_acc"] = p1_passed / max(1, p1_total)

    # Pillars 2 & 4: Wave 30B (12) + Wave 34 (12) + Wave 31 (12)
    p24_dir = out_dir / "pillar24_waves"
    _run_subproc(
        [
            py,
            "tools/eval-wave26-29-suite.py",
            "--model",
            args.model,
            *ckpt_args,
            "--suites",
            "wave30b,wave34,wave31",
            "--limit-per-suite",
            "12",
            "--concurrency",
            str(args.concurrency),
            "--output-dir",
            str(p24_dir),
            "--label",
            f"{args.label}-waves",
            "--resume",
        ],
        env,
        "Pillars 2 & 4: Wave 30B + Wave 34 + Wave 31",
    )
    w_sum = json.loads((p24_dir / "summary.json").read_text(encoding="utf-8"))
    by_suite = w_sum.get("by_suite") or w_sum.get("suites") or {}
    w30b = by_suite.get("wave30b") or {}
    w34 = by_suite.get("wave34") or {}
    w31 = by_suite.get("wave31") or {}
    ret_passed = int(w30b.get("passed", 0)) + int(w34.get("passed", 0))
    ret_total = int(w30b.get("count") or w30b.get("total") or 0) + int(w34.get("count") or w34.get("total") or 0)
    metrics["wave30b_passed"] = int(w30b.get("passed", 0))
    metrics["wave30b_total"] = int(w30b.get("count") or w30b.get("total") or 0)
    metrics["wave34_passed"] = int(w34.get("passed", 0))
    metrics["wave34_total"] = int(w34.get("count") or w34.get("total") or 0)
    metrics["base_retention_passed"] = ret_passed
    metrics["base_retention_total"] = ret_total
    metrics["base_retention_acc"] = ret_passed / max(1, ret_total)
    w31_p = int(w31.get("passed", 0))
    w31_t = int(w31.get("count") or w31.get("total") or 0)
    metrics["wave31_passed"] = w31_p
    metrics["wave31_total"] = w31_t
    metrics["wave31_acc"] = w31_p / max(1, w31_t)

    # Pillar 3: AlienLangBench v1 Pillar B (36 tasks)
    p3_dir = out_dir / "pillar3_alien_b"
    _run_subproc(
        [
            py,
            "tools/eval-alien-lang-bench.py",
            "--model",
            args.model,
            *ckpt_args,
            "--pillars",
            "novel_spec",
            "--concurrency",
            str(args.concurrency),
            "--output-dir",
            str(p3_dir),
            "--label",
            f"{args.label}-alien-b",
            "--resume",
        ],
        env,
        "Pillar 3: AlienLangBench v1 Pillar B (novel_spec)",
    )
    a_sum = json.loads((p3_dir / "summary.json").read_text(encoding="utf-8"))
    a_ov = a_sum.get("overall") if isinstance(a_sum.get("overall"), dict) else a_sum
    a_p = int(a_ov.get("passed", 0))
    a_t = int(a_ov.get("count") or a_ov.get("total") or a_ov.get("tasks") or 0)
    metrics["alien_pillar_b_passed"] = a_p
    metrics["alien_pillar_b_total"] = a_t
    metrics["alien_pillar_b_acc"] = a_p / max(1, a_t)

    # Pillar 5: tinker_num 92-task 1-prefill readout
    if not args.skip_num:
        p5_dir = out_dir / "pillar5_tinker_num"
        _run_subproc(
            [
                py,
                "tools/eval-tinker-num.py",
                "--config",
                str(args.num_config),
                *ckpt_args,
                "--output-dir",
                str(p5_dir),
                "--label",
                f"{args.label}-num",
            ],
            env,
            "Pillar 5: tinker_num 92-task Held-Out Readout",
        )
        n_sum = json.loads((p5_dir / "summary.json").read_text(encoding="utf-8"))
        sub_map = n_sum.get("eval_num_summary") or n_sum.get("by_subtrack") or {}
        zero_map = n_sum.get("zero_baseline_summary") or {}
        beat_zero = 0
        total_sub = 0
        for k, v in sub_map.items():
            if not isinstance(v, dict) or "loss" not in v:
                continue
            total_sub += 1
            z_loss = (zero_map.get(k) or {}).get("loss") if isinstance(zero_map.get(k), dict) else None
            if z_loss is not None:
                if float(v["loss"]) < float(z_loss):
                    beat_zero += 1
            elif float(v["loss"]) < 1.0:
                beat_zero += 1
        metrics["num_subtracks_beat_zero"] = beat_zero
        metrics["num_subtracks_total"] = total_sub

    # CoT Health Diagnostics across all 72 single-turn predictions
    pred_files = (
        list(p24_dir.glob("**/results.jsonl"))
        + list(p3_dir.glob("**/results.jsonl"))
        + list(p24_dir.glob("**/predictions.jsonl"))
        + list(p3_dir.glob("**/predictions.jsonl"))
    )
    metrics["cot_health"] = analyze_cot_health(pred_files)

    elapsed_s = round(time.monotonic() - t0, 1)
    all_passed, checks = evaluate_gate_verdict(metrics, phase=args.phase, skip_num=args.skip_num)
    report_md = format_canary_markdown(
        label=args.label,
        model=args.model,
        checkpoint=args.checkpoint,
        phase=args.phase,
        passed=all_passed,
        metrics=metrics,
        checks=checks,
        elapsed_s=elapsed_s,
    )
    payload = {
        "label": args.label,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "phase": args.phase,
        "passed": all_passed,
        "elapsed_seconds": elapsed_s,
        "metrics": metrics,
        "checks": checks,
    }
    (out_dir / "canary_gate.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "canary_gate.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md, flush=True)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
