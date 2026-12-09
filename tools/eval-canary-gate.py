#!/usr/bin/env python3
"""Mandatory 5-Pillar Fast Canary Gate for lm.exe checkpoints (~10-15 min).

Never stack a new training stage onto a checkpoint that fails this gate!
Evaluates any Tinker sampler checkpoint (or Base model) across 5 orthogonal pillars
plus explicit Chain-of-Thought health diagnostics:
  1. Core Bridge Polyglot: stratified 16-task 8-language slice of `RealPolyglotBench v2`
     (`cpp`, `java`, `rust`, `c`, `jq`, `sql`, `bash`, `wasm` — 2 tasks each).
  2. Base Generalization / Zero-Regression: `Wave 30B` (Ruby/PHP, 12 tasks) +
     `Wave 34` (Network/Concurrency/Security, 12 tasks).
  3. Unseen Language Transfer: `AlienLangBench v1` Pillar A (`esoteric_oss`, 50 real OSS tasks with language manuals).
  4. Frontier Paradigms: `Wave 31` (SWI-Prolog, Forth, OCaml, Erlang, 12 tasks).
  5. Continuous Numerical Readout: `tinker_num` 92-task 1-prefill held-out eval (21 subtracks).

Plus CoT Health Diagnostics across all 86 single-turn tasks (Pillars 2+3+4):
  - `empty_think_pct` (HARD FAIL if > 5.0% — catches `effort=0.0` leakage!)
  - `cap_trunc_pct` (HARD FAIL if > 25.0% — catches GRPO CoT bloat!)
  - `loop_rep_pct` (HARD FAIL if > 10.0% — catches obsessive re-checking loops!)
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON = _REPO_ROOT / ".venv-tinker" / "bin" / "python"

sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_multilang.interaction_surface import compact, summarize
from tinker_js.canary_gate import (  # noqa: E402
    ALIEN_OSS_TASKS,
    COT_TASKS,
    PHASE_THRESHOLDS,
    POLYGLOT_TASKS,
    STAGE6_CANARY_TASKS,
    STAGE7_8A_CANARY_TASKS,
    WAVE_TASKS_PER_SUITE,
    evaluate_gate_verdict,
)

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
    telemetry_tasks = 0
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

            # Check truncation: trust explicit per-segment `truncated` flag when present
            # (critical for multi-segment `<state_note>` rollouts where total tokens can exceed a single-segment cap!)
            if "truncated" in rec and rec.get("truncated") is not None:
                is_trunc = bool(rec.get("truncated"))
            else:
                is_trunc = ntok >= max_tokens - 16
            if is_trunc:
                cap_trunc += 1
            else:
                finished_total += 1
                if passed:
                    finished_pass += 1

            # Check explicit telemetry first (`think_chars`, `loop_top_line_cnt`), then raw `thinking` text
            if type(rec.get("think_chars")) is int and type(rec.get("loop_top_line_cnt")) is int:
                telemetry_tasks += 1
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
                telemetry_tasks += 1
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
        "telemetry_tasks": telemetry_tasks,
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


def _record_accuracy(
    metrics: dict[str, Any], prefix: str, *, passed: Any, count: Any, expected_count: int
) -> None:
    if type(count) is not int or count != expected_count or type(passed) is not int or not 0 <= passed <= count:
        raise ValueError(f"{prefix}: expected {expected_count} results and a valid pass count, got {passed}/{count}")
    metrics.update({f"{prefix}_passed": passed, f"{prefix}_total": count, f"{prefix}_acc": passed / count})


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
        f"| 2. Base Retention (`Wave 30B` + `Wave 34`) | {metrics.get('base_retention_passed', '-')}/{metrics.get('base_retention_total', '-')} | {100.0 * float(metrics.get('base_retention_acc', 0.0)):.1f}% | Base: 87.5% (21/24 matched tasks) |",
        f"| 3. Unseen Transfer (`AlienLangBench v1` Pillar A with language manuals) | {metrics.get('alien_oss_passed', '-')}/{metrics.get('alien_oss_total', '-')} | {100.0 * float(metrics.get('alien_oss_acc', 0.0)):.1f}% | Base: 28.0% (14/50) |",
        f"| 4. Frontier Paradigms (`Wave 31` Prolog/Forth/OCaml/Erlang) | {metrics.get('wave31_passed', '-')}/{metrics.get('wave31_total', '-')} | {100.0 * float(metrics.get('wave31_acc', 0.0)):.1f}% | Base: 33.3% (4/12) |",
        f"| 5. Continuous `tinker_num` (21 subtracks beating `z=0`) | {metrics.get('num_subtracks_beat_zero', '-')}/{metrics.get('num_subtracks_total', '-')} | - | Target >= 10/21 (bootstrap), >= 12/21 (RL) |",
        *(
            [
                f"| 6. Stage 6 Scale, Realism & Causal Concurrency Canary | {metrics.get('stage6_canary_passed', '-')}/{metrics.get('stage6_canary_total', '-')} | {100.0 * float(metrics.get('stage6_canary_acc', 0.0)):.1f}% | Target >= 25.0% (Canary v2) |"
            ]
            if "stage6_canary_total" in metrics
            else []
        ),
        *(
            [
                f"| 7. Stage 7 Stretch + Stage 8A Numerical Canary | {metrics.get('stage7_8a_canary_passed', '-')}/{metrics.get('stage7_8a_canary_total', '-')} | {100.0 * float(metrics.get('stage7_8a_canary_acc', 0.0)):.1f}% | Target >= 25.0% (Canary v2) |"
            ]
            if "stage7_8a_canary_total" in metrics
            else []
        ),
        "",
        f"## Core Computational CoT Health ({COT_TASKS} Pillar 2+4 Tasks — Gated)",
        "",
        f"- **Empty Thinking**: `{cot.get('empty_think_count', 0)}/{cot.get('total_tasks', 0)}` (`{100.0 * float(cot.get('empty_think_pct', 0.0)):.1f}%`)",
        f"- **Cap Truncated (`>= max_tokens - 16`)**: `{cot.get('cap_trunc_count', 0)}/{cot.get('total_tasks', 0)}` (`{100.0 * float(cot.get('cap_trunc_pct', 0.0)):.1f}%`)",
        f"- **Repetition Loops (`top_line >= 8`)**: `{cot.get('loop_rep_count', 0)}/{cot.get('total_tasks', 0)}` (`{100.0 * float(cot.get('loop_rep_pct', 0.0)):.1f}%`)",
        f"- **Finished Precision**: `{cot.get('finished_passed', 0)}/{cot.get('finished_total', 0)}` (`{100.0 * float(cot.get('finished_precision', 0.0)):.1f}%`)",
        f"- **Median Tokens**: `{cot.get('median_tokens', 0.0)}` (pass median: `{cot.get('median_pass_tokens', 0.0)}`)",
        "",
    ]
    if metrics.get("interaction_surface"):
        lines.extend(["## Interaction calls in the reference datasets", ""])
        lines.extend(f"- {name} — {n}" for name, n in metrics["interaction_surface"].items())
        lines.append("")
    acot = metrics.get("alien_cot_health") or {}
    if acot:
        lines.extend(
            [
                f"## OOD Control CoT Diagnostics (`AlienLangBench` {acot.get('total_tasks', 0)} Tasks — Informational)",
                "",
                f"- **Cap Truncated**: `{acot.get('cap_trunc_count', 0)}/{acot.get('total_tasks', 0)}` (`{100.0 * float(acot.get('cap_trunc_pct', 0.0)):.1f}%`) | **Repetition Loops**: `{acot.get('loop_rep_count', 0)}/{acot.get('total_tasks', 0)}` (`{100.0 * float(acot.get('loop_rep_pct', 0.0)):.1f}%`) | **Finished Precision**: `{acot.get('finished_passed', 0)}/{acot.get('finished_total', 0)}` (`{100.0 * float(acot.get('finished_precision', 0.0)):.1f}%`)",
                "",
            ]
        )
    lines.extend(
        [
            "## Gate Checks",
            "",
            "| Check | Actual | Rule | Status |",
            "|---|---:|---:|:---:|",
        ]
    )
    for c in checks:
        if c.get("diagnostic"):
            st = "INFO (OOD control)"
        else:
            st = "PASS" if c["passed"] else "**FAIL**"
        lines.append(f"| `{c['check']}` | `{c['actual']}` | `{c['op']} {c['threshold']}` | {st} |")
    lines.append("")
    return "\n".join(lines)


def _write_gate_report(path: Path, payload: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    Path(handle.name).replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--checkpoint", default=None, help="Tinker sampler checkpoint URI (omit for Base model)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="canary-gate")
    ap.add_argument("--phase", choices=("bootstrap", "tier1", "rl"), default="bootstrap")
    ap.add_argument("--num-config", type=Path, default=_REPO_ROOT / "training/configs/inkling-v16-clean-slate-phase1-bootstrap.json")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--polyglot-per-track", type=int, default=2)
    ap.add_argument("--skip-num", action="store_true", help="Diagnostic run only, cannot pass the gate")
    ap.add_argument("--skip-polyglot", action="store_true", help="Diagnostic run only, cannot pass the gate")
    ap.add_argument(
        "--include-stage6-canary",
        action="store_true",
        help="Canary Gate v2: also gate Pillar 6 (12-task Stage 6 scale/realism/causal_dag canary >= 25%%)",
    )
    ap.add_argument(
        "--include-stage7-8a-canary",
        action="store_true",
        help="Canary Gate v2: also gate Pillar 7 (12-task Stage 7 stretch + Stage 8A numerical canary >= 25%%)",
    )
    ap.add_argument("--no-enhance-prompts", action="store_true", help="Use legacy bare prompts on Wave/Alien evals")
    ap.add_argument("--allow-state-note", action="store_true", help="Enable optional <state_note> self-interrupt segments")
    ap.add_argument("--interaction-input", action="append", type=Path, default=[],
                    help="Include an additional held-out reference JSONL in the interaction-depth report")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--reaggregate-only",
        action="store_true",
        help="Re-aggregate already-completed pillar summary.json files in --output-dir without invoking Tinker",
    )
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

    surface = compact(summarize([canary_polyglot, *args.interaction_input, *sorted(
        path for prefix in ("wave30b-", "wave34-", "wave31-")
        for path in (_REPO_ROOT / "runs").glob(prefix + "*/eval.jsonl"))]))

    if args.dry_run:
        info = {
            "mode": "dry_run",
            "interaction_surface": surface,
            "polyglot_canary_tasks": n_poly,
            "polyglot_tracks": list(CANARY_POLYGLOT_TRACKS),
            "wave_suites": ["wave30b", "wave34", "wave31"],
            "alien_pillar": "esoteric_oss",
            "alien_with_lang_spec": True,
            "num_config_exists": args.num_config.is_file(),
            "phase": args.phase,
            "thresholds": PHASE_THRESHOLDS[args.phase],
        }
        print(json.dumps(info, indent=2))
        return 0

    report_path = out_dir / "canary_gate.json"
    _write_gate_report(report_path, {
        "label": args.label, "model": args.model, "checkpoint": args.checkpoint,
        "phase": args.phase, "passed": False, "status": "in_progress",
    })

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
    prompt_args: list[str] = []
    if args.no_enhance_prompts:
        prompt_args.append("--no-enhance-prompts")
    if args.allow_state_note:
        prompt_args.append("--allow-state-note")
    py = str(_PYTHON if _PYTHON.is_file() else sys.executable)

    metrics: dict[str, Any] = {"interaction_surface": surface}

    # Pillar 1: Core Bridge Polyglot (RealPolyglotBench v2 8-lang stratified canary)
    if not args.skip_polyglot:
        p1_dir = out_dir / "pillar1_polyglot"
        if not args.reaggregate_only:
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
                    "--handover-pressure-tokens",
                    "4096",
                    "--resume",
                ],
                env,
                "Pillar 1: Core Bridge Polyglot Canary",
            )
        p1_sum = json.loads((p1_dir / "summary.json").read_text(encoding="utf-8"))
        overall_p1 = p1_sum.get("overall") if isinstance(p1_sum.get("overall"), dict) else p1_sum
        _record_accuracy(
            metrics, "polyglot", passed=overall_p1.get("successes"),
            count=overall_p1.get("executions"), expected_count=POLYGLOT_TASKS,
        )

    # Pillars 2 & 4: Wave 30B (12) + Wave 34 (12) + Wave 31 (12)
    p24_dir = out_dir / "pillar24_waves"
    if not args.reaggregate_only:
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
                *prompt_args,
                "--resume",
            ],
            env,
            "Pillars 2 & 4: Wave 30B + Wave 34 + Wave 31",
        )
    w_sum = json.loads((p24_dir / "summary.json").read_text(encoding="utf-8"))
    by_suite = w_sum.get("by_suite") or w_sum.get("suites") or {}
    for suite in ("wave30b", "wave34", "wave31"):
        summary = by_suite.get(suite) or {}
        _record_accuracy(
            metrics, suite, passed=summary.get("passed"),
            count=summary.get("count"), expected_count=WAVE_TASKS_PER_SUITE,
        )
    _record_accuracy(
        metrics, "base_retention", passed=metrics["wave30b_passed"] + metrics["wave34_passed"],
        count=metrics["wave30b_total"] + metrics["wave34_total"], expected_count=2 * WAVE_TASKS_PER_SUITE,
    )

    # Pillar 3: AlienLangBench v1 real OSS with language manuals.
    p3_dir = out_dir / "pillar3_alien_oss_withspec"
    if not args.reaggregate_only:
        _run_subproc(
            [
                py,
                "tools/eval-alien-lang-bench.py",
                "--model",
                args.model,
                *ckpt_args,
                "--pillars",
                "esoteric_oss",
                "--with-lang-spec",
                "--concurrency",
                str(args.concurrency),
                "--output-dir",
                str(p3_dir),
                "--label",
                f"{args.label}-alien-oss-withspec",
                *prompt_args,
                "--resume",
            ],
            env,
            "Pillar 3: AlienLangBench v1 real OSS with language manuals",
        )
    a_sum = json.loads((p3_dir / "summary.json").read_text(encoding="utf-8"))
    a_oss = (a_sum.get("by_pillar") or {}).get("esoteric_oss") or {}
    _record_accuracy(
        metrics, "alien_oss", passed=a_oss.get("passed"), count=a_oss.get("count"),
        expected_count=ALIEN_OSS_TASKS,
    )

    # Pillar 5: tinker_num 92-task 1-prefill readout
    if not args.skip_num:
        num_cfg = json.loads(args.num_config.read_text(encoding="utf-8"))
        if num_cfg.get("model") != args.model:
            raise ValueError(f"{args.num_config} must use the gated model {args.model}")
        p5_dir = out_dir / "pillar5_tinker_num"
        if not args.reaggregate_only:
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
            z_loss = (zero_map.get(k) or {}).get("loss") if isinstance(zero_map.get(k), dict) else None
            if (
                z_loss is not None
                and math.isfinite(float(z_loss))
                and math.isfinite(float(v["loss"]))
                and v.get("count") == zero_map[k].get("count")
                and type(v.get("count")) is int
                and v["count"] > 0
            ):
                total_sub += 1
                if float(v["loss"]) < float(z_loss):
                    beat_zero += 1
        metrics["num_subtracks_beat_zero"] = beat_zero
        metrics["num_subtracks_total"] = total_sub

    # Pillar 6 (Canary Gate v2 opt-in): 12-task Stage 6 Scale, Realism & Causal Concurrency Canary
    if args.include_stage6_canary:
        p6_dir = out_dir / "pillar6_stage6_canary"
        if not args.reaggregate_only:
            _run_subproc(
                [
                    py,
                    "tools/eval-stage5-operators.py",
                    "--label",
                    f"{args.label}-stage6-canary",
                    "--model",
                    args.model,
                    *ckpt_args,
                    "--operators",
                    "stage6_canary",
                    "--max-tokens",
                    "6144",
                    "--max-turns",
                    "20",
                    "--concurrency",
                    str(args.concurrency),
                    "--output-dir",
                    str(p6_dir),
                ],
                env,
                "Pillar 6: Stage 6 Scale, Realism & Causal Concurrency Canary (12 tasks)",
            )
        s6_sum = json.loads((p6_dir / "summary.json").read_text(encoding="utf-8"))
        s6_op = (s6_sum.get("by_operator") or {}).get("stage6_canary") or {}
        s6_count = s6_op.get("count") if s6_op.get("count") is not None else s6_op.get("total")
        _record_accuracy(
            metrics,
            "stage6_canary",
            passed=s6_op.get("passed"),
            count=s6_count,
            expected_count=STAGE6_CANARY_TASKS,
        )

    # Pillar 7 (Canary Gate v2 opt-in): 12-task Stage 7 Stretch + Stage 8A Numerical Canary
    if args.include_stage7_8a_canary:
        p7_dir = out_dir / "pillar7_stage7_8a_canary"
        if not args.reaggregate_only:
            _run_subproc(
                [
                    py,
                    "tools/eval-stage5-operators.py",
                    "--label",
                    f"{args.label}-stage7-8a-canary",
                    "--model",
                    args.model,
                    *ckpt_args,
                    "--operators",
                    "stage7_8a_canary",
                    "--max-tokens",
                    "6144",
                    "--max-turns",
                    "24",
                    "--concurrency",
                    str(args.concurrency),
                    "--output-dir",
                    str(p7_dir),
                ],
                env,
                "Pillar 7: Stage 7 Stretch + Stage 8A Numerical Canary (12 tasks)",
            )
        s78_sum = json.loads((p7_dir / "summary.json").read_text(encoding="utf-8"))
        s78_op = (s78_sum.get("by_operator") or {}).get("stage7_8a_canary") or {}
        s78_count = s78_op.get("count") if s78_op.get("count") is not None else s78_op.get("total")
        _record_accuracy(
            metrics,
            "stage7_8a_canary",
            passed=s78_op.get("passed"),
            count=s78_count,
            expected_count=STAGE7_8A_CANARY_TASKS,
        )

    # Core CoT Health Diagnostics (36 Pillar 2+4 computational tasks — gated) + AlienLangBench OOD control (50 tasks — diagnostic)
    metrics["cot_health"] = analyze_cot_health([p24_dir / "results.jsonl"])
    metrics["alien_cot_health"] = analyze_cot_health([p3_dir / "results.jsonl"])

    elapsed_s = round(time.monotonic() - t0, 1)
    all_passed, checks = evaluate_gate_verdict(metrics, phase=args.phase)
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
    _write_gate_report(report_path, payload)
    (out_dir / "canary_gate.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md, flush=True)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
