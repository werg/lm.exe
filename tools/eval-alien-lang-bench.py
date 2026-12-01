#!/usr/bin/env python3
"""AlienLangBench v1 Evaluator — Pure Held-Out Zero-Shot Generalization Benchmark.

Evaluates any Tinker model or sampler checkpoint on `runs/alien-lang-bench-v1/benchmark.jsonl`
with strict protocol-locked `--resume`, deterministic `verify_alien_lang_prediction`, and
Markdown + JSON scoreboards breaking down:
  - Overall (`86` tasks)
  - Pillar A (`esoteric_oss`: `uxntal`, `uiua`, `icon`, `rexx`, `snobol4`) vs
    Pillar B (`novel_spec`: `stackflux`, `termrule`, `gridflow`)
  - Per-Language
  - Per-Task-Mode (`execute` vs `repair_or_synth`)
  - Full `Language x Task-Mode` matrix
  - Accuracy, Mean Tokens, and Tokens / Verified Success
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_BENCHMARK = _REPO_ROOT / "runs" / "alien-lang-bench-v1" / "benchmark.jsonl"
PILLAR_ORDER: tuple[str, ...] = ("esoteric_oss", "novel_spec")
LANGUAGE_ORDER: tuple[str, ...] = (
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
    "stackflux",
    "termrule",
    "gridflow",
)
TASK_MODE_ORDER: tuple[str, ...] = ("execute", "repair_or_synth")


def _load_alien_bench_module() -> Any:
    path = _REPO_ROOT / "tools" / "build-alien-lang-bench.py"
    mod_name = "build_alien_lang_bench"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_csv_filter(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() == "all":
        return None
    return [p.strip() for p in s.split(",") if p.strip()]


def _prompt_messages_for_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Strip final gold assistant turn so generation starts right after the user prompt."""
    msgs = list(row.get("messages") or [])
    while msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    return msgs


def _aggregate_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    errors = sum(1 for r in records if r.get("error"))
    tot_tokens = sum(int(r.get("gen_tokens") or 0) for r in records)
    acc = passed / n if n > 0 else 0.0
    mean_tokens = tot_tokens / n if n > 0 else 0.0
    tpvs = (tot_tokens / passed) if passed > 0 else None
    mean_score = float(np.mean([float(r.get("score") or 0.0) for r in records])) if n > 0 else 0.0
    return {
        "count": n,
        "passed": passed,
        "errors": errors,
        "accuracy": round(acc, 4),
        "mean_score": round(mean_score, 4),
        "total_tokens": tot_tokens,
        "mean_tokens": round(mean_tokens, 1),
        "tokens_per_verified_success": round(tpvs, 1) if tpvs is not None else None,
    }


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:.1f}%" if v is not None else "N/A"


def _fmt_num(v: float | None, decimals: int = 1) -> str:
    return f"{v:.{decimals}f}" if v is not None else "N/A"


def build_summary_and_markdown(
    *,
    records: list[dict[str, Any]],
    label: str,
    model: str,
    checkpoint: str | None,
    benchmark_path: Path,
    benchmark_sha256: str,
    elapsed_seconds: float,
    protocol: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    overall = _aggregate_bucket(records)

    pillars_present = [p for p in PILLAR_ORDER if any(rec["pillar"] == p for rec in records)]
    for rec in records:
        if rec["pillar"] not in pillars_present:
            pillars_present.append(rec["pillar"])

    langs_present = [l for l in LANGUAGE_ORDER if any(rec["language"] == l for rec in records)]
    for rec in records:
        if rec["language"] not in langs_present:
            langs_present.append(rec["language"])

    modes_present = [m for m in TASK_MODE_ORDER if any(rec["task_mode"] == m for rec in records)]
    for rec in records:
        if rec["task_mode"] not in modes_present:
            modes_present.append(rec["task_mode"])

    by_pillar = {p: _aggregate_bucket([r for r in records if r["pillar"] == p]) for p in pillars_present}
    by_language: dict[str, Any] = {}
    for lang in langs_present:
        sub = [r for r in records if r["language"] == lang]
        agg = _aggregate_bucket(sub)
        agg["pillar"] = sub[0]["pillar"]
        by_language[lang] = agg

    by_task_mode = {m: _aggregate_bucket([r for r in records if r["task_mode"] == m]) for m in modes_present}

    by_lang_mode: dict[str, dict[str, Any]] = {}
    for lang in langs_present:
        by_lang_mode[lang] = {}
        for mode in modes_present:
            sub = [r for r in records if r["language"] == lang and r["task_mode"] == mode]
            if sub:
                by_lang_mode[lang][mode] = _aggregate_bucket(sub)

    summary = {
        "schema": "alien-lang-bench-v1/eval-summary/v1",
        "label": label,
        "model": model,
        "checkpoint": checkpoint,
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": benchmark_sha256,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "protocol": protocol,
        "overall": overall,
        "by_pillar": by_pillar,
        "by_language": by_language,
        "by_task_mode": by_task_mode,
        "by_language_x_task_mode": by_lang_mode,
    }

    pillar_titles = {
        "esoteric_oss": "Pillar A — Unseen Ultra-Low-Resource OSS (`esoteric_oss`)",
        "novel_spec": "Pillar B — Novel Zero-Contamination Spec (`novel_spec`)",
    }

    lines = [
        f"# AlienLangBench v1 Scoreboard — `{label}`",
        "",
        f"- **Model**: `{model}`",
        f"- **Checkpoint**: `{checkpoint or '(base)'}`",
        f"- **Benchmark**: `{benchmark_path}` (`sha256:{benchmark_sha256[:12]}`)",
        f"- **Overall**: `{overall['passed']}/{overall['count']}` verified (**{_fmt_pct(overall['accuracy'])}**) | "
        f"**Mean Tokens**: `{_fmt_num(overall['mean_tokens'])}` | "
        f"**Tokens / Verified Success**: `{_fmt_num(overall['tokens_per_verified_success'])}`",
        "",
        "## Breakdown by Pillar",
        "",
        "| Pillar | Passed | Accuracy | Mean Tokens | Tokens / Verified Success |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in pillars_present:
        b = by_pillar[p]
        lines.append(
            f"| {pillar_titles.get(p, f'`{p}`')} | {b['passed']}/{b['count']} | "
            f"{_fmt_pct(b['accuracy'])} | {_fmt_num(b['mean_tokens'])} | "
            f"{_fmt_num(b['tokens_per_verified_success'])} |"
        )
    lines.append(
        f"| **OVERALL** | **{overall['passed']}/{overall['count']}** | **{_fmt_pct(overall['accuracy'])}** | "
        f"**{_fmt_num(overall['mean_tokens'])}** | **{_fmt_num(overall['tokens_per_verified_success'])}** |"
    )

    lines.extend(
        [
            "",
            "## Breakdown by Task Mode (`execute` vs `repair_or_synth`)",
            "",
            "| Task Mode | Passed | Accuracy | Mean Tokens | Tokens / Verified Success |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for m in modes_present:
        b = by_task_mode[m]
        lines.append(
            f"| `{m}` | {b['passed']}/{b['count']} | {_fmt_pct(b['accuracy'])} | "
            f"{_fmt_num(b['mean_tokens'])} | {_fmt_num(b['tokens_per_verified_success'])} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Language",
            "",
            "| Language | Pillar | Passed | Accuracy | `execute` | `repair_or_synth` | Mean Tokens | Tokens / Verified Success |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lang in langs_present:
        b = by_language[lang]
        ex_cell = by_lang_mode.get(lang, {}).get("execute")
        rs_cell = by_lang_mode.get(lang, {}).get("repair_or_synth")
        ex_str = f"{ex_cell['passed']}/{ex_cell['count']} ({_fmt_pct(ex_cell['accuracy'])})" if ex_cell else "N/A"
        rs_str = f"{rs_cell['passed']}/{rs_cell['count']} ({_fmt_pct(rs_cell['accuracy'])})" if rs_cell else "N/A"
        lines.append(
            f"| `{lang}` | `{b['pillar']}` | {b['passed']}/{b['count']} | **{_fmt_pct(b['accuracy'])}** | "
            f"{ex_str} | {rs_str} | {_fmt_num(b['mean_tokens'])} | {_fmt_num(b['tokens_per_verified_success'])} |"
        )

    return summary, "\n".join(lines) + "\n"


def evaluate_alien_lang_bench(
    *,
    model: str,
    benchmark_path: Path,
    output_dir: Path,
    checkpoint: str | None = None,
    label: str = "alien-lang-bench",
    effort: float = 0.5,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    max_ctx: int = 65536,
    concurrency: int = 4,
    pillars: list[str] | None = None,
    languages: list[str] | None = None,
    limit: int = 0,
    resume: bool = False,
    gold_smoke: bool = False,
) -> dict[str, Any]:
    ab = _load_alien_bench_module()
    verify_fn = ab.verify_alien_lang_prediction
    extract_gold_fn = ab.extract_assistant_text

    all_rows = [json.loads(ln) for ln in benchmark_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = all_rows
    if pillars:
        pset = set(pillars)
        rows = [r for r in rows if r.get("pillar") in pset]
    if languages:
        lset = set(languages)
        rows = [r for r in rows if r.get("language") in lset]
    if limit > 0:
        rows = rows[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    config_file = output_dir / "run_config.json"

    bench_sha = hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    run_protocol = {
        "model": model,
        "checkpoint": checkpoint,
        "benchmark_sha256": bench_sha,
        "effort": float(effort),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "max_ctx": int(max_ctx),
        "pillars": sorted(pillars) if pillars else None,
        "languages": sorted(languages) if languages else None,
        "limit": int(limit),
        "gold_smoke": bool(gold_smoke),
    }

    existing: dict[str, dict[str, Any]] = {}
    if resume and results_file.is_file():
        if not config_file.is_file():
            raise ValueError(
                f"Cannot --resume in {output_dir}: missing run_config.json protocol metadata; run fresh without --resume."
            )
        saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
        for key, expected_val in run_protocol.items():
            if saved_cfg.get(key) != expected_val:
                raise ValueError(
                    f"Cannot --resume in {output_dir}: protocol mismatch on {key}: "
                    f"saved={saved_cfg.get(key)!r} != requested={expected_val!r}"
                )
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("id"):
                    existing[str(rec["id"])] = rec
        print(f"[eval-alien-lang-bench] protocol-locked resume: {len(existing)}/{len(rows)} cached tasks", flush=True)
    elif results_file.is_file() and not resume:
        results_file.unlink()

    config_file.write_text(
        json.dumps({**run_protocol, "label": label, "benchmark_path": str(benchmark_path)}, indent=2) + "\n",
        encoding="utf-8",
    )

    t0 = time.monotonic()
    sc = None
    sampler = None
    renderer = None
    stop_seqs: list[Any] = []
    extract_parts = None

    if not gold_smoke:
        import tinker
        from tinker_cookbook import model_info, renderers, tokenizer_utils
        from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

        extract_parts = extract_tml_thinking_and_text
        tok = tokenizer_utils.get_tokenizer(model)
        rname = model_info.get_recommended_renderer_name(model)
        renderer = renderers.get_renderer(rname, tok)
        stop_seqs = renderer.get_stop_sequences()
        sc = tinker.ServiceClient()
        if checkpoint:
            sampler = sc.create_sampling_client(model_path=checkpoint).result()
        else:
            sampler = sc.create_sampling_client(base_model=model).result()

    write_lock = threading.Lock()

    def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
        tid = str(row["id"])
        if tid in existing:
            return existing[tid]
        st = time.monotonic()
        gen_tokens = 0
        prompt_tokens = 0
        error: str | None = None
        pred_visible = ""
        ver: dict[str, Any] = {"passed": False, "score": 0.0, "reason": "not_run"}

        if gold_smoke:
            pred_visible = extract_gold_fn(row)
            gen_tokens = max(1, len(pred_visible) // 4)
            ver = verify_fn(row, pred_visible)
        else:
            from tinker import types

            msgs = _prompt_messages_for_row(row)
            prompt_mi = renderer.build_generation_prompt(msgs, effort=effort)
            prompt_tokens = int(prompt_mi.length)
            avail = max_ctx - prompt_tokens - 16
            if avail < 256:
                error = f"context_exhausted:{prompt_tokens}"
                ver = {"passed": False, "score": 0.0, "reason": error}
            else:
                step_max_toks = min(max_tokens, avail)
                try:
                    out = sampler.sample(
                        prompt=prompt_mi,
                        num_samples=1,
                        sampling_params=types.SamplingParams(
                            max_tokens=step_max_toks,
                            temperature=temperature,
                            stop=stop_seqs,
                        ),
                    ).result()
                    seq = out.sequences[0]
                    toks = list(seq.tokens)
                    gen_tokens = len(toks)
                    parsed_msg, _ok = renderer.parse_response(toks)
                    _thinking, pred_visible = extract_parts(parsed_msg)
                    ver = verify_fn(row, pred_visible)
                except Exception as exc:
                    error = f"sample_error:{type(exc).__name__}:{exc}"
                    ver = {"passed": False, "score": 0.0, "reason": error}

        rec = {
            "id": tid,
            "pillar": str(row["pillar"]),
            "language": str(row["language"]),
            "task_mode": str(row["task_mode"]),
            "program_id": str(row["program_id"]),
            "oss_repo": str(row["oss_repo"]),
            "passed": bool(ver.get("passed")),
            "score": round(float(ver.get("score") or 0.0), 4),
            "reason": str(ver.get("reason") or ""),
            "prompt_tokens": prompt_tokens,
            "gen_tokens": gen_tokens,
            "error": error,
            "elapsed_s": round(time.monotonic() - st, 2),
        }
        with write_lock:
            with results_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    try:
        records: list[dict[str, Any]] = []
        done = 0
        workers = max(1, min(4, concurrency) if gold_smoke else concurrency)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_eval_one, r) for r in rows]
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                done += 1
                if done % 10 == 0 or done == len(rows) or not rec["passed"]:
                    print(
                        f"[eval-alien-lang-bench] {done:3d}/{len(rows)} {rec['pillar']} {rec['language']:9s} "
                        f"{rec['task_mode']:15s} {rec['program_id']} pass={int(rec['passed'])} toks={rec['gen_tokens']} "
                        f"({rec['elapsed_s']}s) {'' if rec['passed'] else rec['reason']}",
                        flush=True,
                    )

        by_id = {r["id"]: r for r in records}
        ordered = [by_id[str(r["id"])] for r in rows if str(r["id"]) in by_id]
        with results_file.open("w", encoding="utf-8") as fh:
            for r in ordered:
                fh.write(json.dumps(r) + "\n")

        summary, md = build_summary_and_markdown(
            records=ordered,
            label=label,
            model=model,
            checkpoint=checkpoint,
            benchmark_path=benchmark_path,
            benchmark_sha256=bench_sha,
            elapsed_seconds=time.monotonic() - t0,
            protocol=run_protocol,
        )
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (output_dir / "scoreboard.md").write_text(md, encoding="utf-8")
        print(md, flush=True)
        return summary
    finally:
        if sc is not None:
            try:
                sc.close("success", f"eval-alien-lang-bench-{label}").result()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None, help="Optional Tinker sampler checkpoint URI (tinker://...)")
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="alien-lang-bench")
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--pillars", default="all", help="Comma-separated pillars (`esoteric_oss,novel_spec`) or `all`")
    ap.add_argument("--languages", default="all", help="Comma-separated language names or `all`")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Protocol-locked incremental resume")
    ap.add_argument("--gold-smoke", action="store_true", help="Zero-API-call local smoke verification using gold answers")
    args = ap.parse_args(argv)

    evaluate_alien_lang_bench(
        model=args.model,
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        label=args.label,
        effort=args.effort,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_ctx=args.max_ctx,
        concurrency=args.concurrency,
        pillars=_parse_csv_filter(args.pillars),
        languages=_parse_csv_filter(args.languages),
        limit=args.limit,
        resume=args.resume,
        gold_smoke=args.gold_smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
