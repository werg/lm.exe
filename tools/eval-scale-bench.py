#!/usr/bin/env python3
"""ScaleBench v1 Evaluator — Algorithmic Scale Extrapolation (`S -> M -> L -> XL`).

Evaluates any Tinker model or sampler checkpoint on `runs/scale-bench-v1/benchmark.jsonl`
with full protocol-locked `--resume`, deterministic `verify_scale_bench_prediction`, and
Markdown + JSON scoreboards reporting:
  - Accuracy (verified pass rate)
  - Mean Tokens (generated tokens per task)
  - Tokens-per-Verified-Success (`total_gen_tokens / passed`)
  - Scaling Slope (`XL / S` retention ratio & `XL - S` delta)
broken down by `regime`, `scale_tier`, and the full `regime x scale_tier` matrix.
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
DEFAULT_BENCHMARK = _REPO_ROOT / "runs" / "scale-bench-v1" / "benchmark.jsonl"
TIER_ORDER: tuple[str, ...] = ("S", "M", "L", "XL")
REGIME_ORDER: tuple[str, ...] = (
    "scale-stateful-io",
    "scale-sparse-graph",
    "scale-rtl-cycles",
    "scale-sql-jq-records",
)


def _load_scale_bench_module() -> Any:
    path = _REPO_ROOT / "tools" / "build-scale-bench.py"
    spec = importlib.util.spec_from_file_location("build_scale_bench", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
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


def _scaling_slope(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_t = {t: _aggregate_bucket([r for r in records if r.get("scale_tier") == t]) for t in TIER_ORDER}
    s_acc = by_t["S"]["accuracy"] if by_t["S"]["count"] > 0 else None
    xl_acc = by_t["XL"]["accuracy"] if by_t["XL"]["count"] > 0 else None
    retention = None
    delta = None
    if s_acc is not None and xl_acc is not None:
        delta = round(xl_acc - s_acc, 4)
        if s_acc > 0.0:
            retention = round(xl_acc / s_acc, 4)

    # Same-program S -> XL consistency (prevents aggregate tier accuracy from masking program churn!)
    by_prog: dict[str, dict[str, bool]] = {}
    for r in records:
        pid = str(r.get("program_id") or r.get("base_id") or r.get("id") or "")
        tier = str(r.get("scale_tier") or "")
        if pid and tier:
            by_prog.setdefault(pid, {})[tier] = bool(r.get("passed"))
    s_prog_pass = sum(1 for d in by_prog.values() if d.get("S"))
    xl_prog_pass = sum(1 for d in by_prog.values() if d.get("XL"))
    both_s_and_xl = sum(1 for d in by_prog.values() if d.get("S") and d.get("XL"))
    same_prog_ret = round(both_s_and_xl / s_prog_pass, 4) if s_prog_pass > 0 else None

    return {
        "S_accuracy": s_acc,
        "M_accuracy": by_t["M"]["accuracy"] if by_t["M"]["count"] > 0 else None,
        "L_accuracy": by_t["L"]["accuracy"] if by_t["L"]["count"] > 0 else None,
        "XL_accuracy": xl_acc,
        "xl_over_s_retention": retention,
        "xl_minus_s_delta": delta,
        "programs_total": len(by_prog),
        "same_program_S_passed": s_prog_pass,
        "same_program_XL_passed": xl_prog_pass,
        "same_program_both_S_and_XL": both_s_and_xl,
        "same_program_S_to_XL_retention": same_prog_ret,
    }


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:.1f}%" if v is not None else "N/A"


def _fmt_num(v: float | None, decimals: int = 1) -> str:
    return f"{v:.{decimals}f}" if v is not None else "N/A"


def _fmt_ratio(v: float | None) -> str:
    return f"{v:.3f}x" if v is not None else "N/A"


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
    overall_slope = _scaling_slope(records)
    overall["scaling_slope"] = overall_slope

    regimes_present = [r for r in REGIME_ORDER if any(rec["regime"] == r for rec in records)]
    for rec in records:
        if rec["regime"] not in regimes_present:
            regimes_present.append(rec["regime"])

    by_regime: dict[str, Any] = {}
    for reg in regimes_present:
        sub = [r for r in records if r["regime"] == reg]
        agg = _aggregate_bucket(sub)
        agg["scaling_slope"] = _scaling_slope(sub)
        by_regime[reg] = agg

    by_tier: dict[str, Any] = {}
    for tier in TIER_ORDER:
        sub = [r for r in records if r["scale_tier"] == tier]
        if sub:
            agg = _aggregate_bucket(sub)
            agg["expected_optimal_mode"] = sub[0].get("expected_optimal_mode")
            by_tier[tier] = agg

    by_regime_tier: dict[str, dict[str, Any]] = {}
    for reg in regimes_present:
        by_regime_tier[reg] = {}
        for tier in TIER_ORDER:
            sub = [r for r in records if r["regime"] == reg and r["scale_tier"] == tier]
            if sub:
                by_regime_tier[reg][tier] = _aggregate_bucket(sub)

    summary = {
        "schema": "scale-bench-v1/eval-summary/v1",
        "label": label,
        "model": model,
        "checkpoint": checkpoint,
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": benchmark_sha256,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "protocol": protocol,
        "overall": overall,
        "by_regime": by_regime,
        "by_scale_tier": by_tier,
        "by_regime_x_scale_tier": by_regime_tier,
    }

    lines = [
        f"# ScaleBench v1 Scoreboard — `{label}`",
        "",
        f"- **Model**: `{model}`",
        f"- **Checkpoint**: `{checkpoint or '(base)'}`",
        f"- **Benchmark**: `{benchmark_path}` (`sha256:{benchmark_sha256[:12]}`)",
        f"- **Tasks**: `{overall['passed']}/{overall['count']}` verified (**{_fmt_pct(overall['accuracy'])}**) | "
        f"**Mean Tokens**: `{_fmt_num(overall['mean_tokens'])}` | "
        f"**Tokens / Verified Success**: `{_fmt_num(overall['tokens_per_verified_success'])}` | "
        f"**XL / S Retention**: `{_fmt_ratio(overall_slope['xl_over_s_retention'])}` | "
        f"**Same-Program S&XL**: `{overall_slope['same_program_both_S_and_XL']}/{overall_slope['same_program_S_passed']}` "
        f"(`{_fmt_pct(overall_slope['same_program_S_to_XL_retention'])}`)",
        "",
        "## Breakdown by Scale Tier",
        "",
        "| Scale Tier | Optimal Mode | Passed | Accuracy | Mean Tokens | Tokens / Verified Success |",
        "|:---:|---|---:|---:|---:|---:|",
    ]
    for tier in TIER_ORDER:
        if tier in by_tier:
            t = by_tier[tier]
            lines.append(
                f"| `{tier}` | `{t.get('expected_optimal_mode')}` | {t['passed']}/{t['count']} | "
                f"{_fmt_pct(t['accuracy'])} | {_fmt_num(t['mean_tokens'])} | "
                f"{_fmt_num(t['tokens_per_verified_success'])} |"
            )

    lines.extend(
        [
            "",
            "## Breakdown by Regime & Scaling Slope (`XL / S` Retention)",
            "",
            "| Regime | Passed | Accuracy | `S` | `M` | `L` | `XL` | `XL / S` Retention | Mean Tokens | Tokens / Verified Success |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for reg in regimes_present:
        r = by_regime[reg]
        sl = r["scaling_slope"]
        lines.append(
            f"| `{reg}` | {r['passed']}/{r['count']} | {_fmt_pct(r['accuracy'])} | "
            f"{_fmt_pct(sl['S_accuracy'])} | {_fmt_pct(sl['M_accuracy'])} | "
            f"{_fmt_pct(sl['L_accuracy'])} | {_fmt_pct(sl['XL_accuracy'])} | "
            f"**{_fmt_ratio(sl['xl_over_s_retention'])}** | "
            f"{_fmt_num(r['mean_tokens'])} | {_fmt_num(r['tokens_per_verified_success'])} |"
        )
    lines.append(
        f"| **OVERALL** | **{overall['passed']}/{overall['count']}** | **{_fmt_pct(overall['accuracy'])}** | "
        f"{_fmt_pct(overall_slope['S_accuracy'])} | {_fmt_pct(overall_slope['M_accuracy'])} | "
        f"{_fmt_pct(overall_slope['L_accuracy'])} | {_fmt_pct(overall_slope['XL_accuracy'])} | "
        f"**{_fmt_ratio(overall_slope['xl_over_s_retention'])}** | "
        f"**{_fmt_num(overall['mean_tokens'])}** | **{_fmt_num(overall['tokens_per_verified_success'])}** |"
    )

    lines.extend(
        [
            "",
            "## Full `Regime x Scale Tier` Matrix",
            "",
            "| Regime | Scale Tier | Passed | Accuracy | Mean Tokens | Tokens / Verified Success |",
            "|---|:---:|---:|---:|---:|---:|",
        ]
    )
    for reg in regimes_present:
        for tier in TIER_ORDER:
            cell = by_regime_tier.get(reg, {}).get(tier)
            if cell:
                lines.append(
                    f"| `{reg}` | `{tier}` | {cell['passed']}/{cell['count']} | "
                    f"{_fmt_pct(cell['accuracy'])} | {_fmt_num(cell['mean_tokens'])} | "
                    f"{_fmt_num(cell['tokens_per_verified_success'])} |"
                )

    return summary, "\n".join(lines) + "\n"


def evaluate_scale_bench(
    *,
    model: str,
    benchmark_path: Path,
    output_dir: Path,
    checkpoint: str | None = None,
    label: str = "scale-bench",
    effort: float = 0.5,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    max_ctx: int = 65536,
    concurrency: int = 8,
    regimes: list[str] | None = None,
    tiers: list[str] | None = None,
    limit: int = 0,
    resume: bool = False,
    gold_smoke: bool = False,
) -> dict[str, Any]:
    sb = _load_scale_bench_module()
    verify_fn = sb.verify_scale_bench_prediction
    extract_gold_fn = sb.extract_assistant_text

    all_rows = [json.loads(ln) for ln in benchmark_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = all_rows
    if regimes:
        rset = set(regimes)
        rows = [r for r in rows if r.get("regime") in rset]
    if tiers:
        tset = set(tiers)
        rows = [r for r in rows if r.get("scale_tier") in tset]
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
        "regimes": sorted(regimes) if regimes else None,
        "tiers": sorted(tiers) if tiers else None,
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
        print(f"[eval-scale-bench] protocol-locked resume: {len(existing)}/{len(rows)} cached tasks", flush=True)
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
        from tinker import types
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
            # Deterministic synthetic token proxy for zero-API-call smoke check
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
            "program_id": str(row["program_id"]),
            "regime": str(row["regime"]),
            "scale_tier": str(row["scale_tier"]),
            "scale_param": int(row["scale_param"]),
            "expected_optimal_mode": str(row["expected_optimal_mode"]),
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
                        f"[eval-scale-bench] {done:3d}/{len(rows)} {rec['regime']} {rec['scale_tier']:2s} "
                        f"{rec['program_id']} pass={int(rec['passed'])} toks={rec['gen_tokens']} "
                        f"({rec['elapsed_s']}s) {'' if rec['passed'] else rec['reason']}",
                        flush=True,
                    )

        # Order cleanly matching benchmark.jsonl order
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
                sc.close("success", f"eval-scale-bench-{label}").result()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None, help="Optional Tinker sampler checkpoint URI (tinker://...)")
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="scale-bench")
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--regimes", default="all", help="Comma-separated regime names or 'all'")
    ap.add_argument("--tiers", default="all", help="Comma-separated scale tiers (S,M,L,XL) or 'all'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Protocol-locked incremental resume")
    ap.add_argument("--gold-smoke", action="store_true", help="Zero-API-call local smoke verification using gold answers")
    args = ap.parse_args(argv)

    evaluate_scale_bench(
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
        regimes=_parse_csv_filter(args.regimes),
        tiers=_parse_csv_filter(args.tiers),
        limit=args.limit,
        resume=args.resume,
        gold_smoke=args.gold_smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
