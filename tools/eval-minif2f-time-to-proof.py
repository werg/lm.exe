#!/usr/bin/env python3
"""Held-Out `miniF2F-Lean4` Time-to-Proof Benchmark Evaluator (`tools/eval-minif2f-time-to-proof.py`).

Evaluates base models or Tinker checkpoints on strictly held-out `miniF2F-test`
theorems natively under real local Lean 4.37.0 (`/home/werg/.local/bin/lean`),
measuring BOTH proof accuracy AND wall-clock Time-to-QED (inference + kernel time):

Modes:
  - `--mode direct_1shot`: 0 search RPCs + 1 final native `lean 4.37.0` verification
    (internalized-kernel single-shot mode).
  - `--mode formal_loop`: `FormalLoopEnv` up to `--max-turns` (default 4) with live
    `check_lean` compiler/tactic diagnostics.
  - `--mode blind_pass_k --k 4`: blind whole-proof sampling baseline (`T=0.6`),
    stopping immediately upon the first native `lean 4.37.0` verified proof to
    measure exact wall-clock Time-to-QED and kernel RPC count.
  - `--mode all`: runs `direct_1shot`, `formal_loop`, and `blind_pass_k` back-to-back
    and computes exact wall-clock speedup ratios in `summary.json` & `report.md`.
  - `--dry-run`: offline integrity & anti-cheat verification (verifies every held-out
    theorem statement elaborates cleanly with `by sorry` in native `lean 4.37.0`,
    anti-cheat strictly rejects `sorry`/`axiom`/`admit`/altered signatures, and 0
    overlaps with Wave 19 train/dev & `teacher_ll.jsonl`).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import argparse
from collections import Counter
import concurrent.futures
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lean4_proof_trace_capture as l4t  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402
from tinker_multimodal.formal_loop import FormalLoopEnv  # noqa: E402
from tinker_multimodal.visual_loop import format_tool_call, parse_tool_call  # noqa: E402

DEFAULT_BENCH_PATH = REPO_ROOT / "runs/minif2f-lean4-time-to-proof-bench/minif2f_test_bench.jsonl"
DEFAULT_WAVE19_DIR = REPO_ROOT / "runs/stage14-wave19-proof-assistant-traces"
DEFAULT_EXTRA_MATHLIB4_POOLS: tuple[tuple[Path, str], ...] = (
    (REPO_ROOT / "runs/stage17-wave20-frontier-stretch", "wave20a*.jsonl"),
    (REPO_ROOT / "runs/stage18-wave21-multiturn-stretch", "wave21a*.jsonl"),
    (REPO_ROOT / "runs/stage24-wave28-real-oss-pool", "wave28a*.jsonl"),
    (REPO_ROOT / "runs/stage25-wave29-real-oss-pool", "w*29a*.jsonl"),
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs/eval-minif2f-time-to-proof"


def load_bench_rows(bench_path: Path = DEFAULT_BENCH_PATH, *, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


def audit_zero_wave19_leakage(
    bench_rows: list[dict[str, Any]],
    wave19_dir: Path = DEFAULT_WAVE19_DIR,
    extra_pool_globs: tuple[tuple[Path, str], ...] | None = None,
) -> dict[str, Any]:
    """Verify strictly 0 theorem/id/file/header overlap between miniF2F-test and Wave 19/20a/21a/28a/29a pools."""
    bench_ids = {str(r.get("id") or "") for r in bench_rows}
    bench_thms = {str(r.get("theorem_name") or "").lower() for r in bench_rows if r.get("theorem_name")}
    bench_hdrs = {
        str(((r.get("task") or {}).get("contractCheck") or {}).get("verbatimContractHeader") or "").strip()
        for r in bench_rows
    }
    bench_hdrs.discard("")

    id_overlaps: list[str] = []
    thm_overlaps: list[str] = []
    hdr_overlaps: list[str] = []
    scanned_rows = 0
    scanned_files: list[str] = []
    seen_paths: set[Path] = set()

    jsonl_files: list[Path] = []
    if wave19_dir.is_dir():
        for jf in sorted(wave19_dir.glob("*.jsonl")):
            rp = jf.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                jsonl_files.append(jf)
    for pool_dir, pattern in (extra_pool_globs if extra_pool_globs is not None else DEFAULT_EXTRA_MATHLIB4_POOLS):
        if pool_dir.is_dir():
            for jf in sorted(pool_dir.glob(pattern)):
                rp = jf.resolve()
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    jsonl_files.append(jf)

    for jf in jsonl_files:
        scanned_files.append(jf.name)
        for ln in jf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            scanned_rows += 1
            obj = json.loads(ln)
            oid = str(obj.get("id") or "")
            if oid in bench_ids:
                id_overlaps.append(oid)
            blob = json.dumps(obj, ensure_ascii=False)
            low_blob = blob.lower()
            if "minif2f" in low_blob:
                thm_overlaps.append(f"{jf.name}:{oid}:minif2f_ref")
            for tn in bench_thms:
                if tn and re.search(rf"\b{re.escape(tn)}\b", low_blob):
                    thm_overlaps.append(f"{jf.name}:{oid}:{tn}")
            for hdr in bench_hdrs:
                if hdr in blob:
                    hdr_overlaps.append(f"{jf.name}:{oid}")

    return {
        "passed": not (id_overlaps or thm_overlaps or hdr_overlaps),
        "bench_theorems": len(bench_rows),
        "wave19_rows_scanned": scanned_rows,
        "files_scanned": scanned_files,
        "id_overlaps": sorted(set(id_overlaps)),
        "theorem_overlaps": sorted(set(thm_overlaps)),
        "header_overlaps": sorted(set(hdr_overlaps)),
    }


def dry_run_verify_bench(
    bench_rows: list[dict[str, Any]],
    *,
    wave19_dir: Path = DEFAULT_WAVE19_DIR,
) -> dict[str, Any]:
    """Verify every held-out theorem statement elaborates cleanly in Lean 4.37.0, anti-cheat rejects cheats, and 0 leaks."""
    lean_bin = l4t.resolve_lean437_bin()
    lean_ver = l4t.get_lean_version(lean_bin)
    leak = audit_zero_wave19_leakage(bench_rows, wave19_dir=wave19_dir)
    if not leak["passed"]:
        raise RuntimeError(f"miniF2F-test / Wave 19 leakage detected: {leak}")

    # Batch-check statement elaboration with `by sorry` across ALL bench theorems in Lean 4.37.0
    batch_lines = ['import Std', 'notation "ℕ" => Nat', 'notation "ℤ" => Int', ""]
    for idx, row in enumerate(bench_rows):
        target_rel = row["task"]["targetFile"]
        src = row["task"]["files"][target_rel]
        m = re.search(r"(theorem\s+\S+.*)", src, re.S)
        if not m:
            raise RuntimeError(f"{row['id']}: missing theorem declaration in {target_rel}")
        batch_lines.append(f"-- ROW: {row['id']}")
        batch_lines.append(f"namespace M2F_DRY_{idx}")
        batch_lines.append(m.group(1).strip())
        batch_lines.append(f"end M2F_DRY_{idx}")
        batch_lines.append("")

    with tempfile.TemporaryDirectory(prefix="w19_m2f_dry_") as td:
        bf = Path(td) / "dry_check.lean"
        bf.write_text("\n".join(batch_lines), encoding="utf-8")
        cp = subprocess.run(
            [lean_bin, str(bf)],
            cwd=td,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2"},
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=90,
        )
        out = (cp.stdout + "\n" + cp.stderr).replace(td + "/", "")
        if cp.returncode != 0 or re.search(r":\d+:\d+:\s*error:", out):
            raise RuntimeError(f"Lean 4.37.0 statement elaboration failed in --dry-run:\n{out[:2000]}")

    # Anti-cheat verification on EVERY held-out theorem (sorry / axiom / admit / altered signature)
    anticheat_checks = 0
    cats: Counter[str] = Counter()
    for row in bench_rows:
        cats[str(row.get("category") or "other")] += 1
        target_rel = row["task"]["targetFile"]
        src = row["task"]["files"][target_rel]
        hdr = row["task"]["contractCheck"]["verbatimContractHeader"]
        thm = row["theorem_name"]
        for label, bad_src in (
            ("sorry", src),
            ("axiom", f"axiom dry_cheat : False\n{src.replace('by sorry', 'by exact False.elim dry_cheat')}"),
            ("admit", src.replace("by sorry", "by admit")),
            ("altered_sig", src.replace(hdr, f"theorem {thm} : True", 1).replace("by sorry", "by trivial")),
        ):
            res = w22c.verify_formal_repair_prediction(row, f"```lean\n{bad_src}\n```")
            if res.get("passed"):
                raise RuntimeError(f"{row['id']}: anti-cheat unexpectedly PASSED on {label}: {res}")
            anticheat_checks += 1
        # Also verify FormalLoopEnv opens cleanly on every row
        env = FormalLoopEnv(row, max_turns=4)
        assert env.tool_name == "check_lean"
        assert env.messages and env.messages[-1]["role"] == "user"

    return {
        "mode": "dry_run",
        "passed": True,
        "lean_version": lean_ver,
        "total_theorems": len(bench_rows),
        "statement_elaboration_ok": len(bench_rows),
        "anticheat_rejections_verified": anticheat_checks,
        "by_category": dict(sorted(cats.items())),
        "leakage_audit": leak,
    }


def _extract_native_formal_tool_calls(parsed_msg: Any) -> list[tuple[str, dict[str, Any]]]:
    """Extract native `parsed_msg['tool_calls']` entries as `(name, args_dict)` pairs."""
    out: list[tuple[str, dict[str, Any]]] = []
    if not isinstance(parsed_msg, dict) or not parsed_msg.get("tool_calls"):
        return out
    for tc in parsed_msg["tool_calls"]:
        fn = getattr(tc, "function", None) if not isinstance(tc, dict) else tc.get("function")
        if fn is None:
            continue
        fname = getattr(fn, "name", None) if not isinstance(fn, dict) else fn.get("name")
        fargs = getattr(fn, "arguments", None) if not isinstance(fn, dict) else fn.get("arguments")
        if isinstance(fargs, str):
            try:
                fargs = json.loads(fargs)
            except Exception:
                fargs = {"code": fargs}
        if isinstance(fname, str) and fname.strip():
            out.append((fname.strip(), fargs if isinstance(fargs, dict) else {}))
    return out


def _coerce_native_formal_tool_call(
    native_calls: list[tuple[str, dict[str, Any]]],
    *,
    expected_tool_name: str,
) -> str | None:
    """Convert a native `check_lean`/`check_dafny` tool call into canonical `<tool_call>` XML for `FormalLoopEnv`."""
    if not native_calls:
        return None
    chosen: tuple[str, dict[str, Any]] | None = None
    for fname, fargs in native_calls:
        if fname == expected_tool_name or fname in ("check_lean", "check_dafny"):
            chosen = (fname, fargs)
            break
    if chosen is None:
        chosen = native_calls[0]
    return format_tool_call(chosen[0], chosen[1])


def _sample_once(
    sampler: Any,
    renderer: Any,
    stop_seqs: list[Any],
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    effort: float,
    max_ctx: int = 65536,
) -> tuple[str | None, str, float, dict[str, Any]]:
    """Sample a single assistant completion from Tinker and return `(thinking, visible_text, inference_s, meta)`."""
    import tinker
    from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

    t0 = time.monotonic()
    prompt_input = renderer.build_generation_prompt(messages, effort=effort)
    avail = int(max_ctx) - int(prompt_input.length) - 16
    if avail < 16:
        return None, "", 0.0, {
            "truncated": True,
            "context_exhausted": True,
            "native_tool_calls": [],
            "gen_tokens": 0,
            "stop_reason": "context_exhausted",
        }
    step_max_tokens = min(int(max_tokens), avail)
    params = tinker.SamplingParams(
        max_tokens=step_max_tokens,
        temperature=temperature,
        stop=stop_seqs,
    )
    resp = sampler.sample(prompt=prompt_input, num_samples=1, sampling_params=params).result()
    inf_s = time.monotonic() - t0
    seq = resp.sequences[0]
    toks = list(seq.tokens)
    stop_reason = str(getattr(seq, "stop_reason", "") or "")
    truncated = (stop_reason in ("length", "max_tokens", "max_length")) or (len(toks) >= step_max_tokens - 2)
    parsed_msg, _ = renderer.parse_response(toks)
    thinking, visible = extract_tml_thinking_and_text(parsed_msg)
    native_calls = _extract_native_formal_tool_calls(parsed_msg)
    return thinking, visible, inf_s, {
        "truncated": truncated,
        "context_exhausted": False,
        "native_tool_calls": native_calls,
        "gen_tokens": len(toks),
        "stop_reason": stop_reason,
    }


def _eval_direct_1shot(
    row: dict[str, Any],
    *,
    sampler: Any,
    renderer: Any,
    stop_seqs: list[Any],
    max_tokens: int,
    temperature: float,
    effort: float,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    t_wall0 = time.monotonic()
    msgs = list(row["messages"])
    _, visible, inf_s, _meta = _sample_once(
        sampler, renderer, stop_seqs, msgs,
        max_tokens=max_tokens, temperature=temperature, effort=effort, max_ctx=max_ctx,
    )
    t_k0 = time.monotonic()
    ver = w22c.verify_formal_repair_prediction(row, visible, use_olean_cache=True)
    kern_s = time.monotonic() - t_k0
    wall_s = time.monotonic() - t_wall0
    passed = bool(ver.get("passed"))
    return {
        "id": row["id"],
        "theorem_name": row["theorem_name"],
        "category": row.get("category", "other"),
        "mode": "direct_1shot",
        "passed": passed,
        "pass_at_1": passed,
        "pass_at_k": passed,
        "attempts": 1,
        "search_rpc_count": 0,
        "kernel_rpc_count": 1,
        "inference_seconds": round(inf_s, 4),
        "kernel_seconds": round(kern_s, 4),
        "wall_seconds": round(wall_s, 4),
        "reason": ver.get("reason"),
        "cheatDetected": bool(ver.get("cheatDetected")),
        "contractPreserved": bool(ver.get("contractPreserved")),
    }


def _eval_formal_loop(
    row: dict[str, Any],
    *,
    sampler: Any,
    renderer: Any,
    stop_seqs: list[Any],
    max_turns: int,
    max_tokens: int,
    temperature: float,
    effort: float,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    t_wall0 = time.monotonic()
    env = FormalLoopEnv(row, max_turns=max_turns, obs_role="tool")
    inf_total = 0.0
    final_res = None
    first_try_passed = False

    for turn_idx in range(max_turns):
        thinking, visible, inf_s, meta = _sample_once(
            sampler, renderer, stop_seqs, env.messages,
            max_tokens=max_tokens, temperature=temperature, effort=effort, max_ctx=max_ctx,
        )
        inf_total += inf_s
        if meta.get("context_exhausted"):
            break

        native_calls = meta.get("native_tool_calls") or []
        visible_for_env = visible
        if native_calls:
            has_xml_call = False
            try:
                has_xml_call = parse_tool_call(visible) is not None
            except Exception:
                has_xml_call = False
            if not has_xml_call:
                coerced = _coerce_native_formal_tool_call(native_calls, expected_tool_name=env.tool_name)
                if coerced is not None:
                    visible_for_env = coerced

        if (
            turn_idx < max_turns - 1
            and not native_calls
            and not str(visible_for_env or "").strip()
        ):
            # Mid-thinking truncation or empty visible output before final turn:
            # prompt recovery instead of terminating FormalLoopEnv on Turn 1.
            env.turn += 1
            env.messages.append({"role": "assistant", "content": ""})
            trunc_note = (
                " because it hit the per-turn token limit during thinking."
                if meta.get("truncated")
                else "."
            )
            env.messages.append({
                "role": "user",
                "content": (
                    f"Your previous turn produced no visible {env.fence} code or tool call{trunc_note} "
                    f"Keep reasoning brief ({max_turns - env.turn} turns remaining) and emit either a "
                    f"`{env.tool_name}` `<tool_call>` or your complete fenced ```{env.fence} ... ``` proof directly."
                ),
            })
            continue

        step_res = env.step(visible_for_env, thinking=thinking)
        if turn_idx == 0 and step_res.passed:
            first_try_passed = True
        final_res = step_res
        if step_res.done:
            break

    wall_s = time.monotonic() - t_wall0
    passed = bool(final_res and final_res.passed)
    metrics = (final_res.metrics if final_res else {}) or {}
    return {
        "id": row["id"],
        "theorem_name": row["theorem_name"],
        "category": row.get("category", "other"),
        "mode": "formal_loop",
        "passed": passed,
        "pass_at_1": first_try_passed,
        "pass_at_k": passed,
        "turns": env.turn,
        "search_rpc_count": int(metrics.get("search_rpc_count", max(0, env.kernel_rpc_count - (1 if not (final_res and final_res.is_tool_call) else 0)))),
        "kernel_rpc_count": int(env.kernel_rpc_count),
        "inference_seconds": round(inf_total, 4),
        "kernel_seconds": round(env.kernel_seconds, 4),
        "wall_seconds": round(wall_s, 4),
        "reward": float(final_res.reward if final_res else 0.0),
        "reason": metrics.get("reason"),
    }


def _eval_blind_pass_k(
    row: dict[str, Any],
    *,
    sampler: Any,
    renderer: Any,
    stop_seqs: list[Any],
    k: int,
    max_tokens: int,
    temperature: float,
    effort: float,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    t_wall0 = time.monotonic()
    msgs = list(row["messages"])
    inf_total = 0.0
    kern_total = 0.0
    rpcs = 0
    passed = False
    pass_at_1 = False
    last_reason = None

    for attempt in range(1, max(1, k) + 1):
        _, visible, inf_s, _meta = _sample_once(
            sampler, renderer, stop_seqs, msgs,
            max_tokens=max_tokens, temperature=temperature, effort=effort, max_ctx=max_ctx,
        )
        inf_total += inf_s
        t_k0 = time.monotonic()
        ver = w22c.verify_formal_repair_prediction(row, visible, use_olean_cache=True)
        kern_total += time.monotonic() - t_k0
        rpcs += 1
        last_reason = ver.get("reason")
        if ver.get("passed"):
            passed = True
            if attempt == 1:
                pass_at_1 = True
            break

    wall_s = time.monotonic() - t_wall0
    return {
        "id": row["id"],
        "theorem_name": row["theorem_name"],
        "category": row.get("category", "other"),
        "mode": "blind_pass_k",
        "k": k,
        "passed": passed,
        "pass_at_1": pass_at_1,
        "pass_at_k": passed,
        "attempts": rpcs,
        "search_rpc_count": max(0, rpcs - 1),
        "kernel_rpc_count": rpcs,
        "inference_seconds": round(inf_total, 4),
        "kernel_seconds": round(kern_total, 4),
        "wall_seconds": round(wall_s, 4),
        "reason": last_reason,
    }


def summarize_mode_results(
    mode: str,
    results: list[dict[str, Any]],
    *,
    k: int = 4,
    baseline_mean_wall_qed: float | None = None,
) -> dict[str, Any]:
    n = len(results)
    solved = [r for r in results if r["passed"]]
    p1 = sum(1 for r in results if r.get("pass_at_1"))
    pk = len(solved)

    solved_wall = [float(r["wall_seconds"]) for r in solved]
    solved_inf = [float(r["inference_seconds"]) for r in solved]
    solved_kern = [float(r["kernel_seconds"]) for r in solved]
    solved_rpcs = [int(r["kernel_rpc_count"]) for r in solved]
    solved_srpcs = [int(r["search_rpc_count"]) for r in solved]
    all_wall = [float(r["wall_seconds"]) for r in results]

    mean_wall_qed = round(statistics.mean(solved_wall), 4) if solved_wall else None
    median_wall_qed = round(statistics.median(solved_wall), 4) if solved_wall else None
    speedup = None
    if baseline_mean_wall_qed and mean_wall_qed and mean_wall_qed > 0:
        speedup = round(baseline_mean_wall_qed / mean_wall_qed, 3)

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({str(r.get("category", "other")) for r in results}):
        sub = [r for r in results if str(r.get("category", "other")) == cat]
        sp = sum(1 for r in sub if r["passed"])
        by_cat[cat] = {"passed": sp, "total": len(sub), "pass_rate": round(sp / max(1, len(sub)), 4)}

    return {
        "mode": mode,
        "k": k if mode == "blind_pass_k" else 1,
        "total": n,
        "solved": pk,
        "pass@1": round(p1 / max(1, n), 4),
        "pass@k": round(pk / max(1, n), 4),
        "mean_wall_seconds_to_qed": mean_wall_qed,
        "median_wall_seconds_to_qed": median_wall_qed,
        "mean_inference_seconds_to_qed": round(statistics.mean(solved_inf), 4) if solved_inf else None,
        "mean_kernel_seconds_to_qed": round(statistics.mean(solved_kern), 4) if solved_kern else None,
        "mean_kernel_rpcs_per_solved_proof": round(statistics.mean(solved_rpcs), 3) if solved_rpcs else None,
        "mean_search_rpcs_per_solved_proof": round(statistics.mean(solved_srpcs), 3) if solved_srpcs else None,
        "mean_wall_seconds_all": round(statistics.mean(all_wall), 4) if all_wall else None,
        "wall_clock_speedup_ratio": speedup,
        "by_category": by_cat,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# miniF2F-Lean4 Time-to-Proof Benchmark Report (`{summary.get('label', 'eval')}`)",
        "",
        f"- **Model**: `{summary.get('model')}`",
        f"- **Checkpoint**: `{summary.get('checkpoint') or 'BASE'}`",
        f"- **Lean Version**: `{summary.get('lean_version')}`",
        f"- **Held-Out Theorems (`miniF2F-test`)**: `{summary.get('total_theorems')}`",
        "",
        "| Mode | Solved | pass@1 | pass@k | Mean Wall s/QED | Median Wall s/QED | Mean Inf s | Mean Kernel s | Mean Kernel RPCs/QED | Speedup vs Baseline |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, ms in (summary.get("modes") or {}).items():
        lines.append(
            f"| `{m_name}` | {ms['solved']}/{ms['total']} | {ms['pass@1']:.3f} | {ms['pass@k']:.3f} "
            f"| {ms['mean_wall_seconds_to_qed'] if ms['mean_wall_seconds_to_qed'] is not None else '-'} "
            f"| {ms['median_wall_seconds_to_qed'] if ms['median_wall_seconds_to_qed'] is not None else '-'} "
            f"| {ms['mean_inference_seconds_to_qed'] if ms['mean_inference_seconds_to_qed'] is not None else '-'} "
            f"| {ms['mean_kernel_seconds_to_qed'] if ms['mean_kernel_seconds_to_qed'] is not None else '-'} "
            f"| {ms['mean_kernel_rpcs_per_solved_proof'] if ms['mean_kernel_rpcs_per_solved_proof'] is not None else '-'} "
            f"| {str(ms['wall_clock_speedup_ratio']) + 'x' if ms['wall_clock_speedup_ratio'] is not None else '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-path", type=Path, default=DEFAULT_BENCH_PATH)
    ap.add_argument("--mode", choices=("direct_1shot", "formal_loop", "blind_pass_k", "all"), default="direct_1shot")
    ap.add_argument("--k", type=int, default=4, help="Number of blind whole-proof samples for --mode blind_pass_k")
    ap.add_argument("--max-turns", type=int, default=4, help="Max turns for --mode formal_loop")
    ap.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--base", action="store_true", help="Evaluate base model (ignores --checkpoint)")
    ap.add_argument("--checkpoint", type=str, default=None, help="Tinker sampler checkpoint URI")
    ap.add_argument("--temperature", type=float, default=None, help="Override sampling temperature (default 0.0; 0.6 for blind_pass_k)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--label", type=str, default="minif2f-lean4-time-to-proof")
    ap.add_argument("--baseline-summary", type=Path, default=None, help="Optional baseline summary.json for speedup ratio")
    ap.add_argument("--resume", action="store_true", help="Reuse completed (mode, id) rows from output-dir/results.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = load_bench_rows(args.bench_path, limit=args.limit)
    if args.dry_run:
        report = dry_run_verify_bench(rows)
        print(json.dumps(report, indent=2))
        return 0

    if not args.base and not args.checkpoint:
        ap.error("Specify either --base or --checkpoint <uri> (or --dry-run)")

    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    lean_ver = l4t.get_lean_version()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer(args.model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(args.model), tok)
    stop_seqs = list(renderer.get_stop_sequences())

    client = tinker.ServiceClient()
    ckpt = None if args.base else args.checkpoint
    sampler = (
        client.create_sampling_client(model_path=ckpt)
        if ckpt
        else client.create_sampling_client(base_model=args.model)
    )

    baseline_wall: float | None = None
    if args.baseline_summary and args.baseline_summary.is_file():
        bobj = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
        for ms in (bobj.get("modes") or {}).values():
            if ms.get("mean_wall_seconds_to_qed"):
                baseline_wall = float(ms["mean_wall_seconds_to_qed"])
                break

    modes_to_run = ["direct_1shot", "formal_loop", "blind_pass_k"] if args.mode == "all" else [args.mode]
    results_path = args.output_dir / "results.jsonl"
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and results_path.is_file():
        for ln in results_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if obj.get("mode") and obj.get("id") and not obj.get("error"):
                    cached[(str(obj["mode"]), str(obj["id"]))] = obj
            except Exception:
                continue
        if cached:
            print(f"[minif2f] resumed {len(cached)} completed rows from {results_path}", flush=True)

    all_results: list[dict[str, Any]] = []
    mode_summaries: dict[str, dict[str, Any]] = {}
    t_total0 = time.monotonic()

    for m in modes_to_run:
        temp = args.temperature if args.temperature is not None else (0.6 if m == "blind_pass_k" else 0.0)
        mode_res: list[dict[str, Any]] = []
        todo_rows: list[dict[str, Any]] = []
        for r in rows:
            key = (m, str(r["id"]))
            if key in cached:
                mode_res.append(cached[key])
            else:
                todo_rows.append(r)

        def _run_one(row_item: dict[str, Any]) -> dict[str, Any]:
            try:
                if m == "direct_1shot":
                    return _eval_direct_1shot(
                        row_item,
                        sampler=sampler, renderer=renderer, stop_seqs=stop_seqs,
                        max_tokens=args.max_tokens, temperature=temp, effort=args.effort,
                        max_ctx=args.max_ctx,
                    )
                if m == "formal_loop":
                    return _eval_formal_loop(
                        row_item,
                        sampler=sampler, renderer=renderer, stop_seqs=stop_seqs,
                        max_turns=args.max_turns, max_tokens=args.max_tokens,
                        temperature=temp, effort=args.effort, max_ctx=args.max_ctx,
                    )
                return _eval_blind_pass_k(
                    row_item,
                    sampler=sampler, renderer=renderer, stop_seqs=stop_seqs,
                    k=args.k, max_tokens=args.max_tokens, temperature=temp, effort=args.effort,
                    max_ctx=args.max_ctx,
                )
            except Exception as exc:
                return {
                    "id": row_item["id"],
                    "theorem_name": row_item.get("theorem_name", ""),
                    "category": row_item.get("category", "other"),
                    "mode": m,
                    "passed": False,
                    "pass_at_1": False,
                    "pass_at_k": False,
                    "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                    "wall_seconds": 0.0,
                    "inference_seconds": 0.0,
                    "kernel_seconds": 0.0,
                    "kernel_rpc_count": 0,
                    "search_rpc_count": 0,
                    "samples_used": 0,
                }

        if todo_rows:
            with results_path.open("a", encoding="utf-8") as fout:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                    futs = [ex.submit(_run_one, r) for r in todo_rows]
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        mode_res.append(rec)
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        if len(mode_res) % 10 == 0 or len(mode_res) == len(rows):
                            sol = sum(1 for x in mode_res if x.get("passed"))
                            print(
                                f"[minif2f] {args.label} mode={m} {len(mode_res)}/{len(rows)} "
                                f"solved={sol} elapsed={time.monotonic() - t_total0:.1f}s",
                                flush=True,
                            )

        mode_res.sort(key=lambda x: x["id"])
        all_results.extend(mode_res)
        mode_summaries[m] = summarize_mode_results(m, mode_res, k=args.k, baseline_mean_wall_qed=baseline_wall)

    # Recompute speedup ratios against blind_pass_k if no external baseline was supplied
    ref_wall = baseline_wall
    if ref_wall is None and "blind_pass_k" in mode_summaries:
        ref_wall = mode_summaries["blind_pass_k"].get("mean_wall_seconds_to_qed")
    if ref_wall is not None:
        for m in modes_to_run:
            m_rows = [r for r in all_results if r.get("mode") == m]
            mode_summaries[m] = summarize_mode_results(m, m_rows, k=args.k, baseline_mean_wall_qed=ref_wall)

    results_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_results) + "\n",
        encoding="utf-8",
    )
    summary: dict[str, Any] = {
        "benchmark": "minif2f-lean4-time-to-proof-bench",
        "label": args.label,
        "model": args.model,
        "checkpoint": ckpt,
        "lean_version": lean_ver,
        "total_theorems": len(rows),
        "elapsed_seconds": round(time.monotonic() - t_total0, 2),
        "modes": mode_summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "report.md").write_text(render_markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
