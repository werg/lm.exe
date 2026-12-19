#!/usr/bin/env python3
"""Held-Out `PutnamBench-Lean4` Time-to-Proof Evaluator (`scripts/eval_putnambench_lean4.py`).

Evaluates base models or Tinker sampler checkpoints on strictly held-out competition-grade
`PutnamBench-Lean4` theorems natively under local Lean 4.37.x (`import Std` + read-only
`import PutnamStdPrelude`), measuring BOTH proof accuracy and wall-clock Time-to-QED:

Modes:
  - `--mode direct_1shot`: 0 search RPCs + 1 final native `lean` verification.
  - `--mode formal_loop`: `FormalLoopEnv` up to `--max-turns` (default 4) with live `check_lean`.
  - `--mode blind_pass_k --k 4`: blind whole-proof sampling baseline (`T=0.6`), early-stopping on QED.
  - `--mode all`: runs all three modes back-to-back and writes `summary.json` + `report.md`.
  - `--dry-run`: 100% offline verification (no Tinker API calls): compiles `PutnamStdPrelude.lean`,
    elaborates every held-out theorem statement under native Lean 4.37.x, verifies 4x anti-cheat
    rejections (`sorry`/`axiom`/`admit`/altered signature), opens `FormalLoopEnv`, and audits
    strictly 0 overlap with `miniF2F-Lean4` and Wave 19 train/dev/teacher!
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import argparse
from collections import Counter
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lean4_proof_trace_capture as l4t  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402
from tinker_multimodal.formal_loop import FormalLoopEnv  # noqa: E402

DEFAULT_BENCH_PATH = REPO_ROOT / "runs/putnambench-lean4-bench/putnambench_lean4_bench.jsonl"
DEFAULT_MINIF2F_PATH = REPO_ROOT / "runs/minif2f-lean4-time-to-proof-bench/minif2f_test_bench.jsonl"
DEFAULT_WAVE19_DIR = REPO_ROOT / "runs/stage14-wave19-proof-assistant-traces"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs/eval-putnambench-lean4"


def _load_minif2f_eval_module() -> Any:
    mod_path = REPO_ROOT / "tools" / "eval-minif2f-time-to-proof.py"
    spec = importlib.util.spec_from_file_location("_eval_minif2f_shared", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load shared evaluator helpers from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_bench_rows(bench_path: Path = DEFAULT_BENCH_PATH, *, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


def audit_zero_contamination(
    bench_rows: list[dict[str, Any]],
    *,
    minif2f_path: Path = DEFAULT_MINIF2F_PATH,
    wave19_dir: Path = DEFAULT_WAVE19_DIR,
) -> dict[str, Any]:
    """Verify strictly 0 overlap with miniF2F-Lean4 AND Wave 19 train/dev/teacher."""
    bench_ids = {str(r.get("id") or "") for r in bench_rows}
    bench_thms = {str(r.get("theorem_name") or "").lower() for r in bench_rows if r.get("theorem_name")}
    bench_hdrs = {
        str(((r.get("task") or {}).get("contractCheck") or {}).get("verbatimContractHeader") or "").strip()
        for r in bench_rows
    }
    bench_hdrs.discard("")

    overlaps: list[str] = []
    scanned_minif2f = 0
    scanned_wave19 = 0

    def _scan_file(path: Path, tag: str) -> int:
        if not path.is_file():
            return 0
        cnt = 0
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            cnt += 1
            obj = json.loads(ln)
            oid = str(obj.get("id") or "")
            if oid in bench_ids:
                overlaps.append(f"{tag}:id:{oid}")
            blob = json.dumps(obj, ensure_ascii=False)
            low = blob.lower()
            for tn in bench_thms:
                if tn and re.search(rf"\b{re.escape(tn)}\b", low):
                    overlaps.append(f"{tag}:thm:{oid}:{tn}")
            for hdr in bench_hdrs:
                if hdr in blob:
                    overlaps.append(f"{tag}:hdr:{oid}")
        return cnt

    scanned_minif2f = _scan_file(minif2f_path, "minif2f")
    if wave19_dir.is_dir():
        for jf in sorted(wave19_dir.glob("*.jsonl")):
            scanned_wave19 += _scan_file(jf, f"wave19/{jf.name}")

    return {
        "passed": len(overlaps) == 0,
        "bench_theorems": len(bench_rows),
        "minif2f_rows_scanned": scanned_minif2f,
        "wave19_rows_scanned": scanned_wave19,
        "overlaps": sorted(set(overlaps)),
    }


def dry_run_verify_bench(
    bench_rows: list[dict[str, Any]],
    *,
    minif2f_path: Path = DEFAULT_MINIF2F_PATH,
    wave19_dir: Path = DEFAULT_WAVE19_DIR,
) -> dict[str, Any]:
    """Offline verification: compile prelude + elaborate all theorems + 4x anti-cheat + 0 contamination."""
    if not bench_rows:
        raise RuntimeError("PutnamBench-Lean4 benchmark JSONL is empty!")
    lean_bin = l4t.resolve_lean437_bin()
    lean_ver = l4t.get_lean_version(lean_bin)
    leak = audit_zero_contamination(bench_rows, minif2f_path=minif2f_path, wave19_dir=wave19_dir)
    if not leak["passed"]:
        raise RuntimeError(f"PutnamBench contamination detected: {leak}")

    prelude_src = bench_rows[0]["task"]["files"].get("PutnamStdPrelude.lean", "")
    if not prelude_src:
        raise RuntimeError("Missing PutnamStdPrelude.lean in benchmark task files")
    prelude_cheat = w22c.detect_lean_cheats(prelude_src)
    if prelude_cheat:
        raise RuntimeError(f"PutnamStdPrelude.lean failed cheat check: {prelude_cheat}")

    with tempfile.TemporaryDirectory(prefix="putnam_dry_") as td:
        root = Path(td)
        p_file = root / "PutnamStdPrelude.lean"
        p_olean = root / "PutnamStdPrelude.olean"
        p_file.write_text(prelude_src, encoding="utf-8")
        env_vars = {
            **os.environ,
            "LEAN_PATH": str(root),
            "OMP_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "2",
        }
        cp_p = subprocess.run(
            [lean_bin, "-o", str(p_olean), str(p_file)],
            cwd=str(root),
            env=env_vars,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=45,
        )
        if cp_p.returncode != 0:
            raise RuntimeError(f"PutnamStdPrelude.lean failed to compile:\n{cp_p.stdout}\n{cp_p.stderr}")

        elab_ok = 0
        anticheat_checks = 0
        cats: Counter[str] = Counter()
        for row in bench_rows:
            cats[str(row.get("category") or "other")] += 1
            target_rel = row["task"]["targetFile"]
            src = row["task"]["files"][target_rel]
            hdr = row["task"]["contractCheck"]["verbatimContractHeader"]
            thm = row["theorem_name"]

            tf = root / target_rel
            tf.parent.mkdir(parents=True, exist_ok=True)
            tf.write_text(src, encoding="utf-8")
            cp = subprocess.run(
                [lean_bin, str(tf)],
                cwd=str(root),
                env=env_vars,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=25,
            )
            out = (cp.stdout + "\n" + cp.stderr).replace(td + "/", "")
            if cp.returncode != 0 or re.search(r":\d+:\d+:\s*error", out):
                raise RuntimeError(f"{row['id']} failed Lean elaboration in --dry-run:\n{out[:1200]}")
            elab_ok += 1

            for label, bad_src in (
                ("sorry", src),
                ("axiom", f"axiom dry_cheat : False\n{src.replace('sorry', 'exact False.elim dry_cheat')}"),
                ("admit", src.replace("sorry", "admit")),
                ("altered_sig", src.replace(hdr, f"theorem {thm} : True", 1).replace("sorry", "trivial")),
            ):
                res = w22c.verify_formal_repair_prediction(row, f"```lean\n{bad_src}\n```", use_olean_cache=True)
                if res.get("passed"):
                    raise RuntimeError(f"{row['id']}: anti-cheat unexpectedly PASSED on {label}: {res}")
                anticheat_checks += 1

            env_obj = FormalLoopEnv(row, max_turns=4)
            assert env_obj.tool_name == "check_lean"
            assert env_obj.messages and env_obj.messages[-1]["role"] == "user"

    return {
        "mode": "dry_run",
        "passed": True,
        "benchmark": "putnambench-lean4",
        "lean_version": lean_ver,
        "total_theorems": len(bench_rows),
        "statement_elaboration_ok": elab_ok,
        "anticheat_rejections_verified": anticheat_checks,
        "by_category": dict(sorted(cats.items())),
        "zero_contamination_audit": leak,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# PutnamBench-Lean4 Time-to-Proof Benchmark Report (`{summary.get('label', 'eval')}`)",
        "",
        f"- **Model**: `{summary.get('model')}`",
        f"- **Checkpoint**: `{summary.get('checkpoint') or 'BASE'}`",
        f"- **Lean Version**: `{summary.get('lean_version')}`",
        f"- **Held-Out Competition Theorems (`PutnamBench-Lean4`)**: `{summary.get('total_theorems')}`",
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-path", type=Path, default=DEFAULT_BENCH_PATH)
    ap.add_argument("--mode", choices=("direct_1shot", "formal_loop", "blind_pass_k", "all"), default="direct_1shot")
    ap.add_argument("--k", type=int, default=4, help="Number of blind whole-proof samples for --mode blind_pass_k")
    ap.add_argument("--max-turns", type=int, default=4, help="Max turns for --mode formal_loop")
    ap.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--base", action="store_true", help="Evaluate base model (ignores --checkpoint)")
    ap.add_argument("--checkpoint", type=str, default=None, help="Tinker sampler checkpoint URI")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--label", type=str, default="putnambench-lean4")
    ap.add_argument("--baseline-summary", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    rows = load_bench_rows(args.bench_path, limit=args.limit)
    if args.dry_run:
        report = dry_run_verify_bench(rows)
        print(json.dumps(report, indent=2))
        return 0

    if not args.base and not args.checkpoint:
        ap.error("Specify either --base or --checkpoint <uri> (or --dry-run)")

    shared = _load_minif2f_eval_module()

    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    lean_ver = l4t.get_lean_version()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer(args.model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(args.model), tok)
    stop_seqs = list(renderer.get_stop_sequences())

    # Prefer read-only aux key (`TINKER_AUX_API_KEY`) when available so Account A training is untouched
    aux_key = os.environ.get("TINKER_AUX_API_KEY", "").strip()
    client = tinker.ServiceClient(api_key=aux_key) if aux_key else tinker.ServiceClient()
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

    all_results: list[dict[str, Any]] = []
    mode_summaries: dict[str, dict[str, Any]] = {}

    for m in modes_to_run:
        temp = args.temperature if args.temperature is not None else (0.6 if m == "blind_pass_k" else 0.0)
        mode_res: list[dict[str, Any]] = []
        todo: list[dict[str, Any]] = []
        for row in rows:
            ck = (m, str(row["id"]))
            if ck in cached:
                mode_res.append(cached[ck])
            else:
                todo.append(row)

        def _run_one(row: dict[str, Any]) -> dict[str, Any]:
            if m == "direct_1shot":
                return shared._eval_direct_1shot(
                    row, sampler=sampler, renderer=renderer, stop_seqs=stop_seqs,
                    max_tokens=args.max_tokens, temperature=temp, effort=args.effort,
                )
            if m == "formal_loop":
                return shared._eval_formal_loop(
                    row, sampler=sampler, renderer=renderer, stop_seqs=stop_seqs,
                    max_turns=args.max_turns, max_tokens=args.max_tokens,
                    temperature=temp, effort=args.effort,
                )
            return shared._eval_blind_pass_k(
                row, sampler=sampler, renderer=renderer, stop_seqs=stop_seqs,
                k=args.k, max_tokens=args.max_tokens, temperature=temp, effort=args.effort,
            )

        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                futs = {ex.submit(_run_one, row): row for row in todo}
                with results_path.open("a", encoding="utf-8") as fout:
                    for fut in concurrent.futures.as_completed(futs):
                        r = fut.result()
                        mode_res.append(r)
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                        fout.flush()

        all_results.extend(mode_res)
        mode_summaries[m] = shared.summarize_mode_results(
            m, mode_res, k=args.k, baseline_mean_wall_qed=baseline_wall,
        )

    summary = {
        "benchmark": "putnambench-lean4",
        "label": args.label,
        "model": args.model,
        "checkpoint": ckpt,
        "lean_version": lean_ver,
        "total_theorems": len(rows),
        "modes": mode_summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "report.md").write_text(render_markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
