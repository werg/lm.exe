#!/usr/bin/env python3
"""Held-Out `PromptableSoftwareBench` Evaluator (12 Disjoint Real-OSS Packages x 3 Linked Views = 36 Tasks).

Evaluates any checkpoint (or `--dry-run` offline integrity/leakage/GOLD-NEG check) across:
  - View `17A`: Codebase -> concise `lm.pseudo/free` distillation (`FreePseudoSpecEnv`)
  - View `17C`: Full-codebase `lm.pseudo/free` execution (8 single-turn + 4 stateful FS/SQLite/HTTP bridge)
  - View `17D`: End-to-End Promptable Software (`description_to_pseudo_to_exec`: standalone description -> `lm.pseudo/free` -> Futamura neural execution)

Supports optional `--downstream-executor-checkpoint` and `--downstream-anchor-checkpoint` for live
dual-arm Futamura neural execution of student-synthesized `dst://spec.pseudo` artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_multilang.reactive import ReactiveSession, verified_messages  # noqa: E402
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FreePseudoSpecEnv,
    audit_description_to_pseudo_row,
)
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402

DEFAULT_BENCH_PATH = REPO_ROOT / "runs/promptable-software-bench/promptable_software_bench.jsonl"
DEFAULT_TRAIN_DIR = REPO_ROOT / "runs/stage12-wave17-promptable-software"


def load_bench_rows(
    bench_path: Path = DEFAULT_BENCH_PATH,
    *,
    views: set[str] | None = None,
) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if views:
        rows = [r for r in rows if str(r.get("view") or "") in views]
    return rows


def audit_bench_disjointness(
    bench_rows: list[dict[str, Any]],
    train_dir: Path = DEFAULT_TRAIN_DIR,
) -> dict[str, Any]:
    train_pkgs: set[str] = set()
    train_repos: set[str] = set()
    train_ids: set[str] = set()
    if train_dir.is_dir():
        for jf in sorted(train_dir.glob("*.jsonl")):
            for ln in jf.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("package_id"):
                    train_pkgs.add(str(r["package_id"]))
                if r.get("repo_url"):
                    train_repos.add(str(r["repo_url"]).lower().rstrip("/"))
                if r.get("id"):
                    train_ids.add(str(r["id"]))

    bench_pkgs = {str(r.get("package_id") or "") for r in bench_rows}
    bench_repos = {str(r.get("repo_url") or "").lower().rstrip("/") for r in bench_rows}
    bench_ids = {str(r.get("id") or "") for r in bench_rows}

    pkg_ov = sorted(train_pkgs & bench_pkgs)
    repo_ov = sorted(train_repos & bench_repos)
    id_ov = sorted(train_ids & bench_ids)
    return {
        "passed": not (pkg_ov or repo_ov or id_ov),
        "bench_packages": len(bench_pkgs),
        "bench_tasks": len(bench_rows),
        "train_package_overlap": len(pkg_ov),
        "train_repo_overlap": len(repo_ov),
        "train_id_overlap": len(id_ov),
    }


def dry_run_verify_bench(
    bench_rows: list[dict[str, Any]],
    *,
    max_turns: int = 8,
    strict_bridge_gold: bool = False,
) -> dict[str, Any]:
    """Verify every held-out task opens cleanly, enforces zero source leakage on 17D, and routes to the right env."""
    disjoint = audit_bench_disjointness(bench_rows)
    if not disjoint["passed"]:
        raise RuntimeError(f"Train/Bench leakage detected: {disjoint}")

    by_view: Counter[str] = Counter()
    bridge_gold_passed = 0
    bridge_gold_failed: list[dict[str, str]] = []
    for r in bench_rows:
        view = str(r.get("view") or "")
        by_view[view] += 1
        if view in ("17A", "17D"):
            if view == "17D":
                leak = audit_description_to_pseudo_row(r)
                if not leak["passed"]:
                    raise RuntimeError(f"{r['id']}: 17D source leakage detected: {leak}")
            assert classify_interactive_env(r) == "large_repo_loop"
            with tempfile.TemporaryDirectory(prefix="psb_dry_") as td:
                env = create_interactive_env(r, artifact_dir=Path(td), max_turns=max_turns, obs_role="tool")
                assert isinstance(env, FreePseudoSpecEnv)
                with env:
                    obs = env.reset()
                    assert obs
        elif view == "17C_bridge":
            sess = ReactiveSession(r["task"])
            try:
                assert sess.messages
            finally:
                sess.close()
            entry = sorted((r["task"].get("files") or {}).keys())[0] if r["task"].get("files") else "spec.pseudo"
            try:
                verified_messages(r["task"], entry)
                bridge_gold_passed += 1
            except Exception as exc:
                bridge_gold_failed.append({"id": str(r.get("id") or ""), "error": str(exc)})
                if strict_bridge_gold:
                    raise RuntimeError(f"{r['id']}: 17C_bridge gold replay failed: {exc}") from exc
        elif view == "17C_single":
            gold = str(r["messages"][-1]["content"])
            assert dispatch_unified_verifier(r, gold).get("passed") is True
            assert dispatch_unified_verifier(r, '{"results":[{"__wrong__":true}]}').get("passed") is False
        else:
            raise RuntimeError(f"Unknown PromptableSoftwareBench view: {view}")

    return {
        "mode": "dry_run",
        "passed": True,
        "disjointness": disjoint,
        "by_view": dict(sorted(by_view.items())),
        "bridge_gold_replay": {
            "passed": bridge_gold_passed,
            "total": bridge_gold_passed + len(bridge_gold_failed),
            "failed": bridge_gold_failed,
        },
        "total_tasks": len(bench_rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on held-out PromptableSoftwareBench.")
    ap.add_argument("--bench-path", type=Path, default=DEFAULT_BENCH_PATH)
    ap.add_argument("--views", type=str, default="17A,17C_single,17C_bridge,17D")
    ap.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--downstream-executor-checkpoint", type=str, default=None)
    ap.add_argument(
        "--downstream-anchor-checkpoint",
        type=str,
        default="tinker://ee80cf83-9083-59be-81c8-07ff4185ca6e:train:0/sampler_weights/stage17-final-000024",
    )
    ap.add_argument("--offline-only", action="store_true", help="Skip dual-arm neural Apply and use offline contract verification only")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs/eval-promptable-software-bench")
    ap.add_argument("--label", type=str, default="promptable-software-bench")
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--downstream-effort", type=float, default=0.25)
    ap.add_argument("--downstream-max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="Resume from existing results.jsonl, skipping completed eval_ids without error")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    wanted_views = {v.strip() for v in args.views.split(",") if v.strip()}
    rows = load_bench_rows(args.bench_path, views=wanted_views)
    if args.dry_run:
        report = dry_run_verify_bench(rows, max_turns=args.max_turns)
        print(json.dumps(report, indent=2))
        return 0

    # Live evaluation delegates cleanly to eval-stage5-operators primitives (no Tinker calls on --dry-run)
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_stage5_operators", REPO_ROOT / "tools/eval-stage5-operators.py")
    assert spec and spec.loader
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    import tinker
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer(args.model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(args.model), tok)
    stop_seqs = list(renderer.get_stop_sequences())
    client = tinker.ServiceClient()
    sampler = (
        client.create_sampling_client(model_path=args.checkpoint)
        if args.checkpoint
        else client.create_sampling_client(base_model=args.model)
    )
    neural_executor = None
    neural_anchor = None
    if not args.offline_only:
        exec_ckpt = args.downstream_executor_checkpoint or args.checkpoint
        if exec_ckpt:
            ec = client.create_sampling_client(model_path=exec_ckpt)
            exec_id = exec_ckpt
        else:
            ec = sampler
            exec_id = f"base::{args.model}"
        neural_executor = ev._make_downstream_sampler_fn(
            exec_id,
            ec,
            renderer,
            stop_seqs,
            max_tokens=args.downstream_max_tokens,
            max_ctx=args.max_ctx,
            effort=args.downstream_effort,
        )
        anchor_ckpt = args.downstream_anchor_checkpoint
        if anchor_ckpt and anchor_ckpt != exec_id:
            ac = client.create_sampling_client(model_path=anchor_ckpt)
            neural_anchor = ev._make_downstream_sampler_fn(
                anchor_ckpt,
                ac,
                renderer,
                stop_seqs,
                max_tokens=args.downstream_max_tokens,
                max_ctx=args.max_ctx,
                effort=args.downstream_effort,
            )
        else:
            ac = client.create_sampling_client(base_model=args.model)
            neural_anchor = ev._make_downstream_sampler_fn(
                f"anchor_base::{args.model}",
                ac,
                renderer,
                stop_seqs,
                max_tokens=args.downstream_max_tokens,
                max_ctx=args.max_ctx,
                effort=args.downstream_effort,
            )

    tasks: list[dict[str, Any]] = []
    for r in rows:
        t = dict(r)
        v = str(r.get("view") or "")
        t["_operator"] = f"psb_{v}"
        t["_mode"] = "bridge" if v == "17C_bridge" else ("interactive" if v in ("17A", "17D") else "single")
        t["_eval_id"] = f"{v}::{r['id']}"
        t["_source_file"] = str(args.bench_path)
        tasks.append(t)

    results_path = args.output_dir / "results.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if args.resume and results_path.is_file():
        for ln in results_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            eid = rec.get("eval_id")
            if eid and not rec.get("error") and not str(rec.get("reason") or "").startswith("eval_error:"):
                cached[str(eid)] = rec
        if cached:
            print(f"[psb] resumed {len(cached)}/{len(tasks)} completed tasks from {results_path}", flush=True)
    elif results_path.is_file() and not args.resume:
        results_path.unlink()

    todo_tasks = [t for t in tasks if t["_eval_id"] not in cached]
    t0 = time.monotonic()
    results_by_id: dict[str, dict[str, Any]] = dict(cached)
    if todo_tasks:
        with results_path.open("a", encoding="utf-8") as stream_fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                futs = [
                    ex.submit(
                        ev._eval_one_task,
                        t,
                        sampler=sampler,
                        renderer=renderer,
                        stop_seqs=stop_seqs,
                        max_tokens=args.max_tokens,
                        max_turns=args.max_turns,
                        max_ctx=args.max_ctx,
                        effort=args.effort,
                        temperature=args.temperature,
                        enhance_prompts=True,
                        artifact_root=args.output_dir,
                        neural_executor=neural_executor,
                        neural_anchor=neural_anchor,
                    )
                    for t in todo_tasks
                ]
                for f in concurrent.futures.as_completed(futs):
                    rec = f.result()
                    results_by_id[str(rec["eval_id"])] = rec
                    stream_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stream_fh.flush()

    results = sorted(results_by_id.values(), key=lambda x: x["eval_id"])
    with results_path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_view: dict[str, dict[str, Any]] = {}
    for v in sorted({t["_operator"] for t in tasks}):
        sub = [r for r in results if r["operator"] == v]
        p = sum(1 for r in sub if r["passed"])
        by_view[v] = {"passed": p, "total": len(sub), "pass_rate": round(p / max(1, len(sub)), 4)}
    tot_p = sum(1 for r in results if r["passed"])
    summary = {
        "benchmark": "PromptableSoftwareBench",
        "label": args.label,
        "checkpoint": args.checkpoint,
        "downstream_executor_checkpoint": args.downstream_executor_checkpoint,
        "downstream_anchor_checkpoint": args.downstream_anchor_checkpoint,
        "passed": tot_p,
        "total": len(results),
        "pass_rate": round(tot_p / max(1, len(results)), 4),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "by_view": by_view,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
