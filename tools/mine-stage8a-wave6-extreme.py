#!/usr/bin/env python3
"""Stage 8A Wave 6 — Extreme Scale, Multi-Threaded/SIMD Numerical & Deep Systems/Reactive Stretch.

Mines, live-verifies, audits, and emits strictly 32 brand-new real-OSS tasks (24 train / 8 dev)
across 32 unique permissive pinned-SHA OSS repos (ZERO overlap with ALL existing pools in `runs/`)
under `runs/stage8a-wave6-extreme-stretch/`:
  - Track 1 (10 tasks: 7 train / 3 dev, NumericalOptLoopEnv):
      Extreme Multi-File (5-8 upstream files) Multi-Threaded/SIMD C++/Rust/Go & Coupled Multi-Physics
      with unhinted prompts, >= 5.0x paired speedup, <= 1e-12 accuracy, peak RSS SLA, & rendered PNGs
  - Track 2 (8 tasks: 6 train / 2 dev):
      * 2A (4 tasks: 3 train / 1 dev, TransformRepoEnv): Multi-Module `lm.pseudo/1` Futamura F2/F3
        Specializers with `pseudo_apply` residual execution across Go, Rust, Python, C++
      * 2B (4 tasks: 3 train / 1 dev, NoCrutchTransformEnv): Stripped `-O3 -flto` Multi-Binary Chains
        (2 real compiled OSS C++/Rust binaries under `src://bin/`, `strip --strip-all`, zero symbols)
  - Track 3 (8 tasks: 6 train / 2 dev):
      * 3A (4 tasks: 3 train / 1 dev, StreamingScratchEnv): Multi-Handover Mega-OOC Streaming Joins
        (3 structured shards >= 16 MB under `src://data/`, `max_slice_bytes=4096`, 2 handovers)
      * 3B (4 tasks: 3 train / 1 dev, FormalLoopEnv + RtlLoopEnv): Multi-Lemma Lean 4 (2) &
        Multi-Module Verilog RTL VCD (2) verified live via `lean` v4.36.0 and `iverilog` v14.0 + `vvp`
  - Track 4 (6 tasks: 5 train / 1 dev):
      * 4A (3 tasks: 2 train / 1 dev, CausalConcurrencyEnv): Deep 24-26 Event, 5-Actor Causal
        Concurrency DAGs with crystal-clear `### Concurrent Reactive Workflow Specification`
      * 4B (3 tasks: 3 train / 0 dev, SingleTurnExecJson): 6-Phase Deep `<state_note>` Rare-Language
        (Zig, Nim, Elixir) single-turn execution rows
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS before importing heavy libraries
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("CARGO_BUILD_JOBS", "1")
os.environ.setdefault("MAKEFLAGS", "-j1")
os.environ.setdefault("GOMAXPROCS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
os.environ.setdefault("GIT_ASKPASS", "true")

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage8a_wave6_common import (
    LINEAGE,
    MAX_CTX,
    MAX_RSS_MIB,
    MODEL_NAME,
    OUT_DIR,
    TRACK1_NAME,
    TRACK2_NAME,
    TRACK3_NAME,
    TRACK4_NAME,
    assistant_has_loop,
    assistant_text_len,
    audit_global_zero_leakage,
    audit_zero_hints_and_bug_comments,
    load_global_leakage_index,
    normalize_repo_url,
    rss_mib,
    run_live_plan_episode,
    run_live_single_turn_verify,
)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index-cache", type=Path, default=Path("/tmp/stage8a_wave6_global_leak_index.pkl"))
    ap.add_argument("--only-track", type=int, choices=[1, 2, 3, 4], default=None, help="Optional single-track smoke test")
    args = ap.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only_track is None:
        shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)
        shutil.rmtree(out_dir / "artifacts", ignore_errors=True)
    t_start = time.time()

    print(f"[1/6] Loading 4-axis global leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    if args.index_cache and args.index_cache.is_file():
        with args.index_cache.open("rb") as fh:
            global_index = pickle.load(fh)
    else:
        global_index = load_global_leakage_index(exclude_self_dir=out_dir)
        if args.index_cache:
            args.index_cache.parent.mkdir(parents=True, exist_ok=True)
            with args.index_cache.open("wb") as fh:
                pickle.dump(global_index, fh)
    used_repos: set[str] = {u for b in global_index.values() for u in b["repo_urls"]}
    print(f"      Scanned {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    print("[2/6] Mining tracks (32 unique permissive pinned-SHA real-OSS repos)...", flush=True)
    recs_t1: list[dict[str, Any]] = []
    recs_t2: list[dict[str, Any]] = []
    recs_t3: list[dict[str, Any]] = []
    recs_t4_int: list[dict[str, Any]] = []
    recs_t4_sng: list[dict[str, Any]] = []

    if args.only_track in (None, 1):
        from stage8a_wave6_track1 import mine_track1
        recs_t1 = mine_track1(used_repos, out_dir)
    if args.only_track in (None, 2):
        from stage8a_wave6_track2 import mine_track2
        recs_t2 = mine_track2(used_repos, out_dir)
    if args.only_track in (None, 3):
        from stage8a_wave6_track3 import mine_track3
        recs_t3 = mine_track3(used_repos, out_dir)
    if args.only_track in (None, 4):
        from stage8a_wave6_track4 import mine_track4
        recs_t4_int, recs_t4_sng = mine_track4(used_repos, out_dir)

    interactive_recs = recs_t1 + recs_t2 + recs_t3 + recs_t4_int
    print(
        f"      Mined T1={len(recs_t1)} T2={len(recs_t2)} T3={len(recs_t3)} "
        f"T4_int={len(recs_t4_int)} T4_sng={len(recs_t4_sng)} "
        f"(total={len(interactive_recs) + len(recs_t4_sng)}) | RSS={rss_mib():.0f} MiB",
        flush=True,
    )
    if args.only_track is None:
        if len(recs_t1) != 10 or len(recs_t2) != 8 or len(recs_t3) != 8 or len(recs_t4_int) != 3 or len(recs_t4_sng) != 3:
            raise RuntimeError(
                f"Track count mismatch: T1={len(recs_t1)}/10 T2={len(recs_t2)}/8 T3={len(recs_t3)}/8 "
                f"T4_int={len(recs_t4_int)}/3 T4_sng={len(recs_t4_sng)}/3"
            )

    print(
        f"[3/6] Running 100% live verification ({len(interactive_recs)+len(recs_t4_sng)} gold PASS + neg REJECT)...",
        flush=True,
    )
    train_interactive: list[dict[str, Any]] = []
    dev_interactive: list[dict[str, Any]] = []
    train_single: list[dict[str, Any]] = []
    dev_single: list[dict[str, Any]] = []
    verified_train_interactive_items: list[dict[str, Any]] = []
    verified_train_single_items: list[dict[str, Any]] = []
    per_task_stats: dict[str, dict[str, Any]] = {}
    skipped_errors: list[dict[str, str]] = []

    for rec in interactive_recs:
        row = rec["row"]
        tid = row["id"]
        split = row["split"]
        try:
            # Persist rendered diagnostic PNGs strictly under runs/stage8a-wave6-extreme-stretch/artifacts/
            art_dir = (out_dir / "artifacts") if split == "train" else None
            gr = run_live_plan_episode(
                row, rec["gold_plan"], expect_pass=True, out_dir=out_dir, max_turns=24, persist_artifacts_dir=art_dir
            )
            nr = run_live_plan_episode(
                row, rec["neg_plan"], expect_pass=False, out_dir=out_dir, max_turns=24
            )
            if gr["loops"] != 0:
                raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory")
            item = {**rec, "gold_res": gr, "neg_res": nr}
            if split == "train":
                train_interactive.append(row)
                verified_train_interactive_items.append(item)
            else:
                dev_interactive.append(row)
            nm = (gr.get("metrics") or {}).get("numeric_metrics") or {}
            per_task_stats[tid] = {
                "split": split,
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "env_type": row["env_type"],
                "language": row["language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "gold_passed": True,
                "gold_score": round(gr["score"], 5),
                "gold_turns": gr["turns"],
                "handover_segments": len(gr["segments"]),
                "neg_rejected": True,
                "neg_score": round(nr["score"], 5),
                "neg_reason": nr.get("reason"),
                "numeric_metrics": nm if nm else None,
                "loops": gr["loops"],
            }
            extra = ""
            if nm:
                parts = []
                for k in ("max_abs_err", "rel_residual", "speedup", "peak_rss_mb", "iters"):
                    if k in nm:
                        parts.append(f"{k}={nm[k]:.3g}" if isinstance(nm[k], float) else f"{k}={nm[k]}")
                extra = " [" + ", ".join(parts) + "]"
            print(
                f"  [LIVE OK] {split:5s} {row['env_type']:22s} {tid:48s} gold={gr['score']:.3f} neg={nr['score']:.3f} segs={len(gr['segments'])}{extra}",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"id": tid, "split": split, "error": str(exc)[:500]})
            print(f"  [LIVE FAIL] {tid}: {str(exc)[:400]}", flush=True)
        gc.collect()

    for rec in recs_t4_sng:
        row = rec["row"]
        tid = row["id"]
        split = row["split"]
        try:
            vr = run_live_single_turn_verify(row, rec["gold_json"], rec["neg_json"])
            if split == "train":
                train_single.append(row)
                verified_train_single_items.append(rec)
            else:
                dev_single.append(row)
            per_task_stats[tid] = {
                "split": split,
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "env_type": row["env_type"],
                "language": row["language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "gold_passed": True,
                "gold_score": vr["gold_score"],
                "neg_rejected": True,
                "neg_score": vr["neg_score"],
                "neg_reason": vr["neg_reason"],
                "loops": 0,
            }
            print(
                f"  [LIVE OK] {split:5s} {'SingleTurnExecJson':22s} {tid:48s} gold={vr['gold_score']:.3f} neg={vr['neg_score']:.3f}",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"id": tid, "split": split, "error": str(exc)[:500]})
            print(f"  [LIVE FAIL] {tid}: {str(exc)[:400]}", flush=True)
        gc.collect()

    if args.only_track is not None:
        all_smoke = [*train_interactive, *dev_interactive, *train_single, *dev_single]
        hint_bug_audit = audit_zero_hints_and_bug_comments(all_smoke, [], out_dir=out_dir)
        print(
            f"[SMOKE TRACK {args.only_track}] ok={len(all_smoke)}/{len(interactive_recs)+len(recs_t4_sng)} "
            f"errors={len(skipped_errors)} hints={hint_bug_audit['hint_matches']} bugs={hint_bug_audit['bug_comment_matches']} "
            f"hint_samples={hint_bug_audit['hint_samples']} bug_samples={hint_bug_audit['bug_samples']} RSS={rss_mib():.1f}MiB",
            flush=True,
        )
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        return 0 if (not skipped_errors and hint_bug_audit["passed"]) else 1

    if (
        skipped_errors
        or len(train_interactive) != 21
        or len(train_single) != 3
        or len(dev_interactive) != 8
        or len(dev_single) != 0
    ):
        raise RuntimeError(
            f"Live verification mismatch: train_int={len(train_interactive)}/21 "
            f"train_sng={len(train_single)}/3 dev_int={len(dev_interactive)}/8 dev_sng={len(dev_single)}/0 "
            f"errors={len(skipped_errors)} -> {skipped_errors[:3]}"
        )

    print(f"[4/6] Auditing train-only teacher trajectories (24 train tasks) with TmlV0Renderer (max_ctx<{MAX_CTX})...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    teacher_rows: list[dict[str, Any]] = []
    renderer_bad = 0
    renderer_loops = 0
    ctx_lens: list[int] = []
    turn_lens: list[int] = []

    for item in verified_train_interactive_items:
        row = item["row"]
        gr = item["gold_res"]
        segs = gr["segments"]
        for s_idx, msgs in enumerate(segs):
            probe = {"id": f"{row['id']}::teacher::seg{s_idx}", "messages": msgs}
            datums, ctx_len = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
            )
            has_pos_w = any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
            if not datums or ctx_len >= MAX_CTX or not has_pos_w:
                renderer_bad += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: failed TmlV0Renderer audit (ctx_len={ctx_len})")
            if assistant_has_loop(msgs):
                renderer_loops += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: loop detected in teacher segment")
            max_t = max((assistant_text_len(tokenizer, m) for m in msgs if m.get("role") == "assistant"), default=0)
            ctx_lens.append(int(ctx_len))
            turn_lens.append(int(max_t))
            teacher_rows.append({
                "id": f"{row['id']}/teacher::seg{s_idx}",
                "task_id": row["id"],
                "split": "train",
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "operator": row["operator"],
                "engine_family": row["engine_family"],
                "env_type": row["env_type"],
                "lineage": row["lineage"],
                "language": row["language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "provenance": row["provenance"],
                "handover_segment": s_idx,
                "handover_total_segments": len(segs),
                "passed": True,
                "score": round(gr["score"], 5),
                "loops": 0,
                "context_tokens": int(ctx_len),
                "max_assistant_turn_tokens": int(max_t),
                "messages": msgs,
            })

    for rec in verified_train_single_items:
        row = rec["row"]
        msgs = rec["teacher_messages"]
        probe = {"id": f"{row['id']}::teacher::seg0", "messages": msgs}
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
        )
        has_pos_w = any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
        if not datums or ctx_len >= MAX_CTX or not has_pos_w:
            renderer_bad += 1
            raise RuntimeError(f"{row['id']} single teacher: failed TmlV0Renderer audit (ctx_len={ctx_len})")
        if assistant_has_loop(msgs):
            renderer_loops += 1
            raise RuntimeError(f"{row['id']} single teacher: loop detected")
        max_t = max((assistant_text_len(tokenizer, m) for m in msgs if m.get("role") == "assistant"), default=0)
        ctx_lens.append(int(ctx_len))
        turn_lens.append(int(max_t))
        teacher_rows.append({
            "id": f"{row['id']}/teacher::seg0",
            "task_id": row["id"],
            "split": "train",
            "track": row["track"],
            "subtrack": row.get("subtrack"),
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "env_type": row["env_type"],
            "lineage": row["lineage"],
            "language": row["language"],
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
            "provenance": row["provenance"],
            "handover_segment": 0,
            "handover_total_segments": 1,
            "passed": True,
            "score": 1.0,
            "loops": 0,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_t),
            "messages": msgs,
        })

    all_train_rows = [*train_interactive, *train_single]
    all_dev_rows = [*dev_interactive, *dev_single]
    all_rows = [*all_train_rows, *all_dev_rows]

    print("[5/6] Running 4-axis global zero-leakage audit + zero-hint & zero-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(all_train_rows, all_dev_rows, teacher_rows, global_index=global_index)
    hint_bug_audit = audit_zero_hints_and_bug_comments(all_rows, teacher_rows, out_dir=out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not hint_bug_audit["passed"]:
        raise RuntimeError(f"Zero-hint / zero-BUG-comment audit FAILED: {json.dumps(hint_bug_audit, indent=2)}")

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    print("[6/6] Writing train_interactive.jsonl, dev_interactive.jsonl, train_single.jsonl, dev_single.jsonl, teacher.jsonl, and report.json...", flush=True)
    tr_int_sha = write_jsonl(out_dir / "train_interactive.jsonl", train_interactive)
    dv_int_sha = write_jsonl(out_dir / "dev_interactive.jsonl", dev_interactive)
    tr_sng_sha = write_jsonl(out_dir / "train_single.jsonl", train_single)
    dv_sng_sha = write_jsonl(out_dir / "dev_single.jsonl", dev_single)
    tea_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    peak_rss = round(rss_mib(), 1)
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS guardrail violated: {peak_rss} MiB >= {MAX_RSS_MIB} MiB")

    by_track: dict[str, Any] = {}
    for trk in (TRACK1_NAME, TRACK2_NAME, TRACK3_NAME, TRACK4_NAME):
        tr_c = sum(1 for r in all_train_rows if r["track"] == trk)
        dv_c = sum(1 for r in all_dev_rows if r["track"] == trk)
        by_track[trk] = {
            "train": tr_c,
            "dev": dv_c,
            "total": tr_c + dv_c,
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows if r["track"] == trk)),
            "by_language": dict(Counter(r["language"] for r in all_rows if r["track"] == trk)),
        }

    store_files = list((out_dir / "artifact_store").glob("*.tar.gz")) if (out_dir / "artifact_store").is_dir() else []
    store_bytes = sum(p.stat().st_size for p in store_files)
    diag_files = list((out_dir / "artifacts").rglob("*.png")) if (out_dir / "artifacts").is_dir() else []

    report = {
        "suite": "stage8a-wave6-extreme-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t_start, 2),
        "counts": {
            "train_interactive": len(train_interactive),
            "train_single": len(train_single),
            "train_total": len(all_train_rows),
            "dev_interactive": len(dev_interactive),
            "dev_single": len(dev_single),
            "dev_total": len(all_dev_rows),
            "total_tasks": len(all_rows),
            "teacher_train_tasks_covered": len({t["task_id"] for t in teacher_rows}),
            "teacher_segments": len(teacher_rows),
            "unique_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in all_rows}),
            "unique_commit_shas": len({r["oss_commit"] for r in all_rows}),
            "diagnostic_pngs_persisted": len(diag_files),
            "by_track": by_track,
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows)),
            "by_language": dict(Counter(r["language"] for r in all_rows)),
            "by_license": dict(Counter(r["oss_license"] for r in all_rows)),
        },
        "live_verification": {
            "gold_passed": len(all_rows),
            "gold_total": len(all_rows),
            "neg_rejected": len(all_rows),
            "neg_total": len(all_rows),
            "skipped_errors_count": len(skipped_errors),
            "skipped_errors": skipped_errors,
            "per_task": per_task_stats,
        },
        "renderer_audit": {
            "model": MODEL_NAME,
            "renderer": renderer_name,
            "max_ctx": MAX_CTX,
            "train_tasks_covered": len({t["task_id"] for t in teacher_rows}),
            "segments_audited": len(teacher_rows),
            "bad": renderer_bad,
            "loops": renderer_loops,
            "dev_in_teacher": leak_audit["dev_in_teacher_count"],
            "max_segment_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "median_segment_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "zero_leakage_4axis": leak_audit,
        "zero_hints_and_bug_comments_audit": hint_bug_audit,
        "peak_rss_mib": peak_rss,
        "artifact_store": {
            "tarball_count": len(store_files),
            "total_bytes": store_bytes,
        },
        "artifacts": {
            "train_interactive.jsonl": {"rows": len(train_interactive), "bytes": (out_dir / "train_interactive.jsonl").stat().st_size, "sha256": tr_int_sha},
            "dev_interactive.jsonl": {"rows": len(dev_interactive), "bytes": (out_dir / "dev_interactive.jsonl").stat().st_size, "sha256": dv_int_sha},
            "train_single.jsonl": {"rows": len(train_single), "bytes": (out_dir / "train_single.jsonl").stat().st_size, "sha256": tr_sng_sha},
            "dev_single.jsonl": {"rows": len(dev_single), "bytes": (out_dir / "dev_single.jsonl").stat().st_size, "sha256": dv_sng_sha},
            "teacher.jsonl": {"rows": len(teacher_rows), "bytes": (out_dir / "teacher.jsonl").stat().st_size, "sha256": tea_sha},
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 8A WAVE 6 EXTREME STRETCH PACK COMPLETE ===", flush=True)
    for trk, st in by_track.items():
        print(f"  {trk:38s}: {st['train']:2d} train / {st['dev']:2d} dev | envs={st['by_env_type']}", flush=True)
    print(f"  Unique OSS repos                      : {report['counts']['unique_oss_repos']}/32 (commits={report['counts']['unique_commit_shas']}/32)", flush=True)
    print(f"  Live verify                           : {len(all_rows)}/32 gold PASS, {len(all_rows)}/32 neg REJECT, errors={len(skipped_errors)}", flush=True)
    print(f"  TmlV0Renderer                         : {len(teacher_rows)} segs ({report['renderer_audit']['train_tasks_covered']}/24 train tasks), bad={renderer_bad}, loops={renderer_loops}, max_ctx={report['renderer_audit']['max_segment_ctx_tokens']}, dev_in_teacher={leak_audit['dev_in_teacher_count']}", flush=True)
    print(f"  4-axis leakage                        : passed={leak_audit['passed']} pools={leak_audit['pools_checked']} global={leak_audit['global_overlaps']} train_dev={leak_audit['train_dev_overlaps']}", flush=True)
    print(f"  Zero-hint & BUG-comment audit         : passed={hint_bug_audit['passed']} hints={hint_bug_audit['hint_matches']} bugs={hint_bug_audit['bug_comment_matches']}", flush=True)
    print(f"  Diagnostic PNGs persisted             : {report['counts']['diagnostic_pngs_persisted']} under artifacts/", flush=True)
    print(f"  Peak RSS                              : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.1f} MiB guardrail)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
