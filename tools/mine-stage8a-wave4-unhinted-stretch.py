#!/usr/bin/env python3
"""Stage 8A Wave 4 — Unhinted Hard Multi-File Numerical & Zero-Percent Weakness Stretch Pack.

Mines, live-verifies, audits, and emits strictly 32 brand-new real-OSS tasks (24 train / 8 dev)
across 32 unique permissive OSS repos (ZERO overlap with all existing pools in `runs/`) under
`runs/stage8a-wave4-unhinted-stretch/`:
  - Track 1 (12 tasks: 9 train / 3 dev, NumericalOptLoopEnv): Unhinted multi-file hard numerical optimization
  - Track 2 ( 8 tasks: 6 train / 2 dev, TransformRepoEnv):    Multi-module Futamura F2/F3 specializers & PE
  - Track 3 ( 6 tasks: 4 train / 2 dev, TransformRepoEnv):    Multi-file bytecode VMs & no-crutch systems refactors
  - Track 4 ( 6 tasks: 5 train / 1 dev, neural_interpreter_apply): Hard single-turn native interpreter execution
"""
from __future__ import annotations

import os

# Strict resource guardrails before importing heavy modules
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("CARGO_BUILD_JOBS", "1")
os.environ.setdefault("MAKEFLAGS", "-j1")
os.environ.setdefault("GOMAXPROCS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage8a_wave4_common import (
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
from stage8a_wave4_track1 import mine_track1
from stage8a_wave4_track2 import mine_track2
from stage8a_wave4_track3 import mine_track3
from stage8a_wave4_track4 import mine_track4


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
    ap.add_argument("--index-cache", type=Path, default=None)
    args = ap.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale artifact store and diagnostics before a fresh run
    shutil.rmtree(out_dir / "artifact_store", ignore_errors=True)
    shutil.rmtree(out_dir / "diagnostics", ignore_errors=True)
    t_start = time.time()

    print(f"[1/6] Loading 4-axis global leakage index across ALL of runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    import pickle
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

    print("[2/6] Mining all 4 tracks (32 unique permissive real-OSS repos)...", flush=True)
    recs_t1 = mine_track1(used_repos, out_dir)
    recs_t2 = mine_track2(used_repos, out_dir)
    recs_t3 = mine_track3(used_repos, out_dir)
    recs_t4 = mine_track4(used_repos, out_dir)

    interactive_recs = recs_t1 + recs_t2 + recs_t3
    print(
        f"      Mined T1={len(recs_t1)} T2={len(recs_t2)} T3={len(recs_t3)} T4={len(recs_t4)} "
        f"(total={len(interactive_recs) + len(recs_t4)}) | RSS={rss_mib():.0f} MiB",
        flush=True,
    )
    if len(recs_t1) != 12 or len(recs_t2) != 8 or len(recs_t3) != 6 or len(recs_t4) != 6:
        raise RuntimeError(f"Track count mismatch: T1={len(recs_t1)} T2={len(recs_t2)} T3={len(recs_t3)} T4={len(recs_t4)}")

    print("[3/6] Running 100% live verification (32/32 gold PASS + 32/32 neg REJECT)...", flush=True)
    train_interactive: list[dict[str, Any]] = []
    train_single: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verified_train_interactive_items: list[dict[str, Any]] = []
    verified_train_single_items: list[dict[str, Any]] = []
    per_task_stats: dict[str, dict[str, Any]] = {}
    skipped_errors: list[dict[str, str]] = []

    for rec in interactive_recs:
        row = rec["row"]
        tid = row["id"]
        split = row["split"]
        try:
            diag_dir = (out_dir / "diagnostics") if split == "train" else None
            gr = run_live_plan_episode(
                row, rec["gold_plan"], expect_pass=True, out_dir=out_dir, max_turns=16, persist_artifacts_dir=diag_dir
            )
            nr = run_live_plan_episode(row, rec["neg_plan"], expect_pass=False, out_dir=out_dir, max_turns=16)
            if gr["loops"] != 0:
                raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory")
            item = {**rec, "gold_res": gr, "neg_res": nr}
            if split == "train":
                train_interactive.append(row)
                verified_train_interactive_items.append(item)
            else:
                dev_rows.append(row)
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
                "neg_rejected": True,
                "neg_score": round(nr["score"], 5),
                "neg_reason": nr.get("reason"),
                "numeric_metrics": nm if nm else None,
                "loops": gr["loops"],
            }
            extra = ""
            if nm:
                parts = []
                for k in ("rel_residual", "l2_err", "kkt_gap", "max_abs_err", "iters", "speedup"):
                    if k in nm:
                        parts.append(f"{k}={nm[k]:.3g}" if isinstance(nm[k], float) else f"{k}={nm[k]}")
                extra = " [" + ", ".join(parts) + "]"
            print(
                f"  [LIVE OK] {split:5s} {row['env_type']:20s} {tid:44s} gold={gr['score']:.3f} neg={nr['score']:.3f}{extra}",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"id": tid, "split": split, "error": str(exc)[:400]})
            print(f"  [LIVE FAIL] {tid}: {str(exc)[:300]}", flush=True)
        gc.collect()

    for rec in recs_t4:
        row = rec["row"]
        tid = row["id"]
        split = row["split"]
        try:
            vr = run_live_single_turn_verify(row, rec["gold_json"], rec["neg_json"])
            if split == "train":
                train_single.append(row)
                verified_train_single_items.append(rec)
            else:
                dev_rows.append(row)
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
                f"  [LIVE OK] {split:5s} {'SingleTurnSemantic':20s} {tid:44s} gold={vr['gold_score']:.3f} neg={vr['neg_score']:.3f}",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"id": tid, "split": split, "error": str(exc)[:400]})
            print(f"  [LIVE FAIL] {tid}: {str(exc)[:300]}", flush=True)
        gc.collect()

    if skipped_errors or len(train_interactive) != 19 or len(train_single) != 5 or len(dev_rows) != 8:
        raise RuntimeError(
            f"Live verification mismatch: train_int={len(train_interactive)}/19 "
            f"train_single={len(train_single)}/5 dev={len(dev_rows)}/8 errors={len(skipped_errors)} -> {skipped_errors[:3]}"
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
    all_rows = [*all_train_rows, *dev_rows]

    print("[5/6] Running 4-axis global zero-leakage audit + zero-hint & zero-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(all_train_rows, dev_rows, teacher_rows, global_index=global_index)
    hint_bug_audit = audit_zero_hints_and_bug_comments(all_rows, teacher_rows, out_dir=out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not hint_bug_audit["passed"]:
        raise RuntimeError(f"Zero-hint / zero-BUG-comment audit FAILED: {json.dumps(hint_bug_audit, indent=2)}")

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    print("[6/6] Writing train_interactive.jsonl, train_single.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    tr_int_sha = write_jsonl(out_dir / "train_interactive.jsonl", train_interactive)
    tr_sng_sha = write_jsonl(out_dir / "train_single.jsonl", train_single)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    tea_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    peak_rss = round(rss_mib(), 1)
    if peak_rss >= MAX_RSS_MIB:
        raise RuntimeError(f"Peak RSS guardrail violated: {peak_rss} MiB >= {MAX_RSS_MIB} MiB")

    by_track: dict[str, Any] = {}
    for trk in (TRACK1_NAME, TRACK2_NAME, TRACK3_NAME, TRACK4_NAME):
        tr_c = sum(1 for r in all_train_rows if r["track"] == trk)
        dv_c = sum(1 for r in dev_rows if r["track"] == trk)
        by_track[trk] = {
            "train": tr_c,
            "dev": dv_c,
            "total": tr_c + dv_c,
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows if r["track"] == trk)),
            "by_language": dict(Counter(r["language"] for r in all_rows if r["track"] == trk)),
        }

    store_files = list((out_dir / "artifact_store").glob("*.tar.gz")) if (out_dir / "artifact_store").is_dir() else []
    store_bytes = sum(p.stat().st_size for p in store_files)

    report = {
        "suite": "stage8a-wave4-unhinted-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t_start, 2),
        "counts": {
            "train_interactive": len(train_interactive),
            "train_single": len(train_single),
            "train_total": len(all_train_rows),
            "dev": len(dev_rows),
            "total_tasks": len(all_rows),
            "teacher_train_tasks_covered": len({t["task_id"] for t in teacher_rows}),
            "teacher_segments": len(teacher_rows),
            "unique_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in all_rows}),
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
            "train_single.jsonl": {"rows": len(train_single), "bytes": (out_dir / "train_single.jsonl").stat().st_size, "sha256": tr_sng_sha},
            "dev.jsonl": {"rows": len(dev_rows), "bytes": (out_dir / "dev.jsonl").stat().st_size, "sha256": dev_sha},
            "teacher.jsonl": {"rows": len(teacher_rows), "bytes": (out_dir / "teacher.jsonl").stat().st_size, "sha256": tea_sha},
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 8A WAVE 4 UNHINTED STRETCH COMPLETE ===", flush=True)
    for trk, st in by_track.items():
        print(f"  {trk:36s}: {st['train']:2d} train / {st['dev']:2d} dev | envs={st['by_env_type']}", flush=True)
    print(f"  Unique OSS repos                    : {report['counts']['unique_oss_repos']}/32", flush=True)
    print(f"  Live verify                         : {len(all_rows)}/32 gold PASS, {len(all_rows)}/32 neg REJECT, errors={len(skipped_errors)}", flush=True)
    print(f"  TmlV0Renderer                       : {len(teacher_rows)} segs ({report['renderer_audit']['train_tasks_covered']}/24 train tasks), bad={renderer_bad}, loops={renderer_loops}, max_ctx={report['renderer_audit']['max_segment_ctx_tokens']}, dev_in_teacher={leak_audit['dev_in_teacher_count']}", flush=True)
    print(f"  4-axis leakage                      : passed={leak_audit['passed']} pools={leak_audit['pools_checked']} global={leak_audit['global_overlaps']} train_dev={leak_audit['train_dev_overlaps']}", flush=True)
    print(f"  Zero-hint & BUG-comment audit       : passed={hint_bug_audit['passed']} hints={hint_bug_audit['hint_matches']} bugs={hint_bug_audit['bug_comment_matches']}", flush=True)
    print(f"  Peak RSS                            : {peak_rss:.1f} MiB (< {MAX_RSS_MIB:.1f} MiB guardrail)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
