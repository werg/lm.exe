#!/usr/bin/env python3
"""Strictly Single-Process, Low-RAM Real-OSS Harvester for Stage 6.5 Stretch Phase 1.

Harvests 55-75+ live-verified real-OSS tasks under `runs/stage6-stretch-polyglot-paradigm/`:
  - Track S1 (30-40 verified tasks): Large Mainstream Polyglot real upstream git bugfixes across
    Ruby, PHP, Java, TypeScript/JS, Rust (zero-dep std-only, <20s), and C++ (-j1 build),
    >= 20 files, verified parent-FAIL -> child-PASS inside Bubblewrap (`LargeRepoExecLoopEnv`).
  - Track S2 (25-35 verified tasks): Multi-File Paradigm-Diverse OSS across Erlang (`erlc`/`erl`),
    OCaml (`ocamlc`/`ocamlopt`), SWI-Prolog (`swipl`), and Forth (`gforth`), verified live inside
    Bubblewrap (`LargeRepoExecLoopEnv` / `NoCrutchTransformEnv`).

CRITICAL SYSTEM SAFETY GUARDRAILS:
  - Strictly sequential (`--workers 1`): NO ThreadPoolExecutor / ProcessPoolExecutor for git/builds/tests.
  - OMP_NUM_THREADS=1, CARGO_BUILD_JOBS=1, MAKEFLAGS=-j1, GOMAXPROCS=1 on all subprocesses.
  - Ephemeral shallow cloning under `_work/` with immediate `shutil.rmtree` after every repo;
    `_work/` is completely removed on completion.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_realism.common import MAX_CTX, MODEL_NAME, audit_no_bug_comments, write_jsonl  # noqa: E402
from stage6_stretch_polyglot.catalog import get_fresh_s1_candidates, get_fresh_s2_candidates  # noqa: E402
from stage6_stretch_polyglot.common import (  # noqa: E402
    OUT_DIR,
    audit_four_axis_zero_leakage,
    ensure_output_dirs,
    load_jsonl_checkpoint,
    low_ram_env,
    normalize_repo_canon,
    run_env_episode_local,
)
from stage6_stretch_polyglot.track_s1_miner import mine_track_s1_sequential  # noqa: E402
from stage6_stretch_polyglot.track_s2_miner import mine_track_s2_sequential  # noqa: E402
from stage6_stretch_polyglot.track_s2_nocrutch import build_track_s2_nocrutch_sequential  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv  # noqa: E402
from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv  # noqa: E402


def _assistant_text_len(tokenizer: Any, msg: dict[str, Any]) -> int:
    content = msg.get("content")
    if isinstance(content, list):
        text = "\n".join(
            str(p.get("thinking") or p.get("text") or "")
            for p in content
            if isinstance(p, dict)
        )
    else:
        text = str(content or "")
    return len(tokenizer.encode(text, add_special_tokens=False))


def _assign_repo_disjoint_splits(
    records: list[dict[str, Any]],
    *,
    dev_ratio: float = 0.20,
    stratify_key: str = "language",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records ~80/20 into (train, dev) with ZERO shared `oss_repo`, stratified by language."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_repo[normalize_repo_canon(rec["row"]["oss_repo"])].append(rec)

    by_bucket: dict[str, list[str]] = defaultdict(list)
    for repo, rlist in sorted(by_repo.items()):
        b = str(rlist[0]["row"].get(stratify_key) or "other")
        by_bucket[b].append(repo)

    for b in by_bucket:
        by_bucket[b].sort(key=lambda r: (len(by_repo[r]), r))

    dev_target = max(1, int(round(len(records) * dev_ratio))) if records else 0
    dev_repos: set[str] = set()
    dev_count = 0
    buckets = sorted(by_bucket.keys(), key=lambda b: (-len(by_bucket[b]), b))
    bucket_ptrs = {b: 0 for b in buckets}

    made_progress = True
    while dev_count < dev_target and made_progress:
        made_progress = False
        for b in buckets:
            if dev_count >= dev_target:
                break
            rlist = by_bucket[b]
            ptr = bucket_ptrs[b]
            # Always keep at least 1 repo in train when bucket has >= 2 repos
            if len(rlist) - (ptr + 1) < 1 and len(rlist) >= 2:
                continue
            if len(rlist) < 2:
                continue
            if ptr < len(rlist):
                repo = rlist[ptr]
                bucket_ptrs[b] = ptr + 1
                if repo not in dev_repos:
                    dev_repos.add(repo)
                    dev_count += len(by_repo[repo])
                    made_progress = True

    train_recs: list[dict[str, Any]] = []
    dev_recs: list[dict[str, Any]] = []
    for repo in sorted(by_repo.keys()):
        is_dev = repo in dev_repos
        for rec in by_repo[repo]:
            rec["row"]["split"] = "dev" if is_dev else "train"
            if is_dev:
                dev_recs.append(rec)
            else:
                train_recs.append(rec)
    return train_recs, dev_recs


def _histogram_int(values: list[int], edges: list[tuple[str, int, int]]) -> dict[str, int]:
    return {label: sum(1 for v in values if lo <= v < hi) for label, lo, hi in edges}


def _verify_single_record_sequential(
    rec: dict[str, Any],
    *,
    store: Path,
    out_dir: Path,
) -> dict[str, Any]:
    row = rec["row"]
    gp = rec["gold_plan"]
    np = rec["neg_plan"]
    env_type = row["env_type"]

    if env_type == "LargeRepoExecLoopEnv":
        gr = run_env_episode_local(
            LargeRepoExecLoopEnv, row, gp, store=None, expect_pass=True, max_turns=35, out_dir=out_dir
        )
        nr = run_env_episode_local(
            LargeRepoExecLoopEnv, row, np, store=None, expect_pass=False, max_turns=10, out_dir=out_dir
        )
        ft = gr.get("first_test") or {}
        lt = gr.get("last_test") or {}
        if ft.get("passed"):
            raise RuntimeError(f"{row['id']}: first repo.run_test on parent unexpectedly PASSED!")
        if not lt.get("passed"):
            raise RuntimeError(f"{row['id']}: final repo.run_test after fix did NOT pass!")
    elif env_type == "NoCrutchTransformEnv":
        gr = run_env_episode_local(
            NoCrutchTransformEnv, row, gp, store=store, expect_pass=True, max_turns=40, out_dir=out_dir
        )
        nr = run_env_episode_local(
            NoCrutchTransformEnv, row, np, store=store, expect_pass=False, max_turns=10, out_dir=out_dir
        )
        tel = gr["telemetry"]
        if tel.get("self_test_runs", 0) < 1 or tel.get("self_test_passed_runs", 0) < 1:
            raise RuntimeError(f"{row['id']}: NoCrutchTransformEnv gold did not pass self_test!")
    else:
        gr = run_env_episode_local(
            StreamingScratchEnv, row, gp, store=store, expect_pass=True, max_turns=45, out_dir=out_dir
        )
        nr = run_env_episode_local(
            StreamingScratchEnv, row, np, store=store, expect_pass=False, max_turns=12, out_dir=out_dir
        )

    if gr["loops"] != 0:
        raise RuntimeError(f"{row['id']}: repetition loop detected in teacher trajectory!")

    return {
        "row": row,
        "gold": gr,
        "neg": {
            "passed": False,
            "score": nr["score"],
            "reason": nr["reason"],
        },
        "mine_receipt": rec.get("mine_receipt"),
    }


def main() -> int:
    # Enforce single-process, low-RAM environment globally for this process and all children
    env_upd = low_ram_env()
    for k in ("PATH", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "CARGO_BUILD_JOBS", "MAKEFLAGS", "GOMAXPROCS", "RAYON_NUM_THREADS"):
        os.environ[k] = env_upd[k]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--stage", choices=("all", "mine-s1", "mine-s2", "mine-s2-nocrutch", "finalize"), default="all")
    parser.add_argument("--workers", type=int, default=1, help="Strictly 1 (sequential) for system safety.")
    parser.add_argument("--target-s1", type=int, default=38)
    parser.add_argument("--target-s2", type=int, default=30)
    parser.add_argument("--dev-ratio", type=float, default=0.20)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[GUARDRAIL] Overriding --workers {args.workers} -> 1 (strictly sequential).", flush=True)

    out_dir: Path = args.out.resolve()
    ensure_output_dirs(out_dir)
    ckpts_dir = out_dir / "checkpoints"
    store = out_dir / "repo-artifacts"
    resume = not args.no_resume

    # Stage 1: Track S1 (Mainstream Polyglot)
    if args.stage in ("all", "mine-s1"):
        s1_cands = get_fresh_s1_candidates(out_dir=out_dir)
        print(f"[Stage 1] Fresh zero-overlap S1 catalog: {len(s1_cands)} repos {dict(Counter(c.language for c in s1_cands))}", flush=True)
        s1_targets = {"ruby": 7, "php": 6, "java": 6, "typescript": 7, "rust": 6, "cpp": 6}
        s1_recs = mine_track_s1_sequential(
            s1_cands, out_dir=out_dir, lang_targets=s1_targets, total_target=args.target_s1, resume=resume
        )
        print(
            f"[Stage 1] S1 complete: {len(s1_recs)} mined tasks across "
            f"{len({r['row']['oss_repo'] for r in s1_recs})} repos ({dict(Counter(r['row']['language'] for r in s1_recs))}).",
            flush=True,
        )
        if args.stage == "mine-s1":
            shutil.rmtree(out_dir / "_work", ignore_errors=True)
            return 0

    # Stage 2: Track S2 (Paradigm-Diverse OSS)
    if args.stage in ("all", "mine-s2"):
        s2_cands = get_fresh_s2_candidates(out_dir=out_dir)
        print(f"[Stage 2] Fresh zero-overlap S2 catalog: {len(s2_cands)} repos {dict(Counter(c.language for c in s2_cands))}", flush=True)
        s2_targets = {"erlang": 8, "ocaml": 8, "prolog": 8, "forth": 6}
        s2_recs = mine_track_s2_sequential(
            s2_cands, out_dir=out_dir, lang_targets=s2_targets, total_target=args.target_s2, resume=resume
        )
        print(
            f"[Stage 2] S2 complete: {len(s2_recs)} mined tasks across "
            f"{len({r['row']['oss_repo'] for r in s2_recs})} repos ({dict(Counter(r['row']['language'] for r in s2_recs))}).",
            flush=True,
        )
        if args.stage == "mine-s2":
            shutil.rmtree(out_dir / "_work", ignore_errors=True)
            return 0

    # Stage 2B: Track S2-B (Multi-File OCaml & Forth No-Crutch Live-Oracle Tasks)
    if args.stage in ("all", "mine-s2-nocrutch"):
        s2_nc_recs = build_track_s2_nocrutch_sequential(out_dir=out_dir, resume=resume)
        print(
            f"[Stage 2B] S2-B NoCrutch complete: {len(s2_nc_recs)} built tasks across "
            f"{len({r['row']['oss_repo'] for r in s2_nc_recs})} repos ({dict(Counter(r['row']['source_language'] for r in s2_nc_recs))}).",
            flush=True,
        )
        if args.stage == "mine-s2-nocrutch":
            shutil.rmtree(out_dir / "_work", ignore_errors=True)
            return 0

    # Stage 3: Deduplicate, cap <=2 tasks/repo, enforce S1/S2 repo disjointness, assign ~80/20 repo-disjoint splits
    print("[Stage 3/7] Deduplicating checkpoints (<=2/repo) and assigning repo-disjoint ~80/20 splits...", flush=True)
    s1_raw = load_jsonl_checkpoint(ckpts_dir / "track_s1_mined.jsonl")
    s2_raw = load_jsonl_checkpoint(ckpts_dir / "track_s2_mined.jsonl")
    s2_nc_raw = load_jsonl_checkpoint(ckpts_dir / "track_s2_nocrutch.jsonl")

    def _dedup(recs: list[dict[str, Any]], max_per_repo: int = 2, forbid_repos: set[str] | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        repo_cnt: Counter[str] = Counter()
        for r in recs:
            row = r.get("row") or {}
            tid = row.get("id")
            repo_norm = normalize_repo_canon(row.get("oss_repo"))
            wtar = (row.get("verifier") or {}).get("workspace_tar_gz")
            if not tid or tid in seen_ids or not repo_norm:
                continue
            if forbid_repos and repo_norm in forbid_repos:
                continue
            if wtar and not (REPO_ROOT / wtar).is_file():
                continue
            if repo_cnt[repo_norm] >= max_per_repo:
                continue
            seen_ids.add(tid)
            repo_cnt[repo_norm] += 1
            out.append(r)
        return out

    s1_recs = _dedup(s1_raw, max_per_repo=2)
    s1_repos = {normalize_repo_canon(r["row"]["oss_repo"]) for r in s1_recs}
    s2_recs = _dedup([*s2_raw, *s2_nc_raw], max_per_repo=2, forbid_repos=s1_repos)

    s1_train, s1_dev = _assign_repo_disjoint_splits(s1_recs, dev_ratio=args.dev_ratio, stratify_key="language")
    s2_train, s2_dev = _assign_repo_disjoint_splits(s2_recs, dev_ratio=args.dev_ratio, stratify_key="source_language")

    all_recs = [*s1_train, *s2_train, *s1_dev, *s2_dev]
    print(
        f"           Split plan: S1 ({len(s1_train)} train / {len(s1_dev)} dev, {len(s1_repos)} repos) + "
        f"S2 ({len(s2_train)} train / {len(s2_dev)} dev, {len({normalize_repo_canon(r['row']['oss_repo']) for r in s2_recs})} repos) "
        f"= {len(all_recs)} total.",
        flush=True,
    )

    # Stage 4: STRICTLY SEQUENTIAL 100% live gold PASS + negative control REJECT verification!
    print(f"[Stage 4/7] Running 100% LIVE sequential gold PASS + negative control REJECT verification...", flush=True)
    verified_results: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    for idx, rec in enumerate(all_recs, 1):
        tid = rec["row"]["id"]
        sp = rec["row"]["split"]
        try:
            vres = _verify_single_record_sequential(rec, store=store, out_dir=out_dir)
            verified_results.append(vres)
            tel = vres["gold"]["telemetry"]
            print(
                f"      [{idx:3d}/{len(all_recs)}] PASS [{sp:5s}] {tid:52s} "
                f"(segs={len(vres['gold']['segments'])} turns={tel.get('total_turns', 0):2d} "
                f"ho={tel.get('handover_count', 0)} loops=0)",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"split": sp, "id": tid, "error": str(exc)[:300]})
            print(f"      [{idx:3d}/{len(all_recs)}] SKIP [{sp:5s}] {tid}: {exc}", flush=True)

    verified_results.sort(key=lambda v: (v["row"]["split"], v["row"]["track"], v["row"]["id"]))

    # Stage 5: Inkling-2-Mini TmlV0Renderer dry-run audit (strictly TRAIN-ONLY teacher.jsonl!)
    print(f"[Stage 5/7] Auditing 100% of teacher trajectories with {MODEL_NAME} (TmlV0Renderer, max_ctx={MAX_CTX})...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"           Loaded renderer={renderer_name}", flush=True)

    def _audit_segments(task_id: str, segments: list[list[dict[str, Any]]]) -> list[tuple[int, int]]:
        stats: list[tuple[int, int]] = []
        for s_idx, seg_msgs in enumerate(segments):
            probe = {"id": f"{task_id}::seg{s_idx}", "messages": seg_msgs}
            datums, ctx_len = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX
            )
            if not datums or ctx_len > MAX_CTX or not any(
                any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
            ):
                raise RuntimeError(
                    f"{task_id} seg{s_idx}: failed TmlV0Renderer audit (ctx_len={ctx_len}, max_ctx={MAX_CTX})"
                )
            max_turn = max(
                (_assistant_text_len(tokenizer, m) for m in seg_msgs if m.get("role") == "assistant"),
                default=0,
            )
            stats.append((int(ctx_len), int(max_turn)))
        return stats

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}

    for vres in verified_results:
        row = vres["row"]
        gr = vres["gold"]
        nr = vres["neg"]
        try:
            seg_stats = _audit_segments(row["id"], gr["segments"])
        except Exception as exc:
            skipped_errors.append({"split": row["split"], "id": row["id"], "error": f"renderer_audit:{exc}"})
            print(f"      [RENDER SKIP] {row['id']}: {exc}", flush=True)
            continue

        tel = gr["telemetry"]
        if row["split"] == "train":
            train_rows.append(row)
            for s_idx, (seg_msgs, (ctx_len, max_turn)) in enumerate(zip(gr["segments"], seg_stats)):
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
                    "source_language": row["source_language"],
                    "oss_repo": row["oss_repo"],
                    "oss_commit": row["oss_commit"],
                    "oss_license": row["oss_license"],
                    "provenance": row["provenance"],
                    "handover_segment": s_idx,
                    "handover_total_segments": len(gr["segments"]),
                    "passed": True,
                    "loops": 0,
                    "context_tokens": ctx_len,
                    "max_assistant_turn_tokens": max_turn,
                    "telemetry": tel,
                    "messages": seg_msgs,
                })
        else:
            dev_rows.append(row)

        ft = gr.get("first_test") or {}
        lt = gr.get("last_test") or {}
        positive_receipts[row["id"]] = {
            "split": row["split"],
            "track": row["track"],
            "subtrack": row.get("subtrack"),
            "env_type": row["env_type"],
            "language": row["language"],
            "source_language": row["source_language"],
            "passed": True,
            "loops": 0,
            "parent_test_passed": bool(ft.get("passed")) if row["env_type"] == "LargeRepoExecLoopEnv" else None,
            "parent_test_exit_code": ft.get("exit_code") if row["env_type"] == "LargeRepoExecLoopEnv" else None,
            "child_test_passed": bool(lt.get("passed")) if row["env_type"] == "LargeRepoExecLoopEnv" else None,
            "child_test_exit_code": lt.get("exit_code") if row["env_type"] == "LargeRepoExecLoopEnv" else None,
            "handover_segments": len(gr["segments"]),
            "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
            "max_assistant_turn_tokens": max(t for _, t in seg_stats),
            "file_count": row.get("file_count"),
            "workspace_bytes": row.get("workspace_bytes"),
            "edited_file_count": row.get("edited_file_count"),
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_parent_commit": row.get("oss_parent_commit"),
            "oss_license": row["oss_license"],
            "telemetry": tel,
        }
        negative_receipts[row["id"]] = nr

    # Prune any orphan workspace tarballs not referenced by final train/dev rows
    kept_tars = {
        Path(r["verifier"]["workspace_tar_gz"]).name
        for r in [*train_rows, *dev_rows]
        if (r.get("verifier") or {}).get("workspace_tar_gz")
    }
    for tfp in (out_dir / "workspaces").glob("*.tar.gz"):
        if tfp.name not in kept_tars:
            tfp.unlink(missing_ok=True)

    # Clean `_work/` completely before final audits
    shutil.rmtree(out_dir / "_work", ignore_errors=True)

    # Stage 6: Global 4-axis zero-leakage audit & 0 BUG-comment audit
    print("[Stage 6/7] Running global 4-axis zero-leakage audit & 0 BUG-comment audit...", flush=True)
    leakage_audit = audit_four_axis_zero_leakage(train_rows, dev_rows, teacher_rows, own_out_dir=out_dir)
    if not leakage_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leakage_audit, indent=2)[:2500]}")

    bug_audit = audit_no_bug_comments(out_dir)
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG-comment audit FAILED: {bug_audit}")

    print(
        f"           4-axis audit PASSED across {leakage_audit['pools_checked']} pools "
        f"(train_repos={leakage_audit['train_repos_count']}, dev_repos={leakage_audit['dev_repos_count']}, "
        f"train_dev_overlaps={leakage_audit['train_dev_overlaps']}, global_overlaps={leakage_audit['global_overlaps']}); "
        f"BUG-comment audit PASSED (archives={bug_audit['archives_checked']}, files={bug_audit['files_checked']}, matches=0).",
        flush=True,
    )

    # Stage 7: Write final JSONL & comprehensive report.json
    print("[Stage 7/7] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_final = [*train_rows, *dev_rows]
    s1_final = [r for r in all_final if r["track"] == "stage6_stretch_mainstream_polyglot"]
    s2_final = [r for r in all_final if r["track"] == "stage6_stretch_paradigm_diverse"]

    ctx_lens = [int(r["context_tokens"]) for r in teacher_rows]
    turn_lens = [int(r["max_assistant_turn_tokens"]) for r in teacher_rows]
    s1_files = [int(r.get("file_count") or 0) for r in s1_final]
    s2_files = [int(r.get("file_count") or 0) for r in s2_final]
    all_files = [int(r.get("file_count") or 0) for r in all_final]

    report = {
        "suite": "stage6-stretch-polyglot-paradigm",
        "model_audited": MODEL_NAME,
        "renderer_audited": renderer_name,
        "max_ctx": MAX_CTX,
        "counts": {
            "total_tasks": len(all_final),
            "train_tasks": len(train_rows),
            "dev_tasks": len(dev_rows),
            "teacher_segments": len(teacher_rows),
            "skipped_errors": len(skipped_errors),
            "unique_oss_repos_total": len({normalize_repo_canon(r["oss_repo"]) for r in all_final}),
            "unique_oss_repos_train": len({normalize_repo_canon(r["oss_repo"]) for r in train_rows}),
            "unique_oss_repos_dev": len({normalize_repo_canon(r["oss_repo"]) for r in dev_rows}),
            "by_env_type": dict(Counter(r["env_type"] for r in all_final)),
            "by_source_language": dict(Counter(r["source_language"] for r in all_final)),
            "by_source_language_train": dict(Counter(r["source_language"] for r in train_rows)),
            "by_source_language_dev": dict(Counter(r["source_language"] for r in dev_rows)),
            "by_license": dict(Counter(r["oss_license"] for r in all_final)),
            "track_s1_mainstream_polyglot": {
                "total": len(s1_final),
                "train": sum(1 for r in train_rows if r["track"] == "stage6_stretch_mainstream_polyglot"),
                "dev": sum(1 for r in dev_rows if r["track"] == "stage6_stretch_mainstream_polyglot"),
                "unique_repos": len({normalize_repo_canon(r["oss_repo"]) for r in s1_final}),
                "by_language": dict(Counter(r["language"] for r in s1_final)),
                "by_language_train": dict(Counter(r["language"] for r in train_rows if r["track"] == "stage6_stretch_mainstream_polyglot")),
                "by_language_dev": dict(Counter(r["language"] for r in dev_rows if r["track"] == "stage6_stretch_mainstream_polyglot")),
                "multifile_edits": sum(1 for r in s1_final if int(r.get("edited_file_count") or 0) >= 2),
            },
            "track_s2_paradigm_diverse": {
                "total": len(s2_final),
                "train": sum(1 for r in train_rows if r["track"] == "stage6_stretch_paradigm_diverse"),
                "dev": sum(1 for r in dev_rows if r["track"] == "stage6_stretch_paradigm_diverse"),
                "unique_repos": len({normalize_repo_canon(r["oss_repo"]) for r in s2_final}),
                "by_source_language": dict(Counter(r["source_language"] for r in s2_final)),
                "by_source_language_train": dict(Counter(r["source_language"] for r in train_rows if r["track"] == "stage6_stretch_paradigm_diverse")),
                "by_source_language_dev": dict(Counter(r["source_language"] for r in dev_rows if r["track"] == "stage6_stretch_paradigm_diverse")),
                "by_env_type": dict(Counter(r["env_type"] for r in s2_final)),
            },
        },
        "scale_histograms": {
            "all_file_count": {
                "min": min(all_files, default=0),
                "median": int(statistics.median(all_files)) if all_files else 0,
                "max": max(all_files, default=0),
                "buckets": _histogram_int(all_files, [
                    ("5-19", 5, 20), ("20-49", 20, 50), ("50-149", 50, 150),
                    ("150-499", 150, 500), ("500+", 500, 10**9),
                ]),
            },
            "track_s1_file_count": {
                "min": min(s1_files, default=0),
                "median": int(statistics.median(s1_files)) if s1_files else 0,
                "max": max(s1_files, default=0),
                "buckets": _histogram_int(s1_files, [
                    ("20-49", 20, 50), ("50-149", 50, 150), ("150-499", 150, 500), ("500+", 500, 10**9),
                ]),
            },
            "track_s2_file_count": {
                "min": min(s2_files, default=0),
                "median": int(statistics.median(s2_files)) if s2_files else 0,
                "max": max(s2_files, default=0),
                "buckets": _histogram_int(s2_files, [
                    ("5-14", 5, 15), ("15-49", 15, 50), ("50-149", 50, 150), ("150+", 150, 10**9),
                ]),
            },
        },
        "verification_summary": {
            "live_gold_pass": f"{len(positive_receipts)}/{len(all_final)}",
            "live_neg_reject": f"{sum(1 for v in negative_receipts.values() if not v['passed'])}/{len(all_final)}",
            "bugfix_parent_fail_and_child_pass": (
                f"{sum(1 for v in positive_receipts.values() if v['env_type'] == 'LargeRepoExecLoopEnv' and v['parent_test_passed'] is False and v['child_test_passed'] is True)}/"
                f"{sum(1 for r in all_final if r['env_type'] == 'LargeRepoExecLoopEnv')}"
            ),
        },
        "inkling_renderer_audit": {
            "passed": True,
            "total_teacher_segments": len(teacher_rows),
            "bad": 0,
            "loops": 0,
            "min_ctx_tokens": min(ctx_lens) if ctx_lens else 0,
            "median_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "artifacts": {
            "train_jsonl": {"path": str((out_dir / "train.jsonl").relative_to(REPO_ROOT)), "sha256": train_sha, "rows": len(train_rows)},
            "dev_jsonl": {"path": str((out_dir / "dev.jsonl").relative_to(REPO_ROOT)), "sha256": dev_sha, "rows": len(dev_rows)},
            "teacher_jsonl": {"path": str((out_dir / "teacher.jsonl").relative_to(REPO_ROOT)), "sha256": teacher_sha, "rows": len(teacher_rows)},
        },
        "four_axis_zero_leakage_audit": leakage_audit,
        "bug_comment_audit": bug_audit,
        "skipped_errors": skipped_errors,
        "positive_receipts": positive_receipts,
        "negative_receipts": negative_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"DONE! Total={len(all_final)} ({len(train_rows)} train, {len(dev_rows)} dev), "
        f"S1={len(s1_final)} ({report['counts']['track_s1_mainstream_polyglot']['by_language']}), "
        f"S2={len(s2_final)} ({report['counts']['track_s2_paradigm_diverse']['by_source_language']}), "
        f"teacher_segments={len(teacher_rows)} (bad=0, loops=0, max_ctx={report['inkling_renderer_audit']['max_ctx_tokens']}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
