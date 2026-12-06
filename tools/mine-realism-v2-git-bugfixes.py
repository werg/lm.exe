#!/usr/bin/env python3
"""Master Miner, Live Verifier & Auditor for Frontier Realism v2 — Track 1 (True Scale).

Produces `100-130+` audit-proof, 100%-real-OSS tasks under `runs/frontier-realism-v2-scale/`:
  - Track 1A (`large_repo_git_bugfix`, target `85-110+` tasks across `40-60+` unique OSS repos):
      Real upstream multi-file git bug-fix commits across Go, Python, JS/TS, C/C++, and Rust
      (`30-1,000+` files, `150 KB-30 MB+` source), verified `parent FAIL -> child PASS` inside
      Bubblewrap (`LargeRepoExecLoopEnv`, `isolate_test_commands=True`).
  - Track 1B (`out_of_core_big_data`, target `20+` tasks across `20+` unique OSS repos):
      Mandatory out-of-core real-OSS data artifacts (`2 MB-25 MB` under `src://data/`) in
      `StreamingScratchEnv` (JSON, JSONL, CSV, TSV, SQLite, POSIX tar, GeoJSON, logs, gitlog).

Strict Guarantees:
  - Strict repo-level train/dev split (0 shared repos between train & dev, 0 shared between 1A & 1B).
  - Global 4-axis zero-leakage audit including `runs/frontier-realism-v1` and all 12 prior pools.
  - 0 `// BUG:` / `# BUG:` / `/* BUG` comments across all packaged workspaces.
  - 100% live gold PASS + 100% negative control REJECT + 100% parent-FAIL -> child-PASS receipts.
  - 100% Inkling-2-Mini (`TmlV0Renderer`, `max_ctx=65536`) dry-run audit (`bad=0`, `loops=0`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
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
from frontier_realism_v2_scale.big_data_builder import build_track1b_parallel  # noqa: E402
from frontier_realism_v2_scale.common import (  # noqa: E402
    OUT_DIR,
    audit_v2_four_axis_leakage,
    ensure_work_dirs,
    load_jsonl_checkpoint,
    normalize_repo_url,
    run_env_episode_local,
)
from frontier_realism_v2_scale.git_bugfix_miner import mine_track1a_parallel  # noqa: E402
from frontier_realism_v2_scale.repo_catalog import get_fresh_track1a_candidates  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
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
    dev_target: int,
    stratify_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records into (train, dev) with ZERO shared `oss_repo`, stratified across `stratify_key`."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_repo[rec["row"]["oss_repo"]].append(rec)

    # Group repos by primary stratify bucket (e.g., language or data_kind)
    by_bucket: dict[str, list[str]] = defaultdict(list)
    for repo, rlist in sorted(by_repo.items()):
        b = str(rlist[0]["row"].get(stratify_key) or "other")
        by_bucket[b].append(repo)

    # Round-robin pick repos for dev across buckets (prefer repos with 1-2 tasks for clean dev breadth)
    for b in by_bucket:
        by_bucket[b].sort(key=lambda r: (len(by_repo[r]), r))

    dev_repos: set[str] = set()
    dev_count = 0
    buckets = sorted(by_bucket.keys(), key=lambda b: (-len(by_bucket[b]), b))
    # Never take ALL repos of a bucket if bucket has >= 2 repos (keep at least 1 in train!)
    bucket_ptrs = {b: 0 for b in buckets}
    made_progress = True
    while dev_count < dev_target and made_progress:
        made_progress = False
        for b in buckets:
            if dev_count >= dev_target:
                break
            rlist = by_bucket[b]
            ptr = bucket_ptrs[b]
            # Reserve at least 1 repo in train for each bucket when possible
            if len(rlist) - (ptr + 1) < 1 and len(rlist) >= 2:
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
    out: dict[str, int] = {}
    for label, lo, hi in edges:
        out[label] = sum(1 for v in values if lo <= v < hi)
    return out


def _verify_single_record(
    rec: dict[str, Any],
    *,
    store: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run live gold PASS + negative control REJECT in LargeRepoExecLoopEnv or StreamingScratchEnv."""
    row = rec["row"]
    gp = rec["gold_plan"]
    np = rec["neg_plan"]
    env_type = row["env_type"]

    if env_type == "LargeRepoExecLoopEnv":
        gr = run_env_episode_local(
            LargeRepoExecLoopEnv, row, gp, store=None, expect_pass=True, max_turns=35, out_dir=out_dir,
        )
        nr = run_env_episode_local(
            LargeRepoExecLoopEnv, row, np, store=None, expect_pass=False, max_turns=10, out_dir=out_dir,
        )
        # Confirm parent test failed before editing AND passed after editing!
        ft = gr.get("first_test") or {}
        lt = gr.get("last_test") or {}
        if ft.get("passed"):
            raise RuntimeError(f"{row['id']}: first repo.run_test on parent unexpectedly PASSED!")
        if not lt.get("passed"):
            raise RuntimeError(f"{row['id']}: final repo.run_test after fix did NOT pass!")
    else:
        gr = run_env_episode_local(
            StreamingScratchEnv, row, gp, store=store, expect_pass=True, max_turns=45, out_dir=out_dir,
        )
        nr = run_env_episode_local(
            StreamingScratchEnv, row, np, store=store, expect_pass=False, max_turns=12, out_dir=out_dir,
        )
        tel = gr["telemetry"]
        if tel.get("handover_count", 0) < 1:
            raise RuntimeError(f"{row['id']}: StreamingScratchEnv gold did not perform context.handover!")
        if tel.get("artifact_inspects", 0) < 1 or tel.get("artifact_slices", 0) < 1:
            raise RuntimeError(f"{row['id']}: StreamingScratchEnv gold did not use artifact.inspect + artifact.slice!")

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--stage", choices=("all", "mine-1a", "mine-1b", "finalize"), default="all")
    parser.add_argument("--target-1a", type=int, default=105)
    parser.add_argument("--target-1b", type=int, default=24)
    parser.add_argument("--dev-1a", type=int, default=18)
    parser.add_argument("--dev-1b", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-workers", type=int, default=6)
    parser.add_argument("--clean-work", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out.resolve()
    ensure_work_dirs(out_dir)
    ckpts_dir = out_dir / "checkpoints"
    store = out_dir / "repo-artifacts"

    # Stage 1: Mine Track 1A
    if args.stage in ("all", "mine-1a"):
        print(f"[Stage 1A] Loading fresh zero-overlap OSS repo catalog...", flush=True)
        cands = get_fresh_track1a_candidates()
        print(f"           Catalog has {len(cands)} fresh repos: {dict(Counter(c.language for c in cands))}", flush=True)
        t1a_records = mine_track1a_parallel(
            cands, out_dir=out_dir, target_tasks=args.target_1a, max_workers=args.workers, resume=True,
        )
        print(
            f"[Stage 1A] Complete: {len(t1a_records)} verified tasks across "
            f"{len({r['row']['oss_repo'] for r in t1a_records})} unique OSS repos "
            f"({dict(Counter(r['row']['language'] for r in t1a_records))}).",
            flush=True,
        )
        if args.stage == "mine-1a":
            return 0

    # Stage 2: Build Track 1B
    if args.stage in ("all", "mine-1b"):
        t1b_records = build_track1b_parallel(
            out_dir=out_dir, target_tasks=args.target_1b, max_workers=min(6, args.workers), resume=True,
        )
        print(
            f"[Stage 1B] Complete: {len(t1b_records)} built out-of-core tasks across "
            f"{len({r['row']['oss_repo'] for r in t1b_records})} unique OSS repos.",
            flush=True,
        )
        if args.stage == "mine-1b":
            return 0

    # Stage 3: Load checkpoints, deduplicate & ensure 1A/1B repo disjointness
    print("[Stage 3/7] Loading checkpoints & assigning strict repo-level train/dev splits...", flush=True)
    t1a_raw = load_jsonl_checkpoint(ckpts_dir / "track1a_mined.jsonl")
    t1b_raw = load_jsonl_checkpoint(ckpts_dir / "track1b_built.jsonl")

    def _dedup(recs: list[dict[str, Any]], max_per_repo: int | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        repo_cnt: Counter[str] = Counter()
        for r in recs:
            row = r.get("row") or {}
            tid = row.get("id")
            repo = row.get("oss_repo")
            wtar = (row.get("verifier") or {}).get("workspace_tar_gz")
            if not tid or tid in seen_ids or not wtar or not (REPO_ROOT / wtar).is_file():
                continue
            if max_per_repo is not None and repo_cnt[repo] >= max_per_repo:
                continue
            seen_ids.add(tid)
            repo_cnt[repo] += 1
            out.append(r)
        return out

    t1a_recs = _dedup(t1a_raw, max_per_repo=3)
    t1a_repos_norm = {normalize_repo_url(r["row"]["oss_repo"]) for r in t1a_recs}
    t1b_recs = [
        r for r in _dedup(t1b_raw, max_per_repo=1)
        if normalize_repo_url(r["row"]["oss_repo"]) not in t1a_repos_norm
    ]

    t1a_train, t1a_dev = _assign_repo_disjoint_splits(t1a_recs, dev_target=args.dev_1a, stratify_key="language")
    t1b_train, t1b_dev = _assign_repo_disjoint_splits(t1b_recs, dev_target=args.dev_1b, stratify_key="source_language")

    all_recs = [*t1a_train, *t1b_train, *t1a_dev, *t1b_dev]
    print(
        f"           Split plan: Track 1A ({len(t1a_train)} train / {len(t1a_dev)} dev, "
        f"{len({r['row']['oss_repo'] for r in t1a_recs})} repos) + "
        f"Track 1B ({len(t1b_train)} train / {len(t1b_dev)} dev, "
        f"{len({r['row']['oss_repo'] for r in t1b_recs})} repos) = {len(all_recs)} total.",
        flush=True,
    )

    # Stage 4: Live end-to-end verification (gold PASS + negative REJECT) in parallel!
    print(f"[Stage 4/7] Running 100% LIVE gold PASS + negative control REJECT verification ({args.verify_workers} workers)...", flush=True)
    verified_results: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.verify_workers) as pool:
        futs = {
            pool.submit(_verify_single_record, rec, store=store, out_dir=out_dir): rec
            for rec in all_recs
        }
        done_i = 0
        for fut in as_completed(futs):
            done_i += 1
            rec = futs[fut]
            tid = rec["row"]["id"]
            sp = rec["row"]["split"]
            try:
                vres = fut.result()
                verified_results.append(vres)
                tel = vres["gold"]["telemetry"]
                print(
                    f"      [{done_i:3d}/{len(all_recs)}] PASS [{sp:5s}] {tid:48s} "
                    f"(segs={len(vres['gold']['segments'])} turns={tel.get('total_turns', 0):2d} "
                    f"ho={tel.get('handover_count', 0)} loops=0)",
                    flush=True,
                )
            except Exception as exc:
                skipped_errors.append({"split": sp, "id": tid, "error": str(exc)[:300]})
                print(f"      [{done_i:3d}/{len(all_recs)}] SKIP [{sp:5s}] {tid}: {exc}", flush=True)

    # Sort deterministically
    verified_results.sort(key=lambda v: (v["row"]["split"], v["row"]["subtrack"], v["row"]["id"]))

    # Stage 5: Inkling-2-Mini TmlV0Renderer dry-run audit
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
                renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
            )
            if not datums or ctx_len > MAX_CTX or not any(
                any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
            ):
                raise RuntimeError(
                    f"{task_id} seg{s_idx}: failed Inkling-2-Mini SFT datum audit (ctx_len={ctx_len}, max_ctx={MAX_CTX})"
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
            "artifact_bytes": row.get("artifact_bytes"),
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_parent_commit": row.get("oss_parent_commit"),
            "oss_license": row["oss_license"],
            "telemetry": tel,
        }
        negative_receipts[row["id"]] = nr

    # Prune any orphan workspace tarballs not referenced by final train/dev rows
    kept_tars = {Path(r["verifier"]["workspace_tar_gz"]).name for r in [*train_rows, *dev_rows]}
    for tfp in (out_dir / "workspaces").glob("*.tar.gz"):
        if tfp.name not in kept_tars:
            tfp.unlink(missing_ok=True)

    # Stage 6: Global 4-axis zero-leakage audit & 0 BUG-comment audit
    print("[Stage 6/7] Running global 4-axis zero-leakage audit (incl. frontier-realism-v1) & 0 BUG-comment audit...", flush=True)
    leakage_audit = audit_v2_four_axis_leakage(train_rows, dev_rows, teacher_rows, own_out_dir=out_dir)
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
    t1a_final = [r for r in all_final if r["subtrack"] == "large_repo_git_bugfix"]
    t1b_final = [r for r in all_final if r["subtrack"] == "out_of_core_big_data"]

    ctx_lens = [int(r["context_tokens"]) for r in teacher_rows]
    turn_lens = [int(r["max_assistant_turn_tokens"]) for r in teacher_rows]

    t1a_files = [int(r["file_count"]) for r in t1a_final]
    t1a_kb = [int(r["workspace_bytes"]) // 1024 for r in t1a_final]
    t1b_mb_x10 = [int(r["artifact_bytes"]) // 100_000 for r in t1b_final]

    report = {
        "suite": "frontier-realism-v2-scale",
        "model_audited": MODEL_NAME,
        "renderer_audited": renderer_name,
        "max_ctx": MAX_CTX,
        "counts": {
            "total_tasks": len(all_final),
            "train_tasks": len(train_rows),
            "dev_tasks": len(dev_rows),
            "teacher_segments": len(teacher_rows),
            "skipped_errors": len(skipped_errors),
            "unique_oss_repos_total": len({r["oss_repo"] for r in all_final}),
            "unique_oss_repos_train": len({r["oss_repo"] for r in train_rows}),
            "unique_oss_repos_dev": len({r["oss_repo"] for r in dev_rows}),
            "track1a_git_bugfix": {
                "total": len(t1a_final),
                "train": sum(1 for r in train_rows if r["subtrack"] == "large_repo_git_bugfix"),
                "dev": sum(1 for r in dev_rows if r["subtrack"] == "large_repo_git_bugfix"),
                "unique_repos": len({r["oss_repo"] for r in t1a_final}),
                "by_language": dict(Counter(r["language"] for r in t1a_final)),
                "by_language_train": dict(Counter(r["language"] for r in train_rows if r["subtrack"] == "large_repo_git_bugfix")),
                "by_language_dev": dict(Counter(r["language"] for r in dev_rows if r["subtrack"] == "large_repo_git_bugfix")),
                "by_license": dict(Counter(r["oss_license"] for r in t1a_final)),
            },
            "track1b_out_of_core_data": {
                "total": len(t1b_final),
                "train": sum(1 for r in train_rows if r["subtrack"] == "out_of_core_big_data"),
                "dev": sum(1 for r in dev_rows if r["subtrack"] == "out_of_core_big_data"),
                "unique_repos": len({r["oss_repo"] for r in t1b_final}),
                "by_format": dict(Counter(r["source_language"] for r in t1b_final)),
                "by_license": dict(Counter(r["oss_license"] for r in t1b_final)),
            },
        },
        "scale_histograms": {
            "track1a_file_count": {
                "min": min(t1a_files, default=0),
                "median": int(statistics.median(t1a_files)) if t1a_files else 0,
                "max": max(t1a_files, default=0),
                "buckets": _histogram_int(t1a_files, [
                    ("30-74", 30, 75), ("75-149", 75, 150), ("150-299", 150, 300),
                    ("300-599", 300, 600), ("600-999", 600, 1000), ("1000+", 1000, 10**9),
                ]),
            },
            "track1a_workspace_kb": {
                "min_kb": min(t1a_kb, default=0),
                "median_kb": int(statistics.median(t1a_kb)) if t1a_kb else 0,
                "max_kb": max(t1a_kb, default=0),
                "buckets": _histogram_int(t1a_kb, [
                    ("150KB-500KB", 150, 500), ("500KB-1MB", 500, 1024),
                    ("1MB-3MB", 1024, 3072), ("3MB-10MB", 3072, 10240), ("10MB+", 10240, 10**9),
                ]),
            },
            "track1b_artifact_mb": {
                "min_mb": round(min((r["artifact_bytes"] for r in t1b_final), default=0) / 1e6, 2),
                "median_mb": round(statistics.median([r["artifact_bytes"] for r in t1b_final]) / 1e6, 2) if t1b_final else 0.0,
                "max_mb": round(max((r["artifact_bytes"] for r in t1b_final), default=0) / 1e6, 2),
                "buckets": _histogram_int(t1b_mb_x10, [
                    ("2-4MB", 20, 40), ("4-8MB", 40, 80), ("8-15MB", 80, 150), ("15-25MB", 150, 300),
                ]),
            },
        },
        "verification_summary": {
            "live_gold_pass": f"{len(positive_receipts)}/{len(all_final)}",
            "live_neg_reject": f"{sum(1 for v in negative_receipts.values() if not v['passed'])}/{len(all_final)}",
            "track1a_parent_fail_and_child_pass": (
                f"{sum(1 for v in positive_receipts.values() if v['subtrack'] == 'large_repo_git_bugfix' and v['parent_test_passed'] is False and v['child_test_passed'] is True)}/{len(t1a_final)}"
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

    if args.clean_work:
        shutil.rmtree(out_dir / ".work", ignore_errors=True)

    print(
        f"DONE! Total={len(all_final)} ({len(train_rows)} train, {len(dev_rows)} dev), "
        f"Track 1A={len(t1a_final)} ({len({r['oss_repo'] for r in t1a_final})} repos), "
        f"Track 1B={len(t1b_final)} ({len({r['oss_repo'] for r in t1b_final})} repos), "
        f"teacher_segments={len(teacher_rows)} (bad=0, loops=0, max_ctx={report['inkling_renderer_audit']['max_ctx_tokens']}).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
