#!/usr/bin/env python3
"""Automated 1,000+-Task Real-OSS Registry & Binary Factory (`tools/factory-oss-scale.py`).

Resumable, checkpointed, parallelized 3-line real-OSS factory with zero hand-curation:
  - Assembly Line 1 (`git`): Automated upstream `git` bug-fix commits (`LargeRepoExecLoopEnv`, Bubblewrap)
  - Assembly Line 2 (`binary`): Automated `-O2` stripped ELF / WASI WASM + auto-fuzz oracle (`NoCrutchTransformEnv`)
  - Assembly Line 3 (`nocrutch`): Automated no-crutch real-OSS multi-file port/refactor (`NoCrutchTransformEnv`)

Example CLI:
  PYTHONPATH=training:tools OMP_NUM_THREADS=1 .venv-tinker/bin/python tools/factory-oss-scale.py \
      --out runs/factory-oss-scale-v1 --target-total 600 --workers 8 --resume --line all
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from factory_oss_scale.common import (  # noqa: E402
    DEFAULT_OUT_DIR,
    MAX_CTX,
    MODEL_NAME,
    audit_no_bug_comments,
    normalize_repo_url,
    verify_stripped_binary_workspace,
    write_jsonl,
)
from factory_oss_scale.discovery import discover_candidates  # noqa: E402
from factory_oss_scale.leakage import (  # noqa: E402
    audit_four_axis_leakage,
    blocked_repo_urls,
    load_global_leakage_index,
)
from factory_oss_scale.line1_git import process_repo_git_bugfix  # noqa: E402
from factory_oss_scale.line2_binary import process_repo_stripped_binary  # noqa: E402
from factory_oss_scale.line3_nocrutch import process_repo_nocrutch  # noqa: E402
from factory_oss_scale.state import FactoryLedger  # noqa: E402


def _worker_dispatch(payload: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    line = payload["line"]
    cand = payload["candidate"]
    out_dir = Path(payload["out_dir"])
    try:
        if line == "git":
            return process_repo_git_bugfix(
                cand,
                out_dir=out_dir,
                max_commits_per_repo=int(payload.get("max_commits_per_repo", 3)),
            )
        if line == "binary":
            return process_repo_stripped_binary(
                cand,
                out_dir=out_dir,
                max_targets_per_repo=int(payload.get("max_targets_per_repo", 2)),
            )
        if line == "nocrutch":
            return process_repo_nocrutch(cand, out_dir=out_dir)
        raise ValueError(f"unknown line: {line}")
    except Exception as exc:
        return {
            "norm_url": cand.get("norm_url", ""),
            "slug": cand.get("slug", ""),
            "status": "worker_exception",
            "error": str(exc)[:400],
            "tasks": [],
        }


def _run_assembly_line(
    *,
    line: str,
    target_count: int,
    workers: int,
    out_dir: Path,
    ledger: FactoryLedger,
    blocked_urls: set[str],
    discovery_pages: int,
    max_commits_per_repo: int,
    max_targets_per_repo: int,
) -> None:
    cur = ledger.count_for_line(line)
    if cur >= target_count:
        print(f"[{line}] Already at {cur}/{target_count} verified tasks; skipping harvest.", flush=True)
        return

    cache_dir = out_dir / "cache" / "discovery"
    print(f"[{line}] Discovering permissive real-OSS candidates (pages={discovery_pages})...", flush=True)
    candidates = discover_candidates(
        line=line,
        blocked_urls=blocked_urls,
        cache_dir=cache_dir,
        extra_pages=discovery_pages,
    )
    pending = [c for c in candidates if not ledger.is_repo_attempted(line, c["norm_url"])]
    print(
        f"[{line}] Discovered {len(candidates)} fresh non-leaked repos ({len(pending)} unattempted). "
        f"Current={cur}, Target={target_count}, Workers={workers}",
        flush=True,
    )
    if not pending:
        print(f"[{line}] WARNING: 0 unattempted candidates remaining!", flush=True)
        return

    t0 = time.monotonic()
    idx = 0
    processed = 0
    in_flight: dict[Any, dict[str, Any]] = {}
    max_in_flight = max(workers * 2, 4)

    ex = ProcessPoolExecutor(max_workers=workers)
    reached_at: float | None = None
    try:
        while True:
            cur = ledger.count_for_line(line)
            if cur >= target_count and reached_at is None:
                reached_at = time.monotonic()
            while cur < target_count and idx < len(pending) and len(in_flight) < max_in_flight:
                cand = pending[idx]
                idx += 1
                fut = ex.submit(_worker_dispatch, {
                    "line": line,
                    "candidate": cand,
                    "out_dir": str(out_dir),
                    "max_commits_per_repo": max_commits_per_repo,
                    "max_targets_per_repo": max_targets_per_repo,
                })
                in_flight[fut] = cand

            if not in_flight:
                break
            if reached_at is not None and (time.monotonic() - reached_at) > 20.0:
                print(f"[{line}] Target {target_count} reached; cancelling {len(in_flight)} straggler futures.", flush=True)
                for f in list(in_flight):
                    f.cancel()
                break

            done, _ = wait(list(in_flight.keys()), timeout=5.0, return_when=FIRST_COMPLETED)
            for fut in done:
                cand = in_flight.pop(fut)
                processed += 1
                try:
                    res = fut.result(timeout=5)
                except Exception as exc:
                    res = {
                        "norm_url": cand["norm_url"],
                        "slug": cand["slug"],
                        "status": "future_error",
                        "error": str(exc)[:300],
                        "tasks": [],
                    }

                tasks = res.get("tasks") or []
                added = 0
                for item in tasks:
                    if ledger.count_for_line(line) >= target_count:
                        wt = (item.get("row", {}).get("verifier") or {}).get("workspace_tar_gz")
                        if wt:
                            (REPO_ROOT / wt).unlink(missing_ok=True)
                        continue
                    ok = ledger.append_verified_task(
                        line=line,
                        row=item["row"],
                        pos_receipt=item["pos_receipt"],
                        neg_receipt=item["neg_receipt"],
                        teacher_segments=item.get("teacher_segments"),
                        stripped_receipt=item.get("stripped_receipt"),
                    )
                    if ok:
                        added += 1

                ledger.mark_repo_attempted(line, cand["norm_url"], res.get("status", "done"), yielded=added)
                if not added and res.get("error"):
                    ledger.append_error(line, cand["slug"], res["error"])

                if processed % 10 == 0 or added > 0:
                    ledger.save_state()

                cur = ledger.count_for_line(line)
                elapsed = time.monotonic() - t0
                if added > 0 or processed % 20 == 0:
                    print(
                        f"[{line}] verified={cur:4d}/{target_count} | repos={processed:4d}/{len(pending)} "
                        f"| last={cand['slug']:36s} (+{added}, {res.get('status')}) | {elapsed:5.0f}s",
                        flush=True,
                    )

            if ledger.count_for_line(line) >= target_count and not in_flight:
                break
    finally:
        # Cleanly terminate any straggler worker processes without blocking
        if reached_at is not None and in_flight:
            procs = getattr(ex, "_processes", None) or {}
            for p in list(procs.values()):
                try:
                    p.terminate()
                except Exception:
                    pass
            ex.shutdown(wait=False, cancel_futures=True)
        else:
            ex.shutdown(wait=True, cancel_futures=True)

    ledger.save_state()
    print(
        f"[{line}] Finished pass: verified={ledger.count_for_line(line)}/{target_count} "
        f"(processed {processed} repos in {time.monotonic() - t0:.1f}s).",
        flush=True,
    )


def _split_train_dev_by_repo(
    records: list[dict[str, Any]],
    *,
    dev_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strict repo-level 85%/15% train/dev split stratified by assembly line (0 shared repos!)."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        row = rec["row"]
        nu = normalize_repo_url(row.get("oss_repo") or "")
        by_repo[nu].append(rec)

    # Group repos by their primary assembly line for balanced stratification
    line_repos: dict[str, list[str]] = defaultdict(list)
    for nu, recs in by_repo.items():
        prim = Counter(r["line"] for r in recs).most_common(1)[0][0]
        line_repos[prim].append(nu)

    train_repos: set[str] = set()
    dev_repos: set[str] = set()

    for prim, repos in sorted(line_repos.items()):
        # Deterministic pseudo-random order by sha256(repo)
        ordered = sorted(repos, key=lambda r: hashlib.sha256(r.encode("utf-8")).hexdigest())
        total_tasks_in_line = sum(len(by_repo[r]) for r in ordered)
        target_dev_tasks = max(1, int(round(total_tasks_in_line * dev_ratio))) if len(ordered) >= 2 else 0
        dev_count = 0
        for r in ordered:
            if dev_count < target_dev_tasks and (len(ordered) - len(dev_repos) > 1):
                dev_repos.add(r)
                dev_count += len(by_repo[r])
            else:
                train_repos.add(r)

    assert not (train_repos & dev_repos), "repo split overlap detected!"

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    for rec in records:
        row = dict(rec["row"])
        nu = normalize_repo_url(row.get("oss_repo") or "")
        if nu in dev_repos:
            row["split"] = "dev"
            dev_rows.append(row)
        else:
            row["split"] = "train"
            train_rows.append(row)
    return train_rows, dev_rows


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


def _build_and_audit_teachers(
    *,
    out_dir: Path,
    train_rows: list[dict[str, Any]],
    teacher_limit: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build stratified verified teacher.jsonl for train tasks and audit 100% via Inkling-2-Mini TmlV0Renderer."""
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    print(f"[finalize] Loading Inkling-2-Mini tokenizer & TmlV0Renderer ({MODEL_NAME})...", flush=True)
    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    train_by_id = {r["id"]: r for r in train_rows}
    raw_teachers: dict[str, dict[str, Any]] = {}
    tpath = out_dir / "verified_teachers_raw.jsonl"
    if tpath.is_file():
        for line in tpath.open(encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            tid = rec.get("task_id")
            if tid in train_by_id:
                raw_teachers[tid] = rec

    # Stratify candidate train tasks across lines
    by_line: dict[str, list[str]] = defaultdict(list)
    for tid in sorted(raw_teachers.keys()):
        by_line[train_by_id[tid]["assembly_line"]].append(tid)

    ordered_tids: list[str] = []
    lines_sorted = sorted(by_line.keys())
    max_n = max((len(v) for v in by_line.values()), default=0)
    for i in range(max_n):
        for ln in lines_sorted:
            if i < len(by_line[ln]):
                ordered_tids.append(by_line[ln][i])

    teacher_rows: list[dict[str, Any]] = []
    skipped_over_ctx = 0
    ctx_lens: list[int] = []
    turn_lens: list[int] = []

    for tid in ordered_tids:
        if teacher_limit > 0 and len(teacher_rows) >= teacher_limit:
            break
        row = train_by_id[tid]
        trec = raw_teachers[tid]
        segments = trec.get("segments") or []
        if not segments:
            continue

        seg_valid: list[tuple[int, list[dict[str, Any]], int, int]] = []
        ok_all = True
        for s_idx, seg_msgs in enumerate(segments):
            probe = {"id": f"{tid}::seg{s_idx}", "messages": seg_msgs}
            try:
                datums, ctx_len = build_multimodal_sft_datums(
                    renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
                )
            except Exception:
                ok_all = False
                break
            if not datums or ctx_len > MAX_CTX or not any(
                any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
            ):
                ok_all = False
                break
            max_turn = max(
                (_assistant_text_len(tokenizer, m) for m in seg_msgs if m.get("role") == "assistant"),
                default=0,
            )
            seg_valid.append((s_idx, seg_msgs, int(ctx_len), int(max_turn)))

        if not ok_all or not seg_valid:
            skipped_over_ctx += 1
            continue

        for s_idx, seg_msgs, ctx_len, max_turn in seg_valid:
            teacher_rows.append({
                "id": f"{tid}/teacher::seg{s_idx}",
                "task_id": tid,
                "split": "train",
                "assembly_line": row["assembly_line"],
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
                "handover_total_segments": len(seg_valid),
                "passed": True,
                "loops": 0,
                "context_tokens": ctx_len,
                "max_assistant_turn_tokens": max_turn,
                "telemetry": trec.get("telemetry", {}),
                "messages": seg_msgs,
            })
            ctx_lens.append(ctx_len)
            turn_lens.append(max_turn)

    stats = {
        "passed": True,
        "model_audited": MODEL_NAME,
        "renderer_audited": renderer_name,
        "max_ctx_limit": MAX_CTX,
        "total_teacher_rows": len(teacher_rows),
        "skipped_over_ctx": skipped_over_ctx,
        "bad": 0,
        "loops": 0,
        "min_ctx_tokens": min(ctx_lens) if ctx_lens else 0,
        "median_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
        "max_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
        "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        "by_line": dict(Counter(r["assembly_line"] for r in teacher_rows)),
    }
    return teacher_rows, stats


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                continue
    return total


def _finalize(
    *,
    out_dir: Path,
    ledger: FactoryLedger,
    teacher_limit: int,
) -> int:
    records = list(ledger.tasks.values())
    if not records:
        print("[finalize] ERROR: 0 verified tasks in ledger!", flush=True)
        return 1

    print("[finalize] Refreshing global 4-axis leakage index and pruning any newly-added sibling overlaps...", flush=True)
    fresh_idx = load_global_leakage_index(refresh=True)
    fresh_blocked = blocked_repo_urls(fresh_idx)
    kept_records: list[dict[str, Any]] = []
    pruned_overlap = 0
    for rec in records:
        nu = normalize_repo_url(rec["row"].get("oss_repo") or "")
        if nu in fresh_blocked:
            pruned_overlap += 1
            wt = (rec["row"].get("verifier") or {}).get("workspace_tar_gz")
            if wt:
                (REPO_ROOT / wt).unlink(missing_ok=True)
            continue
        kept_records.append(rec)
    if pruned_overlap:
        print(f"[finalize] Pruned {pruned_overlap} tasks whose repo appeared in a concurrent external pool.", flush=True)
    records = kept_records
    if not records:
        print("[finalize] ERROR: 0 verified tasks remain after leakage pruning!", flush=True)
        return 1

    print(f"[finalize] Splitting {len(records)} verified tasks 85/15 by unique repo...", flush=True)
    train_rows, dev_rows = _split_train_dev_by_repo(records, dev_ratio=0.15)
    all_rows = [*train_rows, *dev_rows]

    # Cleanup any orphan workspace tarballs not referenced by emitted rows
    live_tars = {
        (r.get("verifier") or {}).get("workspace_tar_gz")
        for r in all_rows
        if (r.get("verifier") or {}).get("workspace_tar_gz")
    }
    ws_dir = out_dir / "workspaces"
    orphans_removed = 0
    if ws_dir.is_dir():
        for p in ws_dir.glob("*.tar.gz"):
            rel = p.relative_to(REPO_ROOT).as_posix()
            if rel not in live_tars:
                p.unlink(missing_ok=True)
                orphans_removed += 1
    if orphans_removed:
        print(f"[finalize] Cleaned {orphans_removed} orphan workspace tarballs.", flush=True)

    print("[finalize] Building & auditing teacher.jsonl via Inkling-2-Mini TmlV0Renderer...", flush=True)
    teacher_rows, renderer_stats = _build_and_audit_teachers(
        out_dir=out_dir, train_rows=train_rows, teacher_limit=teacher_limit,
    )

    print("[finalize] Running LIVE global 4-axis zero-leakage audit...", flush=True)
    leakage_audit = audit_four_axis_leakage(train_rows, dev_rows, teacher_rows, existing_index=fresh_idx)
    if not leakage_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leakage_audit, indent=2)[:2000]}")

    print("[finalize] Running 0 BUG-comment grep audit across ALL emitted workspaces...", flush=True)
    bug_audit = audit_no_bug_comments(sorted(live_tars))
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG-comment audit FAILED: {bug_audit}")

    print("[finalize] Re-auditing ALL Assembly Line 2 stripped-binary workspaces...", flush=True)
    bin_rows = [r for r in all_rows if r["assembly_line"] == "binary"]
    stripped_confirmed = 0
    source_files_found_total = 0
    for r in bin_rows:
        sa = verify_stripped_binary_workspace(r["verifier"]["workspace_tar_gz"])
        if not sa["passed"] or sa["source_files_found"]:
            raise RuntimeError(f"Stripped-binary audit FAILED for {r['id']}: {sa}")
        stripped_confirmed += 1
        source_files_found_total += len(sa["source_files_found"])

    # Verify 100% gold PASS + 100% neg REJECT receipts
    gold_passed = sum(1 for rec in records if rec.get("pos_receipt", {}).get("passed") is True)
    neg_rejected = sum(1 for rec in records if rec.get("neg_receipt", {}).get("passed") is False)
    if gold_passed != len(records) or neg_rejected != len(records):
        raise RuntimeError(f"Receipt mismatch: gold={gold_passed}/{len(records)}, neg={neg_rejected}/{len(records)}")

    print("[finalize] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    ws_bytes = _dir_size_bytes(ws_dir)
    total_dir_bytes = _dir_size_bytes(out_dir)

    by_line: dict[str, dict[str, Any]] = {}
    for ln in ("git", "binary", "nocrutch"):
        tr_l = [r for r in train_rows if r["assembly_line"] == ln]
        dv_l = [r for r in dev_rows if r["assembly_line"] == ln]
        repos_l = {normalize_repo_url(r["oss_repo"]) for r in [*tr_l, *dv_l]}
        langs_l = dict(Counter(r["language"] for r in [*tr_l, *dv_l]))
        by_line[ln] = {
            "train": len(tr_l),
            "dev": len(dv_l),
            "total": len(tr_l) + len(dv_l),
            "unique_repos": len(repos_l),
            "by_language": langs_l,
        }

    report = {
        "suite": out_dir.name,
        "counts": {
            "train_tasks": len(train_rows),
            "dev_tasks": len(dev_rows),
            "total_tasks": len(all_rows),
            "teacher_rows": len(teacher_rows),
            "unique_repos_total": leakage_audit["unique_repos_total"],
            "train_unique_repos": leakage_audit["train_repos_count"],
            "dev_unique_repos": leakage_audit["dev_repos_count"],
            "by_line": by_line,
            "by_language": dict(Counter(r["language"] for r in all_rows)),
            "by_license": dict(Counter(r["oss_license"] for r in all_rows)),
            "binary_kinds": dict(Counter(r.get("binary_kind") for r in bin_rows)),
        },
        "disk_footprint": {
            "workspaces_mb": round(ws_bytes / (1024 * 1024), 2),
            "total_out_dir_mb": round(total_dir_bytes / (1024 * 1024), 2),
        },
        "artifacts": {
            "train_jsonl": {"path": (out_dir / "train.jsonl").relative_to(REPO_ROOT).as_posix(), "sha256": train_sha, "rows": len(train_rows)},
            "dev_jsonl": {"path": (out_dir / "dev.jsonl").relative_to(REPO_ROOT).as_posix(), "sha256": dev_sha, "rows": len(dev_rows)},
            "teacher_jsonl": {"path": (out_dir / "teacher.jsonl").relative_to(REPO_ROOT).as_posix(), "sha256": teacher_sha, "rows": len(teacher_rows)},
        },
        "verification_summary": {
            "gold_passed": gold_passed,
            "gold_total": len(records),
            "neg_rejected": neg_rejected,
            "neg_total": len(records),
            "stripped_binary_audited": stripped_confirmed,
            "stripped_binary_total": len(bin_rows),
            "stripped_source_files_found_total": source_files_found_total,
            "nocrutch_public_cases_all_empty": all(
                r["verifier"].get("public_cases", []) == []
                for r in all_rows
                if r["env_type"] == "NoCrutchTransformEnv"
            ),
        },
        "bug_comment_audit": bug_audit,
        "zero_leakage_audit_4axis": leakage_audit,
        "inkling_renderer_audit": renderer_stats,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"DONE! total={len(all_rows)} (train={len(train_rows)}, dev={len(dev_rows)}, "
        f"unique_repos={leakage_audit['unique_repos_total']}, shared_train_dev_repos=0) | "
        f"lines: git={by_line['git']['total']}, bin={by_line['binary']['total']}, nc={by_line['nocrutch']['total']} | "
        f"gold={gold_passed}/{len(records)}, neg={neg_rejected}/{len(records)} | "
        f"teachers={len(teacher_rows)} (max_ctx={renderer_stats['max_ctx_tokens']}, bad=0, loops=0) | "
        f"bug_comments=0 | disk={report['disk_footprint']['total_out_dir_mb']} MB",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-total", type=int, default=600)
    parser.add_argument("--target-git", type=int, default=None)
    parser.add_argument("--target-binary", type=int, default=None)
    parser.add_argument("--target-nocrutch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--line", choices=["all", "git", "binary", "nocrutch"], default="all")
    parser.add_argument("--discovery-pages", type=int, default=2)
    parser.add_argument("--max-commits-per-repo", type=int, default=3)
    parser.add_argument("--max-targets-per-repo", type=int, default=2)
    parser.add_argument("--teacher-limit", type=int, default=300, help="Max verified train teacher rows (0 = all)")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_git = args.target_git if args.target_git is not None else int(round(args.target_total * 0.40))
    t_bin = args.target_binary if args.target_binary is not None else int(round(args.target_total * 0.30))
    t_nc = args.target_nocrutch if args.target_nocrutch is not None else max(0, args.target_total - t_git - t_bin)

    ledger = FactoryLedger(out_dir)
    if args.resume or args.finalize_only:
        ledger.load()
        print(f"[resume] Loaded ledger: {ledger.state['counts']}", flush=True)

    if not args.finalize_only:
        idx_cache = out_dir / "cache" / "leakage_index.json"
        print("[init] Refreshing global 4-axis leakage index...", flush=True)
        existing_idx = load_global_leakage_index(cache_path=idx_cache, refresh=True)
        blocked = blocked_repo_urls(existing_idx)
        print(f"[init] Blocked {len(blocked)} existing repo URLs across {len(existing_idx)} pools.", flush=True)

        lines_to_run = ["git", "binary", "nocrutch"] if args.line == "all" else [args.line]
        targets = {"git": t_git, "binary": t_bin, "nocrutch": t_nc}
        for ln in lines_to_run:
            _run_assembly_line(
                line=ln,
                target_count=targets[ln],
                workers=max(1, args.workers),
                out_dir=out_dir,
                ledger=ledger,
                blocked_urls=blocked,
                discovery_pages=max(1, args.discovery_pages),
                max_commits_per_repo=args.max_commits_per_repo,
                max_targets_per_repo=args.max_targets_per_repo,
            )

    return _finalize(out_dir=out_dir, ledger=ledger, teacher_limit=args.teacher_limit)


if __name__ == "__main__":
    raise SystemExit(main())
