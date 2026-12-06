#!/usr/bin/env python3
"""Master Batch Miner, Parallel Live Verifier & Auditor for Frontier Realism v2 Systems.

Scales Tracks 2-5 from the 48-task seed (`frontier-realism-v1`) up to 160-200+ audit-proof,
100%-real-OSS tasks under `runs/frontier-realism-v2-systems/`:
  - Track 3 (`opaque_stripped_binaries`, target 45-55): WASI WASM + Native x86-64 ELF stripped binaries
  - Track 5 (`no_crutch_self_verify`, target 45-55): Go/Python/JS/C No-Crutch self-verification
  - Track 4 (`long_horizon_multi_handover`, target 35-45): 10-80 file Python/JS/Go/Ruby/C repos, 3-5 handovers
  - Track 2 (`interaction_surface_live`, target 35-45): 2A streams + 2B causal DAG & go test -race + 2C adversarial OS/HTTP
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

from frontier_realism_v2_systems.common import (  # noqa: E402
    LOCAL_TMP_DIR,
    MAX_CTX,
    MODEL_NAME,
    OUT_DIR,
    STAGE_DIR,
    audit_four_axis_leakage,
    audit_no_bug_comments,
    load_all_excluded_repo_urls,
    normalize_repo_url,
    run_causal_dag_episode,
    run_env_episode,
    verify_stripped_binary_workspace,
    write_jsonl,
)
from frontier_realism_v2_systems.github_miner import discover_all_pools  # noqa: E402
from frontier_realism_v2_systems.track2_interaction_miner import mine_track2_tasks  # noqa: E402
from frontier_realism_v2_systems.track3_stripped_miner import mine_track3_tasks  # noqa: E402
from frontier_realism_v2_systems.track4_handover_miner import mine_track4_tasks  # noqa: E402
from frontier_realism_v2_systems.track5_no_crutch_miner import mine_track5_tasks  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv  # noqa: E402
from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402

ENV_MAP: dict[str, type] = {
    "large_repo": LargeRepoExecLoopEnv,
    "streaming": StreamingScratchEnv,
    "transform": TransformRepoEnv,
    "no_crutch": NoCrutchTransformEnv,
}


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


def _verify_one(
    env_tag: str,
    row: dict[str, Any],
    gp: Any,
    np: Any,
    *,
    store: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if env_tag == "causal_dag":
        cr = run_causal_dag_episode(row, gp, np)
        pos = {
            "passed": True,
            "loops": cr["loops"],
            "segments": cr["segments"],
            "telemetry": cr["telemetry"],
            "commuted_passed": cr["commuted_passed"],
        }
        neg = {"passed": False, "reason": cr["neg_reason"]}
        return pos, neg

    cls = ENV_MAP[env_tag]
    max_turns = 65 if env_tag == "streaming" else 40
    ek = {"self_test_memory_mb": 16384} if env_tag == "no_crutch" else None
    gr = run_env_episode(cls, row, gp, store=store, expect_pass=True, max_turns=max_turns, env_kwargs=ek)
    nr = run_env_episode(cls, row, np, store=store, expect_pass=False, max_turns=15, env_kwargs=ek)

    if env_tag == "no_crutch":
        assert "Public examples" not in gr["initial_prompt"], f"{row['id']}: public examples leaked in prompt!"
        assert row["verifier"].get("public_cases", []) == [], f"{row['id']}: NoCrutch task must have empty public_cases!"
        assert gr["telemetry"].get("self_test_runs", 0) >= 1, f"{row['id']}: gold trajectory did not run scratch://self_test!"
        assert gr["telemetry"].get("self_test_passed_runs", 0) >= 1, f"{row['id']}: self_test never passed inside Bubblewrap!"
    if row["track"] == "opaque_stripped_binaries":
        sa = verify_stripped_binary_workspace(row["verifier"]["workspace_tar_gz"])
        assert sa["passed"], f"{row['id']}: stripped binary audit failed: {sa}"
        assert sa["source_files_found"] == [], f"{row['id']}: source files found in stripped binary task!"
    if row["track"] == "long_horizon_multi_handover":
        assert gr["telemetry"]["handover_count"] >= 3, f"{row['id']}: expected >=3 handovers, got {gr['telemetry']['handover_count']}!"
        assert gr["telemetry"]["total_turns"] >= 20, f"{row['id']}: expected >=20 turns, got {gr['telemetry']['total_turns']}!"

    pos = {
        "passed": True,
        "score": gr["score"],
        "loops": gr["loops"],
        "segments": gr["segments"],
        "telemetry": gr["telemetry"],
    }
    neg = {"passed": False, "score": nr["score"], "reason": nr["reason"]}
    return pos, neg


def _save_track_cache(track_key: str, tr: list[tuple], dv: list[tuple]) -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    p = STAGE_DIR / f"mined_{track_key}.json"
    p.write_text(json.dumps({"train": tr, "dev": dv}, ensure_ascii=False), encoding="utf-8")


def _load_track_cache(track_key: str) -> tuple[list[tuple], list[tuple]] | None:
    p = STAGE_DIR / f"mined_{track_key}.json"
    if not p.is_file():
        return None
    obj = json.loads(p.read_text(encoding="utf-8"))
    return [tuple(x) for x in obj["train"]], [tuple(x) for x in obj["dev"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--tracks", type=str, default="3,5,4,2", help="Comma-separated track numbers to mine/include")
    parser.add_argument("--reuse-cache", action="store_true", help="Reuse per-track mined stage cache when available")
    parser.add_argument("--verify-workers", type=int, default=8)
    parser.add_argument("--mine-workers", type=int, default=10)
    args = parser.parse_args()

    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"
    wanted_tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]

    print("[1/7] Loading discovered fresh permissive OSS repository pools...", flush=True)
    pools = discover_all_pools(force=False)
    used_repo_urls = load_all_excluded_repo_urls(exclude_self_dir=out_dir)
    print(f"      Global excluded repo URLs loaded: {len(used_repo_urls)}", flush=True)

    track_builders = {
        "3": ("Track 3 (Stripped Binaries)", "t3", mine_track3_tasks, 54),
        "5": ("Track 5 (No-Crutch Self-Verify)", "t5", mine_track5_tasks, 54),
        "4": ("Track 4 (Long-Horizon Multi-Handover)", "t4", mine_track4_tasks, 44),
        "2": ("Track 2 (Live Interaction Surface)", "t2", mine_track2_tasks, 44),
    }

    print("[2/7] Mining tracks in strict repo-disjoint sequence (parallel within each track)...", flush=True)
    train_items: list[tuple[str, dict[str, Any], Any, Any]] = []
    dev_items: list[tuple[str, dict[str, Any], Any, Any]] = []

    for tnum in wanted_tracks:
        label, tkey, fn, target_n = track_builders[tnum]
        cached = _load_track_cache(tkey) if args.reuse_cache else None
        if cached is not None:
            tr, dv = cached
            for it in [*tr, *dv]:
                used_repo_urls.add(normalize_repo_url(it[1]["oss_repo"]))
            print(f"      {label:42s}: REUSED cache ({len(tr)} train, {len(dv)} dev)", flush=True)
        else:
            tr, dv = fn(pools, used_repo_urls, out_dir=out_dir, target_total=target_n, max_workers=args.mine_workers)
            _save_track_cache(tkey, tr, dv)
            print(f"      {label:42s}: MINED ({len(tr)} train, {len(dv)} dev)", flush=True)
        train_items.extend(tr)
        dev_items.extend(dv)

    print(f"      TOTAL candidates mined: {len(train_items)} train + {len(dev_items)} dev = {len(train_items)+len(dev_items)}", flush=True)

    print("[3/7] Loading Inkling-2-Mini tokenizer & TmlV0Renderer for max_ctx=65536 audit...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"      Loaded renderer={renderer_name} for {MODEL_NAME}", flush=True)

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

    # Parallel Bubblewrap live verification (gold PASS + negative control REJECT)!
    all_work = [("train", i, it) for i, it in enumerate(train_items)] + [("dev", i, it) for i, it in enumerate(dev_items)]
    print(f"[4/7] Live Bubblewrap verification (gold PASS + neg REJECT) of {len(all_work)} tasks across {args.verify_workers} workers...", flush=True)

    verified_results: dict[tuple[str, int], dict[str, Any]] = {}
    skipped_errors: list[dict[str, str]] = []

    def _verify_worker(entry: tuple[str, int, tuple]) -> tuple[str, int, dict[str, Any] | None, str | None]:
        split_name, idx, (env_tag, row, gp, np) = entry
        try:
            pos, neg = _verify_one(env_tag, row, gp, np, store=store)
            if pos["loops"] != 0:
                raise RuntimeError(f"{row['id']}: expected loops=0, got {pos['loops']}")
            return split_name, idx, {"row": row, "pos": pos, "neg": neg}, None
        except Exception as exc:
            return split_name, idx, None, f"{row['id']}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.verify_workers) as pool:
        futs = [pool.submit(_verify_worker, e) for e in all_work]
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            done_cnt += 1
            split_name, idx, res, err = fut.result()
            if err is not None:
                skipped_errors.append({"split": split_name, "error": err})
                print(f"      [{done_cnt:3d}/{len(all_work)}] SKIP ({split_name}) {err[:180]}", flush=True)
            else:
                assert res is not None
                verified_results[(split_name, idx)] = res
                row = res["row"]
                tel = res["pos"]["telemetry"]
                print(
                    f"      [{done_cnt:3d}/{len(all_work)}] PASS ({split_name:5s}) {row['id']:44s} "
                    f"(segs={len(res['pos']['segments'])} turns={tel.get('total_turns', 0):2d} "
                    f"ho={tel.get('handover_count', 0)} st={tel.get('self_test_runs', 0)}/{tel.get('self_test_failed_runs', 0)}f)",
                    flush=True,
                )

    # Inkling-2-Mini renderer audit (sequential over fast local tokenizer so renderer state is thread-safe!)
    print(f"[5/7] Auditing 100% of verified teacher segments on Inkling-2-Mini ({renderer_name}, max_ctx={MAX_CTX})...", flush=True)
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}

    for split_name, idx, _ in all_work:
        res = verified_results.get((split_name, idx))
        if res is None:
            continue
        row = res["row"]
        pos = res["pos"]
        neg = res["neg"]
        try:
            seg_stats = _audit_segments(row["id"], pos["segments"])
        except Exception as exc:
            skipped_errors.append({"split": split_name, "error": f"{row['id']}: renderer_audit: {exc}"})
            print(f"      [renderer SKIP] {row['id']}: {exc}", flush=True)
            continue

        tel = pos["telemetry"]
        if split_name == "train":
            train_rows.append(row)
            for s_idx, (seg_msgs, (ctx_len, max_turn)) in enumerate(zip(pos["segments"], seg_stats)):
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
                    "handover_total_segments": len(pos["segments"]),
                    "passed": True,
                    "loops": 0,
                    "context_tokens": ctx_len,
                    "max_assistant_turn_tokens": max_turn,
                    "telemetry": tel,
                    "messages": seg_msgs,
                })
        else:
            dev_rows.append(row)

        positive_receipts[row["id"]] = {
            "split": split_name,
            "track": row["track"],
            "subtrack": row.get("subtrack"),
            "env_type": row["env_type"],
            "language": row["language"],
            "passed": True,
            "loops": 0,
            "handover_segments": len(pos["segments"]),
            "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
            "max_assistant_turn_tokens": max(t for _, t in seg_stats),
            "file_count": row.get("file_count"),
            "workspace_bytes": row.get("workspace_bytes"),
            "binary_bytes": row.get("binary_bytes"),
            "binary_kind": row.get("binary_kind"),
            "telemetry": tel,
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
        }
        negative_receipts[row["id"]] = neg

    # Prune any unreferenced workspace archives left by skipped candidates before BUG audit
    referenced_tars = {
        Path(r["verifier"]["workspace_tar_gz"]).name
        for r in [*train_rows, *dev_rows]
        if r.get("verifier", {}).get("workspace_tar_gz")
    }
    ws_dir = out_dir / "workspaces"
    if ws_dir.is_dir():
        for p in list(ws_dir.glob("*.tar.gz")):
            if p.name not in referenced_tars:
                p.unlink(missing_ok=True)

    print("[6/7] Running global 4-axis zero-leakage, BUG-comment, and stripped-binary audits...", flush=True)
    leakage_audit = audit_four_axis_leakage(train_rows, dev_rows, teacher_rows, exclude_self_dir=out_dir)
    if not leakage_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leakage_audit, indent=2)[:2000]}")

    bug_audit = audit_no_bug_comments(out_dir)
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG comment audit FAILED: {bug_audit}")

    stripped_receipts: dict[str, Any] = {}
    for r in [*train_rows, *dev_rows]:
        if r["track"] == "opaque_stripped_binaries":
            sr = verify_stripped_binary_workspace(r["verifier"]["workspace_tar_gz"])
            assert sr["passed"] and sr["source_files_found"] == []
            stripped_receipts[r["id"]] = sr

    print(
        f"      ZERO LEAKAGE PASSED across {leakage_audit['pools_checked']} existing pools "
        f"(train_repos={leakage_audit['train_repos_count']}, dev_repos={leakage_audit['dev_repos_count']}, "
        f"train_dev_overlaps={leakage_audit['train_dev_overlaps']}, global_overlaps={leakage_audit['global_overlaps']}).",
        flush=True,
    )
    print(
        f"      BUG-comment audit PASSED (archives={bug_audit['archives_checked']}, "
        f"files={bug_audit['files_checked']}, matches=0); "
        f"stripped-binary audit PASSED ({len(stripped_receipts)}/{len(stripped_receipts)} stripped, 0 source files).",
        flush=True,
    )

    print("[7/7] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    ctx_lens = [int(r["context_tokens"]) for r in teacher_rows]
    turn_lens = [int(r["max_assistant_turn_tokens"]) for r in teacher_rows]
    all_rows = [*train_rows, *dev_rows]

    t2_rows = [r for r in all_rows if r["track"] == "interaction_surface_live"]
    t3_rows = [r for r in all_rows if r["track"] == "opaque_stripped_binaries"]
    t4_receipts = [v for v in positive_receipts.values() if v["track"] == "long_horizon_multi_handover"]
    t5_receipts = [v for v in positive_receipts.values() if v["track"] == "no_crutch_self_verify"]
    t3_receipts = [v for v in positive_receipts.values() if v["track"] == "opaque_stripped_binaries"]

    report = {
        "suite": "frontier-realism-v2-systems",
        "model_audited": MODEL_NAME,
        "renderer_audited": renderer_name,
        "max_ctx": MAX_CTX,
        "counts": {
            "train_tasks": len(train_rows),
            "dev_tasks": len(dev_rows),
            "total_tasks": len(all_rows),
            "unique_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in all_rows}),
            "teacher_segments": len(teacher_rows),
            "skipped_errors": len(skipped_errors),
            "by_track": {
                t: {
                    "train": sum(1 for r in train_rows if r["track"] == t),
                    "dev": sum(1 for r in dev_rows if r["track"] == t),
                    "total": sum(1 for r in all_rows if r["track"] == t),
                }
                for t in sorted({r["track"] for r in all_rows})
            },
            "by_subtrack": {
                st: sum(1 for r in all_rows if r.get("subtrack") == st)
                for st in sorted({str(r.get("subtrack")) for r in all_rows})
            },
            "by_language": {
                lg: sum(1 for r in all_rows if r.get("language") == lg)
                for lg in sorted({str(r.get("language")) for r in all_rows})
            },
        },
        "artifacts": {
            "train_jsonl": {"path": "runs/frontier-realism-v2-systems/train.jsonl", "sha256": train_sha, "rows": len(train_rows)},
            "dev_jsonl": {"path": "runs/frontier-realism-v2-systems/dev.jsonl", "sha256": dev_sha, "rows": len(dev_rows)},
            "teacher_jsonl": {"path": "runs/frontier-realism-v2-systems/teacher.jsonl", "sha256": teacher_sha, "rows": len(teacher_rows)},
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
        "telemetry_highlights": {
            "track2_live_interaction": {
                "count": len(t2_rows),
                "by_subtrack": {
                    st: sum(1 for r in t2_rows if r.get("subtrack") == st)
                    for st in sorted({str(r.get("subtrack")) for r in t2_rows})
                },
            },
            "track3_stripped_binaries": {
                "count": len(t3_rows),
                "elf_count": sum(1 for r in t3_rows if r.get("binary_kind") == "elf"),
                "wasm_count": sum(1 for r in t3_rows if r.get("binary_kind") == "wasm"),
                "all_stripped_confirmed": all(v["passed"] for v in stripped_receipts.values()),
                "source_files_found_total": sum(len(v["source_files_found"]) for v in stripped_receipts.values()),
                "tasks_catching_initial_bug": sum(1 for v in t3_receipts if v["telemetry"].get("self_test_failed_runs", 0) >= 1),
            },
            "track4_long_horizon_handover": {
                "count": len(t4_receipts),
                "min_turns": min((v["telemetry"].get("total_turns", 0) for v in t4_receipts), default=0),
                "max_turns": max((v["telemetry"].get("total_turns", 0) for v in t4_receipts), default=0),
                "min_handovers": min((v["telemetry"].get("handover_count", 0) for v in t4_receipts), default=0),
                "max_handovers": max((v["telemetry"].get("handover_count", 0) for v in t4_receipts), default=0),
                "min_files": min((v.get("file_count") or 0 for v in t4_receipts), default=0),
                "max_files": max((v.get("file_count") or 0 for v in t4_receipts), default=0),
                "by_language": {
                    lg: sum(1 for v in t4_receipts if v.get("language") == lg)
                    for lg in sorted({str(v.get("language")) for v in t4_receipts})
                },
            },
            "track5_no_crutch_self_verify": {
                "count": len(t5_receipts),
                "all_public_cases_withheld": all(
                    r["verifier"].get("public_cases", []) == [] for r in all_rows if r["track"] == "no_crutch_self_verify"
                ),
                "min_self_test_runs": min((v["telemetry"].get("self_test_runs", 0) for v in t5_receipts), default=0),
                "max_self_test_runs": max((v["telemetry"].get("self_test_runs", 0) for v in t5_receipts), default=0),
                "tasks_catching_initial_bug": sum(1 for v in t5_receipts if v["telemetry"].get("self_test_failed_runs", 0) >= 1),
                "by_language": {
                    lg: sum(1 for v in t5_receipts if v.get("language") == lg)
                    for lg in sorted({str(v.get("language")) for v in t5_receipts})
                },
            },
        },
        "verification_summary": {
            "gold_passed": len(positive_receipts),
            "gold_total": len(all_rows),
            "neg_rejected": sum(1 for v in negative_receipts.values() if not v["passed"]),
            "neg_total": len(all_rows),
        },
        "zero_leakage_audit_4axis": leakage_audit,
        "bug_comment_audit": bug_audit,
        "stripped_binary_audit": stripped_receipts,
        "positive_receipts": positive_receipts,
        "negative_receipts": negative_receipts,
        "skipped_errors": skipped_errors,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Clean up temporary working dir inside out_dir
    shutil.rmtree(LOCAL_TMP_DIR, ignore_errors=True)

    print("\n=== FRONTIER REALISM V2 SYSTEMS COMPLETE ===", flush=True)
    print(json.dumps({
        "counts": report["counts"],
        "verification_summary": report["verification_summary"],
        "inkling_renderer_audit": report["inkling_renderer_audit"],
        "telemetry_highlights": report["telemetry_highlights"],
        "bug_comment_audit": report["bug_comment_audit"],
        "zero_leakage_passed": leakage_audit["passed"],
        "pools_checked": leakage_audit["pools_checked"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
