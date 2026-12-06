#!/usr/bin/env python3
"""Master Harvester & Auditor for Frontier Realism v1 (`runs/frontier-realism-v1/`).

Harvests, live-verifies (100% gold PASS + 100% negative-control REJECT), and audits
all FIVE realism frontiers from strictly fresh, pinned-commit permissive real-OSS repos:

  1. Track 1 (`scale_large_repo_and_data`):
       - 1A: Large multi-file real-OSS repos (71-737 files, 0.7-22 MB) with real upstream
             multi-file `git` bug-fix commits (`parent` FAIL -> `child` PASS in Bubblewrap).
       - 1B: Mandatory out-of-core real-OSS data (4.1-9.6 MB under `src://data/`) in `StreamingScratchEnv`.
  2. Track 2 (`interaction_surface_live`):
       - 2A: Interactive streams & pipes (`tidwall/redcon`, `orangeduck/mpc`, `huandu/xstrings`, `tidwall/pretty`).
       - 2B: Concurrent reactive push/signals (`preactjs/signals`, `maverick-js/signals`) graded LIVE by
             `causal_concurrency_grader.py` + real upstream `go test -race` fixes (`lrita/cmap`, `tevino/abool`).
       - 2C: Messy/adversarial OS & network conditions (`cenkalti/backoff`, `bmatcuk/doublestar`,
             `rspeer/python-ftfy`, `jd/tenacity`).
  3. Track 3 (`opaque_stripped_binaries`):
       - Native x86-64 ELF (`gcc/g++ -O2 -static` + `strip --strip-all`) AND WASI WASM (`wasm-strip`),
         ZERO source files in `src://`, graded against real stripped upstream binaries in `NoCrutchTransformEnv`.
  4. Track 4 (`long_horizon_multi_handover`):
       - Genuine multi-phase 29-32 turn real-OSS multi-file migrations/pipelines with 4-5 `context.handover`
         resets + persistent `scratch://` & `scratch.mem` in `StreamingScratchEnv`.
  5. Track 5 (`no_crutch_self_verify`):
       - Real-OSS Go->Python tasks in `NoCrutchTransformEnv` (`public_cases: []`, withheld from prompt),
         graded against real upstream Go binaries with model-authored `scratch://self_test.py`.

Outputs under `runs/frontier-realism-v1/`:
  - `train.jsonl`
  - `dev.jsonl`
  - `teacher.jsonl` (100% live-verified, handover-segmented, Inkling-2-Mini renderer audited: bad=0, loops=0)
  - `report.json` (full provenance, pinned SHAs, licenses, telemetry, 4-axis leakage receipts, compliance audits)
  - `workspaces/*.tar.gz`
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_realism.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    OUT_DIR,
    audit_four_axis_leakage,
    audit_no_bug_comments,
    run_causal_dag_episode,
    run_env_episode,
    verify_stripped_binary_workspace,
    write_jsonl,
)
from frontier_realism.track1_scale import build_track1_tasks  # noqa: E402
from frontier_realism.track2_interaction import build_track2_tasks  # noqa: E402
from frontier_realism.track3_stripped import build_track3_tasks  # noqa: E402
from frontier_realism.track4_handover import build_track4_tasks  # noqa: E402
from frontier_realism.track5_no_crutch import build_track5_tasks  # noqa: E402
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
    gr = run_env_episode(cls, row, gp, store=store, expect_pass=True, max_turns=max_turns)
    nr = run_env_episode(cls, row, np, store=store, expect_pass=False, max_turns=15)

    # Extra compliance guards per env type
    if env_tag == "no_crutch":
        assert "Public examples" not in gr["initial_prompt"], f"{row['id']}: public examples leaked in prompt!"
        assert row["verifier"].get("public_cases", []) == [], f"{row['id']}: NoCrutch task must have empty public_cases!"
        assert gr["telemetry"].get("self_test_runs", 0) >= 1, f"{row['id']}: gold trajectory did not run scratch://self_test!"
    if row["track"] == "opaque_stripped_binaries":
        sa = verify_stripped_binary_workspace(row["verifier"]["workspace_tar_gz"])
        assert sa["passed"], f"{row['id']}: stripped binary audit failed: {sa}"
        assert sa["source_files_found"] == [], f"{row['id']}: source files found in stripped binary task!"
    if row["track"] == "long_horizon_multi_handover":
        assert gr["telemetry"]["handover_count"] >= 3, f"{row['id']}: expected >=3 handovers!"
        assert gr["telemetry"]["total_turns"] >= 25, f"{row['id']}: expected >=25 turns!"

    pos = {
        "passed": True,
        "score": gr["score"],
        "loops": gr["loops"],
        "segments": gr["segments"],
        "telemetry": gr["telemetry"],
    }
    neg = {"passed": False, "score": nr["score"], "reason": nr["reason"]}
    return pos, neg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/7] Harvesting all 5 realism tracks from pinned permissive OSS repos...", flush=True)
    builders = [
        ("Track 1 (Scale)", build_track1_tasks),
        ("Track 2 (Live Interaction)", build_track2_tasks),
        ("Track 3 (Stripped Binaries)", build_track3_tasks),
        ("Track 4 (Long-Horizon Multi-Handover)", build_track4_tasks),
        ("Track 5 (No-Crutch Self-Verify)", build_track5_tasks),
    ]
    train_items: list[tuple[str, dict[str, Any], Any, Any]] = []
    dev_items: list[tuple[str, dict[str, Any], Any, Any]] = []
    track_counts: dict[str, dict[str, int]] = {}
    for label, fn in builders:
        tr, dv = fn(out_dir=out_dir)
        train_items.extend(tr)
        dev_items.extend(dv)
        tname = tr[0][1]["track"] if tr else label
        track_counts[tname] = {"train": len(tr), "dev": len(dv)}
        print(f"      {label:40s}: {len(tr):2d} train, {len(dv):2d} dev", flush=True)

    print(f"      TOTAL harvested: {len(train_items)} train, {len(dev_items)} dev.", flush=True)

    print("[2/7] Loading Inkling-2-Mini tokenizer & TmlV0Renderer for max_ctx=65536 audit...", flush=True)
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

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}
    skipped_errors: list[dict[str, str]] = []

    print(f"[3/7] Live verification (gold PASS + negative control REJECT) of {len(train_items)} train tasks...", flush=True)
    for idx, (env_tag, row, gp, np) in enumerate(train_items, 1):
        try:
            pos, neg = _verify_one(env_tag, row, gp, np, store=store)
            if pos["loops"] != 0:
                raise RuntimeError(f"{row['id']}: expected loops=0, got {pos['loops']}")
            seg_stats = _audit_segments(row["id"], pos["segments"])
            tel = pos["telemetry"]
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
            train_rows.append(row)
            positive_receipts[row["id"]] = {
                "split": "train",
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "env_type": row["env_type"],
                "passed": True,
                "loops": 0,
                "handover_segments": len(pos["segments"]),
                "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
                "max_assistant_turn_tokens": max(t for _, t in seg_stats),
                "file_count": row.get("file_count"),
                "workspace_bytes": row.get("workspace_bytes"),
                "artifact_bytes": row.get("artifact_bytes"),
                "binary_bytes": row.get("binary_bytes"),
                "binary_kind": row.get("binary_kind"),
                "telemetry": tel,
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
            }
            negative_receipts[row["id"]] = neg
            print(
                f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']:42s} "
                f"(segs={len(pos['segments'])} max_ctx={max(c for c, _ in seg_stats):5d} "
                f"turns={tel.get('total_turns', 0):2d} ho={tel.get('handover_count', 0)} loops=0)",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"split": "train", "id": row["id"], "error": str(exc)})
            print(f"      [train {idx:2d}/{len(train_items)}] SKIP {row['id']}: {exc}", flush=True)

    print(f"[4/7] Live verification (gold PASS + negative control REJECT) of {len(dev_items)} held-out dev tasks...", flush=True)
    for idx, (env_tag, row, gp, np) in enumerate(dev_items, 1):
        try:
            pos, neg = _verify_one(env_tag, row, gp, np, store=store)
            if pos["loops"] != 0:
                raise RuntimeError(f"{row['id']}: expected loops=0, got {pos['loops']}")
            seg_stats = _audit_segments(row["id"], pos["segments"])
            tel = pos["telemetry"]
            dev_rows.append(row)
            positive_receipts[row["id"]] = {
                "split": "dev",
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "env_type": row["env_type"],
                "passed": True,
                "loops": 0,
                "handover_segments": len(pos["segments"]),
                "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
                "max_assistant_turn_tokens": max(t for _, t in seg_stats),
                "file_count": row.get("file_count"),
                "workspace_bytes": row.get("workspace_bytes"),
                "artifact_bytes": row.get("artifact_bytes"),
                "binary_bytes": row.get("binary_bytes"),
                "binary_kind": row.get("binary_kind"),
                "telemetry": tel,
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
            }
            negative_receipts[row["id"]] = neg
            print(
                f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']:42s} "
                f"(segs={len(pos['segments'])} max_ctx={max(c for c, _ in seg_stats):5d} "
                f"turns={tel.get('total_turns', 0):2d} ho={tel.get('handover_count', 0)} loops=0)",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"split": "dev", "id": row["id"], "error": str(exc)})
            print(f"      [dev   {idx:2d}/{len(dev_items)}] SKIP {row['id']}: {exc}", flush=True)

    if skipped_errors:
        print(f"      WARNING: {len(skipped_errors)} tasks skipped during live verify!", flush=True)

    print("[5/7] Running global 4-axis zero-leakage audit (ID, Repo URL, Workspace hash, Message hash)...", flush=True)
    leakage_audit = audit_four_axis_leakage(train_rows, dev_rows, teacher_rows)
    if not leakage_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leakage_audit, indent=2)[:2000]}")
    print(
        f"      ZERO LEAKAGE PASSED across {leakage_audit['pools_checked']} existing pools "
        f"(train_repos={leakage_audit['train_repos_count']}, dev_repos={leakage_audit['dev_repos_count']}, "
        f"train_dev_overlaps={leakage_audit['train_dev_overlaps']}, "
        f"global_overlaps={leakage_audit['global_overlaps']}).",
        flush=True,
    )

    print("[6/7] Running BUG-comment grep audit & stripped-binary audit across all workspaces...", flush=True)
    bug_audit = audit_no_bug_comments(out_dir)
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG comment audit FAILED: {bug_audit}")

    stripped_receipts: dict[str, Any] = {}
    for r in [*train_rows, *dev_rows]:
        if r["track"] == "opaque_stripped_binaries":
            stripped_receipts[r["id"]] = verify_stripped_binary_workspace(r["verifier"]["workspace_tar_gz"])
            assert stripped_receipts[r["id"]]["passed"]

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

    t1a_rows = [r for r in [*train_rows, *dev_rows] if r.get("subtrack") == "large_repo_git_bugfix"]
    t1b_rows = [r for r in [*train_rows, *dev_rows] if r.get("subtrack") == "out_of_core_big_data"]
    t4_receipts = [v for v in positive_receipts.values() if v["track"] == "long_horizon_multi_handover"]
    t5_receipts = [v for v in positive_receipts.values() if v["track"] == "no_crutch_self_verify"]

    report = {
        "suite": "frontier-realism-v1",
        "model_audited": MODEL_NAME,
        "renderer_audited": renderer_name,
        "max_ctx": MAX_CTX,
        "counts": {
            "train_tasks": len(train_rows),
            "dev_tasks": len(dev_rows),
            "total_tasks": len(train_rows) + len(dev_rows),
            "teacher_segments": len(teacher_rows),
            "skipped_errors": len(skipped_errors),
            "by_track": {
                t: {
                    "train": sum(1 for r in train_rows if r["track"] == t),
                    "dev": sum(1 for r in dev_rows if r["track"] == t),
                }
                for t in sorted({r["track"] for r in [*train_rows, *dev_rows]})
            },
        },
        "artifacts": {
            "train_jsonl": {"path": "runs/frontier-realism-v1/train.jsonl", "sha256": train_sha, "rows": len(train_rows)},
            "dev_jsonl": {"path": "runs/frontier-realism-v1/dev.jsonl", "sha256": dev_sha, "rows": len(dev_rows)},
            "teacher_jsonl": {"path": "runs/frontier-realism-v1/teacher.jsonl", "sha256": teacher_sha, "rows": len(teacher_rows)},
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
            "track1a_large_repos": {
                "count": len(t1a_rows),
                "min_files": min((r["file_count"] for r in t1a_rows), default=0),
                "max_files": max((r["file_count"] for r in t1a_rows), default=0),
                "min_kb": min((r["workspace_bytes"] // 1024 for r in t1a_rows), default=0),
                "max_kb": max((r["workspace_bytes"] // 1024 for r in t1a_rows), default=0),
            },
            "track1b_out_of_core_data": {
                "count": len(t1b_rows),
                "min_mb": round(min((r["artifact_bytes"] / 1e6 for r in t1b_rows), default=0.0), 2),
                "max_mb": round(max((r["artifact_bytes"] / 1e6 for r in t1b_rows), default=0.0), 2),
            },
            "track3_stripped_binaries": {
                "count": len(stripped_receipts),
                "elf_count": sum(1 for r in [*train_rows, *dev_rows] if r.get("binary_kind") == "elf"),
                "wasm_count": sum(1 for r in [*train_rows, *dev_rows] if r.get("binary_kind") == "wasm"),
                "all_stripped_confirmed": all(v["passed"] for v in stripped_receipts.values()),
                "source_files_found_total": sum(len(v["source_files_found"]) for v in stripped_receipts.values()),
            },
            "track4_long_horizon_handover": {
                "count": len(t4_receipts),
                "min_turns": min((v["telemetry"]["total_turns"] for v in t4_receipts), default=0),
                "max_turns": max((v["telemetry"]["total_turns"] for v in t4_receipts), default=0),
                "min_handovers": min((v["telemetry"]["handover_count"] for v in t4_receipts), default=0),
                "max_handovers": max((v["telemetry"]["handover_count"] for v in t4_receipts), default=0),
            },
            "track5_no_crutch_self_verify": {
                "count": len(t5_receipts),
                "all_public_cases_withheld": all(
                    r["verifier"].get("public_cases", []) == []
                    for r in [*train_rows, *dev_rows]
                    if r["track"] == "no_crutch_self_verify"
                ),
                "min_self_test_runs": min((v["telemetry"]["self_test_runs"] for v in t5_receipts), default=0),
                "max_self_test_runs": max((v["telemetry"]["self_test_runs"] for v in t5_receipts), default=0),
                "tasks_catching_initial_bug": sum(
                    1 for v in t5_receipts if v["telemetry"].get("self_test_failed_runs", 0) >= 1
                ),
            },
        },
        "verification_summary": {
            "gold_passed": sum(1 for v in positive_receipts.values() if v["passed"]),
            "gold_total": len(positive_receipts),
            "neg_rejected": sum(1 for v in negative_receipts.values() if not v["passed"]),
            "neg_total": len(negative_receipts),
        },
        "zero_leakage_audit_4axis": leakage_audit,
        "bug_comment_audit": bug_audit,
        "stripped_binary_receipts": stripped_receipts,
        "positive_receipts": positive_receipts,
        "negative_receipts": negative_receipts,
        "skipped_errors": skipped_errors,
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"DONE! train={len(train_rows)}, dev={len(dev_rows)}, teacher_segments={len(teacher_rows)}, "
        f"gold={report['verification_summary']['gold_passed']}/{report['verification_summary']['gold_total']}, "
        f"neg_rejected={report['verification_summary']['neg_rejected']}/{report['verification_summary']['neg_total']}, "
        f"max_ctx={report['inkling_renderer_audit']['max_ctx_tokens']}, bad=0, loops=0, bug_comments=0.",
        flush=True,
    )
    return 0 if (not skipped_errors and len(train_rows) >= 40 and len(dev_rows) >= 15) else 1


if __name__ == "__main__":
    raise SystemExit(main())
