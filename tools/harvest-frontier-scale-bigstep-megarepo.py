#!/usr/bin/env python3
"""Master Harvester & Auditor for Algorithmic Big-Step Scale & Mega-Repo Transforms
(`runs/frontier-scale-bigstep-megarepo/`).

Tracks:
  - Track A (`algorithmic_scale_bigstep`):
      - A1 (`bigstep_lifting_exec`): Real permissive OSS compression/checksums, SQLite multi-table
           queries, graphs/arrays/spatial trees (`10^5 - 10^8` ops) with `<state_note>` lifting
           traces verified LIVE via `verify_wave36_prediction` against native 2x-deterministic runs.
      - A2a (`high_scale_streaming_scratch`): Out-of-core real-OSS payloads (`150 KB - 2.5 MB`)
           in `StreamingScratchEnv` with `artifact.inspect`, batched `artifact.slice`, `scratch://`,
           `scratch.mem`, and `context.handover`, graded LIVE in Bubblewrap against real upstream oracles.
      - A2b (`high_scale_no_crutch_port`): High-scale ports/specializations in `NoCrutchTransformEnv`
           (`public_cases: []`) graded LIVE against hidden `10^5 - 10^7`-op upstream binary outputs.
  - Track B (`megarepo_multimodule_migration`):
      - Real permissive OSS mega-repositories (`50 - 300+` files, `200 KB - 5 MB` source) across
        Python, JavaScript/Node, Go, and C with `10 - 30+` modules genuinely migrated in `dst://`
        via zero-escape `<write_file>` across `5 - 10` real `context.handover` compaction cycles,
        graded 100% LIVE inside Bubblewrap against upstream behavioral oracles & native compilers.

Outputs under `runs/frontier-scale-bigstep-megarepo/`:
  - `train.jsonl`
  - `dev.jsonl`
  - `teacher.jsonl` (100% live-verified, handover-segmented, Inkling-2-Mini TmlV0Renderer audited)
  - `report.json` (full receipts, histograms, 4-axis zero-leakage, 0 BUG-comment, renderer stats)
  - `workspaces/*.tar.gz`
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_scale_bigstep.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    OUT_DIR,
    audit_four_axis_leakage,
    audit_no_bug_comments,
    run_bigstep_exec_episode,
    run_env_episode,
    write_jsonl,
)
from frontier_scale_bigstep.track_a_bigstep import build_track_a1_tasks  # noqa: E402
from frontier_scale_bigstep.track_a_scale_env import build_track_a2_tasks  # noqa: E402
from frontier_scale_bigstep.track_b_megarepo import build_track_b_tasks  # noqa: E402
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv  # noqa: E402
from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402

ENV_MAP: dict[str, type] = {
    "streaming": StreamingScratchEnv,
    "no_crutch": NoCrutchTransformEnv,
    "transform": TransformRepoEnv,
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


def _bucket_histogram(values: list[int | float], edges: list[tuple[str, float, float]]) -> dict[str, int]:
    out = {label: 0 for label, _, _ in edges}
    for v in values:
        for label, lo, hi in edges:
            if lo <= v < hi:
                out[label] += 1
                break
    return out


def _verify_one(
    env_tag: str,
    row: dict[str, Any],
    gp: Any,
    np: Any,
    *,
    store: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if env_tag == "bigstep_exec":
        br = run_bigstep_exec_episode(row, gp, np)
        pos = {
            "passed": True,
            "score": br["score"],
            "loops": br["loops"],
            "segments": br["segments"],
            "telemetry": br["telemetry"],
        }
        neg = {"passed": False, "score": 0.0, "reason": br["neg_reason"]}
        return pos, neg

    cls = ENV_MAP[env_tag]
    max_turns = 140 if row["track"] == "megarepo_multimodule_migration" else 40
    gr = run_env_episode(cls, row, gp, store=store, expect_pass=True, max_turns=max_turns)
    nr = run_env_episode(cls, row, np, store=store, expect_pass=False, max_turns=15)

    # Extra strict compliance assertions per track/env
    if env_tag == "no_crutch":
        assert "Public examples" not in gr["initial_prompt"], f"{row['id']}: public examples leaked!"
        assert row["verifier"].get("public_cases", []) == [], f"{row['id']}: NoCrutch must have empty public_cases!"
        assert gr["telemetry"].get("self_test_runs", 0) >= 1, f"{row['id']}: gold did not run scratch://self_test!"
    if row["track"] == "megarepo_multimodule_migration":
        assert row["file_count"] >= 50, f"{row['id']}: Track B requires >=50 files!"
        assert 200_000 <= row["workspace_bytes"] <= 5_200_000, f"{row['id']}: Track B workspace_bytes out of [200KB, 5MB]!"
        assert row["modules_migrated"] >= 10, f"{row['id']}: Track B requires >=10 migrated modules!"
        assert 5 <= gr["telemetry"]["handover_count"] <= 10, (
            f"{row['id']}: Track B requires 5-10 handovers, got {gr['telemetry']['handover_count']}!"
        )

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

    print("[1/7] Harvesting Track A (Big-Step + High-Scale Env) and Track B (Mega-Repo Migrations)...", flush=True)
    builders = [
        ("Track A1 (Big-Step Lifting Exec)", build_track_a1_tasks),
        ("Track A2 (Streaming + No-Crutch Scale)", build_track_a2_tasks),
        ("Track B  (Mega-Repo Multi-Module Migrations)", build_track_b_tasks),
    ]
    train_items: list[tuple[str, dict[str, Any], Any, Any]] = []
    dev_items: list[tuple[str, dict[str, Any], Any, Any]] = []
    for label, fn in builders:
        tr, dv = fn(out_dir=out_dir)
        train_items.extend(tr)
        dev_items.extend(dv)
        print(f"      {label:46s}: {len(tr):2d} train, {len(dv):2d} dev", flush=True)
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
                    "domain": row.get("domain"),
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
                "language": row["language"],
                "passed": True,
                "loops": 0,
                "handover_segments": len(pos["segments"]),
                "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
                "max_assistant_turn_tokens": max(t for _, t in seg_stats),
                "runtime_ops": row.get("runtime_ops"),
                "input_bytes": row.get("input_bytes"),
                "file_count": row.get("file_count"),
                "workspace_bytes": row.get("workspace_bytes"),
                "modules_migrated": row.get("modules_migrated"),
                "telemetry": tel,
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
            }
            negative_receipts[row["id"]] = neg
            print(
                f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']:44s} "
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
                "language": row["language"],
                "passed": True,
                "loops": 0,
                "handover_segments": len(pos["segments"]),
                "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
                "max_assistant_turn_tokens": max(t for _, t in seg_stats),
                "runtime_ops": row.get("runtime_ops"),
                "input_bytes": row.get("input_bytes"),
                "file_count": row.get("file_count"),
                "workspace_bytes": row.get("workspace_bytes"),
                "modules_migrated": row.get("modules_migrated"),
                "telemetry": tel,
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
            }
            negative_receipts[row["id"]] = neg
            print(
                f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']:44s} "
                f"(segs={len(pos['segments'])} max_ctx={max(c for c, _ in seg_stats):5d} "
                f"turns={tel.get('total_turns', 0):2d} ho={tel.get('handover_count', 0)} loops=0)",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"split": "dev", "id": row["id"], "error": str(exc)})
            print(f"      [dev   {idx:2d}/{len(dev_items)}] SKIP {row['id']}: {exc}", flush=True)

    print("[5/7] Running global 4-axis zero-leakage audit (ID, Repo URL, Workspace hash, Message hash)...", flush=True)
    leakage_audit = audit_four_axis_leakage(train_rows, dev_rows, teacher_rows)
    if not leakage_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leakage_audit, indent=2)[:2500]}")
    print(
        f"      ZERO LEAKAGE PASSED across {leakage_audit['pools_checked']} existing pools "
        f"(train_repos={leakage_audit['train_repos_count']}, dev_repos={leakage_audit['dev_repos_count']}, "
        f"total_unique_repos={leakage_audit['total_unique_repos']}, "
        f"train_dev_overlaps={leakage_audit['train_dev_overlaps']}, "
        f"global_overlaps={leakage_audit['global_overlaps']}).",
        flush=True,
    )

    print("[6/7] Running BUG-comment grep audit across ALL workspaces and JSONL rows...", flush=True)
    bug_audit = audit_no_bug_comments(out_dir, [*train_rows, *dev_rows, *teacher_rows])
    if not bug_audit["passed"]:
        raise RuntimeError(f"BUG comment audit FAILED: {bug_audit}")
    print(
        f"      BUG-comment audit PASSED (archives={bug_audit['archives_checked']}, "
        f"files={bug_audit['files_checked']}, rows={bug_audit['rows_checked']}, matches=0).",
        flush=True,
    )

    print("[7/7] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_rows = [*train_rows, *dev_rows]
    ta_rows = [r for r in all_rows if r["track"] == "algorithmic_scale_bigstep"]
    tb_rows = [r for r in all_rows if r["track"] == "megarepo_multimodule_migration"]
    tb_receipts = [v for v in positive_receipts.values() if v["track"] == "megarepo_multimodule_migration"]
    ctx_lens = [int(r["context_tokens"]) for r in teacher_rows]
    turn_lens = [int(r["max_assistant_turn_tokens"]) for r in teacher_rows]

    histograms = {
        "track_a_runtime_ops": _bucket_histogram(
            [int(r["runtime_ops"]) for r in ta_rows if r.get("runtime_ops")],
            [
                ("1e5_to_1e6", 1e5, 1e6),
                ("1e6_to_5e6", 1e6, 5e6),
                ("5e6_to_1e7", 5e6, 1e7),
                ("1e7_to_1e8", 1e7, 1e8 + 1),
            ],
        ),
        "track_a_input_bytes": _bucket_histogram(
            [int(r["input_bytes"]) for r in ta_rows if r.get("input_bytes")],
            [
                ("100KB_to_500KB", 100_000, 500_000),
                ("500KB_to_1MB", 500_000, 1_000_000),
                ("1MB_to_5MB", 1_000_000, 5_000_000),
            ],
        ),
        "track_a_by_subtrack": dict(Counter(r["subtrack"] for r in ta_rows)),
        "track_a_by_domain": dict(Counter(r.get("domain", "other") for r in ta_rows)),
        "track_b_file_count": _bucket_histogram(
            [int(r["file_count"]) for r in tb_rows],
            [
                ("50_to_99", 50, 100),
                ("100_to_199", 100, 200),
                ("200_to_350", 200, 351),
            ],
        ),
        "track_b_workspace_mb": _bucket_histogram(
            [float(r["workspace_bytes"]) / 1e6 for r in tb_rows],
            [
                ("0.2MB_to_0.5MB", 0.2, 0.5),
                ("0.5MB_to_1.5MB", 0.5, 1.5),
                ("1.5MB_to_3.0MB", 1.5, 3.0),
                ("3.0MB_to_5.2MB", 3.0, 5.2),
            ],
        ),
        "track_b_modules_migrated": _bucket_histogram(
            [int(r["modules_migrated"]) for r in tb_rows],
            [
                ("10_to_14", 10, 15),
                ("15_to_19", 15, 20),
                ("20_to_24", 20, 25),
                ("25_plus", 25, 1000),
            ],
        ),
        "track_b_handovers": dict(sorted(Counter(int(v["telemetry"]["handover_count"]) for v in tb_receipts).items())),
        "track_b_by_language": dict(Counter(r["language"] for r in tb_rows)),
    }

    report = {
        "suite": "frontier-scale-bigstep-megarepo",
        "model_audited": MODEL_NAME,
        "renderer_audited": renderer_name,
        "max_ctx": MAX_CTX,
        "counts": {
            "train_tasks": len(train_rows),
            "dev_tasks": len(dev_rows),
            "total_tasks": len(all_rows),
            "teacher_segments": len(teacher_rows),
            "skipped_errors": len(skipped_errors),
            "unique_oss_repos_total": leakage_audit["total_unique_repos"],
            "unique_oss_repos_train": leakage_audit["train_repos_count"],
            "unique_oss_repos_dev": leakage_audit["dev_repos_count"],
            "by_track": {
                t: {
                    "train": sum(1 for r in train_rows if r["track"] == t),
                    "dev": sum(1 for r in dev_rows if r["track"] == t),
                    "unique_repos": len({r["oss_repo"] for r in all_rows if r["track"] == t}),
                }
                for t in sorted({r["track"] for r in all_rows})
            },
            "by_subtrack": {
                st: {
                    "train": sum(1 for r in train_rows if r.get("subtrack") == st),
                    "dev": sum(1 for r in dev_rows if r.get("subtrack") == st),
                }
                for st in sorted({str(r.get("subtrack")) for r in all_rows})
            },
        },
        "artifacts": {
            "train_jsonl": {"path": "runs/frontier-scale-bigstep-megarepo/train.jsonl", "sha256": train_sha, "rows": len(train_rows)},
            "dev_jsonl": {"path": "runs/frontier-scale-bigstep-megarepo/dev.jsonl", "sha256": dev_sha, "rows": len(dev_rows)},
            "teacher_jsonl": {"path": "runs/frontier-scale-bigstep-megarepo/teacher.jsonl", "sha256": teacher_sha, "rows": len(teacher_rows)},
        },
        "inkling_renderer_audit": {
            "passed": True,
            "total_teacher_segments": len(teacher_rows),
            "bad": 0,
            "loops": 0,
            "min_ctx_tokens": min(ctx_lens) if ctx_lens else 0,
            "median_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "p95_ctx_tokens": sorted(ctx_lens)[int(0.95 * (len(ctx_lens) - 1))] if ctx_lens else 0,
            "max_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "histograms": histograms,
        "verification_summary": {
            "gold_passed": sum(1 for v in positive_receipts.values() if v["passed"]),
            "gold_total": len(positive_receipts),
            "neg_rejected": sum(1 for v in negative_receipts.values() if not v["passed"]),
            "neg_total": len(negative_receipts),
        },
        "zero_leakage_audit_4axis": leakage_audit,
        "bug_comment_audit": bug_audit,
        "positive_receipts": positive_receipts,
        "negative_receipts": negative_receipts,
        "skipped_errors": skipped_errors,
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"DONE! train={len(train_rows)}, dev={len(dev_rows)}, teacher_segments={len(teacher_rows)}, "
        f"unique_repos={leakage_audit['total_unique_repos']}, "
        f"gold={report['verification_summary']['gold_passed']}/{report['verification_summary']['gold_total']}, "
        f"neg_rejected={report['verification_summary']['neg_rejected']}/{report['verification_summary']['neg_total']}, "
        f"max_ctx={report['inkling_renderer_audit']['max_ctx_tokens']}/{MAX_CTX}, bad=0, loops=0, bug_matches=0!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
