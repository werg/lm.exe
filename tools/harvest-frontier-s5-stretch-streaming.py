#!/usr/bin/env python3
"""Harvest Section 5 Stretch Frontier: Out-of-Core Streaming, Differential Self-Healing & Large Stateful Migrations.

Produces under ``runs/frontier-s5-stretch-streaming/``:
  - ``train.jsonl``: 33 interactive ``StreamingScratchEnv`` / ``TransformRepoEnv`` (``repo_transform_cli``)
    tasks across 3 moonshot tracks:
      1. ``out_of_core_streaming`` (11 train: 5 A1 streaming-execution + 6 A2 streaming-code synthesis)
      2. ``autonomous_diff_fuzz_self_heal`` (11 train: Python, JS, C, Go real-OSS differential repair)
      3. ``multistage_arch_migration_large_stateful`` (11 train: 6 C1 10-42 file stateful transpile +
         5 C2 12-25 module stateful ``lm.pseudo/1`` IR)
  - ``dev.jsonl``: 9 strictly disjoint held-out interactive tasks (3 per track) from wholly held-out
    permissive real-OSS repositories (0 repo overlap & 0 ID overlap with train or any prior pool).
  - ``teacher.jsonl``: Live Bubblewrap-verified multi-turn trajectories (segmented cleanly across
    ``context.handover`` windows), actively demonstrating ``artifact.inspect``, cursor-based batched
    ``artifact.slice``, ``scratch://`` files, ``scratch.mem``, ``context.handover``, and batched
    ``repo.read`` / ``repo.edit`` (with ``copy_from`` & ``json_content``), audited with
    ``build_multimodal_sft_datums(max_ctx=65536)`` -> ``bad=0``, ``loops=0``!
  - ``report.json``: Complete provenance, permissive licenses, positive & negative Bubblewrap receipts
    for EVERY SINGLE train & dev task, streaming telemetry aggregates, zero-leakage audit against ALL
    existing pools, and SFT token distributions.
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

from frontier_s5_stretch.common import (  # noqa: E402
    MAX_CTX,
    MODEL_NAME,
    OUT_DIR,
    load_all_leakage_pools,
    run_streaming_teacher_episode,
    write_jsonl,
)
from frontier_s5_stretch.track_a_streaming import build_track_a_tasks  # noqa: E402
from frontier_s5_stretch.track_b_diff_fuzz import build_track_b_tasks  # noqa: E402
from frontier_s5_stretch.track_c_arch_migration import build_track_c_tasks  # noqa: E402

TRACKS = (
    "out_of_core_streaming",
    "autonomous_diff_fuzz_self_heal",
    "multistage_arch_migration_large_stateful",
)


def _collect_repos(items: list[tuple[dict[str, Any], Any, Any]]) -> set[str]:
    repos: set[str] = set()
    for row, _, _ in items:
        for p in row.get("provenance", []):
            if p.get("repo"):
                repos.add(str(p["repo"]).rstrip("/"))
    return repos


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir: Path = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = out_dir / "repo-artifacts"

    print("[1/6] Harvesting real permissive OSS tasks across Tracks A, B, and C...", flush=True)
    ta_train, ta_dev = build_track_a_tasks(out_dir=out_dir)
    tb_train, tb_dev = build_track_b_tasks(out_dir=out_dir)
    tc_train, tc_dev = build_track_c_tasks(out_dir=out_dir)

    train_items = [*ta_train, *tb_train, *tc_train]
    dev_items = [*ta_dev, *tb_dev, *tc_dev]
    print(
        f"      Harvested {len(train_items)} train "
        f"(A={len(ta_train)}, B={len(tb_train)}, C={len(tc_train)}) and "
        f"{len(dev_items)} dev (A={len(ta_dev)}, B={len(tb_dev)}, C={len(tc_dev)}).",
        flush=True,
    )

    print("[2/6] Running strict zero-leakage & train/dev OSS repo-disjointness audit...", flush=True)
    train_ids = {r["id"] for r, _, _ in train_items}
    dev_ids = {r["id"] for r, _, _ in dev_items}
    assert len(train_ids) == len(train_items), "Duplicate IDs in train_items"
    assert len(dev_ids) == len(dev_items), "Duplicate IDs in dev_items"
    assert not (train_ids & dev_ids), f"Train/dev ID overlap: {train_ids & dev_ids}"

    train_repos = _collect_repos(train_items)
    dev_repos = _collect_repos(dev_items)
    repo_overlap = train_repos & dev_repos
    assert not repo_overlap, f"Train/dev OSS repo overlap: {repo_overlap}"

    leakage_pools = load_all_leakage_pools()
    all_new_ids = train_ids | dev_ids
    leakage_report: dict[str, Any] = {}
    for pname, pids in sorted(leakage_pools.items()):
        ov = sorted(all_new_ids & pids)
        assert not ov, f"Overlap with {pname}: {ov[:5]}"
        leakage_report[pname] = {"checked_ids": len(pids), "overlap": 0}

    print(
        f"      ZERO leakage confirmed: 0 train/dev ID overlap, 0 train/dev repo overlap "
        f"({len(train_repos)} train repos vs {len(dev_repos)} held-out dev repos), "
        f"0 overlap across {len(leakage_pools)} existing benchmark/train pools "
        f"({sum(len(v) for v in leakage_pools.values()):,} IDs checked).",
        flush=True,
    )

    print("[3/6] Loading Inkling-2-Mini tokenizer & renderer for max_ctx=65536 SFT datum audit...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tokenizer)

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    positive_receipts: dict[str, Any] = {}
    negative_receipts: dict[str, Any] = {}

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
                raise RuntimeError(f"{task_id} seg{s_idx}: failed SFT datum / max_ctx={MAX_CTX} audit (ctx_len={ctx_len})")
            max_turn = max(
                (_assistant_text_len(tokenizer, m) for m in seg_msgs if m.get("role") == "assistant"),
                default=0,
            )
            stats.append((int(ctx_len), int(max_turn)))
        return stats

    print("[4/6] Live Bubblewrap verification of ALL 33 train tasks + building teacher.jsonl...", flush=True)
    for idx, (row, plan, _neg) in enumerate(train_items, 1):
        rec = run_streaming_teacher_episode(row, plan, store=store, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
        seg_stats = _audit_segments(row["id"], rec["segments"])
        tel = rec["telemetry"]

        for s_idx, (seg_msgs, (ctx_len, max_turn)) in enumerate(zip(rec["segments"], seg_stats)):
            teacher_rows.append({
                "id": f"{row['id']}/teacher::seg{s_idx}",
                "task_id": row["id"],
                "split": "train",
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "operator": row["operator"],
                "engine_family": row["engine_family"],
                "lineage": row["lineage"],
                "language": row["language"],
                "source_language": row["source_language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "provenance": row["provenance"],
                "view": "interactive_streaming_scratch",
                "handover_segment": s_idx,
                "handover_total_segments": len(rec["segments"]),
                "passed": True,
                "loops": 0,
                "context_tokens": ctx_len,
                "max_assistant_turn_tokens": max_turn,
                "telemetry": tel,
                "artifact_id": rec["artifact"]["artifact_id"],
                "messages": seg_msgs,
            })

        train_rows.append(row)
        positive_receipts[row["id"]] = {
            "split": "train",
            "track": row["track"],
            "subtrack": row.get("subtrack"),
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "source_language": row["source_language"],
            "language": row["language"],
            "passed": rec["passed"],
            "public_passed": rec["public_passed"],
            "loops": rec["loops"],
            "verified_cases": rec["verified_cases"],
            "handover_segments": len(rec["segments"]),
            "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
            "max_assistant_turn_tokens": max(t for _, t in seg_stats),
            "telemetry": tel,
            "artifact_bytes": row.get("artifact_bytes"),
            "source_module_count": row.get("source_module_count"),
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
        }
        print(
            f"      [train {idx:2d}/{len(train_items)}] PASS {row['id']:38s} "
            f"(segs={len(rec['segments'])} max_ctx={max(c for c, _ in seg_stats):5d} "
            f"sl={tel['artifact_slices']} sw={tel['scratch_writes']} sr={tel['scratch_reads']} "
            f"sm={tel['scratch_mem_calls']} ho={tel['handover_count']} bat={tel['parallel_batch_calls']})",
            flush=True,
        )

    print("[5/6] Live Bubblewrap verification of ALL 9 held-out dev tasks...", flush=True)
    for idx, (row, plan, _neg) in enumerate(dev_items, 1):
        rec = run_streaming_teacher_episode(row, plan, store=store, expect_pass=True)
        if rec["loops"] != 0:
            raise RuntimeError(f"{row['id']}: expected loops=0, got {rec['loops']}")
        seg_stats = _audit_segments(row["id"], rec["segments"])
        tel = rec["telemetry"]
        dev_rows.append(row)
        positive_receipts[row["id"]] = {
            "split": "dev",
            "track": row["track"],
            "subtrack": row.get("subtrack"),
            "operator": row["operator"],
            "engine_family": row["engine_family"],
            "source_language": row["source_language"],
            "language": row["language"],
            "passed": rec["passed"],
            "public_passed": rec["public_passed"],
            "loops": rec["loops"],
            "verified_cases": rec["verified_cases"],
            "handover_segments": len(rec["segments"]),
            "max_segment_ctx_tokens": max(c for c, _ in seg_stats),
            "max_assistant_turn_tokens": max(t for _, t in seg_stats),
            "telemetry": tel,
            "artifact_bytes": row.get("artifact_bytes"),
            "source_module_count": row.get("source_module_count"),
            "oss_repo": row["oss_repo"],
            "oss_commit": row["oss_commit"],
            "oss_license": row["oss_license"],
        }
        print(
            f"      [dev   {idx:2d}/{len(dev_items)}] PASS {row['id']:38s} "
            f"(segs={len(rec['segments'])} max_ctx={max(c for c, _ in seg_stats):5d} "
            f"sl={tel['artifact_slices']} sw={tel['scratch_writes']} sr={tel['scratch_reads']} "
            f"sm={tel['scratch_mem_calls']} ho={tel['handover_count']} bat={tel['parallel_batch_calls']})",
            flush=True,
        )

    print("[6/6] Live Bubblewrap negative-control verification on EVERY SINGLE train & dev task (42/42 MUST fail)...", flush=True)
    all_items = [*train_items, *dev_items]
    for idx, (row, _plan, neg) in enumerate(all_items, 1):
        nrec = run_streaming_teacher_episode(row, neg, store=store, expect_pass=False)
        negative_receipts[row["id"]] = {
            "split": row["split"],
            "track": row["track"],
            "passed": nrec["passed"],
            "final_reason": nrec["final_reason"],
        }
        print(
            f"      [neg   {idx:2d}/{len(all_items)}] REJECTED {row['id']:38s} "
            f"(reason={str(nrec['final_reason'])[:60]})",
            flush=True,
        )

    assert len(negative_receipts) == len(all_items)
    assert all(not r["passed"] for r in negative_receipts.values())

    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_ctx = [r["context_tokens"] for r in teacher_rows]
    all_turn = [r["max_assistant_turn_tokens"] for r in teacher_rows]

    # Aggregate streaming & scratch telemetry across all 42 tasks
    all_tels = [r["telemetry"] for r in positive_receipts.values()]
    telemetry_summary = {
        "total_artifact_inspects": sum(t["artifact_inspects"] for t in all_tels),
        "total_artifact_slices": sum(t["artifact_slices"] for t in all_tels),
        "total_artifact_slice_items": sum(t["artifact_slice_items"] for t in all_tels),
        "total_artifact_slice_bytes": sum(t["artifact_slice_bytes"] for t in all_tels),
        "total_scratch_writes": sum(t["scratch_writes"] for t in all_tels),
        "total_scratch_reads": sum(t["scratch_reads"] for t in all_tels),
        "total_scratch_mem_calls": sum(t["scratch_mem_calls"] for t in all_tels),
        "total_handovers": sum(t["handover_count"] for t in all_tels),
        "total_parallel_batch_calls": sum(t["parallel_batch_calls"] for t in all_tels),
        "tasks_with_scratch_files": sum(1 for t in all_tels if t["scratch_writes"] >= 1 and t["scratch_reads"] >= 1),
        "tasks_with_scratch_mem": sum(1 for t in all_tels if t["scratch_mem_calls"] >= 1),
        "tasks_with_handover": sum(1 for t in all_tels if t["handover_count"] >= 1),
        "tasks_with_parallel_batch": sum(1 for t in all_tels if t["parallel_batch_calls"] >= 1),
        "track_a_artifact_bytes_min": min(r["artifact_bytes"] for r in [*train_rows, *dev_rows] if r["track"] == TRACKS[0]),
        "track_a_artifact_bytes_max": max(r["artifact_bytes"] for r in [*train_rows, *dev_rows] if r["track"] == TRACKS[0]),
        "track_c_module_count_min": min(r["source_module_count"] for r in [*train_rows, *dev_rows] if r["track"] == TRACKS[2]),
        "track_c_module_count_max": max(r["source_module_count"] for r in [*train_rows, *dev_rows] if r["track"] == TRACKS[2]),
    }

    prov_table: dict[str, dict[str, Any]] = {}
    for row in [*train_rows, *dev_rows]:
        for p in row["provenance"]:
            repo = p["repo"]
            entry = prov_table.setdefault(
                repo,
                {"repo": repo, "revision": p["revision"], "license": p["license"], "splits": set(), "tracks": set(), "tasks": []},
            )
            entry["splits"].add(row["split"])
            entry["tracks"].add(row["track"])
            entry["tasks"].append(row["id"])
    provenance_summary = [
        {
            "repo": v["repo"],
            "revision": v["revision"],
            "license": v["license"],
            "splits": sorted(v["splits"]),
            "tracks": sorted(v["tracks"]),
            "task_count": len(v["tasks"]),
        }
        for _, v in sorted(prov_table.items())
    ]

    report = {
        "outputs": {
            "train": {"path": str(out_dir / "train.jsonl"), "rows": len(train_rows), "sha256": train_sha},
            "dev": {"path": str(out_dir / "dev.jsonl"), "rows": len(dev_rows), "sha256": dev_sha},
            "teacher": {"path": str(out_dir / "teacher.jsonl"), "rows": len(teacher_rows), "sha256": teacher_sha},
        },
        "counts": {
            "train_total": len(train_rows),
            "dev_total": len(dev_rows),
            "teacher_segment_rows": len(teacher_rows),
            "train_by_track": {tr: sum(1 for r in train_rows if r["track"] == tr) for tr in TRACKS},
            "dev_by_track": {tr: sum(1 for r in dev_rows if r["track"] == tr) for tr in TRACKS},
            "unique_oss_repos": len(provenance_summary),
        },
        "context_budget": {
            "model": MODEL_NAME,
            "max_ctx": MAX_CTX,
            "sft_bad": 0,
            "all_fit_max_ctx": all(c <= MAX_CTX for c in all_ctx),
            "all_loops_zero": all(r["loops"] == 0 for r in positive_receipts.values()),
            "teacher_min_ctx_tokens": min(all_ctx),
            "teacher_median_ctx_tokens": int(statistics.median(all_ctx)),
            "teacher_max_ctx_tokens": max(all_ctx),
            "teacher_max_assistant_turn_tokens": max(all_turn),
        },
        "streaming_telemetry": telemetry_summary,
        "disjointness": {
            "train_dev_id_overlap": 0,
            "train_dev_oss_repo_overlap": 0,
            "train_oss_repos_count": len(train_repos),
            "dev_oss_repos_count": len(dev_repos),
            "leakage_pools": leakage_report,
        },
        "provenance": provenance_summary,
        "positive_verification": positive_receipts,
        "negative_controls": negative_receipts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== FRONTIER S5 STRETCH STREAMING HARVEST SUMMARY ===", flush=True)
    print(json.dumps({
        "outputs": report["outputs"],
        "counts": report["counts"],
        "context_budget": report["context_budget"],
        "streaming_telemetry": report["streaming_telemetry"],
        "disjointness": report["disjointness"],
        "all_positive_passed": all(r["passed"] for r in positive_receipts.values()),
        "all_negative_rejected": all(not r["passed"] for r in negative_receipts.values()),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
