#!/usr/bin/env python3
"""Curate 100%-verified passing trajectories from cluster-specialist RL runs for joint distillation.

Reads one or more `distill_trajectories.jsonl` files emitted by `stage17b_unified_rl.py`
(with `record_trajectories=True`), validates message structure and persisted image paths,
deduplicates per task (keeping up to `--max-per-task` highest-reward / most-concise passing
trajectories so easy tasks never dominate hard breakthroughs), and writes a clean SFT-ready
JSONL + audit summary JSON for joint consolidation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_assistant_text_len(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += len(str(part.get("text") or part.get("thinking") or ""))
    return total


def _all_images_exist(messages: list[dict[str, Any]], repo_root: Path = REPO_ROOT) -> bool:
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_path":
                raw = str(part.get("path") or "").strip()
                if not raw:
                    return False
                p = Path(raw)
                if not p.is_absolute():
                    p = repo_root / p
                if not p.is_file():
                    return False
    return True


def _is_verified_pass(rec: dict[str, Any]) -> bool:
    if rec.get("passed") is True or rec.get("success") is True or rec.get("ok") is True:
        return True
    metrics = rec.get("metrics") or rec.get("verify") or {}
    if isinstance(metrics, dict) and metrics.get("passed") is True:
        return True
    return False


def _trajectory_key(rec: dict[str, Any]) -> str:
    return str(
        rec.get("task_id")
        or rec.get("id")
        or rec.get("source_id")
        or hashlib.sha256(json.dumps(rec.get("messages", [])[:2], sort_keys=True).encode("utf-8")).hexdigest()[:16]
    )


def _response_fingerprint(messages: list[dict[str, Any]]) -> str:
    asst = [m.get("content") for m in messages if m.get("role") == "assistant"]
    return hashlib.sha256(json.dumps(asst, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def curate_specialist_trajectories(
    input_paths: list[Path],
    *,
    output_path: Path,
    audit_path: Path | None = None,
    max_per_task: int = 2,
    min_reward: float = 0.5,
    max_chars: int = 48000,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    raw_count = 0
    skipped_reasons: Counter[str] = Counter()
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for src_path in input_paths:
        if not src_path.is_file():
            skipped_reasons[f"missing_file:{src_path.name}"] += 1
            continue
        specialist_name = src_path.parent.name
        with src_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                raw_count += 1
                try:
                    rec = json.loads(s)
                except Exception:
                    skipped_reasons["json_decode_error"] += 1
                    continue
                if not _is_verified_pass(rec):
                    skipped_reasons["not_passed"] += 1
                    continue
                if rec.get("truncated") is True or rec.get("any_truncated") is True:
                    skipped_reasons["truncated"] += 1
                    continue
                rew = float(rec.get("reward", 1.0))
                if rew < min_reward:
                    skipped_reasons["below_min_reward"] += 1
                    continue
                msgs = rec.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    skipped_reasons["invalid_messages"] += 1
                    continue
                if not any(m.get("role") == "assistant" for m in msgs):
                    skipped_reasons["no_assistant_turn"] += 1
                    continue
                if not _all_images_exist(msgs, repo_root=repo_root):
                    skipped_reasons["missing_image_file"] += 1
                    continue
                asst_chars = _extract_assistant_text_len(msgs)
                if asst_chars == 0 or asst_chars > max_chars:
                    skipped_reasons["asst_length_oob"] += 1
                    continue

                tkey = _trajectory_key(rec)
                ho_events = rec.get("handover_events")
                if not isinstance(ho_events, list):
                    ho_events = []
                rec_out = {
                    "id": f"distill::{specialist_name}::{tkey}",
                    "source_id": tkey,
                    "specialist": specialist_name,
                    "track": str(rec.get("track") or rec.get("kind") or rec.get("mode") or "unknown"),
                    "reward": round(rew, 5),
                    "passed": True,
                    "asst_chars": asst_chars,
                    "messages": msgs,
                    "_handover_events": ho_events,
                    "_fp": _response_fingerprint(msgs),
                }
                if rec.get("oss_repo"):
                    rec_out["oss_repo"] = rec["oss_repo"]
                by_task[tkey].append(rec_out)

    selected: list[dict[str, Any]] = []
    by_specialist: Counter[str] = Counter()
    by_track: Counter[str] = Counter()
    handover_pre_segments = 0

    for tkey in sorted(by_task.keys()):
        cands = by_task[tkey]
        # Prefer higher reward first, then more concise passing responses
        cands.sort(key=lambda r: (-float(r["reward"]), int(r["asst_chars"])))
        seen_fp: set[str] = set()
        kept = 0
        for cand in cands:
            fp = cand.pop("_fp")
            ho_events = cand.pop("_handover_events", [])
            if fp in seen_fp:
                skipped_reasons["duplicate_response"] += 1
                continue
            seen_fp.add(fp)
            if kept >= max(1, max_per_task):
                skipped_reasons["capped_per_task"] += 1
                continue
            if kept > 0:
                cand["id"] = f"{cand['id']}#v{kept + 1}"
            if ho_events:
                # Preserve pre-handover segment(s) teaching the decision to hand over & the winning summary!
                for ev_idx, ev in enumerate(ho_events):
                    pre_msgs = ev.get("pre_handover_messages") if isinstance(ev, dict) else None
                    if (
                        isinstance(pre_msgs, list)
                        and len(pre_msgs) >= 2
                        and any(m.get("role") == "assistant" for m in pre_msgs)
                        and _all_images_exist(pre_msgs, repo_root=repo_root)
                    ):
                        pre_row = {
                            **cand,
                            "id": f"{cand['id']}__ho_pre{ev_idx + 1}",
                            "handover_segment": "pre_handover",
                            "asst_chars": _extract_assistant_text_len(pre_msgs),
                            "messages": pre_msgs,
                        }
                        selected.append(pre_row)
                        by_specialist[pre_row["specialist"]] += 1
                        by_track[pre_row["track"]] += 1
                        handover_pre_segments += 1
                cand["handover_segment"] = "post_handover"
            selected.append(cand)
            by_specialist[cand["specialist"]] += 1
            by_track[cand["track"]] += 1
            kept += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_fh:
        for row in selected:
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    audit = {
        "inputs": [str(p) for p in input_paths],
        "output": str(output_path),
        "raw_records_read": raw_count,
        "unique_solved_tasks": len(by_task),
        "selected_trajectories": len(selected),
        "handover_pre_segments_preserved": handover_pre_segments,
        "max_per_task": max_per_task,
        "by_specialist": dict(sorted(by_specialist.items())),
        "by_track": dict(sorted(by_track.items())),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
    }
    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--audit", type=Path, default=None)
    ap.add_argument("--max-per-task", type=int, default=2)
    ap.add_argument("--min-reward", type=float, default=0.5)
    ap.add_argument("--max-chars", type=int, default=48000)
    args = ap.parse_args(argv)

    audit = curate_specialist_trajectories(
        args.inputs,
        output_path=args.output,
        audit_path=args.audit,
        max_per_task=args.max_per_task,
        min_reward=args.min_reward,
        max_chars=args.max_chars,
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
