#!/usr/bin/env python3
"""Re-export Wave 17A train (168 rows) and RealPolyglotBench v2 Part 1 (70 rows) through the
upgraded chronological `strace -f` + `_RecordingHttpProxy` `_RealIoRunContext`.

Fault-tolerant: logs any individual re-export failure and keeps the original verified row,
recording exact strace re-export stats in the output summary JSON.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
_TOOLS_DIR = str(_REPO_ROOT / "tools")
for p in (_TRAINING_DIR, _TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from tinker_multilang.execution import export_multilang_example  # noqa: E402
from wave17a_oss_lib import _export_with_live_handover, json_compact, sha256_text  # noqa: E402


def reexport_jsonl(src_path: Path, dst_path: Path, label: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with src_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    reexported = 0
    fallback = 0
    failures: list[dict[str, Any]] = []
    t0 = time.time()

    with dst_path.open("w", encoding="utf-8") as out_fh:
        for idx, orig in enumerate(rows, start=1):
            orig_task = orig["task"]
            orig_meta = copy.deepcopy(orig.get("metadata") or {})
            clean_task = copy.deepcopy(orig_task)
            # Clear cached fixture calls so strace -f + proxy records fresh chronological calls!
            clean_task["fixture"] = {"calls": []}
            clean_task.pop("expectedCli", None)
            clean_task.pop("expectedOutcome", None)
            clean_task.pop("expectedFinalWorld", None)

            enable_ho = bool(clean_task.get("enableHandover") or orig_meta.get("enableHandover"))
            try:
                if enable_ho:
                    new_row = _export_with_live_handover(
                        clean_task,
                        handover_summary=f"Continuing real-OSS {clean_task.get('language')} task {clean_task.get('id')} after strace+HTTP phase 1.",
                    )
                else:
                    new_row = export_multilang_example(clean_task, trace_format="compact")

                # Preserve top-level fields and metadata cleanly
                merged_meta = {**orig_meta, **(new_row.get("metadata") or {}), "straceChronologicalCapture": True}
                new_row["metadata"] = merged_meta
                for keep_k in ("split_component", "pairId", "track", "wave"):
                    if keep_k in orig and keep_k not in new_row:
                        new_row[keep_k] = orig[keep_k]
                new_row["taskHash"] = sha256_text(json_compact(new_row["task"]))
                out_fh.write(json_compact(new_row) + "\n")
                reexported += 1
            except Exception as exc:
                fallback += 1
                failures.append({"id": orig.get("id"), "language": orig_task.get("language"), "error": str(exc)[:300]})
                out_fh.write(json_compact(orig) + "\n")

            if idx % 20 == 0 or idx == len(rows):
                dt = time.time() - t0
                print(
                    f"[{label}] {idx}/{len(rows)} reexported={reexported} fallback={fallback} elapsed={dt:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

    return {
        "label": label,
        "source": str(src_path),
        "destination": str(dst_path),
        "total": len(rows),
        "reexported": reexported,
        "fallback": fallback,
        "reexportRate": round(reexported / max(1, len(rows)), 4),
        "elapsedSec": round(time.time() - t0, 2),
        "failures": failures,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-src",
        type=Path,
        default=_REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot.jsonl",
    )
    ap.add_argument(
        "--train-dst",
        type=Path,
        default=_REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot-strace.jsonl",
    )
    ap.add_argument(
        "--part1-src",
        type=Path,
        default=_REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "benchmark.jsonl",
    )
    ap.add_argument(
        "--part1-dst",
        type=Path,
        default=_REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "part1-strace.jsonl",
    )
    ap.add_argument(
        "--summary-out",
        type=Path,
        default=_REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "strace-reexport-summary.json",
    )
    args = ap.parse_args()

    s_train = reexport_jsonl(args.train_src, args.train_dst, "wave17a-train")
    s_part1 = reexport_jsonl(args.part1_src, args.part1_dst, "bench-v2-part1")
    summary = {"wave17aTrain": s_train, "realPolyglotBenchV2Part1": s_part1}
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
