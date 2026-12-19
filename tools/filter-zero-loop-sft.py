#!/usr/bin/env python3
"""Filter authentic-CoT SFT JSONL pools to strictly zero-loop, concise trajectories.

Properly unpacks structured assistant content blocks (`[{"type": "thinking", ...}, {"type": "text", ...}]`)
so repetition loops inside `<thinking>` blocks are never missed by `str(content)` checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


def extract_assistant_think_and_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for msg in row.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("thinking") or block.get("text") or ""))
    return "\n".join(parts)


def max_repeated_line_count(text: str) -> int:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0
    return int(Counter(lines).most_common(1)[0][1])


_CONTAMINATION_MARKERS = (
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    '"handover_continue"',
)


def has_format_contamination(row: dict[str, Any]) -> bool:
    """Detect leaked raw Inkling control tokens or `<thinking>`/`<tool_call>` inside thinking blocks."""
    for msg in row.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if any(m in content for m in _CONTAMINATION_MARKERS):
                return True
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                th = str(block.get("thinking") or "")
                tx = str(block.get("text") or "")
                if any(m in th or m in tx for m in _CONTAMINATION_MARKERS):
                    return True
                if th and ("<thinking>" in th or "<tool_call>" in th):
                    return True
    return False



def _collect_blocked_eval_ids() -> set[str]:
    """Collect strictly held-out benchmark IDs (incl. miniF2F-test) that must never enter SFT pools."""
    blocked: set[str] = set()
    runs_dir = Path(__file__).resolve().parents[1] / "runs"
    for pat in (
        "minif2f-lean4-time-to-proof-bench/**/*.jsonl",
        "**/minif2f*.jsonl",
        "putnambench-lean4-bench/**/*.jsonl",
        "**/putnambench*.jsonl",
        "**/promptable_software_bench*.jsonl",
    ):
        for path in runs_dir.glob(pat):
            if not path.is_file() or path.stat().st_size > 50_000_000:
                continue
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    for k in ("id", "task_id", "eval_id"):
                        v = obj.get(k)
                        if isinstance(v, str) and v.strip():
                            blocked.add(v.strip())
            except Exception:
                continue
    return blocked


def filter_jsonl(
    src: Path,
    dst: Path,
    *,
    max_top_line: int = 4,
    max_chars: int = 14000,
    min_chars: int = 80,
) -> dict[str, int]:
    kept: list[str] = []
    total = 0
    dropped_loop = 0
    dropped_len = 0
    dropped_contaminated = 0
    dropped_blocked_eval = 0
    blocked_eval_ids = _collect_blocked_eval_ids()
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        row = json.loads(line)
        row_ids = {str(row.get(k) or "").strip() for k in ("id", "task_id", "eval_id")}
        if any(rid in blocked_eval_ids or rid.startswith("minif2f_test_") for rid in row_ids if rid):
            dropped_blocked_eval += 1
            continue
        if has_format_contamination(row):
            dropped_contaminated += 1
            continue
        asst = extract_assistant_think_and_text(row)
        top = max_repeated_line_count(asst)
        if top > max_top_line:
            dropped_loop += 1
            continue
        if len(asst) > max_chars or len(asst) < min_chars:
            dropped_len += 1
            continue
        kept.append(line)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return {
        "total": total,
        "kept": len(kept),
        "dropped_loop": dropped_loop,
        "dropped_len": dropped_len,
        "dropped_contaminated": dropped_contaminated,
        "dropped_blocked_eval": dropped_blocked_eval,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--max-top-line", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=14000)
    ap.add_argument("--min-chars", type=int, default=80)
    args = ap.parse_args()
    stats = filter_jsonl(
        args.src,
        args.dst,
        max_top_line=args.max_top_line,
        max_chars=args.max_chars,
        min_chars=args.min_chars,
    )
    print(json.dumps({"src": str(args.src), "dst": str(args.dst), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
