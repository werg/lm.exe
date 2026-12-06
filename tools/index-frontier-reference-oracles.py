#!/usr/bin/env python3
"""Index train-only Frontier S1..S5 & Stage 6 teacher trajectories into stage5_reference_oracles.json.

Strictly enforces zero leakage: only indexes `task_id`s present in train files and
disjoint from all dev/eval splits. Extracts concise architectural outlines (target
files, required copies, top-level definitions/headers, bounded preview) from verified
`repo.edit` calls across teacher trajectories.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

FRONTIER_SOURCES: list[dict[str, Any]] = [
    {
        "name": "frontier_s1",
        "train": ["runs/frontier-s1-compositional-futamura/train.jsonl"],
        "dev": ["runs/frontier-s1-compositional-futamura/dev.jsonl"],
        "teacher": "runs/frontier-s1-compositional-futamura/teacher.jsonl",
    },
    {
        "name": "frontier_s2",
        "train": ["runs/frontier-s2-executable-pseudocode/train_interactive.jsonl"],
        "dev": ["runs/frontier-s2-executable-pseudocode/dev_interactive.jsonl"],
        "teacher": "runs/frontier-s2-executable-pseudocode/teacher.jsonl",
    },
    {
        "name": "frontier_s3",
        "train": ["runs/frontier-s3-unified-revival/train.jsonl"],
        "dev": ["runs/frontier-s3-unified-revival/dev.jsonl"],
        "teacher": "runs/frontier-s3-unified-revival/teacher.jsonl",
    },
    {
        "name": "frontier_s4",
        "train": [
            "runs/frontier-s4-untouched-frontiers/train.jsonl",
            "runs/frontier-s4-untouched-frontiers/train_interactive.jsonl",
        ],
        "dev": [
            "runs/frontier-s4-untouched-frontiers/dev.jsonl",
            "runs/frontier-s4-untouched-frontiers/dev_interactive.jsonl",
        ],
        "teacher": "runs/frontier-s4-untouched-frontiers/teacher.jsonl",
    },
    {
        "name": "frontier_s5",
        "train": ["runs/frontier-s5-stretch-streaming/train.jsonl"],
        "dev": ["runs/frontier-s5-stretch-streaming/dev.jsonl"],
        "teacher": "runs/frontier-s5-stretch-streaming/teacher.jsonl",
    },
]

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_DEF_RE = re.compile(
    r"^(?:def |async def |class |function |export |func |fn |pub fn |static |struct |enum |typedef |module |PROCEDURE |CONTRACT |ROOT_CAUSE|DELTA|INVARIANTS)[^\n]{0,96}",
    re.MULTILINE,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_dst_writes_from_messages(messages: list[dict[str, Any]]) -> tuple[dict[str, str], list[str]]:
    files: dict[str, str] = {}
    copies: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if isinstance(content, list):
            text = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        else:
            text = str(content or "")
        for match in _TOOL_CALL_RE.finditer(text):
            try:
                call = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if call.get("name") != "repo.edit":
                continue
            args = call.get("arguments") or {}
            edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
            for ed in edits:
                if not isinstance(ed, dict):
                    continue
                fpath = str(ed.get("file") or ed.get("path") or "")
                if not fpath.startswith("dst://"):
                    continue
                rel = fpath[len("dst://"):]
                if "copy_from" in ed:
                    copies.append(f"{rel}<-{ed['copy_from']}")
                elif "content" in ed and isinstance(ed["content"], str):
                    files[rel] = ed["content"]
                elif "json_content" in ed:
                    files[rel] = json.dumps(ed["json_content"], ensure_ascii=False, indent=2)
    return files, sorted(set(copies))


def _summarize_outline(
    *,
    operator: str,
    language: str,
    entry: str,
    files: dict[str, str],
    copies: list[str],
    max_chars: int = 3600,
) -> str:
    header = f"op={operator} lang={language} entry={entry} files={len(files)}"
    parts = [header]
    if copies:
        parts.append("required_copies: " + ", ".join(copies[:8]))
    for rel in sorted(files.keys())[:10]:
        text = files[rel]
        lines = text.splitlines()
        defs = [d.strip() for d in _DEF_RE.findall(text)[:8]]
        meta = f"File {rel} ({len(lines)}L, {len(text.encode('utf-8'))}B)"
        if defs:
            meta += " | defs: " + "; ".join(defs)
        snippet = "\n".join(lines[:28])
        if len(snippet) > 900:
            snippet = snippet[:900] + "\n..."
        parts.append(meta + "\n" + snippet)
        if sum(len(p) for p in parts) >= max_chars:
            break
    out = "\n\n".join(parts)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n..."
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--oracles",
        default="runs/curriculum-v17/stage5_reference_oracles.json",
        help="Path to stage5_reference_oracles.json to update in place.",
    )
    args = ap.parse_args()
    oracle_path = REPO_ROOT / args.oracles
    oracles: dict[str, dict[str, Any]] = json.loads(oracle_path.read_text(encoding="utf-8"))
    before = len(oracles)

    added_by_src: dict[str, int] = {}
    for src in FRONTIER_SOURCES:
        train_rows: dict[str, dict[str, Any]] = {}
        dev_ids: set[str] = set()
        for rel in src["train"]:
            for r in _load_jsonl(REPO_ROOT / rel):
                tid = str(r.get("id") or r.get("task_id") or "")
                if tid:
                    train_rows[tid] = r
        for rel in src["dev"]:
            for r in _load_jsonl(REPO_ROOT / rel):
                tid = str(r.get("id") or r.get("task_id") or "")
                if tid:
                    dev_ids.add(tid)
        teacher_path = REPO_ROOT / src["teacher"]
        if not train_rows or not teacher_path.is_file():
            added_by_src[src["name"]] = 0
            continue
        overlap = set(train_rows.keys()) & dev_ids
        if overlap:
            raise RuntimeError(f"Train/dev overlap in {src['name']}: {sorted(overlap)[:5]}")

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in _load_jsonl(teacher_path):
            tid = str(tr.get("task_id") or tr.get("id") or "")
            if tid in dev_ids:
                continue
            if tid in train_rows:
                grouped[tid].append(tr)

        added = 0
        for tid, segs in grouped.items():
            # Keep segments in order when handover-segmented
            segs.sort(key=lambda r: int(r.get("handover_segment", 0)))
            all_files: dict[str, str] = {}
            all_copies: list[str] = []
            for seg in segs:
                fmap, cpy = _extract_dst_writes_from_messages(seg.get("messages") or [])
                all_files.update(fmap)
                all_copies.extend(cpy)
            if not all_files:
                continue
            trow = train_rows[tid]
            tc = (trow.get("verifier") or {}).get("target_contract") or {}
            entry = str(tc.get("entry") or sorted(all_files.keys())[0])
            op = str(trow.get("operator") or src["name"])
            lang = str(tc.get("language") or trow.get("language") or "unknown")
            req_copies = sorted(
                set(all_copies)
                | {f"{d}<-src://{s}" for d, s in ((trow.get("verifier") or {}).get("required_source_copies") or {}).items()}
            )
            outline = _summarize_outline(
                operator=op,
                language=lang,
                entry=entry,
                files=all_files,
                copies=req_copies,
            )
            oracles[tid] = {
                "operator": op,
                "target_files": sorted(all_files.keys()),
                "required_copies": req_copies,
                "reference_outline": outline,
            }
            added += 1
        added_by_src[src["name"]] = added

    oracle_path.write_text(json.dumps(oracles, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {oracle_path}: {before} -> {len(oracles)} (+{len(oracles) - before})")
    for k, v in added_by_src.items():
        print(f"  {k}: +{v}")


if __name__ == "__main__":
    main()
