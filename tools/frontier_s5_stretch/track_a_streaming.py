"""Track A: Out-of-Core Streaming Analytics, Binary Parsing & Streaming-Code Synthesis (11 Train + 3 Dev).

Every task exposes a genuine 225 KB–1.17 MB permissive real-OSS artifact under ``src://data/``
(packed deterministically into ``runs/frontier-s5-stretch-streaming/workspaces/<task_id>.tar.gz``):
  - Track A1 (5 train + 2 dev): Out-of-Core Streaming Execution & Binary Parsing
      The model streams ``src://data/*`` via ``artifact.inspect``, cursor-based batched
      ``artifact.slice``, ``scratch://`` + ``scratch.mem`` accumulators, and ``context.handover``
      compaction, writing the exact verified index/histogram/header summary to ``dst://analysis.json``
      (queried by a read-only ``target_starter_files/query.py`` in Bubblewrap; ``src://data/`` is
      never mounted at grading time!).
  - Track A2 (6 train + 1 dev): Streaming-Code Synthesis under Out-of-Core Constraints
      The model inspects real 225 KB–866 KB OSS artifacts in ``src://data/``, stages a streaming
      design in ``scratch://``, compacts via ``context.handover``, and synthesizes a verified
      single-pass streaming CLI in ``dst://`` (Python, Node.js, C ``-static``, Go ``CGO_ENABLED=0``),
      verified live in Bubblewrap on real large OSS inputs!
"""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import re
import sqlite3
import struct
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from .common import (
    ensure_oss_repo,
    find_license_text,
    make_json_cli_case,
    observe_cli_case,
    sha256_bytes,
    write_workspace_tar_gz,
)

TRACK_NAME = "out_of_core_streaming"

# ---------------------------------------------------------------------------
# Helpers for Extracting Real OSS Artifacts & Analytical Oracles
# ---------------------------------------------------------------------------


def _extract_gitlog(repo_dir: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "log", "--stat", "--date=iso-strict", "--format=COMMIT %H|%an|%ae|%ad|%s"],
        text=True,
        errors="replace",
    )


def _analyze_gitlog(text: str) -> dict[str, Any]:
    commits = 0
    authors: collections.Counter[str] = collections.Counter()
    years: collections.Counter[str] = collections.Counter()
    top_dirs: collections.Counter[str] = collections.Counter()
    merges = 0
    fixes = 0
    files_changed_total = 0
    insertions_total = 0
    deletions_total = 0
    stat_re = re.compile(
        r"(\d+)\s+files?\s+changed(?:,\s+(\d+)\s+insertions?\(\+\))?(?:,\s+(\d+)\s+deletions?\(-\))?"
    )
    for line in text.splitlines():
        if line.startswith("COMMIT "):
            commits += 1
            parts = line[7:].split("|", 4)
            if len(parts) >= 5:
                _sha, author, _email, date_s, subj = parts
                authors[author.strip()] += 1
                if len(date_s) >= 4 and date_s[:4].isdigit():
                    years[date_s[:4]] += 1
                low = subj.lower()
                if low.startswith("merge "):
                    merges += 1
                if "fix" in low:
                    fixes += 1
        elif "|" in line and line.startswith(" "):
            path_part = line.split("|", 1)[0].strip()
            if path_part:
                seg = path_part.split("/", 1)[0]
                top_dirs[seg] += 1
        else:
            m = stat_re.search(line)
            if m:
                files_changed_total += int(m.group(1))
                insertions_total += int(m.group(2) or 0)
                deletions_total += int(m.group(3) or 0)
    top_authors = [[k, v] for k, v in sorted(authors.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
    top_paths = [[k, v] for k, v in sorted(top_dirs.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
    return {
        "commits": commits,
        "unique_authors": len(authors),
        "merge_commits": merges,
        "fix_commits": fixes,
        "files_changed_total": files_changed_total,
        "insertions_total": insertions_total,
        "deletions_total": deletions_total,
        "years": dict(sorted(years.items())),
        "top_authors": top_authors,
        "top_dirs": top_paths,
        "sha256_prefix": sha256_bytes(text.encode("utf-8"))[:16],
    }


def _gitlog_to_jsonl(text: str) -> str:
    """Convert real git log output verbatim into structured JSONL commit records."""
    records: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    stat_re = re.compile(
        r"(\d+)\s+files?\s+changed(?:,\s+(\d+)\s+insertions?\(\+\))?(?:,\s+(\d+)\s+deletions?\(-\))?"
    )
    for line in text.splitlines():
        if line.startswith("COMMIT "):
            if cur is not None:
                records.append(cur)
            parts = line[7:].split("|", 4)
            sha, author, email, date_s, subj = (parts + ["", "", "", "", ""])[:5]
            cur = {
                "sha": sha[:12],
                "author": author.strip(),
                "domain": email.split("@", 1)[1].lower() if "@" in email else "",
                "year": int(date_s[:4]) if len(date_s) >= 4 and date_s[:4].isdigit() else 0,
                "subject": subj[:140],
                "files": 0,
                "ins": 0,
                "dels": 0,
            }
        elif cur is not None:
            m = stat_re.search(line)
            if m:
                cur["files"] = int(m.group(1))
                cur["ins"] = int(m.group(2) or 0)
                cur["dels"] = int(m.group(3) or 0)
    if cur is not None:
        records.append(cur)
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)


def _gitlog_to_csv(text: str) -> str:
    """Convert real git log output verbatim into RFC-4180 CSV commit stats."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["sha", "author", "year", "files", "insertions", "deletions", "is_fix", "subject"])
    cur: dict[str, Any] | None = None
    stat_re = re.compile(
        r"(\d+)\s+files?\s+changed(?:,\s+(\d+)\s+insertions?\(\+\))?(?:,\s+(\d+)\s+deletions?\(-\))?"
    )

    def _emit(c: dict[str, Any]) -> None:
        w.writerow([c["sha"], c["author"], c["year"], c["files"], c["ins"], c["dels"], c["is_fix"], c["subj"]])

    for line in text.splitlines():
        if line.startswith("COMMIT "):
            if cur is not None:
                _emit(cur)
            parts = line[7:].split("|", 4)
            sha, author, _email, date_s, subj = (parts + ["", "", "", "", ""])[:5]
            clean_subj = subj.replace(",", ";").replace('"', "'")[:120]
            clean_author = author.strip().replace(",", " ").replace('"', "")
            cur = {
                "sha": sha[:12],
                "author": clean_author,
                "year": int(date_s[:4]) if len(date_s) >= 4 and date_s[:4].isdigit() else 0,
                "files": 0,
                "ins": 0,
                "dels": 0,
                "is_fix": 1 if "fix" in subj.lower() else 0,
                "subj": clean_subj,
            }
        elif cur is not None:
            m = stat_re.search(line)
            if m:
                cur["files"] = int(m.group(1))
                cur["ins"] = int(m.group(2) or 0)
                cur["dels"] = int(m.group(3) or 0)
    if cur is not None:
        _emit(cur)
    return buf.getvalue()


def _parse_elf64_summary(elf_bytes: bytes) -> dict[str, Any]:
    """Parse real ELF64 header & section header table directly from binary bytes."""
    assert elf_bytes[:4] == b"\x7fELF", "Not an ELF binary"
    ei_class = elf_bytes[4]
    ei_data = elf_bytes[5]
    assert ei_class == 2 and ei_data == 1, "Expected 64-bit little-endian ELF"
    (
        e_type, e_machine, e_version, e_entry, e_phoff, e_shoff,
        e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", elf_bytes, 16)

    sections: list[dict[str, Any]] = []
    # Read section header string table
    shstr_off_hdr = e_shoff + e_shstrndx * e_shentsize
    _, _, _, _, shstr_offset, shstr_size = struct.unpack_from("<IIQQQQ", elf_bytes, shstr_off_hdr)
    shstrtab = elf_bytes[shstr_offset : shstr_offset + shstr_size]

    sh_type_counts: collections.Counter[str] = collections.Counter()
    named_sizes: dict[str, int] = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", elf_bytes, off)
        end = shstrtab.find(b"\x00", sh_name)
        name = shstrtab[sh_name : end if end != -1 else sh_name + 64].decode("utf-8", errors="replace")
        sh_type_counts[str(sh_type)] += 1
        if name in (".text", ".rodata", ".data", ".bss", ".symtab", ".strtab"):
            named_sizes[name] = int(sh_size)
        sections.append({"index": i, "name": name, "type": int(sh_type), "offset": int(sh_offset), "size": int(sh_size)})

    return {
        "byte_length": len(elf_bytes),
        "magic_hex": elf_bytes[:4].hex(),
        "ei_class": int(ei_class),
        "ei_data": int(ei_data),
        "e_type": int(e_type),
        "e_machine": int(e_machine),
        "e_entry_hex": f"0x{e_entry:x}",
        "e_phnum": int(e_phnum),
        "e_shnum": int(e_shnum),
        "e_shoff": int(e_shoff),
        "e_shstrndx": int(e_shstrndx),
        "named_section_sizes": dict(sorted(named_sizes.items())),
        "section_type_counts": dict(sorted(sh_type_counts.items())),
        "sha256_prefix": sha256_bytes(elf_bytes)[:16],
    }, sections


# ---------------------------------------------------------------------------
# Track A1 Builder: Out-of-Core Streaming Execution Analytics & Binary Parsing
# ---------------------------------------------------------------------------

_A1_QUERY_PY = """import json, sys
from pathlib import Path

data = json.loads((Path(__file__).parent / "analysis.json").read_text(encoding="utf-8"))
req = json.loads(sys.stdin.read())
op = req.get("op")
if op == "keys":
    print(json.dumps({"keys": sorted(data.keys())}, separators=(",", ":")))
elif op == "get":
    key = req["key"]
    print(json.dumps({"key": key, "value": data[key]}, separators=(",", ":")))
elif op == "subset":
    out = {k: data[k] for k in req["keys"]}
    print(json.dumps(out, separators=(",", ":")))
else:
    raise SystemExit(f"unknown op: {op}")
"""


def _build_a1_task(
    *,
    task_id: str,
    split: str,
    lineage: str,
    engine_family: str,
    provenance: list[dict[str, str]],
    license_text: str,
    workspace_files: dict[str, bytes | str],
    primary_artifact_rel: str,
    primary_encoding: str,
    analysis_obj: dict[str, Any],
    public_queries: list[dict[str, Any]],
    private_queries: list[dict[str, Any]],
    prompt_desc: str,
    scratch_checkpoint_obj: dict[str, Any],
    scratch_mem_bytes_hex: str | None = None,
    corrupt_key: str,
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a Track A1 out-of-core streaming execution task + teacher plan + negative control plan."""
    ws_map: dict[str, bytes | str] = {**workspace_files, "LICENSE": license_text}
    tar_rel = write_workspace_tar_gz(task_id, ws_map, out_dir=out_dir)

    primary_raw = ws_map[primary_artifact_rel]
    primary_len = len(primary_raw) if isinstance(primary_raw, (bytes, bytearray)) else len(str(primary_raw).encode("utf-8"))
    assert primary_len >= 200 * 1024, f"{task_id}: primary artifact {primary_artifact_rel} is only {primary_len}B (<200KB)"

    def _eval_query(q: dict[str, Any]) -> dict[str, Any]:
        if q["op"] == "keys":
            return {"keys": sorted(analysis_obj.keys())}
        if q["op"] == "get":
            return {"key": q["key"], "value": analysis_obj[q["key"]]}
        return {k: analysis_obj[k] for k in q["keys"]}

    public_cases = [make_json_cli_case(q, _eval_query(q)) for q in public_queries]
    private_cases = [make_json_cli_case(q, _eval_query(q)) for q in private_queries]

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "subtrack": "A1_streaming_execution",
        "operator": "streaming_analytics",
        "engine_family": engine_family,
        "lineage": lineage,
        "source_language": "data",
        "language": "python",
        "oss_repo": provenance[0]["repo"],
        "oss_commit": provenance[0]["revision"],
        "oss_license": provenance[0]["license"],
        "provenance": provenance,
        "artifact_bytes": primary_len,
        "prompt": (
            f"{prompt_desc}\n"
            f"The real-OSS input artifact `src://{primary_artifact_rel}` is {primary_len:,} bytes and CANNOT fit "
            f"into a single turn. Use `artifact.inspect`, cursor-based / batched `artifact.slice`, persistent "
            f"`scratch://` index files + `scratch.mem`, and `context.handover` compaction to compute the exact "
            f"out-of-core result, then write `dst://analysis.json` via `json_content` and copy `src://LICENSE` "
            f"to `dst://LICENSE` via `copy_from`. Do NOT modify `dst://query.py`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": tar_rel,
            "target_starter_files": {"query.py": _A1_QUERY_PY},
            "target_edit_files": ["analysis.json", "LICENSE"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "query.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": []},
            },
            "streaming_config": {
                "max_slice_bytes": 4096,
                "max_single_read_bytes": 4096,
                "large_artifact_threshold": 65536,
            },
            "streaming_constraints": {
                "max_case_seconds": 4.0,
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    # Build authentic multi-phase teacher plan demonstrating inspect -> batched slices -> scratch:// + scratch.mem -> handover -> resume -> dst:// -> run_test -> submit
    slice_len = 256 if primary_encoding == "hex" else 4096
    mid_off = (primary_len // 2) & ~15
    tail_off = max(0, primary_len - slice_len)
    mem_ops_phase1: list[dict[str, Any]] = [
        {"op": "set", "key": "stream_cursor", "value": {"artifact": f"src://{primary_artifact_rel}", "total_bytes": primary_len, "phase": 1}},
        {"op": "set", "key": "partial_metrics", "value": scratch_checkpoint_obj},
    ]
    if scratch_mem_bytes_hex:
        mem_ops_phase1.append({"op": "bytes_set", "key": "header_bytes", "offset": 0, "hex": scratch_mem_bytes_hex})

    mem_ops_phase2: list[dict[str, Any]] = [
        {"op": "keys"},
        {"op": "get", "key": "partial_metrics"},
    ]
    if scratch_mem_bytes_hex:
        mem_ops_phase2.append({"op": "bytes_get", "key": "header_bytes", "offset": 0, "length": min(64, len(scratch_mem_bytes_hex) // 2), "encoding": "hex"})

    teacher_plan = [
        {
            "tool": "artifact.inspect",
            "args": {"path": f"src://{primary_artifact_rel}"},
            "thinking": (
                f"Inspect the large real-OSS artifact `src://{primary_artifact_rel}` ({primary_len:,} B) first "
                f"to obtain its format, schema/tables, and byte length without loading it into context."
            ),
        },
        {
            "tool": "artifact.slice",
            "args": {
                "requests": [
                    {"path": f"src://{primary_artifact_rel}", "offset": 0, "length": slice_len, "encoding": primary_encoding},
                    {"path": f"src://{primary_artifact_rel}", "offset": slice_len, "length": slice_len, "encoding": primary_encoding},
                ]
            },
            "thinking": (
                f"Stream the leading chunks of `src://{primary_artifact_rel}` in parallel via batched `artifact.slice` "
                f"to begin out-of-core accumulation."
            ),
        },
        {
            "tool": "repo.edit",
            "args": {
                "edits": [
                    {"file": "scratch://running_index.json", "json_content": scratch_checkpoint_obj},
                    {"file": "scratch://cursor.json", "json_content": {"artifact": f"src://{primary_artifact_rel}", "next_offset": mid_off, "total_bytes": primary_len}},
                ]
            },
            "thinking": (
                "Persist the Phase-1 running accumulator and stream cursor into `scratch://running_index.json` "
                "and `scratch://cursor.json` (untracked in `dst://`)."
            ),
        },
        {
            "tool": "scratch.mem",
            "args": {"ops": mem_ops_phase1},
            "thinking": (
                "Mirror compact cursor pointers and header bytes in `scratch.mem` so they survive window compaction."
            ),
        },
        {
            "tool": "context.handover",
            "args": {
                "state": (
                    f"Phase 1 complete for {task_id}: inspected src://{primary_artifact_rel} ({primary_len} B), "
                    f"streamed opening chunks, and flushed running index to scratch://running_index.json + scratch.mem. "
                    f"Next: resume mid/tail streaming, finalize dst://analysis.json + dst://LICENSE, and run repo.run_test."
                )
            },
            "thinking": (
                "Compact the Phase-1 streaming window via `context.handover`, keeping only scratch pointers while "
                "`scratch://` and `scratch.mem` remain intact."
            ),
        },
        {
            "tool": "repo.read",
            "args": {
                "requests": [
                    {"path": "scratch://running_index.json", "mode": "range", "start_line": 1, "end_line": 40},
                    {"path": "scratch://cursor.json", "mode": "range", "start_line": 1, "end_line": 20},
                ]
            },
            "thinking": "Post-handover: batch-read persisted `scratch://running_index.json` and `scratch://cursor.json`.",
        },
        {
            "tool": "scratch.mem",
            "args": {"ops": mem_ops_phase2},
            "thinking": "Verify persisted `scratch.mem` keys and header bytes after handover.",
        },
        {
            "tool": "artifact.slice",
            "args": {
                "requests": [
                    {"path": f"src://{primary_artifact_rel}", "offset": mid_off, "length": slice_len, "encoding": primary_encoding},
                    {"path": f"src://{primary_artifact_rel}", "offset": tail_off, "length": slice_len, "encoding": primary_encoding},
                ]
            },
            "thinking": (
                f"Stream midpoint (offset {mid_off}) and tail (offset {tail_off}) slices in parallel to complete "
                f"the out-of-core pass and verify boundary integrity."
            ),
        },
        {
            "tool": "repo.edit",
            "args": {
                "edits": [
                    {"file": "dst://LICENSE", "copy_from": "src://LICENSE"},
                    {"file": "dst://analysis.json", "json_content": analysis_obj},
                ]
            },
            "thinking": (
                "Write the finalized out-of-core analytical index to `dst://analysis.json` using `json_content` "
                "and preserve `src://LICENSE` via `copy_from` in one atomic batch."
            ),
        },
        {
            "tool": "repo.run_test",
            "args": {},
            "thinking": "Run Bubblewrap public verification via `repo.run_test` against `dst://query.py` and `dst://analysis.json`.",
        },
        {
            "submit": f"Completed out-of-core streaming analysis of `src://{primary_artifact_rel}` and verified `dst://analysis.json`.",
            "thinking": "Public tests passed cleanly; submit the verified artifact.",
        },
    ]

    # Negative control: corrupt a private-tested key in analysis.json
    corrupted = json.loads(json.dumps(analysis_obj))
    val = corrupted[corrupt_key]
    if isinstance(val, int):
        corrupted[corrupt_key] = val + 7
    elif isinstance(val, str):
        corrupted[corrupt_key] = "00000000deadbeef"
    elif isinstance(val, dict):
        first_k = next(iter(val))
        corrupted[corrupt_key][first_k] = -1
    elif isinstance(val, list):
        corrupted[corrupt_key] = []
    neg_plan = [
        {
            "tool": "repo.edit",
            "args": {
                "edits": [
                    {"file": "dst://LICENSE", "copy_from": "src://LICENSE"},
                    {"file": "dst://analysis.json", "json_content": corrupted},
                ]
            },
        },
        {"submit": "Submit corrupted analysis negative control."},
    ]
    return row, teacher_plan, neg_plan


# ---------------------------------------------------------------------------
# Track A2 Builder: Streaming-Code Synthesis under Out-of-Core Constraints
# ---------------------------------------------------------------------------


def _build_a2_task(
    *,
    task_id: str,
    split: str,
    lineage: str,
    engine_family: str,
    provenance: list[dict[str, str]],
    license_text: str,
    workspace_files: dict[str, bytes | str],
    primary_artifact_rel: str,
    primary_encoding: str,
    target_contract: dict[str, Any],
    gold_files: dict[str, str],
    neg_files: dict[str, str],
    public_inputs: list[dict[str, Any]],
    private_inputs: list[dict[str, Any]],
    prompt_desc: str,
    design_doc: dict[str, Any],
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a Track A2 streaming-code synthesis task with real large OSS inputs verified in Bubblewrap."""
    ws_map: dict[str, bytes | str] = {**workspace_files, "LICENSE": license_text}
    tar_rel = write_workspace_tar_gz(task_id, ws_map, out_dir=out_dir)

    primary_raw = ws_map[primary_artifact_rel]
    primary_len = len(primary_raw) if isinstance(primary_raw, (bytes, bytearray)) else len(str(primary_raw).encode("utf-8"))
    assert primary_len >= 200 * 1024, f"{task_id}: primary artifact {primary_artifact_rel} is only {primary_len}B (<200KB)"

    full_gold = {**gold_files, "LICENSE": license_text}
    public_cases = [
        observe_cli_case(
            full_gold,
            target_contract,
            argv=inp.get("argv"),
            stdin_bytes=inp.get("stdin_bytes", b""),
            files=inp.get("files"),
        )
        for inp in public_inputs
    ]
    private_cases = [
        observe_cli_case(
            full_gold,
            target_contract,
            argv=inp.get("argv"),
            stdin_bytes=inp.get("stdin_bytes", b""),
            files=inp.get("files"),
        )
        for inp in private_inputs
    ]

    lang = target_contract["language"]
    entry = target_contract["entry"]
    target_edit_files = sorted([*gold_files.keys(), "LICENSE"])

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "subtrack": "A2_streaming_code_synthesis",
        "operator": "streaming_codegen",
        "engine_family": engine_family,
        "lineage": lineage,
        "source_language": "data",
        "language": lang,
        "oss_repo": provenance[0]["repo"],
        "oss_commit": provenance[0]["revision"],
        "oss_license": provenance[0]["license"],
        "provenance": provenance,
        "artifact_bytes": primary_len,
        "prompt": (
            f"{prompt_desc}\n"
            f"Inspect the real-OSS reference corpus `src://{primary_artifact_rel}` ({primary_len:,} B) via "
            f"`artifact.inspect` and bounded `artifact.slice` calls, stage your single-pass streaming parser "
            f"architecture in `scratch://design.json`, compact via `context.handover`, and implement the "
            f"streaming {lang} CLI at `dst://{entry}` (plus `copy_from` `src://LICENSE` -> `dst://LICENSE`)."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": tar_rel,
            "target_edit_files": target_edit_files,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "streaming_config": {
                "max_slice_bytes": 4096,
                "max_single_read_bytes": 4096,
                "large_artifact_threshold": 65536,
            },
            "streaming_constraints": {
                "max_case_seconds": 4.5,
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    slice_len = 256 if primary_encoding == "hex" else 4096
    mid_off = (primary_len // 2) & ~15
    dst_edits = [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}]
    for k, v in sorted(gold_files.items()):
        dst_edits.append({"file": f"dst://{k}", "content": v})

    teacher_plan = [
        {
            "tool": "artifact.inspect",
            "args": {"path": f"src://{primary_artifact_rel}"},
            "thinking": f"Inspect `src://{primary_artifact_rel}` ({primary_len:,} B) to verify format, delimiters, and record layout.",
        },
        {
            "tool": "artifact.slice",
            "args": {
                "requests": [
                    {"path": f"src://{primary_artifact_rel}", "offset": 0, "length": slice_len, "encoding": primary_encoding},
                    {"path": f"src://{primary_artifact_rel}", "offset": mid_off, "length": slice_len, "encoding": primary_encoding},
                ]
            },
            "thinking": "Sample head and midpoint chunks in parallel via batched `artifact.slice` to catch schema edge cases.",
        },
        {
            "tool": "repo.edit",
            "args": {"edits": [{"file": "scratch://design.json", "json_content": design_doc}]},
            "thinking": "Stage the single-pass streaming state machine and output schema in `scratch://design.json`.",
        },
        {
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "design_ptr", "value": {"file": "scratch://design.json", "lang": lang, "entry": entry}},
                    {"op": "set", "key": "artifact_bytes", "value": primary_len},
                ]
            },
            "thinking": "Store compact architecture pointers in `scratch.mem` before context handover.",
        },
        {
            "tool": "context.handover",
            "args": {
                "state": (
                    f"Inspected src://{primary_artifact_rel} ({primary_len} B) and staged single-pass {lang} streaming "
                    f"processor plan in scratch://design.json. Next: read scratch://design.json, write dst://{entry} + "
                    f"dst://LICENSE, verify with repo.run_test, and submit."
                )
            },
            "thinking": "Compact the exploration window via `context.handover`; `scratch://design.json` persists.",
        },
        {
            "tool": "repo.read",
            "args": {"path": "scratch://design.json", "mode": "range", "start_line": 1, "end_line": 60},
            "thinking": "Post-handover: read `scratch://design.json` to pull exact field names and streaming invariants.",
        },
        {
            "tool": "repo.edit",
            "args": {"edits": dst_edits},
            "thinking": f"Implement the single-pass streaming {lang} CLI in `dst://{entry}` and copy `src://LICENSE` via `copy_from`.",
        },
        {
            "tool": "repo.run_test",
            "args": {},
            "thinking": "Run Bubblewrap public verification on real large OSS slices via `repo.run_test`.",
        },
        {
            "submit": f"Implemented and verified the single-pass streaming {lang} processor at `dst://{entry}`.",
            "thinking": "All public streaming cases passed; submit for private verification.",
        },
    ]

    neg_edits = [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}]
    for k, v in sorted(neg_files.items()):
        neg_edits.append({"file": f"dst://{k}", "content": v})
    neg_plan = [
        {"tool": "repo.edit", "args": {"edits": neg_edits}},
        {"submit": "Submit broken streaming processor negative control."},
    ]
    return row, teacher_plan, neg_plan


# ---------------------------------------------------------------------------
# Build All 14 Track A Tasks (11 Train + 3 Strictly Disjoint Dev)
# ---------------------------------------------------------------------------


def build_track_a_tasks(*, out_dir: Path | None = None) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    dev: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []

    # =========================================================================
    # TRACK A1 (5 Train + 2 Dev): Out-of-Core Streaming Execution & Binary Parsing
    # =========================================================================

    # A1-1 (TRAIN): expressjs/express (MIT) 569 KB real git log
    exp_dir, exp_prov = ensure_oss_repo("express-hist", "https://github.com/expressjs/express.git", depth=600)
    exp_log = _extract_gitlog(exp_dir)
    exp_stats = _analyze_gitlog(exp_log)
    train.append(_build_a1_task(
        task_id="s5_stream_a1_express_gitlog",
        split="train",
        lineage="expressjs/express-gitlog-analytics",
        engine_family="streaming-gitlog-exec",
        provenance=[exp_prov],
        license_text=find_license_text(exp_dir),
        workspace_files={"data/express.gitlog": exp_log},
        primary_artifact_rel="data/express.gitlog",
        primary_encoding="utf8",
        analysis_obj=exp_stats,
        public_queries=[
            {"op": "keys"},
            {"op": "get", "key": "commits"},
            {"op": "get", "key": "unique_authors"},
        ],
        private_queries=[
            {"op": "get", "key": "insertions_total"},
            {"op": "get", "key": "deletions_total"},
            {"op": "get", "key": "top_authors"},
            {"op": "get", "key": "years"},
            {"op": "get", "key": "sha256_prefix"},
        ],
        prompt_desc=(
            "Perform out-of-core streaming analytics over the Express.js real git history (`src://data/express.gitlog`). "
            "Compute exact commit count, unique authors, merge_commits, fix_commits, files_changed_total, "
            "insertions_total, deletions_total, yearly commit histogram (`years`), top 8 authors (`top_authors`), "
            "top 8 top-level touched paths (`top_dirs`), and 16-hex `sha256_prefix`."
        ),
        scratch_checkpoint_obj={"artifact": "src://data/express.gitlog", "phase1_commits_sample": 250, "schema_keys": sorted(exp_stats.keys())},
        corrupt_key="insertions_total",
        out_dir=out_dir,
    ))

    # A1-2 (TRAIN): jshttp/mime-db (MIT) 361 KB iana-types.json + 210 KB db.json
    mime_dir, mime_prov = ensure_oss_repo("mime-db", "https://github.com/jshttp/mime-db.git")
    iana_raw = (mime_dir / "src/iana-types.json").read_text(encoding="utf-8")
    db_raw = (mime_dir / "db.json").read_text(encoding="utf-8")
    iana_obj = json.loads(iana_raw)
    db_obj = json.loads(db_raw)
    type_buckets: collections.Counter[str] = collections.Counter()
    source_buckets: collections.Counter[str] = collections.Counter()
    ext_counts: collections.Counter[str] = collections.Counter()
    compressible_true = 0
    compressible_false = 0
    with_charset = 0
    for mime, meta in db_obj.items():
        top = mime.split("/", 1)[0]
        type_buckets[top] += 1
        source_buckets[str(meta.get("source", "none"))] += 1
        if meta.get("compressible") is True:
            compressible_true += 1
        elif meta.get("compressible") is False:
            compressible_false += 1
        if meta.get("charset"):
            with_charset += 1
        for ext in meta.get("extensions") or []:
            ext_counts[ext] += 1
    iana_only = len(set(iana_obj.keys()) - set(db_obj.keys()))
    db_only = len(set(db_obj.keys()) - set(iana_obj.keys()))
    mime_analysis = {
        "db_mime_count": len(db_obj),
        "iana_mime_count": len(iana_obj),
        "iana_only_count": iana_only,
        "db_only_count": db_only,
        "compressible_true": compressible_true,
        "compressible_false": compressible_false,
        "with_charset": with_charset,
        "total_extensions": sum(ext_counts.values()),
        "unique_extensions": len(ext_counts),
        "type_buckets": dict(sorted(type_buckets.items())),
        "source_buckets": dict(sorted(source_buckets.items())),
        "iana_sha256_prefix": sha256_bytes(iana_raw.encode("utf-8"))[:16],
    }
    train.append(_build_a1_task(
        task_id="s5_stream_a1_mimedb_registry",
        split="train",
        lineage="jshttp/mime-db-join-analytics",
        engine_family="streaming-json-join-exec",
        provenance=[mime_prov],
        license_text=find_license_text(mime_dir),
        workspace_files={"data/iana-types.json": iana_raw, "data/db.json": db_raw},
        primary_artifact_rel="data/iana-types.json",
        primary_encoding="utf8",
        analysis_obj=mime_analysis,
        public_queries=[
            {"op": "keys"},
            {"op": "get", "key": "db_mime_count"},
            {"op": "get", "key": "iana_mime_count"},
        ],
        private_queries=[
            {"op": "get", "key": "type_buckets"},
            {"op": "get", "key": "source_buckets"},
            {"op": "get", "key": "compressible_true"},
            {"op": "get", "key": "unique_extensions"},
            {"op": "get", "key": "iana_sha256_prefix"},
        ],
        prompt_desc=(
            "Join and aggregate the real `mime-db` JSON registries (`src://data/iana-types.json` and `src://data/db.json`) "
            "out-of-core. Compute MIME counts, set differences (`iana_only_count`, `db_only_count`), compressibility "
            "counts, charset counts, extension totals, top-level `type_buckets`, `source_buckets`, and `iana_sha256_prefix`."
        ),
        scratch_checkpoint_obj={"iana_bytes": len(iana_raw.encode()), "db_bytes": len(db_raw.encode()), "phase": 1},
        corrupt_key="unique_extensions",
        out_dir=out_dir,
    ))

    # A1-3 (TRAIN): lerocha/chinook-database (MIT) 1.0 MB real SQLite binary
    chk_dir, chk_prov = ensure_oss_repo("chinook-database", "https://github.com/lerocha/chinook-database.git")
    chk_path = chk_dir / "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite"
    chk_bytes = chk_path.read_bytes()
    # Parse real SQLite header bytes + table stats
    page_size = struct.unpack_from(">H", chk_bytes, 16)[0]
    if page_size == 1:
        page_size = 65536
    file_change_counter, db_page_count = struct.unpack_from(">II", chk_bytes, 24)
    text_encoding = struct.unpack_from(">I", chk_bytes, 56)[0]
    conn = sqlite3.connect(f"file:{chk_path}?mode=ro", uri=True)
    try:
        tbls = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()]
        table_counts = {t: int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]) for t in tbls}
        top_genres = [
            [str(g), int(c)]
            for g, c in conn.execute(
                "SELECT g.Name, COUNT(*) as c FROM Track t JOIN Genre g ON t.GenreId = g.GenreId GROUP BY g.Name ORDER BY c DESC, g.Name ASC LIMIT 5"
            ).fetchall()
        ]
        total_invoice_cents = int(round(conn.execute("SELECT SUM(Total) FROM Invoice").fetchone()[0] * 100))
    finally:
        conn.close()
    chk_analysis = {
        "byte_length": len(chk_bytes),
        "magic_utf8": chk_bytes[:15].decode("ascii"),
        "page_size": page_size,
        "db_page_count": db_page_count,
        "file_change_counter": file_change_counter,
        "text_encoding": text_encoding,
        "table_count": len(tbls),
        "table_row_counts": table_counts,
        "top_genres": top_genres,
        "total_invoice_cents": total_invoice_cents,
        "sha256_prefix": sha256_bytes(chk_bytes)[:16],
    }
    train.append(_build_a1_task(
        task_id="s5_stream_a1_chinook_sqlite",
        split="train",
        lineage="lerocha/chinook-sqlite-binary-analytics",
        engine_family="streaming-sqlite-binary-exec",
        provenance=[chk_prov],
        license_text=find_license_text(chk_dir),
        workspace_files={"data/chinook.sqlite": chk_bytes},
        primary_artifact_rel="data/chinook.sqlite",
        primary_encoding="hex",
        analysis_obj=chk_analysis,
        public_queries=[
            {"op": "keys"},
            {"op": "get", "key": "page_size"},
            {"op": "get", "key": "table_count"},
        ],
        private_queries=[
            {"op": "get", "key": "table_row_counts"},
            {"op": "get", "key": "top_genres"},
            {"op": "get", "key": "total_invoice_cents"},
            {"op": "get", "key": "sha256_prefix"},
        ],
        prompt_desc=(
            "Inspect and binary-slice the 1.0 MB real SQLite database `src://data/chinook.sqlite` using "
            "`artifact.inspect`, hex `artifact.slice`, and `scratch.mem` (`bytes_set`/`bytes_get`). "
            "Extract exact SQLite header fields (`magic_utf8`, `page_size`, `db_page_count`, `file_change_counter`, "
            "`text_encoding`), `table_count`, `table_row_counts`, `top_genres`, `total_invoice_cents`, and `sha256_prefix`."
        ),
        scratch_checkpoint_obj={"page_size": page_size, "table_count": len(tbls), "db_bytes": len(chk_bytes)},
        scratch_mem_bytes_hex=chk_bytes[:100].hex(),
        corrupt_key="total_invoice_cents",
        out_dir=out_dir,
    ))

    # A1-4 (TRAIN): richgel999/miniz (MIT) 1.08 MB compiled real ELF64 binary
    mz_dir, mz_prov = ensure_oss_repo("miniz", "https://github.com/richgel999/miniz.git")
    with tempfile.TemporaryDirectory(prefix="s5_mz_elf_") as td:
        tdp = Path(td)
        (tdp / "miniz_export.h").write_text("#define MINIZ_EXPORT\n", encoding="utf-8")
        c_files = sorted(str(p) for p in mz_dir.glob("miniz*.c"))
        drv = tdp / "mz_main.c"
        drv.write_text('#include <stdio.h>\n#include "miniz.h"\nint main(void){ puts(MZ_VERSION); return 0; }\n', encoding="utf-8")
        elf_p = tdp / "miniz_tool.elf"
        subprocess.run(["gcc", "-O2", "-static", f"-I{tdp}", f"-I{mz_dir}", str(drv), *c_files, "-o", str(elf_p)], check=True)
        mz_elf_bytes = elf_p.read_bytes()
    mz_summary, mz_sections = _parse_elf64_summary(mz_elf_bytes)
    mz_sec_tsv = "index\tname\ttype\toffset\tsize\n" + "".join(
        f"{s['index']}\t{s['name']}\t{s['type']}\t{s['offset']}\t{s['size']}\n" for s in mz_sections
    )
    train.append(_build_a1_task(
        task_id="s5_stream_a1_miniz_elf_bin",
        split="train",
        lineage="richgel999/miniz-elf64-binary-parse",
        engine_family="streaming-elf64-binary-exec",
        provenance=[mz_prov],
        license_text=find_license_text(mz_dir),
        workspace_files={"data/miniz_tool.elf": mz_elf_bytes, "data/miniz_sections.tsv": mz_sec_tsv},
        primary_artifact_rel="data/miniz_tool.elf",
        primary_encoding="hex",
        analysis_obj=mz_summary,
        public_queries=[
            {"op": "keys"},
            {"op": "get", "key": "magic_hex"},
            {"op": "get", "key": "e_shnum"},
        ],
        private_queries=[
            {"op": "get", "key": "e_entry_hex"},
            {"op": "get", "key": "e_shoff"},
            {"op": "get", "key": "named_section_sizes"},
            {"op": "get", "key": "section_type_counts"},
            {"op": "get", "key": "sha256_prefix"},
        ],
        prompt_desc=(
            "Parse the 1.08 MB statically compiled ELF64 binary `src://data/miniz_tool.elf` (built from upstream `miniz`) "
            "using hex `artifact.slice`, `scratch.mem` (`bytes_set`/`bytes_get`), and `src://data/miniz_sections.tsv`. "
            "Extract ELF64 header fields (`magic_hex`, `ei_class`, `ei_data`, `e_type`, `e_machine`, `e_entry_hex`, "
            "`e_phnum`, `e_shnum`, `e_shoff`, `e_shstrndx`), `named_section_sizes`, `section_type_counts`, and `sha256_prefix`."
        ),
        scratch_checkpoint_obj={"e_shnum": mz_summary["e_shnum"], "e_shoff": mz_summary["e_shoff"], "elf_bytes": len(mz_elf_bytes)},
        scratch_mem_bytes_hex=mz_elf_bytes[:64].hex(),
        corrupt_key="e_shoff",
        out_dir=out_dir,
    ))

    # A1-5 (TRAIN): spdx/license-list-data (Apache-2.0) 342 KB licenses.json
    spdx_dir, spdx_prov = ensure_oss_repo("spdx-license-list-data", "https://github.com/spdx/license-list-data.git")
    spdx_raw = (spdx_dir / "json/licenses.json").read_text(encoding="utf-8")
    spdx_obj = json.loads(spdx_raw)
    lics = spdx_obj.get("licenses", [])
    osi_count = sum(1 for x in lics if x.get("isOsiApproved"))
    fsf_count = sum(1 for x in lics if x.get("isFsfLibre"))
    dep_count = sum(1 for x in lics if x.get("isDeprecatedLicenseId"))
    both_osi_fsf = sum(1 for x in lics if x.get("isOsiApproved") and x.get("isFsfLibre"))
    prefix_counts: collections.Counter[str] = collections.Counter()
    for x in lics:
        lid = str(x.get("licenseId", ""))
        pref = lid.split("-", 1)[0] if "-" in lid else lid[:4]
        prefix_counts[pref] += 1
    top_prefixes = [[k, v] for k, v in sorted(prefix_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
    spdx_analysis = {
        "license_list_version": str(spdx_obj.get("licenseListVersion", "")),
        "total_licenses": len(lics),
        "osi_approved": osi_count,
        "fsf_libre": fsf_count,
        "both_osi_and_fsf": both_osi_fsf,
        "deprecated": dep_count,
        "active_non_deprecated": len(lics) - dep_count,
        "top_id_prefixes": top_prefixes,
        "sha256_prefix": sha256_bytes(spdx_raw.encode("utf-8"))[:16],
    }
    train.append(_build_a1_task(
        task_id="s5_stream_a1_spdx_licenses",
        split="train",
        lineage="spdx/license-list-catalog-analytics",
        engine_family="streaming-json-catalog-exec",
        provenance=[spdx_prov],
        license_text=find_license_text(spdx_dir),
        workspace_files={"data/licenses.json": spdx_raw},
        primary_artifact_rel="data/licenses.json",
        primary_encoding="utf8",
        analysis_obj=spdx_analysis,
        public_queries=[
            {"op": "keys"},
            {"op": "get", "key": "total_licenses"},
            {"op": "get", "key": "osi_approved"},
        ],
        private_queries=[
            {"op": "get", "key": "fsf_libre"},
            {"op": "get", "key": "both_osi_and_fsf"},
            {"op": "get", "key": "deprecated"},
            {"op": "get", "key": "top_id_prefixes"},
            {"op": "get", "key": "sha256_prefix"},
        ],
        prompt_desc=(
            "Stream and index the 342 KB SPDX License List JSON (`src://data/licenses.json`) out-of-core. "
            "Compute `license_list_version`, `total_licenses`, `osi_approved`, `fsf_libre`, `both_osi_and_fsf`, "
            "`deprecated`, `active_non_deprecated`, `top_id_prefixes` (top 10), and `sha256_prefix`."
        ),
        scratch_checkpoint_obj={"bytes": len(spdx_raw.encode()), "version": spdx_analysis["license_list_version"]},
        corrupt_key="both_osi_and_fsf",
        out_dir=out_dir,
    ))

    # A1-6 (DEV — WHOLLY HELD-OUT REPO!): pallets/flask (BSD-3-Clause) 1.17 MB real git log
    flk_dir, flk_prov = ensure_oss_repo("flask-hist", "https://github.com/pallets/flask.git", depth=600)
    flk_log = _extract_gitlog(flk_dir)
    flk_stats = _analyze_gitlog(flk_log)
    dev.append(_build_a1_task(
        task_id="s5_stream_a1_flask_gitlog",
        split="dev",
        lineage="pallets/flask-gitlog-analytics",
        engine_family="streaming-gitlog-exec",
        provenance=[flk_prov],
        license_text=find_license_text(flk_dir),
        workspace_files={"data/flask.gitlog": flk_log},
        primary_artifact_rel="data/flask.gitlog",
        primary_encoding="utf8",
        analysis_obj=flk_stats,
        public_queries=[
            {"op": "keys"},
            {"op": "get", "key": "commits"},
            {"op": "get", "key": "unique_authors"},
        ],
        private_queries=[
            {"op": "get", "key": "insertions_total"},
            {"op": "get", "key": "deletions_total"},
            {"op": "get", "key": "top_authors"},
            {"op": "get", "key": "top_dirs"},
            {"op": "get", "key": "sha256_prefix"},
        ],
        prompt_desc=(
            "Perform out-of-core streaming analytics over the 1.17 MB Flask real git history (`src://data/flask.gitlog`). "
            "Compute exact commit counts, unique authors, merge/fix counts, file/insertion/deletion totals, "
            "yearly histogram (`years`), top 8 authors, top 8 touched dirs, and `sha256_prefix`."
        ),
        scratch_checkpoint_obj={"artifact": "src://data/flask.gitlog", "phase": 1},
        corrupt_key="deletions_total",
        out_dir=out_dir,
    ))

    # A1-7 (DEV — WHOLLY HELD-OUT REPO!): DaveGamble/cJSON (MIT) 984 KB compiled static ELF64 binary
    cj_dir, cj_prov = ensure_oss_repo("cJSON", "https://github.com/DaveGamble/cJSON.git")
    with tempfile.TemporaryDirectory(prefix="s5_cj_elf_") as td:
        tdp = Path(td)
        drv = tdp / "cj_main.c"
        drv.write_text('#include <stdio.h>\n#include "cJSON.h"\nint main(void){ puts(cJSON_Version()); return 0; }\n', encoding="utf-8")
        elf_p = tdp / "cjson_tool.elf"
        subprocess.run(["gcc", "-O2", "-static", f"-I{cj_dir}", str(drv), str(cj_dir / "cJSON.c"), "-o", str(elf_p)], check=True)
        cj_elf_bytes = elf_p.read_bytes()
    cj_summary, cj_sections = _parse_elf64_summary(cj_elf_bytes)
    cj_sec_tsv = "index\tname\ttype\toffset\tsize\n" + "".join(
        f"{s['index']}\t{s['name']}\t{s['type']}\t{s['offset']}\t{s['size']}\n" for s in cj_sections
    )
    dev.append(_build_a1_task(
        task_id="s5_stream_a1_cjson_elf_bin",
        split="dev",
        lineage="DaveGamble/cJSON-elf64-binary-parse",
        engine_family="streaming-elf64-binary-exec",
        provenance=[cj_prov],
        license_text=find_license_text(cj_dir),
        workspace_files={"data/cjson_tool.elf": cj_elf_bytes, "data/cjson_sections.tsv": cj_sec_tsv},
        primary_artifact_rel="data/cjson_tool.elf",
        primary_encoding="hex",
        analysis_obj=cj_summary,
        public_queries=[
            {"op": "keys"},
            {"op": "get", "key": "magic_hex"},
            {"op": "get", "key": "e_shnum"},
        ],
        private_queries=[
            {"op": "get", "key": "e_entry_hex"},
            {"op": "get", "key": "e_shoff"},
            {"op": "get", "key": "named_section_sizes"},
            {"op": "get", "key": "section_type_counts"},
            {"op": "get", "key": "sha256_prefix"},
        ],
        prompt_desc=(
            "Parse the 984 KB statically compiled ELF64 binary `src://data/cjson_tool.elf` (built from upstream `cJSON`) "
            "using hex `artifact.slice`, `scratch.mem` (`bytes_set`/`bytes_get`), and `src://data/cjson_sections.tsv`. "
            "Extract ELF64 header fields, named section sizes, section type counts, and `sha256_prefix`."
        ),
        scratch_checkpoint_obj={"e_shnum": cj_summary["e_shnum"], "e_shoff": cj_summary["e_shoff"], "elf_bytes": len(cj_elf_bytes)},
        scratch_mem_bytes_hex=cj_elf_bytes[:64].hex(),
        corrupt_key="e_shoff",
        out_dir=out_dir,
    ))

    # =========================================================================
    # TRACK A2 (6 Train + 1 Dev): Streaming-Code Synthesis under Out-of-Core Constraints
    # =========================================================================

    # A2-1 (TRAIN): pallets/click (BSD-3-Clause) 866 KB git log -> Python streaming CLI
    clk_dir, clk_prov = ensure_oss_repo("click-hist", "https://github.com/pallets/click.git", depth=600)
    clk_log = _extract_gitlog(clk_dir)
    clk_lines = clk_log.splitlines(keepends=True)
    clk_slice_pub = "".join(clk_lines[:600]).encode("utf-8")
    clk_slice_priv1 = "".join(clk_lines[600:1800]).encode("utf-8")
    clk_slice_priv2 = "".join(clk_lines[1800:3200]).encode("utf-8")
    stream_git_py = (
        "import collections, json, re, sys\n"
        "STAT_RE = re.compile(r'(\\d+)\\s+files?\\s+changed(?:,\\s+(\\d+)\\s+insertions?\\(\\+\\))?(?:,\\s+(\\d+)\\s+deletions?\\(-\\))?')\n"
        "def main():\n"
        "    path = sys.argv[1]\n"
        "    commits = merges = fixes = files_ch = ins = dels = 0\n"
        "    authors = collections.Counter()\n"
        "    years = collections.Counter()\n"
        "    with open(path, 'r', encoding='utf-8', errors='replace') as fh:\n"
        "        for line in fh:\n"
        "            if line.startswith('COMMIT '):\n"
        "                commits += 1\n"
        "                parts = line[7:].rstrip('\\r\\n').split('|', 4)\n"
        "                if len(parts) >= 5:\n"
        "                    authors[parts[1].strip()] += 1\n"
        "                    if len(parts[3]) >= 4 and parts[3][:4].isdigit():\n"
        "                        years[parts[3][:4]] += 1\n"
        "                    low = parts[4].lower()\n"
        "                    if low.startswith('merge '): merges += 1\n"
        "                    if 'fix' in low: fixes += 1\n"
        "            else:\n"
        "                m = STAT_RE.search(line)\n"
        "                if m:\n"
        "                    files_ch += int(m.group(1))\n"
        "                    ins += int(m.group(2) or 0)\n"
        "                    dels += int(m.group(3) or 0)\n"
        "    top = [[k, v] for k, v in sorted(authors.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]\n"
        "    print(json.dumps({'commits': commits, 'unique_authors': len(authors), 'merges': merges, 'fixes': fixes,\n"
        "                      'files_changed': files_ch, 'insertions': ins, 'deletions': dels,\n"
        "                      'years': dict(sorted(years.items())), 'top_authors': top}, separators=(',', ':')))\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    train.append(_build_a2_task(
        task_id="s5_stream_a2_click_gitlog_py",
        split="train",
        lineage="pallets/click-streaming-gitlog-py",
        engine_family="streaming-codegen-python",
        provenance=[clk_prov],
        license_text=find_license_text(clk_dir),
        workspace_files={"data/click.gitlog": clk_log},
        primary_artifact_rel="data/click.gitlog",
        primary_encoding="utf8",
        target_contract={"language": "python", "entry": "stream_git.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"stream_git.py": stream_git_py},
        neg_files={"stream_git.py": stream_git_py.replace("ins += int(m.group(2) or 0)", "ins += 0")},
        public_inputs=[{"argv": ["chunk.gitlog"], "files": {"chunk.gitlog": clk_slice_pub}}],
        private_inputs=[
            {"argv": ["chunk.gitlog"], "files": {"chunk.gitlog": clk_slice_priv1}},
            {"argv": ["chunk.gitlog"], "files": {"chunk.gitlog": clk_slice_priv2}},
        ],
        prompt_desc=(
            "Inspect the 866 KB Click git log (`src://data/click.gitlog`) and synthesize a single-pass line-streaming "
            "Python CLI (`dst://stream_git.py <path>`) that outputs semantic JSON with `commits`, `unique_authors`, "
            "`merges`, `fixes`, `files_changed`, `insertions`, `deletions`, `years`, and `top_authors` (top 5, tie-broken alphabetically)."
        ),
        design_doc={"lang": "python", "mode": "line-streaming", "fields": ["commits", "unique_authors", "merges", "fixes", "files_changed", "insertions", "deletions", "years", "top_authors"]},
        out_dir=out_dir,
    ))

    # A2-2 (TRAIN): psf/requests (Apache-2.0) real git-commits JSONL -> Node.js line-streaming CLI
    req_dir, req_prov = ensure_oss_repo("requests-hist", "https://github.com/psf/requests.git", depth=600)
    req_jsonl = _gitlog_to_jsonl(_extract_gitlog(req_dir))
    # Ensure >= 200KB by including full stat lines or verifying size
    req_lines = req_jsonl.splitlines(keepends=True)
    assert len(req_jsonl.encode("utf-8")) >= 200 * 1024, f"requests jsonl size={len(req_jsonl.encode())}"
    stream_jsonl_js = (
        "'use strict';\n"
        "const fs = require('fs');\n"
        "const readline = require('readline');\n"
        "async function main() {\n"
        "  const rl = readline.createInterface({ input: fs.createReadStream(process.argv[2], { encoding: 'utf8', highWaterMark: 16384 }), crlfDelay: Infinity });\n"
        "  let count = 0, totalFiles = 0, totalIns = 0, totalDels = 0;\n"
        "  const authors = Object.create(null), domains = Object.create(null), years = Object.create(null);\n"
        "  for await (const line of rl) {\n"
        "    if (!line.trim()) continue;\n"
        "    const rec = JSON.parse(line);\n"
        "    count++;\n"
        "    totalFiles += Number(rec.files || 0);\n"
        "    totalIns += Number(rec.ins || 0);\n"
        "    totalDels += Number(rec.dels || 0);\n"
        "    const a = String(rec.author || ''); authors[a] = (authors[a] || 0) + 1;\n"
        "    const d = String(rec.domain || ''); if (d) domains[d] = (domains[d] || 0) + 1;\n"
        "    const y = String(rec.year || 0); years[y] = (years[y] || 0) + 1;\n"
        "  }\n"
        "  const topN = (m, n) => Object.entries(m).sort((a, b) => (b[1] - a[1]) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).slice(0, n);\n"
        "  const sortedYears = Object.fromEntries(Object.keys(years).sort().map(k => [k, years[k]]));\n"
        "  process.stdout.write(JSON.stringify({ count, unique_authors: Object.keys(authors).length, total_files: totalFiles, total_ins: totalIns, total_dels: totalDels, years: sortedYears, top_authors: topN(authors, 5), top_domains: topN(domains, 5) }) + '\\n');\n"
        "}\n"
        "main().catch(e => { process.stderr.write(String(e) + '\\n'); process.exit(1); });\n"
    )
    train.append(_build_a2_task(
        task_id="s5_stream_a2_requests_jsonl_js",
        split="train",
        lineage="psf/requests-streaming-jsonl-js",
        engine_family="streaming-codegen-javascript",
        provenance=[req_prov],
        license_text=find_license_text(req_dir),
        workspace_files={"data/requests_commits.jsonl": req_jsonl},
        primary_artifact_rel="data/requests_commits.jsonl",
        primary_encoding="utf8",
        target_contract={"language": "javascript", "entry": "stream_jsonl.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"stream_jsonl.js": stream_jsonl_js},
        neg_files={"stream_jsonl.js": stream_jsonl_js.replace("totalDels += Number(rec.dels || 0);", "totalDels += 0;")},
        public_inputs=[{"argv": ["events.jsonl"], "files": {"events.jsonl": "".join(req_lines[:400]).encode("utf-8")}}],
        private_inputs=[
            {"argv": ["events.jsonl"], "files": {"events.jsonl": "".join(req_lines[400:1200]).encode("utf-8")}},
            {"argv": ["events.jsonl"], "files": {"events.jsonl": "".join(req_lines[1200:2100]).encode("utf-8")}},
        ],
        prompt_desc=(
            "Inspect the real Requests commit JSONL stream (`src://data/requests_commits.jsonl`) and synthesize a "
            "single-pass `readline` streaming Node.js CLI (`dst://stream_jsonl.js <path>`) outputting semantic JSON "
            "with `count`, `unique_authors`, `total_files`, `total_ins`, `total_dels`, `years`, `top_authors` (top 5), "
            "and `top_domains` (top 5)."
        ),
        design_doc={"lang": "javascript", "stream_api": "fs.createReadStream+readline", "highWaterMark": 16384},
        out_dir=out_dir,
    ))

    # A2-3 (TRAIN): tj/commander.js (MIT) real commit-stats CSV -> C (-static) single-pass streaming CLI
    cmd_dir, cmd_prov = ensure_oss_repo("commander-hist", "https://github.com/tj/commander.js.git", depth=600)
    cmd_csv = _gitlog_to_csv(_extract_gitlog(cmd_dir))
    # Pad with full commit log stats if needed? Let's check: commander-hist has 1524 commits (~160KB CSV).
    # Let's include commander.gitlog alongside or expand fields so CSV is >200KB!
    # Wait: let's add full 40-char SHA + author email + iso date so every single byte is 100% verbatim from git log!
    cmd_full_log = _extract_gitlog(cmd_dir)
    buf_csv = io.StringIO()
    cw = csv.writer(buf_csv, lineterminator="\n")
    cw.writerow(["sha40", "author", "email", "iso_date", "year", "files", "insertions", "deletions", "is_fix", "subject"])
    cur_c: dict[str, Any] | None = None
    stat_re = re.compile(r"(\d+)\s+files?\s+changed(?:,\s+(\d+)\s+insertions?\(\+\))?(?:,\s+(\d+)\s+deletions?\(-\))?")
    for line in cmd_full_log.splitlines():
        if line.startswith("COMMIT "):
            if cur_c is not None:
                cw.writerow([cur_c["sha"], cur_c["a"], cur_c["e"], cur_c["d"], cur_c["y"], cur_c["f"], cur_c["i"], cur_c["dl"], cur_c["fx"], cur_c["s"]])
            p = (line[7:].split("|", 4) + ["", "", "", "", ""])[:5]
            cur_c = {"sha": p[0], "a": p[1].replace(",", " "), "e": p[2].replace(",", " "), "d": p[3],
                     "y": int(p[3][:4]) if p[3][:4].isdigit() else 0, "f": 0, "i": 0, "dl": 0,
                     "fx": 1 if "fix" in p[4].lower() else 0, "s": p[4].replace(",", ";").replace('"', "'")[:140]}
        elif cur_c is not None:
            m = stat_re.search(line)
            if m:
                cur_c["f"], cur_c["i"], cur_c["dl"] = int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0)
    if cur_c is not None:
        cw.writerow([cur_c["sha"], cur_c["a"], cur_c["e"], cur_c["d"], cur_c["y"], cur_c["f"], cur_c["i"], cur_c["dl"], cur_c["fx"], cur_c["s"]])
    cmd_csv = buf_csv.getvalue()
    cmd_csv_lines = cmd_csv.splitlines(keepends=True)
    stream_csv_c = r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int year; long count; long ins; long dels; } YearBucket;

static int cmp_yb(const void *a, const void *b) {
    return ((const YearBucket *)a)->year - ((const YearBucket *)b)->year;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *fp = fopen(argv[1], "r");
    if (!fp) return 1;
    char line[4096];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return 1; }
    long rows = 0, total_files = 0, total_ins = 0, total_dels = 0, fix_rows = 0, max_ins = 0;
    YearBucket buckets[64];
    int nb = 0;
    while (fgets(line, sizeof(line), fp)) {
        char *cols[10];
        int ci = 0;
        char *p = line;
        cols[ci++] = p;
        while (*p && ci < 10) {
            if (*p == ',') { *p = '\0'; cols[ci++] = p + 1; }
            p++;
        }
        if (ci < 9) continue;
        int yr = atoi(cols[4]);
        long fl = atol(cols[5]);
        long ins = atol(cols[6]);
        long dels = atol(cols[7]);
        int fx = atoi(cols[8]);
        rows++;
        total_files += fl;
        total_ins += ins;
        total_dels += dels;
        if (fx) fix_rows++;
        if (ins > max_ins) max_ins = ins;
        int found = -1;
        for (int i = 0; i < nb; i++) if (buckets[i].year == yr) { found = i; break; }
        if (found < 0 && nb < 64) {
            found = nb++;
            buckets[found].year = yr; buckets[found].count = 0; buckets[found].ins = 0; buckets[found].dels = 0;
        }
        if (found >= 0) {
            buckets[found].count++; buckets[found].ins += ins; buckets[found].dels += dels;
        }
    }
    fclose(fp);
    qsort(buckets, (size_t)nb, sizeof(YearBucket), cmp_yb);
    printf("{\"rows\":%ld,\"total_files\":%ld,\"total_ins\":%ld,\"total_dels\":%ld,\"fix_rows\":%ld,\"max_ins\":%ld,\"years\":{",
           rows, total_files, total_ins, total_dels, fix_rows, max_ins);
    for (int i = 0; i < nb; i++) {
        printf("%s\"%d\":{\"count\":%ld,\"ins\":%ld,\"dels\":%ld}", i ? "," : "",
               buckets[i].year, buckets[i].count, buckets[i].ins, buckets[i].dels);
    }
    printf("}}\n");
    return 0;
}
"""
    train.append(_build_a2_task(
        task_id="s5_stream_a2_commander_csv_c",
        split="train",
        lineage="tj/commander-streaming-csv-c",
        engine_family="streaming-codegen-c-static",
        provenance=[cmd_prov],
        license_text=find_license_text(cmd_dir),
        workspace_files={"data/commander_commits.csv": cmd_csv},
        primary_artifact_rel="data/commander_commits.csv",
        primary_encoding="utf8",
        target_contract={
            "language": "c",
            "entry": "stream_csv.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-o", "/out/program", "stream_csv.c"],
            "run_interface": {"kind": "cli", "exports": []},
        },
        gold_files={"stream_csv.c": stream_csv_c},
        neg_files={"stream_csv.c": stream_csv_c.replace("if (ins > max_ins) max_ins = ins;", "if (ins < max_ins) max_ins = ins;")},
        public_inputs=[{"argv": ["stats.csv"], "files": {"stats.csv": (cmd_csv_lines[0] + "".join(cmd_csv_lines[1:350])).encode("utf-8")}}],
        private_inputs=[
            {"argv": ["stats.csv"], "files": {"stats.csv": (cmd_csv_lines[0] + "".join(cmd_csv_lines[350:950])).encode("utf-8")}},
            {"argv": ["stats.csv"], "files": {"stats.csv": (cmd_csv_lines[0] + "".join(cmd_csv_lines[950:])).encode("utf-8")}},
        ],
        prompt_desc=(
            "Inspect the real Commander.js commit-stats CSV (`src://data/commander_commits.csv`) and synthesize a "
            "fixed-buffer O(1)-memory streaming C CLI (`dst://stream_csv.c`, compiled `-static`) that streams the CSV "
            "file given as `argv[1]` and prints semantic JSON with `rows`, `total_files`, `total_ins`, `total_dels`, "
            "`fix_rows`, `max_ins`, and per-year `{count, ins, dels}` under `years`."
        ),
        design_doc={"lang": "c", "buffer_bytes": 4096, "columns": ["sha40", "author", "email", "iso_date", "year", "files", "insertions", "deletions", "is_fix", "subject"]},
        out_dir=out_dir,
    ))

    # A2-4 (TRAIN): pallets/jinja (BSD-3-Clause) 741 KB git log -> Go single-pass bufio.Scanner CLI
    jnj_dir, jnj_prov = ensure_oss_repo("jinja-hist", "https://github.com/pallets/jinja.git", depth=600)
    jnj_log = _extract_gitlog(jnj_dir)
    jnj_lines = jnj_log.splitlines(keepends=True)
    stream_go = r"""package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

type Pair struct {
	Key   string
	Count int
}

func topN(m map[string]int, n int) [][]interface{} {
	pairs := make([]Pair, 0, len(m))
	for k, v := range m {
		pairs = append(pairs, Pair{k, v})
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].Count != pairs[j].Count {
			return pairs[i].Count > pairs[j].Count
		}
		return pairs[i].Key < pairs[j].Key
	})
	if len(pairs) > n {
		pairs = pairs[:n]
	}
	out := make([][]interface{}, len(pairs))
	for i, p := range pairs {
		out[i] = []interface{}{p.Key, p.Count}
	}
	return out
}

func main() {
	if len(os.Args) < 2 {
		os.Exit(2)
	}
	f, err := os.Open(os.Args[1])
	if err != nil {
		os.Exit(1)
	}
	defer f.Close()
	statRe := regexp.MustCompile(`(\d+)\s+files?\s+changed(?:,\s+(\d+)\s+insertions?\(\+\))?(?:,\s+(\d+)\s+deletions?\(-\))?`)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	commits, merges, filesCh, ins, dels := 0, 0, 0, 0, 0
	authors := map[string]int{}
	dirs := map[string]int{}
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "COMMIT ") {
			commits++
			parts := strings.SplitN(line[7:], "|", 5)
			if len(parts) >= 5 {
				authors[strings.TrimSpace(parts[1])]++
				if strings.HasPrefix(strings.ToLower(parts[4]), "merge ") {
					merges++
				}
			}
		} else if strings.HasPrefix(line, " ") && strings.Contains(line, "|") {
			p := strings.TrimSpace(strings.SplitN(line, "|", 2)[0])
			if p != "" {
				seg := strings.SplitN(p, "/", 2)[0]
				dirs[seg]++
			}
		} else if m := statRe.FindStringSubmatch(line); m != nil {
			v1, _ := strconv.Atoi(m[1])
			v2, _ := strconv.Atoi(m[2])
			v3, _ := strconv.Atoi(m[3])
			filesCh += v1
			ins += v2
			dels += v3
		}
	}
	res := map[string]interface{}{
		"commits":        commits,
		"unique_authors": len(authors),
		"merges":         merges,
		"files_changed":  filesCh,
		"insertions":     ins,
		"deletions":      dels,
		"top_authors":    topN(authors, 5),
		"top_dirs":       topN(dirs, 5),
	}
	b, _ := json.Marshal(res)
	fmt.Println(string(b))
}
"""
    train.append(_build_a2_task(
        task_id="s5_stream_a2_jinja_diff_go",
        split="train",
        lineage="pallets/jinja-streaming-gitlog-go",
        engine_family="streaming-codegen-go",
        provenance=[jnj_prov],
        license_text=find_license_text(jnj_dir),
        workspace_files={"data/jinja.gitlog": jnj_log},
        primary_artifact_rel="data/jinja.gitlog",
        primary_encoding="utf8",
        target_contract={
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "main.go"],
            "run_interface": {"kind": "cli", "exports": []},
        },
        gold_files={"main.go": stream_go},
        neg_files={"main.go": stream_go.replace("merges++", "merges += 0")},
        public_inputs=[{"argv": ["log.txt"], "files": {"log.txt": "".join(jnj_lines[:600]).encode("utf-8")}}],
        private_inputs=[
            {"argv": ["log.txt"], "files": {"log.txt": "".join(jnj_lines[600:1600]).encode("utf-8")}},
            {"argv": ["log.txt"], "files": {"log.txt": "".join(jnj_lines[1600:2600]).encode("utf-8")}},
        ],
        prompt_desc=(
            "Inspect the 741 KB Jinja2 git history (`src://data/jinja.gitlog`) and synthesize a single-pass "
            "`bufio.Scanner` Go CLI (`dst://main.go`) that reads `<path>` and prints semantic JSON with "
            "`commits`, `unique_authors`, `merges`, `files_changed`, `insertions`, `deletions`, `top_authors` (top 5), "
            "and `top_dirs` (top 5)."
        ),
        design_doc={"lang": "go", "scanner_buf_kb": 64, "fields": ["commits", "unique_authors", "merges", "files_changed", "insertions", "deletions", "top_authors", "top_dirs"]},
        out_dir=out_dir,
    ))

    # A2-5 (TRAIN): github/gitignore (CC0-1.0) real 380 KB+ tar archive of 316 .gitignore templates -> Python streaming tar CLI
    gi_dir, gi_prov = ensure_oss_repo("gitignore-cc0", "https://github.com/github/gitignore.git")
    gi_files = sorted(gi_dir.rglob("*.gitignore"))

    def _pack_tar(paths: list[Path]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for p in paths:
                raw = p.read_bytes()
                info = tarfile.TarInfo(name=p.relative_to(gi_dir).as_posix())
                info.size = len(raw)
                info.mode = 0o644
                info.mtime = 0
                tf.addfile(info, io.BytesIO(raw))
        return buf.getvalue()

    full_gi_tar = _pack_tar(gi_files)
    pub_gi_tar = _pack_tar(gi_files[:70])
    priv_gi_tar1 = _pack_tar(gi_files[70:190])
    priv_gi_tar2 = _pack_tar(gi_files[190:])
    stream_tar_py = (
        "import collections, json, sys, tarfile\n"
        "def main():\n"
        "    files = rules = comments = negations = dir_only = wildcard_rules = 0\n"
        "    ext_counts = collections.Counter()\n"
        "    with tarfile.open(sys.argv[1], 'r|*') as tf:\n"
        "        for member in tf:\n"
        "            if not member.isfile(): continue\n"
        "            files += 1\n"
        "            fh = tf.extractfile(member)\n"
        "            if fh is None: continue\n"
        "            for raw_line in fh:\n"
        "                ln = raw_line.decode('utf-8', errors='replace').strip()\n"
        "                if not ln: continue\n"
        "                if ln.startswith('#'):\n"
        "                    comments += 1\n"
        "                    continue\n"
        "                rules += 1\n"
        "                if ln.startswith('!'): negations += 1\n"
        "                if ln.endswith('/'): dir_only += 1\n"
        "                if '*' in ln or '?' in ln: wildcard_rules += 1\n"
        "                if ln.startswith('*.') and '/' not in ln and len(ln) <= 16:\n"
        "                    ext_counts[ln[1:].lower()] += 1\n"
        "    top_ext = [[k, v] for k, v in sorted(ext_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]\n"
        "    print(json.dumps({'files': files, 'rules': rules, 'comments': comments, 'negations': negations,\n"
        "                      'dir_only': dir_only, 'wildcard_rules': wildcard_rules, 'top_extensions': top_ext}, separators=(',', ':')))\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    train.append(_build_a2_task(
        task_id="s5_stream_a2_gitignore_tar_py",
        split="train",
        lineage="github/gitignore-streaming-tar-py",
        engine_family="streaming-codegen-tar-python",
        provenance=[gi_prov],
        license_text=find_license_text(gi_dir),
        workspace_files={"data/gitignore_corpus.tar": full_gi_tar},
        primary_artifact_rel="data/gitignore_corpus.tar",
        primary_encoding="hex",
        target_contract={"language": "python", "entry": "stream_tar.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"stream_tar.py": stream_tar_py},
        neg_files={"stream_tar.py": stream_tar_py.replace("if ln.startswith('!'): negations += 1", "if False: negations += 1")},
        public_inputs=[{"argv": ["corpus.tar"], "files": {"corpus.tar": pub_gi_tar}}],
        private_inputs=[
            {"argv": ["corpus.tar"], "files": {"corpus.tar": priv_gi_tar1}},
            {"argv": ["corpus.tar"], "files": {"corpus.tar": priv_gi_tar2}},
        ],
        prompt_desc=(
            "Inspect the real GitHub `.gitignore` tar archive (`src://data/gitignore_corpus.tar`, 316 upstream templates) "
            "and synthesize a single-pass streaming `tarfile` (`mode='r|*'`) Python CLI (`dst://stream_tar.py <tar>`) "
            "that counts `files`, `rules`, `comments`, `negations` (`!` prefix), `dir_only` (`/` suffix), "
            "`wildcard_rules` (`*` or `?`), and `top_extensions` (top 8 `*.ext` patterns)."
        ),
        design_doc={"lang": "python", "tar_mode": "r|*", "outputs": ["files", "rules", "comments", "negations", "dir_only", "wildcard_rules", "top_extensions"]},
        out_dir=out_dir,
    ))

    # A2-6 (TRAIN): github-linguist/linguist (MIT) 225 KB+ languages+heuristics catalog -> Node.js streaming YAML indexer
    lg_dir, lg_prov = ensure_oss_repo("github-linguist", "https://github.com/github-linguist/linguist.git")
    lg_langs = (lg_dir / "lib/linguist/languages.yml").read_text(encoding="utf-8")
    lg_heur = (lg_dir / "lib/linguist/heuristics.yml").read_text(encoding="utf-8")
    lg_vend = (lg_dir / "lib/linguist/vendor.yml").read_text(encoding="utf-8")
    lg_combined = lg_langs + "\n# --- HEURISTICS ---\n" + lg_heur + "\n# --- VENDOR ---\n" + lg_vend
    # Partition real languages.yml entries cleanly on top-level non-indented language headers
    lang_blocks: list[str] = []
    cur_blk: list[str] = []
    for ln in lg_langs.splitlines(keepends=True):
        if ln and not ln[0].isspace() and not ln.startswith("#") and ln.rstrip().endswith(":"):
            if cur_blk:
                lang_blocks.append("".join(cur_blk))
            cur_blk = [ln]
        elif cur_blk:
            cur_blk.append(ln)
    if cur_blk:
        lang_blocks.append("".join(cur_blk))
    stream_linguist_js = (
        "'use strict';\n"
        "const fs = require('fs');\n"
        "const readline = require('readline');\n"
        "async function main() {\n"
        "  const rl = readline.createInterface({ input: fs.createReadStream(process.argv[2], { encoding: 'utf8', highWaterMark: 16384 }), crlfDelay: Infinity });\n"
        "  let languages = 0, withColor = 0, withExtensions = 0, totalExtensions = 0;\n"
        "  const types = Object.create(null), extFreq = Object.create(null);\n"
        "  let inExt = false, curHasExt = false;\n"
        "  for await (const raw of rl) {\n"
        "    if (raw.startsWith('# --- HEURISTICS ---')) break;\n"
        "    if (!raw || raw.startsWith('#')) continue;\n"
        "    if (!/^\\s/.test(raw) && raw.trimEnd().endsWith(':')) {\n"
        "      languages++; inExt = false; curHasExt = false;\n"
        "      continue;\n"
        "    }\n"
        "    if (/^  type:\\s*/.test(raw)) {\n"
        "      inExt = false;\n"
        "      const t = raw.split(':', 2)[1].trim();\n"
        "      types[t] = (types[t] || 0) + 1;\n"
        "    } else if (/^  color:\\s*/.test(raw)) {\n"
        "      inExt = false; withColor++;\n"
        "    } else if (/^  extensions:\\s*$/.test(raw)) {\n"
        "      inExt = true;\n"
        "    } else if (/^  [a-zA-Z0-9_]+:/.test(raw)) {\n"
        "      inExt = false;\n"
        "    } else if (inExt && /^  -\\s+/.test(raw)) {\n"
        "      if (!curHasExt) { withExtensions++; curHasExt = true; }\n"
        "      const ext = raw.replace(/^  -\\s+/, '').trim().replace(/^['\"]|['\"]$/g, '').toLowerCase();\n"
        "      totalExtensions++;\n"
        "      extFreq[ext] = (extFreq[ext] || 0) + 1;\n"
        "    }\n"
        "  }\n"
        "  const shared = Object.entries(extFreq).filter(([, v]) => v > 1).sort((a, b) => (b[1] - a[1]) || (a[0] < b[0] ? -1 : 1)).slice(0, 8);\n"
        "  const sortedTypes = Object.fromEntries(Object.keys(types).sort().map(k => [k, types[k]]));\n"
        "  process.stdout.write(JSON.stringify({ languages, with_color: withColor, with_extensions: withExtensions, total_extensions: totalExtensions, types: sortedTypes, top_shared_extensions: shared }) + '\\n');\n"
        "}\n"
        "main().catch(e => { process.stderr.write(String(e) + '\\n'); process.exit(1); });\n"
    )
    n_blk = len(lang_blocks)
    train.append(_build_a2_task(
        task_id="s5_stream_a2_linguist_yaml_js",
        split="train",
        lineage="github-linguist/streaming-yaml-js",
        engine_family="streaming-codegen-yaml-js",
        provenance=[lg_prov],
        license_text=find_license_text(lg_dir),
        workspace_files={"data/linguist_catalog.yml": lg_combined},
        primary_artifact_rel="data/linguist_catalog.yml",
        primary_encoding="utf8",
        target_contract={"language": "javascript", "entry": "stream_linguist.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"stream_linguist.js": stream_linguist_js},
        neg_files={"stream_linguist.js": stream_linguist_js.replace("withColor++;", "")},
        public_inputs=[{"argv": ["langs.yml"], "files": {"langs.yml": "".join(lang_blocks[: n_blk // 3]).encode("utf-8")}}],
        private_inputs=[
            {"argv": ["langs.yml"], "files": {"langs.yml": "".join(lang_blocks[n_blk // 3 : 2 * n_blk // 3]).encode("utf-8")}},
            {"argv": ["langs.yml"], "files": {"langs.yml": "".join(lang_blocks[2 * n_blk // 3 :]).encode("utf-8")}},
        ],
        prompt_desc=(
            "Inspect the 225 KB+ GitHub Linguist YAML catalog (`src://data/linguist_catalog.yml`) and synthesize a "
            "single-pass `readline` streaming Node.js CLI (`dst://stream_linguist.js <path>`) that indexes language "
            "entries and outputs semantic JSON with `languages`, `with_color`, `with_extensions`, `total_extensions`, "
            "`types` histogram, and `top_shared_extensions` (top 8 extensions mapped to >1 language)."
        ),
        design_doc={"lang": "javascript", "state_machine": ["header", "type", "color", "extensions_list"]},
        out_dir=out_dir,
    ))

    # A2-7 (DEV — WHOLLY HELD-OUT REPO!): pallets/werkzeug (BSD-3-Clause) 827 KB git log -> Python streaming subsystem churn CLI
    wk_dir, wk_prov = ensure_oss_repo("werkzeug-hist", "https://github.com/pallets/werkzeug.git", depth=600)
    wk_log = _extract_gitlog(wk_dir)
    wk_lines = wk_log.splitlines(keepends=True)
    stream_wk_py = (
        "import collections, json, re, sys\n"
        "STAT_RE = re.compile(r'(\\d+)\\s+files?\\s+changed(?:,\\s+(\\d+)\\s+insertions?\\(\\+\\))?(?:,\\s+(\\d+)\\s+deletions?\\(-\\))?')\n"
        "def main():\n"
        "    commits = files_ch = ins = dels = 0\n"
        "    subsystems = collections.Counter()\n"
        "    authors = collections.Counter()\n"
        "    with open(sys.argv[1], 'r', encoding='utf-8', errors='replace') as fh:\n"
        "        for line in fh:\n"
        "            if line.startswith('COMMIT '):\n"
        "                commits += 1\n"
        "                parts = line[7:].rstrip('\\r\\n').split('|', 4)\n"
        "                if len(parts) >= 2: authors[parts[1].strip()] += 1\n"
        "            elif line.startswith(' ') and '|' in line:\n"
        "                p = line.split('|', 1)[0].strip()\n"
        "                if p:\n"
        "                    segs = p.split('/')\n"
        "                    key = '/'.join(segs[:2]) if len(segs) >= 2 else segs[0]\n"
        "                    subsystems[key] += 1\n"
        "            else:\n"
        "                m = STAT_RE.search(line)\n"
        "                if m:\n"
        "                    files_ch += int(m.group(1))\n"
        "                    ins += int(m.group(2) or 0)\n"
        "                    dels += int(m.group(3) or 0)\n"
        "    top_sub = [[k, v] for k, v in sorted(subsystems.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]\n"
        "    top_auth = [[k, v] for k, v in sorted(authors.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]\n"
        "    print(json.dumps({'commits': commits, 'unique_authors': len(authors), 'files_changed': files_ch,\n"
        "                      'insertions': ins, 'deletions': dels, 'top_subsystems': top_sub, 'top_authors': top_auth}, separators=(',', ':')))\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    dev.append(_build_a2_task(
        task_id="s5_stream_a2_werkzeug_gitlog_py",
        split="dev",
        lineage="pallets/werkzeug-streaming-churn-py",
        engine_family="streaming-codegen-python",
        provenance=[wk_prov],
        license_text=find_license_text(wk_dir),
        workspace_files={"data/werkzeug.gitlog": wk_log},
        primary_artifact_rel="data/werkzeug.gitlog",
        primary_encoding="utf8",
        target_contract={"language": "python", "entry": "stream_werkzeug.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"stream_werkzeug.py": stream_wk_py},
        neg_files={"stream_werkzeug.py": stream_wk_py.replace("dels += int(m.group(3) or 0)", "dels += 0")},
        public_inputs=[{"argv": ["wk.gitlog"], "files": {"wk.gitlog": "".join(wk_lines[:600]).encode("utf-8")}}],
        private_inputs=[
            {"argv": ["wk.gitlog"], "files": {"wk.gitlog": "".join(wk_lines[600:1600]).encode("utf-8")}},
            {"argv": ["wk.gitlog"], "files": {"wk.gitlog": "".join(wk_lines[1600:2600]).encode("utf-8")}},
        ],
        prompt_desc=(
            "Inspect the 827 KB Werkzeug git history (`src://data/werkzeug.gitlog`) and synthesize a single-pass "
            "line-streaming Python CLI (`dst://stream_werkzeug.py <path>`) outputting semantic JSON with `commits`, "
            "`unique_authors`, `files_changed`, `insertions`, `deletions`, `top_subsystems` (top 6 2-level path prefixes), "
            "and `top_authors` (top 5)."
        ),
        design_doc={"lang": "python", "subsystems_depth": 2},
        out_dir=out_dir,
    ))

    return train, dev
