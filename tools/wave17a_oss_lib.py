"""Shared real-OSS shallow-clone harvester, multi-file real-I/O task builder,
live handover trajectory generator, and divergence verifier for Wave 17A & RealPolyglotBench v2.

Design guarantees:
  - 100% REAL GitHub OSS repositories (records exact oss_repo, oss_ref, oss_commit, oss_license, oss_files).
  - Strictly sequential (`workers=1`), low RAM, shallow clone (`--depth 1`) into `/tmp/wave17a-oss/`
    with immediate deletion in `finally` blocks so peak disk overhead stays tiny.
  - Real native stdlib I/O capture (`realIo=True`, `_RecordingHttpProxy`, real sandboxed FS, real OS env).
  - Fault-tolerant: per-repo/per-task errors can be logged & skipped cleanly without losing progress.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multilang.execution import (  # noqa: E402
    TINKER_MULTILANG_EXECUTION_SCHEMA,
    create_multilang_session,
    export_multilang_example,
    prepare_multilang_task,
)
from tinker_py.codec import encode_readable, realize_graph  # noqa: E402
from tinker_py.execution import is_stateful_world_operation  # noqa: E402

TMP_OSS_ROOT = Path("/tmp/wave17a-oss")


def json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_license(repo_dir: Path) -> str:
    for cand in sorted(repo_dir.iterdir()):
        if not cand.is_file():
            continue
        low = cand.name.lower()
        if not any(tok in low for tok in ("license", "licence", "copying")):
            continue
        head = cand.read_text(encoding="utf-8", errors="ignore")[:2500].lower()
        if "apache license" in head and "2.0" in head:
            return "Apache-2.0"
        if "mit license" in head or "permission is hereby granted, free of charge" in head:
            return "MIT"
        if "redistribution and use in source and binary forms" in head:
            if "neither the name of" in head:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "isc license" in head:
            return "ISC"
        if "zlib" in head or "altered source versions must be plainly marked" in head:
            return "Zlib"
        if "unlicense" in head or "public domain" in head:
            return "Unlicense"
        if "boost software license" in head:
            return "BSL-1.0"
        if "mozilla public license" in head:
            return "MPL-2.0"
        if "lesser general public license" in head:
            return "LGPL"
        if "gnu general public license" in head:
            return "GPL"
        return cand.name
    return "OSS"


@contextmanager
def clone_oss_repo(repo: str, *, ref: str | None = None, timeout_s: int = 45) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Shallow-clone a real GitHub OSS repository into `/tmp/wave17a-oss/` and delete on exit."""
    TMP_OSS_ROOT.mkdir(parents=True, exist_ok=True)
    slug = repo.replace("/", "__") + (f"__{ref.replace('/', '_')}" if ref else "")
    dest = TMP_OSS_ROOT / slug
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    is_sha = bool(ref and len(ref) == 40 and all(c in "0123456789abcdefABCDEF" for c in ref))
    url = f"https://github.com/{repo}.git"
    try:
        last_err = ""
        for attempt in range(3):
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            if is_sha:
                dest.mkdir(parents=True, exist_ok=True)
                p1 = subprocess.run(["git", "init", "--quiet"], cwd=dest, capture_output=True, text=True, timeout=timeout_s, check=False)
                p2 = subprocess.run(["git", "fetch", "--depth", "1", "--quiet", url, str(ref)], cwd=dest, capture_output=True, text=True, timeout=timeout_s, check=False)
                p3 = subprocess.run(["git", "checkout", "--quiet", "FETCH_HEAD"], cwd=dest, capture_output=True, text=True, timeout=timeout_s, check=False) if p2.returncode == 0 else p2
                proc = p3 if p1.returncode == 0 else p1
            else:
                cmd = ["git", "clone", "--depth", "1", "--quiet"]
                if ref:
                    cmd.extend(["--branch", ref])
                cmd.extend([url, str(dest)])
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            if proc.returncode == 0:
                break
            last_err = proc.stderr.strip()[:400]
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"git clone {repo} (ref={ref}) failed: {last_err}")
        commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        lic = detect_license(dest)
        meta = {
            "oss_repo": repo,
            "oss_url": f"https://github.com/{repo}",
            "oss_ref": ref or "HEAD",
            "oss_commit": commit,
            "oss_license": lic,
        }
        yield dest, meta
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def cleanup_tmp_oss() -> None:
    shutil.rmtree(TMP_OSS_ROOT, ignore_errors=True)


def read_oss_files(repo_dir: Path, mapping: dict[str, str]) -> dict[str, str]:
    """Read verbatim UTF-8 source files from cloned OSS repo into `{dest_rel: text}`."""
    out: dict[str, str] = {}
    for dest_rel, src_rel in mapping.items():
        src_path = repo_dir / src_rel
        if not src_path.is_file():
            raise FileNotFoundError(f"Expected OSS file missing: {src_rel} in {repo_dir}")
        out[dest_rel] = src_path.read_text(encoding="utf-8", errors="replace")
    return out


def smart_code_load_plan(
    files: dict[str, str],
    entry_file: str,
    *,
    max_full_bytes: int = 8500,
) -> list[dict[str, Any]]:
    """Build a crisp, bounded `codeLoadPlan` (full file for small modules, outline for large OSS files)."""
    reqs: list[dict[str, Any]] = []
    for rel in sorted(files.keys()):
        if rel == entry_file:
            continue
        size = len(files[rel].encode("utf-8"))
        if size <= max_full_bytes:
            reqs.append({"path": rel})
        else:
            reqs.append({"path": rel, "mode": "outline"})
    return reqs


def _tc_msg(calls: list[tuple[str, str, dict[str, Any]]], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json_compact(args_obj)},
            }
            for cid, name, args_obj in calls
        ],
    }


def _complete_msg(action: dict[str, Any], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": thinking},
            {"type": "text", "text": "```json\n" + json_compact(action) + "\n```"},
        ],
    }


def _step_from_msg(msg: dict[str, Any]) -> Any:
    if msg.get("tool_calls"):
        return {"tool_calls": msg["tool_calls"]}
    content = msg.get("content")
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return content


def _export_with_live_handover(
    task: dict[str, Any],
    *,
    handover_summary: str,
) -> dict[str, Any]:
    """Prepare natively (2x + trace parity) and drive a real mid-episode `context.handover`
    through `MultilangExecutionSession` so all tool calls, merged-user compaction, and final
    grade are 100% live-bridge verified."""
    task_copy = copy.deepcopy(task)
    task_copy["enableHandover"] = True
    prepared = prepare_multilang_task(task_copy, trace_format="compact", verify_native=True)

    session = create_multilang_session(prepared)
    msgs: list[dict[str, Any]] = copy.deepcopy(session.messages)
    call_seq = 0

    def next_cid(prefix: str) -> str:
        nonlocal call_seq
        call_seq += 1
        return f"{prefix}_{call_seq}"

    try:
        files = prepared.get("files") or {}
        entry_file = prepared.get("entryFile") or ""
        unloaded = [p for p in sorted(files.keys()) if p != entry_file]
        mid = max(1, len(unloaded) // 2)
        phase1_files = unloaded[:mid]
        phase2_files = unloaded[mid:] or unloaded[-1:]

        def _req_for(p: str) -> dict[str, Any]:
            return {"path": p} if len(files[p].encode("utf-8")) <= 8500 else {"path": p, "mode": "outline"}

        # Turn 1: parallel code.load for Phase 1 modules
        if phase1_files:
            t1 = _tc_msg(
                [(next_cid("load"), "code.load", {"arguments": [_req_for(p) for p in phase1_files]})],
                f"Load Phase 1 modules ({', '.join(phase1_files)}) to inspect OSS core interfaces and I/O helpers.",
            )
            msgs.append(t1)
            r1 = session.step(_step_from_msg(t1), 10)
            if r1.get("done"):
                raise RuntimeError(f"Unexpected early done at phase1 code.load: {r1}")
            msgs.extend(copy.deepcopy(r1["messages"]))

        # Preserve exact chronological strace+HTTP order across the handover boundary
        rec_calls = prepared["fixture"]["calls"]
        prefix_reads: list[dict[str, Any]] = []
        idx_split = 0
        while idx_split < len(rec_calls) and rec_calls[idx_split]["operation"] in (
            "env.get",
            "fs.readText",
            "fs.readdir",
            "fs.exists",
        ):
            prefix_reads.append(rec_calls[idx_split])
            idx_split += 1
        rest_calls = rec_calls[idx_split:]
        pre_calls = rest_calls[:1]
        post_calls = rest_calls[1:]

        # Turn 2: parallel initial env.get + fs.readText reads
        if prefix_reads:
            read_batch = [
                (next_cid("io"), c["operation"], {"arguments": encode_readable(c["arguments"])})
                for c in prefix_reads
            ]
            t2 = _tc_msg(
                read_batch,
                f"Read initial sandbox environment and files in parallel ({len(read_batch)} read(s)).",
            )
            msgs.append(t2)
            r2 = session.step(_step_from_msg(t2), 20)
            if r2.get("done"):
                raise RuntimeError(f"Unexpected early done at prefix reads: {r2}")
            msgs.extend(copy.deepcopy(r2["messages"]))

        # Turn 3: first chronological post-read side effect before handover (if any)
        def _describe_call(c: dict[str, Any]) -> str:
            op = c["operation"]
            if op == "http.request" and c["arguments"] and isinstance(c["arguments"][0], dict):
                return f"native HTTP request {c['arguments'][0].get('method','GET')} {c['arguments'][0].get('url','')}"
            return f"sandbox world call {op}({c['arguments'][0] if c['arguments'] else ''})"

        for pc in pre_calls:
            th = _tc_msg(
                [(next_cid("io"), pc["operation"], {"arguments": encode_readable(pc["arguments"])})],
                f"Execute initial {_describe_call(pc)}.",
            )
            msgs.append(th)
            rh = session.step(_step_from_msg(th), 30)
            if rh.get("done"):
                raise RuntimeError(f"Unexpected early done at pre-handover call: {rh}")
            msgs.extend(copy.deepcopy(rh["messages"]))

        # Turn 4: context.handover compacting Phase 1 and preloading Phase 2 modules
        ho_state_lines = [
            f"Entry: {prepared['entry']} in {entry_file}; argv={json_compact(prepared.get('argv') or [])}.",
            f"Completed initial reads={len(prefix_reads)}, pre-handover side effects={len(pre_calls)}.",
            handover_summary or f"Phase 1 modules ({', '.join(phase1_files)}) analyzed; continue with Phase 2 modules ({', '.join(phase2_files)}).",
            "Next: complete remaining chronological HTTP and sandbox filesystem operations, and emit exact final completion.",
        ]
        ho_payload = {
            "state": "\n".join(ho_state_lines),
            "load": [_req_for(p) for p in phase2_files],
            "drop_previous_code": True,
        }
        tho = _tc_msg(
            [(next_cid("ho"), "context.handover", {"arguments": [ho_payload]})],
            f"Compact Phase 1 code and completed initial I/O via context.handover while preloading {', '.join(phase2_files)}.",
        )
        msgs.append(tho)
        rho = session.step(_step_from_msg(tho), 40)
        if rho.get("done") or not rho.get("compacted"):
            raise RuntimeError(f"Handover did not compact cleanly: {rho}")
        msgs.extend(copy.deepcopy(rho["messages"]))
        msgs.append(copy.deepcopy(rho["compactedMessages"][-1]))

        # Turn 5+: remaining chronological calls in exact strace+HTTP order
        tok = 50
        for rc in post_calls:
            tok += 10
            th2 = _tc_msg(
                [(next_cid("io"), rc["operation"], {"arguments": encode_readable(rc["arguments"])})],
                f"Execute follow-up {_describe_call(rc)}.",
            )
            msgs.append(th2)
            rh2 = session.step(_step_from_msg(th2), tok)
            if rh2.get("done"):
                raise RuntimeError(f"Unexpected early done at post-handover call: {rh2}")
            msgs.extend(copy.deepcopy(rh2["messages"]))

        # Turn N: final completion
        tok += 10
        if prepared["executionKind"] == "cli":
            ec = prepared["expectedCli"]
            comp_action: dict[str, Any] = {
                "type": "complete",
                "kind": "cli",
                "exitCode": ec["exitCode"],
                "stdout": ec["stdout"],
                "stderr": ec["stderr"],
            }
            think_end = f"All real stdlib HTTP and sandbox FS effects completed; program exits {ec['exitCode']}."
        else:
            roots = realize_graph(prepared["outcome"]["graph"])
            val = roots.pop()
            enc = encode_readable({"arguments": roots, "value": val})
            comp_action = {
                "type": "complete",
                "kind": prepared["outcome"]["kind"],
                "arguments": enc["arguments"],
                "value": enc["value"],
            }
            think_end = f"All real stdlib effects completed; returning verified {prepared['outcome']['kind']} outcome."
        t_end = _complete_msg(comp_action, think_end)
        msgs.append(t_end)
        r_end = session.step(_step_from_msg(t_end), tok)
        if not r_end.get("done") or not (r_end.get("grade") or {}).get("success"):
            raise RuntimeError(f"Handover final completion failed: {r_end}")
    finally:
        session.close()

    return {
        "schema": TINKER_MULTILANG_EXECUTION_SCHEMA,
        "id": prepared["id"],
        "family": prepared["family"],
        "language": prepared["language"],
        "sourceHash": prepared["sourceHash"],
        "task": prepared["task"],
        "messages": msgs,
        "metadata": {
            "language": prepared["language"],
            "sourceVerified": True,
            "native2xVerified": True,
            "traceParityVerified": True,
            "enableHandover": True,
            "handoverCount": 1,
        },
    }


def build_and_export_oss_task(
    task: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    split: str,
    split_component: str,
    pair_id: str,
    pair_role: str,
    features: list[str],
    tier: int = 5,
    track: str | None = None,
    benchmark: str | None = None,
    enable_handover: bool = False,
    handover_summary: str = "",
) -> dict[str, Any]:
    """Compile, 2x-verify, trace-verify, export, and attach full real-OSS + real-I/O metadata."""
    task_in = copy.deepcopy(task)
    if "files" in task_in and "entryFile" in task_in and "codeLoadPlan" not in task_in:
        task_in["codeLoadPlan"] = smart_code_load_plan(task_in["files"], task_in["entryFile"])

    if enable_handover:
        exported = _export_with_live_handover(task_in, handover_summary=handover_summary)
    else:
        exported = export_multilang_example(task_in, trace_format="compact")

    files_map = exported["task"].get("files") or {exported["task"].get("entryFile", "main"): exported["task"]["source"]}
    lang = exported.get("language") or exported["task"]["language"]
    codebase_chars = sum(len(v) for v in files_map.values())
    codebase_bytes = sum(len(v.encode("utf-8")) for v in files_map.values())
    calls = (exported["task"].get("fixture") or {}).get("calls") or []
    http_count = sum(1 for c in calls if c.get("operation") == "http.request")
    fs_write_count = sum(1 for c in calls if c.get("operation") == "fs.writeText")
    fs_delete_count = sum(1 for c in calls if c.get("operation") == "fs.unlink")
    env_count = sum(1 for c in calls if c.get("operation") == "env.get")
    has_real_side_effects = bool(http_count > 0 or fs_write_count > 0 or fs_delete_count > 0 or env_count > 0)

    meta = dict(exported.get("metadata") or {})
    meta.update({
        **oss_meta,
        "oss_files": list(oss_files),
        "realOss": True,
        "realIo": bool(exported["task"].get("realIo")),
        "hasRealSideEffects": has_real_side_effects,
        "httpCallCount": http_count,
        "fsWriteCount": fs_write_count,
        "fsDeleteCount": fs_delete_count,
        "envReadCount": env_count,
        "codebaseChars": codebase_chars,
        "codebaseBytes": codebase_bytes,
        "fileCount": len(files_map),
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "tier": tier,
        "enableHandover": bool(enable_handover),
        "features": sorted(set([
            lang,
            "real-oss",
            "real-io",
            "multifile",
            *(["http-proxy"] if http_count > 0 else []),
            *(["sandbox-fs"] if (fs_write_count > 0 or fs_delete_count > 0) else []),
            *(["handover", "context-handover"] if enable_handover else []),
            *features,
        ])),
    })
    if track:
        meta["track"] = track
    if benchmark:
        meta["benchmark"] = benchmark

    row: dict[str, Any] = {
        "schema": exported["schema"],
        "id": exported["id"],
        "family": exported["family"],
        "language": lang,
        "sourceHash": exported["sourceHash"],
        "task": exported["task"],
        "messages": exported["messages"],
        "metadata": meta,
        "split": split,
        "split_component": split_component,
        "taskHash": sha256_text(json_compact(exported["task"])),
    }
    if track:
        row["track"] = track
    row["pair_id"] = pair_id
    row["tier"] = tier
    row["features"] = meta["features"]
    return row


def verify_pair_divergence(row_a: dict[str, Any], row_b: dict[str, Any]) -> None:
    """Assert that a counterfactual causal pair truly diverges in outcome, world, or HTTP effects."""
    def _sig(r: dict[str, Any]) -> str:
        t = r["task"]
        http_calls = [c for c in (t.get("fixture") or {}).get("calls", []) if c.get("operation") == "http.request"]
        return json_compact({
            "cli": t.get("expectedCli"),
            "outcome": t.get("expectedOutcome"),
            "world": t.get("expectedFinalWorld"),
            "http": http_calls,
        })

    if _sig(row_a) == _sig(row_b):
        raise RuntimeError(f"Counterfactual pair did NOT diverge: {row_a['id']} vs {row_b['id']}")
