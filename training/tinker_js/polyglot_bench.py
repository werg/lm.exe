"""PolyglotExecBench v1: 5-axis zero-leakage auditor, multi-model evaluator (with handover compaction), and comparator."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import concurrent.futures
import copy
import hashlib
import inspect
import json
from pathlib import Path
import re
import statistics
import sys
import threading
import time
from typing import Any, Iterable
import warnings

from .adapter import ContextOverflow, TinkerAdapter
from .metrics import failure_category as metrics_failure_category
from .metrics import paired_statistics, quantile
from .spec_to_exec import extract_spec_to_exec_prompt_prefix, is_spec_to_exec_row
from .runner import (
    Bridge,
    BridgeError,
    RolloutError,
    _estimate_active_prompt_tokens,
    _task_handover_enabled,
    append_jsonl,
    atomic_json,
    digest,
    read_jsonl,
    visible_text,
    write_jsonl,
)

POLYGLOT_BENCH_VERSION = "polyglot-bench-v1"
# NOTE: `large-repo-code-search` is a legacy synthetic code-discovery track (generated
# distractor modules around a 2-file import path) that predates our real-OSS-only benchmark
# policy. Use Wave 41's real 50-300+ file public OSS `LargeRepoExecLoopEnv` eval split for
# real multi-file large-repository evaluation.
LEGACY_SYNTHETIC_POLYGLOT_TRACKS: tuple[str, ...] = (
    "large-repo-code-search",
)
POLYGLOT_BENCH_TRACKS: tuple[str, ...] = (
    "sql-planner-stateful",
    "wasm-dual-format",
    "java-native",
    "rust-native",
    "c-native",
    "cli-stateful-world",
    "large-repo-code-search",
    "context-handover",
)
POLYGLOT_BENCH_EXT_VERSION = "polyglot-bench-v1-ext"
POLYGLOT_BENCH_EXT_TRACKS: tuple[str, ...] = (
    "cpp-native",
    "bash-shell",
    "perl-native",
    "tcl-native",
    "awk-native",
    "lua-native",
    "jq-functional",
    "zig-native",
)
POLYGLOT_BENCH_FP_VERSION = "polyglot-bench-v1-fp"
POLYGLOT_BENCH_FP_TRACKS: tuple[str, ...] = (
    "racket-typed-fp",
    "haskell-typed-fp",
)
ALL_POLYGLOT_BENCH_TRACKS: tuple[str, ...] = (
    POLYGLOT_BENCH_TRACKS + POLYGLOT_BENCH_EXT_TRACKS + POLYGLOT_BENCH_FP_TRACKS
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE12_CORPUS = _REPO_ROOT / "runs/messy-v10-stage12/stage12-polyglot-merged.jsonl"
DEFAULT_REALEXECBENCH_PATH = _REPO_ROOT / "runs/realexecbench-v1/benchmark.jsonl"

_COMMENT_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`|//[^\n]*|/\*[\s\S]*?\*/'
)
_SQL_COMMENT_RE = re.compile(r"'(?:''|[^'])*'|--[^\n]*|/\*[\s\S]*?\*/")
_WAT_COMMENT_RE = re.compile(r'"(?:\\.|[^"\\])*"|;;[^\n]*|\(;[\s\S]*?;\)')


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_c_style_comments(source: str) -> str:
    if "//" not in source and "/*" not in source:
        return source
    return _COMMENT_TOKEN_RE.sub(lambda m: "" if m.group(0).startswith("/") else m.group(0), source)


def _strip_sql_comments(source: str) -> str:
    if "--" not in source and "/*" not in source:
        return source
    return _SQL_COMMENT_RE.sub(
        lambda m: "" if (m.group(0).startswith("--") or m.group(0).startswith("/*")) else m.group(0),
        source,
    )


def _normalize_sql(text: str) -> str:
    s = _normalize_ws(_strip_sql_comments(text)).lower()
    return re.sub(r"\s*([(),;=])\s*", r"\1", s)


def _strip_wat_comments(source: str) -> str:
    if ";;" not in source and "(;" not in source:
        return source
    return _WAT_COMMENT_RE.sub(
        lambda m: "" if (m.group(0).startswith(";;") or m.group(0).startswith("(;")) else m.group(0),
        source,
    )


def _py_ast_dump_quiet(source: str) -> str | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
        return ast.dump(tree, include_attributes=False)
    except SyntaxError:
        return None


def _row_task(row: dict[str, Any]) -> dict[str, Any]:
    task = row.get("task")
    return task if isinstance(task, dict) else row


def _row_language(row: dict[str, Any]) -> str:
    task = _row_task(row)
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    task_meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    lang = row.get("language") or task.get("language") or meta.get("language") or task_meta.get("language")
    if isinstance(lang, str) and lang:
        return lang
    feats = set(meta.get("features") or []) | set(task_meta.get("features") or []) | set(row.get("features") or [])
    if "typescript" in feats:
        return "ts"
    return "js"


# =============================================================================
# 5-Axis Zero-Leakage Auditing (Streaming, RAM-Safe)
# =============================================================================


def normalized_source_hashes(row: dict[str, Any]) -> set[str]:
    """Compute normalized source SHA-256 fingerprints across all supported languages and layouts."""
    task = _row_task(row)
    lang = _row_language(row)
    hashes: set[str] = set()

    # Multi-file repos (JS/TS/Py/Java/Rust/C)
    files = task.get("files")
    if isinstance(files, dict) and files:
        norm_entries: list[list[str]] = []
        for rel_path in sorted(files):
            content = files[rel_path]
            if not isinstance(content, str):
                continue
            if rel_path.endswith(".py"):
                dumped = _py_ast_dump_quiet(content)
                norm_content = dumped if dumped is not None else _normalize_ws(content)
            else:
                norm_content = _normalize_ws(_strip_c_style_comments(content))
            norm_entries.append([rel_path, norm_content])
        payload = json.dumps(
            {"entryFile": task.get("entryFile"), "files": norm_entries},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        hashes.add("mf:" + _sha256_text(payload))

    # SQL schemas and queries
    if lang == "sql" or isinstance(task.get("schema"), str):
        schema_txt = task.get("schema")
        query_txt = task.get("query")
        if isinstance(schema_txt, str) and schema_txt.strip():
            ns = _normalize_sql(schema_txt)
            hashes.add("sql-schema:" + _sha256_text(ns))
        if isinstance(query_txt, str) and query_txt.strip():
            nq = _normalize_sql(query_txt)
            hashes.add("sql-query:" + _sha256_text(nq))
        if isinstance(schema_txt, str) and isinstance(query_txt, str):
            comb = _normalize_sql(schema_txt + "\n" + query_txt)
            hashes.add("sql-full:" + _sha256_text(comb))

    # WASM binary + text source
    wasm_b64 = task.get("wasmBase64")
    if isinstance(wasm_b64, str) and wasm_b64.strip():
        hashes.add("wasm-bin:" + _sha256_text(wasm_b64.strip()))

    # Single-file source
    source = task.get("source")
    if isinstance(source, str) and source.strip():
        ws_norm = _normalize_ws(source)
        if ws_norm:
            hashes.add("ws:" + _sha256_text(ws_norm))
        if lang == "py":
            dumped = _py_ast_dump_quiet(source)
            if dumped is not None:
                hashes.add("pyast:" + _sha256_text(dumped))
        elif lang == "wasm":
            stripped = _normalize_ws(_strip_wat_comments(source))
            if stripped:
                hashes.add("wat:" + _sha256_text(stripped))
        elif lang == "sql":
            stripped = _normalize_ws(_strip_sql_comments(source)).lower()
            if stripped:
                hashes.add("sql:" + _sha256_text(stripped))
        else:
            stripped = _normalize_ws(_strip_c_style_comments(source))
            if stripped:
                hashes.add("cstyle:" + _sha256_text(stripped))

    return hashes


def _extract_row_five_axes(row: dict[str, Any]) -> dict[str, set[str]]:
    task = _row_task(row)
    task_ids: set[str] = set()
    for val in (row.get("id"), task.get("id")):
        if isinstance(val, str) and val:
            task_ids.add(val)

    families: set[str] = set()
    for val in (row.get("family"), task.get("family")):
        if isinstance(val, str) and val:
            families.add(val)

    source_hashes: set[str] = set()
    for val in (row.get("sourceHash"), row.get("source_hash"), task.get("sourceHash")):
        if isinstance(val, str) and val:
            source_hashes.add(val)
    for extra in row.get("sourceHashes") or []:
        if isinstance(extra, str) and extra:
            source_hashes.add(extra)

    split_components: set[str] = set()
    for val in (row.get("split_component"), task.get("split_component")):
        if isinstance(val, str) and val:
            split_components.add(val)

    return {
        "task_id": task_ids,
        "family": families,
        "sourceHash": source_hashes,
        "split_component": split_components,
        "normalized_source_sha256": normalized_source_hashes(row),
    }


def collect_five_axis_forbidden(
    reference_sources: Iterable[Path | str | dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Stream-collect 5-axis forbidden sets from JSONL paths or row dicts without blowing RAM."""
    forbidden: dict[str, set[str]] = {
        "task_id": set(),
        "family": set(),
        "sourceHash": set(),
        "split_component": set(),
        "normalized_source_sha256": set(),
    }
    source_stats: dict[str, int] = {}
    inline_count = 0

    def _ingest_row(row: dict[str, Any]) -> None:
        axes = _extract_row_five_axes(row)
        for key, vals in axes.items():
            forbidden[key].update(vals)

    for src in reference_sources:
        if isinstance(src, dict):
            _ingest_row(src)
            inline_count += 1
            continue
        path = Path(src).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing reference dataset for 5-axis zero-leakage audit: {path}")
        count = 0
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                _ingest_row(row)
                count += 1
        source_stats[str(path)] = count

    if inline_count:
        source_stats["<inline>"] = inline_count

    meta = {
        "reference_sources": source_stats,
        "total_reference_rows": sum(source_stats.values()),
        "forbidden_counts": {k: len(v) for k, v in forbidden.items()},
    }
    return forbidden, meta


def audit_five_axis_zero_leakage(
    benchmark_rows: list[dict[str, Any]],
    forbidden: dict[str, set[str]],
    *,
    raise_on_leak: bool = True,
) -> dict[str, Any]:
    """Audit 0 overlap across task_id, family, sourceHash, split_component, normalized_source_sha256."""
    axes = ("task_id", "family", "sourceHash", "split_component", "normalized_source_sha256")
    overlaps: dict[str, list[dict[str, str]]] = {a: [] for a in axes}

    for row in benchmark_rows:
        rid = str(row.get("id") or _row_task(row).get("id") or "")
        extracted = _extract_row_five_axes(row)
        for axis in axes:
            for val in sorted(extracted[axis]):
                if val in forbidden.get(axis, set()):
                    overlaps[axis].append({"task_id": rid, "value": val})

    overlap_counts = {a: len(overlaps[a]) for a in axes}
    total_overlaps = sum(overlap_counts.values())
    report = {
        "schema": "polyglot-bench-leakage-audit/1",
        "passed": total_overlaps == 0,
        "checked_benchmark_tasks": len(benchmark_rows),
        "forbidden_reference_counts": {a: len(forbidden.get(a, set())) for a in axes},
        "overlap_counts": overlap_counts,
        "sample_overlaps": {a: overlaps[a][:10] for a in axes if overlaps[a]},
    }
    if raise_on_leak and total_overlaps > 0:
        detail = ", ".join(f"{a}={overlap_counts[a]}" for a in axes if overlap_counts[a] > 0)
        raise ValueError(f"5-axis zero-leakage audit FAILED ({detail})")
    return report


# =============================================================================
# Multi-Model Polyglot Evaluator (with Handover Compaction & Tool Analytics)
# =============================================================================


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _extract_code_load_stats(grade: dict[str, Any], all_tool_msgs: list[dict[str, Any]]) -> tuple[int, int]:
    calls = grade.get("codeLoadCalls", grade.get("code_load_calls"))
    nbytes = grade.get("codeLoadBytes", grade.get("code_load_bytes"))
    msg_calls = 0
    msg_bytes = 0
    for msg in all_tool_msgs:
        if msg.get("role") == "tool" and msg.get("name") == "code.load":
            msg_calls += 1
            content = msg.get("content", "")
            if isinstance(content, str):
                msg_bytes += len(content.encode("utf-8"))
    final_calls = int(calls) if isinstance(calls, (int, float)) and not isinstance(calls, bool) and calls >= 0 else msg_calls
    final_bytes = int(nbytes) if isinstance(nbytes, (int, float)) and not isinstance(nbytes, bool) and nbytes >= 0 else msg_bytes
    if final_calls == 0 and msg_calls > 0:
        final_calls = msg_calls
    if final_bytes == 0 and msg_bytes > 0:
        final_bytes = msg_bytes
    return final_calls, final_bytes


def _row_track(row: dict[str, Any]) -> str:
    explicit = row.get("track")
    if isinstance(explicit, str) and explicit:
        return explicit
    if is_spec_to_exec_row(row):
        return f"spec-to-exec-{_row_language(row)}"
    meta_track = (row.get("metadata") or {}).get("track")
    if isinstance(meta_track, str) and meta_track:
        return meta_track
    return "unknown"


def _execute_one_polyglot_task(
    bridge: Any,
    adapter: Any,
    row: dict[str, Any],
    *,
    max_tokens: int,
    max_generated_tokens: int,
    max_turns: int,
    temperature: float,
    seed: int,
    handover_pressure_tokens: int | None = None,
    recoverable_truncation_turns: int = 2,
) -> dict[str, Any]:
    task = copy.deepcopy(row["task"])
    if (
        isinstance(handover_pressure_tokens, int)
        and not isinstance(handover_pressure_tokens, bool)
        and handover_pressure_tokens > 0
        and not task.get("handoverPressureTokens")
    ):
        task["handoverPressureTokens"] = handover_pressure_tokens
    t0 = time.monotonic()
    started = bridge.request("start", task=task)
    session_id = started["sessionId"]
    if is_spec_to_exec_row(row):
        override = extract_spec_to_exec_prompt_prefix(row)
        if not override:
            raise ValueError(f"spec_to_exec benchmark task {row.get('id')!r} missing verified NL-spec prompt prefix")
        messages = copy.deepcopy(override)
    else:
        messages = copy.deepcopy(started["messages"])
    samples: list[dict[str, Any]] = []
    all_tool_observations: list[dict[str, Any]] = []
    handover_events: list[dict[str, Any]] = []

    segment_index = 0
    segment_start_sample = 0
    initial_prompt_tokens = _estimate_active_prompt_tokens(messages, [], 0)
    segment_start_tokens = initial_prompt_tokens
    pressure_notified_segment = -1
    pressure_notified_count = 0

    from .runner import _ensure_handover_prompt_injection, _messages_declare_tool

    want_handover = _task_handover_enabled(task)
    if want_handover and not _messages_declare_tool(messages, "context.handover"):
        messages = _ensure_handover_prompt_injection(messages)
    handover_enabled = want_handover and _messages_declare_tool(messages, "context.handover")
    task_pressure = task.get("handoverPressureTokens")
    pressure_threshold = (
        task_pressure
        if isinstance(task_pressure, int) and not isinstance(task_pressure, bool) and task_pressure > 0
        else handover_pressure_tokens
    )

    total_tokens = 0
    done = False
    forced_failure: str | None = None
    grade: dict[str, Any] = {}
    turns = 0
    trunc_recoveries = 0
    max_trunc_recoveries = max(0, int(recoverable_truncation_turns))
    tool_turns = 0
    parallel_tool_turns = 0
    total_tool_calls = 0
    code_search_calls = 0
    code_list_calls = 0
    db_tool_calls = 0

    try:
        for turn in range(max_turns):
            remaining = max_generated_tokens - total_tokens
            if remaining <= 0:
                forced_failure = "generated_token_budget_exhausted"
                break

            if (
                handover_enabled
                and pressure_threshold is not None
                and pressure_notified_segment < segment_index
                and pressure_notified_count < 3
                and len(samples) > segment_start_sample
            ):
                active_tokens = _estimate_active_prompt_tokens(messages, samples, segment_start_sample)
                base_seg0_tokens = (
                    len(samples[0]["prompt_tokens"])
                    if samples and isinstance(samples[0].get("prompt_tokens"), list)
                    else initial_prompt_tokens
                )
                seg0_margin = min(1536, max(1, pressure_threshold // 3))
                seg_next_margin = max(1024, min(2048, pressure_threshold // 2))
                effective_threshold = (
                    max(pressure_threshold, base_seg0_tokens + seg0_margin)
                    if segment_index == 0
                    else max(pressure_threshold, segment_start_tokens + seg_next_margin)
                )
                if active_tokens >= effective_threshold:
                    messages.append({
                        "role": "user",
                        "content": (
                            f"[Context Budget Notice] Active context (~{active_tokens} tokens) has reached "
                            f"the compaction threshold ({effective_threshold} tokens). Call context.handover "
                            "with a complete structured state summary (active call stack, live mutated variables, "
                            "completed external effects, exact next step), optional aliases notes ($ref paths), "
                            "and only the code slices needed for the next phase before continuing."
                        ),
                    })
                    pressure_notified_segment = segment_index
                    pressure_notified_count += 1

            sample_kwargs: dict[str, Any] = {
                "max_tokens": min(max_tokens, remaining),
                "seed": (seed + turn) % 2147483647,
            }
            if _accepts_kwarg(adapter.sample, "temperature"):
                sample_kwargs["temperature"] = temperature
            if _accepts_kwarg(adapter.sample, "clamp_to_context"):
                sample_kwargs["clamp_to_context"] = True

            try:
                sample = adapter.sample(copy.deepcopy(messages), **sample_kwargs)
            except ContextOverflow:
                forced_failure = "context_budget_exhausted"
                break

            turns += 1
            token_ids = sample.get("token_ids")
            if not isinstance(token_ids, list):
                raise ValueError("adapter.sample must return integer token_ids list")
            sample_copy = copy.deepcopy(sample)
            sample_copy["segment_index"] = segment_index
            samples.append(sample_copy)
            total_tokens += len(token_ids)
            if total_tokens > max_generated_tokens:
                forced_failure = "generated_token_budget_exceeded"
                break

            message = sample.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                messages.append(copy.deepcopy(message))

            if not sample.get("complete", True) or sample.get("stop_reason") in ("length", "max_tokens", "max_length"):
                is_trunc = sample.get("stop_reason") in ("length", "max_tokens", "max_length")
                can_recover = (
                    is_trunc
                    and not sample.get("failure_reason")
                    and not sample.get("provenance_error")
                    and not sample.get("parse_error")
                    and trunc_recoveries < max_trunc_recoveries
                    and turn < max_turns - 1
                    and total_tokens < max_generated_tokens
                )
                if can_recover:
                    from .runner import _extract_message_thinking_tail

                    trunc_recoveries += 1
                    samples[-1]["truncated_recovered"] = True
                    th_tail = _extract_message_thinking_tail(message, max_chars=900)
                    tail_block = (
                        f"\nTail of your own partial derivation before cap:\n```\n{th_tail}\n```\n"
                        if th_tail
                        else " "
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Turn Output Cap Reached] Your previous turn hit the per-turn token cap before "
                            f"emitting a tool call or final JSON answer.{tail_block}"
                            "Do NOT restart or re-trace from scratch—resume directly from your computed values above, "
                            "keep your next thought concise (<300 tokens), and immediately emit your next "
                            "tool call(s) or final JSON result."
                        ),
                    })
                    continue
                forced_failure = (
                    sample.get("failure_reason")
                    or ("sampling_provenance_error" if sample.get("provenance_error") else None)
                    or ("truncated_sample" if is_trunc else None)
                    or ("sample_parse_error" if (sample.get("parse_error") or not sample.get("complete", True)) else None)
                    or "truncated_sample"
                )
                break

            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError("adapter.sample must return an assistant message")

            tool_calls = message.get("tool_calls") or []
            if isinstance(tool_calls, list) and tool_calls:
                tool_turns += 1
                total_tool_calls += len(tool_calls)
                if len(tool_calls) >= 2:
                    parallel_tool_turns += 1
                for tc in tool_calls:
                    fn_name = (tc.get("function") or {}).get("name") or tc.get("name") or ""
                    if fn_name == "code.search":
                        code_search_calls += 1
                    elif fn_name == "code.list":
                        code_list_calls += 1
                    elif isinstance(fn_name, str) and fn_name.startswith("db."):
                        db_tool_calls += 1

            text = sample.get("text")
            if text is None:
                text = visible_text(message)
            action = message if tool_calls else text
            response = bridge.request("step", sessionId=session_id, action=action, generatedTokens=total_tokens)
            observations = response.get("messages") or []
            if any(not isinstance(obs, dict) or obs.get("role") not in ("user", "tool") for obs in observations):
                raise BridgeError("environment returned non-observation role during rollout")
            for obs in observations:
                if obs.get("role") == "tool":
                    all_tool_observations.append(copy.deepcopy(obs))

            if response.get("compacted"):
                compacted_msgs = response.get("compactedMessages")
                if (
                    not isinstance(compacted_msgs, list)
                    or not compacted_msgs
                    or any(
                        not isinstance(m, dict) or m.get("role") not in ("system", "tool_declare", "user")
                        for m in compacted_msgs
                    )
                ):
                    raise BridgeError("environment returned invalid compactedMessages during context.handover")
                handover_events.append({
                    "segment_index": segment_index,
                    "sample_index": len(samples) - 1,
                    "handover_count": int(response.get("handoverCount") or (len(handover_events) + 1)),
                })
                messages = copy.deepcopy(compacted_msgs)
                segment_index += 1
                segment_start_sample = len(samples)
                segment_start_tokens = _estimate_active_prompt_tokens(messages, samples, segment_start_sample)
            else:
                messages.extend(copy.deepcopy(observations))

            done = bool(response.get("done"))
            if done:
                grade = response.get("grade") or bridge.request(
                    "grade", sessionId=session_id, totalGeneratedTokens=total_tokens
                )
                break

        if not done and forced_failure is None:
            forced_failure = "turn_budget_exhausted"
        if not grade:
            grade = bridge.request("grade", sessionId=session_id, totalGeneratedTokens=total_tokens)
        grade = copy.deepcopy(grade)
        if forced_failure:
            grade.pop("failureCategory", None)
            grade.update(success=False, reason=forced_failure)
        grade["success"] = bool(done and grade.get("success") and not forced_failure)
        grade["generatedTokens"] = total_tokens
        handover_count = max(int(grade.get("handoverCount") or 0), len(handover_events))
        if handover_enabled or handover_count > 0:
            grade["handoverCount"] = handover_count

        code_load_calls, code_load_bytes = _extract_code_load_stats(grade, all_tool_observations)
        wall = time.monotonic() - t0
        rec = {
            "task_id": row["id"],
            "family": row.get("family") or _row_track(row),
            "source_hash": row.get("sourceHash", ""),
            "task_hash": digest(row["task"]),
            "split_component": row.get("split_component") or row.get("family") or _row_track(row),
            "seed": seed,
            "repeat": 0,
            "track": _row_track(row),
            "pair_id": row.get("pair_id") or (row.get("metadata") or {}).get("pair_id"),
            "language": _row_language(row),
            "success": bool(grade["success"]),
            "complete": bool(done and not forced_failure and grade.get("complete", True)),
            "generated_tokens": total_tokens,
            "turns": turns,
            "tool_turns": tool_turns,
            "parallel_tool_turns": parallel_tool_turns,
            "total_tool_calls": total_tool_calls,
            "used_parallel_tools": bool(parallel_tool_turns > 0),
            "code_load_calls": code_load_calls,
            "code_load_bytes": code_load_bytes,
            "code_search_calls": code_search_calls,
            "code_list_calls": code_list_calls,
            "db_tool_calls": db_tool_calls,
            "external_calls": int(grade.get("externalCalls") or 0),
            "handover_enabled": bool(handover_enabled),
            "handover_count": handover_count,
            "handover_used": bool(handover_count > 0),
            "handover_pressure_triggered": bool(pressure_notified_count > 0),
            "segments": segment_index + 1,
            "wall_clock_seconds": round(wall, 4),
            "grade": grade,
        }
        rec["failure_category"] = metrics_failure_category(rec)
        rec["first_wrong_transition"] = compute_first_wrong_transition(rec)
        return rec
    except Exception as exc:
        wall = time.monotonic() - t0
        partial = {
            "task_id": row["id"],
            "family": row.get("family") or _row_track(row),
            "source_hash": row.get("sourceHash", ""),
            "task_hash": digest(row["task"]),
            "split_component": row.get("split_component") or row.get("family") or _row_track(row),
            "seed": seed,
            "repeat": 0,
            "track": _row_track(row),
            "pair_id": row.get("pair_id") or (row.get("metadata") or {}).get("pair_id"),
            "language": _row_language(row),
            "success": False,
            "complete": False,
            "generated_tokens": total_tokens,
            "turns": turns,
            "tool_turns": tool_turns,
            "parallel_tool_turns": parallel_tool_turns,
            "total_tool_calls": total_tool_calls,
            "used_parallel_tools": bool(parallel_tool_turns > 0),
            "code_load_calls": 0,
            "code_load_bytes": 0,
            "code_search_calls": code_search_calls,
            "code_list_calls": code_list_calls,
            "db_tool_calls": db_tool_calls,
            "external_calls": 0,
            "handover_enabled": bool(handover_enabled),
            "handover_count": len(handover_events),
            "handover_used": bool(handover_events),
            "handover_pressure_triggered": bool(pressure_notified_count > 0),
            "segments": segment_index + 1,
            "wall_clock_seconds": round(wall, 4),
            "grade": None,
            "infrastructure_error": {"type": type(exc).__name__, "message": str(exc)},
        }
        raise RolloutError(f"polyglot rollout failed on {row['id']}: {exc}", partial) from exc
    finally:
        try:
            bridge.request("close", sessionId=session_id)
        except Exception:
            pass


def compute_first_wrong_transition(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Identify the 1-based transition index where a failed execution first diverged."""
    if bool(rec.get("success")):
        return None
    grade = rec.get("grade") or {}
    exp_ext = max(0, int(grade.get("expectedExternalCalls") or 0))
    matched_ext = max(0, min(exp_ext, int(grade.get("matchedExternalCalls") or 0)))
    total_steps = exp_ext + 1  # external transitions 1..exp_ext + final outcome/world-state check
    reason = str(grade.get("reason") or grade.get("failureCategory") or rec.get("failure_category") or "unknown")
    if reason in {
        "turn_budget_exhausted",
        "generated_token_budget_exhausted",
        "gen_budget_exhausted",
        "context_budget_exhausted",
        "truncation",
    }:
        step = min(total_steps, matched_ext + 1)
        stage = "budget_exhausted"
    elif exp_ext > 0 and matched_ext < exp_ext:
        step = matched_ext + 1
        stage = "first_step" if step == 1 else "mid_execution"
    else:
        step = total_steps
        stage = "final_outcome" if exp_ext > 0 else "first_step"
    return {
        "step": step,
        "total_steps": total_steps,
        "fraction": round(float(step) / float(max(1, total_steps)), 4),
        "stage": stage,
        "reason": reason,
    }


def _summarize_slice(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    successes = [r for r in records if bool(r.get("success"))]
    tokens = [int(r.get("generated_tokens") or 0) for r in records]
    turns = [int(r.get("turns") or 0) for r in records]
    cl_calls = [int(r.get("code_load_calls") or 0) for r in records]
    cl_bytes = [int(r.get("code_load_bytes") or 0) for r in records]
    walls = [float(r.get("wall_clock_seconds") or 0.0) for r in records]
    total_tokens = sum(tokens)

    # Strict causal pair accuracy: every member of a pair_id (>=2 tasks) must pass.
    pair_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        pid = r.get("pair_id")
        if isinstance(pid, str) and pid:
            pair_groups[pid].append(r)
    valid_pairs = {pid: grp for pid, grp in pair_groups.items() if len(grp) >= 2}
    pairs_passed = sum(1 for grp in valid_pairs.values() if all(bool(r.get("success")) for r in grp))
    pairs_total = len(valid_pairs)

    # Parallel tool-call stats
    tool_turns_total = sum(int(r.get("tool_turns") or 0) for r in records)
    parallel_tool_turns_total = sum(int(r.get("parallel_tool_turns") or 0) for r in records)
    total_tool_calls = sum(int(r.get("total_tool_calls") or 0) for r in records)
    tasks_with_tools = [r for r in records if int(r.get("tool_turns") or 0) > 0]
    tasks_with_parallel = [r for r in tasks_with_tools if int(r.get("parallel_tool_turns") or 0) > 0]

    # Handover stats
    ho_enabled = [r for r in records if bool(r.get("handover_enabled"))]
    ho_used = [r for r in records if bool(r.get("handover_used")) or int(r.get("handover_count") or 0) > 0]
    ho_used_ok = [r for r in ho_used if bool(r.get("success"))]
    total_handovers = sum(int(r.get("handover_count") or 0) for r in records)
    ho_usage_denom = len(ho_enabled) if ho_enabled else n

    failures = Counter(
        str(r.get("failure_category") or metrics_failure_category(r))
        for r in records
        if not bool(r.get("success"))
    )
    fwts = [
        r.get("first_wrong_transition") or compute_first_wrong_transition(r)
        for r in records
        if not bool(r.get("success"))
    ]
    fwts = [f for f in fwts if isinstance(f, dict)]
    fwt_by_stage = Counter(str(f.get("stage") or "unknown") for f in fwts)

    return {
        "executions": n,
        "successes": len(successes),
        "task_accuracy": (len(successes) / n) if n else None,
        "causal_pairs_total": pairs_total,
        "causal_pairs_passed": pairs_passed,
        "causal_pair_accuracy": (pairs_passed / pairs_total) if pairs_total else None,
        "total_generated_tokens": total_tokens,
        "mean_generated_tokens": statistics.fmean(tokens) if tokens else None,
        "median_generated_tokens": statistics.median(tokens) if tokens else None,
        "p95_generated_tokens": quantile([float(t) for t in tokens], 0.95) if tokens else None,
        "tokens_per_verified_success": (total_tokens / len(successes)) if successes else None,
        "mean_turns": statistics.fmean(turns) if turns else None,
        "tool_turns_total": tool_turns_total,
        "parallel_tool_turns_total": parallel_tool_turns_total,
        "total_tool_calls": total_tool_calls,
        "parallel_tool_call_turn_rate": (parallel_tool_turns_total / tool_turns_total) if tool_turns_total else None,
        "parallel_tool_call_task_rate": (len(tasks_with_parallel) / len(tasks_with_tools)) if tasks_with_tools else None,
        "mean_tool_calls_per_tool_turn": (total_tool_calls / tool_turns_total) if tool_turns_total else None,
        "handover_enabled_tasks": len(ho_enabled),
        "handover_used_tasks": len(ho_used),
        "handover_used_successes": len(ho_used_ok),
        "total_handovers": total_handovers,
        "handover_usage_rate": (len(ho_used) / ho_usage_denom) if ho_usage_denom else None,
        "handover_success_rate": (len(ho_used_ok) / len(ho_used)) if ho_used else None,
        "mean_code_load_calls": statistics.fmean(cl_calls) if cl_calls else None,
        "mean_code_load_bytes": statistics.fmean(cl_bytes) if cl_bytes else None,
        "mean_wall_clock_seconds": statistics.fmean(walls) if walls else None,
        "failure_categories": dict(sorted(failures.items())),
        "fwt_mean_step": round(statistics.fmean([float(f["step"]) for f in fwts]), 3) if fwts else None,
        "fwt_mean_fraction": round(statistics.fmean([float(f["fraction"]) for f in fwts]), 4) if fwts else None,
        "fwt_by_stage": dict(sorted(fwt_by_stage.items())),
        "independent_components": len({r.get("split_component") or r.get("family") or r.get("task_id") for r in records}),
    }


def summarize_polyglot_bench_records(
    records: list[dict[str, Any]],
    *,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute overall, per-track, and per-language PolyglotExecBench v1 metrics."""
    overall = _summarize_slice(records)
    by_track_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lang_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_track_raw[str(r.get("track") or "unknown")].append(r)
        by_lang_raw[str(r.get("language") or "unknown")].append(r)

    ordered_tracks = [t for t in ALL_POLYGLOT_BENCH_TRACKS if t in by_track_raw] + sorted(
        t for t in by_track_raw if t not in ALL_POLYGLOT_BENCH_TRACKS
    )
    by_track = {t: _summarize_slice(by_track_raw[t]) for t in ordered_tracks}
    by_language = {lang: _summarize_slice(by_lang_raw[lang]) for lang in sorted(by_lang_raw)}

    return {
        "schema": "polyglot-bench-summary/1",
        "version": POLYGLOT_BENCH_VERSION,
        "meta": copy.deepcopy(meta or {}),
        "overall": overall,
        "by_track": by_track,
        "by_language": by_language,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_num(val: float | None, decimals: int = 0) -> str:
    if val is None:
        return "—"
    return f"{val:,.{decimals}f}"


def render_polyglot_scoreboard_markdown(summary: dict[str, Any]) -> str:
    """Render a crisp single-run Markdown scoreboard for PolyglotExecBench v1."""
    meta = summary.get("meta") or {}
    overall = summary["overall"]
    lines: list[str] = []
    title = meta.get("label") or meta.get("model") or "PolyglotExecBench v1 Evaluation"
    lines.append(f"# PolyglotExecBench v1 Scoreboard — {title}")
    lines.append("")
    if meta:
        lines.append(f"- **Model**: `{meta.get('model', 'unknown')}`")
        if meta.get("checkpoint"):
            lines.append(f"- **Checkpoint**: `{meta['checkpoint']}`")
        if meta.get("effort") is not None:
            lines.append(f"- **Effort**: `{meta['effort']}` | **Temperature**: `{meta.get('temperature', 1.0)}`")
        if meta.get("benchmark"):
            lines.append(f"- **Benchmark**: `{meta['benchmark']}`")
        lines.append("")

    lines.append("## Per-Track & Overall Metrics")
    lines.append("")
    lines.append(
        "| Track | Tasks | Task Acc | Causal Pair Acc | Mean Tok | Tok / Success | Parallel Tool Rate | Handover Used (Pass) | Mean Turns | Latency (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _row(name: str, s: dict[str, Any]) -> str:
        pair_str = (
            f"{_fmt_pct(s['causal_pair_accuracy'])} ({s['causal_pairs_passed']}/{s['causal_pairs_total']})"
            if s["causal_pairs_total"] > 0
            else "—"
        )
        par_str = (
            f"{_fmt_pct(s['parallel_tool_call_turn_rate'])} ({s['parallel_tool_turns_total']}/{s['tool_turns_total']})"
            if s["tool_turns_total"] > 0
            else "—"
        )
        if s["handover_enabled_tasks"] > 0 or s["handover_used_tasks"] > 0:
            ho_str = (
                f"{_fmt_pct(s['handover_usage_rate'])} ({s['handover_used_tasks']}/{max(s['handover_enabled_tasks'], s['handover_used_tasks'])}; "
                f"ok {_fmt_pct(s['handover_success_rate'])})"
            )
        else:
            ho_str = "—"
        return (
            f"| {name} | {s['successes']}/{s['executions']} | {_fmt_pct(s['task_accuracy'])} | "
            f"{pair_str} | {_fmt_num(s['mean_generated_tokens'])} | {_fmt_num(s['tokens_per_verified_success'])} | "
            f"{par_str} | {ho_str} | {_fmt_num(s['mean_turns'], 2)} | {_fmt_num(s['mean_wall_clock_seconds'], 2)} |"
        )

    for track, stats in (summary.get("by_track") or {}).items():
        lines.append(_row(f"`{track}`", stats))
    lines.append(_row("**OVERALL**", overall))
    lines.append("")

    lines.append("## Failure Category Breakdown (Overall)")
    lines.append("")
    fails = overall.get("failure_categories") or {}
    if fails:
        lines.append("| Failure Category | Count |")
        lines.append("|---|---:|")
        for cat, cnt in sorted(fails.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{cat}` | {cnt} |")
    else:
        lines.append("_No failures recorded._")
    lines.append("")
    return "\n".join(lines)


def evaluate_polyglot_bench(
    *,
    benchmark_path: Path,
    output_dir: Path,
    model: str,
    adapter: Any | None = None,
    bridge: Any | None = None,
    repo: Path | None = None,
    checkpoint: str | None = None,
    tracks: list[str] | None = None,
    concurrency: int = 16,
    max_tokens: int = 20480,
    max_generated_tokens: int = 49152,
    max_turns: int = 48,
    max_context_tokens: int = 65536,
    handover_pressure_tokens: int | None = None,
    effort: float = 0.5,
    temperature: float = 1.0,
    seed: int = 17,
    bridge_timeout_seconds: float = 120.0,
    resume: bool = False,
    limit: int | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Run PolyglotExecBench v1 evaluation with handover compaction, fault tolerance, and resume."""
    bench_path = Path(benchmark_path).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(repo).resolve() if repo is not None else Path(__file__).resolve().parents[2]

    all_rows = read_jsonl(bench_path)
    if tracks:
        track_set = set(tracks)
        selected = [r for r in all_rows if _row_track(r) in track_set]
    else:
        selected = list(all_rows)

    if limit is not None and limit > 0:
        selected = selected[:limit]

    if not selected:
        raise ValueError("No benchmark tasks selected for evaluation")

    bench_sha = _sha256_file(bench_path)
    run_identity = {
        "benchmark_version": POLYGLOT_BENCH_VERSION,
        "model": model,
        "checkpoint": checkpoint,
        "benchmark_sha256": bench_sha,
        "tracks": sorted({_row_track(r) for r in selected}),
        "seed": seed,
        "effort": effort,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_generated_tokens": max_generated_tokens,
        "max_turns": max_turns,
    }
    config_path = out_dir / "run_config.json"
    results_path = out_dir / "results.jsonl"
    infra_err_path = out_dir / "infrastructure-errors.jsonl"

    records: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if resume and results_path.exists():
        if config_path.exists():
            saved_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            for key in (
                "model",
                "checkpoint",
                "benchmark_sha256",
                "seed",
                "effort",
                "temperature",
                "max_tokens",
                "max_generated_tokens",
                "max_turns",
            ):
                if key in saved_cfg and saved_cfg.get(key) != run_identity.get(key):
                    raise ValueError(
                        f"Cannot --resume in {out_dir}: saved {key}={saved_cfg.get(key)!r} != {run_identity.get(key)!r}"
                    )
        expected_ids = {r["id"] for r in selected}
        for rec in read_jsonl(results_path):
            tid = rec.get("task_id")
            if tid in expected_ids and tid not in completed_ids:
                records.append(rec)
                completed_ids.add(tid)
        print(f"resume: loaded {len(records)}/{len(selected)} completed results from {results_path}", file=sys.stderr, flush=True)
    elif results_path.exists() and not resume:
        results_path.unlink()

    run_meta = {
        **run_identity,
        "label": label or (f"{model} @ {checkpoint}" if checkpoint else model),
        "benchmark": str(bench_path),
        "effort": effort,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_generated_tokens": max_generated_tokens,
        "max_turns": max_turns,
        "max_context_tokens": max_context_tokens,
        "handover_pressure_tokens": handover_pressure_tokens,
        "concurrency": concurrency,
        "total_selected": len(selected),
    }
    atomic_json(config_path, run_meta)

    pending = [r for r in selected if r["id"] not in completed_ids]

    owns_bridge = False
    active_bridge = bridge
    active_adapter = adapter
    if active_adapter is None and pending:
        active_adapter = TinkerAdapter({
            "model": model,
            "effort": effort,
            "max_context_tokens": max_context_tokens,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        })
        active_adapter.create_sampling_client(checkpoint=checkpoint)

    if active_bridge is None and pending:
        active_bridge = Bridge(repo_root, timeout=bridge_timeout_seconds)
        owns_bridge = True

    write_lock = threading.Lock()
    done_count = len(records)
    ok_count = sum(1 for r in records if r.get("success"))
    tok_sum = sum(int(r.get("generated_tokens") or 0) for r in records)
    started_at = time.monotonic()

    def _make_infra_record(row: dict[str, Any], err: Exception, partial: dict[str, Any] | None = None) -> dict[str, Any]:
        base = copy.deepcopy(partial) if isinstance(partial, dict) else {}
        gen_toks = int(base.get("generated_tokens") or 0)
        base.update({
            "task_id": row["id"],
            "family": row.get("family") or _row_track(row),
            "source_hash": row.get("sourceHash", ""),
            "task_hash": digest(row["task"]),
            "split_component": row.get("split_component") or row.get("family") or _row_track(row),
            "seed": int(digest([seed, row["id"], 0])[:8], 16) % 2147483647,
            "repeat": 0,
            "track": _row_track(row),
            "pair_id": row.get("pair_id") or (row.get("metadata") or {}).get("pair_id"),
            "language": _row_language(row),
            "model": model,
            "checkpoint": checkpoint,
            "success": False,
            "complete": False,
            "generated_tokens": gen_toks,
            "turns": int(base.get("turns") or 0),
            "tool_turns": int(base.get("tool_turns") or 0),
            "parallel_tool_turns": int(base.get("parallel_tool_turns") or 0),
            "total_tool_calls": int(base.get("total_tool_calls") or 0),
            "used_parallel_tools": bool(base.get("used_parallel_tools", False)),
            "code_load_calls": int(base.get("code_load_calls") or 0),
            "code_load_bytes": int(base.get("code_load_bytes") or 0),
            "code_search_calls": int(base.get("code_search_calls") or 0),
            "code_list_calls": int(base.get("code_list_calls") or 0),
            "db_tool_calls": int(base.get("db_tool_calls") or 0),
            "external_calls": int(base.get("external_calls") or 0),
            "handover_enabled": bool(base.get("handover_enabled", _task_handover_enabled(row["task"]))),
            "handover_count": int(base.get("handover_count") or 0),
            "handover_used": bool(base.get("handover_used", False)),
            "handover_pressure_triggered": bool(base.get("handover_pressure_triggered", False)),
            "segments": int(base.get("segments") or 1),
            "wall_clock_seconds": float(base.get("wall_clock_seconds") or 0.0),
            "failure_category": "infrastructure_error",
            "infrastructure_error": {"type": type(err).__name__, "message": str(err)},
            "grade": {
                "success": False,
                "reward": 0.0,
                "reason": "infrastructure_error",
                "failureCategory": "infrastructure_error",
                "generatedTokens": gen_toks,
                "complete": False,
            },
        })
        return base

    def _run_one(row: dict[str, Any]) -> dict[str, Any]:
        task_seed = int(digest([seed, row["id"], 0])[:8], 16) % 2147483647
        try:
            rec = _execute_one_polyglot_task(
                active_bridge,
                active_adapter,
                row,
                max_tokens=max_tokens,
                max_generated_tokens=max_generated_tokens,
                max_turns=max_turns,
                temperature=temperature,
                seed=task_seed,
                handover_pressure_tokens=handover_pressure_tokens,
            )
            rec["model"] = model
            rec["checkpoint"] = checkpoint
            return rec
        except RolloutError as err:
            rec = _make_infra_record(row, err, err.record)
            with write_lock:
                append_jsonl(infra_err_path, {
                    "task_id": row["id"],
                    "model": model,
                    "checkpoint": checkpoint,
                    "error": str(err),
                    "partial": err.record,
                })
            return rec
        except Exception as err:
            rec = _make_infra_record(row, err)
            with write_lock:
                append_jsonl(infra_err_path, {
                    "task_id": row["id"],
                    "model": model,
                    "checkpoint": checkpoint,
                    "error": f"{type(err).__name__}: {err}",
                })
            return rec

    def _commit(rec: dict[str, Any]) -> None:
        nonlocal done_count, ok_count, tok_sum
        with write_lock:
            records.append(rec)
            append_jsonl(results_path, rec)
            done_count += 1
            ok_count += int(bool(rec.get("success")))
            tok_sum += int(rec.get("generated_tokens") or 0)
            print(
                f"[{done_count}/{len(selected)}] {rec['track']}/{rec['task_id']}: "
                f"ok={rec['success']} tok={rec['generated_tokens']} turns={rec['turns']} "
                f"ho={rec['handover_count']} par={rec['parallel_tool_turns']} "
                f"t={rec['wall_clock_seconds']:.1f}s (acc={ok_count / done_count:.1%}, mean_tok={tok_sum / done_count:.0f})",
                file=sys.stderr,
                flush=True,
            )

    try:
        workers = max(1, int(concurrency))
        if workers == 1 or len(pending) <= 1:
            for row in pending:
                _commit(_run_one(row))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                futs = [pool.submit(_run_one, row) for row in pending]
                for fut in concurrent.futures.as_completed(futs):
                    _commit(fut.result())
    finally:
        if owns_bridge and active_bridge is not None:
            active_bridge.close()

    order_idx = {r["id"]: idx for idx, r in enumerate(selected)}
    records.sort(key=lambda rec: order_idx.get(rec["task_id"], 10**9))
    write_jsonl(results_path, records)

    run_meta["elapsed_wall_clock_seconds"] = round(time.monotonic() - started_at, 3)
    summary = summarize_polyglot_bench_records(records, meta=run_meta)
    atomic_json(out_dir / "summary.json", summary)
    scoreboard_md = render_polyglot_scoreboard_markdown(summary)
    (out_dir / "scoreboard.md").write_text(scoreboard_md, encoding="utf-8")
    return summary


def _paired_slice(
    base_records: list[dict[str, Any]],
    cand_records: list[dict[str, Any]],
    *,
    bootstrap_samples: int = 1000,
    seed: int = 17,
) -> dict[str, Any] | None:
    base_by_id = {r["task_id"]: r for r in base_records}
    cand_by_id = {r["task_id"]: r for r in cand_records}
    common = sorted(set(base_by_id) & set(cand_by_id))
    if not common:
        return None
    before_list: list[dict[str, Any]] = []
    after_list: list[dict[str, Any]] = []
    seed_mismatch = False
    for tid in common:
        b = copy.deepcopy(base_by_id[tid])
        c = copy.deepcopy(cand_by_id[tid])
        if b.get("seed") != c.get("seed"):
            seed_mismatch = True
            c["seed"] = b.get("seed")
        if not isinstance(b.get("grade"), dict):
            b["grade"] = {"success": bool(b.get("success"))}
        if not isinstance(c.get("grade"), dict):
            c["grade"] = {"success": bool(c.get("success"))}
        before_list.append(b)
        after_list.append(c)

    stats = paired_statistics(
        before_list,
        after_list,
        {"seed": seed, "bootstrap_samples": bootstrap_samples, "confidence_level": 0.95},
    )
    intervals = (stats.get("uncertainty") or {}).get("intervals") or {}
    return {
        "matched_tasks": stats["matched_executions"],
        "independent_components": (stats.get("uncertainty") or {}).get("independent_components", 0),
        "seed_mismatch_normalized": seed_mismatch,
        "accuracy_change": stats["accuracy_change"],
        "accuracy_change_ci95": intervals.get("accuracy_change"),
        "tokens_per_verified_success_saving": stats["tokens_per_verified_success_saving"],
        "tokens_per_verified_success_saving_ci95": intervals.get("tokens_per_verified_success_saving"),
        "mean_token_change": stats["mean_token_change"],
        "token_saving_fraction": stats["token_saving_fraction"],
    }


def compare_polyglot_bench_runs(
    run_dirs: list[Path | str],
    *,
    baseline_index: int = 0,
    bootstrap_samples: int = 1000,
    seed: int = 17,
) -> tuple[dict[str, Any], str]:
    """Compare multiple PolyglotExecBench v1 run directories with paired family-clustered bootstrap 95% CIs."""
    if len(run_dirs) < 2:
        raise ValueError("compare requires at least 2 run directories")

    runs: list[dict[str, Any]] = []
    for raw_dir in run_dirs:
        d = Path(raw_dir).resolve()
        sum_path = d / "summary.json"
        res_path = d / "results.jsonl"
        if not res_path.is_file():
            raise FileNotFoundError(f"Missing results.jsonl in {d}")
        records = read_jsonl(res_path)
        if sum_path.is_file():
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
        else:
            summary = summarize_polyglot_bench_records(records, meta={"label": d.name})
        meta = summary.get("meta") or {}
        label = str(meta.get("label") or meta.get("model") or d.name)
        runs.append({"dir": str(d), "name": d.name, "label": label, "summary": summary, "records": records})

    if not 0 <= baseline_index < len(runs):
        raise ValueError(f"baseline_index {baseline_index} out of range for {len(runs)} runs")
    baseline = runs[baseline_index]

    paired_vs_baseline: dict[str, dict[str, Any]] = {}
    for idx, run in enumerate(runs):
        if idx == baseline_index:
            continue
        overall_paired = _paired_slice(
            baseline["records"], run["records"], bootstrap_samples=bootstrap_samples, seed=seed
        )
        all_run_tracks = [
            t for t in ALL_POLYGLOT_BENCH_TRACKS
            if any(r.get("track") == t for r in baseline["records"]) or any(r.get("track") == t for r in run["records"])
        ] + sorted(
            {
                str(r.get("track"))
                for r in (*baseline["records"], *run["records"])
                if r.get("track") and str(r.get("track")) not in ALL_POLYGLOT_BENCH_TRACKS
            }
        )
        per_track_paired: dict[str, Any] = {}
        for track in all_run_tracks:
            b_sub = [r for r in baseline["records"] if r.get("track") == track]
            c_sub = [r for r in run["records"] if r.get("track") == track]
            if b_sub and c_sub:
                ps = _paired_slice(b_sub, c_sub, bootstrap_samples=bootstrap_samples, seed=seed)
                if ps is not None:
                    per_track_paired[track] = ps
        paired_vs_baseline[run["label"]] = {
            "overall": overall_paired,
            "by_track": per_track_paired,
        }

    lines: list[str] = []
    lines.append("# PolyglotExecBench v1 Multi-Model Leaderboard")
    lines.append("")
    lines.append(f"- **Baseline**: `{baseline['label']}` (`{baseline['name']}`)")
    lines.append(f"- **Bootstrap**: 95% family-clustered paired percentile CI ({bootstrap_samples} resamples)")
    lines.append("")

    lines.append("## Overall Comparison")
    lines.append("")
    lines.append(
        "| Run | Tasks | Task Acc | Causal Pair Acc | Mean Tok | Tok / Success | Parallel Tool Rate | Handover Used | Handover Pass | Mean Turns | Latency (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        ov = run["summary"]["overall"]
        pair_str = (
            f"{_fmt_pct(ov['causal_pair_accuracy'])} ({ov['causal_pairs_passed']}/{ov['causal_pairs_total']})"
            if ov.get("causal_pairs_total", 0) > 0
            else "—"
        )
        par_str = _fmt_pct(ov.get("parallel_tool_call_turn_rate"))
        ho_use_str = (
            f"{_fmt_pct(ov.get('handover_usage_rate'))} ({ov.get('handover_used_tasks', 0)}/{ov.get('handover_enabled_tasks', 0)})"
            if ov.get("handover_enabled_tasks", 0) > 0
            else "—"
        )
        ho_ok_str = _fmt_pct(ov.get("handover_success_rate"))
        lines.append(
            f"| **{run['label']}** | {ov['successes']}/{ov['executions']} | "
            f"{_fmt_pct(ov['task_accuracy'])} | {pair_str} | "
            f"{_fmt_num(ov['mean_generated_tokens'])} | {_fmt_num(ov['tokens_per_verified_success'])} | "
            f"{par_str} | {ho_use_str} | {ho_ok_str} | "
            f"{_fmt_num(ov['mean_turns'], 2)} | {_fmt_num(ov['mean_wall_clock_seconds'], 2)} |"
        )
    lines.append("")

    present_tracks = [
        t for t in ALL_POLYGLOT_BENCH_TRACKS
        if any(t in (r["summary"].get("by_track") or {}) for r in runs)
    ] + sorted(
        {
            t
            for r in runs
            for t in (r["summary"].get("by_track") or {})
            if t not in ALL_POLYGLOT_BENCH_TRACKS
        }
    )
    if present_tracks:
        lines.append("## Per-Track Task Accuracy & Tokens/Success")
        lines.append("")
        lines.append("| Track | " + " | ".join(r["label"] for r in runs) + " |")
        lines.append("|---|" + "|".join("---:" for _ in runs) + "|")
        for track in present_tracks:
            cells: list[str] = []
            for r in runs:
                st = (r["summary"].get("by_track") or {}).get(track)
                if not st:
                    cells.append("—")
                else:
                    cells.append(f"{_fmt_pct(st['task_accuracy'])} ({_fmt_num(st['tokens_per_verified_success'])} tok/ok)")
            lines.append(f"| `{track}` | " + " | ".join(cells) + " |")
        lines.append("")

        lines.append("## Per-Track Causal Pair Accuracy")
        lines.append("")
        lines.append("| Track | " + " | ".join(r["label"] for r in runs) + " |")
        lines.append("|---|" + "|".join("---:" for _ in runs) + "|")
        for track in present_tracks:
            cells = []
            for r in runs:
                st = (r["summary"].get("by_track") or {}).get(track)
                if not st or not st.get("causal_pairs_total"):
                    cells.append("—")
                else:
                    cells.append(f"{_fmt_pct(st['causal_pair_accuracy'])} ({st['causal_pairs_passed']}/{st['causal_pairs_total']})")
            lines.append(f"| `{track}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append(f"## Paired Bootstrap 95% CIs vs `{baseline['label']}`")
    lines.append("")
    lines.append("| Candidate Run | Scope | Matched (Families) | Acc Delta (95% CI) | Tok/Success Saving (95% CI) |")
    lines.append("|---|---|---:|---:|---:|")

    def _fmt_delta_pp(val: float | None, ci: dict[str, Any] | None) -> str:
        if val is None:
            return "—"
        base = f"{val * 100:+.1f} pp"
        if ci and ci.get("low") is not None and ci.get("high") is not None:
            return f"{base} [{ci['low'] * 100:+.1f}, {ci['high'] * 100:+.1f}]"
        return base

    def _fmt_saving(val: float | None, ci: dict[str, Any] | None) -> str:
        if val is None:
            return "—"
        base = f"{val * 100:+.1f}%"
        if ci and ci.get("low") is not None and ci.get("high") is not None:
            return f"{base} [{ci['low'] * 100:+.1f}%, {ci['high'] * 100:+.1f}%]"
        return base

    for cand_label, pdata in paired_vs_baseline.items():
        ov = pdata.get("overall")
        if ov:
            lines.append(
                f"| **{cand_label}** | **OVERALL** | {ov['matched_tasks']} ({ov['independent_components']}) | "
                f"{_fmt_delta_pp(ov['accuracy_change'], ov['accuracy_change_ci95'])} | "
                f"{_fmt_saving(ov['tokens_per_verified_success_saving'], ov['tokens_per_verified_success_saving_ci95'])} |"
            )
        for track, pst in (pdata.get("by_track") or {}).items():
            lines.append(
                f"| {cand_label} | `{track}` | {pst['matched_tasks']} ({pst['independent_components']}) | "
                f"{_fmt_delta_pp(pst['accuracy_change'], pst['accuracy_change_ci95'])} | "
                f"{_fmt_saving(pst['tokens_per_verified_success_saving'], pst['tokens_per_verified_success_saving_ci95'])} |"
            )
    lines.append("")

    report = {
        "schema": "polyglot-bench-compare/1",
        "version": POLYGLOT_BENCH_VERSION,
        "baseline": baseline["label"],
        "runs": [
            {"label": r["label"], "dir": r["dir"], "summary": r["summary"]}
            for r in runs
        ],
        "paired_vs_baseline": paired_vs_baseline,
    }
    return report, "\n".join(lines)
