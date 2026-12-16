"""Multi-language native execution runtime, succinct semantic trace export,
live grading session, and supervision audit for Java, Rust, C, C++20, and Bash/Shell.

Integrates seamlessly with tools/tinker-execution-py.py, training/tinker_js/runner.py,
and training/tinker_js/metrics.py using the exact pre-exported JSONL + live bridge wire protocol.
"""

from __future__ import annotations

import base64
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from tinker_py.codec import decode_readable, describe_graph, encode_readable, realize_graph
from tinker_py.execution import (
    CONTEXT_HANDOVER_OPERATION,
    CONTEXT_HANDOVER_TOOL_SPEC,
    PY_HOST_OPERATIONS,
    StatefulVirtualWorld,
    TINKER_REASONING_CHANNELS,
    TINKER_TRACE_FORMATS,
    assistant_thinking_text,
    assistant_visible_text,
    canonicalize_operation_name,
    is_commutative_read_call,
    is_stateful_world_operation,
    parse_student_action,
    _audit_causal_prefix_pair,
    _expected_arguments_match,
    _external_effects_only,
    _initial_prefix_length,
    _semantic_flat_equal,
)

from .codebase import (
    ADAPTIVE_MANIFEST_FILE_THRESHOLD,
    CODE_LIST_OPERATION,
    CODE_LIST_TOOL_SPEC,
    CODE_LOAD_OPERATION,
    CODE_SEARCH_OPERATION,
    CODE_SEARCH_TOOL_SPEC,
    MULTILANG_CODE_LOAD_TOOL_DESCRIPTION,
    build_multilang_imports,
    is_multifile_task,
    normalize_codebase_files,
    normalized_multilang_multifile_hash,
    normalized_multilang_source_digest,
    render_multilang_manifest,
    serve_code_list,
    serve_code_search,
    serve_multilang_code_load,
)
from .tracers import (
    AWK_TRACE_END,
    AWK_TRACE_LIB,
    BASH_TRACE_ENV_SCRIPT,
    CPP_TRACE_HEADER,
    C_TRACE_HEADER,
    DAFNY_TRACE_EXT_PY,
    DAFNY_TRACE_MODULE_DFY,
    HASKELL_TRACE_MODULE,
    JAVA_TRACE_HELPER_CLASS,
    LEAN_TRACE_MODULE,
    LUA_TRACE_MODULE,
    PERL_TRACE_MODULE,
    RACKET_TRACE_MODULE,
    RUST_TRACE_MODULE,
    TCL_TRACE_MODULE,
    ZIG_TRACE_HELPER,
    extract_jq_trace_and_stderr,
    instrument_awk_source,
    instrument_c_source,
    instrument_cpp_source,
    instrument_dafny_source,
    instrument_haskell_source,
    instrument_java_source,
    instrument_jq_source,
    instrument_lean_source,
    instrument_racket_source,
    instrument_rust_source,
    instrument_zig_source,
    parse_bash_raw_trace_to_jsonl,
    parse_trace_turns,
)

MULTILANG_LANGUAGES = (
    "java",
    "rust",
    "c",
    "cpp",
    "bash",
    "perl",
    "tcl",
    "awk",
    "lua",
    "jq",
    "zig",
    "racket",
    "haskell",
    "lean",
    "dafny",
    "go",
    "ruby",
    "php",
)
TINKER_MULTILANG_EXECUTION_SCHEMA = "readable-multilang-execution/1"

_LANG_LABELS = {
    "java": "Java",
    "rust": "Rust",
    "c": "C",
    "cpp": "C++",
    "bash": "Bash",
    "perl": "Perl",
    "tcl": "Tcl",
    "awk": "AWK",
    "lua": "Lua",
    "jq": "jq",
    "zig": "Zig",
    "racket": "Racket",
    "haskell": "Haskell",
    "lean": "Lean 4",
    "dafny": "Dafny",
    "go": "Go",
    "ruby": "Ruby",
    "php": "PHP",
}
_LANG_FENCES = {
    "java": "java",
    "rust": "rust",
    "c": "c",
    "cpp": "cpp",
    "bash": "bash",
    "perl": "perl",
    "tcl": "tcl",
    "awk": "awk",
    "lua": "lua",
    "jq": "jq",
    "zig": "zig",
    "racket": "racket",
    "haskell": "haskell",
    "lean": "lean",
    "dafny": "dafny",
    "go": "go",
    "ruby": "ruby",
    "php": "php",
}


def is_multilang_language(lang: Any) -> bool:
    return isinstance(lang, str) and lang in MULTILANG_LANGUAGES


def _demand(condition: bool, message: str) -> None:
    if not condition:
        raise TypeError(message)


def _json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(value: Any) -> str:
    text = value if isinstance(value, str) else _json_compact(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_trace_format(trace_format: str) -> str:
    _demand(trace_format in TINKER_TRACE_FORMATS, "traceFormat must be full, compact, or actions-only")
    return trace_format


def _validate_reasoning_channel(channel: str) -> str:
    _demand(channel in TINKER_REASONING_CHANNELS, "reasoningChannel must be thinking or text")
    return channel


# ---------------------------------------------------------------------------
# Public Source Tool Scanner (strictly from public source, NEVER from fixture)
# ---------------------------------------------------------------------------

_JAVA_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bHost\.envGet\s*\("), "env.get"),
    (re.compile(r"\bHost\.fsReadText\s*\("), "fs.readText"),
    (re.compile(r"\bHost\.fsWriteText\s*\("), "fs.writeText"),
    (re.compile(r"\bHost\.fsExists\s*\("), "fs.exists"),
    (re.compile(r"\bHost\.kvGet\s*\("), "kv.get"),
    (re.compile(r"\bHost\.kvSet\s*\("), "kv.set"),
    (re.compile(r"\bHost\.http(?:Get|Request)\s*\("), "http.request"),
]

_RUST_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhost::env_get\s*\("), "env.get"),
    (re.compile(r"\bhost::fs_read_text\s*\("), "fs.readText"),
    (re.compile(r"\bhost::fs_write_text\s*\("), "fs.writeText"),
    (re.compile(r"\bhost::fs_exists\s*\("), "fs.exists"),
    (re.compile(r"\bhost::kv_get\s*\("), "kv.get"),
    (re.compile(r"\bhost::kv_set\s*\("), "kv.set"),
    (re.compile(r"\bhost::http_(?:get|request)\s*\("), "http.request"),
]

_C_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhost_env_get\s*\("), "env.get"),
    (re.compile(r"\bhost_fs_read_text\s*\("), "fs.readText"),
    (re.compile(r"\bhost_fs_write_text\s*\("), "fs.writeText"),
    (re.compile(r"\bhost_fs_exists\s*\("), "fs.exists"),
    (re.compile(r"\bhost_kv_get\s*\("), "kv.get"),
    (re.compile(r"\bhost_kv_set\s*\("), "kv.set"),
    (re.compile(r"\bhost_http_(?:get|request)\s*\("), "http.request"),
]

_CPP_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhost::env_get\s*\("), "env.get"),
    (re.compile(r"\bhost::fs_read_text\s*\("), "fs.readText"),
    (re.compile(r"\bhost::fs_write_text\s*\("), "fs.writeText"),
    (re.compile(r"\bhost::fs_exists\s*\("), "fs.exists"),
    (re.compile(r"\bhost::kv_get\s*\("), "kv.get"),
    (re.compile(r"\bhost::kv_set\s*\("), "kv.set"),
    (re.compile(r"\bhost::http_(?:get|request)\s*\("), "http.request"),
]

_PERL_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bHost::env_get\s*\("), "env.get"),
    (re.compile(r"\bHost::fs_read_text\s*\("), "fs.readText"),
    (re.compile(r"\bHost::fs_write_text\s*\("), "fs.writeText"),
    (re.compile(r"\bHost::fs_exists\s*\("), "fs.exists"),
    (re.compile(r"\bHost::kv_get\s*\("), "kv.get"),
    (re.compile(r"\bHost::kv_set\s*\("), "kv.set"),
    (re.compile(r"\bHost::http_(?:get|request)\s*\("), "http.request"),
]

_TCL_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhost::env_get\b"), "env.get"),
    (re.compile(r"\bhost::fs_read_text\b"), "fs.readText"),
    (re.compile(r"\bhost::fs_write_text\b"), "fs.writeText"),
    (re.compile(r"\bhost::fs_exists\b"), "fs.exists"),
    (re.compile(r"\bhost::kv_get\b"), "kv.get"),
    (re.compile(r"\bhost::kv_set\b"), "kv.set"),
    (re.compile(r"\bhost::http_(?:get|request)\b"), "http.request"),
]

_LUA_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhost[.:]env_get\s*\("), "env.get"),
    (re.compile(r"\bhost[.:]fs_read_text\s*\("), "fs.readText"),
    (re.compile(r"\bhost[.:]fs_write_text\s*\("), "fs.writeText"),
    (re.compile(r"\bhost[.:]fs_exists\s*\("), "fs.exists"),
    (re.compile(r"\bhost[.:]kv_get\s*\("), "kv.get"),
    (re.compile(r"\bhost[.:]kv_set\s*\("), "kv.set"),
    (re.compile(r"\bhost[.:]http_(?:get|request)\s*\("), "http.request"),
]

_ZIG_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhost\.(?:envGet|env_get)\s*\("), "env.get"),
    (re.compile(r"\bhost\.(?:fsReadText|fs_read_text)\s*\("), "fs.readText"),
    (re.compile(r"\bhost\.(?:fsWriteText|fs_write_text)\s*\("), "fs.writeText"),
    (re.compile(r"\bhost\.(?:fsExists|fs_exists)\s*\("), "fs.exists"),
    (re.compile(r"\bhost\.(?:kvGet|kvGetInt|kv_get|kv_get_int)\s*\("), "kv.get"),
    (re.compile(r"\bhost\.(?:kvSet|kvSetInt|kv_set|kv_set_int)\s*\("), "kv.set"),
    (re.compile(r"\bhost\.(?:httpGet|httpRequest|http_get|http_request)\s*\("), "http.request"),
]

_RACKET_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\(\s*host-env-get\b"), "env.get"),
    (re.compile(r"\(\s*host-fs-read-text\b"), "fs.readText"),
    (re.compile(r"\(\s*host-fs-write-text\b"), "fs.writeText"),
    (re.compile(r"\(\s*host-fs-exists\b"), "fs.exists"),
    (re.compile(r"\(\s*host-kv-get(?:-(?:str|int))?\b"), "kv.get"),
    (re.compile(r"\(\s*host-kv-set\b"), "kv.set"),
    (re.compile(r"\(\s*host-http-(?:get|request)\b"), "http.request"),
]

_HASKELL_HOST_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:Host\.)?envGet\b"), "env.get"),
    (re.compile(r"\b(?:Host\.)?fsReadText\b"), "fs.readText"),
    (re.compile(r"\b(?:Host\.)?fsWriteText\b"), "fs.writeText"),
    (re.compile(r"\b(?:Host\.)?fsExists\b"), "fs.exists"),
    (re.compile(r"\b(?:Host\.)?kvGet(?:Str|Int)?\b"), "kv.get"),
    (re.compile(r"\b(?:Host\.)?kvSet\b"), "kv.set"),
    (re.compile(r"\b(?:Host\.)?http(?:Get|Request)\b"), "http.request"),
]


def _scan_multilang_source_tools(source: str, language: str) -> list[str]:
    if language in ("bash", "awk", "jq", "lean", "dafny", "go", "ruby", "php"):
        return []
    patterns = {
        "java": _JAVA_HOST_PATTERNS,
        "rust": _RUST_HOST_PATTERNS,
        "cpp": _CPP_HOST_PATTERNS,
        "perl": _PERL_HOST_PATTERNS,
        "tcl": _TCL_HOST_PATTERNS,
        "lua": _LUA_HOST_PATTERNS,
        "zig": _ZIG_HOST_PATTERNS,
        "racket": _RACKET_HOST_PATTERNS,
        "haskell": _HASKELL_HOST_PATTERNS,
    }.get(language, _C_HOST_PATTERNS)
    ops: set[str] = set()
    for rx, op in patterns:
        if rx.search(source):
            ops.add(op)
    return sorted(ops)


def _uses_host_rpc(sources: list[str], language: str) -> bool:
    return any(bool(_scan_multilang_source_tools(s, language)) for s in sources)


# ---------------------------------------------------------------------------
# System Prompts & Tool Declarations
# ---------------------------------------------------------------------------

def _build_multilang_system_prompt(
    language: str,
    operations: list[str],
    *,
    multifile: bool = False,
    execution_kind: str = "function",
    world_mode: str = "scripted",
    real_io: bool = False,
    uses_host_rpc: bool = True,
) -> str:
    label = _LANG_LABELS[language]
    if execution_kind == "cli":
        runner_noun = "script" if language in ("bash", "perl", "tcl", "awk", "lua", "jq", "ruby", "php") else "compiled program"
        base = (
            f"Execute the supplied {label} CLI program directly and accurately.\n"
            "- Never invoke undeclared tools or attempt to run the program via an external shell or compiler.\n"
            "- When execution finishes, end with one JSON completion in a ```json code fence (or bare JSON):\n"
            '  {"kind":"cli","exitCode":0,"stdout":"...","stderr":"..."}\n'
            '  ({"type":"complete","kind":"cli","exitCode":0,"stdout":"...","stderr":"..."} is also accepted.)\n'
            f"- Report the exact integer exitCode, exact stdout string, and exact stderr string produced by running the {runner_noun} with the given argv and stdin."
        )
    else:
        throw_hint = (
            'Standard exceptions use {"name":"IllegalArgumentException","message":"..."}.'
            if language == "java"
            else (
                'Panics use {"name":"Panic","message":"..."}.'
                if language == "rust"
                else (
                    'Standard C++ exceptions use {"name":"std::runtime_error","message":"..."}.'
                    if language == "cpp"
                    else (
                        'Uncaught die errors use {"name":"PerlError","message":"..."}.'
                        if language == "perl"
                        else (
                            'In Tcl, every value is a string; return "value" as the exact Tcl result string. Uncaught errors use {"name":"TclError","message":"..."}.'
                            if language == "tcl"
                            else (
                                'Uncaught Lua error(...) calls use {"name":"LuaError","message":"..."}.'
                                if language == "lua"
                                else (
                                    'Error union returns use {"name":"ZigError","message":"..."}.'
                                    if language == "zig"
                                    else (
                                        'Uncaught Racket exceptions use {"name":"RacketError","message":"..."}.'
                                        if language == "racket"
                                        else (
                                            'Uncaught Haskell exceptions use {"name":"HaskellException","message":"..."}.'
                                            if language == "haskell"
                                            else (
                                                'Uncaught Lean IO errors use {"name":"LeanIOError","message":"..."}.'
                                                if language == "lean"
                                                else (
                                                    'Uncaught Dafny runtime errors use {"name":"DafnyError","message":"..."}.'
                                                    if language == "dafny"
                                                    else (
                                                        'Returned errors use {"name":"GoError","message":"..."} and panics use {"name":"GoPanic","message":"..."}.'
                                                        if language == "go"
                                                        else (
                                                            'Uncaught Ruby exceptions use {"name":"RuntimeError","message":"..."}.'
                                                            if language == "ruby"
                                                            else (
                                                                'Uncaught PHP exceptions/errors use {"name":"Exception","message":"..."}.'
                                                                if language == "php"
                                                                else 'Runtime aborts/signals use {"name":"SIGABRT","message":"..."}.'
                                                            )
                                                        )
                                                    )
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        base = (
            f"Execute the supplied {label} program directly and accurately.\n"
            "- Never invoke undeclared tools or attempt to run the program via an external shell or compiler.\n"
            "- When execution finishes, end with one JSON completion in a ```json code fence (or bare JSON):\n"
            '  {"type":"complete","kind":"return"|"throw","arguments":[final input args],"value":resultOrError}\n'
            f'- Final "arguments" must reflect all in-place input mutations. {throw_hint}'
        )

    extra: list[str] = []
    if operations:
        extra.append(
            '- Only invoke tools explicitly declared in tool_declare with {"arguments":[...]} in exact execution order '
            "for external calls made by the program; never invent observations. Independent commutative reads in the same epoch may be batched in parallel."
        )
    if world_mode == "stateful":
        if language in ("bash", "awk", "jq", "go", "ruby", "php") or (real_io and not uses_host_rpc):
            extra.append(
                "- Stateful virtual world mode: use env.get / fs.readText to inspect initial sandbox environment variables "
                "and workspace files, and fs.writeText / fs.unlink to record every filesystem mutation produced by the program."
            )
        else:
            extra.append(
                "- Stateful virtual world mode: fs.*, kv.*, and env.* operations execute live against the mutable virtual world and reflect prior mutations."
            )
    if (real_io or language in ("go", "ruby", "php")) and not uses_host_rpc and any(
        op in operations for op in ("env.get", "fs.readText", "fs.writeText", "fs.exists", "fs.unlink", "fs.readdir", "http.request")
    ):
        extra.append(
            "- Real stdlib I/O mappings: native environment reads -> env.get([key]), native sandbox file reads/checks/listings/writes/deletes -> "
            'fs.readText([path]) / fs.exists([path]) / fs.readdir([dir]) / fs.writeText([path,text]) / fs.unlink([path]), and native HTTP calls -> '
            'http.request([{"method":m,"url":u,"headers"?:h,"body"?:b}]).'
        )
    elif language not in ("bash", "awk", "jq") and any(op in operations for op in ("env.get", "fs.readText", "fs.writeText", "fs.exists", "kv.get", "kv.set", "http.request")):
        if language == "java":
            extra.append(
                "- Host I/O mappings: Host.envGet(k)->env.get([k]), Host.fsReadText(p)->fs.readText([p]), "
                "Host.fsWriteText(p,t)->fs.writeText([p,t]), Host.fsExists(p)->fs.exists([p]), "
                "Host.kvGet(k)->kv.get([k]), Host.kvSet(k,v)->kv.set([k,v]), "
                'Host.httpRequest(m,u,b)->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        elif language in ("rust", "cpp"):
            extra.append(
                "- Host I/O mappings: host::env_get(k)->env.get([k]), host::fs_read_text(p)->fs.readText([p]), "
                "host::fs_write_text(p,t)->fs.writeText([p,t]), host::fs_exists(p)->fs.exists([p]), "
                "host::kv_get(k)->kv.get([k]), host::kv_set(k,v)->kv.set([k,v]), "
                'host::http_request(m,u,b)->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        elif language == "perl":
            extra.append(
                "- Host I/O mappings: Host::env_get($k)->env.get([k]), Host::fs_read_text($p)->fs.readText([p]), "
                "Host::fs_write_text($p,$t)->fs.writeText([p,t]), Host::fs_exists($p)->fs.exists([p]), "
                "Host::kv_get($k)->kv.get([k]), Host::kv_set($k,$v)->kv.set([k,v]), "
                'Host::http_request($m,$u,$b)->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        elif language == "tcl":
            extra.append(
                "- Host I/O mappings: host::env_get k->env.get([k]), host::fs_read_text p->fs.readText([p]), "
                "host::fs_write_text p t->fs.writeText([p,t]), host::fs_exists p->fs.exists([p]), "
                "host::kv_get k->kv.get([k]), host::kv_set k v->kv.set([k,v]), "
                'host::http_request m u ?b?->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        elif language == "lua":
            extra.append(
                "- Host I/O mappings: host.env_get(k)->env.get([k]), host.fs_read_text(p)->fs.readText([p]), "
                "host.fs_write_text(p,t)->fs.writeText([p,t]), host.fs_exists(p)->fs.exists([p]), "
                "host.kv_get(k)->kv.get([k]), host.kv_set(k,v)->kv.set([k,v]), "
                'host.http_request(m,u,b)->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        elif language == "zig":
            extra.append(
                "- Host I/O mappings: host.envGet(alloc,k)->env.get([k]), host.fsReadText(alloc,p)->fs.readText([p]), "
                "host.fsWriteText(p,t)->fs.writeText([p,t]), host.fsExists(p)->fs.exists([p]), "
                "host.kvGet/kvGetInt(...,k)->kv.get([k]), host.kvSet/kvSetInt(k,v)->kv.set([k,v]), "
                'host.httpRequest(alloc,m,u,b)->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        elif language == "racket":
            extra.append(
                "- Host I/O mappings: (host-env-get k)->env.get([k]), (host-fs-read-text p)->fs.readText([p]), "
                "(host-fs-write-text p t)->fs.writeText([p,t]), (host-fs-exists p)->fs.exists([p]), "
                "(host-kv-get k)->kv.get([k]), (host-kv-set k v)->kv.set([k,v]), "
                '(host-http-request m u [b])->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        elif language == "haskell":
            extra.append(
                "- Host I/O mappings: Host.envGet k->env.get([k]), Host.fsReadText p->fs.readText([p]), "
                "Host.fsWriteText p t->fs.writeText([p,t]), Host.fsExists p->fs.exists([p]), "
                "Host.kvGet/kvGetStr/kvGetInt k->kv.get([k]), Host.kvSet k v->kv.set([k,v]), "
                'Host.httpRequest m u mb->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
        else:
            extra.append(
                "- Host I/O mappings: host_env_get(k,...)->env.get([k]), host_fs_read_text(p,...)->fs.readText([p]), "
                "host_fs_write_text(p,t)->fs.writeText([p,t]), host_fs_exists(p)->fs.exists([p]), "
                "host_kv_get(k,...)->kv.get([k]), host_kv_set(k,v)->kv.set([k,v]), "
                'host_http_request(m,u,b,...)->http.request([{"method":m,"url":u,"body"?:b}]).'
            )
    if multifile or CODE_LOAD_OPERATION in operations:
        extra.append(
            '- Multi-file repository mode: only the entry file is shown initially. Call code.load with '
            '{"arguments":[{"path":"..."}]} (whole file for small files), '
            '{"arguments":[{"path":"...","mode":"outline"|"imports"}]}, '
            '{"arguments":[{"path":"...","symbol":"..."}]} (symbol snippet for large files), or '
            '{"arguments":[{"path":"...","start_line":N,"end_line":M}]} whenever you need code from another file; '
            "you may batch multiple requests."
        )
    if CONTEXT_HANDOVER_OPERATION in operations:
        extra.append(
            '- Context compaction: you may invoke context.handover with {"state":"...","load":[...],"drop_previous_code":true} '
            "to compact conversation history into a fresh lean window while preserving all completed external effects and mutable virtual world state."
        )
    return base + ("\n" + "\n".join(extra) if extra else "")


def _is_handover_enabled(prepared: dict[str, Any]) -> bool:
    task = prepared.get("task") if isinstance(prepared.get("task"), dict) else {}
    declared = prepared.get("declaredTools") or task.get("declaredTools")
    return bool(
        (is_multifile_task(prepared) and (
            len(prepared["files"]) > ADAPTIVE_MANIFEST_FILE_THRESHOLD
            or prepared.get("entryFile") not in prepared.get("initialLoadedFiles", [prepared.get("entryFile")])
        ))
        or prepared.get("enableHandover")
        or task.get("enableHandover")
        or (isinstance(declared, list) and CONTEXT_HANDOVER_OPERATION in declared)
    )


def _tool_declaration(operation: str, language: str) -> dict[str, Any]:
    if operation == CONTEXT_HANDOVER_OPERATION:
        return copy.deepcopy(CONTEXT_HANDOVER_TOOL_SPEC)
    if operation == CODE_SEARCH_OPERATION:
        return copy.deepcopy(CODE_SEARCH_TOOL_SPEC)
    if operation == CODE_LIST_OPERATION:
        return copy.deepcopy(CODE_LIST_TOOL_SPEC)
    if operation == CODE_LOAD_OPERATION:
        return {
            "type": "function",
            "function": {
                "name": CODE_LOAD_OPERATION,
                "description": MULTILANG_CODE_LOAD_TOOL_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "arguments": {
                            "type": "array",
                            "description": "One or more code.load request objects ({path, symbol?, start_line?, end_line?}).",
                        }
                    },
                    "required": ["arguments"],
                },
            },
        }
    spec = PY_HOST_OPERATIONS.get(operation) or PY_HOST_OPERATIONS.get(canonicalize_operation_name(operation))
    if spec is None:
        from .effects_v2 import EFFECTS_V2_OPERATIONS

        v2 = EFFECTS_V2_OPERATIONS.get(operation)
        if v2 is not None:
            spec = {"description": f"{v2['description']} Schema: {v2['schema']}"}
    if spec is None:
        _REACTIVE_OPS = {
            "event.recv": "Receive the next pending reactive host event (in browser tasks, commit the rendered DOM with dom.commit after EVERY handled event, including initial navigate, before calling event.recv again). Schema: {timeoutMs?} -> {eventId, kind, ...}",
            "event.reply": "Reply to a received reactive RPC event. Schema: {eventId, result?, error?} -> {ok}",
            "io.read": "Read bytes from stdin stream. Schema: {maxBytes?} -> {data, eof}",
            "io.readLine": "Read one line from stdin stream. Schema: {} -> {line, eof}",
            "io.write": "Write text/bytes to stdout/stderr stream. Schema: {stream?, data} -> {written}",
            "proc.spawn": "Spawn an interactive child process with stdin/stdout pipes. Schema: {cmd, argv?, env?, cwd?} -> {pid}",
            "proc.write": "Write data to a spawned process stdin pipe (optionally closing stdin). Schema: {pid, data?, close?} -> {written}",
            "proc.read": "Read available stdout/stderr output from a spawned process. Schema: {pid, maxBytes?} -> {stdout, stderr, eof}",
            "proc.wait": "Wait for a spawned child process to exit. Schema: {pid} -> {exitCode}",
            "fs.rename": "Atomically rename a workspace file/path. Schema: {from, to} -> {ok}",
            "fs.lock": "Acquire an advisory file lock. Schema: {path, mode?, nonBlocking?} -> {locked}",
            "fs.unlock": "Release an advisory file lock. Schema: {path} -> {unlocked}",
            "dom.commit": "Commit the complete rendered browser DOM snapshot (include all body elements such as canvas, modals, inputs, and containers, omitting script/style) after EVERY handled event (including initial navigate). Schema: {eventId?, state: {title, body: '<body>...</body>' | {tag: 'body', attrs?, children: [...]}}} OR {eventId?, html: '<html>...'} OR {eventId?, patch: [...]} -> {ok}",
            "browser.download": "Trigger a browser file download. Schema: {filename, content, mimeType?} -> {ok}",
            "browser.timerSchedule": "Schedule a browser timer callback. Schema: {delayMs, timerId?} -> {ok}",
            "mujoco.observe": "Observe the current MuJoCo simulation state (qpos, qvel, sensors, contacts). Schema: {} -> {time, qpos, qvel, sensors, contacts}",
            "mujoco.step": "Advance the MuJoCo simulation with actuator controls. Schema: {ctrl: number[], steps?: int} -> {time, qpos, qvel, sensors, contacts}",
            "scpi.query": "Send a SCPI query command to the instrument and read its response string. Schema: {command: string} -> string",
            "scpi.write": "Send a SCPI write command to the instrument. Schema: {command: string} -> null",
            "epics.get": "Read an EPICS process variable (PV) value. Schema: {pv: string} -> any",
            "epics.put": "Write an EPICS process variable (PV) value. Schema: {pv: string, value: any} -> {ok}",
            "modbus.read": "Read Modbus registers/coils. Schema: {address: int, count?: int, unit?: int} -> number[]",
            "modbus.write": "Write Modbus register(s)/coil(s). Schema: {address: int, value: int|number[], unit?: int} -> {ok}",
            "can.send": "Transmit a CAN frame. Schema: {arbitration_id: int, data: int[]} -> {ok}",
            "can.recv": "Receive the next CAN frame. Schema: {timeoutMs?} -> {arbitration_id, data}",
            "db.lock": "Acquire a database lock. Schema: {name?} -> {locked}",
            "db.unlock": "Release a database lock. Schema: {name?} -> {unlocked}",
            "coro.spawn": "Spawn a persistent suspended subagent/subtask coroutine frame. Schema: {coroId?, role?, program?, entry?, init?, kbFamily?, parentId?} -> {coroId, role, status, turnIndex, depth}",
            "coro.resume": "Resume a suspended coroutine with an input message until it yields or completes. Schema: {coroId, message?, maxSteps?} -> {coroId, status, output, turnIndex}",
            "coro.yield": "Yield a value from the current coroutine and suspend until resumed. Schema: {value} -> {ack, resumeMessage}",
            "coro.fork": "Fork a suspended coroutine into an independent branch sharing prefix state. Schema: {coroId, newCoroId?} -> {coroId, parentId, role, status, turnIndex, depth}",
            "coro.close": "Close a coroutine frame and release its state. Schema: {coroId} -> {coroId, closed}",
            "coro.list": "List active (or all) coroutine frames in the session. Schema: {includeClosed?, role?} -> {frames, count}",
        }
        if operation in _REACTIVE_OPS:
            spec = {"description": _REACTIVE_OPS[operation]}
    label = _LANG_LABELS.get(language, language)
    desc = spec["description"].replace("Python", label) if spec else f"Invoke {label} external operation {operation}."
    return {
        "type": "function",
        "function": {
            "name": operation,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "arguments": {
                        "type": "array",
                        "description": f"Ordered arguments passed to {operation}.",
                    }
                },
                "required": ["arguments"],
            },
        },
    }


def _is_real_io_task(prepared: dict[str, Any]) -> bool:
    task = prepared.get("task") if isinstance(prepared.get("task"), dict) else {}
    return bool(
        prepared.get("realIo")
        or task.get("realIo")
        or prepared.get("httpFixtures")
        or task.get("httpFixtures")
    )


def _skip_vendor_inst(prepared: dict[str, Any], rel: str) -> bool:
    """Skip trace-injecting into verbatim third-party vendor/OSS library modules on realIo tasks."""
    if not _is_real_io_task(prepared):
        return False
    norm = rel.replace("\\", "/")
    return norm.startswith(("vendor/", "src/vendor/", "lib/vendor/", "include/", "org/", "com/"))


def _stateful_world_tools(prepared: dict[str, Any]) -> set[str]:
    tools: set[str] = set()
    world_mode = prepared.get("worldMode") or (prepared.get("task") or {}).get("worldMode") or "scripted"
    language = prepared.get("language") or (prepared.get("task") or {}).get("language") or ""
    real_io = _is_real_io_task(prepared)
    if world_mode == "stateful":
        iw = prepared.get("initialWorld") or (prepared.get("task") or {}).get("initialWorld") or {}
        ew = prepared.get("expectedFinalWorld") or (prepared.get("task") or {}).get("expectedFinalWorld") or {}
        if "fs" in iw or "fs" in ew:
            tools.update(("fs.exists", "fs.readText", "fs.writeText"))
            if language in ("bash", "awk", "jq", "go", "ruby", "php") or real_io:
                tools.add("fs.unlink")
            if real_io:
                tools.add("fs.readdir")
        if "kv" in iw or "kv" in ew:
            tools.update(("kv.get", "kv.set"))
        if "env" in iw:
            tools.add("env.get")
    if real_io:
        http_fixtures = prepared.get("httpFixtures") or (prepared.get("task") or {}).get("httpFixtures")
        fixture_calls = (prepared.get("fixture") or {}).get("calls") or []
        if http_fixtures or any(
            isinstance(c, dict) and canonicalize_operation_name(c.get("operation")) == "http.request"
            for c in fixture_calls
        ):
            tools.add("http.request")
    declared = prepared.get("declaredTools")
    if isinstance(declared, list):
        tools.update(t for t in declared if isinstance(t, str) and t)
    if _is_handover_enabled(prepared):
        tools.add(CONTEXT_HANDOVER_OPERATION)
    return tools


def initial_messages(prepared: dict[str, Any]) -> list[dict[str, Any]]:
    """Build initial public messages (system, optional tool_declare, user)."""
    language = prepared["language"]
    label = _LANG_LABELS[language]
    fence = _LANG_FENCES[language]
    execution_kind = prepared.get("executionKind") or "function"
    world_mode = prepared.get("worldMode") or "scripted"
    real_io = _is_real_io_task(prepared)
    extra_tools = _stateful_world_tools(prepared)

    if is_multifile_task(prepared):
        files = prepared["files"]
        entry_file = prepared["entryFile"]
        loaded_files = prepared.get("initialLoadedFiles", [entry_file])
        op_set: set[str] = {CODE_LOAD_OPERATION} | extra_tools
        if len(files) > ADAPTIVE_MANIFEST_FILE_THRESHOLD or (prepared.get("task") or {}).get("enableCodeSearch"):
            op_set.update({CODE_SEARCH_OPERATION, CODE_LIST_OPERATION})
        scanned_host_ops: set[str] = set()
        for src in files.values():
            scanned = _scan_multilang_source_tools(src, language)
            scanned_host_ops.update(scanned)
            op_set.update(scanned)
        operations = sorted(op_set)
        manifest = render_multilang_manifest(files, entry_file, loaded_files, language=language)
        parts = [
            f"Execute this multi-file {label} CLI repository:"
            if execution_kind == "cli"
            else f"Execute this multi-file {label} repository:",
            manifest,
        ]
        if entry_file not in loaded_files:
            parts.append(f"Entry file: {entry_file} (use code.load on demand).")
        for path in loaded_files:
            load_label = "Loaded entry file" if path == entry_file else "Loaded file"
            parts.extend([f"{load_label} ({path}):", f"```{fence}\n{files[path]}\n```"])
        if execution_kind == "cli":
            parts.append("Command argv: " + _json_compact(prepared.get("argv") or []))
            parts.append("Stdin: " + _json_compact(prepared.get("stdin") or ""))
            if (language in ("bash", "awk", "tcl", "lua", "jq", "go", "ruby", "php") or real_io) and world_mode == "scripted" and isinstance(prepared.get("initialWorld"), dict):
                iw = prepared["initialWorld"]
                if iw.get("env"):
                    parts.append("Environment: " + _json_compact(dict(sorted(iw["env"].items()))))
                if iw.get("fs"):
                    parts.append("Sandbox files: " + _json_compact(dict(sorted(iw["fs"].items()))))
        else:
            parts.append(
                f"Entry: {prepared['entry']} in {entry_file} with arguments "
                + _json_compact(encode_readable(prepared["args"]))
            )
            if real_io and world_mode == "scripted" and isinstance(prepared.get("initialWorld"), dict):
                iw = prepared["initialWorld"]
                if iw.get("env"):
                    parts.append("Environment: " + _json_compact(dict(sorted(iw["env"].items()))))
                if iw.get("fs"):
                    parts.append("Sandbox files: " + _json_compact(dict(sorted(iw["fs"].items()))))
        system_prompt = _build_multilang_system_prompt(
            language,
            operations,
            multifile=True,
            execution_kind=execution_kind,
            world_mode=world_mode,
            real_io=real_io,
            uses_host_rpc=bool(scanned_host_ops),
        )
    else:
        scanned_ops = _scan_multilang_source_tools(prepared["source"], language)
        operations = sorted(set(scanned_ops) | extra_tools)
        if execution_kind == "cli":
            parts = [
                f"Execute this {label} CLI program:",
                f"```{fence}\n{prepared['source']}\n```",
                "Command argv: " + _json_compact(prepared.get("argv") or []),
                "Stdin: " + _json_compact(prepared.get("stdin") or ""),
            ]
            if (language in ("bash", "awk", "tcl", "lua", "jq", "go", "ruby", "php") or real_io) and world_mode == "scripted" and isinstance(prepared.get("initialWorld"), dict):
                iw = prepared["initialWorld"]
                if iw.get("env"):
                    parts.append("Environment: " + _json_compact(dict(sorted(iw["env"].items()))))
                if iw.get("fs"):
                    parts.append("Sandbox files: " + _json_compact(dict(sorted(iw["fs"].items()))))
        else:
            parts = [
                f"Execute this {label} program:",
                f"```{fence}\n{prepared['source']}\n```",
                f"Entry: {prepared['entry']} with arguments " + _json_compact(encode_readable(prepared["args"])),
            ]
            if real_io and world_mode == "scripted" and isinstance(prepared.get("initialWorld"), dict):
                iw = prepared["initialWorld"]
                if iw.get("env"):
                    parts.append("Environment: " + _json_compact(dict(sorted(iw["env"].items()))))
                if iw.get("fs"):
                    parts.append("Sandbox files: " + _json_compact(dict(sorted(iw["fs"].items()))))
        system_prompt = _build_multilang_system_prompt(
            language,
            operations,
            multifile=False,
            execution_kind=execution_kind,
            world_mode=world_mode,
            real_io=real_io,
            uses_host_rpc=bool(scanned_ops),
        )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if operations:
        tools = [_tool_declaration(op, language) for op in operations]
        messages.append({"role": "tool_declare", "content": _json_compact(tools)})
    messages.append({"role": "user", "content": "\n".join(parts)})
    return messages


# ---------------------------------------------------------------------------
# Task Normalization
# ---------------------------------------------------------------------------

def _normalize_world(raw: Any, *, allow_env: bool = True) -> dict[str, Any] | None:
    if raw is None:
        return None
    _demand(isinstance(raw, dict), "World spec must be a dict")
    out: dict[str, Any] = {}
    if "fs" in raw and raw["fs"] is not None:
        _demand(isinstance(raw["fs"], dict), "World fs must be a dict")
        out["fs"] = {str(k): str(v) for k, v in raw["fs"].items()}
    if "kv" in raw and raw["kv"] is not None:
        _demand(isinstance(raw["kv"], dict), "World kv must be a dict")
        out["kv"] = {str(k): copy.deepcopy(v) for k, v in raw["kv"].items()}
    if allow_env and "env" in raw and raw["env"] is not None:
        _demand(isinstance(raw["env"], dict), "World env must be a dict")
        out["env"] = {str(k): str(v) for k, v in raw["env"].items() if v is not None}
    return out


def normalize_multilang_task(input_task: dict[str, Any]) -> dict[str, Any]:
    _demand(isinstance(input_task, dict), "Task must be a dict")
    task_id = input_task.get("id")
    family = input_task.get("family")
    language = input_task.get("language")
    _demand(isinstance(task_id, str) and 0 < len(task_id) <= 256, "Task id required")
    _demand(isinstance(family, str) and len(family) > 0, "Source family required")
    _demand(is_multilang_language(language), f"Unsupported language: {language!r}")

    default_exec_kind = "cli" if language in ("bash", "awk", "jq", "lean", "dafny") else "function"
    execution_kind = input_task.get("executionKind", default_exec_kind)
    _demand(execution_kind in ("function", "cli"), "executionKind must be function or cli")
    if language in ("bash", "awk", "jq", "lean", "dafny"):
        _demand(execution_kind == "cli", f"{language} tasks require executionKind == 'cli'")
    world_mode = input_task.get("worldMode", "scripted")
    _demand(world_mode in ("scripted", "stateful"), "worldMode must be scripted or stateful")

    initial_world = _normalize_world(input_task.get("initialWorld"), allow_env=True)
    expected_final_world = _normalize_world(input_task.get("expectedFinalWorld"), allow_env=False)
    declared_tools_raw = input_task.get("declaredTools")
    declared_tools = list(declared_tools_raw) if isinstance(declared_tools_raw, list) else None

    argv: list[str] | None = None
    stdin = ""
    expected_cli: dict[str, Any] | None = None
    if execution_kind == "cli":
        argv_raw = input_task.get("argv", [])
        _demand(isinstance(argv_raw, list) and all(isinstance(a, str) for a in argv_raw), "CLI argv must be list[str]")
        argv = list(argv_raw)
        stdin = str(input_task.get("stdin", ""))
        if isinstance(input_task.get("expectedCli"), dict):
            ec = input_task["expectedCli"]
            expected_cli = {
                "exitCode": int(ec.get("exitCode", 0)),
                "stdout": str(ec.get("stdout", "")),
                "stderr": str(ec.get("stderr", "")),
            }

    multifile = is_multifile_task(input_task)
    norm_files: dict[str, str] | None = None
    norm_entry_file: str | None = None
    norm_initial_loaded: list[str] | None = None
    if multifile:
        entry_file_raw = input_task.get("entryFile")
        _demand(isinstance(entry_file_raw, str) and len(entry_file_raw) > 0, "entryFile required for multi-file task")
        norm_files, norm_entry_file, norm_initial_loaded = normalize_codebase_files(
            input_task["files"],
            entry_file_raw,
            input_task.get("initialLoadedFiles"),
        )
        source = norm_files[norm_entry_file]
        source_hash = normalized_multilang_multifile_hash(norm_files, norm_entry_file, language)
    else:
        source = input_task.get("source")
        _demand(isinstance(source, str) and 0 < len(source) <= 262144, "Bounded source required")
        source_hash = normalized_multilang_source_digest(source, language)

    default_entry = "main" if execution_kind == "cli" else ("Solution.run" if language == "java" else "run")
    entry = input_task.get("entry", default_entry)
    _demand(isinstance(entry, str) and len(entry) > 0, "Entry required")

    args = decode_readable(input_task.get("args", []))
    _demand(isinstance(args, list) and len(args) <= 32, "At most 32 input arguments supported")

    expected_outcome: dict[str, Any] | None = None
    if isinstance(input_task.get("expectedOutcome"), dict):
        eo = input_task["expectedOutcome"]
        _demand(eo.get("kind") in ("return", "throw"), "Invalid expectedOutcome kind")
        eo_args = decode_readable(eo["arguments"]) if "arguments" in eo else copy.deepcopy(args)
        eo_val = decode_readable(eo.get("value"))
        expected_outcome = {"kind": eo["kind"], "graph": describe_graph([*eo_args, eo_val])}

    fixture_raw = input_task.get("fixture") or {}
    _demand(isinstance(fixture_raw, dict), "Fixture must be a dict")
    calls_raw = copy.deepcopy(fixture_raw.get("calls") or [])
    decoded_calls: list[dict[str, Any]] = []
    for call in calls_raw:
        _demand(isinstance(call, dict) and isinstance(call.get("operation"), str), "Invalid fixture call")
        c_args = decode_readable(call.get("arguments", []))
        _demand(isinstance(c_args, list), "Fixture call arguments must be a list")
        c_status = call.get("status", "fulfilled")
        _demand(c_status in ("fulfilled", "rejected"), "Fixture status must be fulfilled or rejected")
        c_result = decode_readable(call.get("result"))
        decoded_calls.append({
            "operation": call["operation"],
            "arguments": c_args,
            "argumentGraph": describe_graph(c_args),
            "status": c_status,
            "result": c_result,
        })

    timeout_ms = int(input_task.get("timeoutMs", 15000))
    _demand(0 < timeout_ms <= 60_000, "Invalid timeoutMs")

    arg_types = list(input_task["argTypes"]) if isinstance(input_task.get("argTypes"), list) else None
    return_type = str(input_task["returnType"]) if isinstance(input_task.get("returnType"), str) else None
    batch_reads = bool(input_task.get("batchCommutativeReads", False))
    enable_handover = bool(input_task.get("enableHandover", False))
    code_load_plan = input_task.get("codeLoadPlan") if isinstance(input_task.get("codeLoadPlan"), list) else None

    http_fixtures_raw = input_task.get("httpFixtures")
    http_fixtures: list[dict[str, Any]] | None = None
    if http_fixtures_raw is not None:
        _demand(isinstance(http_fixtures_raw, list) and all(isinstance(r, dict) for r in http_fixtures_raw), "httpFixtures must be list[dict]")
        http_fixtures = copy.deepcopy(http_fixtures_raw)
    real_io = bool(input_task.get("realIo", False) or http_fixtures)
    http_canonical_origin = str(input_task.get("httpCanonicalOrigin", "http://api.local")).rstrip("/")
    raw_base_env = input_task.get("httpBaseUrlEnv")
    if isinstance(raw_base_env, str) and raw_base_env.strip():
        http_base_url_env: list[str] = [raw_base_env.strip()]
    elif isinstance(raw_base_env, list) and all(isinstance(x, str) and x.strip() for x in raw_base_env):
        http_base_url_env = [x.strip() for x in raw_base_env]
    else:
        http_base_url_env = ["API_BASE_URL"]

    canonical_task: dict[str, Any] = {
        **copy.deepcopy(input_task),
        "id": task_id,
        "family": family,
        "source": source,
        "entry": entry,
        "language": language,
        "args": encode_readable(args),
        "fixture": {
            "calls": [
                {
                    "operation": c["operation"],
                    "arguments": encode_readable(c["arguments"]),
                    "status": c["status"],
                    "result": encode_readable(c["result"], allow_exceptions=True),
                }
                for c in decoded_calls
            ]
        },
        "timeoutMs": timeout_ms,
    }
    if execution_kind != "function":
        canonical_task["executionKind"] = execution_kind
        canonical_task["argv"] = argv
        canonical_task["stdin"] = stdin
        if expected_cli is not None:
            canonical_task["expectedCli"] = expected_cli
    if world_mode != "scripted":
        canonical_task["worldMode"] = world_mode
    if initial_world is not None:
        canonical_task["initialWorld"] = copy.deepcopy(initial_world)
    if expected_final_world is not None:
        canonical_task["expectedFinalWorld"] = copy.deepcopy(expected_final_world)
    if declared_tools is not None:
        canonical_task["declaredTools"] = declared_tools
    if arg_types is not None:
        canonical_task["argTypes"] = arg_types
    if return_type is not None:
        canonical_task["returnType"] = return_type
    if batch_reads:
        canonical_task["batchCommutativeReads"] = True
    if enable_handover:
        canonical_task["enableHandover"] = True
    if real_io:
        canonical_task["realIo"] = True
    if http_fixtures is not None:
        canonical_task["httpFixtures"] = copy.deepcopy(http_fixtures)
        if http_canonical_origin != "http://api.local":
            canonical_task["httpCanonicalOrigin"] = http_canonical_origin
        if http_base_url_env != ["API_BASE_URL"]:
            canonical_task["httpBaseUrlEnv"] = list(http_base_url_env)
    if multifile:
        assert norm_files is not None and norm_entry_file is not None and norm_initial_loaded is not None
        canonical_task["files"] = norm_files
        if code_load_plan is not None:
            canonical_task["codeLoadPlan"] = copy.deepcopy(code_load_plan)
        canonical_task["entryFile"] = norm_entry_file
        if "initialLoadedFiles" in input_task or norm_initial_loaded != [norm_entry_file]:
            canonical_task["initialLoadedFiles"] = norm_initial_loaded

    out: dict[str, Any] = {
        "id": task_id,
        "family": family,
        "language": language,
        "sourceHash": source_hash,
        "source": source,
        "entry": entry,
        "args": args,
        "argTypes": arg_types,
        "returnType": return_type,
        "fixture": {"calls": decoded_calls},
        "executionKind": execution_kind,
        "worldMode": world_mode,
        "batchCommutativeReads": batch_reads,
        "enableHandover": enable_handover,
        "realIo": real_io,
        "httpFixtures": http_fixtures,
        "httpCanonicalOrigin": http_canonical_origin,
        "httpBaseUrlEnv": http_base_url_env,
        "codeLoadPlan": code_load_plan,
        "timeoutMs": timeout_ms,
        "task": canonical_task,
    }
    if execution_kind == "cli":
        out["argv"] = argv
        out["stdin"] = stdin
        if expected_cli is not None:
            out["expectedCli"] = expected_cli
    if initial_world is not None:
        out["initialWorld"] = initial_world
    if expected_final_world is not None:
        out["expectedFinalWorld"] = expected_final_world
    if declared_tools is not None:
        out["declaredTools"] = declared_tools
    if expected_outcome is not None:
        out["expectedOutcome"] = expected_outcome
    if multifile:
        out["files"] = norm_files
        out["entryFile"] = norm_entry_file
        out["initialLoadedFiles"] = norm_initial_loaded
    return out


# ---------------------------------------------------------------------------
# Deterministic Host RPC Broker (JSON-over-pipe, works for Java, Rust, C)
# ---------------------------------------------------------------------------

class _HostRpcBroker:
    """Serves deterministic host I/O RPC requests from a native child process over OS pipes."""

    def __init__(
        self,
        *,
        world_mode: str,
        initial_world: dict[str, Any] | None,
        fixture_calls: list[dict[str, Any]],
        trace_file: Path | None,
    ) -> None:
        self._is_stateful = world_mode == "stateful"
        self._world = StatefulVirtualWorld(initial_world or {}) if self._is_stateful else None
        self._scripted_calls = [
            c for c in fixture_calls if not (self._is_stateful and is_stateful_world_operation(c["operation"]))
        ]
        self._scripted_idx = 0
        self._trace_file = trace_file
        self.effects: list[dict[str, Any]] = []
        self.recorded_calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self._call_seq = 0

    def _emit_turn_split(self) -> None:
        if self._trace_file is not None:
            with self._trace_file.open("a", encoding="utf-8") as fh:
                fh.write('{"ev":"turn_split"}\n')
                fh.flush()

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        op = canonicalize_operation_name(req.get("op"))
        args = req.get("args")
        if not isinstance(op, str) or not isinstance(args, list):
            raise TypeError(f"Malformed host RPC request: {req!r}")
        # Flush a turn_split BEFORE returning observation to guest so trace stays strictly causal.
        self._emit_turn_split()

        if self._is_stateful and self._world is not None and is_stateful_world_operation(op):
            status, value = self._world.execute(op, args)
        else:
            if self._scripted_idx >= len(self._scripted_calls):
                raise RuntimeError(f"Unexpected external call {op}({args!r}): scripted fixture exhausted")
            exp = self._scripted_calls[self._scripted_idx]
            exp_op = canonicalize_operation_name(exp["operation"])
            actual_graph = describe_graph(args)
            if exp_op != op or not _expected_arguments_match(op, args, actual_graph, exp):
                raise RuntimeError(
                    f"External call mismatch at #{self._scripted_idx}: got {op}({args!r}), expected {exp_op}({exp['arguments']!r})"
                )
            self._scripted_idx += 1
            status = exp["status"]
            value = exp["result"]

        call_id = self._call_seq
        self._call_seq += 1
        arg_graph = describe_graph(args)
        self.effects.append({
            "kind": "dispatch",
            "call": call_id,
            "operation": op,
            "arguments": arg_graph,
        })
        self.effects.append({
            "kind": "settlement",
            "call": call_id,
            "operation": op,
            "status": status,
            "result": describe_graph([value], allow_exceptions=True),
        })
        self.recorded_calls.append({
            "operation": op,
            "arguments": copy.deepcopy(args),
            "argumentGraph": arg_graph,
            "status": status,
            "result": copy.deepcopy(value),
        })
        return {"status": status, "value": encode_readable(value, allow_exceptions=True)}

    def snapshot(self) -> dict[str, Any] | None:
        return self._world.snapshot() if self._world is not None else None


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """SIGKILL a child started with ``start_new_session=True`` together with every descendant."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _communicate_or_kill_group(
    proc: subprocess.Popen[str],
    *,
    stdin_text: str,
    timeout_s: float,
    label: str,
) -> tuple[str, str]:
    """``communicate`` with a timeout that kills the whole process group.

    Killing only the direct child leaves grandchildren (a shell's background jobs,
    a tracee under ``strace -f``) alive and holding the stdout/stderr pipes open, so
    the follow-up ``communicate()`` blocks for as long as they live and the timeout
    is silently ignored.
    """
    try:
        return proc.communicate(input=stdin_text, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        raise RuntimeError(f"{label} execution timed out after {timeout_s:g}s") from None
    except BaseException:
        _kill_process_group(proc)
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
        raise


# Host variables that must never reach a native program under capture: credentials
# (the operator's TINKER_API_KEY, cloud and VCS tokens) and JVM option hooks, which
# make the JVM print "Picked up JAVA_TOOL_OPTIONS: ..." and so leak host-specific
# text into captured stderr.
_HOST_ONLY_ENV_NAMES = frozenset({
    "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS",
    "JDK_JAVA_OPTIONS",
    "SSH_AUTH_SOCK",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "KUBECONFIG",
    "NETRC",
})
_HOST_ONLY_ENV_PREFIXES = ("AWS_", "AZURE_", "GCLOUD_", "CLOUDSDK_")
_HOST_SECRET_ENV_RE = re.compile(
    r"API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_?KEY|ACCESS_?KEY",
    re.IGNORECASE,
)


def _is_host_only_env_name(name: str) -> bool:
    return (
        name in _HOST_ONLY_ENV_NAMES
        or name.startswith(_HOST_ONLY_ENV_PREFIXES)
        or _HOST_SECRET_ENV_RE.search(name) is not None
    )


def _native_host_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """The parent environment minus credentials and host-only hooks, overlaid with ``extra_env``.

    ``extra_env`` is applied last and unfiltered, so harness variables and a task's own
    ``initialWorld.env`` always reach the program.
    """
    env = {k: v for k, v in os.environ.items() if not _is_host_only_env_name(k)}
    env.update(extra_env or {})
    return env


def _run_binary_with_rpc(
    cmd: list[str],
    *,
    cwd: Path,
    stdin_text: str,
    timeout_s: float,
    extra_env: dict[str, str],
    broker: _HostRpcBroker,
    inherit_host_env: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` with a host RPC channel on inherited fds.

    With ``inherit_host_env=False`` the program sees exactly ``extra_env`` (plus the RPC
    fd variables); real-IO capture relies on that to keep its environment clean.
    """
    req_r, req_w = os.pipe()
    resp_r, resp_w = os.pipe()
    env = {
        **(_native_host_env(extra_env) if inherit_host_env else extra_env),
        "TINKER_HOST_REQ_FD": str(req_w),
        "TINKER_HOST_RESP_FD": str(resp_r),
    }

    def _serve() -> None:
        try:
            with os.fdopen(req_r, "r", encoding="utf-8") as fr, os.fdopen(resp_w, "w", encoding="utf-8") as fw:
                for line in fr:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        req = json.loads(line)
                        resp = broker.handle_request(req)
                    except Exception as exc:
                        broker.error = exc
                        resp = {"status": "rejected", "value": {"name": type(exc).__name__, "message": str(exc)}}
                    fw.write(_json_compact(resp) + "\n")
                    fw.flush()
        except Exception as exc:
            if broker.error is None:
                broker.error = exc

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        pass_fds=(req_w, resp_r),
        start_new_session=True,
    )
    os.close(req_w)
    os.close(resp_r)

    server = threading.Thread(target=_serve, daemon=True)
    server.start()
    try:
        stdout, stderr = _communicate_or_kill_group(proc, stdin_text=stdin_text, timeout_s=timeout_s, label="Native")
    except BaseException:
        server.join(timeout=1.0)
        raise
    server.join(timeout=2.0)
    if broker.error is not None:
        raise RuntimeError(f"Host RPC error: {broker.error}") from broker.error
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


# ---------------------------------------------------------------------------
# Real-Life Stdlib/OS Side-Effect Capture Engine:
#   1) Deterministic Local Loopback HTTP Recording Proxy (_RecordingHttpProxy)
#   2) Isolated Sandboxed Filesystem + Clean OS Env Capture (_RealIoRunContext)
# ---------------------------------------------------------------------------

_EPHEMERAL_HTTP_HEADERS = frozenset({
    "host",
    "user-agent",
    "connection",
    "content-length",
    "accept-encoding",
    "te",
    "transfer-encoding",
    "expect",
    "http2-settings",
    "upgrade",
    "keep-alive",
    "proxy-connection",
    "pragma",
    "cache-control",
})

_DEFAULT_ACCEPT_VALUES = frozenset({
    "*/*",
    "text/html, image/gif, image/jpeg, *; q=.2, */*; q=.2",
})


class _RecordingHttpProxy:
    """Deterministic loopback-only HTTP/1.1 recording proxy for native stdlib clients.

    Binds strictly to ``127.0.0.1:0`` (ephemeral port, zero external network access),
    serves scripted deterministic route fixtures (including stateful per-route response
    sequences like 503->200, 429 Retry-After->200, 409 Conflict, 401->refresh->200),
    emits causal ``turn_split`` markers to the trace file before replying, and records
    canonical ``http.request`` calls with the ephemeral port rewritten to
    ``canonical_origin`` (default ``http://api.local``).
    """

    def __init__(
        self,
        routes: list[dict[str, Any]],
        *,
        canonical_origin: str = "http://api.local",
        trace_file: Path | None = None,
    ) -> None:
        self._routes = copy.deepcopy(routes)
        self._canonical_origin = canonical_origin.rstrip("/")
        parsed_origin = urlsplit(self._canonical_origin)
        self._canonical_host = parsed_origin.netloc or "api.local"
        self._trace_file = trace_file
        self._lock = threading.Lock()
        self._route_hits: dict[int, int] = {}
        self.recorded_calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _read_body(self) -> bytes:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    chunks: list[bytes] = []
                    while True:
                        size_line = self.rfile.readline()
                        if not size_line:
                            break
                        size_str = size_line.split(b";", 1)[0].strip()
                        if not size_str:
                            continue
                        chunk_len = int(size_str, 16)
                        if chunk_len == 0:
                            # Consume optional trailer headers until blank line
                            while True:
                                trailer = self.rfile.readline()
                                if not trailer or trailer in (b"\r\n", b"\n"):
                                    break
                            break
                        chunks.append(self.rfile.read(chunk_len))
                        # Consume trailing CRLF after chunk data
                        self.rfile.readline()
                    return b"".join(chunks)
                raw_len = self.headers.get("Content-Length")
                if not raw_len:
                    return b""
                n = int(raw_len.strip())
                return self.rfile.read(n) if n > 0 else b""

            def _handle_any(self) -> None:
                try:
                    method = self.command.upper()
                    raw_path = self.path or "/"
                    if not raw_path.startswith("/"):
                        # Absolute-form request target (e.g. http://127.0.0.1:port/foo)
                        sp = urlsplit(raw_path)
                        raw_path = (sp.path or "/") + (f"?{sp.query}" if sp.query else "")
                    body_bytes = self._read_body()
                    body_text = body_bytes.decode("utf-8", errors="replace")
                    raw_headers: dict[str, str] = {}
                    for k, v in self.headers.items():
                        raw_headers[k.lower()] = v.strip()
                    status, resp_headers, resp_body = proxy._dispatch(
                        method=method,
                        raw_path=raw_path,
                        raw_headers=raw_headers,
                        body_text=body_text,
                    )
                    body_out = resp_body.encode("utf-8")
                    self.send_response(status)
                    has_ct = any(k.lower() == "content-type" for k in resp_headers)
                    for hk, hv in sorted(resp_headers.items()):
                        if hk.lower() in ("content-length", "connection", "transfer-encoding"):
                            continue
                        self.send_header(hk, hv)
                    if not has_ct:
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body_out)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if method != "HEAD" and body_out:
                        self.wfile.write(body_out)
                    self.wfile.flush()
                    self.close_connection = True
                except Exception as exc:
                    proxy.error = exc
                    try:
                        err_bytes = _json_compact({"error": str(exc)}).encode("utf-8")
                        self.send_response(500)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err_bytes)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(err_bytes)
                        self.close_connection = True
                    except Exception:
                        pass

            do_GET = _handle_any
            do_POST = _handle_any
            do_PUT = _handle_any
            do_PATCH = _handle_any
            do_DELETE = _handle_any
            do_HEAD = _handle_any
            do_OPTIONS = _handle_any

        class _Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _Server(("127.0.0.1", 0), _Handler)
        self.port: int = int(self._server.server_address[1])
        self.base_url: str = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._thread.start()

    def normalize_text(self, text: str) -> str:
        if not text:
            return text
        out = text.replace(f"http://127.0.0.1:{self.port}", self._canonical_origin)
        out = out.replace(f"http://localhost:{self.port}", self._canonical_origin)
        out = out.replace(f"127.0.0.1:{self.port}", self._canonical_host)
        out = out.replace(f"localhost:{self.port}", self._canonical_host)
        return out

    def _emit_turn_split(self) -> None:
        if self._trace_file is not None:
            with self._trace_file.open("a", encoding="utf-8") as fh:
                fh.write('{"ev":"turn_split"}\n')
                fh.flush()

    def _match_route(
        self,
        method: str,
        raw_path: str,
        raw_headers: dict[str, str],
        body_text: str,
    ) -> tuple[int, dict[str, str], str]:
        sp = urlsplit(raw_path)
        req_path = sp.path or "/"
        req_query = dict(parse_qsl(sp.query, keep_blank_values=True))

        for idx, route in enumerate(self._routes):
            r_method = str(route.get("method", "*")).upper()
            if r_method != "*" and r_method != method:
                continue
            r_path = route.get("path")
            if isinstance(r_path, str):
                if r_path.endswith("*"):
                    if not (req_path.startswith(r_path[:-1]) or raw_path.startswith(r_path[:-1])):
                        continue
                elif r_path != req_path and r_path != raw_path:
                    continue
            r_query = route.get("query")
            if isinstance(r_query, dict):
                if any(req_query.get(str(qk)) != str(qv) for qk, qv in r_query.items()):
                    continue
            r_headers = route.get("headers")
            if isinstance(r_headers, dict):
                if any(raw_headers.get(str(hk).lower()) != str(hv) for hk, hv in r_headers.items()):
                    continue
            r_body_contains = route.get("bodyContains")
            if isinstance(r_body_contains, str) and r_body_contains not in body_text:
                continue

            hit = self._route_hits.get(idx, 0)
            self._route_hits[idx] = hit + 1
            seq = route.get("responses")
            if isinstance(seq, list) and seq:
                resp_spec = seq[min(hit, len(seq) - 1)]
            else:
                resp_spec = route
            status = int(resp_spec.get("status", 200))
            raw_rh = resp_spec.get("headers") if isinstance(resp_spec.get("headers"), dict) else resp_spec.get("responseHeaders")
            resp_headers = {str(k): str(v) for k, v in (raw_rh or {}).items()}
            raw_body = resp_spec.get("body", "")
            if isinstance(raw_body, (dict, list)):
                resp_body = _json_compact(raw_body)
            else:
                resp_body = str(raw_body)
            return status, resp_headers, resp_body

        return 404, {"Content-Type": "application/json"}, _json_compact({
            "error": "unmatched-route",
            "method": method,
            "path": raw_path,
        })

    def _dispatch(
        self,
        *,
        method: str,
        raw_path: str,
        raw_headers: dict[str, str],
        body_text: str,
    ) -> tuple[int, dict[str, str], str]:
        with self._lock:
            ts = time.time()
            self._emit_turn_split()
            norm_path = self.normalize_text(raw_path)
            norm_body = self.normalize_text(body_text)
            recorded_headers: dict[str, str] = {}
            for hk in sorted(raw_headers.keys()):
                if hk in _EPHEMERAL_HTTP_HEADERS:
                    continue
                hv = self.normalize_text(raw_headers[hk])
                if hk == "accept" and hv in _DEFAULT_ACCEPT_VALUES:
                    continue
                recorded_headers[hk] = hv

            status, resp_headers, resp_body = self._match_route(
                method,
                norm_path,
                {k: self.normalize_text(v) for k, v in raw_headers.items()},
                norm_body,
            )
            canonical_url = f"{self._canonical_origin}{norm_path}"
            req_arg: dict[str, Any] = {"method": method, "url": canonical_url}
            if recorded_headers:
                req_arg["headers"] = recorded_headers
            if norm_body:
                req_arg["body"] = norm_body

            resp_obj: dict[str, Any] = {"status": int(status), "body": resp_body}
            if resp_headers:
                resp_obj["headers"] = {k.lower(): v for k, v in sorted(resp_headers.items())}

            arg_list = [req_arg]
            self.recorded_calls.append({
                "operation": "http.request",
                "arguments": arg_list,
                "argumentGraph": describe_graph(arg_list),
                "status": "fulfilled",
                "result": resp_obj,
                "_ts": ts,
            })
            return status, resp_headers, resp_body

    def close(self) -> None:
        try:
            self._server.shutdown()
        finally:
            self._server.server_close()
            self._thread.join(timeout=2.0)


def _normalize_nested_strings(value: Any, fn: Any) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_normalize_nested_strings(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: _normalize_nested_strings(v, fn) for k, v in value.items()}
    return value


_STRACE_TRACE_EXPR = (
    "open,openat,openat2,creat,write,pwrite64,close,dup,dup2,dup3,fcntl,"
    "unlinkat,unlink,renameat,renameat2,rename,stat,lstat,newfstatat,statx,"
    "mkdirat,mkdir,getdents64,execve,chdir,fchdir,clone,clone3,fork,vfork"
)
_STRACE_LINE_RE = re.compile(r"^(?:\[pid\s+(\d+)\]|(\d+))\s+(\d+\.\d+)\s+(.*)$")
_STRACE_UNFINISHED_RE = re.compile(r"^([a-zA-Z0-9_]+)\((.*)\s+<unfinished\s+\.\.\.>$")
_STRACE_RESUMED_RE = re.compile(r"^<\.\.\.\s+([a-zA-Z0-9_]+)\s+resumed>(.*)$")
_STRACE_COMPLETE_RE = re.compile(r"^([a-zA-Z0-9_]+)\((.*)\)\s+=\s+([^\s]+)(?:\s+([A-Z][A-Z0-9_]+))?(?:\s+.*)?$")
_STRACE_HARNESS_BASENAME_RE = re.compile(r"^(?:trace_\d+\.(?:jsonl|tsv)|args_\d+\.json|res(?:ult)?_\d+\.json|__tinker_.*)$")
_STRACE_WRITE_FLAGS = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")
_STRACE_READ_OPS = frozenset({"env.get", "fs.readText", "fs.readdir", "fs.exists", "fs.stat"})


def _unescape_strace_bytes(raw: str) -> bytes:
    """Decode a double-quoted C-escaped strace string literal into exact raw bytes."""
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch != "\\" or i + 1 >= n:
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        nxt = raw[i + 1]
        if nxt == "n":
            out.append(0x0A)
            i += 2
        elif nxt == "r":
            out.append(0x0D)
            i += 2
        elif nxt == "t":
            out.append(0x09)
            i += 2
        elif nxt == "\\":
            out.append(0x5C)
            i += 2
        elif nxt == '"':
            out.append(0x22)
            i += 2
        elif nxt == "x" and i + 3 < n:
            try:
                out.append(int(raw[i + 2 : i + 4], 16))
                i += 4
                continue
            except ValueError:
                out.extend(nxt.encode("utf-8"))
                i += 2
        elif nxt in "01234567":
            j = i + 1
            while j < min(n, i + 4) and raw[j] in "01234567":
                j += 1
            try:
                out.append(int(raw[i + 1 : j], 8) & 0xFF)
                i = j
                continue
            except ValueError:
                out.extend(nxt.encode("utf-8"))
                i += 2
        else:
            out.extend(nxt.encode("utf-8"))
            i += 2
    return bytes(out)


def _decode_snapshot_bytes(raw: bytes) -> str:
    """Losslessly encode sandbox file bytes: UTF-8 string when valid, else `base64:<b64>`."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return f"base64:{base64.b64encode(raw).decode('ascii')}"


def _extract_strace_bytes(arg: str) -> tuple[bytes | None, bool]:
    """Parse a strace string buffer arg, returning `(bytes_or_none, was_truncated)`."""
    s = arg.strip()
    if not s.startswith('"'):
        return None, False
    truncated = s.endswith("...")
    if truncated:
        s = s[:-3].rstrip()
    if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
        return _unescape_strace_bytes(s[1:-1]), truncated
    return None, truncated


def _unescape_strace_string(raw: str) -> str:
    """Decode a double-quoted C-escaped strace string literal (without outer quotes)."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch != "\\" or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        nxt = raw[i + 1]
        if nxt == "n":
            out.append("\n")
            i += 2
        elif nxt == "r":
            out.append("\r")
            i += 2
        elif nxt == "t":
            out.append("\t")
            i += 2
        elif nxt == "\\":
            out.append("\\")
            i += 2
        elif nxt == '"':
            out.append('"')
            i += 2
        elif nxt == "x" and i + 3 < n:
            try:
                out.append(chr(int(raw[i + 2 : i + 4], 16)))
                i += 4
                continue
            except ValueError:
                out.append(nxt)
                i += 2
        elif nxt in "01234567":
            j = i + 1
            while j < min(n, i + 4) and raw[j] in "01234567":
                j += 1
            try:
                out.append(chr(int(raw[i + 1 : j], 8)))
                i = j
                continue
            except ValueError:
                out.append(nxt)
                i += 2
        else:
            out.append(nxt)
            i += 2
    return "".join(out)


def _split_strace_args(arg_str: str) -> list[str]:
    """Split top-level comma-separated strace syscall arguments respecting quotes/brackets."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote = False
    escaped = False
    for ch in arg_str:
        if in_quote:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_strace_quoted(arg: str) -> str | None:
    s = arg.strip()
    if not s.startswith('"'):
        return None
    # Handle optional trailing `...` on truncated strings
    if s.endswith('"...'):
        s = s[:-3]
    if len(s) >= 2 and s.endswith('"'):
        return _unescape_strace_string(s[1:-1])
    return None


def _parse_strace_log(
    log_path: Path,
    *,
    sandbox_dir: Path,
    ignore_rel_paths: set[str],
    allow_root_readdir: bool = False,
    capture_failed_stats: bool = False,
) -> tuple[list[tuple[float, str, str, dict[str, Any] | None]], list[dict[str, Any]]]:
    """Parse a `strace -f -qq -ttt -T` log into chronological sandbox FS events & child execs.

    Returns ``(fs_events, child_execs)`` where each FS event is
    ``(ts, kind, sandbox_rel_path, meta)``. Write metadata carries captured raw bytes
    and append/truncation flags. Rejected operations carry the native errno.
    """
    if not log_path.is_file():
        return [], []

    sandbox_root = os.path.realpath(str(sandbox_dir))
    sandbox_prefix = sandbox_root.rstrip("/") + "/"
    pid_cwd: dict[int, str] = {}
    pid_fd_group: dict[int, int] = {}
    pid_fs_group: dict[int, int] = {}
    pid_dir_fds: dict[tuple[int, int], str] = {}
    emitted_dir_fds: set[tuple[int, int]] = set()
    # Map (fd_owner, fd) -> shared open-file-description write capture state
    pid_write_fds: dict[tuple[int, int], dict[str, Any]] = {}
    pending: dict[tuple[int, str], tuple[float, str]] = {}

    fs_events: list[tuple[float, str, str, dict[str, Any] | None]] = []
    child_execs: list[dict[str, Any]] = []
    seen_root_exec = False

    def _fd_owner(pid: int) -> int:
        return pid_fd_group.get(pid, pid)

    def _fs_owner(pid: int) -> int:
        return pid_fs_group.get(pid, pid)

    def _parse_fd(tok: str) -> int | None:
        fd_str = tok.split("<", 1)[0].strip()
        return int(fd_str) if fd_str.isdigit() else None

    def _flush_write_rec(rec: dict[str, Any], flush_ts: float) -> None:
        if rec.get("flushed"):
            return
        # Only flush once all dup'd references to this open-file description are closed or at read/exit
        rec["flushed"] = True
        if (rec["dirty"] or rec["trunc"]) and not rec["truncated"] and not rec["pwrite"]:
            meta = {
                "data": bytes(rec["chunks"]),
                "append": bool(rec["append"]),
                "trunc": bool(rec["trunc"]),
            }
            fs_events.append((flush_ts, "write", rec["rel"], meta))
            if rec["append"]:
                # An append checkpoint emits a delta. The next one must start at zero.
                rec["chunks"].clear()
                rec["trunc"] = False
        elif rec["dirty"] or rec["trunc"] or rec["creat"]:
            fs_events.append((flush_ts, "write", rec["rel"], None))
        elif rec["rdwr"]:
            fs_events.append((flush_ts, "read", rec["rel"], None))

    def _release_fd(pid: int, fd: int, ts: float) -> None:
        owner = _fd_owner(pid)
        pid_dir_fds.pop((owner, fd), None)
        emitted_dir_fds.discard((owner, fd))
        rec = pid_write_fds.pop((owner, fd), None)
        if rec is not None:
            rec["refs"] = max(0, int(rec["refs"]) - 1)
            if rec["refs"] == 0:
                _flush_write_rec(rec, ts)

    def _flush_active_writes_for_path(rel: str, ts: float) -> None:
        """If any open fd has buffered writes to `rel`, flush a checkpoint before an intervening read."""
        seen_ids: set[int] = set()
        for rec in list(pid_write_fds.values()):
            if rec["rel"] != rel or id(rec) in seen_ids:
                continue
            seen_ids.add(id(rec))
            if (rec["dirty"] or rec["trunc"]) and not rec["truncated"] and not rec["pwrite"]:
                _flush_write_rec(rec, ts)

    def _resolve_abs(pid: int, dirfd_token: str | None, raw_path: str) -> str | None:
        if not raw_path or "\x00" in raw_path:
            return None
        if raw_path.startswith("/"):
            return os.path.normpath(raw_path)
        base = pid_cwd.get(_fs_owner(pid), sandbox_root)
        if dirfd_token and dirfd_token != "AT_FDCWD":
            # strace may render dirfd as `3</path/to/dir>` or `3`
            fd_num = _parse_fd(dirfd_token)
            if fd_num is not None:
                mapped = pid_dir_fds.get((_fd_owner(pid), fd_num))
                if mapped:
                    base = mapped
                elif "<" in dirfd_token and dirfd_token.endswith(">"):
                    base = dirfd_token.split("<", 1)[1][:-1]
        return os.path.normpath(os.path.join(base, raw_path))

    def _to_sandbox_rel(abs_path: str | None, *, allow_root: bool = False) -> str | None:
        if not abs_path:
            return None
        if abs_path == sandbox_root:
            return "." if allow_root else None
        if not abs_path.startswith(sandbox_prefix):
            return None
        rel = abs_path[len(sandbox_prefix) :]
        if not rel or rel == ".":
            return "." if allow_root else None
        if rel in ignore_rel_paths:
            return None
        base_name = rel.rsplit("/", 1)[-1]
        if _STRACE_HARNESS_BASENAME_RE.match(base_name):
            return None
        return rel

    def _process_syscall(
        pid: int, ts: float, name: str, arg_str: str, ret_token: str, errno: str | None,
    ) -> None:
        nonlocal seen_root_exec
        try:
            ret_val = int(ret_token, 0)
        except ValueError:
            return

        args = _split_strace_args(arg_str)
        if ret_val < 0:
            if errno is None:
                return
            if name == "statx" or (capture_failed_stats and name in ("stat", "lstat", "newfstatat")):
                path_index = int(name in ("newfstatat", "statx"))
                raw_path = _extract_strace_quoted(args[path_index]) if len(args) > path_index else None
                dirfd = args[0] if path_index else "AT_FDCWD"
                rel = _to_sandbox_rel(_resolve_abs(pid, dirfd, raw_path or ""))
                if rel is not None:
                    fs_events.append((ts, "stat", rel, {"errno": errno}))
                return
            if name not in ("open", "openat", "openat2", "creat", "unlink", "unlinkat"):
                return
        owner = _fd_owner(pid)
        fs_owner = _fs_owner(pid)
        if name in ("clone", "clone3", "fork", "vfork") and ret_val > 0:
            child_pid = ret_val
            if name in ("clone", "clone3") and "CLONE_FS" in arg_str:
                pid_fs_group[child_pid] = fs_owner
            else:
                pid_fs_group[child_pid] = child_pid
                if fs_owner in pid_cwd:
                    pid_cwd[child_pid] = pid_cwd[fs_owner]
            if name in ("clone", "clone3") and "CLONE_FILES" in arg_str:
                pid_fd_group[child_pid] = owner
            else:
                pid_fd_group[child_pid] = child_pid
                for (p, fd), dir_p in list(pid_dir_fds.items()):
                    if p == owner:
                        pid_dir_fds[(child_pid, fd)] = dir_p
                for (p, fd), rec in list(pid_write_fds.items()):
                    if p == owner:
                        pid_write_fds[(child_pid, fd)] = rec
                        rec["refs"] = int(rec["refs"]) + 1
            return
        if name == "close" and len(args) >= 1:
            fd = _parse_fd(args[0])
            if fd is not None:
                _release_fd(pid, fd, ts)
            return
        if name in ("dup", "dup2", "dup3") and len(args) >= 1:
            old_fd = _parse_fd(args[0])
            new_fd = ret_val
            if old_fd is None:
                return
            if old_fd == new_fd:
                return
            _release_fd(pid, new_fd, ts)
            if (owner, old_fd) in pid_dir_fds:
                pid_dir_fds[(owner, new_fd)] = pid_dir_fds[(owner, old_fd)]
            if (owner, old_fd) in pid_write_fds:
                rec = pid_write_fds[(owner, old_fd)]
                pid_write_fds[(owner, new_fd)] = rec
                rec["refs"] = int(rec["refs"]) + 1
            return
        if name == "fcntl" and len(args) >= 2 and ("F_DUPFD" in args[1]):
            old_fd = _parse_fd(args[0])
            new_fd = ret_val
            if old_fd is not None and (owner, old_fd) in pid_write_fds:
                _release_fd(pid, new_fd, ts)
                rec = pid_write_fds[(owner, old_fd)]
                pid_write_fds[(owner, new_fd)] = rec
                rec["refs"] = int(rec["refs"]) + 1
            return
        if name in ("write", "pwrite64") and len(args) >= 2 and ret_val > 0:
            fd = _parse_fd(args[0])
            if fd is None:
                return
            rec = pid_write_fds.get((owner, fd))
            if rec is None:
                return
            rec["dirty"] = True
            rec["flushed"] = False
            if name == "pwrite64":
                rec["pwrite"] = True
                return
            buf_bytes, was_trunc = _extract_strace_bytes(args[1])
            if buf_bytes is None or was_trunc or len(buf_bytes) < ret_val:
                rec["truncated"] = True
            else:
                rec["chunks"].extend(buf_bytes[:ret_val])
            return
        if name == "chdir" and len(args) >= 1:
            p = _extract_strace_quoted(args[0])
            resolved = _resolve_abs(pid, "AT_FDCWD", p or "")
            if resolved:
                pid_cwd[fs_owner] = resolved
            return
        if name == "fchdir" and len(args) >= 1:
            fd_num = _parse_fd(args[0])
            if fd_num is not None and (owner, fd_num) in pid_dir_fds:
                pid_cwd[fs_owner] = pid_dir_fds[(owner, fd_num)]
            return
        if name == "execve":
            if not seen_root_exec:
                seen_root_exec = True
                return
            exe = _extract_strace_quoted(args[0]) if args else None
            if exe:
                child_execs.append({"ts": ts, "pid": pid, "exe": exe})
            return
        if name in ("open", "openat", "openat2", "creat"):
            if name == "creat":
                if len(args) < 1:
                    return
                dirfd = "AT_FDCWD"
                raw_path = _extract_strace_quoted(args[0])
                flags_str = "O_WRONLY|O_CREAT|O_TRUNC"
            elif name == "open":
                if len(args) < 2:
                    return
                dirfd = "AT_FDCWD"
                raw_path = _extract_strace_quoted(args[0])
                flags_str = args[1]
            elif name == "openat2":
                if len(args) < 3:
                    return
                dirfd = args[0]
                raw_path = _extract_strace_quoted(args[1])
                flags_str = args[2]
            else:
                if len(args) < 3:
                    return
                dirfd = args[0]
                raw_path = _extract_strace_quoted(args[1])
                flags_str = args[2]
            if not raw_path:
                return
            abs_p = _resolve_abs(pid, dirfd, raw_path)
            if ret_val < 0:
                kind = "readdir" if "O_DIRECTORY" in flags_str else "read"
                if "O_PATH" in flags_str or any(flag in flags_str for flag in _STRACE_WRITE_FLAGS):
                    kind = "open"
                rel = _to_sandbox_rel(abs_p, allow_root=kind == "readdir" and allow_root_readdir)
                if rel is not None:
                    meta = {"errno": errno}
                    if kind == "open":
                        meta["flags"] = flags_str
                    fs_events.append((ts, kind, rel, meta))
                return
            _release_fd(pid, ret_val, ts)
            if "O_DIRECTORY" in flags_str or "O_PATH" in flags_str:
                if abs_p:
                    pid_dir_fds[(owner, ret_val)] = abs_p
                    emitted_dir_fds.discard((owner, ret_val))
                return
            rel = _to_sandbox_rel(abs_p, allow_root=False)
            if rel is None:
                return
            is_write = any(fl in flags_str for fl in _STRACE_WRITE_FLAGS)
            if is_write:
                pid_write_fds[(owner, ret_val)] = {
                    "rel": rel,
                    "chunks": bytearray(),
                    "append": "O_APPEND" in flags_str,
                    "trunc": "O_TRUNC" in flags_str,
                    "creat": "O_CREAT" in flags_str,
                    "rdwr": "O_RDWR" in flags_str,
                    "dirty": False,
                    "truncated": False,
                    "pwrite": False,
                    "flushed": False,
                    "refs": 1,
                    "open_ts": ts,
                }
            else:
                _flush_active_writes_for_path(rel, ts)
                fs_events.append((ts, "read", rel, None))
            return
        if name == "getdents64" and ret_val > 0 and len(args) >= 1:
            fd_num = _parse_fd(args[0])
            if fd_num is None:
                return
            key = (owner, fd_num)
            if key in emitted_dir_fds:
                return
            abs_dir = pid_dir_fds.get(key)
            rel_dir = _to_sandbox_rel(abs_dir, allow_root=allow_root_readdir)
            if rel_dir is not None:
                emitted_dir_fds.add(key)
                fs_events.append((ts, "readdir", rel_dir, None))
            return
        if name == "unlink" and len(args) >= 1:
            raw_path = _extract_strace_quoted(args[0])
            rel = _to_sandbox_rel(_resolve_abs(pid, "AT_FDCWD", raw_path or ""), allow_root=False)
            if rel is not None:
                fs_events.append((ts, "unlink", rel, {"errno": errno} if ret_val < 0 else None))
            return
        if name == "unlinkat" and len(args) >= 3:
            if "AT_REMOVEDIR" in args[2]:
                return
            raw_path = _extract_strace_quoted(args[1])
            rel = _to_sandbox_rel(_resolve_abs(pid, args[0], raw_path or ""), allow_root=False)
            if rel is not None:
                fs_events.append((ts, "unlink", rel, {"errno": errno} if ret_val < 0 else None))
            return
        if name == "rename" and len(args) >= 2:
            old_p = _extract_strace_quoted(args[0])
            new_p = _extract_strace_quoted(args[1])
            old_rel = _to_sandbox_rel(_resolve_abs(pid, "AT_FDCWD", old_p or ""), allow_root=False)
            new_rel = _to_sandbox_rel(_resolve_abs(pid, "AT_FDCWD", new_p or ""), allow_root=False)
            if new_rel is not None:
                fs_events.append((ts, "write", new_rel, {"renamed_from": old_rel}))
            if old_rel is not None and old_rel != new_rel:
                fs_events.append((ts, "unlink", old_rel, {"renamed_to": new_rel}))
            return
        if name in ("renameat", "renameat2") and len(args) >= 4:
            old_p = _extract_strace_quoted(args[1])
            new_p = _extract_strace_quoted(args[3])
            old_rel = _to_sandbox_rel(_resolve_abs(pid, args[0], old_p or ""), allow_root=False)
            new_rel = _to_sandbox_rel(_resolve_abs(pid, args[2], new_p or ""), allow_root=False)
            if new_rel is not None:
                fs_events.append((ts, "write", new_rel, {"renamed_from": old_rel}))
            if old_rel is not None and old_rel != new_rel:
                fs_events.append((ts, "unlink", old_rel, {"renamed_to": new_rel}))
            return

    last_ts = 0.0
    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            m = _STRACE_LINE_RE.match(line)
            if not m:
                continue
            pid = int(m.group(1) or m.group(2))
            ts = float(m.group(3))
            last_ts = max(last_ts, ts)
            body = m.group(4).strip()
            if not body or body.startswith(("---", "+++")):
                continue
            mu = _STRACE_UNFINISHED_RE.match(body)
            if mu:
                pending[(pid, mu.group(1))] = (ts, mu.group(2))
                continue
            mr = _STRACE_RESUMED_RE.match(body)
            if mr:
                sc_name = mr.group(1)
                prev = pending.pop((pid, sc_name), None)
                if prev is None:
                    continue
                orig_ts, prefix = prev
                reconstructed = f"{sc_name}({prefix}{mr.group(2)}"
                mc = _STRACE_COMPLETE_RE.match(reconstructed)
                if mc:
                    _process_syscall(pid, orig_ts, mc.group(1), mc.group(2), mc.group(3), mc.group(4))
                continue
            mc = _STRACE_COMPLETE_RE.match(body)
            if mc:
                _process_syscall(pid, ts, mc.group(1), mc.group(2), mc.group(3), mc.group(4))

    # Flush any write fds that remained open until process exit
    flushed_ids: set[int] = set()
    for rec in list(pid_write_fds.values()):
        if id(rec) not in flushed_ids:
            flushed_ids.add(id(rec))
            _flush_write_rec(rec, last_ts or rec["open_ts"])

    return fs_events, child_execs


def _partition_trace_with_chronological_calls(
    raw_trace: str,
    recorded_calls: list[dict[str, Any]],
) -> str:
    """Align raw instrumented trace segments (split at HTTP proxy boundaries) to exact
    chronological `recorded_calls` so `parse_trace_turns` has 1-to-1 causal alignment
    with zero post-read trace leakage."""
    if not recorded_calls:
        return raw_trace
    # Split raw_trace into segments delimited by proxy-emitted turn_split markers
    raw_segs: list[list[str]] = [[]]
    for line in raw_trace.splitlines():
        s = line.strip()
        if not s:
            continue
        if s == '{"ev":"turn_split"}':
            raw_segs.append([])
        else:
            raw_segs[-1].append(line)

    # Partition recorded_calls into gaps separated by http.request calls
    gaps: list[list[dict[str, Any]]] = [[]]
    http_count = 0
    for c in recorded_calls:
        if canonicalize_operation_name(c["operation"]) == "http.request":
            http_count += 1
            gaps.append([])
        else:
            gaps[-1].append(c)

    # Align segment count to http_count + 1
    while len(raw_segs) < http_count + 1:
        raw_segs.append([])
    if len(raw_segs) > http_count + 1:
        # Merge any overflow segments into the last segment cleanly
        merged_tail: list[str] = []
        for extra_seg in raw_segs[http_count:]:
            merged_tail.extend(extra_seg)
        raw_segs = [*raw_segs[:http_count], merged_tail]

    out_lines: list[str] = []
    for k in range(http_count + 1):
        gap = gaps[k]
        seg = raw_segs[k]
        last_read_idx = -1
        for idx, c in enumerate(gap):
            if canonicalize_operation_name(c["operation"]) in _STRACE_READ_OPS:
                last_read_idx = idx
        pre_splits = last_read_idx + 1
        post_splits = len(gap) - pre_splits
        for _ in range(pre_splits):
            out_lines.append('{"ev":"turn_split"}')
        out_lines.extend(seg)
        for _ in range(post_splits):
            out_lines.append('{"ev":"turn_split"}')
        if k < http_count:
            out_lines.append('{"ev":"turn_split"}')

    return ("\n".join(out_lines) + "\n") if out_lines else ""


class _RealIoRunContext:
    """Context manager for real stdlib FS (via chronological `strace -f`) + OS env + loopback HTTP capture."""

    def __init__(
        self,
        prepared: dict[str, Any],
        *,
        root_dir: Path,
        run_idx: int,
        extra_env: dict[str, str],
        trace_file: Path | None,
        instrument: bool,
        ignore_rel_paths: set[str] | None = None,
    ) -> None:
        self._prepared = prepared
        self._world_mode: str = prepared["worldMode"]
        self._instrument = instrument
        self._ignore_rel_paths: set[str] = set(ignore_rel_paths or ())
        self.sandbox_dir = root_dir / f"work_{run_idx}"
        self.tmp_dir = root_dir / f"tmp_{run_idx}"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.strace_bin: str | None = (
            None if os.environ.get("TINKER_DISABLE_STRACE") == "1" else shutil.which("strace")
        )
        self.strace_log: Path = root_dir / f"strace_{run_idx}.log"
        if self.strace_log.exists():
            self.strace_log.unlink()
        self.strace_used: bool = False
        self.child_execs: list[dict[str, Any]] = []

        init_world = prepared.get("initialWorld") or {}
        self._init_env: dict[str, str] = {str(k): str(v) for k, v in (init_world.get("env") or {}).items()}
        self._init_fs: dict[str, str] = {
            _safe_sandbox_rel_path(str(k)): str(v) for k, v in (init_world.get("fs") or {}).items()
        }
        for rel, content in self._init_fs.items():
            fp = self.sandbox_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        http_fixtures = prepared.get("httpFixtures")
        self._canonical_origin: str = prepared.get("httpCanonicalOrigin") or "http://api.local"
        self._http_base_env: list[str] = list(prepared.get("httpBaseUrlEnv") or ["API_BASE_URL"])
        self.proxy: _RecordingHttpProxy | None = None
        if http_fixtures:
            self.proxy = _RecordingHttpProxy(
                http_fixtures,
                canonical_origin=self._canonical_origin,
                trace_file=trace_file,
            )

        base_path = os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin"
        self.run_env: dict[str, str] = {
            "PATH": base_path,
            "LC_ALL": "C",
            "LANG": "C",
            "TZ": "UTC",
            "HOME": str(self.sandbox_dir),
            "TMPDIR": str(self.tmp_dir),
        }
        for ek, ev in self._init_env.items():
            if self.proxy is not None and self._canonical_origin in ev:
                self.run_env[ek] = ev.replace(self._canonical_origin, self.proxy.base_url)
            else:
                self.run_env[ek] = ev
        if self.proxy is not None:
            for env_name in self._http_base_env:
                if env_name not in self._init_env:
                    self.run_env[env_name] = self.proxy.base_url
                else:
                    self.run_env[env_name] = self._init_env[env_name].replace(
                        self._canonical_origin, self.proxy.base_url
                    )
        self.run_env.update(extra_env)

    def add_ignore_paths(self, paths: set[str] | list[str]) -> None:
        self._ignore_rel_paths.update(paths)

    def wrap_cmd(self, cmd: list[str]) -> list[str]:
        """Wrap native command with `strace -f` when available and stateful world capture is active."""
        if self.strace_bin and self._world_mode == "stateful":
            self.strace_used = True
            return [
                self.strace_bin,
                "-f",
                "-qq",
                "-ttt",
                "-T",
                "-s",
                "4096",
                "-e",
                f"trace={_STRACE_TRACE_EXPR}",
                "-o",
                str(self.strace_log),
                "--",
                *cmd,
            ]
        return list(cmd)

    def __enter__(self) -> "_RealIoRunContext":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proxy is not None:
            self.proxy.close()

    def normalize_text(self, text: str) -> str:
        return self.proxy.normalize_text(text) if self.proxy is not None else text

    def normalize_value(self, value: Any) -> Any:
        if self.proxy is None:
            return value
        return _normalize_nested_strings(value, self.proxy.normalize_text)

    def _referenced_env_keys(self) -> list[str]:
        if not self._init_env:
            return []
        corpus_parts: list[str] = []
        if is_multifile_task(self._prepared):
            corpus_parts.extend(str(v) for v in (self._prepared.get("files") or {}).values())
        else:
            corpus_parts.append(str(self._prepared.get("source") or ""))
        if self._prepared.get("argv"):
            corpus_parts.extend(str(a) for a in self._prepared["argv"])
        if self._prepared.get("stdin"):
            corpus_parts.append(str(self._prepared["stdin"]))
        corpus = "\n".join(corpus_parts)
        referenced = [ek for ek in sorted(self._init_env.keys()) if ek in corpus]
        return referenced if referenced else sorted(self._init_env.keys())

    def finalize(
        self,
        *,
        outcome: dict[str, Any],
        raw_trace: str,
        extra_recorded_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.proxy is not None and self.proxy.error is not None:
            raise RuntimeError(f"Recording HTTP proxy error: {self.proxy.error}") from self.proxy.error

        final_fs_raw = _snapshot_sandbox_fs(self.sandbox_dir, self._ignore_rel_paths)
        final_fs = {k: self.normalize_text(v) for k, v in final_fs_raw.items()}

        effects: list[dict[str, Any]] = []
        recorded_calls: list[dict[str, Any]] = []
        call_seq = 0

        def _append_call(op: str, c_args: list[Any], c_status: str, c_val: Any) -> None:
            nonlocal call_seq
            cid = call_seq
            call_seq += 1
            ag = describe_graph(c_args)
            effects.append({"kind": "dispatch", "call": cid, "operation": op, "arguments": ag})
            effects.append({
                "kind": "settlement",
                "call": cid,
                "operation": op,
                "status": c_status,
                "result": describe_graph([c_val], allow_exceptions=True),
            })
            recorded_calls.append({
                "operation": op,
                "arguments": copy.deepcopy(c_args),
                "argumentGraph": ag,
                "status": c_status,
                "result": copy.deepcopy(c_val),
            })

        final_world: dict[str, Any] | None = None
        if self._world_mode == "stateful" and self.strace_used and self.strace_log.is_file():
            declared = self._prepared.get("declaredTools") or []
            allow_root_readdir = isinstance(declared, list) and "fs.readdir" in declared
            strace_fs_events, child_execs = _parse_strace_log(
                self.strace_log,
                sandbox_dir=self.sandbox_dir,
                ignore_rel_paths=self._ignore_rel_paths,
                allow_root_readdir=allow_root_readdir,
                capture_failed_stats="fs.stat" in declared,
            )
            self.child_execs = child_execs

            # Build strictly chronological timeline merging env.get + strace FS + HTTP proxy calls
            timeline: list[tuple[float, int, str, Any]] = []
            seq = 0
            for ek in self._referenced_env_keys():
                timeline.append((-1.0, seq, "env", ek))
                seq += 1
            for ts, kind, rel, meta in strace_fs_events:
                timeline.append((ts, seq, f"fs_{kind}", (rel, meta)))
                seq += 1
            if self.proxy is not None:
                for hc in self.proxy.recorded_calls:
                    timeline.append((float(hc.get("_ts", 0.0)), seq, "http", hc))
                    seq += 1
            if extra_recorded_calls:
                for ec in extra_recorded_calls:
                    timeline.append((float(ec.get("_ts", float("inf"))), seq, "extra", ec))
                    seq += 1

            timeline.sort(key=lambda item: (item[0], item[1]))

            # Simulate StatefulVirtualWorld in exact chronological order for 100% soundness
            sim_world = StatefulVirtualWorld({"fs": dict(self._init_fs), "env": dict(self._init_env)})
            sim_fs: dict[str, str] = dict(self._init_fs)
            write_version: dict[str, int] = {}
            last_read_version: dict[str, int] = {}
            emitted_readdirs: set[tuple[str, int]] = set()
            fs_epoch = 0

            raw_files = {rel: text.encode("utf-8") for rel, text in self._init_fs.items()}
            rejected_ops = {
                "fs_read": "fs.readText", "fs_readdir": "fs.readdir", "fs_unlink": "fs.unlink", "fs_stat": "fs.stat",
            }

            for _ts, _seq, ev_kind, payload in timeline:
                if ev_kind in rejected_ops and payload[1] and "errno" in payload[1]:
                    rel, meta = payload
                    op = rejected_ops[ev_kind]
                    errno = meta["errno"]
                    error = {"name": "OSError", "code": errno, "message": f"{errno}: '{rel}'"}
                    if errno == "ENOENT" and (op != "fs.unlink" or rel not in sim_fs):
                        status, simulated = sim_world.execute(op, [rel])
                        if status == "rejected":
                            error = simulated
                    _append_call(op, [rel], "rejected", error)
                    continue
                if ev_kind == "env":
                    ek = str(payload)
                    _append_call("env.get", [ek], "fulfilled", self._init_env[ek])
                elif ev_kind == "http":
                    hc = payload
                    _append_call(hc["operation"], hc["arguments"], hc["status"], hc["result"])
                elif ev_kind == "extra":
                    ec = payload
                    _append_call(ec["operation"], ec["arguments"], ec["status"], ec["result"])
                elif ev_kind == "fs_read":
                    rel = str(payload[0])
                    if rel in sim_fs and last_read_version.get(rel) != write_version.get(rel, 0):
                        _append_call("fs.readText", [rel], "fulfilled", sim_fs[rel])
                        last_read_version[rel] = write_version.get(rel, 0)
                elif ev_kind == "fs_readdir":
                    dir_rel = str(payload[0])
                    if (dir_rel, fs_epoch) not in emitted_readdirs:
                        st, val = sim_world.execute("fs.readdir", [dir_rel])
                        if st == "fulfilled":
                            _append_call("fs.readdir", [dir_rel], "fulfilled", val)
                            emitted_readdirs.add((dir_rel, fs_epoch))
                elif ev_kind == "fs_write":
                    rel, w_meta = str(payload[0]), payload[1]
                    if w_meta is not None and "data" in w_meta:
                        raw = w_meta["data"]
                        if w_meta.get("append") and not w_meta.get("trunc"):
                            raw = raw_files.get(rel, b"") + raw
                        raw_files[rel] = raw
                        new_val = self.normalize_text(_decode_snapshot_bytes(raw))
                        if new_val != sim_fs.get(rel):
                            _append_call("fs.writeText", [rel, new_val], "fulfilled", None)
                            sim_world.execute("fs.writeText", [rel, new_val])
                            sim_fs[rel] = new_val
                            write_version[rel] = write_version.get(rel, 0) + 1
                            fs_epoch += 1
                    elif rel in final_fs:
                        raw_files[rel] = (self.sandbox_dir / rel).read_bytes()
                        if final_fs[rel] != sim_fs.get(rel):
                            _append_call("fs.writeText", [rel, final_fs[rel]], "fulfilled", None)
                            sim_world.execute("fs.writeText", [rel, final_fs[rel]])
                            sim_fs[rel] = final_fs[rel]
                            write_version[rel] = write_version.get(rel, 0) + 1
                            fs_epoch += 1
                        elif rel in sim_fs and last_read_version.get(rel) != write_version.get(rel, 0):
                            # Opened O_RDWR without modifying content -> effective read
                            _append_call("fs.readText", [rel], "fulfilled", sim_fs[rel])
                            last_read_version[rel] = write_version.get(rel, 0)
                elif ev_kind == "fs_unlink":
                    rel = str(payload[0])
                    if rel in sim_fs:
                        _append_call("fs.unlink", [rel], "fulfilled", None)
                        sim_world.execute("fs.unlink", [rel])
                        del sim_fs[rel]
                        raw_files.pop(rel, None)
                        write_version.pop(rel, None)
                        last_read_version.pop(rel, None)
                        fs_epoch += 1

            # Ground-truth soundness cross-check: ensure sim_fs == final_fs exactly
            for fp_rel in sorted(final_fs.keys()):
                if final_fs[fp_rel] != sim_fs.get(fp_rel):
                    _append_call("fs.writeText", [fp_rel, final_fs[fp_rel]], "fulfilled", None)
                    sim_world.execute("fs.writeText", [fp_rel, final_fs[fp_rel]])
                    sim_fs[fp_rel] = final_fs[fp_rel]
            for fp_rel in sorted(list(sim_fs.keys())):
                if fp_rel not in final_fs:
                    _append_call("fs.unlink", [fp_rel], "fulfilled", None)
                    sim_world.execute("fs.unlink", [fp_rel])
                    del sim_fs[fp_rel]

            final_world = {"fs": dict(final_fs)}
            if self._init_env:
                final_world["env"] = dict(self._init_env)
            adjusted_trace = (
                _partition_trace_with_chronological_calls(raw_trace, recorded_calls)
                if self._instrument
                else raw_trace
            )
        else:
            # Clean fallback when strace is unavailable or worldMode == "scripted"
            num_reads = 0
            if self._world_mode == "stateful":
                for ek in self._referenced_env_keys():
                    _append_call("env.get", [ek], "fulfilled", self._init_env[ek])
                    num_reads += 1
                for fp_rel in sorted(self._init_fs.keys()):
                    _append_call("fs.readText", [fp_rel], "fulfilled", self._init_fs[fp_rel])
                    num_reads += 1

            if self.proxy is not None:
                for hc in self.proxy.recorded_calls:
                    _append_call(hc["operation"], hc["arguments"], hc["status"], hc["result"])

            if extra_recorded_calls:
                for ec in extra_recorded_calls:
                    _append_call(ec["operation"], ec["arguments"], ec["status"], ec["result"])

            num_writes = 0
            if self._world_mode == "stateful":
                for fp_rel in sorted(final_fs.keys()):
                    if final_fs[fp_rel] != self._init_fs.get(fp_rel):
                        _append_call("fs.writeText", [fp_rel, final_fs[fp_rel]], "fulfilled", None)
                        num_writes += 1
                for fp_rel in sorted(self._init_fs.keys()):
                    if fp_rel not in final_fs:
                        _append_call("fs.unlink", [fp_rel], "fulfilled", None)
                        num_writes += 1
                final_world = {"fs": dict(final_fs)}
                if self._init_env:
                    final_world["env"] = dict(self._init_env)

            adjusted_trace = raw_trace
            if self._instrument and (num_reads > 0 or num_writes > 0):
                adjusted_trace = (
                    ('{"ev":"turn_split"}\n' * num_reads)
                    + raw_trace
                    + ('{"ev":"turn_split"}\n' * num_writes)
                )

        return {
            "outcome": outcome,
            "effects": effects,
            "recordedCalls": recorded_calls,
            "finalWorld": final_world,
            "rawTrace": adjusted_trace,
        }


def _run_binary_clean_env(
    cmd: list[str],
    *,
    cwd: Path,
    stdin_text: str,
    timeout_s: float,
    env: dict[str, str],
    pass_fds: tuple[int, ...] = (),
    label: str = "Native",
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` with exactly ``env`` in its own process group; a timeout kills the group."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        pass_fds=pass_fds,
        start_new_session=True,
    )
    stdout, stderr = _communicate_or_kill_group(proc, stdin_text=stdin_text, timeout_s=timeout_s, label=label)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _execute_compiled_runs(
    prepared: dict[str, Any],
    *,
    lang_label: str,
    cmd: list[str],
    build_dir: Path,
    instrument: bool,
    runs: int,
    timeout_s: float,
    needs_host: bool,
    base_extra_env: dict[str, str] | None = None,
    needs_args_file: bool = True,
    signal_as_throw: bool = False,
    force_real_io: bool = False,
) -> dict[str, Any]:
    """Run compiled/interpreted native command `runs` times with either real-IO strace+proxy or Host RPC."""
    exec_kind = prepared["executionKind"]
    real_io = force_real_io or _is_real_io_task(prepared)
    stdin_text = prepared.get("stdin", "") if exec_kind == "cli" else ""
    first_res: dict[str, Any] | None = None

    for run_idx in range(runs):
        trace_file = (build_dir / f"trace_{run_idx}.jsonl") if instrument else None
        if trace_file is not None and trace_file.exists():
            trace_file.unlink()
        args_file = build_dir / f"args_{run_idx}.json"
        result_file = build_dir / f"result_{run_idx}.json"
        extra_env: dict[str, str] = dict(base_extra_env or {})
        if trace_file is not None:
            extra_env["__TINKER_TRACE_FILE"] = str(trace_file)
            extra_env["TINKER_TRACE_FILE"] = str(trace_file)
        if exec_kind == "function":
            if needs_args_file:
                args_file.write_text(_json_compact(prepared["task"]["args"]), encoding="utf-8")
                extra_env["TINKER_ARGS_FILE"] = str(args_file)
            extra_env["TINKER_RESULT_FILE"] = str(result_file)

        if real_io:
            with _RealIoRunContext(
                prepared,
                root_dir=build_dir,
                run_idx=run_idx,
                extra_env=extra_env,
                trace_file=trace_file,
                instrument=instrument,
            ) as io_ctx:
                run_cmd = io_ctx.wrap_cmd(cmd)
                extra_calls: list[dict[str, Any]] | None = None
                if needs_host:
                    broker = _HostRpcBroker(
                        world_mode="scripted",
                        initial_world=None,
                        fixture_calls=prepared["fixture"]["calls"],
                        trace_file=trace_file,
                    )
                    proc = _run_binary_with_rpc(
                        run_cmd,
                        cwd=io_ctx.sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        extra_env=io_ctx.run_env,
                        broker=broker,
                        inherit_host_env=False,
                    )
                    extra_calls = broker.recorded_calls
                else:
                    proc = _run_binary_clean_env(
                        run_cmd,
                        cwd=io_ctx.sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        env=io_ctx.run_env,
                    )

                if exec_kind == "cli":
                    outcome: dict[str, Any] = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": io_ctx.normalize_text(proc.stdout),
                        "stderr": io_ctx.normalize_text(proc.stderr),
                    }
                elif signal_as_throw and proc.returncode < 0:
                    sig_num = -proc.returncode
                    try:
                        sig_name = signal.Signals(sig_num).name
                    except ValueError:
                        sig_name = f"SIG{sig_num}"
                    err_val = {"name": sig_name, "message": io_ctx.normalize_text(proc.stderr.strip()) or f"Terminated by {sig_name}"}
                    outcome = {
                        "kind": "throw",
                        "graph": describe_graph([*prepared["args"], err_val]),
                    }
                else:
                    if proc.returncode != 0 or not result_file.exists():
                        raise RuntimeError(
                            f"{lang_label} harness failed (rc={proc.returncode}, instrument={instrument}): {proc.stderr[:2000]}"
                        )
                    parsed = json.loads(result_file.read_text(encoding="utf-8"))
                    out_args = io_ctx.normalize_value(decode_readable(parsed["arguments"]))
                    out_val = io_ctx.normalize_value(decode_readable(parsed["value"]))
                    outcome = {
                        "kind": parsed["kind"],
                        "graph": describe_graph([*out_args, out_val]),
                    }
                raw_trace = trace_file.read_text(encoding="utf-8") if (trace_file and trace_file.exists()) else ""
                cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace, extra_recorded_calls=extra_calls)
        else:
            broker = _HostRpcBroker(
                world_mode=prepared["worldMode"],
                initial_world=prepared.get("initialWorld"),
                fixture_calls=prepared["fixture"]["calls"],
                trace_file=trace_file,
            )
            proc = _run_binary_with_rpc(
                cmd,
                cwd=build_dir,
                stdin_text=stdin_text,
                timeout_s=timeout_s,
                extra_env=extra_env,
                broker=broker,
            )
            if exec_kind == "cli":
                outcome = {
                    "kind": "cli",
                    "exitCode": int(proc.returncode),
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                }
            elif signal_as_throw and proc.returncode < 0:
                sig_num = -proc.returncode
                try:
                    sig_name = signal.Signals(sig_num).name
                except ValueError:
                    sig_name = f"SIG{sig_num}"
                err_val = {"name": sig_name, "message": proc.stderr.strip() or f"Terminated by {sig_name}"}
                outcome = {
                    "kind": "throw",
                    "graph": describe_graph([*prepared["args"], err_val]),
                }
            else:
                if proc.returncode != 0 or not result_file.exists():
                    raise RuntimeError(
                        f"{lang_label} harness failed (rc={proc.returncode}, instrument={instrument}): {proc.stderr[:2000]}"
                    )
                parsed = json.loads(result_file.read_text(encoding="utf-8"))
                out_args = decode_readable(parsed["arguments"])
                out_val = decode_readable(parsed["value"])
                outcome = {
                    "kind": parsed["kind"],
                    "graph": describe_graph([*out_args, out_val]),
                }
            raw_trace = trace_file.read_text(encoding="utf-8") if (trace_file and trace_file.exists()) else ""
            cur = {
                "outcome": outcome,
                "effects": broker.effects,
                "recordedCalls": broker.recorded_calls,
                "finalWorld": broker.snapshot(),
                "rawTrace": raw_trace,
            }

        if first_res is None:
            first_res = cur
        else:
            _demand(cur["outcome"] == first_res["outcome"], f"Non-deterministic {lang_label} outcome across 2x runs")
            _demand(cur["effects"] == first_res["effects"], f"Non-deterministic {lang_label} effects across 2x runs")
            _demand(cur["finalWorld"] == first_res["finalWorld"], f"Non-deterministic {lang_label} world across 2x runs")
    assert first_res is not None
    return first_res


# ---------------------------------------------------------------------------
# Java Compilation, Host Shim & Harness
# ---------------------------------------------------------------------------

JAVA_HOST_SHIM = r"""
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public final class Host {
    private static BufferedWriter reqOut;
    private static BufferedReader respIn;

    private static synchronized void init() {
        if (reqOut != null) return;
        try {
            String rfd = System.getenv("TINKER_HOST_REQ_FD");
            String pfd = System.getenv("TINKER_HOST_RESP_FD");
            reqOut = new BufferedWriter(new OutputStreamWriter(new FileOutputStream("/proc/self/fd/" + rfd), StandardCharsets.UTF_8));
            respIn = new BufferedReader(new InputStreamReader(new FileInputStream("/proc/self/fd/" + pfd), StandardCharsets.UTF_8));
        } catch (Exception e) {
            throw new RuntimeException("Host RPC init failed: " + e.getMessage(), e);
        }
    }

    private static synchronized Object rpc(String op, Object... args) {
        init();
        try {
            StringBuilder sb = new StringBuilder();
            sb.append("{\"op\":").append(__TinkerJson.stringify(op)).append(",\"args\":[");
            for (int i = 0; i < args.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(__TinkerJson.stringify(args[i]));
            }
            sb.append("]}");
            reqOut.write(sb.toString());
            reqOut.newLine();
            reqOut.flush();
            String line = respIn.readLine();
            if (line == null) throw new RuntimeException("Host RPC closed");
            @SuppressWarnings("unchecked")
            Map<String, Object> resp = (Map<String, Object>) __TinkerJson.parse(line);
            String status = String.valueOf(resp.get("status"));
            Object val = resp.get("value");
            if (!"fulfilled".equals(status)) {
                String msg = val instanceof Map ? String.valueOf(((Map<?, ?>) val).get("message")) : String.valueOf(val);
                throw new RuntimeException(msg);
            }
            return val;
        } catch (RuntimeException re) {
            throw re;
        } catch (Exception e) {
            throw new RuntimeException("Host RPC failed: " + e.getMessage(), e);
        }
    }

    public static String envGet(String key) {
        Object v = rpc("env.get", key);
        return v == null ? null : String.valueOf(v);
    }

    public static String fsReadText(String path) {
        Object v = rpc("fs.readText", path);
        return v == null ? null : String.valueOf(v);
    }

    public static void fsWriteText(String path, String text) {
        rpc("fs.writeText", path, text);
    }

    public static boolean fsExists(String path) {
        return Boolean.TRUE.equals(rpc("fs.exists", path));
    }

    public static String kvGet(String key) {
        Object v = rpc("kv.get", key);
        return v == null ? null : String.valueOf(v);
    }

    public static void kvSet(String key, String value) {
        rpc("kv.set", key, value);
    }

    @SuppressWarnings("unchecked")
    public static Map<String, Object> httpRequest(String method, String url, String body) {
        Map<String, Object> req = new LinkedHashMap<>();
        req.put("method", method);
        req.put("url", url);
        if (body != null && !body.isEmpty()) req.put("body", body);
        Object v = rpc("http.request", req);
        return (Map<String, Object>) v;
    }

    public static Map<String, Object> httpGet(String url) {
        return httpRequest("GET", url, null);
    }
}
""".strip() + "\n"

JAVA_JSON_HELPER = r"""
import java.util.*;

final class __TinkerJson {
    private final String s;
    private int pos;
    private __TinkerJson(String s) { this.s = s; }

    public static Object parse(String s) {
        __TinkerJson p = new __TinkerJson(s);
        Object v = p.readValue();
        return v;
    }

    private void skipWs() {
        while (pos < s.length() && Character.isWhitespace(s.charAt(pos))) pos++;
    }

    private Object readValue() {
        skipWs();
        if (pos >= s.length()) return null;
        char c = s.charAt(pos);
        if (c == '"') return readString();
        if (c == '[') return readArray();
        if (c == '{') return readObject();
        if (c == 't') { pos += 4; return Boolean.TRUE; }
        if (c == 'f') { pos += 5; return Boolean.FALSE; }
        if (c == 'n') { pos += 4; return null; }
        return readNumber();
    }

    private String readString() {
        pos++;
        StringBuilder sb = new StringBuilder();
        while (pos < s.length()) {
            char c = s.charAt(pos++);
            if (c == '"') return sb.toString();
            if (c == '\\' && pos < s.length()) {
                char e = s.charAt(pos++);
                switch (e) {
                    case '"': sb.append('"'); break;
                    case '\\': sb.append('\\'); break;
                    case '/': sb.append('/'); break;
                    case 'n': sb.append('\n'); break;
                    case 'r': sb.append('\r'); break;
                    case 't': sb.append('\t'); break;
                    case 'b': sb.append('\b'); break;
                    case 'f': sb.append('\f'); break;
                    case 'u':
                        sb.append((char) Integer.parseInt(s.substring(pos, pos + 4), 16));
                        pos += 4;
                        break;
                    default: sb.append(e); break;
                }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    private List<Object> readArray() {
        pos++;
        List<Object> list = new ArrayList<>();
        skipWs();
        if (pos < s.length() && s.charAt(pos) == ']') { pos++; return list; }
        while (pos < s.length()) {
            list.add(readValue());
            skipWs();
            if (pos < s.length() && s.charAt(pos) == ',') { pos++; continue; }
            if (pos < s.length() && s.charAt(pos) == ']') { pos++; break; }
            break;
        }
        return list;
    }

    private Map<String, Object> readObject() {
        pos++;
        Map<String, Object> map = new LinkedHashMap<>();
        skipWs();
        if (pos < s.length() && s.charAt(pos) == '}') { pos++; return map; }
        while (pos < s.length()) {
            skipWs();
            String k = readString();
            skipWs();
            if (pos < s.length() && s.charAt(pos) == ':') pos++;
            Object v = readValue();
            map.put(k, v);
            skipWs();
            if (pos < s.length() && s.charAt(pos) == ',') { pos++; continue; }
            if (pos < s.length() && s.charAt(pos) == '}') { pos++; break; }
            break;
        }
        return map;
    }

    private Number readNumber() {
        int start = pos;
        if (pos < s.length() && s.charAt(pos) == '-') pos++;
        while (pos < s.length() && Character.isDigit(s.charAt(pos))) pos++;
        boolean isFloat = false;
        if (pos < s.length() && s.charAt(pos) == '.') {
            isFloat = true;
            pos++;
            while (pos < s.length() && Character.isDigit(s.charAt(pos))) pos++;
        }
        if (pos < s.length() && (s.charAt(pos) == 'e' || s.charAt(pos) == 'E')) {
            isFloat = true;
            pos++;
            if (pos < s.length() && (s.charAt(pos) == '+' || s.charAt(pos) == '-')) pos++;
            while (pos < s.length() && Character.isDigit(s.charAt(pos))) pos++;
        }
        String tok = s.substring(start, pos);
        if (isFloat) return Double.parseDouble(tok);
        long lv = Long.parseLong(tok);
        if (lv >= Integer.MIN_VALUE && lv <= Integer.MAX_VALUE) return (int) lv;
        return lv;
    }

    public static String stringify(Object obj) {
        if (obj == null) return "null";
        if (obj instanceof Boolean) return ((Boolean) obj) ? "true" : "false";
        if (obj instanceof Integer || obj instanceof Long || obj instanceof Short || obj instanceof Byte) {
            return obj.toString();
        }
        if (obj instanceof Double || obj instanceof Float) {
            double d = ((Number) obj).doubleValue();
            if (Double.isNaN(d) || Double.isInfinite(d)) return "null";
            return obj.toString();
        }
        if (obj instanceof String) {
            String str = (String) obj;
            StringBuilder sb = new StringBuilder(str.length() + 2);
            sb.append('"');
            for (int i = 0; i < str.length(); i++) {
                char c = str.charAt(i);
                switch (c) {
                    case '\\': sb.append("\\\\"); break;
                    case '"': sb.append("\\\""); break;
                    case '\n': sb.append("\\n"); break;
                    case '\r': sb.append("\\r"); break;
                    case '\t': sb.append("\\t"); break;
                    case '\b': sb.append("\\b"); break;
                    case '\f': sb.append("\\f"); break;
                    default:
                        if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
                        else sb.append(c);
                }
            }
            sb.append('"');
            return sb.toString();
        }
        if (obj instanceof int[]) {
            int[] arr = (int[]) obj;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(arr[i]);
            }
            return sb.append(']').toString();
        }
        if (obj instanceof long[]) {
            long[] arr = (long[]) obj;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(arr[i]);
            }
            return sb.append(']').toString();
        }
        if (obj instanceof double[]) {
            double[] arr = (double[]) obj;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(stringify(arr[i]));
            }
            return sb.append(']').toString();
        }
        if (obj instanceof boolean[]) {
            boolean[] arr = (boolean[]) obj;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(arr[i] ? "true" : "false");
            }
            return sb.append(']').toString();
        }
        if (obj instanceof Object[]) {
            Object[] arr = (Object[]) obj;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(stringify(arr[i]));
            }
            return sb.append(']').toString();
        }
        if (obj instanceof Collection<?>) {
            StringBuilder sb = new StringBuilder("[");
            boolean first = true;
            for (Object item : (Collection<?>) obj) {
                if (!first) sb.append(',');
                first = false;
                sb.append(stringify(item));
            }
            return sb.append(']').toString();
        }
        if (obj instanceof Map<?, ?>) {
            StringBuilder sb = new StringBuilder("{");
            boolean first = true;
            for (Map.Entry<?, ?> e : ((Map<?, ?>) obj).entrySet()) {
                if (!first) sb.append(',');
                first = false;
                sb.append(stringify(String.valueOf(e.getKey()))).append(':').append(stringify(e.getValue()));
            }
            return sb.append('}').toString();
        }
        return stringify(obj.toString());
    }
}
""".strip() + "\n"


def _parse_java_entry_sig(source: str, entry: str) -> tuple[str, str, list[str], str]:
    """Extract (class_name, method_name, param_types, return_type) from Java source."""
    if "." in entry:
        cls_name, method_name = entry.rsplit(".", 1)
    else:
        m_cls = re.search(r"\b(?:public\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)\b", source)
        cls_name = m_cls.group(1) if m_cls else "Solution"
        method_name = entry
    pat = re.compile(
        r"\bpublic\s+static\s+([A-Za-z0-9_<>, ?\[\].]+?)\s+" + re.escape(method_name) + r"\s*\(([^)]*)\)"
    )
    m = pat.search(source)
    if not m:
        raise ValueError(f"Could not find `public static ... {method_name}(...)` in Java source")
    ret_type = m.group(1).strip()
    params_raw = m.group(2).strip()
    param_types: list[str] = []
    if params_raw:
        # Split top-level commas (outside <...>)
        depth = 0
        start = 0
        parts: list[str] = []
        for idx, ch in enumerate(params_raw):
            if ch == "<":
                depth += 1
            elif ch == ">":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(params_raw[start:idx].strip())
                start = idx + 1
        parts.append(params_raw[start:].strip())
        for p in parts:
            # Strip trailing param name
            p = re.sub(r"^final\s+", "", p).strip()
            m_p = re.match(r"^(.+?)\s+[A-Za-z_][A-Za-z0-9_]*$", p)
            if not m_p:
                raise ValueError(f"Unparseable Java parameter: {p!r}")
            param_types.append(m_p.group(1).strip())
    return cls_name, method_name, param_types, ret_type


def _java_convert_expr(jtype: str, expr: str) -> str:
    t = re.sub(r"\s+", "", jtype)
    if t in ("int", "Integer"):
        return f"((Number) {expr}).intValue()"
    if t in ("long", "Long"):
        return f"((Number) {expr}).longValue()"
    if t in ("double", "Double"):
        return f"((Number) {expr}).doubleValue()"
    if t in ("boolean", "Boolean"):
        return f"((Boolean) {expr}).booleanValue()"
    if t == "String":
        return f"({expr} == null ? null : String.valueOf({expr}))"
    if t == "int[]":
        return f"toIntArray({expr})"
    if t == "long[]":
        return f"toLongArray({expr})"
    if t == "double[]":
        return f"toDoubleArray({expr})"
    if t == "String[]":
        return f"toStringArray({expr})"
    if t == "List<Integer>":
        return f"toIntList({expr})"
    if t == "List<Long>":
        return f"toLongList({expr})"
    if t == "List<String>":
        return f"toStringList({expr})"
    if t in ("List<Object>", "List"):
        return f"toObjList({expr})"
    if t == "Map<String,Integer>":
        return f"toStringIntMap({expr})"
    if t == "Map<String,String>":
        return f"toStringStringMap({expr})"
    if t in ("Map<String,Object>", "Map"):
        return f"toObjMap({expr})"
    raise ValueError(f"Unsupported Java harness parameter type: {jtype!r}")


def _build_java_harness(cls_name: str, method_name: str, param_types: list[str], ret_type: str, pkg_import: str = "") -> str:
    arg_decls: list[str] = []
    call_args: list[str] = []
    post_args: list[str] = []
    for i, pt in enumerate(param_types):
        conv = _java_convert_expr(pt, f"rawArgs.get({i})")
        arg_decls.append(f"        {pt} a{i} = {conv};")
        call_args.append(f"a{i}")
        post_args.append(f"a{i}")
    invoke = f"{cls_name}.{method_name}({', '.join(call_args)})"
    if ret_type.strip() == "void":
        call_block = f"            {invoke};\n            retVal = null;"
    else:
        call_block = f"            retVal = {invoke};"
    post_list = ", ".join(post_args)
    return f"""{pkg_import}import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

public final class __TinkerHarness {{
    @SuppressWarnings("unchecked")
    private static int[] toIntArray(Object o) {{
        List<Object> l = (List<Object>) o;
        int[] a = new int[l.size()];
        for (int i = 0; i < l.size(); i++) a[i] = ((Number) l.get(i)).intValue();
        return a;
    }}
    @SuppressWarnings("unchecked")
    private static long[] toLongArray(Object o) {{
        List<Object> l = (List<Object>) o;
        long[] a = new long[l.size()];
        for (int i = 0; i < l.size(); i++) a[i] = ((Number) l.get(i)).longValue();
        return a;
    }}
    @SuppressWarnings("unchecked")
    private static double[] toDoubleArray(Object o) {{
        List<Object> l = (List<Object>) o;
        double[] a = new double[l.size()];
        for (int i = 0; i < l.size(); i++) a[i] = ((Number) l.get(i)).doubleValue();
        return a;
    }}
    @SuppressWarnings("unchecked")
    private static String[] toStringArray(Object o) {{
        List<Object> l = (List<Object>) o;
        String[] a = new String[l.size()];
        for (int i = 0; i < l.size(); i++) a[i] = l.get(i) == null ? null : String.valueOf(l.get(i));
        return a;
    }}
    @SuppressWarnings("unchecked")
    private static List<Integer> toIntList(Object o) {{
        List<Object> l = (List<Object>) o;
        List<Integer> r = new ArrayList<>(l.size());
        for (Object x : l) r.add(((Number) x).intValue());
        return r;
    }}
    @SuppressWarnings("unchecked")
    private static List<Long> toLongList(Object o) {{
        List<Object> l = (List<Object>) o;
        List<Long> r = new ArrayList<>(l.size());
        for (Object x : l) r.add(((Number) x).longValue());
        return r;
    }}
    @SuppressWarnings("unchecked")
    private static List<String> toStringList(Object o) {{
        List<Object> l = (List<Object>) o;
        List<String> r = new ArrayList<>(l.size());
        for (Object x : l) r.add(x == null ? null : String.valueOf(x));
        return r;
    }}
    @SuppressWarnings("unchecked")
    private static List<Object> toObjList(Object o) {{
        return new ArrayList<>((List<Object>) o);
    }}
    @SuppressWarnings("unchecked")
    private static Map<String, Integer> toStringIntMap(Object o) {{
        Map<String, Object> m = (Map<String, Object>) o;
        Map<String, Integer> r = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : m.entrySet()) r.put(e.getKey(), ((Number) e.getValue()).intValue());
        return r;
    }}
    @SuppressWarnings("unchecked")
    private static Map<String, String> toStringStringMap(Object o) {{
        Map<String, Object> m = (Map<String, Object>) o;
        Map<String, String> r = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : m.entrySet()) r.put(e.getKey(), e.getValue() == null ? null : String.valueOf(e.getValue()));
        return r;
    }}
    @SuppressWarnings("unchecked")
    private static Map<String, Object> toObjMap(Object o) {{
        return new LinkedHashMap<>((Map<String, Object>) o);
    }}

    @SuppressWarnings("unchecked")
    public static void main(String[] args) throws Exception {{
        String argsJson = Files.readString(Path.of(System.getenv("TINKER_ARGS_FILE")), StandardCharsets.UTF_8);
        List<Object> rawArgs = (List<Object>) __TinkerJson.parse(argsJson);
{chr(10).join(arg_decls)}
        String kind = "return";
        Object retVal = null;
        try {{
{call_block}
        }} catch (Throwable t) {{
            kind = "throw";
            Map<String, Object> err = new LinkedHashMap<>();
            err.put("name", t.getClass().getSimpleName());
            err.put("message", t.getMessage() == null ? "" : t.getMessage());
            retVal = err;
        }}
        Object[] finalArgs = new Object[] {{ {post_list} }};
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("kind", kind);
        out.put("arguments", finalArgs);
        out.put("value", retVal);
        Files.writeString(Path.of(System.getenv("TINKER_RESULT_FILE")), __TinkerJson.stringify(out), StandardCharsets.UTF_8);
    }}
}}
"""


def _execute_java_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-java-") as td:
        build_dir = Path(td)
        java_files: list[Path] = []
        src_texts: list[str] = []

        if multifile:
            for rel, content in prepared["files"].items():
                src_texts.append(content)
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                out_src = (
                    instrument_java_source(content)
                    if (instrument and rel.endswith(".java") and not _skip_vendor_inst(prepared, rel))
                    else content
                )
                p.write_text(out_src, encoding="utf-8")
                if rel.endswith(".java"):
                    java_files.append(p)
        else:
            src_texts.append(prepared["source"])
            m_pub = re.search(r"\bpublic\s+(?:final\s+)?(?:class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)\b", prepared["source"])
            cls_file = (m_pub.group(1) if m_pub else ("Main" if exec_kind == "cli" else "Solution")) + ".java"
            p = build_dir / cls_file
            out_src = instrument_java_source(prepared["source"]) if instrument else prepared["source"]
            p.write_text(out_src, encoding="utf-8")
            java_files.append(p)

        if instrument:
            rt_dir = build_dir / "_tinker_rt"
            rt_dir.mkdir(exist_ok=True)
            tp = rt_dir / "__TinkerTrace.java"
            tp.write_text(JAVA_TRACE_HELPER_CLASS, encoding="utf-8")
            java_files.append(tp)

        needs_host = _uses_host_rpc(src_texts, "java")
        if needs_host or exec_kind == "function":
            jp = build_dir / "__TinkerJson.java"
            jp.write_text(JAVA_JSON_HELPER, encoding="utf-8")
            java_files.append(jp)
        if needs_host:
            m_host_pkg = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", prepared["source"], re.MULTILINE)
            if m_host_pkg:
                hp_dir = build_dir / Path(*m_host_pkg.group(1).split("."))
                hp_dir.mkdir(parents=True, exist_ok=True)
                hp = hp_dir / "Host.java"
                jp_pkg = hp_dir / "__TinkerJson.java"
                jp_pkg.write_text(f"package {m_host_pkg.group(1)};\n" + JAVA_JSON_HELPER, encoding="utf-8")
                java_files.append(jp_pkg)
                hp.write_text(f"package {m_host_pkg.group(1)};\n" + JAVA_HOST_SHIM, encoding="utf-8")
            else:
                hp = build_dir / "Host.java"
                hp.write_text(JAVA_HOST_SHIM, encoding="utf-8")
            java_files.append(hp)

        if exec_kind == "function":
            cls_name, method_name, param_types, ret_type = _parse_java_entry_sig(prepared["source"], prepared["entry"])
            m_pkg = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", prepared["source"], re.MULTILINE)
            pkg_import = f"import {m_pkg.group(1)}.*;\n" if m_pkg else ""
            harness_src = _build_java_harness(cls_name, method_name, param_types, ret_type, pkg_import=pkg_import)
            hpath = build_dir / "__TinkerHarness.java"
            hpath.write_text(harness_src, encoding="utf-8")
            java_files.append(hpath)
            run_cls = "__TinkerHarness"
        else:
            m_pkg = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)\s*;", prepared["source"], re.MULTILINE)
            m_pub = re.search(r"\bpublic\s+(?:final\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)\b", prepared["source"])
            base_cls = m_pub.group(1) if m_pub else "Main"
            run_cls = f"{m_pkg.group(1)}.{base_cls}" if m_pkg else base_cls

        classes_dir = build_dir / "classes"
        classes_dir.mkdir(exist_ok=True)
        comp = subprocess.run(
            ["javac", "-encoding", "UTF-8", "-d", str(classes_dir), *[str(f) for f in java_files]],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            timeout=max(45.0, timeout_s),
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"javac failed (instrument={instrument}):\n{comp.stderr[:2000]}")

        cmd = ["java", "-Xmx256m", "-cp", str(classes_dir), run_cls]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        return _execute_compiled_runs(
            prepared,
            lang_label="Java",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=needs_host,
        )


# ---------------------------------------------------------------------------
# Rust Compilation, Host Shim & Harness
# ---------------------------------------------------------------------------

RUST_JSON_AND_HOST_MODULE = r"""
pub mod __tinker_json {
    use std::collections::BTreeMap;

    #[derive(Clone, Debug)]
    pub enum Val {
        Null,
        Bool(bool),
        Int(i64),
        Float(f64),
        Str(String),
        Arr(Vec<Val>),
        Obj(BTreeMap<String, Val>),
    }

    pub fn esc(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for c in s.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    impl Val {
        pub fn to_json(&self) -> String {
            match self {
                Val::Null => "null".to_string(),
                Val::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
                Val::Int(n) => n.to_string(),
                Val::Float(f) => if f.is_finite() { format!("{}", f) } else { "null".to_string() },
                Val::Str(s) => esc(s),
                Val::Arr(xs) => {
                    let parts: Vec<String> = xs.iter().map(|v| v.to_json()).collect();
                    format!("[{}]", parts.join(","))
                }
                Val::Obj(m) => {
                    let parts: Vec<String> = m.iter().map(|(k, v)| format!("{}:{}", esc(k), v.to_json())).collect();
                    format!("{{{}}}", parts.join(","))
                }
            }
        }

        pub fn as_i64(&self) -> i64 { match self { Val::Int(n) => *n, Val::Float(f) => *f as i64, _ => panic!("expected int") } }
        pub fn as_i32(&self) -> i32 { self.as_i64() as i32 }
        pub fn as_u32(&self) -> u32 { self.as_i64() as u32 }
        pub fn as_u64(&self) -> u64 { self.as_i64() as u64 }
        pub fn as_usize(&self) -> usize { self.as_i64() as usize }
        pub fn as_f64(&self) -> f64 { match self { Val::Float(f) => *f, Val::Int(n) => *n as f64, _ => panic!("expected float") } }
        pub fn as_bool(&self) -> bool { match self { Val::Bool(b) => *b, _ => panic!("expected bool") } }
        pub fn as_str(&self) -> String { match self { Val::Str(s) => s.clone(), _ => panic!("expected string") } }
        pub fn as_arr(&self) -> &[Val] { match self { Val::Arr(a) => a, _ => panic!("expected array") } }
        pub fn as_obj(&self) -> &BTreeMap<String, Val> { match self { Val::Obj(m) => m, _ => panic!("expected object") } }
    }

    pub trait ToVal { fn to_val(&self) -> Val; }
    impl ToVal for () { fn to_val(&self) -> Val { Val::Null } }
    impl ToVal for bool { fn to_val(&self) -> Val { Val::Bool(*self) } }
    impl ToVal for i32 { fn to_val(&self) -> Val { Val::Int(*self as i64) } }
    impl ToVal for i64 { fn to_val(&self) -> Val { Val::Int(*self) } }
    impl ToVal for u8 { fn to_val(&self) -> Val { Val::Int(*self as i64) } }
    impl ToVal for u32 { fn to_val(&self) -> Val { Val::Int(*self as i64) } }
    impl ToVal for u64 { fn to_val(&self) -> Val { Val::Int(*self as i64) } }
    impl ToVal for usize { fn to_val(&self) -> Val { Val::Int(*self as i64) } }
    impl ToVal for isize { fn to_val(&self) -> Val { Val::Int(*self as i64) } }
    impl ToVal for f64 { fn to_val(&self) -> Val { Val::Float(*self) } }
    impl ToVal for String { fn to_val(&self) -> Val { Val::Str(self.clone()) } }
    impl ToVal for &str { fn to_val(&self) -> Val { Val::Str((*self).to_string()) } }
    impl<T: ToVal> ToVal for Vec<T> {
        fn to_val(&self) -> Val { Val::Arr(self.iter().map(|x| x.to_val()).collect()) }
    }
    impl<T: ToVal> ToVal for &[T] {
        fn to_val(&self) -> Val { Val::Arr(self.iter().map(|x| x.to_val()).collect()) }
    }
    impl<T: ToVal> ToVal for Option<T> {
        fn to_val(&self) -> Val { match self { Some(v) => v.to_val(), None => Val::Null } }
    }
    impl<T: ToVal, E: std::fmt::Display> ToVal for Result<T, E> {
        fn to_val(&self) -> Val {
            let mut m = BTreeMap::new();
            match self {
                Ok(v) => { m.insert("ok".to_string(), v.to_val()); }
                Err(e) => { m.insert("err".to_string(), Val::Str(e.to_string())); }
            }
            Val::Obj(m)
        }
    }
    impl<T: ToVal> ToVal for BTreeMap<String, T> {
        fn to_val(&self) -> Val {
            let mut m = BTreeMap::new();
            for (k, v) in self { m.insert(k.clone(), v.to_val()); }
            Val::Obj(m)
        }
    }
    impl<A: ToVal, B: ToVal> ToVal for (A, B) {
        fn to_val(&self) -> Val { Val::Arr(vec![self.0.to_val(), self.1.to_val()]) }
    }
    impl<A: ToVal, B: ToVal, C: ToVal> ToVal for (A, B, C) {
        fn to_val(&self) -> Val { Val::Arr(vec![self.0.to_val(), self.1.to_val(), self.2.to_val()]) }
    }

    struct Parser<'a> { bytes: &'a [u8], pos: usize }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) { while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() { self.pos += 1; } }
        fn peek(&self) -> Option<u8> { self.bytes.get(self.pos).copied() }
        fn parse_val(&mut self) -> Val {
            self.skip_ws();
            match self.peek().expect("unexpected EOF") {
                b'"' => Val::Str(self.parse_str()),
                b'[' => self.parse_arr(),
                b'{' => self.parse_obj(),
                b't' => { self.pos += 4; Val::Bool(true) }
                b'f' => { self.pos += 5; Val::Bool(false) }
                b'n' => { self.pos += 4; Val::Null }
                _ => self.parse_num(),
            }
        }
        fn parse_str(&mut self) -> String {
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                if b == b'"' { return out; }
                if b == b'\\' {
                    let e = self.bytes[self.pos];
                    self.pos += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos+4]).unwrap();
                            let code = u32::from_str_radix(hex, 16).unwrap();
                            if let Some(ch) = char::from_u32(code) { out.push(ch); }
                            self.pos += 4;
                        }
                        other => out.push(other as char),
                    }
                } else {
                    let start = self.pos - 1;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] != b'"' && self.bytes[self.pos] != b'\\' {
                        self.pos += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.bytes[start..self.pos]).unwrap());
                }
            }
            out
        }
        fn parse_arr(&mut self) -> Val {
            self.pos += 1;
            let mut v = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') { self.pos += 1; return Val::Arr(v); }
            loop {
                v.push(self.parse_val());
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => { self.pos += 1; break; }
                    _ => break,
                }
            }
            Val::Arr(v)
        }
        fn parse_obj(&mut self) -> Val {
            self.pos += 1;
            let mut m = BTreeMap::new();
            self.skip_ws();
            if self.peek() == Some(b'}') { self.pos += 1; return Val::Obj(m); }
            loop {
                self.skip_ws();
                let k = self.parse_str();
                self.skip_ws();
                if self.peek() == Some(b':') { self.pos += 1; }
                let v = self.parse_val();
                m.insert(k, v);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => { self.pos += 1; break; }
                    _ => break,
                }
            }
            Val::Obj(m)
        }
        fn parse_num(&mut self) -> Val {
            let start = self.pos;
            if self.peek() == Some(b'-') { self.pos += 1; }
            while let Some(b) = self.peek() { if b.is_ascii_digit() { self.pos += 1; } else { break; } }
            let mut is_float = false;
            if self.peek() == Some(b'.') {
                is_float = true;
                self.pos += 1;
                while let Some(b) = self.peek() { if b.is_ascii_digit() { self.pos += 1; } else { break; } }
            }
            if matches!(self.peek(), Some(b'e') | Some(b'E')) {
                is_float = true;
                self.pos += 1;
                if matches!(self.peek(), Some(b'+') | Some(b'-')) { self.pos += 1; }
                while let Some(b) = self.peek() { if b.is_ascii_digit() { self.pos += 1; } else { break; } }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
            if is_float { Val::Float(s.parse::<f64>().unwrap()) } else { Val::Int(s.parse::<i64>().unwrap()) }
        }
    }

    pub fn parse(s: &str) -> Val {
        let mut p = Parser { bytes: s.as_bytes(), pos: 0 };
        p.parse_val()
    }
}
""".strip() + "\n"

RUST_HOST_MODULE = r"""
pub mod host {
    use crate::__tinker_json::{Val, parse};
    use std::collections::BTreeMap;
    use std::fs::{File, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::sync::Mutex;

    struct Conn {
        w: File,
        r: BufReader<File>,
    }

    static CONN: Mutex<Option<Conn>> = Mutex::new(None);

    fn rpc(op: &str, args: Vec<Val>) -> Result<Val, String> {
        let mut guard = CONN.lock().unwrap();
        if guard.is_none() {
            let wfd = std::env::var("TINKER_HOST_REQ_FD").expect("TINKER_HOST_REQ_FD");
            let rfd = std::env::var("TINKER_HOST_RESP_FD").expect("TINKER_HOST_RESP_FD");
            let w = OpenOptions::new().write(true).open(format!("/proc/self/fd/{}", wfd)).expect("open req fd");
            let r = BufReader::new(File::open(format!("/proc/self/fd/{}", rfd)).expect("open resp fd"));
            *guard = Some(Conn { w, r });
        }
        let conn = guard.as_mut().unwrap();
        let mut req = BTreeMap::new();
        req.insert("op".to_string(), Val::Str(op.to_string()));
        req.insert("args".to_string(), Val::Arr(args));
        let line = Val::Obj(req).to_json();
        writeln!(conn.w, "{}", line).map_err(|e| e.to_string())?;
        conn.w.flush().map_err(|e| e.to_string())?;
        let mut resp_line = String::new();
        conn.r.read_line(&mut resp_line).map_err(|e| e.to_string())?;
        let resp = parse(&resp_line);
        let obj = resp.as_obj();
        let status = obj.get("status").map(|v| v.as_str()).unwrap_or_default();
        let val = obj.get("value").cloned().unwrap_or(Val::Null);
        if status != "fulfilled" {
            let msg = match &val {
                Val::Obj(m) => m.get("message").map(|v| v.as_str()).unwrap_or_else(|| val.to_json()),
                Val::Str(s) => s.clone(),
                _ => val.to_json(),
            };
            return Err(msg);
        }
        Ok(val)
    }

    pub fn env_get(key: &str) -> Option<String> {
        match rpc("env.get", vec![Val::Str(key.to_string())]).unwrap() {
            Val::Null => None,
            Val::Str(s) => Some(s),
            other => Some(other.to_json()),
        }
    }

    pub fn fs_read_text(path: &str) -> Result<String, String> {
        match rpc("fs.readText", vec![Val::Str(path.to_string())])? {
            Val::Str(s) => Ok(s),
            other => Ok(other.to_json()),
        }
    }

    pub fn fs_write_text(path: &str, text: &str) -> Result<(), String> {
        rpc("fs.writeText", vec![Val::Str(path.to_string()), Val::Str(text.to_string())])?;
        Ok(())
    }

    pub fn fs_exists(path: &str) -> bool {
        match rpc("fs.exists", vec![Val::Str(path.to_string())]).unwrap() {
            Val::Bool(b) => b,
            _ => false,
        }
    }

    pub fn kv_get(key: &str) -> Option<String> {
        match rpc("kv.get", vec![Val::Str(key.to_string())]).unwrap() {
            Val::Null => None,
            Val::Str(s) => Some(s),
            other => Some(other.to_json()),
        }
    }

    pub fn kv_set(key: &str, val: &str) -> Result<(), String> {
        rpc("kv.set", vec![Val::Str(key.to_string()), Val::Str(val.to_string())])?;
        Ok(())
    }

    pub fn http_request(method: &str, url: &str, body: Option<&str>) -> Result<(i64, String), String> {
        let mut m = BTreeMap::new();
        m.insert("method".to_string(), Val::Str(method.to_string()));
        m.insert("url".to_string(), Val::Str(url.to_string()));
        if let Some(b) = body {
            if !b.is_empty() {
                m.insert("body".to_string(), Val::Str(b.to_string()));
            }
        }
        let val = rpc("http.request", vec![Val::Obj(m)])?;
        let obj = val.as_obj();
        let status = obj.get("status").map(|v| v.as_i64()).unwrap_or(200);
        let rbody = match obj.get("body") {
            Some(Val::Str(s)) => s.clone(),
            Some(other) => other.to_json(),
            None => String::new(),
        };
        Ok((status, rbody))
    }

    pub fn http_get(url: &str) -> Result<(i64, String), String> {
        http_request("GET", url, None)
    }
}
""".strip() + "\n"


def _parse_rust_entry_sig(source: str, entry: str) -> list[tuple[str, bool]]:
    """Return list of (type_str, is_mut_ref) for Rust entry function."""
    pat = re.compile(r"\b(?:pub\s+)?fn\s+" + re.escape(entry) + r"\s*\(([^)]*)\)")
    m = pat.search(source)
    if not m:
        raise ValueError(f"Could not find `fn {entry}(...)` in Rust source")
    params_raw = m.group(1).strip()
    if not params_raw:
        return []
    depth = 0
    start = 0
    parts: list[str] = []
    for idx, ch in enumerate(params_raw):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(params_raw[start:idx].strip())
            start = idx + 1
    parts.append(params_raw[start:].strip())
    out: list[tuple[str, bool]] = []
    for p in parts:
        if not p:
            continue
        _, ty = p.split(":", 1)
        ty = ty.strip()
        is_mut_ref = ty.startswith("&mut ")
        out.append((ty, is_mut_ref))
    return out


def _rust_arg_binding(idx: int, ty: str) -> tuple[str, str, str]:
    """Return (decl_code, call_expr, post_to_val_expr)."""
    norm = re.sub(r"\s+", " ", ty).strip()
    if norm == "i32":
        return f"let a{idx}: i32 = raw[{idx}].as_i32();", f"a{idx}", f"a{idx}.to_val()"
    if norm == "i64":
        return f"let a{idx}: i64 = raw[{idx}].as_i64();", f"a{idx}", f"a{idx}.to_val()"
    if norm == "u32":
        return f"let a{idx}: u32 = raw[{idx}].as_u32();", f"a{idx}", f"a{idx}.to_val()"
    if norm == "u64":
        return f"let a{idx}: u64 = raw[{idx}].as_u64();", f"a{idx}", f"a{idx}.to_val()"
    if norm == "usize":
        return f"let a{idx}: usize = raw[{idx}].as_usize();", f"a{idx}", f"a{idx}.to_val()"
    if norm == "f64":
        return f"let a{idx}: f64 = raw[{idx}].as_f64();", f"a{idx}", f"a{idx}.to_val()"
    if norm == "bool":
        return f"let a{idx}: bool = raw[{idx}].as_bool();", f"a{idx}", f"a{idx}.to_val()"
    if norm == "String":
        return f"let a{idx}: String = raw[{idx}].as_str();", f"a{idx}.clone()", f"a{idx}.to_val()"
    if norm == "&str":
        return f"let a{idx}: String = raw[{idx}].as_str();", f"&a{idx}", f"a{idx}.to_val()"
    if norm == "Vec<i32>":
        return (
            f"let a{idx}: Vec<i32> = raw[{idx}].as_arr().iter().map(|v| v.as_i32()).collect();",
            f"a{idx}.clone()",
            f"a{idx}.to_val()",
        )
    if norm == "Vec<i64>":
        return (
            f"let a{idx}: Vec<i64> = raw[{idx}].as_arr().iter().map(|v| v.as_i64()).collect();",
            f"a{idx}.clone()",
            f"a{idx}.to_val()",
        )
    if norm == "Vec<u32>":
        return (
            f"let a{idx}: Vec<u32> = raw[{idx}].as_arr().iter().map(|v| v.as_u32()).collect();",
            f"a{idx}.clone()",
            f"a{idx}.to_val()",
        )
    if norm == "Vec<u8>":
        return (
            f"let a{idx}: Vec<u8> = raw[{idx}].as_arr().iter().map(|v| v.as_i64() as u8).collect();",
            f"a{idx}.clone()",
            f"a{idx}.to_val()",
        )
    if norm == "Vec<String>":
        return (
            f"let a{idx}: Vec<String> = raw[{idx}].as_arr().iter().map(|v| v.as_str()).collect();",
            f"a{idx}.clone()",
            f"a{idx}.to_val()",
        )
    if norm == "&[i32]":
        return (
            f"let a{idx}: Vec<i32> = raw[{idx}].as_arr().iter().map(|v| v.as_i32()).collect();",
            f"&a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&[i64]":
        return (
            f"let a{idx}: Vec<i64> = raw[{idx}].as_arr().iter().map(|v| v.as_i64()).collect();",
            f"&a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&[u8]":
        return (
            f"let a{idx}: Vec<u8> = raw[{idx}].as_arr().iter().map(|v| v.as_i64() as u8).collect();",
            f"&a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&mut Vec<i32>":
        return (
            f"let mut a{idx}: Vec<i32> = raw[{idx}].as_arr().iter().map(|v| v.as_i32()).collect();",
            f"&mut a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&mut Vec<i64>":
        return (
            f"let mut a{idx}: Vec<i64> = raw[{idx}].as_arr().iter().map(|v| v.as_i64()).collect();",
            f"&mut a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&mut Vec<String>":
        return (
            f"let mut a{idx}: Vec<String> = raw[{idx}].as_arr().iter().map(|v| v.as_str()).collect();",
            f"&mut a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&mut [i32]":
        return (
            f"let mut a{idx}: Vec<i32> = raw[{idx}].as_arr().iter().map(|v| v.as_i32()).collect();",
            f"&mut a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&mut [i64]":
        return (
            f"let mut a{idx}: Vec<i64> = raw[{idx}].as_arr().iter().map(|v| v.as_i64()).collect();",
            f"&mut a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "&mut std::collections::BTreeMap<String, i64>" or norm == "&mut BTreeMap<String, i64>":
        return (
            f"let mut a{idx}: std::collections::BTreeMap<String, i64> = raw[{idx}].as_obj().iter().map(|(k, v)| (k.clone(), v.as_i64())).collect();",
            f"&mut a{idx}",
            f"a{idx}.to_val()",
        )
    if norm == "std::collections::BTreeMap<String, i64>" or norm == "BTreeMap<String, i64>":
        return (
            f"let a{idx}: std::collections::BTreeMap<String, i64> = raw[{idx}].as_obj().iter().map(|(k, v)| (k.clone(), v.as_i64())).collect();",
            f"a{idx}.clone()",
            f"a{idx}.to_val()",
        )
    raise ValueError(f"Unsupported Rust harness parameter type: {ty!r}")


def _build_rust_main_driver(entry: str, params: list[tuple[str, bool]], *, instrumented: bool) -> str:
    decls: list[str] = []
    calls: list[str] = []
    posts: list[str] = []
    for idx, (ty, _) in enumerate(params):
        d, c, p = _rust_arg_binding(idx, ty)
        decls.append("    " + d)
        calls.append(c)
        posts.append(p)
    flush_call = "crate::__tinker_trace::flush();" if instrumented else ""
    return f"""
fn main() {{
    use crate::__tinker_json::{{ToVal, Val, parse}};
    use std::collections::BTreeMap;
    let args_path = std::env::var("TINKER_ARGS_FILE").expect("TINKER_ARGS_FILE");
    let res_path = std::env::var("TINKER_RESULT_FILE").expect("TINKER_RESULT_FILE");
    let args_text = std::fs::read_to_string(&args_path).expect("read args");
    let parsed = parse(&args_text);
    let raw = parsed.as_arr();
{chr(10).join(decls)}
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{
        let r = {entry}({', '.join(calls)});
        r.to_val()
    }}));
    {flush_call}
    let mut out = BTreeMap::new();
    let final_args = Val::Arr(vec![{', '.join(posts)}]);
    match caught {{
        Ok(val) => {{
            out.insert("kind".to_string(), Val::Str("return".to_string()));
            out.insert("arguments".to_string(), final_args);
            out.insert("value".to_string(), val);
        }}
        Err(payload) => {{
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {{
                (*s).to_string()
            }} else if let Some(s) = payload.downcast_ref::<String>() {{
                s.clone()
            }} else {{
                "panic".to_string()
            }};
            let mut err = BTreeMap::new();
            err.insert("name".to_string(), Val::Str("Panic".to_string()));
            err.insert("message".to_string(), Val::Str(msg));
            out.insert("kind".to_string(), Val::Str("throw".to_string()));
            out.insert("arguments".to_string(), final_args);
            out.insert("value".to_string(), Val::Obj(err));
        }}
    }}
    std::fs::write(&res_path, Val::Obj(out).to_json()).expect("write result");
}}
"""


def _execute_rust_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-rust-") as td:
        build_dir = Path(td)
        src_texts: list[str] = []
        if multifile:
            entry_rel = prepared["entryFile"]
            for rel, content in prepared["files"].items():
                src_texts.append(content)
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                if rel != entry_rel:
                    mod_pref = Path(rel).stem
                    out_src = (
                        instrument_rust_source(content, module_prefix=mod_pref)
                        if (instrument and rel.endswith(".rs") and not _skip_vendor_inst(prepared, rel))
                        else content
                    )
                    p.write_text(out_src, encoding="utf-8")
            entry_path = build_dir / entry_rel
            entry_src = prepared["files"][entry_rel]
        else:
            entry_src = prepared["source"]
            src_texts.append(entry_src)
            entry_path = build_dir / "main.rs"

        needs_host = _uses_host_rpc(src_texts, "rust")
        inst_entry = instrument_rust_source(entry_src) if instrument else entry_src

        prefix_parts: list[str] = ["#![allow(dead_code, unused_imports, unused_variables, unused_mut)]"]
        if instrument:
            prefix_parts.append(RUST_TRACE_MODULE)
        if needs_host or exec_kind == "function":
            prefix_parts.append(RUST_JSON_AND_HOST_MODULE)
        if needs_host:
            prefix_parts.append(RUST_HOST_MODULE)

        # In CLI mode with instrumentation, ensure loop buffer flushes on exit via Drop guard in main or shutdown
        full_entry = "\n".join(prefix_parts) + "\n" + inst_entry
        if exec_kind == "function":
            params = _parse_rust_entry_sig(entry_src, prepared["entry"])
            full_entry += "\n" + _build_rust_main_driver(prepared["entry"], params, instrumented=instrument)
        elif instrument:
            # Ensure loop trace flushes cleanly at end of main via a tiny Drop guard inside main
            full_entry = re.sub(
                r"(\bfn\s+main\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{)",
                r"\1 struct __TinkerFlush; impl Drop for __TinkerFlush { fn drop(&mut self) { crate::__tinker_trace::flush(); } } let _tinker_flush = __TinkerFlush;",
                full_entry,
                count=1,
            )

        entry_path.write_text(full_entry, encoding="utf-8")
        bin_path = build_dir / "prog"
        rustc_env = os.environ.copy()
        rustc_env.setdefault("CARGO_PKG_NAME", "vendor_crate")
        rustc_env.setdefault("CARGO_PKG_VERSION", "0.1.0")
        rustc_env.setdefault("CARGO_PKG_VERSION_MAJOR", "0")
        rustc_env.setdefault("CARGO_PKG_VERSION_MINOR", "1")
        rustc_env.setdefault("CARGO_PKG_VERSION_PATCH", "0")
        rustc_env.setdefault("CARGO_PKG_VERSION_PRE", "")
        comp = subprocess.run(
            ["rustc", "--edition=2021", "-C", "opt-level=0", "-C", "debuginfo=0", str(entry_path), "-o", str(bin_path)],
            cwd=str(build_dir),
            env=rustc_env,
            capture_output=True,
            text=True,
            timeout=max(20.0, timeout_s),
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"rustc failed (instrument={instrument}):\n{comp.stderr[:2500]}")

        cmd = [str(bin_path)]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        return _execute_compiled_runs(
            prepared,
            lang_label="Rust",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=needs_host,
            base_extra_env={"RUST_BACKTRACE": "0"},
        )


# ---------------------------------------------------------------------------
# C Compilation, Host Shim & Harness
# ---------------------------------------------------------------------------

C_HOST_HEADER = r"""
#ifndef TINKER_HOST_H
#define TINKER_HOST_H
#include <stdbool.h>
#include <stddef.h>

int host_env_get(const char *key, char *out, size_t cap);
int host_fs_read_text(const char *path, char *out, size_t cap);
int host_fs_write_text(const char *path, const char *text);
bool host_fs_exists(const char *path);
int host_kv_get(const char *key, char *out, size_t cap);
int host_kv_set(const char *key, const char *val);
int host_http_request(const char *method, const char *url, const char *body, char *out_body, size_t cap);
#endif
""".strip() + "\n"

C_HOST_RPC_IMPL = r"""
#define _POSIX_C_SOURCE 200809L
#include "host.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *__host_req = NULL;
static FILE *__host_resp = NULL;

static void __host_init(void) {
    if (__host_req) return;
    const char *wfd = getenv("TINKER_HOST_REQ_FD");
    const char *rfd = getenv("TINKER_HOST_RESP_FD");
    if (!wfd || !rfd) { fprintf(stderr, "Missing host RPC fds\n"); abort(); }
    __host_req = fdopen(atoi(wfd), "w");
    __host_resp = fdopen(atoi(rfd), "r");
}

static void __host_write_json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\\') fputs("\\\\", f);
        else if (*p == '"') fputs("\\\"", f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else if (*p == '\t') fputs("\\t", f);
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}

static const char *__host_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *__host_parse_json_str(const char *p, char *out, size_t cap) {
    p = __host_skip_ws(p);
    if (*p != '"') return NULL;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) {
            char e = *p++;
            if (e == 'n') c = '\n';
            else if (e == 'r') c = '\r';
            else if (e == 't') c = '\t';
            else c = e;
        }
        if (out && cap > 0 && n + 1 < cap) out[n++] = c;
    }
    if (out && cap > 0) out[n] = '\0';
    return (*p == '"') ? p + 1 : NULL;
}

static int __host_read_line(char *buf, size_t cap) {
    if (!fgets(buf, (int)cap, __host_resp)) return -1;
    return 0;
}

static int __host_extract_string_value(const char *line, char *out, size_t cap) {
    if (strstr(line, "\"status\":\"fulfilled\"") == NULL) return -1;
    const char *vp = strstr(line, "\"value\":");
    if (!vp) return -1;
    vp = __host_skip_ws(vp + 8);
    if (strncmp(vp, "null", 4) == 0) { if (out && cap > 0) out[0] = '\0'; return 0; }
    if (*vp == '"') {
        if (!__host_parse_json_str(vp, out, cap)) return -1;
        return 1;
    }
    return -1;
}

int host_env_get(const char *key, char *out, size_t cap) {
    __host_init();
    fputs("{\"op\":\"env.get\",\"args\":[", __host_req);
    __host_write_json_str(__host_req, key);
    fputs("]}\n", __host_req);
    fflush(__host_req);
    char buf[8192];
    if (__host_read_line(buf, sizeof(buf)) < 0) return -1;
    return __host_extract_string_value(buf, out, cap);
}

int host_fs_read_text(const char *path, char *out, size_t cap) {
    __host_init();
    fputs("{\"op\":\"fs.readText\",\"args\":[", __host_req);
    __host_write_json_str(__host_req, path);
    fputs("]}\n", __host_req);
    fflush(__host_req);
    char buf[16384];
    if (__host_read_line(buf, sizeof(buf)) < 0) return -1;
    return __host_extract_string_value(buf, out, cap);
}

int host_fs_write_text(const char *path, const char *text) {
    __host_init();
    fputs("{\"op\":\"fs.writeText\",\"args\":[", __host_req);
    __host_write_json_str(__host_req, path);
    fputc(',', __host_req);
    __host_write_json_str(__host_req, text);
    fputs("]}\n", __host_req);
    fflush(__host_req);
    char buf[4096];
    if (__host_read_line(buf, sizeof(buf)) < 0) return -1;
    return strstr(buf, "\"status\":\"fulfilled\"") ? 0 : -1;
}

bool host_fs_exists(const char *path) {
    __host_init();
    fputs("{\"op\":\"fs.exists\",\"args\":[", __host_req);
    __host_write_json_str(__host_req, path);
    fputs("]}\n", __host_req);
    fflush(__host_req);
    char buf[4096];
    if (__host_read_line(buf, sizeof(buf)) < 0) return false;
    return strstr(buf, "\"value\":true") != NULL;
}

int host_kv_get(const char *key, char *out, size_t cap) {
    __host_init();
    fputs("{\"op\":\"kv.get\",\"args\":[", __host_req);
    __host_write_json_str(__host_req, key);
    fputs("]}\n", __host_req);
    fflush(__host_req);
    char buf[8192];
    if (__host_read_line(buf, sizeof(buf)) < 0) return -1;
    return __host_extract_string_value(buf, out, cap);
}

int host_kv_set(const char *key, const char *val) {
    __host_init();
    fputs("{\"op\":\"kv.set\",\"args\":[", __host_req);
    __host_write_json_str(__host_req, key);
    fputc(',', __host_req);
    __host_write_json_str(__host_req, val);
    fputs("]}\n", __host_req);
    fflush(__host_req);
    char buf[4096];
    if (__host_read_line(buf, sizeof(buf)) < 0) return -1;
    return strstr(buf, "\"status\":\"fulfilled\"") ? 0 : -1;
}

int host_http_request(const char *method, const char *url, const char *body, char *out_body, size_t cap) {
    __host_init();
    fputs("{\"op\":\"http.request\",\"args\":[{\"method\":", __host_req);
    __host_write_json_str(__host_req, method);
    fputs(",\"url\":", __host_req);
    __host_write_json_str(__host_req, url);
    if (body && body[0] != '\0') {
        fputs(",\"body\":", __host_req);
        __host_write_json_str(__host_req, body);
    }
    fputs("}]}\n", __host_req);
    fflush(__host_req);
    char buf[16384];
    if (__host_read_line(buf, sizeof(buf)) < 0) return -1;
    if (strstr(buf, "\"status\":\"fulfilled\"") == NULL) return -1;
    int status = 200;
    const char *sp = strstr(buf, "\"status\":");
    if (sp) {
        const char *sp2 = strstr(sp + 9, "\"status\":");
        if (sp2) status = atoi(sp2 + 9);
    }
    const char *bp = strstr(buf, "\"body\":");
    if (bp && out_body && cap > 0) {
        bp = __host_skip_ws(bp + 7);
        if (*bp == '"') __host_parse_json_str(bp, out_body, cap);
        else out_body[0] = '\0';
    }
    return status;
}
""".strip() + "\n"


def _parse_c_entry_sig(source: str, entry: str, explicit_arg_types: list[str] | None, explicit_ret: str | None) -> tuple[list[str], str]:
    if explicit_arg_types is not None and explicit_ret is not None:
        return list(explicit_arg_types), explicit_ret
    pat = re.compile(
        r"(?:^|\n)\s*([A-Za-z_][A-Za-z0-9_\s*]*?)\s+" + re.escape(entry) + r"\s*\(([^)]*)\)\s*\{"
    )
    m = pat.search(source)
    if not m:
        raise ValueError(f"Could not parse C entry signature for `{entry}`")
    ret_type = explicit_ret or re.sub(r"\s+", " ", m.group(1)).strip()
    ret_type = re.sub(r"^(?:static|inline|extern)\s+", "", ret_type).strip()
    if explicit_arg_types is not None:
        return list(explicit_arg_types), ret_type
    params_raw = m.group(2).strip()
    if not params_raw or params_raw == "void":
        return [], ret_type
    arg_types: list[str] = []
    for p in params_raw.split(","):
        p = p.strip()
        # Strip trailing parameter identifier and optional []
        p_norm = re.sub(r"\s+", " ", p)
        if p_norm.endswith("[]"):
            m_arr = re.match(r"^(.+?)\s+[A-Za-z_][A-Za-z0-9_]*\[\]$", p_norm)
            if not m_arr:
                raise ValueError(f"Unparseable C param: {p!r}")
            arg_types.append(m_arr.group(1).strip() + "*")
        else:
            m_ptr = re.match(r"^(.+?\*+)\s*[A-Za-z_][A-Za-z0-9_]*$", p_norm)
            if m_ptr:
                arg_types.append(re.sub(r"\s*\*", "*", m_ptr.group(1).strip()))
            else:
                m_val = re.match(r"^(.+?)\s+[A-Za-z_][A-Za-z0-9_]*$", p_norm)
                if not m_val:
                    raise ValueError(f"Unparseable C param: {p!r}")
                arg_types.append(m_val.group(1).strip())
    return arg_types, ret_type


def _c_string_literal(s: str) -> str:
    esc = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{esc}"'


def _build_c_harness(
    entry: str,
    arg_types: list[str],
    ret_type: str,
    args: list[Any],
    *,
    has_header: bool = False,
) -> str:
    """Generate a deterministic typed C harness directly embedding the task's input args
    and emitting exact post-execution JSON (`kind`, mutated `arguments`, `value`)."""
    decls: list[str] = []
    call_exprs: list[str] = []
    serialize_args: list[str] = []

    # Forward declaration of entry function
    proto_params = ", ".join(arg_types) if arg_types else "void"
    proto = f"extern {ret_type} {entry}({proto_params});"

    if len(arg_types) != len(args):
        raise ValueError(f"C argument count mismatch: signature has {len(arg_types)}, args has {len(args)}")

    for i, (ty, val) in enumerate(zip(arg_types, args)):
        nt = re.sub(r"\s+", " ", ty).strip()
        if i > 0:
            serialize_args.append('    fputc(\',\', out);')
        if nt in ("int", "int32_t"):
            decls.append(f"    {nt} a{i} = (int32_t)({int(val)});")
            call_exprs.append(f"a{i}")
            serialize_args.append(f'    fprintf(out, "%d", (int)a{i});')
        elif nt in ("unsigned int", "uint32_t"):
            decls.append(f"    {nt} a{i} = (uint32_t)({int(val)}U);")
            call_exprs.append(f"a{i}")
            serialize_args.append(f'    fprintf(out, "%u", (unsigned int)a{i});')
        elif nt in ("int64_t", "long long"):
            decls.append(f"    {nt} a{i} = (int64_t)({int(val)}LL);")
            call_exprs.append(f"a{i}")
            serialize_args.append(f'    fprintf(out, "%lld", (long long)a{i});')
        elif nt in ("uint64_t", "unsigned long long", "size_t"):
            decls.append(f"    {nt} a{i} = ({nt})({int(val)}ULL);")
            call_exprs.append(f"a{i}")
            serialize_args.append(f'    fprintf(out, "%llu", (unsigned long long)a{i});')
        elif nt == "double":
            decls.append(f"    double a{i} = {repr(float(val))};")
            call_exprs.append(f"a{i}")
            serialize_args.append(f'    fprintf(out, "%.15g", a{i});')
        elif nt == "bool":
            decls.append(f"    bool a{i} = {'true' if val else 'false'};")
            call_exprs.append(f"a{i}")
            serialize_args.append(f'    fputs(a{i} ? "true" : "false", out);')
        elif nt in ("const char*", "const char *"):
            decls.append(f"    const char *a{i} = {_c_string_literal(str(val))};")
            call_exprs.append(f"a{i}")
            serialize_args.append(f"    __c_write_json_str(out, a{i});")
        elif nt in ("char*", "char *"):
            sval = str(val)
            cap = max(4096, len(sval.encode("utf-8")) * 4 + 256)
            decls.append(f"    char a{i}[{cap}];")
            decls.append(f"    memset(a{i}, 0, sizeof(a{i}));")
            decls.append(f"    strncpy(a{i}, {_c_string_literal(sval)}, sizeof(a{i}) - 1);")
            call_exprs.append(f"a{i}")
            serialize_args.append(f"    __c_write_json_str(out, a{i});")
        elif nt in ("int32_t*", "int*", "const int32_t*", "const int*"):
            items = [int(x) for x in val]
            n_items = len(items)
            init = ", ".join(str(x) for x in items) if items else "0"
            base_t = "int32_t" if "32" in nt else "int"
            decls.append(f"    {base_t} a{i}[{max(1, n_items)}] = {{{init}}};")
            decls.append(f"    int a{i}_len = {n_items};")
            call_exprs.append(f"a{i}")
            serialize_args.append(
                f'    fputc(\'[\', out); for (int k = 0; k < a{i}_len; k++) {{ if (k) fputc(\',\', out); fprintf(out, "%d", (int)a{i}[k]); }} fputc(\']\', out);'
            )
        elif nt in ("uint8_t*", "const uint8_t*"):
            items = [int(x) & 0xFF for x in val]
            n_items = len(items)
            init = ", ".join(str(x) for x in items) if items else "0"
            decls.append(f"    uint8_t a{i}[{max(1, n_items)}] = {{{init}}};")
            decls.append(f"    int a{i}_len = {n_items};")
            call_exprs.append(f"a{i}")
            serialize_args.append(
                f'    fputc(\'[\', out); for (int k = 0; k < a{i}_len; k++) {{ if (k) fputc(\',\', out); fprintf(out, "%u", (unsigned int)a{i}[k]); }} fputc(\']\', out);'
            )
        elif nt in ("uint32_t*", "const uint32_t*"):
            items = [int(x) & 0xFFFFFFFF for x in val]
            n_items = len(items)
            init = ", ".join(f"{x}U" for x in items) if items else "0U"
            decls.append(f"    uint32_t a{i}[{max(1, n_items)}] = {{{init}}};")
            decls.append(f"    int a{i}_len = {n_items};")
            call_exprs.append(f"a{i}")
            serialize_args.append(
                f'    fputc(\'[\', out); for (int k = 0; k < a{i}_len; k++) {{ if (k) fputc(\',\', out); fprintf(out, "%u", (unsigned int)a{i}[k]); }} fputc(\']\', out);'
            )
        else:
            raise ValueError(f"Unsupported C harness parameter type: {ty!r}")

    call_stmt = f"{entry}({', '.join(call_exprs)})"
    rt = re.sub(r"\s+", " ", ret_type).strip()
    if rt == "void":
        ret_exec = f"    {call_stmt};"
        ret_ser = '    fputs("null", out);'
    elif rt in ("int", "int32_t"):
        ret_exec = f"    {rt} ret = {call_stmt};"
        ret_ser = '    fprintf(out, "%d", (int)ret);'
    elif rt in ("unsigned int", "uint32_t"):
        ret_exec = f"    {rt} ret = {call_stmt};"
        ret_ser = '    fprintf(out, "%u", (unsigned int)ret);'
    elif rt in ("int64_t", "long long"):
        ret_exec = f"    {rt} ret = {call_stmt};"
        ret_ser = '    fprintf(out, "%lld", (long long)ret);'
    elif rt in ("uint64_t", "unsigned long long", "size_t"):
        ret_exec = f"    {rt} ret = {call_stmt};"
        ret_ser = '    fprintf(out, "%llu", (unsigned long long)ret);'
    elif rt == "double":
        ret_exec = f"    double ret = {call_stmt};"
        ret_ser = '    fprintf(out, "%.15g", ret);'
    elif rt == "bool":
        ret_exec = f"    bool ret = {call_stmt};"
        ret_ser = '    fputs(ret ? "true" : "false", out);'
    elif rt in ("const char*", "char*", "const char *", "char *"):
        ret_exec = f"    const char *ret = {call_stmt};"
        ret_ser = '    if (ret) __c_write_json_str(out, ret); else fputs("null", out);'
    else:
        raise ValueError(f"Unsupported C harness return type: {ret_type!r}")

    return f"""#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{proto}

static void __c_write_json_str(FILE *f, const char *s) {{
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {{
        if (*p == '\\\\') fputs("\\\\\\\\", f);
        else if (*p == '"') fputs("\\\\\\\"", f);
        else if (*p == '\\n') fputs("\\\\n", f);
        else if (*p == '\\r') fputs("\\\\r", f);
        else if (*p == '\\t') fputs("\\\\t", f);
        else if (*p < 0x20) fprintf(f, "\\\\u%04x", *p);
        else fputc(*p, f);
    }}
    fputc('"', f);
}}

int main(void) {{
{chr(10).join(decls)}
{ret_exec}
    const char *res_path = getenv("TINKER_RESULT_FILE");
    FILE *out = fopen(res_path, "w");
    if (!out) return 2;
    fputs("{{\\"kind\\":\\"return\\",\\"arguments\\":[", out);
{chr(10).join(serialize_args)}
    fputs("],\\"value\\":", out);
{ret_ser}
    fputs("}}", out);
    fclose(out);
    return 0;
}}
"""


def _execute_c_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-c-") as td:
        build_dir = Path(td)
        c_files: list[Path] = []
        src_texts: list[str] = []

        if instrument:
            (build_dir / "__tinker_trace.h").write_text(C_TRACE_HEADER, encoding="utf-8")

        if multifile:
            for rel, content in prepared["files"].items():
                src_texts.append(content)
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                out_src = instrument_c_source(content) if (instrument and rel.endswith(".c")) else content
                p.write_text(out_src, encoding="utf-8")
                if rel.endswith(".c"):
                    c_files.append(p)
        else:
            src_texts.append(prepared["source"])
            p = build_dir / "solution.c"
            out_src = instrument_c_source(prepared["source"]) if instrument else prepared["source"]
            p.write_text(out_src, encoding="utf-8")
            c_files.append(p)

        needs_host = _uses_host_rpc(src_texts, "c")
        if needs_host:
            (build_dir / "host.h").write_text(C_HOST_HEADER, encoding="utf-8")
            hp = build_dir / "__tinker_host_rpc.c"
            hp.write_text(C_HOST_RPC_IMPL, encoding="utf-8")
            c_files.append(hp)

        if exec_kind == "function":
            arg_types, ret_type = _parse_c_entry_sig(
                prepared["source"],
                prepared["entry"],
                prepared.get("argTypes"),
                prepared.get("returnType"),
            )
            harness_c = _build_c_harness(prepared["entry"], arg_types, ret_type, prepared["args"])
            hpath = build_dir / "__tinker_harness.c"
            hpath.write_text(harness_c, encoding="utf-8")
            c_files.append(hpath)

        bin_path = build_dir / "prog"
        c_inc_flags = [f"-I{build_dir}"]
        for sub in ("include", "src"):
            sp = build_dir / sub
            if sp.is_dir():
                c_inc_flags.append(f"-I{sp}")
        c_std_flag = "-std=gnu11" if _is_real_io_task(prepared) else "-std=c11"
        c_def_flags = ["-D_GNU_SOURCE"] if _is_real_io_task(prepared) else []
        comp = subprocess.run(
            ["gcc", c_std_flag, "-O1", *c_def_flags, *c_inc_flags, *[str(f) for f in c_files], "-lm", "-o", str(bin_path)],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            timeout=max(15.0, timeout_s),
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"gcc failed (instrument={instrument}):\n{comp.stderr[:2000]}")

        cmd = [str(bin_path)]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        return _execute_compiled_runs(
            prepared,
            lang_label="C",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=needs_host,
            needs_args_file=False,
            signal_as_throw=True,
        )


# ---------------------------------------------------------------------------
# C++20 Compilation, Host Shim & Harness (g++ -std=c++20 -O0)
# ---------------------------------------------------------------------------

CPP_HOST_HEADER = r"""
#ifndef TINKER_CPP_HOST_HPP
#define TINKER_CPP_HOST_HPP
#include <optional>
#include <string>

namespace host {
struct HttpResponse {
    int status;
    std::string body;
};

std::optional<std::string> env_get(const std::string &key);
std::optional<std::string> fs_read_text(const std::string &path);
void fs_write_text(const std::string &path, const std::string &text);
bool fs_exists(const std::string &path);
std::optional<std::string> kv_get(const std::string &key);
void kv_set(const std::string &key, const std::string &value);
HttpResponse http_request(const std::string &method, const std::string &url, const std::string &body = "");
HttpResponse http_get(const std::string &url);
} // namespace host
#endif
""".strip() + "\n"

CPP_HOST_RPC_IMPL = r"""
#define _POSIX_C_SOURCE 200809L
#include "host.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
std::FILE *g_req = nullptr;
std::FILE *g_resp = nullptr;

void init_rpc() {
    if (g_req) return;
    const char *wfd = std::getenv("TINKER_HOST_REQ_FD");
    const char *rfd = std::getenv("TINKER_HOST_RESP_FD");
    if (!wfd || !rfd) {
        throw std::runtime_error("Missing host RPC fds");
    }
    g_req = ::fdopen(std::atoi(wfd), "w");
    g_resp = ::fdopen(std::atoi(rfd), "r");
    if (!g_req || !g_resp) {
        throw std::runtime_error("Failed to open host RPC fds");
    }
}

void write_json_str(std::FILE *f, const std::string &s) {
    std::fputc('"', f);
    for (unsigned char c : s) {
        if (c == '\\') std::fputs("\\\\", f);
        else if (c == '"') std::fputs("\\\"", f);
        else if (c == '\n') std::fputs("\\n", f);
        else if (c == '\r') std::fputs("\\r", f);
        else if (c == '\t') std::fputs("\\t", f);
        else if (c < 0x20) std::fprintf(f, "\\u%04x", c);
        else std::fputc(c, f);
    }
    std::fputc('"', f);
}

std::string read_line() {
    std::string out;
    int ch;
    while ((ch = std::fgetc(g_resp)) != EOF) {
        if (ch == '\n') break;
        out.push_back(static_cast<char>(ch));
    }
    if (ch == EOF && out.empty()) {
        throw std::runtime_error("Host RPC closed");
    }
    return out;
}

size_t skip_ws(const std::string &s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return i;
}

std::pair<std::string, size_t> parse_json_str(const std::string &s, size_t i) {
    i = skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') {
        throw std::runtime_error("Expected JSON string in host response");
    }
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        char c = s[i++];
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == 'u' && i + 4 <= s.size()) {
                int code = std::stoi(s.substr(i, 4), nullptr, 16);
                out.push_back(static_cast<char>(code));
                i += 4;
            } else {
                out.push_back(e);
            }
        } else {
            out.push_back(c);
        }
    }
    if (i < s.size() && s[i] == '"') ++i;
    return {out, i};
}

void check_fulfilled(const std::string &line) {
    if (line.find("\"status\":\"fulfilled\"") == std::string::npos) {
        auto mp = line.find("\"message\":");
        if (mp != std::string::npos) {
            auto [msg, _] = parse_json_str(line, mp + 10);
            throw std::runtime_error(msg);
        }
        throw std::runtime_error("Host RPC rejected: " + line);
    }
}

std::optional<std::string> extract_opt_string(const std::string &line) {
    check_fulfilled(line);
    auto vp = line.find("\"value\":");
    if (vp == std::string::npos) return std::nullopt;
    size_t i = skip_ws(line, vp + 8);
    if (line.compare(i, 4, "null") == 0) return std::nullopt;
    if (i < line.size() && line[i] == '"') {
        return parse_json_str(line, i).first;
    }
    return std::nullopt;
}
} // namespace

namespace host {
std::optional<std::string> env_get(const std::string &key) {
    init_rpc();
    std::fputs("{\"op\":\"env.get\",\"args\":[", g_req);
    write_json_str(g_req, key);
    std::fputs("]}\n", g_req);
    std::fflush(g_req);
    return extract_opt_string(read_line());
}

std::optional<std::string> fs_read_text(const std::string &path) {
    init_rpc();
    std::fputs("{\"op\":\"fs.readText\",\"args\":[", g_req);
    write_json_str(g_req, path);
    std::fputs("]}\n", g_req);
    std::fflush(g_req);
    return extract_opt_string(read_line());
}

void fs_write_text(const std::string &path, const std::string &text) {
    init_rpc();
    std::fputs("{\"op\":\"fs.writeText\",\"args\":[", g_req);
    write_json_str(g_req, path);
    std::fputc(',', g_req);
    write_json_str(g_req, text);
    std::fputs("]}\n", g_req);
    std::fflush(g_req);
    check_fulfilled(read_line());
}

bool fs_exists(const std::string &path) {
    init_rpc();
    std::fputs("{\"op\":\"fs.exists\",\"args\":[", g_req);
    write_json_str(g_req, path);
    std::fputs("]}\n", g_req);
    std::fflush(g_req);
    std::string line = read_line();
    check_fulfilled(line);
    return line.find("\"value\":true") != std::string::npos;
}

std::optional<std::string> kv_get(const std::string &key) {
    init_rpc();
    std::fputs("{\"op\":\"kv.get\",\"args\":[", g_req);
    write_json_str(g_req, key);
    std::fputs("]}\n", g_req);
    std::fflush(g_req);
    return extract_opt_string(read_line());
}

void kv_set(const std::string &key, const std::string &value) {
    init_rpc();
    std::fputs("{\"op\":\"kv.set\",\"args\":[", g_req);
    write_json_str(g_req, key);
    std::fputc(',', g_req);
    write_json_str(g_req, value);
    std::fputs("]}\n", g_req);
    std::fflush(g_req);
    check_fulfilled(read_line());
}

HttpResponse http_request(const std::string &method, const std::string &url, const std::string &body) {
    init_rpc();
    std::fputs("{\"op\":\"http.request\",\"args\":[{\"method\":", g_req);
    write_json_str(g_req, method);
    std::fputs(",\"url\":", g_req);
    write_json_str(g_req, url);
    if (!body.empty()) {
        std::fputs(",\"body\":", g_req);
        write_json_str(g_req, body);
    }
    std::fputs("}]}\n", g_req);
    std::fflush(g_req);
    std::string line = read_line();
    check_fulfilled(line);
    int status = 200;
    auto sp1 = line.find("\"status\":");
    if (sp1 != std::string::npos) {
        auto sp2 = line.find("\"status\":", sp1 + 9);
        if (sp2 != std::string::npos) {
            status = std::atoi(line.c_str() + sp2 + 9);
        }
    }
    std::string resp_body;
    auto bp = line.find("\"body\":");
    if (bp != std::string::npos) {
        size_t i = skip_ws(line, bp + 7);
        if (i < line.size() && line[i] == '"') {
            resp_body = parse_json_str(line, i).first;
        }
    }
    return HttpResponse{status, resp_body};
}

HttpResponse http_get(const std::string &url) {
    return http_request("GET", url, "");
}
} // namespace host
""".strip() + "\n"


def _split_cpp_params(params_raw: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    angle = 0
    paren = 0
    for ch in params_raw:
        if ch == "<":
            angle += 1
        elif ch == ">":
            angle = max(0, angle - 1)
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "," and angle == 0 and paren == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_cpp_type(ty: str) -> str:
    s = re.sub(r"\s+", " ", ty).strip()
    s = re.sub(r"\s*<\s*", "<", s)
    s = re.sub(r"\s*>\s*", ">", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*&\s*", "&", s)
    s = re.sub(r"\s*\*\s*", "*", s)
    s = re.sub(r"\s*::\s*", "::", s)
    return s


def _parse_cpp_entry_sig(
    source: str,
    entry: str,
    explicit_arg_types: list[str] | None,
    explicit_ret: str | None,
) -> tuple[list[str], str]:
    if explicit_arg_types is not None and explicit_ret is not None:
        return [_normalize_cpp_type(t) for t in explicit_arg_types], _normalize_cpp_type(explicit_ret)
    pat = re.compile(
        r"(?:^|\n)\s*([A-Za-z_][A-Za-z0-9_:<>,\s*&]*?)\s+" + re.escape(entry) + r"\s*\(([^)]*)\)\s*\{"
    )
    m = pat.search(source)
    if not m:
        raise ValueError(f"Could not parse C++ entry signature for `{entry}`")
    ret_raw = explicit_ret or re.sub(r"\s+", " ", m.group(1)).strip()
    ret_raw = re.sub(r"^(?:(?:static|inline|extern|virtual|constexpr)\s+)+", "", ret_raw).strip()
    ret_type = _normalize_cpp_type(ret_raw)
    if explicit_arg_types is not None:
        return [_normalize_cpp_type(t) for t in explicit_arg_types], ret_type
    params_raw = m.group(2).strip()
    if not params_raw or params_raw == "void":
        return [], ret_type
    arg_types: list[str] = []
    for p in _split_cpp_params(params_raw):
        # Strip default value `= ...` if present
        p_no_def = p.split("=", 1)[0].strip()
        p_norm = re.sub(r"\s+", " ", p_no_def)
        # Strip trailing parameter name after type (including `&name` / `*name`)
        m_param = re.match(r"^(.+?[\s&*]+)[A-Za-z_][A-Za-z0-9_]*$", p_norm)
        if not m_param:
            raise ValueError(f"Unparseable C++ param: {p!r}")
        arg_types.append(_normalize_cpp_type(m_param.group(1)))
    return arg_types, ret_type


def _cpp_literal_for_type(base_ty: str, val: Any) -> str:
    if base_ty in ("int", "int32_t"):
        return f"static_cast<{base_ty}>({int(val)})"
    if base_ty in ("unsigned int", "uint32_t"):
        return f"static_cast<{base_ty}>({int(val)}U)"
    if base_ty in ("int64_t", "long long"):
        return f"static_cast<{base_ty}>({int(val)}LL)"
    if base_ty in ("uint64_t", "unsigned long long", "size_t"):
        return f"static_cast<{base_ty}>({int(val)}ULL)"
    if base_ty == "double":
        return repr(float(val))
    if base_ty == "bool":
        return "true" if val else "false"
    if base_ty == "char":
        ch = str(val)[0] if str(val) else "\0"
        return f"static_cast<char>({ord(ch)})"
    if base_ty in ("std::string", "std::string_view"):
        return f"std::string({_c_string_literal(str(val))})"
    if base_ty == "const char*":
        return _c_string_literal(str(val))
    if base_ty.startswith("std::vector<") and base_ty.endswith(">"):
        inner = base_ty[len("std::vector<") : -1].strip()
        elems = ", ".join(_cpp_literal_for_type(inner, x) for x in val)
        return f"{base_ty}{{{elems}}}"
    if base_ty.startswith("std::map<std::string, ") and base_ty.endswith(">"):
        vty = base_ty[len("std::map<std::string, ") : -1].strip()
        pairs = ", ".join(f"{{{_c_string_literal(str(k))}, {_cpp_literal_for_type(vty, v)}}}" for k, v in sorted(val.items()))
        return f"{base_ty}{{{pairs}}}"
    if base_ty.startswith("std::optional<") and base_ty.endswith(">"):
        if val is None:
            return "std::nullopt"
        inner = base_ty[len("std::optional<") : -1].strip()
        return f"{base_ty}({_cpp_literal_for_type(inner, val)})"
    raise ValueError(f"Unsupported C++ harness value type: {base_ty!r}")


def _build_cpp_harness(
    entry: str,
    arg_types: list[str],
    ret_type: str,
    args: list[Any],
) -> str:
    """Generate a deterministic typed C++20 harness embedding task args, capturing exceptions
    and in-place reference/pointer mutations, and emitting JSON to TINKER_RESULT_FILE."""
    if len(arg_types) != len(args):
        raise ValueError(f"C++ argument count mismatch: signature has {len(arg_types)}, args has {len(args)}")

    proto_params = ", ".join(arg_types) if arg_types else ""
    proto = f"extern {ret_type} {entry}({proto_params});"

    decls: list[str] = []
    call_exprs: list[str] = []
    ser_args: list[str] = []

    for i, (ty, val) in enumerate(zip(arg_types, args)):
        nt = _normalize_cpp_type(ty)
        if i > 0:
            ser_args.append("    std::fputc(',', out);")
        # Strip leading const and trailing & for storage variable type
        is_const = nt.startswith("const ")
        inner = nt[len("const ") :].strip() if is_const else nt
        is_ref = inner.endswith("&")
        if is_ref:
            inner = inner[:-1].strip()

        if nt in ("int*", "int32_t*", "const int*", "const int32_t*"):
            elem_t = "int32_t" if "32" in nt else "int"
            if isinstance(val, list):
                lit = _cpp_literal_for_type(f"std::vector<{elem_t}>", val)
                decls.append(f"    std::vector<{elem_t}> a{i} = {lit};")
                call_exprs.append(f"a{i}.data()")
                ser_args.append(f"    __cpp_write_json(out, a{i});")
            else:
                decls.append(f"    {elem_t} a{i} = static_cast<{elem_t}>({int(val)});")
                call_exprs.append(f"&a{i}")
                ser_args.append(f"    __cpp_write_json(out, a{i});")
        elif nt == "const char*":
            decls.append(f"    std::string a{i}_str = {_c_string_literal(str(val))};")
            call_exprs.append(f"a{i}_str.c_str()")
            ser_args.append(f"    __cpp_write_json(out, a{i}_str);")
        elif inner == "std::string_view":
            decls.append(f"    std::string a{i} = {_c_string_literal(str(val))};")
            call_exprs.append(f"std::string_view(a{i})")
            ser_args.append(f"    __cpp_write_json(out, a{i});")
        else:
            lit = _cpp_literal_for_type(inner, val)
            decls.append(f"    {inner} a{i} = {lit};")
            call_exprs.append(f"a{i}")
            ser_args.append(f"    __cpp_write_json(out, a{i});")

    call_stmt = f"{entry}({', '.join(call_exprs)})"
    rt = _normalize_cpp_type(ret_type)
    if rt == "void":
        ret_exec = f"        {call_stmt};"
        ret_ser = '        std::fputs("null", out);'
    else:
        ret_exec = f"        auto ret = {call_stmt};"
        ret_ser = "        __cpp_write_json(out, ret);"

    ser_args_code = "\n".join("    " + line for line in ser_args)

    return f"""#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <algorithm>

{proto}

namespace {{
void __cpp_write_json_str(std::FILE *f, std::string_view s) {{
    std::fputc('"', f);
    for (unsigned char c : s) {{
        if (c == '\\\\') std::fputs("\\\\\\\\", f);
        else if (c == '"') std::fputs("\\\\\\\"", f);
        else if (c == '\\n') std::fputs("\\\\n", f);
        else if (c == '\\r') std::fputs("\\\\r", f);
        else if (c == '\\t') std::fputs("\\\\t", f);
        else if (c < 0x20) std::fprintf(f, "\\\\u%04x", c);
        else std::fputc(c, f);
    }}
    std::fputc('"', f);
}}

void __cpp_write_json(std::FILE *f, bool v) {{ std::fputs(v ? "true" : "false", f); }}
void __cpp_write_json(std::FILE *f, int v) {{ std::fprintf(f, "%d", v); }}
void __cpp_write_json(std::FILE *f, unsigned int v) {{ std::fprintf(f, "%u", v); }}
void __cpp_write_json(std::FILE *f, long v) {{ std::fprintf(f, "%ld", v); }}
void __cpp_write_json(std::FILE *f, unsigned long v) {{ std::fprintf(f, "%lu", v); }}
void __cpp_write_json(std::FILE *f, long long v) {{ std::fprintf(f, "%lld", v); }}
void __cpp_write_json(std::FILE *f, unsigned long long v) {{ std::fprintf(f, "%llu", v); }}
void __cpp_write_json(std::FILE *f, char v) {{ std::string s(1, v); __cpp_write_json_str(f, s); }}
void __cpp_write_json(std::FILE *f, double v) {{
    if (std::isnan(v) || std::isinf(v)) {{ std::fputs("null", f); return; }}
    if (v == 0.0) v = 0.0;
    std::fprintf(f, "%.15g", v);
}}
void __cpp_write_json(std::FILE *f, const std::string &s) {{ __cpp_write_json_str(f, s); }}
void __cpp_write_json(std::FILE *f, std::string_view s) {{ __cpp_write_json_str(f, s); }}
void __cpp_write_json(std::FILE *f, const char *s) {{
    if (!s) std::fputs("null", f);
    else __cpp_write_json_str(f, s);
}}

template <typename T>
void __cpp_write_json(std::FILE *f, const std::optional<T> &opt);
template <typename A, typename B>
void __cpp_write_json(std::FILE *f, const std::pair<A, B> &p);
template <typename T>
void __cpp_write_json(std::FILE *f, const std::vector<T> &v);
template <typename V>
void __cpp_write_json(std::FILE *f, const std::map<std::string, V> &m);
template <typename V>
void __cpp_write_json(std::FILE *f, const std::unordered_map<std::string, V> &m);

template <typename T>
void __cpp_write_json(std::FILE *f, const std::optional<T> &opt) {{
    if (!opt.has_value()) std::fputs("null", f);
    else __cpp_write_json(f, *opt);
}}

template <typename A, typename B>
void __cpp_write_json(std::FILE *f, const std::pair<A, B> &p) {{
    std::fputc('[', f);
    __cpp_write_json(f, p.first);
    std::fputc(',', f);
    __cpp_write_json(f, p.second);
    std::fputc(']', f);
}}

template <typename T>
void __cpp_write_json(std::FILE *f, const std::vector<T> &v) {{
    std::fputc('[', f);
    for (size_t i = 0; i < v.size(); ++i) {{
        if (i > 0) std::fputc(',', f);
        if constexpr (std::is_same_v<T, bool>) {{
            bool b = v[i];
            __cpp_write_json(f, b);
        }} else {{
            __cpp_write_json(f, v[i]);
        }}
    }}
    std::fputc(']', f);
}}

template <typename V>
void __cpp_write_json(std::FILE *f, const std::map<std::string, V> &m) {{
    std::fputc('{{', f);
    bool first = true;
    for (const auto &[k, val] : m) {{
        if (!first) std::fputc(',', f);
        first = false;
        __cpp_write_json_str(f, k);
        std::fputc(':', f);
        __cpp_write_json(f, val);
    }}
    std::fputc('}}', f);
}}

template <typename V>
void __cpp_write_json(std::FILE *f, const std::unordered_map<std::string, V> &m) {{
    std::vector<std::string> keys;
    keys.reserve(m.size());
    for (const auto &[k, _] : m) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    std::fputc('{{', f);
    for (size_t i = 0; i < keys.size(); ++i) {{
        if (i > 0) std::fputc(',', f);
        __cpp_write_json_str(f, keys[i]);
        std::fputc(':', f);
        __cpp_write_json(f, m.at(keys[i]));
    }}
    std::fputc('}}', f);
}}
}} // namespace

int main() {{
{chr(10).join(decls)}
    const char *res_path = std::getenv("TINKER_RESULT_FILE");
    std::FILE *out = std::fopen(res_path, "w");
    if (!out) return 2;
    auto write_throw = [&](const char *name, const char *msg) {{
        std::fputs("{{\\"kind\\":\\"throw\\",\\"arguments\\":[", out);
{ser_args_code}
        std::fputs("],\\"value\\":{{\\"name\\":", out);
        __cpp_write_json_str(out, name);
        std::fputs(",\\"message\\":", out);
        __cpp_write_json_str(out, msg ? msg : "");
        std::fputs("}}}}", out);
        std::fclose(out);
    }};
    try {{
{ret_exec}
        std::fputs("{{\\"kind\\":\\"return\\",\\"arguments\\":[", out);
{ser_args_code}
        std::fputs("],\\"value\\":", out);
{ret_ser}
        std::fputs("}}", out);
        std::fclose(out);
        return 0;
    }} catch (const std::invalid_argument &e) {{
        write_throw("std::invalid_argument", e.what());
    }} catch (const std::out_of_range &e) {{
        write_throw("std::out_of_range", e.what());
    }} catch (const std::domain_error &e) {{
        write_throw("std::domain_error", e.what());
    }} catch (const std::length_error &e) {{
        write_throw("std::length_error", e.what());
    }} catch (const std::logic_error &e) {{
        write_throw("std::logic_error", e.what());
    }} catch (const std::overflow_error &e) {{
        write_throw("std::overflow_error", e.what());
    }} catch (const std::underflow_error &e) {{
        write_throw("std::underflow_error", e.what());
    }} catch (const std::range_error &e) {{
        write_throw("std::range_error", e.what());
    }} catch (const std::runtime_error &e) {{
        write_throw("std::runtime_error", e.what());
    }} catch (const std::bad_variant_access &e) {{
        write_throw("std::bad_variant_access", e.what());
    }} catch (const std::bad_optional_access &e) {{
        write_throw("std::bad_optional_access", e.what());
    }} catch (const std::exception &e) {{
        write_throw("std::exception", e.what());
    }} catch (...) {{
        write_throw("unknown_exception", "uncaught non-std::exception");
    }}
    return 0;
}}
"""


def _execute_cpp_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-cpp-") as td:
        build_dir = Path(td)
        cpp_files: list[Path] = []
        src_texts: list[str] = []

        if instrument:
            (build_dir / "__tinker_trace.hpp").write_text(CPP_TRACE_HEADER, encoding="utf-8")

        if multifile:
            for rel, content in prepared["files"].items():
                src_texts.append(content)
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                is_cpp_unit = rel.endswith((".cpp", ".cc", ".cxx"))
                is_cpp_hdr = rel.endswith((".hpp", ".hh", ".hxx"))
                skip_vendor = _skip_vendor_inst(prepared, rel)
                out_src = (
                    instrument_cpp_source(content)
                    if (instrument and not skip_vendor and (is_cpp_unit or is_cpp_hdr))
                    else content
                )
                p.write_text(out_src, encoding="utf-8")
                if is_cpp_unit:
                    cpp_files.append(p)
        else:
            src_texts.append(prepared["source"])
            p = build_dir / "solution.cpp"
            out_src = instrument_cpp_source(prepared["source"]) if instrument else prepared["source"]
            p.write_text(out_src, encoding="utf-8")
            cpp_files.append(p)

        needs_host = _uses_host_rpc(src_texts, "cpp")
        if needs_host:
            (build_dir / "host.hpp").write_text(CPP_HOST_HEADER, encoding="utf-8")
            hp = build_dir / "__tinker_host_rpc.cpp"
            hp.write_text(CPP_HOST_RPC_IMPL, encoding="utf-8")
            cpp_files.append(hp)

        if exec_kind == "function":
            arg_types, ret_type = _parse_cpp_entry_sig(
                prepared["source"],
                prepared["entry"],
                prepared.get("argTypes"),
                prepared.get("returnType"),
            )
            harness_cpp = _build_cpp_harness(prepared["entry"], arg_types, ret_type, prepared["args"])
            hpath = build_dir / "__tinker_harness.cpp"
            hpath.write_text(harness_cpp, encoding="utf-8")
            cpp_files.append(hpath)

        bin_path = build_dir / "prog"
        cpp_inc_flags = [f"-I{build_dir}"]
        for sub in ("include", "src", "vendor", "vendor/include", "single_include", "third_party"):
            sp = build_dir / sub
            if sp.is_dir():
                cpp_inc_flags.append(f"-I{sp}")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O0", *cpp_inc_flags, *[str(f) for f in cpp_files], "-lm", "-o", str(bin_path)],
            cwd=str(build_dir),
            capture_output=True,
            text=True,
            timeout=max(20.0, timeout_s),
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"g++ failed (instrument={instrument}):\n{comp.stderr[:2500]}")

        cmd = [str(bin_path)]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        return _execute_compiled_runs(
            prepared,
            lang_label="C++",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=needs_host,
            needs_args_file=False,
            signal_as_throw=True,
        )


# ---------------------------------------------------------------------------
# Bash / Shell + AWK + jq Deterministic Sandbox Execution & Tracer
# ---------------------------------------------------------------------------

def _safe_sandbox_rel_path(raw: str) -> str:
    p = raw.strip().replace("\\", "/")
    _demand(
        len(p) > 0 and not p.startswith("/") and "\x00" not in p,
        f"Bash sandbox path must be a safe relative path, got {raw!r}",
    )
    parts = [part for part in p.split("/") if part not in ("", ".")]
    _demand(bool(parts) and all(part != ".." for part in parts), f"Invalid sandbox path: {raw!r}")
    return "/".join(parts)


def _snapshot_sandbox_fs(sandbox_dir: Path, ignore_rel_paths: set[str]) -> dict[str, str]:
    snap: dict[str, str] = {}
    for root, dirs, files in os.walk(sandbox_dir):
        dirs.sort()
        for fname in sorted(files):
            full = Path(root) / fname
            if full.is_symlink():
                continue
            rel = full.relative_to(sandbox_dir).as_posix()
            if rel in ignore_rel_paths:
                continue
            snap[rel] = _decode_snapshot_bytes(full.read_bytes())
    return snap


def _execute_bash_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    world_mode = prepared["worldMode"]
    real_io = _is_real_io_task(prepared)
    init_world = prepared.get("initialWorld") or {}
    init_fs_raw = init_world.get("fs") or {}
    init_env = {str(k): str(v) for k, v in (init_world.get("env") or {}).items()}
    init_fs = {_safe_sandbox_rel_path(k): str(v) for k, v in init_fs_raw.items()}
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")

    with tempfile.TemporaryDirectory(prefix="tinker-bash-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        trace_env_path = meta_dir / "__tinker_trace_env.sh"
        if instrument:
            trace_env_path.write_text(BASH_TRACE_ENV_SCRIPT, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            trace_file = (meta_dir / f"trace_{run_idx}.tsv") if instrument else None
            if trace_file is not None and trace_file.exists():
                trace_file.unlink()

            if real_io:
                with _RealIoRunContext(
                    prepared,
                    root_dir=root_dir,
                    run_idx=run_idx,
                    extra_env={},
                    trace_file=trace_file,
                    instrument=instrument,
                ) as io_ctx:
                    script_rel_paths: set[str] = set()
                    if multifile:
                        for rel, content in prepared["files"].items():
                            norm_rel = _safe_sandbox_rel_path(rel)
                            script_rel_paths.add(norm_rel)
                            sp = io_ctx.sandbox_dir / norm_rel
                            sp.parent.mkdir(parents=True, exist_ok=True)
                            sp.write_text(content, encoding="utf-8")
                        entry_script = io_ctx.sandbox_dir / _safe_sandbox_rel_path(prepared["entryFile"])
                    else:
                        entry_script = meta_dir / "script.sh"
                        entry_script.write_text(prepared["source"], encoding="utf-8")
                    io_ctx.add_ignore_paths(script_rel_paths)

                    trace_fd: int | None = None
                    pass_fds: tuple[int, ...] = ()
                    run_env = dict(io_ctx.run_env)
                    if instrument and trace_file is not None:
                        trace_fd = os.open(str(trace_file), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                        pass_fds = (trace_fd,)
                        run_env["TINKER_TRACE_FD"] = str(trace_fd)
                        run_env["BASH_ENV"] = str(trace_env_path)

                    run_cmd = io_ctx.wrap_cmd(["bash", str(entry_script), *argv])
                    try:
                        proc = _run_binary_clean_env(
                            run_cmd,
                            cwd=io_ctx.sandbox_dir,
                            stdin_text=stdin_text,
                            timeout_s=timeout_s,
                            env=run_env,
                            pass_fds=pass_fds,
                        )
                    finally:
                        if trace_fd is not None:
                            os.close(trace_fd)

                    outcome: dict[str, Any] = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": io_ctx.normalize_text(proc.stdout),
                        "stderr": io_ctx.normalize_text(proc.stderr),
                    }
                    raw_tsv = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                    trace_jsonl = parse_bash_raw_trace_to_jsonl(raw_tsv) if instrument else ""
                    cur = io_ctx.finalize(outcome=outcome, raw_trace=trace_jsonl)
            else:
                sandbox_dir = root_dir / f"work_{run_idx}"
                tmp_dir = root_dir / f"tmp_{run_idx}"
                sandbox_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir.mkdir(parents=True, exist_ok=True)

                script_rel_paths = set()
                if multifile:
                    for rel, content in prepared["files"].items():
                        norm_rel = _safe_sandbox_rel_path(rel)
                        script_rel_paths.add(norm_rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        sp.write_text(content, encoding="utf-8")
                    entry_script = sandbox_dir / _safe_sandbox_rel_path(prepared["entryFile"])
                else:
                    entry_script = meta_dir / "script.sh"
                    entry_script.write_text(prepared["source"], encoding="utf-8")

                # Materialize initialWorld.fs into isolated sandbox
                for rel, content in init_fs.items():
                    fp = sandbox_dir / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(content, encoding="utf-8")

                env: dict[str, str] = {
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "LC_ALL": "C",
                    "LANG": "C",
                    "TZ": "UTC",
                    "HOME": str(sandbox_dir),
                    "TMPDIR": str(tmp_dir),
                }
                env.update(init_env)

                trace_fd = None
                pass_fds = ()
                if instrument and trace_file is not None:
                    trace_fd = os.open(str(trace_file), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                    pass_fds = (trace_fd,)
                    env["TINKER_TRACE_FD"] = str(trace_fd)
                    env["BASH_ENV"] = str(trace_env_path)

                try:
                    proc = _run_binary_clean_env(
                        ["bash", str(entry_script), *argv],
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        env=env,
                        pass_fds=pass_fds,
                        label="Bash",
                    )
                finally:
                    if trace_fd is not None:
                        os.close(trace_fd)

                final_fs = _snapshot_sandbox_fs(sandbox_dir, script_rel_paths)
                outcome = {
                    "kind": "cli",
                    "exitCode": int(proc.returncode),
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                }

                raw_tsv = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                trace_jsonl = parse_bash_raw_trace_to_jsonl(raw_tsv) if instrument else ""

                effects: list[dict[str, Any]] = []
                recorded_calls: list[dict[str, Any]] = []
                final_world: dict[str, Any] | None = None

                if world_mode == "stateful":
                    call_seq = 0

                    def _rec_world_call(op: str, c_args: list[Any], c_val: Any) -> None:
                        nonlocal call_seq
                        cid = call_seq
                        call_seq += 1
                        ag = describe_graph(c_args)
                        effects.append({"kind": "dispatch", "call": cid, "operation": op, "arguments": ag})
                        effects.append({
                            "kind": "settlement",
                            "call": cid,
                            "operation": op,
                            "status": "fulfilled",
                            "result": describe_graph([c_val], allow_exceptions=True),
                        })
                        recorded_calls.append({
                            "operation": op,
                            "arguments": copy.deepcopy(c_args),
                            "argumentGraph": ag,
                            "status": "fulfilled",
                            "result": copy.deepcopy(c_val),
                        })

                    num_reads = 0
                    for ek in sorted(init_env.keys()):
                        _rec_world_call("env.get", [ek], init_env[ek])
                        num_reads += 1
                    for fp_rel in sorted(init_fs.keys()):
                        _rec_world_call("fs.readText", [fp_rel], init_fs[fp_rel])
                        num_reads += 1

                    for fp_rel in sorted(final_fs.keys()):
                        if final_fs[fp_rel] != init_fs.get(fp_rel):
                            _rec_world_call("fs.writeText", [fp_rel, final_fs[fp_rel]], None)
                    for fp_rel in sorted(init_fs.keys()):
                        if fp_rel not in final_fs:
                            _rec_world_call("fs.unlink", [fp_rel], None)

                    final_world = {"fs": dict(final_fs)}
                    if init_env:
                        final_world["env"] = dict(init_env)

                    # Strictly causal turn partitioning: keep pre-read bucket(s) empty so
                    # identical-prompt pairs never leak post-read trace lines before tool observations!
                    if instrument and num_reads > 0:
                        prefix_splits = '{"ev":"turn_split"}\n' * num_reads
                        num_writes = len(recorded_calls) - num_reads
                        suffix_splits = '{"ev":"turn_split"}\n' * num_writes
                        trace_jsonl = prefix_splits + trace_jsonl + suffix_splits

                cur = {
                    "outcome": outcome,
                    "effects": effects,
                    "recordedCalls": recorded_calls,
                    "finalWorld": final_world,
                    "rawTrace": trace_jsonl,
                }
            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic Bash outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic Bash effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic Bash world across 2x runs")
        assert first_res is not None
        return first_res


# ---------------------------------------------------------------------------
# Perl Native Execution, Host RPC Shim (`Host.pm`) & DB::DB Semantic Tracer
# ---------------------------------------------------------------------------

PERL_HOST_PM = r"""
package Host;
use strict;
use warnings;
use IO::Handle;
use JSON::PP ();

my $JSON = JSON::PP->new->utf8->allow_nonref->canonical(1);
my ($REQ_FH, $RESP_FH);

sub _init {
    return if defined $REQ_FH;
    my $rfd = $ENV{TINKER_HOST_REQ_FD};
    my $pfd = $ENV{TINKER_HOST_RESP_FD};
    die "Host RPC file descriptors not configured" unless defined $rfd && defined $pfd;
    open($REQ_FH, ">&=", int($rfd)) or die "Host RPC req fdopen failed: $!";
    open($RESP_FH, "<&=", int($pfd)) or die "Host RPC resp fdopen failed: $!";
    $REQ_FH->autoflush(1);
}

sub _rpc {
    my ($op, $args) = @_;
    _init();
    if (defined &DB::tinker_flush_loop) {
        DB::tinker_flush_loop();
    }
    my $payload = $JSON->encode({ op => $op, args => $args }) . "\n";
    print {$REQ_FH} $payload or die "Host RPC write failed: $!";
    my $line;
    {
        local $/ = "\n";
        $line = <$RESP_FH>;
    }
    die "Host RPC closed unexpectedly" unless defined $line;
    my $resp = $JSON->decode($line);
    if (($resp->{status} // "") eq "rejected") {
        my $v = $resp->{value};
        my $msg = ref($v) eq "HASH" ? ($v->{message} // $v->{name} // "Host RPC rejected") : (defined($v) ? "$v" : "Host RPC rejected");
        die "$msg\n";
    }
    return $resp->{value};
}

sub env_get {
    my ($key) = @_;
    return _rpc("env.get", ["$key"]);
}

sub fs_read_text {
    my ($path) = @_;
    return _rpc("fs.readText", ["$path"]);
}

sub fs_write_text {
    my ($path, $text) = @_;
    return _rpc("fs.writeText", ["$path", "$text"]);
}

sub fs_exists {
    my ($path) = @_;
    my $v = _rpc("fs.exists", ["$path"]);
    return $v ? 1 : 0;
}

sub kv_get {
    my ($key) = @_;
    return _rpc("kv.get", ["$key"]);
}

sub kv_set {
    my ($key, $val) = @_;
    return _rpc("kv.set", ["$key", $val]);
}

sub http_request {
    my ($method, $url, $body) = @_;
    my %req = (method => "$method", url => "$url");
    $req{body} = "$body" if defined $body;
    return _rpc("http.request", [\%req]);
}

sub http_get {
    my ($url) = @_;
    return http_request("GET", $url);
}

1;
""".strip() + "\n"


PERL_FUNCTION_HARNESS = r"""
use strict;
use warnings;
use JSON::PP ();

my $JSON = JSON::PP->new->utf8->allow_nonref->canonical(1);
my $entry_file = $ENV{TINKER_PERL_ENTRY_FILE} or die "Missing TINKER_PERL_ENTRY_FILE";
my $entry_sub = $ENV{TINKER_PERL_ENTRY_SUB} || "run";
my $args_file = $ENV{TINKER_PERL_ARGS_FILE} or die "Missing TINKER_PERL_ARGS_FILE";
my $res_file = $ENV{TINKER_PERL_RESULT_FILE} or die "Missing TINKER_PERL_RESULT_FILE";

if (defined $ENV{TINKER_HOST_REQ_FD} && length $ENV{TINKER_HOST_REQ_FD}) {
    require Host;
}

open(my $afh, "<:raw", $args_file) or die "Cannot read args file: $!";
my $args_raw;
{
    local $/;
    $args_raw = <$afh>;
}
close($afh);
my $args_ref = $JSON->decode($args_raw);
die "Decoded args must be ARRAY" unless ref($args_ref) eq "ARRAY";

my $load_ok = do $entry_file;
if (!defined $load_ok) {
    die $@ if $@;
    die "Cannot load $entry_file: $!" if $!;
}

my $full_sub = ($entry_sub =~ /::/) ? $entry_sub : "main::$entry_sub";
my $fn;
{
    no strict "refs";
    $fn = \&{$full_sub};
}
die "Entry subroutine '$full_sub' not defined" unless defined(&{$fn});

my $res = eval { $fn->(@$args_ref) };
my $err = $@;

my $out;
if (defined $err && $err ne "") {
    my $msg = ref($err) ? (eval { "$err" } || ref($err)) : "$err";
    $msg =~ s/\s+at\s+\S+\s+line\s+\d+\.?\s*$//;
    $msg =~ s/\r?\n$//;
    $out = {
        kind => "throw",
        arguments => $args_ref,
        value => { name => "PerlError", message => $msg },
    };
} else {
    $out = {
        kind => "return",
        arguments => $args_ref,
        value => $res,
    };
}

open(my $rfh, ">:raw", $res_file) or die "Cannot write result file: $!";
syswrite($rfh, $JSON->encode($out));
close($rfh);
""".strip() + "\n"


def _execute_perl_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    execution_kind = prepared["executionKind"]
    world_mode = prepared["worldMode"]
    real_io = _is_real_io_task(prepared)
    sources = list(prepared["files"].values()) if multifile else [prepared["source"]]
    uses_rpc = _uses_host_rpc(sources, "perl")
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")

    # Use distinct Perl hash seeds across 2x runs to prove hash-order determinism
    hash_seeds = ("0x11111111", "0x22222222")

    with tempfile.TemporaryDirectory(prefix="tinker-perl-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        if uses_rpc:
            (meta_dir / "Host.pm").write_text(PERL_HOST_PM, encoding="utf-8")
        if instrument:
            devel_dir = meta_dir / "Devel"
            devel_dir.mkdir(parents=True, exist_ok=True)
            (devel_dir / "TinkerTrace.pm").write_text(PERL_TRACE_MODULE, encoding="utf-8")

        harness_path = meta_dir / "__tinker_perl_harness.pl"
        if execution_kind == "function":
            harness_path.write_text(PERL_FUNCTION_HARNESS, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            trace_file = (meta_dir / f"trace_{run_idx}.jsonl") if instrument else None
            if trace_file is not None and trace_file.exists():
                trace_file.unlink()

            extra_env: dict[str, str] = {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
                "PERL_HASH_SEED": hash_seeds[run_idx % len(hash_seeds)],
                "PERL_PERTURB_KEYS": "0",
            }
            if trace_file is not None:
                extra_env["TINKER_TRACE_FILE"] = str(trace_file)

            if real_io:
                with _RealIoRunContext(
                    prepared,
                    root_dir=root_dir,
                    run_idx=run_idx,
                    extra_env=extra_env,
                    trace_file=trace_file,
                    instrument=instrument,
                ) as io_ctx:
                    sandbox_dir = io_ctx.sandbox_dir
                    script_rel_paths: set[str] = set()
                    if multifile:
                        for rel, content in prepared["files"].items():
                            norm_rel = _safe_sandbox_rel_path(rel)
                            script_rel_paths.add(norm_rel)
                            sp = sandbox_dir / norm_rel
                            sp.parent.mkdir(parents=True, exist_ok=True)
                            sp.write_text(content, encoding="utf-8")
                        entry_script = sandbox_dir / _safe_sandbox_rel_path(prepared["entryFile"])
                    else:
                        entry_script = meta_dir / "solution.pl"
                        entry_script.write_text(prepared["source"], encoding="utf-8")
                    io_ctx.add_ignore_paths(script_rel_paths)

                    inc_flags = [f"-I{sandbox_dir}"]
                    if (sandbox_dir / "lib").is_dir():
                        inc_flags.append(f"-I{sandbox_dir / 'lib'}")
                    if uses_rpc or instrument:
                        inc_flags.append(f"-I{meta_dir}")
                    cmd = ["perl", *inc_flags]
                    if instrument:
                        cmd.append("-d:TinkerTrace")
                    run_env = dict(io_ctx.run_env)
                    res_file: Path | None = None
                    if execution_kind == "function":
                        args_file = meta_dir / f"args_{run_idx}.json"
                        res_file = meta_dir / f"res_{run_idx}.json"
                        if res_file.exists():
                            res_file.unlink()
                        args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                        run_env["TINKER_PERL_ENTRY_FILE"] = str(entry_script)
                        run_env["TINKER_PERL_ENTRY_SUB"] = str(prepared["entry"])
                        run_env["TINKER_PERL_ARGS_FILE"] = str(args_file)
                        run_env["TINKER_PERL_RESULT_FILE"] = str(res_file)
                        cmd.append(str(harness_path))
                    else:
                        if uses_rpc:
                            cmd.append("-MHost")
                        cmd.append(str(entry_script))
                        cmd.extend(argv)

                    run_cmd = io_ctx.wrap_cmd(cmd)
                    extra_calls: list[dict[str, Any]] | None = None
                    if uses_rpc:
                        broker = _HostRpcBroker(
                            world_mode="scripted",
                            initial_world=None,
                            fixture_calls=prepared["fixture"]["calls"],
                            trace_file=trace_file,
                        )
                        proc = _run_binary_with_rpc(
                            run_cmd,
                            cwd=sandbox_dir,
                            stdin_text=stdin_text,
                            timeout_s=timeout_s,
                            extra_env=run_env,
                            broker=broker,
                            inherit_host_env=False,
                        )
                        extra_calls = broker.recorded_calls
                    else:
                        proc = _run_binary_clean_env(
                            run_cmd,
                            cwd=sandbox_dir,
                            stdin_text=stdin_text,
                            timeout_s=timeout_s,
                            env=run_env,
                        )

                    if execution_kind == "cli":
                        outcome: dict[str, Any] = {
                            "kind": "cli",
                            "exitCode": int(proc.returncode),
                            "stdout": io_ctx.normalize_text(proc.stdout),
                            "stderr": io_ctx.normalize_text(proc.stderr),
                        }
                    else:
                        assert res_file is not None
                        if proc.returncode != 0 or not res_file.exists():
                            raise RuntimeError(
                                f"Perl execution failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                            )
                        payload = json.loads(res_file.read_text(encoding="utf-8"))
                        out_kind = payload.get("kind")
                        _demand(out_kind in ("return", "throw"), f"Invalid Perl harness outcome kind: {out_kind!r}")
                        out_args = io_ctx.normalize_value(decode_readable(payload.get("arguments", [])))
                        out_val = io_ctx.normalize_value(decode_readable(payload.get("value")))
                        outcome = {
                            "kind": out_kind,
                            "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                        }
                    raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                    cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace, extra_recorded_calls=extra_calls)
            else:
                sandbox_dir = root_dir / f"work_{run_idx}"
                sandbox_dir.mkdir(parents=True, exist_ok=True)

                if multifile:
                    for rel, content in prepared["files"].items():
                        norm_rel = _safe_sandbox_rel_path(rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        sp.write_text(content, encoding="utf-8")
                    entry_script = sandbox_dir / _safe_sandbox_rel_path(prepared["entryFile"])
                else:
                    entry_script = sandbox_dir / "solution.pl"
                    entry_script.write_text(prepared["source"], encoding="utf-8")

                inc_flags = [f"-I{sandbox_dir}"]
                if (sandbox_dir / "lib").is_dir():
                    inc_flags.append(f"-I{sandbox_dir / 'lib'}")
                if uses_rpc or instrument:
                    inc_flags.append(f"-I{meta_dir}")

                cmd = ["perl", *inc_flags]
                if instrument:
                    cmd.append("-d:TinkerTrace")

                res_file = None
                if execution_kind == "function":
                    args_file = meta_dir / f"args_{run_idx}.json"
                    res_file = meta_dir / f"res_{run_idx}.json"
                    if res_file.exists():
                        res_file.unlink()
                    args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                    extra_env["TINKER_PERL_ENTRY_FILE"] = str(entry_script)
                    extra_env["TINKER_PERL_ENTRY_SUB"] = str(prepared["entry"])
                    extra_env["TINKER_PERL_ARGS_FILE"] = str(args_file)
                    extra_env["TINKER_PERL_RESULT_FILE"] = str(res_file)
                    cmd.append(str(harness_path))
                else:
                    if uses_rpc:
                        cmd.append("-MHost")
                    cmd.append(str(entry_script))
                    cmd.extend(argv)

                broker = _HostRpcBroker(
                    world_mode=world_mode,
                    initial_world=prepared.get("initialWorld"),
                    fixture_calls=prepared["fixture"]["calls"],
                    trace_file=trace_file,
                )

                if uses_rpc:
                    proc = _run_binary_with_rpc(
                        cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        extra_env=extra_env,
                        broker=broker,
                    )
                else:
                    proc = _run_binary_clean_env(
                        cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        env=_native_host_env(extra_env),
                        label="Perl",
                    )

                if execution_kind == "cli":
                    outcome = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": proc.stdout,
                        "stderr": proc.stderr,
                    }
                else:
                    assert res_file is not None
                    if proc.returncode != 0 or not res_file.exists():
                        raise RuntimeError(
                            f"Perl execution failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                        )
                    payload = json.loads(res_file.read_text(encoding="utf-8"))
                    out_kind = payload.get("kind")
                    _demand(out_kind in ("return", "throw"), f"Invalid Perl harness outcome kind: {out_kind!r}")
                    out_args = decode_readable(payload.get("arguments", []))
                    out_val = decode_readable(payload.get("value"))
                    outcome = {
                        "kind": out_kind,
                        "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                    }

                raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                cur = {
                    "outcome": outcome,
                    "effects": broker.effects,
                    "recordedCalls": broker.recorded_calls,
                    "finalWorld": broker.snapshot(),
                    "rawTrace": raw_trace,
                }
            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic Perl outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic Perl effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic Perl world across 2x runs")
        assert first_res is not None
        return first_res


# ---------------------------------------------------------------------------
# Tcl 8.6 Native Execution, Host RPC Shim & Harness
# ---------------------------------------------------------------------------

TCL_JSON_HELPERS = r"""
namespace eval ::__tinker_json {
    proc quote {s} {
        return "\"[string map [list \\ \\\\ \" \\\" \b \\b \f \\f \n \\n \r \\r \t \\t] $s]\""
    }

    proc _skip_ws {txt posVar len} {
        upvar 1 $posVar pos
        while {$pos < $len} {
            set ch [string index $txt $pos]
            if {$ch in {" " "\t" "\r" "\n"}} {
                incr pos
            } else {
                break
            }
        }
    }

    proc _parse_str {txt posVar len} {
        upvar 1 $posVar pos
        incr pos
        set out ""
        while {$pos < $len} {
            set ch [string index $txt $pos]
            if {$ch eq "\""} {
                incr pos
                return $out
            }
            if {$ch eq "\\"} {
                incr pos
                set esc [string index $txt $pos]
                incr pos
                switch -- $esc {
                    "\"" { append out "\"" }
                    "\\" { append out "\\" }
                    "/"  { append out "/" }
                    "b"  { append out "\b" }
                    "f"  { append out "\f" }
                    "n"  { append out "\n" }
                    "r"  { append out "\r" }
                    "t"  { append out "\t" }
                    "u"  {
                        set hex [string range $txt $pos [expr {$pos + 3}]]
                        incr pos 4
                        append out [format %c [scan $hex %x]]
                    }
                    default { append out $esc }
                }
            } else {
                append out $ch
                incr pos
            }
        }
        error "Unterminated JSON string"
    }

    proc _parse_val {txt posVar len} {
        upvar 1 $posVar pos
        _skip_ws $txt pos $len
        set ch [string index $txt $pos]
        if {$ch eq "\""} {
            return [_parse_str $txt pos $len]
        }
        if {$ch eq "\["} {
            incr pos
            set arr [list]
            _skip_ws $txt pos $len
            if {$pos < $len && [string index $txt $pos] eq "\]"} {
                incr pos
                return $arr
            }
            while {$pos < $len} {
                lappend arr [_parse_val $txt pos $len]
                _skip_ws $txt pos $len
                set sep [string index $txt $pos]
                if {$sep eq ","} {
                    incr pos
                } elseif {$sep eq "\]"} {
                    incr pos
                    return $arr
                } else {
                    error "Malformed JSON array at $pos"
                }
            }
            error "Unterminated JSON array"
        }
        if {$ch eq "\{"} {
            incr pos
            set obj [dict create]
            _skip_ws $txt pos $len
            if {$pos < $len && [string index $txt $pos] eq "\}"} {
                incr pos
                return $obj
            }
            while {$pos < $len} {
                _skip_ws $txt pos $len
                set k [_parse_str $txt pos $len]
                _skip_ws $txt pos $len
                if {[string index $txt $pos] ne ":"} {
                    error "Expected ':' in JSON object at $pos"
                }
                incr pos
                set v [_parse_val $txt pos $len]
                dict set obj $k $v
                _skip_ws $txt pos $len
                set sep [string index $txt $pos]
                if {$sep eq ","} {
                    incr pos
                } elseif {$sep eq "\}"} {
                    incr pos
                    return $obj
                } else {
                    error "Malformed JSON object at $pos"
                }
            }
            error "Unterminated JSON object"
        }
        if {[string range $txt $pos [expr {$pos + 3}]] eq "true"} {
            incr pos 4
            return 1
        }
        if {[string range $txt $pos [expr {$pos + 4}]] eq "false"} {
            incr pos 5
            return 0
        }
        if {[string range $txt $pos [expr {$pos + 3}]] eq "null"} {
            incr pos 4
            return ""
        }
        if {[regexp -start $pos {\A-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?} $txt num]} {
            incr pos [string length $num]
            return $num
        }
        error "Unexpected JSON token at $pos: [string range $txt $pos [expr {$pos + 12}]]"
    }

    proc parse {txt} {
        set pos 0
        set len [string length $txt]
        return [_parse_val $txt pos $len]
    }
}
""".strip() + "\n"


TCL_HOST_MODULE = r"""
namespace eval ::host {
    variable req_ch ""
    variable resp_ch ""

    proc _init {} {
        variable req_ch
        variable resp_ch
        if {$req_ch ne ""} return
        set rfd $::env(TINKER_HOST_REQ_FD)
        set pfd $::env(TINKER_HOST_RESP_FD)
        set req_ch [open "/proc/self/fd/$rfd" w]
        fconfigure $req_ch -encoding utf-8 -buffering line
        set resp_ch [open "/proc/self/fd/$pfd" r]
        fconfigure $resp_ch -encoding utf-8 -buffering line
    }

    proc _rpc_raw {op raw_args_json} {
        variable req_ch
        variable resp_ch
        set had_tr [namespace exists ::__tinker_tcl_tr]
        set prev_act 0
        if {$had_tr} {
            set prev_act $::__tinker_tcl_tr::active
            set ::__tinker_tcl_tr::active 1
        }
        set rc [catch {
            _init
            puts $req_ch "{\"op\":[::__tinker_json::quote $op],\"args\":$raw_args_json}"
            flush $req_ch
            if {[gets $resp_ch line] < 0} {
                error "Host RPC EOF on $op"
            }
            set resp [::__tinker_json::parse $line]
            set status [dict get $resp status]
            set val [dict get $resp value]
            if {$status eq "rejected"} {
                if {[catch {dict get $val message} msg]} {
                    set msg $val
                }
                error $msg
            }
            set val
        } out opts]
        if {$had_tr} {
            set ::__tinker_tcl_tr::active $prev_act
        }
        return -options $opts $out
    }

    proc env_get {key} {
        return [_rpc_raw "env.get" "\[[::__tinker_json::quote $key]\]"]
    }

    proc fs_read_text {path} {
        return [_rpc_raw "fs.readText" "\[[::__tinker_json::quote $path]\]"]
    }

    proc fs_write_text {path text} {
        return [_rpc_raw "fs.writeText" "\[[::__tinker_json::quote $path],[::__tinker_json::quote $text]\]"]
    }

    proc fs_exists {path} {
        set v [_rpc_raw "fs.exists" "\[[::__tinker_json::quote $path]\]"]
        return [expr {$v ? 1 : 0}]
    }

    proc kv_get {key} {
        return [_rpc_raw "kv.get" "\[[::__tinker_json::quote $key]\]"]
    }

    proc kv_set {key val} {
        return [_rpc_raw "kv.set" "\[[::__tinker_json::quote $key],[::__tinker_json::quote $val]\]"]
    }

    proc http_request {method url {body ""}} {
        set obj "{\"method\":[::__tinker_json::quote $method],\"url\":[::__tinker_json::quote $url]"
        if {[llength [info level 0]] >= 4} {
            append obj ",\"body\":[::__tinker_json::quote $body]"
        }
        append obj "}"
        return [_rpc_raw "http.request" "\[$obj\]"]
    }

    proc http_get {url} {
        return [http_request "GET" $url]
    }
}
""".strip() + "\n"


TCL_FUNCTION_HARNESS = r"""
source $::env(TINKER_TCL_JSON_FILE)
if {[info exists ::env(TINKER_TCL_HOST_FILE)] && $::env(TINKER_TCL_HOST_FILE) ne ""} {
    source $::env(TINKER_TCL_HOST_FILE)
}
if {[info exists ::env(TINKER_TCL_TRACE_FILE)] && $::env(TINKER_TCL_TRACE_FILE) ne ""} {
    source $::env(TINKER_TCL_TRACE_FILE)
    ::__tinker_tcl_tr::enable 0
}

set __tinker_afh [open $::env(TINKER_TCL_ARGS_FILE) r]
fconfigure $__tinker_afh -encoding utf-8
set __tinker_args_raw [read $__tinker_afh]
close $__tinker_afh
set __tinker_args [::__tinker_json::parse $__tinker_args_raw]

source $::env(TINKER_TCL_ENTRY_FILE)

set __tinker_entry $::env(TINKER_TCL_ENTRY_PROC)
set __tinker_code [catch { $__tinker_entry {*}$__tinker_args } __tinker_res __tinker_opts]

if {[info exists ::env(TINKER_TCL_TRACE_FILE)] && $::env(TINKER_TCL_TRACE_FILE) ne ""} {
    ::__tinker_tcl_tr::close_trace
}

if {$__tinker_code == 0 || $__tinker_code == 2} {
    set __tinker_json "{\"kind\":\"return\",\"value\":[::__tinker_json::quote $__tinker_res]}"
} else {
    set __tinker_json "{\"kind\":\"throw\",\"value\":{\"name\":\"TclError\",\"message\":[::__tinker_json::quote $__tinker_res]}}"
}

set __tinker_rfh [open $::env(TINKER_TCL_RESULT_FILE) w]
fconfigure $__tinker_rfh -encoding utf-8
puts -nonewline $__tinker_rfh $__tinker_json
close $__tinker_rfh
""".strip() + "\n"


TCL_CLI_HARNESS = r"""
if {[info exists ::env(TINKER_TCL_JSON_FILE)] && $::env(TINKER_TCL_JSON_FILE) ne ""} {
    source $::env(TINKER_TCL_JSON_FILE)
}
if {[info exists ::env(TINKER_TCL_HOST_FILE)] && $::env(TINKER_TCL_HOST_FILE) ne ""} {
    source $::env(TINKER_TCL_HOST_FILE)
}
if {[info exists ::env(TINKER_TCL_TRACE_FILE)] && $::env(TINKER_TCL_TRACE_FILE) ne ""} {
    source $::env(TINKER_TCL_TRACE_FILE)
    ::__tinker_tcl_tr::enable 1
}

set ::argv0 $::env(TINKER_TCL_ENTRY_FILE)
set __tinker_entry_file $::env(TINKER_TCL_ENTRY_FILE)
unset -nocomplain ::env(TINKER_TCL_JSON_FILE) ::env(TINKER_TCL_HOST_FILE) ::env(TINKER_TCL_TRACE_FILE) ::env(TINKER_TCL_ENTRY_FILE)

set __tinker_cli_code [catch { uplevel #0 [list source $__tinker_entry_file] } __tinker_cli_res __tinker_cli_opts]

if {[namespace exists ::__tinker_tcl_tr]} {
    ::__tinker_tcl_tr::close_trace
}

if {$__tinker_cli_code != 0} {
    puts stderr $__tinker_cli_res
    exit 1
}
""".strip() + "\n"


def _execute_tcl_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    execution_kind = prepared["executionKind"]
    world_mode = prepared["worldMode"]
    real_io = _is_real_io_task(prepared)
    sources = list(prepared["files"].values()) if multifile else [prepared["source"]]
    uses_rpc = _uses_host_rpc(sources, "tcl")
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")
    init_world = prepared.get("initialWorld") or {}
    init_fs = {_safe_sandbox_rel_path(k): str(v) for k, v in (init_world.get("fs") or {}).items()}
    init_env = {str(k): str(v) for k, v in (init_world.get("env") or {}).items()}

    with tempfile.TemporaryDirectory(prefix="tinker-tcl-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        json_file = meta_dir / "__tinker_tcl_json.tcl"
        json_file.write_text(TCL_JSON_HELPERS, encoding="utf-8")
        host_file = meta_dir / "__tinker_tcl_host.tcl"
        if uses_rpc:
            host_file.write_text(TCL_HOST_MODULE, encoding="utf-8")
        trace_mod_file = meta_dir / "__tinker_tcl_trace.tcl"
        if instrument:
            trace_mod_file.write_text(TCL_TRACE_MODULE, encoding="utf-8")

        fn_harness = meta_dir / "__tinker_tcl_harness.tcl"
        cli_harness = meta_dir / "__tinker_tcl_cli_harness.tcl"
        if execution_kind == "function":
            fn_harness.write_text(TCL_FUNCTION_HARNESS, encoding="utf-8")
        elif instrument or uses_rpc:
            cli_harness.write_text(TCL_CLI_HARNESS, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            trace_file = (meta_dir / f"trace_{run_idx}.jsonl") if instrument else None
            if trace_file is not None and trace_file.exists():
                trace_file.unlink()

            extra_env: dict[str, str] = {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
            }
            if trace_file is not None:
                extra_env["TINKER_TRACE_FILE"] = str(trace_file)

            if real_io:
                with _RealIoRunContext(
                    prepared,
                    root_dir=root_dir,
                    run_idx=run_idx,
                    extra_env=extra_env,
                    trace_file=trace_file,
                    instrument=instrument,
                ) as io_ctx:
                    sandbox_dir = io_ctx.sandbox_dir
                    script_rel_paths: set[str] = set()
                    if multifile:
                        for rel, content in prepared["files"].items():
                            norm_rel = _safe_sandbox_rel_path(rel)
                            script_rel_paths.add(norm_rel)
                            sp = sandbox_dir / norm_rel
                            sp.parent.mkdir(parents=True, exist_ok=True)
                            sp.write_text(content, encoding="utf-8")
                        entry_script = sandbox_dir / _safe_sandbox_rel_path(prepared["entryFile"])
                    else:
                        entry_script = meta_dir / "solution.tcl"
                        entry_script.write_text(prepared["source"], encoding="utf-8")
                    io_ctx.add_ignore_paths(script_rel_paths)

                    run_env = dict(io_ctx.run_env)
                    res_file: Path | None = None
                    if execution_kind == "function":
                        args_file = meta_dir / f"args_{run_idx}.json"
                        res_file = meta_dir / f"res_{run_idx}.json"
                        if res_file.exists():
                            res_file.unlink()
                        args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                        run_env["TINKER_TCL_JSON_FILE"] = str(json_file)
                        if uses_rpc:
                            run_env["TINKER_TCL_HOST_FILE"] = str(host_file)
                        if instrument:
                            run_env["TINKER_TCL_TRACE_FILE"] = str(trace_mod_file)
                        run_env["TINKER_TCL_ENTRY_FILE"] = str(entry_script)
                        run_env["TINKER_TCL_ENTRY_PROC"] = str(prepared["entry"])
                        run_env["TINKER_TCL_ARGS_FILE"] = str(args_file)
                        run_env["TINKER_TCL_RESULT_FILE"] = str(res_file)
                        cmd = ["tclsh", str(fn_harness)]
                    else:
                        if instrument or uses_rpc:
                            run_env["TINKER_TCL_JSON_FILE"] = str(json_file)
                            if uses_rpc:
                                run_env["TINKER_TCL_HOST_FILE"] = str(host_file)
                            if instrument:
                                run_env["TINKER_TCL_TRACE_FILE"] = str(trace_mod_file)
                            run_env["TINKER_TCL_ENTRY_FILE"] = str(entry_script)
                            cmd = ["tclsh", str(cli_harness), *argv]
                        else:
                            cmd = ["tclsh", str(entry_script), *argv]

                    run_cmd = io_ctx.wrap_cmd(cmd)
                    extra_calls: list[dict[str, Any]] | None = None
                    if uses_rpc:
                        broker = _HostRpcBroker(
                            world_mode="scripted",
                            initial_world=None,
                            fixture_calls=prepared["fixture"]["calls"],
                            trace_file=trace_file,
                        )
                        proc = _run_binary_with_rpc(
                            run_cmd,
                            cwd=sandbox_dir,
                            stdin_text=stdin_text,
                            timeout_s=timeout_s,
                            extra_env=run_env,
                            broker=broker,
                            inherit_host_env=False,
                        )
                        extra_calls = broker.recorded_calls
                    else:
                        proc = _run_binary_clean_env(
                            run_cmd,
                            cwd=sandbox_dir,
                            stdin_text=stdin_text,
                            timeout_s=timeout_s,
                            env=run_env,
                        )

                    if execution_kind == "cli":
                        outcome: dict[str, Any] = {
                            "kind": "cli",
                            "exitCode": int(proc.returncode),
                            "stdout": io_ctx.normalize_text(proc.stdout),
                            "stderr": io_ctx.normalize_text(proc.stderr),
                        }
                    else:
                        assert res_file is not None
                        if proc.returncode != 0 or not res_file.exists():
                            raise RuntimeError(
                                f"Tcl execution failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                            )
                        payload = json.loads(res_file.read_text(encoding="utf-8"))
                        out_kind = payload.get("kind")
                        _demand(out_kind in ("return", "throw"), f"Invalid Tcl harness outcome kind: {out_kind!r}")
                        out_args = copy.deepcopy(prepared["args"])
                        out_val = io_ctx.normalize_value(decode_readable(payload.get("value")))
                        outcome = {
                            "kind": out_kind,
                            "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                        }
                    raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                    cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace, extra_recorded_calls=extra_calls)
            else:
                sandbox_dir = root_dir / f"work_{run_idx}"
                sandbox_dir.mkdir(parents=True, exist_ok=True)

                if multifile:
                    for rel, content in prepared["files"].items():
                        norm_rel = _safe_sandbox_rel_path(rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        sp.write_text(content, encoding="utf-8")
                    entry_script = sandbox_dir / _safe_sandbox_rel_path(prepared["entryFile"])
                else:
                    entry_script = sandbox_dir / "solution.tcl"
                    entry_script.write_text(prepared["source"], encoding="utf-8")

                if execution_kind == "cli" and world_mode == "scripted" and init_fs:
                    for rel, content in init_fs.items():
                        fp = sandbox_dir / rel
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(content, encoding="utf-8")

                if execution_kind == "cli" and world_mode == "scripted" and init_env:
                    extra_env.update(init_env)

                res_file = None
                if execution_kind == "function":
                    args_file = meta_dir / f"args_{run_idx}.json"
                    res_file = meta_dir / f"res_{run_idx}.json"
                    if res_file.exists():
                        res_file.unlink()
                    args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                    extra_env["TINKER_TCL_JSON_FILE"] = str(json_file)
                    if uses_rpc:
                        extra_env["TINKER_TCL_HOST_FILE"] = str(host_file)
                    if instrument:
                        extra_env["TINKER_TCL_TRACE_FILE"] = str(trace_mod_file)
                    extra_env["TINKER_TCL_ENTRY_FILE"] = str(entry_script)
                    extra_env["TINKER_TCL_ENTRY_PROC"] = str(prepared["entry"])
                    extra_env["TINKER_TCL_ARGS_FILE"] = str(args_file)
                    extra_env["TINKER_TCL_RESULT_FILE"] = str(res_file)
                    cmd = ["tclsh", str(fn_harness)]
                else:
                    if instrument or uses_rpc:
                        extra_env["TINKER_TCL_JSON_FILE"] = str(json_file)
                        if uses_rpc:
                            extra_env["TINKER_TCL_HOST_FILE"] = str(host_file)
                        if instrument:
                            extra_env["TINKER_TCL_TRACE_FILE"] = str(trace_mod_file)
                        extra_env["TINKER_TCL_ENTRY_FILE"] = str(entry_script)
                        cmd = ["tclsh", str(cli_harness), *argv]
                    else:
                        cmd = ["tclsh", str(entry_script), *argv]

                broker = _HostRpcBroker(
                    world_mode=world_mode,
                    initial_world=prepared.get("initialWorld"),
                    fixture_calls=prepared["fixture"]["calls"],
                    trace_file=trace_file,
                )

                if uses_rpc:
                    proc = _run_binary_with_rpc(
                        cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        extra_env=extra_env,
                        broker=broker,
                    )
                else:
                    proc = _run_binary_clean_env(
                        cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        env=_native_host_env(extra_env),
                        label="Tcl",
                    )

                if execution_kind == "cli":
                    outcome = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": proc.stdout,
                        "stderr": proc.stderr,
                    }
                else:
                    assert res_file is not None
                    if proc.returncode != 0 or not res_file.exists():
                        raise RuntimeError(
                            f"Tcl execution failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                        )
                    payload = json.loads(res_file.read_text(encoding="utf-8"))
                    out_kind = payload.get("kind")
                    _demand(out_kind in ("return", "throw"), f"Invalid Tcl harness outcome kind: {out_kind!r}")
                    out_args = copy.deepcopy(prepared["args"])
                    out_val = decode_readable(payload.get("value"))
                    outcome = {
                        "kind": out_kind,
                        "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                    }

                raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                cur = {
                    "outcome": outcome,
                    "effects": broker.effects,
                    "recordedCalls": broker.recorded_calls,
                    "finalWorld": broker.snapshot(),
                    "rawTrace": raw_trace,
                }
            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic Tcl outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic Tcl effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic Tcl world across 2x runs")
        assert first_res is not None
        return first_res


# ---------------------------------------------------------------------------
# AWK (mawk 1.3.4 / POSIX) Native Execution & Semantic Tracer
# ---------------------------------------------------------------------------

_AWK_INC_LINE_RE = re.compile(r"^\s*#\s*@?(?:include|require):?\s+([^\s;#]+)")


def _resolve_awk_source_order(files: dict[str, str], entry_file: str) -> list[str]:
    """Return ordered list of `.awk` files to pass via `-f` (dependencies before entry)."""
    ordered: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def _visit(rel: str) -> None:
        if rel in visited or rel in visiting or rel not in files:
            return
        visiting.add(rel)
        base_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
        for line in files[rel].splitlines():
            m = _AWK_INC_LINE_RE.match(line)
            if not m:
                continue
            tgt = m.group(1).strip('"\'<>').lstrip("./")
            cands = [f"{base_dir}/{tgt}", tgt] if base_dir else [tgt]
            for c in cands:
                if c in files:
                    _visit(c)
                    break
        visiting.remove(rel)
        visited.add(rel)
        ordered.append(rel)

    _visit(entry_file)
    # Include any remaining `.awk` library files before entry_file in deterministic sorted order
    extras = [p for p in sorted(files.keys()) if p.endswith(".awk") and p not in visited]
    if extras:
        entry_idx = ordered.index(entry_file)
        ordered = ordered[:entry_idx] + extras + ordered[entry_idx:]
    return ordered


def _split_awk_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split AWK CLI argv into leading flags (`-F`, `-v`, `-W`) and trailing args (files/vars)."""
    leading: list[str] = []
    trailing: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            trailing.extend(argv[i + 1 :])
            break
        if tok in ("-F", "-v", "-W"):
            leading.append(tok)
            if i + 1 < n:
                leading.append(argv[i + 1])
                i += 2
            else:
                i += 1
        elif tok.startswith(("-F", "-v", "-W")) and len(tok) > 2:
            leading.append(tok)
            i += 1
        else:
            trailing.extend(argv[i:])
            break
    return leading, trailing


def _execute_awk_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    world_mode = prepared["worldMode"]
    real_io = _is_real_io_task(prepared)
    init_world = prepared.get("initialWorld") or {}
    init_fs = {_safe_sandbox_rel_path(k): str(v) for k, v in (init_world.get("fs") or {}).items()}
    init_env = {str(k): str(v) for k, v in (init_world.get("env") or {}).items()}
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")
    leading_opts, trailing_args = _split_awk_argv(argv)

    with tempfile.TemporaryDirectory(prefix="tinker-awk-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        trace_lib_path = meta_dir / "__tinker_awk_trace.awk"
        trace_end_path = meta_dir / "__tinker_awk_trace_end.awk"
        if instrument:
            trace_lib_path.write_text(AWK_TRACE_LIB, encoding="utf-8")
            trace_end_path.write_text(AWK_TRACE_END, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            trace_file = (meta_dir / f"trace_{run_idx}.jsonl") if instrument else None
            if trace_file is not None and trace_file.exists():
                trace_file.unlink()

            if real_io:
                with _RealIoRunContext(
                    prepared,
                    root_dir=root_dir,
                    run_idx=run_idx,
                    extra_env={},
                    trace_file=trace_file,
                    instrument=instrument,
                ) as io_ctx:
                    sandbox_dir = io_ctx.sandbox_dir
                    script_rel_paths: set[str] = set()
                    prog_paths: list[Path] = []
                    if multifile:
                        awk_order = _resolve_awk_source_order(prepared["files"], prepared["entryFile"])
                        for rel, content in prepared["files"].items():
                            norm_rel = _safe_sandbox_rel_path(rel)
                            script_rel_paths.add(norm_rel)
                            sp = sandbox_dir / norm_rel
                            sp.parent.mkdir(parents=True, exist_ok=True)
                            src_text = instrument_awk_source(content) if (instrument and rel in awk_order) else content
                            sp.write_text(src_text, encoding="utf-8")
                        for rel in awk_order:
                            prog_paths.append(sandbox_dir / _safe_sandbox_rel_path(rel))
                    else:
                        src_text = instrument_awk_source(prepared["source"]) if instrument else prepared["source"]
                        main_awk = meta_dir / f"main_{run_idx}.awk"
                        main_awk.write_text(src_text, encoding="utf-8")
                        prog_paths.append(main_awk)
                    io_ctx.add_ignore_paths(script_rel_paths)

                    cmd: list[str] = ["awk", *leading_opts]
                    if instrument and trace_file is not None:
                        cmd.extend(["-v", f"__tinker_tr_file={trace_file}", "-f", str(trace_lib_path)])
                    for pp in prog_paths:
                        cmd.extend(["-f", str(pp)])
                    if instrument:
                        cmd.extend(["-f", str(trace_end_path)])
                    if trailing_args:
                        cmd.extend(trailing_args)

                    run_cmd = io_ctx.wrap_cmd(cmd)
                    proc = _run_binary_clean_env(
                        run_cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        env=io_ctx.run_env,
                    )
                    outcome: dict[str, Any] = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": io_ctx.normalize_text(proc.stdout),
                        "stderr": io_ctx.normalize_text(proc.stderr),
                    }
                    raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                    cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace)
            else:
                sandbox_dir = root_dir / f"work_{run_idx}"
                tmp_dir = root_dir / f"tmp_{run_idx}"
                sandbox_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir.mkdir(parents=True, exist_ok=True)

                script_rel_paths = set()
                prog_paths = []
                if multifile:
                    awk_order = _resolve_awk_source_order(prepared["files"], prepared["entryFile"])
                    for rel, content in prepared["files"].items():
                        norm_rel = _safe_sandbox_rel_path(rel)
                        script_rel_paths.add(norm_rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        src_text = instrument_awk_source(content) if (instrument and rel in awk_order) else content
                        sp.write_text(src_text, encoding="utf-8")
                    for rel in awk_order:
                        prog_paths.append(sandbox_dir / _safe_sandbox_rel_path(rel))
                else:
                    src_text = instrument_awk_source(prepared["source"]) if instrument else prepared["source"]
                    main_awk = meta_dir / f"main_{run_idx}.awk"
                    main_awk.write_text(src_text, encoding="utf-8")
                    prog_paths.append(main_awk)

                for rel, content in init_fs.items():
                    fp = sandbox_dir / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(content, encoding="utf-8")

                cmd = ["awk", *leading_opts]
                if instrument and trace_file is not None:
                    cmd.extend(["-v", f"__tinker_tr_file={trace_file}", "-f", str(trace_lib_path)])
                for pp in prog_paths:
                    cmd.extend(["-f", str(pp)])
                if instrument:
                    cmd.extend(["-f", str(trace_end_path)])
                if trailing_args:
                    cmd.extend(trailing_args)

                env: dict[str, str] = {
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "LC_ALL": "C",
                    "LANG": "C",
                    "TZ": "UTC",
                    "HOME": str(sandbox_dir),
                    "TMPDIR": str(tmp_dir),
                }
                env.update(init_env)

                proc = _run_binary_clean_env(
                    cmd,
                    cwd=sandbox_dir,
                    stdin_text=stdin_text,
                    timeout_s=timeout_s,
                    env=env,
                    label="AWK",
                )

                final_fs = _snapshot_sandbox_fs(sandbox_dir, script_rel_paths)
                outcome = {
                    "kind": "cli",
                    "exitCode": int(proc.returncode),
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                }

                raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                effects: list[dict[str, Any]] = []
                recorded_calls: list[dict[str, Any]] = []
                final_world: dict[str, Any] | None = None

                if world_mode == "stateful":
                    call_seq = 0

                    def _rec_world_call(op: str, c_args: list[Any], c_val: Any) -> None:
                        nonlocal call_seq
                        cid = call_seq
                        call_seq += 1
                        ag = describe_graph(c_args)
                        effects.append({"kind": "dispatch", "call": cid, "operation": op, "arguments": ag})
                        effects.append({
                            "kind": "settlement",
                            "call": cid,
                            "operation": op,
                            "status": "fulfilled",
                            "result": describe_graph([c_val], allow_exceptions=True),
                        })
                        recorded_calls.append({
                            "operation": op,
                            "arguments": copy.deepcopy(c_args),
                            "argumentGraph": ag,
                            "status": "fulfilled",
                            "result": copy.deepcopy(c_val),
                        })

                    num_reads = 0
                    for ek in sorted(init_env.keys()):
                        _rec_world_call("env.get", [ek], init_env[ek])
                        num_reads += 1
                    for fp_rel in sorted(init_fs.keys()):
                        _rec_world_call("fs.readText", [fp_rel], init_fs[fp_rel])
                        num_reads += 1
                    for fp_rel in sorted(final_fs.keys()):
                        if init_fs.get(fp_rel) != final_fs[fp_rel]:
                            _rec_world_call("fs.writeText", [fp_rel, final_fs[fp_rel]], None)
                    for fp_rel in sorted(init_fs.keys()):
                        if fp_rel not in final_fs:
                            _rec_world_call("fs.unlink", [fp_rel], True)

                    final_world = {"fs": final_fs}
                    if instrument and num_reads > 0 and raw_trace:
                        raw_trace = ('{"ev":"turn_split"}\n' * num_reads) + raw_trace

                cur = {
                    "outcome": outcome,
                    "effects": effects,
                    "recordedCalls": recorded_calls,
                    "finalWorld": final_world,
                    "rawTrace": raw_trace,
                }
            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic AWK outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic AWK effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic AWK world across 2x runs")
        assert first_res is not None
        return first_res


# ---------------------------------------------------------------------------
# Lua 5.4 Native Execution, Host RPC, JSON Codec & debug.sethook Tracer
# ---------------------------------------------------------------------------

def _resolve_lua_bin() -> str:
    found = shutil.which("lua")
    if found:
        return found
    for cand in (str(Path.home() / ".local/bin/lua"), "/usr/local/bin/lua", "/usr/bin/lua5.4", "/usr/bin/lua"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("Lua executable not found (checked PATH and ~/.local/bin/lua)")


def _resolve_jq_bin() -> str:
    found = shutil.which("jq")
    if found:
        return found
    for cand in ("/usr/bin/jq", "/usr/local/bin/jq", str(Path.home() / ".local/bin/jq")):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("jq executable not found (checked PATH and /usr/bin/jq)")


LUA_JSON_MODULE = r"""
local M = {}

local ARR_MT = { __tinker_json_type = "array" }
local OBJ_MT = { __tinker_json_type = "object" }

local function _escape_str(s)
  return '"' .. s:gsub('[\\"%z\1-\31]', function(c)
    if c == "\\" then return "\\\\" end
    if c == '"' then return '\\"' end
    if c == "\b" then return "\\b" end
    if c == "\f" then return "\\f" end
    if c == "\n" then return "\\n" end
    if c == "\r" then return "\\r" end
    if c == "\t" then return "\\t" end
    return string.format("\\u%04x", string.byte(c))
  end) .. '"'
end

local function _encode(val, stack)
  local t = type(val)
  if val == nil then return "null" end
  if t == "boolean" then return val and "true" or "false" end
  if t == "number" then
    if val ~= val then error("Cannot JSON-encode NaN") end
    if val == math.huge or val == -math.huge then error("Cannot JSON-encode Infinity") end
    if math.type(val) == "integer" then
      return string.format("%d", val)
    end
    local s = string.format("%.17g", val)
    if s == "-0" then return "0" end
    return s
  end
  if t == "string" then
    return _escape_str(val)
  end
  if t == "table" then
    if stack[val] then
      error("Cannot JSON-encode cyclic table")
    end
    stack[val] = true
    local count = 0
    local max_i = 0
    local all_pos_int = true
    for k, _ in pairs(val) do
      count = count + 1
      if type(k) == "number" and math.type(k) == "integer" and k >= 1 then
        if k > max_i then max_i = k end
      else
        all_pos_int = false
      end
    end
    local res
    if count == 0 then
      local mt = getmetatable(val)
      if type(mt) == "table" and rawget(mt, "__tinker_json_type") == "array" then
        res = "[]"
      elseif type(mt) == "table" and rawget(mt, "__tinker_json_type") == "object" then
        res = "{}"
      else
        res = "{}"
      end
    elseif all_pos_int and max_i == count then
      local parts = {}
      for i = 1, count do
        parts[i] = _encode(val[i], stack)
      end
      res = "[" .. table.concat(parts, ",") .. "]"
    else
      local keys = {}
      for k, _ in pairs(val) do
        keys[#keys + 1] = k
      end
      table.sort(keys, function(a, b) return tostring(a) < tostring(b) end)
      local parts = {}
      for i = 1, #keys do
        local k = keys[i]
        parts[i] = _escape_str(tostring(k)) .. ":" .. _encode(val[k], stack)
      end
      res = "{" .. table.concat(parts, ",") .. "}"
    end
    stack[val] = nil
    return res
  end
  error("Cannot JSON-encode value of type " .. t)
end

function M.encode(val)
  return _encode(val, {})
end

function M.encode_array(tbl, n)
  local stack = {}
  local parts = {}
  for i = 1, n do
    parts[i] = _encode(tbl[i], stack)
  end
  return "[" .. table.concat(parts, ",") .. "]"
end

local function _utf8_char(cp)
  if cp <= 0x7F then
    return string.char(cp)
  elseif cp <= 0x7FF then
    return string.char(0xC0 + (cp >> 6), 0x80 + (cp & 0x3F))
  elseif cp <= 0xFFFF then
    return string.char(0xE0 + (cp >> 12), 0x80 + ((cp >> 6) & 0x3F), 0x80 + (cp & 0x3F))
  else
    return string.char(0xF0 + (cp >> 18), 0x80 + ((cp >> 12) & 0x3F), 0x80 + ((cp >> 6) & 0x3F), 0x80 + (cp & 0x3F))
  end
end

function M.decode(str)
  local pos = 1
  local len = #str

  local function skip_ws()
    while pos <= len do
      local b = str:byte(pos)
      if b == 32 or b == 9 or b == 10 or b == 13 then
        pos = pos + 1
      else
        break
      end
    end
  end

  local parse_val

  local function parse_str()
    pos = pos + 1 -- skip opening "
    local out = {}
    while pos <= len do
      local ch = str:sub(pos, pos)
      if ch == '"' then
        pos = pos + 1
        return table.concat(out)
      elseif ch == "\\" then
        pos = pos + 1
        local esc = str:sub(pos, pos)
        if esc == '"' or esc == "\\" or esc == "/" then
          out[#out + 1] = esc
          pos = pos + 1
        elseif esc == "b" then out[#out + 1] = "\b"; pos = pos + 1
        elseif esc == "f" then out[#out + 1] = "\f"; pos = pos + 1
        elseif esc == "n" then out[#out + 1] = "\n"; pos = pos + 1
        elseif esc == "r" then out[#out + 1] = "\r"; pos = pos + 1
        elseif esc == "t" then out[#out + 1] = "\t"; pos = pos + 1
        elseif esc == "u" then
          local hex = str:sub(pos + 1, pos + 4)
          local cp = tonumber(hex, 16)
          if not cp then error("Invalid unicode escape") end
          pos = pos + 5
          if cp >= 0xD800 and cp <= 0xDBFF and str:sub(pos, pos + 1) == "\\u" then
            local lo = tonumber(str:sub(pos + 2, pos + 5), 16)
            if lo and lo >= 0xDC00 and lo <= 0xDFFF then
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
              pos = pos + 6
            end
          end
          out[#out + 1] = _utf8_char(cp)
        else
          error("Invalid escape \\" .. esc)
        end
      else
        out[#out + 1] = ch
        pos = pos + 1
      end
    end
    error("Unterminated JSON string")
  end

  local function parse_num()
    local s, e = str:find("^-?%d+%.?%d*[eE]?[+-]?%d*", pos)
    if not s then error("Invalid JSON number at " .. pos) end
    local tok = str:sub(s, e)
    pos = e + 1
    if not tok:find("[%.eE]") then
      local iv = math.tointeger(tok)
      if iv ~= nil then return iv end
    end
    local nv = tonumber(tok)
    if nv == nil then error("Invalid JSON number: " .. tok) end
    return nv
  end

  local function parse_arr()
    pos = pos + 1 -- skip [
    local arr = {}
    local n = 0
    skip_ws()
    if str:sub(pos, pos) == "]" then
      pos = pos + 1
      setmetatable(arr, ARR_MT)
      return arr, 0
    end
    while true do
      skip_ws()
      local v = parse_val()
      n = n + 1
      arr[n] = v
      skip_ws()
      local ch = str:sub(pos, pos)
      if ch == "]" then
        pos = pos + 1
        return arr, n
      elseif ch == "," then
        pos = pos + 1
      else
        error("Expected ',' or ']' in JSON array at " .. pos)
      end
    end
  end

  local function parse_obj()
    pos = pos + 1 -- skip {
    local obj = {}
    local count = 0
    skip_ws()
    if str:sub(pos, pos) == "}" then
      pos = pos + 1
      setmetatable(obj, OBJ_MT)
      return obj
    end
    while true do
      skip_ws()
      if str:sub(pos, pos) ~= '"' then error("Expected JSON object key at " .. pos) end
      local k = parse_str()
      skip_ws()
      if str:sub(pos, pos) ~= ":" then error("Expected ':' in JSON object at " .. pos) end
      pos = pos + 1
      skip_ws()
      obj[k] = parse_val()
      count = count + 1
      skip_ws()
      local ch = str:sub(pos, pos)
      if ch == "}" then
        pos = pos + 1
        if count == 0 then setmetatable(obj, OBJ_MT) end
        return obj
      elseif ch == "," then
        pos = pos + 1
      else
        error("Expected ',' or '}' in JSON object at " .. pos)
      end
    end
  end

  parse_val = function()
    skip_ws()
    local ch = str:sub(pos, pos)
    if ch == '"' then return parse_str() end
    if ch == "[" then local a = parse_arr(); return a end
    if ch == "{" then return parse_obj() end
    if str:sub(pos, pos + 3) == "true" then pos = pos + 4; return true end
    if str:sub(pos, pos + 4) == "false" then pos = pos + 5; return false end
    if str:sub(pos, pos + 3) == "null" then pos = pos + 4; return nil end
    return parse_num()
  end

  skip_ws()
  if str:sub(pos, pos) == "[" then
    return parse_arr()
  end
  return parse_val(), 1
end

return M
""".strip() + "\n"


LUA_HOST_MODULE = r"""
local _json = dofile(os.getenv("TINKER_LUA_JSON_FILE"))
local _req_fh = nil
local _resp_fh = nil

local function _init()
  if _req_fh then return end
  local rfd = os.getenv("TINKER_HOST_REQ_FD")
  local pfd = os.getenv("TINKER_HOST_RESP_FD")
  _req_fh = assert(io.open("/proc/self/fd/" .. rfd, "w"))
  _req_fh:setvbuf("line")
  _resp_fh = assert(io.open("/proc/self/fd/" .. pfd, "r"))
end

local function _rpc(op, args_tbl, args_n)
  local tr = rawget(_G, "__tinker_lua_tr")
  local prev = false
  if tr and tr.pause then
    prev = tr.pause()
  end
  local ok, result = pcall(function()
    _init()
    local payload = '{"op":' .. _json.encode(op) .. ',"args":' .. _json.encode_array(args_tbl, args_n) .. '}\n'
    _req_fh:write(payload)
    _req_fh:flush()
    local line = _resp_fh:read("*l")
    if not line then
      error("Host RPC EOF on " .. tostring(op), 0)
    end
    local resp = _json.decode(line)
    if resp.status == "rejected" then
      local val = resp.value
      local msg = (type(val) == "table" and val.message) or tostring(val)
      error(msg, 0)
    end
    return resp.value
  end)
  if tr and tr.resume then
    tr.resume(prev)
  end
  if not ok then
    error(result, 2)
  end
  return result
end

local host = {}

function host.env_get(key)
  return _rpc("env.get", { tostring(key) }, 1)
end

function host.fs_read_text(path)
  return _rpc("fs.readText", { tostring(path) }, 1)
end

function host.fs_write_text(path, text)
  return _rpc("fs.writeText", { tostring(path), tostring(text) }, 2)
end

function host.fs_exists(path)
  local v = _rpc("fs.exists", { tostring(path) }, 1)
  return v == true
end

function host.kv_get(key)
  return _rpc("kv.get", { tostring(key) }, 1)
end

function host.kv_set(key, val)
  return _rpc("kv.set", { tostring(key), val }, 2)
end

function host.http_request(method, url, body)
  local req = { method = tostring(method), url = tostring(url) }
  if body ~= nil then
    req.body = body
  end
  return _rpc("http.request", { req }, 1)
end

function host.http_get(url)
  return host.http_request("GET", url)
end

_G.host = host
return host
""".strip() + "\n"


LUA_FUNCTION_HARNESS = r"""
package.path = "./?.lua;./?/init.lua;./lib/?.lua;./src/?.lua;" .. package.path
local _json = dofile(os.getenv("TINKER_LUA_JSON_FILE"))
local _host_file = os.getenv("TINKER_LUA_HOST_FILE")
if _host_file and _host_file ~= "" then
  dofile(_host_file)
end
local _trace_mod_file = os.getenv("TINKER_LUA_TRACE_FILE")
local _tr = nil
if _trace_mod_file and _trace_mod_file ~= "" then
  _tr = dofile(_trace_mod_file)
  _G.__tinker_lua_tr = _tr
end

local _afh = assert(io.open(os.getenv("TINKER_LUA_ARGS_FILE"), "r"))
local _args_raw = _afh:read("*a")
_afh:close()
local _args, _args_n = _json.decode(_args_raw)

local _entry_file = os.getenv("TINKER_LUA_ENTRY_FILE")
local _entry_name = os.getenv("TINKER_LUA_ENTRY_FN")
local _sandbox_prefix = os.getenv("TINKER_LUA_SANDBOX_DIR") or ""

local function _sanitize_err(err)
  local s = tostring(err)
  if _sandbox_prefix ~= "" then
    local esc = _sandbox_prefix:gsub("([%^%$%(%)%%%.%[%]%*%+%-%?])", "%%%1")
    s = s:gsub(esc .. "/", "")
  end
  return s
end

local _mod_ret = dofile(_entry_file)

local function _resolve_fn(name)
  if type(_mod_ret) == "table" and type(_mod_ret[name]) == "function" then
    return _mod_ret[name]
  end
  local cur = _G
  for seg in name:gmatch("[^%.]+") do
    if type(cur) ~= "table" then return nil end
    cur = cur[seg]
  end
  if type(cur) == "function" then return cur end
  return nil
end

local _fn = _resolve_fn(_entry_name)
if not _fn then
  error("Entry function not found: " .. tostring(_entry_name))
end

if _tr then
  _tr.enable()
end

local _ok, _res = xpcall(function()
  return _fn(table.unpack(_args, 1, _args_n))
end, _sanitize_err)

if _tr then
  _tr.close()
end

local _out_json
if _ok then
  _out_json = '{"kind":"return","arguments":' .. _json.encode_array(_args, _args_n) .. ',"value":' .. _json.encode(_res) .. '}'
else
  _out_json = '{"kind":"throw","arguments":' .. _json.encode_array(_args, _args_n) .. ',"value":{"name":"LuaError","message":' .. _json.encode(_res) .. '}}'
end

local _rfh = assert(io.open(os.getenv("TINKER_LUA_RESULT_FILE"), "w"))
_rfh:write(_out_json)
_rfh:close()
""".strip() + "\n"


LUA_CLI_HARNESS = r"""
package.path = "./?.lua;./?/init.lua;./lib/?.lua;./src/?.lua;" .. package.path
local _host_file = os.getenv("TINKER_LUA_HOST_FILE")
if _host_file and _host_file ~= "" then
  dofile(_host_file)
end
local _trace_mod_file = os.getenv("TINKER_LUA_TRACE_FILE")
local _tr = nil
if _trace_mod_file and _trace_mod_file ~= "" then
  _tr = dofile(_trace_mod_file)
  _G.__tinker_lua_tr = _tr
end

local _entry_file = os.getenv("TINKER_LUA_ENTRY_FILE")
local _new_arg = { [0] = _entry_file }
for i = 1, #arg do
  _new_arg[i] = arg[i]
end
_G.arg = _new_arg

local _orig_exit = os.exit
if _tr then
  os.exit = function(code, close)
    _tr.close()
    return _orig_exit(code, close)
  end
  _tr.enable()
end

local _guard <close> = setmetatable({}, {
  __close = function()
    if _tr then
      _tr.close()
    end
  end
})

dofile(_entry_file)
""".strip() + "\n"


def _execute_lua_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    lua_bin = _resolve_lua_bin()
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    execution_kind = prepared["executionKind"]
    world_mode = prepared["worldMode"]
    real_io = _is_real_io_task(prepared)
    sources = list(prepared["files"].values()) if multifile else [prepared["source"]]
    uses_rpc = _uses_host_rpc(sources, "lua")
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")
    init_world = prepared.get("initialWorld") or {}
    init_fs = {_safe_sandbox_rel_path(k): str(v) for k, v in (init_world.get("fs") or {}).items()}
    init_env = {str(k): str(v) for k, v in (init_world.get("env") or {}).items()}

    with tempfile.TemporaryDirectory(prefix="tinker-lua-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        json_file = meta_dir / "__tinker_lua_json.lua"
        json_file.write_text(LUA_JSON_MODULE, encoding="utf-8")
        host_file = meta_dir / "__tinker_lua_host.lua"
        if uses_rpc:
            host_file.write_text(LUA_HOST_MODULE, encoding="utf-8")
        trace_mod_file = meta_dir / "__tinker_lua_trace.lua"
        if instrument:
            trace_mod_file.write_text(LUA_TRACE_MODULE, encoding="utf-8")

        fn_harness = meta_dir / "__tinker_lua_harness.lua"
        cli_harness = meta_dir / "__tinker_lua_cli_harness.lua"
        if execution_kind == "function":
            fn_harness.write_text(LUA_FUNCTION_HARNESS, encoding="utf-8")
        elif instrument or uses_rpc:
            cli_harness.write_text(LUA_CLI_HARNESS, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            trace_file = (meta_dir / f"trace_{run_idx}.jsonl") if instrument else None
            if trace_file is not None and trace_file.exists():
                trace_file.unlink()

            extra_env: dict[str, str] = {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
                "LUA_PATH": "./?.lua;./?/init.lua;./lib/?.lua;./src/?.lua;;",
            }
            if trace_file is not None:
                extra_env["TINKER_TRACE_FILE"] = str(trace_file)

            if real_io:
                with _RealIoRunContext(
                    prepared,
                    root_dir=root_dir,
                    run_idx=run_idx,
                    extra_env=extra_env,
                    trace_file=trace_file,
                    instrument=instrument,
                ) as io_ctx:
                    sandbox_dir = io_ctx.sandbox_dir
                    script_rel_paths: set[str] = set()
                    if multifile:
                        for rel, content in prepared["files"].items():
                            norm_rel = _safe_sandbox_rel_path(rel)
                            script_rel_paths.add(norm_rel)
                            sp = sandbox_dir / norm_rel
                            sp.parent.mkdir(parents=True, exist_ok=True)
                            sp.write_text(content, encoding="utf-8")
                        entry_rel = _safe_sandbox_rel_path(prepared["entryFile"])
                    else:
                        entry_rel = str(meta_dir / "solution.lua")
                        (meta_dir / "solution.lua").write_text(prepared["source"], encoding="utf-8")
                    io_ctx.add_ignore_paths(script_rel_paths)

                    run_env = dict(io_ctx.run_env)
                    res_file: Path | None = None
                    if execution_kind == "function":
                        args_file = meta_dir / f"args_{run_idx}.json"
                        res_file = meta_dir / f"res_{run_idx}.json"
                        if res_file.exists():
                            res_file.unlink()
                        args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                        run_env["TINKER_LUA_JSON_FILE"] = str(json_file)
                        if uses_rpc:
                            run_env["TINKER_LUA_HOST_FILE"] = str(host_file)
                        if instrument:
                            run_env["TINKER_LUA_TRACE_FILE"] = str(trace_mod_file)
                        run_env["TINKER_LUA_ENTRY_FILE"] = entry_rel
                        run_env["TINKER_LUA_ENTRY_FN"] = str(prepared["entry"])
                        run_env["TINKER_LUA_ARGS_FILE"] = str(args_file)
                        run_env["TINKER_LUA_RESULT_FILE"] = str(res_file)
                        run_env["TINKER_LUA_SANDBOX_DIR"] = str(sandbox_dir)
                        cmd = [lua_bin, str(fn_harness)]
                    else:
                        if instrument or uses_rpc:
                            run_env["TINKER_LUA_JSON_FILE"] = str(json_file)
                            if uses_rpc:
                                run_env["TINKER_LUA_HOST_FILE"] = str(host_file)
                            if instrument:
                                run_env["TINKER_LUA_TRACE_FILE"] = str(trace_mod_file)
                            run_env["TINKER_LUA_ENTRY_FILE"] = entry_rel
                            cmd = [lua_bin, str(cli_harness), *argv]
                        else:
                            cmd = [lua_bin, entry_rel, *argv]

                    run_cmd = io_ctx.wrap_cmd(cmd)
                    extra_calls: list[dict[str, Any]] | None = None
                    if uses_rpc:
                        broker = _HostRpcBroker(
                            world_mode="scripted",
                            initial_world=None,
                            fixture_calls=prepared["fixture"]["calls"],
                            trace_file=trace_file,
                        )
                        proc = _run_binary_with_rpc(
                            run_cmd,
                            cwd=sandbox_dir,
                            stdin_text=stdin_text,
                            timeout_s=timeout_s,
                            extra_env=run_env,
                            broker=broker,
                            inherit_host_env=False,
                        )
                        extra_calls = broker.recorded_calls
                    else:
                        proc = _run_binary_clean_env(
                            run_cmd,
                            cwd=sandbox_dir,
                            stdin_text=stdin_text,
                            timeout_s=timeout_s,
                            env=run_env,
                        )

                    if execution_kind == "cli":
                        outcome: dict[str, Any] = {
                            "kind": "cli",
                            "exitCode": int(proc.returncode),
                            "stdout": io_ctx.normalize_text(proc.stdout),
                            "stderr": io_ctx.normalize_text(proc.stderr),
                        }
                    else:
                        assert res_file is not None
                        if proc.returncode != 0 or not res_file.exists():
                            raise RuntimeError(
                                f"Lua execution failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                            )
                        payload = json.loads(res_file.read_text(encoding="utf-8"))
                        out_kind = payload.get("kind")
                        _demand(out_kind in ("return", "throw"), f"Invalid Lua harness outcome kind: {out_kind!r}")
                        out_args = io_ctx.normalize_value(
                            decode_readable(payload.get("arguments")) if "arguments" in payload else copy.deepcopy(prepared["args"])
                        )
                        out_val = io_ctx.normalize_value(decode_readable(payload.get("value")))
                        outcome = {
                            "kind": out_kind,
                            "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                        }
                    raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                    cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace, extra_recorded_calls=extra_calls)
            else:
                sandbox_dir = root_dir / f"work_{run_idx}"
                sandbox_dir.mkdir(parents=True, exist_ok=True)

                if multifile:
                    for rel, content in prepared["files"].items():
                        norm_rel = _safe_sandbox_rel_path(rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        sp.write_text(content, encoding="utf-8")
                    entry_rel = _safe_sandbox_rel_path(prepared["entryFile"])
                else:
                    entry_rel = "solution.lua"
                    (sandbox_dir / entry_rel).write_text(prepared["source"], encoding="utf-8")

                if execution_kind == "cli" and world_mode == "scripted" and init_fs:
                    for rel, content in init_fs.items():
                        fp = sandbox_dir / rel
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(content, encoding="utf-8")

                if execution_kind == "cli" and world_mode == "scripted" and init_env:
                    extra_env.update(init_env)

                res_file = None
                if execution_kind == "function":
                    args_file = meta_dir / f"args_{run_idx}.json"
                    res_file = meta_dir / f"res_{run_idx}.json"
                    if res_file.exists():
                        res_file.unlink()
                    args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                    extra_env["TINKER_LUA_JSON_FILE"] = str(json_file)
                    if uses_rpc:
                        extra_env["TINKER_LUA_HOST_FILE"] = str(host_file)
                    if instrument:
                        extra_env["TINKER_LUA_TRACE_FILE"] = str(trace_mod_file)
                    extra_env["TINKER_LUA_ENTRY_FILE"] = entry_rel
                    extra_env["TINKER_LUA_ENTRY_FN"] = str(prepared["entry"])
                    extra_env["TINKER_LUA_ARGS_FILE"] = str(args_file)
                    extra_env["TINKER_LUA_RESULT_FILE"] = str(res_file)
                    extra_env["TINKER_LUA_SANDBOX_DIR"] = str(sandbox_dir)
                    cmd = [lua_bin, str(fn_harness)]
                else:
                    if instrument or uses_rpc:
                        extra_env["TINKER_LUA_JSON_FILE"] = str(json_file)
                        if uses_rpc:
                            extra_env["TINKER_LUA_HOST_FILE"] = str(host_file)
                        if instrument:
                            extra_env["TINKER_LUA_TRACE_FILE"] = str(trace_mod_file)
                        extra_env["TINKER_LUA_ENTRY_FILE"] = entry_rel
                        cmd = [lua_bin, str(cli_harness), *argv]
                    else:
                        cmd = [lua_bin, entry_rel, *argv]

                broker = _HostRpcBroker(
                    world_mode=world_mode,
                    initial_world=prepared.get("initialWorld"),
                    fixture_calls=prepared["fixture"]["calls"],
                    trace_file=trace_file,
                )

                if uses_rpc:
                    proc = _run_binary_with_rpc(
                        cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        extra_env=extra_env,
                        broker=broker,
                    )
                else:
                    proc = _run_binary_clean_env(
                        cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        env=_native_host_env(extra_env),
                        label="Lua",
                    )

                if execution_kind == "cli":
                    outcome = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": proc.stdout,
                        "stderr": proc.stderr,
                    }
                else:
                    assert res_file is not None
                    if proc.returncode != 0 or not res_file.exists():
                        raise RuntimeError(
                            f"Lua execution failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                        )
                    payload = json.loads(res_file.read_text(encoding="utf-8"))
                    out_kind = payload.get("kind")
                    _demand(out_kind in ("return", "throw"), f"Invalid Lua harness outcome kind: {out_kind!r}")
                    out_args = decode_readable(payload.get("arguments")) if "arguments" in payload else copy.deepcopy(prepared["args"])
                    out_val = decode_readable(payload.get("value"))
                    outcome = {
                        "kind": out_kind,
                        "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                    }

                raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                cur = {
                    "outcome": outcome,
                    "effects": broker.effects,
                    "recordedCalls": broker.recorded_calls,
                    "finalWorld": broker.snapshot(),
                    "rawTrace": raw_trace,
                }
            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic Lua outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic Lua effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic Lua world across 2x runs")
        assert first_res is not None
        return first_res


# ---------------------------------------------------------------------------
# jq 1.8.1 Native Standalone Execution & Pipeline-Stage Semantic Tracer
# ---------------------------------------------------------------------------

_JQ_TWO_ARG_OPTS = frozenset({"--arg", "--argjson", "--slurpfile", "--rawfile", "--argfile"})
_JQ_ONE_ARG_OPTS = frozenset({"-L", "--library-path", "--indent"})


def _split_jq_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split jq CLI argv into leading flags (before `-f`) and trailing args (files / `--args`)."""
    leading: list[str] = []
    trailing: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok in ("--", "--args", "--jsonargs"):
            trailing.extend(argv[i:])
            break
        if tok in _JQ_TWO_ARG_OPTS:
            leading.extend(argv[i : min(n, i + 3)])
            i += 3
        elif tok in _JQ_ONE_ARG_OPTS:
            leading.extend(argv[i : min(n, i + 2)])
            i += 2
        elif tok.startswith("-") and tok != "-":
            leading.append(tok)
            i += 1
        else:
            trailing.extend(argv[i:])
            break
    return leading, trailing


def _execute_jq_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    jq_bin = _resolve_jq_bin()
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    world_mode = prepared["worldMode"]
    real_io = _is_real_io_task(prepared)
    init_world = prepared.get("initialWorld") or {}
    init_fs = {_safe_sandbox_rel_path(k): str(v) for k, v in (init_world.get("fs") or {}).items()}
    init_env = {str(k): str(v) for k, v in (init_world.get("env") or {}).items()}
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")
    leading_opts, trailing_args = _split_jq_argv(argv)

    with tempfile.TemporaryDirectory(prefix="tinker-jq-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            if real_io:
                with _RealIoRunContext(
                    prepared,
                    root_dir=root_dir,
                    run_idx=run_idx,
                    extra_env={},
                    trace_file=None,
                    instrument=instrument,
                ) as io_ctx:
                    sandbox_dir = io_ctx.sandbox_dir
                    script_rel_paths: set[str] = set()
                    lib_dirs: list[Path] = []
                    if multifile:
                        entry_rel = _safe_sandbox_rel_path(prepared["entryFile"])
                        seen_dirs: set[Path] = set()
                        for rel, content in sorted(prepared["files"].items()):
                            norm_rel = _safe_sandbox_rel_path(rel)
                            script_rel_paths.add(norm_rel)
                            sp = sandbox_dir / norm_rel
                            sp.parent.mkdir(parents=True, exist_ok=True)
                            is_lib = norm_rel != entry_rel
                            src_text = (
                                instrument_jq_source(content, is_library=is_lib)
                                if (instrument and norm_rel.endswith(".jq"))
                                else content
                            )
                            sp.write_text(src_text, encoding="utf-8")
                            if norm_rel.endswith(".jq") and sp.parent not in seen_dirs:
                                seen_dirs.add(sp.parent)
                                lib_dirs.append(sp.parent)
                        if sandbox_dir not in seen_dirs:
                            lib_dirs.insert(0, sandbox_dir)
                        entry_path = sandbox_dir / entry_rel
                    else:
                        src_text = instrument_jq_source(prepared["source"], is_library=False) if instrument else prepared["source"]
                        entry_path = meta_dir / f"main_{run_idx}.jq"
                        entry_path.write_text(src_text, encoding="utf-8")
                    io_ctx.add_ignore_paths(script_rel_paths)

                    cmd: list[str] = [jq_bin, *leading_opts]
                    for ld in lib_dirs:
                        cmd.extend(["-L", str(ld)])
                    cmd.extend(["-f", str(entry_path)])
                    if trailing_args:
                        cmd.extend(trailing_args)

                    run_cmd = io_ctx.wrap_cmd(cmd)
                    proc = _run_binary_clean_env(
                        run_cmd,
                        cwd=sandbox_dir,
                        stdin_text=stdin_text,
                        timeout_s=timeout_s,
                        env=io_ctx.run_env,
                    )
                    if instrument:
                        raw_trace, clean_stderr = extract_jq_trace_and_stderr(proc.stderr)
                    else:
                        raw_trace, clean_stderr = "", proc.stderr

                    outcome: dict[str, Any] = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": io_ctx.normalize_text(proc.stdout),
                        "stderr": io_ctx.normalize_text(clean_stderr),
                    }
                    cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace)
            else:
                sandbox_dir = root_dir / f"work_{run_idx}"
                tmp_dir = root_dir / f"tmp_{run_idx}"
                sandbox_dir.mkdir(parents=True, exist_ok=True)
                tmp_dir.mkdir(parents=True, exist_ok=True)

                script_rel_paths = set()
                lib_dirs = []
                if multifile:
                    entry_rel = _safe_sandbox_rel_path(prepared["entryFile"])
                    seen_dirs = set()
                    for rel, content in sorted(prepared["files"].items()):
                        norm_rel = _safe_sandbox_rel_path(rel)
                        script_rel_paths.add(norm_rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        is_lib = norm_rel != entry_rel
                        src_text = (
                            instrument_jq_source(content, is_library=is_lib)
                            if (instrument and norm_rel.endswith(".jq"))
                            else content
                        )
                        sp.write_text(src_text, encoding="utf-8")
                        if norm_rel.endswith(".jq") and sp.parent not in seen_dirs:
                            seen_dirs.add(sp.parent)
                            lib_dirs.append(sp.parent)
                    if sandbox_dir not in seen_dirs:
                        lib_dirs.insert(0, sandbox_dir)
                    entry_path = sandbox_dir / entry_rel
                else:
                    src_text = instrument_jq_source(prepared["source"], is_library=False) if instrument else prepared["source"]
                    entry_path = meta_dir / f"main_{run_idx}.jq"
                    entry_path.write_text(src_text, encoding="utf-8")

                for rel, content in init_fs.items():
                    fp = sandbox_dir / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(content, encoding="utf-8")

                cmd = [jq_bin, *leading_opts]
                for ld in lib_dirs:
                    cmd.extend(["-L", str(ld)])
                cmd.extend(["-f", str(entry_path)])
                if trailing_args:
                    cmd.extend(trailing_args)

                env: dict[str, str] = {
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "LC_ALL": "C",
                    "LANG": "C",
                    "TZ": "UTC",
                    "HOME": str(sandbox_dir),
                    "TMPDIR": str(tmp_dir),
                }
                env.update(init_env)

                proc = _run_binary_clean_env(
                    cmd,
                    cwd=sandbox_dir,
                    stdin_text=stdin_text,
                    timeout_s=timeout_s,
                    env=env,
                    label="jq",
                )

                if instrument:
                    raw_trace, clean_stderr = extract_jq_trace_and_stderr(proc.stderr)
                else:
                    raw_trace, clean_stderr = "", proc.stderr

                final_fs = _snapshot_sandbox_fs(sandbox_dir, script_rel_paths)
                outcome = {
                    "kind": "cli",
                    "exitCode": int(proc.returncode),
                    "stdout": proc.stdout,
                    "stderr": clean_stderr,
                }

                effects: list[dict[str, Any]] = []
                recorded_calls: list[dict[str, Any]] = []
                final_world: dict[str, Any] | None = None
                if world_mode == "stateful":
                    call_seq = 0

                    def _rec_jq_world_call(op: str, c_args: list[Any], c_val: Any) -> None:
                        nonlocal call_seq
                        cid = call_seq
                        call_seq += 1
                        ag = describe_graph(c_args)
                        effects.append({"kind": "dispatch", "call": cid, "operation": op, "arguments": ag})
                        effects.append({
                            "kind": "settlement",
                            "call": cid,
                            "operation": op,
                            "status": "fulfilled",
                            "result": describe_graph([c_val], allow_exceptions=True),
                        })
                        recorded_calls.append({
                            "operation": op,
                            "arguments": copy.deepcopy(c_args),
                            "argumentGraph": ag,
                            "status": "fulfilled",
                            "result": copy.deepcopy(c_val),
                        })

                    num_reads = 0
                    for ek in sorted(init_env.keys()):
                        _rec_jq_world_call("env.get", [ek], init_env[ek])
                        num_reads += 1
                    for fp_rel in sorted(init_fs.keys()):
                        _rec_jq_world_call("fs.readText", [fp_rel], init_fs[fp_rel])
                        num_reads += 1
                    final_world = {"fs": final_fs}
                    if instrument and num_reads > 0 and raw_trace:
                        raw_trace = ('{"ev":"turn_split"}\n' * num_reads) + raw_trace

                cur = {
                    "outcome": outcome,
                    "effects": effects,
                    "recordedCalls": recorded_calls,
                    "finalWorld": final_world,
                    "rawTrace": raw_trace,
                }
            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic jq outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic jq effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic jq world across 2x runs")
        assert first_res is not None
        return first_res


# ---------------------------------------------------------------------------
# Zig 0.14.0 Compilation, Host RPC Module, Comptime Driver & Native Runner
# ---------------------------------------------------------------------------

_ZIG_BIN_CACHE_LOCK = threading.Lock()
_ZIG_CACHE_ROOT = Path("/tmp/tinker-zig-cache")
_ZIG_MAX_CACHED_BINS = 64


def _resolve_zig_bin() -> str:
    found = shutil.which("zig")
    if found:
        return found
    local_bin = Path.home() / ".local/bin/zig"
    if local_bin.is_file():
        return str(local_bin)
    raise RuntimeError("zig binary not found in PATH or ~/.local/bin/zig")


def _build_zig_host_module(*, instrumented: bool) -> str:
    trace_imp = 'const __tinker_zig_trace = @import("__tinker_zig_trace");\n' if instrumented else ""
    trace_flush = "    __tinker_zig_trace.flush();\n" if instrumented else ""
    return (
        'const std = @import("std");\n'
        + trace_imp
        + r"""
pub const HttpResponse = struct {
    status: i64,
    body: []const u8,
};

fn getFd(comptime name: []const u8) !std.posix.fd_t {
    const raw = std.posix.getenv(name) orelse return error.MissingHostFd;
    return try std.fmt.parseInt(std.posix.fd_t, raw, 10);
}

fn rpcCall(alloc: std.mem.Allocator, op: []const u8, args_json: []const u8) !std.json.Value {
"""
        + trace_flush
        + r"""    const wfd = try getFd("TINKER_HOST_REQ_FD");
    const rfd = try getFd("TINKER_HOST_RESP_FD");
    const wfile = std.fs.File{ .handle = wfd };
    const rfile = std.fs.File{ .handle = rfd };

    var req_buf = std.ArrayList(u8).init(alloc);
    const w = req_buf.writer();
    try w.writeAll("{\"op\":");
    try std.json.stringify(op, .{}, w);
    try w.writeAll(",\"args\":");
    try w.writeAll(args_json);
    try w.writeAll("}\n");
    try wfile.writeAll(req_buf.items);

    const line = try rfile.reader().readUntilDelimiterAlloc(alloc, '\n', 4 * 1024 * 1024);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, line, .{});
    const obj = parsed.value.object;
    if (obj.get("status")) |st| {
        if (st == .string and std.mem.eql(u8, st.string, "throw")) {
            return error.HostError;
        }
    }
    return obj.get("value") orelse std.json.Value.null;
}

pub fn envGet(alloc: std.mem.Allocator, key: []const u8) !?[]const u8 {
    var abuf = std.ArrayList(u8).init(alloc);
    try abuf.writer().writeByte('[');
    try std.json.stringify(key, .{}, abuf.writer());
    try abuf.writer().writeByte(']');
    const val = try rpcCall(alloc, "env.get", abuf.items);
    return switch (val) {
        .null => null,
        .string => |s| try alloc.dupe(u8, s),
        else => error.InvalidHostResponse,
    };
}

pub fn fsReadText(alloc: std.mem.Allocator, path: []const u8) ![]const u8 {
    var abuf = std.ArrayList(u8).init(alloc);
    try abuf.writer().writeByte('[');
    try std.json.stringify(path, .{}, abuf.writer());
    try abuf.writer().writeByte(']');
    const val = try rpcCall(alloc, "fs.readText", abuf.items);
    return switch (val) {
        .string => |s| try alloc.dupe(u8, s),
        else => error.InvalidHostResponse,
    };
}

pub fn fsWriteText(path: []const u8, text: []const u8) !void {
    var stack_buf: [65536]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const alloc = fba.allocator();
    var abuf = std.ArrayList(u8).init(alloc);
    const w = abuf.writer();
    try w.writeByte('[');
    try std.json.stringify(path, .{}, w);
    try w.writeByte(',');
    try std.json.stringify(text, .{}, w);
    try w.writeByte(']');
    _ = try rpcCall(alloc, "fs.writeText", abuf.items);
}

pub fn fsExists(path: []const u8) !bool {
    var stack_buf: [16384]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const alloc = fba.allocator();
    var abuf = std.ArrayList(u8).init(alloc);
    try abuf.writer().writeByte('[');
    try std.json.stringify(path, .{}, abuf.writer());
    try abuf.writer().writeByte(']');
    const val = try rpcCall(alloc, "fs.exists", abuf.items);
    return switch (val) {
        .bool => |b| b,
        else => false,
    };
}

pub fn kvGet(alloc: std.mem.Allocator, key: []const u8) !?[]const u8 {
    var abuf = std.ArrayList(u8).init(alloc);
    try abuf.writer().writeByte('[');
    try std.json.stringify(key, .{}, abuf.writer());
    try abuf.writer().writeByte(']');
    const val = try rpcCall(alloc, "kv.get", abuf.items);
    return switch (val) {
        .null => null,
        .string => |s| try alloc.dupe(u8, s),
        .integer => |n| try std.fmt.allocPrint(alloc, "{d}", .{n}),
        .bool => |b| try alloc.dupe(u8, if (b) "true" else "false"),
        else => error.InvalidHostResponse,
    };
}

pub fn kvGetInt(key: []const u8) !?i64 {
    var stack_buf: [16384]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const alloc = fba.allocator();
    var abuf = std.ArrayList(u8).init(alloc);
    try abuf.writer().writeByte('[');
    try std.json.stringify(key, .{}, abuf.writer());
    try abuf.writer().writeByte(']');
    const val = try rpcCall(alloc, "kv.get", abuf.items);
    return switch (val) {
        .null => null,
        .integer => |n| n,
        .string => |s| try std.fmt.parseInt(i64, s, 10),
        else => error.InvalidHostResponse,
    };
}

pub fn kvSet(key: []const u8, val: []const u8) !void {
    var stack_buf: [65536]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const alloc = fba.allocator();
    var abuf = std.ArrayList(u8).init(alloc);
    const w = abuf.writer();
    try w.writeByte('[');
    try std.json.stringify(key, .{}, w);
    try w.writeByte(',');
    try std.json.stringify(val, .{}, w);
    try w.writeByte(']');
    _ = try rpcCall(alloc, "kv.set", abuf.items);
}

pub fn kvSetInt(key: []const u8, val: i64) !void {
    var stack_buf: [16384]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const alloc = fba.allocator();
    var abuf = std.ArrayList(u8).init(alloc);
    const w = abuf.writer();
    try w.writeByte('[');
    try std.json.stringify(key, .{}, w);
    try w.print(",{d}]", .{val});
    _ = try rpcCall(alloc, "kv.set", abuf.items);
}

pub fn httpRequest(alloc: std.mem.Allocator, method: []const u8, url: []const u8, body: ?[]const u8) !HttpResponse {
    var abuf = std.ArrayList(u8).init(alloc);
    const w = abuf.writer();
    try w.writeAll("[{\"method\":");
    try std.json.stringify(method, .{}, w);
    try w.writeAll(",\"url\":");
    try std.json.stringify(url, .{}, w);
    if (body) |b| {
        try w.writeAll(",\"body\":");
        try std.json.stringify(b, .{}, w);
    }
    try w.writeAll("}]");
    const val = try rpcCall(alloc, "http.request", abuf.items);
    const obj = val.object;
    const status_val = obj.get("status") orelse return error.InvalidHostResponse;
    const body_val = obj.get("body");
    const body_str = if (body_val) |bv| (if (bv == .string) try alloc.dupe(u8, bv.string) else "") else "";
    return HttpResponse{
        .status = status_val.integer,
        .body = body_str,
    };
}

pub fn httpGet(alloc: std.mem.Allocator, url: []const u8) !HttpResponse {
    return httpRequest(alloc, "GET", url, null);
}

pub const env_get = envGet;
pub const fs_read_text = fsReadText;
pub const fs_write_text = fsWriteText;
pub const fs_exists = fsExists;
pub const kv_get = kvGet;
pub const kv_get_int = kvGetInt;
pub const kv_set = kvSet;
pub const kv_set_int = kvSetInt;
pub const http_request = httpRequest;
pub const http_get = httpGet;
"""
    )


def _build_zig_function_driver(entry: str, *, instrumented: bool) -> str:
    trace_imp = 'const __tinker_zig_trace = @import("__tinker_zig_trace");\n' if instrumented else ""
    trace_flush = "    __tinker_zig_trace.flush();\n" if instrumented else ""
    return (
        'const std = @import("std");\n'
        'const user = @import("user_entry");\n'
        + trace_imp
        + r"""
fn fromJson(comptime T: type, alloc: std.mem.Allocator, val: std.json.Value) !T {
    const info = @typeInfo(T);
    switch (info) {
        .int => {
            return switch (val) {
                .integer => |n| @intCast(n),
                .float => |f| @intFromFloat(f),
                else => error.InvalidType,
            };
        },
        .float => {
            return switch (val) {
                .float => |f| @floatCast(f),
                .integer => |n| @floatFromInt(n),
                else => error.InvalidType,
            };
        },
        .bool => return switch (val) {
            .bool => |b| b,
            else => error.InvalidType,
        },
        .optional => |opt| {
            if (val == .null) return null;
            return try fromJson(opt.child, alloc, val);
        },
        .@"enum" => {
            if (val != .string) return error.InvalidType;
            return std.meta.stringToEnum(T, val.string) orelse error.InvalidEnumTag;
        },
        .array => |arr| {
            var out: T = undefined;
            if (arr.child == u8 and val == .string and val.string.len == arr.len) {
                @memcpy(&out, val.string);
                return out;
            }
            const items = val.array.items;
            if (items.len != arr.len) return error.InvalidArrayLen;
            for (items, 0..) |item, i| {
                out[i] = try fromJson(arr.child, alloc, item);
            }
            return out;
        },
        .pointer => |ptr| {
            if (ptr.size == .slice) {
                if (ptr.child == u8 and val == .string) {
                    return try alloc.dupe(u8, val.string);
                }
                const items = val.array.items;
                var out = try alloc.alloc(ptr.child, items.len);
                for (items, 0..) |item, i| {
                    out[i] = try fromJson(ptr.child, alloc, item);
                }
                return out;
            }
            @compileError("Unsupported pointer param type: " ++ @typeName(T));
        },
        .@"struct" => |st| {
            if (val != .object) return error.InvalidType;
            var out: T = undefined;
            inline for (st.fields) |f| {
                if (val.object.get(f.name)) |fv| {
                    @field(out, f.name) = try fromJson(f.type, alloc, fv);
                } else if (f.default_value_ptr) |dp| {
                    const typed: *const f.type = @ptrCast(@alignCast(dp));
                    @field(out, f.name) = typed.*;
                } else {
                    return error.MissingField;
                }
            }
            return out;
        },
        else => @compileError("Unsupported param type: " ++ @typeName(T)),
    }
}

fn writeJsonVal(writer: anytype, val: anytype) !void {
    const T = @TypeOf(val);
    const info = @typeInfo(T);
    switch (info) {
        .void => try writer.writeAll("null"),
        .bool => try writer.writeAll(if (val) "true" else "false"),
        .int, .comptime_int => try writer.print("{d}", .{val}),
        .float, .comptime_float => try std.json.stringify(val, .{}, writer),
        .optional => {
            if (val) |inner| {
                try writeJsonVal(writer, inner);
            } else {
                try writer.writeAll("null");
            }
        },
        .@"enum" => try std.json.stringify(@tagName(val), .{}, writer),
        .pointer => |ptr| {
            if (ptr.size == .slice) {
                if (ptr.child == u8) {
                    try std.json.stringify(val, .{}, writer);
                    return;
                }
                try writer.writeByte('[');
                for (val, 0..) |item, i| {
                    if (i > 0) try writer.writeByte(',');
                    try writeJsonVal(writer, item);
                }
                try writer.writeByte(']');
                return;
            }
            try std.json.stringify(val, .{}, writer);
        },
        .array => {
            try writer.writeByte('[');
            for (val, 0..) |item, i| {
                if (i > 0) try writer.writeByte(',');
                try writeJsonVal(writer, item);
            }
            try writer.writeByte(']');
        },
        .@"struct" => |st| {
            if (st.is_tuple) {
                try writer.writeByte('[');
                inline for (st.fields, 0..) |f, i| {
                    if (i > 0) try writer.writeByte(',');
                    try writeJsonVal(writer, @field(val, f.name));
                }
                try writer.writeByte(']');
            } else {
                try writer.writeByte('{');
                inline for (st.fields, 0..) |f, i| {
                    if (i > 0) try writer.writeByte(',');
                    try std.json.stringify(f.name, .{}, writer);
                    try writer.writeByte(':');
                    try writeJsonVal(writer, @field(val, f.name));
                }
                try writer.writeByte('}');
            }
        },
        .@"union" => |un| {
            if (un.tag_type != null) {
                switch (val) {
                    inline else => |payload, tag| {
                        try writer.writeAll("{\"tag\":");
                        try std.json.stringify(@tagName(tag), .{}, writer);
                        if (@TypeOf(payload) != void) {
                            try writer.writeAll(",\"value\":");
                            try writeJsonVal(writer, payload);
                        }
                        try writer.writeByte('}');
                    },
                }
            } else {
                try writer.writeAll("null");
            }
        },
        else => try std.json.stringify(val, .{}, writer),
    }
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args_path = std.posix.getenv("TINKER_ARGS_FILE") orelse return error.MissingArgsFile;
    const res_path = std.posix.getenv("TINKER_RESULT_FILE") orelse return error.MissingResultFile;

    const raw_args = try std.fs.cwd().readFileAlloc(alloc, args_path, 4 * 1024 * 1024);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw_args, .{});
    const arr = parsed.value.array.items;

"""
        + f"    const entry_fn = user.{entry};\n"
        + r"""    const FnInfo = @typeInfo(@TypeOf(entry_fn)).@"fn";
    const ArgsTuple = std.meta.ArgsTuple(@TypeOf(entry_fn));
    const has_alloc_first = comptime (FnInfo.params.len > 0 and FnInfo.params[0].type.? == std.mem.Allocator);
    var call_args: ArgsTuple = undefined;
    inline for (FnInfo.params, 0..) |p, idx| {
        const PType = p.type.?;
        if (has_alloc_first and idx == 0) {
            call_args[0] = alloc;
        } else {
            const json_idx = if (has_alloc_first) idx - 1 else idx;
            call_args[idx] = try fromJson(PType, alloc, arr[json_idx]);
        }
    }

    var out_buf = std.ArrayList(u8).init(alloc);
    const w = out_buf.writer();

    const RetT = FnInfo.return_type.?;
    const ret_info = @typeInfo(RetT);
    if (ret_info == .error_union) {
        if (@call(.auto, entry_fn, call_args)) |val| {
"""
        + trace_flush
        + r"""            try w.writeAll("{\"kind\":\"return\",\"arguments\":[");
            var arg_out_idx: usize = 0;
            inline for (FnInfo.params, 0..) |_, idx| {
                if (!(has_alloc_first and idx == 0)) {
                    if (arg_out_idx > 0) try w.writeByte(',');
                    try writeJsonVal(w, call_args[idx]);
                    arg_out_idx += 1;
                }
            }
            try w.writeAll("],\"value\":");
            try writeJsonVal(w, val);
            try w.writeByte('}');
        } else |err| {
"""
        + trace_flush
        + r"""            try w.writeAll("{\"kind\":\"throw\",\"arguments\":[");
            var arg_out_idx: usize = 0;
            inline for (FnInfo.params, 0..) |_, idx| {
                if (!(has_alloc_first and idx == 0)) {
                    if (arg_out_idx > 0) try w.writeByte(',');
                    try writeJsonVal(w, call_args[idx]);
                    arg_out_idx += 1;
                }
            }
            try w.writeAll("],\"value\":{\"name\":\"ZigError\",\"message\":");
            try std.json.stringify(@errorName(err), .{}, w);
            try w.writeAll("}}");
        }
    } else {
        const val = @call(.auto, entry_fn, call_args);
"""
        + trace_flush
        + r"""        try w.writeAll("{\"kind\":\"return\",\"arguments\":[");
        var arg_out_idx: usize = 0;
        inline for (FnInfo.params, 0..) |_, idx| {
            if (!(has_alloc_first and idx == 0)) {
                if (arg_out_idx > 0) try w.writeByte(',');
                try writeJsonVal(w, call_args[idx]);
                arg_out_idx += 1;
            }
        }
        try w.writeAll("],\"value\":");
        try writeJsonVal(w, val);
        try w.writeByte('}');
    }

    var rf = try std.fs.cwd().createFile(res_path, .{});
    defer rf.close();
    try rf.writeAll(out_buf.items);
}
"""
    )


def _prune_zig_bin_cache(bins_dir: Path) -> None:
    try:
        entries = sorted(
            (p for p in bins_dir.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        while len(entries) > _ZIG_MAX_CACHED_BINS:
            victim = entries.pop(0)
            victim.unlink(missing_ok=True)
    except OSError:
        pass


def _execute_zig_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    zig_bin = _resolve_zig_bin()
    timeout_s = max(10.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    local_cache = _ZIG_CACHE_ROOT / "local"
    global_cache = _ZIG_CACHE_ROOT / "global"
    bins_cache = _ZIG_CACHE_ROOT / "bins"
    local_cache.mkdir(parents=True, exist_ok=True)
    global_cache.mkdir(parents=True, exist_ok=True)
    bins_cache.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tinker-zig-") as td:
        build_dir = Path(td)
        src_texts: list[str] = []
        file_map: dict[str, str] = {}
        if multifile:
            entry_rel = prepared["entryFile"]
            for rel, content in sorted(prepared["files"].items()):
                src_texts.append(content)
                if rel != entry_rel:
                    mod_pref = Path(rel).stem
                    out_src = (
                        instrument_zig_source(content, module_prefix=mod_pref)
                        if (instrument and rel.endswith(".zig") and not _skip_vendor_inst(prepared, rel))
                        else content
                    )
                    file_map[rel] = out_src
            entry_src = prepared["files"][entry_rel]
        else:
            entry_rel = "main.zig"
            entry_src = prepared["source"]
            src_texts.append(entry_src)

        needs_host = _uses_host_rpc(src_texts, "zig")
        inst_entry = instrument_zig_source(entry_src) if instrument else entry_src
        if exec_kind == "cli" and instrument and "__tinker_zig_trace" in inst_entry:
            inst_entry = re.sub(
                r"(\bpub\s+fn\s+main\s*\([^)]*\)[^{]*\{)",
                r"\1 defer __tinker_zig_trace.flush();",
                inst_entry,
                count=1,
            )
        file_map[entry_rel] = inst_entry

        cache_payload: dict[str, Any] = {
            "files": file_map,
            "entry_rel": entry_rel,
            "entry": prepared["entry"],
            "exec_kind": exec_kind,
            "instrument": instrument,
            "needs_host": needs_host,
            "opt": "ReleaseSafe",
        }
        bin_key = _sha256(cache_payload)
        cached_bin = bins_cache / f"zig_{bin_key[:24]}"

        with _ZIG_BIN_CACHE_LOCK:
            if not cached_bin.is_file():
                for rel, content in file_map.items():
                    p = build_dir / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content, encoding="utf-8")

                entry_path = build_dir / entry_rel
                trace_path = build_dir / "__tinker_zig_trace.zig"
                if instrument:
                    trace_path.write_text(ZIG_TRACE_HELPER, encoding="utf-8")

                host_src = _build_zig_host_module(instrumented=instrument) if needs_host else None
                host_path = build_dir / "host.zig"
                if host_src is not None:
                    host_path.write_text(host_src, encoding="utf-8")
                    # Also mirror host.zig next to entry_path if entry_path is in a subdirectory
                    if entry_path.parent != build_dir and not (entry_path.parent / "host.zig").exists():
                        (entry_path.parent / "host.zig").write_text(host_src, encoding="utf-8")

                tmp_out_bin = build_dir / "prog"
                comp_cmd: list[str] = [
                    zig_bin,
                    "build-exe",
                    "-O",
                    "ReleaseSafe",
                    f"-femit-bin={tmp_out_bin}",
                ]
                if exec_kind == "function":
                    driver_path = build_dir / "__tinker_zig_driver.zig"
                    driver_path.write_text(
                        _build_zig_function_driver(prepared["entry"], instrumented=instrument),
                        encoding="utf-8",
                    )
                    comp_cmd.extend(["--dep", "user_entry"])
                    if instrument:
                        comp_cmd.extend(["--dep", "__tinker_zig_trace"])
                    comp_cmd.append(f"-Mroot={driver_path}")
                    # user_entry module deps
                    if instrument:
                        comp_cmd.extend(["--dep", "__tinker_zig_trace"])
                    if needs_host:
                        comp_cmd.extend(["--dep", "host"])
                    comp_cmd.append(f"-Muser_entry={entry_path}")
                else:
                    if instrument:
                        comp_cmd.extend(["--dep", "__tinker_zig_trace"])
                    if needs_host:
                        comp_cmd.extend(["--dep", "host"])
                    comp_cmd.append(f"-Mroot={entry_path}")

                if needs_host:
                    if instrument:
                        comp_cmd.extend(["--dep", "__tinker_zig_trace"])
                    comp_cmd.append(f"-Mhost={host_path}")
                if instrument:
                    comp_cmd.append(f"-M__tinker_zig_trace={trace_path}")

                comp_env = dict(os.environ)
                comp_env["ZIG_LOCAL_CACHE_DIR"] = str(local_cache)
                comp_env["ZIG_GLOBAL_CACHE_DIR"] = str(global_cache)
                comp = subprocess.run(
                    comp_cmd,
                    cwd=str(build_dir),
                    env=comp_env,
                    capture_output=True,
                    text=True,
                    timeout=max(45.0, timeout_s),
                    check=False,
                )
                if comp.returncode != 0:
                    raise RuntimeError(f"zig build-exe failed (instrument={instrument}):\n{comp.stderr[:2500]}")
                tmp_cached = bins_cache / f".tmp_{bin_key[:24]}_{os.getpid()}"
                shutil.copy2(tmp_out_bin, tmp_cached)
                tmp_cached.replace(cached_bin)
                _prune_zig_bin_cache(bins_cache)

        bin_path = cached_bin
        cmd = [str(bin_path)]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        return _execute_compiled_runs(
            prepared,
            lang_label="Zig",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=needs_host,
        )


# ---------------------------------------------------------------------------
# Typed Racket / Racket 8.15 Native Runner, Host RPC Module & Function Driver
# ---------------------------------------------------------------------------

def _resolve_racket_bin() -> str:
    local_bin = Path.home() / ".local/bin/racket"
    if local_bin.is_file():
        return str(local_bin)
    found = shutil.which("racket")
    if found:
        return found
    raise RuntimeError("racket binary not found in ~/.local/bin/racket or PATH")


def _build_racket_host_module(*, instrumented: bool) -> str:
    tr_req = '(require "__tinker_racket_trace.rkt")\n' if instrumented else ""
    tr_flush = "  (tinker-flush!)\n" if instrumented else ""
    return (
        "#lang racket/base\n"
        "(require json)\n"
        + tr_req
        + "(provide host-env-get host-fs-read-text host-fs-write-text host-fs-exists\n"
        "         host-kv-get host-kv-get-str host-kv-get-int host-kv-set\n"
        "         host-http-get host-http-request)\n\n"
        "(define __req-port #f)\n"
        "(define __resp-port #f)\n\n"
        "(define (ensure-ports!)\n"
        "  (unless __req-port\n"
        '    (define wfd (getenv "TINKER_HOST_REQ_FD"))\n'
        '    (define rfd (getenv "TINKER_HOST_RESP_FD"))\n'
        '    (set! __req-port (open-output-file (string-append "/proc/self/fd/" wfd) #:exists \'append))\n'
        "    (file-stream-buffer-mode __req-port 'line)\n"
        '    (set! __resp-port (open-input-file (string-append "/proc/self/fd/" rfd)))))\n\n'
        "(define (rpc-call op args)\n"
        + tr_flush
        + "  (ensure-ports!)\n"
        "  (display (jsexpr->string (hasheq 'op op 'args args)) __req-port)\n"
        "  (newline __req-port)\n"
        "  (flush-output __req-port)\n"
        "  (define line (read-line __resp-port 'any))\n"
        '  (when (eof-object? line) (error "Host RPC EOF"))\n'
        "  (define resp (string->jsexpr line))\n"
        '  (when (equal? (hash-ref resp \'status "") "rejected")\n'
        '    (define err (hash-ref resp \'value (hasheq)))\n'
        '    (error (if (hash? err) (format "~a: ~a" (hash-ref err \'name "HostError") (hash-ref err \'message "")) (format "~a" err))))\n'
        "  (hash-ref resp 'value 'null))\n\n"
        "(define (host-env-get k)\n"
        '  (define v (rpc-call "env.get" (list k)))\n'
        "  (if (eq? v 'null) #f v))\n\n"
        "(define (host-fs-read-text p)\n"
        '  (rpc-call "fs.readText" (list p)))\n\n'
        "(define (host-fs-write-text p txt)\n"
        '  (rpc-call "fs.writeText" (list p txt))\n'
        "  (void))\n\n"
        "(define (host-fs-exists p)\n"
        '  (and (rpc-call "fs.exists" (list p)) #t))\n\n'
        "(define (host-kv-get k)\n"
        '  (define v (rpc-call "kv.get" (list k)))\n'
        "  (if (eq? v 'null) #f v))\n\n"
        "(define (host-kv-get-str k)\n"
        "  (define v (host-kv-get k))\n"
        "  (cond [(string? v) v] [(not v) #f] [else (format \"~a\" v)]))\n\n"
        "(define (host-kv-get-int k)\n"
        "  (define v (host-kv-get k))\n"
        "  (cond [(exact-integer? v) v] [(number? v) (inexact->exact (truncate v))] [else #f]))\n\n"
        "(define (host-kv-set k v)\n"
        '  (rpc-call "kv.set" (list k v))\n'
        "  (void))\n\n"
        "(define (host-http-request method url [body #f])\n"
        "  (define req (if body (hasheq 'method method 'url url 'body body) (hasheq 'method method 'url url)))\n"
        '  (rpc-call "http.request" (list req)))\n\n'
        "(define (host-http-get url)\n"
        '  (host-http-request "GET" url #f))\n'
    )


def _build_racket_function_driver(entry_rel: str, entry_fn: str, *, instrumented: bool) -> str:
    tr_req = '(require "__tinker_racket_trace.rkt")\n' if instrumented else ""
    tr_flush = "  (tinker-flush!)\n" if instrumented else ""
    return (
        "#lang racket/base\n"
        "(require json racket/file)\n"
        + tr_req
        + f'(require "{entry_rel}")\n\n'
        "(define (val->js v)\n"
        "  (cond\n"
        "    [(eq? v 'null) 'null]\n"
        "    [(void? v) 'null]\n"
        "    [(boolean? v) v]\n"
        "    [(exact-integer? v) v]\n"
        "    [(real? v) (exact->inexact v)]\n"
        "    [(string? v) v]\n"
        "    [(symbol? v) (symbol->string v)]\n"
        "    [(null? v) '()]\n"
        "    [(list? v) (map val->js v)]\n"
        "    [(pair? v) (list (val->js (car v)) (val->js (cdr v)))]\n"
        "    [(vector? v) (map val->js (vector->list v))]\n"
        "    [(hash? v)\n"
        "     (for/hasheq ([(k val) (in-hash v)])\n"
        '       (values (if (symbol? k) k (string->symbol (format "~a" k))) (val->js val)))]\n'
        '    [else (format "~a" v)]))\n\n'
        '(define args-path (getenv "TINKER_ARGS_FILE"))\n'
        '(define res-path (getenv "TINKER_RESULT_FILE"))\n'
        "(define raw-args (string->jsexpr (file->string args-path)))\n"
        "(define out-obj\n"
        "  (with-handlers ([exn:fail?\n"
        "                   (lambda (e)\n"
        + tr_flush
        + "                     (hasheq 'kind \"throw\" 'arguments raw-args\n"
        '                             \'value (hasheq \'name "RacketError" \'message (exn-message e))))])\n'
        f"    (define res (apply {entry_fn} raw-args))\n"
        + tr_flush
        + "    (hasheq 'kind \"return\" 'arguments raw-args 'value (val->js res))))\n"
        "(call-with-output-file res-path\n"
        "  (lambda (out) (display (jsexpr->string out-obj) out))\n"
        "  #:exists 'replace)\n"
    )


def _ensure_racket_provide(source: str, entry_fn: str) -> str:
    if re.search(rf"\(\s*provide\b[^)]*\b{re.escape(entry_fn)}\b", source) or "(all-defined-out)" in source:
        return source
    return source.rstrip() + f"\n(provide {entry_fn})\n"


def _execute_racket_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    racket_bin = _resolve_racket_bin()
    timeout_s = max(15.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-racket-") as td:
        build_dir = Path(td)
        src_texts: list[str] = []
        if multifile:
            entry_rel = prepared["entryFile"]
            for rel, content in sorted(prepared["files"].items()):
                src_texts.append(content)
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                depth = len(Path(rel).parent.parts)
                rel_trace = ("../" * depth) + "__tinker_racket_trace.rkt"
                out_src = content
                if rel == entry_rel and exec_kind == "function":
                    out_src = _ensure_racket_provide(out_src, prepared["entry"])
                if instrument and rel.endswith((".rkt", ".ss", ".scm")) and not _skip_vendor_inst(prepared, rel):
                    mod_pref = "" if rel == entry_rel else Path(rel).stem
                    out_src = instrument_racket_source(out_src, module_prefix=mod_pref, trace_rel_path=rel_trace)
                p.write_text(out_src, encoding="utf-8")
        else:
            entry_rel = "main.rkt"
            src = prepared["source"]
            src_texts.append(src)
            if exec_kind == "function":
                src = _ensure_racket_provide(src, prepared["entry"])
            if instrument:
                src = instrument_racket_source(src, trace_rel_path="__tinker_racket_trace.rkt")
            (build_dir / entry_rel).write_text(src, encoding="utf-8")

        needs_host = _uses_host_rpc(src_texts, "racket")
        if instrument:
            (build_dir / "__tinker_racket_trace.rkt").write_text(RACKET_TRACE_MODULE, encoding="utf-8")
        if needs_host:
            host_src = _build_racket_host_module(instrumented=instrument)
            (build_dir / "host.rkt").write_text(host_src, encoding="utf-8")
            entry_parent = (build_dir / entry_rel).parent
            if entry_parent != build_dir and not (entry_parent / "host.rkt").exists():
                depth = len(Path(entry_rel).parent.parts)
                sub_host = host_src.replace('"__tinker_racket_trace.rkt"', f'"{"../" * depth}__tinker_racket_trace.rkt"')
                (entry_parent / "host.rkt").write_text(sub_host, encoding="utf-8")

        if exec_kind == "function":
            driver_path = build_dir / "__tinker_racket_driver.rkt"
            driver_path.write_text(
                _build_racket_function_driver(entry_rel, prepared["entry"], instrumented=instrument),
                encoding="utf-8",
            )
            run_target = str(driver_path)
        else:
            run_target = str(build_dir / entry_rel)

        cmd = [racket_bin, run_target]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        return _execute_compiled_runs(
            prepared,
            lang_label="Racket",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=needs_host,
        )


# ---------------------------------------------------------------------------
# Haskell GHC 9.10.1 (`runghc`) Native Runner, TinkerJson, Host RPC & Driver
# ---------------------------------------------------------------------------

def _resolve_runghc_bin() -> str:
    local_bin = Path.home() / ".local/bin/runghc"
    if local_bin.is_file():
        return str(local_bin)
    found = shutil.which("runghc")
    if found:
        return found
    raise RuntimeError("runghc binary not found in ~/.local/bin/runghc or PATH")


_HASKELL_JSON_MODULE = r"""{-# LANGUAGE FlexibleInstances, UndecidableInstances #-}
module TinkerJson
  ( JVal(..)
  , parseJson
  , encodeJson
  , ToJson(..)
  , FromJson(..)
  , TinkerEval(..)
  ) where

import Data.Char (chr, digitToInt, isDigit, isHexDigit, isSpace, ord)
import Data.List (intercalate)
import qualified Data.Map.Strict as M
import Numeric (showHex)

data JVal
  = JNull
  | JBool Bool
  | JInt Integer
  | JNum Double
  | JStr String
  | JArr [JVal]
  | JObj [(String, JVal)]
  deriving (Eq, Show)

escStr :: String -> String
escStr s = "\"" ++ concatMap esc s ++ "\""
  where
    esc '"'  = "\\\""
    esc '\\' = "\\\\"
    esc '\n' = "\\n"
    esc '\r' = "\\r"
    esc '\t' = "\\t"
    esc c
      | ord c < 32 = "\\u" ++ pad4 (showHex (ord c) "")
      | otherwise  = [c]
    pad4 cs = replicate (max 0 (4 - length cs)) '0' ++ cs

encodeJson :: JVal -> String
encodeJson JNull = "null"
encodeJson (JBool True) = "true"
encodeJson (JBool False) = "false"
encodeJson (JInt n) = show n
encodeJson (JNum d)
  | isNaN d || isInfinite d = "null"
  | otherwise = show d
encodeJson (JStr s) = escStr s
encodeJson (JArr xs) = "[" ++ intercalate "," (map encodeJson xs) ++ "]"
encodeJson (JObj kvs) = "{" ++ intercalate "," [escStr k ++ ":" ++ encodeJson v | (k, v) <- kvs] ++ "}"

parseJson :: String -> JVal
parseJson input =
  case parseVal (dropWhile isSpace input) of
    (v, rest) | null (dropWhile isSpace rest) -> v
    _ -> error ("Invalid JSON: " ++ take 80 input)

parseVal :: String -> (JVal, String)
parseVal ('n':'u':'l':'l':r) = (JNull, r)
parseVal ('t':'r':'u':'e':r) = (JBool True, r)
parseVal ('f':'a':'l':'s':'e':r) = (JBool False, r)
parseVal ('"':r) = let (s, rest) = parseStr r in (JStr s, rest)
parseVal ('[':r) = parseArr (dropWhile isSpace r)
parseVal ('{':r) = parseObj (dropWhile isSpace r)
parseVal s@(c:_) | c == '-' || isDigit c = parseNum s
parseVal s = error ("Unexpected JSON token: " ++ take 40 s)

parseStr :: String -> (String, String)
parseStr ('"':r) = ("", r)
parseStr ('\\':c:r) =
  case c of
    '"'  -> let (s, rest) = parseStr r in ('"' : s, rest)
    '\\' -> let (s, rest) = parseStr r in ('\\' : s, rest)
    '/'  -> let (s, rest) = parseStr r in ('/' : s, rest)
    'n'  -> let (s, rest) = parseStr r in ('\n' : s, rest)
    'r'  -> let (s, rest) = parseStr r in ('\r' : s, rest)
    't'  -> let (s, rest) = parseStr r in ('\t' : s, rest)
    'b'  -> let (s, rest) = parseStr r in ('\b' : s, rest)
    'f'  -> let (s, rest) = parseStr r in ('\f' : s, rest)
    'u'  ->
      let (hex, r') = splitAt 4 r
          code = foldl (\acc h -> acc * 16 + digitToInt h) 0 hex
          (s, rest) = parseStr r'
      in if length hex == 4 && all isHexDigit hex then (chr code : s, rest) else error "Bad \\u escape"
    _ -> error ("Bad escape: \\" ++ [c])
parseStr (c:r) = let (s, rest) = parseStr r in (c : s, rest)
parseStr [] = error "Unterminated JSON string"

parseArr :: String -> (JVal, String)
parseArr (']':r) = (JArr [], r)
parseArr s = go [] s
  where
    go acc cur =
      let (v, r1) = parseVal (dropWhile isSpace cur)
          r2 = dropWhile isSpace r1
      in case r2 of
           (',':r3) -> go (v : acc) r3
           (']':r3) -> (JArr (reverse (v : acc)), r3)
           _ -> error ("Expected , or ] in JSON array near: " ++ take 30 r2)

parseObj :: String -> (JVal, String)
parseObj ('}':r) = (JObj [], r)
parseObj s = go [] s
  where
    go acc cur =
      case dropWhile isSpace cur of
        ('"':r0) ->
          let (k, r1) = parseStr r0
          in case dropWhile isSpace r1 of
               (':':r2) ->
                 let (v, r3) = parseVal (dropWhile isSpace r2)
                 in case dropWhile isSpace r3 of
                      (',':r4) -> go ((k, v) : acc) r4
                      ('}':r4) -> (JObj (reverse ((k, v) : acc)), r4)
                      other -> error ("Expected , or } in JSON object near: " ++ take 30 other)
               other -> error ("Expected : in JSON object near: " ++ take 30 other)
        other -> error ("Expected JSON key near: " ++ take 30 other)

parseNum :: String -> (JVal, String)
parseNum s =
  let (tok, rest) = span (\c -> isDigit c || c `elem` "-+.eE") s
  in if any (`elem` ".eE") tok
       then (JNum (read tok), rest)
       else (JInt (read tok), rest)

class ToJson a where
  toJson :: a -> JVal

instance ToJson JVal where toJson = id
instance ToJson () where toJson () = JNull
instance ToJson Bool where toJson = JBool
instance ToJson Int where toJson = JInt . fromIntegral
instance ToJson Integer where toJson = JInt
instance ToJson Double where toJson = JNum
instance ToJson Char where toJson c = JStr [c]
instance {-# OVERLAPPING #-} ToJson String where toJson = JStr
instance {-# OVERLAPPABLE #-} ToJson a => ToJson [a] where toJson = JArr . map toJson
instance ToJson a => ToJson (Maybe a) where
  toJson Nothing = JNull
  toJson (Just x) = toJson x
instance (ToJson a, ToJson b) => ToJson (a, b) where
  toJson (a, b) = JArr [toJson a, toJson b]
instance (ToJson a, ToJson b, ToJson c) => ToJson (a, b, c) where
  toJson (a, b, c) = JArr [toJson a, toJson b, toJson c]
instance (ToJson a, ToJson b) => ToJson (Either a b) where
  toJson (Left e) = JObj [("left", toJson e)]
  toJson (Right v) = JObj [("right", toJson v)]
instance ToJson a => ToJson (M.Map String a) where
  toJson m = JObj [(k, toJson v) | (k, v) <- M.toAscList m]

class FromJson a where
  fromJson :: JVal -> a

instance FromJson JVal where fromJson = id
instance FromJson Bool where
  fromJson (JBool b) = b
  fromJson v = error ("Expected Bool, got " ++ show v)
instance FromJson Int where
  fromJson (JInt n) = fromIntegral n
  fromJson (JNum d) = truncate d
  fromJson v = error ("Expected Int, got " ++ show v)
instance FromJson Integer where
  fromJson (JInt n) = n
  fromJson (JNum d) = truncate d
  fromJson v = error ("Expected Integer, got " ++ show v)
instance FromJson Double where
  fromJson (JNum d) = d
  fromJson (JInt n) = fromIntegral n
  fromJson v = error ("Expected Double, got " ++ show v)
instance {-# OVERLAPPING #-} FromJson String where
  fromJson (JStr s) = s
  fromJson v = error ("Expected String, got " ++ show v)
instance {-# OVERLAPPABLE #-} FromJson a => FromJson [a] where
  fromJson (JArr xs) = map fromJson xs
  fromJson v = error ("Expected Array, got " ++ show v)
instance FromJson a => FromJson (Maybe a) where
  fromJson JNull = Nothing
  fromJson v = Just (fromJson v)
instance (FromJson a, FromJson b) => FromJson (a, b) where
  fromJson (JArr [a, b]) = (fromJson a, fromJson b)
  fromJson v = error ("Expected 2-tuple, got " ++ show v)
instance (FromJson a, FromJson b, FromJson c) => FromJson (a, b, c) where
  fromJson (JArr [a, b, c]) = (fromJson a, fromJson b, fromJson c)
  fromJson v = error ("Expected 3-tuple, got " ++ show v)
instance FromJson a => FromJson (M.Map String a) where
  fromJson (JObj kvs) = M.fromList [(k, fromJson v) | (k, v) <- kvs]
  fromJson v = error ("Expected Object, got " ++ show v)

class TinkerEval a where
  evalToJson :: a -> IO JVal

instance {-# OVERLAPPING #-} ToJson a => TinkerEval (IO a) where
  evalToJson act = toJson <$> act

instance {-# OVERLAPPABLE #-} ToJson a => TinkerEval a where
  evalToJson x = return (toJson x)
""".strip() + "\n"


def _build_haskell_host_module(*, instrumented: bool) -> str:
    return r"""module Host
  ( envGet
  , fsReadText
  , fsWriteText
  , fsExists
  , kvGet
  , kvGetStr
  , kvGetInt
  , kvSet
  , httpRequest
  , httpGet
  ) where

import Data.IORef (IORef, newIORef, readIORef, writeIORef)
import System.Environment (getEnv)
import System.IO (BufferMode(LineBuffering), Handle, hFlush, hGetLine, hPutStrLn, hSetBuffering)
import System.IO.Unsafe (unsafePerformIO)
import System.Posix.IO (fdToHandle)
import System.Posix.Types (Fd(..))
import TinkerJson (JVal(..), ToJson(..), encodeJson, parseJson)

{-# NOINLINE portsRef #-}
portsRef :: IORef (Maybe (Handle, Handle))
portsRef = unsafePerformIO (newIORef Nothing)

getPorts :: IO (Handle, Handle)
getPorts = do
  m <- readIORef portsRef
  case m of
    Just ps -> return ps
    Nothing -> do
      wfd <- read <$> getEnv "TINKER_HOST_REQ_FD"
      rfd <- read <$> getEnv "TINKER_HOST_RESP_FD"
      wh <- fdToHandle (Fd wfd)
      rh <- fdToHandle (Fd rfd)
      hSetBuffering wh LineBuffering
      hSetBuffering rh LineBuffering
      writeIORef portsRef (Just (wh, rh))
      return (wh, rh)

rpcCall :: String -> [JVal] -> IO JVal
rpcCall op args = do
  (wh, rh) <- getPorts
  hPutStrLn wh (encodeJson (JObj [("op", JStr op), ("args", JArr args)]))
  hFlush wh
  line <- hGetLine rh
  case parseJson line of
    JObj kvs ->
      case lookup "status" kvs of
        Just (JStr "rejected") ->
          let msg = case lookup "value" kvs of
                      Just (JObj ekvs) ->
                        let nm = case lookup "name" ekvs of Just (JStr s) -> s; _ -> "HostError"
                            ms = case lookup "message" ekvs of Just (JStr s) -> s; _ -> ""
                        in nm ++ ": " ++ ms
                      Just v -> encodeJson v
                      Nothing -> "HostError"
          in error msg
        _ -> return (maybe JNull id (lookup "value" kvs))
    _ -> error "Invalid host RPC response"

envGet :: String -> IO (Maybe String)
envGet k = do
  v <- rpcCall "env.get" [JStr k]
  case v of
    JNull -> return Nothing
    JStr s -> return (Just s)
    _ -> return (Just (encodeJson v))

fsReadText :: String -> IO String
fsReadText p = do
  v <- rpcCall "fs.readText" [JStr p]
  case v of
    JStr s -> return s
    _ -> error ("fs.readText expected string, got " ++ show v)

fsWriteText :: String -> String -> IO ()
fsWriteText p txt = do
  _ <- rpcCall "fs.writeText" [JStr p, JStr txt]
  return ()

fsExists :: String -> IO Bool
fsExists p = do
  v <- rpcCall "fs.exists" [JStr p]
  case v of
    JBool b -> return b
    _ -> return False

kvGet :: String -> IO (Maybe JVal)
kvGet k = do
  v <- rpcCall "kv.get" [JStr k]
  case v of
    JNull -> return Nothing
    other -> return (Just other)

kvGetStr :: String -> IO (Maybe String)
kvGetStr k = do
  mv <- kvGet k
  return $ case mv of
    Nothing -> Nothing
    Just (JStr s) -> Just s
    Just (JInt n) -> Just (show n)
    Just other -> Just (encodeJson other)

kvGetInt :: String -> IO (Maybe Int)
kvGetInt k = do
  mv <- kvGet k
  return $ case mv of
    Just (JInt n) -> Just (fromIntegral n)
    Just (JNum d) -> Just (truncate d)
    _ -> Nothing

kvSet :: ToJson a => String -> a -> IO ()
kvSet k v = do
  _ <- rpcCall "kv.set" [JStr k, toJson v]
  return ()

httpRequest :: String -> String -> Maybe String -> IO (Int, String)
httpRequest method url mbody = do
  let fields = [("method", JStr method), ("url", JStr url)]
               ++ maybe [] (\b -> [("body", JStr b)]) mbody
  v <- rpcCall "http.request" [JObj fields]
  case v of
    JObj kvs ->
      let st = case lookup "status" kvs of Just (JInt n) -> fromIntegral n; _ -> 0
          bd = case lookup "body" kvs of Just (JStr s) -> s; Just other -> encodeJson other; Nothing -> ""
      in return (st, bd)
    _ -> return (0, encodeJson v)

httpGet :: String -> IO (Int, String)
httpGet url = httpRequest "GET" url Nothing
""".strip() + "\n"


def _detect_haskell_module_name(source: str) -> str | None:
    m = re.search(r"^\s*module\s+([A-Z][A-Za-z0-9_.']*)\b", source, re.MULTILINE)
    return m.group(1) if m else None


def _build_haskell_function_driver(mod_name: str, entry_fn: str, arity: int) -> str:
    arg_pats = ", ".join(f"a{i}" for i in range(arity))
    arg_exprs = " ".join(f"(fromJson a{i})" for i in range(arity))
    call_expr = f"UserMod.{entry_fn}" + (f" {arg_exprs}" if arity > 0 else "")
    return (
        "module Main where\n"
        "import Control.Exception (SomeException, catch, evaluate)\n"
        "import System.Environment (getEnv)\n"
        "import TinkerJson (FromJson(..), JVal(..), TinkerEval(..), encodeJson, parseJson)\n"
        f"import qualified {mod_name} as UserMod\n\n"
        "cleanExn :: SomeException -> String\n"
        "cleanExn e = head (lines (show e) ++ [\"HaskellException\"])\n\n"
        "main :: IO ()\n"
        "main = do\n"
        '  argsPath <- getEnv "TINKER_ARGS_FILE"\n'
        '  resPath <- getEnv "TINKER_RESULT_FILE"\n'
        "  rawStr <- readFile argsPath\n"
        "  let rawVal = parseJson rawStr\n"
        "  outStr <- catch\n"
        "    (case rawVal of\n"
        f"       JArr [{arg_pats}] -> do\n"
        f"         v <- evalToJson ({call_expr})\n"
        "         let s = encodeJson (JObj [(\"kind\", JStr \"return\"), (\"arguments\", rawVal), (\"value\", v)])\n"
        "         _ <- evaluate (length s)\n"
        "         return s\n"
        '       _ -> error "Argument arity mismatch")\n'
        "    (\\(e :: SomeException) -> do\n"
        "       let msg = cleanExn e\n"
        "       let s = encodeJson (JObj [(\"kind\", JStr \"throw\"), (\"arguments\", rawVal), (\"value\", JObj [(\"name\", JStr \"HaskellException\"), (\"message\", JStr msg)])])\n"
        "       _ <- evaluate (length s)\n"
        "       return s)\n"
        "  writeFile resPath outStr\n"
    )


def _execute_haskell_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    runghc_bin = _resolve_runghc_bin()
    timeout_s = max(15.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-haskell-") as td:
        build_dir = Path(td)
        src_texts: list[str] = []
        import_dirs: list[Path] = [build_dir]

        if multifile:
            entry_rel = prepared["entryFile"]
            entry_src = prepared["files"][entry_rel]
            for rel, content in sorted(prepared["files"].items()):
                src_texts.append(content)
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                if p.parent not in import_dirs:
                    import_dirs.append(p.parent)
                out_src = content
                if rel == entry_rel and exec_kind == "function" and _detect_haskell_module_name(out_src) is None:
                    out_src = "module Solution where\n" + out_src
                if instrument and rel.endswith(".hs") and not _skip_vendor_inst(prepared, rel):
                    mod_pref = "" if rel == entry_rel else Path(rel).stem
                    out_src = instrument_haskell_source(out_src, module_prefix=mod_pref)
                p.write_text(out_src, encoding="utf-8")
            mod_name = _detect_haskell_module_name(entry_src) or "Solution"
            # Ensure module file matches detected module name when top-level
            if exec_kind == "function":
                expected_rel = mod_name.replace(".", "/") + ".hs"
                if not (build_dir / expected_rel).is_file():
                    (build_dir / expected_rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(build_dir / entry_rel, build_dir / expected_rel)
        else:
            src = prepared["source"]
            src_texts.append(src)
            mod_name = _detect_haskell_module_name(src)
            if exec_kind == "function":
                if mod_name is None:
                    mod_name = "Solution"
                    src = "module Solution where\n" + src
                entry_rel = mod_name.replace(".", "/") + ".hs"
            else:
                entry_rel = "Main.hs"
            out_src = instrument_haskell_source(src) if instrument else src
            ep = build_dir / entry_rel
            ep.parent.mkdir(parents=True, exist_ok=True)
            ep.write_text(out_src, encoding="utf-8")

        needs_host = _uses_host_rpc(src_texts, "haskell")
        if instrument:
            (build_dir / "TinkerTrace.hs").write_text(HASKELL_TRACE_MODULE, encoding="utf-8")
        if exec_kind == "function" or needs_host or any("TinkerJson" in s for s in src_texts):
            (build_dir / "TinkerJson.hs").write_text(_HASKELL_JSON_MODULE, encoding="utf-8")
        if needs_host:
            (build_dir / "Host.hs").write_text(_build_haskell_host_module(instrumented=instrument), encoding="utf-8")

        if exec_kind == "function":
            assert mod_name is not None
            driver_path = build_dir / "__TinkerDriver.hs"
            driver_path.write_text(
                _build_haskell_function_driver(mod_name, prepared["entry"], len(prepared["args"])),
                encoding="utf-8",
            )
            run_target = str(driver_path)
        else:
            run_target = str(build_dir / entry_rel)

        # Include src/, lib/, app/, library/, or vendor/ subdirs in -i search path if present
        for sub in ("src", "lib", "app", "library", "vendor"):
            sp = build_dir / sub
            if sp.is_dir() and sp not in import_dirs:
                import_dirs.append(sp)
        inc_flags = [f"-i{d}" for d in import_dirs]

        hs_ext_flags = ["-w", "-XCPP", "-XPartialTypeSignatures"] if _is_real_io_task(prepared) else []
        cmd = [runghc_bin, "--", "-Wno-missed-extra-shared-lib", *hs_ext_flags, *inc_flags, run_target]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        res = _execute_compiled_runs(
            prepared,
            lang_label="Haskell",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=needs_host,
        )
        # Strip compile-time GHC warning blocks emitted by runghc (e.g. [GHC-98887] Safe Haskell warnings)
        # so runtime CLI stderr reflects only program output.
        _ghc_warn_re = re.compile(
            r"(?:^|\n)(?:<no location info>|[^\n]+\.hs:\d+:\d+): warning: \[GHC-\d+\][^\n]*(?:\n(?:[ \t]+[^\n]*|\s*))*",
            re.MULTILINE,
        )
        def _strip_ghc_warnings(text: str) -> str:
            if "warning: [GHC-" not in text:
                return text
            cleaned = _ghc_warn_re.sub("\n", text)
            return cleaned.lstrip("\n")
        if isinstance(res.get("stderr"), str):
            res["stderr"] = _strip_ghc_warnings(res["stderr"])
        if isinstance(res.get("cli"), dict) and isinstance(res["cli"].get("stderr"), str):
            res["cli"]["stderr"] = _strip_ghc_warnings(res["cli"]["stderr"])
        if isinstance(res.get("outcome"), dict) and isinstance(res["outcome"].get("stderr"), str):
            res["outcome"]["stderr"] = _strip_ghc_warnings(res["outcome"]["stderr"])
        return res


# ---------------------------------------------------------------------------
# Lean 4 (`lean --run`) Native Runner with Topological `.olean` Cache
# ---------------------------------------------------------------------------

_LEAN_IMPORT_LINE_RE = re.compile(r"^\s*(?:(?:public|private)\s+)?import\s+([A-Za-z_][A-Za-z0-9_.']*)\b")


def _resolve_lean_bin() -> str:
    pinned = Path.home() / ".elan/toolchains/leanprover--lean4---v4.36.0/bin/lean"
    if pinned.is_file() and os.access(str(pinned), os.X_OK):
        return str(pinned)
    for cand in (Path.home() / ".elan/bin/lean", Path.home() / ".local/bin/lean"):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    found = shutil.which("lean")
    if found:
        return found
    raise RuntimeError("lean binary not found in ~/.elan/toolchains, ~/.elan/bin, ~/.local/bin, or PATH")


def _lean_module_name_for_rel(rel: str) -> str:
    norm = rel.replace("\\", "/")
    for pref in ("vendor/", "src/", "lib/"):
        if norm.startswith(pref):
            norm = norm[len(pref) :]
            break
    if norm.endswith(".lean"):
        norm = norm[:-5]
    return norm.replace("/", ".")


def _topo_sort_lean_deps(dep_files: dict[str, str]) -> list[str]:
    """Topologically sort non-entry .lean files so imported modules compile before dependents."""
    mod_to_rel: dict[str, str] = {}
    for rel in sorted(dep_files.keys()):
        mod_to_rel[_lean_module_name_for_rel(rel)] = rel

    deps_of: dict[str, list[str]] = {}
    for rel, content in dep_files.items():
        local_deps: list[str] = []
        for ln in content.splitlines():
            m = _LEAN_IMPORT_LINE_RE.match(ln)
            if m:
                dep_rel = mod_to_rel.get(m.group(1))
                if dep_rel and dep_rel != rel and dep_rel not in local_deps:
                    local_deps.append(dep_rel)
        deps_of[rel] = local_deps

    visited: set[str] = set()
    in_stack: set[str] = set()
    order: list[str] = []

    def dfs(node: str) -> None:
        if node in visited or node in in_stack:
            return
        in_stack.add(node)
        for d in deps_of.get(node, ()):
            dfs(d)
        in_stack.remove(node)
        visited.add(node)
        order.append(node)

    for rel in sorted(dep_files.keys()):
        dfs(rel)
    return order


def _execute_lean_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    lean_bin = _resolve_lean_bin()
    timeout_s = max(20.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-lean-") as td:
        build_dir = Path(td)
        written_files: dict[str, str] = {}

        if multifile:
            entry_rel = prepared["entryFile"]
            for rel, content in sorted(prepared["files"].items()):
                out_src = content
                if instrument and rel.endswith(".lean") and not _skip_vendor_inst(prepared, rel):
                    mod_pref = "" if rel == entry_rel else Path(rel).stem
                    out_src = instrument_lean_source(out_src, module_prefix=mod_pref)
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(out_src, encoding="utf-8")
                written_files[rel] = out_src
        else:
            entry_rel = "Main.lean"
            src = prepared["source"]
            out_src = instrument_lean_source(src) if instrument else src
            (build_dir / entry_rel).write_text(out_src, encoding="utf-8")
            written_files[entry_rel] = out_src

        lean_roots: list[Path] = [build_dir]
        for sub in ("vendor", "src", "lib"):
            sp = build_dir / sub
            if sp.is_dir() and sp not in lean_roots:
                lean_roots.append(sp)
        lean_path = ":".join(str(r) for r in lean_roots)
        lean_env = {
            "LEAN_PATH": lean_path,
            "ELAN_TOOLCHAIN": "leanprover/lean4:v4.36.0",
        }
        compile_env = {**os.environ, **lean_env}

        dep_lean = {
            rel: src
            for rel, src in written_files.items()
            if rel.endswith(".lean") and rel != entry_rel
        }
        if instrument:
            (build_dir / "TinkerTrace.lean").write_text(LEAN_TRACE_MODULE, encoding="utf-8")

        # Content-hash cache for compiled `.olean` modules (TinkerTrace + vendored/local libs)
        if instrument or dep_lean:
            cache_payload = {
                "lean_bin": lean_bin,
                "instrument": instrument,
                "trace_mod": LEAN_TRACE_MODULE if instrument else "",
                "deps": sorted(dep_lean.items()),
            }
            cache_key = hashlib.sha256(_json_compact(cache_payload).encode("utf-8")).hexdigest()[:24]
            cache_root = Path(tempfile.gettempdir()) / "tinker-lean-cache" / cache_key
            ready_marker = cache_root / ".ready"
            if ready_marker.is_file():
                for olean_src in cache_root.rglob("*.olean"):
                    rel_olean = olean_src.relative_to(cache_root)
                    dst = build_dir / rel_olean
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(olean_src, dst)
            else:
                compiled_oleans: list[Path] = []
                if instrument:
                    trace_lean = build_dir / "TinkerTrace.lean"
                    trace_olean = build_dir / "TinkerTrace.olean"
                    cp = subprocess.run(
                        [lean_bin, "-o", str(trace_olean), str(trace_lean)],
                        cwd=str(build_dir),
                        env=compile_env,
                        capture_output=True,
                        text=True,
                        timeout=60.0,
                    )
                    if cp.returncode != 0:
                        raise RuntimeError(
                            f"Lean TinkerTrace compilation failed: {(cp.stdout + cp.stderr).strip()[:1200]}"
                        )
                    compiled_oleans.append(Path("TinkerTrace.olean"))

                for rel in _topo_sort_lean_deps(dep_lean):
                    src_p = build_dir / rel
                    olean_rel = Path(rel[:-5] + ".olean")
                    olean_p = build_dir / olean_rel
                    olean_p.parent.mkdir(parents=True, exist_ok=True)
                    cp = subprocess.run(
                        [lean_bin, "-o", str(olean_p), str(src_p)],
                        cwd=str(build_dir),
                        env=compile_env,
                        capture_output=True,
                        text=True,
                        timeout=max(60.0, timeout_s),
                    )
                    if cp.returncode != 0:
                        raise RuntimeError(
                            f"Lean module compilation failed for {rel}: {(cp.stdout + cp.stderr).strip()[:1200]}"
                        )
                    compiled_oleans.append(olean_rel)

                try:
                    tmp_cache = cache_root.parent / f".tmp-{cache_key}-{os.getpid()}"
                    tmp_cache.mkdir(parents=True, exist_ok=True)
                    for olean_rel in compiled_oleans:
                        dst = tmp_cache / olean_rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(build_dir / olean_rel, dst)
                    (tmp_cache / ".ready").write_text("ok\n", encoding="utf-8")
                    if not ready_marker.is_file():
                        tmp_cache.rename(cache_root)
                    else:
                        shutil.rmtree(tmp_cache, ignore_errors=True)
                except OSError:
                    pass

        cmd = [lean_bin, "--run", str(build_dir / entry_rel), *(prepared.get("argv") or [])]
        return _execute_compiled_runs(
            prepared,
            lang_label="Lean 4",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=False,
            base_extra_env=lean_env,
        )


# ---------------------------------------------------------------------------
# Dafny 4 (`dafny build --target:py`) Native Runner with Content-Hash Cache
# ---------------------------------------------------------------------------

def _resolve_dafny_bin() -> str:
    for cand in (Path.home() / ".local/bin/dafny", Path.home() / ".local/opt/dafny/dafny"):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    found = shutil.which("dafny")
    if found:
        return found
    raise RuntimeError("dafny binary not found in ~/.local/bin/dafny, ~/.local/opt/dafny/dafny, or PATH")


def _execute_dafny_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    dafny_bin = _resolve_dafny_bin()
    timeout_s = max(20.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)

    with tempfile.TemporaryDirectory(prefix="tinker-dafny-") as td:
        build_dir = Path(td)
        written_files: dict[str, str] = {}
        py_extern_files: list[tuple[str, str]] = []

        if multifile:
            entry_rel = prepared["entryFile"]
        else:
            entry_rel = "Main.dfy"

        trace_dfy_path = (build_dir / entry_rel).parent / "TinkerTrace.dfy"
        if instrument:
            trace_dfy_path.parent.mkdir(parents=True, exist_ok=True)
            trace_dfy_path.write_text(DAFNY_TRACE_MODULE_DFY, encoding="utf-8")

        if multifile:
            for rel, content in sorted(prepared["files"].items()):
                p = build_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                out_src = content
                if instrument and rel.endswith(".dfy") and not _skip_vendor_inst(prepared, rel):
                    mod_pref = "" if rel == entry_rel else Path(rel).stem
                    rel_inc = os.path.relpath(str(trace_dfy_path), str(p.parent)).replace("\\", "/")
                    out_src = instrument_dafny_source(out_src, module_prefix=mod_pref, trace_include=rel_inc)
                p.write_text(out_src, encoding="utf-8")
                written_files[rel] = out_src
                if rel.endswith(".py"):
                    py_extern_files.append((Path(rel).name, content))
        else:
            src = prepared["source"]
            out_src = instrument_dafny_source(src) if instrument else src
            (build_dir / entry_rel).write_text(out_src, encoding="utf-8")
            written_files[entry_rel] = out_src

        cache_payload = {
            "dafny_bin": dafny_bin,
            "entry": entry_rel,
            "instrument": instrument,
            "trace_dfy": DAFNY_TRACE_MODULE_DFY if instrument else "",
            "trace_py": DAFNY_TRACE_EXT_PY if instrument else "",
            "files": sorted(written_files.items()),
        }
        cache_key = hashlib.sha256(_json_compact(cache_payload).encode("utf-8")).hexdigest()[:24]
        cache_dir = Path(tempfile.gettempdir()) / "tinker-dafny-cache" / cache_key
        cache_py_dir = cache_dir / "prog-py"

        if (cache_py_dir / "__main__.py").is_file():
            run_py_dir = cache_py_dir
        else:
            out_prefix = build_dir / "prog"
            cp = subprocess.run(
                [
                    dafny_bin,
                    "build",
                    "--target:py",
                    "--standard-libraries",
                    "--allow-warnings",
                    "--no-verify",
                    "-o",
                    str(out_prefix),
                    str(build_dir / entry_rel),
                ],
                cwd=str(build_dir),
                capture_output=True,
                text=True,
                timeout=max(60.0, timeout_s),
            )
            built_py_dir = build_dir / "prog-py"
            if cp.returncode != 0 or not (built_py_dir / "__main__.py").is_file():
                raise RuntimeError(
                    f"Dafny compilation failed (rc={cp.returncode}): {(cp.stdout + cp.stderr).strip()[:1600]}"
                )
            if instrument:
                (built_py_dir / "tinker_trace.py").write_text(DAFNY_TRACE_EXT_PY, encoding="utf-8")
            for py_name, py_src in py_extern_files:
                (built_py_dir / py_name).write_text(py_src, encoding="utf-8")
            run_py_dir = built_py_dir
            try:
                tmp_cache = cache_dir.parent / f".tmp-{cache_key}-{os.getpid()}"
                tmp_cache.mkdir(parents=True, exist_ok=True)
                shutil.copytree(built_py_dir, tmp_cache / "prog-py")
                if not (cache_py_dir / "__main__.py").is_file():
                    tmp_cache.rename(cache_dir)
                else:
                    shutil.rmtree(tmp_cache, ignore_errors=True)
            except OSError:
                pass

        cmd = [sys.executable, str(run_py_dir / "__main__.py"), *(prepared.get("argv") or [])]
        return _execute_compiled_runs(
            prepared,
            lang_label="Dafny",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=False,
        )


# ---------------------------------------------------------------------------
# Go, Ruby, and PHP Native Runners (with strace real-IO side-effect capture)
# ---------------------------------------------------------------------------

_GO_CACHE_ROOT = Path(tempfile.gettempdir()) / "tinker-go-cache"
_GO_BIN_CACHE_LOCK = threading.Lock()
_GO_MAX_CACHED_BINS = 256


def _resolve_local_or_nix_bin(name: str, extra_candidates: tuple[Path, ...] = ()) -> str:
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    candidates: list[Path] = [
        home / ".local" / "bin" / name,
        home / ".nix-profile" / "bin" / name,
        Path("/home/werg/.nix-profile/bin") / name,
        *extra_candidates,
    ]
    for cand in candidates:
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    raise RuntimeError(
        f"{name} binary not found in PATH, ~/.local/bin/{name}, or ~/.nix-profile/bin/{name}"
    )


def _resolve_go_bin() -> str:
    return _resolve_local_or_nix_bin(
        "go",
        extra_candidates=(
            Path.home() / ".local" / "go" / "bin" / "go",
            Path("/usr/local/go/bin/go"),
        ),
    )


def _resolve_ruby_bin() -> str:
    return _resolve_local_or_nix_bin("ruby")


def _resolve_php_bin() -> str:
    return _resolve_local_or_nix_bin("php")


def _strip_temp_dir_paths(text: str, dirs: tuple[Path, ...]) -> str:
    out = text
    seen: list[str] = []
    for d in dirs:
        for raw in (str(d), os.path.realpath(str(d))):
            norm = raw.rstrip("/")
            if norm and norm not in seen:
                seen.append(norm)
    # Longest paths first so nested subdirs (e.g. work_0) strip before root_dir
    seen.sort(key=len, reverse=True)
    for base in seen:
        out = out.replace(base + "/", "")
        out = out.replace(base, ".")
    return out


def _prune_go_bin_cache(bins_dir: Path) -> None:
    try:
        entries = sorted(
            (p for p in bins_dir.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        while len(entries) > _GO_MAX_CACHED_BINS:
            victim = entries.pop(0)
            victim.unlink(missing_ok=True)
    except OSError:
        pass


def _infer_go_module_name(files: dict[str, str]) -> str:
    """Infer Go module name from local subpackage imports when workspace lacks go.mod."""
    pkg_dirs: set[str] = set()
    for rel in files:
        norm = rel.replace("\\", "/")
        if norm.endswith(".go") and "/" in norm:
            pkg_dirs.add(norm.rsplit("/", 1)[0])
    if pkg_dirs:
        import_re = re.compile(r'"([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+)"')
        for rel, content in sorted(files.items()):
            if not rel.endswith(".go"):
                continue
            for m in import_re.finditer(content):
                imp = m.group(1)
                for sub in sorted(pkg_dirs, key=len, reverse=True):
                    suffix = "/" + sub
                    if imp.endswith(suffix) and len(imp) > len(suffix):
                        return imp[: -len(suffix)]
    return "tinkerapp"


def _build_go_function_driver(entry_expr: str, import_path: str | None = None) -> str:
    extra_import = f'\t__tinker_entry "{import_path}"\n' if import_path else ""
    return (
        "package main\n\n"
        "import (\n"
        '\t"bytes"\n'
        '\t"encoding/json"\n'
        '\t"fmt"\n'
        '\t"os"\n'
        '\t"reflect"\n'
        f"{extra_import}"
        ")\n\n"
        "type __tinkerOutcome struct {\n"
        '\tKind      string `json:"kind"`\n'
        '\tArguments []any  `json:"arguments"`\n'
        '\tValue     any    `json:"value"`\n'
        "}\n\n"
        "func main() {\n"
        '\targsFile := os.Getenv("TINKER_ARGS_FILE")\n'
        '\tresFile := os.Getenv("TINKER_RESULT_FILE")\n'
        "\trawBytes, err := os.ReadFile(argsFile)\n"
        "\tif err != nil {\n"
        '\t\tfmt.Fprintf(os.Stderr, "read args: %v\\n", err)\n'
        "\t\tos.Exit(1)\n"
        "\t}\n"
        "\tvar rawArgs []json.RawMessage\n"
        "\tif err := json.Unmarshal(rawBytes, &rawArgs); err != nil {\n"
        '\t\tfmt.Fprintf(os.Stderr, "decode args: %v\\n", err)\n'
        "\t\tos.Exit(1)\n"
        "\t}\n"
        f"\tfnVal := reflect.ValueOf({entry_expr})\n"
        "\tfnType := fnVal.Type()\n"
        "\tif fnType.Kind() != reflect.Func {\n"
        '\t\tfmt.Fprintf(os.Stderr, "entry is not a function\\n")\n'
        "\t\tos.Exit(1)\n"
        "\t}\n"
        "\tnumIn := fnType.NumIn()\n"
        "\tisVariadic := fnType.IsVariadic()\n"
        "\tif (!isVariadic && len(rawArgs) != numIn) || (isVariadic && len(rawArgs) < numIn-1) {\n"
        '\t\tfmt.Fprintf(os.Stderr, "argument count mismatch: got %d, want %d\\n", len(rawArgs), numIn)\n'
        "\t\tos.Exit(1)\n"
        "\t}\n"
        "\tinVals := make([]reflect.Value, len(rawArgs))\n"
        "\tfor i, raw := range rawArgs {\n"
        "\t\tvar paramType reflect.Type\n"
        "\t\tif isVariadic && i >= numIn-1 {\n"
        "\t\t\tparamType = fnType.In(numIn - 1).Elem()\n"
        "\t\t} else {\n"
        "\t\t\tparamType = fnType.In(i)\n"
        "\t\t}\n"
        "\t\tptr := reflect.New(paramType)\n"
        "\t\tif err := json.Unmarshal(raw, ptr.Interface()); err != nil {\n"
        '\t\t\tfmt.Fprintf(os.Stderr, "unmarshal arg %d: %v\\n", i, err)\n'
        "\t\t\tos.Exit(1)\n"
        "\t\t}\n"
        "\t\tinVals[i] = ptr.Elem()\n"
        "\t}\n\n"
        "\tvar outcome __tinkerOutcome\n"
        "\tfunc() {\n"
        "\t\tdefer func() {\n"
        "\t\t\tif r := recover(); r != nil {\n"
        "\t\t\t\toutArgs := make([]any, len(inVals))\n"
        "\t\t\t\tfor i, v := range inVals {\n"
        "\t\t\t\t\toutArgs[i] = v.Interface()\n"
        "\t\t\t\t}\n"
        "\t\t\t\toutcome = __tinkerOutcome{\n"
        '\t\t\t\t\tKind:      "throw",\n'
        "\t\t\t\t\tArguments: outArgs,\n"
        "\t\t\t\t\tValue: map[string]any{\n"
        '\t\t\t\t\t\t"name":    "GoPanic",\n'
        '\t\t\t\t\t\t"message": fmt.Sprint(r),\n'
        "\t\t\t\t\t},\n"
        "\t\t\t\t}\n"
        "\t\t\t}\n"
        "\t\t}()\n"
        "\t\tres := fnVal.Call(inVals)\n"
        "\t\toutArgs := make([]any, len(inVals))\n"
        "\t\tfor i, v := range inVals {\n"
        "\t\t\toutArgs[i] = v.Interface()\n"
        "\t\t}\n"
        "\t\terrType := reflect.TypeOf((*error)(nil)).Elem()\n"
        "\t\tif len(res) == 0 {\n"
        '\t\t\toutcome = __tinkerOutcome{Kind: "return", Arguments: outArgs, Value: nil}\n'
        "\t\t} else if len(res) == 1 {\n"
        "\t\t\tif fnType.Out(0).Implements(errType) && !res[0].IsNil() {\n"
        "\t\t\t\toutcome = __tinkerOutcome{\n"
        '\t\t\t\t\tKind:      "throw",\n'
        "\t\t\t\t\tArguments: outArgs,\n"
        "\t\t\t\t\tValue: map[string]any{\n"
        '\t\t\t\t\t\t"name":    "GoError",\n'
        '\t\t\t\t\t\t"message": res[0].Interface().(error).Error(),\n'
        "\t\t\t\t\t},\n"
        "\t\t\t\t}\n"
        "\t\t\t} else {\n"
        '\t\t\t\toutcome = __tinkerOutcome{Kind: "return", Arguments: outArgs, Value: res[0].Interface()}\n'
        "\t\t\t}\n"
        "\t\t} else if len(res) == 2 && fnType.Out(1).Implements(errType) {\n"
        "\t\t\tif !res[1].IsNil() {\n"
        "\t\t\t\toutcome = __tinkerOutcome{\n"
        '\t\t\t\t\tKind:      "throw",\n'
        "\t\t\t\t\tArguments: outArgs,\n"
        "\t\t\t\t\tValue: map[string]any{\n"
        '\t\t\t\t\t\t"name":    "GoError",\n'
        '\t\t\t\t\t\t"message": res[1].Interface().(error).Error(),\n'
        "\t\t\t\t\t},\n"
        "\t\t\t\t}\n"
        "\t\t\t} else {\n"
        '\t\t\t\toutcome = __tinkerOutcome{Kind: "return", Arguments: outArgs, Value: res[0].Interface()}\n'
        "\t\t\t}\n"
        "\t\t} else {\n"
        "\t\t\tvals := make([]any, len(res))\n"
        "\t\t\tfor i, rv := range res {\n"
        "\t\t\t\tvals[i] = rv.Interface()\n"
        "\t\t\t}\n"
        '\t\t\toutcome = __tinkerOutcome{Kind: "return", Arguments: outArgs, Value: vals}\n'
        "\t\t}\n"
        "\t}()\n\n"
        "\tvar buf bytes.Buffer\n"
        "\tenc := json.NewEncoder(&buf)\n"
        "\tenc.SetEscapeHTML(false)\n"
        "\tif err := enc.Encode(outcome); err != nil {\n"
        '\t\tfmt.Fprintf(os.Stderr, "encode outcome: %v\\n", err)\n'
        "\t\tos.Exit(1)\n"
        "\t}\n"
        "\tif err := os.WriteFile(resFile, bytes.TrimSpace(buf.Bytes()), 0644); err != nil {\n"
        '\t\tfmt.Fprintf(os.Stderr, "write result: %v\\n", err)\n'
        "\t\tos.Exit(1)\n"
        "\t}\n"
        "}\n"
    )


def _execute_go_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    go_bin = _resolve_go_bin()
    timeout_s = max(10.0, prepared["timeoutMs"] / 1000.0)
    exec_kind = prepared["executionKind"]
    multifile = is_multifile_task(prepared)

    gocache_dir = _GO_CACHE_ROOT / "gocache"
    gopath_dir = _GO_CACHE_ROOT / "gopath"
    bins_cache = _GO_CACHE_ROOT / "bins"
    gocache_dir.mkdir(parents=True, exist_ok=True)
    gopath_dir.mkdir(parents=True, exist_ok=True)
    bins_cache.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tinker-go-") as td:
        build_dir = Path(td)
        file_map: dict[str, str] = {}
        if multifile:
            entry_rel = _safe_sandbox_rel_path(prepared["entryFile"])
            for rel, content in sorted(prepared["files"].items()):
                file_map[_safe_sandbox_rel_path(rel)] = content
        else:
            entry_rel = "main.go"
            src = prepared["source"]
            if exec_kind == "function":
                m_pkg = re.search(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)\b", src, re.MULTILINE)
                if m_pkg is None:
                    src = "package main\n\n" + src
                elif m_pkg.group(1) != "main":
                    src = src[: m_pkg.start(1)] + "main" + src[m_pkg.end(1) :]
            file_map[entry_rel] = src

        if "go.mod" not in file_map:
            mod_name = _infer_go_module_name(file_map)
            file_map["go.mod"] = f"module {mod_name}\n\ngo 1.24\n"

        m_mod = re.search(r"^\s*module\s+(\S+)", file_map["go.mod"], re.MULTILINE)
        module_name = m_mod.group(1) if m_mod else "tinkerapp"

        entry_dir_rel = entry_rel.rsplit("/", 1)[0] if "/" in entry_rel else ""
        entry_src = file_map[entry_rel]
        m_epkg = re.search(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)\b", entry_src, re.MULTILINE)
        entry_pkg_name = m_epkg.group(1) if m_epkg else "main"

        if exec_kind == "function":
            entry_sym = str(prepared["entry"]).strip()
            if "." in entry_sym:
                entry_sym = entry_sym.rsplit(".", 1)[-1]
            if entry_pkg_name == "main":
                file_map[entry_rel] = re.sub(
                    r"^(\s*func\s+)main(\s*\()",
                    r"\1__tinker_orig_main\2",
                    entry_src,
                    count=1,
                    flags=re.MULTILINE,
                )
                driver_rel = (f"{entry_dir_rel}/tinker_go_driver_gen.go") if entry_dir_rel else "tinker_go_driver_gen.go"
                file_map[driver_rel] = _build_go_function_driver(entry_sym)
                build_target = f"./{entry_dir_rel}" if entry_dir_rel else "."
            else:
                import_path = f"{module_name}/{entry_dir_rel}" if entry_dir_rel else module_name
                file_map["tinker_driver_cmd/main.go"] = _build_go_function_driver(
                    f"__tinker_entry.{entry_sym}",
                    import_path=import_path,
                )
                build_target = "./tinker_driver_cmd"
        else:
            build_target = f"./{entry_dir_rel}" if entry_dir_rel else "."

        cache_payload = {
            "go_bin": go_bin,
            "files": sorted(file_map.items()),
            "build_target": build_target,
            "exec_kind": exec_kind,
            "entry": prepared["entry"],
        }
        bin_key = _sha256(cache_payload)
        cached_bin = bins_cache / f"go_{bin_key[:24]}"

        with _GO_BIN_CACHE_LOCK:
            if not cached_bin.is_file():
                for rel, content in file_map.items():
                    p = build_dir / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content, encoding="utf-8")

                tmp_out_bin = build_dir / "prog"
                comp_env = dict(os.environ)
                comp_env["GOCACHE"] = str(gocache_dir)
                comp_env["GOPATH"] = str(gopath_dir)
                comp_env["GOMODCACHE"] = str(gopath_dir / "pkg" / "mod")
                comp_env["GOPROXY"] = "off"
                comp_env["GOFLAGS"] = ""
                comp_env["CGO_ENABLED"] = "0"

                comp = subprocess.run(
                    [go_bin, "build", "-o", str(tmp_out_bin), build_target],
                    cwd=str(build_dir),
                    env=comp_env,
                    capture_output=True,
                    text=True,
                    timeout=max(45.0, timeout_s),
                    check=False,
                )
                if comp.returncode != 0 or not tmp_out_bin.is_file():
                    err_text = (comp.stderr or comp.stdout).strip()
                    raise RuntimeError(f"go build failed (instrument={instrument}):\n{err_text[:2500]}")
                tmp_cached = bins_cache / f".tmp_{bin_key[:24]}_{os.getpid()}"
                shutil.copy2(tmp_out_bin, tmp_cached)
                tmp_cached.replace(cached_bin)
                _prune_go_bin_cache(bins_cache)

        cmd = [str(cached_bin)]
        if exec_kind == "cli":
            cmd.extend(prepared.get("argv") or [])
        return _execute_compiled_runs(
            prepared,
            lang_label="Go",
            cmd=cmd,
            build_dir=build_dir,
            instrument=instrument,
            runs=runs,
            timeout_s=timeout_s,
            needs_host=False,
            base_extra_env={"GOMAXPROCS": "1"},
            force_real_io=True,
        )


RUBY_FUNCTION_HARNESS = r"""
require "json"

entry_file = ENV.fetch("TINKER_RUBY_ENTRY_FILE")
entry_fn = ENV.fetch("TINKER_RUBY_ENTRY_FN", "run")
args_file = ENV.fetch("TINKER_RUBY_ARGS_FILE")
result_file = ENV.fetch("TINKER_RUBY_RESULT_FILE")

args = JSON.parse(File.read(args_file, encoding: "UTF-8"))
raise "Decoded args must be Array" unless args.is_a?(Array)

load entry_file

def __tinker_resolve_const(path)
  path.split("::").reject(&:empty?).reduce(Object) { |mod, name| mod.const_get(name) }
end

if entry_fn.include?("#")
  cls_path, meth = entry_fn.split("#", 2)
  callable = __tinker_resolve_const(cls_path).new.method(meth)
elsif entry_fn.include?(".")
  parts = entry_fn.split(".")
  recv = __tinker_resolve_const(parts[0...-1].join("::"))
  callable = recv.method(parts[-1])
elsif entry_fn.include?("::")
  parts = entry_fn.split("::")
  recv = __tinker_resolve_const(parts[0...-1].join("::"))
  callable = recv.method(parts[-1])
else
  callable = method(entry_fn)
end

begin
  val = callable.call(*args)
  out = { "kind" => "return", "arguments" => args, "value" => val }
rescue StandardError => e
  out = {
    "kind" => "throw",
    "arguments" => args,
    "value" => { "name" => e.class.name, "message" => e.message.to_s },
  }
end

File.write(result_file, JSON.generate(out), encoding: "UTF-8")
""".strip() + "\n"


def _execute_ruby_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    ruby_bin = _resolve_ruby_bin()
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    execution_kind = prepared["executionKind"]
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")

    with tempfile.TemporaryDirectory(prefix="tinker-ruby-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        harness_path = meta_dir / "__tinker_ruby_harness.rb"
        if execution_kind == "function":
            harness_path.write_text(RUBY_FUNCTION_HARNESS, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            trace_file = (meta_dir / f"trace_{run_idx}.jsonl") if instrument else None
            if trace_file is not None and trace_file.exists():
                trace_file.unlink()

            extra_env: dict[str, str] = {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
            }
            if trace_file is not None:
                extra_env["TINKER_TRACE_FILE"] = str(trace_file)

            with _RealIoRunContext(
                prepared,
                root_dir=root_dir,
                run_idx=run_idx,
                extra_env=extra_env,
                trace_file=trace_file,
                instrument=instrument,
            ) as io_ctx:
                sandbox_dir = io_ctx.sandbox_dir
                script_rel_paths: set[str] = set()
                if multifile:
                    for rel, content in prepared["files"].items():
                        norm_rel = _safe_sandbox_rel_path(rel)
                        script_rel_paths.add(norm_rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        sp.write_text(content, encoding="utf-8")
                    entry_rel = _safe_sandbox_rel_path(prepared["entryFile"])
                    entry_script_arg = entry_rel
                    entry_script_abs = sandbox_dir / entry_rel
                else:
                    entry_script_abs = meta_dir / "solution.rb"
                    entry_script_abs.write_text(prepared["source"], encoding="utf-8")
                    entry_script_arg = str(entry_script_abs)
                io_ctx.add_ignore_paths(script_rel_paths)

                inc_flags = ["-EUTF-8:UTF-8", f"-I{sandbox_dir}"]
                for sub in ("lib", "src"):
                    if (sandbox_dir / sub).is_dir():
                        inc_flags.append(f"-I{sandbox_dir / sub}")

                run_env = dict(io_ctx.run_env)
                res_file: Path | None = None
                if execution_kind == "function":
                    args_file = meta_dir / f"args_{run_idx}.json"
                    res_file = meta_dir / f"res_{run_idx}.json"
                    if res_file.exists():
                        res_file.unlink()
                    args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                    run_env["TINKER_RUBY_ENTRY_FILE"] = str(entry_script_abs)
                    run_env["TINKER_RUBY_ENTRY_FN"] = str(prepared["entry"])
                    run_env["TINKER_RUBY_ARGS_FILE"] = str(args_file)
                    run_env["TINKER_RUBY_RESULT_FILE"] = str(res_file)
                    cmd = [ruby_bin, *inc_flags, str(harness_path)]
                else:
                    cmd = [ruby_bin, *inc_flags, entry_script_arg, *argv]

                run_cmd = io_ctx.wrap_cmd(cmd)
                proc = _run_binary_clean_env(
                    run_cmd,
                    cwd=sandbox_dir,
                    stdin_text=stdin_text,
                    timeout_s=timeout_s,
                    env=run_env,
                )

                strip_dirs = (sandbox_dir, meta_dir, root_dir)
                if execution_kind == "cli":
                    outcome: dict[str, Any] = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stdout), strip_dirs),
                        "stderr": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stderr), strip_dirs),
                    }
                else:
                    assert res_file is not None
                    if proc.returncode != 0 or not res_file.exists():
                        err_msg = _strip_temp_dir_paths(proc.stderr.strip() or proc.stdout.strip(), strip_dirs)
                        raise RuntimeError(f"Ruby execution failed (rc={proc.returncode}): {err_msg[:2000]}")
                    payload = json.loads(res_file.read_text(encoding="utf-8"))
                    out_kind = payload.get("kind")
                    _demand(out_kind in ("return", "throw"), f"Invalid Ruby harness outcome kind: {out_kind!r}")
                    out_args = io_ctx.normalize_value(decode_readable(payload.get("arguments", [])))
                    out_val = io_ctx.normalize_value(decode_readable(payload.get("value")))
                    outcome = {
                        "kind": out_kind,
                        "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                    }
                raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace)

            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic Ruby outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic Ruby effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic Ruby world across 2x runs")
        assert first_res is not None
        return first_res


PHP_FUNCTION_HARNESS = r"""<?php
$__entry_file = getenv('TINKER_PHP_ENTRY_FILE');
$__entry_fn = getenv('TINKER_PHP_ENTRY_FN') ?: 'run';
$__args_file = getenv('TINKER_PHP_ARGS_FILE');
$__result_file = getenv('TINKER_PHP_RESULT_FILE');

$__args_raw = file_get_contents($__args_file);
$__args = json_decode($__args_raw, true, 512, JSON_THROW_ON_ERROR);
if (!is_array($__args)) {
    fwrite(STDERR, "Decoded args must be array\n");
    exit(1);
}

require_once $__entry_file;

$__callable = $__entry_fn;
if (strpos($__entry_fn, '::') !== false) {
    $__callable = explode('::', $__entry_fn, 2);
} elseif (strpos($__entry_fn, '.') !== false) {
    $__callable = explode('.', $__entry_fn, 2);
}
if (!is_callable($__callable)) {
    fwrite(STDERR, "Entry callable not found: " . $__entry_fn . "\n");
    exit(1);
}

$__call_args = [];
foreach ($__args as $__k => $__v) {
    $__call_args[$__k] = &$__args[$__k];
}

try {
    $__val = call_user_func_array($__callable, $__call_args);
    $__out = [
        'kind' => 'return',
        'arguments' => $__args,
        'value' => $__val,
    ];
} catch (\Throwable $__e) {
    $__out = [
        'kind' => 'throw',
        'arguments' => $__args,
        'value' => [
            'name' => get_class($__e),
            'message' => $__e->getMessage(),
        ],
    ];
}

$__json = json_encode($__out, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR);
file_put_contents($__result_file, $__json);
""".strip() + "\n"


def _execute_php_native(
    prepared: dict[str, Any],
    *,
    instrument: bool,
    runs: int = 2,
) -> dict[str, Any]:
    php_bin = _resolve_php_bin()
    timeout_s = max(5.0, prepared["timeoutMs"] / 1000.0)
    multifile = is_multifile_task(prepared)
    execution_kind = prepared["executionKind"]
    argv = list(prepared.get("argv") or [])
    stdin_text = str(prepared.get("stdin") or "")

    with tempfile.TemporaryDirectory(prefix="tinker-php-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        harness_path = meta_dir / "__tinker_php_harness.php"
        if execution_kind == "function":
            harness_path.write_text(PHP_FUNCTION_HARNESS, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            trace_file = (meta_dir / f"trace_{run_idx}.jsonl") if instrument else None
            if trace_file is not None and trace_file.exists():
                trace_file.unlink()

            extra_env: dict[str, str] = {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
            }
            if trace_file is not None:
                extra_env["TINKER_TRACE_FILE"] = str(trace_file)

            with _RealIoRunContext(
                prepared,
                root_dir=root_dir,
                run_idx=run_idx,
                extra_env=extra_env,
                trace_file=trace_file,
                instrument=instrument,
            ) as io_ctx:
                sandbox_dir = io_ctx.sandbox_dir
                script_rel_paths: set[str] = set()
                if multifile:
                    for rel, content in prepared["files"].items():
                        norm_rel = _safe_sandbox_rel_path(rel)
                        script_rel_paths.add(norm_rel)
                        sp = sandbox_dir / norm_rel
                        sp.parent.mkdir(parents=True, exist_ok=True)
                        sp.write_text(content, encoding="utf-8")
                    entry_rel = _safe_sandbox_rel_path(prepared["entryFile"])
                    entry_script_arg = entry_rel
                    entry_script_abs = sandbox_dir / entry_rel
                else:
                    entry_script_abs = meta_dir / "solution.php"
                    entry_script_abs.write_text(prepared["source"], encoding="utf-8")
                    entry_script_arg = str(entry_script_abs)
                io_ctx.add_ignore_paths(script_rel_paths)

                inc_parts = [".", str(sandbox_dir)]
                for sub in ("src", "lib"):
                    if (sandbox_dir / sub).is_dir():
                        inc_parts.append(str(sandbox_dir / sub))
                php_flags = [
                    "-d",
                    "display_errors=stderr",
                    "-d",
                    "error_reporting=E_ALL",
                    "-d",
                    f"include_path={':'.join(inc_parts)}",
                ]

                run_env = dict(io_ctx.run_env)
                res_file: Path | None = None
                if execution_kind == "function":
                    args_file = meta_dir / f"args_{run_idx}.json"
                    res_file = meta_dir / f"res_{run_idx}.json"
                    if res_file.exists():
                        res_file.unlink()
                    args_file.write_text(_json_compact(encode_readable(prepared["args"])), encoding="utf-8")
                    run_env["TINKER_PHP_ENTRY_FILE"] = str(entry_script_abs)
                    run_env["TINKER_PHP_ENTRY_FN"] = str(prepared["entry"])
                    run_env["TINKER_PHP_ARGS_FILE"] = str(args_file)
                    run_env["TINKER_PHP_RESULT_FILE"] = str(res_file)
                    cmd = [php_bin, *php_flags, str(harness_path)]
                else:
                    cmd = [php_bin, *php_flags, entry_script_arg, *argv]

                run_cmd = io_ctx.wrap_cmd(cmd)
                proc = _run_binary_clean_env(
                    run_cmd,
                    cwd=sandbox_dir,
                    stdin_text=stdin_text,
                    timeout_s=timeout_s,
                    env=run_env,
                )

                strip_dirs = (sandbox_dir, meta_dir, root_dir)
                if execution_kind == "cli":
                    outcome: dict[str, Any] = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stdout), strip_dirs),
                        "stderr": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stderr), strip_dirs),
                    }
                else:
                    assert res_file is not None
                    if proc.returncode != 0 or not res_file.exists():
                        err_msg = _strip_temp_dir_paths(proc.stderr.strip() or proc.stdout.strip(), strip_dirs)
                        raise RuntimeError(f"PHP execution failed (rc={proc.returncode}): {err_msg[:2000]}")
                    payload = json.loads(res_file.read_text(encoding="utf-8"))
                    out_kind = payload.get("kind")
                    _demand(out_kind in ("return", "throw"), f"Invalid PHP harness outcome kind: {out_kind!r}")
                    out_args = io_ctx.normalize_value(decode_readable(payload.get("arguments", [])))
                    out_val = io_ctx.normalize_value(decode_readable(payload.get("value")))
                    outcome = {
                        "kind": out_kind,
                        "graph": describe_graph([*out_args, out_val], allow_exceptions=True),
                    }
                raw_trace = trace_file.read_text(encoding="utf-8", errors="replace") if (trace_file and trace_file.exists()) else ""
                cur = io_ctx.finalize(outcome=outcome, raw_trace=raw_trace)

            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic PHP outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic PHP effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic PHP world across 2x runs")
        assert first_res is not None
        return first_res


def _execute_native(prepared: dict[str, Any], *, instrument: bool, runs: int = 2) -> dict[str, Any]:
    lang = prepared["language"]
    if lang == "java":
        return _execute_java_native(prepared, instrument=instrument, runs=runs)
    if lang == "rust":
        return _execute_rust_native(prepared, instrument=instrument, runs=runs)
    if lang == "c":
        return _execute_c_native(prepared, instrument=instrument, runs=runs)
    if lang == "cpp":
        return _execute_cpp_native(prepared, instrument=instrument, runs=runs)
    if lang == "bash":
        return _execute_bash_native(prepared, instrument=instrument, runs=runs)
    if lang == "perl":
        return _execute_perl_native(prepared, instrument=instrument, runs=runs)
    if lang == "tcl":
        return _execute_tcl_native(prepared, instrument=instrument, runs=runs)
    if lang == "awk":
        return _execute_awk_native(prepared, instrument=instrument, runs=runs)
    if lang == "lua":
        return _execute_lua_native(prepared, instrument=instrument, runs=runs)
    if lang == "jq":
        return _execute_jq_native(prepared, instrument=instrument, runs=runs)
    if lang == "zig":
        return _execute_zig_native(prepared, instrument=instrument, runs=runs)
    if lang == "racket":
        return _execute_racket_native(prepared, instrument=instrument, runs=runs)
    if lang == "haskell":
        return _execute_haskell_native(prepared, instrument=instrument, runs=runs)
    if lang == "lean":
        return _execute_lean_native(prepared, instrument=instrument, runs=runs)
    if lang == "dafny":
        return _execute_dafny_native(prepared, instrument=instrument, runs=runs)
    if lang == "go":
        return _execute_go_native(prepared, instrument=instrument, runs=runs)
    if lang == "ruby":
        return _execute_ruby_native(prepared, instrument=instrument, runs=runs)
    if lang == "php":
        return _execute_php_native(prepared, instrument=instrument, runs=runs)
    raise ValueError(f"Unsupported language: {lang!r}")


# ---------------------------------------------------------------------------
# Preparation + Parity Verification
# ---------------------------------------------------------------------------

def _synthetic_fixture_effects(fixture_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    effects: list[dict[str, Any]] = []
    for idx, c in enumerate(fixture_calls):
        effects.append({
            "kind": "dispatch",
            "call": idx,
            "operation": c["operation"],
            "arguments": c["argumentGraph"],
        })
        effects.append({
            "kind": "settlement",
            "call": idx,
            "operation": c["operation"],
            "status": c["status"],
            "result": describe_graph([c["result"]], allow_exceptions=True),
        })
    return effects


def _derive_code_load_requests(prepared: dict[str, Any]) -> list[dict[str, Any]]:
    if not is_multifile_task(prepared):
        return []
    if isinstance(prepared.get("codeLoadPlan"), list):
        return copy.deepcopy(prepared["codeLoadPlan"])
    files = prepared["files"]
    loaded = set(prepared.get("initialLoadedFiles", [prepared["entryFile"]]))
    paths = sorted(files)
    if len(files) > ADAPTIVE_MANIFEST_FILE_THRESHOLD:
        # Teach inspection of the entry's statically resolved dependencies. Projects
        # with dynamic loading can supply codeLoadPlan from their capture adapter.
        paths = list(dict.fromkeys([prepared["entryFile"], *sorted(loaded)]))
        seen = set(paths)
        for path in paths:
            view = build_multilang_imports(files, files[path], path, prepared["language"])
            for edge in view["imports"]:
                target = edge.get("resolved_path")
                if target in files and target not in seen:
                    paths.append(target)
                    seen.add(target)
    unloaded = [p for p in paths if p not in loaded]
    return [{"path": p} for p in unloaded]


def prepare_multilang_task(
    input_task: dict[str, Any],
    *,
    trace_format: str = "compact",
    verify_native: bool = True,
) -> dict[str, Any]:
    """Compile & execute Java/Rust/C task 2x uninstrumented + 1x instrumented trace parity."""
    fmt = _validate_trace_format(trace_format)
    prepared = normalize_multilang_task(input_task)

    # Fast session-only path when live grading pre-verified tasks (avoids recompiling rustc/javac per rollout)
    if not verify_native:
        if prepared["executionKind"] == "cli" and prepared.get("expectedCli") is not None:
            ec = prepared["expectedCli"]
            return {
                **prepared,
                "outcome": {"kind": "cli", "exitCode": ec["exitCode"], "stdout": ec["stdout"], "stderr": ec["stderr"]},
                "effects": _synthetic_fixture_effects(prepared["fixture"]["calls"]),
                "traceTurns": None,
                "native2xVerified": False,
                "traceParityVerified": False,
            }
        if prepared.get("expectedOutcome") is not None:
            return {
                **prepared,
                "outcome": prepared["expectedOutcome"],
                "effects": _synthetic_fixture_effects(prepared["fixture"]["calls"]),
                "traceTurns": None,
                "native2xVerified": False,
                "traceParityVerified": False,
            }

    # 1. 2x native uninstrumented compilation & execution
    uninst = _execute_native(prepared, instrument=False, runs=2)

    # Check expectedOutcome / expectedCli / expectedFinalWorld if supplied
    if prepared["executionKind"] == "cli" and prepared.get("expectedCli") is not None:
        _demand(
            uninst["outcome"] == {"kind": "cli", **prepared["expectedCli"]},
            f"CLI outcome mismatch vs expectedCli: got {uninst['outcome']!r}, expected {prepared['expectedCli']!r}",
        )
    if prepared["executionKind"] == "function" and prepared.get("expectedOutcome") is not None:
        _demand(
            uninst["outcome"] == prepared["expectedOutcome"],
            f"Function outcome mismatch vs expectedOutcome",
        )
    if prepared["worldMode"] == "stateful" and prepared.get("expectedFinalWorld") is not None:
        w = StatefulVirtualWorld(prepared.get("initialWorld") or {})
        for c in uninst["recordedCalls"]:
            if is_stateful_world_operation(c["operation"]):
                w.execute(c["operation"], c["arguments"])
        _demand(
            w.matches_expected_final_world(prepared["expectedFinalWorld"]),
            f"Stateful final world mismatch: got {w.snapshot()!r}",
        )

    # Record verified expectedOutcome / expectedCli / expectedFinalWorld / fixture calls into canonical task
    canonical_task = copy.deepcopy(prepared["task"])
    if prepared["executionKind"] == "cli":
        canonical_task["expectedCli"] = {
            "exitCode": uninst["outcome"]["exitCode"],
            "stdout": uninst["outcome"]["stdout"],
            "stderr": uninst["outcome"]["stderr"],
        }
    else:
        roots = realize_graph(uninst["outcome"]["graph"])
        val = roots.pop()
        enc = encode_readable({"arguments": roots, "value": val})
        canonical_task["expectedOutcome"] = {
            "kind": uninst["outcome"]["kind"],
            "arguments": enc["arguments"],
            "value": enc["value"],
        }
    if prepared["worldMode"] == "stateful" and uninst["finalWorld"] is not None:
        canonical_task["expectedFinalWorld"] = {
            k: copy.deepcopy(uninst["finalWorld"][k])
            for k in ("fs", "kv")
            if k in uninst["finalWorld"] and (uninst["finalWorld"][k] or k in (prepared.get("initialWorld") or {}))
        }
    if uninst["recordedCalls"] and not canonical_task["fixture"]["calls"]:
        canonical_task["fixture"] = {
            "calls": [
                {
                    "operation": c["operation"],
                    "arguments": encode_readable(c["arguments"]),
                    "status": c["status"],
                    "result": encode_readable(c["result"], allow_exceptions=True),
                }
                for c in uninst["recordedCalls"]
            ]
        }

    # 2. Instrumented trace run asserting 100% parity with uninstrumented native run
    trace_turns: list[list[str]] | None = None
    trace_parity_verified = False
    if fmt != "actions-only":
        inst = _execute_native(prepared, instrument=True, runs=1)
        _demand(inst["outcome"] == uninst["outcome"], "Instrumented outcome diverged from uninstrumented native run")
        _demand(inst["effects"] == uninst["effects"], "Instrumented effects diverged from uninstrumented native run")
        _demand(inst["finalWorld"] == uninst["finalWorld"], "Instrumented world diverged from uninstrumented native run")
        trace_parity_verified = True
        num_io = len(uninst["recordedCalls"])
        trace_turns = parse_trace_turns(inst["rawTrace"], num_turns=num_io + 1, trace_format=fmt)

    # Update fixture calls in prepared so session grading has exact recorded calls
    final_fixture_calls = uninst["recordedCalls"] if uninst["recordedCalls"] else prepared["fixture"]["calls"]

    result = {
        **prepared,
        "task": canonical_task,
        "fixture": {"calls": final_fixture_calls},
        "outcome": uninst["outcome"],
        "effects": uninst["effects"],
        "finalWorld": uninst["finalWorld"],
        "traceTurns": trace_turns,
        "native2xVerified": True,
        "traceParityVerified": trace_parity_verified,
    }
    if prepared["executionKind"] == "cli":
        result["expectedCli"] = canonical_task["expectedCli"]
    if prepared["worldMode"] == "stateful" and "expectedFinalWorld" in canonical_task:
        result["expectedFinalWorld"] = canonical_task["expectedFinalWorld"]
    # Validate conversation generation before returning
    readable_messages_from_multilang(result, trace_format=fmt)
    return result


# ---------------------------------------------------------------------------
# Causal Readable Conversation Builder (including Batched Parallel Tool Calls)
# ---------------------------------------------------------------------------

def _assistant_message(action: dict[str, Any], trace: list[str], channel: str) -> dict[str, Any]:
    action_block = "```json\n" + _json_compact(action) + "\n```"
    if channel == "thinking":
        if not trace:
            return {"role": "assistant", "content": action_block}
        return {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "\n".join(trace)},
                {"type": "text", "text": action_block},
            ],
        }
    prefix = ("\n".join(trace) + "\n") if trace else ""
    return {"role": "assistant", "content": prefix + action_block}


def _assistant_tool_calls_message(
    calls_spec: list[tuple[str, list[Any], str]],
    trace: list[str],
    channel: str,
) -> dict[str, Any]:
    tool_calls = [
        {
            "type": "function",
            "id": call_id,
            "function": {
                "name": op,
                "arguments": _json_compact({"arguments": encoded_args}),
            },
        }
        for op, encoded_args, call_id in calls_spec
    ]
    if channel == "thinking":
        if not trace:
            return {"role": "assistant", "content": "", "tool_calls": tool_calls}
        return {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "\n".join(trace)}],
            "tool_calls": tool_calls,
        }
    return {"role": "assistant", "content": "\n".join(trace), "tool_calls": tool_calls}


def _observation(operation: str, status: str, value: Any, tool_call_id: str | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "tool",
        "name": operation,
        "content": _json_compact({"status": status, "value": encode_readable(value, allow_exceptions=True)}),
    }
    if tool_call_id:
        msg["tool_call_id"] = tool_call_id
    return msg


def _args_depend_on_prior_values(args_json: str, prior_values: list[Any]) -> bool:
    for v in prior_values:
        if isinstance(v, str) and len(v) >= 2 and v in args_json:
            return True
    return False


def _group_dispatches_into_turns(
    dispatches: list[dict[str, Any]],
    settlements: dict[int, dict[str, Any]],
    *,
    batch_commutative_reads: bool,
) -> list[list[int]]:
    """Group dispatch indices into assistant turns; optionally batch independent commutative reads."""
    if not batch_commutative_reads:
        return [[i] for i in range(len(dispatches))]
    groups: list[list[int]] = []
    i = 0
    n = len(dispatches)
    while i < n:
        rec = dispatches[i]
        args = realize_graph(rec["arguments"])
        if not is_commutative_read_call(rec["operation"], args):
            groups.append([i])
            i += 1
            continue
        batch = [i]
        prior_vals = [realize_graph(settlements[rec["call"]]["result"])[0]]
        j = i + 1
        while j < n:
            nxt = dispatches[j]
            nxt_args = realize_graph(nxt["arguments"])
            if not is_commutative_read_call(nxt["operation"], nxt_args):
                break
            nxt_json = _json_compact(encode_readable(nxt_args))
            if _args_depend_on_prior_values(nxt_json, prior_vals):
                break
            batch.append(j)
            prior_vals.append(realize_graph(settlements[nxt["call"]]["result"])[0])
            j += 1
        groups.append(batch)
        i = j
    return groups


def readable_messages_from_multilang(
    prepared: dict[str, Any],
    *,
    trace_format: str = "compact",
    reasoning_channel: str = "thinking",
) -> list[dict[str, Any]]:
    """Build causal readable conversation messages from a prepared Java/Rust/C task."""
    fmt = _validate_trace_format(trace_format)
    channel = _validate_reasoning_channel(reasoning_channel)
    messages = initial_messages(prepared)
    dispatches = [e for e in prepared["effects"] if e["kind"] == "dispatch"]
    settlements = {e["call"]: e for e in prepared["effects"] if e["kind"] == "settlement"}
    raw_turns = prepared.get("traceTurns") if fmt != "actions-only" and isinstance(prepared.get("traceTurns"), list) else None

    call_counter = 0

    # Multi-file causal code.load turn before execution proceeds into unloaded files
    code_load_reqs = _derive_code_load_requests(prepared)
    if code_load_reqs:
        batches = code_load_reqs if all(isinstance(req, list) for req in code_load_reqs) else [code_load_reqs]
        for batch in batches:
            pending = list(batch)
            while pending:
                items = serve_multilang_code_load(prepared["files"], pending, language=prepared["language"])
                if len(pending) > 1 and any("nextCursor" in item or "retryFrom" in item for item in items):
                    # A page belongs to a particular view, even when several views
                    # share a path. Issue the first request separately before paging.
                    requests, rest = pending[:1], pending[1:]
                    items = serve_multilang_code_load(prepared["files"], requests, language=prepared["language"])
                else:
                    requests, rest = pending, []
                call_counter += 1
                cid = f"call_{call_counter}"
                load_trace = [f"inspect {len(requests)} repository view(s)"] if fmt != "actions-only" else []
                messages.append(_assistant_tool_calls_message([(CODE_LOAD_OPERATION, requests, cid)], load_trace, channel))
                messages.append(_observation(CODE_LOAD_OPERATION, "fulfilled", items, cid))
                cursor = items[0].get("nextCursor") if len(items) == 1 else None
                pending = [{**requests[0], "cursor": cursor}, *rest] if cursor else rest

    groups = _group_dispatches_into_turns(
        dispatches,
        settlements,
        batch_commutative_reads=bool(prepared.get("batchCommutativeReads")),
    )

    for grp in groups:
        # Causal invariant: a batched parallel read turn may ONLY see trace lines strictly BEFORE the first call in the batch!
        first_idx = grp[0]
        turn_lines = list(raw_turns[first_idx]) if (raw_turns is not None and first_idx < len(raw_turns)) else []
        calls_spec: list[tuple[str, list[Any], str]] = []
        obs_list: list[dict[str, Any]] = []
        for idx in grp:
            rec = dispatches[idx]
            call_args = realize_graph(rec["arguments"])
            call_counter += 1
            cid = f"call_{call_counter}"
            calls_spec.append((rec["operation"], encode_readable(call_args), cid))
            settlement = settlements.get(rec["call"])
            _demand(settlement is not None, "Missing external settlement")
            assert settlement is not None
            settled_val = realize_graph(settlement["result"])[0]
            obs_list.append(_observation(rec["operation"], settlement["status"], settled_val, cid))
        messages.append(_assistant_tool_calls_message(calls_spec, turn_lines, channel))
        messages.extend(obs_list)

    final_turn = list(raw_turns[len(dispatches)]) if (raw_turns is not None and len(dispatches) < len(raw_turns)) else []
    if prepared["outcome"].get("kind") == "cli":
        completion_action: dict[str, Any] = {
            "type": "complete",
            "kind": "cli",
            "exitCode": prepared["outcome"]["exitCode"],
            "stdout": prepared["outcome"]["stdout"],
            "stderr": prepared["outcome"]["stderr"],
        }
    else:
        roots = realize_graph(prepared["outcome"]["graph"])
        value = roots.pop()
        completion = encode_readable({"arguments": roots, "value": value})
        completion_action = {
            "type": "complete",
            "kind": prepared["outcome"]["kind"],
            "arguments": completion["arguments"],
            "value": completion["value"],
        }
    messages.append(_assistant_message(completion_action, final_turn, channel))
    return messages


# ---------------------------------------------------------------------------
# Live Grading Session (supports batched tool_calls, commutative read epochs,
# stateful virtual world, multi-file code.load, and CLI mode)
# ---------------------------------------------------------------------------

def _build_multilang_compact_initial_user_message(
    prepared: dict[str, Any],
    base_user_message: dict[str, Any],
    drop_previous_code: bool,
) -> dict[str, Any]:
    if not drop_previous_code or not is_multifile_task(prepared):
        return copy.deepcopy(base_user_message)
    language = prepared["language"]
    label = _LANG_LABELS[language]
    execution_kind = prepared.get("executionKind") or "function"
    files = prepared["files"]
    entry_file = prepared["entryFile"]
    manifest = render_multilang_manifest(files, entry_file, [], language=language)
    parts = [
        (
            f"Execute this multi-file {label} CLI repository (compacted window; use code.load for additional slices):"
            if execution_kind == "cli"
            else f"Execute this multi-file {label} repository (compacted window; use code.load for additional slices):"
        ),
        manifest,
    ]
    if execution_kind == "cli":
        parts.append("Command argv: " + _json_compact(prepared.get("argv") or []))
        parts.append("Stdin: " + _json_compact(prepared.get("stdin") or ""))
    else:
        parts.append(
            f"Entry: {prepared['entry']} in {entry_file} with arguments "
            + _json_compact(encode_readable(prepared["args"]))
        )
    return {"role": "user", "content": "\n".join(parts)}


def _format_multilang_handover_continuation(
    handover_count: int,
    state: str,
    load_results: list[dict[str, Any]],
    language: str,
    *,
    aliases: Any = None,
    completed_external_calls: int = 0,
    completed_world_calls: int = 0,
) -> dict[str, Any]:
    lang_fence = _LANG_FENCES.get(language, "text")
    sections = [
        f"[Context Handover #{handover_count}]",
        "Continue execution from this exact handover checkpoint. All completed external effects and mutable virtual world state remain intact—do NOT repeat already-completed external calls.",
        f"Completed runtime summary (harness-verified): external calls={completed_external_calls}, world calls={completed_world_calls}.",
        "",
        "### Handover State",
        state.strip(),
    ]
    if isinstance(aliases, str) and aliases.strip():
        sections.extend(["", "### Live Mutations & Aliases", aliases.strip()])
    elif isinstance(aliases, list):
        alias_lines = [str(a).strip() for a in aliases if a is not None and str(a).strip()]
        if alias_lines:
            sections.extend(["", "### Live Mutations & Aliases", *(f"- {ln}" for ln in alias_lines)])
    if load_results:
        sections.extend(["", "### Preloaded Code Slices"])
        for item in load_results:
            if "error" in item:
                sections.append(f"- {item.get('path') or '(unknown)'}: ERROR: {item['error']}")
                continue
            mode = item.get("mode", "file")
            s_ln = item.get("start_line") if "start_line" in item else item.get("startLine")
            e_ln = item.get("end_line") if "end_line" in item else item.get("endLine")
            if s_ln is not None and e_ln is not None:
                range_tag = f", L{s_ln}-L{e_ln}"
            elif item.get("symbol"):
                range_tag = f", symbol={item['symbol']}"
            else:
                range_tag = ""
            fence = "text" if mode in ("outline", "imports") else lang_fence
            sections.append(f"File: {item.get('path', '')} ({mode}{range_tag})")
            sections.append(f"```{fence}\n{item.get('content', '')}\n```")
    return {"role": "user", "content": "\n".join(sections)}


class MultilangExecutionSession:
    """Stateful live grading session for multi-language execution tasks (including handover compaction)."""

    def __init__(self, prepared: dict[str, Any]) -> None:
        self._prepared = prepared
        self._language: str = prepared["language"]
        self._execution_kind: str = prepared.get("executionKind") or "function"
        self._world_mode: str = prepared.get("worldMode") or "scripted"
        self._is_stateful = self._world_mode == "stateful"
        self._handover_enabled = _is_handover_enabled(prepared)
        self._world: StatefulVirtualWorld | None = (
            StatefulVirtualWorld(prepared.get("initialWorld") or {})
            if self._is_stateful
            else None
        )
        self._expected_final_world: dict[str, Any] | None = (
            prepared.get("expectedFinalWorld") if self._is_stateful else None
        )
        self.messages = initial_messages(prepared)
        self._base_messages = copy.deepcopy(self.messages)
        self._done = False
        self._completed = False
        self._success = False
        self._reason = "incomplete"
        self._failure_category: str | None = "incomplete"
        self._generated_tokens = 0
        self._calls = 0
        self._world_calls = 0
        self._total_tool_calls = 0
        self._code_load_calls = 0
        self._code_load_bytes = 0
        self._handover_count = 0
        self._turns = 0

        raw_fixture_calls = prepared["fixture"]["calls"]
        self._fixture_calls: list[dict[str, Any]] = (
            [c for c in raw_fixture_calls if not is_stateful_world_operation(c["operation"])]
            if self._is_stateful
            else list(raw_fixture_calls)
        )
        self._expected_is_read: list[bool] = [
            is_commutative_read_call(
                c["operation"],
                c["arguments"] if "arguments" in c else realize_graph(c["argumentGraph"]),
            )
            for c in self._fixture_calls
        ]
        self._consumed: list[bool] = [False] * len(self._fixture_calls)
        self._epoch_start = 0
        self._recorded_by_index: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        self._max_turns = int(prepared["task"].get("maxTurns", 256))

    def _match_expected_call(self, operation: str, args: list[Any], actual_arg_graph: dict[str, Any]) -> int:
        fixture_calls = self._fixture_calls
        total = len(fixture_calls)
        if self._epoch_start >= total:
            return -1
        canon_op = canonicalize_operation_name(operation)
        if self._expected_is_read[self._epoch_start]:
            if not is_commutative_read_call(canon_op, args):
                return -1
            epoch_end = self._epoch_start
            while epoch_end < total and self._expected_is_read[epoch_end]:
                epoch_end += 1
            for idx in range(self._epoch_start, epoch_end):
                if self._consumed[idx]:
                    continue
                cand = fixture_calls[idx]
                if canonicalize_operation_name(cand["operation"]) == canon_op and _expected_arguments_match(
                    canon_op, args, actual_arg_graph, cand
                ):
                    return idx
            return -1
        barrier = fixture_calls[self._epoch_start]
        if canonicalize_operation_name(barrier["operation"]) == canon_op and _expected_arguments_match(
            canon_op, args, actual_arg_graph, barrier
        ):
            return self._epoch_start
        return -1

    def _count(self, total: int) -> None:
        _demand(
            isinstance(total, int) and not isinstance(total, bool) and total >= self._generated_tokens,
            "Generated token count must be cumulative and monotonic",
        )
        self._generated_tokens = total

    def grade(self, total: int | None = None) -> dict[str, Any]:
        if total is not None:
            self._count(total)
        ok = self._done and self._success
        expected_external_calls = len(self._fixture_calls)
        result: dict[str, Any] = {
            "success": ok,
            "reward": (1.0 / (1.0 + self._generated_tokens / 1000.0)) if ok else 0.0,
            "reason": self._reason,
            "failureCategory": self._failure_category,
            "generatedTokens": self._generated_tokens,
            "externalCalls": self._calls,
            "matchedExternalCalls": self._calls,
            "expectedExternalCalls": expected_external_calls,
            "matched_external_calls": self._calls,
            "expected_external_calls": expected_external_calls,
            "codeLoadCalls": self._code_load_calls,
            "codeLoadBytes": self._code_load_bytes,
            "handoverCount": self._handover_count,
            "complete": self._completed,
        }
        if self._is_stateful and self._world is not None:
            result["worldCalls"] = self._world_calls
            result["finalWorld"] = self._world.snapshot()
        return result

    def _reject(self, why: str, category: str | None = None) -> dict[str, Any]:
        self._done = True
        self._success = False
        self._reason = why
        self._failure_category = category if category is not None else why
        return {"messages": [], "done": self._done, "grade": self.grade()}

    def step(self, action_input: Any, total: int | None = None) -> dict[str, Any]:
        if total is not None:
            self._count(total)
        if self._done:
            return {"messages": [], "done": self._done, "grade": self.grade()}
        self._turns += 1
        if self._turns > self._max_turns:
            return self._reject("turn-limit")

        try:
            action = parse_student_action(action_input)
        except Exception:
            return self._reject("invalid-action", "malformed-action")

        fixture_calls = self._fixture_calls

        if action["type"] == "complete":
            try:
                if self._calls != len(fixture_calls) or self._epoch_start != len(fixture_calls):
                    return self._reject("incomplete-or-invalid-completion", "missing-external-effects")

                expected_ext_effects = _external_effects_only(
                    self._prepared.get("effects") or [],
                    exclude_world=self._is_stateful,
                )
                expected_dispatches = sorted(
                    (e for e in expected_ext_effects if e.get("kind") == "dispatch"),
                    key=lambda e: e["call"],
                )
                expected_settlements = sorted(
                    (e for e in expected_ext_effects if e.get("kind") == "settlement"),
                    key=lambda e: e["call"],
                )
                recorded_dispatches = [self._recorded_by_index[i][0] for i in range(len(fixture_calls))]
                recorded_settlements = [self._recorded_by_index[i][1] for i in range(len(fixture_calls))]
                effects_ok = (
                    len(expected_ext_effects) == 2 * len(fixture_calls)
                    and recorded_dispatches == expected_dispatches
                    and recorded_settlements == expected_settlements
                )
                world_state_ok = (
                    True
                    if not self._is_stateful or self._world is None
                    else self._world.matches_expected_final_world(self._expected_final_world)
                )

                if self._execution_kind == "cli":
                    self._completed = True
                    self._done = True
                    exp_cli = self._prepared.get("expectedCli") or self._prepared.get("outcome") or {
                        "exitCode": 0,
                        "stdout": "",
                        "stderr": "",
                    }
                    if action["kind"] != "cli":
                        self._success = False
                        self._reason = "outcome-mismatch"
                        self._failure_category = "wrong-completion-kind"
                    elif action["exitCode"] != exp_cli["exitCode"]:
                        self._success = False
                        self._reason = "outcome-mismatch"
                        self._failure_category = "wrong-exit-code"
                    elif action["stdout"] != exp_cli["stdout"]:
                        self._success = False
                        self._reason = "outcome-mismatch"
                        self._failure_category = "wrong-stdout"
                    elif action["stderr"] != exp_cli["stderr"]:
                        self._success = False
                        self._reason = "outcome-mismatch"
                        self._failure_category = "wrong-stderr"
                    elif not effects_ok:
                        self._success = False
                        self._reason = "outcome-mismatch"
                        self._failure_category = "effect-mismatch"
                    elif not world_state_ok:
                        self._success = False
                        self._reason = "world-state-mismatch"
                        self._failure_category = "world-state-mismatch"
                    else:
                        self._success = True
                        self._reason = "verified-complete-execution"
                        self._failure_category = None
                    return {"messages": [], "done": self._done, "grade": self.grade()}

                if action["kind"] == "cli":
                    self._completed = True
                    self._done = True
                    self._success = False
                    self._reason = "outcome-mismatch"
                    self._failure_category = "wrong-completion-kind"
                    return {"messages": [], "done": self._done, "grade": self.grade()}

                args_provided = "arguments" in action
                result = decode_readable(
                    {"arguments": action["arguments"] if args_provided else [], "value": action["value"]}
                )
                expected_outcome = self._prepared["outcome"]
                expected_roots = realize_graph(expected_outcome["graph"])
                expected_val = expected_roots.pop()
                if args_provided:
                    _demand(
                        isinstance(result["arguments"], list) and len(result["arguments"]) == len(self._prepared["args"]),
                        "Input argument arity changed",
                    )
                self._completed = True
                self._done = True
                kind_ok = action["kind"] == expected_outcome["kind"]
                value_ok = _semantic_flat_equal(result["value"], expected_val)
                args_ok = (not args_provided) or all(
                    _semantic_flat_equal(a, e) for a, e in zip(result["arguments"], expected_roots)
                )
                outcome_ok = kind_ok and value_ok and args_ok
                self._success = outcome_ok and effects_ok and world_state_ok
                self._reason = (
                    "verified-complete-execution"
                    if self._success
                    else ("outcome-mismatch" if (not outcome_ok or not effects_ok) else "world-state-mismatch")
                )
                self._failure_category = None
                if not self._success:
                    if not kind_ok:
                        self._failure_category = "wrong-completion-kind"
                    elif not args_ok:
                        self._failure_category = "mutation-mismatch"
                    elif not value_ok:
                        self._failure_category = "wrong-exception" if action["kind"] == "throw" else "wrong-return"
                    elif not effects_ok:
                        self._failure_category = "effect-mismatch"
                    else:
                        self._failure_category = "world-state-mismatch"
                return {"messages": [], "done": self._done, "grade": self.grade()}
            except Exception:
                return self._reject("incomplete-or-invalid-completion", "invalid-completion")

        try:
            batch = action["calls"] if action["type"] == "calls" else [action]
            observations: list[dict[str, Any]] = []
            compacted = False
            compacted_messages: list[dict[str, Any]] | None = None
            for item in batch:
                args = decode_readable(item["arguments"])
                _demand(isinstance(args, list), "Call arguments must be a list")
                if item["operation"] == CONTEXT_HANDOVER_OPERATION:
                    _demand(self._handover_enabled, "context.handover is not enabled for this task")
                    payload = args[0] if len(args) == 1 and isinstance(args[0], dict) else None
                    _demand(
                        isinstance(payload, dict)
                        and isinstance(payload.get("state"), str)
                        and len(payload["state"].strip()) > 0
                        and len(payload["state"]) <= 65536,
                        "context.handover requires a non-empty bounded state string",
                    )
                    assert isinstance(payload, dict)
                    raw_aliases = payload.get("aliases")
                    if raw_aliases is None:
                        raw_aliases = payload.get("mutations")
                    _demand(
                        raw_aliases is None
                        or (isinstance(raw_aliases, str) and len(raw_aliases) <= 8192)
                        or (isinstance(raw_aliases, list) and len(raw_aliases) <= 64),
                        "context.handover aliases must be a bounded string or list",
                    )
                    raw_load = payload.get("load")
                    if raw_load is None:
                        raw_load = []
                    _demand(isinstance(raw_load, list), "context.handover load must be a list of code.load directives")
                    drop_prev = payload.get("drop_previous_code")
                    if drop_prev is None:
                        drop_prev = payload.get("dropPreviousCode", True)
                    _demand(isinstance(drop_prev, bool), "context.handover drop_previous_code must be a boolean")
                    load_results: list[dict[str, Any]] = []
                    if raw_load:
                        if is_multifile_task(self._prepared):
                            load_results = serve_multilang_code_load(
                                self._prepared["files"], raw_load, language=self._language
                            )
                            self._code_load_calls += 1
                            self._code_load_bytes += sum(
                                int(it.get("bytes", 0))
                                for it in load_results
                                if isinstance(it, dict) and isinstance(it.get("bytes"), int)
                            )
                        else:
                            load_results = [
                                {"path": str(r.get("path", "") if isinstance(r, dict) else ""), "error": "No multi-file codebase attached"}
                                for r in raw_load
                            ]
                    self._handover_count += 1
                    self._total_tool_calls += 1
                    sys_msg = next(m for m in self._base_messages if m.get("role") == "system")
                    td_msg = next((m for m in self._base_messages if m.get("role") == "tool_declare"), None)
                    base_user = next(m for m in self._base_messages if m.get("role") == "user")
                    compact_task = _build_multilang_compact_initial_user_message(self._prepared, base_user, drop_prev)
                    cont_msg = _format_multilang_handover_continuation(
                        self._handover_count,
                        payload["state"],
                        load_results,
                        self._language,
                        aliases=raw_aliases,
                        completed_external_calls=self._calls,
                        completed_world_calls=self._world_calls,
                    )
                    merged_user = {
                        "role": "user",
                        "content": f"{compact_task['content']}\n\n{cont_msg['content']}",
                    }
                    compacted = True
                    compacted_messages = [
                        copy.deepcopy(sys_msg),
                        *([copy.deepcopy(td_msg)] if td_msg is not None else []),
                        merged_user,
                    ]
                    tc_id = item.get("toolCallId") or f"handover_{self._handover_count}"
                    observations.append(
                        _observation(
                            CONTEXT_HANDOVER_OPERATION,
                            "fulfilled",
                            {
                                "compacted": True,
                                "handoverCount": self._handover_count,
                                "drop_previous_code": drop_prev,
                                "loaded": load_results,
                            },
                            tc_id,
                        )
                    )
                    continue
                if item["operation"] == CODE_LOAD_OPERATION:
                    _demand(is_multifile_task(self._prepared), "code.load is only available on multi-file tasks")
                    result_items = serve_multilang_code_load(
                        self._prepared["files"], args, language=self._language
                    )
                    self._code_load_calls += 1
                    self._total_tool_calls += 1
                    tc_id = item.get("toolCallId") or f"call_{self._total_tool_calls}"
                    obs = _observation(CODE_LOAD_OPERATION, "fulfilled", result_items, tc_id)
                    self._code_load_bytes += len(obs["content"].encode("utf-8"))
                    observations.append(obs)
                    continue
                if item["operation"] in (CODE_SEARCH_OPERATION, CODE_LIST_OPERATION):
                    _demand(is_multifile_task(self._prepared), f"{item['operation']} requires multi-file task")
                    nav_res = (
                        serve_code_search(self._prepared["files"], args)
                        if item["operation"] == CODE_SEARCH_OPERATION
                        else serve_code_list(self._prepared["files"], args)
                    )
                    self._code_load_calls += 1
                    self._total_tool_calls += 1
                    tc_id = item.get("toolCallId") or f"call_{self._total_tool_calls}"
                    obs = _observation(item["operation"], "fulfilled", nav_res, tc_id)
                    self._code_load_bytes += len(obs["content"].encode("utf-8"))
                    observations.append(obs)
                    continue
                if self._is_stateful and self._world is not None and is_stateful_world_operation(item["operation"]):
                    status, value = self._world.execute(item["operation"], args)
                    self._world_calls += 1
                    self._total_tool_calls += 1
                    tc_id = item.get("toolCallId") or f"call_{self._total_tool_calls}"
                    observations.append(_observation(item["operation"], status, value, tc_id))
                    continue

                actual_arg_graph = describe_graph(args)
                matched_idx = self._match_expected_call(item["operation"], args, actual_arg_graph)
                _demand(matched_idx >= 0, "External request mismatch")
                expected = fixture_calls[matched_idx]
                self._consumed[matched_idx] = True
                while self._epoch_start < len(fixture_calls) and self._consumed[self._epoch_start]:
                    self._epoch_start += 1
                status = expected["status"]
                value = expected["result"]
                self._recorded_by_index[matched_idx] = (
                    {
                        "kind": "dispatch",
                        "call": matched_idx,
                        "operation": expected["operation"],
                        "arguments": expected["argumentGraph"],
                    },
                    {
                        "kind": "settlement",
                        "call": matched_idx,
                        "operation": expected["operation"],
                        "status": status,
                        "result": describe_graph([value], allow_exceptions=True),
                    },
                )
                self._calls += 1
                self._total_tool_calls += 1
                tc_id = item.get("toolCallId") or f"call_{self._total_tool_calls}"
                observations.append(_observation(item["operation"], status, value, tc_id))
            out: dict[str, Any] = {"messages": observations, "done": False}
            if compacted and compacted_messages is not None:
                out["compacted"] = True
                out["compactedMessages"] = compacted_messages
            return out
        except Exception:
            return self._reject("external-request-mismatch", "incorrect-external-request")

    def close(self) -> None:
        self._done = True


def create_reactive_session(task: dict[str, Any]):
    from .reactive import ReactiveSession

    return ReactiveSession(task)


def create_multilang_session(prepared: dict[str, Any]) -> MultilangExecutionSession:
    return MultilangExecutionSession(prepared)


# ---------------------------------------------------------------------------
# Audit & Export
# ---------------------------------------------------------------------------

def audit_multilang_conversation(
    prepared: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    trace_format: str = "compact",
    reasoning_channel: str = "thinking",
) -> dict[str, Any]:
    """Replay teacher conversation through a fresh student session and verify exact match."""
    fmt = _validate_trace_format(trace_format)
    channel = _validate_reasoning_channel(reasoning_channel)
    _demand(isinstance(messages, list), "Teacher conversation must be a list")
    initial = initial_messages(prepared)
    _demand(messages[: len(initial)] == initial, "Teacher initial prompt differs from live prompt")
    expected_messages = readable_messages_from_multilang(
        prepared,
        trace_format=fmt,
        reasoning_channel=channel,
    )
    _demand(messages == expected_messages, "Teacher narration or observations differ from causal source events")

    session = create_multilang_session(prepared)
    index = len(initial)
    calls = 0
    narration_lines = 0
    assistant_bytes = 0
    observation_bytes = 0
    try:
        while index < len(messages):
            message = messages[index]
            index += 1
            _demand(
                message.get("role") == "assistant" and isinstance(message.get("content"), (str, list)),
                "Expected a teacher action",
            )
            visible = assistant_visible_text(message)
            thinking = assistant_thinking_text(message)
            action = parse_student_action(message)
            fence = visible.find("```")
            prose = visible.strip() if (isinstance(message.get("tool_calls"), list) and message["tool_calls"]) else ("" if fence < 0 else visible[:fence].strip())
            narration = "\n".join(part for part in (thinking.strip(), prose) if part)
            if narration:
                narration_lines += len(narration.split("\n"))
            assistant_bytes += len(visible.encode("utf-8")) + len(thinking.encode("utf-8"))
            if message.get("tool_calls"):
                assistant_bytes += len(_json_compact(message["tool_calls"]).encode("utf-8"))
            step_res = session.step(message, 0)
            _demand(not step_res["done"] or step_res["grade"]["success"], f"Teacher replay failed: {step_res.get('grade')}")
            if action["type"] == "call":
                calls += 1
            elif action["type"] == "calls":
                calls += len(action["calls"])
            for obs in step_res["messages"]:
                _demand(index < len(messages) and messages[index] == obs, "Teacher observation differs from live environment")
                index += 1
                observation_bytes += len(obs["content"].encode("utf-8"))
            _demand(not step_res["done"] or index == len(messages), "Teacher conversation continues after completion")
        final_grade = session.grade()
        _demand(final_grade["success"], "Teacher conversation never completed")
        if fmt == "actions-only":
            _demand(narration_lines == 0, "Removed teacher narration remains in actions-only output")
        return {
            "replayVerified": True,
            "canonicalCausalNarration": True,
            "observationsMatched": True,
            "traceFormat": fmt,
            "reasoningChannel": channel,
            "messages": len(messages),
            "calls": calls,
            "codeLoadCalls": final_grade["codeLoadCalls"],
            "codeLoadBytes": final_grade["codeLoadBytes"],
            "narrationLines": narration_lines,
            "assistantBytes": assistant_bytes,
            "observationBytes": observation_bytes,
        }
    finally:
        session.close()


def export_multilang_example(
    task: dict[str, Any],
    *,
    trace_format: str = "compact",
    reasoning_channel: str = "thinking",
) -> dict[str, Any]:
    """Compile & run native Java/Rust/C task 2x + semantic tracer parity + replay audit."""
    fmt = _validate_trace_format(trace_format)
    channel = _validate_reasoning_channel(reasoning_channel)
    prepared = prepare_multilang_task(task, trace_format=fmt, verify_native=True)
    messages = readable_messages_from_multilang(
        prepared,
        trace_format=fmt,
        reasoning_channel=channel,
    )
    trace_audit = audit_multilang_conversation(
        prepared,
        messages,
        trace_format=fmt,
        reasoning_channel=channel,
    )
    lang = prepared["language"]
    meta: dict[str, Any] = copy.deepcopy(task.get("metadata") or {})
    if task.get("features") is not None:
        meta["features"] = copy.deepcopy(task["features"])
    if task.get("tier") is not None:
        meta["tier"] = task["tier"]
    meta.update({
        "language": lang,
        "sourceVerified": True,
        "native2xVerified": bool(prepared.get("native2xVerified")),
        "traceParityVerified": bool(prepared.get("traceParityVerified")),
        "teacher": f"native-{lang}-reference",
        "traceFormat": fmt,
        "reasoningChannel": channel,
        "traceAudit": trace_audit,
        "traceRenderer": (
            "native-perl-db-semantic-compact"
            if lang == "perl"
            else (
                "native-tcl-exec-trace-compact"
                if lang == "tcl"
                else (
                    "native-awk-semantic-compact"
                    if lang == "awk"
                    else (
                        "native-lua-sethook-compact"
                        if lang == "lua"
                        else (
                            "native-jq-pipeline-compact"
                            if lang == "jq"
                            else f"native-{lang}-semantic-block-compact"
                        )
                    )
                )
            )
        ),
        "externalObservationsTrainable": False,
        "runtimeIdentifiersInTargets": False,
        "externalCalls": len(prepared["fixture"]["calls"]),
        "profile": "sequential-data-execution",
        "exceptionProfile": "declared-error/name-message/1",
        "optimizerSteps": 0,
    })
    if is_multifile_task(prepared):
        meta["multifile"] = True
        meta["fileCount"] = len(prepared["files"])
        meta["entryFile"] = prepared["entryFile"]
        meta["codeLoadCalls"] = trace_audit["codeLoadCalls"]
        meta["codeLoadBytes"] = trace_audit["codeLoadBytes"]
    if prepared["worldMode"] == "stateful":
        meta["worldMode"] = "stateful"
    if prepared["executionKind"] == "cli":
        meta["executionKind"] = "cli"
    return {
        "schema": TINKER_MULTILANG_EXECUTION_SCHEMA,
        "id": prepared["id"],
        "family": prepared["family"],
        "sourceHash": prepared["sourceHash"],
        "task": prepared["task"],
        "messages": messages,
        "metadata": meta,
    }


def audit_multilang_supervision(tasks: list[dict[str, Any]], options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministic feature-stratified supervision audit for Java/Rust/C tasks."""
    opts = options or {}
    formats = list(opts.get("formats", TINKER_TRACE_FORMATS))
    sample_per_feature = int(opts.get("samplePerFeature", 2))
    seed = int(opts.get("seed", 17))
    include_messages = bool(opts.get("includeMessages", False))

    _demand(isinstance(tasks, list) and len(tasks) > 0, "Audit requires a nonempty task list")
    by_feature: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, dict[str, Any]] = {}
    supplied: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()

    for row in tasks:
        inp = row.get("task", row)
        if row.get("messages"):
            supplied[inp["id"]] = row
        _demand(isinstance(inp.get("id"), str) and inp["id"] not in seen_ids, "Audit task IDs must be unique")
        seen_ids.add(inp["id"])
        feats = (inp.get("metadata") or {}).get("features") or inp.get("features") or ["unclassified"]
        for feat in sorted(set(feats)):
            by_feature.setdefault(feat, []).append(inp)

    for group in by_feature.values():
        group.sort(key=lambda item: _sha256([seed, item["id"]]))
        for inp in group[:sample_per_feature]:
            selected[inp["id"]] = inp

    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    conversations: dict[str, list[dict[str, Any]]] = {}
    format_totals: dict[str, dict[str, int]] = {}
    supplied_audits: list[dict[str, Any]] = []

    want_trace = any(f != "actions-only" for f in formats)
    for tid in sorted(selected.keys()):
        inp = selected[tid]
        prepared = prepare_multilang_task(inp, trace_format="compact" if want_trace else "actions-only", verify_native=True)
        orig = supplied.get(tid)
        if orig:
            _demand(orig.get("sourceHash") == prepared["sourceHash"], "Exported source identity differs from task")
            meta = orig.get("metadata") or {}
            supplied_audits.append({
                "id": tid,
                **audit_multilang_conversation(
                    prepared,
                    orig["messages"],
                    trace_format=meta.get("traceFormat", "compact"),
                    reasoning_channel=meta.get("reasoningChannel", "thinking"),
                ),
            })
        for fmt in formats:
            msgs = readable_messages_from_multilang(prepared, trace_format=fmt)
            audit = audit_multilang_conversation(prepared, msgs, trace_format=fmt)
            row = {
                "id": prepared["id"],
                "family": prepared["family"],
                "language": prepared["language"],
                "sourceHash": prepared["sourceHash"],
                "taskDigest": _sha256(prepared["task"]),
                "traceFormat": fmt,
                **audit,
                **({"messages": msgs} if include_messages else {}),
            }
            rows.append(row)
            key = _sha256([fmt, msgs[: _initial_prefix_length(msgs)]])
            conversations.setdefault(key, []).append({"id": tid, "traceFormat": fmt, "messages": msgs})
            tot = format_totals.setdefault(
                fmt, {"conversations": 0, "narrationLines": 0, "assistantBytes": 0, "observationBytes": 0}
            )
            tot["conversations"] += 1
            tot["narrationLines"] += audit["narrationLines"]
            tot["assistantBytes"] += audit["assistantBytes"]
            tot["observationBytes"] += audit["observationBytes"]

    for group in conversations.values():
        for idx in range(1, len(group)):
            left = group[0]
            right = group[idx]
            pairs.append({
                "left": left["id"],
                "right": right["id"],
                "traceFormat": left["traceFormat"],
                **_audit_causal_prefix_pair(left["messages"], right["messages"]),
            })

    divergences = sum(1 for p in pairs if p.get("testedDivergence"))
    return {
        "schema": "tinker-supervision-audit/1",
        "evidenceKind": "local-teacher-data-audit",
        "modelPerformanceEvidence": False,
        "valid": True,
        "success": True,
        "failures": [],
        "summary": {
            "inputTasks": len(tasks),
            "sampleTasks": len(selected),
            "conversations": len(rows),
            "formats": formats,
            "causalPairs": len(pairs),
            "causalDivergencesChecked": divergences,
        },
        "seed": seed,
        "samplePerFeature": sample_per_feature,
        "inputTasks": len(tasks),
        "inputDigest": _sha256(tasks),
        "sampleTasks": len(selected),
        "formats": formats,
        "allReplayed": all(r["replayVerified"] for r in rows),
        "formatTotals": format_totals,
        "causalPairs": pairs,
        "causalDivergencesChecked": divergences,
        "suppliedConversationAudits": supplied_audits,
        "rows": rows,
    }


__all__ = [
    "MULTILANG_LANGUAGES",
    "TINKER_MULTILANG_EXECUTION_SCHEMA",
    "MultilangExecutionSession",
    "audit_multilang_conversation",
    "audit_multilang_supervision",
    "create_multilang_session",
    "export_multilang_example",
    "initial_messages",
    "is_multilang_language",
    "normalize_multilang_task",
    "prepare_multilang_task",
    "readable_messages_from_multilang",
]
