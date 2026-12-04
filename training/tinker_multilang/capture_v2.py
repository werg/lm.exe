"""Unified Zero-Modification OS Capture Harness & Bridge v2 Effect Router.

Implements Environment & Capture v2 end-to-end (`docs/capture-v2-architecture.md`):
  1. ``UnifiedHostV2Router``: single dispatcher unifying all 12 host effect families
     across ``effects_v2`` and ``effects_v2_ext`` with transparent ``FaultInjector``
     integration, unified virtual clock propagation, recursive ``proc.exec`` subagent
     dispatch, canonical chronological effect logging, and semantic world snapshots.
  2. ``capture_unmodified_program``: zero-modification OS-level capture engine running
     unmodified real programs under ``strace -f -y``, ``LD_PRELOAD=tinker_det_shim.so``,
     loopback HTTP/TCP fixture proxies, SQLite before/after table snapshots, 2x
     determinism verification, always-on 29-language native runtime tracing, and
     Causal-DAG construction.
  3. ``capture_happy_and_chaos_pair``: automatic paired counterfactual generator
     running the exact same unmodified program in both a happy-path world and a
     ``FaultInjector``-perturbed chaos world, linked by a shared ``pair_id``.
  4. ``grade_v2_episode``: authoritative grader combining ``grade_causal_effect_trace``
     with semantic text FS, binary FS SHA-256, POSIX metadata, SQLite DB table
     snapshot, MQ snapshot, DOM/storage snapshot, and CLI exit/stdout/stderr checks.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import posixpath
import re
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlsplit
import uuid

from tinker_multilang.causal_dag import build_causal_dag, grade_causal_effect_trace, observable_trace
from tinker_multilang.effects_v2 import (
    BinaryFsHost,
    DbConstraintError,
    DbHostError,
    DeterministicClockRngHost,
    FaultInjectedError,
    FaultInjector,
    LoopbackTcpProxy,
    ProcExecHost,
    SqliteDbHost,
    build_fault_counterfactual_world,
    compare_binary_fs_snapshots,
    compare_db_snapshots,
    compile_det_shim,
    det_shim_env,
    parse_det_shim_log,
)
from tinker_multilang.effects_v2_ext import (
    FullStackSessionHost,
    MessageQueueHost,
    NetHttpExtHost,
    PosixFsExtHost,
    SignalDeadlineHost,
    StreamingIoHost,
    parse_strace_posix_ext_events,
    semantic_json_equal,
)
from tinker_multilang.execution import _parse_strace_log


_SQLITE_MAGIC = b"SQLite format 3\x00"
_SQLITE_TRANSIENT_SUFFIXES = ("-journal", "-wal", "-shm")
_RUNTIME_NOISE_PATTERNS = (
    re.compile(r"(^|/)__pycache__(/|$)"),
    re.compile(r"\.pyc$"),
    re.compile(r"\.pyo$"),
    re.compile(r"\.cpython-[^/]+\.so$"),
    re.compile(r"\.abi3\.so$"),
    re.compile(r"(^|/)pyvenv\.cfg$"),
    re.compile(r"\.pth$"),
)

_STRACE_RET_FD_HINT_RE = re.compile(r"(=\s+-?\d+)<[^>\n]*>")
_STRACE_AT_FDCWD_HINT_RE = re.compile(r"\bAT_FDCWD<[^>\n]*>")
_STRACE_EXECVE_PREFIX_RE = re.compile(
    r"^(?:(?:\[pid\s+(?P<bpid>\d+)\]|(?P<pid>\d+))\s+)?(?P<ts>\d+\.\d+)\s+(?P<body>.*)$"
)
_STRACE_EXECVE_UNFIN_RE = re.compile(r"^(?P<name>execve(?:at)?)\((?P<args>.*)\s+<unfinished \.\.\.>$")
_STRACE_EXECVE_RES_RE = re.compile(r"^<\.\.\.\s+(?P<name>execve(?:at)?)\s+resumed>(?P<rest>.*)$")
_STRACE_EXECVE_DONE_RE = re.compile(r"^(?P<name>execve(?:at)?)\((?P<args>.*)\)\s+=\s+0\b")

_ENRICH_MODULE_LOCK = threading.Lock()
_ENRICH_MODULE_CACHE: Any = None


def _norm_rel_path(raw_path: str) -> str:
    """Normalize a workspace-relative POSIX path and forbid directory escape."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Path must be a non-empty string")
    cleaned = raw_path.replace("\\", "/")
    norm = posixpath.normpath(cleaned)
    if norm.startswith("./"):
        norm = norm[2:]
    if norm in ("", "."):
        return "."
    if norm == ".." or norm.startswith("../"):
        raise PermissionError(f"Path escapes workspace boundary: {raw_path!r}")
    return norm


def _resolve_within_dir(root_dir: Path, rel_path: str) -> Path:
    root = root_dir.resolve()
    raw = rel_path.replace("\\", "/")
    if raw.startswith("/"):
        candidate = Path(raw).resolve()
    else:
        norm = _norm_rel_path(raw)
        candidate = (root / norm).resolve() if norm != "." else root
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path escapes sandbox root {root}: {rel_path!r}") from exc
    return candidate


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sqlite_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            hdr = fh.read(len(_SQLITE_MAGIC))
        return hdr == _SQLITE_MAGIC
    except OSError:
        return False


def _is_runtime_noise_rel(rel: str) -> bool:
    if any(rel.endswith(suf) for suf in _SQLITE_TRANSIENT_SUFFIXES):
        return True
    return any(pat.search(rel) for pat in _RUNTIME_NOISE_PATTERNS)


def _unpack_args_dict(operation: str, args: Any) -> dict[str, Any]:
    """Accept dict, [dict], or convenient positional forms for known ops."""
    if args is None:
        return {}
    if isinstance(args, dict):
        return dict(args)
    if isinstance(args, (list, tuple)):
        if len(args) == 0:
            return {}
        if len(args) == 1 and isinstance(args[0], dict):
            return dict(args[0])
        # Positional convenience for common primitives
        if operation in (
            "fs.readText",
            "fs.readBytes",
            "fs.exists",
            "fs.unlink",
            "fs.list",
            "fs.readdir",
            "fs.mkdir",
            "fs.stat",
        ):
            return {"path": str(args[0])}
        if operation == "fs.writeText" and len(args) >= 2:
            return {"path": str(args[0]), "content": str(args[1])}
        if operation == "fs.writeBytes" and len(args) >= 2:
            return {"path": str(args[0]), "base64": args[1]}
        if operation == "fs.rename" and len(args) >= 2:
            return {"src": str(args[0]), "dst": str(args[1])}
        if operation == "fs.chmod" and len(args) >= 2:
            return {"path": str(args[0]), "modeOctal": args[1]}
        if operation == "fs.symlink" and len(args) >= 2:
            return {"target": str(args[0]), "linkPath": str(args[1])}
        if operation in ("env.get", "env.has"):
            return {"key": str(args[0])}
        if operation in ("db.query", "db.exec") and len(args) >= 1:
            d: dict[str, Any] = {"sql": str(args[0])}
            if len(args) >= 2:
                d["params"] = args[1]
            return d
        if operation == "time.sleep" and len(args) >= 1:
            return {"ms": int(args[0])}
        if operation == "rand.bytes" and len(args) >= 1:
            d = {"n": int(args[0])}
            if len(args) >= 2:
                d["encoding"] = str(args[1])
            return d
    raise TypeError(f"Unsupported arguments for {operation!r}: {type(args).__name__}")


def _replace_nested_str(obj: Any, replacements: Sequence[tuple[str, str]]) -> Any:
    if not replacements:
        return obj
    if isinstance(obj, str):
        s = obj
        for old, new in replacements:
            if old:
                s = s.replace(old, new)
        return s
    if isinstance(obj, list):
        return [_replace_nested_str(x, replacements) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_replace_nested_str(x, replacements) for x in obj)
    if isinstance(obj, dict):
        return {
            _replace_nested_str(k, replacements) if isinstance(k, str) else k: _replace_nested_str(v, replacements)
            for k, v in obj.items()
        }
    return obj


# ===========================================================================
# 1. UnifiedHostV2Router (All 12 Effect Families in One Clean Dispatcher)
# ===========================================================================


class UnifiedHostV2Router:
    """Unified Bridge v2 host effect router covering all 12 effect families.

    Integrates:
      1. Text & Binary FS (``fs.readText``, ``fs.writeText``, ``fs.exists``,
         ``fs.unlink``, ``fs.list``/``fs.readdir``, ``fs.mkdir``, ``fs.readBytes``,
         ``fs.writeBytes``)
      2. POSIX Extended FS (``fs.stat``, ``fs.chmod``, ``fs.symlink``,
         ``fs.rename``, ``fs.lock``, ``fs.unlock``)
      3. Environment (``env.get``, ``env.has``, ``env.keys``)
      4. HTTP, DNS & TLS (``http.request``, ``http.requestExt``, ``net.resolve``)
      5. Raw TCP Sockets (``net.connect``, ``net.write``, ``net.read``, ``net.close``)
      6. Streaming / SSE / WS (``stream.open``, ``stream.readChunk``,
         ``stream.writeChunk``, ``stream.close``)
      7. Stateful SQLite DB (``db.query``, ``db.exec``)
      8. Subprocesses & Recursive Subagents (``proc.exec`` — ``host`` OR ``subagent``)
      9. Deterministic Time & RNG (``time.now``, ``time.sleep``, ``rand.bytes``)
     10. Signals & Deadlines (``proc.onSignal``, ``proc.pollSignal``,
         ``ctx.deadline``, ``ctx.check``, ``ctx.cancel``)
     11. Message Queues / Pub-Sub (``mq.publish``, ``mq.recv``, ``mq.ack``, ``mq.nack``)
     12. Full-Stack DOM + Storage (``dom.*``, ``storage.*``)
    """

    def __init__(
        self,
        *,
        workspace_dir: str | Path | None = None,
        initial_files: dict[str, str | bytes] | None = None,
        initial_env: dict[str, str] | None = None,
        initial_db: dict[str, Any] | None = None,
        db_path: str | Path | None = None,
        http_routes: list[dict[str, Any]] | dict[tuple[str, str], Any] | None = None,
        http_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        dns_records: dict[str, dict[str, Any]] | None = None,
        tls_faults: dict[str, str] | None = None,
        tcp_proxy: LoopbackTcpProxy | None = None,
        tcp_config: dict[str, Any] | None = None,
        sse_streams: dict[str, str] | None = None,
        ws_streams: dict[str, list[str]] | None = None,
        ws_handlers: dict[str, Callable[[str], str | list[str] | None]] | None = None,
        pipes: dict[str, str | bytes] | None = None,
        in_repo_programs: Iterable[str] | None = None,
        subagent_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        proc_fixtures: list[dict[str, Any]] | None = None,
        proc_timeout_s: float = 5.0,
        max_recursion_depth: int = 4,
        initial_epoch_ms: int = 1_700_000_000_000,
        clock_tick_ms: int = 0,
        rng_seed: str | int | bytes = "tinker-default-seed",
        mq_max_attempts: int = 3,
        mq_visibility_timeout_ms: int = 30_000,
        mq_duplicate_delivery: bool = False,
        signal_step_duration_ms: int = 0,
        auto_advance_step_on_poll: bool = False,
        dom_html: str | None = None,
        dom_tree: dict[str, Any] | None = None,
        initial_local_storage: dict[str, str] | None = None,
        full_stack_backend: Callable[[dict[str, Any], Any], dict[str, Any]] | None = None,
        fault_injector: FaultInjector | None = None,
        fault_rules: Iterable[dict[str, Any]] | None = None,
        raise_on_error: bool = False,
    ) -> None:
        self._owns_tmpdir = workspace_dir is None
        if workspace_dir is None:
            self._tmpdir: tempfile.TemporaryDirectory[str] | None = tempfile.TemporaryDirectory(
                prefix="tinker_router_v2_"
            )
            self.workspace_dir = Path(self._tmpdir.name).resolve()
        else:
            self._tmpdir = None
            self.workspace_dir = Path(workspace_dir).resolve()
            self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self.raise_on_error = bool(raise_on_error)
        self._env: dict[str, str] = {str(k): str(v) for k, v in (initial_env or {}).items()}
        self._binary_paths: set[str] = set()
        self._closed = False
        self._effects: list[dict[str, Any]] = []
        self._lock = threading.Lock()

        # FaultInjector (shared cleanly without double-counting)
        if fault_injector is not None:
            self.fault_injector: FaultInjector | None = fault_injector
            if fault_rules:
                for r in fault_rules:
                    self.fault_injector.add_rule(r)
        elif fault_rules:
            self.fault_injector = FaultInjector(fault_rules)
        else:
            self.fault_injector = None

        # Materialize initial files on workspace disk
        initial_binary: dict[str, bytes] = {}
        for rel, content in (initial_files or {}).items():
            norm = _norm_rel_path(str(rel))
            dest = _resolve_within_dir(self.workspace_dir, norm)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, (bytes, bytearray)):
                raw = bytes(content)
                dest.write_bytes(raw)
                self._binary_paths.add(norm)
                initial_binary[norm] = raw
            else:
                dest.write_text(str(content), encoding="utf-8")

        # 1 & 2. Filesystem hosts (sharing the single workspace_dir)
        self.posix_fs = PosixFsExtHost(root_dir=self.workspace_dir)
        self.binary_fs = BinaryFsHost(
            initial_files=initial_binary,
            root_dir=self.workspace_dir,
            fault_injector=self.fault_injector,
        )

        # 7. SQLite DB host
        self.db = SqliteDbHost(
            initial_db=initial_db,
            db_path=db_path,
            fault_injector=self.fault_injector,
        )

        # 9. Deterministic Clock & RNG host
        self.clock_rng = DeterministicClockRngHost(
            initial_epoch_ms=initial_epoch_ms,
            tick_ms=clock_tick_ms,
            rng_seed=rng_seed,
        )

        # 10. Signal & Deadline host
        self.signal_deadline = SignalDeadlineHost(
            initial_time_ms=initial_epoch_ms,
            step_duration_ms=signal_step_duration_ms,
            auto_advance_step_on_poll=auto_advance_step_on_poll,
        )

        # 11. Message Queue host
        self.mq = MessageQueueHost(
            max_attempts=mq_max_attempts,
            visibility_timeout_ms=mq_visibility_timeout_ms,
            duplicate_delivery=mq_duplicate_delivery,
            initial_time_ms=initial_epoch_ms,
        )

        # 6. Streaming IO host (sharing workspace_dir for kind="file")
        self.stream = StreamingIoHost(
            root_dir=self.workspace_dir,
            sse_streams=sse_streams,
            ws_streams=ws_streams,
            ws_handlers=ws_handlers,
            pipes=pipes,
        )

        # 4. Extended HTTP + DNS + TLS host
        self._stateful_route_hits: dict[int, int] = {}
        self._stateful_routes: list[dict[str, Any]] = []
        dict_routes: dict[tuple[str, str], Any] = {}
        if isinstance(http_routes, dict):
            dict_routes = dict(http_routes)
        elif isinstance(http_routes, list):
            self._stateful_routes = copy.deepcopy(http_routes)

        def _fallback_http_handler(req: dict[str, Any]) -> dict[str, Any]:
            matched = self._match_stateful_http_route(req)
            if matched is not None:
                return matched
            if http_handler is not None:
                return http_handler(req)
            return {"status": 404, "headers": {"content-type": "application/json"}, "body": '{"error":"not_found"}'}

        self.net_http = NetHttpExtHost(
            dns_records=dns_records,
            routes=dict_routes,
            http_handler=_fallback_http_handler,
            tls_faults=tls_faults,
        )

        # 5. Raw TCP socket proxy host
        self._owns_tcp_proxy = False
        if tcp_proxy is not None:
            self.tcp: LoopbackTcpProxy | None = tcp_proxy
        elif tcp_config is not None:
            cfg = dict(tcp_config)
            cfg.setdefault("fault_injector", self.fault_injector)
            self.tcp = LoopbackTcpProxy(**cfg)
            self.tcp.start()
            self._owns_tcp_proxy = True
        else:
            self.tcp = None

        # 8. Subprocess & recursive subagent host
        self.proc = ProcExecHost(
            workspace_dir=self.workspace_dir,
            in_repo_programs=in_repo_programs,
            subagent_runner=subagent_runner,
            parent_binary_fs=self.binary_fs,
            parent_db=self.db,
            base_env=self._env,
            timeout_s=proc_timeout_s,
            max_recursion_depth=max_recursion_depth,
            fixtures=proc_fixtures,
            fault_injector=self.fault_injector,
        )

        # 12. Full-Stack DOM + localStorage host (always available so dom.*/storage.* work seamlessly)
        self._full_stack_explicit = (
            dom_html is not None
            or dom_tree is not None
            or initial_local_storage is not None
            or full_stack_backend is not None
        )
        self.full_stack = FullStackSessionHost(
            html=dom_html,
            dom=dom_tree,
            initial_local_storage=initial_local_storage,
            backend_handler=full_stack_backend,
        )

    def __enter__(self) -> UnifiedHostV2Router:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.posix_fs.close()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass
        try:
            self.full_stack.close()
        except Exception:
            pass
        try:
            self.proc.close()
        except Exception:
            pass
        if self._owns_tcp_proxy and self.tcp is not None:
            try:
                self.tcp.stop()
            except Exception:
                pass
        if self._owns_tmpdir and self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            except Exception:
                pass
            self._tmpdir = None

    def _match_stateful_http_route(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = str(req.get("method") or "GET").upper()
        url = str(req.get("url") or "")
        sp = urlsplit(url)
        path_only = sp.path or "/"
        path_q = path_only + (f"?{sp.query}" if sp.query else "")

        for idx, route in enumerate(self._stateful_routes):
            rm = str(route.get("method") or "*").upper()
            if rm != "*" and rm != method:
                continue
            rurl = route.get("url")
            rpath = route.get("path")
            matched = False
            if rurl is not None and str(rurl) == url:
                matched = True
            elif rpath is not None and str(rpath) in (path_q, path_only):
                matched = True
            elif rurl is None and rpath is None:
                matched = True
            if not matched:
                continue

            hit = self._stateful_route_hits.get(idx, 0)
            self._stateful_route_hits[idx] = hit + 1
            responses = route.get("responses")
            if isinstance(responses, list) and responses:
                chosen = responses[min(hit, len(responses) - 1)]
            else:
                chosen = route.get("response", route)
            body = chosen.get("body", "")
            if not isinstance(body, str):
                body = json.dumps(body, sort_keys=True)
            return {
                "status": int(chosen.get("status", 200)),
                "headers": dict(chosen.get("headers") or {"content-type": "application/json"}),
                "body": body,
            }
        return None

    def _sync_binary_fs_from_disk(self) -> None:
        """Keep BinaryFsHost in-memory map synchronized with live workspace_dir files."""
        fresh: dict[str, bytes] = {}
        if self.workspace_dir.exists():
            for p in sorted(self.workspace_dir.rglob("*")):
                if p.is_file() and not p.is_symlink():
                    rel = p.relative_to(self.workspace_dir).as_posix()
                    fresh[_norm_rel_path(rel)] = p.read_bytes()
        self.binary_fs._files = fresh

    def _record_effect(
        self,
        operation: str,
        canonical_args: list[Any],
        result: Any,
        *,
        status: str = "fulfilled",
    ) -> None:
        entry: dict[str, Any] = {
            "operation": operation,
            "arguments": copy.deepcopy(canonical_args),
            "result": copy.deepcopy(result),
        }
        if status != "fulfilled":
            entry["status"] = status
        with self._lock:
            self._effects.append(entry)

    def recorded_effects(self) -> list[dict[str, Any]]:
        """Return chronological recorded effects in canonical causal-DAG format."""
        with self._lock:
            return copy.deepcopy(self._effects)

    def _handle_error(
        self,
        operation: str,
        canonical_args: list[Any],
        err_dict: dict[str, Any],
        exc: Exception | None = None,
    ) -> dict[str, Any]:
        payload = {"ok": False, **err_dict}
        self._record_effect(operation, canonical_args, payload, status="rejected")
        if self.raise_on_error:
            if exc is not None:
                raise exc
            raise FaultInjectedError(payload)
        return payload

    def dispatch(self, operation: str, args: Any = None) -> dict[str, Any]:
        """Dispatch any of the 12 v2 host effect families and return a structured dict."""
        p = _unpack_args_dict(operation, args)

        # ---- Family 1: Text & Binary FS ----
        if operation == "fs.readText":
            norm = _norm_rel_path(str(p["path"]))
            cargs = [{"path": norm}]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_fs(operation, norm)
                if fault is not None:
                    return self._handle_error(operation, cargs, fault)
            try:
                target = _resolve_within_dir(self.workspace_dir, norm)
                if not target.is_file():
                    raise FileNotFoundError(f"ENOENT: no such file: '{norm}'")
                content = target.read_text(encoding="utf-8")
                res = {"content": content, "path": norm}
                self._record_effect(operation, cargs, res)
                return res
            except FileNotFoundError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "FileNotFoundError", "code": "ENOENT", "message": str(exc)}, exc
                )
            except PermissionError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "PermissionError", "code": "EACCES", "message": str(exc)}, exc
                )

        if operation == "fs.writeText":
            norm = _norm_rel_path(str(p["path"]))
            content = str(p["content"] if "content" in p else p.get("text", ""))
            cargs = [{"path": norm, "content": content}]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_fs(operation, norm)
                if fault is not None:
                    return self._handle_error(operation, cargs, fault)
            try:
                target = _resolve_within_dir(self.workspace_dir, norm)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                self._binary_paths.discard(norm)
                self._sync_binary_fs_from_disk()
                res = {"ok": True, "path": norm, "byteLength": len(content.encode("utf-8"))}
                self._record_effect(operation, cargs, res)
                return res
            except PermissionError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "PermissionError", "code": "EACCES", "message": str(exc)}, exc
                )

        if operation == "fs.exists":
            norm = _norm_rel_path(str(p["path"]))
            cargs = [{"path": norm}]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_fs(operation, norm)
                if fault is not None:
                    return self._handle_error(operation, cargs, fault)
            target = _resolve_within_dir(self.workspace_dir, norm)
            res = {"exists": target.exists() or target.is_symlink(), "path": norm}
            self._record_effect(operation, cargs, res)
            return res

        if operation == "fs.unlink":
            norm = _norm_rel_path(str(p["path"]))
            cargs = [{"path": norm}]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_fs(operation, norm)
                if fault is not None:
                    return self._handle_error(operation, cargs, fault)
            try:
                target = _resolve_within_dir(self.workspace_dir, norm)
                if not target.exists() and not target.is_symlink():
                    raise FileNotFoundError(f"ENOENT: no such file: '{norm}'")
                target.unlink()
                self._binary_paths.discard(norm)
                self._sync_binary_fs_from_disk()
                res = {"ok": True, "path": norm}
                self._record_effect(operation, cargs, res)
                return res
            except FileNotFoundError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "FileNotFoundError", "code": "ENOENT", "message": str(exc)}, exc
                )
            except PermissionError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "PermissionError", "code": "EACCES", "message": str(exc)}, exc
                )

        if operation in ("fs.list", "fs.readdir"):
            norm = _norm_rel_path(str(p.get("path", ".")))
            rec_op = "fs.readdir" if operation == "fs.readdir" else "fs.list"
            cargs = [{"path": norm}]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_fs(operation, norm)
                if fault is not None:
                    return self._handle_error(rec_op, cargs, fault)
            try:
                target = _resolve_within_dir(self.workspace_dir, norm)
                if not target.is_dir():
                    raise FileNotFoundError(f"ENOENT: no such directory: '{norm}'")
                entries = sorted(os.listdir(str(target)))
                res = {"entries": entries, "path": norm}
                self._record_effect(rec_op, cargs, res)
                return res
            except FileNotFoundError as exc:
                return self._handle_error(
                    rec_op, cargs, {"error": "FileNotFoundError", "code": "ENOENT", "message": str(exc)}, exc
                )

        if operation == "fs.mkdir":
            norm = _norm_rel_path(str(p["path"]))
            cargs = [{"path": norm}]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_fs(operation, norm)
                if fault is not None:
                    return self._handle_error(operation, cargs, fault)
            try:
                target = _resolve_within_dir(self.workspace_dir, norm)
                target.mkdir(parents=bool(p.get("parents", True)), exist_ok=bool(p.get("existOk", True)))
                res = {"ok": True, "path": norm}
                self._record_effect(operation, cargs, res)
                return res
            except PermissionError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "PermissionError", "code": "EACCES", "message": str(exc)}, exc
                )

        if operation == "fs.readBytes":
            norm = _norm_rel_path(str(p["path"]))
            cargs = [{"path": norm}]
            self._sync_binary_fs_from_disk()
            try:
                res = self.binary_fs.read_bytes(norm)
                self._record_effect(operation, cargs, res)
                return res
            except FaultInjectedError as exc:
                return self._handle_error(operation, cargs, exc.to_dict(), exc)
            except FileNotFoundError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "FileNotFoundError", "code": "ENOENT", "message": str(exc)}, exc
                )
            except PermissionError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "PermissionError", "code": "EACCES", "message": str(exc)}, exc
                )

        if operation == "fs.writeBytes":
            norm = _norm_rel_path(str(p["path"]))
            raw_b64 = p.get("base64")
            if isinstance(raw_b64, bytes):
                b64_str = base64.b64encode(raw_b64).decode("ascii")
            else:
                b64_str = str(raw_b64 or "")
            cargs = [{"path": norm, "base64": b64_str}]
            try:
                res = self.binary_fs.write_bytes(norm, b64_str)
                self._binary_paths.add(norm)
                self._record_effect(operation, cargs, res)
                return res
            except FaultInjectedError as exc:
                return self._handle_error(operation, cargs, exc.to_dict(), exc)
            except PermissionError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "PermissionError", "code": "EACCES", "message": str(exc)}, exc
                )

        # ---- Family 2: POSIX Extended FS ----
        if operation in ("fs.stat", "fs.chmod", "fs.symlink", "fs.rename", "fs.lock", "fs.unlock"):
            norm_path = None
            if "path" in p:
                norm_path = _norm_rel_path(str(p["path"]))
            elif "src" in p:
                norm_path = _norm_rel_path(str(p["src"]))
            elif "linkPath" in p or "link_path" in p:
                norm_path = _norm_rel_path(str(p.get("linkPath", p.get("link_path"))))

            if operation == "fs.rename":
                cargs = [{"src": _norm_rel_path(str(p["src"])), "dst": _norm_rel_path(str(p["dst"]))}]
            elif operation == "fs.stat":
                cargs = [{"path": norm_path, "followSymlinks": bool(p.get("followSymlinks", p.get("follow_symlinks", True)))}]
            elif operation == "fs.chmod":
                cargs = [{"path": norm_path, "modeOctal": str(p.get("modeOctal", p.get("mode_octal")))}]
            elif operation == "fs.symlink":
                cargs = [{"target": str(p["target"]), "linkPath": norm_path}]
            elif operation == "fs.lock":
                cargs = [
                    {
                        "path": norm_path,
                        "mode": str(p.get("mode", "exclusive")),
                        "nonBlocking": bool(p.get("nonBlocking", p.get("non_blocking", True))),
                    }
                ]
            else:
                cargs = [{"handleId": str(p.get("handleId", p.get("handle_id", "")))}]

            if self.fault_injector is not None and norm_path is not None:
                fault = self.fault_injector.check_fs(operation, norm_path)
                if fault is not None:
                    return self._handle_error(operation, cargs, fault)
            try:
                res = self.posix_fs.call(operation, p)
                if operation == "fs.rename":
                    src_n = _norm_rel_path(str(p["src"]))
                    dst_n = _norm_rel_path(str(p["dst"]))
                    if src_n in self._binary_paths:
                        self._binary_paths.discard(src_n)
                        self._binary_paths.add(dst_n)
                    self._sync_binary_fs_from_disk()
                self._record_effect(operation, cargs, res)
                return res
            except FileNotFoundError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "FileNotFoundError", "code": "ENOENT", "message": str(exc)}, exc
                )
            except PermissionError as exc:
                return self._handle_error(
                    operation, cargs, {"error": "PermissionError", "code": "EACCES", "message": str(exc)}, exc
                )

        # ---- Family 3: Environment ----
        if operation == "env.get":
            key = str(p["key"])
            cargs = [{"key": key}]
            exists = key in self._env
            res = {"exists": exists, "value": self._env.get(key)}
            self._record_effect(operation, cargs, res)
            return res

        if operation == "env.has":
            key = str(p["key"])
            cargs = [{"key": key}]
            res = {"exists": key in self._env}
            self._record_effect(operation, cargs, res)
            return res

        if operation == "env.keys":
            cargs = []
            res = {"keys": sorted(self._env.keys())}
            self._record_effect(operation, cargs, res)
            return res

        # ---- Family 4: HTTP, DNS & TLS ----
        if operation == "http.request":
            method = str(p.get("method") or "GET").upper()
            url = str(p["url"])
            headers = dict(p.get("headers") or {})
            body = p.get("body")
            req_spec = {"method": method, "url": url, "headers": headers, "body": "" if body is None else body}
            cargs = [req_spec]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_http(req_spec)
                if fault is not None:
                    if fault.get("timeout"):
                        return self._handle_error(operation, cargs, fault)
                    self._record_effect(operation, cargs, fault)
                    return fault

            # Route to FullStackSessionHost if explicitly registered there, else NetHttpExtHost
            parsed_url = urlsplit(url)
            fs_has_route = (
                (method, parsed_url.path or url) in self.full_stack._routes
                or ("*", parsed_url.path or url) in self.full_stack._routes
                or (
                    self.full_stack._backend_handler is not None
                    and not self._stateful_routes
                    and (method, url) not in self.net_http._routes
                )
            )
            if fs_has_route:
                res = self.full_stack.http_request(method, url, headers=headers, body=body)
            else:
                body_s = body if isinstance(body, str) or body is None else json.dumps(body, sort_keys=True)
                ext_res = self.net_http.request_ext(
                    method,
                    url,
                    headers=headers,
                    body=body_s,
                    follow_redirects=False,
                    verify_tls=bool(p.get("verifyTls", True)),
                )
                res = {
                    "status": ext_res["status"],
                    "headers": ext_res["headers"],
                    "body": ext_res["body"],
                }
                if "tlsError" in ext_res:
                    res["tlsError"] = ext_res["tlsError"]
            self._record_effect(operation, cargs, res)
            return res

        if operation == "http.requestExt":
            method = str(p.get("method") or "GET").upper()
            url = str(p["url"])
            cargs = [copy.deepcopy(p)]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_http(
                    {"method": method, "url": url, "headers": p.get("headers") or {}, "body": p.get("body") or ""}
                )
                if fault is not None:
                    if fault.get("timeout"):
                        return self._handle_error(operation, cargs, fault)
                    res = {
                        "status": fault["status"],
                        "finalUrl": url,
                        "redirectChain": [],
                        "headers": fault["headers"],
                        "body": fault["body"],
                        "setCookies": [],
                        "faultInjected": True,
                    }
                    self._record_effect(operation, cargs, res)
                    return res
            res = self.net_http.call("http.requestExt", p)
            self._record_effect(operation, cargs, res)
            return res

        if operation == "net.resolve":
            cargs = [{"host": str(p["host"]), "recordType": str(p.get("recordType", p.get("record_type", "A"))).upper()}]
            res = self.net_http.call("net.resolve", p)
            self._record_effect(operation, cargs, res)
            return res

        # ---- Family 5: Raw TCP Sockets ----
        if operation in ("net.connect", "net.write", "net.read", "net.close"):
            if self.tcp is None:
                return self._handle_error(
                    operation,
                    [copy.deepcopy(p)],
                    {"error": "RuntimeError", "code": "ENOTCONFIGURED", "message": "LoopbackTcpProxy is not configured"},
                )
            status, out = self.tcp.execute(operation, p)
            cargs = [copy.deepcopy(p)]
            if operation == "net.connect" and status == "fulfilled":
                cargs = [{"host": out["host"], "port": out["port"]}]
            if status != "fulfilled":
                return self._handle_error(operation, cargs, out)
            self._record_effect(operation, cargs, out)
            return out

        # ---- Family 6: Streaming / SSE / WS ----
        if operation in ("stream.open", "stream.readChunk", "stream.writeChunk", "stream.close"):
            cargs = [copy.deepcopy(p)]
            try:
                res = self.stream.call(operation, p)
                self._record_effect(operation, cargs, res)
                return res
            except Exception as exc:
                return self._handle_error(
                    operation, cargs, {"error": type(exc).__name__, "message": str(exc)}, exc
                )

        # ---- Family 7: Stateful SQLite DB ----
        if operation == "db.query":
            sql = str(p.get("sql") or "")
            params = p.get("params")
            cargs = [{"sql": sql, **({"params": copy.deepcopy(params)} if params is not None else {})}]
            if self.fault_injector is not None:
                fault = self.fault_injector.check_db("db.query", sql)
                if fault is not None:
                    return self._handle_error(operation, cargs, fault)
            try:
                res = self.db.query(sql, params)
                self._record_effect(operation, cargs, res)
                return res
            except DbHostError as exc:
                return self._handle_error(operation, cargs, exc.to_dict(), exc)

        if operation == "db.exec":
            sql = str(p.get("sql") or "")
            params = p.get("params")
            cargs = [{"sql": sql, **({"params": copy.deepcopy(params)} if params is not None else {})}]
            try:
                res = self.db.exec(sql, params)
                self._record_effect(operation, cargs, res)
                return res
            except DbConstraintError as exc:
                err_dict = exc.to_dict()
                if "injected" in exc.message.lower():
                    err_dict["faultInjected"] = True
                return self._handle_error(operation, cargs, err_dict, exc)
            except DbHostError as exc:
                return self._handle_error(operation, cargs, exc.to_dict(), exc)

        # ---- Family 8: Subprocesses & Recursive Subagents ----
        if operation == "proc.exec":
            cargs = [copy.deepcopy(p)]
            try:
                res = self.proc.exec(p)
                self._sync_binary_fs_from_disk()
                self._record_effect(operation, cargs, res)
                return res
            except Exception as exc:
                return self._handle_error(
                    operation, cargs, {"error": type(exc).__name__, "message": str(exc)}, exc
                )

        # ---- Family 9: Deterministic Time & RNG ----
        if operation == "time.now":
            res = self.clock_rng.time_now()
            self._record_effect(operation, [], res)
            return res

        if operation == "time.sleep":
            ms = int(p["ms"])
            cargs = [{"ms": ms}]
            res = self.clock_rng.time_sleep(ms)
            # Keep SignalDeadlineHost and MessageQueueHost virtual clocks synchronized!
            self.signal_deadline.advance_time(ms)
            self.mq.advance_time(ms)
            self._record_effect(operation, cargs, res)
            return res

        if operation == "rand.bytes":
            n = int(p["n"])
            enc = str(p.get("encoding", "hex"))
            cargs = [{"n": n, "encoding": enc}]
            res = self.clock_rng.rand_bytes(n, encoding=enc)
            self._record_effect(operation, cargs, res)
            return res

        # ---- Family 10: Signals & Deadlines ----
        if operation in ("proc.onSignal", "proc.pollSignal", "ctx.deadline", "ctx.check", "ctx.cancel"):
            cargs = [copy.deepcopy(p)]
            try:
                res = self.signal_deadline.call(operation, p)
                self._record_effect(operation, cargs, res)
                return res
            except Exception as exc:
                return self._handle_error(
                    operation, cargs, {"error": type(exc).__name__, "message": str(exc)}, exc
                )

        # ---- Family 11: Message Queues / Pub-Sub ----
        if operation in ("mq.publish", "mq.recv", "mq.ack", "mq.nack"):
            cargs = [copy.deepcopy(p)]
            try:
                res = self.mq.call(operation, p)
                self._record_effect(operation, cargs, res)
                return res
            except Exception as exc:
                return self._handle_error(
                    operation, cargs, {"error": type(exc).__name__, "message": str(exc)}, exc
                )

        # ---- Family 12: Full-Stack DOM + Storage ----
        if operation.startswith(("dom.", "storage.")):
            cargs = [copy.deepcopy(p)]
            try:
                res = self.full_stack.call(operation, p)
                self._record_effect(operation, cargs, res)
                return res
            except Exception as exc:
                return self._handle_error(
                    operation, cargs, {"error": type(exc).__name__, "message": str(exc)}, exc
                )

        raise ValueError(f"Unsupported UnifiedHostV2Router operation: {operation!r}")

    def execute(self, operation: str, args: Any = None) -> tuple[str, Any]:
        """Bridge-compatible execute returning ``('fulfilled', res)`` or ``('rejected', err)``."""
        prev_raise = self.raise_on_error
        self.raise_on_error = False
        try:
            res = self.dispatch(operation, args)
            if isinstance(res, dict) and res.get("ok") is False and "error" in res:
                return ("rejected", res)
            return ("fulfilled", res)
        except Exception as exc:
            return ("rejected", {"error": type(exc).__name__, "message": str(exc)})
        finally:
            self.raise_on_error = prev_raise

    def snapshot_world(self) -> dict[str, Any]:
        """Return a deterministic semantic snapshot across all 12 host families."""
        text_fs: dict[str, str] = {}
        binary_fs: dict[str, dict[str, Any]] = {}
        symlinks: dict[str, str] = {}
        modes: dict[str, str] = {}

        if self.workspace_dir.exists():
            for dirpath, dirnames, filenames in os.walk(str(self.workspace_dir), followlinks=False):
                dirnames.sort()
                filenames.sort()
                for name in list(dirnames) + list(filenames):
                    full = os.path.join(dirpath, name)
                    rel = os.path.relpath(full, str(self.workspace_dir)).replace(os.sep, "/")
                    if _is_runtime_noise_rel(rel):
                        continue
                    lst = os.lstat(full)
                    if stat.S_ISLNK(lst.st_mode):
                        symlinks[rel] = os.readlink(full)
                    elif stat.S_ISREG(lst.st_mode):
                        modes[rel] = f"{stat.S_IMODE(lst.st_mode):04o}"
                        raw = Path(full).read_bytes()
                        force_bin = rel in self._binary_paths
                        if not force_bin and b"\x00" not in raw:
                            try:
                                text_fs[rel] = raw.decode("utf-8")
                                continue
                            except UnicodeDecodeError:
                                pass
                        binary_fs[rel] = {
                            "base64": base64.b64encode(raw).decode("ascii"),
                            "byteLength": len(raw),
                            "sha256": _sha256_bytes(raw),
                        }

        posix_snap = self.posix_fs.snapshot()
        world: dict[str, Any] = {
            "fs": text_fs,
            "binaryFs": binary_fs,
            "posixFs": {
                "symlinks": symlinks,
                "modes": modes,
                "activeLocks": posix_snap["activeLocks"],
            },
            "env": dict(sorted(self._env.items())),
            "db": self.db.snapshot(),
            "mq": self.mq.snapshot(),
            "stream": self.stream.snapshot(),
            "signalDeadline": self.signal_deadline.snapshot(),
            "netHttp": self.net_http.snapshot(),
            "clock": {"epochMs": self.clock_rng.epoch_ms},
        }
        if self._full_stack_explicit or self.full_stack.events:
            world["fullStack"] = self.full_stack.snapshot()
        return world


# ===========================================================================
# 2. Loopback Fault-Aware Recording HTTP Proxy (for unmodified OS processes)
# ===========================================================================


class _FaultAwareHttpProxy:
    """Loopback HTTP/1.1 fixture server with FaultInjector integration and call recording."""

    def __init__(
        self,
        routes: list[dict[str, Any]] | dict[tuple[str, str], Any],
        *,
        canonical_origin: str = "http://api.local",
        fault_injector: FaultInjector | None = None,
    ) -> None:
        self._canonical_origin = canonical_origin.rstrip("/")
        self._fault_injector = fault_injector
        self._lock = threading.Lock()
        self._route_hits: dict[int, int] = {}
        self.recorded_calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

        self._list_routes: list[dict[str, Any]] = []
        self._dict_routes: dict[tuple[str, str], Any] = {}
        if isinstance(routes, dict):
            for (m, u), spec in routes.items():
                self._dict_routes[(str(m).upper(), str(u))] = copy.deepcopy(spec)
        else:
            self._list_routes = copy.deepcopy(list(routes))

        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _read_body(self) -> str:
                raw_len = self.headers.get("Content-Length")
                if not raw_len:
                    return ""
                n = int(raw_len.strip())
                return self.rfile.read(n).decode("utf-8", errors="replace") if n > 0 else ""

            def _handle_any(self) -> None:
                try:
                    method = self.command.upper()
                    raw_path = self.path or "/"
                    if not raw_path.startswith("/"):
                        sp = urlsplit(raw_path)
                        raw_path = (sp.path or "/") + (f"?{sp.query}" if sp.query else "")
                    body_text = self._read_body()
                    req_headers = {k.lower(): v.strip() for k, v in self.headers.items()}
                    ts = time.time()
                    status, resp_headers, resp_body, drop_conn = proxy._dispatch(
                        method=method,
                        raw_path=raw_path,
                        req_headers=req_headers,
                        body_text=body_text,
                        ts=ts,
                    )
                    if drop_conn:
                        self.close_connection = True
                        return
                    body_bytes = resp_body.encode("utf-8")
                    self.send_response(status)
                    has_ct = any(k.lower() == "content-type" for k in resp_headers)
                    for hk, hv in sorted(resp_headers.items()):
                        if hk.lower() in ("content-length", "connection", "transfer-encoding"):
                            continue
                        self.send_header(hk, str(hv))
                    if not has_ct:
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body_bytes)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if method != "HEAD" and body_bytes:
                        self.wfile.write(body_bytes)
                    self.wfile.flush()
                    self.close_connection = True
                except Exception as exc:
                    proxy.error = exc
                    try:
                        self.send_response(500)
                        self.send_header("Content-Length", "0")
                        self.send_header("Connection", "close")
                        self.end_headers()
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
        self.host, self.port = self._server.server_address
        self.base_url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        try:
            self._server.shutdown()
        except Exception:
            pass
        try:
            self._server.server_close()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> _FaultAwareHttpProxy:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _clean_req_headers(self, raw_headers: dict[str, str]) -> dict[str, str]:
        skip = {"host", "user-agent", "accept-encoding", "connection", "content-length"}
        return {k: v for k, v in sorted(raw_headers.items()) if k not in skip}

    def _dispatch(
        self,
        *,
        method: str,
        raw_path: str,
        req_headers: dict[str, str],
        body_text: str,
        ts: float,
    ) -> tuple[int, dict[str, str], str, bool]:
        canonical_url = f"{self._canonical_origin}{raw_path}"
        cleaned_headers = self._clean_req_headers(req_headers)
        req_arg = {
            "method": method,
            "url": canonical_url,
            "headers": cleaned_headers,
            "body": body_text,
        }

        with self._lock:
            if self._fault_injector is not None:
                fault = self._fault_injector.check_http(req_arg)
                if fault is not None:
                    if fault.get("timeout"):
                        self.recorded_calls.append(
                            {
                                "ts": ts,
                                "operation": "http.request",
                                "arguments": [req_arg],
                                "result": copy.deepcopy(fault),
                            }
                        )
                        return (0, {}, "", True)
                    status = int(fault.get("status", 503))
                    headers = dict(fault.get("headers") or {"content-type": "application/json"})
                    body = str(fault.get("body", ""))
                    self.recorded_calls.append(
                        {
                            "ts": ts,
                            "operation": "http.request",
                            "arguments": [req_arg],
                            "result": {"status": status, "headers": headers, "body": body, "faultInjected": True},
                        }
                    )
                    return (status, headers, body, False)

            sp = urlsplit(raw_path)
            path_only = sp.path or "/"
            chosen: dict[str, Any] | None = None

            # Try dict routes first
            for key in ((method, canonical_url), (method, raw_path), (method, path_only), ("*", canonical_url), ("*", path_only)):
                if key in self._dict_routes:
                    spec = self._dict_routes[key]
                    chosen = spec(req_arg) if callable(spec) else copy.deepcopy(spec)
                    break

            # Try list routes
            if chosen is None:
                for idx, route in enumerate(self._list_routes):
                    rm = str(route.get("method") or "*").upper()
                    if rm != "*" and rm != method:
                        continue
                    rurl = route.get("url")
                    rpath = route.get("path")
                    ok = False
                    if rurl is not None and str(rurl) in (canonical_url, raw_path):
                        ok = True
                    elif rpath is not None and str(rpath) in (raw_path, path_only):
                        ok = True
                    elif rurl is None and rpath is None:
                        ok = True
                    if not ok:
                        continue
                    hit = self._route_hits.get(idx, 0)
                    self._route_hits[idx] = hit + 1
                    responses = route.get("responses")
                    if isinstance(responses, list) and responses:
                        chosen = copy.deepcopy(responses[min(hit, len(responses) - 1)])
                    else:
                        chosen = copy.deepcopy(route.get("response", route))
                    break

            if chosen is None:
                chosen = {"status": 404, "headers": {"content-type": "application/json"}, "body": '{"error":"not_found"}'}

            status = int(chosen.get("status", 200))
            headers = {str(k): str(v) for k, v in (chosen.get("headers") or {"content-type": "application/json"}).items()}
            body_raw = chosen.get("body", "")
            body = body_raw if isinstance(body_raw, str) else json.dumps(body_raw, sort_keys=True)

            self.recorded_calls.append(
                {
                    "ts": ts,
                    "operation": "http.request",
                    "arguments": [req_arg],
                    "result": {"status": status, "headers": headers, "body": body},
                }
            )
            return (status, headers, body, False)


# ===========================================================================
# 3. Strace + Det-Shim Parsing & Native Tracer Helpers
# ===========================================================================


def _strip_strace_y_hints(log_text: str) -> str:
    """Strip `-y` path annotations on `= N<path>` and `AT_FDCWD<path>` for `_parse_strace_log`."""
    cleaned = _STRACE_RET_FD_HINT_RE.sub(r"\1", log_text)
    cleaned = _STRACE_AT_FDCWD_HINT_RE.sub("AT_FDCWD", cleaned)
    return cleaned


def _parse_strace_execve_events(
    strace_log_text: str,
    *,
    replacements: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Extract chronological child `execve(exe, argv, ...)` calls (including unfinished/resumed pairs)."""
    events: list[dict[str, Any]] = []
    pending: dict[tuple[int, str], tuple[float, str]] = {}
    seen_root = False
    for raw_line in strace_log_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        mp = _STRACE_EXECVE_PREFIX_RE.match(line)
        if not mp:
            continue
        pid_s = mp.group("bpid") or mp.group("pid")
        pid = int(pid_s) if pid_s else 0
        ts = float(mp.group("ts"))
        body = mp.group("body").strip()

        mu = _STRACE_EXECVE_UNFIN_RE.match(body)
        if mu:
            pending[(pid, mu.group("name"))] = (ts, mu.group("args"))
            continue

        mr = _STRACE_EXECVE_RES_RE.match(body)
        if mr:
            sc_name = mr.group("name")
            prev = pending.pop((pid, sc_name), None)
            if prev is None:
                continue
            ts, prefix_args = prev
            body = f"{sc_name}({prefix_args}{mr.group('rest')}"

        md = _STRACE_EXECVE_DONE_RE.match(body)
        if not md:
            continue
        if not seen_root:
            seen_root = True
            continue
        sc_name = md.group("name")
        args_raw = md.group("args")
        if sc_name == "execveat":
            # execveat(dirfd, pathname, argv, envp, flags)
            m_exe = re.match(r'^[^,]+,\s*"((?:[^"\\]|\\.)*)"\s*,\s*\[(.*?)\]', args_raw)
        else:
            m_exe = re.match(r'^"((?:[^"\\]|\\.)*)"\s*,\s*\[(.*?)\]', args_raw)
        if not m_exe:
            continue
        exe = _replace_nested_str(m_exe.group(1), replacements)
        argv_raw = m_exe.group(2)
        argv_items = [
            _replace_nested_str(tok, replacements)
            for tok in re.findall(r'"((?:[^"\\]|\\.)*)"', argv_raw)
        ]
        cmd_name = posixpath.basename(exe) if exe.startswith(("/usr/bin/", "/bin/", "/usr/local/bin/")) else exe
        argv_tail = argv_items[1:] if len(argv_items) > 1 else []
        events.append(
            {
                "ts": ts,
                "pid": pid,
                "exe": exe,
                "operation": "proc.exec",
                "arguments": [{"cmd": cmd_name, "argv": argv_tail}],
            }
        )
    return events


def _convert_det_shim_entries_to_timed_effects(
    entries: list[dict[str, Any]],
    *,
    clock_tick_ms: int = 0,
) -> list[tuple[float | None, dict[str, Any]]]:
    """Convert raw `tinker_det_shim.so` JSONL entries into `(host_ts, effect)` pairs.

    Filters out internal monotonic clock polling (`clock_gettime` with `clk != 0`)
    so Python/C/Go runtime timers do not pollute deterministic wall-clock traces.
    """
    timed: list[tuple[float | None, dict[str, Any]]] = []
    seen_wall_clock = False
    for entry in entries:
        fn = str(entry.get("fn") or "")
        raw_ts = entry.get("hostTs")
        host_ts: float | None = None
        if isinstance(raw_ts, (int, float)) and float(raw_ts) > 0.0:
            host_ts = float(raw_ts)
        if fn in ("gettimeofday", "time") or (fn == "clock_gettime" and int(entry.get("clk", 0)) == 0):
            # When tick_ms == 0, collapse duplicate consecutive startup wall-clock probes if needed,
            # while still recording wall-clock reads deterministically.
            if clock_tick_ms == 0 and seen_wall_clock and fn == "time":
                continue
            seen_wall_clock = True
            timed.append(
                (
                    host_ts,
                    {
                        "operation": "time.now",
                        "arguments": [],
                        "result": {"epochMs": int(entry.get("epochMs", 0))},
                    },
                )
            )
        elif fn == "getrandom":
            n = int(entry.get("len", 0))
            timed.append(
                (
                    host_ts,
                    {
                        "operation": "rand.bytes",
                        "arguments": [{"n": n, "encoding": "hex"}],
                        "result": {"hexPrefix": str(entry.get("hexPrefix") or "")},
                    },
                )
            )
    return timed


def _convert_det_shim_entries_to_effects(
    entries: list[dict[str, Any]],
    *,
    clock_tick_ms: int = 0,
) -> list[dict[str, Any]]:
    """Convert raw `tinker_det_shim.so` JSONL entries into canonical `time.now` & `rand.bytes` effects."""
    return [eff for _ts, eff in _convert_det_shim_entries_to_timed_effects(entries, clock_tick_ms=clock_tick_ms)]


def _load_enrich_traces_module() -> Any:
    global _ENRICH_MODULE_CACHE
    with _ENRICH_MODULE_LOCK:
        if _ENRICH_MODULE_CACHE is not None:
            return _ENRICH_MODULE_CACHE
        repo_root = Path(__file__).resolve().parents[2]
        script_path = repo_root / "tools" / "enrich-wave30-39-traces.py"
        if not script_path.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_tinker_enrich_wave30_39_traces", str(script_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ENRICH_MODULE_CACHE = mod
        return mod


def _capture_native_runtime_trace(
    *,
    files: Mapping[str, str | bytes],
    cmd: Sequence[str],
    language: str,
    env: Mapping[str, str],
    initial_db: dict[str, Any] | None,
    db_filename: str,
    compile_cmd: Sequence[str] | None,
    leak_strings: Sequence[str],
    timeout_s: float,
    stdin: str | None = None,
) -> tuple[str, int, str]:
    """Run our 29-language native runtime tracer in an isolated copy of the workspace."""
    mod = _load_enrich_traces_module()
    if mod is None:
        return "", 0, "enrich_module_not_found"

    lang = str(language or "").strip().lower()
    text_files: dict[str, str] = {}
    try:
        with tempfile.TemporaryDirectory(prefix=f"tinker_v2_trace_{lang}_") as td:
            wdir = Path(td)
            for rel, content in files.items():
                norm = _norm_rel_path(str(rel))
                dest = _resolve_within_dir(wdir, norm)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, (bytes, bytearray)):
                    dest.write_bytes(bytes(content))
                else:
                    s = str(content)
                    dest.write_text(s, encoding="utf-8")
                    text_files[norm] = s

            if initial_db is not None:
                db_rel = _norm_rel_path(str(initial_db.get("path") or db_filename))
                db_dest = _resolve_within_dir(wdir, db_rel)
                db_dest.parent.mkdir(parents=True, exist_ok=True)
                with SqliteDbHost(initial_db, db_path=db_dest):
                    pass

            trace_env = mod.build_base_env()
            for k, v in env.items():
                if k in ("LD_PRELOAD", "TINKER_DET_LOG"):
                    continue
                trace_env[str(k)] = str(v)

            cmd_list = [str(c) for c in cmd]
            if compile_cmd:
                inv_cmd = f"{shlex.join([str(c) for c in compile_cmd])} && {shlex.join(cmd_list)}"
            else:
                inv_cmd = shlex.join(cmd_list)

            raw_lines: list[str] = []
            if lang == "python":
                entry = ""
                args: list[str] = []
                if len(cmd_list) >= 2 and ("python" in posixpath.basename(cmd_list[0]).lower()):
                    idx = 1
                    while idx < len(cmd_list) and cmd_list[idx].startswith("-"):
                        if cmd_list[idx] in ("-c", "-m"):
                            break
                        idx += 1
                    if idx < len(cmd_list) and not cmd_list[idx].startswith("-"):
                        entry = cmd_list[idx]
                        args = cmd_list[idx + 1 :]
                elif cmd_list and cmd_list[0].endswith(".py"):
                    entry = cmd_list[0]
                    args = cmd_list[1:]
                if not entry:
                    entry = mod._detect_wave30_entry("python", text_files)
                if entry:
                    raw_lines = mod._trace_python_workspace(wdir, entry, args, trace_env, timeout_s)
            elif lang == "ruby":
                args = cmd_list[1:] if cmd_list and cmd_list[0] == "ruby" else cmd_list
                raw_lines = mod._trace_ruby_workspace(wdir, args, trace_env, timeout_s, stdin_text=stdin)
            elif lang == "php":
                args = cmd_list[1:] if cmd_list and cmd_list[0] == "php" else cmd_list
                raw_lines = mod._trace_php_workspace(wdir, args, trace_env, timeout_s, stdin_text=stdin)
            elif lang == "go":
                target = "."
                run_args: list[str] = []
                if len(cmd_list) >= 3 and cmd_list[0] == "go" and cmd_list[1] == "run":
                    target = "." if cmd_list[2].endswith(".go") else cmd_list[2]
                    run_args = cmd_list[3:]
                raw_lines = mod._trace_go_workspace(wdir, target, run_args, trace_env, timeout_s, stdin_text=stdin)
            elif lang == "rust":
                raw_lines = mod._trace_rust_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "java":
                raw_lines = mod._trace_java_workspace(wdir, text_files, trace_env, timeout_s)
            elif lang in ("c", "cpp"):
                raw_lines = mod._trace_c_cpp_workspace(wdir, lang, text_files, inv_cmd, trace_env, timeout_s)
            elif lang in ("javascript", "typescript", "js", "ts"):
                norm_lang = "typescript" if lang in ("typescript", "ts") else "javascript"
                raw_lines = mod._trace_js_ts_workspace(wdir, norm_lang, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "prolog":
                raw_lines = mod._trace_prolog_workspace(wdir, inv_cmd, trace_env, timeout_s)
            elif lang == "erlang":
                raw_lines = mod._trace_erlang_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "lua":
                raw_lines = mod._trace_lua_workspace(wdir, inv_cmd, trace_env, timeout_s)
            elif lang == "ocaml":
                raw_lines = mod._trace_ocaml_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "forth":
                raw_lines = mod._trace_forth_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "bash":
                raw_lines = mod._trace_bash_workspace(wdir, inv_cmd, trace_env, timeout_s)
            elif lang == "awk":
                raw_lines = mod._trace_awk_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "jq":
                raw_lines = mod._trace_jq_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "tcl":
                raw_lines = mod._trace_tcl_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "sqlite":
                raw_lines = mod._trace_sqlite_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "verilog":
                raw_lines = mod._trace_verilog_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "haskell":
                raw_lines = mod._trace_haskell_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "sed":
                raw_lines = mod._trace_sed_workspace(wdir, inv_cmd, trace_env, timeout_s)
            elif lang == "make":
                raw_lines = mod._trace_make_workspace(wdir, inv_cmd, trace_env, timeout_s)
            elif lang == "smt2":
                raw_lines = mod._trace_smt2_workspace(wdir, inv_cmd, trace_env, timeout_s)
            elif lang == "clingo":
                raw_lines = mod._trace_clingo_workspace(wdir, inv_cmd, trace_env, timeout_s)
            elif lang == "lean":
                raw_lines = mod._trace_lean_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            elif lang == "dafny":
                raw_lines = mod._trace_dafny_workspace(wdir, text_files, inv_cmd, trace_env, timeout_s)
            else:
                return "", 0, f"unsupported_language:{lang}"

            txt, cnt = mod.scrub_and_format_events(raw_lines, work_dir=wdir, leak_strings=leak_strings)
            return txt, cnt, ("" if txt else f"empty_native_trace:{lang}")
    except Exception as exc:
        return "", 0, f"native_trace_error:{type(exc).__name__}:{str(exc)[:120]}"


# ===========================================================================
# 4. CaptureV2Result & Zero-Modification OS Capture Engine
# ===========================================================================


@dataclass
class CaptureV2Result:
    """Structured capture output ready for Bridge v2, Single-Turn, and LargeRepo emission."""

    task_id: str
    pair_id: str | None
    variant: str
    language: str
    cmd: list[str]
    exit_code: int
    stdout: str
    stderr: str
    initial_world: dict[str, Any]
    final_world: dict[str, Any]
    recorded_effects: list[dict[str, Any]]
    causal_dag_edges: list[tuple[int, int]]
    causal_predecessors: list[list[int]]
    mechanistic_trace: str
    native_trace_events: int
    deterministic_2x: bool
    determinism_diffs: list[str] = field(default_factory=list)
    strace_used: bool = False
    det_shim_used: bool = False
    det_shim_entries: list[dict[str, Any]] = field(default_factory=list)
    posix_ext_events: list[dict[str, Any]] = field(default_factory=list)
    child_execs: list[dict[str, Any]] = field(default_factory=list)
    http_calls: list[dict[str, Any]] = field(default_factory=list)
    tcp_transcript: list[dict[str, Any]] = field(default_factory=list)
    fault_rules: list[dict[str, Any]] = field(default_factory=list)
    triggered_faults: list[dict[str, Any]] = field(default_factory=list)
    stdout_base64: str | None = None
    stderr_base64: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    observation_boundary: dict[str, Any] | None = None

    @property
    def expected_cli(self) -> dict[str, Any]:
        cli: dict[str, Any] = {
            "exitCode": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }
        if self.stdout_base64 is not None:
            cli["stdoutBase64"] = self.stdout_base64
        if self.stderr_base64 is not None:
            cli["stderrBase64"] = self.stderr_base64
        return cli

    def to_dict(self) -> dict[str, Any]:
        return {
            **({"observationBoundary": copy.deepcopy(self.observation_boundary)} if self.observation_boundary is not None else {}),
            "schema": "lm-exe-capture-v2",
            "task_id": self.task_id,
            "pair_id": self.pair_id,
            "variant": self.variant,
            "language": self.language,
            "cmd": list(self.cmd),
            "expected_cli": self.expected_cli,
            "initial_world": copy.deepcopy(self.initial_world),
            "final_world": copy.deepcopy(self.final_world),
            "recorded_effects": copy.deepcopy(self.recorded_effects),
            "causal_dag_edges": [list(edge) for edge in self.causal_dag_edges],
            "causal_predecessors": [list(ps) for ps in self.causal_predecessors],
            "mechanistic_trace": self.mechanistic_trace,
            "native_trace_events": self.native_trace_events,
            "deterministic_2x": self.deterministic_2x,
            "determinism_diffs": list(self.determinism_diffs),
            "strace_used": self.strace_used,
            "det_shim_used": self.det_shim_used,
            "fault_rules": copy.deepcopy(self.fault_rules),
            "triggered_faults": copy.deepcopy(self.triggered_faults),
            "metadata": copy.deepcopy(self.metadata),
        }

    def to_bridge_v2_row(self) -> dict[str, Any]:
        """Emit a canonical ``lm-exe-v2`` Bridge JSONL row."""
        return {
            **({"observationBoundary": copy.deepcopy(self.observation_boundary)} if self.observation_boundary is not None else {}),
            "schema": "lm-exe-v2",
            "kind": "bridge_v2",
            "id": self.task_id,
            "pair_id": self.pair_id,
            "variant": self.variant,
            "language": self.language,
            "task": {
                "id": self.task_id,
                "language": self.language,
                "cmd": list(self.cmd),
                "initialWorld": copy.deepcopy(self.initial_world),
                "faultRules": copy.deepcopy(self.fault_rules),
                "expectedCli": self.expected_cli,
                "expectedWorld": copy.deepcopy(self.final_world),
                "expectedEffects": copy.deepcopy(self.recorded_effects),
                "causalDagEdges": [list(e) for e in self.causal_dag_edges],
            },
            "verifier": {
                "kind": "capture_v2_causal",
                "language": self.language,
                "deterministic2x": self.deterministic_2x,
            },
            "mechanistic_trace": self.mechanistic_trace,
            "metadata": copy.deepcopy(self.metadata),
        }

    def to_single_turn_row(self) -> dict[str, Any]:
        """Emit a canonical ``lm-exe-v2`` Single-Turn JSONL row."""
        return {
            **({"observationBoundary": copy.deepcopy(self.observation_boundary)} if self.observation_boundary is not None else {}),
            "schema": "lm-exe-v2",
            "kind": "single_turn_v2",
            "id": self.task_id,
            "pair_id": self.pair_id,
            "variant": self.variant,
            "language": self.language,
            "cmd": list(self.cmd),
            "initial_world": copy.deepcopy(self.initial_world),
            "expected_cli": self.expected_cli,
            "expected_world": copy.deepcopy(self.final_world),
            "expected_effects": copy.deepcopy(self.recorded_effects),
            "causal_dag_edges": [list(e) for e in self.causal_dag_edges],
            "mechanistic_trace": self.mechanistic_trace,
            "fault_rules": copy.deepcopy(self.fault_rules),
            "deterministic_2x": self.deterministic_2x,
            "metadata": copy.deepcopy(self.metadata),
        }

    def to_large_repo_row(self, archive_path: str | Path | None = None) -> dict[str, Any]:
        """Emit a canonical ``LargeRepoExecLoopEnv`` JSONL row (optionally writing ``.tar.gz``)."""
        ws_files = copy.deepcopy(self.initial_world.get("fs") or {})
        archive_str: str | None = None
        if archive_path is not None:
            dest = Path(archive_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(str(dest), "w:gz") as tf:
                for rel, text in sorted(ws_files.items()):
                    raw = text.encode("utf-8")
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(raw)
                    info.mtime = 1_700_000_000
                    with tempfile.SpooledTemporaryFile() as sp:
                        sp.write(raw)
                        sp.seek(0)
                        tf.addfile(info, sp)
            archive_str = str(dest)
        return {
            "schema": "lm-exe-v2",
            "kind": "large_repo_v2",
            "id": self.task_id,
            "pair_id": self.pair_id,
            "variant": self.variant,
            "language": self.language,
            "test_cmd": list(self.cmd),
            "workspace_archive": archive_str,
            "workspace_files": None if archive_str else ws_files,
            "expected_cli": self.expected_cli,
            "expected_world": copy.deepcopy(self.final_world),
            "mechanistic_trace": self.mechanistic_trace,
            "deterministic_2x": self.deterministic_2x,
            "metadata": copy.deepcopy(self.metadata),
        }


def _snapshot_sqlite_file_nondestructive(db_path: Path) -> dict[str, Any]:
    """Snapshot a SQLite database without opening or checkpointing the original file or WAL/SHM/journal sidecars."""
    with tempfile.TemporaryDirectory(prefix="tinker_sqlite_snap_") as snap_td:
        snap_dir = Path(snap_td)
        dst = snap_dir / db_path.name
        shutil.copy2(db_path, dst)
        for suffix in _SQLITE_TRANSIENT_SUFFIXES:
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.is_file():
                try:
                    shutil.copy2(sidecar, Path(f"{dst}{suffix}"))
                except OSError:
                    pass
        with SqliteDbHost(db_path=dst, foreign_keys=False) as db_reader:
            return db_reader.snapshot()


def _run_subprocess_group_bytes(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdin_data: str | bytes | None = None,
    timeout_s: float = 15.0,
) -> tuple[int, bytes, bytes]:
    """Run a command in its own process group with binary pipes and full process-group kill on timeout."""
    stdin_bytes: bytes | None
    if stdin_data is None:
        stdin_bytes = None
    elif isinstance(stdin_data, bytes):
        stdin_bytes = stdin_data
    else:
        stdin_bytes = str(stdin_data).encode("utf-8")

    proc = subprocess.Popen(
        [str(c) for c in cmd],
        cwd=str(cwd),
        env=dict(env),
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out_b, err_b = proc.communicate(input=stdin_bytes, timeout=float(timeout_s))
        return int(proc.returncode if proc.returncode is not None else -1), out_b or b"", err_b or b""
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        raise


def _normalize_cli_stream_bytes(
    raw: bytes,
    replacements: Sequence[tuple[str, str]],
) -> tuple[str, bytes, str | None]:
    """Normalize temp paths on raw stream bytes without newline mangling or UnicodeDecodeError.

    Returns ``(display_str, normalized_bytes, optional_base64_if_binary)``.
    Valid UTF-8 preserves exact ``\\r\\n`` and bare ``\\r`` characters verbatim.
    """
    norm_b = raw
    for old, new in replacements:
        if old:
            norm_b = norm_b.replace(old.encode("utf-8"), new.encode("utf-8"))
    try:
        return norm_b.decode("utf-8"), norm_b, None
    except UnicodeDecodeError:
        return (
            norm_b.decode("utf-8", errors="replace"),
            norm_b,
            base64.b64encode(norm_b).decode("ascii"),
        )


def _snapshot_disk_world(
    workspace_dir: Path,
    *,
    binary_hint_paths: set[str],
    ignore_paths: set[str],
    db_hint_path: str | None = None,
) -> dict[str, Any]:
    """Snapshot a materialized workspace directory into text FS, binary FS, POSIX metadata, and SQLite DBs."""
    text_fs: dict[str, str] = {}
    binary_fs: dict[str, dict[str, Any]] = {}
    symlinks: dict[str, str] = {}
    modes: dict[str, str] = {}
    db_by_path: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for dirpath, dirnames, filenames in os.walk(str(workspace_dir), followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in list(dirnames) + list(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, str(workspace_dir)).replace(os.sep, "/")
            if rel in ignore_paths or _is_runtime_noise_rel(rel):
                continue
            lst = os.lstat(full)
            if stat.S_ISLNK(lst.st_mode):
                symlinks[rel] = os.readlink(full)
                continue
            if not stat.S_ISREG(lst.st_mode):
                continue
            p = Path(full)
            modes[rel] = f"{stat.S_IMODE(lst.st_mode):04o}"
            # Check SQLite magic header first (skip unreadable chmod-000 chaos files cleanly)
            try:
                raw = p.read_bytes()
            except PermissionError:
                continue
            if raw.startswith(_SQLITE_MAGIC):
                db_by_path[rel] = _snapshot_sqlite_file_nondestructive(p)
                continue
            if rel not in binary_hint_paths and b"\x00" not in raw:
                try:
                    text_fs[rel] = raw.decode("utf-8")
                    continue
                except UnicodeDecodeError:
                    pass
            binary_fs[rel] = {
                "base64": base64.b64encode(raw).decode("ascii"),
                "byteLength": len(raw),
                "sha256": _sha256_bytes(raw),
            }

    primary_db: dict[str, list[dict[str, Any]]] = {}
    if db_hint_path and db_hint_path in db_by_path:
        primary_db = db_by_path[db_hint_path]
    elif len(db_by_path) == 1:
        primary_db = next(iter(db_by_path.values()))
    elif db_by_path:
        primary_db = db_by_path[sorted(db_by_path.keys())[0]]

    snap: dict[str, Any] = {
        "fs": text_fs,
        "binaryFs": binary_fs,
        "posixFs": {
            "symlinks": symlinks,
            "modes": modes,
        },
        "db": primary_db,
    }
    if len(db_by_path) > 1:
        snap["dbByPath"] = db_by_path
    return snap


def _apply_os_level_faults(
    workspace_dir: Path,
    meta_dir: Path,
    fault_rules: list[dict[str, Any]],
    *,
    db_file_path: Path | None,
    run_env: dict[str, str],
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Apply OS-level faults (ENOENT, EACCES, DB constraint trigger, proc wrapper) to a sandbox.

    Returns ``(chmod_restore_paths, applied_static_triggers)``.
    """
    chmod_restore: list[Path] = []
    static_triggers: list[dict[str, Any]] = []
    shim_bin_dir: Path | None = None

    for idx, rule in enumerate(fault_rules):
        kind = rule.get("kind")
        if kind == "fs_enoent" and isinstance(rule.get("path"), str):
            norm = _norm_rel_path(rule["path"])
            target = _resolve_within_dir(workspace_dir, norm)
            if target.exists() or target.is_symlink():
                target.unlink()
            static_triggers.append({"ruleIndex": idx, "kind": kind, "context": {"path": norm}})

        elif kind == "fs_eacces" and isinstance(rule.get("path"), str):
            norm = _norm_rel_path(rule["path"])
            target = _resolve_within_dir(workspace_dir, norm)
            if target.exists():
                os.chmod(str(target), 0o000)
                chmod_restore.append(target)
                static_triggers.append({"ruleIndex": idx, "kind": kind, "context": {"path": norm}})

        elif kind == "db_constraint_error" and db_file_path is not None and db_file_path.is_file():
            table = str(rule.get("table") or "").strip()
            msg = str(rule.get("message") or "CONSTRAINT failed (injected)").replace("'", "''")
            if table and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table):
                conn = sqlite3.connect(str(db_file_path))
                try:
                    trig = f"_tinker_fault_trig_{idx}"
                    conn.execute(
                        f'CREATE TRIGGER IF NOT EXISTS "{trig}" BEFORE INSERT ON "{table}" '
                        f"BEGIN SELECT RAISE(ABORT, '{msg}'); END;"
                    )
                    conn.commit()
                finally:
                    conn.close()
                static_triggers.append({"ruleIndex": idx, "kind": kind, "context": {"table": table}})

        elif kind == "proc_nonzero_exit" and isinstance(rule.get("cmd"), str):
            cmd_name = posixpath.basename(str(rule["cmd"]))
            if shim_bin_dir is None:
                shim_bin_dir = meta_dir / "fault_bin"
                shim_bin_dir.mkdir(parents=True, exist_ok=True)
                run_env["PATH"] = f"{shim_bin_dir}{os.pathsep}{run_env.get('PATH', '')}"
            rc = int(rule.get("exit_code", 1))
            out_s = str(rule.get("stdout", ""))
            err_s = str(rule.get("stderr", f"injected failure for {cmd_name}\n"))
            wrapper = shim_bin_dir / cmd_name
            wrapper.write_text(
                "#!/bin/sh\n"
                + (f"printf %s {shlex.quote(out_s)}\n" if out_s else "")
                + (f"printf %s {shlex.quote(err_s)} >&2\n" if err_s else "")
                + f"exit {rc}\n",
                encoding="utf-8",
            )
            os.chmod(str(wrapper), 0o755)
            static_triggers.append({"ruleIndex": idx, "kind": kind, "context": {"cmd": cmd_name, "exitCode": rc}})

    return chmod_restore, static_triggers


def _execute_single_capture_run(
    *,
    files: Mapping[str, str | bytes],
    cmd: Sequence[str],
    initial_db: dict[str, Any] | None,
    db_filename: str,
    http_routes: list[dict[str, Any]] | dict[tuple[str, str], Any] | None,
    http_canonical_origin: str,
    http_base_url_env: str,
    tcp_fixtures: dict[str, Any] | None,
    tcp_port_env: str,
    tcp_host_env: str,
    env: Mapping[str, str] | None,
    stdin: str | None,
    fake_epoch_ms: int,
    clock_tick_ms: int,
    rng_seed: str,
    fault_rules: list[dict[str, Any]],
    timeout_s: float,
    use_strace: bool,
    det_shim_so: Path | None,
    compile_cmd: Sequence[str] | None,
) -> dict[str, Any]:
    """Execute one clean, isolated, OS-instrumented capture run and clean up unconditionally."""
    with tempfile.TemporaryDirectory(prefix="tinker_cap_v2_") as td:
        root = Path(td).resolve()
        ws = root / "ws"
        meta = root / "meta"
        tmp_sub = root / "tmp"
        ws.mkdir(parents=True, exist_ok=True)
        meta.mkdir(parents=True, exist_ok=True)
        tmp_sub.mkdir(parents=True, exist_ok=True)

        binary_hint_paths: set[str] = set()
        for rel, content in files.items():
            norm = _norm_rel_path(str(rel))
            dest = _resolve_within_dir(ws, norm)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, (bytes, bytearray)):
                dest.write_bytes(bytes(content))
                binary_hint_paths.add(norm)
            else:
                dest.write_text(str(content), encoding="utf-8")

        db_rel_path: str | None = None
        db_file_path: Path | None = None
        if initial_db is not None:
            db_rel_path = _norm_rel_path(str(initial_db.get("path") or db_filename))
            db_file_path = _resolve_within_dir(ws, db_rel_path)
            db_file_path.parent.mkdir(parents=True, exist_ok=True)
            with SqliteDbHost(initial_db, db_path=db_file_path):
                pass

        # Optional compile step BEFORE starting strace/det_shim capture
        compiled_artifacts: set[str] = set()
        if compile_cmd:
            pre_files = {
                p.relative_to(ws).as_posix()
                for p in ws.rglob("*")
                if p.is_file() or p.is_symlink()
            }
            comp_env = dict(os.environ)
            comp_env.update({"LC_ALL": "C", "LANG": "C", "TZ": "UTC"})
            comp_rc, comp_out_b, comp_err_b = _run_subprocess_group_bytes(
                [str(c) for c in compile_cmd],
                cwd=ws,
                env=comp_env,
                timeout_s=max(15.0, timeout_s),
            )
            if comp_rc != 0:
                comp_msg = (comp_err_b or comp_out_b).decode("utf-8", errors="replace")
                raise RuntimeError(f"compile_cmd failed (rc={comp_rc}): {comp_msg}")
            post_files = {
                p.relative_to(ws).as_posix()
                for p in ws.rglob("*")
                if p.is_file() or p.is_symlink()
            }
            compiled_artifacts = post_files - pre_files

        # Build clean deterministic base environment
        base_path = os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin"
        run_env: dict[str, str] = {
            "PATH": base_path,
            "LC_ALL": "C",
            "LANG": "C",
            "TZ": "UTC",
            "OMP_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(ws),
            "TMPDIR": str(tmp_sub),
        }
        if db_rel_path is not None:
            run_env["DB_PATH"] = db_rel_path
        for ek, ev in (env or {}).items():
            run_env[str(ek)] = str(ev)

        # Apply OS-level faults + initialize dynamic FaultInjector for HTTP/TCP
        injector = FaultInjector(fault_rules) if fault_rules else None
        chmod_restore, static_triggers = _apply_os_level_faults(
            ws, meta, fault_rules, db_file_path=db_file_path, run_env=run_env
        )

        # Snapshot initial world AFTER applying static faults (so initial_world reflects the exact world executed)
        initial_world = _snapshot_disk_world(
            ws,
            binary_hint_paths=binary_hint_paths,
            ignore_paths=compiled_artifacts,
            db_hint_path=db_rel_path,
        )
        initial_world["env"] = dict(sorted((env or {}).items()))

        http_proxy: _FaultAwareHttpProxy | None = None
        tcp_proxy: LoopbackTcpProxy | None = None
        try:
            if http_routes is not None:
                http_proxy = _FaultAwareHttpProxy(
                    http_routes,
                    canonical_origin=http_canonical_origin,
                    fault_injector=injector,
                )
                for ek, ev in list(run_env.items()):
                    if http_canonical_origin in ev:
                        run_env[ek] = ev.replace(http_canonical_origin, http_proxy.base_url)
                if http_base_url_env not in (env or {}):
                    run_env[http_base_url_env] = http_proxy.base_url

            if tcp_fixtures is not None:
                tcp_cfg = dict(tcp_fixtures)
                tcp_cfg.setdefault("fault_injector", injector)
                tcp_proxy = LoopbackTcpProxy(**tcp_cfg)
                tcp_host, tcp_port = tcp_proxy.start()
                run_env[tcp_host_env] = tcp_host
                run_env[tcp_port_env] = str(tcp_port)

            strace_bin = shutil.which("strace") if (use_strace and os.environ.get("TINKER_DISABLE_STRACE") != "1") else None
            strace_log = meta / "strace.log"
            det_log = meta / "det_shim.jsonl"

            target_cmd = [str(c) for c in cmd]
            child_extra_env: dict[str, str] = {}
            det_shim_used = False
            if det_shim_so is not None:
                det_shim_used = True
                shim_vars = det_shim_env(
                    det_shim_so,
                    epoch_ms=fake_epoch_ms,
                    rng_seed=rng_seed,
                    log_path=det_log,
                    tick_ms=clock_tick_ms,
                    base_env={},
                )
                child_extra_env.update(shim_vars)

            strace_used = False
            if strace_bin is not None:
                strace_used = True
                exec_cmd: list[str] = [
                    strace_bin,
                    "-f",
                    "-qq",
                    "-ttt",
                    "-y",
                    "-s",
                    "4096",
                    "-e",
                    "trace=file,desc,process,flock",
                    "-o",
                    str(strace_log),
                ]
                # Pass LD_PRELOAD & det shim vars ONLY to the traced child (never to strace itself!)
                for k, v in sorted(child_extra_env.items()):
                    exec_cmd.extend(["-E", f"{k}={v}"])
                exec_cmd.append("--")
                exec_cmd.extend(target_cmd)
                proc_env = dict(run_env)
            else:
                exec_cmd = list(target_cmd)
                proc_env = {**run_env, **child_extra_env}

            proc_rc, proc_stdout_b, proc_stderr_b = _run_subprocess_group_bytes(
                exec_cmd,
                cwd=ws,
                env=proc_env,
                stdin_data=stdin,
                timeout_s=float(timeout_s),
            )

            # Build path/origin normalizations for 2x determinism across temp directories
            replacements: list[tuple[str, str]] = [
                (str(meta) + "/fault_bin/", ""),
                (str(root) + "/meta/fault_bin/", ""),
                (str(tmp_sub) + "/", "/tmp/"),
                (str(root) + "/tmp/", "/tmp/"),
                (str(ws) + "/", ""),
                (str(ws), "."),
                (str(root) + "/ws/", ""),
                (str(root) + "/ws", "."),
            ]
            if http_proxy is not None:
                replacements.append((http_proxy.base_url, http_canonical_origin))
            if tcp_proxy is not None:
                replacements.append((f"{tcp_proxy.host}:{tcp_proxy.port}", "127.0.0.1:<tcp_port>"))

            stdout_norm, stdout_bytes_norm, stdout_b64 = _normalize_cli_stream_bytes(proc_stdout_b, replacements)
            stderr_norm, stderr_bytes_norm, stderr_b64 = _normalize_cli_stream_bytes(proc_stderr_b, replacements)

            # Snapshot final world BEFORE restoring chmod (or restore chmod after reading?)
            final_world = _snapshot_disk_world(
                ws,
                binary_hint_paths=binary_hint_paths,
                ignore_paths=compiled_artifacts,
                db_hint_path=db_rel_path,
            )
            final_world["env"] = dict(sorted((env or {}).items()))

            # Parse strace logs (basic FS + POSIX ext + child execve)
            raw_strace_text = strace_log.read_text(encoding="utf-8", errors="replace") if strace_log.is_file() else ""
            timed_events: list[tuple[float, int, dict[str, Any]]] = []
            seq_counter = 0

            posix_ext_events: list[dict[str, Any]] = []
            rename_ts_paths: set[tuple[str, str]] = set()
            if raw_strace_text:
                raw_posix = parse_strace_posix_ext_events(raw_strace_text, ws)
                for ev in raw_posix:
                    op = ev["operation"]
                    ev_args = _replace_nested_str(copy.deepcopy(ev["args"]), replacements)
                    # Filter runtime noise & compiled artifact stats
                    p_check = ev_args.get("path") or ev_args.get("dst") or ev_args.get("linkPath") or ""
                    if isinstance(p_check, str) and (
                        p_check in compiled_artifacts or _is_runtime_noise_rel(p_check)
                    ):
                        continue
                    posix_ext_events.append(
                        {
                            "operation": op,
                            "syscall": ev["syscall"],
                            "args": ev_args,
                        }
                    )
                    if op == "fs.rename":
                        rename_ts_paths.add((str(ev_args.get("src") or ""), str(ev_args.get("dst") or "")))
                        cargs = [{"src": ev_args["src"], "dst": ev_args["dst"]}]
                    elif op == "fs.stat":
                        cargs = [{"path": ev_args["path"], "followSymlinks": bool(ev_args.get("followSymlinks", True))}]
                    elif op == "fs.chmod":
                        cargs = [{"path": ev_args["path"], "modeOctal": ev_args["modeOctal"]}]
                    elif op == "fs.symlink":
                        cargs = [{"target": ev_args["target"], "linkPath": ev_args["linkPath"]}]
                    elif op == "fs.lock":
                        cargs = [
                            {
                                "path": ev_args["path"],
                                "mode": ev_args.get("mode", "exclusive"),
                                "nonBlocking": bool(ev_args.get("nonBlocking", True)),
                            }
                        ]
                    else:
                        cargs = [ev_args]
                    effect = {"operation": op, "arguments": cargs}
                    if op == "fs.stat" and ev_args.get("exists") is False:
                        effect["result"] = {
                            "exists": False, "isFile": False, "isDir": False, "isSymlink": False,
                            "size": 0, "modeOctal": None, "mtimeMs": None,
                        }
                    seq_counter += 1
                    timed_events.append(
                        (
                            float(ev["timestamp"]) if ev["timestamp"] is not None else float(seq_counter),
                            seq_counter,
                            effect,
                        )
                    )

                # Feed -y-stripped copy into execution._parse_strace_log for FS reads/writes/unlinks/readdirs
                cleaned_log = meta / "strace_clean.log"
                cleaned_log.write_text(_strip_strace_y_hints(raw_strace_text), encoding="utf-8")
                ignore_set = set(compiled_artifacts)
                fs_events, _ = _parse_strace_log(
                    cleaned_log,
                    sandbox_dir=ws,
                    ignore_rel_paths=ignore_set,
                    allow_root_readdir=False,
                    capture_failed_stats=True,
                )
                rename_srcs = {src for src, _ in rename_ts_paths}
                rename_dsts = {dst for _, dst in rename_ts_paths}
                file_bytes = {rel: content.encode("utf-8") for rel, content in initial_world["fs"].items()}
                file_bytes.update({
                    rel: base64.b64decode(entry["base64"])
                    for rel, entry in initial_world["binaryFs"].items()
                })
                unknown_writes: set[str] = set()
                binary_paths = set(initial_world["binaryFs"]) | set(final_world["binaryFs"]) | binary_hint_paths

                # A path may hold binary data temporarily and end as text or be deleted.
                for _, kind, rel, meta_info in fs_events:
                    if kind == "write" and meta_info and "data" in meta_info:
                        raw = meta_info["data"]
                        try:
                            raw.decode("utf-8")
                        except UnicodeDecodeError:
                            binary_paths.add(rel)
                        if b"\x00" in raw:
                            binary_paths.add(rel)

                for ts, kind, rel, meta_info in sorted(fs_events, key=lambda event: event[0]):
                    if _is_runtime_noise_rel(rel) or rel in compiled_artifacts or rel == db_rel_path:
                        continue
                    meta_info = meta_info or {}
                    errno = meta_info.get("errno")
                    args_spec = {"path": rel}
                    is_bin = rel in binary_paths
                    if kind == "read":
                        op_name = "fs.readBytes" if is_bin else "fs.readText"
                    elif kind == "write":
                        if "renamed_from" in meta_info:
                            source = meta_info["renamed_from"]
                            if source in file_bytes:
                                file_bytes[rel] = file_bytes[source]
                                unknown_writes.discard(rel)
                            else:
                                file_bytes.pop(rel, None)
                                unknown_writes.add(rel)
                            if rel in rename_dsts:
                                continue
                        elif "data" in meta_info:
                            raw = meta_info["data"]
                            if meta_info.get("append") and not meta_info.get("trunc"):
                                if rel in unknown_writes:
                                    continue
                                raw = file_bytes.get(rel, b"") + raw
                            file_bytes[rel] = raw
                            unknown_writes.discard(rel)
                        else:
                            # A final snapshot cannot recover an unobserved intermediate write.
                            file_bytes.pop(rel, None)
                            unknown_writes.add(rel)
                            continue
                        if rel not in file_bytes:
                            continue
                        raw = file_bytes[rel]
                        if is_bin:
                            op_name = "fs.writeBytes"
                            args_spec["base64"] = base64.b64encode(raw).decode("ascii")
                        else:
                            op_name = "fs.writeText"
                            args_spec["content"] = _replace_nested_str(raw.decode("utf-8"), replacements)
                    elif kind == "unlink":
                        op_name = "fs.unlink"
                        if not errno:
                            file_bytes.pop(rel, None)
                            unknown_writes.discard(rel)
                            renamed_to = meta_info.get("renamed_to")
                            if isinstance(renamed_to, str) and (rel, renamed_to) in rename_ts_paths:
                                continue
                    elif kind == "readdir":
                        op_name = "fs.readdir"
                    elif kind == "stat" and errno != "ENOENT":
                        op_name = "fs.stat"
                    elif kind == "open":
                        op_name = "fs.open"
                        args_spec["flags"] = meta_info["flags"]
                    else:
                        continue
                    eff = {"operation": op_name, "arguments": [args_spec]}
                    if errno:
                        eff.update(status="rejected", result={"code": errno})
                    seq_counter += 1
                    timed_events.append((float(ts), seq_counter, eff))

                # Parse child execve events with normalized argv
                child_execs = _parse_strace_execve_events(raw_strace_text, replacements=replacements)
                for cex in child_execs:
                    seq_counter += 1
                    timed_events.append(
                        (
                            float(cex["ts"]),
                            seq_counter,
                            {"operation": "proc.exec", "arguments": copy.deepcopy(cex["arguments"])},
                        )
                    )
            else:
                child_execs = []

            # Add recorded HTTP proxy calls chronologically
            http_calls: list[dict[str, Any]] = []
            if http_proxy is not None:
                for hcall in http_proxy.recorded_calls:
                    clean_call = {
                        "operation": hcall["operation"],
                        "arguments": copy.deepcopy(hcall["arguments"]),
                        "result": copy.deepcopy(hcall["result"]),
                    }
                    http_calls.append(clean_call)
                    seq_counter += 1
                    timed_events.append((float(hcall["ts"]), seq_counter, clean_call))

            # Parse deterministic clock/RNG shim entries and interleave chronologically by hostTs
            det_entries = parse_det_shim_log(det_log) if det_log.is_file() else []
            det_timed_effects = _convert_det_shim_entries_to_timed_effects(det_entries, clock_tick_ms=clock_tick_ms)
            for host_ts, det_eff in det_timed_effects:
                seq_counter += 1
                timed_events.append((host_ts if host_ts is not None else float("inf"), seq_counter, det_eff))

            timed_events.sort(key=lambda item: (item[0], item[1]))
            recorded_effects = [item[2] for item in timed_events]

            # Capture TCP transcript (serializable)
            tcp_transcript: list[dict[str, Any]] = []
            if tcp_proxy is not None:
                for entry in tcp_proxy.transcript:
                    tcp_transcript.append(
                        {
                            "step": entry.get("step"),
                            "event": entry.get("event"),
                            "receivedBase64": (
                                base64.b64encode(entry["received"]).decode("ascii")
                                if isinstance(entry.get("received"), bytes)
                                else None
                            ),
                            "sentBase64": (
                                base64.b64encode(entry["sent"]).decode("ascii")
                                if isinstance(entry.get("sent"), bytes)
                                else None
                            ),
                        }
                    )

            triggered = list(static_triggers)
            if injector is not None:
                triggered.extend(copy.deepcopy(injector.triggered_faults))

            return {
                "exit_code": int(proc_rc),
                "stdout": stdout_norm,
                "stderr": stderr_norm,
                "stdout_bytes": stdout_bytes_norm,
                "stderr_bytes": stderr_bytes_norm,
                "stdout_base64": stdout_b64,
                "stderr_base64": stderr_b64,
                "initial_world": initial_world,
                "final_world": final_world,
                "recorded_effects": recorded_effects,
                "strace_used": strace_used,
                "det_shim_used": det_shim_used,
                "det_shim_entries": det_entries,
                "posix_ext_events": posix_ext_events,
                "child_execs": [
                    {"exe": c["exe"], "arguments": c["arguments"]} for c in child_execs
                ],
                "http_calls": http_calls,
                "tcp_transcript": tcp_transcript,
                "triggered_faults": triggered,
            }
        finally:
            if http_proxy is not None:
                http_proxy.close()
            if tcp_proxy is not None:
                tcp_proxy.stop()
            for p in chmod_restore:
                try:
                    os.chmod(str(p), 0o600)
                except OSError:
                    pass


def _compare_db_by_path_snapshots(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    ignore_row_order: bool = True,
) -> dict[str, Any]:
    """Compare multi-DB snapshots `{rel_path: db_snapshot}` across every database file."""
    diffs: list[dict[str, Any]] = []
    actual_paths = set(actual.keys())
    expected_paths = set(expected.keys())
    for missing in sorted(expected_paths - actual_paths):
        diffs.append({"path": missing, "reason": "missing_db"})
    for extra in sorted(actual_paths - expected_paths):
        diffs.append({"path": extra, "reason": "unexpected_db"})
    for path in sorted(actual_paths & expected_paths):
        a_db = actual[path]
        e_db = expected[path]
        if not isinstance(a_db, dict) or not isinstance(e_db, dict):
            diffs.append({"path": path, "reason": "invalid_db_snapshot"})
            continue
        cmp_res = compare_db_snapshots(a_db, e_db, ignore_row_order=ignore_row_order)
        if not cmp_res["passed"]:
            diffs.append({"path": path, "reason": "db_mismatch", "diffs": cmp_res["diffs"]})
    return {"passed": len(diffs) == 0, "diffs": diffs}


def _compare_two_capture_runs(run1: dict[str, Any], run2: dict[str, Any]) -> list[str]:
    """Compare Run #1 and Run #2 for strict 2x determinism."""
    diffs: list[str] = []
    if run1["exit_code"] != run2["exit_code"]:
        diffs.append(f"exit_code mismatch: {run1['exit_code']} != {run2['exit_code']}")
    if run1["stdout"] != run2["stdout"] or run1.get("stdout_bytes") != run2.get("stdout_bytes"):
        diffs.append(f"stdout mismatch: {run1['stdout']!r} != {run2['stdout']!r}")
    if run1["stderr"] != run2["stderr"] or run1.get("stderr_bytes") != run2.get("stderr_bytes"):
        diffs.append(f"stderr mismatch: {run1['stderr']!r} != {run2['stderr']!r}")
    if run1["final_world"].get("fs") != run2["final_world"].get("fs"):
        diffs.append("final_world.fs mismatch across 2x runs")
    bin_cmp = compare_binary_fs_snapshots(
        run1["final_world"].get("binaryFs") or {},
        run2["final_world"].get("binaryFs") or {},
    )
    if not bin_cmp["passed"]:
        diffs.append(f"final_world.binaryFs mismatch: {bin_cmp['diffs']}")
    db_cmp = compare_db_snapshots(
        run1["final_world"].get("db") or {},
        run2["final_world"].get("db") or {},
    )
    if not db_cmp["passed"]:
        diffs.append(f"final_world.db mismatch: {db_cmp['diffs']}")
    if run1["final_world"].get("dbByPath") is not None or run2["final_world"].get("dbByPath") is not None:
        db_by_path_cmp = _compare_db_by_path_snapshots(
            run1["final_world"].get("dbByPath") or {},
            run2["final_world"].get("dbByPath") or {},
        )
        if not db_by_path_cmp["passed"]:
            diffs.append(f"final_world.dbByPath mismatch: {db_by_path_cmp['diffs']}")
    if run1["final_world"].get("posixFs") != run2["final_world"].get("posixFs"):
        diffs.append("final_world.posixFs mismatch across 2x runs")
    if run1.get("tcp_transcript") != run2.get("tcp_transcript"):
        diffs.append("tcp_transcript mismatch across 2x runs")
    if run1["recorded_effects"] != run2["recorded_effects"]:
        # Also check if they are causal-DAG equivalent (e.g. concurrent threads/goroutines)
        dag_cmp = grade_causal_effect_trace(run2["recorded_effects"], run1["recorded_effects"])
        if not dag_cmp["passed"]:
            diffs.append(
                f"recorded_effects mismatch across 2x runs: {dag_cmp.get('first_violation')}"
            )
    return diffs


def capture_unmodified_program(
    files: dict[str, str | bytes],
    cmd: list[str],
    language: str,
    *,
    initial_db: dict[str, Any] | None = None,
    db_filename: str = "app.db",
    http_routes: list[dict[str, Any]] | dict[tuple[str, str], Any] | None = None,
    http_canonical_origin: str = "http://api.local",
    http_base_url_env: str = "API_BASE_URL",
    tcp_fixtures: dict[str, Any] | None = None,
    tcp_port_env: str = "TCP_FIXTURE_PORT",
    tcp_host_env: str = "TCP_FIXTURE_HOST",
    env: dict[str, str] | None = None,
    stdin: str | None = None,
    fake_epoch_ms: int = 1_700_000_000_000,
    clock_tick_ms: int = 0,
    rng_seed: str = "tinker-capture-v2-seed",
    faults: list[dict[str, Any]] | None = None,
    capture_native_trace: bool = True,
    verify_2x_determinism: bool = True,
    timeout_s: float = 15.0,
    task_id: str | None = None,
    pair_id: str | None = None,
    variant: str = "happy",
    use_strace: bool = True,
    use_det_shim: bool = True,
    compile_cmd: list[str] | None = None,
    observation_boundary: dict[str, Any] | None = None,
) -> CaptureV2Result:
    """Zero-modification OS-level capture engine for any unmodified program.

    Executes the unmodified command inside an ephemeral sandbox under:
      - ``strace -f -y -s 4096 -e trace=file,desc,process,flock``
      - ``LD_PRELOAD=tinker_det_shim.so`` (deterministic clock + CSPRNG + call log)
      - Optional loopback HTTP/TCP fixture servers & SQLite DB snapshots
      - 2x determinism verification across fresh sandboxes
      - Always-on native runtime tracing (29-language tracers -> non-leaky trace)
      - Causal-DAG construction via ``build_causal_dag``
    """
    validated_faults = FaultInjector(faults).rules if faults else []
    det_shim_so: Path | None = compile_det_shim() if use_det_shim else None

    run_kwargs = dict(
        files=files,
        cmd=cmd,
        initial_db=initial_db,
        db_filename=db_filename,
        http_routes=http_routes,
        http_canonical_origin=http_canonical_origin,
        http_base_url_env=http_base_url_env,
        tcp_fixtures=tcp_fixtures,
        tcp_port_env=tcp_port_env,
        tcp_host_env=tcp_host_env,
        env=env,
        stdin=stdin,
        fake_epoch_ms=fake_epoch_ms,
        clock_tick_ms=clock_tick_ms,
        rng_seed=rng_seed,
        fault_rules=validated_faults,
        timeout_s=timeout_s,
        use_strace=use_strace,
        det_shim_so=det_shim_so,
        compile_cmd=compile_cmd,
    )

    run1 = _execute_single_capture_run(**run_kwargs)
    deterministic_2x = False
    determinism_diffs: list[str] = []
    if verify_2x_determinism:
        run2 = _execute_single_capture_run(**run_kwargs)
        determinism_diffs = _compare_two_capture_runs(run1, run2)
        deterministic_2x = len(determinism_diffs) == 0

    full_preds, minimal_edges = build_causal_dag(run1["recorded_effects"], observe_resources=observation_boundary is not None)

    mechanistic_trace = ""
    native_trace_events = 0
    native_trace_note = ""
    if capture_native_trace:
        leak_strings: list[str] = []
        if len(run1["stdout"].strip()) >= 28:
            leak_strings.append(run1["stdout"].strip())
        # Materialize static fs_enoent removals on trace files too so chaos trace runs identical path
        trace_files = dict(files)
        for r in validated_faults:
            if r["kind"] == "fs_enoent" and isinstance(r.get("path"), str):
                target = _norm_rel_path(r["path"])
                for k in list(trace_files.keys()):
                    if _norm_rel_path(str(k)) == target:
                        del trace_files[k]
        mechanistic_trace, native_trace_events, native_trace_note = _capture_native_runtime_trace(
            files=trace_files,
            cmd=cmd,
            language=language,
            env=env or {},
            initial_db=initial_db,
            db_filename=db_filename,
            compile_cmd=compile_cmd,
            leak_strings=leak_strings,
            timeout_s=timeout_s,
            stdin=stdin,
        )

    def digest(value):
        # HTTP fixtures may use (method, path) tuple keys; binary inputs must
        # retain their exact bytes rather than a platform-specific repr.
        def canonical(v):
            if isinstance(v, bytes):
                return ["bytes", _sha256_bytes(v)]
            if isinstance(v, dict):
                pairs = [(canonical(k), canonical(item)) for k, item in v.items()]
                return ["map", sorted(pairs, key=lambda pair: json.dumps(pair[0]))]
            if isinstance(v, (list, tuple)):
                return ["sequence", list(map(canonical, v))]
            return v
        return _sha256_bytes(json.dumps(canonical(value), separators=(",", ":")).encode())

    blobs = [(path, _sha256_bytes(data.encode() if isinstance(data, str) else data))
             for path, data in sorted(files.items())]
    runner_files = [Path(__file__), Path(sys.modules[grade_causal_effect_trace.__module__].__file__)]
    for invocation in (cmd, compile_cmd):
        if invocation and (binary := shutil.which(invocation[0])):
            runner_files.append(Path(binary))
    if det_shim_so:
        runner_files.append(Path(det_shim_so))
    evidence = {
        "sourceTreeSha256": digest(blobs),
        "worldSha256": digest([run1["initial_world"], http_routes, http_canonical_origin, http_base_url_env,
                               tcp_fixtures, tcp_host_env, tcp_port_env, db_filename]),
        "oracleSha256": digest([run1["recorded_effects"], run1["final_world"],
                                run1["exit_code"], run1["stdout_bytes"], run1["stderr_bytes"]]),
        "invocationSha256": digest([language, cmd, compile_cmd, stdin, env, validated_faults,
                                    fake_epoch_ms, clock_tick_ms, rng_seed]),
        "runnerSha256": digest([_sha256_bytes(p.read_bytes()) for p in runner_files]),
        "boundarySha256": digest(observation_boundary),
        "nativeRuns": 2 if verify_2x_determinism else 1,
    }
    resolved_task_id = task_id or f"capv2-{language}-{variant}-{uuid.uuid4().hex[:10]}"
    return CaptureV2Result(
        task_id=resolved_task_id,
        pair_id=pair_id,
        variant=variant,
        language=language,
        cmd=[str(c) for c in cmd],
        exit_code=run1["exit_code"],
        stdout=run1["stdout"],
        stderr=run1["stderr"],
        initial_world=run1["initial_world"],
        final_world=run1["final_world"],
        recorded_effects=run1["recorded_effects"],
        causal_dag_edges=minimal_edges,
        causal_predecessors=[sorted(s) for s in full_preds],
        mechanistic_trace=mechanistic_trace,
        native_trace_events=native_trace_events,
        deterministic_2x=deterministic_2x,
        determinism_diffs=determinism_diffs,
        strace_used=run1["strace_used"],
        det_shim_used=run1["det_shim_used"],
        det_shim_entries=run1["det_shim_entries"],
        posix_ext_events=run1["posix_ext_events"],
        child_execs=run1["child_execs"],
        http_calls=run1["http_calls"],
        tcp_transcript=run1["tcp_transcript"],
        fault_rules=validated_faults,
        triggered_faults=run1["triggered_faults"],
        stdout_base64=run1.get("stdout_base64"),
        stderr_base64=run1.get("stderr_base64"),
        observation_boundary=copy.deepcopy(observation_boundary),
        metadata={
            "evidence": evidence,
            "fakeEpochMs": fake_epoch_ms,
            "clockTickMs": clock_tick_ms,
            "rngSeed": rng_seed,
            "nativeTraceNote": native_trace_note,
            "compileCmd": [str(c) for c in compile_cmd] if compile_cmd else None,
        },
    )


# ===========================================================================
# 5. Automatic Happy + Chaos Counterfactual Pair Generator
# ===========================================================================


def capture_happy_and_chaos_pair(
    files: dict[str, str | bytes],
    cmd: list[str],
    language: str,
    faults: list[dict[str, Any]],
    *,
    pair_id: str | None = None,
    initial_db: dict[str, Any] | None = None,
    db_filename: str = "app.db",
    http_routes: list[dict[str, Any]] | dict[tuple[str, str], Any] | None = None,
    http_canonical_origin: str = "http://api.local",
    http_base_url_env: str = "API_BASE_URL",
    tcp_fixtures: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
    chaos_env: dict[str, str] | None = None,
    stdin: str | None = None,
    fake_epoch_ms: int = 1_700_000_000_000,
    clock_tick_ms: int = 0,
    rng_seed: str = "tinker-capture-v2-seed",
    capture_native_trace: bool = True,
    verify_2x_determinism: bool = True,
    timeout_s: float = 15.0,
    compile_cmd: list[str] | None = None,
) -> tuple[CaptureV2Result, CaptureV2Result]:
    """Capture a linked ``(happy_capture, chaos_capture)`` counterfactual pair.

    Validates ``faults`` via ``build_fault_counterfactual_world``, executes both
    happy-path and fault-perturbed worlds deterministically (2x verified), and
    links both results with a shared ``pair_id``.
    """
    if not faults:
        raise ValueError("capture_happy_and_chaos_pair requires at least one fault rule")

    shared_pair_id = pair_id or f"pair-{language}-{uuid.uuid4().hex[:10]}"

    # Validate & derive counterfactual provenance metadata via build_fault_counterfactual_world
    happy_world_spec = {
        "id": f"{shared_pair_id}-happy",
        "fs": {k: (v if isinstance(v, str) else "<binary>") for k, v in files.items()},
        "env": dict(env or {}),
    }
    cf_spec = build_fault_counterfactual_world(
        happy_world_spec,
        faults,
        counterfactual_id_suffix="-chaos",
        materialize_static_fs_enoent=True,
    )

    happy = capture_unmodified_program(
        files=files,
        cmd=cmd,
        language=language,
        initial_db=initial_db,
        db_filename=db_filename,
        http_routes=http_routes,
        http_canonical_origin=http_canonical_origin,
        http_base_url_env=http_base_url_env,
        tcp_fixtures=tcp_fixtures,
        env=env,
        stdin=stdin,
        fake_epoch_ms=fake_epoch_ms,
        clock_tick_ms=clock_tick_ms,
        rng_seed=rng_seed,
        faults=None,
        capture_native_trace=capture_native_trace,
        verify_2x_determinism=verify_2x_determinism,
        timeout_s=timeout_s,
        task_id=f"{shared_pair_id}-happy",
        pair_id=shared_pair_id,
        variant="happy",
        compile_cmd=compile_cmd,
    )

    merged_chaos_env = {**(env or {}), **(chaos_env or {})}
    chaos = capture_unmodified_program(
        files=files,
        cmd=cmd,
        language=language,
        initial_db=initial_db,
        db_filename=db_filename,
        http_routes=http_routes,
        http_canonical_origin=http_canonical_origin,
        http_base_url_env=http_base_url_env,
        tcp_fixtures=tcp_fixtures,
        env=merged_chaos_env,
        stdin=stdin,
        fake_epoch_ms=fake_epoch_ms,
        clock_tick_ms=clock_tick_ms,
        rng_seed=rng_seed,
        faults=cf_spec["faultRules"],
        capture_native_trace=capture_native_trace,
        verify_2x_determinism=verify_2x_determinism,
        timeout_s=timeout_s,
        task_id=f"{shared_pair_id}-chaos",
        pair_id=shared_pair_id,
        variant="chaos",
        compile_cmd=compile_cmd,
    )

    happy.metadata["counterfactualPairId"] = shared_pair_id
    chaos.metadata["counterfactual"] = copy.deepcopy(cf_spec["counterfactual"])
    chaos.metadata["counterfactualPairId"] = shared_pair_id
    return happy, chaos


# ===========================================================================
# 6. Authoritative Episode Grader (`grade_v2_episode`)
# ===========================================================================


def _compare_text_fs(actual_fs: dict[str, Any], expected_fs: dict[str, Any]) -> dict[str, Any]:
    norm_act = {_norm_rel_path(str(k)): str(v) for k, v in actual_fs.items()}
    norm_exp = {_norm_rel_path(str(k)): str(v) for k, v in expected_fs.items()}
    diffs: list[dict[str, Any]] = []
    for missing in sorted(set(norm_exp) - set(norm_act)):
        diffs.append({"path": missing, "reason": "missing_file"})
    for extra in sorted(set(norm_act) - set(norm_exp)):
        diffs.append({"path": extra, "reason": "unexpected_file"})
    for path in sorted(set(norm_act) & set(norm_exp)):
        if norm_act[path] == norm_exp[path]:
            continue
        if semantic_json_equal(norm_act[path], norm_exp[path]):
            continue
        diffs.append(
            {
                "path": path,
                "reason": "content_mismatch",
                "actual": norm_act[path][:200],
                "expected": norm_exp[path][:200],
            }
        )
    return {"passed": len(diffs) == 0, "diffs": diffs}


def _compare_mq_snapshots(actual_mq: dict[str, Any], expected_mq: dict[str, Any]) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []

    # Compare topics (messages waiting in each topic by body)
    act_topics = actual_mq.get("topics") or {}
    exp_topics = expected_mq.get("topics") or {}
    if set(act_topics.keys()) != set(exp_topics.keys()):
        # Ignore empty topic lists that only exist on one side
        act_nonempty = {k: v for k, v in act_topics.items() if v}
        exp_nonempty = {k: v for k, v in exp_topics.items() if v}
        if set(act_nonempty.keys()) != set(exp_nonempty.keys()):
            diffs.append({"section": "topics", "reason": "topic_keys_mismatch"})
    for topic in sorted(set(act_topics.keys()) | set(exp_topics.keys())):
        a_msgs = act_topics.get(topic) or []
        e_msgs = exp_topics.get(topic) or []
        if len(a_msgs) != len(e_msgs):
            diffs.append({"section": "topics", "topic": topic, "reason": "count_mismatch"})
            continue
        for idx, (am, em) in enumerate(zip(a_msgs, e_msgs)):
            if not semantic_json_equal(am.get("body"), em.get("body")):
                diffs.append({"section": "topics", "topic": topic, "index": idx, "reason": "body_mismatch"})

    # Compare acked messages semantically (topic + body)
    def _norm_msg_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            [{"topic": m.get("topic"), "body": m.get("body")} for m in items],
            key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False),
        )

    act_acked = _norm_msg_list(actual_mq.get("acked") or [])
    exp_acked = _norm_msg_list(expected_mq.get("acked") or [])
    if len(act_acked) != len(exp_acked) or any(
        a["topic"] != e["topic"] or not semantic_json_equal(a["body"], e["body"])
        for a, e in zip(act_acked, exp_acked)
    ):
        diffs.append({"section": "acked", "reason": "acked_mismatch", "actual": act_acked, "expected": exp_acked})

    act_dlq = _norm_msg_list(actual_mq.get("dlq") or [])
    exp_dlq = _norm_msg_list(expected_mq.get("dlq") or [])
    if len(act_dlq) != len(exp_dlq) or any(
        a["topic"] != e["topic"] or not semantic_json_equal(a["body"], e["body"])
        for a, e in zip(act_dlq, exp_dlq)
    ):
        diffs.append({"section": "dlq", "reason": "dlq_mismatch", "actual": act_dlq, "expected": exp_dlq})

    return {"passed": len(diffs) == 0, "diffs": diffs}


def _compare_posix_fs_snapshots(actual_posix: dict[str, Any], expected_posix: dict[str, Any]) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    if "symlinks" in expected_posix:
        if (actual_posix.get("symlinks") or {}) != (expected_posix.get("symlinks") or {}):
            diffs.append(
                {
                    "section": "symlinks",
                    "actual": actual_posix.get("symlinks"),
                    "expected": expected_posix.get("symlinks"),
                }
            )
    if "modes" in expected_posix:
        act_modes = actual_posix.get("modes") or {}
        exp_modes = expected_posix.get("modes") or {}
        for k, ev in exp_modes.items():
            if act_modes.get(k) != ev:
                diffs.append({"section": "modes", "path": k, "actual": act_modes.get(k), "expected": ev})
    if "activeLocks" in expected_posix:
        if (actual_posix.get("activeLocks") or []) != (expected_posix.get("activeLocks") or []):
            diffs.append({"section": "activeLocks", "actual": actual_posix.get("activeLocks"), "expected": expected_posix.get("activeLocks")})
    return {"passed": len(diffs) == 0, "diffs": diffs}


def _compare_full_stack_snapshots(actual_fs: dict[str, Any], expected_fs: dict[str, Any]) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    if "dom" in expected_fs:
        exp_by_id = (expected_fs["dom"] or {}).get("byId") or {}
        act_by_id = (actual_fs.get("dom") or {}).get("byId") or {}
        if act_by_id != exp_by_id:
            diffs.append({"section": "dom.byId", "actual": act_by_id, "expected": exp_by_id})
    if "localStorage" in expected_fs:
        exp_ls = expected_fs.get("localStorage") or {}
        act_ls = actual_fs.get("localStorage") or {}
        if set(exp_ls.keys()) != set(act_ls.keys()):
            diffs.append({"section": "localStorage", "reason": "keys_mismatch"})
        else:
            for k, ev in exp_ls.items():
                if not semantic_json_equal(act_ls.get(k), ev):
                    diffs.append({"section": "localStorage", "key": k, "actual": act_ls.get(k), "expected": ev})
    return {"passed": len(diffs) == 0, "diffs": diffs}


def grade_v2_episode(
    expected_capture: CaptureV2Result | dict[str, Any],
    actual_effects: list[dict[str, Any]] | None = None,
    actual_world: dict[str, Any] | None = None,
    actual_cli: dict[str, Any] | None = None,
    *,
    strict_http_body_bytes: bool = False,
    pure_proc_commands: Iterable[str] | None = None,
    check_effects: bool = True,
    check_world: bool = True,
    check_cli: bool = True,
    ignore_db_row_order: bool = True,
    ignore_stderr: bool = False,
) -> dict[str, Any]:
    """Authoritative v2 episode grader combining Causal-DAG traces + full semantic world state + CLI."""
    if isinstance(expected_capture, CaptureV2Result):
        exp_effects = expected_capture.recorded_effects
        exp_world = expected_capture.final_world
        exp_cli: dict[str, Any] | None = expected_capture.expected_cli
    elif isinstance(expected_capture, dict):
        exp_effects = (
            expected_capture.get("recorded_effects")
            if "recorded_effects" in expected_capture
            else expected_capture.get("expected_effects")
        )
        exp_world = (
            expected_capture.get("final_world")
            if "final_world" in expected_capture
            else expected_capture.get("expected_world")
        )
        exp_cli = expected_capture.get("expected_cli") or expected_capture.get("cli")
    else:
        raise TypeError(f"Unsupported expected_capture type: {type(expected_capture).__name__}")

    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    failures: list[str] = []

    for name, enabled, expected, actual in (
        ("effects", check_effects, exp_effects, actual_effects),
        ("world", check_world, exp_world, actual_world),
        ("cli", check_cli, exp_cli, actual_cli),
    ):
        if enabled and expected is not None and actual is None:
            checks[name] = False
            failures.append(f"Missing actual {name} observation")
        elif enabled and expected is None and actual is not None:
            checks[name] = False
            failures.append(f"Missing expected {name} observation")

    boundary = expected_capture.get("observationBoundary") if isinstance(expected_capture, dict) else expected_capture.observation_boundary
    private_files = set()
    if boundary is not None:
        if not isinstance(boundary, dict) or set(boundary) - {"privateTextFiles"}:
            raise ValueError("unknown observationBoundary")
        paths = boundary.get("privateTextFiles", [])
        if not isinstance(paths, list) or not all(isinstance(p, str) and p for p in paths):
            raise ValueError("privateTextFiles must be an array of observed paths")
        private_files = set(paths)
        expected_fs = (exp_world or {}).get("fs", {})
        if private_files and (not check_world or not private_files.issubset(expected_fs)):
            raise ValueError("private writes require a reference final filesystem observation")
        if private_files:
            actual_fs = (actual_world or {}).get("fs", {})
            checks["privateTextFiles"] = all(p in actual_fs and actual_fs[p] == expected_fs[p] for p in paths)
            if not checks["privateTextFiles"]:
                failures.append("private output file content mismatch")

    # 1. Causal-DAG Effect Trace
    if check_effects and exp_effects is not None and actual_effects is not None:
        if private_files:
            actual_effects = observable_trace(actual_effects, private_files)
            exp_effects = observable_trace(exp_effects, private_files, reference=True)
        eff_res = grade_causal_effect_trace(
            actual_effects,
            list(exp_effects or []),
            strict_http_body_bytes=strict_http_body_bytes,
            observe_resources=boundary is not None,
            pure_proc_commands=pure_proc_commands,
        )
        checks["effects"] = bool(eff_res["passed"])
        details["effects"] = eff_res
        if not eff_res["passed"]:
            fv = eff_res.get("first_violation") or {}
            failures.append(f"Causal effect trace mismatch: {fv.get('message') or fv}")

    # 2. Semantic World State
    if check_world and actual_world is not None and isinstance(exp_world, dict):
        for name, alias, compare in (
            ("fs", "fs", _compare_text_fs),
            ("binaryFs", "fsBytes", compare_binary_fs_snapshots),
            ("posixFs", "posixFs", _compare_posix_fs_snapshots),
            ("db", "sqlite", compare_db_snapshots),
            ("dbByPath", "dbByPath", _compare_db_by_path_snapshots),
            ("mq", "mq", _compare_mq_snapshots),
            ("fullStack", "fullStack", _compare_full_stack_snapshots),
        ):
            if name not in exp_world and alias not in exp_world:
                if name == "dbByPath" and "dbByPath" in actual_world:
                    checks[name] = False
                    failures.append("Unexpected dbByPath world section in actual world")
                continue
            expected = exp_world.get(name, exp_world.get(alias))
            actual = actual_world.get(name, actual_world.get(alias))
            if not isinstance(expected, dict) or not isinstance(actual, dict):
                checks[name] = False
                failures.append(f"Missing or invalid {name} world section")
                continue
            options = {"ignore_row_order": ignore_db_row_order} if name in ("db", "dbByPath") else {}
            comparison = compare(actual, expected, **options)
            checks[name] = comparison["passed"]
            details[name] = comparison
            if not comparison["passed"]:
                failures.append(f"{name} mismatch: {comparison['diffs']}")

    # 3. CLI Exit / Stdout / Stderr
    if check_cli and exp_cli is not None and actual_cli is not None:
        cli_diffs: list[str] = []
        exp_rc = exp_cli.get("exitCode", exp_cli.get("exit_code"))
        act_rc = actual_cli.get("exitCode", actual_cli.get("exit_code"))
        if exp_rc is not None and act_rc != exp_rc:
            cli_diffs.append(f"exitCode {act_rc} != {exp_rc}")

        if "stdoutBase64" in exp_cli:
            if actual_cli.get("stdoutBase64") != exp_cli["stdoutBase64"]:
                cli_diffs.append("stdoutBase64 mismatch")
        elif "stdout" in exp_cli:
            exp_out, act_out = exp_cli["stdout"], actual_cli.get("stdout")
            if act_out != exp_out and not semantic_json_equal(act_out, exp_out):
                cli_diffs.append(f"stdout {act_out!r} != {exp_out!r}")

        if not ignore_stderr:
            if "stderrBase64" in exp_cli:
                if actual_cli.get("stderrBase64") != exp_cli["stderrBase64"]:
                    cli_diffs.append("stderrBase64 mismatch")
            elif "stderr" in exp_cli:
                exp_err, act_err = exp_cli["stderr"], actual_cli.get("stderr")
                if act_err != exp_err:
                    cli_diffs.append(f"stderr {act_err!r} != {exp_err!r}")

        checks["cli"] = len(cli_diffs) == 0
        details["cli"] = {"passed": len(cli_diffs) == 0, "diffs": cli_diffs}
        if cli_diffs:
            failures.append(f"CLI mismatch: {'; '.join(cli_diffs)}")

    total = len(checks)
    passed_cnt = sum(1 for ok in checks.values() if ok)
    if total == 0:
        failures.append("No episode observations were checked")
    return {
        "passed": not failures,
        "score": passed_cnt / total if total else 0.0,
        "checks": checks,
        "failures": failures,
        "details": details,
    }


__all__ = [
    "CaptureV2Result",
    "UnifiedHostV2Router",
    "capture_happy_and_chaos_pair",
    "capture_unmodified_program",
    "grade_v2_episode",
]
