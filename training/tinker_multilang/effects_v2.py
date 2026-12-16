"""Environment & Capture v2 — New Host Effects, Zero-Mod Interposition & Fault Injection.

Self-contained v2 host effect primitives for lm.exe:
  1. ProcExecHost (`proc.exec`): sandboxed real subprocess execution AND recursive
     subagent child-process dispatch with clean `worldDelta` merging.
  2. SqliteDbHost (`db.query`, `db.exec`): real SQLite-backed stateful database host
     with transactions, rollbacks, constraint error reporting, and semantic snapshot grading.
  3. DeterministicClockRngHost (`time.now`, `time.sleep`, `rand.bytes`) + `compile_det_shim()`:
     deterministic clock & CSPRNG host plus compilable C `LD_PRELOAD` interposition shim.
  4. BinaryFsHost (`fs.readBytes`, `fs.writeBytes`) & LoopbackTcpProxy
     (`net.connect`, `net.write`, `net.read`, `net.close`): binary file I/O with semantic
     snapshot comparison and real loopback TCP wire-protocol fixture server.
  5. FaultInjector & `build_fault_counterfactual_world`: declarative call-indexed fault
     injection and counterfactual world generation.
"""

from __future__ import annotations

import base64
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import socket
import sqlite3
import struct
import subprocess
import tempfile
import threading
from typing import Any, Callable, Iterable


EFFECTS_V2_OPERATIONS: dict[str, dict[str, Any]] = {
    "proc.exec": {
        "description": "Execute a subprocess command or recursive in-repo child program.",
        "schema": "{cmd, argv?, stdin?, env?, cwd?} -> {exitCode, stdout, stderr, worldDelta?, handledBy}",
    },
    "db.query": {
        "description": "Execute a read-only SQL query against the live SQLite database host.",
        "schema": "{sql, params?} -> {columns, rows}",
    },
    "db.exec": {
        "description": "Execute a DDL/DML/transaction SQL statement against the live SQLite database host.",
        "schema": "{sql, params?} -> {changes, lastInsertRowid}",
    },
    "time.now": {
        "description": "Read the deterministic virtual clock.",
        "schema": "{} -> {epochMs, iso}",
    },
    "time.sleep": {
        "description": "Advance the deterministic virtual clock by ms milliseconds.",
        "schema": "{ms} -> {sleptMs, epochMs, iso}",
    },
    "rand.bytes": {
        "description": "Generate n deterministic cryptographically-seeded random bytes.",
        "schema": "{n, encoding?: 'hex'|'base64'} -> {data}",
    },
    "fs.readBytes": {
        "description": "Read raw binary bytes from a workspace file.",
        "schema": "{path} -> {base64, byteLength, sha256}",
    },
    "fs.writeBytes": {
        "description": "Write raw binary bytes (base64) to a workspace file.",
        "schema": "{path, base64} -> {byteLength, sha256}",
    },
    "net.connect": {
        "description": "Open a TCP connection to a loopback fixture endpoint.",
        "schema": "{host, port, timeoutMs?} -> {connId, host, port}",
    },
    "net.write": {
        "description": "Write UTF-8 or base64 payload bytes to an open TCP connection.",
        "schema": "{connId, data, encoding?: 'utf-8'|'base64'} -> {bytesWritten}",
    },
    "net.read": {
        "description": "Read bytes from an open TCP connection.",
        "schema": "{connId, maxBytes?, encoding?, delimiter?, exactBytes?, timeoutMs?} -> {data, byteLength, eof}",
    },
    "net.close": {
        "description": "Close an open TCP connection.",
        "schema": "{connId} -> {closed}",
    },
}

_SCRIPT_INTERPRETERS: frozenset[str] = frozenset(
    {
        "python",
        "python3",
        "pypy3",
        "bash",
        "sh",
        "zsh",
        "dash",
        "node",
        "deno",
        "bun",
        "ruby",
        "perl",
        "php",
        "lua",
        "tclsh",
        "awk",
        "gawk",
    }
)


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
    """Resolve rel_path strictly inside root_dir."""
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


def _epoch_ms_to_iso(epoch_ms: int) -> str:
    dt = datetime.fromtimestamp(epoch_ms / 1000.0, tz=timezone.utc)
    ms = epoch_ms % 1000
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ms:03d}Z"


def _unpack_single_arg(args: Any) -> dict[str, Any]:
    if isinstance(args, dict):
        return args
    if isinstance(args, list):
        if len(args) == 0:
            return {}
        if len(args) == 1 and isinstance(args[0], dict):
            return args[0]
    raise TypeError(f"Expected dict or [dict] arguments, got {type(args).__name__}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ===========================================================================
# 5. Fault-Injection Counterfactual Engine
# ===========================================================================

VALID_FAULT_KINDS: frozenset[str] = frozenset(
    {
        "http_status_override",
        "fs_enoent",
        "fs_eacces",
        "db_constraint_error",
        "proc_nonzero_exit",
        "net_connection_reset",
    }
)


class FaultInjectedError(RuntimeError):
    """Structured error raised when a declarative host fault is injected."""

    def __init__(self, error_dict: dict[str, Any]) -> None:
        self.error_dict = dict(error_dict)
        super().__init__(str(error_dict.get("message") or error_dict.get("error") or "Fault injected"))

    def to_dict(self) -> dict[str, Any]:
        return dict(self.error_dict)


class FaultInjector:
    """Declarative call-indexed fault injection engine for counterfactual testing.

    Each rule specifies:
      - ``kind``: one of ``http_status_override``, ``fs_enoent``, ``fs_eacces``,
        ``db_constraint_error``, ``proc_nonzero_exit``, ``net_connection_reset``.
      - ``at_call_index``: optional 0-based matching call index (e.g. ``0`` fails the
        1st matching call so the 2nd retry call succeeds). ``None`` matches every call.
      - ``at_call_indices``: optional iterable of 0-based matching call indices.
      - Resource/operation matchers depending on ``kind`` (e.g. ``url_pattern``, ``method``,
        ``path``, ``path_pattern``, ``sql_pattern``, ``cmd``, ``op``, ``host``, ``port``).
    """

    def __init__(self, rules: Iterable[dict[str, Any]] | None = None) -> None:
        self._rules: list[dict[str, Any]] = []
        for raw in rules or []:
            self.add_rule(raw)
        self._match_counts: list[int] = [0] * len(self._rules)
        self.triggered_faults: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add_rule(self, rule: dict[str, Any]) -> None:
        if not isinstance(rule, dict):
            raise TypeError("Fault rule must be a dict")
        kind = rule.get("kind")
        if kind not in VALID_FAULT_KINDS:
            raise ValueError(f"Unsupported fault kind {kind!r}; expected one of {sorted(VALID_FAULT_KINDS)}")
        normalized = copy.deepcopy(rule)
        self._rules.append(normalized)
        if hasattr(self, "_match_counts"):
            self._match_counts.append(0)

    @property
    def rules(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._rules)

    def reset(self) -> None:
        with self._lock:
            self._match_counts = [0] * len(self._rules)
            self.triggered_faults.clear()

    def _should_fire_locked(self, rule_idx: int, rule: dict[str, Any]) -> tuple[bool, int]:
        call_idx = self._match_counts[rule_idx]
        self._match_counts[rule_idx] = call_idx + 1
        target_indices = rule.get("at_call_indices")
        if target_indices is not None:
            return (call_idx in set(int(i) for i in target_indices), call_idx)
        target = rule.get("at_call_index")
        if target is None:
            return (True, call_idx)
        return (call_idx == int(target), call_idx)

    def _record_trigger_locked(self, rule_idx: int, rule: dict[str, Any], call_idx: int, context: dict[str, Any]) -> None:
        self.triggered_faults.append(
            {
                "ruleIndex": rule_idx,
                "kind": rule["kind"],
                "callIndex": call_idx,
                "context": copy.deepcopy(context),
            }
        )

    def check_http(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Return a fault response/error dict if an `http_status_override` rule fires, else None."""
        url = str(request.get("url") or "")
        method = str(request.get("method") or "GET").upper()
        with self._lock:
            for idx, rule in enumerate(self._rules):
                if rule["kind"] != "http_status_override":
                    continue
                if rule.get("method") and str(rule["method"]).upper() != method:
                    continue
                if rule.get("url") and str(rule["url"]) != url:
                    continue
                if rule.get("url_pattern") and not re.search(str(rule["url_pattern"]), url):
                    continue
                fired, call_idx = self._should_fire_locked(idx, rule)
                if not fired:
                    continue
                self._record_trigger_locked(idx, rule, call_idx, {"method": method, "url": url})
                if rule.get("timeout"):
                    return {
                        "faultInjected": True,
                        "timeout": True,
                        "error": "TimeoutError",
                        "code": "ETIMEDOUT",
                        "message": str(rule.get("message") or f"ETIMEDOUT: HTTP {method} {url} timed out"),
                    }
                status = int(rule.get("status", 503))
                headers = copy.deepcopy(rule.get("headers") or {"content-type": "application/json"})
                body = rule.get("body")
                if body is None:
                    if rule.get("malformed_json"):
                        body = '{"error": "truncated_json'
                    else:
                        body = json.dumps({"error": f"Injected HTTP {status}", "status": status})
                return {
                    "faultInjected": True,
                    "timeout": False,
                    "status": status,
                    "url": url,
                    "headers": headers,
                    "body": body,
                }
        return None

    def check_fs(self, operation: str, path: str) -> dict[str, Any] | None:
        """Return a structured ENOENT/EACCES error dict if a filesystem fault fires, else None."""
        norm = path.replace("\\", "/")
        if norm.startswith("./"):
            norm = norm[2:]
        with self._lock:
            for idx, rule in enumerate(self._rules):
                kind = rule["kind"]
                if kind not in ("fs_enoent", "fs_eacces"):
                    continue
                if rule.get("op") and str(rule["op"]) != operation:
                    continue
                if rule.get("path") is not None:
                    rpath = str(rule["path"]).replace("\\", "/")
                    if rpath.startswith("./"):
                        rpath = rpath[2:]
                    if rpath != norm:
                        continue
                if rule.get("path_pattern") and not re.search(str(rule["path_pattern"]), norm):
                    continue
                fired, call_idx = self._should_fire_locked(idx, rule)
                if not fired:
                    continue
                self._record_trigger_locked(idx, rule, call_idx, {"op": operation, "path": norm})
                if kind == "fs_enoent":
                    return {
                        "faultInjected": True,
                        "error": "FileNotFoundError",
                        "code": "ENOENT",
                        "message": str(rule.get("message") or f"ENOENT: no such file or directory: '{path}'"),
                    }
                return {
                    "faultInjected": True,
                    "error": "PermissionError",
                    "code": "EACCES",
                    "message": str(rule.get("message") or f"EACCES: permission denied: '{path}'"),
                }
        return None

    def check_db(self, operation: str, sql: str) -> dict[str, Any] | None:
        """Return a structured SQLITE_CONSTRAINT error dict if a DB fault fires, else None."""
        with self._lock:
            for idx, rule in enumerate(self._rules):
                if rule["kind"] != "db_constraint_error":
                    continue
                if rule.get("op") and str(rule["op"]) != operation:
                    continue
                if rule.get("table") and not re.search(rf"\b{re.escape(str(rule['table']))}\b", sql, re.IGNORECASE):
                    continue
                if rule.get("sql_pattern") and not re.search(str(rule["sql_pattern"]), sql, re.IGNORECASE):
                    continue
                fired, call_idx = self._should_fire_locked(idx, rule)
                if not fired:
                    continue
                self._record_trigger_locked(idx, rule, call_idx, {"op": operation, "sql": sql})
                constraint = str(rule.get("constraint") or "CONSTRAINT")
                return {
                    "faultInjected": True,
                    "error": "IntegrityError",
                    "code": "SQLITE_CONSTRAINT",
                    "constraint": constraint,
                    "message": str(rule.get("message") or f"{constraint} constraint failed (injected)"),
                }
        return None

    def check_proc(self, cmd: str, argv: list[str]) -> dict[str, Any] | None:
        """Return a non-zero process result dict if `proc_nonzero_exit` fires, else None."""
        joined = " ".join([cmd, *argv]).strip()
        with self._lock:
            for idx, rule in enumerate(self._rules):
                if rule["kind"] != "proc_nonzero_exit":
                    continue
                if rule.get("cmd") and str(rule["cmd"]) != cmd:
                    continue
                if rule.get("cmd_pattern") and not re.search(str(rule["cmd_pattern"]), joined):
                    continue
                fired, call_idx = self._should_fire_locked(idx, rule)
                if not fired:
                    continue
                self._record_trigger_locked(idx, rule, call_idx, {"cmd": cmd, "argv": list(argv)})
                return {
                    "exitCode": int(rule.get("exit_code", 1)),
                    "stdout": str(rule.get("stdout", "")),
                    "stderr": str(rule.get("stderr", f"injected failure for {cmd}\n")),
                    "worldDelta": {},
                    "handledBy": "host",
                    "faultInjected": True,
                }
        return None

    def check_net(self, operation: str, info: dict[str, Any]) -> dict[str, Any] | None:
        """Return an ECONNRESET error dict if `net_connection_reset` fires, else None."""
        with self._lock:
            for idx, rule in enumerate(self._rules):
                if rule["kind"] != "net_connection_reset":
                    continue
                if rule.get("op") and str(rule["op"]) != operation:
                    continue
                if rule.get("host") and str(rule["host"]) != str(info.get("host", "")):
                    continue
                if rule.get("port") is not None and int(rule["port"]) != int(info.get("port", -1)):
                    continue
                fired, call_idx = self._should_fire_locked(idx, rule)
                if not fired:
                    continue
                self._record_trigger_locked(idx, rule, call_idx, {"op": operation, **info})
                return {
                    "faultInjected": True,
                    "error": "ConnectionResetError",
                    "code": "ECONNRESET",
                    "message": str(rule.get("message") or f"ECONNRESET: connection reset during {operation}"),
                }
        return None


def build_fault_counterfactual_world(
    happy_world_spec: dict[str, Any],
    fault_rules: Iterable[dict[str, Any]],
    *,
    counterfactual_id_suffix: str | None = None,
    materialize_static_fs_enoent: bool = False,
) -> dict[str, Any]:
    """Derive a fault-injected counterfactual world spec from a happy-path world spec.

    Never mutates ``happy_world_spec``. Validates all rules through ``FaultInjector``
    and attaches ``faultRules`` and ``counterfactual`` provenance metadata.
    """
    if not isinstance(happy_world_spec, dict):
        raise TypeError("happy_world_spec must be a dict")

    # Validate rules immediately
    injector = FaultInjector(fault_rules)
    validated_rules = injector.rules

    cf = copy.deepcopy(happy_world_spec)
    existing = list(cf.get("faultRules") or [])
    cf["faultRules"] = existing + validated_rules

    if counterfactual_id_suffix and isinstance(cf.get("id"), str):
        cf["id"] = f"{cf['id']}{counterfactual_id_suffix}"

    if materialize_static_fs_enoent:
        fs_map = cf.get("fs")
        if isinstance(fs_map, dict):
            for rule in validated_rules:
                if (
                    rule["kind"] == "fs_enoent"
                    and rule.get("at_call_index") is None
                    and rule.get("at_call_indices") is None
                    and isinstance(rule.get("path"), str)
                ):
                    target = _norm_rel_path(rule["path"])
                    for key in list(fs_map.keys()):
                        try:
                            if _norm_rel_path(key) == target:
                                del fs_map[key]
                        except Exception:
                            if key == rule["path"]:
                                del fs_map[key]

    cf["counterfactual"] = {
        "sourceId": happy_world_spec.get("id"),
        "faultKinds": sorted({r["kind"] for r in validated_rules}),
        "ruleCount": len(validated_rules),
    }
    return cf


# ===========================================================================
# 1. Subprocess Host Effect (`ProcExecHost` — `proc.exec`)
# ===========================================================================


class ProcExecHost:
    """Host effect handler for `proc.exec`.

    Supports both:
      - ``host`` mode: fixture matching or real sandboxed subprocess execution with
        strict timeout, workspace-contained cwd, and workspace file delta capture.
      - ``subagent`` mode: recursive child-process dispatch via ``subagent_runner(child_task_spec)``
        whenever an in-repo script/program is spawned, cleanly merging the child's
        ``worldDelta`` back into the parent world!
    """

    def __init__(
        self,
        *,
        workspace_dir: str | Path | None = None,
        initial_files: dict[str, str | bytes] | None = None,
        in_repo_programs: Iterable[str] | None = None,
        subagent_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        parent_world: Any = None,
        parent_binary_fs: BinaryFsHost | None = None,
        parent_db: SqliteDbHost | None = None,
        base_env: dict[str, str] | None = None,
        timeout_s: float = 5.0,
        max_recursion_depth: int = 4,
        recursion_depth: int = 0,
        track_world_delta: bool = True,
        fixtures: list[dict[str, Any]] | None = None,
        fault_injector: FaultInjector | None = None,
    ) -> None:
        self._owns_tmpdir = workspace_dir is None
        if workspace_dir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="tinker_proc_ws_")
            self.workspace_dir = Path(self._tmpdir.name).resolve()
        else:
            self._tmpdir = None
            self.workspace_dir = Path(workspace_dir).resolve()
            self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self.in_repo_programs: set[str] = set()
        for prog in in_repo_programs or []:
            self.in_repo_programs.add(_norm_rel_path(str(prog)))

        self.subagent_runner = subagent_runner
        self.parent_world = parent_world
        self.parent_binary_fs = parent_binary_fs
        self.parent_db = parent_db
        self.base_env: dict[str, str] = dict(base_env or {})
        self.timeout_s = float(timeout_s)
        self.max_recursion_depth = int(max_recursion_depth)
        self.recursion_depth = int(recursion_depth)
        self.track_world_delta = bool(track_world_delta)
        self.fixtures: list[dict[str, Any]] = copy.deepcopy(fixtures or [])
        self.fault_injector = fault_injector
        self.trace: list[dict[str, Any]] = []

        if initial_files:
            for rel, content in initial_files.items():
                dest = _resolve_within_dir(self.workspace_dir, rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    dest.write_bytes(content)
                else:
                    dest.write_text(str(content), encoding="utf-8")

    def close(self) -> None:
        if self._owns_tmpdir and self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> ProcExecHost:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _snapshot_workspace_bytes(self) -> dict[str, bytes]:
        snap: dict[str, bytes] = {}
        if not self.workspace_dir.exists():
            return snap
        for path in sorted(self.workspace_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(self.workspace_dir).as_posix()
                snap[rel] = path.read_bytes()
        return snap

    def _snapshot_workspace_serializable(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for rel, raw in self._snapshot_workspace_bytes().items():
            try:
                out[rel] = raw.decode("utf-8")
            except UnicodeDecodeError:
                out[rel] = {"base64": base64.b64encode(raw).decode("ascii")}
        # Also overlay any parent_world in-memory text files not yet on disk
        if isinstance(self.parent_world, dict) and isinstance(self.parent_world.get("fs"), dict):
            for k, v in self.parent_world["fs"].items():
                nk = _norm_rel_path(str(k))
                if nk not in out:
                    out[nk] = copy.deepcopy(v)
        elif hasattr(self.parent_world, "snapshot") and callable(self.parent_world.snapshot):
            pw_snap = self.parent_world.snapshot()
            if isinstance(pw_snap, dict) and isinstance(pw_snap.get("fs"), dict):
                for k, v in pw_snap["fs"].items():
                    nk = _norm_rel_path(str(k))
                    if nk not in out:
                        out[nk] = copy.deepcopy(v)
        return out

    def _is_in_repo_candidate(self, candidate: str) -> str | None:
        if not candidate or candidate.startswith("-"):
            return None
        if os.path.isabs(candidate):
            try:
                rel = Path(candidate).resolve().relative_to(self.workspace_dir).as_posix()
                norm = _norm_rel_path(rel)
            except Exception:
                return None
        else:
            try:
                norm = _norm_rel_path(candidate)
            except Exception:
                return None
        if norm in self.in_repo_programs:
            return norm
        # Relative path pointing directly to an existing file in workspace
        if candidate.startswith("./") or "/" in candidate:
            if (self.workspace_dir / norm).is_file():
                return norm
        return None

    def _detect_in_repo_script(self, cmd: str, argv: list[str]) -> str | None:
        direct = self._is_in_repo_candidate(cmd)
        if direct is not None:
            return direct
        cmd_base = posixpath.basename(cmd)
        if cmd_base in _SCRIPT_INTERPRETERS:
            for arg in argv:
                if arg == "--":
                    continue
                if arg.startswith("-"):
                    # Skip interpreter flags like -u, -e, -c
                    if arg in ("-c", "-e", "-m"):
                        return None
                    continue
                found = self._is_in_repo_candidate(arg)
                if found is not None:
                    return found
                break
        return None

    def _apply_world_delta(self, delta: dict[str, Any] | None) -> dict[str, Any]:
        """Merge a child's `worldDelta` cleanly into disk workspace and attached parent worlds."""
        if not isinstance(delta, dict) or not delta:
            return {}
        applied: dict[str, Any] = {}

        # 1. Text/mixed filesystem mutations (`fs`: {path: str | None})
        fs_delta = delta.get("fs")
        if isinstance(fs_delta, dict):
            applied_fs: dict[str, Any] = {}
            for raw_path, value in fs_delta.items():
                norm = _norm_rel_path(str(raw_path))
                disk_path = _resolve_within_dir(self.workspace_dir, norm)
                if value is None:
                    if disk_path.exists():
                        disk_path.unlink()
                    if isinstance(self.parent_world, dict) and isinstance(self.parent_world.get("fs"), dict):
                        self.parent_world["fs"].pop(norm, None)
                    elif hasattr(self.parent_world, "execute"):
                        self.parent_world.execute("fs.unlink", [norm])
                    applied_fs[norm] = None
                elif isinstance(value, bytes):
                    disk_path.parent.mkdir(parents=True, exist_ok=True)
                    disk_path.write_bytes(value)
                    if self.parent_binary_fs is not None:
                        self.parent_binary_fs.write_bytes(norm, base64.b64encode(value).decode("ascii"))
                    applied_fs[norm] = {"base64": base64.b64encode(value).decode("ascii")}
                else:
                    text = str(value)
                    disk_path.parent.mkdir(parents=True, exist_ok=True)
                    disk_path.write_text(text, encoding="utf-8")
                    if isinstance(self.parent_world, dict):
                        self.parent_world.setdefault("fs", {})[norm] = text
                    elif hasattr(self.parent_world, "execute"):
                        self.parent_world.execute("fs.writeText", [norm, text])
                    applied_fs[norm] = text
            applied["fs"] = applied_fs

        # 2. Binary filesystem mutations (`fsBytes` or `binaryFs`: {path: base64_str | None})
        bin_delta = delta.get("fsBytes") if isinstance(delta.get("fsBytes"), dict) else delta.get("binaryFs")
        if isinstance(bin_delta, dict):
            applied_bin: dict[str, Any] = {}
            for raw_path, b64_val in bin_delta.items():
                norm = _norm_rel_path(str(raw_path))
                disk_path = _resolve_within_dir(self.workspace_dir, norm)
                if b64_val is None:
                    if disk_path.exists():
                        disk_path.unlink()
                    if self.parent_binary_fs is not None:
                        self.parent_binary_fs.delete(norm)
                    applied_bin[norm] = None
                else:
                    raw = base64.b64decode(str(b64_val))
                    disk_path.parent.mkdir(parents=True, exist_ok=True)
                    disk_path.write_bytes(raw)
                    if self.parent_binary_fs is not None:
                        self.parent_binary_fs.write_bytes(norm, str(b64_val))
                    applied_bin[norm] = str(b64_val)
            applied["fsBytes"] = applied_bin

        # 3. Environment mutations (`env`: {key: str | None})
        env_delta = delta.get("env")
        if isinstance(env_delta, dict):
            applied_env: dict[str, str | None] = {}
            for k, v in env_delta.items():
                key = str(k)
                if v is None:
                    self.base_env.pop(key, None)
                    if isinstance(self.parent_world, dict) and isinstance(self.parent_world.get("env"), dict):
                        self.parent_world["env"].pop(key, None)
                    applied_env[key] = None
                else:
                    val = str(v)
                    self.base_env[key] = val
                    if isinstance(self.parent_world, dict):
                        self.parent_world.setdefault("env", {})[key] = val
                    applied_env[key] = val
            applied["env"] = applied_env

        # 4. KV mutations (`kv`: {key: val})
        kv_delta = delta.get("kv")
        if isinstance(kv_delta, dict):
            applied_kv: dict[str, Any] = {}
            for k, v in kv_delta.items():
                key = str(k)
                if isinstance(self.parent_world, dict):
                    self.parent_world.setdefault("kv", {})[key] = copy.deepcopy(v)
                elif hasattr(self.parent_world, "execute"):
                    self.parent_world.execute("kv.set", [key, v])
                applied_kv[key] = copy.deepcopy(v)
            applied["kv"] = applied_kv

        # 5. DB SQL mutations (`dbSql`: list[str])
        db_sql = delta.get("dbSql")
        if isinstance(db_sql, list) and self.parent_db is not None:
            applied_sql: list[str] = []
            for stmt in db_sql:
                self.parent_db.exec(str(stmt))
                applied_sql.append(str(stmt))
            applied["dbSql"] = applied_sql

        return applied

    def _match_fixture(self, cmd: str, argv: list[str], stdin: str | None) -> dict[str, Any] | None:
        for fix in self.fixtures:
            if fix.get("cmd") is not None and str(fix["cmd"]) != cmd:
                continue
            if fix.get("argv") is not None and list(fix["argv"]) != argv:
                continue
            if fix.get("stdin") is not None and str(fix["stdin"]) != (stdin or ""):
                continue
            return fix
        return None

    def exec(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Execute a `proc.exec` call spec."""
        if not isinstance(spec, dict):
            raise TypeError("proc.exec spec must be a dict")
        cmd = str(spec.get("cmd") or "")
        raw_argv = spec.get("argv")
        argv = [str(x) for x in raw_argv] if isinstance(raw_argv, list) else []
        if not cmd and argv:
            cmd, argv = argv[0], argv[1:]
        if not cmd:
            raise ValueError("proc.exec requires non-empty 'cmd'")

        stdin = spec.get("stdin")
        if stdin is not None and not isinstance(stdin, str):
            stdin = str(stdin)
        req_env = spec.get("env") if isinstance(spec.get("env"), dict) else {}
        cwd_raw = spec.get("cwd")
        effective_cwd_rel = "." if not cwd_raw else _norm_rel_path(str(cwd_raw))
        resolved_cwd = _resolve_within_dir(self.workspace_dir, effective_cwd_rel)

        # Fault injection check first
        if self.fault_injector is not None:
            fault = self.fault_injector.check_proc(cmd, argv)
            if fault is not None:
                self.trace.append(
                    {
                        "operation": "proc.exec",
                        "arguments": [copy.deepcopy(spec)],
                        "result": copy.deepcopy(fault),
                    }
                )
                return fault

        # Check for recursive subagent dispatch of in-repo program
        in_repo_script = self._detect_in_repo_script(cmd, argv)
        if in_repo_script is not None and self.subagent_runner is not None:
            if self.recursion_depth >= self.max_recursion_depth:
                raise RecursionError(
                    f"proc.exec exceeded max_recursion_depth ({self.max_recursion_depth}) invoking {in_repo_script!r}"
                )
            merged_env = {**self.base_env, **{str(k): str(v) for k, v in req_env.items()}}
            child_task_spec: dict[str, Any] = {
                "scriptPath": in_repo_script,
                "cmd": cmd,
                "argv": list(argv),
                "stdin": stdin,
                "env": merged_env,
                "cwd": effective_cwd_rel,
                "workspaceSnapshot": self._snapshot_workspace_serializable(),
                "depth": self.recursion_depth + 1,
            }
            raw_child = self.subagent_runner(child_task_spec)
            if not isinstance(raw_child, dict):
                raise TypeError("subagent_runner must return a dict")
            raw_delta = raw_child.get("worldDelta")
            applied_delta = self._apply_world_delta(raw_delta if isinstance(raw_delta, dict) else None)
            result: dict[str, Any] = {
                "exitCode": int(raw_child.get("exitCode", 0)),
                "stdout": str(raw_child.get("stdout", "")),
                "stderr": str(raw_child.get("stderr", "")),
                "handledBy": "subagent",
            }
            if applied_delta:
                result["worldDelta"] = applied_delta
            self.trace.append(
                {
                    "operation": "proc.exec",
                    "arguments": [copy.deepcopy(spec)],
                    "result": copy.deepcopy(result),
                }
            )
            return result

        # Fixture match in host mode
        fixture = self._match_fixture(cmd, argv, stdin)
        if fixture is not None:
            applied_delta = self._apply_world_delta(fixture.get("worldDelta"))
            result = {
                "exitCode": int(fixture.get("exitCode", 0)),
                "stdout": str(fixture.get("stdout", "")),
                "stderr": str(fixture.get("stderr", "")),
                "handledBy": "host",
            }
            if applied_delta:
                result["worldDelta"] = applied_delta
            self.trace.append(
                {
                    "operation": "proc.exec",
                    "arguments": [copy.deepcopy(spec)],
                    "result": copy.deepcopy(result),
                }
            )
            return result

        # Real sandboxed host subprocess execution
        before_snap = self._snapshot_workspace_bytes() if self.track_world_delta else {}
        from .execution import _kill_process_group, _native_host_env  # lazy: execution imports this module lazily too

        child_env = _native_host_env(self.base_env)
        for k, v in req_env.items():
            if v is None:
                child_env.pop(str(k), None)
            else:
                child_env[str(k)] = str(v)

        exec_timeout_s = float(spec.get("timeoutSec", self.timeout_s))
        proc = subprocess.Popen(
            [cmd, *argv],
            cwd=str(resolved_cwd),
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=stdin, timeout=exec_timeout_s)
            exit_code = int(proc.returncode or 0)
        except subprocess.TimeoutExpired as exc:
            _kill_process_group(proc)
            try:
                out_tail, err_tail = proc.communicate(timeout=2.0)
            except Exception:
                out_tail, err_tail = "", ""
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            exit_code = 124
            raw_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            raw_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout = raw_out + (out_tail or "")
            stderr = raw_err + (err_tail or "") + f"\nETIMEDOUT: command timed out after {exec_timeout_s:g}s"
        except BaseException:
            _kill_process_group(proc)
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
            raise

        world_delta: dict[str, Any] = {}
        if self.track_world_delta:
            after_snap = self._snapshot_workspace_bytes()
            fs_changes: dict[str, Any] = {}
            bin_changes: dict[str, Any] = {}
            for path_key, after_bytes in after_snap.items():
                if before_snap.get(path_key) != after_bytes:
                    try:
                        text_val = after_bytes.decode("utf-8")
                        fs_changes[path_key] = text_val
                        if isinstance(self.parent_world, dict):
                            self.parent_world.setdefault("fs", {})[path_key] = text_val
                    except UnicodeDecodeError:
                        b64_val = base64.b64encode(after_bytes).decode("ascii")
                        bin_changes[path_key] = b64_val
                        if self.parent_binary_fs is not None:
                            self.parent_binary_fs.write_bytes(path_key, b64_val)
            for path_key in before_snap:
                if path_key not in after_snap:
                    fs_changes[path_key] = None
                    if isinstance(self.parent_world, dict) and isinstance(self.parent_world.get("fs"), dict):
                        self.parent_world["fs"].pop(path_key, None)
            if fs_changes:
                world_delta["fs"] = fs_changes
            if bin_changes:
                world_delta["fsBytes"] = bin_changes

        result = {
            "exitCode": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "handledBy": "host",
        }
        if world_delta:
            result["worldDelta"] = world_delta
        self.trace.append(
            {
                "operation": "proc.exec",
                "arguments": [copy.deepcopy(spec)],
                "result": copy.deepcopy(result),
            }
        )
        return result

    def execute(self, operation: str, args: Any) -> tuple[str, Any]:
        if operation != "proc.exec":
            return ("rejected", {"error": "UnsupportedOperation", "message": f"Unknown op {operation!r}"})
        try:
            spec = _unpack_single_arg(args)
            return ("fulfilled", self.exec(spec))
        except Exception as exc:
            return ("rejected", {"error": type(exc).__name__, "message": str(exc)})


# ===========================================================================
# 2. Live Stateful Database Host (`SqliteDbHost` — `db.query`, `db.exec`)
# ===========================================================================


class DbHostError(RuntimeError):
    """Structured database host error."""

    def __init__(self, error: str, code: str, message: str) -> None:
        self.error = error
        self.code = code
        self.message = message
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.error, "code": self.code, "message": self.message}


class DbConstraintError(DbHostError):
    """Raised when SQLite reports a constraint violation (UNIQUE/FK/NOT NULL/CHECK/PK)."""


_SQLITE_READ_ONLY_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_PRAGMA,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def _sqlite_readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    if action == sqlite3.SQLITE_PRAGMA:
        # Allow safe read-only metadata pragmas only
        pragma_name = (arg1 or "").lower()
        if pragma_name in ("table_info", "table_xinfo", "index_list", "index_info", "foreign_key_list", "database_list"):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action in _SQLITE_READ_ONLY_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _canonical_sql_value(val: Any) -> Any:
    if isinstance(val, (bytes, bytearray, memoryview)):
        return {"__bytes_b64__": base64.b64encode(bytes(val)).decode("ascii")}
    return val


def _canonical_row_sort_key(row: Any) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class SqliteDbHost:
    """Live stateful SQLite database host supporting `db.query` and `db.exec`."""

    def __init__(
        self,
        initial_db: dict[str, Any] | None = None,
        *,
        db_path: str | Path | None = None,
        foreign_keys: bool = True,
        fault_injector: FaultInjector | None = None,
    ) -> None:
        self._db_target = str(db_path) if db_path is not None else ":memory:"
        # isolation_level=None puts sqlite3 in native SQL transaction mode so explicit
        # BEGIN / COMMIT / ROLLBACK / SAVEPOINT statements behave authentically.
        self._conn = sqlite3.connect(self._db_target, isolation_level=None, check_same_thread=False)
        self._lock = threading.Lock()
        self.fault_injector = fault_injector
        self.trace: list[dict[str, Any]] = []

        if foreign_keys:
            self._conn.execute("PRAGMA foreign_keys = ON;")

        if isinstance(initial_db, dict):
            self._initialize_db(initial_db)

    def _initialize_db(self, init: dict[str, Any]) -> None:
        schema_sql = init.get("schema_sql") if "schema_sql" in init else init.get("schemaSql")
        if isinstance(schema_sql, str) and schema_sql.strip():
            self._conn.executescript(schema_sql)
        elif isinstance(schema_sql, list):
            for stmt in schema_sql:
                if str(stmt).strip():
                    self._conn.executescript(str(stmt))

        seed_sql = init.get("seed_sql") if "seed_sql" in init else init.get("seedSql")
        if isinstance(seed_sql, str) and seed_sql.strip():
            self._conn.executescript(seed_sql)
        elif isinstance(seed_sql, list):
            for stmt in seed_sql:
                if str(stmt).strip():
                    self._conn.executescript(str(stmt))

        tables = init.get("tables")
        if isinstance(tables, dict):
            for table_name, table_spec in tables.items():
                self._seed_table(str(table_name), table_spec)

    def _table_exists(self, table_name: str) -> bool:
        cur = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?;",
            (table_name,),
        )
        return cur.fetchone() is not None

    def _seed_table(self, table_name: str, table_spec: Any) -> None:
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table_name):
            raise ValueError(f"Invalid SQLite table name: {table_name!r}")

        columns: list[str]
        rows: list[list[Any]]
        if isinstance(table_spec, dict):
            columns = [str(c) for c in (table_spec.get("columns") or [])]
            rows = [list(r) for r in (table_spec.get("rows") or [])]
        elif isinstance(table_spec, list):
            if not table_spec:
                return
            if isinstance(table_spec[0], dict):
                columns = list(table_spec[0].keys())
                rows = [[r.get(c) for c in columns] for r in table_spec]
            else:
                raise ValueError(f"Unsupported table seed rows format for {table_name!r}")
        else:
            raise ValueError(f"Unsupported table seed spec for {table_name!r}")

        if not columns:
            return
        for col in columns:
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", col):
                raise ValueError(f"Invalid column name {col!r} for table {table_name!r}")

        if not self._table_exists(table_name):
            col_defs = ", ".join(f'"{c}"' for c in columns)
            self._conn.execute(f'CREATE TABLE "{table_name}" ({col_defs});')

        if rows:
            col_list = ", ".join(f'"{c}"' for c in columns)
            placeholders = ", ".join("?" for _ in columns)
            self._conn.executemany(
                f'INSERT INTO "{table_name}" ({col_list}) VALUES ({placeholders});',
                rows,
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteDbHost:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def in_transaction(self) -> bool:
        return bool(self._conn.in_transaction)

    def query(self, sql: str, params: list[Any] | dict[str, Any] | tuple[Any, ...] | None = None) -> dict[str, Any]:
        """Execute a read-only SELECT query and return `{columns, rows}`."""
        if not isinstance(sql, str) or not sql.strip():
            raise DbHostError("ValueError", "SQLITE_INVALID", "SQL query must be a non-empty string")
        with self._lock:
            self._conn.set_authorizer(_sqlite_readonly_authorizer)
            try:
                cur = self._conn.cursor()
                if params is None:
                    cur.execute(sql)
                else:
                    cur.execute(sql, params)
                columns = [desc[0] for desc in (cur.description or [])]
                rows = [[_canonical_sql_value(v) for v in row] for row in cur.fetchall()]
                result = {"columns": columns, "rows": rows}
                self.trace.append(
                    {
                        "operation": "db.query",
                        "arguments": [{"sql": sql, **({"params": copy.deepcopy(params)} if params is not None else {})}],
                        "result": copy.deepcopy(result),
                    }
                )
                return result
            except sqlite3.DatabaseError as exc:
                msg = str(exc)
                code = "SQLITE_AUTH" if "not authorized" in msg.lower() else "SQLITE_ERROR"
                raise DbHostError(type(exc).__name__, code, msg) from exc
            finally:
                self._conn.set_authorizer(None)

    def exec(self, sql: str, params: list[Any] | dict[str, Any] | tuple[Any, ...] | None = None) -> dict[str, Any]:
        """Execute a DDL/DML/transaction SQL statement and return `{changes, lastInsertRowid}`."""
        if not isinstance(sql, str) or not sql.strip():
            raise DbHostError("ValueError", "SQLITE_INVALID", "SQL statement must be a non-empty string")

        if self.fault_injector is not None:
            fault = self.fault_injector.check_db("db.exec", sql)
            if fault is not None:
                raise DbConstraintError(
                    str(fault.get("error", "IntegrityError")),
                    str(fault.get("code", "SQLITE_CONSTRAINT")),
                    str(fault.get("message", "Constraint failed (injected)")),
                )

        with self._lock:
            before_total = self._conn.total_changes
            cur = self._conn.cursor()
            try:
                if params is None:
                    # Allow single or multi-statement SQL, preserving explicit transactions.
                    # Note: executescript() implicitly commits pending transactions in Python sqlite3,
                    # so we use cur.execute() for single statements (preserving BEGIN/ROLLBACK!).
                    statements = _split_top_level_sql(sql)
                    if len(statements) <= 1:
                        cur.execute(sql)
                    else:
                        for stmt in statements:
                            cur.execute(stmt)
                else:
                    cur.execute(sql, params)
                changes = int(self._conn.total_changes - before_total)
                last_rowid = int(cur.lastrowid or 0)
                result = {"changes": changes, "lastInsertRowid": last_rowid}
                self.trace.append(
                    {
                        "operation": "db.exec",
                        "arguments": [{"sql": sql, **({"params": copy.deepcopy(params)} if params is not None else {})}],
                        "result": copy.deepcopy(result),
                    }
                )
                return result
            except sqlite3.IntegrityError as exc:
                raise DbConstraintError("IntegrityError", "SQLITE_CONSTRAINT", str(exc)) from exc
            except sqlite3.OperationalError as exc:
                raise DbHostError("OperationalError", getattr(exc,"sqlite_errorname","SQLITE_ERROR"), str(exc)) from exc
            except sqlite3.DatabaseError as exc:
                raise DbHostError(type(exc).__name__, "SQLITE_ERROR", str(exc)) from exc

    def execute(self, operation: str, args: Any) -> tuple[str, Any]:
        try:
            spec = _unpack_single_arg(args)
            sql = spec.get("sql")
            params = spec.get("params")
            if operation == "db.query":
                return ("fulfilled", self.query(str(sql or ""), params))
            if operation == "db.exec":
                return ("fulfilled", self.exec(str(sql or ""), params))
            return ("rejected", {"error": "UnsupportedOperation", "message": f"Unknown op {operation!r}"})
        except DbHostError as exc:
            return ("rejected", exc.to_dict())
        except Exception as exc:
            return ("rejected", {"error": type(exc).__name__, "message": str(exc)})

    def snapshot(
        self,
        *,
        sort_rows: bool = True,
        include_schema: bool = True,
    ) -> dict[str, Any]:
        """Return deterministic canonical table dump `{table_name: [row_dict, ...]}` plus `__schema__` DDL."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name ASC;"
            )
            tables = [row[0] for row in cur.fetchall()]
            out: dict[str, Any] = {}
            for table in tables:
                tcur = self._conn.execute(f'SELECT * FROM "{table}";')
                cols = [d[0] for d in (tcur.description or [])]
                row_dicts = [
                    {col: _canonical_sql_value(val) for col, val in zip(cols, r)}
                    for r in tcur.fetchall()
                ]
                if sort_rows:
                    row_dicts.sort(key=_canonical_row_sort_key)
                out[table] = row_dicts
            if include_schema:
                schema: dict[str, dict[str, str]] = {
                    "tables": {},
                    "indexes": {},
                    "triggers": {},
                    "views": {},
                }
                type_map = {
                    "table": "tables",
                    "index": "indexes",
                    "trigger": "triggers",
                    "view": "views",
                }
                scur = self._conn.execute(
                    "SELECT type, name, sql FROM sqlite_master "
                    "WHERE type IN ('table', 'index', 'trigger', 'view') "
                    "AND name NOT LIKE 'sqlite_%' "
                    "AND sql IS NOT NULL "
                    "ORDER BY type ASC, name ASC;"
                )
                for obj_type, obj_name, obj_sql in scur.fetchall():
                    bucket = type_map.get(str(obj_type))
                    if bucket is not None:
                        norm_sql = re.sub(r"\s+", " ", str(obj_sql)).strip()
                        schema[bucket][str(obj_name)] = norm_sql
                out["__schema__"] = schema
            return out


def _split_top_level_sql(sql: str) -> list[str]:
    """Split semicolon-delimited SQL statements outside quotes/comments."""
    stmts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single:
            buf.append(ch)
            if ch == "'" and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            buf.append(ch)
            if ch == '"' and nxt == '"':
                buf.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            buf.append(ch)
            buf.append(nxt)
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            buf.append(ch)
            buf.append(nxt)
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            candidate = "".join(buf) + ";"
            if sqlite3.complete_statement(candidate):
                stmt = "".join(buf).strip()
                if stmt:
                    stmts.append(stmt)
                buf = []
            else:
                buf.append(ch)
            i += 1
            continue
        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _values_semantically_equal(a: Any, b: Any, *, float_tol: float = 0.0) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if float_tol > 0.0:
            return abs(float(a) - float(b)) <= float_tol
        return float(a) == float(b)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_values_semantically_equal(a[k], b[k], float_tol=float_tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_semantically_equal(x, y, float_tol=float_tol) for x, y in zip(a, b))
    return a == b


def _normalize_db_schema_obj(schema: Any) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {"tables": {}, "indexes": {}, "triggers": {}, "views": {}}
    if not isinstance(schema, dict):
        return out
    for bucket in out:
        raw_map = schema.get(bucket)
        if isinstance(raw_map, dict):
            out[bucket] = {
                str(k): re.sub(r"\s+", " ", str(v)).strip()
                for k, v in raw_map.items()
                if v is not None
            }
    return out


def compare_db_snapshots(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    ignore_row_order: bool = True,
    float_tol: float = 0.0,
    check_schema: bool = True,
) -> dict[str, Any]:
    """Semantically grade an actual database table + schema snapshot against an expected snapshot."""
    diffs: list[dict[str, Any]] = []
    actual_tables = {k for k in actual.keys() if k != "__schema__"}
    expected_tables = {k for k in expected.keys() if k != "__schema__"}

    for missing in sorted(expected_tables - actual_tables):
        diffs.append({"table": missing, "reason": "missing_table"})
    for extra in sorted(actual_tables - expected_tables):
        diffs.append({"table": extra, "reason": "unexpected_table"})

    for table in sorted(actual_tables & expected_tables):
        a_rows = list(actual[table])
        e_rows = list(expected[table])
        if len(a_rows) != len(e_rows):
            diffs.append(
                {
                    "table": table,
                    "reason": "row_count_mismatch",
                    "actualCount": len(a_rows),
                    "expectedCount": len(e_rows),
                }
            )
            continue
        if ignore_row_order:
            a_sorted = sorted(a_rows, key=_canonical_row_sort_key)
            e_sorted = sorted(e_rows, key=_canonical_row_sort_key)
            pairs = list(zip(a_sorted, e_sorted))
        else:
            pairs = list(zip(a_rows, e_rows))

        for row_idx, (ar, er) in enumerate(pairs):
            if not _values_semantically_equal(ar, er, float_tol=float_tol):
                diffs.append(
                    {
                        "table": table,
                        "reason": "row_mismatch",
                        "rowIndex": row_idx,
                        "actual": ar,
                        "expected": er,
                    }
                )
                break

    if check_schema and "__schema__" in expected:
        if "__schema__" not in actual or not isinstance(actual.get("__schema__"), dict):
            diffs.append({"reason": "missing_schema"})
        else:
            act_schema = _normalize_db_schema_obj(actual.get("__schema__"))
            exp_schema = _normalize_db_schema_obj(expected.get("__schema__"))
            for bucket in ("tables", "indexes", "triggers", "views"):
                a_map = act_schema[bucket]
                e_map = exp_schema[bucket]
                for missing_obj in sorted(set(e_map) - set(a_map)):
                    diffs.append(
                        {
                            "reason": "missing_schema_object",
                            "category": bucket,
                            "name": missing_obj,
                            "expected": e_map[missing_obj],
                        }
                    )
                for extra_obj in sorted(set(a_map) - set(e_map)):
                    diffs.append(
                        {
                            "reason": "unexpected_schema_object",
                            "category": bucket,
                            "name": extra_obj,
                            "actual": a_map[extra_obj],
                        }
                    )
                for common_obj in sorted(set(a_map) & set(e_map)):
                    if a_map[common_obj] != e_map[common_obj]:
                        diffs.append(
                            {
                                "reason": "schema_ddl_mismatch",
                                "category": bucket,
                                "name": common_obj,
                                "actual": a_map[common_obj],
                                "expected": e_map[common_obj],
                            }
                        )

    return {"passed": len(diffs) == 0, "diffs": diffs}


# ===========================================================================
# 3. Deterministic Time & Randomness Host + C LD_PRELOAD Interposition Shim
# ===========================================================================


class DeterministicClockRngHost:
    """Deterministic virtual clock (`time.now`, `time.sleep`) & seeded CSPRNG (`rand.bytes`)."""

    def __init__(
        self,
        *,
        initial_epoch_ms: int = 1_700_000_000_000,
        tick_ms: int = 0,
        rng_seed: str | int | bytes = "tinker-default-seed",
        recorded_entropy_hex: str | None = None,
    ) -> None:
        if tick_ms < 0:
            raise ValueError("tick_ms must be >= 0")
        self._epoch_ms = int(initial_epoch_ms)
        self._tick_ms = int(tick_ms)
        if isinstance(rng_seed, bytes):
            self._seed_bytes = rng_seed
        else:
            self._seed_bytes = str(rng_seed).encode("utf-8")
        self._block_counter = 0
        self._recorded_entropy = recorded_entropy_hex is not None
        self._rng_buf = bytearray.fromhex(recorded_entropy_hex or "")
        self._lock = threading.Lock()
        self.trace: list[dict[str, Any]] = []

    @property
    def epoch_ms(self) -> int:
        return self._epoch_ms

    def time_now(self) -> dict[str, Any]:
        with self._lock:
            now_ms = self._epoch_ms
            self._epoch_ms += self._tick_ms
            result = {"epochMs": now_ms, "iso": _epoch_ms_to_iso(now_ms)}
            self.trace.append({"operation": "time.now", "arguments": [], "result": dict(result)})
            return result

    def time_sleep(self, ms: int) -> dict[str, Any]:
        sleep_ms = int(ms)
        if sleep_ms < 0:
            raise ValueError("time.sleep ms must be >= 0")
        with self._lock:
            self._epoch_ms += sleep_ms
            result = {
                "sleptMs": sleep_ms,
                "epochMs": self._epoch_ms,
                "iso": _epoch_ms_to_iso(self._epoch_ms),
            }
            self.trace.append({"operation": "time.sleep", "arguments": [{"ms": sleep_ms}], "result": dict(result)})
            return result

    def _next_stream_bytes_locked(self, n: int) -> bytes:
        if self._recorded_entropy and len(self._rng_buf) < n:
            raise ValueError("native entropy recording exhausted")
        while len(self._rng_buf) < n:
            h = hashlib.shake_256()
            h.update(b"tinker-det-csprng-v2:")
            h.update(self._seed_bytes)
            h.update(b":")
            h.update(self._block_counter.to_bytes(8, "big"))
            self._block_counter += 1
            self._rng_buf.extend(h.digest(64))
        out = bytes(self._rng_buf[:n])
        del self._rng_buf[:n]
        return out

    def rand_bytes(self, n: int, encoding: str = "hex") -> dict[str, Any]:
        count = int(n)
        if count < 0:
            raise ValueError("rand.bytes n must be >= 0")
        if encoding not in ("hex", "base64"):
            raise ValueError(f"Unsupported rand.bytes encoding {encoding!r}; expected 'hex' or 'base64'")
        with self._lock:
            raw = self._next_stream_bytes_locked(count)
            data = raw.hex() if encoding == "hex" else base64.b64encode(raw).decode("ascii")
            result = {"data": data}
            self.trace.append(
                {
                    "operation": "rand.bytes",
                    "arguments": [{"n": count, "encoding": encoding}],
                    "result": dict(result),
                }
            )
            return result

    def execute(self, operation: str, args: Any) -> tuple[str, Any]:
        try:
            if operation == "time.now":
                return ("fulfilled", self.time_now())
            if operation == "time.sleep":
                if isinstance(args, list) and len(args) == 1 and isinstance(args[0], (int, float)) and not isinstance(args[0], bool):
                    ms_val = int(args[0])
                else:
                    spec = _unpack_single_arg(args)
                    ms_val = int(spec["ms"])
                return ("fulfilled", self.time_sleep(ms_val))
            if operation == "rand.bytes":
                if isinstance(args, list) and len(args) >= 1 and isinstance(args[0], int) and not isinstance(args[0], bool):
                    count = int(args[0])
                    enc = str(args[1]) if len(args) >= 2 and isinstance(args[1], str) else "hex"
                else:
                    spec = _unpack_single_arg(args)
                    raw_n = spec.get("n")
                    if raw_n is None:
                        for alias in ("length", "size", "bytes", "count"):
                            if alias in spec and spec[alias] is not None:
                                raw_n = spec[alias]
                                break
                    if raw_n is None:
                        raise KeyError("n")
                    count = int(raw_n)
                    enc = str(spec.get("encoding", "hex"))
                return ("fulfilled", self.rand_bytes(count, enc))
            return ("rejected", {"error": "UnsupportedOperation", "message": f"Unknown op {operation!r}"})
        except Exception as exc:
            return ("rejected", {"error": type(exc).__name__, "message": str(exc)})


def det_shim_source_path() -> Path:
    return Path(__file__).resolve().parent / "shims" / "tinker_det_shim.c"


def compile_det_shim(
    output_path: str | Path | None = None,
    *,
    force: bool = False,
    compiler: str = "gcc",
) -> Path:
    """Compile `tinker_det_shim.c` into a cached `LD_PRELOAD` shared library (.so)."""
    src = det_shim_source_path()
    if not src.is_file():
        raise FileNotFoundError(f"Determinism shim C source not found: {src}")

    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    if output_path is None:
        cache_dir = Path(tempfile.gettempdir()) / "tinker_det_shim_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out = cache_dir / f"libtinker_det_shim_{src_hash}.so"
    else:
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

    if out.is_file() and not force:
        return out

    tmp_out = out.with_name(f".{out.name}.{os.getpid()}.tmp.so")
    cmd = [
        compiler,
        "-O2",
        "-Wall",
        "-Wextra",
        "-shared",
        "-fPIC",
        "-o",
        str(tmp_out),
        str(src),
        "-ldl",
        "-pthread",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if tmp_out.exists():
            tmp_out.unlink()
        raise RuntimeError(
            f"Failed to compile {src} with {' '.join(cmd)} (rc={proc.returncode}):\n{proc.stderr}"
        )
    os.replace(tmp_out, out)
    return out


def det_shim_env(
    so_path: str | Path,
    *,
    epoch_ms: int = 1_700_000_000_000,
    rng_seed: str = "tinker-default-seed",
    log_path: str | Path | None = None,
    tick_ms: int = 0,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess environment variables activating `tinker_det_shim.so` via `LD_PRELOAD`."""
    env = dict(os.environ if base_env is None else base_env)
    so_str = str(Path(so_path).resolve())
    prev_preload = env.get("LD_PRELOAD", "").strip()
    env["LD_PRELOAD"] = f"{so_str}:{prev_preload}" if prev_preload else so_str
    env["TINKER_FAKE_EPOCH_MS"] = str(int(epoch_ms))
    env["TINKER_CLOCK_TICK_MS"] = str(int(tick_ms))
    env["TINKER_RNG_SEED"] = str(rng_seed)
    if log_path is not None:
        env["TINKER_DET_LOG"] = str(Path(log_path).resolve())
    return env


def parse_det_shim_log(log_path: str | Path) -> list[dict[str, Any]]:
    """Parse chronological JSONL entries written by `tinker_det_shim.so`."""
    p = Path(log_path)
    if not p.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entries.append(json.loads(line))
    return entries


# ===========================================================================
# 4. Binary Files (`BinaryFsHost`) & Raw TCP Socket Fixture Proxy (`LoopbackTcpProxy`)
# ===========================================================================


class BinaryFsHost:
    """Binary filesystem host for `fs.readBytes` and `fs.writeBytes` with semantic snapshots."""

    def __init__(
        self,
        initial_files: dict[str, bytes] | None = None,
        *,
        initial_base64_files: dict[str, str] | None = None,
        root_dir: str | Path | None = None,
        fault_injector: FaultInjector | None = None,
    ) -> None:
        self._files: dict[str, bytes] = {}
        self.root_dir = Path(root_dir).resolve() if root_dir is not None else None
        self.fault_injector = fault_injector
        self.trace: list[dict[str, Any]] = []

        if self.root_dir is not None:
            self.root_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(self.root_dir.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(self.root_dir).as_posix()
                    self._files[_norm_rel_path(rel)] = p.read_bytes()

        for path, data in (initial_files or {}).items():
            norm = _norm_rel_path(path)
            raw = bytes(data)
            self._files[norm] = raw
            self._sync_to_disk(norm, raw)

        for path, b64 in (initial_base64_files or {}).items():
            norm = _norm_rel_path(path)
            raw = base64.b64decode(b64)
            self._files[norm] = raw
            self._sync_to_disk(norm, raw)

    def _sync_to_disk(self, norm: str, data: bytes | None) -> None:
        if self.root_dir is None:
            return
        disk = _resolve_within_dir(self.root_dir, norm)
        if data is None:
            if disk.exists():
                disk.unlink()
        else:
            disk.parent.mkdir(parents=True, exist_ok=True)
            disk.write_bytes(data)

    def read_bytes(self, path: str) -> dict[str, Any]:
        norm = _norm_rel_path(path)
        if self.fault_injector is not None:
            fault = self.fault_injector.check_fs("fs.readBytes", norm)
            if fault is not None:
                raise FaultInjectedError(fault)
        if self.root_dir is not None:
            disk = _resolve_within_dir(self.root_dir, norm)
            if disk.is_file():
                self._files[norm] = disk.read_bytes()
            else:
                self._files.pop(norm, None)
        if norm not in self._files:
            raise FileNotFoundError(f"ENOENT: no such file: '{path}'")
        raw = self._files[norm]
        result = {
            "base64": base64.b64encode(raw).decode("ascii"),
            "byteLength": len(raw),
            "sha256": _sha256_bytes(raw),
        }
        self.trace.append({"operation": "fs.readBytes", "arguments": [{"path": norm}], "result": dict(result)})
        return result

    def write_bytes(self, path: str, data: str | bytes) -> dict[str, Any]:
        norm = _norm_rel_path(path)
        if self.fault_injector is not None:
            fault = self.fault_injector.check_fs("fs.writeBytes", norm)
            if fault is not None:
                raise FaultInjectedError(fault)
        if isinstance(data, bytes):
            raw = data
            b64 = base64.b64encode(raw).decode("ascii")
        elif isinstance(data, str):
            raw = base64.b64decode(data)
            b64 = base64.b64encode(raw).decode("ascii")
        else:
            raise TypeError("write_bytes expects base64 str or bytes")
        self._files[norm] = raw
        self._sync_to_disk(norm, raw)
        result = {"byteLength": len(raw), "sha256": _sha256_bytes(raw)}
        self.trace.append(
            {
                "operation": "fs.writeBytes",
                "arguments": [{"path": norm, "base64": b64}],
                "result": dict(result),
            }
        )
        return result

    def delete(self, path: str) -> bool:
        norm = _norm_rel_path(path)
        existed = norm in self._files
        self._files.pop(norm, None)
        self._sync_to_disk(norm, None)
        return existed

    def execute(self, operation: str, args: Any) -> tuple[str, Any]:
        try:
            spec = _unpack_single_arg(args)
            if operation == "fs.readBytes":
                return ("fulfilled", self.read_bytes(str(spec["path"])))
            if operation == "fs.writeBytes":
                return ("fulfilled", self.write_bytes(str(spec["path"]), spec["base64"]))
            return ("rejected", {"error": "UnsupportedOperation", "message": f"Unknown op {operation!r}"})
        except FaultInjectedError as exc:
            return ("rejected", exc.to_dict())
        except FileNotFoundError as exc:
            return ("rejected", {"error": "FileNotFoundError", "code": "ENOENT", "message": str(exc)})
        except PermissionError as exc:
            return ("rejected", {"error": "PermissionError", "code": "EACCES", "message": str(exc)})
        except Exception as exc:
            return ("rejected", {"error": type(exc).__name__, "message": str(exc)})

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for path in sorted(self._files.keys()):
            raw = self._files[path]
            out[path] = {
                "base64": base64.b64encode(raw).decode("ascii"),
                "byteLength": len(raw),
                "sha256": _sha256_bytes(raw),
            }
        return out


def compare_binary_fs_snapshots(
    actual: dict[str, dict[str, Any] | bytes],
    expected: dict[str, dict[str, Any] | bytes],
) -> dict[str, Any]:
    """Semantically compare binary filesystem snapshots by normalized path and raw byte digest."""

    def _entry_digest(val: Any) -> tuple[int, str]:
        if isinstance(val, bytes):
            return (len(val), _sha256_bytes(val))
        if isinstance(val, dict):
            if "base64" in val:
                raw = base64.b64decode(str(val["base64"]))
                return (len(raw), _sha256_bytes(raw))
            if "sha256" in val and "byteLength" in val:
                return (int(val["byteLength"]), str(val["sha256"]))
        raise TypeError(f"Unsupported binary snapshot entry: {val!r}")

    norm_actual = {_norm_rel_path(k): _entry_digest(v) for k, v in actual.items()}
    norm_expected = {_norm_rel_path(k): _entry_digest(v) for k, v in expected.items()}
    diffs: list[dict[str, Any]] = []

    for missing in sorted(set(norm_expected) - set(norm_actual)):
        diffs.append({"path": missing, "reason": "missing_file"})
    for extra in sorted(set(norm_actual) - set(norm_expected)):
        diffs.append({"path": extra, "reason": "unexpected_file"})
    for path in sorted(set(norm_actual) & set(norm_expected)):
        if norm_actual[path] != norm_expected[path]:
            diffs.append(
                {
                    "path": path,
                    "reason": "content_mismatch",
                    "actual": {"byteLength": norm_actual[path][0], "sha256": norm_actual[path][1]},
                    "expected": {"byteLength": norm_expected[path][0], "sha256": norm_expected[path][1]},
                }
            )
    return {"passed": len(diffs) == 0, "diffs": diffs}


def _to_bytes(data: str | bytes, encoding: str = "utf-8") -> bytes:
    if isinstance(data, bytes):
        return data
    if encoding == "base64":
        return base64.b64decode(data)
    if encoding == "utf-8":
        return data.encode("utf-8")
    raise ValueError(f"Unsupported encoding {encoding!r}")


def _from_bytes(data: bytes, encoding: str = "utf-8") -> str:
    if encoding == "base64":
        return base64.b64encode(data).decode("ascii")
    if encoding == "utf-8":
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported encoding {encoding!r}")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        part = sock.recv(n - len(chunks))
        if not part:
            break
        chunks.extend(part)
    return bytes(chunks)


def _recv_until(sock: socket.socket, delim: bytes, max_bytes: int = 65536) -> bytes:
    buf = bytearray()
    while len(buf) < max_bytes:
        chunk = sock.recv(1)
        if not chunk:
            break
        buf.extend(chunk)
        if buf.endswith(delim):
            break
    return bytes(buf)


class LoopbackTcpProxy:
    """Real loopback (`127.0.0.1:0`) TCP wire-protocol fixture server + `net.*` host primitives.

    Supports:
      - ``protocol="line"``: newline-delimited text wire protocols (SMTP, Redis inline, custom).
      - ``protocol="length_prefixed"``: binary framed protocols (default 4-byte big-endian ``!I``).
      - ``protocol="raw"``: arbitrary chunked request/response exchanges.
      - Direct host primitives: ``net.connect``, ``net.write``, ``net.read``, ``net.close``.
    """

    def __init__(
        self,
        *,
        protocol: str = "line",
        exchanges: list[dict[str, Any]] | None = None,
        handler: Callable[[bytes, dict[str, Any]], bytes | None] | None = None,
        greeting: bytes | str | None = None,
        line_delimiter: bytes = b"\n",
        header_format: str = "!I",
        accept_timeout_s: float = 0.1,
        client_timeout_s: float = 2.0,
        fault_injector: FaultInjector | None = None,
    ) -> None:
        if protocol not in ("line", "length_prefixed", "raw"):
            raise ValueError(f"Unsupported protocol {protocol!r}")
        self.protocol = protocol
        self.exchanges = copy.deepcopy(exchanges or [])
        self.handler = handler
        self.greeting = _to_bytes(greeting) if greeting is not None else None
        self.line_delimiter = line_delimiter
        self.header_format = header_format
        self.header_size = struct.calcsize(header_format)
        self.accept_timeout_s = float(accept_timeout_s)
        self.client_timeout_s = float(client_timeout_s)
        self.fault_injector = fault_injector

        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._conns: dict[str, tuple[socket.socket, str, int]] = {}
        self._workers: dict[threading.Thread, socket.socket] = {}
        self._conn_seq = 0

        self.host = "127.0.0.1"
        self.port = 0
        self.transcript: list[dict[str, Any]] = []
        self.trace: list[dict[str, Any]] = []

    def start(self) -> tuple[str, int]:
        if self._server_sock is not None:
            return (self.host, self.port)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(16)
        srv.settimeout(self.accept_timeout_s)
        self._server_sock = srv
        self.host, self.port = srv.getsockname()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._serve_loop, name=f"LoopbackTcpProxy:{self.port}", daemon=True)
        self._thread.start()
        return (self.host, self.port)

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            for conn, _, _ in list(self._conns.values()):
                try:
                    conn.close()
                except OSError:
                    pass
            self._conns.clear()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            workers = list(self._workers.items())
        for worker, peer in workers:
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            worker.join(timeout=self.client_timeout_s + 0.1)
        self._thread = None

    close = stop

    def __enter__(self) -> LoopbackTcpProxy:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def _serve_loop(self) -> None:
        listener = self._server_sock
        if listener is None:
            return
        while not self._stop_event.is_set():
            try:
                conn, addr = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            worker = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                daemon=True,
            )
            with self._lock:
                self._workers[worker] = conn
            worker.start()

    def _match_exchange(self, req: bytes, step_idx: int) -> tuple[bytes | None, bool]:
        if self.handler is not None:
            state = {"step": step_idx, "protocol": self.protocol}
            resp = self.handler(req, state)
            return (resp, False)

        # Match scripted exchanges sequentially or by matcher
        candidates: list[dict[str, Any]] = []
        if 0 <= step_idx < len(self.exchanges):
            candidates.append(self.exchanges[step_idx])
        candidates.extend(self.exchanges)

        req_text = req.decode("utf-8", errors="replace")
        for ex in candidates:
            if "expect" in ex and ex["expect"] is not None:
                expected_bytes = _to_bytes(ex["expect"])
                if req != expected_bytes and req.rstrip(b"\r\n") != expected_bytes.rstrip(b"\r\n"):
                    continue
            if "expect_regex" in ex and ex["expect_regex"] is not None:
                if not re.search(str(ex["expect_regex"]), req_text):
                    continue
            send_val = ex.get("send")
            resp_bytes = _to_bytes(send_val) if send_val is not None else None
            return (resp_bytes, bool(ex.get("close_after", False)))
        return (None, True)

    def _handle_client(self, conn: socket.socket, addr: tuple[str, int]) -> None:
        conn.settimeout(self.client_timeout_s)
        try:
            if self.greeting is not None:
                conn.sendall(self.greeting)
                with self._lock:
                    self.transcript.append(
                        {"client": f"{addr[0]}:{addr[1]}", "event": "greeting", "sent": self.greeting}
                    )

            step = 0
            while not self._stop_event.is_set():
                try:
                    if self.protocol == "line":
                        req = _recv_until(conn, self.line_delimiter)
                        if not req:
                            break
                    elif self.protocol == "length_prefixed":
                        hdr = _recv_exact(conn, self.header_size)
                        if len(hdr) < self.header_size:
                            break
                        (payload_len,) = struct.unpack(self.header_format, hdr)
                        req = _recv_exact(conn, payload_len)
                        if len(req) < payload_len:
                            break
                    else:
                        req = conn.recv(65536)
                        if not req:
                            break
                except socket.timeout:
                    break
                except OSError:
                    break

                resp, close_after = self._match_exchange(req, step)
                step += 1

                if resp is not None:
                    if self.protocol == "length_prefixed":
                        wire_out = struct.pack(self.header_format, len(resp)) + resp
                    else:
                        wire_out = resp
                    conn.sendall(wire_out)

                with self._lock:
                    self.transcript.append(
                        {
                            "client": f"{addr[0]}:{addr[1]}",
                            "step": step - 1,
                            "received": req,
                            "sent": resp,
                        }
                    )
                if close_after:
                    break
        finally:
            try:
                conn.close()
            except OSError:
                pass

            with self._lock:
                self._workers.pop(threading.current_thread(), None)

    # ---- Direct host primitives: net.connect / net.write / net.read / net.close ----

    def net_connect(
        self,
        host: str | None = None,
        port: int | None = None,
        *,
        timeout_ms: int = 2000,
    ) -> dict[str, Any]:
        target_host = host or self.host
        target_port = int(self.port if port is None else port)
        if self.fault_injector is not None:
            fault = self.fault_injector.check_net("net.connect", {"host": target_host, "port": target_port})
            if fault is not None:
                raise FaultInjectedError(fault)

        sock = socket.create_connection((target_host, target_port), timeout=max(0.05, timeout_ms / 1000.0))
        with self._lock:
            self._conn_seq += 1
            conn_id = f"conn-{self._conn_seq}"
            self._conns[conn_id] = (sock, target_host, target_port)
        result = {"connId": conn_id, "host": target_host, "port": target_port}
        self.trace.append(
            {
                "operation": "net.connect",
                "arguments": [{"host": target_host, "port": target_port}],
                "result": dict(result),
            }
        )
        return result

    def _get_conn(self, conn_id: str) -> tuple[socket.socket, str, int]:
        with self._lock:
            entry = self._conns.get(conn_id)
        if entry is None:
            raise KeyError(f"Unknown or closed connection ID: {conn_id!r}")
        return entry

    def net_write(self, conn_id: str, data: str | bytes, *, encoding: str = "utf-8") -> dict[str, Any]:
        sock, host, port = self._get_conn(conn_id)
        if self.fault_injector is not None:
            fault = self.fault_injector.check_net("net.write", {"connId": conn_id, "host": host, "port": port})
            if fault is not None:
                raise FaultInjectedError(fault)
        payload = _to_bytes(data, encoding=encoding)
        sock.sendall(payload)
        result = {"bytesWritten": len(payload)}
        self.trace.append(
            {
                "operation": "net.write",
                "arguments": [{"connId": conn_id, "data": _from_bytes(payload, encoding), "encoding": encoding}],
                "result": dict(result),
            }
        )
        return result

    def net_read(
        self,
        conn_id: str,
        *,
        max_bytes: int = 4096,
        encoding: str = "utf-8",
        delimiter: str | bytes | None = None,
        exact_bytes: int | None = None,
        timeout_ms: int = 2000,
    ) -> dict[str, Any]:
        sock, host, port = self._get_conn(conn_id)
        if self.fault_injector is not None:
            fault = self.fault_injector.check_net("net.read", {"connId": conn_id, "host": host, "port": port})
            if fault is not None:
                raise FaultInjectedError(fault)

        sock.settimeout(max(0.05, timeout_ms / 1000.0))
        if exact_bytes is not None:
            raw = _recv_exact(sock, int(exact_bytes))
            eof = len(raw) < int(exact_bytes)
        elif delimiter is not None:
            delim_bytes = _to_bytes(delimiter)
            raw = _recv_until(sock, delim_bytes, max_bytes=int(max_bytes))
            eof = len(raw) == 0
        else:
            raw = sock.recv(int(max_bytes))
            eof = len(raw) == 0

        result = {
            "data": _from_bytes(raw, encoding=encoding),
            "byteLength": len(raw),
            "eof": eof,
        }
        self.trace.append(
            {
                "operation": "net.read",
                "arguments": [{"connId": conn_id, "maxBytes": int(max_bytes), "encoding": encoding}],
                "result": dict(result),
            }
        )
        return result

    def net_close(self, conn_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._conns.pop(conn_id, None)
        if entry is None:
            raise KeyError(f"Unknown or already closed connection ID: {conn_id!r}")
        sock, _, _ = entry
        try:
            sock.close()
        except OSError:
            pass
        result = {"closed": True}
        self.trace.append({"operation": "net.close", "arguments": [{"connId": conn_id}], "result": dict(result)})
        return result

    def execute(self, operation: str, args: Any) -> tuple[str, Any]:
        try:
            spec = _unpack_single_arg(args)
            if operation == "net.connect":
                return (
                    "fulfilled",
                    self.net_connect(
                        host=spec.get("host"),
                        port=spec.get("port"),
                        timeout_ms=int(spec.get("timeoutMs", 2000)),
                    ),
                )
            if operation == "net.write":
                return (
                    "fulfilled",
                    self.net_write(
                        str(spec["connId"]),
                        spec["data"],
                        encoding=str(spec.get("encoding", "utf-8")),
                    ),
                )
            if operation == "net.read":
                return (
                    "fulfilled",
                    self.net_read(
                        str(spec["connId"]),
                        max_bytes=int(spec.get("maxBytes", 4096)),
                        encoding=str(spec.get("encoding", "utf-8")),
                        delimiter=spec.get("delimiter"),
                        exact_bytes=spec.get("exactBytes"),
                        timeout_ms=int(spec.get("timeoutMs", 2000)),
                    ),
                )
            if operation == "net.close":
                return ("fulfilled", self.net_close(str(spec["connId"])))
            return ("rejected", {"error": "UnsupportedOperation", "message": f"Unknown op {operation!r}"})
        except FaultInjectedError as exc:
            return ("rejected", exc.to_dict())
        except Exception as exc:
            return ("rejected", {"error": type(exc).__name__, "message": str(exc)})


__all__ = [
    "BinaryFsHost",
    "DbConstraintError",
    "DbHostError",
    "DeterministicClockRngHost",
    "EFFECTS_V2_OPERATIONS",
    "FaultInjectedError",
    "FaultInjector",
    "LoopbackTcpProxy",
    "ProcExecHost",
    "SqliteDbHost",
    "VALID_FAULT_KINDS",
    "build_fault_counterfactual_world",
    "compare_binary_fs_snapshots",
    "compare_db_snapshots",
    "compile_det_shim",
    "det_shim_env",
    "det_shim_source_path",
    "parse_det_shim_log",
]
