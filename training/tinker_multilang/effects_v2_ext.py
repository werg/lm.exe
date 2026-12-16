"""Environment & Capture v2 Extended Host Effects.

Self-contained implementation of 6 real-world OS, distributed, streaming,
networking, and full-stack host effect primitives with deterministic virtual
time/fault control, strict sandbox containment, and flat semantic snapshots:

1. ``PosixFsExtHost`` + ``parse_strace_posix_ext_events``
   Sandboxed POSIX filesystem metadata, permissions, symlinks (with escape
   rejection), atomic ``os.replace`` rename, real ``fcntl.flock`` locks, and a
   chronological ``strace -f`` log parser.
2. ``SignalDeadlineHost``
   Deterministic virtual clock, context deadlines, and step/time-scheduled
   POSIX signal injection for graceful cancellation & cleanup verification.
3. ``MessageQueueHost``
   In-process durable fixture broker with at-least-once delivery, visibility
   timeouts, producer ``dedupKey`` idempotency, consumer ``duplicateDelivery``
   chaos, and Dead-Letter Queue (DLQ) routing.
4. ``StreamingIoHost``
   Chunked file & pipe I/O (including NDJSON), WHATWG Server-Sent Events (SSE)
   ``event:/data:/id:`` framing, and bidirectional WebSocket message frames.
5. ``NetHttpExtHost``
   DNS fixture resolver (``A``/``AAAA``/``CNAME``/``TXT``, ``NXDOMAIN``,
   ``SERVFAIL``, SSRF private IPs), multi-hop HTTP redirect resolution with
   loop/max-redirect caps, RFC 6265 domain/path cookie jars, and deterministic
   TLS certificate fault injection.
6. ``FullStackSessionHost``
   Joint browser DOM tree + ``localStorage`` + live callback HTTP backend +
   SQLite database session with unified semantic snapshot & grading.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import errno
import fcntl
from html.parser import HTMLParser
import ipaddress
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
from typing import Any, Callable
from urllib.parse import parse_qs, urljoin, urlparse


__all__ = [
    "PosixFsExtHost",
    "parse_strace_posix_ext_events",
    "SignalDeadlineHost",
    "MessageQueueHost",
    "StreamingIoHost",
    "NetHttpExtHost",
    "FullStackSessionHost",
    "ExtendedHostRouter",
    "semantic_json_equal",
]


# ---------------------------------------------------------------------------
# Shared semantic helpers
# ---------------------------------------------------------------------------


def semantic_json_equal(actual: Any, expected: Any) -> bool:
    """Compare two values semantically, parsing JSON strings when both parse."""
    if isinstance(actual, str) and isinstance(expected, str):
        if actual == expected:
            return True
        try:
            return json.loads(actual) == json.loads(expected)
        except (ValueError, TypeError):
            return False
    if isinstance(actual, str) and not isinstance(expected, str):
        try:
            return json.loads(actual) == expected
        except (ValueError, TypeError):
            return False
    if not isinstance(actual, str) and isinstance(expected, str):
        try:
            return actual == json.loads(expected)
        except (ValueError, TypeError):
            return False
    return actual == expected


def _normalize_headers_lower(headers: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not headers:
        return out
    for k, v in headers.items():
        out[str(k).lower()] = v
    return out


def _parse_mode_octal(mode_octal: str | int) -> int:
    if isinstance(mode_octal, bool):
        raise ValueError(f"Invalid modeOctal: {mode_octal!r}")
    if isinstance(mode_octal, int):
        mode = mode_octal
    elif isinstance(mode_octal, str):
        s = mode_octal.strip()
        if not s:
            raise ValueError("Empty modeOctal")
        if s.startswith(("0o", "0O")):
            s = s[2:]
        if not re.fullmatch(r"[0-7]{1,4}", s):
            raise ValueError(f"Invalid octal mode string: {mode_octal!r}")
        mode = int(s, 8)
    else:
        raise ValueError(f"Unsupported modeOctal type: {type(mode_octal).__name__}")
    if mode < 0 or mode > 0o7777:
        raise ValueError(f"Octal mode out of range: {mode_octal!r}")
    return mode


def _format_mode_octal(mode_bits: int) -> str:
    return f"{stat.S_IMODE(mode_bits):04o}"


# ---------------------------------------------------------------------------
# 1. PosixFsExtHost + parse_strace_posix_ext_events
# ---------------------------------------------------------------------------


class PosixFsExtHost:
    """Sandboxed POSIX extended filesystem host (metadata, chmod, symlinks,
    atomic rename, and real ``fcntl.flock`` locks) with strict workspace
    containment.
    """

    def __init__(
        self,
        root_dir: str | Path | None = None,
        *,
        initial_files: dict[str, str | bytes] | None = None,
    ) -> None:
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if root_dir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="posix_fs_ext_")
            root_path = Path(self._tmpdir.name)
        else:
            root_path = Path(root_dir)
            root_path.mkdir(parents=True, exist_ok=True)
        self.root: Path = Path(os.path.realpath(str(root_path)))
        self._root_str: str = str(self.root)
        self._root_prefix: str = self._root_str.rstrip(os.sep) + os.sep
        self._lock_seq: int = 0
        self._locks: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

        if initial_files:
            for rel_path, content in initial_files.items():
                self.write_file(rel_path, content)

    def __enter__(self) -> PosixFsExtHost:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release all open file locks and clean up owned temp directory."""
        for handle_id in list(self._locks.keys()):
            try:
                self.unlock(handle_id)
            except OSError:
                pass
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def _is_within_root(self, candidate: str) -> bool:
        norm = os.path.normpath(candidate)
        return norm == self._root_str or norm.startswith(self._root_prefix)

    def _assert_existing_ancestors_within_root(self, candidate: Path) -> None:
        """Ensure the deepest existing ancestor resolves inside ``self.root``."""
        cur = candidate
        while True:
            if os.path.lexists(str(cur)):
                real = os.path.realpath(str(cur))
                if not self._is_within_root(real):
                    raise PermissionError(
                        f"Path escapes workspace via symlink ancestor: {candidate}"
                    )
                return
            parent = cur.parent
            if parent == cur:
                return
            cur = parent

    def _resolve_lexical(self, raw_path: str, *, allow_root: bool = False) -> Path:
        if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
            raise ValueError(f"Invalid path: {raw_path!r}")
        if os.path.isabs(raw_path):
            norm = os.path.normpath(raw_path)
        else:
            norm = os.path.normpath(os.path.join(self._root_str, raw_path))
        if not self._is_within_root(norm):
            raise PermissionError(f"Path escapes workspace root: {raw_path!r}")
        if not allow_root and norm == self._root_str:
            raise PermissionError(f"Operation not permitted on workspace root: {raw_path!r}")
        p = Path(norm)
        # Ensure parent directory chain doesn't traverse outside root via symlinks.
        self._assert_existing_ancestors_within_root(p.parent)
        return p

    def _resolve_followed(self, raw_path: str, *, allow_root: bool = False) -> Path:
        p = self._resolve_lexical(raw_path, allow_root=allow_root)
        real = os.path.realpath(str(p))
        if not self._is_within_root(real):
            raise PermissionError(f"Resolved path escapes workspace root: {raw_path!r}")
        return Path(real)

    def _to_rel(self, abs_path: Path) -> str:
        s = os.path.normpath(str(abs_path))
        if s == self._root_str:
            return "."
        if s.startswith(self._root_prefix):
            return s[len(self._root_prefix) :]
        raise PermissionError(f"Path outside workspace: {abs_path}")

    def _record(self, operation: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        self.events.append({"operation": operation, "args": copy.deepcopy(args), "result": copy.deepcopy(result)})
        return result

    # Convenience helpers for real file I/O inside the sandbox
    def write_file(self, path: str, content: str | bytes) -> Path:
        target = self._resolve_followed(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
        return target

    def read_text(self, path: str) -> str:
        target = self._resolve_followed(path)
        return target.read_text(encoding="utf-8")

    # Core PosixFsExtHost operations
    def stat(self, path: str, *, follow_symlinks: bool = True) -> dict[str, Any]:
        lex_path = self._resolve_lexical(path, allow_root=True)
        args = {"path": path, "followSymlinks": bool(follow_symlinks)}
        try:
            lst = os.lstat(str(lex_path))
        except FileNotFoundError:
            return self._record(
                "fs.stat",
                args,
                {
                    "exists": False,
                    "isFile": False,
                    "isDir": False,
                    "isSymlink": False,
                    "size": 0,
                    "modeOctal": None,
                    "mtimeMs": None,
                },
            )

        is_link = stat.S_ISLNK(lst.st_mode)
        if not follow_symlinks:
            res: dict[str, Any] = {
                "exists": True,
                "isFile": stat.S_ISREG(lst.st_mode),
                "isDir": stat.S_ISDIR(lst.st_mode),
                "isSymlink": is_link,
                "size": int(lst.st_size),
                "modeOctal": _format_mode_octal(lst.st_mode),
                "mtimeMs": int(round(lst.st_mtime * 1000)),
            }
            if is_link:
                res["target"] = os.readlink(str(lex_path))
            return self._record("fs.stat", args, res)

        if is_link:
            real_target = os.path.realpath(str(lex_path))
            if not self._is_within_root(real_target):
                raise PermissionError(f"Symlink target escapes workspace root: {path!r}")
        try:
            st = os.stat(str(lex_path))
        except FileNotFoundError:
            # Broken symlink when following symlinks
            return self._record(
                "fs.stat",
                args,
                {
                    "exists": False,
                    "isFile": False,
                    "isDir": False,
                    "isSymlink": False,
                    "size": 0,
                    "modeOctal": None,
                    "mtimeMs": None,
                },
            )
        return self._record(
            "fs.stat",
            args,
            {
                "exists": True,
                "isFile": stat.S_ISREG(st.st_mode),
                "isDir": stat.S_ISDIR(st.st_mode),
                "isSymlink": False,
                "size": int(st.st_size),
                "modeOctal": _format_mode_octal(st.st_mode),
                "mtimeMs": int(round(st.st_mtime * 1000)),
            },
        )

    def chmod(self, path: str, mode_octal: str | int) -> dict[str, Any]:
        mode = _parse_mode_octal(mode_octal)
        target = self._resolve_followed(path)
        if not os.path.exists(str(target)):
            raise FileNotFoundError(f"Cannot chmod missing path: {path!r}")
        os.chmod(str(target), mode)
        actual_mode = _format_mode_octal(os.stat(str(target)).st_mode)
        return self._record(
            "fs.chmod",
            {"path": path, "modeOctal": _format_mode_octal(mode)},
            {"ok": True, "modeOctal": actual_mode},
        )

    def symlink(self, target: str, link_path: str) -> dict[str, Any]:
        if not isinstance(target, str) or not target or "\x00" in target:
            raise ValueError(f"Invalid symlink target: {target!r}")
        link_abs = self._resolve_lexical(link_path)
        # Validate symlink target cannot escape workspace (lexically or via existing symlinks).
        if os.path.isabs(target):
            candidate = os.path.normpath(target)
        else:
            candidate = os.path.normpath(os.path.join(str(link_abs.parent), target))
        if not self._is_within_root(candidate):
            raise PermissionError(
                f"Symlink target {target!r} from {link_path!r} escapes workspace root"
            )
        # Also verify realpath of candidate (or deepest existing ancestor) stays inside root.
        cand_path = Path(candidate)
        self._assert_existing_ancestors_within_root(cand_path)
        if os.path.lexists(candidate):
            real_cand = os.path.realpath(candidate)
            if not self._is_within_root(real_cand):
                raise PermissionError(
                    f"Symlink target {target!r} resolves outside workspace root"
                )
        link_abs.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, str(link_abs))
        return self._record(
            "fs.symlink",
            {"target": target, "linkPath": link_path},
            {"ok": True},
        )

    def rename(self, src: str, dst: str) -> dict[str, Any]:
        src_abs = self._resolve_lexical(src)
        dst_abs = self._resolve_lexical(dst)
        if not os.path.lexists(str(src_abs)):
            raise FileNotFoundError(f"Cannot rename missing path: {src!r}")
        dst_abs.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(src_abs), str(dst_abs))
        return self._record(
            "fs.rename",
            {"src": src, "dst": dst},
            {"ok": True},
        )

    def lock(
        self,
        path: str,
        *,
        mode: str = "exclusive",
        non_blocking: bool = True,
    ) -> dict[str, Any]:
        if mode not in ("shared", "exclusive"):
            raise ValueError(f"Invalid lock mode {mode!r}; expected 'shared' or 'exclusive'")
        abs_path = self._resolve_followed(path)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        rel_key = self._to_rel(abs_path)

        # Prevent single-threaded self-deadlock if caller requests blocking lock
        # on a file already locked incompatibly within this same PosixFsExtHost.
        if not non_blocking:
            for existing in self._locks.values():
                if existing["relPath"] == rel_key and (
                    mode == "exclusive" or existing["mode"] == "exclusive"
                ):
                    return self._record(
                        "fs.lock",
                        {"path": path, "mode": mode, "nonBlocking": False},
                        {"acquired": False, "handleId": None},
                    )

        flags = fcntl.LOCK_SH if mode == "shared" else fcntl.LOCK_EX
        if non_blocking:
            flags |= fcntl.LOCK_NB

        fd = os.open(str(abs_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, flags)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                return self._record(
                    "fs.lock",
                    {"path": path, "mode": mode, "nonBlocking": bool(non_blocking)},
                    {"acquired": False, "handleId": None},
                )
            raise

        self._lock_seq += 1
        handle_id = f"lock_{self._lock_seq}"
        self._locks[handle_id] = {
            "fd": fd,
            "path": str(abs_path),
            "relPath": rel_key,
            "mode": mode,
        }
        return self._record(
            "fs.lock",
            {"path": path, "mode": mode, "nonBlocking": bool(non_blocking)},
            {"acquired": True, "handleId": handle_id},
        )

    def unlock(self, handle_id: str) -> dict[str, Any]:
        rec = self._locks.pop(handle_id, None)
        if rec is None:
            return self._record("fs.unlock", {"handleId": handle_id}, {"ok": False})
        fd = rec["fd"]
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return self._record("fs.unlock", {"handleId": handle_id}, {"ok": True})

    def call(self, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        if operation == "fs.stat":
            return self.stat(
                p["path"],
                follow_symlinks=bool(p.get("followSymlinks", p.get("follow_symlinks", True))),
            )
        if operation == "fs.chmod":
            return self.chmod(p["path"], p["modeOctal"] if "modeOctal" in p else p["mode_octal"])
        if operation == "fs.symlink":
            return self.symlink(
                p["target"],
                p["linkPath"] if "linkPath" in p else p["link_path"],
            )
        if operation == "fs.rename":
            return self.rename(p["src"], p["dst"])
        if operation == "fs.lock":
            return self.lock(
                p["path"],
                mode=str(p.get("mode", "exclusive")),
                non_blocking=bool(p.get("nonBlocking", p.get("non_blocking", True))),
            )
        if operation == "fs.unlock":
            return self.unlock(p["handleId"] if "handleId" in p else p["handle_id"])
        if operation == "fs.writeText":
            text_val = (
                p["content"]
                if "content" in p
                else (p["data"] if "data" in p else p.get("text", ""))
            )
            self.write_file(p["path"], str(text_val))
            return self._record("fs.writeText", {"path": p["path"]}, {"ok": True})
        if operation == "fs.readText":
            content = self.read_text(p["path"])
            return self._record("fs.readText", {"path": p["path"]}, {"content": content})
        raise ValueError(f"Unknown PosixFsExtHost operation: {operation!r}")

    def snapshot(self) -> dict[str, Any]:
        """Return a deterministic flat semantic snapshot of files, symlinks, modes, and active locks."""
        entries: dict[str, dict[str, Any]] = {}
        for dirpath, dirnames, filenames in os.walk(str(self.root), followlinks=False):
            dirnames.sort()
            filenames.sort()
            for name in list(dirnames) + list(filenames):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, self._root_str).replace(os.sep, "/")
                lst = os.lstat(full)
                if stat.S_ISLNK(lst.st_mode):
                    entries[rel] = {
                        "type": "symlink",
                        "target": os.readlink(full),
                        "modeOctal": _format_mode_octal(lst.st_mode),
                    }
                elif stat.S_ISDIR(lst.st_mode):
                    entries[rel] = {
                        "type": "dir",
                        "modeOctal": _format_mode_octal(lst.st_mode),
                    }
                elif stat.S_ISREG(lst.st_mode):
                    raw = Path(full).read_bytes()
                    try:
                        text: str | None = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        text = None
                    entries[rel] = {
                        "type": "file",
                        "size": len(raw),
                        "modeOctal": _format_mode_octal(lst.st_mode),
                        "content": text,
                    }
        active_locks = [
            {"handleId": hid, "path": rec["relPath"], "mode": rec["mode"]}
            for hid, rec in sorted(self._locks.items())
        ]
        return {"entries": entries, "activeLocks": active_locks}


# ---------------------------------------------------------------------------
# strace parser for extended POSIX FS events
# ---------------------------------------------------------------------------


def _unescape_strace_str(raw: str) -> str:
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
        elif nxt in ('"', "\\", "'"):
            out.append(nxt)
            i += 2
        elif nxt == "x" and i + 3 < n and all(c in "0123456789abcdefABCDEF" for c in raw[i + 2 : i + 4]):
            out.append(chr(int(raw[i + 2 : i + 4], 16)))
            i += 4
        elif nxt in "01234567":
            j = i + 1
            while j < min(n, i + 4) and raw[j] in "01234567":
                j += 1
            out.append(chr(int(raw[i + 1 : j], 8)))
            i = j
        else:
            out.append(nxt)
            i += 2
    return "".join(out)


def _split_strace_args(arg_str: str) -> list[str]:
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


def _extract_quoted(arg: str) -> str | None:
    s = arg.strip()
    if not s.startswith('"'):
        return None
    if s.endswith('"...'):
        s = s[:-3]
    if len(s) >= 2 and s.endswith('"'):
        return _unescape_strace_str(s[1:-1])
    return None


def _parse_fd_token(tok: str) -> tuple[int | None, str | None]:
    s = tok.strip()
    hint_path: str | None = None
    if "<" in s and s.endswith(">"):
        fd_part, rest = s.split("<", 1)
        hint_path = rest[:-1]
    else:
        fd_part = s
    fd_part = fd_part.strip()
    fd_num = int(fd_part) if fd_part.isdigit() else None
    return fd_num, hint_path


_STRACE_PREFIX_RE = re.compile(
    r"^(?:(?:\[pid\s+(?P<bpid>\d+)\]|(?P<pid>\d+))\s+)?(?:(?P<ts>\d+(?:\.\d+)?)\s+)?(?P<body>.*)$"
)
_STRACE_UNFINISHED_RE = re.compile(r"^(?P<name>[a-zA-Z0-9_]+)\((?P<args>.*)\s+<unfinished \.\.\.>$")
_STRACE_RESUMED_RE = re.compile(
    r"^<\.\.\.\s+(?P<name>[a-zA-Z0-9_]+)\s+resumed>(?P<rest>.*)$"
)
_STRACE_CALL_RE = re.compile(
    r"^(?P<name>[a-zA-Z0-9_]+)\((?P<args>.*)\)\s+=\s+(?P<ret>-?\d+|0x[0-9a-fA-F]+|\?)(?P<tail>.*)$"
)


def parse_strace_posix_ext_events(
    strace_log_text: str,
    workspace_root: str | Path,
) -> list[dict[str, Any]]:
    """Parse ``strace -f`` output chronologically for extended POSIX FS syscalls.

    Extracts ``newfstatat``/``stat``/``lstat``/``fstatat64``,
    ``renameat2``/``renameat``/``rename``, ``symlinkat``/``symlink``,
    ``fchmodat``/``fchmodat2``/``chmod``, and ``flock`` events whose paths fall
    inside ``workspace_root``. Also tracks ``chdir``/``openat``/``close``/``dup``
    and ``<unfinished ...>`` / ``<... resumed>`` pairs to accurately resolve
    relative paths and file descriptors for ``flock``.
    """
    ws_root = os.path.normpath(str(workspace_root))
    ws_real = os.path.realpath(ws_root)
    ws_prefixes = {ws_root.rstrip("/") + "/", ws_real.rstrip("/") + "/"}
    ws_roots = {ws_root, ws_real}

    pid_cwd: dict[int, str] = {}
    pid_fds: dict[tuple[int, int], str] = {}
    pending: dict[tuple[int, str], tuple[float | None, str]] = {}
    events: list[dict[str, Any]] = []
    seq = 0

    def _resolve_abs(pid: int, dirfd_tok: str | None, raw_path: str) -> str | None:
        if not raw_path or "\x00" in raw_path:
            return None
        if raw_path.startswith("/"):
            return os.path.normpath(raw_path)
        base = pid_cwd.get(pid, ws_root)
        if dirfd_tok and dirfd_tok.strip() != "AT_FDCWD":
            fd_num, hint = _parse_fd_token(dirfd_tok)
            if fd_num is not None and (pid, fd_num) in pid_fds:
                base = pid_fds[(pid, fd_num)]
            elif hint:
                base = hint
        return os.path.normpath(os.path.join(base, raw_path))

    def _to_ws_rel(abs_path: str | None) -> str | None:
        if not abs_path:
            return None
        norm = os.path.normpath(abs_path)
        if norm in ws_roots:
            return "."
        for pref in ws_prefixes:
            if norm.startswith(pref):
                rel = norm[len(pref) :]
                return rel if rel else "."
        return None

    def _emit(
        operation: str,
        syscall: str,
        pid: int | None,
        ts: float | None,
        args: dict[str, Any],
    ) -> None:
        nonlocal seq
        seq += 1
        events.append(
            {
                "seq": seq,
                "pid": pid,
                "timestamp": ts,
                "syscall": syscall,
                "operation": operation,
                "args": args,
            }
        )

    def _handle_call(
        pid_opt: int | None,
        ts: float | None,
        name: str,
        arg_str: str,
        ret_str: str,
        tail: str,
    ) -> None:
        pid = pid_opt if pid_opt is not None else 0
        try:
            ret_val = int(ret_str, 0)
        except ValueError:
            return
        args = _split_strace_args(arg_str)

        # Maintain process cwd & fd table for relative paths and flock(fd, ...)
        if name == "chdir" and ret_val == 0 and args:
            p = _extract_quoted(args[0])
            if p:
                resolved = _resolve_abs(pid, None, p)
                if resolved:
                    pid_cwd[pid] = resolved
            return
        if name == "fchdir" and ret_val == 0 and args:
            fd_num, hint = _parse_fd_token(args[0])
            if fd_num is not None and (pid, fd_num) in pid_fds:
                pid_cwd[pid] = pid_fds[(pid, fd_num)]
            elif hint:
                pid_cwd[pid] = os.path.normpath(hint)
            return
        if name in ("open", "openat", "openat2") and ret_val >= 0:
            raw_p = _extract_quoted(args[0]) if name == "open" and args else (
                _extract_quoted(args[1]) if len(args) >= 2 else None
            )
            dirfd = None if name == "open" else (args[0] if args else None)
            if raw_p:
                resolved = _resolve_abs(pid, dirfd, raw_p)
                if resolved:
                    pid_fds[(pid, ret_val)] = resolved
            return
        if name in ("dup", "dup2", "dup3") and ret_val >= 0 and args:
            old_fd, hint = _parse_fd_token(args[0])
            if old_fd is not None and (pid, old_fd) in pid_fds:
                pid_fds[(pid, ret_val)] = pid_fds[(pid, old_fd)]
            elif hint:
                pid_fds[(pid, ret_val)] = os.path.normpath(hint)
            return
        if name == "close" and ret_val == 0 and args:
            fd_num, _ = _parse_fd_token(args[0])
            if fd_num is not None:
                pid_fds.pop((pid, fd_num), None)
            return
        if name in ("clone", "clone3", "fork", "vfork") and ret_val > 0:
            child = ret_val
            if pid in pid_cwd:
                pid_cwd[child] = pid_cwd[pid]
            for (p_owner, fd_num), path_val in list(pid_fds.items()):
                if p_owner == pid:
                    pid_fds[(child, fd_num)] = path_val
            return

        # Extended POSIX FS syscalls
        if name in ("newfstatat", "fstatat64", "stat", "lstat", "statx"):
            if name in ("stat", "lstat"):
                if not args:
                    return
                raw_p = _extract_quoted(args[0])
                abs_p = _resolve_abs(pid, None, raw_p) if raw_p else None
                follow = name != "lstat"
            else:
                if len(args) < 2:
                    return
                raw_p = _extract_quoted(args[1])
                abs_p = _resolve_abs(pid, args[0], raw_p) if raw_p else None
                flags_tok = args[3] if name == "newfstatat" and len(args) >= 4 else (
                    args[2] if name == "statx" and len(args) >= 3 else (
                        args[3] if len(args) >= 4 else ""
                    )
                )
                follow = "AT_SYMLINK_NOFOLLOW" not in flags_tok
            rel = _to_ws_rel(abs_p)
            if rel is None:
                return
            if ret_val == 0:
                _emit(
                    "fs.stat",
                    name,
                    pid_opt,
                    ts,
                    {"path": rel, "followSymlinks": follow, "exists": True},
                )
            elif "ENOENT" in tail:
                _emit(
                    "fs.stat",
                    name,
                    pid_opt,
                    ts,
                    {"path": rel, "followSymlinks": follow, "exists": False},
                )
            return

        if name in ("rename", "renameat", "renameat2") and ret_val == 0:
            if name == "rename":
                if len(args) < 2:
                    return
                src_raw, dst_raw = _extract_quoted(args[0]), _extract_quoted(args[1])
                src_abs = _resolve_abs(pid, None, src_raw) if src_raw else None
                dst_abs = _resolve_abs(pid, None, dst_raw) if dst_raw else None
            else:
                if len(args) < 4:
                    return
                src_raw, dst_raw = _extract_quoted(args[1]), _extract_quoted(args[3])
                src_abs = _resolve_abs(pid, args[0], src_raw) if src_raw else None
                dst_abs = _resolve_abs(pid, args[2], dst_raw) if dst_raw else None
            src_rel, dst_rel = _to_ws_rel(src_abs), _to_ws_rel(dst_abs)
            if src_rel is None and dst_rel is None:
                return
            ev_args: dict[str, Any] = {"src": src_rel or src_abs, "dst": dst_rel or dst_abs}
            if name == "renameat2" and len(args) >= 5 and args[4] not in ("0", ""):
                ev_args["flags"] = args[4]
            _emit("fs.rename", name, pid_opt, ts, ev_args)
            return

        if name in ("symlink", "symlinkat") and ret_val == 0:
            if name == "symlink":
                if len(args) < 2:
                    return
                target_raw, link_raw = _extract_quoted(args[0]), _extract_quoted(args[1])
                link_abs = _resolve_abs(pid, None, link_raw) if link_raw else None
            else:
                if len(args) < 3:
                    return
                target_raw, link_raw = _extract_quoted(args[0]), _extract_quoted(args[2])
                link_abs = _resolve_abs(pid, args[1], link_raw) if link_raw else None
            link_rel = _to_ws_rel(link_abs)
            if link_rel is None or target_raw is None:
                return
            _emit(
                "fs.symlink",
                name,
                pid_opt,
                ts,
                {"target": target_raw, "linkPath": link_rel},
            )
            return

        if name in ("chmod", "fchmodat", "fchmodat2") and ret_val == 0:
            if name == "chmod":
                if len(args) < 2:
                    return
                raw_p = _extract_quoted(args[0])
                abs_p = _resolve_abs(pid, None, raw_p) if raw_p else None
                mode_tok = args[1]
            else:
                if len(args) < 3:
                    return
                raw_p = _extract_quoted(args[1])
                abs_p = _resolve_abs(pid, args[0], raw_p) if raw_p else None
                mode_tok = args[2]
            rel = _to_ws_rel(abs_p)
            if rel is None:
                return
            try:
                mode_val = _parse_mode_octal(mode_tok)
                mode_str = _format_mode_octal(mode_val)
            except ValueError:
                mode_str = mode_tok
            _emit(
                "fs.chmod",
                name,
                pid_opt,
                ts,
                {"path": rel, "modeOctal": mode_str},
            )
            return

        if name == "flock" and len(args) >= 2:
            fd_num, hint = _parse_fd_token(args[0])
            abs_p = hint or (pid_fds.get((pid, fd_num)) if fd_num is not None else None)
            rel = _to_ws_rel(abs_p)
            if rel is None:
                return
            op_tok = args[1]
            if "LOCK_UN" in op_tok:
                if ret_val == 0:
                    _emit("fs.unlock", name, pid_opt, ts, {"path": rel})
                return
            mode = "shared" if "LOCK_SH" in op_tok else "exclusive"
            non_blocking = "LOCK_NB" in op_tok
            if ret_val == 0:
                acquired = True
            elif "EAGAIN" in tail or "EWOULDBLOCK" in tail:
                acquired = False
            else:
                return
            _emit(
                "fs.lock",
                name,
                pid_opt,
                ts,
                {
                    "path": rel,
                    "mode": mode,
                    "nonBlocking": non_blocking,
                    "acquired": acquired,
                },
            )

    for raw_line in strace_log_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("---", "+++")):
            continue
        m_pref = _STRACE_PREFIX_RE.match(line)
        if not m_pref:
            continue
        pid_s = m_pref.group("bpid") or m_pref.group("pid")
        pid_opt = int(pid_s) if pid_s else None
        ts_s = m_pref.group("ts")
        ts = float(ts_s) if ts_s else None
        body = m_pref.group("body").strip()
        if not body or body.startswith(("---", "+++")):
            continue

        pid_key = pid_opt if pid_opt is not None else 0
        m_unfin = _STRACE_UNFINISHED_RE.match(body)
        if m_unfin:
            pending[(pid_key, m_unfin.group("name"))] = (ts, m_unfin.group("args"))
            continue

        m_res = _STRACE_RESUMED_RE.match(body)
        if m_res:
            sc_name = m_res.group("name")
            prev = pending.pop((pid_key, sc_name), None)
            if prev is None:
                continue
            start_ts, start_args = prev
            body = f"{sc_name}({start_args}{m_res.group('rest')}"
            ts = start_ts if start_ts is not None else ts

        m_call = _STRACE_CALL_RE.match(body)
        if not m_call:
            continue
        _handle_call(
            pid_opt,
            ts,
            m_call.group("name"),
            m_call.group("args"),
            m_call.group("ret"),
            m_call.group("tail"),
        )

    if events and all(e["timestamp"] is not None for e in events):
        events.sort(key=lambda e: (e["timestamp"], e["seq"]))
    return events


# ---------------------------------------------------------------------------
# 2. SignalDeadlineHost
# ---------------------------------------------------------------------------


@dataclass
class _ScheduledSignal:
    signal: str
    at_step: int | None = None
    at_ms: int | None = None
    fired: bool = False


class SignalDeadlineHost:
    """Deterministic virtual timeline, context deadline, and POSIX signal scheduler."""

    VALID_SIGNALS = frozenset(
        {"SIGTERM", "SIGINT", "SIGHUP", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGALRM"}
    )

    def __init__(
        self,
        *,
        initial_time_ms: int = 0,
        step_duration_ms: int = 0,
        auto_advance_step_on_poll: bool = False,
    ) -> None:
        self.now_ms: int = int(initial_time_ms)
        self.step_count: int = 0
        self.step_duration_ms: int = int(step_duration_ms)
        self.auto_advance_step_on_poll: bool = bool(auto_advance_step_on_poll)

        self._deadlines: dict[str, dict[str, Any]] = {}
        self._registered_signals: list[str] = []
        self._scheduled_signals: list[_ScheduledSignal] = []
        self._pending_signals: list[dict[str, Any]] = []
        self._delivered_signals: list[dict[str, Any]] = []
        self._unhandled_signals: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def _record(self, operation: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        self.events.append(
            {
                "step": self.step_count,
                "nowMs": self.now_ms,
                "operation": operation,
                "args": copy.deepcopy(args),
                "result": copy.deepcopy(result),
            }
        )
        return result

    def schedule_signal(
        self,
        signal: str,
        *,
        at_step: int | None = None,
        at_ms: int | None = None,
    ) -> dict[str, Any]:
        sig = signal.upper()
        if sig not in self.VALID_SIGNALS:
            raise ValueError(f"Unsupported signal {signal!r}; valid: {sorted(self.VALID_SIGNALS)}")
        entry = _ScheduledSignal(signal=sig, at_step=at_step, at_ms=at_ms)
        self._scheduled_signals.append(entry)
        self._flush_due_signals()
        return {"signal": sig, "atStep": at_step, "atMs": at_ms}

    def _flush_due_signals(self) -> None:
        for entry in self._scheduled_signals:
            if entry.fired:
                continue
            step_due = entry.at_step is not None and self.step_count >= entry.at_step
            time_due = entry.at_ms is not None and self.now_ms >= entry.at_ms
            immediate = entry.at_step is None and entry.at_ms is None
            if step_due or time_due or immediate:
                entry.fired = True
                delivered_step = entry.at_step if step_due and entry.at_step is not None else self.step_count
                payload = {"signal": entry.signal, "atStep": delivered_step, "atMs": self.now_ms}
                if entry.signal in self._registered_signals:
                    self._pending_signals.append(payload)
                else:
                    self._unhandled_signals.append(payload)

    def advance_time(self, delta_ms: int) -> int:
        if delta_ms < 0:
            raise ValueError("delta_ms must be non-negative")
        self.now_ms += int(delta_ms)
        self._flush_due_signals()
        return self.now_ms

    def advance_step(self, steps: int = 1, *, delta_ms: int | None = None) -> int:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        for _ in range(int(steps)):
            self.step_count += 1
            if delta_ms is None and self.step_duration_ms > 0:
                self.now_ms += self.step_duration_ms
            self._flush_due_signals()
        if delta_ms is not None:
            if delta_ms < 0:
                raise ValueError("delta_ms must be non-negative")
            self.now_ms += int(delta_ms)
            self._flush_due_signals()
        return self.step_count

    def deadline(
        self,
        id: str,
        timeout_ms: int,
        *,
        cancel_on_signal: bool = False,
    ) -> dict[str, Any]:
        if timeout_ms < 0:
            raise ValueError("timeoutMs must be non-negative")
        deadline_ms = self.now_ms + int(timeout_ms)
        self._deadlines[id] = {
            "id": id,
            "createdAtMs": self.now_ms,
            "deadlineMs": deadline_ms,
            "cancelled": False,
            "reason": None,
            "cancelOnSignal": bool(cancel_on_signal),
        }
        return self._record(
            "ctx.deadline",
            {"id": id, "timeoutMs": int(timeout_ms)},
            {"deadlineMs": deadline_ms},
        )

    def cancel(self, id: str, *, reason: str = "cancelled") -> dict[str, Any]:
        ctx = self._deadlines.get(id)
        if ctx is None:
            raise KeyError(f"Unknown context id: {id!r}")
        ctx["cancelled"] = True
        ctx["reason"] = reason
        return self._record("ctx.cancel", {"id": id, "reason": reason}, {"ok": True})

    def check(self, id: str) -> dict[str, Any]:
        self._flush_due_signals()
        ctx = self._deadlines.get(id)
        if ctx is None:
            raise KeyError(f"Unknown context id: {id!r}")
        remaining = max(0, int(ctx["deadlineMs"]) - self.now_ms)
        cancelled = bool(ctx["cancelled"])
        reason: str | None = ctx["reason"]
        if cancelled:
            remaining = 0
        elif self.now_ms >= int(ctx["deadlineMs"]):
            cancelled = True
            reason = "deadline_exceeded"
            remaining = 0
        elif ctx.get("cancelOnSignal"):
            sig_ev = (
                self._pending_signals[0]
                if self._pending_signals
                else (self._delivered_signals[-1] if self._delivered_signals else None)
            )
            if sig_ev is not None:
                cancelled = True
                reason = f"signal:{sig_ev['signal']}"
                remaining = 0
        return self._record(
            "ctx.check",
            {"id": id},
            {"cancelled": cancelled, "reason": reason, "remainingMs": remaining},
        )

    def on_signal(self, signals: list[str]) -> dict[str, Any]:
        for sig in signals:
            s = sig.upper()
            if s not in self.VALID_SIGNALS:
                raise ValueError(f"Unsupported signal {sig!r}")
            if s not in self._registered_signals:
                self._registered_signals.append(s)
        # Re-check any already-fired unhandled signals that just got registered? No,
        # only future due signals are caught once registered; flush any due right now.
        self._flush_due_signals()
        return self._record(
            "proc.onSignal",
            {"signals": [s.upper() for s in signals]},
            {"registered": list(self._registered_signals)},
        )

    def poll_signal(self) -> dict[str, Any]:
        if self.auto_advance_step_on_poll:
            self.advance_step(1)
        else:
            self._flush_due_signals()
        if self._pending_signals:
            ev = self._pending_signals.pop(0)
            self._delivered_signals.append(ev)
            return self._record(
                "proc.pollSignal",
                {},
                {"signal": ev["signal"], "atStep": int(ev["atStep"])},
            )
        return self._record(
            "proc.pollSignal",
            {},
            {"signal": None, "atStep": self.step_count},
        )

    def call(self, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        if operation == "ctx.deadline":
            return self.deadline(
                p["id"],
                int(p["timeoutMs"] if "timeoutMs" in p else p["timeout_ms"]),
                cancel_on_signal=bool(p.get("cancelOnSignal", p.get("cancel_on_signal", False))),
            )
        if operation == "ctx.check":
            return self.check(p["id"])
        if operation == "ctx.cancel":
            return self.cancel(p["id"], reason=str(p.get("reason", "cancelled")))
        if operation == "proc.onSignal":
            return self.on_signal(list(p.get("signals", [])))
        if operation == "proc.pollSignal":
            return self.poll_signal()
        raise ValueError(f"Unknown SignalDeadlineHost operation: {operation!r}")

    def snapshot(self) -> dict[str, Any]:
        return {
            "nowMs": self.now_ms,
            "stepCount": self.step_count,
            "registeredSignals": list(self._registered_signals),
            "pendingSignals": copy.deepcopy(self._pending_signals),
            "deliveredSignals": copy.deepcopy(self._delivered_signals),
            "unhandledSignals": copy.deepcopy(self._unhandled_signals),
            "deadlines": copy.deepcopy(self._deadlines),
        }


# ---------------------------------------------------------------------------
# 3. MessageQueueHost
# ---------------------------------------------------------------------------


@dataclass
class _MqMessage:
    message_id: str
    topic: str
    body: Any
    headers: dict[str, Any] = field(default_factory=dict)
    dedup_key: str | None = None
    attempts: int = 0
    duplicated: bool = False


class MessageQueueHost:
    """In-process durable fixture message broker with at-least-once delivery,
    visibility timeouts, producer ``dedupKey`` idempotency, consumer
    ``duplicateDelivery`` chaos, and Dead-Letter Queue (DLQ) routing.
    """

    def __init__(
        self,
        *,
        max_attempts: int = 3,
        visibility_timeout_ms: int = 30_000,
        duplicate_delivery: bool = False,
        initial_time_ms: int = 0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts: int = int(max_attempts)
        self.visibility_timeout_ms: int = int(visibility_timeout_ms)
        self.duplicate_delivery: bool = bool(duplicate_delivery)
        self.now_ms: int = int(initial_time_ms)

        self._msg_seq: int = 0
        self._rcpt_seq: int = 0
        self._topics: dict[str, list[_MqMessage]] = {}
        self._dedup_index: dict[tuple[str, str], str] = {}
        self._in_flight: dict[str, dict[str, Any]] = {}
        self._acked_by_id: dict[str, dict[str, Any]] = {}
        self._dlq: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def _record(self, operation: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        self.events.append({"operation": operation, "args": copy.deepcopy(args), "result": copy.deepcopy(result)})
        return result

    def advance_time(self, delta_ms: int) -> int:
        if delta_ms < 0:
            raise ValueError("delta_ms must be non-negative")
        self.now_ms += int(delta_ms)
        self._sweep_visibility_timeouts()
        return self.now_ms

    def _sweep_visibility_timeouts(self, topic: str | None = None) -> None:
        expired_handles: list[str] = []
        for rh, entry in self._in_flight.items():
            if topic is not None and entry["message"].topic != topic:
                continue
            if self.now_ms >= entry["visibleAtMs"]:
                expired_handles.append(rh)
        for rh in expired_handles:
            entry = self._in_flight.pop(rh)
            msg: _MqMessage = entry["message"]
            if msg.message_id in self._acked_by_id:
                continue
            if msg.attempts >= self.max_attempts:
                self._move_to_dlq(msg, reason="visibility_timeout_max_attempts")
            else:
                self._topics.setdefault(msg.topic, []).append(msg)

    def _move_to_dlq(self, msg: _MqMessage, *, reason: str | None) -> None:
        self._dlq.append(
            {
                "messageId": msg.message_id,
                "topic": msg.topic,
                "body": copy.deepcopy(msg.body),
                "headers": copy.deepcopy(msg.headers),
                "attempts": msg.attempts,
                "reason": reason,
            }
        )

    def publish(
        self,
        topic: str,
        body: Any,
        *,
        headers: dict[str, Any] | None = None,
        dedup_key: str | None = None,
    ) -> dict[str, Any]:
        if not topic:
            raise ValueError("topic must be non-empty")
        if dedup_key is not None:
            existing_id = self._dedup_index.get((topic, dedup_key))
            if existing_id is not None:
                return self._record(
                    "mq.publish",
                    {"topic": topic, "body": body, "headers": headers or {}, "dedupKey": dedup_key},
                    {"messageId": existing_id},
                )
        self._msg_seq += 1
        msg_id = f"msg_{self._msg_seq}"
        msg = _MqMessage(
            message_id=msg_id,
            topic=topic,
            body=copy.deepcopy(body),
            headers=copy.deepcopy(headers or {}),
            dedup_key=dedup_key,
        )
        self._topics.setdefault(topic, []).append(msg)
        if dedup_key is not None:
            self._dedup_index[(topic, dedup_key)] = msg_id
        return self._record(
            "mq.publish",
            {"topic": topic, "body": body, "headers": headers or {}, "dedupKey": dedup_key},
            {"messageId": msg_id},
        )

    def recv(self, topic: str, *, max_messages: int = 1) -> dict[str, Any]:
        if max_messages < 1:
            raise ValueError("maxMessages must be >= 1")
        self._sweep_visibility_timeouts(topic=topic)
        queue = self._topics.setdefault(topic, [])
        delivered: list[dict[str, Any]] = []
        while queue and len(delivered) < max_messages:
            msg = queue.pop(0)
            msg.attempts += 1
            self._rcpt_seq += 1
            rh = f"rcpt_{self._rcpt_seq}"
            self._in_flight[rh] = {
                "receiptHandle": rh,
                "message": msg,
                "attempt": msg.attempts,
                "visibleAtMs": self.now_ms + self.visibility_timeout_ms,
            }
            delivered.append(
                {
                    "messageId": msg.message_id,
                    "receiptHandle": rh,
                    "body": copy.deepcopy(msg.body),
                    "headers": copy.deepcopy(msg.headers),
                    "attempt": msg.attempts,
                }
            )
            # Chaos: at-least-once duplicate delivery of the same messageId
            if self.duplicate_delivery and not msg.duplicated:
                msg.duplicated = True
                dup = _MqMessage(
                    message_id=msg.message_id,
                    topic=msg.topic,
                    body=copy.deepcopy(msg.body),
                    headers=copy.deepcopy(msg.headers),
                    dedup_key=msg.dedup_key,
                    attempts=msg.attempts,
                    duplicated=True,
                )
                queue.insert(0, dup)
        return self._record(
            "mq.recv",
            {"topic": topic, "maxMessages": int(max_messages)},
            {"messages": delivered},
        )

    def ack(self, receipt_handle: str) -> dict[str, Any]:
        self._sweep_visibility_timeouts()
        entry = self._in_flight.pop(receipt_handle, None)
        if entry is None:
            return self._record("mq.ack", {"receiptHandle": receipt_handle}, {"ok": False})
        msg: _MqMessage = entry["message"]
        existing = self._acked_by_id.get(msg.message_id)
        if existing is None:
            self._acked_by_id[msg.message_id] = {
                "messageId": msg.message_id,
                "topic": msg.topic,
                "body": copy.deepcopy(msg.body),
                "headers": copy.deepcopy(msg.headers),
                "attempts": entry["attempt"],
                "ackCount": 1,
            }
        else:
            existing["ackCount"] += 1
            existing["attempts"] = max(existing["attempts"], entry["attempt"])
        return self._record("mq.ack", {"receiptHandle": receipt_handle}, {"ok": True})

    def nack(
        self,
        receipt_handle: str,
        *,
        requeue: bool = True,
        reason: str | None = None,
    ) -> dict[str, Any]:
        self._sweep_visibility_timeouts()
        entry = self._in_flight.pop(receipt_handle, None)
        if entry is None:
            return self._record(
                "mq.nack",
                {"receiptHandle": receipt_handle, "requeue": bool(requeue), "reason": reason},
                {"ok": False, "movedToDlq": False},
            )
        msg: _MqMessage = entry["message"]
        if (not requeue) or (msg.attempts >= self.max_attempts):
            self._move_to_dlq(msg, reason=reason or ("no_requeue" if not requeue else "max_attempts_exceeded"))
            return self._record(
                "mq.nack",
                {"receiptHandle": receipt_handle, "requeue": bool(requeue), "reason": reason},
                {"ok": True, "movedToDlq": True},
            )
        self._topics.setdefault(msg.topic, []).append(msg)
        return self._record(
            "mq.nack",
            {"receiptHandle": receipt_handle, "requeue": bool(requeue), "reason": reason},
            {"ok": True, "movedToDlq": False},
        )

    def call(self, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        if operation == "mq.publish":
            return self.publish(
                p["topic"],
                p.get("body"),
                headers=p.get("headers"),
                dedup_key=p.get("dedupKey", p.get("dedup_key")),
            )
        if operation == "mq.recv":
            return self.recv(
                p["topic"],
                max_messages=int(p.get("maxMessages", p.get("max_messages", 1))),
            )
        if operation == "mq.ack":
            return self.ack(p["receiptHandle"] if "receiptHandle" in p else p["receipt_handle"])
        if operation == "mq.nack":
            return self.nack(
                p["receiptHandle"] if "receiptHandle" in p else p["receipt_handle"],
                requeue=bool(p.get("requeue", True)),
                reason=p.get("reason"),
            )
        raise ValueError(f"Unknown MessageQueueHost operation: {operation!r}")

    def snapshot(self) -> dict[str, Any]:
        """Semantic snapshot of topics, in-flight deliveries, acked messages, and DLQ."""
        self._sweep_visibility_timeouts()
        topics_snap: dict[str, list[dict[str, Any]]] = {}
        for topic, msgs in sorted(self._topics.items()):
            topics_snap[topic] = [
                {
                    "messageId": m.message_id,
                    "body": copy.deepcopy(m.body),
                    "headers": copy.deepcopy(m.headers),
                    "attempts": m.attempts,
                }
                for m in msgs
            ]
        in_flight_snap = [
            {
                "receiptHandle": rh,
                "messageId": entry["message"].message_id,
                "topic": entry["message"].topic,
                "attempt": entry["attempt"],
                "visibleAtMs": entry["visibleAtMs"],
            }
            for rh, entry in sorted(self._in_flight.items())
        ]
        return {
            "topics": topics_snap,
            "inFlight": in_flight_snap,
            "acked": copy.deepcopy(list(self._acked_by_id.values())),
            "dlq": copy.deepcopy(self._dlq),
        }


# ---------------------------------------------------------------------------
# 4. StreamingIoHost
# ---------------------------------------------------------------------------


def _parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    """Parse WHATWG Server-Sent Events wire text into structured event dicts."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    events: list[dict[str, Any]] = []
    event_type: str | None = None
    data_lines: list[str] = []
    last_event_id: str | None = None
    has_data = False

    def _dispatch() -> None:
        nonlocal event_type, data_lines, has_data
        if has_data:
            ev: dict[str, Any] = {
                "eventType": event_type if event_type else "message",
                "data": "\n".join(data_lines),
            }
            if last_event_id is not None:
                ev["eventId"] = last_event_id
            events.append(ev)
        event_type = None
        data_lines = []
        has_data = False

    for line in normalized.split("\n"):
        if line == "":
            _dispatch()
            continue
        if line.startswith(":"):
            # SSE comment / keep-alive heartbeat
            continue
        if ":" in line:
            field_name, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field_name, value = line, ""
        if field_name == "event":
            event_type = value
        elif field_name == "data":
            data_lines.append(value)
            has_data = True
        elif field_name == "id":
            if "\x00" not in value:
                last_event_id = value
        elif field_name == "retry":
            pass
    # Flush any final buffered event if fixture omitted trailing blank line
    _dispatch()
    return events


def _take_utf8_chunk(buf: bytes, max_bytes: int) -> tuple[str, int]:
    """Decode up to ``max_bytes`` from ``buf`` without splitting multi-byte UTF-8 chars."""
    if not buf or max_bytes <= 0:
        return "", 0
    end = min(len(buf), max_bytes)
    while end > 0:
        try:
            return buf[:end].decode("utf-8"), end
        except UnicodeDecodeError:
            end -= 1
    # Fallback if raw non-UTF-8 byte encountered at position 0
    return buf[:1].decode("utf-8", errors="replace"), 1


class StreamingIoHost:
    """Chunked file, pipe, WHATWG SSE (``http_sse``), and bidirectional WebSocket
    (``ws``) streaming host.
    """

    VALID_KINDS = frozenset({"file", "http_sse", "ws", "pipe"})

    def __init__(
        self,
        *,
        root_dir: str | Path | None = None,
        files: dict[str, str | bytes] | None = None,
        sse_streams: dict[str, str] | None = None,
        ws_streams: dict[str, list[str]] | None = None,
        ws_handlers: dict[str, Callable[[str], str | list[str] | None]] | None = None,
        pipes: dict[str, str | bytes] | None = None,
    ) -> None:
        self._root: Path | None = Path(os.path.realpath(str(root_dir))) if root_dir is not None else None
        self._mem_files: dict[str, bytearray] = {}
        for k, v in (files or {}).items():
            raw = v.encode("utf-8") if isinstance(v, str) else bytes(v)
            if self._root is not None:
                p = self._resolve_file_path(k)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(raw)
            else:
                self._mem_files[k] = bytearray(raw)

        self._sse_streams: dict[str, str] = dict(sse_streams or {})
        self._ws_initial: dict[str, list[str]] = {k: list(v) for k, v in (ws_streams or {}).items()}
        self._ws_handlers: dict[str, Callable[[str], str | list[str] | None]] = dict(ws_handlers or {})
        self._pipes: dict[str, bytearray] = {
            k: bytearray(v.encode("utf-8") if isinstance(v, str) else bytes(v))
            for k, v in (pipes or {}).items()
        }

        self._seq: int = 0
        self._streams: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

    def _resolve_file_path(self, rel_path: str) -> Path:
        assert self._root is not None
        if not rel_path or "\x00" in rel_path:
            raise ValueError(f"Invalid file stream path: {rel_path!r}")
        root_str = str(self._root)
        prefix = root_str.rstrip(os.sep) + os.sep
        norm = os.path.normpath(
            rel_path if os.path.isabs(rel_path) else os.path.join(root_str, rel_path)
        )
        if not (norm == root_str or norm.startswith(prefix)):
            raise PermissionError(f"Stream file path escapes workspace: {rel_path!r}")
        real = os.path.realpath(norm)
        if not (real == root_str or real.startswith(prefix)):
            raise PermissionError(f"Stream file path resolves outside workspace: {rel_path!r}")
        return Path(norm)

    def _record(self, operation: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        self.events.append({"operation": operation, "args": copy.deepcopy(args), "result": copy.deepcopy(result)})
        return result

    def open(
        self,
        kind: str,
        target: str,
        *,
        chunk_size: int = 1024,
    ) -> dict[str, Any]:
        if kind not in self.VALID_KINDS:
            raise ValueError(f"Invalid stream kind {kind!r}; expected one of {sorted(self.VALID_KINDS)}")
        if chunk_size < 1:
            raise ValueError("chunkSize must be >= 1")

        self._seq += 1
        stream_id = f"stream_{self._seq}"
        state: dict[str, Any] = {
            "streamId": stream_id,
            "kind": kind,
            "target": target,
            "chunkSize": int(chunk_size),
            "closed": False,
            "totalBytesRead": 0,
            "totalBytesWritten": 0,
        }

        if kind == "file":
            if self._root is not None:
                path = self._resolve_file_path(target)
                state["filePath"] = path
            else:
                self._mem_files.setdefault(target, bytearray())
            state["readOffset"] = 0
        elif kind == "http_sse":
            if target not in self._sse_streams:
                raise KeyError(f"Unknown SSE target: {target!r}")
            state["sseEvents"] = _parse_sse_events(self._sse_streams[target])
            state["sseIndex"] = 0
        elif kind == "ws":
            state["wsInbox"] = list(self._ws_initial.get(target, []))
            state["wsOutbox"] = []
        elif kind == "pipe":
            self._pipes.setdefault(target, bytearray())

        self._streams[stream_id] = state
        return self._record(
            "stream.open",
            {"kind": kind, "target": target, "chunkSize": int(chunk_size)},
            {"streamId": stream_id},
        )

    def _get_open_stream(self, stream_id: str) -> dict[str, Any]:
        st = self._streams.get(stream_id)
        if st is None:
            raise KeyError(f"Unknown streamId: {stream_id!r}")
        if st["closed"]:
            raise ValueError(f"Stream already closed: {stream_id!r}")
        return st

    def read_chunk(self, stream_id: str, *, max_bytes: int | None = None) -> dict[str, Any]:
        st = self._get_open_stream(stream_id)
        limit = int(max_bytes) if max_bytes is not None else int(st["chunkSize"])
        if limit < 1:
            raise ValueError("maxBytes must be >= 1")
        kind = st["kind"]

        if kind == "http_sse":
            idx = st["sseIndex"]
            ev_list = st["sseEvents"]
            if idx >= len(ev_list):
                return self._record(
                    "stream.readChunk",
                    {"streamId": stream_id, "maxBytes": max_bytes},
                    {"data": "", "eof": True, "eventType": None, "eventId": None},
                )
            ev = ev_list[idx]
            st["sseIndex"] = idx + 1
            data_str = ev["data"]
            st["totalBytesRead"] += len(data_str.encode("utf-8"))
            res: dict[str, Any] = {
                "data": data_str,
                "eof": False,
                "eventType": ev["eventType"],
            }
            if "eventId" in ev:
                res["eventId"] = ev["eventId"]
            return self._record("stream.readChunk", {"streamId": stream_id, "maxBytes": max_bytes}, res)

        if kind == "ws":
            inbox: list[str] = st["wsInbox"]
            if not inbox:
                return self._record(
                    "stream.readChunk",
                    {"streamId": stream_id, "maxBytes": max_bytes},
                    {"data": "", "eof": True},
                )
            frame = inbox.pop(0)
            st["totalBytesRead"] += len(frame.encode("utf-8"))
            return self._record(
                "stream.readChunk",
                {"streamId": stream_id, "maxBytes": max_bytes},
                {"data": frame, "eof": False},
            )

        if kind == "file":
            if self._root is not None:
                path: Path = st["filePath"]
                raw = path.read_bytes() if path.is_file() else b""
            else:
                raw = bytes(self._mem_files.get(st["target"], b""))
            offset = st["readOffset"]
            remaining = raw[offset:]
            if not remaining:
                return self._record(
                    "stream.readChunk",
                    {"streamId": stream_id, "maxBytes": max_bytes},
                    {"data": "", "eof": True},
                )
            chunk_str, consumed = _take_utf8_chunk(remaining, limit)
            st["readOffset"] = offset + consumed
            st["totalBytesRead"] += consumed
            eof = st["readOffset"] >= len(raw)
            return self._record(
                "stream.readChunk",
                {"streamId": stream_id, "maxBytes": max_bytes},
                {"data": chunk_str, "eof": eof},
            )

        # kind == "pipe"
        pipe_buf = self._pipes.setdefault(st["target"], bytearray())
        if not pipe_buf:
            return self._record(
                "stream.readChunk",
                {"streamId": stream_id, "maxBytes": max_bytes},
                {"data": "", "eof": True},
            )
        chunk_str, consumed = _take_utf8_chunk(bytes(pipe_buf), limit)
        del pipe_buf[:consumed]
        st["totalBytesRead"] += consumed
        eof = len(pipe_buf) == 0
        return self._record(
            "stream.readChunk",
            {"streamId": stream_id, "maxBytes": max_bytes},
            {"data": chunk_str, "eof": eof},
        )

    def write_chunk(self, stream_id: str, data: str | bytes) -> dict[str, Any]:
        st = self._get_open_stream(stream_id)
        kind = st["kind"]
        if kind == "http_sse":
            raise ValueError("Cannot writeChunk to read-only http_sse stream")
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        text = data if isinstance(data, str) else raw.decode("utf-8", errors="replace")

        if kind == "file":
            if self._root is not None:
                path: Path = st["filePath"]
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("ab") as fh:
                    fh.write(raw)
            else:
                self._mem_files.setdefault(st["target"], bytearray()).extend(raw)
        elif kind == "pipe":
            self._pipes.setdefault(st["target"], bytearray()).extend(raw)
        elif kind == "ws":
            st["wsOutbox"].append(text)
            handler = self._ws_handlers.get(st["target"])
            if handler is not None:
                reply = handler(text)
                if isinstance(reply, str):
                    st["wsInbox"].append(reply)
                elif isinstance(reply, list):
                    st["wsInbox"].extend(str(item) for item in reply)

        st["totalBytesWritten"] += len(raw)
        return self._record(
            "stream.writeChunk",
            {"streamId": stream_id, "bytes": len(raw)},
            {"bytesWritten": len(raw)},
        )

    def close(self, stream_id: str) -> dict[str, Any]:
        st = self._streams.get(stream_id)
        if st is None:
            raise KeyError(f"Unknown streamId: {stream_id!r}")
        st["closed"] = True
        return self._record(
            "stream.close",
            {"streamId": stream_id},
            {
                "ok": True,
                "totalBytesRead": int(st["totalBytesRead"]),
                "totalBytesWritten": int(st["totalBytesWritten"]),
            },
        )

    def call(self, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        if operation == "stream.open":
            return self.open(
                p["kind"],
                p["target"],
                chunk_size=int(p.get("chunkSize", p.get("chunk_size", 1024))),
            )
        if operation == "stream.readChunk":
            return self.read_chunk(
                p["streamId"] if "streamId" in p else p["stream_id"],
                max_bytes=p.get("maxBytes", p.get("max_bytes")),
            )
        if operation == "stream.writeChunk":
            return self.write_chunk(
                p["streamId"] if "streamId" in p else p["stream_id"],
                p.get("data", ""),
            )
        if operation == "stream.close":
            return self.close(p["streamId"] if "streamId" in p else p["stream_id"])
        raise ValueError(f"Unknown StreamingIoHost operation: {operation!r}")

    def snapshot(self) -> dict[str, Any]:
        streams_snap: dict[str, Any] = {}
        for sid, st in sorted(self._streams.items()):
            entry: dict[str, Any] = {
                "kind": st["kind"],
                "target": st["target"],
                "closed": st["closed"],
                "totalBytesRead": st["totalBytesRead"],
                "totalBytesWritten": st["totalBytesWritten"],
            }
            if st["kind"] == "ws":
                entry["wsOutbox"] = list(st["wsOutbox"])
                entry["wsPendingInbox"] = list(st["wsInbox"])
            streams_snap[sid] = entry
        files_snap: dict[str, str] = {}
        if self._root is None:
            for k, v in sorted(self._mem_files.items()):
                files_snap[k] = bytes(v).decode("utf-8", errors="replace")
        return {"streams": streams_snap, "memFiles": files_snap}


# ---------------------------------------------------------------------------
# 5. NetHttpExtHost
# ---------------------------------------------------------------------------


@dataclass
class _Cookie:
    name: str
    value: str
    domain: str
    host_only: bool
    path: str
    secure: bool = False
    http_only: bool = False
    same_site: str | None = None


def _default_cookie_path(request_path: str) -> str:
    if not request_path or not request_path.startswith("/"):
        return "/"
    if request_path.count("/") <= 1:
        return "/"
    return request_path.rsplit("/", 1)[0] or "/"


def _domain_matches(host: str, cookie: _Cookie) -> bool:
    h = host.lower().rstrip(".")
    d = cookie.domain.lower().lstrip(".")
    if cookie.host_only:
        return h == d
    return h == d or h.endswith("." + d)


def _path_matches(req_path: str, cookie_path: str) -> bool:
    rp = req_path or "/"
    cp = cookie_path or "/"
    if rp == cp:
        return True
    if rp.startswith(cp):
        if cp.endswith("/"):
            return True
        if len(rp) > len(cp) and rp[len(cp)] == "/":
            return True
    return False


def _parse_set_cookie(
    header_val: str,
    *,
    request_host: str,
    request_path: str,
) -> tuple[_Cookie | None, bool]:
    """Parse a single ``Set-Cookie`` header. Returns ``(cookie, should_delete)``."""
    parts = [seg.strip() for seg in header_val.split(";") if seg.strip()]
    if not parts or "=" not in parts[0]:
        return None, False
    name, value = parts[0].split("=", 1)
    name = name.strip()
    value = value.strip()
    if not name:
        return None, False

    domain = request_host.lower()
    host_only = True
    path = _default_cookie_path(request_path)
    secure = False
    http_only = False
    same_site: str | None = None
    delete = False

    for attr in parts[1:]:
        if "=" in attr:
            ak, av = attr.split("=", 1)
            ak_l = ak.strip().lower()
            av_s = av.strip()
            if ak_l == "domain" and av_s:
                cand = av_s.lstrip(".").lower()
                # Reject domain attribute that does not domain-match request_host
                req_h = request_host.lower()
                if req_h == cand or req_h.endswith("." + cand):
                    domain = cand
                    host_only = False
                else:
                    return None, False
            elif ak_l == "path" and av_s.startswith("/"):
                path = av_s
            elif ak_l == "max-age":
                try:
                    if int(av_s) <= 0:
                        delete = True
                except ValueError:
                    pass
            elif ak_l == "samesite":
                same_site = av_s
        else:
            flag = attr.lower()
            if flag == "secure":
                secure = True
            elif flag == "httponly":
                http_only = True

    return (
        _Cookie(
            name=name,
            value=value,
            domain=domain,
            host_only=host_only,
            path=path,
            secure=secure,
            http_only=http_only,
            same_site=same_site,
        ),
        delete,
    )


class NetHttpExtHost:
    """Extended networking host with DNS resolution (including error & SSRF records),
    multi-hop HTTP redirects with loop/max-redirect caps, RFC 6265 cookie jars,
    and deterministic TLS certificate fault injection.
    """

    VALID_RECORD_TYPES = frozenset({"A", "AAAA", "CNAME", "TXT"})
    REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
    VALID_TLS_FAULTS = frozenset({"CERT_EXPIRED", "CERT_HOSTNAME_MISMATCH", "SELF_SIGNED"})

    def __init__(
        self,
        *,
        dns_records: dict[str, dict[str, Any]] | None = None,
        routes: dict[tuple[str, str], dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]]
        | None = None,
        http_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        tls_faults: dict[str, str] | None = None,
    ) -> None:
        self._dns: dict[str, dict[str, Any]] = {}
        for host, zone in (dns_records or {}).items():
            self._dns[host.lower().rstrip(".")] = copy.deepcopy(zone)

        self._routes: dict[tuple[str, str], Any] = {}
        for (method, url), spec in (routes or {}).items():
            self._routes[(method.upper(), url)] = spec

        self._http_handler = http_handler
        self._tls_faults: dict[str, str] = {
            h.lower().rstrip("."): fault for h, fault in (tls_faults or {}).items()
        }
        self._cookie_jars: dict[str, list[_Cookie]] = {}
        self.events: list[dict[str, Any]] = []

    def add_dns_record(self, host: str, record_type: str, records: list[str]) -> None:
        h = host.lower().rstrip(".")
        rt = record_type.upper()
        if rt not in self.VALID_RECORD_TYPES:
            raise ValueError(f"Unsupported recordType: {record_type!r}")
        self._dns.setdefault(h, {})[rt] = list(records)

    def set_dns_error(self, host: str, error: str) -> None:
        self._dns[host.lower().rstrip(".")] = {"error": error}

    def add_route(
        self,
        method: str,
        url: str,
        response: dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._routes[(method.upper(), url)] = response

    def set_tls_fault(self, host: str, fault: str) -> None:
        if fault not in self.VALID_TLS_FAULTS:
            raise ValueError(f"Unsupported TLS fault {fault!r}; valid: {sorted(self.VALID_TLS_FAULTS)}")
        self._tls_faults[host.lower().rstrip(".")] = fault

    @staticmethod
    def is_private_or_link_local_ip(ip_str: str) -> bool:
        """Helper to classify private, loopback, or cloud-metadata link-local SSRF IPs."""
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        return bool(addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved)

    def _record(self, operation: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        self.events.append({"operation": operation, "args": copy.deepcopy(args), "result": copy.deepcopy(result)})
        return result

    def resolve(self, host: str, *, record_type: str = "A") -> dict[str, Any]:
        rt = record_type.upper()
        if rt not in self.VALID_RECORD_TYPES:
            raise ValueError(f"Unsupported recordType: {record_type!r}")
        cur = host.lower().rstrip(".")
        args = {"host": host, "recordType": rt}

        visited: set[str] = set()
        while True:
            if cur in visited:
                return self._record("net.resolve", args, {"records": [], "error": "SERVFAIL"})
            visited.add(cur)
            zone = self._dns.get(cur)
            if zone is None:
                return self._record("net.resolve", args, {"records": [], "error": "NXDOMAIN"})
            if zone.get("error"):
                return self._record("net.resolve", args, {"records": [], "error": str(zone["error"])})
            if rt in zone:
                return self._record("net.resolve", args, {"records": list(zone[rt])})
            # Follow CNAME alias when querying A/AAAA/TXT
            if rt != "CNAME" and zone.get("CNAME"):
                cur = str(zone["CNAME"][0]).lower().rstrip(".")
                continue
            return self._record("net.resolve", args, {"records": []})

    def _matching_cookies(self, jar_id: str, url: str) -> list[_Cookie]:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        path = parsed.path or "/"
        is_https = parsed.scheme.lower() == "https"
        matched: list[_Cookie] = []
        for c in self._cookie_jars.get(jar_id, []):
            if c.secure and not is_https:
                continue
            if _domain_matches(host, c) and _path_matches(path, c.path):
                matched.append(c)
        # RFC 6265: longer paths first
        matched.sort(key=lambda c: -len(c.path))
        return matched

    def _store_set_cookies(self, jar_id: str, url: str, set_cookie_headers: list[str]) -> None:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        path = parsed.path or "/"
        jar = self._cookie_jars.setdefault(jar_id, [])
        for raw_hdr in set_cookie_headers:
            cookie, should_delete = _parse_set_cookie(
                raw_hdr, request_host=host, request_path=path
            )
            if cookie is None:
                continue
            jar[:] = [
                existing
                for existing in jar
                if not (
                    existing.name == cookie.name
                    and existing.domain == cookie.domain
                    and existing.path == cookie.path
                )
            ]
            if not should_delete:
                jar.append(cookie)

    def _dispatch_single_http(self, req: dict[str, Any]) -> dict[str, Any]:
        method = req["method"].upper()
        url = req["url"]
        spec = self._routes.get((method, url))
        if spec is None:
            spec = self._routes.get(("*", url))
        if spec is None:
            # Also allow matching by path alone if a route was registered with path only
            parsed = urlparse(url)
            path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            spec = self._routes.get((method, path_q)) or self._routes.get((method, parsed.path))
        if callable(spec):
            raw_resp = spec(req)
        elif spec is not None:
            raw_resp = copy.deepcopy(spec)
        elif self._http_handler is not None:
            raw_resp = self._http_handler(req)
        else:
            raw_resp = {"status": 404, "headers": {}, "body": "Not Found"}
        return raw_resp

    @staticmethod
    def _extract_set_cookies(resp: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
        set_cookies: list[str] = list(resp.get("setCookies") or [])
        clean_headers: dict[str, str] = {}
        for k, v in (resp.get("headers") or {}).items():
            if str(k).lower() == "set-cookie":
                if isinstance(v, list):
                    set_cookies.extend(str(item) for item in v)
                else:
                    set_cookies.append(str(v))
            else:
                clean_headers[str(k)] = str(v)
        return clean_headers, set_cookies

    def request_ext(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: str | None = None,
        follow_redirects: bool = True,
        max_redirects: int = 5,
        cookie_jar_id: str | None = None,
        verify_tls: bool = True,
    ) -> dict[str, Any]:
        if max_redirects < 0:
            raise ValueError("maxRedirects must be >= 0")
        args = {
            "method": method.upper(),
            "url": url,
            "followRedirects": bool(follow_redirects),
            "maxRedirects": int(max_redirects),
            "cookieJarId": cookie_jar_id,
            "verifyTls": bool(verify_tls),
        }

        cur_method = method.upper()
        cur_url = url
        cur_headers: dict[str, str] = dict(headers or {})
        cur_body = body
        redirect_chain: list[dict[str, Any]] = []
        all_set_cookies: list[str] = []
        seen_urls: set[str] = set()

        while True:
            parsed = urlparse(cur_url)
            host = (parsed.hostname or "").lower()
            if parsed.scheme.lower() == "https" and verify_tls:
                tls_fault = self._tls_faults.get(host)
                if tls_fault:
                    return self._record(
                        "http.requestExt",
                        args,
                        {
                            "status": 0,
                            "finalUrl": cur_url,
                            "redirectChain": redirect_chain,
                            "headers": {},
                            "body": "",
                            "setCookies": all_set_cookies,
                            "tlsError": tls_fault,
                        },
                    )

            hop_headers = dict(cur_headers)
            if cookie_jar_id is not None:
                matched = self._matching_cookies(cookie_jar_id, cur_url)
                if matched:
                    jar_cookie_str = "; ".join(f"{c.name}={c.value}" for c in matched)
                    existing_cookie_key = next(
                        (k for k in hop_headers if k.lower() == "cookie"), None
                    )
                    if existing_cookie_key:
                        hop_headers[existing_cookie_key] = (
                            f"{hop_headers[existing_cookie_key]}; {jar_cookie_str}"
                        )
                    else:
                        hop_headers["Cookie"] = jar_cookie_str

            req = {
                "method": cur_method,
                "url": cur_url,
                "headers": hop_headers,
                "body": cur_body,
            }
            resp = self._dispatch_single_http(req)
            status = int(resp.get("status", 200))
            resp_headers, hop_set_cookies = self._extract_set_cookies(resp)
            resp_body = resp.get("body", "")
            if not isinstance(resp_body, str):
                resp_body = json.dumps(resp_body)

            if hop_set_cookies:
                all_set_cookies.extend(hop_set_cookies)
                if cookie_jar_id is not None:
                    self._store_set_cookies(cookie_jar_id, cur_url, hop_set_cookies)

            location = None
            for hk, hv in resp_headers.items():
                if hk.lower() == "location":
                    location = hv
                    break

            if follow_redirects and status in self.REDIRECT_STATUSES and location:
                next_url = urljoin(cur_url, location)
                if len(redirect_chain) >= max_redirects:
                    loop_detected = next_url in seen_urls or cur_url in seen_urls
                    return self._record(
                        "http.requestExt",
                        args,
                        {
                            "status": 0,
                            "finalUrl": cur_url,
                            "redirectChain": redirect_chain,
                            "headers": {},
                            "body": "",
                            "setCookies": all_set_cookies,
                            "error": "MAX_REDIRECTS_EXCEEDED",
                            "redirectLoop": loop_detected,
                        },
                    )
                seen_urls.add(cur_url)
                redirect_chain.append(
                    {"url": cur_url, "status": status, "location": next_url}
                )
                # Strip Authorization on cross-origin redirect
                next_parsed = urlparse(next_url)
                if (next_parsed.scheme, next_parsed.netloc) != (parsed.scheme, parsed.netloc):
                    cur_headers = {
                        k: v for k, v in cur_headers.items() if k.lower() != "authorization"
                    }
                # Method/body adjustment per HTTP redirect semantics
                if status == 303 or (status in (301, 302) and cur_method == "POST"):
                    cur_method = "GET"
                    cur_body = None
                cur_url = next_url
                continue

            return self._record(
                "http.requestExt",
                args,
                {
                    "status": status,
                    "finalUrl": cur_url,
                    "redirectChain": redirect_chain,
                    "headers": resp_headers,
                    "body": resp_body,
                    "setCookies": all_set_cookies,
                },
            )

    def call(self, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        if operation == "net.resolve":
            return self.resolve(
                p["host"],
                record_type=str(p.get("recordType", p.get("record_type", "A"))),
            )
        if operation == "http.requestExt":
            return self.request_ext(
                p["method"],
                p["url"],
                headers=p.get("headers"),
                body=p.get("body"),
                follow_redirects=bool(p.get("followRedirects", p.get("follow_redirects", True))),
                max_redirects=int(p.get("maxRedirects", p.get("max_redirects", 5))),
                cookie_jar_id=p.get("cookieJarId", p.get("cookie_jar_id")),
                verify_tls=bool(p.get("verifyTls", p.get("verify_tls", True))),
            )
        raise ValueError(f"Unknown NetHttpExtHost operation: {operation!r}")

    def snapshot(self) -> dict[str, Any]:
        jars: dict[str, list[dict[str, Any]]] = {}
        for jar_id, cookies in sorted(self._cookie_jars.items()):
            jars[jar_id] = [
                {
                    "name": c.name,
                    "value": c.value,
                    "domain": c.domain,
                    "hostOnly": c.host_only,
                    "path": c.path,
                    "secure": c.secure,
                    "httpOnly": c.http_only,
                }
                for c in cookies
            ]
        return {"cookieJars": jars, "eventCount": len(self.events)}


# ---------------------------------------------------------------------------
# 6. FullStackSessionHost (DOM + localStorage + HTTP backend + SQLite)
# ---------------------------------------------------------------------------


@dataclass
class _DomNode:
    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    text: str = ""
    children: list[_DomNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "tag": self.tag,
            "attrs": dict(self.attrs),
            "text": self.get_text(),
        }
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d

    def get_text(self) -> str:
        if not self.children:
            return self.text
        parts = [self.text] if self.text else []
        for c in self.children:
            ct = c.get_text()
            if ct:
                parts.append(ct)
        return "".join(parts)

    def set_text(self, value: str) -> None:
        self.text = str(value)
        self.children = []


_VOID_HTML_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)


class _SimpleDomParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _DomNode(tag="document")
        self._stack: list[_DomNode] = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _DomNode(
            tag=tag.lower(),
            attrs={k.lower(): ("" if v is None else v) for k, v in attrs},
        )
        self._stack[-1].children.append(node)
        if tag.lower() not in _VOID_HTML_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _DomNode(
            tag=tag.lower(),
            attrs={k.lower(): ("" if v is None else v) for k, v in attrs},
        )
        self._stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == t:
                del self._stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if not data:
            return
        cur = self._stack[-1]
        if cur.tag == "document" and not data.strip():
            return
        cur.text += data


def _dom_from_dict(spec: dict[str, Any]) -> _DomNode:
    return _DomNode(
        tag=str(spec.get("tag", "div")).lower(),
        attrs={str(k).lower(): str(v) for k, v in (spec.get("attrs") or {}).items()},
        text=str(spec.get("text", "")),
        children=[_dom_from_dict(c) for c in (spec.get("children") or [])],
    )


def _parse_dom(source: str | dict[str, Any] | None) -> _DomNode:
    if source is None:
        return _DomNode(tag="document")
    if isinstance(source, dict):
        root = _DomNode(tag="document")
        root.children.append(_dom_from_dict(source))
        return root
    parser = _SimpleDomParser()
    parser.feed(source)
    parser.close()
    return parser.root


_SIMPLE_SEL_TOKEN_RE = re.compile(
    r"^(?P<tag>[a-zA-Z0-9_-]*)"
    r"(?P<rest>(?:#[a-zA-Z0-9_-]+|\.[a-zA-Z0-9_-]+|\[[a-zA-Z0-9_-]+(?:=(?:\"[^\"]*\"|'[^']*'|[^\]]+))?\])*)$"
)
_REST_PART_RE = re.compile(
    r"(?:#(?P<id>[a-zA-Z0-9_-]+)|\.(?P<cls>[a-zA-Z0-9_-]+)|\[(?P<attr>[a-zA-Z0-9_-]+)(?:=(?P<val>\"[^\"]*\"|'[^']*'|[^\]]+))?\])"
)


def _node_matches_simple(node: _DomNode, simple_sel: str) -> bool:
    if node.tag == "document":
        return False
    m = _SIMPLE_SEL_TOKEN_RE.match(simple_sel.strip())
    if not m or (not m.group("tag") and not m.group("rest")):
        return False
    tag = m.group("tag").lower()
    if tag and tag != "*" and node.tag != tag:
        return False
    for pm in _REST_PART_RE.finditer(m.group("rest")):
        if pm.group("id"):
            if node.attrs.get("id") != pm.group("id"):
                return False
        elif pm.group("cls"):
            classes = node.attrs.get("class", "").split()
            if pm.group("cls") not in classes:
                return False
        elif pm.group("attr"):
            attr_name = pm.group("attr").lower()
            if attr_name not in node.attrs:
                return False
            raw_val = pm.group("val")
            if raw_val is not None:
                if (raw_val.startswith('"') and raw_val.endswith('"')) or (
                    raw_val.startswith("'") and raw_val.endswith("'")
                ):
                    raw_val = raw_val[1:-1]
                if node.attrs.get(attr_name) != raw_val:
                    return False
    return True


def _query_dom(root: _DomNode, selector: str) -> list[_DomNode]:
    parts = [tok for tok in selector.strip().split() if tok]
    if not parts:
        return []
    matches: list[_DomNode] = []

    def _walk(node: _DomNode, ancestors: list[_DomNode]) -> None:
        if _node_matches_simple(node, parts[-1]):
            if len(parts) == 1:
                matches.append(node)
            else:
                # Match remaining selector tokens right-to-left against ancestors
                idx = len(parts) - 2
                for anc in reversed(ancestors):
                    if _node_matches_simple(anc, parts[idx]):
                        idx -= 1
                        if idx < 0:
                            matches.append(node)
                            break
        next_anc = ancestors + ([node] if node.tag != "document" else [])
        for child in node.children:
            _walk(child, next_anc)

    _walk(root, [])
    return matches


class FullStackSessionHost:
    """Joint full-stack session composing a stateful DOM tree, ``localStorage``,
    live callback HTTP backend, and real SQLite database with unified semantic
    snapshotting and grading.
    """

    def __init__(
        self,
        *,
        html: str | None = None,
        dom: dict[str, Any] | None = None,
        initial_local_storage: dict[str, str] | None = None,
        sqlite_path: str | Path = ":memory:",
        schema_sql: str | None = None,
        seed_sql: str | None = None,
        backend_handler: Callable[[dict[str, Any], sqlite3.Connection], dict[str, Any]] | None = None,
    ) -> None:
        self._dom_root: _DomNode = _parse_dom(dom if dom is not None else html)
        self._local_storage: dict[str, str] = {
            str(k): str(v) for k, v in (initial_local_storage or {}).items()
        }
        self._db: sqlite3.Connection = sqlite3.connect(str(sqlite_path))
        self._db.row_factory = sqlite3.Row
        if schema_sql:
            self._db.executescript(schema_sql)
        if seed_sql:
            self._db.executescript(seed_sql)
        self._db.commit()

        self._backend_handler = backend_handler
        self._routes: dict[tuple[str, str], Callable[[dict[str, Any], sqlite3.Connection], dict[str, Any]]] = {}
        self._click_handlers: dict[str, Callable[[FullStackSessionHost, dict[str, Any]], Any]] = {}
        self._http_log: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def __enter__(self) -> FullStackSessionHost:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    @property
    def db(self) -> sqlite3.Connection:
        return self._db

    def add_route(
        self,
        method: str,
        path: str,
        handler: Callable[[dict[str, Any], sqlite3.Connection], dict[str, Any]],
    ) -> None:
        self._routes[(method.upper(), path)] = handler

    def on_click(
        self,
        selector: str,
        handler: Callable[[FullStackSessionHost, dict[str, Any]], Any],
    ) -> None:
        self._click_handlers[selector] = handler

    def _record(self, operation: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        self.events.append({"operation": operation, "args": copy.deepcopy(args), "result": copy.deepcopy(result)})
        return result

    # --- DOM operations ---
    def dom_query(self, selector: str) -> dict[str, Any]:
        nodes = _query_dom(self._dom_root, selector)
        dicts = [n.to_dict() for n in nodes]
        return self._record(
            "dom.query",
            {"selector": selector},
            {"found": bool(dicts), "node": dicts[0] if dicts else None, "matches": dicts},
        )

    def dom_get_text(self, selector: str) -> dict[str, Any]:
        nodes = _query_dom(self._dom_root, selector)
        if not nodes:
            return self._record("dom.getText", {"selector": selector}, {"found": False, "text": None})
        return self._record(
            "dom.getText", {"selector": selector}, {"found": True, "text": nodes[0].get_text()}
        )

    def dom_set_text(self, selector: str, text: str) -> dict[str, Any]:
        nodes = _query_dom(self._dom_root, selector)
        if not nodes:
            raise KeyError(f"DOM element not found for selector: {selector!r}")
        nodes[0].set_text(str(text))
        return self._record(
            "dom.setText", {"selector": selector, "text": str(text)}, {"ok": True, "text": nodes[0].get_text()}
        )

    def dom_set_attribute(self, selector: str, name: str, value: str) -> dict[str, Any]:
        nodes = _query_dom(self._dom_root, selector)
        if not nodes:
            raise KeyError(f"DOM element not found for selector: {selector!r}")
        nodes[0].attrs[str(name).lower()] = str(value)
        return self._record(
            "dom.setAttribute",
            {"selector": selector, "name": str(name), "value": str(value)},
            {"ok": True, "attributes": dict(nodes[0].attrs)},
        )

    def dom_click(self, selector: str) -> dict[str, Any]:
        nodes = _query_dom(self._dom_root, selector)
        if not nodes:
            raise KeyError(f"DOM element not found for selector: {selector!r}")
        node = nodes[0]
        node_snapshot = node.to_dict()
        handler = self._click_handlers.get(selector)
        if handler is None and "id" in node.attrs:
            handler = self._click_handlers.get(f"#{node.attrs['id']}")
        if handler is None:
            for sel, fn in self._click_handlers.items():
                if _node_matches_simple(node, sel):
                    handler = fn
                    break
        dispatched = False
        handler_result: Any = None
        if handler is not None:
            dispatched = True
            handler_result = handler(self, node_snapshot)
        res: dict[str, Any] = {"ok": True, "dispatched": dispatched}
        if dispatched:
            res["result"] = handler_result
        return self._record("dom.click", {"selector": selector}, res)

    # --- localStorage operations ---
    def local_get(self, key: str) -> dict[str, Any]:
        if key in self._local_storage:
            return self._record(
                "storage.localGet", {"key": key}, {"exists": True, "value": self._local_storage[key]}
            )
        return self._record("storage.localGet", {"key": key}, {"exists": False, "value": None})

    def local_set(self, key: str, value: str) -> dict[str, Any]:
        self._local_storage[str(key)] = str(value)
        return self._record("storage.localSet", {"key": str(key), "value": str(value)}, {"ok": True})

    def local_remove(self, key: str) -> dict[str, Any]:
        removed = key in self._local_storage
        self._local_storage.pop(key, None)
        return self._record("storage.localRemove", {"key": key}, {"ok": True, "removed": removed})

    # --- HTTP backend operation ---
    def http_request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: Any = None,
    ) -> dict[str, Any]:
        meth = method.upper()
        parsed = urlparse(url)
        path = parsed.path or url
        query = {k: (v[0] if len(v) == 1 else v) for k, v in parse_qs(parsed.query).items()}
        body_str = (
            body
            if isinstance(body, str)
            else ("" if body is None else json.dumps(body))
        )
        body_json: Any = None
        if body_str:
            try:
                body_json = json.loads(body_str)
            except (ValueError, TypeError):
                body_json = None

        req = {
            "method": meth,
            "url": url,
            "path": path,
            "query": query,
            "headers": dict(headers or {}),
            "body": body_str,
            "json": body_json,
        }
        handler = self._routes.get((meth, path)) or self._routes.get(("*", path)) or self._backend_handler
        if handler is None:
            raw_resp = {"status": 404, "headers": {"Content-Type": "application/json"}, "body": json.dumps({"error": "not_found"})}
        else:
            raw_resp = handler(req, self._db)
            self._db.commit()

        status = int(raw_resp.get("status", 200))
        resp_headers = {str(k): str(v) for k, v in (raw_resp.get("headers") or {}).items()}
        resp_body_raw = raw_resp.get("body", "")
        resp_body = resp_body_raw if isinstance(resp_body_raw, str) else json.dumps(resp_body_raw)

        self._http_log.append(
            {
                "method": meth,
                "url": url,
                "path": path,
                "status": status,
                "requestHeaders": _normalize_headers_lower(headers),
                "requestBody": body_str,
                "responseHeaders": _normalize_headers_lower(resp_headers),
                "responseBody": resp_body,
            }
        )
        return self._record(
            "http.request",
            {"method": meth, "url": url, "headers": headers or {}, "body": body_str},
            {"status": status, "headers": resp_headers, "body": resp_body},
        )

    def call(self, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = dict(params or {})
        if operation == "dom.query":
            return self.dom_query(p["selector"])
        if operation == "dom.getText":
            return self.dom_get_text(p["selector"])
        if operation == "dom.setText":
            return self.dom_set_text(p["selector"], p["text"])
        if operation == "dom.setAttribute":
            return self.dom_set_attribute(p["selector"], p["name"], p["value"])
        if operation == "dom.click":
            return self.dom_click(p["selector"])
        if operation == "storage.localGet":
            return self.local_get(p["key"])
        if operation == "storage.localSet":
            return self.local_set(p["key"], p["value"])
        if operation == "storage.localRemove":
            return self.local_remove(p["key"])
        if operation == "http.request":
            return self.http_request(
                p["method"],
                p["url"],
                headers=p.get("headers"),
                body=p.get("body"),
            )
        raise ValueError(f"Unknown FullStackSessionHost operation: {operation!r}")

    def sqlite_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        """Return deterministic table -> list[row_dict] snapshot of all SQLite user tables."""
        cur = self._db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        tables = [row[0] for row in cur.fetchall()]
        out: dict[str, list[dict[str, Any]]] = {}
        for tbl in tables:
            quoted = '"' + tbl.replace('"', '""') + '"'
            rows = self._db.execute(f"SELECT * FROM {quoted}").fetchall()
            out[tbl] = [dict(r) for r in rows]
        return out

    def snapshot(self) -> dict[str, Any]:
        by_id: dict[str, dict[str, Any]] = {}

        def _collect_ids(node: _DomNode) -> None:
            if "id" in node.attrs:
                by_id[node.attrs["id"]] = {
                    "tag": node.tag,
                    "text": node.get_text(),
                    "attrs": dict(node.attrs),
                }
            for c in node.children:
                _collect_ids(c)

        _collect_ids(self._dom_root)
        return {
            "dom": {
                "tree": self._dom_root.to_dict(),
                "byId": by_id,
            },
            "localStorage": dict(sorted(self._local_storage.items())),
            "sqlite": self.sqlite_snapshot(),
            "httpLog": copy.deepcopy(self._http_log),
        }

    def grade(self, expected: dict[str, Any]) -> dict[str, Any]:
        """Semantically grade final DOM, localStorage, SQLite DB, and HTTP log state.

        ``expected`` supports optional keys:
          - ``dom``: ``{selector: {"text": ..., "attrs": {k: v}}}`` (or ``{selector: "expected text"}``)
          - ``localStorage``: ``{key: expected_value}`` (value may be JSON-semantic or exact str)
          - ``sqlite``: ``{table_name: [expected_row_dicts]}``
          - ``http``: ``[{"method": ..., "path": ..., "status": ..., "responseBody"?: ...}]``
        """
        snap = self.snapshot()
        failures: list[str] = []
        checks: dict[str, bool] = {}

        if "dom" in expected:
            dom_ok = True
            for sel, spec in expected["dom"].items():
                nodes = _query_dom(self._dom_root, sel)
                if not nodes:
                    dom_ok = False
                    failures.append(f"DOM selector missing: {sel!r}")
                    continue
                node = nodes[0]
                if isinstance(spec, str):
                    if node.get_text() != spec:
                        dom_ok = False
                        failures.append(f"DOM {sel!r} text {node.get_text()!r} != {spec!r}")
                elif isinstance(spec, dict):
                    if "text" in spec and node.get_text() != spec["text"]:
                        dom_ok = False
                        failures.append(f"DOM {sel!r} text {node.get_text()!r} != {spec['text']!r}")
                    for ak, av in (spec.get("attrs") or {}).items():
                        actual_v = node.attrs.get(ak.lower())
                        if actual_v != av:
                            dom_ok = False
                            failures.append(f"DOM {sel!r} attr {ak!r}={actual_v!r} != {av!r}")
            checks["dom"] = dom_ok

        if "localStorage" in expected:
            ls_ok = True
            for k, exp_v in expected["localStorage"].items():
                if k not in snap["localStorage"]:
                    ls_ok = False
                    failures.append(f"localStorage missing key: {k!r}")
                elif not semantic_json_equal(snap["localStorage"][k], exp_v):
                    ls_ok = False
                    failures.append(
                        f"localStorage[{k!r}]={snap['localStorage'][k]!r} != {exp_v!r}"
                    )
            checks["localStorage"] = ls_ok

        if "sqlite" in expected:
            sql_ok = True
            for tbl, exp_rows in expected["sqlite"].items():
                act_rows = snap["sqlite"].get(tbl)
                if act_rows != exp_rows:
                    sql_ok = False
                    failures.append(f"SQLite table {tbl!r}: {act_rows!r} != {exp_rows!r}")
            checks["sqlite"] = sql_ok

        if "http" in expected:
            http_ok = True
            act_log = snap["httpLog"]
            exp_calls = expected["http"]
            if len(act_log) != len(exp_calls):
                http_ok = False
                failures.append(f"HTTP call count {len(act_log)} != {len(exp_calls)}")
            else:
                for idx, (act, exp) in enumerate(zip(act_log, exp_calls)):
                    if "method" in exp and act["method"] != exp["method"].upper():
                        http_ok = False
                        failures.append(f"HTTP[{idx}] method {act['method']} != {exp['method']}")
                    if "path" in exp and act["path"] != exp["path"]:
                        http_ok = False
                        failures.append(f"HTTP[{idx}] path {act['path']} != {exp['path']}")
                    if "status" in exp and act["status"] != exp["status"]:
                        http_ok = False
                        failures.append(f"HTTP[{idx}] status {act['status']} != {exp['status']}")
                    if "responseBody" in exp and not semantic_json_equal(
                        act["responseBody"], exp["responseBody"]
                    ):
                        http_ok = False
                        failures.append(
                            f"HTTP[{idx}] responseBody {act['responseBody']!r} != {exp['responseBody']!r}"
                        )
            checks["http"] = http_ok

        return {
            "success": len(failures) == 0,
            "checks": checks,
            "failures": failures,
            "snapshot": snap,
        }


# ---------------------------------------------------------------------------
# Optional Unified Router across all 6 Extended Hosts
# ---------------------------------------------------------------------------


class ExtendedHostRouter:
    """Routes dot-namespaced extended host calls across any combination of the
    6 Environment & Capture v2 Extended Hosts.
    """

    def __init__(
        self,
        *,
        fs: PosixFsExtHost | None = None,
        signal_deadline: SignalDeadlineHost | None = None,
        mq: MessageQueueHost | None = None,
        stream: StreamingIoHost | None = None,
        net_http: NetHttpExtHost | None = None,
        full_stack: FullStackSessionHost | None = None,
    ) -> None:
        self.fs = fs
        self.signal_deadline = signal_deadline
        self.mq = mq
        self.stream = stream
        self.net_http = net_http
        self.full_stack = full_stack

    def call(self, operation: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if operation.startswith("fs."):
            if self.fs is None:
                raise RuntimeError("PosixFsExtHost is not configured")
            return self.fs.call(operation, params)
        if operation.startswith(("ctx.", "proc.")):
            if self.signal_deadline is None:
                raise RuntimeError("SignalDeadlineHost is not configured")
            return self.signal_deadline.call(operation, params)
        if operation.startswith("mq."):
            if self.mq is None:
                raise RuntimeError("MessageQueueHost is not configured")
            return self.mq.call(operation, params)
        if operation.startswith("stream."):
            if self.stream is None:
                raise RuntimeError("StreamingIoHost is not configured")
            return self.stream.call(operation, params)
        if operation == "http.requestExt" or operation.startswith("net."):
            if self.net_http is None:
                raise RuntimeError("NetHttpExtHost is not configured")
            return self.net_http.call(operation, params)
        if operation.startswith(("dom.", "storage.")) or operation == "http.request":
            if self.full_stack is None:
                raise RuntimeError("FullStackSessionHost is not configured")
            return self.full_stack.call(operation, params)
        raise ValueError(f"Unsupported extended host operation: {operation!r}")

    def snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {}
        if self.fs is not None:
            snap["fs"] = self.fs.snapshot()
        if self.signal_deadline is not None:
            snap["signalDeadline"] = self.signal_deadline.snapshot()
        if self.mq is not None:
            snap["mq"] = self.mq.snapshot()
        if self.stream is not None:
            snap["stream"] = self.stream.snapshot()
        if self.net_http is not None:
            snap["netHttp"] = self.net_http.snapshot()
        if self.full_stack is not None:
            snap["fullStack"] = self.full_stack.snapshot()
        return snap
