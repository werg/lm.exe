"""Multi-Turn Interactive Browser & Desktop GUI Environments (`BrowserUiLoopEnv` & `DesktopUiLoopEnv`).

13th & 14th live interactive environments for real multimodal GUI grounding, control, and
visual-interactive debugging & repair:

1. `BrowserUiLoopEnv` (`BROWSER_UI_LOOP_KINDS = {"browser_ui_drive", "browser_ui_debug"}`):
   - Serves a local web workspace on `127.0.0.1:0` (builtin static HTTP server or custom
     Python/Node backend command), launches real headless `google-chrome` on an ephemeral
     Chrome DevTools Protocol (CDP) port, and drives it directly over a zero-dependency
     stdlib RFC 6455 WebSocket CDP client.
   - Turn-1 observation includes a live PNG viewport screenshot, compact DOM/ARIA summary
     (interactive elements with selectors, bounding boxes, text, ARIA roles/states), console
     errors, and task goal.
   - `<tool_call>` actions: `ui.click`, `ui.type`, `ui.press`, `ui.select`, `ui.scroll`,
     `ui.eval_a11y`, plus `repo.read`, `repo.edit`, and `ui.reload` for visual-interactive
     debugging & repair.
   - Every turn captures a fresh live PNG screenshot (`Page.captureScreenshot`) + updated
     DOM/ARIA/console diff.

2. `DesktopUiLoopEnv` (`DESKTOP_UI_LOOP_KINDS = {"desktop_ui_drive", "desktop_ui_debug"}`):
   - Allocates a free X11 display (`:90`–`:249`), starts an isolated headless `Xvfb`, and
     launches a real GUI application (e.g., Python `tkinter`, Tcl/Tk `wish`, or X11 binary)
     inside a sandboxed temporary workspace.
   - Captures live desktop PNG screenshots via `ffmpeg -f x11grab` and drives real mouse
     and keyboard input via `xdotool`.
   - `<tool_call>` actions: `ui.click`, `ui.double_click`, `ui.drag`, `ui.type`, `ui.key`,
     `ui.wait`, plus `repo.read`, `repo.edit`, and `ui.relaunch` for desktop debugging.

Both environments share the canonical `<tool_call>` protocol from `visual_loop.py`, enforce
the strict final-submission rule (ending on `<tool_call>` NEVER passes), track dense per-turn
`turn_scores` for Dual-Granularity GRPO, and guarantee full process-group and temp-directory
cleanup in `close()` / `__exit__()`.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import functools
import gzip
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import re
import select
import shutil
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

from .visual_tool_wire import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    _to_repo_rel_or_abs,
    format_tool_call,
    parse_tool_call,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

BROWSER_UI_LOOP_KINDS: frozenset[str] = frozenset({
    "browser_ui_drive",
    "browser_ui_debug",
})

DESKTOP_UI_LOOP_KINDS: frozenset[str] = frozenset({
    "desktop_ui_drive",
    "desktop_ui_debug",
})

UI_INTERACTION_LOOP_KINDS: frozenset[str] = BROWSER_UI_LOOP_KINDS | DESKTOP_UI_LOOP_KINDS

ALLOWED_BROWSER_UI_TOOLS: tuple[str, ...] = (
    "ui.click",
    "ui.type",
    "ui.press",
    "ui.select",
    "ui.scroll",
    "ui.eval_a11y",
    "repo.read",
    "repo.edit",
    "ui.reload",
)

ALLOWED_DESKTOP_UI_TOOLS: tuple[str, ...] = (
    "ui.click",
    "ui.double_click",
    "ui.drag",
    "ui.type",
    "ui.key",
    "ui.wait",
    "repo.read",
    "repo.edit",
    "ui.relaunch",
)

_DISPLAY_ALLOC_LOCK = threading.Lock()
_CLAIMED_DISPLAYS: set[int] = set()

_UI_SAFE_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TERM",
    "TCL_LIBRARY",
    "TK_LIBRARY",
    "FONTCONFIG_FILE",
    "FONTCONFIG_PATH",
    "LD_LIBRARY_PATH",
    "NODE_PATH",
)


def _build_sanitized_ui_env(
    *,
    run_root: Path | None = None,
    display: str | None = None,
    port: int | None = None,
    extra_env: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Build a strict allowlist environment for harvested UI backends, desktop apps, and Chrome.

    Prevents parent worker credentials (e.g. TINKER_API_KEY, tokens, cloud creds, unrelated
    host variables) from ever reaching harvested UI processes.
    """
    env: dict[str, str] = {}
    for key in _UI_SAFE_ENV_ALLOWLIST:
        val = os.environ.get(key)
        if val:
            env[key] = val
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.setdefault("LANG", "C.UTF-8")
    env.setdefault("LC_ALL", "C.UTF-8")
    env["TZ"] = "UTC"
    env["OMP_NUM_THREADS"] = "1"
    if run_root is not None:
        iso_home = run_root / "sandbox_home"
        iso_tmp = run_root / "sandbox_tmp"
        iso_cfg = iso_home / ".config"
        iso_cache = iso_home / ".cache"
        iso_data = iso_home / ".local" / "share"
        for d in (iso_home, iso_tmp, iso_cfg, iso_cache, iso_data):
            d.mkdir(parents=True, exist_ok=True)
        env["HOME"] = str(iso_home)
        env["TMPDIR"] = str(iso_tmp)
        env["XDG_CONFIG_HOME"] = str(iso_cfg)
        env["XDG_CACHE_HOME"] = str(iso_cache)
        env["XDG_DATA_HOME"] = str(iso_data)
    if display:
        env["DISPLAY"] = display
    if port is not None:
        env["PORT"] = str(port)
        env["HOST"] = "127.0.0.1"
    if isinstance(extra_env, Mapping):
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


# ---------------------------------------------------------------------------
# Shared Step Result & Helper Primitives
# ---------------------------------------------------------------------------


@dataclass
class UiLoopStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


def _find_chrome_binary() -> str:
    for candidate in (
        os.environ.get("CHROME_BIN"),
        "/usr/bin/google-chrome",
        shutil.which("google-chrome"),
        shutil.which("google-chrome-stable"),
        "/snap/bin/chromium",
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError("No Chrome/Chromium binary found (checked /usr/bin/google-chrome and chromium)")


def _find_free_tcp_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _terminate_process_group(proc: subprocess.Popen[Any] | None, *, timeout_s: float = 3.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            deadline = time.monotonic() + max(0.2, float(timeout_s))
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def _normalize_rel_path(raw_path: str) -> str:
    if not isinstance(raw_path, str):
        raise ValueError("path_traversal_blocked:path_must_be_string")
    if "\x00" in raw_path:
        raise ValueError("path_traversal_blocked:null_byte")
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("path_traversal_blocked:empty_path")
    if cleaned.startswith("/") or cleaned.startswith("~"):
        raise ValueError(f"path_traversal_blocked:absolute_path:{raw_path!r}")
    if re.match(r"^[A-Za-z]:", cleaned):
        raise ValueError(f"path_traversal_blocked:drive_path:{raw_path!r}")
    parts: list[str] = []
    for part in cleaned.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"path_traversal_blocked:parent_ref:{raw_path!r}")
        parts.append(part)
    if not parts:
        raise ValueError("path_traversal_blocked:empty_path")
    return "/".join(parts)


def _safe_workspace_path(workspace_dir: Path, raw_path: str) -> tuple[str, Path]:
    rel = _normalize_rel_path(raw_path)
    root = workspace_dir.resolve()
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path_traversal_blocked:escapes_workspace:{raw_path!r}") from exc
    return rel, target


def _materialize_workspace(row: dict[str, Any], workspace_dir: Path) -> list[str]:
    """Materialize initial workspace files from `row` / `row['verifier']` into `workspace_dir`."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    v = row.get("verifier") if isinstance(row.get("verifier"), dict) else {}
    written: list[str] = []

    src_dir = row.get("workspace_dir") or v.get("workspace_dir")
    if src_dir:
        src_path = Path(str(src_dir))
        if not src_path.is_absolute():
            src_path = REPO_ROOT / src_path
        if src_path.is_dir():
            shutil.copytree(src_path, workspace_dir, dirs_exist_ok=True)
            for p in sorted(workspace_dir.rglob("*")):
                if p.is_file():
                    written.append(p.relative_to(workspace_dir).as_posix())

    gz_b64 = row.get("workspace_files_gz_b64") or v.get("workspace_files_gz_b64")
    if isinstance(gz_b64, str) and gz_b64.strip():
        raw_files = json.loads(gzip.decompress(base64.b64decode(gz_b64)).decode("utf-8"))
        if isinstance(raw_files, dict):
            for k, content in raw_files.items():
                rel, dst = _safe_workspace_path(workspace_dir, str(k))
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(str(content), encoding="utf-8")
                written.append(rel)

    for mapping in (row.get("workspace_files"), v.get("workspace_files"), v.get("base_files")):
        if isinstance(mapping, dict):
            for k, content in mapping.items():
                rel, dst = _safe_workspace_path(workspace_dir, str(k))
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(str(content), encoding="utf-8")
                written.append(rel)

    return sorted(set(written))


def _make_image_part(img_path: str, image_part_type: str = "image") -> dict[str, Any]:
    if image_part_type == "image_path":
        return {"type": "image_path", "path": str(img_path)}
    return {"type": "image", "image": str(img_path)}


def _verify_png_valid(png_path: Path) -> dict[str, Any]:
    if not png_path.is_file() or png_path.stat().st_size == 0:
        return {"ok": False, "error": "empty_or_missing_png"}
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    std = float(arr.std())
    mean = float(arr.mean())
    return {
        "ok": True,
        "width": int(w),
        "height": int(h),
        "bytes": int(png_path.stat().st_size),
        "pixel_mean": round(mean, 4),
        "pixel_std": round(std, 4),
        "non_blank": bool(std > 1e-4),
    }


def _compute_ssim(img_a: Path | str, img_b: Path | str, window_size: int = 11) -> float:
    with Image.open(img_a) as im_a:
        a = np.asarray(im_a.convert("RGB"), dtype=np.float64) / 255.0
    with Image.open(img_b) as im_b:
        if im_b.size != (a.shape[1], a.shape[0]):
            im_b = im_b.resize((a.shape[1], a.shape[0]), Image.Resampling.LANCZOS)
        b = np.asarray(im_b.convert("RGB"), dtype=np.float64) / 255.0

    h, w = a.shape[:2]
    win = max(3, min(int(window_size), h, w))
    if win % 2 == 0:
        win = max(3, win - 1)
    pad = win // 2

    def _box_mean(arr: np.ndarray) -> np.ndarray:
        padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="reflect")
        cs_x = np.cumsum(padded, axis=1)
        cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant")
        horiz = (cs_x[:, win:] - cs_x[:, :-win]) / float(win)
        cs_y = np.cumsum(horiz, axis=0)
        cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant")
        return (cs_y[win:, :] - cs_y[:-win, :]) / float(win)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    scores: list[float] = []
    for ch in range(3):
        x = a[:, :, ch]
        y = b[:, :, ch]
        mu_x = _box_mean(x)
        mu_y = _box_mean(y)
        sig_x = np.maximum(0.0, _box_mean(x * x) - mu_x * mu_x)
        sig_y = np.maximum(0.0, _box_mean(y * y) - mu_y * mu_y)
        sig_xy = _box_mean(x * y) - mu_x * mu_y
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
        scores.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return float(np.mean(scores))


def _image_pixel_delta(img_a: Path | None, img_b: Path | None) -> float | None:
    if img_a is None or img_b is None or not img_a.is_file() or not img_b.is_file():
        return None
    with Image.open(img_a) as ia, Image.open(img_b) as ib:
        ra = ia.convert("RGB")
        rb = ib.convert("RGB")
        if rb.size != ra.size:
            rb = rb.resize(ra.size, Image.Resampling.BILINEAR)
        aa = np.asarray(ra, dtype=np.float32) / 255.0
        bb = np.asarray(rb, dtype=np.float32) / 255.0
    return round(float(np.mean(np.abs(aa - bb))), 6)


def _json_subset_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(k in actual and _json_subset_match(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_json_subset_match(a, e) for a, e in zip(actual, expected))
    return actual == expected


def _eval_file_and_sqlite_checks(
    workspace_dir: Path,
    verifier: dict[str, Any],
) -> tuple[dict[str, bool], list[str]]:
    checks: dict[str, bool] = {}
    errors: list[str] = []

    for idx, spec in enumerate(verifier.get("file_checks") or []):
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name") or f"file_check_{idx}")
        raw_path = str(spec.get("path") or "")
        try:
            _, target = _safe_workspace_path(workspace_dir, raw_path)
        except Exception as exc:
            checks[name] = False
            errors.append(f"{name}:{exc}")
            continue

        exists = target.is_file()
        if spec.get("exists") is False:
            ok = not exists
            checks[name] = ok
            if not ok:
                errors.append(f"{name}:expected_absent:{raw_path}")
            continue
        if not exists:
            checks[name] = False
            errors.append(f"{name}:file_missing:{raw_path}")
            continue

        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            checks[name] = False
            errors.append(f"{name}:read_error:{exc}")
            continue

        ok = True
        if "text_equals" in spec and text.strip() != str(spec["text_equals"]).strip():
            ok = False
            errors.append(f"{name}:text_equals_mismatch")
        if "text_contains" in spec:
            needles = spec["text_contains"]
            if isinstance(needles, str):
                needles = [needles]
            for needle in needles:
                if str(needle) not in text:
                    ok = False
                    errors.append(f"{name}:missing_substring:{needle!r}")
        if "json_equals" in spec or "json_subset" in spec:
            try:
                parsed = json.loads(text)
            except Exception as exc:
                ok = False
                errors.append(f"{name}:invalid_json:{exc}")
                parsed = None
            if ok and "json_equals" in spec and parsed != spec["json_equals"]:
                ok = False
                errors.append(f"{name}:json_equals_mismatch")
            if ok and "json_subset" in spec and not _json_subset_match(parsed, spec["json_subset"]):
                ok = False
                errors.append(f"{name}:json_subset_mismatch")
        checks[name] = ok

    for idx, spec in enumerate(verifier.get("sqlite_checks") or []):
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name") or f"sqlite_check_{idx}")
        raw_db = str(spec.get("db_path") or "")
        query = str(spec.get("query") or "")
        try:
            _, db_path = _safe_workspace_path(workspace_dir, raw_db)
            if not db_path.is_file():
                checks[name] = False
                errors.append(f"{name}:db_missing:{raw_db}")
                continue
            conn = sqlite3.connect(str(db_path))
            try:
                rows = [list(r) for r in conn.execute(query).fetchall()]
            finally:
                conn.close()
            if "expected" in spec:
                expected = spec["expected"]
                ok = rows == expected
            elif "expected_row_count" in spec:
                ok = len(rows) == int(spec["expected_row_count"])
            else:
                ok = len(rows) > 0
            checks[name] = ok
            if not ok:
                errors.append(f"{name}:sqlite_mismatch:got={rows!r}")
        except Exception as exc:
            checks[name] = False
            errors.append(f"{name}:sqlite_error:{exc}")

    return checks, errors


def _tool_repo_read(workspace_dir: Path, args: dict[str, Any]) -> dict[str, Any]:
    raw_path = str(args.get("path") or "")
    try:
        rel, target = _safe_workspace_path(workspace_dir, raw_path)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    if not target.is_file():
        return {"ok": False, "error": f"file_not_found:{rel}"}
    start_line = max(1, int(args.get("start_line", 1)))
    max_lines = max(1, min(250, int(args.get("max_lines", 200))))
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    end_line = min(len(lines), start_line + max_lines - 1)
    numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start_line, end_line + 1))
    return {
        "ok": True,
        "path": rel,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": len(lines),
        "content": numbered,
    }


def _tool_repo_edit(
    workspace_dir: Path,
    args: dict[str, Any],
    *,
    allowed_edit_paths: set[str] | None = None,
) -> dict[str, Any]:
    edits_list = args.get("edits")
    if isinstance(edits_list, list) and edits_list:
        items = edits_list
    elif "path" in args:
        items = [args]
    else:
        return {"ok": False, "error": "repo.edit requires 'path' or non-empty 'edits' list"}

    staged_by_rel: dict[str, tuple[Path, str]] = {}
    edit_order: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            return {"ok": False, "error": "each edit entry must be a JSON object"}
        raw_path = str(item.get("path") or "")
        try:
            rel, target = _safe_workspace_path(workspace_dir, raw_path)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if allowed_edit_paths is not None and rel not in allowed_edit_paths:
            return {
                "ok": False,
                "error": f"edit_path_not_allowed:{rel}",
                "allowed_edit_paths": sorted(allowed_edit_paths),
            }
        if "content" in item and item["content"] is not None:
            new_text = str(item["content"])
        else:
            old_s = item.get("old_str", item.get("old"))
            new_s = item.get("new_str", item.get("new"))
            if rel in staged_by_rel:
                cur_text = staged_by_rel[rel][1]
            else:
                if not target.is_file():
                    return {"ok": False, "error": f"file_not_found:{rel}"}
                cur_text = target.read_text(encoding="utf-8", errors="replace")
            if not isinstance(old_s, str) or not isinstance(new_s, str):
                return {"ok": False, "error": f"edit requires 'old_str'+'new_str' or 'content' for {rel}"}
            if old_s not in cur_text:
                return {"ok": False, "error": f"old_str_not_found:{rel}"}
            replace_all = bool(item.get("replace_all", False))
            new_text = cur_text.replace(old_s, new_s) if replace_all else cur_text.replace(old_s, new_s, 1)
        staged_by_rel[rel] = (target, new_text)
        if rel not in edit_order:
            edit_order.append(rel)

    edited: list[str] = []
    for rel in edit_order:
        target, new_text = staged_by_rel[rel]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_text, encoding="utf-8")
        edited.append(rel)

    return {"ok": True, "edited_files": edited, "num_edits": len(items)}


def _snapshot_workspace_files(workspace_dir: Path) -> dict[str, tuple[int, str]]:
    snap: dict[str, tuple[int, str]] = {}
    if not workspace_dir.is_dir():
        return snap
    for p in sorted(workspace_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(workspace_dir).as_posix()
        if rel.startswith("."):
            continue
        try:
            data = p.read_bytes()
            snap[rel] = (len(data), hashlib.sha1(data).hexdigest()[:12])
        except Exception:
            continue
    return snap


def _diff_workspace_snapshots(
    before: dict[str, tuple[int, str]],
    after: dict[str, tuple[int, str]],
) -> dict[str, list[str]]:
    created = sorted(k for k in after if k not in before)
    deleted = sorted(k for k in before if k not in after)
    modified = sorted(k for k in after if k in before and after[k] != before[k])
    return {"created": created, "modified": modified, "deleted": deleted}


# ---------------------------------------------------------------------------
# Minimal Stdlib-Only RFC 6455 WebSocket + Chrome DevTools Protocol Client
# ---------------------------------------------------------------------------


class _MinimalCdpClient:
    """Zero-dependency stdlib WebSocket client for localhost Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, *, timeout: float = 15.0) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        if parsed.scheme != "ws":
            raise ValueError(f"Unsupported CDP WebSocket URL scheme: {ws_url!r}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._buf = bytearray()
        self._next_id = 0
        self.events: list[dict[str, Any]] = []
        self._event_callbacks: list[Callable[[dict[str, Any]], None]] = []
        self._closed = False

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode("ascii")
        self._sock.sendall(req)

        # Read HTTP upgrade response headers
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket closed during HTTP handshake")
            self._buf.extend(chunk)
        header_end = self._buf.index(b"\r\n\r\n")
        header_bytes = bytes(self._buf[:header_end])
        del self._buf[: header_end + 4]

        header_lines = header_bytes.decode("iso-8859-1").split("\r\n")
        if not header_lines or "101" not in header_lines[0]:
            raise ConnectionError(f"CDP WebSocket upgrade failed: {header_lines[:1]!r}")
        headers: dict[str, str] = {}
        for line in header_lines[1:]:
            if ":" in line:
                k, val = line.split(":", 1)
                headers[k.strip().lower()] = val.strip()
        if headers.get("sec-websocket-accept") != expected_accept:
            raise ConnectionError("CDP WebSocket Sec-WebSocket-Accept mismatch")

    def add_event_callback(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._event_callbacks.append(cb)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("CDP WebSocket EOF")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        first_byte = 0x80 | (opcode & 0x0F)
        length = len(payload)
        header = bytearray([first_byte])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> str:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))

            if opcode == 0x9:  # Ping -> Pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x8:  # Close
                raise ConnectionError("CDP WebSocket closed by peer")
            if opcode in (0x1, 0x2, 0x0):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8", errors="replace")

    def _record_event(self, msg: dict[str, Any]) -> None:
        self.events.append(msg)
        for cb in self._event_callbacks:
            try:
                cb(msg)
            except Exception:
                pass

    def drain_events(self, *, timeout: float = 0.05) -> None:
        if self._closed:
            return
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            if len(self._buf) > 0:
                ready = True
            else:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                r, _, _ = select.select([self._sock], [], [], rem)
                ready = bool(r)
            if not ready:
                break
            try:
                raw = self._recv_message()
                msg = json.loads(raw)
                if isinstance(msg, dict) and "method" in msg:
                    self._record_event(msg)
            except Exception:
                break

    def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("CDP client is closed")
        self._next_id += 1
        cmd_id = self._next_id
        payload = json.dumps({"id": cmd_id, "method": method, "params": params or {}}, ensure_ascii=False).encode("utf-8")
        self._sock.settimeout(timeout)
        self._send_frame(0x1, payload)
        deadline = time.monotonic() + float(timeout)
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(f"CDP command timed out: {method}")
            self._sock.settimeout(rem)
            raw = self._recv_message()
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                continue
            if msg.get("id") == cmd_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error in {method}: {msg['error']}")
                return dict(msg.get("result") or {})
            if "method" in msg:
                self._record_event(msg)


# ---------------------------------------------------------------------------
# Browser DOM / ARIA Inspection JS & Key Mapping
# ---------------------------------------------------------------------------

_DOM_A11Y_SNAPSHOT_JS = r"""
(() => {
  function cssSelector(el) {
    if (!el || el.nodeType !== 1) return "";
    if (el.id) return "#" + CSS.escape(el.id);
    const name = el.getAttribute("name");
    const tag = el.tagName.toLowerCase();
    if (name) {
      const sel = `${tag}[name="${name.replace(/"/g, '\\"')}"]`;
      if (document.querySelectorAll(sel).length === 1) return sel;
    }
    const testId = el.getAttribute("data-testid") || el.getAttribute("data-test");
    if (testId) {
      const attr = el.hasAttribute("data-testid") ? "data-testid" : "data-test";
      const sel = `[${attr}="${testId.replace(/"/g, '\\"')}"]`;
      if (document.querySelectorAll(sel).length === 1) return sel;
    }
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== document.body && parts.length < 5) {
      let part = cur.tagName.toLowerCase();
      if (cur.id) {
        parts.unshift("#" + CSS.escape(cur.id));
        break;
      }
      const parent = cur.parentElement;
      if (parent) {
        const siblings = Array.from(parent.children).filter(c => c.tagName === cur.tagName);
        if (siblings.length > 1) {
          part += `:nth-of-type(${siblings.indexOf(cur) + 1})`;
        }
      }
      parts.unshift(part);
      cur = parent;
    }
    return parts.join(" > ");
  }

  function isVisible(el) {
    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    if (!style || style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") === 0) {
      return false;
    }
    return rect.width > 0 && rect.height > 0;
  }

  const interactiveSelector = [
    "a[href]", "button", "input", "textarea", "select", "option",
    "[role='button']", "[role='link']", "[role='checkbox']", "[role='radio']",
    "[role='tab']", "[role='switch']", "[role='textbox']", "[role='menuitem']",
    "[tabindex]:not([tabindex='-1'])"
  ].join(",");

  const elements = [];
  const seen = new Set();
  for (const el of document.querySelectorAll(interactiveSelector)) {
    if (seen.has(el) || el.tagName.toLowerCase() === "option") continue;
    seen.add(el);
    if (!isVisible(el)) continue;
    const rect = el.getBoundingClientRect();
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute("role") || (
      tag === "button" ? "button" :
      tag === "a" ? "link" :
      tag === "select" ? "combobox" :
      tag === "textarea" ? "textbox" :
      tag === "input" ? (el.type === "checkbox" ? "checkbox" : el.type === "radio" ? "radio" : "textbox") :
      tag
    );
    const entry = {
      selector: cssSelector(el),
      tag,
      role,
      text: (el.innerText || el.textContent || "").trim().replace(/\s+/g, " ").slice(0, 80),
      bbox: [Math.round(rect.x), Math.round(rect.y), Math.round(rect.width), Math.round(rect.height)],
    };
    if (el.getAttribute("aria-label")) entry.aria_label = el.getAttribute("aria-label");
    if (el.getAttribute("aria-pressed")) entry.aria_pressed = el.getAttribute("aria-pressed");
    if (el.getAttribute("aria-selected")) entry.aria_selected = el.getAttribute("aria-selected");
    if (el.getAttribute("aria-expanded")) entry.aria_expanded = el.getAttribute("aria-expanded");
    if (el.getAttribute("placeholder")) entry.placeholder = el.getAttribute("placeholder");
    if (tag === "input" || tag === "textarea" || tag === "select") {
      entry.type = el.type || tag;
      entry.value = String(el.value ?? "").slice(0, 120);
      if (el.type === "checkbox" || el.type === "radio") entry.checked = Boolean(el.checked);
    }
    if (el.disabled) entry.disabled = true;
    elements.push(entry);
    if (elements.length >= 60) break;
  }

  const active = document.activeElement;
  let focused = null;
  if (active && active !== document.body && active !== document.documentElement) {
    focused = {
      selector: cssSelector(active),
      tag: active.tagName.toLowerCase(),
      id: active.id || null,
      role: active.getAttribute("role") || null,
      value: ("value" in active) ? String(active.value ?? "").slice(0, 120) : null,
    };
  }

  const ls = {};
  try {
    for (let i = 0; i < window.localStorage.length; i++) {
      const k = window.localStorage.key(i);
      if (k !== null) ls[k] = String(window.localStorage.getItem(k) ?? "").slice(0, 500);
    }
  } catch (e) {}

  const bodyText = (document.body ? (document.body.innerText || "") : "").trim().replace(/\s+/g, " ").slice(0, 1000);

  return {
    url: window.location.href,
    title: document.title || "",
    scroll: { x: Math.round(window.scrollX), y: Math.round(window.scrollY) },
    focused,
    interactive_elements: elements,
    local_storage: ls,
    visible_text: bodyText,
  };
})()
"""

_CDP_SPECIAL_KEYS: dict[str, tuple[str, str, int, str]] = {
    # alias -> (key, code, vk, text)
    "enter": ("Enter", "Enter", 13, "\r"),
    "return": ("Enter", "Enter", 13, "\r"),
    "tab": ("Tab", "Tab", 9, ""),
    "escape": ("Escape", "Escape", 27, ""),
    "esc": ("Escape", "Escape", 27, ""),
    "backspace": ("Backspace", "Backspace", 8, ""),
    "delete": ("Delete", "Delete", 46, ""),
    "space": (" ", "Space", 32, " "),
    "arrowup": ("ArrowUp", "ArrowUp", 38, ""),
    "arrowdown": ("ArrowDown", "ArrowDown", 40, ""),
    "arrowleft": ("ArrowLeft", "ArrowLeft", 37, ""),
    "arrowright": ("ArrowRight", "ArrowRight", 39, ""),
    "home": ("Home", "Home", 36, ""),
    "end": ("End", "End", 35, ""),
    "pageup": ("PageUp", "PageUp", 33, ""),
    "pagedown": ("PageDown", "PageDown", 34, ""),
}


def _parse_cdp_key_spec(key_spec: str, extra_modifiers: list[str] | None = None) -> tuple[str, str, int, str, int]:
    """Parse key names like `'Enter'`, `'ArrowDown'`, or `'ctrl+a'` into CDP dispatchKeyEvent fields."""
    raw = str(key_spec or "").strip()
    mod_bits = 0
    mod_map = {"alt": 1, "ctrl": 2, "control": 2, "meta": 4, "cmd": 4, "super": 4, "shift": 8}
    parts = [p.strip() for p in raw.split("+") if p.strip()] if "+" in raw and len(raw) > 1 else [raw]
    for m in extra_modifiers or []:
        mod_bits |= mod_map.get(str(m).strip().lower(), 0)
    while len(parts) > 1 and parts[0].lower() in mod_map:
        mod_bits |= mod_map[parts.pop(0).lower()]
    main = parts[-1] if parts else ""
    low = main.lower()
    if low in _CDP_SPECIAL_KEYS:
        key, code, vk, text = _CDP_SPECIAL_KEYS[low]
        return key, code, vk, ("" if mod_bits & (2 | 4) else text), mod_bits
    if len(main) == 1:
        ch = main
        vk = ord(ch.upper()) if ch.isalpha() or ch.isdigit() else 0
        code = f"Key{ch.upper()}" if ch.isalpha() else (f"Digit{ch}" if ch.isdigit() else "")
        text = "" if (mod_bits & (2 | 4)) else ch
        return ch, code, vk, text, mod_bits
    return main, main, 0, "", mod_bits


# ---------------------------------------------------------------------------
# Tool Contracts
# ---------------------------------------------------------------------------


def format_browser_ui_contract(*, max_turns: int = 8, allow_edits: bool = True) -> str:
    edit_lines = (
        "- `repo.read(path, start_line?, max_lines?)` — read a workspace source file.\n"
        "- `repo.edit(path, old_str, new_str)` (or `edits: [...]` / `content`) — surgically patch a workspace file.\n"
        "- `ui.reload()` — reload the page with cache disabled after editing workspace files.\n"
        if allow_edits
        else ""
    )
    return (
        f"Live headless Chrome browser tools available (up to {max_turns - 1} tool calls before final submission):\n"
        "- `ui.click(selector | x, y)` — click a DOM element by CSS selector or viewport pixel coordinates.\n"
        "- `ui.type(text, selector?, clear?)` — focus optional selector, optionally clear it, and insert text.\n"
        "- `ui.press(key, modifiers?)` — send a real keyboard press (e.g. `Enter`, `Tab`, `Escape`, `ArrowDown`, `ctrl+a`).\n"
        "- `ui.select(selector, value | label)` — select an option in a `<select>` element.\n"
        "- `ui.scroll(dx, dy, selector?)` — scroll the viewport or a scrollable element.\n"
        "- `ui.eval_a11y()` — return fresh DOM/ARIA summary, focused element, `localStorage`, and console logs.\n"
        f"{edit_lines}"
        "Call ONE tool per turn using ONLY:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "<tool_name>", "arguments": {...}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "After every tool action you will receive a fresh live PNG viewport screenshot and updated DOM/ARIA diff. "
        "When the target UI state is achieved, emit a concise final confirmation WITHOUT `<tool_call>` to submit."
    )


def format_desktop_ui_contract(*, max_turns: int = 8, allow_edits: bool = True) -> str:
    edit_lines = (
        "- `repo.read(path, start_line?, max_lines?)` — read a workspace source file.\n"
        "- `repo.edit(path, old_str, new_str)` (or `edits: [...]` / `content`) — surgically patch a workspace file.\n"
        "- `ui.relaunch()` — restart the desktop app inside Xvfb after patching files.\n"
        if allow_edits
        else ""
    )
    return (
        f"Live X11 desktop GUI tools available (up to {max_turns - 1} tool calls before final submission):\n"
        "- `ui.click(x, y, button?)` — move pointer and click at desktop pixel coordinates `(x, y)`.\n"
        "- `ui.double_click(x, y, button?)` — double-click at `(x, y)`.\n"
        "- `ui.drag(x1, y1, x2, y2, button?)` — press at `(x1, y1)`, drag to `(x2, y2)`, and release.\n"
        "- `ui.type(text)` — type text into the focused window via `xdotool`.\n"
        "- `ui.key(key)` — send a key or chord (e.g. `Return`, `Tab`, `ctrl+s`, `Escape`).\n"
        "- `ui.wait(ms)` — wait for the application UI to settle (up to 5000 ms).\n"
        f"{edit_lines}"
        "Call ONE tool per turn using ONLY:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "<tool_name>", "arguments": {...}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "After every tool action you will receive a fresh live desktop PNG screenshot and workspace file delta. "
        "When the target state is achieved, emit a concise final confirmation WITHOUT `<tool_call>` to submit."
    )


# ---------------------------------------------------------------------------
# 13th Interactive Environment: BrowserUiLoopEnv
# ---------------------------------------------------------------------------


class _QuietStaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class BrowserUiLoopEnv:
    """Live Headless Chrome CDP + Multimodal Screenshot + DOM/ARIA Interactive Environment."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | None = None,
        max_turns: int = 8,
        obs_role: str = "tool",
        file_prefix: str | None = None,
        image_part_type: str = "image",
    ) -> None:
        self.row = copy.deepcopy(row)
        self.verifier: dict[str, Any] = dict(self.row.get("verifier") or {})
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.file_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(file_prefix or row.get("id") or "browser_ui"))
        self.image_part_type = image_part_type

        self.width = int(self.verifier.get("width", 1024))
        self.height = int(self.verifier.get("height", 768))
        self.entry_path = str(self.verifier.get("entry_path", "index.html")).lstrip("/")
        kind = str(self.verifier.get("kind") or "browser_ui_drive")
        self.allow_edits = bool(self.verifier.get("allow_edits", kind == "browser_ui_debug"))
        allowed_edit = self.verifier.get("allowed_edit_paths")
        self.allowed_edit_paths: set[str] | None = (
            {_normalize_rel_path(str(p)) for p in allowed_edit} if isinstance(allowed_edit, (list, tuple, set)) else None
        )

        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        self._artifact_temp_obj: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self._artifact_temp_obj = tempfile.TemporaryDirectory(prefix="browser_ui_art_")
            self.artifact_dir = Path(self._artifact_temp_obj.name)
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.workspace_dir: Path | None = None
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._server_proc: subprocess.Popen[Any] | None = None
        self._chrome_proc: subprocess.Popen[Any] | None = None
        self._chrome_stderr_path: Path | None = None
        self._cdp: _MinimalCdpClient | None = None
        self.base_url: str = ""

        self.console_logs: list[dict[str, Any]] = []
        self.console_errors: list[str] = []
        self.network_events: list[dict[str, Any]] = []
        self._net_req_by_id: dict[str, dict[str, Any]] = {}
        self._last_net_idx: int = 0
        self._last_sqlite_snapshot: dict[str, Any] = {}
        self._last_dom_snapshot: dict[str, Any] = {}
        self._last_screenshot_path: Path | None = None
        self.initial_screenshot_path: Path | None = None
        self.screenshot_paths: list[Path] = []

        self.turn = 0
        self.done = False
        self.submitted_final = False
        self.final_passed = False
        self.turn_scores: list[float] = []
        self.messages: list[dict[str, Any]] = []
        self.history: list[UiLoopStepResult] = []
        self._edited_files: set[str] = set()

        self.reset()

    def _stop_runtime(self) -> None:
        if self._cdp is not None:
            try:
                self._cdp.close()
            except Exception:
                pass
            self._cdp = None

        _terminate_process_group(self._chrome_proc, timeout_s=3.0)
        self._chrome_proc = None

        _terminate_process_group(self._server_proc, timeout_s=3.0)
        self._server_proc = None

        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                pass
            self._http_server = None
        if self._http_thread is not None:
            try:
                self._http_thread.join(timeout=2.0)
            except Exception:
                pass
            self._http_thread = None

        if self._temp_dir_obj is not None:
            try:
                self._temp_dir_obj.cleanup()
            except Exception:
                pass
            self._temp_dir_obj = None
        self.workspace_dir = None

    def close(self) -> None:
        self._stop_runtime()
        if self._artifact_temp_obj is not None:
            try:
                self._artifact_temp_obj.cleanup()
            except Exception:
                pass
            self._artifact_temp_obj = None

    def __enter__(self) -> "BrowserUiLoopEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _start_workspace_server(self, workspace_dir: Path) -> str:
        server_cmd = self.verifier.get("server_cmd")
        if server_cmd:
            port = _find_free_tcp_port("127.0.0.1")
            env = _build_sanitized_ui_env(
                run_root=workspace_dir.parent,
                port=port,
                extra_env=self.verifier.get("env"),
            )
            if isinstance(server_cmd, list):
                cmd = [str(c).replace("{port}", str(port)) for c in server_cmd]
                use_shell = False
            else:
                cmd = str(server_cmd).replace("{port}", str(port))
                use_shell = True
            log_path = workspace_dir.parent / "server.log"
            log_f = open(log_path, "wb")
            try:
                self._server_proc = subprocess.Popen(
                    cmd,
                    cwd=str(workspace_dir),
                    env=env,
                    shell=use_shell,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log_f.close()

            deadline = time.monotonic() + float(self.verifier.get("server_startup_timeout_s", 10.0))
            while time.monotonic() < deadline:
                if self._server_proc.poll() is not None:
                    log_txt = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                    raise RuntimeError(f"Custom server_cmd exited early ({self._server_proc.returncode}): {log_txt}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        return f"http://127.0.0.1:{port}"
                except OSError:
                    time.sleep(0.05)
            raise TimeoutError(f"Custom server_cmd did not listen on 127.0.0.1:{port}")

        handler = functools.partial(_QuietStaticHandler, directory=str(workspace_dir))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server.daemon_threads = True
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        thread.start()
        self._http_server = server
        self._http_thread = thread
        return f"http://127.0.0.1:{port}"

    def _on_cdp_event(self, event: dict[str, Any]) -> None:
        method = event.get("method")
        params = event.get("params") or {}
        if method == "Runtime.consoleAPICalled":
            ctype = str(params.get("type") or "log")
            args_list = params.get("args") or []
            parts: list[str] = []
            for a in args_list:
                if not isinstance(a, dict):
                    parts.append(str(a))
                elif "value" in a:
                    parts.append(str(a["value"]))
                elif "description" in a:
                    parts.append(str(a["description"]))
                else:
                    parts.append(str(a.get("type", "")))
            msg = " ".join(parts).strip()
            self.console_logs.append({"type": ctype, "text": msg[:400]})
            if ctype in ("error", "assert"):
                self.console_errors.append(msg[:400])
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails") or {}
            exc_obj = details.get("exception") or {}
            text = str(exc_obj.get("description") or details.get("text") or "Uncaught exception")
            self.console_errors.append(text[:400])
        elif method == "Network.requestWillBeSent":
            req_id = str(params.get("requestId") or "")
            req = params.get("request") or {}
            req_method = str(req.get("method") or "GET")
            req_url = str(req.get("url") or "")[:300]
            if req_id:
                self._net_req_by_id[req_id] = {"method": req_method, "url": req_url}
            self.network_events.append({
                "event": "request",
                "request_id": req_id,
                "method": req_method,
                "url": req_url,
                "status": None,
                "failed": False,
            })
        elif method == "Network.responseReceived":
            req_id = str(params.get("requestId") or "")
            resp = params.get("response") or {}
            status = resp.get("status")
            req_meta = self._net_req_by_id.get(req_id) or {}
            self.network_events.append({
                "event": "response",
                "request_id": req_id,
                "method": str(req_meta.get("method") or "GET"),
                "url": str(resp.get("url") or req_meta.get("url") or "")[:300],
                "status": int(status) if status is not None else None,
                "failed": False,
            })
        elif method == "Network.loadingFailed":
            req_id = str(params.get("requestId") or "")
            req_meta = self._net_req_by_id.get(req_id) or {}
            self.network_events.append({
                "event": "failed",
                "request_id": req_id,
                "method": str(req_meta.get("method") or "GET"),
                "url": str(req_meta.get("url") or "")[:300],
                "status": None,
                "failed": True,
                "error": str(params.get("errorText") or "failed")[:120],
            })

    def _launch_chrome_and_connect(self, run_root: Path) -> _MinimalCdpClient:
        chrome_bin = _find_chrome_binary()
        profile_dir = run_root / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        stderr_path = run_root / "chrome_stderr.log"
        self._chrome_stderr_path = stderr_path

        cmd = [
            chrome_bin,
            "--headless=new",
            "--remote-debugging-port=0",
            "--remote-debugging-address=127.0.0.1",
            f"--user-data-dir={profile_dir}",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--metrics-recording-only",
            "--no-first-run",
            "--no-default-browser-check",
            "--mute-audio",
            "--hide-scrollbars",
            f"--window-size={self.width},{self.height}",
            "about:blank",
        ]
        stderr_f = open(stderr_path, "wb")
        try:
            self._chrome_proc = subprocess.Popen(
                cmd,
                env=_build_sanitized_ui_env(run_root=run_root),
                stdout=subprocess.DEVNULL,
                stderr=stderr_f,
                start_new_session=True,
            )
        finally:
            stderr_f.close()

        # Wait for DevToolsActivePort or stderr ws:// URL
        cdp_port: int | None = None
        port_file = profile_dir / "DevToolsActivePort"
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self._chrome_proc.poll() is not None:
                err_txt = stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"Headless Chrome exited early ({self._chrome_proc.returncode}): {err_txt}")
            if port_file.is_file():
                lines = [ln.strip() for ln in port_file.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if lines and lines[0].isdigit():
                    cdp_port = int(lines[0])
                    break
            if stderr_path.is_file():
                err_txt = stderr_path.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"DevTools listening on ws://127\.0\.0\.1:(\d+)/", err_txt)
                if m:
                    cdp_port = int(m.group(1))
                    break
            time.sleep(0.05)

        if cdp_port is None:
            err_txt = stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise TimeoutError(f"Timed out waiting for Chrome DevTools port. stderr: {err_txt}")

        # Query /json/list (bypassing any HTTP proxy env vars)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        page_ws_url: str | None = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                with opener.open(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                for t in targets:
                    if isinstance(t, dict) and t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        page_ws_url = str(t["webSocketDebuggerUrl"])
                        break
                if page_ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.05)

        if not page_ws_url:
            raise RuntimeError(f"No CDP page target found on 127.0.0.1:{cdp_port}")

        cdp = _MinimalCdpClient(page_ws_url, timeout=15.0)
        cdp.add_event_callback(self._on_cdp_event)
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("DOM.enable")
        cdp.send("Network.enable")
        cdp.send(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": self.width,
                "height": self.height,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )
        return cdp

    def _cdp_eval(self, expression: str, *, await_promise: bool = True) -> Any:
        assert self._cdp is not None
        res = self._cdp.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        self._cdp.drain_events(timeout=0.02)
        if "exceptionDetails" in res:
            details = res["exceptionDetails"]
            exc = details.get("exception") or {}
            raise RuntimeError(str(exc.get("description") or details.get("text") or "JS evaluation error"))
        return (res.get("result") or {}).get("value")

    def _wait_for_page_ready(self, *, timeout_s: float = 10.0, settle_s: float = 0.12) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            try:
                state = self._cdp_eval("document.readyState", await_promise=False)
                if state in ("interactive", "complete"):
                    if state == "complete":
                        break
            except Exception:
                pass
            time.sleep(0.05)
        time.sleep(max(0.02, float(settle_s)))
        if self._cdp is not None:
            self._cdp.drain_events(timeout=0.05)

    def _capture_screenshot(self, tag: str) -> Path:
        assert self._cdp is not None
        self._cdp.drain_events(timeout=0.03)
        res = self._cdp.send("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        b64 = res.get("data")
        if not b64:
            raise RuntimeError("CDP Page.captureScreenshot returned empty data")
        out_path = self.artifact_dir / f"{self.file_prefix}_{tag}.png"
        out_path.write_bytes(base64.b64decode(b64))
        self.screenshot_paths.append(out_path)
        return out_path

    def _capture_sqlite_delta(self) -> dict[str, Any]:
        """Snapshot workspace SQLite DBs (full row digests + counts + schema DDL) and return per-turn deltas."""
        if not self.workspace_dir or not self.workspace_dir.is_dir():
            return {}
        cur: dict[str, dict[str, Any]] = {}
        db_paths: list[Path] = []
        cfg_db = self.verifier.get("sqlite_db_path")
        if cfg_db:
            p = self.workspace_dir / str(cfg_db)
            if p.is_file():
                db_paths.append(p)
        for ext in ("*.db", "*.sqlite", "*.sqlite3"):
            for p in sorted(self.workspace_dir.rglob(ext))[:4]:
                if p not in db_paths:
                    db_paths.append(p)
        for dbp in db_paths:
            rel = dbp.relative_to(self.workspace_dir).as_posix()
            try:
                conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
                try:
                    tbls = [
                        r[0]
                        for r in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                        ).fetchall()
                    ]
                    schema_rows = conn.execute(
                        "SELECT type, name, sql FROM sqlite_master "
                        "WHERE type IN ('table','index','trigger','view') AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
                        "ORDER BY type, name"
                    ).fetchall()
                    schema_digest = hashlib.sha256(
                        json.dumps(schema_rows, ensure_ascii=False).encode("utf-8")
                    ).hexdigest()[:16]
                    tbl_meta: dict[str, dict[str, Any]] = {}
                    for t in tbls:
                        q_t = '"' + str(t).replace('"', '""') + '"'
                        all_rows = conn.execute(f"SELECT * FROM {q_t}").fetchall()
                        row_strs = sorted(
                            json.dumps(
                                [v.hex() if isinstance(v, (bytes, bytearray)) else v for v in r],
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                            for r in all_rows
                        )
                        tbl_hash = hashlib.sha256("\n".join(row_strs).encode("utf-8")).hexdigest()[:16]
                        tbl_meta[str(t)] = {"count": len(all_rows), "digest": tbl_hash}
                    cur[rel] = {"tables": tbl_meta, "schema_digest": schema_digest}
                finally:
                    conn.close()
            except Exception:
                continue
        prev = self._last_sqlite_snapshot
        self._last_sqlite_snapshot = cur
        delta: dict[str, Any] = {}
        for rel, snap in cur.items():
            p_snap = prev.get(rel) or {}
            p_tables = p_snap.get("tables") or {}
            changed: dict[str, Any] = {}
            all_t = sorted(set(snap["tables"]) | set(p_tables))
            for t in all_t:
                b = p_tables.get(t)
                a = snap["tables"].get(t)
                if b != a:
                    changed[t] = {
                        "before": b["count"] if b else 0,
                        "after": a["count"] if a else 0,
                        "rows_changed": True,
                    }
            if p_snap and p_snap.get("schema_digest") != snap.get("schema_digest"):
                changed["__schema__"] = {"changed": True}
            if changed:
                delta[rel] = changed
        return delta

    def _capture_dom_a11y(self) -> dict[str, Any]:
        snap = self._cdp_eval(_DOM_A11Y_SNAPSHOT_JS, await_promise=False)
        if not isinstance(snap, dict):
            snap = {}
        snap["console_errors"] = list(self.console_errors[-20:])
        snap["console_log_count"] = len(self.console_logs)
        return snap

    @staticmethod
    def _diff_dom_snapshots(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, Any]:
        prev_els = {e.get("selector"): e for e in (prev.get("interactive_elements") or []) if isinstance(e, dict)}
        curr_els = {e.get("selector"): e for e in (curr.get("interactive_elements") or []) if isinstance(e, dict)}
        changed_elements: list[dict[str, Any]] = []
        for sel, cur_e in curr_els.items():
            if sel not in prev_els or prev_els[sel] != cur_e:
                changed_elements.append(cur_e)
        removed_selectors = sorted(sel for sel in prev_els if sel not in curr_els)
        prev_ls = prev.get("local_storage") or {}
        curr_ls = curr.get("local_storage") or {}
        ls_changed = {k: curr_ls[k] for k in curr_ls if prev_ls.get(k) != curr_ls[k]}
        return {
            "url_changed": prev.get("url") != curr.get("url"),
            "text_changed": prev.get("visible_text") != curr.get("visible_text"),
            "focused": curr.get("focused"),
            "changed_elements": changed_elements[:15],
            "removed_selectors": removed_selectors[:15],
            "local_storage_changed": ls_changed,
            "new_console_errors": curr.get("console_errors", [])[len(prev.get("console_errors", [])) :],
        }

    def reset(self) -> list[dict[str, Any]]:
        self._stop_runtime()
        self.turn = 0
        self.done = False
        self.submitted_final = False
        self.final_passed = False
        self.turn_scores = []
        self.history = []
        self.console_logs = []
        self.console_errors = []
        self.screenshot_paths = []
        self._edited_files = set()

        self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="browser_ui_ws_")
        run_root = Path(self._temp_dir_obj.name)
        self.workspace_dir = run_root / "workspace"
        workspace_files = _materialize_workspace(self.row, self.workspace_dir)

        try:
            self.base_url = self._start_workspace_server(self.workspace_dir)
            self._cdp = self._launch_chrome_and_connect(run_root)
            start_url = f"{self.base_url}/{self.entry_path}" if self.entry_path else f"{self.base_url}/"
            self._cdp.send("Page.navigate", {"url": start_url})
            self._wait_for_page_ready()
            init_png = self._capture_screenshot("t0_init")
            self.initial_screenshot_path = init_png
            self._last_screenshot_path = init_png
            dom_snap = self._capture_dom_a11y()
            self._last_dom_snapshot = dom_snap
        except Exception:
            self._stop_runtime()
            raise

        img_str = _to_repo_rel_or_abs(init_png)
        contract = format_browser_ui_contract(max_turns=self.max_turns, allow_edits=self.allow_edits)
        init_obs = {
            "url": dom_snap.get("url"),
            "viewport": [self.width, self.height],
            "workspace_files": workspace_files,
            "interactive_elements": dom_snap.get("interactive_elements", []),
            "focused": dom_snap.get("focused"),
            "local_storage": dom_snap.get("local_storage", {}),
            "console_errors": dom_snap.get("console_errors", []),
            "visible_text": dom_snap.get("visible_text", ""),
        }
        init_obs_text = "Initial live browser state:\n" + json.dumps(init_obs, ensure_ascii=False)

        raw_msgs = list(self.row.get("messages") or [])
        has_recorded_turns = any(m.get("role") == "tool" for m in raw_msgs) or (
            sum(1 for m in raw_msgs if m.get("role") == "assistant") >= 1 and len(raw_msgs) > 2
        )
        if has_recorded_turns:
            raw_msgs = [copy.deepcopy(m) for m in raw_msgs if m.get("role") == "system"][:1]
        elif raw_msgs and raw_msgs[-1].get("role") == "assistant":
            raw_msgs = raw_msgs[:-1]
        base_msgs = copy.deepcopy(raw_msgs)

        goal_text = str(self.row.get("goal") or self.verifier.get("goal") or "").strip()
        if not base_msgs:
            user_prompt = goal_text or "Drive the live web application to satisfy the task requirements."
            base_msgs = [
                {"role": "system", "content": "You are a multimodal browser automation and UI debugging agent."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{user_prompt}\n\n{init_obs_text}\n\n{contract}"},
                        _make_image_part(img_str, self.image_part_type),
                    ],
                },
            ]
        else:
            injected = False
            for m in reversed(base_msgs):
                if m.get("role") == "user":
                    c = m.get("content")
                    suffix = f"\n\n{init_obs_text}\n\n{contract}"
                    if isinstance(c, str):
                        m["content"] = [
                            {"type": "text", "text": f"{c.rstrip()}{suffix}"},
                            _make_image_part(img_str, self.image_part_type),
                        ]
                    elif isinstance(c, list):
                        c.append({"type": "text", "text": suffix})
                        c.append(_make_image_part(img_str, self.image_part_type))
                    injected = True
                    break
            if not injected:
                base_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"{goal_text}\n\n{init_obs_text}\n\n{contract}"},
                            _make_image_part(img_str, self.image_part_type),
                        ],
                    }
                )

        self.messages = base_msgs
        return list(self.messages)

    # ------------------------------------------------------------------
    # Browser UI Actions (Real CDP Input Dispatch)
    # ------------------------------------------------------------------

    def _resolve_selector_center(self, selector: str) -> tuple[float, float]:
        sel_json = json.dumps(str(selector))
        js = (
            f"(() => {{"
            f"  const el = document.querySelector({sel_json});"
            f"  if (!el) return {{found: false}};"
            f"  el.scrollIntoView({{block: 'center', inline: 'center'}});"
            f"  const r = el.getBoundingClientRect();"
            f"  return {{found: true, x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height}};"
            f"}})()"
        )
        info = self._cdp_eval(js, await_promise=False)
        if not isinstance(info, dict) or not info.get("found"):
            raise ValueError(f"selector_not_found:{selector}")
        if float(info.get("w", 0.0)) <= 0.0 or float(info.get("h", 0.0)) <= 0.0:
            raise ValueError(f"element_not_visible:{selector}")
        return float(info["x"]), float(info["y"])

    def _dispatch_mouse_click(self, x: float, y: float, *, button: str = "left", click_count: int = 1) -> None:
        assert self._cdp is not None
        btn = button if button in ("left", "right", "middle") else "left"
        self._cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        for c in range(1, max(1, int(click_count)) + 1):
            self._cdp.send(
                "Input.dispatchMouseEvent",
                {"type": "mousePressed", "x": x, "y": y, "button": btn, "clickCount": c},
            )
            self._cdp.send(
                "Input.dispatchMouseEvent",
                {"type": "mouseReleased", "x": x, "y": y, "button": btn, "clickCount": c},
            )

    def _action_click(self, args: dict[str, Any]) -> dict[str, Any]:
        button = str(args.get("button", "left"))
        click_count = int(args.get("click_count", 1))
        if "selector" in args and args["selector"] is not None:
            selector = str(args["selector"])
            x, y = self._resolve_selector_center(selector)
            self._dispatch_mouse_click(x, y, button=button, click_count=click_count)
            return {"ok": True, "action": "ui.click", "selector": selector, "x": round(x, 1), "y": round(y, 1)}
        if "x" in args and "y" in args:
            x, y = float(args["x"]), float(args["y"])
            self._dispatch_mouse_click(x, y, button=button, click_count=click_count)
            return {"ok": True, "action": "ui.click", "x": round(x, 1), "y": round(y, 1)}
        return {"ok": False, "error": "ui.click requires either 'selector' or ('x', 'y')"}

    def _action_press(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self._cdp is not None
        key_spec = str(args.get("key") or "")
        if not key_spec:
            return {"ok": False, "error": "ui.press requires 'key'"}
        modifiers = args.get("modifiers") if isinstance(args.get("modifiers"), list) else None
        key, code, vk, text, mod_bits = _parse_cdp_key_spec(key_spec, modifiers)
        down_params: dict[str, Any] = {
            "type": "rawKeyDown",
            "key": key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
            "modifiers": mod_bits,
        }
        if text:
            down_params["text"] = text
            down_params["unmodifiedText"] = text
        self._cdp.send("Input.dispatchKeyEvent", down_params)
        if text:
            self._cdp.send(
                "Input.dispatchKeyEvent",
                {
                    "type": "char",
                    "key": key,
                    "code": code,
                    "windowsVirtualKeyCode": vk,
                    "nativeVirtualKeyCode": vk,
                    "modifiers": mod_bits,
                    "text": text,
                    "unmodifiedText": text,
                },
            )
        self._cdp.send(
            "Input.dispatchKeyEvent",
            {
                "type": "keyUp",
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
                "modifiers": mod_bits,
            },
        )
        return {"ok": True, "action": "ui.press", "key": key, "modifiers": mod_bits}

    def _action_type(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self._cdp is not None
        text = args.get("text")
        if text is None:
            return {"ok": False, "error": "ui.type requires 'text'"}
        text_s = str(text)
        selector = args.get("selector")
        clear = bool(args.get("clear", False))

        if selector is not None:
            sel_s = str(selector)
            x, y = self._resolve_selector_center(sel_s)
            self._dispatch_mouse_click(x, y)
            self._cdp_eval(
                f"(() => {{ const el = document.querySelector({json.dumps(sel_s)}); if (el && el.focus) el.focus(); }})()",
                await_promise=False,
            )

        if clear:
            self._action_press({"key": "ctrl+a"})
            self._action_press({"key": "Backspace"})
            # Ensure input/textarea value is truly empty even if ctrl+a wasn't bound
            if selector is not None:
                self._cdp_eval(
                    f"(() => {{ const el = document.querySelector({json.dumps(str(selector))}); "
                    f"if (el && 'value' in el && el.value !== '') {{ el.value = ''; el.dispatchEvent(new Event('input', {{bubbles: true}})); }} }})()",
                    await_promise=False,
                )

        if text_s:
            self._cdp.send("Input.insertText", {"text": text_s})
        return {"ok": True, "action": "ui.type", "selector": selector, "typed_len": len(text_s), "cleared": clear}

    def _action_select(self, args: dict[str, Any]) -> dict[str, Any]:
        selector = str(args.get("selector") or "")
        if not selector:
            return {"ok": False, "error": "ui.select requires 'selector'"}
        has_val = "value" in args and args["value"] is not None
        has_lbl = "label" in args and args["label"] is not None
        if not has_val and not has_lbl:
            return {"ok": False, "error": "ui.select requires 'value' or 'label'"}
        js = (
            f"(() => {{"
            f"  const el = document.querySelector({json.dumps(selector)});"
            f"  if (!el || el.tagName.toLowerCase() !== 'select') return {{ok: false, error: 'select_not_found'}};"
            f"  const wantVal = {json.dumps(str(args['value']) if has_val else None)};"
            f"  const wantLbl = {json.dumps(str(args['label']) if has_lbl else None)};"
            f"  let matched = null;"
            f"  for (const opt of Array.from(el.options)) {{"
            f"    if (wantVal !== null && opt.value === wantVal) {{ matched = opt; break; }}"
            f"    if (wantLbl !== null && opt.text.trim() === wantLbl.trim()) {{ matched = opt; break; }}"
            f"  }}"
            f"  if (!matched) return {{ok: false, error: 'option_not_found'}};"
            f"  el.value = matched.value;"
            f"  el.dispatchEvent(new Event('input', {{bubbles: true}}));"
            f"  el.dispatchEvent(new Event('change', {{bubbles: true}}));"
            f"  return {{ok: true, value: el.value, label: matched.text.trim()}};"
            f"}})()"
        )
        res = self._cdp_eval(js, await_promise=False)
        if not isinstance(res, dict):
            return {"ok": False, "error": "select_eval_failed"}
        return {"action": "ui.select", "selector": selector, **res}

    def _action_scroll(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self._cdp is not None
        dx = float(args.get("dx", 0))
        dy = float(args.get("dy", 300))
        selector = args.get("selector")
        if selector:
            x, y = self._resolve_selector_center(str(selector))
        else:
            x, y = self.width / 2.0, self.height / 2.0
        self._cdp.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseWheel", "x": x, "y": y, "deltaX": dx, "deltaY": dy},
        )
        time.sleep(0.05)
        return {"ok": True, "action": "ui.scroll", "dx": dx, "dy": dy, "selector": selector}

    def _action_reload(self) -> dict[str, Any]:
        assert self._cdp is not None
        self.console_errors = []
        self._cdp.send("Page.reload", {"ignoreCache": True})
        self._wait_for_page_ready()
        return {"ok": True, "action": "ui.reload", "url": self._cdp_eval("window.location.href", await_promise=False)}

    # ------------------------------------------------------------------
    # Verification & Dense Per-Turn Scoring
    # ------------------------------------------------------------------

    def _evaluate_checks(self, *, final: bool) -> dict[str, Any]:
        assert self.workspace_dir is not None
        checks: dict[str, bool] = {}
        errors: list[str] = []

        # 1. DOM checks via live Runtime.evaluate
        for idx, spec in enumerate(self.verifier.get("dom_checks") or []):
            if not isinstance(spec, dict):
                continue
            name = str(spec.get("name") or f"dom_check_{idx}")
            try:
                if "js" in spec:
                    val = self._cdp_eval(str(spec["js"]), await_promise=True)
                    ok = (val == spec["expected"]) if "expected" in spec else bool(val)
                    checks[name] = ok
                    if not ok:
                        errors.append(f"{name}:js_got={val!r}")
                elif "selector" in spec:
                    sel = str(spec["selector"])
                    info = self._cdp_eval(
                        f"(() => {{"
                        f"  const els = Array.from(document.querySelectorAll({json.dumps(sel)}));"
                        f"  const first = els[0] || null;"
                        f"  return {{"
                        f"    count: els.length,"
                        f"    text: first ? (first.innerText || first.textContent || '').trim() : null,"
                        f"    all_text: els.map(e => (e.innerText || e.textContent || '').trim()),"
                        f"    value: (first && 'value' in first) ? String(first.value) : null,"
                        f"    checked: (first && 'checked' in first) ? Boolean(first.checked) : null,"
                        f"    attr: first && {json.dumps(spec.get('attr'))} ? first.getAttribute({json.dumps(spec.get('attr'))}) : null"
                        f"  }};"
                        f"}})()",
                        await_promise=False,
                    )
                    ok = True
                    if "exists" in spec and (info["count"] > 0) != bool(spec["exists"]):
                        ok = False
                    if "count" in spec and int(info["count"]) != int(spec["count"]):
                        ok = False
                    if "min_count" in spec and int(info["count"]) < int(spec["min_count"]):
                        ok = False
                    if "text_equals" in spec and str(info.get("text") or "") != str(spec["text_equals"]):
                        ok = False
                    if "text_contains" in spec:
                        joined = " ".join(info.get("all_text") or [])
                        needles = spec["text_contains"]
                        if isinstance(needles, str):
                            needles = [needles]
                        if any(str(n) not in joined for n in needles):
                            ok = False
                    if "value_equals" in spec and str(info.get("value") or "") != str(spec["value_equals"]):
                        ok = False
                    if "checked" in spec and info.get("checked") != bool(spec["checked"]):
                        ok = False
                    if "attr_equals" in spec and info.get("attr") != spec["attr_equals"]:
                        ok = False
                    checks[name] = ok
                    if not ok:
                        errors.append(f"{name}:dom_mismatch:{info!r}")
            except Exception as exc:
                checks[name] = False
                errors.append(f"{name}:dom_eval_error:{exc}")

        # 2. localStorage semantic checks
        ls_specs = self.verifier.get("local_storage_checks")
        if ls_specs:
            cur_ls = self._cdp_eval(
                "(() => { const o = {}; for (let i=0; i<localStorage.length; i++) { const k = localStorage.key(i); o[k] = localStorage.getItem(k); } return o; })()",
                await_promise=False,
            )
            if not isinstance(cur_ls, dict):
                cur_ls = {}
            if isinstance(ls_specs, dict):
                ls_items = [{"name": f"ls_{k}", "key": k, "equals": v} for k, v in ls_specs.items()]
            else:
                ls_items = list(ls_specs)
            for idx, spec in enumerate(ls_items):
                if not isinstance(spec, dict):
                    continue
                key = str(spec.get("key") or "")
                name = str(spec.get("name") or f"ls_{key or idx}")
                raw_val = cur_ls.get(key)
                if raw_val is None:
                    checks[name] = False
                    errors.append(f"{name}:missing_localStorage_key:{key}")
                    continue
                ok = True
                if "equals" in spec:
                    exp = spec["equals"]
                    if isinstance(exp, (dict, list)):
                        try:
                            ok = json.loads(raw_val) == exp
                        except Exception:
                            ok = False
                    else:
                        ok = str(raw_val) == str(exp)
                if ok and "contains" in spec:
                    needles = spec["contains"]
                    if isinstance(needles, str):
                        needles = [needles]
                    ok = all(str(n) in str(raw_val) for n in needles)
                if ok and ("json_equals" in spec or "json_subset" in spec or "min_len" in spec):
                    try:
                        parsed = json.loads(raw_val)
                    except Exception:
                        parsed = None
                        ok = False
                    if ok and "json_equals" in spec and parsed != spec["json_equals"]:
                        ok = False
                    if ok and "json_subset" in spec and not _json_subset_match(parsed, spec["json_subset"]):
                        ok = False
                    if ok and "min_len" in spec and (not isinstance(parsed, (list, dict, str)) or len(parsed) < int(spec["min_len"])):
                        ok = False
                checks[name] = ok
                if not ok:
                    errors.append(f"{name}:localStorage_mismatch:got={raw_val!r}")

        # 3. Optional backend file / SQLite checks
        fs_checks, fs_errors = _eval_file_and_sqlite_checks(self.workspace_dir, self.verifier)
        checks.update(fs_checks)
        errors.extend(fs_errors)

        # 4. Optional console error requirement
        if bool(self.verifier.get("require_no_console_errors", False)):
            ok_console = len(self.console_errors) == 0
            checks["no_console_errors"] = ok_console
            if not ok_console:
                errors.append(f"console_errors:{self.console_errors[-3:]!r}")

        # 5. Optional visual target SSIM check (NEVER silently skip if target_png is configured!)
        ssim: float | None = None
        target_png = self.verifier.get("target_png")
        if final and target_png:
            ref_path = Path(str(target_png))
            if not ref_path.is_absolute():
                ref_path = REPO_ROOT / ref_path
            if not ref_path.is_file():
                checks["visual_ssim"] = False
                errors.append(f"missing_target_png:{ref_path}")
            elif not (self._last_screenshot_path and self._last_screenshot_path.is_file()):
                checks["visual_ssim"] = False
                errors.append("missing_candidate_screenshot")
            else:
                ssim = round(_compute_ssim(self._last_screenshot_path, ref_path), 6)
                min_ssim = float(self.verifier.get("min_ssim", 0.85))
                ok_ssim = ssim >= min_ssim
                checks["visual_ssim"] = ok_ssim
                if not ok_ssim:
                    errors.append(f"visual_ssim:{ssim}<{min_ssim}")

        # 6. Optional custom Python check callable (useful for tests/harnesses)
        custom_fn = self.verifier.get("custom_check")
        if callable(custom_fn):
            custom_res = custom_fn(self)
            if isinstance(custom_res, dict):
                ok_custom = bool(custom_res.get("passed"))
                checks["custom_check"] = ok_custom
                if not ok_custom:
                    errors.append(f"custom_check:{custom_res.get('error', 'failed')}")
            else:
                checks["custom_check"] = bool(custom_res)

        total = len(checks)
        passed_count = sum(1 for ok in checks.values() if ok)
        all_passed = (total > 0 and passed_count == total)
        raw_frac = (passed_count / total) if total > 0 else 0.0
        score = 1.0 if (final and all_passed) else round(raw_frac * (0.95 if not final else 0.90), 4)
        out: dict[str, Any] = {
            "passed": all_passed,
            "score": score,
            "checks": checks,
            "failed_checks": [k for k, ok in checks.items() if not ok],
            "errors": errors,
            "console_errors": list(self.console_errors[-10:]),
            "edited_files": sorted(self._edited_files),
        }
        if ssim is not None:
            out["ssim"] = ssim
        return out

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    def step(self, assistant_text: str, *, thinking: str | None = None) -> UiLoopStepResult:
        if self.done:
            raise RuntimeError("BrowserUiLoopEnv episode is already done")
        assert self.workspace_dir is not None

        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)
        rem = max(0, self.max_turns - self.turn)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"

        if parse_err is not None:
            payload = {"ok": False, "error": parse_err, "remaining_turns": rem}
            obs = {"role": self.obs_role, "name": "browser_ui", "content": json.dumps(payload, ensure_ascii=False)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            self.turn_scores.append(0.0)
            res = UiLoopStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name="browser_ui",
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": 0.0,
                    "turn_scores": list(self.turn_scores),
                    "reason": parse_err,
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            name, args = parsed_call
            prev_png = self._last_screenshot_path
            prev_dom = self._last_dom_snapshot

            try:
                if name == "ui.click":
                    action_res = self._action_click(args)
                elif name == "ui.type":
                    action_res = self._action_type(args)
                elif name == "ui.press":
                    action_res = self._action_press(args)
                elif name == "ui.select":
                    action_res = self._action_select(args)
                elif name == "ui.scroll":
                    action_res = self._action_scroll(args)
                elif name == "ui.eval_a11y":
                    action_res = {"ok": True, "action": "ui.eval_a11y"}
                elif name == "repo.read":
                    action_res = _tool_repo_read(self.workspace_dir, args)
                elif name == "repo.edit":
                    if not self.allow_edits:
                        action_res = {"ok": False, "error": "repo.edit_disabled_for_task"}
                    else:
                        action_res = _tool_repo_edit(
                            self.workspace_dir,
                            args,
                            allowed_edit_paths=self.allowed_edit_paths,
                        )
                        if action_res.get("ok"):
                            self._edited_files.update(action_res.get("edited_files") or [])
                elif name == "ui.reload":
                    action_res = self._action_reload()
                else:
                    action_res = {
                        "ok": False,
                        "error": f"unknown_tool:{name}",
                        "allowed_tools": list(ALLOWED_BROWSER_UI_TOOLS),
                    }
            except Exception as exc:
                action_res = {"ok": False, "action": name, "error": str(exc)}

            time.sleep(0.06)
            new_png = self._capture_screenshot(f"t{self.turn}_{re.sub(r'[^a-zA-Z0-9]+', '_', name)}")
            pixel_delta = _image_pixel_delta(prev_png, new_png)
            self._last_screenshot_path = new_png
            img_str = _to_repo_rel_or_abs(new_png)

            curr_dom = self._capture_dom_a11y()
            dom_diff = self._diff_dom_snapshots(prev_dom, curr_dom)
            self._last_dom_snapshot = curr_dom

            # Per-turn joint Network + SQLite DB deltas
            net_delta = [
                {k: v for k, v in ev.items() if k != "request_id"}
                for ev in self.network_events[self._last_net_idx :]
            ][:20]
            self._last_net_idx = len(self.network_events)
            db_delta = self._capture_sqlite_delta()

            progress = self._evaluate_checks(final=False)
            if action_res.get("ok"):
                base_turn = float(progress.get("score", 0.0))
                if base_turn <= 0.0:
                    base_turn = 0.15 if (pixel_delta and pixel_delta > 0.0) or dom_diff.get("text_changed") else 0.05
                turn_score = round(min(0.95, base_turn), 4)
            else:
                turn_score = 0.0
            self.turn_scores.append(turn_score)

            payload: dict[str, Any] = {
                **action_res,
                "turn": self.turn,
                "remaining_turns": rem,
                "image_path": img_str,
                "pixel_delta": pixel_delta,
                "dom_diff": dom_diff,
                "network_delta": net_delta,
                "db_delta": db_delta,
                "console_errors": curr_dom.get("console_errors", []),
            }
            if name in ("ui.eval_a11y", "ui.reload"):
                payload["a11y"] = curr_dom
            else:
                payload["local_storage"] = curr_dom.get("local_storage", {})
                payload["visible_text"] = curr_dom.get("visible_text", "")[:400]

            obs_payload = {k: v for k, v in payload.items() if k != "image_path"}
            obs = {
                "role": self.obs_role,
                "name": name,
                "content": [
                    {"type": "text", "text": json.dumps(obs_payload, ensure_ascii=False)},
                    _make_image_part(img_str, self.image_part_type),
                ],
            }
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns

            # Strict final-submission rule: ending on `<tool_call>` NEVER passes!
            res = UiLoopStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name=name,
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": turn_score,
                    "turn_scores": list(self.turn_scores),
                    "tool_ok": bool(action_res.get("ok", False)),
                    "remaining_turns": rem,
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        # Final non-`<tool_call>` submission -> authoritative live verification!
        self.submitted_final = True
        final_png = self._capture_screenshot(f"t{self.turn}_final")
        self._last_screenshot_path = final_png
        ver = self._evaluate_checks(final=True)
        passed = bool(ver.get("passed"))
        final_score = float(ver.get("score", 1.0 if passed else 0.0))
        self.final_passed = passed
        self.done = True
        self.turn_scores.append(final_score)
        ver["final_passed"] = passed
        ver["submitted_final"] = True
        ver["turn_scores"] = list(self.turn_scores)
        ver["final_screenshot"] = _to_repo_rel_or_abs(final_png)

        res = UiLoopStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=passed,
            reward=final_score,
            metrics=ver,
        )
        self.history.append(res)
        return res


# ---------------------------------------------------------------------------
# 14th Interactive Environment: DesktopUiLoopEnv (Xvfb + xdotool + ffmpeg)
# ---------------------------------------------------------------------------

_XDOTOOL_KEY_ALIASES: dict[str, str] = {
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "BackSpace",
    "delete": "Delete",
    "space": "space",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "arrowup": "Up",
    "arrowdown": "Down",
    "arrowleft": "Left",
    "arrowright": "Right",
}


def _normalize_xdotool_key(key_spec: str) -> str:
    raw = str(key_spec or "").strip()
    if not raw:
        return ""
    if "+" in raw and len(raw) > 1:
        parts = [p.strip() for p in raw.split("+") if p.strip()]
        out: list[str] = []
        for idx, p in enumerate(parts):
            low = p.lower()
            if idx < len(parts) - 1:
                if low in ("ctrl", "control"):
                    out.append("ctrl")
                elif low in ("alt", "meta"):
                    out.append("alt")
                elif low == "shift":
                    out.append("shift")
                elif low in ("super", "cmd", "win"):
                    out.append("super")
                else:
                    out.append(p)
            else:
                out.append(_XDOTOOL_KEY_ALIASES.get(low, p))
        return "+".join(out)
    return _XDOTOOL_KEY_ALIASES.get(raw.lower(), raw)


def _allocate_free_x11_display() -> int:
    with _DISPLAY_ALLOC_LOCK:
        candidates = list(range(90, 250))
        random.shuffle(candidates)
        for num in candidates:
            if num in _CLAIMED_DISPLAYS:
                continue
            if Path(f"/tmp/.X{num}-lock").exists() or Path(f"/tmp/.X11-unix/X{num}").exists():
                continue
            _CLAIMED_DISPLAYS.add(num)
            return num
    raise RuntimeError("No free X11 display numbers available in range :90..:249")


def _release_x11_display(num: int | None) -> None:
    if num is None:
        return
    with _DISPLAY_ALLOC_LOCK:
        _CLAIMED_DISPLAYS.discard(num)


class DesktopUiLoopEnv:
    """Live Headless X11 (`Xvfb` + `xdotool` + `ffmpeg -f x11grab`) GUI Environment."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | None = None,
        max_turns: int = 8,
        obs_role: str = "tool",
        file_prefix: str | None = None,
        image_part_type: str = "image",
    ) -> None:
        self.row = copy.deepcopy(row)
        self.verifier: dict[str, Any] = dict(self.row.get("verifier") or {})
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.file_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(file_prefix or row.get("id") or "desktop_ui"))
        self.image_part_type = image_part_type

        self.width = int(self.verifier.get("width", 800))
        self.height = int(self.verifier.get("height", 600))
        self.app_cmd = self.verifier.get("cmd") or self.row.get("cmd")
        if not self.app_cmd:
            raise ValueError("DesktopUiLoopEnv requires verifier['cmd'] (or row['cmd'])")

        kind = str(self.verifier.get("kind") or "desktop_ui_drive")
        self.allow_edits = bool(self.verifier.get("allow_edits", kind == "desktop_ui_debug"))
        allowed_edit = self.verifier.get("allowed_edit_paths")
        self.allowed_edit_paths: set[str] | None = (
            {_normalize_rel_path(str(p)) for p in allowed_edit} if isinstance(allowed_edit, (list, tuple, set)) else None
        )

        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        self._artifact_temp_obj: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self._artifact_temp_obj = tempfile.TemporaryDirectory(prefix="desktop_ui_art_")
            self.artifact_dir = Path(self._artifact_temp_obj.name)
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.workspace_dir: Path | None = None
        self.display_num: int | None = None
        self.display_str: str = ""
        self._xvfb_proc: subprocess.Popen[Any] | None = None
        self._app_proc: subprocess.Popen[Any] | None = None
        self._stdout_log_path: Path | None = None
        self._stderr_log_path: Path | None = None

        self._last_fs_snapshot: dict[str, tuple[int, str]] = {}
        self._last_screenshot_path: Path | None = None
        self.initial_screenshot_path: Path | None = None
        self.screenshot_paths: list[Path] = []

        self.turn = 0
        self.done = False
        self.submitted_final = False
        self.final_passed = False
        self.turn_scores: list[float] = []
        self.messages: list[dict[str, Any]] = []
        self.history: list[UiLoopStepResult] = []
        self._edited_files: set[str] = set()

        self.reset()

    def _x11_env(self) -> dict[str, str]:
        run_root = self.workspace_dir.parent if self.workspace_dir is not None else None
        return _build_sanitized_ui_env(
            run_root=run_root,
            display=self.display_str,
            extra_env=self.verifier.get("env"),
        )

    def _stop_app(self) -> None:
        _terminate_process_group(self._app_proc, timeout_s=2.5)
        self._app_proc = None

    def _stop_runtime(self) -> None:
        self._stop_app()
        _terminate_process_group(self._xvfb_proc, timeout_s=2.5)
        self._xvfb_proc = None
        _release_x11_display(self.display_num)
        self.display_num = None
        self.display_str = ""
        if self._temp_dir_obj is not None:
            try:
                self._temp_dir_obj.cleanup()
            except Exception:
                pass
            self._temp_dir_obj = None
        self.workspace_dir = None

    def close(self) -> None:
        self._stop_runtime()
        if self._artifact_temp_obj is not None:
            try:
                self._artifact_temp_obj.cleanup()
            except Exception:
                pass
            self._artifact_temp_obj = None

    def __enter__(self) -> "DesktopUiLoopEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _start_xvfb(self, run_root: Path) -> None:
        xvfb_bin = shutil.which("Xvfb") or "/usr/bin/Xvfb"
        last_err = ""
        for _ in range(5):
            disp = _allocate_free_x11_display()
            disp_str = f":{disp}"
            err_log = run_root / f"xvfb_{disp}.log"
            err_f = open(err_log, "wb")
            try:
                proc = subprocess.Popen(
                    [
                        xvfb_bin,
                        disp_str,
                        "-screen",
                        "0",
                        f"{self.width}x{self.height}x24",
                        "-nolisten",
                        "tcp",
                        "-ac",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=err_f,
                    start_new_session=True,
                )
            finally:
                err_f.close()

            sock_path = Path(f"/tmp/.X11-unix/X{disp}")
            deadline = time.monotonic() + 5.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    last_err = err_log.read_text(encoding="utf-8", errors="replace")[-600:]
                    break
                if sock_path.exists():
                    ready = True
                    break
                time.sleep(0.03)
            if ready:
                self.display_num = disp
                self.display_str = disp_str
                self._xvfb_proc = proc
                return
            _terminate_process_group(proc, timeout_s=1.0)
            _release_x11_display(disp)
        raise RuntimeError(f"Failed to start Xvfb: {last_err}")

    def _launch_app(self) -> None:
        assert self.workspace_dir is not None
        self._stop_app()
        run_root = self.workspace_dir.parent
        self._stdout_log_path = run_root / "app_stdout.log"
        self._stderr_log_path = run_root / "app_stderr.log"
        out_f = open(self._stdout_log_path, "wb")
        err_f = open(self._stderr_log_path, "wb")
        try:
            use_shell = isinstance(self.app_cmd, str)
            self._app_proc = subprocess.Popen(
                self.app_cmd,
                cwd=str(self.workspace_dir),
                env=self._x11_env(),
                shell=use_shell,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
        finally:
            out_f.close()
            err_f.close()

        # Wait until at least one visible window appears (or startup timeout)
        timeout_s = float(self.verifier.get("startup_timeout_s", 5.0))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._app_proc.poll() is not None:
                break
            wins = self._query_windows()
            if wins:
                # Focus first visible window so keyboard shortcuts work cleanly
                try:
                    self._run_xdotool(["windowfocus", "--sync", str(wins[0]["id"])], check=False)
                except Exception:
                    pass
                break
            time.sleep(0.06)
        time.sleep(float(self.verifier.get("settle_s", 0.15)))

    def _run_xdotool(self, args: list[str], *, check: bool = True, timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
        xdotool_bin = shutil.which("xdotool") or "/usr/bin/xdotool"
        return subprocess.run(
            [xdotool_bin, *args],
            env=self._x11_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )

    def _query_windows(self) -> list[dict[str, Any]]:
        try:
            res = self._run_xdotool(["search", "--onlyvisible", "--name", ""], check=False, timeout=2.0)
        except Exception:
            return []
        wids = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip().isdigit()]
        windows: list[dict[str, Any]] = []
        for wid in wids[:12]:
            name = ""
            geom: dict[str, int] = {}
            try:
                nr = self._run_xdotool(["getwindowname", wid], check=False, timeout=1.5)
                name = (nr.stdout or "").strip()
                gr = self._run_xdotool(["getwindowgeometry", "--shell", wid], check=False, timeout=1.5)
                for line in (gr.stdout or "").splitlines():
                    if "=" in line:
                        k, val = line.split("=", 1)
                        if val.strip().lstrip("-").isdigit():
                            geom[k.strip().lower()] = int(val.strip())
            except Exception:
                pass
            windows.append(
                {
                    "id": wid,
                    "name": name,
                    "x": geom.get("x", 0),
                    "y": geom.get("y", 0),
                    "width": geom.get("width", 0),
                    "height": geom.get("height", 0),
                }
            )
        return windows

    def _capture_screenshot(self, tag: str) -> Path:
        ffmpeg_bin = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        out_path = self.artifact_dir / f"{self.file_prefix}_{tag}.png"
        cmd = [
            ffmpeg_bin,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "x11grab",
            "-video_size",
            f"{self.width}x{self.height}",
            "-i",
            self.display_str,
            "-frames:v",
            "1",
            str(out_path),
        ]
        res = subprocess.run(cmd, env=self._x11_env(), capture_output=True, text=True, timeout=10.0)
        if res.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg x11grab screenshot failed (rc={res.returncode}): {res.stderr.strip()}")
        info = _verify_png_valid(out_path)
        if not info.get("ok"):
            raise RuntimeError(f"Invalid desktop PNG screenshot: {info}")
        self.screenshot_paths.append(out_path)
        return out_path

    def _read_app_logs(self, max_chars: int = 1000) -> tuple[str, str]:
        out_s = ""
        err_s = ""
        if self._stdout_log_path and self._stdout_log_path.is_file():
            out_s = self._stdout_log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
        if self._stderr_log_path and self._stderr_log_path.is_file():
            err_s = self._stderr_log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
        return out_s, err_s

    def reset(self) -> list[dict[str, Any]]:
        self._stop_runtime()
        self.turn = 0
        self.done = False
        self.submitted_final = False
        self.final_passed = False
        self.turn_scores = []
        self.history = []
        self.screenshot_paths = []
        self._edited_files = set()

        self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="desktop_ui_ws_")
        run_root = Path(self._temp_dir_obj.name)
        self.workspace_dir = run_root / "workspace"
        workspace_files = _materialize_workspace(self.row, self.workspace_dir)

        try:
            self._start_xvfb(run_root)
            self._launch_app()
            init_png = self._capture_screenshot("t0_init")
            self.initial_screenshot_path = init_png
            self._last_screenshot_path = init_png
            self._last_fs_snapshot = _snapshot_workspace_files(self.workspace_dir)
            windows = self._query_windows()
        except Exception:
            self._stop_runtime()
            raise

        img_str = _to_repo_rel_or_abs(init_png)
        contract = format_desktop_ui_contract(max_turns=self.max_turns, allow_edits=self.allow_edits)
        stdout_tail, stderr_tail = self._read_app_logs(400)
        init_obs = {
            "display": self.display_str,
            "screen": [self.width, self.height],
            "workspace_files": workspace_files,
            "windows": windows,
            "app_alive": self._app_proc is not None and self._app_proc.poll() is None,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        }
        init_obs_text = "Initial live desktop state:\n" + json.dumps(init_obs, ensure_ascii=False)

        raw_msgs = list(self.row.get("messages") or [])
        has_recorded_turns = any(m.get("role") == "tool" for m in raw_msgs) or (
            sum(1 for m in raw_msgs if m.get("role") == "assistant") >= 1 and len(raw_msgs) > 2
        )
        if has_recorded_turns:
            raw_msgs = [copy.deepcopy(m) for m in raw_msgs if m.get("role") == "system"][:1]
        elif raw_msgs and raw_msgs[-1].get("role") == "assistant":
            raw_msgs = raw_msgs[:-1]
        base_msgs = copy.deepcopy(raw_msgs)

        goal_text = str(self.row.get("goal") or self.verifier.get("goal") or "").strip()
        if not base_msgs:
            user_prompt = goal_text or "Drive the live desktop GUI application to satisfy the task requirements."
            base_msgs = [
                {"role": "system", "content": "You are a multimodal desktop GUI automation and debugging agent."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{user_prompt}\n\n{init_obs_text}\n\n{contract}"},
                        _make_image_part(img_str, self.image_part_type),
                    ],
                },
            ]
        else:
            injected = False
            for m in reversed(base_msgs):
                if m.get("role") == "user":
                    c = m.get("content")
                    suffix = f"\n\n{init_obs_text}\n\n{contract}"
                    if isinstance(c, str):
                        m["content"] = [
                            {"type": "text", "text": f"{c.rstrip()}{suffix}"},
                            _make_image_part(img_str, self.image_part_type),
                        ]
                    elif isinstance(c, list):
                        c.append({"type": "text", "text": suffix})
                        c.append(_make_image_part(img_str, self.image_part_type))
                    injected = True
                    break
            if not injected:
                base_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"{goal_text}\n\n{init_obs_text}\n\n{contract}"},
                            _make_image_part(img_str, self.image_part_type),
                        ],
                    }
                )

        self.messages = base_msgs
        return list(self.messages)

    # ------------------------------------------------------------------
    # Desktop GUI Actions (Real xdotool Input Dispatch)
    # ------------------------------------------------------------------

    def _action_click(self, args: dict[str, Any], *, double: bool = False) -> dict[str, Any]:
        if "x" not in args or "y" not in args:
            return {"ok": False, "error": "ui.click requires numeric 'x' and 'y'"}
        x = int(round(float(args["x"])))
        y = int(round(float(args["y"])))
        button = str(int(args.get("button", 1)))
        if double:
            self._run_xdotool(["mousemove", "--sync", str(x), str(y), "click", "--repeat", "2", "--delay", "60", button])
            return {"ok": True, "action": "ui.double_click", "x": x, "y": y, "button": int(button)}
        self._run_xdotool(["mousemove", "--sync", str(x), str(y), "click", button])
        return {"ok": True, "action": "ui.click", "x": x, "y": y, "button": int(button)}

    def _action_drag(self, args: dict[str, Any]) -> dict[str, Any]:
        for k in ("x1", "y1", "x2", "y2"):
            if k not in args:
                return {"ok": False, "error": f"ui.drag requires '{k}'"}
        x1, y1 = int(round(float(args["x1"]))), int(round(float(args["y1"])))
        x2, y2 = int(round(float(args["x2"]))), int(round(float(args["y2"])))
        button = str(int(args.get("button", 1)))
        self._run_xdotool(
            [
                "mousemove", "--sync", str(x1), str(y1),
                "mousedown", button,
                "mousemove", "--sync", str(x2), str(y2),
                "mouseup", button,
            ]
        )
        return {"ok": True, "action": "ui.drag", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "button": int(button)}

    def _action_type(self, args: dict[str, Any]) -> dict[str, Any]:
        if "text" not in args or args["text"] is None:
            return {"ok": False, "error": "ui.type requires 'text'"}
        text_s = str(args["text"])
        delay_ms = max(0, min(100, int(args.get("delay_ms", 12))))
        if text_s:
            self._run_xdotool(["type", "--clearmodifiers", "--delay", str(delay_ms), "--", text_s], timeout=15.0)
        return {"ok": True, "action": "ui.type", "typed_len": len(text_s)}

    def _action_key(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_key = str(args.get("key") or "")
        norm = _normalize_xdotool_key(raw_key)
        if not norm:
            return {"ok": False, "error": "ui.key requires 'key'"}
        self._run_xdotool(["key", "--clearmodifiers", norm])
        return {"ok": True, "action": "ui.key", "key": norm}

    def _action_wait(self, args: dict[str, Any]) -> dict[str, Any]:
        ms = max(0, min(5000, int(args.get("ms", 250))))
        time.sleep(ms / 1000.0)
        return {"ok": True, "action": "ui.wait", "ms": ms}

    # ------------------------------------------------------------------
    # Verification & Dense Per-Turn Scoring
    # ------------------------------------------------------------------

    def _evaluate_checks(self, *, final: bool) -> dict[str, Any]:
        assert self.workspace_dir is not None
        checks, errors = _eval_file_and_sqlite_checks(self.workspace_dir, self.verifier)

        stdout_full = self._stdout_log_path.read_text(encoding="utf-8", errors="replace") if (self._stdout_log_path and self._stdout_log_path.is_file()) else ""
        stderr_full = self._stderr_log_path.read_text(encoding="utf-8", errors="replace") if (self._stderr_log_path and self._stderr_log_path.is_file()) else ""

        for idx, spec in enumerate(self.verifier.get("stdout_checks") or []):
            if not isinstance(spec, dict):
                continue
            name = str(spec.get("name") or f"stdout_check_{idx}")
            haystack = stderr_full if spec.get("stream") == "stderr" else stdout_full
            ok = True
            if "contains" in spec and str(spec["contains"]) not in haystack:
                ok = False
                errors.append(f"{name}:missing_stdout:{spec['contains']!r}")
            if "not_contains" in spec and str(spec["not_contains"]) in haystack:
                ok = False
                errors.append(f"{name}:forbidden_stdout:{spec['not_contains']!r}")
            if "regex" in spec and not re.search(str(spec["regex"]), haystack):
                ok = False
                errors.append(f"{name}:regex_mismatch:{spec['regex']!r}")
            checks[name] = ok

        ssim: float | None = None
        target_png = self.verifier.get("target_png")
        if final and target_png:
            ref_path = Path(str(target_png))
            if not ref_path.is_absolute():
                ref_path = REPO_ROOT / ref_path
            if not ref_path.is_file():
                checks["visual_ssim"] = False
                errors.append(f"missing_target_png:{ref_path}")
            elif not (self._last_screenshot_path and self._last_screenshot_path.is_file()):
                checks["visual_ssim"] = False
                errors.append("missing_candidate_screenshot")
            else:
                ssim = round(_compute_ssim(self._last_screenshot_path, ref_path), 6)
                min_ssim = float(self.verifier.get("min_ssim", 0.85))
                ok_ssim = ssim >= min_ssim
                checks["visual_ssim"] = ok_ssim
                if not ok_ssim:
                    errors.append(f"visual_ssim:{ssim}<{min_ssim}")

        if final and bool(self.verifier.get("require_visual_change", False)):
            delta = _image_pixel_delta(self.initial_screenshot_path, self._last_screenshot_path)
            ok_vis = delta is not None and delta > 0.0
            checks["visual_change"] = ok_vis
            if not ok_vis:
                errors.append("visual_change:no_pixel_change")

        custom_fn = self.verifier.get("custom_check")
        if callable(custom_fn):
            custom_res = custom_fn(self)
            if isinstance(custom_res, dict):
                ok_custom = bool(custom_res.get("passed"))
                checks["custom_check"] = ok_custom
                if not ok_custom:
                    errors.append(f"custom_check:{custom_res.get('error', 'failed')}")
            else:
                checks["custom_check"] = bool(custom_res)

        total = len(checks)
        passed_count = sum(1 for ok in checks.values() if ok)
        all_passed = (total > 0 and passed_count == total)
        raw_frac = (passed_count / total) if total > 0 else 0.0
        score = 1.0 if (final and all_passed) else round(raw_frac * (0.95 if not final else 0.90), 4)
        out: dict[str, Any] = {
            "passed": all_passed,
            "score": score,
            "checks": checks,
            "failed_checks": [k for k, ok in checks.items() if not ok],
            "errors": errors,
            "edited_files": sorted(self._edited_files),
            "app_alive": self._app_proc is not None and self._app_proc.poll() is None,
        }
        if ssim is not None:
            out["ssim"] = ssim
        return out

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    def step(self, assistant_text: str, *, thinking: str | None = None) -> UiLoopStepResult:
        if self.done:
            raise RuntimeError("DesktopUiLoopEnv episode is already done")
        assert self.workspace_dir is not None

        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)
        rem = max(0, self.max_turns - self.turn)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"

        if parse_err is not None:
            payload = {"ok": False, "error": parse_err, "remaining_turns": rem}
            obs = {"role": self.obs_role, "name": "desktop_ui", "content": json.dumps(payload, ensure_ascii=False)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            self.turn_scores.append(0.0)
            res = UiLoopStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name="desktop_ui",
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": 0.0,
                    "turn_scores": list(self.turn_scores),
                    "reason": parse_err,
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            name, args = parsed_call
            prev_png = self._last_screenshot_path
            prev_fs = self._last_fs_snapshot

            try:
                if name == "ui.click":
                    action_res = self._action_click(args, double=False)
                elif name == "ui.double_click":
                    action_res = self._action_click(args, double=True)
                elif name == "ui.drag":
                    action_res = self._action_drag(args)
                elif name == "ui.type":
                    action_res = self._action_type(args)
                elif name == "ui.key":
                    action_res = self._action_key(args)
                elif name == "ui.wait":
                    action_res = self._action_wait(args)
                elif name == "repo.read":
                    action_res = _tool_repo_read(self.workspace_dir, args)
                elif name == "repo.edit":
                    if not self.allow_edits:
                        action_res = {"ok": False, "error": "repo.edit_disabled_for_task"}
                    else:
                        action_res = _tool_repo_edit(
                            self.workspace_dir,
                            args,
                            allowed_edit_paths=self.allowed_edit_paths,
                        )
                        if action_res.get("ok"):
                            self._edited_files.update(action_res.get("edited_files") or [])
                elif name == "ui.relaunch":
                    self._launch_app()
                    action_res = {"ok": True, "action": "ui.relaunch", "windows": self._query_windows()}
                else:
                    action_res = {
                        "ok": False,
                        "error": f"unknown_tool:{name}",
                        "allowed_tools": list(ALLOWED_DESKTOP_UI_TOOLS),
                    }
            except Exception as exc:
                action_res = {"ok": False, "action": name, "error": str(exc)}

            # Brief settle so X11 repaints & disk writes flush
            time.sleep(0.10)
            new_png = self._capture_screenshot(f"t{self.turn}_{re.sub(r'[^a-zA-Z0-9]+', '_', name)}")
            pixel_delta = _image_pixel_delta(prev_png, new_png)
            self._last_screenshot_path = new_png
            img_str = _to_repo_rel_or_abs(new_png)

            curr_fs = _snapshot_workspace_files(self.workspace_dir)
            fs_delta = _diff_workspace_snapshots(prev_fs, curr_fs)
            self._last_fs_snapshot = curr_fs
            stdout_tail, stderr_tail = self._read_app_logs(400)

            progress = self._evaluate_checks(final=False)
            if action_res.get("ok"):
                base_turn = float(progress.get("score", 0.0))
                if base_turn <= 0.0:
                    has_fs = any(fs_delta.values())
                    base_turn = 0.15 if (pixel_delta and pixel_delta > 0.0) or has_fs else 0.05
                turn_score = round(min(0.95, base_turn), 4)
            else:
                turn_score = 0.0
            self.turn_scores.append(turn_score)

            payload = {
                **action_res,
                "turn": self.turn,
                "remaining_turns": rem,
                "image_path": img_str,
                "pixel_delta": pixel_delta,
                "workspace_delta": fs_delta,
                "app_alive": self._app_proc is not None and self._app_proc.poll() is None,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            }
            obs_payload = {k: v for k, v in payload.items() if k != "image_path"}
            obs = {
                "role": self.obs_role,
                "name": name,
                "content": [
                    {"type": "text", "text": json.dumps(obs_payload, ensure_ascii=False)},
                    _make_image_part(img_str, self.image_part_type),
                ],
            }
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns

            # Strict final-submission rule: ending on `<tool_call>` NEVER passes!
            res = UiLoopStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name=name,
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": turn_score,
                    "turn_scores": list(self.turn_scores),
                    "tool_ok": bool(action_res.get("ok", False)),
                    "remaining_turns": rem,
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        # Final non-`<tool_call>` submission -> authoritative verification!
        self.submitted_final = True
        final_png = self._capture_screenshot(f"t{self.turn}_final")
        self._last_screenshot_path = final_png
        ver = self._evaluate_checks(final=True)
        passed = bool(ver.get("passed"))
        final_score = float(ver.get("score", 1.0 if passed else 0.0))
        self.final_passed = passed
        self.done = True
        self.turn_scores.append(final_score)
        ver["final_passed"] = passed
        ver["submitted_final"] = True
        ver["turn_scores"] = list(self.turn_scores)
        ver["final_screenshot"] = _to_repo_rel_or_abs(final_png)

        res = UiLoopStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=passed,
            reward=final_score,
            metrics=ver,
        )
        self.history.append(res)
        return res


__all__ = [
    "ALLOWED_BROWSER_UI_TOOLS",
    "ALLOWED_DESKTOP_UI_TOOLS",
    "BROWSER_UI_LOOP_KINDS",
    "BrowserUiLoopEnv",
    "DESKTOP_UI_LOOP_KINDS",
    "DesktopUiLoopEnv",
    "TOOL_CALL_CLOSE",
    "TOOL_CALL_OPEN",
    "UI_INTERACTION_LOOP_KINDS",
    "UiLoopStepResult",
    "format_browser_ui_contract",
    "format_desktop_ui_contract",
    "format_tool_call",
    "parse_tool_call",
]
