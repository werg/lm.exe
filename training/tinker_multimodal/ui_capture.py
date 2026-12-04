"""Joint Browser CDP + Desktop Xvfb/strace UI & OS Effect Recorder (`ui_capture.py`).

Records real live multi-step GUI interactions and visual-functional repair trajectories
on unmodified real OSS web & desktop applications using:
  - `BrowserUiLoopEnv` (live headless Google Chrome CDP + screenshots + DOM/ARIA +
    Network/Console/localStorage/Workspace-FS/SQLite deltas)
  - `DesktopUiLoopEnv` (live isolated `Xvfb` + `xdotool` + `ffmpeg -f x11grab` +
    window geometry + workspace FS/SQLite deltas + optional `strace` kernel file effects)

Key entrypoints:
  - `record_browser_ui_episode(...)` -> verified multimodal `ImageChunk`-compatible row
  - `record_desktop_ui_episode(...)` -> verified multimodal `ImageChunk`-compatible row
  - `build_ui_debug_counterfactual(...)` -> proves FAIL on buggy, PASS on gold after
    `repo.edit` + `ui.reload`/`ui.relaunch`, emits verified `*_ui_debug` row
  - `replay_ui_episode(...)` -> authoritative live Chrome/`Xvfb` replayer for gold &
    negative/candidate trajectories with guaranteed zero leaked processes
"""

from __future__ import annotations

import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import tempfile
import time
from typing import Any, Sequence

import urllib.parse

from PIL import Image

from .ui_interaction_env import (
    BROWSER_UI_LOOP_KINDS,
    DESKTOP_UI_LOOP_KINDS,
    REPO_ROOT,
    BrowserUiLoopEnv,
    DesktopUiLoopEnv,
    _diff_workspace_snapshots,
    _image_pixel_delta,
    _snapshot_workspace_files,
    _verify_png_valid,
    format_tool_call,
    parse_tool_call,
)
from .visual_tool_wire import _to_repo_rel_or_abs

BROWSER_UI_SCHEMA = "lm-exe-browser-ui/v1"
DESKTOP_UI_SCHEMA = "lm-exe-desktop-ui/v1"

_SQLITE_MAGIC = b"SQLite format 3\x00"


# ---------------------------------------------------------------------------
# Workspace Packing, Bounded PNG Persistence, SQLite & Strace Effect Helpers
# ---------------------------------------------------------------------------


def encode_workspace_files_gz_b64(workspace_files: dict[str, str]) -> str:
    """Deterministically pack workspace files into a compact gzip+base64 payload."""
    ordered = {str(k): str(v) for k, v in sorted(workspace_files.items())}
    raw = json.dumps(ordered, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def decode_workspace_files_gz_b64(payload: str) -> dict[str, str]:
    raw = gzip.decompress(base64.b64decode(payload)).decode("utf-8")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("workspace_files_gz_b64 must decode to a JSON object")
    return {str(k): str(v) for k, v in obj.items()}


def persist_bounded_png(
    src_png: Path,
    dst_png: Path,
    *,
    max_width: int = 800,
    max_height: int = 600,
) -> dict[str, Any]:
    """Copy/downscale `src_png` to a crisp bounded RGB PNG at `dst_png` and validate it."""
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_png) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w > max_width or h > max_height:
            scale = min(float(max_width) / float(max(1, w)), float(max_height) / float(max(1, h)))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
        rgb.save(dst_png, format="PNG", optimize=True)

    info = _verify_png_valid(dst_png)
    if not info.get("ok"):
        raise RuntimeError(f"Persisted PNG invalid ({dst_png}): {info}")
    digest = hashlib.sha256(dst_png.read_bytes()).hexdigest()[:16]
    return {
        "path": _to_repo_rel_or_abs(dst_png),
        "width": int(info["width"]),
        "height": int(info["height"]),
        "bytes": int(info["bytes"]),
        "pixel_mean": float(info["pixel_mean"]),
        "pixel_std": float(info["pixel_std"]),
        "non_blank": bool(info["non_blank"]),
        "sha256_16": digest,
    }


def _is_sqlite_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 16:
            return False
        with path.open("rb") as fh:
            return fh.read(16) == _SQLITE_MAGIC
    except Exception:
        return False


def _canon_sqlite_value(val: Any) -> Any:
    if isinstance(val, bytes):
        return {"__bytes_b64__": base64.b64encode(val).decode("ascii")}
    if isinstance(val, (int, float, str, bool)) or val is None:
        return val
    return str(val)


def snapshot_sqlite_dbs(workspace_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Capture full-table canonical row digests, exact row counts, and full schema DDL for every SQLite DB.

    Hashes ALL rows (no row-count truncation cap!) plus `sqlite_master` tables/indexes/triggers/views
    so mutating row 250+ or dropping a unique index ALWAYS produces a non-empty delta.
    """
    out: dict[str, dict[str, Any]] = {}
    if workspace_dir is None or not workspace_dir.is_dir():
        return out
    for p in sorted(workspace_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(workspace_dir).as_posix()
        if rel.startswith("."):
            continue
        if p.suffix.lower() not in (".db", ".sqlite", ".sqlite3") and not _is_sqlite_file(p):
            continue
        if not _is_sqlite_file(p):
            continue
        tables: dict[str, dict[str, Any]] = {}
        schema_objects: list[dict[str, Any]] = []
        try:
            conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=2.0)
            try:
                schema_rows = conn.execute(
                    "SELECT type, name, tbl_name, sql FROM sqlite_master "
                    "WHERE type IN ('table', 'index', 'trigger', 'view') "
                    "AND name NOT LIKE 'sqlite_%' "
                    "ORDER BY type, name"
                ).fetchall()
                for obj_type, obj_name, tbl_name, sql in schema_rows:
                    schema_objects.append(
                        {
                            "type": str(obj_type),
                            "name": str(obj_name),
                            "tbl_name": str(tbl_name or ""),
                            "sql": str(sql or "").strip(),
                        }
                    )

                table_names = [
                    obj["name"] for obj in schema_objects if obj["type"] == "table"
                ]
                for tname in table_names:
                    safe_t = tname.replace('"', '""')
                    cur = conn.execute(f'SELECT * FROM "{safe_t}"')
                    row_digests: list[str] = []
                    sample_rows: list[list[Any]] = []
                    row_count = 0
                    for row in cur:
                        canon_row = [_canon_sqlite_value(v) for v in row]
                        canon_json = json.dumps(canon_row, ensure_ascii=False, separators=(",", ":"))
                        row_digests.append(hashlib.sha256(canon_json.encode("utf-8")).hexdigest())
                        if row_count < 10:
                            sample_rows.append(canon_row)
                        row_count += 1
                    row_digests.sort()
                    table_sha = hashlib.sha256("\n".join(row_digests).encode("utf-8")).hexdigest()
                    tables[tname] = {
                        "row_count": row_count,
                        "rows_sha256": table_sha,
                        "sample_rows": sample_rows,
                    }
            finally:
                conn.close()
        except Exception as exc:
            out[rel] = {"error": str(exc)}
            continue
        schema_sha = hashlib.sha256(
            json.dumps(schema_objects, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        out[rel] = {
            "schema_sha256": schema_sha,
            "schema_objects": schema_objects,
            "tables": tables,
        }
    return out


def diff_sqlite_snapshots(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute full-table semantic & schema-DDL delta between two SQLite snapshots."""
    changed_dbs: dict[str, Any] = {}
    all_dbs = sorted(set(before.keys()) | set(after.keys()))
    for db_rel in all_dbs:
        b_db = before.get(db_rel) or {}
        a_db = after.get(db_rel) or {}
        if b_db == a_db:
            continue
        if "error" in b_db or "error" in a_db:
            changed_dbs[db_rel] = {"before_error": b_db.get("error"), "after_error": a_db.get("error")}
            continue

        b_schema_sha = b_db.get("schema_sha256")
        a_schema_sha = a_db.get("schema_sha256")
        schema_changed = b_schema_sha != a_schema_sha

        b_objs = {(o["type"], o["name"]): o for o in (b_db.get("schema_objects") or []) if isinstance(o, dict)}
        a_objs = {(o["type"], o["name"]): o for o in (a_db.get("schema_objects") or []) if isinstance(o, dict)}
        schema_diff: dict[str, Any] = {}
        if schema_changed:
            added = [a_objs[k] for k in sorted(a_objs) if k not in b_objs]
            removed = [b_objs[k] for k in sorted(b_objs) if k not in a_objs]
            modified = [
                {"before": b_objs[k], "after": a_objs[k]}
                for k in sorted(a_objs)
                if k in b_objs and b_objs[k] != a_objs[k]
            ]
            schema_diff = {
                "before_schema_sha256": b_schema_sha,
                "after_schema_sha256": a_schema_sha,
                "added": added,
                "removed": removed,
                "modified": modified,
            }

        b_tbls = b_db.get("tables") or {}
        a_tbls = a_db.get("tables") or {}
        tbl_deltas: dict[str, Any] = {}
        for tname in sorted(set(b_tbls.keys()) | set(a_tbls.keys())):
            bt = b_tbls.get(tname) or {}
            at = a_tbls.get(tname) or {}
            if bt.get("row_count") != at.get("row_count") or bt.get("rows_sha256") != at.get("rows_sha256"):
                tbl_deltas[tname] = {
                    "before_count": int(bt.get("row_count", 0)) if bt else 0,
                    "after_count": int(at.get("row_count", 0)) if at else 0,
                    "before_rows_sha256": bt.get("rows_sha256"),
                    "after_rows_sha256": at.get("rows_sha256"),
                    "after_rows_sample": list(at.get("sample_rows") or [])[:10],
                }

        if schema_changed or tbl_deltas:
            entry: dict[str, Any] = {
                "schema_changed": schema_changed,
                "tables": tbl_deltas,
            }
            if schema_changed:
                entry["schema_diff"] = schema_diff
            changed_dbs[db_rel] = entry
    return changed_dbs


def _diff_local_storage(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, Any]:
    b = dict(before or {})
    a = dict(after or {})
    added = {k: a[k] for k in sorted(a) if k not in b}
    modified = {k: {"before": b[k], "after": a[k]} for k in sorted(a) if k in b and b[k] != a[k]}
    removed = sorted(k for k in b if k not in a)
    return {"added": added, "modified": modified, "removed": removed}


def _read_changed_file_previews(
    workspace_dir: Path | None,
    fs_delta: dict[str, list[str]],
    *,
    max_files: int = 4,
    max_chars: int = 300,
) -> dict[str, str]:
    previews: dict[str, str] = {}
    if workspace_dir is None:
        return previews
    changed = list(fs_delta.get("created") or []) + list(fs_delta.get("modified") or [])
    for rel in changed[:max_files]:
        p = workspace_dir / rel
        if not p.is_file() or _is_sqlite_file(p):
            continue
        try:
            raw = p.read_bytes()
            if b"\x00" in raw[:512]:
                continue
            previews[rel] = raw.decode("utf-8", errors="replace")[:max_chars]
        except Exception:
            continue
    return previews


_STRACE_FILE_RE = re.compile(
    r"^\s*(?:\d+\s+)?(openat|open|creat|rename|renameat|renameat2|unlink|unlinkat|mkdir|mkdirat)\((.+)\)\s*=\s*(-?\d+)"
)
_STRACE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


def parse_strace_file_effects(
    strace_log_path: Path | None,
    workspace_dir: Path | None,
    *,
    start_offset: int = 0,
    max_events: int = 40,
) -> tuple[list[dict[str, Any]], int]:
    """Parse newly appended `strace` file syscalls scoped strictly inside `workspace_dir`."""
    if strace_log_path is None or workspace_dir is None or not strace_log_path.is_file():
        return [], start_offset
    try:
        data = strace_log_path.read_bytes()
    except Exception:
        return [], start_offset
    new_offset = len(data)
    if new_offset <= start_offset:
        return [], new_offset

    chunk = data[start_offset:new_offset].decode("utf-8", errors="replace")
    ws_root = workspace_dir.resolve()
    ws_prefix = str(ws_root).rstrip("/") + "/"
    events: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()

    for line in chunk.splitlines():
        m = _STRACE_FILE_RE.match(line)
        if not m:
            continue
        op, arg_str, rc_s = m.group(1), m.group(2), m.group(3)
        rc = int(rc_s)
        quoted = _STRACE_QUOTED_RE.findall(arg_str)
        if not quoted:
            continue
        rel_paths: list[str] = []
        for raw_p in quoted:
            p_str = raw_p.replace('\\"', '"').replace("\\\\", "\\")
            if p_str.startswith(ws_prefix):
                rel = p_str[len(ws_prefix) :]
            elif not p_str.startswith("/") and not p_str.startswith("."):
                # Relative path resolved against workspace cwd
                cand = (ws_root / p_str).resolve()
                try:
                    rel = cand.relative_to(ws_root).as_posix()
                except ValueError:
                    continue
            else:
                continue
            if not rel or rel.startswith(".") or "__pycache__" in rel:
                continue
            rel_paths.append(rel)
        if not rel_paths:
            continue
        key = (op, rel_paths[0], rc)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        ev: dict[str, Any] = {"op": op, "path": rel_paths[0], "rc": rc}
        if len(rel_paths) > 1:
            ev["dst_path"] = rel_paths[1]
        if op in ("openat", "open") and ("O_WRONLY" in arg_str or "O_RDWR" in arg_str or "O_CREAT" in arg_str):
            ev["mode"] = "write"
        elif op in ("openat", "open"):
            ev["mode"] = "read"
        events.append(ev)
        if len(events) >= max_events:
            break
    return events, new_offset


def _normalize_action_to_text(action: dict[str, Any] | str) -> tuple[str, dict[str, Any], str]:
    """Convert an action spec (`{'name', 'arguments'}` or `<tool_call>` string) to canonical text."""
    if isinstance(action, str):
        parsed = parse_tool_call(action)
        if parsed is None:
            raise ValueError(f"Expected a <tool_call> action string, got: {action[:120]!r}")
        name, args = parsed
        return name, dict(args), action
    if not isinstance(action, dict) or not action.get("name"):
        raise ValueError(f"Action must be a dict with 'name' or a <tool_call> string, got: {action!r}")
    name = str(action["name"])
    args = dict(action.get("arguments") or {})
    return name, args, format_tool_call(name, args)


def _rewrite_message_image_path(msg: dict[str, Any], persisted_rel_path: str) -> dict[str, Any]:
    """Replace the `image_path` inside a message with `persisted_rel_path`."""
    m = copy.deepcopy(msg)
    content = m.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "image_path":
                    part["path"] = persisted_rel_path
                elif part.get("type") == "image":
                    part["type"] = "image_path"
                    part.pop("image", None)
                    part["path"] = persisted_rel_path
    return m


def _extract_assistant_turns(row: dict[str, Any]) -> list[str]:
    turns: list[str] = []
    for msg in row.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        c = msg.get("content")
        if isinstance(c, list):
            txt = "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            turns.append(txt.strip())
        else:
            turns.append(str(c or "").strip())
    return turns


def _build_env_row(
    *,
    episode_id: str,
    goal: str,
    verifier: dict[str, Any],
    workspace_files: dict[str, str] | None = None,
    workspace_files_gz_b64: str | None = None,
) -> dict[str, Any]:
    v = copy.deepcopy(verifier)
    if workspace_files_gz_b64:
        v["workspace_files_gz_b64"] = workspace_files_gz_b64
        v.pop("workspace_files", None)
    elif workspace_files is not None:
        v["workspace_files_gz_b64"] = encode_workspace_files_gz_b64(workspace_files)
        v.pop("workspace_files", None)
    return {
        "id": episode_id,
        "goal": goal,
        "verifier": v,
    }


def _wrap_cmd_with_strace(cmd: str | list[str], strace_log_path: Path) -> list[str] | str:
    strace_bin = shutil.which("strace") or "/usr/bin/strace"
    prefix = [
        strace_bin,
        "-f",
        "-e",
        "trace=openat,open,creat,rename,renameat,renameat2,unlink,unlinkat,mkdir,mkdirat",
        "-o",
        str(strace_log_path),
    ]
    if isinstance(cmd, list):
        return [*prefix, *[str(x) for x in cmd]]
    return " ".join(shlex.quote(x) for x in prefix) + " " + str(cmd)


# ---------------------------------------------------------------------------
# 1. Browser UI Episode Recorder (Headless Chrome CDP + Joint Effect Capture)
# ---------------------------------------------------------------------------


def record_browser_ui_episode(
    *,
    episode_id: str,
    goal: str,
    workspace_files: dict[str, str],
    verifier: dict[str, Any],
    actions: Sequence[dict[str, Any] | str],
    final_answer: str,
    screenshots_dir: Path,
    metadata: dict[str, Any] | None = None,
    split: str = "train",
    track: str = "wave42-browser-ui-drive",
    max_turns: int | None = None,
    max_png_width: int = 800,
    max_png_height: int = 600,
    verify_replay: bool = True,
) -> dict[str, Any]:
    """Run a verified multi-step interaction in `BrowserUiLoopEnv` and record all screenshots & effects."""
    screenshots_dir = Path(screenshots_dir)
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(episode_id))

    v_clean = copy.deepcopy(verifier)
    v_clean.setdefault("kind", "browser_ui_drive")
    v_clean.setdefault("width", 800)
    v_clean.setdefault("height", 600)
    v_clean.setdefault("entry_path", "index.html")
    ws_gz = encode_workspace_files_gz_b64(workspace_files)
    v_clean["workspace_files_gz_b64"] = ws_gz
    v_clean.pop("workspace_files", None)

    eff_max_turns = max(int(max_turns or 0), len(actions) + 2, 6)
    v_clean["max_turns"] = eff_max_turns
    env_row = _build_env_row(
        episode_id=episode_id,
        goal=goal,
        verifier=v_clean,
        workspace_files_gz_b64=ws_gz,
    )

    recorded_steps: list[dict[str, Any]] = []
    persisted_image_paths: list[str] = []
    screenshot_stats: list[dict[str, Any]] = []
    network_events_all: list[dict[str, Any]] = []
    final_metrics: dict[str, Any] = {}
    recorded_messages: list[dict[str, Any]] = []

    with BrowserUiLoopEnv(
        env_row,
        max_turns=eff_max_turns,
        obs_role="tool",
        file_prefix=safe_id,
        image_part_type="image_path",
    ) as env:
        # Enable real CDP Network domain tracking for per-step network effect capture
        net_req_urls: dict[str, dict[str, Any]] = {}

        def _on_net_event(ev: dict[str, Any]) -> None:
            method = ev.get("method")
            params = ev.get("params") or {}
            if method == "Network.requestWillBeSent":
                req_id = str(params.get("requestId") or "")
                req = params.get("request") or {}
                rec = {
                    "type": "request",
                    "request_id": req_id,
                    "method": str(req.get("method") or "GET"),
                    "url": str(req.get("url") or "")[:240],
                    "resource_type": str(params.get("type") or ""),
                }
                net_req_urls[req_id] = rec
                network_events_all.append(rec)
            elif method == "Network.responseReceived":
                req_id = str(params.get("requestId") or "")
                resp = params.get("response") or {}
                network_events_all.append(
                    {
                        "type": "response",
                        "request_id": req_id,
                        "url": str(resp.get("url") or "")[:240],
                        "status": int(resp.get("status") or 0),
                        "mime_type": str(resp.get("mimeType") or ""),
                    }
                )
            elif method == "Network.loadingFailed":
                req_id = str(params.get("requestId") or "")
                network_events_all.append(
                    {
                        "type": "failed",
                        "request_id": req_id,
                        "url": str((net_req_urls.get(req_id) or {}).get("url") or "")[:240],
                        "error": str(params.get("errorText") or "loading_failed"),
                    }
                )

        if env._cdp is not None:
            try:
                env._cdp.add_event_callback(_on_net_event)
                env._cdp.send("Network.enable")
            except Exception:
                pass

        # Persist initial t0 screenshot
        assert env.initial_screenshot_path is not None
        t0_dst = screenshots_dir / f"{safe_id}_t0_init.png"
        t0_meta = persist_bounded_png(
            env.initial_screenshot_path,
            t0_dst,
            max_width=max_png_width,
            max_height=max_png_height,
        )
        persisted_image_paths.append(t0_meta["path"])
        screenshot_stats.append({"tag": "t0_init", **t0_meta})

        # Copy initial [system, user] messages and rewrite t0 image_path to persisted path
        for msg in env.messages:
            if msg.get("role") == "user":
                recorded_messages.append(_rewrite_message_image_path(msg, t0_meta["path"]))
            else:
                recorded_messages.append(copy.deepcopy(msg))

        prev_persisted_png = t0_meta["path"]
        prev_ls = copy.deepcopy((env._last_dom_snapshot or {}).get("local_storage") or {})
        prev_fs = _snapshot_workspace_files(env.workspace_dir)
        prev_db = snapshot_sqlite_dbs(env.workspace_dir)

        for idx, raw_action in enumerate(actions, start=1):
            tool_name, tool_args, call_text = _normalize_action_to_text(raw_action)
            console_before_n = len(env.console_logs)
            console_err_before_n = len(env.console_errors)
            net_before_n = len(network_events_all)

            step_res = env.step(call_text)
            if not step_res.tool_result.get("ok"):
                raise RuntimeError(
                    f"Browser UI recording step {idx} ({tool_name}) failed for {episode_id}: {step_res.tool_result}"
                )

            assert env._last_screenshot_path is not None
            step_tag = f"t{idx}_{re.sub(r'[^a-zA-Z0-9]+', '_', tool_name)}"
            step_dst = screenshots_dir / f"{safe_id}_{step_tag}.png"
            step_png_meta = persist_bounded_png(
                env._last_screenshot_path,
                step_dst,
                max_width=max_png_width,
                max_height=max_png_height,
            )
            persisted_image_paths.append(step_png_meta["path"])
            screenshot_stats.append({"tag": step_tag, **step_png_meta})

            curr_ls = copy.deepcopy((env._last_dom_snapshot or {}).get("local_storage") or {})
            ls_delta = _diff_local_storage(prev_ls, curr_ls)
            prev_ls = curr_ls

            curr_fs = _snapshot_workspace_files(env.workspace_dir)
            fs_delta = _diff_workspace_snapshots(prev_fs, curr_fs)
            file_previews = _read_changed_file_previews(env.workspace_dir, fs_delta)
            prev_fs = curr_fs

            curr_db = snapshot_sqlite_dbs(env.workspace_dir)
            db_delta = diff_sqlite_snapshots(prev_db, curr_db)
            prev_db = curr_db

            step_console = list(env.console_logs[console_before_n:])
            step_console_errs = list(env.console_errors[console_err_before_n:])
            step_net = list(network_events_all[net_before_n:])

            recorded_steps.append(
                {
                    "step_index": idx,
                    "before_png": prev_persisted_png,
                    "action": {"name": tool_name, "arguments": tool_args},
                    "after_png": step_png_meta["path"],
                    "pixel_delta": step_res.tool_result.get("pixel_delta"),
                    "dom_aria_delta": step_res.tool_result.get("dom_diff") or {},
                    "localStorage_delta": ls_delta,
                    "console_events": step_console,
                    "console_errors": step_console_errs,
                    "network_events": step_net,
                    "file_effects": {**fs_delta, "previews": file_previews},
                    "db_effects": db_delta,
                    "tool_ok": bool(step_res.tool_result.get("ok")),
                    "turn_score": float(step_res.metrics.get("score", 0.0)),
                }
            )
            prev_persisted_png = step_png_meta["path"]

            recorded_messages.append({"role": "assistant", "content": call_text})
            assert step_res.observation_message is not None
            recorded_messages.append(_rewrite_message_image_path(step_res.observation_message, step_png_meta["path"]))

        # Final non-<tool_call> submission -> live verification!
        final_clean = str(final_answer or "Completed the browser UI task and verified the final state.").strip()
        if parse_tool_call(final_clean) is not None:
            raise ValueError("final_answer must NOT contain a <tool_call>")
        final_res = env.step(final_clean)
        recorded_messages.append({"role": "assistant", "content": final_clean})
        final_metrics = copy.deepcopy(final_res.metrics)

        if not final_res.passed:
            raise RuntimeError(
                f"Browser UI episode {episode_id} FAILED live verification on gold actions: {final_metrics}"
            )

    effect_summary = {
        "num_steps": len(recorded_steps),
        "num_screenshots": len(persisted_image_paths),
        "dom_text_changes": sum(1 for s in recorded_steps if (s.get("dom_aria_delta") or {}).get("text_changed")),
        "localStorage_mutations": sum(
            1
            for s in recorded_steps
            if any((s.get("localStorage_delta") or {}).get(k) for k in ("added", "modified", "removed"))
        ),
        "console_events_count": sum(len(s.get("console_events") or []) for s in recorded_steps),
        "network_events_count": sum(len(s.get("network_events") or []) for s in recorded_steps),
        "file_mutations": sum(
            len((s.get("file_effects") or {}).get("created") or [])
            + len((s.get("file_effects") or {}).get("modified") or [])
            for s in recorded_steps
        ),
        "db_mutations": sum(len(s.get("db_effects") or {}) for s in recorded_steps),
        "nonzero_pixel_steps": sum(1 for s in recorded_steps if (s.get("pixel_delta") or 0.0) > 0.0),
    }

    row_meta = copy.deepcopy(metadata or {})
    row_meta["realOss"] = True
    row_meta["capture_engine"] = "ui_capture_v1_browser_cdp"
    row_meta["screenshot_stats"] = screenshot_stats
    row_meta["final_checks"] = final_metrics.get("checks") or {}

    row: dict[str, Any] = {
        "schema": BROWSER_UI_SCHEMA,
        "id": episode_id,
        "split": split,
        "track": track,
        "language": str(row_meta.get("language") or "javascript"),
        "goal": goal,
        "messages": recorded_messages,
        "image_paths": persisted_image_paths,
        "recorded_steps": recorded_steps,
        "effect_summary": effect_summary,
        "verifier": v_clean,
        "metadata": row_meta,
    }

    if verify_replay:
        replay_res = replay_ui_episode(row)
        if not replay_res.get("passed"):
            raise RuntimeError(
                f"Browser UI episode {episode_id} failed live gold replay check: {replay_res}"
            )
        row["metadata"]["replay_verified"] = True
        row["metadata"]["replay_reward"] = float(replay_res.get("reward", 0.0))

    return row


# ---------------------------------------------------------------------------
# 2. Desktop UI Episode Recorder (Xvfb + xdotool + ffmpeg + strace/FS/DB)
# ---------------------------------------------------------------------------


def record_desktop_ui_episode(
    *,
    episode_id: str,
    goal: str,
    workspace_files: dict[str, str],
    verifier: dict[str, Any],
    actions: Sequence[dict[str, Any] | str],
    final_answer: str,
    screenshots_dir: Path,
    metadata: dict[str, Any] | None = None,
    split: str = "train",
    track: str = "wave42-desktop-ui-drive",
    max_turns: int | None = None,
    max_png_width: int = 800,
    max_png_height: int = 600,
    enable_strace: bool = True,
    verify_replay: bool = True,
) -> dict[str, Any]:
    """Run a verified multi-step interaction in `DesktopUiLoopEnv` and record screenshots + OS/FS/DB effects."""
    screenshots_dir = Path(screenshots_dir)
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(episode_id))

    v_clean = copy.deepcopy(verifier)
    v_clean.setdefault("kind", "desktop_ui_drive")
    v_clean.setdefault("width", 800)
    v_clean.setdefault("height", 600)
    if not v_clean.get("cmd"):
        raise ValueError("record_desktop_ui_episode requires verifier['cmd']")
    ws_gz = encode_workspace_files_gz_b64(workspace_files)
    v_clean["workspace_files_gz_b64"] = ws_gz
    v_clean.pop("workspace_files", None)

    # Optionally wrap ONLY the recording command with lightweight file-only `strace -f`
    use_strace = bool(enable_strace and shutil.which("strace"))
    strace_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    strace_log_path: Path | None = None
    v_rec = copy.deepcopy(v_clean)
    if use_strace:
        strace_tmp_dir = tempfile.TemporaryDirectory(prefix="ui_cap_strace_")
        strace_log_path = Path(strace_tmp_dir.name) / "app_strace.log"
        v_rec["cmd"] = _wrap_cmd_with_strace(v_clean["cmd"], strace_log_path)

    eff_max_turns = max(int(max_turns or 0), len(actions) + 2, 6)
    v_clean["max_turns"] = eff_max_turns
    v_rec["max_turns"] = eff_max_turns
    env_row = _build_env_row(
        episode_id=episode_id,
        goal=goal,
        verifier=v_rec,
        workspace_files_gz_b64=ws_gz,
    )

    recorded_steps: list[dict[str, Any]] = []
    persisted_image_paths: list[str] = []
    screenshot_stats: list[dict[str, Any]] = []
    final_metrics: dict[str, Any] = {}
    recorded_messages: list[dict[str, Any]] = []

    try:
        with DesktopUiLoopEnv(
            env_row,
            max_turns=eff_max_turns,
            obs_role="tool",
            file_prefix=safe_id,
            image_part_type="image_path",
        ) as env:
            assert env.initial_screenshot_path is not None
            t0_dst = screenshots_dir / f"{safe_id}_t0_init.png"
            t0_meta = persist_bounded_png(
                env.initial_screenshot_path,
                t0_dst,
                max_width=max_png_width,
                max_height=max_png_height,
            )
            persisted_image_paths.append(t0_meta["path"])
            screenshot_stats.append({"tag": "t0_init", **t0_meta})

            for msg in env.messages:
                if msg.get("role") == "user":
                    recorded_messages.append(_rewrite_message_image_path(msg, t0_meta["path"]))
                else:
                    recorded_messages.append(copy.deepcopy(msg))

            prev_persisted_png = t0_meta["path"]
            prev_fs = _snapshot_workspace_files(env.workspace_dir)
            prev_db = snapshot_sqlite_dbs(env.workspace_dir)
            prev_stdout_len = len(
                env._stdout_log_path.read_text(encoding="utf-8", errors="replace")
                if (env._stdout_log_path and env._stdout_log_path.is_file())
                else ""
            )
            prev_stderr_len = len(
                env._stderr_log_path.read_text(encoding="utf-8", errors="replace")
                if (env._stderr_log_path and env._stderr_log_path.is_file())
                else ""
            )
            _, strace_offset = parse_strace_file_effects(strace_log_path, env.workspace_dir, start_offset=0)

            for idx, raw_action in enumerate(actions, start=1):
                tool_name, tool_args, call_text = _normalize_action_to_text(raw_action)
                step_res = env.step(call_text)
                if not step_res.tool_result.get("ok"):
                    raise RuntimeError(
                        f"Desktop UI recording step {idx} ({tool_name}) failed for {episode_id}: {step_res.tool_result}"
                    )

                assert env._last_screenshot_path is not None
                step_tag = f"t{idx}_{re.sub(r'[^a-zA-Z0-9]+', '_', tool_name)}"
                step_dst = screenshots_dir / f"{safe_id}_{step_tag}.png"
                step_png_meta = persist_bounded_png(
                    env._last_screenshot_path,
                    step_dst,
                    max_width=max_png_width,
                    max_height=max_png_height,
                )
                persisted_image_paths.append(step_png_meta["path"])
                screenshot_stats.append({"tag": step_tag, **step_png_meta})

                curr_fs = _snapshot_workspace_files(env.workspace_dir)
                fs_delta = _diff_workspace_snapshots(prev_fs, curr_fs)
                file_previews = _read_changed_file_previews(env.workspace_dir, fs_delta)
                prev_fs = curr_fs

                curr_db = snapshot_sqlite_dbs(env.workspace_dir)
                db_delta = diff_sqlite_snapshots(prev_db, curr_db)
                prev_db = curr_db

                if tool_name == "ui.relaunch":
                    strace_offset = 0
                    prev_stdout_len = 0
                    prev_stderr_len = 0

                strace_events, strace_offset = parse_strace_file_effects(
                    strace_log_path,
                    env.workspace_dir,
                    start_offset=strace_offset,
                )

                full_out = (
                    env._stdout_log_path.read_text(encoding="utf-8", errors="replace")
                    if (env._stdout_log_path and env._stdout_log_path.is_file())
                    else ""
                )
                full_err = (
                    env._stderr_log_path.read_text(encoding="utf-8", errors="replace")
                    if (env._stderr_log_path and env._stderr_log_path.is_file())
                    else ""
                )
                stdout_delta = full_out[prev_stdout_len:][:600]
                stderr_delta = full_err[prev_stderr_len:][:600]
                prev_stdout_len = len(full_out)
                prev_stderr_len = len(full_err)

                windows = env._query_windows()
                recorded_steps.append(
                    {
                        "step_index": idx,
                        "before_png": prev_persisted_png,
                        "xdotool_action": {"name": tool_name, "arguments": tool_args},
                        "after_png": step_png_meta["path"],
                        "pixel_delta": step_res.tool_result.get("pixel_delta"),
                        "window_geometry": windows,
                        "workspace_fs_db_delta": {
                            **fs_delta,
                            "previews": file_previews,
                            "db_delta": db_delta,
                        },
                        "strace_fs_events": strace_events,
                        "stdout": stdout_delta,
                        "stderr": stderr_delta,
                        "app_alive": bool(step_res.tool_result.get("app_alive", True)),
                        "tool_ok": bool(step_res.tool_result.get("ok")),
                        "turn_score": float(step_res.metrics.get("score", 0.0)),
                    }
                )
                prev_persisted_png = step_png_meta["path"]

                recorded_messages.append({"role": "assistant", "content": call_text})
                assert step_res.observation_message is not None
                recorded_messages.append(
                    _rewrite_message_image_path(step_res.observation_message, step_png_meta["path"])
                )

            final_clean = str(final_answer or "Completed the desktop GUI task and verified the final state.").strip()
            if parse_tool_call(final_clean) is not None:
                raise ValueError("final_answer must NOT contain a <tool_call>")
            final_res = env.step(final_clean)
            recorded_messages.append({"role": "assistant", "content": final_clean})
            final_metrics = copy.deepcopy(final_res.metrics)

            if not final_res.passed:
                raise RuntimeError(
                    f"Desktop UI episode {episode_id} FAILED live verification on gold actions: {final_metrics}"
                )
    finally:
        if strace_tmp_dir is not None:
            try:
                strace_tmp_dir.cleanup()
            except Exception:
                pass

    effect_summary = {
        "num_steps": len(recorded_steps),
        "num_screenshots": len(persisted_image_paths),
        "file_mutations": sum(
            len((s.get("workspace_fs_db_delta") or {}).get("created") or [])
            + len((s.get("workspace_fs_db_delta") or {}).get("modified") or [])
            for s in recorded_steps
        ),
        "db_mutations": sum(len((s.get("workspace_fs_db_delta") or {}).get("db_delta") or {}) for s in recorded_steps),
        "strace_fs_events_count": sum(len(s.get("strace_fs_events") or []) for s in recorded_steps),
        "stdout_steps": sum(1 for s in recorded_steps if (s.get("stdout") or "").strip()),
        "nonzero_pixel_steps": sum(1 for s in recorded_steps if (s.get("pixel_delta") or 0.0) > 0.0),
    }

    row_meta = copy.deepcopy(metadata or {})
    row_meta["realOss"] = True
    row_meta["capture_engine"] = "ui_capture_v1_desktop_xvfb_strace" if use_strace else "ui_capture_v1_desktop_xvfb"
    row_meta["screenshot_stats"] = screenshot_stats
    row_meta["final_checks"] = final_metrics.get("checks") or {}

    row: dict[str, Any] = {
        "schema": DESKTOP_UI_SCHEMA,
        "id": episode_id,
        "split": split,
        "track": track,
        "language": str(row_meta.get("language") or "python"),
        "goal": goal,
        "messages": recorded_messages,
        "image_paths": persisted_image_paths,
        "recorded_steps": recorded_steps,
        "effect_summary": effect_summary,
        "verifier": v_clean,
        "metadata": row_meta,
    }

    if verify_replay:
        replay_res = replay_ui_episode(row)
        if not replay_res.get("passed"):
            raise RuntimeError(
                f"Desktop UI episode {episode_id} failed live gold replay check: {replay_res}"
            )
        row["metadata"]["replay_verified"] = True
        row["metadata"]["replay_reward"] = float(replay_res.get("reward", 0.0))

    return row


# ---------------------------------------------------------------------------
# 3. Counterfactual Visual-Functional UI Bugfix Generator
# ---------------------------------------------------------------------------


def _apply_bug_mutations(
    gold_workspace_files: dict[str, str],
    bug_mutations: Sequence[dict[str, Any]],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Apply `bug_mutations` (`old_str` -> `new_str`) to `gold_workspace_files` and compute repair edits."""
    if not bug_mutations:
        raise ValueError("bug_mutations must be a non-empty sequence")
    buggy = {str(k): str(v) for k, v in gold_workspace_files.items()}
    repair_plan: list[dict[str, Any]] = []

    for idx, mut in enumerate(bug_mutations):
        path = str(mut.get("path") or "")
        old_str = mut.get("old_str")
        new_str = mut.get("new_str")
        if path not in buggy:
            raise KeyError(f"Bug mutation {idx} targets missing file {path!r}")
        if not isinstance(old_str, str) or not isinstance(new_str, str) or old_str == new_str:
            raise ValueError(f"Bug mutation {idx} requires distinct string 'old_str' and 'new_str'")
        src = buggy[path]
        if old_str not in src:
            raise ValueError(f"Bug mutation {idx} old_str not found in {path!r}: {old_str[:80]!r}")
        # Find 1-based line number of the mutated region so `repo.read` targets the exact window
        char_pos = src.index(old_str)
        line_no = src.count("\n", 0, char_pos) + 1
        start_line = max(1, line_no - 15)
        max_lines = min(140, max(40, old_str.count("\n") + new_str.count("\n") + 40))

        buggy[path] = src.replace(old_str, new_str, 1)
        repair_plan.append(
            {
                "path": path,
                "start_line": start_line,
                "max_lines": max_lines,
                "buggy_str": new_str,
                "gold_str": old_str,
                "description": str(mut.get("description") or f"Fix UI bug in {path}"),
            }
        )
    return buggy, repair_plan


def build_ui_debug_counterfactual(
    *,
    episode_id: str,
    mode: str,
    goal: str,
    gold_workspace_files: dict[str, str],
    bug_mutations: Sequence[dict[str, Any]],
    verifier: dict[str, Any],
    drive_actions: Sequence[dict[str, Any] | str],
    final_answer: str,
    screenshots_dir: Path,
    probe_actions: Sequence[dict[str, Any] | str] | None = None,
    metadata: dict[str, Any] | None = None,
    split: str = "train",
    track: str | None = None,
    max_png_width: int = 800,
    max_png_height: int = 600,
    enable_strace: bool = True,
    verify_replay: bool = True,
) -> dict[str, Any]:
    """Inject a realistic UI/handler/persistence bug, prove FAIL on buggy, and record verified repair PASS on gold."""
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("browser", "desktop"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'browser' or 'desktop'")

    buggy_files, repair_plan = _apply_bug_mutations(gold_workspace_files, bug_mutations)
    mutated_paths = sorted({r["path"] for r in repair_plan})

    # Step 1: Prove the exact recorded driving interaction FAILS on the buggy app in live Chrome/Xvfb!
    buggy_v = copy.deepcopy(verifier)
    buggy_v["kind"] = "browser_ui_drive" if mode_norm == "browser" else "desktop_ui_drive"
    buggy_v["allow_edits"] = False
    buggy_ws_gz = encode_workspace_files_gz_b64(buggy_files)
    buggy_v["workspace_files_gz_b64"] = buggy_ws_gz
    buggy_v.pop("workspace_files", None)

    buggy_env_row = _build_env_row(
        episode_id=f"{episode_id}__buggy_check",
        goal=goal,
        verifier=buggy_v,
        workspace_files_gz_b64=buggy_ws_gz,
    )
    buggy_turns = [_normalize_action_to_text(a)[2] for a in drive_actions] + [
        "Attempted to drive the buggy application without fixing the code."
    ]
    buggy_probe_res = replay_ui_episode(
        buggy_env_row,
        override_assistant_turns=buggy_turns,
        max_turns=len(buggy_turns) + 2,
    )
    if buggy_probe_res.get("passed"):
        raise RuntimeError(
            f"Counterfactual bug for {episode_id} DID NOT FAIL on buggy workspace! "
            f"Buggy run unexpectedly passed: {buggy_probe_res}"
        )

    # Step 2: Assemble the visual-interactive repair trajectory:
    #   (a) optional live UI probe observing failure on buggy app
    #   (b) repo.read on each buggy source file
    #   (c) repo.edit fixing the bug surgically
    #   (d) ui.reload (browser) or ui.relaunch (desktop)
    #   (e) drive_actions verifying the repaired app end-to-end
    repair_actions: list[dict[str, Any] | str] = []
    if probe_actions is not None:
        repair_actions.extend(list(probe_actions))
    else:
        # Probe with up to the first 2 driving steps to observe buggy behavior concisely
        repair_actions.extend(list(drive_actions)[: min(2, len(drive_actions))])

    read_seen: set[tuple[str, int]] = set()
    for item in repair_plan:
        key = (item["path"], item["start_line"])
        if key not in read_seen:
            read_seen.add(key)
            repair_actions.append(
                {
                    "name": "repo.read",
                    "arguments": {
                        "path": item["path"],
                        "start_line": item["start_line"],
                        "max_lines": item["max_lines"],
                    },
                }
            )

    if len(repair_plan) == 1:
        item = repair_plan[0]
        repair_actions.append(
            {
                "name": "repo.edit",
                "arguments": {
                    "path": item["path"],
                    "old_str": item["buggy_str"],
                    "new_str": item["gold_str"],
                },
            }
        )
    else:
        repair_actions.append(
            {
                "name": "repo.edit",
                "arguments": {
                    "edits": [
                        {
                            "path": item["path"],
                            "old_str": item["buggy_str"],
                            "new_str": item["gold_str"],
                        }
                        for item in repair_plan
                    ]
                },
            }
        )

    repair_actions.append(
        {"name": "ui.reload" if mode_norm == "browser" else "ui.relaunch", "arguments": {}}
    )
    repair_actions.extend(list(drive_actions))

    # Step 3: Record & verify the full repair trajectory starting from the BUGGY workspace!
    debug_v = copy.deepcopy(verifier)
    debug_v["kind"] = "browser_ui_debug" if mode_norm == "browser" else "desktop_ui_debug"
    debug_v["allow_edits"] = True
    debug_v["allowed_edit_paths"] = mutated_paths

    debug_meta = copy.deepcopy(metadata or {})
    debug_meta["counterfactual_proof"] = {
        "buggy_failed": True,
        "buggy_reward": float(buggy_probe_res.get("reward", 0.0)),
        "buggy_failed_checks": list((buggy_probe_res.get("final_metrics") or {}).get("failed_checks") or []),
        "buggy_errors": list((buggy_probe_res.get("final_metrics") or {}).get("errors") or [])[:6],
        "mutated_paths": mutated_paths,
        "bug_descriptions": [r["description"] for r in repair_plan],
    }

    eff_track = track or ("wave42-browser-ui-debug" if mode_norm == "browser" else "wave42-desktop-ui-debug")
    if mode_norm == "browser":
        return record_browser_ui_episode(
            episode_id=episode_id,
            goal=goal,
            workspace_files=buggy_files,
            verifier=debug_v,
            actions=repair_actions,
            final_answer=final_answer,
            screenshots_dir=screenshots_dir,
            metadata=debug_meta,
            split=split,
            track=eff_track,
            max_turns=len(repair_actions) + 2,
            max_png_width=max_png_width,
            max_png_height=max_png_height,
            verify_replay=verify_replay,
        )
    return record_desktop_ui_episode(
        episode_id=episode_id,
        goal=goal,
        workspace_files=buggy_files,
        verifier=debug_v,
        actions=repair_actions,
        final_answer=final_answer,
        screenshots_dir=screenshots_dir,
        metadata=debug_meta,
        split=split,
        track=eff_track,
        max_turns=len(repair_actions) + 2,
        max_png_width=max_png_width,
        max_png_height=max_png_height,
        enable_strace=enable_strace,
        verify_replay=verify_replay,
    )


# ---------------------------------------------------------------------------
# 4. Authoritative Live Replay & Verification (Browser + Desktop)
# ---------------------------------------------------------------------------


def _parse_candidate_turns(
    row: dict[str, Any],
    *,
    override_assistant_turns: Sequence[str] | None = None,
    pred_text: str | Sequence[str] | None = None,
) -> list[str]:
    if override_assistant_turns is not None:
        return [str(t) for t in override_assistant_turns]
    if pred_text is None:
        return _extract_assistant_turns(row)
    if isinstance(pred_text, (list, tuple)):
        return [str(t) for t in pred_text]
    s = str(pred_text).strip()
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                return [str(x) for x in parsed]
        except Exception:
            pass
    return [s]


def _normalize_local_http_url_path(raw_url: str) -> str | None:
    """Return normalized path+query for localhost HTTP URLs (ignoring favicon), or None for external URLs."""
    s = str(raw_url or "").strip()
    if not s:
        return None
    parsed = urllib.parse.urlparse(s)
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return None
    path = parsed.path or "/"
    if path.lower().endswith("/favicon.ico") or path.lower() == "/favicon.ico":
        return None
    if parsed.query:
        return f"{path}?{parsed.query}"
    return path


def _extract_network_signatures(events: Sequence[dict[str, Any]]) -> tuple[set[tuple[str, str]], set[tuple[str, int]]]:
    """Extract normalized `(method, path)` requests and `(path, status)` responses from CDP network events."""
    reqs: set[tuple[str, str]] = set()
    resps: set[tuple[str, int]] = set()
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        url_path = _normalize_local_http_url_path(str(ev.get("url") or ""))
        if not url_path:
            continue
        ev_kind = str(ev.get("type") or ev.get("event") or "").lower()
        method = str(ev.get("method") or "").upper()
        status = ev.get("status")
        if ev_kind == "request" or (not ev_kind and method and status is None):
            reqs.add((method or "GET", url_path))
        if ev_kind == "response" or (status is not None and isinstance(status, int)):
            try:
                resps.add((url_path, int(status)))
            except Exception:
                pass
    return reqs, resps


def _extract_db_mutated_targets(db_delta: dict[str, Any] | None) -> set[tuple[str, str]]:
    """Extract `(db_rel, table_or_schema_tag)` mutated targets from a SQLite delta dict."""
    out: set[tuple[str, str]] = set()
    if not isinstance(db_delta, dict):
        return out
    for db_rel, info in db_delta.items():
        if not isinstance(info, dict):
            continue
        if "tables" in info and isinstance(info["tables"], dict):
            for tname in info["tables"]:
                out.add((str(db_rel), str(tname)))
            if info.get("schema_changed") and not info["tables"]:
                out.add((str(db_rel), "__schema__"))
        else:
            for k in info:
                if k not in ("before_error", "after_error"):
                    out.add((str(db_rel), str(k)))
    return out


def _extract_expected_history(row: dict[str, Any]) -> dict[str, Any]:
    """Extract expected normalized HTTP requests/responses & mutated SQLite targets from `recorded_steps`."""
    exp_reqs: set[tuple[str, str]] = set()
    exp_resps: set[tuple[str, int]] = set()
    exp_db: set[tuple[str, str]] = set()
    for step in row.get("recorded_steps") or []:
        if not isinstance(step, dict):
            continue
        r_req, r_resp = _extract_network_signatures(step.get("network_events") or [])
        exp_reqs |= r_req
        exp_resps |= r_resp
        exp_db |= _extract_db_mutated_targets(step.get("db_effects"))
        ws_delta = step.get("workspace_fs_db_delta")
        if isinstance(ws_delta, dict):
            exp_db |= _extract_db_mutated_targets(ws_delta.get("db_delta"))
    return {
        "expected_requests": exp_reqs,
        "expected_responses": exp_resps,
        "expected_db_targets": exp_db,
    }


def replay_ui_episode(
    row: dict[str, Any],
    *,
    override_assistant_turns: Sequence[str] | None = None,
    pred_text: str | Sequence[str] | None = None,
    max_turns: int | None = None,
    check_history: bool = True,
) -> dict[str, Any]:
    """Replay a recorded `browser_ui_*` or `desktop_ui_*` row live in Chrome/`Xvfb`.

    When `check_history=True` and `row` carries recorded per-turn network/DB history, also verifies
    that live replay observed the expected local HTTP request/response signatures and mutated SQLite
    tables (returning `history_checked`, `history_matches`, and `history_details`).
    """
    verifier = dict(row.get("verifier") or {})
    kind = str(verifier.get("kind") or "")
    schema = str(row.get("schema") or "")

    if kind in BROWSER_UI_LOOP_KINDS or schema == BROWSER_UI_SCHEMA:
        env_cls: type[Any] = BrowserUiLoopEnv
        mode = "browser"
    elif kind in DESKTOP_UI_LOOP_KINDS or schema == DESKTOP_UI_SCHEMA:
        env_cls = DesktopUiLoopEnv
        mode = "desktop"
    else:
        return {
            "passed": False,
            "reward": 0.0,
            "history_checked": False,
            "history_matches": False,
            "error": f"unsupported_ui_kind:{kind!r}:{schema!r}",
        }

    turns = _parse_candidate_turns(
        row,
        override_assistant_turns=override_assistant_turns,
        pred_text=pred_text,
    )
    if not turns:
        return {
            "passed": False,
            "reward": 0.0,
            "mode": mode,
            "history_checked": False,
            "history_matches": False,
            "error": "empty_assistant_turns",
        }

    expected_hist = _extract_expected_history(row) if check_history else {
        "expected_requests": set(),
        "expected_responses": set(),
        "expected_db_targets": set(),
    }
    has_expected_history = bool(
        expected_hist["expected_requests"]
        or expected_hist["expected_responses"]
        or expected_hist["expected_db_targets"]
    )

    # Clean turn-0 env row so reset() never duplicates recorded turns
    clean_row = {
        "id": row.get("id") or "replay_ui",
        "goal": row.get("goal") or verifier.get("goal") or "",
        "verifier": verifier,
    }
    if max_turns is not None:
        eff_max_turns = max(1, int(max_turns))
    else:
        v_max = verifier.get("max_turns")
        eff_max_turns = max(1, int(v_max)) if v_max is not None else max(1, len(turns) + 1)

    t0 = time.monotonic()
    last_res = None
    obs_reqs: set[tuple[str, str]] = set()
    obs_resps: set[tuple[str, int]] = set()
    obs_db: set[tuple[str, str]] = set()

    with env_cls(clean_row, max_turns=eff_max_turns, obs_role="tool", image_part_type="image_path") as env:
        prev_db_snap = snapshot_sqlite_dbs(env.workspace_dir)
        for turn_text in turns:
            if env.done:
                break
            last_res = env.step(turn_text)
            if last_res is not None and last_res.is_tool_call:
                tr = last_res.tool_result or {}
                if mode == "browser":
                    r_req, r_resp = _extract_network_signatures(tr.get("network_delta") or [])
                    obs_reqs |= r_req
                    obs_resps |= r_resp
                    obs_db |= _extract_db_mutated_targets(tr.get("db_delta"))
                curr_db_snap = snapshot_sqlite_dbs(env.workspace_dir)
                step_db_diff = diff_sqlite_snapshots(prev_db_snap, curr_db_snap)
                obs_db |= _extract_db_mutated_targets(step_db_diff)
                prev_db_snap = curr_db_snap

        # Also capture any late-arriving browser network events drained before final submission
        if mode == "browser" and hasattr(env, "network_events"):
            r_req, r_resp = _extract_network_signatures(getattr(env, "network_events") or [])
            obs_reqs |= r_req
            obs_resps |= r_resp
        final_db_snap = snapshot_sqlite_dbs(env.workspace_dir)
        obs_db |= _extract_db_mutated_targets(diff_sqlite_snapshots(prev_db_snap, final_db_snap))

        elapsed_s = round(time.monotonic() - t0, 3)
        final_metrics = copy.deepcopy(last_res.metrics) if last_res is not None else {}
        errors = list(final_metrics.get("errors") or [])
        passed = bool(last_res is not None and last_res.passed and env.submitted_final and env.final_passed)
        reward = float(last_res.reward) if last_res is not None else 0.0

        history_checked = bool(check_history and has_expected_history)
        history_matches = True
        history_details: dict[str, Any] = {}
        if history_checked:
            missing_reqs = sorted(expected_hist["expected_requests"] - obs_reqs)
            missing_resps = sorted(expected_hist["expected_responses"] - obs_resps)
            missing_db = sorted(expected_hist["expected_db_targets"] - obs_db)
            history_matches = (not missing_reqs and not missing_resps and not missing_db)
            history_details = {
                "expected_requests": [list(x) for x in sorted(expected_hist["expected_requests"])],
                "observed_requests": [list(x) for x in sorted(obs_reqs)],
                "missing_requests": [list(x) for x in missing_reqs],
                "expected_responses": [list(x) for x in sorted(expected_hist["expected_responses"])],
                "observed_responses": [list(x) for x in sorted(obs_resps)],
                "missing_responses": [list(x) for x in missing_resps],
                "expected_db_targets": [list(x) for x in sorted(expected_hist["expected_db_targets"])],
                "observed_db_targets": [list(x) for x in sorted(obs_db)],
                "missing_db_targets": [list(x) for x in missing_db],
            }
            if not history_matches:
                if missing_reqs:
                    errors.append(f"history_missing_requests:{missing_reqs[:4]!r}")
                if missing_resps:
                    errors.append(f"history_missing_responses:{missing_resps[:4]!r}")
                if missing_db:
                    errors.append(f"history_missing_db_targets:{missing_db[:4]!r}")
                passed = False
                reward = min(reward, 0.5)

        return {
            "passed": passed,
            "reward": reward,
            "mode": mode,
            "kind": kind,
            "turns_executed": env.turn,
            "submitted_final": bool(env.submitted_final),
            "turn_scores": list(env.turn_scores),
            "checks": final_metrics.get("checks") or {},
            "errors": errors,
            "history_checked": history_checked,
            "history_matches": history_matches,
            "history_details": history_details,
            "final_metrics": final_metrics,
            "elapsed_s": elapsed_s,
        }


__all__ = [
    "BROWSER_UI_SCHEMA",
    "DESKTOP_UI_SCHEMA",
    "build_ui_debug_counterfactual",
    "decode_workspace_files_gz_b64",
    "diff_sqlite_snapshots",
    "encode_workspace_files_gz_b64",
    "parse_strace_file_effects",
    "persist_bounded_png",
    "record_browser_ui_episode",
    "record_desktop_ui_episode",
    "replay_ui_episode",
    "snapshot_sqlite_dbs",
]
