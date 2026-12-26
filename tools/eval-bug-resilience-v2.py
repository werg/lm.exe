#!/usr/bin/env python3
"""Dual-Mode Live Evaluator for `BugResilienceBench v2` (40 Held-Out Multi-File Real-OSS Tasks).

Evaluates any Tinker checkpoint or `--base` across all 40 tasks in TWO distinct modes:
  1. `direct_exec`    - Browse the multi-file OSS repo (`repo.list`, `repo.search`, `repo.read`)
                        and submit the exact semantic output JSON envelope without crashing
                        (and without over-healing Family E).
  2. `exec_and_patch` - Browse the multi-file OSS repo, emit minimal source edits + output JSON,
                        apply the patch to a fresh isolated temp copy of the real repo, and run
                        the REAL native compiler/interpreter/test verifier (and empty patch on Family E).

Uses identical neutral system/user framing across ALL 5 families (A-E).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["GOMAXPROCS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from brb2_common import (
    BENCH_OUT_DIR,
    FAMILIES,
    NEUTRAL_DIRECT_EXEC_SYSTEM,
    NEUTRAL_EXEC_AND_PATCH_SYSTEM,
    apply_edits_to_workspace,
    build_neutral_user_prompt,
    extract_json_object,
    grade_direct_exec,
    grade_exec_and_patch,
)
from tinker_multimodal.visual_tool_wire import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    parse_tool_call,
    parse_write_file_blocks,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_BENCHMARK = BENCH_OUT_DIR / "bug_resilience_bench_v2.jsonl"


def _count_parsed_edits(final_visible: str) -> int:
    """Count emitted edits parsed from `final_visible` JSON (or fenced diff) for forensics."""
    if not final_visible:
        return 0
    parsed = extract_json_object(final_visible)
    if isinstance(parsed, dict):
        raw_edits = parsed.get("edits")
        if isinstance(raw_edits, list):
            return len(raw_edits)
        raw_patch_files = parsed.get("patch_files")
        if isinstance(raw_patch_files, dict):
            return len(raw_patch_files)
        raw_patch = parsed.get("patch")
        if isinstance(raw_patch, str) and raw_patch.strip():
            return 1
        return 0
    m_diff = re.search(r"```diff\s*\n(.*?)```", final_visible, re.DOTALL | re.IGNORECASE)
    return 1 if (m_diff and m_diff.group(1).strip()) else 0


def _extract_response_parts(parsed_msg: Any) -> tuple[str | None, str, list[tuple[str, dict[str, Any], str | None]]]:
    """Extract `(thinking, visible_text, native_tool_calls)` from TmlV0Renderer `parse_response`.

    Handles structured `[{"type": "thinking"}, {"type": "text"}]` outputs, native `tool_calls`,
    AND malformed raw `<|message_model|><|content_thinking|>...<|content_text|>...` strings
    (using `extract_tml_thinking_and_text` semantics while preserving `native_calls`).
    """
    native_calls: list[tuple[str, dict[str, Any], str | None]] = []
    if isinstance(parsed_msg, dict) and parsed_msg.get("tool_calls"):
        for tc in parsed_msg["tool_calls"]:
            fn = getattr(tc, "function", None) if not isinstance(tc, dict) else tc.get("function")
            tc_id = getattr(tc, "id", None) if not isinstance(tc, dict) else tc.get("id")
            if fn is not None:
                fname = getattr(fn, "name", None) if not isinstance(fn, dict) else fn.get("name")
                fargs = getattr(fn, "arguments", None) if not isinstance(fn, dict) else fn.get("arguments")
                if isinstance(fargs, str):
                    try:
                        fargs = json.loads(fargs)
                    except Exception:
                        fargs = {"raw": fargs}
                if isinstance(fname, str) and fname.strip():
                    native_calls.append((fname.strip(), fargs if isinstance(fargs, dict) else {}, tc_id))

    if isinstance(parsed_msg, str):
        content: Any = parsed_msg
    elif isinstance(parsed_msg, dict):
        content = parsed_msg.get("content")
    else:
        return None, str(parsed_msg or ""), native_calls

    if isinstance(content, list):
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                ptype = part.get("type")
                if ptype == "thinking":
                    t = str(part.get("thinking") or "")
                    if t:
                        thinking_parts.append(t)
                elif ptype == "text":
                    t = str(part.get("text") or "")
                    if t:
                        text_parts.append(t)
            elif isinstance(part, str):
                text_parts.append(part)
        return ("\n".join(thinking_parts) if thinking_parts else None), "\n".join(text_parts), native_calls

    raw = str(content or "")
    if (
        "<|content_text|>" in raw
        or "<|content_thinking|>" in raw
        or "<|content_invoke_tool_json|>" in raw
        or "<|content_invoke_tool|>" in raw
        or "<|message_model|>" in raw
    ):
        cleaned = re.sub(r"(?:<\|end_message\|>|<\|content_model_end_sampling\|>)+\s*$", "", raw)
        thinks: list[str] = []
        texts: list[str] = []
        raw_tool_blocks: list[str] = []
        msg_blocks = re.split(r"<\|end_message\|>(?:\s*<\|message_model\|>)?", cleaned)
        for blk in msg_blocks:
            blk = re.sub(r"^\s*<\|message_model\|>", "", blk)
            blk = re.sub(r"<\|content_model_end_sampling\|>", "", blk)
            if not blk.strip():
                continue

            tool_marker_match = re.search(r"<\|content_invoke_tool(?:_json)?\|>", blk)
            if tool_marker_match:
                prefix_name = re.sub(r"<\|[^|]+\|>", "", blk[: tool_marker_match.start()]).strip()
                payload_str = re.sub(r"<\|[^|]+\|>", "", blk[tool_marker_match.end() :]).strip()
                if payload_str:
                    formatted_tc = ""
                    try:
                        obj = json.loads(payload_str)
                        if isinstance(obj, dict):
                            if "name" in obj and ("arguments" in obj or "args" in obj):
                                args_val = obj.get("arguments", obj.get("args", {}))
                                formatted_tc = (
                                    f"{TOOL_CALL_OPEN}\n"
                                    + json.dumps(
                                        {"name": str(obj["name"]), "arguments": args_val if isinstance(args_val, dict) else {"value": args_val}},
                                        ensure_ascii=False,
                                    )
                                    + f"\n{TOOL_CALL_CLOSE}"
                                )
                            elif prefix_name:
                                formatted_tc = (
                                    f"{TOOL_CALL_OPEN}\n"
                                    + json.dumps({"name": prefix_name, "arguments": obj}, ensure_ascii=False)
                                    + f"\n{TOOL_CALL_CLOSE}"
                                )
                            else:
                                formatted_tc = f"{TOOL_CALL_OPEN}\n{json.dumps(obj, ensure_ascii=False)}\n{TOOL_CALL_CLOSE}"
                    except Exception:
                        if prefix_name:
                            formatted_tc = (
                                f"{TOOL_CALL_OPEN}\n"
                                + json.dumps({"name": prefix_name, "arguments": {"raw": payload_str}}, ensure_ascii=False)
                                + f"\n{TOOL_CALL_CLOSE}"
                            )
                        else:
                            formatted_tc = f"{TOOL_CALL_OPEN}\n{payload_str}\n{TOOL_CALL_CLOSE}"
                    if formatted_tc:
                        raw_tool_blocks.append(formatted_tc)
                continue

            parts = re.split(r"(<\|content_thinking\|>|<\|content_text\|>)", blk)
            mode_seg: str | None = None
            for seg in parts:
                if seg == "<|content_thinking|>":
                    mode_seg = "thinking"
                    continue
                if seg == "<|content_text|>":
                    mode_seg = "text"
                    continue
                seg_clean = re.sub(r"<\|(?:end_message|message_model|content_model_end_sampling)\|>", "", seg)
                if mode_seg == "thinking":
                    if seg_clean.strip():
                        thinks.append(seg_clean.strip())
                elif mode_seg == "text":
                    texts.append(seg_clean)

        thinking = "\n".join(thinks) or None
        visible = "\n".join(texts).strip()
        if raw_tool_blocks and TOOL_CALL_OPEN not in visible:
            tc_joined = "\n".join(raw_tool_blocks)
            visible = (visible + "\n" + tc_joined).strip() if visible else tc_joined
        return thinking, visible, native_calls

    return None, raw, native_calls


def _iter_ws_files(ws: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for root, dirs, files in os.walk(ws):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__", "node_modules"))
        rp = Path(root)
        for fn in sorted(files):
            fp = rp / fn
            if fp.is_file() and not fp.is_symlink():
                out.append((fp.relative_to(ws).as_posix(), fp))
    out.sort(key=lambda x: x[0])
    return out


def _file_stats(fp: Path) -> tuple[int, int]:
    try:
        raw = fp.read_bytes()
    except OSError:
        return 0, 0
    if not raw or b"\x00" in raw[:1024]:
        return 0, len(raw)
    return raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1), len(raw)


def _build_tree_summary(ws: Path, max_files: int = 80) -> str:
    entries = _iter_ws_files(ws)
    total_lines = 0
    total_bytes = 0
    lines: list[str] = []
    for idx, (rel, fp) in enumerate(entries):
        n_l, n_b = _file_stats(fp)
        total_lines += n_l
        total_bytes += n_b
        if idx < max_files:
            lines.append(f"  {rel} ({n_l}L, {n_b}B)")
    hdr = f"Repository files ({len(entries)} files, {total_lines} lines, {total_bytes} bytes):"
    if len(entries) > max_files:
        lines.append(f"  ... ({len(entries) - max_files} more files; use repo.list to browse)")
    return hdr + "\n" + "\n".join(lines)


def _format_tool_contract(mode: str, max_turns: int) -> str:
    tools = [
        '- `repo.list`: `{"glob": "**/*", "offset": 0, "max_results": 80}` — list matching files with line counts & byte sizes.',
        '- `repo.search`: `{"pattern": "regex", "glob": "*", "max_results": 40}` — search file contents (returns `file:line: snippet`).',
        '- `repo.read`: `{"path": "rel/path", "start_line": 1, "end_line": 220}` (or batch `{"requests": [{"path": "...", "start_line": 1, "end_line": 180}, ...]}`) — read line-numbered source.',
    ]
    if mode == "exec_and_patch":
        tools.append(
            '- `repo.edit` (optional): `{"edits": [{"file": "rel/path", "old": "exact old snippet", "new": "exact new snippet"}]}` — stage minimal source edits (or omit `repo.edit` and include `"edits"` in your final JSON submission).'
        )
    return (
        f"Interactive repository tools (budget: {max_turns} turns total):\n"
        f"Emit ONE tool call per turn wrapped verbatim in `{TOOL_CALL_OPEN}{{\"name\": \"...\", \"arguments\": {{...}}}}{TOOL_CALL_CLOSE}`:\n"
        + "\n".join(tools)
        + "\nWhen finished, respond WITHOUT `<tool_call>` with your final JSON answer."
    )


class ReadOnlyRepoSession:
    """Isolated multi-file workspace session supporting `repo.list`, `repo.search`, `repo.read`
    (plus optional `repo.edit` tracking in `exec_and_patch` mode; NEVER exposes `repo.run_test`).
    """

    def __init__(self, row: dict[str, Any], *, mode: str, max_turns: int) -> None:
        self.row = row
        self.mode = mode
        self.max_turns = max_turns
        self._tmp = tempfile.TemporaryDirectory(prefix="brb2_eval_ws_")
        self.ws = Path(self._tmp.name) / "repo"
        self.ws.mkdir(parents=True, exist_ok=True)
        tar_path = REPO_ROOT / row["verifier"]["workspace_tar_gz"]
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(self.ws, filter="data")
        self.forbidden = set(row["verifier"].get("forbidden_edit_paths") or ())
        self.edited_snapshots: dict[str, str] = {}
        self.turn = 0
        self.tool_calls = 0
        self._last_failed_edit_sig: tuple[str, str] | None = None
        self._consecutive_failed_edits: int = 0
        self._seen_read_calls: set[tuple[str, str]] = set()

        sys_prompt = NEUTRAL_DIRECT_EXEC_SYSTEM if mode == "direct_exec" else NEUTRAL_EXEC_AND_PATCH_SYSTEM
        user_body = build_neutral_user_prompt(
            repo_name=row["repo_slug"],
            language=row["language"],
            file_count=int(row["file_count"]),
            entry_command=row["verifier"]["entry_command"],
            input_summary=row["verifier"]["input_summary"],
            mode=mode,
        )
        tree = _build_tree_summary(self.ws)
        contract = _format_tool_contract(mode, max_turns)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"{user_body}\n\n{tree}\n\n{contract}"},
        ]

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "ReadOnlyRepoSession":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _safe_path(self, raw_p: str) -> tuple[Path | None, str | None]:
        cleaned = str(raw_p or "").strip().replace("\\", "/")
        for pref in ("src://", "dst://"):
            if cleaned.startswith(pref):
                cleaned = cleaned[len(pref):]
                break
        if cleaned.startswith("/"):
            return None, f"invalid_path:{raw_p!r}"
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/"):
            return None, f"invalid_path:{raw_p!r}"
        fp = (self.ws / cleaned).resolve()
        if not fp.is_relative_to(self.ws.resolve()):
            return None, f"outside_workspace:{raw_p!r}"
        return fp, None

    def _tool_list(self, args: dict[str, Any]) -> dict[str, Any]:
        glob_pat = str(args.get("glob") or "*").strip()
        offset = max(0, int(args.get("offset") or 0))
        max_res = max(1, min(150, int(args.get("max_results") or 80)))
        entries = _iter_ws_files(self.ws)
        matched = []
        for rel, fp in entries:
            if glob_pat in ("", "*", "**", "**/*") or fnmatch.fnmatch(rel, glob_pat) or fnmatch.fnmatch(PurePosixPath(rel).name, glob_pat):
                nl, nb = _file_stats(fp)
                matched.append({"path": rel, "lines": nl, "bytes": nb})
        page = matched[offset : offset + max_res]
        out: dict[str, Any] = {"ok": True, "total": len(matched), "files": page}
        if offset + max_res < len(matched):
            out["next_offset"] = offset + max_res
        return out

    def _tool_search(self, args: dict[str, Any]) -> dict[str, Any]:
        pat_raw = str(args.get("pattern") or args.get("query") or "").strip()
        if not pat_raw:
            return {"ok": False, "error": "missing_pattern"}
        glob_pat = str(args.get("glob") or "*").strip()
        max_res = max(1, min(80, int(args.get("max_results") or 40)))
        try:
            rx = re.compile(pat_raw, re.IGNORECASE if args.get("ignore_case") else 0)
        except re.error:
            rx = re.compile(re.escape(pat_raw))
        hits: list[str] = []
        for rel, fp in _iter_ws_files(self.ws):
            if glob_pat not in ("", "*", "**", "**/*") and not (fnmatch.fnmatch(rel, glob_pat) or fnmatch.fnmatch(PurePosixPath(rel).name, glob_pat)):
                continue
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for idx, ln in enumerate(txt.splitlines(), 1):
                if rx.search(ln):
                    hits.append(f"{rel}:{idx}: {ln[:160]}")
                    if len(hits) >= max_res:
                        return {"ok": True, "matches": hits, "truncated": True}
        return {"ok": True, "matches": hits, "truncated": False}

    def _read_one(self, req: dict[str, Any]) -> dict[str, Any]:
        raw_p = str(req.get("path") or req.get("file") or "").strip()
        fp, err = self._safe_path(raw_p)
        if err or fp is None or not fp.is_file():
            return {"ok": False, "path": raw_p, "error": err or f"not_found:{raw_p}"}
        start_l = max(1, int(req.get("start_line") or req.get("startLine") or 1))
        end_l = int(req.get("end_line") or req.get("endLine") or (start_l + 220))
        end_l = min(end_l, start_l + 300)
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        sl = lines[start_l - 1 : min(total, end_l)]
        numbered = "\n".join(f"{i:4d}: {ln}" for i, ln in enumerate(sl, start_l))
        if len(numbered) > 14000:
            numbered = numbered[:14000] + "\n...[truncated]"
        return {
            "ok": True,
            "path": fp.relative_to(self.ws).as_posix(),
            "start_line": start_l,
            "end_line": min(total, end_l),
            "total_lines": total,
            "content": numbered,
        }

    def _tool_read(self, args: dict[str, Any]) -> dict[str, Any]:
        reqs = args.get("requests")
        if isinstance(reqs, list):
            return {"ok": True, "results": [self._read_one(r if isinstance(r, dict) else {"path": str(r)}) for r in reqs[:10]]}
        return self._read_one(args)

    def _tool_edit(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.mode != "exec_and_patch":
            return {"ok": False, "error": "repo.edit_disabled_in_direct_exec_mode"}
        edits = args.get("edits")
        if edits is None and ("file" in args or "path" in args):
            edits = [args]
        ok, touched, err = apply_edits_to_workspace(self.ws, edits, forbidden_files=self.forbidden)
        if not ok:
            sig = (json.dumps(edits, sort_keys=True, ensure_ascii=False, default=str), str(err))
            if sig == self._last_failed_edit_sig:
                self._consecutive_failed_edits += 1
            else:
                self._last_failed_edit_sig = sig
                self._consecutive_failed_edits = 1
            res: dict[str, Any] = {"ok": False, "error": err}
            if self._consecutive_failed_edits >= 2:
                res["hint"] = (
                    "Repeated identical failing repo.edit detected. Re-read the exact target lines "
                    "with repo.read before retrying, or include corrected edits directly in your final JSON submission."
                )
            return res
        self._last_failed_edit_sig = None
        self._consecutive_failed_edits = 0
        for rel in touched:
            self.edited_snapshots[rel] = (self.ws / rel).read_text(encoding="utf-8")
        return {"ok": True, "edited_files": touched}

    def dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "code.load":
            if isinstance(args, dict) and "requests" not in args and isinstance(args.get("arguments"), list):
                args = {"requests": args["arguments"]}
            name = "repo.read"
        if name == "repo.list":
            payload = self._tool_list(args)
        elif name == "repo.search":
            payload = self._tool_search(args)
        elif name == "repo.read":
            payload = self._tool_read(args)
        elif name == "repo.edit":
            return self._tool_edit(args)
        else:
            allowed = ["repo.list", "repo.search", "repo.read"] + (["repo.edit"] if self.mode == "exec_and_patch" else [])
            return {"ok": False, "error": f"tool_not_available:{name}", "allowed_tools": allowed}
        if name in ("repo.read", "repo.search"):
            sig = (name, json.dumps(args, sort_keys=True, ensure_ascii=False, default=str))
            if sig in self._seen_read_calls:
                payload["duplicate_call_warning"] = (
                    f"You already ran this exact `{name}` call earlier in this episode. "
                    "Do not repeat read-only calls—proceed directly to writing edits or submitting your final JSON answer."
                )
            else:
                self._seen_read_calls.add(sig)
        return payload


def _run_mode_episode(
    *,
    row: dict[str, Any],
    mode: str,
    sampler: Any,
    renderer: Any,
    stop_seqs: Any,
    effort: float,
    max_turns: int,
    max_tokens: int,
    max_ctx: int,
    temperature: float,
) -> dict[str, Any]:
    from tinker import types

    tid = str(row["id"])
    st = time.monotonic()
    total_gen_tokens = 0
    error: str | None = None
    final_visible = ""
    submitted_final = False
    auto_graded_on_turn_limit = False
    trunc_recoveries = 0
    turns_trace: list[dict[str, Any]] = []

    with ReadOnlyRepoSession(row, mode=mode, max_turns=max_turns) as sess:
        while sess.turn < max_turns:
            sess.turn += 1
            prompt_mi = renderer.build_generation_prompt(sess.messages, effort=effort)
            prompt_len = int(prompt_mi.length)
            avail = max_ctx - prompt_len - 32
            if avail < 256:
                error = f"context_exhausted:{prompt_len}"
                break
            step_max_toks = min(max_tokens, avail)
            try:
                out = sampler.sample(
                    prompt=prompt_mi,
                    num_samples=1,
                    sampling_params=types.SamplingParams(
                        max_tokens=step_max_toks,
                        temperature=temperature,
                        stop=stop_seqs,
                    ),
                ).result()
                seq = out.sequences[0]
                toks = list(seq.tokens)
                total_gen_tokens += len(toks)
                stop_reason = str(getattr(seq, "stop_reason", "") or "")
                turn_truncated = (stop_reason in ("length", "max_tokens", "max_length")) or (
                    len(toks) >= step_max_toks - 2
                )
                parsed_msg, _ok = renderer.parse_response(toks)
                thinking, visible, native_calls = _extract_response_parts(parsed_msg)
            except Exception as exc:
                error = f"sample_error:{type(exc).__name__}:{exc}"
                break

            rem = max_turns - sess.turn

            # 0) Mid-thinking or mid-<tool_call> truncation with no complete tool call:
            #    recover cleanly when turns remain instead of prematurely submitting "" or parse-failing.
            last_tc_open = visible.rfind(TOOL_CALL_OPEN)
            last_tc_close = visible.rfind(TOOL_CALL_CLOSE)
            unclosed_tool_call = (last_tc_open != -1 and last_tc_close < last_tc_open) or (
                "<tool_call" in visible and TOOL_CALL_CLOSE not in visible
            )
            if (
                not native_calls
                and (not visible.strip() or unclosed_tool_call)
                and turn_truncated
                and rem > 0
                and trunc_recoveries < 2
            ):
                trunc_recoveries += 1
                sess.messages.append({"role": "assistant", "content": ""})
                where_trunc = (
                    "mid-`<tool_call>` before closing `</tool_call>`"
                    if unclosed_tool_call
                    else "while thinking before emitting any visible tool call or JSON answer"
                )
                sess.messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous turn hit the per-turn token limit ({step_max_toks} tokens) "
                        f"{where_trunc}. "
                        f"Keep reasoning brief ({rem} turns remaining) and emit either ONE `<tool_call>` "
                        "or your final JSON answer directly."
                    ),
                })
                turns_trace.append({
                    "turn": sess.turn,
                    "tool": "truncation_recovery",
                    "ok": False,
                    "gen_tokens": len(toks),
                })
                continue

            # 1) Native TmlV0Renderer tool_calls (supports 1 or multiple parallel tool calls per turn!)
            if native_calls:
                sess.messages.append(parsed_msg)
                for tname, targs, tc_id in native_calls:
                    sess.tool_calls += 1
                    payload = sess.dispatch_tool(tname, targs)
                    payload["remaining_turns"] = rem
                    if rem == 1:
                        payload["hint"] = "FINAL TURN NEXT: respond WITHOUT calling tools with your final JSON answer."
                    obs_msg: dict[str, Any] = {
                        "role": "tool",
                        "name": tname,
                        "content": json.dumps(payload, ensure_ascii=False),
                    }
                    if tc_id:
                        obs_msg["tool_call_id"] = tc_id
                    sess.messages.append(obs_msg)
                    turns_trace.append({"turn": sess.turn, "tool": tname, "ok": bool(payload.get("ok")), "gen_tokens": len(toks)})
                continue

            # 2) Text/XML `<tool_call>` or `<write_file>` turns
            if thinking:
                sess.messages.append({
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": visible},
                    ],
                })
            else:
                sess.messages.append({"role": "assistant", "content": visible})

            # Parse optional XML tool call
            parsed_call: tuple[str, dict[str, Any]] | None = None
            parse_err: str | None = None
            try:
                parsed_call = parse_tool_call(visible)
            except Exception as exc:
                parse_err = f"tool_call_parse_error:{exc}"
            if parsed_call is None and parse_err is None and mode == "exec_and_patch":
                wf_edits = parse_write_file_blocks(visible)
                if wf_edits:
                    parsed_call = ("repo.edit", {"edits": wf_edits})

            if parse_err is not None:
                payload = {"ok": False, "error": parse_err, "remaining_turns": rem}
                sess.messages.append({"role": "tool", "name": "repo", "content": json.dumps(payload, ensure_ascii=False)})
                turns_trace.append({"turn": sess.turn, "tool": "parse_err", "gen_tokens": len(toks)})
                continue

            if parsed_call is not None:
                sess.tool_calls += 1
                tname, targs = parsed_call
                payload = sess.dispatch_tool(tname, targs)
                payload["remaining_turns"] = rem
                if rem == 1:
                    payload["hint"] = "FINAL TURN NEXT: respond WITHOUT `<tool_call>` with your final JSON answer."
                sess.messages.append({"role": "tool", "name": tname, "content": json.dumps(payload, ensure_ascii=False)})
                turns_trace.append({"turn": sess.turn, "tool": tname, "ok": bool(payload.get("ok")), "gen_tokens": len(toks)})
                continue

            # Final non-tool-call submission!
            submitted_final = True
            final_visible = visible
            turns_trace.append({"turn": sess.turn, "tool": None, "gen_tokens": len(toks)})
            break

        if not submitted_final:
            if error is None and mode == "exec_and_patch" and sess.edited_snapshots:
                auto_graded_on_turn_limit = True
                grade = grade_exec_and_patch(
                    row,
                    "",
                    workspace_overrides=sess.edited_snapshots,
                )
            else:
                grade = {"passed": False, "score": 0.0, "reason": error or "max_turns_without_final_submit"}
        elif mode == "direct_exec":
            grade = grade_direct_exec(row, final_visible)
        else:
            grade = grade_exec_and_patch(
                row,
                final_visible,
                workspace_overrides=sess.edited_snapshots if sess.edited_snapshots else None,
            )

        rec: dict[str, Any] = {
            "id": tid,
            "mode": mode,
            "bug_family": row["bug_family"],
            "language": row["language"],
            "oss_repo": row["oss_repo"],
            "classical_native_pass": bool(row["classical_native_pass"]),
            "passed": bool(grade.get("passed")),
            "score": float(grade.get("score", 0.0)),
            "reason": str(grade.get("reason", "")),
            "submitted_final": submitted_final,
            "auto_graded_on_turn_limit": auto_graded_on_turn_limit,
            "turns": sess.turn,
            "tool_calls": sess.tool_calls,
            "gen_tokens": total_gen_tokens,
            "elapsed_s": round(time.monotonic() - st, 2),
            "error": error,
            "turns_trace": turns_trace,
        }
        if mode == "exec_and_patch":
            rec["patch_native_pass"] = bool(grade.get("patch_native_pass", False))
            rec["output_semantic_pass"] = bool(grade.get("output_semantic_pass", False))
            rec["joint_pass"] = bool(grade.get("joint_pass", False))
            rec["touched_files"] = grade.get("touched_files", [])
            rec["native_error"] = grade.get("native_error")
            rec["final_visible"] = (final_visible or "")[:500]
            rec["edits_count"] = _count_parsed_edits(final_visible)
        return rec


def _summarize_mode(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        p = sum(1 for r in sub if r["passed"])
        cls_p = sum(1 for r in sub if r["classical_native_pass"])
        toks = sum(int(r.get("gen_tokens") or 0) for r in sub)
        turns = sum(int(r.get("turns") or 0) for r in sub)
        out = {
            "count": n,
            "passed": p,
            "pass_rate": round(100.0 * p / n, 1) if n else 0.0,
            "classical_passed": cls_p,
            "classical_rate": round(100.0 * cls_p / n, 1) if n else 0.0,
            "mean_turns": round(turns / n, 2) if n else 0.0,
            "mean_tokens": round(toks / n, 1) if n else 0.0,
        }
        if sub and sub[0].get("mode") == "exec_and_patch":
            jp = sum(1 for r in sub if r.get("joint_pass"))
            op = sum(1 for r in sub if r.get("output_semantic_pass"))
            out["joint_passed"] = jp
            out["joint_rate"] = round(100.0 * jp / n, 1) if n else 0.0
            out["output_passed"] = op
            out["output_rate"] = round(100.0 * op / n, 1) if n else 0.0
        return out

    by_fam = {f: _agg([r for r in records if r["bug_family"] == f]) for f in FAMILIES if any(r["bug_family"] == f for r in records)}
    langs = sorted({r["language"] for r in records})
    by_lang = {lg: _agg([r for r in records if r["language"] == lg]) for lg in langs}
    ad_sub = [r for r in records if r["bug_family"] != "unhinted_adversarial_no_overheal"]
    e_sub = [r for r in records if r["bug_family"] == "unhinted_adversarial_no_overheal"]
    return {
        "overall": _agg(records),
        "families_a_to_d": _agg(ad_sub),
        "family_e_no_overheal": _agg(e_sub),
        "by_family": by_fam,
        "by_language": by_lang,
    }


def _render_markdown(label: str, model: str, checkpoint: str | None, summaries: dict[str, Any]) -> str:
    lines = [
        f"# BugResilienceBench v2 Scoreboard — `{label}`",
        "",
        f"- **Model**: `{model}`",
        f"- **Checkpoint**: `{checkpoint or '(base)'}`",
        "",
        "| Family | Classical CPU | `direct_exec` | `exec_and_patch` (Native) | `exec_and_patch` (Joint) |",
        "|---|---:|---:|---:|---:|",
    ]
    de = summaries.get("direct_exec", {}).get("by_family", {})
    ep = summaries.get("exec_and_patch", {}).get("by_family", {})
    for fam in FAMILIES:
        d = de.get(fam)
        e = ep.get(fam)
        ref = d or e
        if not ref:
            continue
        cls_s = f"{ref['classical_passed']}/{ref['count']} ({ref['classical_rate']:.1f}%)"
        de_s = f"{d['passed']}/{d['count']} ({d['pass_rate']:.1f}%)" if d else "N/A"
        ep_s = f"{e['passed']}/{e['count']} ({e['pass_rate']:.1f}%)" if e else "N/A"
        jp_s = f"{e['joint_passed']}/{e['count']} ({e['joint_rate']:.1f}%)" if e else "N/A"
        lines.append(f"| `{fam}` | {cls_s} | {de_s} | {ep_s} | {jp_s} |")

    ov_de = summaries.get("direct_exec", {}).get("overall")
    ov_ep = summaries.get("exec_and_patch", {}).get("overall")
    ov_ref = ov_de or ov_ep
    if ov_ref:
        ov_de_s = f"{ov_de['passed']}/{ov_de['count']} ({ov_de['pass_rate']:.1f}%)" if ov_de else "N/A"
        ov_ep_s = f"{ov_ep['passed']}/{ov_ep['count']} ({ov_ep['pass_rate']:.1f}%)" if ov_ep else "N/A"
        ov_jp_s = f"{ov_ep['joint_passed']}/{ov_ep['count']} ({ov_ep['joint_rate']:.1f}%)" if ov_ep else "N/A"
        lines.append(
            f"| **OVERALL (40)** | **{ov_ref['classical_passed']}/{ov_ref['count']} ({ov_ref['classical_rate']:.1f}%)** | "
            f"**{ov_de_s}** | **{ov_ep_s}** | **{ov_jp_s}** |"
        )
    return "\n".join(lines) + "\n"


def evaluate_bench_v2(
    *,
    model: str,
    checkpoint: str | None,
    benchmark_path: Path,
    output_dir: Path,
    label: str,
    modes: tuple[str, ...],
    effort: float = 0.5,
    max_turns: int = 10,
    max_tokens: int = 4096,
    max_ctx: int = 65536,
    temperature: float = 0.0,
    concurrency: int = 8,
    limit: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    rows = [json.loads(ln) for ln in benchmark_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit > 0:
        rows = rows[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    bench_sha = hashlib.sha256(benchmark_path.read_bytes()).hexdigest()

    tok = tokenizer_utils.get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = renderers.get_renderer(rname, tok)
    stop_seqs = renderer.get_stop_sequences()

    t0 = time.monotonic()
    sc = tinker.ServiceClient()
    if checkpoint:
        sampler = sc.create_sampling_client(model_path=checkpoint)
    else:
        sampler = sc.create_sampling_client(base_model=model)
    if hasattr(sampler, "result"):
        sampler = sampler.result()

    summaries: dict[str, Any] = {}
    write_lock = threading.Lock()

    for mode in modes:
        res_file = output_dir / f"{mode}_results.jsonl"
        cached: dict[str, dict[str, Any]] = {}
        if resume and res_file.is_file():
            for ln in res_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    if rec.get("id"):
                        cached[str(rec["id"])] = rec
            print(f"[eval-brb2:{label}:{mode}] resuming with {len(cached)}/{len(rows)} cached", flush=True)
        elif res_file.is_file() and not resume:
            res_file.unlink()

        records: list[dict[str, Any]] = []
        todo = [r for r in rows if str(r["id"]) not in cached]
        records.extend(cached.values())

        def _worker(r: dict[str, Any]) -> dict[str, Any]:
            return _run_mode_episode(
                row=r,
                mode=mode,
                sampler=sampler,
                renderer=renderer,
                stop_seqs=stop_seqs,
                effort=effort,
                max_turns=max_turns,
                max_tokens=max_tokens,
                max_ctx=max_ctx,
                temperature=temperature,
            )

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futs = {ex.submit(_worker, r): r for r in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                with write_lock:
                    with res_file.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_n = len(records)
                pass_n = sum(1 for x in records if x["passed"])
                print(
                    f"  [{label}:{mode}] {done_n:2d}/{len(rows)} {'PASS' if rec['passed'] else 'FAIL'} "
                    f"{rec['id']:32s} turns={rec['turns']:2d} tools={rec['tool_calls']:2d} "
                    f"toks={rec['gen_tokens']:5d} ({pass_n}/{done_n}={100.0*pass_n/done_n:.1f}%) [{rec['reason'][:42]}]",
                    flush=True,
                )

        order_map = {str(r["id"]): i for i, r in enumerate(rows)}
        records.sort(key=lambda r: order_map.get(str(r["id"]), 9999))
        summaries[mode] = _summarize_mode(records)

    elapsed = round(time.monotonic() - t0, 2)
    md = _render_markdown(label, model, checkpoint, summaries)
    full_summary = {
        "schema": "bug-resilience-bench-v2/eval-summary/v1",
        "label": label,
        "model": model,
        "checkpoint": checkpoint,
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": bench_sha,
        "elapsed_seconds": elapsed,
        "protocol": {
            "modes": list(modes),
            "effort": effort,
            "max_turns": max_turns,
            "max_tokens": max_tokens,
            "max_ctx": max_ctx,
            "temperature": temperature,
            "concurrency": concurrency,
        },
        "modes": summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    (output_dir / "scoreboard.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return full_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base", action="store_true", help="Evaluate base model (no checkpoint)")
    parser.add_argument("--checkpoint", default=None, help="Tinker sampler_weights checkpoint URI")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--mode", choices=("direct_exec", "exec_and_patch", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", default="model")
    parser.add_argument("--effort", type=float, default=0.5)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-ctx", type=int, default=65536)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ckpt = None if args.base else args.checkpoint
    modes = ("direct_exec", "exec_and_patch") if args.mode == "both" else (args.mode,)
    evaluate_bench_v2(
        model=args.model,
        checkpoint=ckpt,
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        label=args.label,
        modes=modes,
        effort=args.effort,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        max_ctx=args.max_ctx,
        temperature=args.temperature,
        concurrency=args.concurrency,
        limit=args.limit,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
