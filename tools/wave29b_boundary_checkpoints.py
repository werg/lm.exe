#!/usr/bin/env python3
"""Wave 29B (SYREN + StepCodeReasoner Lesson #3): Natural Function-Boundary Return Checkpoints
Without Source Instrumentation.

Produces:
  - `runs/wave29b-boundary-checkpoints/train.jsonl` (120 rows: 30 C, 30 Lua, 30 Python, 30 JS)
  - `runs/wave29b-boundary-checkpoints/eval.jsonl`  (36 rows:  9 C,  9 Lua,  9 Python,  9 JS)
  - `runs/wave29b-boundary-checkpoints/audit.json`

Unified deterministic verifier entrypoint:
  `verify_wave29b_prediction(row, pred_text=None) -> dict[str, Any]`
  (`kind: "natural_boundary_events"`)
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import copy
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import wave22c_formal_native as w22c  # noqa: E402
from wave17a_oss_lib import detect_license, json_compact, sha256_text  # noqa: E402
import wave29b_tracers as tracers  # noqa: E402
import wave29b_specs_c as specs_c  # noqa: E402
import wave29b_specs_lua as specs_lua  # noqa: E402
import wave29b_specs_py as specs_py  # noqa: E402
import wave29b_specs_js as specs_js  # noqa: E402

WAVE_NAME = "wave29b-boundary-checkpoints"
OUT_DIR = _REPO_ROOT / "runs" / WAVE_NAME
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

VERIFIER_KIND = "natural_boundary_events"
MIN_EVENTS = 3
MAX_EVENTS = 16

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Held-Out Eval Benchmark Overlap Loader
# ---------------------------------------------------------------------------

def get_git_commit(repo_dir: Path) -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if cp.returncode == 0:
            return cp.stdout.strip()
    except Exception:
        pass
    return ""


def load_all_existing_eval_repos() -> set[str]:
    """Scan all existing benchmark/eval JSONLs under `runs/` (incl. RealPolyglotBench v2, SpecExecBench v2)."""
    repos: set[str] = set()
    patterns = [
        str(_REPO_ROOT / "runs" / "*bench*" / "*.jsonl"),
        str(_REPO_ROOT / "runs" / "*eval*" / "*.jsonl"),
        str(_REPO_ROOT / "runs" / "*v2*" / "*.jsonl"),
    ]
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            base = os.path.basename(p).lower()
            if any(tok in base for tok in ("pred", "score", "result", "smoke")):
                continue
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        r = json.loads(s)
                        m = r.get("metadata") or {}
                        for k in ("oss_repo", "repo", "sourceRepo", "github_repo"):
                            v = m.get(k) or r.get(k)
                            if isinstance(v, str) and "/" in v:
                                repos.add(v.strip().lower())
            except Exception:
                continue
    return repos


# ---------------------------------------------------------------------------
# JSON & Semantic Comparison Helpers
# ---------------------------------------------------------------------------

def extract_assistant_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return str(c or "")
    return ""


def extract_json_payload(pred_text: str) -> tuple[bool, Any, str]:
    raw = (pred_text or "").strip()
    matches = _JSON_FENCE_RE.findall(raw)
    candidates = [m.strip() for m in reversed(matches)] if matches else []
    if raw:
        candidates.append(raw)
    for cand in candidates:
        try:
            return True, json.loads(cand), ""
        except Exception:
            continue
    return False, None, "Could not parse valid JSON from prediction."


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if type(a) is int and type(b) is int:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) or math.isnan(float(b)):
            return False
        return math.isclose(float(a), float(b), rel_tol=float_tol, abs_tol=float_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    return a == b


def _lcs_length(seq_a: list[Any], seq_b: list[Any]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            if semantic_json_equal(ai, seq_b[j - 1]):
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[n]


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier Entrypoint
# ---------------------------------------------------------------------------

def verify_wave29b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified deterministic verifier (`kind: "natural_boundary_events"`).

    Computes dense stepwise reward over naturally occurring ordered function-return events:
      - `prefix_match_ratio`: longest matching prefix / max(len(expected), len(got), 1)
      - `lcs_f1`:             2 * LCS / (len(expected) + len(got))
      - `final_ok`:           exact semantic match on `final`
      - `exact_trace_match`:  100% exact ordered event sequence + final match
      - `passed`:             `exact_trace_match and final_ok`
      - `score`:              `0.35*prefix_match_ratio + 0.35*lcs_f1 + 0.15*float(final_ok) + 0.15*float(exact_trace_match)`
    """
    text = extract_assistant_text(row) if pred_text is None else str(pred_text)
    kind = str((row.get("verifier") or {}).get("kind") or VERIFIER_KIND)
    task = row.get("task") or {}
    expected_events = list(task.get("expectedEvents") or [])
    expected_final = task.get("expectedFinal")

    if kind != VERIFIER_KIND:
        return {
            "passed": False,
            "kind": kind,
            "prefix_match_ratio": 0.0,
            "lcs_f1": 0.0,
            "final_ok": False,
            "exact_trace_match": False,
            "score": 0.0,
            "matched_prefix": 0,
            "lcs_len": 0,
            "expected_events_len": len(expected_events),
            "got_events_len": 0,
            "error": f"Unknown verifier kind: {kind}",
        }

    ok_j, payload, err = extract_json_payload(text)
    if not ok_j or not isinstance(payload, dict):
        return {
            "passed": False,
            "kind": kind,
            "prefix_match_ratio": 0.0,
            "lcs_f1": 0.0,
            "final_ok": False,
            "exact_trace_match": False,
            "score": 0.0,
            "matched_prefix": 0,
            "lcs_len": 0,
            "expected_events_len": len(expected_events),
            "got_events_len": 0,
            "error": err or "Expected JSON object with `events` and `final`.",
        }

    got_events = payload.get("events")
    if not isinstance(got_events, list):
        return {
            "passed": False,
            "kind": kind,
            "prefix_match_ratio": 0.0,
            "lcs_f1": 0.0,
            "final_ok": False,
            "exact_trace_match": False,
            "score": 0.0,
            "matched_prefix": 0,
            "lcs_len": 0,
            "expected_events_len": len(expected_events),
            "got_events_len": 0,
            "error": "Field `events` must be a JSON list.",
        }

    has_final = "final" in payload
    final_ok = bool(has_final and semantic_json_equal(payload.get("final"), expected_final))

    # 1. Longest matching prefix ratio
    matched_prefix = 0
    for ge, ee in zip(got_events, expected_events):
        if semantic_json_equal(ge, ee):
            matched_prefix += 1
        else:
            break
    denom_prefix = max(len(expected_events), len(got_events), 1)
    prefix_match_ratio = matched_prefix / denom_prefix

    # 2. Normalized LCS F1
    lcs_len = _lcs_length(expected_events, got_events)
    denom_lcs = len(expected_events) + len(got_events)
    lcs_f1 = (2.0 * lcs_len / denom_lcs) if denom_lcs > 0 else 1.0

    # 3. Exact trace match & passed
    events_exact = (len(got_events) == len(expected_events)) and (matched_prefix == len(expected_events))
    exact_trace_match = bool(events_exact and final_ok)
    passed = bool(exact_trace_match and final_ok)

    # 4. Dense stepwise score
    score = (
        0.35 * prefix_match_ratio
        + 0.35 * lcs_f1
        + 0.15 * float(final_ok)
        + 0.15 * float(exact_trace_match)
    )
    score = round(min(1.0, max(0.0, score)), 6)

    error_msg = ""
    if not passed:
        parts = []
        if not events_exact:
            parts.append(
                f"Event trace mismatch (prefix={matched_prefix}/{len(expected_events)}, "
                f"lcs={lcs_len}/{len(expected_events)}, got_len={len(got_events)})"
            )
        if not final_ok:
            parts.append(f"Final mismatch: expected {expected_final!r}, got {payload.get('final')!r}")
        error_msg = "; ".join(parts)

    return {
        "passed": passed,
        "kind": kind,
        "prefix_match_ratio": round(prefix_match_ratio, 6),
        "lcs_f1": round(lcs_f1, 6),
        "final_ok": final_ok,
        "exact_trace_match": exact_trace_match,
        "score": score,
        "matched_prefix": matched_prefix,
        "lcs_len": lcs_len,
        "expected_events_len": len(expected_events),
        "got_events_len": len(got_events),
        "error": error_msg,
    }


# ---------------------------------------------------------------------------
# Prompts & Unconstrained Stepwise Thinking Trace Builder
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert systems and programming-language execution analyst. "
    "Given an unmodified multi-function open-source program, a concrete invocation, "
    "and a list of observed function boundaries, trace the program's exact runtime execution "
    "and output the exact ordered sequence of naturally occurring RETURN boundary events "
    "together with the final result in a single JSON block. "
    "No logging or print instrumentation exists in the source; reason freely to compute exact boundary values."
)

LANG_RULES: dict[str, str] = {
    "c": (
        "- Traced natively on the compiled binary (`gcc -g -O0 -fno-inline` + `gdb` entry/finish hooks).\n"
        "- Events fire in chronological **return order** (when each observed C function returns).\n"
        "- `args` captures formal parameters at function entry: scalar integers/enums/chars as JSON integers, "
        "`bool` as JSON booleans, `const char *` C-string parameters as JSON strings, `NULL` pointers as `null`, "
        "and non-string buffer/struct pointers as `\"<ptr>\"`.\n"
        "- `value` captures the exact return value (`null` for `void`, `\"<ptr>\"` for non-string pointers)."
    ),
    "lua": (
        "- Traced natively in Lua 5.4 via `debug.sethook` on call/return boundaries.\n"
        "- Events fire in chronological **return order** (including tail calls returning in LIFO frame order).\n"
        "- `args` captures formal parameters at entry (omitting method receiver `self`): primitives as JSON values, "
        "plain arrays/tables as JSON arrays/objects (sorted keys), non-UTF-8 binary strings as `\"hex:<lowercase_hex>\"`, "
        "functions as `\"<fn>\"`, and metatabled/object/ref-keyed tables as `\"<obj>\"`.\n"
        "- `value` captures the primary return value (`null` if nil/none)."
    ),
    "python": (
        "- Traced natively in Python 3 via `sys.setprofile` on call/return events.\n"
        "- Events fire in chronological **return order**.\n"
        "- `args` captures entry parameter values (omitting `self`/`cls`): primitives as JSON values, "
        "`bytes`/`bytearray` as lowercase hex strings, lists/tuples as JSON arrays, dicts as sorted-key JSON objects, "
        "and custom class instances as `\"<ClassName>\"`.\n"
        "- `value` captures the exact returned object normalized by the same rules (`null` for `None`)."
    ),
    "javascript": (
        "- Traced natively in Node.js via non-invasive runtime call-boundary wrappers (unmodified source).\n"
        "- Events fire in chronological **return order**.\n"
        "- `args` captures entry argument values: primitives as JSON values, `undefined` as `null`, "
        "`Uint8Array`/typed arrays as JSON integer arrays, plain objects with sorted keys, functions as `\"<fn>\"`, "
        "`RegExp` as string, and class instances as `\"<ClassName>\"` (or `\"<obj>\"` for method-bearing objects).\n"
        "- `value` captures the exact return value (`null` for `undefined`)."
    ),
}

LANG_FENCE: dict[str, str] = {
    "c": "c",
    "lua": "lua",
    "python": "python",
    "javascript": "javascript",
}


def build_user_prompt(
    *,
    language: str,
    description: str,
    prompt_files: dict[str, str],
    invocation_label: str,
    invocation_code: str,
    observed_functions: list[str],
) -> str:
    fence = LANG_FENCE[language]
    sections = [
        f"Trace the natural function-return boundary events for the following unmodified **{language.upper()}** program.",
        f"**Task**: {description}.",
        f"**Observed Function Boundaries**: `{json.dumps(observed_functions)}`",
        "",
        "### Source Files (Unmodified)",
    ]
    for rel, content in prompt_files.items():
        sections.append(f"#### `{rel}`")
        sections.append(f"```{fence}\n{content.rstrip()}\n```")
    sections.extend([
        "",
        f"### {invocation_label}",
        f"```{fence}\n{invocation_code.rstrip()}\n```",
        "",
        "### Boundary Event Normalization Rules",
        LANG_RULES[language],
        "",
        "### Output Contract",
        "Return a single `json` fenced block with exact keys `events` and `final`:",
        "```json",
        '{"events": [{"kind": "RETURN", "fn": "...", "args": [...], "value": ...}], "final": ...}',
        "```",
    ])
    return "\n".join(sections)


def build_structured_thinking(
    *,
    language: str,
    description: str,
    observed_functions: list[str],
    events: list[dict[str, Any]],
    final_val: Any,
) -> str:
    """Build concise, non-bloated unconstrained reasoning walking through the key checkpoints."""
    lines = [
        f"We need to trace the unmodified {language} execution for: {description}.",
        f"Observed boundary functions: {', '.join(f'`{fn}`' for fn in observed_functions)}. "
        "Remember that `RETURN` events are emitted in post-order (as each observed call completes, inner helpers before their callers).",
        "",
        "Stepwise boundary derivation:",
    ]
    for idx, ev in enumerate(events, 1):
        args_s = json_compact(ev["args"])
        val_s = json_compact(ev["value"])
        if len(args_s) > 120:
            args_s = args_s[:117] + "..."
        if len(val_s) > 120:
            val_s = val_s[:117] + "..."
        lines.append(f"{idx}. `{ev['fn']}` returns with entry args `{args_s}` -> `{val_s}`.")
    lines.extend([
        "",
        f"Total natural boundary events: {len(events)}.",
        f"Combining the final outputs yields `final = {json_compact(final_val)}`.",
    ])
    return "\n".join(lines)


def _make_row(
    *,
    row_id: str,
    family: str,
    language: str,
    split: str,
    oss_repo: str,
    repo_dir: Path,
    source_files: list[str],
    observed_functions: list[str],
    user_prompt: str,
    events: list[dict[str, Any]],
    final_val: Any,
    description: str,
    tracer_kind: str,
) -> dict[str, Any]:
    lic = detect_license(repo_dir) if repo_dir.is_dir() else "unknown"
    commit = get_git_commit(repo_dir) if repo_dir.is_dir() else ""
    payload = {"events": events, "final": final_val}
    assistant_text = f"```json\n{json_compact(payload)}\n```"
    thinking = build_structured_thinking(
        language=language,
        description=description,
        observed_functions=observed_functions,
        events=events,
        final_val=final_val,
    )
    track = f"wave29b-boundary-{language}"
    split_component = f"{language}::{oss_repo.lower()}"
    source_hash = sha256_text(f"{oss_repo}::{','.join(source_files)}::{user_prompt}")
    task_hash = sha256_text(f"{track}::{row_id}::{user_prompt}")
    return {
        "schema": "wave29b-boundary-checkpoints/v1",
        "id": row_id,
        "family": family,
        "language": language,
        "split": split,
        "wave": WAVE_NAME,
        "track": track,
        "pairId": row_id,
        "split_component": split_component,
        "sourceHash": source_hash,
        "taskHash": task_hash,
        "verifier": {"kind": VERIFIER_KIND},
        "task": {
            "language": language,
            "observedFunctions": observed_functions,
            "expectedEvents": events,
            "expectedFinal": final_val,
            "eventCount": len(events),
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking},
                    {"type": "text", "text": assistant_text},
                ],
            },
        ],
        "metadata": {
            "oss_repo": oss_repo,
            "oss_commit": commit,
            "license": lic,
            "source_files": source_files,
            "tracer": tracer_kind,
            "event_count": len(events),
            "unique_event_count": len({json_compact(e) for e in events}),
            "observed_functions": observed_functions,
            "description": description,
        },
    }


# ---------------------------------------------------------------------------
# Builders for All 4 Languages
# ---------------------------------------------------------------------------

def _build_c_row(sp: specs_c.CTaskSpec) -> dict[str, Any]:
    files = specs_c.load_c_files(sp)
    tr_out = tracers.trace_c_gdb(
        files,
        sp.compile_sources,
        sp.driver_c,
        sp.observed_functions,
        final_fn=sp.final_fn,
        extra_cflags=sp.extra_cflags,
        cstr_params=sp.cstr_params,
        raw_ptr_params=sp.raw_ptr_params,
    )
    events = tr_out["events"]
    if not (MIN_EVENTS <= len(events) <= MAX_EVENTS):
        raise RuntimeError(f"{sp.task_id}: event count {len(events)} outside [{MIN_EVENTS}, {MAX_EVENTS}]")
    show_keys = sp.prompt_files or sp.repo_files
    prompt_files = {k: files[k] for k in show_keys}
    user_prompt = build_user_prompt(
        language="c",
        description=sp.description,
        prompt_files=prompt_files,
        invocation_label="C Entry Driver (`wave29b_entry` return value is `final`)",
        invocation_code=sp.driver_c,
        observed_functions=sp.observed_functions,
    )
    return _make_row(
        row_id=sp.task_id,
        family=sp.family,
        language="c",
        split=sp.split,
        oss_repo=sp.oss_repo,
        repo_dir=specs_c.repo_dir_for(sp.oss_repo),
        source_files=list(prompt_files.keys()),
        observed_functions=sp.observed_functions,
        user_prompt=user_prompt,
        events=events,
        final_val=tr_out["final"],
        description=sp.description,
        tracer_kind="gcc-g-O0+gdb-FinishBreakpoint",
    )


def _build_lua_row(sp: specs_lua.LuaTaskSpec) -> dict[str, Any]:
    files = specs_lua.load_lua_files(sp)
    tr_out = tracers.trace_lua_sethook(files, sp.fn_patterns, sp.setup_code, sp.run_code)
    events = tr_out["events"]
    if not (MIN_EVENTS <= len(events) <= MAX_EVENTS):
        raise RuntimeError(f"{sp.task_id}: event count {len(events)} outside [{MIN_EVENTS}, {MAX_EVENTS}]")
    show_keys = sp.prompt_files or sp.repo_files
    prompt_files = {k: files[k] for k in show_keys}
    observed = list(sp.fn_patterns.keys())
    inv_code = f"-- Setup (executed before tracing starts):\n{sp.setup_code}\n\n-- Traced execution (return value is `final`):\n{sp.run_code}"
    user_prompt = build_user_prompt(
        language="lua",
        description=sp.description,
        prompt_files=prompt_files,
        invocation_label="Lua 5.4 Invocation",
        invocation_code=inv_code,
        observed_functions=observed,
    )
    return _make_row(
        row_id=sp.task_id,
        family=sp.family,
        language="lua",
        split=sp.split,
        oss_repo=sp.oss_repo,
        repo_dir=specs_lua.repo_dir_for(sp.oss_repo),
        source_files=list(prompt_files.keys()),
        observed_functions=observed,
        user_prompt=user_prompt,
        events=events,
        final_val=tr_out["final"],
        description=sp.description,
        tracer_kind="lua5.4-debug.sethook",
    )


def _build_py_row(sp: specs_py.PyTaskSpec) -> dict[str, Any]:
    prompt_files = specs_py.load_py_prompt_files(sp)
    tr_out = tracers.trace_python_setprofile(
        {},
        sp.observed_functions,
        sp.setup_code,
        sp.run_code,
        extra_sys_paths=[specs_py.sys_path_for(sp.oss_repo)],
        target_files=sp.target_files,
    )
    events = tr_out["events"]
    if not (MIN_EVENTS <= len(events) <= MAX_EVENTS):
        raise RuntimeError(f"{sp.task_id}: event count {len(events)} outside [{MIN_EVENTS}, {MAX_EVENTS}]")
    inv_code = f"# Setup (executed before sys.setprofile starts):\n{sp.setup_code}\n\n# Traced execution (return value is `final`):\ndef run():\n" + "\n".join(
        "    " + ln for ln in sp.run_code.splitlines()
    )
    user_prompt = build_user_prompt(
        language="python",
        description=sp.description,
        prompt_files=prompt_files,
        invocation_label="Python 3 Invocation",
        invocation_code=inv_code,
        observed_functions=sp.observed_functions,
    )
    return _make_row(
        row_id=sp.task_id,
        family=sp.family,
        language="python",
        split=sp.split,
        oss_repo=sp.oss_repo,
        repo_dir=specs_py.repo_dir_for(sp.oss_repo),
        source_files=list(prompt_files.keys()),
        observed_functions=sp.observed_functions,
        user_prompt=user_prompt,
        events=events,
        final_val=tr_out["final"],
        description=sp.description,
        tracer_kind="python3-sys.setprofile",
    )


def _build_js_row(sp: specs_js.JsTaskSpec) -> dict[str, Any]:
    files = specs_js.load_js_files(sp)
    tr_out = tracers.trace_js_boundary(files, sp.setup_code, sp.run_code)
    events = tr_out["events"]
    if not (MIN_EVENTS <= len(events) <= MAX_EVENTS):
        raise RuntimeError(f"{sp.task_id}: event count {len(events)} outside [{MIN_EVENTS}, {MAX_EVENTS}]")
    show_keys = sp.prompt_files or sp.repo_files
    prompt_files = {k: files[k] for k in show_keys}
    # Show clean, non-wrapper setup/invocation in the prompt
    clean_setup = "\n".join(
        ln for ln in sp.setup_code.splitlines()
        if "__wrap(" not in ln and "Object.getPrototypeOf" not in ln
    )
    clean_setup = re.sub(r'__loadModuleWithWraps\(([^,]+),\s*\[[^\]]*\]\)', r'require("./" + \1)', clean_setup)
    inv_code = f"// Setup:\n{clean_setup}\n\n// Traced execution (return value is `final`):\nfunction run() {{\n" + "\n".join(
        "  " + ln for ln in sp.run_code.splitlines()
    ) + "\n}"
    user_prompt = build_user_prompt(
        language="javascript",
        description=sp.description,
        prompt_files=prompt_files,
        invocation_label="JavaScript (Node.js) Invocation",
        invocation_code=inv_code,
        observed_functions=sp.observed_functions,
    )
    return _make_row(
        row_id=sp.task_id,
        family=sp.family,
        language="javascript",
        split=sp.split,
        oss_repo=sp.oss_repo,
        repo_dir=specs_js.repo_dir_for(sp.oss_repo),
        source_files=list(prompt_files.keys()),
        observed_functions=sp.observed_functions,
        user_prompt=user_prompt,
        events=events,
        final_val=tr_out["final"],
        description=sp.description,
        tracer_kind="node-runtime-boundary-wrapper",
    )


def build_all_rows(workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jobs: list[tuple[str, Any]] = []
    for sp in specs_c.get_c_specs():
        jobs.append(("c", sp))
    for sp in specs_lua.get_lua_specs():
        jobs.append(("lua", sp))
    for sp in specs_py.get_py_specs():
        jobs.append(("python", sp))
    for sp in specs_js.get_js_specs():
        jobs.append(("javascript", sp))

    def _run_job(item: tuple[str, Any]) -> dict[str, Any]:
        lang, sp = item
        if lang == "c":
            return _build_c_row(sp)
        if lang == "lua":
            return _build_lua_row(sp)
        if lang == "python":
            return _build_py_row(sp)
        return _build_js_row(sp)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        all_rows = list(ex.map(_run_job, jobs))

    train_rows = [r for r in all_rows if r["split"] == "train"]
    eval_rows = [r for r in all_rows if r["split"] == "eval"]
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Negative Checks & Partial-Score Ordering Audit
# ---------------------------------------------------------------------------

def _corrupt_final(val: Any) -> Any:
    if isinstance(val, bool):
        return not val
    if isinstance(val, int):
        return val + 99991
    if isinstance(val, float):
        return val + 123.456
    if isinstance(val, str):
        return val + "__WRONG__"
    if isinstance(val, list):
        return ["__WRONG__"] + list(val)
    if isinstance(val, dict):
        d = copy.deepcopy(val)
        d["__wrong__"] = True
        return d
    return "__WRONG_FINAL__"


def _make_swapped_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evs = copy.deepcopy(events)
    for i in range(len(evs) - 1):
        if not semantic_json_equal(evs[i], evs[i + 1]):
            evs[i], evs[i + 1] = evs[i + 1], evs[i]
            return evs
    # Fallback: reverse and perturb
    evs.reverse()
    return evs


def _fmt_pred(events: list[dict[str, Any]], final_val: Any) -> str:
    return f"```json\n{json_compact({'events': events, 'final': final_val})}\n```"


def run_verification_and_negative_audit(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    gold_passed = 0
    neg_checked = 0
    neg_rejected = 0
    ordering_passed = 0
    by_lang: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []
    score_samples: dict[str, list[float]] = {
        "gold": [],
        "prefix_correct_right_final": [],
        "wrong_final_all_events": [],
        "prefix_correct_wrong_final": [],
        "dropped_middle": [],
        "swapped_order": [],
        "fabricated_event": [],
        "final_only": [],
        "empty": [],
    }

    for r in rows:
        tid = r["id"]
        lang = r["language"]
        bt = by_lang.setdefault(lang, {"total": 0, "goldPassed": 0, "negChecked": 0, "negRejected": 0, "orderingPassed": 0})
        bt["total"] += 1

        exp_evs = r["task"]["expectedEvents"]
        exp_fin = r["task"]["expectedFinal"]
        bad_fin = _corrupt_final(exp_fin)
        mid = len(exp_evs) // 2

        # 0. Gold check
        gold = verify_wave29b_prediction(r)
        score_samples["gold"].append(gold["score"])
        if gold["passed"] and gold["exact_trace_match"] and gold["final_ok"] and gold["score"] == 1.0:
            gold_passed += 1
            bt["goldPassed"] += 1
        else:
            failures.append({"id": tid, "check": "gold", "detail": gold})

        # Negative probes
        dropped_evs = exp_evs[:mid] + exp_evs[mid + 1:]
        swapped_evs = _make_swapped_events(exp_evs)
        fab_evs = exp_evs[:mid] + [{"kind": "RETURN", "fn": "__fabricated_fn__", "args": [0], "value": -1}] + exp_evs[mid:]
        pref_evs = exp_evs[:-1]

        probes = [
            ("neg_dropped_middle", _fmt_pred(dropped_evs, exp_fin), "dropped_middle"),
            ("neg_swapped_order", _fmt_pred(swapped_evs, exp_fin), "swapped_order"),
            ("neg_fabricated_event", _fmt_pred(fab_evs, exp_fin), "fabricated_event"),
            ("neg_final_only", _fmt_pred([], exp_fin), "final_only"),
            ("neg_prefix_correct_right_final", _fmt_pred(pref_evs, exp_fin), "prefix_correct_right_final"),
            ("neg_wrong_final_all_events", _fmt_pred(exp_evs, bad_fin), "wrong_final_all_events"),
            ("neg_prefix_correct_wrong_final", _fmt_pred(pref_evs, bad_fin), "prefix_correct_wrong_final"),
            ("neg_empty", _fmt_pred([], bad_fin), "empty"),
        ]
        probe_res: dict[str, dict[str, Any]] = {}
        for pname, ptxt, skey in probes:
            res = verify_wave29b_prediction(r, ptxt)
            probe_res[skey] = res
            score_samples[skey].append(res["score"])
            neg_checked += 1
            bt["negChecked"] += 1
            if not res["passed"] and not res["exact_trace_match"]:
                neg_rejected += 1
                bt["negRejected"] += 1
            else:
                failures.append({"id": tid, "check": pname, "detail": res})

        # Strict partial-score monotonicity checks:
        # 1) gold (1.0) > prefix_correct_right_final > wrong_final_all_events (0.70) > final_only (0.15) > empty (0.0)
        # 2) prefix_correct_wrong_final > final_only (0.15) > empty (0.0)
        s_gold = gold["score"]
        s_pref_rf = probe_res["prefix_correct_right_final"]["score"]
        s_wf = probe_res["wrong_final_all_events"]["score"]
        s_pref_wf = probe_res["prefix_correct_wrong_final"]["score"]
        s_fo = probe_res["final_only"]["score"]
        s_emp = probe_res["empty"]["score"]

        ord_ok = (
            s_gold > s_pref_rf > s_wf > s_fo > s_emp
            and s_pref_wf > s_fo > s_emp
            and s_emp == 0.0
        )
        if ord_ok:
            ordering_passed += 1
            bt["orderingPassed"] += 1
        else:
            failures.append({
                "id": tid,
                "check": "partial_score_ordering",
                "detail": {
                    "gold": s_gold,
                    "prefix_correct_right_final": s_pref_rf,
                    "wrong_final_all_events": s_wf,
                    "prefix_correct_wrong_final": s_pref_wf,
                    "final_only": s_fo,
                    "empty": s_emp,
                },
            })

    mean_scores = {k: round(statistics.mean(v), 4) if v else 0.0 for k, v in score_samples.items()}
    return {
        "label": label,
        "total": len(rows),
        "goldPassed": gold_passed,
        "negChecked": neg_checked,
        "negRejected": neg_rejected,
        "partialOrderingPassed": ordering_passed,
        "meanScoresByProbe": mean_scores,
        "byLanguage": by_lang,
        "allPassed": (
            gold_passed == len(rows)
            and neg_rejected == neg_checked
            and ordering_passed == len(rows)
        ),
        "failures": failures[:15],
    }


def run_overlap_and_hygiene_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    existing_eval_repos: set[str],
) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r["id"]) for r in rows},
            "family": {str(r["family"]) for r in rows},
            "sourceHash": {str(r["sourceHash"]) for r in rows},
            "taskHash": {str(r["taskHash"]) for r in rows},
            "split_component": {str(r["split_component"]) for r in rows},
            "oss_repo": {str(r["metadata"]["oss_repo"]).lower() for r in rows},
        }

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    train_vs_eval = {k: sorted(tr[k] & ev[k]) for k in tr}
    train_vs_existing = sorted(tr["oss_repo"] & existing_eval_repos)
    eval_vs_existing = sorted(ev["oss_repo"] & existing_eval_repos)

    # Verify ZERO synthetic tracing instrumentation leaked into shown source prompts
    instr_leaks: list[str] = []
    for r in train_rows + eval_rows:
        uprompt = str((r.get("messages") or [])[1].get("content") or "")
        for bad_tok in ("__wave29b_harness", "__w29b_wrapped", "__loadModuleWithWraps", "debug.sethook", "FinishBreakpoint"):
            if bad_tok in uprompt and bad_tok != "debug.sethook":
                instr_leaks.append(f"{r['id']}: leaked harness token `{bad_tok}`")

    total_leaks = (
        sum(len(v) for v in train_vs_eval.values())
        + len(train_vs_existing)
        + len(eval_vs_existing)
        + len(instr_leaks)
    )
    return {
        "totalLeaks": total_leaks,
        "clean": total_leaks == 0,
        "trainUniqueOssRepos": len(tr["oss_repo"]),
        "evalUniqueOssRepos": len(ev["oss_repo"]),
        "totalUniqueOssRepos": len(tr["oss_repo"] | ev["oss_repo"]),
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "existingEvalReposChecked": len(existing_eval_repos),
        "trainVsEvalOverlaps": train_vs_eval,
        "trainVsExistingEvalBenchmarks": train_vs_existing,
        "evalVsExistingEvalBenchmarks": eval_vs_existing,
        "instrumentationLeaks": instr_leaks[:10],
    }


def _event_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = [int(r["task"]["eventCount"]) for r in rows]
    by_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({r["language"] for r in rows}):
        lc = [int(r["task"]["eventCount"]) for r in rows if r["language"] == lang]
        by_lang[lang] = {
            "count": len(lc),
            "min": min(lc),
            "median": statistics.median(lc),
            "max": max(lc),
            "mean": round(statistics.mean(lc), 2),
        }
    return {
        "overall": {
            "count": len(counts),
            "min": min(counts),
            "median": statistics.median(counts),
            "max": max(counts),
            "mean": round(statistics.mean(counts), 2),
            "allInRange3To16": all(3 <= c <= 16 for c in counts),
        },
        "byLanguage": by_lang,
    }


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Re-run verification & audit on existing JSONLs")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    existing_eval_repos = load_all_existing_eval_repos()

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        print("[wave29b] Capturing native non-invasive function-boundary traces across C, Lua, Python, JS...", file=sys.stderr, flush=True)
        train_rows, eval_rows = build_all_rows(workers=args.workers)
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)
        print(f"[wave29b] Wrote train={len(train_rows)} -> {TRAIN_OUT_PATH}", file=sys.stderr, flush=True)
        print(f"[wave29b] Wrote eval={len(eval_rows)}  -> {EVAL_OUT_PATH}", file=sys.stderr, flush=True)

    print("[wave29b] Running gold + negative + partial-score ordering audit...", file=sys.stderr, flush=True)
    train_ver = run_verification_and_negative_audit(train_rows, "train")
    eval_ver = run_verification_and_negative_audit(eval_rows, "eval")
    overlap_audit = run_overlap_and_hygiene_audit(train_rows, eval_rows, existing_eval_repos)

    def _has_structured_thinking(r: dict[str, Any]) -> bool:
        c = (r.get("messages") or [])[-1].get("content")
        return (
            isinstance(c, list)
            and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip() for p in c)
            and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
        )

    thinking_ok = all(_has_structured_thinking(r) for r in train_rows + eval_rows)
    ev_stats_train = _event_stats(train_rows)
    ev_stats_eval = _event_stats(eval_rows)

    print("[wave29b] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    audit = {
        "schema": "wave29b-boundary-checkpoints-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            len(train_rows) == 120
            and len(eval_rows) == 36
            and train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and thinking_ok
            and ev_stats_train["overall"]["allInRange3To16"]
            and ev_stats_eval["overall"]["allInRange3To16"]
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByLanguage": dict(sorted(Counter(r["language"] for r in train_rows).items())),
            "trainByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByLanguage": dict(sorted(Counter(r["language"] for r in eval_rows).items())),
            "evalByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in eval_rows).items())),
        },
        "eventLengthStats": {
            "train": ev_stats_train,
            "eval": ev_stats_eval,
        },
        "structuredThinkingAllRows": thinking_ok,
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "repoOverlapAndHygieneAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
