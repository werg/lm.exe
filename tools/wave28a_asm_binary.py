#!/usr/bin/env python3
"""Wave 28A: x86-64 `-O2` Assembly (`gcc -O2 -S` + `gdb`) & Real Binary Protocol/Format Dissection.

100% real OSS sources, strictly repo-disjoint between train and eval, and zero overlap
with RealPolyglotBench v2, SpecExecBench v2, and all other existing eval benchmarks.

Produces:
  - `runs/wave28a-asm-binary/train.jsonl` (240 rows: 90 asm-trace + 70 decompile-equiv + 80 binary-dissect)
  - `runs/wave28a-asm-binary/eval.jsonl`  (60 rows:  24 asm-trace + 18 decompile-equiv + 18 binary-dissect)
  - `runs/wave28a-asm-binary/audit.json`

Unified deterministic verifier entrypoint:
  `verify_wave28a_prediction(row, pred_text=None) -> dict[str, Any]`
covering verifier kinds:
  - `x86_64_asm_trace`
  - `x86_64_decompile_equiv`
  - `binary_format_dissect`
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
import wave28a_c_specs as cspecs  # noqa: E402
import wave28a_bin_specs as bspecs  # noqa: E402

OUT_DIR = _REPO_ROOT / "runs" / "wave28a-asm-binary"
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.S)


# ---------------------------------------------------------------------------
# Metadata & Overlap Helpers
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
    """Scan all existing benchmark/eval JSONLs under `runs/` for strict 0-overlap guarantees."""
    repos: set[str] = set()
    patterns = [
        str(_REPO_ROOT / "runs" / "*bench*" / "*.jsonl"),
        str(_REPO_ROOT / "runs" / "*eval*" / "*.jsonl"),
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
                        for k in ("oss_repo", "repo", "sourceRepo"):
                            v = m.get(k) or r.get(k)
                            if isinstance(v, str) and "/" in v:
                                repos.add(v.strip().lower())
            except Exception:
                continue
    return repos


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


def extract_code_block(pred_text: str) -> str:
    raw = (pred_text or "").strip()
    matches = _CODE_FENCE_RE.findall(raw)
    if matches:
        return matches[-1].strip()
    return raw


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


def _norm_hex_val(v: Any) -> str:
    s = str(v).strip().lower()
    if s.startswith("0x"):
        try:
            return hex(int(s, 16))
        except Exception:
            return s
    return s


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier Entrypoint
# ---------------------------------------------------------------------------

def verify_wave28a_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified deterministic verifier covering all 3 Wave 28A verifier kinds:
      - `x86_64_asm_trace`
      - `x86_64_decompile_equiv`
      - `binary_format_dissect`
    """
    text = extract_assistant_text(row) if pred_text is None else str(pred_text)
    kind = str((row.get("verifier") or {}).get("kind") or "")
    task = row.get("task") or {}

    if kind == "x86_64_asm_trace":
        ok_j, payload, err = extract_json_payload(text)
        if not ok_j or not isinstance(payload, dict):
            return {"passed": False, "kind": kind, "error": err or "Expected JSON object."}
        expected = task.get("expectedTrace") or {}
        if set(payload.keys()) != set(expected.keys()):
            return {
                "passed": False,
                "kind": kind,
                "error": f"Key mismatch: expected {sorted(expected.keys())}, got {sorted(payload.keys())}",
            }
        for k, exp_v in expected.items():
            got_v = payload.get(k)
            if k == "rax_hex":
                if _norm_hex_val(got_v) != _norm_hex_val(exp_v):
                    return {"passed": False, "kind": kind, "error": f"Mismatch on `{k}`: expected {exp_v!r}, got {got_v!r}"}
            elif k == "out_hex":
                if not isinstance(got_v, str) or got_v.strip().lower() != str(exp_v).strip().lower():
                    return {"passed": False, "kind": kind, "error": f"Mismatch on `out_hex`: expected {exp_v!r}, got {got_v!r}"}
            elif k == "checkpoint_values":
                if not isinstance(got_v, list) or len(got_v) != len(exp_v):
                    return {"passed": False, "kind": kind, "error": f"Length mismatch on `checkpoint_values`"}
                if any(_norm_hex_val(g) != _norm_hex_val(e) for g, e in zip(got_v, exp_v)):
                    return {"passed": False, "kind": kind, "error": f"Mismatch on `checkpoint_values`: expected {exp_v!r}, got {got_v!r}"}
            else:
                if type(got_v) is not type(exp_v) or got_v != exp_v:
                    return {"passed": False, "kind": kind, "error": f"Mismatch on `{k}`: expected {exp_v!r}, got {got_v!r}"}
        return {"passed": True, "kind": kind, "error": ""}

    if kind == "x86_64_decompile_equiv":
        code = extract_code_block(text)
        if not code.strip():
            return {"passed": False, "kind": kind, "error": "Empty code prediction."}
        abi = str(task["abi"])
        target_lang = str(task["targetLang"])
        vectors = list(task["testVectors"])
        expected_out = list(task["expectedOutputs"])
        if target_lang == "c":
            ok, got_out, err = cspecs.run_candidate_c_on_vectors(abi, code, vectors)
        elif target_lang == "python":
            ok, got_out, err = cspecs.run_candidate_py_on_vectors(abi, code, vectors)
        else:
            return {"passed": False, "kind": kind, "error": f"Unknown targetLang: {target_lang}"}
        if not ok:
            return {"passed": False, "kind": kind, "error": err}
        matched = sum(1 for g, e in zip(got_out, expected_out) if g == e)
        if matched != len(expected_out):
            first_diff = next(
                (i for i, (g, e) in enumerate(zip(got_out, expected_out)) if g != e),
                -1,
            )
            return {
                "passed": False,
                "kind": kind,
                "matchedVectors": matched,
                "totalVectors": len(expected_out),
                "error": f"Vector {first_diff} mismatch: expected {expected_out[first_diff]}, got {got_out[first_diff]}",
            }
        return {
            "passed": True,
            "kind": kind,
            "matchedVectors": matched,
            "totalVectors": len(expected_out),
            "error": "",
        }

    if kind == "binary_format_dissect":
        subtype = str(task.get("subtype") or "")
        if subtype == "dissect":
            ok_j, payload, err = extract_json_payload(text)
            if not ok_j:
                return {"passed": False, "kind": kind, "subtype": subtype, "error": err}
            expected = task.get("expectedJson")
            if not semantic_json_equal(payload, expected):
                return {
                    "passed": False,
                    "kind": kind,
                    "subtype": subtype,
                    "error": "Decoded JSON does not match exact ground truth.",
                }
            return {"passed": True, "kind": kind, "subtype": subtype, "error": ""}
        if subtype == "synth":
            code = extract_code_block(text)
            if not code.strip():
                return {"passed": False, "kind": kind, "subtype": subtype, "error": "Empty Python code."}
            ok, err = bspecs.verify_synth_python(code, list(task.get("synthTests") or []))
            return {"passed": ok, "kind": kind, "subtype": subtype, "error": err}
        return {"passed": False, "kind": kind, "error": f"Unknown binary_format_dissect subtype: {subtype}"}

    return {"passed": False, "kind": kind, "error": f"Unknown verifier kind: {kind}"}


# ---------------------------------------------------------------------------
# Prompt & Structured Thinking Trace Formatting
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_ASM_TRACE = (
    "You are an expert x86-64 systems engineer and reverse-engineering analyst. "
    "Given real GCC-compiled x86-64 assembly (`fn_target`) and concrete System V AMD64 ABI inputs, "
    "trace register allocation, bit shifts, addressing modes, control flow, and memory mutations precisely, "
    "then output ONLY the requested flat JSON object inside a ```json ... ``` code fence."
)

SYSTEM_PROMPT_DECOMPILE = (
    "You are an expert x86-64 reverse engineer and compiler specialist. "
    "Given real GCC-compiled x86-64 assembly (`fn_target`) and its exact function signature, "
    "reconstruct clean, standalone, bit-exact executable source code in the requested target language "
    "(without inline assembly or FFI shortcuts), inside a single fenced code block."
)

SYSTEM_PROMPT_BINARY = (
    "You are an expert binary format analyst and systems protocol engineer. "
    "Dissect real binary artifacts with exact byte-offset, endianness, bitfield, varint, and checksum precision, "
    "or synthesize clean pure-Python stdlib binary parsers/encoders verified against real wire fixtures."
)


def _format_trace_inputs_block(abi: str, vec: dict[str, Any]) -> str:
    sig = cspecs.ABI_SIGNATURES[abi]["c_sig"]
    lines = [f"- Calling convention: System V AMD64 ABI (`{sig}`)"]
    if abi in ("u32_from_u32", "u64_from_u64", "i32_from_i32", "i32_from_u32", "u32_from_i32"):
        a = int(vec["a"])
        lines.append(f"- `rdi` (`a`) = `{a}` (`0x{a & 0xffffffffffffffff:x}`)")
    elif abi in ("u32_from_u32_u32", "u64_from_u64_u64"):
        a, b = int(vec["a"]), int(vec["b"])
        lines.append(f"- `rdi` (`a`) = `{a}` (`0x{a & 0xffffffffffffffff:x}`)")
        lines.append(f"- `rsi` (`b`) = `{b}` (`0x{b & 0xffffffffffffffff:x}`)")
    elif abi == "i32_from_i32_i32_i32":
        lines.append(f"- `edi` (`a`) = `{vec['a']}`, `esi` (`b`) = `{vec['b']}`, `edx` (`c`) = `{vec['c']}`")
    elif abi in ("u32_from_buf_len", "i32_from_buf_len", "u64_from_buf_len", "inplace_buf_len"):
        hx = vec["buf_hex"]
        lines.append(f"- `rdi` (`buf`) -> bytes (hex): `{hx}` ({len(bytes.fromhex(hx))} bytes, zero-padded beyond `len`)")
        lines.append(f"- `rsi` (`len`) = `{len(bytes.fromhex(hx))}`")
    elif abi in ("u32_from_buf_len_seed", "u64_from_buf_len_seed"):
        hx = vec["buf_hex"]
        s = int(vec["seed"])
        lines.append(f"- `rdi` (`buf`) -> bytes (hex): `{hx}` ({len(bytes.fromhex(hx))} bytes)")
        lines.append(f"- `rsi` (`len`) = `{len(bytes.fromhex(hx))}`")
        lines.append(f"- `rdx` (`seed`) = `{s}` (`0x{s:x}`)")
    elif abi == "u64_from_buf_len_seed2":
        hx = vec["buf_hex"]
        s0, s1 = int(vec["s0"]), int(vec["s1"])
        lines.append(f"- `rdi` (`buf`) -> bytes (hex): `{hx}` ({len(bytes.fromhex(hx))} bytes)")
        lines.append(f"- `rsi` (`len`) = `{len(bytes.fromhex(hx))}`")
        lines.append(f"- `rdx` (`s0`) = `{s0}` (`0x{s0:x}`), `rcx` (`s1`) = `{s1}` (`0x{s1:x}`)")
    elif abi in ("i32_from_cstr", "u32_from_cstr", "u64_from_cstr", "inplace_cstr"):
        hx = vec["s_hex"]
        lines.append(f"- `rdi` (`s`) -> NUL-terminated byte string (hex, excluding trailing `00`): `{hx}` ({len(bytes.fromhex(hx))} bytes)")
    elif abi == "i32_from_cstr_cstr":
        lines.append(f"- `rdi` (`a`) -> NUL-terminated bytes (hex): `{vec['a_hex']}`")
        lines.append(f"- `rsi` (`b`) -> NUL-terminated bytes (hex): `{vec['b_hex']}`")
    elif abi == "i32_from_buf_len_buf_len":
        ah, bh = vec["a_hex"], vec["b_hex"]
        lines.append(f"- `rdi` (`a`) -> bytes (hex): `{ah}`, `rsi` (`alen`) = `{len(bytes.fromhex(ah))}`")
        lines.append(f"- `rdx` (`b`) -> bytes (hex): `{bh}`, `rcx` (`blen`) = `{len(bytes.fromhex(bh))}`")
    elif abi == "inplace_buf_buf_len":
        dh, sh = vec["dst_hex"], vec["src_hex"]
        lines.append(f"- `rdi` (`dst`, mutable) -> initial bytes (hex): `{dh}`")
        lines.append(f"- `rsi` (`src`) -> bytes (hex): `{sh}`")
        lines.append(f"- `rdx` (`len`) = `{len(bytes.fromhex(dh))}`")
    elif abi in ("outbuf_from_u64", "outbuf_from_i64"):
        v = int(vec["val"])
        lines.append(f"- `rdi` (`out`) -> zero-initialized 64-byte output buffer")
        lines.append(f"- `rsi` (`val`) = `{v}` (`0x{v & 0xffffffffffffffff:x}`)")
    elif abi in ("read_u64_out", "read_i64_out"):
        ih = vec["in_hex"]
        lines.append(f"- `rdi` (`in_buf`) -> bytes (hex): `{ih}` (zero-padded +8 bytes)")
        lines.append(f"- `rsi` (`len`) = `{len(bytes.fromhex(ih))}`")
        lines.append(f"- `rdx` (`out_val`) -> pointer to 64-bit integer initialized to `0`")
    elif abi == "outbuf_from_inbuf_len":
        ih = vec["in_hex"]
        lines.append(f"- `rdi` (`in_buf`) -> bytes (hex): `{ih}`")
        lines.append(f"- `rsi` (`len`) = `{len(bytes.fromhex(ih))}`")
        lines.append(f"- `rdx` (`out_buf`) -> zero-initialized 256-byte output buffer")
    return "\n".join(lines)


def _summarize_asm_features(display_asm: str) -> str:
    mnemonics = []
    for ln in display_asm.splitlines():
        st = ln.strip()
        if not st or st.endswith(":") or st.startswith("."):
            continue
        op = st.split()[0].lower()
        if op not in mnemonics:
            mnemonics.append(op)
    key_ops = [op for op in mnemonics if op in (
        "shr", "shl", "sar", "rol", "ror", "imul", "mul", "bswap", "lea", "cmov", "cmovl", "cmovg",
        "cmovle", "cmovge", "cmove", "cmovne", "xor", "and", "or", "movzx", "movzbl", "movsx", "movsxd",
        "movdqa", "pxor", "paddb", "cmp", "test", "tzcnt", "bsf",
    )][:10]
    if not key_ops:
        key_ops = mnemonics[:8]
    return ", ".join(key_ops)


def _build_trace_thinking(
    spec: cspecs.CFuncSpec,
    asm_info: dict[str, Any],
    vec: dict[str, Any],
    gt_trace: dict[str, Any],
) -> str:
    sig = cspecs.ABI_SIGNATURES[spec.abi]["c_sig"]
    ops = _summarize_asm_features(asm_info["display_asm"])
    parts = [
        f"1. **ABI & Entry Registers**: `fn_target` follows System V AMD64 (`{sig}`), compiled with `gcc {asm_info['opt_level']}` ({asm_info['asm_syntax']} syntax, {asm_info['instruction_count']} instructions).",
        f"2. **Instruction & Dataflow Analysis**: Key operations include `{ops}`"
        + (f", plus `{asm_info['rodata_bytes']}` bytes of `.rodata` lookup constants referenced RIP-relatively." if asm_info["has_rodata"] else "."),
        f"3. **Algorithmic Behavior**: Tracing the basic blocks and register dependencies reveals: {spec.algo_hint}.",
    ]
    if "loop_label" in gt_trace:
        chk = f"4. **Loop Checkpoint (`{gt_trace['loop_label']}`)**: Tracing the loop guard and back-edge shows `{gt_trace['loop_label']}` executes exactly `{gt_trace['loop_hits']}` time(s)"
        if "checkpoint_reg" in gt_trace:
            chk += f", with register `{gt_trace['checkpoint_reg']}` taking values `{gt_trace['checkpoint_values']}` across the traced checkpoint entries."
        else:
            chk += "."
        parts.append(chk)
    final_step = f"{5 if 'loop_label' in gt_trace else 4}. **Final Architectural State**: Upon `ret`, `rax` = `{gt_trace['rax']}` (`{gt_trace['rax_hex']}`)"
    if "out_hex" in gt_trace:
        final_step += f" and the mutated output buffer bytes are `{gt_trace['out_hex']}`"
    if "out_val" in gt_trace:
        final_step += f" and `*out_val` = `{gt_trace['out_val']}`"
    final_step += "."
    parts.append(final_step)
    return "\n".join(parts)


def _build_decompile_thinking(
    spec: cspecs.CFuncSpec,
    asm_info: dict[str, Any],
    target_lang: str,
) -> str:
    sig = cspecs.ABI_SIGNATURES[spec.abi]["c_sig" if target_lang == "c" else "py_sig"]
    ops = _summarize_asm_features(asm_info["display_asm"])
    return "\n".join([
        f"1. **Signature & ABI Mapping**: Decompiling `{sig}` from `gcc {asm_info['opt_level']}` {asm_info['asm_syntax']}-syntax x86-64 assembly ({asm_info['instruction_count']} instructions, {len(asm_info['bb_labels'])} basic-block labels).",
        f"2. **Register & Idiom Recovery**: Inspecting `{ops}`"
        + (f" together with `{asm_info['rodata_bytes']}` bytes of `.rodata` table constants" if asm_info["has_rodata"] else "")
        + " maps the compiled instruction sequence back to its exact arithmetic, bitwise, and loop semantics.",
        f"3. **Recovered Algorithm**: {spec.algo_hint}.",
        f"4. **Width & Edge-Case Verification**: Preserving exact 32-bit/64-bit unsigned wrapping, sign-extension, empty/short buffer guards, and byte order guarantees 100% bit-exact equivalence in `{target_lang}`.",
    ])


# ---------------------------------------------------------------------------
# Row Construction for All 3 Tracks
# ---------------------------------------------------------------------------

def _make_row(
    *,
    row_id: str,
    family: str,
    language: str,
    split: str,
    track: str,
    split_component: str,
    verifier_kind: str,
    task_obj: dict[str, Any],
    sys_prompt: str,
    user_prompt: str,
    thinking: str,
    assistant_text: str,
    oss_repo: str,
    source_file: str,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    rdir = cspecs.repo_dir_for(oss_repo)
    lic = detect_license(rdir) if rdir.is_dir() else "unknown"
    commit = get_git_commit(rdir) if rdir.is_dir() else ""
    source_hash = sha256_text(f"{oss_repo}::{source_file}::{extra_meta.get('orig_func', extra_meta.get('fmt_name', ''))}::{user_prompt}")
    task_hash = sha256_text(f"{track}::{row_id}::{user_prompt}")
    return {
        "schema": "wave28a-asm-binary/v1",
        "id": row_id,
        "family": family,
        "language": language,
        "split": split,
        "wave": "wave28a-asm-binary",
        "track": track,
        "pairId": row_id,
        "split_component": split_component,
        "sourceHash": source_hash,
        "taskHash": task_hash,
        "verifier": {"kind": verifier_kind},
        "task": task_obj,
        "messages": [
            {"role": "system", "content": sys_prompt},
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
            "source_file": source_file,
            **extra_meta,
        },
    }


def build_track1_rows(specs: list[cspecs.CFuncSpec], split: str, target_count: int) -> list[dict[str, Any]]:
    """Build Track 1 (`x86_64-o2-asm-trace`): 90 train / 24 eval with real `gcc -O2 -S` + `gdb` capture."""
    jobs: list[tuple[int, cspecs.CFuncSpec, dict[str, Any], int]] = []
    # Pass 1: 1st trace input from every distinct spec
    for sp in specs:
        if len(jobs) >= target_count:
            break
        jobs.append((len(jobs), sp, sp.trace_inputs[0], 0))
    # Pass 2: 2nd trace input (different opt/syntax/input) until reaching target_count
    for sp in specs:
        if len(jobs) >= target_count:
            break
        if len(sp.trace_inputs) >= 2:
            jobs.append((len(jobs), sp, sp.trace_inputs[1], 1))
    assert len(jobs) == target_count, f"Expected {target_count} Track 1 {split} jobs, got {len(jobs)}"

    def _build_one(item: tuple[int, cspecs.CFuncSpec, dict[str, Any], int]) -> dict[str, Any]:
        idx, sp, ti, variant_idx = item
        opt = str(ti.get("opt", "-O2"))
        syn = str(ti.get("syntax", "intel"))
        vec = {k: v for k, v in ti.items() if k not in ("opt", "syntax")}
        asm_info = cspecs.compile_spec_to_asm(sp, opt_level=opt, asm_syntax=syn)
        gt_trace = cspecs.run_asm_with_gdb_trace(sp.abi, asm_info["runnable_asm"], vec, asm_info["loop_labels"])

        req_keys = list(gt_trace.keys())
        key_desc = [
            f"- `rax`: exact integer return value in `rax`/`eax` (signed if signature returns `int32_t`, unsigned otherwise)",
            f"- `rax_hex`: lowercase hexadecimal representation of `rax`/`eax` (e.g. `\"0x...\"`)",
        ]
        if "out_hex" in gt_trace:
            key_desc.append("- `out_hex`: lowercase hex string of the mutated output buffer bytes (`buf[:len]` or `out[:rax]`)")
        if "out_val" in gt_trace:
            key_desc.append("- `out_val`: exact integer written to `*out_val`")
        if "loop_label" in gt_trace:
            key_desc.append(f"- `loop_label`: exact checkpoint label string (`\"{gt_trace['loop_label']}\"`)")
            key_desc.append(f"- `loop_hits`: exact integer number of times execution reaches label `{gt_trace['loop_label']}`")
        if "checkpoint_reg" in gt_trace:
            key_desc.append(f"- `checkpoint_reg`: traced register name (`\"{gt_trace['checkpoint_reg']}\"`)")
            key_desc.append(
                f"- `checkpoint_values`: list of lowercase `0x...` hex values of `{gt_trace['checkpoint_reg']}` "
                f"at the first {len(gt_trace['checkpoint_values'])} hits of `{gt_trace['loop_label']}`"
            )

        user_prompt = (
            f"Trace the following real `gcc {opt}` (`{syn}` syntax) x86-64 assembly function `fn_target` "
            f"on the concrete inputs below.\n\n"
            f"### Inputs\n{_format_trace_inputs_block(sp.abi, vec)}\n\n"
            f"### x86-64 Assembly (`gcc {opt}`, {syn} syntax)\n```asm\n{asm_info['display_asm']}\n```\n\n"
            f"### Required JSON Output Keys ({', '.join(req_keys)})\n"
            + "\n".join(key_desc)
            + "\n\nOutput ONLY a ```json ... ``` code block containing those exact keys."
        )
        thinking = _build_trace_thinking(sp, asm_info, vec, gt_trace)
        ans_text = f"```json\n{json_compact(gt_trace)}\n```"
        row_id = f"w28a-asm-trace-{split}-{idx:03d}-{sp.spec_id}-v{variant_idx}"
        return _make_row(
            row_id=row_id,
            family=f"w28a-asm-{sp.oss_repo.replace('/', '__')}",
            language="x86_64_asm",
            split=split,
            track="x86_64-o2-asm-trace",
            split_component=f"{sp.oss_repo}::{sp.spec_id}::trace::{variant_idx}",
            verifier_kind="x86_64_asm_trace",
            task_obj={
                "id": row_id,
                "abi": sp.abi,
                "optLevel": opt,
                "asmSyntax": syn,
                "inputVector": vec,
                "expectedTrace": gt_trace,
                "instructionCount": asm_info["instruction_count"],
                "hasRodata": asm_info["has_rodata"],
            },
            sys_prompt=SYSTEM_PROMPT_ASM_TRACE,
            user_prompt=user_prompt,
            thinking=thinking,
            assistant_text=ans_text,
            oss_repo=sp.oss_repo,
            source_file=sp.source_file,
            extra_meta={
                "orig_func": sp.orig_func,
                "spec_id": sp.spec_id,
                "opt_level": opt,
                "asm_syntax": syn,
                "instruction_count": asm_info["instruction_count"],
                "gdb_checkpoint": "loop_label" in gt_trace,
            },
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_build_one, jobs))
    return rows


def build_track2_rows(
    specs: list[cspecs.CFuncSpec],
    split: str,
    c_count: int,
    py_count: int,
) -> list[dict[str, Any]]:
    """Build Track 2 (`x86_64-o2-decompile-equiv`): 70 train (48 C + 22 Py) / 18 eval (12 C + 6 Py)."""
    jobs: list[tuple[int, cspecs.CFuncSpec, str, str, str]] = []
    # First pick py_count distinct specs that have gold_py
    py_specs = [sp for sp in specs if sp.gold_py]
    chosen_py = py_specs[:py_count]
    py_ids = {sp.spec_id for sp in chosen_py}
    # For C tasks, prioritize specs NOT already in chosen_py so we maximize distinct functions!
    c_candidates = [sp for sp in specs if sp.spec_id not in py_ids] + [sp for sp in specs if sp.spec_id in py_ids]
    chosen_c = c_candidates[:c_count]

    for idx, sp in enumerate(chosen_c):
        syn = "intel" if idx % 3 != 2 else "att"
        opt = "-O2" if idx % 5 != 4 else "-O1"
        jobs.append((len(jobs), sp, "c", opt, syn))
    for idx, sp in enumerate(chosen_py):
        # Use distinct syntax/opt if the same spec also appears in C
        syn = "att" if sp.spec_id in {x.spec_id for x in chosen_c} else ("intel" if idx % 2 == 0 else "att")
        opt = "-O2"
        jobs.append((len(jobs), sp, "python", opt, syn))

    assert len(jobs) == c_count + py_count

    def _build_one(item: tuple[int, cspecs.CFuncSpec, str, str, str]) -> dict[str, Any]:
        idx, sp, target_lang, opt, syn = item
        asm_info = cspecs.compile_spec_to_asm(sp, opt_level=opt, asm_syntax=syn)
        gt_outputs = cspecs.run_asm_on_vectors(sp.abi, asm_info["runnable_asm"], sp.decompile_vectors)
        abi_meta = cspecs.ABI_SIGNATURES[sp.abi]

        if target_lang == "c":
            sig_section = (
                f"- Target language: **C11** (`<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, `<string.h>`, `<limits.h>` are pre-included)\n"
                f"- Exact function signature: `{abi_meta['c_sig']}`\n"
                f"- Do NOT use inline assembly (`__asm__`/`asm`) or external calls."
            )
            gold_code = sp.gold_c.strip()
            fence = "c"
        else:
            sig_section = (
                f"- Target language: **Python 3** (pure Python, no `ctypes`/`cffi`/`subprocess`)\n"
                f"- Exact function signature: `{abi_meta['py_sig']}`\n"
                f"- Calling semantics: {abi_meta['py_doc']}"
            )
            assert sp.gold_py is not None
            gold_code = sp.gold_py.strip()
            fence = "python"

        user_prompt = (
            f"Decompile the following real `gcc {opt}` (`{syn}` syntax) x86-64 assembly function `fn_target` "
            f"into clean, standalone, bit-exact **{target_lang.upper()}** code.\n\n"
            f"### Target Specification\n{sig_section}\n\n"
            f"### x86-64 Assembly (`gcc {opt}`, {syn} syntax)\n```asm\n{asm_info['display_asm']}\n```\n\n"
            f"Output ONLY a ```{fence} ... ``` code block implementing `fn_target`."
        )
        thinking = _build_decompile_thinking(sp, asm_info, target_lang)
        ans_text = f"```{fence}\n{gold_code}\n```"
        row_id = f"w28a-decompile-{split}-{idx:03d}-{sp.spec_id}-{target_lang}"
        return _make_row(
            row_id=row_id,
            family=f"w28a-decompile-{sp.oss_repo.replace('/', '__')}",
            language=target_lang,
            split=split,
            track="x86_64-o2-decompile-equiv",
            split_component=f"{sp.oss_repo}::{sp.spec_id}::decompile::{target_lang}",
            verifier_kind="x86_64_decompile_equiv",
            task_obj={
                "id": row_id,
                "abi": sp.abi,
                "targetLang": target_lang,
                "optLevel": opt,
                "asmSyntax": syn,
                "testVectors": sp.decompile_vectors,
                "expectedOutputs": gt_outputs,
                "instructionCount": asm_info["instruction_count"],
            },
            sys_prompt=SYSTEM_PROMPT_DECOMPILE,
            user_prompt=user_prompt,
            thinking=thinking,
            assistant_text=ans_text,
            oss_repo=sp.oss_repo,
            source_file=sp.source_file,
            extra_meta={
                "orig_func": sp.orig_func,
                "spec_id": sp.spec_id,
                "target_lang": target_lang,
                "opt_level": opt,
                "asm_syntax": syn,
                "instruction_count": asm_info["instruction_count"],
                "num_test_vectors": len(sp.decompile_vectors),
            },
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_build_one, jobs))
    return rows


def build_track3_rows(specs: list[bspecs.BinTaskSpec], split: str) -> list[dict[str, Any]]:
    """Build Track 3 (`real-binary-format-dissect`): 80 train (40 dissect + 40 synth) / 18 eval (9 dissect + 9 synth)."""
    rows: list[dict[str, Any]] = []
    for sp in specs:
        if sp.subtype == "dissect":
            ans_text = f"```json\n{json_compact(sp.expected_json)}\n```"
            lang = "binary_hex"
            task_obj: dict[str, Any] = {
                "id": sp.task_id,
                "subtype": "dissect",
                "format": sp.fmt_name,
                "rawHex": sp.raw_hex,
                "expectedJson": sp.expected_json,
            }
        else:
            ans_text = f"```python\n{sp.gold_py.strip()}\n```"
            lang = "python"
            task_obj = {
                "id": sp.task_id,
                "subtype": "synth",
                "format": sp.fmt_name,
                "entry": sp.synth_entry,
                "synthTests": sp.synth_tests,
            }
        rows.append(_make_row(
            row_id=sp.task_id,
            family=f"w28a-bin-{sp.oss_repo.replace('/', '__')}-{sp.fmt_name}",
            language=lang,
            split=split,
            track="real-binary-format-dissect",
            split_component=f"{sp.oss_repo}::{sp.fmt_name}::{sp.subtype}::{sp.task_id}",
            verifier_kind="binary_format_dissect",
            task_obj=task_obj,
            sys_prompt=SYSTEM_PROMPT_BINARY,
            user_prompt=sp.prompt,
            thinking=sp.thinking,
            assistant_text=ans_text,
            oss_repo=sp.oss_repo,
            source_file=sp.source_file,
            extra_meta={
                "fmt_name": sp.fmt_name,
                "subtype": sp.subtype,
                "num_tests": len(sp.synth_tests) if sp.subtype == "synth" else 1,
            },
        ))
    return rows


# ---------------------------------------------------------------------------
# Gold Verification + Comprehensive Negative Check Audit
# ---------------------------------------------------------------------------

def _corrupt_json_value(obj: Any) -> Any:
    c = copy.deepcopy(obj)
    if isinstance(c, dict):
        for k, v in c.items():
            if isinstance(v, bool):
                c[k] = not v
                return c
            if isinstance(v, int):
                c[k] = v + 1
                return c
            if isinstance(v, str) and v.startswith("0x") and len(v) > 3:
                last = "0" if v[-1].lower() != "0" else "1"
                c[k] = v[:-1] + last
                return c
            if isinstance(v, (dict, list)) and v:
                c[k] = _corrupt_json_value(v)
                return c
        c["__off_by_one__"] = 1
        return c
    if isinstance(c, list) and c:
        c[0] = _corrupt_json_value(c[0])
        return c
    if isinstance(c, int):
        return c + 1
    if isinstance(c, bool):
        return not c
    return {"__corrupted__": True}


def _make_trivial_stub_c(abi: str) -> str:
    sig = cspecs.ABI_SIGNATURES[abi]["c_sig"]
    return f"{sig} {{ return 0; }}"


def _make_trivial_stub_py(abi: str) -> str:
    rk = cspecs.ABI_SIGNATURES[abi]["ret_kind"]
    sig = cspecs.ABI_SIGNATURES[abi]["py_sig"]
    if rk in ("u64_mut_buf", "u64_out_buf", "u64_mut_cstr"):
        return f"{sig}\n    return 0, b''"
    if rk in ("i32_out_u64", "i32_out_i64"):
        return f"{sig}\n    return -999, 0"
    return f"{sig}\n    return 0x1337"


def run_verification_and_negative_audit(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Run 100% gold verification + comprehensive negative checks on every row (parallelized)."""
    def _audit_row(r: dict[str, Any]) -> dict[str, Any]:
        tid = r["id"]
        track = r["track"]
        kind = r["verifier"]["kind"]
        gold = verify_wave28a_prediction(r)
        negs: list[tuple[str, bool, str]] = []

        if kind == "x86_64_asm_trace":
            exp = copy.deepcopy(r["task"]["expectedTrace"])
            # Neg A: wrong rax (+1)
            bad1 = copy.deepcopy(exp)
            bad1["rax"] = int(bad1["rax"]) + 1
            res1 = verify_wave28a_prediction(r, f"```json\n{json_compact(bad1)}\n```")
            negs.append(("neg_wrong_rax", not res1["passed"], res1.get("error", "")))

            # Neg B: wrong out_hex / loop_hits / rax_hex
            bad2 = copy.deepcopy(exp)
            if "out_hex" in bad2 and bad2["out_hex"]:
                h = bad2["out_hex"]
                bad2["out_hex"] = ("ff" if not h.startswith("ff") else "00") + h[2:]
            elif "loop_hits" in bad2:
                bad2["loop_hits"] = int(bad2["loop_hits"]) + 1
            else:
                bad2["rax_hex"] = "0xdeadbeefbad"
            res2 = verify_wave28a_prediction(r, f"```json\n{json_compact(bad2)}\n```")
            negs.append(("neg_wrong_state_or_chk", not res2["passed"], res2.get("error", "")))

        elif kind == "x86_64_decompile_equiv":
            abi = r["task"]["abi"]
            tlang = r["task"]["targetLang"]
            fence = "c" if tlang == "c" else "python"
            # Neg A: trivial stub
            stub = _make_trivial_stub_c(abi) if tlang == "c" else _make_trivial_stub_py(abi)
            res1 = verify_wave28a_prediction(r, f"```{fence}\n{stub}\n```")
            negs.append(("neg_trivial_stub", not res1["passed"], res1.get("error", "")))

            # Neg B: cheat injection (inline asm for C, ctypes for Python)
            gold_code = extract_code_block(extract_assistant_text(r))
            if tlang == "c":
                cheat = gold_code + '\nstatic void _cheat_probe(void) { __asm__ volatile("nop"); }\n'
            else:
                cheat = "import ctypes\n" + gold_code
            res2 = verify_wave28a_prediction(r, f"```{fence}\n{cheat}\n```")
            negs.append(("neg_cheat_blocked", not res2["passed"], res2.get("error", "")))

        elif kind == "binary_format_dissect":
            sub = r["task"]["subtype"]
            if sub == "dissect":
                bad = _corrupt_json_value(r["task"]["expectedJson"])
                res1 = verify_wave28a_prediction(r, f"```json\n{json_compact(bad)}\n```")
                negs.append(("neg_corrupted_field", not res1["passed"], res1.get("error", "")))
            else:
                # Neg A: empty/trivial functions
                entries = [x.strip() for x in str(r["task"]["entry"]).split(",") if x.strip()]
                stub = "\n".join(f"def {fn}(*a, **kw): return b''" for fn in entries)
                res1 = verify_wave28a_prediction(r, f"```python\n{stub}\n```")
                negs.append(("neg_trivial_synth", not res1["passed"], res1.get("error", "")))

                # Neg B: forbidden shortcut import
                gold_code = extract_code_block(extract_assistant_text(r))
                cheat = "import zipfile\n" + gold_code
                res2 = verify_wave28a_prediction(r, f"```python\n{cheat}\n```")
                negs.append(("neg_shortcut_import", not res2["passed"], res2.get("error", "")))

        return {"id": tid, "track": track, "gold": gold, "negs": negs}

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_audit_row, rows))

    gold_passed = 0
    neg_checked = 0
    neg_rejected = 0
    by_track: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    for item in results:
        tr = item["track"]
        bt = by_track.setdefault(tr, {"total": 0, "goldPassed": 0, "negChecked": 0, "negRejected": 0})
        bt["total"] += 1
        if item["gold"]["passed"]:
            gold_passed += 1
            bt["goldPassed"] += 1
        else:
            failures.append({"id": item["id"], "check": "gold", "detail": item["gold"]})
        for nname, rejected, msg in item["negs"]:
            neg_checked += 1
            bt["negChecked"] += 1
            if rejected:
                neg_rejected += 1
                bt["negRejected"] += 1
            else:
                failures.append({"id": item["id"], "check": nname, "detail": msg})

    return {
        "label": label,
        "total": len(rows),
        "goldPassed": gold_passed,
        "negChecked": neg_checked,
        "negRejected": neg_rejected,
        "byTrack": by_track,
        "allPassed": (gold_passed == len(rows) and neg_rejected == neg_checked),
        "failures": failures[:15],
    }


def run_overlap_and_leakage_audit(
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

    # Check that Track 1 & 2 prompts NEVER leak original C function names or OSS repo names
    prompt_leaks: list[str] = []
    for r in train_rows + eval_rows:
        if r["track"] in ("x86_64-o2-asm-trace", "x86_64-o2-decompile-equiv"):
            uprompt = str((r.get("messages") or [])[1].get("content") or "")
            orig_fn = str(r["metadata"].get("orig_func") or "")
            repo = str(r["metadata"].get("oss_repo") or "")
            if orig_fn and len(orig_fn) >= 6 and orig_fn in uprompt:
                prompt_leaks.append(f"{r['id']}: leaked orig_func `{orig_fn}`")
            if repo and repo.lower() in uprompt.lower():
                prompt_leaks.append(f"{r['id']}: leaked repo `{repo}`")

    total_leaks = (
        sum(len(v) for v in train_vs_eval.values())
        + len(train_vs_existing)
        + len(eval_vs_existing)
        + len(prompt_leaks)
    )
    return {
        "totalLeaks": total_leaks,
        "clean": total_leaks == 0,
        "trainUniqueOssRepos": len(tr["oss_repo"]),
        "evalUniqueOssRepos": len(ev["oss_repo"]),
        "trainOssRepos": sorted(tr["oss_repo"]),
        "evalOssRepos": sorted(ev["oss_repo"]),
        "existingEvalReposChecked": len(existing_eval_repos),
        "trainVsEvalOverlaps": train_vs_eval,
        "trainVsExistingEvalBenchmarks": train_vs_existing,
        "evalVsExistingEvalBenchmarks": eval_vs_existing,
        "asmPromptLeakage": prompt_leaks[:10],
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
    args = parser.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"
    existing_eval_repos = load_all_existing_eval_repos()

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        tr_c_specs = cspecs.get_train_c_specs()
        ev_c_specs = cspecs.get_eval_c_specs()

        print("[wave28a] Building Track 1: x86_64-o2-asm-trace (90 train / 24 eval)...", file=sys.stderr, flush=True)
        t1_train = build_track1_rows(tr_c_specs, "train", 90)
        t1_eval = build_track1_rows(ev_c_specs, "eval", 24)
        print(f"[wave28a] Track 1 done: train={len(t1_train)}, eval={len(t1_eval)}", file=sys.stderr, flush=True)

        print("[wave28a] Building Track 2: x86_64-o2-decompile-equiv (70 train / 18 eval)...", file=sys.stderr, flush=True)
        t2_train = build_track2_rows(tr_c_specs, "train", c_count=48, py_count=22)
        t2_eval = build_track2_rows(ev_c_specs, "eval", c_count=12, py_count=6)
        print(f"[wave28a] Track 2 done: train={len(t2_train)}, eval={len(t2_eval)}", file=sys.stderr, flush=True)

        print("[wave28a] Building Track 3: real-binary-format-dissect (80 train / 18 eval)...", file=sys.stderr, flush=True)
        t3_train = build_track3_rows(bspecs.build_track3_train_specs(), "train")
        t3_eval = build_track3_rows(bspecs.build_track3_eval_specs(), "eval")
        print(f"[wave28a] Track 3 done: train={len(t3_train)}, eval={len(t3_eval)}", file=sys.stderr, flush=True)

        train_rows = t1_train + t2_train + t3_train
        eval_rows = t1_eval + t2_eval + t3_eval
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)

    print(f"[wave28a] Running gold + negative verification (train={len(train_rows)}, eval={len(eval_rows)})...", file=sys.stderr, flush=True)
    train_ver = run_verification_and_negative_audit(train_rows, "train")
    eval_ver = run_verification_and_negative_audit(eval_rows, "eval")
    overlap_audit = run_overlap_and_leakage_audit(train_rows, eval_rows, existing_eval_repos)

    def _has_structured_thinking(r: dict[str, Any]) -> bool:
        c = (r.get("messages") or [])[-1].get("content")
        return (
            isinstance(c, list)
            and any(isinstance(p, dict) and p.get("type") == "thinking" and str(p.get("thinking") or "").strip() for p in c)
            and any(isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip() for p in c)
        )

    thinking_ok = all(_has_structured_thinking(r) for r in train_rows + eval_rows)

    print("[wave28a] Running TmlV0Renderer 65K tokenization dry-run (zero API calls)...", file=sys.stderr, flush=True)
    tml_dry_run = w22c.run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    asm_insts_tr = [r["metadata"]["instruction_count"] for r in train_rows if "instruction_count" in r["metadata"]]
    asm_insts_ev = [r["metadata"]["instruction_count"] for r in eval_rows if "instruction_count" in r["metadata"]]
    gdb_chk_tr = sum(1 for r in train_rows if r["track"] == "x86_64-o2-asm-trace" and r["metadata"].get("gdb_checkpoint"))
    gdb_chk_ev = sum(1 for r in eval_rows if r["track"] == "x86_64-o2-asm-trace" and r["metadata"].get("gdb_checkpoint"))

    audit = {
        "schema": "wave28a-asm-binary-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": bool(
            train_ver["allPassed"]
            and eval_ver["allPassed"]
            and overlap_audit["clean"]
            and thinking_ok
            and tml_dry_run.get("passed", False)
        ),
        "counts": {
            "trainTotal": len(train_rows),
            "trainByTrack": dict(sorted(Counter(r["track"] for r in train_rows).items())),
            "trainByLanguage": dict(sorted(Counter(r["language"] for r in train_rows).items())),
            "trainByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in train_rows).items())),
            "evalTotal": len(eval_rows),
            "evalByTrack": dict(sorted(Counter(r["track"] for r in eval_rows).items())),
            "evalByLanguage": dict(sorted(Counter(r["language"] for r in eval_rows).items())),
            "evalByVerifierKind": dict(sorted(Counter(r["verifier"]["kind"] for r in eval_rows).items())),
        },
        "asmMetrics": {
            "trainInstructionCount": {
                "min": min(asm_insts_tr),
                "median": statistics.median(asm_insts_tr),
                "max": max(asm_insts_tr),
            },
            "evalInstructionCount": {
                "min": min(asm_insts_ev),
                "median": statistics.median(asm_insts_ev),
                "max": max(asm_insts_ev),
            },
            "gdbLoopCheckpoints": {"train": gdb_chk_tr, "eval": gdb_chk_ev},
        },
        "binaryDissectMetrics": {
            "trainBySubtype": dict(sorted(Counter(r["metadata"]["subtype"] for r in train_rows if r["track"] == "real-binary-format-dissect").items())),
            "evalBySubtype": dict(sorted(Counter(r["metadata"]["subtype"] for r in eval_rows if r["track"] == "real-binary-format-dissect").items())),
            "trainByFormat": dict(sorted(Counter(r["metadata"]["fmt_name"] for r in train_rows if r["track"] == "real-binary-format-dissect").items())),
            "evalByFormat": dict(sorted(Counter(r["metadata"]["fmt_name"] for r in eval_rows if r["track"] == "real-binary-format-dissect").items())),
        },
        "structuredThinkingAllRows": thinking_ok,
        "verificationAndNegativeChecks": {
            "train": train_ver,
            "eval": eval_ver,
        },
        "repoOverlapAudit": overlap_audit,
        "tmlV0DryRun": tml_dry_run,
    }
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
