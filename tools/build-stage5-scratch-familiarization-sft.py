#!/usr/bin/env python3
"""Build Stage 5 Hybrid External Scratch Memory Familiarization SFT (`runs/curriculum-v17/stage5_scratch_familiarization_sft.jsonl`).

Builds a clean, strictly train-split-ONLY, zero-leakage, LIVE-VERIFIED familiarization dataset
(36–48 rows; target 44 rows = 22 Part A + 22 Part B) teaching Option 4 Hybrid External Scratch
Memory across both interactive repository transforms and Bridge execution:

  1. Part A (`scratch://` in `TransformRepoEnv`, target 22 rows):
     - Drawn from larger multi-file / complex train-split tasks across all 5 Stage 5 pools:
       `stage5_pseudo_vloop`, `stage5_specialize_vloop`,
       `runs/stage5-futamura-f23-interactive/train.jsonl`,
       `stage5_transpile_vloop`, and `stage5_interpreter_vloop`.
     - EVERY SINGLE trajectory is stepped live through `TransformRepoEnv` with `passed == True`,
       `scratch_writes >= 1`, `scratch_reads >= 1`, and `dst://` clean of `scratch/`.
     - Demonstrates clean selective offloading:
         `repo.read` (`src://`) -> `repo.edit` (`scratch://*.json` via `json_content`)
         -> `repo.search` / `repo.list` / `repo.read` slice from `scratch://`
         (plus live `context.handover` episodes showing `scratch_files` persistence!)
         -> `repo.edit` (`dst://`, with `copy_from` first & `json_content` for JSON/IR)
         -> `repo.run_test` -> concise final text submit.

  2. Part B (`scratch.mem` in Bridge / Execution, target 22 rows):
     - Drawn from strictly train-split real-OSS Bridge tasks in:
       `runs/wave54-hard-c-bash-wasm-compressed/train_bridge.jsonl`
         (`wasm_hard_bridge` x 8, `c_hard_bridge` x 4, `bash_hard_bridge` x 4)
       and `runs/curriculum-v17/tier3_long_horizon_handover.jsonl`
         (6 diverse multi-language handover episodes across C, Rust, Zig, TS, JS, Python).
     - EVERY `scratch.mem` call is executed live through a real `ScratchMemoryStore()` instance
       (`ok == True`), demonstrating:
         - WASM linear memory (`bytes_set` / `bytes_get` at real verified `memoryDiffs` offsets)
           + compact struct state (`set` / `patch` / `get(path)` / `keys`)
         - Large C / Bash state & buffer tables (`set` / `patch` / `append` / `search` / `get(path, start, end)`)
         - Long-horizon `context.handover` persistence (`[Scratch Memory Manifest]` + post-handover
           `keys` / `get` / `search` on the SAME live `ScratchMemoryStore()`).
     - Keeps `<thinking>` concise (pointers & invariants only) while preserving 100% of verified
       Bridge external calls and exact final outcomes.

  3. Strict Verification:
     - Applies `_ensure_scratch_mem_prompt_injection` (Part B) and
       `enhance_messages_prompts(..., allow_scratch_memory=True)` (ALL rows).
     - Verifies 100% render cleanly under `build_multimodal_sft_datums` (`max_ctx=65536`,
       `bad=0`, `loops=0`, all datums have positive loss weights).
     - Verifies 0 overlap against all eval/dev/heldout IDs, families, and hashes
       (`eval-stage5-operators.py`, `wave54/eval.jsonl`, `real-polyglot-bench-v2`,
       `futamura-f23/dev.jsonl`, `wave49a_51e_bridge_eval.jsonl`, and all specialist dev/eval pools).
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import copy
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop, detect_token_repetition_loop  # noqa: E402
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums  # noqa: E402
from tinker_js.prompt_standards import enhance_messages_prompts  # noqa: E402
from tinker_js.runner import _ensure_scratch_mem_prompt_injection  # noqa: E402
from tinker_js.scratch_memory import SCRATCH_MEM_TOOL_NAME, ScratchMemoryStore  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402

CONSOLIDATE_DIR = REPO_ROOT / "runs/curriculum-v17/stage5_consolidate"
F23_TRAIN_PATH = REPO_ROOT / "runs/stage5-futamura-f23-interactive/train.jsonl"
F23_TEACHER_PATH = REPO_ROOT / "runs/stage5-futamura-f23-interactive/teacher.jsonl"
F23_DEV_PATH = REPO_ROOT / "runs/stage5-futamura-f23-interactive/dev.jsonl"
WAVE54_TRAIN_PATH = REPO_ROOT / "runs/wave54-hard-c-bash-wasm-compressed/train_bridge.jsonl"
WAVE54_EVAL_PATH = REPO_ROOT / "runs/wave54-hard-c-bash-wasm-compressed/eval.jsonl"
TIER3_HANDOVER_PATH = REPO_ROOT / "runs/curriculum-v17/tier3_long_horizon_handover.jsonl"
POLYGLOT_BENCH_DIR = REPO_ROOT / "runs/real-polyglot-bench-v2"
WAVE49_EVAL_PATH = REPO_ROOT / "runs/curriculum-v17/wave49a_51e_bridge_eval.jsonl"
OUT_SFT_PATH = REPO_ROOT / "runs/curriculum-v17/stage5_scratch_familiarization_sft.jsonl"

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
MAX_ASST_CHARS = 34000
MAX_EDIT_BATCH_CHARS = 22000
MAX_SINGLE_FILE_CHARS = 27000
MAX_TOTAL_CONV_CHARS = 165000

COMMON_ID_SUFFIXES = (
    "/sft",
    "/reference",
    "/native-reference",
    "/native-precompile",
    "/reference-repair",
    "/interactive",
    "/interactive-reference",
    "/one_shot",
    "/incremental",
    "/public-fixtures",
    "-ref",
    "-verified",
)


def _load_tool_module(alias: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage Blocklist & Loop Checks
# ---------------------------------------------------------------------------


def _normalize_id_variants(raw_id: str) -> set[str]:
    out = {raw_id}
    cur = raw_id
    changed = True
    while changed:
        changed = False
        for suf in COMMON_ID_SUFFIXES:
            if cur.endswith(suf) and len(cur) > len(suf):
                cur = cur[: -len(suf)]
                out.add(cur)
                changed = True
    m = re.sub(r"/(bounded-native-window|reference-window|interactive-reference)(-\d+|/\d+)?$", "", raw_id)
    if m != raw_id:
        out.add(m)
    return out


def build_strict_eval_blocklist(s5a_mod: Any, s5t_mod: Any) -> dict[str, set[str]]:
    """Aggregate ALL eval/dev/heldout IDs, hashes, and families across Stage 5, Wave 54, Polyglot-v2, and F2/F3."""
    eval64_ids, s5a_block = s5a_mod.build_eval_blocklist()
    _, s5t_block = s5t_mod.build_eval_blocklist()

    block_ids: set[str] = set(eval64_ids) | set(s5a_block) | set(s5t_block)
    block_hashes: set[str] = set()
    block_families: set[str] = set()

    extra_eval_files: list[Path] = [
        WAVE54_EVAL_PATH,
        F23_DEV_PATH,
        WAVE49_EVAL_PATH,
    ]
    if POLYGLOT_BENCH_DIR.is_dir():
        extra_eval_files.extend(sorted(POLYGLOT_BENCH_DIR.glob("*.jsonl")))

    for ef in extra_eval_files:
        if not ef.is_file():
            continue
        for line in ef.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("id", "task_id", "parent_task_id"):
                if r.get(k):
                    s = str(r[k])
                    block_ids.add(s)
                    block_ids |= _normalize_id_variants(s)
            for k in ("sourceHash", "taskHash"):
                if r.get(k):
                    block_hashes.add(str(r[k]))
            if ef in (WAVE54_EVAL_PATH, WAVE49_EVAL_PATH) or ef.parent == POLYGLOT_BENCH_DIR:
                if r.get("family"):
                    block_families.add(str(r["family"]))

    # Also expand every block_id with normalized variants
    expanded: set[str] = set(block_ids)
    for bid in list(block_ids):
        expanded |= _normalize_id_variants(bid)

    return {
        "eval64_ids": set(eval64_ids),
        "ids": expanded,
        "hashes": block_hashes,
        "families": block_families,
    }


def is_blocked_row(row: dict[str, Any], block: dict[str, set[str]], *, require_explicit_train: bool = False) -> bool:
    split = str(row.get("split") or "").strip().lower()
    if require_explicit_train:
        if split not in ("train", "training"):
            return True
    elif split and split not in ("train", "training"):
        return True

    for k in ("id", "task_id", "parent_task_id"):
        v = row.get(k)
        if v:
            s = str(v)
            if s in block["ids"] or any(var in block["ids"] for var in _normalize_id_variants(s)):
                return True
    for k in ("sourceHash", "taskHash"):
        v = row.get(k)
        if v and str(v) in block["hashes"]:
            return True
    fam = row.get("family")
    if fam and str(fam) in block["families"]:
        return True
    return False


def _assistant_texts(msg: dict[str, Any]) -> tuple[str, str]:
    c = msg.get("content")
    if isinstance(c, str):
        return "", c
    if isinstance(c, list):
        th: list[str] = []
        tx: list[str] = []
        for part in c:
            if isinstance(part, dict):
                if part.get("type") == "thinking" and part.get("thinking"):
                    th.append(str(part["thinking"]))
                elif part.get("type") == "text" and part.get("text"):
                    tx.append(str(part["text"]))
        return "\n".join(th), "\n".join(tx)
    return "", str(c or "")


def messages_have_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        th, tx = _assistant_texts(m)
        if th and bool(detect_repetition_loop(th).get("is_loop")):
            return True
        if tx and bool(detect_repetition_loop(tx).get("is_loop")):
            return True
    return False


def clean_messages(
    messages: list[dict[str, Any]],
    *,
    is_bridge: bool = False,
) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool", "tool_declare"):
            continue
        nm: dict[str, Any] = {"role": role, "content": m.get("content", "")}
        if m.get("name"):
            nm["name"] = m["name"]
        if m.get("tool_calls"):
            nm["tool_calls"] = copy.deepcopy(m["tool_calls"])
        if m.get("tool_call_id") is not None:
            nm["tool_call_id"] = m["tool_call_id"]
        if "trainable" in m:
            nm["trainable"] = m["trainable"]
        cleaned.append(nm)
    if is_bridge:
        cleaned = _ensure_scratch_mem_prompt_injection(cleaned)
    return enhance_messages_prompts(cleaned, allow_scratch_memory=True)


# ---------------------------------------------------------------------------
# 2. Part A: `scratch://` in LIVE `TransformRepoEnv` (Target: 22 rows)
# ---------------------------------------------------------------------------


def _format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return (
        "<tool_call>\n"
        + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, separators=(",", ":"))
        + "\n</tool_call>"
    )


def _extract_teacher_files_from_messages(msgs: list[dict[str, Any]]) -> dict[str, bytes]:
    """Extract dst:// file writes from a Futamura F2/F3 teacher trajectory."""
    files: dict[str, bytes] = {}
    tc_re = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        _, vis = _assistant_texts(m)
        for match in tc_re.finditer(vis):
            try:
                call = json.loads(match.group(1))
            except Exception:
                continue
            if call.get("name") != "repo.edit":
                continue
            args = call.get("arguments") or {}
            edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
            for ed in edits:
                if not isinstance(ed, dict):
                    continue
                raw_file = str(ed.get("file") or ed.get("path") or "")
                if not raw_file.startswith("dst://"):
                    continue
                rel = raw_file.removeprefix("dst://")
                if "json_content" in ed:
                    files[rel] = (json.dumps(ed["json_content"], ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                elif "content" in ed and isinstance(ed["content"], str):
                    files[rel] = ed["content"].encode("utf-8")
                elif "content_base64" in ed and isinstance(ed["content_base64"], str):
                    files[rel] = base64.b64decode(ed["content_base64"])
    return files


def _load_f23_teacher_map() -> dict[str, dict[str, bytes]]:
    out: dict[str, dict[str, bytes]] = {}
    if not F23_TEACHER_PATH.is_file():
        return out
    for line in F23_TEACHER_PATH.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        tid = str(r.get("task_id") or r.get("id") or "")
        files = _extract_teacher_files_from_messages(r.get("messages") or [])
        if tid and files:
            for var in _normalize_id_variants(tid):
                out[var] = files
    return out


def _extract_source_symbols(ws_src: Path, max_files: int = 12) -> list[dict[str, Any]]:
    """Inspect real workspace src:// files to build an authentic scratch symbol/interface summary."""
    entries: list[dict[str, Any]] = []
    all_files = sorted(
        p.relative_to(ws_src).as_posix()
        for p in ws_src.rglob("*")
        if p.is_file() and not p.is_symlink()
    )
    code_files = [
        f for f in all_files
        if not any(tok in f.upper() for tok in ("LICENSE", "NOTICE", "COPYING", "CHANGELOG"))
        and not f.endswith((".png", ".jpg", ".ttf", ".otf", ".woff", ".woff2", ".bin", ".gz", ".tar", ".lock"))
    ]
    chosen = (code_files or all_files)[:max_files]
    sig_re = re.compile(
        r"^(?:export\s+|module\.exports|def\s+|class\s+|func\s+|function\s+|"
        r"const\s+\w+\s*=|static\s+|int\s+|void\s+|struct\s+|package\s+|module\s+|sub\s+)"
    )
    for rel in chosen:
        fp = ws_src / rel
        sz = fp.stat().st_size
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        defs: list[str] = []
        if rel.endswith(".ir.json"):
            try:
                ir = json.loads(text)
                if isinstance(ir, dict):
                    defs.append(f"format={ir.get('format')}")
                    body = ir.get("body")
                    if isinstance(body, list):
                        defs.append(f"stmts={len(body)}")
                        for st in body[:12]:
                            if isinstance(st, dict) and st.get("name"):
                                defs.append(f"{st.get('op')}:{st.get('name')}")
            except Exception:
                pass
        else:
            for ln in lines[:240]:
                s = ln.strip()
                if sig_re.match(s):
                    defs.append(s[:88])
                    if len(defs) >= 6:
                        break
        entries.append({
            "path": f"src://{rel}",
            "lines": len(lines),
            "bytes": sz,
            "symbols": defs,
        })
    return entries


def _build_scratch_plan_artifact(
    pool_name: str,
    task_row: dict[str, Any],
    ws_src: Path,
    copy_ops: list[dict[str, Any]],
    code_ops: list[dict[str, Any]],
) -> tuple[str, dict[str, Any], str]:
    """Return (scratch_path, json_payload, search_token) tailored to the operator & real workspace."""
    ver = task_row.get("verifier") or {}
    tc = ver.get("target_contract") or {}
    lang = str(tc.get("language") or task_row.get("language") or "target")
    entry = str(tc.get("entry") or "main")
    src_inventory = _extract_source_symbols(ws_src, max_files=10)
    dst_targets = [str(o.get("file") or "") for o in code_ops]
    copy_pairs = [{"dst": o["file"], "src": o["copy_from"]} for o in copy_ops]

    if pool_name == "pseudo":
        scratch_path = "scratch://ir_plan.json"
        payload = {
            "kind": "lm_pseudo_ir_plan",
            "task": str(task_row.get("id") or ""),
            "target_format": lang,
            "entry": f"dst://{entry}",
            "source_modules": src_inventory,
            "required_copies": copy_pairs,
            "ir_outputs": dst_targets,
            "invariants": [
                "preserve exact export ABI and positional lm.pseudo/1 node structure",
                "use json_content for all .ir.json writes",
                "keep scratch:// untracked outside dst://",
            ],
        }
        search_tok = "ir_outputs"
    elif pool_name == "specialize":
        scratch_path = "scratch://bta.json"
        payload = {
            "kind": "binding_time_analysis",
            "task": str(task_row.get("id") or ""),
            "operator": "specialize_f1",
            "target_language": lang,
            "residual_entry": f"dst://{entry}",
            "binding_divisions": {
                "static": ["fixed template/catalog/source rules in src://", "constant dispatch tables"],
                "dynamic": ["runtime CLI arguments and public/private evaluation inputs"],
            },
            "source_inventory": src_inventory,
            "residual_files": dst_targets,
        }
        search_tok = "binding_divisions"
    elif pool_name == "futamura_f23":
        scratch_path = "scratch://bta_cogen.json"
        payload = {
            "kind": "futamura_projection_bta",
            "task": str(task_row.get("id") or ""),
            "projection": str(task_row.get("projection") or "f2_f3"),
            "stage": str(task_row.get("stage") or ""),
            "engine_family": str(task_row.get("engine_family") or ""),
            "target_language": lang,
            "driver_entry": f"dst://{entry}",
            "source_inventory": src_inventory,
            "generated_artifacts": dst_targets,
            "invariants": [
                "separate static interpreter/mix bindings from dynamic program inputs",
                "emit exact verified residual/compiler/window artifact into dst://",
            ],
        }
        search_tok = "generated_artifacts"
    elif pool_name == "interpreter":
        scratch_path = "scratch://semantics_table.json"
        payload = {
            "kind": "guest_interpreter_semantics",
            "task": str(task_row.get("id") or ""),
            "guest_language": str(task_row.get("guest_language") or task_row.get("id") or ""),
            "host_language": lang,
            "host_entry": f"dst://{entry}",
            "source_inventory": src_inventory,
            "required_copies": copy_pairs,
            "host_modules": dst_targets,
        }
        search_tok = "host_modules"
    else:  # transpile
        scratch_path = "scratch://symbol_table.json"
        payload = {
            "kind": "transpile_symbol_table",
            "task": str(task_row.get("id") or ""),
            "oss_repo": str(task_row.get("oss_repo") or ""),
            "target_language": lang,
            "entry": f"dst://{entry}",
            "required_copies": copy_pairs,
            "source_modules": src_inventory,
            "target_modules": dst_targets,
            "invariants": [
                "stage required_source_copies via copy_from before code modules",
                "preserve exact CLI exit code, stdout/stderr, and edge-case semantics",
            ],
        }
        search_tok = "target_modules"

    return scratch_path, payload, search_tok


def _select_src_reads(ws_src: Path, ws_dst: Path, target_edit_files: list[str]) -> list[dict[str, Any]]:
    src_files = sorted(
        p.relative_to(ws_src).as_posix()
        for p in ws_src.rglob("*")
        if p.is_file() and not p.is_symlink()
    )
    code_first = [
        f for f in src_files
        if not any(tok in f.upper() for tok in ("LICENSE", "NOTICE", "COPYING", "CHANGELOG", "README"))
        and not f.endswith((".png", ".jpg", ".ttf", ".otf", ".woff", ".woff2", ".bin", ".gz", ".tar", ".lock"))
    ]
    code_first.sort(key=lambda f: (0 if any(k in f.lower() for k in ("main", "cli", "index", "mix", "driver")) else 1, f.count("/"), f))
    chosen = (code_first or src_files)[:4]

    reqs: list[dict[str, Any]] = []
    for rel in chosen:
        fp = ws_src / rel
        sz = fp.stat().st_size
        if rel.endswith(".ir.json") and sz > 3600:
            reqs.append({"path": f"src://{rel}", "mode": "ir", "node": [], "view": "outline", "maxBytes": 2400})
        else:
            try:
                n_lines = max(1, len(fp.read_text(encoding="utf-8", errors="replace").splitlines()))
            except OSError:
                n_lines = 80
            reqs.append({
                "path": f"src://{rel}",
                "mode": "range",
                "start_line": 1,
                "end_line": min(n_lines, 85),
                "maxBytes": 2600,
            })

    for rel in (target_edit_files or [])[:1]:
        dfp = ws_dst / rel
        if dfp.is_file() and dfp.stat().st_size > 0 and len(reqs) < 5:
            reqs.append({
                "path": f"dst://{rel}",
                "mode": "range",
                "start_line": 1,
                "end_line": 60,
                "maxBytes": 2000,
            })
    return reqs


def _partition_edit_ops(
    ws_src: Path,
    ws_dst: Path,
    ref_files: dict[str, bytes],
    required_source_copies: dict[str, str],
    target_edit_files: list[str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    allowed = set(target_edit_files) if target_edit_files else None

    src_by_path: dict[str, bytes] = {}
    src_by_bytes: dict[bytes, str] = {}
    for p in sorted(ws_src.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(ws_src).as_posix()
            raw = p.read_bytes()
            src_by_path[rel] = raw
            src_by_bytes.setdefault(raw, rel)

    copy_ops: list[dict[str, Any]] = []
    code_ops: list[dict[str, Any]] = []
    handled: set[str] = set()

    for dst_rel, src_rel in sorted(required_source_copies.items()):
        if allowed is not None and dst_rel not in allowed:
            continue
        src_fp = ws_src / src_rel
        dst_fp = ws_dst / dst_rel
        if src_fp.is_file() and dst_fp.is_file() and dst_fp.read_bytes() == src_fp.read_bytes():
            handled.add(dst_rel)
            continue
        copy_ops.append({"file": f"dst://{dst_rel}", "copy_from": f"src://{src_rel}"})
        handled.add(dst_rel)

    def _sort_key(rel: str) -> tuple[int, str]:
        low = rel.lower()
        if low.endswith(("go.mod", "package.json", "cargo.toml", "pyproject.toml")):
            return (0, rel)
        if any(tok in rel.upper() for tok in ("LICENSE", "NOTICE", "COPYING")):
            return (1, rel)
        if "main" in low or "cli" in low:
            return (3, rel)
        return (2, rel)

    for rel in sorted(ref_files.keys(), key=_sort_key):
        if rel in handled:
            continue
        if allowed is not None and rel not in allowed:
            continue
        raw = ref_files[rel]
        starter_fp = ws_dst / rel
        if starter_fp.is_file() and starter_fp.read_bytes() == raw:
            continue

        if rel in src_by_path and src_by_path[rel] == raw:
            if any(tok in rel.upper() for tok in ("LICENSE", "NOTICE", "COPYING")):
                copy_ops.append({"file": f"dst://{rel}", "copy_from": f"src://{rel}"})
            else:
                code_ops.append({"file": f"dst://{rel}", "copy_from": f"src://{rel}"})
            handled.add(rel)
            continue
        if any(tok in rel.upper() for tok in ("LICENSE", "NOTICE", "COPYING")) and raw in src_by_bytes:
            copy_ops.append({"file": f"dst://{rel}", "copy_from": f"src://{src_by_bytes[raw]}"})
            handled.add(rel)
            continue

        if rel.endswith(".json"):
            try:
                parsed = json.loads(raw.decode("utf-8"))
                op = {"file": f"dst://{rel}", "json_content": parsed}
                if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                    return None
                code_ops.append(op)
                handled.add(rel)
                continue
            except Exception:
                pass

        try:
            text = raw.decode("utf-8")
            op = {"file": f"dst://{rel}", "content": text}
            if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                return None
            code_ops.append(op)
        except UnicodeDecodeError:
            b64 = base64.b64encode(raw).decode("ascii")
            op = {"file": f"dst://{rel}", "content_base64": b64}
            if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                return None
            code_ops.append(op)
        handled.add(rel)

    if not copy_ops and not code_ops:
        return None
    return copy_ops, code_ops


def _chunk_edit_ops(ops: list[dict[str, Any]], max_batch_chars: int = MAX_EDIT_BATCH_CHARS) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for op in ops:
        op_len = len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) + 4
        if cur and (cur_len + op_len > max_batch_chars or len(cur) >= 8):
            batches.append(cur)
            cur = [op]
            cur_len = op_len
        else:
            cur.append(op)
            cur_len += op_len
    if cur:
        batches.append(cur)
    return batches


def synthesize_part_a_task(
    pool_name: str,
    task_row: dict[str, Any],
    ref_files: dict[str, bytes],
    *,
    with_handover: bool = False,
    use_search_then_read: bool = True,
) -> list[dict[str, Any]]:
    """Step a train task LIVE through TransformRepoEnv demonstrating scratch:// offload/scan/slice (+ optional handover).

    Returns 1 row (standard) or 2 rows (pre-handover + post-handover segments) when passed==True,
    or [] on any failure.
    """
    tid = str(task_row.get("id") or task_row.get("task_id") or "")
    ver = task_row.get("verifier") or {}
    if ver.get("kind") != "repo_transform_cli":
        return []
    tc = ver.get("target_contract") or {}
    lang = str(tc.get("language") or task_row.get("language") or "target")
    entry = str(tc.get("entry") or "main")
    req_copies = ver.get("required_source_copies") or {}
    target_edit_files = ver.get("target_edit_files")

    try:
        with tempfile.TemporaryDirectory(prefix="s5scr_") as td:
            env_obj = create_interactive_env(
                task_row,
                artifact_dir=Path(td),
                max_turns=24,
                obs_role="tool",
            )
            with env_obj as env:
                env.reset()
                ws = env._require_ws()
                ws_src = ws / "src"
                ws_dst = ws / "dst"

                part = _partition_edit_ops(ws_src, ws_dst, ref_files, req_copies, target_edit_files)
                if part is None:
                    return []
                copy_ops, code_ops = part
                code_batches = _chunk_edit_ops(code_ops) if code_ops else []
                if len(code_batches) > 7:
                    return []

                # Build real workspace-derived scratch artifact
                scratch_path, scratch_payload, search_tok = _build_scratch_plan_artifact(
                    pool_name, task_row, ws_src, copy_ops, code_ops
                )

                # TURN 1: Inspect src:// with bounded batched repo.read
                read_reqs = _select_src_reads(ws_src, ws_dst, target_edit_files or [])
                if not read_reqs:
                    return []
                read_paths = [r["path"] for r in read_reqs]
                think_t1 = (
                    f"Inspect key `src://` slices first ({', '.join(read_paths[:4])}). "
                    f"Because this {pool_name} task spans multiple modules/tables, I will offload the extracted "
                    f"interface/plan table into `{scratch_path}` instead of holding large structures in thinking."
                )
                read_call = (
                    _format_tool_call("repo.read", {"requests": read_reqs})
                    if len(read_reqs) > 1
                    else _format_tool_call("repo.read", read_reqs[0])
                )
                s1 = env.step(read_call, thinking=think_t1)
                if not (s1.is_tool_call and s1.tool_result and s1.tool_result.get("ok")):
                    return []

                # TURN 2: Offload structured plan/BTA/symbol table into scratch:// via json_content
                think_t2 = (
                    f"Offload the extracted module inventory, target contract, and write plan to private "
                    f"`{scratch_path}` via `json_content` (untracked; excluded from `dst://` grading). "
                    f"Keep only the pointer `{scratch_path}` and key invariants in thinking."
                )
                s2 = env.step(
                    _format_tool_call("repo.edit", {"edits": [{"file": scratch_path, "json_content": scratch_payload}]}),
                    thinking=think_t2,
                )
                if not (s2.is_tool_call and s2.tool_result and s2.tool_result.get("ok")):
                    return []
                if int(getattr(env, "_scratch_writes", 0)) < 1:
                    return []

                # Optional Handover branch: flush pointer-only state via context.handover -> resume from scratch_files!
                if with_handover:
                    ho_state = (
                        f"Analyzed `src://` for `{tid}` and flushed the structured {pool_name} table to "
                        f"`{scratch_path}` (entry=`dst://{entry}`, lang={lang}, copy_from={len(copy_ops)}, "
                        f"code_batches={len(code_batches)}). Next: read `{scratch_path}` slice from persisted "
                        f"`scratch_files`, stage `dst://` edits, and run `repo.run_test`."
                    )
                    think_ho = (
                        f"All analysis tables are persisted in `{scratch_path}`. Call `context.handover` with "
                        f"only the scratch pointer and next action so we resume cleanly with a fresh context window."
                    )
                    sho = env.step(
                        _format_tool_call("context.handover", {"state": ho_state}),
                        thinking=think_ho,
                    )
                    if not (sho.is_tool_call and sho.tool_result and sho.tool_result.get("ok")):
                        return []
                    sfiles = sho.tool_result.get("scratch_files") or []
                    if not any(f.get("path") == scratch_path for f in sfiles):
                        return []

                # TURN 3 (or post-handover Turn 1): Selective scan + bounded slice read from scratch://
                if use_search_then_read and not with_handover:
                    think_scan = (
                        f"Scan `scratch/**` for `{search_tok}` to locate the exact target slice before editing `dst://`."
                    )
                    ss = env.step(
                        _format_tool_call("repo.search", {"pattern": search_tok, "glob": "scratch/**"}),
                        thinking=think_scan,
                    )
                    if not (ss.is_tool_call and ss.tool_result and ss.tool_result.get("ok") and ss.tool_result.get("match_count", 0) >= 1):
                        return []

                think_sread = (
                    f"Resume from persisted `{scratch_path}` (listed in `scratch_files`): read a bounded slice "
                    f"to pull the exact target layout and invariants without re-scanning `src://`."
                    if with_handover
                    else f"Read a bounded line slice of `{scratch_path}` to pull exact target file paths and invariants."
                )
                sr = env.step(
                    _format_tool_call("repo.read", {"path": scratch_path, "mode": "range", "start_line": 1, "end_line": 45, "maxBytes": 2400}),
                    thinking=think_sread,
                )
                if not (sr.is_tool_call and sr.tool_result and sr.tool_result.get("ok")):
                    return []
                if int(getattr(env, "_scratch_reads", 0)) < 1:
                    return []

                # Stage required_source_copies via copy_from first if present
                if copy_ops:
                    copy_dsts = ", ".join(o["file"] for o in copy_ops[:4])
                    think_cp = f"Stage required upstream notice/asset copies into `dst://` via `copy_from` ({copy_dsts})."
                    scp = env.step(_format_tool_call("repo.edit", {"edits": copy_ops}), thinking=think_cp)
                    if not (scp.is_tool_call and scp.tool_result and scp.tool_result.get("ok")):
                        return []

                # Modular bounded dst:// edits (preferring json_content for JSON/IR files)
                for b_idx, batch in enumerate(code_batches, start=1):
                    fnames = [str(o.get("file") or "") for o in batch]
                    shown = ", ".join(fnames[:4]) + ("..." if len(fnames) > 4 else "")
                    extra = " using `json_content`" if any("json_content" in o for o in batch) else ""
                    think_ed = (
                        f"Following the plan in `{scratch_path}`, write modular {lang} batch {b_idx}/{len(code_batches)} "
                        f"directly into `dst://` ({shown}){extra}."
                    )
                    sed = env.step(_format_tool_call("repo.edit", {"edits": batch}), thinking=think_ed)
                    if not (sed.is_tool_call and sed.tool_result and sed.tool_result.get("ok")):
                        return []

                # Verify with repo.run_test
                st = env.step(
                    _format_tool_call("repo.run_test", {}),
                    thinking=f"Run `repo.run_test` to verify `dst://{entry}` against all public cases (`scratch://` stays untracked).",
                )
                if not (st.tool_result and st.tool_result.get("passed")):
                    return []

                # Final concise text submission (NO <tool_call>)
                sf = env.step(
                    f"Public verification passed for all cases. Submitting the verified {lang} target workspace (`dst://{entry}`).",
                    thinking="All public tests passed. Submit concisely with no further tool calls.",
                )
                if not (sf.done and sf.passed):
                    return []

                # Double-check scratch isolation & telemetry!
                if (ws_dst / "scratch").exists():
                    return []
                sw = int((sf.metrics or {}).get("scratch_writes", 0))
                sr_cnt = int((sf.metrics or {}).get("scratch_reads", 0))
                if sw < 1 or sr_cnt < 1:
                    return []

                out_rows: list[dict[str, Any]] = []
                if with_handover:
                    if not env.handover_events:
                        return []
                    seg0_msgs = clean_messages(env.handover_events[0]["pre_handover_messages"], is_bridge=False)
                    seg1_msgs = clean_messages(env.messages, is_bridge=False)
                    for seg_idx, seg_msgs in enumerate((seg0_msgs, seg1_msgs)):
                        tot_c = sum(len(json.dumps(m, ensure_ascii=False)) for m in seg_msgs)
                        max_a = max((len(json.dumps(m, ensure_ascii=False)) for m in seg_msgs if m.get("role") == "assistant"), default=0)
                        if tot_c > MAX_TOTAL_CONV_CHARS or max_a > MAX_ASST_CHARS or messages_have_loop(seg_msgs):
                            return []
                        out_rows.append({
                            "id": f"s5_scratch::partA::{pool_name}::{tid}::ho_seg{seg_idx}",
                            "task_id": tid,
                            "split": "train",
                            "part": "partA_transform_scratch_fs",
                            "operator": pool_name,
                            "language": lang,
                            "scratch_path": scratch_path,
                            "has_handover": True,
                            "handover_segment": seg_idx,
                            "scratch_writes": sw,
                            "scratch_reads": sr_cnt,
                            "verified_live": True,
                            "messages": seg_msgs,
                        })
                else:
                    msgs = clean_messages(env.messages, is_bridge=False)
                    tot_c = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)
                    max_a = max((len(json.dumps(m, ensure_ascii=False)) for m in msgs if m.get("role") == "assistant"), default=0)
                    if tot_c > MAX_TOTAL_CONV_CHARS or max_a > MAX_ASST_CHARS or messages_have_loop(msgs):
                        return []
                    out_rows.append({
                        "id": f"s5_scratch::partA::{pool_name}::{tid}",
                        "task_id": tid,
                        "split": "train",
                        "part": "partA_transform_scratch_fs",
                        "operator": pool_name,
                        "language": lang,
                        "scratch_path": scratch_path,
                        "has_handover": False,
                        "scratch_writes": sw,
                        "scratch_reads": sr_cnt,
                        "verified_live": True,
                        "messages": msgs,
                    })
                return out_rows
    except Exception:
        return []


def _worker_part_a(args: tuple[str, dict[str, Any], dict[str, bytes], bool, bool]) -> list[dict[str, Any]]:
    pool_name, row, ref_files, with_ho, use_search = args
    return synthesize_part_a_task(pool_name, row, ref_files, with_handover=with_ho, use_search_then_read=use_search)


def build_part_a_candidates(
    block: dict[str, set[str]],
    s5a_mod: Any,
    s5t_mod: Any,
) -> list[tuple[str, dict[str, Any], dict[str, bytes], bool, bool]]:
    """Select diverse larger multi-file train tasks across all 5 Stage 5 pools."""
    s5a_index = s5a_mod.ReferenceArtifactIndex(block["ids"])
    s5t_index = s5t_mod.TranspileReferenceIndex(block["ids"])
    f23_teacher = _load_f23_teacher_map()

    pool_specs = [
        ("pseudo", CONSOLIDATE_DIR / "stage5_pseudo_vloop.jsonl", 14, 4),
        ("specialize", CONSOLIDATE_DIR / "stage5_specialize_vloop.jsonl", 10, 0),
        ("futamura_f23", F23_TRAIN_PATH, 12, 3),
        ("transpile", CONSOLIDATE_DIR / "stage5_transpile_vloop.jsonl", 14, 3),
        ("interpreter", CONSOLIDATE_DIR / "stage5_interpreter_vloop.jsonl", 10, 0),
    ]

    def _resolve(pool: str, row: dict[str, Any]) -> dict[str, bytes] | None:
        tid = str(row.get("id") or row.get("task_id") or "")
        if pool == "futamura_f23":
            for var in _normalize_id_variants(tid):
                if var in f23_teacher:
                    return f23_teacher[var]
            return None
        if pool == "transpile":
            res = s5t_index.resolve_task(row)
            if res and res[0] == "files":
                return res[1]
        res = s5a_index.resolve_task(row)
        if res and res[0] == "files":
            return res[1]
        return None

    def _family_bucket(pool: str, tid: str) -> str:
        parts = tid.split("/")
        if pool == "futamura_f23":
            return "/".join(parts[:3]) if len(parts) >= 3 else tid
        if pool == "specialize":
            if tid.startswith("hvar/"):
                return "hvar"
            if tid.startswith("mustache/"):
                return "/".join(parts[:4]) if len(parts) >= 4 else "mustache"
            return "/".join(parts[:2])
        if pool == "transpile":
            return "/".join(parts[:2]) if len(parts) >= 2 else tid
        return "/".join(parts[:2]) if len(parts) >= 2 else tid

    jobs: list[tuple[str, dict[str, Any], dict[str, bytes], bool, bool]] = []
    for pool_name, path, max_cands, n_handover in pool_specs:
        rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
        ranked: list[tuple[int, int, str, dict[str, Any], dict[str, bytes]]] = []
        for r in rows:
            if is_blocked_row(r, block):
                continue
            ver = r.get("verifier") or {}
            if ver.get("kind") != "repo_transform_cli":
                continue
            ref_files = _resolve(pool_name, r)
            if not ref_files:
                continue
            # Filter out gigantic reference trees that cannot fit cleanly in bounded SFT turns
            total_ref_bytes = sum(len(v) for v in ref_files.values())
            max_single = max((len(v) for v in ref_files.values()), default=0)
            if total_ref_bytes == 0 or total_ref_bytes > 85000 or max_single > 24000 or len(ref_files) > 22:
                continue
            ws = ver.get("workspace_files") or {}
            n_src = max(len(r.get("source_files") or []), len(ws) if isinstance(ws, dict) else 0)
            req_cp = len(ver.get("required_source_copies") or {})
            tid = str(r.get("id") or r.get("task_id") or "")
            # Prefer larger multi-file tasks with realistic target trees & required_source_copies
            complexity = n_src * 2000 + total_ref_bytes + req_cp * 4000 + len(ref_files) * 1500
            ranked.append((complexity, len(ref_files), tid, r, ref_files))

        ranked.sort(key=lambda x: (-x[0], x[2]))

        # Pick diverse families first (at most 1 per family in pass 1, then up to 2 in pass 2)
        picked: list[tuple[dict[str, Any], dict[str, bytes]]] = []
        picked_tids: set[str] = set()
        fam_cnt: collections.Counter[str] = collections.Counter()
        for max_per_fam in (1, 2):
            for _, _, tid, r, ref_files in ranked:
                if tid in picked_tids:
                    continue
                fb = _family_bucket(pool_name, tid)
                if fam_cnt[fb] >= max_per_fam:
                    continue
                fam_cnt[fb] += 1
                picked.append((r, ref_files))
                picked_tids.add(tid)
                if len(picked) >= max_cands:
                    break
            if len(picked) >= max_cands:
                break

        # Assign handover flag to `n_handover` diverse tasks in this pool, alternate search+read vs direct slice
        for idx, (r, ref_files) in enumerate(picked):
            with_ho = idx < n_handover
            use_search = (idx % 2 == 0)
            jobs.append((pool_name, r, ref_files, with_ho, use_search))

    return jobs


# ---------------------------------------------------------------------------
# 3. Part B: `scratch.mem` in Bridge / Execution (Target: 22 rows)
# ---------------------------------------------------------------------------


def _make_scratch_turn(
    mem: ScratchMemoryStore,
    call_id: str,
    thinking: str,
    ops: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute `ops` LIVE through `ScratchMemoryStore` and return authentic `(assistant_msg, tool_msg)`."""
    args_obj = {"ops": ops}
    res = mem.execute(args_obj)
    if not res.get("ok"):
        raise RuntimeError(f"Live ScratchMemoryStore execution failed: {res}")
    asst_msg = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": [{
            "type": "function",
            "id": call_id,
            "function": {
                "name": SCRATCH_MEM_TOOL_NAME,
                "arguments": json.dumps(args_obj, ensure_ascii=False, separators=(",", ":")),
            },
        }],
    }
    tool_msg = {
        "role": "tool",
        "name": SCRATCH_MEM_TOOL_NAME,
        "tool_call_id": call_id,
        "content": json.dumps(res, ensure_ascii=False),
    }
    return asst_msg, tool_msg


def _extract_json_block(text: str) -> dict[str, Any] | None:
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = m.group(1) if m else text.strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _parse_tool_obs_value(msg: dict[str, Any]) -> Any:
    try:
        obj = json.loads(str(msg.get("content") or "{}"))
        if isinstance(obj, dict) and "value" in obj:
            return obj["value"]
        return obj
    except Exception:
        return msg.get("content")


def _wrap_asst_with_thinking(msg: dict[str, Any], thinking: str) -> dict[str, Any]:
    out = copy.deepcopy(msg)
    c = out.get("content")
    if isinstance(c, list):
        has_th = any(isinstance(p, dict) and p.get("type") == "thinking" and p.get("thinking") for p in c)
        if not has_th:
            out["content"] = [{"type": "thinking", "thinking": thinking}] + c
        return out
    text = str(c or "").strip()
    if text:
        out["content"] = [
            {"type": "thinking", "thinking": thinking},
            {"type": "text", "text": text},
        ]
    else:
        out["content"] = [{"type": "thinking", "thinking": thinking}]
    return out


def _describe_bridge_turn_thinking(tcs: list[dict[str, Any]], lang: str, scratch_ptr: str | None = None) -> str:
    names = [str((tc.get("function") or {}).get("name") or "") for tc in tcs]
    uniq = list(dict.fromkeys(names))
    if uniq == ["code.load"]:
        return f"Load required {lang.upper()} source modules/outlines on demand before executing external I/O."
    if all(n in ("env.get", "fs.readText", "fs.stat", "kv.get") for n in uniq):
        return f"Batch initial environment/file/KV reads ({', '.join(uniq)}) to collect runtime inputs."
    ptr_note = f" (consistent with `{scratch_ptr}`)" if scratch_ptr else ""
    if "http.request" in uniq:
        return f"Execute the required HTTP request{ptr_note} and record the response status/body."
    if "fs.writeText" in uniq or "fs.unlink" in uniq or "kv.set" in uniq:
        return f"Apply the exact verified stateful output call(s) ({', '.join(uniq)}){ptr_note}."
    return f"Execute the next verified host call(s): {', '.join(uniq)}{ptr_note}."


def synthesize_wave54_wasm_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Build a LIVE ScratchMemoryStore-verified WASM linear-memory + struct-state Bridge trajectory."""
    orig_msgs = copy.deepcopy(row.get("messages") or [])
    if len(orig_msgs) < 6:
        return None
    final_obj = _extract_json_block(str(orig_msgs[-1].get("content") or ""))
    if not final_obj or not isinstance(final_obj.get("memoryDiffs"), list):
        return None
    mem_diffs: list[dict[str, Any]] = final_obj["memoryDiffs"]
    ret_val = final_obj.get("value")
    fam = str(row.get("family") or "wasm")
    tid = str(row.get("id") or "")

    # Locate the first assistant turn (lazy-lift first host imports) and its tool observations
    first_asst_idx = next((i for i, m in enumerate(orig_msgs) if m.get("role") == "assistant"), None)
    if first_asst_idx is None:
        return None
    after_first_tools = first_asst_idx + 1
    input_summary: dict[str, Any] = {}
    while after_first_tools < len(orig_msgs) and orig_msgs[after_first_tools].get("role") == "tool":
        tm = orig_msgs[after_first_tools]
        tname = str(tm.get("name") or "tool")
        val = _parse_tool_obs_value(tm)
        input_summary[f"{tname}_{after_first_tools}"] = val
        after_first_tools += 1

    # Also inspect downstream kv.set / fs.writeText arguments to ground state summary
    post_writes: dict[str, Any] = {}
    for m in orig_msgs[after_first_tools:]:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            fname = str(fn.get("name") or "")
            try:
                fargs = json.loads(str(fn.get("arguments") or "{}")).get("arguments") or []
            except Exception:
                fargs = []
            if fname == "kv.set" and len(fargs) >= 2:
                post_writes[f"kv:{fargs[0]}"] = fargs[1]
            elif fname == "fs.writeText" and len(fargs) >= 2:
                post_writes[f"file:{fargs[0]}"] = str(fargs[1]).strip()

    # Pick representative memoryDiff segments for bytes_set / bytes_get (prioritizing ASCII output buffer + header/scalar offsets)
    ascii_diffs: list[dict[str, Any]] = []
    other_diffs: list[dict[str, Any]] = []
    for d in mem_diffs:
        hx = str(d.get("hex") or "")
        off = int(d.get("offset") or 0)
        if not hx or len(hx) % 2 != 0 or off < 0:
            continue
        raw = bytes.fromhex(hx)
        if len(raw) >= 10 and all(32 <= b < 127 or b == 10 for b in raw):
            ascii_diffs.append({"offset": off, "hex": hx, "len": len(raw)})
        else:
            other_diffs.append({"offset": off, "hex": hx, "len": len(raw)})

    chosen_diffs = (ascii_diffs[:2] + other_diffs[:4])[:5]
    if not chosen_diffs:
        return None
    chosen_diffs.sort(key=lambda x: x["offset"])
    read_utf8_seg = ascii_diffs[0] if ascii_diffs else chosen_diffs[0]
    read_hex_seg = other_diffs[0] if other_diffs else chosen_diffs[-1]

    # Parse op tokens from fs.readText if present
    raw_ops_text = next((str(v) for k, v in input_summary.items() if k.startswith("fs.readText") and isinstance(v, str)), "")
    parsed_ops = [tok.strip() for tok in re.split(r"[;\n]+", raw_ops_text) if tok.strip()][:24]

    mem = ScratchMemoryStore()

    # Build new message sequence
    new_msgs: list[dict[str, Any]] = list(orig_msgs[:first_asst_idx])

    # Turn 1: Keep original lazy-lift host import call(s) with crisp thinking
    t1_tcs = orig_msgs[first_asst_idx].get("tool_calls") or []
    t1_names = [str((tc.get("function") or {}).get("name") or "") for tc in t1_tcs]
    new_msgs.append(_wrap_asst_with_thinking(
        orig_msgs[first_asst_idx],
        f"Lift lazily from the WASM entry up to the first host imports ({', '.join(t1_names)}) and issue them immediately.",
    ))
    new_msgs.extend(orig_msgs[first_asst_idx + 1 : after_first_tools])

    # Turn 2: LIVE scratch.mem batch — offload WASM linear memory bytes + struct state table
    ops_write: list[dict[str, Any]] = [
        {
            "op": "set",
            "key": "wasm:state",
            "value": {
                "family": fam,
                "inputs": input_summary,
                "ops": parsed_ops,
                "mem_segments": [d["offset"] for d in chosen_diffs],
                "status": "simulating",
            },
        }
    ]
    for d in chosen_diffs:
        ops_write.append({
            "op": "bytes_set",
            "key": "wasm:mem",
            "offset": d["offset"],
            "hex": d["hex"],
        })

    sc1_asst, sc1_tool = _make_scratch_turn(
        mem,
        "call_scratch_1",
        (
            f"Inputs loaded ({len(parsed_ops)} ops). Offload the lifted `{fam}` struct state into `wasm:state` "
            f"and updated linear-memory buffer slices ({len(chosen_diffs)} segments) into `wasm:mem` via batched "
            f"`scratch.mem` so thinking tracks only pointers and invariants."
        ),
        ops_write,
    )
    new_msgs.extend([sc1_asst, sc1_tool])

    # Turn 3: LIVE scratch.mem batch — patch final invariants + slice-read UTF-8 output & hex header
    ops_read: list[dict[str, Any]] = [
        {
            "op": "patch",
            "key": "wasm:state",
            "updates": {"status": "ready", "return_value": ret_val, "outputs": post_writes},
        },
        {
            "op": "bytes_get",
            "key": "wasm:mem",
            "offset": read_utf8_seg["offset"],
            "length": read_utf8_seg["len"],
            "encoding": "utf8",
        },
        {
            "op": "bytes_get",
            "key": "wasm:mem",
            "offset": read_hex_seg["offset"],
            "length": read_hex_seg["len"],
            "encoding": "hex",
        },
        {"op": "get", "key": "wasm:state", "path": "ops", "start": 0, "end": min(4, max(1, len(parsed_ops)))},
        {"op": "keys", "prefix": "wasm:"},
    ]
    sc2_asst, sc2_tool = _make_scratch_turn(
        mem,
        "call_scratch_2",
        (
            f"Patch final invariants into `wasm:state` and slice-verify linear-memory output buffer at "
            f"offset {read_utf8_seg['offset']} (`utf8`) and {read_hex_seg['offset']} (`hex`) before emitting host writes."
        ),
        ops_read,
    )
    new_msgs.extend([sc2_asst, sc2_tool])

    # Preserve ALL remaining verified Bridge host calls & exact final return/memoryDiffs verbatim!
    for idx in range(after_first_tools, len(orig_msgs)):
        m = orig_msgs[idx]
        if m.get("role") == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                new_msgs.append(_wrap_asst_with_thinking(
                    m,
                    _describe_bridge_turn_thinking(tcs, "wasm", scratch_ptr="wasm:mem & wasm:state"),
                ))
            else:
                new_msgs.append(_wrap_asst_with_thinking(
                    m,
                    f"All host writes verified against `wasm:mem` and `wasm:state` (return={ret_val}, {len(mem_diffs)} memoryDiffs). Emit exact final JSON.",
                ))
        else:
            new_msgs.append(m)

    cleaned = clean_messages(new_msgs, is_bridge=True)
    if messages_have_loop(cleaned):
        return None
    return {
        "id": f"s5_scratch::partB::wasm::{tid}",
        "task_id": tid,
        "split": "train",
        "part": "partB_bridge_scratch_mem",
        "source_bucket": "wasm_hard_bridge",
        "family": fam,
        "language": "wasm",
        "has_handover": False,
        "scratch_stats": mem.stats(),
        "verified_live_scratch": True,
        "messages": cleaned,
    }


def synthesize_wave54_c_or_bash_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Build a LIVE ScratchMemoryStore-verified C or Bash large-state Bridge trajectory."""
    orig_msgs = copy.deepcopy(row.get("messages") or [])
    if len(orig_msgs) < 8:
        return None
    lang = str(row.get("language") or "c")
    fam = str(row.get("family") or lang)
    tid = str(row.get("id") or "")
    prefix = "c" if lang == "c" else "sh"

    # Find the turn where initial env.get + fs.readText inputs finish returning
    insert_after_idx: int | None = None
    env_vals: dict[str, Any] = {}
    input_text = ""
    input_path = ""
    for i, m in enumerate(orig_msgs):
        if m.get("role") == "assistant":
            tcs = m.get("tool_calls") or []
            names = [str((tc.get("function") or {}).get("name") or "") for tc in tcs]
            if "fs.readText" in names:
                # Advance past all tool results of this assistant turn
                j = i + 1
                tc_idx = 0
                while j < len(orig_msgs) and orig_msgs[j].get("role") == "tool":
                    tm = orig_msgs[j]
                    val = _parse_tool_obs_value(tm)
                    if tc_idx < len(tcs):
                        fn = tcs[tc_idx].get("function") or {}
                        fname = str(fn.get("name") or "")
                        try:
                            fargs = json.loads(str(fn.get("arguments") or "{}")).get("arguments") or []
                        except Exception:
                            fargs = []
                        if fname == "env.get" and fargs:
                            env_vals[str(fargs[0])] = val
                        elif fname == "fs.readText" and fargs and not input_text and isinstance(val, str):
                            input_path = str(fargs[0])
                            input_text = val
                    tc_idx += 1
                    j += 1
                insert_after_idx = j
                break

    if insert_after_idx is None or insert_after_idx >= len(orig_msgs) - 1:
        return None

    # Extract downstream written artifact / payload for realistic buffer & state tracking
    written_files: dict[str, str] = {}
    for m in orig_msgs[insert_after_idx:]:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") == "fs.writeText":
                    try:
                        fargs = json.loads(str(fn.get("arguments") or "{}")).get("arguments") or []
                        if len(fargs) >= 2:
                            written_files[str(fargs[0])] = str(fargs[1])[:400]
                    except Exception:
                        pass

    final_obj = _extract_json_block(str(orig_msgs[-1].get("content") or "")) or {}
    stdout_preview = str(final_obj.get("stdout") or "").strip()

    input_lines = [ln for ln in input_text.splitlines() if ln.strip()][:40]
    first_payload_file, first_payload_text = next(iter(written_files.items()), ("", ""))

    mem = ScratchMemoryStore()

    # Build prefix up to insert_after_idx with concise thinking
    new_msgs: list[dict[str, Any]] = []
    for idx in range(insert_after_idx):
        m = orig_msgs[idx]
        if m.get("role") == "assistant":
            tcs = m.get("tool_calls") or []
            new_msgs.append(_wrap_asst_with_thinking(m, _describe_bridge_turn_thinking(tcs, lang)))
        else:
            new_msgs.append(m)

    # Scratch Turn 1: Offload parsed input records & live state table (+ raw buffer bytes for C)
    ops1: list[dict[str, Any]] = [
        {"op": "set", "key": f"{prefix}:records", "value": input_lines},
        {
            "op": "set",
            "key": f"{prefix}:state",
            "value": {
                "family": fam,
                "input_file": input_path,
                "record_count": len(input_lines),
                "env": env_vals,
                "phase": "parsed_inputs",
            },
        },
        {"op": "append", "key": f"{prefix}:log", "value": f"loaded {len(input_lines)} lines from {input_path}"},
    ]
    has_buf = lang == "c" and bool(first_payload_text)
    if has_buf:
        buf_hex = first_payload_text[:120].encode("utf-8").hex()
        ops1.append({"op": "bytes_set", "key": "c:buf", "offset": 0, "hex": buf_hex})

    sc1_asst, sc1_tool = _make_scratch_turn(
        mem,
        "call_scratch_1",
        (
            f"Offload the {len(input_lines)} parsed records from `{input_path}` into `{prefix}:records` and "
            f"live {lang.upper()} state table into `{prefix}:state`"
            + (" (plus serialized byte buffer in `c:buf`)" if has_buf else "")
            + " so thinking keeps only keys and invariants."
        ),
        ops1,
    )
    new_msgs.extend([sc1_asst, sc1_tool])

    # Scratch Turn 2: Patch state + search + bounded slice read before issuing stateful Bridge writes
    search_pat = "phase"
    if input_lines:
        m_tok = re.search(r"[A-Za-z_][A-Za-z0-9_]{2,14}", input_lines[0])
        if m_tok:
            search_pat = m_tok.group(0)

    ops2: list[dict[str, Any]] = [
        {
            "op": "patch",
            "key": f"{prefix}:state",
            "updates": {
                "phase": "ready_to_commit",
                "target_files": sorted(written_files.keys()),
                "stdout_summary": stdout_preview[:160],
            },
        },
        {"op": "search", "pattern": search_pat, "prefix": f"{prefix}:", "max_hits": 4},
        {"op": "get", "key": f"{prefix}:records", "start": 0, "end": min(4, max(1, len(input_lines)))},
        {"op": "get", "key": f"{prefix}:state", "path": "target_files"},
    ]
    if has_buf:
        ops2.append({
            "op": "bytes_get",
            "key": "c:buf",
            "offset": 0,
            "length": min(64, len(first_payload_text.encode("utf-8"))),
            "encoding": "utf8",
        })
    else:
        ops2.append({"op": "keys", "prefix": f"{prefix}:"})

    sc2_asst, sc2_tool = _make_scratch_turn(
        mem,
        "call_scratch_2",
        (
            f"Update `{prefix}:state` with computed commit invariants, scan `{prefix}:` for `{search_pat}`, "
            f"and slice-read the leading records before emitting verified external writes."
        ),
        ops2,
    )
    new_msgs.extend([sc2_asst, sc2_tool])

    # Preserve ALL remaining original verified Bridge tool calls & exact final outcome verbatim
    for idx in range(insert_after_idx, len(orig_msgs)):
        m = orig_msgs[idx]
        if m.get("role") == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                new_msgs.append(_wrap_asst_with_thinking(
                    m,
                    _describe_bridge_turn_thinking(tcs, lang, scratch_ptr=f"{prefix}:state"),
                ))
            else:
                new_msgs.append(_wrap_asst_with_thinking(
                    m,
                    f"All stateful side effects completed cleanly per `{prefix}:state`. Emit exact final CLI JSON.",
                ))
        else:
            new_msgs.append(m)

    cleaned = clean_messages(new_msgs, is_bridge=True)
    if messages_have_loop(cleaned):
        return None
    return {
        "id": f"s5_scratch::partB::{lang}::{tid}",
        "task_id": tid,
        "split": "train",
        "part": "partB_bridge_scratch_mem",
        "source_bucket": f"{lang}_hard_bridge",
        "family": fam,
        "language": lang,
        "has_handover": False,
        "scratch_stats": mem.stats(),
        "verified_live_scratch": True,
        "messages": cleaned,
    }


def synthesize_tier3_handover_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Enhance a verified train-split Tier-3 handover row with LIVE scratch.mem persistence across context.handover."""
    orig_msgs = copy.deepcopy(row.get("messages") or [])
    tid = str(row.get("id") or "")
    fam = str(row.get("family") or "")
    lang = str(row.get("language") or "")

    # Locate the first context.handover assistant turn
    ho_idx = next(
        (
            i for i, m in enumerate(orig_msgs)
            if m.get("role") == "assistant"
            and any((tc.get("function") or {}).get("name") == "context.handover" for tc in (m.get("tool_calls") or []))
        ),
        None,
    )
    if ho_idx is None or ho_idx + 2 >= len(orig_msgs):
        return None
    if orig_msgs[ho_idx + 1].get("role") != "tool" or orig_msgs[ho_idx + 2].get("role") != "user":
        return None

    # Extract real Phase-1 loaded files and handover state summary from the original trajectory
    loaded_files: list[str] = []
    phase1_io: dict[str, Any] = {}
    for i in range(ho_idx):
        m = orig_msgs[i]
        if m.get("role") == "assistant":
            tcs = m.get("tool_calls") or []
            j = i + 1
            for tc in tcs:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "")
                try:
                    raw_args = json.loads(str(fn.get("arguments") or "{}"))
                except Exception:
                    raw_args = {}
                arg_list = raw_args.get("arguments") if isinstance(raw_args.get("arguments"), list) else []
                obs_val = _parse_tool_obs_value(orig_msgs[j]) if (j < ho_idx and orig_msgs[j].get("role") == "tool") else None
                if fname == "code.load":
                    for req in arg_list:
                        if isinstance(req, dict) and req.get("path"):
                            p = str(req["path"])
                            if p not in loaded_files:
                                loaded_files.append(p)
                elif fname in ("env.get", "fs.readText", "kv.get") and arg_list:
                    key = f"{fname}:{arg_list[0]}"
                    if isinstance(obs_val, (str, int, float, bool)):
                        phase1_io[key] = str(obs_val)[:140]
                    elif isinstance(obs_val, dict):
                        phase1_io[key] = obs_val
                elif fname == "http.request" and isinstance(obs_val, dict):
                    phase1_io[f"http:{j}"] = {
                        "status": obs_val.get("status"),
                        "body": str(obs_val.get("body") or "")[:120],
                    }
                j += 1

    # Extract the original handover state text
    ho_tc = next(tc for tc in orig_msgs[ho_idx]["tool_calls"] if (tc.get("function") or {}).get("name") == "context.handover")
    ho_state_excerpt = ""
    try:
        ho_args = json.loads(str((ho_tc.get("function") or {}).get("arguments") or "{}"))
        if isinstance(ho_args.get("state"), str):
            ho_state_excerpt = ho_args["state"][:260]
        elif isinstance(ho_args.get("arguments"), list) and ho_args["arguments"] and isinstance(ho_args["arguments"][0], dict):
            ho_state_excerpt = str(ho_args["arguments"][0].get("state") or "")[:260]
    except Exception:
        pass

    mem = ScratchMemoryStore()

    # Phase 1 messages up to ho_idx
    new_msgs: list[dict[str, Any]] = list(orig_msgs[:ho_idx])

    # Pre-handover LIVE scratch.mem flush
    sc_pre_asst, sc_pre_tool = _make_scratch_turn(
        mem,
        "call_scratch_flush",
        (
            f"Before `context.handover`, flush Phase 1 state ({len(phase1_io)} I/O facts) and "
            f"loaded file manifest ({len(loaded_files)} files) into `scratch.mem` so only pointers cross compaction."
        ),
        [
            {
                "op": "set",
                "key": "phase1:state",
                "value": {
                    "family": fam,
                    "language": lang,
                    "io": phase1_io,
                    "summary": ho_state_excerpt,
                },
            },
            {
                "op": "set",
                "key": "phase1:files",
                "value": loaded_files[:32],
            },
        ],
    )
    new_msgs.extend([sc_pre_asst, sc_pre_tool])

    # Handover assistant turn (preserve exact tool_calls, update thinking to mention scratch pointer)
    ho_asst = copy.deepcopy(orig_msgs[ho_idx])
    orig_th, _ = _assistant_texts(ho_asst)
    ho_th = (
        f"Phase 1 tables flushed to `scratch.mem` (`phase1:state`, `phase1:files`). "
        + (orig_th if orig_th else "Invoke `context.handover` cleanly.")
    )
    ho_asst["content"] = [{"type": "thinking", "thinking": ho_th}]
    new_msgs.append(ho_asst)

    # Original handover tool result + compacted window user message
    new_msgs.append(orig_msgs[ho_idx + 1])
    new_msgs.append(orig_msgs[ho_idx + 2])

    # Exact runner.py `[Scratch Memory Manifest]` persisted across handover!
    manifest = mem.compact_manifest()
    new_msgs.append({
        "role": "user",
        "content": "[Scratch Memory Manifest] Persisted keys across handover: " + json.dumps(manifest, ensure_ascii=False),
    })

    # Post-handover LIVE scratch.mem restore using the SAME `mem` instance!
    restore_ops: list[dict[str, Any]] = [
        {"op": "keys", "prefix": "phase1:"},
        {"op": "get", "key": "phase1:state", "path": "io"},
        {"op": "get", "key": "phase1:files", "start": 0, "end": min(5, max(1, len(loaded_files)))},
    ]
    sc_post_asst, sc_post_tool = _make_scratch_turn(
        mem,
        "call_scratch_resume",
        "Confirm persisted scratch keys from `[Scratch Memory Manifest]` and pull only the Phase 1 I/O map and leading file slice.",
        restore_ops,
    )
    new_msgs.extend([sc_post_asst, sc_post_tool])

    # Append all remaining verified Phase-2 Bridge turns & exact final answer verbatim
    new_msgs.extend(orig_msgs[ho_idx + 3 :])

    cleaned = clean_messages(new_msgs, is_bridge=True)
    if messages_have_loop(cleaned):
        return None
    return {
        "id": f"s5_scratch::partB::handover::{lang}::{tid}",
        "task_id": tid,
        "split": "train",
        "part": "partB_bridge_scratch_mem",
        "source_bucket": "tier3_long_horizon_handover",
        "family": fam,
        "language": lang,
        "has_handover": True,
        "scratch_stats": mem.stats(),
        "verified_live_scratch": True,
        "messages": cleaned,
    }


def build_part_b_rows(block: dict[str, set[str]]) -> list[dict[str, Any]]:
    """Build 22 verified Bridge `scratch.mem` trajectories (8 WASM + 4 C + 4 Bash + 6 Tier-3 Handover)."""
    part_b: list[dict[str, Any]] = []

    # 1. Wave 54 train_bridge.jsonl (strictly split == "train")
    w54_rows = [json.loads(l) for l in WAVE54_TRAIN_PATH.open(encoding="utf-8") if l.strip()]
    by_lang_fam: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in w54_rows:
        if is_blocked_row(r, block, require_explicit_train=True):
            continue
        by_lang_fam[(str(r.get("language") or ""), str(r.get("family") or ""))].append(r)

    # 8 WASM rows (2 per family across all 4 families: p1a + p2a/p1b)
    for (lang, fam), items in sorted(by_lang_fam.items()):
        if lang != "wasm":
            continue
        items.sort(key=lambda x: str(x.get("id") or ""))
        picked_items = [items[0], items[len(items) // 2]] if len(items) >= 2 else items[:1]
        for r in picked_items:
            syn = synthesize_wave54_wasm_row(r)
            if syn is not None:
                part_b.append(syn)

    # 4 C rows (1 per family across all 4 families)
    for (lang, fam), items in sorted(by_lang_fam.items()):
        if lang != "c":
            continue
        items.sort(key=lambda x: str(x.get("id") or ""))
        for r in items:
            syn = synthesize_wave54_c_or_bash_row(r)
            if syn is not None:
                part_b.append(syn)
                break

    # 4 Bash rows (1 per family across all 4 families)
    for (lang, fam), items in sorted(by_lang_fam.items()):
        if lang != "bash":
            continue
        items.sort(key=lambda x: str(x.get("id") or ""))
        for r in items:
            syn = synthesize_wave54_c_or_bash_row(r)
            if syn is not None:
                part_b.append(syn)
                break

    # 2. Tier-3 Long-Horizon Handover (6 diverse languages, strictly split == "train")
    t3_rows = [json.loads(l) for l in TIER3_HANDOVER_PATH.open(encoding="utf-8") if l.strip()]
    target_langs = ["c", "rust", "zig", "ts", "js", "py"]
    by_t3_lang: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in t3_rows:
        if is_blocked_row(r, block, require_explicit_train=True):
            continue
        lg = str(r.get("language") or "")
        if lg not in target_langs:
            continue
        chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in (r.get("messages") or []))
        if 15000 <= chars <= 95000:
            by_t3_lang[lg].append(r)

    for lg in target_langs:
        cands = sorted(by_t3_lang.get(lg, []), key=lambda x: str(x.get("id") or ""))
        for r in cands:
            syn = synthesize_tier3_handover_row(r)
            if syn is not None:
                part_b.append(syn)
                break

    return part_b


# ---------------------------------------------------------------------------
# 4. Strict Rendering, Prompt-Injection, Zero-Leak, and Loop Verification
# ---------------------------------------------------------------------------


def verify_dataset(
    rows: list[dict[str, Any]],
    block: dict[str, set[str]],
    model: str = DEFAULT_MODEL,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)

    kept: list[dict[str, Any]] = []
    bad_rows: list[str] = []
    loop_rows: list[str] = []
    tok_lens: list[int] = []
    eval64_leaks = 0
    blocklist_leaks = 0
    missing_prompt_marker = 0
    missing_tool_decl = 0

    for row in rows:
        # 1. Zero-leak check
        for k in ("id", "task_id"):
            v = row.get(k)
            if v:
                s = str(v)
                if s in block["eval64_ids"] or any(var in block["eval64_ids"] for var in _normalize_id_variants(s)):
                    eval64_leaks += 1
        if is_blocked_row(row, block, require_explicit_train=True):
            blocklist_leaks += 1

        msgs = row["messages"]

        # 2. Verify [External Scratch Memory] & tool_declare injection
        sys_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")
        if "[External Scratch Memory]" not in sys_txt:
            missing_prompt_marker += 1
        if row.get("part") == "partB_bridge_scratch_mem":
            td_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "tool_declare")
            if SCRATCH_MEM_TOOL_NAME not in td_txt:
                missing_tool_decl += 1

        # 3. Text & token loop check
        if messages_have_loop(msgs):
            loop_rows.append(str(row.get("id")))
            continue

        has_tok_loop = False
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            th, vis = _assistant_texts(m)
            if th:
                th_toks = tokenizer.encode(th)
                if len(th_toks) >= 64 and detect_token_repetition_loop(th_toks, min_repeats=4)[0]:
                    has_tok_loop = True
                    break
            if vis:
                vis_toks = tokenizer.encode(vis)
                rep_thresh = 8 if ('"name":"repo.edit"' in vis or '"name": "repo.edit"' in vis) else 4
                if len(vis_toks) >= 120 and detect_token_repetition_loop(vis_toks, min_repeats=rep_thresh)[0]:
                    has_tok_loop = True
                    break
        if has_tok_loop:
            loop_rows.append(str(row.get("id")))
            continue

        # 4. Exact Tinker SFT renderer check
        try:
            datums, max_len = build_multimodal_sft_datums(
                renderer,
                TrainOnWhat.CUSTOMIZED,
                row,
                effort=0.5,
                max_ctx=MAX_CTX,
                repo_root=REPO_ROOT,
            )
            if not datums or max_len > MAX_CTX:
                bad_rows.append(f"{row.get('id')}:len={max_len}")
                continue
            zero_w = False
            for d in datums:
                weights = d.loss_fn_inputs["weights"].data
                if not any(float(w) > 0.0 for w in weights):
                    bad_rows.append(f"{row.get('id')}:zero_weights")
                    zero_w = True
                    break
            if zero_w:
                continue
            tok_lens.append(max_len)
            row["rendered_tokens"] = max_len
            kept.append(row)
        except Exception as exc:
            bad_rows.append(f"{row.get('id')}:{exc}")

    tok_lens.sort()
    by_part = collections.Counter(r.get("part") for r in kept)
    by_op = collections.Counter(r.get("operator") or r.get("source_bucket") for r in kept)
    by_lang = collections.Counter(r.get("language") for r in kept)
    n_ho = sum(1 for r in kept if r.get("has_handover"))

    report = {
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "by_part": dict(by_part),
        "by_operator_or_bucket": dict(by_op),
        "by_language": dict(by_lang),
        "handover_rows": n_ho,
        "bad_count": len(bad_rows),
        "bad_samples": bad_rows[:10],
        "loop_count": len(loop_rows),
        "loop_samples": loop_rows[:10],
        "eval64_leaks": eval64_leaks,
        "blocklist_leaks": blocklist_leaks,
        "missing_prompt_marker": missing_prompt_marker,
        "missing_tool_decl": missing_tool_decl,
        "max_ctx": MAX_CTX,
        "tokens_min": tok_lens[0] if tok_lens else 0,
        "tokens_median": tok_lens[len(tok_lens) // 2] if tok_lens else 0,
        "tokens_p95": tok_lens[int(0.95 * (len(tok_lens) - 1))] if tok_lens else 0,
        "tokens_max": tok_lens[-1] if tok_lens else 0,
    }
    return kept, report


def _messages_have_token_loop(msgs: list[dict[str, Any]], tokenizer: Any) -> bool:
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        th, vis = _assistant_texts(m)
        if th:
            th_toks = tokenizer.encode(th)
            if len(th_toks) >= 64 and detect_token_repetition_loop(th_toks, min_repeats=4)[0]:
                return True
        if vis:
            vis_toks = tokenizer.encode(vis)
            rep_thresh = 8 if ('"name":"repo.edit"' in vis or '"name": "repo.edit"' in vis) else 4
            if len(vis_toks) >= 120 and detect_token_repetition_loop(vis_toks, min_repeats=rep_thresh)[0]:
                return True
    return False


def _filter_loop_free_units(rows: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    """Drop any task_id unit (atomically keeping handover pairs together) if any row has text/token loops."""
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_task[(str(r.get("operator") or ""), str(r.get("task_id") or r.get("id") or ""))].append(r)
    clean: list[dict[str, Any]] = []
    for unit in by_task.values():
        if all((not messages_have_loop(r["messages"])) and (not _messages_have_token_loop(r["messages"], tokenizer)) for r in unit):
            clean.extend(unit)
    return clean


def _select_balanced_part_a(
    part_a_all: list[dict[str, Any]],
    quotas: dict[str, int],
    max_handover_per_pool: int = 1,
) -> list[dict[str, Any]]:
    """Keep a balanced Part A subset across all 5 pools, preserving handover segment pairs intact."""
    grouped: dict[str, list[list[dict[str, Any]]]] = collections.defaultdict(list)
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in part_a_all:
        by_task[(str(r["operator"]), str(r["task_id"]))].append(r)

    for (op, _tid), unit in sorted(by_task.items()):
        unit.sort(key=lambda x: int(x.get("handover_segment", 0)))
        grouped[op].append(unit)

    # Put handover pairs first in each pool, then standard trajectories
    for op in grouped:
        grouped[op].sort(key=lambda u: (0 if u[0].get("has_handover") else 1, u[0]["id"]))

    selected: list[dict[str, Any]] = []
    for op, target in quotas.items():
        cnt = 0
        ho_used = 0
        for unit in grouped.get(op, []):
            is_ho = bool(unit[0].get("has_handover"))
            if is_ho and ho_used >= max_handover_per_pool:
                continue
            if cnt + len(unit) <= target:
                selected.extend(unit)
                cnt += len(unit)
                if is_ho:
                    ho_used += 1
        if cnt < target:
            for unit in grouped.get(op, []):
                if unit[0] in selected:
                    continue
                if cnt + len(unit) <= target:
                    selected.extend(unit)
                    cnt += len(unit)
    return selected


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_SFT_PATH)
    ap.add_argument("--workers", type=int, default=max(1, min(10, os.cpu_count() or 4)))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    t0 = time.monotonic()
    print("[1/5] Loading reference helpers & building strict zero-leakage blocklist...", flush=True)
    s5a_mod = _load_tool_module("s5a_builder", "tools/build-stage5a-v2-interactive-sft.py")
    s5t_mod = _load_tool_module("s5t_builder", "tools/build-stage5-transpile-copyfrom-sft.py")
    block = build_strict_eval_blocklist(s5a_mod, s5t_mod)
    print(
        f"      eval64_ids={len(block['eval64_ids'])}, blocked_ids={len(block['ids'])}, "
        f"blocked_hashes={len(block['hashes'])}, blocked_families={len(block['families'])}",
        flush=True,
    )

    print("[2/5] Selecting & LIVE-verifying Part A (`scratch://` in TransformRepoEnv)...", flush=True)
    part_a_jobs = build_part_a_candidates(block, s5a_mod, s5t_mod)
    print(f"      Candidate Part A tasks across 5 pools: {len(part_a_jobs)}", flush=True)

    part_a_verified: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res_rows in pool.map(_worker_part_a, part_a_jobs):
            if res_rows:
                part_a_verified.extend(res_rows)

    from tinker_cookbook import tokenizer_utils

    tokenizer = tokenizer_utils.get_tokenizer(args.model)
    part_a_clean = _filter_loop_free_units(part_a_verified, tokenizer)

    part_a_quotas = {
        "pseudo": 5,
        "specialize": 4,
        "futamura_f23": 4,
        "transpile": 5,
        "interpreter": 4,
    }
    part_a_selected = _select_balanced_part_a(part_a_clean, part_a_quotas, max_handover_per_pool=1)
    # Top up up to 22 from any remaining verified single-window tasks if any pool fell short
    seen_a_ids = {r["id"] for r in part_a_selected}
    for r in part_a_clean:
        if len(part_a_selected) >= 22:
            break
        if r["id"] not in seen_a_ids and not r.get("has_handover"):
            part_a_selected.append(r)
            seen_a_ids.add(r["id"])

    print(
        f"      Part A live-verified={len(part_a_verified)}, loop-free={len(part_a_clean)}, selected={len(part_a_selected)} "
        f"by_op={dict(collections.Counter(r['operator'] for r in part_a_selected))}",
        flush=True,
    )

    print("[3/5] Building & LIVE-executing Part B (`scratch.mem` in Bridge/Execution)...", flush=True)
    part_b_rows = build_part_b_rows(block)
    print(
        f"      Part B live-scratch verified={len(part_b_rows)} "
        f"by_bucket={dict(collections.Counter(r['source_bucket'] for r in part_b_rows))}",
        flush=True,
    )

    combined = part_a_selected + part_b_rows

    print(f"[4/5] Verifying 100% of {len(combined)} rows under build_multimodal_sft_datums (max_ctx={MAX_CTX})...", flush=True)
    kept, report = verify_dataset(combined, block, model=args.model)
    print(json.dumps(report, indent=2), flush=True)

    if report["eval64_leaks"] != 0 or report["blocklist_leaks"] != 0:
        raise RuntimeError(f"Zero-leakage check failed: {report}")
    if report["bad_count"] != 0 or report["loop_count"] != 0:
        raise RuntimeError(f"Renderer/loop check failed: bad={report['bad_samples']} loops={report['loop_samples']}")
    if report["missing_prompt_marker"] != 0 or report["missing_tool_decl"] != 0:
        raise RuntimeError(f"Prompt/tool injection check failed: {report}")
    if not (36 <= len(kept) <= 48):
        raise RuntimeError(f"Expected 36-48 rows, got {len(kept)}")

    print(f"[5/5] Writing {len(kept)} verified rows to {args.out}...", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    elapsed = round(time.monotonic() - t0, 1)
    print(f"DONE in {elapsed}s -> {args.out} ({len(kept)} rows, {args.out.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
