#!/usr/bin/env python3
"""Wave 18B: Stateful-World 18-Language Real-OSS `spec_to_exec` v2 + Clean Frozen `SpecExecBench v2` Builder.

Sources (100% real GitHub OSS, zero synthetic toys):
- Train (`runs/wave18b-spec-to-exec-v2/polyglot15-sft-rl.jsonl`, ~320 rows across 15 non-JS/TS/Py langs):
  - `runs/wave17a-real-io-polyglot/wave17a-real-io-polyglot-strace.jsonl` (168 tasks, 42 repos, 7 langs)
  - `runs/wave17b-real-io-remaining8/wave17b-real-io-remaining8.jsonl` (160 tasks, 40 repos, 8 langs)
- Held-out Benchmark (`runs/spec-exec-bench-v2/benchmark.jsonl`, >= 120 rows across ALL 18 langs):
  - `runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl` (150 tasks, 45 disjoint repos, 15 non-JS/TS/Py langs)
  - Fair, cleaned JS/TS/Py subset of `runs/spec-exec-bench-v1/benchmark.jsonl`
    (zero `-ut-` / `def run(pos_args, kw_args):` wrappers, zero hidden import-time env traps,
     zero unused scripted `tool_declare` entries / zero dangling scripted `fs.exists`).

Pipeline:
1. Canonicalizes family/sourceHash invariants (WASM binary unification + SQL distinct-query disambiguation).
2. Distills crisp, pure-English, zero-code-syntax family-shared NL specifications via free
   `thinkingmachines/Inkling-2-Mini:peft:65536:free` with incremental cache at
   `runs/wave18b-spec-to-exec-v2/spec_cache.json` (keyed strictly by `(family, canonical_source_hash)`,
   never seeing concrete runtime inputs, initial world/tables, fixtures, or outcomes).
3. Builds flat-semantic `spec_to_exec` rows with `code.load`/`code.search`/`code.list`/`context.handover`
   stripped, clean `### Pseudocode Plan` in Turn 0 `<thinking>`, and pruned scripted tools.
4. 100% live-bridge replay verifies EVERY emitted train & benchmark row.
5. 100% exact 65,536-token Inkling tokenizer preflights EVERY emitted train & benchmark row.
6. Enforces naturalness, zero-source-leakage, family-spec-invariance, fairness, and cross-corpus disjointness audits.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.adapter import TinkerAdapter
from tinker_js.runner import atomic_json, write_jsonl
from tinker_js.spec_to_exec import (
    CODE_BROWSE_TOOLS,
    DEFAULT_DISTILL_MODEL,
    _collect_used_external_ops,
    _extract_tool_declarations,
    audit_family_spec_invariance,
    audit_spec_naturalness,
    audit_spec_no_source_leakage,
    build_spec_to_exec_prompt_messages,
    build_spec_to_exec_row,
    clean_pseudocode_plan,
    extract_source_text,
    extract_spec_body_from_user_message,
    filter_spec_to_exec_tools,
    is_real_oss_row,
    is_unfair_spec_to_exec_wrapper,
    normalize_language,
    prune_scripted_tool_declarations,
    source_to_pseudocode,
    spec_hash,
)

# Reuse `_WorkerBridgePool`, `replay_verify_row`, and `distill_families_parallel` from Wave 18 builder
_W18_SPEC = importlib.util.spec_from_file_location(
    "_build_wave18_spec_to_exec",
    str(REPO_ROOT / "tools" / "build-wave18-spec-to-exec.py"),
)
assert _W18_SPEC is not None and _W18_SPEC.loader is not None
_W18_MOD = importlib.util.module_from_spec(_W18_SPEC)
_W18_SPEC.loader.exec_module(_W18_MOD)

_WorkerBridgePool = _W18_MOD._WorkerBridgePool
replay_verify_row = _W18_MOD.replay_verify_row
distill_families_parallel = _W18_MOD.distill_families_parallel


MAIN_RUNS_ROOT = REPO_ROOT / "runs"
DEFAULT_WAVE17A = MAIN_RUNS_ROOT / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot-strace.jsonl"
DEFAULT_WAVE17B = MAIN_RUNS_ROOT / "wave17b-real-io-remaining8" / "wave17b-real-io-remaining8.jsonl"
DEFAULT_RPB_V2 = MAIN_RUNS_ROOT / "real-polyglot-bench-v2" / "benchmark_full_15lang.jsonl"
DEFAULT_SEB_V1 = MAIN_RUNS_ROOT / "spec-exec-bench-v1" / "benchmark.jsonl"
DEFAULT_CORPUS_DIR = REPO_ROOT / "runs" / "wave18b-spec-to-exec-v2"
DEFAULT_BENCH_DIR = REPO_ROOT / "runs" / "spec-exec-bench-v2"

MAX_INKLING_CONTEXT_TOKENS = 65536
EXPECTED_15_POLYGLOT_LANGS: frozenset[str] = frozenset({
    "c", "cpp", "rust", "java", "zig", "haskell", "racket",
    "bash", "perl", "lua", "tcl", "awk", "jq", "sql", "wasm",
})
EXPECTED_18_ALL_LANGS: frozenset[str] = EXPECTED_15_POLYGLOT_LANGS | {"js", "ts", "py"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _norm_repo(val: str) -> str:
    s = str(val or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^https?://github\.com/", "", s)
    s = re.sub(r"^github:", "", s)
    s = re.sub(r"\.git$", "", s)
    s = s.replace("__", "/")
    return s.strip("/")


def _extract_oss_repo(row: Mapping[str, Any], *, strict_oss_key_only: bool = False) -> str:
    task = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    for d in (row.get("metadata") or {}, task.get("metadata") or {}):
        if not isinstance(d, Mapping):
            continue
        keys = ("oss_repo",) if strict_oss_key_only else ("oss_repo", "repo", "repository", "github")
        for k in keys:
            val = d.get(k)
            if isinstance(val, str) and val.strip():
                return _norm_repo(val)
    return ""


def _propagate_provenance_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Ensure OSS provenance fields from row.metadata are mirrored on task.metadata."""
    r = copy.deepcopy(row)
    task = r.setdefault("task", {})
    tmeta = task.setdefault("metadata", {})
    rmeta = r.setdefault("metadata", {})
    for key in (
        "oss_repo", "oss_url", "oss_ref", "oss_commit", "oss_license", "oss_files",
        "repo", "repository", "package", "github", "realOss", "realIo",
        "straceChronologicalCapture", "pairId", "pair_id", "pairRole", "pairSide",
        "pairKind", "tier", "wave",
    ):
        if key in rmeta and key not in tmeta:
            tmeta[key] = copy.deepcopy(rmeta[key])
        elif key in tmeta and key not in rmeta:
            rmeta[key] = copy.deepcopy(tmeta[key])
    return r


def _canonical_spec_source_hash(row: Mapping[str, Any]) -> str:
    """Return canonical source hash for family-shared spec caching.

    For WASM rows where `compact-ir` and `wat` render the exact same `wasmBase64` binary,
    key by `wasm:<sha256(wasmBase64)>` so both formats receive the byte-identical NL spec.
    """
    task = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    lang = normalize_language(row)
    if lang == "wasm" and isinstance(task.get("wasmBase64"), str) and task["wasmBase64"]:
        return "wasm:" + hashlib.sha256(task["wasmBase64"].encode("ascii")).hexdigest()
    sh = str(row.get("sourceHash") or "").strip()
    if sh:
        return sh
    src = extract_source_text(task)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def normalize_polyglot_source_rows(raw_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize Wave 17A/17B/RPBv2 rows for strict 1:1 family/sourceHash spec invariance."""
    rows = [_propagate_provenance_metadata(dict(r)) for r in raw_rows]

    # Detect SQL families that bundle multiple distinct SQL queries under one family name.
    fam_to_canon_sh: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        fam = str(r.get("family") or (r.get("task") or {}).get("family") or "")
        fam_to_canon_sh[fam].add(_canonical_spec_source_hash(r))

    normalized: list[dict[str, Any]] = []
    for r in rows:
        lang = normalize_language(r)
        if not is_real_oss_row(r):
            continue
        if is_unfair_spec_to_exec_wrapper(r):
            continue
        fam = str(r.get("family") or (r.get("task") or {}).get("family") or "")
        canon_sh = _canonical_spec_source_hash(r)
        if len(fam_to_canon_sh.get(fam, set())) > 1:
            # Genuinely distinct source programs sharing a family label (e.g. SQL DML a vs b):
            # disambiguate family so each distinct query gets its own exact NL spec!
            new_fam = f"{fam}::{canon_sh[:8]}"
            r["metadata"]["originalFamily"] = fam
            r["task"]["metadata"]["originalFamily"] = fam
            r["family"] = new_fam
            r["task"]["family"] = new_fam
        r["language"] = lang
        r["task"]["language"] = lang
        normalized.append(r)
    return normalized


def clean_seb_v1_js_ts_py_rows(raw_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract clean, fair JS/TS/Py rows from SpecExecBench v1 with zero -ut- wrappers & pruned scripted tools."""
    kept: list[dict[str, Any]] = []
    stats = Counter()
    for raw in raw_rows:
        lang = normalize_language(raw)
        if lang not in ("js", "ts", "py"):
            stats["skipped_non_jstspy"] += 1
            continue
        if not is_real_oss_row(raw):
            stats["skipped_non_oss"] += 1
            continue
        if is_unfair_spec_to_exec_wrapper(raw):
            stats["excluded_unfair_ut_or_import_trap"] += 1
            continue

        row = _propagate_provenance_metadata(dict(raw))
        task = row["task"]
        msgs = row.get("messages") or []
        orig_tools = _extract_tool_declarations(msgs)
        pruned_tools = prune_scripted_tool_declarations(orig_tools, task, msgs)
        if len(pruned_tools) != len(filter_spec_to_exec_tools(orig_tools)):
            stats["scripted_tool_declare_pruned"] += 1

        # Extract existing Inkling NL spec body from user message
        user_msg = next((m for m in msgs if m.get("role") == "user"), None)
        spec_body = extract_spec_body_from_user_message(str((user_msg or {}).get("content") or ""))
        source_text = extract_source_text(task)
        nat = audit_spec_naturalness(spec_body, source_text, language=lang)
        if not spec_body or not nat["passed"]:
            stats["needs_redistill"] += 1

        # Rebuild prompt prefix with pruned tools (removing tool_declare completely if empty!)
        new_prefix = build_spec_to_exec_prompt_messages(spec_body, task, pruned_tools)
        start_idx = 0
        for i, m in enumerate(msgs):
            if m.get("role") == "user":
                start_idx = i + 1
                break
        tail = copy.deepcopy(msgs[start_idx:])
        row["messages"] = new_prefix + tail
        row["split"] = "test"
        row["track"] = f"spec-to-exec-{lang}"
        row["metadata"]["track"] = f"spec-to-exec-{lang}"
        row["task"]["metadata"]["track"] = f"spec-to-exec-{lang}"
        row["metadata"]["specHash"] = spec_hash(spec_body)
        row["task"]["metadata"]["specHash"] = spec_hash(spec_body)
        row["metadata"]["sourceBenchmark"] = "spec-exec-bench-v1-clean-jstspy"
        kept.append(row)
        stats["kept"] += 1
    return kept, dict(stats)


def audit_scripted_tool_hygiene(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit zero `-ut-` wrappers, zero unused scripted tool declarations, and zero dangling scripted `fs.exists`."""
    ut_violations: list[str] = []
    unused_scripted_decls: list[dict[str, Any]] = []
    dangling_scripted_fs_exists: list[str] = []
    code_tool_violations: list[str] = []

    for r in rows:
        rid = str(r.get("id") or "")
        task = r.get("task") if isinstance(r.get("task"), Mapping) else {}
        msgs = r.get("messages") or []
        if is_unfair_spec_to_exec_wrapper(r):
            ut_violations.append(rid)

        decls = _extract_tool_declarations(msgs)
        decl_names = [
            str((d.get("function") if isinstance(d.get("function"), Mapping) else d).get("name") or "")
            for d in decls
        ]
        for dn in decl_names:
            if dn in CODE_BROWSE_TOOLS:
                code_tool_violations.append(f"{rid}:{dn}")

        for m in msgs:
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                    if str(fn.get("name") or "") in CODE_BROWSE_TOOLS:
                        code_tool_violations.append(f"{rid}:call:{fn.get('name')}")

        wm = str(task.get("worldMode") or "").strip().lower()
        if wm != "stateful":
            used = _collect_used_external_ops(task, msgs)
            unused = sorted(set(decl_names) - used)
            if unused:
                unused_scripted_decls.append({"id": rid, "unused": unused})
                if "fs.exists" in unused:
                    dangling_scripted_fs_exists.append(rid)

    passed = (
        len(ut_violations) == 0
        and len(unused_scripted_decls) == 0
        and len(dangling_scripted_fs_exists) == 0
        and len(code_tool_violations) == 0
    )
    return {
        "passed": passed,
        "rows_audited": len(rows),
        "ut_wrapper_count": len(ut_violations),
        "ut_violations": ut_violations[:20],
        "unused_scripted_tool_decl_count": len(unused_scripted_decls),
        "unused_scripted_tool_decls": unused_scripted_decls[:20],
        "dangling_scripted_fs_exists_count": len(dangling_scripted_fs_exists),
        "dangling_scripted_fs_exists": dangling_scripted_fs_exists[:20],
        "code_tool_violation_count": len(code_tool_violations),
        "code_tool_violations": code_tool_violations[:20],
    }


def preflight_inkling_65k(
    rows: Sequence[dict[str, Any]],
    *,
    model: str = DEFAULT_DISTILL_MODEL,
    max_context_tokens: int = MAX_INKLING_CONTEXT_TOKENS,
    adapter: TinkerAdapter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exact 65,536-token Inkling tokenizer preflight using TinkerAdapter.render_sft()."""
    if adapter is None:
        adapter = TinkerAdapter({
            "model": model,
            "max_context_tokens": max_context_tokens,
            "effort": 0.5,
        })
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    token_counts: list[int] = []
    prompt_token_counts: list[int] = []

    for r in rows:
        msgs = r.get("messages") or []
        try:
            datums = adapter.render_sft(msgs)
            if not datums:
                dropped.append({"id": r.get("id"), "reason": "empty_datums"})
                continue
            # Total tokens across the full conversation (datum.model_input length + 1 target token)
            total_toks = max(len(d.model_input.to_ints()) + 1 for d in datums)
            # Prompt tokens for Turn 0 generation prompt
            prefix = []
            for m in msgs:
                if m.get("role") in ("system", "tool_declare", "user"):
                    prefix.append(m)
                    if m.get("role") == "user":
                        break
                else:
                    break
            prompt_info = adapter.validate_prompt(prefix, max_tokens=1024)
            prompt_toks = int(prompt_info["prompt_tokens"])
            if total_toks > max_context_tokens or prompt_toks > max_context_tokens:
                dropped.append({"id": r.get("id"), "reason": "over_65k", "total_tokens": total_toks, "prompt_tokens": prompt_toks})
                continue
            r.setdefault("metadata", {})["inklingPromptTokens"] = prompt_toks
            r["metadata"]["inklingTotalTokens"] = total_toks
            r.setdefault("task", {}).setdefault("metadata", {})["inklingPromptTokens"] = prompt_toks
            r["task"]["metadata"]["inklingTotalTokens"] = total_toks
            token_counts.append(total_toks)
            prompt_token_counts.append(prompt_toks)
            kept.append(r)
        except Exception as err:
            dropped.append({"id": r.get("id"), "reason": f"render_err:{type(err).__name__}:{str(err)[:100]}"})

    summary = {
        "model": model,
        "max_context_tokens": max_context_tokens,
        "input_rows": len(rows),
        "passed_rows": len(kept),
        "dropped_rows": len(dropped),
        "pass_rate": round(len(kept) / len(rows), 4) if rows else 1.0,
        "max_total_tokens": max(token_counts) if token_counts else 0,
        "mean_total_tokens": round(sum(token_counts) / len(token_counts), 1) if token_counts else 0.0,
        "max_prompt_tokens": max(prompt_token_counts) if prompt_token_counts else 0,
        "mean_prompt_tokens": round(sum(prompt_token_counts) / len(prompt_token_counts), 1) if prompt_token_counts else 0.0,
        "dropped_samples": dropped[:10],
    }
    return kept, summary


def audit_cross_corpus_disjointness(
    bench_rows: Sequence[Mapping[str, Any]],
    wave18b_train_rows: Sequence[Mapping[str, Any]],
    *,
    runs_root: Path = MAIN_RUNS_ROOT,
) -> dict[str, Any]:
    """Audit family, sourceHash, and oss_repo overlap of SpecExecBench v2 against all training corpora."""
    def _keys(rows_iter):
        fams: set[str] = set()
        shs: set[str] = set()
        oss_repos: set[str] = set()
        for r in rows_iter:
            fam = str(r.get("family") or (r.get("task") or {}).get("family") or "").strip()
            orig_fam = str((r.get("metadata") or {}).get("originalFamily") or "").strip()
            sh = str(r.get("sourceHash") or "").strip()
            if fam:
                fams.add(fam)
            if orig_fam:
                fams.add(orig_fam)
            if sh:
                shs.add(sh)
            repo = _extract_oss_repo(r, strict_oss_key_only=True)
            if repo:
                oss_repos.add(repo)
        return fams, shs, oss_repos

    bench_all_fams, bench_all_shs, bench_all_oss_repos = _keys(bench_rows)
    bench_15_rows = [r for r in bench_rows if normalize_language(r) in EXPECTED_15_POLYGLOT_LANGS]
    b15_fams, b15_shs, b15_oss_repos = _keys(bench_15_rows)

    def _iter_jsonl_safe(path: Path):
        if not path.is_file():
            return
        with path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                s = ln.strip()
                if s:
                    yield json.loads(s)

    corpus_specs: list[tuple[str, Any, bool]] = [
        ("wave18b_train", wave18b_train_rows, True),
        ("wave17a_train", runs_root / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot-strace.jsonl", True),
        ("wave17b_train", runs_root / "wave17b-real-io-remaining8" / "wave17b-real-io-remaining8.jsonl", True),
        ("wave18_sft", runs_root / "wave18-spec-to-exec" / "sft.jsonl", True),
        ("wave18_rl", runs_root / "wave18-spec-to-exec" / "rl.jsonl", True),
        ("stage14a_sft", runs_root / "messy-v12-stage14" / "stage14a-warmstart-sft.jsonl", True),
        ("stage14b_rl", runs_root / "messy-v12-stage14" / "stage14b-rl.jsonl", True),
        ("stage13_oss_only", runs_root / "messy-v11-stage13" / "stage13-oss-only.jsonl", False),
        ("stage13_sft", runs_root / "messy-v11-stage13" / "stage13-oss-warmstart-sft.jsonl", False),
    ]

    results: dict[str, Any] = {}
    strict_zero_passed = True
    polyglot15_zero_all_passed = True

    for label, src, require_all_18_zero in corpus_specs:
        if isinstance(src, Path):
            if not src.is_file():
                results[label] = {"skipped_missing_file": str(src)}
                continue
            tfams, tshs, toss_repos = _keys(_iter_jsonl_safe(src))
        else:
            tfams, tshs, toss_repos = _keys(src)

        all18_ov = {
            "family_overlap": len(bench_all_fams & tfams),
            "source_hash_overlap": len(bench_all_shs & tshs),
            "oss_repo_overlap": len(bench_all_oss_repos & toss_repos),
        }
        p15_ov = {
            "family_overlap": len(b15_fams & tfams),
            "source_hash_overlap": len(b15_shs & tshs),
            "oss_repo_overlap": len(b15_oss_repos & toss_repos),
        }
        results[label] = {
            "all_18_langs": all18_ov,
            "polyglot_15_langs": p15_ov,
        }
        if require_all_18_zero and any(v != 0 for v in all18_ov.values()):
            strict_zero_passed = False
        if any(v != 0 for v in p15_ov.values()):
            polyglot15_zero_all_passed = False

    return {
        "passed": strict_zero_passed and polyglot15_zero_all_passed,
        "all_18_langs_disjoint_vs_stage14_wave17_wave18_wave18b": strict_zero_passed,
        "polyglot_15_langs_disjoint_vs_all_including_stage13": polyglot15_zero_all_passed,
        "by_corpus": results,
    }


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    langs = Counter(normalize_language(r) for r in rows)
    wmodes = Counter(str((r.get("task") or {}).get("worldMode") or "none") for r in rows)
    ekinds = Counter(str((r.get("task") or {}).get("executionKind") or "call") for r in rows)
    spec_sources = Counter(str((r.get("metadata") or {}).get("specSource") or "unknown") for r in rows)
    by_fam = Counter(str(r.get("family") or "") for r in rows)
    repos = {_extract_oss_repo(r) for r in rows if _extract_oss_repo(r)}
    ext_rows = sum(1 for r in rows if int((r.get("metadata") or {}).get("externalCalls") or 0) > 0)
    inkling_rows = spec_sources.get("inkling-2-mini", 0)
    return {
        "total_rows": len(rows),
        "num_languages": len(langs),
        "by_language": dict(sorted(langs.items())),
        "unique_families": len(by_fam),
        "unique_source_hashes": len({str(r.get("sourceHash") or "") for r in rows}),
        "unique_oss_repos": len(repos),
        "multi_variant_families": sum(1 for c in by_fam.values() if c >= 2),
        "counterfactual_pairs": sum(c - 1 for c in by_fam.values() if c >= 2),
        "by_world_mode": dict(sorted(wmodes.items())),
        "by_execution_kind": dict(sorted(ekinds.items())),
        "by_spec_source": dict(sorted(spec_sources.items())),
        "inkling_distilled_rate": round(inkling_rows / len(rows), 4) if rows else 0.0,
        "side_effectful_rows": ext_rows,
        "side_effect_rate": round(ext_rows / len(rows), 4) if rows else 0.0,
    }


def build_wave18b(
    *,
    wave17a_path: Path = DEFAULT_WAVE17A,
    wave17b_path: Path = DEFAULT_WAVE17B,
    rpb_v2_path: Path = DEFAULT_RPB_V2,
    seb_v1_path: Path = DEFAULT_SEB_V1,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    distill_concurrency: int = 16,
    replay_workers: int = 6,
    bridge_timeout: float = 35.0,
    skip_preflight: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    corpus_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    cache_path = corpus_dir / "spec_cache.json"

    print("[wave18b] Loading 100% real-OSS sources...", file=sys.stderr, flush=True)
    raw_w17a = _read_jsonl(wave17a_path)
    raw_w17b = _read_jsonl(wave17b_path)
    raw_rpb2 = _read_jsonl(rpb_v2_path)
    raw_seb1 = _read_jsonl(seb_v1_path)

    train_src_rows = normalize_polyglot_source_rows(raw_w17a + raw_w17b)
    bench_15_src_rows = normalize_polyglot_source_rows(raw_rpb2)
    bench_jstspy_rows, seb1_clean_stats = clean_seb_v1_js_ts_py_rows(raw_seb1)

    print(
        f"[wave18b] Normalized inputs: train_polyglot15={len(train_src_rows)} "
        f"(w17a={len(raw_w17a)}, w17b={len(raw_w17b)}), "
        f"bench_polyglot15={len(bench_15_src_rows)}, "
        f"bench_jstspy={len(bench_jstspy_rows)} (seb1_stats={seb1_clean_stats})",
        file=sys.stderr,
        flush=True,
    )

    # 1. Collect unique (family, canonical_source_hash) representatives across ALL 15-lang train + bench
    #    (plus any seb_v1 JS/TS/Py family that failed naturalness and needs fresh distillation).
    fam_reps: dict[str, dict[str, Any]] = {}

    def _register_rep(r: dict[str, Any], *, is_existing_spec: bool = False) -> str:
        fam = str(r["family"])
        canon_sh = _canonical_spec_source_hash(r)
        key = f"{fam}::{canon_sh}"
        lang = normalize_language(r)
        task = r["task"]
        # Prefer compact-ir over flat-wat as distiller representative for WASM
        existing = fam_reps.get(key)
        if existing is not None:
            if lang == "wasm" and task.get("format") == "compact-ir" and existing["task"].get("format") != "compact-ir":
                pass
            else:
                return key
        orig_tools = _extract_tool_declarations(r.get("messages") or [])
        pruned_tools = prune_scripted_tool_declarations(orig_tools, task, r.get("messages") or [])
        tool_names = [
            str((t.get("function") if isinstance(t.get("function"), dict) else t).get("name") or "")
            for t in pruned_tools
        ]
        src = extract_source_text(task)
        pc = clean_pseudocode_plan(
            source_to_pseudocode(
                src,
                language=lang,
                entry=task.get("entry"),
                declared_tools=tool_names,
                max_chars=3200,
            ),
            max_chars=3200,
        )
        fam_reps[key] = {
            "key": key,
            "family": fam,
            "sourceHash": canon_sh,
            "language": lang,
            "source": src,
            "task": task,
            "declared_tools": pruned_tools,
            "tool_names": tool_names,
            "pseudocode": pc,
            "is_existing_spec": is_existing_spec,
        }
        return key

    for r in train_src_rows + bench_15_src_rows:
        _register_rep(r, is_existing_spec=False)

    # Check if any cleaned seb_v1 JS/TS/Py row needs re-distillation (normally 0)
    jstspy_need_redistill: set[str] = set()
    for r in bench_jstspy_rows:
        user_msg = next((m for m in r["messages"] if m.get("role") == "user"), None)
        spec_body = extract_spec_body_from_user_message(str((user_msg or {}).get("content") or ""))
        lang = normalize_language(r)
        src = extract_source_text(r["task"])
        if not spec_body or not audit_spec_naturalness(spec_body, src, language=lang)["passed"]:
            k = _register_rep(r, is_existing_spec=False)
            jstspy_need_redistill.add(k)

    # 2. Parallel family-shared NL spec distillation via free Inkling-2-Mini (cached incrementally!)
    fam_items = list(fam_reps.values())
    spec_cache = distill_families_parallel(fam_items, cache_path, concurrency=distill_concurrency)

    # Retry any transient fallback once so we maximize Inkling-2-Mini coverage
    fallback_items = [
        item for item in fam_items
        if (spec_cache.get(item["key"]) or {}).get("specSource") != "inkling-2-mini"
    ]
    if fallback_items:
        print(
            f"[wave18b] Retrying {len(fallback_items)} fallback families via Inkling-2-Mini...",
            file=sys.stderr,
            flush=True,
        )
        spec_cache = distill_families_parallel(fallback_items, cache_path, concurrency=min(8, distill_concurrency))

    # 3. Build spec_to_exec rows for train (15 langs) and bench (15 langs + cleaned JS/TS/Py)
    build_skips = Counter()

    def _build_polyglot_rows(src_rows: Sequence[dict[str, Any]], *, split: str, is_bench: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for raw in src_rows:
            fam = str(raw["family"])
            canon_sh = _canonical_spec_source_hash(raw)
            key = f"{fam}::{canon_sh}"
            entry = spec_cache.get(key)
            rep = fam_reps.get(key)
            if not entry or not rep:
                build_skips["missing_spec"] += 1
                continue
            built = build_spec_to_exec_row(
                raw,
                spec_body=entry["spec"],
                pseudocode=rep["pseudocode"],
                spec_source=entry.get("specSource", "inkling-2-mini"),
                max_pseudocode_chars=3200,
                max_trace_per_turn_chars=3000,
                unwrap_handover=True,
                prune_unused_scripted_tools=True,
            )
            if built is None:
                build_skips[f"build_none:{normalize_language(raw)}"] += 1
                continue
            lang = normalize_language(built)
            built["split"] = split
            built["metadata"]["wave"] = "wave18b-spec-to-exec-v2"
            built["task"]["metadata"]["wave"] = "wave18b-spec-to-exec-v2"
            if is_bench:
                built["track"] = f"spec-to-exec-{lang}"
                built["metadata"]["track"] = f"spec-to-exec-{lang}"
                built["task"]["metadata"]["track"] = f"spec-to-exec-{lang}"
                built["metadata"]["benchmark"] = "spec-exec-bench-v2"
            out.append(built)
        return out

    train_built = _build_polyglot_rows(train_src_rows, split="train", is_bench=False)
    bench_15_built = _build_polyglot_rows(bench_15_src_rows, split="test", is_bench=True)

    # Apply any re-distilled specs to JS/TS/Py bench rows if needed
    bench_jstspy_final: list[dict[str, Any]] = []
    for r in bench_jstspy_rows:
        key = f"{r['family']}::{_canonical_spec_source_hash(r)}"
        if key in jstspy_need_redistill and key in spec_cache:
            entry = spec_cache[key]
            rep = fam_reps[key]
            rebuilt = build_spec_to_exec_row(
                r,
                spec_body=entry["spec"],
                pseudocode=rep["pseudocode"],
                spec_source=entry.get("specSource", "inkling-2-mini"),
                max_pseudocode_chars=3200,
                max_trace_per_turn_chars=3000,
                unwrap_handover=True,
                prune_unused_scripted_tools=True,
            )
            if rebuilt is not None:
                lang = normalize_language(rebuilt)
                rebuilt["split"] = "test"
                rebuilt["track"] = f"spec-to-exec-{lang}"
                rebuilt["metadata"]["track"] = f"spec-to-exec-{lang}"
                rebuilt["task"]["metadata"]["track"] = f"spec-to-exec-{lang}"
                rebuilt["metadata"]["benchmark"] = "spec-exec-bench-v2"
                bench_jstspy_final.append(rebuilt)
            else:
                build_skips["jstspy_rebuild_none"] += 1
        else:
            r["metadata"]["benchmark"] = "spec-exec-bench-v2"
            bench_jstspy_final.append(r)

    bench_built = bench_15_built + bench_jstspy_final
    print(
        f"[wave18b] Built candidates: train={len(train_built)}, bench={len(bench_built)} "
        f"(15lang={len(bench_15_built)}, jstspy={len(bench_jstspy_final)}), skips={dict(build_skips)}",
        file=sys.stderr,
        flush=True,
    )

    # 4. 100% Live-Bridge Replay Verification across ALL train + bench rows!
    all_unique: dict[str, dict[str, Any]] = {}
    for r in train_built + bench_built:
        all_unique[r["id"]] = r

    print(
        f"[wave18b] Live-bridge replay verifying {len(all_unique)} rows ({replay_workers} workers)...",
        file=sys.stderr,
        flush=True,
    )
    pool = _WorkerBridgePool(REPO_ROOT, timeout=bridge_timeout)
    replay_ok: set[str] = set()
    replay_stats = Counter()
    replay_failures: list[dict[str, str]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, replay_workers)) as ex:
            fut_map = {ex.submit(replay_verify_row, pool, r): (rid, normalize_language(r)) for rid, r in all_unique.items()}
            done_n = 0
            for fut in concurrent.futures.as_completed(fut_map):
                rid, lang = fut_map[fut]
                try:
                    ok, reason = fut.result()
                except Exception as err:
                    ok, reason = False, f"future_err:{type(err).__name__}"
                replay_stats[reason] += 1
                if ok:
                    replay_ok.add(rid)
                else:
                    replay_failures.append({"id": rid, "language": lang, "reason": reason})
                done_n += 1
                if done_n % 100 == 0 or done_n == len(all_unique):
                    print(
                        f"[wave18b] Replay verified {done_n}/{len(all_unique)} "
                        f"(ok={len(replay_ok)}, failed={done_n - len(replay_ok)})",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        pool.close_all()

    train_verified: list[dict[str, Any]] = []
    for r in train_built:
        if r["id"] in replay_ok:
            r["metadata"]["replayVerified"] = True
            r["task"]["metadata"]["replayVerified"] = True
            train_verified.append(r)

    bench_verified: list[dict[str, Any]] = []
    for r in bench_built:
        if r["id"] in replay_ok:
            r["metadata"]["replayVerified"] = True
            r["task"]["metadata"]["replayVerified"] = True
            bench_verified.append(r)

    if replay_failures:
        print(f"[wave18b] Replay failures ({len(replay_failures)}): {replay_failures[:10]}", file=sys.stderr, flush=True)

    # 5. 100% Exact 65,536-Token Inkling Preflight!
    if skip_preflight:
        train_final = train_verified
        bench_final = bench_verified
        train_preflight = {"skipped": True, "passed_rows": len(train_final)}
        bench_preflight = {"skipped": True, "passed_rows": len(bench_final)}
    else:
        print("[wave18b] Running exact 65,536-token Inkling tokenizer preflight...", file=sys.stderr, flush=True)
        preflight_adapter = TinkerAdapter({
            "model": DEFAULT_DISTILL_MODEL,
            "max_context_tokens": MAX_INKLING_CONTEXT_TOKENS,
            "effort": 0.5,
        })
        train_final, train_preflight = preflight_inkling_65k(train_verified, adapter=preflight_adapter)
        bench_final, bench_preflight = preflight_inkling_65k(bench_verified, adapter=preflight_adapter)
        print(
            f"[wave18b] Preflight 65K: train={train_preflight['passed_rows']}/{train_preflight['input_rows']} "
            f"(max={train_preflight['max_total_tokens']} tok), "
            f"bench={bench_preflight['passed_rows']}/{bench_preflight['input_rows']} "
            f"(max={bench_preflight['max_total_tokens']} tok)",
            file=sys.stderr,
            flush=True,
        )

    # 6. Full Anti-Cheat, Naturalness, Hygiene & Disjointness Audits!
    train_invariance_audit = audit_family_spec_invariance(train_final)
    bench_invariance_audit = audit_family_spec_invariance(bench_final)
    union_invariance_audit = audit_family_spec_invariance(train_final + bench_final)
    train_hygiene_audit = audit_scripted_tool_hygiene(train_final)
    bench_hygiene_audit = audit_scripted_tool_hygiene(bench_final)
    disjoint_audit = audit_cross_corpus_disjointness(bench_final, train_final)

    train_langs = {normalize_language(r) for r in train_final}
    bench_langs = {normalize_language(r) for r in bench_final}
    missing_train_langs = sorted(EXPECTED_15_POLYGLOT_LANGS - train_langs)
    missing_bench_langs = sorted(EXPECTED_18_ALL_LANGS - bench_langs)

    all_audits_passed = bool(
        train_invariance_audit["passed"]
        and bench_invariance_audit["passed"]
        and union_invariance_audit["passed"]
        and train_hygiene_audit["passed"]
        and bench_hygiene_audit["passed"]
        and disjoint_audit["passed"]
        and not missing_train_langs
        and not missing_bench_langs
    )

    if not all_audits_passed:
        raise RuntimeError(
            "Wave 18B audit FAILED!\n"
            f"  train_invariance={train_invariance_audit}\n"
            f"  bench_invariance={bench_invariance_audit}\n"
            f"  union_invariance={union_invariance_audit}\n"
            f"  train_hygiene={train_hygiene_audit}\n"
            f"  bench_hygiene={bench_hygiene_audit}\n"
            f"  disjoint={disjoint_audit}\n"
            f"  missing_train_langs={missing_train_langs}, missing_bench_langs={missing_bench_langs}"
        )

    # 7. Write JSONL outputs, manifests, and audit reports
    train_out_path = corpus_dir / "polyglot15-sft-rl.jsonl"
    bench_out_path = bench_dir / "benchmark.jsonl"
    write_jsonl(train_out_path, train_final)
    write_jsonl(bench_out_path, bench_final)

    train_summary = _summarize_rows(train_final)
    bench_summary = _summarize_rows(bench_final)

    train_manifest = {
        "schema": "wave18b-spec-to-exec-v2-manifest/v1",
        "name": "Wave 18B Stateful-World 15-Language Real-OSS spec_to_exec v2",
        "real_oss_only": True,
        "sources": {
            "wave17a": str(wave17a_path),
            "wave17b": str(wave17b_path),
        },
        "spec_distiller_model": DEFAULT_DISTILL_MODEL,
        "spec_cache": str(cache_path),
        "replay_verification_rate": 1.0,
        "replay_verified_rows": len(train_final),
        "replay_attempted_rows": len(train_built),
        "replay_pass_ratio": round(len(train_verified) / len(train_built), 4) if train_built else 1.0,
        "preflight_65k": train_preflight,
        "summary": train_summary,
        "audit_passed": all_audits_passed,
        "file": str(train_out_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    train_audit_doc = {
        "schema": "wave18b-spec-to-exec-v2-audit/v1",
        "passed": all_audits_passed,
        "family_spec_invariance": train_invariance_audit,
        "scripted_tool_hygiene": train_hygiene_audit,
        "replay_stats": dict(replay_stats),
        "replay_failures": replay_failures[:20],
        "preflight_65k": train_preflight,
    }

    bench_manifest = {
        "schema": "spec-exec-bench-v2-manifest/v1",
        "name": "SpecExecBench v2 (18 Languages)",
        "frozen": True,
        "real_oss_only": True,
        "sources": {
            "real_polyglot_bench_v2_15lang": str(rpb_v2_path),
            "spec_exec_bench_v1_clean_jstspy": str(seb_v1_path),
        },
        "seb_v1_cleaning_stats": seb1_clean_stats,
        "spec_distiller_model": DEFAULT_DISTILL_MODEL,
        "replay_verification_rate": 1.0,
        "replay_verified_rows": len(bench_final),
        "replay_attempted_rows": len(bench_built),
        "replay_pass_ratio": round(len(bench_verified) / len(bench_built), 4) if bench_built else 1.0,
        "preflight_65k": bench_preflight,
        "summary": bench_summary,
        "audit_passed": all_audits_passed,
        "task_ids": [r["id"] for r in bench_final],
        "families": sorted({str(r["family"]) for r in bench_final}),
        "source_hashes": sorted({str(r["sourceHash"]) for r in bench_final}),
        "oss_repos": sorted({_extract_oss_repo(r) for r in bench_final if _extract_oss_repo(r)}),
        "file": str(bench_out_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    bench_audit_doc = {
        "schema": "spec-exec-bench-v2-audit/v1",
        "passed": all_audits_passed,
        "family_spec_invariance": bench_invariance_audit,
        "union_invariance_with_train": union_invariance_audit,
        "scripted_tool_hygiene": bench_hygiene_audit,
        "cross_corpus_disjointness": disjoint_audit,
        "preflight_65k": bench_preflight,
    }

    atomic_json(corpus_dir / "manifest.json", train_manifest)
    atomic_json(corpus_dir / "audit.json", train_audit_doc)
    atomic_json(bench_dir / "manifest.json", bench_manifest)
    atomic_json(bench_dir / "audit.json", bench_audit_doc)

    print(
        f"\n[wave18b] COMPLETE in {time.monotonic() - t0:.1f}s!\n"
        f"  polyglot15-sft-rl.jsonl: {len(train_final)} rows across {train_summary['num_languages']} langs "
        f"(inkling={train_summary['inkling_distilled_rate']:.1%}, replay=100%)\n"
        f"  SpecExecBench v2:        {len(bench_final)} rows across {bench_summary['num_languages']} langs "
        f"(inkling={bench_summary['inkling_distilled_rate']:.1%}, replay=100%, "
        f"ut=0, dangling_fs_exists=0, unused_scripted=0)\n"
        f"  ALL AUDITS PASSED:       {all_audits_passed}",
        file=sys.stderr,
        flush=True,
    )
    return {
        "train_manifest": train_manifest,
        "train_audit": train_audit_doc,
        "bench_manifest": bench_manifest,
        "bench_audit": bench_audit_doc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Wave 18B Stateful-World 18-Language Real-OSS spec_to_exec v2 & Frozen SpecExecBench v2."
    )
    parser.add_argument("--wave17a", type=Path, default=DEFAULT_WAVE17A)
    parser.add_argument("--wave17b", type=Path, default=DEFAULT_WAVE17B)
    parser.add_argument("--rpb-v2", type=Path, default=DEFAULT_RPB_V2)
    parser.add_argument("--seb-v1", type=Path, default=DEFAULT_SEB_V1)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--distill-concurrency", type=int, default=16)
    parser.add_argument("--replay-workers", type=int, default=6)
    parser.add_argument("--bridge-timeout", type=float, default=35.0)
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    build_wave18b(
        wave17a_path=args.wave17a,
        wave17b_path=args.wave17b,
        rpb_v2_path=args.rpb_v2,
        seb_v1_path=args.seb_v1,
        corpus_dir=args.corpus_dir,
        bench_dir=args.bench_dir,
        distill_concurrency=args.distill_concurrency,
        replay_workers=args.replay_workers,
        bridge_timeout=args.bridge_timeout,
        skip_preflight=args.skip_preflight,
    )


if __name__ == "__main__":
    main()
