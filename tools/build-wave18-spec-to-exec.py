#!/usr/bin/env python3
"""Wave 18 Real-OSS `spec_to_exec` Corpus & Frozen `SpecExecBench v1` Builder.

Reads strictly real open-source rows (default:
`runs/messy-v11-stage13/stage13-oss-only.jsonl`),
excludes any authored/synthetic rows, translates real-OSS ASTs into structured
pseudocode, derives ONE shared NL behavioral specification per `(family, sourceHash)`
(anti-cheat invariant!), builds flat-semantic `spec_to_exec` rows, and **100% live
replay-verifies** every emitted SFT, RL, and frozen `SpecExecBench v1` row through
the live JS/Python/Multilang execution bridges.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.runner import Bridge, BridgeError, _step_action, atomic_json, write_jsonl
from tinker_js.spec_to_exec import (
    audit_family_spec_invariance,
    audit_spec_naturalness,
    batch_js_ts_ast_to_pseudocode,
    build_spec_to_exec_row,
    clean_pseudocode_plan,
    distill_nl_spec_with_inkling,
    extract_nl_spec_deterministic,
    extract_real_docstrings,
    extract_source_text,
    extract_spec_body_from_user_message,
    filter_spec_to_exec_tools,
    get_shared_inkling_adapter,
    is_real_oss_row,
    normalize_language,
    polyglot_to_pseudocode,
    python_ast_to_pseudocode,
    source_to_pseudocode,
    _extract_tool_declarations,
)


DEFAULT_INPUT = REPO_ROOT / "runs" / "messy-v11-stage13" / "stage13-oss-only.jsonl"
DEFAULT_CORPUS_DIR = REPO_ROOT / "runs" / "wave18-spec-to-exec"
DEFAULT_BENCH_DIR = REPO_ROOT / "runs" / "spec-exec-bench-v1"


def _estimate_row_tokens(row: dict[str, Any]) -> int:
    """Conservative token upper bound (~chars / 3) for preflight context budget checks."""
    msgs = row.get("messages") or []
    chars = len(json.dumps(msgs, ensure_ascii=False, separators=(",", ":")))
    return (chars + 2) // 3


def _is_handover_row(row: dict[str, Any]) -> bool:
    msgs = row.get("messages") or []
    seen_user = False
    for m in msgs:
        role = m.get("role")
        if role == "user":
            if seen_user:
                return True
            seen_user = True
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                if fn.get("name") == "context.handover":
                    return True
    return False


def _ext_call_count(row: dict[str, Any]) -> int:
    meta = {**(row.get("task", {}).get("metadata") or {}), **(row.get("metadata") or {})}
    raw = meta.get("externalCalls")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    calls = (row.get("task", {}).get("fixture") or {}).get("calls")
    return len(calls) if isinstance(calls, list) else 0


class _WorkerBridgePool:
    """Thread-local Bridge manager with automatic restart on worker timeout/crash."""

    def __init__(self, repo: Path, timeout: float = 30.0):
        self.repo = repo
        self.timeout = timeout
        self._local = threading.local()
        self._all_bridges: list[Bridge] = []
        self._lock = threading.Lock()

    def get(self) -> Bridge:
        br = getattr(self._local, "bridge", None)
        if br is None:
            br = Bridge(self.repo, timeout=self.timeout)
            self._local.bridge = br
            with self._lock:
                self._all_bridges.append(br)
        return br

    def reset_current(self) -> None:
        br = getattr(self._local, "bridge", None)
        if br is not None:
            try:
                br.close()
            except Exception:
                pass
            self._local.bridge = None

    def close_all(self) -> None:
        with self._lock:
            for br in self._all_bridges:
                try:
                    br.close()
                except Exception:
                    pass
            self._all_bridges.clear()


def replay_verify_row(pool: _WorkerBridgePool, row: dict[str, Any]) -> tuple[bool, str]:
    """Replay a `spec_to_exec` row's assistant turns through the live bridge & flat semantic verifier."""
    bridge = pool.get()
    task = row["task"]
    messages = row["messages"]
    session_id = None
    try:
        started = bridge.request("start", task=task)
        session_id = started["sessionId"]
        done = False
        grade: dict[str, Any] = {}
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            action = _step_action(msg)
            resp = bridge.request("step", sessionId=session_id, action=action, generatedTokens=0)
            if resp.get("done"):
                done = True
                grade = resp.get("grade") or bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
                break
        if not done:
            grade = bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
            return False, f"incomplete:{grade.get('failureCategory') or grade.get('reason') or 'not-done'}"
        if bool(grade.get("success")):
            return True, "ok"
        return False, f"grade_fail:{grade.get('failureCategory') or grade.get('reason') or 'unknown'}"
    except BridgeError as err:
        pool.reset_current()
        return False, f"bridge_error:{str(err)[:120]}"
    except Exception as err:
        return False, f"error:{type(err).__name__}:{str(err)[:120]}"
    finally:
        if session_id is not None:
            try:
                pool.get().request("close", sessionId=session_id)
            except Exception:
                pool.reset_current()


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    langs = Counter(normalize_language(r) for r in rows)
    splits = Counter(str(r.get("split") or "unassigned") for r in rows)
    ext_rows = sum(1 for r in rows if int((r.get("metadata") or {}).get("externalCalls") or 0) > 0)
    doc_rows = sum(1 for r in rows if bool((r.get("metadata") or {}).get("hasDocstring")))
    doc_ext_rows = sum(
        1 for r in rows
        if bool((r.get("metadata") or {}).get("hasDocstring"))
        and int((r.get("metadata") or {}).get("externalCalls") or 0) > 0
    )
    cli_rows = sum(1 for r in rows if (r.get("task") or {}).get("executionKind") == "cli")
    stateful_rows = sum(1 for r in rows if (r.get("task") or {}).get("worldMode") == "stateful")
    by_fam = Counter(str(r.get("family") or "") for r in rows)
    multi_fams = sum(1 for c in by_fam.values() if c >= 2)
    cf_pairs = sum(c - 1 for c in by_fam.values() if c >= 2)
    est_tokens = [_estimate_row_tokens(r) for r in rows]
    spec_sources = Counter(str((r.get("metadata") or {}).get("specSource") or "unknown") for r in rows)
    inkling_rows = spec_sources.get("inkling-2-mini", 0)
    return {
        "total_rows": len(rows),
        "unique_families": len(by_fam),
        "unique_source_hashes": len({str(r.get("sourceHash") or "") for r in rows}),
        "multi_variant_families": multi_fams,
        "counterfactual_pairs": cf_pairs,
        "by_language": dict(sorted(langs.items())),
        "by_split": dict(sorted(splits.items())),
        "by_spec_source": dict(sorted(spec_sources.items())),
        "inkling_distilled_rate": round(inkling_rows / len(rows), 4) if rows else 0.0,
        "side_effectful_rows": ext_rows,
        "side_effect_rate": round(ext_rows / len(rows), 4) if rows else 0.0,
        "docstring_rows": doc_rows,
        "docstring_rate": round(doc_rows / len(rows), 4) if rows else 0.0,
        "docstring_and_side_effect_rows": doc_ext_rows,
        "cli_rows": cli_rows,
        "stateful_world_rows": stateful_rows,
        "max_estimated_tokens": max(est_tokens) if est_tokens else 0,
        "mean_estimated_tokens": round(sum(est_tokens) / len(est_tokens), 1) if est_tokens else 0.0,
    }


def distill_families_parallel(
    family_items: list[dict[str, Any]],
    cache_path: Path,
    *,
    concurrency: int = 16,
) -> dict[str, dict[str, str]]:
    """Fault-tolerantly distill ONE crisp NL spec per `(family, sourceHash)` via Inkling-2-Mini.

    Saves incrementally to `cache_path` (default `runs/wave18-spec-to-exec/spec_cache.json`) so
    interrupted runs resume cleanly with zero wasted calls.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    spec_cache: dict[str, dict[str, str]] = {}
    if cache_path.is_file():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                spec_cache = raw
        except Exception:
            spec_cache = {}

    pending: list[dict[str, Any]] = []
    reused = 0
    for item in family_items:
        key = f"{item['family']}::{item['sourceHash']}"
        cached = spec_cache.get(key)
        if (
            isinstance(cached, dict)
            and cached.get("specSource") == "inkling-2-mini"
            and cached.get("spec")
            and audit_spec_naturalness(cached["spec"], item["source"], language=item["language"])["passed"]
        ):
            reused += 1
        else:
            pending.append(item)

    print(
        f"[wave18-distill] {len(family_items)} total families: {reused} valid cached Inkling specs, "
        f"{len(pending)} to distill via Inkling-2-Mini (concurrency={concurrency})...",
        file=sys.stderr,
        flush=True,
    )
    if not pending:
        return spec_cache

    adapter = get_shared_inkling_adapter()
    lock = threading.Lock()
    done_count = 0
    inkling_ok = 0
    fallback_count = 0
    t_start = time.monotonic()

    def _distill_one(item: dict[str, Any]) -> tuple[str, str, str]:
        key = f"{item['family']}::{item['sourceHash']}"
        spec, src = distill_nl_spec_with_inkling(
            item["task"],
            item["declared_tools"],
            family=item["family"],
            source_hash=item["sourceHash"],
            language=item["language"],
            pseudocode=item.get("pseudocode"),
            adapter=adapter,
            cache=None,
            max_attempts=3,
        )
        return key, spec, src

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [ex.submit(_distill_one, item) for item in pending]
        for fut in concurrent.futures.as_completed(futs):
            try:
                key, spec, src = fut.result()
            except Exception as err:
                print(f"[wave18-distill] warning: worker error: {err}", file=sys.stderr, flush=True)
                continue
            with lock:
                spec_cache[key] = {"spec": spec, "specSource": src}
                done_count += 1
                if src == "inkling-2-mini":
                    inkling_ok += 1
                else:
                    fallback_count += 1
                if done_count % 20 == 0 or done_count == len(pending):
                    atomic_json(cache_path, spec_cache)
                    rate = done_count / max(0.1, time.monotonic() - t_start)
                    print(
                        f"[wave18-distill] {done_count}/{len(pending)} done "
                        f"(inkling={inkling_ok}, fallback={fallback_count}, {rate:.2f} fam/s, "
                        f"{time.monotonic() - t_start:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
    atomic_json(cache_path, spec_cache)
    return spec_cache


def _apply_spec_and_clean_pseudocode_to_row(
    row: dict[str, Any],
    spec_body: str,
    spec_source: str,
    cleaned_pseudocode: str,
) -> dict[str, Any]:
    """Update an existing `spec_to_exec` row's user NL spec + Turn 0 cleaned pseudocode while preserving live turns."""
    from tinker_js.spec_to_exec import build_spec_to_exec_user_prompt, spec_hash

    updated = json.loads(json.dumps(row))
    msgs = updated["messages"]
    for m in msgs:
        if m.get("role") == "user":
            m["content"] = build_spec_to_exec_user_prompt(spec_body, updated["task"])
            break

    # Clean Turn 0 thinking's ### Pseudocode Plan section while keeping ### Execution verbatim
    for m in msgs:
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            for part in m["content"]:
                if isinstance(part, dict) and part.get("type") == "thinking":
                    old_think = str(part.get("thinking") or "")
                    exec_tail = ""
                    if "### Execution" in old_think:
                        exec_tail = "\n\n### Execution" + old_think.split("### Execution", 1)[1]
                    part["thinking"] = f"### Pseudocode Plan\n{cleaned_pseudocode}{exec_tail}"
                    break
            break

    digest = spec_hash(spec_body)
    meta_updates = {
        "specHash": digest,
        "specSource": spec_source,
        "specChars": len(spec_body),
        "pseudocodeChars": len(cleaned_pseudocode),
    }
    updated["metadata"].update(meta_updates)
    updated["task"]["metadata"].update(meta_updates)
    return updated


def upgrade_existing_datasets_with_inkling(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    distill_concurrency: int = 16,
    replay_workers: int = 6,
    bridge_timeout: float = 25.0,
) -> dict[str, Any]:
    """Upgrade all existing families in sft.jsonl, rl.jsonl, and SpecExecBench v1 to crisp Inkling-2-Mini NL specs."""
    t0 = time.monotonic()
    sft_path = corpus_dir / "sft.jsonl"
    rl_path = corpus_dir / "rl.jsonl"
    bench_path = bench_dir / "benchmark.jsonl"
    cache_path = corpus_dir / "spec_cache.json"

    sft_rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rl_rows = [json.loads(ln) for ln in rl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bench_rows = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Collect unique (family, sourceHash) representatives across ALL 3 files
    fam_reps: dict[str, dict[str, Any]] = {}
    for row in bench_rows + rl_rows + sft_rows:
        key = f"{row['family']}::{row['sourceHash']}"
        if key not in fam_reps:
            tools = filter_spec_to_exec_tools(_extract_tool_declarations(row.get("messages") or []))
            tool_names = [
                str((t.get("function") if isinstance(t.get("function"), dict) else t).get("name") or "")
                for t in tools
            ]
            lang = normalize_language(row)
            src = extract_source_text(row["task"])
            fam_reps[key] = {
                "key": key,
                "family": row["family"],
                "sourceHash": row["sourceHash"],
                "language": lang,
                "source": src,
                "task": row["task"],
                "declared_tools": tools,
                "tool_names": tool_names,
            }

    fam_list = list(fam_reps.values())

    # Batch-translate & clean pseudocode once per unique (family, sourceHash)
    js_ts_items: list[dict[str, Any]] = []
    js_ts_keys: list[str] = []
    for item in fam_list:
        lang = item["language"]
        if lang in ("js", "ts", "jsx", "tsx"):
            js_ts_keys.append(item["key"])
            js_ts_items.append({
                "source": item["source"],
                "language": lang,
                "entry": item["task"].get("entry"),
                "declaredTools": item["tool_names"],
                "maxChars": 3200,
            })
        elif lang == "py":
            item["pseudocode"] = clean_pseudocode_plan(
                python_ast_to_pseudocode(
                    item["source"],
                    entry=item["task"].get("entry"),
                    declared_tools=item["tool_names"],
                    max_chars=3200,
                ),
                max_chars=3200,
            )
        else:
            item["pseudocode"] = clean_pseudocode_plan(
                polyglot_to_pseudocode(
                    item["source"],
                    language=lang,
                    entry=item["task"].get("entry"),
                    declared_tools=item["tool_names"],
                    max_chars=3200,
                ),
                max_chars=3200,
            )

    if js_ts_items:
        raw_pcs = batch_js_ts_ast_to_pseudocode(js_ts_items)
        for key, raw_pc in zip(js_ts_keys, raw_pcs):
            fam_reps[key]["pseudocode"] = clean_pseudocode_plan(raw_pc, max_chars=3200)

    # Parallel family-shared Inkling-2-Mini distillation with fault-tolerant incremental cache
    spec_cache = distill_families_parallel(fam_list, cache_path, concurrency=distill_concurrency)

    def _upgrade_list(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            key = f"{r['family']}::{r['sourceHash']}"
            entry = spec_cache[key]
            pc = fam_reps[key]["pseudocode"]
            out.append(_apply_spec_and_clean_pseudocode_to_row(r, entry["spec"], entry["specSource"], pc))
        return out

    new_sft = _upgrade_list(sft_rows)
    new_rl = _upgrade_list(rl_rows)
    new_bench = _upgrade_list(bench_rows)

    # 100% live replay verification on all unique row IDs across bench + rl + sft
    unique_rows: dict[str, dict[str, Any]] = {}
    for r in new_bench + new_rl + new_sft:
        unique_rows[r["id"]] = r

    print(
        f"[wave18-upgrade] Running 100% live replay verification across {len(unique_rows)} unique rows "
        f"({replay_workers} persistent bridge workers)...",
        file=sys.stderr,
        flush=True,
    )
    pool = _WorkerBridgePool(REPO_ROOT, timeout=bridge_timeout)
    replay_ok: set[str] = set()
    replay_stats = Counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=replay_workers) as ex:
            fut_map = {ex.submit(replay_verify_row, pool, r): rid for rid, r in unique_rows.items()}
            done_n = 0
            for fut in concurrent.futures.as_completed(fut_map):
                rid = fut_map[fut]
                try:
                    ok, reason = fut.result()
                except Exception as err:
                    ok, reason = False, f"future_err:{type(err).__name__}"
                replay_stats[reason] += 1
                if ok:
                    replay_ok.add(rid)
                done_n += 1
                if done_n % 200 == 0 or done_n == len(unique_rows):
                    print(
                        f"[wave18-upgrade] Replay verified {done_n}/{len(unique_rows)} "
                        f"(ok={len(replay_ok)}, failed={done_n - len(replay_ok)})",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        pool.close_all()

    new_sft = [r for r in new_sft if r["id"] in replay_ok]
    new_rl = [r for r in new_rl if r["id"] in replay_ok]
    new_bench = [r for r in new_bench if r["id"] in replay_ok]
    rl_train_rows = [r for r in new_rl if r.get("split") == "train"]
    val_rows = [r for r in new_rl if r.get("split") == "validation"]

    # Full Zero-Leakage + Family-Spec-Invariance + NL-Spec Naturalness Audit!
    sft_audit = audit_family_spec_invariance(new_sft)
    rl_audit = audit_family_spec_invariance(new_rl)
    bench_audit = audit_family_spec_invariance(new_bench)
    union_audit = audit_family_spec_invariance(new_sft + new_rl + new_bench)

    bench_fams = {r["family"] for r in new_bench}
    bench_hashes = {r["sourceHash"] for r in new_bench}
    sft_fams = {r["family"] for r in new_sft}
    sft_hashes = {r["sourceHash"] for r in new_sft}
    rl_train_fams = {r["family"] for r in rl_train_rows}
    rl_train_hashes = {r["sourceHash"] for r in rl_train_rows}
    rl_val_fams = {r["family"] for r in val_rows}
    rl_val_hashes = {r["sourceHash"] for r in val_rows}

    disjoint_audit = {
        "bench_vs_sft_family_overlap": len(bench_fams & sft_fams),
        "bench_vs_sft_source_hash_overlap": len(bench_hashes & sft_hashes),
        "bench_vs_rl_family_overlap": len(bench_fams & (rl_train_fams | rl_val_fams)),
        "bench_vs_rl_source_hash_overlap": len(bench_hashes & (rl_train_hashes | rl_val_hashes)),
        "rl_train_vs_val_family_overlap": len(rl_train_fams & rl_val_fams),
        "rl_train_vs_val_source_hash_overlap": len(rl_train_hashes & rl_val_hashes),
        "sft_vs_val_family_overlap": len(sft_fams & rl_val_fams),
        "sft_vs_val_source_hash_overlap": len(sft_hashes & rl_val_hashes),
    }
    disjoint_audit["passed"] = all(v == 0 for v in disjoint_audit.values())

    zero_leakage_passed = bool(
        sft_audit["passed"]
        and rl_audit["passed"]
        and bench_audit["passed"]
        and union_audit["passed"]
        and disjoint_audit["passed"]
    )
    if not zero_leakage_passed:
        raise RuntimeError(
            f"Wave 18 upgrade audit FAILED! disjoint={disjoint_audit}, union={union_audit}"
        )

    write_jsonl(sft_path, new_sft)
    write_jsonl(rl_path, new_rl)
    write_jsonl(bench_path, new_bench)

    prev_corpus_manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8")) if (corpus_dir / "manifest.json").is_file() else {}
    corpus_manifest = {
        "schema": "wave18-spec-to-exec-manifest/v1",
        "source_corpus": prev_corpus_manifest.get("source_corpus", str(DEFAULT_INPUT)),
        "real_oss_only": True,
        "excluded_non_oss_rows": prev_corpus_manifest.get("excluded_non_oss_rows", 220),
        "excluded_handover_rows": prev_corpus_manifest.get("excluded_handover_rows", 172),
        "spec_distiller_model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "spec_cache": str(cache_path),
        "replay_verification_rate": 1.0,
        "replay_verified_counts": {
            "sft": len(new_sft),
            "rl": len(new_rl),
            "rl_train": len(rl_train_rows),
            "rl_validation": len(val_rows),
        },
        "replay_stats": dict(replay_stats),
        "sft": _summarize_rows(new_sft),
        "rl": _summarize_rows(new_rl),
        "rl_train": _summarize_rows(rl_train_rows),
        "rl_validation": _summarize_rows(val_rows),
        "anti_cheat_audit": {
            "passed": zero_leakage_passed,
            "sft": sft_audit,
            "rl": rl_audit,
            "disjoint": disjoint_audit,
        },
        "files": {
            "sft": str(sft_path),
            "rl": str(rl_path),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    bench_manifest = {
        "schema": "spec-exec-bench-v1-manifest/v1",
        "name": "SpecExecBench v1",
        "frozen": True,
        "real_oss_only": True,
        "source_corpus": prev_corpus_manifest.get("source_corpus", str(DEFAULT_INPUT)),
        "spec_distiller_model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "replay_verification_rate": 1.0,
        "replay_verified_rows": len(new_bench),
        "summary": _summarize_rows(new_bench),
        "anti_cheat_audit": {
            "passed": zero_leakage_passed,
            "benchmark": bench_audit,
            "disjoint_vs_train_val": disjoint_audit,
        },
        "task_ids": [r["id"] for r in new_bench],
        "families": sorted(bench_fams),
        "source_hashes": sorted(bench_hashes),
        "file": str(bench_path),
    }
    atomic_json(corpus_dir / "manifest.json", corpus_manifest)
    atomic_json(bench_dir / "manifest.json", bench_manifest)

    print(
        f"[wave18-upgrade] COMPLETE in {time.monotonic() - t0:.1f}s!\n"
        f"  sft.jsonl:     {len(new_sft)} rows (inkling={corpus_manifest['sft']['inkling_distilled_rate']:.1%})\n"
        f"  rl.jsonl:      {len(new_rl)} rows (train={len(rl_train_rows)}, val={len(val_rows)}, inkling={corpus_manifest['rl']['inkling_distilled_rate']:.1%})\n"
        f"  SpecExecBench: {len(new_bench)} rows (inkling={bench_manifest['summary']['inkling_distilled_rate']:.1%})\n"
        f"  Naturalness + Zero-Leakage + Family-Invariance audit: PASSED={zero_leakage_passed}",
        file=sys.stderr,
        flush=True,
    )
    return {"corpus_manifest": corpus_manifest, "bench_manifest": bench_manifest}


def build_wave18(
    *,
    input_path: Path = DEFAULT_INPUT,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    bench_dir: Path = DEFAULT_BENCH_DIR,
    target_bench: int = 84,
    target_val: int = 140,
    target_rl_train: int = 1080,
    target_sft: int = 920,
    max_tokens_preflight: int = 48000,
    workers: int = 4,
    seed: int = 1801,
    use_inkling: bool = False,
    bridge_timeout: float = 25.0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & filter strictly real-OSS rows into 1:1 (family, sourceHash) groups
    print(f"[wave18] Scanning real-OSS source corpus: {input_path}", file=sys.stderr, flush=True)
    raw_total = 0
    real_kept = 0
    excluded_non_oss = 0
    excluded_handover = 0
    by_fam_sh: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw_total += 1
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not is_real_oss_row(row):
                excluded_non_oss += 1
                continue
            if _is_handover_row(row):
                excluded_handover += 1
                continue
            fam = str(row.get("family") or (row.get("task") or {}).get("family") or "").strip()
            sh = str(row.get("sourceHash") or "").strip()
            if not fam or not sh:
                continue
            real_kept += 1
            by_fam_sh[(fam, sh)].append(row)

    # Enforce strict 1:1 (family <-> sourceHash) so EVERY pair sharing family OR sourceHash
    # shares the exact same underlying code & byte-identical NL spec body!
    best_per_fam: dict[str, tuple[tuple[int, int, int, str], str, list[dict[str, Any]]]] = {}
    for (fam, sh), rows in by_fam_sh.items():
        non_mut = sum(1 for r in rows if not str(r.get("id", "")).endswith("-mut"))
        ext_n = sum(1 for r in rows if _ext_call_count(r) > 0)
        score = (ext_n > 0, len(rows), non_mut, sh)
        if fam not in best_per_fam or score > best_per_fam[fam][0]:
            best_per_fam[fam] = (score, sh, rows)

    best_per_sh: dict[str, tuple[tuple[int, int, int, str], str, list[dict[str, Any]]]] = {}
    for fam, (score, sh, rows) in best_per_fam.items():
        if sh not in best_per_sh or score > best_per_sh[sh][0]:
            best_per_sh[sh] = (score, fam, rows)

    print(
        f"[wave18] Loaded {raw_total} rows -> {real_kept} strictly real-OSS non-handover rows "
        f"(excluded non-OSS={excluded_non_oss}, handover={excluded_handover}) -> "
        f"{len(best_per_sh)} clean 1:1 (family, sourceHash) groups.",
        file=sys.stderr,
        flush=True,
    )

    # 2. Score & prioritize families so we focus compute on highest-value real-OSS families
    family_entries: list[dict[str, Any]] = []
    for sh, (_sc, fam, rows) in best_per_sh.items():
        rep = rows[0]
        lang = normalize_language(rep)
        src = extract_source_text(rep["task"])
        if not src.strip():
            continue
        # Cap giant single-family row explosions to at most 4 diverse variants per family
        # so corpus stays diverse across many OSS repos while preserving counterfactual pairs!
        sorted_rows = sorted(
            rows,
            key=lambda r: (-_ext_call_count(r), str(r.get("id") or "")),
        )
        capped_rows = sorted_rows[:4]
        has_doc = bool(extract_real_docstrings(src, language=lang, entry=rep["task"].get("entry")))
        ext_count = sum(1 for r in capped_rows if _ext_call_count(r) > 0)
        has_ext = ext_count > 0
        is_multi = len(capped_rows) >= 2
        is_compiled = lang in ("c", "cpp", "java", "rust")
        is_ts = lang == "ts"
        is_stateful = any((r.get("task") or {}).get("worldMode") == "stateful" for r in capped_rows)

        # Deterministic tie-breaker per family
        tie = int(hashlib.sha256(f"{seed}:{fam}".encode()).hexdigest()[:8], 16)
        priority = (
            1 if (has_doc and has_ext and is_multi) else 0,
            1 if (has_doc and has_ext) else 0,
            1 if (is_compiled and has_ext) else 0,
            1 if (has_ext and is_multi) else 0,
            1 if is_stateful else 0,
            1 if has_ext else 0,
            1 if is_compiled else 0,
            1 if (has_doc and is_multi) else 0,
            1 if has_doc else 0,
            1 if is_ts else 0,
            1 if is_multi else 0,
            -tie,
        )
        family_entries.append({
            "family": fam,
            "sourceHash": sh,
            "language": lang,
            "source": src,
            "rows": capped_rows,
            "has_doc": has_doc,
            "has_ext": has_ext,
            "ext_count": ext_count,
            "is_multi": is_multi,
            "is_compiled": is_compiled,
            "priority": priority,
        })

    family_entries.sort(key=lambda e: e["priority"], reverse=True)

    # Select a generous pool of top families (~2x needed rows) to allow for preflight & replay filtering
    desired_pool_rows = int((target_bench + target_val + target_rl_train) * 1.8) + 250
    selected_fams: list[dict[str, Any]] = []
    pool_rows = 0
    # Always include all compiled language families first so they are represented
    compiled_fams = [e for e in family_entries if e["is_compiled"]]
    other_fams = [e for e in family_entries if not e["is_compiled"]]
    for e in compiled_fams:
        selected_fams.append(e)
        pool_rows += len(e["rows"])
    for e in other_fams:
        if pool_rows >= desired_pool_rows:
            break
        selected_fams.append(e)
        pool_rows += len(e["rows"])

    print(
        f"[wave18] Prioritized {len(selected_fams)} families ({pool_rows} candidate rows) for AST->pseudocode & spec build.",
        file=sys.stderr,
        flush=True,
    )

    # 3. Batch-translate AST -> Structured Pseudocode once per unique (family, sourceHash)
    js_ts_indices: list[int] = []
    js_ts_reqs: list[dict[str, Any]] = []
    for idx, entry in enumerate(selected_fams):
        rep = entry["rows"][0]
        tools = filter_spec_to_exec_tools(_extract_tool_declarations(rep.get("messages") or []))
        tool_names = [
            str((t.get("function") if isinstance(t.get("function"), dict) else t).get("name") or "")
            for t in tools
        ]
        entry["declared_tools"] = tools
        entry["tool_names"] = tool_names
        lang = entry["language"]
        if lang in ("js", "ts", "jsx", "tsx"):
            js_ts_indices.append(idx)
            js_ts_reqs.append({
                "source": entry["source"],
                "language": lang,
                "entry": rep["task"].get("entry"),
                "declaredTools": tool_names,
                "maxChars": 3200,
            })
        elif lang == "py":
            entry["pseudocode"] = python_ast_to_pseudocode(
                entry["source"],
                entry=rep["task"].get("entry"),
                declared_tools=tool_names,
                max_chars=3200,
            )
        else:
            entry["pseudocode"] = polyglot_to_pseudocode(
                entry["source"],
                language=lang,
                entry=rep["task"].get("entry"),
                declared_tools=tool_names,
                max_chars=3200,
            )

    if js_ts_reqs:
        print(f"[wave18] Batch-translating {len(js_ts_reqs)} JS/TS ASTs via acorn/typescript...", file=sys.stderr, flush=True)
        js_ts_pcs = batch_js_ts_ast_to_pseudocode(js_ts_reqs)
        for idx, pc in zip(js_ts_indices, js_ts_pcs):
            selected_fams[idx]["pseudocode"] = pc

    # 4. Compute ONE shared NL spec body per (family, sourceHash) & build candidate rows
    spec_cache_path = corpus_dir / "spec-cache.json"
    spec_cache: dict[str, dict[str, str]] = {}
    if use_inkling and spec_cache_path.is_file():
        try:
            spec_cache = json.loads(spec_cache_path.read_text(encoding="utf-8"))
        except Exception:
            spec_cache = {}

    built_families: list[dict[str, Any]] = []
    build_skips = Counter()

    for entry in selected_fams:
        rep = entry["rows"][0]
        if use_inkling:
            spec_body, spec_source = distill_nl_spec_with_inkling(
                rep["task"],
                entry["declared_tools"],
                family=entry["family"],
                source_hash=entry["sourceHash"],
                language=entry["language"],
                pseudocode=entry["pseudocode"],
                cache=spec_cache,
            )
        else:
            spec_body = extract_nl_spec_deterministic(
                rep["task"],
                entry["declared_tools"],
                language=entry["language"],
                pseudocode=entry["pseudocode"],
            )
            spec_source = "deterministic"

        built_rows: list[dict[str, Any]] = []
        for raw_row in entry["rows"]:
            try:
                built = build_spec_to_exec_row(
                    raw_row,
                    spec_body=spec_body,
                    pseudocode=entry["pseudocode"],
                    spec_source=spec_source,
                    max_pseudocode_chars=3200,
                    max_trace_per_turn_chars=3000,
                )
            except Exception:
                build_skips["build_exception"] += 1
                continue
            if built is None:
                build_skips["filtered_or_cyclic_or_leak"] += 1
                continue
            if _estimate_row_tokens(built) > max_tokens_preflight:
                build_skips["over_token_budget"] += 1
                continue
            built_rows.append(built)

        if built_rows:
            built_families.append({
                **entry,
                "spec_body": spec_body,
                "spec_source": spec_source,
                "built_rows": built_rows,
            })

    if use_inkling and spec_cache:
        atomic_json(spec_cache_path, spec_cache)

    total_built = sum(len(f["built_rows"]) for f in built_families)
    print(
        f"[wave18] Built {total_built} preflight-clean candidate rows across {len(built_families)} families "
        f"(skips={dict(build_skips)}). Starting 100% live replay verification ({workers} workers)...",
        file=sys.stderr,
        flush=True,
    )

    # 5. Live Replay Verification across JS, TS, Python, and Compiled Language bridges!
    # Allocate families into candidate pools BEFORE replay? Even better: replay families in priority order
    # until we have comfortably met ALL quotas (bench, val, rl_train, sft) with 100% replay-verified rows!
    needed_total = target_bench + target_val + target_rl_train
    pool = _WorkerBridgePool(REPO_ROOT, timeout=bridge_timeout)
    verified_families: list[dict[str, Any]] = []
    replay_stats = Counter()
    verified_row_count = 0

    try:
        # Process families in chunks of 32 on one persistent thread pool so thread-local Bridges are reused!
        chunk_size = 32
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for start in range(0, len(built_families), chunk_size):
                chunk = built_families[start : start + chunk_size]
                if verified_row_count >= int(needed_total * 1.15) and not any(f["is_compiled"] for f in chunk):
                    break
                flat_jobs: list[tuple[int, dict[str, Any]]] = []
                for local_i, fam_entry in enumerate(chunk):
                    for r in fam_entry["built_rows"]:
                        flat_jobs.append((local_i, r))

                fam_verified_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
                fut_map = {
                    ex.submit(replay_verify_row, pool, row): (local_i, row)
                    for local_i, row in flat_jobs
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    local_i, row = fut_map[fut]
                    try:
                        ok, reason = fut.result()
                    except Exception as err:
                        ok, reason = False, f"future_err:{type(err).__name__}"
                    replay_stats[reason] += 1
                    if ok:
                        row["metadata"]["replayVerified"] = True
                        row["task"]["metadata"]["replayVerified"] = True
                        fam_verified_map[local_i].append(row)

                for local_i, fam_entry in enumerate(chunk):
                    v_rows = fam_verified_map.get(local_i, [])
                    if v_rows:
                        v_rows.sort(key=lambda r: str(r["id"]))
                        verified_families.append({
                            **fam_entry,
                            "verified_rows": v_rows,
                            "verified_ext": sum(1 for r in v_rows if int(r["metadata"].get("externalCalls") or 0) > 0),
                        })
                        verified_row_count += len(v_rows)

                if (start // chunk_size) % 4 == 0 or verified_row_count >= needed_total:
                    print(
                        f"[wave18] Replay progress: {verified_row_count}/{needed_total} verified rows "
                        f"({len(verified_families)} families, ok={replay_stats['ok']}, "
                        f"failed={sum(v for k, v in replay_stats.items() if k != 'ok')}, "
                        f"{time.monotonic() - t0:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        pool.close_all()

    print(
        f"[wave18] Replay verification complete: {verified_row_count} verified rows across "
        f"{len(verified_families)} families. Top reasons: {replay_stats.most_common(8)}",
        file=sys.stderr,
        flush=True,
    )

    # 6. Strictly Disjoint Family Partitioning:
    #    A) Frozen SpecExecBench v1 (test): >= 60 rows (target 84), stratified across JS/TS/Py/Compiled,
    #       >= 65% side-effectful, plenty of counterfactual pairs!
    #    B) Validation split of rl.jsonl: >= 120 rows (target 140), disjoint families & sourceHashes.
    #    C) Train split of rl.jsonl: >= 1,000 rows (target 1080+).
    #    D) sft.jsonl: >= 800 rows (target 920+) drawn strictly from train families!
    used_families: set[str] = set()
    used_source_hashes: set[str] = set()

    def _can_take(fe: dict[str, Any]) -> bool:
        return fe["family"] not in used_families and fe["sourceHash"] not in used_source_hashes

    def _mark_used(fe: dict[str, Any]) -> None:
        used_families.add(fe["family"])
        used_source_hashes.add(fe["sourceHash"])

    # --- A) Frozen SpecExecBench v1 ---
    bench_rows: list[dict[str, Any]] = []
    # Language quotas for a balanced, multi-language frozen benchmark with >= 65% side-effectful tasks
    bench_lang_targets = [
        ("c", 4),
        ("cpp", 4),
        ("java", 4),
        ("rust", 4),
        ("ts", 14),
        ("js", 24),
        ("py", 30),
    ]
    for lang_name, quota in bench_lang_targets:
        cands = [
            fe for fe in verified_families
            if fe["language"] == lang_name and _can_take(fe)
        ]
        # Prefer side-effectful + multi-variant + docstring families for benchmark
        cands.sort(key=lambda fe: (
            fe["verified_ext"] > 0,
            len(fe["verified_rows"]) >= 2,
            fe["has_doc"],
            int(hashlib.sha256(f"bench:{seed}:{fe['family']}".encode()).hexdigest()[:8], 16),
        ), reverse=True)
        taken = 0
        # Leave at least half of compiled families for train/val when possible
        max_fams = max(1, len(cands) // 2) if lang_name in ("c", "cpp", "java", "rust") and len(cands) > 1 else len(cands)
        fams_taken = 0
        for fe in cands:
            if taken >= quota or fams_taken >= max_fams:
                break
            _mark_used(fe)
            fams_taken += 1
            for r in fe["verified_rows"]:
                row_copy = dict(r)
                row_copy["split"] = "test"
                bench_rows.append(row_copy)
                taken += 1

    # Top up bench if below target_bench (preferring side-effectful counterfactual pairs)
    if len(bench_rows) < target_bench:
        rem = [fe for fe in verified_families if _can_take(fe)]
        rem.sort(key=lambda fe: (fe["verified_ext"] > 0, len(fe["verified_rows"]) >= 2, fe["has_doc"]), reverse=True)
        for fe in rem:
            if len(bench_rows) >= target_bench:
                break
            _mark_used(fe)
            for r in fe["verified_rows"]:
                row_copy = dict(r)
                row_copy["split"] = "test"
                bench_rows.append(row_copy)

    # --- B) Validation split (disjoint from bench & train) ---
    val_rows: list[dict[str, Any]] = []
    remaining_fams = [fe for fe in verified_families if _can_take(fe)]
    rng.shuffle(remaining_fams)
    # Stratify validation to include side-effectful & docstring families across languages
    remaining_fams.sort(key=lambda fe: (
        fe["verified_ext"] > 0,
        fe["has_doc"],
        int(hashlib.sha256(f"val:{seed}:{fe['family']}".encode()).hexdigest()[:8], 16) % 7,
    ), reverse=True)
    # Pick every ~7th family for validation until target_val is met so train keeps high-priority families too!
    val_indices: set[int] = set()
    for idx in range(0, len(remaining_fams), 6):
        if len(val_rows) >= target_val:
            break
        fe = remaining_fams[idx]
        if not _can_take(fe):
            continue
        _mark_used(fe)
        val_indices.add(idx)
        for r in fe["verified_rows"]:
            row_copy = dict(r)
            row_copy["split"] = "validation"
            val_rows.append(row_copy)

    # --- C) RL Train split (all remaining verified families, disjoint from bench & val) ---
    rl_train_rows: list[dict[str, Any]] = []
    train_fam_entries: list[dict[str, Any]] = []
    for idx, fe in enumerate(remaining_fams):
        if idx in val_indices or not _can_take(fe):
            continue
        _mark_used(fe)
        train_fam_entries.append(fe)
        for r in fe["verified_rows"]:
            row_copy = dict(r)
            row_copy["split"] = "train"
            rl_train_rows.append(row_copy)

    # --- D) SFT Train split (prioritized high-signal subset of train families, >= 800 rows) ---
    train_fam_entries.sort(key=lambda fe: (
        fe["has_doc"] and fe["verified_ext"] > 0,
        fe["verified_ext"] > 0,
        len(fe["verified_rows"]) >= 2,
        fe["has_doc"],
        fe["is_compiled"],
    ), reverse=True)
    sft_rows: list[dict[str, Any]] = []
    for fe in train_fam_entries:
        if len(sft_rows) >= max(target_sft, 850) and len(sft_rows) < len(rl_train_rows):
            # Include all high-signal rows; cap only if we have plenty
            if fe["verified_ext"] == 0 and not fe["has_doc"]:
                continue
        for r in fe["verified_rows"]:
            row_copy = dict(r)
            row_copy["split"] = "train"
            sft_rows.append(row_copy)

    rl_rows = rl_train_rows + val_rows

    # 7. Comprehensive Anti-Cheat & Zero-Leakage Audits!
    sft_audit = audit_family_spec_invariance(sft_rows)
    rl_audit = audit_family_spec_invariance(rl_rows)
    bench_audit = audit_family_spec_invariance(bench_rows)
    union_audit = audit_family_spec_invariance(sft_rows + rl_rows + bench_rows)

    bench_fams = {r["family"] for r in bench_rows}
    bench_hashes = {r["sourceHash"] for r in bench_rows}
    sft_fams = {r["family"] for r in sft_rows}
    sft_hashes = {r["sourceHash"] for r in sft_rows}
    rl_train_fams = {r["family"] for r in rl_train_rows}
    rl_train_hashes = {r["sourceHash"] for r in rl_train_rows}
    rl_val_fams = {r["family"] for r in val_rows}
    rl_val_hashes = {r["sourceHash"] for r in val_rows}

    disjoint_audit = {
        "bench_vs_sft_family_overlap": len(bench_fams & sft_fams),
        "bench_vs_sft_source_hash_overlap": len(bench_hashes & sft_hashes),
        "bench_vs_rl_family_overlap": len(bench_fams & (rl_train_fams | rl_val_fams)),
        "bench_vs_rl_source_hash_overlap": len(bench_hashes & (rl_train_hashes | rl_val_hashes)),
        "rl_train_vs_val_family_overlap": len(rl_train_fams & rl_val_fams),
        "rl_train_vs_val_source_hash_overlap": len(rl_train_hashes & rl_val_hashes),
        "sft_vs_val_family_overlap": len(sft_fams & rl_val_fams),
        "sft_vs_val_source_hash_overlap": len(sft_hashes & rl_val_hashes),
    }
    disjoint_audit["passed"] = all(v == 0 for v in disjoint_audit.values())

    zero_leakage_passed = bool(
        sft_audit["passed"]
        and rl_audit["passed"]
        and bench_audit["passed"]
        and union_audit["passed"]
        and disjoint_audit["passed"]
    )
    if not zero_leakage_passed:
        raise RuntimeError(
            f"Zero-leakage or family-spec-invariance audit FAILED! "
            f"disjoint={disjoint_audit}, union={union_audit}"
        )

    # 8. Write JSONL datasets & manifests atomically
    sft_path = corpus_dir / "sft.jsonl"
    rl_path = corpus_dir / "rl.jsonl"
    bench_path = bench_dir / "benchmark.jsonl"

    write_jsonl(sft_path, sft_rows)
    write_jsonl(rl_path, rl_rows)
    write_jsonl(bench_path, bench_rows)

    corpus_manifest = {
        "schema": "wave18-spec-to-exec-manifest/v1",
        "source_corpus": str(input_path),
        "real_oss_only": True,
        "excluded_non_oss_rows": excluded_non_oss,
        "excluded_handover_rows": excluded_handover,
        "replay_verification_rate": 1.0,
        "replay_verified_counts": {
            "sft": len(sft_rows),
            "rl": len(rl_rows),
            "rl_train": len(rl_train_rows),
            "rl_validation": len(val_rows),
        },
        "replay_stats": dict(replay_stats),
        "sft": _summarize_rows(sft_rows),
        "rl": _summarize_rows(rl_rows),
        "rl_train": _summarize_rows(rl_train_rows),
        "rl_validation": _summarize_rows(val_rows),
        "anti_cheat_audit": {
            "passed": zero_leakage_passed,
            "sft": sft_audit,
            "rl": rl_audit,
            "disjoint": disjoint_audit,
        },
        "files": {
            "sft": str(sft_path),
            "rl": str(rl_path),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    bench_manifest = {
        "schema": "spec-exec-bench-v1-manifest/v1",
        "name": "SpecExecBench v1",
        "frozen": True,
        "real_oss_only": True,
        "source_corpus": str(input_path),
        "replay_verification_rate": 1.0,
        "replay_verified_rows": len(bench_rows),
        "summary": _summarize_rows(bench_rows),
        "anti_cheat_audit": {
            "passed": zero_leakage_passed,
            "benchmark": bench_audit,
            "disjoint_vs_train_val": disjoint_audit,
        },
        "task_ids": [r["id"] for r in bench_rows],
        "families": sorted(bench_fams),
        "source_hashes": sorted(bench_hashes),
        "file": str(bench_path),
    }

    atomic_json(corpus_dir / "manifest.json", corpus_manifest)
    atomic_json(bench_dir / "manifest.json", bench_manifest)

    print(
        f"[wave18] DONE in {time.monotonic() - t0:.1f}s!\n"
        f"  sft.jsonl:       {len(sft_rows)} rows ({corpus_manifest['sft']['unique_families']} families, "
        f"side_effect_rate={corpus_manifest['sft']['side_effect_rate']:.1%})\n"
        f"  rl.jsonl:        {len(rl_rows)} rows (train={len(rl_train_rows)}, val={len(val_rows)}, "
        f"side_effect_rate={corpus_manifest['rl']['side_effect_rate']:.1%})\n"
        f"  SpecExecBench:   {len(bench_rows)} rows ({bench_manifest['summary']['unique_families']} families, "
        f"cf_pairs={bench_manifest['summary']['counterfactual_pairs']}, "
        f"side_effect_rate={bench_manifest['summary']['side_effect_rate']:.1%}, "
        f"langs={bench_manifest['summary']['by_language']})\n"
        f"  Zero-leakage & family-spec-invariance audit: PASSED={zero_leakage_passed}",
        file=sys.stderr,
        flush=True,
    )
    return {"corpus_manifest": corpus_manifest, "bench_manifest": bench_manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 18 real-OSS spec_to_exec corpora & SpecExecBench v1.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    parser.add_argument("--target-bench", type=int, default=84)
    parser.add_argument("--target-val", type=int, default=140)
    parser.add_argument("--target-rl-train", type=int, default=1080)
    parser.add_argument("--target-sft", type=int, default=920)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--distill-concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1801)
    parser.add_argument("--use-inkling", action="store_true")
    parser.add_argument("--upgrade-existing", action="store_true")
    parser.add_argument("--bridge-timeout", type=float, default=25.0)
    args = parser.parse_args()
    if args.upgrade_existing:
        upgrade_existing_datasets_with_inkling(
            corpus_dir=args.corpus_dir,
            bench_dir=args.bench_dir,
            distill_concurrency=args.distill_concurrency,
            replay_workers=args.workers,
            bridge_timeout=args.bridge_timeout,
        )
        return
    build_wave18(
        input_path=args.input,
        corpus_dir=args.corpus_dir,
        bench_dir=args.bench_dir,
        target_bench=args.target_bench,
        target_val=args.target_val,
        target_rl_train=args.target_rl_train,
        target_sft=args.target_sft,
        workers=args.workers,
        seed=args.seed,
        use_inkling=args.use_inkling,
        bridge_timeout=args.bridge_timeout,
    )


if __name__ == "__main__":
    main()
