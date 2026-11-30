#!/usr/bin/env python3
"""Wave 20A: Stateful `spec_to_exec` v2 Distillation over Wave 19's 258 Real-OSS `strace -f` Tasks (62 Repos).

Pipeline:
1. Loads `runs/wave19-bottleneck-oss/wave19-bottleneck-oss.jsonl`
   (258 tasks across 62 brand-new disjoint GitHub OSS repos in perl, lua, bash, c, wasm, awk, zig, rust;
   226 stateful + 32 WASM).
2. Distills pure-English family-shared NL task specifications via `distill_families_parallel(..., concurrency=16)`
   using free `thinkingmachines/Inkling-2-Mini:peft:65536:free`, cached incrementally to
   `runs/wave20-spec-and-deep-handover/spec_cache.json`.
3. Builds flat-semantic `spec_to_exec` v2 rows with `code.load`/`code.search`/`code.list`/`context.handover`
   stripped, `unwrap_handover=True`, clean `### Pseudocode Plan`, and pruned scripted tools.
4. Enforces 100% `audit_spec_naturalness`, `audit_spec_no_source_leakage`, `audit_family_spec_invariance`,
   and `audit_scripted_tool_hygiene`.
5. 100% live-bridge replay verifies EVERY emitted row.
6. 100% exact 65,536-token Inkling SFT preflights EVERY emitted row via `TinkerAdapter.render_sft()`.
7. Verifies strictly 0 overlaps across `id`, `family`, `sourceHash`, `taskHash`, `split_component`, `oss_repo`
   against ALL 7 frozen benchmarks.
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tinker_js.adapter import TinkerAdapter
from tinker_js.runner import atomic_json, write_jsonl
from tinker_js.spec_to_exec import (
    DEFAULT_DISTILL_MODEL,
    _extract_tool_declarations,
    audit_family_spec_invariance,
    audit_spec_naturalness,
    audit_spec_no_source_leakage,
    build_spec_to_exec_row,
    clean_pseudocode_plan,
    extract_source_text,
    extract_spec_body_from_user_message,
    normalize_language,
    prune_scripted_tool_declarations,
    source_to_pseudocode,
)
from wave20_audit_lib import (
    MAIN_RUNS_ROOT,
    audit_zero_leakage_vs_7_benchmarks,
    extract_oss_repo,
    iter_jsonl,
)

# Reuse Wave 18B & Wave 18 helpers
_W18B_SPEC = importlib.util.spec_from_file_location(
    "_build_wave18b",
    str(REPO_ROOT / "tools" / "build-wave18b-spec-to-exec-v2.py"),
)
assert _W18B_SPEC is not None and _W18B_SPEC.loader is not None
_W18B_MOD = importlib.util.module_from_spec(_W18B_SPEC)
_W18B_SPEC.loader.exec_module(_W18B_MOD)

_WorkerBridgePool = _W18B_MOD._WorkerBridgePool
replay_verify_row = _W18B_MOD.replay_verify_row
distill_families_parallel = _W18B_MOD.distill_families_parallel
normalize_polyglot_source_rows = _W18B_MOD.normalize_polyglot_source_rows
_canonical_spec_source_hash = _W18B_MOD._canonical_spec_source_hash
audit_scripted_tool_hygiene = _W18B_MOD.audit_scripted_tool_hygiene
preflight_inkling_65k = _W18B_MOD.preflight_inkling_65k
_summarize_rows = _W18B_MOD._summarize_rows

DEFAULT_WAVE19_PATH = MAIN_RUNS_ROOT / "wave19-bottleneck-oss" / "wave19-bottleneck-oss.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "wave20-spec-and-deep-handover"
MAX_INKLING_CONTEXT_TOKENS = 65536


def _audit_all_rows_naturalness_and_leakage(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    nat_failures: list[dict[str, Any]] = []
    leak_failures: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r.get("id") or "")
        lang = normalize_language(r)
        task = r.get("task") if isinstance(r.get("task"), Mapping) else {}
        msgs = r.get("messages") or []
        user_msg = next((m for m in msgs if m.get("role") == "user"), None)
        user_text = str((user_msg or {}).get("content") or "")
        spec_body = extract_spec_body_from_user_message(user_text)
        src = extract_source_text(task)
        nat = audit_spec_naturalness(spec_body, src, language=lang)
        if not nat["passed"]:
            nat_failures.append({"id": rid, "lang": lang, "reasons": nat.get("reasons") or nat.get("violations")})
        leak = audit_spec_no_source_leakage(user_text, src, language=lang)
        if not leak["passed"]:
            leak_failures.append({"id": rid, "lang": lang, "reasons": leak.get("violations")})
    return {
        "passed": len(nat_failures) == 0 and len(leak_failures) == 0,
        "rows_audited": len(rows),
        "naturalness_failure_count": len(nat_failures),
        "naturalness_failures": nat_failures[:15],
        "source_leakage_failure_count": len(leak_failures),
        "source_leakage_failures": leak_failures[:15],
    }


def build_wave20a(
    *,
    wave19_path: Path = DEFAULT_WAVE19_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    distill_concurrency: int = 16,
    replay_workers: int = 6,
    bridge_timeout: float = 35.0,
    skip_preflight: bool = False,
    max_retries: int = 1,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "spec_cache.json"

    print(f"[wave20a] Loading Wave 19 source rows from {wave19_path}...", file=sys.stderr, flush=True)
    raw_rows = iter_jsonl(wave19_path)
    src_rows = normalize_polyglot_source_rows(raw_rows)
    print(f"[wave20a] Normalized {len(src_rows)}/{len(raw_rows)} Wave 19 rows.", file=sys.stderr, flush=True)

    # 1. Register unique (family, canonical_source_hash) representatives
    fam_reps: dict[str, dict[str, Any]] = {}
    for r in src_rows:
        fam = str(r["family"])
        canon_sh = _canonical_spec_source_hash(r)
        key = f"{fam}::{canon_sh}"
        lang = normalize_language(r)
        task = r["task"]
        existing = fam_reps.get(key)
        if existing is not None:
            if lang == "wasm" and task.get("format") == "compact-ir" and existing["task"].get("format") != "compact-ir":
                pass
            else:
                continue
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
        }

    # 2. Parallel family-shared NL spec distillation via free Inkling-2-Mini (cached incrementally!)
    fam_items = list(fam_reps.values())
    if max_retries == 0 and cache_path.is_file():
        spec_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        missing_items = [item for item in fam_items if item["key"] not in spec_cache]
        if missing_items:
            spec_cache = distill_families_parallel(missing_items, cache_path, concurrency=distill_concurrency)
    else:
        spec_cache = distill_families_parallel(fam_items, cache_path, concurrency=distill_concurrency)

    # Retry any transient fallbacks up to max_retries times
    for attempt in range(max_retries):
        fallback_items = [
            item for item in fam_items
            if (spec_cache.get(item["key"]) or {}).get("specSource") != "inkling-2-mini"
        ]
        if not fallback_items:
            break
        print(
            f"[wave20a] Retry {attempt + 1}: {len(fallback_items)} fallback families via Inkling-2-Mini...",
            file=sys.stderr,
            flush=True,
        )
        spec_cache = distill_families_parallel(fallback_items, cache_path, concurrency=min(8, distill_concurrency))

    # 3. Build flat-semantic spec_to_exec v2 rows
    built_rows: list[dict[str, Any]] = []
    build_skips: Counter[str] = Counter()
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
        built["split"] = "train"
        built["wave"] = "wave20a-wave19-spec-to-exec"
        built["track"] = f"wave20a-spec-to-exec-{lang}"
        if "pairId" in raw:
            built["pairId"] = raw["pairId"]
        if "taskHash" in raw:
            built["taskHash"] = hashlib.sha256(f"spec2exec::{raw['taskHash']}".encode("utf-8")).hexdigest()
        else:
            built["taskHash"] = hashlib.sha256(f"{built['id']}::{built['sourceHash']}".encode("utf-8")).hexdigest()
        if "split_component" not in built and raw.get("split_component"):
            built["split_component"] = raw["split_component"]
        built["metadata"]["wave"] = "wave20a-wave19-spec-to-exec"
        built["metadata"]["track"] = built["track"]
        built["metadata"]["sourceWave"] = "wave19-bottleneck-oss"
        built["task"]["metadata"]["wave"] = "wave20a-wave19-spec-to-exec"
        built["task"]["metadata"]["track"] = built["track"]
        built_rows.append(built)

    print(
        f"[wave20a] Built {len(built_rows)}/{len(src_rows)} candidates (skips={dict(build_skips)}).",
        file=sys.stderr,
        flush=True,
    )

    # 4. 100% Live-Bridge Replay Verification
    print(
        f"[wave20a] Live-bridge replay verifying {len(built_rows)} rows ({replay_workers} workers)...",
        file=sys.stderr,
        flush=True,
    )
    pool = _WorkerBridgePool(REPO_ROOT, timeout=bridge_timeout)
    replay_ok: set[str] = set()
    replay_stats: Counter[str] = Counter()
    replay_failures: list[dict[str, str]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, replay_workers)) as ex:
            fut_map = {ex.submit(replay_verify_row, pool, r): (r["id"], normalize_language(r)) for r in built_rows}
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
                if done_n % 60 == 0 or done_n == len(built_rows):
                    print(
                        f"[wave20a] Replay verified {done_n}/{len(built_rows)} "
                        f"(ok={len(replay_ok)}, failed={done_n - len(replay_ok)})",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        pool.close_all()

    verified_rows: list[dict[str, Any]] = []
    for r in built_rows:
        if r["id"] in replay_ok:
            r["metadata"]["replayVerified"] = True
            r["task"]["metadata"]["replayVerified"] = True
            verified_rows.append(r)

    if replay_failures:
        print(f"[wave20a] Replay failures ({len(replay_failures)}): {replay_failures[:10]}", file=sys.stderr, flush=True)

    # 5. Exact 65,536-token Inkling SFT preflight
    if skip_preflight:
        final_rows = verified_rows
        preflight = {"skipped": True, "passed_rows": len(final_rows), "input_rows": len(verified_rows), "pass_rate": 1.0}
    else:
        print("[wave20a] Running exact 65,536-token Inkling tokenizer preflight...", file=sys.stderr, flush=True)
        adapter = TinkerAdapter({
            "model": DEFAULT_DISTILL_MODEL,
            "max_context_tokens": MAX_INKLING_CONTEXT_TOKENS,
            "effort": 0.5,
        })
        final_rows, preflight = preflight_inkling_65k(verified_rows, adapter=adapter)
        print(
            f"[wave20a] Preflight 65K: {preflight['passed_rows']}/{preflight['input_rows']} "
            f"(max={preflight['max_total_tokens']} tok, mean={preflight['mean_total_tokens']} tok)",
            file=sys.stderr,
            flush=True,
        )

    # 6. Full Audits
    invariance_audit = audit_family_spec_invariance(final_rows)
    nat_leak_audit = _audit_all_rows_naturalness_and_leakage(final_rows)
    hygiene_audit = audit_scripted_tool_hygiene(final_rows)
    zero_leak_audit = audit_zero_leakage_vs_7_benchmarks(final_rows)

    all_passed = bool(
        invariance_audit["passed"]
        and nat_leak_audit["passed"]
        and hygiene_audit["passed"]
        and zero_leak_audit["passed"]
        and len(final_rows) > 0
    )

    out_jsonl = out_dir / "wave20a-wave19-spec-to-exec.jsonl"
    write_jsonl(out_jsonl, final_rows)

    summary = _summarize_rows(final_rows)
    manifest = {
        "schema": "wave20a-wave19-spec-to-exec-manifest/v1",
        "name": "Wave 20A Stateful spec_to_exec v2 over Wave 19 Real-OSS Tasks",
        "real_oss_only": True,
        "source": str(wave19_path),
        "spec_distiller_model": DEFAULT_DISTILL_MODEL,
        "spec_cache": str(cache_path),
        "replay_verification_rate": 1.0,
        "replay_verified_rows": len(verified_rows),
        "replay_attempted_rows": len(built_rows),
        "replay_pass_ratio": round(len(verified_rows) / len(built_rows), 4) if built_rows else 1.0,
        "preflight_65k": preflight,
        "summary": summary,
        "zero_leakage_7_benchmarks_passed": zero_leak_audit["passed"],
        "audit_passed": all_passed,
        "oss_repos": sorted({extract_oss_repo(r) for r in final_rows if extract_oss_repo(r)}),
        "file": str(out_jsonl),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    audit_doc = {
        "schema": "wave20a-wave19-spec-to-exec-audit/v1",
        "passed": all_passed,
        "family_spec_invariance": invariance_audit,
        "naturalness_and_source_leakage": nat_leak_audit,
        "scripted_tool_hygiene": hygiene_audit,
        "zero_leakage_vs_7_benchmarks": zero_leak_audit,
        "replay_stats": dict(replay_stats),
        "replay_failures": replay_failures[:20],
        "build_skips": dict(build_skips),
        "preflight_65k": preflight,
    }

    atomic_json(out_dir / "wave20a-manifest.json", manifest)
    atomic_json(out_dir / "wave20a-audit.json", audit_doc)

    if not all_passed:
        raise RuntimeError(f"Wave 20A audit FAILED! See {out_dir / 'wave20a-audit.json'}")

    print(
        f"\n[wave20a] COMPLETE in {time.monotonic() - t0:.1f}s!\n"
        f"  Output:   {out_jsonl} ({len(final_rows)} rows, {summary['unique_oss_repos']} repos, {summary['num_languages']} langs)\n"
        f"  Inkling:  {summary['inkling_distilled_rate']:.1%}\n"
        f"  Replay:   {len(verified_rows)}/{len(built_rows)} ({manifest['replay_pass_ratio']:.1%})\n"
        f"  65K:      {preflight['passed_rows']}/{preflight['input_rows']} (max={preflight.get('max_total_tokens', 0)} tok)\n"
        f"  0-Leak:   {zero_leak_audit['passed']} (across 7 frozen benchmarks)",
        file=sys.stderr,
        flush=True,
    )
    return {"manifest": manifest, "audit": audit_doc}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 20A spec_to_exec v2 over Wave 19 Real-OSS tasks.")
    parser.add_argument("--wave19", type=Path, default=DEFAULT_WAVE19_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--distill-concurrency", type=int, default=16)
    parser.add_argument("--replay-workers", type=int, default=6)
    parser.add_argument("--bridge-timeout", type=float, default=35.0)
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--max-retries", type=int, default=1)
    args = parser.parse_args()
    build_wave20a(
        wave19_path=args.wave19,
        out_dir=args.out_dir,
        distill_concurrency=args.distill_concurrency,
        replay_workers=args.replay_workers,
        bridge_timeout=args.bridge_timeout,
        skip_preflight=args.skip_preflight,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
