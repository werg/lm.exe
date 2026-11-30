#!/usr/bin/env python3
"""Low-memory (<150 MB RAM) streaming 18-language Stage 13 corpus builder, warm-start SFT selector,
polyglot validation slice splitter, and 5-axis 0-leakage auditor.

Streams all input shards line-by-line (never materializes the ~1 GB corpus in RAM):
  1. runs/messy-v11-stage13/stage13-11lang-merged.jsonl                   (10,191 rows; preserves exact 260 core val rows)
  2. runs/wave13a-tcl-awk/wave13a-tcl-awk.jsonl                           (244 rows)
  3. runs/wave13b-targeted-bottlenecks/wave13b-targeted-bottlenecks.jsonl (144 rows)
  4. runs/wave13c-wasm-lua-jq/wave13c-wasm-lua-jq.jsonl                   (362 rows)
  5. runs/wave14-zig-osswasm/wave14-zig-osswasm.jsonl                     (206 rows)
  6. runs/wave15-deep-oss-fullstack/wave15-deep-oss-fullstack.jsonl       (192 rows)
  7. runs/wave16-typedfp-longpolyglot/wave16-typedfp-longpolyglot.jsonl   (304 rows)

Audits strict 5-axis zero-leakage against ALL 4 frozen held-out benchmarks (516 rows):
  - runs/realexecbench-v1/benchmark.jsonl        (256 rows)
  - runs/polyglot-bench-v1/benchmark.jsonl       (160 rows)
  - runs/polyglot-bench-v1-ext/benchmark.jsonl   (80 rows)
  - runs/polyglot-bench-v1-fp/benchmark.jsonl    (20 rows)

Optional capabilities:
  - `--audit-only`: full streaming 5-axis zero-leakage + duplicate audit without writing large outputs.
  - `--polyglot-val-count N`: deterministically holds out a component-disjoint validation slice (~4/lang,
    tagged `val_slice="polyglot_v1"`) while preserving the exact 260 core val rows (`val_slice="core_260"`).
  - `--warmstart-sft-output <path>`: builds a crisp ~1,500-row replay-mixed warm-start SFT subset
    (~70% balanced across all 15 non-JS/TS/Py languages + compact-ir WASM + handover + parallel + CLI/stateful,
    ~30% high-value JS/TS/Py replay), strictly disjoint from all val rows.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.metrics import task_eval_bucket  # noqa: E402
from tinker_js.polyglot_bench import (  # noqa: E402
    collect_five_axis_forbidden,
    normalized_source_hashes,
)

MAIN_RUNS_ROOT = _REPO_ROOT / "runs"

CORE_LANGUAGES = ("js", "ts", "py")
POLYGLOT_15_LANGUAGES = (
    "wasm", "sql", "java", "rust", "c", "cpp", "bash", "perl",
    "tcl", "awk", "lua", "jq", "zig", "racket", "haskell",
)


def _resolve_existing(rel_path: str) -> Path:
    local = _REPO_ROOT / "runs" / rel_path
    if local.is_file():
        return local
    return MAIN_RUNS_ROOT / rel_path


def default_input_shards() -> list[tuple[str, Path]]:
    return [
        ("stage13-11lang-base", _resolve_existing("messy-v11-stage13/stage13-11lang-merged.jsonl")),
        ("wave13a-tcl-awk", _resolve_existing("wave13a-tcl-awk/wave13a-tcl-awk.jsonl")),
        ("wave13b-targeted-bottlenecks", _resolve_existing("wave13b-targeted-bottlenecks/wave13b-targeted-bottlenecks.jsonl")),
        ("wave13c-wasm-lua-jq", _resolve_existing("wave13c-wasm-lua-jq/wave13c-wasm-lua-jq.jsonl")),
        ("wave14-zig-osswasm", _resolve_existing("wave14-zig-osswasm/wave14-zig-osswasm.jsonl")),
        ("wave15-deep-oss-fullstack", _resolve_existing("wave15-deep-oss-fullstack/wave15-deep-oss-fullstack.jsonl")),
        ("wave16-typedfp-longpolyglot", _resolve_existing("wave16-typedfp-longpolyglot/wave16-typedfp-longpolyglot.jsonl")),
    ]


def default_frozen_benchmarks() -> list[Path]:
    return [
        _resolve_existing("realexecbench-v1/benchmark.jsonl"),
        _resolve_existing("polyglot-bench-v1/benchmark.jsonl"),
        _resolve_existing("polyglot-bench-v1-ext/benchmark.jsonl"),
        _resolve_existing("polyglot-bench-v1-fp/benchmark.jsonl"),
    ]


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _detect_language(row: dict[str, Any]) -> str:
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    lang = task.get("language") or row.get("language") or meta.get("language")
    if isinstance(lang, str) and lang:
        low = lang.lower()
        if low == "javascript":
            return "js"
        if low == "typescript":
            return "ts"
        if low == "python":
            return "py"
        return low
    feats = set(meta.get("features") or []) | set(row.get("features") or [])
    if "typescript" in feats:
        return "ts"
    return "js"


def _row_component(row: dict[str, Any], shard_name: str) -> str:
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    sc = row.get("split_component") or task.get("split_component")
    if isinstance(sc, str) and sc:
        return sc
    fam = row.get("family") or task.get("family") or row.get("id") or "unknown"
    return f"{shard_name}:{fam}"


def _row_capabilities(row: dict[str, Any], lang: str) -> dict[str, bool]:
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    feats = set(meta.get("features") or []) | set(row.get("features") or []) | set(task.get("features") or [])
    msgs = row.get("messages") if isinstance(row.get("messages"), list) else []
    has_parallel = any(
        isinstance(m, dict) and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) > 1
        for m in msgs
    )
    return {
        "handover": bool(task.get("enableHandover") or meta.get("enableHandover") or "handover" in feats or "context-handover" in feats),
        "compact_ir_wasm": bool(lang == "wasm" and task.get("format") == "compact-ir"),
        "cli_stateful": bool(task.get("executionKind") == "cli" or task.get("worldMode") == "stateful" or "cli" in feats or "stateful-world" in feats),
        "parallel_tools": has_parallel,
        "multifile": bool(isinstance(task.get("files"), dict) and len(task["files"]) > 1),
    }


def select_component_disjoint_polyglot_val(
    records: list[dict[str, Any]],
    target_count: int,
) -> set[str]:
    """Deterministically select a component-disjoint `polyglot_v1` val slice (~4 tasks/lang).

    Never touches existing `core_260` val rows; every selected `split_component` moves ALL
    its member rows into `val` so train/val component overlap is strictly 0.
    """
    if target_count <= 0:
        return set()

    core_val_components = {r["component"] for r in records if r["base_split"] in ("val", "validation")}
    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["base_split"] in ("val", "validation"):
            continue
        if r["component"] in core_val_components:
            continue
        by_comp[r["component"]].append(r)

    # Group candidate components by dominant language (focusing on polyglot + handover capabilities)
    comps_by_lang: dict[str, list[tuple[str, str, int, bool]]] = defaultdict(list)
    for comp, items in by_comp.items():
        # Skip huge components that would blow the target budget
        if len(items) > 8:
            continue
        langs = Counter(it["lang"] for it in items)
        dom_lang = langs.most_common(1)[0][0]
        has_ho = any(it["caps"]["handover"] for it in items)
        sort_key = _sha256_text(f"polyglot-val-v1:{comp}")
        comps_by_lang[dom_lang].append((sort_key, comp, len(items), has_ho))

    for lang in comps_by_lang:
        # Prefer handover-capable components first within deterministic hash order
        comps_by_lang[lang].sort(key=lambda t: (0 if t[3] else 1, t[0]))

    selected_comps: set[str] = set()
    selected_rows = 0
    per_lang_rows: Counter[str] = Counter()
    per_lang_cap = max(2, round(target_count / max(1, len(POLYGLOT_15_LANGUAGES))))

    # Round-robin across the 15 polyglot languages so every language gets balanced coverage
    progress = True
    while selected_rows < target_count and progress:
        progress = False
        for lang in POLYGLOT_15_LANGUAGES:
            if selected_rows >= target_count:
                break
            if per_lang_rows[lang] >= per_lang_cap:
                continue
            cands = comps_by_lang.get(lang) or []
            for _, comp, sz, _ in cands:
                if comp in selected_comps:
                    continue
                if selected_rows + sz <= target_count + 2:
                    selected_comps.add(comp)
                    selected_rows += sz
                    per_lang_rows[lang] += sz
                    progress = True
                    break

    # Top up if needed from any remaining polyglot language components
    if selected_rows < target_count:
        for lang in POLYGLOT_15_LANGUAGES:
            for _, comp, sz, _ in comps_by_lang.get(lang) or []:
                if selected_rows >= target_count:
                    break
                if comp in selected_comps:
                    continue
                if selected_rows + sz <= target_count + 2:
                    selected_comps.add(comp)
                    selected_rows += sz
                    per_lang_rows[lang] += sz

    return selected_comps


def select_warmstart_sft_ids(
    records: list[dict[str, Any]],
    *,
    target_total: int = 1500,
    polyglot_ratio: float = 0.70,
) -> tuple[set[str], dict[str, Any]]:
    """Deterministically pick a replay-mixed ~1,500-row warm-start SFT subset from train rows.

    - ~70% balanced across all 15 non-JS/TS/Py languages, prioritizing `compact-ir` WASM,
      `context.handover`, parallel tool calls, and CLI/stateful-world trajectories.
    - ~30% high-value JS/TS/Py replay (preferring handover, multifile, CLI/stateful, parallel).
    - Strictly excludes ALL validation rows (`core_260` and `polyglot_v1`).
    """
    train_recs = [r for r in records if r["final_split"] == "train"]
    poly_target = int(round(target_total * polyglot_ratio))
    core_target = max(0, target_total - poly_target)

    def _priority_key(r: dict[str, Any]) -> tuple[int, str]:
        caps = r["caps"]
        bonus = 0
        if caps["handover"]:
            bonus += 4
        if caps["compact_ir_wasm"]:
            bonus += 4
        if caps["parallel_tools"]:
            bonus += 2
        if caps["cli_stateful"]:
            bonus += 2
        if caps["multifile"]:
            bonus += 1
        return (-bonus, _sha256_text(f"warmstart-sft-v1:{r['id']}"))

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        by_lang[r["lang"]].append(r)
    for lang in by_lang:
        by_lang[lang].sort(key=_priority_key)

    selected: set[str] = set()
    selected_lang_counts: Counter[str] = Counter()

    # 1. Balanced round-robin across all 15 polyglot languages
    poly_langs_present = [l for l in POLYGLOT_15_LANGUAGES if by_lang.get(l)]
    cursors: dict[str, int] = {l: 0 for l in by_lang}
    poly_picked = 0
    while poly_picked < poly_target:
        added_any = False
        for lang in poly_langs_present:
            if poly_picked >= poly_target:
                break
            idx = cursors[lang]
            bucket = by_lang[lang]
            if idx < len(bucket):
                rid = bucket[idx]["id"]
                cursors[lang] = idx + 1
                if rid not in selected:
                    selected.add(rid)
                    selected_lang_counts[lang] += 1
                    poly_picked += 1
                    added_any = True
        if not added_any:
            break

    # 2. Balanced round-robin across core JS/TS/Py replay
    core_langs_present = [l for l in CORE_LANGUAGES if by_lang.get(l)]
    core_picked = 0
    while core_picked < core_target:
        added_any = False
        for lang in core_langs_present:
            if core_picked >= core_target:
                break
            idx = cursors[lang]
            bucket = by_lang[lang]
            if idx < len(bucket):
                rid = bucket[idx]["id"]
                cursors[lang] = idx + 1
                if rid not in selected:
                    selected.add(rid)
                    selected_lang_counts[lang] += 1
                    core_picked += 1
                    added_any = True
        if not added_any:
            break

    sel_recs = [r for r in train_recs if r["id"] in selected]
    stats = {
        "totalSelected": len(selected),
        "polyglotSelected": poly_picked,
        "coreReplaySelected": core_picked,
        "polyglotShare": round(poly_picked / max(1, len(selected)), 4),
        "countsByLanguage": dict(sorted(selected_lang_counts.items())),
        "handoverRows": sum(1 for r in sel_recs if r["caps"]["handover"]),
        "compactIrWasmRows": sum(1 for r in sel_recs if r["caps"]["compact_ir_wasm"]),
        "cliStatefulRows": sum(1 for r in sel_recs if r["caps"]["cli_stateful"]),
        "parallelToolRows": sum(1 for r in sel_recs if r["caps"]["parallel_tools"]),
        "multifileRows": sum(1 for r in sel_recs if r["caps"]["multifile"]),
    }
    return selected, stats


def build_or_audit_stage13_16lang(
    *,
    shards: list[tuple[str, Path]],
    benchmarks: list[Path],
    output_path: Path | None,
    manifest_path: Path | None,
    audit_only: bool = False,
    polyglot_val_count: int = 0,
    warmstart_sft_output: Path | None = None,
    warmstart_sft_count: int = 1500,
) -> dict[str, Any]:
    missing_shards = [str(p) for _, p in shards if not p.is_file()]
    if missing_shards:
        raise FileNotFoundError(f"Missing required input shard(s): {missing_shards}")
    missing_benches = [str(p) for p in benchmarks if not p.is_file()]
    if missing_benches:
        raise FileNotFoundError(f"Missing required frozen benchmark(s): {missing_benches}")

    # Step 1: Stream-collect 5-axis forbidden fingerprints from ALL frozen benchmarks (tiny RAM)
    forbidden, bench_stats = collect_five_axis_forbidden(benchmarks)
    bench_mf_keysets: set[frozenset[str]] = set()
    for bp in benchmarks:
        with bp.open("r", encoding="utf-8") as bfh:
            for bline in bfh:
                bs = bline.strip()
                if not bs:
                    continue
                bobj = json.loads(bs)
                btask = bobj.get("task") if isinstance(bobj.get("task"), dict) else bobj
                bfiles = btask.get("files")
                if isinstance(bfiles, dict) and bfiles:
                    bench_mf_keysets.add(frozenset(bfiles.keys()))

    # Step 2 (Pass 1): Stream all input shards line-by-line -> check duplicates, 5-axis leaks,
    # and collect lightweight index metadata (~1.5 MB RAM for ~11,640 rows).
    seen_ids: set[str] = set()
    seen_task_hashes: set[str] = set()
    dup_ids: list[str] = []
    dup_task_hashes: list[dict[str, str]] = []
    leak_hits: dict[str, list[dict[str, str]]] = {
        "task_id": [],
        "family": [],
        "sourceHash": [],
        "split_component": [],
        "normalized_source_sha256": [],
    }

    records: list[dict[str, Any]] = []
    lang_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    shard_counts: dict[str, int] = {}
    val_ids_preserved = 0
    total_rows = 0

    for shard_name, shard_path in shards:
        s_count = 0
        with shard_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                s_count += 1
                total_rows += 1

                rid = str(row.get("id") or "")
                if not rid:
                    raise RuntimeError(f"Row without id in {shard_name}")
                if rid in seen_ids:
                    dup_ids.append(rid)
                else:
                    seen_ids.add(rid)

                task = row.get("task") if isinstance(row.get("task"), dict) else {}
                th = row.get("taskHash")
                if not isinstance(th, str) or not th:
                    th = _sha256_text(_json_compact(task))
                if th in seen_task_hashes:
                    if len(dup_task_hashes) < 20:
                        dup_task_hashes.append({"id": rid, "shard": shard_name, "taskHash": th})
                else:
                    seen_task_hashes.add(th)

                for axis, cands in (
                    ("task_id", (row.get("id"), task.get("id"))),
                    ("family", (row.get("family"), task.get("family"))),
                    ("sourceHash", (row.get("sourceHash"), row.get("source_hash"), task.get("sourceHash"))),
                    ("split_component", (row.get("split_component"), task.get("split_component"))),
                ):
                    for cv in cands:
                        if isinstance(cv, str) and cv in forbidden[axis]:
                            if len(leak_hits[axis]) < 20:
                                leak_hits[axis].append({"id": rid, "shard": shard_name, "overlap": cv})
                t_files = task.get("files")
                need_norm = True
                if isinstance(t_files, dict) and t_files:
                    need_norm = frozenset(t_files.keys()) in bench_mf_keysets
                if need_norm:
                    nh = normalized_source_hashes(row)
                    overlap = nh & forbidden["normalized_source_sha256"]
                    if overlap and len(leak_hits["normalized_source_sha256"]) < 20:
                        leak_hits["normalized_source_sha256"].append({
                            "id": rid,
                            "shard": shard_name,
                            "overlap": sorted(overlap)[0],
                        })

                if shard_name == "stage13-11lang-base":
                    base_split = str(row.get("split") or "train")
                    if base_split in ("val", "validation"):
                        val_ids_preserved += 1
                else:
                    base_split = "train"

                lang = _detect_language(row)
                lang_counts[lang] += 1
                bucket_counts[task_eval_bucket(row)] += 1
                records.append({
                    "id": rid,
                    "shard": shard_name,
                    "lang": lang,
                    "base_split": base_split,
                    "final_split": base_split,
                    "val_slice": "core_260" if base_split in ("val", "validation") else None,
                    "component": _row_component(row, shard_name),
                    "caps": _row_capabilities(row, lang),
                })

        shard_counts[shard_name] = s_count
        print(f"[stage13-18lang] streamed {shard_name}: {s_count} rows (running total={total_rows})", file=sys.stderr, flush=True)

    # Step 3: Optional component-disjoint polyglot_v1 validation slice
    polyglot_val_comps = select_component_disjoint_polyglot_val(records, polyglot_val_count)
    polyglot_val_ids: set[str] = set()
    split_counts: Counter[str] = Counter()
    val_slice_counts: Counter[str] = Counter()
    val_lang_counts: Counter[str] = Counter()
    train_comps: set[str] = set()
    val_comps: set[str] = set()

    for r in records:
        if r["base_split"] in ("val", "validation"):
            r["final_split"] = "validation"
            r["val_slice"] = "core_260"
            val_comps.add(r["component"])
        elif r["component"] in polyglot_val_comps:
            r["final_split"] = "validation"
            r["val_slice"] = "polyglot_v1"
            polyglot_val_ids.add(r["id"])
            val_comps.add(r["component"])
        else:
            r["final_split"] = "train"
            r["val_slice"] = None
            train_comps.add(r["component"])
        split_counts[r["final_split"]] += 1
        if r["val_slice"]:
            val_slice_counts[r["val_slice"]] += 1
            if r["val_slice"] == "polyglot_v1":
                val_lang_counts[r["lang"]] += 1

    polyglot_val_component_overlap = len(train_comps & polyglot_val_comps)

    # Step 4: Optional replay-mixed warm-start SFT subset selection
    warmstart_ids: set[str] = set()
    warmstart_stats: dict[str, Any] | None = None
    if warmstart_sft_output is not None or not audit_only:
        if warmstart_sft_output is not None:
            warmstart_ids, warmstart_stats = select_warmstart_sft_ids(
                records, target_total=warmstart_sft_count
            )

    # Step 5 (Pass 2): Stream-write outputs ONLY when audit_only=False
    out_hasher = hashlib.sha256()
    bytes_written = 0
    sft_hasher = hashlib.sha256()
    sft_bytes_written = 0
    sft_rows_written = 0

    if not audit_only:
        if output_path is None:
            raise ValueError("output_path is required when audit_only=False")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_path.with_name(output_path.name + ".tmp")
        out_fh = tmp_out.open("w", encoding="utf-8")

        sft_fh = None
        tmp_sft: Path | None = None
        if warmstart_sft_output is not None:
            warmstart_sft_output.parent.mkdir(parents=True, exist_ok=True)
            tmp_sft = warmstart_sft_output.with_name(warmstart_sft_output.name + ".tmp")
            sft_fh = tmp_sft.open("w", encoding="utf-8")

        rec_by_id = {r["id"]: r for r in records}
        try:
            for shard_name, shard_path in shards:
                with shard_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        raw = line.strip()
                        if not raw:
                            continue
                        row = json.loads(raw)
                        rid = str(row["id"])
                        rec = rec_by_id[rid]
                        row["split"] = rec["final_split"]
                        if rec["val_slice"] is not None:
                            row["val_slice"] = rec["val_slice"]
                        encoded_line = _json_compact(row) + "\n"
                        out_fh.write(encoded_line)
                        b = encoded_line.encode("utf-8")
                        out_hasher.update(b)
                        bytes_written += len(b)
                        if sft_fh is not None and rid in warmstart_ids:
                            sft_fh.write(encoded_line)
                            sft_hasher.update(b)
                            sft_bytes_written += len(b)
                            sft_rows_written += 1
            out_fh.flush()
            out_fh.close()
            tmp_out.replace(output_path)
            if sft_fh is not None and tmp_sft is not None and warmstart_sft_output is not None:
                sft_fh.flush()
                sft_fh.close()
                tmp_sft.replace(warmstart_sft_output)
        except Exception:
            out_fh.close()
            tmp_out.unlink(missing_ok=True)
            if sft_fh is not None:
                sft_fh.close()
            if tmp_sft is not None:
                tmp_sft.unlink(missing_ok=True)
            raise

    total_leaks = sum(len(v) for v in leak_hits.values())
    report: dict[str, Any] = {
        "name": "stage13-18lang-merged",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "auditOnly": audit_only,
        "outputFile": None if audit_only else str(output_path),
        "sizeBytes": 0 if audit_only else bytes_written,
        "sha256": None if audit_only else out_hasher.hexdigest(),
        "totalRows": total_rows,
        "valRowsPreserved": val_ids_preserved,
        "countsBySplit": dict(sorted(split_counts.items())),
        "countsByValSlice": dict(sorted(val_slice_counts.items())),
        "polyglotValRequested": polyglot_val_count,
        "polyglotValCount": len(polyglot_val_ids),
        "polyglotValByLanguage": dict(sorted(val_lang_counts.items())),
        "polyglotValComponentOverlap": polyglot_val_component_overlap,
        "countsByShard": shard_counts,
        "countsByLanguage": dict(sorted(lang_counts.items())),
        "languageCount": len(lang_counts),
        "countsByBucket": dict(sorted(bucket_counts.items())),
        "duplicateIds": len(dup_ids),
        "duplicateIdsSample": dup_ids[:10],
        "duplicateTaskHashes": len(dup_task_hashes),
        "duplicateTaskHashesSample": dup_task_hashes[:10],
        "frozenBenchmarksAudited": [str(p) for p in benchmarks],
        "frozenBenchmarkStats": bench_stats,
        "zeroLeakage": total_leaks == 0,
        "totalLeaks": total_leaks,
        "leakageByAxis": {k: len(v) for k, v in leak_hits.items()},
        "leakageSamples": {k: v for k, v in leak_hits.items() if v},
    }
    if warmstart_stats is not None:
        report["warmstartSft"] = {
            "outputFile": None if audit_only else str(warmstart_sft_output),
            "rowsWritten": 0 if audit_only else sft_rows_written,
            "sizeBytes": 0 if audit_only else sft_bytes_written,
            "sha256": None if audit_only else sft_hasher.hexdigest(),
            **warmstart_stats,
        }

    if not audit_only and manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


# Backward-compatible alias
build_or_audit_stage13_18lang = build_or_audit_stage13_16lang


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=MAIN_RUNS_ROOT / "messy-v11-stage13" / "stage13-18lang-merged.jsonl",
        help="Destination JSONL path (ignored when --audit-only is set)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest JSON output path (default: <output_dir>/stage13-18lang-manifest.json)",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Stream-audit all shards vs all 4 frozen benchmarks without writing the merged ~1 GB file",
    )
    parser.add_argument(
        "--polyglot-val-count",
        type=int,
        default=0,
        help="Optional component-disjoint polyglot validation slice size (default 0 preserves core_260 untouched)",
    )
    parser.add_argument(
        "--warmstart-sft-output",
        type=Path,
        default=None,
        help="Optional destination JSONL for the ~1,500-row replay-mixed warm-start SFT subset (skipped under --audit-only)",
    )
    parser.add_argument(
        "--warmstart-sft-count",
        type=int,
        default=1500,
        help="Target row count for --warmstart-sft-output (default: 1500)",
    )
    args = parser.parse_args(argv)

    manifest_path = args.manifest or (args.output.parent / "stage13-18lang-manifest.json")
    report = build_or_audit_stage13_16lang(
        shards=default_input_shards(),
        benchmarks=default_frozen_benchmarks(),
        output_path=args.output,
        manifest_path=manifest_path,
        audit_only=args.audit_only,
        polyglot_val_count=args.polyglot_val_count,
        warmstart_sft_output=args.warmstart_sft_output,
        warmstart_sft_count=args.warmstart_sft_count,
    )
    print(json.dumps(report, indent=2))
    if (
        report["duplicateIds"] != 0
        or report["duplicateTaskHashes"] != 0
        or not report["zeroLeakage"]
        or report["polyglotValComponentOverlap"] != 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
