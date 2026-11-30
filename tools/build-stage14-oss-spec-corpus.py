#!/usr/bin/env python3
"""Build Stage 14 100%-Real-OSS 18-Language + spec_to_exec SFT & RL datasets with 0-leakage & 65K Inkling preflight."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.adapter import TinkerAdapter
from tinker_js.runner import expand_handover_sft_examples, split_examples, task_metadata

FROZEN_BENCHMARKS = [
    _REPO_ROOT / "runs/realexecbench-v1/benchmark.jsonl",
    _REPO_ROOT / "runs/polyglot-bench-v1/benchmark.jsonl",
    _REPO_ROOT / "runs/polyglot-bench-v1-ext/benchmark.jsonl",
    _REPO_ROOT / "runs/polyglot-bench-v1-fp/benchmark.jsonl",
    _REPO_ROOT / "runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl",
    _REPO_ROOT / "runs/spec-exec-bench-v1/benchmark.jsonl",
]

MAX_CTX = 65536


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                yield json.loads(s)


def _row_lang(row: dict[str, Any]) -> str:
    task = row.get("task") or {}
    return str(row.get("language") or task.get("language") or "js").lower()


def _row_oss_repo(row: dict[str, Any]) -> str | None:
    for d in (row.get("metadata") or {}, (row.get("task") or {}).get("metadata") or {}):
        if isinstance(d, dict):
            for k in ("oss_repo", "repo"):
                v = d.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip().lower()
    return None


def _row_keys(row: dict[str, Any]) -> list[str]:
    """Exact split-component union-find keys matching runner.py's split_rows()."""
    task = row.get("task") or {}
    meta = task_metadata(row)
    keys: list[str] = []
    fams: set[str] = set()
    fam = row.get("family") or task.get("family")
    if isinstance(fam, str) and fam:
        fams.add(fam)
    for declared in (row.get("ancestors") or [], task.get("ancestors") or [], meta.get("lineage") or []):
        for name in declared:
            if isinstance(name, str) and name:
                fams.add(name)
    for name in sorted(fams):
        keys.append(f"family:{name}")
    hashes: set[str] = set()
    if isinstance(row.get("sourceHash"), str) and row["sourceHash"]:
        hashes.add(row["sourceHash"])
    for declared in (row.get("sourceHashes") or [], task.get("sourceHashes") or [], meta.get("sourceHashes") or []):
        for h in declared:
            if isinstance(h, str) and h:
                hashes.add(h)
    for h in sorted(hashes):
        keys.append(f"sourceHash:{h}")
    tpl = meta.get("template")
    if isinstance(tpl, str) and tpl:
        keys.append(f"template:{tpl}")
    return keys or [f"id:{row.get('id', '')}"]


def _collect_frozen_exclusions() -> tuple[set[str], set[str], set[str], set[str]]:
    ids: set[str] = set()
    fams: set[str] = set()
    hashes: set[str] = set()
    repos: set[str] = set()
    for bp in FROZEN_BENCHMARKS:
        if not bp.is_file():
            print(f"[stage14] WARNING: missing frozen benchmark {bp}", file=sys.stderr)
            continue
        cnt = 0
        for row in _iter_jsonl(bp):
            cnt += 1
            if row.get("id"):
                ids.add(str(row["id"]))
            fam = row.get("family") or (row.get("task") or {}).get("family")
            if fam:
                fams.add(str(fam))
            if row.get("sourceHash"):
                hashes.add(str(row["sourceHash"]))
            for h in row.get("sourceHashes") or []:
                if h:
                    hashes.add(str(h))
            # Only exclude oss_repo for v2 & spec-exec-bench where oss_repo is unique per benchmark family
            if bp.parent.name in ("real-polyglot-bench-v2",):
                r = _row_oss_repo(row)
                if r:
                    repos.add(r)
        print(f"[stage14] loaded frozen benchmark {bp.parent.name}/{bp.name}: {cnt} rows", flush=True)
    return ids, fams, hashes, repos


def _is_unfair_spec_to_exec_row(row: dict[str, Any]) -> bool:
    """Filter out spec_to_exec rows backed by unit-test wrappers with un-inferrable import-time side effects."""
    task = row.get("task") or {}
    meta = task.get("metadata") or {}
    if meta.get("taskMode") != "spec_to_exec":
        return False
    src = str(task.get("source") or "")
    rid = str(row.get("id") or "")
    # Unit-test wrappers (`def run(pos_args, kw_args): return _target_fn(...)`) often trigger hidden
    # library-import env.get / platform.random calls that are never part of the NL spec.
    if "def run(pos_args, kw_args):" in src or "-ut-" in rid:
        return True
    return False


def _prune_scripted_spec_tools(row: dict[str, Any]) -> dict[str, Any]:
    """On non-stateful spec_to_exec rows, prune unused tools (e.g. dangling fs.exists) from tool_declare."""
    task = row.get("task") or {}
    meta = task.get("metadata") or {}
    if meta.get("taskMode") != "spec_to_exec" or task.get("worldMode") == "stateful":
        return row
    calls = (task.get("fixture") or {}).get("calls") or []
    used_ops = {str(c.get("operation") or "") for c in calls if isinstance(c, dict)}
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not used_ops:
        return row
    for msg in msgs:
        if msg.get("role") == "tool_declare" and isinstance(msg.get("content"), str):
            try:
                decls = json.loads(msg["content"])
                if isinstance(decls, list):
                    kept = [
                        d for d in decls
                        if isinstance(d, dict) and str((d.get("function") or {}).get("name") or "") in used_ops
                    ]
                    if kept:
                        msg["content"] = json.dumps(kept, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                pass
    return row


def _overlaps_frozen(row: dict[str, Any], f_ids: set[str], f_fams: set[str], f_hashes: set[str], f_repos: set[str]) -> bool:
    if str(row.get("id") or "") in f_ids:
        return True
    fam = str(row.get("family") or (row.get("task") or {}).get("family") or "")
    if fam in f_fams:
        return True
    sh = str(row.get("sourceHash") or "")
    if sh in f_hashes:
        return True
    for h in row.get("sourceHashes") or []:
        if str(h) in f_hashes:
            return True
    repo = _row_oss_repo(row)
    if repo and repo in f_repos:
        return True
    return False


def _enforce_disjoint_val_train(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop any train row sharing a union-find split component with any validation row."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    all_rows = val_rows + train_rows
    for row in all_rows:
        ks = _row_keys(row)
        first = ks[0]
        parent.setdefault(first, first)
        for k in ks[1:]:
            parent.setdefault(k, k)
            union(first, k)

    val_roots = {find(_row_keys(r)[0]) for r in val_rows}
    kept_train: list[dict[str, Any]] = []
    dropped = 0
    for r in train_rows:
        if find(_row_keys(r)[0]) in val_roots:
            dropped += 1
            continue
        kept_train.append(r)
    if dropped:
        print(f"[stage14] dropped {dropped} train rows sharing split component with validation", flush=True)
    return kept_train


def _preflight_sft_rows(rows: list[dict[str, Any]], adapter: TinkerAdapter) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        try:
            segs = expand_handover_sft_examples(row)
            ok = True
            for seg in segs:
                datums = adapter.render_sft(seg["messages"])
                if not datums:
                    ok = False
                    break
            if ok:
                kept.append(row)
            else:
                dropped += 1
        except Exception as exc:
            dropped += 1
            print(f"[stage14] sft preflight drop {row.get('id')}: {exc}", file=sys.stderr)
    return kept, dropped


def main() -> int:
    out_dir = _REPO_ROOT / "runs/messy-v12-stage14"
    out_dir.mkdir(parents=True, exist_ok=True)

    f_ids, f_fams, f_hashes, f_repos = _collect_frozen_exclusions()

    # 1. Build unified validation set: core_260 (minus any SpecExecBench/v2 overlap) + 40 spec_to_exec val
    val_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    stage13_path = _REPO_ROOT / "runs/messy-v11-stage13/stage13-oss-only.jsonl"
    wave18_rl_path = _REPO_ROOT / "runs/wave18-spec-to-exec/rl.jsonl"
    wave18_sft_path = _REPO_ROOT / "runs/wave18-spec-to-exec/sft.jsonl"
    wave17a_path = _REPO_ROOT / "runs/wave17a-real-io-polyglot/wave17a-real-io-polyglot-strace.jsonl"
    wave17b_path = _REPO_ROOT / "runs/wave17b-real-io-remaining8/wave17b-real-io-remaining8.jsonl"
    s13_sft_path = _REPO_ROOT / "runs/messy-v11-stage13/stage13-oss-warmstart-sft.jsonl"

    core_val_count = 0
    for row in _iter_jsonl(stage13_path):
        if row.get("split") != "validation":
            continue
        if _overlaps_frozen(row, f_ids, f_fams, f_hashes, f_repos):
            continue
        row["split"] = "validation"
        val_rows.append(row)
        seen_ids.add(str(row["id"]))
        core_val_count += 1

    # Pick up to 40 diverse spec_to_exec validation rows (balanced across languages)
    spec_val_candidates: list[dict[str, Any]] = []
    for row in _iter_jsonl(wave18_rl_path):
        if row.get("split") != "validation":
            continue
        if _overlaps_frozen(row, f_ids, f_fams, f_hashes, f_repos) or _is_unfair_spec_to_exec_row(row):
            continue
        if str(row["id"]) in seen_ids:
            continue
        row["split"] = "validation"
        spec_val_candidates.append(_prune_scripted_spec_tools(row))

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in spec_val_candidates:
        by_lang[_row_lang(r)].append(r)
    spec_val_picked: list[dict[str, Any]] = []
    langs = sorted(by_lang.keys())
    idx = 0
    while len(spec_val_picked) < 40 and any(by_lang.values()):
        lg = langs[idx % len(langs)]
        idx += 1
        if by_lang[lg]:
            r = by_lang[lg].pop(0)
            spec_val_picked.append(r)
            seen_ids.add(str(r["id"]))
    val_rows.extend(spec_val_picked)
    print(f"[stage14] validation rows: {len(val_rows)} (core_oss={core_val_count}, spec_to_exec={len(spec_val_picked)})", flush=True)

    # 2. Build Stage 14A Warm-Start SFT train rows
    sft_train: list[dict[str, Any]] = []
    sft_seen: set[str] = set(seen_ids)

    def _add_sft(path: Path, label: str, limit: int | None = None, filter_fn=None) -> int:
        added = 0
        for row in _iter_jsonl(path):
            if row.get("split") == "validation":
                continue
            rid = str(row.get("id") or "")
            if not rid or rid in sft_seen:
                continue
            if _overlaps_frozen(row, f_ids, f_fams, f_hashes, f_repos) or _is_unfair_spec_to_exec_row(row):
                continue
            if filter_fn is not None and not filter_fn(row):
                continue
            row["split"] = "train"
            sft_train.append(_prune_scripted_spec_tools(row))
            sft_seen.add(rid)
            added += 1
            if limit is not None and added >= limit:
                break
        print(f"[stage14] SFT source {label}: +{added} rows", flush=True)
        return added

    _add_sft(wave18_sft_path, "wave18-spec-to-exec-sft")
    _add_sft(wave17a_path, "wave17a-strace-7lang")
    _add_sft(wave17b_path, "wave17b-strace-8lang")
    # Anchor JS/TS/Py real-OSS handover & multi-file rows from Stage 13A SFT
    _add_sft(
        s13_sft_path,
        "stage13a-js-ts-py-handover-anchor",
        limit=220,
        filter_fn=lambda r: _row_lang(r) in ("js", "ts", "py"),
    )

    sft_train = _enforce_disjoint_val_train(sft_train, val_rows)

    print(f"[stage14] Running exact 65,536-token Inkling SFT preflight on {len(sft_train)} rows...", flush=True)
    adapter = TinkerAdapter({"model": "thinkingmachines/Inkling-2-Mini:peft:65536:free", "max_context_tokens": MAX_CTX})
    sft_train, sft_dropped = _preflight_sft_rows(sft_train, adapter)
    print(f"[stage14] SFT preflight complete: kept={len(sft_train)}, dropped_over_65k={sft_dropped}", flush=True)

    sft_out = out_dir / "stage14a-warmstart-sft.jsonl"
    with sft_out.open("w", encoding="utf-8") as fh:
        for r in sft_train:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    # 3. Build Stage 14B Unified 18-Language Real-OSS + spec_to_exec RL corpus
    rl_train: list[dict[str, Any]] = []
    rl_seen: set[str] = set(seen_ids)

    def _add_rl(path: Path, label: str) -> int:
        added = 0
        for row in _iter_jsonl(path):
            if row.get("split") == "validation":
                continue
            rid = str(row.get("id") or "")
            if not rid or rid in rl_seen:
                continue
            if _overlaps_frozen(row, f_ids, f_fams, f_hashes, f_repos) or _is_unfair_spec_to_exec_row(row):
                continue
            row["split"] = "train"
            rl_train.append(_prune_scripted_spec_tools(row))
            rl_seen.add(rid)
            added += 1
        print(f"[stage14] RL source {label}: +{added} rows", flush=True)
        return added

    _add_rl(wave17a_path, "wave17a-strace-7lang")
    _add_rl(wave17b_path, "wave17b-strace-8lang")
    _add_rl(wave18_rl_path, "wave18-spec-to-exec-rl")
    _add_rl(stage13_path, "stage13-oss-base")

    rl_train = _enforce_disjoint_val_train(rl_train, val_rows)

    rl_out = out_dir / "stage14b-rl.jsonl"
    with rl_out.open("w", encoding="utf-8") as fh:
        for r in rl_train:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Verify both SFT and RL datasets pass runner.split_examples() with zero split-component contradictions
    sft_splits, _ = split_examples(sft_train + val_rows, 17, 0.0, 0.0)
    rl_splits, _ = split_examples(rl_train + val_rows, 17, 0.0, 0.0)
    print(
        f"[stage14] runner.split_examples verified: SFT(train={len(sft_splits['train'])}, val={len(sft_splits['validation'])}) "
        f"RL(train={len(rl_splits['train'])}, val={len(rl_splits['validation'])})",
        flush=True,
    )

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        lang_counts = Counter(_row_lang(r) for r in rows)
        spec_count = sum(1 for r in rows if ((r.get("task") or {}).get("metadata") or {}).get("taskMode") == "spec_to_exec")
        ho_count = sum(1 for r in rows if (r.get("task") or {}).get("enableHandover"))
        return {
            "count": len(rows),
            "languages": dict(sorted(lang_counts.items())),
            "num_languages": len(lang_counts),
            "spec_to_exec_rows": spec_count,
            "handover_rows": ho_count,
        }

    manifest = {
        "stage": "stage14-18lang-oss-and-spec-to-exec",
        "frozen_benchmarks_excluded": [str(p.relative_to(_REPO_ROOT)) for p in FROZEN_BENCHMARKS if p.is_file()],
        "sft_train": _summarize(sft_train),
        "sft_dropped_over_65k": sft_dropped,
        "rl_train": _summarize(rl_train),
        "validation": _summarize(val_rows),
        "files": {
            "sft": str(sft_out.relative_to(_REPO_ROOT)),
            "rl": str(rl_out.relative_to(_REPO_ROOT)),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
