#!/usr/bin/env python3
"""Build Stage 16 100%-Real-OSS 18-Language + Wave 20A/20B (stateful spec_to_exec + deep 65K handover) SFT & RL datasets."""

from __future__ import annotations

from collections import Counter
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
    _REPO_ROOT / "runs/spec-exec-bench-v2/benchmark.jsonl",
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
            raise FileNotFoundError(f"Missing frozen benchmark: {bp}")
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
            if bp.parent.name in ("real-polyglot-bench-v2", "spec-exec-bench-v2"):
                r = _row_oss_repo(row)
                if r:
                    repos.add(r)
        print(f"[stage16] loaded frozen benchmark {bp.parent.name}/{bp.name}: {cnt} rows", flush=True)
    return ids, fams, hashes, repos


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

    for row in val_rows + train_rows:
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
        print(f"[stage16] dropped {dropped} train rows sharing split component with validation", flush=True)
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
            print(f"[stage16] sft preflight drop {row.get('id')}: {exc}", file=sys.stderr)
    return kept, dropped


def main() -> int:
    out_dir = _REPO_ROOT / "runs/messy-v14-stage16"
    out_dir.mkdir(parents=True, exist_ok=True)

    f_ids, f_fams, f_hashes, f_repos = _collect_frozen_exclusions()

    stage15_rl_path = _REPO_ROOT / "runs/messy-v13-stage15/stage15b-rl.jsonl"
    wave17a_path = _REPO_ROOT / "runs/wave17a-real-io-polyglot/wave17a-real-io-polyglot-strace.jsonl"
    wave19_path = _REPO_ROOT / "runs/wave19-bottleneck-oss/wave19-bottleneck-oss.jsonl"
    wave20a_path = _REPO_ROOT / "runs/wave20-spec-and-deep-handover/wave20a-wave19-spec-to-exec.jsonl"
    wave20b_path = _REPO_ROOT / "runs/wave20-spec-and-deep-handover/wave20b-deep-oss-handover.jsonl"

    # 1. Reuse the exact 300-row validation split (core_260 + spec_40) from Stage 15 for clean comparability
    val_rows: list[dict[str, Any]] = []
    val_ids: set[str] = set()
    stage15_train_rows: list[dict[str, Any]] = []
    for row in _iter_jsonl(stage15_rl_path):
        if _overlaps_frozen(row, f_ids, f_fams, f_hashes, f_repos):
            continue
        if row.get("split") == "validation":
            val_rows.append(row)
            val_ids.add(str(row["id"]))
        else:
            stage15_train_rows.append(row)
    print(f"[stage16] loaded Stage 15 base: val={len(val_rows)}, train={len(stage15_train_rows)}", flush=True)

    # 2. Stage 16A Surgical Warm-Start SFT:
    #    Wave 20B (96 deep 65K handover) + Wave 20A (258 Wave 19 spec_to_exec)
    #    + patched Wave 19 C/C++ + patched Wave 17A C/C++/Haskell + clean JS/TS/Py syntax-healing anchor (180)
    sft_train: list[dict[str, Any]] = []
    sft_seen: set[str] = set(val_ids)

    def _add_sft(rows_iter, label: str, limit: int | None = None, filter_fn=None) -> int:
        added = 0
        for row in rows_iter:
            if row.get("split") == "validation":
                continue
            rid = str(row.get("id") or "")
            if not rid or rid in sft_seen:
                continue
            if _overlaps_frozen(row, f_ids, f_fams, f_hashes, f_repos):
                continue
            if filter_fn is not None and not filter_fn(row):
                continue
            row = dict(row)
            row["split"] = "train"
            sft_train.append(row)
            sft_seen.add(rid)
            added += 1
            if limit is not None and added >= limit:
                break
        print(f"[stage16] SFT source {label}: +{added} rows", flush=True)
        return added

    _add_sft(_iter_jsonl(wave20b_path), "wave20b-deep-oss-handover")
    _add_sft(_iter_jsonl(wave20a_path), "wave20a-wave19-spec-to-exec")
    _add_sft(_iter_jsonl(wave19_path), "wave19-patched-strace-c-and-bottlenecks", filter_fn=lambda r: _row_lang(r) in ("c", "zig", "bash", "awk", "lua", "perl"))
    _add_sft(_iter_jsonl(wave17a_path), "wave17a-patched-c-cpp-haskell", filter_fn=lambda r: _row_lang(r) in ("c", "cpp", "haskell"))
    # Balanced JS/TS/Py clean syntax-healing replay anchor (including frontend/DOM, handover, tool-heavy OSS)
    _add_sft(
        stage15_train_rows,
        "stage15-js-ts-py-clean-anchor",
        limit=180,
        filter_fn=lambda r: _row_lang(r) in ("js", "ts", "py")
        and ((r.get("task") or {}).get("metadata") or {}).get("taskMode") != "spec_to_exec",
    )

    sft_train = _enforce_disjoint_val_train(sft_train, val_rows)

    print(f"[stage16] Running exact 65,536-token Inkling SFT preflight on {len(sft_train)} rows...", flush=True)
    adapter = TinkerAdapter({"model": "thinkingmachines/Inkling-2-Mini:peft:65536:free", "max_context_tokens": MAX_CTX})
    sft_train, sft_dropped = _preflight_sft_rows(sft_train, adapter)
    print(f"[stage16] SFT preflight complete: kept={len(sft_train)}, dropped_over_65k={sft_dropped}", flush=True)

    sft_out = out_dir / "stage16a-sft.jsonl"
    with sft_out.open("w", encoding="utf-8") as fh:
        for r in sft_train:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    # 3. Stage 16B Unified 18-Lang Real-OSS + Wave 20A/20B RL Corpus (refreshed Wave 17A/19 take precedence over Stage 15 copies!)
    rl_train: list[dict[str, Any]] = []
    rl_seen: set[str] = set(val_ids)

    def _add_rl(rows_iter, label: str) -> int:
        added = 0
        for row in rows_iter:
            if row.get("split") == "validation":
                continue
            rid = str(row.get("id") or "")
            if not rid or rid in rl_seen:
                continue
            if _overlaps_frozen(row, f_ids, f_fams, f_hashes, f_repos):
                continue
            row = dict(row)
            row["split"] = "train"
            rl_train.append(row)
            rl_seen.add(rid)
            added += 1
        print(f"[stage16] RL source {label}: +{added} rows", flush=True)
        return added

    _add_rl(_iter_jsonl(wave20b_path), "wave20b-deep-oss-handover")
    _add_rl(_iter_jsonl(wave20a_path), "wave20a-wave19-spec-to-exec")
    _add_rl(_iter_jsonl(wave19_path), "wave19-patched-strace")
    _add_rl(_iter_jsonl(wave17a_path), "wave17a-patched-strace")
    _add_rl(stage15_train_rows, "stage15-base-remaining")

    rl_train = _enforce_disjoint_val_train(rl_train, val_rows)

    rl_out = out_dir / "stage16b-rl.jsonl"
    with rl_out.open("w", encoding="utf-8") as fh:
        for r in rl_train:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    sft_rows, _ = split_examples(sft_train + val_rows, 17, 0.0, 0.0)
    rl_rows, _ = split_examples(rl_train + val_rows, 17, 0.0, 0.0)
    print(
        f"[stage16] runner.split_examples verified: SFT(train={sum(r['split']=='train' for r in sft_rows)}, val={sum(r['split']=='validation' for r in sft_rows)}) "
        f"RL(train={sum(r['split']=='train' for r in rl_rows)}, val={sum(r['split']=='validation' for r in rl_rows)})",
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
        "stage": "stage16-18lang-oss-wave20ab-and-patched-strace",
        "frozen_benchmarks_excluded": [str(p.relative_to(_REPO_ROOT)) for p in FROZEN_BENCHMARKS],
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
