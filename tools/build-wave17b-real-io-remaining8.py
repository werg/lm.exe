#!/usr/bin/env python3
"""Wave 17B & RealPolyglotBench v2 Part 2 + Full 15-Language Merger, 18/18 Bridge Health,
100% Live-Bridge Replay, Exact 65,536-Token Inkling Preflight, and Streaming 5-Axis + OSS-Repo
Zero-Leakage Auditor.

Outputs:
  - runs/wave17b-real-io-remaining8/{wave17b-real-io-remaining8.jsonl, manifest.json, audit.json}
  - runs/real-polyglot-bench-v2/{part2-remaining8.jsonl, benchmark_full_15lang.jsonl, manifest_v2_full.json, audit_v2_full.json}
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
_TOOLS_DIR = str(_REPO_ROOT / "tools")
for _p in (_TRAINING_DIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_merge_audit_mod() -> Any:
    spec = importlib.util.spec_from_file_location("merge_audit_wave17a", _REPO_ROOT / "tools" / "merge-audit-wave17a.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m17a = _load_merge_audit_mod()
_json_compact = _m17a._json_compact
_load_jsonl = _m17a._load_jsonl
_sha256_file = _m17a._sha256_file
_sha256_text = _m17a._sha256_text
run_inkling_preflight = _m17a.run_inkling_preflight
run_live_bridge_replay = _m17a.run_live_bridge_replay
from wave17b_oss_lib import (  # noqa: E402
    DEFAULT_BENCH_SHARDS_DIR,
    DEFAULT_TRAIN_SHARDS_DIR,
    cleanup_tmp_oss,
)

LANG_ORDER_8 = ("bash", "perl", "lua", "tcl", "awk", "jq", "sql", "wasm")

ALL_LEAKAGE_REFS = [
    _REPO_ROOT / "runs" / "realexecbench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-ext" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-fp" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "messy-v11-stage13" / "stage13-oss-only.jsonl",
    _REPO_ROOT / "runs" / "wave13a-tcl-awk" / "wave13a-tcl-awk.jsonl",
    _REPO_ROOT / "runs" / "wave13b-targeted-bottlenecks" / "wave13b-targeted-bottlenecks.jsonl",
    _REPO_ROOT / "runs" / "wave13c-wasm-lua-jq" / "wave13c-wasm-lua-jq.jsonl",
    _REPO_ROOT / "runs" / "wave14-zig-osswasm" / "wave14-zig-osswasm.jsonl",
    _REPO_ROOT / "runs" / "wave15-deep-oss-fullstack" / "wave15-deep-oss-fullstack.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "wave16-typedfp-longpolyglot.jsonl",
    _REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot.jsonl",
    _REPO_ROOT / "runs" / "specexecbench-v1" / "benchmark.jsonl",
]


def _extract_oss_repo(row: dict[str, Any]) -> str:
    m = row.get("metadata") or {}
    t = row.get("task") or {}
    for k in ("oss_repo", "repo", "sourceRepo"):
        v = m.get(k) or t.get(k)
        if isinstance(v, str) and "/" in v:
            return v.strip().lower()
    return ""


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")


def run_zero_leakage_audit_with_oss_repo(
    rows: list[dict[str, Any]],
    ref_paths: list[Path],
    *,
    peer_rows: list[dict[str, Any]] | None = None,
    peer_label: str = "wave17b-train",
) -> dict[str, Any]:
    my_ids = {str(r["id"]) for r in rows}
    my_fams = {str(r["family"]) for r in rows}
    my_sh = {str(r["sourceHash"]) for r in rows if r.get("sourceHash")}
    my_th = {str(r.get("taskHash") or _sha256_text(_json_compact(r["task"]))) for r in rows}
    my_sc = {str(r["split_component"]) for r in rows if r.get("split_component")}
    my_repos = {rp for rp in (_extract_oss_repo(r) for r in rows) if rp}

    def _scan_iterable(it: Any) -> dict[str, Any]:
        ov: dict[str, set[str]] = {
            "id": set(),
            "family": set(),
            "sourceHash": set(),
            "taskHash": set(),
            "split_component": set(),
            "oss_repo": set(),
        }
        scanned = 0
        for rec in it:
            scanned += 1
            rid = str(rec.get("id") or "")
            if rid in my_ids:
                ov["id"].add(rid)
            fam = str(rec.get("family") or "")
            if fam in my_fams:
                ov["family"].add(fam)
            sh = str(rec.get("sourceHash") or "")
            if sh and sh in my_sh:
                ov["sourceHash"].add(sh)
            th = str(rec.get("taskHash") or "")
            if th and th in my_th:
                ov["taskHash"].add(th)
            sc = str(rec.get("split_component") or "")
            if sc and sc in my_sc:
                ov["split_component"].add(sc)
            rr = _extract_oss_repo(rec)
            if rr and rr in my_repos:
                ov["oss_repo"].add(rr)
        leaks = sum(len(v) for v in ov.values())
        return {
            "rowsScanned": scanned,
            "leaks": leaks,
            "overlaps": {k: sorted(v)[:20] for k, v in ov.items()},
        }

    per_ref: dict[str, Any] = {}
    total_leaks = 0
    for rp in ref_paths:
        key = str(rp)
        if not rp.is_file():
            per_ref[key] = {"exists": False, "rowsScanned": 0, "leaks": 0, "overlaps": {}}
            continue
        def _iter_file(p: Path = rp) -> Any:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        yield json.loads(s)
        res = _scan_iterable(_iter_file())
        per_ref[key] = {"exists": True, **res}
        total_leaks += res["leaks"]

    if peer_rows is not None:
        res = _scan_iterable(peer_rows)
        per_ref[peer_label] = {"exists": True, **res}
        total_leaks += res["leaks"]

    return {
        "totalLeaks": total_leaks,
        "uniqueOssRepos": len(my_repos),
        "ossRepos": sorted(my_repos),
        "references": per_ref,
    }


def _summarize_pack(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    by_lang = Counter(str((r.get("task") or {}).get("language") or r.get("language") or "?") for r in rows)
    by_track = Counter(str(r.get("track") or (r.get("metadata") or {}).get("track") or "?") for r in rows)
    repos = sorted({rp for rp in (_extract_oss_repo(r) for r in rows) if rp})
    pairs = {str(r.get("pairId") or (r.get("metadata") or {}).get("pairId") or "") for r in rows}
    pairs.discard("")
    handovers = sum(
        1 for r in rows if (r.get("task") or {}).get("enableHandover") or (r.get("metadata") or {}).get("enableHandover")
    )
    strace_rows = sum(1 for r in rows if (r.get("metadata") or {}).get("straceChronologicalCapture"))
    wasm_formats = Counter(
        str((r.get("task") or {}).get("format") or (r.get("metadata") or {}).get("format"))
        for r in rows
        if (r.get("task") or {}).get("language") == "wasm"
    )
    return {
        "label": label,
        "totalTasks": len(rows),
        "uniquePairs": len(pairs),
        "uniqueOssRepos": len(repos),
        "handoverTasks": handovers,
        "straceChronologicalTasks": strace_rows,
        "byLanguage": dict(sorted(by_lang.items())),
        "byTrack": dict(sorted(by_track.items())),
        "wasmFormats": dict(sorted(wasm_formats.items())),
        "ossRepos": repos,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-shards", action="store_true", help="Re-run all 8 per-language builders before merging")
    ap.add_argument(
        "--part1-path",
        type=Path,
        default=_REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "part1-strace.jsonl",
    )
    args = ap.parse_args()

    if args.rebuild_shards:
        py = sys.executable
        for lang in ("bash", "perl", "lua", "tcl", "awk", "jq", "sql"):
            subprocess.run([py, str(_REPO_ROOT / "tools" / f"wave17b_lang_{lang}.py")], check=True)
        subprocess.run(["node", str(_REPO_ROOT / "tools" / "wave17b_lang_wasm.mjs")], check=True)
        cleanup_tmp_oss()

    train_rows: list[dict[str, Any]] = []
    part2_rows: list[dict[str, Any]] = []
    for lang in LANG_ORDER_8:
        t_shard = DEFAULT_TRAIN_SHARDS_DIR / f"{lang}.jsonl"
        b_shard = DEFAULT_BENCH_SHARDS_DIR / f"{lang}.jsonl"
        tr = _load_jsonl(t_shard)
        br = _load_jsonl(b_shard)
        print(f"[merge] {lang:5s}: train={len(tr):2d} bench_part2={len(br):2d}", file=sys.stderr)
        train_rows.extend(tr)
        part2_rows.extend(br)

    part1_rows = _load_jsonl(args.part1_path)
    full_bench_rows = [*part1_rows, *part2_rows]

    train_out = _REPO_ROOT / "runs" / "wave17b-real-io-remaining8" / "wave17b-real-io-remaining8.jsonl"
    part2_out = _REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "part2-remaining8.jsonl"
    full_out = _REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "benchmark_full_15lang.jsonl"

    # 1. Live-Bridge Replay (18/18 Bridge Health + 100% Replay)
    train_replay = run_live_bridge_replay(train_rows, "wave17b-train")
    part2_replay = run_live_bridge_replay(part2_rows, "bench-v2-part2")
    part1_replay = run_live_bridge_replay(part1_rows, "bench-v2-part1-strace")

    # 2. Exact 65,536-token Inkling Preflight
    train_inkling = run_inkling_preflight(train_rows, "wave17b-train", max_context=65536)
    part2_inkling = run_inkling_preflight(part2_rows, "bench-v2-part2", max_context=65536)
    part1_inkling = run_inkling_preflight(part1_rows, "bench-v2-part1-strace", max_context=65536)

    # Write final JSONL files (including Inkling token metadata)
    _write_jsonl(train_rows, train_out)
    _write_jsonl(part2_rows, part2_out)
    _write_jsonl(full_bench_rows, full_out)

    # 3. Streaming 5-axis + oss_repo 0-Leakage Audit
    train_leakage = run_zero_leakage_audit_with_oss_repo(
        train_rows,
        ALL_LEAKAGE_REFS,
        peer_rows=full_bench_rows,
        peer_label="real-polyglot-bench-v2-full-15lang",
    )
    part2_leakage = run_zero_leakage_audit_with_oss_repo(
        part2_rows,
        ALL_LEAKAGE_REFS,
        peer_rows=[*train_rows, *part1_rows],
        peer_label="wave17b-train+bench-v2-part1",
    )
    full_leakage = run_zero_leakage_audit_with_oss_repo(
        full_bench_rows,
        ALL_LEAKAGE_REFS,
        peer_rows=train_rows,
        peer_label="wave17b-train",
    )

    now = datetime.now(timezone.utc).isoformat()
    train_manifest = {
        "createdAt": now,
        "file": train_out.name,
        "sha256": _sha256_file(train_out),
        **_summarize_pack(train_rows, "wave17b-real-io-remaining8"),
        "liveBridgeReplay": train_replay,
        "inklingPreflight": train_inkling,
        "zeroLeakageTotalLeaks": train_leakage["totalLeaks"],
    }
    train_audit = {
        "createdAt": now,
        "pack": "wave17b-real-io-remaining8",
        "liveBridgeReplay": train_replay,
        "inklingPreflight": train_inkling,
        "zeroLeakageAudit": train_leakage,
    }
    (train_out.parent / "manifest.json").write_text(json.dumps(train_manifest, indent=2) + "\n", encoding="utf-8")
    (train_out.parent / "audit.json").write_text(json.dumps(train_audit, indent=2) + "\n", encoding="utf-8")

    bench_manifest = {
        "createdAt": now,
        "part1File": args.part1_path.name,
        "part2File": part2_out.name,
        "part2Sha256": _sha256_file(part2_out),
        "fullFile": full_out.name,
        "fullSha256": _sha256_file(full_out),
        "part1Summary": _summarize_pack(part1_rows, "real-polyglot-bench-v2-part1-strace"),
        "part2Summary": _summarize_pack(part2_rows, "real-polyglot-bench-v2-part2-remaining8"),
        "full15LangSummary": _summarize_pack(full_bench_rows, "real-polyglot-bench-v2-full-15lang"),
        "part1ReplayPassed": f"{part1_replay['passed']}/{part1_replay['total']}",
        "part2ReplayPassed": f"{part2_replay['passed']}/{part2_replay['total']}",
        "part2InklingPassed": f"{part2_inkling['passed']}/{part2_inkling['checked']}",
        "part1InklingPassed": f"{part1_inkling['passed']}/{part1_inkling['checked']}",
        "part2ZeroLeakageTotalLeaks": part2_leakage["totalLeaks"],
        "fullZeroLeakageTotalLeaks": full_leakage["totalLeaks"],
    }
    bench_audit = {
        "createdAt": now,
        "benchmark": "real-polyglot-bench-v2-full-15lang",
        "part1LiveBridgeReplay": part1_replay,
        "part2LiveBridgeReplay": part2_replay,
        "part1InklingPreflight": part1_inkling,
        "part2InklingPreflight": part2_inkling,
        "part2ZeroLeakageAudit": part2_leakage,
        "fullZeroLeakageAudit": full_leakage,
    }
    (full_out.parent / "manifest_v2_full.json").write_text(json.dumps(bench_manifest, indent=2) + "\n", encoding="utf-8")
    (full_out.parent / "audit_v2_full.json").write_text(json.dumps(bench_audit, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "train": {
            "tasks": len(train_rows),
            "repos": train_manifest["uniqueOssRepos"],
            "pairs": train_manifest["uniquePairs"],
            "handovers": train_manifest["handoverTasks"],
            "replay": f"{train_replay['passed']}/{train_replay['total']}",
            "inkling": f"{train_inkling['passed']}/{train_inkling['checked']}",
            "leaks": train_leakage["totalLeaks"],
        },
        "benchPart2": {
            "tasks": len(part2_rows),
            "repos": bench_manifest["part2Summary"]["uniqueOssRepos"],
            "pairs": bench_manifest["part2Summary"]["uniquePairs"],
            "handovers": bench_manifest["part2Summary"]["handoverTasks"],
            "replay": f"{part2_replay['passed']}/{part2_replay['total']}",
            "inkling": f"{part2_inkling['passed']}/{part2_inkling['checked']}",
            "leaks": part2_leakage["totalLeaks"],
        },
        "benchFull15Lang": {
            "tasks": len(full_bench_rows),
            "languages": len(bench_manifest["full15LangSummary"]["byLanguage"]),
            "repos": bench_manifest["full15LangSummary"]["uniqueOssRepos"],
            "pairs": bench_manifest["full15LangSummary"]["uniquePairs"],
            "part1Replay": f"{part1_replay['passed']}/{part1_replay['total']}",
            "part2Replay": f"{part2_replay['passed']}/{part2_replay['total']}",
            "leaks": full_leakage["totalLeaks"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
