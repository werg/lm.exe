#!/usr/bin/env python3
"""Wave 22: Real-OSS Lean 4 & Dafny Corpus + Disjoint Frozen `FormalExecBench v1` Merger & Auditor.

Merges:
  - Train shards (`lean.jsonl`, `dafny.jsonl`) -> `runs/wave22-formal-oss/wave22-formal-oss.jsonl`
  - Eval shards  (`lean.jsonl`, `dafny.jsonl`) -> `runs/formal-exec-bench-v1/benchmark.jsonl`

Runs on BOTH corpora:
  1. 100% live-Bridge replay audit (`Bridge.request("audit", ...)`),
  2. Exact 65,536-token Inkling SFT preflight (full transcript + expanded handover segments),
  3. 6-axis (`id`, `family`, `sourceHash`, `taskHash`, `split_component`, `oss_repo`) 0-leakage audit:
     - strict 0 overlap between `wave22-formal-oss.jsonl` and `formal-exec-bench-v1/benchmark.jsonl`,
     - strict 0 overlap against ALL earlier frozen benchmarks and ALL earlier waves.

Outputs:
  - `runs/wave22-formal-oss/wave22-formal-oss.jsonl`
  - `runs/wave22-formal-oss/manifest.json`
  - `runs/wave22-formal-oss/audit.json`
  - `runs/formal-exec-bench-v1/benchmark.jsonl`
  - `runs/formal-exec-bench-v1/manifest.json`
  - `runs/formal-exec-bench-v1/audit.json`
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_w19 = _load_mod("build_wave19_mod", _REPO_ROOT / "tools" / "build-wave19-bottleneck-oss.py")
_w21 = _load_mod("build_wave21_mod", _REPO_ROOT / "tools" / "build-wave21-targeted-oss.py")

from wave22_oss_lib import (  # noqa: E402
    WAVE22_EVAL_NAME,
    WAVE22_EXCLUDED_REFS,
    WAVE22_TRAIN_NAME,
    extract_oss_repo,
)

LANG_ORDER = ("lean", "dafny")


def _load_shards(shards_dir: Path, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lang in LANG_ORDER:
        shard = shards_dir / f"{lang}.jsonl"
        if not shard.is_file():
            continue
        lr = _w19._load_jsonl(shard)
        print(f"[{label} merge] {lang:6s}: {len(lr):3d} rows", file=sys.stderr, flush=True)
        rows.extend(lr)
    if not rows:
        raise RuntimeError(f"No shard rows found in {shards_dir}")
    seen_ids: set[str] = set()
    for r in rows:
        rid = str(r["id"])
        if rid in seen_ids:
            raise RuntimeError(f"Duplicate task id in {label}: {rid}")
        seen_ids.add(rid)
    return rows


def _audit_cross_split(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _axes(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        return {
            "id": {str(r.get("id") or "") for r in rows} - {""},
            "family": {str(r.get("family") or (r.get("task") or {}).get("family") or "") for r in rows} - {""},
            "sourceHash": {str(r.get("sourceHash") or "") for r in rows} - {""},
            "taskHash": {str(r.get("taskHash") or "") for r in rows} - {""},
            "split_component": {str(r.get("split_component") or "") for r in rows} - {""},
            "oss_repo": {extract_oss_repo(r) for r in rows} - {""},
        }

    tr_ax = _axes(train_rows)
    ev_ax = _axes(eval_rows)
    overlaps = {k: sorted(tr_ax[k] & ev_ax[k]) for k in tr_ax}
    total = sum(len(v) for v in overlaps.values())
    return {
        "totalLeaks": total,
        "trainOssRepos": sorted(tr_ax["oss_repo"]),
        "evalOssRepos": sorted(ev_ax["oss_repo"]),
        "overlaps": overlaps,
    }


def _audit_and_write_corpus(
    rows: list[dict[str, Any]],
    *,
    label: str,
    schema_prefix: str,
    out_dir: Path,
    out_filename: str,
    cross_split_audit: dict[str, Any],
    external_refs: list[Path],
) -> dict[str, Any]:
    print(f"[{label}] Running 100% live-bridge replay on {len(rows)} rows...", file=sys.stderr, flush=True)
    replay_audit = _w19.run_live_bridge_replay(rows, label=label)
    if replay_audit["failed"] > 0:
        raise RuntimeError(
            f"{label} live-bridge replay failed on {replay_audit['failed']} rows: {replay_audit.get('errors', [])[:5]}"
        )

    print(f"[{label}] Running exact 65,536-token Inkling SFT preflight...", file=sys.stderr, flush=True)
    preflight = _w19.run_inkling_preflight_with_handover_expansion(rows, label=label, max_context=65536)
    if preflight["failed"] > 0:
        raise RuntimeError(f"{label} 65K preflight failed: {preflight['errors'][:5]}")

    print(
        f"[{label}] Running 6-axis 0-leakage audit across {len(external_refs)} earlier corpora...",
        file=sys.stderr,
        flush=True,
    )
    leak_audit = _w21._audit_6axis(rows, external_refs)
    if leak_audit["totalLeaks"] > 0:
        raise RuntimeError(f"{label} external leakage audit FAILED: {leak_audit['totalLeaks']} leaks!")

    out_jsonl = out_dir / out_filename
    _w19._write_jsonl(rows, out_jsonl)

    by_lang = Counter(str((r.get("task") or {}).get("language") or "?") for r in rows)
    repos_by_lang: dict[str, set[str]] = {}
    dafny_total = 0
    dafny_verified = 0
    for r in rows:
        lang = str((r.get("task") or {}).get("language") or "?")
        rp = extract_oss_repo(r)
        if rp:
            repos_by_lang.setdefault(lang, set()).add(rp)
        if lang == "dafny":
            dafny_total += 1
            if (r.get("metadata") or {}).get("dafny_verified"):
                dafny_verified += 1
    handovers = sum(1 for r in rows if (r.get("metadata") or {}).get("enableHandover"))

    manifest = {
        "schema": f"{schema_prefix}-manifest/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "totalTasks": len(rows),
        "byLanguage": dict(sorted(by_lang.items())),
        "uniqueOssRepos": leak_audit["uniqueOssRepos"],
        "ossReposByLanguage": {k: sorted(v) for k, v in sorted(repos_by_lang.items())},
        "handoverTasks": handovers,
        "dafnyVerifiedTasks": dafny_verified,
        "dafnyTotalTasks": dafny_total,
        "sha256": _w19._sha256_file(out_jsonl),
        "bytes": out_jsonl.stat().st_size,
        "output": str(out_jsonl),
    }
    audit_doc = {
        "schema": f"{schema_prefix}-audit/v1",
        "passed": True,
        "liveBridgeReplay": replay_audit,
        "inkling65kPreflight": preflight,
        "crossSplitZeroLeakage": cross_split_audit,
        "zeroLeakage6Axis": leak_audit,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit.json").write_text(json.dumps(audit_doc, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[{label}] COMPLETE!\n"
        f"  Output:   {out_jsonl} ({len(rows)} tasks, {leak_audit['uniqueOssRepos']} repos, {handovers} handovers)\n"
        f"  By lang:  {dict(sorted(by_lang.items()))} (dafny_verified={dafny_verified}/{dafny_total})\n"
        f"  Replay:   {replay_audit['passed']}/{replay_audit['total']} (100%)\n"
        f"  65K:      {preflight['passed']}/{preflight['checked']} (max={preflight['totalTokens']['max']} tok)\n"
        f"  0-Leak:   0 cross-split leaks, 0 leaks across {len(external_refs)} earlier corpora!",
        file=sys.stderr,
        flush=True,
    )
    return {"manifest": manifest, "audit": audit_doc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, default=_REPO_ROOT / "runs" / WAVE22_TRAIN_NAME)
    ap.add_argument("--eval-dir", type=Path, default=_REPO_ROOT / "runs" / WAVE22_EVAL_NAME)
    args = ap.parse_args()

    train_rows = _load_shards(args.train_dir / "shards", WAVE22_TRAIN_NAME)
    eval_rows = _load_shards(args.eval_dir / "shards", WAVE22_EVAL_NAME)

    cross_audit = _audit_cross_split(train_rows, eval_rows)
    if cross_audit["totalLeaks"] > 0:
        raise RuntimeError(f"Train/Eval cross-split leakage FAILED: {cross_audit['overlaps']}")

    _audit_and_write_corpus(
        train_rows,
        label=WAVE22_TRAIN_NAME,
        schema_prefix="wave22-formal-oss",
        out_dir=args.train_dir,
        out_filename=f"{WAVE22_TRAIN_NAME}.jsonl",
        cross_split_audit=cross_audit,
        external_refs=WAVE22_EXCLUDED_REFS,
    )
    _audit_and_write_corpus(
        eval_rows,
        label=WAVE22_EVAL_NAME,
        schema_prefix="formal-exec-bench-v1",
        out_dir=args.eval_dir,
        out_filename="benchmark.jsonl",
        cross_split_audit=cross_audit,
        external_refs=WAVE22_EXCLUDED_REFS,
    )


if __name__ == "__main__":
    main()
