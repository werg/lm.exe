#!/usr/bin/env python3
"""Wave 21: Targeted Weak-Language Real-OSS `strace -f` Pack Builder & Auditor.

Merges Wave 21 shards (haskell, tcl, lua, bash, awk, zig), runs:
  1. 100% live-bridge replay verification,
  2. Exact 65,536-token Inkling SFT preflight (full transcript + expanded handover segments),
  3. 6-axis (`id`, `family`, `sourceHash`, `taskHash`, `split_component`, `oss_repo`) 0-leakage audit
     against ALL 7 frozen benchmarks AND Waves 17A/17B/19/20B.

Outputs:
  - runs/wave21-targeted-oss/wave21-targeted-oss.jsonl
  - runs/wave21-targeted-oss/manifest.json
  - runs/wave21-targeted-oss/audit.json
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
from wave21_oss_lib import DEFAULT_SHARDS_DIR, WAVE21_EXCLUDED_REFS, WAVE21_NAME, extract_oss_repo  # noqa: E402

LANG_ORDER = ("haskell", "tcl", "lua", "bash", "awk", "zig")


def _audit_6axis(rows: list[dict[str, Any]], refs: list[Path]) -> dict[str, Any]:
    my_ids = {str(r.get("id") or "") for r in rows} - {""}
    my_fams = {str(r.get("family") or (r.get("task") or {}).get("family") or "") for r in rows} - {""}
    my_sh = {str(r.get("sourceHash") or "") for r in rows} - {""}
    my_th = {str(r.get("taskHash") or "") for r in rows} - {""}
    my_sc = {str(r.get("split_component") or "") for r in rows} - {""}
    my_repos = {extract_oss_repo(r) for r in rows} - {""}

    per_ref: dict[str, Any] = {}
    total_leaks = 0
    for rp in refs:
        key = str(rp.relative_to(_REPO_ROOT)) if rp.is_relative_to(_REPO_ROOT) else str(rp)
        if not rp.is_file():
            per_ref[key] = {"exists": False, "leaks": 0}
            continue
        ov: dict[str, set[str]] = {k: set() for k in ("id", "family", "sourceHash", "taskHash", "split_component", "oss_repo")}
        scanned = 0
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                scanned += 1
                rec = json.loads(s)
                if str(rec.get("id") or "") in my_ids:
                    ov["id"].add(str(rec["id"]))
                fam = str(rec.get("family") or (rec.get("task") or {}).get("family") or "")
                if fam in my_fams:
                    ov["family"].add(fam)
                if str(rec.get("sourceHash") or "") in my_sh:
                    ov["sourceHash"].add(str(rec["sourceHash"]))
                if str(rec.get("taskHash") or "") in my_th:
                    ov["taskHash"].add(str(rec["taskHash"]))
                if str(rec.get("split_component") or "") in my_sc:
                    ov["split_component"].add(str(rec["split_component"]))
                rr = extract_oss_repo(rec)
                if rr and rr in my_repos:
                    ov["oss_repo"].add(rr)
        leaks = sum(len(v) for v in ov.values())
        per_ref[key] = {
            "exists": True,
            "rowsScanned": scanned,
            "leaks": leaks,
            "overlaps": {k: sorted(v)[:20] for k, v in ov.items()},
        }
        total_leaks += leaks
    return {
        "totalLeaks": total_leaks,
        "uniqueOssRepos": len(my_repos),
        "ossRepos": sorted(my_repos),
        "references": per_ref,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "runs" / WAVE21_NAME)
    args = ap.parse_args()

    shards_dir = args.out_dir / "shards"
    rows: list[dict[str, Any]] = []
    for lang in LANG_ORDER:
        shard = shards_dir / f"{lang}.jsonl"
        if not shard.is_file():
            continue
        lr = _w19._load_jsonl(shard)
        print(f"[wave21 merge] {lang:8s}: {len(lr):3d} rows", file=sys.stderr, flush=True)
        rows.extend(lr)

    if not rows:
        raise RuntimeError(f"No rows found in {shards_dir}")

    seen_ids: set[str] = set()
    for r in rows:
        rid = str(r["id"])
        if rid in seen_ids:
            raise RuntimeError(f"Duplicate id: {rid}")
        seen_ids.add(rid)

    print(f"[wave21] Running 100% live-bridge replay on {len(rows)} rows...", file=sys.stderr, flush=True)
    replay_audit = _w19.run_live_bridge_replay(rows, label=WAVE21_NAME)
    if replay_audit["failed"] > 0:
        raise RuntimeError(f"Wave 21 live-bridge replay failed on {replay_audit['failed']} rows: {replay_audit.get('errors', [])[:5]}")

    print(f"[wave21] Running exact 65,536-token Inkling SFT preflight...", file=sys.stderr, flush=True)
    preflight = _w19.run_inkling_preflight_with_handover_expansion(rows, label=WAVE21_NAME, max_context=65536)
    if preflight["failed"] > 0:
        raise RuntimeError(f"Wave 21 65K preflight failed: {preflight['errors'][:5]}")

    print(f"[wave21] Running 6-axis 0-leakage audit across {len(WAVE21_EXCLUDED_REFS)} reference corpora...", file=sys.stderr, flush=True)
    leak_audit = _audit_6axis(rows, WAVE21_EXCLUDED_REFS)
    if leak_audit["totalLeaks"] > 0:
        raise RuntimeError(f"Wave 21 leakage audit FAILED: {leak_audit['totalLeaks']} leaks!")

    out_jsonl = args.out_dir / f"{WAVE21_NAME}.jsonl"
    _w19._write_jsonl(rows, out_jsonl)

    by_lang = Counter(str((r.get("task") or {}).get("language") or "?") for r in rows)
    repos_by_lang: dict[str, set[str]] = {}
    for r in rows:
        lang = str((r.get("task") or {}).get("language") or "?")
        rp = extract_oss_repo(r)
        if rp:
            repos_by_lang.setdefault(lang, set()).add(rp)
    handovers = sum(1 for r in rows if (r.get("metadata") or {}).get("enableHandover"))

    manifest = {
        "schema": "wave21-targeted-oss-manifest/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "totalTasks": len(rows),
        "byLanguage": dict(sorted(by_lang.items())),
        "uniqueOssRepos": leak_audit["uniqueOssRepos"],
        "ossReposByLanguage": {k: sorted(v) for k, v in sorted(repos_by_lang.items())},
        "handoverTasks": handovers,
        "sha256": _w19._sha256_file(out_jsonl),
        "bytes": out_jsonl.stat().st_size,
        "output": str(out_jsonl),
    }
    audit_doc = {
        "schema": "wave21-targeted-oss-audit/v1",
        "passed": True,
        "liveBridgeReplay": replay_audit,
        "inkling65kPreflight": preflight,
        "zeroLeakage6Axis": leak_audit,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "audit.json").write_text(json.dumps(audit_doc, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[wave21] COMPLETE!\n"
        f"  Output:   {out_jsonl} ({len(rows)} tasks, {leak_audit['uniqueOssRepos']} brand-new repos, {handovers} handovers)\n"
        f"  By lang:  {dict(sorted(by_lang.items()))}\n"
        f"  Replay:   {replay_audit['passed']}/{replay_audit['total']} (100%)\n"
        f"  65K:      {preflight['passed']}/{preflight['checked']} (max={preflight['totalTokens']['max']} tok)\n"
        f"  0-Leak:   0 leaks across {len(WAVE21_EXCLUDED_REFS)} reference corpora!",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
