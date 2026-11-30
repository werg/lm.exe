#!/usr/bin/env python3
"""Wave 19: Targeted Bottleneck 8-Language Real-OSS `strace -f` Scaling Pack Builder,
18/18 Bridge Health + 100% Live-Bridge Replay, Exact 65,536-Token Inkling SFT Preflight
(including `expand_handover_sft_examples`), and Streaming 5-Axis + `oss_repo` 0-Leakage Auditor.

Target languages: perl, lua, bash, c, wasm, awk, zig, rust
Target volume:    >= 224 verified real-OSS tasks (>= 28/lang) across >= 48 brand-new disjoint GitHub repos (>= 6/lang).

Outputs:
  - runs/wave19-bottleneck-oss/wave19-bottleneck-oss.jsonl
  - runs/wave19-bottleneck-oss/manifest.json
  - runs/wave19-bottleneck-oss/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
_TOOLS_DIR = str(_REPO_ROOT / "tools")
for _p in (_TRAINING_DIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.adapter import TinkerAdapter  # noqa: E402
from tinker_js.runner import expand_handover_sft_examples  # noqa: E402
from wave19_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE19_NAME,
    cleanup_tmp_oss,
    extract_oss_repo,
)


def _load_merge_audit_mod() -> Any:
    spec = importlib.util.spec_from_file_location(
        "merge_audit_wave17a", _REPO_ROOT / "tools" / "merge-audit-wave17a.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m17a = _load_merge_audit_mod()
_json_compact = _m17a._json_compact
_load_jsonl = _m17a._load_jsonl
_sha256_file = _m17a._sha256_file
_sha256_text = _m17a._sha256_text
_summary_int = _m17a._summary_int
run_live_bridge_replay = _m17a.run_live_bridge_replay

LANG_ORDER_8 = ("perl", "lua", "bash", "c", "wasm", "awk", "zig", "rust")

ALL_LEAKAGE_REFS = [
    # All 7 frozen benchmarks (REQUIRED 0-leakage)
    _REPO_ROOT / "runs" / "realexecbench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-ext" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-fp" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "benchmark_full_15lang.jsonl",
    _REPO_ROOT / "runs" / "spec-exec-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "spec-exec-bench-v2" / "benchmark.jsonl",
    # Wave 17A & Wave 17B train packs (REQUIRED 0 oss_repo + 5-axis overlap)
    _REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot-strace.jsonl",
    _REPO_ROOT / "runs" / "wave17a-real-io-polyglot" / "wave17a-real-io-polyglot.jsonl",
    _REPO_ROOT / "runs" / "wave17b-real-io-remaining8" / "wave17b-real-io-remaining8.jsonl",
    # Earlier waves for complete 5-axis hygiene
    _REPO_ROOT / "runs" / "wave13a-tcl-awk" / "wave13a-tcl-awk.jsonl",
    _REPO_ROOT / "runs" / "wave13b-targeted-bottlenecks" / "wave13b-targeted-bottlenecks.jsonl",
    _REPO_ROOT / "runs" / "wave13c-wasm-lua-jq" / "wave13c-wasm-lua-jq.jsonl",
    _REPO_ROOT / "runs" / "wave14-zig-osswasm" / "wave14-zig-osswasm.jsonl",
    _REPO_ROOT / "runs" / "wave15-deep-oss-fullstack" / "wave15-deep-oss-fullstack.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "wave16-typedfp-longpolyglot.jsonl",
]

REQUIRED_FROZEN_AND_W17_REFS = ALL_LEAKAGE_REFS[:10]


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")


def run_inkling_preflight_with_handover_expansion(
    rows: list[dict[str, Any]],
    label: str,
    max_context: int = 65536,
) -> dict[str, Any]:
    """Exact 65,536-token Inkling SFT preflight on BOTH full rows AND every segment
    produced by `expand_handover_sft_examples(row)`."""
    adapter = TinkerAdapter({
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "max_context_tokens": max_context,
        "max_tokens": 4096,
    })
    prompt_toks: list[int] = []
    total_toks: list[int] = []
    expanded_seg_toks: list[int] = []
    by_lang_prompt: dict[str, list[int]] = {}
    by_lang_total: dict[str, list[int]] = {}
    errors: list[dict[str, Any]] = []
    expanded_segments_checked = 0

    for idx, row in enumerate(rows, start=1):
        msgs = row["messages"]
        lang = str((row.get("task") or {}).get("language") or "unknown")
        init_end = next((i + 1 for i, m in enumerate(msgs) if m.get("role") == "user"), 0)
        try:
            vp = adapter.validate_prompt(msgs[:init_end])
            pt = int(vp["prompt_tokens"])
            datums = adapter.render_sft(msgs)
            if not datums:
                raise RuntimeError("render_sft returned empty datums on full transcript")
            tt = max(len(d.model_input.to_ints()) + 1 for d in datums)
            if tt > max_context:
                raise RuntimeError(f"Rendered full total tokens {tt} > {max_context}")

            segs = expand_handover_sft_examples(row)
            if not segs:
                raise RuntimeError("expand_handover_sft_examples returned empty list")
            max_seg_tok = 0
            for si, seg in enumerate(segs):
                seg_datums = adapter.render_sft(seg["messages"])
                if not seg_datums:
                    raise RuntimeError(f"render_sft returned empty datums on expanded segment #{si}")
                st = max(len(d.model_input.to_ints()) + 1 for d in seg_datums)
                if st > max_context:
                    raise RuntimeError(f"Expanded segment #{si} tokens {st} > {max_context}")
                expanded_seg_toks.append(st)
                expanded_segments_checked += 1
                if st > max_seg_tok:
                    max_seg_tok = st

            prompt_toks.append(pt)
            total_toks.append(tt)
            by_lang_prompt.setdefault(lang, []).append(pt)
            by_lang_total.setdefault(lang, []).append(tt)
            row.setdefault("metadata", {}).update({
                "inklingPromptTokens": pt,
                "inklingTotalTokens": tt,
                "inklingExpandedSegmentCount": len(segs),
                "inklingMaxExpandedSegmentTokens": max_seg_tok,
            })
        except Exception as exc:
            errors.append({"id": row["id"], "error": str(exc)})
        if idx % 40 == 0 or idx == len(rows):
            print(
                f"[{label} inkling] {idx}/{len(rows)} expanded_segs={expanded_segments_checked} failed={len(errors)}",
                file=sys.stderr,
                flush=True,
            )

    return {
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "maxContextTokens": max_context,
        "checked": len(rows),
        "passed": len(rows) - len(errors),
        "failed": len(errors),
        "expandedSegmentsChecked": expanded_segments_checked,
        "errors": errors[:15],
        "promptTokens": _summary_int(prompt_toks),
        "totalTokens": _summary_int(total_toks),
        "expandedSegmentTokens": _summary_int(expanded_seg_toks),
        "promptTokensByLanguage": {k: _summary_int(v) for k, v in sorted(by_lang_prompt.items())},
        "totalTokensByLanguage": {k: _summary_int(v) for k, v in sorted(by_lang_total.items())},
    }


def run_zero_leakage_audit_with_oss_repo(
    rows: list[dict[str, Any]],
    ref_paths: list[Path],
) -> dict[str, Any]:
    my_ids = {str(r["id"]) for r in rows}
    my_fams = {str(r["family"]) for r in rows}
    my_sh = {str(r["sourceHash"]) for r in rows if r.get("sourceHash")}
    my_th = {str(r.get("taskHash") or _sha256_text(_json_compact(r["task"]))) for r in rows}
    my_sc = {str(r["split_component"]) for r in rows if r.get("split_component")}
    my_repos = {rp for rp in (extract_oss_repo(r) for r in rows) if rp}

    # Also check internal uniqueness of ids and oss_repo disjointness across languages
    per_ref: dict[str, Any] = {}
    total_leaks = 0
    required_leaks = 0
    required_set = {str(p) for p in REQUIRED_FROZEN_AND_W17_REFS}

    for rp in ref_paths:
        key = str(rp)
        if not rp.is_file():
            per_ref[key] = {"exists": False, "rowsScanned": 0, "leaks": 0, "overlaps": {}}
            continue
        ov: dict[str, set[str]] = {
            "id": set(),
            "family": set(),
            "sourceHash": set(),
            "taskHash": set(),
            "split_component": set(),
            "oss_repo": set(),
        }
        scanned = 0
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                scanned += 1
                rec = json.loads(s)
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
                rr = extract_oss_repo(rec)
                if rr and rr in my_repos:
                    ov["oss_repo"].add(rr)
        leaks = sum(len(v) for v in ov.values())
        per_ref[key] = {
            "exists": True,
            "required": key in required_set,
            "rowsScanned": scanned,
            "leaks": leaks,
            "overlaps": {k: sorted(v)[:20] for k, v in ov.items()},
        }
        total_leaks += leaks
        if key in required_set:
            required_leaks += leaks

    return {
        "totalLeaks": total_leaks,
        "requiredLeaks": required_leaks,
        "uniqueOssRepos": len(my_repos),
        "ossRepos": sorted(my_repos),
        "references": per_ref,
    }


def _summarize_pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang = Counter(str((r.get("task") or {}).get("language") or r.get("language") or "?") for r in rows)
    by_track = Counter(str(r.get("track") or (r.get("metadata") or {}).get("track") or "?") for r in rows)
    repos_by_lang: dict[str, set[str]] = {}
    for r in rows:
        lang = str((r.get("task") or {}).get("language") or r.get("language") or "?")
        repo = extract_oss_repo(r)
        if repo:
            repos_by_lang.setdefault(lang, set()).add(repo)
    all_repos = sorted({rp for s in repos_by_lang.values() for rp in s})
    pairs = {str(r.get("pairId") or (r.get("metadata") or {}).get("pairId") or "") for r in rows}
    pairs.discard("")
    handovers = sum(
        1 for r in rows if (r.get("task") or {}).get("enableHandover") or (r.get("metadata") or {}).get("enableHandover")
    )
    non_wasm = [r for r in rows if (r.get("task") or {}).get("language") != "wasm"]
    strace_rows = sum(1 for r in non_wasm if (r.get("metadata") or {}).get("straceChronologicalCapture"))
    wasm_rows = [r for r in rows if (r.get("task") or {}).get("language") == "wasm"]
    wasm_formats = Counter(
        str((r.get("task") or {}).get("format") or (r.get("metadata") or {}).get("format"))
        for r in wasm_rows
    )
    wasm_v8_2x = sum(1 for r in wasm_rows if (r.get("metadata") or {}).get("v8Verified2x"))
    oss_provenance_complete = sum(
        1
        for r in rows
        if all(
            (r.get("metadata") or {}).get(k)
            for k in ("oss_repo", "oss_url", "oss_commit", "oss_license", "oss_files")
        )
    )
    return {
        "label": WAVE19_NAME,
        "totalTasks": len(rows),
        "uniquePairs": len(pairs),
        "uniqueOssRepos": len(all_repos),
        "reposPerLanguage": {k: len(v) for k, v in sorted(repos_by_lang.items())},
        "ossReposByLanguage": {k: sorted(v) for k, v in sorted(repos_by_lang.items())},
        "handoverTasks": handovers,
        "nonWasmTasks": len(non_wasm),
        "straceChronologicalTasks": strace_rows,
        "straceChronologicalRate": round(strace_rows / max(1, len(non_wasm)), 4),
        "wasmTasks": len(wasm_rows),
        "wasmV8Verified2x": wasm_v8_2x,
        "wasmFormats": dict(sorted(wasm_formats.items())),
        "ossProvenanceComplete": oss_provenance_complete,
        "byLanguage": dict(sorted(by_lang.items())),
        "byTrack": dict(sorted(by_track.items())),
        "ossRepos": all_repos,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild-shards", action="store_true", help="Re-run per-language builders before merging")
    ap.add_argument("--langs", type=str, default="", help="Comma-separated subset of languages to rebuild")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "runs" / WAVE19_NAME,
    )
    ap.add_argument(
        "--mirror-to",
        type=Path,
        default=None,
        help="Optional directory to mirror final jsonl, manifest.json, audit.json",
    )
    ap.add_argument("--cleanup-shards", action="store_true", help="Delete shards/ directory after successful audit")
    args = ap.parse_args()

    shards_dir = args.out_dir / "shards"
    if args.rebuild_shards:
        langs_to_run = (
            [x.strip() for x in args.langs.split(",") if x.strip()]
            if args.langs.strip()
            else list(LANG_ORDER_8)
        )
        py = sys.executable
        for lang in langs_to_run:
            if lang == "wasm":
                subprocess.run(["node", str(_REPO_ROOT / "tools" / "wave19_lang_wasm.mjs")], check=True)
            else:
                subprocess.run([py, str(_REPO_ROOT / "tools" / f"wave19_lang_{lang}.py")], check=True)
        cleanup_tmp_oss()

    rows: list[dict[str, Any]] = []
    for lang in LANG_ORDER_8:
        shard = shards_dir / f"{lang}.jsonl"
        lr = _load_jsonl(shard)
        print(f"[wave19 merge] {lang:5s}: {len(lr):3d} rows", file=sys.stderr, flush=True)
        rows.extend(lr)

    if not rows:
        raise RuntimeError(f"No rows found in {shards_dir}")

    # Check unique IDs
    seen_ids: set[str] = set()
    for r in rows:
        rid = str(r["id"])
        if rid in seen_ids:
            raise RuntimeError(f"Duplicate task id in Wave 19: {rid}")
        seen_ids.add(rid)

    # 1. Live-Bridge Replay (18/18 bridge health + 100% flat semantic replay)
    replay = run_live_bridge_replay(rows, WAVE19_NAME)
    if not replay["bridgeHealth18of18"] or replay["failed"] != 0:
        raise RuntimeError(f"Wave 19 live-bridge replay failed: {replay['failures']}")

    # 2. Exact 65,536-token Inkling SFT preflight (full + expand_handover_sft_examples)
    inkling = run_inkling_preflight_with_handover_expansion(rows, WAVE19_NAME, max_context=65536)
    if inkling["failed"] != 0:
        raise RuntimeError(f"Wave 19 Inkling preflight failed: {inkling['errors']}")

    # 3. Streaming 5-axis + oss_repo 0-Leakage Audit
    leakage = run_zero_leakage_audit_with_oss_repo(rows, ALL_LEAKAGE_REFS)
    if leakage["requiredLeaks"] != 0:
        raise RuntimeError(f"Wave 19 leakage detected against required refs: {leakage}")

    # 4. Write final outputs
    out_jsonl = args.out_dir / f"{WAVE19_NAME}.jsonl"
    _write_jsonl(rows, out_jsonl)

    summary = _summarize_pack(rows)
    now = datetime.now(timezone.utc).isoformat()
    manifest = {
        "createdAt": now,
        "file": out_jsonl.name,
        "sha256": _sha256_file(out_jsonl),
        **summary,
        "liveBridgeReplay": replay,
        "inklingPreflight": inkling,
        "zeroLeakageTotalLeaks": leakage["totalLeaks"],
        "zeroLeakageRequiredLeaks": leakage["requiredLeaks"],
    }
    audit = {
        "createdAt": now,
        "pack": WAVE19_NAME,
        "liveBridgeReplay": replay,
        "inklingPreflight": inkling,
        "zeroLeakageAudit": leakage,
    }
    manifest_path = args.out_dir / "manifest.json"
    audit_path = args.out_dir / "audit.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # 5. Optional mirror to --mirror-to directory
    if args.mirror_to is not None:
        args.mirror_to.mkdir(parents=True, exist_ok=True)
        for src in (out_jsonl, manifest_path, audit_path):
            shutil.copy2(src, args.mirror_to / src.name)
        print(f"[wave19] mirrored outputs -> {args.mirror_to}", file=sys.stderr, flush=True)

    # 6. Optional cleanup of intermediate shards & /tmp/wave19-oss
    cleanup_tmp_oss()
    if args.cleanup_shards and shards_dir.is_dir():
        shutil.rmtree(shards_dir, ignore_errors=True)
        print(f"[wave19] cleaned up intermediate shards -> {shards_dir}", file=sys.stderr, flush=True)

    print(
        json.dumps(
            {
                "pack": WAVE19_NAME,
                "totalTasks": summary["totalTasks"],
                "uniquePairs": summary["uniquePairs"],
                "uniqueOssRepos": summary["uniqueOssRepos"],
                "byLanguage": summary["byLanguage"],
                "reposPerLanguage": summary["reposPerLanguage"],
                "handoverTasks": summary["handoverTasks"],
                "straceChronological": f"{summary['straceChronologicalTasks']}/{summary['nonWasmTasks']}",
                "wasmFormats": summary["wasmFormats"],
                "ossProvenanceComplete": f"{summary['ossProvenanceComplete']}/{summary['totalTasks']}",
                "liveBridgeReplay": f"{replay['passed']}/{replay['total']}",
                "inklingPreflight": f"{inkling['passed']}/{inkling['checked']} (expandedSegs={inkling['expandedSegmentsChecked']}, maxTok={inkling['totalTokens']['max']})",
                "zeroLeakageTotalLeaks": leakage["totalLeaks"],
                "zeroLeakageRequiredLeaks": leakage["requiredLeaks"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
