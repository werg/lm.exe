#!/usr/bin/env python3
"""Wave 17A & RealPolyglotBench v2 Part 1 Merge, 18/18 Bridge Health, 100% Live-Bridge Replay,
Exact Inkling Preflight, and Streaming 5-Axis + OSS-Repo Zero-Leakage Auditor.

Outputs:
  - runs/wave17a-real-io-polyglot/{wave17a-real-io-polyglot.jsonl, manifest.json}
  - runs/real-polyglot-bench-v2/{benchmark.jsonl, manifest.json, audit.json}

Strictly sequential (`workers=1`, low RAM, streaming leakage scans).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.adapter import TinkerAdapter  # noqa: E402
from tinker_js.runner import Bridge, _step_action  # noqa: E402

DEFAULT_WAVE17A_DIR = _REPO_ROOT / "runs" / "wave17a-real-io-polyglot"
DEFAULT_BENCH_V2_DIR = _REPO_ROOT / "runs" / "real-polyglot-bench-v2"

LANG_ORDER = ("rust", "java", "cpp", "c", "zig", "haskell", "racket")
ALL_18_LANGUAGES = (
    "js", "ts", "wasm", "py", "sql", "java", "rust", "c", "cpp", "bash",
    "perl", "tcl", "awk", "lua", "jq", "zig", "racket", "haskell",
)

EXTERNAL_REFS = [
    _REPO_ROOT / "runs" / "realexecbench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-ext" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-fp" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "messy-v11-stage13" / "stage13-18lang-merged.jsonl",
    _REPO_ROOT / "runs" / "messy-v11-stage13" / "stage13-11lang-merged.jsonl",
    _REPO_ROOT / "runs" / "wave13a-tcl-awk" / "wave13a-tcl-awk.jsonl",
    _REPO_ROOT / "runs" / "wave13b-targeted-bottlenecks" / "wave13b-targeted-bottlenecks.jsonl",
    _REPO_ROOT / "runs" / "wave13c-wasm-lua-jq" / "wave13c-wasm-lua-jq.jsonl",
    _REPO_ROOT / "runs" / "wave14-zig-osswasm" / "wave14-zig-osswasm.jsonl",
    _REPO_ROOT / "runs" / "wave15-deep-oss-fullstack" / "wave15-deep-oss-fullstack.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "wave16-typedfp-longpolyglot.jsonl",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _summary_int(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "max": 0, "mean": 0.0}
    s = sorted(vals)
    n = len(s)
    return {
        "count": n,
        "min": s[0],
        "p50": s[n // 2],
        "p90": s[min(n - 1, int(round(0.90 * (n - 1))))],
        "p95": s[min(n - 1, int(round(0.95 * (n - 1))))],
        "max": s[-1],
        "mean": round(statistics.fmean(s), 2),
    }


def run_live_bridge_replay(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    passed = 0
    handovers_verified = 0
    failures: list[dict[str, Any]] = []
    health_ok: list[str] = []
    with Bridge(_REPO_ROOT, timeout=60) as bridge:
        for lang in ALL_18_LANGUAGES:
            h = bridge.request("health", language=lang)
            if not isinstance(h, dict) or not h.get("schema"):
                raise RuntimeError(f"Unhealthy bridge for language {lang}: {h}")
            health_ok.append(lang)

        for idx, row in enumerate(rows, start=1):
            task = row["task"]
            messages = row["messages"]
            session_id: str | None = None
            try:
                started = bridge.request("start", task=task)
                session_id = started["sessionId"]
                done = False
                grade: dict[str, Any] = {}
                pos = 0
                while pos < len(messages):
                    msg = messages[pos]
                    if not isinstance(msg, dict) or msg.get("role") != "assistant":
                        pos += 1
                        continue
                    expected_obs: list[dict[str, Any]] = []
                    look = pos + 1
                    while look < len(messages) and isinstance(messages[look], dict) and messages[look].get("role") == "tool":
                        expected_obs.append(messages[look])
                        look += 1
                    resp = bridge.request("step", sessionId=session_id, action=_step_action(msg), generatedTokens=0)
                    actual_obs = resp.get("messages") or []
                    if len(actual_obs) != len(expected_obs):
                        raise RuntimeError(f"obs count mismatch at msg {pos}: expected {len(expected_obs)}, got {len(actual_obs)}")
                    for oi, (exp, act) in enumerate(zip(expected_obs, actual_obs)):
                        if exp.get("name") != act.get("name") or exp.get("content") != act.get("content"):
                            raise RuntimeError(f"obs mismatch at msg {pos} #{oi}")
                    if resp.get("compacted"):
                        comp_msgs = resp.get("compactedMessages") or []
                        if not comp_msgs or look >= len(messages):
                            raise RuntimeError(f"missing compacted user message at msg {pos}")
                        if messages[look] != comp_msgs[-1]:
                            raise RuntimeError(f"compacted user message mismatch at msg {pos}")
                        handovers_verified += 1
                        look += 1
                    if resp.get("done"):
                        done = True
                        grade = resp.get("grade") or bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
                        if look != len(messages):
                            raise RuntimeError(f"extra messages after done at msg {pos}")
                        break
                    pos = look
                if not done or not grade.get("success"):
                    raise RuntimeError(f"replay failed: done={done}, grade={grade}")
                passed += 1
            except Exception as exc:
                failures.append({"id": row["id"], "error": str(exc)})
            finally:
                if session_id is not None:
                    try:
                        bridge.request("close", sessionId=session_id)
                    except Exception:
                        pass
            if idx % 40 == 0 or idx == len(rows):
                print(
                    f"[{label} replay] {idx}/{len(rows)} passed={passed} failed={len(failures)} handovers={handovers_verified}",
                    file=sys.stderr,
                    flush=True,
                )
    return {
        "bridgeHealth18of18": len(health_ok) == 18,
        "healthyLanguages": health_ok,
        "total": len(rows),
        "passed": passed,
        "failed": len(failures),
        "handoversVerified": handovers_verified,
        "failures": failures[:10],
    }


def run_inkling_preflight(rows: list[dict[str, Any]], label: str, max_context: int = 65536) -> dict[str, Any]:
    adapter = TinkerAdapter({
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "max_context_tokens": max_context,
        "max_tokens": 4096,
    })
    prompt_toks: list[int] = []
    total_toks: list[int] = []
    by_lang_prompt: dict[str, list[int]] = {}
    errors: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        msgs = row["messages"]
        lang = str((row.get("task") or {}).get("language") or "unknown")
        init_end = next((i + 1 for i, m in enumerate(msgs) if m.get("role") == "user"), 0)
        try:
            vp = adapter.validate_prompt(msgs[:init_end])
            pt = int(vp["prompt_tokens"])
            datums = adapter.render_sft(msgs)
            if not datums:
                raise RuntimeError("render_sft returned empty datums")
            tt = max(len(d.model_input.to_ints()) + 1 for d in datums)
            if tt > max_context:
                raise RuntimeError(f"Rendered total tokens {tt} > {max_context}")
            prompt_toks.append(pt)
            total_toks.append(tt)
            by_lang_prompt.setdefault(lang, []).append(pt)
            row.setdefault("metadata", {}).update({
                "inklingPromptTokens": pt,
                "inklingTotalTokens": tt,
            })
        except Exception as exc:
            errors.append({"id": row["id"], "error": str(exc)})
        if idx % 40 == 0 or idx == len(rows):
            print(f"[{label} inkling] {idx}/{len(rows)} failed={len(errors)}", file=sys.stderr, flush=True)

    return {
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "maxContextTokens": max_context,
        "checked": len(rows),
        "passed": len(rows) - len(errors),
        "failed": len(errors),
        "errors": errors[:10],
        "promptTokens": _summary_int(prompt_toks),
        "totalTokens": _summary_int(total_toks),
        "promptTokensByLanguage": {k: _summary_int(v) for k, v in sorted(by_lang_prompt.items())},
    }


def run_streaming_zero_leakage_audit(
    rows: list[dict[str, Any]],
    ref_paths: list[Path],
    label: str,
    *,
    peer_rows: list[dict[str, Any]] | None = None,
    peer_label: str = "peer",
) -> dict[str, Any]:
    my_ids = {str(r["id"]) for r in rows}
    my_fams = {str(r["family"]) for r in rows}
    my_sh = {str(r["sourceHash"]) for r in rows if r.get("sourceHash")}
    my_th = {str(r.get("taskHash") or _sha256_text(_json_compact(r["task"]))) for r in rows}
    my_sc = {str(r["split_component"]) for r in rows if r.get("split_component")}
    my_repos = {str((r.get("metadata") or {}).get("oss_repo") or "") for r in rows if (r.get("metadata") or {}).get("oss_repo")}

    per_ref: dict[str, Any] = {}
    total_leaks = 0

    for rp in ref_paths:
        if not rp.exists():
            per_ref[str(rp)] = {"exists": False, "rowsScanned": 0, "leaks": 0, "overlaps": {}}
            continue
        ov_id: set[str] = set()
        ov_fam: set[str] = set()
        ov_sh: set[str] = set()
        ov_th: set[str] = set()
        ov_sc: set[str] = set()
        scanned = 0
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                scanned += 1
                obj = json.loads(s)
                rid = str(obj.get("id") or "")
                rfam = str(obj.get("family") or "")
                rsh = str(obj.get("sourceHash") or "")
                rsc = str(obj.get("split_component") or "")
                rth = obj.get("taskHash")
                if rid in my_ids:
                    ov_id.add(rid)
                if rfam in my_fams:
                    ov_fam.add(rfam)
                if rsh and rsh in my_sh:
                    ov_sh.add(rsh)
                if rsc and rsc in my_sc:
                    ov_sc.add(rsc)
                if isinstance(rth, str) and rth in my_th:
                    ov_th.add(rth)
        leaks = len(ov_id) + len(ov_fam) + len(ov_sh) + len(ov_th) + len(ov_sc)
        total_leaks += leaks
        per_ref[str(rp)] = {
            "exists": True,
            "rowsScanned": scanned,
            "leaks": leaks,
            "overlaps": {
                "id": sorted(ov_id)[:5],
                "family": sorted(ov_fam)[:5],
                "sourceHash": sorted(ov_sh)[:5],
                "taskHash": sorted(ov_th)[:5],
                "split_component": sorted(ov_sc)[:5],
            },
        }
        print(f"[{label} leakage] scanned {scanned} rows in {rp.name}: leaks={leaks}", file=sys.stderr, flush=True)

    mutual: dict[str, Any] = {}
    if peer_rows is not None:
        p_ids = {str(r["id"]) for r in peer_rows}
        p_fams = {str(r["family"]) for r in peer_rows}
        p_sh = {str(r["sourceHash"]) for r in peer_rows if r.get("sourceHash")}
        p_th = {str(r.get("taskHash") or _sha256_text(_json_compact(r["task"]))) for r in peer_rows}
        p_sc = {str(r["split_component"]) for r in peer_rows if r.get("split_component")}
        p_repos = {str((r.get("metadata") or {}).get("oss_repo") or "") for r in peer_rows if (r.get("metadata") or {}).get("oss_repo")}
        ov = {
            "id": sorted(my_ids & p_ids),
            "family": sorted(my_fams & p_fams),
            "sourceHash": sorted(my_sh & p_sh),
            "taskHash": sorted(my_th & p_th),
            "split_component": sorted(my_sc & p_sc),
            "oss_repo": sorted(my_repos & p_repos),
        }
        m_leaks = sum(len(v) for v in ov.values())
        total_leaks += m_leaks
        mutual = {"peer": peer_label, "leaks": m_leaks, "overlaps": ov}
        print(f"[{label} mutual vs {peer_label}] leaks={m_leaks} (oss_repo overlaps={len(ov['oss_repo'])})", file=sys.stderr, flush=True)

    return {"totalLeaks": total_leaks, "references": per_ref, "mutualDisjointness": mutual}


def _compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lang_counts = Counter((r.get("task") or {}).get("language", "unknown") for r in rows)
    track_counts = Counter(r.get("track") or (r.get("metadata") or {}).get("track") or "train" for r in rows)
    chars = [int((r.get("metadata") or {}).get("codebaseChars", 0)) for r in rows]
    files = [int((r.get("metadata") or {}).get("fileCount", 0)) for r in rows]
    real_oss_n = sum(1 for r in rows if (r.get("metadata") or {}).get("realOss"))
    real_io_n = sum(1 for r in rows if (r.get("metadata") or {}).get("hasRealSideEffects"))
    http_n = sum(1 for r in rows if int((r.get("metadata") or {}).get("httpCallCount", 0)) > 0)
    ho_n = sum(1 for r in rows if (r.get("metadata") or {}).get("enableHandover"))
    repos = sorted({str((r.get("metadata") or {}).get("oss_repo")) for r in rows if (r.get("metadata") or {}).get("oss_repo")})
    return {
        "totalTasks": len(rows),
        "uniqueFamilies": len({r["family"] for r in rows}),
        "causalPairs": len({(r.get("metadata") or {}).get("pairId") for r in rows if (r.get("metadata") or {}).get("pairId")}),
        "uniqueOssRepos": len(repos),
        "ossRepos": repos,
        "realOssTasks": real_oss_n,
        "realOssRate": round(real_oss_n / max(1, len(rows)), 4),
        "realSideEffectTasks": real_io_n,
        "realSideEffectRate": round(real_io_n / max(1, len(rows)), 4),
        "httpProxyTasks": http_n,
        "httpProxyRate": round(http_n / max(1, len(rows)), 4),
        "handoverEnabledTasks": ho_n,
        "languages": dict(sorted(lang_counts.items())),
        "tracks": dict(sorted(track_counts.items())),
        "codebaseChars": _summary_int(chars),
        "fileCount": _summary_int(files),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave17a-dir", type=Path, default=DEFAULT_WAVE17A_DIR)
    parser.add_argument("--bench-v2-dir", type=Path, default=DEFAULT_BENCH_V2_DIR)
    args = parser.parse_args(argv)

    w17_rows: list[dict[str, Any]] = []
    b2_rows: list[dict[str, Any]] = []
    for lang in LANG_ORDER:
        w17_rows.extend(_load_jsonl(args.wave17a_dir / "shards" / f"{lang}.jsonl"))
        b2_rows.extend(_load_jsonl(args.bench_v2_dir / "shards" / f"{lang}.jsonl"))

    for name, rows in (("wave17a", w17_rows), ("real-polyglot-bench-v2", b2_rows)):
        seen: set[str] = set()
        for r in rows:
            if r["id"] in seen:
                raise RuntimeError(f"Duplicate task id in {name}: {r['id']}")
            seen.add(r["id"])

    # 1. Live-bridge replay on BOTH
    w17_replay = run_live_bridge_replay(w17_rows, "wave17a")
    if w17_replay["failed"] != 0:
        raise RuntimeError(f"Wave 17A live-bridge replay failed: {w17_replay['failures']}")
    b2_replay = run_live_bridge_replay(b2_rows, "bench-v2")
    if b2_replay["failed"] != 0:
        raise RuntimeError(f"RealPolyglotBench v2 live-bridge replay failed: {b2_replay['failures']}")

    # 2. Exact Inkling preflight on BOTH
    w17_inkling = run_inkling_preflight(w17_rows, "wave17a")
    if w17_inkling["failed"] != 0:
        raise RuntimeError(f"Wave 17A Inkling preflight failed: {w17_inkling['errors']}")
    b2_inkling = run_inkling_preflight(b2_rows, "bench-v2")
    if b2_inkling["failed"] != 0:
        raise RuntimeError(f"RealPolyglotBench v2 Inkling preflight failed: {b2_inkling['errors']}")

    # 3. Streaming 5-axis + OSS-repo 0-leakage audit on BOTH (and mutually!)
    w17_leak = run_streaming_zero_leakage_audit(
        w17_rows, EXTERNAL_REFS, "wave17a", peer_rows=b2_rows, peer_label="real-polyglot-bench-v2"
    )
    if w17_leak["totalLeaks"] != 0:
        raise RuntimeError(f"Wave 17A leakage detected: {w17_leak}")

    b2_leak = run_streaming_zero_leakage_audit(
        b2_rows, EXTERNAL_REFS, "bench-v2", peer_rows=w17_rows, peer_label="wave17a-real-io-polyglot"
    )
    if b2_leak["totalLeaks"] != 0:
        raise RuntimeError(f"RealPolyglotBench v2 leakage detected: {b2_leak}")

    # 4. Write merged JSONL + manifests + bench audit
    args.wave17a_dir.mkdir(parents=True, exist_ok=True)
    w17_jsonl = args.wave17a_dir / "wave17a-real-io-polyglot.jsonl"
    with w17_jsonl.open("w", encoding="utf-8") as fh:
        for r in w17_rows:
            fh.write(_json_compact(r) + "\n")

    w17_manifest = {
        "name": "wave17a-real-io-polyglot",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "outputFile": str(w17_jsonl),
        "sizeBytes": w17_jsonl.stat().st_size,
        "sha256": _sha256_file(w17_jsonl),
        "counts": _compute_stats(w17_rows),
        "liveBridgeReplay": w17_replay,
        "inklingPreflight": w17_inkling,
        "zeroLeakageAudit": w17_leak,
    }
    (args.wave17a_dir / "manifest.json").write_text(json.dumps(w17_manifest, indent=2) + "\n", encoding="utf-8")

    args.bench_v2_dir.mkdir(parents=True, exist_ok=True)
    b2_jsonl = args.bench_v2_dir / "benchmark.jsonl"
    with b2_jsonl.open("w", encoding="utf-8") as fh:
        for r in b2_rows:
            fh.write(_json_compact(r) + "\n")

    b2_audit = {
        "benchmark": "real-polyglot-bench-v2-part1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "liveBridgeReplay": b2_replay,
        "inklingPreflight": b2_inkling,
        "zeroLeakageAudit": b2_leak,
    }
    (args.bench_v2_dir / "audit.json").write_text(json.dumps(b2_audit, indent=2) + "\n", encoding="utf-8")

    b2_manifest = {
        "benchmark": "real-polyglot-bench-v2-part1",
        "version": "2.0-part1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "benchmarkFile": str(b2_jsonl),
        "sizeBytes": b2_jsonl.stat().st_size,
        "sha256": _sha256_file(b2_jsonl),
        "counts": _compute_stats(b2_rows),
        "liveBridgeReplay": {k: v for k, v in b2_replay.items() if k != "healthyLanguages"},
        "inklingPreflight": {
            "passed": b2_inkling["passed"],
            "failed": b2_inkling["failed"],
            "promptTokens": b2_inkling["promptTokens"],
            "totalTokens": b2_inkling["totalTokens"],
        },
        "zeroLeakageTotalLeaks": b2_leak["totalLeaks"],
    }
    (args.bench_v2_dir / "manifest.json").write_text(json.dumps(b2_manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "wave17a": {
            "totalTasks": w17_manifest["counts"]["totalTasks"],
            "uniqueOssRepos": w17_manifest["counts"]["uniqueOssRepos"],
            "handoverEnabledTasks": w17_manifest["counts"]["handoverEnabledTasks"],
            "codebaseChars": w17_manifest["counts"]["codebaseChars"],
            "realSideEffectRate": w17_manifest["counts"]["realSideEffectRate"],
            "replayPassed": f"{w17_replay['passed']}/{w17_replay['total']}",
            "inklingPassed": f"{w17_inkling['passed']}/{w17_inkling['checked']}",
            "leaks": w17_leak["totalLeaks"],
        },
        "realPolyglotBenchV2Part1": {
            "totalTasks": b2_manifest["counts"]["totalTasks"],
            "uniqueOssRepos": b2_manifest["counts"]["uniqueOssRepos"],
            "handoverEnabledTasks": b2_manifest["counts"]["handoverEnabledTasks"],
            "codebaseChars": b2_manifest["counts"]["codebaseChars"],
            "realSideEffectRate": b2_manifest["counts"]["realSideEffectRate"],
            "replayPassed": f"{b2_replay['passed']}/{b2_replay['total']}",
            "inklingPassed": f"{b2_inkling['passed']}/{b2_inkling['checked']}",
            "leaks": b2_leak["totalLeaks"],
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
