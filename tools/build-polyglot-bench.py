#!/usr/bin/env python3
"""Build, 2x live-bridge verify, 5-axis zero-leakage audit, and freeze PolyglotExecBench v1.

Generates 160 brand-new held-out tasks across 8 balanced tracks (20 tasks each, 45 causal pairs):
  1. sql-planner-stateful  (20 tasks, 6 pairs, 8 on-demand db.* batched tasks)
  2. wasm-dual-format      (20 tasks, 6 pairs, 10 flat-wat + 10 compact-ir)
  3. java-native           (20 tasks, 6 pairs)
  4. rust-native           (20 tasks, 6 pairs)
  5. c-native              (20 tasks, 6 pairs)
  6. cli-stateful-world    (20 tasks, 5 pairs: 10 JS/TS + 10 Python)
  7. large-repo-code-search(20 tasks, 5 pairs: 10 JS/TS + 10 Python, all >120 files)
  8. context-handover      (20 tasks, 5 pairs: 10 JS/TS + 10 Python, handoverPressureTokens 4096-8192)

Verification:
  - 2x independent live bridge replay (tools/tinker-execution.mjs & tools/tinker-execution-py.py)
    under PYTHONHASHSEED=101 and PYTHONHASHSEED=202 (workers <= 3, RAM-safe < 2.5 GiB).
  - Exact cl100k_base token budgets: initialPromptTokens <= 40,000, totalContextTokens <= 64,000,
    maxTurnTokens <= 18,000.
  - 5-axis zero-leakage audit vs ALL 9,184 Stage 12 train+val rows AND ALL 256 RealExecBench v1 rows.
  - Writes runs/polyglot-bench-v1/{benchmark.jsonl,manifest.json,audit.json} (and optionally copies
    to `--copy-to`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

# Ensure tiktoken is importable from .venv-tinker if running under system python
_VENV_SITE = _REPO_ROOT / ".venv-tinker" / "lib"
if _VENV_SITE.exists():
    for _sp in sorted(_VENV_SITE.glob("python*/site-packages")):
        if str(_sp) not in sys.path:
            sys.path.append(str(_sp))

import tiktoken  # type: ignore[import-not-found]  # noqa: E402

from tinker_js.polyglot_bench import (  # noqa: E402
    DEFAULT_REALEXECBENCH_PATH,
    DEFAULT_STAGE12_CORPUS,
    POLYGLOT_BENCH_TRACKS,
    POLYGLOT_BENCH_VERSION,
    audit_five_axis_zero_leakage,
    collect_five_axis_forbidden,
)
from tinker_js.polyglot_tracks.cli_stateful_track import export_cli_stateful_track  # noqa: E402
from tinker_js.polyglot_tracks.handover_track import export_handover_track  # noqa: E402
from tinker_js.polyglot_tracks.large_repo_track import export_large_repo_track  # noqa: E402
from tinker_js.polyglot_tracks.multilang_tracks import (  # noqa: E402
    export_c_track,
    export_java_track,
    export_rust_track,
)
from tinker_js.polyglot_tracks.sql_track import export_sql_track  # noqa: E402
from tinker_js.polyglot_tracks.wasm_track import export_wasm_track  # noqa: E402
from tinker_js.runner import Bridge, atomic_json, visible_text, write_jsonl  # noqa: E402

ENC = tiktoken.get_encoding("cl100k_base")

MAX_INITIAL_PROMPT_TOKENS = 40_000
MAX_TOTAL_CONTEXT_TOKENS = 64_000
MAX_TURN_TOKENS = 18_000

DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "polyglot-bench-v1"
DEFAULT_COPY_DIR = _REPO_ROOT / "runs" / "polyglot-bench-v1"


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_tokens(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


def _msg_tokens(msg: dict[str, Any]) -> int:
    parts: list[str] = [str(msg.get("role", ""))]
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("thinking") or p.get("text") or ""))
    if msg.get("tool_calls"):
        parts.append(_json_compact(msg["tool_calls"]))
    return _count_tokens("\n".join(parts))


def _measure_row_tokens(messages: list[dict[str, Any]]) -> dict[str, int]:
    init_end = 0
    for idx, m in enumerate(messages):
        if m.get("role") == "assistant":
            init_end = idx
            break
    else:
        init_end = len(messages)
    init_toks = sum(_msg_tokens(m) for m in messages[:init_end])
    turn_toks = [_msg_tokens(m) for m in messages[init_end:] if m.get("role") == "assistant"]
    total_toks = sum(_msg_tokens(m) for m in messages)
    return {
        "initialPromptTokens": init_toks,
        "totalContextTokens": total_toks,
        "maxTurnTokens": max(turn_toks) if turn_toks else 0,
    }


def _stats(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0}
    s = sorted(vals)
    n = len(s)
    return {
        "min": s[0],
        "p50": s[n // 2],
        "p95": s[min(n - 1, int(round(0.95 * (n - 1))))],
        "max": s[-1],
        "mean": round(statistics.fmean(s), 1),
    }


# ---------------------------------------------------------------------------
# Subprocess 2x Live Bridge Replay Worker (PYTHONHASHSEED=101 & 202)
# ---------------------------------------------------------------------------

_REPLAY_WORKER_CODE = r"""
import copy, json, sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo / "training"))
from tinker_js.runner import Bridge, visible_text

rows = json.loads(sys.stdin.read())
bridge = Bridge(repo, timeout=180.0)
results = []
try:
    for row in rows:
        task = row["task"]
        msgs = row["messages"]
        started = bridge.request("start", task=task)
        sid = started["sessionId"]
        try:
            init_len = len(started["messages"])
            if msgs[:init_len] != started["messages"]:
                raise AssertionError(f"{row['id']}: initial messages mismatch on live replay")
            idx = init_len
            handovers = 0
            last_res = None
            while idx < len(msgs):
                m = msgs[idx]
                if m.get("role") != "assistant":
                    raise AssertionError(f"{row['id']}: expected assistant at idx {idx}, got {m.get('role')}")
                idx += 1
                action = m if m.get("tool_calls") else visible_text(m)
                last_res = bridge.request("step", sessionId=sid, action=action, generatedTokens=0)
                if last_res.get("compacted"):
                    handovers += 1
                    # Linear messages record the tool observation(s) from the handover call
                    for obs in last_res.get("messages") or []:
                        if idx >= len(msgs) or msgs[idx] != obs:
                            raise AssertionError(f"{row['id']}: handover obs mismatch at idx {idx}")
                        idx += 1
                else:
                    for obs in last_res.get("messages") or []:
                        if idx >= len(msgs) or msgs[idx] != obs:
                            raise AssertionError(f"{row['id']}: obs mismatch at idx {idx}")
                        idx += 1
                if last_res.get("done"):
                    break
            if not last_res or not last_res.get("done"):
                raise AssertionError(f"{row['id']}: episode did not finish on live replay")
            grade = last_res.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
            if not grade.get("success") or idx != len(msgs):
                raise AssertionError(f"{row['id']}: live replay failed grade={grade} idx={idx}/{len(msgs)}")
            results.append({
                "id": row["id"],
                "success": True,
                "handovers": handovers,
                "externalCalls": int(grade.get("externalCalls") or 0),
                "codeLoadCalls": int(grade.get("codeLoadCalls") or 0),
            })
        finally:
            bridge.request("close", sessionId=sid)
finally:
    bridge.close()

sys.stdout.write(json.dumps(results))
"""


def _replay_chunk_under_seed(repo_root: Path, chunk: list[dict[str, Any]], hash_seed: str) -> list[dict[str, Any]]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = hash_seed
    proc = subprocess.run(
        [sys.executable, "-c", _REPLAY_WORKER_CODE, str(repo_root)],
        input=json.dumps(chunk),
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Live replay chunk failed (PYTHONHASHSEED={hash_seed}, rc={proc.returncode}):\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout[:1000]}"
        )
    return json.loads(proc.stdout)


def verify_2x_live_bridge_replay(
    repo_root: Path,
    rows: list[dict[str, Any]],
    *,
    workers: int = 3,
) -> dict[str, Any]:
    workers = max(1, min(3, int(workers)))
    # Partition rows into `workers` balanced chunks for RAM-safe parallel replay
    chunks: list[list[dict[str, Any]]] = [[] for _ in range(workers)]
    for i, row in enumerate(rows):
        chunks[i % workers].append(row)
    chunks = [c for c in chunks if c]

    pass_results: dict[str, dict[str, dict[str, Any]]] = {}
    for seed in ("101", "202"):
        t0 = time.monotonic()
        by_id: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            futs = [pool.submit(_replay_chunk_under_seed, repo_root, ch, seed) for ch in chunks]
            for fut in concurrent.futures.as_completed(futs):
                for item in fut.result():
                    by_id[item["id"]] = item
        if len(by_id) != len(rows):
            raise AssertionError(f"Replay seed={seed} verified {len(by_id)}/{len(rows)} tasks")
        pass_results[seed] = by_id
        print(
            f"[polyglot-bench] 2x live replay PYTHONHASHSEED={seed}: {len(by_id)}/{len(rows)} PASSED in {time.monotonic() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    # Assert identical replay stats across PYTHONHASHSEED=101 and 202
    for row in rows:
        tid = row["id"]
        r1 = pass_results["101"][tid]
        r2 = pass_results["202"][tid]
        if r1 != r2:
            raise AssertionError(f"Non-deterministic 2x replay for {tid}: seed101={r1} vs seed202={r2}")

    return {
        "passed": True,
        "verified_tasks": len(rows),
        "total_tasks": len(rows),
        "hash_seeds": ["101", "202"],
        "workers": workers,
        "deterministic_parity": True,
    }


def _validate_benchmark_invariants(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != 160:
        raise AssertionError(f"Expected 160 benchmark tasks, got {len(rows)}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise AssertionError("Duplicate task IDs in PolyglotExecBench v1")

    by_track: dict[str, list[dict[str, Any]]] = {t: [] for t in POLYGLOT_BENCH_TRACKS}
    for r in rows:
        tr = r.get("track")
        if tr not in by_track:
            raise AssertionError(f"Unknown track {tr!r} on {r['id']}")
        by_track[tr].append(r)

    track_summary: dict[str, Any] = {}
    total_pairs = 0
    for tr in POLYGLOT_BENCH_TRACKS:
        grp = by_track[tr]
        if len(grp) != 20:
            raise AssertionError(f"Track {tr} expected 20 tasks, got {len(grp)}")
        pair_counts = Counter(r["pair_id"] for r in grp if r.get("pair_id"))
        bad_pairs = {pid: c for pid, c in pair_counts.items() if c < 2}
        if bad_pairs:
            raise AssertionError(f"Track {tr} has singleton pair_ids: {bad_pairs}")
        n_pairs = len(pair_counts)
        total_pairs += n_pairs

        # Track-specific structural invariants
        if tr == "sql-planner-stateful":
            od_cnt = sum(1 for r in grp if r["task"].get("sqlMode") == "ondemand")
            if od_cnt != 8:
                raise AssertionError(f"Track {tr} expected 8 on-demand db.* tasks, got {od_cnt}")
        elif tr == "wasm-dual-format":
            fw = sum(1 for r in grp if (r.get("metadata") or {}).get("wasmFormat") == "flat-wat")
            ci = sum(1 for r in grp if (r.get("metadata") or {}).get("wasmFormat") == "compact-ir")
            if fw != 10 or ci != 10:
                raise AssertionError(f"Track {tr} expected 10 flat-wat + 10 compact-ir, got {fw}/{ci}")
        elif tr == "large-repo-code-search":
            for r in grp:
                fc = len((r.get("task") or {}).get("files") or {})
                if fc <= 120:
                    raise AssertionError(f"Track {tr} task {r['id']} has only {fc} files (need >120)")
        elif tr == "context-handover":
            for r in grp:
                t = r["task"]
                pt = t.get("handoverPressureTokens")
                if not t.get("enableHandover") or not isinstance(pt, int) or not (4096 <= pt <= 8192):
                    raise AssertionError(f"Track {tr} task {r['id']} invalid handover config: enable={t.get('enableHandover')} pressure={pt}")

        track_summary[tr] = {
            "count": len(grp),
            "languages": dict(sorted(Counter(r.get("language") or r["task"].get("language") or "js" for r in grp).items())),
            "unique_families": len({r["family"] for r in grp}),
            "unique_source_hashes": len({r["sourceHash"] for r in grp}),
            "causal_pair_groups": n_pairs,
            "causal_pair_tasks": sum(pair_counts.values()),
            "pair_ids": sorted(pair_counts.keys()),
        }

    if total_pairs < 40:
        raise AssertionError(f"Expected >= 40 causal pairs overall, got {total_pairs}")

    return {"total_tasks": len(rows), "total_causal_pairs": total_pairs, "tracks": track_summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--copy-to", type=Path, default=DEFAULT_COPY_DIR)
    parser.add_argument("--no-copy", action="store_true")
    parser.add_argument("--stage12-corpus", type=Path, default=DEFAULT_STAGE12_CORPUS)
    parser.add_argument("--realexecbench", type=Path, default=DEFAULT_REALEXECBENCH_PATH)
    parser.add_argument("--workers", type=int, default=3, help="RAM-safe live replay workers (<= 3)")
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print("[polyglot-bench] Building Track 1: sql-planner-stateful...", file=sys.stderr, flush=True)
    t1_rows = export_sql_track()
    print(f"  -> {len(t1_rows)} SQL tasks exported", file=sys.stderr, flush=True)

    print("[polyglot-bench] Building Track 2: wasm-dual-format...", file=sys.stderr, flush=True)
    t2_rows = export_wasm_track(_REPO_ROOT)
    print(f"  -> {len(t2_rows)} WASM tasks exported", file=sys.stderr, flush=True)

    print("[polyglot-bench] Building Track 3: java-native...", file=sys.stderr, flush=True)
    t3_rows = export_java_track()
    print(f"  -> {len(t3_rows)} Java tasks exported", file=sys.stderr, flush=True)

    print("[polyglot-bench] Building Track 4: rust-native...", file=sys.stderr, flush=True)
    t4_rows = export_rust_track()
    print(f"  -> {len(t4_rows)} Rust tasks exported", file=sys.stderr, flush=True)

    print("[polyglot-bench] Building Track 5: c-native...", file=sys.stderr, flush=True)
    t5_rows = export_c_track()
    print(f"  -> {len(t5_rows)} C tasks exported", file=sys.stderr, flush=True)

    bridge = Bridge(_REPO_ROOT, timeout=180.0)
    try:
        print("[polyglot-bench] Building Track 6: cli-stateful-world...", file=sys.stderr, flush=True)
        t6_rows = export_cli_stateful_track(bridge)
        print(f"  -> {len(t6_rows)} CLI/Stateful tasks exported", file=sys.stderr, flush=True)

        print("[polyglot-bench] Building Track 7: large-repo-code-search...", file=sys.stderr, flush=True)
        t7_rows = export_large_repo_track(bridge)
        print(f"  -> {len(t7_rows)} Large-Repo tasks exported", file=sys.stderr, flush=True)

        print("[polyglot-bench] Building Track 8: context-handover...", file=sys.stderr, flush=True)
        t8_rows = export_handover_track(bridge)
        print(f"  -> {len(t8_rows)} Context-Handover tasks exported", file=sys.stderr, flush=True)
    finally:
        bridge.close()

    all_rows = t1_rows + t2_rows + t3_rows + t4_rows + t5_rows + t6_rows + t7_rows + t8_rows

    # 1. Exact cl100k_base token budget enforcement
    init_vals: list[int] = []
    total_vals: list[int] = []
    max_turn_vals: list[int] = []
    for row in all_rows:
        toks = _measure_row_tokens(row["messages"])
        if toks["initialPromptTokens"] > MAX_INITIAL_PROMPT_TOKENS:
            raise AssertionError(f"{row['id']}: initialPromptTokens={toks['initialPromptTokens']} > {MAX_INITIAL_PROMPT_TOKENS}")
        if toks["totalContextTokens"] > MAX_TOTAL_CONTEXT_TOKENS:
            raise AssertionError(f"{row['id']}: totalContextTokens={toks['totalContextTokens']} > {MAX_TOTAL_CONTEXT_TOKENS}")
        if toks["maxTurnTokens"] > MAX_TURN_TOKENS:
            raise AssertionError(f"{row['id']}: maxTurnTokens={toks['maxTurnTokens']} > {MAX_TURN_TOKENS}")
        row.setdefault("metadata", {}).update({
            "initialPromptTokens": toks["initialPromptTokens"],
            "totalContextTokens": toks["totalContextTokens"],
            "maxTurnTokens": toks["maxTurnTokens"],
            "tokenizer": "cl100k_base",
        })
        init_vals.append(toks["initialPromptTokens"])
        total_vals.append(toks["totalContextTokens"])
        max_turn_vals.append(toks["maxTurnTokens"])

    token_audit = {
        "tokenizer": "cl100k_base",
        "passed": True,
        "limits": {
            "initialPromptTokens": MAX_INITIAL_PROMPT_TOKENS,
            "totalContextTokens": MAX_TOTAL_CONTEXT_TOKENS,
            "maxTurnTokens": MAX_TURN_TOKENS,
        },
        "initialPromptTokens": _stats(init_vals),
        "totalContextTokens": _stats(total_vals),
        "maxTurnTokens": _stats(max_turn_vals),
    }

    # 2. Structural & track invariant checks
    inv_report = _validate_benchmark_invariants(all_rows)

    # 3. 2x independent live bridge replay (PYTHONHASHSEED=101 & 202, workers <= 3)
    replay_audit = verify_2x_live_bridge_replay(_REPO_ROOT, all_rows, workers=args.workers)

    # 4. 5-Axis Zero-Leakage Audit vs ALL Stage 12 train+val (9,184) & RealExecBench v1 (256)
    print("[polyglot-bench] Running 5-axis zero-leakage audit (streaming)...", file=sys.stderr, flush=True)
    forbidden, ref_meta = collect_five_axis_forbidden([args.stage12_corpus, args.realexecbench])
    leakage_audit = audit_five_axis_zero_leakage(all_rows, forbidden, raise_on_leak=True)
    leakage_audit["reference_metadata"] = ref_meta
    print(
        f"[polyglot-bench] 5-axis zero-leakage PASSED against {ref_meta['total_reference_rows']} reference rows!",
        file=sys.stderr,
        flush=True,
    )

    # 5. Write frozen benchmark, manifest, and audit
    benchmark_path = out_dir / "benchmark.jsonl"
    manifest_path = out_dir / "manifest.json"
    audit_path = out_dir / "audit.json"

    write_jsonl(benchmark_path, all_rows)
    bench_sha = _sha256_file(benchmark_path)

    manifest = {
        "schema": "polyglot-bench-manifest/1",
        "version": POLYGLOT_BENCH_VERSION,
        "total_tasks": inv_report["total_tasks"],
        "total_causal_pairs": inv_report["total_causal_pairs"],
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": bench_sha,
        "tracks": inv_report["tracks"],
        "token_budgets": token_audit,
        "live_bridge_replay_2x": replay_audit,
        "zero_leakage_audit": leakage_audit,
        "task_ids_by_track": {
            tr: [r["id"] for r in all_rows if r["track"] == tr]
            for tr in POLYGLOT_BENCH_TRACKS
        },
    }
    audit = {
        "schema": "polyglot-bench-audit/1",
        "version": POLYGLOT_BENCH_VERSION,
        "passed": True,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "total_tasks": inv_report["total_tasks"],
        "total_causal_pairs": inv_report["total_causal_pairs"],
        "benchmark_sha256": bench_sha,
        "token_budgets": token_audit,
        "live_bridge_replay_2x": replay_audit,
        "zero_leakage_audit": leakage_audit,
        "tracks": inv_report["tracks"],
    }
    atomic_json(manifest_path, manifest)
    atomic_json(audit_path, audit)

    if not args.no_copy and args.copy_to is not None:
        copy_dir = args.copy_to.resolve()
        if copy_dir != out_dir.resolve():
            copy_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("benchmark.jsonl", "manifest.json", "audit.json"):
                shutil.copy2(out_dir / fname, copy_dir / fname)
            print(f"[polyglot-bench] Copied frozen artifacts to {copy_dir}", file=sys.stderr, flush=True)

    print(json.dumps({
        "version": POLYGLOT_BENCH_VERSION,
        "output_dir": str(out_dir),
        "total_tasks": inv_report["total_tasks"],
        "total_causal_pairs": inv_report["total_causal_pairs"],
        "benchmark_sha256": bench_sha,
        "zero_leakage_passed": leakage_audit["passed"],
        "replay_2x_passed": replay_audit["passed"],
        "token_max": {
            "initial": token_audit["initialPromptTokens"]["max"],
            "total": token_audit["totalContextTokens"]["max"],
            "turn": token_audit["maxTurnTokens"]["max"],
        },
        "tracks": {k: {"count": v["count"], "pairs": v["causal_pair_groups"], "langs": v["languages"]} for k, v in inv_report["tracks"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
