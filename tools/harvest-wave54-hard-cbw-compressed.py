#!/usr/bin/env python3
"""Wave 54 Orchestrator: Harvest, Verify, Audit, and Export
`runs/wave54-hard-c-bash-wasm-compressed/{train.jsonl, eval.jsonl, audit.json}`.

Targeted 4-track Real-OSS-ONLY dataset addressing the 4 Canary Gate bottlenecks:
  1. `c_hard_bridge`       (30 rows: 24 train / 6 eval, 5 brand-new C OSS repos)
  2. `bash_hard_bridge`    (30 rows: 24 train / 6 eval, 5 brand-new Bash OSS repos)
  3. `wasm_hard_bridge`    (30 rows: 24 train / 6 eval, 5 brand-new C->WASM/WAT OSS repos)
  4. `compressed_exec_oss` (30 rows: 24 train / 6 eval, 5 brand-new long-loop algorithmic OSS repos)

Total: 120 rows (96 train / 24 eval = exact 80/20 disjoint-repo split, 20 brand-new OSS repos).
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.runner import atomic_json, write_jsonl  # noqa: E402
from tinker_js.stage17b_unified_rl import row_pair_key  # noqa: E402
from wave54_common import (  # noqa: E402
    AUDIT_PATH,
    BRIDGE_TRACKS,
    CLONE_ROOT,
    EVAL_PATH,
    OUT_DIR,
    TRACKS,
    TRAIN_PATH,
    WASM_BUILD_ROOT,
    WAVE_NAME,
    audit_opsd_hints,
    audit_sft_hygiene,
    run_strict_zero_leakage_audit,
    run_tml_v0_dry_run,
    summarize_split,
    verify_compressed_single_turn_rows,
    verify_pair_divergence,
    verify_rows_live_bridge_parallel,
)
from wave54_track_bash import build_track_bash_rows  # noqa: E402
from wave54_track_c import build_track_c_rows  # noqa: E402
from wave54_track_compressed import build_track_compressed_rows  # noqa: E402


def _run_track_wasm() -> list[dict[str, Any]]:
    shard_path = OUT_DIR / "shards" / "wasm.jsonl"
    subprocess.run(
        ["node", str(TOOLS_DIR / "wave54_track_wasm.mjs")],
        cwd=str(REPO_ROOT),
        capture_output=False,
        text=True,
        timeout=240,
        check=True,
    )
    rows: list[dict[str, Any]] = []
    with shard_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[wave54] Building Track 1 (c_hard_bridge)...", file=sys.stderr, flush=True)
    c_rows = build_track_c_rows()
    print(f"[wave54] Track 1 built: {len(c_rows)} rows", file=sys.stderr, flush=True)

    print("[wave54] Building Track 2 (bash_hard_bridge)...", file=sys.stderr, flush=True)
    bash_rows = build_track_bash_rows()
    print(f"[wave54] Track 2 built: {len(bash_rows)} rows", file=sys.stderr, flush=True)

    print("[wave54] Building Track 3 (wasm_hard_bridge)...", file=sys.stderr, flush=True)
    wasm_rows = _run_track_wasm()
    print(f"[wave54] Track 3 built: {len(wasm_rows)} rows", file=sys.stderr, flush=True)

    print("[wave54] Building Track 4 (compressed_exec_oss)...", file=sys.stderr, flush=True)
    comp_rows = build_track_compressed_rows()
    print(f"[wave54] Track 4 built: {len(comp_rows)} rows", file=sys.stderr, flush=True)

    all_rows = [*c_rows, *bash_rows, *wasm_rows, *comp_rows]

    # Verify all 60 counterfactual pairs
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        pk = row_pair_key(r)
        if not pk:
            raise RuntimeError(f"Row {r.get('id')} missing pair key for stage17b_unified_rl.row_pair_key")
        by_pair[pk].append(r)
    for pid, pair in sorted(by_pair.items()):
        if len(pair) != 2:
            raise RuntimeError(f"Pair {pid} has {len(pair)} rows (expected 2)")
        pair.sort(key=lambda x: str(x.get("pairRole") or ""))
        verify_pair_divergence(pair[0], pair[1])

    train_rows = [r for r in all_rows if r.get("split") == "train"]
    eval_rows = [r for r in all_rows if r.get("split") == "eval"]
    if len(train_rows) + len(eval_rows) != len(all_rows):
        raise RuntimeError("Some rows missing valid split ('train'/'eval')")

    write_jsonl(TRAIN_PATH, train_rows)
    write_jsonl(EVAL_PATH, eval_rows)
    shutil.rmtree(OUT_DIR / "shards", ignore_errors=True)
    shutil.rmtree(CLONE_ROOT, ignore_errors=True)
    shutil.rmtree(WASM_BUILD_ROOT, ignore_errors=True)

    # 1. Strict 5-axis zero-leakage audit
    print("[wave54] Running strict 5-axis zero-leakage audit...", file=sys.stderr, flush=True)
    leakage = run_strict_zero_leakage_audit(train_rows, eval_rows)

    # 2. Live Bridge verification (Tracks 1-3: Gold + wrong-outcome + wrong-side-effect negatives)
    bridge_train_rows = [r for r in train_rows if r.get("track") in BRIDGE_TRACKS]
    bridge_eval_rows = [r for r in eval_rows if r.get("track") in BRIDGE_TRACKS]
    print(
        f"[wave54] Running live Bridge verification (train={len(bridge_train_rows)}, eval={len(bridge_eval_rows)})...",
        file=sys.stderr,
        flush=True,
    )
    bridge_train = verify_rows_live_bridge_parallel(bridge_train_rows, label="train", workers=6)
    bridge_eval = verify_rows_live_bridge_parallel(bridge_eval_rows, label="eval", workers=4)

    # 3. Single-turn semantic verifier check (Track 4: Gold + corrupted negative)
    comp_train_rows = [r for r in train_rows if r.get("track") == "compressed_exec_oss"]
    comp_eval_rows = [r for r in eval_rows if r.get("track") == "compressed_exec_oss"]
    print(
        f"[wave54] Running single-turn semantic verification (train={len(comp_train_rows)}, eval={len(comp_eval_rows)})...",
        file=sys.stderr,
        flush=True,
    )
    comp_train = verify_compressed_single_turn_rows(comp_train_rows, label="train-compressed")
    comp_eval = verify_compressed_single_turn_rows(comp_eval_rows, label="eval-compressed")

    # 4. SFT hygiene, OPSD hint quality, and TmlV0Renderer 65K context dry-run
    print("[wave54] Running SFT hygiene, OPSD hint, and TmlV0Renderer 65K audits...", file=sys.stderr, flush=True)
    hygiene = audit_sft_hygiene(all_rows)
    opsd = audit_opsd_hints(all_rows)
    tml_dry = run_tml_v0_dry_run(all_rows)

    tr_sum = summarize_split(train_rows)
    ev_sum = summarize_split(eval_rows)
    coverage_ok = (
        all(tr_sum["by_track"].get(tr, 0) == 24 for tr in TRACKS)
        and all(ev_sum["by_track"].get(tr, 0) == 6 for tr in TRACKS)
        and len(leakage["train_unique_repos"]) == 16
        and len(leakage["eval_unique_repos"]) == 4
    )

    passed = bool(
        leakage["passed"]
        and bridge_train["passed"]
        and bridge_eval["passed"]
        and comp_train["passed"]
        and comp_eval["passed"]
        and hygiene["passed"]
        and opsd["passed"]
        and tml_dry["passed"]
        and coverage_ok
    )

    audit = {
        "wave": WAVE_NAME,
        "passed": passed,
        "zero_leaks": leakage["zero_leaks"],
        "coverage_ok": coverage_ok,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_rows": len(all_rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "train_summary": tr_sum,
        "eval_summary": ev_sum,
        "zero_leakage_audit": leakage,
        "bridge_live_verification": {
            "train": bridge_train,
            "eval": bridge_eval,
        },
        "compressed_single_turn_verification": {
            "train": comp_train,
            "eval": comp_eval,
        },
        "sft_hygiene": hygiene,
        "opsd_hint_audit": opsd,
        "tml_v0_dry_run": tml_dry,
    }
    atomic_json(AUDIT_PATH, audit)

    print(
        f"[wave54] COMPLETE passed={passed} rows={len(all_rows)} "
        f"(train={len(train_rows)}, eval={len(eval_rows)}) "
        f"zero_leaks={leakage['zero_leaks']} "
        f"bridge_gold={bridge_train['gold_passed'] + bridge_eval['gold_passed']}/{len(bridge_train_rows) + len(bridge_eval_rows)} "
        f"comp_gold={comp_train['gold_passed'] + comp_eval['gold_passed']}/{len(comp_train_rows) + len(comp_eval_rows)} "
        f"opsd_ok={opsd['mechanistic_trace_ok']}/{len(all_rows)} "
        f"tml_max_prompt={tml_dry['max_prompt_tokens']} "
        f"tml_max_total={tml_dry['max_total_tokens']}",
        file=sys.stderr,
        flush=True,
    )
    if not passed:
        print(json.dumps(audit, indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
