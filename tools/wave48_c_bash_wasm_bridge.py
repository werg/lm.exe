#!/usr/bin/env python3
"""Wave 48 Orchestrator: Harvest, Verify, Audit, and Export
`runs/wave48-c-bash-wasm-bridge-exec/{train.jsonl, eval.jsonl, audit.json}`.

Targeted 3-track Real-OSS Bridge + OPSD dataset addressing the 3 failing tracks
on RealPolyglotBench v2:
  - Track A (C):    POSIX/stdio/pointer/file-system messy I/O (5 OSS repos, 30 rows)
  - Track B (Bash): subshells/quoting/pipes/exit-codes/test-harnesses (5 OSS repos, 30 rows)
  - Track C (WASM): WAT/WASM real compiled OSS modules & bytecode execution (5 OSS repos, 30 rows)
Total: 90 rows (72 train / 18 eval = exact 80/20 disjoint-repo split, 15 brand-new OSS repos).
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
from wave48_common import (  # noqa: E402
    AUDIT_PATH,
    CLONE_ROOT,
    EVAL_PATH,
    LANGUAGES,
    OUT_DIR,
    TRAIN_PATH,
    WASM_BUILD_ROOT,
    WAVE_NAME,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    run_tml_v0_dry_run,
    summarize_split,
    verify_pair_divergence,
    verify_rows_live_bridge_parallel,
)
from wave48_track_a_c import build_track_a_c_rows  # noqa: E402
from wave48_track_b_bash import build_track_b_bash_rows  # noqa: E402


def _run_track_c_wasm() -> list[dict[str, Any]]:
    shard_path = OUT_DIR / "shards" / "wasm.jsonl"
    proc = subprocess.run(
        ["node", str(TOOLS_DIR / "wave48_track_c_wasm.mjs")],
        cwd=str(REPO_ROOT),
        capture_output=False,
        text=True,
        timeout=180,
        check=True,
    )
    _ = proc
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

    print("[wave48] Building Track A (C POSIX/stdio/FS OSS)...", file=sys.stderr, flush=True)
    c_rows = build_track_a_c_rows()
    print(f"[wave48] Track A built: {len(c_rows)} rows", file=sys.stderr, flush=True)

    print("[wave48] Building Track B (Bash subshells/quoting/pipes/harnesses OSS)...", file=sys.stderr, flush=True)
    bash_rows = build_track_b_bash_rows()
    print(f"[wave48] Track B built: {len(bash_rows)} rows", file=sys.stderr, flush=True)

    print("[wave48] Building Track C (WASM/WAT compiled OSS)...", file=sys.stderr, flush=True)
    wasm_rows = _run_track_c_wasm()
    print(f"[wave48] Track C built: {len(wasm_rows)} rows", file=sys.stderr, flush=True)

    all_rows = [*c_rows, *bash_rows, *wasm_rows]

    # Verify all counterfactual pairs (including WASM) with shared verifier + stage17b row_pair_key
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

    # Write train.jsonl and eval.jsonl atomically and clean up shards & temp clones
    write_jsonl(TRAIN_PATH, train_rows)
    write_jsonl(EVAL_PATH, eval_rows)
    shutil.rmtree(OUT_DIR / "shards", ignore_errors=True)
    shutil.rmtree(CLONE_ROOT, ignore_errors=True)
    shutil.rmtree(WASM_BUILD_ROOT, ignore_errors=True)

    # Full verification suite
    print("[wave48] Running strict zero-overlap audit across ALL runs/...", file=sys.stderr, flush=True)
    overlap = audit_zero_overlap(train_rows, eval_rows)

    print("[wave48] Running live Bridge replay verification (Gold + 2 Negatives)...", file=sys.stderr, flush=True)
    bridge_train = verify_rows_live_bridge_parallel(train_rows, label="train", workers=6)
    bridge_eval = verify_rows_live_bridge_parallel(eval_rows, label="eval", workers=4)

    print("[wave48] Running SFT hygiene & OPSD hint quality audits...", file=sys.stderr, flush=True)
    hygiene = audit_sft_hygiene(all_rows)
    opsd = audit_opsd_hints(all_rows)

    print("[wave48] Running TmlV0Renderer 65K context dry-run...", file=sys.stderr, flush=True)
    tml_dry = run_tml_v0_dry_run(all_rows)

    tr_sum = summarize_split(train_rows)
    ev_sum = summarize_split(eval_rows)
    coverage_ok = (
        all(tr_sum["by_language"].get(lang, 0) >= 20 for lang in LANGUAGES)
        and all(ev_sum["by_language"].get(lang, 0) >= 4 for lang in LANGUAGES)
        and len(overlap["train_unique_repos"]) >= 12
        and len(overlap["eval_unique_repos"]) >= 3
    )

    passed = bool(
        overlap["passed"]
        and bridge_train["passed"]
        and bridge_eval["passed"]
        and hygiene["passed"]
        and opsd["passed"]
        and tml_dry["passed"]
        and coverage_ok
    )

    audit = {
        "wave": WAVE_NAME,
        "passed": passed,
        "zero_leaks": overlap["zero_leaks"],
        "coverage_ok": coverage_ok,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "total_rows": len(all_rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "train_eval_ratio": f"{len(train_rows)}/{len(eval_rows)} ({100.0 * len(train_rows) / len(all_rows):.1f}%/{100.0 * len(eval_rows) / len(all_rows):.1f}%)",
        "train_summary": tr_sum,
        "eval_summary": ev_sum,
        "zero_overlap_audit": overlap,
        "bridge_live_verification": {
            "train": bridge_train,
            "eval": bridge_eval,
        },
        "sft_hygiene": hygiene,
        "opsd_hint_audit": opsd,
        "tml_v0_dry_run": tml_dry,
    }
    atomic_json(AUDIT_PATH, audit)

    print(
        f"[wave48] COMPLETE passed={passed} rows={len(all_rows)} "
        f"(train={len(train_rows)}, eval={len(eval_rows)}) "
        f"zero_leaks={overlap['zero_leaks']} "
        f"bridge_gold={bridge_train['gold_passed'] + bridge_eval['gold_passed']}/{len(all_rows)} "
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
