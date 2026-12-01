#!/usr/bin/env python3
"""Wave 33: Real-OSS Native Side-Effect Bridge Wave Orchestrator
(`Go`, `Ruby`, `PHP`, `Java`, `Rust`, `Python`).

Generates, verifies live through `Bridge`, audits zero overlap across ALL `runs/`,
and runs `TmlV0Renderer` 65K dry-run for:
  - `runs/wave33-bridge-polyglot-sideeffects/train.jsonl`
  - `runs/wave33-bridge-polyglot-sideeffects/eval.jsonl`
  - `runs/wave33-bridge-polyglot-sideeffects/audit.json`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.runner import atomic_json, write_jsonl  # noqa: E402
from wave33_common import (  # noqa: E402
    AUDIT_PATH,
    EVAL_PATH,
    LANGUAGES,
    MAX_CTX_TOKENS,
    MAX_PROMPT_TOKENS_BUDGET,
    OUT_DIR,
    PERMISSIVE_LICENSES,
    TRAIN_PATH,
    WAVE_NAME,
    audit_sft_hygiene,
    audit_zero_overlap,
    run_tml_v0_dry_run,
    summarize_split,
    verify_pair_divergence,
    verify_rows_live_bridge_parallel,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def build_all_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from wave33_specs_go import build_go_rows
    from wave33_specs_java import build_java_rows
    from wave33_specs_php import build_php_rows
    from wave33_specs_py import build_py_rows
    from wave33_specs_ruby import build_ruby_rows
    from wave33_specs_rust import build_rust_rows

    builders = (
        ("go", build_go_rows),
        ("ruby", build_ruby_rows),
        ("php", build_php_rows),
        ("java", build_java_rows),
        ("rust", build_rust_rows),
        ("py", build_py_rows),
    )

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for lang, fn in builders:
        t0 = time.monotonic()
        print(f"[wave33] Building real-OSS Bridge tasks for {lang}...", file=sys.stderr, flush=True)
        tr, ev = fn()
        train_rows.extend(tr)
        eval_rows.extend(ev)
        print(
            f"[wave33] Built {lang}: train={len(tr)}, eval={len(ev)} ({time.monotonic() - t0:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
    return train_rows, eval_rows


def audit_pairs_and_licenses(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bad_licenses: list[dict[str, str]] = []
    missing_side_effects: list[str] = []
    missing_task: list[str] = []

    for r in rows:
        rid = str(r.get("id") or "")
        meta = r.get("metadata") or {}
        lic = str(meta.get("oss_license") or "")
        if lic not in PERMISSIVE_LICENSES:
            bad_licenses.append({"id": rid, "repo": str(meta.get("oss_repo") or ""), "license": lic})
        if not isinstance(r.get("task"), dict):
            missing_task.append(rid)
        if not meta.get("hasRealSideEffects"):
            missing_side_effects.append(rid)
        pid = str(r.get("pairId") or "")
        if pid:
            by_pair[pid].append(r)

    pair_errors: list[str] = []
    for pid, members in sorted(by_pair.items()):
        if len(members) != 2:
            pair_errors.append(f"{pid}: expected 2 members, got {len(members)}")
            continue
        roles = sorted(str(m.get("pairRole") or "") for m in members)
        if roles != ["a", "b"]:
            pair_errors.append(f"{pid}: expected roles ['a', 'b'], got {roles}")
            continue
        a, b = sorted(members, key=lambda m: str(m.get("pairRole")))
        try:
            verify_pair_divergence(a, b)
        except Exception as exc:
            pair_errors.append(f"{pid}: {exc}")

    unpaired = [str(r.get("id")) for r in rows if not r.get("pairId")]
    passed = (
        len(bad_licenses) == 0
        and len(missing_side_effects) == 0
        and len(missing_task) == 0
        and len(unpaired) == 0
        and len(pair_errors) == 0
    )
    return {
        "passed": passed,
        "total_pairs": len(by_pair),
        "unpaired_count": len(unpaired),
        "pair_errors": pair_errors[:20],
        "bad_licenses": bad_licenses[:20],
        "missing_side_effects": missing_side_effects[:20],
        "missing_task": missing_task[:20],
    }


def run_full_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    workers: int = 6,
    skip_dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    all_rows = [*train_rows, *eval_rows]

    print("[wave33] Auditing zero overlap across ALL runs/**/*.jsonl...", file=sys.stderr, flush=True)
    overlap_audit = audit_zero_overlap(train_rows, eval_rows)

    print("[wave33] Auditing permissive licenses, real side effects, and counterfactual pairs...", file=sys.stderr, flush=True)
    pair_lic_audit = audit_pairs_and_licenses(all_rows)
    hygiene_audit = audit_sft_hygiene(all_rows)

    print("[wave33] Running 100% live Bridge gold + negative verification on train.jsonl...", file=sys.stderr, flush=True)
    train_bridge = verify_rows_live_bridge_parallel(train_rows, label="train", workers=workers)

    print("[wave33] Running 100% live Bridge gold + negative verification on eval.jsonl...", file=sys.stderr, flush=True)
    eval_bridge = verify_rows_live_bridge_parallel(eval_rows, label="eval", workers=workers)

    if skip_dry_run:
        tml_audit: dict[str, Any] = {"passed": True, "skipped": True, "max_prompt_tokens": 0, "max_total_tokens": 0}
    else:
        print("[wave33] Running TmlV0Renderer 65K dry-run audit...", file=sys.stderr, flush=True)
        tml_audit = run_tml_v0_dry_run(
            TRAIN_PATH,
            EVAL_PATH,
            max_ctx=MAX_CTX_TOKENS,
            max_prompt_budget=MAX_PROMPT_TOKENS_BUDGET,
        )

    train_summary = summarize_split(train_rows)
    eval_summary = summarize_split(eval_rows)

    coverage_ok = (
        120 <= len(train_rows) <= 150
        and 24 <= len(eval_rows) <= 30
        and overlap_audit["total_unique_repos"] >= 24
        and all(train_summary["by_language"].get(lang, 0) >= 20 for lang in LANGUAGES)
        and all(eval_summary["by_language"].get(lang, 0) >= 4 for lang in LANGUAGES)
        and all(train_summary["repo_count_by_language"].get(lang, 0) >= 3 for lang in LANGUAGES)
        and all(eval_summary["repo_count_by_language"].get(lang, 0) >= 1 for lang in LANGUAGES)
    )

    zero_leaks = bool(overlap_audit["zero_leaks"])
    passed = bool(
        coverage_ok
        and zero_leaks
        and pair_lic_audit["passed"]
        and hygiene_audit["passed"]
        and train_bridge["passed"]
        and eval_bridge["passed"]
        and tml_audit.get("passed")
    )

    return {
        "wave": WAVE_NAME,
        "passed": passed,
        "zero_leaks": zero_leaks,
        "coverage_ok": coverage_ok,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "outputs": {
            "train_jsonl": str(TRAIN_PATH),
            "eval_jsonl": str(EVAL_PATH),
        },
        "train_summary": train_summary,
        "eval_summary": eval_summary,
        "zero_overlap_audit": overlap_audit,
        "pairs_and_licenses_audit": pair_lic_audit,
        "sft_hygiene_audit": hygiene_audit,
        "bridge_live_verification": {
            "train": train_bridge,
            "eval": eval_bridge,
        },
        "tml_v0_dry_run": tml_audit,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true", help="Re-audit existing train/eval JSONLs without rebuilding")
    ap.add_argument("--workers", type=int, default=6, help="Parallel Bridge worker threads for verification")
    ap.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer 65K dry-run")
    args = ap.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        train_rows = _read_jsonl(TRAIN_PATH)
        eval_rows = _read_jsonl(EVAL_PATH)
    else:
        train_rows, eval_rows = build_all_rows()
        write_jsonl(TRAIN_PATH, train_rows)
        write_jsonl(EVAL_PATH, eval_rows)
        print(
            f"[wave33] Wrote train={len(train_rows)} -> {TRAIN_PATH}, eval={len(eval_rows)} -> {EVAL_PATH}",
            file=sys.stderr,
            flush=True,
        )

    audit = run_full_audit(
        train_rows,
        eval_rows,
        workers=max(1, args.workers),
        skip_dry_run=args.skip_dry_run,
    )
    atomic_json(AUDIT_PATH, audit)
    print(
        f"[wave33] COMPLETE passed={audit['passed']} zero_leaks={audit['zero_leaks']} "
        f"train={len(train_rows)} eval={len(eval_rows)} repos={audit['zero_overlap_audit']['total_unique_repos']} "
        f"max_prompt_tok={audit['tml_v0_dry_run'].get('max_prompt_tokens')} "
        f"max_total_tok={audit['tml_v0_dry_run'].get('max_total_tokens')} -> {AUDIT_PATH}",
        file=sys.stderr,
        flush=True,
    )
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
