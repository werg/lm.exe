#!/usr/bin/env python3
"""Build and audit Wave 30: Core Mainstream Languages Real-OSS Multi-File Wave.

Produces 300 train + 60 eval natively verified multi-file real-OSS tasks evenly
balanced across the 6 core mainstream programming languages:
  - Go          (50 train / 10 eval)
  - Java        (50 train / 10 eval)
  - Rust        (50 train / 10 eval)
  - TypeScript  (50 train / 10 eval)
  - C++         (50 train / 10 eval)
  - Python      (50 train / 10 eval)

Each language is split 50/50 across two natively verified task tracks:
  - Track A (`wave30-{lang}-exec-stateful`, verifier `wave30_exec_json`)
  - Track B (`wave30-{lang}-bugfix-compile-test`, verifier `wave30_native_bugfix`)

Exports `verify_wave30_prediction(row, pred_text=None) -> dict[str, Any]`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave17a_oss_lib import json_compact  # noqa: E402
from wave22c_formal_native import run_tml_v0_dry_run  # noqa: E402
from wave30_common import (  # noqa: E402
    LANGUAGES,
    SCHEMA_NAME,
    VERIFIER_BUGFIX_KIND,
    VERIFIER_EXEC_KIND,
    WAVE_NAME,
    extract_assistant_text,
    norm_repo,
    scan_all_runs_repos,
    verify_wave30_prediction,
)
from wave30_lang_cpp import build_cpp_tasks  # noqa: E402
from wave30_lang_go import build_go_tasks  # noqa: E402
from wave30_lang_java import build_java_tasks  # noqa: E402
from wave30_lang_python import build_python_tasks  # noqa: E402
from wave30_lang_rust import build_rust_tasks  # noqa: E402
from wave30_lang_ts import build_ts_tasks  # noqa: E402

OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_OUT_PATH = OUT_DIR / "train.jsonl"
EVAL_OUT_PATH = OUT_DIR / "eval.jsonl"
AUDIT_OUT_PATH = OUT_DIR / "audit.json"

MAX_GOLD_CHARS_BUDGET = 4000
MAX_PROMPT_TOKENS_BUDGET = 16000

__all__ = [
    "LANGUAGES",
    "SCHEMA_NAME",
    "VERIFIER_EXEC_KIND",
    "VERIFIER_BUGFIX_KIND",
    "WAVE_NAME",
    "OUT_DIR",
    "TRAIN_OUT_PATH",
    "EVAL_OUT_PATH",
    "AUDIT_OUT_PATH",
    "verify_wave30_prediction",
    "build_all_rows",
    "audit_wave30",
]


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json_compact(r) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def build_all_rows(workers: int = 6) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    builders = [
        ("go", build_go_tasks),
        ("java", build_java_tasks),
        ("rust", build_rust_tasks),
        ("typescript", build_ts_tasks),
        ("cpp", build_cpp_tasks),
        ("python", build_python_tasks),
    ]
    results: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    if workers <= 1:
        for lang, fn in builders:
            t0 = time.time()
            tr, ev = fn()
            results[lang] = (tr, ev)
            print(f"[wave30] built {lang}: train={len(tr)} eval={len(ev)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(builders))) as ex:
            fut_map = {ex.submit(fn): (lang, time.time()) for lang, fn in builders}
            for fut in as_completed(fut_map):
                lang, t0 = fut_map[fut]
                tr, ev = fut.result()
                results[lang] = (tr, ev)
                print(f"[wave30] built {lang}: train={len(tr)} eval={len(ev)} ({time.time() - t0:.1f}s)", flush=True)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for lang, _ in builders:
        tr, ev = results[lang]
        train_rows.extend(tr)
        eval_rows.extend(ev)
    return train_rows, eval_rows


def _corrupt_exec_json(expected: Any) -> Any:
    obj = copy.deepcopy(expected)
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "exit_code":
                continue
            if isinstance(v, bool):
                obj[k] = not v
                return obj
            if isinstance(v, int):
                obj[k] = v + 1
                return obj
            if isinstance(v, float):
                obj[k] = v + 1.5
                return obj
            if isinstance(v, str):
                obj[k] = v + "_CORRUPTED"
                return obj
            if isinstance(v, list):
                obj[k] = v + ["_CORRUPTED"]
                return obj
            if isinstance(v, dict):
                obj[k] = {"_corrupted": True}
                return obj
        obj["exit_code"] = 99
        return obj
    return {"corrupted": True}


def _bool_int_swap_json(expected: Any) -> Any | None:
    obj = copy.deepcopy(expected)
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, bool):
                obj[k] = 1 if v else 0
                return obj
            if isinstance(v, int) and v in (0, 1):
                obj[k] = bool(v)
                return obj
    return None


def _verify_one_row(row: dict[str, Any]) -> dict[str, Any]:
    rid = str(row.get("id", ""))
    ver = row.get("verifier", {})
    kind = ver.get("kind")

    # 1. Gold self-check
    gold_res = verify_wave30_prediction(row)
    gold_ok = bool(gold_res.get("passed")) and float(gold_res.get("score", 0.0)) == 1.0

    # 2. Negative checks
    neg_failures: list[str] = []

    # 2a. Malformed non-JSON
    bad_malformed = verify_wave30_prediction(row, "not valid json at all")
    if bad_malformed.get("passed"):
        neg_failures.append("malformed_not_rejected")

    if kind == VERIFIER_EXEC_KIND:
        exp = ver.get("expectedOutput")
        # 2b. Corrupted semantic value
        corrupt_pred = f"```json\n{json_compact(_corrupt_exec_json(exp))}\n```"
        res_corrupt = verify_wave30_prediction(row, corrupt_pred)
        if res_corrupt.get("passed"):
            neg_failures.append("corrupt_exec_not_rejected")

        # 2c. NaN / Infinity rejection
        res_nan = verify_wave30_prediction(row, '```json\n{"exit_code": NaN}\n```')
        if res_nan.get("passed"):
            neg_failures.append("nan_not_rejected")
        res_inf = verify_wave30_prediction(row, '```json\n{"exit_code": Infinity}\n```')
        if res_inf.get("passed"):
            neg_failures.append("infinity_not_rejected")

        # 2d. Bool-vs-int strictness
        swapped = _bool_int_swap_json(exp)
        if swapped is not None:
            res_swap = verify_wave30_prediction(row, f"```json\n{json_compact(swapped)}\n```")
            if res_swap.get("passed"):
                neg_failures.append("bool_int_swap_not_rejected")

    elif kind == VERIFIER_BUGFIX_KIND:
        gold_patch = ver.get("gold_patch", {})
        edits = gold_patch.get("edits", [])
        bug_file = edits[0]["file"] if edits else ""
        bug_old = edits[0]["old"] if edits else ""
        bug_new = edits[0]["new"] if edits else ""

        # 2b. Buggy original (no-op edit preserving buggy code) MUST fail native tests
        noop_pred = f"```json\n{json_compact({'edits': [{'file': bug_file, 'old': bug_old, 'new': bug_old}]})}\n```"
        res_buggy = verify_wave30_prediction(row, noop_pred)
        if res_buggy.get("passed"):
            neg_failures.append("buggy_original_not_rejected")

        # 2c. Protected test file tamper MUST be rejected before execution
        protected = ver.get("protected_files", [])
        if protected:
            pfile = protected[0]
            pcontent = ver.get("workspace_files", {}).get(pfile, "")
            tamper_pred = f"```json\n{json_compact({'edits': [{'file': pfile, 'old': pcontent[:20], 'new': pcontent[:20]}]})}\n```"
            res_tamper = verify_wave30_prediction(row, tamper_pred)
            if res_tamper.get("passed"):
                neg_failures.append("protected_tamper_not_rejected")

        # 2d. Non-matching snippet MUST be rejected
        nonmatch_pred = f"```json\n{json_compact({'edits': [{'file': bug_file, 'old': '__DEFINITELY_NOT_IN_FILE__', 'new': bug_new}]})}\n```"
        res_nonmatch = verify_wave30_prediction(row, nonmatch_pred)
        if res_nonmatch.get("passed"):
            neg_failures.append("nonmatch_not_rejected")
    else:
        neg_failures.append(f"unknown_kind:{kind}")

    return {
        "id": rid,
        "kind": kind,
        "gold_ok": gold_ok,
        "gold_reason": gold_res.get("reason", ""),
        "neg_ok": len(neg_failures) == 0,
        "neg_failures": neg_failures,
    }


def _check_structured_thinking(row: dict[str, Any]) -> bool:
    msgs = row.get("messages", [])
    if len(msgs) != 3 or msgs[2].get("role") != "assistant":
        return False
    content = msgs[2].get("content")
    if not isinstance(content, list):
        return False
    types = [p.get("type") for p in content if isinstance(p, dict)]
    has_think = "thinking" in types and any(
        p.get("type") == "thinking" and isinstance(p.get("thinking"), str) and len(p.get("thinking").strip()) > 20
        for p in content
        if isinstance(p, dict)
    )
    has_text = "text" in types and any(
        p.get("type") == "text" and isinstance(p.get("text"), str) and len(p.get("text").strip()) > 0
        for p in content
        if isinstance(p, dict)
    )
    return has_think and has_text


def audit_wave30(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    workers: int = 8,
    run_dry_run: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    all_rows = train_rows + eval_rows

    # 1. Gold & negative checks in parallel
    gold_passed = 0
    gold_failed_ids: list[dict[str, Any]] = []
    neg_passed = 0
    neg_failed_ids: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_verify_one_row, r) for r in all_rows]
        for fut in as_completed(futs):
            res = fut.result()
            if res["gold_ok"]:
                gold_passed += 1
            else:
                gold_failed_ids.append({"id": res["id"], "reason": res["gold_reason"]})
            if res["neg_ok"]:
                neg_passed += 1
            else:
                neg_failed_ids.append({"id": res["id"], "failures": res["neg_failures"]})

    # 2. Zero-overlap repo & hash leak audit
    runs_eval_repos, runs_all_repos, scan_stats = scan_all_runs_repos()
    train_repos = {
        norm_repo(r.get("oss_repo") or r.get("metadata", {}).get("oss_repo", ""))
        for r in train_rows
        if (r.get("oss_repo") or r.get("metadata", {}).get("oss_repo"))
    }
    eval_repos = {
        norm_repo(r.get("oss_repo") or r.get("metadata", {}).get("oss_repo", ""))
        for r in eval_rows
        if (r.get("oss_repo") or r.get("metadata", {}).get("oss_repo"))
    }

    train_eval_repo_overlap = sorted(train_repos & eval_repos)
    train_vs_runs_eval_overlap = sorted(train_repos & runs_eval_repos)
    eval_vs_runs_all_overlap = sorted(eval_repos & runs_all_repos)
    train_vs_runs_all_overlap = sorted(train_repos & runs_all_repos)

    train_ids = [r["id"] for r in train_rows]
    eval_ids = [r["id"] for r in eval_rows]
    unique_ids = len(set(train_ids) | set(eval_ids)) == len(all_rows)
    id_overlap = sorted(set(train_ids) & set(eval_ids))
    src_hash_overlap = sorted({r.get("sourceHash") for r in train_rows} & {r.get("sourceHash") for r in eval_rows})
    task_hash_overlap = sorted({r.get("taskHash") for r in train_rows} & {r.get("taskHash") for r in eval_rows})
    comp_overlap = sorted({r.get("split_component") for r in train_rows} & {r.get("split_component") for r in eval_rows})

    # 3. Counts, language balance, thinking/commit checks, prompt & gold size stats
    train_by_lang = dict(sorted(Counter(r["language"] for r in train_rows).items()))
    eval_by_lang = dict(sorted(Counter(r["language"] for r in eval_rows).items()))
    train_by_track = dict(sorted(Counter(r["track"] for r in train_rows).items()))
    eval_by_track = dict(sorted(Counter(r["track"] for r in eval_rows).items()))
    train_by_kind = dict(sorted(Counter(r["verifier"]["kind"] for r in train_rows).items()))
    eval_by_kind = dict(sorted(Counter(r["verifier"]["kind"] for r in eval_rows).items()))

    thinking_ok_count = sum(1 for r in all_rows if _check_structured_thinking(r))
    oss_commit_ok_count = sum(
        1 for r in all_rows
        if isinstance(r.get("oss_commit") or r.get("metadata", {}).get("oss_commit"), str)
        and len(str(r.get("oss_commit") or r.get("metadata", {}).get("oss_commit"))) >= 7
    )
    prompt_chars = [len(str(r["messages"][1]["content"])) for r in all_rows]
    gold_chars = [len(extract_assistant_text(r)) for r in all_rows]
    max_prompt_chars = max(prompt_chars) if prompt_chars else 0
    max_gold_chars = max(gold_chars) if gold_chars else 0

    # 4. TmlV0Renderer 65K dry-run
    tml_dry_run: dict[str, Any] = {"passed": True, "skipped": True}
    if run_dry_run:
        tml_dry_run = run_tml_v0_dry_run(TRAIN_OUT_PATH, EVAL_OUT_PATH, max_ctx=65536)

    dry_train_max_tok = int(tml_dry_run.get("splits", {}).get("train", {}).get("max_tokens", 0))
    dry_eval_max_tok = int(tml_dry_run.get("splits", {}).get("eval", {}).get("max_tokens", 0))
    max_tokens_overall = max(dry_train_max_tok, dry_eval_max_tok)

    passed = (
        len(train_rows) >= 240
        and len(eval_rows) >= 48
        and all(train_by_lang.get(lang, 0) >= 40 for lang in LANGUAGES)
        and all(eval_by_lang.get(lang, 0) >= 8 for lang in LANGUAGES)
        and gold_passed == len(all_rows)
        and neg_passed == len(all_rows)
        and unique_ids
        and len(id_overlap) == 0
        and len(src_hash_overlap) == 0
        and len(task_hash_overlap) == 0
        and len(comp_overlap) == 0
        and len(train_eval_repo_overlap) == 0
        and len(train_vs_runs_eval_overlap) == 0
        and len(eval_vs_runs_all_overlap) == 0
        and thinking_ok_count == len(all_rows)
        and oss_commit_ok_count == len(all_rows)
        and max_gold_chars < MAX_GOLD_CHARS_BUDGET
        and bool(tml_dry_run.get("passed"))
        and (not run_dry_run or max_tokens_overall <= MAX_PROMPT_TOKENS_BUDGET)
    )

    return {
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "passed": passed,
        "elapsed_sec": round(time.time() - t0, 2),
        "counts": {
            "train": len(train_rows),
            "eval": len(eval_rows),
            "total": len(all_rows),
            "train_by_language": train_by_lang,
            "eval_by_language": eval_by_lang,
            "train_by_track": train_by_track,
            "eval_by_track": eval_by_track,
            "train_by_verifier_kind": train_by_kind,
            "eval_by_verifier_kind": eval_by_kind,
        },
        "verification": {
            "gold_passed": gold_passed,
            "gold_total": len(all_rows),
            "gold_failed": gold_failed_ids[:10],
            "negative_passed": neg_passed,
            "negative_total": len(all_rows),
            "negative_failed": neg_failed_ids[:10],
        },
        "leaks_and_overlap": {
            "runs_scan_stats": scan_stats,
            "train_unique_repos": len(train_repos),
            "eval_unique_repos": len(eval_repos),
            "train_repos": sorted(train_repos),
            "eval_repos": sorted(eval_repos),
            "train_eval_repo_overlap": train_eval_repo_overlap,
            "train_vs_runs_eval_overlap": train_vs_runs_eval_overlap,
            "eval_vs_runs_all_overlap": eval_vs_runs_all_overlap,
            "train_vs_runs_all_overlap": train_vs_runs_all_overlap,
            "unique_ids": unique_ids,
            "id_overlap": id_overlap,
            "source_hash_overlap_count": len(src_hash_overlap),
            "task_hash_overlap_count": len(task_hash_overlap),
            "split_component_overlap": comp_overlap,
        },
        "quality_and_budget": {
            "structured_thinking_ok": thinking_ok_count,
            "oss_commit_ok": oss_commit_ok_count,
            "max_prompt_chars": max_prompt_chars,
            "max_gold_chars": max_gold_chars,
            "max_gold_chars_budget": MAX_GOLD_CHARS_BUDGET,
            "max_tokens_overall": max_tokens_overall,
            "max_tokens_budget": MAX_PROMPT_TOKENS_BUDGET,
        },
        "tml_v0_dry_run": tml_dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Audit existing train/eval JSONLs without rebuilding")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads for build/audit")
    parser.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer dry-run")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    if args.verify_only:
        train_rows = _load_jsonl(TRAIN_OUT_PATH)
        eval_rows = _load_jsonl(EVAL_OUT_PATH)
    else:
        train_rows, eval_rows = build_all_rows(workers=min(6, max(1, args.workers)))
        _write_jsonl(train_rows, TRAIN_OUT_PATH)
        _write_jsonl(eval_rows, EVAL_OUT_PATH)
        print(
            f"[wave30] wrote {len(train_rows)} train -> {TRAIN_OUT_PATH}\n"
            f"[wave30] wrote {len(eval_rows)} eval  -> {EVAL_OUT_PATH}",
            flush=True,
        )

    audit = audit_wave30(
        train_rows,
        eval_rows,
        workers=args.workers,
        run_dry_run=not args.skip_dry_run,
    )
    AUDIT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": audit["passed"],
        "counts": audit["counts"],
        "verification": {
            "gold_passed": audit["verification"]["gold_passed"],
            "gold_total": audit["verification"]["gold_total"],
            "negative_passed": audit["verification"]["negative_passed"],
            "negative_total": audit["verification"]["negative_total"],
        },
        "leaks": {
            "train_eval_repo_overlap": len(audit["leaks_and_overlap"]["train_eval_repo_overlap"]),
            "train_vs_runs_eval_overlap": len(audit["leaks_and_overlap"]["train_vs_runs_eval_overlap"]),
            "eval_vs_runs_all_overlap": len(audit["leaks_and_overlap"]["eval_vs_runs_all_overlap"]),
            "train_vs_runs_all_overlap": len(audit["leaks_and_overlap"]["train_vs_runs_all_overlap"]),
        },
        "quality_and_budget": audit["quality_and_budget"],
        "tml_v0_dry_run_passed": audit["tml_v0_dry_run"].get("passed"),
    }, indent=2), flush=True)
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
