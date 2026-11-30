#!/usr/bin/env python3
"""Causal-epoch parallel tool-call coalescer for pre-exported JSONL datasets.

Deterministically coalesces consecutive independent navigation/commutative-read
tool calls (`code.list`/`code.search`/`code.load`, `env.get`, `fs.exists`/
`fs.stat`/`fs.readdir`/`fs.readText`, `kv.get`/`kv_get`, `browser.storageGet`,
read-only `http.request` GET/HEAD, read-only `sqlite3.query` SELECT,
`db.table_stats`/`db.index_lookup`/`db.scan_table`) within the same causal epoch
into multi-call `tool_calls: [c1, c2, ...]` turns.

Safety invariants:
1. Never batches across mutating/nondeterministic barriers or control-flow branches.
2. Never batches when a later call's arguments reference any novel token that
   appeared only in an earlier observation of the same candidate batch.
3. Never batches guard-then-read probes (e.g. fs.exists -> fs.readText on same path,
   code.search -> code.load on a returned file/symbol).
4. Defers intermediate post-observation thinking lines to the next assistant turn
   after the coalesced batch's observations arrive so zero future information leaks.
5. Optional `--verify` replays every coalesced row through the live JS/Python
   execution bridges and checks exact observation alignment and `grade.success`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.runner import Bridge, BridgeError, _step_action, read_jsonl, write_jsonl  # noqa: E402
from tinker_py.execution import coalesce_parallel_tool_messages  # noqa: E402


def _row_rank_key(seed: int, row: dict[str, Any], index: int) -> str:
    row_id = str(row.get("id") or f"row-{index}")
    return hashlib.sha256(f"{seed}:{row_id}:{index}".encode("utf-8")).hexdigest()


def verify_row_on_bridge(bridge: Bridge, row: dict[str, Any]) -> tuple[bool, str | None]:
    """Replay a row's assistant turns through the live JS or Python execution bridge."""
    task = row.get("task")
    messages = row.get("messages")
    if not isinstance(task, dict) or not isinstance(messages, list):
        return False, "row missing task dict or messages list"
    session_id: str | None = None
    done = False
    grade: dict[str, Any] = {}
    try:
        started = bridge.request("start", task=task)
        session_id = started["sessionId"]
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                idx += 1
                continue
            expected_obs: list[dict[str, Any]] = []
            look = idx + 1
            while look < len(messages) and isinstance(messages[look], dict) and messages[look].get("role") == "tool":
                expected_obs.append(messages[look])
                look += 1
            response = bridge.request("step", sessionId=session_id, action=_step_action(msg), generatedTokens=0)
            actual_obs = response.get("messages") or []
            if len(actual_obs) != len(expected_obs):
                return False, f"observation count mismatch at msg {idx}: expected {len(expected_obs)}, got {len(actual_obs)}"
            for obs_i, (exp, act) in enumerate(zip(expected_obs, actual_obs)):
                if exp.get("tool_call_id") != act.get("tool_call_id") or exp.get("name") != act.get("name"):
                    return (
                        False,
                        f"observation id/name mismatch at msg {idx} obs {obs_i}: "
                        f"expected ({exp.get('tool_call_id')}, {exp.get('name')}), "
                        f"got ({act.get('tool_call_id')}, {act.get('name')})",
                    )
                if exp.get("content") != act.get("content"):
                    return False, f"observation content mismatch at msg {idx} obs {obs_i} ({exp.get('name')})"
            if response.get("done"):
                done = True
                grade = response.get("grade") or bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
                if look != len(messages):
                    return False, f"conversation continues after completion at msg {idx}"
                break
            idx = look
        if not done:
            grade = bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
        if not (done and grade.get("success")):
            return False, f"replay did not succeed: reason={grade.get('reason')} category={grade.get('failureCategory')}"
        return True, None
    except BridgeError as exc:
        return False, f"bridge error: {exc}"
    except Exception as exc:
        return False, f"unexpected verification error ({type(exc).__name__}): {exc}"
    finally:
        if session_id is not None:
            try:
                bridge.request("close", sessionId=session_id)
            except Exception:
                pass


def coalesce_dataset_rows(
    rows: list[dict[str, Any]],
    *,
    fraction: float = 0.5,
    seed: int = 42,
    max_batch_size: int = 6,
    verify: bool = False,
    fallback_on_verify_failure: bool = False,
    repo: Path = _REPO_ROOT,
    bridge_timeout: float = 60.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Coalesce a deterministic fraction of eligible rows and optionally verify via live bridges."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0.0, 1.0]")
    if max_batch_size < 2 or max_batch_size > 64:
        raise ValueError("max_batch_size must be in [2, 64]")

    candidates: dict[int, dict[str, Any]] = {}
    for idx, row in enumerate(rows):
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        channel = meta.get("reasoningChannel") if isinstance(meta.get("reasoningChannel"), str) else None
        res = coalesce_parallel_tool_messages(messages, max_batch_size=max_batch_size, reasoning_channel=channel)
        if res["turns_after"] < res["turns_before"]:
            candidates[idx] = res

    eligible_indices = sorted(candidates.keys(), key=lambda i: _row_rank_key(seed, rows[i], i))
    target_count = int(round(fraction * len(eligible_indices))) if fraction > 0 else 0
    selected_indices = set(eligible_indices[:target_count])

    output_rows: list[dict[str, Any]] = []
    turns_before_all = 0
    turns_after_all = 0
    turns_before_selected = 0
    turns_after_selected = 0
    tool_turns_before_selected = 0
    tool_turns_after_selected = 0
    parallel_turns_total = 0
    parallel_calls_total = 0
    verified_checked = 0
    verified_passed = 0
    verified_failed: list[dict[str, Any]] = []

    def _count_turns(msgs: list[dict[str, Any]]) -> tuple[int, int]:
        total_t = 0
        tool_t = 0
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "assistant":
                total_t += 1
                if isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
                    tool_t += 1
        return total_t, tool_t

    bridge: Bridge | None = Bridge(repo, timeout=bridge_timeout) if (verify and selected_indices) else None
    try:
        for idx, row in enumerate(rows):
            orig_msgs = row.get("messages") if isinstance(row.get("messages"), list) else []
            orig_total, orig_tool = _count_turns(orig_msgs)
            turns_before_all += orig_total

            if idx not in selected_indices:
                output_rows.append(copy.deepcopy(row))
                turns_after_all += orig_total
                continue

            res = candidates[idx]
            new_row = copy.deepcopy(row)
            new_row["messages"] = res["messages"]
            meta = new_row.setdefault("metadata", {})
            if isinstance(meta, dict):
                meta["parallelCoalesced"] = True
                meta["parallelTurns"] = res["parallel_turns"]
                meta["turnsBeforeCoalesce"] = res["turns_before"]
                meta["turnsAfterCoalesce"] = res["turns_after"]
                feats = meta.get("features")
                if isinstance(feats, list) and "parallel-tool-calls" not in feats:
                    meta["features"] = sorted({*feats, "parallel-tool-calls"})

            if bridge is not None:
                verified_checked += 1
                ok, err = verify_row_on_bridge(bridge, new_row)
                if ok:
                    verified_passed += 1
                else:
                    verified_failed.append({"index": idx, "id": row.get("id"), "error": err})
                    if fallback_on_verify_failure:
                        output_rows.append(copy.deepcopy(row))
                        turns_after_all += orig_total
                        continue

            new_total, new_tool = _count_turns(new_row["messages"])
            output_rows.append(new_row)
            turns_after_all += new_total
            turns_before_selected += orig_total
            turns_after_selected += new_total
            tool_turns_before_selected += orig_tool
            tool_turns_after_selected += new_tool
            parallel_turns_total += res["parallel_turns"]
            parallel_calls_total += res["coalesced_calls"]
    finally:
        if bridge is not None:
            bridge.close()

    coalesced_rows = len(selected_indices) - (len(verified_failed) if fallback_on_verify_failure else 0)
    summary = {
        "input_rows": len(rows),
        "eligible_rows": len(eligible_indices),
        "selected_rows": len(selected_indices),
        "coalesced_rows": coalesced_rows,
        "fraction": fraction,
        "seed": seed,
        "max_batch_size": max_batch_size,
        "turns_before_all": turns_before_all,
        "turns_after_all": turns_after_all,
        "turns_before_selected": turns_before_selected,
        "turns_after_selected": turns_after_selected,
        "tool_turns_before_selected": tool_turns_before_selected,
        "tool_turns_after_selected": tool_turns_after_selected,
        "turn_reduction_selected_pct": (
            round(100.0 * (turns_before_selected - turns_after_selected) / turns_before_selected, 2)
            if turns_before_selected > 0
            else 0.0
        ),
        "tool_turn_reduction_selected_pct": (
            round(100.0 * (tool_turns_before_selected - tool_turns_after_selected) / tool_turns_before_selected, 2)
            if tool_turns_before_selected > 0
            else 0.0
        ),
        "parallel_turns": parallel_turns_total,
        "coalesced_calls": parallel_calls_total,
        "verify": verify,
        "verified_checked": verified_checked,
        "verified_passed": verified_passed,
        "verified_failed": len(verified_failed),
        "verify_pass_rate": (round(verified_passed / verified_checked, 6) if verified_checked > 0 else None),
        "failures": verified_failed[:20],
    }
    return output_rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", required=True, type=Path, help="Input pre-exported JSONL dataset")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Output JSONL dataset path")
    parser.add_argument("--fraction", type=float, default=0.5, help="Fraction of eligible rows to coalesce (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic selection seed (default: 42)")
    parser.add_argument("--max-batch", type=int, default=6, help="Max tool calls per coalesced turn (default: 6)")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of input rows processed")
    parser.add_argument("--verify", action="store_true", help="Replay every coalesced row through live JS/Python bridges")
    parser.add_argument(
        "--fallback-on-verify-failure",
        action="store_true",
        help="Keep original uncoalesced row if live verification fails instead of failing CLI exit code",
    )
    parser.add_argument("--bridge-timeout", type=float, default=60.0, help="Live bridge timeout seconds (default: 60)")
    parser.add_argument("--repo", type=Path, default=_REPO_ROOT, help="Repository root containing bridge workers")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON summary report output path")
    args = parser.parse_args(argv)

    rows = read_jsonl(args.input)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        rows = rows[: args.limit]

    out_rows, summary = coalesce_dataset_rows(
        rows,
        fraction=args.fraction,
        seed=args.seed,
        max_batch_size=args.max_batch,
        verify=args.verify,
        fallback_on_verify_failure=args.fallback_on_verify_failure,
        repo=args.repo.resolve(),
        bridge_timeout=args.bridge_timeout,
    )
    write_jsonl(args.output, out_rows)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.verify and summary["verified_failed"] > 0 and not args.fallback_on_verify_failure:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
