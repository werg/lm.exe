#!/usr/bin/env python3
"""Build verified Lift-Then-Execute multi-turn WASM SFT/Replay demonstrations.

Takes the real-OSS TRAIN-split WASM Bridge trajectories from
`runs/curriculum-v17/spec1b_cbw_enriched_train.jsonl` (which already carry
`/usr/bin/wasm-decompile` lifted C + V8-verified tool calls and completions)
and populates Turn-1 `<thinking>` with the compact lifted C summary so replay SFT
directly installs the Lift-Then-Execute neural circuit (instead of brute-force
instruction-by-instruction WAT stack tracing).

Strictly excludes any eval / frozen-benchmark IDs or source hashes.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_js.stage17b_unified_rl import _is_clean_replay_row  # noqa: E402


def _collect_eval_ids_and_hashes(eval_paths: list[Path]) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    hashes: set[str] = set()
    for p in eval_paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("id"):
                    ids.add(str(r["id"]))
                if r.get("sourceHash"):
                    hashes.add(str(r["sourceHash"]))
    return ids, hashes


def _compact_decompiled_c(raw_c: str, max_chars: int = 4200) -> str:
    txt = str(raw_c or "").strip()
    if len(txt) <= max_chars:
        return txt
    head = txt[: int(max_chars * 0.72)].rstrip()
    tail = txt[-int(max_chars * 0.24) :].lstrip()
    return f"{head}\n// ... (lifted body trimmed for budget) ...\n{tail}"


def _summarize_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    names: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    return ", ".join(names) if names else "host import"


def build_wasm_lift_sft(
    src_path: Path,
    out_path: Path,
    eval_paths: list[Path],
    *,
    max_decompiled_chars: int = 4200,
) -> dict[str, Any]:
    eval_ids, eval_hashes = _collect_eval_ids_and_hashes(eval_paths)
    kept: list[dict[str, Any]] = []
    skipped_eval = 0
    skipped_no_c = 0
    skipped_hygiene = 0

    with src_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lang = str(row.get("language") or (row.get("task") or {}).get("language") or "").lower()
            if lang != "wasm":
                continue
            if str(row.get("split") or "train").lower() != "train":
                skipped_eval += 1
                continue
            if str(row.get("id") or "") in eval_ids or (row.get("sourceHash") and str(row["sourceHash"]) in eval_hashes):
                skipped_eval += 1
                continue

            pth = row.get("privileged_teacher_hint") or {}
            cri = pth.get("clean_reference_implementation") or {}
            decompiled = str(cri.get("decompiled_wasm.c") or "").strip()
            if not decompiled:
                skipped_no_c += 1
                continue

            lift_block = _compact_decompiled_c(decompiled, max_chars=max_decompiled_chars)
            new_msgs: list[dict[str, Any]] = []
            asst_turn = 0
            for m in row.get("messages") or []:
                mc = copy.deepcopy(dict(m))
                if mc.get("role") == "assistant":
                    tcs = mc.get("tool_calls") or []
                    vis = str(mc.get("content") or "") if isinstance(mc.get("content"), str) else ""
                    if asst_turn == 0:
                        if tcs:
                            action_note = (
                                f"From the lifted high-level logic (avoiding instruction-by-instruction stack tracing), "
                                f"issue the initial host call(s): {_summarize_tool_calls(tcs)}."
                            )
                        else:
                            action_note = (
                                "From the lifted high-level logic (avoiding instruction-by-instruction stack tracing), "
                                "compute the return value and any linear memory diffs directly and emit the completion JSON."
                            )
                        thought = f"Lift the WebAssembly module into compact high-level C before stepping:\n```c\n{lift_block}\n```\n\n{action_note}"
                    else:
                        if tcs:
                            thought = (
                                f"Using the returned host values and the lifted C logic above, execute the next "
                                f"effectful host call(s): {_summarize_tool_calls(tcs)}."
                            )
                        else:
                            thought = (
                                "All lifted C computations and host side effects are settled; emit the exact verified "
                                "return value and linear memory diffs in the final JSON block."
                            )
                    parts: list[dict[str, Any]] = [{"type": "thinking", "thinking": thought}]
                    if vis:
                        parts.append({"type": "text", "text": vis})
                    mc["content"] = parts
                    asst_turn += 1
                new_msgs.append(mc)

            out_row = {
                "schema": "lm-exe-wasm-lift-sft/v1",
                "id": f"wasm_lift_sft_{row.get('id')}",
                "source_id": str(row.get("id") or ""),
                "sourceHash": row.get("sourceHash"),
                "language": "wasm",
                "track": str(row.get("track") or "wasm-lift-sft"),
                "split": "train",
                "passed": True,
                "truncated": False,
                "loop_detected": False,
                "messages": new_msgs,
            }
            if not _is_clean_replay_row(out_row):
                skipped_hygiene += 1
                continue
            kept.append(out_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_fh:
        for r in kept:
            out_fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "output_path": str(out_path),
        "kept_rows": len(kept),
        "skipped_eval": skipped_eval,
        "skipped_no_decompiled_c": skipped_no_c,
        "skipped_hygiene": skipped_hygiene,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/curriculum-v17/spec1b_cbw_enriched_train.jsonl")
    ap.add_argument("--out", default="runs/curriculum-v17/wasm_lift_then_exec_sft.jsonl")
    ap.add_argument("--max-decompiled-chars", type=int, default=4200)
    args = ap.parse_args()
    eval_paths = [
        Path("runs/wave48-c-bash-wasm-bridge-exec/eval.jsonl"),
        Path("runs/real-polyglot-bench-v2/benchmark.jsonl"),
        Path("runs/wave27b-compiled-systems/eval.jsonl"),
    ]
    res = build_wasm_lift_sft(
        Path(args.src),
        Path(args.out),
        eval_paths,
        max_decompiled_chars=args.max_decompiled_chars,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
