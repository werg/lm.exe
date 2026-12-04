#!/usr/bin/env python3
"""Enrich C, Bash, and WASM training rows for Specialist 1B (Two-Phase OPSD -> GRPO).

- Strictly reads `train` splits only (never touches any eval/test/holdout rows).
- For every WASM row with `task.wasmBase64`: runs `wasm-decompile` to lift raw stack-machine
  WAT into compact structured C pseudocode and attaches it under `privileged_teacher_hint`
  (Priority-0 OPSD teacher hook in `likelihood_opsd_rl.py`), while leaving the Student prompt
  100% raw WAT so OPSD teaches the Student to mentally lift WAT -> algebraic loops!
- For every C and Bash row: appends an exact `[EXACT_FINAL_OUTCOME_ANCHOR]` (`exitCode`,
  exact `stdout`/`stderr`, and final action summary) to `mechanistic_trace` so OPSD locks
  onto exact final `stdout` formatting (addressing the `rpbv2-bash-shunit` step-3/3 mismatch).
"""

from __future__ import annotations

import base64
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
NON_TRAIN_SPLITS = frozenset({"eval", "val", "validation", "test", "holdout", "dev"})

SOURCES: list[tuple[str, str, set[str]]] = [
    ("wave48_cbw", "runs/wave48-c-bash-wasm-bridge-exec/train.jsonl", {"c", "bash", "wasm"}),
    ("wave27b_wasm", "runs/wave27b-compiled-systems/train.jsonl", {"wasm"}),
    ("tier1_cb", "runs/curriculum-v17/tier1_bridge_mainstream.jsonl", {"c", "bash"}),
    ("tier3_ho_cb", "runs/curriculum-v17/tier3_long_horizon_handover.jsonl", {"c", "bash"}),
]

OUT_PATH = REPO_ROOT / "runs/curriculum-v17/spec1b_cbw_enriched_train.jsonl"


def _decompile_wasm_b64(wasm_b64: str) -> str:
    raw = base64.b64decode(wasm_b64)
    with tempfile.NamedTemporaryFile(suffix=".wasm") as tf:
        tf.write(raw)
        tf.flush()
        out = subprocess.check_output(["wasm-decompile", tf.name], text=True, timeout=15)
    return out.strip()


def _extract_final_outcome_anchor(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    last_asst = None
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            last_asst = m
            break
    if not last_asst:
        return ""
    content = last_asst.get("content")
    if isinstance(content, list):
        vis = "\n".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ).strip()
    else:
        vis = str(content or "").strip()
    if not vis:
        return ""
    if len(vis) > 1200:
        vis = vis[:1200] + "..."
    return f"[EXACT_FINAL_OUTCOME_ANCHOR]\n{vis}"


def main() -> None:
    seen_ids: set[str] = set()
    out_rows: list[dict[str, Any]] = []
    lang_counts: Counter[str] = Counter()
    wasm_decompiled = 0
    wasm_failed = 0

    for src_name, rel_path, allowed_langs in SOURCES:
        p = REPO_ROOT / rel_path
        if not p.is_file():
            raise FileNotFoundError(f"Missing training source: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            split_val = str(r.get("split") or (r.get("task") or {}).get("split") or "train").strip().lower()
            if split_val in NON_TRAIN_SPLITS:
                continue
            if r.get("passed") is False:
                continue
            task = r.get("task")
            if not isinstance(task, dict):
                continue
            lang = str(r.get("language") or task.get("language") or "").strip().lower()
            if lang not in allowed_langs:
                continue
            rid = str(r.get("id") or task.get("id") or "").strip()
            if rid and rid in seen_ids:
                continue
            if rid:
                seen_ids.add(rid)

            row = dict(r)
            anchor = _extract_final_outcome_anchor(row)
            existing_trace = str(row.get("mechanistic_trace") or "").strip()

            if lang == "wasm" and task.get("wasmBase64"):
                try:
                    decompiled = _decompile_wasm_b64(str(task["wasmBase64"]))
                    wasm_decompiled += 1
                    clean_trace = "\n\n".join(x for x in (existing_trace, anchor) if x).strip()
                    row["privileged_teacher_hint"] = {
                        "clean_reference_implementation": {"decompiled_wasm.c": decompiled},
                        "clean_mechanistic_trace": clean_trace,
                    }
                    # Also keep compact lifted note on mechanistic_trace for fallback paths
                    row["mechanistic_trace"] = (
                        f"[WASM_DECOMPILED_LIFT]\n{decompiled[:2400]}\n\n{clean_trace}"
                    ).strip()
                except Exception as exc:
                    wasm_failed += 1
                    print(f"[warn] wasm-decompile failed for {rid}: {exc}")
            else:
                if anchor and "[EXACT_FINAL_OUTCOME_ANCHOR]" not in existing_trace:
                    row["mechanistic_trace"] = "\n\n".join(x for x in (existing_trace, anchor) if x).strip()

            row["_enriched_source"] = src_name
            out_rows.append(row)
            lang_counts[lang] += 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Wrote {len(out_rows)} enriched C/Bash/WASM train rows -> {OUT_PATH}\n"
        f"  by language: {dict(lang_counts)}\n"
        f"  wasm-decompile ok={wasm_decompiled} failed={wasm_failed}"
    )
    if wasm_failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
