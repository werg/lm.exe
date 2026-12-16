#!/usr/bin/env python3
"""Idempotent Wiring Helper for Wave 19 (`Proof-Assistant Execution Traces + miniF2F-Lean4 Time-to-Proof`).

Cleanly wires Wave 19A/19B/19C into:
  1. `training/configs/inkling-v17-stage14-closing-consolidation-rl.json`
     - `single_turn_sources`: Wave 19A `proof_state_step_exec_train.jsonl`
     - `visual_loop_sources`: Wave 19B `formal_loop_proof_train.jsonl`
     - `likelihood_rl_sources`: Wave 19C `teacher_ll.jsonl`
  2. `training/configs/inkling-v17-stage14-champion-polish.json`
     - `sft_sources`: Wave 19C `teacher_ll.jsonl` (strictly `max_top_line == 1`)
  3. `training/configs/inkling-v17-stage15-rank128-full-consolidation.json`
     - `sft_sources`: Wave 19C `teacher_ll.jsonl`
  4. `tools/build-onpolicy-prefix-repair-ll.py`
     - Blocks `minif2f-lean4-time-to-proof-bench/**/*.jsonl` and `**/minif2f*.jsonl`
       in `_collect_held_out_ids()`
     - Adds Wave 19C `teacher_ll.jsonl` to `CONTINUATION_SOURCES`
  5. `tools/filter-zero-loop-sft.py`
     - Adds blocked-eval-ID protection (`minif2f-lean4-time-to-proof-bench` & `minif2f_test_`)
       so held-out `miniF2F-test` theorems can NEVER pass into future SFT pools.

Safe to run repeatedly (100% idempotent). Supports `--dry-run`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

W19_DIR = "runs/stage14-wave19-proof-assistant-traces"
W19A_TRAIN = f"{W19_DIR}/proof_state_step_exec_train.jsonl"
W19B_TRAIN = f"{W19_DIR}/formal_loop_proof_train.jsonl"
W19C_TEACHER = f"{W19_DIR}/teacher_ll.jsonl"

STAGE14_RL_CFG = REPO_ROOT / "training/configs/inkling-v17-stage14-closing-consolidation-rl.json"
STAGE14_POLISH_CFG = REPO_ROOT / "training/configs/inkling-v17-stage14-champion-polish.json"
STAGE15_CFG = REPO_ROOT / "training/configs/inkling-v17-stage15-rank128-full-consolidation.json"
PREFIX_REPAIR_PY = REPO_ROOT / "tools/build-onpolicy-prefix-repair-ll.py"
FILTER_SFT_PY = REPO_ROOT / "tools/filter-zero-loop-sft.py"


def _upsert_source(sources: list[dict[str, Any]], entry: dict[str, Any]) -> bool:
    for existing in sources:
        if existing.get("path") == entry["path"]:
            changed = False
            for k, v in entry.items():
                if existing.get(k) != v:
                    existing[k] = v
                    changed = True
            return changed
    sources.append(entry)
    return True


def wire_json_config(path: Path, updates: list[tuple[str, dict[str, Any]]], *, dry_run: bool) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path.relative_to(REPO_ROOT)), "status": "missing"}
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    added: list[str] = []
    for key, entry in updates:
        arr = data.setdefault(key, [])
        if _upsert_source(arr, entry):
            changed = True
            added.append(f"{key}:{entry['path']}")
    if changed and not dry_run:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "changed": changed,
        "updates": added,
    }


def wire_prefix_repair_py(*, dry_run: bool) -> dict[str, Any]:
    src = PREFIX_REPAIR_PY.read_text(encoding="utf-8")
    orig = src
    changes: list[str] = []

    if '"**/minif2f*.jsonl"' not in src:
        anchor = '        "**/promptable_software_bench*.jsonl",'
        if anchor not in src:
            raise RuntimeError(f"Expected anchor not found in {PREFIX_REPAIR_PY}")
        src = src.replace(
            anchor,
            anchor
            + '\n        "minif2f-lean4-time-to-proof-bench/**/*.jsonl",'
            + '\n        "**/minif2f*.jsonl",',
            1,
        )
        changes.append("blocked_eval_glob:minif2f")

    if W19C_TEACHER not in src:
        anchor2 = '    ("stage17_wave17b_opsd_desc_to_pseudo", REPO_ROOT / "runs/stage12-wave17-promptable-software/opsd_desc_to_pseudo_train.jsonl"),'
        if anchor2 in src:
            src = src.replace(
                anchor2,
                f'    ("stage14_wave19c_teacher_ll", REPO_ROOT / "{W19C_TEACHER}"),\n' + anchor2,
                1,
            )
            changes.append("continuation_source:wave19c_teacher_ll")

    changed = src != orig
    if changed and not dry_run:
        PREFIX_REPAIR_PY.write_text(src, encoding="utf-8")
    return {
        "path": str(PREFIX_REPAIR_PY.relative_to(REPO_ROOT)),
        "changed": changed,
        "updates": changes,
    }


def wire_filter_sft_py(*, dry_run: bool) -> dict[str, Any]:
    src = FILTER_SFT_PY.read_text(encoding="utf-8")
    orig = src
    changes: list[str] = []

    if "_collect_blocked_eval_ids" not in src:
        helper_block = '''
def _collect_blocked_eval_ids() -> set[str]:
    """Collect strictly held-out benchmark IDs (incl. miniF2F-test) that must never enter SFT pools."""
    blocked: set[str] = set()
    runs_dir = Path(__file__).resolve().parents[1] / "runs"
    for pat in (
        "minif2f-lean4-time-to-proof-bench/**/*.jsonl",
        "**/minif2f*.jsonl",
        "**/promptable_software_bench*.jsonl",
    ):
        for path in runs_dir.glob(pat):
            if not path.is_file() or path.stat().st_size > 50_000_000:
                continue
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    for k in ("id", "task_id", "eval_id"):
                        v = obj.get(k)
                        if isinstance(v, str) and v.strip():
                            blocked.add(v.strip())
            except Exception:
                continue
    return blocked


'''
        anchor = "def filter_jsonl("
        if anchor not in src:
            raise RuntimeError(f"Expected anchor not found in {FILTER_SFT_PY}")
        src = src.replace(anchor, helper_block + anchor, 1)

        loop_anchor = "    dropped_contaminated = 0\n"
        if loop_anchor not in src:
            raise RuntimeError(f"Expected loop anchor not found in {FILTER_SFT_PY}")
        src = src.replace(
            loop_anchor,
            loop_anchor + "    dropped_blocked_eval = 0\n    blocked_eval_ids = _collect_blocked_eval_ids()\n",
            1,
        )

        row_anchor = "        row = json.loads(line)\n"
        if row_anchor not in src:
            raise RuntimeError(f"Expected row anchor not found in {FILTER_SFT_PY}")
        src = src.replace(
            row_anchor,
            row_anchor
            + '        row_ids = {str(row.get(k) or "").strip() for k in ("id", "task_id", "eval_id")}\n'
            + '        if any(rid in blocked_eval_ids or rid.startswith("minif2f_test_") for rid in row_ids if rid):\n'
            + "            dropped_blocked_eval += 1\n"
            + "            continue\n",
            1,
        )

        ret_anchor = '        "dropped_contaminated": dropped_contaminated,\n'
        if ret_anchor in src:
            src = src.replace(
                ret_anchor,
                ret_anchor + '        "dropped_blocked_eval": dropped_blocked_eval,\n',
                1,
            )
        changes.append("blocked_eval_guard:minif2f-lean4-time-to-proof-bench")

    changed = src != orig
    if changed and not dry_run:
        FILTER_SFT_PY.write_text(src, encoding="utf-8")
    return {
        "path": str(FILTER_SFT_PY.relative_to(REPO_ROOT)),
        "changed": changed,
        "updates": changes,
    }


def wire_all(*, dry_run: bool = False) -> dict[str, Any]:
    results = [
        wire_json_config(
            STAGE14_RL_CFG,
            [
                ("single_turn_sources", {"name": "stage14_wave19a_proof_state_step_exec", "path": W19A_TRAIN, "repeat": 14}),
                ("visual_loop_sources", {"name": "stage14_wave19b_formal_loop_proof", "path": W19B_TRAIN, "repeat": 16}),
                ("likelihood_rl_sources", {"name": "stage14_wave19c_mental_kernel_teacher_ll", "path": W19C_TEACHER, "repeat": 16}),
            ],
            dry_run=dry_run,
        ),
        wire_json_config(
            STAGE14_POLISH_CFG,
            [("sft_sources", {"path": W19C_TEACHER, "repeat": 4})],
            dry_run=dry_run,
        ),
        wire_json_config(
            STAGE15_CFG,
            [("sft_sources", {"path": W19C_TEACHER, "repeat": 4})],
            dry_run=dry_run,
        ),
        wire_prefix_repair_py(dry_run=dry_run),
        wire_filter_sft_py(dry_run=dry_run),
    ]
    return {"dry_run": dry_run, "results": results}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="Report wiring changes without modifying files")
    args = ap.parse_args()
    out = wire_all(dry_run=args.dry_run)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
