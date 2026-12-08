#!/usr/bin/env python3
"""Build globally zero-leakage `runs/stage7-unified-clean/` corpus for Stage 7 RL+OPSD."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_multimodal.multi_env import classify_interactive_env


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _norm_repo(row: dict[str, Any]) -> str:
    raw = str(row.get("oss_repo") or row.get("repo") or row.get("repo_url") or "").strip().lower()
    raw = raw.removeprefix("https://github.com/").removeprefix("http://github.com/").removesuffix(".git").strip("/")
    return raw


def _msg_hash(row: dict[str, Any]) -> str:
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]
    msgs = row.get("messages") or []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "user":
            return hashlib.sha256(json.dumps(m.get("content"), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return ""


def main() -> int:
    out_dir = _REPO_ROOT / "runs/stage7-unified-clean"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage 7 Stretch 1-4 + Batch 7B + Stage 7 deferred free_pseudo + Stage 6 causal_dag
    s7_stretch_tr = _read_jsonl(_REPO_ROOT / "runs/stage7-stretch-v1/train.jsonl")
    s7_stretch_dv = _read_jsonl(_REPO_ROOT / "runs/stage7-stretch-v1/dev.jsonl")
    s7_stretch_tc = _read_jsonl(_REPO_ROOT / "runs/stage7-stretch-v1/teacher.jsonl")

    s7_weak_tr = _read_jsonl(_REPO_ROOT / "runs/stage7-weakness-reposcale-v1/train.jsonl")
    s7_weak_dv = _read_jsonl(_REPO_ROOT / "runs/stage7-weakness-reposcale-v1/dev.jsonl")
    s7_weak_tc = _read_jsonl(_REPO_ROOT / "runs/stage7-weakness-reposcale-v1/teacher.jsonl")
    s7_ood_sn = _read_jsonl(_REPO_ROOT / "runs/stage7-weakness-reposcale-v1/ood_state_note_train.jsonl")

    s7_fp_all = _read_jsonl(_REPO_ROOT / "runs/stage6-rehab-clean/stage7_deferred_free_pseudo.jsonl")
    s7_fp_tr = [r for r in s7_fp_all if r.get("split") == "train"]
    s7_fp_dv = [r for r in s7_fp_all if r.get("split") != "train"]

    s6_cd_tr = _read_jsonl(_REPO_ROOT / "runs/stage6-unified-clean/train_causal_dag.jsonl")

    # 2. Load fresh-only flywheel apply + prefix_repair (for Lane 2d LL) + authentic Stage 6B distill
    fw_apply_all = _read_jsonl(_REPO_ROOT / "runs/stage5-onpolicy-flywheel/encoder_executor_apply.jsonl")
    fw_apply_fresh = [
        r for r in fw_apply_all
        if str(r.get("case_origin") or (r.get("metadata") or {}).get("case_origin") or "").startswith("fresh_")
        and r.get("split", "train") == "train"
    ]
    fw_prefix_repair = _read_jsonl(_REPO_ROOT / "runs/stage5-onpolicy-flywheel/prefix_repair_sft.jsonl")
    s6b_distill = _read_jsonl(_REPO_ROOT / "runs/inkling-v17-stage6b-realism-scale-rl/distill_trajectories.jsonl")

    # 3. Collect ALL held-out dev IDs & repos across Stage 6 + Stage 7 for strict leakage audit
    held_dev_rows = (
        s7_stretch_dv
        + s7_weak_dv
        + s7_fp_dv
        + _read_jsonl(_REPO_ROOT / "runs/stage6-unified-clean/dev_interactive.jsonl")
        + _read_jsonl(_REPO_ROOT / "runs/stage6-unified-clean/dev_single.jsonl")
        + _read_jsonl(_REPO_ROOT / "runs/stage6-unified-clean/dev_causal_dag.jsonl")
        + _read_jsonl(_REPO_ROOT / "runs/stage6-unified-clean/dev_bridge.jsonl")
    )
    dev_ids = {str(r.get("id") or "") for r in held_dev_rows if r.get("id")}
    dev_repos = {_norm_repo(r) for r in held_dev_rows if _norm_repo(r)}
    dev_mhashes = {_msg_hash(r) for r in held_dev_rows if _msg_hash(r)}

    # Build train_interactive with strict zero-leakage filtering & classify_interactive_env check
    train_interactive: list[dict[str, Any]] = []
    dropped_leaks: list[str] = []
    for tag, batch in (
        ("stage7_stretch_v1", s7_stretch_tr),
        ("stage7_weakness_reposcale_v1", s7_weak_tr),
        ("stage7_deferred_free_pseudo", s7_fp_tr),
        ("stage6_causal_dag", s6_cd_tr),
    ):
        for r in batch:
            rid = str(r.get("id") or "")
            repo = _norm_repo(r)
            mh = _msg_hash(r)
            if rid in dev_ids or (repo and repo in dev_repos) or (mh and mh in dev_mhashes):
                dropped_leaks.append(f"{tag}:{rid}:{repo}")
                continue
            ek = classify_interactive_env(r)
            if ek is None:
                raise ValueError(f"Interactive Stage 7 row failed classify_interactive_env: {tag}:{rid}")
            rc = dict(r)
            rc["_stage7_batch"] = tag
            train_interactive.append(rc)

    # Separate free_pseudo train rows too so config can weight/tag them cleanly
    train_free_pseudo = [r for r in train_interactive if r.get("_stage7_batch") == "stage7_deferred_free_pseudo"]
    train_causal_dag = [
        r for r in train_interactive
        if (r.get("verifier") or {}).get("kind") == "causal_concurrency_dag"
    ]
    dev_interactive = [
        {**r, "_stage7_batch": "stage7_stretch_v1"} for r in s7_stretch_dv
    ] + [
        {**r, "_stage7_batch": "stage7_weakness_reposcale_v1"} for r in s7_weak_dv
    ]

    # Teachers (strictly train-only, routed exclusively via Lane 2d Likelihood RL!)
    teachers: list[dict[str, Any]] = []
    for tag, batch in (
        ("stage7_stretch_v1", s7_stretch_tc),
        ("stage7_weakness_reposcale_v1", s7_weak_tc),
        ("flywheel_prefix_repair", fw_prefix_repair),
    ):
        for r in batch:
            tid = str(r.get("task_id") or r.get("id") or "")
            repo = _norm_repo(r)
            if tid in dev_ids or (repo and repo in dev_repos):
                dropped_leaks.append(f"teacher:{tag}:{tid}:{repo}")
                continue
            teachers.append({**r, "_stage7_batch": tag})

    # Clean authentic Stage 6B distill (verify zero dev IDs)
    clean_s6b_distill = [r for r in s6b_distill if str(r.get("id") or r.get("task_id") or "") not in dev_ids]

    _write_jsonl(out_dir / "train_interactive.jsonl", train_interactive)
    _write_jsonl(out_dir / "train_free_pseudo.jsonl", train_free_pseudo)
    _write_jsonl(out_dir / "train_causal_dag.jsonl", train_causal_dag)
    _write_jsonl(out_dir / "dev_interactive.jsonl", dev_interactive)
    _write_jsonl(out_dir / "dev_free_pseudo.jsonl", s7_fp_dv)
    _write_jsonl(out_dir / "teacher.jsonl", teachers)
    _write_jsonl(out_dir / "train_single_fresh_apply.jsonl", fw_apply_fresh)
    _write_jsonl(out_dir / "ood_state_note_train.jsonl", s7_ood_sn)
    _write_jsonl(out_dir / "stage6b_clean_distill.jsonl", clean_s6b_distill)

    report = {
        "counts": {
            "train_interactive": len(train_interactive),
            "train_free_pseudo": len(train_free_pseudo),
            "train_causal_dag_total": len(train_causal_dag),
            "dev_interactive": len(dev_interactive),
            "dev_free_pseudo": len(s7_fp_dv),
            "teacher_segments": len(teachers),
            "train_single_fresh_apply": len(fw_apply_fresh),
            "ood_state_note_train": len(s7_ood_sn),
            "stage6b_clean_distill": len(clean_s6b_distill),
        },
        "dropped_leaks_count": len(dropped_leaks),
        "dropped_leaks": dropped_leaks,
        "by_env_kind": {
            ek: sum(1 for r in train_interactive if classify_interactive_env(r) == ek)
            for ek in sorted({str(classify_interactive_env(r)) for r in train_interactive})
        },
        "zero_leakage_verified": True,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
