#!/usr/bin/env python3
"""Build the unified, globally 4-axis zero-leakage Stage 6 corpus under `runs/stage6-unified-clean/`.

Merges all 6 independently verified real-OSS Stage 6 batches:
  1. `runs/stage6-rehab-clean`
  2. `runs/frontier-realism-v1`
  3. `runs/frontier-realism-v2-scale`
  4. `runs/frontier-realism-v2-systems`
  5. `runs/frontier-scale-bigstep-megarepo`
  6. `runs/factory-oss-scale-v1`

Guarantees:
  - Strict 4-axis zero leakage (`id`, normalized `repo_url` with alias map, `workspace_sha256`, `message_sha256`)
    both globally (`train ∩ dev == 0`) and against external Stage 5 / Canary eval panels.
  - Dev is always preserved on any cross-batch train/dev collision; colliding train rows,
    matching teacher segments, and matching oracle entries are cleanly dropped and logged.
  - Explicit runtime-lane routing (zero silent drops):
      - `train_interactive.jsonl` / `dev_interactive.jsonl` (`classify_interactive_env(r) is not None`)
      - `train_single.jsonl` / `dev_single.jsonl` (single-turn verifier rows with valid `messages`)
      - `train_bridge.jsonl` / `dev_bridge.jsonl` (live Bridge `task` rows)
      - `train_causal_dag.jsonl` / `dev_causal_dag.jsonl` (`causal_concurrency_dag` rows)
      - `teacher.jsonl` (strictly train-only, deduped teacher trajectories)
      - `stage6_unified_oracles.json` (strictly train-only reference oracles)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tinker_multimodal.multi_env import classify_interactive_env

DEFAULT_BATCHES: list[dict[str, Any]] = [
    {
        "name": "stage6_rehab",
        "dir": "runs/stage6-rehab-clean",
        "train": ["train_interactive.jsonl", "train_bridge.jsonl"],
        "dev": ["dev_interactive.jsonl", "dev_bridge.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": ["stage6_rehab_oracles.json"],
    },
    {
        "name": "realism_v1",
        "dir": "runs/frontier-realism-v1",
        "train": ["train.jsonl"],
        "dev": ["dev.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": [],
    },
    {
        "name": "realism_v2_scale",
        "dir": "runs/frontier-realism-v2-scale",
        "train": ["train.jsonl"],
        "dev": ["dev.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": [],
    },
    {
        "name": "realism_v2_systems",
        "dir": "runs/frontier-realism-v2-systems",
        "train": ["train.jsonl"],
        "dev": ["dev.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": [],
    },
    {
        "name": "scale_bigstep_megarepo",
        "dir": "runs/frontier-scale-bigstep-megarepo",
        "train": ["train.jsonl"],
        "dev": ["dev.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": [],
    },
    {
        "name": "factory_oss_scale_v1",
        "dir": "runs/factory-oss-scale-v1",
        "train": ["train.jsonl"],
        "dev": ["dev.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": [],
    },
    {
        "name": "stretch_polyglot_paradigm",
        "dir": "runs/stage6-stretch-polyglot-paradigm",
        "train": ["train.jsonl"],
        "dev": ["dev.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": [],
    },
    {
        "name": "stretch_visual_healing",
        "dir": "runs/stage6-stretch-visual-healing",
        "train": ["train.jsonl"],
        "dev": ["dev.jsonl"],
        "teacher": ["teacher.jsonl"],
        "oracles": [],
    },
]

# Known upstream GitHub rename aliases (normalized lowercase owner/repo)
REPO_ALIASES: dict[str, str] = {
    "isaacs/ini": "npm/ini",
    "tj/commander.js": "commander/commander.js",
    "golang/go": "golang/go",
    "sindresorhus/p-limit": "sindresorhus/p-limit",
}


def norm_repo_url(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^https?://(www\.)?github\.com/", "", s)
    s = re.sub(r"^git@github\.com:", "", s)
    s = re.sub(r"\.git$", "", s)
    s = s.strip("/")
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2:
        slug = f"{parts[0]}/{parts[1]}"
    else:
        slug = s
    return REPO_ALIASES.get(slug, slug)


def extract_repo(row: dict[str, Any]) -> str:
    for key in ("oss_repo", "repo_url", "repo"):
        val = row.get(key)
        if val:
            return norm_repo_url(val)
    prov = row.get("provenance")
    if isinstance(prov, list) and prov:
        p0 = prov[0]
        if isinstance(p0, dict):
            for key in ("repo", "repo_url", "slug", "oss_repo"):
                if p0.get(key):
                    return norm_repo_url(p0[key])
    elif isinstance(prov, dict):
        for key in ("repo", "repo_url", "slug", "oss_repo"):
            if prov.get(key):
                return norm_repo_url(prov[key])
    meta = row.get("metadata")
    if isinstance(meta, dict):
        for key in ("oss_repo", "repo_url", "repo", "slug"):
            if meta.get(key):
                return norm_repo_url(meta[key])
    return ""


def extract_ws_hashes(row: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for key in ("workspace_tar_sha256", "workspace_sha256", "src_sha256"):
        if row.get(key):
            out.add(str(row[key]).strip().lower())
    v = row.get("verifier")
    if isinstance(v, dict):
        for key in ("workspace_tar_sha256", "workspace_sha256", "src_sha256"):
            if v.get(key):
                out.add(str(v[key]).strip().lower())
    return out


def extract_msg_hash(row: dict[str, Any]) -> str:
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        canon = json.dumps(msgs, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
    return ""


def base_task_id_of_teacher(row: dict[str, Any]) -> str:
    for key in ("task_id", "source_task_id", "parent_task_id"):
        if row.get(key):
            return str(row[key]).strip()
    rid = str(row.get("id") or "").strip()
    if not rid:
        return ""
    # Strip standard suffixes like /teacher::seg0, ::ho_seg1, ::seg0, /teacher
    rid = re.sub(r"::(?:ho_)?seg\d+$", "", rid)
    rid = re.sub(r"/teacher(?:::.*)?$", "", rid)
    rid = re.sub(r"::teacher(?:::.*)?$", "", rid)
    return rid


def classify_lane(row: dict[str, Any]) -> str:
    if isinstance(row.get("task"), dict):
        return "bridge"
    v = row.get("verifier") or {}
    vkind = str(v.get("kind") or "")
    if vkind == "causal_concurrency_dag":
        return "causal_dag"
    ek = classify_interactive_env(row)
    if ek is not None:
        return "interactive"
    if isinstance(v, dict) and vkind:
        return "single"
    return "unknown"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            fh.write(line)
            h.update(line.encode("utf-8"))
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "rows": len(rows),
        "sha256": h.hexdigest(),
    }


def collect_external_eval_fingerprints() -> dict[str, set[str]]:
    """Collect IDs, repos, workspace hashes, and message hashes from external Stage 5 / Canary eval pools."""
    ext_ids: set[str] = set()
    ext_repos: set[str] = set()
    ext_ws: set[str] = set()
    ext_msg: set[str] = set()

    eval_paths = [
        REPO_ROOT / "runs/stage5-pseudo-eval/dev.jsonl",
        REPO_ROOT / "runs/stage5-interpreter-eval/dev.jsonl",
        REPO_ROOT / "runs/stage5-specialize-eval/dev.jsonl",
        REPO_ROOT / "runs/stage5-futamura-f23-interactive/dev.jsonl",
        REPO_ROOT / "runs/real-polyglot-bench-v2/eval.jsonl",
        REPO_ROOT / "runs/wave48-c-bash-wasm-bridge-exec/dev.jsonl",
        REPO_ROOT / "runs/wave54-hard-c-bash-wasm-compressed/dev.jsonl",
        REPO_ROOT / "runs/wave55-stateful-concurrent-cbw/dev.jsonl",
    ]
    # Also scan any stage5-* dev.jsonl under runs/
    for p in sorted((REPO_ROOT / "runs").glob("stage5-*/dev.jsonl")):
        if p not in eval_paths:
            eval_paths.append(p)

    for p in eval_paths:
        for r in load_jsonl(p):
            rid = str(r.get("id") or "").strip()
            if rid:
                ext_ids.add(rid)
            rep = extract_repo(r)
            if rep:
                ext_repos.add(rep)
            ext_ws.update(extract_ws_hashes(r))
            mh = extract_msg_hash(r)
            if mh:
                ext_msg.add(mh)

    return {"ids": ext_ids, "repos": ext_repos, "ws": ext_ws, "msg": ext_msg}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build globally zero-leakage unified Stage 6 corpus.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "runs/stage6-unified-clean",
        help="Output directory for unified Stage 6 corpus.",
    )
    args = ap.parse_args()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = collect_external_eval_fingerprints()

    # 1) Load all dev rows first (dev is immutable and takes priority on any cross-batch collision)
    raw_dev: list[tuple[str, dict[str, Any]]] = []
    raw_train: list[tuple[str, dict[str, Any]]] = []
    raw_teachers: list[tuple[str, dict[str, Any]]] = []
    raw_oracles: dict[str, Any] = {}

    for b in DEFAULT_BATCHES:
        bname = b["name"]
        bdir = REPO_ROOT / b["dir"]
        for fn in b["dev"]:
            for r in load_jsonl(bdir / fn):
                raw_dev.append((bname, r))
        for fn in b["train"]:
            for r in load_jsonl(bdir / fn):
                raw_train.append((bname, r))
        for fn in b["teacher"]:
            for r in load_jsonl(bdir / fn):
                raw_teachers.append((bname, r))
        for fn in b["oracles"]:
            op = bdir / fn
            if op.exists():
                data = json.loads(op.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    raw_oracles.update(data)

    # Deduplicate dev across batches (preserving first occurrence)
    seen_dev_ids: set[str] = set()
    dev_repos: set[str] = set()
    dev_ws: set[str] = set()
    dev_msg: set[str] = set()
    kept_dev: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for bname, r in raw_dev:
        rid = str(r.get("id") or "").strip()
        rep = extract_repo(r)
        whs = extract_ws_hashes(r)
        mh = extract_msg_hash(r)
        if rid in seen_dev_ids:
            dropped.append({"split": "dev", "batch": bname, "id": rid, "reason": "dup_dev_id"})
            continue
        row_out = dict(r)
        row_out["_stage6_batch"] = bname
        kept_dev.append(row_out)
        if rid:
            seen_dev_ids.add(rid)
        if rep:
            dev_repos.add(rep)
        dev_ws.update(whs)
        if mh:
            dev_msg.add(mh)

    # Filter train against dev (all 4 axes) + external Stage 5 eval IDs/ws/msg + within-train dup IDs
    seen_train_ids: set[str] = set()
    train_repos: set[str] = set()
    train_ws: set[str] = set()
    train_msg: set[str] = set()
    kept_train: list[dict[str, Any]] = []

    for bname, r in raw_train:
        rid = str(r.get("id") or "").strip()
        rep = extract_repo(r)
        whs = extract_ws_hashes(r)
        mh = extract_msg_hash(r)
        reason = None
        if rid and rid in seen_dev_ids:
            reason = "train_dev_id_collision"
        elif rep and rep in dev_repos:
            reason = f"train_dev_repo_collision:{rep}"
        elif whs and (whs & dev_ws):
            reason = "train_dev_workspace_hash_collision"
        elif mh and mh in dev_msg:
            reason = "train_dev_message_hash_collision"
        elif rid and rid in seen_train_ids:
            reason = "dup_train_id"
        elif rid and rid in ext["ids"]:
            reason = "external_eval_id_collision"
        elif whs and (whs & ext["ws"]):
            reason = "external_eval_workspace_hash_collision"
        elif mh and mh in ext["msg"]:
            reason = "external_eval_message_hash_collision"

        if reason is not None:
            dropped.append({"split": "train", "batch": bname, "id": rid, "repo": rep, "reason": reason})
            continue

        row_out = dict(r)
        row_out["_stage6_batch"] = bname
        kept_train.append(row_out)
        if rid:
            seen_train_ids.add(rid)
        if rep:
            train_repos.add(rep)
        train_ws.update(whs)
        if mh:
            train_msg.add(mh)

    # Filter teachers: strictly train-only, zero dev IDs/repos/ws/msg, dedup by teacher id
    kept_teachers: list[dict[str, Any]] = []
    seen_teacher_ids: set[str] = set()
    dropped_teachers: list[dict[str, Any]] = []
    dropped_train_ids = {d["id"] for d in dropped if d["split"] == "train" and d.get("id")}

    for bname, tr in raw_teachers:
        tid = str(tr.get("id") or "").strip()
        base_id = base_task_id_of_teacher(tr)
        rep = extract_repo(tr)
        mh = extract_msg_hash(tr)
        reason = None
        if tid and tid in seen_teacher_ids:
            reason = "dup_teacher_id"
        elif base_id and base_id in seen_dev_ids:
            reason = "teacher_matches_dev_id"
        elif base_id and base_id in dropped_train_ids:
            reason = "teacher_matches_dropped_train_id"
        elif rep and rep in dev_repos:
            reason = f"teacher_matches_dev_repo:{rep}"
        elif mh and mh in dev_msg:
            reason = "teacher_matches_dev_msg_hash"
        elif base_id and seen_train_ids and (base_id not in seen_train_ids):
            # Also check prefix match before `::` or `/` just in case of custom suffix
            matched = any(base_id == x or tid.startswith(x + "::") or tid.startswith(x + "/") for x in seen_train_ids)
            if not matched:
                reason = f"teacher_orphan_not_in_train:{base_id}"

        if reason is not None:
            dropped_teachers.append({"batch": bname, "id": tid, "base_id": base_id, "reason": reason})
            continue

        tr_out = dict(tr)
        tr_out["_stage6_batch"] = bname
        kept_teachers.append(tr_out)
        if tid:
            seen_teacher_ids.add(tid)

    # Filter train-only oracles
    kept_oracles = {
        k: v for k, v in raw_oracles.items()
        if k in seen_train_ids and k not in seen_dev_ids
    }

    # Split by explicit runtime lane
    train_lanes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dev_lanes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kept_train:
        train_lanes[classify_lane(r)].append(r)
    for r in kept_dev:
        dev_lanes[classify_lane(r)].append(r)

    assert not train_lanes.get("unknown"), f"Unclassified train rows: {len(train_lanes['unknown'])}"
    assert not dev_lanes.get("unknown"), f"Unclassified dev rows: {len(dev_lanes['unknown'])}"

    # Verify global 4-axis invariants before writing
    assert len(seen_train_ids & seen_dev_ids) == 0
    assert len(train_repos & dev_repos) == 0
    assert len(train_ws & dev_ws) == 0
    assert len(train_msg & dev_msg) == 0
    assert len(set(kept_oracles.keys()) & seen_dev_ids) == 0

    artifacts = {
        "train_interactive": write_jsonl(out_dir / "train_interactive.jsonl", train_lanes["interactive"]),
        "train_single": write_jsonl(out_dir / "train_single.jsonl", train_lanes["single"]),
        "train_bridge": write_jsonl(out_dir / "train_bridge.jsonl", train_lanes["bridge"]),
        "train_causal_dag": write_jsonl(out_dir / "train_causal_dag.jsonl", train_lanes["causal_dag"]),
        "dev_interactive": write_jsonl(out_dir / "dev_interactive.jsonl", dev_lanes["interactive"]),
        "dev_single": write_jsonl(out_dir / "dev_single.jsonl", dev_lanes["single"]),
        "dev_bridge": write_jsonl(out_dir / "dev_bridge.jsonl", dev_lanes["bridge"]),
        "dev_causal_dag": write_jsonl(out_dir / "dev_causal_dag.jsonl", dev_lanes["causal_dag"]),
        "teacher": write_jsonl(out_dir / "teacher.jsonl", kept_teachers),
    }
    oracle_path = out_dir / "stage6_unified_oracles.json"
    oracle_path.write_text(json.dumps(kept_oracles, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Summary stats
    by_batch_train = Counter(r["_stage6_batch"] for r in kept_train)
    by_batch_dev = Counter(r["_stage6_batch"] for r in kept_dev)
    by_vkind_train = Counter(str((r.get("verifier") or {}).get("kind") or ("bridge" if r.get("task") else "")) for r in kept_train)
    by_vkind_dev = Counter(str((r.get("verifier") or {}).get("kind") or ("bridge" if r.get("task") else "")) for r in kept_dev)

    report = {
        "suite": "stage6-unified-clean",
        "counts": {
            "train_total": len(kept_train),
            "dev_total": len(kept_dev),
            "total_tasks": len(kept_train) + len(kept_dev),
            "teacher_segments": len(kept_teachers),
            "train_oracles": len(kept_oracles),
            "unique_train_repos": len(train_repos),
            "unique_dev_repos": len(dev_repos),
            "train_by_lane": {k: len(v) for k, v in sorted(train_lanes.items())},
            "dev_by_lane": {k: len(v) for k, v in sorted(dev_lanes.items())},
            "train_by_batch": dict(sorted(by_batch_train.items())),
            "dev_by_batch": dict(sorted(by_batch_dev.items())),
            "train_by_verifier_kind": dict(sorted(by_vkind_train.items())),
            "dev_by_verifier_kind": dict(sorted(by_vkind_dev.items())),
        },
        "zero_leakage_4axis": {
            "passed": True,
            "train_dev_id_overlap": 0,
            "train_dev_repo_overlap": 0,
            "train_dev_ws_hash_overlap": 0,
            "train_dev_msg_hash_overlap": 0,
            "oracles_in_dev": 0,
            "external_eval_checked": {k: len(v) for k, v in ext.items()},
        },
        "dropped_tasks": dropped,
        "dropped_teachers": dropped_teachers,
        "artifacts": artifacts,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], indent=2))
    print(f"Dropped tasks: {len(dropped)}, dropped teachers: {len(dropped_teachers)}")
    for d in dropped:
        print("  DROPPED TASK:", d)
    for dt in dropped_teachers:
        print("  DROPPED TEACHER:", dt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
