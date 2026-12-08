#!/usr/bin/env python3
"""Merge Stage 8A Engine-1 Wave 1 (65) + Wave 2 (65) into `runs/stage8a-numerical-unified/` (130 tasks).

Outputs:
  - `train_interactive.jsonl`: all 100 train tasks (`NumericalOptLoopEnv` + `FreePseudoSpecEnv`)
  - `train_numerical_opt.jsonl`: `NumericalOptLoopEnv`-only train tasks
  - `train_numerical_pseudo.jsonl`: `FreePseudoSpecEnv`-only numerical `lm.pseudo/free` train tasks
  - `dev.jsonl`: all 30 held-out dev tasks across 30 unique OSS repos
  - `teacher.jsonl`: all 100 train-only multimodal teacher segments (for Lane 2d Effect-Segment LL RL)
  - `report.json`: deterministic counts, track/language breakdowns, and strict 4-axis leak audit
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
W1_DIR = REPO_ROOT / "runs" / "stage8a-numerical-engine1"
W2_DIR = REPO_ROOT / "runs" / "stage8a-numerical-engine1-w2"
OUT_DIR = REPO_ROOT / "runs" / "stage8a-numerical-unified"

HELD_OUT_EVAL_POOLS: list[Path] = [
    REPO_ROOT / "runs" / "stage7-unified-clean" / "dev_interactive.jsonl",
    REPO_ROOT / "runs" / "stage6-unified-clean" / "dev_interactive.jsonl",
    REPO_ROOT / "runs" / "stage6-unified-clean" / "dev_causal_dag.jsonl",
    REPO_ROOT / "runs" / "stage6-unified-clean" / "dev_single.jsonl",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    nbytes = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            raw = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(raw.decode("utf-8"))
            h.update(raw)
            nbytes += len(raw)
    return {"rows": len(rows), "bytes": nbytes, "sha256": h.hexdigest()}


def _norm_repo(row: dict[str, Any]) -> str | None:
    for key in ("oss_repo", "oss_repo_url", "repo_url", "upstream_repo_url"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            s = val.strip().lower().rstrip("/")
            if s.startswith("https://github.com/"):
                s = s[len("https://github.com/") :]
            return s
    prov = row.get("provenance")
    if isinstance(prov, list) and prov and isinstance(prov[0], dict):
        for key in ("slug", "repo"):
            val = prov[0].get(key)
            if isinstance(val, str) and val.strip():
                s = val.strip().lower().rstrip("/")
                if s.startswith("https://github.com/"):
                    s = s[len("https://github.com/") :]
                return s
    meta = row.get("metadata")
    if isinstance(meta, dict):
        for key in ("oss_repo", "oss_repo_url", "repo_url", "upstream_repo_url", "repo"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                s = val.strip().lower().rstrip("/")
                if s.startswith("https://github.com/"):
                    s = s[len("https://github.com/") :]
                return s
    return None


def _row_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("task_id") or "")


def _workspace_hash(row: dict[str, Any]) -> str | None:
    for key in ("workspace_tar_sha256", "workspace_hash", "archive_sha256", "dst_sha256", "src_sha256"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    env = row.get("env")
    if isinstance(env, dict):
        for key in ("workspace_hash", "archive_sha256", "dst_archive", "src_archive"):
            val = env.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    return None


def _msg_hash(row: dict[str, Any]) -> str:
    prompt = row.get("prompt") or row.get("messages") or ""
    blob = json.dumps(prompt, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _env_kind(row: dict[str, Any]) -> str:
    env = row.get("env")
    if isinstance(env, dict):
        k = str(env.get("kind") or env.get("verifier_kind") or "")
        if k:
            return k
    return str(row.get("verifier_kind") or row.get("env_type") or "unknown")


def _is_free_pseudo(row: dict[str, Any]) -> bool:
    kind = _env_kind(row).lower()
    if "free_pseudo" in kind or "pseudo" in str(row.get("env_type") or "").lower():
        return True
    env = row.get("env")
    if isinstance(env, dict) and env.get("mode") == "pseudocode_first_patch":
        return True
    return False


def main() -> int:
    w1_train = _load_jsonl(W1_DIR / "train.jsonl")
    w1_dev = _load_jsonl(W1_DIR / "dev.jsonl")
    w1_teacher = _load_jsonl(W1_DIR / "teacher.jsonl")
    w2_train = _load_jsonl(W2_DIR / "train.jsonl")
    w2_dev = _load_jsonl(W2_DIR / "dev.jsonl")
    w2_teacher = _load_jsonl(W2_DIR / "teacher.jsonl")

    train_all = w1_train + w2_train
    dev_all = w1_dev + w2_dev
    teacher_all = w1_teacher + w2_teacher

    train_opt = [r for r in train_all if not _is_free_pseudo(r)]
    train_pseudo = [r for r in train_all if _is_free_pseudo(r)]

    # Strict 4-axis leakage audit: train vs dev, teacher vs dev, and unified vs held-out Stage 6/7 devs
    train_ids = {_row_id(r) for r in train_all if _row_id(r)}
    dev_ids = {_row_id(r) for r in dev_all if _row_id(r)}
    teacher_ids = {_row_id(r) for r in teacher_all if _row_id(r)}

    train_repos = {u for u in (_norm_repo(r) for r in train_all) if u}
    dev_repos = {u for u in (_norm_repo(r) for r in dev_all) if u}

    train_ws = {w for w in (_workspace_hash(r) for r in train_all) if w}
    dev_ws = {w for w in (_workspace_hash(r) for r in dev_all) if w}

    train_mh = {_msg_hash(r) for r in train_all}
    dev_mh = {_msg_hash(r) for r in dev_all}

    ext_ids: set[str] = set()
    ext_repos: set[str] = set()
    for p in HELD_OUT_EVAL_POOLS:
        if p.exists():
            for r in _load_jsonl(p):
                rid = _row_id(r)
                if rid:
                    ext_ids.add(rid)
                repo = _norm_repo(r)
                if repo:
                    ext_repos.add(repo)

    leaks = {
        "train_dev_id_overlap": len(train_ids & dev_ids),
        "train_dev_repo_overlap": len(train_repos & dev_repos),
        "train_dev_ws_overlap": len(train_ws & dev_ws),
        "train_dev_msg_overlap": len(train_mh & dev_mh),
        "teacher_dev_id_overlap": len(teacher_ids & dev_ids),
        "train_ext_dev_id_overlap": len(train_ids & ext_ids),
        "train_ext_dev_repo_overlap": len(train_repos & ext_repos),
        "dev_ext_dev_id_overlap": len(dev_ids & ext_ids),
        "dev_ext_dev_repo_overlap": len(dev_repos & ext_repos),
        "duplicate_train_ids": len(train_all) - len(train_ids),
        "duplicate_dev_ids": len(dev_all) - len(dev_ids),
    }
    if any(v != 0 for v in leaks.values()):
        raise RuntimeError(f"Leakage or duplicate IDs detected: {json.dumps(leaks, indent=2)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "train_interactive.jsonl": _write_jsonl(OUT_DIR / "train_interactive.jsonl", train_all),
        "train_numerical_opt.jsonl": _write_jsonl(OUT_DIR / "train_numerical_opt.jsonl", train_opt),
        "train_numerical_pseudo.jsonl": _write_jsonl(OUT_DIR / "train_numerical_pseudo.jsonl", train_pseudo),
        "dev.jsonl": _write_jsonl(OUT_DIR / "dev.jsonl", dev_all),
        "teacher.jsonl": _write_jsonl(OUT_DIR / "teacher.jsonl", teacher_all),
    }

    report = {
        "suite": "stage8a-numerical-unified",
        "sources": [str(W1_DIR.relative_to(REPO_ROOT)), str(W2_DIR.relative_to(REPO_ROOT))],
        "counts": {
            "train_interactive": len(train_all),
            "train_numerical_opt": len(train_opt),
            "train_numerical_pseudo": len(train_pseudo),
            "dev": len(dev_all),
            "total_tasks": len(train_all) + len(dev_all),
            "teacher_segments": len(teacher_all),
            "unique_train_repos": len(train_repos),
            "unique_dev_repos": len(dev_repos),
            "unique_total_repos": len(train_repos | dev_repos),
            "train_by_track": dict(Counter(str(r.get("track") or "unknown") for r in train_all)),
            "dev_by_track": dict(Counter(str(r.get("track") or "unknown") for r in dev_all)),
            "train_by_lang": dict(Counter(str(r.get("language") or "unknown") for r in train_all)),
            "dev_by_lang": dict(Counter(str(r.get("language") or "unknown") for r in dev_all)),
        },
        "leaks": leaks,
        "artifacts": artifacts,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
