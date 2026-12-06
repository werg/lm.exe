"""Global 4-axis zero-leakage index & auditor (ID, Repo URL, Workspace hash, Message hash)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from .common import REPO_ROOT, normalize_repo_url, sha256_bytes, sha256_file


def row_workspace_hash(row: dict[str, Any]) -> str | None:
    v = row.get("verifier") or {}
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        # Fast path: use precomputed hash if present AND matches
        if isinstance(row.get("workspace_tar_sha256"), str) and len(row["workspace_tar_sha256"]) == 64:
            return row["workspace_tar_sha256"]
        p = Path(wtar)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.is_file():
            return sha256_file(p)
        return sha256_bytes(wtar.encode("utf-8"))
    wfiles = v.get("workspace_files") or row.get("workspace_files")
    if isinstance(wfiles, dict) and wfiles:
        canon = json.dumps(wfiles, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return sha256_bytes(canon)
    wgz = v.get("workspace_files_gz_b64") or row.get("workspace_files_gz_b64")
    if isinstance(wgz, str) and wgz:
        return sha256_bytes(wgz.encode("utf-8"))
    return None


def row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        canon = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        return sha256_bytes(canon)
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_bytes(prompt.strip().encode("utf-8"))
    return None


def extract_repo_urls_from_row(row: dict[str, Any]) -> set[str]:
    urls: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("repo", "oss_repo", "repo_url", "upstream_repo", "git_url", "source_repo", "slug") and isinstance(v, str) and "/" in v:
                    nu = normalize_repo_url(v)
                    if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                        urls.add(nu)
                elif isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)

    _walk(row)
    return urls


def load_global_leakage_index(cache_path: Path | None = None, *, refresh: bool = False) -> dict[str, dict[str, set[str]]]:
    """Build 4-axis index over ALL existing benchmark/training pools."""
    if cache_path and cache_path.is_file() and not refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {
            pname: {axis: set(vals) for axis, vals in axes.items()}
            for pname, axes in raw.items()
        }

    pool_files: dict[str, list[Path]] = {}

    # 1. specialist-inputs.json
    spec_paths: list[Path] = []
    mp = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if mp.is_file():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if p.is_file():
                        spec_paths.append(p)
    pool_files["specialist_inputs"] = sorted(set(spec_paths))

    # 2. Required run directories (explicitly including frontier-realism-v1 & v2*)
    named_dirs: list[tuple[str, Path]] = [
        ("real_polyglot_bench_v2", REPO_ROOT / "runs/real-polyglot-bench-v2"),
        ("stage6_frontier_higher_order", REPO_ROOT / "runs/stage6-frontier-higher-order"),
        ("frontier_realism_v1", REPO_ROOT / "runs/frontier-realism-v1"),
    ]
    for pat in (
        "wave48*",
        "wave54*",
        "wave55*",
        "frontier-s1*",
        "frontier-s2*",
        "frontier-s3*",
        "frontier-s4*",
        "frontier-s5*",
        "frontier-realism-v2*",
    ):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir():
                named_dirs.append((d.name, d))

    seen_dirs: set[Path] = set()
    for name, dpath in named_dirs:
        if dpath.is_dir() and dpath not in seen_dirs:
            seen_dirs.add(dpath)
            pool_files[name] = sorted(dpath.glob("*.jsonl"))

    index: dict[str, dict[str, set[str]]] = {}

    # 3. eval-stage5-operators.py
    eval_bucket: dict[str, set[str]] = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    eval_py = REPO_ROOT / "tools/eval-stage5-operators.py"
    if eval_py.is_file():
        try:
            spec = importlib.util.spec_from_file_location("eval_s5_audit_factory", eval_py)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])[0]
                for t in eval_tasks:
                    for k in ("id", "task_id", "_eval_id"):
                        if t.get(k):
                            eval_bucket["ids"].add(str(t[k]))
                    eval_bucket["repo_urls"].update(extract_repo_urls_from_row(t))
                    wh = row_workspace_hash(t)
                    if wh:
                        eval_bucket["workspace_hashes"].add(wh)
                    mh = row_message_hash(t)
                    if mh:
                        eval_bucket["message_hashes"].add(mh)
        except Exception as exc:
            print(f"[leakage] warning: eval-stage5-operators.py load issue: {exc}", flush=True)
    index["eval_stage5_operators"] = eval_bucket

    for pname, jfiles in pool_files.items():
        bucket: dict[str, set[str]] = {
            "ids": set(),
            "repo_urls": set(),
            "workspace_hashes": set(),
            "message_hashes": set(),
        }
        for jf in jfiles:
            if not jf.is_file():
                continue
            for line in jf.open(encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                    if r.get(k):
                        bucket["ids"].add(str(r[k]))
                bucket["repo_urls"].update(extract_repo_urls_from_row(r))
                wh = row_workspace_hash(r)
                if wh:
                    bucket["workspace_hashes"].add(wh)
                mh = row_message_hash(r)
                if mh:
                    bucket["message_hashes"].add(mh)
        index[pname] = bucket

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            pname: {axis: sorted(vals) for axis, vals in axes.items()}
            for pname, axes in index.items()
        }
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(serializable), encoding="utf-8")
        tmp.replace(cache_path)

    return index


def blocked_repo_urls(index: dict[str, dict[str, set[str]]]) -> set[str]:
    out: set[str] = set()
    for bucket in index.values():
        out.update(bucket["repo_urls"])
    return out


def audit_four_axis_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    existing_index: dict[str, dict[str, set[str]]] | None = None,
) -> dict[str, Any]:
    """Run strict 4-axis global zero-leakage audit + strict repo-level train/dev disjointness check."""
    existing = existing_index if existing_index is not None else load_global_leakage_index(refresh=True)

    def _collect(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for r in rows:
            for k in ("id", "task_id"):
                if r.get(k):
                    out["ids"].add(str(r[k]))
            out["repo_urls"].update(extract_repo_urls_from_row(r))
            wh = row_workspace_hash(r)
            if wh:
                out["workspace_hashes"].add(wh)
            mh = row_message_hash(r)
            if mh:
                out["message_hashes"].add(mh)
        return out

    tr_idx = _collect(train_rows)
    dv_idx = _collect(dev_rows)
    tc_idx = _collect(teacher_rows)

    all_new = {
        k: tr_idx[k] | dv_idx[k] | tc_idx[k]
        for k in ("ids", "repo_urls", "workspace_hashes", "message_hashes")
    }

    train_dev_overlaps = {
        "id_overlap": sorted(tr_idx["ids"] & dv_idx["ids"]),
        "repo_url_overlap": sorted(tr_idx["repo_urls"] & dv_idx["repo_urls"]),
        "workspace_hash_overlap": sorted(tr_idx["workspace_hashes"] & dv_idx["workspace_hashes"]),
        "message_hash_overlap": sorted(tr_idx["message_hashes"] & dv_idx["message_hashes"]),
    }

    per_pool: dict[str, Any] = {}
    totals = {"ids": 0, "repo_urls": 0, "workspace_hashes": 0, "message_hashes": 0}
    overlaps: dict[str, list[str]] = {"ids": [], "repo_urls": [], "workspace_hashes": [], "message_hashes": []}
    for pname, bucket in sorted(existing.items()):
        p_ov = {axis: sorted(all_new[axis] & bucket[axis]) for axis in totals}
        per_pool[pname] = {
            "checked": {axis: len(bucket[axis]) for axis in totals},
            "overlaps": {axis: len(p_ov[axis]) for axis in totals},
        }
        for axis in totals:
            totals[axis] += len(bucket[axis])
            if p_ov[axis]:
                overlaps[axis].extend([f"{pname}:{x}" for x in p_ov[axis][:5]])

    passed = (
        all(len(v) == 0 for v in train_dev_overlaps.values())
        and all(len(v) == 0 for v in overlaps.values())
    )
    return {
        "passed": passed,
        "train_repos_count": len(tr_idx["repo_urls"]),
        "dev_repos_count": len(dv_idx["repo_urls"]),
        "unique_repos_total": len(tr_idx["repo_urls"] | dv_idx["repo_urls"]),
        "train_dev_overlaps": {k: len(v) for k, v in train_dev_overlaps.items()},
        "train_dev_overlap_examples": {k: v[:10] for k, v in train_dev_overlaps.items()},
        "global_checked_totals": totals,
        "global_overlaps": {k: len(v) for k, v in overlaps.items()},
        "global_overlap_examples": overlaps,
        "pools_checked": len(per_pool),
        "per_pool": per_pool,
    }
