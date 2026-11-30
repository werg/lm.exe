#!/usr/bin/env python3
"""Shared Wave 20 audit utilities: 7-benchmark zero-leakage verifier + Inkling 65K preflight."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_RUNS_ROOT = _REPO_ROOT / "runs"

FROZEN_BENCHMARKS: tuple[tuple[str, str], ...] = (
    ("realexecbench-v1", "realexecbench-v1/benchmark.jsonl"),
    ("polyglot-bench-v1", "polyglot-bench-v1/benchmark.jsonl"),
    ("polyglot-bench-v1-ext", "polyglot-bench-v1-ext/benchmark.jsonl"),
    ("polyglot-bench-v1-fp", "polyglot-bench-v1-fp/benchmark.jsonl"),
    ("real-polyglot-bench-v2", "real-polyglot-bench-v2/benchmark_full_15lang.jsonl"),
    ("spec-exec-bench-v1", "spec-exec-bench-v1/benchmark.jsonl"),
    ("spec-exec-bench-v2", "spec-exec-bench-v2/benchmark.jsonl"),
)


def norm_repo(val: Any) -> str:
    s = str(val or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^https?://github\.com/", "", s)
    s = re.sub(r"^github:", "", s)
    s = re.sub(r"\.git$", "", s)
    s = s.replace("__", "/")
    return s.strip("/")


def extract_oss_repo(row: Mapping[str, Any]) -> str:
    task = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    for d in (row.get("metadata") or {}, task.get("metadata") or {}, row, task):
        if not isinstance(d, Mapping):
            continue
        for k in ("oss_repo", "repo", "repository", "github"):
            val = d.get(k)
            if isinstance(val, str) and val.strip():
                n = norm_repo(val)
                if "/" in n:
                    return n
    return ""


def _extract_leak_keys(rows: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = {
        "id": set(),
        "family": set(),
        "sourceHash": set(),
        "taskHash": set(),
        "split_component": set(),
        "oss_repo": set(),
    }
    for r in rows:
        task = r.get("task") if isinstance(r.get("task"), Mapping) else {}
        rmeta = r.get("metadata") if isinstance(r.get("metadata"), Mapping) else {}
        tmeta = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}

        for val in (r.get("id"), task.get("id")):
            s = str(val or "").strip()
            if s:
                keys["id"].add(s)
                if s.startswith("spec2exec::"):
                    keys["id"].add(s[len("spec2exec::"):])

        for val in (r.get("family"), task.get("family"), rmeta.get("originalFamily"), tmeta.get("originalFamily")):
            s = str(val or "").strip()
            if s:
                keys["family"].add(s)

        for val in (r.get("sourceHash"), task.get("sourceHash")):
            s = str(val or "").strip()
            if s:
                keys["sourceHash"].add(s)

        for val in (r.get("taskHash"), task.get("taskHash"), rmeta.get("taskHash"), tmeta.get("taskHash")):
            s = str(val or "").strip()
            if s:
                keys["taskHash"].add(s)

        for val in (
            r.get("split_component"),
            task.get("split_component"),
            rmeta.get("split_component"),
            tmeta.get("split_component"),
        ):
            s = str(val or "").strip()
            if s:
                keys["split_component"].add(s)

        repo = extract_oss_repo(r)
        if repo:
            keys["oss_repo"].add(repo)
    return keys


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def audit_zero_leakage_vs_7_benchmarks(
    rows: Sequence[Mapping[str, Any]],
    *,
    runs_root: Path = MAIN_RUNS_ROOT,
) -> dict[str, Any]:
    """Verify strictly 0 overlaps across id/family/sourceHash/taskHash/split_component/oss_repo against ALL 7 frozen benchmarks."""
    cand_keys = _extract_leak_keys(rows)
    by_benchmark: dict[str, Any] = {}
    all_zero = True
    missing_benchmarks: list[str] = []

    for label, rel in FROZEN_BENCHMARKS:
        bpath = runs_root / rel
        if not bpath.is_file():
            missing_benchmarks.append(str(bpath))
            all_zero = False
            by_benchmark[label] = {"missing": str(bpath)}
            continue
        b_rows = iter_jsonl(bpath)
        b_keys = _extract_leak_keys(b_rows)
        overlaps: dict[str, Any] = {}
        bench_clean = True
        for field in ("id", "family", "sourceHash", "taskHash", "split_component", "oss_repo"):
            ov = sorted(cand_keys[field] & b_keys[field])
            overlaps[field] = len(ov)
            if ov:
                overlaps[f"{field}_samples"] = ov[:10]
                bench_clean = False
                all_zero = False
        by_benchmark[label] = {
            "rows": len(b_rows),
            "clean": bench_clean,
            "overlaps": overlaps,
        }

    return {
        "passed": all_zero and len(missing_benchmarks) == 0,
        "benchmarks_checked": len(FROZEN_BENCHMARKS),
        "missing_benchmarks": missing_benchmarks,
        "candidate_counts": {k: len(v) for k, v in cand_keys.items()},
        "by_benchmark": by_benchmark,
    }


def collect_all_frozen_benchmark_repos(runs_root: Path = MAIN_RUNS_ROOT) -> set[str]:
    repos: set[str] = set()
    for _, rel in FROZEN_BENCHMARKS:
        bpath = runs_root / rel
        if bpath.is_file():
            repos |= _extract_leak_keys(iter_jsonl(bpath))["oss_repo"]
    return repos
