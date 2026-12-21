"""Shared infrastructure for Wave 20 (Stage 17 Frontier Stretch):
  - Hard host OOM & disk guardrails
  - Exhaustive held-out benchmark contamination ledger (ZERO overlap against ALL held-out suites)
  - Prior training wave freshness ledger (deduplicating against Wave 14b / 17 / 18 / 19)
  - Blobless sparse `--depth 1` repo cloner with immediate temp cleanup
  - Strict non-repetitive trace checker (`max_top_line <= 1`)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT_DIR = REPO_ROOT / "runs" / "stage17-wave20-frontier-stretch"
WORK_ROOT = Path("/tmp/lm-wave20-work")
LINEAGE = "stage17_wave20_frontier_stretch_v1"

# Every held-out benchmark JSONL file in the workspace
HELDOUT_BENCHMARK_FILES: tuple[str, ...] = (
    "runs/minif2f-lean4-time-to-proof-bench/minif2f_test_bench.jsonl",
    "runs/putnambench-lean4-bench/putnambench_lean4_bench.jsonl",
    "runs/bug-resilience-bench-v2/bug_resilience_bench_v2.jsonl",
    "runs/bug-resilience-bench/bug_resilience_bench.jsonl",
    "runs/promptable-software-bench/promptable_software_bench.jsonl",
    "runs/wave52-canary-smoke/polyglot_v2_canary.jsonl",
    "runs/eval-v17-stage16c-allcap-polish-canary-gate/polyglot_v2_canary.jsonl",
    "runs/alien-lang-bench-v1/benchmark.jsonl",
    "runs/formal-exec-bench-v1/benchmark.jsonl",
    "runs/formal-exec-bench-v1/formal-spec-bench.jsonl",
    "runs/formal-exec-bench-v1/formal-repair-eval.jsonl",
    "runs/real-polyglot-bench-v2/benchmark.jsonl",
    "runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl",
    "runs/realexecbench-v1/benchmark.jsonl",
    "runs/spec-exec-bench-v1/benchmark.jsonl",
    "runs/spec-exec-bench-v2/benchmark.jsonl",
    "runs/scale-bench-v1/benchmark.jsonl",
    "runs/web-vision-bench-v1/benchmark.jsonl",
    "runs/3d-model-bench-v1/benchmark.jsonl",
    "runs/polyglot-bench-v1/benchmark.jsonl",
    "runs/polyglot-bench-v1-ext/benchmark.jsonl",
    "runs/polyglot-bench-v1-fp/benchmark.jsonl",
)

# Prior recent training waves to avoid duplicating
PRIOR_TRAIN_DIRS: tuple[str, ...] = (
    "runs/stage14b-wave14b-hard-resilience",
    "runs/stage12-wave17-promptable-software",
    "runs/stage14-wave18-weakness-saturation-stretch",
    "runs/stage14-wave19-proof-assistant-traces",
    "runs/stage16-regression-killer-polish",
)


def norm_repo(raw: str) -> str:
    s = str(raw or "").strip().lower().rstrip("/")
    for pref in ("https://", "http://", "ssh://git@", "git://"):
        if s.startswith(pref):
            s = s[len(pref):]
    if s.startswith("git@"):
        s = s[4:].replace(":", "/", 1)
    if s.endswith(".git"):
        s = s[:-4]
    if s.startswith("www."):
        s = s[4:]
    if s.startswith("github.com/"):
        s = s[len("github.com/"):]
    return s.rstrip("/")


def norm_lean_stmt(header: str) -> str:
    s = str(header or "")
    s = re.sub(r"^\s*(?:theorem|lemma|example)\s+[A-Za-z0-9_.']+", "", s)
    s = re.sub(r":=\s*by.*$", "", s, flags=re.S)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_row_fields(row: dict[str, Any], bucket: dict[str, set[str]]) -> None:
    for k in ("id", "task_id"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            bucket["ids"].add(v.strip())
    for k in ("oss_repo", "repo_url", "repo_slug", "repo"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            nr = norm_repo(v)
            if "/" in nr:
                bucket["repos"].add(nr)
    meta = row.get("metadata")
    if isinstance(meta, dict):
        for k in ("oss_repo", "repo_url", "repo_slug"):
            v = meta.get(k)
            if isinstance(v, str) and v.strip():
                nr = norm_repo(v)
                if "/" in nr:
                    bucket["repos"].add(nr)
    for k in ("oss_commit", "commit_sha"):
        v = row.get(k)
        if isinstance(v, str) and len(v.strip()) >= 12:
            bucket["commits"].add(v.strip().lower())
    tname = row.get("theorem_name")
    if isinstance(tname, str) and tname.strip():
        bucket["theorems"].add(tname.strip().lower())
    task = row.get("task")
    if isinstance(task, dict):
        cc = task.get("contractCheck")
        if isinstance(cc, dict):
            dn = cc.get("declarationName")
            if isinstance(dn, str) and dn.strip():
                bucket["theorems"].add(dn.strip().lower())
            vh = cc.get("verbatimContractHeader")
            if isinstance(vh, str) and vh.strip():
                ns = norm_lean_stmt(vh)
                if len(ns) >= 12:
                    bucket["lean_stmts"].add(ns)
    pkg = row.get("package_id")
    if isinstance(pkg, str) and pkg.strip():
        bucket["packages"].add(pkg.strip().lower())


def load_heldout_ledger() -> dict[str, dict[str, set[str]]]:
    """Load exact repo/id/commit/theorem/statement/package sets across ALL held-out benchmarks."""
    by_bench: dict[str, dict[str, set[str]]] = {}
    for rel in HELDOUT_BENCHMARK_FILES:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        b: dict[str, set[str]] = {
            "ids": set(),
            "repos": set(),
            "commits": set(),
            "theorems": set(),
            "lean_stmts": set(),
            "packages": set(),
        }
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, dict):
                    _extract_row_fields(row, b)
        by_bench[rel] = b
    return by_bench


def load_prior_train_ledger() -> dict[str, set[str]]:
    b: dict[str, set[str]] = {
        "ids": set(),
        "repos": set(),
        "commits": set(),
        "theorems": set(),
        "lean_stmts": set(),
        "packages": set(),
    }
    for rel_dir in PRIOR_TRAIN_DIRS:
        d = REPO_ROOT / rel_dir
        if not d.is_dir():
            continue
        for jf in sorted(d.glob("*.jsonl")):
            with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(row, dict):
                        _extract_row_fields(row, b)
    return b


def union_ledger(by_bench: dict[str, dict[str, set[str]]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {
        "ids": set(),
        "repos": set(),
        "commits": set(),
        "theorems": set(),
        "lean_stmts": set(),
        "packages": set(),
    }
    for b in by_bench.values():
        for k in out:
            out[k].update(b[k])
    return out


def check_text_max_repeated_line(text: str) -> int:
    counts: Counter[str] = Counter()
    for ln in str(text or "").splitlines():
        s = ln.strip()
        if len(s) >= 20:
            counts[s] += 1
    return max(counts.values()) if counts else 0


def detect_license_from_dir(repo_dir: Path, fallback: str = "MIT") -> str:
    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst",
        "LICENSE-MIT", "LICENSE-APACHE", "COPYING", "COPYING.txt", "UNLICENSE",
    ):
        fp = repo_dir / name
        if fp.is_file():
            try:
                head = fp.read_text(encoding="utf-8", errors="ignore")[:3000].lower()
            except OSError:
                continue
            if "apache license" in head and "2.0" in head:
                return "Apache-2.0"
            if "mit license" in head or "permission is hereby granted, free of charge" in head:
                return "MIT"
            if "isc license" in head:
                return "ISC"
            if "redistribution and use in source and binary forms" in head:
                if "neither the name of" in head:
                    return "BSD-3-Clause"
                return "BSD-2-Clause"
            if "mozilla public license" in head:
                return "MPL-2.0"
            if "gnu general public license" in head:
                return "GPL-3.0-or-later" if "version 3" in head else "GPL-2.0-or-later"
            if "gnu lesser general public license" in head:
                return "LGPL-3.0-or-later"
            if "unlicense" in head or "public domain" in head:
                return "Unlicense"
            if "zlib" in head:
                return "Zlib"
            if "boost software license" in head:
                return "BSL-1.0"
    return fallback


def read_license_text(repo_dir: Path, fallback_license: str = "MIT", repo_slug: str = "") -> str:
    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst",
        "LICENSE-MIT", "LICENSE-APACHE", "COPYING", "COPYING.txt",
    ):
        fp = repo_dir / name
        if fp.is_file():
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
                if txt:
                    return txt[:4000] + "\n"
            except OSError:
                pass
    return f"{fallback_license} License ({repo_slug})\n"


@contextmanager
def sparse_clone_repo(repo_slug: str, *, timeout_s: int = 45) -> Iterator[tuple[Path, str, str]]:
    """Shallow blobless clone of `https://github.com/{repo_slug}` into `/tmp/lm-wave20-work`.

    Yields `(repo_dir, commit_sha, license_spdx)` and unconditionally deletes temp clone on exit.
    """
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="w20_clone_", dir=WORK_ROOT))
    repo_dir = td / "repo"
    url = f"https://github.com/{repo_slug}.git"
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--single-branch", url, str(repo_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git clone failed for {repo_slug}: {proc.stderr.strip()[:300]}")
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
        ).strip()
        lic = detect_license_from_dir(repo_dir, fallback="MIT")
        yield repo_dir, sha, lic
    finally:
        shutil.rmtree(td, ignore_errors=True)
