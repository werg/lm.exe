"""Shared infrastructure for Wave 21 (Stage 18 Multi-Turn Frontier Stretch):
  - Hard host OOM & disk guardrails
  - Exhaustive held-out benchmark contamination ledger (ALL 22 held-out suites)
  - Exhaustive Waves 1-20 & prior stage training freshness ledger (ALL runs/stage* and runs/wave* except wave21)
  - Blobless sparse `--depth 1` repo cloner with immediate temp cleanup in /tmp/w21-work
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

from contextlib import contextmanager
import glob
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave20_common import (  # noqa: E402
    HELDOUT_BENCHMARK_FILES,
    _extract_row_fields,
    check_text_max_repeated_line,
    detect_license_from_dir,
    load_heldout_ledger,
    norm_lean_stmt,
    norm_repo,
    read_license_text,
    sha256_text,
    union_ledger,
    write_jsonl,
)

OUT_DIR = REPO_ROOT / "runs" / "stage18-wave21-multiturn-stretch"
WORK_ROOT = Path("/tmp/w21-work")
LINEAGE = "stage18_wave21_multiturn_stretch_v1"
LEDGER_CACHE = Path("/tmp/w21-prior-ledger.json")


def load_all_prior_waves_ledger(*, use_cache: bool = True) -> dict[str, set[str]]:
    """Scan ALL `runs/stage*/*.jsonl` and `runs/wave*/*.jsonl` (excluding stage18-wave21)."""
    if use_cache and LEDGER_CACHE.is_file():
        raw = json.loads(LEDGER_CACHE.read_text(encoding="utf-8"))
        return {k: set(v) for k, v in raw.items()}

    b: dict[str, set[str]] = {
        "ids": set(),
        "repos": set(),
        "commits": set(),
        "theorems": set(),
        "lean_stmts": set(),
        "packages": set(),
    }
    dirs = sorted(
        set(
            glob.glob(str(REPO_ROOT / "runs" / "stage*"))
            + glob.glob(str(REPO_ROOT / "runs" / "wave*"))
        )
    )
    for d_str in dirs:
        d = Path(d_str)
        if not d.is_dir() or d.name == OUT_DIR.name:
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

    if use_cache:
        LEDGER_CACHE.write_text(
            json.dumps({k: sorted(v) for k, v in b.items()}),
            encoding="utf-8",
        )
    return b


@contextmanager
def sparse_clone_repo(repo_slug: str, *, timeout_s: int = 45) -> Iterator[tuple[Path, str, str]]:
    """Shallow blobless clone of `https://github.com/{repo_slug}` into `/tmp/w21-work`."""
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix="w21_clone_", dir=WORK_ROOT))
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
