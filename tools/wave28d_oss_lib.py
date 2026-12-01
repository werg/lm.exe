#!/usr/bin/env python3
"""Shared OSS repo utilities, code extraction, and safe helpers for Wave 28D."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OSS_REPO_ROOT = Path("/tmp/wave28d_oss_repos")
OUT_ROOT = REPO_ROOT / "runs" / "wave28d-tensor-sparse-symbolic"
TRAIN_OUT_PATH = OUT_ROOT / "train.jsonl"
EVAL_OUT_PATH = OUT_ROOT / "eval.jsonl"
AUDIT_OUT_PATH = OUT_ROOT / "audit.json"

# Strictly disjoint OSS repo partitions across ALL 3 tracks (0 repo overlap globally!).
TRAIN_REPOS: frozenset[str] = frozenset(
    {
        # Track 1: vectorized-tensor-einsum
        "arogozhnikov/einops",
        "kornia/kornia",
        "scikit-image/scikit-image",
        "pytorch/vision",
        "statsmodels/statsmodels",
        # Track 2: sparse-linalg-graph
        "scipy/scipy",
        "networkx/networkx",
        "pyamg/pyamg",
        # Track 3: symbolic-to-numerical-sympy
        "sympy/sympy",
    }
)

EVAL_REPOS: frozenset[str] = frozenset(
    {
        # Track 1: vectorized-tensor-einsum
        "jax-ml/jax",
        "google-deepmind/optax",
        "scikit-learn/scikit-learn",
        # Track 2: sparse-linalg-graph
        "epfl-lts2/pygsp",
        "pyg-team/pytorch_geometric",
        # Track 3: symbolic-to-numerical-sympy
        "mpmath/mpmath",
        "pydy/pydy",
        "einsteinpy/einsteinpy",
        "bjodah/pyodesys",
    }
)

assert TRAIN_REPOS.isdisjoint(EVAL_REPOS), "TRAIN_REPOS and EVAL_REPOS must be strictly disjoint!"

REPO_LICENSES: dict[str, str] = {
    "arogozhnikov/einops": "MIT",
    "kornia/kornia": "Apache-2.0",
    "scikit-image/scikit-image": "BSD-3-Clause",
    "pytorch/vision": "BSD-3-Clause",
    "statsmodels/statsmodels": "BSD-3-Clause",
    "scipy/scipy": "BSD-3-Clause",
    "networkx/networkx": "BSD-3-Clause",
    "pyamg/pyamg": "MIT",
    "sympy/sympy": "BSD-3-Clause",
    "jax-ml/jax": "Apache-2.0",
    "google-deepmind/optax": "Apache-2.0",
    "scikit-learn/scikit-learn": "BSD-3-Clause",
    "epfl-lts2/pygsp": "BSD-3-Clause",
    "pyg-team/pytorch_geometric": "MIT",
    "mpmath/mpmath": "BSD-3-Clause",
    "pydy/pydy": "BSD-3-Clause",
    "einsteinpy/einsteinpy": "MIT",
    "bjodah/pyodesys": "BSD-2-Clause",
}

_COMMIT_CACHE: dict[str, str] = {}
_FILE_CACHE: dict[tuple[str, str], str] = {}


def repo_dir(repo: str) -> Path:
    return OSS_REPO_ROOT / repo.replace("/", "__")


def get_repo_commit(repo: str) -> str:
    if repo in _COMMIT_CACHE:
        return _COMMIT_CACHE[repo]
    d = repo_dir(repo)
    sha = "unknown"
    if d.exists():
        res = subprocess.run(
            ["git", "-C", str(d), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            sha = res.stdout.strip()
    _COMMIT_CACHE[repo] = sha
    return sha


def read_oss_file(repo: str, rel_path: str) -> str:
    key = (repo, rel_path)
    if key in _FILE_CACHE:
        return _FILE_CACHE[key]
    p = repo_dir(repo) / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Missing real OSS file {repo}/{rel_path} at {p}")
    txt = p.read_text(encoding="utf-8", errors="ignore")
    _FILE_CACHE[key] = txt
    return txt


def extract_oss_excerpt(repo: str, rel_path: str, symbol: str | None = None, max_lines: int = 28) -> tuple[str, str]:
    """Return (excerpt_text, full_file_sha256) from a real cloned OSS file."""
    src = read_oss_file(repo, rel_path)
    file_sha = hashlib.sha256(f"{repo}:{rel_path}:{src}".encode("utf-8")).hexdigest()
    if symbol:
        try:
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
                    seg = ast.get_source_segment(src, node)
                    if seg:
                        lines = seg.splitlines()
                        if len(lines) > max_lines:
                            return "\n".join(lines[:max_lines]) + "\n    # ... (truncated OSS reference)", file_sha
                        return seg, file_sha
        except Exception:
            pass
        # Fallback: substring search for symbol
        lines = src.splitlines()
        for idx, ln in enumerate(lines):
            if symbol in ln:
                start = max(0, idx - 2)
                chunk = lines[start : start + max_lines]
                return "\n".join(chunk), file_sha
    # Default: first meaningful non-license lines
    lines = src.splitlines()
    start = 0
    for i, ln in enumerate(lines):
        if ln.strip().startswith(("def ", "class ", "import ", "from ")):
            start = i
            break
    chunk = lines[start : start + max_lines]
    return "\n".join(chunk), file_sha


def extract_python_code(text: Any) -> str:
    """Extract Python code from assistant message content, markdown fence, or raw text."""
    if isinstance(text, list):
        parts = []
        for p in text:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
        raw = "\n".join(parts)
    elif isinstance(text, dict):
        raw = extract_python_code(text.get("content", ""))
    else:
        raw = str(text or "")
    # Prefer fenced ```python ... ``` blocks
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    return raw.strip()


def extract_assistant_text(row: dict[str, Any]) -> str:
    asst_msgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
    if not asst_msgs:
        return ""
    return extract_python_code(asst_msgs[-1].get("content"))


def json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def set_lean_thread_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
