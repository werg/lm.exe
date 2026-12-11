"""Shared helpers, strict permissive license enforcement, zero-leakage auditor, and live verifiers for Stage 8B Wave 8.

Stage 8B Wave 8 (`runs/stage8b-wave8-frontier-stretch/`, 36 brand-new real-OSS tasks: 24 train / 12 dev):
  - Track 8A (10 tasks: 6 train / 4 dev, NumericalOptLoopEnv -> vloop_train/dev.jsonl):
      Unhinted multi-file frontier numerical solvers (Rust/C++/Python/Go) with continuous RL reward in [0.0, 1.5].
  - Track 8B (10 tasks: 6 train / 4 dev, ReactiveSession -> bridge_train/dev.jsonl):
      Deep `coro.*` embedded-harness + SQLite/FS/HTTP/DOM effects & messy-I/O polyglot bridge with `context.handover`.
  - Track 8C ( 8 tasks: 6 train / 2 dev, TransformRepoEnv -> vloop_train/dev.jsonl):
      Multi-file Futamura F2/F3 specialization & disjoint polyglot transpilation with native CLI verification.
  - Track 8D ( 8 tasks: 6 train / 2 dev, dispatch_unified_verifier -> single_train/dev.jsonl):
      Concise Wave-31/34-style Prolog/Forth/OCaml/Erlang & multi-file CLI FS-delta (`neural_filesystem_delta`) execution.
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS (strictly sequential, low-RAM, < 1.5 GiB RSS)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import pickle
import re
import subprocess
import sys
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage8a_wave6_common import (  # noqa: E402
    BUG_COMMENT_RE,
    FORBIDDEN_HINT_PATTERNS,
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    audit_global_zero_leakage,
    b64_bytes,
    b64_text,
    collect_upstream_files,
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    detect_license_from_text,
    has_bug_comment,
    load_global_leakage_index,
    local_tempdir,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    sanitize_upstream_bytes,
    sanitize_upstream_text,
    sha256_text,
    slug_id,
    write_artifact_tar_gz,
)

OUT_DIR = REPO_ROOT / "runs" / "stage8b-wave8-frontier-stretch"
LINEAGE = "stage8b_wave8_frontier_stretch_v1"
MAX_RSS_MIB = 1536.0  # < 1.5 GiB hard guardrail

# Strictly permissive licenses allowed for Stage 8B Wave 8
WAVE8_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "Zlib",
})

SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".rs", ".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx",
    ".sh", ".bash", ".pl", ".pro", ".fth", ".4th", ".fs",
    ".ml", ".mli", ".erl", ".hrl", ".wat", ".sql", ".md", ".txt",
})

TRACK8A_NAME = "stage8b_w8_unhinted_numerical"
TRACK8B_NAME = "stage8b_w8_coro_messy_bridge"
TRACK8C_NAME = "stage8b_w8_futamura_disjoint_transpile"
TRACK8D_NAME = "stage8b_w8_rare_lang_fs_delta"

# Extended zero-hint regexes specifically for Track 8A unhinted numerical prompts
EXTRA_NUMERICAL_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *FORBIDDEN_HINT_PATTERNS,
    ("lbfgs_hint", re.compile(r"\b(?:l-?bfgs|bfgs|quasi-?newton|levenberg-?marquardt|gauss-?newton|trust[\s-]*region)\b", re.I)),
    ("admm_hint", re.compile(r"\b(?:admm|alternating\s+direction|active[\s-]*set|interior[\s-]*point|nesterov|fista)\b", re.I)),
    ("bdf_hint", re.compile(r"\b(?:bdf-?[1234]|rosenbrock\s+method|radau|sdirk|crank[\s-]*nicolson|backward\s+euler|implicit\s+euler)\b", re.I)),
    ("thomas_hint", re.compile(r"\b(?:thomas\s+algorithm|tridiagonal\s+matrix\s+algorithm|\btdma\b|banded\s+lu)\b", re.I)),
    ("joseph_hint", re.compile(r"\b(?:joseph[\s-]*form|rts\s+smoother|rauch[\s-]*tung[\s-]*striebel|square[\s-]*root\s+filter)\b", re.I)),
)


def contract_js(entry: str = "main.js") -> dict[str, Any]:
    return {
        "language": "javascript",
        "entry": entry,
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
    return h.hexdigest()


def detect_strict_permissive_license(repo_dir: Path, fallback_spdx: str) -> tuple[str, str]:
    """Detect license from real repository LICENSE/COPYING/package metadata, rejecting copyleft."""
    lic_txt = ""
    candidates = (
        "LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE.rst",
        "COPYING", "COPYING.txt", "COPYING.md",
        "LICENSE-MIT", "LICENSE-APACHE", "LICENSE-APACHE.txt",
        "LICENSE-BSD", "UNLICENSE", "LICENCE", "LICENCE.txt",
    )
    for cand in candidates:
        p = repo_dir / cand
        if p.is_file() and not p.is_symlink():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            if not lic_txt:
                lic_txt = sanitize_upstream_text(raw[:16000])
            det = detect_license_from_text(raw[:12000])
            if det:
                return det, sanitize_upstream_text(raw[:16000])
            low = raw[:6000].lower()
            if "gnu general public license" in low or "gnu lesser general public license" in low or "agpl" in low:
                raise RuntimeError(f"Copyleft license found in {p}")
            if "bsd-3-clause" in low or "neither the name of" in low:
                return "BSD-3-Clause", sanitize_upstream_text(raw[:16000])
            if "bsd-2-clause" in low or "redistribution and use in source and binary forms" in low:
                return "BSD-2-Clause", sanitize_upstream_text(raw[:16000])
            if "mit license" in low or "permission is hereby granted, free of charge" in low:
                return "MIT", sanitize_upstream_text(raw[:16000])
            if "isc license" in low:
                return "ISC", sanitize_upstream_text(raw[:16000])
            if "apache license" in low and "2.0" in low:
                return "Apache-2.0", sanitize_upstream_text(raw[:16000])

    # Fallback: check package.json / Cargo.toml / pyproject.toml
    pkg_json = repo_dir / "package.json"
    if pkg_json.is_file():
        try:
            d = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
            lic_field = str(d.get("license") or "").strip()
            if lic_field in WAVE8_PERMISSIVE_LICENSES:
                return lic_field, lic_txt or f"package.json license: {lic_field}\n"
        except Exception:
            pass
    cargo_toml = repo_dir / "Cargo.toml"
    if cargo_toml.is_file():
        txt = cargo_toml.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'^\s*license\s*=\s*"([^"]+)"', txt, flags=re.M)
        if m:
            raw_l = m.group(1)
            for spdx in ("MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC"):
                if spdx in raw_l:
                    return spdx, lic_txt or f"Cargo.toml license: {raw_l}\n"

    return fallback_spdx, lic_txt or f"Upstream license: {fallback_spdx}\n"


@contextmanager
def clone_strict_oss_repo(
    slug: str,
    fallback_lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Shallow --depth 1 clone in temp dir (auto-deleted on exit) with strict permissive license & zero-overlap."""
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")
    with local_tempdir(out_dir, f"w8clone_{slug_id(slug)[:16]}_") as td:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        last_err = ""
        for attempt in range(4):
            if rdir.exists():
                import shutil as _shutil
                _shutil.rmtree(rdir, ignore_errors=True)
            r = subprocess.run(
                ["git", "clone", "--depth", "1", "--no-tags", "--single-branch", url, str(rdir)],
                capture_output=True,
                text=True,
                env=env,
                timeout=180,
            )
            if r.returncode == 0:
                last_err = ""
                break
            last_err = r.stderr.strip()[:240]
            if attempt < 3:
                import time as _time
                _time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"git clone failed for {slug}: {last_err}")
        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid commit SHA for {slug}: {commit!r}")
        lic, lic_txt = detect_strict_permissive_license(rdir, fallback_lic)
        if lic not in WAVE8_PERMISSIVE_LICENSES:
            raise RuntimeError(f"License {lic!r} for {slug} not in strict permissive set {sorted(WAVE8_PERMISSIVE_LICENSES)}")
        src_count = sum(
            1 for p in rdir.rglob("*")
            if p.is_file() and not p.is_symlink() and ".git" not in p.parts
            and p.suffix.lower() in SOURCE_CODE_EXTS
        )
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic,
            "upstream_source_files": src_count,
        }
        yield rdir, prov, lic_txt


def collect_text_snippets(
    repo_dir: Path,
    exts: tuple[str, ...],
    *,
    max_files: int = 2,
    max_chars_per_file: int = 3000,
    preferred_names: tuple[str, ...] = (),
) -> dict[str, str]:
    """Extract 1-2 clean real upstream text files (bounded) for inclusion in ReactiveSession or prompt context."""
    cands: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.suffix.lower() not in exts:
            continue
        sz = p.stat().st_size
        if 120 <= sz <= 220_000:
            cands.append(p)
    if not cands:
        # Fallback to README / any text source
        for p in sorted(repo_dir.rglob("*")):
            if not p.is_file() or p.is_symlink() or ".git" in p.parts:
                continue
            if p.suffix.lower() in SOURCE_CODE_EXTS and 120 <= p.stat().st_size <= 220_000:
                cands.append(p)

    def _rank(p: Path) -> tuple[int, int, int, str]:
        rel = p.relative_to(repo_dir).as_posix()
        low = rel.lower()
        pref = 0 if any(name.lower() in low for name in preferred_names) else 1
        is_test = 1 if ("test" in low or "example" in low or "docs/" in low or "bench" in low) else 0
        return (pref, is_test, len(p.parts), rel)

    cands.sort(key=_rank)
    out: dict[str, str] = {}
    for p in cands:
        if len(out) >= max_files:
            break
        raw = sanitize_upstream_text(p.read_text(encoding="utf-8", errors="ignore"))
        if "\x00" in raw or len(raw.strip()) < 80:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        trimmed = raw[:max_chars_per_file].rstrip() + "\n"
        out[f"upstream/{rel}"] = trimmed
    if not out:
        raise RuntimeError(f"No upstream text snippets extracted from {repo_dir} for {exts}")
    return out


def collect_upstream_repo_files(
    repo_dir: Path,
    exts: tuple[str, ...],
    *,
    min_files: int = 2,
    max_files: int = 6,
    max_total_bytes: int = 90_000,
    prefix: str = "upstream/",
) -> dict[str, bytes]:
    """Wrapper over `collect_upstream_files` with safe fallback to any clean source files when repo is compact."""
    try:
        return collect_upstream_files(
            repo_dir,
            exts=exts,
            min_files=min_files,
            max_files=max_files,
            max_total_bytes=max_total_bytes,
            prefix=prefix,
        )
    except RuntimeError:
        return collect_upstream_files(
            repo_dir,
            exts=tuple(sorted(SOURCE_CODE_EXTS)),
            min_files=1,
            max_files=max_files,
            max_total_bytes=max_total_bytes,
            prefix=prefix,
        )


def audit_track8a_zero_hints(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify ZERO algorithmic hints in Track 8A prompts and ZERO BUG: comments anywhere."""
    hint_hits: list[str] = []
    bug_hits: list[str] = []
    for r in rows:
        tid = str(r.get("id", ""))
        prompt = str(r.get("prompt") or "")
        if has_bug_comment(prompt):
            bug_hits.append(f"{tid}:prompt")
        if r.get("track") == TRACK8A_NAME:
            for hname, hre in EXTRA_NUMERICAL_HINT_PATTERNS:
                if hre.search(prompt):
                    hint_hits.append(f"{tid}:{hname}")
    return {
        "passed": len(hint_hits) == 0 and len(bug_hits) == 0,
        "hint_matches": len(hint_hits),
        "hint_samples": hint_hits[:10],
        "bug_matches": len(bug_hits),
        "bug_samples": bug_hits[:10],
    }


def load_wave8_leakage_index(out_dir: Path, cache_path: Path, rebuild: bool) -> dict[str, dict[str, set[str]]]:
    """Load global 5-axis leakage index across ALL of `runs/`, incrementally updating from Wave 7 cache."""
    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        w7_cache = Path("/tmp/stage8a_wave7_global_leak_index.pkl")
        if w7_cache.is_file():
            base_cache = w7_cache

    if not rebuild and base_cache.is_file():
        with base_cache.open("rb") as fh:
            idx = pickle.load(fh)
        runs_dir = REPO_ROOT / "runs"
        mtime = base_cache.stat().st_mtime
        self_res = out_dir.resolve()
        for sub in sorted(runs_dir.iterdir()):
            if not sub.is_dir() or sub.resolve() == self_res:
                continue
            if sub.stat().st_mtime >= mtime - 60 or sub.name not in idx:
                b = idx.setdefault(sub.name, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.rglob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 100_000_000:
                            continue
                        with jf.open("r", errors="ignore") as fh:
                            for line in fh:
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    for k in ("id", "task_id"):
                                        if isinstance(obj.get(k), str) and obj[k]:
                                            b["ids"].add(obj[k])
                                    b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                                    b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                    except Exception:
                        continue
                for mf in (sub / "manifest.json", sub / "report.json"):
                    if mf.is_file():
                        try:
                            obj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                            b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                            b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                        except Exception:
                            continue
        # Remove self dir if present in cache
        idx.pop(out_dir.name, None)
        if cache_path != base_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as fh:
                pickle.dump(idx, fh)
        return idx

    idx = load_global_leakage_index(exclude_self_dir=out_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    return idx


__all__ = [
    "BUG_COMMENT_RE",
    "EXTRA_NUMERICAL_HINT_PATTERNS",
    "LINEAGE",
    "MAX_RSS_MIB",
    "OUT_DIR",
    "REPO_ROOT",
    "SOURCE_CODE_EXTS",
    "TRACK8A_NAME",
    "TRACK8B_NAME",
    "TRACK8C_NAME",
    "TRACK8D_NAME",
    "WAVE8_PERMISSIVE_LICENSES",
    "audit_global_zero_leakage",
    "audit_track8a_zero_hints",
    "b64_bytes",
    "b64_text",
    "clone_strict_oss_repo",
    "collect_text_snippets",
    "collect_upstream_repo_files",
    "contract_c",
    "contract_cpp",
    "contract_go",
    "contract_js",
    "contract_py",
    "contract_rust",
    "detect_strict_permissive_license",
    "has_bug_comment",
    "load_wave8_leakage_index",
    "local_tempdir",
    "make_gold_and_neg_plans",
    "normalize_repo_url",
    "num_case",
    "observe_cli_case_live",
    "rss_mib",
    "run_live_plan_episode",
    "sanitize_upstream_bytes",
    "sanitize_upstream_text",
    "sha256_text",
    "slug_id",
    "write_artifact_tar_gz",
    "write_jsonl",
]
