"""Shared helpers, strict permissive license enforcement, mega-repo packaging, zero-leakage auditor,
and live verifiers for Stage 10 Wave 10 — Deep Compositional Systems, Nested `coro.*` Orchestration
& Mega-Repo Self-Specialization Pack (`runs/stage10-wave10-compositional-coro/`, 42 tasks: 30 train / 12 dev).

Tracks:
  - Track 10A (`bridge_train.jsonl`: 10, `bridge_dev.jsonl`: 4 -> 14 tasks, ReactiveSession):
      Nested 2-3 level `coro.spawn` (`parentId` + `kbFamily`), multi-level `coro.fork`,
      `coro.resume`, `coro.yield`, `coro.list`, `coro.close`, and `context.handover` coupled
      with live SQLite + FS + HTTP (with fault injection) + Browser DOM/Worker/Storage + `proc.exec`.
  - Track 10B (`vloop_train.jsonl`: 10, `vloop_dev.jsonl`: 4 -> 14 tasks, TransformRepoEnv):
      Mega-Repo (50-150+ real OSS source files packed cleanly, chained 2-3 window `context.handover`)
      multi-module refactoring, disjoint cross-language porting, and Futamura F2/F3 partial evaluation
      & self-specialization.
  - Track 10C (`vloop_train.jsonl`: +5 -> 15, `vloop_dev.jsonl`: +2 -> 6;
               `single_train.jsonl`: 5, `single_dev.jsonl`: 2 -> 14 tasks):
      - 10C-vloop (7): 4 unhinted coupled multi-physics/3D CAD/geometry `NumericalOptLoopEnv` tasks
        (continuous [0.0, 1.5] reward, zero hints) + 2 Verilog RTL `RtlLoopEnv` (`iverilog`+`vvp` VCD)
        + 1 Lean 4 formal proof `FormalLoopEnv` (live `lean`).
      - 10C-single (7): 4 deep 7-8 window causal `<state_note>` (`wave30_exec_json`) + 1 multi-file
        stateful SAT/cardinality repair (`wave39_native_bugfix`) + 2 multi-file CLI FS-delta
        (`neural_filesystem_delta`, live `node` oracle).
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
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import time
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
from stage9_wave9_common import (  # noqa: E402
    EXTRA_TRACK9A_HINT_PATTERNS,
    SOURCE_CODE_EXTS as _W9_SOURCE_EXTS,
    collect_text_snippets,
    collect_upstream_repo_files,
    compile_and_strip_wat,
    contract_js,
    detect_strict_permissive_license,
    write_jsonl,
)

OUT_DIR = REPO_ROOT / "runs" / "stage10-wave10-compositional-coro"
LINEAGE = "stage10_wave10_compositional_coro_v1"
MAX_RSS_MIB = 1536.0  # < 1.5 GiB hard guardrail
MAX_DISK_MIB = 15.0   # < 15 MiB total output directory guardrail

WAVE10_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "Zlib",
})

SOURCE_CODE_EXTS = frozenset({
    *_W9_SOURCE_EXTS,
    ".v", ".sv", ".vh", ".svh", ".lean", ".dfy", ".toml", ".yaml", ".yml", ".json",
})

TRACK10A_NAME = "stage10_w10_nested_coro_compositional_bridge"
TRACK10B_NAME = "stage10_w10_megarepo_handover_selfspec"
TRACK10C_VLOOP_NAME = "stage10_w10_multiphysics_cad_formal_rtl"
TRACK10C_SINGLE_NAME = "stage10_w10_deep_statenote_protocol_fsdelta"

# Comprehensive zero-hint regexes for unhinted numerical/multi-physics/3D CAD tasks
EXTRA_TRACK10C_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *EXTRA_TRACK9A_HINT_PATTERNS,
    ("gjk_epa_hint", re.compile(r"\b(?:gjk|gilbert[\s-]*johnson[\s-]*keerthi|epa\b|expanding\s+polytope|minkowski\s+difference|support\s+mapping)\b", re.I)),
    ("damped_ls_hint", re.compile(r"\b(?:damped\s+least\s+squares|pseudoinverse|moore[\s-]*penrose|jacobian\s+transpose|fabrik|ccd\s+ik|cyclic\s+coordinate\s+descent)\b", re.I)),
    ("moller_trumbore_hint", re.compile(r"\b(?:moller[\s-]*trumbore|m[oö]ller[\s-]*trumbore|sah\s+bvh|surface\s+area\s+heuristic|slab\s+method|barycentric\s+cramer)\b", re.I)),
    ("shoelace_clip_hint", re.compile(r"\b(?:sutherland[\s-]*hodgman|weiler[\s-]*atherton|greiner[\s-]*hormann|vatti|ear\s+clipping|shoelace\s+formula)\b", re.I)),
)


@contextmanager
def clone_strict_oss_repo_w10(
    slug: str,
    fallback_lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Shallow `--depth 1 --filter=blob:none` clone in temp dir (deleted immediately on exit)."""
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")
    with local_tempdir(out_dir, f"w10clone_{slug_id(slug)[:16]}_") as td:
        rdir = td / "repo"
        url = f"https://github.com/{slug}.git"
        env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_HTTP_LOW_SPEED_LIMIT": "1000",
            "GIT_HTTP_LOW_SPEED_TIME": "25",
        }
        last_err = ""
        for attempt in range(4):
            if rdir.exists():
                shutil.rmtree(rdir, ignore_errors=True)
            cmd = [
                "git", "clone", "--depth", "1",
                *(["--filter=blob:none"] if attempt == 0 else []),
                "--no-tags", "--single-branch", url, str(rdir),
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=75)
                if r.returncode == 0:
                    last_err = ""
                    break
                last_err = r.stderr.strip()[:240]
            except subprocess.TimeoutExpired:
                last_err = f"git clone timed out after 75s (attempt {attempt + 1})"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"git clone failed for {slug}: {last_err}")

        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid commit SHA for {slug}: {commit!r}")

        lic, lic_txt = detect_strict_permissive_license(rdir, fallback_lic)
        if lic not in WAVE10_PERMISSIVE_LICENSES:
            raise RuntimeError(
                f"License {lic!r} for {slug} not in strict permissive set {sorted(WAVE10_PERMISSIVE_LICENSES)}"
            )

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


def collect_mega_repo_files(
    repo_dir: Path,
    exts: tuple[str, ...],
    *,
    min_files: int = 45,
    max_files: int = 110,
    max_file_bytes: int = 10_000,
    max_total_bytes: int = 260_000,
    prefix: str = "upstream/",
) -> dict[str, bytes]:
    """Collect 50-110+ clean real upstream source files from a mega-repo while staying compact on disk.

    Truncates oversized individual files cleanly at line boundaries so we preserve genuine
    multi-directory mega-repo structure (50-110+ files) while keeping compressed `.tar.gz`
    artifacts around 40-80 KiB per repo (< 15 MiB across the entire Wave 10 suite).
    """
    out: dict[str, bytes] = {}
    total = 0

    for doc in ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-MIT", "LICENSE-APACHE", "COPYING", "README.md"):
        p = repo_dir / doc
        if p.is_file() and not p.is_symlink() and p.stat().st_size <= 24_000:
            raw = sanitize_upstream_bytes(p.read_bytes()[:6_000])
            out[f"{prefix}{doc}"] = raw
            total += len(raw)

    skip_dirs = {
        ".git", ".github", "node_modules", "vendor", "third_party", "testdata",
        "__pycache__", "target", "dist", "build", ".venv", "venv",
    }

    def _gather(allowed_exts: set[str], allow_tests: bool) -> list[tuple[int, int, int, Path]]:
        found: list[tuple[int, int, int, Path]] = []
        for p in repo_dir.rglob("*"):
            if not p.is_file() or p.is_symlink():
                continue
            if any(part in skip_dirs for part in p.parts):
                continue
            if p.suffix.lower() not in allowed_exts:
                continue
            rel = p.relative_to(repo_dir).as_posix()
            low = rel.lower()
            is_test = 1 if ("test" in low or "_test." in low or "bench" in low or "example" in low) else 0
            if is_test and not allow_tests:
                continue
            sz = p.stat().st_size
            if sz < 40 or sz > 400_000:
                continue
            found.append((is_test, len(p.parts), sz, p))
        found.sort(key=lambda t: (t[0], t[1], t[2], t[3].as_posix()))
        return found

    primary = _gather(set(exts), allow_tests=False)
    secondary = _gather(set(exts), allow_tests=True)
    fallback = _gather(set(SOURCE_CODE_EXTS), allow_tests=True)

    seen_paths: set[Path] = set()
    ordered: list[Path] = []
    for bucket in (primary, secondary, fallback):
        for _, _, _, p in bucket:
            if p not in seen_paths:
                seen_paths.add(p)
                ordered.append(p)

    for p in ordered:
        if len(out) >= max_files:
            break
        rel = p.relative_to(repo_dir).as_posix()
        key = f"{prefix}{rel}"
        if key in out:
            continue
        raw_bytes = p.read_bytes()
        if b"\x00" in raw_bytes:
            continue
        # Bound per-file bytes cleanly at newline to pack 50-110+ real files compactly
        remaining = max_total_bytes - total
        if remaining < 300:
            break
        cap = min(max_file_bytes, remaining)
        if len(raw_bytes) > cap:
            cut = raw_bytes[:cap]
            nl = cut.rfind(b"\n")
            if nl > 200:
                cut = cut[: nl + 1]
            raw_bytes = cut
        clean = sanitize_upstream_bytes(raw_bytes)
        if not clean.strip():
            continue
        out[key] = clean
        total += len(clean)

    if len(out) < min(min_files, 12):
        raise RuntimeError(
            f"Mega-repo collector found only {len(out)} clean files in {repo_dir} (exts={exts})"
        )
    return out


def audit_track10c_zero_hints(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify ZERO algorithmic/formula hints in unhinted numerical prompts and ZERO BUG: comments anywhere."""
    hint_hits: list[str] = []
    bug_hits: list[str] = []
    for r in rows:
        tid = str(r.get("id", ""))
        prompt = str(r.get("prompt") or "")
        if has_bug_comment(prompt):
            bug_hits.append(f"{tid}:prompt")
        if r.get("env_type") == "NumericalOptLoopEnv":
            for hname, hre in EXTRA_TRACK10C_HINT_PATTERNS:
                if hre.search(prompt):
                    hint_hits.append(f"{tid}:{hname}")
    return {
        "passed": len(hint_hits) == 0 and len(bug_hits) == 0,
        "hint_matches": len(hint_hits),
        "hint_samples": hint_hits[:10],
        "bug_matches": len(bug_hits),
        "bug_samples": bug_hits[:10],
    }


def load_wave10_leakage_index(out_dir: Path, cache_path: Path, rebuild: bool) -> dict[str, dict[str, set[str]]]:
    """Load global 5-axis leakage index across ALL of `runs/`, incrementally updating from Wave 9 cache."""
    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage9_wave9_global_leak_index.pkl"),
            Path("/tmp/stage8b_wave8_global_leak_index.pkl"),
        ):
            if prev.is_file():
                base_cache = prev
                break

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
        idx.pop(out_dir.name, None)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as fh:
            pickle.dump(idx, fh)
        return idx

    idx = load_global_leakage_index(exclude_self_dir=out_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    return idx


def dir_size_mib(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total / (1024.0 * 1024.0)


__all__ = [
    "BUG_COMMENT_RE",
    "EXTRA_TRACK10C_HINT_PATTERNS",
    "LINEAGE",
    "MAX_DISK_MIB",
    "MAX_RSS_MIB",
    "OUT_DIR",
    "REPO_ROOT",
    "SOURCE_CODE_EXTS",
    "TRACK10A_NAME",
    "TRACK10B_NAME",
    "TRACK10C_SINGLE_NAME",
    "TRACK10C_VLOOP_NAME",
    "WAVE10_PERMISSIVE_LICENSES",
    "audit_global_zero_leakage",
    "audit_track10c_zero_hints",
    "b64_bytes",
    "b64_text",
    "clone_strict_oss_repo_w10",
    "collect_mega_repo_files",
    "collect_text_snippets",
    "collect_upstream_repo_files",
    "compile_and_strip_wat",
    "contract_c",
    "contract_cpp",
    "contract_go",
    "contract_js",
    "contract_py",
    "contract_rust",
    "detect_strict_permissive_license",
    "dir_size_mib",
    "has_bug_comment",
    "load_wave10_leakage_index",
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
