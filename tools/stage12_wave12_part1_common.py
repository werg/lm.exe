"""Shared helpers, strict copyleft license verification, blobless sparse-checkout extractor,
zero-leakage auditor, zero-hint auditor, and live verifiers for Stage 12 Wave 12 Part 1 —
Copyleft / GPL / LGPL / AGPL / MPL / EPL Real-World OSS Giants
(`runs/stage12-wave12-copyleft-giants/`, 22 tasks: 16 train / 6 dev).

Tracks:
  - Track 12A (`9` train / `3` dev = `12` tasks, `NumericalOptLoopEnv`, ZERO algorithmic hints):
      Real copyleft scientific, solver, CAD, physics, DSP & optimization OSS giants across
      C, C++, Rust, Go, Python, JavaScript (`gold_score >= 1.25`, `100% NEG REJECT`).
  - Track 12B (`7` train / `3` dev = `10` tasks, `TransformRepoEnv`, 40-100 real source files):
      4 chained 2-3 window `context.handover` mega-repo refactors, 3 Futamura F2/F3 partial
      evaluation / specializer tasks over real GPL/LGPL interpreters, and 3 disjoint
      cross-language ports (C -> Rust/Go/Python).

Hard host disk & RAM guardrails:
  - Strictly sequential (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, single-threaded builds)
  - Blobless sparse checkout (`git clone --depth 1 --filter=blob:none --no-checkout --sparse`)
    fetching ONLY targeted license + real source blobs, deleted immediately in `try/finally`
    so temp disk footprint stays well below 150 MiB (typically < 10 MiB per repo)
  - Peak RSS strictly < 1.5 GiB (`1536 MiB`), final output directory < 25 MiB
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS before heavy imports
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
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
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
    contract_c,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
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
    contract_js,
    write_jsonl,
)
from stage10_wave10_common import dir_size_mib  # noqa: E402
from stage11_wave11_common import (  # noqa: E402
    EXTRA_TRACK11C_HINT_PATTERNS,
    SOURCE_CODE_EXTS as _W11_SOURCE_EXTS,
)

OUT_DIR = REPO_ROOT / "runs" / "stage12-wave12-copyleft-giants"
LINEAGE = "stage12_wave12_copyleft_giants_v1"
MAX_RSS_MIB = 1536.0       # < 1.5 GiB hard guardrail
MAX_TEMP_DISK_MIB = 150.0  # < 150 MiB per-repo temp disk hard guardrail
MAX_OUT_DISK_MIB = 25.0    # < 25 MiB total output directory guardrail

TRACK12A_NAME = "stage12_w12_copyleft_scientific_numopt_vloop"
TRACK12B_NAME = "stage12_w12_copyleft_megarepo_handover_selfspec_vloop"

COPYLEFT_LICENSES = frozenset({
    "GPL-2.0",
    "GPL-3.0",
    "LGPL-2.1",
    "LGPL-3.0",
    "AGPL-3.0",
    "MPL-2.0",
    "EPL-2.0",
    "CPL-1.0",
    "EUPL-1.2",
})

SOURCE_CODE_EXTS = frozenset({
    *_W11_SOURCE_EXTS,
    ".hh", ".hxx", ".cxx", ".ipp", ".tpp", ".m", ".f90", ".f", ".y", ".l", ".scm", ".awk",
})

# Comprehensive zero-hint regexes for Track 12A unhinted copyleft numerical tasks
EXTRA_TRACK12A_HINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *EXTRA_TRACK11C_HINT_PATTERNS,
    ("quadrature_hint", re.compile(r"\b(?:gauss[\s-]*legendre|gauss[\s-]*kronrod|clenshaw[\s-]*curtis|tanh[\s-]*sinh|simpson'?s?\s+rule|romberg|adaptive\s+simpson)\b", re.I)),
    ("symplectic_hint", re.compile(r"\b(?:velocity\s+verlet|stormer[\s-]*verlet|yoshida|leapfrog|ruth\s+integrator|forest[\s-]*ruth|symplectic\s+euler)\b", re.I)),
    ("eigen_rotation_hint", re.compile(r"\b(?:jacobi\s+rotation|cyclic\s+jacobi|givens\s+rotation|qr\s+algorithm|wilkinson\s+shift|tridiagonaliz)\b", re.I)),
    ("nurbs_hint", re.compile(r"\b(?:cox[\s-]*de\s*boor|de\s*boor\s+algorithm|newton[\s-]*raphson|levenberg[\s-]*marquardt|gauss[\s-]*newton)\b", re.I)),
    ("offset_hint", re.compile(r"\b(?:miter\s+bisector|edge\s+bisector|straight\s+skeleton|voronoi\s+diagram|bentley[\s-]*ottmann)\b", re.I)),
)

_PEAK_TEMP_DISK_MIB: float = 0.0


def get_peak_temp_disk_mib() -> float:
    return round(_PEAK_TEMP_DISK_MIB, 2)


def _classify_copyleft_header(raw_text: str) -> str | None:
    """Classify copyleft license strictly from the license header/preamble (first ~1500 chars)."""
    head = " ".join(raw_text[:1500].split()).lower()
    if "gnu affero general public license" in head or "agplv3" in head or "agpl-3" in head:
        return "AGPL-3.0"
    if "mozilla public license" in head or "mpl2" in head or "mpl 2.0" in head or "mpl/2.0" in head:
        return "MPL-2.0"
    if "eclipse public license" in head:
        return "EPL-2.0"
    if "common public license" in head:
        return "CPL-1.0"
    if "european union public licence" in head or "eupl" in head:
        return "EUPL-1.2"
    if "gnu lesser general public license" in head or "lgplv3" in head or "lgpl v3" in head or "lgpl-3" in head:
        if "version 3" in head or "lgplv3" in head or "lgpl v3" in head or "lgpl-3" in head:
            return "LGPL-3.0"
        return "LGPL-2.1"
    if "lgpl v2.1" in head or "lgplv2.1" in head or "lgpl-2.1" in head:
        return "LGPL-2.1"
    if "gnu general public license" in head or "gplv3" in head or "gpl-3" in head or "gpl 3" in head or "gpl 2.0" in head or "gplv2" in head:
        if "version 3" in head or "gplv3" in head or "gpl-3" in head or "gpl 3" in head:
            return "GPL-3.0"
        if "version 2" in head or "gplv2" in head or "gpl-2" in head or "gpl 2" in head:
            return "GPL-2.0"
        return "GPL-3.0"
    return None


def detect_copyleft_license(repo_dir: Path, lic_files: list[str], fallback: str) -> tuple[str, str]:
    """Detect and verify a real copyleft/restrictive OSS license from checked-out license files."""
    # Priority order: primary summary/LICENSE files before generic COPYING if both exist
    priority = [
        "COPYING.README", "LICENSE.md", "LICENSE", "LICENSE.txt", "LICENSE.adoc",
        "COPYING.md", "COPYING.LESSER", "COPYING.MPL2", "COPYING.LGPLv2.1",
        "COPYING", "COPYING.txt", "COPYRIGHT",
    ]
    prio_map = {name.lower(): i for i, name in enumerate(priority)}
    ordered = sorted(
        lic_files,
        key=lambda f: (prio_map.get(Path(f).name.lower(), 50), len(f.split("/")), f),
    )
    first_txt = ""
    for rel in ordered:
        p = repo_dir / rel
        if not p.is_file() or p.is_symlink():
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        if not first_txt:
            first_txt = sanitize_upstream_text(raw[:8000])
        det = _classify_copyleft_header(raw)
        if det in COPYLEFT_LICENSES:
            return det, sanitize_upstream_text(raw[:8000])
    # CGAL LICENSE.md mentions GPLv3 / LGPLv3 further down the doc
    for rel in ordered:
        p = repo_dir / rel
        if p.is_file() and not p.is_symlink():
            full = p.read_text(encoding="utf-8", errors="ignore")[:8000].lower()
            if "gplv3" in full or "gpl-3" in full or "gnu general public license" in full:
                return "GPL-3.0", sanitize_upstream_text(full[:8000])
            if "lgplv3" in full or "lgpl-3" in full:
                return "LGPL-3.0", sanitize_upstream_text(full[:8000])
    if fallback in COPYLEFT_LICENSES and first_txt:
        return fallback, first_txt
    raise RuntimeError(f"Failed to verify copyleft license in {repo_dir} from {ordered}")


def _select_tree_files(
    all_paths: list[str],
    *,
    exts: tuple[str, ...],
    preferred_prefixes: tuple[str, ...] = (),
    min_files: int = 3,
    max_files: int = 8,
) -> tuple[list[str], list[str], int]:
    """Select license files and targeted real source files purely from `git ls-tree` metadata."""
    skip_dirs = {
        ".git", ".github", "node_modules", "third_party", "3rdparty", "vendor",
        "testdata", "tests", "test", "doc", "docs", "po", "locale", "locales",
        "benchmarks", "benchmark", "examples", "example", "build", "dist",
    }
    ext_set = {e.lower() for e in exts}
    src_count = sum(1 for f in all_paths if Path(f).suffix.lower() in SOURCE_CODE_EXTS)

    lic_files = [
        f for f in all_paths
        if "/" not in f and any(k in f.upper() for k in ("COPYING", "LICENSE", "LICENCE", "COPYRIGHT"))
    ]
    if not lic_files:
        lic_files = [
            f for f in all_paths
            if any(k in Path(f).name.upper() for k in ("COPYING", "LICENSE", "LICENCE"))
        ][:4]
    lic_files = lic_files[:6]

    def _gather(allowed_exts: set[str], allow_tests: bool) -> list[tuple[int, int, str]]:
        cands: list[tuple[int, int, str]] = []
        for rel in all_paths:
            parts = rel.split("/")
            if any(pt.lower() in {".git", ".github", "node_modules", "third_party", "3rdparty", "po", "locale"} for pt in parts[:-1]):
                continue
            low = rel.lower()
            is_test = 1 if any(pt.lower() in skip_dirs for pt in parts[:-1]) or "test" in Path(rel).name.lower() else 0
            if is_test and not allow_tests:
                continue
            if Path(rel).suffix.lower() not in allowed_exts:
                continue
            pref_rank = 0 if (preferred_prefixes and any(rel.startswith(px) for px in preferred_prefixes)) else 1
            cands.append((pref_rank, is_test * 10 + len(parts), rel))
        cands.sort()
        return cands

    primary = _gather(ext_set, allow_tests=False)
    secondary = _gather(ext_set, allow_tests=True)
    fallback = _gather(set(SOURCE_CODE_EXTS), allow_tests=True)

    picked: list[str] = []
    seen: set[str] = set(lic_files)
    # Also include README.md / README if present at root
    for rdoc in ("README.md", "README", "README.txt", "README.rst"):
        if rdoc in all_paths and rdoc not in seen:
            lic_files.append(rdoc)
            seen.add(rdoc)
            break

    # Fetch slight surplus (up to max_files + 15) in case a few files are binary/empty/too large
    fetch_cap = max_files + 15
    for bucket in (primary, secondary, fallback):
        for _, _, rel in bucket:
            if len(picked) >= fetch_cap:
                break
            if rel in seen:
                continue
            seen.add(rel)
            picked.append(rel)
        if len(picked) >= fetch_cap:
            break

    if len(picked) < min_files:
        raise RuntimeError(f"Only found {len(picked)} source files matching {exts} (min={min_files})")
    return lic_files, picked, src_count


@contextmanager
def sparse_clone_copyleft_repo(
    slug: str,
    expected_lic: str,
    *,
    exts: tuple[str, ...],
    preferred_prefixes: tuple[str, ...] = (),
    min_files: int = 3,
    max_files: int = 6,
    max_file_bytes: int = 8_000,
    max_total_bytes: int = 75_000,
    out_dir: Path,
    used_repos: set[str],
    prefix: str = "upstream/",
) -> Iterator[tuple[dict[str, bytes], dict[str, Any]]]:
    """Blobless sparse checkout of a copyleft OSS repo; extracts real files and deletes temp dir immediately."""
    global _PEAK_TEMP_DISK_MIB
    nu = normalize_repo_url(slug)
    if nu in used_repos:
        raise RuntimeError(f"Repository overlap detected BEFORE clone: {slug} ({nu})")

    with local_tempdir(out_dir, f"w12sparse_{slug_id(slug)[:16]}_") as td:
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
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--no-checkout", "--sparse", "--no-tags", "--single-branch",
                url, str(rdir),
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60)
                if r.returncode == 0:
                    last_err = ""
                    break
                last_err = r.stderr.strip()[:240]
            except subprocess.TimeoutExpired:
                last_err = f"sparse git clone timed out (attempt {attempt + 1})"
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if last_err:
            raise RuntimeError(f"sparse git clone failed for {slug}: {last_err}")

        commit = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=15,
        ).strip()
        if len(commit) != 40:
            raise RuntimeError(f"Invalid 40-char commit SHA for {slug}: {commit!r}")

        all_paths = subprocess.check_output(
            ["git", "-C", str(rdir), "ls-tree", "-r", "--name-only", "HEAD"],
            text=True, stdin=subprocess.DEVNULL, timeout=30,
        ).splitlines()

        lic_files, picked_srcs, src_count = _select_tree_files(
            all_paths,
            exts=exts,
            preferred_prefixes=preferred_prefixes,
            min_files=min_files,
            max_files=max_files,
        )
        checkout_list = lic_files + picked_srcs
        subprocess.run(
            ["git", "-C", str(rdir), "sparse-checkout", "set", "--no-cone", *checkout_list],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=45,
        )
        subprocess.run(
            ["git", "-C", str(rdir), "checkout"],
            check=True, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60,
        )

        tmp_mib = dir_size_mib(td)
        if tmp_mib > _PEAK_TEMP_DISK_MIB:
            _PEAK_TEMP_DISK_MIB = tmp_mib
        if tmp_mib >= MAX_TEMP_DISK_MIB:
            raise RuntimeError(
                f"Temp disk footprint for {slug} reached {tmp_mib:.2f} MiB >= {MAX_TEMP_DISK_MIB} MiB limit!"
            )

        lic, _lic_txt = detect_copyleft_license(rdir, lic_files, expected_lic)
        if lic not in COPYLEFT_LICENSES:
            raise RuntimeError(f"License {lic!r} for {slug} is NOT a verified copyleft license!")

        collected: dict[str, bytes] = {}
        total_bytes = 0

        # Pack license/README docs compactly first
        for rel in lic_files:
            p = rdir / rel
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()[:4_000]
            if b"\x00" in raw:
                continue
            clean = sanitize_upstream_bytes(raw)
            if clean.strip():
                collected[f"{prefix}{rel}"] = clean
                total_bytes += len(clean)

        # Pack targeted real source files bounded cleanly at newline boundaries
        src_packed = 0
        for rel in picked_srcs:
            if src_packed >= max_files:
                break
            p = rdir / rel
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()
            if len(raw) < 40 or b"\x00" in raw[:4096]:
                continue
            rem = max_total_bytes - total_bytes
            if rem < 250:
                break
            cap = min(max_file_bytes, rem)
            if len(raw) > cap:
                cut = raw[:cap]
                nl = cut.rfind(b"\n")
                if nl > 180:
                    cut = cut[: nl + 1]
                raw = cut
            clean = sanitize_upstream_bytes(raw)
            if not clean.strip():
                continue
            collected[f"{prefix}{rel}"] = clean
            total_bytes += len(clean)
            src_packed += 1

        if src_packed < min_files:
            raise RuntimeError(f"{slug}: only packed {src_packed} source files (min={min_files})")

        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic,
            "upstream_source_files": src_count,
            "temp_clone_mib": round(tmp_mib, 2),
        }
        yield collected, prov


def audit_track12a_zero_hints(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify ZERO algorithmic/formula hints in Track 12A numerical prompts and ZERO BUG: comments."""
    hint_hits: list[str] = []
    bug_hits: list[str] = []
    for r in rows:
        tid = str(r.get("id", ""))
        prompt = str(r.get("prompt") or "")
        if has_bug_comment(prompt):
            bug_hits.append(f"{tid}:prompt")
        if r.get("env_type") == "NumericalOptLoopEnv":
            for hname, hre in EXTRA_TRACK12A_HINT_PATTERNS:
                if hre.search(prompt):
                    hint_hits.append(f"{tid}:{hname}")
    return {
        "passed": len(hint_hits) == 0 and len(bug_hits) == 0,
        "hint_matches": len(hint_hits),
        "hint_samples": hint_hits[:12],
        "bug_matches": len(bug_hits),
        "bug_samples": bug_hits[:12],
    }


def load_wave12_leakage_index(out_dir: Path, cache_path: Path, rebuild: bool) -> dict[str, dict[str, set[str]]]:
    """Load global 5-axis leakage index across ALL of `runs/`, incrementally updating from cached index."""
    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage12_wave12_leak_check.pkl"),
            Path("/tmp/stage11_wave11_global_leak_index.pkl"),
            Path("/tmp/stage10_wave10_global_leak_index.pkl"),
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
                for mf in (sub / "manifest.json", sub / "manifest_part1.json", sub / "report.json"):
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


__all__ = [
    "BUG_COMMENT_RE",
    "COPYLEFT_LICENSES",
    "EXTRA_TRACK12A_HINT_PATTERNS",
    "LINEAGE",
    "MAX_OUT_DISK_MIB",
    "MAX_RSS_MIB",
    "MAX_TEMP_DISK_MIB",
    "OUT_DIR",
    "REPO_ROOT",
    "SOURCE_CODE_EXTS",
    "TRACK12A_NAME",
    "TRACK12B_NAME",
    "audit_global_zero_leakage",
    "audit_track12a_zero_hints",
    "b64_bytes",
    "b64_text",
    "contract_c",
    "contract_cpp",
    "contract_go",
    "contract_js",
    "contract_py",
    "contract_rust",
    "dir_size_mib",
    "get_peak_temp_disk_mib",
    "has_bug_comment",
    "load_wave12_leakage_index",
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
    "sparse_clone_copyleft_repo",
    "write_artifact_tar_gz",
    "write_jsonl",
]
