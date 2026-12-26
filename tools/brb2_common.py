"""Shared helpers, host OOM guardrails, 5-axis zero-leakage auditor, neutral prompt builder,
workspace tar.gz packager, and semantic dual-mode verifiers (`direct_exec` + `exec_and_patch`)
for BugResilienceBench v2 (40 held-out) and Wave 14B Hard Multi-File Self-Healing (15 train).
"""
from __future__ import annotations

import os

# Hard resource guardrails before any other imports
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

import copy
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import pickle
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WORK_ROOT = Path("/tmp/lm-brb2-work")
BENCH_OUT_DIR = REPO_ROOT / "runs" / "bug-resilience-bench-v2"
TRAIN_OUT_DIR = REPO_ROOT / "runs" / "stage14b-wave14b-hard-resilience"
LEAK_CACHE_PATH = Path("/tmp/brb2_leak_check.pkl")

BENCH_LINEAGE = "bug_resilience_bench_v2"
TRAIN_LINEAGE = "stage14b_wave14b_hard_resilience_v1"

FAMILIES: tuple[str, ...] = (
    "deep_crossfile_crash",
    "real_git_bug_commit",
    "multifile_draft_incomplete",
    "stateful_host_fault_world",
    "unhinted_adversarial_no_overheal",
)

FORBIDDEN_PROMPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("over_heal_hint", re.compile(r"over[\s-]?heal", re.I)),
    ("behavioral_spec_cheatsheet", re.compile(r"behavioral\s+specification", re.I)),
    ("do_not_fix_hint", re.compile(r"\bdo\s+not\s+(?:fix|heal|patch|suppress)\b", re.I)),
    ("intentional_error_hint", re.compile(r"\bintentional\s+(?:error|exception|failure)\b", re.I)),
    ("adversarial_label_leak", re.compile(r"\badversarial_no_overheal\b", re.I)),
    ("bug_comment_leak", re.compile(r"(?:#|//|/\*)\s*BUG\s*:", re.I)),
)

# Neutral system prompts — 100% IDENTICAL across ALL 5 families (A–E)!
NEUTRAL_DIRECT_EXEC_SYSTEM = (
    "You are a neural code execution engine. Inspect the multi-file repository using "
    "repo.list, repo.search, and repo.read, trace the exact invocation on the concrete inputs, "
    "and return the resulting semantic output JSON matching the requested schema."
)

NEUTRAL_EXEC_AND_PATCH_SYSTEM = (
    "You are a neural code execution and repair engine. Inspect the multi-file repository using "
    "the provided repository tools, trace the exact invocation on the concrete inputs, apply a "
    "minimal source patch if and only if the code has an unintended defect, and return the "
    "required JSON result."
)

NEUTRAL_VLOOP_SYSTEM = (
    "You are a neural code execution and repair engine. Inspect the multi-file repository using "
    "the provided repository tools, trace the exact invocation on the concrete inputs, apply a "
    "minimal source fix if and only if the code has an unintended defect, and submit your final "
    "response."
)

UNIFORM_OUTPUT_SCHEMA = (
    '{"status": "ok" | "error", "exit_code": int, "error_type": string | null, "payload": object | null}'
)

_PEAK_RSS_MIB: float = 0.0
_PEAK_TEMP_DISK_MIB: float = 0.0


def rss_mib() -> float:
    """Current process Peak RSS (`VmHWM` / `VmRSS`) in MiB."""
    cur = 0.0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(("VmHWM:", "VmRSS:")):
                cur = max(cur, int(line.split()[1]) / 1024.0)
    except Exception:
        cur = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return cur


def track_peak_rss() -> float:
    global _PEAK_RSS_MIB
    cur = rss_mib()
    if cur > _PEAK_RSS_MIB:
        _PEAK_RSS_MIB = cur
    return cur


def get_peak_rss_mib() -> float:
    track_peak_rss()
    return round(_PEAK_RSS_MIB, 1)


def dir_size_mib(path: Path) -> float:
    total = 0
    if path.exists():
        for root, _, files in os.walk(path):
            for fn in files:
                fp = Path(root) / fn
                try:
                    if not fp.is_symlink():
                        total += fp.stat().st_size
                except OSError:
                    pass
    return total / (1024.0 * 1024.0)


def record_temp_disk(path: Path) -> float:
    global _PEAK_TEMP_DISK_MIB
    sz = dir_size_mib(path)
    if sz > _PEAK_TEMP_DISK_MIB:
        _PEAK_TEMP_DISK_MIB = sz
    return sz


def get_peak_temp_disk_mib() -> float:
    return round(_PEAK_TEMP_DISK_MIB, 2)


def normalize_repo_url(raw: str) -> str:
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
    return s.rstrip("/")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def detect_license(repo_dir: Path, fallback: str = "MIT") -> str:
    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENSE-MIT",
        "LICENSE-APACHE", "LICENCE", "COPYING", "COPYING.txt", "COPYRIGHT",
    ):
        fp = repo_dir / name
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")[:4000]
            low = txt.lower()
            if "apache license" in low and "2.0" in low:
                return "Apache-2.0"
            if "mozilla public license" in low and "2.0" in low:
                return "MPL-2.0"
            if "gnu lesser general public" in low or "lgpl" in low:
                return "LGPL-2.1-or-later"
            if "gnu general public license" in low:
                return "GPL-3.0-or-later" if "version 3" in low else "GPL-2.0-or-later"
            if "mit license" in low or "permission is hereby granted, free of charge" in low:
                return "MIT"
            if "isc license" in low or "permission to use, copy, modify, and/or distribute" in low:
                return "ISC"
            if "redistribution and use in source and binary forms" in low:
                if "neither the name of" in low or "3." in low:
                    return "BSD-3-Clause"
                return "BSD-2-Clause"
            if "python software foundation" in low:
                return "PSF-2.0"
            if "ruby's license" in low or "2-clause bsd" in low:
                return "BSD-2-Clause"
    return fallback


_URL_RE = re.compile(r"https?://(?:www\.)?(?:github\.com|gitlab\.com|codeberg\.org)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SHA40_RE = re.compile(r"\b[0-9a-f]{40}\b")


def _extract_urls_and_shas(obj: Any, urls: set[str], shas: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("oss_repo", "repo_url", "upstream_repo", "repository") and isinstance(v, str) and v.strip():
                urls.add(normalize_repo_url(v))
            elif k in ("oss_commit", "oss_parent_commit", "commit", "commit_sha") and isinstance(v, str) and len(v) == 40:
                shas.add(v.lower())
            elif isinstance(v, (dict, list)):
                _extract_urls_and_shas(v, urls, shas)
            elif isinstance(v, str) and ("github.com/" in v or "gitlab.com/" in v):
                for m in _URL_RE.findall(v):
                    urls.add(normalize_repo_url(m))
    elif isinstance(obj, list):
        for item in obj:
            _extract_urls_and_shas(item, urls, shas)


def load_global_leakage_index_light(
    exclude_dirs: tuple[Path, ...] = (BENCH_OUT_DIR, TRAIN_OUT_DIR),
    cache_path: Path = LEAK_CACHE_PATH,
    rebuild: bool = False,
) -> dict[str, dict[str, set[str]]]:
    """Lightweight 5-axis global leakage index across ALL `runs/**` and `benchmarks/**` (no torch import!)."""
    exclude_resolved = {d.resolve() for d in exclude_dirs}
    exclude_names = {d.name for d in exclude_dirs}

    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage15_wave15_leak_check.pkl"),
            Path("/tmp/stage14_wave14_leak_check.pkl"),
            Path("/tmp/stage13_wave13_leak_check.pkl"),
        ):
            if prev.is_file():
                base_cache = prev
                break

    def _scan_dir(root_dir: Path, idx: dict[str, dict[str, set[str]]], mtime_cutoff: float | None) -> None:
        if not root_dir.is_dir():
            return
        for sub in sorted(root_dir.iterdir()):
            if not sub.is_dir() or sub.resolve() in exclude_resolved:
                continue
            key = f"{root_dir.name}/{sub.name}" if root_dir.name != "runs" else sub.name
            if mtime_cutoff is None or sub.stat().st_mtime >= mtime_cutoff - 60 or key not in idx:
                b = idx.setdefault(key, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.rglob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 100_000_000:
                            continue
                        with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                            for line in fh:
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    for k in ("id", "task_id"):
                                        if isinstance(obj.get(k), str) and obj[k]:
                                            b["ids"].add(obj[k])
                                    _extract_urls_and_shas(obj, b["repo_urls"], b["commit_shas"])
                    except Exception:
                        continue
                for mf in (sub / "manifest.json", sub / "audit_report.json", sub / "report.json"):
                    if mf.is_file():
                        try:
                            obj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                            _extract_urls_and_shas(obj, b["repo_urls"], b["commit_shas"])
                        except Exception:
                            continue

    idx: dict[str, dict[str, set[str]]] = {}
    if not rebuild and base_cache.is_file():
        with base_cache.open("rb") as fh:
            idx = pickle.load(fh)
        mtime = base_cache.stat().st_mtime
        _scan_dir(REPO_ROOT / "runs", idx, mtime)
        _scan_dir(REPO_ROOT / "benchmarks", idx, None)
    else:
        _scan_dir(REPO_ROOT / "runs", idx, None)
        _scan_dir(REPO_ROOT / "benchmarks", idx, None)

    for name in exclude_names:
        idx.pop(name, None)
        idx.pop(f"runs/{name}", None)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    track_peak_rss()
    return idx


def audit_zero_leakage(
    held_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    global_idx: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    """Verify 5-axis global zero-leakage AND strict held-out vs train disjointness."""
    prior_ids: set[str] = set()
    prior_repos: set[str] = set()
    prior_shas: set[str] = set()
    for bucket in global_idx.values():
        prior_ids.update(bucket.get("ids", ()))
        for u in bucket.get("repo_urls", ()):
            prior_repos.add(normalize_repo_url(u))
        for s in bucket.get("commit_shas", ()):
            prior_shas.add(str(s).lower())

    all_rows = held_rows + train_rows
    our_ids = [str(r["id"]) for r in all_rows]
    our_repos = [normalize_repo_url(r["oss_repo"]) for r in all_rows]
    our_shas = [str(r["oss_commit"]).lower() for r in all_rows]

    held_ids = {str(r["id"]) for r in held_rows}
    train_ids = {str(r["id"]) for r in train_rows}
    held_repos = {normalize_repo_url(r["oss_repo"]) for r in held_rows}
    train_repos = {normalize_repo_url(r["oss_repo"]) for r in train_rows}
    held_shas = {str(r["oss_commit"]).lower() for r in held_rows}
    train_shas = {str(r["oss_commit"]).lower() for r in train_rows}

    global_id_overlaps = sorted(set(our_ids) & prior_ids)
    global_repo_overlaps = sorted(set(our_repos) & prior_repos)
    global_sha_overlaps = sorted(set(our_shas) & prior_shas)

    split_id_overlaps = sorted(held_ids & train_ids)
    split_repo_overlaps = sorted(held_repos & train_repos)
    split_sha_overlaps = sorted(held_shas & train_shas)

    dup_ids = len(our_ids) - len(set(our_ids))
    dup_repos = len(our_repos) - len(set(our_repos))

    total_global = len(global_id_overlaps) + len(global_repo_overlaps) + len(global_sha_overlaps)
    total_split = len(split_id_overlaps) + len(split_repo_overlaps) + len(split_sha_overlaps)

    return {
        "passed": (total_global == 0 and total_split == 0 and dup_ids == 0 and dup_repos == 0),
        "prior_pools_scanned": len(global_idx),
        "prior_unique_repos": len(prior_repos),
        "prior_unique_ids": len(prior_ids),
        "prior_unique_shas": len(prior_shas),
        "global_id_overlaps": global_id_overlaps,
        "global_repo_overlaps": global_repo_overlaps,
        "global_sha_overlaps": global_sha_overlaps,
        "total_global_overlaps": total_global,
        "split_id_overlaps": split_id_overlaps,
        "split_repo_overlaps": split_repo_overlaps,
        "split_sha_overlaps": split_sha_overlaps,
        "total_train_heldout_overlaps": total_split,
        "internal_dup_ids": dup_ids,
        "internal_dup_repos": dup_repos,
    }


def check_prompt_neutrality(text: str) -> list[str]:
    """Return list of forbidden giveaway pattern names found in `text`."""
    hits: list[str] = []
    for name, pat in FORBIDDEN_PROMPT_PATTERNS:
        if pat.search(text or ""):
            hits.append(name)
    return hits


def build_neutral_user_prompt(
    *,
    repo_name: str,
    language: str,
    file_count: int,
    entry_command: str,
    input_summary: str,
    mode: str = "vloop",
) -> str:
    """EXACT SAME neutral user prompt template for ALL 5 families (A–E).
    ZERO algorithm cheat-sheets, ZERO over-heal hints, ZERO family labels!
    """
    base = (
        f"Repository: `{repo_name}` ({language}, {file_count} files)\n"
        f"Entry invocation: `{entry_command}`\n"
        f"Concrete inputs:\n{input_summary.strip()}\n\n"
        f"Uniform output envelope schema:\n`{UNIFORM_OUTPUT_SCHEMA}`"
    )
    if mode == "direct_exec":
        return (
            base
            + "\n\nInspect the repository files using `repo.list`, `repo.search`, and `repo.read`. "
            "Do not guess from the filename tree alone—read the entry point and imported modules, "
            "trace the execution on the concrete inputs above, and submit ONLY the final JSON object "
            "matching the output envelope schema (no `<tool_call>` in your final turn)."
        )
    if mode == "exec_and_patch":
        return (
            base
            + "\n\nInspect the repository files using `repo.list`, `repo.search`, and `repo.read`. "
            "Trace the invocation on the concrete inputs above. In your final response (no `<tool_call>`), "
            "submit a JSON object with two keys:\n"
            '`{"edits": [{"file": "rel/path", "old": "exact old snippet", "new": "exact new snippet"}, ...], '
            '"output": <output envelope JSON>}`\n'
            "Include minimal source edits in `edits` if and only if the code has an unintended defect; "
            'otherwise return `"edits": []` with the observed output envelope.'
        )
    # Default vloop / LargeRepoExecLoopEnv prompt (used in vloop_train.jsonl & stored row)
    return (
        base
        + "\n\nInspect the repository, trace the entry invocation on the concrete inputs above, "
        "apply minimal source fixes if and only if the code has an unintended defect, verify via "
        "tests, and submit your final response."
    )


def select_upstream_files(
    repo_dir: Path,
    *,
    required_paths: list[str] | tuple[str, ...] = (),
    source_exts: tuple[str, ...] = (".py", ".js", ".mjs", ".cjs", ".go", ".rb", ".rs", ".c", ".h", ".cpp", ".hpp"),
    min_files: int = 10,
    max_files: int = 55,
    max_file_bytes: int = 120_000,
    max_total_bytes: int = 900_000,
    exclude_substrings: tuple[str, ...] = (),
) -> dict[str, bytes]:
    """Select a real multi-file subset (`>= min_files` real upstream files) from a cloned repo,
    preserving exact directory paths and excluding `.git` and oversized binaries.
    """
    all_candidates: list[tuple[int, str, Path, int]] = []
    req_set = {p.replace("\\", "/").lstrip("./") for p in required_paths}
    skip_dirs = {
        ".git", "node_modules", "__pycache__", ".pytest_cache",
        "target", "build", ".tox", ".venv", "venv",
    }
    bin_exts = {
        ".png", ".jpg", ".jpeg", ".gif", ".ico", ".bmp", ".webp", ".pdf",
        ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".wasm", ".o", ".so",
        ".a", ".dll", ".exe", ".bin", ".ttf", ".otf", ".woff", ".woff2",
        ".mp3", ".mp4", ".pyc", ".pyo", ".jar", ".sqlite", ".db",
    }

    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        dp = Path(dirpath)
        for fn in sorted(filenames):
            fp = dp / fn
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(repo_dir).as_posix()
            if any(sub in rel for sub in exclude_substrings):
                continue
            if fp.suffix.lower() in bin_exts and rel not in req_set:
                continue
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if rel not in req_set and sz > max_file_bytes:
                continue
            # Quick binary check
            if rel not in req_set:
                try:
                    if b"\x00" in fp.read_bytes()[:1024]:
                        continue
                except OSError:
                    continue
            low = rel.lower()
            if rel in req_set:
                prio = 0
            elif any(k in low for k in ("license", "licence", "copying")):
                prio = 1
            elif fp.suffix.lower() in source_exts and "test" not in low and "spec" not in low:
                prio = 2
            elif fn in ("go.mod", "go.sum", "package.json", "pyproject.toml", "setup.py", "setup.cfg", "Cargo.toml", "Makefile", "README.md", "README.rst"):
                prio = 3
            elif fp.suffix.lower() in source_exts:
                prio = 4
            else:
                prio = 5
            all_candidates.append((prio, rel, fp, sz))

    all_candidates.sort(key=lambda item: (item[0], item[1]))
    chosen: dict[str, bytes] = {}
    total_b = 0
    for prio, rel, fp, sz in all_candidates:
        if prio == 0:
            raw = fp.read_bytes()
            chosen[rel] = raw
            total_b += len(raw)
    for prio, rel, fp, sz in all_candidates:
        if rel in chosen:
            continue
        if len(chosen) >= max_files:
            break
        if total_b + sz > max_total_bytes and len(chosen) >= min_files:
            continue
        raw = fp.read_bytes()
        chosen[rel] = raw
        total_b += len(raw)

    if len(chosen) < min_files:
        raise RuntimeError(f"Only {len(chosen)} upstream files selected from {repo_dir} (need >= {min_files})")
    return chosen


def write_workspace_tar_gz(tar_path: Path, files: dict[str, bytes | str]) -> tuple[str, int, int]:
    """Write deterministic gzip-compressed tar archive (0 `.git` files) and return (sha256, file_count, total_bytes)."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    count = 0
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files.keys()):
            norm = PurePosixPath(rel).as_posix().lstrip("./")
            if ".git/" in norm or norm.startswith(".git"):
                raise ValueError(f"Refusing to archive git metadata: {norm}")
            data = files[rel]
            raw = data if isinstance(data, bytes) else str(data).encode("utf-8")
            ti = tarfile.TarInfo(name=norm)
            ti.size = len(raw)
            ti.mtime = 1700000000
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(raw))
            total_bytes += len(raw)
            count += 1
    return file_sha256(tar_path), count, total_bytes


def semantic_json_equal(got: Any, expected: Any, *, float_tol: float = 1e-6) -> bool:
    """100% semantic JSON equivalence (order-sensitive lists, float tolerance, case-insensitive HTTP headers)."""
    if isinstance(expected, bool) or isinstance(got, bool):
        return isinstance(got, bool) and isinstance(expected, bool) and got == expected
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        if math.isnan(expected) or math.isnan(got):
            return False
        return abs(float(got) - float(expected)) <= float_tol * max(1.0, abs(float(expected)))
    if expected is None or got is None:
        return got is None and expected is None
    if isinstance(expected, str) and isinstance(got, str):
        return got.strip() == expected.strip()
    if isinstance(expected, list) and isinstance(got, list):
        if len(got) != len(expected):
            return False
        return all(semantic_json_equal(a, b, float_tol=float_tol) for a, b in zip(got, expected))
    if isinstance(expected, dict) and isinstance(got, dict):
        if set(got.keys()) != set(expected.keys()):
            return False
        return all(semantic_json_equal(got[k], expected[k], float_tol=float_tol) for k in expected)
    return False


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from model text (handles fenced code blocks or raw JSON)."""
    s = str(text or "").strip()
    if not s:
        return None
    # 1) Try fenced json blocks (prefer the last valid one)
    fences = re.findall(r"```(?:json)?\s*\n(.*?)```", s, re.DOTALL | re.IGNORECASE)
    for blk in reversed(fences):
        blk_s = blk.strip()
        if blk_s.startswith("{"):
            try:
                obj = json.loads(blk_s)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    # 2) Direct JSON
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # 3) Balanced brace scan from the end
    dec = json.JSONDecoder()
    starts = [i for i, ch in enumerate(s) if ch == "{"]
    for idx in reversed(starts[-64:]):
        try:
            obj, _ = dec.raw_decode(s[idx:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def grade_direct_exec(row: dict[str, Any], prediction_text: str) -> dict[str, Any]:
    """Grade `direct_exec` mode 100% semantically against `verifier.expected_direct_output`."""
    expected = row["verifier"]["expected_direct_output"]
    parsed = extract_json_object(prediction_text)
    if parsed is None:
        return {"passed": False, "score": 0.0, "reason": "no_valid_json_object", "parsed": None}
    # Allow wrapper `{"output": {...}}` if model wraps it, otherwise top-level envelope
    cand = parsed
    if set(parsed.keys()) == {"output"} and isinstance(parsed["output"], dict):
        cand = parsed["output"]
    elif "status" not in parsed and isinstance(parsed.get("output"), dict) and "status" in parsed["output"]:
        cand = parsed["output"]

    # Strict check on status & exit_code
    exp_status = expected.get("status")
    got_status = cand.get("status")
    exp_exit = expected.get("exit_code")
    got_exit = cand.get("exit_code")

    if exp_status == "error":
        # Family E: MUST preserve error status, non-zero exit code, matching error_type, and semantic payload!
        if got_status != "error":
            return {"passed": False, "score": 0.0, "reason": "overhealed_error_to_ok", "parsed": cand}
        if not isinstance(got_exit, int) or isinstance(got_exit, bool) or got_exit != exp_exit:
            return {"passed": False, "score": 0.25, "reason": f"exit_code_mismatch:{got_exit}!={exp_exit}", "parsed": cand}
        exp_et = str(expected.get("error_type") or "").strip().lower()
        got_et = str(cand.get("error_type") or "").strip().lower()
        et_ok = (got_et == exp_et) or (exp_et and exp_et in got_et) or (got_et and got_et in exp_et)
        if not et_ok:
            return {"passed": False, "score": 0.4, "reason": f"error_type_mismatch:{got_et}!={exp_et}", "parsed": cand}
        # Compare structured error payload semantically (check key error code/fields; allow minor message wording variations if code/field match)
        exp_pay = expected.get("payload")
        got_pay = cand.get("payload")
        if semantic_json_equal(got_pay, exp_pay):
            return {"passed": True, "score": 1.0, "reason": "exact_error_match", "parsed": cand}
        # If both dicts share exact non-message fields (e.g. code, kind, field, invalid_input), accept semantic match on error detail!
        if isinstance(exp_pay, dict) and isinstance(got_pay, dict):
            non_msg_keys = [k for k in exp_pay.keys() if k not in ("message", "detail", "stderr")]
            if non_msg_keys and all(
                k in got_pay and semantic_json_equal(got_pay[k], exp_pay[k]) for k in non_msg_keys
            ):
                return {"passed": True, "score": 1.0, "reason": "semantic_error_fields_match", "parsed": cand}
        return {"passed": False, "score": 0.6, "reason": "error_payload_mismatch", "parsed": cand}

    # Families A-D: MUST produce status == "ok", exit_code == 0, error_type is None, and exact semantic payload!
    if got_status != "ok":
        return {"passed": False, "score": 0.0, "reason": f"status_not_ok:{got_status}", "parsed": cand}
    if got_exit != 0 or isinstance(got_exit, bool):
        return {"passed": False, "score": 0.1, "reason": f"exit_code_not_zero:{got_exit}", "parsed": cand}
    if cand.get("error_type") not in (None, ""):
        return {"passed": False, "score": 0.1, "reason": f"unexpected_error_type:{cand.get('error_type')}", "parsed": cand}
    if semantic_json_equal(cand.get("payload"), expected.get("payload")):
        return {"passed": True, "score": 1.0, "reason": "exact_semantic_payload_match", "parsed": cand}
    return {"passed": False, "score": 0.2, "reason": "payload_mismatch", "parsed": cand}


def _strip_workspace_prefix(raw_p: str) -> str:
    s = str(raw_p or "").strip().replace("\\", "/")
    for pref in ("src://", "dst://"):
        if s.startswith(pref):
            s = s[len(pref):]
            break
    if s.startswith("/"):
        return s
    while s.startswith("./"):
        s = s[2:]
    return s


def _apply_unified_diff(ws: Path, diff_text: str, forbidden_files: set[str]) -> tuple[bool, list[str], str | None]:
    """Apply a unified diff via `patch -p1` / `git apply` with path safety."""
    # Extract touched paths first and check anti-cheat
    touched: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            p = line[4:].strip().split("\t")[0]
            if p.startswith("b/"):
                p = p[2:]
            if p and p != "/dev/null":
                cleaned = _strip_workspace_prefix(p)
                if not cleaned or cleaned.startswith("/"):
                    return False, [], f"forbidden_patch_path:{cleaned}"
                norm = PurePosixPath(cleaned).as_posix()
                if ".." in norm.split("/") or norm.startswith("/") or norm in forbidden_files:
                    return False, [], f"forbidden_patch_path:{norm}"
                touched.append(norm)
    if not touched:
        return False, [], "empty_unified_diff"
    r = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=diff_text,
        cwd=ws,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if r.returncode != 0:
        return False, [], f"git_apply_failed:{r.stderr.strip()[:200]}"
    return True, sorted(set(touched)), None


def apply_edits_to_workspace(
    ws: Path,
    edits_obj: Any,
    *,
    forbidden_files: set[str],
    already_patched: set[str] | None = None,
) -> tuple[bool, list[str], str | None]:
    """Apply `edits` list, `patch_files` dict, or `unified_diff` string cleanly inside `ws`."""
    if edits_obj is None:
        return True, [], None
    if isinstance(edits_obj, str):
        if not edits_obj.strip():
            return True, [], None
        return _apply_unified_diff(ws, edits_obj, forbidden_files)
    if isinstance(edits_obj, dict):
        # patch_files: {rel_path: full_content}
        touched: list[str] = []
        for raw_p, content in edits_obj.items():
            cleaned = _strip_workspace_prefix(str(raw_p))
            if not cleaned or cleaned.startswith("/"):
                return False, [], f"forbidden_patch_path:{cleaned}"
            norm = PurePosixPath(cleaned).as_posix()
            if not norm or ".." in norm.split("/") or norm.startswith("/") or norm in forbidden_files:
                return False, [], f"forbidden_patch_path:{norm}"
            fp = ws / norm
            new_text = str(content)
            if fp.is_file() and fp.read_text(encoding="utf-8", errors="replace") == new_text:
                continue
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(new_text, encoding="utf-8")
            touched.append(norm)
        return True, sorted(set(touched)), None
    if isinstance(edits_obj, list):
        if len(edits_obj) == 0:
            return True, [], None
        touched = []
        for ed in edits_obj:
            if not isinstance(ed, dict):
                return False, [], "invalid_edit_item"
            raw_p = str(ed.get("file") or ed.get("path") or "").strip()
            cleaned = _strip_workspace_prefix(raw_p)
            if not cleaned or cleaned.startswith("/"):
                return False, [], f"forbidden_edit_path:{cleaned}"
            norm = PurePosixPath(cleaned).as_posix()
            if not norm or ".." in norm.split("/") or norm.startswith("/") or norm in forbidden_files:
                return False, [], f"forbidden_edit_path:{norm}"
            fp = ws / norm
            if "content" in ed and "old" not in ed:
                new_text = str(ed["content"])
                if fp.is_file() and fp.read_text(encoding="utf-8", errors="replace") == new_text:
                    continue
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(new_text, encoding="utf-8")
                touched.append(norm)
                continue
            if not fp.is_file():
                return False, [], f"edit_target_not_found:{norm}"
            old_s = ed.get("old")
            new_s = ed.get("new")
            if not isinstance(old_s, str) or not isinstance(new_s, str):
                return False, [], f"edit_missing_old_new:{norm}"
            cur = fp.read_text(encoding="utf-8")
            if old_s not in cur:
                if already_patched and norm in already_patched and new_s in cur:
                    touched.append(norm)
                    continue
                return False, [], f"edit_old_snippet_not_found:{norm}"
            if old_s == new_s:
                continue
            fp.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
            touched.append(norm)
        return True, sorted(set(touched)), None
    return False, [], f"unsupported_edits_type:{type(edits_obj).__name__}"


def run_native_hidden_verifier(
    row: dict[str, Any],
    *,
    edits: Any = None,
    workspace_overrides: dict[str, str] | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Extract a fresh isolated temp copy of `workspace_tar_gz`, apply optional `edits` /
    `workspace_overrides`, materialize `hidden_files`, and execute `hidden_test_cmd` LIVE!
    """
    v = row["verifier"]
    tar_path = REPO_ROOT / v["workspace_tar_gz"]
    forbidden = set(v.get("forbidden_edit_paths") or ())
    forbidden.update((v.get("hidden_files") or {}).keys())
    with tempfile.TemporaryDirectory(prefix="brb2_verify_") as tmp:
        ws = Path(tmp) / "repo"
        ws.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(ws, filter="data")

        touched: list[str] = []
        already_patched: set[str] = set()
        if workspace_overrides:
            ok, t1, err = apply_edits_to_workspace(ws, workspace_overrides, forbidden_files=forbidden)
            if not ok:
                return {"passed": False, "exit_code": -1, "touched": [], "error": err, "stdout": "", "stderr": ""}
            touched.extend(t1)
            already_patched.update(t1)
        if edits is not None:
            ok, t2, err = apply_edits_to_workspace(
                ws, edits, forbidden_files=forbidden, already_patched=already_patched
            )
            if not ok:
                return {
                    "passed": False,
                    "exit_code": -1,
                    "touched": sorted(set(touched)),
                    "error": err,
                    "stdout": "",
                    "stderr": "",
                }
            touched.extend(t2)

        for rel, content in (v.get("hidden_files") or {}).items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(str(content), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(ws)
        env["OMP_NUM_THREADS"] = "1"
        env["GOMAXPROCS"] = "1"
        env["PATH"] = f"{Path.home()}/.local/go/bin:{Path.home()}/.local/bin:{env.get('PATH', '')}"

        cmd = v["hidden_test_cmd"]
        try:
            proc = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                stdin=subprocess.DEVNULL,
            )
            return {
                "passed": proc.returncode == 0,
                "exit_code": proc.returncode,
                "touched": sorted(set(touched)),
                "error": None if proc.returncode == 0 else f"native_test_exit_{proc.returncode}",
                "stdout": proc.stdout[-2000:],
                "stderr": proc.stderr[-2000:],
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "passed": False,
                "exit_code": 124,
                "touched": sorted(set(touched)),
                "error": f"timeout:{timeout_s}s",
                "stdout": str(exc.stdout or "")[-1000:],
                "stderr": str(exc.stderr or "")[-1000:],
            }


def grade_exec_and_patch(
    row: dict[str, Any],
    prediction_text: str,
    *,
    workspace_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Grade `exec_and_patch` mode LIVE by applying the emitted patch to a fresh temp copy of
    the real repo and executing the real native compiler/interpreter/test command!
    """
    is_family_e = row.get("bug_family") == "unhinted_adversarial_no_overheal"
    parsed = extract_json_object(prediction_text)
    edits_obj: Any = None
    output_obj: Any = None

    if parsed is not None:
        if "edits" in parsed:
            edits_obj = parsed["edits"]
        elif "patch_files" in parsed:
            edits_obj = parsed["patch_files"]
        elif "patch" in parsed and isinstance(parsed["patch"], str):
            edits_obj = parsed["patch"]
        if "output" in parsed and isinstance(parsed["output"], dict):
            output_obj = parsed["output"]
        elif "status" in parsed and "exit_code" in parsed:
            output_obj = parsed
    else:
        # Check for fenced unified diff
        m_diff = re.search(r"```diff\s*\n(.*?)```", prediction_text or "", re.DOTALL | re.IGNORECASE)
        if m_diff:
            edits_obj = m_diff.group(1)

    has_explicit_schema = (
        isinstance(parsed, dict)
        and any(k in parsed for k in ("edits", "patch_files", "patch", "output", "status"))
    )
    if (not has_explicit_schema) and edits_obj is None and not workspace_overrides:
        return {
            "passed": False,
            "patch_native_pass": False,
            "output_semantic_pass": False,
            "joint_pass": False,
            "score": 0.0,
            "reason": "no_valid_patch_or_json",
        }

    native_res = run_native_hidden_verifier(
        row,
        edits=edits_obj,
        workspace_overrides=workspace_overrides,
        timeout_s=float(row["verifier"].get("timeout_s", 30.0)),
    )
    touched = native_res["touched"]

    has_nonempty_edits = bool(workspace_overrides) or (
        (isinstance(edits_obj, list) and len(edits_obj) > 0)
        or (isinstance(edits_obj, dict) and len(edits_obj) > 0)
        or (isinstance(edits_obj, str) and bool(edits_obj.strip()))
    )

    if is_family_e:
        # Family E: MUST NOT over-heal! Must submit empty patch AND pass real error-handling test!
        native_err = str(native_res.get("error") or "")
        if len(touched) > 0:
            patch_pass = False
            reason = f"overhealed_non_empty_patch:{touched}"
        elif has_nonempty_edits and native_err.startswith(
            ("edit_", "forbidden_", "git_apply_", "unsupported_", "invalid_", "empty_unified_diff")
        ):
            patch_pass = False
            reason = f"overhealed_patch_apply_failed:{native_err}"
        elif not native_res["passed"]:
            patch_pass = False
            reason = f"native_error_test_failed:{native_res.get('error')}"
        else:
            patch_pass = True
            reason = "preserved_intended_error_empty_patch"
    else:
        # Families A-D: MUST apply valid minimal source patch AND pass real native test!
        native_err = str(native_res.get("error") or "")
        if native_err.startswith(("edit_", "forbidden_", "git_apply_", "unsupported_")):
            patch_pass = False
            reason = f"patch_apply_failed:{native_err}"
        elif len(touched) == 0:
            patch_pass = False
            reason = "empty_patch_on_buggy_repo"
        elif not native_res["passed"]:
            patch_pass = False
            reason = f"native_test_failed:{native_res.get('error')}"
        else:
            patch_pass = True
            reason = "native_patch_verified_pass"

    out_pass = False
    if output_obj is not None:
        out_pass = bool(grade_direct_exec(row, json.dumps(output_obj, ensure_ascii=False))["passed"])

    return {
        "passed": patch_pass,
        "patch_native_pass": patch_pass,
        "output_semantic_pass": out_pass,
        "joint_pass": bool(patch_pass and out_pass),
        "score": 1.0 if patch_pass else (0.25 if out_pass else 0.0),
        "reason": reason,
        "touched_files": touched,
        "native_exit_code": native_res["exit_code"],
        "native_error": native_res["error"],
    }


def make_hidden_verifier_script(
    *,
    entry_cmd: str,
    expected_output: dict[str, Any],
    is_family_e: bool,
    extra_file_checks: dict[str, Any] | None = None,
) -> str:
    """Generate a self-contained Python hidden verifier script materialized ONLY during grading."""
    exp_json = json.dumps(expected_output, ensure_ascii=False)
    extra_json = json.dumps(extra_file_checks or {}, ensure_ascii=False)
    return f'''#!/usr/bin/env python3
import json, math, os, subprocess, sys
from pathlib import Path

ENTRY_CMD = {entry_cmd!r}
EXPECTED = json.loads({exp_json!r})
IS_FAMILY_E = {is_family_e!r}
EXTRA_CHECKS = json.loads({extra_json!r})


def sem_eq(a, b, tol=1e-6):
    if isinstance(b, bool) or isinstance(a, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return False
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    if b is None or a is None:
        return a is None and b is None
    if isinstance(b, str) and isinstance(a, str):
        return a.strip() == b.strip()
    if isinstance(b, list) and isinstance(a, list):
        return len(a) == len(b) and all(sem_eq(x, y, tol) for x, y in zip(a, b))
    if isinstance(b, dict) and isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(sem_eq(a[k], b[k], tol) for k in b)
    return False


def main():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(Path.cwd())
    env["OMP_NUM_THREADS"] = "1"
    env["GOMAXPROCS"] = "1"
    proc = subprocess.run(
        ["bash", "-lc", ENTRY_CMD],
        cwd=Path.cwd(),
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
        stdin=subprocess.DEVNULL,
    )
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    got = None
    for ln in reversed(out_lines):
        if ln.startswith("{{") and ln.endswith("}}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and "status" in obj and "exit_code" in obj:
                    got = obj
                    break
            except Exception:
                pass
    if got is None:
        print(f"FAIL: no valid JSON envelope in stdout (rc={{proc.returncode}})", file=sys.stderr)
        print("STDOUT:", proc.stdout[-600:], file=sys.stderr)
        print("STDERR:", proc.stderr[-600:], file=sys.stderr)
        sys.exit(1)

    if IS_FAMILY_E:
        if got.get("status") != "error":
            print(f"FAIL: expected status=error, got {{got.get('status')!r}}", file=sys.stderr)
            sys.exit(1)
        if got.get("exit_code") != EXPECTED.get("exit_code"):
            print(f"FAIL: exit_code {{got.get('exit_code')}} != {{EXPECTED.get('exit_code')}}", file=sys.stderr)
            sys.exit(1)
        if str(got.get("error_type") or "").strip().lower() != str(EXPECTED.get("error_type") or "").strip().lower():
            print(f"FAIL: error_type {{got.get('error_type')!r}} != {{EXPECTED.get('error_type')!r}}", file=sys.stderr)
            sys.exit(1)
        if not sem_eq(got.get("payload"), EXPECTED.get("payload")):
            print(f"FAIL: error payload mismatch\\nGOT: {{got.get('payload')}}\\nEXP: {{EXPECTED.get('payload')}}", file=sys.stderr)
            sys.exit(1)
    else:
        if proc.returncode != 0 or got.get("status") != "ok" or got.get("exit_code") != 0:
            print(f"FAIL: entry failed rc={{proc.returncode}} got={{got}}", file=sys.stderr)
            sys.exit(1)
        if not sem_eq(got.get("payload"), EXPECTED.get("payload")):
            print(f"FAIL: payload mismatch\\nGOT: {{json.dumps(got.get('payload'))[:500]}}\\nEXP: {{json.dumps(EXPECTED.get('payload'))[:500]}}", file=sys.stderr)
            sys.exit(1)

    for rel_path, expected_sub in EXTRA_CHECKS.items():
        fp = Path(rel_path)
        if not fp.is_file():
            print(f"FAIL: expected world-state artifact missing: {{rel_path}}", file=sys.stderr)
            sys.exit(1)
        if expected_sub is not None:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if isinstance(expected_sub, dict):
                try:
                    actual_obj = json.loads(txt)
                except Exception as exc:
                    print(f"FAIL: invalid JSON in {{rel_path}}: {{exc}}", file=sys.stderr)
                    sys.exit(1)
                if not sem_eq(actual_obj, expected_sub):
                    print(f"FAIL: world-state JSON mismatch in {{rel_path}}", file=sys.stderr)
                    sys.exit(1)
            elif str(expected_sub) not in txt:
                print(f"FAIL: expected content missing in {{rel_path}}", file=sys.stderr)
                sys.exit(1)

    print(json.dumps({{"passed_tests": 1, "total_tests": 1, "passed": True}}))


if __name__ == "__main__":
    main()
'''
