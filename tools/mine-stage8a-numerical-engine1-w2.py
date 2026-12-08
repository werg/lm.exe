#!/usr/bin/env python3
"""Stage 8A Wave 2 Engine-1 Numerical Computing Real-OSS Corpus Miner.

Expands the Engine-1 real-OSS numerical suite from 65 tasks to ~130 tasks by
building +65 brand-new tasks (+50 train / +15 dev) across 65 brand-new unique
permissive pinned-SHA OSS repositories (Rust, C++, C, Go, Python, JS) under
`runs/stage8a-numerical-engine1-w2/`:

  1. Track 1 — Harder Sparse/Matrix Preconditioners & Constrained Opt Warm-Starts
     (`stage8a_w2_preconditioner_warmstart`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  2. Track 2 — Harder 2D PDE / Stiff ODE / Multi-Channel DSP Visual-Residual Debugging
     (`stage8a_w2_visual_residual_debug`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  3. Track 3 — Deep Multi-Stage ULP / Mixed-Precision & Condition-Number Stability Repair
     (`stage8a_w2_ulp_stability_repair`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  4. Track 4 — Multi-Output Analytical Jacobians, Hessians & Reverse-Mode Adjoints
     (`stage8a_w2_adjoint_jacobian_synth`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  5. Track 5 — C++/C/Go/Python F1 Numerical Specializers & Multi-File Numerical `lm.pseudo/free`
     (`stage8a_w2_numerical_specializer_pseudo`, 10 train / 3 dev:
      7 `NumericalOptLoopEnv` F1 specializers + 6 multi-file `FreePseudoSpecEnv` patches)

HARD SYSTEM & RAM GUARDRAILS (30 GiB shared box):
  - Strictly serialized (`--workers 1`), `OMP_NUM_THREADS=1`, `CARGO_BUILD_JOBS=1`,
    `MAKEFLAGS=-j1`, `GOMAXPROCS=1`.
  - Clone ONLY 1 shallow permissive OSS repo (`git clone --depth=1`) at a time into a
    temp dir and IMMEDIATELY `shutil.rmtree(..., ignore_errors=True)` right after
    extracting its clean snapshot. Keep peak RSS < 1.2 GiB.
"""
from __future__ import annotations

import os

# HARD SYSTEM & RAM GUARDRAILS (strictly serialized, low thread/RSS footprint)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
from decimal import Decimal, getcontext
import gc
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterator
import urllib.parse

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.numerical_opt_loop_env import KIND as NUMERICAL_OPT_KIND  # noqa: E402
from tinker_multimodal.transform_cli import (  # noqa: E402
    build_native,
    observe as cli_observe,
)
from tinker_multimodal.transform_script import prepare as script_prepare  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/stage8a-numerical-engine1-w2"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "stage8a_numerical_engine1_w2"

TRACK1_NAME = "stage8a_w2_preconditioner_warmstart"
TRACK2_NAME = "stage8a_w2_visual_residual_debug"
TRACK3_NAME = "stage8a_w2_ulp_stability_repair"
TRACK4_NAME = "stage8a_w2_adjoint_jacobian_synth"
TRACK5_NAME = "stage8a_w2_numerical_specializer_pseudo"

STRICT_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "CC0-1.0",
    "Zlib",
})
BUG_COMMENT_RE = re.compile(r"(?://\s*BUG:|#\s*BUG:|/\*\s*BUG\b)", re.IGNORECASE)
SOURCE_CODE_EXTS = frozenset({
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".rs", ".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".jl", ".f90", ".f",
})


# =============================================================================
# Core Helpers: RSS, Hashing, License, BUG-Comment Guard, Ephemeral Cloning
# =============================================================================

def rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def slug_id(slug: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:28]


def normalize_repo_url(url: str) -> str:
    s = str(url or "").strip().lower()
    s = re.sub(r"^(?:git\+)?https?://", "", s)
    s = re.sub(r"\.git$", "", s).rstrip("/")
    if s and "/" in s and not s.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
        if re.match(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", s):
            s = "github.com/" + s
    return s


def has_bug_comment(data: bytes | str) -> bool:
    if isinstance(data, (bytes, bytearray)):
        if b"\x00" in data[:4096]:
            return False
        txt = data.decode("utf-8", errors="ignore")
    else:
        txt = str(data)
    return bool(BUG_COMMENT_RE.search(txt))


def has_rep_loop(text: str) -> bool:
    return bool(detect_repetition_loop(text).get("is_loop"))


@contextmanager
def local_tempdir(out_dir: Path, prefix: str = "s8aw2_") -> Iterator[Path]:
    base = out_dir / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    td = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    try:
        yield td
    finally:
        shutil.rmtree(td, ignore_errors=True)


def detect_strict_license_from_text(txt: str) -> str | None:
    low = txt.lower()
    if (
        "gnu general public license" in low
        or "gnu lesser general public license" in low
        or "gnu affero general public license" in low
        or "mozilla public license" in low
    ):
        return None
    if (
        "the unlicense" in low
        or "unlicense.org" in low
        or "this is free and unencumbered software released into the public domain" in low
    ):
        return "Unlicense"
    if "creative commons zero" in low or "cc0 1.0" in low:
        return "CC0-1.0"
    if "zlib license" in low or (
        "this software is provided 'as-is'" in low
        and "altered source versions must be plainly marked" in low
    ):
        return "Zlib"
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0"
    if "permission to use, copy, modify, and/or distribute this software" in low:
        return "ISC"
    if "permission is hereby granted, free of charge" in low or "mit license" in low:
        return "MIT"
    if "redistribution and use in source and binary forms" in low:
        if "neither the name of" in low:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    return None


def detect_repo_license(repo_dir: Path) -> tuple[str | None, str]:
    cand: list[Path] = []
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        ln = p.name.lower()
        if any(ln.startswith(x) for x in ("license", "licence", "copying", "unlicense")):
            cand.append(p)
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        ln = p.name.lower()
        if ln in ("package.json", "cargo.toml", "pyproject.toml", "readme.md", "readme.txt", "readme"):
            cand.append(p)
    for p in cand:
        txt = p.read_text(encoding="utf-8", errors="replace")[:14000]
        if p.name.lower() == "package.json":
            try:
                pl = str(json.loads(txt).get("license") or "").strip()
                if pl in STRICT_PERMISSIVE_LICENSES:
                    return pl, f"Upstream SPDX License: {pl}\nPackage: {repo_dir.name}\n"
            except Exception:
                pass
        if p.name.lower() == "cargo.toml":
            m = re.search(r'^\s*license\s*=\s*"([^"]+)"', txt, re.MULTILINE)
            if m:
                raw_l = m.group(1)
                for tok in re.split(r"\s+OR\s+|/", raw_l):
                    if tok.strip() in STRICT_PERMISSIVE_LICENSES:
                        return tok.strip(), f"Upstream SPDX License: {tok.strip()}\nCrate: {repo_dir.name}\n"
        lic = detect_strict_license_from_text(txt)
        if lic:
            clean = txt.strip() + "\n"
            if has_bug_comment(clean):
                clean = f"Upstream SPDX License: {lic}\nRepository: {repo_dir.name}\n"
            return lic, clean
    return None, ""


@contextmanager
def clone_ephemeral_repo(
    slug: str,
    *,
    out_dir: Path,
    oss_lang: str = "unknown",
    timeout: int = 90,
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Clone ONE shallow permissive OSS repo into a temp dir and IMMEDIATELY delete on exit."""
    url = f"https://github.com/{slug}.git"
    with local_tempdir(out_dir, "clone_") as td:
        repo_dir = td / "repo"
        cmd = ["git", "clone", "--depth=1", "--single-branch", "--no-tags", url, str(repo_dir)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"git clone {slug} failed: {proc.stderr.strip()[:220]}")
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, timeout=15
        ).strip()
        lic_spdx, lic_text = detect_repo_license(repo_dir)
        if lic_spdx not in STRICT_PERMISSIVE_LICENSES:
            raise RuntimeError(f"{slug}: non-permissive or undetected license ({lic_spdx})")
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic_spdx,
            "oss_language": oss_lang,
        }
        yield repo_dir, prov, lic_text


def _collect_repo_snapshot(
    repo_dir: Path,
    *,
    max_files: int = 90,
    max_file_bytes: int = 160_000,
    max_total_bytes: int = 1_600_000,
) -> dict[str, bytes]:
    """Collect a clean real-OSS file snapshot with zero BUG comments and zero symlinks."""
    out: dict[str, bytes] = {}
    total = 0
    for p in sorted(repo_dir.rglob("*")):
        if len(out) >= max_files:
            break
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if any(x in p.parts for x in ("node_modules", "__pycache__", ".venv", "dist", "target", "vendor", ".github")):
            continue
        sz = p.stat().st_size
        if sz == 0 or sz > max_file_bytes or total + sz > max_total_bytes:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw[:2048]:
            continue
        if has_bug_comment(raw):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        out[rel] = raw
        total += sz
    return out


def _summarize_repo_code(snap: dict[str, bytes]) -> list[str]:
    code_paths = [
        p for p in sorted(snap.keys())
        if Path(p).suffix.lower() in SOURCE_CODE_EXTS and not p.startswith(("test", "tests/", "doc", "docs/"))
    ]
    if not code_paths:
        code_paths = [p for p in sorted(snap.keys()) if Path(p).suffix.lower() in SOURCE_CODE_EXTS]
    return code_paths


def write_artifact_tar_gz(
    name: str,
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    *,
    out_dir: Path,
) -> tuple[str, str, int]:
    """Write deterministic .tar.gz under `out_dir/artifact_store/` and return `(rel_path, sha256, total_bytes)`."""
    store = out_dir / "artifact_store"
    store.mkdir(parents=True, exist_ok=True)
    tar_path = store / f"{name}.tar.gz"
    total_bytes = 0
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files.keys()):
            val = files[rel]
            mode = 0o644
            if isinstance(val, tuple):
                raw_v, mode = val
            else:
                raw_v = val
            raw = raw_v.encode("utf-8") if isinstance(raw_v, str) else bytes(raw_v)
            if has_bug_comment(raw):
                raise RuntimeError(f"BUG-comment found in {name}:{rel}")
            total_bytes += len(raw)
            ti = tarfile.TarInfo(name=rel.lstrip("/"))
            ti.size = len(raw)
            ti.mode = mode
            ti.mtime = 1700000000
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            tf.addfile(ti, io.BytesIO(raw))
    rel_tar = tar_path.relative_to(REPO_ROOT).as_posix()
    return rel_tar, sha256_file(tar_path), total_bytes


def observe_cli_case_live(
    target_files: dict[str, bytes | str],
    target_contract: dict[str, Any],
    *,
    out_dir: Path,
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    world_files: dict[str, bytes | str] | None = None,
    stdout_codec: str | None = None,
) -> dict[str, Any]:
    """Execute a target in Bubblewrap via `transform_cli.observe` and return a verified case dict."""
    with local_tempdir(out_dir, "obs_") as root:
        for rel, val in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, str):
                p.write_text(val, encoding="utf-8")
            else:
                p.write_bytes(val)
        if target_contract["language"] in ("python", "javascript", "ruby"):
            cand = script_prepare(root, target_contract)
        else:
            cand = build_native(root, target_contract)
        wf_enc: dict[str, str] = {}
        for k, v in (world_files or {}).items():
            raw = v.encode("utf-8") if isinstance(v, str) else bytes(v)
            wf_enc[k] = b64_bytes(raw)
        probe_case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
            "files": wf_enc,
        }
        if stdout_codec:
            probe_case["stdout_codec"] = stdout_codec
        actual, _elapsed = cli_observe(probe_case, cand)
        probe_case["expected"] = actual
        return probe_case


def measure_driver_metrics_live(
    candidate_files: dict[str, str],
    locked_driver: dict[str, str],
    driver_contract: dict[str, Any],
    cases: list[dict[str, Any]],
    *,
    out_dir: Path,
    baseline_src_files: dict[str, str] | None = None,
    baseline_subdir: str | None = None,
) -> list[dict[str, Any]]:
    """Run candidate + locked driver inside Bubblewrap and return parsed JSON metrics per case."""
    with local_tempdir(out_dir, "meas_") as root:
        for rel, content in candidate_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        if baseline_src_files and baseline_subdir:
            bdir = root / baseline_subdir
            for rel, content in baseline_src_files.items():
                p = bdir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
        for rel, content in locked_driver.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        if driver_contract["language"] in ("python", "javascript", "ruby"):
            cand = script_prepare(root, driver_contract)
        else:
            cand = build_native(root, driver_contract)
        results: list[dict[str, Any]] = []
        for case in cases:
            actual, _el = cli_observe(case, cand)
            if int(actual.get("exit", 1)) != 0:
                err = base64.b64decode(actual.get("stderr", "")).decode("utf-8", errors="replace")
                raise RuntimeError(f"driver live measure nonzero exit={actual.get('exit')}: {err[:400]}")
            out = base64.b64decode(actual.get("stdout", "")).decode("utf-8", errors="replace")
            parsed = None
            for line in reversed(out.splitlines()):
                s = line.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        parsed = json.loads(s)
                        break
                    except Exception:
                        continue
            if not isinstance(parsed, dict):
                raise RuntimeError(f"driver live measure missing JSON stdout: {out[:300]}")
            results.append(parsed)
        return results


# =============================================================================
# 4-Axis Global Zero-Leakage & 0-BUG-Comment Auditors (including Stage 8A W1!)
# =============================================================================

def _extract_repo_urls_from_obj(obj: Any) -> set[str]:
    urls: set[str] = set()

    def _walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("repo", "oss_repo", "repo_url", "upstream_repo", "git_url", "source_repo", "slug") and isinstance(v, str) and "/" in v:
                    nu = normalize_repo_url(v)
                    if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                        urls.add(nu)
                elif isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(x, list):
            for it in x:
                _walk(it)

    _walk(obj)
    return urls


def _row_workspace_hash(row: dict[str, Any]) -> str | None:
    v = row.get("verifier") or {}
    if isinstance(row.get("workspace_tar_sha256"), str) and row["workspace_tar_sha256"]:
        return str(row["workspace_tar_sha256"])
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        p = Path(wtar)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.is_file():
            return sha256_file(p)
        return sha256_bytes(wtar.encode("utf-8"))
    wfiles = v.get("workspace_files") or row.get("workspace_files")
    if isinstance(wfiles, dict) and wfiles:
        return sha256_bytes(json.dumps(wfiles, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return sha256_bytes(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8"))
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_bytes(prompt.strip().encode("utf-8"))
    return None


def load_global_leakage_index(exclude_self_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Stream-scan ALL stage6/7/8a corpora, ALL runs/*/dev*.jsonl, ALL runs/eval-*, and prior panels."""
    self_res = exclude_self_dir.resolve()
    pool_files: dict[str, list[Path]] = defaultdict(list)

    for sdir_name in (
        "stage6-unified-clean",
        "stage7-stretch-v1",
        "stage7-weakness-reposcale-v1",
        "stage7-unified-clean",
        "stage8a-numerical-engine1",
    ):
        sdir = REPO_ROOT / "runs" / sdir_name
        if sdir.is_dir() and sdir.resolve() != self_res:
            pool_files[sdir_name].extend(sorted(sdir.glob("*.jsonl")))

    for p in sorted((REPO_ROOT / "runs").glob("*/dev*.jsonl")):
        if p.parent.resolve() != self_res:
            pool_files["all_runs_dev_jsonls"].append(p)

    for d in sorted((REPO_ROOT / "runs").glob("eval-*")):
        if d.is_dir() and d.resolve() != self_res:
            for p in sorted(d.rglob("*.jsonl")):
                pool_files["all_runs_eval_panels"].append(p)

    for single in (
        REPO_ROOT / "runs/alien-lang-bench-v1/benchmark.jsonl",
        REPO_ROOT / "runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl",
    ):
        if single.is_file():
            pool_files[single.parent.name].append(single)

    for pat in ("frontier-*", "stage6-*", "stage7-*", "stage8a-*", "stage8b-*", "real-polyglot-bench-v2", "wave48*", "wave54*", "wave55*"):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != self_res and d.name not in pool_files:
                for p in sorted(d.glob("*.jsonl")):
                    pool_files[d.name].append(p)

    mp = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if mp.is_file():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if p.is_file():
                        pool_files["specialist_inputs"].append(p)

    index: dict[str, dict[str, set[str]]] = {}
    eval_b = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    try:
        spec = importlib.util.spec_from_file_location("eval_s5_s8aw2audit", REPO_ROOT / "tools/eval-stage5-operators.py")
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize", "stage8a_numerical"])[0]
            for t in eval_tasks:
                for k in ("id", "task_id", "_eval_id"):
                    if t.get(k):
                        eval_b["ids"].add(str(t[k]))
                eval_b["repo_urls"].update(_extract_repo_urls_from_obj(t))
                if (wh := _row_workspace_hash(t)):
                    eval_b["workspace_hashes"].add(wh)
                if (mh := _row_message_hash(t)):
                    eval_b["message_hashes"].add(mh)
    except Exception:
        pass
    for rname in (
        "stage6-unified-clean",
        "stage7-stretch-v1",
        "stage7-weakness-reposcale-v1",
        "stage7-unified-clean",
        "stage8a-numerical-engine1",
    ):
        rep_p = REPO_ROOT / "runs" / rname / "report.json"
        if rep_p.is_file():
            try:
                eval_b["repo_urls"].update(_extract_repo_urls_from_obj(json.loads(rep_p.read_text(encoding="utf-8"))))
            except Exception:
                pass
    index["eval_stage5_and_prior_reports"] = eval_b

    seen_files: set[Path] = set()
    for pname, jfiles in sorted(pool_files.items()):
        bucket = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for jf in sorted(set(jfiles)):
            if not jf.is_file() or jf in seen_files:
                continue
            seen_files.add(jf)
            try:
                if jf.stat().st_size > 750_000_000:
                    continue
                with jf.open(encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(r, dict):
                            continue
                        for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                            if r.get(k):
                                bucket["ids"].add(str(r[k]))
                        bucket["repo_urls"].update(_extract_repo_urls_from_obj(r))
                        if (wh := _row_workspace_hash(r)):
                            bucket["workspace_hashes"].add(wh)
                        if (mh := _row_message_hash(r)):
                            bucket["message_hashes"].add(mh)
            except Exception:
                continue
        index[pname] = bucket
    return index


def audit_global_zero_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    global_index: dict[str, dict[str, set[str]]],
) -> dict[str, Any]:
    def _collect(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        out = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for r in rows:
            for k in ("id", "task_id"):
                if r.get(k):
                    out["ids"].add(str(r[k]))
            out["repo_urls"].update(_extract_repo_urls_from_obj(r))
            if (wh := _row_workspace_hash(r)):
                out["workspace_hashes"].add(wh)
            if (mh := _row_message_hash(r)):
                out["message_hashes"].add(mh)
        return out

    tr_i = _collect(train_rows)
    dv_i = _collect(dev_rows)
    tc_i = _collect(teacher_rows)
    all_new = {k: tr_i[k] | dv_i[k] | tc_i[k] for k in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}

    td_ov = {
        "id_overlap": sorted(tr_i["ids"] & dv_i["ids"]),
        "repo_url_overlap": sorted(tr_i["repo_urls"] & dv_i["repo_urls"]),
        "workspace_hash_overlap": sorted(tr_i["workspace_hashes"] & dv_i["workspace_hashes"]),
        "message_hash_overlap": sorted(tr_i["message_hashes"] & dv_i["message_hashes"]),
    }
    global_union = {k: set() for k in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}
    for bucket in global_index.values():
        for k in global_union:
            global_union[k].update(bucket[k])

    gl_ov = {k: sorted(all_new[k] & global_union[k]) for k in global_union}
    passed = all(len(v) == 0 for v in td_ov.values()) and all(len(v) == 0 for v in gl_ov.values())
    return {
        "passed": passed,
        "train_repos_count": len(tr_i["repo_urls"]),
        "dev_repos_count": len(dv_i["repo_urls"]),
        "train_dev_overlaps": {k: len(v) for k, v in td_ov.items()},
        "train_dev_overlap_examples": {k: v[:5] for k, v in td_ov.items()},
        "global_checked_unique": {k: len(v) for k, v in global_union.items()},
        "global_overlaps": {k: len(v) for k, v in gl_ov.items()},
        "global_overlap_examples": {k: v[:5] for k, v in gl_ov.items()},
        "pools_checked": len(global_index),
    }


def audit_zero_bug_comments(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    matches: list[str] = []
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("teacher", teacher_rows)):
        for r in rows:
            tid = r.get("id", "?")
            if isinstance(r.get("prompt"), str) and has_bug_comment(r["prompt"]):
                matches.append(f"{split}:{tid}:prompt")
            v = r.get("verifier") or {}
            if has_bug_comment(json.dumps(v.get("numerical_opt") or {}, ensure_ascii=False)):
                matches.append(f"{split}:{tid}:numerical_opt")
            if isinstance(r.get("messages"), list):
                for mi, m in enumerate(r["messages"]):
                    if has_bug_comment(json.dumps(m, ensure_ascii=False)):
                        matches.append(f"{split}:{tid}:msg[{mi}]")
    store_dir = out_dir / "artifact_store"
    archives_checked = 0
    files_checked = 0
    if store_dir.is_dir():
        for tf_path in sorted(store_dir.glob("*.tar.gz")):
            archives_checked += 1
            with tarfile.open(tf_path, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or m.size > 6 * 1024 * 1024:
                        continue
                    files_checked += 1
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    if has_bug_comment(f.read()):
                        matches.append(f"tar:{tf_path.name}:{m.name}")
    return {
        "passed": len(matches) == 0,
        "archives_checked": archives_checked,
        "files_checked": files_checked,
        "bug_comment_matches": len(matches),
        "examples": matches[:20],
    }


# =============================================================================
# GitHub Pure-Numerical Candidate Discovery (Rust/C++/C/Go/Python/JS)
# =============================================================================

def load_or_discover_pools(out_dir: Path, excluded_repos: set[str]) -> dict[str, list[dict[str, Any]]]:
    cache_p = out_dir / "_discovery/numerical_pools_w2.json"
    if cache_p.is_file():
        raw = json.loads(cache_p.read_text(encoding="utf-8"))
        return {
            k: [x for x in v if normalize_repo_url(x["slug"]) not in excluded_repos]
            for k, v in raw.items()
        }
    queries = {
        "t1_solvers": [
            "topic:linear-algebra language:rust size:10..3000 stars:>15",
            "topic:linear-algebra language:cpp size:10..3000 stars:>20",
            "topic:sparse-matrix size:10..3000 stars:>10",
            "topic:quadratic-programming size:10..3000 stars:>10",
            "topic:finite-element-method language:cpp size:10..3000 stars:>15",
        ],
        "t2_ode_pde_dsp": [
            "topic:pde language:cpp size:10..3000 stars:>15",
            "topic:ode-solver size:10..3000 stars:>5",
            "topic:digital-signal-processing language:rust size:10..3000 stars:>15",
            "topic:digital-signal-processing language:cpp size:10..3000 stars:>20",
            "topic:cfd size:10..3000 stars:>15",
        ],
        "t3_math_stats_geom": [
            "topic:computational-geometry language:rust size:10..3000 stars:>15",
            "topic:computational-geometry language:cpp size:10..3000 stars:>20",
            "topic:numerical-methods language:cpp size:10..3000 stars:>15",
            "topic:numerical-methods language:rust size:10..3000 stars:>10",
            "topic:statistics language:rust size:10..3000 stars:>15",
        ],
        "t4_autodiff_opt_kin": [
            "topic:automatic-differentiation language:rust size:10..3000 stars:>10",
            "topic:automatic-differentiation language:cpp size:10..3000 stars:>15",
            "topic:optimization language:rust size:10..3000 stars:>20",
            "topic:kinematics size:10..3000 stars:>15",
            "topic:spline size:10..3000 stars:>15",
        ],
        "t5_kernels_pseudo": [
            "topic:scientific-computing language:rust size:10..3000 stars:>15",
            "topic:scientific-computing language:cpp size:10..3000 stars:>20",
            "topic:numerical-analysis language:cpp size:10..3000 stars:>10",
            "topic:fft language:rust size:10..3000 stars:>10",
            "topic:numerical-methods language:go size:10..3000 stars:>10",
        ],
    }
    allowed_langs = {"Rust", "C++", "C", "Go", "Python", "JavaScript", "TypeScript"}
    pools: dict[str, list[dict[str, Any]]] = {}
    q_count = 0
    for grp, qlist in queries.items():
        grp_items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for q in qlist:
            q_count += 1
            if q_count > 1 and q_count % 22 == 0:
                time.sleep(3.0)
            url = "search/repositories?" + urllib.parse.urlencode({
                "q": q, "sort": "stars", "order": "desc", "per_page": "35", "page": "1",
            })
            try:
                out = subprocess.check_output(["gh", "api", url], text=True, timeout=30)
                for it in json.loads(out).get("items", []):
                    lic = (it.get("license") or {}).get("spdx_id") or ""
                    slug = it.get("full_name") or ""
                    lang = it.get("language") or ""
                    if lic not in STRICT_PERMISSIVE_LICENSES or it.get("fork") or it.get("archived"):
                        continue
                    if lang not in allowed_langs:
                        continue
                    nu = normalize_repo_url(slug)
                    if nu in excluded_repos or nu in seen:
                        continue
                    seen.add(nu)
                    grp_items.append({
                        "slug": slug,
                        "license": lic,
                        "stars": it.get("stargazers_count", 0),
                        "size_kb": it.get("size", 0),
                        "language": lang,
                        "desc": (it.get("description") or "")[:120],
                    })
            except Exception as exc:
                print(f"  [DISCOVER WARN] query `{q}` failed: {str(exc)[:120]}", flush=True)
                continue
        # Interleave by language so Rust/C++/C/Go/Python/JS are all heavily represented
        by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in grp_items:
            by_lang[it["language"]].append(it)
        for lg in by_lang:
            by_lang[lg].sort(key=lambda x: (-x["stars"], x["slug"]))
        lang_order = ["Rust", "C++", "C", "Go", "Python", "JavaScript", "TypeScript"]
        interleaved: list[dict[str, Any]] = []
        max_len = max((len(v) for v in by_lang.values()), default=0)
        for i in range(max_len):
            for lg in lang_order:
                if i < len(by_lang[lg]):
                    interleaved.append(by_lang[lg][i])
        pools[grp] = interleaved
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(pools, indent=2), encoding="utf-8")
    return pools


def _pick_candidates(pool_list: list[dict[str, Any]], used_repos: set[str]) -> list[tuple[str, str]]:
    """Return ordered list of `(slug, oss_lang)` unused pure-numerical OSS repos."""
    skip_words = ("awesome-", "interview", "cheatsheet", "discord", "email", "blog", "resume", "website", "dotfiles", "tutorial", "course")
    out: list[tuple[str, str]] = []
    seen_local: set[str] = set()
    for it in pool_list:
        slug = it["slug"]
        low = (slug + " " + it.get("desc", "")).lower()
        if any(w in low for w in skip_words):
            continue
        nu = normalize_repo_url(slug)
        if nu in used_repos or nu in seen_local:
            continue
        seen_local.add(nu)
        out.append((slug, str(it.get("language") or "unknown")))
    return out


# =============================================================================
# Live Verification Runner via `create_interactive_env(...)`
# =============================================================================

def format_compact_tool_call(name: str, arguments: Any) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def format_write_files(files: dict[str, str], preamble: str = "") -> str:
    blocks = []
    if preamble.strip():
        blocks.append(preamble.strip())
    for path, content in files.items():
        blocks.append(f'<write_file path="{path}">\n{content}\n</write_file>')
    return "\n\n".join(blocks)


def _clean_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in msgs:
        cm = copy.deepcopy(m)
        if cm.get("role") == "tool":
            c = cm.get("content")
            if isinstance(c, list) and all(isinstance(p, dict) and p.get("type") in ("image_path", "text") for p in c):
                pass
            elif not isinstance(c, str):
                cm["content"] = json.dumps(c, ensure_ascii=False)
        out.append(cm)
    return out


def _assistant_has_loop(msgs: list[dict[str, Any]]) -> bool:
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        texts: list[str] = []
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("thinking"):
                        texts.append(str(p["thinking"]))
                    if p.get("text"):
                        texts.append(str(p["text"]))
        for t in texts:
            if t and has_rep_loop(t):
                return True
    return False


def run_interactive_live_episode(
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    out_dir: Path,
    repo_store: Path,
    expect_pass: bool,
    persist_diag_dir: Path | None = None,
    max_turns: int = 20,
) -> dict[str, Any]:
    """Run an episode live through the canonical `create_interactive_env(row, ...)` dispatcher."""
    with local_tempdir(out_dir, "live_env_") as tmp_adir:
        adir = persist_diag_dir if persist_diag_dir is not None else tmp_adir
        adir.mkdir(parents=True, exist_ok=True)
        env = create_interactive_env(
            row,
            artifact_dir=adir,
            max_turns=max_turns,
            obs_role="tool",
            repo_store=repo_store,
        )
        try:
            if hasattr(env, "__enter__"):
                env.__enter__()
            if not getattr(env, "messages", None):
                env.reset()

            final_res = None
            diag_images: list[str] = []
            public_test_scores: list[float] = []
            public_test_rewards: list[dict[str, Any]] = []

            for idx, step_spec in enumerate(plan_steps, 1):
                thinking = str(step_spec.get("thinking") or "").strip() or None
                if "submit" in step_spec:
                    res = env.step(str(step_spec["submit"]), thinking=thinking)
                    final_res = res
                    break
                elif "write_files" in step_spec:
                    wf = format_write_files(step_spec["write_files"], str(step_spec.get("preamble") or ""))
                    res = env.step(wf, thinking=thinking)
                    tr = getattr(res, "tool_result", None) or {}
                    if not tr.get("ok") and not step_spec.get("allow_fail"):
                        raise RuntimeError(f"{row['id']}: step {idx} <write_file> failed: {json.dumps(tr)[:400]}")
                else:
                    tname = str(step_spec["tool"])
                    targs = step_spec.get("args") or {}
                    tc = format_compact_tool_call(tname, targs)
                    res = env.step(tc, thinking=thinking)
                    tr = getattr(res, "tool_result", None) or {}
                    if tname == "repo.run_test":
                        if tr.get("diagnostic_image_path"):
                            diag_images.append(str(tr["diagnostic_image_path"]))
                        if isinstance(tr.get("score"), (int, float)):
                            public_test_scores.append(float(tr["score"]))
                        if isinstance(tr.get("numeric_reward"), dict):
                            public_test_rewards.append(dict(tr["numeric_reward"]))
                    elif not tr.get("ok") and not step_spec.get("allow_fail"):
                        raise RuntimeError(f"{row['id']}: step {idx} tool `{tname}` failed: {json.dumps(tr)[:400]}")
                if getattr(res, "done", False):
                    final_res = res
                    break

            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan finished without episode completion")

            passed = bool(getattr(final_res, "passed", False))
            score = float(getattr(final_res, "reward", 0.0))
            metrics = dict(getattr(final_res, "metrics", None) or {})
            if expect_pass and not passed:
                raise RuntimeError(f"{row['id']}: gold FAILED live verification: score={score} metrics={json.dumps(metrics)[:500]}")
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control UNEXPECTEDLY PASSED: score={score} metrics={json.dumps(metrics)[:500]}")

            raw_segs = list(getattr(env, "handover_segments", None) or [])
            if getattr(env, "messages", None):
                raw_segs.append(list(env.messages))
            segments = [_clean_messages(seg) for seg in raw_segs if seg]
            loops = sum(1 for seg in segments if _assistant_has_loop(seg))
            image_parts = 0
            for seg in segments:
                for m in seg:
                    c = m.get("content")
                    if isinstance(c, list):
                        image_parts += sum(1 for p in c if isinstance(p, dict) and p.get("type") == "image_path")

            telemetry = {
                "total_turns": int(getattr(env, "turn", len(plan_steps))),
                "final_score": round(score, 5),
                "passed": passed,
                "reason": metrics.get("reason"),
                "numeric_reward": metrics.get("numeric_reward"),
                "numeric_metrics": metrics.get("numeric_metrics"),
                "public_test_scores": [round(s, 4) for s in public_test_scores],
                "public_test_rewards": public_test_rewards,
                "diagnostic_images": diag_images,
                "multimodal_image_parts": image_parts,
                "scratch_pseudo_before_dst": metrics.get("scratch_pseudo_before_dst"),
                "patch_delta_passed": (metrics.get("patch_delta_audit") or {}).get("passed")
                if isinstance(metrics.get("patch_delta_audit"), dict) else None,
            }
            return {
                "passed": passed,
                "score": score,
                "loops": loops,
                "segments": segments,
                "telemetry": telemetry,
            }
        finally:
            if hasattr(env, "__exit__"):
                try:
                    env.__exit__(None, None, None)
                except Exception:
                    pass
            elif hasattr(env, "close"):
                try:
                    env.close()
                except Exception:
                    pass


# =============================================================================
# Shared Contract Helpers (C++, C, Go, Python, JS)
# =============================================================================

def _contract_py(entry: str) -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _contract_js(entry: str) -> dict[str, Any]:
    return {"language": "javascript", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _contract_c(entry: str, extra_srcs: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    return {
        "language": "c",
        "entry": entry,
        "build_cmd": ["/usr/bin/cc", "-O2", "-static", *srcs, "-o", "/out/program", "-lm"],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _contract_cpp(entry: str, extra_srcs: list[str] | None = None) -> dict[str, Any]:
    srcs = [entry, *(extra_srcs or [])]
    return {
        "language": "cpp",
        "entry": entry,
        "build_cmd": ["/usr/bin/c++", "-O2", "-std=c++17", "-static", *srcs, "-o", "/out/program", "-lm"],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _contract_go(entry: str = "main.go") -> dict[str, Any]:
    return {
        "language": "go",
        "entry": entry,
        "build_cmd": ["/tool/go/bin/go", "build", "-p", "1", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _make_num_case(payload: dict[str, Any], expected_preview: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": [],
        "stdin": b64_text(json.dumps(payload, separators=(",", ":"))),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text(json.dumps(expected_preview)), "stderr": ""},
    }


def _make_text_case(stdin_str: str, expected_preview: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": [],
        "stdin": b64_text(stdin_str),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text(json.dumps(expected_preview)), "stderr": ""},
    }


# =============================================================================
# TRACK 1 — Harder Sparse/Matrix Preconditioners & Constrained Opt Warm-Starts
#           (13 tasks: 4 C++, 3 C, 2 Go, 2 Python, 2 JS -> 10 train / 3 dev)
# =============================================================================

_CPP_SPARSE_PCG_DRIVER = r"""#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include "precond.hpp"

static void matvec(const std::vector<std::vector<std::pair<int, double>>>& rows,
                   const std::vector<double>& x, std::vector<double>& y) {
    int n = (int)rows.size();
    y.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (const auto& kv : rows[i]) s += kv.second * x[kv.first];
        y[i] = s;
    }
}

static double dotv(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

static bool all_finite(const std::vector<double>& a) {
    for (double v : a) if (!std::isfinite(v)) return false;
    return true;
}

int main() {
    int n = 0, nnz = 0, max_iters = 600;
    double tol = 1e-6;
    if (!(std::cin >> n >> nnz >> tol >> max_iters) || n <= 0 || n > 4096) return 2;
    std::vector<std::vector<std::pair<int, double>>> rows(n);
    for (int k = 0; k < nnz; ++k) {
        int i, j; double v;
        std::cin >> i >> j >> v;
        rows[i].push_back({j, v});
    }
    std::vector<double> b(n);
    for (int i = 0; i < n; ++i) std::cin >> b[i];
    double bn = std::max(std::sqrt(dotv(b, b)), 1e-30);
    std::vector<double> x = warm_start(rows, b);
    if ((int)x.size() != n || !all_finite(x)) x.assign(n, 0.0);
    std::vector<double> ax(n), r(n), z(n), p(n), ap(n), curve;
    matvec(rows, x, ax);
    for (int i = 0; i < n; ++i) r[i] = b[i] - ax[i];
    curve.push_back(std::sqrt(dotv(r, r)) / bn);
    int iters = 0;
    if (curve.back() <= tol) {
        iters = 1;
    } else {
        z = apply_precond(rows, r);
        if ((int)z.size() != n || !all_finite(z)) {
            iters = max_iters;
            curve.push_back(1.0);
        } else {
            p = z;
            double rz = dotv(r, z);
            for (int k = 1; k <= max_iters; ++k) {
                iters = k;
                matvec(rows, p, ap);
                double pap = dotv(p, ap);
                if (!std::isfinite(pap) || std::fabs(pap) < 1e-30) break;
                double alpha = rz / pap;
                for (int i = 0; i < n; ++i) {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                double rel = std::sqrt(dotv(r, r)) / bn;
                if (curve.size() < 120) curve.push_back(rel);
                if (rel <= tol) break;
                z = apply_precond(rows, r);
                if ((int)z.size() != n || !all_finite(z)) break;
                double rz_new = dotv(r, z);
                if (!std::isfinite(rz_new) || std::fabs(rz) < 1e-30) break;
                double beta = rz_new / rz;
                for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
                rz = rz_new;
            }
        }
    }
    matvec(rows, x, ax);
    double e2 = 0.0;
    for (int i = 0; i < n; ++i) { double d = b[i] - ax[i]; e2 += d * d; }
    double true_res = std::sqrt(e2) / bn;
    if (curve.size() < 2) curve.push_back(true_res);
    std::printf("{\"rel_residual\": %.12e, \"iters\": %d, \"residual_curve\": [", true_res, iters);
    for (size_t i = 0; i < curve.size(); ++i) std::printf("%s%.6e", i ? "," : "", std::max(curve[i], 1e-15));
    std::printf("]}\n");
    return 0;
}
"""

_CPP_BOX_QP_DRIVER = r"""#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include "precond.hpp"

static void matvec(const std::vector<std::vector<std::pair<int, double>>>& rows,
                   const std::vector<double>& x, std::vector<double>& y) {
    int n = (int)rows.size();
    y.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (const auto& kv : rows[i]) s += kv.second * x[kv.first];
        y[i] = s;
    }
}

static double norm2(const std::vector<double>& a) {
    double s = 0.0;
    for (double v : a) s += v * v;
    return std::sqrt(s);
}

int main() {
    int n = 0, nnz = 0, max_iters = 800;
    double tol = 1e-6;
    if (!(std::cin >> n >> nnz >> tol >> max_iters) || n <= 0 || n > 2048) return 2;
    std::vector<std::vector<std::pair<int, double>>> rows(n);
    for (int k = 0; k < nnz; ++k) {
        int i, j; double v;
        std::cin >> i >> j >> v;
        rows[i].push_back({j, v});
    }
    std::vector<double> b(n), lo(n), hi(n);
    for (int i = 0; i < n; ++i) std::cin >> b[i];
    for (int i = 0; i < n; ++i) std::cin >> lo[i];
    for (int i = 0; i < n; ++i) std::cin >> hi[i];
    double bn = std::max(norm2(b), 1e-30);
    std::vector<double> scale = diag_scale(rows);
    bool ok = ((int)scale.size() == n);
    for (double s : scale) if (!std::isfinite(s) || s <= 0.0) ok = false;
    if (!ok) {
        std::printf("{\"rel_residual\": 1.0, \"iters\": %d, \"residual_curve\": [1.0, 1.0]}\n", max_iters);
        return 0;
    }
    std::vector<double> inv_sq(n);
    for (int i = 0; i < n; ++i) inv_sq[i] = 1.0 / std::sqrt(scale[i]);
    // Power iteration for spectral norm of D^{-1/2} A D^{-1/2}
    std::vector<double> v(n, 1.0 / std::sqrt((double)n)), sv(n), asv(n), w(n);
    double L = 1.0;
    for (int it = 0; it < 16; ++it) {
        for (int i = 0; i < n; ++i) sv[i] = v[i] * inv_sq[i];
        matvec(rows, sv, asv);
        for (int i = 0; i < n; ++i) w[i] = asv[i] * inv_sq[i];
        L = std::max(norm2(w), 1e-12);
        for (int i = 0; i < n; ++i) v[i] = w[i] / L;
    }
    double step = 0.95 / L;
    std::vector<double> x = warm_start_box(rows, b, lo, hi);
    if ((int)x.size() != n) x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) x[i] = 0.0;
        x[i] = std::clamp(x[i], lo[i], hi[i]);
    }
    std::vector<double> y = x, x_new(n), g(n), curve;
    double t = 1.0;
    int iters = 0;
    auto kkt_gap = [&](const std::vector<double>& xk) -> double {
        std::vector<double> ax;
        matvec(rows, xk, ax);
        double s2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double gi = ax[i] - b[i];
            double err = gi;
            if (xk[i] <= lo[i] + 1e-12) err = std::min(0.0, gi);
            else if (xk[i] >= hi[i] - 1e-12) err = std::max(0.0, gi);
            s2 += err * err;
        }
        return std::sqrt(s2) / bn;
    };
    curve.push_back(kkt_gap(x));
    if (curve.back() <= tol) {
        iters = 1;
    } else {
        for (int k = 1; k <= max_iters; ++k) {
            iters = k;
            matvec(rows, y, g);
            for (int i = 0; i < n; ++i) {
                double u = y[i] - (step / scale[i]) * (g[i] - b[i]);
                x_new[i] = std::clamp(u, lo[i], hi[i]);
            }
            double rel = kkt_gap(x_new);
            if (curve.size() < 120) curve.push_back(rel);
            if (rel <= tol) { x = x_new; break; }
            double t_new = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
            double mom = (t - 1.0) / t_new;
            // Adaptive restart if momentum opposes gradient
            double dot_r = 0.0;
            for (int i = 0; i < n; ++i) dot_r += (y[i] - x_new[i]) * (x_new[i] - x[i]);
            if (dot_r > 0.0) { mom = 0.0; t_new = 1.0; }
            for (int i = 0; i < n; ++i) y[i] = x_new[i] + mom * (x_new[i] - x[i]);
            x = x_new;
            t = t_new;
        }
    }
    double final_gap = kkt_gap(x);
    if (curve.size() < 2) curve.push_back(final_gap);
    std::printf("{\"rel_residual\": %.12e, \"iters\": %d, \"residual_curve\": [", final_gap, iters);
    for (size_t i = 0; i < curve.size(); ++i) std::printf("%s%.6e", i ? "," : "", std::max(curve[i], 1e-15));
    std::printf("]}\n");
    return 0;
}
"""

_C_SPARSE_SOLVER_DRIVER = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern void apply_precond(int n, const int *row_ptr, const int *col_idx, const double *vals, const double *r, double *z);

static void spmv(int n, const int *rp, const int *ci, const double *v, const double *x, double *y) {
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int p = rp[i]; p < rp[i + 1]; p++) s += v[p] * x[ci[p]];
        y[i] = s;
    }
}

static double dotv(int n, const double *a, const double *b) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static int finite_arr(int n, const double *a) {
    for (int i = 0; i < n; i++) if (!isfinite(a[i])) return 0;
    return 1;
}

int main(void) {
    int mode = 0, n = 0, nnz = 0, max_iters = 600;
    double tol = 1e-6;
    if (scanf("%d %d %d %lf %d", &mode, &n, &nnz, &tol, &max_iters) != 5 || n <= 0 || n > 4096) return 2;
    int *rp = calloc(n + 1, sizeof(int));
    int *ci = calloc(nnz + 1, sizeof(int));
    double *vals = calloc(nnz + 1, sizeof(double));
    for (int i = 0; i <= n; i++) scanf("%d", &rp[i]);
    for (int k = 0; k < nnz; k++) scanf("%d %lf", &ci[k], &vals[k]);
    double *b = calloc(n, sizeof(double));
    double *x = calloc(n, sizeof(double));
    double *r = calloc(n, sizeof(double));
    double *z = calloc(n, sizeof(double));
    double *p = calloc(n, sizeof(double));
    double *ap = calloc(n, sizeof(double));
    double *curve = calloc(max_iters + 4, sizeof(double));
    for (int i = 0; i < n; i++) { scanf("%lf", &b[i]); r[i] = b[i]; }
    double bn = sqrt(dotv(n, b, b));
    if (bn < 1e-30) bn = 1e-30;
    int clen = 0, iters = 0;
    curve[clen++] = 1.0;

    if (mode == 0) {
        apply_precond(n, rp, ci, vals, r, z);
        if (finite_arr(n, z)) {
            for (int i = 0; i < n; i++) p[i] = z[i];
            double rz = dotv(n, r, z);
            for (int k = 1; k <= max_iters; k++) {
                iters = k;
                spmv(n, rp, ci, vals, p, ap);
                double pap = dotv(n, p, ap);
                if (!isfinite(pap) || fabs(pap) < 1e-30) break;
                double alpha = rz / pap;
                for (int i = 0; i < n; i++) { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; }
                double rel = sqrt(dotv(n, r, r)) / bn;
                if (clen < 120) curve[clen++] = rel;
                if (rel <= tol) break;
                apply_precond(n, rp, ci, vals, r, z);
                if (!finite_arr(n, z)) break;
                double rz_new = dotv(n, r, z);
                if (!isfinite(rz_new) || fabs(rz) < 1e-30) break;
                double beta = rz_new / rz;
                for (int i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
                rz = rz_new;
            }
        } else {
            iters = max_iters;
        }
    } else {
        double *rhat = calloc(n, sizeof(double));
        double *v = calloc(n, sizeof(double));
        double *y = calloc(n, sizeof(double));
        double *s = calloc(n, sizeof(double));
        double *t = calloc(n, sizeof(double));
        for (int i = 0; i < n; i++) rhat[i] = b[i];
        double rho = 1.0, alpha = 1.0, omega = 1.0;
        for (int k = 1; k <= max_iters; k++) {
            iters = k;
            double rho_new = dotv(n, rhat, r);
            if (!isfinite(rho_new) || fabs(rho_new) < 1e-30) break;
            double beta = (rho_new / rho) * (alpha / (fabs(omega) > 1e-30 ? omega : 1e-30));
            for (int i = 0; i < n; i++) p[i] = r[i] + beta * (p[i] - omega * v[i]);
            apply_precond(n, rp, ci, vals, p, y);
            if (!finite_arr(n, y)) break;
            spmv(n, rp, ci, vals, y, v);
            double rv = dotv(n, rhat, v);
            if (!isfinite(rv) || fabs(rv) < 1e-30) break;
            alpha = rho_new / rv;
            for (int i = 0; i < n; i++) s[i] = r[i] - alpha * v[i];
            if (sqrt(dotv(n, s, s)) / bn <= tol) {
                for (int i = 0; i < n; i++) x[i] += alpha * y[i];
                if (clen < 120) curve[clen++] = sqrt(dotv(n, s, s)) / bn;
                break;
            }
            apply_precond(n, rp, ci, vals, s, z);
            if (!finite_arr(n, z)) break;
            spmv(n, rp, ci, vals, z, t);
            double tt = dotv(n, t, t);
            if (!isfinite(tt) || fabs(tt) < 1e-30) break;
            omega = dotv(n, t, s) / tt;
            for (int i = 0; i < n; i++) {
                x[i] += alpha * y[i] + omega * z[i];
                r[i] = s[i] - omega * t[i];
            }
            double rel = sqrt(dotv(n, r, r)) / bn;
            if (clen < 120) curve[clen++] = rel;
            if (rel <= tol) break;
            rho = rho_new;
        }
    }
    spmv(n, rp, ci, vals, x, ap);
    double e2 = 0.0;
    for (int i = 0; i < n; i++) { double d = b[i] - ap[i]; e2 += d * d; }
    double true_res = sqrt(e2) / bn;
    if (clen < 2) curve[clen++] = true_res;
    printf("{\"rel_residual\": %.12e, \"iters\": %d, \"residual_curve\": [", true_res, iters);
    for (int i = 0; i < clen; i++) printf("%s%.6e", i ? "," : "", curve[i] > 1e-15 ? curve[i] : 1e-15);
    printf("]}\n");
    return 0;
}
"""

_PY_GMRES_SADDLE_DRIVER = """import json, math, sys
sys.path.insert(0, '/target')
import precond

def matvec(rows, x):
    return [sum(v * x[j] for j, v in row) for row in rows]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm2(a):
    return math.sqrt(dot(a, a))

def solve_gmres_right(rows, b, tol, max_iters, meta):
    n = len(b)
    bn = max(norm2(b), 1e-30)
    x = [0.0] * n
    r = list(b)
    beta = norm2(r)
    if beta / bn <= tol:
        return x, 1, [beta / bn, beta / bn]
    m = min(max_iters, n)
    V = [[u / beta for u in r]]
    Z = []
    H = [[0.0] * m for _ in range(m + 1)]
    cs = [0.0] * m
    sn = [0.0] * m
    g = [beta] + [0.0] * m
    curve = [1.0]
    iters = 0
    for j in range(m):
        iters = j + 1
        zj = list(precond.apply_precond(rows, V[j], meta))
        if len(zj) != n or any(not math.isfinite(u) for u in zj):
            return [0.0] * n, max_iters, [1.0, 1.0]
        Z.append(zj)
        w = matvec(rows, zj)
        for i in range(j + 1):
            H[i][j] = dot(w, V[i])
            for k in range(n):
                w[k] -= H[i][j] * V[i][k]
        H[j + 1][j] = norm2(w)
        if H[j + 1][j] > 1e-14:
            V.append([u / H[j + 1][j] for u in w])
        else:
            V.append([0.0] * n)
        for i in range(j):
            tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j]
            H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j]
            H[i][j] = tmp
        denom = math.hypot(H[j][j], H[j + 1][j])
        if denom < 1e-30:
            break
        cs[j] = H[j][j] / denom
        sn[j] = H[j + 1][j] / denom
        H[j][j] = denom
        H[j + 1][j] = 0.0
        g[j + 1] = -sn[j] * g[j]
        g[j] = cs[j] * g[j]
        rel = abs(g[j + 1]) / bn
        if len(curve) < 120:
            curve.append(max(rel, 1e-15))
        if rel <= tol:
            break
    kdim = iters
    y = [0.0] * kdim
    for i in range(kdim - 1, -1, -1):
        s = g[i] - sum(H[i][k] * y[k] for k in range(i + 1, kdim))
        y[i] = s / H[i][i] if abs(H[i][i]) > 1e-30 else 0.0
    for j in range(kdim):
        for i in range(n):
            x[i] += y[j] * Z[j][i]
    return x, iters, curve

d = json.loads(sys.stdin.read())
rows, b = d['rows'], d['b']
tol = float(d.get('tol', 1e-6))
max_iters = int(d.get('max_iters', 200))
meta = d.get('meta') or {}
x, iters, curve = solve_gmres_right(rows, b, tol, max_iters, meta)
ax = matvec(rows, x)
bn = max(norm2(b), 1e-30)
true_res = norm2([b[i] - ax[i] for i in range(len(b))]) / bn
if len(curve) < 2:
    curve.append(max(true_res, 1e-15))
print(json.dumps({'rel_residual': true_res, 'iters': iters, 'residual_curve': curve[:120]}))
"""

_GO_W2_SOLVER_DRIVER = """package main

import (
\t"encoding/json"
\t"fmt"
\t"io"
\t"math"
\t"os"
)

type Entry struct {
\tJ int     `json:"j"`
\tV float64 `json:"v"`
}

type Input struct {
\tSolver   string    `json:"solver"`
\tRows     [][]Entry `json:"rows"`
\tB        []float64 `json:"b"`
\tTol      float64   `json:"tol"`
\tMaxIters int       `json:"max_iters"`
}

func spmv(rows [][]Entry, x []float64) []float64 {
\ty := make([]float64, len(x))
\tfor i, row := range rows {
\t\ts := 0.0
\t\tfor _, e := range row {
\t\t\ts += e.V * x[e.J]
\t\t}
\t\ty[i] = s
\t}
\treturn y
}

func dotv(a, b []float64) float64 {
\ts := 0.0
\tfor i := range a {
\t\ts += a[i] * b[i]
\t}
\treturn s
}

func norm2(a []float64) float64 { return math.Sqrt(dotv(a, a)) }

func finite(a []float64) bool {
\tfor _, v := range a {
\t\tif math.IsNaN(v) || math.IsInf(v, 0) {
\t\t\treturn false
\t\t}
\t}
\treturn true
}

func main() {
\traw, _ := io.ReadAll(os.Stdin)
\tvar inp Input
\tif err := json.Unmarshal(raw, &inp); err != nil {
\t\tos.Exit(2)
\t}
\tn := len(inp.B)
\tbn := math.Max(norm2(inp.B), 1e-30)
\tx := make([]float64, n)
\tr := append([]float64(nil), inp.B...)
\tcurve := []float64{1.0}
\titers := 0
\tif inp.Solver == "bicgstab" {
\t\trhat := append([]float64(nil), inp.B...)
\t\trho, alpha, omega := 1.0, 1.0, 1.0
\t\tv := make([]float64, n)
\t\tp := make([]float64, n)
\t\tfor k := 1; k <= inp.MaxIters; k++ {
\t\t\titers = k
\t\t\trhoNew := dotv(rhat, r)
\t\t\tif math.IsNaN(rhoNew) || math.Abs(rhoNew) < 1e-30 {
\t\t\t\tbreak
\t\t\t}
\t\t\tbeta := (rhoNew / rho) * (alpha / omega)
\t\t\tfor i := 0; i < n; i++ {
\t\t\t\tp[i] = r[i] + beta*(p[i]-omega*v[i])
\t\t\t}
\t\t\ty := ApplyPrecond(inp.Rows, p)
\t\t\tif len(y) != n || !finite(y) {
\t\t\t\tbreak
\t\t\t}
\t\t\tv = spmv(inp.Rows, y)
\t\t\trv := dotv(rhat, v)
\t\t\tif math.Abs(rv) < 1e-30 {
\t\t\t\tbreak
\t\t\t}
\t\t\talpha = rhoNew / rv
\t\t\ts := make([]float64, n)
\t\t\tfor i := 0; i < n; i++ {
\t\t\t\ts[i] = r[i] - alpha*v[i]
\t\t\t}
\t\t\tif norm2(s)/bn <= inp.Tol {
\t\t\t\tfor i := 0; i < n; i++ {
\t\t\t\t\tx[i] += alpha * y[i]
\t\t\t\t}
\t\t\t\tcurve = append(curve, math.Max(norm2(s)/bn, 1e-15))
\t\t\t\tbreak
\t\t\t}
\t\t\tz := ApplyPrecond(inp.Rows, s)
\t\t\tif len(z) != n || !finite(z) {
\t\t\t\tbreak
\t\t\t}
\t\t\tt := spmv(inp.Rows, z)
\t\t\ttt := dotv(t, t)
\t\t\tif math.Abs(tt) < 1e-30 {
\t\t\t\tbreak
\t\t\t}
\t\t\tomega = dotv(t, s) / tt
\t\t\tfor i := 0; i < n; i++ {
\t\t\t\tx[i] += alpha*y[i] + omega*z[i]
\t\t\t\tr[i] = s[i] - omega*t[i]
\t\t\t}
\t\t\trel := norm2(r) / bn
\t\t\tif len(curve) < 120 {
\t\t\t\tcurve = append(curve, math.Max(rel, 1e-15))
\t\t\t}
\t\t\tif rel <= inp.Tol {
\t\t\t\tbreak
\t\t\t}
\t\t\trho = rhoNew
\t\t}
\t} else {
\t\tz := ApplyPrecond(inp.Rows, r)
\t\tif len(z) == n && finite(z) {
\t\t\tp := append([]float64(nil), z...)
\t\t\trz := dotv(r, z)
\t\t\tfor k := 1; k <= inp.MaxIters; k++ {
\t\t\t\titers = k
\t\t\t\tap := spmv(inp.Rows, p)
\t\t\t\tpap := dotv(p, ap)
\t\t\t\tif math.IsNaN(pap) || math.Abs(pap) < 1e-30 {
\t\t\t\t\tbreak
\t\t\t\t}
\t\t\t\talpha := rz / pap
\t\t\t\tfor i := 0; i < n; i++ {
\t\t\t\t\tx[i] += alpha * p[i]
\t\t\t\t\tr[i] -= alpha * ap[i]
\t\t\t\t}
\t\t\t\trel := norm2(r) / bn
\t\t\t\tif len(curve) < 120 {
\t\t\t\t\tcurve = append(curve, math.Max(rel, 1e-15))
\t\t\t\t}
\t\t\t\tif rel <= inp.Tol {
\t\t\t\t\tbreak
\t\t\t\t}
\t\t\t\tz = ApplyPrecond(inp.Rows, r)
\t\t\t\tif len(z) != n || !finite(z) {
\t\t\t\t\tbreak
\t\t\t\t}
\t\t\t\trzNew := dotv(r, z)
\t\t\t\tif math.Abs(rz) < 1e-30 {
\t\t\t\t\tbreak
\t\t\t\t}
\t\t\t\tbeta := rzNew / rz
\t\t\t\tfor i := 0; i < n; i++ {
\t\t\t\t\tp[i] = z[i] + beta*p[i]
\t\t\t\t}
\t\t\t\trz = rzNew
\t\t\t}
\t\t} else {
\t\t\titers = inp.MaxIters
\t\t}
\t}
\tax := spmv(inp.Rows, x)
\tdiff := make([]float64, n)
\tfor i := 0; i < n; i++ {
\t\tdiff[i] = inp.B[i] - ax[i]
\t}
\ttrueRes := norm2(diff) / bn
\tif len(curve) < 2 {
\t\tcurve = append(curve, math.Max(trueRes, 1e-15))
\t}
\tout, _ := json.Marshal(map[string]any{
\t\t"rel_residual":   trueRes,
\t\t"iters":          iters,
\t\t"residual_curve": curve,
\t})
\tfmt.Println(string(out))
}
"""

_JS_W2_PCG_DRIVER = """'use strict';
const fs = require('fs');
const precond = require('/target/precond.js');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const rows = data.rows, b = data.b, tol = data.tol || 1e-6, maxIters = data.max_iters || 600;
const n = b.length;
function matvec(x) {
  const y = new Array(n).fill(0.0);
  for (let i = 0; i < n; i++) {
    let s = 0.0;
    for (const [j, v] of rows[i]) s += v * x[j];
    y[i] = s;
  }
  return y;
}
function dot(a, c) { let s = 0.0; for (let i = 0; i < n; i++) s += a[i] * c[i]; return s; }
const bn = Math.max(Math.sqrt(dot(b, b)), 1e-30);
const x = new Array(n).fill(0.0);
const r = b.slice();
let z = precond.applyPrecond(rows, r);
const curve = [1.0];
let iters = 0;
if (Array.isArray(z) && z.length === n && z.every(Number.isFinite)) {
  const p = z.slice();
  let rz = dot(r, z);
  for (let k = 1; k <= maxIters; k++) {
    iters = k;
    const ap = matvec(p);
    const pap = dot(p, ap);
    if (!Number.isFinite(pap) || Math.abs(pap) < 1e-30) break;
    const alpha = rz / pap;
    for (let i = 0; i < n; i++) { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; }
    const rel = Math.sqrt(dot(r, r)) / bn;
    if (curve.length < 120) curve.push(Math.max(rel, 1e-15));
    if (rel <= tol) break;
    z = precond.applyPrecond(rows, r);
    if (!Array.isArray(z) || z.length !== n || !z.every(Number.isFinite)) break;
    const rzNew = dot(r, z);
    if (Math.abs(rz) < 1e-30) break;
    const beta = rzNew / rz;
    for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
    rz = rzNew;
  }
} else {
  iters = maxIters;
}
const ax = matvec(x);
let e2 = 0.0;
for (let i = 0; i < n; i++) { const d = b[i] - ax[i]; e2 += d * d; }
const trueRes = Math.sqrt(e2) / bn;
if (curve.length < 2) curve.push(Math.max(trueRes, 1e-15));
console.log(JSON.stringify({ rel_residual: trueRes, iters, residual_curve: curve }));
"""


def _rows_to_cpp_stdin(rows: list[list[tuple[int, float]]], b: list[float], tol: float, max_iters: int) -> str:
    n = len(rows)
    nnz = sum(len(r) for r in rows)
    lines = [f"{n} {nnz} {tol:.3e} {max_iters}"]
    for i, row in enumerate(rows):
        for j, v in row:
            lines.append(f"{i} {j} {v:.12g}")
    lines.append(" ".join(f"{x:.12g}" for x in b))
    return "\n".join(lines) + "\n"


def _rows_to_boxqp_stdin(rows: list[list[tuple[int, float]]], b: list[float], lo: list[float], hi: list[float], tol: float, max_iters: int) -> str:
    n = len(rows)
    nnz = sum(len(r) for r in rows)
    lines = [f"{n} {nnz} {tol:.3e} {max_iters}"]
    for i, row in enumerate(rows):
        for j, v in row:
            lines.append(f"{i} {j} {v:.12g}")
    lines.append(" ".join(f"{x:.12g}" for x in b))
    lines.append(" ".join(f"{x:.12g}" for x in lo))
    lines.append(" ".join(f"{x:.12g}" for x in hi))
    return "\n".join(lines) + "\n"


def _rows_to_csr_stdin(mode: int, rows: list[list[tuple[int, float]]], b: list[float], tol: float, max_iters: int) -> str:
    n = len(rows)
    rp = [0]
    entries = []
    for row in rows:
        sr = sorted(row, key=lambda kv: kv[0])
        for j, v in sr:
            entries.append((j, v))
        rp.append(len(entries))
    lines = [
        f"{mode} {n} {len(entries)} {tol:.3e} {max_iters}",
        " ".join(str(x) for x in rp),
        " ".join(f"{j} {v:.12g}" for j, v in entries),
        " ".join(f"{x:.12g}" for x in b),
    ]
    return "\n".join(lines) + "\n"


def _rows_to_go_entries(rows: list[list[tuple[int, float]]]) -> list[list[dict[str, Any]]]:
    return [[{"j": int(j), "v": float(v)} for j, v in sorted(row, key=lambda kv: kv[0])] for row in rows]


def _make_2d_aniso_elliptic(nx: int, ny: int, kx: float, ky: float, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = nx * ny
    rows: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    b = [0.0] * n
    for iy in range(ny):
        for ix in range(nx):
            i = iy * nx + ix
            # High-contrast heterogeneous permeability strip in middle
            perm = contrast if (nx // 3 <= ix < 2 * nx // 3) else 1.0
            d = 0.05 * perm
            nbrs = []
            if ix > 0:
                w = kx * perm
                nbrs.append((i - 1, -w)); d += w
            if ix + 1 < nx:
                p2 = contrast if (nx // 3 <= ix + 1 < 2 * nx // 3) else 1.0
                w = kx * math.sqrt(perm * p2)
                nbrs.append((i + 1, -w)); d += w
            if iy > 0:
                w = ky * perm
                nbrs.append((i - nx, -w)); d += w
            if iy + 1 < ny:
                w = ky * perm
                nbrs.append((i + nx, -w)); d += w
            # Symmetrize via explicit edge weights
            rows[i] = [(i, d)]
            b[i] = math.sin(0.37 * (ix + 1)) + 0.5 * math.cos(0.41 * (iy + 1))
    # Build strictly symmetric SPD edges
    adj: list[dict[int, float]] = [{} for _ in range(n)]
    for iy in range(ny):
        for ix in range(nx):
            i = iy * nx + ix
            p1 = contrast if (nx // 3 <= ix < 2 * nx // 3) else 1.0
            adj[i][i] = adj[i].get(i, 0.0) + 0.04 * p1
            if ix + 1 < nx:
                j = i + 1
                p2 = contrast if (nx // 3 <= ix + 1 < 2 * nx // 3) else 1.0
                w = kx * 0.5 * (p1 + p2)
                adj[i][j] = -w; adj[j][i] = -w
                adj[i][i] += w; adj[j][j] = adj[j].get(j, 0.0) + w
            if iy + 1 < ny:
                j = i + nx
                w = ky * p1
                adj[i][j] = -w; adj[j][i] = -w
                adj[i][i] += w; adj[j][j] = adj[j].get(j, 0.0) + w
    rows = [sorted(d.items()) for d in adj]
    return rows, b


def _make_7diag_stiff_spd(n: int, off1: int, off2: int, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    for i in range(n):
        sc = 1.0 + contrast * ((i / max(n - 1, 1)) ** 2)
        adj[i][i] += 0.02 * sc
        for off, frac in ((1, 0.95), (off1, 0.45), (off2, 0.25)):
            j = i + off
            if j < n:
                scj = 1.0 + contrast * ((j / max(n - 1, 1)) ** 2)
                w = frac * math.sqrt(sc * scj)
                adj[i][j] = -w; adj[j][i] = -w
                adj[i][i] += w; adj[j][j] += w
    rows = [sorted(d.items()) for d in adj]
    b = [math.sin(0.29 * (i + 1)) * (1.0 + 0.01 * i) for i in range(n)]
    return rows, b


def _make_saddle_kkt(n_u: int, n_p: int, contrast: float, eps: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = n_u + n_p
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    # SPD velocity block A (n_u x n_u) with wide diagonal scaling
    for i in range(n_u):
        d = 2.0 + contrast * ((i / max(n_u - 1, 1)) ** 2)
        adj[i][i] += d
        if i + 1 < n_u:
            w = -0.35 * math.sqrt(d * (2.0 + contrast * (((i + 1) / max(n_u - 1, 1)) ** 2)))
            adj[i][i + 1] = w; adj[i + 1][i] = w
            adj[i][i] += abs(w); adj[i + 1][i + 1] += abs(w)
    # Coupling B (n_p x n_u) & pressure stabilization -eps*I
    stride = max(1, n_u // n_p)
    for k in range(n_p):
        p = n_u + k
        adj[p][p] = -eps
        for loc in range(3):
            u = (k * stride + loc) % n_u
            w = (1.0 if loc == 0 else (-0.6 if loc == 1 else 0.35)) * math.sqrt(adj[u][u] * 0.25)
            adj[p][u] = adj[p].get(u, 0.0) + w
            adj[u][p] = adj[u].get(p, 0.0) + w
    rows = [sorted((j, v) for j, v in d.items() if abs(v) > 1e-15) for d in adj]
    b = [math.cos(0.31 * (i + 1)) if i < n_u else 0.2 * math.sin(0.5 * (i - n_u + 1)) for i in range(n)]
    return rows, b


def _make_box_qp_system(n: int, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float], list[float], list[float]]:
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    for i in range(n):
        sc = 1.0 + contrast * ((i / max(n - 1, 1)) ** 2)
        adj[i][i] += 0.35 * sc
        if i + 1 < n:
            sc2 = 1.0 + contrast * (((i + 1) / max(n - 1, 1)) ** 2)
            w = 0.25 * math.sqrt(sc * sc2)
            adj[i][i + 1] = -w; adj[i + 1][i] = -w
            adj[i][i] += w; adj[i + 1][i + 1] += w
    rows = [sorted(d.items()) for d in adj]
    b = [sc_i * (1.2 if i % 4 == 0 else (-0.9 if i % 4 == 2 else 0.4 * math.sin(0.2 * i)))
         for i, sc_i in enumerate(1.0 + contrast * ((k / max(n - 1, 1)) ** 2) for k in range(n))]
    lo = [-0.6] * n
    hi = [0.6] * n
    return rows, b, lo, hi


def _make_elastic2d_block_spd(nodes: int, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = 2 * nodes
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    for k in range(nodes):
        sc = 1.0 + contrast * ((k / max(nodes - 1, 1)) ** 2)
        u, v = 2 * k, 2 * k + 1
        # Tightly coupled 2x2 intra-node stiffness block
        adj[u][u] += 4.2 * sc
        adj[v][v] += 4.0 * sc
        adj[u][v] = 3.2 * sc
        adj[v][u] = 3.2 * sc
        if k + 1 < nodes:
            sc2 = 1.0 + contrast * (((k + 1) / max(nodes - 1, 1)) ** 2)
            w = 0.85 * math.sqrt(sc * sc2)
            u2, v2 = 2 * (k + 1), 2 * (k + 1) + 1
            adj[u][u2] = -w; adj[u2][u] = -w
            adj[v][v2] = -0.8 * w; adj[v2][v] = -0.8 * w
            adj[u][u] += w; adj[u2][u2] += w
            adj[v][v] += 0.8 * w; adj[v2][v2] += 0.8 * w
    rows = [sorted(d.items()) for d in adj]
    b = [math.sin(0.23 * (i + 1)) * (1.0 + 0.02 * i) for i in range(n)]
    return rows, b


def _make_convdiff2d(nx: int, ny: int, peclet: float, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = nx * ny
    rows: list[list[tuple[int, float]]] = []
    b = []
    h = 1.0 / (nx + 1)
    for iy in range(ny):
        for ix in range(nx):
            i = iy * nx + ix
            sc = 1.0 + contrast * (ix / max(nx - 1, 1))
            ent = []
            diag = 4.0 * sc + peclet * h * sc + 0.1 * sc
            ent.append((i, diag))
            if ix > 0:
                ent.append((i - 1, -sc - peclet * h * sc))
            if ix + 1 < nx:
                ent.append((i + 1, -sc))
            if iy > 0:
                ent.append((i - nx, -sc))
            if iy + 1 < ny:
                ent.append((i + nx, -sc))
            rows.append(sorted(ent))
            b.append(math.sin(0.4 * (ix + 1)) + math.cos(0.3 * (iy + 1)))
    return rows, b


def _make_tridiag_multiscale(n: int, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    for i in range(n):
        sc = 1.0 + contrast * (1.0 if (i % 16) >= 8 else 0.01) * ((i + 1) / n)
        adj[i][i] += 0.01 * sc
        if i + 1 < n:
            sc2 = 1.0 + contrast * (1.0 if ((i + 1) % 16) >= 8 else 0.01) * ((i + 2) / n)
            w = math.sqrt(sc * sc2)
            adj[i][i + 1] = -w; adj[i + 1][i] = -w
            adj[i][i] += w; adj[i + 1][i + 1] += w
    rows = [sorted(d.items()) for d in adj]
    b = [math.sin(0.19 * (i + 1)) + 0.3 * math.cos(0.07 * i) for i in range(n)]
    return rows, b


def _make_banded_matern(n: int, bw: int, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    for i in range(n):
        si = 1.0 + contrast * ((i / max(n - 1, 1)) ** 2)
        adj[i][i] += 0.08 * si
        for d in range(1, bw + 1):
            j = i + d
            if j < n:
                sj = 1.0 + contrast * ((j / max(n - 1, 1)) ** 2)
                w = math.exp(-0.55 * d) * math.sqrt(si * sj)
                adj[i][j] = -w; adj[j][i] = -w
                adj[i][i] += w; adj[j][j] += w
    rows = [sorted(d.items()) for d in adj]
    b = [math.cos(0.31 * (i + 1)) + 0.5 * math.sin(0.13 * i) for i in range(n)]
    return rows, b


def _make_oseen_nonsym(n: int, contrast: float, adv: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    rows: list[list[tuple[int, float]]] = []
    b = []
    for i in range(n):
        sc = 1.0 + contrast * ((i / max(n - 1, 1)) ** 2)
        ent = [(i, (2.6 + adv) * sc)]
        if i > 0:
            ent.append((i - 1, -(1.0 + adv) * sc))
        if i + 1 < n:
            ent.append((i + 1, -0.95 * sc))
        if i + 4 < n:
            ent.append((i + 4, -0.25 * sc))
        if i - 4 >= 0:
            ent.append((i - 4, -0.15 * sc))
        rows.append(sorted(ent))
        b.append(math.sin(0.33 * (i + 1)) + 0.4 * math.cos(0.17 * i))
    return rows, b


def _make_pentadiag_biharmonic(n: int, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    # Build A = D2^T W D2 + eps*W (strictly SPD pentadiagonal biharmonic plate)
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    for i in range(n):
        wi = 1.0 + contrast * ((i / max(n - 1, 1)) ** 2)
        adj[i][i] += 0.05 * wi
        # 2nd-difference stencil row centered at i: [-1, 2, -1]
        st = []
        if i - 1 >= 0:
            st.append((i - 1, -1.0))
        st.append((i, 2.0))
        if i + 1 < n:
            st.append((i + 1, -1.0))
        for a, va in st:
            for c, vc in st:
                adj[a][c] = adj[a].get(c, 0.0) + wi * va * vc
    rows = [sorted((j, v) for j, v in d.items() if abs(v) > 1e-15) for d in adj]
    b = [math.sin(0.21 * (i + 1)) for i in range(n)]
    return rows, b


def _make_graph_smallworld_lap(side: int, contrast: float) -> tuple[list[list[tuple[int, float]]], list[float]]:
    n = side * side
    adj: list[dict[int, float]] = [{i: 0.0} for i in range(n)]
    for r in range(side):
        for c in range(side):
            i = r * side + c
            sc = 1.0 + contrast * ((i / max(n - 1, 1)) ** 2)
            adj[i][i] += 0.04 * sc
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if nr < side and nc < side:
                    j = nr * side + nc
                    sc2 = 1.0 + contrast * ((j / max(n - 1, 1)) ** 2)
                    w = math.sqrt(sc * sc2)
                    adj[i][j] = adj[i].get(j, 0.0) - w
                    adj[j][i] = adj[j].get(i, 0.0) - w
                    adj[i][i] += w; adj[j][j] += w
            # Small-world chord every 7th node
            if i % 7 == 0 and i + 13 < n:
                j = i + 13
                w = 0.5 * sc
                adj[i][j] = adj[i].get(j, 0.0) - w
                adj[j][i] = adj[j].get(i, 0.0) - w
                adj[i][i] += w; adj[j][j] += w
    rows = [sorted(d.items()) for d in adj]
    b = [math.sin(0.27 * (i + 1)) - 0.3 * math.cos(0.11 * i) for i in range(n)]
    return rows, b


def _track1_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    cpp_id_precond = (
        "#pragma once\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> warm_start(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& b) {\n"
        "    return std::vector<double>(b.size(), 0.0);\n}\n"
        "inline std::vector<double> apply_precond(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& r) {\n"
        "    (void)rows;\n    return r;\n}\n"
    )
    cpp_ssor_precond = (
        "#pragma once\n#include <cmath>\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> warm_start(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& b) {\n"
        "    int n = (int)rows.size();\n    std::vector<double> x(n, 0.0);\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double d = 1.0;\n        for (const auto& kv : rows[i]) if (kv.first == i) { d = kv.second; break; }\n"
        "        if (std::fabs(d) > 1e-18) x[i] = b[i] / d;\n    }\n    return x;\n}\n"
        "inline std::vector<double> apply_precond(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& r) {\n"
        "    int n = (int)rows.size();\n    const double omega = 1.35;\n"
        "    std::vector<double> diag(n, 1.0), y(n, 0.0), z(n, 0.0);\n"
        "    for (int i = 0; i < n; ++i) for (const auto& kv : rows[i]) if (kv.first == i) { diag[i] = kv.second; break; }\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double s = r[i];\n"
        "        for (const auto& kv : rows[i]) if (kv.first < i) s -= omega * kv.second * y[kv.first];\n"
        "        y[i] = (std::fabs(diag[i]) > 1e-18) ? (s / diag[i]) : s;\n    }\n"
        "    for (int i = 0; i < n; ++i) y[i] *= diag[i];\n"
        "    for (int i = n - 1; i >= 0; --i) {\n"
        "        double s = y[i];\n"
        "        for (const auto& kv : rows[i]) if (kv.first > i) s -= omega * kv.second * z[kv.first];\n"
        "        z[i] = (std::fabs(diag[i]) > 1e-18) ? (s / diag[i]) : s;\n    }\n"
        "    return z;\n}\n"
    )
    cpp_neg_precond = (
        "#pragma once\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> warm_start(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& b) { (void)rows; return std::vector<double>(b.size(), 0.0); }\n"
        "inline std::vector<double> apply_precond(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& r) { (void)rows; return std::vector<double>(r.size(), 0.0); }\n"
    )

    # 1. C++ 2D Anisotropic High-Contrast Elliptic PDE (n=144, kappa~1e4)
    r1a, b1a = _make_2d_aniso_elliptic(12, 12, 1.0, 4.0, 200.0)
    r1b, b1b = _make_2d_aniso_elliptic(14, 14, 1.0, 5.0, 400.0)
    specs.append({
        "name": "w2_spd_2d_aniso_pcg_cpp", "subtrack": "pcg_aniso2d_cpp", "lang": "cpp",
        "desc": "2D anisotropic heterogeneous elliptic PDE (n=144..196, high permeability contrast) solved via PCG in C++",
        "edit_file": "precond.hpp",
        "starter_files": {"precond.hpp": cpp_id_precond, "main.cpp": _CPP_SPARSE_PCG_DRIVER},
        "gold_files": {"precond.hpp": cpp_ssor_precond},
        "neg_files": {"precond.hpp": cpp_neg_precond},
        "locked_driver": {"main.cpp": _CPP_SPARSE_PCG_DRIVER},
        "target_contract": _contract_cpp("main.cpp"),
        "pub_cases": [_make_text_case(_rows_to_cpp_stdin(r1a, b1a, 1e-6, 700), {"rel_residual": 0.0})],
        "priv_cases": [_make_text_case(_rows_to_cpp_stdin(r1b, b1b, 1e-6, 800), {"rel_residual": 0.0})],
    })

    # 2. C 7-diagonal Stiff Banded SPD (n=160..200, kappa~1e5)
    c_id_precond = (
        "void apply_precond(int n, const int *rp, const int *ci, const double *vals, const double *r, double *z) {\n"
        "    (void)rp; (void)ci; (void)vals;\n"
        "    for (int i = 0; i < n; i++) z[i] = r[i];\n}\n"
    )
    c_ssor_precond = (
        "#include <math.h>\n#include <stdlib.h>\n"
        "void apply_precond(int n, const int *rp, const int *ci, const double *vals, const double *r, double *z) {\n"
        "    double omega = 1.35;\n"
        "    double *diag = (double *)calloc(n, sizeof(double));\n"
        "    double *y = (double *)calloc(n, sizeof(double));\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        diag[i] = 1.0;\n"
        "        for (int p = rp[i]; p < rp[i + 1]; p++) if (ci[p] == i) { diag[i] = vals[p]; break; }\n"
        "    }\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        double s = r[i];\n"
        "        for (int p = rp[i]; p < rp[i + 1]; p++) if (ci[p] < i) s -= omega * vals[p] * y[ci[p]];\n"
        "        y[i] = fabs(diag[i]) > 1e-18 ? s / diag[i] : s;\n"
        "    }\n"
        "    for (int i = 0; i < n; i++) y[i] *= diag[i];\n"
        "    for (int i = n - 1; i >= 0; i--) {\n"
        "        double s = y[i];\n"
        "        for (int p = rp[i]; p < rp[i + 1]; p++) if (ci[p] > i) s -= omega * vals[p] * z[ci[p]];\n"
        "        z[i] = fabs(diag[i]) > 1e-18 ? s / diag[i] : s;\n"
        "    }\n"
        "    free(diag); free(y);\n}\n"
    )
    c_neg_precond = (
        "void apply_precond(int n, const int *rp, const int *ci, const double *vals, const double *r, double *z) {\n"
        "    (void)rp; (void)ci; (void)vals; (void)r;\n"
        "    for (int i = 0; i < n; i++) z[i] = 0.0;\n}\n"
    )
    r2a, b2a = _make_7diag_stiff_spd(160, 4, 9, 1500.0)
    r2b, b2b = _make_7diag_stiff_spd(192, 4, 11, 2500.0)
    specs.append({
        "name": "w2_banded7_stiff_pcg_c", "subtrack": "pcg_banded7_c", "lang": "c",
        "desc": "7-diagonal stiff heterogeneous banded SPD system (n=160..192, kappa~1e5) solved via PCG in C",
        "edit_file": "precond.c",
        "starter_files": {"precond.c": c_id_precond, "main.c": _C_SPARSE_SOLVER_DRIVER},
        "gold_files": {"precond.c": c_ssor_precond},
        "neg_files": {"precond.c": c_neg_precond},
        "locked_driver": {"main.c": _C_SPARSE_SOLVER_DRIVER},
        "target_contract": _contract_c("main.c", ["precond.c"]),
        "pub_cases": [_make_text_case(_rows_to_csr_stdin(0, r2a, b2a, 1e-6, 700), {"rel_residual": 0.0})],
        "priv_cases": [_make_text_case(_rows_to_csr_stdin(0, r2b, b2b, 1e-6, 800), {"rel_residual": 0.0})],
    })

    # 3. Python Saddle-Point KKT System with Schur-Complement Block Preconditioner (n=80..96)
    py_saddle_id = (
        "def apply_precond(rows, r, meta):\n"
        "    return list(r)\n"
    )
    py_saddle_schur = (
        "def _chol_solve(M, rhs):\n"
        "    m = len(rhs)\n"
        "    L = [[0.0] * m for _ in range(m)]\n"
        "    for i in range(m):\n"
        "        for j in range(i + 1):\n"
        "            s = M[i][j] - sum(L[i][k] * L[j][k] for k in range(j))\n"
        "            if i == j:\n"
        "                L[i][j] = (s if s > 1e-14 else 1e-14) ** 0.5\n"
        "            else:\n"
        "                L[i][j] = s / L[j][j]\n"
        "    y = [0.0] * m\n"
        "    for i in range(m):\n"
        "        y[i] = (rhs[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]\n"
        "    x = [0.0] * m\n"
        "    for i in range(m - 1, -1, -1):\n"
        "        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, m))) / L[i][i]\n"
        "    return x\n\n"
        "def apply_precond(rows, r, meta):\n"
        "    nu = int(meta['n_u'])\n"
        "    np_ = int(meta['n_p'])\n"
        "    # Block-triangular Schur-complement preconditioner: [A_hat  0; B  -S_hat]^{-1}\n"
        "    # Extract diagonal of A for fast Schur approximation S = B diag(A)^{-1} B^T + eps I\n"
        "    diag_a = [1.0] * nu\n"
        "    for i in range(nu):\n"
        "        for j, v in rows[i]:\n"
        "            if j == i:\n"
        "                diag_a[i] = v; break\n"
        "    # Forward-backward SSOR approximation to A^{-1} r_u\n"
        "    y = [0.0] * nu\n"
        "    for i in range(nu):\n"
        "        s = r[i]\n"
        "        for j, v in rows[i]:\n"
        "            if j < i:\n"
        "                s -= v * y[j]\n"
        "        y[i] = s / diag_a[i]\n"
        "    zu = [0.0] * nu\n"
        "    for i in range(nu - 1, -1, -1):\n"
        "        s = y[i] * diag_a[i]\n"
        "        for j, v in rows[i]:\n"
        "            if i < j < nu:\n"
        "                s -= v * zu[j]\n"
        "        zu[i] = s / diag_a[i]\n"
        "    # Form approximate Schur S = B diag(A)^{-1} B^T - C (SPD)\n"
        "    S = [[0.0] * np_ for _ in range(np_)]\n"
        "    rhs_p = [0.0] * np_\n"
        "    b_rows = []\n"
        "    for k in range(np_):\n"
        "        brow = []\n"
        "        ck = 0.0\n"
        "        bu = 0.0\n"
        "        for j, v in rows[nu + k]:\n"
        "            if j < nu:\n"
        "                brow.append((j, v)); bu += v * zu[j]\n"
        "            elif j == nu + k:\n"
        "                ck = v\n"
        "        b_rows.append(brow)\n"
        "        S[k][k] += max(-ck, 1e-8)\n"
        "        rhs_p[k] = bu - r[nu + k]\n"
        "    for k in range(np_):\n"
        "        for l in range(k, np_):\n"
        "            d_l = dict(b_rows[l])\n"
        "            val = sum(v * d_l[j] / diag_a[j] for j, v in b_rows[k] if j in d_l)\n"
        "            S[k][l] += val\n"
        "            if l != k:\n"
        "                S[l][k] += val\n"
        "    zp = _chol_solve(S, rhs_p)\n"
        "    # Back-substitute velocity update u <- u - A^{-1} B^T zp\n"
        "    bt_zp = [0.0] * nu\n"
        "    for k, brow in enumerate(b_rows):\n"
        "        for j, v in brow:\n"
        "            bt_zp[j] += v * zp[k]\n"
        "    y2 = [0.0] * nu\n"
        "    for i in range(nu):\n"
        "        s = bt_zp[i]\n"
        "        for j, v in rows[i]:\n"
        "            if j < i:\n"
        "                s -= v * y2[j]\n"
        "        y2[i] = s / diag_a[i]\n"
        "    du = [0.0] * nu\n"
        "    for i in range(nu - 1, -1, -1):\n"
        "        s = y2[i] * diag_a[i]\n"
        "        for j, v in rows[i]:\n"
        "            if i < j < nu:\n"
        "                s -= v * du[j]\n"
        "        du[i] = s / diag_a[i]\n"
        "    return [zu[i] - du[i] for i in range(nu)] + zp\n"
    )
    py_saddle_neg = "def apply_precond(rows, r, meta):\n    return [0.0] * len(r)\n"
    r3a, b3a = _make_saddle_kkt(60, 20, 400.0, 0.02)
    r3b, b3b = _make_saddle_kkt(72, 24, 600.0, 0.02)
    specs.append({
        "name": "w2_saddle_schur_gmres_py", "subtrack": "gmres_schur_py", "lang": "python",
        "desc": "indefinite saddle-point KKT system [A B^T; B -eps I] (n=80..96) preconditioned via block Schur complement in Python",
        "edit_file": "precond.py",
        "starter_files": {"precond.py": py_saddle_id, "driver.py": _PY_GMRES_SADDLE_DRIVER},
        "gold_files": {"precond.py": py_saddle_schur},
        "neg_files": {"precond.py": py_saddle_neg},
        "locked_driver": {"driver.py": _PY_GMRES_SADDLE_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"rows": r3a, "b": b3a, "tol": 1e-6, "max_iters": 120, "meta": {"n_u": 60, "n_p": 20}}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"rows": r3b, "b": b3b, "tol": 1e-6, "max_iters": 120, "meta": {"n_u": 72, "n_p": 24}}, {"rel_residual": 0.0})],
    })

    # 4. C++ Box-Constrained QP Diagonal Equilibration + Warm-Start (n=96..128, kappa~1e4)
    cpp_box_id = (
        "#pragma once\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> diag_scale(const std::vector<std::vector<std::pair<int,double>>>& rows) {\n"
        "    return std::vector<double>(rows.size(), 1.0);\n}\n"
        "inline std::vector<double> warm_start_box(const std::vector<std::vector<std::pair<int,double>>>& rows,\n"
        "    const std::vector<double>& b, const std::vector<double>& lo, const std::vector<double>& hi) {\n"
        "    (void)rows; (void)lo; (void)hi;\n    return std::vector<double>(b.size(), 0.0);\n}\n"
    )
    cpp_box_gold = (
        "#pragma once\n#include <algorithm>\n#include <cmath>\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> diag_scale(const std::vector<std::vector<std::pair<int,double>>>& rows) {\n"
        "    int n = (int)rows.size();\n    std::vector<double> d(n, 1.0);\n"
        "    for (int i = 0; i < n; ++i) for (const auto& kv : rows[i]) if (kv.first == i) { d[i] = std::max(kv.second, 1e-12); break; }\n"
        "    return d;\n}\n"
        "inline std::vector<double> warm_start_box(const std::vector<std::vector<std::pair<int,double>>>& rows,\n"
        "    const std::vector<double>& b, const std::vector<double>& lo, const std::vector<double>& hi) {\n"
        "    int n = (int)rows.size();\n    auto d = diag_scale(rows);\n    std::vector<double> x(n, 0.0);\n"
        "    for (int i = 0; i < n; ++i) x[i] = std::clamp(b[i] / d[i], lo[i], hi[i]);\n"
        "    // 4 sweeps of projected Gauss-Seidel warm-start\n"
        "    for (int sw = 0; sw < 4; ++sw) {\n"
        "        for (int i = 0; i < n; ++i) {\n"
        "            double s = b[i];\n"
        "            for (const auto& kv : rows[i]) if (kv.first != i) s -= kv.second * x[kv.first];\n"
        "            x[i] = std::clamp(s / d[i], lo[i], hi[i]);\n"
        "        }\n    }\n    return x;\n}\n"
    )
    cpp_box_neg = (
        "#pragma once\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> diag_scale(const std::vector<std::vector<std::pair<int,double>>>& rows) { return std::vector<double>(rows.size(), -1.0); }\n"
        "inline std::vector<double> warm_start_box(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& b, const std::vector<double>& lo, const std::vector<double>& hi) { (void)rows; (void)lo; (void)hi; return std::vector<double>(b.size(), 0.0); }\n"
    )
    r4a, b4a, lo4a, hi4a = _make_box_qp_system(96, 200.0)
    r4b, b4b, lo4b, hi4b = _make_box_qp_system(128, 300.0)
    specs.append({
        "name": "w2_box_qp_pgd_cpp", "subtrack": "box_qp_warmstart_cpp", "lang": "cpp",
        "desc": "ill-conditioned box-constrained QP (n=96..128) with diagonal Hessian equilibration and projected Gauss-Seidel warm-start in C++",
        "edit_file": "precond.hpp",
        "starter_files": {"precond.hpp": cpp_box_id, "main.cpp": _CPP_BOX_QP_DRIVER},
        "gold_files": {"precond.hpp": cpp_box_gold},
        "neg_files": {"precond.hpp": cpp_box_neg},
        "locked_driver": {"main.cpp": _CPP_BOX_QP_DRIVER},
        "target_contract": _contract_cpp("main.cpp"),
        "pub_cases": [_make_text_case(_rows_to_boxqp_stdin(r4a, b4a, lo4a, hi4a, 1e-6, 900), {"rel_residual": 0.0})],
        "priv_cases": [_make_text_case(_rows_to_boxqp_stdin(r4b, b4b, lo4b, hi4b, 1e-6, 900), {"rel_residual": 0.0})],
    })

    # 5. C++ 2D Linear Elasticity Coupled 2x2-Block SPD (n=128..160)
    cpp_blk2_gold = (
        "#pragma once\n#include <cmath>\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> warm_start(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& b) {\n"
        "    return std::vector<double>(b.size(), 0.0);\n}\n"
        "inline std::vector<double> apply_precond(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& r) {\n"
        "    int n = (int)rows.size();\n    int nb = n / 2;\n"
        "    std::vector<double> a00(nb, 1.0), a01(nb, 0.0), a11(nb, 1.0);\n"
        "    for (int k = 0; k < nb; ++k) {\n"
        "        for (const auto& kv : rows[2*k]) {\n"
        "            if (kv.first == 2*k) a00[k] = kv.second;\n"
        "            else if (kv.first == 2*k+1) a01[k] = kv.second;\n"
        "        }\n"
        "        for (const auto& kv : rows[2*k+1]) if (kv.first == 2*k+1) a11[k] = kv.second;\n"
        "    }\n"
        "    auto solve2 = [&](int k, double rhs0, double rhs1, double& x0, double& x1) {\n"
        "        double det = a00[k] * a11[k] - a01[k] * a01[k];\n"
        "        if (std::fabs(det) < 1e-18) { x0 = rhs0; x1 = rhs1; return; }\n"
        "        x0 = (a11[k] * rhs0 - a01[k] * rhs1) / det;\n"
        "        x1 = (-a01[k] * rhs0 + a00[k] * rhs1) / det;\n"
        "    };\n"
        "    // Block-2x2 symmetric Gauss-Seidel (block SSOR, omega=1.0)\n"
        "    std::vector<double> y(n, 0.0), z(n, 0.0);\n"
        "    for (int k = 0; k < nb; ++k) {\n"
        "        double s0 = r[2*k], s1 = r[2*k+1];\n"
        "        for (const auto& kv : rows[2*k]) if (kv.first < 2*k) s0 -= kv.second * y[kv.first];\n"
        "        for (const auto& kv : rows[2*k+1]) if (kv.first < 2*k) s1 -= kv.second * y[kv.first];\n"
        "        solve2(k, s0, s1, y[2*k], y[2*k+1]);\n"
        "    }\n"
        "    for (int k = nb - 1; k >= 0; --k) {\n"
        "        double s0 = a00[k] * y[2*k] + a01[k] * y[2*k+1];\n"
        "        double s1 = a01[k] * y[2*k] + a11[k] * y[2*k+1];\n"
        "        for (const auto& kv : rows[2*k]) if (kv.first > 2*k+1) s0 -= kv.second * z[kv.first];\n"
        "        for (const auto& kv : rows[2*k+1]) if (kv.first > 2*k+1) s1 -= kv.second * z[kv.first];\n"
        "        solve2(k, s0, s1, z[2*k], z[2*k+1]);\n"
        "    }\n"
        "    return z;\n}\n"
    )
    r5a, b5a = _make_elastic2d_block_spd(64, 500.0)
    r5b, b5b = _make_elastic2d_block_spd(80, 900.0)
    specs.append({
        "name": "w2_fem_elastic2d_pcg_cpp", "subtrack": "pcg_block2x2_cpp", "lang": "cpp",
        "desc": "2D coupled linear elasticity 2x2-block SPD stiffness matrix (n=128..160) solved via 2x2-block symmetric Gauss-Seidel PCG in C++",
        "edit_file": "precond.hpp",
        "starter_files": {"precond.hpp": cpp_id_precond, "main.cpp": _CPP_SPARSE_PCG_DRIVER},
        "gold_files": {"precond.hpp": cpp_blk2_gold},
        "neg_files": {"precond.hpp": cpp_neg_precond},
        "locked_driver": {"main.cpp": _CPP_SPARSE_PCG_DRIVER},
        "target_contract": _contract_cpp("main.cpp"),
        "pub_cases": [_make_text_case(_rows_to_cpp_stdin(r5a, b5a, 1e-6, 700), {"rel_residual": 0.0})],
        "priv_cases": [_make_text_case(_rows_to_cpp_stdin(r5b, b5b, 1e-6, 800), {"rel_residual": 0.0})],
    })

    # 6. C 2D Convection-Diffusion BiCGSTAB with Gauss-Seidel/SSOR Preconditioner (n=121..144)
    r6a, b6a = _make_convdiff2d(11, 11, 24.0, 250.0)
    r6b, b6b = _make_convdiff2d(12, 12, 30.0, 400.0)
    specs.append({
        "name": "w2_convdiff2d_bicgstab_c", "subtrack": "bicgstab_2d_c", "lang": "c",
        "desc": "2D nonsymmetric convection-diffusion PDE (n=121..144, high Peclet & contrast) solved via preconditioned BiCGSTAB in C",
        "edit_file": "precond.c",
        "starter_files": {"precond.c": c_id_precond, "main.c": _C_SPARSE_SOLVER_DRIVER},
        "gold_files": {"precond.c": c_ssor_precond},
        "neg_files": {"precond.c": c_neg_precond},
        "locked_driver": {"main.c": _C_SPARSE_SOLVER_DRIVER},
        "target_contract": _contract_c("main.c", ["precond.c"]),
        "pub_cases": [_make_text_case(_rows_to_csr_stdin(1, r6a, b6a, 1e-6, 500), {"rel_residual": 0.0})],
        "priv_cases": [_make_text_case(_rows_to_csr_stdin(1, r6b, b6b, 1e-6, 600), {"rel_residual": 0.0})],
    })

    # 7. Go Multiscale 1D Heterogeneous Diffusion Tridiagonal PCG (n=224..256, kappa~1e6)
    go_id_precond = (
        "package main\n\n"
        "func ApplyPrecond(rows [][]Entry, r []float64) []float64 {\n"
        "\treturn append([]float64(nil), r...)\n}\n"
    )
    go_thomas_precond = (
        "package main\n\nimport \"math\"\n\n"
        "func ApplyPrecond(rows [][]Entry, r []float64) []float64 {\n"
        "\tn := len(r)\n"
        "\td := make([]float64, n)\n"
        "\tsub := make([]float64, n)\n"
        "\tsup := make([]float64, n)\n"
        "\tfor i, row := range rows {\n"
        "\t\tfor _, e := range row {\n"
        "\t\t\tif e.J == i { d[i] = e.V } else if e.J == i-1 { sub[i] = e.V } else if e.J == i+1 { sup[i] = e.V }\n"
        "\t\t}\n"
        "\t}\n"
        "\t// Exact Thomas tridiagonal factorization for tridiagonal SPD preconditioner\n"
        "\tc := make([]float64, n)\n"
        "\ty := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tdenom := d[i]\n"
        "\t\trhs := r[i]\n"
        "\t\tif i > 0 {\n"
        "\t\t\tdenom -= sub[i] * c[i-1]\n"
        "\t\t\trhs -= sub[i] * y[i-1]\n"
        "\t\t}\n"
        "\t\tif math.Abs(denom) < 1e-18 { denom = 1e-18 }\n"
        "\t\tc[i] = sup[i] / denom\n"
        "\t\ty[i] = rhs / denom\n"
        "\t}\n"
        "\tz := make([]float64, n)\n"
        "\tz[n-1] = y[n-1]\n"
        "\tfor i := n - 2; i >= 0; i-- {\n"
        "\t\tz[i] = y[i] - c[i]*z[i+1]\n"
        "\t}\n"
        "\treturn z\n}\n"
    )
    go_neg_precond = (
        "package main\n\n"
        "func ApplyPrecond(rows [][]Entry, r []float64) []float64 { return make([]float64, len(r)) }\n"
    )
    r7a, b7a = _make_tridiag_multiscale(200, 1e4)
    r7b, b7b = _make_tridiag_multiscale(256, 2e4)
    specs.append({
        "name": "w2_tridiag_multiscale_pcg_go", "subtrack": "pcg_thomas_go", "lang": "go",
        "desc": "multiscale heterogeneous 1D diffusion system (n=200..256, kappa~1e6) preconditioned via exact Thomas tridiagonal solver in Go",
        "edit_file": "precond.go",
        "starter_files": {"precond.go": go_id_precond, "main.go": _GO_W2_SOLVER_DRIVER},
        "gold_files": {"precond.go": go_thomas_precond},
        "neg_files": {"precond.go": go_neg_precond},
        "locked_driver": {"main.go": _GO_W2_SOLVER_DRIVER},
        "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"solver": "pcg", "rows": _rows_to_go_entries(r7a), "b": b7a, "tol": 1e-6, "max_iters": 700}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "pcg", "rows": _rows_to_go_entries(r7b), "b": b7b, "tol": 1e-6, "max_iters": 800}, {"rel_residual": 0.0})],
    })

    # 8. JS Banded Matern Covariance Ridge System (n=96..120, bw=4)
    js_id_precond = "'use strict';\nfunction applyPrecond(rows, r) { return r.slice(); }\nmodule.exports = { applyPrecond };\n"
    js_ssor_precond = (
        "'use strict';\n"
        "function applyPrecond(rows, r) {\n"
        "  const n = r.length, omega = 1.35;\n"
        "  const diag = new Array(n).fill(1.0);\n"
        "  for (let i = 0; i < n; i++) for (const [j, v] of rows[i]) if (j === i) { diag[i] = v; break; }\n"
        "  const y = new Array(n).fill(0.0);\n"
        "  for (let i = 0; i < n; i++) {\n"
        "    let s = r[i];\n"
        "    for (const [j, v] of rows[i]) if (j < i) s -= omega * v * y[j];\n"
        "    y[i] = Math.abs(diag[i]) > 1e-18 ? s / diag[i] : s;\n"
        "  }\n"
        "  const z = new Array(n).fill(0.0);\n"
        "  for (let i = n - 1; i >= 0; i--) {\n"
        "    let s = y[i] * diag[i];\n"
        "    for (const [j, v] of rows[i]) if (j > i) s -= omega * v * z[j];\n"
        "    z[i] = Math.abs(diag[i]) > 1e-18 ? s / diag[i] : s;\n"
        "  }\n"
        "  return z;\n}\nmodule.exports = { applyPrecond };\n"
    )
    js_neg_precond = "'use strict';\nfunction applyPrecond(rows, r) { return new Array(r.length).fill(0.0); }\nmodule.exports = { applyPrecond };\n"
    r8a, b8a = _make_banded_matern(96, 4, 500.0)
    r8b, b8b = _make_banded_matern(120, 4, 900.0)
    specs.append({
        "name": "w2_matern_banded_pcg_js", "subtrack": "pcg_matern_js", "lang": "javascript",
        "desc": "banded Matern covariance SPD ridge system (n=96..120, bw=4, high contrast) solved via SSOR-PCG in JavaScript",
        "edit_file": "precond.js",
        "starter_files": {"precond.js": js_id_precond, "driver.js": _JS_W2_PCG_DRIVER},
        "gold_files": {"precond.js": js_ssor_precond},
        "neg_files": {"precond.js": js_neg_precond},
        "locked_driver": {"driver.js": _JS_W2_PCG_DRIVER},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"rows": r8a, "b": b8a, "tol": 1e-6, "max_iters": 700}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"rows": r8b, "b": b8b, "tol": 1e-6, "max_iters": 800}, {"rel_residual": 0.0})],
    })

    # 9. Python Nonsymmetric Oseen Advection-Reaction Sparse ILU(0) Right-GMRES (n=72..96)
    py_ilu_gold = (
        "def apply_precond(rows, r, meta):\n"
        "    n = len(rows)\n"
        "    # Sparse ILU(0) factorization on sparsity pattern of A\n"
        "    lu = [dict(row) for row in rows]\n"
        "    for i in range(n):\n"
        "        row_i = lu[i]\n"
        "        for k in sorted(j for j in row_i if j < i):\n"
        "            akk = lu[k].get(k, 1.0)\n"
        "            if abs(akk) < 1e-14:\n"
        "                continue\n"
        "            lik = row_i[k] / akk\n"
        "            row_i[k] = lik\n"
        "            for j, ukj in lu[k].items():\n"
        "                if j > k and j in row_i:\n"
        "                    row_i[j] -= lik * ukj\n"
        "    y = list(r)\n"
        "    for i in range(n):\n"
        "        s = y[i]\n"
        "        for j, v in lu[i].items():\n"
        "            if j < i:\n"
        "                s -= v * y[j]\n"
        "        y[i] = s\n"
        "    z = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        s = y[i]\n"
        "        diag = lu[i].get(i, 1.0)\n"
        "        for j, v in lu[i].items():\n"
        "            if j > i:\n"
        "                s -= v * z[j]\n"
        "        z[i] = s / diag if abs(diag) > 1e-14 else s\n"
        "    return z\n"
    )
    r9a, b9a = _make_oseen_nonsym(72, 800.0, 2.5)
    r9b, b9b = _make_oseen_nonsym(96, 1200.0, 3.0)
    specs.append({
        "name": "w2_oseen_ilu0_gmres_py", "subtrack": "gmres_ilu0_py", "lang": "python",
        "desc": "nonsymmetric Oseen advection-reaction sparse system (n=72..96) solved via sparse ILU(0) right-preconditioned GMRES in Python",
        "edit_file": "precond.py",
        "starter_files": {"precond.py": py_saddle_id, "driver.py": _PY_GMRES_SADDLE_DRIVER},
        "gold_files": {"precond.py": py_ilu_gold},
        "neg_files": {"precond.py": py_saddle_neg},
        "locked_driver": {"driver.py": _PY_GMRES_SADDLE_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"rows": r9a, "b": b9a, "tol": 1e-6, "max_iters": 120, "meta": {}}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"rows": r9b, "b": b9b, "tol": 1e-6, "max_iters": 120, "meta": {}}, {"rel_residual": 0.0})],
    })

    # 10. C++ 4th-Order Clamped Biharmonic Plate Pentadiagonal Banded Cholesky PCG (n=128..160, kappa~1e6)
    cpp_penta_chol = (
        "#pragma once\n#include <cmath>\n#include <utility>\n#include <vector>\n"
        "inline std::vector<double> warm_start(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& b) {\n"
        "    (void)rows; return std::vector<double>(b.size(), 0.0);\n}\n"
        "inline std::vector<double> apply_precond(const std::vector<std::vector<std::pair<int,double>>>& rows, const std::vector<double>& r) {\n"
        "    int n = (int)rows.size();\n"
        "    // Exact pentadiagonal banded Cholesky (bandwidth=2) L L^T = A\n"
        "    std::vector<double> a0(n, 1.0), a1(n, 0.0), a2(n, 0.0);\n"
        "    for (int i = 0; i < n; ++i) for (const auto& kv : rows[i]) {\n"
        "        if (kv.first == i) a0[i] = kv.second;\n"
        "        else if (kv.first == i - 1) a1[i] = kv.second;\n"
        "        else if (kv.first == i - 2) a2[i] = kv.second;\n"
        "    }\n"
        "    std::vector<double> l0(n, 1.0), l1(n, 0.0), l2(n, 0.0);\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        if (i >= 2) l2[i] = a2[i] / l0[i - 2];\n"
        "        if (i >= 1) l1[i] = (a1[i] - (i >= 2 ? l2[i] * l1[i - 1] : 0.0)) / l0[i - 1];\n"
        "        double d = a0[i] - (i >= 1 ? l1[i] * l1[i] : 0.0) - (i >= 2 ? l2[i] * l2[i] : 0.0);\n"
        "        l0[i] = std::sqrt(d > 1e-14 ? d : 1e-14);\n"
        "    }\n"
        "    std::vector<double> y(n, 0.0), z(n, 0.0);\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double s = r[i];\n"
        "        if (i >= 1) s -= l1[i] * y[i - 1];\n"
        "        if (i >= 2) s -= l2[i] * y[i - 2];\n"
        "        y[i] = s / l0[i];\n"
        "    }\n"
        "    for (int i = n - 1; i >= 0; --i) {\n"
        "        double s = y[i];\n"
        "        if (i + 1 < n) s -= l1[i + 1] * z[i + 1];\n"
        "        if (i + 2 < n) s -= l2[i + 2] * z[i + 2];\n"
        "        z[i] = s / l0[i];\n"
        "    }\n"
        "    return z;\n}\n"
    )
    r10a, b10a = _make_pentadiag_biharmonic(128, 120.0)
    r10b, b10b = _make_pentadiag_biharmonic(160, 200.0)
    specs.append({
        "name": "w2_pentadiag_plate_pcg_cpp", "subtrack": "pcg_pentachol_cpp", "lang": "cpp",
        "desc": "4th-order clamped biharmonic plate pentadiagonal SPD system (n=128..160, kappa~1e6) preconditioned via banded Cholesky in C++",
        "edit_file": "precond.hpp",
        "starter_files": {"precond.hpp": cpp_id_precond, "main.cpp": _CPP_SPARSE_PCG_DRIVER},
        "gold_files": {"precond.hpp": cpp_penta_chol},
        "neg_files": {"precond.hpp": cpp_neg_precond},
        "locked_driver": {"main.cpp": _CPP_SPARSE_PCG_DRIVER},
        "target_contract": _contract_cpp("main.cpp"),
        "pub_cases": [_make_text_case(_rows_to_cpp_stdin(r10a, b10a, 1e-6, 700), {"rel_residual": 0.0})],
        "priv_cases": [_make_text_case(_rows_to_cpp_stdin(r10b, b10b, 1e-6, 800), {"rel_residual": 0.0})],
    })

    # 11. Go Nonsymmetric Advection-Diffusion Sparse BiCGSTAB with SSOR Preconditioner (n=128..160)
    go_ssor_precond = (
        "package main\n\nimport \"math\"\n\n"
        "func ApplyPrecond(rows [][]Entry, r []float64) []float64 {\n"
        "\tn := len(r)\n"
        "\tomega := 1.25\n"
        "\tdiag := make([]float64, n)\n"
        "\tfor i, row := range rows {\n"
        "\t\tdiag[i] = 1.0\n"
        "\t\tfor _, e := range row { if e.J == i { diag[i] = e.V; break } }\n"
        "\t}\n"
        "\ty := make([]float64, n)\n"
        "\tfor i, row := range rows {\n"
        "\t\ts := r[i]\n"
        "\t\tfor _, e := range row { if e.J < i { s -= omega * e.V * y[e.J] } }\n"
        "\t\tif math.Abs(diag[i]) > 1e-18 { y[i] = s / diag[i] } else { y[i] = s }\n"
        "\t}\n"
        "\tz := make([]float64, n)\n"
        "\tfor i := n - 1; i >= 0; i-- {\n"
        "\t\ts := y[i] * diag[i]\n"
        "\t\tfor _, e := range rows[i] { if e.J > i { s -= omega * e.V * z[e.J] } }\n"
        "\t\tif math.Abs(diag[i]) > 1e-18 { z[i] = s / diag[i] } else { z[i] = s }\n"
        "\t}\n"
        "\treturn z\n}\n"
    )
    r11a, b11a = _make_oseen_nonsym(128, 600.0, 2.2)
    r11b, b11b = _make_oseen_nonsym(160, 1000.0, 2.5)
    specs.append({
        "name": "w2_advect_ssor_bicgstab_go", "subtrack": "bicgstab_ssor_go", "lang": "go",
        "desc": "nonsymmetric sparse advection-diffusion linear system (n=128..160) solved via SSOR-preconditioned BiCGSTAB in Go",
        "edit_file": "precond.go",
        "starter_files": {"precond.go": go_id_precond, "main.go": _GO_W2_SOLVER_DRIVER},
        "gold_files": {"precond.go": go_ssor_precond},
        "neg_files": {"precond.go": go_neg_precond},
        "locked_driver": {"main.go": _GO_W2_SOLVER_DRIVER},
        "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"solver": "bicgstab", "rows": _rows_to_go_entries(r11a), "b": b11a, "tol": 1e-6, "max_iters": 500}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "bicgstab", "rows": _rows_to_go_entries(r11b), "b": b11b, "tol": 1e-6, "max_iters": 600}, {"rel_residual": 0.0})],
    })

    # 12. JS Weighted Small-World Graph Laplacian PCG (n=100..144)
    r12a, b12a = _make_graph_smallworld_lap(10, 400.0)
    r12b, b12b = _make_graph_smallworld_lap(12, 600.0)
    specs.append({
        "name": "w2_graph_smallworld_pcg_js", "subtrack": "pcg_graph_js", "lang": "javascript",
        "desc": "weighted 2D lattice + small-world chord graph Laplacian (n=100..144) solved via SSOR-PCG in JavaScript",
        "edit_file": "precond.js",
        "starter_files": {"precond.js": js_id_precond, "driver.js": _JS_W2_PCG_DRIVER},
        "gold_files": {"precond.js": js_ssor_precond},
        "neg_files": {"precond.js": js_neg_precond},
        "locked_driver": {"driver.js": _JS_W2_PCG_DRIVER},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"rows": r12a, "b": b12a, "tol": 1e-6, "max_iters": 700}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"rows": r12b, "b": b12b, "tol": 1e-6, "max_iters": 800}, {"rel_residual": 0.0})],
    })

    # 13. C Coupled Thermal-Structural Block-Tridiagonal SPD PCG (n=144..180)
    r13a, b13a = _make_elastic2d_block_spd(72, 600.0)
    r13b, b13b = _make_elastic2d_block_spd(90, 900.0)
    specs.append({
        "name": "w2_thermal_struct_pcg_c", "subtrack": "pcg_thermal_c", "lang": "c",
        "desc": "coupled thermal-structural block-tridiagonal SPD stiffness matrix (n=144..180) solved via SSOR-PCG in C",
        "edit_file": "precond.c",
        "starter_files": {"precond.c": c_id_precond, "main.c": _C_SPARSE_SOLVER_DRIVER},
        "gold_files": {"precond.c": c_ssor_precond},
        "neg_files": {"precond.c": c_neg_precond},
        "locked_driver": {"main.c": _C_SPARSE_SOLVER_DRIVER},
        "target_contract": _contract_c("main.c", ["precond.c"]),
        "pub_cases": [_make_text_case(_rows_to_csr_stdin(0, r13a, b13a, 1e-6, 700), {"rel_residual": 0.0})],
        "priv_cases": [_make_text_case(_rows_to_csr_stdin(0, r13b, b13b, 1e-6, 800), {"rel_residual": 0.0})],
    })

    return specs


def mine_track1_preconditioner_warmstart(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t1_solvers", []) + pools.get("t5_kernels_pseudo", []) + pools.get("t4_autodiff_opt_kin", []),
        used_repos,
    )
    slug_idx = 0

    for spec in [s for s in _track1_specs() if s["name"] not in done_specs]:
        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                all_cases = spec["pub_cases"] + spec["priv_cases"]
                base_m = measure_driver_metrics_live(
                    spec["starter_files"], spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                gold_cand = {**spec["starter_files"], **spec["gold_files"]}
                gold_m = measure_driver_metrics_live(
                    gold_cand, spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                b_iters = round(sum(float(m["iters"]) for m in base_m) / len(base_m), 2)
                g_iters = round(sum(float(m["iters"]) for m in gold_m) / len(gold_m), 2)
                g_res = max(float(m["rel_residual"]) for m in gold_m)
                ratio = b_iters / max(g_iters, 1.0)
                if g_res > 1e-6 or ratio < 3.0:
                    raise RuntimeError(f"{spec['name']}: weak precond b={b_iters} g={g_iters} ratio={ratio:.2f}x res={g_res:.2e}")

                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"solver/{spec['edit_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"solver/{dn}"] = dc

                    tid = f"s8aw2-t1-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"src://solver/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 120},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK1_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "preconditioner_warmstart",
                    "engine_family": f"numerical_precond_w2_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-2 Preconditioner / Warm-Start Optimization on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Optimize `dst://{spec['edit_file']}` for a {spec['desc']}.\n"
                        f"The unpreconditioned baseline requires ~{b_iters:.0f} iterations (`rel_residual <= 1e-6`).\n"
                        f"Implement a stronger preconditioner / warm-start cutting iteration count by >= 3x "
                        f"(continuous accuracy-gated reward in `[0.0, 1.5]` based on `1 - iters / baseline_iters`).\n"
                        f"Run `repo.run_test` to inspect the baseline `log10(residual) vs iter` curve, read `dst://{spec['edit_file']}` and `src://solver/`, "
                        f"write the improved preconditioner via `<write_file>`, re-verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "preconditioner_warmstart",
                            "target_tol": 1e-6,
                            "baseline_iters": b_iters,
                            "locked_driver": spec["locked_driver"],
                            "driver_contract": spec["target_contract"],
                        },
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                gold_plan = [
                    {"thinking": f"Inspect `{slug}` layout via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` to observe the slow baseline residual convergence curve.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the locked driver, and upstream `{slug}` files.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"The residual curve stalls due to high condition number (~{b_iters:.0f} baseline iters). Implement a structure-aware preconditioner in `dst://{spec['edit_file']}`.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Re-run `repo.run_test` to inspect the accelerated residual curve and confirm >= 3x iteration reduction with `rel_residual <= 1e-6`.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Convergence accelerated cleanly past target tolerance with high continuous optimization bonus. Submit.", "submit": f"Implemented preconditioner in `dst://{spec['edit_file']}` for `{slug}`, cutting iterations from ~{b_iters:.0f} to ~{g_iters:.0f} ({ratio:.1f}x speedup) at rel_residual <= 1e-6."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: return zero vector preconditioner (fast garbage).", "write_files": {f"dst://{spec['edit_file']}": spec["neg_files"][spec["edit_file"]]}},
                    {"thinking": "Submit zero-preconditioner negative control.", "submit": "Negative control zero preconditioner."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T1 {len(records):2d}/13] {tid} ({spec['lang']} / {oss_lang}, {b_iters:.0f}->{g_iters:.0f} iters, {ratio:.1f}x)", flush=True)
                break
            except Exception as exc:
                print(f"  [T1 SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 2 — Harder 2D PDE / Stiff ODE / Multi-Channel DSP Visual-Residual Debug
#           (13 tasks: 4 C++, 3 C, 2 Go, 2 Python, 2 JS -> 10 train / 3 dev)
# =============================================================================

def _track2_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. C++ 2D Advection-Diffusion (Peclet instability with central diff + coarse dt -> upwind + CFL substeps)
    t2_1_starter = r"""#include <vector>
std::vector<double> solve_advdiff2d(int nx, int ny, double vx, double vy, double nu, double t_end, int n_steps, const std::vector<double>& u0) {
    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);
    double dt = t_end / n_steps;
    std::vector<double> u = u0, un(nx * ny, 0.0);
    for (int s = 0; s < n_steps; ++s) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                int id = j * nx + i;
                double dux = (u[id + 1] - u[id - 1]) / (2.0 * dx);
                double duy = (u[id + nx] - u[id - nx]) / (2.0 * dy);
                double lap = (u[id + 1] - 2.0 * u[id] + u[id - 1]) / (dx * dx) + (u[id + nx] - 2.0 * u[id] + u[id - nx]) / (dy * dy);
                un[id] = u[id] + dt * (-vx * dux - vy * duy + nu * lap);
            }
        }
        u.swap(un);
    }
    return u;
}
"""
    t2_1_gold = r"""#include <algorithm>
#include <cmath>
#include <vector>
std::vector<double> solve_advdiff2d(int nx, int ny, double vx, double vy, double nu, double t_end, int n_steps, const std::vector<double>& u0) {
    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);
    double dt_max = 0.15 / (std::fabs(vx) / dx + std::fabs(vy) / dy + 2.0 * nu * (1.0 / (dx * dx) + 1.0 / (dy * dy)));
    int total_steps = std::max(200, std::max(n_steps, (int)std::ceil(t_end / dt_max)));
    double dt = t_end / total_steps;
    std::vector<double> u = u0, un(nx * ny, 0.0);
    for (int s = 0; s < total_steps; ++s) {
        std::fill(un.begin(), un.end(), 0.0);
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                int id = j * nx + i;
                double dux = (vx >= 0.0) ? (u[id] - u[id - 1]) / dx : (u[id + 1] - u[id]) / dx;
                double duy = (vy >= 0.0) ? (u[id] - u[id - nx]) / dy : (u[id + nx] - u[id]) / dy;
                double lap = (u[id + 1] - 2.0 * u[id] + u[id - 1]) / (dx * dx) + (u[id + nx] - 2.0 * u[id] + u[id - nx]) / (dy * dy);
                un[id] = u[id] + dt * (-vx * dux - vy * duy + nu * lap);
            }
        }
        u.swap(un);
    }
    return u;
}
"""
    t2_1_drv = r"""#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> solve_advdiff2d(int nx, int ny, double vx, double vy, double nu, double t_end, int n_steps, const std::vector<double>& u0);
static std::vector<double> ref_solve(int nx, int ny, double vx, double vy, double nu, double t_end, const std::vector<double>& u0) {
    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);
    double dt_max = 0.15 / (std::fabs(vx) / dx + std::fabs(vy) / dy + 2.0 * nu * (1.0 / (dx * dx) + 1.0 / (dy * dy)));
    int steps = std::max(200, (int)std::ceil(t_end / dt_max));
    double dt = t_end / steps;
    std::vector<double> u = u0, un(nx * ny, 0.0);
    for (int s = 0; s < steps; ++s) {
        std::fill(un.begin(), un.end(), 0.0);
        for (int j = 1; j < ny - 1; ++j) for (int i = 1; i < nx - 1; ++i) {
            int id = j * nx + i;
            double dux = (vx >= 0.0) ? (u[id] - u[id - 1]) / dx : (u[id + 1] - u[id]) / dx;
            double duy = (vy >= 0.0) ? (u[id] - u[id - nx]) / dy : (u[id + nx] - u[id]) / dy;
            double lap = (u[id + 1] - 2.0 * u[id] + u[id - 1]) / (dx * dx) + (u[id + nx] - 2.0 * u[id] + u[id - nx]) / (dy * dy);
            un[id] = u[id] + dt * (-vx * dux - vy * duy + nu * lap);
        }
        u.swap(un);
    }
    return u;
}
int main() {
    int nx, ny, n_steps; double vx, vy, nu, t_end;
    if (!(std::cin >> nx >> ny >> vx >> vy >> nu >> t_end >> n_steps)) return 2;
    std::vector<double> u0(nx * ny, 0.0);
    for (int j = 1; j < ny - 1; ++j) for (int i = 1; i < nx - 1; ++i) {
        double x = (double)i / (nx - 1), y = (double)j / (ny - 1);
        u0[j * nx + i] = std::exp(-30.0 * ((x - 0.3) * (x - 0.3) + (y - 0.35) * (y - 0.35)));
    }
    auto got = solve_advdiff2d(nx, ny, vx, vy, nu, t_end, n_steps, u0);
    auto ref = ref_solve(nx, ny, vx, vy, nu, t_end, u0);
    double e2 = 0.0, r2 = 0.0;
    std::printf("{\"error_grid\": [");
    for (int j = 0; j < ny; ++j) {
        std::printf("%s[", j ? "," : "");
        for (int i = 0; i < nx; ++i) {
            int id = j * nx + i;
            double err = (id < (int)got.size() && std::isfinite(got[id])) ? std::min(1e4, std::fabs(got[id] - ref[id])) : 1e4;
            e2 += err * err; r2 += ref[id] * ref[id];
            std::printf("%s%.5e", i ? "," : "", err);
        }
        std::printf("]");
    }
    double l2 = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    std::printf("], \"residual_curve\": [%.5e, %.5e], \"l2_err\": %.12e}\n", std::max(l2, 1e-15), std::max(l2, 1e-15), l2);
    return 0;
}
"""
    specs.append({
        "name": "w2_pde_advdiff2d_cpp", "subtrack": "pde_advdiff2d_cpp", "lang": "cpp",
        "desc": "2D advection-diffusion solver in C++ suffering CFL & central-difference checkerboard blowup in the 2D error heatmap",
        "edit_file": "solver.cpp", "starter_files": {"solver.cpp": t2_1_starter, "main.cpp": t2_1_drv},
        "gold_files": {"solver.cpp": t2_1_gold}, "neg_files": {"solver.cpp": t2_1_starter},
        "locked_driver": {"main.cpp": t2_1_drv}, "target_contract": _contract_cpp("main.cpp", ["solver.cpp"]),
        "pub_cases": [_make_text_case("16 16 0.8 0.5 0.04 0.25 6\n", {"l2_err": 0.0})],
        "priv_cases": [_make_text_case("18 18 1.0 0.6 0.05 0.20 5\n", {"l2_err": 0.0})],
        "diag_note": "The 2D |error| heatmap shows checkerboard oscillations and boundary blowup because central advection and coarse dt violate the 2D advection-diffusion CFL limit.",
        "tol": 5e-3,
    })

    # 2. C 2D Acoustic Wave Equation (CFL violation & missing 2nd-order Taylor initial step u^1)
    t2_2_starter = r"""#include <math.h>
#include <stdlib.h>
void solve_wave2d(int n, double c, double t_end, int steps, double *u_out) {
    double h = 1.0 / (n - 1), dt = t_end / steps;
    double r2 = (c * dt / h) * (c * dt / h);
    double *u0 = calloc(n * n, sizeof(double));
    double *u1 = calloc(n * n, sizeof(double));
    double *u2 = calloc(n * n, sizeof(double));
    for (int j = 1; j < n - 1; j++) for (int i = 1; i < n - 1; i++) {
        double v = sin(M_PI * i * h) * sin(M_PI * j * h);
        u0[j * n + i] = v; u1[j * n + i] = v;
    }
    for (int s = 1; s < steps; s++) {
        for (int j = 1; j < n - 1; j++) for (int i = 1; i < n - 1; i++) {
            int k = j * n + i;
            u2[k] = 2.0 * u1[k] - u0[k] + r2 * (u1[k - 1] + u1[k + 1] + u1[k - n] + u1[k + n] - 4.0 * u1[k]);
        }
        double *tmp = u0; u0 = u1; u1 = u2; u2 = tmp;
    }
    for (int k = 0; k < n * n; k++) u_out[k] = u1[k];
    free(u0); free(u1); free(u2);
}
"""
    t2_2_gold = r"""#include <math.h>
#include <stdlib.h>
void solve_wave2d(int n, double c, double t_end, int steps, double *u_out) {
    double h = 1.0 / (n - 1);
    double dt_lim = 0.2 * h / (c * sqrt(2.0));
    int nsub = (int)ceil(t_end / dt_lim);
    if (nsub < steps * 8) nsub = steps * 8;
    double dt = t_end / nsub;
    double r2 = (c * dt / h) * (c * dt / h);
    double *u0 = calloc(n * n, sizeof(double));
    double *u1 = calloc(n * n, sizeof(double));
    double *u2 = calloc(n * n, sizeof(double));
    for (int j = 1; j < n - 1; j++) for (int i = 1; i < n - 1; i++)
        u0[j * n + i] = sin(M_PI * i * h) * sin(M_PI * j * h);
    // 2nd-order Taylor initial step u^1 = u^0 + 0.5 * r^2 * Lap(u^0)
    for (int j = 1; j < n - 1; j++) for (int i = 1; i < n - 1; i++) {
        int k = j * n + i;
        u1[k] = u0[k] + 0.5 * r2 * (u0[k - 1] + u0[k + 1] + u0[k - n] + u0[k + n] - 4.0 * u0[k]);
    }
    for (int s = 1; s < nsub; s++) {
        for (int j = 1; j < n - 1; j++) for (int i = 1; i < n - 1; i++) {
            int k = j * n + i;
            u2[k] = 2.0 * u1[k] - u0[k] + r2 * (u1[k - 1] + u1[k + 1] + u1[k - n] + u1[k + n] - 4.0 * u1[k]);
        }
        double *tmp = u0; u0 = u1; u1 = u2; u2 = tmp;
    }
    for (int k = 0; k < n * n; k++) u_out[k] = u1[k];
    free(u0); free(u1); free(u2);
}
"""
    t2_2_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
extern void solve_wave2d(int n, double c, double t_end, int steps, double *u_out);
int main(void) {
    int n, steps; double c, t_end;
    if (scanf("%d %lf %lf %d", &n, &c, &t_end, &steps) != 4) return 2;
    double *u = calloc(n * n, sizeof(double));
    solve_wave2d(n, c, t_end, steps, u);
    double h = 1.0 / (n - 1);
    double s_half = sin(0.5 * M_PI * h);
    double omega = (2.0 * c / h) * sqrt(2.0 * s_half * s_half);
    double e2 = 0.0, r2 = 0.0;
    printf("{\"error_grid\": [");
    for (int j = 0; j < n; j++) {
        printf("%s[", j ? "," : "");
        for (int i = 0; i < n; i++) {
            double ref = sin(M_PI * i * h) * sin(M_PI * j * h) * cos(omega * t_end);
            double v = u[j * n + i];
            double err = isfinite(v) ? fmin(1e4, fabs(v - ref)) : 1e4;
            e2 += err * err; r2 += ref * ref;
            printf("%s%.5e", i ? "," : "", err);
        }
        printf("]");
    }
    double l2 = sqrt(e2) / sqrt(r2 > 1e-24 ? r2 : 1e-24);
    printf("], \"residual_curve\": [%.5e, %.5e], \"l2_err\": %.12e}\n", fmax(l2, 1e-15), fmax(l2, 1e-15), l2);
    free(u);
    return 0;
}
"""
    specs.append({
        "name": "w2_pde_wave2d_c", "subtrack": "pde_wave2d_c", "lang": "c",
        "desc": "2D acoustic wave equation solver in C violating the 2D CFL bound and omitting the 2nd-order Taylor initial step",
        "edit_file": "solver.c", "starter_files": {"solver.c": t2_2_starter, "main.c": t2_2_drv},
        "gold_files": {"solver.c": t2_2_gold}, "neg_files": {"solver.c": t2_2_starter},
        "locked_driver": {"main.c": t2_2_drv}, "target_contract": _contract_c("main.c", ["solver.c"]),
        "pub_cases": [_make_text_case("25 1.0 0.35 6\n", {"l2_err": 0.0})],
        "priv_cases": [_make_text_case("29 1.2 0.40 7\n", {"l2_err": 0.0})],
        "diag_note": "The 2D |error| heatmap explodes exponentially because c*dt/h > 1/sqrt(2) violates 2D wave stability and u^1 omits the 0.5*dt^2*c^2*Lap(u^0) term.",
        "tol": 1e-2,
    })

    # 3. Python 2D Screened Poisson / Helmholtz (-Lap + k^2) u = f (wrong sign on k^2 and dropped h^2)
    t2_3_starter = (
        "def solve_helmholtz2d(n, k2, f):\n"
        "    h = 1.0 / (n - 1)\n"
        "    u = [[0.0] * n for _ in range(n)]\n"
        "    for _ in range(250):\n"
        "        for j in range(1, n - 1):\n"
        "            for i in range(1, n - 1):\n"
        "                u[j][i] = (u[j][i-1] + u[j][i+1] + u[j-1][i] + u[j+1][i] + f[j][i]) / (4.0 - k2)\n"
        "    return u\n"
    )
    t2_3_gold = (
        "def solve_helmholtz2d(n, k2, f):\n"
        "    h = 1.0 / (n - 1)\n"
        "    h2 = h * h\n"
        "    denom = 4.0 + k2 * h2\n"
        "    omega = 1.65\n"
        "    u = [[0.0] * n for _ in range(n)]\n"
        "    for _ in range(450):\n"
        "        for j in range(1, n - 1):\n"
        "            for i in range(1, n - 1):\n"
        "                gs = (u[j][i-1] + u[j][i+1] + u[j-1][i] + u[j+1][i] + h2 * f[j][i]) / denom\n"
        "                u[j][i] += omega * (gs - u[j][i])\n"
        "    return u\n"
    )
    t2_3_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "n, k2 = d['n'], d['k2']; h = 1.0 / (n - 1)\n"
        "ref = [[math.sin(math.pi * i * h) * math.sin(math.pi * j * h) for i in range(n)] for j in range(n)]\n"
        "lam_disc = 2.0 * (2.0 - math.cos(math.pi * h) - math.cos(math.pi * h)) / (h * h)\n"
        "f = [[(lam_disc + k2) * ref[j][i] for i in range(n)] for j in range(n)]\n"
        "got = solver.solve_helmholtz2d(n, k2, f)\n"
        "grid = [[min(1e4, abs(got[j][i] - ref[j][i])) if math.isfinite(got[j][i]) else 1e4 for i in range(n)] for j in range(n)]\n"
        "e2 = sum(e * e for row in grid for e in row)\n"
        "r2 = sum(v * v for row in ref for v in row)\n"
        "l2 = math.sqrt(e2) / math.sqrt(max(r2, 1e-24))\n"
        "print(json.dumps({'l2_err': l2, 'error_grid': grid, 'residual_curve': [max(l2, 1e-15), max(l2, 1e-15)]}))\n"
    )
    specs.append({
        "name": "w2_pde_helmholtz2d_py", "subtrack": "pde_helmholtz2d_py", "lang": "python",
        "desc": "2D screened Poisson / Helmholtz (-Lap + k^2) u = f solver in Python with wrong denominator sign and dropped h^2 scaling",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_3_starter, "driver.py": t2_3_drv},
        "gold_files": {"solver.py": t2_3_gold}, "neg_files": {"solver.py": t2_3_starter},
        "locked_driver": {"driver.py": t2_3_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"n": 17, "k2": 6.0}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"n": 21, "k2": 9.0}, {"l2_err": 0.0})],
        "diag_note": "The 2D |error| heatmap shows massive interior blowup because dividing by (4 - k2) instead of (4 + k2*h^2) and dropping h^2*f destroys diagonal dominance.",
        "tol": 1e-4,
    })

    # 4. C++ Stiff 2-Species Linear-Coupled Chemical Decay ODE (explicit Euler blowup -> implicit trapezoidal/BDF2)
    t2_4_starter = r"""#include <vector>
std::vector<double> solve_stiff_chem(double u0, double v0, double k1, double k2, double t_end, int n) {
    double dt = t_end / n;
    double u = u0, v = v0;
    std::vector<double> out;
    out.push_back(u); out.push_back(v);
    for (int i = 0; i < n; ++i) {
        double un = u + dt * (-k1 * u);
        double vn = v + dt * (k1 * u - k2 * v);
        u = un; v = vn;
        out.push_back(u); out.push_back(v);
    }
    return out;
}
"""
    t2_4_gold = r"""#include <vector>
std::vector<double> solve_stiff_chem(double u0, double v0, double k1, double k2, double t_end, int n) {
    int sub = 64;
    double h = (t_end / n) / sub;
    double u = u0, v = v0;
    std::vector<double> out;
    out.push_back(u); out.push_back(v);
    for (int i = 0; i < n; ++i) {
        for (int s = 0; s < sub; ++s) {
            // A-stable implicit trapezoidal rule on 2x2 lower-triangular stiff system
            double u_next = u * (1.0 - 0.5 * h * k1) / (1.0 + 0.5 * h * k1);
            double rhs_v = v + 0.5 * h * (k1 * (u + u_next) - k2 * v);
            double v_next = rhs_v / (1.0 + 0.5 * h * k2);
            u = u_next; v = v_next;
        }
        out.push_back(u); out.push_back(v);
    }
    return out;
}
"""
    t2_4_drv = r"""#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> solve_stiff_chem(double u0, double v0, double k1, double k2, double t_end, int n);
int main() {
    double u0, v0, k1, k2, t_end; int n;
    if (!(std::cin >> u0 >> v0 >> k1 >> k2 >> t_end >> n)) return 2;
    auto got = solve_stiff_chem(u0, v0, k1, k2, t_end, n);
    double dt = t_end / n, e2 = 0.0, r2 = 0.0;
    std::printf("{\"residual_curve\": [");
    for (int i = 0; i <= n; ++i) {
        double t = i * dt;
        double ur = u0 * std::exp(-k1 * t);
        double vr = v0 * std::exp(-k2 * t) + u0 * (k1 / (k2 - k1)) * (std::exp(-k1 * t) - std::exp(-k2 * t));
        double gu = (2*i < (int)got.size()) ? got[2*i] : 1e6;
        double gv = (2*i+1 < (int)got.size()) ? got[2*i+1] : 1e6;
        double err = (std::isfinite(gu) && std::isfinite(gv)) ? std::min(1e6, std::hypot(gu - ur, gv - vr)) : 1e6;
        e2 += err * err; r2 += ur * ur + vr * vr;
        if (i < 100) std::printf("%s%.6e", i ? "," : "", std::max(err, 1e-15));
    }
    double l2 = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    std::printf("], \"l2_err\": %.12e}\n", l2);
    return 0;
}
"""
    specs.append({
        "name": "w2_ode_stiff_chem_cpp", "subtrack": "ode_stiff_chem_cpp", "lang": "cpp",
        "desc": "stiff 2-species Bateman chemical decay ODE in C++ blowing up under explicit Euler -> implicit trapezoidal rule",
        "edit_file": "solver.cpp", "starter_files": {"solver.cpp": t2_4_starter, "main.cpp": t2_4_drv},
        "gold_files": {"solver.cpp": t2_4_gold}, "neg_files": {"solver.cpp": t2_4_starter},
        "locked_driver": {"main.cpp": t2_4_drv}, "target_contract": _contract_cpp("main.cpp", ["solver.cpp"]),
        "pub_cases": [_make_text_case("2.0 0.5 120.0 3.0 1.0 25\n", {"l2_err": 0.0})],
        "priv_cases": [_make_text_case("3.0 0.2 200.0 2.5 1.2 30\n", {"l2_err": 0.0})],
        "diag_note": "The log10(residual) plot explodes exponentially because dt*k1 > 2 violates explicit Euler stability; A-stable implicit trapezoidal integration tracks both fast and slow modes.",
        "tol": 1e-4,
    })

    # 5. Go Stiff Nonlinear Riccati ODE y' = -lam*(y - sin(t)) + cos(t) (explicit RK2 blowup -> implicit midpoint)
    t2_5_starter = (
        "package main\nimport \"math\"\n"
        "func SolveStiffTrack(y0, lam, tEnd float64, n int) []float64 {\n"
        "\tdt := tEnd / float64(n); y := y0; out := make([]float64, n+1); out[0] = y\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tt := float64(i) * dt\n"
        "\t\tk1 := -lam*(y-math.Sin(t)) + math.Cos(t)\n"
        "\t\tyMid := y + 0.5*dt*k1; tMid := t + 0.5*dt\n"
        "\t\tk2 := -lam*(yMid-math.Sin(tMid)) + math.Cos(tMid)\n"
        "\t\ty = y + dt*k2; out[i+1] = y\n"
        "\t}\n\treturn out\n}\n"
    )
    t2_5_gold = (
        "package main\nimport \"math\"\n"
        "func SolveStiffTrack(y0, lam, tEnd float64, n int) []float64 {\n"
        "\tsub := 32; h := (tEnd / float64(n)) / float64(sub); y := y0\n"
        "\tout := make([]float64, n+1); out[0] = y\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tt0 := float64(i) * (tEnd / float64(n))\n"
        "\t\tfor s := 0; s < sub; s++ {\n"
        "\t\t\ttm := t0 + (float64(s)+0.5)*h\n"
        "\t\t\t// Implicit midpoint: (y1 - y)/h = -lam*(0.5*(y1+y) - sin(tm)) + cos(tm)\n"
        "\t\t\trhs := y*(1.0-0.5*h*lam) + h*(lam*math.Sin(tm)+math.Cos(tm))\n"
        "\t\t\ty = rhs / (1.0 + 0.5*h*lam)\n"
        "\t\t}\n\t\tout[i+1] = y\n\t}\n\treturn out\n}\n"
    )
    t2_5_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n"
        "type Inp struct { Y0, Lam, TEnd float64; N int }\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tgot := SolveStiffTrack(d.Y0, d.Lam, d.TEnd, d.N)\n"
        "\tdt := d.TEnd / float64(d.N); e2, r2 := 0.0, 0.0; curve := make([]float64, 0, d.N+1)\n"
        "\tfor i := 0; i <= d.N; i++ {\n"
        "\t\tt := float64(i) * dt\n"
        "\t\tref := math.Sin(t) + d.Y0*math.Exp(-d.Lam*t)\n"
        "\t\terr := 1e6\n\t\tif i < len(got) && !math.IsNaN(got[i]) && !math.IsInf(got[i], 0) { err = math.Min(1e6, math.Abs(got[i]-ref)) }\n"
        "\t\te2 += err * err; r2 += ref * ref\n\t\tif len(curve) < 100 { curve = append(curve, math.Max(err, 1e-15)) }\n"
        "\t}\n"
        "\tl2 := math.Sqrt(e2) / math.Sqrt(math.Max(r2, 1e-24))\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": l2, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    specs.append({
        "name": "w2_ode_stiff_track_go", "subtrack": "ode_stiff_go", "lang": "go",
        "desc": "stiff Prothero-Robinson tracking ODE in Go suffering explicit RK2 instability -> implicit midpoint rule",
        "edit_file": "solver.go", "starter_files": {"solver.go": t2_5_starter, "main.go": t2_5_drv},
        "gold_files": {"solver.go": t2_5_gold}, "neg_files": {"solver.go": t2_5_starter},
        "locked_driver": {"main.go": t2_5_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"Y0": 1.5, "Lam": 180.0, "TEnd": 2.0, "N": 40}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"Y0": -1.2, "Lam": 260.0, "TEnd": 2.5, "N": 50}, {"l2_err": 0.0})],
        "diag_note": "The log10(residual) curve spikes exponentially on the stiff Prothero-Robinson test equation because dt*lam >> 2 for explicit RK2.",
        "tol": 1e-4,
    })

    # 6. C 2D Anisotropic Diffusion (swapped dx/dy scaling & boundary overwrite)
    t2_6_starter = r"""#include <math.h>
#include <stdlib.h>
void solve_aniso_heat2d(int nx, int ny, double ax, double ay, double t_end, int steps, double *u_out) {
    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1), dt = t_end / steps;
    double *u = calloc(nx * ny, sizeof(double)), *un = calloc(nx * ny, sizeof(double));
    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++)
        u[j * nx + i] = sin(M_PI * i * dx) * sin(M_PI * j * dy);
    for (int s = 0; s < steps; s++) {
        for (int j = 1; j < ny - 1; j++) for (int i = 1; i < nx - 1; i++) {
            int k = j * nx + i;
            double ux = (u[k - 1] - 2.0 * u[k] + u[k + 1]) / (dy * dy);
            double uy = (u[k - nx] - 2.0 * u[k] + u[k + nx]) / (dx * dx);
            un[k] = u[k] + dt * (ay * ux + ax * uy);
        }
        double *t = u; u = un; un = t;
    }
    for (int k = 0; k < nx * ny; k++) u_out[k] = u[k];
    free(u); free(un);
}
"""
    t2_6_gold = r"""#include <math.h>
#include <stdlib.h>
void solve_aniso_heat2d(int nx, int ny, double ax, double ay, double t_end, int steps, double *u_out) {
    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);
    double dt_lim = 0.2 / (ax / (dx * dx) + ay / (dy * dy));
    int nsub = (int)ceil(t_end / dt_lim);
    if (nsub < steps * 8) nsub = steps * 8;
    double dt = t_end / nsub;
    double *u = calloc(nx * ny, sizeof(double)), *un = calloc(nx * ny, sizeof(double));
    for (int j = 1; j < ny - 1; j++) for (int i = 1; i < nx - 1; i++)
        u[j * nx + i] = sin(M_PI * i * dx) * sin(M_PI * j * dy);
    for (int s = 0; s < nsub; s++) {
        for (int k = 0; k < nx * ny; k++) un[k] = 0.0;
        for (int j = 1; j < ny - 1; j++) for (int i = 1; i < nx - 1; i++) {
            int k = j * nx + i;
            double ux = (u[k - 1] - 2.0 * u[k] + u[k + 1]) / (dx * dx);
            double uy = (u[k - nx] - 2.0 * u[k] + u[k + nx]) / (dy * dy);
            un[k] = u[k] + dt * (ax * ux + ay * uy);
        }
        double *t = u; u = un; un = t;
    }
    for (int k = 0; k < nx * ny; k++) u_out[k] = u[k];
    free(u); free(un);
}
"""
    t2_6_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
extern void solve_aniso_heat2d(int nx, int ny, double ax, double ay, double t_end, int steps, double *u_out);
int main(void) {
    int nx, ny, steps; double ax, ay, t_end;
    if (scanf("%d %d %lf %lf %lf %d", &nx, &ny, &ax, &ay, &t_end, &steps) != 6) return 2;
    double *u = calloc(nx * ny, sizeof(double));
    solve_aniso_heat2d(nx, ny, ax, ay, t_end, steps, u);
    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);
    double decay = exp(-(ax + ay) * M_PI * M_PI * t_end);
    double e2 = 0.0, r2 = 0.0;
    printf("{\"error_grid\": [");
    for (int j = 0; j < ny; j++) {
        printf("%s[", j ? "," : "");
        for (int i = 0; i < nx; i++) {
            double ref = sin(M_PI * i * dx) * sin(M_PI * j * dy) * decay;
            double v = u[j * nx + i];
            double err = isfinite(v) ? fmin(1e4, fabs(v - ref)) : 1e4;
            e2 += err * err; r2 += ref * ref;
            printf("%s%.5e", i ? "," : "", err);
        }
        printf("]");
    }
    double l2 = sqrt(e2) / sqrt(r2 > 1e-24 ? r2 : 1e-24);
    printf("], \"residual_curve\": [%.5e, %.5e], \"l2_err\": %.12e}\n", fmax(l2, 1e-15), fmax(l2, 1e-15), l2);
    free(u);
    return 0;
}
"""
    specs.append({
        "name": "w2_pde_aniso_heat2d_c", "subtrack": "pde_aniso_heat2d_c", "lang": "c",
        "desc": "2D anisotropic heat diffusion solver in C with swapped dx/dy spacings, swapped diffusivity axes, and CFL violation",
        "edit_file": "solver.c", "starter_files": {"solver.c": t2_6_starter, "main.c": t2_6_drv},
        "gold_files": {"solver.c": t2_6_gold}, "neg_files": {"solver.c": t2_6_starter},
        "locked_driver": {"main.c": t2_6_drv}, "target_contract": _contract_c("main.c", ["solver.c"]),
        "pub_cases": [_make_text_case("17 25 0.08 0.02 0.15 4\n", {"l2_err": 0.0})],
        "priv_cases": [_make_text_case("21 15 0.03 0.09 0.12 4\n", {"l2_err": 0.0})],
        "diag_note": "The 2D |error| heatmap reveals severe anisotropic instability due to swapped dx/dy divisors and ax/ay diffusivities plus insufficient substepping.",
        "tol": 5e-3,
    })

    # 7. C++ Multi-Channel Windowed-Sinc FIR Lowpass Filter (unnormalized gain + off-by-one phase center)
    t2_7_starter = r"""#include <cmath>
#include <vector>
std::vector<double> fir_lowpass(const std::vector<double>& x, int taps, double fc) {
    const double pi = 3.14159265358979323846;
    std::vector<double> h(taps, 0.0);
    int mid = taps / 2 + 1;
    for (int k = 0; k < taps; ++k) {
        double m = (double)(k - mid);
        double sinc = (std::fabs(m) < 1e-12) ? 2.0 * fc : std::sin(2.0 * pi * fc * m) / (pi * m);
        double win = 0.54 - 0.46 * std::cos(2.0 * pi * k / taps);
        h[k] = sinc * win;
    }
    int n = (int)x.size();
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = 0; k < taps; ++k) {
            int idx = i - k + mid;
            if (idx >= 0 && idx < n) s += h[k] * x[idx];
        }
        y[i] = s;
    }
    return y;
}
"""
    t2_7_gold = r"""#include <cmath>
#include <vector>
std::vector<double> fir_lowpass(const std::vector<double>& x, int taps, double fc) {
    const double pi = 3.14159265358979323846;
    std::vector<double> h(taps, 0.0);
    double mid = 0.5 * (taps - 1);
    double hsum = 0.0;
    for (int k = 0; k < taps; ++k) {
        double m = (double)k - mid;
        double sinc = (std::fabs(m) < 1e-12) ? 2.0 * fc : std::sin(2.0 * pi * fc * m) / (pi * m);
        double win = 0.54 - 0.46 * std::cos(2.0 * pi * k / (taps - 1));
        h[k] = sinc * win;
        hsum += h[k];
    }
    for (int k = 0; k < taps; ++k) h[k] /= hsum;
    int n = (int)x.size(), half = (taps - 1) / 2;
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = 0; k < taps; ++k) {
            int idx = i - k + half;
            if (idx >= 0 && idx < n) s += h[k] * x[idx];
        }
        y[i] = s;
    }
    return y;
}
"""
    t2_7_drv = r"""#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> fir_lowpass(const std::vector<double>& x, int taps, double fc);
int main() {
    int n, taps; double fc, f1, f2;
    if (!(std::cin >> n >> taps >> fc >> f1 >> f2)) return 2;
    const double pi = 3.14159265358979323846;
    std::vector<double> x(n), ref(n);
    for (int i = 0; i < n; ++i) x[i] = std::cos(2.0 * pi * f1 * i) + 0.8 * std::cos(2.0 * pi * f2 * i);
    // Exact reference Hamming windowed-sinc normalized
    std::vector<double> h(taps, 0.0);
    double mid = 0.5 * (taps - 1), hsum = 0.0;
    for (int k = 0; k < taps; ++k) {
        double m = (double)k - mid;
        double sinc = (std::fabs(m) < 1e-12) ? 2.0 * fc : std::sin(2.0 * pi * fc * m) / (pi * m);
        h[k] = sinc * (0.54 - 0.46 * std::cos(2.0 * pi * k / (taps - 1)));
        hsum += h[k];
    }
    for (int k = 0; k < taps; ++k) h[k] /= hsum;
    int half = (taps - 1) / 2;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = 0; k < taps; ++k) { int idx = i - k + half; if (idx >= 0 && idx < n) s += h[k] * x[idx]; }
        ref[i] = s;
    }
    auto got = fir_lowpass(x, taps, fc);
    double e2 = 0.0, r2 = 0.0;
    std::vector<double> curve, spec;
    for (int i = 0; i < n; ++i) {
        double err = (i < (int)got.size() && std::isfinite(got[i])) ? std::fabs(got[i] - ref[i]) : 1e3;
        e2 += err * err; r2 += ref[i] * ref[i];
        if (i < 96) curve.push_back(std::max(err, 1e-15));
    }
    for (int k = 0; k < n / 2; ++k) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; ++i) {
            double ang = -2.0 * pi * k * i / n;
            re += got[i] * std::cos(ang); im += got[i] * std::sin(ang);
        }
        spec.push_back(std::max(std::hypot(re, im), 1e-15));
    }
    double l2 = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    std::printf("{\"l2_err\": %.12e, \"spectrum\": [", l2);
    for (size_t i = 0; i < spec.size(); ++i) std::printf("%s%.5e", i ? "," : "", spec[i]);
    std::printf("], \"residual_curve\": [");
    for (size_t i = 0; i < curve.size(); ++i) std::printf("%s%.5e", i ? "," : "", curve[i]);
    std::printf("]}\n");
    return 0;
}
"""
    specs.append({
        "name": "w2_dsp_windowed_sinc_fir_cpp", "subtrack": "dsp_fir_cpp", "lang": "cpp",
        "desc": "Hamming-windowed sinc FIR lowpass filter in C++ with shifted center tap, unnormalized DC gain, and non-symmetric window denominator",
        "edit_file": "solver.cpp", "starter_files": {"solver.cpp": t2_7_starter, "main.cpp": t2_7_drv},
        "gold_files": {"solver.cpp": t2_7_gold}, "neg_files": {"solver.cpp": t2_7_starter},
        "locked_driver": {"main.cpp": t2_7_drv}, "target_contract": _contract_cpp("main.cpp", ["solver.cpp"]),
        "pub_cases": [_make_text_case("128 31 0.15 0.06 0.35\n", {"l2_err": 0.0})],
        "priv_cases": [_make_text_case("128 35 0.18 0.08 0.38\n", {"l2_err": 0.0})],
        "diag_note": "The spectrum and residual plots expose phase-shift error and DC gain distortion because mid=(taps/2)+1 shifts the filter by 1 sample and sum(h) is not normalized to 1.",
        "tol": 1e-6,
    })

    # 8. JS STFT Hann-Windowed Overlap-Add Reconstruction (missing COLA normalization & wrong hop)
    t2_8_starter = (
        "'use strict';\n"
        "function stftOverlapAdd(x, winLen, hop) {\n"
        "  const n = x.length;\n"
        "  const win = Array.from({ length: winLen }, (_, k) => 0.5 * (1 - Math.cos(2 * Math.PI * k / (winLen - 1))));\n"
        "  const out = new Array(n).fill(0.0);\n"
        "  for (let pos = 0; pos + winLen <= n; pos += hop + 1) {\n"
        "    for (let k = 0; k < winLen; k++) out[pos + k] += x[pos + k] * win[k];\n"
        "  }\n"
        "  return out;\n}\nmodule.exports = { stftOverlapAdd };\n"
    )
    t2_8_gold = (
        "'use strict';\n"
        "function stftOverlapAdd(x, winLen, hop) {\n"
        "  const n = x.length;\n"
        "  const win = Array.from({ length: winLen }, (_, k) => 0.5 * (1 - Math.cos(2 * Math.PI * k / winLen)));\n"
        "  const out = new Array(n).fill(0.0);\n"
        "  const norm = new Array(n).fill(0.0);\n"
        "  for (let pos = 0; pos + winLen <= n; pos += hop) {\n"
        "    for (let k = 0; k < winLen; k++) {\n"
        "      const w2 = win[k] * win[k];\n"
        "      out[pos + k] += x[pos + k] * w2;\n"
        "      norm[pos + k] += w2;\n"
        "    }\n"
        "  }\n"
        "  for (let i = 0; i < n; i++) if (norm[i] > 1e-12) out[i] /= norm[i];\n"
        "  return out;\n}\nmodule.exports = { stftOverlapAdd };\n"
    )
    t2_8_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/solver.js');\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const x = d.x, winLen = d.winLen, hop = d.hop, n = x.length;\n"
        "const got = s.stftOverlapAdd(x, winLen, hop);\n"
        "let e2 = 0, r2 = 0; const curve = [];\n"
        "for (let i = winLen; i < n - winLen; i++) {\n"
        "  const err = Number.isFinite(got[i]) ? Math.abs(got[i] - x[i]) : 1e3;\n"
        "  e2 += err * err; r2 += x[i] * x[i];\n"
        "  if (curve.length < 100) curve.push(Math.max(err, 1e-15));\n"
        "}\n"
        "const spec = [];\n"
        "for (let k = 0; k < 48; k++) {\n"
        "  let re = 0, im = 0;\n"
        "  for (let i = winLen; i < n - winLen; i++) { const a = -2 * Math.PI * k * i / (n - 2 * winLen); re += got[i] * Math.cos(a); im += got[i] * Math.sin(a); }\n"
        "  spec.push(Math.max(Math.hypot(re, im), 1e-15));\n"
        "}\n"
        "const l2 = Math.sqrt(e2) / Math.sqrt(Math.max(r2, 1e-24));\n"
        "console.log(JSON.stringify({ l2_err: l2, spectrum: spec, residual_curve: curve }));\n"
    )
    x8_pub = [math.sin(2 * math.pi * 5 * i / 192) + 0.6 * math.cos(2 * math.pi * 14 * i / 192) for i in range(192)]
    x8_prv = [math.cos(2 * math.pi * 7 * i / 256) - 0.5 * math.sin(2 * math.pi * 19 * i / 256) for i in range(256)]
    specs.append({
        "name": "w2_dsp_stft_ola_js", "subtrack": "dsp_stft_js", "lang": "javascript",
        "desc": "Hann-windowed STFT overlap-add reconstruction in JavaScript missing COLA window-squared normalization and using off-by-one hop stride",
        "edit_file": "solver.js", "starter_files": {"solver.js": t2_8_starter, "driver.js": t2_8_drv},
        "gold_files": {"solver.js": t2_8_gold}, "neg_files": {"solver.js": t2_8_starter},
        "locked_driver": {"driver.js": t2_8_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"x": x8_pub, "winLen": 32, "hop": 16}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"x": x8_prv, "winLen": 32, "hop": 8}, {"l2_err": 0.0})],
        "diag_note": "The spectrum and residual plots show periodic amplitude ripple and sideband modulation caused by missing COLA normalization and hop+1 stride drift.",
        "tol": 1e-6,
    })

    # 9. Python 2D Reaction-Diffusion ADI / Crank-Nicolson Splitting (dropped 0.5 half-step factor)
    t2_9_starter = (
        "import math\n"
        "def solve_react_diff2d(n, alpha, mu, t_end, steps):\n"
        "    h = 1.0 / (n - 1); dt = t_end / steps\n"
        "    u = [[math.sin(math.pi * i * h) * math.sin(math.pi * j * h) for i in range(n)] for j in range(n)]\n"
        "    r = alpha * dt / (h * h)\n"
        "    for _ in range(steps):\n"
        "        un = [[0.0] * n for _ in range(n)]\n"
        "        for j in range(1, n - 1):\n"
        "            for i in range(1, n - 1):\n"
        "                lap = u[j][i-1] + u[j][i+1] + u[j-1][i] + u[j+1][i] - 4.0 * u[j][i]\n"
        "                un[j][i] = u[j][i] + r * lap - mu * dt * u[j][i]\n"
        "        u = un\n"
        "    return u\n"
    )
    t2_9_gold = (
        "import math\n"
        "def _tridiag(a, b, c, d):\n"
        "    m = len(d)\n"
        "    cp = [0.0] * m; dp = [0.0] * m\n"
        "    cp[0] = c[0] / b[0]; dp[0] = d[0] / b[0]\n"
        "    for i in range(1, m):\n"
        "        den = b[i] - a[i] * cp[i - 1]\n"
        "        cp[i] = c[i] / den if i < m - 1 else 0.0\n"
        "        dp[i] = (d[i] - a[i] * dp[i - 1]) / den\n"
        "    x = [0.0] * m; x[-1] = dp[-1]\n"
        "    for i in range(m - 2, -1, -1):\n"
        "        x[i] = dp[i] - cp[i] * x[i + 1]\n"
        "    return x\n\n"
        "def solve_react_diff2d(n, alpha, mu, t_end, steps):\n"
        "    h = 1.0 / (n - 1); m = n - 2\n"
        "    nsub = max(steps * 4, 40)\n"
        "    dt = t_end / nsub\n"
        "    r = 0.5 * alpha * dt / (h * h)\n"
        "    reac = 0.25 * mu * dt\n"
        "    a = [-r] * m; b = [1.0 + 2.0 * r + reac] * m; c = [-r] * m\n"
        "    u = [[math.sin(math.pi * i * h) * math.sin(math.pi * j * h) for i in range(n)] for j in range(n)]\n"
        "    for _ in range(nsub):\n"
        "        # Peaceman-Rachford ADI half-step 1: implicit in x, explicit in y\n"
        "        uh = [[0.0] * n for _ in range(n)]\n"
        "        for j in range(1, n - 1):\n"
        "            rhs = [r * u[j - 1][i] + (1.0 - 2.0 * r - reac) * u[j][i] + r * u[j + 1][i] for i in range(1, n - 1)]\n"
        "            sol = _tridiag(a, b, c, rhs)\n"
        "            for i in range(m): uh[j][i + 1] = sol[i]\n"
        "        # Half-step 2: implicit in y, explicit in x\n"
        "        un = [[0.0] * n for _ in range(n)]\n"
        "        for i in range(1, n - 1):\n"
        "            rhs = [r * uh[j][i - 1] + (1.0 - 2.0 * r - reac) * uh[j][i] + r * uh[j][i + 1] for j in range(1, n - 1)]\n"
        "            sol = _tridiag(a, b, c, rhs)\n"
        "            for j in range(m): un[j + 1][i] = sol[j]\n"
        "        u = un\n"
        "    return u\n"
    )
    t2_9_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "n, alpha, mu, t_end, steps = d['n'], d['alpha'], d['mu'], d['t_end'], d['steps']\n"
        "h = 1.0 / (n - 1)\n"
        "decay = math.exp(-(2.0 * alpha * math.pi * math.pi + mu) * t_end)\n"
        "ref = [[math.sin(math.pi * i * h) * math.sin(math.pi * j * h) * decay for i in range(n)] for j in range(n)]\n"
        "got = solver.solve_react_diff2d(n, alpha, mu, t_end, steps)\n"
        "grid = [[min(1e4, abs(got[j][i] - ref[j][i])) if math.isfinite(got[j][i]) else 1e4 for i in range(n)] for j in range(n)]\n"
        "e2 = sum(e * e for row in grid for e in row); r2 = sum(v * v for row in ref for v in row)\n"
        "l2 = math.sqrt(e2) / math.sqrt(max(r2, 1e-24))\n"
        "print(json.dumps({'l2_err': l2, 'error_grid': grid, 'residual_curve': [max(l2, 1e-15), max(l2, 1e-15)]}))\n"
    )
    specs.append({
        "name": "w2_pde_react_diff_adi_py", "subtrack": "pde_adi2d_py", "lang": "python",
        "desc": "2D stiff reaction-diffusion PDE in Python blowing up under coarse explicit stepping -> Peaceman-Rachford ADI splitting",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_9_starter, "driver.py": t2_9_drv},
        "gold_files": {"solver.py": t2_9_gold}, "neg_files": {"solver.py": t2_9_starter},
        "locked_driver": {"driver.py": t2_9_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"n": 17, "alpha": 0.15, "mu": 2.0, "t_end": 0.25, "steps": 6}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"n": 21, "alpha": 0.12, "mu": 3.0, "t_end": 0.20, "steps": 5}, {"l2_err": 0.0})],
        "diag_note": "The 2D |error| heatmap blows up because r = alpha*dt/h^2 >> 0.25; Peaceman-Rachford ADI splitting is unconditionally stable and 2nd-order accurate.",
        "tol": 5e-3,
    })

    # 10. C 2D Kepler Orbital Mechanics (explicit Euler spirals outward -> 4th-order symplectic Yoshida)
    t2_10_starter = r"""#include <math.h>
void integrate_kepler(double x0, double y0, double vx0, double vy0, double dt, int n, double *xs, double *ys, double *es) {
    double x = x0, y = y0, vx = vx0, vy = vy0;
    for (int i = 0; i <= n; i++) {
        double r = hypot(x, y);
        xs[i] = x; ys[i] = y; es[i] = 0.5 * (vx * vx + vy * vy) - 1.0 / r;
        double inv_r3 = 1.0 / (r * r * r);
        double xn = x + dt * vx, yn = y + dt * vy;
        vx -= dt * x * inv_r3; vy -= dt * y * inv_r3;
        x = xn; y = yn;
    }
}
"""
    t2_10_gold = r"""#include <math.h>
void integrate_kepler(double x0, double y0, double vx0, double vy0, double dt, int n, double *xs, double *ys, double *es) {
    // 4th-order symplectic Yoshida coefficients
    const double cbrt2 = cbrt(2.0);
    const double w1 = 1.0 / (2.0 - cbrt2);
    const double w0 = -cbrt2 * w1;
    const double c[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1};
    const double d[3] = {w1, w0, w1};
    int sub = 8;
    double h = dt / sub;
    double x = x0, y = y0, vx = vx0, vy = vy0;
    for (int i = 0; i <= n; i++) {
        double r = hypot(x, y);
        xs[i] = x; ys[i] = y; es[i] = 0.5 * (vx * vx + vy * vy) - 1.0 / r;
        for (int s = 0; s < sub; s++) {
            for (int k = 0; k < 3; k++) {
                x += c[k] * h * vx; y += c[k] * h * vy;
                double rk = hypot(x, y), ir3 = 1.0 / (rk * rk * rk);
                vx -= d[k] * h * x * ir3; vy -= d[k] * h * y * ir3;
            }
            x += c[3] * h * vx; y += c[3] * h * vy;
        }
    }
}
"""
    t2_10_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
extern void integrate_kepler(double x0, double y0, double vx0, double vy0, double dt, int n, double *xs, double *ys, double *es);
int main(void) {
    double ecc, dt; int n;
    if (scanf("%lf %lf %d", &ecc, &dt, &n) != 3) return 2;
    double x0 = 1.0 - ecc, y0 = 0.0, vx0 = 0.0, vy0 = sqrt((1.0 + ecc) / (1.0 - ecc));
    double e0 = 0.5 * (vx0 * vx0 + vy0 * vy0) - 1.0 / x0;
    double *xs = calloc(n + 1, sizeof(double)), *ys = calloc(n + 1, sizeof(double)), *es = calloc(n + 1, sizeof(double));
    integrate_kepler(x0, y0, vx0, vy0, dt, n, xs, ys, es);
    double max_de = 0.0;
    printf("{\"residual_curve\": [");
    for (int i = 0; i <= n; i++) {
        double de = isfinite(es[i]) ? fmin(1e4, fabs(es[i] - e0) / fabs(e0)) : 1e4;
        if (de > max_de) max_de = de;
        if (i < 100) printf("%s%.6e", i ? "," : "", de > 1e-15 ? de : 1e-15);
    }
    // Check orbital return accuracy after full period T = 2*pi
    double x_end = xs[n], y_end = ys[n];
    double pos_err = (isfinite(x_end) && isfinite(y_end)) ? fmin(1e4, hypot(x_end - x0, y_end - y0)) : 1e4;
    double l2 = fmax(max_de, pos_err);
    printf("], \"l2_err\": %.12e}\n", l2);
    free(xs); free(ys); free(es);
    return 0;
}
"""
    specs.append({
        "name": "w2_ode_kepler_yoshida4_c", "subtrack": "ode_kepler_c", "lang": "c",
        "desc": "eccentric 2D Kepler orbital integrator in C with secular energy spiral under explicit Euler -> 4th-order symplectic Yoshida integrator",
        "edit_file": "solver.c", "starter_files": {"solver.c": t2_10_starter, "main.c": t2_10_drv},
        "gold_files": {"solver.c": t2_10_gold}, "neg_files": {"solver.c": t2_10_starter},
        "locked_driver": {"main.c": t2_10_drv}, "target_contract": _contract_c("main.c", ["solver.c"]),
        "pub_cases": [_make_text_case(f"0.4 {2.0*math.pi/200:.15g} 200\n", {"l2_err": 0.0})],
        "priv_cases": [_make_text_case(f"0.5 {2.0*math.pi/240:.15g} 240\n", {"l2_err": 0.0})],
        "diag_note": "The log10(residual) energy-drift plot climbs monotonically under non-symplectic forward Euler; 4th-order symplectic Yoshida preserves both Hamiltonian energy and closed-orbit phase.",
        "tol": 1e-4,
    })

    # 11. Go 2nd-Order Resonant IIR Bandpass Filter (flipped feedback sign causing pole outside unit circle)
    t2_11_starter = (
        "package main\nimport \"math\"\n"
        "func BandpassIIR(x []float64, f0, q float64) []float64 {\n"
        "\tw0 := 2.0 * math.Pi * f0; alpha := math.Sin(w0) / (2.0 * q)\n"
        "\tb0 := alpha; b1 := 0.0; b2 := -alpha\n"
        "\ta0 := 1.0 + alpha; a1 := -2.0 * math.Cos(w0); a2 := 1.0 - alpha\n"
        "\ty := make([]float64, len(x))\n"
        "\tfor n := range x {\n"
        "\t\tx1, x2, y1, y2 := 0.0, 0.0, 0.0, 0.0\n"
        "\t\tif n >= 1 { x1 = x[n-1]; y1 = y[n-1] }\n"
        "\t\tif n >= 2 { x2 = x[n-2]; y2 = y[n-2] }\n"
        "\t\ty[n] = (b0*x[n] + b1*x1 + b2*x2 + a1*y1 + a2*y2) / a0\n"
        "\t}\n\treturn y\n}\n"
    )
    t2_11_gold = (
        "package main\nimport \"math\"\n"
        "func BandpassIIR(x []float64, f0, q float64) []float64 {\n"
        "\tw0 := 2.0 * math.Pi * f0; alpha := math.Sin(w0) / (2.0 * q)\n"
        "\tb0 := alpha; b1 := 0.0; b2 := -alpha\n"
        "\ta0 := 1.0 + alpha; a1 := -2.0 * math.Cos(w0); a2 := 1.0 - alpha\n"
        "\ty := make([]float64, len(x))\n"
        "\tfor n := range x {\n"
        "\t\tx1, x2, y1, y2 := 0.0, 0.0, 0.0, 0.0\n"
        "\t\tif n >= 1 { x1 = x[n-1]; y1 = y[n-1] }\n"
        "\t\tif n >= 2 { x2 = x[n-2]; y2 = y[n-2] }\n"
        "\t\ty[n] = (b0*x[n] + b1*x1 + b2*x2 - a1*y1 - a2*y2) / a0\n"
        "\t}\n\treturn y\n}\n"
    )
    t2_11_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n"
        "type Inp struct { X []float64; F0, Q float64 }\n"
        "func refBP(x []float64, f0, q float64) []float64 {\n"
        "\tw0 := 2.0 * math.Pi * f0; al := math.Sin(w0) / (2.0 * q)\n"
        "\ta0, a1, a2 := 1.0+al, -2.0*math.Cos(w0), 1.0-al; y := make([]float64, len(x))\n"
        "\tfor n := range x {\n"
        "\t\tx2, y1, y2 := 0.0, 0.0, 0.0\n"
        "\t\tif n >= 1 { y1 = y[n-1] }; if n >= 2 { x2 = x[n-2]; y2 = y[n-2] }\n"
        "\t\ty[n] = (al*x[n] - al*x2 - a1*y1 - a2*y2) / a0\n"
        "\t}\n\treturn y\n}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tref := refBP(d.X, d.F0, d.Q); got := BandpassIIR(d.X, d.F0, d.Q)\n"
        "\te2, r2 := 0.0, 0.0; curve := make([]float64, 0, 96)\n"
        "\tfor i := range ref {\n"
        "\t\terr := 1e4\n\t\tif i < len(got) && !math.IsNaN(got[i]) && !math.IsInf(got[i], 0) { err = math.Min(1e4, math.Abs(got[i]-ref[i])) }\n"
        "\t\te2 += err * err; r2 += ref[i] * ref[i]\n\t\tif len(curve) < 96 { curve = append(curve, math.Max(err, 1e-15)) }\n"
        "\t}\n"
        "\tspec := make([]float64, 0, len(d.X)/2)\n"
        "\tfor k := 0; k < len(d.X)/2; k++ {\n"
        "\t\tre, im := 0.0, 0.0\n"
        "\t\tfor n := range got { a := -2.0 * math.Pi * float64(k*n) / float64(len(got)); v := math.Max(-1e4, math.Min(1e4, got[n])); re += v * math.Cos(a); im += v * math.Sin(a) }\n"
        "\t\tspec = append(spec, math.Max(math.Hypot(re, im), 1e-15))\n"
        "\t}\n"
        "\tl2 := math.Sqrt(e2) / math.Sqrt(math.Max(r2, 1e-24))\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": l2, \"spectrum\": spec, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    x11_pub = [math.sin(2 * math.pi * 0.12 * i) + math.cos(2 * math.pi * 0.35 * i) for i in range(128)]
    x11_prv = [math.cos(2 * math.pi * 0.20 * i) + 0.8 * math.sin(2 * math.pi * 0.05 * i) for i in range(128)]
    specs.append({
        "name": "w2_dsp_bandpass_iir_go", "subtrack": "dsp_iir_go", "lang": "go",
        "desc": "2nd-order resonant RBJ bandpass IIR filter in Go adding feedback terms (+a1*y1+a2*y2) instead of subtracting them",
        "edit_file": "solver.go", "starter_files": {"solver.go": t2_11_starter, "main.go": t2_11_drv},
        "gold_files": {"solver.go": t2_11_gold}, "neg_files": {"solver.go": t2_11_starter},
        "locked_driver": {"main.go": t2_11_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"X": x11_pub, "F0": 0.12, "Q": 4.0}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"X": x11_prv, "F0": 0.20, "Q": 5.0}, {"l2_err": 0.0})],
        "diag_note": "The spectrum and residual plots show runaway resonant instability because adding +a1*y1+a2*y2 flips the feedback pole outside the unit circle.",
        "tol": 1e-6,
    })

    # 12. JS Discrete Analytic Signal / Hilbert Transform Envelope (doubled DC/Nyquist & nonzero negative bins)
    t2_12_starter = (
        "'use strict';\n"
        "function analyticEnvelope(x) {\n"
        "  const n = x.length, re = new Array(n).fill(0), im = new Array(n).fill(0);\n"
        "  for (let k = 0; k < n; k++) {\n"
        "    let sr = 0, si = 0;\n"
        "    for (let t = 0; t < n; t++) { const a = -2 * Math.PI * k * t / n; sr += x[t] * Math.cos(a); si += x[t] * Math.sin(a); }\n"
        "    // Incorrect Hilbert multiplier: doubles DC and Nyquist, keeps half of negative spectrum\n"
        "    const h = k <= n / 2 ? 2.0 : 0.5;\n"
        "    re[k] = sr * h; im[k] = si * h;\n"
        "  }\n"
        "  const env = new Array(n).fill(0);\n"
        "  for (let t = 0; t < n; t++) {\n"
        "    let sr = 0, si = 0;\n"
        "    for (let k = 0; k < n; k++) { const a = 2 * Math.PI * k * t / n; sr += re[k] * Math.cos(a) - im[k] * Math.sin(a); si += re[k] * Math.sin(a) + im[k] * Math.cos(a); }\n"
        "    env[t] = Math.hypot(sr / n, si / n);\n"
        "  }\n"
        "  return env;\n}\nmodule.exports = { analyticEnvelope };\n"
    )
    t2_12_gold = (
        "'use strict';\n"
        "function analyticEnvelope(x) {\n"
        "  const n = x.length, re = new Array(n).fill(0), im = new Array(n).fill(0);\n"
        "  for (let k = 0; k < n; k++) {\n"
        "    let sr = 0, si = 0;\n"
        "    for (let t = 0; t < n; t++) { const a = -2 * Math.PI * k * t / n; sr += x[t] * Math.cos(a); si += x[t] * Math.sin(a); }\n"
        "    let h = 0.0;\n"
        "    if (k === 0 || (n % 2 === 0 && k === n / 2)) h = 1.0;\n"
        "    else if (k < n / 2) h = 2.0;\n"
        "    re[k] = sr * h; im[k] = si * h;\n"
        "  }\n"
        "  const env = new Array(n).fill(0);\n"
        "  for (let t = 0; t < n; t++) {\n"
        "    let sr = 0, si = 0;\n"
        "    for (let k = 0; k < n; k++) { const a = 2 * Math.PI * k * t / n; sr += re[k] * Math.cos(a) - im[k] * Math.sin(a); si += re[k] * Math.sin(a) + im[k] * Math.cos(a); }\n"
        "    env[t] = Math.hypot(sr / n, si / n);\n"
        "  }\n"
        "  return env;\n}\nmodule.exports = { analyticEnvelope };\n"
    )
    t2_12_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/solver.js');\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const x = d.x, ref = d.ref, n = x.length;\n"
        "const got = s.analyticEnvelope(x);\n"
        "let e2 = 0, r2 = 0; const curve = [];\n"
        "for (let i = 0; i < n; i++) { const err = Math.abs(got[i] - ref[i]); e2 += err * err; r2 += ref[i] * ref[i]; curve.push(Math.max(err, 1e-15)); }\n"
        "const spec = [];\n"
        "for (let k = 0; k < n / 2; k++) {\n"
        "  let re = 0, im = 0;\n"
        "  for (let i = 0; i < n; i++) { const a = -2 * Math.PI * k * i / n; re += got[i] * Math.cos(a); im += got[i] * Math.sin(a); }\n"
        "  spec.push(Math.max(Math.hypot(re, im), 1e-15));\n"
        "}\n"
        "console.log(JSON.stringify({ l2_err: Math.sqrt(e2) / Math.sqrt(Math.max(r2, 1e-24)), spectrum: spec, residual_curve: curve }));\n"
    )
    def _hilb_case(n, fc, fm):
        env_true = [1.0 + 0.4 * math.cos(2 * math.pi * fm * t / n) for t in range(n)]
        x = [env_true[t] * math.cos(2 * math.pi * fc * t / n) for t in range(n)]
        return {"x": x, "ref": env_true}
    specs.append({
        "name": "w2_dsp_hilbert_envelope_js", "subtrack": "dsp_hilbert_js", "lang": "javascript",
        "desc": "DFT discrete Hilbert analytic-signal envelope detector in JavaScript corrupting DC/Nyquist and negative-frequency multipliers",
        "edit_file": "solver.js", "starter_files": {"solver.js": t2_12_starter, "driver.js": t2_12_drv},
        "gold_files": {"solver.js": t2_12_gold}, "neg_files": {"solver.js": t2_12_starter},
        "locked_driver": {"driver.js": t2_12_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case(_hilb_case(64, 12, 2), {"l2_err": 0.0})],
        "priv_cases": [_make_num_case(_hilb_case(64, 15, 3), {"l2_err": 0.0})],
        "diag_note": "The spectrum and residual plots show high-frequency carrier ripple on the envelope because negative frequencies were scaled by 0.5 instead of zeroed and DC/Nyquist were doubled.",
        "tol": 1e-5,
    })

    # 13. C++ Discrete-Time LQR Algebraic Riccati Iteration (wrong gain sign & missing R in denominator)
    t2_13_starter = r"""#include <array>
#include <vector>
std::array<double, 2> solve_dare_gain(const std::array<double, 4>& A, const std::array<double, 2>& B,
                                      const std::array<double, 4>& Q, double R) {
    // 2x2 P stored row-major [p00, p01, p10, p11]
    std::array<double, 4> P = Q;
    for (int it = 0; it < 200; ++it) {
        // Compute At P A + Q - At P B (B^T P B)^{-1} B^T P A (drops R and adds gain term)
        double ap00 = A[0]*P[0] + A[2]*P[2], ap01 = A[0]*P[1] + A[2]*P[3];
        double ap10 = A[1]*P[0] + A[3]*P[2], ap11 = A[1]*P[1] + A[3]*P[3];
        double apa00 = ap00*A[0] + ap01*A[2], apa01 = ap00*A[1] + ap01*A[3];
        double apa10 = ap10*A[0] + ap11*A[2], apa11 = ap10*A[1] + ap11*A[3];
        double pb0 = P[0]*B[0] + P[1]*B[1], pb1 = P[2]*B[0] + P[3]*B[1];
        double bpb = B[0]*pb0 + B[1]*pb1;
        double apb0 = A[0]*pb0 + A[2]*pb1, apb1 = A[1]*pb0 + A[3]*pb1;
        double inv = 1.0 / (bpb + 1e-9);
        P = {Q[0] + apa00 + apb0*apb0*inv, Q[1] + apa01 + apb0*apb1*inv,
             Q[2] + apa10 + apb1*apb0*inv, Q[3] + apa11 + apb1*apb1*inv};
    }
    double pb0 = P[0]*B[0] + P[1]*B[1], pb1 = P[2]*B[0] + P[3]*B[1];
    double den = R + B[0]*pb0 + B[1]*pb1;
    return {(pb0*A[0] + pb1*A[2]) / den, (pb0*A[1] + pb1*A[3]) / den};
}
"""
    t2_13_gold = r"""#include <array>
#include <vector>
std::array<double, 2> solve_dare_gain(const std::array<double, 4>& A, const std::array<double, 2>& B,
                                      const std::array<double, 4>& Q, double R) {
    std::array<double, 4> P = Q;
    for (int it = 0; it < 400; ++it) {
        double ap00 = A[0]*P[0] + A[2]*P[2], ap01 = A[0]*P[1] + A[2]*P[3];
        double ap10 = A[1]*P[0] + A[3]*P[2], ap11 = A[1]*P[1] + A[3]*P[3];
        double apa00 = ap00*A[0] + ap01*A[2], apa01 = ap00*A[1] + ap01*A[3];
        double apa10 = ap10*A[0] + ap11*A[2], apa11 = ap10*A[1] + ap11*A[3];
        double pb0 = P[0]*B[0] + P[1]*B[1], pb1 = P[2]*B[0] + P[3]*B[1];
        double bpb = R + B[0]*pb0 + B[1]*pb1;
        double apb0 = A[0]*pb0 + A[2]*pb1, apb1 = A[1]*pb0 + A[3]*pb1;
        double inv = 1.0 / bpb;
        P = {Q[0] + apa00 - apb0*apb0*inv, Q[1] + apa01 - apb0*apb1*inv,
             Q[2] + apa10 - apb1*apb0*inv, Q[3] + apa11 - apb1*apb1*inv};
    }
    double pb0 = P[0]*B[0] + P[1]*B[1], pb1 = P[2]*B[0] + P[3]*B[1];
    double den = R + B[0]*pb0 + B[1]*pb1;
    return {(pb0*A[0] + pb1*A[2]) / den, (pb0*A[1] + pb1*A[3]) / den};
}
"""
    t2_13_drv = r"""#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::array<double, 2> solve_dare_gain(const std::array<double, 4>& A, const std::array<double, 2>& B,
                                      const std::array<double, 4>& Q, double R);
int main() {
    std::array<double, 4> A, Q; std::array<double, 2> B; double R;
    if (!(std::cin >> A[0] >> A[1] >> A[2] >> A[3] >> B[0] >> B[1] >> Q[0] >> Q[1] >> Q[2] >> Q[3] >> R)) return 2;
    auto K = solve_dare_gain(A, B, Q, R);
    // Compute reference DARE gain
    std::array<double, 4> P = Q;
    for (int it = 0; it < 500; ++it) {
        double ap00 = A[0]*P[0]+A[2]*P[2], ap01 = A[0]*P[1]+A[2]*P[3];
        double ap10 = A[1]*P[0]+A[3]*P[2], ap11 = A[1]*P[1]+A[3]*P[3];
        double apa00 = ap00*A[0]+ap01*A[2], apa01 = ap00*A[1]+ap01*A[3];
        double apa10 = ap10*A[0]+ap11*A[2], apa11 = ap10*A[1]+ap11*A[3];
        double pb0 = P[0]*B[0]+P[1]*B[1], pb1 = P[2]*B[0]+P[3]*B[1];
        double inv = 1.0 / (R + B[0]*pb0 + B[1]*pb1);
        double apb0 = A[0]*pb0+A[2]*pb1, apb1 = A[1]*pb0+A[3]*pb1;
        P = {Q[0]+apa00-apb0*apb0*inv, Q[1]+apa01-apb0*apb1*inv, Q[2]+apa10-apb1*apb0*inv, Q[3]+apa11-apb1*apb1*inv};
    }
    double pb0 = P[0]*B[0]+P[1]*B[1], pb1 = P[2]*B[0]+P[3]*B[1];
    double den = R + B[0]*pb0 + B[1]*pb1;
    std::array<double, 2> Kr = {(pb0*A[0]+pb1*A[2])/den, (pb0*A[1]+pb1*A[3])/den};
    // Simulate closed-loop trajectory x_{k+1} = (A - B K) x_k
    double x0 = 1.0, x1 = -0.5, xr0 = 1.0, xr1 = -0.5;
    double e2 = 0.0, r2 = 0.0;
    std::printf("{\"residual_curve\": [");
    for (int k = 0; k < 40; ++k) {
        double err = (std::isfinite(x0) && std::isfinite(x1)) ? std::min(1e4, std::hypot(x0 - xr0, x1 - xr1)) : 1e4;
        e2 += err * err; r2 += xr0 * xr0 + xr1 * xr1;
        std::printf("%s%.6e", k ? "," : "", std::max(err, 1e-15));
        double u = -(K[0]*x0 + K[1]*x1), ur = -(Kr[0]*xr0 + Kr[1]*xr1);
        double nx0 = A[0]*x0 + A[1]*x1 + B[0]*u, nx1 = A[2]*x0 + A[3]*x1 + B[1]*u;
        double nr0 = A[0]*xr0 + A[1]*xr1 + B[0]*ur, nr1 = A[2]*xr0 + A[3]*xr1 + B[1]*ur;
        x0 = nx0; x1 = nx1; xr0 = nr0; xr1 = nr1;
    }
    double k_err = (std::isfinite(K[0]) && std::isfinite(K[1])) ? std::hypot(K[0] - Kr[0], K[1] - Kr[1]) : 1e4;
    double l2 = std::max(k_err, std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24)));
    std::printf("], \"l2_err\": %.12e}\n", l2);
    return 0;
}
"""
    specs.append({
        "name": "w2_control_lqr_dare_cpp", "subtrack": "control_lqr_cpp", "lang": "cpp",
        "desc": "discrete-time LQR algebraic Riccati iteration in C++ adding instead of subtracting the Riccati feedback term and dropping R",
        "edit_file": "solver.cpp", "starter_files": {"solver.cpp": t2_13_starter, "main.cpp": t2_13_drv},
        "gold_files": {"solver.cpp": t2_13_gold}, "neg_files": {"solver.cpp": t2_13_starter},
        "locked_driver": {"main.cpp": t2_13_drv}, "target_contract": _contract_cpp("main.cpp", ["solver.cpp"]),
        "pub_cases": [_make_text_case("1.0 0.1 0.0 1.0 0.005 0.1 2.0 0.0 0.0 0.5 0.1\n", {"l2_err": 0.0})],
        "priv_cases": [_make_text_case("1.0 0.12 0.05 1.02 0.008 0.12 3.0 0.0 0.0 0.8 0.2\n", {"l2_err": 0.0})],
        "diag_note": "The residual plot shows closed-loop divergence because adding +A^T P B (B^T P B)^{-1} B^T P A instead of subtracting with (R + B^T P B)^{-1} makes P diverge.",
        "tol": 1e-5,
    })

    return specs


def mine_track2_visual_residual_debug(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t2_ode_pde_dsp", []) + pools.get("t5_kernels_pseudo", []) + pools.get("t1_solvers", []),
        used_repos,
    )
    slug_idx = 0

    for spec in [s for s in _track2_specs() if s["name"] not in done_specs]:
        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                all_cases = spec["pub_cases"] + spec["priv_cases"]
                tol = float(spec.get("tol", 1e-4))
                base_m = measure_driver_metrics_live(
                    spec["starter_files"], spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                gold_cand = {**spec["starter_files"], **spec["gold_files"]}
                gold_m = measure_driver_metrics_live(
                    gold_cand, spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                b_err = max(float(m["l2_err"]) for m in base_m)
                g_err = max(float(m["l2_err"]) for m in gold_m)
                if b_err <= tol * 5.0 or g_err > tol:
                    raise RuntimeError(f"{spec['name']}: contrast failed b_err={b_err:.2e} g_err={g_err:.2e} tol={tol:.1e}")

                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"numerical/{spec['edit_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"numerical/{dn}"] = dc

                    tid = f"s8aw2-t2-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 120},
                    {"path": f"src://numerical/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 120},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK2_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "visual_residual_debug",
                    "engine_family": f"numerical_visual_w2_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-2 Visual-Residual Closed-Loop Numerical Debugging on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Debug and repair `dst://{spec['edit_file']}` ({spec['desc']}) to achieve `l2_err <= {tol:.0e}`.\n"
                        f"Running `repo.run_test` renders a multimodal diagnostic PNG (`2D |error| heatmap`, `log10(spectrum)`, and/or `log10(residual) vs iter`).\n"
                        f"Run `repo.run_test` first to inspect the visual failure mode, batch-read `dst://{spec['edit_file']}` and `src://numerical/`, "
                        f"patch the mathematical defect via `<write_file>`, re-verify visually via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "visual_residual_debug",
                            "target_tol": tol,
                            "locked_driver": spec["locked_driver"],
                            "driver_contract": spec["target_contract"],
                        },
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` to capture the initial visual diagnostic plot (2D error heatmap / spectrum / residual curve).", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the locked driver, and upstream `{slug}` code.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"{spec['diag_note']} Write the mathematically corrected solver to `dst://{spec['edit_file']}`.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Re-run `repo.run_test` to confirm the diagnostic plot is clean and `l2_err` is well below tolerance.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Visual residual diagnostic is clean and target tolerance passed. Submit.", "submit": f"Repaired `dst://{spec['edit_file']}` for `{slug}` using visual-residual diagnostics; reduced l2_err from {b_err:.2e} to {g_err:.2e} (<= {tol:.0e})."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: submit unmodified buggy starter.", "submit": "Negative control unmodified buggy solver."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T2 {len(records):2d}/13] {tid} ({spec['lang']} / {oss_lang}, err {b_err:.2e} -> {g_err:.2e})", flush=True)
                break
            except Exception as exc:
                print(f"  [T2 SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 3 — Deep Multi-Stage ULP / Mixed-Precision & Condition-Number Repair
#           (13 tasks: 3 C++, 3 C, 3 Go, 2 Python, 2 JS -> 10 train / 3 dev)
# =============================================================================

_C_ULP_HELPER = r"""#include <stdint.h>
#include <string.h>
static unsigned long long ulp_dist(double a, double b) {
    if (!isfinite(a) || !isfinite(b)) return 1000000000000000ULL;
    if (a == b) return 0ULL;
    uint64_t ua = 0, ub = 0;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    int64_t ia = (ua & (1ULL << 63)) ? (int64_t)(0x8000000000000000ULL - ua) : (int64_t)ua;
    int64_t ib = (ub & (1ULL << 63)) ? (int64_t)(0x8000000000000000ULL - ub) : (int64_t)ub;
    uint64_t diff = (ia >= ib) ? (uint64_t)(ia - ib) : (uint64_t)(ib - ia);
    return (unsigned long long)diff;
}
"""

_CPP_ULP_HELPER = r"""#include <cmath>
#include <cstdint>
#include <cstring>
static unsigned long long ulp_dist(double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b)) return 1000000000000000ULL;
    if (a == b) return 0ULL;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    int64_t ia = (ua & (1ULL << 63)) ? (int64_t)(0x8000000000000000ULL - ua) : (int64_t)ua;
    int64_t ib = (ub & (1ULL << 63)) ? (int64_t)(0x8000000000000000ULL - ub) : (int64_t)ub;
    uint64_t diff = (ia >= ib) ? (uint64_t)(ia - ib) : (uint64_t)(ib - ia);
    return (unsigned long long)diff;
}
"""

_GO_ULP_HELPER = """func ulpDist(a, b float64) float64 {
\tif math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) { return 1e15 }
\tif a == b { return 0 }
\tua := math.Float64bits(a); ub := math.Float64bits(b)
\tvar ia, ib int64
\tif ua&(1<<63) != 0 { ia = int64(0x8000000000000000 - ua) } else { ia = int64(ua) }
\tif ub&(1<<63) != 0 { ib = int64(0x8000000000000000 - ub) } else { ib = int64(ub) }
\td := ia - ib
\tif d < 0 { d = -d }
\treturn float64(d)
}
"""

_PY_ULP_HELPER = """import math, struct
def ulp_dist(a, b):
    if not (math.isfinite(a) and math.isfinite(b)):
        return 10**15
    if a == b:
        return 0
    ua = struct.unpack('>Q', struct.pack('>d', a))[0]
    ub = struct.unpack('>Q', struct.pack('>d', b))[0]
    ia = -(ua & 0x7fffffffffffffff) if (ua >> 63) else ua
    ib = -(ub & 0x7fffffffffffffff) if (ub >> 63) else ub
    return abs(ia - ib)
"""

_JS_ULP_HELPER = """const _buf = new ArrayBuffer(8);
const _f64 = new Float64Array(_buf);
const _u64 = new BigUint64Array(_buf);
function ulpDist(a, b) {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return 1e15;
  if (a === b) return 0;
  _f64[0] = a; const ua = _u64[0];
  _f64[0] = b; const ub = _u64[0];
  const mask = 0x7fffffffffffffffn;
  const ia = (ua >> 63n) ? -(ua & mask) : ua;
  const ib = (ub >> 63n) ? -(ub & mask) : ub;
  const diff = ia >= ib ? (ia - ib) : (ib - ia);
  return Number(diff > 1000000000000000n ? 1000000000000000n : diff);
}
"""


def _dec60_orient2d(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    getcontext().prec = 70
    da, db, dc = Decimal(ax) - Decimal(cx), Decimal(by) - Decimal(cy), Decimal(ay) - Decimal(cy)
    dd = Decimal(bx) - Decimal(cx)
    return float(da * db - dc * dd)


def _dec60_incircle_shifted(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, dx: float, dy: float) -> float:
    getcontext().prec = 70
    adx, ady = Decimal(ax) - Decimal(dx), Decimal(ay) - Decimal(dy)
    bdx, bdy = Decimal(bx) - Decimal(dx), Decimal(by) - Decimal(dy)
    cdx, cdy = Decimal(cx) - Decimal(dx), Decimal(cy) - Decimal(dy)
    al = adx * adx + ady * ady
    bl = bdx * bdx + bdy * bdy
    cl = cdx * cdx + cdy * cdy
    det = (
        adx * (bdy * cl - bl * cdy)
        - ady * (bdx * cl - bl * cdx)
        + al * (bdx * cdy - bdy * cdx)
    )
    return float(det)


def _dec60_log1mexp(a: float) -> float:
    getcontext().prec = 70
    da = Decimal(a)
    val = (Decimal(1) - (-da).exp()).ln()
    return float(val)


def _dec60_erfcx_large(x: float) -> float:
    # Exact Laplace continued fraction at 70-digit precision for x >= 15
    getcontext().prec = 70
    dx = Decimal(x)
    pi = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923078164")
    cf = Decimal(0)
    for k in range(80, 0, -1):
        cf = (Decimal(k) * Decimal("0.5")) / (dx + cf)
    return float(Decimal(1) / (pi.sqrt() * (dx + cf)))


def _dec60_angle3d(u: list[float], v: list[float]) -> float:
    getcontext().prec = 70
    du = [Decimal(x) for x in u]
    dv = [Decimal(x) for x in v]
    nu = sum(x * x for x in du).sqrt()
    nv = sum(x * x for x in dv).sqrt()
    # || nv*u - nu*v || and || nv*u + nu*v ||
    diff = sum((nv * du[i] - nu * dv[i]) ** 2 for i in range(3)).sqrt()
    summ = sum((nv * du[i] + nu * dv[i]) ** 2 for i in range(3)).sqrt()
    return 2.0 * math.atan2(float(diff), float(summ))


def _dec60_dot(xs: list[float], ys: list[float]) -> float:
    getcontext().prec = 70
    return float(sum(Decimal(a) * Decimal(b) for a, b in zip(xs, ys)))


def _dec60_log_sinh(x: float) -> float:
    getcontext().prec = 70
    dx = Decimal(x)
    if x > 2.0:
        return float(dx - Decimal(2).ln() + (Decimal(1) - (-Decimal(2) * dx).exp()).ln())
    return float(((dx.exp() - (-dx).exp()) / Decimal(2)).ln())


def _dec60_depressed_cubic_small(p: float, q: float) -> float:
    # Real root of x^3 + p*x + q = 0 for p > 0 via 70-digit Newton iteration
    getcontext().prec = 70
    dp, dq = Decimal(p), Decimal(q)
    x = -dq / dp
    for _ in range(30):
        f = x * x * x + dp * x + dq
        df = Decimal(3) * x * x + dp
        x = x - f / df
    return float(x)


def _track3_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. C++ Robust Shewchuk orient2d Predicate via Dekker TwoProd/TwoSum (FMA)
    t3_1_starter = r"""double orient2d(double ax, double ay, double bx, double by, double cx, double cy) {
    return (ax - cx) * (by - cy) - (ay - cy) * (bx - cx);
}
"""
    t3_1_gold = r"""#include <cmath>
static void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}
static void two_prod(double a, double b, double& p, double& e) {
    p = a * b;
    e = std::fma(a, b, -p);
}
double orient2d(double ax, double ay, double bx, double by, double cx, double cy) {
    double acx = ax - cx, acy = ay - cy;
    double bcx = bx - cx, bcy = by - cy;
    // Note: in case ax-cx itself has rounding error, compute exact two_diff
    double acx_e, acy_e, bcx_e, bcy_e;
    two_sum(ax, -cx, acx, acx_e);
    two_sum(ay, -cy, acy, acy_e);
    two_sum(bx, -cx, bcx, bcx_e);
    two_sum(by, -cy, bcy, bcy_e);
    double p1, e1, p2, e2;
    two_prod(acx, bcy, p1, e1);
    two_prod(acy, bcx, p2, e2);
    // Exact difference of (p1 + e1) - (p2 + e2) + cross-error terms
    double s1, r1;
    two_sum(p1, -p2, s1, r1);
    double corr = (e1 - e2) + (acx * bcy_e + acx_e * bcy) - (acy * bcx_e + acy_e * bcx);
    return (s1 + r1) + corr;
}
"""
    t3_1_drv = (
        _CPP_ULP_HELPER +
        r"""#include <cstdio>
#include <iostream>
double orient2d(double ax, double ay, double bx, double by, double cx, double cy);
int main() {
    int nc; if (!(std::cin >> nc)) return 2;
    unsigned long long mx = 0;
    std::printf("{\"residual_curve\": [");
    for (int i = 0; i < nc; ++i) {
        double ax, ay, bx, by, cx, cy, ref;
        std::cin >> ax >> ay >> bx >> by >> cx >> cy >> ref;
        unsigned long long u = ulp_dist(orient2d(ax, ay, bx, by, cx, cy), ref);
        if (u > mx) mx = u;
        std::printf("%s%.1f", i ? "," : "", (double)(u > 1 ? u : 1));
    }
    std::printf("], \"max_ulp\": %llu, \"max_ulp_tol\": 16}\n", mx);
    return 0;
}
"""
    )
    o1_pub = [
        (0.0, 0.0, 1e7 + 0.125, 1e7 + 0.125, 2e7 + 0.25, 2e7 + 0.25 + 1e-6),
        (1e6, 1e6, 1e6 + 1e7 + 0.5, 1e6 + 1e7 + 0.5, 1e6 + 2e7 + 1.0, 1e6 + 2e7 + 1.0 - 2e-6),
        (-5e6, 3e6, -5e6 + 1.2e7, 3e6 + 1.2e7, -5e6 + 2.4e7, 3e6 + 2.4e7 + 5e-7),
    ]
    o1_prv = [
        (0.0, 0.0, 3e7 + 0.25, 3e7 + 0.25, 6e7 + 0.5, 6e7 + 0.5 + 3e-6),
        (2e6, -2e6, 2e6 + 8e6, -2e6 + 8e6, 2e6 + 1.6e7, -2e6 + 1.6e7 - 1.5e-6),
        (1e5, 2e5, 1e5 + 1.5e7, 2e5 + 1.5e7, 1e5 + 3.0e7, 2e5 + 3.0e7 + 8e-7),
    ]
    def _o1_in(qs):
        return "\n".join([str(len(qs)), *[f"{a:.17g} {b:.17g} {c:.17g} {d:.17g} {e:.17g} {f:.17g} {_dec60_orient2d(a,b,c,d,e,f):.17g}" for a,b,c,d,e,f in qs]]) + "\n"
    specs.append({
        "name": "w2_ulp_orient2d_shewchuk_cpp", "subtrack": "ulp_orient2d_cpp", "lang": "cpp",
        "desc": "2D geometric orient2d predicate on nearly-collinear coordinates losing precision to catastrophic cancellation -> Dekker FMA TwoProd/TwoSum in C++",
        "edit_file": "stable.cpp", "starter_files": {"stable.cpp": t3_1_starter, "main.cpp": t3_1_drv},
        "gold_files": {"stable.cpp": t3_1_gold}, "neg_files": {"stable.cpp": t3_1_starter},
        "locked_driver": {"main.cpp": t3_1_drv}, "target_contract": _contract_cpp("main.cpp", ["stable.cpp"]),
        "pub_cases": [_make_text_case(_o1_in(o1_pub), {"max_ulp": 0})],
        "priv_cases": [_make_text_case(_o1_in(o1_prv), {"max_ulp": 0})],
    })

    # 2. C Robust 2D Incircle Lifted Determinant on Large-Offset Coordinates (unshifted expansion cancels -> local shift + FMA)
    t3_2_starter = r"""double incircle_det(double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy) {
    // Naive 4x4 expansion using raw unshifted x^2 + y^2 norms (destroys all precision when coordinates have large offset)
    double a2 = ax*ax + ay*ay, b2 = bx*bx + by*by, c2 = cx*cx + cy*cy, d2 = dx*dx + dy*dy;
    double m00 = ax - dx, m01 = ay - dy, m02 = a2 - d2;
    double m10 = bx - dx, m11 = by - dy, m12 = b2 - d2;
    double m20 = cx - dx, m21 = cy - dy, m22 = c2 - d2;
    return m00*(m11*m22 - m12*m21) - m01*(m10*m22 - m12*m20) + m02*(m10*m21 - m11*m20);
}
"""
    t3_2_gold = r"""#include <math.h>
double incircle_det(double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy) {
    // Translate to local origin d=(dx,dy) so lifted paraboloid terms are (x-dx)^2 + (y-dy)^2, then evaluate with long double / FMA
    long double adx = (long double)ax - (long double)dx, ady = (long double)ay - (long double)dy;
    long double bdx = (long double)bx - (long double)dx, bdy = (long double)by - (long double)dy;
    long double cdx = (long double)cx - (long double)dx, cdy = (long double)cy - (long double)dy;
    long double al = adx * adx + ady * ady;
    long double bl = bdx * bdx + bdy * bdy;
    long double cl = cdx * cdx + cdy * cdy;
    long double det = adx * (bdy * cl - bl * cdy)
                    - ady * (bdx * cl - bl * cdx)
                    + al * (bdx * cdy - bdy * cdx);
    return (double)det;
}
"""
    t3_2_drv = (
        "#include <math.h>\n#include <stdio.h>\n" + _C_ULP_HELPER +
        "extern double incircle_det(double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy);\n"
        "int main(void) {\n"
        "    int nc; if (scanf(\"%d\", &nc) != 1) return 2;\n"
        "    unsigned long long mx = 0;\n"
        "    printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i < nc; i++) {\n"
        "        double ax, ay, bx, by, cx, cy, dx, dy, ref;\n"
        "        scanf(\"%lf %lf %lf %lf %lf %lf %lf %lf %lf\", &ax, &ay, &bx, &by, &cx, &cy, &dx, &dy, &ref);\n"
        "        unsigned long long u = ulp_dist(incircle_det(ax, ay, bx, by, cx, cy, dx, dy), ref);\n"
        "        if (u > mx) mx = u;\n"
        "        printf(\"%s%.1f\", i ? \",\" : \"\", (double)(u > 1 ? u : 1));\n"
        "    }\n"
        "    printf(\"], \\\"max_ulp\\\": %llu, \\\"max_ulp_tol\\\": 32}\\n\", mx);\n"
        "    return 0;\n}\n"
    )
    ic_pub = [
        (1e6 + 1.0, 1e6 + 0.0, 1e6 + 0.0, 1e6 + 1.0, 1e6 - 1.0, 1e6 + 0.0, 1e6 + 0.0, 1e6 - 0.9999),
        (5e6 + 2.0, -5e6 + 0.5, 5e6 - 1.0, -5e6 + 2.5, 5e6 - 2.0, -5e6 - 1.0, 5e6 + 0.5, -5e6 - 1.5),
    ]
    ic_prv = [
        (-2e6 + 1.5, 3e6 + 0.2, -2e6 - 0.5, 3e6 + 1.8, -2e6 - 1.5, 3e6 - 0.3, -2e6 + 0.2, 3e6 - 1.2),
        (8e6 + 1.0, 8e6 + 0.0, 8e6 + 0.0, 8e6 + 1.0, 8e6 - 1.0, 8e6 + 0.0, 8e6 + 0.0, 8e6 - 0.9995),
    ]
    def _ic_in(qs):
        return "\n".join([str(len(qs)), *[f"{a:.17g} {b:.17g} {c:.17g} {d:.17g} {e:.17g} {f:.17g} {g:.17g} {h:.17g} {_dec60_incircle_shifted(a,b,c,d,e,f,g,h):.17g}" for a,b,c,d,e,f,g,h in qs]]) + "\n"
    specs.append({
        "name": "w2_ulp_incircle_pred_c", "subtrack": "ulp_incircle_c", "lang": "c",
        "desc": "2D geometric incircle predicate using unshifted x^2+y^2 norms suffering catastrophic cancellation at 1e6 coordinate offsets -> local-origin shift + extended precision in C",
        "edit_file": "stable.c", "starter_files": {"stable.c": t3_2_starter, "main.c": t3_2_drv},
        "gold_files": {"stable.c": t3_2_gold}, "neg_files": {"stable.c": t3_2_starter},
        "locked_driver": {"main.c": t3_2_drv}, "target_contract": _contract_c("main.c", ["stable.c"]),
        "pub_cases": [_make_text_case(_ic_in(ic_pub), {"max_ulp": 0})],
        "priv_cases": [_make_text_case(_ic_in(ic_prv), {"max_ulp": 0})],
    })

    # 3. C++ Ill-Conditioned Tall Least Squares (Normal Equations A^T A -> Householder QR)
    t3_3_starter = r"""#include <cmath>
#include <vector>
std::vector<double> solve_lsq_cpp(int m, int n, const std::vector<double>& A, const std::vector<double>& b) {
    std::vector<double> M(n * n, 0.0), rhs(n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < m; ++k) rhs[i] += A[k * n + i] * b[k];
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < m; ++k) M[i * n + j] += A[k * n + i] * A[k * n + j];
    }
    for (int i = 0; i < n; ++i) {
        int piv = i;
        for (int r = i + 1; r < n; ++r) if (std::fabs(M[r * n + i]) > std::fabs(M[piv * n + i])) piv = r;
        for (int c = i; c < n; ++c) std::swap(M[i * n + c], M[piv * n + c]);
        std::swap(rhs[i], rhs[piv]);
        for (int r = i + 1; r < n; ++r) {
            double f = M[r * n + i] / M[i * n + i];
            for (int c = i; c < n; ++c) M[r * n + c] -= f * M[i * n + c];
            rhs[r] -= f * rhs[i];
        }
    }
    std::vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = rhs[i];
        for (int c = i + 1; c < n; ++c) s -= M[i * n + c] * x[c];
        x[i] = s / M[i * n + i];
    }
    return x;
}
"""
    t3_3_gold = r"""#include <cmath>
#include <vector>
std::vector<double> solve_lsq_cpp(int m, int n, const std::vector<double>& A, const std::vector<double>& b) {
    std::vector<double> R = A, y = b;
    for (int k = 0; k < n; ++k) {
        double norm2 = 0.0;
        for (int i = k; i < m; ++i) norm2 += R[i * n + k] * R[i * n + k];
        double nx = std::sqrt(norm2);
        if (nx == 0.0) continue;
        double s = -std::copysign(nx, R[k * n + k]);
        double u1 = R[k * n + k] - s;
        std::vector<double> v(m - k, 1.0);
        for (int i = k + 1; i < m; ++i) v[i - k] = R[i * n + k] / u1;
        double beta = -u1 / s;
        for (int j = k; j < n; ++j) {
            double dot = 0.0;
            for (int i = k; i < m; ++i) dot += v[i - k] * R[i * n + j];
            for (int i = k; i < m; ++i) R[i * n + j] -= beta * dot * v[i - k];
        }
        double doty = 0.0;
        for (int i = k; i < m; ++i) doty += v[i - k] * y[i];
        for (int i = k; i < m; ++i) y[i] -= beta * doty * v[i - k];
    }
    std::vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < n; ++j) s -= R[i * n + j] * x[j];
        x[i] = s / R[i * n + i];
    }
    return x;
}
"""
    t3_3_drv = (
        _CPP_ULP_HELPER +
        r"""#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> solve_lsq_cpp(int m, int n, const std::vector<double>& A, const std::vector<double>& b);
int main() {
    int n; double eps;
    if (!(std::cin >> n >> eps)) return 2;
    int m = n + 1;
    std::vector<double> A(m * n, 0.0), xt(n, 0.0), b(m, 0.0);
    for (int j = 0; j < n; ++j) { std::cin >> xt[j]; A[j] = 1.0; A[(j + 1) * n + j] = eps; }
    for (int i = 0; i < m; ++i) for (int j = 0; j < n; ++j) b[i] += A[i * n + j] * xt[j];
    auto got = solve_lsq_cpp(m, n, A, b);
    unsigned long long mx = 0;
    std::printf("{\"residual_curve\": [");
    for (int j = 0; j < n; ++j) {
        unsigned long long u = (j < (int)got.size()) ? ulp_dist(got[j], xt[j]) : 1000000000000000ULL;
        if (u > mx) mx = u;
        std::printf("%s%.1f", j ? "," : "", (double)(u > 1 ? u : 1));
    }
    std::printf("], \"max_ulp\": %llu, \"max_ulp_tol\": 128}\n", mx);
    return 0;
}
"""
    )
    specs.append({
        "name": "w2_ulp_householder_qr_cpp", "subtrack": "ulp_qr_cpp", "lang": "cpp",
        "desc": "tall ill-conditioned least-squares solver in C++ forming normal equations A^T A (squaring kappa) -> Householder QR",
        "edit_file": "stable.cpp", "starter_files": {"stable.cpp": t3_3_starter, "main.cpp": t3_3_drv},
        "gold_files": {"stable.cpp": t3_3_gold}, "neg_files": {"stable.cpp": t3_3_starter},
        "locked_driver": {"main.cpp": t3_3_drv}, "target_contract": _contract_cpp("main.cpp", ["stable.cpp"]),
        "pub_cases": [_make_text_case("5 1e-7 1.0 -2.0 3.0 -1.5 2.5\n", {"max_ulp": 0})],
        "priv_cases": [_make_text_case("6 8e-8 -1.0 2.0 -3.0 4.0 -2.0 1.5\n", {"max_ulp": 0})],
    })

    # 4. Go Twice-is-Enough Modified Gram-Schmidt (CGS loses orthogonality on eps=1e-7 -> MGS2)
    t3_4_starter = (
        "package main\nimport \"math\"\n"
        "func Orthonormalize(cols [][]float64) [][]float64 {\n"
        "\tk := len(cols); m := len(cols[0]); Q := make([][]float64, k)\n"
        "\tfor j := 0; j < k; j++ {\n"
        "\t\tv := append([]float64(nil), cols[j]...)\n"
        "\t\t// Classical Gram-Schmidt: projects original cols[j] against Q[0..j-1]\n"
        "\t\tfor i := 0; i < j; i++ {\n"
        "\t\t\td := 0.0; for r := 0; r < m; r++ { d += Q[i][r] * cols[j][r] }\n"
        "\t\t\tfor r := 0; r < m; r++ { v[r] -= d * Q[i][r] }\n"
        "\t\t}\n"
        "\t\tnrm := 0.0; for r := 0; r < m; r++ { nrm += v[r] * v[r] }; nrm = math.Sqrt(nrm)\n"
        "\t\tfor r := 0; r < m; r++ { v[r] /= nrm }\n"
        "\t\tQ[j] = v\n"
        "\t}\n\treturn Q\n}\n"
    )
    t3_4_gold = (
        "package main\nimport \"math\"\n"
        "func Orthonormalize(cols [][]float64) [][]float64 {\n"
        "\tk := len(cols); m := len(cols[0]); Q := make([][]float64, k)\n"
        "\tfor j := 0; j < k; j++ {\n"
        "\t\tv := append([]float64(nil), cols[j]...)\n"
        "\t\t// Twice-is-Enough Modified Gram-Schmidt (MGS2)\n"
        "\t\tfor pass := 0; pass < 2; pass++ {\n"
        "\t\t\tfor i := 0; i < j; i++ {\n"
        "\t\t\t\td := 0.0; for r := 0; r < m; r++ { d += Q[i][r] * v[r] }\n"
        "\t\t\t\tfor r := 0; r < m; r++ { v[r] -= d * Q[i][r] }\n"
        "\t\t\t}\n"
        "\t\t}\n"
        "\t\tnrm := 0.0; for r := 0; r < m; r++ { nrm += v[r] * v[r] }; nrm = math.Sqrt(nrm)\n"
        "\t\tfor r := 0; r < m; r++ { v[r] /= nrm }\n"
        "\t\tQ[j] = v\n"
        "\t}\n\treturn Q\n}\n"
    )
    t3_4_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n" + _GO_ULP_HELPER +
        "type Inp struct { Eps float64; K int }\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tm := d.K + 2; cols := make([][]float64, d.K)\n"
        "\tfor j := 0; j < d.K; j++ { c := make([]float64, m); c[0] = 1.0; c[1] = 0.5; c[j+2] = d.Eps; cols[j] = c }\n"
        "\tQ := Orthonormalize(cols)\n"
        "\tmx := 0.0; curve := make([]float64, 0)\n"
        "\tfor i := 0; i < d.K; i++ {\n"
        "\t\tfor j := 0; j < d.K; j++ {\n"
        "\t\t\tdot := 0.0; for r := 0; r < m; r++ { dot += Q[i][r] * Q[j][r] }\n"
        "\t\t\ttgt := 0.0; if i == j { tgt = 1.0 }\n"
        "\t\t\tu := ulpDist(1.0+math.Abs(dot-tgt), 1.0)\n"
        "\t\t\tif u > mx { mx = u }\n"
        "\t\t\tcurve = append(curve, math.Max(u, 1.0))\n"
        "\t\t}\n"
        "\t}\n"
        "\tout, _ := json.Marshal(map[string]any{\"max_ulp\": mx, \"max_ulp_tol\": 64, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    specs.append({
        "name": "w2_ulp_mgs2_reorth_go", "subtrack": "ulp_mgs2_go", "lang": "go",
        "desc": "Classical Gram-Schmidt losing orthogonality on nearly-collinear vectors -> Twice-is-Enough Modified Gram-Schmidt (MGS2) in Go",
        "edit_file": "stable.go", "starter_files": {"stable.go": t3_4_starter, "main.go": t3_4_drv},
        "gold_files": {"stable.go": t3_4_gold}, "neg_files": {"stable.go": t3_4_starter},
        "locked_driver": {"main.go": t3_4_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"Eps": 1e-7, "K": 6}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"Eps": 5e-8, "K": 7}, {"max_ulp": 0})],
    })

    # 5. C log(1 - exp(-a)) Machler Branch Stability
    t3_5_starter = (
        "#include <math.h>\n"
        "double log1mexp_val(double a) {\n"
        "    return log(1.0 - exp(-a));\n"
        "}\n"
    )
    t3_5_gold = (
        "#include <math.h>\n"
        "double log1mexp_val(double a) {\n"
        "    if (a <= 0.6931471805599453) return log(-expm1(-a));\n"
        "    return log1p(-exp(-a));\n"
        "}\n"
    )
    t3_5_drv = (
        "#include <math.h>\n#include <stdio.h>\n" + _C_ULP_HELPER +
        "extern double log1mexp_val(double a);\n"
        "int main(void) {\n"
        "    int nc; if (scanf(\"%d\", &nc) != 1) return 2;\n"
        "    unsigned long long mx = 0; printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i < nc; i++) {\n"
        "        double a, ref; scanf(\"%lf %lf\", &a, &ref);\n"
        "        unsigned long long u = ulp_dist(log1mexp_val(a), ref);\n"
        "        if (u > mx) mx = u; printf(\"%s%.1f\", i ? \",\" : \"\", (double)(u > 1 ? u : 1));\n"
        "    }\n"
        "    printf(\"], \\\"max_ulp\\\": %llu, \\\"max_ulp_tol\\\": 8}\\n\", mx);\n"
        "    return 0;\n}\n"
    )
    l5_pub = [1e-12, 1e-10, 0.5, 20.0, 38.0]
    l5_prv = [3e-13, 2e-11, 0.7, 25.0, 42.0]
    def _l5_in(xs):
        return "\n".join([str(len(xs)), *[f"{x:.17g} {_dec60_log1mexp(x):.17g}" for x in xs]]) + "\n"
    specs.append({
        "name": "w2_ulp_log1mexp_c", "subtrack": "ulp_log1mexp_c", "lang": "c",
        "desc": "log(1 - exp(-a)) losing precision at tiny a=1e-12 and large a=40 -> Machler expm1/log1p branch in C",
        "edit_file": "stable.c", "starter_files": {"stable.c": t3_5_starter, "main.c": t3_5_drv},
        "gold_files": {"stable.c": t3_5_gold}, "neg_files": {"stable.c": t3_5_starter},
        "locked_driver": {"main.c": t3_5_drv}, "target_contract": _contract_c("main.c", ["stable.c"]),
        "pub_cases": [_make_text_case(_l5_in(l5_pub), {"max_ulp": 0})],
        "priv_cases": [_make_text_case(_l5_in(l5_prv), {"max_ulp": 0})],
    })

    # 6. Python Scaled Complementary Error Function erfcx(x) for Large x (overflow -> Laplace Continued Fraction)
    t3_6_starter = (
        "import math\n"
        "def erfcx_val(x):\n"
        "    return math.exp(x * x) * math.erfc(x)\n"
    )
    t3_6_gold = (
        "import math\n"
        "def erfcx_val(x):\n"
        "    if x < 10.0:\n"
        "        return math.exp(x * x) * math.erfc(x)\n"
        "    # Laplace continued fraction for erfcx(x) = 1 / (sqrt(pi) * (x + 0.5/(x + 1/(x + ...))))\n"
        "    cf = 0.0\n"
        "    for k in range(48, 0, -1):\n"
        "        cf = (0.5 * k) / (x + cf)\n"
        "    return 1.0 / (math.sqrt(math.pi) * (x + cf))\n"
    )
    t3_6_drv = (
        "import json, sys\nsys.path.insert(0, '/target')\nimport stable\n" + _PY_ULP_HELPER +
        "d = json.loads(sys.stdin.read())\n"
        "ulps = []\n"
        "for x, r in zip(d['xs'], d['refs']):\n"
        "    try:\n"
        "        v = stable.erfcx_val(x)\n"
        "    except OverflowError:\n"
        "        v = float('inf')\n"
        "    ulps.append(ulp_dist(v, r))\n"
        "print(json.dumps({'max_ulp': max(ulps), 'max_ulp_tol': 8, 'residual_curve': [max(float(u), 1.0) for u in ulps]}))\n"
    )
    e6_pub = [30.0, 60.0, 150.0, 400.0]
    e6_prv = [35.0, 80.0, 220.0, 600.0]
    specs.append({
        "name": "w2_ulp_erfcx_large_py", "subtrack": "ulp_erfcx_py", "lang": "python",
        "desc": "scaled complementary error function erfcx(x)=exp(x^2)*erfc(x) overflowing to NaN for x >= 30 -> Laplace continued fraction in Python",
        "edit_file": "stable.py", "starter_files": {"stable.py": t3_6_starter, "driver.py": t3_6_drv},
        "gold_files": {"stable.py": t3_6_gold}, "neg_files": {"stable.py": t3_6_starter},
        "locked_driver": {"driver.py": t3_6_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"xs": e6_pub, "refs": [_dec60_erfcx_large(x) for x in e6_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"xs": e6_prv, "refs": [_dec60_erfcx_large(x) for x in e6_prv]}, {"max_ulp": 0})],
    })

    # 7. JS Kahan 3D Small-Angle Between Nearly-Parallel Vectors (acos cancellation -> 2*atan2)
    t3_7_starter = (
        "'use strict';\n"
        "function vecAngle3d(u, v) {\n"
        "  const dot = u[0]*v[0] + u[1]*v[1] + u[2]*v[2];\n"
        "  const nu = Math.hypot(u[0], u[1], u[2]), nv = Math.hypot(v[0], v[1], v[2]);\n"
        "  return Math.acos(Math.max(-1.0, Math.min(1.0, dot / (nu * nv))));\n"
        "}\nmodule.exports = { vecAngle3d };\n"
    )
    t3_7_gold = (
        "'use strict';\n"
        "function vecAngle3d(u, v) {\n"
        "  const nu = Math.hypot(u[0], u[1], u[2]), nv = Math.hypot(v[0], v[1], v[2]);\n"
        "  const dx = nv*u[0] - nu*v[0], dy = nv*u[1] - nu*v[1], dz = nv*u[2] - nu*v[2];\n"
        "  const sx = nv*u[0] + nu*v[0], sy = nv*u[1] + nu*v[1], sz = nv*u[2] + nu*v[2];\n"
        "  return 2.0 * Math.atan2(Math.hypot(dx, dy, dz), Math.hypot(sx, sy, sz));\n"
        "}\nmodule.exports = { vecAngle3d };\n"
    )
    t3_7_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/stable.js');\n" + _JS_ULP_HELPER +
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const ulps = d.pairs.map(([u, v], i) => ulpDist(s.vecAngle3d(u, v), d.refs[i]));\n"
        "console.log(JSON.stringify({ max_ulp: Math.max(...ulps), max_ulp_tol: 16, residual_curve: ulps.map(x => Math.max(x, 1)) }));\n"
    )
    a7_pub = [([1.0, 2.0, 0.0], [1.0, 2.0, 1e-8]), ([2.0, -1.0, 0.0], [2.0, -1.0, 3e-9])]
    a7_prv = [([3.0, 1.0, 0.0], [3.0, 1.0, 2e-8]), ([0.5, 4.0, 0.0], [0.5, 4.0, 5e-9])]
    specs.append({
        "name": "w2_ulp_kahan_angle3d_js", "subtrack": "ulp_angle3d_js", "lang": "javascript",
        "desc": "3D vector angle via acos(dot/(|u||v|)) collapsing for nearly-parallel vectors -> Kahan 2*atan2 formula in JavaScript",
        "edit_file": "stable.js", "starter_files": {"stable.js": t3_7_starter, "driver.js": t3_7_drv},
        "gold_files": {"stable.js": t3_7_gold}, "neg_files": {"stable.js": t3_7_starter},
        "locked_driver": {"driver.js": t3_7_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"pairs": a7_pub, "refs": [_dec60_angle3d(u, v) for u, v in a7_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"pairs": a7_prv, "refs": [_dec60_angle3d(u, v) for u, v in a7_prv]}, {"max_ulp": 0})],
    })

    # 8. C++ Ogita-Rump-Oishi Dot2 Compensated Ill-Conditioned Dot Product (FMA)
    t3_8_starter = r"""#include <vector>
double compensated_dot(const std::vector<double>& x, const std::vector<double>& y) {
    double s = 0.0;
    for (size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
}
"""
    t3_8_gold = r"""#include <cmath>
#include <vector>
double compensated_dot(const std::vector<double>& x, const std::vector<double>& y) {
    // Ogita-Rump-Oishi Dot2 compensated dot product using IEEE-754 FMA
    double p = 0.0, s = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double h = x[i] * y[i];
        double r = std::fma(x[i], y[i], -h);
        double np = p + h;
        double bb = np - p;
        double q = (p - (np - bb)) + (h - bb);
        p = np;
        s += q + r;
    }
    return p + s;
}
"""
    t3_8_drv = (
        _CPP_ULP_HELPER +
        r"""#include <cstdio>
#include <iostream>
#include <vector>
double compensated_dot(const std::vector<double>& x, const std::vector<double>& y);
int main() {
    int nc; if (!(std::cin >> nc)) return 2;
    unsigned long long mx = 0;
    std::printf("{\"residual_curve\": [");
    for (int c = 0; c < nc; ++c) {
        int n; double ref; std::cin >> n >> ref;
        std::vector<double> x(n), y(n);
        for (int i = 0; i < n; ++i) std::cin >> x[i];
        for (int i = 0; i < n; ++i) std::cin >> y[i];
        unsigned long long u = ulp_dist(compensated_dot(x, y), ref);
        if (u > mx) mx = u;
        std::printf("%s%.1f", c ? "," : "", (double)(u > 1 ? u : 1));
    }
    std::printf("], \"max_ulp\": %llu, \"max_ulp_tol\": 16}\n", mx);
    return 0;
}
"""
    )
    def _dot_cases(scales):
        lines = [str(len(scales))]
        for sc, tail in scales:
            xs = [sc, 1.0, -sc, 2.0, sc * 0.5, 3.0, -sc * 0.5, 4.0]
            ys = [sc, tail, sc, -0.5 * tail, sc * 0.5, 0.25 * tail, sc * 0.5, 0.125 * tail]
            ref = _dec60_dot(xs, ys)
            lines.append(f"{len(xs)} {ref:.17g}")
            lines.append(" ".join(f"{v:.17g}" for v in xs))
            lines.append(" ".join(f"{v:.17g}" for v in ys))
        return "\n".join(lines) + "\n"
    specs.append({
        "name": "w2_ulp_dot2_fma_cpp", "subtrack": "ulp_dot2_cpp", "lang": "cpp",
        "desc": "ill-conditioned cancelling dot product losing >30 bits -> Ogita-Rump-Oishi Dot2 error-free FMA accumulation in C++",
        "edit_file": "stable.cpp", "starter_files": {"stable.cpp": t3_8_starter, "main.cpp": t3_8_drv},
        "gold_files": {"stable.cpp": t3_8_gold}, "neg_files": {"stable.cpp": t3_8_starter},
        "locked_driver": {"main.cpp": t3_8_drv}, "target_contract": _contract_cpp("main.cpp", ["stable.cpp"]),
        "pub_cases": [_make_text_case(_dot_cases([(2e9, 0.375), (3e9, -0.625)]), {"max_ulp": 0})],
        "priv_cases": [_make_text_case(_dot_cases([(4e9, 0.125), (2.5e9, 0.875)]), {"max_ulp": 0})],
    })

    # 9. C Overflow-Safe log(sinh(x)) for Extreme x in [720, 5000]
    t3_9_starter = (
        "#include <math.h>\n"
        "double log_sinh_val(double x) {\n"
        "    return log(sinh(x));\n"
        "}\n"
    )
    t3_9_gold = (
        "#include <math.h>\n"
        "double log_sinh_val(double x) {\n"
        "    if (x > 20.0) return x - 0.693147180559945309417;\n"
        "    if (x > 1.0) return x - 0.693147180559945309417 + log1p(-exp(-2.0 * x));\n"
        "    return log(sinh(x));\n"
        "}\n"
    )
    t3_9_drv = (
        "#include <math.h>\n#include <stdio.h>\n" + _C_ULP_HELPER +
        "extern double log_sinh_val(double x);\n"
        "int main(void) {\n"
        "    int nc; if (scanf(\"%d\", &nc) != 1) return 2;\n"
        "    unsigned long long mx = 0; printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i < nc; i++) {\n"
        "        double x, ref; scanf(\"%lf %lf\", &x, &ref);\n"
        "        unsigned long long u = ulp_dist(log_sinh_val(x), ref);\n"
        "        if (u > mx) mx = u; printf(\"%s%.1f\", i ? \",\" : \"\", (double)(u > 1 ? u : 1));\n"
        "    }\n"
        "    printf(\"], \\\"max_ulp\\\": %llu, \\\"max_ulp_tol\\\": 8}\\n\", mx);\n"
        "    return 0;\n}\n"
    )
    s9_pub = [0.25, 2.5, 720.0, 1500.0, 4200.0]
    s9_prv = [0.1, 3.0, 800.0, 2400.0, 9000.0]
    def _s9_in(xs):
        return "\n".join([str(len(xs)), *[f"{x:.17g} {_dec60_log_sinh(x):.17g}" for x in xs]]) + "\n"
    specs.append({
        "name": "w2_ulp_log_sinh_c", "subtrack": "ulp_logsinh_c", "lang": "c",
        "desc": "log(sinh(x)) overflowing to +Inf for x > 710 -> asymptotic x - log(2) + log1p(-exp(-2x)) stabilization in C",
        "edit_file": "stable.c", "starter_files": {"stable.c": t3_9_starter, "main.c": t3_9_drv},
        "gold_files": {"stable.c": t3_9_gold}, "neg_files": {"stable.c": t3_9_starter},
        "locked_driver": {"main.c": t3_9_drv}, "target_contract": _contract_c("main.c", ["stable.c"]),
        "pub_cases": [_make_text_case(_s9_in(s9_pub), {"max_ulp": 0})],
        "priv_cases": [_make_text_case(_s9_in(s9_prv), {"max_ulp": 0})],
    })

    # 10. Go Overflow-Safe Log-Beta Function log B(a, b) (naive Gamma overflow -> Lgamma)
    t3_10_starter = (
        "package main\nimport \"math\"\n"
        "func LogBeta(a, b float64) float64 {\n"
        "\treturn math.Log(math.Gamma(a) * math.Gamma(b) / math.Gamma(a+b))\n}\n"
    )
    t3_10_gold = (
        "package main\nimport \"math\"\n"
        "func LogBeta(a, b float64) float64 {\n"
        "\tla, _ := math.Lgamma(a)\n"
        "\tlb, _ := math.Lgamma(b)\n"
        "\tlab, _ := math.Lgamma(a + b)\n"
        "\treturn la + lb - lab\n}\n"
    )
    t3_10_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n" + _GO_ULP_HELPER +
        "type Inp struct { Pairs [][2]float64; Refs []float64 }\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tmx := 0.0; curve := make([]float64, 0, len(d.Pairs))\n"
        "\tfor i, p := range d.Pairs {\n"
        "\t\tu := ulpDist(LogBeta(p[0], p[1]), d.Refs[i])\n"
        "\t\tif u > mx { mx = u }; curve = append(curve, math.Max(u, 1.0))\n"
        "\t}\n"
        "\tout, _ := json.Marshal(map[string]any{\"max_ulp\": mx, \"max_ulp_tol\": 16, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    b10_pub = [[200.0, 250.0], [500.0, 300.0], [1200.0, 800.0]]
    b10_prv = [[180.0, 400.0], [750.0, 650.0], [2000.0, 1500.0]]
    def _ref_lbeta(a, b):
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    specs.append({
        "name": "w2_ulp_log_beta_go", "subtrack": "ulp_logbeta_go", "lang": "go",
        "desc": "log-Beta function overflowing Gamma(a)*Gamma(b)/Gamma(a+b) to NaN at a,b >= 180 -> log-domain Lgamma in Go",
        "edit_file": "stable.go", "starter_files": {"stable.go": t3_10_starter, "main.go": t3_10_drv},
        "gold_files": {"stable.go": t3_10_gold}, "neg_files": {"stable.go": t3_10_starter},
        "locked_driver": {"main.go": t3_10_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"Pairs": b10_pub, "Refs": [_ref_lbeta(a, b) for a, b in b10_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"Pairs": b10_prv, "Refs": [_ref_lbeta(a, b) for a, b in b10_prv]}, {"max_ulp": 0})],
    })

    # 11. Python Depressed Cubic Real Root (naive Cardano subtraction cancels -> rationalized Cardano + Halley polish)
    t3_11_starter = (
        "import math\n"
        "def cbrt(v):\n"
        "    return math.copysign(abs(v) ** (1.0 / 3.0), v)\n"
        "def cubic_real_root(p, q):\n"
        "    disc = (0.5 * q) ** 2 + (p / 3.0) ** 3\n"
        "    s = math.sqrt(disc)\n"
        "    return cbrt(-0.5 * q + s) + cbrt(-0.5 * q - s)\n"
    )
    t3_11_gold = (
        "import math\n"
        "def cubic_real_root(p, q):\n"
        "    # Avoid catastrophic cancellation in Cardano when p > 0 is large via rationalized form + Newton/Halley polish\n"
        "    hq = 0.5 * q\n"
        "    s = math.hypot(hq, (p / 3.0) ** 1.5)\n"
        "    w = -hq - math.copysign(s, hq)\n"
        "    u = math.copysign(abs(w) ** (1.0 / 3.0), w)\n"
        "    # u^3 + v^3 = -q, u*v = -p/3 => u + v = -q / (u^2 - u*v + v^2) = -q / (u^2 + p/3 + (p/(3u))^2)\n"
        "    if abs(u) > 0.0:\n"
        "        v = -p / (3.0 * u)\n"
        "        x = -q / (u * u - u * v + v * v)\n"
        "    else:\n"
        "        x = 0.0\n"
        "    for _ in range(4):\n"
        "        f = x * x * x + p * x + q\n"
        "        df = 3.0 * x * x + p\n"
        "        x -= f / df\n"
        "    return x\n"
    )
    t3_11_drv = (
        "import json, sys\nsys.path.insert(0, '/target')\nimport stable\n" + _PY_ULP_HELPER +
        "d = json.loads(sys.stdin.read())\n"
        "ulps = [ulp_dist(stable.cubic_real_root(p, q), r) for (p, q), r in zip(d['cases'], d['refs'])]\n"
        "print(json.dumps({'max_ulp': max(ulps), 'max_ulp_tol': 8, 'residual_curve': [max(float(u), 1.0) for u in ulps]}))\n"
    )
    c11_pub = [(1e8, 1.0), (5e7, -2.5), (2e9, 0.75)]
    c11_prv = [(3e8, -1.2), (8e8, 3.0), (1.5e9, -0.5)]
    specs.append({
        "name": "w2_ulp_depressed_cubic_py", "subtrack": "ulp_cubic_py", "lang": "python",
        "desc": "depressed cubic x^3 + p*x + q = 0 losing precision in naive Cardano sum for large p -> rationalized Cardano + Newton polish in Python",
        "edit_file": "stable.py", "starter_files": {"stable.py": t3_11_starter, "driver.py": t3_11_drv},
        "gold_files": {"stable.py": t3_11_gold}, "neg_files": {"stable.py": t3_11_starter},
        "locked_driver": {"driver.py": t3_11_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"cases": c11_pub, "refs": [_dec60_depressed_cubic_small(p, q) for p, q in c11_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"cases": c11_prv, "refs": [_dec60_depressed_cubic_small(p, q) for p, q in c11_prv]}, {"max_ulp": 0})],
    })

    # 12. JS Cancellation/Overflow-Safe asinh(x) for Negative & Huge Arguments
    t3_12_starter = (
        "'use strict';\n"
        "function safeAsinh(x) {\n"
        "  return Math.log(x + Math.sqrt(x * x + 1.0));\n"
        "}\nmodule.exports = { safeAsinh };\n"
    )
    t3_12_gold = (
        "'use strict';\n"
        "function safeAsinh(x) {\n"
        "  const ax = Math.abs(x), s = x < 0 ? -1.0 : 1.0;\n"
        "  if (ax > 1e8) return s * (Math.log(ax) + Math.LN2);\n"
        "  if (ax < 1e-4) return x * (1.0 - x * x / 6.0);\n"
        "  return s * Math.log1p(ax + (ax * ax) / (1.0 + Math.sqrt(1.0 + ax * ax)));\n"
        "}\nmodule.exports = { safeAsinh };\n"
    )
    t3_12_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/stable.js');\n" + _JS_ULP_HELPER +
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const ulps = d.xs.map((x, i) => ulpDist(s.safeAsinh(x), d.refs[i]));\n"
        "console.log(JSON.stringify({ max_ulp: Math.max(...ulps), max_ulp_tol: 8, residual_curve: ulps.map(u => Math.max(u, 1)) }));\n"
    )
    x12_pub = [-1e9, -1e160, 1e160, -1e-7]
    x12_prv = [-5e8, -2e170, 3e180, -3e-8]
    specs.append({
        "name": "w2_ulp_asinh_neg_js", "subtrack": "ulp_asinh_js", "lang": "javascript",
        "desc": "asinh(x) via log(x + sqrt(x^2+1)) cancelling to -Inf on negative x and overflowing on |x| > 1e154 -> sign-aware log1p/asymptotic in JS",
        "edit_file": "stable.js", "starter_files": {"stable.js": t3_12_starter, "driver.js": t3_12_drv},
        "gold_files": {"stable.js": t3_12_gold}, "neg_files": {"stable.js": t3_12_starter},
        "locked_driver": {"driver.js": t3_12_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"xs": x12_pub, "refs": [math.asinh(x) for x in x12_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"xs": x12_prv, "refs": [math.asinh(x) for x in x12_prv]}, {"max_ulp": 0})],
    })

    # 13. Go Equilibrated Cholesky Solver for Diagonally-Imbalanced SPD Systems (1e-12 to 1e12)
    t3_13_starter = (
        "package main\n"
        "func SolveImbalancedSPD(A [][]float64, b []float64) []float64 {\n"
        "\t// Naive unpivoted/unscaled Gaussian elimination on raw A with 1e20 diagonal spread\n"
        "\tn := len(b)\n"
        "\tM := make([][]float64, n); rhs := append([]float64(nil), b...)\n"
        "\tfor i := 0; i < n; i++ { M[i] = append([]float64(nil), A[i]...) }\n"
        "\t// Naive Jacobi iteration (fails to converge cleanly under extreme diagonal imbalance)\n"
        "\tx := make([]float64, n)\n"
        "\tfor it := 0; it < 20; it++ {\n"
        "\t\txn := make([]float64, n)\n"
        "\t\tfor i := 0; i < n; i++ {\n"
        "\t\t\ts := rhs[i]\n"
        "\t\t\tfor j := 0; j < n; j++ { if j != i { s -= M[i][j] * x[j] } }\n"
        "\t\t\txn[i] = s / M[i][i]\n"
        "\t\t}\n"
        "\t\tx = xn\n"
        "\t}\n\treturn x\n}\n"
    )
    t3_13_gold = (
        "package main\nimport \"math\"\n"
        "func SolveImbalancedSPD(A [][]float64, b []float64) []float64 {\n"
        "\tn := len(b)\n"
        "\t// Symmetric diagonal equilibration: B = D^{-1/2} A D^{-1/2}, y_rhs = D^{-1/2} b\n"
        "\td := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ { d[i] = 1.0 / math.Sqrt(A[i][i]) }\n"
        "\tB := make([][]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tB[i] = make([]float64, n)\n"
        "\t\tfor j := 0; j < n; j++ { B[i][j] = A[i][j] * d[i] * d[j] }\n"
        "\t}\n"
        "\t// Cholesky factorization L L^T = B\n"
        "\tL := make([][]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tL[i] = make([]float64, n)\n"
        "\t\tfor j := 0; j <= i; j++ {\n"
        "\t\t\ts := B[i][j]\n"
        "\t\t\tfor k := 0; k < j; k++ { s -= L[i][k] * L[j][k] }\n"
        "\t\t\tif i == j { L[i][j] = math.Sqrt(s) } else { L[i][j] = s / L[j][j] }\n"
        "\t\t}\n"
        "\t}\n"
        "\tsolveB := func(rhs []float64) []float64 {\n"
        "\t\ty := make([]float64, n)\n"
        "\t\tfor i := 0; i < n; i++ {\n"
        "\t\t\ts := rhs[i]\n\t\t\tfor k := 0; k < i; k++ { s -= L[i][k] * y[k] }\n\t\t\ty[i] = s / L[i][i]\n"
        "\t\t}\n"
        "\t\tz := make([]float64, n)\n"
        "\t\tfor i := n - 1; i >= 0; i-- {\n"
        "\t\t\ts := y[i]\n\t\t\tfor k := i + 1; k < n; k++ { s -= L[k][i] * z[k] }\n\t\t\tz[i] = s / L[i][i]\n"
        "\t\t}\n\t\treturn z\n"
        "\t}\n"
        "\trb := make([]float64, n)\n\tfor i := 0; i < n; i++ { rb[i] = d[i] * b[i] }\n"
        "\tz := solveB(rb)\n"
        "\t// One step of iterative refinement in equilibrated space\n"
        "\tres := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\ts := rb[i]\n\t\tfor j := 0; j < n; j++ { s -= B[i][j] * z[j] }\n\t\tres[i] = s\n"
        "\t}\n"
        "\tdz := solveB(res)\n"
        "\tx := make([]float64, n)\n\tfor i := 0; i < n; i++ { x[i] = d[i] * (z[i] + dz[i]) }\n"
        "\treturn x\n}\n"
    )
    t3_13_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n" + _GO_ULP_HELPER +
        "type Inp struct { Scales []float64; UTrue []float64 }\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tn := len(d.Scales)\n"
        "\tA := make([][]float64, n); xTrue := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\txTrue[i] = d.UTrue[i] / d.Scales[i]\n"
        "\t\tA[i] = make([]float64, n)\n"
        "\t\tfor j := 0; j < n; j++ {\n"
        "\t\t\tbase := 0.0\n\t\t\tif i == j { base = 2.0 } else if i-j == 1 || j-i == 1 { base = 0.85 }\n"
        "\t\t\tA[i][j] = base * d.Scales[i] * d.Scales[j]\n"
        "\t\t}\n"
        "\t}\n"
        "\tb := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ { for j := 0; j < n; j++ { b[i] += A[i][j] * xTrue[j] } }\n"
        "\tgot := SolveImbalancedSPD(A, b)\n"
        "\tmx := 0.0; curve := make([]float64, 0, n)\n"
        "\tfor i := 0; i < n; i++ { u := ulpDist(got[i], xTrue[i]); if u > mx { mx = u }; curve = append(curve, math.Max(u, 1.0)) }\n"
        "\tout, _ := json.Marshal(map[string]any{\"max_ulp\": mx, \"max_ulp_tol\": 64, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    specs.append({
        "name": "w2_ulp_equil_cholesky_go", "subtrack": "ulp_equil_chol_go", "lang": "go",
        "desc": "diagonally imbalanced SPD system (1e-8..1e8 scale spread) -> symmetric diagonal equilibration + Cholesky + iterative refinement in Go",
        "edit_file": "stable.go", "starter_files": {"stable.go": t3_13_starter, "main.go": t3_13_drv},
        "gold_files": {"stable.go": t3_13_gold}, "neg_files": {"stable.go": t3_13_starter},
        "locked_driver": {"main.go": t3_13_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"Scales": [1e-6, 1e-3, 1.0, 1e3, 1e6], "UTrue": [1.5, -2.0, 0.75, -1.25, 2.5]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"Scales": [1e-7, 1e-4, 1e-1, 1e2, 1e5, 1e8], "UTrue": [-1.0, 2.5, -0.5, 1.75, -2.25, 0.5]}, {"max_ulp": 0})],
    })

    return specs


def mine_track3_ulp_stability_repair(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t3_math_stats_geom", []) + pools.get("t5_kernels_pseudo", []) + pools.get("t1_solvers", []),
        used_repos,
    )
    slug_idx = 0

    for spec in [s for s in _track3_specs() if s["name"] not in done_specs]:
        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                all_cases = spec["pub_cases"] + spec["priv_cases"]
                base_m = measure_driver_metrics_live(
                    spec["starter_files"], spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                gold_cand = {**spec["starter_files"], **spec["gold_files"]}
                gold_m = measure_driver_metrics_live(
                    gold_cand, spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                b_ulp = max(float(m["max_ulp"]) for m in base_m)
                g_ulp = max(float(m["max_ulp"]) for m in gold_m)
                tol_ulp = min(float(m["max_ulp_tol"]) for m in gold_m)
                if b_ulp < 1e4 or g_ulp > tol_ulp:
                    raise RuntimeError(f"{spec['name']}: ULP contrast failed b_ulp={b_ulp:.1e} g_ulp={g_ulp:.1f} tol={tol_ulp}")

                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"ulp/{spec['edit_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"ulp/{dn}"] = dc

                    tid = f"s8aw2-t3-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"src://ulp/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 100},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK3_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "ulp_stability_repair",
                    "engine_family": f"numerical_ulp_w2_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-2 ULP / Mixed-Precision Numerical Stability Repair on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Repair `dst://{spec['edit_file']}` ({spec['desc']}) against 60-digit exact reference truth.\n"
                        f"The baseline suffers worst-case error `~{b_ulp:.2e}` ULPs; reduce `max_ulp <= {int(tol_ulp)}` "
                        f"(continuous log-ULP reward up to 1.40 in `NumericalOptLoopEnv`).\n"
                        f"Run `repo.run_test`, read `dst://{spec['edit_file']}` and `src://ulp/`, apply the numerically stable reformulation via `<write_file>`, re-verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "ulp_stability_repair",
                            "target_tol": 1e-12,
                            "baseline_ulp": b_ulp,
                            "locked_driver": spec["locked_driver"],
                            "driver_contract": spec["target_contract"],
                        },
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` to measure baseline catastrophic ULP error.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the ULP harness, and upstream `{slug}` code.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Baseline loses precision ({b_ulp:.1e} ULPs). Implement the cancellation/overflow-free reformulation in `dst://{spec['edit_file']}`.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Re-run `repo.run_test` to confirm `max_ulp` drops to <= target tolerance.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "ULP error repaired cleanly with high log-ULP bonus. Submit.", "submit": f"Repaired floating-point stability in `dst://{spec['edit_file']}` for `{slug}`, reducing worst-case ULP error from {b_ulp:.2e} to {g_ulp:.0f} (<= {int(tol_ulp)})."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: submit unmodified unstable starter.", "submit": "Negative control unstable kernel."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T3 {len(records):2d}/13] {tid} ({spec['lang']} / {oss_lang}, ULP {b_ulp:.1e} -> {g_ulp:.0f})", flush=True)
                break
            except Exception as exc:
                print(f"  [T3 SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 4 — Multi-Output Analytical Jacobians, Hessians & Reverse-Mode Adjoints
#           (13 tasks: 3 C++, 3 C, 2 Go, 3 Python, 2 JS -> 10 train / 3 dev)
# =============================================================================

def _make_py_abba_adjoint_driver(fn_name: str, reps: int = 16) -> str:
    return (
        "import importlib.util, json, math, sys, time\n"
        "sys.path.insert(0, '/target')\n"
        "import adjoint\n"
        "spec = importlib.util.spec_from_file_location('ref_adj', '/target/_baseline_src/kernels/adjoint_ref.py')\n"
        "ref_mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ref_mod)\n"
        "d = json.loads(sys.stdin.read())\n"
        f"ref = getattr(ref_mod, '{fn_name}')(d)\n"
        f"got = getattr(adjoint, '{fn_name}')(d)\n"
        "if not isinstance(got, list) or len(got) != len(ref) or any(not math.isfinite(x) for x in got):\n"
        "    print(json.dumps({'l2_err': 1.0, 'speedup': 1.0})); sys.exit(0)\n"
        "e2 = sum((a - b) ** 2 for a, b in zip(got, ref))\n"
        "r2 = max(sum(b * b for b in ref), 1e-24)\n"
        "l2 = math.sqrt(e2) / math.sqrt(r2)\n"
        "tb = 0.0; tc = 0.0\n"
        f"for rep in range({reps}):\n"
        "    if rep % 2 == 0:\n"
        f"        t0 = time.perf_counter(); getattr(ref_mod, '{fn_name}')(d); t1 = time.perf_counter(); getattr(adjoint, '{fn_name}')(d); t2 = time.perf_counter()\n"
        "        tb += t1 - t0; tc += t2 - t1\n"
        "    else:\n"
        f"        t0 = time.perf_counter(); getattr(adjoint, '{fn_name}')(d); t1 = time.perf_counter(); getattr(ref_mod, '{fn_name}')(d); t2 = time.perf_counter()\n"
        "        tc += t1 - t0; tb += t2 - t1\n"
        "print(json.dumps({'l2_err': l2, 'speedup': round(tb / max(tc, 1e-9), 4)}))\n"
    )


def _make_js_abba_adjoint_driver(fn_name: str, reps: int = 20) -> str:
    return (
        "'use strict';\n"
        "const fs = require('fs');\n"
        "const adj = require('/target/adjoint.js');\n"
        "const refMod = require('/target/_baseline_src/kernels/adjoint_ref.js');\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        f"const ref = refMod.{fn_name}(d);\n"
        f"const got = adj.{fn_name}(d);\n"
        "if (!Array.isArray(got) || got.length !== ref.length || !got.every(Number.isFinite)) {\n"
        "  console.log(JSON.stringify({ l2_err: 1.0, speedup: 1.0 })); process.exit(0);\n"
        "}\n"
        "let e2 = 0, r2 = 0;\n"
        "for (let i = 0; i < ref.length; i++) { const df = got[i] - ref[i]; e2 += df * df; r2 += ref[i] * ref[i]; }\n"
        "const l2 = Math.sqrt(e2) / Math.sqrt(Math.max(r2, 1e-24));\n"
        "let tb = 0n, tc = 0n;\n"
        f"for (let rep = 0; rep < {reps}; rep++) {{\n"
        "  if (rep % 2 === 0) {\n"
        f"    const t0 = process.hrtime.bigint(); refMod.{fn_name}(d); const t1 = process.hrtime.bigint(); adj.{fn_name}(d); const t2 = process.hrtime.bigint();\n"
        "    tb += (t1 - t0); tc += (t2 - t1);\n"
        "  } else {\n"
        f"    const t0 = process.hrtime.bigint(); adj.{fn_name}(d); const t1 = process.hrtime.bigint(); refMod.{fn_name}(d); const t2 = process.hrtime.bigint();\n"
        "    tc += (t1 - t0); tb += (t2 - t1);\n"
        "  }\n"
        "}\n"
        "const sp = Number(tb) / Math.max(Number(tc), 1);\n"
        "console.log(JSON.stringify({ l2_err: l2, speedup: Math.round(sp * 10000) / 10000 }));\n"
    )


def _track4_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. C++ 3-Link 3D Articulated Robot Arm Forward Kinematics Multi-Output Jacobian VJP
    t4_1_fd = r"""#include <cmath>
#include <vector>
static double fk_batch_loss(const std::vector<double>& q, const std::vector<double>& L, const std::vector<double>& w) {
    int n = (int)q.size() / 3;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double a = q[3*i], b = q[3*i+1], c = q[3*i+2];
        double r = L[0] * std::cos(b) + L[1] * std::cos(b + c);
        double x = r * std::cos(a), y = r * std::sin(a), z = L[0] * std::sin(b) + L[1] * std::sin(b + c);
        acc += w[3*i] * x + w[3*i+1] * y + w[3*i+2] * z;
    }
    return acc;
}
std::vector<double> compute_vjp(const std::vector<double>& q, const std::vector<double>& L, const std::vector<double>& w) {
    double eps = 1e-6;
    std::vector<double> tmp = q, g(q.size(), 0.0);
    for (size_t i = 0; i < q.size(); ++i) {
        double o = tmp[i];
        tmp[i] = o + eps; double fp = fk_batch_loss(tmp, L, w);
        tmp[i] = o - eps; double fm = fk_batch_loss(tmp, L, w);
        tmp[i] = o;
        g[i] = (fp - fm) / (2.0 * eps);
    }
    return g;
}
"""
    t4_1_gold = r"""#include <cmath>
#include <vector>
std::vector<double> compute_vjp(const std::vector<double>& q, const std::vector<double>& L, const std::vector<double>& w) {
    int n = (int)q.size() / 3;
    std::vector<double> g(q.size(), 0.0);
    for (int i = 0; i < n; ++i) {
        double a = q[3*i], b = q[3*i+1], c = q[3*i+2];
        double ca = std::cos(a), sa = std::sin(a);
        double cb = std::cos(b), sb = std::sin(b);
        double cbc = std::cos(b + c), sbc = std::sin(b + c);
        double r = L[0] * cb + L[1] * cbc;
        double dr_db = -L[0] * sb - L[1] * sbc;
        double dr_dc = -L[1] * sbc;
        double dz_db = L[0] * cb + L[1] * cbc;
        double dz_dc = L[1] * cbc;
        double wx = w[3*i], wy = w[3*i+1], wz = w[3*i+2];
        double wr = wx * ca + wy * sa;
        g[3*i] = r * (-wx * sa + wy * ca);
        g[3*i+1] = wr * dr_db + wz * dz_db;
        g[3*i+2] = wr * dr_dc + wz * dz_dc;
    }
    return g;
}
"""
    t4_1_neg = r"""#include <vector>
std::vector<double> compute_vjp(const std::vector<double>& q, const std::vector<double>& L, const std::vector<double>& w) {
    (void)L; (void)w; return std::vector<double>(q.size(), 0.0);
}
"""
    t4_1_drv = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> compute_vjp(const std::vector<double>& q, const std::vector<double>& L, const std::vector<double>& w);
static double ref_loss(const std::vector<double>& q, const std::vector<double>& L, const std::vector<double>& w) {
    int n = (int)q.size() / 3; double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double a = q[3*i], b = q[3*i+1], c = q[3*i+2];
        double r = L[0]*std::cos(b) + L[1]*std::cos(b+c);
        acc += w[3*i]*r*std::cos(a) + w[3*i+1]*r*std::sin(a) + w[3*i+2]*(L[0]*std::sin(b) + L[1]*std::sin(b+c));
    }
    return acc;
}
static std::vector<double> ref_fd(const std::vector<double>& q, const std::vector<double>& L, const std::vector<double>& w) {
    double eps = 1e-6; std::vector<double> tmp = q, g(q.size(), 0.0);
    for (size_t i = 0; i < q.size(); ++i) {
        double o = tmp[i]; tmp[i] = o + eps; double fp = ref_loss(tmp, L, w);
        tmp[i] = o - eps; double fm = ref_loss(tmp, L, w); tmp[i] = o;
        g[i] = (fp - fm) / (2.0 * eps);
    }
    return g;
}
int main() {
    int n; if (!(std::cin >> n)) return 2;
    std::vector<double> q(3*n), L = {1.3, 0.9}, w(3*n);
    for (int i = 0; i < 3*n; ++i) { q[i] = 0.25 + 0.17 * std::sin(i + 1.0); w[i] = std::cos(0.4 * (i + 1.0)); }
    auto gr = ref_fd(q, L, w), gc = compute_vjp(q, L, w);
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < gr.size(); ++i) { double d = gc[i] - gr[i]; e2 += d * d; r2 += gr[i] * gr[i]; }
    double l2 = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    double tb = 0.0, tc = 0.0; volatile double sink = 0.0;
    for (int r = 0; r < 24; ++r) {
        if (r % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now(); auto a = ref_fd(q, L, w); sink += a[0];
            auto t1 = std::chrono::steady_clock::now(); auto b = compute_vjp(q, L, w); sink += b[0];
            auto t2 = std::chrono::steady_clock::now();
            tb += std::chrono::duration<double>(t1 - t0).count(); tc += std::chrono::duration<double>(t2 - t1).count();
        } else {
            auto t0 = std::chrono::steady_clock::now(); auto b = compute_vjp(q, L, w); sink += b[0];
            auto t1 = std::chrono::steady_clock::now(); auto a = ref_fd(q, L, w); sink += a[0];
            auto t2 = std::chrono::steady_clock::now();
            tc += std::chrono::duration<double>(t1 - t0).count(); tb += std::chrono::duration<double>(t2 - t1).count();
        }
    }
    std::printf("{\"l2_err\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", l2, tb / std::max(tc, 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_jac_3link_arm_cpp", "subtrack": "vjp_arm3d_cpp", "lang": "cpp",
        "desc": "batched 3-DOF 3D articulated robot arm forward-kinematics analytical Jacobian VJP in C++",
        "edit_file": "adjoint.cpp", "ref_file": "adjoint_ref.cpp",
        "starter_files": {"adjoint.cpp": t4_1_fd, "main.cpp": t4_1_drv},
        "gold_files": {"adjoint.cpp": t4_1_gold}, "neg_files": {"adjoint.cpp": t4_1_neg},
        "locked_driver": {"main.cpp": t4_1_drv}, "target_contract": _contract_cpp("main.cpp", ["adjoint.cpp"]),
        "pub_cases": [_make_text_case("48\n", {"l2_err": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_text_case("64\n", {"l2_err": 0.0, "speedup": 15.0})],
    })

    # 2. C Chained N-Dim Rosenbrock Exact Hessian-Vector Product H(x) v
    t4_2_fd = r"""#include <stdlib.h>
static void rosen_grad(int n, const double *x, double *g) {
    for (int i = 0; i < n; i++) g[i] = 0.0;
    for (int i = 0; i < n - 1; i++) {
        double a = x[i + 1] - x[i] * x[i];
        g[i] += -400.0 * x[i] * a - 2.0 * (1.0 - x[i]);
        g[i + 1] += 200.0 * a;
    }
}
void compute_hvp(int n, const double *x, const double *v, double *hv) {
    // Naive full Hessian via finite-difference columns then matvec
    double eps = 1e-6;
    double *tmp = (double *)malloc(n * sizeof(double));
    double *gp = (double *)malloc(n * sizeof(double));
    double *gm = (double *)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) { tmp[i] = x[i]; hv[i] = 0.0; }
    for (int j = 0; j < n; j++) {
        double o = tmp[j];
        tmp[j] = o + eps; rosen_grad(n, tmp, gp);
        tmp[j] = o - eps; rosen_grad(n, tmp, gm);
        tmp[j] = o;
        for (int i = 0; i < n; i++) hv[i] += ((gp[i] - gm[i]) / (2.0 * eps)) * v[j];
    }
    free(tmp); free(gp); free(gm);
}
"""
    t4_2_gold = r"""void compute_hvp(int n, const double *x, const double *v, double *hv) {
    for (int i = 0; i < n; i++) hv[i] = 0.0;
    for (int i = 0; i < n - 1; i++) {
        double xi = x[i], xip1 = x[i + 1], vi = v[i], vip1 = v[i + 1];
        double h_ii = 1200.0 * xi * xi - 400.0 * xip1 + 2.0;
        double h_ij = -400.0 * xi;
        hv[i] += h_ii * vi + h_ij * vip1;
        hv[i + 1] += h_ij * vi + 200.0 * vip1;
    }
}
"""
    t4_2_neg = "void compute_hvp(int n, const double *x, const double *v, double *hv) { (void)x; (void)v; for (int i = 0; i < n; i++) hv[i] = 0.0; }\n"
    t4_2_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
extern void compute_hvp(int n, const double *x, const double *v, double *hv);
static void r_grad(int n, const double *x, double *g) {
    for (int i = 0; i < n; i++) g[i] = 0.0;
    for (int i = 0; i < n - 1; i++) {
        double a = x[i+1] - x[i]*x[i];
        g[i] += -400.0*x[i]*a - 2.0*(1.0 - x[i]);
        g[i+1] += 200.0*a;
    }
}
static void ref_fd(int n, const double *x, const double *v, double *hv) {
    double eps = 1e-6;
    double *tmp = malloc(n*8), *gp = malloc(n*8), *gm = malloc(n*8);
    for (int i = 0; i < n; i++) { tmp[i] = x[i]; hv[i] = 0.0; }
    for (int j = 0; j < n; j++) {
        double o = tmp[j];
        tmp[j] = o + eps; r_grad(n, tmp, gp);
        tmp[j] = o - eps; r_grad(n, tmp, gm);
        tmp[j] = o;
        for (int i = 0; i < n; i++) hv[i] += ((gp[i] - gm[i]) / (2.0 * eps)) * v[j];
    }
    free(tmp); free(gp); free(gm);
}
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
int main(void) {
    int n; if (scanf("%d", &n) != 1) return 2;
    double *x = calloc(n, 8), *v = calloc(n, 8), *hr = calloc(n, 8), *hc = calloc(n, 8);
    for (int i = 0; i < n; i++) { x[i] = 0.8 + 0.3 * sin(i + 1.0); v[i] = cos(0.5 * (i + 1.0)); }
    ref_fd(n, x, v, hr); compute_hvp(n, x, v, hc);
    double e2 = 0, r2 = 0;
    for (int i = 0; i < n; i++) { double d = hc[i] - hr[i]; e2 += d*d; r2 += hr[i]*hr[i]; }
    double l2 = sqrt(e2) / sqrt(r2 > 1e-24 ? r2 : 1e-24);
    double tb = 0, tc = 0; volatile double sink = 0;
    for (int r = 0; r < 30; r++) {
        if (r % 2 == 0) {
            double t0 = now_s(); ref_fd(n, x, v, hr); sink += hr[0];
            double t1 = now_s(); compute_hvp(n, x, v, hc); sink += hc[0];
            double t2 = now_s(); tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); compute_hvp(n, x, v, hc); sink += hc[0];
            double t1 = now_s(); ref_fd(n, x, v, hr); sink += hr[0];
            double t2 = now_s(); tc += t1 - t0; tb += t2 - t1;
        }
    }
    printf("{\"l2_err\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", l2, tb / (tc > 1e-9 ? tc : 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_hvp_rosenbrock_nd_c", "subtrack": "hvp_rosen_c", "lang": "c",
        "desc": "N-dimensional chained Rosenbrock exact analytical Hessian-vector product H(x)v in C",
        "edit_file": "adjoint.c", "ref_file": "adjoint_ref.c",
        "starter_files": {"adjoint.c": t4_2_fd, "main.c": t4_2_drv},
        "gold_files": {"adjoint.c": t4_2_gold}, "neg_files": {"adjoint.c": t4_2_neg},
        "locked_driver": {"main.c": t4_2_drv}, "target_contract": _contract_c("main.c", ["adjoint.c"]),
        "pub_cases": [_make_text_case("64\n", {"l2_err": 0.0, "speedup": 20.0})],
        "priv_cases": [_make_text_case("96\n", {"l2_err": 0.0, "speedup": 20.0})],
    })

    # 3. Python 3D Catmull-Rom Spline Energy Reverse-Mode VJP w.r.t. Control Points
    t4_3_fd = (
        "def forward_loss(d):\n"
        "    pts, ts, tgts = d['pts'], d['ts'], d['tgts']\n"
        "    m = len(pts) // 3\n"
        "    loss = 0.0\n"
        "    for seg in range(m - 3):\n"
        "        for k, t in enumerate(ts):\n"
        "            t2 = t * t; t3 = t2 * t\n"
        "            b0 = 0.5 * (-t + 2*t2 - t3)\n"
        "            b1 = 0.5 * (2 - 5*t2 + 3*t3)\n"
        "            b2 = 0.5 * (t + 4*t2 - 3*t3)\n"
        "            b3 = 0.5 * (-t2 + t3)\n"
        "            idx = (seg * len(ts) + k) * 3\n"
        "            for c in range(3):\n"
        "                val = b0*pts[3*seg+c] + b1*pts[3*(seg+1)+c] + b2*pts[3*(seg+2)+c] + b3*pts[3*(seg+3)+c]\n"
        "                diff = val - tgts[idx + c]\n"
        "                loss += 0.5 * diff * diff\n"
        "    return loss\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; pts = list(d['pts']); g = []\n"
        "    for i in range(len(pts)):\n"
        "        pp = list(pts); pp[i] += eps; pm = list(pts); pm[i] -= eps\n"
        "        g.append((forward_loss({**d, 'pts': pp}) - forward_loss({**d, 'pts': pm})) / (2.0 * eps))\n"
        "    return g\n"
    )
    t4_3_gold = (
        "def compute_grad(d):\n"
        "    pts, ts, tgts = d['pts'], d['ts'], d['tgts']\n"
        "    m = len(pts) // 3; g = [0.0] * len(pts)\n"
        "    basis = [(0.5*(-t+2*t*t-t*t*t), 0.5*(2-5*t*t+3*t*t*t), 0.5*(t+4*t*t-3*t*t*t), 0.5*(-t*t+t*t*t)) for t in ts]\n"
        "    nt = len(ts)\n"
        "    for seg in range(m - 3):\n"
        "        p0, p1, p2, p3 = 3*seg, 3*(seg+1), 3*(seg+2), 3*(seg+3)\n"
        "        for k, (b0, b1, b2, b3) in enumerate(basis):\n"
        "            idx = (seg * nt + k) * 3\n"
        "            for c in range(3):\n"
        "                diff = (b0*pts[p0+c] + b1*pts[p1+c] + b2*pts[p2+c] + b3*pts[p3+c]) - tgts[idx + c]\n"
        "                g[p0+c] += b0 * diff; g[p1+c] += b1 * diff; g[p2+c] += b2 * diff; g[p3+c] += b3 * diff\n"
        "    return g\n"
    )
    t4_3_neg = "def compute_grad(d):\n    return [0.0] * len(d['pts'])\n"
    def _cr_case(m, nt):
        pts = [math.sin(0.3 * i) + 0.2 * i for i in range(3 * m)]
        ts = [(k + 0.5) / nt for k in range(nt)]
        tgts = [math.cos(0.2 * i) for i in range((m - 3) * nt * 3)]
        return {"pts": pts, "ts": ts, "tgts": tgts}
    specs.append({
        "name": "w2_vjp_catmull_rom_py", "subtrack": "vjp_spline3d_py", "lang": "python",
        "desc": "multi-segment 3D Catmull-Rom spline fitting loss analytical reverse-mode VJP w.r.t. control points in Python",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": t4_3_fd, "driver.py": _make_py_abba_adjoint_driver("compute_grad")},
        "gold_files": {"adjoint.py": t4_3_gold}, "neg_files": {"adjoint.py": t4_3_neg},
        "locked_driver": {"driver.py": _make_py_abba_adjoint_driver("compute_grad")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case(_cr_case(14, 5), {"l2_err": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case(_cr_case(18, 5), {"l2_err": 0.0, "speedup": 10.0})],
    })

    # 4. C++ Planar 2D Homography Reprojection Analytical Jacobian^T * r
    t4_4_fd = r"""#include <vector>
static double hom_loss(const std::vector<double>& h, const std::vector<double>& src, const std::vector<double>& dst) {
    int n = (int)src.size() / 2;
    double loss = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = src[2*i], y = src[2*i+1];
        double w = h[6]*x + h[7]*y + 1.0;
        double u = (h[0]*x + h[1]*y + h[2]) / w;
        double v = (h[3]*x + h[4]*y + h[5]) / w;
        double du = u - dst[2*i], dv = v - dst[2*i+1];
        loss += 0.5 * (du*du + dv*dv);
    }
    return loss;
}
std::vector<double> compute_hom_grad(const std::vector<double>& h, const std::vector<double>& src, const std::vector<double>& dst) {
    double eps = 1e-6;
    std::vector<double> tmp = h, g(8, 0.0);
    for (int k = 0; k < 8; ++k) {
        double o = tmp[k];
        tmp[k] = o + eps; double fp = hom_loss(tmp, src, dst);
        tmp[k] = o - eps; double fm = hom_loss(tmp, src, dst);
        tmp[k] = o;
        g[k] = (fp - fm) / (2.0 * eps);
    }
    return g;
}
"""
    t4_4_gold = r"""#include <vector>
std::vector<double> compute_hom_grad(const std::vector<double>& h, const std::vector<double>& src, const std::vector<double>& dst) {
    int n = (int)src.size() / 2;
    std::vector<double> g(8, 0.0);
    for (int i = 0; i < n; ++i) {
        double x = src[2*i], y = src[2*i+1];
        double invw = 1.0 / (h[6]*x + h[7]*y + 1.0);
        double u = (h[0]*x + h[1]*y + h[2]) * invw;
        double v = (h[3]*x + h[4]*y + h[5]) * invw;
        double du = (u - dst[2*i]) * invw;
        double dv = (v - dst[2*i+1]) * invw;
        g[0] += du * x; g[1] += du * y; g[2] += du;
        g[3] += dv * x; g[4] += dv * y; g[5] += dv;
        double dw = -(du * u + dv * v);
        g[6] += dw * x; g[7] += dw * y;
    }
    return g;
}
"""
    t4_4_neg = r"""#include <vector>
std::vector<double> compute_hom_grad(const std::vector<double>& h, const std::vector<double>& src, const std::vector<double>& dst) {
    (void)h; (void)src; (void)dst; return std::vector<double>(8, 0.0);
}
"""
    t4_4_drv = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> compute_hom_grad(const std::vector<double>& h, const std::vector<double>& src, const std::vector<double>& dst);
static double r_loss(const std::vector<double>& h, const std::vector<double>& src, const std::vector<double>& dst) {
    int n = (int)src.size() / 2; double loss = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = src[2*i], y = src[2*i+1], w = h[6]*x + h[7]*y + 1.0;
        double du = (h[0]*x + h[1]*y + h[2]) / w - dst[2*i];
        double dv = (h[3]*x + h[4]*y + h[5]) / w - dst[2*i+1];
        loss += 0.5 * (du*du + dv*dv);
    }
    return loss;
}
static std::vector<double> ref_fd(const std::vector<double>& h, const std::vector<double>& src, const std::vector<double>& dst) {
    double eps = 1e-6; std::vector<double> tmp = h, g(8, 0.0);
    for (int k = 0; k < 8; ++k) {
        double o = tmp[k]; tmp[k] = o + eps; double fp = r_loss(tmp, src, dst);
        tmp[k] = o - eps; double fm = r_loss(tmp, src, dst); tmp[k] = o;
        g[k] = (fp - fm) / (2.0 * eps);
    }
    return g;
}
int main() {
    int n; if (!(std::cin >> n)) return 2;
    std::vector<double> h = {1.05, 0.08, -0.12, -0.06, 0.98, 0.15, 0.04, -0.03};
    std::vector<double> src(2*n), dst(2*n);
    for (int i = 0; i < n; ++i) {
        src[2*i] = 0.7 * std::sin(i * 0.31); src[2*i+1] = 0.7 * std::cos(i * 0.27);
        dst[2*i] = src[2*i] * 1.1 + 0.05; dst[2*i+1] = src[2*i+1] * 0.95 - 0.04;
    }
    auto gr = ref_fd(h, src, dst), gc = compute_hom_grad(h, src, dst);
    double e2 = 0.0, r2 = 0.0;
    for (int i = 0; i < 8; ++i) { double d = gc[i] - gr[i]; e2 += d*d; r2 += gr[i]*gr[i]; }
    double l2 = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    double tb = 0.0, tc = 0.0; volatile double sink = 0.0;
    for (int r = 0; r < 40; ++r) {
        if (r % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now(); auto a = ref_fd(h, src, dst); sink += a[0];
            auto t1 = std::chrono::steady_clock::now(); auto b = compute_hom_grad(h, src, dst); sink += b[0];
            auto t2 = std::chrono::steady_clock::now();
            tb += std::chrono::duration<double>(t1 - t0).count(); tc += std::chrono::duration<double>(t2 - t1).count();
        } else {
            auto t0 = std::chrono::steady_clock::now(); auto b = compute_hom_grad(h, src, dst); sink += b[0];
            auto t1 = std::chrono::steady_clock::now(); auto a = ref_fd(h, src, dst); sink += a[0];
            auto t2 = std::chrono::steady_clock::now();
            tc += std::chrono::duration<double>(t1 - t0).count(); tb += std::chrono::duration<double>(t2 - t1).count();
        }
    }
    std::printf("{\"l2_err\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", l2, tb / std::max(tc, 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_jac_homography_cpp", "subtrack": "jac_homography_cpp", "lang": "cpp",
        "desc": "planar 2D projective homography reprojection loss analytical Jacobian-transpose residual product in C++",
        "edit_file": "adjoint.cpp", "ref_file": "adjoint_ref.cpp",
        "starter_files": {"adjoint.cpp": t4_4_fd, "main.cpp": t4_4_drv},
        "gold_files": {"adjoint.cpp": t4_4_gold}, "neg_files": {"adjoint.cpp": t4_4_neg},
        "locked_driver": {"main.cpp": t4_4_drv}, "target_contract": _contract_cpp("main.cpp", ["adjoint.cpp"]),
        "pub_cases": [_make_text_case("160\n", {"l2_err": 0.0, "speedup": 8.0})],
        "priv_cases": [_make_text_case("240\n", {"l2_err": 0.0, "speedup": 8.0})],
    })

    # 5. C Batched RMSNorm + SiLU Exact Reverse-Mode VJP
    t4_5_fd = r"""#include <math.h>
#include <stdlib.h>
static double rms_silu_loss(int n, const double *x, const double *w, const double *dy) {
    double s2 = 0.0;
    for (int i = 0; i < n; i++) s2 += x[i] * x[i];
    double inv_rms = 1.0 / sqrt(s2 / n + 1e-6);
    double loss = 0.0;
    for (int i = 0; i < n; i++) {
        double z = x[i] * inv_rms * w[i];
        double sig = 1.0 / (1.0 + exp(-z));
        loss += dy[i] * (z * sig);
    }
    return loss;
}
void rms_silu_vjp(int n, const double *x, const double *w, const double *dy, double *dx) {
    double eps = 1e-6;
    double *tmp = (double *)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) tmp[i] = x[i];
    for (int i = 0; i < n; i++) {
        double o = tmp[i];
        tmp[i] = o + eps; double fp = rms_silu_loss(n, tmp, w, dy);
        tmp[i] = o - eps; double fm = rms_silu_loss(n, tmp, w, dy);
        tmp[i] = o;
        dx[i] = (fp - fm) / (2.0 * eps);
    }
    free(tmp);
}
"""
    t4_5_gold = r"""#include <math.h>
#include <stdlib.h>
void rms_silu_vjp(int n, const double *x, const double *w, const double *dy, double *dx) {
    double s2 = 0.0;
    for (int i = 0; i < n; i++) s2 += x[i] * x[i];
    double inv_rms = 1.0 / sqrt(s2 / n + 1e-6);
    double *dz = (double *)malloc(n * sizeof(double));
    double dot_xdz = 0.0;
    for (int i = 0; i < n; i++) {
        double z = x[i] * inv_rms * w[i];
        double sig = 1.0 / (1.0 + exp(-z));
        double dsilu = sig * (1.0 + z * (1.0 - sig));
        dz[i] = dy[i] * dsilu * w[i];
        dot_xdz += x[i] * dz[i];
    }
    double coeff = (inv_rms * inv_rms * inv_rms / n) * dot_xdz;
    for (int i = 0; i < n; i++) dx[i] = dz[i] * inv_rms - coeff * x[i];
    free(dz);
}
"""
    t4_5_neg = "void rms_silu_vjp(int n, const double *x, const double *w, const double *dy, double *dx) { (void)x; (void)w; (void)dy; for (int i = 0; i < n; i++) dx[i] = 0.0; }\n"
    t4_5_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
extern void rms_silu_vjp(int n, const double *x, const double *w, const double *dy, double *dx);
static double r_loss(int n, const double *x, const double *w, const double *dy) {
    double s2 = 0; for (int i = 0; i < n; i++) s2 += x[i]*x[i];
    double inv = 1.0 / sqrt(s2/n + 1e-6), l = 0;
    for (int i = 0; i < n; i++) { double z = x[i]*inv*w[i]; l += dy[i] * z / (1.0 + exp(-z)); }
    return l;
}
static void ref_fd(int n, const double *x, const double *w, const double *dy, double *dx) {
    double eps = 1e-6, *tmp = malloc(n*8);
    for (int i = 0; i < n; i++) tmp[i] = x[i];
    for (int i = 0; i < n; i++) {
        double o = tmp[i]; tmp[i] = o + eps; double fp = r_loss(n, tmp, w, dy);
        tmp[i] = o - eps; double fm = r_loss(n, tmp, w, dy); tmp[i] = o;
        dx[i] = (fp - fm) / (2.0 * eps);
    }
    free(tmp);
}
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
int main(void) {
    int n; if (scanf("%d", &n) != 1) return 2;
    double *x = calloc(n, 8), *w = calloc(n, 8), *dy = calloc(n, 8), *gr = calloc(n, 8), *gc = calloc(n, 8);
    for (int i = 0; i < n; i++) { x[i] = sin(0.23*(i+1)); w[i] = 0.8 + 0.3*cos(0.19*i); dy[i] = cos(0.37*(i+1)); }
    ref_fd(n, x, w, dy, gr); rms_silu_vjp(n, x, w, dy, gc);
    double e2 = 0, r2 = 0;
    for (int i = 0; i < n; i++) { double d = gc[i] - gr[i]; e2 += d*d; r2 += gr[i]*gr[i]; }
    double l2 = sqrt(e2) / sqrt(r2 > 1e-24 ? r2 : 1e-24);
    double tb = 0, tc = 0; volatile double sink = 0;
    for (int r = 0; r < 30; r++) {
        if (r % 2 == 0) {
            double t0 = now_s(); ref_fd(n, x, w, dy, gr); sink += gr[0];
            double t1 = now_s(); rms_silu_vjp(n, x, w, dy, gc); sink += gc[0];
            double t2 = now_s(); tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); rms_silu_vjp(n, x, w, dy, gc); sink += gc[0];
            double t1 = now_s(); ref_fd(n, x, w, dy, gr); sink += gr[0];
            double t2 = now_s(); tc += t1 - t0; tb += t2 - t1;
        }
    }
    printf("{\"l2_err\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", l2, tb / (tc > 1e-9 ? tc : 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_vjp_rmsnorm_silu_c", "subtrack": "vjp_rmsnorm_c", "lang": "c",
        "desc": "fused RMSNorm + SiLU activation analytical reverse-mode VJP in C",
        "edit_file": "adjoint.c", "ref_file": "adjoint_ref.c",
        "starter_files": {"adjoint.c": t4_5_fd, "main.c": t4_5_drv},
        "gold_files": {"adjoint.c": t4_5_gold}, "neg_files": {"adjoint.c": t4_5_neg},
        "locked_driver": {"main.c": t4_5_drv}, "target_contract": _contract_c("main.c", ["adjoint.c"]),
        "pub_cases": [_make_text_case("64\n", {"l2_err": 0.0, "speedup": 20.0})],
        "priv_cases": [_make_text_case("96\n", {"l2_err": 0.0, "speedup": 20.0})],
    })

    # 6. Python Regularized Logistic Regression Exact Hessian-Vector Product H(w)v
    t4_6_fd = (
        "import math\n"
        "def _grad(X, y, w, lam):\n"
        "    d = len(w); g = [lam * wk for wk in w]\n"
        "    for xi, yi in zip(X, y):\n"
        "        z = sum(a * b for a, b in zip(xi, w))\n"
        "        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))\n"
        "        diff = p - yi\n"
        "        for j in range(d): g[j] += diff * xi[j]\n"
        "    return g\n\n"
        "def compute_hvp(d):\n"
        "    X, y, w, v, lam = d['X'], d['y'], d['w'], d['v'], d['lam']\n"
        "    eps = 1e-6; p = len(w); hv = [0.0] * p\n"
        "    for j in range(p):\n"
        "        wp = list(w); wp[j] += eps; wm = list(w); wm[j] -= eps\n"
        "        gp = _grad(X, y, wp, lam); gm = _grad(X, y, wm, lam)\n"
        "        for i in range(p): hv[i] += ((gp[i] - gm[i]) / (2.0 * eps)) * v[j]\n"
        "    return hv\n"
    )
    t4_6_gold = (
        "import math\n"
        "def compute_hvp(d):\n"
        "    X, w, v, lam = d['X'], d['w'], d['v'], d['lam']\n"
        "    p = len(w); hv = [lam * vj for vj in v]\n"
        "    for xi in X:\n"
        "        z = sum(a * b for a, b in zip(xi, w))\n"
        "        prob = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))\n"
        "        s = prob * (1.0 - prob) * sum(a * b for a, b in zip(xi, v))\n"
        "        for j in range(p): hv[j] += s * xi[j]\n"
        "    return hv\n"
    )
    t4_6_neg = "def compute_hvp(d):\n    return [0.0] * len(d['w'])\n"
    def _log_case(m, p):
        X = [[math.sin(0.31 * (i * p + j + 1)) for j in range(p)] for i in range(m)]
        y = [1.0 if (i % 2 == 0) else 0.0 for i in range(m)]
        w = [0.2 * math.cos(0.4 * (j + 1)) for j in range(p)]
        v = [math.sin(0.5 * (j + 1)) for j in range(p)]
        return {"X": X, "y": y, "w": w, "v": v, "lam": 0.15}
    specs.append({
        "name": "w2_hvp_logistic_l2_py", "subtrack": "hvp_logistic_py", "lang": "python",
        "desc": "L2-regularized logistic loss exact analytical Hessian-vector product H(w)v in Python",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": t4_6_fd, "driver.py": _make_py_abba_adjoint_driver("compute_hvp")},
        "gold_files": {"adjoint.py": t4_6_gold}, "neg_files": {"adjoint.py": t4_6_neg},
        "locked_driver": {"driver.py": _make_py_abba_adjoint_driver("compute_hvp")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case(_log_case(32, 14), {"l2_err": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_num_case(_log_case(40, 18), {"l2_err": 0.0, "speedup": 15.0})],
    })

    # 7. Go Unit-Quaternion Rotation Chain q * v * q^{-1} Analytical VJP
    t4_7_fd = (
        "package main\nimport \"math\"\n"
        "func quatRotLoss(q, v, u []float64) float64 {\n"
        "\tn := len(q) / 4; loss := 0.0\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tw, x, y, z := q[4*i], q[4*i+1], q[4*i+2], q[4*i+3]\n"
        "\t\tinvn := 1.0 / math.Sqrt(w*w+x*x+y*y+z*z)\n"
        "\t\tw *= invn; x *= invn; y *= invn; z *= invn\n"
        "\t\tvx, vy, vz := v[3*i], v[3*i+1], v[3*i+2]\n"
        "\t\t// t = 2 * cross(q_xyz, v); rot = v + w*t + cross(q_xyz, t)\n"
        "\t\ttx := 2.0 * (y*vz - z*vy); ty := 2.0 * (z*vx - x*vz); tz := 2.0 * (x*vy - y*vx)\n"
        "\t\trx := vx + w*tx + (y*tz - z*ty)\n"
        "\t\try := vy + w*ty + (z*tx - x*tz)\n"
        "\t\trz := vz + w*tz + (x*ty - y*tx)\n"
        "\t\tloss += u[3*i]*rx + u[3*i+1]*ry + u[3*i+2]*rz\n"
        "\t}\n\treturn loss\n}\n"
        "func ComputeQuatVJP(q, v, u []float64) []float64 {\n"
        "\teps := 1e-6; tmp := append([]float64(nil), q...); g := make([]float64, len(q))\n"
        "\tfor i := range q {\n"
        "\t\to := tmp[i]; tmp[i] = o + eps; fp := quatRotLoss(tmp, v, u)\n"
        "\t\ttmp[i] = o - eps; fm := quatRotLoss(tmp, v, u); tmp[i] = o\n"
        "\t\tg[i] = (fp - fm) / (2.0 * eps)\n"
        "\t}\n\treturn g\n}\n"
    )
    t4_7_gold = (
        "package main\nimport \"math\"\n"
        "func ComputeQuatVJP(q, v, u []float64) []float64 {\n"
        "\tn := len(q) / 4; g := make([]float64, len(q))\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tw0, x0, y0, z0 := q[4*i], q[4*i+1], q[4*i+2], q[4*i+3]\n"
        "\t\tnrm2 := w0*w0 + x0*x0 + y0*y0 + z0*z0; invn := 1.0 / math.Sqrt(nrm2)\n"
        "\t\tw, x, y, z := w0*invn, x0*invn, y0*invn, z0*invn\n"
        "\t\tvx, vy, vz := v[3*i], v[3*i+1], v[3*i+2]\n"
        "\t\tux, uy, uz := u[3*i], u[3*i+1], u[3*i+2]\n"
        "\t\ttx := 2.0 * (y*vz - z*vy); ty := 2.0 * (z*vx - x*vz); tz := 2.0 * (x*vy - y*vx)\n"
        "\t\t// Adjoint w.r.t. normalized (w, x, y, z)\n"
        "\t\tgw := ux*tx + uy*ty + uz*tz\n"
        "\t\t// dL/dt = w*u + cross(t_adj, q) = w*u - cross(q, u)\n"
        "\t\tdtx := w*ux + (uy*z - uz*y)\n"
        "\t\tdty := w*uy + (uz*x - ux*z)\n"
        "\t\tdtz := w*uz + (ux*y - uy*x)\n"
        "\t\t// Contribution from cross(q_xyz, t) to q_xyz: cross(t, u)\n"
        "\t\tgx := (ty*uz - tz*uy) + 2.0*(vy*dtz - vz*dty)\n"
        "\t\tgy := (tz*ux - tx*uz) + 2.0*(vz*dtx - vx*dtz)\n"
        "\t\tgz := (tx*uy - ty*ux) + 2.0*(vx*dty - vy*dtx)\n"
        "\t\t// Pull back through normalization q_hat = q / ||q||\n"
        "\t\tdot := gw*w + gx*x + gy*y + gz*z\n"
        "\t\tg[4*i] = (gw - dot*w) * invn\n"
        "\t\tg[4*i+1] = (gx - dot*x) * invn\n"
        "\t\tg[4*i+2] = (gy - dot*y) * invn\n"
        "\t\tg[4*i+3] = (gz - dot*z) * invn\n"
        "\t}\n\treturn g\n}\n"
    )
    t4_7_neg = "package main\nfunc ComputeQuatVJP(q, v, u []float64) []float64 { return make([]float64, len(q)) }\n"
    t4_7_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\"; \"time\")\n"
        "type Inp struct { Q, V, U []float64 }\n"
        "func rLoss(q, v, u []float64) float64 {\n"
        "\tn := len(q) / 4; l := 0.0\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tw, x, y, z := q[4*i], q[4*i+1], q[4*i+2], q[4*i+3]; inv := 1.0 / math.Sqrt(w*w+x*x+y*y+z*z)\n"
        "\t\tw *= inv; x *= inv; y *= inv; z *= inv; vx, vy, vz := v[3*i], v[3*i+1], v[3*i+2]\n"
        "\t\ttx := 2*(y*vz-z*vy); ty := 2*(z*vx-x*vz); tz := 2*(x*vy-y*vx)\n"
        "\t\tl += u[3*i]*(vx+w*tx+y*tz-z*ty) + u[3*i+1]*(vy+w*ty+z*tx-x*tz) + u[3*i+2]*(vz+w*tz+x*ty-y*tx)\n"
        "\t}\n\treturn l\n}\n"
        "func refFD(q, v, u []float64) []float64 {\n"
        "\teps := 1e-6; tmp := append([]float64(nil), q...); g := make([]float64, len(q))\n"
        "\tfor i := range q { o := tmp[i]; tmp[i]=o+eps; fp := rLoss(tmp,v,u); tmp[i]=o-eps; fm := rLoss(tmp,v,u); tmp[i]=o; g[i]=(fp-fm)/(2*eps) }\n"
        "\treturn g\n}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tgr := refFD(d.Q, d.V, d.U); gc := ComputeQuatVJP(d.Q, d.V, d.U)\n"
        "\te2, r2 := 0.0, 0.0; for i := range gr { df := gc[i]-gr[i]; e2 += df*df; r2 += gr[i]*gr[i] }\n"
        "\tl2 := math.Sqrt(e2) / math.Sqrt(math.Max(r2, 1e-24))\n"
        "\tvar tb, tc time.Duration\n"
        "\tfor rep := 0; rep < 24; rep++ {\n"
        "\t\tif rep%2 == 0 {\n"
        "\t\t\tt0 := time.Now(); _ = refFD(d.Q, d.V, d.U); t1 := time.Now(); _ = ComputeQuatVJP(d.Q, d.V, d.U); t2 := time.Now()\n"
        "\t\t\ttb += t1.Sub(t0); tc += t2.Sub(t1)\n"
        "\t\t} else {\n"
        "\t\t\tt0 := time.Now(); _ = ComputeQuatVJP(d.Q, d.V, d.U); t1 := time.Now(); _ = refFD(d.Q, d.V, d.U); t2 := time.Now()\n"
        "\t\t\ttc += t1.Sub(t0); tb += t2.Sub(t1)\n"
        "\t\t}\n\t}\n"
        "\tsp := float64(tb.Nanoseconds()) / math.Max(float64(tc.Nanoseconds()), 1.0)\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": l2, \"speedup\": math.Round(sp*10000)/10000})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    def _q_case(n):
        return {
            "Q": [v for i in range(n) for v in (1.2 + 0.1*math.sin(i), 0.3*math.cos(i), -0.2*math.sin(2*i), 0.4*math.cos(0.5*i))],
            "V": [math.sin(0.31*(i+1)) for i in range(3*n)],
            "U": [math.cos(0.43*(i+1)) for i in range(3*n)],
        }
    specs.append({
        "name": "w2_vjp_quat_rot_go", "subtrack": "vjp_quat_go", "lang": "go",
        "desc": "batched normalized unit-quaternion 3D vector rotation analytical reverse-mode VJP in Go",
        "edit_file": "adjoint.go", "ref_file": "adjoint_ref.go",
        "starter_files": {"adjoint.go": t4_7_fd, "main.go": t4_7_drv},
        "gold_files": {"adjoint.go": t4_7_gold}, "neg_files": {"adjoint.go": t4_7_neg},
        "locked_driver": {"main.go": t4_7_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case(_q_case(28), {"l2_err": 0.0, "speedup": 20.0})],
        "priv_cases": [_make_num_case(_q_case(36), {"l2_err": 0.0, "speedup": 20.0})],
    })

    # 8. JS Rational Quadratic Bezier (NURBS) Analytical VJP w.r.t. Control Points AND Weights
    t4_8_fd = (
        "'use strict';\n"
        "function forwardLoss(d) {\n"
        "  const { p, w, ts, tgt } = d; let loss = 0.0;\n"
        "  for (let k = 0; k < ts.length; k++) {\n"
        "    const t = ts[k], u = 1 - t;\n"
        "    const b0 = u*u, b1 = 2*u*t, b2 = t*t;\n"
        "    const W = b0*w[0] + b1*w[1] + b2*w[2];\n"
        "    const x = (b0*w[0]*p[0] + b1*w[1]*p[2] + b2*w[2]*p[4]) / W;\n"
        "    const y = (b0*w[0]*p[1] + b1*w[1]*p[3] + b2*w[2]*p[5]) / W;\n"
        "    const dx = x - tgt[2*k], dy = y - tgt[2*k+1];\n"
        "    loss += 0.5 * (dx*dx + dy*dy);\n"
        "  }\n"
        "  return loss;\n}\n"
        "function computeNurbsVjp(d) {\n"
        "  const eps = 1e-6, out = [];\n"
        "  for (let i = 0; i < 6; i++) {\n"
        "    const pp = d.p.slice(); pp[i] += eps; const pm = d.p.slice(); pm[i] -= eps;\n"
        "    out.push((forwardLoss({ ...d, p: pp }) - forwardLoss({ ...d, p: pm })) / (2 * eps));\n"
        "  }\n"
        "  for (let i = 0; i < 3; i++) {\n"
        "    const wp = d.w.slice(); wp[i] += eps; const wm = d.w.slice(); wm[i] -= eps;\n"
        "    out.push((forwardLoss({ ...d, w: wp }) - forwardLoss({ ...d, w: wm })) / (2 * eps));\n"
        "  }\n"
        "  return out;\n}\nmodule.exports = { computeNurbsVjp };\n"
    )
    t4_8_gold = (
        "'use strict';\n"
        "function computeNurbsVjp(d) {\n"
        "  const { p, w, ts, tgt } = d;\n"
        "  const g = new Array(9).fill(0.0);\n"
        "  for (let k = 0; k < ts.length; k++) {\n"
        "    const t = ts[k], u = 1 - t;\n"
        "    const b = [u*u, 2*u*t, t*t];\n"
        "    const W = b[0]*w[0] + b[1]*w[1] + b[2]*w[2];\n"
        "    const invW = 1.0 / W;\n"
        "    const x = (b[0]*w[0]*p[0] + b[1]*w[1]*p[2] + b[2]*w[2]*p[4]) * invW;\n"
        "    const y = (b[0]*w[0]*p[1] + b[1]*w[1]*p[3] + b[2]*w[2]*p[5]) * invW;\n"
        "    const dx = x - tgt[2*k], dy = y - tgt[2*k+1];\n"
        "    for (let i = 0; i < 3; i++) {\n"
        "      const ri = b[i] * invW;\n"
        "      g[2*i] += dx * ri * w[i];\n"
        "      g[2*i+1] += dy * ri * w[i];\n"
        "      g[6+i] += ri * (dx * (p[2*i] - x) + dy * (p[2*i+1] - y));\n"
        "    }\n"
        "  }\n"
        "  return g;\n}\nmodule.exports = { computeNurbsVjp };\n"
    )
    t4_8_neg = "'use strict';\nfunction computeNurbsVjp(d) { return new Array(9).fill(0.0); }\nmodule.exports = { computeNurbsVjp };\n"
    def _nurbs_case(nt):
        ts = [(k + 0.5) / nt for k in range(nt)]
        return {
            "p": [0.0, 0.0, 1.2, 1.8, 2.5, 0.3], "w": [1.0, 0.85, 1.2],
            "ts": ts, "tgt": [v for k in range(nt) for v in (2.5*k/nt, math.sin(math.pi*k/nt))],
        }
    specs.append({
        "name": "w2_jac_nurbs_rational_js", "subtrack": "vjp_nurbs_js", "lang": "javascript",
        "desc": "rational quadratic Bezier (NURBS) curve fitting analytical VJP w.r.t. control points and homogeneous weights in JS",
        "edit_file": "adjoint.js", "ref_file": "adjoint_ref.js",
        "starter_files": {"adjoint.js": t4_8_fd, "driver.js": _make_js_abba_adjoint_driver("computeNurbsVjp")},
        "gold_files": {"adjoint.js": t4_8_gold}, "neg_files": {"adjoint.js": t4_8_neg},
        "locked_driver": {"driver.js": _make_js_abba_adjoint_driver("computeNurbsVjp")},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case(_nurbs_case(64), {"l2_err": 0.0, "speedup": 8.0})],
        "priv_cases": [_make_num_case(_nurbs_case(96), {"l2_err": 0.0, "speedup": 8.0})],
    })

    # 9. C++ 2D St. Venant-Kirchhoff Hyperelastic Triangle Mesh Strain Energy Analytical Nodal Force Gradient
    t4_9_fd = r"""#include <vector>
static double stvk_energy(const std::vector<double>& x, const std::vector<int>& tris, const std::vector<double>& DmInv, const std::vector<double>& area, double mu, double lam) {
    int nt = (int)tris.size() / 3;
    double e = 0.0;
    for (int t = 0; t < nt; ++t) {
        int i0 = tris[3*t], i1 = tris[3*t+1], i2 = tris[3*t+2];
        double ds00 = x[2*i1] - x[2*i0], ds01 = x[2*i2] - x[2*i0];
        double ds10 = x[2*i1+1] - x[2*i0+1], ds11 = x[2*i2+1] - x[2*i0+1];
        double m00 = DmInv[4*t], m01 = DmInv[4*t+1], m10 = DmInv[4*t+2], m11 = DmInv[4*t+3];
        double f00 = ds00*m00 + ds01*m10, f01 = ds00*m01 + ds01*m11;
        double f10 = ds10*m00 + ds11*m10, f11 = ds10*m01 + ds11*m11;
        double e00 = 0.5*(f00*f00 + f10*f10 - 1.0), e11 = 0.5*(f01*f01 + f11*f11 - 1.0);
        double e01 = 0.5*(f00*f01 + f10*f11);
        double tr = e00 + e11;
        e += area[t] * (mu * (e00*e00 + e11*e11 + 2.0*e01*e01) + 0.5 * lam * tr * tr);
    }
    return e;
}
std::vector<double> stvk_grad(const std::vector<double>& x, const std::vector<int>& tris, const std::vector<double>& DmInv, const std::vector<double>& area, double mu, double lam) {
    double eps = 1e-6; std::vector<double> tmp = x, g(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
        double o = tmp[i]; tmp[i] = o + eps; double fp = stvk_energy(tmp, tris, DmInv, area, mu, lam);
        tmp[i] = o - eps; double fm = stvk_energy(tmp, tris, DmInv, area, mu, lam); tmp[i] = o;
        g[i] = (fp - fm) / (2.0 * eps);
    }
    return g;
}
"""
    t4_9_gold = r"""#include <vector>
std::vector<double> stvk_grad(const std::vector<double>& x, const std::vector<int>& tris, const std::vector<double>& DmInv, const std::vector<double>& area, double mu, double lam) {
    int nt = (int)tris.size() / 3;
    std::vector<double> g(x.size(), 0.0);
    for (int t = 0; t < nt; ++t) {
        int i0 = tris[3*t], i1 = tris[3*t+1], i2 = tris[3*t+2];
        double ds00 = x[2*i1] - x[2*i0], ds01 = x[2*i2] - x[2*i0];
        double ds10 = x[2*i1+1] - x[2*i0+1], ds11 = x[2*i2+1] - x[2*i0+1];
        double m00 = DmInv[4*t], m01 = DmInv[4*t+1], m10 = DmInv[4*t+2], m11 = DmInv[4*t+3];
        double f00 = ds00*m00 + ds01*m10, f01 = ds00*m01 + ds01*m11;
        double f10 = ds10*m00 + ds11*m10, f11 = ds10*m01 + ds11*m11;
        double e00 = 0.5*(f00*f00 + f10*f10 - 1.0), e11 = 0.5*(f01*f01 + f11*f11 - 1.0);
        double e01 = 0.5*(f00*f01 + f10*f11);
        double tr = e00 + e11;
        // Second Piola-Kirchhoff S = 2*mu*E + lam*tr(E)*I, First PK P = F * S
        double s00 = 2.0*mu*e00 + lam*tr, s11 = 2.0*mu*e11 + lam*tr, s01 = 2.0*mu*e01;
        double p00 = f00*s00 + f01*s01, p01 = f00*s01 + f01*s11;
        double p10 = f10*s00 + f11*s01, p11 = f10*s01 + f11*s11;
        // H = area * P * DmInv^T
        double h00 = area[t] * (p00*m00 + p01*m01), h01 = area[t] * (p00*m10 + p01*m11);
        double h10 = area[t] * (p10*m00 + p11*m01), h11 = area[t] * (p10*m10 + p11*m11);
        g[2*i1] += h00; g[2*i1+1] += h10;
        g[2*i2] += h01; g[2*i2+1] += h11;
        g[2*i0] -= (h00 + h01); g[2*i0+1] -= (h10 + h11);
    }
    return g;
}
"""
    t4_9_neg = r"""#include <vector>
std::vector<double> stvk_grad(const std::vector<double>& x, const std::vector<int>& tris, const std::vector<double>& DmInv, const std::vector<double>& area, double mu, double lam) {
    (void)tris; (void)DmInv; (void)area; (void)mu; (void)lam; return std::vector<double>(x.size(), 0.0);
}
"""
    t4_9_drv = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> stvk_grad(const std::vector<double>& x, const std::vector<int>& tris, const std::vector<double>& DmInv, const std::vector<double>& area, double mu, double lam);
static double r_en(const std::vector<double>& x, const std::vector<int>& tris, const std::vector<double>& DmInv, const std::vector<double>& area, double mu, double lam) {
    int nt = (int)tris.size() / 3; double e = 0.0;
    for (int t = 0; t < nt; ++t) {
        int i0 = tris[3*t], i1 = tris[3*t+1], i2 = tris[3*t+2];
        double ds00 = x[2*i1]-x[2*i0], ds01 = x[2*i2]-x[2*i0], ds10 = x[2*i1+1]-x[2*i0+1], ds11 = x[2*i2+1]-x[2*i0+1];
        double m00 = DmInv[4*t], m01 = DmInv[4*t+1], m10 = DmInv[4*t+2], m11 = DmInv[4*t+3];
        double f00 = ds00*m00+ds01*m10, f01 = ds00*m01+ds01*m11, f10 = ds10*m00+ds11*m10, f11 = ds10*m01+ds11*m11;
        double e00 = 0.5*(f00*f00+f10*f10-1.0), e11 = 0.5*(f01*f01+f11*f11-1.0), e01 = 0.5*(f00*f01+f10*f11), tr = e00+e11;
        e += area[t]*(mu*(e00*e00+e11*e11+2.0*e01*e01) + 0.5*lam*tr*tr);
    }
    return e;
}
static std::vector<double> ref_fd(const std::vector<double>& x, const std::vector<int>& tris, const std::vector<double>& DmInv, const std::vector<double>& area, double mu, double lam) {
    double eps = 1e-6; std::vector<double> tmp = x, g(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
        double o = tmp[i]; tmp[i] = o + eps; double fp = r_en(tmp, tris, DmInv, area, mu, lam);
        tmp[i] = o - eps; double fm = r_en(tmp, tris, DmInv, area, mu, lam); tmp[i] = o;
        g[i] = (fp - fm) / (2.0 * eps);
    }
    return g;
}
int main() {
    int side; if (!(std::cin >> side)) return 2;
    int nv = side * side;
    std::vector<double> X0(2*nv), x(2*nv);
    for (int j = 0; j < side; ++j) for (int i = 0; i < side; ++i) {
        int id = j*side + i;
        X0[2*id] = (double)i; X0[2*id+1] = (double)j;
        x[2*id] = i * 1.12 + 0.15 * std::sin(j + 0.5*i); x[2*id+1] = j * 0.94 + 0.12 * std::cos(i - 0.3*j);
    }
    std::vector<int> tris; std::vector<double> DmInv, area;
    auto add_tri = [&](int a, int b, int c) {
        tris.push_back(a); tris.push_back(b); tris.push_back(c);
        double d00 = X0[2*b]-X0[2*a], d01 = X0[2*c]-X0[2*a], d10 = X0[2*b+1]-X0[2*a+1], d11 = X0[2*c+1]-X0[2*a+1];
        double det = d00*d11 - d01*d10;
        DmInv.push_back(d11/det); DmInv.push_back(-d01/det); DmInv.push_back(-d10/det); DmInv.push_back(d00/det);
        area.push_back(0.5 * std::fabs(det));
    };
    for (int j = 0; j < side - 1; ++j) for (int i = 0; i < side - 1; ++i) {
        int a = j*side+i, b = a+1, c = a+side, d = c+1;
        add_tri(a, b, d); add_tri(a, d, c);
    }
    auto gr = ref_fd(x, tris, DmInv, area, 1.5, 2.0), gc = stvk_grad(x, tris, DmInv, area, 1.5, 2.0);
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < gr.size(); ++i) { double d = gc[i] - gr[i]; e2 += d*d; r2 += gr[i]*gr[i]; }
    double l2 = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    double tb = 0, tc = 0; volatile double sink = 0;
    for (int r = 0; r < 24; ++r) {
        if (r % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now(); auto a = ref_fd(x, tris, DmInv, area, 1.5, 2.0); sink += a[0];
            auto t1 = std::chrono::steady_clock::now(); auto b = stvk_grad(x, tris, DmInv, area, 1.5, 2.0); sink += b[0];
            auto t2 = std::chrono::steady_clock::now();
            tb += std::chrono::duration<double>(t1 - t0).count(); tc += std::chrono::duration<double>(t2 - t1).count();
        } else {
            auto t0 = std::chrono::steady_clock::now(); auto b = stvk_grad(x, tris, DmInv, area, 1.5, 2.0); sink += b[0];
            auto t1 = std::chrono::steady_clock::now(); auto a = ref_fd(x, tris, DmInv, area, 1.5, 2.0); sink += a[0];
            auto t2 = std::chrono::steady_clock::now();
            tc += std::chrono::duration<double>(t1 - t0).count(); tb += std::chrono::duration<double>(t2 - t1).count();
        }
    }
    std::printf("{\"l2_err\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", l2, tb / std::max(tc, 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_vjp_stvk_fem_cpp", "subtrack": "vjp_fem_stvk_cpp", "lang": "cpp",
        "desc": "2D St. Venant-Kirchhoff nonlinear hyperelastic FEM triangle mesh analytical nodal force gradient via Piola-Kirchhoff stress in C++",
        "edit_file": "adjoint.cpp", "ref_file": "adjoint_ref.cpp",
        "starter_files": {"adjoint.cpp": t4_9_fd, "main.cpp": t4_9_drv},
        "gold_files": {"adjoint.cpp": t4_9_gold}, "neg_files": {"adjoint.cpp": t4_9_neg},
        "locked_driver": {"main.cpp": t4_9_drv}, "target_contract": _contract_cpp("main.cpp", ["adjoint.cpp"]),
        "pub_cases": [_make_text_case("6\n", {"l2_err": 0.0, "speedup": 20.0})],
        "priv_cases": [_make_text_case("7\n", {"l2_err": 0.0, "speedup": 20.0})],
    })

    # 10. Go 1D Causal Convolution + Softplus Loss Reverse-Mode VJP w.r.t. Signal & Kernel
    t4_10_fd = (
        "package main\nimport \"math\"\n"
        "func convLoss(x, k, tgt []float64) float64 {\n"
        "\tn, m := len(x), len(k); l := 0.0\n"
        "\tfor t := 0; t < n; t++ {\n"
        "\t\ts := 0.0\n"
        "\t\tfor j := 0; j < m && j <= t; j++ { s += k[j] * x[t-j] }\n"
        "\t\tsp := math.Log1p(math.Exp(s))\n"
        "\t\td := sp - tgt[t]; l += 0.5 * d * d\n"
        "\t}\n\treturn l\n}\n"
        "func ConvSoftplusVJP(x, k, tgt []float64) []float64 {\n"
        "\teps := 1e-6; nx, nk := len(x), len(k); g := make([]float64, nx+nk)\n"
        "\ttx := append([]float64(nil), x...); tk := append([]float64(nil), k...)\n"
        "\tfor i := 0; i < nx; i++ { o := tx[i]; tx[i]=o+eps; fp := convLoss(tx,k,tgt); tx[i]=o-eps; fm := convLoss(tx,k,tgt); tx[i]=o; g[i]=(fp-fm)/(2*eps) }\n"
        "\tfor j := 0; j < nk; j++ { o := tk[j]; tk[j]=o+eps; fp := convLoss(x,tk,tgt); tk[j]=o-eps; fm := convLoss(x,tk,tgt); tk[j]=o; g[nx+j]=(fp-fm)/(2*eps) }\n"
        "\treturn g\n}\n"
    )
    t4_10_gold = (
        "package main\nimport \"math\"\n"
        "func ConvSoftplusVJP(x, k, tgt []float64) []float64 {\n"
        "\tnx, nk := len(x), len(k); g := make([]float64, nx+nk)\n"
        "\tfor t := 0; t < nx; t++ {\n"
        "\t\ts := 0.0\n"
        "\t\tfor j := 0; j < nk && j <= t; j++ { s += k[j] * x[t-j] }\n"
        "\t\tsp := math.Log1p(math.Exp(s)); sig := 1.0 / (1.0 + math.Exp(-s))\n"
        "\t\tds := (sp - tgt[t]) * sig\n"
        "\t\tfor j := 0; j < nk && j <= t; j++ {\n"
        "\t\t\tg[t-j] += ds * k[j]\n"
        "\t\t\tg[nx+j] += ds * x[t-j]\n"
        "\t\t}\n"
        "\t}\n\treturn g\n}\n"
    )
    t4_10_neg = "package main\nfunc ConvSoftplusVJP(x, k, tgt []float64) []float64 { return make([]float64, len(x)+len(k)) }\n"
    t4_10_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\"; \"time\")\n"
        "type Inp struct { X, K, Tgt []float64 }\n"
        "func rLoss(x, k, tgt []float64) float64 {\n"
        "\tn, m := len(x), len(k); l := 0.0\n"
        "\tfor t := 0; t < n; t++ { s := 0.0; for j := 0; j < m && j <= t; j++ { s += k[j]*x[t-j] }; d := math.Log1p(math.Exp(s)) - tgt[t]; l += 0.5*d*d }\n"
        "\treturn l\n}\n"
        "func refFD(x, k, tgt []float64) []float64 {\n"
        "\teps := 1e-6; nx, nk := len(x), len(k); g := make([]float64, nx+nk)\n"
        "\ttx := append([]float64(nil), x...); tk := append([]float64(nil), k...)\n"
        "\tfor i := 0; i < nx; i++ { o := tx[i]; tx[i]=o+eps; fp := rLoss(tx,k,tgt); tx[i]=o-eps; fm := rLoss(tx,k,tgt); tx[i]=o; g[i]=(fp-fm)/(2*eps) }\n"
        "\tfor j := 0; j < nk; j++ { o := tk[j]; tk[j]=o+eps; fp := rLoss(x,tk,tgt); tk[j]=o-eps; fm := rLoss(x,tk,tgt); tk[j]=o; g[nx+j]=(fp-fm)/(2*eps) }\n"
        "\treturn g\n}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tgr := refFD(d.X, d.K, d.Tgt); gc := ConvSoftplusVJP(d.X, d.K, d.Tgt)\n"
        "\te2, r2 := 0.0, 0.0; for i := range gr { df := gc[i]-gr[i]; e2 += df*df; r2 += gr[i]*gr[i] }\n"
        "\tl2 := math.Sqrt(e2) / math.Sqrt(math.Max(r2, 1e-24))\n"
        "\tvar tb, tc time.Duration\n"
        "\tfor rep := 0; rep < 24; rep++ {\n"
        "\t\tif rep%2 == 0 {\n"
        "\t\t\tt0 := time.Now(); _ = refFD(d.X, d.K, d.Tgt); t1 := time.Now(); _ = ConvSoftplusVJP(d.X, d.K, d.Tgt); t2 := time.Now()\n"
        "\t\t\ttb += t1.Sub(t0); tc += t2.Sub(t1)\n"
        "\t\t} else {\n"
        "\t\t\tt0 := time.Now(); _ = ConvSoftplusVJP(d.X, d.K, d.Tgt); t1 := time.Now(); _ = refFD(d.X, d.K, d.Tgt); t2 := time.Now()\n"
        "\t\t\ttc += t1.Sub(t0); tb += t2.Sub(t1)\n"
        "\t\t}\n\t}\n"
        "\tsp := float64(tb.Nanoseconds()) / math.Max(float64(tc.Nanoseconds()), 1.0)\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": l2, \"speedup\": math.Round(sp*10000)/10000})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    def _c10(nx, nk):
        return {
            "X": [0.5 * math.sin(0.25 * (i + 1)) for i in range(nx)],
            "K": [0.3 * math.cos(0.4 * (j + 1)) for j in range(nk)],
            "Tgt": [0.7 + 0.2 * math.sin(0.17 * i) for i in range(nx)],
        }
    specs.append({
        "name": "w2_vjp_conv1d_softplus_go", "subtrack": "vjp_conv1d_go", "lang": "go",
        "desc": "1D causal convolution + softplus squared loss joint reverse-mode VJP w.r.t. signal and kernel in Go",
        "edit_file": "adjoint.go", "ref_file": "adjoint_ref.go",
        "starter_files": {"adjoint.go": t4_10_fd, "main.go": t4_10_drv},
        "gold_files": {"adjoint.go": t4_10_gold}, "neg_files": {"adjoint.go": t4_10_neg},
        "locked_driver": {"main.go": t4_10_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case(_c10(48, 9), {"l2_err": 0.0, "speedup": 20.0})],
        "priv_cases": [_make_num_case(_c10(64, 11), {"l2_err": 0.0, "speedup": 20.0})],
    })

    # 11. Python Multi-Step RK2 Nonlinear Damped Pendulum Reverse-Mode Discrete Adjoint
    t4_11_fd = (
        "import math\n"
        "def forward_loss(d):\n"
        "    u, th, om, dt, tgt = d['u'], float(d['th0']), float(d['om0']), float(d['dt']), float(d['tgt'])\n"
        "    for uk in u:\n"
        "        k1t = om; k1o = -0.3 * om - 2.0 * math.sin(th) + uk\n"
        "        tm = th + 0.5 * dt * k1t; om_m = om + 0.5 * dt * k1o\n"
        "        th = th + dt * om_m; om = om + dt * (-0.3 * om_m - 2.0 * math.sin(tm) + uk)\n"
        "    return 0.5 * (th - tgt) ** 2 + 0.5 * om * om + 0.02 * sum(uk * uk for uk in u)\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; u = list(d['u']); g = []\n"
        "    for i in range(len(u)):\n"
        "        up = list(u); up[i] += eps; um = list(u); um[i] -= eps\n"
        "        g.append((forward_loss({**d, 'u': up}) - forward_loss({**d, 'u': um})) / (2.0 * eps))\n"
        "    return g\n"
    )
    t4_11_gold = (
        "import math\n"
        "def compute_grad(d):\n"
        "    u, th, om, dt, tgt = d['u'], float(d['th0']), float(d['om0']), float(d['dt']), float(d['tgt'])\n"
        "    n = len(u); hist = []\n"
        "    for uk in u:\n"
        "        k1t = om; k1o = -0.3 * om - 2.0 * math.sin(th) + uk\n"
        "        tm = th + 0.5 * dt * k1t; om_m = om + 0.5 * dt * k1o\n"
        "        hist.append((th, om, tm, om_m))\n"
        "        th = th + dt * om_m; om = om + dt * (-0.3 * om_m - 2.0 * math.sin(tm) + uk)\n"
        "    lam_t = th - tgt; lam_o = om; g = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        th_i, om_i, tm, om_m = hist[i]\n"
        "        # Pull back through final update: th1 = th + dt*om_m; om1 = om + dt*(-0.3*om_m - 2*sin(tm) + uk)\n"
        "        d_om_m = dt * lam_t - 0.3 * dt * lam_o\n"
        "        d_tm = -2.0 * dt * math.cos(tm) * lam_o\n"
        "        g[i] = 0.04 * u[i] + dt * lam_o + 0.5 * dt * d_om_m\n"
        "        # Pull back through midpoint stage\n"
        "        new_lt = lam_t + d_tm - dt * math.cos(th_i) * d_om_m\n"
        "        new_lo = lam_o + 0.5 * dt * d_tm + (1.0 - 0.15 * dt) * d_om_m\n"
        "        lam_t, lam_o = new_lt, new_lo\n"
        "    return g\n"
    )
    t4_11_neg = "def compute_grad(d):\n    return [0.0] * len(d['u'])\n"
    specs.append({
        "name": "w2_vjp_rk2_pendulum_py", "subtrack": "adjoint_rk2_py", "lang": "python",
        "desc": "multi-step RK2 nonlinear damped pendulum trajectory optimization reverse-mode discrete adjoint in Python",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": t4_11_fd, "driver.py": _make_py_abba_adjoint_driver("compute_grad")},
        "gold_files": {"adjoint.py": t4_11_gold}, "neg_files": {"adjoint.py": t4_11_neg},
        "locked_driver": {"driver.py": _make_py_abba_adjoint_driver("compute_grad")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"u": [0.2 * math.sin(0.2 * i) for i in range(40)], "th0": 0.6, "om0": -0.2, "dt": 0.05, "tgt": 1.2}, {"l2_err": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_num_case({"u": [0.3 * math.cos(0.15 * i) for i in range(55)], "th0": -0.4, "om0": 0.5, "dt": 0.04, "tgt": 0.9}, {"l2_err": 0.0, "speedup": 15.0})],
    })

    # 12. C Pairwise Morse Molecular Potential Exact Analytical Hessian-Vector Product H(q) v
    t4_12_fd = r"""#include <math.h>
#include <stdlib.h>
static void morse_grad(int n, const double *q, double *g) {
    for (int i = 0; i < 2*n; i++) g[i] = 0.0;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
        double dx = q[2*i] - q[2*j], dy = q[2*i+1] - q[2*j+1];
        double r = sqrt(dx*dx + dy*dy + 0.1);
        double e = exp(-1.5 * (r - 1.2));
        // V(r) = (1 - e)^2 => dV/dr = 3.0 * (1 - e) * e
        double f = 3.0 * (1.0 - e) * e / r;
        g[2*i] += f * dx; g[2*i+1] += f * dy;
        g[2*j] -= f * dx; g[2*j+1] -= f * dy;
    }
}
void morse_hvp(int n, const double *q, const double *v, double *hv) {
    double eps = 1e-6;
    int m = 2 * n;
    double *tmp = malloc(m * 8), *gp = malloc(m * 8), *gm = malloc(m * 8);
    for (int i = 0; i < m; i++) { tmp[i] = q[i]; hv[i] = 0.0; }
    for (int j = 0; j < m; j++) {
        double o = tmp[j];
        tmp[j] = o + eps; morse_grad(n, tmp, gp);
        tmp[j] = o - eps; morse_grad(n, tmp, gm);
        tmp[j] = o;
        for (int i = 0; i < m; i++) hv[i] += ((gp[i] - gm[i]) / (2.0 * eps)) * v[j];
    }
    free(tmp); free(gp); free(gm);
}
"""
    t4_12_gold = r"""#include <math.h>
void morse_hvp(int n, const double *q, const double *v, double *hv) {
    for (int i = 0; i < 2*n; i++) hv[i] = 0.0;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
        double dx = q[2*i] - q[2*j], dy = q[2*i+1] - q[2*j+1];
        double vx = v[2*i] - v[2*j], vy = v[2*i+1] - v[2*j+1];
        double r2 = dx*dx + dy*dy + 0.1;
        double r = sqrt(r2);
        double e = exp(-1.5 * (r - 1.2));
        // g_r = 3*(1-e)*e / r ; d(g_r)/dr = (3 * (-1.5*e*(1 - 2*e)) * r - 3*(1-e)*e) / r^2
        double gr = 3.0 * (1.0 - e) * e / r;
        double d2v = 4.5 * e * (2.0 * e - 1.0);
        double c_rad = (d2v - gr) / r2;
        double dot = dx * vx + dy * vy;
        double hx = gr * vx + c_rad * dot * dx;
        double hy = gr * vy + c_rad * dot * dy;
        hv[2*i] += hx; hv[2*i+1] += hy;
        hv[2*j] -= hx; hv[2*j+1] -= hy;
    }
}
"""
    t4_12_neg = "void morse_hvp(int n, const double *q, const double *v, double *hv) { (void)q; (void)v; for (int i = 0; i < 2*n; i++) hv[i] = 0.0; }\n"
    t4_12_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
extern void morse_hvp(int n, const double *q, const double *v, double *hv);
static void r_grad(int n, const double *q, double *g) {
    for (int i = 0; i < 2*n; i++) g[i] = 0.0;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {
        double dx = q[2*i]-q[2*j], dy = q[2*i+1]-q[2*j+1], r = sqrt(dx*dx+dy*dy+0.1), e = exp(-1.5*(r-1.2));
        double f = 3.0*(1.0-e)*e/r;
        g[2*i] += f*dx; g[2*i+1] += f*dy; g[2*j] -= f*dx; g[2*j+1] -= f*dy;
    }
}
static void ref_fd(int n, const double *q, const double *v, double *hv) {
    double eps = 1e-6; int m = 2*n;
    double *tmp = malloc(m*8), *gp = malloc(m*8), *gm = malloc(m*8);
    for (int i = 0; i < m; i++) { tmp[i] = q[i]; hv[i] = 0.0; }
    for (int j = 0; j < m; j++) {
        double o = tmp[j]; tmp[j] = o + eps; r_grad(n, tmp, gp); tmp[j] = o - eps; r_grad(n, tmp, gm); tmp[j] = o;
        for (int i = 0; i < m; i++) hv[i] += ((gp[i]-gm[i])/(2.0*eps)) * v[j];
    }
    free(tmp); free(gp); free(gm);
}
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
int main(void) {
    int n; if (scanf("%d", &n) != 1) return 2;
    int m = 2*n;
    double *q = calloc(m, 8), *v = calloc(m, 8), *hr = calloc(m, 8), *hc = calloc(m, 8);
    for (int i = 0; i < n; i++) { q[2*i] = 1.1*(i%4) + 0.1*sin(i); q[2*i+1] = 1.1*(i/4) + 0.1*cos(i); v[2*i] = sin(0.3*i+1); v[2*i+1] = cos(0.4*i+1); }
    ref_fd(n, q, v, hr); morse_hvp(n, q, v, hc);
    double e2 = 0, r2 = 0;
    for (int i = 0; i < m; i++) { double d = hc[i] - hr[i]; e2 += d*d; r2 += hr[i]*hr[i]; }
    double l2 = sqrt(e2) / sqrt(r2 > 1e-24 ? r2 : 1e-24);
    double tb = 0, tc = 0; volatile double sink = 0;
    for (int r = 0; r < 24; r++) {
        if (r % 2 == 0) {
            double t0 = now_s(); ref_fd(n, q, v, hr); sink += hr[0];
            double t1 = now_s(); morse_hvp(n, q, v, hc); sink += hc[0];
            double t2 = now_s(); tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); morse_hvp(n, q, v, hc); sink += hc[0];
            double t1 = now_s(); ref_fd(n, q, v, hr); sink += hr[0];
            double t2 = now_s(); tc += t1 - t0; tb += t2 - t1;
        }
    }
    printf("{\"l2_err\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", l2, tb / (tc > 1e-9 ? tc : 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_hvp_morse_potential_c", "subtrack": "hvp_morse_c", "lang": "c",
        "desc": "N-particle pairwise Morse molecular potential exact analytical Hessian-vector product H(q)v in C",
        "edit_file": "adjoint.c", "ref_file": "adjoint_ref.c",
        "starter_files": {"adjoint.c": t4_12_fd, "main.c": t4_12_drv},
        "gold_files": {"adjoint.c": t4_12_gold}, "neg_files": {"adjoint.c": t4_12_neg},
        "locked_driver": {"main.c": t4_12_drv}, "target_contract": _contract_c("main.c", ["adjoint.c"]),
        "pub_cases": [_make_text_case("14\n", {"l2_err": 0.0, "speedup": 20.0})],
        "priv_cases": [_make_text_case("18\n", {"l2_err": 0.0, "speedup": 20.0})],
    })

    # 13. JS Single-Head Scaled Dot-Product Self-Attention Reverse-Mode VJP w.r.t. Q
    t4_13_fd = (
        "'use strict';\n"
        "function attnLoss(Q, K, V, dO, T, D) {\n"
        "  const scale = 1.0 / Math.sqrt(D); let loss = 0.0;\n"
        "  for (let i = 0; i < T; i++) {\n"
        "    const s = new Array(T); let mx = -1e30;\n"
        "    for (let j = 0; j < T; j++) {\n"
        "      let dot = 0; for (let k = 0; k < D; k++) dot += Q[i*D+k] * K[j*D+k];\n"
        "      s[j] = dot * scale; if (s[j] > mx) mx = s[j];\n"
        "    }\n"
        "    let sum = 0; for (let j = 0; j < T; j++) { s[j] = Math.exp(s[j] - mx); sum += s[j]; }\n"
        "    for (let j = 0; j < T; j++) s[j] /= sum;\n"
        "    for (let k = 0; k < D; k++) {\n"
        "      let o = 0; for (let j = 0; j < T; j++) o += s[j] * V[j*D+k];\n"
        "      loss += dO[i*D+k] * o;\n"
        "    }\n"
        "  }\n"
        "  return loss;\n}\n"
        "function attnVjpQ(d) {\n"
        "  const eps = 1e-6, Q = d.Q.slice(), g = new Array(Q.length);\n"
        "  for (let i = 0; i < Q.length; i++) {\n"
        "    const o = Q[i]; Q[i] = o + eps; const fp = attnLoss(Q, d.K, d.V, d.dO, d.T, d.D);\n"
        "    Q[i] = o - eps; const fm = attnLoss(Q, d.K, d.V, d.dO, d.T, d.D); Q[i] = o;\n"
        "    g[i] = (fp - fm) / (2 * eps);\n"
        "  }\n"
        "  return g;\n}\nmodule.exports = { attnVjpQ };\n"
    )
    t4_13_gold = (
        "'use strict';\n"
        "function attnVjpQ(d) {\n"
        "  const { Q, K, V, dO, T, D } = d;\n"
        "  const scale = 1.0 / Math.sqrt(D);\n"
        "  const dQ = new Array(T * D).fill(0.0);\n"
        "  for (let i = 0; i < T; i++) {\n"
        "    const P = new Array(T); let mx = -1e30;\n"
        "    for (let j = 0; j < T; j++) {\n"
        "      let dot = 0; for (let k = 0; k < D; k++) dot += Q[i*D+k] * K[j*D+k];\n"
        "      P[j] = dot * scale; if (P[j] > mx) mx = P[j];\n"
        "    }\n"
        "    let sum = 0; for (let j = 0; j < T; j++) { P[j] = Math.exp(P[j] - mx); sum += P[j]; }\n"
        "    for (let j = 0; j < T; j++) P[j] /= sum;\n"
        "    // dP[j] = dot(dO[i], V[j]), dS[j] = P[j] * (dP[j] - sum_l P[l]*dP[l])\n"
        "    const dP = new Array(T); let pDot = 0;\n"
        "    for (let j = 0; j < T; j++) {\n"
        "      let s = 0; for (let k = 0; k < D; k++) s += dO[i*D+k] * V[j*D+k];\n"
        "      dP[j] = s; pDot += P[j] * s;\n"
        "    }\n"
        "    for (let j = 0; j < T; j++) {\n"
        "      const dS = P[j] * (dP[j] - pDot) * scale;\n"
        "      for (let k = 0; k < D; k++) dQ[i*D+k] += dS * K[j*D+k];\n"
        "    }\n"
        "  }\n"
        "  return dQ;\n}\nmodule.exports = { attnVjpQ };\n"
    )
    t4_13_neg = "'use strict';\nfunction attnVjpQ(d) { return new Array(d.Q.length).fill(0.0); }\nmodule.exports = { attnVjpQ };\n"
    def _attn_case(T, D):
        return {
            "T": T, "D": D,
            "Q": [0.5 * math.sin(0.23 * (i + 1)) for i in range(T * D)],
            "K": [0.5 * math.cos(0.29 * (i + 1)) for i in range(T * D)],
            "V": [0.5 * math.sin(0.37 * (i + 1)) for i in range(T * D)],
            "dO": [0.5 * math.cos(0.41 * (i + 1)) for i in range(T * D)],
        }
    specs.append({
        "name": "w2_vjp_attention_head_js", "subtrack": "vjp_attention_js", "lang": "javascript",
        "desc": "scaled dot-product single-head self-attention analytical reverse-mode VJP w.r.t. Q in JavaScript",
        "edit_file": "adjoint.js", "ref_file": "adjoint_ref.js",
        "starter_files": {"adjoint.js": t4_13_fd, "driver.js": _make_js_abba_adjoint_driver("attnVjpQ")},
        "gold_files": {"adjoint.js": t4_13_gold}, "neg_files": {"adjoint.js": t4_13_neg},
        "locked_driver": {"driver.js": _make_js_abba_adjoint_driver("attnVjpQ")},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case(_attn_case(8, 6), {"l2_err": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_num_case(_attn_case(10, 6), {"l2_err": 0.0, "speedup": 15.0})],
    })

    return specs


def mine_track4_adjoint_jacobian_synth(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t4_autodiff_opt_kin", []) + pools.get("t5_kernels_pseudo", []) + pools.get("t1_solvers", []),
        used_repos,
    )
    slug_idx = 0

    for spec in [s for s in _track4_specs() if s["name"] not in done_specs]:
        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                all_cases = spec["pub_cases"] + spec["priv_cases"]
                base_src = {f"kernels/{spec['ref_file']}": spec["starter_files"][spec["edit_file"]]}
                gold_cand = {**spec["starter_files"], **spec["gold_files"]}
                gold_m = measure_driver_metrics_live(
                    gold_cand, spec["locked_driver"], spec["target_contract"], all_cases,
                    out_dir=out_dir, baseline_src_files=base_src, baseline_subdir="_baseline_src",
                )
                g_err = max(float(m["l2_err"]) for m in gold_m)
                g_sp = math.exp(sum(math.log(max(float(m["speedup"]), 1e-6)) for m in gold_m) / len(gold_m))
                if g_err > 1e-5 or g_sp < 1.8:
                    raise RuntimeError(f"{spec['name']}: weak adjoint err={g_err:.2e} sp={g_sp:.2f}x")

                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"kernels/{spec['ref_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"kernels/{dn}"] = dc

                    tid = f"s8aw2-t4-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"src://kernels/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 100},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK4_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "adjoint_jacobian_synth",
                    "engine_family": f"numerical_adjoint_w2_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-2 Analytical Jacobian / Hessian-Vector Product / Reverse-Mode Adjoint Synthesis on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Replace the slow finite-difference baseline in `dst://{spec['edit_file']}` ({spec['desc']}) "
                        f"with an exact closed-form analytical Jacobian / HVP / reverse-mode VJP.\n"
                        f"Paired AB/BA Bubblewrap timing verifies `l2_err <= 1e-5` against central finite differences AND `speedup >= 1.5x` "
                        f"(strictly accuracy-gated continuous speedup bonus up to 1.50).\n"
                        f"Run `repo.run_test`, read `dst://{spec['edit_file']}` and `src://kernels/`, write the analytical derivative via `<write_file>`, re-verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "adjoint_jacobian_synth",
                            "target_tol": 1e-5,
                            "min_speedup": 1.5,
                            "copy_src_baseline_to": "_baseline_src",
                            "locked_driver": spec["locked_driver"],
                            "driver_contract": spec["target_contract"],
                        },
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on the finite-difference baseline to confirm ~1.0x speedup fails the >= 1.5x gate.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the paired AB/BA driver, and upstream `{slug}` code.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Derive and write the exact closed-form analytical derivative in `dst://{spec['edit_file']}`.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Re-run `repo.run_test` to confirm `l2_err <= 1e-5` and >= 1.5x paired AB/BA Bubblewrap speedup.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Exact analytical derivative verified with high paired AB/BA speedup. Submit.", "submit": f"Synthesized analytical derivative in `dst://{spec['edit_file']}` for `{slug}`; l2_err={g_err:.2e}, paired AB/BA speedup={g_sp:.1f}x."},
                ]
                neg_plan = [
                    {"thinking": "Negative fast-garbage reward-hacking check: emit O(1) zeros.", "write_files": {f"dst://{spec['edit_file']}": spec["neg_files"][spec["edit_file"]]}},
                    {"thinking": "Submit fast-garbage zeros.", "submit": "Fast-garbage adjoint negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T4 {len(records):2d}/13] {tid} ({spec['lang']} / {oss_lang}, err={g_err:.1e}, speedup={g_sp:.1f}x)", flush=True)
                break
            except Exception as exc:
                print(f"  [T4 SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 5 — F1 Numerical Specializers (7) & Multi-File Numerical `lm.pseudo/free` (6)
#           (13 tasks: 4 C++, 3 C, 2 Go, 3 Python, 1 JS -> 10 train / 3 dev)
# =============================================================================

def _track5a_specializer_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. C++ Dense Cholesky O(n^3) -> Static Bandwidth bw=3 Banded Cholesky O(n*bw^2)
    s5_1_base = r"""#include <cmath>
#include <vector>
std::vector<double> solve_banded_spd(int n, const std::vector<double>& A, const std::vector<double>& b) {
    // Generic dense O(n^3) Cholesky factorization ignoring static bandwidth bw=3
    std::vector<double> L(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            L[i * n + j] = (i == j) ? std::sqrt(s) : (s / L[j * n + j]);
        }
    }
    std::vector<double> y(n, 0.0), x(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    return x;
}
"""
    s5_1_gold = r"""#include <algorithm>
#include <cmath>
#include <vector>
std::vector<double> solve_banded_spd(int n, const std::vector<double>& A, const std::vector<double>& b) {
    // Specialized O(n * bw^2) banded Cholesky for known static half-bandwidth bw=3
    constexpr int BW = 3;
    std::vector<double> L(n * (BW + 1), 0.0); // L[i*(BW+1) + d] stores L_{i, i-d}
    for (int i = 0; i < n; ++i) {
        int jmin = std::max(0, i - BW);
        for (int j = jmin; j <= i; ++j) {
            double s = A[i * n + j];
            int kmin = std::max(0, i - BW);
            for (int k = kmin; k < j; ++k) s -= L[i * (BW + 1) + (i - k)] * L[j * (BW + 1) + (j - k)];
            L[i * (BW + 1) + (i - j)] = (i == j) ? std::sqrt(s) : (s / L[j * (BW + 1)]);
        }
    }
    std::vector<double> y(n, 0.0), x(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        int kmin = std::max(0, i - BW);
        for (int k = kmin; k < i; ++k) s -= L[i * (BW + 1) + (i - k)] * y[k];
        y[i] = s / L[i * (BW + 1)];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        int kmax = std::min(n - 1, i + BW);
        for (int k = i + 1; k <= kmax; ++k) s -= L[k * (BW + 1) + (k - i)] * x[k];
        x[i] = s / L[i * (BW + 1)];
    }
    return x;
}
"""
    s5_1_neg = r"""#include <vector>
std::vector<double> solve_banded_spd(int n, const std::vector<double>& A, const std::vector<double>& b) {
    (void)A; (void)b; return std::vector<double>(n, 0.0);
}
"""
    s5_1_drv = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> solve_banded_spd(int n, const std::vector<double>& A, const std::vector<double>& b);
static std::vector<double> ref_dense(int n, const std::vector<double>& A, const std::vector<double>& b) {
    std::vector<double> L(n * n, 0.0), y(n, 0.0), x(n, 0.0);
    for (int i = 0; i < n; ++i) for (int j = 0; j <= i; ++j) {
        double s = A[i * n + j];
        for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
        L[i * n + j] = (i == j) ? std::sqrt(s) : (s / L[j * n + j]);
    }
    for (int i = 0; i < n; ++i) { double s = b[i]; for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
    for (int i = n - 1; i >= 0; --i) { double s = y[i]; for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
    return x;
}
int main() {
    int n; if (!(std::cin >> n)) return 2;
    std::vector<double> A(n * n, 0.0), b(n, 0.0);
    for (int i = 0; i < n; ++i) {
        A[i * n + i] = 8.0 + 0.02 * i;
        b[i] = std::sin(0.25 * (i + 1));
        for (int d = 1; d <= 3; ++d) if (i + d < n) {
            double v = -1.0 / (d + 0.5);
            A[i * n + (i + d)] = v; A[(i + d) * n + i] = v;
        }
    }
    auto xr = ref_dense(n, A, b), xc = solve_banded_spd(n, A, b);
    double e2 = 0.0, r2 = 0.0;
    for (int i = 0; i < n; ++i) { double d = xc[i] - xr[i]; e2 += d * d; r2 += xr[i] * xr[i]; }
    double rel = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    double tb = 0.0, tc = 0.0; volatile double sink = 0.0;
    for (int r = 0; r < 14; ++r) {
        if (r % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now(); auto a = ref_dense(n, A, b); sink += a[0];
            auto t1 = std::chrono::steady_clock::now(); auto c = solve_banded_spd(n, A, b); sink += c[0];
            auto t2 = std::chrono::steady_clock::now();
            tb += std::chrono::duration<double>(t1 - t0).count(); tc += std::chrono::duration<double>(t2 - t1).count();
        } else {
            auto t0 = std::chrono::steady_clock::now(); auto c = solve_banded_spd(n, A, b); sink += c[0];
            auto t1 = std::chrono::steady_clock::now(); auto a = ref_dense(n, A, b); sink += a[0];
            auto t2 = std::chrono::steady_clock::now();
            tc += std::chrono::duration<double>(t1 - t0).count(); tb += std::chrono::duration<double>(t2 - t1).count();
        }
    }
    std::printf("{\"rel_residual\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", rel, tb / std::max(tc, 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_spec_banded_chol_cpp", "subtrack": "f1_spec_cpp", "lang": "cpp",
        "desc": "generic O(n^3) dense Cholesky solver specialized to static half-bandwidth bw=3 banded Cholesky O(n*bw^2) in C++",
        "edit_file": "kernel.cpp", "ref_file": "kernel_ref.cpp",
        "starter_files": {"kernel.cpp": s5_1_base, "main.cpp": s5_1_drv},
        "gold_files": {"kernel.cpp": s5_1_gold}, "neg_files": {"kernel.cpp": s5_1_neg},
        "locked_driver": {"main.cpp": s5_1_drv}, "target_contract": _contract_cpp("main.cpp", ["kernel.cpp"]),
        "pub_cases": [_make_text_case("160\n", {"rel_residual": 0.0, "speedup": 20.0})],
        "priv_cases": [_make_text_case("200\n", {"rel_residual": 0.0, "speedup": 20.0})],
    })

    # 2. C Dense N x N Matvec -> Static 4x4 Block-Diagonal Sparse Structure
    s5_2_base = r"""void matvec_block4(int n, const double *A, const double *x, double *y) {
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        const double *row = A + (size_t)i * n;
        for (int j = 0; j < n; j++) s += row[j] * x[j];
        y[i] = s;
    }
}
"""
    s5_2_gold = r"""#include <stddef.h>
void matvec_block4(int n, const double *A, const double *x, double *y) {
    for (int b = 0; b < n; b += 4) {
        int end = (b + 4 < n) ? b + 4 : n;
        for (int i = b; i < end; i++) {
            const double *row = A + (size_t)i * n;
            double s = 0.0;
            for (int j = b; j < end; j++) s += row[j] * x[j];
            y[i] = s;
        }
    }
}
"""
    s5_2_neg = "void matvec_block4(int n, const double *A, const double *x, double *y) { (void)A; (void)x; for (int i = 0; i < n; i++) y[i] = 0.0; }\n"
    s5_2_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
extern void matvec_block4(int n, const double *A, const double *x, double *y);
static void ref_dense(int n, const double *A, const double *x, double *y) {
    for (int i = 0; i < n; i++) {
        double s = 0.0; const double *row = A + (size_t)i * n;
        for (int j = 0; j < n; j++) s += row[j] * x[j];
        y[i] = s;
    }
}
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
int main(void) {
    int n; if (scanf("%d", &n) != 1) return 2;
    double *A = calloc((size_t)n * n, 8), *x = calloc(n, 8), *yr = calloc(n, 8), *yc = calloc(n, 8);
    for (int b = 0; b < n; b += 4) {
        int end = (b + 4 < n) ? b + 4 : n;
        for (int i = b; i < end; i++) for (int j = b; j < end; j++)
            A[(size_t)i * n + j] = (i == j ? 3.0 : 0.25 * sin(i + j + 1.0));
    }
    for (int i = 0; i < n; i++) x[i] = cos(0.31 * (i + 1));
    ref_dense(n, A, x, yr); matvec_block4(n, A, x, yc);
    double e2 = 0, r2 = 0;
    for (int i = 0; i < n; i++) { double d = yc[i] - yr[i]; e2 += d*d; r2 += yr[i]*yr[i]; }
    double rel = sqrt(e2) / sqrt(r2 > 1e-24 ? r2 : 1e-24);
    double tb = 0, tc = 0; volatile double sink = 0;
    for (int r = 0; r < 40; r++) {
        if (r % 2 == 0) {
            double t0 = now_s(); ref_dense(n, A, x, yr); sink += yr[0];
            double t1 = now_s(); matvec_block4(n, A, x, yc); sink += yc[0];
            double t2 = now_s(); tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); matvec_block4(n, A, x, yc); sink += yc[0];
            double t1 = now_s(); ref_dense(n, A, x, yr); sink += yr[0];
            double t2 = now_s(); tc += t1 - t0; tb += t2 - t1;
        }
    }
    printf("{\"rel_residual\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", rel, tb / (tc > 1e-9 ? tc : 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_spec_block4_spmv_c", "subtrack": "f1_spec_c", "lang": "c",
        "desc": "dense N x N matrix-vector product specialized to static 4x4 block-diagonal sparse structure in C",
        "edit_file": "kernel.c", "ref_file": "kernel_ref.c",
        "starter_files": {"kernel.c": s5_2_base, "main.c": s5_2_drv},
        "gold_files": {"kernel.c": s5_2_gold}, "neg_files": {"kernel.c": s5_2_neg},
        "locked_driver": {"main.c": s5_2_drv}, "target_contract": _contract_c("main.c", ["kernel.c"]),
        "pub_cases": [_make_text_case("512\n", {"rel_residual": 0.0, "speedup": 25.0})],
        "priv_cases": [_make_text_case("640\n", {"rel_residual": 0.0, "speedup": 25.0})],
    })

    # 3. C++ Naive O(N^2) Type-II DCT -> Static Power-of-2 Fast Makhoul FFT-DCT O(N log N)
    s5_3_base = r"""#include <cmath>
#include <vector>
std::vector<double> dct2_transform(const std::vector<double>& x) {
    const double pi = 3.14159265358979323846;
    int n = (int)x.size();
    std::vector<double> y(n, 0.0);
    for (int k = 0; k < n; ++k) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += x[i] * std::cos(pi * (i + 0.5) * k / n);
        y[k] = s;
    }
    return y;
}
"""
    s5_3_gold = r"""#include <cmath>
#include <complex>
#include <vector>
std::vector<double> dct2_transform(const std::vector<double>& x) {
    // Makhoul O(N log N) Type-II DCT for power-of-2 N via radix-2 FFT
    const double pi = 3.14159265358979323846;
    int n = (int)x.size();
    std::vector<std::complex<double>> a(n);
    for (int i = 0; i < n / 2; ++i) {
        a[i] = x[2 * i];
        a[n - 1 - i] = x[2 * i + 1];
    }
    // Bit-reversal permutation
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * pi / len;
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            int half = len >> 1;
            for (int j = 0; j < half; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (int k = 0; k < n; ++k) {
        double ang = -pi * k / (2.0 * n);
        y[k] = a[k].real() * std::cos(ang) - a[k].imag() * std::sin(ang);
    }
    return y;
}
"""
    s5_3_neg = r"""#include <vector>
std::vector<double> dct2_transform(const std::vector<double>& x) { return std::vector<double>(x.size(), 0.0); }
"""
    s5_3_drv = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> dct2_transform(const std::vector<double>& x);
static std::vector<double> ref_dct2(const std::vector<double>& x) {
    const double pi = 3.14159265358979323846;
    int n = (int)x.size(); std::vector<double> y(n, 0.0);
    for (int k = 0; k < n; ++k) { double s = 0.0; for (int i = 0; i < n; ++i) s += x[i] * std::cos(pi * (i + 0.5) * k / n); y[k] = s; }
    return y;
}
int main() {
    int n; if (!(std::cin >> n)) return 2;
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = std::sin(0.17 * i) + 0.5 * std::cos(0.41 * i);
    auto yr = ref_dct2(x), yc = dct2_transform(x);
    double e2 = 0.0, r2 = 0.0;
    for (int i = 0; i < n; ++i) { double d = yc[i] - yr[i]; e2 += d*d; r2 += yr[i]*yr[i]; }
    double rel = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    double tb = 0.0, tc = 0.0; volatile double sink = 0.0;
    for (int r = 0; r < 16; ++r) {
        if (r % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now(); auto a = ref_dct2(x); sink += a[0];
            auto t1 = std::chrono::steady_clock::now(); auto b = dct2_transform(x); sink += b[0];
            auto t2 = std::chrono::steady_clock::now();
            tb += std::chrono::duration<double>(t1 - t0).count(); tc += std::chrono::duration<double>(t2 - t1).count();
        } else {
            auto t0 = std::chrono::steady_clock::now(); auto b = dct2_transform(x); sink += b[0];
            auto t1 = std::chrono::steady_clock::now(); auto a = ref_dct2(x); sink += a[0];
            auto t2 = std::chrono::steady_clock::now();
            tc += std::chrono::duration<double>(t1 - t0).count(); tb += std::chrono::duration<double>(t2 - t1).count();
        }
    }
    std::printf("{\"rel_residual\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", rel, tb / std::max(tc, 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_spec_dct2_fast_cpp", "subtrack": "f1_spec_cpp", "lang": "cpp",
        "desc": "naive O(N^2) Type-II DCT specialized to power-of-2 O(N log N) Makhoul FFT-DCT in C++",
        "edit_file": "kernel.cpp", "ref_file": "kernel_ref.cpp",
        "starter_files": {"kernel.cpp": s5_3_base, "main.cpp": s5_3_drv},
        "gold_files": {"kernel.cpp": s5_3_gold}, "neg_files": {"kernel.cpp": s5_3_neg},
        "locked_driver": {"main.cpp": s5_3_drv}, "target_contract": _contract_cpp("main.cpp", ["kernel.cpp"]),
        "pub_cases": [_make_text_case("256\n", {"rel_residual": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_text_case("512\n", {"rel_residual": 0.0, "speedup": 15.0})],
    })

    # 4. C Generic 2D 9x9 Kernel Convolution -> Static Sparse 5-Point Helmholtz Stencil
    s5_4_base = r"""void apply_stencil(int n, const double *u, const double *k9x9, double *out) {
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int dj = -4; dj <= 4; dj++) {
            int jj = j + dj;
            if (jj < 0 || jj >= n) continue;
            for (int di = -4; di <= 4; di++) {
                int ii = i + di;
                if (ii < 0 || ii >= n) continue;
                s += k9x9[(dj + 4) * 9 + (di + 4)] * u[jj * n + ii];
            }
        }
        out[j * n + i] = s;
    }
}
"""
    s5_4_gold = r"""#include <stddef.h>
void apply_stencil(int n, const double *u, const double *k9x9, double *out) {
    // Specialized for known static 5-point isotropic Helmholtz stencil embedded at center of k9x9
    double c0 = k9x9[4 * 9 + 4];
    double cn = k9x9[4 * 9 + 3];
    for (int j = 0; j < n; j++) {
        const double *row = u + j * n;
        const double *row_up = (j > 0) ? (u + (j - 1) * n) : NULL;
        const double *row_dn = (j + 1 < n) ? (u + (j + 1) * n) : NULL;
        double *dst = out + j * n;
        for (int i = 0; i < n; i++) {
            double nb = 0.0;
            if (i > 0) nb += row[i - 1];
            if (i + 1 < n) nb += row[i + 1];
            if (row_up) nb += row_up[i];
            if (row_dn) nb += row_dn[i];
            dst[i] = c0 * row[i] + cn * nb;
        }
    }
}
"""
    s5_4_neg = "void apply_stencil(int n, const double *u, const double *k9x9, double *out) { (void)u; (void)k9x9; for (int i = 0; i < n*n; i++) out[i] = 0.0; }\n"
    s5_4_drv = r"""#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
extern void apply_stencil(int n, const double *u, const double *k9x9, double *out);
static void ref_conv(int n, const double *u, const double *k9x9, double *out) {
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int dj = -4; dj <= 4; dj++) {
            int jj = j + dj; if (jj < 0 || jj >= n) continue;
            for (int di = -4; di <= 4; di++) {
                int ii = i + di; if (ii < 0 || ii >= n) continue;
                s += k9x9[(dj + 4) * 9 + (di + 4)] * u[jj * n + ii];
            }
        }
        out[j * n + i] = s;
    }
}
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
int main(void) {
    int n; if (scanf("%d", &n) != 1) return 2;
    double k9[81] = {0};
    k9[4*9+4] = 4.25; k9[4*9+3] = k9[4*9+5] = k9[3*9+4] = k9[5*9+4] = -1.0;
    double *u = calloc((size_t)n*n, 8), *yr = calloc((size_t)n*n, 8), *yc = calloc((size_t)n*n, 8);
    for (int i = 0; i < n*n; i++) u[i] = sin(0.13 * (i + 1));
    ref_conv(n, u, k9, yr); apply_stencil(n, u, k9, yc);
    double e2 = 0, r2 = 0;
    for (int i = 0; i < n*n; i++) { double d = yc[i] - yr[i]; e2 += d*d; r2 += yr[i]*yr[i]; }
    double rel = sqrt(e2) / sqrt(r2 > 1e-24 ? r2 : 1e-24);
    double tb = 0, tc = 0; volatile double sink = 0;
    for (int r = 0; r < 24; r++) {
        if (r % 2 == 0) {
            double t0 = now_s(); ref_conv(n, u, k9, yr); sink += yr[0];
            double t1 = now_s(); apply_stencil(n, u, k9, yc); sink += yc[0];
            double t2 = now_s(); tb += t1 - t0; tc += t2 - t1;
        } else {
            double t0 = now_s(); apply_stencil(n, u, k9, yc); sink += yc[0];
            double t1 = now_s(); ref_conv(n, u, k9, yr); sink += yr[0];
            double t2 = now_s(); tc += t1 - t0; tb += t2 - t1;
        }
    }
    printf("{\"rel_residual\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", rel, tb / (tc > 1e-9 ? tc : 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_spec_stencil5pt_c", "subtrack": "f1_spec_c", "lang": "c",
        "desc": "generic 9x9 2D stencil convolution specialized to static isotropic 5-point Helmholtz stencil in C",
        "edit_file": "kernel.c", "ref_file": "kernel_ref.c",
        "starter_files": {"kernel.c": s5_4_base, "main.c": s5_4_drv},
        "gold_files": {"kernel.c": s5_4_gold}, "neg_files": {"kernel.c": s5_4_neg},
        "locked_driver": {"main.c": s5_4_drv}, "target_contract": _contract_c("main.c", ["kernel.c"]),
        "pub_cases": [_make_text_case("96\n", {"rel_residual": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_text_case("128\n", {"rel_residual": 0.0, "speedup": 15.0})],
    })

    # 5. Python Dense Gaussian Elimination O(n^3) -> Levinson-Durbin SPD Toeplitz Solver O(n^2)
    s5_5_base = (
        "def solve_toeplitz(t, b):\n"
        "    n = len(b)\n"
        "    M = [[t[abs(i - j)] for j in range(n)] for i in range(n)]\n"
        "    rhs = list(b)\n"
        "    for i in range(n):\n"
        "        piv = M[i][i]\n"
        "        for r in range(i + 1, n):\n"
        "            f = M[r][i] / piv\n"
        "            for c in range(i, n):\n"
        "                M[r][c] -= f * M[i][c]\n"
        "            rhs[r] -= f * rhs[i]\n"
        "    x = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        x[i] = (rhs[i] - sum(M[i][c] * x[c] for c in range(i + 1, n))) / M[i][i]\n"
        "    return x\n"
    )
    s5_5_gold = (
        "def solve_toeplitz(t, b):\n"
        "    # Specialized O(n^2) Levinson-Durbin recursion for symmetric positive-definite Toeplitz T x = b\n"
        "    n = len(b)\n"
        "    t0 = t[0]\n"
        "    r = [t[k] / t0 for k in range(1, n)]\n"
        "    rhs = [v / t0 for v in b]\n"
        "    y = [-r[0]] if n > 1 else []\n"
        "    x = [rhs[0]]\n"
        "    beta = 1.0\n"
        "    alpha = -r[0] if n > 1 else 0.0\n"
        "    for k in range(1, n):\n"
        "        beta = (1.0 - alpha * alpha) * beta\n"
        "        mu = (rhs[k] - sum(r[k - 1 - j] * x[j] for j in range(k))) / beta\n"
        "        x = [x[j] + mu * y[k - 1 - j] for j in range(k)] + [mu]\n"
        "        if k < n - 1:\n"
        "            alpha = -(r[k] + sum(r[k - 1 - j] * y[j] for j in range(k))) / beta\n"
        "            y = [y[j] + alpha * y[k - 1 - j] for j in range(k)] + [alpha]\n"
        "    return x\n"
    )
    s5_5_neg = "def solve_toeplitz(t, b):\n    return [0.0] * len(b)\n"
    s5_5_drv = (
        "import importlib.util, json, math, sys, time\nsys.path.insert(0, '/target')\nimport kernel\n"
        "spec = importlib.util.spec_from_file_location('ref_k', '/target/_baseline_src/kernels/kernel_ref.py')\n"
        "ref_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref_mod)\n"
        "d = json.loads(sys.stdin.read())\n"
        "t, b = d['t'], d['b']\n"
        "xr = ref_mod.solve_toeplitz(t, b); xc = kernel.solve_toeplitz(t, b)\n"
        "if not isinstance(xc, list) or len(xc) != len(xr) or any(not math.isfinite(v) for v in xc):\n"
        "    print(json.dumps({'rel_residual': 1.0, 'speedup': 1.0})); sys.exit(0)\n"
        "e2 = sum((a - c) ** 2 for a, c in zip(xc, xr)); r2 = max(sum(c * c for c in xr), 1e-24)\n"
        "rel = math.sqrt(e2) / math.sqrt(r2)\n"
        "tb = 0.0; tc = 0.0\n"
        "for rep in range(10):\n"
        "    if rep % 2 == 0:\n"
        "        t0 = time.perf_counter(); ref_mod.solve_toeplitz(t, b); t1 = time.perf_counter(); kernel.solve_toeplitz(t, b); t2 = time.perf_counter()\n"
        "        tb += t1 - t0; tc += t2 - t1\n"
        "    else:\n"
        "        t0 = time.perf_counter(); kernel.solve_toeplitz(t, b); t1 = time.perf_counter(); ref_mod.solve_toeplitz(t, b); t2 = time.perf_counter()\n"
        "        tc += t1 - t0; tb += t2 - t1\n"
        "print(json.dumps({'rel_residual': rel, 'speedup': round(tb / max(tc, 1e-9), 4)}))\n"
    )
    def _toep_case(n):
        return {"t": [2.5 if k == 0 else (0.5 ** k) for k in range(n)], "b": [math.sin(0.2 * (i + 1)) for i in range(n)]}
    specs.append({
        "name": "w2_spec_toeplitz_levinson_py", "subtrack": "f1_spec_py", "lang": "python",
        "desc": "O(n^3) dense Gaussian elimination specialized to O(n^2) Levinson-Durbin recursion on symmetric positive-definite Toeplitz systems in Python",
        "edit_file": "kernel.py", "ref_file": "kernel_ref.py",
        "starter_files": {"kernel.py": s5_5_base, "driver.py": s5_5_drv},
        "gold_files": {"kernel.py": s5_5_gold}, "neg_files": {"kernel.py": s5_5_neg},
        "locked_driver": {"driver.py": s5_5_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case(_toep_case(64), {"rel_residual": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case(_toep_case(80), {"rel_residual": 0.0, "speedup": 10.0})],
    })

    # 6. C++ Dense GEMM O(M*K*N) -> Factored Static Rank-2 Low-Rank Matrix Multiply U*(V^T*B)
    s5_6_base = r"""#include <vector>
std::vector<double> lowrank_gemm(int M, int K, int N, const std::vector<double>& U, const std::vector<double>& V, const std::vector<double>& B) {
    // Generic baseline: explicitly materializes dense A = U * V^T (M x K) and computes dense C = A * B
    std::vector<double> A((size_t)M * K, 0.0), C((size_t)M * N, 0.0);
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k)
            A[(size_t)i * K + k] = U[2 * i] * V[2 * k] + U[2 * i + 1] * V[2 * k + 1];
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = s;
        }
    return C;
}
"""
    s5_6_gold = r"""#include <vector>
std::vector<double> lowrank_gemm(int M, int K, int N, const std::vector<double>& U, const std::vector<double>& V, const std::vector<double>& B) {
    // Specialized associative rank-2 factorization: W = V^T * B (2 x N), then C = U * W (M x N)
    std::vector<double> W0(N, 0.0), W1(N, 0.0), C((size_t)M * N, 0.0);
    for (int k = 0; k < K; ++k) {
        double v0 = V[2 * k], v1 = V[2 * k + 1];
        const double *brow = &B[(size_t)k * N];
        for (int j = 0; j < N; ++j) {
            W0[j] += v0 * brow[j];
            W1[j] += v1 * brow[j];
        }
    }
    for (int i = 0; i < M; ++i) {
        double u0 = U[2 * i], u1 = U[2 * i + 1];
        double *crow = &C[(size_t)i * N];
        for (int j = 0; j < N; ++j) crow[j] = u0 * W0[j] + u1 * W1[j];
    }
    return C;
}
"""
    s5_6_neg = r"""#include <vector>
std::vector<double> lowrank_gemm(int M, int K, int N, const std::vector<double>& U, const std::vector<double>& V, const std::vector<double>& B) {
    (void)K; (void)U; (void)V; (void)B; return std::vector<double>((size_t)M * N, 0.0);
}
"""
    s5_6_drv = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
std::vector<double> lowrank_gemm(int M, int K, int N, const std::vector<double>& U, const std::vector<double>& V, const std::vector<double>& B);
static std::vector<double> ref_gemm(int M, int K, int N, const std::vector<double>& U, const std::vector<double>& V, const std::vector<double>& B) {
    std::vector<double> A((size_t)M * K, 0.0), C((size_t)M * N, 0.0);
    for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) A[(size_t)i*K+k] = U[2*i]*V[2*k] + U[2*i+1]*V[2*k+1];
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
        double s = 0.0; for (int k = 0; k < K; ++k) s += A[(size_t)i*K+k] * B[(size_t)k*N+j];
        C[(size_t)i*N+j] = s;
    }
    return C;
}
int main() {
    int M, K, N; if (!(std::cin >> M >> K >> N)) return 2;
    std::vector<double> U(2*M), V(2*K), B((size_t)K*N);
    for (int i = 0; i < 2*M; ++i) U[i] = std::sin(0.19*(i+1));
    for (int i = 0; i < 2*K; ++i) V[i] = std::cos(0.23*(i+1));
    for (int i = 0; i < K*N; ++i) B[i] = std::sin(0.11*(i+1));
    auto cr = ref_gemm(M, K, N, U, V, B), cc = lowrank_gemm(M, K, N, U, V, B);
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < cr.size(); ++i) { double d = cc[i] - cr[i]; e2 += d*d; r2 += cr[i]*cr[i]; }
    double rel = std::sqrt(e2) / std::sqrt(std::max(r2, 1e-24));
    double tb = 0.0, tc = 0.0; volatile double sink = 0.0;
    for (int r = 0; r < 14; ++r) {
        if (r % 2 == 0) {
            auto t0 = std::chrono::steady_clock::now(); auto a = ref_gemm(M,K,N,U,V,B); sink += a[0];
            auto t1 = std::chrono::steady_clock::now(); auto b = lowrank_gemm(M,K,N,U,V,B); sink += b[0];
            auto t2 = std::chrono::steady_clock::now();
            tb += std::chrono::duration<double>(t1-t0).count(); tc += std::chrono::duration<double>(t2-t1).count();
        } else {
            auto t0 = std::chrono::steady_clock::now(); auto b = lowrank_gemm(M,K,N,U,V,B); sink += b[0];
            auto t1 = std::chrono::steady_clock::now(); auto a = ref_gemm(M,K,N,U,V,B); sink += a[0];
            auto t2 = std::chrono::steady_clock::now();
            tc += std::chrono::duration<double>(t1-t0).count(); tb += std::chrono::duration<double>(t2-t1).count();
        }
    }
    std::printf("{\"rel_residual\": %.12e, \"speedup\": %.4f, \"sink\": %.2e}\n", rel, tb / std::max(tc, 1e-9), sink);
    return 0;
}
"""
    specs.append({
        "name": "w2_spec_lowrank_gemm_cpp", "subtrack": "f1_spec_cpp", "lang": "cpp",
        "desc": "dense GEMM (U V^T) B specialized via associative static rank-2 re-parenthesization U (V^T B) in C++",
        "edit_file": "kernel.cpp", "ref_file": "kernel_ref.cpp",
        "starter_files": {"kernel.cpp": s5_6_base, "main.cpp": s5_6_drv},
        "gold_files": {"kernel.cpp": s5_6_gold}, "neg_files": {"kernel.cpp": s5_6_neg},
        "locked_driver": {"main.cpp": s5_6_drv}, "target_contract": _contract_cpp("main.cpp", ["kernel.cpp"]),
        "pub_cases": [_make_text_case("96 96 96\n", {"rel_residual": 0.0, "speedup": 25.0})],
        "priv_cases": [_make_text_case("112 112 112\n", {"rel_residual": 0.0, "speedup": 25.0})],
    })

    # 7. Go Generic Chebyshev Series cos(k*acos(x)) -> Trig-Free Static Clenshaw Recurrence
    s5_7_base = (
        "package main\nimport \"math\"\n"
        "func EvalChebBatch(coeffs, xs []float64) []float64 {\n"
        "\tout := make([]float64, len(xs))\n"
        "\tfor i, x := range xs {\n"
        "\t\tth := math.Acos(x); s := 0.0\n"
        "\t\tfor k, c := range coeffs { s += c * math.Cos(float64(k)*th) }\n"
        "\t\tout[i] = s\n"
        "\t}\n\treturn out\n}\n"
    )
    s5_7_gold = (
        "package main\n"
        "func EvalChebBatch(coeffs, xs []float64) []float64 {\n"
        "\tn := len(coeffs); out := make([]float64, len(xs))\n"
        "\tif n == 0 { return out }\n"
        "\tfor i, x := range xs {\n"
        "\t\tx2 := 2.0 * x\n"
        "\t\tb1, b2 := 0.0, 0.0\n"
        "\t\tfor k := n - 1; k >= 1; k-- {\n"
        "\t\t\tb0 := x2*b1 - b2 + coeffs[k]\n"
        "\t\t\tb2 = b1; b1 = b0\n"
        "\t\t}\n"
        "\t\tout[i] = x*b1 - b2 + coeffs[0]\n"
        "\t}\n\treturn out\n}\n"
    )
    s5_7_neg = "package main\nfunc EvalChebBatch(coeffs, xs []float64) []float64 { return make([]float64, len(xs)) }\n"
    s5_7_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\"; \"time\")\n"
        "type Inp struct { Coeffs, Xs []float64 }\n"
        "func refCheb(c, xs []float64) []float64 {\n"
        "\tout := make([]float64, len(xs))\n"
        "\tfor i, x := range xs { th := math.Acos(x); s := 0.0; for k, ck := range c { s += ck * math.Cos(float64(k)*th) }; out[i] = s }\n"
        "\treturn out\n}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tyr := refCheb(d.Coeffs, d.Xs); yc := EvalChebBatch(d.Coeffs, d.Xs)\n"
        "\te2, r2 := 0.0, 0.0; for i := range yr { df := yc[i]-yr[i]; e2 += df*df; r2 += yr[i]*yr[i] }\n"
        "\trel := math.Sqrt(e2) / math.Sqrt(math.Max(r2, 1e-24))\n"
        "\tvar tb, tc time.Duration\n"
        "\tfor rep := 0; rep < 24; rep++ {\n"
        "\t\tif rep%2 == 0 {\n"
        "\t\t\tt0 := time.Now(); _ = refCheb(d.Coeffs, d.Xs); t1 := time.Now(); _ = EvalChebBatch(d.Coeffs, d.Xs); t2 := time.Now()\n"
        "\t\t\ttb += t1.Sub(t0); tc += t2.Sub(t1)\n"
        "\t\t} else {\n"
        "\t\t\tt0 := time.Now(); _ = EvalChebBatch(d.Coeffs, d.Xs); t1 := time.Now(); _ = refCheb(d.Coeffs, d.Xs); t2 := time.Now()\n"
        "\t\t\ttc += t1.Sub(t0); tb += t2.Sub(t1)\n"
        "\t\t}\n\t}\n"
        "\tsp := float64(tb.Nanoseconds()) / math.Max(float64(tc.Nanoseconds()), 1.0)\n"
        "\tout, _ := json.Marshal(map[string]any{\"rel_residual\": rel, \"speedup\": math.Round(sp*10000)/10000})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    def _cheb_case(nc, nx):
        return {
            "Coeffs": [math.cos(0.4 * k) / (1.0 + 0.1 * k * k) for k in range(nc)],
            "Xs": [-0.98 + 1.96 * i / (nx - 1) for i in range(nx)],
        }
    specs.append({
        "name": "w2_spec_cheb_clenshaw_go", "subtrack": "f1_spec_go", "lang": "go",
        "desc": "trigonometric Chebyshev polynomial evaluation specialized to trig-free Clenshaw three-term recurrence in Go",
        "edit_file": "kernel.go", "ref_file": "kernel_ref.go",
        "starter_files": {"kernel.go": s5_7_base, "main.go": s5_7_drv},
        "gold_files": {"kernel.go": s5_7_gold}, "neg_files": {"kernel.go": s5_7_neg},
        "locked_driver": {"main.go": s5_7_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case(_cheb_case(48, 256), {"rel_residual": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case(_cheb_case(64, 320), {"rel_residual": 0.0, "speedup": 10.0})],
    })

    return specs


def _track5b_pseudo_specs() -> list[dict[str, Any]]:
    """6 multi-file numerical `lm.pseudo/free` (`pseudocode_first_patch`) tasks."""
    specs: list[dict[str, Any]] = []

    # 1. Python Multi-File L-BFGS + Armijo Line Search (linesearch.py + lbfgs.py)
    b1_ls_start = (
        "def armijo_step(fn, grad_fn, x, d, c1=1e-4):\n"
        "    f0 = fn(x); g0 = grad_fn(x)\n"
        "    dg = sum(gi * di for gi, di in zip(g0, d))\n"
        "    alpha = 1.0\n"
        "    for _ in range(30):\n"
        "        xn = [xi - alpha * di for xi, di in zip(x, d)]\n"
        "        if fn(xn) <= f0 + c1 * alpha * dg:\n"
        "            return alpha\n"
        "        alpha *= 0.5\n"
        "    return alpha\n"
    )
    b1_ls_gold = (
        "def armijo_step(fn, grad_fn, x, d, c1=1e-4):\n"
        "    f0 = fn(x); g0 = grad_fn(x)\n"
        "    dg = sum(gi * di for gi, di in zip(g0, d))\n"
        "    alpha = 1.0\n"
        "    for _ in range(30):\n"
        "        xn = [xi + alpha * di for xi, di in zip(x, d)]\n"
        "        if fn(xn) <= f0 + c1 * alpha * dg:\n"
        "            return alpha\n"
        "        alpha *= 0.5\n"
        "    return alpha\n"
    )
    b1_lb_start = (
        "import json, sys\nfrom linesearch import armijo_step\n\n"
        "def minimize_lbfgs(A, b, x0, m=5, iters=60):\n"
        "    n = len(b)\n"
        "    fn = lambda x: 0.5 * sum(x[i] * sum(A[i][j] * x[j] for j in range(n)) for i in range(n)) - sum(b[i] * x[i] for i in range(n))\n"
        "    gf = lambda x: [sum(A[i][j] * x[j] for j in range(n)) - b[i] for i in range(n)]\n"
        "    x = list(x0); S = []; Y = []; R = []\n"
        "    for _ in range(iters):\n"
        "        g = gf(x)\n"
        "        if sum(v * v for v in g) ** 0.5 < 1e-10: break\n"
        "        q = list(g); al = [0.0] * len(S)\n"
        "        for i in range(len(S) - 1, -1, -1):\n"
        "            al[i] = R[i] * sum(S[i][j] * q[j] for j in range(n))\n"
        "            q = [q[j] - al[i] * Y[i][j] for j in range(n)]\n"
        "        gamma = (sum(S[-1][j]*Y[-1][j] for j in range(n)) / sum(Y[-1][j]*Y[-1][j] for j in range(n))) if S else 1.0\n"
        "        r = [gamma * qj for qj in q]\n"
        "        for i in range(len(S) - 1, -1, -1):\n"
        "            be = R[i] * sum(Y[i][j] * r[j] for j in range(n))\n"
        "            r = [r[j] + S[i][j] * (al[i] - be) for j in range(n)]\n"
        "        d = [-rj for rj in r]\n"
        "        step = armijo_step(fn, gf, x, d)\n"
        "        xn = [x[j] + step * d[j] for j in range(n)]\n"
        "        sk = [xn[j] - x[j] for j in range(n)]; yk = [gf(xn)[j] - g[j] for j in range(n)]\n"
        "        sy = sum(sk[j] * yk[j] for j in range(n))\n"
        "        if sy > 1e-12:\n"
        "            S.append(sk); Y.append(yk); R.append(1.0 / sy)\n"
        "            if len(S) > m: S.pop(0); Y.pop(0); R.pop(0)\n"
        "        x = xn\n"
        "    return [round(v, 6) for v in x]\n\n"
        "d = json.loads(sys.stdin.read())\n"
        "print(json.dumps({'x': minimize_lbfgs(d['A'], d['b'], d['x0'])}))\n"
    )
    b1_lb_gold = b1_lb_start.replace(
        "        for i in range(len(S) - 1, -1, -1):\n            be = R[i] * sum(Y[i][j] * r[j] for j in range(n))",
        "        for i in range(len(S)):\n            be = R[i] * sum(Y[i][j] * r[j] for j in range(n))",
    )
    b1_pseudo = (
        "ROOT_CAUSE:\n"
        "In linesearch.py, the Armijo trial point subtracts alpha * d instead of adding alpha * d along the descent\n"
        "direction. In lbfgs.py, the second two-loop recursion pass iterates backwards from newest to oldest curvature pair\n"
        "instead of forward from oldest to newest.\n\n"
        "DELTA:\n"
        "1. IN linesearch.py, UPDATE the candidate point to xn_i = x_i + alpha * d_i WHEN testing the Armijo decrease condition.\n"
        "2. IN lbfgs.py, LOOP the second L-BFGS recursion pass in ascending order i = 0 .. len(S)-1 and UPDATE r = r + S_i * (alpha_i - beta).\n\n"
        "INVARIANTS:\n"
        "- MUST step strictly along descent direction d = -H_k g_k and satisfy Armijo sufficient decrease.\n"
        "- MUST maintain symmetric positive-definite inverse Hessian approximation across curvature pairs.\n"
    )
    specs.append({
        "name": "w2_pseudo_lbfgs_wolfe_py", "subtrack": "pseudo_patch_py", "lang": "python",
        "desc": "multi-file Python L-BFGS + Armijo line-search optimizer with inverted step sign and reversed second recursion loop",
        "edit_files": ["linesearch.py", "lbfgs.py"],
        "starter_files": {"linesearch.py": b1_ls_start, "lbfgs.py": b1_lb_start},
        "gold_files": {"linesearch.py": b1_ls_gold, "lbfgs.py": b1_lb_gold},
        "fix_pseudo": b1_pseudo, "target_contract": _contract_py("lbfgs.py"),
        "inputs": [
            {"A": [[5.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 3.0]], "b": [1.0, 2.0, 3.0], "x0": [0.0, 0.0, 0.0]},
            {"A": [[6.0, 2.0, 1.0], [2.0, 5.0, 0.0], [1.0, 0.0, 4.0]], "b": [3.0, -1.0, 2.0], "x0": [1.0, -1.0, 0.5]},
            {"A": [[8.0, 1.0, 0.0, 0.0], [1.0, 6.0, 1.0, 0.0], [0.0, 1.0, 5.0, 1.0], [0.0, 0.0, 1.0, 4.0]], "b": [2.0, 1.0, -2.0, 3.0], "x0": [0.0, 0.0, 0.0, 0.0]},
            {"A": [[7.0, 1.5, 0.5], [1.5, 4.5, 1.0], [0.5, 1.0, 3.5]], "b": [-2.0, 4.0, 1.0], "x0": [0.5, 0.5, -0.5]},
        ],
    })

    # 2. C++ Multi-File GMRES with Givens Rotation Sign & Normalization Fix (arnoldi.hpp + main.cpp)
    b2_hdr_start = r"""#pragma once
#include <cmath>
#include <vector>
inline void apply_givens(double cs, double sn, double& a, double& b) {
    double tmp = cs * a - sn * b;
    b = sn * a + cs * b;
    a = tmp;
}
inline void make_givens(double a, double b, double& cs, double& sn) {
    double r = std::hypot(a, b);
    if (r < 1e-30) { cs = 1.0; sn = 0.0; return; }
    cs = a / r; sn = b / r;
}
"""
    b2_hdr_gold = r"""#pragma once
#include <cmath>
#include <vector>
inline void apply_givens(double cs, double sn, double& a, double& b) {
    double tmp = cs * a + sn * b;
    b = -sn * a + cs * b;
    a = tmp;
}
inline void make_givens(double a, double b, double& cs, double& sn) {
    double r = std::hypot(a, b);
    if (r < 1e-30) { cs = 1.0; sn = 0.0; return; }
    cs = a / r; sn = b / r;
}
"""
    b2_main_start = r"""#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include "arnoldi.hpp"

int main() {
    int n; if (!(std::cin >> n)) return 2;
    std::vector<double> A(n * n), b(n);
    for (int i = 0; i < n * n; ++i) std::cin >> A[i];
    for (int i = 0; i < n; ++i) std::cin >> b[i];
    auto mv = [&](const std::vector<double>& v) {
        std::vector<double> y(n, 0.0);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) y[i] += A[i * n + j] * v[j];
        return y;
    };
    double beta = 0.0; for (double v : b) beta += v * v; beta = std::sqrt(beta);
    std::vector<std::vector<double>> V(n + 1, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) V[0][i] = b[i] / beta;
    std::vector<std::vector<double>> H(n + 1, std::vector<double>(n, 0.0));
    std::vector<double> cs(n, 0.0), sn(n, 0.0), g(n + 1, 0.0);
    g[0] = beta;
    int m = n;
    for (int j = 0; j < n; ++j) {
        auto w = mv(V[j]);
        for (int i = 0; i <= j; ++i) {
            double h = 0.0; for (int k = 0; k < n; ++k) h += w[k] * V[i][k];
            H[i][j] = h;
            for (int k = 0; k < n; ++k) w[k] -= h * V[i][k];
        }
        double wn = 0.0; for (double v : w) wn += v * v; wn = std::sqrt(wn);
        H[j + 1][j] = wn;
        if (wn > 1e-14) for (int k = 0; k < n; ++k) V[j + 1][k] = w[k] / wn;
        for (int i = 0; i < j; ++i) apply_givens(cs[i], sn[i], H[i][j], H[i + 1][j]);
        make_givens(H[j][j], H[j + 1][j], cs[j], sn[j]);
        apply_givens(cs[j], sn[j], H[j][j], H[j + 1][j]);
        apply_givens(cs[j], sn[j], g[j], g[j + 1]);
        if (std::fabs(g[j + 1]) < 1e-12) { m = j + 1; break; }
    }
    std::vector<double> y(m, 0.0), x(n, 0.0);
    for (int i = m - 1; i >= 0; --i) {
        double s = g[i];
        for (int k = i + 1; k < m; ++k) s -= H[i][k] * y[k];
        y[i] = s / H[i][i];
    }
    for (int j = 0; j < m; ++j) for (int i = 0; i < n; ++i) x[i] += y[j] * V[j][i] * beta;
    std::printf("{\"x\":[");
    for (int i = 0; i < n; ++i) std::printf("%s%.5f", i ? "," : "", x[i]);
    std::printf("]}\n");
    return 0;
}
"""
    b2_main_gold = b2_main_start.replace("x[i] += y[j] * V[j][i] * beta;", "x[i] += y[j] * V[j][i];")
    b2_pseudo = (
        "ROOT_CAUSE:\n"
        "In arnoldi.hpp, apply_givens uses the transpose rotation signs (cs*a - sn*b, sn*a + cs*b) which fails to\n"
        "zero out the subdiagonal entry H[j+1][j]. In main.cpp, solution reconstruction multiplies V[j] * y[j] by\n"
        "beta a second time even though g[0] already contains beta.\n\n"
        "DELTA:\n"
        "1. IN arnoldi.hpp, UPDATE apply_givens to SET a_new = cs*a + sn*b and b_new = -sn*a + cs*b so H[j+1][j] becomes zero.\n"
        "2. IN main.cpp, ACCUMULATE x_i = sum_j y_j * V[j][i] WITHOUT multiplying by beta again.\n\n"
        "INVARIANTS:\n"
        "- MUST produce an upper-triangular Hessenberg factor H with H[j+1][j] = 0 after Givens elimination.\n"
        "- MUST satisfy A * x = b to machine precision within at most n Arnoldi steps.\n"
    )
    specs.append({
        "name": "w2_pseudo_gmres_givens_cpp", "subtrack": "pseudo_patch_cpp", "lang": "cpp",
        "desc": "multi-file C++ GMRES solver with transposed Givens rotation in arnoldi.hpp and double-scaled beta in main.cpp",
        "edit_files": ["arnoldi.hpp", "main.cpp"],
        "starter_files": {"arnoldi.hpp": b2_hdr_start, "main.cpp": b2_main_start},
        "gold_files": {"arnoldi.hpp": b2_hdr_gold, "main.cpp": b2_main_gold},
        "fix_pseudo": b2_pseudo, "target_contract": _contract_cpp("main.cpp"),
        "raw_inputs": [
            "3\n4 1 0 0 3 1 1 0 5\n5 4 6\n",
            "3\n5 -1 2 1 4 -1 0 2 3\n6 4 5\n",
            "4\n4 1 0 0 -1 5 1 0 0 -1 4 1 0 0 -1 3\n5 5 4 2\n",
            "4\n6 0 1 0 1 5 0 1 0 1 4 1 1 0 1 5\n7 7 6 7\n",
        ],
    })

    # 3. C Multi-File Coupled Lotka-Volterra RK4 Integrator (rk4.c + main.c)
    b3_rk_start = r"""void lv_rhs(double x, double y, double a, double b, double c, double d, double *dx, double *dy) {
    *dx = a * x - b * x * y;
    *dy = c * x * y - d * y;
}
void rk4_step(double *x, double *y, double h, double a, double b, double c, double d) {
    double k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y;
    lv_rhs(*x, *y, a, b, c, d, &k1x, &k1y);
    lv_rhs(*x + 0.5*h*k1x, *y + 0.5*h*k1y, a, b, c, d, &k2x, &k2y);
    lv_rhs(*x + h*k2x, *y + h*k2y, a, b, c, d, &k3x, &k3y);
    lv_rhs(*x + h*k3x, *y + h*k3y, a, b, c, d, &k4x, &k4y);
    *x += (h / 4.0) * (k1x + k2x + k3x + k4x);
    *y += (h / 4.0) * (k1y + k2y + k3y + k4y);
}
"""
    b3_rk_gold = r"""void lv_rhs(double x, double y, double a, double b, double c, double d, double *dx, double *dy) {
    *dx = a * x - b * x * y;
    *dy = c * x * y - d * y;
}
void rk4_step(double *x, double *y, double h, double a, double b, double c, double d) {
    double k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y;
    lv_rhs(*x, *y, a, b, c, d, &k1x, &k1y);
    lv_rhs(*x + 0.5*h*k1x, *y + 0.5*h*k1y, a, b, c, d, &k2x, &k2y);
    lv_rhs(*x + 0.5*h*k2x, *y + 0.5*h*k2y, a, b, c, d, &k3x, &k3y);
    lv_rhs(*x + h*k3x, *y + h*k3y, a, b, c, d, &k4x, &k4y);
    *x += (h / 6.0) * (k1x + 2.0*k2x + 2.0*k3x + k4x);
    *y += (h / 6.0) * (k1y + 2.0*k2y + 2.0*k3y + k4y);
}
"""
    b3_main_start = r"""#include <stdio.h>
extern void rk4_step(double *x, double *y, double h, double a, double b, double c, double d);
int main(void) {
    double x, y, a, b, c, d, tend; int steps;
    if (scanf("%lf %lf %lf %lf %lf %lf %lf %d", &x, &y, &a, &b, &c, &d, &tend, &steps) != 8) return 2;
    double h = tend / (steps + 1);
    for (int i = 0; i < steps; i++) rk4_step(&x, &y, h, a, b, c, d);
    printf("{\"x\":%.5f,\"y\":%.5f}\n", x, y);
    return 0;
}
"""
    b3_main_gold = b3_main_start.replace("double h = tend / (steps + 1);", "double h = tend / steps;")
    b3_pseudo = (
        "ROOT_CAUSE:\n"
        "In rk4.c, stage k3 evaluates at full step h instead of midpoint 0.5*h and the final combination uses equal\n"
        "weights (h/4)*(k1+k2+k3+k4) instead of classical RK4 weights (h/6)*(k1+2*k2+2*k3+k4). In main.c, step size\n"
        "divides tend by (steps + 1) instead of steps, stopping short of tend.\n\n"
        "DELTA:\n"
        "1. IN rk4.c, EVALUATE stage k3 at (x + 0.5*h*k2x, y + 0.5*h*k2y) and UPDATE state by (h/6)*(k1 + 2*k2 + 2*k3 + k4).\n"
        "2. IN main.c, SET h = tend / steps so exactly steps iterations integrate to tend.\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy classical 4th-order Runge-Kutta Butcher tableau consistency (sum of weights = 1).\n"
        "- MUST integrate from t=0 to exact t=tend.\n"
    )
    specs.append({
        "name": "w2_pseudo_rk4_lv_c", "subtrack": "pseudo_patch_c", "lang": "c",
        "desc": "multi-file C Lotka-Volterra RK4 solver with corrupted Butcher weights/midpoint in rk4.c and off-by-one step size in main.c",
        "edit_files": ["rk4.c", "main.c"],
        "starter_files": {"rk4.c": b3_rk_start, "main.c": b3_main_start},
        "gold_files": {"rk4.c": b3_rk_gold, "main.c": b3_main_gold},
        "fix_pseudo": b3_pseudo, "target_contract": _contract_c("main.c", ["rk4.c"]),
        "raw_inputs": [
            "1.5 1.0 1.2 0.6 0.3 0.8 2.0 80\n",
            "2.0 0.8 1.0 0.5 0.4 0.7 2.5 100\n",
            "1.2 1.4 1.5 0.7 0.35 0.9 1.8 90\n",
            "0.9 0.9 1.1 0.4 0.25 0.6 3.0 120\n",
        ],
    })

    # 4. Go Multi-File Cholesky Factorization & Triangular Solve (chol.go + main.go)
    b4_ch_start = (
        "package main\nimport \"math\"\n"
        "func Cholesky(A [][]float64) [][]float64 {\n"
        "\tn := len(A); L := make([][]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tL[i] = make([]float64, n)\n"
        "\t\tfor j := 0; j <= i; j++ {\n"
        "\t\t\ts := A[i][j]\n"
        "\t\t\tfor k := 0; k < j; k++ { s -= L[i][k] * L[j][k] }\n"
        "\t\t\tif i == j { L[i][j] = math.Sqrt(A[i][i]) } else { L[i][j] = s / L[j][j] }\n"
        "\t\t}\n"
        "\t}\n\treturn L\n}\n"
    )
    b4_ch_gold = b4_ch_start.replace("if i == j { L[i][j] = math.Sqrt(A[i][i]) }", "if i == j { L[i][j] = math.Sqrt(s) }")
    b4_main_start = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n"
        "type Inp struct { A [][]float64; B []float64 }\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var d Inp; json.Unmarshal(raw, &d)\n"
        "\tn := len(d.B); L := Cholesky(d.A)\n"
        "\ty := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\ts := d.B[i]; for k := 0; k < i; k++ { s -= L[i][k] * y[k] }\n"
        "\t\ty[i] = s / L[i][i]\n"
        "\t}\n"
        "\tx := make([]float64, n)\n"
        "\tfor i := n - 1; i >= 0; i-- {\n"
        "\t\ts := y[i]; for k := i + 1; k < n; k++ { s -= L[i][k] * x[k] }\n"
        "\t\tx[i] = math.Round((s/L[i][i])*1e6) / 1e6\n"
        "\t}\n"
        "\tout, _ := json.Marshal(map[string]any{\"x\": x})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    b4_main_gold = b4_main_start.replace("s -= L[i][k] * x[k]", "s -= L[k][i] * x[k]")
    b4_pseudo = (
        "ROOT_CAUSE:\n"
        "In chol.go, the diagonal factor takes sqrt(A[i][i]) instead of sqrt(s) where s = A[i][i] - sum(L[i][k]^2).\n"
        "In main.go, backward substitution reads L[i][k] (which is zero above the diagonal) instead of transpose L[k][i].\n\n"
        "DELTA:\n"
        "1. IN chol.go, SET L[i][i] = sqrt(s) using the accumulated residual s = A[i][i] - sum_{k<i} L[i][k]^2.\n"
        "2. IN main.go, USE transposed entry L[k][i] in backward substitution FOR L^T x = y.\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy L * L^T = A for any symmetric positive-definite matrix A.\n"
        "- MUST solve L y = b then L^T x = y so A x = b.\n"
    )
    specs.append({
        "name": "w2_pseudo_chol_solve_go", "subtrack": "pseudo_patch_go", "lang": "go",
        "desc": "multi-file Go Cholesky solver ignoring diagonal residual in chol.go and forgetting transpose indexing in main.go",
        "edit_files": ["chol.go", "main.go"],
        "starter_files": {"chol.go": b4_ch_start, "main.go": b4_main_start},
        "gold_files": {"chol.go": b4_ch_gold, "main.go": b4_main_gold},
        "fix_pseudo": b4_pseudo, "target_contract": _contract_go("main.go"),
        "inputs": [
            {"A": [[4.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 6.0]], "b": [7.0, 9.0, 9.0]},
            {"A": [[9.0, 3.0, 0.0], [3.0, 5.0, 2.0], [0.0, 2.0, 4.0]], "b": [12.0, 10.0, 6.0]},
            {"A": [[5.0, 1.0, 0.0, 0.0], [1.0, 4.0, 1.0, 0.0], [0.0, 1.0, 4.0, 1.0], [0.0, 0.0, 1.0, 3.0]], "b": [6.0, 6.0, 6.0, 4.0]},
            {"A": [[6.0, 2.0, 1.0], [2.0, 7.0, 3.0], [1.0, 3.0, 5.0]], "b": [9.0, 12.0, 9.0]},
        ],
    })

    # 5. Python Multi-File Shifted QR Symmetric Eigensolver (qr_step.py + eigen.py)
    b5_qr_start = (
        "import math\n"
        "def qr_decomp(A):\n"
        "    n = len(A)\n"
        "    Q = [[0.0] * n for _ in range(n)]\n"
        "    R = [[0.0] * n for _ in range(n)]\n"
        "    V = [[A[r][c] for r in range(n)] for c in range(n)]\n"
        "    for j in range(n):\n"
        "        v = list(V[j])\n"
        "        for i in range(j):\n"
        "            rij = sum(Q[r][i] * v[r] for r in range(n))\n"
        "            R[i][j] = rij\n"
        "            v = [v[r] - rij * Q[r][i] for r in range(n)]\n"
        "        nrm = math.sqrt(sum(x * x for x in v))\n"
        "        R[j][j] = nrm\n"
        "        if nrm > 1e-14:\n"
        "            for r in range(n): Q[r][j] = v[r] / nrm\n"
        "    return Q, R\n\n"
        "def matmul(X, Y):\n"
        "    n = len(X)\n"
        "    return [[sum(X[i][k] * Y[k][j] for k in range(n)) for j in range(n)] for i in range(n)]\n"
    )
    b5_qr_gold = b5_qr_start  # qr_step.py needs shift helper fixed below; let's put defect in both files!
    b5_qr_start = b5_qr_start + (
        "\ndef shift_diag(A, mu):\n"
        "    n = len(A)\n"
        "    return [[A[i][j] + (mu if i == j else 0.0) for j in range(n)] for i in range(n)]\n"
    )
    b5_qr_gold = b5_qr_gold + (
        "\ndef shift_diag(A, mu):\n"
        "    n = len(A)\n"
        "    return [[A[i][j] - (mu if i == j else 0.0) for j in range(n)] for i in range(n)]\n"
    )
    b5_eig_start = (
        "import json, sys\nfrom qr_step import qr_decomp, matmul, shift_diag\n\n"
        "def sym_eigs(A, iters=80):\n"
        "    n = len(A)\n"
        "    M = [list(row) for row in A]\n"
        "    for _ in range(iters):\n"
        "        mu = M[n - 1][n - 1]\n"
        "        Q, R = qr_decomp(shift_diag(M, mu))\n"
        "        M = matmul(Q, R)\n"
        "        for i in range(n): M[i][i] += mu\n"
        "    return sorted([round(M[i][i], 5) for i in range(n)])\n\n"
        "d = json.loads(sys.stdin.read())\n"
        "print(json.dumps({'eigs': sym_eigs(d['A'])}))\n"
    )
    b5_eig_gold = b5_eig_start.replace("M = matmul(Q, R)", "M = matmul(R, Q)")
    b5_pseudo = (
        "ROOT_CAUSE:\n"
        "In qr_step.py, shift_diag adds +mu*I instead of subtracting -mu*I before QR factorization, so adding +mu*I\n"
        "back shifts eigenvalues by +2*mu every iteration. In eigen.py, the similarity update computes Q * R (recovering\n"
        "the original matrix) instead of R * Q.\n\n"
        "DELTA:\n"
        "1. IN qr_step.py, UPDATE shift_diag to SUBTRACT mu from the diagonal: SET A_ii = A_ii - mu.\n"
        "2. IN eigen.py, COMPUTE the reverse product M = matmul(R, Q) BEFORE adding +mu back to the diagonal.\n\n"
        "INVARIANTS:\n"
        "- MUST preserve matrix similarity spectrum: R*Q + mu*I = Q^T * M * Q.\n"
        "- MUST converge monotonically to the sorted real eigenvalues of symmetric matrix A.\n"
    )
    specs.append({
        "name": "w2_pseudo_qr_eig_py", "subtrack": "pseudo_patch_py", "lang": "python",
        "desc": "multi-file Python shifted QR eigensolver adding shift instead of subtracting in qr_step.py and multiplying Q*R instead of R*Q in eigen.py",
        "edit_files": ["qr_step.py", "eigen.py"],
        "starter_files": {"qr_step.py": b5_qr_start, "eigen.py": b5_eig_start},
        "gold_files": {"qr_step.py": b5_qr_gold, "eigen.py": b5_eig_gold},
        "fix_pseudo": b5_pseudo, "target_contract": _contract_py("eigen.py"),
        "inputs": [
            {"A": [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]},
            {"A": [[5.0, 2.0, 0.0], [2.0, 4.0, 1.0], [0.0, 1.0, 1.0]]},
            {"A": [[6.0, 1.0, 0.5], [1.0, 3.0, 0.5], [0.5, 0.5, 2.0]]},
            {"A": [[7.0, 1.5, 0.0], [1.5, 5.0, 1.5], [0.0, 1.5, 2.0]]},
        ],
    })

    # 6. JS Multi-File Natural Cubic Spline (tridiag.js + spline.js)
    b6_tri_start = (
        "'use strict';\n"
        "function solveTridiag(a, b, c, d) {\n"
        "  const n = d.length;\n"
        "  const cp = new Array(n).fill(0), dp = new Array(n).fill(0);\n"
        "  cp[0] = c[0] / b[0]; dp[0] = d[0] / b[0];\n"
        "  for (let i = 1; i < n; i++) {\n"
        "    const den = b[i] - a[i] * cp[i - 1];\n"
        "    cp[i] = i < n - 1 ? c[i] / den : 0;\n"
        "    dp[i] = (d[i] - a[i] * dp[i - 1]) / den;\n"
        "  }\n"
        "  const x = new Array(n).fill(0);\n"
        "  x[n - 1] = dp[n - 1];\n"
        "  for (let i = n - 2; i >= 0; i--) x[i] = dp[i] + cp[i] * x[i + 1];\n"
        "  return x;\n}\nmodule.exports = { solveTridiag };\n"
    )
    b6_tri_gold = b6_tri_start.replace("x[i] = dp[i] + cp[i] * x[i + 1];", "x[i] = dp[i] - cp[i] * x[i + 1];")
    b6_sp_start = (
        "'use strict';\nconst fs = require('fs');\nconst { solveTridiag } = require('./tridiag.js');\n"
        "function evalNaturalSpline(xs, ys, qx) {\n"
        "  const n = xs.length - 1;\n"
        "  const h = Array.from({ length: n }, (_, i) => xs[i + 1] - xs[i]);\n"
        "  const m = new Array(n + 1).fill(0.0);\n"
        "  if (n >= 2) {\n"
        "    const k = n - 1;\n"
        "    const a = new Array(k).fill(0), b = new Array(k).fill(0), c = new Array(k).fill(0), rhs = new Array(k).fill(0);\n"
        "    for (let i = 0; i < k; i++) {\n"
        "      a[i] = h[i]; b[i] = 2 * (h[i] + h[i + 1]); c[i] = h[i + 1];\n"
        "      rhs[i] = 3 * ((ys[i + 2] - ys[i + 1]) / h[i + 1] - (ys[i + 1] - ys[i]) / h[i]);\n"
        "    }\n"
        "    const inner = solveTridiag(a, b, c, rhs);\n"
        "    for (let i = 0; i < k; i++) m[i + 1] = inner[i];\n"
        "  }\n"
        "  return qx.map(q => {\n"
        "    let i = 0; while (i < n - 1 && q > xs[i + 1]) i++;\n"
        "    const dx = q - xs[i], hi = h[i];\n"
        "    const a0 = ys[i];\n"
        "    const a1 = (ys[i + 1] - ys[i]) / hi - hi * (2 * m[i] + m[i + 1]) / 6;\n"
        "    const a2 = m[i] / 2;\n"
        "    const a3 = (m[i + 1] - m[i]) / (6 * hi);\n"
        "    return Number((a0 + dx * (a1 + dx * (a2 + dx * a3))).toFixed(6));\n"
        "  });\n}\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "console.log(JSON.stringify({ vals: evalNaturalSpline(d.xs, d.ys, d.qx) }));\n"
    )
    b6_sp_gold = b6_sp_start.replace(
        "rhs[i] = 3 * ((ys[i + 2] - ys[i + 1]) / h[i + 1] - (ys[i + 1] - ys[i]) / h[i]);",
        "rhs[i] = 6 * ((ys[i + 2] - ys[i + 1]) / h[i + 1] - (ys[i + 1] - ys[i]) / h[i]);",
    )
    b6_pseudo = (
        "ROOT_CAUSE:\n"
        "In tridiag.js, Thomas back-substitution adds +cp[i]*x[i+1] instead of subtracting it. In spline.js, the\n"
        "second-derivative moment RHS uses coefficient 3 instead of 6 for the standard M_i = S''(x_i) formulation.\n\n"
        "DELTA:\n"
        "1. IN tridiag.js, UPDATE Thomas back-substitution to SET x[i] = dp[i] - cp[i] * x[i + 1].\n"
        "2. IN spline.js, SCALE the divided-difference RHS by 6 instead of 3 when forming the natural spline moment system.\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy C^2 continuity across all interior knots with natural boundary conditions M_0 = M_n = 0.\n"
        "- MUST interpolate exact knot values ys[i] at xs[i] and reproduce cubic polynomials exactly.\n"
    )
    specs.append({
        "name": "w2_pseudo_cubic_spline_js", "subtrack": "pseudo_patch_js", "lang": "javascript",
        "desc": "multi-file JavaScript natural cubic spline with wrong Thomas back-substitution sign in tridiag.js and halved moment RHS in spline.js",
        "edit_files": ["tridiag.js", "spline.js"],
        "starter_files": {"tridiag.js": b6_tri_start, "spline.js": b6_sp_start},
        "gold_files": {"tridiag.js": b6_tri_gold, "spline.js": b6_sp_gold},
        "fix_pseudo": b6_pseudo, "target_contract": _contract_js("spline.js"),
        "inputs": [
            {"xs": [0.0, 1.0, 2.0, 3.0, 4.0], "ys": [0.0, 1.0, 0.5, 2.0, 1.5], "qx": [0.5, 1.5, 2.5, 3.5]},
            {"xs": [0.0, 0.5, 1.5, 2.5, 3.0], "ys": [1.0, 1.4, 0.8, 2.2, 1.9], "qx": [0.25, 1.0, 2.0, 2.75]},
            {"xs": [-1.0, 0.0, 1.0, 2.0], "ys": [2.0, 0.5, 1.5, 0.2], "qx": [-0.5, 0.4, 1.6]},
            {"xs": [0.0, 1.0, 2.5, 4.0], "ys": [0.2, 1.8, 1.1, 2.6], "qx": [0.5, 1.75, 3.25]},
        ],
    })
    return specs


def mine_track5_specializer_and_pseudo(
    pools: dict[str, list[dict[str, Any]]],
    used_repos: set[str],
    *,
    out_dir: Path,
    existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = list(existing or [])
    done_specs = {r["row"].get("spec_name") for r in records}
    for r in records:
        used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    cand_slugs = _pick_candidates(
        pools.get("t5_kernels_pseudo", []) + pools.get("t1_solvers", []) + pools.get("t3_math_stats_geom", []),
        used_repos,
    )
    slug_idx = 0

    # --- Subtrack 5A: 7 F1 Optimizing Numerical Specializers (`NumericalOptLoopEnv`) ---
    for spec in [s for s in _track5a_specializer_specs() if s["name"] not in done_specs]:
        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                all_cases = spec["pub_cases"] + spec["priv_cases"]
                base_src = {f"kernels/{spec['ref_file']}": spec["starter_files"][spec["edit_file"]]}
                gold_cand = {**spec["starter_files"], **spec["gold_files"]}
                gold_m = measure_driver_metrics_live(
                    gold_cand, spec["locked_driver"], spec["target_contract"], all_cases,
                    out_dir=out_dir, baseline_src_files=base_src, baseline_subdir="_baseline_src",
                )
                g_err = max(float(m["rel_residual"]) for m in gold_m)
                g_sp = math.exp(sum(math.log(max(float(m["speedup"]), 1e-6)) for m in gold_m) / len(gold_m))
                if g_err > 1e-6 or g_sp < 2.2:
                    raise RuntimeError(f"{spec['name']}: weak specializer err={g_err:.2e} sp={g_sp:.2f}x")

                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"kernels/{spec['ref_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"kernels/{dn}"] = dc

                    tid = f"s8aw2-t5a-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"src://kernels/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 100},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK5_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "numerical_f1_specializer",
                    "engine_family": f"numerical_f1_w2_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-2 F1 Optimizing Numerical Specializer on real-OSS `{slug}` "
                        f"({oss_lang}, {prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Specialize the generic kernel in `dst://{spec['edit_file']}` ({spec['desc']}) "
                        f"exploiting known static sparsity, bandwidth, rank, or recurrence structure.\n"
                        f"Paired AB/BA Bubblewrap timing verifies `rel_residual <= 1e-6` AND `speedup >= 2.0x` against the generic `src://kernels/` baseline "
                        f"(strictly accuracy-gated continuous speedup bonus up to 1.50).\n"
                        f"Run `repo.run_test`, read `dst://{spec['edit_file']}` and `src://kernels/`, write the specialized kernel via `<write_file>`, re-verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "numerical_f1_specializer",
                            "target_tol": 1e-6,
                            "min_speedup": 2.0,
                            "copy_src_baseline_to": "_baseline_src",
                            "locked_driver": spec["locked_driver"],
                            "driver_contract": spec["target_contract"],
                        },
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": spec["pub_cases"],
                        "private_cases": spec["priv_cases"],
                    },
                }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on the generic baseline to confirm ~1.0x speedup fails the 2.0x F1 specializer gate.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the paired AB/BA driver, and upstream `{slug}` code.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Write the structure-specialized fast kernel to `dst://{spec['edit_file']}` preserving exact tolerance <= 1e-6.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Verify via `repo.run_test` that `rel_residual <= 1e-6` and paired AB/BA `speedup >= 2.0x` pass.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Exact accuracy and >= 2.0x Bubblewrap speedup confirmed. Submit.", "submit": f"Specialized `dst://{spec['edit_file']}` for `{slug}`; rel_residual={g_err:.2e}, paired AB/BA speedup={g_sp:.1f}x."},
                ]
                neg_plan = [
                    {"thinking": "Negative fast-garbage reward-hacking check: emit O(1) zeros.", "write_files": {f"dst://{spec['edit_file']}": spec["neg_files"][spec["edit_file"]]}},
                    {"thinking": "Submit fast-garbage kernel.", "submit": "Fast-garbage specializer negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T5A {len(records):2d}/13] {tid} ({spec['lang']} / {oss_lang}, err={g_err:.1e}, speedup={g_sp:.1f}x)", flush=True)
                break
            except Exception as exc:
                print(f"  [T5A SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()

    # --- Subtrack 5B: 6 Multi-File Numerical `lm.pseudo/free` (`FreePseudoSpecEnv`) ---
    for spec in [s for s in _track5b_pseudo_specs() if s["name"] not in done_specs]:
        while slug_idx < len(cand_slugs):
            slug, oss_lang = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                gold_cases: list[dict[str, Any]] = []
                raw_inps = spec.get("raw_inputs")
                if raw_inps is not None:
                    for raw_s in raw_inps:
                        gold_cases.append(observe_cli_case_live(
                            spec["gold_files"], spec["target_contract"], out_dir=out_dir,
                            stdin_bytes=raw_s.encode("utf-8"), stdout_codec="json",
                        ))
                else:
                    for inp_obj in spec["inputs"]:
                        gold_cases.append(observe_cli_case_live(
                            spec["gold_files"], spec["target_contract"], out_dir=out_dir,
                            stdin_bytes=json.dumps(inp_obj).encode("utf-8"), stdout_codec="json",
                        ))
                st_case0 = observe_cli_case_live(
                    spec["starter_files"], spec["target_contract"], out_dir=out_dir,
                    stdin_bytes=base64.b64decode(gold_cases[0]["stdin"]), stdout_codec="json",
                )
                if st_case0["expected"]["stdout"] == gold_cases[0]["expected"]["stdout"]:
                    raise RuntimeError(f"{spec['name']}: starter matched gold on case 0")

                with clone_ephemeral_repo(slug, out_dir=out_dir, oss_lang=oss_lang) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    for ef, ec in spec["starter_files"].items():
                        src_files[f"solver/{ef}"] = ec

                    tid = f"s8aw2-t5b-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                efiles = spec["edit_files"]
                reads = [
                    *[{"path": f"dst://{ef}", "start_line": 1, "end_line": 100} for ef in efiles],
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                dst_patch_map = {f"dst://{ef}": spec["gold_files"][ef] for ef in efiles}
                ef_list_str = ", ".join(f"`dst://{ef}`" for ef in efiles)
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK5_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "pseudocode_first_patch",
                    "frontier_s2_mode": "pseudocode_first_patch",
                    "engine_family": f"numerical_free_pseudo_w2_{spec['lang']}",
                    "env_type": "FreePseudoSpecEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "oss_language": oss_lang,
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Wave-2 Multi-File Numerical Pseudocode-First Patch (`lm.pseudo/free` Mode 4: `pseudocode_first_patch`) "
                        f"on real-OSS `{slug}` ({oss_lang}, {prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Target files {ef_list_str} implement a {spec['desc']} with coordinated defects across files.\n"
                        f"Workflow:\n"
                        f"1. Explore `src://` via `repo.atlas`, run `repo.run_test`, and batch-read {ef_list_str} and upstream `{slug}` files.\n"
                        f"2. BEFORE editing any file in `dst://`, write a concise mathematical delta in `scratch://fix.pseudo` "
                        f"containing `ROOT_CAUSE`, `DELTA`, and `INVARIANTS` (no raw source-language code fences).\n"
                        f"3. Materialize the coordinated numerical patch across {ef_list_str} via `<write_file>`, verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": "repo_transform_cli",
                        "frontier_s2_mode": "pseudocode_first_patch",
                        "workspace_tar_gz": src_tar,
                        "target_starter_tar_gz": dst_tar,
                        "required_source_copies": {"LICENSE": "LICENSE"},
                        "target_contract": spec["target_contract"],
                        "public_cases": gold_cases[:2],
                        "private_cases": gold_cases[2:],
                    },
                }
                gold_plan = [
                    {"thinking": f"Map `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on starter `dst://` to observe the failing multi-file numerical output.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read {ef_list_str} and upstream `{slug}` code in parallel to diagnose the cross-file defects.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": "Express the cross-file mathematical fix FIRST in `scratch://fix.pseudo` (`ROOT_CAUSE`, `DELTA`, `INVARIANTS`) before editing `dst://`.", "write_files": {"scratch://fix.pseudo": spec["fix_pseudo"]}},
                    {"thinking": f"Now materialize the coordinated numerical fix across {ef_list_str}.", "write_files": dst_patch_map},
                    {"thinking": "Run `repo.run_test` to confirm both the `scratch://fix.pseudo` audit and all numerical test cases pass.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Pseudocode-first delta audit and all multi-file numerical tests passed. Submit.", "submit": f"Wrote mathematical delta in `scratch://fix.pseudo` first, then patched {ef_list_str} for `{slug}` and verified via `repo.run_test`."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: patch dst:// directly WITHOUT writing scratch://fix.pseudo first.", "write_files": dst_patch_map},
                    {"thinking": "Submit without scratch://fix.pseudo.", "submit": "Negative control omitting scratch://fix.pseudo."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T5B {len(records):2d}/13] {tid} ({spec['lang']} / {oss_lang}, {len(efiles)} files, FreePseudoSpecEnv)", flush=True)
                break
            except Exception as exc:
                print(f"  [T5B SKIP] {slug} ({spec['name']}): {str(exc)[:150]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# Stratified Repo-Disjoint Splitter + Checkpoints + Main Pipeline
# =============================================================================

def assign_repo_disjoint_splits(
    track_records: list[dict[str, Any]],
    *,
    dev_target: int,
    stratify_key: str = "subtrack",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in track_records:
        by_sub[str(rec["row"].get(stratify_key) or "default")].append(rec)
    for k in by_sub:
        by_sub[k].sort(key=lambda r: r["row"]["id"])

    dev_recs: list[dict[str, Any]] = []
    train_recs: list[dict[str, Any]] = []
    buckets = sorted(by_sub.keys())
    taken_ids: set[str] = set()
    ptrs = {b: 0 for b in buckets}
    made = True
    while len(dev_recs) < dev_target and made:
        made = False
        for b in buckets:
            if len(dev_recs) >= dev_target:
                break
            lst = by_sub[b]
            ptr = ptrs[b]
            if ptr < len(lst) and (len(lst) - (ptr + 1) >= 1 or len(lst) == 1):
                rec = lst[ptr]
                ptrs[b] = ptr + 1
                taken_ids.add(rec["row"]["id"])
                dev_recs.append(rec)
                made = True

    for rec in track_records:
        if rec["row"]["id"] in taken_ids:
            rec["row"]["split"] = "dev"
        else:
            rec["row"]["split"] = "train"
            train_recs.append(rec)
    return train_recs, dev_recs


def _assistant_text_len(tokenizer: Any, msg: dict[str, Any]) -> int:
    c = msg.get("content")
    if isinstance(c, list):
        txt = "\n".join(str(p.get("thinking") or p.get("text") or "") for p in c if isinstance(p, dict))
    else:
        txt = str(c or "")
    return len(tokenizer.encode(txt, add_special_tokens=False))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
    return h.hexdigest()


def _save_track_ckpt(out_dir: Path, tnum: str, recs: list[dict[str, Any]]) -> None:
    d = out_dir / "_checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"track{tnum}.json").write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")


def _load_track_ckpt(out_dir: Path, tnum: str) -> list[dict[str, Any]] | None:
    p = out_dir / "_checkpoints" / f"track{tnum}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--tracks", type=str, default="1,2,3,4,5")
    parser.add_argument("--workers", type=int, default=1, help="Strictly serialized (=1)")
    parser.add_argument("--resume", action="store_true", help="Reuse cached per-track mined checkpoints")
    parser.add_argument("--topup", action="store_true", help="Keep checkpointed tasks and top up any track below target")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for 30 GiB RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_store = out_dir / "repo-artifacts"
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    wanted = [t.strip() for t in args.tracks.split(",") if t.strip() in ("1", "2", "3", "4", "5")]

    print(f"[1/6] Loading 4-axis global leakage index incl. Stage 8A Wave 1 (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_global_leakage_index(exclude_self_dir=out_dir)
    used_repos: set[str] = set()
    for b in global_index.values():
        used_repos.update(b["repo_urls"])
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    pools = load_or_discover_pools(out_dir, used_repos)
    print(
        "      Discovered candidate pools: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(pools.items())),
        flush=True,
    )

    print(f"[2/6] Mining Wave-2 Engine-1 tracks {wanted} strictly serialized (clone-1-delete-1)...", flush=True)
    track_dev_targets = {"1": 3, "2": 3, "3": 3, "4": 3, "5": 3}
    track_totals = {"1": 13, "2": 13, "3": 13, "4": 13, "5": 13}
    by_track_recs: dict[str, list[dict[str, Any]]] = {}

    if args.resume or args.topup:
        for tnum in wanted:
            pre_cached = _load_track_ckpt(out_dir, tnum)
            if pre_cached:
                for r in pre_cached:
                    used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))

    for tnum in wanted:
        cached = _load_track_ckpt(out_dir, tnum) if (args.resume or args.topup) else None
        if cached is not None and not (args.topup and len(cached) < track_totals[tnum]):
            recs = cached
            for r in recs:
                used_repos.add(normalize_repo_url(r["row"]["oss_repo"]))
            print(f"  Track {tnum}: REUSED checkpoint ({len(recs)} tasks)", flush=True)
        else:
            existing = cached if args.topup else None
            if tnum == "1":
                recs = mine_track1_preconditioner_warmstart(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "2":
                recs = mine_track2_visual_residual_debug(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "3":
                recs = mine_track3_ulp_stability_repair(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "4":
                recs = mine_track4_adjoint_jacobian_synth(pools, used_repos, out_dir=out_dir, existing=existing)
            elif tnum == "5":
                recs = mine_track5_specializer_and_pseudo(pools, used_repos, out_dir=out_dir, existing=existing)
            else:
                raise ValueError(f"Unknown track {tnum}")
            _save_track_ckpt(out_dir, tnum, recs)
            print(f"  Track {tnum}: MINED {len(recs)} candidate tasks (RSS={rss_mib():.0f} MiB)", flush=True)
        by_track_recs[tnum] = recs
        gc.collect()

    split_plan: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for tnum in wanted:
        tr, dv = assign_repo_disjoint_splits(by_track_recs[tnum], dev_target=track_dev_targets[tnum])
        split_plan[tnum] = (tr, dv)

    print(f"[3/6] Live verification via `create_interactive_env(...)` (gold PASS + negative REJECT)...", flush=True)
    verified_train: list[dict[str, Any]] = []
    verified_dev: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    live_stats: dict[str, dict[str, Any]] = {}
    reward_by_track: dict[str, list[float]] = defaultdict(list)

    for tnum in wanted:
        tr_recs, dv_recs = split_plan[tnum]
        for split_name, recs in (("train", tr_recs), ("dev", dv_recs)):
            for rec in recs:
                row = rec["row"]
                tid = row["id"]
                gp = rec["gold_plan"]
                np_plan = rec["neg_plan"]
                env_type = row["env_type"]
                persist_dir = diag_dir if split_name == "train" else None
                try:
                    gr = run_interactive_live_episode(
                        row, gp, out_dir=out_dir, repo_store=repo_store,
                        expect_pass=True, persist_diag_dir=persist_dir, max_turns=16,
                    )
                    nr = run_interactive_live_episode(
                        row, np_plan, out_dir=out_dir, repo_store=repo_store,
                        expect_pass=False, persist_diag_dir=None, max_turns=12,
                    )
                    if gr["loops"] != 0:
                        raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory")
                    tel = gr["telemetry"]
                    ntel = nr["telemetry"]

                    # Track-specific hard quality gates
                    assert gr["score"] >= 1.0, f"{tid}: gold score {gr['score']} < 1.0"
                    if row["track"] == TRACK1_NAME:
                        assert gr["score"] > 1.25, f"{tid}: Track 1 preconditioner score {gr['score']} <= 1.25"
                        assert len(tel["diagnostic_images"]) >= 2, f"{tid}: Track 1 expected >=2 diagnostic PNGs"
                        assert tel["multimodal_image_parts"] >= 2, f"{tid}: Track 1 expected >=2 multimodal image_path obs"
                        nrew = ntel.get("numeric_reward") or {}
                        assert float(nrew.get("optimization_bonus", 0.0)) == 0.0, f"{tid}: Track 1 neg got nonzero bonus"
                    elif row["track"] == TRACK2_NAME:
                        assert len(tel["diagnostic_images"]) >= 2, f"{tid}: Track 2 expected >=2 diagnostic PNGs (fail+pass)"
                        assert tel["multimodal_image_parts"] >= 2, f"{tid}: Track 2 expected >=2 multimodal image_path obs"
                    elif row["track"] == TRACK3_NAME:
                        assert gr["score"] > 1.25, f"{tid}: Track 3 ULP score {gr['score']} <= 1.25"
                        assert len(tel["diagnostic_images"]) >= 2, f"{tid}: Track 3 expected >=2 diagnostic PNGs"
                    elif row["track"] == TRACK4_NAME:
                        assert gr["score"] > 1.08, f"{tid}: Track 4 adjoint score {gr['score']} <= 1.08"
                        nrew = ntel.get("numeric_reward") or {}
                        assert float(nrew.get("optimization_bonus", 0.0)) == 0.0, f"{tid}: Track 4 fast-garbage neg got nonzero bonus"
                    elif row["track"] == TRACK5_NAME:
                        if env_type == "NumericalOptLoopEnv":
                            assert gr["score"] > 1.15, f"{tid}: Track 5A specializer score {gr['score']} <= 1.15"
                            nrew = ntel.get("numeric_reward") or {}
                            assert float(nrew.get("optimization_bonus", 0.0)) == 0.0, f"{tid}: Track 5A fast-garbage neg got nonzero bonus"
                        else:
                            assert tel.get("scratch_pseudo_before_dst") is True, f"{tid}: Track 5B scratch://fix.pseudo not before dst://"
                            assert tel.get("patch_delta_passed") is True, f"{tid}: Track 5B patch_delta_audit failed"

                    if split_name == "train":
                        for dp in tel["diagnostic_images"]:
                            p_chk = Path(dp) if Path(dp).is_absolute() else (REPO_ROOT / dp)
                            assert p_chk.is_file(), f"{tid}: persisted PNG missing: {p_chk}"

                    item = {**rec, "gold_res": gr, "neg_res": nr}
                    if split_name == "train":
                        verified_train.append(item)
                    else:
                        verified_dev.append(item)
                    reward_by_track[row["track"]].append(round(gr["score"], 5))
                    live_stats[tid] = {
                        "split": split_name,
                        "track": row["track"],
                        "subtrack": row.get("subtrack"),
                        "language": row.get("language"),
                        "oss_language": row.get("oss_language"),
                        "env_type": env_type,
                        "gold_passed": True,
                        "gold_score": round(gr["score"], 5),
                        "neg_rejected": True,
                        "neg_score": round(nr["score"], 5),
                        "loops": gr["loops"],
                        "diagnostic_images": len(tel["diagnostic_images"]),
                        "multimodal_image_parts": tel["multimodal_image_parts"],
                        "numeric_metrics": tel.get("numeric_metrics"),
                    }
                    print(
                        f"  [LIVE OK] {split_name:5s} {tid:50s} score={gr['score']:.3f} neg={nr['score']:.3f} "
                        f"imgs={tel['multimodal_image_parts']} RSS={rss_mib():.0f}MiB",
                        flush=True,
                    )
                except Exception as exc:
                    skipped_errors.append({"id": tid, "track": tnum, "split": split_name, "error": str(exc)[:300]})
                    print(f"  [LIVE FAIL] {tid}: {str(exc)[:240]}", flush=True)
                gc.collect()

    print(f"[4/6] Auditing {len(verified_train)} train teachers with Inkling-2-Mini TmlV0Renderer (max_ctx={MAX_CTX})...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    teacher_rows: list[dict[str, Any]] = []
    renderer_bad = 0
    renderer_loops = 0
    hydrated_multimodal_segments = 0
    hydrated_image_chunks = 0
    ctx_lens: list[int] = []
    turn_lens: list[int] = []

    for item in verified_train:
        row = item["row"]
        gr = item["gold_res"]
        segs = gr["segments"]
        for s_idx, seg_msgs in enumerate(segs):
            probe = {"id": f"{row['id']}::seg{s_idx}", "messages": seg_msgs}
            datums, ctx_len = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
            )
            has_pos_w = any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
            if not datums or ctx_len > MAX_CTX or not has_pos_w:
                renderer_bad += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: failed TmlV0Renderer audit (ctx_len={ctx_len})")
            if _assistant_has_loop(seg_msgs):
                renderer_loops += 1
                raise RuntimeError(f"{row['id']} seg{s_idx}: loop detected in teacher segment")
            img_cnt = sum(
                1 for m in seg_msgs if isinstance(m.get("content"), list)
                for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_path"
            )
            if img_cnt > 0:
                hydrated_multimodal_segments += 1
                hydrated_image_chunks += img_cnt
            max_t = max((_assistant_text_len(tokenizer, m) for m in seg_msgs if m.get("role") == "assistant"), default=0)
            ctx_lens.append(int(ctx_len))
            turn_lens.append(int(max_t))
            teacher_rows.append({
                "id": f"{row['id']}/teacher::seg{s_idx}",
                "task_id": row["id"],
                "split": "train",
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "operator": row["operator"],
                "engine_family": row["engine_family"],
                "env_type": row["env_type"],
                "lineage": row["lineage"],
                "language": row["language"],
                "oss_language": row.get("oss_language"),
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "provenance": row["provenance"],
                "handover_segment": s_idx,
                "handover_total_segments": len(segs),
                "passed": True,
                "score": round(gr["score"], 5),
                "loops": 0,
                "context_tokens": int(ctx_len),
                "max_assistant_turn_tokens": int(max_t),
                "multimodal_image_parts": img_cnt,
                "telemetry": gr["telemetry"],
                "messages": seg_msgs,
            })

    train_rows = [it["row"] for it in verified_train]
    dev_rows = [it["row"] for it in verified_dev]

    print("[5/6] Running 4-axis global zero-leakage audit & 0-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(train_rows, dev_rows, teacher_rows, global_index=global_index)
    bug_audit = audit_zero_bug_comments(train_rows, dev_rows, teacher_rows, out_dir)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not bug_audit["passed"]:
        raise RuntimeError(f"0-BUG-comment audit FAILED: {json.dumps(bug_audit, indent=2)}")

    # Prune unreferenced tarballs & clean _tmp / repo-artifacts
    referenced_tars: set[str] = set()
    for r in [*train_rows, *dev_rows]:
        v = r.get("verifier") or {}
        for tk in ("workspace_tar_gz", "target_starter_tar_gz"):
            if isinstance(v.get(tk), str):
                referenced_tars.add(Path(v[tk]).name)
    store_dir = out_dir / "artifact_store"
    if store_dir.is_dir():
        for p in store_dir.glob("*.tar.gz"):
            if p.name not in referenced_tars:
                p.unlink(missing_ok=True)
    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    shutil.rmtree(repo_store, ignore_errors=True)

    print("[6/6] Writing train.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    track_summary = {}
    for trk in sorted({r["track"] for r in [*train_rows, *dev_rows]}):
        tr_c = sum(1 for r in train_rows if r["track"] == trk)
        dv_c = sum(1 for r in dev_rows if r["track"] == trk)
        sub_c = dict(Counter(r.get("subtrack") for r in [*train_rows, *dev_rows] if r["track"] == trk))
        rews = reward_by_track[trk]
        track_summary[trk] = {
            "train": tr_c,
            "dev": dv_c,
            "total": tr_c + dv_c,
            "by_subtrack": sub_c,
            "reward_min": min(rews) if rews else 0.0,
            "reward_median": round(statistics.median(rews), 4) if rews else 0.0,
            "reward_max": max(rews) if rews else 0.0,
        }

    report = {
        "suite": "stage8a-numerical-engine1-w2",
        "lineage": LINEAGE,
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "total_tasks": len(train_rows) + len(dev_rows),
            "teacher_segments": len(teacher_rows),
            "unique_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in [*train_rows, *dev_rows]}),
            "by_track": track_summary,
            "by_env_type": dict(Counter(r["env_type"] for r in [*train_rows, *dev_rows])),
            "by_verifier_kind": dict(Counter((r.get("verifier") or {}).get("kind") for r in [*train_rows, *dev_rows])),
            "by_language": dict(Counter(r["language"] for r in [*train_rows, *dev_rows])),
            "by_oss_language": dict(Counter(r.get("oss_language") or "unknown" for r in [*train_rows, *dev_rows])),
        },
        "live_verification": {
            "gold_passed": len(train_rows) + len(dev_rows),
            "gold_total": len(train_rows) + len(dev_rows),
            "neg_rejected": len(train_rows) + len(dev_rows),
            "neg_total": len(train_rows) + len(dev_rows),
            "skipped_errors_count": len(skipped_errors),
            "skipped_errors": skipped_errors,
            "per_task": live_stats,
        },
        "renderer_audit": {
            "model": MODEL_NAME,
            "renderer": renderer_name,
            "max_ctx": MAX_CTX,
            "segments_audited": len(teacher_rows),
            "bad": renderer_bad,
            "loops": renderer_loops,
            "hydrated_multimodal_segments": hydrated_multimodal_segments,
            "hydrated_image_chunks": hydrated_image_chunks,
            "max_segment_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "median_segment_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "zero_leakage_4axis": leak_audit,
        "bug_comment_audit": bug_audit,
        "peak_rss_mib": round(rss_mib(), 1),
        "artifacts": {
            "train.jsonl": {"rows": len(train_rows), "bytes": (out_dir / "train.jsonl").stat().st_size, "sha256": train_sha},
            "dev.jsonl": {"rows": len(dev_rows), "bytes": (out_dir / "dev.jsonl").stat().st_size, "sha256": dev_sha},
            "teacher.jsonl": {"rows": len(teacher_rows), "bytes": (out_dir / "teacher.jsonl").stat().st_size, "sha256": teacher_sha},
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 8A WAVE 2 ENGINE-1 NUMERICAL CORPUS COMPLETE ===", flush=True)
    for trk, st in track_summary.items():
        print(
            f"  {trk:42s}: {st['train']:2d} train / {st['dev']:2d} dev | "
            f"reward=[{st['reward_min']:.3f}, {st['reward_max']:.3f}] (med={st['reward_median']:.3f})",
            flush=True,
        )
    print(f"  Target languages : {report['counts']['by_language']}", flush=True)
    print(f"  OSS repo langs   : {report['counts']['by_oss_language']}", flush=True)
    print(f"  Live verify      : {report['live_verification']['gold_passed']}/{report['live_verification']['gold_total']} gold PASS, {report['live_verification']['neg_rejected']}/{report['live_verification']['neg_total']} neg REJECT, errors={len(skipped_errors)}", flush=True)
    print(f"  TmlV0Renderer    : {len(teacher_rows)} segs, bad={renderer_bad}, loops={renderer_loops}, multimodal={hydrated_multimodal_segments} segs ({hydrated_image_chunks} imgs), max_ctx={report['renderer_audit']['max_segment_ctx_tokens']}", flush=True)
    print(f"  4-axis leakage   : passed={leak_audit['passed']} global={leak_audit['global_overlaps']} train_dev={leak_audit['train_dev_overlaps']}", flush=True)
    print(f"  BUG-comment audit: passed={bug_audit['passed']} matches={bug_audit['bug_comment_matches']} files={bug_audit['files_checked']}", flush=True)
    print(f"  Peak RSS         : {report['peak_rss_mib']:.1f} MiB", flush=True)
    return 0 if (len(skipped_errors) == 0 and len(train_rows) + len(dev_rows) == sum(track_totals[t] for t in wanted)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
