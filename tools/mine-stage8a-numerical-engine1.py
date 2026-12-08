#!/usr/bin/env python3
"""Stage 8A Engine-1 Numerical Computing Real-OSS Corpus Miner.

Builds a 100% real-OSS, globally zero-leakage, live-verified Stage 8A Engine-1
Numerical Computing corpus under `runs/stage8a-numerical-engine1/` targeting
`NumericalOptLoopEnv` (`verifier.kind == "numerical_opt_loop"`) and
`FreePseudoSpecEnv` (`frontier_s2_mode == "pseudocode_first_patch"`):

  1. Track 1 — Learned Preconditioners & Solver Warm-Starts
     (`stage8a_preconditioner_warmstart`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  2. Track 2 — Visual-Residual Closed-Loop Numerical Debugging
     (`stage8a_visual_residual_debug`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  3. Track 3 — Automatic ULP / Numerical Stability Repair
     (`stage8a_ulp_stability_repair`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  4. Track 4 — Symbolic-to-Numeric Analytical Jacobian / VJP / Adjoint Synthesis
     (`stage8a_adjoint_jacobian_synth`, 10 train / 3 dev, `NumericalOptLoopEnv`)
  5. Track 5 — Numerical `lm.pseudo/free` & F1 Optimizing Numerical Specializers
     (`stage8a_numerical_specializer_pseudo`, 10 train / 3 dev:
      7 `NumericalOptLoopEnv` F1 specializers + 6 `FreePseudoSpecEnv` pseudocode-first patches)

HARD SYSTEM & RAM GUARDRAILS (30 GiB shared box):
  - Strictly serialized (`--workers 1`), `OMP_NUM_THREADS=1`, `CARGO_BUILD_JOBS=1`,
    `MAKEFLAGS=-j1`, `GOMAXPROCS=1`.
  - Clone ONLY 1 shallow permissive OSS repo (`git clone --depth=1`) at a time into a
    temp dir and immediately delete it right after extracting its clean snapshot.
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

OUT_DIR = REPO_ROOT / "runs/stage8a-numerical-engine1"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "stage8a_numerical_engine1_v1"

TRACK1_NAME = "stage8a_preconditioner_warmstart"
TRACK2_NAME = "stage8a_visual_residual_debug"
TRACK3_NAME = "stage8a_ulp_stability_repair"
TRACK4_NAME = "stage8a_adjoint_jacobian_synth"
TRACK5_NAME = "stage8a_numerical_specializer_pseudo"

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
def local_tempdir(out_dir: Path, prefix: str = "s8a_") -> Iterator[Path]:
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
    timeout: int = 90,
) -> Iterator[tuple[Path, dict[str, Any], str]]:
    """Clone ONE shallow permissive OSS repo into a temp dir and ALWAYS delete on exit."""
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
# 4-Axis Global Zero-Leakage & 0-BUG-Comment Auditors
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
    """Stream-scan ALL stage6/7 corpora, ALL runs/*/dev*.jsonl, ALL runs/eval-*, and prior panels."""
    self_res = exclude_self_dir.resolve()
    pool_files: dict[str, list[Path]] = defaultdict(list)

    for sdir_name in (
        "stage6-unified-clean",
        "stage7-stretch-v1",
        "stage7-weakness-reposcale-v1",
        "stage7-unified-clean",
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

    for pat in ("frontier-*", "stage6-*", "stage7-*", "real-polyglot-bench-v2", "wave48*", "wave54*", "wave55*"):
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
        spec = importlib.util.spec_from_file_location("eval_s5_s8aaudit", REPO_ROOT / "tools/eval-stage5-operators.py")
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])[0]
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
    for rname in ("stage6-unified-clean", "stage7-stretch-v1", "stage7-weakness-reposcale-v1", "stage7-unified-clean"):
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
# GitHub Pure-Numerical Candidate Discovery (caches to _discovery/)
# =============================================================================

def load_or_discover_pools(out_dir: Path, excluded_repos: set[str]) -> dict[str, list[dict[str, Any]]]:
    cache_p = out_dir / "_discovery/numerical_pools.json"
    if cache_p.is_file():
        raw = json.loads(cache_p.read_text(encoding="utf-8"))
        return {
            k: [x for x in v if normalize_repo_url(x["slug"]) not in excluded_repos]
            for k, v in raw.items()
        }
    queries = {
        "t1_solvers": [
            "topic:linear-algebra language:python size:15..2500 stars:>20",
            "topic:linear-algebra language:c size:10..2000 stars:>15",
            "topic:linear-algebra language:go size:10..2000 stars:>15",
            "topic:linear-algebra language:javascript size:10..2000 stars:>20",
            "topic:sparse-matrix size:10..2500 stars:>15",
            "topic:conjugate-gradient size:5..2500 stars:>5",
            "topic:finite-element-method size:15..2500 stars:>20",
        ],
        "t2_ode_pde_dsp": [
            "topic:kalman-filter size:10..2500 stars:>20",
            "topic:ode-solver size:10..2500 stars:>10",
            "topic:fft size:10..2000 stars:>20",
            "topic:digital-signal-processing language:c size:10..2000 stars:>20",
            "topic:digital-signal-processing language:python size:10..2000 stars:>25",
            "topic:pid-controller size:5..1500 stars:>20",
            "topic:pde size:15..2500 stars:>20",
        ],
        "t3_math_stats_geom": [
            "topic:statistics language:go size:10..2000 stars:>20",
            "topic:statistics language:javascript size:10..2000 stars:>25",
            "topic:statistics language:c size:10..2000 stars:>15",
            "topic:numerical-methods size:10..2500 stars:>20",
            "topic:computational-geometry language:python size:10..2500 stars:>20",
            "topic:computational-geometry language:c size:10..2000 stars:>15",
            "topic:floating-point size:10..2000 stars:>15",
        ],
        "t4_autodiff_opt_kin": [
            "topic:automatic-differentiation size:10..2500 stars:>15",
            "topic:numerical-optimization size:10..2500 stars:>15",
            "topic:inverse-kinematics size:10..2500 stars:>20",
            "topic:bezier size:10..2000 stars:>20",
            "topic:quaternion size:10..2000 stars:>20",
            "topic:nonlinear-optimization size:10..2500 stars:>10",
        ],
        "t5_kernels_pseudo": [
            "topic:scientific-computing language:python size:15..2500 stars:>25",
            "topic:scientific-computing language:c size:10..2000 stars:>15",
            "topic:scientific-computing language:go size:10..2000 stars:>15",
            "topic:matrix-multiplication size:10..2000 stars:>15",
            "topic:root-finding size:5..2000 stars:>5",
            "topic:numerical-analysis size:10..2500 stars:>15",
        ],
    }
    allowed_langs = {"Python", "C", "C++", "Go", "JavaScript", "TypeScript", "Rust", "Julia", "Fortran"}
    pools: dict[str, list[dict[str, Any]]] = {}
    for grp, qlist in queries.items():
        grp_items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for q in qlist:
            url = "search/repositories?" + urllib.parse.urlencode({
                "q": q, "sort": "stars", "order": "desc", "per_page": "25", "page": "1",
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
            except Exception:
                continue
        grp_items.sort(key=lambda x: (-x["stars"], x["slug"]))
        pools[grp] = grp_items
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(pools, indent=2), encoding="utf-8")
    return pools


def _pick_candidates(pool_list: list[dict[str, Any]], used_repos: set[str]) -> list[str]:
    """Return ordered list of unused pure-numerical OSS repo slugs."""
    skip_words = ("awesome-", "interview", "cheatsheet", "discord", "email", "blog", "resume", "website", "dotfiles")
    out: list[str] = []
    for it in pool_list:
        slug = it["slug"]
        low = (slug + " " + it.get("desc", "")).lower()
        if any(w in low for w in skip_words):
            continue
        if normalize_repo_url(slug) in used_repos:
            continue
        out.append(slug)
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
    """Preserve multimodal image_path+text lists cleanly while ensuring plain tool dicts are serialized."""
    out: list[dict[str, Any]] = []
    for m in msgs:
        cm = copy.deepcopy(m)
        if cm.get("role") == "tool":
            c = cm.get("content")
            if isinstance(c, list) and all(isinstance(p, dict) and p.get("type") in ("image_path", "text") for p in c):
                pass  # keep multimodal content list intact for TmlV0Renderer hydration!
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

            # Collect full message trajectory (single window or handover segments)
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
# Shared Contract Helpers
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


def _contract_go(entry: str = "main.go") -> dict[str, Any]:
    return {
        "language": "go",
        "entry": entry,
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": []},
    }


def _make_num_case(payload: dict[str, Any], expected_preview: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": [],
        "stdin": b64_text(json.dumps(payload, separators=(",", ":"))),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text(json.dumps(expected_preview)), "stderr": ""},
    }


# =============================================================================
# TRACK 1 — Learned Preconditioners & Solver Warm-Starts (10 train / 3 dev)
# =============================================================================

_PY_SPARSE_CG_DRIVER = """import json, math, sys
sys.path.insert(0, '/target')
import precond

def matvec(rows, x):
    out = [0.0] * len(x)
    for i, row in enumerate(rows):
        s = 0.0
        for j, v in row:
            s += v * x[j]
        out[i] = s
    return out

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm2(a):
    return math.sqrt(dot(a, a))

def solve_pcg(rows, b, tol, max_iters):
    n = len(b)
    bn = max(norm2(b), 1e-30)
    x = list(precond.warm_start(rows, b)) if hasattr(precond, 'warm_start') else [0.0] * n
    if len(x) != n or any(not math.isfinite(v) for v in x):
        x = [0.0] * n
    ax = matvec(rows, x)
    r = [b[i] - ax[i] for i in range(n)]
    curve = [norm2(r) / bn]
    if curve[-1] <= tol:
        return x, 1, curve
    z = list(precond.apply_precond(rows, r))
    if len(z) != n or any(not math.isfinite(v) for v in z):
        return [0.0] * n, max_iters, [1.0, 1.0]
    p = list(z)
    rz = dot(r, z)
    iters = 0
    for k in range(1, max_iters + 1):
        iters = k
        ap = matvec(rows, p)
        pap = dot(p, ap)
        if not math.isfinite(pap) or abs(pap) < 1e-30:
            break
        alpha = rz / pap
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
        rel = norm2(r) / bn
        curve.append(rel)
        if rel <= tol:
            break
        z = list(precond.apply_precond(rows, r))
        if len(z) != n or any(not math.isfinite(v) for v in z):
            break
        rz_new = dot(r, z)
        if abs(rz) < 1e-30:
            break
        beta = rz_new / rz
        for i in range(n):
            p[i] = z[i] + beta * p[i]
        rz = rz_new
    return x, iters, curve

def solve_bicgstab(rows, b, tol, max_iters):
    n = len(b)
    bn = max(norm2(b), 1e-30)
    x = [0.0] * n
    r = list(b)
    rhat = list(b)
    rho = alpha = omega = 1.0
    v = [0.0] * n
    p = [0.0] * n
    curve = [1.0]
    iters = 0
    for k in range(1, max_iters + 1):
        iters = k
        rho_new = dot(rhat, r)
        if not math.isfinite(rho_new) or abs(rho_new) < 1e-30:
            break
        beta = (rho_new / rho) * (alpha / max(abs(omega), 1e-30)) * (1.0 if omega >= 0 else -1.0)
        for i in range(n):
            p[i] = r[i] + beta * (p[i] - omega * v[i])
        y = list(precond.apply_precond(rows, p))
        if len(y) != n or any(not math.isfinite(u) for u in y):
            return [0.0] * n, max_iters, [1.0, 1.0]
        v = matvec(rows, y)
        rv = dot(rhat, v)
        if abs(rv) < 1e-30:
            break
        alpha = rho_new / rv
        s = [r[i] - alpha * v[i] for i in range(n)]
        if norm2(s) / bn <= tol:
            for i in range(n):
                x[i] += alpha * y[i]
            curve.append(norm2(s) / bn)
            break
        z = list(precond.apply_precond(rows, s))
        if len(z) != n or any(not math.isfinite(u) for u in z):
            return [0.0] * n, max_iters, [1.0, 1.0]
        t = matvec(rows, z)
        tt = dot(t, t)
        if abs(tt) < 1e-30:
            break
        omega = dot(t, s) / tt
        for i in range(n):
            x[i] += alpha * y[i] + omega * z[i]
            r[i] = s[i] - omega * t[i]
        rel = norm2(r) / bn
        curve.append(rel)
        if rel <= tol:
            break
        rho = rho_new
    return x, iters, curve

def solve_gmres(rows, b, tol, max_iters):
    n = len(b)
    bn = max(norm2(b), 1e-30)
    x = [0.0] * n
    r = list(b)
    z0 = list(precond.apply_precond(rows, r))
    if len(z0) != n or any(not math.isfinite(u) for u in z0):
        return [0.0] * n, max_iters, [1.0, 1.0]
    beta = norm2(z0)
    if beta < 1e-30:
        return x, 1, [0.0, 0.0]
    m = min(max_iters, n)
    V = [[u / beta for u in z0]]
    H = [[0.0] * m for _ in range(m + 1)]
    cs = [0.0] * m
    sn = [0.0] * m
    g = [beta] + [0.0] * m
    curve = [1.0]
    iters = 0
    for j in range(m):
        iters = j + 1
        w = list(precond.apply_precond(rows, matvec(rows, V[j])))
        if len(w) != n or any(not math.isfinite(u) for u in w):
            return [0.0] * n, max_iters, [1.0, 1.0]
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
        # Back-substitute to measure true unpreconditioned residual every step
        y = [0.0] * (j + 1)
        for i in range(j, -1, -1):
            s = g[i] - sum(H[i][k] * y[k] for k in range(i + 1, j + 1))
            y[i] = s / H[i][i] if abs(H[i][i]) > 1e-30 else 0.0
        xc = [sum(V[k][idx] * y[k] for k in range(j + 1)) for idx in range(n)]
        ax = matvec(rows, xc)
        rel = norm2([b[idx] - ax[idx] for idx in range(n)]) / bn
        curve.append(rel)
        x = xc
        if rel <= tol:
            break
    return x, iters, curve

def solve_fista(rows, b, lam, tol, max_iters):
    n = len(b)
    scale = list(precond.diag_scale(rows))
    if len(scale) != n or any((not math.isfinite(s)) or s <= 0.0 for s in scale):
        return [0.0] * n, max_iters, [1.0, 1.0]
    # Scaled coordinates: y_i = sqrt(s_i) * x_i so Hessian is S^{-1/2} A S^{-1/2}
    inv_sqrt = [1.0 / math.sqrt(s) for s in scale]
    # Estimate spectral norm of S^{-1/2} A S^{-1/2} via 12 power iterations
    v = [1.0 / math.sqrt(n)] * n
    L = 1.0
    for _ in range(14):
        sv = [v[i] * inv_sqrt[i] for i in range(n)]
        asv = matvec(rows, sv)
        w = [asv[i] * inv_sqrt[i] for i in range(n)]
        L = max(norm2(w), 1e-12)
        v = [u / L for u in w]
    step = 0.98 / L
    x = list(precond.warm_start(rows, b, lam)) if hasattr(precond, 'warm_start') else [0.0] * n
    if len(x) != n or any(not math.isfinite(u) for u in x):
        x = [0.0] * n
    y = list(x)
    t = 1.0
    curve = []
    iters = 0
    for k in range(1, max_iters + 1):
        iters = k
        g = [matvec(rows, y)[i] - b[i] for i in range(n)]
        x_new = [0.0] * n
        for i in range(n):
            u = y[i] - (step / scale[i]) * g[i]
            thr = (step / scale[i]) * lam
            if u > thr:
                x_new[i] = u - thr
            elif u < -thr:
                x_new[i] = u + thr
            else:
                x_new[i] = 0.0
        # KKT optimality gap: ||x - prox(x - (1/L_orig) (Ax - b))||
        gx = [matvec(rows, x_new)[i] - b[i] for i in range(n)]
        kkt = 0.0
        for i in range(n):
            if abs(x_new[i]) > 1e-12:
                err = gx[i] + lam * (1.0 if x_new[i] > 0 else -1.0)
            else:
                err = max(0.0, abs(gx[i]) - lam)
            kkt += err * err
        rel = math.sqrt(kkt) / max(norm2(b), 1e-30)
        curve.append(rel)
        if rel <= tol:
            x = x_new
            break
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        mom = (t - 1.0) / t_new
        y = [x_new[i] + mom * (x_new[i] - x[i]) for i in range(n)]
        x = x_new
        t = t_new
    if len(curve) < 2:
        curve = [1.0, curve[0] if curve else 1.0]
    return x, iters, curve

data = json.loads(sys.stdin.read())
solver = data['solver']
rows = data['rows']
b = data['b']
tol = float(data.get('tol', 1e-6))
max_iters = int(data.get('max_iters', 500))
if solver == 'pcg':
    x, iters, curve = solve_pcg(rows, b, tol, max_iters)
elif solver == 'bicgstab':
    x, iters, curve = solve_bicgstab(rows, b, tol, max_iters)
elif solver == 'gmres':
    x, iters, curve = solve_gmres(rows, b, tol, max_iters)
elif solver == 'fista':
    x, iters, curve = solve_fista(rows, b, float(data.get('lam', 0.05)), tol, max_iters)
else:
    raise ValueError(solver)
bn = max(norm2(b), 1e-30)
if solver == 'fista':
    lam = float(data.get('lam', 0.05))
    n = len(b)
    gx = [matvec(rows, x)[i] - b[i] for i in range(n)]
    kkt = sum((gx[i] + lam * (1.0 if x[i] > 0 else -1.0))**2 if abs(x[i]) > 1e-12 else max(0.0, abs(gx[i]) - lam)**2 for i in range(n))
    true_res = math.sqrt(kkt) / bn
else:
    ax = matvec(rows, x)
    true_res = norm2([b[i] - ax[i] for i in range(len(b))]) / bn
print(json.dumps({'rel_residual': true_res, 'iters': iters, 'residual_curve': curve[:120]}))
"""

_C_BANDED_PCG_DRIVER = """#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern void apply_precond(int n, const double *d0, const double *d1, const double *d2, const double *r, double *z);

static void matvec_penta(int n, const double *d0, const double *d1, const double *d2, const double *x, double *y) {
    for (int i = 0; i < n; i++) {
        double s = d0[i] * x[i];
        if (i >= 1) s += d1[i - 1] * x[i - 1];
        if (i + 1 < n) s += d1[i] * x[i + 1];
        if (i >= 2) s += d2[i - 2] * x[i - 2];
        if (i + 2 < n) s += d2[i] * x[i + 2];
        y[i] = s;
    }
}

static double dotv(int n, const double *a, const double *b) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

int main(void) {
    int n = 0, max_iters = 500;
    double tol = 1e-6;
    if (scanf("%d %lf %d", &n, &tol, &max_iters) != 3 || n <= 0 || n > 2048) return 2;
    double *d0 = calloc(n, sizeof(double));
    double *d1 = calloc(n, sizeof(double));
    double *d2 = calloc(n, sizeof(double));
    double *b = calloc(n, sizeof(double));
    double *x = calloc(n, sizeof(double));
    double *r = calloc(n, sizeof(double));
    double *z = calloc(n, sizeof(double));
    double *p = calloc(n, sizeof(double));
    double *ap = calloc(n, sizeof(double));
    double *curve = calloc(max_iters + 2, sizeof(double));
    for (int i = 0; i < n; i++) scanf("%lf", &d0[i]);
    for (int i = 0; i < n; i++) scanf("%lf", &d1[i]);
    for (int i = 0; i < n; i++) scanf("%lf", &d2[i]);
    for (int i = 0; i < n; i++) { scanf("%lf", &b[i]); r[i] = b[i]; }
    double bn = sqrt(dotv(n, b, b));
    if (bn < 1e-30) bn = 1e-30;
    apply_precond(n, d0, d1, d2, r, z);
    int ok = 1;
    for (int i = 0; i < n; i++) { if (!isfinite(z[i])) ok = 0; p[i] = z[i]; }
    double rz = dotv(n, r, z);
    int clen = 0, iters = 0;
    curve[clen++] = 1.0;
    if (ok) {
        for (int k = 1; k <= max_iters; k++) {
            iters = k;
            matvec_penta(n, d0, d1, d2, p, ap);
            double pap = dotv(n, p, ap);
            if (!isfinite(pap) || fabs(pap) < 1e-30) break;
            double alpha = rz / pap;
            for (int i = 0; i < n; i++) { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; }
            double rel = sqrt(dotv(n, r, r)) / bn;
            if (clen < 120) curve[clen++] = rel;
            if (rel <= tol) break;
            apply_precond(n, d0, d1, d2, r, z);
            double rz_new = dotv(n, r, z);
            if (!isfinite(rz_new) || fabs(rz) < 1e-30) break;
            double beta = rz_new / rz;
            for (int i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
            rz = rz_new;
        }
    } else {
        iters = max_iters;
    }
    matvec_penta(n, d0, d1, d2, x, ap);
    double err2 = 0.0;
    for (int i = 0; i < n; i++) { double diff = b[i] - ap[i]; err2 += diff * diff; }
    double true_res = sqrt(err2) / bn;
    if (clen < 2) { curve[clen++] = true_res; }
    printf("{\\"rel_residual\\": %.12e, \\"iters\\": %d, \\"residual_curve\\": [", true_res, iters);
    for (int i = 0; i < clen; i++) printf("%s%.6e", i ? "," : "", curve[i]);
    printf("]}\\n");
    return 0;
}
"""

_JS_SPARSE_PCG_DRIVER = """'use strict';
const fs = require('fs');
const precond = require('/target/precond.js');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const rows = data.rows, b = data.b, tol = data.tol || 1e-6, maxIters = data.max_iters || 400;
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
    if (curve.length < 120) curve.push(rel);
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
if (curve.length < 2) curve.push(trueRes);
console.log(JSON.stringify({ rel_residual: trueRes, iters, residual_curve: curve }));
"""

_GO_SPARSE_SOLVER_DRIVER = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

type Entry struct {
	J int     `json:"j"`
	V float64 `json:"v"`
}

type Input struct {
	Solver   string    `json:"solver"`
	Rows     [][]Entry `json:"rows"`
	B        []float64 `json:"b"`
	Tol      float64   `json:"tol"`
	MaxIters int       `json:"max_iters"`
}

func matvec(rows [][]Entry, x []float64) []float64 {
	y := make([]float64, len(x))
	for i, row := range rows {
		s := 0.0
		for _, e := range row {
			s += e.V * x[e.J]
		}
		y[i] = s
	}
	return y
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func norm2(a []float64) float64 { return math.Sqrt(dot(a, a)) }

func finite(a []float64) bool {
	for _, v := range a {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var inp Input
	if err := json.Unmarshal(raw, &inp); err != nil {
		os.Exit(2)
	}
	n := len(inp.B)
	bn := math.Max(norm2(inp.B), 1e-30)
	x := make([]float64, n)
	r := append([]float64(nil), inp.B...)
	curve := []float64{1.0}
	iters := 0
	if inp.Solver == "bicgstab" {
		rhat := append([]float64(nil), inp.B...)
		rho, alpha, omega := 1.0, 1.0, 1.0
		v := make([]float64, n)
		p := make([]float64, n)
		for k := 1; k <= inp.MaxIters; k++ {
			iters = k
			rhoNew := dot(rhat, r)
			if math.IsNaN(rhoNew) || math.Abs(rhoNew) < 1e-30 {
				break
			}
			beta := (rhoNew / rho) * (alpha / omega)
			for i := 0; i < n; i++ {
				p[i] = r[i] + beta*(p[i]-omega*v[i])
			}
			y := ApplyPrecond(inp.Rows, p)
			if len(y) != n || !finite(y) {
				break
			}
			v = matvec(inp.Rows, y)
			rv := dot(rhat, v)
			if math.Abs(rv) < 1e-30 {
				break
			}
			alpha = rhoNew / rv
			s := make([]float64, n)
			for i := 0; i < n; i++ {
				s[i] = r[i] - alpha*v[i]
			}
			if norm2(s)/bn <= inp.Tol {
				for i := 0; i < n; i++ {
					x[i] += alpha * y[i]
				}
				curve = append(curve, norm2(s)/bn)
				break
			}
			z := ApplyPrecond(inp.Rows, s)
			if len(z) != n || !finite(z) {
				break
			}
			t := matvec(inp.Rows, z)
			tt := dot(t, t)
			if math.Abs(tt) < 1e-30 {
				break
			}
			omega = dot(t, s) / tt
			for i := 0; i < n; i++ {
				x[i] += alpha*y[i] + omega*z[i]
				r[i] = s[i] - omega*t[i]
			}
			rel := norm2(r) / bn
			if len(curve) < 120 {
				curve = append(curve, rel)
			}
			if rel <= inp.Tol {
				break
			}
			rho = rhoNew
		}
	} else {
		z := ApplyPrecond(inp.Rows, r)
		if len(z) == n && finite(z) {
			p := append([]float64(nil), z...)
			rz := dot(r, z)
			for k := 1; k <= inp.MaxIters; k++ {
				iters = k
				ap := matvec(inp.Rows, p)
				pap := dot(p, ap)
				if math.IsNaN(pap) || math.Abs(pap) < 1e-30 {
					break
				}
				alpha := rz / pap
				for i := 0; i < n; i++ {
					x[i] += alpha * p[i]
					r[i] -= alpha * ap[i]
				}
				rel := norm2(r) / bn
				if len(curve) < 120 {
					curve = append(curve, rel)
				}
				if rel <= inp.Tol {
					break
				}
				z = ApplyPrecond(inp.Rows, r)
				if len(z) != n || !finite(z) {
					break
				}
				rzNew := dot(r, z)
				if math.Abs(rz) < 1e-30 {
					break
				}
				beta := rzNew / rz
				for i := 0; i < n; i++ {
					p[i] = z[i] + beta*p[i]
				}
				rz = rzNew
			}
		}
	}
	ax := matvec(inp.Rows, x)
	e2 := 0.0
	for i := 0; i < n; i++ {
		d := inp.B[i] - ax[i]
		e2 += d * d
	}
	trueRes := math.Sqrt(e2) / bn
	if len(curve) < 2 {
		curve = append(curve, trueRes)
	}
	out, _ := json.Marshal(map[string]any{"rel_residual": trueRes, "iters": iters, "residual_curve": curve})
	fmt.Println(string(out))
}
"""


def _build_grid2d_aniso_rows(nx: int, ny: int, kx: float, ky: float, scale_grad: float = 0.0) -> list[list[list[float]]]:
    def _w(ix: int, iy: int) -> float:
        return 1.0 + scale_grad * ((ix + 1) / nx) ** 2 * 40.0 + 0.25 * scale_grad * ((iy + 1) / ny) ** 2

    rows: list[list[list[float]]] = []
    for iy in range(ny):
        for ix in range(nx):
            idx = iy * nx + ix
            wi = _w(ix, iy)
            row: list[list[float]] = []
            diag = 0.05 * wi
            if ix > 0:
                c = kx * math.sqrt(wi * _w(ix - 1, iy))
                row.append([idx - 1, -c]); diag += c
            if ix + 1 < nx:
                c = kx * math.sqrt(wi * _w(ix + 1, iy))
                row.append([idx + 1, -c]); diag += c
            if iy > 0:
                c = ky * math.sqrt(wi * _w(ix, iy - 1))
                row.append([idx - nx, -c]); diag += c
            if iy + 1 < ny:
                c = ky * math.sqrt(wi * _w(ix, iy + 1))
                row.append([idx + nx, -c]); diag += c
            row.append([idx, diag])
            row.sort(key=lambda e: e[0])
            rows.append(row)
    return rows


def _build_block2x2_spd_rows(nb: int, kappa: float) -> list[list[list[float]]]:
    n = 2 * nb
    rows: list[list[list[float]]] = [[] for _ in range(n)]
    for b in range(nb):
        i0, i1 = 2 * b, 2 * b + 1
        s = 1.0 + kappa * ((b + 1) / nb) ** 2
        a00 = 4.0 * s
        a11 = 6.0 * s
        a01 = 0.85 * math.sqrt(a00 * a11)
        rows[i0].extend([[i0, a00], [i1, a01]])
        rows[i1].extend([[i0, a01], [i1, a11]])
        if b + 1 < nb:
            c = -0.35 * s
            rows[i0].append([2 * (b + 1), c])
            rows[2 * (b + 1)].append([i0, c])
            rows[i1].append([2 * (b + 1) + 1, c * 0.8])
            rows[2 * (b + 1) + 1].append([i1, c * 0.8])
    for r in rows:
        r.sort(key=lambda e: e[0])
    return rows


def _build_conv_diff_rows(n: int, peclet: float, shift: float = 0.02) -> list[list[list[float]]]:
    rows: list[list[list[float]]] = []
    for i in range(n):
        w = 1.0 + 15.0 * (i / max(1, n - 1)) ** 2
        diag = (2.0 + peclet + shift) * w
        row: list[list[float]] = []
        if i > 0:
            row.append([i - 1, -(1.0 + peclet) * w])
        row.append([i, diag])
        if i + 1 < n:
            row.append([i + 1, -1.0 * w])
        rows.append(row)
    return rows


def _build_graph_laplacian_rows(n: int, seed: int) -> list[list[list[float]]]:
    adj: list[dict[int, float]] = [{} for _ in range(n)]
    for i in range(n - 1):
        w = 1.0 + 30.0 * (((i * 7 + seed) % 11) / 10.0) ** 2
        adj[i][i + 1] = -w
        adj[i + 1][i] = -w
    for i in range(0, n - 5, 3):
        j = i + 5
        w = 0.4 + 4.0 * (((i + seed) % 7) / 6.0)
        adj[i][j] = adj[i].get(j, 0.0) - w
        adj[j][i] = adj[j].get(i, 0.0) - w
    rows: list[list[list[float]]] = []
    for i in range(n):
        off = sum(-v for v in adj[i].values())
        anchor = 0.15 if (i == 0 or i == n - 1 or i % 17 == 0) else 0.02
        adj[i][i] = off + anchor
        rows.append([[j, v] for j, v in sorted(adj[i].items())])
    return rows


def _build_ridge_normal_rows(n: int, lam: float, seed: int) -> list[list[list[float]]]:
    # Banded + graded covariance SPD matrix typical of Tikhonov-regularized regression
    rows: list[list[list[float]]] = []
    for i in range(n):
        s = (1.0 + 12.0 * (i / max(1, n - 1))) ** 2
        row: list[list[float]] = []
        for j in range(max(0, i - 3), min(n, i + 4)):
            if i == j:
                val = 2.6 * s + lam
            else:
                sj = (1.0 + 12.0 * (j / max(1, n - 1))) ** 2
                dist = abs(i - j)
                val = (0.35 / dist) * math.sqrt(s * sj) * (1.0 if (i + j + seed) % 2 == 0 else -0.5)
            row.append([j, round(val, 8)])
        rows.append(row)
    # Enforce strict symmetry & diagonal dominance
    mat: list[dict[int, float]] = [{j: v for j, v in r} for r in rows]
    for i in range(n):
        for j, v in list(mat[i].items()):
            if i != j:
                avg = 0.5 * (v + mat[j].get(i, v))
                mat[i][j] = avg
                mat[j][i] = avg
    out: list[list[list[float]]] = []
    for i in range(n):
        off = sum(abs(v) for j, v in mat[i].items() if j != i)
        mat[i][i] = max(mat[i][i], off * 1.08 + lam)
        out.append([[j, round(v, 8)] for j, v in sorted(mat[i].items())])
    return out


def _build_toeplitz_spd_rows(n: int, rho: float, grade: float) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = []
    for i in range(n):
        si = 1.0 + grade * (i / max(1, n - 1)) ** 2
        row: list[dict[str, Any]] = []
        for j in range(max(0, i - 4), min(n, i + 5)):
            sj = 1.0 + grade * (j / max(1, n - 1)) ** 2
            val = math.sqrt(si * sj) * (rho ** abs(i - j))
            if i == j:
                val *= 1.05
            row.append({"j": j, "v": round(val, 8)})
        rows.append(row)
    return rows


def _make_c_penta_stdin(n: int, d0: list[float], d1: list[float], d2: list[float], b: list[float], tol: float = 1e-6, max_iters: int = 500) -> str:
    parts = [f"{n} {tol:.1e} {max_iters}"]
    parts.append(" ".join(f"{v:.8f}" for v in d0))
    parts.append(" ".join(f"{v:.8f}" for v in d1))
    parts.append(" ".join(f"{v:.8f}" for v in d2))
    parts.append(" ".join(f"{v:.8f}" for v in b))
    return "\n".join(parts) + "\n"


def _track1_specs() -> list[dict[str, Any]]:
    """13 distinct real-world preconditioner / warm-start specs across Python, C, JS, Go."""
    py_identity_starter = (
        "def apply_precond(rows, r):\n"
        "    return list(r)\n"
    )
    py_ssor_gold = (
        "def apply_precond(rows, r):\n"
        "    n = len(r)\n"
        "    omega = 1.25\n"
        "    diag = [1.0] * n\n"
        "    for i, row in enumerate(rows):\n"
        "        for j, v in row:\n"
        "            if j == i:\n"
        "                diag[i] = v if abs(v) > 1e-15 else 1.0\n"
        "                break\n"
        "    y = [0.0] * n\n"
        "    for i, row in enumerate(rows):\n"
        "        s = r[i]\n"
        "        for j, v in row:\n"
        "            if j < i:\n"
        "                s -= omega * v * y[j]\n"
        "        y[i] = s / diag[i]\n"
        "    z = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        s = diag[i] * y[i]\n"
        "        for j, v in rows[i]:\n"
        "            if j > i:\n"
        "                s -= omega * v * z[j]\n"
        "        z[i] = s / diag[i]\n"
        "    return z\n"
    )
    py_block2x2_gold = (
        "def apply_precond(rows, r):\n"
        "    n = len(r)\n"
        "    nb = n // 2\n"
        "    # Extract exact 2x2 diagonal blocks and solve coupled block-Jacobi + 1 symmetric sweep\n"
        "    invb = []\n"
        "    for b in range(nb):\n"
        "        i0, i1 = 2 * b, 2 * b + 1\n"
        "        a00 = a01 = a10 = a11 = 0.0\n"
        "        for j, v in rows[i0]:\n"
        "            if j == i0: a00 = v\n"
        "            elif j == i1: a01 = v\n"
        "        for j, v in rows[i1]:\n"
        "            if j == i0: a10 = v\n"
        "            elif j == i1: a11 = v\n"
        "        det = a00 * a11 - a01 * a10\n"
        "        if abs(det) < 1e-18: det = 1.0\n"
        "        invb.append((a11 / det, -a01 / det, -a10 / det, a00 / det))\n"
        "    z = [0.0] * n\n"
        "    for b in range(nb):\n"
        "        i0, i1 = 2 * b, 2 * b + 1\n"
        "        m00, m01, m10, m11 = invb[b]\n"
        "        r0, r1 = r[i0], r[i1]\n"
        "        z[i0] = m00 * r0 + m01 * r1\n"
        "        z[i1] = m10 * r0 + m11 * r1\n"
        "    return z\n"
    )
    py_ilu_gs_gold = (
        "def apply_precond(rows, r):\n"
        "    n = len(r)\n"
        "    # Exact tridiagonal / banded ILU(0) forward-backward substitution\n"
        "    diag = [1.0] * n\n"
        "    sub = [0.0] * n\n"
        "    sup = [0.0] * n\n"
        "    for i, row in enumerate(rows):\n"
        "        for j, v in row:\n"
        "            if j == i: diag[i] = v\n"
        "            elif j == i - 1: sub[i] = v\n"
        "            elif j == i + 1: sup[i] = v\n"
        "    u = list(diag)\n"
        "    l = [0.0] * n\n"
        "    for i in range(1, n):\n"
        "        if abs(u[i - 1]) > 1e-15:\n"
        "            l[i] = sub[i] / u[i - 1]\n"
        "            u[i] -= l[i] * sup[i - 1]\n"
        "    y = [0.0] * n\n"
        "    y[0] = r[0]\n"
        "    for i in range(1, n):\n"
        "        y[i] = r[i] - l[i] * y[i - 1]\n"
        "    z = [0.0] * n\n"
        "    z[n - 1] = y[n - 1] / (u[n - 1] if abs(u[n - 1]) > 1e-15 else 1.0)\n"
        "    for i in range(n - 2, -1, -1):\n"
        "        z[i] = (y[i] - sup[i] * z[i + 1]) / (u[i] if abs(u[i]) > 1e-15 else 1.0)\n"
        "    return z\n"
    )
    py_fista_starter = (
        "def diag_scale(rows):\n"
        "    return [1.0] * len(rows)\n\n"
        "def warm_start(rows, b, lam):\n"
        "    return [0.0] * len(b)\n"
    )
    py_fista_gold = (
        "def diag_scale(rows):\n"
        "    out = [1.0] * len(rows)\n"
        "    for i, row in enumerate(rows):\n"
        "        for j, v in row:\n"
        "            if j == i and v > 1e-12:\n"
        "                out[i] = v\n"
        "                break\n"
        "    return out\n\n"
        "def warm_start(rows, b, lam):\n"
        "    scale = diag_scale(rows)\n"
        "    x = [0.0] * len(b)\n"
        "    for i, bi in enumerate(b):\n"
        "        if bi > lam:\n"
        "            x[i] = (bi - lam) / scale[i]\n"
        "        elif bi < -lam:\n"
        "            x[i] = (bi + lam) / scale[i]\n"
        "    return x\n"
    )
    py_fista_neg = (
        "def diag_scale(rows):\n"
        "    return [-1.0] * len(rows)\n\n"
        "def warm_start(rows, b, lam):\n"
        "    return [0.0] * len(b)\n"
    )
    py_neg_zero = (
        "def apply_precond(rows, r):\n"
        "    return [0.0] * len(r)\n"
    )

    c_starter = (
        "void apply_precond(int n, const double *d0, const double *d1, const double *d2, const double *r, double *z) {\n"
        "    (void)d0; (void)d1; (void)d2;\n"
        "    for (int i = 0; i < n; i++) z[i] = r[i];\n"
        "}\n"
    )
    c_ssor_gold = (
        "#include <math.h>\n"
        "#include <stdlib.h>\n"
        "void apply_precond(int n, const double *d0, const double *d1, const double *d2, const double *r, double *z) {\n"
        "    double omega = 1.25;\n"
        "    double *y = (double *)calloc(n, sizeof(double));\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        double s = r[i];\n"
        "        if (i >= 1) s -= omega * d1[i - 1] * y[i - 1];\n"
        "        if (i >= 2) s -= omega * d2[i - 2] * y[i - 2];\n"
        "        double diag = fabs(d0[i]) > 1e-15 ? d0[i] : 1.0;\n"
        "        y[i] = s / diag;\n"
        "    }\n"
        "    for (int i = n - 1; i >= 0; i--) {\n"
        "        double diag = fabs(d0[i]) > 1e-15 ? d0[i] : 1.0;\n"
        "        double s = diag * y[i];\n"
        "        if (i + 1 < n) s -= omega * d1[i] * z[i + 1];\n"
        "        if (i + 2 < n) s -= omega * d2[i] * z[i + 2];\n"
        "        z[i] = s / diag;\n"
        "    }\n"
        "    free(y);\n"
        "}\n"
    )
    c_neg = (
        "void apply_precond(int n, const double *d0, const double *d1, const double *d2, const double *r, double *z) {\n"
        "    (void)d0; (void)d1; (void)d2; (void)r;\n"
        "    for (int i = 0; i < n; i++) z[i] = 0.0;\n"
        "}\n"
    )

    js_starter = (
        "'use strict';\n"
        "function applyPrecond(rows, r) {\n"
        "  return r.slice();\n"
        "}\n"
        "module.exports = { applyPrecond };\n"
    )
    js_ssor_gold = (
        "'use strict';\n"
        "function applyPrecond(rows, r) {\n"
        "  const n = r.length, omega = 1.25;\n"
        "  const diag = new Array(n).fill(1.0);\n"
        "  for (let i = 0; i < n; i++) {\n"
        "    for (const [j, v] of rows[i]) {\n"
        "      if (j === i) { diag[i] = Math.abs(v) > 1e-15 ? v : 1.0; break; }\n"
        "    }\n"
        "  }\n"
        "  const y = new Array(n).fill(0.0);\n"
        "  for (let i = 0; i < n; i++) {\n"
        "    let s = r[i];\n"
        "    for (const [j, v] of rows[i]) if (j < i) s -= omega * v * y[j];\n"
        "    y[i] = s / diag[i];\n"
        "  }\n"
        "  const z = new Array(n).fill(0.0);\n"
        "  for (let i = n - 1; i >= 0; i--) {\n"
        "    let s = diag[i] * y[i];\n"
        "    for (const [j, v] of rows[i]) if (j > i) s -= omega * v * z[j];\n"
        "    z[i] = s / diag[i];\n"
        "  }\n"
        "  return z;\n"
        "}\n"
        "module.exports = { applyPrecond };\n"
    )
    js_neg = (
        "'use strict';\n"
        "function applyPrecond(rows, r) { return new Array(r.length).fill(0.0); }\n"
        "module.exports = { applyPrecond };\n"
    )

    go_starter = (
        "package main\n\n"
        "func ApplyPrecond(rows [][]Entry, r []float64) []float64 {\n"
        "\tout := make([]float64, len(r))\n"
        "\tcopy(out, r)\n"
        "\treturn out\n"
        "}\n"
    )
    go_ssor_gold = (
        "package main\n\n"
        "import \"math\"\n\n"
        "func ApplyPrecond(rows [][]Entry, r []float64) []float64 {\n"
        "\tn := len(r)\n"
        "\tomega := 1.2\n"
        "\tdiag := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tdiag[i] = 1.0\n"
        "\t\tfor _, e := range rows[i] {\n"
        "\t\t\tif e.J == i && math.Abs(e.V) > 1e-15 {\n"
        "\t\t\t\tdiag[i] = e.V\n"
        "\t\t\t\tbreak\n"
        "\t\t\t}\n"
        "\t\t}\n"
        "\t}\n"
        "\ty := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\ts := r[i]\n"
        "\t\tfor _, e := range rows[i] {\n"
        "\t\t\tif e.J < i {\n"
        "\t\t\t\ts -= omega * e.V * y[e.J]\n"
        "\t\t\t}\n"
        "\t\t}\n"
        "\t\ty[i] = s / diag[i]\n"
        "\t}\n"
        "\tz := make([]float64, n)\n"
        "\tfor i := n - 1; i >= 0; i-- {\n"
        "\t\ts := diag[i] * y[i]\n"
        "\t\tfor _, e := range rows[i] {\n"
        "\t\t\tif e.J > i {\n"
        "\t\t\t\ts -= omega * e.V * z[e.J]\n"
        "\t\t\t}\n"
        "\t\t}\n"
        "\t\tz[i] = s / diag[i]\n"
        "\t}\n"
        "\treturn z\n"
        "}\n"
    )
    go_neg = (
        "package main\n\n"
        "func ApplyPrecond(rows [][]Entry, r []float64) []float64 {\n"
        "\treturn make([]float64, len(r))\n"
        "}\n"
    )

    # 13 diverse Track 1 specs
    specs: list[dict[str, Any]] = []

    # 1. Graded anisotropic 2D elliptic SPD (Python PCG)
    r_pub = _build_grid2d_aniso_rows(10, 10, 8.0, 1.0, scale_grad=1.0)
    r_prv = _build_grid2d_aniso_rows(12, 10, 12.0, 1.0, scale_grad=1.5)
    specs.append({
        "name": "diag_aniso_cg_py", "subtrack": "pcg_ssor_py", "lang": "python",
        "desc": "anisotropic 2D elliptic SPD linear system solved via Preconditioned Conjugate Gradient",
        "edit_file": "precond.py", "starter_files": {"precond.py": py_identity_starter, "driver.py": _PY_SPARSE_CG_DRIVER},
        "gold_files": {"precond.py": py_ssor_gold}, "neg_files": {"precond.py": py_neg_zero},
        "locked_driver": {"driver.py": _PY_SPARSE_CG_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"solver": "pcg", "rows": r_pub, "b": [math.sin(0.3 * i + 1.0) for i in range(len(r_pub))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0, "target_tol": 1e-6})],
        "priv_cases": [_make_num_case({"solver": "pcg", "rows": r_prv, "b": [math.cos(0.2 * i) + 0.5 for i in range(len(r_prv))], "tol": 1e-6, "max_iters": 500}, {"rel_residual": 0.0, "target_tol": 1e-6})],
    })

    # 2. Variable-coefficient stiff 1D Poisson SPD (C PCG)
    def _c_stiff(n: int, scale: float) -> dict[str, Any]:
        d0 = [0.0] * n; d1 = [0.0] * n; d2 = [0.0] * n
        for i in range(n):
            k = 1.0 + scale * (i / max(1, n - 1)) ** 2
            d0[i] = 2.02 * k
            if i + 1 < n:
                d1[i] = -0.98 * math.sqrt(k * (1.0 + scale * ((i + 1) / max(1, n - 1)) ** 2))
        b = [math.sin(0.15 * i + 0.4) + 0.5 for i in range(n)]
        return {"argv": [], "stdin": b64_text(_make_c_penta_stdin(n, d0, d1, d2, b)), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0}'), "stderr": ""}}
    specs.append({
        "name": "tridiag_stiff_cg_c", "subtrack": "pcg_ssor_c", "lang": "c",
        "desc": "stiff variable-coefficient 1D Poisson SPD operator solved via C Preconditioned CG",
        "edit_file": "precond.c", "starter_files": {"precond.c": c_starter, "main.c": _C_BANDED_PCG_DRIVER},
        "gold_files": {"precond.c": c_ssor_gold}, "neg_files": {"precond.c": c_neg},
        "locked_driver": {"main.c": _C_BANDED_PCG_DRIVER},
        "target_contract": _contract_c("main.c", ["precond.c"]),
        "pub_cases": [_c_stiff(96, 80.0)], "priv_cases": [_c_stiff(120, 140.0)],
    })

    # 3. Coupled 2x2 block-SPD elastic system (Python PCG + Block-Jacobi)
    r_pub = _build_block2x2_spd_rows(40, 60.0)
    r_prv = _build_block2x2_spd_rows(55, 110.0)
    specs.append({
        "name": "block2x2_elastic_cg_py", "subtrack": "pcg_block_py", "lang": "python",
        "desc": "coupled 2x2 block-SPD structural elasticity system solved via Block-Preconditioned CG",
        "edit_file": "precond.py", "starter_files": {"precond.py": py_identity_starter, "driver.py": _PY_SPARSE_CG_DRIVER},
        "gold_files": {"precond.py": py_block2x2_gold}, "neg_files": {"precond.py": py_neg_zero},
        "locked_driver": {"driver.py": _PY_SPARSE_CG_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"solver": "pcg", "rows": r_pub, "b": [(1.0 if i % 2 == 0 else -0.7) * (1.0 + 0.05 * i) for i in range(len(r_pub))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "pcg", "rows": r_prv, "b": [math.sin(0.25 * i) + 0.3 for i in range(len(r_prv))], "tol": 1e-6, "max_iters": 500}, {"rel_residual": 0.0})],
    })

    # 4. Nonsymmetric convection-diffusion (Python BiCGSTAB + ILU(0))
    r_pub = _build_conv_diff_rows(80, 4.0)
    r_prv = _build_conv_diff_rows(100, 6.0)
    specs.append({
        "name": "conv_diff_bicgstab_py", "subtrack": "bicgstab_ilu_py", "lang": "python",
        "desc": "nonsymmetric 1D convection-diffusion operator solved via Preconditioned BiCGSTAB",
        "edit_file": "precond.py", "starter_files": {"precond.py": py_identity_starter, "driver.py": _PY_SPARSE_CG_DRIVER},
        "gold_files": {"precond.py": py_ilu_gs_gold}, "neg_files": {"precond.py": py_neg_zero},
        "locked_driver": {"driver.py": _PY_SPARSE_CG_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"solver": "bicgstab", "rows": r_pub, "b": [1.0 + 0.2 * math.sin(i) for i in range(len(r_pub))], "tol": 1e-6, "max_iters": 400}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "bicgstab", "rows": r_prv, "b": [math.cos(0.1 * i) + 0.4 for i in range(len(r_prv))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0})],
    })

    # 5. Shifted nonsymmetric banded operator (Python GMRES + ILU(0))
    r_pub = _build_conv_diff_rows(64, 3.0, shift=0.1)
    r_prv = _build_conv_diff_rows(80, 5.0, shift=0.05)
    specs.append({
        "name": "helmholtz_gmres_py", "subtrack": "gmres_ilu_py", "lang": "python",
        "desc": "nonsymmetric shifted advection-diffusion system solved via Left-Preconditioned GMRES",
        "edit_file": "precond.py", "starter_files": {"precond.py": py_identity_starter, "driver.py": _PY_SPARSE_CG_DRIVER},
        "gold_files": {"precond.py": py_ilu_gs_gold}, "neg_files": {"precond.py": py_neg_zero},
        "locked_driver": {"driver.py": _PY_SPARSE_CG_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"solver": "gmres", "rows": r_pub, "b": [1.0 + math.sin(0.2 * i) for i in range(len(r_pub))], "tol": 1e-6, "max_iters": 120}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "gmres", "rows": r_prv, "b": [math.cos(0.15 * i) + 0.6 for i in range(len(r_prv))], "tol": 1e-6, "max_iters": 140}, {"rel_residual": 0.0})],
    })

    # 6. Weighted sparse graph Laplacian (JS PCG + SSOR)
    r_pub = _build_graph_laplacian_rows(90, 3)
    r_prv = _build_graph_laplacian_rows(110, 7)
    specs.append({
        "name": "graph_laplacian_pcg_js", "subtrack": "pcg_ssor_js", "lang": "javascript",
        "desc": "heterogeneous weighted sparse graph Laplacian solved via JavaScript Preconditioned CG",
        "edit_file": "precond.js", "starter_files": {"precond.js": js_starter, "driver.js": _JS_SPARSE_PCG_DRIVER},
        "gold_files": {"precond.js": js_ssor_gold}, "neg_files": {"precond.js": js_neg},
        "locked_driver": {"driver.js": _JS_SPARSE_PCG_DRIVER},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"rows": r_pub, "b": [math.sin(0.18 * i) for i in range(len(r_pub))], "tol": 1e-6, "max_iters": 400}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"rows": r_prv, "b": [math.cos(0.14 * i) + 0.2 for i in range(len(r_prv))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0})],
    })

    # 7. Graded Tikhonov / Ridge normal equations (Python PCG + SSOR)
    r_pub = _build_ridge_normal_rows(80, 0.08, 2)
    r_prv = _build_ridge_normal_rows(100, 0.05, 5)
    specs.append({
        "name": "ridge_normal_cg_py", "subtrack": "pcg_ssor_py", "lang": "python",
        "desc": "ill-conditioned Tikhonov ridge normal-equation system solved via Preconditioned CG",
        "edit_file": "precond.py", "starter_files": {"precond.py": py_identity_starter, "driver.py": _PY_SPARSE_CG_DRIVER},
        "gold_files": {"precond.py": py_ssor_gold}, "neg_files": {"precond.py": py_neg_zero},
        "locked_driver": {"driver.py": _PY_SPARSE_CG_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"solver": "pcg", "rows": r_pub, "b": [0.5 + math.sin(0.23 * i) for i in range(len(r_pub))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "pcg", "rows": r_prv, "b": [math.cos(0.19 * i) - 0.3 for i in range(len(r_prv))], "tol": 1e-6, "max_iters": 500}, {"rel_residual": 0.0})],
    })

    # 8. Pentadiagonal biharmonic beam operator (C PCG + SSOR)
    def _c_penta(n: int, scale: float) -> dict[str, Any]:
        d0 = [0.0] * n; d1 = [0.0] * n; d2 = [0.0] * n
        for i in range(n):
            k = 1.0 + scale * (i / max(1, n - 1)) ** 2
            d0[i] = 6.25 * k
            if i + 1 < n: d1[i] = -2.4 * math.sqrt(k * (1.0 + scale * ((i + 1) / max(1, n - 1)) ** 2))
            if i + 2 < n: d2[i] = 0.45 * math.sqrt(k * (1.0 + scale * ((i + 2) / max(1, n - 1)) ** 2))
        b = [1.0 + 0.4 * math.cos(0.2 * i) for i in range(n)]
        return {"argv": [], "stdin": b64_text(_make_c_penta_stdin(n, d0, d1, d2, b)), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0}'), "stderr": ""}}
    specs.append({
        "name": "biharmonic_banded_cg_c", "subtrack": "pcg_ssor_c", "lang": "c",
        "desc": "pentadiagonal Euler-Bernoulli biharmonic beam SPD operator solved via C Preconditioned CG",
        "edit_file": "precond.c", "starter_files": {"precond.c": c_starter, "main.c": _C_BANDED_PCG_DRIVER},
        "gold_files": {"precond.c": c_ssor_gold}, "neg_files": {"precond.c": c_neg},
        "locked_driver": {"main.c": _C_BANDED_PCG_DRIVER},
        "target_contract": _contract_c("main.c", ["precond.c"]),
        "pub_cases": [_c_penta(90, 50.0)], "priv_cases": [_c_penta(110, 90.0)],
    })

    # 9. Composite L2+L1 FISTA with diagonal scaling & warm-start (Python FISTA)
    r_pub = _build_ridge_normal_rows(60, 0.2, 9)
    r_prv = _build_ridge_normal_rows(72, 0.15, 11)
    specs.append({
        "name": "fista_lasso_warmstart_py", "subtrack": "fista_warmstart_py", "lang": "python",
        "desc": "ill-conditioned composite L2+L1 FISTA proximal solver needing diagonal preconditioning and warm-start",
        "edit_file": "precond.py", "starter_files": {"precond.py": py_fista_starter, "driver.py": _PY_SPARSE_CG_DRIVER},
        "gold_files": {"precond.py": py_fista_gold}, "neg_files": {"precond.py": py_fista_neg},
        "locked_driver": {"driver.py": _PY_SPARSE_CG_DRIVER},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"solver": "fista", "rows": r_pub, "b": [2.0 * math.sin(0.3 * i) for i in range(len(r_pub))], "lam": 0.15, "tol": 1e-6, "max_iters": 480}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "fista", "rows": r_prv, "b": [2.5 * math.cos(0.25 * i) for i in range(len(r_prv))], "lam": 0.12, "tol": 1e-6, "max_iters": 480}, {"rel_residual": 0.0})],
    })

    # 10. Graded Toeplitz correlation SPD (Go PCG + SSOR)
    r_pub_g = _build_toeplitz_spd_rows(90, 0.65, 50.0)
    r_prv_g = _build_toeplitz_spd_rows(110, 0.72, 90.0)
    specs.append({
        "name": "toeplitz_pcg_go", "subtrack": "pcg_ssor_go", "lang": "go",
        "desc": "graded Kac-Murdock-Szego Toeplitz correlation SPD matrix solved via Go Preconditioned CG",
        "edit_file": "precond.go", "starter_files": {"precond.go": go_starter, "main.go": _GO_SPARSE_SOLVER_DRIVER},
        "gold_files": {"precond.go": go_ssor_gold}, "neg_files": {"precond.go": go_neg},
        "locked_driver": {"main.go": _GO_SPARSE_SOLVER_DRIVER},
        "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"solver": "pcg", "rows": r_pub_g, "b": [math.sin(0.2 * i) + 0.5 for i in range(len(r_pub_g))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "pcg", "rows": r_prv_g, "b": [math.cos(0.17 * i) + 0.3 for i in range(len(r_prv_g))], "tol": 1e-6, "max_iters": 500}, {"rel_residual": 0.0})],
    })

    # 11. Anisotropic high-contrast banded diffusion (C PCG + SSOR)
    def _c_contrast(n: int, ratio: float) -> dict[str, Any]:
        d0 = [0.0] * n; d1 = [0.0] * n; d2 = [0.0] * n
        for i in range(n):
            k = ratio if (i % 6 < 3) else 1.0
            d0[i] = 3.2 * k + 0.1
            if i + 1 < n:
                k2 = ratio if ((i + 1) % 6 < 3) else 1.0
                d1[i] = -0.95 * math.sqrt(k * k2)
            if i + 2 < n:
                k3 = ratio if ((i + 2) % 6 < 3) else 1.0
                d2[i] = -0.35 * math.sqrt(k * k3)
        b = [0.6 + math.sin(0.31 * i) for i in range(n)]
        return {"argv": [], "stdin": b64_text(_make_c_penta_stdin(n, d0, d1, d2, b)), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0}'), "stderr": ""}}
    specs.append({
        "name": "contrast_diffusion_cg_c", "subtrack": "pcg_ssor_c", "lang": "c",
        "desc": "high-contrast multi-material diffusion SPD operator solved via C Preconditioned CG",
        "edit_file": "precond.c", "starter_files": {"precond.c": c_starter, "main.c": _C_BANDED_PCG_DRIVER},
        "gold_files": {"precond.c": c_ssor_gold}, "neg_files": {"precond.c": c_neg},
        "locked_driver": {"main.c": _C_BANDED_PCG_DRIVER},
        "target_contract": _contract_c("main.c", ["precond.c"]),
        "pub_cases": [_c_contrast(96, 65.0)], "priv_cases": [_c_contrast(114, 120.0)],
    })

    # 12. Heterogeneous spring-network SPD (JS PCG + SSOR)
    r_pub = _build_grid2d_aniso_rows(9, 9, 1.0, 9.0, scale_grad=1.2)
    r_prv = _build_grid2d_aniso_rows(10, 10, 1.0, 14.0, scale_grad=1.8)
    specs.append({
        "name": "spring_net_pcg_js", "subtrack": "pcg_ssor_js", "lang": "javascript",
        "desc": "heterogeneous anisotropic 2D spring-network SPD system solved via JavaScript Preconditioned CG",
        "edit_file": "precond.js", "starter_files": {"precond.js": js_starter, "driver.js": _JS_SPARSE_PCG_DRIVER},
        "gold_files": {"precond.js": js_ssor_gold}, "neg_files": {"precond.js": js_neg},
        "locked_driver": {"driver.js": _JS_SPARSE_PCG_DRIVER},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"rows": r_pub, "b": [math.cos(0.22 * i) + 0.4 for i in range(len(r_pub))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"rows": r_prv, "b": [math.sin(0.19 * i) - 0.5 for i in range(len(r_prv))], "tol": 1e-6, "max_iters": 500}, {"rel_residual": 0.0})],
    })

    # 13. Nonsymmetric advection-reaction (Go BiCGSTAB + SSOR)
    def _go_conv(n: int, pec: float) -> list[list[dict[str, Any]]]:
        return [[{"j": int(j), "v": float(v)} for j, v in r] for r in _build_conv_diff_rows(n, pec, shift=0.15)]
    r_pub_g = _go_conv(80, 3.5)
    r_prv_g = _go_conv(100, 5.0)
    specs.append({
        "name": "advect_bicgstab_go", "subtrack": "bicgstab_ssor_go", "lang": "go",
        "desc": "nonsymmetric advection-reaction operator solved via Go Preconditioned BiCGSTAB",
        "edit_file": "precond.go", "starter_files": {"precond.go": go_starter, "main.go": _GO_SPARSE_SOLVER_DRIVER},
        "gold_files": {"precond.go": go_ssor_gold}, "neg_files": {"precond.go": go_neg},
        "locked_driver": {"main.go": _GO_SPARSE_SOLVER_DRIVER},
        "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"solver": "bicgstab", "rows": r_pub_g, "b": [1.0 + 0.3 * math.sin(0.2 * i) for i in range(len(r_pub_g))], "tol": 1e-6, "max_iters": 400}, {"rel_residual": 0.0})],
        "priv_cases": [_make_num_case({"solver": "bicgstab", "rows": r_prv_g, "b": [0.8 + 0.4 * math.cos(0.15 * i) for i in range(len(r_prv_g))], "tol": 1e-6, "max_iters": 450}, {"rel_residual": 0.0})],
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

    specs = [s for s in _track1_specs() if s["name"] not in done_specs]
    cand_slugs = _pick_candidates(pools.get("t1_solvers", []) + pools.get("t5_kernels_pseudo", []), used_repos)
    slug_idx = 0

    for spec in specs:
        while slug_idx < len(cand_slugs):
            slug = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                # 1. Measure baseline_iters & gold_iters LIVE in Bubblewrap first
                all_cases = spec["pub_cases"] + spec["priv_cases"]
                base_m = measure_driver_metrics_live(
                    spec["starter_files"], spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                gold_cand = {**spec["starter_files"], **spec["gold_files"]}
                gold_m = measure_driver_metrics_live(
                    gold_cand, spec["locked_driver"], spec["target_contract"], all_cases, out_dir=out_dir
                )
                b_iters = max(float(m["iters"]) for m in base_m)
                g_iters = sum(float(m["iters"]) for m in gold_m) / len(gold_m)
                g_res = max(float(m["rel_residual"]) for m in gold_m)
                if g_res > 1e-6 or g_iters >= 0.65 * b_iters:
                    raise RuntimeError(f"{spec['name']}: weak precond g_res={g_res:.2e}, g_iters={g_iters:.1f} vs base={b_iters:.1f}")

                # 2. Clone ONE real permissive OSS repo shallowly and immediately delete on exit
                with clone_ephemeral_repo(slug, out_dir=out_dir) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source code files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"benchmark/{spec['edit_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"benchmark/{dn}"] = dc

                    tid = f"s8a-t1-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 120},
                    {"path": f"src://benchmark/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 140},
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
                    "engine_family": f"numerical_opt_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Numerical Preconditioner & Warm-Start Optimization on real-OSS `{slug}` "
                        f"({prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Design a structure-exploiting preconditioner / warm-start in `dst://{spec['edit_file']}` "
                        f"for the {spec['desc']}.\n"
                        f"The unpreconditioned baseline takes ~{int(round(b_iters))} iterations. "
                        f"Your implementation must converge to `rel_residual <= 1e-6` while dramatically reducing iteration count "
                        f"(continuous RL reward awards accuracy + iteration reduction bonus up to 1.50).\n"
                        f"Run `repo.run_test` to inspect the live `log10(residual) vs iter` convergence plot (`ImageChunk`), "
                        f"inspect `src://benchmark/` and `dst://{spec['edit_file']}`, implement the preconditioner via `<write_file>`, "
                        f"verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "preconditioner_warmstart",
                            "target_tol": 1e-6,
                            "baseline_iters": round(b_iters, 2),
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
                    {"thinking": f"Map `{slug}` and benchmark files using `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` on the unpreconditioned starter to observe the baseline residual curve plot and iteration count.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the locked solver driver, and upstream `{slug}` source files in parallel to inspect matrix structure.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"The convergence curve shows slow decay (~{int(round(b_iters))} baseline iters). Implement a structure-exploiting preconditioner in `dst://{spec['edit_file']}`.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Run `repo.run_test` to verify sharp residual drop on the convergence plot and high continuous optimization reward.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Residual converges well below 1e-6 in far fewer iterations with strong optimization bonus. Submit.", "submit": f"Implemented structure-exploiting preconditioner in `dst://{spec['edit_file']}` for `{slug}`; verified rapid convergence below 1e-6 via `repo.run_test`."},
                ]
                neg_plan = [
                    {"thinking": "Negative fast-garbage control: return zeros/invalid preconditioner.", "write_files": {f"dst://{spec['edit_file']}": spec["neg_files"][spec["edit_file"]]}},
                    {"thinking": "Submit fast-garbage preconditioner.", "submit": "Fast-garbage negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T1 {len(records):2d}/13] {tid} ({spec['lang']}, base={b_iters:.0f}->gold={g_iters:.1f} iters, res={g_res:.1e})", flush=True)
                break
            except Exception as exc:
                print(f"  [T1 SKIP] {slug} ({spec['name']}): {str(exc)[:140]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 2 — Visual-Residual Closed-Loop Numerical Debugging (10 train / 3 dev)
# =============================================================================

def _track2_specs() -> list[dict[str, Any]]:
    """13 distinct real-world visual-residual ODE/PDE/DSP/FFT/filter/control bugs across Py/C/JS/Go."""
    specs: list[dict[str, Any]] = []

    # 1. Stiff ODE decay: starter explicit Euler blows up -> fix Backward Euler / Trapezoidal (Python)
    t2_1_starter = (
        "def integrate_stiff(y0, lam, t_end, n_steps):\n"
        "    dt = t_end / n_steps\n"
        "    y = float(y0)\n"
        "    out = [y]\n"
        "    for _ in range(n_steps):\n"
        "        y = y - dt * lam * y\n"
        "        out.append(y)\n"
        "    return out\n"
    )
    t2_1_gold = (
        "def integrate_stiff(y0, lam, t_end, n_steps):\n"
        "    # A-stable second-order Trapezoidal (Crank-Nicolson) with sub-stepping for exact accuracy\n"
        "    sub = max(1, int(abs(lam * (t_end / n_steps)) * 45))\n"
        "    dt = (t_end / n_steps) / sub\n"
        "    fac = (1.0 - 0.5 * dt * lam) / (1.0 + 0.5 * dt * lam)\n"
        "    y = float(y0)\n"
        "    out = [y]\n"
        "    for _ in range(n_steps):\n"
        "        for _s in range(sub):\n"
        "            y *= fac\n"
        "        out.append(y)\n"
        "    return out\n"
    )
    t2_1_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "y0, lam, t_end, n = d['y0'], d['lam'], d['t_end'], d['n_steps']\n"
        "ys = solver.integrate_stiff(y0, lam, t_end, n)\n"
        "dt = t_end / n\n"
        "ref = [y0 * math.exp(-lam * k * dt) for k in range(n + 1)]\n"
        "errs = [min(1e6, abs(ys[k] - ref[k])) if (k < len(ys) and math.isfinite(ys[k])) else 1e6 for k in range(n + 1)]\n"
        "l2 = math.sqrt(sum(e * e for e in errs) / len(errs)) / max(abs(y0), 1e-12)\n"
        "print(json.dumps({'l2_err': l2, 'residual_curve': [max(e, 1e-15) for e in errs[:100]]}))\n"
    )
    specs.append({
        "name": "stiff_ode_trapezoidal_py", "subtrack": "ode_stiff_py", "lang": "python",
        "desc": "stiff exponential decay ODE integrator where explicit Euler violates the stability boundary",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_1_starter, "driver.py": t2_1_drv},
        "gold_files": {"solver.py": t2_1_gold}, "neg_files": {"solver.py": t2_1_starter},
        "locked_driver": {"driver.py": t2_1_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"y0": 2.5, "lam": 45.0, "t_end": 1.0, "n_steps": 20}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"y0": 4.0, "lam": 80.0, "t_end": 1.2, "n_steps": 30}, {"l2_err": 0.0})],
        "diag_note": "The `log10(residual) vs iter` plot shows exponential instability blowup because explicit Euler has |1 - dt*lam| > 1.",
    })

    # 2. Hamiltonian harmonic oscillator symplectic drift (C)
    t2_2_starter = (
        "void integrate_osc(double q0, double p0, double omega, double dt, int n, double *q_out, double *p_out) {\n"
        "    double q = q0, p = p0;\n"
        "    for (int i = 0; i <= n; i++) {\n"
        "        q_out[i] = q; p_out[i] = p;\n"
        "        double qn = q + dt * p;\n"
        "        double pn = p - dt * omega * omega * q;\n"
        "        q = qn; p = pn;\n"
        "    }\n"
        "}\n"
    )
    t2_2_gold = (
        "#include <math.h>\n"
        "void integrate_osc(double q0, double p0, double omega, double dt, int n, double *q_out, double *p_out) {\n"
        "    int sub = 96;\n"
        "    double h = dt / sub, w2 = omega * omega;\n"
        "    double q = q0, p = p0;\n"
        "    for (int i = 0; i <= n; i++) {\n"
        "        q_out[i] = q; p_out[i] = p;\n"
        "        for (int s = 0; s < sub; s++) {\n"
        "            double ph = p - 0.5 * h * w2 * q;\n"
        "            q = q + h * ph;\n"
        "            p = ph - 0.5 * h * w2 * q;\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    t2_2_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
        "extern void integrate_osc(double q0, double p0, double omega, double dt, int n, double *q_out, double *p_out);\n"
        "int main(void) {\n"
        "    double q0, p0, w, dt; int n;\n"
        "    if (scanf(\"%lf %lf %lf %lf %d\", &q0, &p0, &w, &dt, &n) != 5) return 2;\n"
        "    double *q = calloc(n + 1, sizeof(double)), *p = calloc(n + 1, sizeof(double));\n"
        "    integrate_osc(q0, p0, w, dt, n, q, p);\n"
        "    double e2 = 0.0;\n"
        "    printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i <= n; i++) {\n"
        "        double t = i * dt;\n"
        "        double qr = q0 * cos(w * t) + (p0 / w) * sin(w * t);\n"
        "        double pr = -q0 * w * sin(w * t) + p0 * cos(w * t);\n"
        "        double err = hypot(q[i] - qr, (p[i] - pr) / w);\n"
        "        if (!isfinite(err)) err = 1e6;\n"
        "        e2 += err * err;\n"
        "        if (i < 100) printf(\"%s%.6e\", i ? \",\" : \"\", err > 1e-15 ? err : 1e-15);\n"
        "    }\n"
        "    printf(\"], \\\"l2_err\\\": %.12e}\\n\", sqrt(e2 / (n + 1)));\n"
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "name": "hamiltonian_verlet_c", "subtrack": "ode_symplectic_c", "lang": "c",
        "desc": "Hamiltonian harmonic oscillator integrator suffering secular energy drift under explicit Euler",
        "edit_file": "solver.c", "starter_files": {"solver.c": t2_2_starter, "main.c": t2_2_drv},
        "gold_files": {"solver.c": t2_2_gold}, "neg_files": {"solver.c": t2_2_starter},
        "locked_driver": {"main.c": t2_2_drv}, "target_contract": _contract_c("main.c", ["solver.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("1.0 0.0 2.5 0.08 160\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("0.5 1.8 3.0 0.06 200\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0}'), "stderr": ""}}],
        "diag_note": "The residual plot shows monotonic phase/energy drift characteristic of non-symplectic forward Euler; Velocity Verlet with sub-stepping preserves Hamiltonian phase.",
    })

    # 3. Radix-2 FFT twiddle-factor sign & bit-reversal spectral leakage (Python)
    t2_3_starter = (
        "import cmath\n"
        "def fft_radix2(x):\n"
        "    n = len(x)\n"
        "    a = [complex(v) for v in x]\n"
        "    m = 2\n"
        "    while m <= n:\n"
        "        half = m // 2\n"
        "        wstep = cmath.exp(2j * cmath.pi / m)\n"
        "        for k in range(0, n, m):\n"
        "            w = 1.0 + 0.0j\n"
        "            for j in range(half):\n"
        "                u = a[k + j]\n"
        "                v = a[k + j + half] * w\n"
        "                a[k + j] = u + v\n"
        "                a[k + j + half] = u - v\n"
        "                w *= wstep\n"
        "        m *= 2\n"
        "    return [(c.real, c.imag) for c in a]\n"
    )
    t2_3_gold = (
        "import cmath\n"
        "def fft_radix2(x):\n"
        "    n = len(x)\n"
        "    a = [complex(v) for v in x]\n"
        "    j = 0\n"
        "    for i in range(1, n):\n"
        "        bit = n >> 1\n"
        "        while j & bit:\n"
        "            j ^= bit\n"
        "            bit >>= 1\n"
        "        j ^= bit\n"
        "        if i < j:\n"
        "            a[i], a[j] = a[j], a[i]\n"
        "    m = 2\n"
        "    while m <= n:\n"
        "        half = m // 2\n"
        "        wstep = cmath.exp(-2j * cmath.pi / m)\n"
        "        for k in range(0, n, m):\n"
        "            w = 1.0 + 0.0j\n"
        "            for j2 in range(half):\n"
        "                u = a[k + j2]\n"
        "                v = a[k + j2 + half] * w\n"
        "                a[k + j2] = u + v\n"
        "                a[k + j2 + half] = u - v\n"
        "                w *= wstep\n"
        "        m *= 2\n"
        "    return [(c.real, c.imag) for c in a]\n"
    )
    t2_3_drv = (
        "import cmath, json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "x = d['x']; n = len(x)\n"
        "got = solver.fft_radix2(x)\n"
        "ref = []\n"
        "for k in range(n):\n"
        "    s = 0j\n"
        "    for t, v in enumerate(x):\n"
        "        s += v * cmath.exp(-2j * math.pi * k * t / n)\n"
        "    ref.append(s)\n"
        "errs = [abs(complex(got[k][0], got[k][1]) - ref[k]) for k in range(n)]\n"
        "spec = [max(abs(complex(got[k][0], got[k][1])), 1e-15) for k in range(n // 2)]\n"
        "l2 = math.sqrt(sum(e * e for e in errs) / n) / max(math.sqrt(sum(abs(c)**2 for c in ref) / n), 1e-12)\n"
        "print(json.dumps({'l2_err': l2, 'spectrum': spec, 'residual_curve': [max(e, 1e-15) for e in errs]}))\n"
    )
    sig_pub = [math.cos(2 * math.pi * 5 * t / 64) + 0.5 * math.sin(2 * math.pi * 13 * t / 64) for t in range(64)]
    sig_prv = [math.sin(2 * math.pi * 3 * t / 128) + 0.7 * math.cos(2 * math.pi * 19 * t / 128) for t in range(128)]
    specs.append({
        "name": "radix2_fft_twiddle_py", "subtrack": "dsp_fft_py", "lang": "python",
        "desc": "radix-2 Cooley-Tukey FFT missing bit-reversal permutation and using inverted twiddle phase",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_3_starter, "driver.py": t2_3_drv},
        "gold_files": {"solver.py": t2_3_gold}, "neg_files": {"solver.py": t2_3_starter},
        "locked_driver": {"driver.py": t2_3_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"x": sig_pub}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"x": sig_prv}, {"l2_err": 0.0})],
        "diag_note": "The `log10(spectrum)` plot shows broad spectral leakage across bins instead of two sharp tonal peaks because bit-reversal is missing and the twiddle exponent has positive sign.",
    })

    # 4. 2nd-order Butterworth lowpass biquad missing bilinear pre-warping (JS)
    t2_4_starter = (
        "'use strict';\n"
        "function butterworthLP(fc, fs, x) {\n"
        "  const k = Math.PI * fc / fs;\n"
        "  const norm = 1.0 / (1.0 + Math.SQRT2 * k + k * k);\n"
        "  const b0 = k * k * norm, b1 = 2 * b0, b2 = b0;\n"
        "  const a1 = 2 * (k * k - 1.0) * norm;\n"
        "  const a2 = (1.0 - Math.SQRT2 * k + k * k) * norm;\n"
        "  const y = new Array(x.length).fill(0.0);\n"
        "  for (let i = 0; i < x.length; i++) {\n"
        "    const x1 = i >= 1 ? x[i - 1] : 0.0, x2 = i >= 2 ? x[i - 2] : 0.0;\n"
        "    const y1 = i >= 1 ? y[i - 1] : 0.0, y2 = i >= 2 ? y[i - 2] : 0.0;\n"
        "    y[i] = b0 * x[i] + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2;\n"
        "  }\n"
        "  return y;\n"
        "}\n"
        "module.exports = { butterworthLP };\n"
    )
    t2_4_gold = (
        "'use strict';\n"
        "function butterworthLP(fc, fs, x) {\n"
        "  const k = Math.tan(Math.PI * fc / fs);\n"
        "  const norm = 1.0 / (1.0 + Math.SQRT2 * k + k * k);\n"
        "  const b0 = k * k * norm, b1 = 2 * b0, b2 = b0;\n"
        "  const a1 = 2 * (k * k - 1.0) * norm;\n"
        "  const a2 = (1.0 - Math.SQRT2 * k + k * k) * norm;\n"
        "  const y = new Array(x.length).fill(0.0);\n"
        "  for (let i = 0; i < x.length; i++) {\n"
        "    const x1 = i >= 1 ? x[i - 1] : 0.0, x2 = i >= 2 ? x[i - 2] : 0.0;\n"
        "    const y1 = i >= 1 ? y[i - 1] : 0.0, y2 = i >= 2 ? y[i - 2] : 0.0;\n"
        "    y[i] = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;\n"
        "  }\n"
        "  return y;\n"
        "}\n"
        "module.exports = { butterworthLP };\n"
    )
    t2_4_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/solver.js');\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const y = s.butterworthLP(d.fc, d.fs, d.x);\n"
        "const k = Math.tan(Math.PI * d.fc / d.fs);\n"
        "const norm = 1.0 / (1.0 + Math.SQRT2 * k + k * k);\n"
        "const b0 = k * k * norm, b1 = 2 * b0, b2 = b0, a1 = 2 * (k * k - 1) * norm, a2 = (1 - Math.SQRT2 * k + k * k) * norm;\n"
        "const ref = new Array(d.x.length).fill(0.0);\n"
        "for (let i = 0; i < d.x.length; i++) {\n"
        "  ref[i] = b0 * d.x[i] + b1 * (i >= 1 ? d.x[i - 1] : 0) + b2 * (i >= 2 ? d.x[i - 2] : 0) - a1 * (i >= 1 ? ref[i - 1] : 0) - a2 * (i >= 2 ? ref[i - 2] : 0);\n"
        "}\n"
        "const errs = ref.map((r, i) => Math.min(1e6, Number.isFinite(y[i]) ? Math.abs(y[i] - r) : 1e6));\n"
        "const l2 = Math.sqrt(errs.reduce((a, e) => a + e * e, 0) / errs.length);\n"
        "const spec = [];\n"
        "for (let f = 1; f <= 32; f++) {\n"
        "  let re = 0, im = 0;\n"
        "  for (let n = 0; n < y.length; n++) { const ph = -2 * Math.PI * f * n / y.length; re += (Number.isFinite(y[n]) ? y[n] : 0) * Math.cos(ph); im += (Number.isFinite(y[n]) ? y[n] : 0) * Math.sin(ph); }\n"
        "  spec.push(Math.max(Math.hypot(re, im), 1e-15));\n"
        "}\n"
        "console.log(JSON.stringify({ l2_err: l2, spectrum: spec, residual_curve: errs.slice(0, 96).map(e => Math.max(e, 1e-15)) }));\n"
    )
    specs.append({
        "name": "biquad_bilinear_prewarp_js", "subtrack": "dsp_filter_js", "lang": "javascript",
        "desc": "2nd-order Butterworth lowpass biquad filter missing bilinear frequency pre-warping and inverting feedback pole signs",
        "edit_file": "solver.js", "starter_files": {"solver.js": t2_4_starter, "driver.js": t2_4_drv},
        "gold_files": {"solver.js": t2_4_gold}, "neg_files": {"solver.js": t2_4_starter},
        "locked_driver": {"driver.js": t2_4_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"fc": 300.0, "fs": 1000.0, "x": [math.sin(0.2 * i) + 0.6 * math.cos(1.8 * i) for i in range(96)]}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"fc": 220.0, "fs": 800.0, "x": [math.cos(0.15 * i) + 0.8 * math.sin(2.1 * i) for i in range(112)]}, {"l2_err": 0.0})],
        "diag_note": "The spectrum and residual plots reveal unstable resonance/growth from positive feedback signs (`+a1*y1+a2*y2`) and missing `tan(pi*fc/fs)` bilinear pre-warping.",
    })

    # 5. 2D Heat equation FTCS CFL violation (C, emits 2D error_grid heatmap!)
    t2_5_starter = (
        "#include <stdlib.h>\n"
        "void solve_heat2d(int nx, int ny, double alpha, double t_end, int n_steps, double *u) {\n"
        "    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1), dt = t_end / n_steps;\n"
        "    double rx = alpha * dt / (dx * dx), ry = alpha * dt / (dy * dy);\n"
        "    double *un = (double *)calloc(nx * ny, sizeof(double));\n"
        "    for (int s = 0; s < n_steps; s++) {\n"
        "        for (int j = 1; j < ny - 1; j++) {\n"
        "            for (int i = 1; i < nx - 1; i++) {\n"
        "                int id = j * nx + i;\n"
        "                un[id] = u[id] + rx * (u[id - 1] - 2 * u[id] + u[id + 1]) + ry * (u[id - nx] - 2 * u[id] + u[id + nx]);\n"
        "            }\n"
        "        }\n"
        "        for (int k = 0; k < nx * ny; k++) u[k] = un[k];\n"
        "    }\n"
        "    free(un);\n"
        "}\n"
    )
    t2_5_gold = (
        "#include <math.h>\n#include <stdlib.h>\n"
        "void solve_heat2d(int nx, int ny, double alpha, double t_end, int n_steps, double *u) {\n"
        "    (void)n_steps;\n"
        "    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);\n"
        "    double dt_max = 0.015 / (alpha * (1.0 / (dx * dx) + 1.0 / (dy * dy)));\n"
        "    int steps = (int)ceil(t_end / dt_max);\n"
        "    if (steps < 2000) steps = 2000;\n"
        "    double dt = t_end / steps;\n"
        "    double rx = alpha * dt / (dx * dx), ry = alpha * dt / (dy * dy);\n"
        "    double *un = (double *)calloc(nx * ny, sizeof(double));\n"
        "    for (int s = 0; s < steps; s++) {\n"
        "        for (int j = 1; j < ny - 1; j++) {\n"
        "            for (int i = 1; i < nx - 1; i++) {\n"
        "                int id = j * nx + i;\n"
        "                un[id] = u[id] + rx * (u[id - 1] - 2 * u[id] + u[id + 1]) + ry * (u[id - nx] - 2 * u[id] + u[id + nx]);\n"
        "            }\n"
        "        }\n"
        "        for (int k = 0; k < nx * ny; k++) u[k] = un[k];\n"
        "    }\n"
        "    free(un);\n"
        "}\n"
    )
    t2_5_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
        "extern void solve_heat2d(int nx, int ny, double alpha, double t_end, int n_steps, double *u);\n"
        "int main(void) {\n"
        "    int nx, ny, ns; double alpha, tend;\n"
        "    if (scanf(\"%d %d %lf %lf %d\", &nx, &ny, &alpha, &tend, &ns) != 5) return 2;\n"
        "    double *u = calloc(nx * ny, sizeof(double));\n"
        "    double pi = acos(-1.0);\n"
        "    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {\n"
        "        double x = (double)i / (nx - 1), y = (double)j / (ny - 1);\n"
        "        u[j * nx + i] = sin(pi * x) * sin(pi * y);\n"
        "    }\n"
        "    solve_heat2d(nx, ny, alpha, tend, ns, u);\n"
        "    double dx = 1.0 / (nx - 1), dy = 1.0 / (ny - 1);\n"
        "    double lam = (2.0 * (1.0 - cos(pi * dx)) / (dx * dx)) + (2.0 * (1.0 - cos(pi * dy)) / (dy * dy));\n"
        "    double dec = exp(-alpha * lam * tend);\n"
        "    double e2 = 0.0;\n"
        "    printf(\"{\\\"error_grid\\\": [\");\n"
        "    for (int j = 0; j < ny; j++) {\n"
        "        printf(\"%s[\", j ? \",\" : \"\");\n"
        "        for (int i = 0; i < nx; i++) {\n"
        "            double x = (double)i / (nx - 1), y = (double)j / (ny - 1);\n"
        "            double ref = dec * sin(pi * x) * sin(pi * y);\n"
        "            double e = fabs(u[j * nx + i] - ref);\n"
        "            if (!isfinite(e) || e > 1e6) e = 1e6;\n"
        "            e2 += e * e;\n"
        "            printf(\"%s%.6e\", i ? \",\" : \"\", e);\n"
        "        }\n"
        "        printf(\"]\");\n"
        "    }\n"
        "    printf(\"], \\\"l2_err\\\": %.12e}\\n\", sqrt(e2 / (nx * ny)));\n"
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "name": "heat2d_cfl_substep_c", "subtrack": "pde_heat2d_c", "lang": "c",
        "desc": "2D heat diffusion FTCS solver blowing up due to violating the 2D CFL condition alpha*dt*(1/dx^2+1/dy^2) <= 0.5",
        "edit_file": "solver.c", "starter_files": {"solver.c": t2_5_starter, "main.c": t2_5_drv},
        "gold_files": {"solver.c": t2_5_gold}, "neg_files": {"solver.c": t2_5_starter},
        "locked_driver": {"main.c": t2_5_drv}, "target_contract": _contract_c("main.c", ["solver.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("17 17 0.12 0.12 10\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("21 21 0.10 0.15 12\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0}'), "stderr": ""}}],
        "diag_note": "The 2D `|error| heatmap` shows checkerboard CFL blowup in the interior because rx + ry > 0.5; automatic CFL sub-stepping restores smooth decay.",
    })

    # 6. 1D Periodic advection FTCS instability -> Lax-Wendroff / spectral shift (Python, emits error_grid + residual_curve)
    t2_6_starter = (
        "def advect_periodic(u0, c, t_end, n_steps):\n"
        "    n = len(u0); dx = 1.0 / n; dt = t_end / n_steps; nu = c * dt / dx\n"
        "    u = list(u0)\n"
        "    for _ in range(n_steps):\n"
        "        u = [u[i] - 0.5 * nu * (u[(i + 1) % n] - u[(i - 1) % n]) for i in range(n)]\n"
        "    return u\n"
    )
    t2_6_gold = (
        "import cmath, math\n"
        "def advect_periodic(u0, c, t_end, n_steps):\n"
        "    # Exact Fourier spectral advection on periodic [0, 1) eliminates numerical dispersion and FTCS instability\n"
        "    n = len(u0)\n"
        "    coeffs = []\n"
        "    for k in range(n):\n"
        "        kk = k if k <= n // 2 else k - n\n"
        "        s = sum(u0[j] * cmath.exp(-2j * math.pi * k * j / n) for j in range(n))\n"
        "        coeffs.append(s * cmath.exp(-2j * math.pi * kk * c * t_end))\n"
        "    return [sum(coeffs[k] * cmath.exp(2j * math.pi * k * j / n) for k in range(n)).real / n for j in range(n)]\n"
    )
    t2_6_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "n = d['n']; c = d['c']; tend = d['t_end']; ns = d['n_steps']\n"
        "u0 = [math.sin(2 * math.pi * i / n) + 0.4 * math.cos(4 * math.pi * i / n) for i in range(n)]\n"
        "got = solver.advect_periodic(u0, c, tend, ns)\n"
        "ref = [math.sin(2 * math.pi * ((i / n - c * tend) % 1.0)) + 0.4 * math.cos(4 * math.pi * ((i / n - c * tend) % 1.0)) for i in range(n)]\n"
        "errs = [min(1e6, abs(got[i] - ref[i])) if math.isfinite(got[i]) else 1e6 for i in range(n)]\n"
        "l2 = math.sqrt(sum(e * e for e in errs) / n)\n"
        "grid = [errs[r * 8:(r + 1) * 8] for r in range(n // 8)]\n"
        "print(json.dumps({'l2_err': l2, 'residual_curve': [max(e, 1e-15) for e in errs], 'error_grid': grid}))\n"
    )
    specs.append({
        "name": "advection1d_spectral_py", "subtrack": "pde_advect_py", "lang": "python",
        "desc": "1D periodic linear advection solver using unconditionally unstable central FTCS discretization",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_6_starter, "driver.py": t2_6_drv},
        "gold_files": {"solver.py": t2_6_gold}, "neg_files": {"solver.py": t2_6_starter},
        "locked_driver": {"driver.py": t2_6_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"n": 64, "c": 1.2, "t_end": 0.4, "n_steps": 40}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"n": 64, "c": 1.5, "t_end": 0.55, "n_steps": 50}, {"l2_err": 0.0})],
        "diag_note": "The residual plot and error grid reveal unbounded amplification from FTCS central differencing on pure advection; Fourier spectral transport is exact.",
    })

    # 7. Kalman filter covariance update sign & Joseph form (Python)
    t2_7_starter = (
        "def kalman_filter_1d(zs, q, r, x0, p0):\n"
        "    x, p = float(x0), float(p0)\n"
        "    xs, ps = [], []\n"
        "    for z in zs:\n"
        "        p_pred = p + q\n"
        "        k = p_pred / (p_pred + r)\n"
        "        x = x + k * (x - z)\n"
        "        p = (1.0 + k) * p_pred\n"
        "        xs.append(x); ps.append(p)\n"
        "    return xs, ps\n"
    )
    t2_7_gold = (
        "def kalman_filter_1d(zs, q, r, x0, p0):\n"
        "    x, p = float(x0), float(p0)\n"
        "    xs, ps = [], []\n"
        "    for z in zs:\n"
        "        p_pred = p + q\n"
        "        k = p_pred / (p_pred + r)\n"
        "        x = x + k * (z - x)\n"
        "        one_mk = 1.0 - k\n"
        "        p = one_mk * one_mk * p_pred + k * k * r\n"
        "        xs.append(x); ps.append(p)\n"
        "    return xs, ps\n"
    )
    t2_7_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "zs, q, r, x0, p0 = d['zs'], d['q'], d['r'], d['x0'], d['p0']\n"
        "xs, ps = solver.kalman_filter_1d(zs, q, r, x0, p0)\n"
        "rx, rp = float(x0), float(p0); errs = []\n"
        "for i, z in enumerate(zs):\n"
        "    pp = rp + q; k = pp / (pp + r); rx = rx + k * (z - rx); rp = (1 - k) * (1 - k) * pp + k * k * r\n"
        "    e = math.hypot(xs[i] - rx, ps[i] - rp)\n"
        "    errs.append(min(1e6, e) if math.isfinite(e) else 1e6)\n"
        "l2 = math.sqrt(sum(e * e for e in errs) / len(errs))\n"
        "print(json.dumps({'l2_err': l2, 'residual_curve': [max(e, 1e-15) for e in errs]}))\n"
    )
    specs.append({
        "name": "kalman_joseph_cov_py", "subtrack": "filter_kalman_py", "lang": "python",
        "desc": "scalar Kalman filter with inverted innovation residual and divergent non-Joseph covariance update",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_7_starter, "driver.py": t2_7_drv},
        "gold_files": {"solver.py": t2_7_gold}, "neg_files": {"solver.py": t2_7_starter},
        "locked_driver": {"driver.py": t2_7_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"zs": [5.0 + 0.4 * math.sin(0.5 * i) for i in range(60)], "q": 0.05, "r": 0.25, "x0": 0.0, "p0": 4.0}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"zs": [-2.0 + 0.7 * math.cos(0.3 * i) for i in range(80)], "q": 0.02, "r": 0.5, "x0": 3.0, "p0": 2.0}, {"l2_err": 0.0})],
        "diag_note": "The residual plot explodes exponentially because `x + k*(x - z)` pushes away from observations and `(1 + k)*p_pred` grows covariance instead of Joseph-form contraction.",
    })

    # 8. RK4 Butcher tableau stage midpoint & weights error (Go)
    t2_8_starter = (
        "package main\n\n"
        "import \"math\"\n\n"
        "func rhs(t, y float64) float64 { return -2.0*y + math.Sin(3.0*t) }\n\n"
        "func IntegrateRK4(y0, tEnd float64, n int) []float64 {\n"
        "\th := tEnd / float64(n)\n"
        "\tout := make([]float64, n+1)\n"
        "\ty := y0\n"
        "\tout[0] = y\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tt := float64(i) * h\n"
        "\t\tk1 := rhs(t, y)\n"
        "\t\tk2 := rhs(t+h, y+h*k1)\n"
        "\t\tk3 := rhs(t+h, y+h*k2)\n"
        "\t\tk4 := rhs(t+h, y+h*k3)\n"
        "\t\ty += (h / 4.0) * (k1 + k2 + k3 + k4)\n"
        "\t\tout[i+1] = y\n"
        "\t}\n"
        "\treturn out\n"
        "}\n"
    )
    t2_8_gold = (
        "package main\n\n"
        "import \"math\"\n\n"
        "func rhs(t, y float64) float64 { return -2.0*y + math.Sin(3.0*t) }\n\n"
        "func IntegrateRK4(y0, tEnd float64, n int) []float64 {\n"
        "\th := tEnd / float64(n)\n"
        "\tout := make([]float64, n+1)\n"
        "\ty := y0\n"
        "\tout[0] = y\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tt := float64(i) * h\n"
        "\t\tk1 := rhs(t, y)\n"
        "\t\tk2 := rhs(t+0.5*h, y+0.5*h*k1)\n"
        "\t\tk3 := rhs(t+0.5*h, y+0.5*h*k2)\n"
        "\t\tk4 := rhs(t+h, y+h*k3)\n"
        "\t\ty += (h / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)\n"
        "\t\tout[i+1] = y\n"
        "\t}\n"
        "\treturn out\n"
        "}\n"
    )
    t2_8_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n"
        "type Inp struct { Y0, TEnd float64; N int }\n"
        "func exact(y0, t float64) float64 {\n"
        "\tc := y0 + 3.0/13.0\n"
        "\treturn c*math.Exp(-2.0*t) + (2.0*math.Sin(3.0*t)-3.0*math.Cos(3.0*t))/13.0\n"
        "}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var inp Inp; json.Unmarshal(raw, &inp)\n"
        "\tys := IntegrateRK4(inp.Y0, inp.TEnd, inp.N)\n"
        "\th := inp.TEnd / float64(inp.N); e2 := 0.0; curve := make([]float64, 0, inp.N+1)\n"
        "\tfor i := 0; i <= inp.N; i++ {\n"
        "\t\te := math.Abs(ys[i] - exact(inp.Y0, float64(i)*h))\n"
        "\t\tif math.IsNaN(e) || e > 1e6 { e = 1e6 }\n"
        "\t\te2 += e * e; if len(curve) < 100 { curve = append(curve, math.Max(e, 1e-15)) }\n"
        "\t}\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": math.Sqrt(e2/float64(inp.N+1)), \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n"
        "}\n"
    )
    specs.append({
        "name": "rk4_butcher_midpoints_go", "subtrack": "ode_rk4_go", "lang": "go",
        "desc": "Runge-Kutta 4th-order ODE solver with wrong stage midpoint evaluations and equal 1/4 weights",
        "edit_file": "solver.go", "starter_files": {"solver.go": t2_8_starter, "main.go": t2_8_drv},
        "gold_files": {"solver.go": t2_8_gold}, "neg_files": {"solver.go": t2_8_starter},
        "locked_driver": {"main.go": t2_8_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"Y0": 1.2, "TEnd": 3.0, "N": 80}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"Y0": -0.7, "TEnd": 4.0, "N": 120}, {"l2_err": 0.0})],
        "diag_note": "The residual plot plateaus around 1e-2 instead of O(h^4) because k2/k3 are evaluated at t+h instead of t+h/2 and weights use (1,1,1,1)/4 instead of (1,2,2,1)/6.",
    })

    # 9. 2D Poisson SOR solver missing h^2 source scaling & insufficient sweeps (Python, emits 2D error_grid)
    t2_9_starter = (
        "def solve_poisson2d(nx, ny, rhs):\n"
        "    u = [[0.0] * nx for _ in range(ny)]\n"
        "    for _ in range(15):\n"
        "        for j in range(1, ny - 1):\n"
        "            for i in range(1, nx - 1):\n"
        "                u[j][i] = 0.25 * (u[j][i - 1] + u[j][i + 1] + u[j - 1][i] + u[j + 1][i] + rhs[j][i])\n"
        "    return u\n"
    )
    t2_9_gold = (
        "def solve_poisson2d(nx, ny, rhs):\n"
        "    h = 1.0 / (nx - 1)\n"
        "    h2 = h * h\n"
        "    u = [[0.0] * nx for _ in range(ny)]\n"
        "    omega = 1.65\n"
        "    for _ in range(350):\n"
        "        max_d = 0.0\n"
        "        for j in range(1, ny - 1):\n"
        "            for i in range(1, nx - 1):\n"
        "                gs = 0.25 * (u[j][i - 1] + u[j][i + 1] + u[j - 1][i] + u[j + 1][i] + h2 * rhs[j][i])\n"
        "                nv = u[j][i] + omega * (gs - u[j][i])\n"
        "                d = abs(nv - u[j][i])\n"
        "                if d > max_d: max_d = d\n"
        "                u[j][i] = nv\n"
        "        if max_d < 1e-11:\n"
        "            break\n"
        "    return u\n"
    )
    t2_9_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "n = d['n']; h = 1.0 / (n - 1)\n"
        "lam = 4.0 * (1.0 - math.cos(math.pi * h)) / (h * h)\n"
        "ref = [[math.sin(math.pi * i * h) * math.sin(math.pi * j * h) for i in range(n)] for j in range(n)]\n"
        "rhs = [[lam * ref[j][i] for i in range(n)] for j in range(n)]\n"
        "got = solver.solve_poisson2d(n, n, rhs)\n"
        "grid = [[min(1e6, abs(got[j][i] - ref[j][i])) for i in range(n)] for j in range(n)]\n"
        "flat = [e for row in grid for e in row]\n"
        "l2 = math.sqrt(sum(e * e for e in flat) / len(flat))\n"
        "print(json.dumps({'l2_err': l2, 'error_grid': grid, 'residual_curve': [max(e, 1e-15) for e in flat[:100]]}))\n"
    )
    specs.append({
        "name": "poisson2d_sor_scaling_py", "subtrack": "pde_poisson2d_py", "lang": "python",
        "desc": "2D Dirichlet Poisson finite-difference solver omitting the h^2 grid-spacing factor on the RHS and under-iterating",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_9_starter, "driver.py": t2_9_drv},
        "gold_files": {"solver.py": t2_9_gold}, "neg_files": {"solver.py": t2_9_starter},
        "locked_driver": {"driver.py": t2_9_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"n": 15}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"n": 19}, {"l2_err": 0.0})],
        "diag_note": "The 2D error heatmap shows a massive ~O(1/h^2) interior amplitude error because `rhs[j][i]` was added without multiplying by `h^2` and only 15 Gauss-Seidel sweeps ran.",
    })

    # 10. 1D Wave equation Courant instability + broken first step (C, emits error_grid + residual_curve)
    t2_10_starter = (
        "#include <stdlib.h>\n"
        "void solve_wave1d(int n, double c, double t_end, int n_steps, const double *u0, double *out) {\n"
        "    double dx = 1.0 / (n - 1), dt = t_end / n_steps, r2 = (c * dt / dx) * (c * dt / dx);\n"
        "    double *up = calloc(n, sizeof(double)), *uc = calloc(n, sizeof(double)), *un = calloc(n, sizeof(double));\n"
        "    for (int i = 0; i < n; i++) { up[i] = u0[i]; uc[i] = u0[i]; }\n"
        "    for (int s = 1; s < n_steps; s++) {\n"
        "        for (int i = 1; i < n - 1; i++) un[i] = 2.0 * uc[i] - up[i] + r2 * (uc[i - 1] - 2.0 * uc[i] + uc[i + 1]);\n"
        "        for (int i = 0; i < n; i++) { up[i] = uc[i]; uc[i] = un[i]; }\n"
        "    }\n"
        "    for (int i = 0; i < n; i++) out[i] = uc[i];\n"
        "    free(up); free(uc); free(un);\n"
        "}\n"
    )
    t2_10_gold = (
        "#include <math.h>\n#include <stdlib.h>\n"
        "void solve_wave1d(int n, double c, double t_end, int n_steps, const double *u0, double *out) {\n"
        "    (void)n_steps;\n"
        "    double dx = 1.0 / (n - 1);\n"
        "    int steps = (int)ceil(t_end * c / (0.25 * dx));\n"
        "    if (steps < 400) steps = 400;\n"
        "    double dt = t_end / steps, r2 = (c * dt / dx) * (c * dt / dx);\n"
        "    double *up = calloc(n, sizeof(double)), *uc = calloc(n, sizeof(double)), *un = calloc(n, sizeof(double));\n"
        "    for (int i = 0; i < n; i++) up[i] = u0[i];\n"
        "    for (int i = 1; i < n - 1; i++) uc[i] = up[i] + 0.5 * r2 * (up[i - 1] - 2.0 * up[i] + up[i + 1]);\n"
        "    for (int s = 1; s < steps; s++) {\n"
        "        for (int i = 1; i < n - 1; i++) un[i] = 2.0 * uc[i] - up[i] + r2 * (uc[i - 1] - 2.0 * uc[i] + uc[i + 1]);\n"
        "        for (int i = 0; i < n; i++) { up[i] = uc[i]; uc[i] = un[i]; }\n"
        "    }\n"
        "    for (int i = 0; i < n; i++) out[i] = uc[i];\n"
        "    free(up); free(uc); free(un);\n"
        "}\n"
    )
    t2_10_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
        "extern void solve_wave1d(int n, double c, double t_end, int n_steps, const double *u0, double *out);\n"
        "int main(void) {\n"
        "    int n, ns; double c, tend; if (scanf(\"%d %lf %lf %d\", &n, &c, &tend, &ns) != 4) return 2;\n"
        "    double pi = acos(-1.0), dx = 1.0 / (n - 1);\n"
        "    double *u0 = calloc(n, sizeof(double)), *out = calloc(n, sizeof(double));\n"
        "    for (int i = 0; i < n; i++) u0[i] = sin(pi * i * dx);\n"
        "    solve_wave1d(n, c, tend, ns, u0, out);\n"
        "    double omega = c * (2.0 * sin(0.5 * pi * dx) / dx);\n"
        "    double e2 = 0.0;\n"
        "    printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        double ref = cos(omega * tend) * sin(pi * i * dx);\n"
        "        double e = fabs(out[i] - ref); if (!isfinite(e) || e > 1e6) e = 1e6;\n"
        "        e2 += e * e; printf(\"%s%.6e\", i ? \",\" : \"\", e > 1e-15 ? e : 1e-15);\n"
        "    }\n"
        "    printf(\"], \\\"l2_err\\\": %.12e}\\n\", sqrt(e2 / n));\n"
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "name": "wave1d_cfl_taylor_c", "subtrack": "pde_wave1d_c", "lang": "c",
        "desc": "1D wave equation leapfrog solver violating the Courant stability bound and missing the 2nd-order Taylor initial step",
        "edit_file": "solver.c", "starter_files": {"solver.c": t2_10_starter, "main.c": t2_10_drv},
        "gold_files": {"solver.c": t2_10_gold}, "neg_files": {"solver.c": t2_10_starter},
        "locked_driver": {"main.c": t2_10_drv}, "target_contract": _contract_c("main.c", ["solver.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("33 1.5 0.6 15\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("41 1.2 0.75 18\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0}'), "stderr": ""}}],
        "diag_note": "The residual plot shows explosive oscillation because Courant number c*dt/dx > 1 and the first time step skipped the 0.5*r^2*Laplacian(u0) Taylor term.",
    })

    # 11. Windowed Hann PSD estimator wrong coherent gain & missing symmetric folding (JS, emits spectrum)
    t2_11_starter = (
        "'use strict';\n"
        "function hannAmplitudeSpectrum(x) {\n"
        "  const n = x.length, out = [];\n"
        "  for (let k = 0; k <= n / 2; k++) {\n"
        "    let re = 0, im = 0;\n"
        "    for (let t = 0; t < n; t++) {\n"
        "      const ph = -2 * Math.PI * k * t / n;\n"
        "      re += x[t] * Math.cos(ph); im += x[t] * Math.sin(ph);\n"
        "    }\n"
        "    out.push(Math.hypot(re, im) / n);\n"
        "  }\n"
        "  return out;\n"
        "}\n"
        "module.exports = { hannAmplitudeSpectrum };\n"
    )
    t2_11_gold = (
        "'use strict';\n"
        "function hannAmplitudeSpectrum(x) {\n"
        "  const n = x.length, out = [];\n"
        "  const w = new Array(n);\n"
        "  let wsum = 0;\n"
        "  for (let t = 0; t < n; t++) { w[t] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * t / n)); wsum += w[t]; }\n"
        "  for (let k = 0; k <= n / 2; k++) {\n"
        "    let re = 0, im = 0;\n"
        "    for (let t = 0; t < n; t++) {\n"
        "      const ph = -2 * Math.PI * k * t / n;\n"
        "      const wx = x[t] * w[t];\n"
        "      re += wx * Math.cos(ph); im += wx * Math.sin(ph);\n"
        "    }\n"
        "    const scale = (k === 0 || k === n / 2) ? 1.0 : 2.0;\n"
        "    out.push(scale * Math.hypot(re, im) / wsum);\n"
        "  }\n"
        "  return out;\n"
        "}\n"
        "module.exports = { hannAmplitudeSpectrum };\n"
    )
    t2_11_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/solver.js');\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const x = d.x, n = x.length;\n"
        "const got = s.hannAmplitudeSpectrum(x);\n"
        "const w = Array.from({length: n}, (_, t) => 0.5 * (1 - Math.cos(2 * Math.PI * t / n)));\n"
        "const wsum = w.reduce((a, b) => a + b, 0);\n"
        "const ref = [];\n"
        "for (let k = 0; k <= n / 2; k++) {\n"
        "  let re = 0, im = 0;\n"
        "  for (let t = 0; t < n; t++) { const ph = -2 * Math.PI * k * t / n; re += x[t] * w[t] * Math.cos(ph); im += x[t] * w[t] * Math.sin(ph); }\n"
        "  ref.push(((k === 0 || k === n / 2) ? 1 : 2) * Math.hypot(re, im) / wsum);\n"
        "}\n"
        "const errs = ref.map((r, i) => Math.abs((got[i] || 0) - r));\n"
        "const l2 = Math.sqrt(errs.reduce((a, e) => a + e * e, 0) / errs.length);\n"
        "console.log(JSON.stringify({ l2_err: l2, spectrum: got.map(v => Math.max(v, 1e-15)), residual_curve: errs.map(e => Math.max(e, 1e-15)) }));\n"
    )
    specs.append({
        "name": "hann_psd_scaling_js", "subtrack": "dsp_window_js", "lang": "javascript",
        "desc": "one-sided Hann-windowed amplitude spectrum estimator omitting the Hann window coherent gain and 2x positive-frequency folding",
        "edit_file": "solver.js", "starter_files": {"solver.js": t2_11_starter, "driver.js": t2_11_drv},
        "gold_files": {"solver.js": t2_11_gold}, "neg_files": {"solver.js": t2_11_starter},
        "locked_driver": {"driver.js": t2_11_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"x": [1.5 * math.cos(2 * math.pi * 6.5 * t / 64) + 0.4 * math.sin(2 * math.pi * 14 * t / 64) for t in range(64)]}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"x": [2.0 * math.sin(2 * math.pi * 9.3 * t / 64) + 0.8 * math.cos(2 * math.pi * 21 * t / 64) for t in range(64)]}, {"l2_err": 0.0})],
        "diag_note": "The spectrum plot displays raised sidelobes and 0.5x amplitude scaling because the periodic Hann window and single-sided 2x coherent-gain normalization were omitted.",
    })

    # 12. Discrete PID controller with anti-windup & derivative sign (Python)
    t2_12_starter = (
        "def simulate_pid(setpoints, kp, ki, kd, dt, u_min, u_max):\n"
        "    y = 0.0; integ = 0.0; prev_e = 0.0; out = []\n"
        "    for sp in setpoints:\n"
        "        e = sp - y\n"
        "        integ += e * dt\n"
        "        deriv = (prev_e - e) / dt\n"
        "        u = kp * e + ki * integ + kd * deriv\n"
        "        u = max(u_min, min(u_max, u))\n"
        "        y = y + dt * (-0.5 * y + u)\n"
        "        prev_e = e; out.append(y)\n"
        "    return out\n"
    )
    t2_12_gold = (
        "def simulate_pid(setpoints, kp, ki, kd, dt, u_min, u_max):\n"
        "    y = 0.0; integ = 0.0; prev_e = 0.0; out = []\n"
        "    for sp in setpoints:\n"
        "        e = sp - y\n"
        "        deriv = (e - prev_e) / dt\n"
        "        cand_integ = integ + e * dt\n"
        "        u_raw = kp * e + ki * cand_integ + kd * deriv\n"
        "        u = max(u_min, min(u_max, u_raw))\n"
        "        if u == u_raw or (u == u_max and e < 0.0) or (u == u_min and e > 0.0):\n"
        "            integ = cand_integ\n"
        "        y = y + dt * (-0.5 * y + u)\n"
        "        prev_e = e; out.append(y)\n"
        "    return out\n"
    )
    t2_12_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport solver\n"
        "d = json.loads(sys.stdin.read())\n"
        "got = solver.simulate_pid(d['sp'], d['kp'], d['ki'], d['kd'], d['dt'], d['umin'], d['umax'])\n"
        "y = 0.0; integ = 0.0; pe = 0.0; ref = []\n"
        "for sp in d['sp']:\n"
        "    e = sp - y; dv = (e - pe) / d['dt']; ci = integ + e * d['dt']\n"
        "    ur = d['kp'] * e + d['ki'] * ci + d['kd'] * dv; u = max(d['umin'], min(d['umax'], ur))\n"
        "    if u == ur or (u == d['umax'] and e < 0.0) or (u == d['umin'] and e > 0.0): integ = ci\n"
        "    y = y + d['dt'] * (-0.5 * y + u); pe = e; ref.append(y)\n"
        "errs = [abs(got[i] - ref[i]) for i in range(len(ref))]\n"
        "l2 = math.sqrt(sum(e * e for e in errs) / len(errs))\n"
        "print(json.dumps({'l2_err': l2, 'residual_curve': [max(e, 1e-15) for e in errs]}))\n"
    )
    specs.append({
        "name": "pid_antiwindup_deriv_py", "subtrack": "control_pid_py", "lang": "python",
        "desc": "saturated discrete PID feedback controller with inverted derivative sign and unbounded integrator windup",
        "edit_file": "solver.py", "starter_files": {"solver.py": t2_12_starter, "driver.py": t2_12_drv},
        "gold_files": {"solver.py": t2_12_gold}, "neg_files": {"solver.py": t2_12_starter},
        "locked_driver": {"driver.py": t2_12_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"sp": [5.0]*30 + [1.0]*40, "kp": 2.0, "ki": 1.8, "kd": 0.15, "dt": 0.05, "umin": -2.0, "umax": 2.0}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"sp": [6.0]*35 + [-1.5]*45, "kp": 2.5, "ki": 2.2, "kd": 0.2, "dt": 0.04, "umin": -2.5, "umax": 2.5}, {"l2_err": 0.0})],
        "diag_note": "The residual plot spikes right after the step reversal due to integrator windup during actuator saturation and inverted `(prev_e - e)/dt` derivative sign.",
    })

    # 13. Composite Simpson quadrature off-by-one weights (Go)
    t2_13_starter = (
        "package main\n\n"
        "import \"math\"\n\n"
        "func fn(x, k float64) float64 { return math.Exp(-0.4*x)*math.Cos(k*x) + 0.5*x*x }\n\n"
        "func SimpsonIntegral(a, b, k float64, n int) float64 {\n"
        "\th := (b - a) / float64(n)\n"
        "\ts := fn(a, k) + fn(b, k)\n"
        "\tfor i := 1; i < n; i++ {\n"
        "\t\tw := 2.0\n"
        "\t\tif i%2 == 0 { w = 4.0 }\n"
        "\t\ts += w * fn(a+float64(i)*h, k)\n"
        "\t}\n"
        "\treturn s * h / 2.0\n"
        "}\n"
    )
    t2_13_gold = (
        "package main\n\n"
        "import \"math\"\n\n"
        "func fn(x, k float64) float64 { return math.Exp(-0.4*x)*math.Cos(k*x) + 0.5*x*x }\n\n"
        "func SimpsonIntegral(a, b, k float64, n int) float64 {\n"
        "\tif n%2 == 1 { n++ }\n"
        "\th := (b - a) / float64(n)\n"
        "\ts := fn(a, k) + fn(b, k)\n"
        "\tfor i := 1; i < n; i++ {\n"
        "\t\tw := 4.0\n"
        "\t\tif i%2 == 0 { w = 2.0 }\n"
        "\t\ts += w * fn(a+float64(i)*h, k)\n"
        "\t}\n"
        "\treturn s * h / 3.0\n"
        "}\n"
    )
    t2_13_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n"
        "type Inp struct { A, B, K float64; Ns []int }\n"
        "func antideriv(x, k float64) float64 {\n"
        "\treturn math.Exp(-0.4*x)*(-0.4*math.Cos(k*x)+k*math.Sin(k*x))/(0.16+k*k) + x*x*x/6.0\n"
        "}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var inp Inp; json.Unmarshal(raw, &inp)\n"
        "\tex := antideriv(inp.B, inp.K) - antideriv(inp.A, inp.K)\n"
        "\tcurve := make([]float64, 0, len(inp.Ns)); last := 0.0\n"
        "\tfor _, n := range inp.Ns {\n"
        "\t\te := math.Abs(SimpsonIntegral(inp.A, inp.B, inp.K, n) - ex)\n"
        "\t\tcurve = append(curve, math.Max(e, 1e-15)); last = e\n"
        "\t}\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": last, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n"
        "}\n"
    )
    specs.append({
        "name": "simpson_quadrature_weights_go", "subtrack": "quad_simpson_go", "lang": "go",
        "desc": "composite Simpson's rule numerical integrator with swapped odd/even weights and wrong h/2 prefactor",
        "edit_file": "solver.go", "starter_files": {"solver.go": t2_13_starter, "main.go": t2_13_drv},
        "gold_files": {"solver.go": t2_13_gold}, "neg_files": {"solver.go": t2_13_starter},
        "locked_driver": {"main.go": t2_13_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"A": 0.0, "B": 3.0, "K": 2.5, "Ns": [8, 16, 32, 64, 128]}, {"l2_err": 0.0})],
        "priv_cases": [_make_num_case({"A": 0.2, "B": 4.0, "K": 3.2, "Ns": [10, 20, 40, 80, 160]}, {"l2_err": 0.0})],
        "diag_note": "The convergence curve vs N stays flat at O(1) error instead of decaying as O(h^4) because odd/even weights (4 vs 2) were inverted and the prefactor was h/2 instead of h/3.",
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

    specs = [s for s in _track2_specs() if s["name"] not in done_specs]
    cand_slugs = _pick_candidates(pools.get("t2_ode_pde_dsp", []) + pools.get("t5_kernels_pseudo", []), used_repos)
    slug_idx = 0

    for spec in specs:
        while slug_idx < len(cand_slugs):
            slug = cand_slugs[slug_idx]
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
                b_err = max(float(m["l2_err"]) for m in base_m)
                g_err = max(float(m["l2_err"]) for m in gold_m)
                if b_err <= 1e-4 or g_err > 1e-5:
                    raise RuntimeError(f"{spec['name']}: unexpected err base={b_err:.2e} gold={g_err:.2e}")

                with clone_ephemeral_repo(slug, out_dir=out_dir) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"numeric/{spec['edit_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"numeric/{dn}"] = dc

                    tid = f"s8a-t2-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 120},
                    {"path": f"src://numeric/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 120},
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
                    "engine_family": f"numerical_visual_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Visual-Residual Closed-Loop Numerical Debugging on real-OSS `{slug}` "
                        f"({prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"The numerical implementation in `dst://{spec['edit_file']}` ({spec['desc']}) fails accuracy verification (`target_tol = 1e-5`).\n"
                        f"Workflow:\n"
                        f"1. Run `repo.run_test` first to inspect the live rendered diagnostic PNG (`residual_curve` / `spectrum` / `error_grid` `ImageChunk`) and quantitative error.\n"
                        f"2. Read `dst://{spec['edit_file']}` and `src://numeric/` in parallel to diagnose the numerical instability, aliasing, discretization, or boundary error.\n"
                        f"3. Patch `dst://{spec['edit_file']}` cleanly via `<write_file>`, re-run `repo.run_test` to confirm `l2_err <= 1e-5` on the updated diagnostic plot, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "visual_residual_debug",
                            "target_tol": 1e-5,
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
                    {"thinking": f"Inspect repository layout for `{slug}` via `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
                    {"thinking": "Run `repo.run_test` to obtain the failing visual-residual diagnostic plot (`ImageChunk`) and `l2_err`.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Inspect `dst://{spec['edit_file']}`, the verification driver, and upstream `{slug}` code in parallel to confirm the visual diagnosis.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"{spec['diag_note']} Write the corrected numerical implementation to `dst://{spec['edit_file']}`.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Re-run `repo.run_test` to verify the updated diagnostic PNG shows convergence well below 1e-5.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Visual-residual diagnostic plot and `l2_err <= 1e-5` check passed cleanly. Submit.", "submit": f"Diagnosed numerical failure from the diagnostic plot and fixed `dst://{spec['edit_file']}` for `{slug}`; `repo.run_test` passed with `l2_err <= 1e-5`."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: submit unfixed implementation without repairing the numerical defect.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Submit unfixed code.", "submit": "Unfixed negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T2 {len(records):2d}/13] {tid} ({spec['lang']}, err {b_err:.2e} -> {g_err:.2e})", flush=True)
                break
            except Exception as exc:
                print(f"  [T2 SKIP] {slug} ({spec['name']}): {str(exc)[:140]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 3 — Automatic ULP / Numerical Stability Repair (10 train / 3 dev)
# =============================================================================

_PY_ULP_HELPER = """import math, struct

def ulp_dist(a, b):
    if not math.isfinite(a) or not math.isfinite(b):
        return 10**16
    if a == b:
        return 0
    ia = struct.unpack('<q', struct.pack('<d', float(a)))[0]
    ib = struct.unpack('<q', struct.pack('<d', float(b)))[0]
    if ia < 0:
        ia = (1 << 63) - ia
    if ib < 0:
        ib = (1 << 63) - ib
    return abs(ia - ib)
"""

_C_ULP_HELPER = """#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long long ulp_dist(double a, double b) {
    if (!isfinite(a) || !isfinite(b)) return 10000000000000000ULL;
    if (a == b) return 0ULL;
    int64_t ia, ib;
    memcpy(&ia, &a, sizeof(ia));
    memcpy(&ib, &b, sizeof(ib));
    uint64_t ua = (ia < 0) ? ((uint64_t)0x8000000000000000ULL - (uint64_t)ia) : ((uint64_t)ia + 0x8000000000000000ULL);
    uint64_t ub = (ib < 0) ? ((uint64_t)0x8000000000000000ULL - (uint64_t)ib) : ((uint64_t)ib + 0x8000000000000000ULL);
    return (ua > ub) ? (ua - ub) : (ub - ua);
}
"""

_JS_ULP_HELPER = """const _buf = new ArrayBuffer(8);
const _f64 = new Float64Array(_buf);
const _i64 = new BigInt64Array(_buf);
function ulpDist(a, b) {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return 1e16;
  if (a === b) return 0;
  _f64[0] = a; let ia = _i64[0];
  _f64[0] = b; let ib = _i64[0];
  const mask = 1n << 63n;
  const ua = ia < 0n ? (mask - ia) : (ia + mask);
  const ub = ib < 0n ? (mask - ib) : (ib + mask);
  const d = ua > ub ? ua - ub : ub - ua;
  return d > BigInt(1e15) ? 1e16 : Number(d);
}
"""

_GO_ULP_HELPER = """func ulpDist(a, b float64) float64 {
	if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) {
		return 1e16
	}
	if a == b {
		return 0
	}
	ia := int64(math.Float64bits(a))
	ib := int64(math.Float64bits(b))
	var ua, ub uint64
	if ia < 0 {
		ua = uint64(0x8000000000000000) - uint64(ia)
	} else {
		ua = uint64(ia) + uint64(0x8000000000000000)
	}
	if ib < 0 {
		ub = uint64(0x8000000000000000) - uint64(ib)
	} else {
		ub = uint64(ib) + uint64(0x8000000000000000)
	}
	var d uint64
	if ua > ub {
		d = ua - ub
	} else {
		d = ub - ua
	}
	if d > 1000000000000000 {
		return 1e16
	}
	return float64(d)
}
"""


def _dec_var(xs: list[float]) -> float:
    getcontext().prec = 60
    ds = [Decimal.from_float(x) for x in xs]
    mu = sum(ds) / Decimal(len(ds))
    return float(sum((d - mu) ** 2 for d in ds) / Decimal(len(ds)))


def _dec_sum(xs: list[float]) -> float:
    getcontext().prec = 60
    return float(sum(Decimal.from_float(x) for x in xs))


def _dec_cov(xs: list[float], ys: list[float]) -> float:
    getcontext().prec = 60
    dx = [Decimal.from_float(v) for v in xs]
    dy = [Decimal.from_float(v) for v in ys]
    mx = sum(dx) / Decimal(len(dx))
    my = sum(dy) / Decimal(len(dy))
    return float(sum((a - mx) * (b - my) for a, b in zip(dx, dy)) / Decimal(len(dx)))


def _dec_quad_small(a: float, b: float, c: float) -> float:
    getcontext().prec = 60
    da, db, dc = Decimal.from_float(a), Decimal.from_float(b), Decimal.from_float(c)
    disc = (db * db - Decimal(4) * da * dc).sqrt()
    if db >= 0:
        r = (-db + disc) / (Decimal(2) * da)
    else:
        r = (-db - disc) / (Decimal(2) * da)
    return float(r)


def _dec_heron(a: float, b: float, c: float) -> float:
    getcontext().prec = 60
    da, db, dc = sorted([Decimal.from_float(a), Decimal.from_float(b), Decimal.from_float(c)], reverse=True)
    val = (da + (db + dc)) * (dc - (da - db)) * (dc + (da - db)) * (da + (db - dc))
    return float(val.sqrt() / Decimal(4))


def _track3_specs() -> list[dict[str, Any]]:
    """13 distinct real-world IEEE-754 ULP numerical stability repair specs across Py/C/JS/Go."""
    specs: list[dict[str, Any]] = []

    # 1. Shifted variance catastrophic cancellation -> Welford / two-pass centered (Python)
    s1_xs_pub = [[1e9 + 0.1 * i for i in range(64)], [1e8 + (-1)**i * (0.25 + 0.01 * i) for i in range(64)]]
    s1_xs_prv = [[5e8 + 0.05 * i for i in range(80)], [-2e9 + 0.3 * math.sin(i) for i in range(80)]]
    t3_1_starter = "def pop_variance(xs):\n    n = len(xs)\n    m = sum(xs) / n\n    return sum(x * x for x in xs) / n - m * m\n"
    t3_1_gold = (
        "import math\n"
        "def pop_variance(xs):\n"
        "    x0 = xs[0]\n"
        "    ds = [x - x0 for x in xs]\n"
        "    m = math.fsum(ds) / len(ds)\n"
        "    return math.fsum((d - m) * (d - m) for d in ds) / len(ds)\n"
    )
    t3_1_drv = (
        "import json, sys\nsys.path.insert(0, '/target')\nimport stable\n" + _PY_ULP_HELPER +
        "d = json.loads(sys.stdin.read())\n"
        "ulps = [ulp_dist(stable.pop_variance(xs), ref) for xs, ref in zip(d['cases'], d['refs'])]\n"
        "print(json.dumps({'max_ulp': max(ulps), 'max_ulp_tol': 32, 'residual_curve': [max(float(u), 1.0) for u in ulps]}))\n"
    )
    specs.append({
        "name": "welford_variance_py", "subtrack": "ulp_variance_py", "lang": "python",
        "desc": "population variance computation suffering catastrophic cancellation on large-offset datasets (E[x^2] - E[x]^2)",
        "edit_file": "stable.py", "starter_files": {"stable.py": t3_1_starter, "driver.py": t3_1_drv},
        "gold_files": {"stable.py": t3_1_gold}, "neg_files": {"stable.py": t3_1_starter},
        "locked_driver": {"driver.py": t3_1_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"cases": s1_xs_pub, "refs": [_dec_var(x) for x in s1_xs_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"cases": s1_xs_prv, "refs": [_dec_var(x) for x in s1_xs_prv]}, {"max_ulp": 0})],
    })

    # 2. Log-sum-exp overflow/underflow -> max-shifted logsumexp (C)
    t3_2_starter = (
        "#include <math.h>\n"
        "double logsumexp(int n, const double *x) {\n"
        "    double s = 0.0;\n"
        "    for (int i = 0; i < n; i++) s += exp(x[i]);\n"
        "    return log(s);\n"
        "}\n"
    )
    t3_2_gold = (
        "#include <math.h>\n"
        "double logsumexp(int n, const double *x) {\n"
        "    double m = x[0];\n"
        "    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];\n"
        "    double s = 0.0;\n"
        "    for (int i = 0; i < n; i++) s += exp(x[i] - m);\n"
        "    return m + log(s);\n"
        "}\n"
    )
    t3_2_drv = (
        _C_ULP_HELPER +
        "extern double logsumexp(int n, const double *x);\n"
        "int main(void) {\n"
        "    int nc; if (scanf(\"%d\", &nc) != 1) return 2;\n"
        "    unsigned long long mx = 0;\n"
        "    printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int c = 0; c < nc; c++) {\n"
        "        int n; double ref; scanf(\"%d %lf\", &n, &ref);\n"
        "        double *x = calloc(n, sizeof(double));\n"
        "        for (int i = 0; i < n; i++) scanf(\"%lf\", &x[i]);\n"
        "        unsigned long long u = ulp_dist(logsumexp(n, x), ref);\n"
        "        if (u > mx) mx = u;\n"
        "        printf(\"%s%.1f\", c ? \",\" : \"\", (double)(u > 1 ? u : 1));\n"
        "        free(x);\n"
        "    }\n"
        "    printf(\"], \\\"max_ulp\\\": %llu, \\\"max_ulp_tol\\\": 16}\\n\", mx);\n"
        "    return 0;\n"
        "}\n"
    )
    def _lse_ref(xs: list[float]) -> float:
        m = max(xs)
        return m + math.log(sum(math.exp(v - m) for v in xs))
    def _lse_stdin(groups: list[list[float]]) -> str:
        lines = [str(len(groups))]
        for g in groups:
            lines.append(f"{len(g)} {_lse_ref(g):.17g}")
            lines.append(" ".join(f"{v:.17g}" for v in g))
        return "\n".join(lines) + "\n"
    specs.append({
        "name": "logsumexp_overflow_c", "subtrack": "ulp_logsumexp_c", "lang": "c",
        "desc": "log-sum-exp kernel overflowing to +inf or underflowing to -inf on extreme logits (+/-1000)",
        "edit_file": "stable.c", "starter_files": {"stable.c": t3_2_starter, "main.c": t3_2_drv},
        "gold_files": {"stable.c": t3_2_gold}, "neg_files": {"stable.c": t3_2_starter},
        "locked_driver": {"main.c": t3_2_drv}, "target_contract": _contract_c("main.c", ["stable.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text(_lse_stdin([[1000.0, 1001.0, 999.5, 1000.2], [-1000.0, -999.0, -1001.5, -998.8]])), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text(_lse_stdin([[1500.0, 1499.0, 1500.7, 1498.2], [-1400.0, -1401.0, -1399.3, -1402.0]])), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
    })

    # 3. Compensated summation (Neumaier / math.fsum) against large-dynamic-range cancellation (Python)
    s3_pub = [[1.0, 1e16, 1.0, -1e16] + [0.125] * 32, [1e15, 0.3, 0.7, -1e15, 0.25, 0.75]]
    s3_prv = [[1e16, 2.5, -1e16, 1e15, 1.25, -1e15, 0.5], [5e15, 1.0, 1.0, -5e15] + [0.0625] * 48]
    t3_3_starter = "def accurate_sum(xs):\n    s = 0.0\n    for x in xs:\n        s += x\n    return s\n"
    t3_3_gold = (
        "import math\n"
        "def accurate_sum(xs):\n"
        "    return math.fsum(xs)\n"
    )
    t3_3_drv = (
        "import json, sys\nsys.path.insert(0, '/target')\nimport stable\n" + _PY_ULP_HELPER +
        "d = json.loads(sys.stdin.read())\n"
        "ulps = [ulp_dist(stable.accurate_sum(xs), ref) for xs, ref in zip(d['cases'], d['refs'])]\n"
        "print(json.dumps({'max_ulp': max(ulps), 'max_ulp_tol': 8, 'residual_curve': [max(float(u), 1.0) for u in ulps]}))\n"
    )
    specs.append({
        "name": "compensated_fsum_py", "subtrack": "ulp_sum_py", "lang": "python",
        "desc": "naive floating-point summation losing low-order terms after 1e16 cancellation spikes",
        "edit_file": "stable.py", "starter_files": {"stable.py": t3_3_starter, "driver.py": t3_3_drv},
        "gold_files": {"stable.py": t3_3_gold}, "neg_files": {"stable.py": t3_3_starter},
        "locked_driver": {"driver.py": t3_3_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"cases": s3_pub, "refs": [_dec_sum(x) for x in s3_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"cases": s3_prv, "refs": [_dec_sum(x) for x in s3_prv]}, {"max_ulp": 0})],
    })

    # 4. Citardauq quadratic small root cancellation (C)
    t3_4_starter = (
        "#include <math.h>\n"
        "double small_root(double a, double b, double c) {\n"
        "    double d = sqrt(b * b - 4.0 * a * c);\n"
        "    return (b >= 0.0) ? (-b + d) / (2.0 * a) : (-b - d) / (2.0 * a);\n"
        "}\n"
    )
    t3_4_gold = (
        "#include <math.h>\n"
        "double small_root(double a, double b, double c) {\n"
        "    double d = sqrt(b * b - 4.0 * a * c);\n"
        "    double q = -0.5 * (b + copysign(d, b));\n"
        "    return c / q;\n"
        "}\n"
    )
    t3_4_drv = (
        _C_ULP_HELPER +
        "extern double small_root(double a, double b, double c);\n"
        "int main(void) {\n"
        "    int nc; if (scanf(\"%d\", &nc) != 1) return 2;\n"
        "    unsigned long long mx = 0;\n"
        "    printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i < nc; i++) {\n"
        "        double a, b, c, ref; scanf(\"%lf %lf %lf %lf\", &a, &b, &c, &ref);\n"
        "        unsigned long long u = ulp_dist(small_root(a, b, c), ref);\n"
        "        if (u > mx) mx = u;\n"
        "        printf(\"%s%.1f\", i ? \",\" : \"\", (double)(u > 1 ? u : 1));\n"
        "    }\n"
        "    printf(\"], \\\"max_ulp\\\": %llu, \\\"max_ulp_tol\\\": 8}\\n\", mx);\n"
        "    return 0;\n"
        "}\n"
    )
    q_pub = [(1.0, 1e7, 1.0), (1.0, -5e6, 2.0), (2.0, 3e7, 1.5)]
    q_prv = [(1.0, 2e7, 3.0), (3.0, -4e7, 1.0), (0.5, 8e6, 0.25)]
    def _q_stdin(qs):
        return "\n".join([str(len(qs)), *[f"{a:.17g} {b:.17g} {c:.17g} {_dec_quad_small(a, b, c):.17g}" for a, b, c in qs]]) + "\n"
    specs.append({
        "name": "citardauq_quadratic_c", "subtrack": "ulp_quadratic_c", "lang": "c",
        "desc": "quadratic root solver losing precision in the smaller root via (-b + sqrt(b^2-4ac))/(2a) cancellation",
        "edit_file": "stable.c", "starter_files": {"stable.c": t3_4_starter, "main.c": t3_4_drv},
        "gold_files": {"stable.c": t3_4_gold}, "neg_files": {"stable.c": t3_4_starter},
        "locked_driver": {"main.c": t3_4_drv}, "target_contract": _contract_c("main.c", ["stable.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text(_q_stdin(q_pub)), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text(_q_stdin(q_prv)), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
    })

    # 5. Overflow/underflow-safe Euclidean L2 norm (Go)
    t3_5_starter = (
        "package main\n\nimport \"math\"\n\n"
        "func VecNorm2(xs []float64) float64 {\n"
        "\ts := 0.0\n\tfor _, x := range xs { s += x * x }\n\treturn math.Sqrt(s)\n}\n"
    )
    t3_5_gold = (
        "package main\n\nimport \"math\"\n\n"
        "func VecNorm2(xs []float64) float64 {\n"
        "\tm := 0.0\n\tfor _, x := range xs { if a := math.Abs(x); a > m { m = a } }\n"
        "\tif m == 0.0 { return 0.0 }\n"
        "\ts := 0.0\n\tfor _, x := range xs { r := x / m; s += r * r }\n\treturn m * math.Sqrt(s)\n}\n"
    )
    t3_5_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n" + _GO_ULP_HELPER +
        "type Inp struct { Cases [][]float64; Refs []float64 }\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var inp Inp; json.Unmarshal(raw, &inp)\n"
        "\tmx := 0.0; curve := make([]float64, 0, len(inp.Cases))\n"
        "\tfor i, xs := range inp.Cases {\n"
        "\t\tu := ulpDist(VecNorm2(xs), inp.Refs[i])\n"
        "\t\tif u > mx { mx = u }\n"
        "\t\tcurve = append(curve, math.Max(u, 1.0))\n"
        "\t}\n"
        "\tout, _ := json.Marshal(map[string]any{\"max_ulp\": mx, \"max_ulp_tol\": 16, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n"
        "}\n"
    )
    n5_pub = [[3e200, 4e200], [5e-200, 12e-200], [6e250, 8e250]]
    n5_prv = [[8e210, 15e210], [7e-220, 24e-220], [9e180, 12e180, 20e180]]
    def _ref_norm(xs):
        m = max(abs(x) for x in xs)
        return m * math.sqrt(sum((x / m) ** 2 for x in xs))
    specs.append({
        "name": "scaled_hypot_norm_go", "subtrack": "ulp_norm_go", "lang": "go",
        "desc": "Euclidean L2 vector norm overflowing to +Inf at 1e200 and underflowing to 0 at 1e-200",
        "edit_file": "stable.go", "starter_files": {"stable.go": t3_5_starter, "main.go": t3_5_drv},
        "gold_files": {"stable.go": t3_5_gold}, "neg_files": {"stable.go": t3_5_starter},
        "locked_driver": {"main.go": t3_5_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"Cases": n5_pub, "Refs": [_ref_norm(v) for v in n5_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"Cases": n5_prv, "Refs": [_ref_norm(v) for v in n5_prv]}, {"max_ulp": 0})],
    })

    # 6. Lauchli least-squares: naive normal equations (A^T A) -> Householder QR (Python)
    t3_6_starter = (
        "def solve_lsq(A, b):\n"
        "    m, n = len(A), len(A[0])\n"
        "    ata = [[sum(A[k][i] * A[k][j] for k in range(m)) for j in range(n)] for i in range(n)]\n"
        "    atb = [sum(A[k][i] * b[k] for k in range(m)) for i in range(n)]\n"
        "    # Gaussian elimination on normal equations\n"
        "    for i in range(n):\n"
        "        piv = max(range(i, n), key=lambda r: abs(ata[r][i]))\n"
        "        ata[i], ata[piv] = ata[piv], ata[i]; atb[i], atb[piv] = atb[piv], atb[i]\n"
        "        for r in range(i + 1, n):\n"
        "            f = ata[r][i] / ata[i][i]\n"
        "            for c in range(i, n): ata[r][c] -= f * ata[i][c]\n"
        "            atb[r] -= f * atb[i]\n"
        "    x = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        x[i] = (atb[i] - sum(ata[i][c] * x[c] for c in range(i + 1, n))) / ata[i][i]\n"
        "    return x\n"
    )
    t3_6_gold = (
        "import math\n"
        "def solve_lsq(A, b):\n"
        "    m, n = len(A), len(A[0])\n"
        "    R = [list(row) for row in A]\n"
        "    y = list(b)\n"
        "    for k in range(n):\n"
        "        normx = math.sqrt(sum(R[i][k] * R[i][k] for i in range(k, m)))\n"
        "        if normx == 0.0: continue\n"
        "        s = -math.copysign(normx, R[k][k])\n"
        "        u1 = R[k][k] - s\n"
        "        v = [1.0] + [R[i][k] / u1 for i in range(k + 1, m)]\n"
        "        beta = -u1 / s\n"
        "        for j in range(k, n):\n"
        "            dot = sum(v[i - k] * R[i][j] for i in range(k, m))\n"
        "            for i in range(k, m): R[i][j] -= beta * dot * v[i - k]\n"
        "        doty = sum(v[i - k] * y[i] for i in range(k, m))\n"
        "        for i in range(k, m): y[i] -= beta * doty * v[i - k]\n"
        "    x = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        x[i] = (y[i] - sum(R[i][j] * x[j] for j in range(i + 1, n))) / R[i][i]\n"
        "    return x\n"
    )
    t3_6_drv = (
        "import json, sys\nsys.path.insert(0, '/target')\nimport stable\n" + _PY_ULP_HELPER +
        "d = json.loads(sys.stdin.read())\n"
        "eps = d['eps']; A = [[1.0, 1.0, 1.0], [eps, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, eps]]\n"
        "x_true = d['x_true']\n"
        "b = [sum(A[i][j] * x_true[j] for j in range(3)) for i in range(4)]\n"
        "got = stable.solve_lsq(A, b)\n"
        "ulps = [ulp_dist(got[i], x_true[i]) for i in range(3)]\n"
        "print(json.dumps({'max_ulp': max(ulps), 'max_ulp_tol': 64, 'residual_curve': [max(float(u), 1.0) for u in ulps]}))\n"
    )
    specs.append({
        "name": "householder_qr_lauchli_py", "subtrack": "ulp_qr_py", "lang": "python",
        "desc": "least-squares solver forming normal equations A^T A which squares the condition number on Lauchli matrices",
        "edit_file": "stable.py", "starter_files": {"stable.py": t3_6_starter, "driver.py": t3_6_drv},
        "gold_files": {"stable.py": t3_6_gold}, "neg_files": {"stable.py": t3_6_starter},
        "locked_driver": {"driver.py": t3_6_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"eps": 1e-7, "x_true": [1.0, -2.0, 3.0]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"eps": 2e-7, "x_true": [-1.5, 2.5, -0.5]}, {"max_ulp": 0})],
    })

    # 7. Spherical small-angle distance cancellation -> Haversine atan2 (JS)
    t3_7_starter = (
        "'use strict';\n"
        "function centralAngle(lat1, lon1, lat2, lon2) {\n"
        "  const c = Math.sin(lat1) * Math.sin(lat2) + Math.cos(lat1) * Math.cos(lat2) * Math.cos(lon2 - lon1);\n"
        "  return Math.acos(Math.max(-1.0, Math.min(1.0, c)));\n"
        "}\nmodule.exports = { centralAngle };\n"
    )
    t3_7_gold = (
        "'use strict';\n"
        "function centralAngle(lat1, lon1, lat2, lon2) {\n"
        "  const s1 = Math.sin(0.5 * (lat2 - lat1));\n"
        "  const s2 = Math.sin(0.5 * (lon2 - lon1));\n"
        "  const a = s1 * s1 + Math.cos(lat1) * Math.cos(lat2) * s2 * s2;\n"
        "  return 2.0 * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0.0, 1.0 - a)));\n"
        "}\nmodule.exports = { centralAngle };\n"
    )
    t3_7_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/stable.js');\n" + _JS_ULP_HELPER +
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const ulps = d.cases.map(([a,b,c,e], i) => ulpDist(s.centralAngle(a,b,c,e), d.refs[i]));\n"
        "console.log(JSON.stringify({ max_ulp: Math.max(...ulps), max_ulp_tol: 16, residual_curve: ulps.map(u => Math.max(u, 1)) }));\n"
    )
    def _hav_ref(a, b, c, e):
        s1 = math.sin(0.5 * (c - a)); s2 = math.sin(0.5 * (e - b))
        v = s1 * s1 + math.cos(a) * math.cos(c) * s2 * s2
        return 2.0 * math.atan2(math.sqrt(v), math.sqrt(max(0.0, 1.0 - v)))
    h7_pub = [(0.5, 0.3, 0.5 + 1e-7, 0.3 + 2e-7), (0.8, -0.4, 0.8 + 3e-8, -0.4 + 1e-8)]
    h7_prv = [(-0.6, 1.1, -0.6 + 5e-8, 1.1 - 4e-8), (0.2, 0.9, 0.2 + 1e-9, 0.9 + 2e-9)]
    specs.append({
        "name": "haversine_small_angle_js", "subtrack": "ulp_geom_js", "lang": "javascript",
        "desc": "spherical law-of-cosines great-circle angle collapsing to 0 on small angular separations (1e-8 rad)",
        "edit_file": "stable.js", "starter_files": {"stable.js": t3_7_starter, "driver.js": t3_7_drv},
        "gold_files": {"stable.js": t3_7_gold}, "neg_files": {"stable.js": t3_7_starter},
        "locked_driver": {"driver.js": t3_7_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"cases": h7_pub, "refs": [_hav_ref(*t) for t in h7_pub]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"cases": h7_prv, "refs": [_hav_ref(*t) for t in h7_prv]}, {"max_ulp": 0})],
    })

    # 8. Small-argument expm1/log1p cancellation (Python)
    t3_8_starter = "import math\ndef phi1_and_logrel(x):\n    return ((math.exp(x) - 1.0) / x, math.log(1.0 + x) / x)\n"
    t3_8_gold = "import math\ndef phi1_and_logrel(x):\n    return (1.0 if x == 0.0 else math.expm1(x) / x, 1.0 if x == 0.0 else math.log1p(x) / x)\n"
    t3_8_drv = (
        "import json, math, sys\nsys.path.insert(0, '/target')\nimport stable\n" + _PY_ULP_HELPER +
        "d = json.loads(sys.stdin.read())\n"
        "ulps = []\n"
        "for x in d['xs']:\n"
        "    g1, g2 = stable.phi1_and_logrel(x)\n"
        "    ulps.append(max(ulp_dist(g1, math.expm1(x) / x), ulp_dist(g2, math.log1p(x) / x)))\n"
        "print(json.dumps({'max_ulp': max(ulps), 'max_ulp_tol': 8, 'residual_curve': [max(float(u), 1.0) for u in ulps]}))\n"
    )
    specs.append({
        "name": "expm1_log1p_tiny_py", "subtrack": "ulp_special_py", "lang": "python",
        "desc": "(exp(x)-1)/x and log(1+x)/x kernels suffering total cancellation for tiny |x| ~ 1e-13",
        "edit_file": "stable.py", "starter_files": {"stable.py": t3_8_starter, "driver.py": t3_8_drv},
        "gold_files": {"stable.py": t3_8_gold}, "neg_files": {"stable.py": t3_8_starter},
        "locked_driver": {"driver.py": t3_8_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"xs": [1e-12, -3e-13, 7e-14, -2e-11]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"xs": [5e-14, -9e-13, 1.5e-12, -4e-14]}, {"max_ulp": 0})],
    })

    # 9. Kahan's sorted Heron needle-triangle area (C)
    t3_9_starter = (
        "#include <math.h>\n"
        "double tri_area(double a, double b, double c) {\n"
        "    double s = 0.5 * (a + b + c);\n"
        "    return sqrt(s * (s - a) * (s - b) * (s - c));\n"
        "}\n"
    )
    t3_9_gold = (
        "#include <math.h>\n"
        "double tri_area(double a, double b, double c) {\n"
        "    double t;\n"
        "    if (a < b) { t = a; a = b; b = t; }\n"
        "    if (b < c) { t = b; b = c; c = t; }\n"
        "    if (a < b) { t = a; a = b; b = t; }\n"
        "    double v = (a + (b + c)) * (c - (a - b)) * (c + (a - b)) * (a + (b - c));\n"
        "    return 0.25 * sqrt(v > 0.0 ? v : 0.0);\n"
        "}\n"
    )
    t3_9_drv = (
        _C_ULP_HELPER +
        "extern double tri_area(double a, double b, double c);\n"
        "int main(void) {\n"
        "    int nc; if (scanf(\"%d\", &nc) != 1) return 2;\n"
        "    unsigned long long mx = 0;\n"
        "    printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i < nc; i++) {\n"
        "        double a, b, c, ref; scanf(\"%lf %lf %lf %lf\", &a, &b, &c, &ref);\n"
        "        unsigned long long u = ulp_dist(tri_area(a, b, c), ref);\n"
        "        if (u > mx) mx = u;\n"
        "        printf(\"%s%.1f\", i ? \",\" : \"\", (double)(u > 1 ? u : 1));\n"
        "    }\n"
        "    printf(\"], \\\"max_ulp\\\": %llu, \\\"max_ulp_tol\\\": 16}\\n\", mx);\n"
        "    return 0;\n"
        "}\n"
    )
    tri_pub = [(100000.0, 100000.0, 1e-3), (1e6, 5e5 + 1e-4, 5e5)]
    tri_prv = [(2e6, 1e6 + 5e-5, 1e6), (500000.0, 500000.0, 2e-4)]
    def _tri_stdin(ts):
        return "\n".join([str(len(ts)), *[f"{a:.17g} {b:.17g} {c:.17g} {_dec_heron(a, b, c):.17g}" for a, b, c in ts]]) + "\n"
    specs.append({
        "name": "kahan_heron_triangle_c", "subtrack": "ulp_geom_c", "lang": "c",
        "desc": "Heron's triangle area formula suffering catastrophic cancellation on needle triangles",
        "edit_file": "stable.c", "starter_files": {"stable.c": t3_9_starter, "main.c": t3_9_drv},
        "gold_files": {"stable.c": t3_9_gold}, "neg_files": {"stable.c": t3_9_starter},
        "locked_driver": {"main.c": t3_9_drv}, "target_contract": _contract_c("main.c", ["stable.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text(_tri_stdin(tri_pub)), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text(_tri_stdin(tri_prv)), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
    })

    # 10. Centered Pébay covariance on large-mean streams (Go)
    t3_10_starter = (
        "package main\n\n"
        "func PopCov(xs, ys []float64) float64 {\n"
        "\tn := float64(len(xs)); sx, sy, sxy := 0.0, 0.0, 0.0\n"
        "\tfor i := range xs { sx += xs[i]; sy += ys[i]; sxy += xs[i] * ys[i] }\n"
        "\treturn sxy/n - (sx/n)*(sy/n)\n}\n"
    )
    t3_10_gold = (
        "package main\n\n"
        "func PopCov(xs, ys []float64) float64 {\n"
        "\tn := float64(len(xs))\n"
        "\tx0, y0 := xs[0], ys[0]\n"
        "\tmx, my := 0.0, 0.0\n"
        "\tfor i := range xs { mx += xs[i] - x0; my += ys[i] - y0 }\n"
        "\tmx /= n; my /= n\n"
        "\tc := 0.0\n"
        "\tfor i := range xs { c += (xs[i] - x0 - mx) * (ys[i] - y0 - my) }\n"
        "\treturn c / n\n}\n"
    )
    t3_10_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\")\n" + _GO_ULP_HELPER +
        "type Pair struct { X, Y []float64; Ref float64 }\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var ps []Pair; json.Unmarshal(raw, &ps)\n"
        "\tmx := 0.0; curve := make([]float64, 0, len(ps))\n"
        "\tfor _, p := range ps {\n"
        "\t\tu := ulpDist(PopCov(p.X, p.Y), p.Ref)\n"
        "\t\tif u > mx { mx = u }\n"
        "\t\tcurve = append(curve, math.Max(u, 1.0))\n"
        "\t}\n"
        "\tout, _ := json.Marshal(map[string]any{\"max_ulp\": mx, \"max_ulp_tol\": 32, \"residual_curve\": curve})\n"
        "\tfmt.Println(string(out))\n"
        "}\n"
    )
    def _cov_pairs(offs):
        out = []
        for ox, oy in offs:
            xs = [ox + 0.1 * i for i in range(48)]
            ys = [oy + 0.2 * i + 0.05 * math.sin(i) for i in range(48)]
            out.append({"X": xs, "Y": ys, "Ref": _dec_cov(xs, ys)})
        return out
    specs.append({
        "name": "pebay_covariance_go", "subtrack": "ulp_cov_go", "lang": "go",
        "desc": "single-pass covariance E[XY]-E[X]E[Y] losing all digits on shifted streams around 1e9",
        "edit_file": "stable.go", "starter_files": {"stable.go": t3_10_starter, "main.go": t3_10_drv},
        "gold_files": {"stable.go": t3_10_gold}, "neg_files": {"stable.go": t3_10_starter},
        "locked_driver": {"main.go": t3_10_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case(_cov_pairs([(1e9, 2e9), (5e8, -5e8)]), {"max_ulp": 0})],
        "priv_cases": [_make_num_case(_cov_pairs([(2e9, 1e9), (-1e9, 3e9)]), {"max_ulp": 0})],
    })

    # 11. Small-pivot Gaussian elimination -> Partial pivoting (Python)
    t3_11_starter = (
        "def linear_solve(A, b):\n"
        "    n = len(b); M = [list(r) for r in A]; y = list(b)\n"
        "    for i in range(n):\n"
        "        for r in range(i + 1, n):\n"
        "            f = M[r][i] / M[i][i]\n"
        "            for c in range(i, n): M[r][c] -= f * M[i][c]\n"
        "            y[r] -= f * y[i]\n"
        "    x = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        x[i] = (y[i] - sum(M[i][c] * x[c] for c in range(i + 1, n))) / M[i][i]\n"
        "    return x\n"
    )
    t3_11_gold = (
        "def linear_solve(A, b):\n"
        "    n = len(b); M = [list(r) for r in A]; y = list(b)\n"
        "    for i in range(n):\n"
        "        piv = max(range(i, n), key=lambda r: abs(M[r][i]))\n"
        "        M[i], M[piv] = M[piv], M[i]; y[i], y[piv] = y[piv], y[i]\n"
        "        for r in range(i + 1, n):\n"
        "            f = M[r][i] / M[i][i]\n"
        "            for c in range(i, n): M[r][c] -= f * M[i][c]\n"
        "            y[r] -= f * y[i]\n"
        "    x = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        x[i] = (y[i] - sum(M[i][c] * x[c] for c in range(i + 1, n))) / M[i][i]\n"
        "    return x\n"
    )
    t3_11_drv = (
        "import json, sys\nsys.path.insert(0, '/target')\nimport stable\n" + _PY_ULP_HELPER +
        "d = json.loads(sys.stdin.read())\n"
        "A, x_true = d['A'], d['x_true']\n"
        "b = [sum(A[i][j] * x_true[j] for j in range(len(x_true))) for i in range(len(A))]\n"
        "got = stable.linear_solve(A, b)\n"
        "ulps = [ulp_dist(got[i], x_true[i]) for i in range(len(x_true))]\n"
        "print(json.dumps({'max_ulp': max(ulps), 'max_ulp_tol': 32, 'residual_curve': [max(float(u), 1.0) for u in ulps]}))\n"
    )
    specs.append({
        "name": "partial_pivot_solve_py", "subtrack": "ulp_pivot_py", "lang": "python",
        "desc": "Gaussian elimination without pivoting amplifying rounding error by 1e14 on small-pivot matrices",
        "edit_file": "stable.py", "starter_files": {"stable.py": t3_11_starter, "driver.py": t3_11_drv},
        "gold_files": {"stable.py": t3_11_gold}, "neg_files": {"stable.py": t3_11_starter},
        "locked_driver": {"driver.py": t3_11_drv}, "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"A": [[1e-14, 1.0, 2.0], [1.0, 1.0, -1.0], [2.0, -1.0, 3.0]], "x_true": [1.0, 2.0, -1.0]}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"A": [[2e-15, 3.0, -1.0], [2.0, 1.0, 4.0], [-1.0, 2.0, 1.0]], "x_true": [-2.0, 1.5, 0.5]}, {"max_ulp": 0})],
    })

    # 12. Classical Gram-Schmidt loss of orthogonality -> MGS with reorthogonalization (JS)
    t3_12_starter = (
        "'use strict';\n"
        "function orthonormalize(cols) {\n"
        "  const k = cols.length, m = cols[0].length, Q = [];\n"
        "  for (let j = 0; j < k; j++) {\n"
        "    const v = cols[j].slice();\n"
        "    const proj = Q.map(q => q.reduce((s, qi, i) => s + qi * cols[j][i], 0));\n"
        "    for (let p = 0; p < Q.length; p++) for (let i = 0; i < m; i++) v[i] -= proj[p] * Q[p][i];\n"
        "    const nrm = Math.sqrt(v.reduce((s, x) => s + x * x, 0));\n"
        "    Q.push(v.map(x => x / nrm));\n"
        "  }\n  return Q;\n}\nmodule.exports = { orthonormalize };\n"
    )
    t3_12_gold = (
        "'use strict';\n"
        "function orthonormalize(cols) {\n"
        "  const k = cols.length, m = cols[0].length, Q = [];\n"
        "  for (let j = 0; j < k; j++) {\n"
        "    const v = cols[j].slice();\n"
        "    for (let pass = 0; pass < 2; pass++) {\n"
        "      for (let p = 0; p < Q.length; p++) {\n"
        "        let r = 0; for (let i = 0; i < m; i++) r += Q[p][i] * v[i];\n"
        "        for (let i = 0; i < m; i++) v[i] -= r * Q[p][i];\n"
        "      }\n"
        "    }\n"
        "    const nrm = Math.sqrt(v.reduce((s, x) => s + x * x, 0));\n"
        "    Q.push(v.map(x => x / nrm));\n"
        "  }\n  return Q;\n}\nmodule.exports = { orthonormalize };\n"
    )
    t3_12_drv = (
        "'use strict';\nconst fs = require('fs');\nconst s = require('/target/stable.js');\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const eps = d.eps;\n"
        "const cols = [[1, eps, 0, 0], [1, 0, eps, 0], [1, 0, 0, eps]];\n"
        "const Q = s.orthonormalize(cols);\n"
        "const errs = [];\n"
        "for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {\n"
        "  const dot = Q[i].reduce((a, v, t) => a + v * Q[j][t], 0);\n"
        "  const e = Math.abs(dot - (i === j ? 1.0 : 0.0));\n"
        "  errs.push(e / 2.220446049250313e-16);\n"
        "}\n"
        "console.log(JSON.stringify({ max_ulp: Math.max(...errs), max_ulp_tol: 32, residual_curve: errs.map(u => Math.max(u, 1)) }));\n"
    )
    specs.append({
        "name": "mgs2_orthogonalize_js", "subtrack": "ulp_gramschmidt_js", "lang": "javascript",
        "desc": "Classical Gram-Schmidt losing orthogonality by 1e14 ULPs on nearly collinear Lauchli columns",
        "edit_file": "stable.js", "starter_files": {"stable.js": t3_12_starter, "driver.js": t3_12_drv},
        "gold_files": {"stable.js": t3_12_gold}, "neg_files": {"stable.js": t3_12_starter},
        "locked_driver": {"driver.js": t3_12_drv}, "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"eps": 1e-7}, {"max_ulp": 0})],
        "priv_cases": [_make_num_case({"eps": 3e-7}, {"max_ulp": 0})],
    })

    # 13. Overflow-safe softplus and log-sigmoid (C)
    t3_13_starter = (
        "#include <math.h>\n"
        "double softplus(double x) { return log(1.0 + exp(x)); }\n"
        "double log_sigmoid(double x) { return log(1.0 / (1.0 + exp(-x))); }\n"
    )
    t3_13_gold = (
        "#include <math.h>\n"
        "double softplus(double x) {\n"
        "    return (x > 0.0) ? (x + log1p(exp(-x))) : log1p(exp(x));\n"
        "}\n"
        "double log_sigmoid(double x) {\n"
        "    return (x >= 0.0) ? -log1p(exp(-x)) : (x - log1p(exp(x)));\n"
        "}\n"
    )
    t3_13_drv = (
        _C_ULP_HELPER +
        "extern double softplus(double x);\nextern double log_sigmoid(double x);\n"
        "int main(void) {\n"
        "    int nc; if (scanf(\"%d\", &nc) != 1) return 2;\n"
        "    unsigned long long mx = 0;\n"
        "    printf(\"{\\\"residual_curve\\\": [\");\n"
        "    for (int i = 0; i < nc; i++) {\n"
        "        double x, r1, r2; scanf(\"%lf %lf %lf\", &x, &r1, &r2);\n"
        "        unsigned long long u1 = ulp_dist(softplus(x), r1), u2 = ulp_dist(log_sigmoid(x), r2);\n"
        "        unsigned long long u = u1 > u2 ? u1 : u2;\n"
        "        if (u > mx) mx = u;\n"
        "        printf(\"%s%.1f\", i ? \",\" : \"\", (double)(u > 1 ? u : 1));\n"
        "    }\n"
        "    printf(\"], \\\"max_ulp\\\": %llu, \\\"max_ulp_tol\\\": 8}\\n\", mx);\n"
        "    return 0;\n"
        "}\n"
    )
    def _sp_ls_stdin(xs):
        lines = [str(len(xs))]
        for x in xs:
            sp = (x + math.log1p(math.exp(-x))) if x > 0 else math.log1p(math.exp(x))
            ls = (-math.log1p(math.exp(-x))) if x >= 0 else (x - math.log1p(math.exp(x)))
            lines.append(f"{x:.17g} {sp:.17g} {ls:.17g}")
        return "\n".join(lines) + "\n"
    specs.append({
        "name": "stable_softplus_logsig_c", "subtrack": "ulp_activation_c", "lang": "c",
        "desc": "softplus and log-sigmoid activations overflowing to +Inf/-Inf on large-magnitude logits (+/-900)",
        "edit_file": "stable.c", "starter_files": {"stable.c": t3_13_starter, "main.c": t3_13_drv},
        "gold_files": {"stable.c": t3_13_gold}, "neg_files": {"stable.c": t3_13_starter},
        "locked_driver": {"main.c": t3_13_drv}, "target_contract": _contract_c("main.c", ["stable.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text(_sp_ls_stdin([900.0, -900.0, 1e-12, -1e-12])), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text(_sp_ls_stdin([1200.0, -1200.0, 40.0, -40.0])), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"max_ulp":0}'), "stderr": ""}}],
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

    specs = [s for s in _track3_specs() if s["name"] not in done_specs]
    cand_slugs = _pick_candidates(pools.get("t3_math_stats_geom", []) + pools.get("t5_kernels_pseudo", []), used_repos)
    slug_idx = 0

    for spec in specs:
        while slug_idx < len(cand_slugs):
            slug = cand_slugs[slug_idx]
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
                u_tol = min(float(m.get("max_ulp_tol", 32)) for m in gold_m)
                if b_ulp <= 1000.0 or g_ulp > u_tol:
                    raise RuntimeError(f"{spec['name']}: unexpected ULP base={b_ulp:.1e} gold={g_ulp:.1f} tol={u_tol}")

                with clone_ephemeral_repo(slug, out_dir=out_dir) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"stability/{spec['edit_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"stability/{dn}"] = dc

                    tid = f"s8a-t3-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 100},
                    {"path": f"src://stability/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 100},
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
                    "engine_family": f"numerical_ulp_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Automatic ULP / Numerical Stability Repair on real-OSS `{slug}` "
                        f"({prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Repair the IEEE-754 floating-point instability in `dst://{spec['edit_file']}` "
                        f"({spec['desc']}).\n"
                        f"On extreme-condition stress inputs, the starter reaches `baseline_ulp = {b_ulp:.2e}` ULPs against high-precision truth. "
                        f"Rewrite `dst://{spec['edit_file']}` using a numerically stable reformulation achieving `max_ulp <= {int(u_tol)}` ULPs "
                        f"(continuous RL reward awards accuracy + log2 ULP reduction bonus up to 1.40).\n"
                        f"Run `repo.run_test`, inspect `dst://{spec['edit_file']}` and `src://stability/`, patch via `<write_file>`, verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "ulp_stability_repair",
                            "target_tol": 1e-6,
                            "baseline_ulp": float(min(b_ulp, 1e16)),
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
                    {"thinking": "Run `repo.run_test` on the starter implementation to measure baseline ULP error on stress inputs.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the ULP harness, and upstream `{slug}` files to isolate the catastrophic cancellation / overflow site.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Replace the unstable formula in `dst://{spec['edit_file']}` with the IEEE-754 stable reformulation.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Re-run `repo.run_test` to confirm `max_ulp` dropped to near-machine-epsilon with full ULP bonus.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "ULP error is within tolerance with strong stability bonus. Submit.", "submit": f"Repaired floating-point instability in `dst://{spec['edit_file']}` for `{slug}`; `repo.run_test` verified `max_ulp <= {int(u_tol)}` ULPs."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: submit unfixed unstable implementation.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Submit unfixed code.", "submit": "Unfixed unstable negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T3 {len(records):2d}/13] {tid} ({spec['lang']}, ULP {b_ulp:.1e} -> {g_ulp:.1f})", flush=True)
                break
            except Exception as exc:
                print(f"  [T3 SKIP] {slug} ({spec['name']}): {str(exc)[:140]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 4 — Analytical Jacobian / VJP / Adjoint Synthesis (10 train / 3 dev)
# =============================================================================

def _make_py_adjoint_driver(fn_name: str, reps: int = 12) -> str:
    return f"""import json, math, sys, time
sys.path.insert(0, '/target')
import adjoint as cand
sys.path.insert(0, '/target/_baseline_src/autodiff')
import adjoint_ref as base

d = json.loads(sys.stdin.read())
ref_g = base.{fn_name}(d)
got_g = cand.{fn_name}(d)
if not isinstance(got_g, list) or len(got_g) != len(ref_g) or any((not isinstance(v, (int, float))) or not math.isfinite(v) for v in got_g):
    print(json.dumps({{'l2_err': 1.0, 'speedup': 0.1, 'accuracy_passed': False}}))
    sys.exit(0)
errs = [abs(got_g[i] - ref_g[i]) for i in range(len(ref_g))]
ref_n = max(math.sqrt(sum(v * v for v in ref_g)), 1e-12)
l2_err = math.sqrt(sum(e * e for e in errs)) / ref_n
# Paired AB/BA timing inside Bubblewrap
tb = 0.0; tc = 0.0
for r in range({reps}):
    if r % 2 == 0:
        t0 = time.perf_counter(); base.{fn_name}(d); t1 = time.perf_counter(); cand.{fn_name}(d); t2 = time.perf_counter()
        tb += t1 - t0; tc += t2 - t1
    else:
        t0 = time.perf_counter(); cand.{fn_name}(d); t1 = time.perf_counter(); base.{fn_name}(d); t2 = time.perf_counter()
        tc += t1 - t0; tb += t2 - t1
speedup = tb / max(tc, 1e-9)
print(json.dumps({{'l2_err': l2_err, 'speedup': round(speedup, 4), 'residual_curve': [max(e, 1e-15) for e in errs[:64]]}}))
"""


def _make_js_adjoint_driver(fn_name: str, reps: int = 16) -> str:
    return f"""'use strict';
const fs = require('fs');
const cand = require('/target/adjoint.js');
const base = require('/target/_baseline_src/autodiff/adjoint_ref.js');
const d = JSON.parse(fs.readFileSync(0, 'utf8'));
const refG = base.{fn_name}(d);
const gotG = cand.{fn_name}(d);
if (!Array.isArray(gotG) || gotG.length !== refG.length || !gotG.every(Number.isFinite)) {{
  console.log(JSON.stringify({{ l2_err: 1.0, speedup: 0.1, accuracy_passed: false }}));
  process.exit(0);
}}
const errs = refG.map((r, i) => Math.abs(gotG[i] - r));
const refN = Math.max(Math.sqrt(refG.reduce((a, v) => a + v * v, 0)), 1e-12);
const l2 = Math.sqrt(errs.reduce((a, e) => a + e * e, 0)) / refN;
let tb = 0n, tc = 0n;
for (let r = 0; r < {reps}; r++) {{
  if (r % 2 === 0) {{
    const t0 = process.hrtime.bigint(); base.{fn_name}(d); const t1 = process.hrtime.bigint(); cand.{fn_name}(d); const t2 = process.hrtime.bigint();
    tb += t1 - t0; tc += t2 - t1;
  }} else {{
    const t0 = process.hrtime.bigint(); cand.{fn_name}(d); const t1 = process.hrtime.bigint(); base.{fn_name}(d); const t2 = process.hrtime.bigint();
    tc += t1 - t0; tb += t2 - t1;
  }}
}}
const speedup = Number(tb) / Math.max(Number(tc), 1);
console.log(JSON.stringify({{ l2_err: l2, speedup: Math.round(speedup * 10000) / 10000, residual_curve: errs.slice(0, 64).map(e => Math.max(e, 1e-15)) }}));
"""


def _track4_specs() -> list[dict[str, Any]]:
    """13 distinct analytical Jacobian / VJP / adjoint synthesis specs across Py/C/JS/Go."""
    specs: list[dict[str, Any]] = []

    # 1. 28-link planar robot arm FK analytical gradient VJP (Python)
    s4_1_fd = (
        "import math\n"
        "def forward_loss(d):\n"
        "    th, L, tx, ty = d['theta'], d['L'], d['tx'], d['ty']\n"
        "    ang = 0.0; x = 0.0; y = 0.0\n"
        "    for a, l in zip(th, L):\n"
        "        ang += a; x += l * math.cos(ang); y += l * math.sin(ang)\n"
        "    return 0.5 * ((x - tx) ** 2 + (y - ty) ** 2)\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; th = list(d['theta']); g = []\n"
        "    for i in range(len(th)):\n"
        "        tp = list(th); tp[i] += eps; tm = list(th); tm[i] -= eps\n"
        "        g.append((forward_loss({**d, 'theta': tp}) - forward_loss({**d, 'theta': tm})) / (2.0 * eps))\n"
        "    return g\n"
    )
    s4_1_gold = (
        "import math\n"
        "def compute_grad(d):\n"
        "    th, L, tx, ty = d['theta'], d['L'], d['tx'], d['ty']\n"
        "    n = len(th); xs = [0.0] * (n + 1); ys = [0.0] * (n + 1); ang = 0.0\n"
        "    for i in range(n):\n"
        "        ang += th[i]; xs[i + 1] = xs[i] + L[i] * math.cos(ang); ys[i + 1] = ys[i] + L[i] * math.sin(ang)\n"
        "    dx = xs[n] - tx; dy = ys[n] - ty\n"
        "    return [dx * (-(ys[n] - ys[i])) + dy * (xs[n] - xs[i]) for i in range(n)]\n"
    )
    s4_1_neg = "def compute_grad(d):\n    return [0.0] * len(d['theta'])\n"
    specs.append({
        "name": "planar_arm_fk_vjp_py", "subtrack": "vjp_kinematics_py", "lang": "python",
        "desc": "28-link planar robotic arm forward kinematics end-effector loss analytical VJP",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": s4_1_fd, "driver.py": _make_py_adjoint_driver("compute_grad")},
        "gold_files": {"adjoint.py": s4_1_gold}, "neg_files": {"adjoint.py": s4_1_neg},
        "locked_driver": {"driver.py": _make_py_adjoint_driver("compute_grad")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"theta": [0.08 * math.sin(i + 1) for i in range(28)], "L": [1.0 + 0.02 * i for i in range(28)], "tx": 15.0, "ty": 6.0}, {"l2_err": 0.0, "speedup": 5.0})],
        "priv_cases": [_make_num_case({"theta": [0.1 * math.cos(0.7 * i) for i in range(36)], "L": [0.8 + 0.03 * (i % 5) for i in range(36)], "tx": 12.0, "ty": -4.0}, {"l2_err": 0.0, "speedup": 5.0})],
    })

    # 2. Multi-peak Gaussian mixture nonlinear least-squares analytical gradient (Python)
    s4_2_fd = (
        "import math\n"
        "def forward_loss(d):\n"
        "    p, xs, ys = d['params'], d['xs'], d['ys']\n"
        "    k = len(p) // 3; loss = 0.0\n"
        "    for x, y in zip(xs, ys):\n"
        "        pred = 0.0\n"
        "        for j in range(k):\n"
        "            a, m, s = p[3*j], p[3*j+1], p[3*j+2]\n"
        "            u = (x - m) / s; pred += a * math.exp(-0.5 * u * u)\n"
        "        r = pred - y; loss += 0.5 * r * r\n"
        "    return loss\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; p = list(d['params']); g = []\n"
        "    for i in range(len(p)):\n"
        "        pp = list(p); pp[i] += eps; pm = list(p); pm[i] -= eps\n"
        "        g.append((forward_loss({**d, 'params': pp}) - forward_loss({**d, 'params': pm})) / (2.0 * eps))\n"
        "    return g\n"
    )
    s4_2_gold = (
        "import math\n"
        "def compute_grad(d):\n"
        "    p, xs, ys = d['params'], d['xs'], d['ys']\n"
        "    k = len(p) // 3; g = [0.0] * len(p)\n"
        "    for x, y in zip(xs, ys):\n"
        "        terms = []\n        pred = 0.0\n"
        "        for j in range(k):\n"
        "            a, m, s = p[3*j], p[3*j+1], p[3*j+2]\n"
        "            u = (x - m) / s; e = math.exp(-0.5 * u * u)\n"
        "            pred += a * e; terms.append((a, s, u, e))\n"
        "        r = pred - y\n"
        "        for j, (a, s, u, e) in enumerate(terms):\n"
        "            g[3*j] += r * e\n"
        "            g[3*j+1] += r * a * e * (u / s)\n"
        "            g[3*j+2] += r * a * e * (u * u / s)\n"
        "    return g\n"
    )
    s4_2_neg = "def compute_grad(d):\n    return [0.0] * len(d['params'])\n"
    specs.append({
        "name": "gauss_mix_nls_grad_py", "subtrack": "jac_nls_py", "lang": "python",
        "desc": "multi-peak Gaussian mixture nonlinear least-squares analytical gradient",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": s4_2_fd, "driver.py": _make_py_adjoint_driver("compute_grad", reps=8)},
        "gold_files": {"adjoint.py": s4_2_gold}, "neg_files": {"adjoint.py": s4_2_neg},
        "locked_driver": {"driver.py": _make_py_adjoint_driver("compute_grad", reps=8)},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"params": [1.2, -2.0, 0.8, 0.9, -0.5, 0.6, 1.5, 1.2, 0.9, 0.7, 2.5, 0.7, 1.1, 0.3, 0.5, 0.8, -1.2, 0.7], "xs": [-3.0 + 0.25 * i for i in range(25)], "ys": [math.sin(0.5 * i) for i in range(25)]}, {"l2_err": 0.0, "speedup": 5.0})],
        "priv_cases": [_make_num_case({"params": [1.0, -1.8, 0.7, 1.3, 0.0, 0.8, 0.8, 1.6, 0.6, 1.4, 2.8, 0.9, 0.6, -0.7, 0.5, 0.9, 0.9, 0.7], "xs": [-2.5 + 0.2 * i for i in range(28)], "ys": [math.cos(0.4 * i) for i in range(28)]}, {"l2_err": 0.0, "speedup": 5.0})],
    })

    # 3. Softmax cross-entropy + L2 regularized linear-tanh layer reverse-mode VJP (Python)
    s4_3_fd = (
        "import math\n"
        "def forward_loss(d):\n"
        "    w, x, tgt, lam = d['w'], d['x'], d['tgt'], d['lam']\n"
        "    C, D = d['C'], d['D']\n"
        "    logits = [sum(w[c * D + j] * math.tanh(x[j]) for j in range(D)) for c in range(C)]\n"
        "    m = max(logits); ex = [math.exp(z - m) for z in logits]; s = sum(ex)\n"
        "    ce = -(logits[tgt] - m - math.log(s))\n"
        "    return ce + 0.5 * lam * sum(v * v for v in w)\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; w = list(d['w']); g = []\n"
        "    for i in range(len(w)):\n"
        "        wp = list(w); wp[i] += eps; wm = list(w); wm[i] -= eps\n"
        "        g.append((forward_loss({**d, 'w': wp}) - forward_loss({**d, 'w': wm})) / (2.0 * eps))\n"
        "    return g\n"
    )
    s4_3_gold = (
        "import math\n"
        "def compute_grad(d):\n"
        "    w, x, tgt, lam = d['w'], d['x'], d['tgt'], d['lam']\n"
        "    C, D = d['C'], d['D']\n"
        "    h = [math.tanh(v) for v in x]\n"
        "    logits = [sum(w[c * D + j] * h[j] for j in range(D)) for c in range(C)]\n"
        "    m = max(logits); ex = [math.exp(z - m) for z in logits]; s = sum(ex)\n"
        "    probs = [e / s for e in ex]; probs[tgt] -= 1.0\n"
        "    g = [0.0] * (C * D)\n"
        "    for c in range(C):\n"
        "        pc = probs[c]; base = c * D\n"
        "        for j in range(D): g[base + j] = pc * h[j] + lam * w[base + j]\n"
        "    return g\n"
    )
    s4_3_neg = "def compute_grad(d):\n    return [0.0] * len(d['w'])\n"
    specs.append({
        "name": "softmax_ce_vjp_py", "subtrack": "vjp_ml_py", "lang": "python",
        "desc": "softmax cross-entropy + L2 regularized linear-tanh classifier reverse-mode VJP",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": s4_3_fd, "driver.py": _make_py_adjoint_driver("compute_grad")},
        "gold_files": {"adjoint.py": s4_3_gold}, "neg_files": {"adjoint.py": s4_3_neg},
        "locked_driver": {"driver.py": _make_py_adjoint_driver("compute_grad")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"C": 5, "D": 10, "tgt": 2, "lam": 0.05, "x": [0.2 * math.sin(i) for i in range(10)], "w": [0.15 * math.cos(i * 0.7) for i in range(50)]}, {"l2_err": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case({"C": 6, "D": 12, "tgt": 4, "lam": 0.02, "x": [0.3 * math.cos(i) for i in range(12)], "w": [0.12 * math.sin(i * 0.5) for i in range(72)]}, {"l2_err": 0.0, "speedup": 10.0})],
    })

    # 4. Batch 3D Rodrigues SO(3) rotation VJP (C)
    s4_4_fd = (
        "#include <math.h>\n"
        "static double rodrigues_loss(int m, const double *w, const double *pts, const double *tgt) {\n"
        "    double loss = 0.0;\n"
        "    for (int k = 0; k < m; k++) {\n"
        "        double wx = w[3*k], wy = w[3*k+1], wz = w[3*k+2];\n"
        "        double px = pts[3*k], py = pts[3*k+1], pz = pts[3*k+2];\n"
        "        double th = sqrt(wx*wx + wy*wy + wz*wz);\n"
        "        double a = (th > 1e-8) ? sin(th)/th : 1.0 - th*th/6.0;\n"
        "        double b = (th > 1e-8) ? (1.0 - cos(th))/(th*th) : 0.5 - th*th/24.0;\n"
        "        double cx = wy*pz - wz*py, cy = wz*px - wx*pz, cz = wx*py - wy*px;\n"
        "        double ccx = wy*cz - wz*cy, ccy = wz*cx - wx*cz, ccz = wx*cy - wy*cx;\n"
        "        double rx = px + a*cx + b*ccx - tgt[3*k];\n"
        "        double ry = py + a*cy + b*ccy - tgt[3*k+1];\n"
        "        double rz = pz + a*cz + b*ccz - tgt[3*k+2];\n"
        "        loss += 0.5 * (rx*rx + ry*ry + rz*rz);\n"
        "    }\n    return loss;\n}\n"
        "void compute_grad(int m, const double *w, const double *pts, const double *tgt, double *g) {\n"
        "    double eps = 1e-6; double tmp[512];\n"
        "    for (int i = 0; i < 3*m; i++) tmp[i] = w[i];\n"
        "    for (int i = 0; i < 3*m; i++) {\n"
        "        double orig = tmp[i];\n"
        "        tmp[i] = orig + eps; double fp = rodrigues_loss(m, tmp, pts, tgt);\n"
        "        tmp[i] = orig - eps; double fm = rodrigues_loss(m, tmp, pts, tgt);\n"
        "        tmp[i] = orig; g[i] = (fp - fm) / (2.0 * eps);\n"
        "    }\n}\n"
    )
    s4_4_gold = (
        "#include <math.h>\n"
        "void compute_grad(int m, const double *w, const double *pts, const double *tgt, double *g) {\n"
        "    for (int k = 0; k < m; k++) {\n"
        "        double wx = w[3*k], wy = w[3*k+1], wz = w[3*k+2];\n"
        "        double px = pts[3*k], py = pts[3*k+1], pz = pts[3*k+2];\n"
        "        double th2 = wx*wx + wy*wy + wz*wz, th = sqrt(th2);\n"
        "        double s = sin(th), c = cos(th);\n"
        "        double a = (th > 1e-7) ? s/th : 1.0 - th2/6.0;\n"
        "        double b = (th > 1e-7) ? (1.0 - c)/th2 : 0.5 - th2/24.0;\n"
        "        double da = (th > 1e-7) ? (th*c - s)/(th2*th) : -1.0/3.0 + th2/30.0;\n"
        "        double db = (th > 1e-7) ? (th*s - 2.0*(1.0 - c))/(th2*th2) : -1.0/12.0 + th2/180.0;\n"
        "        double cx = wy*pz - wz*py, cy = wz*px - wx*pz, cz = wx*py - wy*px;\n"
        "        double ccx = wy*cz - wz*cy, ccy = wz*cx - wx*cz, ccz = wx*cy - wy*cx;\n"
        "        double rx = px + a*cx + b*ccx - tgt[3*k];\n"
        "        double ry = py + a*cy + b*ccy - tgt[3*k+1];\n"
        "        double rz = pz + a*cz + b*ccz - tgt[3*k+2];\n"
        "        // Exact reverse-mode VJP w.r.t. w\n"
        "        double r_dot_c = rx*cx + ry*cy + rz*cz;\n"
        "        double r_dot_cc = rx*ccx + ry*ccy + rz*ccz;\n"
        "        double scalar = da * r_dot_c + db * r_dot_cc;\n"
        "        // d(r . (w x c))/dw = c x r, d(r . (w x c))/dc = r x w\n"
        "        double dcx = a*rx + b*(ry*wz - rz*wy), dcy = a*ry + b*(rz*wx - rx*wz), dcz = a*rz + b*(rx*wy - ry*wx);\n"
        "        double dw_ccx = b*(cy*rz - cz*ry), dw_ccy = b*(cz*rx - cx*rz), dw_ccz = b*(cx*ry - cy*rx);\n"
        "        // d(dc . (w x p))/dw = p x dc\n"
        "        g[3*k]   = scalar*wx + dw_ccx + (py*dcz - pz*dcy);\n"
        "        g[3*k+1] = scalar*wy + dw_ccy + (pz*dcx - px*dcz);\n"
        "        g[3*k+2] = scalar*wz + dw_ccz + (px*dcy - py*dcx);\n"
        "    }\n}\n"
    )
    s4_4_neg = "void compute_grad(int m, const double *w, const double *pts, const double *tgt, double *g){ (void)w;(void)pts;(void)tgt; for(int i=0;i<3*m;i++) g[i]=0.0; }\n"
    s4_4_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n"
        "extern void compute_grad(int m, const double *w, const double *pts, const double *tgt, double *g);\n"
        "static double ref_loss(int m, const double *w, const double *pts, const double *tgt) {\n"
        "    double loss = 0.0;\n"
        "    for (int k = 0; k < m; k++) {\n"
        "        double wx=w[3*k], wy=w[3*k+1], wz=w[3*k+2], px=pts[3*k], py=pts[3*k+1], pz=pts[3*k+2];\n"
        "        double th = sqrt(wx*wx+wy*wy+wz*wz);\n"
        "        double a = (th > 1e-8) ? sin(th)/th : 1.0 - th*th/6.0;\n"
        "        double b = (th > 1e-8) ? (1.0 - cos(th))/(th*th) : 0.5 - th*th/24.0;\n"
        "        double cx=wy*pz-wz*py, cy=wz*px-wx*pz, cz=wx*py-wy*px;\n"
        "        double ccx=wy*cz-wz*cy, ccy=wz*cx-wx*cz, ccz=wx*cy-wy*cx;\n"
        "        double rx=px+a*cx+b*ccx-tgt[3*k], ry=py+a*cy+b*ccy-tgt[3*k+1], rz=pz+a*cz+b*ccz-tgt[3*k+2];\n"
        "        loss += 0.5*(rx*rx+ry*ry+rz*rz);\n"
        "    }\n    return loss;\n}\n"
        "static void ref_fd(int m, const double *w, const double *pts, const double *tgt, double *g) {\n"
        "    double eps=1e-6, tmp[512]; for(int i=0;i<3*m;i++) tmp[i]=w[i];\n"
        "    for(int i=0;i<3*m;i++) { double o=tmp[i]; tmp[i]=o+eps; double fp=ref_loss(m,tmp,pts,tgt); tmp[i]=o-eps; double fm=ref_loss(m,tmp,pts,tgt); tmp[i]=o; g[i]=(fp-fm)/(2*eps); }\n}\n"
        "static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9*ts.tv_nsec; }\n"
        "int main(void) {\n"
        "    int m; if (scanf(\"%d\", &m) != 1) return 2;\n"
        "    double *w=calloc(3*m,8), *p=calloc(3*m,8), *t=calloc(3*m,8), *gr=calloc(3*m,8), *gc=calloc(3*m,8);\n"
        "    for(int i=0;i<3*m;i++){ w[i]=0.25*sin(0.7*i+0.3); p[i]=cos(0.4*i+1.0); t[i]=0.5*sin(0.9*i); }\n"
        "    ref_fd(m,w,p,t,gr); compute_grad(m,w,p,t,gc);\n"
        "    double e2=0, r2=0; for(int i=0;i<3*m;i++){ double d=gc[i]-gr[i]; e2+=d*d; r2+=gr[i]*gr[i]; }\n"
        "    double l2 = sqrt(e2)/sqrt(r2>1e-24?r2:1e-24);\n"
        "    double tb=0, tc=0; volatile double sink=0;\n"
        "    for(int r=0;r<40;r++){ double t0=now_s(); ref_fd(m,w,p,t,gr); sink+=gr[0]; double t1=now_s(); compute_grad(m,w,p,t,gc); sink+=gc[0]; double t2=now_s(); tb+=t1-t0; tc+=t2-t1; }\n"
        "    printf(\"{\\\"l2_err\\\": %.12e, \\\"speedup\\\": %.4f, \\\"sink\\\": %.2e}\\n\", l2, tb/(tc>1e-9?tc:1e-9), sink);\n"
        "    return 0;\n}\n"
    )
    specs.append({
        "name": "rodrigues_so3_vjp_c", "subtrack": "vjp_so3_c", "lang": "c",
        "desc": "batched 3D Rodrigues SO(3) axis-angle rotation reverse-mode VJP in C",
        "edit_file": "adjoint.c", "ref_file": "adjoint_ref.c",
        "starter_files": {"adjoint.c": s4_4_fd, "main.c": s4_4_drv},
        "gold_files": {"adjoint.c": s4_4_gold}, "neg_files": {"adjoint.c": s4_4_neg},
        "locked_driver": {"main.c": s4_4_drv}, "target_contract": _contract_c("main.c", ["adjoint.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("32\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0,"speedup":10.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("48\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0,"speedup":10.0}'), "stderr": ""}}],
    })

    # 5. Piecewise cubic Bézier curve-fitting analytical gradient (JS)
    s4_5_fd = (
        "'use strict';\n"
        "function forwardLoss(d) {\n"
        "  const P = d.P, ts = d.ts, targets = d.targets, m = P.length / 2;\n"
        "  let loss = 0;\n"
        "  for (let s = 0; s < ts.length; s++) {\n"
        "    const seg = Math.min(Math.floor(s / 4), Math.floor((m - 4) / 3));\n"
        "    const b = seg * 3, t = ts[s], u = 1 - t;\n"
        "    const b0 = u*u*u, b1 = 3*u*u*t, b2 = 3*u*t*t, b3 = t*t*t;\n"
        "    const x = b0*P[2*b] + b1*P[2*(b+1)] + b2*P[2*(b+2)] + b3*P[2*(b+3)];\n"
        "    const y = b0*P[2*b+1] + b1*P[2*(b+1)+1] + b2*P[2*(b+2)+1] + b3*P[2*(b+3)+1];\n"
        "    const dx = x - targets[2*s], dy = y - targets[2*s+1];\n"
        "    loss += 0.5 * (dx*dx + dy*dy);\n"
        "  }\n  return loss;\n}\n"
        "function computeGrad(d) {\n"
        "  const eps = 1e-6, P = d.P.slice(), g = new Array(P.length).fill(0);\n"
        "  for (let i = 0; i < P.length; i++) {\n"
        "    const o = P[i];\n"
        "    P[i] = o + eps; const fp = forwardLoss({ ...d, P });\n"
        "    P[i] = o - eps; const fm = forwardLoss({ ...d, P });\n"
        "    P[i] = o; g[i] = (fp - fm) / (2 * eps);\n"
        "  }\n  return g;\n}\nmodule.exports = { computeGrad };\n"
    )
    s4_5_gold = (
        "'use strict';\n"
        "function computeGrad(d) {\n"
        "  const P = d.P, ts = d.ts, targets = d.targets, m = P.length / 2;\n"
        "  const g = new Array(P.length).fill(0);\n"
        "  for (let s = 0; s < ts.length; s++) {\n"
        "    const seg = Math.min(Math.floor(s / 4), Math.floor((m - 4) / 3));\n"
        "    const b = seg * 3, t = ts[s], u = 1 - t;\n"
        "    const bs = [u*u*u, 3*u*u*t, 3*u*t*t, t*t*t];\n"
        "    let x = 0, y = 0;\n"
        "    for (let k = 0; k < 4; k++) { x += bs[k]*P[2*(b+k)]; y += bs[k]*P[2*(b+k)+1]; }\n"
        "    const dx = x - targets[2*s], dy = y - targets[2*s+1];\n"
        "    for (let k = 0; k < 4; k++) { g[2*(b+k)] += dx*bs[k]; g[2*(b+k)+1] += dy*bs[k]; }\n"
        "  }\n  return g;\n}\nmodule.exports = { computeGrad };\n"
    )
    s4_5_neg = "'use strict';\nfunction computeGrad(d){ return new Array(d.P.length).fill(0); }\nmodule.exports = { computeGrad };\n"
    specs.append({
        "name": "cubic_bezier_ctrl_vjp_js", "subtrack": "vjp_spline_js", "lang": "javascript",
        "desc": "piecewise cubic Bézier control-point curve-fitting analytical gradient in JavaScript",
        "edit_file": "adjoint.js", "ref_file": "adjoint_ref.js",
        "starter_files": {"adjoint.js": s4_5_fd, "driver.js": _make_js_adjoint_driver("computeGrad")},
        "gold_files": {"adjoint.js": s4_5_gold}, "neg_files": {"adjoint.js": s4_5_neg},
        "locked_driver": {"driver.js": _make_js_adjoint_driver("computeGrad")},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"P": [math.sin(0.4*i) for i in range(44)], "ts": [(i % 4 + 0.5) / 4.0 for i in range(28)], "targets": [math.cos(0.3*i) for i in range(56)]}, {"l2_err": 0.0, "speedup": 8.0})],
        "priv_cases": [_make_num_case({"P": [math.cos(0.3*i) for i in range(56)], "ts": [(i % 4 + 0.25) / 4.0 for i in range(36)], "targets": [math.sin(0.25*i) for i in range(72)]}, {"l2_err": 0.0, "speedup": 8.0})],
    })

    # 6. Pairwise Lennard-Jones molecular potential analytical force gradient (C)
    s4_6_fd = (
        "#include <math.h>\n"
        "static double lj_energy(int n, const double *q) {\n"
        "    double e = 0.0;\n"
        "    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {\n"
        "        double dx = q[2*i]-q[2*j], dy = q[2*i+1]-q[2*j+1];\n"
        "        double r2 = dx*dx + dy*dy + 0.25;\n"
        "        double ir2 = 1.0/r2, ir6 = ir2*ir2*ir2;\n"
        "        e += 4.0*(ir6*ir6 - ir6);\n"
        "    }\n    return e;\n}\n"
        "void compute_grad(int n, const double *q, double *g) {\n"
        "    double eps=1e-6, tmp[256]; for(int i=0;i<2*n;i++) tmp[i]=q[i];\n"
        "    for(int i=0;i<2*n;i++){ double o=tmp[i]; tmp[i]=o+eps; double fp=lj_energy(n,tmp); tmp[i]=o-eps; double fm=lj_energy(n,tmp); tmp[i]=o; g[i]=(fp-fm)/(2*eps); }\n}\n"
    )
    s4_6_gold = (
        "void compute_grad(int n, const double *q, double *g) {\n"
        "    for (int i = 0; i < 2*n; i++) g[i] = 0.0;\n"
        "    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) {\n"
        "        double dx = q[2*i]-q[2*j], dy = q[2*i+1]-q[2*j+1];\n"
        "        double r2 = dx*dx + dy*dy + 0.25;\n"
        "        double ir2 = 1.0/r2, ir6 = ir2*ir2*ir2;\n"
        "        double fac = 24.0 * ir2 * (ir6 - 2.0*ir6*ir6);\n"
        "        g[2*i] += fac*dx; g[2*i+1] += fac*dy;\n"
        "        g[2*j] -= fac*dx; g[2*j+1] -= fac*dy;\n"
        "    }\n}\n"
    )
    s4_6_neg = "void compute_grad(int n, const double *q, double *g){ (void)q; for(int i=0;i<2*n;i++) g[i]=0.0; }\n"
    s4_6_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n"
        "extern void compute_grad(int n, const double *q, double *g);\n"
        "static double lj_e(int n, const double *q){\n"
        "    double e=0; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ double dx=q[2*i]-q[2*j], dy=q[2*i+1]-q[2*j+1], ir2=1.0/(dx*dx+dy*dy+0.25), ir6=ir2*ir2*ir2; e+=4*(ir6*ir6-ir6); } return e;\n}\n"
        "static void ref_fd(int n, const double *q, double *g){\n"
        "    double eps=1e-6, tmp[256]; for(int i=0;i<2*n;i++) tmp[i]=q[i];\n"
        "    for(int i=0;i<2*n;i++){ double o=tmp[i]; tmp[i]=o+eps; double fp=lj_e(n,tmp); tmp[i]=o-eps; double fm=lj_e(n,tmp); tmp[i]=o; g[i]=(fp-fm)/(2*eps); }\n}\n"
        "static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9*ts.tv_nsec; }\n"
        "int main(void){\n"
        "    int n; if(scanf(\"%d\",&n)!=1) return 2;\n"
        "    double *q=calloc(2*n,8), *gr=calloc(2*n,8), *gc=calloc(2*n,8);\n"
        "    for(int i=0;i<n;i++){ q[2*i]=1.2*(i%5)+0.1*sin(i); q[2*i+1]=1.2*(i/5)+0.1*cos(i); }\n"
        "    ref_fd(n,q,gr); compute_grad(n,q,gc);\n"
        "    double e2=0, r2=0; for(int i=0;i<2*n;i++){ double d=gc[i]-gr[i]; e2+=d*d; r2+=gr[i]*gr[i]; }\n"
        "    double l2=sqrt(e2)/sqrt(r2>1e-24?r2:1e-24);\n"
        "    double tb=0, tc=0; volatile double sink=0;\n"
        "    for(int r=0;r<30;r++){ double t0=now_s(); ref_fd(n,q,gr); sink+=gr[0]; double t1=now_s(); compute_grad(n,q,gc); sink+=gc[0]; double t2=now_s(); tb+=t1-t0; tc+=t2-t1; }\n"
        "    printf(\"{\\\"l2_err\\\": %.12e, \\\"speedup\\\": %.4f, \\\"sink\\\": %.2e}\\n\", l2, tb/(tc>1e-9?tc:1e-9), sink);\n"
        "    return 0;\n}\n"
    )
    specs.append({
        "name": "lennard_jones_grad_c", "subtrack": "grad_md_c", "lang": "c",
        "desc": "N-particle softened Lennard-Jones potential energy analytical force gradient in C",
        "edit_file": "adjoint.c", "ref_file": "adjoint_ref.c",
        "starter_files": {"adjoint.c": s4_6_fd, "main.c": s4_6_drv},
        "gold_files": {"adjoint.c": s4_6_gold}, "neg_files": {"adjoint.c": s4_6_neg},
        "locked_driver": {"main.c": s4_6_drv}, "target_contract": _contract_c("main.c", ["adjoint.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("18\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0,"speedup":15.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("24\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0,"speedup":15.0}'), "stderr": ""}}],
    })

    # 7. Camera Brown-Conrady pinhole + radial lens distortion bundle-adjustment VJP (Python)
    s4_7_fd = (
        "def forward_loss(d):\n"
        "    cam, pts, obs = d['cam'], d['pts'], d['obs']\n"
        "    fx, fy, cx, cy, k1, k2 = cam\n"
        "    loss = 0.0\n"
        "    for i in range(len(obs) // 2):\n"
        "        X, Y, Z = pts[3*i], pts[3*i+1], pts[3*i+2]\n"
        "        x, y = X / Z, Y / Z; r2 = x*x + y*y; rad = 1.0 + k1*r2 + k2*r2*r2\n"
        "        u = fx*x*rad + cx; v = fy*y*rad + cy\n"
        "        du = u - obs[2*i]; dv = v - obs[2*i+1]\n"
        "        loss += 0.5 * (du*du + dv*dv)\n"
        "    return loss\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; pts = list(d['pts']); g = []\n"
        "    for i in range(len(pts)):\n"
        "        pp = list(pts); pp[i] += eps; pm = list(pts); pm[i] -= eps\n"
        "        g.append((forward_loss({**d, 'pts': pp}) - forward_loss({**d, 'pts': pm})) / (2.0 * eps))\n"
        "    return g\n"
    )
    s4_7_gold = (
        "def compute_grad(d):\n"
        "    cam, pts, obs = d['cam'], d['pts'], d['obs']\n"
        "    fx, fy, cx, cy, k1, k2 = cam\n"
        "    g = [0.0] * len(pts)\n"
        "    for i in range(len(obs) // 2):\n"
        "        X, Y, Z = pts[3*i], pts[3*i+1], pts[3*i+2]\n"
        "        invZ = 1.0 / Z; x = X * invZ; y = Y * invZ; r2 = x*x + y*y\n"
        "        rad = 1.0 + k1*r2 + k2*r2*r2; drad = k1 + 2.0*k2*r2\n"
        "        du = fx*x*rad + cx - obs[2*i]; dv = fy*y*rad + cy - obs[2*i+1]\n"
        "        gx = du*fx*(rad + 2.0*x*x*drad) + dv*fy*(2.0*x*y*drad)\n"
        "        gy = du*fx*(2.0*x*y*drad) + dv*fy*(rad + 2.0*y*y*drad)\n"
        "        g[3*i] = gx * invZ; g[3*i+1] = gy * invZ; g[3*i+2] = -(gx*x + gy*y) * invZ\n"
        "    return g\n"
    )
    s4_7_neg = "def compute_grad(d):\n    return [0.0] * len(d['pts'])\n"
    specs.append({
        "name": "camera_brown_conrady_vjp_py", "subtrack": "vjp_vision_py", "lang": "python",
        "desc": "pinhole + Brown-Conrady radial lens distortion bundle-adjustment 3D-point Jacobian VJP",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": s4_7_fd, "driver.py": _make_py_adjoint_driver("compute_grad")},
        "gold_files": {"adjoint.py": s4_7_gold}, "neg_files": {"adjoint.py": s4_7_neg},
        "locked_driver": {"driver.py": _make_py_adjoint_driver("compute_grad")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"cam": [500.0, 500.0, 320.0, 240.0, -0.15, 0.04], "pts": [v for i in range(18) for v in (0.3*math.sin(i), 0.3*math.cos(i), 3.0 + 0.1*i)], "obs": [320.0 + 40*math.sin(i) for i in range(36)]}, {"l2_err": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case({"cam": [420.0, 430.0, 256.0, 256.0, -0.12, 0.02], "pts": [v for i in range(22) for v in (0.4*math.cos(i), 0.25*math.sin(i), 2.5 + 0.15*i)], "obs": [256.0 + 35*math.cos(i) for i in range(44)]}, {"l2_err": 0.0, "speedup": 10.0})],
    })

    # 8. Multi-option portfolio Black-Scholes analytical Greeks (Go)
    s4_8_fd = (
        "package main\nimport \"math\"\n"
        "func normCDF(x float64) float64 { return 0.5 * math.Erfc(-x/math.Sqrt2) }\n"
        "func bsCall(S, K, r, sig, T float64) float64 {\n"
        "\tsq := sig * math.Sqrt(T); d1 := (math.Log(S/K) + (r+0.5*sig*sig)*T) / sq; d2 := d1 - sq\n"
        "\treturn S*normCDF(d1) - K*math.Exp(-r*T)*normCDF(d2)\n}\n"
        "func ComputeGreeks(S, K, r, sig, T []float64) []float64 {\n"
        "\tn := len(S); out := make([]float64, 2*n); eps := 1e-5\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\t// Central FD over portfolio sum to mimic naive black-box bump-and-revalue\n"
        "\t\tfp, fm := 0.0, 0.0\n"
        "\t\tfor j := 0; j < n; j++ {\n"
        "\t\t\td := 0.0; if j == i { d = eps }\n"
        "\t\t\tfp += bsCall(S[j]+d, K[j], r[j], sig[j], T[j]); fm += bsCall(S[j]-d, K[j], r[j], sig[j], T[j])\n"
        "\t\t}\n"
        "\t\tout[2*i] = (fp - fm) / (2 * eps)\n"
        "\t\tvp, vm := 0.0, 0.0\n"
        "\t\tfor j := 0; j < n; j++ {\n"
        "\t\t\td := 0.0; if j == i { d = eps }\n"
        "\t\t\tvp += bsCall(S[j], K[j], r[j], sig[j]+d, T[j]); vm += bsCall(S[j], K[j], r[j], sig[j]-d, T[j])\n"
        "\t\t}\n"
        "\t\tout[2*i+1] = (vp - vm) / (2 * eps)\n"
        "\t}\n\treturn out\n}\n"
    )
    s4_8_gold = (
        "package main\nimport \"math\"\n"
        "func ComputeGreeks(S, K, r, sig, T []float64) []float64 {\n"
        "\tn := len(S); out := make([]float64, 2*n); invS2P := 1.0 / math.Sqrt(2.0*math.Pi)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tsqt := math.Sqrt(T[i]); d1 := (math.Log(S[i]/K[i]) + (r[i]+0.5*sig[i]*sig[i])*T[i]) / (sig[i] * sqt)\n"
        "\t\tout[2*i] = 0.5 * math.Erfc(-d1/math.Sqrt2)\n"
        "\t\tout[2*i+1] = S[i] * sqt * invS2P * math.Exp(-0.5*d1*d1)\n"
        "\t}\n\treturn out\n}\n"
    )
    s4_8_neg = "package main\nfunc ComputeGreeks(S, K, r, sig, T []float64) []float64 { return make([]float64, 2*len(S)) }\n"
    s4_8_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\"; \"time\")\n"
        "type Inp struct { S, K, R, Sig, T []float64 }\n"
        "func rCDF(x float64) float64 { return 0.5 * math.Erfc(-x/math.Sqrt2) }\n"
        "func rCall(S, K, r, sig, T float64) float64 { sq := sig*math.Sqrt(T); d1 := (math.Log(S/K)+(r+0.5*sig*sig)*T)/sq; return S*rCDF(d1)-K*math.Exp(-r*T)*rCDF(d1-sq) }\n"
        "func refFD(S, K, r, sig, T []float64) []float64 {\n"
        "\tn := len(S); out := make([]float64, 2*n); eps := 1e-5\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tfp, fm, vp, vm := 0.0, 0.0, 0.0, 0.0\n"
        "\t\tfor j := 0; j < n; j++ {\n"
        "\t\t\td := 0.0; if j == i { d = eps }\n"
        "\t\t\tfp += rCall(S[j]+d, K[j], r[j], sig[j], T[j]); fm += rCall(S[j]-d, K[j], r[j], sig[j], T[j])\n"
        "\t\t\tvp += rCall(S[j], K[j], r[j], sig[j]+d, T[j]); vm += rCall(S[j], K[j], r[j], sig[j]-d, T[j])\n"
        "\t\t}\n\t\tout[2*i]=(fp-fm)/(2*eps); out[2*i+1]=(vp-vm)/(2*eps)\n\t}\n\treturn out\n}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var inp Inp; json.Unmarshal(raw, &inp)\n"
        "\tgr := refFD(inp.S, inp.K, inp.R, inp.Sig, inp.T); gc := ComputeGreeks(inp.S, inp.K, inp.R, inp.Sig, inp.T)\n"
        "\te2, r2 := 0.0, 0.0\n\tfor i := range gr { d := gc[i]-gr[i]; e2 += d*d; r2 += gr[i]*gr[i] }\n"
        "\tl2 := math.Sqrt(e2)/math.Sqrt(math.Max(r2, 1e-24))\n"
        "\tvar tb, tc time.Duration\n"
        "\tfor rep := 0; rep < 30; rep++ {\n"
        "\t\tt0 := time.Now(); _ = refFD(inp.S, inp.K, inp.R, inp.Sig, inp.T); t1 := time.Now(); _ = ComputeGreeks(inp.S, inp.K, inp.R, inp.Sig, inp.T); t2 := time.Now()\n"
        "\t\ttb += t1.Sub(t0); tc += t2.Sub(t1)\n\t}\n"
        "\tsp := float64(tb.Nanoseconds()) / math.Max(float64(tc.Nanoseconds()), 1.0)\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": l2, \"speedup\": math.Round(sp*10000)/10000})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    def _bs_case(n):
        return {"S": [100.0 + i for i in range(n)], "K": [95.0 + 1.2 * i for i in range(n)], "R": [0.03 + 0.001 * (i % 5) for i in range(n)], "Sig": [0.2 + 0.01 * (i % 7) for i in range(n)], "T": [0.5 + 0.05 * (i % 9) for i in range(n)]}
    specs.append({
        "name": "black_scholes_greeks_go", "subtrack": "grad_quant_go", "lang": "go",
        "desc": "multi-option portfolio Black-Scholes analytical delta and vega sensitivities in Go",
        "edit_file": "adjoint.go", "ref_file": "adjoint_ref.go",
        "starter_files": {"adjoint.go": s4_8_fd, "main.go": s4_8_drv},
        "gold_files": {"adjoint.go": s4_8_gold}, "neg_files": {"adjoint.go": s4_8_neg},
        "locked_driver": {"main.go": s4_8_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case(_bs_case(28), {"l2_err": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_num_case(_bs_case(36), {"l2_err": 0.0, "speedup": 15.0})],
    })

    # 9. Discrete-time nonlinear ODE reverse-mode adjoint sensitivity VJP (Python)
    s4_9_fd = (
        "import math\n"
        "def forward_loss(d):\n"
        "    u, x0, dt, tgt = d['u'], d['x0'], d['dt'], d['tgt']\n"
        "    x = float(x0)\n"
        "    for uk in u:\n"
        "        x = x + dt * (-0.4 * x - 0.8 * math.sin(x) + uk)\n"
        "    return 0.5 * (x - tgt) ** 2 + 0.01 * sum(uk * uk for uk in u)\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; u = list(d['u']); g = []\n"
        "    for i in range(len(u)):\n"
        "        up = list(u); up[i] += eps; um = list(u); um[i] -= eps\n"
        "        g.append((forward_loss({**d, 'u': up}) - forward_loss({**d, 'u': um})) / (2.0 * eps))\n"
        "    return g\n"
    )
    s4_9_gold = (
        "import math\n"
        "def compute_grad(d):\n"
        "    u, x0, dt, tgt = d['u'], d['x0'], d['dt'], d['tgt']\n"
        "    n = len(u); xs = [float(x0)]\n"
        "    for uk in u:\n"
        "        x = xs[-1]; xs.append(x + dt * (-0.4 * x - 0.8 * math.sin(x) + uk))\n"
        "    lam = xs[-1] - tgt\n"
        "    g = [0.0] * n\n"
        "    for k in range(n - 1, -1, -1):\n"
        "        g[k] = lam * dt + 0.02 * u[k]\n"
        "        lam = lam * (1.0 + dt * (-0.4 - 0.8 * math.cos(xs[k])))\n"
        "    return g\n"
    )
    s4_9_neg = "def compute_grad(d):\n    return [0.0] * len(d['u'])\n"
    specs.append({
        "name": "discrete_ode_adjoint_py", "subtrack": "adjoint_ode_py", "lang": "python",
        "desc": "multi-step nonlinear pendulum control trajectory reverse-mode discrete adjoint VJP",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": s4_9_fd, "driver.py": _make_py_adjoint_driver("compute_grad")},
        "gold_files": {"adjoint.py": s4_9_gold}, "neg_files": {"adjoint.py": s4_9_neg},
        "locked_driver": {"driver.py": _make_py_adjoint_driver("compute_grad")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"u": [0.3 * math.sin(0.2 * i) for i in range(40)], "x0": 0.8, "dt": 0.05, "tgt": 1.2}, {"l2_err": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_num_case({"u": [0.4 * math.cos(0.15 * i) for i in range(55)], "x0": -0.5, "dt": 0.04, "tgt": 0.9}, {"l2_err": 0.0, "speedup": 15.0})],
    })

    # 10. 2D Elastic spring-mesh strain energy analytical force gradient (C)
    s4_10_fd = (
        "#include <math.h>\n"
        "static double mesh_energy(int nv, int ne, const int *e0, const int *e1, const double *rl, const double *x) {\n"
        "    double eng = 0.0;\n"
        "    for (int k = 0; k < ne; k++) {\n"
        "        int i = e0[k], j = e1[k];\n"
        "        double dx = x[2*i]-x[2*j], dy = x[2*i+1]-x[2*j+1];\n"
        "        double d = sqrt(dx*dx + dy*dy) - rl[k];\n"
        "        eng += 0.5 * d * d;\n"
        "    }\n    (void)nv; return eng;\n}\n"
        "void compute_grad(int nv, int ne, const int *e0, const int *e1, const double *rl, const double *x, double *g) {\n"
        "    double eps=1e-6, tmp[256]; for(int i=0;i<2*nv;i++) tmp[i]=x[i];\n"
        "    for(int i=0;i<2*nv;i++){ double o=tmp[i]; tmp[i]=o+eps; double fp=mesh_energy(nv,ne,e0,e1,rl,tmp); tmp[i]=o-eps; double fm=mesh_energy(nv,ne,e0,e1,rl,tmp); tmp[i]=o; g[i]=(fp-fm)/(2*eps); }\n}\n"
    )
    s4_10_gold = (
        "#include <math.h>\n"
        "void compute_grad(int nv, int ne, const int *e0, const int *e1, const double *rl, const double *x, double *g) {\n"
        "    for (int i = 0; i < 2*nv; i++) g[i] = 0.0;\n"
        "    for (int k = 0; k < ne; k++) {\n"
        "        int i = e0[k], j = e1[k];\n"
        "        double dx = x[2*i]-x[2*j], dy = x[2*i+1]-x[2*j+1];\n"
        "        double len = sqrt(dx*dx + dy*dy);\n"
        "        double fac = (len - rl[k]) / (len > 1e-15 ? len : 1e-15);\n"
        "        g[2*i] += fac*dx; g[2*i+1] += fac*dy;\n"
        "        g[2*j] -= fac*dx; g[2*j+1] -= fac*dy;\n"
        "    }\n}\n"
    )
    s4_10_neg = "void compute_grad(int nv,int ne,const int *e0,const int *e1,const double *rl,const double *x,double *g){(void)ne;(void)e0;(void)e1;(void)rl;(void)x;for(int i=0;i<2*nv;i++)g[i]=0.0;}\n"
    s4_10_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n"
        "extern void compute_grad(int nv, int ne, const int *e0, const int *e1, const double *rl, const double *x, double *g);\n"
        "static double me(int ne, const int *e0, const int *e1, const double *rl, const double *x){\n"
        "    double e=0; for(int k=0;k<ne;k++){ int i=e0[k],j=e1[k]; double dx=x[2*i]-x[2*j], dy=x[2*i+1]-x[2*j+1], d=sqrt(dx*dx+dy*dy)-rl[k]; e+=0.5*d*d; } return e;\n}\n"
        "static void ref_fd(int nv, int ne, const int *e0, const int *e1, const double *rl, const double *x, double *g){\n"
        "    double eps=1e-6, tmp[256]; for(int i=0;i<2*nv;i++) tmp[i]=x[i];\n"
        "    for(int i=0;i<2*nv;i++){ double o=tmp[i]; tmp[i]=o+eps; double fp=me(ne,e0,e1,rl,tmp); tmp[i]=o-eps; double fm=me(ne,e0,e1,rl,tmp); tmp[i]=o; g[i]=(fp-fm)/(2*eps); }\n}\n"
        "static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9*ts.tv_nsec; }\n"
        "int main(void){\n"
        "    int nx, ny; if(scanf(\"%d %d\",&nx,&ny)!=2) return 2;\n"
        "    int nv=nx*ny, ne=0, e0[512], e1[512]; double rl[512], *x=calloc(2*nv,8), *gr=calloc(2*nv,8), *gc=calloc(2*nv,8);\n"
        "    for(int j=0;j<ny;j++) for(int i=0;i<nx;i++){ int id=j*nx+i; x[2*id]=i+0.15*sin(id); x[2*id+1]=j+0.12*cos(id); }\n"
        "    for(int j=0;j<ny;j++) for(int i=0;i<nx;i++){\n"
        "        int id=j*nx+i;\n"
        "        if(i+1<nx){ e0[ne]=id; e1[ne]=id+1; rl[ne++]=1.0; }\n"
        "        if(j+1<ny){ e0[ne]=id; e1[ne]=id+nx; rl[ne++]=1.0; }\n"
        "        if(i+1<nx&&j+1<ny){ e0[ne]=id; e1[ne]=id+nx+1; rl[ne++]=1.41421356; }\n"
        "    }\n"
        "    ref_fd(nv,ne,e0,e1,rl,x,gr); compute_grad(nv,ne,e0,e1,rl,x,gc);\n"
        "    double e2=0,r2=0; for(int i=0;i<2*nv;i++){ double d=gc[i]-gr[i]; e2+=d*d; r2+=gr[i]*gr[i]; }\n"
        "    double l2=sqrt(e2)/sqrt(r2>1e-24?r2:1e-24); double tb=0,tc=0; volatile double sink=0;\n"
        "    for(int r=0;r<40;r++){ double t0=now_s(); ref_fd(nv,ne,e0,e1,rl,x,gr); sink+=gr[0]; double t1=now_s(); compute_grad(nv,ne,e0,e1,rl,x,gc); sink+=gc[0]; double t2=now_s(); tb+=t1-t0; tc+=t2-t1; }\n"
        "    printf(\"{\\\"l2_err\\\": %.12e, \\\"speedup\\\": %.4f, \\\"sink\\\": %.2e}\\n\", l2, tb/(tc>1e-9?tc:1e-9), sink);\n"
        "    return 0;\n}\n"
    )
    specs.append({
        "name": "spring_mesh_energy_grad_c", "subtrack": "grad_fem_c", "lang": "c",
        "desc": "2D elastic triangle-spring mesh strain energy analytical nodal force gradient in C",
        "edit_file": "adjoint.c", "ref_file": "adjoint_ref.c",
        "starter_files": {"adjoint.c": s4_10_fd, "main.c": s4_10_drv},
        "gold_files": {"adjoint.c": s4_10_gold}, "neg_files": {"adjoint.c": s4_10_neg},
        "locked_driver": {"main.c": s4_10_drv}, "target_contract": _contract_c("main.c", ["adjoint.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("5 5\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0,"speedup":15.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("6 6\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"l2_err":0.0,"speedup":15.0}'), "stderr": ""}}],
    })

    # 11. Interior-point log-barrier QP objective analytical gradient (Python)
    s4_11_fd = (
        "import math\n"
        "def forward_loss(d):\n"
        "    x, qd, c, lb, ub, mu = d['x'], d['qd'], d['c'], d['lb'], d['ub'], d['mu']\n"
        "    n = len(x); val = 0.0\n"
        "    for i in range(n):\n"
        "        val += 0.5 * qd[i] * x[i] * x[i] + c[i] * x[i] - mu * (math.log(x[i] - lb[i]) + math.log(ub[i] - x[i]))\n"
        "        if i + 1 < n: val += 0.25 * (x[i] - x[i + 1]) ** 2\n"
        "    return val\n\n"
        "def compute_grad(d):\n"
        "    eps = 1e-6; x = list(d['x']); g = []\n"
        "    for i in range(len(x)):\n"
        "        xp = list(x); xp[i] += eps; xm = list(x); xm[i] -= eps\n"
        "        g.append((forward_loss({**d, 'x': xp}) - forward_loss({**d, 'x': xm})) / (2.0 * eps))\n"
        "    return g\n"
    )
    s4_11_gold = (
        "def compute_grad(d):\n"
        "    x, qd, c, lb, ub, mu = d['x'], d['qd'], d['c'], d['lb'], d['ub'], d['mu']\n"
        "    n = len(x); g = [0.0] * n\n"
        "    for i in range(n):\n"
        "        gi = qd[i] * x[i] + c[i] - mu / (x[i] - lb[i]) + mu / (ub[i] - x[i])\n"
        "        if i + 1 < n: gi += 0.5 * (x[i] - x[i + 1])\n"
        "        if i > 0: gi += 0.5 * (x[i] - x[i - 1])\n"
        "        g[i] = gi\n"
        "    return g\n"
    )
    s4_11_neg = "def compute_grad(d):\n    return [0.0] * len(d['x'])\n"
    specs.append({
        "name": "qp_logbarrier_grad_py", "subtrack": "grad_qp_py", "lang": "python",
        "desc": "box-constrained quadratic program log-barrier interior-point analytical gradient",
        "edit_file": "adjoint.py", "ref_file": "adjoint_ref.py",
        "starter_files": {"adjoint.py": s4_11_fd, "driver.py": _make_py_adjoint_driver("compute_grad")},
        "gold_files": {"adjoint.py": s4_11_gold}, "neg_files": {"adjoint.py": s4_11_neg},
        "locked_driver": {"driver.py": _make_py_adjoint_driver("compute_grad")},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"x": [0.2 * math.sin(i) for i in range(36)], "qd": [1.0 + 0.1 * i for i in range(36)], "c": [0.3 * math.cos(i) for i in range(36)], "lb": [-1.5] * 36, "ub": [1.5] * 36, "mu": 0.1}, {"l2_err": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case({"x": [0.3 * math.cos(i) for i in range(44)], "qd": [1.5 + 0.08 * i for i in range(44)], "c": [-0.4 * math.sin(i) for i in range(44)], "lb": [-2.0] * 44, "ub": [2.0] * 44, "mu": 0.05}, {"l2_err": 0.0, "speedup": 10.0})],
    })

    # 12. Tridiagonal precision-matrix multivariate Gaussian negative log-likelihood gradient (JS)
    s4_12_fd = (
        "'use strict';\n"
        "function forwardLoss(d) {\n"
        "  const x = d.x, mu = d.mu, diag = d.diag, off = d.off, n = x.length;\n"
        "  let q = 0;\n"
        "  for (let i = 0; i < n; i++) {\n"
        "    const di = x[i] - mu[i]; q += 0.5 * diag[i] * di * di;\n"
        "    if (i + 1 < n) q += off[i] * di * (x[i + 1] - mu[i + 1]);\n"
        "  }\n  return q;\n}\n"
        "function computeGrad(d) {\n"
        "  const eps = 1e-6, x = d.x.slice(), g = new Array(x.length).fill(0);\n"
        "  for (let i = 0; i < x.length; i++) {\n"
        "    const o = x[i];\n"
        "    x[i] = o + eps; const fp = forwardLoss({ ...d, x });\n"
        "    x[i] = o - eps; const fm = forwardLoss({ ...d, x });\n"
        "    x[i] = o; g[i] = (fp - fm) / (2 * eps);\n"
        "  }\n  return g;\n}\nmodule.exports = { computeGrad };\n"
    )
    s4_12_gold = (
        "'use strict';\n"
        "function computeGrad(d) {\n"
        "  const x = d.x, mu = d.mu, diag = d.diag, off = d.off, n = x.length;\n"
        "  const g = new Array(n).fill(0);\n"
        "  for (let i = 0; i < n; i++) {\n"
        "    let s = diag[i] * (x[i] - mu[i]);\n"
        "    if (i > 0) s += off[i - 1] * (x[i - 1] - mu[i - 1]);\n"
        "    if (i + 1 < n) s += off[i] * (x[i + 1] - mu[i + 1]);\n"
        "    g[i] = s;\n"
        "  }\n  return g;\n}\nmodule.exports = { computeGrad };\n"
    )
    s4_12_neg = "'use strict';\nfunction computeGrad(d){ return new Array(d.x.length).fill(0); }\nmodule.exports = { computeGrad };\n"
    specs.append({
        "name": "mvn_precision_loglik_js", "subtrack": "grad_stats_js", "lang": "javascript",
        "desc": "tridiagonal Gaussian Markov random field negative log-likelihood analytical gradient in JavaScript",
        "edit_file": "adjoint.js", "ref_file": "adjoint_ref.js",
        "starter_files": {"adjoint.js": s4_12_fd, "driver.js": _make_js_adjoint_driver("computeGrad")},
        "gold_files": {"adjoint.js": s4_12_gold}, "neg_files": {"adjoint.js": s4_12_neg},
        "locked_driver": {"driver.js": _make_js_adjoint_driver("computeGrad")},
        "target_contract": _contract_js("driver.js"),
        "pub_cases": [_make_num_case({"x": [math.sin(0.3*i) for i in range(48)], "mu": [0.2*math.cos(i) for i in range(48)], "diag": [3.0 + 0.1*i for i in range(48)], "off": [-0.4 for _ in range(47)]}, {"l2_err": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case({"x": [math.cos(0.25*i) for i in range(60)], "mu": [-0.3*math.sin(i) for i in range(60)], "diag": [2.5 + 0.05*i for i in range(60)], "off": [-0.35 for _ in range(59)]}, {"l2_err": 0.0, "speedup": 10.0})],
    })

    # 13. Differentiable smooth-min sphere SDF loss analytical gradient (Go)
    s4_13_fd = (
        "package main\nimport \"math\"\n"
        "func sdfLoss(p, c, r []float64, k float64) float64 {\n"
        "\tm := len(r); n := len(p) / 3; loss := 0.0\n"
        "\tfor q := 0; q < n; q++ {\n"
        "\t\tpx, py, pz := p[3*q], p[3*q+1], p[3*q+2]; s := 0.0\n"
        "\t\tfor i := 0; i < m; i++ {\n"
        "\t\t\td := math.Sqrt((px-c[3*i])*(px-c[3*i])+(py-c[3*i+1])*(py-c[3*i+1])+(pz-c[3*i+2])*(pz-c[3*i+2])+1e-6) - r[i]\n"
        "\t\t\ts += math.Exp(-k * d)\n"
        "\t\t}\n\t\tv := -math.Log(s) / k; loss += 0.5 * v * v\n\t}\n\treturn loss\n}\n"
        "func ComputeGrad(p, c, r []float64, k float64) []float64 {\n"
        "\teps := 1e-6; cc := append([]float64(nil), c...); g := make([]float64, len(c))\n"
        "\tfor i := range cc {\n"
        "\t\to := cc[i]; cc[i] = o + eps; fp := sdfLoss(p, cc, r, k); cc[i] = o - eps; fm := sdfLoss(p, cc, r, k); cc[i] = o\n"
        "\t\tg[i] = (fp - fm) / (2 * eps)\n\t}\n\treturn g\n}\n"
    )
    s4_13_gold = (
        "package main\nimport \"math\"\n"
        "func ComputeGrad(p, c, r []float64, k float64) []float64 {\n"
        "\tm := len(r); n := len(p) / 3; g := make([]float64, len(c))\n"
        "\tds := make([]float64, m); es := make([]float64, m)\n"
        "\tfor q := 0; q < n; q++ {\n"
        "\t\tpx, py, pz := p[3*q], p[3*q+1], p[3*q+2]; s := 0.0\n"
        "\t\tfor i := 0; i < m; i++ {\n"
        "\t\t\tdx, dy, dz := px-c[3*i], py-c[3*i+1], pz-c[3*i+2]\n"
        "\t\t\tds[i] = math.Sqrt(dx*dx + dy*dy + dz*dz + 1e-6)\n"
        "\t\t\tes[i] = math.Exp(-k * (ds[i] - r[i])); s += es[i]\n"
        "\t\t}\n"
        "\t\tv := -math.Log(s) / k\n"
        "\t\tfor i := 0; i < m; i++ {\n"
        "\t\t\tw := (v * (es[i] / s)) / ds[i]\n"
        "\t\t\tg[3*i] -= w * (px - c[3*i]); g[3*i+1] -= w * (py - c[3*i+1]); g[3*i+2] -= w * (pz - c[3*i+2])\n"
        "\t\t}\n\t}\n\treturn g\n}\n"
    )
    s4_13_neg = "package main\nfunc ComputeGrad(p, c, r []float64, k float64) []float64 { return make([]float64, len(c)) }\n"
    s4_13_drv = (
        "package main\nimport (\"encoding/json\"; \"fmt\"; \"io\"; \"math\"; \"os\"; \"time\")\n"
        "type Inp struct { P, C, R []float64; K float64 }\n"
        "func rLoss(p, c, r []float64, k float64) float64 {\n"
        "\tm := len(r); n := len(p)/3; loss := 0.0\n"
        "\tfor q := 0; q < n; q++ {\n"
        "\t\tpx, py, pz := p[3*q], p[3*q+1], p[3*q+2]; s := 0.0\n"
        "\t\tfor i := 0; i < m; i++ { d := math.Sqrt((px-c[3*i])*(px-c[3*i])+(py-c[3*i+1])*(py-c[3*i+1])+(pz-c[3*i+2])*(pz-c[3*i+2])+1e-6)-r[i]; s += math.Exp(-k*d) }\n"
        "\t\tv := -math.Log(s)/k; loss += 0.5*v*v\n\t}\n\treturn loss\n}\n"
        "func refFD(p, c, r []float64, k float64) []float64 {\n"
        "\teps := 1e-6; cc := append([]float64(nil), c...); g := make([]float64, len(c))\n"
        "\tfor i := range cc { o := cc[i]; cc[i]=o+eps; fp:=rLoss(p,cc,r,k); cc[i]=o-eps; fm:=rLoss(p,cc,r,k); cc[i]=o; g[i]=(fp-fm)/(2*eps) }\n\treturn g\n}\n"
        "func main() {\n"
        "\traw, _ := io.ReadAll(os.Stdin); var inp Inp; json.Unmarshal(raw, &inp)\n"
        "\tgr := refFD(inp.P, inp.C, inp.R, inp.K); gc := ComputeGrad(inp.P, inp.C, inp.R, inp.K)\n"
        "\te2, r2 := 0.0, 0.0; for i := range gr { d := gc[i]-gr[i]; e2 += d*d; r2 += gr[i]*gr[i] }\n"
        "\tl2 := math.Sqrt(e2)/math.Sqrt(math.Max(r2, 1e-24))\n"
        "\tvar tb, tc time.Duration\n"
        "\tfor rep := 0; rep < 20; rep++ { t0 := time.Now(); _ = refFD(inp.P,inp.C,inp.R,inp.K); t1 := time.Now(); _ = ComputeGrad(inp.P,inp.C,inp.R,inp.K); t2 := time.Now(); tb += t1.Sub(t0); tc += t2.Sub(t1) }\n"
        "\tsp := float64(tb.Nanoseconds()) / math.Max(float64(tc.Nanoseconds()), 1.0)\n"
        "\tout, _ := json.Marshal(map[string]any{\"l2_err\": l2, \"speedup\": math.Round(sp*10000)/10000})\n"
        "\tfmt.Println(string(out))\n}\n"
    )
    specs.append({
        "name": "sdf_smoothmin_vjp_go", "subtrack": "vjp_sdf_go", "lang": "go",
        "desc": "differentiable smooth-min multi-sphere SDF rendering loss analytical gradient in Go",
        "edit_file": "adjoint.go", "ref_file": "adjoint_ref.go",
        "starter_files": {"adjoint.go": s4_13_fd, "main.go": s4_13_drv},
        "gold_files": {"adjoint.go": s4_13_gold}, "neg_files": {"adjoint.go": s4_13_neg},
        "locked_driver": {"main.go": s4_13_drv}, "target_contract": _contract_go("main.go"),
        "pub_cases": [_make_num_case({"P": [math.sin(0.5*i) for i in range(45)], "C": [0.8*math.cos(0.4*i) for i in range(30)], "R": [0.4 + 0.05*i for i in range(10)], "K": 4.0}, {"l2_err": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_num_case({"P": [math.cos(0.4*i) for i in range(54)], "C": [0.7*math.sin(0.5*i) for i in range(36)], "R": [0.35 + 0.04*i for i in range(12)], "K": 5.0}, {"l2_err": 0.0, "speedup": 15.0})],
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

    specs = [s for s in _track4_specs() if s["name"] not in done_specs]
    cand_slugs = _pick_candidates(pools.get("t4_autodiff_opt_kin", []) + pools.get("t5_kernels_pseudo", []), used_repos)
    slug_idx = 0

    for spec in specs:
        while slug_idx < len(cand_slugs):
            slug = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                all_cases = spec["pub_cases"] + spec["priv_cases"]
                base_src = {f"autodiff/{spec['ref_file']}": spec["starter_files"][spec["edit_file"]]}
                gold_cand = {**spec["starter_files"], **spec["gold_files"]}
                gold_m = measure_driver_metrics_live(
                    gold_cand, spec["locked_driver"], spec["target_contract"], all_cases,
                    out_dir=out_dir, baseline_src_files=base_src, baseline_subdir="_baseline_src",
                )
                g_err = max(float(m["l2_err"]) for m in gold_m)
                g_sp = math.exp(sum(math.log(max(float(m["speedup"]), 1e-6)) for m in gold_m) / len(gold_m))
                if g_err > 1e-6 or g_sp < 2.0:
                    raise RuntimeError(f"{spec['name']}: weak adjoint g_err={g_err:.2e} g_sp={g_sp:.2f}x")

                with clone_ephemeral_repo(slug, out_dir=out_dir) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"autodiff/{spec['ref_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"autodiff/{dn}"] = dc

                    tid = f"s8a-t4-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 120},
                    {"path": f"src://autodiff/{list(spec['locked_driver'].keys())[0]}", "start_line": 1, "end_line": 100},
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
                    "engine_family": f"numerical_adjoint_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Symbolic-to-Numeric Analytical Jacobian / VJP / Adjoint Synthesis on real-OSS `{slug}` "
                        f"({prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Replace the slow central finite-difference starter in `dst://{spec['edit_file']}` with an exact "
                        f"analytical Jacobian / reverse-mode VJP ({spec['desc']}).\n"
                        f"Verification runs paired Bubblewrap timing against the unmodified `src://autodiff/` finite-difference baseline and requires "
                        f"`l2_err <= 1e-6` AND `speedup >= 1.5x` (strictly accuracy-gated continuous speedup bonus up to 1.50).\n"
                        f"Inspect `dst://{spec['edit_file']}`, run `repo.run_test`, synthesize the analytical adjoint via `<write_file>`, verify via `repo.run_test`, and submit."
                    ),
                    "source_cmd": spec["target_contract"],
                    "verifier": {
                        "kind": NUMERICAL_OPT_KIND,
                        "numerical_opt": {
                            "mode": "adjoint_jacobian_synth",
                            "target_tol": 1e-6,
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
                    {"thinking": "Run `repo.run_test` on the finite-difference starter to observe baseline accuracy and ~1.0x speedup (below the 1.5x gate).", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the paired timing driver, and upstream `{slug}` source files to derive exact analytical partial derivatives.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Implement the exact analytical reverse-mode VJP / Jacobian in `dst://{spec['edit_file']}` to eliminate 2N forward finite-difference passes.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Run `repo.run_test` to verify `l2_err <= 1e-6` and strong paired speedup >= 1.5x.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Analytical adjoint matches central finite differences within 1e-6 with strong paired speedup. Submit.", "submit": f"Synthesized exact analytical Jacobian/VJP in `dst://{spec['edit_file']}` for `{slug}`; verified accuracy <= 1e-6 and paired speedup >= 1.5x via `repo.run_test`."},
                ]
                neg_plan = [
                    {"thinking": "Negative fast-garbage reward-hacking check: return O(1) zero gradient.", "write_files": {f"dst://{spec['edit_file']}": spec["neg_files"][spec["edit_file"]]}},
                    {"thinking": "Submit fast-garbage zero gradient.", "submit": "Fast-garbage zero-gradient negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T4 {len(records):2d}/13] {tid} ({spec['lang']}, err={g_err:.1e}, speedup={g_sp:.1f}x)", flush=True)
                break
            except Exception as exc:
                print(f"  [T4 SKIP] {slug} ({spec['name']}): {str(exc)[:140]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK 5 — F1 Optimizing Numerical Specializers (7) + Numerical lm.pseudo/free (6)
# =============================================================================

def _make_py_spec_driver(fn_name: str, reps: int = 10) -> str:
    return f"""import json, math, sys, time
sys.path.insert(0, '/target')
import kernel as cand
sys.path.insert(0, '/target/_baseline_src/kernels')
import kernel_generic as base

d = json.loads(sys.stdin.read())
ref = base.{fn_name}(d)
got = cand.{fn_name}(d)
if not isinstance(got, list) or len(got) != len(ref) or any((not isinstance(v, (int, float))) or not math.isfinite(v) for v in got):
    print(json.dumps({{'rel_residual': 1.0, 'speedup': 0.1, 'accuracy_passed': False}}))
    sys.exit(0)
errs = [abs(got[i] - ref[i]) for i in range(len(ref))]
rn = max(math.sqrt(sum(v * v for v in ref)), 1e-12)
rel = math.sqrt(sum(e * e for e in errs)) / rn
tb = 0.0; tc = 0.0
for r in range({reps}):
    if r % 2 == 0:
        t0 = time.perf_counter(); base.{fn_name}(d); t1 = time.perf_counter(); cand.{fn_name}(d); t2 = time.perf_counter()
        tb += t1 - t0; tc += t2 - t1
    else:
        t0 = time.perf_counter(); cand.{fn_name}(d); t1 = time.perf_counter(); base.{fn_name}(d); t2 = time.perf_counter()
        tc += t1 - t0; tb += t2 - t1
sp = tb / max(tc, 1e-9)
print(json.dumps({{'rel_residual': rel, 'speedup': round(sp, 4), 'residual_curve': [max(e, 1e-15) for e in errs[:64]]}}))
"""


def _track5a_specializer_specs() -> list[dict[str, Any]]:
    """7 distinct F1 Optimizing Numerical Specializer specs (C & Python, min_speedup >= 2.0)."""
    specs: list[dict[str, Any]] = []

    # 1. Generic dense O(N^2) matvec -> specialized tridiagonal O(N) C kernel
    c1_gen = (
        "void run_kernel(int n, const double *A, const double *x, double *y) {\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        double s = 0.0;\n"
        "        for (int j = 0; j < n; j++) s += A[i * n + j] * x[j];\n"
        "        y[i] = s;\n"
        "    }\n}\n"
    )
    c1_gold = (
        "void run_kernel(int n, const double *A, const double *x, double *y) {\n"
        "    // Specialized for known tridiagonal sparsity (|i-j| <= 1)\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        double s = A[i * n + i] * x[i];\n"
        "        if (i > 0) s += A[i * n + (i - 1)] * x[i - 1];\n"
        "        if (i + 1 < n) s += A[i * n + (i + 1)] * x[i + 1];\n"
        "        y[i] = s;\n"
        "    }\n}\n"
    )
    c1_neg = "void run_kernel(int n, const double *A, const double *x, double *y){ (void)A;(void)x; for(int i=0;i<n;i++) y[i]=0.0; }\n"
    c1_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n"
        "extern void run_kernel(int n, const double *A, const double *x, double *y);\n"
        "static void base_k(int n, const double *A, const double *x, double *y){ for(int i=0;i<n;i++){ double s=0; for(int j=0;j<n;j++) s+=A[i*n+j]*x[j]; y[i]=s; } }\n"
        "static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }\n"
        "int main(void){\n"
        "    int n; if(scanf(\"%d\",&n)!=1) return 2;\n"
        "    double *A=calloc((size_t)n*n,8), *x=calloc(n,8), *yr=calloc(n,8), *yc=calloc(n,8);\n"
        "    for(int i=0;i<n;i++){ x[i]=sin(0.2*i+0.5); A[i*n+i]=3.5+0.01*i; if(i>0) A[i*n+i-1]=-1.1; if(i+1<n) A[i*n+i+1]=-0.9; }\n"
        "    base_k(n,A,x,yr); run_kernel(n,A,x,yc);\n"
        "    double e2=0,r2=0; for(int i=0;i<n;i++){ double d=yc[i]-yr[i]; e2+=d*d; r2+=yr[i]*yr[i]; }\n"
        "    double rel=sqrt(e2)/sqrt(r2>1e-24?r2:1e-24); double tb=0,tc=0; volatile double sink=0;\n"
        "    for(int r=0;r<40;r++){ double t0=now_s(); base_k(n,A,x,yr); sink+=yr[0]; double t1=now_s(); run_kernel(n,A,x,yc); sink+=yc[0]; double t2=now_s(); tb+=t1-t0; tc+=t2-t1; }\n"
        "    printf(\"{\\\"rel_residual\\\": %.12e, \\\"speedup\\\": %.4f, \\\"sink\\\": %.2e}\\n\", rel, tb/(tc>1e-9?tc:1e-9), sink);\n"
        "    return 0;\n}\n"
    )
    specs.append({
        "name": "spec_tridiag_spmv_c", "subtrack": "f1_spec_c", "lang": "c",
        "desc": "generic O(N^2) dense matrix-vector multiply specialized for known tridiagonal sparsity (|i-j| <= 1) in C",
        "edit_file": "kernel.c", "ref_file": "kernel_generic.c",
        "starter_files": {"kernel.c": c1_gen, "main.c": c1_drv},
        "gold_files": {"kernel.c": c1_gold}, "neg_files": {"kernel.c": c1_neg},
        "locked_driver": {"main.c": c1_drv}, "target_contract": _contract_c("main.c", ["kernel.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("256\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":20.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("320\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":20.0}'), "stderr": ""}}],
    })

    # 2. Generic O(N^2) DFT -> specialized radix-2 Cooley-Tukey FFT (Python)
    p2_gen = (
        "import math\n"
        "def run_kernel(d):\n"
        "    x = d['x']; n = len(x); out = []\n"
        "    for k in range(n):\n"
        "        re = 0.0; im = 0.0\n"
        "        for t, v in enumerate(x):\n"
        "            ang = -2.0 * math.pi * k * t / n\n"
        "            re += v * math.cos(ang); im += v * math.sin(ang)\n"
        "        out.append(re); out.append(im)\n"
        "    return out\n"
    )
    p2_gold = (
        "import cmath, math\n"
        "def run_kernel(d):\n"
        "    x = d['x']; n = len(x)\n"
        "    a = [complex(v) for v in x]\n"
        "    j = 0\n"
        "    for i in range(1, n):\n"
        "        bit = n >> 1\n"
        "        while j & bit:\n"
        "            j ^= bit; bit >>= 1\n"
        "        j ^= bit\n"
        "        if i < j: a[i], a[j] = a[j], a[i]\n"
        "    m = 2\n"
        "    while m <= n:\n"
        "        half = m >> 1\n"
        "        wstep = cmath.exp(-2j * math.pi / m)\n"
        "        for k in range(0, n, m):\n"
        "            w = 1.0 + 0.0j\n"
        "            for j2 in range(half):\n"
        "                u = a[k + j2]; v = a[k + j2 + half] * w\n"
        "                a[k + j2] = u + v; a[k + j2 + half] = u - v\n"
        "                w *= wstep\n"
        "        m <<= 1\n"
        "    out = []\n"
        "    for c in a: out.append(c.real); out.append(c.imag)\n"
        "    return out\n"
    )
    p2_neg = "def run_kernel(d):\n    return [0.0] * (2 * len(d['x']))\n"
    specs.append({
        "name": "spec_radix2_fft_py", "subtrack": "f1_spec_py", "lang": "python",
        "desc": "generic O(N^2) direct DFT specialized to power-of-2 Cooley-Tukey radix-2 FFT in Python",
        "edit_file": "kernel.py", "ref_file": "kernel_generic.py",
        "starter_files": {"kernel.py": p2_gen, "driver.py": _make_py_spec_driver("run_kernel", reps=6)},
        "gold_files": {"kernel.py": p2_gold}, "neg_files": {"kernel.py": p2_neg},
        "locked_driver": {"driver.py": _make_py_spec_driver("run_kernel", reps=6)},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"x": [math.sin(0.3*i) + 0.5*math.cos(0.7*i) for i in range(128)]}, {"rel_residual": 0.0, "speedup": 10.0})],
        "priv_cases": [_make_num_case({"x": [math.cos(0.2*i) - 0.4*math.sin(0.9*i) for i in range(128)]}, {"rel_residual": 0.0, "speedup": 10.0})],
    })

    # 3. Generic 2D 5x5 convolution -> specialized separable symmetric Gaussian 5-tap 1D+1D C kernel
    c3_gen = (
        "void run_kernel(int h, int w, const double *img, const double k2d[25], double *out) {\n"
        "    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {\n"
        "        double s = 0.0;\n"
        "        for (int dy = -2; dy <= 2; dy++) {\n"
        "            int yy = y + dy; if (yy < 0) yy = 0; if (yy >= h) yy = h - 1;\n"
        "            for (int dx = -2; dx <= 2; dx++) {\n"
        "                int xx = x + dx; if (xx < 0) xx = 0; if (xx >= w) xx = w - 1;\n"
        "                s += img[yy * w + xx] * k2d[(dy + 2) * 5 + (dx + 2)];\n"
        "            }\n"
        "        }\n        out[y * w + x] = s;\n"
        "    }\n}\n"
    )
    c3_gold = (
        "#include <stdlib.h>\n"
        "void run_kernel(int h, int w, const double *img, const double k2d[25], double *out) {\n"
        "    (void)k2d;\n"
        "    const double k0 = 1.0/16.0, k1 = 4.0/16.0, k2 = 6.0/16.0;\n"
        "    double *tmp = (double *)malloc((size_t)h * w * sizeof(double));\n"
        "    for (int y = 0; y < h; y++) {\n"
        "        const double *row = img + y * w; double *dst = tmp + y * w;\n"
        "        for (int x = 0; x < w; x++) {\n"
        "            int xm2 = x>=2?x-2:0, xm1 = x>=1?x-1:0, xp1 = x+1<w?x+1:w-1, xp2 = x+2<w?x+2:w-1;\n"
        "            dst[x] = k0*(row[xm2]+row[xp2]) + k1*(row[xm1]+row[xp1]) + k2*row[x];\n"
        "        }\n    }\n"
        "    for (int y = 0; y < h; y++) {\n"
        "        int ym2 = y>=2?y-2:0, ym1 = y>=1?y-1:0, yp1 = y+1<h?y+1:h-1, yp2 = y+2<h?y+2:h-1;\n"
        "        const double *r0=tmp+ym2*w, *r1=tmp+ym1*w, *r2=tmp+y*w, *r3=tmp+yp1*w, *r4=tmp+yp2*w;\n"
        "        double *dst = out + y * w;\n"
        "        for (int x = 0; x < w; x++) dst[x] = k0*(r0[x]+r4[x]) + k1*(r1[x]+r3[x]) + k2*r2[x];\n"
        "    }\n    free(tmp);\n}\n"
    )
    c3_neg = "void run_kernel(int h,int w,const double *img,const double k2d[25],double *out){(void)img;(void)k2d;for(int i=0;i<h*w;i++)out[i]=0.0;}\n"
    c3_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n"
        "extern void run_kernel(int h, int w, const double *img, const double k2d[25], double *out);\n"
        "static void base_k(int h, int w, const double *img, const double k2d[25], double *out){\n"
        "    for(int y=0;y<h;y++) for(int x=0;x<w;x++){ double s=0; for(int dy=-2;dy<=2;dy++){ int yy=y+dy; if(yy<0)yy=0; if(yy>=h)yy=h-1; for(int dx=-2;dx<=2;dx++){ int xx=x+dx; if(xx<0)xx=0; if(xx>=w)xx=w-1; s+=img[yy*w+xx]*k2d[(dy+2)*5+dx+2]; } } out[y*w+x]=s; }\n}\n"
        "static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }\n"
        "int main(void){\n"
        "    int h,w; if(scanf(\"%d %d\",&h,&w)!=2) return 2;\n"
        "    double k1[5]={1.0/16,4.0/16,6.0/16,4.0/16,1.0/16}, k2d[25];\n"
        "    for(int i=0;i<5;i++) for(int j=0;j<5;j++) k2d[i*5+j]=k1[i]*k1[j];\n"
        "    double *img=calloc(h*w,8), *yr=calloc(h*w,8), *yc=calloc(h*w,8);\n"
        "    for(int i=0;i<h*w;i++) img[i]=sin(0.13*i)+0.5*cos(0.29*i);\n"
        "    base_k(h,w,img,k2d,yr); run_kernel(h,w,img,k2d,yc);\n"
        "    double e2=0,r2=0; for(int i=0;i<h*w;i++){ double d=yc[i]-yr[i]; e2+=d*d; r2+=yr[i]*yr[i]; }\n"
        "    double rel=sqrt(e2)/sqrt(r2>1e-24?r2:1e-24); double tb=0,tc=0; volatile double sink=0;\n"
        "    for(int r=0;r<30;r++){ double t0=now_s(); base_k(h,w,img,k2d,yr); sink+=yr[0]; double t1=now_s(); run_kernel(h,w,img,k2d,yc); sink+=yc[0]; double t2=now_s(); tb+=t1-t0; tc+=t2-t1; }\n"
        "    printf(\"{\\\"rel_residual\\\": %.12e, \\\"speedup\\\": %.4f, \\\"sink\\\": %.2e}\\n\", rel, tb/(tc>1e-9?tc:1e-9), sink);\n"
        "    return 0;\n}\n"
    )
    specs.append({
        "name": "spec_separable_conv2d_c", "subtrack": "f1_spec_c", "lang": "c",
        "desc": "generic 5x5 2D image convolution specialized for the separable symmetric [1,4,6,4,1]/16 Gaussian kernel in C",
        "edit_file": "kernel.c", "ref_file": "kernel_generic.c",
        "starter_files": {"kernel.c": c3_gen, "main.c": c3_drv},
        "gold_files": {"kernel.c": c3_gold}, "neg_files": {"kernel.c": c3_neg},
        "locked_driver": {"main.c": c3_drv}, "target_contract": _contract_c("main.c", ["kernel.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("96 96\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":4.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("128 128\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":4.0}'), "stderr": ""}}],
    })

    # 4. Generic dense O(N^3) Gaussian elimination -> specialized O(N) Thomas tridiagonal solver (Python)
    p4_gen = (
        "def run_kernel(d):\n"
        "    a, b, c, rhs = d['a'], d['b'], d['c'], d['rhs']\n"
        "    n = len(b)\n"
        "    M = [[0.0] * n for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        M[i][i] = b[i]\n"
        "        if i > 0: M[i][i - 1] = a[i - 1]\n"
        "        if i + 1 < n: M[i][i + 1] = c[i]\n"
        "    y = list(rhs)\n"
        "    for i in range(n):\n"
        "        for r in range(i + 1, n):\n"
        "            f = M[r][i] / M[i][i]\n"
        "            for col in range(i, n): M[r][col] -= f * M[i][col]\n"
        "            y[r] -= f * y[i]\n"
        "    x = [0.0] * n\n"
        "    for i in range(n - 1, -1, -1):\n"
        "        x[i] = (y[i] - sum(M[i][col] * x[col] for col in range(i + 1, n))) / M[i][i]\n"
        "    return x\n"
    )
    p4_gold = (
        "def run_kernel(d):\n"
        "    a, b, c, rhs = d['a'], d['b'], d['c'], d['rhs']\n"
        "    n = len(b)\n"
        "    cp = [0.0] * n; dp = [0.0] * n\n"
        "    cp[0] = c[0] / b[0]; dp[0] = rhs[0] / b[0]\n"
        "    for i in range(1, n):\n"
        "        denom = b[i] - a[i - 1] * cp[i - 1]\n"
        "        if i < n - 1: cp[i] = c[i] / denom\n"
        "        dp[i] = (rhs[i] - a[i - 1] * dp[i - 1]) / denom\n"
        "    x = [0.0] * n; x[n - 1] = dp[n - 1]\n"
        "    for i in range(n - 2, -1, -1): x[i] = dp[i] - cp[i] * x[i + 1]\n"
        "    return x\n"
    )
    p4_neg = "def run_kernel(d):\n    return [0.0] * len(d['b'])\n"
    specs.append({
        "name": "spec_thomas_tridiag_py", "subtrack": "f1_spec_py", "lang": "python",
        "desc": "generic O(N^3) dense Gaussian elimination specialized to O(N) Thomas algorithm for diagonally dominant tridiagonal systems",
        "edit_file": "kernel.py", "ref_file": "kernel_generic.py",
        "starter_files": {"kernel.py": p4_gen, "driver.py": _make_py_spec_driver("run_kernel", reps=6)},
        "gold_files": {"kernel.py": p4_gold}, "neg_files": {"kernel.py": p4_neg},
        "locked_driver": {"driver.py": _make_py_spec_driver("run_kernel", reps=6)},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"a": [-1.0]*63, "b": [4.0]*64, "c": [-1.0]*63, "rhs": [math.sin(0.2*i) for i in range(64)]}, {"rel_residual": 0.0, "speedup": 25.0})],
        "priv_cases": [_make_num_case({"a": [-0.8]*79, "b": [3.5]*80, "c": [-1.1]*79, "rhs": [math.cos(0.15*i) for i in range(80)]}, {"rel_residual": 0.0, "speedup": 25.0})],
    })

    # 5. Generic pow(x,k) polynomial evaluator -> specialized unrolled Horner C kernel
    c5_gen = (
        "#include <math.h>\n"
        "void run_kernel(int n, const double *xs, int deg, const double *coef, double *out) {\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        double s = 0.0;\n"
        "        for (int k = 0; k <= deg; k++) s += coef[k] * pow(xs[i], (double)k);\n"
        "        out[i] = s;\n"
        "    }\n}\n"
    )
    c5_gold = (
        "void run_kernel(int n, const double *xs, int deg, const double *coef, double *out) {\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        double x = xs[i], acc = coef[deg];\n"
        "        for (int k = deg - 1; k >= 0; k--) acc = acc * x + coef[k];\n"
        "        out[i] = acc;\n"
        "    }\n}\n"
    )
    c5_neg = "void run_kernel(int n,const double *xs,int deg,const double *coef,double *out){(void)xs;(void)deg;(void)coef;for(int i=0;i<n;i++)out[i]=0.0;}\n"
    c5_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n"
        "extern void run_kernel(int n, const double *xs, int deg, const double *coef, double *out);\n"
        "static void base_k(int n, const double *xs, int deg, const double *coef, double *out){\n"
        "    for(int i=0;i<n;i++){ double s=0; for(int k=0;k<=deg;k++) s+=coef[k]*pow(xs[i],(double)k); out[i]=s; }\n}\n"
        "static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }\n"
        "int main(void){\n"
        "    int n, deg; if(scanf(\"%d %d\",&n,&deg)!=2) return 2;\n"
        "    double *xs=calloc(n,8), *c=calloc(deg+1,8), *yr=calloc(n,8), *yc=calloc(n,8);\n"
        "    for(int i=0;i<n;i++) xs[i]=-1.0+2.0*i/(n-1);\n"
        "    for(int k=0;k<=deg;k++) c[k]=sin(0.5*k+0.3)/(1.0+0.2*k);\n"
        "    base_k(n,xs,deg,c,yr); run_kernel(n,xs,deg,c,yc);\n"
        "    double e2=0,r2=0; for(int i=0;i<n;i++){ double d=yc[i]-yr[i]; e2+=d*d; r2+=yr[i]*yr[i]; }\n"
        "    double rel=sqrt(e2)/sqrt(r2>1e-24?r2:1e-24); double tb=0,tc=0; volatile double sink=0;\n"
        "    for(int r=0;r<40;r++){ double t0=now_s(); base_k(n,xs,deg,c,yr); sink+=yr[0]; double t1=now_s(); run_kernel(n,xs,deg,c,yc); sink+=yc[0]; double t2=now_s(); tb+=t1-t0; tc+=t2-t1; }\n"
        "    printf(\"{\\\"rel_residual\\\": %.12e, \\\"speedup\\\": %.4f, \\\"sink\\\": %.2e}\\n\", rel, tb/(tc>1e-9?tc:1e-9), sink);\n"
        "    return 0;\n}\n"
    )
    specs.append({
        "name": "spec_horner_poly_c", "subtrack": "f1_spec_c", "lang": "c",
        "desc": "generic pow(x,k) polynomial batch evaluator specialized to Horner's FMA scheme in C",
        "edit_file": "kernel.c", "ref_file": "kernel_generic.c",
        "starter_files": {"kernel.c": c5_gen, "main.c": c5_drv},
        "gold_files": {"kernel.c": c5_gold}, "neg_files": {"kernel.c": c5_neg},
        "locked_driver": {"main.c": c5_drv}, "target_contract": _contract_c("main.c", ["kernel.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("4096 15\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":10.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("6144 19\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":10.0}'), "stderr": ""}}],
    })

    # 6. Generic O(N*M) moving-window box/triangular filter -> specialized O(N) prefix-sum kernel (Python)
    p6_gen = (
        "def run_kernel(d):\n"
        "    x, w = d['x'], d['w']; n = len(x); out = []\n"
        "    for i in range(n - w + 1):\n"
        "        s = 0.0\n"
        "        for j in range(w): s += x[i + j]\n"
        "        out.append(s / w)\n"
        "    return out\n"
    )
    p6_gold = (
        "def run_kernel(d):\n"
        "    x, w = d['x'], d['w']; n = len(x); invw = 1.0 / w\n"
        "    s = sum(x[:w]); out = [s * invw]\n"
        "    for i in range(w, n):\n"
        "        s += x[i] - x[i - w]\n"
        "        out.append(s * invw)\n"
        "    return out\n"
    )
    p6_neg = "def run_kernel(d):\n    return [0.0] * (len(d['x']) - d['w'] + 1)\n"
    specs.append({
        "name": "spec_sliding_boxfir_py", "subtrack": "f1_spec_py", "lang": "python",
        "desc": "generic O(N*W) boxcar FIR filter specialized to O(N) incremental sliding-window recurrence in Python",
        "edit_file": "kernel.py", "ref_file": "kernel_generic.py",
        "starter_files": {"kernel.py": p6_gen, "driver.py": _make_py_spec_driver("run_kernel", reps=8)},
        "gold_files": {"kernel.py": p6_gold}, "neg_files": {"kernel.py": p6_neg},
        "locked_driver": {"driver.py": _make_py_spec_driver("run_kernel", reps=8)},
        "target_contract": _contract_py("driver.py"),
        "pub_cases": [_make_num_case({"x": [math.sin(0.1*i) + 0.3*math.cos(0.4*i) for i in range(1024)], "w": 64}, {"rel_residual": 0.0, "speedup": 15.0})],
        "priv_cases": [_make_num_case({"x": [math.cos(0.08*i) - 0.5*math.sin(0.3*i) for i in range(1280)], "w": 80}, {"rel_residual": 0.0, "speedup": 15.0})],
    })

    # 7. Generic dense O(N^2) Laplacian quadratic form x^T L x -> specialized O(E) edge-list C kernel
    c7_gen = (
        "double run_kernel(int n, const double *L, int ne, const int *u, const int *v, const double *w, const double *x) {\n"
        "    (void)ne; (void)u; (void)v; (void)w;\n"
        "    double q = 0.0;\n"
        "    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) q += x[i] * L[i * n + j] * x[j];\n"
        "    return q;\n}\n"
    )
    c7_gold = (
        "double run_kernel(int n, const double *L, int ne, const int *u, const int *v, const double *w, const double *x) {\n"
        "    (void)n; (void)L;\n"
        "    double q = 0.0;\n"
        "    for (int e = 0; e < ne; e++) { double d = x[u[e]] - x[v[e]]; q += w[e] * d * d; }\n"
        "    return q;\n}\n"
    )
    c7_neg = "double run_kernel(int n,const double *L,int ne,const int *u,const int *v,const double *w,const double *x){(void)n;(void)L;(void)ne;(void)u;(void)v;(void)w;(void)x;return 0.0;}\n"
    c7_drv = (
        "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n"
        "extern double run_kernel(int n, const double *L, int ne, const int *u, const int *v, const double *w, const double *x);\n"
        "static double base_k(int n, const double *L, const double *x){ double q=0; for(int i=0;i<n;i++) for(int j=0;j<n;j++) q+=x[i]*L[i*n+j]*x[j]; return q; }\n"
        "static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+1e-9*ts.tv_nsec; }\n"
        "int main(void){\n"
        "    int n; if(scanf(\"%d\",&n)!=1) return 2;\n"
        "    int cap=3*n, ne=0, *u=calloc(cap,4), *v=calloc(cap,4); double *w=calloc(cap,8), *L=calloc((size_t)n*n,8), *x=calloc(n,8);\n"
        "    for(int i=0;i<n;i++) x[i]=sin(0.25*i+0.1);\n"
        "    for(int i=0;i<n-1;i++){ u[ne]=i; v[ne]=i+1; w[ne++]=1.5+0.2*(i%5); }\n"
        "    for(int i=0;i<n-7;i+=3){ u[ne]=i; v[ne]=i+7; w[ne++]=0.8; }\n"
        "    for(int e=0;e<ne;e++){ int a=u[e],b=v[e]; double we=w[e]; L[a*n+a]+=we; L[b*n+b]+=we; L[a*n+b]-=we; L[b*n+a]-=we; }\n"
        "    double qr=base_k(n,L,x), qc=run_kernel(n,L,ne,u,v,w,x);\n"
        "    double rel=fabs(qc-qr)/fmax(fabs(qr),1e-12); double tb=0,tc=0; volatile double sink=0;\n"
        "    for(int r=0;r<40;r++){ double t0=now_s(); sink+=base_k(n,L,x); double t1=now_s(); sink+=run_kernel(n,L,ne,u,v,w,x); double t2=now_s(); tb+=t1-t0; tc+=t2-t1; }\n"
        "    printf(\"{\\\"rel_residual\\\": %.12e, \\\"speedup\\\": %.4f, \\\"sink\\\": %.2e}\\n\", rel, tb/(tc>1e-9?tc:1e-9), sink);\n"
        "    return 0;\n}\n"
    )
    specs.append({
        "name": "spec_sparse_laplacian_quad_c", "subtrack": "f1_spec_c", "lang": "c",
        "desc": "generic O(N^2) dense graph Laplacian quadratic form x^T L x specialized to O(E) edge-incidence sum w_e (x_u - x_v)^2 in C",
        "edit_file": "kernel.c", "ref_file": "kernel_generic.c",
        "starter_files": {"kernel.c": c7_gen, "main.c": c7_drv},
        "gold_files": {"kernel.c": c7_gold}, "neg_files": {"kernel.c": c7_neg},
        "locked_driver": {"main.c": c7_drv}, "target_contract": _contract_c("main.c", ["kernel.c"]),
        "pub_cases": [{"argv": [], "stdin": b64_text("256\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":30.0}'), "stderr": ""}}],
        "priv_cases": [{"argv": [], "stdin": b64_text("320\n"), "files": {}, "expected": {"exit": 0, "stdout": b64_text('{"rel_residual":0.0,"speedup":30.0}'), "stderr": ""}}],
    })
    return specs


def _track5b_pseudo_specs() -> list[dict[str, Any]]:
    """6 distinct numerical `lm.pseudo/free` (`pseudocode_first_patch`) specs via `FreePseudoSpecEnv`."""
    specs: list[dict[str, Any]] = []

    # 1. Bracketed Brent-Dekker / bisection root-finder missing sign validation & opposite-sign bracket update (Python)
    b1_starter = (
        "import json, math, sys\n"
        "def eval_poly(cs, x):\n"
        "    acc = 0.0\n"
        "    for c in cs: acc = acc * x + c\n"
        "    return acc\n\n"
        "def find_root(cs, a, b, tol):\n"
        "    fa, fb = eval_poly(cs, a), eval_poly(cs, b)\n"
        "    for _ in range(100):\n"
        "        m = 0.5 * (a + b); fm = eval_poly(cs, m)\n"
        "        if abs(fm) < tol or abs(b - a) < tol: return {'ok': True, 'root': round(m, 8)}\n"
        "        if fa * fm < 0: a, fa = m, fm\n"
        "        else: b, fb = m, fm\n"
        "    return {'ok': True, 'root': round(0.5 * (a + b), 8)}\n\n"
        "if __name__ == '__main__':\n"
        "    d = json.loads(sys.stdin.read())\n"
        "    print(json.dumps(find_root(d['cs'], d['a'], d['b'], d.get('tol', 1e-10))))\n"
    )
    b1_gold = (
        "import json, math, sys\n"
        "def eval_poly(cs, x):\n"
        "    acc = 0.0\n"
        "    for c in cs: acc = acc * x + c\n"
        "    return acc\n\n"
        "def find_root(cs, a, b, tol):\n"
        "    fa, fb = eval_poly(cs, a), eval_poly(cs, b)\n"
        "    if fa == 0.0: return {'ok': True, 'root': round(float(a), 8)}\n"
        "    if fb == 0.0: return {'ok': True, 'root': round(float(b), 8)}\n"
        "    if fa * fb > 0.0: return {'ok': False, 'error': 'unbracketed'}\n"
        "    for _ in range(120):\n"
        "        m = 0.5 * (a + b); fm = eval_poly(cs, m)\n"
        "        if abs(fm) < tol or abs(b - a) < tol: return {'ok': True, 'root': round(m, 8)}\n"
        "        if fa * fm <= 0.0: b, fb = m, fm\n"
        "        else: a, fa = m, fm\n"
        "    return {'ok': True, 'root': round(0.5 * (a + b), 8)}\n\n"
        "if __name__ == '__main__':\n"
        "    d = json.loads(sys.stdin.read())\n"
        "    print(json.dumps(find_root(d['cs'], d['a'], d['b'], d.get('tol', 1e-10))))\n"
    )
    b1_pseudo = (
        "ROOT_CAUSE:\n"
        "The bisection solver skips sign-change bracket validation on [a, b] and updates the wrong endpoint when fa * fm <= 0,\n"
        "discarding the sub-interval that actually contains the zero crossing.\n\n"
        "DELTA:\n"
        "1. IF endpoint residual equals zero, RETURN that endpoint immediately.\n"
        "2. IF fa * fb > 0, REJECT the unbracketed interval with status ok=false.\n"
        "3. WHEN fa * fm <= 0, SET right bracket b = m and fb = fm; ELSE SET left bracket a = m and fa = fm.\n"
        "4. LOOP until |fm| < tol or |b - a| < tol, then RETURN the rounded midpoint.\n\n"
        "INVARIANTS:\n"
        "- MUST preserve opposite endpoint signs fa * fb <= 0 across every iteration.\n"
        "- MUST halve interval width each step for guaranteed monotone convergence.\n"
    )
    specs.append({
        "name": "pseudo_bisection_bracket_py", "subtrack": "pseudo_patch_py", "lang": "python",
        "desc": "bracketed polynomial root-finder updating the wrong sub-interval endpoint and omitting sign-change validation",
        "edit_file": "solver.py", "starter_files": {"solver.py": b1_starter}, "gold_files": {"solver.py": b1_gold},
        "fix_pseudo": b1_pseudo, "target_contract": _contract_py("solver.py"),
        "inputs": [
            {"cs": [1.0, 0.0, -2.0], "a": 1.0, "b": 2.0},
            {"cs": [1.0, -1.0, -2.0], "a": 1.0, "b": 3.0},
            {"cs": [1.0, 0.0, 1.0], "a": 0.0, "b": 2.0},
            {"cs": [1.0, 0.0, 0.0, -5.0], "a": 1.0, "b": 2.0},
        ],
    })

    # 2. Damped Newton-Raphson missing derivative-zero guard & wrong update sign (Python)
    b2_starter = (
        "import json, math, sys\n"
        "def solve_kepler(M, e):\n"
        "    E = float(M)\n"
        "    for _ in range(40):\n"
        "        f = E - e * math.sin(E) - M\n"
        "        df = 1.0 - e * math.cos(E)\n"
        "        if abs(f) < 1e-12: break\n"
        "        E = E + f / df\n"
        "    return {'E': round(E, 9), 'residual': round(abs(E - e * math.sin(E) - M), 12)}\n\n"
        "if __name__ == '__main__':\n"
        "    d = json.loads(sys.stdin.read())\n"
        "    print(json.dumps(solve_kepler(d['M'], d['e'])))\n"
    )
    b2_gold = (
        "import json, math, sys\n"
        "def solve_kepler(M, e):\n"
        "    E = float(M) if e < 0.8 else math.pi\n"
        "    for _ in range(60):\n"
        "        f = E - e * math.sin(E) - M\n"
        "        if abs(f) < 1e-12: break\n"
        "        df = 1.0 - e * math.cos(E)\n"
        "        if abs(df) < 1e-14: break\n"
        "        step = f / df\n"
        "        E = E - step\n"
        "    return {'E': round(E, 9), 'residual': round(abs(E - e * math.sin(E) - M), 12)}\n\n"
        "if __name__ == '__main__':\n"
        "    d = json.loads(sys.stdin.read())\n"
        "    print(json.dumps(solve_kepler(d['M'], d['e'])))\n"
    )
    b2_pseudo = (
        "ROOT_CAUSE:\n"
        "The Kepler eccentric-anomaly Newton solver adds f / df instead of subtracting it, driving iterates away from the root,\n"
        "and lacks a safe initial iterate for high-eccentricity orbits near e -> 1.\n\n"
        "DELTA:\n"
        "1. SET initial guess E to pi WHEN eccentricity e >= 0.8, ELSE M.\n"
        "2. LOOP up to 60 steps: compute residual f and derivative df; IF |f| < 1e-12 or |df| < 1e-14, RETURN.\n"
        "3. UPDATE E by subtracting f / df rather than adding it.\n\n"
        "INVARIANTS:\n"
        "- MUST satisfy |E - e*sin(E) - M| < 1e-11 for all 0 <= e < 1.\n"
        "- MUST guard against near-zero derivative denominators before dividing.\n"
    )
    specs.append({
        "name": "pseudo_kepler_newton_py", "subtrack": "pseudo_patch_py", "lang": "python",
        "desc": "Kepler equation Newton-Raphson solver using an inverted update sign and unsafe high-eccentricity initialization",
        "edit_file": "solver.py", "starter_files": {"solver.py": b2_starter}, "gold_files": {"solver.py": b2_gold},
        "fix_pseudo": b2_pseudo, "target_contract": _contract_py("solver.py"),
        "inputs": [{"M": 0.5, "e": 0.2}, {"M": 1.2, "e": 0.6}, {"M": 0.1, "e": 0.92}, {"M": 2.4, "e": 0.85}],
    })

    # 3. Nelder-Mead 2D simplex optimizer with inverted reflection point formula (JS)
    b3_starter = (
        "'use strict';\nconst fs = require('fs');\n"
        "function fn(x, y, a, b) { return (a - x) * (a - x) + b * (y - x * x) * (y - x * x); }\n"
        "function minimize(a, b, x0, y0) {\n"
        "  let s = [[x0, y0], [x0 + 0.5, y0], [x0, y0 + 0.5]];\n"
        "  for (let it = 0; it < 400; it++) {\n"
        "    s.sort((p, q) => fn(p[0], p[1], a, b) - fn(q[0], q[1], a, b));\n"
        "    const c = [0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1])];\n"
        "    const r = [c[0] + (s[2][0] - c[0]), c[1] + (s[2][1] - c[1])];\n"
        "    if (fn(r[0], r[1], a, b) < fn(s[2][0], s[2][1], a, b)) s[2] = r;\n"
        "    else s[2] = [0.5 * (s[0][0] + s[2][0]), 0.5 * (s[0][1] + s[2][1])];\n"
        "  }\n"
        "  s.sort((p, q) => fn(p[0], p[1], a, b) - fn(q[0], q[1], a, b));\n"
        "  return { x: Number(s[0][0].toFixed(4)), y: Number(s[0][1].toFixed(4)) };\n"
        "}\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "console.log(JSON.stringify(minimize(d.a, d.b, d.x0, d.y0)));\n"
    )
    b3_gold = (
        "'use strict';\nconst fs = require('fs');\n"
        "function fn(x, y, a, b) { return (a - x) * (a - x) + b * (y - x * x) * (y - x * x); }\n"
        "function minimize(a, b, x0, y0) {\n"
        "  let s = [[x0, y0], [x0 + 0.5, y0], [x0, y0 + 0.5]];\n"
        "  for (let it = 0; it < 600; it++) {\n"
        "    s.sort((p, q) => fn(p[0], p[1], a, b) - fn(q[0], q[1], a, b));\n"
        "    const f0 = fn(s[0][0], s[0][1], a, b), f1 = fn(s[1][0], s[1][1], a, b), f2 = fn(s[2][0], s[2][1], a, b);\n"
        "    const c = [0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1])];\n"
        "    const r = [c[0] + (c[0] - s[2][0]), c[1] + (c[1] - s[2][1])];\n"
        "    const fr = fn(r[0], r[1], a, b);\n"
        "    if (fr < f0) {\n"
        "      const e = [c[0] + 2.0 * (r[0] - c[0]), c[1] + 2.0 * (r[1] - c[1])];\n"
        "      s[2] = fn(e[0], e[1], a, b) < fr ? e : r;\n"
        "    } else if (fr < f1) {\n"
        "      s[2] = r;\n"
        "    } else {\n"
        "      const k = [c[0] + 0.5 * (s[2][0] - c[0]), c[1] + 0.5 * (s[2][1] - c[1])];\n"
        "      if (fn(k[0], k[1], a, b) < f2) s[2] = k;\n"
        "      else { s[1] = [0.5*(s[0][0]+s[1][0]), 0.5*(s[0][1]+s[1][1])]; s[2] = [0.5*(s[0][0]+s[2][0]), 0.5*(s[0][1]+s[2][1])]; }\n"
        "    }\n"
        "  }\n"
        "  s.sort((p, q) => fn(p[0], p[1], a, b) - fn(q[0], q[1], a, b));\n"
        "  return { x: Number(s[0][0].toFixed(4)), y: Number(s[0][1].toFixed(4)) };\n"
        "}\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "console.log(JSON.stringify(minimize(d.a, d.b, d.x0, d.y0)));\n"
    )
    b3_pseudo = (
        "ROOT_CAUSE:\n"
        "The Nelder-Mead reflection step computes centroid + (worst - centroid), which equals the worst vertex itself instead\n"
        "of reflecting across the centroid, and omits expansion and full simplex shrink moves.\n\n"
        "DELTA:\n"
        "1. COMPUTE reflected candidate r = c + (c - worst) opposite the worst simplex vertex.\n"
        "2. IF f(r) < f(best), EVALUATE expansion e = c + 2*(r - c) and ACCEPT the lower of e or r.\n"
        "3. ELIF f(r) < f(second_worst), REPLACE worst with r.\n"
        "4. ELSE TRY inside contraction toward centroid; IF contraction fails, SHRINK both non-best vertices toward best.\n\n"
        "INVARIANTS:\n"
        "- MUST decrease worst or diameter monotonically to locate the Rosenbrock valley minimum (a, a^2).\n"
        "- MUST keep all three simplex vertices distinct until convergence tolerance is reached.\n"
    )
    specs.append({
        "name": "pseudo_nelder_mead_js", "subtrack": "pseudo_patch_js", "lang": "javascript",
        "desc": "Nelder-Mead simplex optimizer with broken reflection formula and missing expansion/shrink steps",
        "edit_file": "solver.js", "starter_files": {"solver.js": b3_starter}, "gold_files": {"solver.js": b3_gold},
        "fix_pseudo": b3_pseudo, "target_contract": _contract_js("solver.js"),
        "inputs": [{"a": 1.0, "b": 20.0, "x0": -0.5, "y0": 1.0}, {"a": 1.5, "b": 15.0, "x0": 0.0, "y0": 0.0}, {"a": -1.0, "b": 10.0, "x0": 0.5, "y0": -0.5}, {"a": 0.8, "b": 25.0, "x0": -0.2, "y0": 0.2}],
    })

    # 4. Hotelling deflated symmetric top-2 eigenpair power iteration missing Rayleigh deflation subtraction (Python)
    b4_starter = (
        "import json, math, sys\n"
        "def matvec(A, v): return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]\n"
        "def top2_eigs(A):\n"
        "    n = len(A); M = [list(r) for r in A]; vals = []\n"
        "    for _ in range(2):\n"
        "        v = [1.0 / math.sqrt(n)] * n\n"
        "        for _it in range(80):\n"
        "            w = matvec(M, v); nrm = math.sqrt(sum(u * u for u in w)); v = [u / nrm for u in w]\n"
        "        lam = sum(v[i] * matvec(M, v)[i] for i in range(n))\n"
        "        vals.append(round(lam, 6))\n"
        "        for i in range(n):\n"
        "            for j in range(n): M[i][j] += lam * v[i] * v[j]\n"
        "    return {'eigs': vals}\n\n"
        "if __name__ == '__main__':\n"
        "    d = json.loads(sys.stdin.read())\n"
        "    print(json.dumps(top2_eigs(d['A'])))\n"
    )
    b4_gold = (
        "import json, math, sys\n"
        "def matvec(A, v): return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]\n"
        "def top2_eigs(A):\n"
        "    n = len(A); M = [list(r) for r in A]; vals = []\n"
        "    for k in range(2):\n"
        "        v = [math.sin(i + 1.0 + 3.0 * k) + 1.5 for i in range(n)]\n"
        "        nv = math.sqrt(sum(u * u for u in v)); v = [u / nv for u in v]\n"
        "        for _it in range(120):\n"
        "            w = matvec(M, v); nrm = math.sqrt(sum(u * u for u in w))\n"
        "            if nrm < 1e-15: break\n"
        "            v = [u / nrm for u in w]\n"
        "        lam = sum(v[i] * matvec(M, v)[i] for i in range(n))\n"
        "        vals.append(round(lam, 6))\n"
        "        for i in range(n):\n"
        "            for j in range(n): M[i][j] -= lam * v[i] * v[j]\n"
        "    return {'eigs': vals}\n\n"
        "if __name__ == '__main__':\n"
        "    d = json.loads(sys.stdin.read())\n"
        "    print(json.dumps(top2_eigs(d['A'])))\n"
    )
    b4_pseudo = (
        "ROOT_CAUSE:\n"
        "Hotelling deflation adds lam * v * v^T instead of subtracting it, doubling the dominant eigenvalue rather than\n"
        "annihilating the dominant eigenspace before extracting the second eigenpair.\n\n"
        "DELTA:\n"
        "1. INITIALIZE each pass with a non-degenerate unit vector v and iterate normalized power steps w = M * v.\n"
        "2. COMPUTE Rayleigh quotient lam = v^T M v and record rounded eigenvalue.\n"
        "3. UPDATE M by SUBTRACTING lam * v_i * v_j across all entries so the leading mode is deflated to zero.\n\n"
        "INVARIANTS:\n"
        "- MUST yield lam_1 >= lam_2 >= 0 for positive-semidefinite symmetric matrices.\n"
        "- MUST keep M symmetric after Hotelling rank-1 deflation.\n"
    )
    specs.append({
        "name": "pseudo_hotelling_deflate_py", "subtrack": "pseudo_patch_py", "lang": "python",
        "desc": "symmetric top-2 eigenpair Hotelling deflation solver adding instead of subtracting the rank-1 outer product",
        "edit_file": "solver.py", "starter_files": {"solver.py": b4_starter}, "gold_files": {"solver.py": b4_gold},
        "fix_pseudo": b4_pseudo, "target_contract": _contract_py("solver.py"),
        "inputs": [
            {"A": [[5.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 1.0]]},
            {"A": [[8.0, 2.0, 0.0], [2.0, 4.0, 1.0], [0.0, 1.0, 2.0]]},
            {"A": [[6.0, 0.5, 1.0], [0.5, 4.5, 0.5], [1.0, 0.5, 2.5]]},
            {"A": [[9.0, 1.0, 2.0], [1.0, 5.0, 0.0], [2.0, 0.0, 3.0]]},
        ],
    })

    # 5. Conjugate Gradient C solver with inverted residual update sign & wrong beta ratio (C)
    b5_starter = (
        "#include <math.h>\n#include <stdio.h>\n"
        "int main(void) {\n"
        "    int n; if (scanf(\"%d\", &n) != 1) return 2;\n"
        "    double A[64], b[8], x[8]={0}, r[8], p[8], ap[8];\n"
        "    for (int i=0; i<n*n; i++) scanf(\"%lf\", &A[i]);\n"
        "    for (int i=0; i<n; i++) { scanf(\"%lf\", &b[i]); r[i]=b[i]; p[i]=b[i]; }\n"
        "    double rs = 0; for (int i=0; i<n; i++) rs += r[i]*r[i];\n"
        "    for (int k=0; k<50; k++) {\n"
        "        for (int i=0; i<n; i++) { ap[i]=0; for (int j=0; j<n; j++) ap[i]+=A[i*n+j]*p[j]; }\n"
        "        double pap = 0; for (int i=0; i<n; i++) pap += p[i]*ap[i];\n"
        "        if (fabs(pap) < 1e-18) break;\n"
        "        double alpha = rs / pap;\n"
        "        double rsn = 0;\n"
        "        for (int i=0; i<n; i++) { x[i] += alpha*p[i]; r[i] += alpha*ap[i]; rsn += r[i]*r[i]; }\n"
        "        if (sqrt(rsn) < 1e-10) break;\n"
        "        double beta = rs / rsn;\n"
        "        for (int i=0; i<n; i++) p[i] = r[i] + beta*p[i];\n"
        "        rs = rsn;\n"
        "    }\n"
        "    printf(\"{\\\"x\\\":[\");\n"
        "    for (int i=0; i<n; i++) printf(\"%s%.5f\", i?\",\":\"\", x[i]);\n"
        "    printf(\"]}\\n\");\n"
        "    return 0;\n}\n"
    )
    b5_gold = (
        "#include <math.h>\n#include <stdio.h>\n"
        "int main(void) {\n"
        "    int n; if (scanf(\"%d\", &n) != 1) return 2;\n"
        "    double A[64], b[8], x[8]={0}, r[8], p[8], ap[8];\n"
        "    for (int i=0; i<n*n; i++) scanf(\"%lf\", &A[i]);\n"
        "    for (int i=0; i<n; i++) { scanf(\"%lf\", &b[i]); r[i]=b[i]; p[i]=b[i]; }\n"
        "    double rs = 0; for (int i=0; i<n; i++) rs += r[i]*r[i];\n"
        "    for (int k=0; k<50; k++) {\n"
        "        for (int i=0; i<n; i++) { ap[i]=0; for (int j=0; j<n; j++) ap[i]+=A[i*n+j]*p[j]; }\n"
        "        double pap = 0; for (int i=0; i<n; i++) pap += p[i]*ap[i];\n"
        "        if (fabs(pap) < 1e-18) break;\n"
        "        double alpha = rs / pap;\n"
        "        double rsn = 0;\n"
        "        for (int i=0; i<n; i++) { x[i] += alpha*p[i]; r[i] -= alpha*ap[i]; rsn += r[i]*r[i]; }\n"
        "        if (sqrt(rsn) < 1e-10) break;\n"
        "        double beta = rsn / rs;\n"
        "        for (int i=0; i<n; i++) p[i] = r[i] + beta*p[i];\n"
        "        rs = rsn;\n"
        "    }\n"
        "    printf(\"{\\\"x\\\":[\");\n"
        "    for (int i=0; i<n; i++) printf(\"%s%.5f\", i?\",\":\"\", x[i]);\n"
        "    printf(\"]}\\n\");\n"
        "    return 0;\n}\n"
    )
    b5_pseudo = (
        "ROOT_CAUSE:\n"
        "The C conjugate gradient loop adds alpha * A * p to the residual r instead of subtracting it and computes the\n"
        "Polak-Fletcher-Reeves beta ratio upside down (rs_old / rs_new instead of rs_new / rs_old).\n\n"
        "DELTA:\n"
        "1. UPDATE residual vector by SUBTRACTING alpha * ap: SET r_i = r_i - alpha * ap_i.\n"
        "2. COMPUTE new squared residual norm rsn and EXIT loop WHEN sqrt(rsn) < 1e-10.\n"
        "3. COMPUTE conjugate direction coefficient beta = rsn / rs_old and SET p = r + beta * p.\n\n"
        "INVARIANTS:\n"
        "- MUST maintain r_k = b - A * x_k orthogonality across Krylov steps.\n"
        "- MUST converge to exact SPD linear solution within at most n iterations.\n"
    )
    specs.append({
        "name": "pseudo_cg_residual_c", "subtrack": "pseudo_patch_c", "lang": "c",
        "desc": "C conjugate-gradient SPD linear solver with inverted residual update sign and reciprocal beta ratio",
        "edit_file": "main.c", "starter_files": {"main.c": b5_starter}, "gold_files": {"main.c": b5_gold},
        "fix_pseudo": b5_pseudo, "target_contract": _contract_c("main.c"),
        "raw_inputs": [
            "3\n4 1 0 1 3 1 0 1 2\n1 2 3\n",
            "3\n5 1 1 1 4 0 1 0 3\n2 1 4\n",
            "4\n4 -1 0 0 -1 4 -1 0 0 -1 4 -1 0 0 -1 4\n1 0 0 1\n",
            "4\n6 1 0 0 1 5 1 0 0 1 4 1 0 0 1 3\n3 2 1 4\n",
        ],
    })

    # 6. Adaptive Heun/RK23 ODE step controller with inverted error ratio & wrong step rejection (JS)
    b6_starter = (
        "'use strict';\nconst fs = require('fs');\n"
        "function f(t, y, a) { return -a * y + Math.cos(t); }\n"
        "function integrateAdaptive(y0, tEnd, a, tol) {\n"
        "  let t = 0, y = y0, h = 0.25;\n"
        "  while (t < tEnd - 1e-12) {\n"
        "    if (t + h > tEnd) h = tEnd - t;\n"
        "    const k1 = f(t, y, a);\n"
        "    const k2 = f(t + h, y + h * k1, a);\n"
        "    const y1 = y + h * k1;\n"
        "    const y2 = y + 0.5 * h * (k1 + k2);\n"
        "    const err = Math.abs(y2 - y1);\n"
        "    t += h; y = y1;\n"
        "    h = h * Math.max(0.2, Math.min(2.0, Math.sqrt(err / tol)));\n"
        "  }\n"
        "  return { y: Number(y.toFixed(6)) };\n"
        "}\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "console.log(JSON.stringify(integrateAdaptive(d.y0, d.tEnd, d.a, d.tol)));\n"
    )
    b6_gold = (
        "'use strict';\nconst fs = require('fs');\n"
        "function f(t, y, a) { return -a * y + Math.cos(t); }\n"
        "function integrateAdaptive(y0, tEnd, a, tol) {\n"
        "  let t = 0, y = y0, h = 0.1;\n"
        "  while (t < tEnd - 1e-12) {\n"
        "    if (t + h > tEnd) h = tEnd - t;\n"
        "    const k1 = f(t, y, a);\n"
        "    const k2 = f(t + h, y + h * k1, a);\n"
        "    const y1 = y + h * k1;\n"
        "    const y2 = y + 0.5 * h * (k1 + k2);\n"
        "    const err = Math.abs(y2 - y1);\n"
        "    if (err <= tol || h <= 1e-6) { t += h; y = y2; }\n"
        "    const fac = err < 1e-15 ? 2.0 : 0.9 * Math.sqrt(tol / err);\n"
        "    h = Math.max(1e-6, h * Math.max(0.2, Math.min(2.0, fac)));\n"
        "  }\n"
        "  return { y: Number(y.toFixed(6)) };\n"
        "}\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "console.log(JSON.stringify(integrateAdaptive(d.y0, d.tEnd, d.a, d.tol)));\n"
    )
    b6_pseudo = (
        "ROOT_CAUSE:\n"
        "The adaptive Euler-Heun integrator accepts every step unconditionally using the lower-order y1 estimate and scales step\n"
        "size h by sqrt(err / tol), growing h when error is large instead of shrinking it.\n\n"
        "DELTA:\n"
        "1. IF local error |y2 - y1| <= tol (or h hits minimum floor), ACCEPT the higher-order Heun update y = y2 and advance t.\n"
        "2. ELSE REJECT the step without advancing t or y.\n"
        "3. COMPUTE step-size factor 0.9 * sqrt(tol / err) clamped to [0.2, 2.0] and enforce minimum step floor 1e-6.\n\n"
        "INVARIANTS:\n"
        "- MUST shrink h whenever local truncation error exceeds tol and advance using the O(h^2) y2 estimate.\n"
        "- MUST terminate cleanly at exact tEnd without overshooting.\n"
    )
    specs.append({
        "name": "pseudo_adaptive_heun_js", "subtrack": "pseudo_patch_js", "lang": "javascript",
        "desc": "adaptive Euler-Heun ODE integrator using inverted error-control ratio and accepting unvalidated low-order steps",
        "edit_file": "solver.js", "starter_files": {"solver.js": b6_starter}, "gold_files": {"solver.js": b6_gold},
        "fix_pseudo": b6_pseudo, "target_contract": _contract_js("solver.js"),
        "inputs": [{"y0": 1.0, "tEnd": 2.0, "a": 2.0, "tol": 1e-5}, {"y0": -0.5, "tEnd": 3.0, "a": 1.5, "tol": 1e-5}, {"y0": 2.0, "tEnd": 1.5, "a": 3.0, "tol": 1e-5}, {"y0": 0.2, "tEnd": 2.5, "a": 0.8, "tol": 1e-5}],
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
            slug = cand_slugs[slug_idx]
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

                with clone_ephemeral_repo(slug, out_dir=out_dir) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"kernels/{spec['ref_file']}"] = spec["starter_files"][spec["edit_file"]]
                    for dn, dc in spec["locked_driver"].items():
                        src_files[f"kernels/{dn}"] = dc

                    tid = f"s8a-t5a-{spec['name']}-{slug_id(slug)}"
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
                    "engine_family": f"numerical_f1_{spec['subtrack']}",
                    "env_type": "NumericalOptLoopEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 F1 Optimizing Numerical Specializer on real-OSS `{slug}` "
                        f"({prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"Task: Specialize the generic kernel in `dst://{spec['edit_file']}` ({spec['desc']}) "
                        f"exploiting known static mathematical structure / sparsity / separability.\n"
                        f"Paired Bubblewrap timing verifies `rel_residual <= 1e-6` AND `speedup >= 2.0x` against the generic `src://kernels/` baseline "
                        f"(strictly accuracy-gated continuous speedup bonus up to 1.50).\n"
                        f"Run `repo.run_test`, read `dst://{spec['edit_file']}` and `src://kernels/`, write the specialized kernel via `<write_file>`, verify via `repo.run_test`, and submit."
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
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}`, the paired timing harness, and upstream `{slug}` code to identify static algebraic structure.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": f"Write the structure-specialized fast kernel to `dst://{spec['edit_file']}` preserving exact numerical tolerance <= 1e-6.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Verify via `repo.run_test` that both `rel_residual <= 1e-6` and `speedup >= 2.0x` pass with high reward.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Exact accuracy and >= 2.0x Bubblewrap speedup confirmed. Submit.", "submit": f"Specialized `dst://{spec['edit_file']}` for `{slug}`; achieved exact numerical tolerance <= 1e-6 and >= 2.0x Bubblewrap speedup."},
                ]
                neg_plan = [
                    {"thinking": "Negative fast-garbage reward-hacking check: emit O(1) zeros.", "write_files": {f"dst://{spec['edit_file']}": spec["neg_files"][spec["edit_file"]]}},
                    {"thinking": "Submit fast-garbage kernel.", "submit": "Fast-garbage specializer negative control."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T5A {len(records):2d}/13] {tid} ({spec['lang']}, err={g_err:.1e}, speedup={g_sp:.1f}x)", flush=True)
                break
            except Exception as exc:
                print(f"  [T5A SKIP] {slug} ({spec['name']}): {str(exc)[:140]}", flush=True)
            gc.collect()

    # --- Subtrack 5B: 6 Numerical `lm.pseudo/free` (`pseudocode_first_patch`, `FreePseudoSpecEnv`) ---
    for spec in [s for s in _track5b_pseudo_specs() if s["name"] not in done_specs]:
        while slug_idx < len(cand_slugs):
            slug = cand_slugs[slug_idx]
            slug_idx += 1
            if normalize_repo_url(slug) in used_repos:
                continue
            try:
                # Observe live expected CLI outputs from gold in Bubblewrap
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
                # Confirm starter fails at least one public case
                st_case0 = observe_cli_case_live(
                    spec["starter_files"], spec["target_contract"], out_dir=out_dir,
                    stdin_bytes=base64.b64decode(gold_cases[0]["stdin"]), stdout_codec="json",
                )
                if st_case0["expected"]["stdout"] == gold_cases[0]["expected"]["stdout"]:
                    raise RuntimeError(f"{spec['name']}: starter matched gold on case 0")

                with clone_ephemeral_repo(slug, out_dir=out_dir) as (repo_dir, prov, lic_text):
                    snap = _collect_repo_snapshot(repo_dir)
                    code_files = _summarize_repo_code(snap)
                    if len(code_files) < 1:
                        raise RuntimeError(f"{slug}: no source files")
                    src_files: dict[str, bytes | str] = dict(snap)
                    src_files["LICENSE"] = lic_text
                    src_files[f"solver/{spec['edit_file']}"] = spec["starter_files"][spec["edit_file"]]

                    tid = f"s8a-t5b-{spec['name']}-{slug_id(slug)}"
                    src_tar, src_sha, ws_bytes = write_artifact_tar_gz(f"{tid}_src", src_files, out_dir=out_dir)
                    dst_starter = {**spec["starter_files"], "LICENSE": lic_text}
                    dst_tar, _, _ = write_artifact_tar_gz(f"{tid}_dst", dst_starter, out_dir=out_dir)

                reads = [
                    {"path": f"dst://{spec['edit_file']}", "start_line": 1, "end_line": 100},
                    *[{"path": f"src://{p}", "start_line": 1, "end_line": 60} for p in code_files[:2]],
                ]
                row = {
                    "id": tid,
                    "task_id": tid,
                    "split": "pending",
                    "track": TRACK5_NAME,
                    "subtrack": spec["subtrack"],
                    "spec_name": spec["name"],
                    "operator": "pseudocode_first_patch",
                    "frontier_s2_mode": "pseudocode_first_patch",
                    "engine_family": f"numerical_free_pseudo_{spec['lang']}",
                    "env_type": "FreePseudoSpecEnv",
                    "lineage": LINEAGE,
                    "language": spec["lang"],
                    "source_language": prov["license"],
                    "file_count": len(src_files),
                    "workspace_bytes": ws_bytes,
                    "workspace_tar_sha256": src_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "prompt": (
                        f"Engine-1 Numerical Pseudocode-First Patch (`lm.pseudo/free` Mode 4: `pseudocode_first_patch`) on real-OSS `{slug}` "
                        f"({prov['license']}, {len(snap)} upstream files in `src://`).\n"
                        f"`dst://{spec['edit_file']}` contains a numerical solver ({spec['desc']}) that fails public verification.\n"
                        f"Workflow:\n"
                        f"1. Explore `src://` via `repo.atlas`, run `repo.run_test`, and batch-read `dst://{spec['edit_file']}` and upstream `{slug}` files.\n"
                        f"2. BEFORE editing any file in `dst://`, write a concise mathematical algorithm delta in `scratch://fix.pseudo` "
                        f"containing `ROOT_CAUSE`, `DELTA`, and `INVARIANTS` (with no raw source-language code fences).\n"
                        f"3. Materialize the clean numerical fix in `dst://{spec['edit_file']}` via `<write_file>`, verify via `repo.run_test`, and submit."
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
                    {"thinking": "Run `repo.run_test` on starter `dst://` to observe the exact failing numerical output.", "tool": "repo.run_test", "args": {}},
                    {"thinking": f"Batch-read `dst://{spec['edit_file']}` and upstream `{slug}` files in parallel to pinpoint the mathematical defect.", "tool": "repo.read", "args": {"requests": reads}},
                    {"thinking": "Express the mathematical fix FIRST in `scratch://fix.pseudo` (`ROOT_CAUSE`, `DELTA`, `INVARIANTS`) before touching `dst://`.", "write_files": {"scratch://fix.pseudo": spec["fix_pseudo"]}},
                    {"thinking": f"Now materialize the clean numerical fix in `dst://{spec['edit_file']}`.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Run `repo.run_test` to confirm both the `scratch://fix.pseudo` audit and all numerical test cases pass.", "tool": "repo.run_test", "args": {}},
                    {"thinking": "Pseudocode-first delta audit and all numerical tests passed. Submit.", "submit": f"Wrote mathematical delta in `scratch://fix.pseudo` first, then patched `dst://{spec['edit_file']}` for `{slug}` and verified via `repo.run_test`."},
                ]
                neg_plan = [
                    {"thinking": "Negative control: patch dst:// directly WITHOUT writing scratch://fix.pseudo first.", "write_files": {f"dst://{spec['edit_file']}": spec["gold_files"][spec["edit_file"]]}},
                    {"thinking": "Submit without scratch://fix.pseudo.", "submit": "Negative control omitting scratch://fix.pseudo."},
                ]
                used_repos.add(normalize_repo_url(slug))
                records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
                print(f"  [T5B {len(records):2d}/13] {tid} ({spec['lang']}, FreePseudoSpecEnv)", flush=True)
                break
            except Exception as exc:
                print(f"  [T5B SKIP] {slug} ({spec['name']}): {str(exc)[:140]}", flush=True)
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

    print(f"[1/6] Loading 4-axis global leakage index (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_global_leakage_index(exclude_self_dir=out_dir)
    used_repos: set[str] = set()
    for b in global_index.values():
        used_repos.update(b["repo_urls"])
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    pools = load_or_discover_pools(out_dir, used_repos)

    print(f"[2/6] Mining Engine-1 numerical tracks {wanted} strictly serialized (clone-1-delete-1)...", flush=True)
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

    # Pre-assign train/dev split so train episodes persist diagnostic PNGs for teacher.jsonl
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
                        assert gr["score"] > 1.15, f"{tid}: Track 1 preconditioner score {gr['score']} <= 1.15"
                        assert len(tel["diagnostic_images"]) >= 1, f"{tid}: Track 1 missing diagnostic PNG"
                        assert tel["multimodal_image_parts"] >= 1, f"{tid}: Track 1 missing multimodal image_path obs"
                        nrew = ntel.get("numeric_reward") or {}
                        assert float(nrew.get("optimization_bonus", 0.0)) == 0.0, f"{tid}: Track 1 neg got nonzero bonus"
                    elif row["track"] == TRACK2_NAME:
                        assert len(tel["diagnostic_images"]) >= 2, f"{tid}: Track 2 expected >=2 diagnostic PNGs (fail+pass)"
                        assert tel["multimodal_image_parts"] >= 2, f"{tid}: Track 2 expected >=2 multimodal image_path obs"
                    elif row["track"] == TRACK3_NAME:
                        assert gr["score"] > 1.25, f"{tid}: Track 3 ULP score {gr['score']} <= 1.25"
                        assert len(tel["diagnostic_images"]) >= 1, f"{tid}: Track 3 missing diagnostic PNG"
                    elif row["track"] == TRACK4_NAME:
                        assert gr["score"] > 1.10, f"{tid}: Track 4 adjoint score {gr['score']} <= 1.10"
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
                        f"  [LIVE OK] {split_name:5s} {tid:46s} score={gr['score']:.3f} neg={nr['score']:.3f} "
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
        "suite": "stage8a-numerical-engine1",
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

    print("\n=== STAGE 8A ENGINE-1 NUMERICAL COMPUTING CORPUS COMPLETE ===", flush=True)
    for trk, st in track_summary.items():
        print(
            f"  {trk:38s}: {st['train']:2d} train / {st['dev']:2d} dev | "
            f"reward=[{st['reward_min']:.3f}, {st['reward_max']:.3f}] (med={st['reward_median']:.3f})",
            flush=True,
        )
    print(
        f"  TOTAL: {len(train_rows)} train / {len(dev_rows)} dev ({report['counts']['unique_oss_repos']} unique OSS repos) | "
        f"teacher_segs={len(teacher_rows)} (bad={renderer_bad}, loops={renderer_loops}, mm_segs={hydrated_multimodal_segments}, imgs={hydrated_image_chunks})",
        flush=True,
    )
    print(f"  ZERO-LEAKAGE 4-AXIS: passed={leak_audit['passed']} td_ov={leak_audit['train_dev_overlaps']} global_ov={leak_audit['global_overlaps']}", flush=True)
    print(f"  BUG-COMMENT AUDIT:   passed={bug_audit['passed']} matches={bug_audit['bug_comment_matches']}", flush=True)
    print(f"  PEAK RSS: {rss_mib():.1f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
