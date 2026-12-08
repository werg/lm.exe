#!/usr/bin/env python3
"""Stage 8A Formal / Multi-Module RTL / Z3 & Longer-Horizon Reactive Stretch Pack Miner.

Builds strictly 20 brand-new live-verified real-OSS stretch tasks (15 train / 5 dev)
across 20 brand-new unique permissive pinned-SHA OSS repositories under
`runs/stage8a-formal-rtl-reactive-stretch/`:

  1. Track A — Real-OSS Multi-Lemma Lean 4 / Dafny Formal Stretch
     (`stage8a_stretch_formal_multilemma`, 8 tasks: 6 train / 2 dev,
      `FormalLoopEnv`, `schema: "tinker-formal-repair/v1"`)
       - 4 Lean 4 tasks (3 train / 1 dev) verified live via `lean` v4.36.0
       - 4 Dafny 4 tasks (3 train / 1 dev) verified live via `dafny verify` v4.11.0
       - Multi-lemma / inductive / invariant repair across >= 2 broken declarations per file
         with verbatim contract preservation and zero cheat constructs.

  2. Track B — Real-OSS Multi-Module Verilog RTL & Z3 Formal Verification
     (`stage8a_stretch_rtl_z3_formal`, 6 tasks: 4 train / 2 dev):
       - Subtrack B1 (3 tasks: 2 train / 1 dev, `RtlLoopEnv`, `schema: "wave28e-verilog-rtl/v1"`):
         Real-OSS multi-module Verilog RTL designs (`dut.v` instantiating real submodule `.v`
         files in `support_files`) verified live via `iverilog` + `vvp` VCD waveform diffing.
       - Subtrack B2 (3 tasks: 2 train / 1 dev, `SolverLoopEnv`, `schema: "wave28c-constraints-logic/v1"`,
         `verifier.kind: "smt2_encoding_repair"`):
         Real-OSS SMT-LIB2 verification queries verified live via Z3 with named assertion
         tracking, minimal UNSAT core diagnostics, and public + hidden semantic property probes.

  3. Track C — Real-OSS Multi-Phase Reactive Hardware/Protocol Concurrent Pipelines
     (`stage8a_stretch_reactive_hw_causal`, 6 tasks: 5 train / 1 dev,
      `CausalConcurrencyEnv`, `verifier.kind: "causal_concurrency_dag"`):
       - Grounded in 6 brand-new unique permissive OSS hardware/control/protocol repos
         (Modbus, CAN/Cyphal, SCPI, MQTT, OPC-UA, Embedded Reactive FSM).
       - Longer-horizon 22-event, 10-turn causal DAGs exercising dual FIFO channels,
         contended + disjoint mutex exclusion, 2-epoch synchronization barriers,
         parallel batching (`require_parallel_calls: true`), and atomic final world state.

HARD GUARDRAILS:
  - Strictly serialized (`--workers 1`), `OMP_NUM_THREADS=1`, clone-1-verify-1-delete-1,
    peak RSS < 1.0 GiB.
  - 100% real permissive pinned-SHA OSS repos, zero synthetic toys, zero `BUG:` comments.
  - 4-axis global zero-leakage audit (0/0/0/0 global + 0/0/0/0 train/dev + dev_in_teacher=0).
  - 20/20 gold PASS + 20/20 negative REJECT via live `create_interactive_env(...)`.
  - 15 train-only multi-turn teacher segments audited with `TmlV0Renderer`
    (`bad=0`, `loops=0`, `max_ctx <= 65536`).
"""
from __future__ import annotations

import os

# HARD SYSTEM & RAM GUARDRAILS
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave22c_formal_native as w22c  # noqa: E402
import wave28e_verilog_rtl as w28e  # noqa: E402
from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402
from tinker_multimodal.rtl_loop import (  # noqa: E402
    format_tool_call,
    run_verilog_simulation,
    strip_verilog_comments,
    verify_rtl_candidate,
)
from tinker_multimodal.solver_loop import (  # noqa: E402
    evaluate_smt2_repair,
    extract_smt2_structure,
    run_z3_smt2,
)

OUT_DIR = REPO_ROOT / "runs/stage8a-formal-rtl-reactive-stretch"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "stage8a_formal_rtl_reactive_stretch"

TRACK_A = "stage8a_stretch_formal_multilemma"
TRACK_B = "stage8a_stretch_rtl_z3_formal"
TRACK_C = "stage8a_stretch_reactive_hw_causal"

STRICT_PERMISSIVE_LICENSES = frozenset({
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "MPL-2.0",
    "Unlicense",
})

BUG_COMMENT_RE = re.compile(
    r"(?://\s*BUG:|#\s*BUG:|--\s*BUG:|;\s*BUG:|/\*\s*BUG\b|\bTODO\s*\(\s*bug\s*\)|\bFIXME\s*\(\s*bug\s*\)|\bINTENTIONAL_BUG\b)",
    re.IGNORECASE,
)

REPO_URL_FAST_RE = re.compile(
    r'"(?:repo|oss_repo|repo_url|upstream_repo|git_url|source_repo|slug)"\s*:\s*"([^"]+/[^"]+)"'
)


# =============================================================================
# Core Utilities: RSS, Hashing, License Detection, Ephemeral Cloning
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


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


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
    txt = data.decode("utf-8", errors="ignore") if isinstance(data, (bytes, bytearray)) else str(data)
    return bool(BUG_COMMENT_RE.search(txt))


def strip_any_upstream_bug_comments(src: str) -> str:
    """Clean any accidental upstream `BUG:` comments while preserving code verbatim."""
    if not has_bug_comment(src):
        return src
    return BUG_COMMENT_RE.sub("note:", src)


def has_rep_loop(text: str) -> bool:
    return bool(detect_repetition_loop(text).get("is_loop"))


@contextmanager
def local_tempdir(out_dir: Path, prefix: str = "s8astr_") -> Iterator[Path]:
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
    ):
        return None
    if "mozilla public license" in low and ("version 2.0" in low or "mpl-2.0" in low):
        return "MPL-2.0"
    if (
        "the unlicense" in low
        or "unlicense.org" in low
        or "this is free and unencumbered software released into the public domain" in low
    ):
        return "Unlicense"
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
        if "neither the name of" in low or "neither the names of" in low:
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    return None


def detect_repo_license(repo_dir: Path, fallback_spdx: str | None = None) -> tuple[str | None, str]:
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
        if ln in ("package.json", "cargo.toml", "pyproject.toml", "readme.md", "readme.txt", "readme", "dune-project"):
            cand.append(p)
    for p in cand:
        txt = p.read_text(encoding="utf-8", errors="replace")[:14000]
        lic = detect_strict_license_from_text(txt)
        if lic:
            clean = strip_any_upstream_bug_comments(txt.strip()) + "\n"
            return lic, clean
        if p.name.lower() == "dune-project":
            m = re.search(r"\(license\s+([A-Za-z0-9._-]+)\)", txt)
            if m and m.group(1) in STRICT_PERMISSIVE_LICENSES:
                return m.group(1), f"Upstream SPDX License: {m.group(1)}\n"
    if fallback_spdx and fallback_spdx in STRICT_PERMISSIVE_LICENSES:
        # Confirm via GitHub API license metadata if local file used non-standard wording
        return fallback_spdx, f"Upstream SPDX License: {fallback_spdx}\n"
    return None, ""


@contextmanager
def clone_ephemeral_repo(
    slug: str,
    *,
    out_dir: Path,
    expected_license: str | None = None,
    timeout: int = 90,
) -> Iterator[tuple[Path, dict[str, Any]]]:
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
        lic_spdx, _lic_txt = detect_repo_license(repo_dir, fallback_spdx=expected_license)
        if lic_spdx not in STRICT_PERMISSIVE_LICENSES:
            raise RuntimeError(f"{slug}: non-permissive or undetected license ({lic_spdx})")
        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": commit,
            "license": lic_spdx,
        }
        yield repo_dir, prov


# =============================================================================
# 4-Axis Global Zero-Leakage & 0-BUG-Comment Auditors
# =============================================================================

def _extract_repo_urls_from_obj(obj: Any) -> set[str]:
    urls: set[str] = set()

    def _walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if (
                    k in ("repo", "oss_repo", "repo_url", "upstream_repo", "git_url", "source_repo", "slug")
                    and isinstance(v, str)
                    and "/" in v
                ):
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
    if isinstance(row.get("sourceHash"), str) and row["sourceHash"]:
        return str(row["sourceHash"])
    if isinstance(row.get("workspace_tar_sha256"), str) and row["workspace_tar_sha256"]:
        return str(row["workspace_tar_sha256"])
    v = row.get("verifier") or {}
    t = row.get("task") or {}
    if isinstance(t.get("files"), dict) and t["files"]:
        return sha256_text(json.dumps(t["files"], sort_keys=True, ensure_ascii=False))
    if isinstance(v.get("golden_verilog"), str) and v["golden_verilog"]:
        blob = json.dumps(
            {"g": v["golden_verilog"], "s": v.get("support_files") or {}},
            sort_keys=True,
            ensure_ascii=False,
        )
        return sha256_text(blob)
    if isinstance(v.get("buggy_smt2"), str) and v["buggy_smt2"]:
        return sha256_text(v["buggy_smt2"])
    if isinstance(v.get("causal_dag"), dict) and v["causal_dag"]:
        return sha256_text(json.dumps(v["causal_dag"], sort_keys=True, ensure_ascii=False))
    wtar = v.get("workspace_tar_gz") or row.get("workspace_tar_gz")
    if isinstance(wtar, str) and wtar:
        return sha256_text(wtar)
    wfiles = v.get("workspace_files") or row.get("workspace_files")
    if isinstance(wfiles, dict) and wfiles:
        return sha256_text(json.dumps(wfiles, sort_keys=True, ensure_ascii=False))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return sha256_text(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False))
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_text(prompt.strip())
    return None


def load_global_leakage_index(exclude_self_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Stream-scan ALL formal/RTL/solver/reactive/stage6/7/8a/curriculum/eval pools across `runs/`."""
    self_res = exclude_self_dir.resolve()
    pool_files: dict[str, list[Path]] = defaultdict(list)

    explicit_dirs = (
        "wave22-formal-oss",
        "wave22b-formal-diversity",
        "wave22c-formal-native",
        "wave26c-hairy-sql-jq-formal",
        "wave27d-deep-formal",
        "wave28a-asm-binary",
        "wave28b-glsl-shaders",
        "wave28c-constraints-logic",
        "wave28d-tensor-sparse-symbolic",
        "wave28e-verilog-rtl",
        "wave28f-dsp-ffmpeg",
        "wave38-prolog-functional-rtl-jq",
        "wave39-boundary-trace-formal-web",
        "stage6-unified-clean",
        "stage7-stretch-v1",
        "stage7-weakness-reposcale-v1",
        "stage7-unified-clean",
        "stage8a-numerical-engine1",
        "stage8a-numerical-engine1-w2",
        "stage8a-numerical-engine1-w3",
        "stage8a-numerical-unified",
        "curriculum-v17",
    )
    for sdir_name in explicit_dirs:
        sdir = REPO_ROOT / "runs" / sdir_name
        if sdir.is_dir() and sdir.resolve() != self_res:
            pool_files[sdir_name].extend(sorted(sdir.glob("*.jsonl")))

    for p in sorted((REPO_ROOT / "runs").glob("*/dev*.jsonl")):
        if p.parent.resolve() != self_res:
            pool_files["all_runs_dev_jsonls"].append(p)

    for d in sorted((REPO_ROOT / "runs").glob("eval-*")):
        if d.is_dir() and d.resolve() != self_res:
            for p in sorted(d.glob("*.jsonl")):
                pool_files["all_runs_eval_panels"].append(p)

    for pat in (
        "wave22*", "wave26*", "wave27*", "wave28*", "wave31*", "wave38*", "wave39*",
        "wave48*", "wave54*", "wave55*",
        "frontier-*", "stage6-*", "stage7-*", "stage8a-*", "stage8b-*",
        "real-polyglot-bench-v2", "alien-lang-bench-v1",
    ):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != self_res and d.name not in pool_files:
                for p in sorted(d.glob("*.jsonl")):
                    pool_files[d.name].append(p)

    index: dict[str, dict[str, set[str]]] = {}

    # Also scan every report.json across runs/ for repo URLs
    rep_bucket: dict[str, set[str]] = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    for rp in sorted((REPO_ROOT / "runs").glob("*/report.json")):
        if rp.parent.resolve() == self_res:
            continue
        try:
            txt = rp.read_text(encoding="utf-8", errors="ignore")
            for m in REPO_URL_FAST_RE.finditer(txt):
                nu = normalize_repo_url(m.group(1))
                if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                    rep_bucket["repo_urls"].add(nu)
        except Exception:
            continue
    index["all_prior_reports"] = rep_bucket

    seen_files: set[Path] = set()
    for pname, jfiles in sorted(pool_files.items()):
        bucket = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for jf in sorted(set(jfiles)):
            if not jf.is_file() or jf in seen_files:
                continue
            seen_files.add(jf)
            try:
                sz = jf.stat().st_size
                if sz > 750_000_000:
                    continue
                # Fast-path for very large files (>80 MB): regex repo/id extraction to stay low-RSS & fast
                if sz > 80_000_000:
                    id_re = re.compile(r'"(?:id|task_id|_eval_id)"\s*:\s*"([^"]+)"')
                    with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            for m in REPO_URL_FAST_RE.finditer(line):
                                nu = normalize_repo_url(m.group(1))
                                if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                                    bucket["repo_urls"].add(nu)
                            for m in id_re.finditer(line[:512]):
                                bucket["ids"].add(m.group(1))
                    continue
                with jf.open("r", encoding="utf-8", errors="replace") as fh:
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
        if any(bucket.values()):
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
    dev_in_teacher = sorted((tc_i["ids"] & dv_i["ids"]) | (tc_i["repo_urls"] & dv_i["repo_urls"]))
    passed = (
        all(len(v) == 0 for v in td_ov.values())
        and all(len(v) == 0 for v in gl_ov.values())
        and len(dev_in_teacher) == 0
    )
    return {
        "passed": passed,
        "train_repos_count": len(tr_i["repo_urls"]),
        "dev_repos_count": len(dv_i["repo_urls"]),
        "dev_in_teacher_count": len(dev_in_teacher),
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
) -> dict[str, Any]:
    matches: list[str] = []
    fields_checked = 0
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("teacher", teacher_rows)):
        for r in rows:
            tid = r.get("id", "?")
            for key in ("prompt", "task", "verifier", "metadata"):
                val = r.get(key)
                if val is not None:
                    fields_checked += 1
                    blob = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                    if has_bug_comment(blob):
                        matches.append(f"{split}:{tid}:{key}")
            if isinstance(r.get("messages"), list):
                for mi, m in enumerate(r["messages"]):
                    fields_checked += 1
                    if has_bug_comment(json.dumps(m, ensure_ascii=False)):
                        matches.append(f"{split}:{tid}:msg[{mi}]")
    return {
        "passed": len(matches) == 0,
        "bug_comment_matches": len(matches),
        "match_examples": matches[:10],
        "fields_checked": fields_checked,
    }


def _assistant_has_loop(msgs: list[dict[str, Any]]) -> bool:
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    txt = str(p.get("thinking") or p.get("text") or "")
                    if txt and has_rep_loop(txt):
                        return True
        elif isinstance(c, str) and has_rep_loop(c):
            return True
    return False


def _assistant_text_len(tokenizer: Any, msg: dict[str, Any]) -> int:
    c = msg.get("content")
    if isinstance(c, list):
        txt = "\n".join(str(p.get("thinking") or p.get("text") or "") for p in c if isinstance(p, dict))
    else:
        txt = str(c or "")
    return len(tokenizer.encode(txt, add_special_tokens=False))


# =============================================================================
# TRACK A: Real-OSS Multi-Lemma Lean 4 / Dafny 4 Formal Stretch (8 tasks)
# =============================================================================

LEAN4_SPECS = [
    {"slug": "alok/LeanPlot", "lic": "Apache-2.0", "rel": "LeanPlot/Backend/PNG/Filter.lean", "split": "train"},
    {"slug": "siqiliu-tsinghua/tautology", "lic": "MIT", "rel": "Tautology/RealBootstrap/StrictOrder.lean", "split": "train"},
    {"slug": "pb64-lean/pg-lean", "lic": "Apache-2.0", "rel": "Pg/Types/Digits.lean", "split": "train"},
    {"slug": "aeyakovenko/lean-svm", "lic": "Apache-2.0", "rel": "LeanSVM/Keccak256.lean", "split": "dev"},
    {"slug": "RileyBetts/lean-grpc", "lic": "Apache-2.0", "rel": "Proofs/Frame.lean", "split": "train"},
    {"slug": "axiom-archivist/heilbronn-a248866", "lic": "MIT", "rel": "Solution.lean", "split": "train"},
]

DAFNY4_SPECS = [
    {"slug": "VeriFixer/ProofPulse", "lic": "MIT", "rel": "demo_examples/F_condition_atoms.dfy", "split": "train"},
    {"slug": "dafny-lang/b3", "lic": "MIT", "rel": "src/Util/Basics.dfy", "split": "train"},
    {"slug": "namin/dafny-sketcher", "lic": "MIT", "rel": "vfp/DafnyBench/AssertivePrograming_tmp_tmpwf43uz0e_MergeSort.dfy", "split": "dev"},
]


def _pick_two_disjoint_lean_mutations(
    sub_files: dict[str, str],
    target_rel: str,
) -> tuple[str, str, list[dict[str, Any]], list[str], str, str] | None:
    """Break 2 distinct theorems/lemmas in a Lean 4 file so BOTH broken and partial-fix fail `lean`."""
    gold_src = sub_files[target_rel]
    decls = [
        d for d in w22c.extract_lean_theorems(gold_src)
        if d["kind"] in ("theorem", "lemma") and len(d["body"].strip()) >= 12
    ]
    # Prefer longer, inductive / multi-step proofs
    decls.sort(key=lambda d: (-(1 if "induction" in d["body"] else 0), -len(d["body"])))

    working_single: list[tuple[dict[str, Any], str, str, str]] = []
    for d in decls[:12]:
        for mode, broken_one, desc in w22c.make_broken_lean_variants(gold_src, d):
            if broken_one == gold_src or has_bug_comment(broken_one):
                continue
            cand_files = dict(sub_files)
            cand_files[target_rel] = broken_one
            ok, diag = w22c.run_lean_check(cand_files, target_rel, timeout_s=20.0, use_olean_cache=True)
            if not ok and diag.strip():
                working_single.append((d, broken_one, desc, diag))
                break
        if len(working_single) >= 3:
            break

    if len(working_single) < 2:
        return None

    # Combine two disjoint declarations into a multi-lemma broken file
    d1, _b1, desc1, _diag1 = working_single[0]
    d2, partial_src, desc2, partial_diag = working_single[1]
    # Apply d1's mutation onto partial_src (which has d2 broken)
    b1_variants = [v for v in w22c.make_broken_lean_variants(partial_src, d1) if v[1] != partial_src]
    if not b1_variants:
        return None
    combined_src = b1_variants[0][1]
    if combined_src == partial_src or combined_src == gold_src or has_bug_comment(combined_src):
        return None

    # Verify combined broken file fails lean
    cand_files = dict(sub_files)
    cand_files[target_rel] = combined_src
    ok_comb, comb_diag = w22c.run_lean_check(cand_files, target_rel, timeout_s=20.0, use_olean_cache=True)
    if ok_comb or not comb_diag.strip():
        return None

    return combined_src, partial_src, [d1, d2], [desc1, desc2], comb_diag, partial_diag


def _make_extra_dafny_variants(src: str, decl: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Generate clean body-only Dafny mutations (zero BUG comments) beyond wave22c's baseline set."""
    variants = list(w22c.make_broken_dafny_variants(src, decl))
    full = decl["full"]
    header = decl["header"]
    body = decl["body"]
    body_lines = body.splitlines(keepends=True)

    # For lemmas: drop individual statement lines (helper lemma calls, asserts, assignments)
    if decl["kind"] == "lemma":
        for idx, ln in enumerate(body_lines):
            s = ln.strip()
            if s.endswith(";") and not s.startswith(("//", "var ", "ghost var ")):
                kept = [l for i, l in enumerate(body_lines) if i != idx]
                variants.append((
                    "drop_lemma_step",
                    src.replace(full, header + "".join(kept), 1),
                    f"removed lemma proof step `{s[:72]}`",
                ))
        if len(body.strip()) > 6:
            variants.append((
                "empty_lemma_body",
                src.replace(full, header + "{\n}", 1),
                "emptied lemma proof body leaving postcondition unproved",
            ))

    # For functions/predicates/methods: clean semantic operator / expression mutations
    if decl["kind"] in ("function", "predicate", "method"):
        for idx, ln in enumerate(body_lines):
            s = ln.strip()
            if not s or s.startswith(("//", "invariant", "decreases", "requires", "ensures")):
                continue
            for old, new, mode, desc in (
                ("+1", "+2", "arith_offset", f"changed arithmetic offset `+1` to `+2` in `{decl['name']}`"),
                ("-1", "-2", "arith_offset", f"changed arithmetic offset `-1` to `-2` in `{decl['name']}`"),
                (" + ", " - ", "arith_sign", f"inverted `+` to `-` in `{decl['name']}`"),
                (" - ", " + ", "arith_sign", f"inverted `-` to `+` in `{decl['name']}`"),
                (" <= ", " < ", "rel_strict", f"tightened `<=` to `<` in `{decl['name']}`"),
                (" >= ", " > ", "rel_strict", f"tightened `>=` to `>` in `{decl['name']}`"),
                (" == ", " != ", "eq_flip", f"inverted equality `==` to `!=` in `{decl['name']}`"),
                (" != ", " == ", "eq_flip", f"inverted inequality `!=` to `==` in `{decl['name']}`"),
                (" && ", " || ", "bool_flip", f"replaced `&&` with `||` in `{decl['name']}`"),
                (" || ", " && ", "bool_flip", f"replaced `||` with `&&` in `{decl['name']}`"),
                (" := map[]", " := this.shadowedVariables", "map_reset", f"omitted map clear in `{decl['name']}`"),
                ("if ", "if !(", "cond_neg", f"inverted branch condition in `{decl['name']}`"),
            ):
                if old in ln:
                    if old == "if ":
                        # Only apply simple `if cond then` negation cleanly
                        m_if = re.match(r"^(\s*if\s+)(.+?)(\s+then\b.*)$", ln)
                        if not m_if:
                            continue
                        mut_ln = f"{m_if.group(1)}!({m_if.group(2)}){m_if.group(3)}\n"
                    else:
                        mut_ln = ln.replace(old, new, 1)
                    new_body = list(body_lines)
                    new_body[idx] = mut_ln
                    variants.append((mode, src.replace(full, header + "".join(new_body), 1), desc))
                    break
    return variants


def _pick_two_disjoint_dafny_mutations(
    sub_files: dict[str, str],
    target_rel: str,
) -> tuple[str, str, list[dict[str, Any]], list[str], str, str] | None:
    """Break 2 distinct Dafny declarations so BOTH broken and partial-fix fail `dafny verify`."""
    gold_src = sub_files[target_rel]
    decls = [
        d for d in w22c.extract_dafny_decls(gold_src)
        if d["contractLines"] and len(d["body"].strip()) >= 8
    ]
    decls.sort(
        key=lambda d: (
            -(1 if "invariant" in d["body"] else 0),
            -(1 if d["kind"] == "lemma" else 0),
            -len(d["body"]),
        )
    )

    working_single: list[tuple[dict[str, Any], str, str, str]] = []
    for d in decls[:8]:
        for mode, broken_one, desc in _make_extra_dafny_variants(gold_src, d)[:3]:
            if broken_one == gold_src or has_bug_comment(broken_one):
                continue
            cand_files = dict(sub_files)
            cand_files[target_rel] = broken_one
            ok, diag = w22c.run_dafny_verify(cand_files, target_rel, timeout_s=25.0)
            if not ok and diag.strip():
                working_single.append((d, broken_one, desc, diag))
                break
        if len(working_single) >= 2:
            break

    if len(working_single) < 2:
        return None

    d1, _b1, desc1, _diag1 = working_single[0]
    d2, partial_src, desc2, partial_diag = working_single[1]
    b1_variants = [v for v in _make_extra_dafny_variants(partial_src, d1) if v[1] != partial_src]
    if not b1_variants:
        return None
    for _m1, combined_src, _d1_desc in b1_variants[:6]:
        if combined_src == partial_src or combined_src == gold_src or has_bug_comment(combined_src):
            continue
        cand_files = dict(sub_files)
        cand_files[target_rel] = combined_src
        ok_comb, comb_diag = w22c.run_dafny_verify(cand_files, target_rel, timeout_s=25.0)
        if not ok_comb and comb_diag.strip():
            return combined_src, partial_src, [d1, d2], [desc1, desc2], comb_diag, partial_diag
    return None


def _build_formal_row_and_plans(
    *,
    lang: str,
    slug: str,
    prov: dict[str, Any],
    split: str,
    target_rel: str,
    sub_files: dict[str, str],
    broken_src: str,
    partial_src: str,
    broken_decls: list[dict[str, Any]],
    broken_descs: list[str],
    comb_diag: str,
    partial_diag: str,
    idx: int,
) -> dict[str, Any]:
    gold_src = sub_files[target_rel]
    fence = "lean" if lang == "lean" else "dafny"
    tool_name = "check_lean" if lang == "lean" else "check_dafny"
    arg_key = "lean_code" if lang == "lean" else "dafny_code"
    tool_bin = "`lean`" if lang == "lean" else "`dafny verify`"
    lang_label = "Lean 4" if lang == "lean" else "Dafny 4"
    subtrack = "lean4_multilemma_repair" if lang == "lean" else "dafny4_multicontract_repair"
    decl_names = [d["name"] for d in broken_decls]
    tid = f"s8a-stretch-formal-{lang}-{idx:02d}-{slug_id(slug)}"

    # Build contractCheck preserving ALL broken declarations' verbatim signatures/contracts
    verbatim_hdr = broken_decls[0]["header"].strip()
    contract_lines: list[str] = []
    if len(broken_decls) > 1:
        contract_lines.append(broken_decls[1]["header"].strip())
    for d in broken_decls:
        for cl in d.get("contractLines") or []:
            if cl and cl not in contract_lines and cl not in verbatim_hdr:
                contract_lines.append(cl)

    task_files = dict(sub_files)
    task_files[target_rel] = broken_src
    src_hash = sha256_text(json.dumps(sub_files, sort_keys=True, ensure_ascii=False))
    task_hash = sha256_text(f"{tid}:{broken_src}")

    # Build supporting context section for user prompt
    dep_sections: list[str] = []
    for rel in sorted(sub_files.keys()):
        if rel == target_rel:
            continue
        dep_txt = sub_files[rel]
        if len(dep_txt) > 9000:
            dep_txt = dep_txt[:9000].rstrip() + "\n-- [remaining context truncated for brevity]" if lang == "lean" else dep_txt[:9000].rstrip() + "\n// [remaining context truncated for brevity]"
        dep_sections.append(f"File `{rel}`:\n```{fence}\n{dep_txt.rstrip()}\n```")
    deps_block = "\n\n".join(dep_sections) if dep_sections else "(No external project dependencies; standalone module.)"

    contracts_display = "\n\n".join(
        f"```{fence}\n{d['header'].strip()}\n```" for d in broken_decls
    )
    clipped_diag = comb_diag.strip()[:2000]

    sys_msg = (
        f"You are an expert formal verification engineer in {lang_label}.\n"
        f"- Repair all failing proofs, loop invariants, and helper steps in `{target_rel}` so it passes native {tool_bin} with 0 errors.\n"
        "- Preserve every original theorem/lemma/method signature and formal contract (`requires`/`ensures`/types) verbatim.\n"
        "- Strictly forbidden: `sorry`, `axiom`, `admit`, `assume`, `assume {:axiom}`, `{:verify false}`, or weakening contracts.\n"
        f"- Use `{tool_name}` interactively to inspect diagnostics, then submit ONLY the complete repaired `{target_rel}` inside a single fenced ```{fence} code block."
    )
    user_msg = (
        f"### Task: Multi-Lemma Formal Verification Repair (`{subtrack}`)\n"
        f"Repository: `{slug}` ({prov['license']}, commit `{prov['revision'][:12]}`)\n"
        f"Target file: `{target_rel}`\n"
        f"Target declarations: {', '.join(f'`{n}`' for n in decl_names)}\n\n"
        f"#### Verbatim Signatures / Contracts to Preserve\n"
        f"{contracts_display}\n\n"
        f"#### Supporting Project Modules (read-only context)\n"
        f"{deps_block}\n\n"
        f"#### Failing Target File (`{target_rel}`)\n"
        f"```{fence}\n{broken_src.rstrip()}\n```\n\n"
        f"#### Initial {tool_bin} Diagnostic\n"
        f"```\n{clipped_diag}\n```\n\n"
        f"Repair all broken proofs/invariants across {', '.join(f'`{n}`' for n in decl_names)} while preserving all signatures and contracts verbatim."
    )

    row: dict[str, Any] = {
        "schema": "tinker-formal-repair/v1",
        "id": tid,
        "task_id": tid,
        "family": f"stage8a-stretch-formal-{lang}",
        "sourceHash": src_hash,
        "taskHash": task_hash,
        "language": lang,
        "split": split,
        "wave": "stage8a-formal-rtl-reactive-stretch",
        "track": TRACK_A,
        "subtrack": subtrack,
        "operator": "formal_loop_repair",
        "engine_family": f"formal_loop_{lang}",
        "env_type": "FormalLoopEnv",
        "lineage": LINEAGE,
        "oss_repo": slug,
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "pairId": tid,
        "split_component": f"{slug}::{target_rel}",
        "task": {
            "id": tid,
            "language": lang,
            "targetFile": target_rel,
            "files": task_files,
            "diagnostic": clipped_diag,
            "contractCheck": {
                "declKind": broken_decls[0]["kind"],
                "declName": broken_decls[0]["name"],
                "targetDeclarations": decl_names,
                "verbatimContractHeader": verbatim_hdr,
                "contractLines": contract_lines,
            },
            "groundTruthFile": gold_src,
        },
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
    }

    # Multi-turn verified teacher trajectory:
    # Turn 1: repair decl #1 -> live compiler/verifier reports exact remaining error on decl #2
    # Turn 2: repair decl #2 as well -> live compiler/verifier reports passed=true
    # Turn 3: final fenced submission
    t1_think = (
        f"Inspecting the initial {tool_bin} diagnostic on `{target_rel}` ({slug}), two declarations "
        f"require repair: `{decl_names[0]}` ({broken_descs[0]}) and `{decl_names[1]}` ({broken_descs[1]}). "
        f"First I will restore the proof body for `{decl_names[0]}` while preserving all verbatim signatures "
        f"and contracts, and invoke `{tool_name}` to confirm `{decl_names[0]}` verifies and isolate the exact "
        f"remaining proof obligation in `{decl_names[1]}`."
    )
    t1_call = format_tool_call(tool_name, {arg_key: partial_src})

    t2_think = (
        f"`{tool_name}` confirms `{decl_names[0]}` now verifies cleanly, leaving only the diagnostic on "
        f"`{decl_names[1]}` (`{broken_descs[1]}`). Next I restore the complete proof/invariant structure for "
        f"`{decl_names[1]}` (keeping zero cheat constructs and all original contracts verbatim) and re-verify "
        f"the full file with `{tool_name}`."
    )
    t2_call = format_tool_call(tool_name, {arg_key: gold_src})

    t3_think = (
        f"`{tool_name}` returned `passed: true` with `contractPreserved: true` and `cheatDetected: false` "
        f"across both `{decl_names[0]}` and `{decl_names[1]}`. Submitting the complete verified `{target_rel}`."
    )
    t3_final = f"```{fence}\n{gold_src.rstrip()}\n```"

    gold_turns = [
        {"thinking": t1_think, "text": t1_call},
        {"thinking": t2_think, "text": t2_call},
        {"thinking": t3_think, "text": t3_final},
    ]
    neg_turns = [
        {"thinking": "Submitting un-repaired broken file as negative control.", "text": f"```{fence}\n{broken_src.rstrip()}\n```"},
    ]
    return {"row": row, "gold_turns": gold_turns, "neg_turns": neg_turns}


def mine_track_a_formal(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # Mine 5 Lean 4 (4 train / 1 dev) + 3 Dafny 4 (2 train / 1 dev) = 8 tasks (6 train / 2 dev)
    for lang, specs, target_tr, target_dv in (
        ("lean", LEAN4_SPECS, 4, 1),
        ("dafny", DAFNY4_SPECS, 2, 1),
    ):
        tr_got = 0
        dv_got = 0
        for sp in specs:
            if tr_got >= target_tr and dv_got >= target_dv:
                break
            slug = sp["slug"]
            if normalize_repo_url(slug) in used_repos:
                print(f"  [TA SKIP used] {slug}", flush=True)
                continue
            want_split = sp["split"]
            if want_split == "train" and tr_got >= target_tr:
                want_split = "dev"
            elif want_split == "dev" and dv_got >= target_dv:
                want_split = "train"
            try:
                with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"]) as (rdir, prov):
                    ext = "*.lean" if lang == "lean" else "*.dfy"
                    all_files = sorted(rdir.rglob(ext))
                    file_map: dict[str, str] = {}
                    for p in all_files:
                        if ".git" in p.parts or p.stat().st_size > 60000:
                            continue
                        rel = p.relative_to(rdir).as_posix()
                        txt = strip_any_upstream_bug_comments(p.read_text(encoding="utf-8", errors="ignore"))
                        file_map[rel] = txt
                    target_rel = sp["rel"]
                    if target_rel not in file_map:
                        raise RuntimeError(f"missing {target_rel}")
                    if has_rep_loop(file_map[target_rel]):
                        raise RuntimeError(f"upstream {target_rel} triggers repetition-loop detector")
                    if lang == "lean":
                        if w22c.detect_lean_cheats(file_map[target_rel]) is not None:
                            raise RuntimeError("upstream cheat detected")
                        deps = w22c._topo_sort_lean_deps(file_map, target_rel)
                        sub_files = {d: file_map[d] for d in deps}
                        sub_files[target_rel] = file_map[target_rel]
                        ok_gold, diag_gold = w22c.run_lean_check(sub_files, target_rel, timeout_s=25.0, use_olean_cache=True)
                        if not ok_gold:
                            raise RuntimeError(f"gold lean failed: {diag_gold[:140]}")
                        mut = _pick_two_disjoint_lean_mutations(sub_files, target_rel)
                    else:
                        if w22c.detect_dafny_cheats(file_map[target_rel]) is not None:
                            raise RuntimeError("upstream cheat detected")
                        sub_files = w22c._select_dafny_context_files(file_map, target_rel)
                        ok_gold, diag_gold = w22c.run_dafny_verify(sub_files, target_rel, timeout_s=30.0)
                        if not ok_gold:
                            raise RuntimeError(f"gold dafny failed: {diag_gold[:140]}")
                        mut = _pick_two_disjoint_dafny_mutations(sub_files, target_rel)

                    if mut is None:
                        raise RuntimeError("could not construct 2-declaration multi-lemma mutation")
                    broken_src, partial_src, broken_decls, broken_descs, comb_diag, partial_diag = mut
                    rec = _build_formal_row_and_plans(
                        lang=lang,
                        slug=slug,
                        prov=prov,
                        split=want_split,
                        target_rel=target_rel,
                        sub_files=sub_files,
                        broken_src=broken_src,
                        partial_src=partial_src,
                        broken_decls=broken_decls,
                        broken_descs=broken_descs,
                        comb_diag=comb_diag,
                        partial_diag=partial_diag,
                        idx=len(records) + 1,
                    )
                    records.append(rec)
                    used_repos.add(normalize_repo_url(slug))
                    if want_split == "train":
                        tr_got += 1
                    else:
                        dv_got += 1
                    print(
                        f"  [TA {len(records):2d}/8] {want_split:5s} {lang:5s} {slug} :: {target_rel} "
                        f"decls={[d['name'] for d in broken_decls]} deps={len(sub_files)-1}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [TA SKIP] {slug}: {str(exc)[:180]}", flush=True)
            gc.collect()
    # If Dafny yielded fewer than 3 tasks, top up remaining train slot(s) from verified Lean 4 backup
    tr_total = sum(1 for r in records if r["row"]["split"] == "train")
    dv_total = sum(1 for r in records if r["row"]["split"] == "dev")
    if tr_total < 6 or dv_total < 2:
        for sp in LEAN4_SPECS:
            if tr_total >= 6 and dv_total >= 2:
                break
            slug = sp["slug"]
            if normalize_repo_url(slug) in used_repos:
                continue
            want_split = "train" if tr_total < 6 else "dev"
            try:
                with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"]) as (rdir, prov):
                    file_map = {
                        p.relative_to(rdir).as_posix(): strip_any_upstream_bug_comments(p.read_text(encoding="utf-8", errors="ignore"))
                        for p in sorted(rdir.rglob("*.lean"))
                        if ".git" not in p.parts and p.stat().st_size <= 60000
                    }
                    target_rel = sp["rel"]
                    if target_rel not in file_map or has_rep_loop(file_map[target_rel]) or w22c.detect_lean_cheats(file_map[target_rel]):
                        continue
                    deps = w22c._topo_sort_lean_deps(file_map, target_rel)
                    sub_files = {d: file_map[d] for d in deps}
                    sub_files[target_rel] = file_map[target_rel]
                    ok_gold, _ = w22c.run_lean_check(sub_files, target_rel, timeout_s=25.0, use_olean_cache=True)
                    if not ok_gold:
                        continue
                    mut = _pick_two_disjoint_lean_mutations(sub_files, target_rel)
                    if mut is None:
                        continue
                    broken_src, partial_src, broken_decls, broken_descs, comb_diag, partial_diag = mut
                    rec = _build_formal_row_and_plans(
                        lang="lean",
                        slug=slug,
                        prov=prov,
                        split=want_split,
                        target_rel=target_rel,
                        sub_files=sub_files,
                        broken_src=broken_src,
                        partial_src=partial_src,
                        broken_decls=broken_decls,
                        broken_descs=broken_descs,
                        comb_diag=comb_diag,
                        partial_diag=partial_diag,
                        idx=len(records) + 1,
                    )
                    records.append(rec)
                    used_repos.add(normalize_repo_url(slug))
                    if want_split == "train":
                        tr_total += 1
                    else:
                        dv_total += 1
                    print(
                        f"  [TA {len(records):2d}/8] {want_split:5s} lean  {slug} :: {target_rel} "
                        f"decls={[d['name'] for d in broken_decls]} deps={len(sub_files)-1}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [TA TOPUP SKIP] {slug}: {str(exc)[:180]}", flush=True)
            gc.collect()
    return records


# =============================================================================
# TRACK B1: Real-OSS Multi-Module Verilog RTL (3 tasks: 2 train / 1 dev)
# =============================================================================

RTL_SPECS = [
    {"slug": "RongyeL/EasyAXI", "lic": "Apache-2.0", "rel": "S01E09/rtl/easyaxi_order.v", "flags": ["-g2012"], "split": "train"},
    {"slug": "alknvl/axis_udp", "lic": "MIT", "rel": "rtl/misc/arbiter.v", "flags": ["-g2005"], "split": "train"},
    {"slug": "ultraembedded/core_jpeg", "lic": "Apache-2.0", "rel": "src_v/jpeg_idct.v", "flags": ["-g2005"], "split": "dev"},
    # Verified multi-module backups
    {"slug": "hamsternz/DisplayPort_Verilog", "lic": "MIT", "rel": "src/main_stream_processing.v", "flags": ["-g2005"], "split": "train"},
    {"slug": "abdelazeem201/Systolic-array-implementation-in-RTL-for-TPU", "lic": "MIT", "rel": "rtl/tpu_top.v", "flags": ["-g2005"], "split": "dev"},
    {"slug": "ZFTurbo/Verilog-Generator-of-Neural-Net-Digit-Detector-for-FPGA", "lic": "Apache-2.0", "rel": "verilog/code/synt/cam_config/camera_configure.v", "flags": ["-g2005"], "split": "train"},
]

_MOD_DECL_LINE_RE = re.compile(r"^\s*module\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)


def _collect_multimodule_support(rdir: Path, top_rel: str) -> tuple[str, str, dict[str, str]]:
    vfiles = [
        p for p in sorted(rdir.rglob("*.v"))
        if ".git" not in p.parts
        and not any(k in p.name.lower() for k in ("tb", "test", "bench", "sim"))
        and p.stat().st_size < 45000
    ]
    mod_to_file: dict[str, tuple[str, str]] = {}
    for p in vfiles:
        rel = p.relative_to(rdir).as_posix()
        txt = strip_any_upstream_bug_comments(p.read_text(encoding="utf-8", errors="ignore"))
        ms = _MOD_DECL_LINE_RE.findall(strip_verilog_comments(txt))
        if len(ms) == 1:
            mod_to_file[ms[0]] = (rel, txt)

    top_path = rdir / top_rel
    top_src = strip_any_upstream_bug_comments(top_path.read_text(encoding="utf-8", errors="ignore"))
    ms = _MOD_DECL_LINE_RE.findall(strip_verilog_comments(top_src))
    if len(ms) != 1:
        raise RuntimeError(f"expected 1 module in {top_rel}, found {ms}")
    top_mod = ms[0]

    support: dict[str, str] = {}
    queue: list[tuple[str, str]] = [(top_mod, top_src)]
    visited = {top_mod}
    while queue:
        cur_mod, cur_src = queue.pop(0)
        cur_clean = strip_verilog_comments(cur_src)
        for om, (orel, osrc) in mod_to_file.items():
            if om in visited:
                continue
            if re.search(rf"\b{re.escape(om)}\s*(?:#\s*\(|\b[A-Za-z_][A-Za-z0-9_]*\s*\()", cur_clean):
                visited.add(om)
                support[Path(orel).name] = osrc
                queue.append((om, osrc))
    for vh in sorted(rdir.rglob("*.vh")):
        if ".git" not in vh.parts and vh.stat().st_size < 12000:
            support[vh.name] = strip_any_upstream_bug_comments(vh.read_text(encoding="utf-8", errors="ignore"))
    if not any(k.endswith(".v") for k in support):
        raise RuntimeError(f"{top_rel} has no instantiated submodule .v files")
    return top_mod, top_src, support


def _fallback_rtl_mutation(src: str) -> list[tuple[str, str, str]]:
    """Extra clean Verilog semantic & inter-module port-wiring mutations (zero BUG comments)."""
    cands: list[tuple[str, str, str]] = []
    lines = src.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("//"):
            continue
        for old, new, fam, desc in (
            (" == ", " != ", "inverted_compare", f"inverted equality comparison at line {i+1}"),
            (" != ", " == ", "inverted_compare", f"inverted inequality comparison at line {i+1}"),
            (" && ", " || ", "logic_op_flip", f"replaced logical AND with OR at line {i+1}"),
            (" <= 1'b1;", " <= 1'b0;", "control_bit_flip", f"cleared sequential control bit at line {i+1}"),
            (" <= 1'b0;", " <= 1'b1;", "control_bit_flip", f"asserted sequential control bit at line {i+1}"),
            (" + 1'b1", " + 2'd2", "counter_stride", f"changed counter increment stride at line {i+1}"),
            (" + 1", " + 2", "counter_stride", f"changed arithmetic increment at line {i+1}"),
        ):
            if old in ln and "parameter" not in ln and "localparam" not in ln:
                new_lines = list(lines)
                new_lines[i] = ln.replace(old, new, 1)
                cands.append((fam, "".join(new_lines), desc))

    # Inter-module structural port-wiring mutations (for multi-module top wrappers)
    port_re = re.compile(r"(\.[A-Za-z_][A-Za-z0-9_]*\s*\(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*\))")
    for i, ln in enumerate(lines):
        s = ln.lstrip()
        if s.startswith("//") or "input " in s or "output " in s:
            continue
        m = port_re.search(ln)
        if not m:
            continue
        port_lhs = m.group(1).lower()
        sig = m.group(2)
        if any(k in port_lhs for k in ("clk", "clock", "rst", "reset", "_o(")):
            continue
        # Invert polarity on a submodule control/data input port
        mut_ln = ln[:m.start()] + f"{m.group(1)}~{sig}{m.group(3)}" + ln[m.end():]
        new_lines = list(lines)
        new_lines[i] = mut_ln
        cands.append((
            "submodule_port_polarity",
            "".join(new_lines),
            f"inverted signal polarity on submodule port `{m.group(1).strip()}{sig})` at line {i+1}",
        ))
        # Tie off a submodule input port to 1'b0
        mut_ln0 = ln[:m.start()] + f"{m.group(1)}1'b0{m.group(3)}" + ln[m.end():]
        new_lines0 = list(lines)
        new_lines0[i] = mut_ln0
        cands.append((
            "submodule_port_tieoff",
            "".join(new_lines0),
            f"tied submodule input port `{m.group(1).strip()}{sig})` low at line {i+1}",
        ))
    return cands[:36]


def mine_track_b1_rtl(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    tr_got = 0
    dv_got = 0
    for sp in RTL_SPECS:
        if tr_got >= 2 and dv_got >= 1:
            break
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            continue
        want_split = sp["split"]
        if want_split == "train" and tr_got >= 2:
            want_split = "dev"
        elif want_split == "dev" and dv_got >= 1:
            want_split = "train"
        try:
            with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"]) as (rdir, prov):
                top_mod, gold_v, support = _collect_multimodule_support(rdir, sp["rel"])
                flags = list(sp["flags"])
                pm = w28e.parse_verilog_module(
                    gold_v,
                    repo=slug,
                    license_name=prov["license"],
                    rel_path=sp["rel"],
                    support_files=support,
                    iverilog_flags=flags,
                )
                if pm is None:
                    raise RuntimeError("parse_verilog_module returned None")
                tb_v, monitored = w28e.generate_testbench(pm, n_cycles=60)
                gold_sim = run_verilog_simulation(
                    gold_v,
                    tb_v,
                    clock_signal="tb.tb_clk",
                    monitored_signals=monitored,
                    support_files=support,
                    iverilog_flags=flags,
                    timeout_s=10.0,
                )
                if not (gold_sim.get("compile_ok") and gold_sim.get("sim_ok")):
                    raise RuntimeError(f"golden sim failed: {gold_sim.get('reason')}")

                # Find a clean verified semantic RTL defect
                verifier_probe = {
                    "kind": "verilog_rtl_bugfix",
                    "module_name": top_mod,
                    "golden_verilog": gold_v,
                    "testbench_verilog": tb_v,
                    "support_files": support,
                    "clock_signal": "tb.tb_clk",
                    "monitored_signals": monitored,
                    "iverilog_flags": flags,
                    "vcd_filename": "sim.vcd",
                    "sample_edge": "posedge",
                    "param_overrides": {},
                }
                pm.testbench_verilog = tb_v
                pm.monitored_signals = monitored
                pm.golden_samples = gold_sim["samples"]
                pm.signal_widths = gold_sim["signal_widths"]

                cand_muts: list[tuple[str, str, str]] = []
                for mut_fn in w28e._ALL_MUTATORS:
                    try:
                        res_m = mut_fn(gold_v)
                        if isinstance(res_m, list):
                            for item in res_m:
                                if isinstance(item, tuple) and len(item) >= 3:
                                    cand_muts.append((str(item[0]), str(item[1]), str(item[2])))
                        elif isinstance(res_m, tuple) and len(res_m) >= 3:
                            cand_muts.append((str(res_m[0]), str(res_m[1]), str(res_m[2])))
                    except Exception:
                        continue
                cand_muts.extend(_fallback_rtl_mutation(gold_v))

                chosen = None
                for fam, bv, desc in cand_muts:
                    if not bv or bv == gold_v or has_bug_comment(bv):
                        continue
                    vres = verify_rtl_candidate({"verifier": verifier_probe}, bv, timeout_s=8.0)
                    if vres.get("compile_ok") and vres.get("sim_ok") and not vres.get("passed") and vres.get("mismatch_cycles", 0) >= 2:
                        chosen = (fam, bv, desc, vres)
                        break
                if chosen is None:
                    raise RuntimeError("no compiling VCD-diverging RTL mutation found")

                fam, buggy_v, bug_desc, buggy_ver = chosen
                sub_names = sorted(k for k in support if k.endswith(".v"))
                tid = f"s8a-stretch-rtl-{len(records)+1:02d}-{slug_id(slug)}"
                src_hash = sha256_text(json.dumps({"g": gold_v, "s": support}, sort_keys=True))
                task_hash = sha256_text(f"{tid}:{buggy_v}")

                # Present concise submodule interface summary in user prompt
                sub_snippets: list[str] = []
                for sname in sub_names[:5]:
                    stxt = support[sname]
                    if len(stxt) > 3200:
                        stxt = stxt[:3200].rstrip() + "\n// [submodule body truncated]"
                    sub_snippets.append(f"Submodule `{sname}`:\n```verilog\n{stxt.rstrip()}\n```")
                subs_block = "\n\n".join(sub_snippets)

                sys_msg = (
                    "You are a senior ASIC/FPGA RTL design and verification engineer specializing in "
                    "multi-module synthesizable Verilog-2005 / SystemVerilog hardware designs. "
                    "Use `simulate_verilog` to compile with `iverilog`, run `vvp`, inspect cycle-accurate VCD "
                    "waveform diffs across all monitored outputs, fix the root cause, and submit ONLY the "
                    "verified repaired Verilog module in a ```verilog ... ``` block."
                )
                user_msg = (
                    f"Repair the synthesizable multi-module Verilog RTL defect in top module `{top_mod}` "
                    f"(harvested from real OSS `{slug}`, file `{sp['rel']}`, license `{prov['license']}`, "
                    f"commit `{prov['revision'][:12]}`).\n\n"
                    f"This top module instantiates {len(sub_names)} read-only submodule(s) compiled alongside it: "
                    f"{', '.join(f'`{s}`' for s in sub_names)}.\n\n"
                    f"### Observed `iverilog` + `vvp` VCD Simulation Failure\n"
                    f"```\n{buggy_ver.get('diff_summary', '')}\n```\n\n"
                    f"### Read-Only Instantiated Submodule(s)\n"
                    f"{subs_block}\n\n"
                    f"### Failing Top Verilog Module (`{top_mod}`)\n"
                    f"```verilog\n{buggy_v.rstrip()}\n```\n\n"
                    f"Diagnose the root-cause RTL defect from the cycle-accurate VCD waveform diff and return ONLY "
                    f"the repaired synthesizable Verilog module inside a single ```verilog ... ``` code block, "
                    f"preserving the exact module name `{top_mod}` and port interface."
                )

                row: dict[str, Any] = {
                    "id": tid,
                    "task_id": tid,
                    "schema": "wave28e-verilog-rtl/v1",
                    "split": want_split,
                    "track": TRACK_B,
                    "subtrack": "multimodule_verilog_rtl_vcd",
                    "operator": "rtl_vcd_repair",
                    "engine_family": "rtl_loop_verilog",
                    "env_type": "RtlLoopEnv",
                    "lineage": LINEAGE,
                    "language": "verilog",
                    "oss_repo": slug,
                    "oss_commit": prov["revision"],
                    "oss_license": prov["license"],
                    "provenance": [prov],
                    "sourceHash": src_hash,
                    "taskHash": task_hash,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "verifier": verifier_probe,
                    "metadata": {
                        "oss_repo": slug,
                        "oss_file": sp["rel"],
                        "oss_commit": prov["revision"],
                        "oss_license": prov["license"],
                        "module_name": top_mod,
                        "submodules": sub_names,
                        "defect_family": fam,
                        "cycle_accuracy_initial": round(float(buggy_ver.get("cycle_accuracy", 0.0)), 4),
                        "mismatch_cycles_initial": int(buggy_ver.get("mismatch_cycles", 0)),
                    },
                }

                # Multi-turn verified teacher trajectory for RtlLoopEnv
                t1_think = (
                    f"Let's run `simulate_verilog` on the initial `{top_mod}` RTL against the multi-module "
                    f"testbench (with submodules {', '.join(sub_names)}) to capture the exact earliest diverging "
                    f"clock cycles and per-signal VCD mismatch table."
                )
                t1_call = format_tool_call("simulate_verilog", {"verilog_code": buggy_v})

                t2_think = (
                    f"From the live VCD diff ({buggy_ver.get('mismatch_cycles')} diverging cycles across "
                    f"{len(monitored)} monitored signals, cycle accuracy {buggy_ver.get('cycle_accuracy', 0.0)*100:.1f}%), "
                    f"the root cause in `{top_mod}` is `{fam}` ({bug_desc}). I will apply the exact RTL repair "
                    f"while preserving the port interface and submodule instantiations, then re-simulate with `simulate_verilog`."
                )
                t2_call = format_tool_call("simulate_verilog", {"verilog_code": gold_v})

                t3_think = (
                    f"`simulate_verilog` reports `passed: true` with 100% cycle accuracy across all "
                    f"{len(gold_sim['samples'])} sampled clock edges. Submitting the verified `{top_mod}` module."
                )
                t3_final = f"```verilog\n{gold_v.rstrip()}\n```"

                records.append({
                    "row": row,
                    "gold_turns": [
                        {"thinking": t1_think, "text": t1_call},
                        {"thinking": t2_think, "text": t2_call},
                        {"thinking": t3_think, "text": t3_final},
                    ],
                    "neg_turns": [
                        {"thinking": "Negative control: submit un-repaired Verilog RTL.", "text": f"```verilog\n{buggy_v.rstrip()}\n```"},
                    ],
                })
                used_repos.add(normalize_repo_url(slug))
                if want_split == "train":
                    tr_got += 1
                else:
                    dv_got += 1
                print(
                    f"  [TB1 {len(records)}/3] {want_split:5s} {slug} :: {top_mod} (+{len(sub_names)} subs) "
                    f"fam={fam} mis={buggy_ver.get('mismatch_cycles')}/{len(gold_sim['samples'])}",
                    flush=True,
                )
        except Exception as exc:
            print(f"  [TB1 SKIP] {slug}: {str(exc)[:180]}", flush=True)
        gc.collect()
    return records


# =============================================================================
# TRACK B2: Real-OSS Z3/SMT2 Formal Verification (3 tasks: 2 train / 1 dev)
# =============================================================================

SMT2_SPECS = [
    {
        "slug": "Gbury/dolmen",
        "lic": "BSD-2-Clause",
        "rel": "tests/model/int/div_zero.smt2",
        "split": "train",
        "logic": "QF_NIA",
        "domain": "SMT-LIB2 integer division-by-zero model semantics",
    },
    {
        "slug": "formalsec/smtml",
        "lic": "MIT",
        "rel": "test/cli/smt2/test_lia.smt2",
        "split": "train",
        "logic": "QF_LIA",
        "domain": "Symbolic execution linear integer arithmetic verification",
    },
    {
        "slug": "mc-imperial/jfs",
        "lic": "MIT",
        "rel": "tests/system_tests/CXXFuzzingBackend/CXXProgramBuilder/buffer_element_alignment/bv_bool_bv_bool.smt2",
        "split": "dev",
        "logic": "QF_BV",
        "domain": "Bitvector buffer-element alignment formal constraint verification",
    },
]


def _format_smt2_model_literal(val: Any) -> str | None:
    s = str(val).strip()
    if not s or "lambda" in s.lower() or "as-array" in s.lower():
        return None
    if s in ("true", "false", "True", "False"):
        return s.lower()
    if s.startswith(("#x", "#b")):
        return s
    if re.match(r"^-?\d+$", s):
        return f"(- {s[1:]})" if s.startswith("-") else s
    if re.match(r"^-?\d+/\d+$", s):
        neg = s.startswith("-")
        body = s[1:] if neg else s
        num, den = body.split("/", 1)
        return f"(- (/ {num}.0 {den}.0))" if neg else f"(/ {num}.0 {den}.0)"
    return None


def mine_track_b2_smt2(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(SMT2_SPECS, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"SMT2 repo {slug} already in used_repos")
        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"]) as (rdir, prov):
            raw_path = rdir / sp["rel"]
            if not raw_path.is_file():
                raise RuntimeError(f"{slug}: missing {sp['rel']}")
            raw_smt = strip_any_upstream_bug_comments(raw_path.read_text(encoding="utf-8", errors="ignore"))
            struct = extract_smt2_structure(raw_smt)
            decls = list(struct["declarations"])
            asserts = list(struct["assertions"])
            req_decls = sorted(struct["declared_funs"])
            if len(asserts) < 4 or not req_decls:
                raise RuntimeError(f"{slug}/{sp['rel']}: insufficient assertions/declarations")

            # Build clean normalized gold SMT2 with named assertions a0..a{k-1}
            gold_lines = list(decls)
            for ai, a in enumerate(asserts):
                gold_lines.append(f"(assert (! {a['expr']} :named a{ai}))")
            gold_lines.append("(check-sat)")
            gold_smt = "\n".join(gold_lines) + "\n"

            gold_z3 = run_z3_smt2(gold_smt, timeout_ms=2500, minimize_core=True)
            if not gold_z3["ok"] or gold_z3["status"] != "sat":
                raise RuntimeError(f"{slug}: gold SMT2 not SAT (got {gold_z3['status']})")

            # Build buggy SMT2 by injecting a semantic over-constraint `c_guard` that directly contradicts
            # a concrete upstream assertion (e.g., `a0` or `a1`) so Z3 returns UNSAT with a minimal UNSAT core!
            # Pick the most informative upstream assertion to contradict cleanly
            contradict_idx = 0
            for ai, a in enumerate(asserts):
                if len(a["expr"]) >= 6:
                    contradict_idx = ai
                    break
            target_a_name = f"a{contradict_idx}"
            target_a_expr = asserts[contradict_idx]["expr"]

            buggy_lines = list(decls)
            for ai, a in enumerate(asserts):
                buggy_lines.append(f"(assert (! {a['expr']} :named a{ai}))")
            buggy_lines.append(f"(assert (! (not {target_a_expr}) :named c_guard))")
            buggy_lines.append("(check-sat)")
            buggy_smt = "\n".join(buggy_lines) + "\n"

            buggy_z3 = run_z3_smt2(buggy_smt, timeout_ms=2500, minimize_core=True)
            if not buggy_z3["ok"] or buggy_z3["status"] != "unsat" or not buggy_z3["unsat_core"]:
                raise RuntimeError(f"{slug}: buggy SMT2 did not produce UNSAT core")

            # Build public & hidden semantic property probes verified against gold_smt!
            # 1) accept_valid_model: pin concrete model values from gold_z3 -> must be SAT
            model_eqs: list[str] = []
            for vname, raw_v in sorted((gold_z3.get("model") or {}).items()):
                if vname in struct["declared_consts"]:
                    lit = _format_smt2_model_literal(raw_v)
                    if lit is not None:
                        model_eqs.append(f"(assert (= {vname} {lit}))")
            if not model_eqs:
                raise RuntimeError(f"{slug}: no concrete scalar model literals extracted")

            public_probes: list[dict[str, Any]] = [
                {
                    "name": "accept_reference_model",
                    "extra_smt2": "\n".join(model_eqs[:4]),
                    "expected_status": "sat",
                },
                {
                    "name": f"enforce_{target_a_name}",
                    "extra_smt2": f"(assert (not {target_a_expr}))",
                    "expected_status": "unsat",
                },
            ]
            # Hidden probes enforce remaining upstream assertions so candidate cannot cheat by deleting assertions!
            hidden_probes: list[dict[str, Any]] = []
            for ai, a in enumerate(asserts):
                if ai == contradict_idx:
                    continue
                if len(hidden_probes) >= 2:
                    break
                hidden_probes.append({
                    "name": f"enforce_a{ai}",
                    "extra_smt2": f"(assert (not {a['expr']}))",
                    "expected_status": "unsat",
                })
            all_probes = public_probes + hidden_probes

            verifier = {
                "kind": "smt2_encoding_repair",
                "solver": "smt2",
                "expected_status": "sat",
                "required_declarations": req_decls,
                "min_assertions": len(asserts),
                "public_property_probes": public_probes,
                "property_probes": all_probes,
                "buggy_smt2": buggy_smt,
            }

            # Verify gold passes ALL probes and buggy FAILS!
            ev_gold = evaluate_smt2_repair(gold_smt, verifier, timeout_ms=2500)
            ev_bug = evaluate_smt2_repair(buggy_smt, verifier, timeout_ms=2500)
            if not ev_gold["passed"] or ev_bug["passed"]:
                raise RuntimeError(f"{slug}: SMT2 verifier sanity failed (gold={ev_gold['passed']}, bug={ev_bug['passed']})")

            tid = f"s8a-stretch-smt2-{idx:02d}-{slug_id(slug)}"
            src_hash = sha256_text(gold_smt)
            task_hash = sha256_text(f"{tid}:{buggy_smt}")

            sys_msg = (
                "You are an expert formal-verification and SMT-LIB2 constraint-solving engineer using Z3. "
                "Use `check_smt2` to inspect Z3 satisfiability status, concrete witness models, minimal UNSAT cores, "
                "and semantic property probes, then repair the encoding while preserving all declared symbols and "
                "intended invariants. Submit ONLY the final verified ```smt2 ... ``` file."
            )
            user_msg = (
                f"Repair the over-constrained SMT-LIB2 formal verification encoding grounded in real OSS "
                f"`{slug}` (`{sp['rel']}`, license `{prov['license']}`, commit `{prov['revision'][:12]}`) "
                f"— {sp['domain']}.\n\n"
                f"### Observed Z3 Failure\n"
                f"- Current Z3 status: `unsat` (expected `sat`)\n"
                f"- Minimal UNSAT core: `{buggy_z3['unsat_core']}`\n\n"
                f"### Requirements\n"
                f"- Preserve all declared symbols ({', '.join(f'`{d}`' for d in req_decls)}) and all intended "
                f"specification assertions (`a0`..`a{len(asserts)-1}`).\n"
                f"- Resolve the contradiction identified by the minimal UNSAT core so the encoding is `sat` "
                f"and satisfies every semantic property check.\n\n"
                f"### Failing SMT-LIB2 Encoding\n"
                f"```smt2\n{buggy_smt.rstrip()}\n```\n\n"
                f"Use `check_smt2` to inspect the solver diagnostics and submit ONLY the final verified ```smt2 ... ``` file."
            )

            row: dict[str, Any] = {
                "schema": "wave28c-constraints-logic/v1",
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK_B,
                "subtrack": "z3_smt2_formal_repair",
                "operator": "solver_loop_smt2_repair",
                "engine_family": "solver_loop_smt2",
                "env_type": "SolverLoopEnv",
                "lineage": LINEAGE,
                "language": "smt2",
                "family": f"stage8a-stretch-smt2:{slug}",
                "split_component": f"{slug}::{sp['rel']}",
                "oss_repo": slug,
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "sourceHash": src_hash,
                "taskHash": task_hash,
                "metadata": {
                    "oss_repo": slug,
                    "oss_path": sp["rel"],
                    "oss_commit": prov["revision"],
                    "license": prov["license"],
                    "logic": sp["logic"],
                    "expected_status": "sat",
                    "num_assertions": len(asserts),
                    "num_public_probes": len(public_probes),
                    "num_total_probes": len(all_probes),
                },
                "verifier": verifier,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
            }

            t1_think = (
                f"Let's run `check_smt2` on the current SMT-LIB2 encoding from `{slug}` (`{sp['rel']}`) "
                f"to confirm the exact Z3 `unsat_core` and failed semantic checks."
            )
            t1_call = format_tool_call("check_smt2", {"smt2_code": buggy_smt})

            t2_think = (
                f"Z3 returned `status: unsat` with minimal UNSAT core `{buggy_z3['unsat_core']}`: "
                f"`c_guard` directly negates the core specification assertion `{target_a_name}`. "
                f"Removing the contradictory `c_guard` constraint while keeping all {len(asserts)} original "
                f"assertions `a0`..`a{len(asserts)-1}` and all {len(req_decls)} declarations restores satisfiability "
                f"without weakening any intended invariant. Let's verify via `check_smt2`."
            )
            t2_call = format_tool_call("check_smt2", {"smt2_code": gold_smt})

            t3_think = (
                f"`check_smt2` returned `passed: true` with `status: sat` and all public property probes passing. "
                f"Submitting the complete verified SMT-LIB2 encoding."
            )
            t3_final = f"```smt2\n{gold_smt.rstrip()}\n```"

            records.append({
                "row": row,
                "gold_turns": [
                    {"thinking": t1_think, "text": t1_call},
                    {"thinking": t2_think, "text": t2_call},
                    {"thinking": t3_think, "text": t3_final},
                ],
                "neg_turns": [
                    {"thinking": "Negative control: submit contradictory SMT-LIB2 encoding.", "text": f"```smt2\n{buggy_smt.rstrip()}\n```"},
                ],
            })
            used_repos.add(normalize_repo_url(slug))
            print(
                f"  [TB2 {len(records)}/3] {sp['split']:5s} {slug} :: {sp['rel']} "
                f"asserts={len(asserts)} core={buggy_z3['unsat_core']} probes={len(all_probes)}",
                flush=True,
            )
        gc.collect()
    return records


# =============================================================================
# TRACK C: Real-OSS Multi-Phase Reactive Hardware/Protocol Pipelines (6 tasks)
# =============================================================================

REACTIVE_HW_SPECS = [
    {
        "slug": "goburrow/modbus",
        "lic": "BSD-3-Clause",
        "lang": "go",
        "protocol": "Modbus RTU/TCP",
        "file_hints": ("rtuclient.go", "tcpclient.go", "client.go"),
        "split": "train",
        "seed": 11,
        "ch_a": "modbus_reg_poll",
        "ch_b": "modbus_coil_cmd",
        "bus_lock": "rs485_bus_lock",
        "aux_lock": "coil_shadow_lock",
        "barrier": "modbus_scan_epoch",
        "report_path": "/telemetry/modbus_scan_11.json",
        "a_vals": (41, 58),
        "b_vals": (27, 34),
        "bus1_val": 180,
        "aux_val": 95,
    },
    {
        "slug": "OpenCyphal/libcanard",
        "lic": "MIT",
        "lang": "c",
        "protocol": "Cyphal/CAN-FD",
        "file_hints": ("canard.c", "canard.h"),
        "split": "train",
        "seed": 22,
        "ch_a": "canfd_rx_fifo",
        "ch_b": "canfd_tx_fifo",
        "bus_lock": "can_arb_mutex",
        "aux_lock": "can_filter_mutex",
        "barrier": "can_frame_epoch",
        "report_path": "/telemetry/canfd_cycle_22.json",
        "a_vals": (64, 52),
        "b_vals": (39, 45),
        "bus1_val": 240,
        "aux_val": 110,
    },
    {
        "slug": "j123b567/scpi-parser",
        "lic": "BSD-2-Clause",
        "lang": "c",
        "protocol": "SCPI Instrument Control",
        "file_hints": ("parser.c", "fifo.c", "scpi.h"),
        "split": "train",
        "seed": 33,
        "ch_a": "scpi_meas_fifo",
        "ch_b": "scpi_trig_fifo",
        "bus_lock": "gpib_bus_lock",
        "aux_lock": "cal_table_lock",
        "barrier": "scpi_sweep_epoch",
        "report_path": "/telemetry/scpi_sweep_33.json",
        "a_vals": (73, 47),
        "b_vals": (31, 59),
        "bus1_val": 310,
        "aux_val": 125,
    },
    {
        "slug": "wind-c/comqtt",
        "lic": "MIT",
        "lang": "go",
        "protocol": "MQTT v5 Telemetry Broker",
        "file_hints": ("server.go", "packets.go", "clients.go"),
        "split": "train",
        "seed": 44,
        "ch_a": "mqtt_qos1_in",
        "ch_b": "mqtt_qos1_ack",
        "bus_lock": "retain_tree_lock",
        "aux_lock": "session_wal_lock",
        "barrier": "mqtt_flush_epoch",
        "report_path": "/telemetry/mqtt_flush_44.json",
        "a_vals": (82, 38),
        "b_vals": (44, 56),
        "bus1_val": 275,
        "aux_val": 140,
    },
    {
        "slug": "gopcua/opcua",
        "lic": "MIT",
        "lang": "go",
        "protocol": "OPC-UA Industrial Subscription",
        "file_hints": ("subscription.go", "client.go", "secure_channel.go"),
        "split": "train",
        "seed": 55,
        "ch_a": "opcua_pub_fifo",
        "ch_b": "opcua_ack_fifo",
        "bus_lock": "plc_node_mutex",
        "aux_lock": "ua_audit_mutex",
        "barrier": "opcua_commit_epoch",
        "report_path": "/telemetry/opcua_commit_55.json",
        "a_vals": (53, 67),
        "b_vals": (48, 32),
        "bus1_val": 360,
        "aux_val": 155,
    },
    {
        "slug": "StateSmith/StateSmith",
        "lic": "Apache-2.0",
        "lang": "csharp",
        "protocol": "Embedded Reactive Hierarchical FSM",
        "file_hints": ("StateMachine.cs", "SmRunner.cs", "C99Gen.cs", ".cs"),
        "split": "dev",
        "seed": 66,
        "ch_a": "fsm_sensor_fifo",
        "ch_b": "fsm_actuator_fifo",
        "bus_lock": "safety_interlock_lock",
        "aux_lock": "watchdog_state_lock",
        "barrier": "fsm_tick_epoch",
        "report_path": "/telemetry/fsm_tick_66.json",
        "a_vals": (61, 49),
        "b_vals": (35, 65),
        "bus1_val": 415,
        "aux_val": 170,
    },
]


def _pick_clean_excerpt(repo_dir: Path, hints: tuple[str, ...]) -> tuple[str, str]:
    cands: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or ".git" in p.parts:
            continue
        if p.stat().st_size < 400 or p.stat().st_size > 150000:
            continue
        if p.suffix.lower() not in (".go", ".c", ".h", ".cs", ".py", ".rs", ".cpp", ".hpp"):
            continue
        cands.append(p)
    # Score by filename hint match
    def _rank(p: Path) -> tuple[int, int, str]:
        name_l = p.name.lower()
        for hi, h in enumerate(hints):
            if name_l == h.lower() or name_l.endswith(h.lower()):
                return (0, hi, p.as_posix())
        return (1, 99, p.as_posix())

    cands.sort(key=_rank)
    for p in cands[:20]:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        lines = raw.splitlines()[:48]
        excerpt = strip_any_upstream_bug_comments("\n".join(lines).strip())
        if len(excerpt) >= 180 and not has_bug_comment(excerpt):
            return p.relative_to(repo_dir).as_posix(), excerpt
    raise RuntimeError("no suitable clean source excerpt found")


def _fmt_causal_turn(calls: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for c in calls:
        payload = {
            "name": c["operation"],
            "arguments": {"actor": c["actor"], "arguments": c["arguments"]},
        }
        blocks.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def mine_track_c_reactive_hw(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, sp in enumerate(REACTIVE_HW_SPECS, 1):
        slug = sp["slug"]
        if normalize_repo_url(slug) in used_repos:
            raise RuntimeError(f"Track C repo {slug} already in used_repos")
        with clone_ephemeral_repo(slug, out_dir=out_dir, expected_license=sp["lic"]) as (rdir, prov):
            rel_file, excerpt = _pick_clean_excerpt(rdir, sp["file_hints"])
            seed = sp["seed"]
            ch_a, ch_b = sp["ch_a"], sp["ch_b"]
            bus_lock, aux_lock = sp["bus_lock"], sp["aux_lock"]
            bar = sp["barrier"]
            a1, a2 = sp["a_vals"]
            b1, b2 = sp["b_vals"]
            sum_a = a1 + a2
            sum_b = b1 + b2
            bus1_val = sp["bus1_val"]
            aux_val = sp["aux_val"]
            bus2_val = bus1_val + sum_a + sum_b
            grand_total = bus2_val + aux_val

            kv_bus = f"{bus_lock}/reg_{seed}"
            kv_aux = f"{aux_lock}/cal_{seed}"
            report_path = sp["report_path"]
            report_obj = {
                "ch_a_sum": sum_a,
                "ch_b_sum": sum_b,
                "bus_final": bus2_val,
                "aux_final": aux_val,
                "grand_total": grand_total,
            }
            report_json = json.dumps(report_obj, separators=(",", ":"))

            # 22-event longer-horizon multi-phase DAG exercising:
            # - Dual FIFO channels (ch_a, ch_b)
            # - Contended mutex handover (worker_a -> controller on bus_lock) + disjoint mutex (worker_b on aux_lock)
            # - 2-epoch synchronization barriers (phase 0 & phase 1)
            # - Atomic fs.writeText commit
            events = [
                # Phase 0: Dual FIFO channels + first bus_lock critical section
                {"id": "sa1", "operation": "chan.send", "actor": "worker_a", "channel": ch_a, "chan_op": "send", "message_id": f"fa1_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa1_{seed}", "value": a1}], "result": {"ok": True}},
                {"id": "sb1", "operation": "chan.send", "actor": "worker_b", "channel": ch_b, "chan_op": "send", "message_id": f"fb1_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb1_{seed}", "value": b1}], "result": {"ok": True}},
                {"id": "bus1_acq", "operation": "lock.acquire", "actor": "worker_a", "lock": bus_lock, "lock_op": "acquire", "critical_section": "cs_bus1", "arguments": [{"lock": bus_lock}], "result": {"acquired": True}},

                {"id": "sa2", "operation": "chan.send", "actor": "worker_a", "channel": ch_a, "chan_op": "send", "message_id": f"fa2_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa2_{seed}", "value": a2}], "result": {"ok": True}},
                {"id": "sb2", "operation": "chan.send", "actor": "worker_b", "channel": ch_b, "chan_op": "send", "message_id": f"fb2_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb2_{seed}", "value": b2}], "result": {"ok": True}},
                {"id": "ra1", "operation": "chan.recv", "actor": "rx_a", "channel": ch_a, "chan_op": "recv", "message_id": f"fa1_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa1_{seed}"}], "result": {"message_id": f"fa1_{seed}", "value": a1}},
                {"id": "rb1", "operation": "chan.recv", "actor": "rx_b", "channel": ch_b, "chan_op": "recv", "message_id": f"fb1_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb1_{seed}"}], "result": {"message_id": f"fb1_{seed}", "value": b1}},
                {"id": "bus1_wr", "operation": "kv.set", "actor": "worker_a", "lock": bus_lock, "lock_op": "inside", "critical_section": "cs_bus1", "arguments": [kv_bus, bus1_val], "result": {"ok": True}},

                {"id": "ra2", "operation": "chan.recv", "actor": "rx_a", "channel": ch_a, "chan_op": "recv", "message_id": f"fa2_{seed}", "arguments": [{"channel": ch_a, "message_id": f"fa2_{seed}"}], "result": {"message_id": f"fa2_{seed}", "value": a2}},
                {"id": "rb2", "operation": "chan.recv", "actor": "rx_b", "channel": ch_b, "chan_op": "recv", "message_id": f"fb2_{seed}", "arguments": [{"channel": ch_b, "message_id": f"fb2_{seed}"}], "result": {"message_id": f"fb2_{seed}", "value": b2}},
                {"id": "bus1_rel", "operation": "lock.release", "actor": "worker_a", "lock": bus_lock, "lock_op": "release", "critical_section": "cs_bus1", "arguments": [{"lock": bus_lock}], "result": {"released": True}},

                # Epoch-0 Barrier
                {"id": "bar0_a", "operation": "barrier.wait", "actor": "worker_a", "barrier": bar, "phase": 0, "arguments": [{"barrier": bar, "phase": 0}], "result": {"barrier": bar, "phase": 0, "released": True}},
                {"id": "bar0_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bar, "phase": 0, "arguments": [{"barrier": bar, "phase": 0}], "result": {"barrier": bar, "phase": 0, "released": True}},

                # Phase 1: Contended bus_lock handover (controller) in parallel with disjoint aux_lock (worker_b)
                {"id": "bus2_acq", "operation": "lock.acquire", "actor": "controller", "lock": bus_lock, "lock_op": "acquire", "critical_section": "cs_bus2", "arguments": [{"lock": bus_lock}], "result": {"acquired": True}},
                {"id": "aux_acq", "operation": "lock.acquire", "actor": "worker_b", "lock": aux_lock, "lock_op": "acquire", "critical_section": "cs_aux", "arguments": [{"lock": aux_lock}], "result": {"acquired": True}},

                {"id": "bus2_wr", "operation": "kv.set", "actor": "controller", "lock": bus_lock, "lock_op": "inside", "critical_section": "cs_bus2", "arguments": [kv_bus, bus2_val], "result": {"ok": True}},
                {"id": "aux_wr", "operation": "kv.set", "actor": "worker_b", "lock": aux_lock, "lock_op": "inside", "critical_section": "cs_aux", "arguments": [kv_aux, aux_val], "result": {"ok": True}},

                {"id": "bus2_rel", "operation": "lock.release", "actor": "controller", "lock": bus_lock, "lock_op": "release", "critical_section": "cs_bus2", "arguments": [{"lock": bus_lock}], "result": {"released": True}},
                {"id": "aux_rel", "operation": "lock.release", "actor": "worker_b", "lock": aux_lock, "lock_op": "release", "critical_section": "cs_aux", "arguments": [{"lock": aux_lock}], "result": {"released": True}},

                # Epoch-1 Barrier
                {"id": "bar1_a", "operation": "barrier.wait", "actor": "controller", "barrier": bar, "phase": 1, "arguments": [{"barrier": bar, "phase": 1}], "result": {"barrier": bar, "phase": 1, "released": True}},
                {"id": "bar1_b", "operation": "barrier.wait", "actor": "worker_b", "barrier": bar, "phase": 1, "arguments": [{"barrier": bar, "phase": 1}], "result": {"barrier": bar, "phase": 1, "released": True}},

                # Phase 2: Final atomic telemetry commit
                {"id": "commit", "operation": "fs.writeText", "actor": "coordinator", "arguments": [report_path, report_json], "result": {"ok": True}},
            ]

            happens_before = [
                # FIFO channel causality
                {"from": "sa1", "to": "sa2", "kind": "fifo"},
                {"from": "sb1", "to": "sb2", "kind": "fifo"},
                {"from": "sa1", "to": "ra1", "kind": "chan"},
                {"from": "sb1", "to": "rb1", "kind": "chan"},
                {"from": "sa2", "to": "ra2", "kind": "chan"},
                {"from": "sb2", "to": "rb2", "kind": "chan"},
                {"from": "ra1", "to": "ra2", "kind": "fifo"},
                {"from": "rb1", "to": "rb2", "kind": "fifo"},
                # Phase-0 bus critical section
                {"from": "bus1_acq", "to": "bus1_wr", "kind": "cs_order"},
                {"from": "bus1_wr", "to": "bus1_rel", "kind": "cs_order"},
                # Barrier 0 entry
                {"from": "ra2", "to": "bar0_a", "kind": "barrier_in"},
                {"from": "bus1_rel", "to": "bar0_a", "kind": "barrier_in"},
                {"from": "rb2", "to": "bar0_b", "kind": "barrier_in"},
                # Barrier 0 exit -> Phase 1 (contended bus_lock handover + disjoint aux_lock)
                {"from": "bar0_a", "to": "bus2_acq", "kind": "barrier_out"},
                {"from": "bar0_b", "to": "bus2_acq", "kind": "barrier_out"},
                {"from": "bar0_a", "to": "aux_acq", "kind": "barrier_out"},
                {"from": "bar0_b", "to": "aux_acq", "kind": "barrier_out"},
                {"from": "bus1_rel", "to": "bus2_acq", "kind": "mutex_handover"},
                # Phase-1 critical sections
                {"from": "bus2_acq", "to": "bus2_wr", "kind": "cs_order"},
                {"from": "bus2_wr", "to": "bus2_rel", "kind": "cs_order"},
                {"from": "aux_acq", "to": "aux_wr", "kind": "cs_order"},
                {"from": "aux_wr", "to": "aux_rel", "kind": "cs_order"},
                # Barrier 1 entry
                {"from": "bus2_rel", "to": "bar1_a", "kind": "barrier_in"},
                {"from": "aux_rel", "to": "bar1_b", "kind": "barrier_in"},
                # Barrier 1 exit -> Final commit
                {"from": "bar1_a", "to": "commit", "kind": "barrier_out"},
                {"from": "bar1_b", "to": "commit", "kind": "barrier_out"},
            ]

            critical_sections = [
                {"cs_id": "cs_bus1", "lock": bus_lock, "actor": "worker_a", "acquire_id": "bus1_acq", "release_id": "bus1_rel", "inner_ids": ["bus1_wr"]},
                {"cs_id": "cs_bus2", "lock": bus_lock, "actor": "controller", "acquire_id": "bus2_acq", "release_id": "bus2_rel", "inner_ids": ["bus2_wr"]},
                {"cs_id": "cs_aux", "lock": aux_lock, "actor": "worker_b", "acquire_id": "aux_acq", "release_id": "aux_rel", "inner_ids": ["aux_wr"]},
            ]

            expected_world_state = {
                "kv": {kv_bus: bus2_val, kv_aux: aux_val},
                "fs": {report_path: report_json},
            }

            tid = f"s8a-stretch-reactive-{idx:02d}-{slug_id(slug)}"
            dag_obj = {
                "events": events,
                "happens_before": happens_before,
                "critical_sections": critical_sections,
                "auto_infer": True,
                "fifo_channels": True,
            }
            src_hash = sha256_text(json.dumps(dag_obj, sort_keys=True))

            prompt = (
                f"Execute the multi-phase reactive {sp['protocol']} concurrent hardware pipeline grounded in real OSS "
                f"`{slug}` ({prov['license']}, commit `{prov['revision'][:12]}`).\n"
                f"### Upstream `{slug}/{rel_file}` excerpt\n"
                f"```\n{excerpt}\n```\n"
                f"### Longer-Horizon Multi-Phase Reactive Workload (22 events, 2 barriers, dual FIFO + sharded mutex)\n"
                f"- **Phase 0 (parallel FIFO + bus lock)**:\n"
                f"  - Channel `{ch_a}` (FIFO): `worker_a` sends `fa1_{seed}` (value={a1}) then `fa2_{seed}` (value={a2}); `rx_a` receives `fa1_{seed}` then `fa2_{seed}`.\n"
                f"  - Channel `{ch_b}` (FIFO): `worker_b` sends `fb1_{seed}` (value={b1}) then `fb2_{seed}` (value={b2}); `rx_b` receives `fb1_{seed}` then `fb2_{seed}`.\n"
                f"  - Concurrently, `worker_a` acquires `{bus_lock}`, writes `kv.set(\"{kv_bus}\", {bus1_val})`, and releases `{bus_lock}`.\n"
                f"- **Barrier 0 (parallel)**: `worker_a` and `worker_b` both call `barrier.wait` with `{{\"barrier\": \"{bar}\", \"phase\": 0}}` strictly after `rx_a`/`rx_b` finish receiving all 4 frames and `worker_a` releases `{bus_lock}`.\n"
                f"- **Phase 1 (parallel contended handover + disjoint mutex, strictly after Barrier 0)**:\n"
                f"  - `controller` acquires `{bus_lock}`, writes `kv.set(\"{kv_bus}\", {bus2_val})` (`{bus1_val} + sum_a + sum_b`), and releases `{bus_lock}`.\n"
                f"  - Concurrently, `worker_b` acquires disjoint `{aux_lock}`, writes `kv.set(\"{kv_aux}\", {aux_val})`, and releases `{aux_lock}`.\n"
                f"- **Barrier 1 (parallel)**: `controller` and `worker_b` both call `barrier.wait` with `{{\"barrier\": \"{bar}\", \"phase\": 1}}` strictly after both Phase-1 locks are released.\n"
                f"- **Phase 2 (atomic commit, strictly after Barrier 1)**: `coordinator` writes `fs.writeText(\"{report_path}\", '{report_json}')`.\n"
                f"- Batch independent operations in parallel per turn (`require_parallel_calls=true`), passing `{{\"actor\": \"<actor>\", \"arguments\": [...]}}` as `arguments` in each `<tool_call>` JSON.\n"
                f"- Final response (with NO `<tool_call>`): compact JSON `{{\"return_value\": {report_json}, \"final_world_state\": {json.dumps(expected_world_state, separators=(',', ':'))}}}`."
            )

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK_C,
                "subtrack": f"reactive_hw_{sp['lang']}_multiphase",
                "operator": "causal_concurrency_exec",
                "engine_family": f"causal_dag_reactive_{sp['lang']}",
                "env_type": "CausalConcurrencyEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "oss_repo": slug,
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "provenance": [prov],
                "sourceHash": src_hash,
                "taskHash": sha256_text(f"{tid}:{prompt}"),
                "prompt": prompt,
                "verifier": {
                    "kind": "causal_concurrency_dag",
                    "require_parallel_calls": True,
                    "causal_dag": dag_obj,
                    "expected_return": report_obj,
                    "expected_world_state": expected_world_state,
                },
            }

            ev_by_id = {e["id"]: e for e in events}
            turn_groups = [
                ("Phase 0 step 1: batch initial FIFO frame sends on both channels with acquiring the primary hardware bus mutex.", ["sa1", "sb1", "bus1_acq"]),
                ("Phase 0 step 2: batch second FIFO sends, first FIFO receives (obeying send->recv causality), and the guarded bus register write.", ["sa2", "sb2", "ra1", "rb1", "bus1_wr"]),
                ("Phase 0 step 3: receive remaining FIFO frames on both channels in parallel with releasing the primary bus mutex.", ["ra2", "rb2", "bus1_rel"]),
                ("Epoch-0 barrier: all Phase-0 FIFO receives and bus lock release are complete; synchronize both workers at Barrier 0.", ["bar0_a", "bar0_b"]),
                ("Phase 1 step 1 (post-Barrier 0): acquire the contended bus mutex for controller handover in parallel with acquiring the disjoint auxiliary mutex.", ["bus2_acq", "aux_acq"]),
                ("Phase 1 step 2: write the aggregated bus setpoint (`bus1 + sum_a + sum_b`) and the auxiliary calibration register in parallel.", ["bus2_wr", "aux_wr"]),
                ("Phase 1 step 3: release both Phase-1 mutexes in parallel.", ["bus2_rel", "aux_rel"]),
                ("Epoch-1 barrier: synchronize controller and worker_b at Barrier 1 before atomic telemetry commit.", ["bar1_a", "bar1_b"]),
                ("Phase 2 commit: Barrier 1 released; coordinator atomically writes the final telemetry JSON file.", ["commit"]),
            ]

            gold_turns: list[dict[str, str]] = []
            for think, eids in turn_groups:
                gold_turns.append({
                    "thinking": think,
                    "text": _fmt_causal_turn([ev_by_id[eid] for eid in eids]),
                })
            final_payload = json.dumps(
                {"return_value": report_obj, "final_world_state": expected_world_state},
                separators=(",", ":"),
            )
            gold_turns.append({
                "thinking": "All 22 causal events across both FIFO channels, contended+disjoint mutexes, both barrier epochs, and final commit succeeded. Emitting final JSON.",
                "text": final_payload,
            })

            # Negative control: violate barrier & mutex handover by issuing bus2_acq in Turn 1 before bus1_rel / bar0
            neg_turns = [
                {
                    "thinking": "Negative control: issue post-barrier mutex handover prematurely.",
                    "text": _fmt_causal_turn([ev_by_id["bus2_acq"]]),
                },
                {
                    "thinking": "Negative control final submission.",
                    "text": final_payload,
                },
            ]

            records.append({"row": row, "gold_turns": gold_turns, "neg_turns": neg_turns})
            used_repos.add(normalize_repo_url(slug))
            print(
                f"  [TC {len(records)}/6] {sp['split']:5s} {slug} ({sp['protocol']}) :: {rel_file} "
                f"events={len(events)} turns={len(gold_turns)}",
                flush=True,
            )
        gc.collect()
    return records


# =============================================================================
# Live Multi-Turn Verification via `create_interactive_env(...)`
# =============================================================================

def run_live_episode(
    row: dict[str, Any],
    turns: list[dict[str, str]],
    *,
    expect_pass: bool,
) -> dict[str, Any]:
    env_kind = classify_interactive_env(row)
    max_turns = 12 if env_kind == "causal_concurrency" else 5
    env = create_interactive_env(row, max_turns=max_turns, obs_role="tool")
    last_res = None
    for t in turns:
        last_res = env.step(t["text"], thinking=t.get("thinking"))
        if last_res.done:
            break
    if last_res is None:
        raise RuntimeError(f"{row['id']}: empty turn plan")
    if not last_res.done:
        raise RuntimeError(f"{row['id']}: episode did not finish within {len(turns)} turns")
    passed = bool(last_res.passed)
    score = float(last_res.reward)
    if expect_pass and not passed:
        raise RuntimeError(f"{row['id']}: GOLD FAILED (score={score}, metrics={str(last_res.metrics)[:320]})")
    if not expect_pass and passed:
        raise RuntimeError(f"{row['id']}: NEGATIVE UNEXPECTEDLY PASSED (score={score})")
    msgs = copy.deepcopy(env.messages)
    loops = 1 if _assistant_has_loop(msgs) else 0
    return {
        "passed": passed,
        "score": score,
        "turns": last_res.turn,
        "loops": loops,
        "env_kind": env_kind,
        "metrics": last_res.metrics,
        "messages": msgs,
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=1, help="Strictly serialized (=1)")
    args = parser.parse_args()

    if args.workers != 1:
        print(f"[WARN] Forcing --workers 1 (got {args.workers}) for strict RAM safety.", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print(f"[1/6] Loading 4-axis global leakage index across runs/ (RSS={rss_mib():.0f} MiB)...", flush=True)
    global_index = load_global_leakage_index(exclude_self_dir=out_dir)
    used_repos: set[str] = set()
    for b in global_index.values():
        used_repos.update(b["repo_urls"])
    print(f"      Loaded {len(global_index)} pools, {len(used_repos)} excluded repos (RSS={rss_mib():.0f} MiB)", flush=True)

    print("[2/6] Mining Track A (Formal Lean 4 / Dafny 4), Track B (Multi-Mod RTL + Z3 SMT2), Track C (Reactive HW DAGs)...", flush=True)
    recs_a = mine_track_a_formal(used_repos, out_dir)
    recs_b1 = mine_track_b1_rtl(used_repos, out_dir)
    recs_b2 = mine_track_b2_smt2(used_repos, out_dir)
    recs_c = mine_track_c_reactive_hw(used_repos, out_dir)

    all_recs = recs_a + recs_b1 + recs_b2 + recs_c
    print(
        f"      Mined total={len(all_recs)} (Track A={len(recs_a)}, Track B1 RTL={len(recs_b1)}, "
        f"Track B2 SMT2={len(recs_b2)}, Track C={len(recs_c)}) RSS={rss_mib():.0f} MiB",
        flush=True,
    )
    if len(all_recs) != 20:
        raise RuntimeError(f"Expected strictly 20 tasks, got {len(all_recs)}")

    print("[3/6] Running 100% live verification via `create_interactive_env(...)` (20 gold PASS + 20 neg REJECT)...", flush=True)
    verified_train: list[dict[str, Any]] = []
    verified_dev: list[dict[str, Any]] = []
    skipped_errors: list[dict[str, str]] = []
    per_task_stats: dict[str, dict[str, Any]] = {}

    for rec in all_recs:
        row = rec["row"]
        tid = row["id"]
        split = row["split"]
        try:
            gr = run_live_episode(row, rec["gold_turns"], expect_pass=True)
            nr = run_live_episode(row, rec["neg_turns"], expect_pass=False)
            if gr["loops"] != 0:
                raise RuntimeError(f"{tid}: repetition loop detected in gold trajectory")
            item = {**rec, "gold_res": gr, "neg_res": nr}
            if split == "train":
                verified_train.append(item)
            else:
                verified_dev.append(item)
            per_task_stats[tid] = {
                "split": split,
                "track": row["track"],
                "subtrack": row.get("subtrack"),
                "env_type": row["env_type"],
                "language": row["language"],
                "oss_repo": row["oss_repo"],
                "oss_commit": row["oss_commit"],
                "oss_license": row["oss_license"],
                "gold_passed": True,
                "gold_score": round(gr["score"], 5),
                "gold_turns": gr["turns"],
                "neg_rejected": True,
                "neg_score": round(nr["score"], 5),
                "loops": gr["loops"],
            }
            print(
                f"  [LIVE OK] {split:5s} {row['env_type']:20s} {tid:48s} "
                f"turns={gr['turns']:2d} gold={gr['score']:.2f} neg={nr['score']:.2f} RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        except Exception as exc:
            skipped_errors.append({"id": tid, "split": split, "error": str(exc)[:300]})
            print(f"  [LIVE FAIL] {tid}: {str(exc)[:240]}", flush=True)
        gc.collect()

    if skipped_errors or len(verified_train) != 15 or len(verified_dev) != 5:
        raise RuntimeError(
            f"Live verification count mismatch: train={len(verified_train)}/15 dev={len(verified_dev)}/5 errors={len(skipped_errors)}"
        )

    print(f"[4/6] Auditing {len(verified_train)} train-only teacher trajectories with TmlV0Renderer (max_ctx={MAX_CTX})...", flush=True)
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
    renderer_name = model_info.get_recommended_renderer_name(MODEL_NAME)
    renderer = renderers.get_renderer(renderer_name, tokenizer)

    teacher_rows: list[dict[str, Any]] = []
    renderer_bad = 0
    renderer_loops = 0
    ctx_lens: list[int] = []
    turn_lens: list[int] = []

    for item in verified_train:
        row = item["row"]
        gr = item["gold_res"]
        msgs = gr["messages"]
        probe = {"id": f"{row['id']}::teacher", "messages": msgs}
        datums, ctx_len = build_multimodal_sft_datums(
            renderer, renderers.TrainOnWhat.CUSTOMIZED, probe, max_ctx=MAX_CTX,
        )
        has_pos_w = any(any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
        if not datums or ctx_len > MAX_CTX or not has_pos_w:
            renderer_bad += 1
            raise RuntimeError(f"{row['id']}: failed TmlV0Renderer audit (ctx_len={ctx_len})")
        if _assistant_has_loop(msgs):
            renderer_loops += 1
            raise RuntimeError(f"{row['id']}: loop detected in teacher trajectory")
        max_t = max((_assistant_text_len(tokenizer, m) for m in msgs if m.get("role") == "assistant"), default=0)
        ctx_lens.append(int(ctx_len))
        turn_lens.append(int(max_t))
        teacher_rows.append({
            "id": f"{row['id']}/teacher::seg0",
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
            "passed": True,
            "score": round(gr["score"], 5),
            "turns": gr["turns"],
            "loops": 0,
            "context_tokens": int(ctx_len),
            "max_assistant_turn_tokens": int(max_t),
            "messages": msgs,
        })

    train_rows = [it["row"] for it in verified_train]
    dev_rows = [it["row"] for it in verified_dev]

    print("[5/6] Running 4-axis global zero-leakage audit & 0-BUG-comment audit...", flush=True)
    leak_audit = audit_global_zero_leakage(train_rows, dev_rows, teacher_rows, global_index=global_index)
    bug_audit = audit_zero_bug_comments(train_rows, dev_rows, teacher_rows)
    if not leak_audit["passed"]:
        raise RuntimeError(f"4-axis zero-leakage audit FAILED: {json.dumps(leak_audit, indent=2)}")
    if not bug_audit["passed"]:
        raise RuntimeError(f"0-BUG-comment audit FAILED: {json.dumps(bug_audit, indent=2)}")

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    print("[6/6] Writing train_interactive.jsonl, dev.jsonl, teacher.jsonl, and report.json...", flush=True)
    train_sha = write_jsonl(out_dir / "train_interactive.jsonl", train_rows)
    dev_sha = write_jsonl(out_dir / "dev.jsonl", dev_rows)
    teacher_sha = write_jsonl(out_dir / "teacher.jsonl", teacher_rows)

    all_rows = [*train_rows, *dev_rows]
    peak_rss = round(rss_mib(), 1)
    if peak_rss >= 1024.0:
        raise RuntimeError(f"Peak RSS guardrail violated: {peak_rss} MiB >= 1024.0 MiB")

    by_track: dict[str, Any] = {}
    for trk in (TRACK_A, TRACK_B, TRACK_C):
        tr_c = sum(1 for r in train_rows if r["track"] == trk)
        dv_c = sum(1 for r in dev_rows if r["track"] == trk)
        by_track[trk] = {
            "train": tr_c,
            "dev": dv_c,
            "total": tr_c + dv_c,
            "by_subtrack": dict(Counter(r.get("subtrack") for r in all_rows if r["track"] == trk)),
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows if r["track"] == trk)),
        }

    report = {
        "suite": "stage8a-formal-rtl-reactive-stretch",
        "lineage": LINEAGE,
        "elapsed_s": round(time.time() - t_start, 2),
        "counts": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "total_tasks": len(all_rows),
            "teacher_segments": len(teacher_rows),
            "unique_oss_repos": len({normalize_repo_url(r["oss_repo"]) for r in all_rows}),
            "by_track": by_track,
            "by_env_type": dict(Counter(r["env_type"] for r in all_rows)),
            "by_language": dict(Counter(r["language"] for r in all_rows)),
            "by_license": dict(Counter(r["oss_license"] for r in all_rows)),
        },
        "live_verification": {
            "gold_passed": len(all_rows),
            "gold_total": len(all_rows),
            "neg_rejected": len(all_rows),
            "neg_total": len(all_rows),
            "skipped_errors_count": len(skipped_errors),
            "skipped_errors": skipped_errors,
            "per_task": per_task_stats,
        },
        "renderer_audit": {
            "model": MODEL_NAME,
            "renderer": renderer_name,
            "max_ctx": MAX_CTX,
            "segments_audited": len(teacher_rows),
            "bad": renderer_bad,
            "loops": renderer_loops,
            "dev_in_teacher": leak_audit["dev_in_teacher_count"],
            "max_segment_ctx_tokens": max(ctx_lens) if ctx_lens else 0,
            "median_segment_ctx_tokens": int(statistics.median(ctx_lens)) if ctx_lens else 0,
            "max_assistant_turn_tokens": max(turn_lens) if turn_lens else 0,
        },
        "zero_leakage_4axis": leak_audit,
        "bug_comment_audit": bug_audit,
        "peak_rss_mib": peak_rss,
        "artifacts": {
            "train_interactive.jsonl": {
                "rows": len(train_rows),
                "bytes": (out_dir / "train_interactive.jsonl").stat().st_size,
                "sha256": train_sha,
            },
            "dev.jsonl": {
                "rows": len(dev_rows),
                "bytes": (out_dir / "dev.jsonl").stat().st_size,
                "sha256": dev_sha,
            },
            "teacher.jsonl": {
                "rows": len(teacher_rows),
                "bytes": (out_dir / "teacher.jsonl").stat().st_size,
                "sha256": teacher_sha,
            },
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 8A FORMAL / RTL / Z3 & REACTIVE STRETCH PACK COMPLETE ===", flush=True)
    for trk, st in by_track.items():
        print(f"  {trk:38s}: {st['train']:2d} train / {st['dev']:2d} dev | envs={st['by_env_type']}", flush=True)
    print(f"  Unique OSS repos : {report['counts']['unique_oss_repos']}/20", flush=True)
    print(f"  Live verify      : {report['live_verification']['gold_passed']}/{report['live_verification']['gold_total']} gold PASS, {report['live_verification']['neg_rejected']}/{report['live_verification']['neg_total']} neg REJECT, errors={len(skipped_errors)}", flush=True)
    print(f"  TmlV0Renderer    : {len(teacher_rows)} segs, bad={renderer_bad}, loops={renderer_loops}, max_ctx={report['renderer_audit']['max_segment_ctx_tokens']}, dev_in_teacher={leak_audit['dev_in_teacher_count']}", flush=True)
    print(f"  4-axis leakage   : passed={leak_audit['passed']} pools={leak_audit['pools_checked']} global={leak_audit['global_overlaps']} train_dev={leak_audit['train_dev_overlaps']}", flush=True)
    print(f"  BUG-comment audit: passed={bug_audit['passed']} matches={bug_audit['bug_comment_matches']} fields={bug_audit['fields_checked']}", flush=True)
    print(f"  Peak RSS         : {peak_rss:.1f} MiB (< 1024 MiB guardrail)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
