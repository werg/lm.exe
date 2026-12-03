#!/usr/bin/env python3
"""Shared real-OSS repo management, strict zero-overlap scanning, real native
C/Bash/WASM side-effect & mechanistic_trace capture, live Bridge gold/negative
replay verification, OPSD hint audit, and TmlV0Renderer 65K dry-run for Wave 48.
"""

from __future__ import annotations

from collections import Counter
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_EXTRA_PATHS = [
    str(Path.home() / ".local" / "bin"),
    str(Path.home() / ".local" / "go" / "bin"),
    str(Path.home() / ".nix-profile" / "bin"),
]
_cur_path = os.environ.get("PATH", "")
_path_parts = _cur_path.split(os.pathsep) if _cur_path else []
for _ep in reversed(_EXTRA_PATHS):
    if _ep not in _path_parts and Path(_ep).is_dir():
        _path_parts.insert(0, _ep)
os.environ["PATH"] = os.pathsep.join(_path_parts)
os.environ["OMP_NUM_THREADS"] = "1"

from tinker_js.runner import Bridge, BridgeError, _step_action, atomic_json, write_jsonl  # noqa: E402
from tinker_multilang.execution import (  # noqa: E402
    export_multilang_example,
    prepare_multilang_task,
)

WAVE_NAME = "wave48-c-bash-wasm-bridge-exec"
CLONE_ROOT = Path("/tmp/wave48_oss_repos")
WASM_BUILD_ROOT = Path("/tmp/wave48_wasm_build")
OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

LANGUAGES = ("c", "bash", "wasm")
MAX_CTX_TOKENS = 65536
MAX_PROMPT_TOKENS_BUDGET = 12000
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "MIT-0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "ISC",
    "Unlicense",
    "0BSD",
    "Zlib",
    "CC0-1.0",
})


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def venv_python() -> str:
    cand = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    return str(cand) if cand.is_file() else sys.executable


# ---------------------------------------------------------------------------
# Strict Permissive License Detection & Shallow Repo Cloning
# ---------------------------------------------------------------------------

def detect_permissive_license(repo_dir: Path) -> str:
    """Detect license from LICENSE/COPYING/README/headers, strictly rejecting copyleft."""
    candidates = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and any(k in p.name.lower() for k in ("license", "licence", "copying"))
    ]
    readmes = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and "readme" in p.name.lower()
    ]
    headers = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and p.suffix in (".h", ".c", ".sh")
    ][:4]
    for cand in [*candidates, *readmes, *headers]:
        text = cand.read_text(encoding="utf-8", errors="ignore")[:8000].lower()
        if "cc0 1.0" in text or "cc0-1.0" in text:
            return "CC0-1.0"
        if "apache license" in text and "2.0" in text:
            return "Apache-2.0"
        if "unlicense" in text or "this is free and unencumbered software released into the public domain" in text:
            return "Unlicense"
        if "mit-0" in text or "public domain or mit-0" in text:
            return "MIT-0"
        if "mit license" in text or "the mit license" in text or "permission is hereby granted, free of charge" in text:
            return "MIT"
        if "2-clause bsd" in text or "two-clause bsd" in text:
            return "BSD-2-Clause"
        if "redistribution and use in source and binary forms" in text:
            if "neither the name of" in text:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "isc license" in text:
            return "ISC"
        if "zero-clause bsd" in text or "0bsd" in text:
            return "0BSD"
        if "zlib license" in text:
            return "Zlib"
        if "gnu lesser general public license" in text or "lgpl" in text:
            return "LGPL"
        if "gnu general public license" in text or "gnu affero general public license" in text:
            return "GPL"
    return "UNKNOWN"


_REPO_META_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_REPO_LOCK = threading.Lock()


def ensure_oss_repo(lang: str, repo: str, *, timeout_s: int = 60) -> tuple[Path, dict[str, Any]]:
    """Shallow-clone permissive OSS repo into `/tmp/wave48_oss_repos/<lang>/<slug>`."""
    slug = repo.replace("/", "__")
    dest = CLONE_ROOT / lang / slug
    with _REPO_LOCK:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest / ".git").exists():
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            url = f"https://github.com/{repo}.git"
            last_err = ""
            for attempt in range(3):
                proc = subprocess.run(
                    ["git", "clone", "--depth", "1", "--quiet", url, str(dest)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if proc.returncode == 0 and (dest / ".git").exists():
                    break
                last_err = proc.stderr.strip()[:300]
                shutil.rmtree(dest, ignore_errors=True)
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
            else:
                raise RuntimeError(f"git clone {repo} failed: {last_err}")

        key = (lang, repo)
        if key not in _REPO_META_CACHE:
            commit = subprocess.check_output(
                ["git", "-C", str(dest), "rev-parse", "HEAD"],
                text=True,
                timeout=15,
            ).strip()
            lic = detect_permissive_license(dest)
            if lic not in PERMISSIVE_LICENSES:
                raise ValueError(f"Non-permissive or unknown license {lic!r} for {repo}")
            _REPO_META_CACHE[key] = {
                "oss_repo": repo,
                "oss_url": f"https://github.com/{repo}",
                "oss_ref": "HEAD",
                "oss_commit": commit,
                "oss_license": lic,
            }
        return dest, dict(_REPO_META_CACHE[key])


def read_oss_files(repo_dir: Path, file_map: Mapping[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for target_path, rel_src in file_map.items():
        p = repo_dir / rel_src
        if not p.is_file():
            raise FileNotFoundError(f"Missing vendored OSS file {rel_src} in {repo_dir}")
        out[target_path] = p.read_text(encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Strict Zero-Overlap Scanner Across Frozen Evals & ALL runs/**/*.jsonl
# ---------------------------------------------------------------------------

def norm_repo(val: Any) -> str:
    s = str(val or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^https?://github\.com/", "", s)
    s = re.sub(r"^github:", "", s)
    s = re.sub(r"\.git$", "", s)
    s = s.replace("__", "/").strip("/")
    parts = s.split("/")
    if len(parts) >= 2 and all(parts[:2]):
        return f"{parts[0]}/{parts[1]}"
    return ""


def _extract_repos_recursive(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in (
                "oss_repo",
                "repo",
                "repository",
                "github",
                "sourcerepo",
                "ossrepo",
                "oss_url",
                "repo_url",
                "upstream_repo",
            ):
                if isinstance(v, str) and ("/" in v or "__" in v):
                    r = norm_repo(v)
                    if r:
                        out.add(r)
            elif isinstance(v, (dict, list)):
                _extract_repos_recursive(v, out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _extract_repos_recursive(item, out)


def _extract_row_identities(row: Mapping[str, Any]) -> dict[str, Any]:
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    task = row.get("task") if isinstance(row.get("task"), Mapping) else {}
    tmeta = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    repo = ""
    for d in (meta, tmeta):
        for k in ("oss_repo", "repo", "repository", "github"):
            if isinstance(d.get(k), str) and d[k].strip():
                repo = norm_repo(d[k])
                if repo:
                    break
        if repo:
            break
    sha = str(meta.get("oss_commit") or tmeta.get("oss_commit") or "").strip().lower()
    raw_files = meta.get("oss_files") or tmeta.get("oss_files") or []
    oss_files = [
        f"{repo}:{str(f).strip()}"
        for f in raw_files
        if repo and isinstance(f, str) and f.strip()
    ]
    return {
        "repo": repo,
        "commit": sha,
        "id": str(row.get("id") or ""),
        "family": str(row.get("family") or ""),
        "sourceHash": str(row.get("sourceHash") or ""),
        "taskHash": str(row.get("taskHash") or ""),
        "oss_files": oss_files,
    }


def scan_all_external_runs(runs_root: Path | None = None) -> dict[str, Any]:
    """Scan EVERY JSONL under `runs/` (excluding Wave 48) with explicit frozen-eval tracking."""
    root = runs_root or (REPO_ROOT / "runs")
    repos: set[str] = set()
    eval_repos: set[str] = set()
    frozen_rpb_repos: set[str] = set()
    frozen_rpb_files: set[str] = set()
    frozen_rpb_ids: set[str] = set()
    frozen_rpb_source_hashes: set[str] = set()
    frozen_rpb_task_hashes: set[str] = set()
    commits: set[str] = set()
    ids: set[str] = set()
    families: set[str] = set()
    source_hashes: set[str] = set()
    task_hashes: set[str] = set()
    files_scanned = 0
    frozen_rpb_files_scanned = 0

    _DERIVED_PREFIXES = ("clean-slate-", "inkling-", "eval-", "stage")
    _DERIVED_FILENAMES = {
        "privileged_traces.jsonl",
        "rollout_trajectories.jsonl",
        "distill_trajectories.jsonl",
        "metrics.jsonl",
        "results.jsonl",
        "predictions.jsonl",
        "checkpoints.jsonl",
        "update-ledger.jsonl",
        "recovery-checkpoints.jsonl",
        "infrastructure-errors.jsonl",
    }

    for p in sorted(root.rglob("*.jsonl")):
        rel = p.relative_to(root).as_posix().lower()
        if rel.startswith(WAVE_NAME):
            continue
        top_dir = rel.split("/", 1)[0]
        if any(top_dir.startswith(pref) for pref in _DERIVED_PREFIXES) or p.name.lower() in _DERIVED_FILENAMES:
            continue
        files_scanned += 1
        is_eval = ("bench" in rel) or ("eval" in rel)
        is_rpb = top_dir in ("real-polyglot-bench-v2", "polyglot-bench-v1")
        if is_rpb:
            frozen_rpb_files_scanned += 1
        file_repos: set[str] = set()
        try:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    _extract_repos_recursive(rec, file_repos)
                    ident = _extract_row_identities(rec)
                    if ident["commit"]:
                        commits.add(ident["commit"])
                    if ident["id"]:
                        ids.add(ident["id"])
                        if is_rpb:
                            frozen_rpb_ids.add(ident["id"])
                    if ident["family"]:
                        families.add(ident["family"])
                    if ident["sourceHash"]:
                        source_hashes.add(ident["sourceHash"])
                        if is_rpb:
                            frozen_rpb_source_hashes.add(ident["sourceHash"])
                    if ident["taskHash"]:
                        task_hashes.add(ident["taskHash"])
                        if is_rpb:
                            frozen_rpb_task_hashes.add(ident["taskHash"])
                    if is_rpb:
                        for of in ident["oss_files"]:
                            frozen_rpb_files.add(of)
        except Exception:
            continue
        repos |= file_repos
        if is_eval:
            eval_repos |= file_repos
        if is_rpb:
            frozen_rpb_repos |= file_repos

    return {
        "files_scanned": files_scanned,
        "frozen_rpb_files_scanned": frozen_rpb_files_scanned,
        "repos": repos,
        "eval_repos": eval_repos,
        "frozen_rpb_repos": frozen_rpb_repos,
        "frozen_rpb_files": frozen_rpb_files,
        "frozen_rpb_ids": frozen_rpb_ids,
        "frozen_rpb_sourceHashes": frozen_rpb_source_hashes,
        "frozen_rpb_taskHashes": frozen_rpb_task_hashes,
        "commits": commits,
        "ids": ids,
        "families": families,
        "sourceHashes": source_hashes,
        "taskHashes": task_hashes,
    }


def audit_zero_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Enforce ZERO overlap internally (train vs eval), vs frozen polyglot benches, AND vs all runs/."""
    ext = scan_all_external_runs(runs_root=runs_root)

    def _collect(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {
            "repo": set(),
            "commit": set(),
            "id": set(),
            "family": set(),
            "sourceHash": set(),
            "taskHash": set(),
            "oss_file": set(),
        }
        for r in rows:
            ident = _extract_row_identities(r)
            for k in ("repo", "commit", "id", "family", "sourceHash", "taskHash"):
                if ident[k]:
                    out[k].add(ident[k])
            for of in ident["oss_files"]:
                out["oss_file"].add(of)
        return out

    tr = _collect(train_rows)
    ev = _collect(eval_rows)
    both = {k: tr[k] | ev[k] for k in tr}

    internal_overlaps = {
        "repo": sorted(tr["repo"] & ev["repo"]),
        "commit": sorted(tr["commit"] & ev["commit"]),
        "id": sorted(tr["id"] & ev["id"]),
        "family": sorted(tr["family"] & ev["family"]),
        "sourceHash": sorted(tr["sourceHash"] & ev["sourceHash"]),
        "taskHash": sorted(tr["taskHash"] & ev["taskHash"]),
    }
    frozen_rpb_overlaps = {
        "repo": sorted(both["repo"] & ext["frozen_rpb_repos"]),
        "oss_file": sorted(both["oss_file"] & ext["frozen_rpb_files"]),
        "id": sorted(both["id"] & ext["frozen_rpb_ids"]),
        "sourceHash": sorted(both["sourceHash"] & ext["frozen_rpb_sourceHashes"]),
        "taskHash": sorted(both["taskHash"] & ext["frozen_rpb_taskHashes"]),
    }
    external_overlaps = {
        "repo": sorted(both["repo"] & ext["repos"]),
        "eval_repo": sorted(both["repo"] & ext["eval_repos"]),
        "commit": sorted(both["commit"] & ext["commits"]),
        "id": sorted(both["id"] & ext["ids"]),
        "family": sorted(both["family"] & ext["families"]),
        "sourceHash": sorted(both["sourceHash"] & ext["sourceHashes"]),
        "taskHash": sorted(both["taskHash"] & ext["taskHashes"]),
    }

    zero_leaks = (
        all(len(v) == 0 for v in internal_overlaps.values())
        and all(len(v) == 0 for v in frozen_rpb_overlaps.values())
        and all(len(v) == 0 for v in external_overlaps.values())
    )
    return {
        "passed": zero_leaks,
        "zero_leaks": zero_leaks,
        "external_jsonl_files_scanned": ext["files_scanned"],
        "frozen_rpb_jsonl_files_scanned": ext["frozen_rpb_files_scanned"],
        "external_unique_repos": len(ext["repos"]),
        "train_unique_repos": sorted(tr["repo"]),
        "eval_unique_repos": sorted(ev["repo"]),
        "total_unique_repos": len(both["repo"]),
        "internal_train_vs_eval_overlaps": internal_overlaps,
        "frozen_polyglot_bench_overlaps": frozen_rpb_overlaps,
        "external_vs_all_runs_overlaps": external_overlaps,
    }


# ---------------------------------------------------------------------------
# Code Load Plan & Real-IO Multilang Exporter (C & Bash) + Mechanistic Trace
# ---------------------------------------------------------------------------

def smart_code_load_plan(
    files: Mapping[str, str],
    entry_file: str,
    *,
    max_full_bytes: int = 6500,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    """Build compact bounded `codeLoadPlan` (whole file for small files, outline for larger ones)."""
    others = [rel for rel in sorted(files.keys()) if rel != entry_file]
    others.sort(key=lambda r: (r.count("/"), len(files[r])))
    reqs: list[dict[str, Any]] = []
    for rel in others[:max_items]:
        size = len(files[rel].encode("utf-8"))
        if size <= max_full_bytes:
            reqs.append({"path": rel})
        else:
            reqs.append({"path": rel, "mode": "outline"})
    return reqs


def _clip(text: str, limit: int) -> str:
    s = str(text or "")
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)] + "..."


def build_authentic_multilang_mechanistic_trace(
    *,
    lang: str,
    oss_repo: str,
    entry_file: str,
    argv: Sequence[str],
    trace_turns: Sequence[Sequence[str]] | None,
    recorded_calls: Sequence[Mapping[str, Any]],
    initial_world: Mapping[str, Any],
    final_world: Mapping[str, Any],
    expected_cli: Mapping[str, Any] | None,
) -> str:
    """Assemble a concise, authentic, non-boilerplate mechanistic trace from real native
    execution instrumentation + chronological strace/HTTP/FS transitions + state-note checkpoints.
    """
    lines: list[str] = []
    lines.append(f"exec {lang} entry={entry_file} argv={json_compact(list(argv))} repo={oss_repo}")

    # 1. Include genuine native AST / bash-x instrumented lines (deduped & bounded)
    native_lines: list[str] = []
    seen_counts: Counter[str] = Counter()
    if trace_turns:
        for turn in trace_turns:
            for ln in turn:
                s = str(ln).strip()
                if not s:
                    continue
                if native_lines and native_lines[-1] == s:
                    continue
                # Keep at most 2 occurrences of any single instrumented line so loops stay compact
                if seen_counts[s] >= 2:
                    continue
                seen_counts[s] += 1
                native_lines.append(s)
                if len(native_lines) >= 24:
                    break
            if len(native_lines) >= 24:
                break
    if native_lines:
        lines.append("[NATIVE_TRACE]")
        lines.extend(native_lines)

    # 2. Chronological real OS side-effect ledger (from strace -f + _RecordingHttpProxy)
    lines.append("[CHRONOLOGICAL_IO]")
    for idx, call in enumerate(recorded_calls[:24], 1):
        op = str(call.get("operation") or "")
        args = call.get("arguments") or []
        status = str(call.get("status") or "ok")
        res = call.get("result")
        if op == "http.request" and args and isinstance(args[0], Mapping):
            req = args[0]
            method = req.get("method", "GET")
            url = req.get("url", "")
            r_status = res.get("status") if isinstance(res, Mapping) else status
            r_body = _clip(str(res.get("body") or ""), 80) if isinstance(res, Mapping) else ""
            lines.append(f"  #{idx} http.request {method} {url} -> status={r_status} body={r_body!r}")
        elif op == "fs.writeText" and len(args) >= 2:
            lines.append(f"  #{idx} fs.writeText path={args[0]!r} bytes={len(str(args[1]).encode('utf-8'))} preview={_clip(str(args[1]), 90)!r}")
        elif op == "fs.readText" and args:
            lines.append(f"  #{idx} fs.readText path={args[0]!r} -> {_clip(str(res), 90)!r}")
        elif op == "fs.unlink" and args:
            lines.append(f"  #{idx} fs.unlink path={args[0]!r} -> {status}")
        elif op == "env.get" and args:
            lines.append(f"  #{idx} env.get key={args[0]!r} -> {res!r}")
        else:
            lines.append(f"  #{idx} {op} args={_clip(json_compact(args), 90)} -> {_clip(json_compact(res), 80)}")

    # 3. Compact STATE_NOTE world diff + exit outcome
    init_fs = (initial_world.get("fs") or {}) if isinstance(initial_world, Mapping) else {}
    final_fs = (final_world.get("fs") or {}) if isinstance(final_world, Mapping) else {}
    created = sorted(set(final_fs) - set(init_fs))
    deleted = sorted(set(init_fs) - set(final_fs))
    modified = sorted(k for k in (set(init_fs) & set(final_fs)) if init_fs[k] != final_fs[k])
    lines.append(f"[STATE_NOTE] fs_created={created} fs_modified={modified} fs_deleted={deleted}")
    if isinstance(expected_cli, Mapping):
        ec = expected_cli.get("exitCode", 0)
        out = _clip(str(expected_cli.get("stdout") or "").strip(), 220)
        err = _clip(str(expected_cli.get("stderr") or "").strip(), 140)
        lines.append(f"[OUTCOME] exit_code={ec} stdout={out!r}" + (f" stderr={err!r}" if err else ""))
    return "\n".join(lines)


def export_wave48_c_or_bash_row(
    task: Mapping[str, Any],
    *,
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    pair_id: str,
    pair_role: str,
    split: str,
    tier: int,
    features: Sequence[str] = (),
) -> dict[str, Any]:
    """Run real 2x native execution + instrumentation, extract authentic mechanistic_trace,
    and export canonical actions-only Bridge row for C or Bash."""
    lang = str(task["language"])
    if lang not in ("c", "bash"):
        raise ValueError(f"Expected c or bash, got {lang!r}")

    task_in = copy.deepcopy(dict(task))
    task_in["realIo"] = True
    task_in["worldMode"] = "stateful"
    task_in.setdefault("batchCommutativeReads", True)
    if task_in.get("files") and "codeLoadPlan" not in task_in:
        task_in["codeLoadPlan"] = smart_code_load_plan(task_in["files"], str(task_in["entryFile"]))

    # 1. Run native instrumented capture (`compact`) to obtain genuine native traceTurns
    prepared_inst = prepare_multilang_task(task_in, trace_format="compact", verify_native=True)
    trace_turns = prepared_inst.get("traceTurns") if isinstance(prepared_inst.get("traceTurns"), list) else []

    # 2. Export canonical actions-only Bridge row (clean SFT hygiene; OPSD reads row['mechanistic_trace'])
    exported = export_multilang_example(task_in, trace_format="actions-only")

    canonical_task = exported["task"]
    files_map = canonical_task.get("files") or {canonical_task.get("entryFile", "main"): canonical_task["source"]}
    codebase_chars = sum(len(v) for v in files_map.values())
    codebase_bytes = sum(len(v.encode("utf-8")) for v in files_map.values())
    calls = (canonical_task.get("fixture") or {}).get("calls") or []

    http_count = sum(1 for c in calls if c.get("operation") == "http.request")
    fs_read_count = sum(1 for c in calls if c.get("operation") == "fs.readText")
    fs_write_count = sum(1 for c in calls if c.get("operation") == "fs.writeText")
    fs_delete_count = sum(1 for c in calls if c.get("operation") == "fs.unlink")
    env_count = sum(1 for c in calls if c.get("operation") == "env.get")
    has_real_side_effects = bool(
        http_count > 0 or fs_write_count > 0 or fs_delete_count > 0 or env_count > 0 or fs_read_count > 0
    )
    if not has_real_side_effects:
        raise RuntimeError(f"Task {task_in['id']} captured ZERO real OS side effects!")

    repo = str(oss_meta["oss_repo"])
    mech_trace = build_authentic_multilang_mechanistic_trace(
        lang=lang,
        oss_repo=repo,
        entry_file=str(canonical_task.get("entryFile") or ""),
        argv=canonical_task.get("argv") or [],
        trace_turns=trace_turns,
        recorded_calls=calls,
        initial_world=canonical_task.get("initialWorld") or {},
        final_world=canonical_task.get("expectedFinalWorld") or {},
        expected_cli=canonical_task.get("expectedCli"),
    )

    split_component = f"w48::{lang}::{repo.lower()}"
    track = f"wave48-{lang}-messy-io" if lang == "c" else "wave48-bash-harness-io"
    feat_list = sorted(set([
        lang,
        "real-oss",
        "real-io",
        "bridge-rl",
        "stateful-world",
        "opsd-mechanistic-trace",
        *(["multifile"] if len(files_map) > 1 else []),
        *(["http-proxy"] if http_count > 0 else []),
        *(["sandbox-fs"] if (fs_write_count > 0 or fs_delete_count > 0 or fs_read_count > 0) else []),
        *(["env-io"] if env_count > 0 else []),
        *features,
    ]))

    meta = dict(exported.get("metadata") or {})
    meta.update({
        **dict(oss_meta),
        "oss_files": list(oss_files),
        "realOss": True,
        "realIo": True,
        "straceChronologicalCapture": True,
        "hasRealSideEffects": has_real_side_effects,
        "httpCallCount": http_count,
        "fsReadCount": fs_read_count,
        "fsWriteCount": fs_write_count,
        "fsDeleteCount": fs_delete_count,
        "envReadCount": env_count,
        "codebaseChars": codebase_chars,
        "codebaseBytes": codebase_bytes,
        "fileCount": len(files_map),
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "split": split,
        "wave": WAVE_NAME,
        "track": track,
        "tier": tier,
        "features": feat_list,
    })

    tmeta = dict(canonical_task.get("metadata") or {})
    for k in (
        "oss_repo", "oss_url", "oss_ref", "oss_commit", "oss_license", "oss_files",
        "realOss", "realIo", "pairId", "pair_id", "pairRole", "wave", "track", "split", "tier",
    ):
        tmeta[k] = copy.deepcopy(meta[k])
    canonical_task["metadata"] = tmeta
    canonical_task["pairId"] = pair_id

    return {
        "schema": exported["schema"],
        "id": exported["id"],
        "family": exported["family"],
        "language": lang,
        "sourceHash": exported["sourceHash"],
        "taskHash": sha256_text(json_compact(canonical_task)),
        "task": canonical_task,
        "messages": exported["messages"],
        "mechanistic_trace": mech_trace,
        "metadata": meta,
        "split": split,
        "split_component": split_component,
        "pairId": pair_id,
        "pair_id": pair_id,
        "pairRole": pair_role,
        "wave": WAVE_NAME,
        "track": track,
        "tier": tier,
        "features": feat_list,
    }


def verify_pair_divergence(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> None:
    """Assert counterfactual pair causally diverges in outcome AND/OR world/side-effect trace."""
    if row_a.get("pairId") != row_b.get("pairId") or not row_a.get("pairId"):
        raise RuntimeError(f"Pair ID mismatch: {row_a.get('id')} vs {row_b.get('id')}")
    if row_a.get("sourceHash") != row_b.get("sourceHash"):
        raise RuntimeError(f"Counterfactual pair sourceHash diverged: {row_a['id']} vs {row_b['id']}")

    def _outcome_sig(r: Mapping[str, Any]) -> str:
        t = r["task"]
        # For WASM rows, outcome is inside the final assistant message completion JSON
        assts = [m for m in (r.get("messages") or []) if m.get("role") == "assistant"]
        last_vis = str(assts[-1].get("content") or "") if assts else ""
        return json_compact({
            "cli": t.get("expectedCli"),
            "outcome": t.get("expectedOutcome"),
            "last": last_vis if t.get("language") == "wasm" else None,
        })

    def _side_effect_sig(r: Mapping[str, Any]) -> str:
        t = r["task"]
        calls = (t.get("fixture") or {}).get("calls") or []
        writes = [
            c for c in calls
            if c.get("operation") in ("fs.writeText", "fs.unlink", "http.request", "kv.set")
        ]
        return json_compact({
            "world": t.get("expectedFinalWorld"),
            "writes_http_kv": writes,
            "all_calls": calls if t.get("language") == "wasm" else None,
        })

    if _outcome_sig(row_a) == _outcome_sig(row_b):
        raise RuntimeError(f"Counterfactual pair outcome did NOT diverge: {row_a['id']} vs {row_b['id']}")
    if _side_effect_sig(row_a) == _side_effect_sig(row_b):
        raise RuntimeError(f"Counterfactual pair side effects did NOT diverge: {row_a['id']} vs {row_b['id']}")


# ---------------------------------------------------------------------------
# Live Bridge Replay Verification (100% Gold Pass + 100% Negative Rejection)
# ---------------------------------------------------------------------------

def _replay_messages_on_bridge(
    bridge: Bridge,
    task: dict[str, Any],
    assistant_msgs: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    started = bridge.request("start", task=task)
    sid = started["sessionId"]
    done = False
    grade: dict[str, Any] = {}
    try:
        for msg in assistant_msgs:
            action = _step_action(msg)
            resp = bridge.request("step", sessionId=sid, action=action, generatedTokens=10)
            if resp.get("done"):
                done = True
                grade = resp.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=10)
                break
        if not done:
            grade = bridge.request("grade", sessionId=sid, totalGeneratedTokens=10)
        return bool(done and grade.get("success")), grade
    finally:
        try:
            bridge.request("close", sessionId=sid)
        except Exception:
            pass


def _extract_json_from_content(content: Any) -> tuple[dict[str, Any], bool]:
    if isinstance(content, list):
        text = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    else:
        text = str(content or "")
    m = re.search(r"```json\s*\n(.*?)\n```", text, re.S)
    raw = m.group(1) if m else text
    return json.loads(raw), bool(m)


def _mutate_wrong_completion(assistant_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mutated = copy.deepcopy(assistant_msgs)
    last = mutated[-1]
    obj, _ = _extract_json_from_content(last.get("content"))
    if obj.get("kind") == "cli":
        obj["stdout"] = str(obj.get("stdout", "")) + "__MUTATED_WRONG__"
    else:
        val = obj.get("value")
        if isinstance(val, str):
            obj["value"] = val + "__MUTATED_WRONG__"
        elif isinstance(val, bool):
            obj["value"] = not val
        elif isinstance(val, (int, float)):
            obj["value"] = val + 999999
        elif isinstance(val, dict):
            obj["value"] = {**val, "__mutated_wrong__": True}
        elif isinstance(val, list):
            obj["value"] = [*val, "__MUTATED_WRONG__"]
        else:
            obj["value"] = "__MUTATED_WRONG__"
    last["content"] = "```json\n" + json_compact(obj) + "\n```"
    return mutated


def _mutate_missing_or_corrupted_side_effect(
    assistant_msgs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop or corrupt a filesystem write/unlink, kv.set, or HTTP side-effect tool call."""
    mutated = copy.deepcopy(assistant_msgs)
    for idx in range(len(mutated) - 1, -1, -1):
        tcs = mutated[idx].get("tool_calls") or []
        if not tcs:
            continue
        for j, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            op = fn.get("name")
            if op in ("fs.writeText", "kv.set"):
                args_obj = json.loads(fn["arguments"])
                args_list = list(args_obj.get("arguments") or [])
                if len(args_list) >= 2:
                    args_list[1] = str(args_list[1]) + "__CORRUPT_WORLD__"
                    fn["arguments"] = json_compact({"arguments": args_list})
                    return mutated
            elif op == "fs.unlink":
                if len(tcs) == 1:
                    del mutated[idx]
                else:
                    del tcs[j]
                return mutated
    for idx in range(len(mutated) - 1, -1, -1):
        tcs = mutated[idx].get("tool_calls") or []
        for j, tc in enumerate(tcs):
            if (tc.get("function") or {}).get("name") == "http.request":
                if len(tcs) == 1:
                    del mutated[idx]
                else:
                    del tcs[j]
                return mutated
    return _mutate_wrong_completion(mutated)


def verify_row_live_bridge(bridge: Bridge, row: Mapping[str, Any]) -> dict[str, Any]:
    """Run Gold replay + 2 Negative replays (wrong outcome + wrong side effect) live on Bridge."""
    task = dict(row["task"])
    asst_msgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
    if not asst_msgs:
        return {"id": row["id"], "passed": False, "error": "no_assistant_messages"}

    gold_ok, gold_grade = _replay_messages_on_bridge(bridge, task, asst_msgs)
    neg_out_msgs = _mutate_wrong_completion(asst_msgs)
    neg_out_ok, neg_out_grade = _replay_messages_on_bridge(bridge, task, neg_out_msgs)
    neg_fx_msgs = _mutate_missing_or_corrupted_side_effect(asst_msgs)
    neg_fx_ok, neg_fx_grade = _replay_messages_on_bridge(bridge, task, neg_fx_msgs)

    ok = bool(gold_ok and (not neg_out_ok) and (not neg_fx_ok))
    return {
        "id": str(row["id"]),
        "language": str(row.get("language") or task.get("language") or ""),
        "passed": ok,
        "gold_passed": gold_ok,
        "gold_reason": gold_grade.get("reason") or gold_grade.get("failureCategory"),
        "neg_outcome_rejected": not neg_out_ok,
        "neg_outcome_category": neg_out_grade.get("failureCategory") or neg_out_grade.get("reason"),
        "neg_sideeffect_rejected": not neg_fx_ok,
        "neg_sideeffect_category": neg_fx_grade.get("failureCategory") or neg_fx_grade.get("reason"),
    }


def verify_rows_live_bridge_parallel(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str = "dataset",
    workers: int = 6,
    timeout: float = 45.0,
) -> dict[str, Any]:
    tls = threading.local()
    bridges: list[Bridge] = []
    lock = threading.Lock()

    def _get_bridge() -> Bridge:
        br = getattr(tls, "bridge", None)
        if br is None:
            br = Bridge(REPO_ROOT, timeout=timeout)
            tls.bridge = br
            with lock:
                bridges.append(br)
        return br

    def _reset_bridge() -> None:
        br = getattr(tls, "bridge", None)
        if br is not None:
            try:
                br.close()
            except Exception:
                pass
            tls.bridge = None

    def _run_one(r: Mapping[str, Any]) -> dict[str, Any]:
        try:
            return verify_row_live_bridge(_get_bridge(), r)
        except BridgeError as exc:
            _reset_bridge()
            return {"id": str(r.get("id")), "language": str(r.get("language")), "passed": False, "error": f"BridgeError:{exc}"}
        except Exception as exc:
            return {"id": str(r.get("id")), "language": str(r.get("language")), "passed": False, "error": f"{type(exc).__name__}:{exc}"}

    results: list[dict[str, Any]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_run_one, r) for r in rows]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                results.append(fut.result())
                if i % 20 == 0 or i == len(rows):
                    ok_n = sum(1 for x in results if x.get("passed"))
                    print(f"[wave48] Bridge live verify ({label}) {i}/{len(rows)} (ok={ok_n})", file=sys.stderr, flush=True)
    finally:
        for br in bridges:
            try:
                br.close()
            except Exception:
                pass

    failures = [x for x in results if not x.get("passed")]
    return {
        "passed": len(failures) == 0 and len(results) == len(rows),
        "total": len(rows),
        "gold_passed": sum(1 for x in results if x.get("gold_passed")),
        "neg_outcome_rejected": sum(1 for x in results if x.get("neg_outcome_rejected")),
        "neg_sideeffect_rejected": sum(1 for x in results if x.get("neg_sideeffect_rejected")),
        "failed": len(failures),
        "failures": failures[:20],
    }


# ---------------------------------------------------------------------------
# SFT Hygiene, OPSD Hint Quality, and TmlV0Renderer 65K Dry-Run Audits
# ---------------------------------------------------------------------------

def audit_sft_hygiene(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify zero synthetic <thinking> stubs in golden Bridge messages."""
    bad: list[str] = []
    for r in rows:
        for m in r.get("messages") or []:
            if m.get("role") != "assistant":
                continue
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "thinking" and str(part.get("thinking") or "").strip():
                        bad.append(str(r.get("id")))
                        break
            elif isinstance(c, str) and "<thinking>" in c:
                bad.append(str(r.get("id")))
                break
    return {
        "passed": len(bad) == 0,
        "zero_synthetic_thinking_stubs": len(bad) == 0,
        "offending_ids": bad[:20],
    }


def audit_opsd_hints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify 100% of rows produce authentic `<mechanistic_trace>` OPSD teacher hints
    with zero boilerplate stubs, zero repetition loops, and rich state checkpoints."""
    from tinker_js.likelihood_opsd_rl import (
        build_privileged_hint_text,
        detect_repetition_loop,
        is_boilerplate_thinking_stub,
    )

    missing_trace: list[str] = []
    boilerplate_ids: list[str] = []
    loop_ids: list[str] = []
    missing_tag: list[str] = []
    hint_lens: list[int] = []
    state_note_count = 0

    for r in rows:
        rid = str(r.get("id") or "")
        tr = str(r.get("mechanistic_trace") or "").strip()
        if len(tr) < 80:
            missing_trace.append(rid)
            continue
        if is_boilerplate_thinking_stub(tr):
            boilerplate_ids.append(rid)
        if detect_repetition_loop(tr)["is_loop"]:
            loop_ids.append(rid)
        if "[STATE_NOTE]" in tr:
            state_note_count += 1
        hint = build_privileged_hint_text(r.get("messages") or [], turn_msg_index=0, row=r)
        if "<mechanistic_trace>" not in hint or "</mechanistic_trace>" not in hint:
            missing_tag.append(rid)
        hint_lens.append(len(hint))

    passed = (
        len(missing_trace) == 0
        and len(boilerplate_ids) == 0
        and len(loop_ids) == 0
        and len(missing_tag) == 0
        and state_note_count == len(rows)
    )
    return {
        "passed": passed,
        "rows_checked": len(rows),
        "mechanistic_trace_ok": len(rows) - len(missing_trace) - len(missing_tag),
        "state_note_present": state_note_count,
        "min_hint_chars": min(hint_lens) if hint_lens else 0,
        "avg_hint_chars": round(sum(hint_lens) / len(hint_lens), 1) if hint_lens else 0.0,
        "max_hint_chars": max(hint_lens) if hint_lens else 0,
        "missing_trace": missing_trace[:10],
        "boilerplate_ids": boilerplate_ids[:10],
        "loop_ids": loop_ids[:10],
        "missing_tag": missing_tag[:10],
    }


def run_tml_v0_dry_run(
    rows: Sequence[Mapping[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run real TmlV0Renderer tokenization dry-run across all rows (zero remote API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)

    prompt_lens: list[int] = []
    total_lens: list[int] = []
    over_prompt: list[dict[str, Any]] = []
    over_ctx: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for r in rows:
        rid = str(r.get("id") or "")
        msgs = list(r.get("messages") or [])
        try:
            first_asst = next((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), len(msgs))
            p_mi = renderer.build_generation_prompt(msgs[:first_asst])
            p_toks = int(p_mi.length)
            full_mi, _weights = renderer.build_supervised_example(msgs)
            t_toks = int(full_mi.length)
            prompt_lens.append(p_toks)
            total_lens.append(t_toks)
            if p_toks > MAX_PROMPT_TOKENS_BUDGET:
                over_prompt.append({"id": rid, "prompt_tokens": p_toks})
            if t_toks > MAX_CTX_TOKENS:
                over_ctx.append({"id": rid, "total_tokens": t_toks})
        except Exception as exc:
            errors.append({"id": rid, "error": f"{type(exc).__name__}:{exc}"})

    passed = len(errors) == 0 and len(over_ctx) == 0 and len(over_prompt) == 0
    return {
        "passed": passed,
        "renderer": rname,
        "model": model,
        "rows_checked": len(rows),
        "max_prompt_tokens": max(prompt_lens) if prompt_lens else 0,
        "avg_prompt_tokens": round(sum(prompt_lens) / len(prompt_lens), 1) if prompt_lens else 0.0,
        "max_total_tokens": max(total_lens) if total_lens else 0,
        "avg_total_tokens": round(sum(total_lens) / len(total_lens), 1) if total_lens else 0.0,
        "over_prompt_budget": over_prompt[:10],
        "over_ctx_budget": over_ctx[:10],
        "errors": errors[:10],
    }


def summarize_split(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_lang = Counter(str(r.get("language") or "") for r in rows)
    by_repo = Counter(str((r.get("metadata") or {}).get("oss_repo") or "") for r in rows)
    by_license = Counter(str((r.get("metadata") or {}).get("oss_license") or "") for r in rows)
    wasm_fmts = Counter(
        str((r.get("metadata") or {}).get("wasmFormat") or "")
        for r in rows
        if r.get("language") == "wasm"
    )
    repos_by_lang: dict[str, set[str]] = {}
    for r in rows:
        lang = str(r.get("language") or "")
        repo = str((r.get("metadata") or {}).get("oss_repo") or "")
        if lang and repo:
            repos_by_lang.setdefault(lang, set()).add(repo)
    pair_counts = Counter(str(r.get("pairId") or "") for r in rows if r.get("pairId"))
    return {
        "rows": len(rows),
        "by_language": dict(sorted(by_lang.items())),
        "by_repo": dict(sorted(by_repo.items())),
        "by_license": dict(sorted(by_license.items())),
        "wasm_formats": dict(sorted(wasm_fmts.items())),
        "repos_by_language": {k: sorted(v) for k, v in sorted(repos_by_lang.items())},
        "unique_families": len({str(r.get("family")) for r in rows}),
        "unique_pairs": sum(1 for c in pair_counts.values() if c >= 2),
        "paired_rows": sum(c for c in pair_counts.values() if c >= 2),
        "http_rows": sum(1 for r in rows if int((r.get("metadata") or {}).get("httpCallCount") or 0) > 0),
        "fs_write_rows": sum(1 for r in rows if int((r.get("metadata") or {}).get("fsWriteCount") or 0) > 0),
        "fs_delete_rows": sum(1 for r in rows if int((r.get("metadata") or {}).get("fsDeleteCount") or 0) > 0),
        "env_rows": sum(1 for r in rows if int((r.get("metadata") or {}).get("envReadCount") or 0) > 0),
        "kv_rows": sum(1 for r in rows if int((r.get("metadata") or {}).get("kvCallCount") or 0) > 0),
    }
