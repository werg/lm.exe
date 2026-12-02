#!/usr/bin/env python3
"""Shared real-OSS repo management, strict zero-overlap scanning, real native OS
side-effect capture (Go, Ruby, PHP, Java, Rust, Python), live Bridge gold/negative
replay verification, and TmlV0Renderer 65K audit utilities for Wave 33.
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
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Ensure Go / Ruby / PHP local toolchains are visible in PATH for all subprocesses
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

from tinker_js.runner import Bridge, BridgeError, _step_action, atomic_json, write_jsonl  # noqa: E402
from tinker_multilang.execution import (  # noqa: E402
    _RealIoRunContext,
    _demand,
    _run_binary_clean_env,
    _safe_sandbox_rel_path,
    _strip_temp_dir_paths,
    export_multilang_example,
)
from tinker_py.codec import decode_readable, describe_graph, encode_readable  # noqa: E402
from tinker_py.execution import (  # noqa: E402
    TINKER_PY_EXECUTION_SCHEMA,
    audit_python_conversation,
    prepare_python_task,
    readable_messages_from_python,
)

WAVE_NAME = "wave33-bridge-polyglot-sideeffects"
CLONE_ROOT = Path("/tmp/wave33_oss_repos")
OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

LANGUAGES = ("go", "ruby", "php", "java", "rust", "py")
MAX_CTX_TOKENS = 65536
MAX_PROMPT_TOKENS_BUDGET = 12000
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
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


# ---------------------------------------------------------------------------
# Strict License Detection & Shallow Repo Cloning
# ---------------------------------------------------------------------------

def detect_permissive_license(repo_dir: Path) -> str:
    """Detect license from LICENSE/COPYING or README, strictly rejecting copyleft."""
    candidates = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and any(k in p.name.lower() for k in ("license", "licence", "copying"))
    ]
    readmes = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and "readme" in p.name.lower()
    ]
    for cand in [*candidates, *readmes]:
        text = cand.read_text(encoding="utf-8", errors="ignore")[:8000].lower()
        if "apache license" in text and "2.0" in text:
            return "Apache-2.0"
        if "unlicense" in text or "this is free and unencumbered software released into the public domain" in text:
            return "Unlicense"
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
        if "gnu lesser general public license" in text or "lgpl" in text:
            return "LGPL"
        if "gnu general public license" in text or "gnu affero general public license" in text:
            return "GPL"
    return "UNKNOWN"


_REPO_META_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_REPO_LOCK = threading.Lock()


def ensure_oss_repo(lang: str, repo: str, *, timeout_s: int = 60) -> tuple[Path, dict[str, Any]]:
    """Shallow-clone permissive OSS repo into `/tmp/wave33_oss_repos/<lang>/<slug>`."""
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


def read_repo_files(
    lang: str,
    repo: str,
    mapping: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, Any], list[str]]:
    """Read verbatim UTF-8 source files from cloned OSS repo into `{dest_rel: text}`."""
    rdir, meta = ensure_oss_repo(lang, repo)
    out: dict[str, str] = {}
    oss_files: list[str] = []
    for dest_rel, src_rel in mapping.items():
        fp = rdir / src_rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing {src_rel} in {repo} ({rdir})")
        out[dest_rel] = fp.read_text(encoding="utf-8", errors="replace")
        oss_files.append(src_rel)
    return out, meta, sorted(set(oss_files))


def collect_repo_tree(
    lang: str,
    repo: str,
    src_root: str,
    *,
    dest_prefix: str = "",
    suffix: str,
    exclude_substrs: tuple[str, ...] = ("Test", "test", "Spec", "spec", "module-info", "package-info"),
    include_paths: Sequence[str] | None = None,
) -> tuple[dict[str, str], dict[str, Any], list[str]]:
    """Collect a directory tree of verbatim OSS source files from a cloned repo."""
    rdir, meta = ensure_oss_repo(lang, repo)
    root = rdir / src_root if src_root else rdir
    if not root.is_dir():
        raise FileNotFoundError(f"Missing directory {src_root!r} in {repo}")
    out: dict[str, str] = {}
    oss_files: list[str] = []
    if include_paths is not None:
        for rel in include_paths:
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing {rel} under {root}")
            dest_rel = f"{dest_prefix}{rel}" if dest_prefix else rel
            out[dest_rel] = fp.read_text(encoding="utf-8", errors="replace")
            oss_files.append(fp.relative_to(rdir).as_posix())
        return out, meta, sorted(set(oss_files))
    for fp in sorted(root.rglob(f"*{suffix}")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(root).as_posix()
        if any(ex in rel for ex in exclude_substrs):
            continue
        dest_rel = f"{dest_prefix}{rel}" if dest_prefix else rel
        out[dest_rel] = fp.read_text(encoding="utf-8", errors="replace")
        oss_files.append(fp.relative_to(rdir).as_posix())
    if not out:
        raise RuntimeError(f"No {suffix} files collected from {repo}/{src_root}")
    return out, meta, sorted(set(oss_files))


# ---------------------------------------------------------------------------
# Strict Zero-Overlap Scanner Across ALL runs/**/*.jsonl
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


def _extract_row_identities(row: Mapping[str, Any]) -> dict[str, str]:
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
    return {
        "repo": repo,
        "commit": sha,
        "id": str(row.get("id") or ""),
        "family": str(row.get("family") or ""),
        "sourceHash": str(row.get("sourceHash") or ""),
        "taskHash": str(row.get("taskHash") or ""),
    }


def scan_all_external_runs(runs_root: Path | None = None) -> dict[str, Any]:
    """Scan EVERY JSONL under `runs/` (excluding Wave 33 itself) for zero-overlap checks."""
    root = runs_root or (REPO_ROOT / "runs")
    repos: set[str] = set()
    eval_repos: set[str] = set()
    commits: set[str] = set()
    ids: set[str] = set()
    families: set[str] = set()
    source_hashes: set[str] = set()
    task_hashes: set[str] = set()
    files_scanned = 0

    _DERIVED_PREFIXES = (
        "clean-slate-",
        "inkling-",
        "eval-",
        "stage",
    )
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
                    if ident["family"]:
                        families.add(ident["family"])
                    if ident["sourceHash"]:
                        source_hashes.add(ident["sourceHash"])
                    if ident["taskHash"]:
                        task_hashes.add(ident["taskHash"])
        except Exception:
            continue
        repos |= file_repos
        if is_eval:
            eval_repos |= file_repos

    return {
        "files_scanned": files_scanned,
        "repos": repos,
        "eval_repos": eval_repos,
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
    """Enforce ZERO overlap internally (train vs eval) AND externally vs all runs/."""
    ext = scan_all_external_runs(runs_root=runs_root)

    def _collect(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {
            "repo": set(),
            "commit": set(),
            "id": set(),
            "family": set(),
            "sourceHash": set(),
            "taskHash": set(),
        }
        for r in rows:
            ident = _extract_row_identities(r)
            for k, v in ident.items():
                if v:
                    out[k].add(v)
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
        and all(len(v) == 0 for v in external_overlaps.values())
    )
    return {
        "passed": zero_leaks,
        "zero_leaks": zero_leaks,
        "external_jsonl_files_scanned": ext["files_scanned"],
        "external_unique_repos": len(ext["repos"]),
        "train_unique_repos": sorted(tr["repo"]),
        "eval_unique_repos": sorted(ev["repo"]),
        "total_unique_repos": len(both["repo"]),
        "internal_train_vs_eval_overlaps": internal_overlaps,
        "external_vs_all_runs_overlaps": external_overlaps,
    }


# ---------------------------------------------------------------------------
# Code Load Plan & Real-IO Multilang / Python Task Exporters
# ---------------------------------------------------------------------------

def smart_code_load_plan(
    files: Mapping[str, str],
    entry_file: str,
    *,
    max_full_bytes: int = 5500,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    """Build compact bounded `codeLoadPlan` (whole file for small files, outline for larger ones)."""
    others = [rel for rel in sorted(files.keys()) if rel != entry_file]
    # Prefer smaller non-vendor helper files + top-level library entry points
    others.sort(key=lambda r: (r.count("/"), len(files[r])))
    reqs: list[dict[str, Any]] = []
    for rel in others[:max_items]:
        size = len(files[rel].encode("utf-8"))
        if size <= max_full_bytes:
            reqs.append({"path": rel})
        else:
            reqs.append({"path": rel, "mode": "outline"})
    return reqs


_PY_FN_HARNESS = r"""
import importlib.util
import json
import os
import sys
from pathlib import Path

entry_file = os.environ["TINKER_PY_ENTRY_FILE"]
entry_fn = os.environ.get("TINKER_PY_ENTRY_FN", "run")
args_file = os.environ["TINKER_PY_ARGS_FILE"]
result_file = os.environ["TINKER_PY_RESULT_FILE"]

with open(args_file, "r", encoding="utf-8") as fh:
    args = json.load(fh)
if not isinstance(args, list):
    raise TypeError("Decoded args must be list")

spec = importlib.util.spec_from_file_location("__tinker_entry_mod", entry_file)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

fn = getattr(mod, entry_fn)
try:
    val = fn(*args)
    out = {"kind": "return", "arguments": args, "value": val}
except Exception as exc:
    out = {
        "kind": "throw",
        "arguments": args,
        "value": {"name": type(exc).__name__, "message": str(exc)},
    }

with open(result_file, "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
""".strip() + "\n"


def _execute_python_real_io_native(
    task: Mapping[str, Any],
    *,
    runs: int = 2,
) -> dict[str, Any]:
    """Execute a real-OSS Python task 2x natively under `_RealIoRunContext` (`strace -f` + `_RecordingHttpProxy`)."""
    timeout_s = max(10.0, float(task.get("timeoutMs", 15000)) / 1000.0)
    exec_kind = str(task.get("executionKind") or "cli")
    files = dict(task.get("files") or {})
    entry_file = str(task.get("entryFile") or "main.py")
    if not files:
        files = {entry_file: str(task["source"])}
    argv = list(task.get("argv") or [])
    stdin_text = str(task.get("stdin") or "")
    init_world = copy.deepcopy(task.get("initialWorld") or {})
    http_fixtures = copy.deepcopy(task.get("httpFixtures")) if task.get("httpFixtures") else None

    pseudo_prepared: dict[str, Any] = {
        "language": "py",
        "worldMode": "stateful",
        "executionKind": exec_kind,
        "files": files,
        "entryFile": entry_file,
        "source": files[entry_file],
        "argv": argv,
        "stdin": stdin_text,
        "initialWorld": init_world,
        "httpFixtures": http_fixtures,
        "httpCanonicalOrigin": str(task.get("httpCanonicalOrigin", "http://api.local")).rstrip("/"),
        "httpBaseUrlEnv": ["API_BASE_URL"],
        "declaredTools": list(task.get("declaredTools") or []),
    }

    with tempfile.TemporaryDirectory(prefix="wave33-py-") as td:
        root_dir = Path(td)
        meta_dir = root_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        harness_path = meta_dir / "__tinker_py_fn_harness.py"
        if exec_kind == "function":
            harness_path.write_text(_PY_FN_HARNESS, encoding="utf-8")

        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            extra_env: dict[str, str] = {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
            }
            with _RealIoRunContext(
                pseudo_prepared,
                root_dir=root_dir,
                run_idx=run_idx,
                extra_env=extra_env,
                trace_file=None,
                instrument=False,
            ) as io_ctx:
                sandbox_dir = io_ctx.sandbox_dir
                script_rel_paths: set[str] = set()
                for rel, content in files.items():
                    norm_rel = _safe_sandbox_rel_path(rel)
                    script_rel_paths.add(norm_rel)
                    sp = sandbox_dir / norm_rel
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    sp.write_text(content, encoding="utf-8")
                io_ctx.add_ignore_paths(script_rel_paths)

                py_paths = [str(sandbox_dir)]
                for sub in ("src", "lib", "vendor"):
                    if (sandbox_dir / sub).is_dir():
                        py_paths.append(str(sandbox_dir / sub))
                run_env = dict(io_ctx.run_env)
                run_env["PYTHONPATH"] = os.pathsep.join(py_paths)

                entry_rel = _safe_sandbox_rel_path(entry_file)
                entry_abs = sandbox_dir / entry_rel
                res_file: Path | None = None
                if exec_kind == "function":
                    args_file = meta_dir / f"args_{run_idx}.json"
                    res_file = meta_dir / f"res_{run_idx}.json"
                    if res_file.exists():
                        res_file.unlink()
                    args_file.write_text(json_compact(encode_readable(list(task.get("args") or []))), encoding="utf-8")
                    run_env["TINKER_PY_ENTRY_FILE"] = str(entry_abs)
                    run_env["TINKER_PY_ENTRY_FN"] = str(task.get("entry") or "run")
                    run_env["TINKER_PY_ARGS_FILE"] = str(args_file)
                    run_env["TINKER_PY_RESULT_FILE"] = str(res_file)
                    cmd = [sys.executable, "-B", str(harness_path)]
                else:
                    # Strip leading `python3`/`python` + entry_rel if argv follows Bridge CLI convention
                    cli_args = list(argv)
                    if cli_args and cli_args[0] in ("python", "python3"):
                        cli_args = cli_args[1:]
                    if cli_args and cli_args[0] == entry_rel:
                        cli_args = cli_args[1:]
                    cmd = [sys.executable, "-B", entry_rel, *cli_args]

                run_cmd = io_ctx.wrap_cmd(cmd)
                proc = _run_binary_clean_env(
                    run_cmd,
                    cwd=sandbox_dir,
                    stdin_text=stdin_text,
                    timeout_s=timeout_s,
                    env=run_env,
                )
                strip_dirs = (sandbox_dir, meta_dir, root_dir)
                if exec_kind == "cli":
                    outcome: dict[str, Any] = {
                        "kind": "cli",
                        "exitCode": int(proc.returncode),
                        "stdout": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stdout), strip_dirs),
                        "stderr": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stderr), strip_dirs),
                    }
                else:
                    assert res_file is not None
                    if proc.returncode != 0 or not res_file.exists():
                        err_msg = _strip_temp_dir_paths(proc.stderr.strip() or proc.stdout.strip(), strip_dirs)
                        raise RuntimeError(f"Python execution failed (rc={proc.returncode}): {err_msg[:2000]}")
                    payload = json.loads(res_file.read_text(encoding="utf-8"))
                    out_kind = payload.get("kind")
                    _demand(out_kind in ("return", "throw"), f"Invalid Python harness outcome kind: {out_kind!r}")
                    out_args = io_ctx.normalize_value(decode_readable(payload.get("arguments", [])))
                    out_val = io_ctx.normalize_value(decode_readable(payload.get("value")))
                    outcome = {
                        "kind": out_kind,
                        "arguments": encode_readable(out_args),
                        "value": encode_readable(out_val, allow_exceptions=True),
                    }
                cur = io_ctx.finalize(outcome=outcome, raw_trace="")

            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], "Non-deterministic Python outcome across 2x runs")
                _demand(cur["effects"] == first_res["effects"], "Non-deterministic Python effects across 2x runs")
                _demand(cur["finalWorld"] == first_res["finalWorld"], "Non-deterministic Python world across 2x runs")
        assert first_res is not None
        return first_res


def _export_python_real_io_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Run native 2x Python strace+HTTP capture and export a canonical Bridge row (`actions-only`)."""
    native = _execute_python_real_io_native(task, runs=2)
    exec_kind = str(task.get("executionKind") or "cli")
    recorded_calls = [
        {
            "operation": c["operation"],
            "arguments": encode_readable(c["arguments"]),
            "status": c["status"],
            "result": encode_readable(c["result"], allow_exceptions=True),
        }
        for c in native["recordedCalls"]
    ]
    ops_used = {c["operation"] for c in recorded_calls}
    declared = set(task.get("declaredTools") or [])
    if task.get("files"):
        declared.add("code.load")
    init_world = task.get("initialWorld") or {}
    if "fs" in init_world or any(op.startswith("fs.") for op in ops_used):
        declared.update(("fs.exists", "fs.readText", "fs.writeText", "fs.unlink", "fs.readdir"))
    if "env" in init_world or "env.get" in ops_used:
        declared.add("env.get")
    if task.get("httpFixtures") or "http.request" in ops_used:
        declared.add("http.request")

    py_task: dict[str, Any] = {
        "id": task["id"],
        "family": task["family"],
        "language": "py",
        "executionKind": exec_kind,
        "worldMode": "stateful",
        "initialWorld": copy.deepcopy(init_world),
        "expectedFinalWorld": {"fs": copy.deepcopy((native["finalWorld"] or {}).get("fs") or {})},
        "declaredTools": sorted(declared),
        "fixture": {"calls": recorded_calls},
        "timeoutMs": int(task.get("timeoutMs", 15000)),
    }
    if task.get("files"):
        py_task["files"] = copy.deepcopy(task["files"])
        py_task["entryFile"] = task["entryFile"]
    else:
        py_task["source"] = task["source"]
    if exec_kind == "cli":
        py_task["argv"] = list(task.get("argv") or ["python3", str(task.get("entryFile") or "main.py")])
        py_task["stdin"] = str(task.get("stdin") or "")
        py_task["expectedCli"] = {
            "exitCode": int(native["outcome"]["exitCode"]),
            "stdout": str(native["outcome"]["stdout"]),
            "stderr": str(native["outcome"]["stderr"]),
        }
    else:
        py_task["entry"] = str(task.get("entry") or "run")
        py_task["args"] = encode_readable(list(task.get("args") or []))
        py_task["expectedOutcome"] = {
            "kind": native["outcome"]["kind"],
            "arguments": native["outcome"]["arguments"],
            "value": native["outcome"]["value"],
        }

    prepared = prepare_python_task(py_task, trace_format="actions-only")
    messages = readable_messages_from_python(
        prepared,
        trace_format="actions-only",
        reasoning_channel="thinking",
    )
    trace_audit = audit_python_conversation(
        prepared,
        messages,
        trace_format="actions-only",
        reasoning_channel="thinking",
    )
    return {
        "schema": TINKER_PY_EXECUTION_SCHEMA,
        "id": prepared["id"],
        "family": prepared["family"],
        "language": "py",
        "sourceHash": prepared["sourceHash"],
        "task": prepared["task"],
        "messages": messages,
        "metadata": {
            "language": "py",
            "sourceVerified": True,
            "native2xVerified": True,
            "straceChronologicalCapture": True,
            "teacher": "native-python-strace-reference",
            "traceFormat": "actions-only",
            "reasoningChannel": "thinking",
            "traceAudit": trace_audit,
            "externalObservationsTrainable": False,
            "runtimeIdentifiersInTargets": False,
            "externalCalls": len(recorded_calls),
            "worldMode": "stateful",
            "executionKind": exec_kind,
        },
    }


def build_and_export_bridge_task(
    task: Mapping[str, Any],
    *,
    oss_meta: Mapping[str, Any],
    oss_files: Sequence[str],
    split: str,
    pair_id: str,
    pair_role: str,
    features: Sequence[str],
    tier: int = 5,
) -> dict[str, Any]:
    """Compile/run 2x natively with real OS side-effect capture and export canonical Bridge row."""
    task_in = copy.deepcopy(dict(task))
    lang = str(task_in["language"])
    task_in.setdefault("worldMode", "stateful")
    if lang != "py":
        task_in["realIo"] = True
        task_in.setdefault("batchCommutativeReads", True)
        if "files" in task_in and "entryFile" in task_in and "codeLoadPlan" not in task_in:
            task_in["codeLoadPlan"] = smart_code_load_plan(task_in["files"], task_in["entryFile"])
        exported = export_multilang_example(task_in, trace_format="actions-only", reasoning_channel="thinking")
    else:
        exported = _export_python_real_io_task(task_in)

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
    split_component = f"w33::{lang}::{repo.lower()}"
    track = f"wave33-bridge-{lang}"
    feat_list = sorted(set([
        lang,
        "real-oss",
        "real-io",
        "bridge-rl",
        "stateful-world",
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

    # Mirror provenance onto task.metadata so Bridge/overlap scanners always see it
    tmeta = dict(canonical_task.get("metadata") or {})
    for k in (
        "oss_repo", "oss_url", "oss_ref", "oss_commit", "oss_license", "oss_files",
        "realOss", "realIo", "pairId", "pair_id", "pairRole", "wave", "track", "split", "tier",
    ):
        tmeta[k] = copy.deepcopy(meta[k])
    canonical_task["metadata"] = tmeta
    canonical_task["pairId"] = pair_id

    row: dict[str, Any] = {
        "schema": exported["schema"],
        "id": exported["id"],
        "family": exported["family"],
        "language": lang,
        "sourceHash": exported["sourceHash"],
        "taskHash": sha256_text(json_compact(canonical_task)),
        "task": canonical_task,
        "messages": exported["messages"],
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
    return row


def verify_pair_divergence(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> None:
    """Assert counterfactual pair causally diverges in outcome AND/OR world/HTTP side effects."""
    if row_a.get("pairId") != row_b.get("pairId") or not row_a.get("pairId"):
        raise RuntimeError(f"Pair ID mismatch: {row_a.get('id')} vs {row_b.get('id')}")
    if row_a.get("sourceHash") != row_b.get("sourceHash"):
        raise RuntimeError(f"Counterfactual pair sourceHash diverged: {row_a['id']} vs {row_b['id']}")

    def _outcome_sig(r: Mapping[str, Any]) -> str:
        t = r["task"]
        return json_compact({"cli": t.get("expectedCli"), "outcome": t.get("expectedOutcome")})

    def _side_effect_sig(r: Mapping[str, Any]) -> str:
        t = r["task"]
        calls = (t.get("fixture") or {}).get("calls") or []
        writes = [c for c in calls if c.get("operation") in ("fs.writeText", "fs.unlink", "http.request")]
        return json_compact({"world": t.get("expectedFinalWorld"), "writes_http": writes})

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


def _mutate_wrong_completion(assistant_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mutate the final completion JSON (wrong stdout/exitCode or wrong return value)."""
    mutated = copy.deepcopy(assistant_msgs)
    last = mutated[-1]
    text = str(last.get("content") or "")
    m = re.search(r"```json\s*\n(.*?)\n```", text, re.S)
    raw = m.group(1) if m else text
    obj = json.loads(raw)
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
    """Drop or corrupt a filesystem write/unlink or HTTP side-effect tool call."""
    mutated = copy.deepcopy(assistant_msgs)
    # 1. Prefer dropping or corrupting an fs.writeText / fs.unlink call so final world mismatches
    for idx in range(len(mutated) - 1, -1, -1):
        tcs = mutated[idx].get("tool_calls") or []
        if not tcs:
            continue
        for j, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            op = fn.get("name")
            if op == "fs.writeText":
                args_obj = json.loads(fn["arguments"])
                args_list = list(args_obj.get("arguments") or [])
                if len(args_list) >= 2:
                    args_list[1] = str(args_list[1]) + "__CORRUPT_WORLD__"
                    fn["arguments"] = json_compact({"arguments": args_list})
                    return mutated
            elif op == "fs.unlink":
                # Drop this unlink call (or whole turn if single call)
                if len(tcs) == 1:
                    del mutated[idx]
                else:
                    del tcs[j]
                return mutated
    # 2. Fallback: drop an http.request call
    for idx in range(len(mutated) - 1, -1, -1):
        tcs = mutated[idx].get("tool_calls") or []
        for j, tc in enumerate(tcs):
            if (tc.get("function") or {}).get("name") == "http.request":
                if len(tcs) == 1:
                    del mutated[idx]
                else:
                    del tcs[j]
                return mutated
    # 3. Last resort: mutate completion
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
    """Verify every row through live Bridge (Gold pass + both Negatives rejected)."""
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
                if i % 30 == 0 or i == len(rows):
                    ok_n = sum(1 for x in results if x.get("passed"))
                    print(f"[wave33] Bridge live verify ({label}) {i}/{len(rows)} (ok={ok_n})", file=sys.stderr, flush=True)
    finally:
        for br in bridges:
            try:
                br.close()
            except Exception:
                pass

    failures = [x for x in results if not x.get("passed")]
    gold_ok = sum(1 for x in results if x.get("gold_passed"))
    neg_out_ok = sum(1 for x in results if x.get("neg_outcome_rejected"))
    neg_fx_ok = sum(1 for x in results if x.get("neg_sideeffect_rejected"))
    return {
        "passed": len(failures) == 0 and len(results) == len(rows),
        "total": len(rows),
        "gold_passed": gold_ok,
        "neg_outcome_rejected": neg_out_ok,
        "neg_sideeffect_rejected": neg_fx_ok,
        "failed": len(failures),
        "failures": failures[:20],
    }


# ---------------------------------------------------------------------------
# TmlV0Renderer 65K Dry-Run Audit (Zero API Calls)
# ---------------------------------------------------------------------------

def run_tml_v0_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    max_prompt_budget: int = MAX_PROMPT_TOKENS_BUDGET,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run TmlV0Renderer tokenization dry-run via `.venv-tinker/bin/python`."""
    venv_py = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    code = r'''
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd() / "training"))
from tinker_js.adapter import TinkerAdapter

train_p = pathlib.Path(sys.argv[1])
eval_p = pathlib.Path(sys.argv[2])
max_ctx = int(sys.argv[3])
max_prompt_budget = int(sys.argv[4])
model = sys.argv[5]

adapter = TinkerAdapter({"model": model, "max_context_tokens": max_ctx, "effort": 0.5})
out = {"model": model, "renderer": getattr(adapter, "renderer_name", "TmlV0Renderer"), "max_ctx": max_ctx, "max_prompt_budget": max_prompt_budget, "splits": {}}

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    totals = []
    prompts = []
    failed = []
    by_lang = {}
    for r in rows:
        rid = str(r.get("id"))
        lang = str(r.get("language") or (r.get("task") or {}).get("language") or "?")
        msgs = r.get("messages") or []
        try:
            datums = adapter.render_sft(msgs)
            if not datums:
                failed.append({"id": rid, "lang": lang, "reason": "empty_datums"})
                continue
            tot = max(len(d.model_input.to_ints()) + 1 for d in datums)
            prefix = []
            for m in msgs:
                if m.get("role") in ("system", "tool_declare", "user"):
                    prefix.append(m)
                    if m.get("role") == "user":
                        break
                else:
                    break
            pinfo = adapter.validate_prompt(prefix, max_tokens=1024)
            ptok = int(pinfo["prompt_tokens"])
            totals.append(tot)
            prompts.append(ptok)
            by_lang.setdefault(lang, []).append(tot)
            if tot > max_ctx or ptok > max_prompt_budget:
                failed.append({"id": rid, "lang": lang, "reason": "over_budget", "total_tokens": tot, "prompt_tokens": ptok})
        except Exception as exc:
            failed.append({"id": rid, "lang": lang, "reason": f"render_err:{type(exc).__name__}:{str(exc)[:180]}"})
    out["splits"][label] = {
        "rows": len(rows),
        "passed_rows": len(rows) - len(failed),
        "failed": len(failed),
        "min_tokens": min(totals) if totals else 0,
        "median_tokens": sorted(totals)[len(totals)//2] if totals else 0,
        "max_tokens": max(totals) if totals else 0,
        "max_prompt_tokens": max(prompts) if prompts else 0,
        "max_tokens_by_lang": {k: max(v) for k, v in sorted(by_lang.items())},
        "failures": failed[:15],
    }

out["max_prompt_tokens"] = max((s["max_prompt_tokens"] for s in out["splits"].values()), default=0)
out["max_total_tokens"] = max((s["max_tokens"] for s in out["splits"].values()), default=0)
out["passed"] = all(
    s["failed"] == 0
    and s["max_tokens"] <= max_ctx
    and s["max_prompt_tokens"] <= max_prompt_budget
    and s["rows"] > 0
    for s in out["splits"].values()
)
print(json.dumps(out))
'''
    res = subprocess.run(
        [py_exe, "-c", code, str(train_path), str(eval_path), str(max_ctx), str(max_prompt_budget), model],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if res.returncode != 0:
        return {"passed": False, "rc": res.returncode, "stderr": res.stderr[-800:], "stdout": res.stdout[-400:]}
    lines = [l for l in res.stdout.splitlines() if l.strip()]
    return json.loads(lines[-1])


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


def summarize_split(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_lang = Counter(str(r.get("language") or "") for r in rows)
    by_repo = Counter(str((r.get("metadata") or {}).get("oss_repo") or "") for r in rows)
    by_exec_kind = Counter(str((r.get("task") or {}).get("executionKind") or "function") for r in rows)
    by_license = Counter(str((r.get("metadata") or {}).get("oss_license") or "") for r in rows)
    repos_by_lang: dict[str, set[str]] = {}
    for r in rows:
        lang = str(r.get("language") or "")
        repo = str((r.get("metadata") or {}).get("oss_repo") or "")
        if lang and repo:
            repos_by_lang.setdefault(lang, set()).add(repo)
    http_rows = sum(1 for r in rows if int((r.get("metadata") or {}).get("httpCallCount") or 0) > 0)
    fs_write_rows = sum(1 for r in rows if int((r.get("metadata") or {}).get("fsWriteCount") or 0) > 0)
    fs_del_rows = sum(1 for r in rows if int((r.get("metadata") or {}).get("fsDeleteCount") or 0) > 0)
    env_rows = sum(1 for r in rows if int((r.get("metadata") or {}).get("envReadCount") or 0) > 0)
    multifile_rows = sum(1 for r in rows if int((r.get("metadata") or {}).get("fileCount") or 0) > 1)
    pair_counts = Counter(str(r.get("pairId") or "") for r in rows if r.get("pairId"))
    paired_rows = sum(c for c in pair_counts.values() if c >= 2)
    return {
        "rows": len(rows),
        "unique_families": len({str(r.get("family")) for r in rows}),
        "unique_pairs": sum(1 for c in pair_counts.values() if c >= 2),
        "paired_rows": paired_rows,
        "unique_repos": len({k for k in by_repo if k}),
        "repos_by_language": {k: sorted(v) for k, v in sorted(repos_by_lang.items())},
        "repo_count_by_language": {k: len(v) for k, v in sorted(repos_by_lang.items())},
        "by_language": dict(sorted(by_lang.items())),
        "by_execution_kind": dict(sorted(by_exec_kind.items())),
        "by_license": dict(sorted(by_license.items())),
        "rows_with_http": http_rows,
        "rows_with_fs_write": fs_write_rows,
        "rows_with_fs_unlink": fs_del_rows,
        "rows_with_env_read": env_rows,
        "multifile_rows": multifile_rows,
    }
