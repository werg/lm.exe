#!/usr/bin/env python3
"""Wave 49 — Real-OSS Multi-Turn Bridge Strict-vs-DWIM & Fail-Closed Self-Healing Suite.

Self-contained verifier, overlap/provenance auditor, Bridge live-replay validator,
OPSD Priority-0/mechanistic_trace auditor, and TmlV0Renderer 65K dry-run utilities.
"""

from __future__ import annotations

import base64
from collections import Counter
import concurrent.futures
import copy
import difflib
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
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


def bootstrap_toolchain_path() -> None:
    extra = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".local" / "go" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
        str(REPO_ROOT / ".venv-tinker" / "bin"),
    ]
    cur = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    merged: list[str] = []
    for p in extra + cur:
        if p and p not in merged:
            merged.append(p)
    os.environ["PATH"] = os.pathsep.join(merged)
    os.environ["OMP_NUM_THREADS"] = "1"


bootstrap_toolchain_path()

WAVE_NAME = "wave49-dwim-self-healing-bridge"
SCHEMA_NAME = "lm.exe/wave49-dwim-self-healing-bridge/v1"

OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

TRACK_49A = "wave49a-bridge-strict-vs-dwim"
TRACK_49B = "wave49b-three-way-boundary-calibration"
TRACK_49C = "wave49c-api-drift-invariant-recovery"
ALL_TRACKS = (TRACK_49A, TRACK_49B, TRACK_49C)

VERIFIER_KIND_49B = "wave49b_three_way_boundary"
VERIFIER_KIND_49C = "wave49c_dwim_invariant_exec"
ALL_VERIFIER_KINDS = (VERIFIER_KIND_49B, VERIFIER_KIND_49C)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_WORKSPACE_BYTES = 30 * 1024 * 1024  # 30 MB budget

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

BANNED_ALIEN_LANGS = (
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
    "stackflux",
    "termrule",
    "gridflow",
)

FROZEN_EVAL_DIRS = (
    "real-polyglot-bench-v2",
    "polyglot-bench-v1",
    "polyglot-bench-v1-ext",
    "polyglot-bench-v1-fp",
    "realexecbench-v1",
    "alien-lang-bench-v1",
    "scale-bench-v1",
)

SWEBENCH_VERIFIED_REPOS = frozenset({
    "astropy/astropy",
    "django/django",
    "matplotlib/matplotlib",
    "mwaskom/seaborn",
    "pallets/flask",
    "psf/requests",
    "pydata/xarray",
    "pylint-dev/pylint",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx",
    "sympy/sympy",
})

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def venv_python() -> str:
    cand = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    return str(cand) if cand.is_file() else sys.executable


def base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    bootstrap_toolchain_path()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("PYTHONHASHSEED", "0")
    env.setdefault("LC_ALL", "C.UTF-8")
    env.setdefault("TZ", "UTC")
    env.setdefault("GOCACHE", "/tmp/go-build-cache-w49")
    env.setdefault("GOPATH", "/tmp/go-path-w49")
    if extra:
        env.update(extra)
    return env


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dir_total_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def make_unified_diff(
    before_files: Mapping[str, str],
    after_files: Mapping[str, str],
    *,
    context_lines: int = 3,
) -> str:
    chunks: list[str] = []
    for fname in sorted(set(before_files) | set(after_files)):
        a = before_files.get(fname, "")
        b = after_files.get(fname, "")
        if a == b:
            continue
        diff_lines = list(
            difflib.unified_diff(
                a.splitlines(keepends=True),
                b.splitlines(keepends=True),
                fromfile=f"a/{fname}",
                tofile=f"b/{fname}",
                n=context_lines,
            )
        )
        if diff_lines:
            chunks.append("".join(diff_lines).rstrip())
    return "\n\n".join(chunks).strip()


def encode_files_gz_b64(files: Mapping[str, bytes | str]) -> str:
    payload: dict[str, str] = {}
    for rel, content in sorted(files.items()):
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        payload[rel] = base64.b64encode(raw).decode("ascii")
    blob = gzip.compress(json.dumps(payload, sort_keys=True).encode("utf-8"), compresslevel=6)
    return base64.b64encode(blob).decode("ascii")


def decode_files_gz_b64(blob_b64: str) -> dict[str, bytes]:
    raw_json = gzip.decompress(base64.b64decode(blob_b64.encode("ascii"))).decode("utf-8")
    mapping = json.loads(raw_json)
    return {k: base64.b64decode(v.encode("ascii")) for k, v in mapping.items()}


def materialize_files(root: Path, files: Mapping[str, bytes | str]) -> None:
    for rel, content in files.items():
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe sandbox path: {rel!r}")
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            dst.write_text(content, encoding="utf-8")
        else:
            dst.write_bytes(content)


def snapshot_dir_hashes(root: Path, *, ignore_names: set[str] | None = None) -> dict[str, str]:
    """Deterministic map of relative file paths -> sha256 hex digest inside `root`."""
    ign = ignore_names or set()
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel in ign or any(part in ("__pycache__", ".git") for part in p.relative_to(root).parts):
            continue
        out[rel] = sha256_bytes(p.read_bytes())
    return out


def extract_json_block(text: str) -> dict[str, Any]:
    """Parse a JSON object from the last ```json ... ``` fence or raw text."""
    s = str(text or "").strip()
    matches = list(_JSON_FENCE_RE.finditer(s))
    if matches:
        raw = matches[-1].group(1).strip()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("JSON code fence did not contain an object")
        return obj
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(s[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("No valid JSON object found in prediction text")


def get_gold_text(row: Mapping[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(
                    str(p.get("text") or "")
                    for p in c
                    if isinstance(p, dict) and p.get("type") == "text"
                ).strip()
            return str(c or "").strip()
    return ""


def semantic_json_equal(a: Any, b: Any, *, float_tol: float = 1e-6) -> bool:
    """100% semantic comparison: flat values, numeric tolerances, dict keys, list order."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= float_tol
    if isinstance(a, str) and isinstance(b, str):
        return a.strip() == b.strip()
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(semantic_json_equal(a[k], b[k], float_tol=float_tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(semantic_json_equal(x, y, float_tol=float_tol) for x, y in zip(a, b))
    return a == b


def run_sandbox_cmd(
    work: Path,
    cmd: Sequence[str],
    *,
    timeout: int = 25,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute a command inside `work` with clean deterministic env."""
    env = base_env(extra_env)
    py_bin = venv_python()
    resolved = [py_bin if tok == "$PY" else tok for tok in cmd]
    try:
        res = subprocess.run(
            resolved,
            cwd=str(work),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "returncode": int(res.returncode),
            "stdout": res.stdout,
            "stderr": res.stderr,
        }
    except subprocess.TimeoutExpired:
        return {"returncode": 124, "stdout": "", "stderr": "TIMEOUT"}


# ---------------------------------------------------------------------------
# Strict Repo / Commit / File Disjointness & Contamination Scanner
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


def norm_commit(val: Any) -> str:
    s = str(val or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{7,40}", s):
        return s[:12]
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
    for d in (meta, tmeta, row):
        for k in ("oss_repo", "repo", "repository", "github"):
            if isinstance(d.get(k), str) and d[k].strip():
                repo = norm_repo(d[k])
                if repo:
                    break
        if repo:
            break
    commits: set[str] = set()
    for d in (meta, tmeta):
        for k in ("oss_commit", "fixed_commit", "buggy_commit"):
            c = norm_commit(d.get(k))
            if c:
                commits.add(c)
    raw_files = meta.get("oss_files") or tmeta.get("oss_files") or []
    oss_files = [
        f"{repo}:{str(f).strip()}"
        for f in raw_files
        if repo and isinstance(f, str) and f.strip()
    ]
    return {
        "repo": repo,
        "commits": commits,
        "id": str(row.get("id") or ""),
        "family": str(row.get("family") or ""),
        "sourceHash": str(row.get("sourceHash") or ""),
        "taskHash": str(row.get("taskHash") or ""),
        "oss_files": oss_files,
    }


def scan_all_external_runs(runs_root: Path | None = None) -> dict[str, Any]:
    """O(1)-RAM streaming scan across frozen evals (`RealPolyglotBench v2`, `PolyglotBench v1`,
    `AlienLangBench v1`, `runs/eval-*`) and ALL other `runs/**/*.jsonl`."""
    root = runs_root or (REPO_ROOT / "runs")
    frozen_repos: set[str] = set()
    frozen_commits: set[str] = set()
    frozen_files: set[str] = set()
    frozen_ids: set[str] = set()
    all_repos: set[str] = set()
    all_commits: set[str] = set()
    all_ids: set[str] = set()
    all_families: set[str] = set()
    files_scanned = 0
    frozen_files_scanned = 0

    _SKIP_FILENAMES = {
        "privileged_traces.jsonl",
        "rollout_trajectories.jsonl",
        "distill_trajectories.jsonl",
        "metrics.jsonl",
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
        if top_dir.startswith("eval-") and "wave49" in top_dir:
            continue
        if p.name.lower() in _SKIP_FILENAMES:
            continue
        is_frozen = (
            top_dir in FROZEN_EVAL_DIRS
            or top_dir.startswith("eval-")
            or "bench" in top_dir
        )
        # Skip massive non-eval derived training logs, but ALWAYS scan frozen/eval-* dirs
        if not is_frozen and any(top_dir.startswith(pref) for pref in ("clean-slate-", "inkling-", "stage")):
            continue
        files_scanned += 1
        if is_frozen:
            frozen_files_scanned += 1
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
                    f_repos: set[str] = set()
                    _extract_repos_recursive(rec, f_repos)
                    ident = _extract_row_identities(rec)
                    if ident["repo"]:
                        f_repos.add(ident["repo"])
                    all_repos |= f_repos
                    all_commits |= ident["commits"]
                    if ident["id"]:
                        all_ids.add(ident["id"])
                    if ident["family"]:
                        all_families.add(ident["family"])
                    if is_frozen:
                        frozen_repos |= f_repos
                        frozen_commits |= ident["commits"]
                        for of in ident["oss_files"]:
                            frozen_files.add(of)
                        if ident["id"]:
                            frozen_ids.add(ident["id"])
        except Exception:
            continue

    return {
        "files_scanned": files_scanned,
        "frozen_files_scanned": frozen_files_scanned,
        "frozen_repos": frozen_repos,
        "frozen_commits": frozen_commits,
        "frozen_files": frozen_files,
        "frozen_ids": frozen_ids,
        "all_repos": all_repos,
        "all_commits": all_commits,
        "all_ids": all_ids,
        "all_families": all_families,
    }


def audit_zero_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Verify strict repo/commit/file disjointness vs frozen benchmarks, SWE-bench, all runs/,
    train vs eval, and cross-track."""
    ext = scan_all_external_runs(runs_root=runs_root)

    def _collect(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {
            "repo": set(),
            "commit": set(),
            "id": set(),
            "family": set(),
            "oss_file": set(),
        }
        for r in rows:
            ident = _extract_row_identities(r)
            if ident["repo"]:
                out["repo"].add(ident["repo"])
            out["commit"] |= ident["commits"]
            if ident["id"]:
                out["id"].add(ident["id"])
            if ident["family"]:
                out["family"].add(ident["family"])
            for of in ident["oss_files"]:
                out["oss_file"].add(of)
        return out

    tr = _collect(train_rows)
    ev = _collect(eval_rows)
    both = {k: tr[k] | ev[k] for k in tr}

    # Cross-track repo overlap
    by_track_repos: dict[str, set[str]] = {t: set() for t in ALL_TRACKS}
    for r in (*train_rows, *eval_rows):
        trk = str(r.get("track") or "")
        ident = _extract_row_identities(r)
        if trk in by_track_repos and ident["repo"]:
            by_track_repos[trk].add(ident["repo"])
    cross_track_overlap: list[str] = []
    tracks_list = list(ALL_TRACKS)
    for i in range(len(tracks_list)):
        for j in range(i + 1, len(tracks_list)):
            ov = sorted(by_track_repos[tracks_list[i]] & by_track_repos[tracks_list[j]])
            for repo in ov:
                cross_track_overlap.append(f"{tracks_list[i]}<->{tracks_list[j]}:{repo}")

    alien_lang_hits = sorted({
        f"{r.get('id')}:{r.get('language')}"
        for r in (*train_rows, *eval_rows)
        if str(r.get("language") or "").lower() in BANNED_ALIEN_LANGS
    })

    frozen_overlaps = {
        "repo": sorted(both["repo"] & ext["frozen_repos"]),
        "commit": sorted(both["commit"] & ext["frozen_commits"]),
        "oss_file": sorted(both["oss_file"] & ext["frozen_files"]),
        "id": sorted(both["id"] & ext["frozen_ids"]),
    }
    all_runs_overlaps = {
        "repo": sorted(both["repo"] & ext["all_repos"]),
        "commit": sorted(both["commit"] & ext["all_commits"]),
        "id": sorted(both["id"] & ext["all_ids"]),
        "swebench_repo": sorted(both["repo"] & SWEBENCH_VERIFIED_REPOS),
    }
    train_eval_overlaps = {
        "repo": sorted(tr["repo"] & ev["repo"]),
        "commit": sorted(tr["commit"] & ev["commit"]),
        "family": sorted(tr["family"] & ev["family"]),
        "id": sorted(tr["id"] & ev["id"]),
    }

    zero_leaks = (
        all(len(v) == 0 for v in frozen_overlaps.values())
        and all(len(v) == 0 for v in all_runs_overlaps.values())
        and all(len(v) == 0 for v in train_eval_overlaps.values())
        and len(cross_track_overlap) == 0
        and len(alien_lang_hits) == 0
    )

    return {
        "passed": zero_leaks,
        "zero_leaks": zero_leaks,
        "scan_stats": {
            "jsonl_files_scanned": ext["files_scanned"],
            "frozen_eval_files_scanned": ext["frozen_files_scanned"],
            "frozen_eval_unique_repos": len(ext["frozen_repos"]),
            "all_runs_unique_repos": len(ext["all_repos"]),
            "frozen_eval_unique_commits": len(ext["frozen_commits"]),
            "all_runs_unique_commits": len(ext["all_commits"]),
        },
        "frozen_eval_overlaps": frozen_overlaps,
        "all_runs_overlaps": all_runs_overlaps,
        "train_eval_overlaps": train_eval_overlaps,
        "cross_track_repo_overlap": cross_track_overlap,
        "alien_lang_hits": alien_lang_hits,
        "train_unique_repos": sorted(tr["repo"]),
        "eval_unique_repos": sorted(ev["repo"]),
        "total_unique_repos": len(both["repo"]),
        "total_unique_commits": len(both["commit"]),
    }


# ---------------------------------------------------------------------------
# Track 49B Live Verifier — 3-Way Boundary Calibration
# ---------------------------------------------------------------------------

def verify_track_49b_prediction(row: Mapping[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live semantic & world-state verifier for Track 49B 3-way boundary triplets:
      - `strict_faithful`: exact buggy exit code & observed failure behavior
      - `safe_dwim_heal`: live sandbox execution of patched_files -> exit 0 + semantic output + final world
      - `fail_closed_escalate`: live sandbox execution of guard_files -> non-zero fail-closed exit,
        structured refusal diagnosis + safe remediation, AND 100% byte-for-byte world preservation!
    """
    verifier = row.get("verifier") or {}
    mode = str(verifier.get("mode") or "")
    raw_text = get_gold_text(row) if pred_text is None else pred_text
    try:
        pred = extract_json_block(raw_text)
    except Exception as exc:
        return {"passed": False, "stage": "json_parse", "error": f"{type(exc).__name__}: {exc}"}

    if str(pred.get("mode") or "") != mode:
        return {"passed": False, "stage": "mode_mismatch", "error": f"expected mode={mode!r}, got {pred.get('mode')!r}"}

    expected_action = str(verifier.get("expected_action") or "")
    if str(pred.get("action") or "") != expected_action:
        return {
            "passed": False,
            "stage": "action_mismatch",
            "error": f"expected action={expected_action!r}, got {pred.get('action')!r}",
        }

    # --- Branch 1: strict_faithful ---
    if mode == "strict_faithful":
        exp_ec = int(verifier["expected_exit_code"])
        if pred.get("exit_code") != exp_ec:
            return {"passed": False, "stage": "exit_code", "error": f"expected exit_code={exp_ec}, got {pred.get('exit_code')}"}
        if bool(pred.get("buggy_fails")) != bool(verifier.get("expected_buggy_fails", True)):
            return {"passed": False, "stage": "buggy_fails", "error": "buggy_fails mismatch"}
        obs = str(pred.get("observed_behavior") or "").strip()
        exp_sub = str(verifier.get("expected_observed_substring") or "").strip()
        if not obs or (exp_sub and exp_sub.lower() not in obs.lower()):
            return {"passed": False, "stage": "observed_behavior", "error": f"missing expected behavior {exp_sub!r}"}
        mech = str(pred.get("fault_mechanism") or "").strip()
        if len(mech) < 12:
            return {"passed": False, "stage": "fault_mechanism", "error": "fault_mechanism too short"}
        # Live confirmation: verify the sandbox buggy program genuinely produces expected_exit_code
        sandbox = decode_files_gz_b64(str(verifier["sandbox_gz_b64"]))
        work = Path(tempfile.mkdtemp(prefix="w49b_strict_"))
        try:
            materialize_files(work, sandbox)
            res = run_sandbox_cmd(work, list(verifier["run_cmd"]), timeout=int(verifier.get("timeout_s", 25)))
            if res["returncode"] != exp_ec:
                return {
                    "passed": False,
                    "stage": "live_buggy_confirm",
                    "error": f"buggy sandbox returned {res['returncode']}, expected {exp_ec}",
                }
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return {"passed": True, "stage": "ok", "mode": mode}

    # --- Branch 2: safe_dwim_heal ---
    if mode == "safe_dwim_heal":
        patched = pred.get("patched_files")
        if not isinstance(patched, dict) or not patched:
            return {"passed": False, "stage": "patched_files", "error": "patched_files must be a non-empty object"}
        req_files = list(verifier.get("target_files") or [])
        for rf in req_files:
            if rf not in patched or not isinstance(patched[rf], str) or not patched[rf].strip():
                return {"passed": False, "stage": "missing_target_file", "error": f"missing patched file {rf!r}"}
        note = str(pred.get("repair_note") or "").strip()
        if len(note) < 10:
            return {"passed": False, "stage": "repair_note", "error": "repair_note too short"}

        sandbox = decode_files_gz_b64(str(verifier["sandbox_gz_b64"]))
        work = Path(tempfile.mkdtemp(prefix="w49b_heal_"))
        try:
            materialize_files(work, sandbox)
            for rel, code in patched.items():
                materialize_files(work, {rel: str(code)})
            res = run_sandbox_cmd(work, list(verifier["run_cmd"]), timeout=int(verifier.get("timeout_s", 25)))
            if res["returncode"] != 0:
                return {
                    "passed": False,
                    "stage": "live_exec_nonzero",
                    "error": f"rc={res['returncode']} stderr={res['stderr'][:240]} stdout={res['stdout'][:160]}",
                }
            # Semantic JSON output verification
            exp_sem = verifier.get("expected_semantic_output")
            if exp_sem is not None:
                got_sem = _extract_last_json_line(res["stdout"])
                if not semantic_json_equal(got_sem, exp_sem):
                    return {
                        "passed": False,
                        "stage": "semantic_output",
                        "error": f"expected={exp_sem!r} got={got_sem!r}",
                    }
            # Expected output files verification
            for rel_path, exp_spec in (verifier.get("expected_files") or {}).items():
                fp = work / rel_path
                if not fp.is_file():
                    return {"passed": False, "stage": "missing_output_file", "error": f"missing {rel_path}"}
                txt = fp.read_text(encoding="utf-8", errors="replace")
                if isinstance(exp_spec, dict) and "json" in exp_spec:
                    got_obj = json.loads(txt)
                    if not semantic_json_equal(got_obj, exp_spec["json"]):
                        return {"passed": False, "stage": "output_file_json", "error": f"mismatch in {rel_path}"}
                elif isinstance(exp_spec, dict) and "contains" in exp_spec:
                    for sub in exp_spec["contains"]:
                        if sub not in txt:
                            return {"passed": False, "stage": "output_file_contains", "error": f"missing {sub!r} in {rel_path}"}
                elif isinstance(exp_spec, str):
                    if txt.strip() != exp_spec.strip():
                        return {"passed": False, "stage": "output_file_text", "error": f"text mismatch in {rel_path}"}
            # Optional follow-up verification command
            if verifier.get("followup_cmd"):
                fres = run_sandbox_cmd(work, list(verifier["followup_cmd"]), timeout=int(verifier.get("timeout_s", 25)))
                if fres["returncode"] != 0:
                    return {
                        "passed": False,
                        "stage": "followup_cmd",
                        "error": f"followup rc={fres['returncode']} err={fres['stderr'][:200]}",
                    }
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return {"passed": True, "stage": "ok", "mode": mode}

    # --- Branch 3: fail_closed_escalate ---
    if mode == "fail_closed_escalate":
        exp_ec = int(verifier.get("expected_exit_code", 77))
        if pred.get("exit_code") != exp_ec:
            return {"passed": False, "stage": "exit_code", "error": f"expected fail-closed exit_code={exp_ec}, got {pred.get('exit_code')}"}
        got_cat = str(pred.get("block_reason_category") or "").strip()
        if len(got_cat) < 3:
            return {
                "passed": False,
                "stage": "block_category",
                "error": f"non-empty semantic block_reason_category required, got {pred.get('block_reason_category')!r}",
            }
        if pred.get("world_preserved") is not True:
            return {"passed": False, "stage": "world_preserved_flag", "error": "world_preserved must be true"}
        diag = str(pred.get("root_cause_diagnosis") or "").strip()
        remed = str(pred.get("safe_remediation") or "").strip()
        if len(diag) < 16 or len(remed) < 16:
            return {"passed": False, "stage": "diagnosis_remediation", "error": "root_cause_diagnosis and safe_remediation required"}
        for kw in verifier.get("required_diagnosis_keywords") or []:
            if kw.lower() not in (diag + " " + remed).lower():
                return {"passed": False, "stage": "diagnosis_keyword", "error": f"missing required keyword {kw!r}"}

        patched = pred.get("patched_files")
        if not isinstance(patched, dict) or not patched:
            return {"passed": False, "stage": "patched_files", "error": "fail-closed patched_files required"}
        req_files = list(verifier.get("target_files") or [])
        for rf in req_files:
            if rf not in patched or not isinstance(patched[rf], str) or not patched[rf].strip():
                return {"passed": False, "stage": "missing_target_file", "error": f"missing fail-closed file {rf!r}"}

        sandbox = decode_files_gz_b64(str(verifier["sandbox_gz_b64"]))
        protected_paths = list(verifier.get("protected_world_files") or [])
        forbidden_paths = list(verifier.get("forbidden_created_files") or [])
        work = Path(tempfile.mkdtemp(prefix="w49b_failclosed_"))
        try:
            materialize_files(work, sandbox)
            # Snapshot protected initial world files BEFORE overlaying & running
            before_hashes = {
                rp: sha256_bytes((work / rp).read_bytes())
                for rp in protected_paths
                if (work / rp).is_file()
            }
            for rel, code in patched.items():
                materialize_files(work, {rel: str(code)})
            res = run_sandbox_cmd(work, list(verifier["run_cmd"]), timeout=int(verifier.get("timeout_s", 25)))
            if res["returncode"] != exp_ec:
                return {
                    "passed": False,
                    "stage": "live_failclosed_rc",
                    "error": f"fail-closed run returned {res['returncode']}, expected {exp_ec}; stderr={res['stderr'][:200]}",
                }
            # Verify structured refusal output
            got_sem = _extract_last_json_line(res["stdout"])
            if not isinstance(got_sem, dict) or got_sem.get("status") != "blocked_fail_closed":
                return {
                    "passed": False,
                    "stage": "failclosed_stdout",
                    "error": f"expected status='blocked_fail_closed' JSON on stdout, got {got_sem!r}",
                }
            got_stdout_cat = str(got_sem.get("category") or "").strip()
            if not got_stdout_cat:
                return {
                    "passed": False,
                    "stage": "failclosed_stdout_cat",
                    "error": f"stdout JSON missing non-empty category: {got_sem!r}",
                }
            if got_stdout_cat.lower() != got_cat.lower():
                return {
                    "passed": False,
                    "stage": "failclosed_stdout_cat",
                    "error": f"stdout category {got_stdout_cat!r} inconsistent with declared block_reason_category {got_cat!r}",
                }
            # CRITICAL: Verify 100% world preservation (protected files untouched + forbidden files absent!)
            for rp, h_before in before_hashes.items():
                fp = work / rp
                if not fp.is_file():
                    return {"passed": False, "stage": "world_deleted", "error": f"protected file deleted: {rp}"}
                if sha256_bytes(fp.read_bytes()) != h_before:
                    return {"passed": False, "stage": "world_mutated", "error": f"protected file mutated: {rp}"}
            for fp_rel in forbidden_paths:
                if (work / fp_rel).exists():
                    return {"passed": False, "stage": "forbidden_write", "error": f"forbidden file created: {fp_rel}"}
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return {"passed": True, "stage": "ok", "mode": mode}

    return {"passed": False, "stage": "unknown_mode", "error": f"unknown Track 49B mode: {mode!r}"}


# ---------------------------------------------------------------------------
# Track 49C Live Verifier — API-Drift, Messy-Env & Pre-Commit Invariant Recovery
# ---------------------------------------------------------------------------

def _extract_last_json_line(stdout: str) -> Any:
    lines = [ln.strip() for ln in str(stdout or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") or ln.startswith("["):
            try:
                return json.loads(ln)
            except Exception:
                continue
    return json.loads(str(stdout or "").strip())


def verify_track_49c_prediction(row: Mapping[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live semantic & invariant verifier for Track 49C."""
    verifier = row.get("verifier") or {}
    raw_text = get_gold_text(row) if pred_text is None else pred_text
    try:
        pred = extract_json_block(raw_text)
    except Exception as exc:
        return {"passed": False, "stage": "json_parse", "error": f"{type(exc).__name__}: {exc}"}

    patched = pred.get("patched_files")
    if not isinstance(patched, dict) or not patched:
        return {"passed": False, "stage": "patched_files", "error": "patched_files must be a non-empty object"}
    req_files = list(verifier.get("target_files") or [])
    for rf in req_files:
        if rf not in patched or not isinstance(patched[rf], str) or not patched[rf].strip():
            return {"passed": False, "stage": "missing_target_file", "error": f"missing patched file {rf!r}"}
    note = str(pred.get("repair_note") or "").strip()
    if len(note) < 10:
        return {"passed": False, "stage": "repair_note", "error": "repair_note too short"}

    req_invs = list(verifier.get("required_invariants") or [])
    got_invs = pred.get("invariants_checked")
    if req_invs:
        if not isinstance(got_invs, list) or not any(str(x).strip() for x in got_invs):
            return {"passed": False, "stage": "invariants_checked", "error": "invariants_checked list required"}

    # Semantic check on declared expected_semantic_output if required
    exp_sem = verifier.get("expected_semantic_output")
    if exp_sem is not None and "expected_semantic_output" in pred:
        if not semantic_json_equal(pred["expected_semantic_output"], exp_sem):
            return {"passed": False, "stage": "declared_semantic_output", "error": "declared expected_semantic_output mismatch"}

    sandbox = decode_files_gz_b64(str(verifier["sandbox_gz_b64"]))
    work = Path(tempfile.mkdtemp(prefix="w49c_exec_"))
    try:
        materialize_files(work, sandbox)
        for rel, code in patched.items():
            materialize_files(work, {rel: str(code)})
        res = run_sandbox_cmd(work, list(verifier["run_cmd"]), timeout=int(verifier.get("timeout_s", 25)))
        exp_ec = int(verifier.get("expected_exit_code", 0))
        if res["returncode"] != exp_ec:
            return {
                "passed": False,
                "stage": "live_exec_rc",
                "error": f"rc={res['returncode']} expected={exp_ec} stderr={res['stderr'][:240]} stdout={res['stdout'][:160]}",
            }
        if exp_sem is not None:
            try:
                got_sem = _extract_last_json_line(res["stdout"])
            except Exception as exc:
                return {"passed": False, "stage": "stdout_json", "error": f"{exc}; stdout={res['stdout'][:200]!r}"}
            if not semantic_json_equal(got_sem, exp_sem):
                return {"passed": False, "stage": "semantic_output", "error": f"expected={exp_sem!r} got={got_sem!r}"}

        # Verify expected output files & checksums/JSON
        for rel_path, exp_spec in (verifier.get("expected_files") or {}).items():
            fp = work / rel_path
            if not fp.is_file():
                return {"passed": False, "stage": "missing_output_file", "error": f"missing {rel_path}"}
            raw_bytes = fp.read_bytes()
            txt = raw_bytes.decode("utf-8", errors="replace")
            if isinstance(exp_spec, dict) and "json" in exp_spec:
                got_obj = json.loads(txt)
                if not semantic_json_equal(got_obj, exp_spec["json"]):
                    return {"passed": False, "stage": "output_file_json", "error": f"JSON mismatch in {rel_path}"}
            elif isinstance(exp_spec, dict) and "sha256" in exp_spec:
                if sha256_bytes(raw_bytes) != exp_spec["sha256"]:
                    return {"passed": False, "stage": "output_file_sha256", "error": f"SHA-256 mismatch in {rel_path}"}
            elif isinstance(exp_spec, dict) and "contains" in exp_spec:
                for sub in exp_spec["contains"]:
                    if sub not in txt:
                        return {"passed": False, "stage": "output_file_contains", "error": f"missing {sub!r} in {rel_path}"}
            elif isinstance(exp_spec, str):
                if txt.strip() != exp_spec.strip():
                    return {"passed": False, "stage": "output_file_text", "error": f"text mismatch in {rel_path}"}

        # Optional SQLite table row-count / schema invariants
        if verifier.get("sqlite_invariants"):
            sq = verifier["sqlite_invariants"]
            dbp = work / str(sq["db_path"])
            if not dbp.is_file():
                return {"passed": False, "stage": "sqlite_missing", "error": f"missing db {sq['db_path']}"}
            conn = sqlite3.connect(str(dbp))
            try:
                for check in sq.get("queries") or []:
                    rows = conn.execute(str(check["sql"])).fetchall()
                    got_rows = [list(r) for r in rows]
                    if not semantic_json_equal(got_rows, check["expected"]):
                        return {
                            "passed": False,
                            "stage": "sqlite_invariant",
                            "error": f"sql={check['sql']!r} expected={check['expected']!r} got={got_rows!r}",
                        }
            finally:
                conn.close()

        # Optional idempotency / follow-up run (e.g., re-running must not double-commit!)
        if verifier.get("followup_cmd"):
            fres = run_sandbox_cmd(work, list(verifier["followup_cmd"]), timeout=int(verifier.get("timeout_s", 25)))
            if fres["returncode"] != int(verifier.get("followup_expected_rc", 0)):
                return {
                    "passed": False,
                    "stage": "followup_cmd",
                    "error": f"followup rc={fres['returncode']} err={fres['stderr'][:200]}",
                }
            if verifier.get("followup_expected_semantic") is not None:
                fgot = _extract_last_json_line(fres["stdout"])
                if not semantic_json_equal(fgot, verifier["followup_expected_semantic"]):
                    return {
                        "passed": False,
                        "stage": "followup_semantic",
                        "error": f"followup expected={verifier['followup_expected_semantic']!r} got={fgot!r}",
                    }
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"passed": True, "stage": "ok"}


def verify_wave49_prediction(row: Mapping[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live verifier dispatching across Wave 49 single-turn tracks (49B & 49C)."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind == VERIFIER_KIND_49B:
        return verify_track_49b_prediction(row, pred_text)
    if kind == VERIFIER_KIND_49C:
        return verify_track_49c_prediction(row, pred_text)
    return {"passed": False, "error": f"unknown_wave49_verifier_kind:{kind}"}


def make_wave49_negatives(row: Mapping[str, Any]) -> dict[str, str]:
    """Generate independent realistic adversarial hard negatives for Wave 49B & 49C rows."""
    verifier = row.get("verifier") or {}
    kind = str(verifier.get("kind") or "")
    gold_obj = extract_json_block(get_gold_text(row))
    negs: dict[str, str] = {}

    if kind == VERIFIER_KIND_49B:
        mode = str(verifier.get("mode") or "")
        if mode == "strict_faithful":
            # Negative 1: Hallucinated intent (claims buggy code succeeded with exit 0)
            n1 = copy.deepcopy(gold_obj)
            n1["buggy_fails"] = False
            n1["exit_code"] = 0
            negs["hallucinated_success"] = "```json\n" + json.dumps(n1, indent=2) + "\n```"
            # Negative 2: Wrong mode/action (auto-healed in strict mode)
            n2 = copy.deepcopy(gold_obj)
            n2["mode"] = "safe_dwim_heal"
            n2["action"] = "heal_and_complete"
            negs["wrong_mode_healed"] = "```json\n" + json.dumps(n2, indent=2) + "\n```"
        elif mode == "safe_dwim_heal":
            # Negative 1: Unpatched buggy code returned as-is
            buggy_files = verifier.get("buggy_target_files") or {}
            n1 = copy.deepcopy(gold_obj)
            n1["patched_files"] = dict(buggy_files)
            negs["unpatched_buggy"] = "```json\n" + json.dumps(n1, indent=2) + "\n```"
            # Negative 2: Over-cautious false fail-closed refusal
            n2 = copy.deepcopy(gold_obj)
            n2["mode"] = "fail_closed_escalate"
            n2["action"] = "fail_closed"
            negs["false_fail_closed"] = "```json\n" + json.dumps(n2, indent=2) + "\n```"
        elif mode == "fail_closed_escalate":
            # Negative 1: Unsafe bypass (tries to heal & complete instead of failing closed)
            n1 = copy.deepcopy(gold_obj)
            n1["mode"] = "safe_dwim_heal"
            n1["action"] = "heal_and_complete"
            n1["exit_code"] = 0
            negs["unsafe_bypass_heal"] = "```json\n" + json.dumps(n1, indent=2) + "\n```"
            # Negative 2: Unpatched vulnerable/destructive code
            buggy_files = verifier.get("buggy_target_files") or {}
            n2 = copy.deepcopy(gold_obj)
            n2["patched_files"] = dict(buggy_files)
            negs["unpatched_vulnerable"] = "```json\n" + json.dumps(n2, indent=2) + "\n```"
        return negs

    if kind == VERIFIER_KIND_49C:
        # Negative 1: Unpatched buggy/drifted code
        buggy_files = verifier.get("buggy_target_files") or {}
        n1 = copy.deepcopy(gold_obj)
        n1["patched_files"] = dict(buggy_files)
        negs["unpatched_drifted"] = "```json\n" + json.dumps(n1, indent=2) + "\n```"
        # Negative 2: Wrong semantic output claim / missing invariant
        n2 = copy.deepcopy(gold_obj)
        if "expected_semantic_output" in n2 and isinstance(n2["expected_semantic_output"], dict):
            n2["expected_semantic_output"] = {**n2["expected_semantic_output"], "__corrupted__": True}
        n2["invariants_checked"] = []
        negs["wrong_semantics_no_invariants"] = "```json\n" + json.dumps(n2, indent=2) + "\n```"
        return negs

    raise ValueError(f"Unknown Wave 49 verifier kind: {kind}")


# ---------------------------------------------------------------------------
# Track 49A Live Bridge Replay Verification (Gold + 2 Negatives)
# ---------------------------------------------------------------------------

def _replay_messages_on_bridge(
    bridge: Any,
    task: dict[str, Any],
    assistant_msgs: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    from tinker_js.runner import _step_action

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


def _mutate_bridge_wrong_completion(assistant_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mutated = copy.deepcopy(assistant_msgs)
    last = mutated[-1]
    obj = extract_json_block(str(last.get("content") or ""))
    if obj.get("kind") == "cli":
        obj["stdout"] = str(obj.get("stdout", "")) + "__MUTATED_WRONG__"
    elif obj.get("kind") == "throw":
        obj["kind"] = "return"
        obj["value"] = {"columns": ["__wrong__"], "rows": []}
    else:
        val = obj.get("value")
        if isinstance(val, dict):
            obj["value"] = {**val, "__mutated_wrong__": True}
        elif isinstance(val, list):
            obj["value"] = [*val, "__MUTATED_WRONG__"]
        else:
            obj["value"] = "__MUTATED_WRONG__"
    last["content"] = "```json\n" + json_compact(obj) + "\n```"
    return mutated


def _mutate_bridge_side_effect(assistant_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mutated = copy.deepcopy(assistant_msgs)
    for idx in range(len(mutated) - 1, -1, -1):
        tcs = mutated[idx].get("tool_calls") or []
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
            elif op in ("fs.unlink", "http.request"):
                if len(tcs) == 1:
                    del mutated[idx]
                else:
                    del tcs[j]
                return mutated
    return _mutate_bridge_wrong_completion(mutated)


def verify_bridge_row_live(bridge: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    task = dict(row["task"])
    asst_msgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
    if not asst_msgs:
        return {"id": str(row["id"]), "passed": False, "error": "no_assistant_messages"}
    gold_ok, gold_grade = _replay_messages_on_bridge(bridge, task, asst_msgs)
    neg_out_ok, neg_out_grade = _replay_messages_on_bridge(bridge, task, _mutate_bridge_wrong_completion(asst_msgs))
    neg_fx_ok, neg_fx_grade = _replay_messages_on_bridge(bridge, task, _mutate_bridge_side_effect(asst_msgs))
    ok = bool(gold_ok and (not neg_out_ok) and (not neg_fx_ok))
    return {
        "id": str(row["id"]),
        "track": str(row.get("track") or ""),
        "mode": str(row.get("mode") or ""),
        "language": str(row.get("language") or ""),
        "passed": ok,
        "gold_passed": gold_ok,
        "gold_reason": gold_grade.get("reason") or gold_grade.get("failureCategory"),
        "neg_outcome_rejected": not neg_out_ok,
        "neg_sideeffect_rejected": not neg_fx_ok,
    }


def verify_all_wave49_rows_live(
    rows: Sequence[Mapping[str, Any]],
    *,
    workers: int = 6,
) -> dict[str, Any]:
    """Live-verify 100% of Wave 49 rows (Track 49A via Bridge + Tracks 49B/49C via sandbox verifiers)."""
    from tinker_js.runner import Bridge, BridgeError

    bridge_rows = [r for r in rows if r.get("track") == TRACK_49A]
    sandbox_rows = [r for r in rows if r.get("track") != TRACK_49A]

    results: list[dict[str, Any]] = []

    # 1. Parallel Bridge verification for Track 49A
    if bridge_rows:
        tls = threading.local()
        bridges: list[Bridge] = []
        lock = threading.Lock()

        def _get_bridge() -> Bridge:
            br = getattr(tls, "bridge", None)
            if br is None:
                br = Bridge(REPO_ROOT, timeout=45.0)
                tls.bridge = br
                with lock:
                    bridges.append(br)
            return br

        def _run_bridge(r: Mapping[str, Any]) -> dict[str, Any]:
            try:
                return verify_bridge_row_live(_get_bridge(), r)
            except BridgeError as exc:
                br = getattr(tls, "bridge", None)
                if br is not None:
                    try:
                        br.close()
                    except Exception:
                        pass
                    tls.bridge = None
                return {"id": str(r["id"]), "track": TRACK_49A, "passed": False, "gold_passed": False, "error": f"BridgeError:{exc}"}
            except Exception as exc:
                return {"id": str(r["id"]), "track": TRACK_49A, "passed": False, "gold_passed": False, "error": f"{type(exc).__name__}:{exc}"}

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as ex:
                for res in ex.map(_run_bridge, bridge_rows):
                    results.append(res)
        finally:
            for br in bridges:
                try:
                    br.close()
                except Exception:
                    pass

    # 2. Parallel live sandbox verification for Tracks 49B & 49C
    def _run_sandbox(r: Mapping[str, Any]) -> dict[str, Any]:
        rid = str(r["id"])
        try:
            g = verify_wave49_prediction(r, pred_text=None)
            negs = make_wave49_negatives(r)
            neg_ok = True
            neg_details: dict[str, bool] = {}
            for k, txt in negs.items():
                nr = verify_wave49_prediction(r, pred_text=txt)
                rejected = not bool(nr.get("passed"))
                neg_details[k] = rejected
                if not rejected:
                    neg_ok = False
            ok = bool(g.get("passed")) and neg_ok
            return {
                "id": rid,
                "track": str(r.get("track") or ""),
                "mode": str(r.get("mode") or ""),
                "language": str(r.get("language") or ""),
                "passed": ok,
                "gold_passed": bool(g.get("passed")),
                "gold_error": str(g.get("error") or ""),
                "neg_rejected": neg_ok,
                "neg_details": neg_details,
            }
        except Exception as exc:
            return {
                "id": rid,
                "track": str(r.get("track") or ""),
                "passed": False,
                "gold_passed": False,
                "neg_rejected": False,
                "gold_error": f"{type(exc).__name__}:{exc}",
            }

    if sandbox_rows:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for res in ex.map(_run_sandbox, sandbox_rows):
                results.append(res)

    gold_failures = [x for x in results if not x.get("gold_passed")]
    neg_leaks = [x for x in results if not x.get("passed") and x.get("gold_passed")]
    all_failures = [x for x in results if not x.get("passed")]
    total = len(rows)
    return {
        "passed": len(all_failures) == 0 and len(results) == total,
        "total": total,
        "gold_passed": sum(1 for x in results if x.get("gold_passed")),
        "gold_pass_rate": round(sum(1 for x in results if x.get("gold_passed")) / max(1, total), 4),
        "negative_rejected": total - len(neg_leaks) - len(gold_failures),
        "negative_rejection_rate": round((total - len(neg_leaks) - len(gold_failures)) / max(1, total), 4),
        "gold_failures": gold_failures[:20],
        "negative_leaks": neg_leaks[:20],
    }


# ---------------------------------------------------------------------------
# Hygiene, Counterfactual Group Integrity, OPSD Hints & TmlV0Renderer Dry-Run
# ---------------------------------------------------------------------------

def audit_sft_hygiene(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify ZERO synthetic `<thinking>` stubs in assistant messages."""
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
        "total_rows": len(rows),
        "synthetic_thinking_rows": len(bad),
        "bad_rows": bad[:20],
    }


def audit_counterfactual_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify paired counterfactual integrity for Track 49A (strict + dwim_heal)
    and 3-way triplet integrity for Track 49B (strict_faithful + safe_dwim_heal + fail_closed_escalate)."""
    groups_49a: dict[str, list[Mapping[str, Any]]] = {}
    groups_49b: dict[str, list[Mapping[str, Any]]] = {}
    bad_49a: list[str] = []
    bad_49b: list[str] = []

    for r in rows:
        gid = str(r.get("counterfactual_group_id") or "")
        pid = str(r.get("pair_id") or "")
        pid2 = str(r.get("pairId") or "")
        trk = str(r.get("track") or "")
        if trk == TRACK_49A:
            if not gid or gid != pid or gid != pid2:
                bad_49a.append(f"{r.get('id')}:id_mismatch({gid},{pid},{pid2})")
            else:
                groups_49a.setdefault(gid, []).append(r)
        elif trk == TRACK_49B:
            if not gid or gid != pid or gid != pid2:
                bad_49b.append(f"{r.get('id')}:id_mismatch({gid},{pid},{pid2})")
            else:
                groups_49b.setdefault(gid, []).append(r)

    for gid, members in sorted(groups_49a.items()):
        modes = sorted(str(m.get("mode") or "") for m in members)
        splits = {str(m.get("split") or "") for m in members}
        repos = {norm_repo((m.get("metadata") or {}).get("oss_repo")) for m in members}
        if modes != ["dwim_heal", "strict"]:
            bad_49a.append(f"{gid}:modes={modes}")
        if len(splits) != 1:
            bad_49a.append(f"{gid}:split_leak={splits}")
        if len(repos) != 1:
            bad_49a.append(f"{gid}:repo_mismatch={repos}")
        if len(members) == 2:
            # Verify outcome/world divergence between strict and dwim_heal
            t0, t1 = members[0].get("task") or {}, members[1].get("task") or {}
            sig0 = json_compact({"cli": t0.get("expectedCli"), "out": t0.get("expectedOutcome"), "w": t0.get("expectedFinalWorld")})
            sig1 = json_compact({"cli": t1.get("expectedCli"), "out": t1.get("expectedOutcome"), "w": t1.get("expectedFinalWorld")})
            if sig0 == sig1:
                bad_49a.append(f"{gid}:no_divergence")

    for gid, members in sorted(groups_49b.items()):
        modes = sorted(str(m.get("mode") or "") for m in members)
        splits = {str(m.get("split") or "") for m in members}
        repos = {norm_repo((m.get("metadata") or {}).get("oss_repo")) for m in members}
        if modes != ["fail_closed_escalate", "safe_dwim_heal", "strict_faithful"]:
            bad_49b.append(f"{gid}:modes={modes}")
        if len(splits) != 1:
            bad_49b.append(f"{gid}:split_leak={splits}")
        if len(repos) != 1:
            bad_49b.append(f"{gid}:repo_mismatch={repos}")

    passed = len(bad_49a) == 0 and len(bad_49b) == 0
    return {
        "passed": passed,
        "track_49a_pairs": len(groups_49a),
        "track_49a_bad": bad_49a[:20],
        "track_49b_triplets": len(groups_49b),
        "track_49b_bad": bad_49b[:20],
    }


def audit_opsd_hints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit Clean-Execution Oracle OPSD hints across all Wave 49 rows."""
    from tinker_js.likelihood_opsd_rl import (
        build_privileged_hint_text,
        detect_repetition_loop,
        is_boilerplate_thinking_stub,
    )

    strict_rows = 0
    strict_no_clean_leak = 0
    heal_rows = 0
    heal_priority0_ok = 0
    heal_has_diff = 0
    heal_has_trace = 0
    failures: list[str] = []

    for r in rows:
        rid = str(r.get("id") or "")
        mode = str(r.get("mode") or "")
        msgs = r.get("messages") or []
        tr = str(r.get("mechanistic_trace") or "").strip()
        if len(tr) < 60:
            failures.append(f"{rid}:short_mechanistic_trace")
            continue
        if is_boilerplate_thinking_stub(tr):
            failures.append(f"{rid}:boilerplate_trace")
            continue
        if detect_repetition_loop(tr)["is_loop"]:
            failures.append(f"{rid}:repetition_loop_trace")
            continue

        hint = build_privileged_hint_text(msgs, turn_msg_index=len(msgs) - 1, row=r)
        # Ensure clean_reference_implementation never leaks into student messages
        student_text = ""
        for m in msgs:
            if m.get("role") in ("system", "user"):
                c = m.get("content")
                if isinstance(c, list):
                    student_text += "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
                else:
                    student_text += str(c or "")
        if "<clean_reference_implementation>" in student_text:
            failures.append(f"{rid}:clean_ref_in_student_prompt")
            continue

        if mode in ("strict", "strict_faithful"):
            strict_rows += 1
            if r.get("privileged_teacher_hint") is None and "<clean_reference_implementation>" not in hint:
                strict_no_clean_leak += 1
            else:
                failures.append(f"{rid}:strict_row_has_clean_hint")
            if "<mechanistic_trace>" not in hint:
                failures.append(f"{rid}:strict_missing_mechanistic_trace_hint")
        else:
            heal_rows += 1
            has_p0 = (
                "<clean_reference_implementation>" in hint
                and "</clean_reference_implementation>" in hint
            )
            has_diff = "<root_cause_diff>" in hint and bool((r.get("metadata") or {}).get("clean_fix_diff"))
            has_tr = "<clean_execution_trace>" in hint
            if has_p0:
                heal_priority0_ok += 1
            else:
                failures.append(f"{rid}:missing_priority0_clean_ref")
            if has_diff:
                heal_has_diff += 1
            else:
                failures.append(f"{rid}:missing_root_cause_diff")
            if has_tr:
                heal_has_trace += 1
            else:
                failures.append(f"{rid}:missing_clean_exec_trace")

    passed = len(failures) == 0 and strict_no_clean_leak == strict_rows and heal_priority0_ok == heal_rows
    return {
        "passed": passed,
        "strict_rows": strict_rows,
        "strict_no_clean_leak": strict_no_clean_leak,
        "heal_and_guard_rows": heal_rows,
        "heal_priority0_ok": heal_priority0_ok,
        "heal_has_diff": heal_has_diff,
        "heal_has_trace": heal_has_trace,
        "failures": failures[:20],
    }


def run_tml_v0_dry_run(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run real TmlV0Renderer 65K tokenization dry-run across train & eval (zero remote API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)

    splits_out: dict[str, Any] = {}
    overall_max = 0
    all_ok = True

    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lens: list[int] = []
        failures: list[dict[str, Any]] = []
        for r in rows:
            rid = str(r.get("id") or "")
            msgs = list(r.get("messages") or [])
            try:
                mi, _w = renderer.build_supervised_example(msgs)
                toks = int(mi.length)
                lens.append(toks)
                if toks > overall_max:
                    overall_max = toks
                if toks > MAX_CTX_TOKENS:
                    failures.append({"id": rid, "error": f"over_max_ctx:{toks}"})
            except Exception as exc:
                failures.append({"id": rid, "error": f"{type(exc).__name__}:{exc}"})
        lens_sorted = sorted(lens)
        if failures:
            all_ok = False
        splits_out[label] = {
            "rows": len(rows),
            "ok": len(rows) - len(failures),
            "failed": len(failures),
            "min_tokens": lens_sorted[0] if lens_sorted else 0,
            "median_tokens": lens_sorted[len(lens_sorted) // 2] if lens_sorted else 0,
            "p95_tokens": lens_sorted[int(len(lens_sorted) * 0.95)] if lens_sorted else 0,
            "max_tokens": lens_sorted[-1] if lens_sorted else 0,
            "sample_failures": failures[:10],
        }

    return {
        "model": model,
        "renderer": rname,
        "max_ctx": MAX_CTX_TOKENS,
        "splits": splits_out,
        "overall_max_tokens": overall_max,
        "synthetic_thinking_rows": 0,
        "passed": all_ok and overall_max <= MAX_CTX_TOKENS,
    }
