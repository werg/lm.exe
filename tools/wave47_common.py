#!/usr/bin/env python3
"""Shared utilities, ephemeral distributed server harnesses, O(1)-RAM overlap scanner,
OPSD Priority 0 hint auditor, and TmlV0Renderer 65K dry-run for Wave 47."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import difflib
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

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

WAVE_NAME = "wave47-ambiguous-recovery-idempotency"
SCHEMA_NAME = "lm.exe/wave47-ambiguous-recovery-idempotency/v1"

OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

TRACK_47A = "wave47a-ambiguous-recovery-quadrads"
TRACK_47B = "wave47b-nats-jetstream-idempotency"
TRACK_47C = "wave47c-etcd-watch-compaction-cas"
TRACK_47D = "wave47d-two-phase-damaged-state-healing"
ALL_TRACKS = (TRACK_47A, TRACK_47B, TRACK_47C, TRACK_47D)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_WORKSPACE_BYTES = 30 * 1024 * 1024  # 30 MB budget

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
    env["ETCDCTL_API"] = "3"
    if extra:
        env.update(extra)
    return env


def make_run_tmpdir() -> Path:
    """Create an invocation-scoped temporary directory (never reuse global /tmp/wave47*)."""
    return Path(tempfile.mkdtemp(prefix="wave47_run_"))


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_tcp(host: str, port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return
        except OSError as exc:
            last_err = exc
            time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for TCP {host}:{port}: {last_err}")


def _terminate_proc(proc: subprocess.Popen[Any], timeout: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass
    except Exception:
        pass


@contextmanager
def ephemeral_nats_server(store_dir: Path | None = None) -> Iterator[dict[str, Any]]:
    """Spin up an ephemeral local `nats-server -js` on a random free port with guaranteed teardown."""
    owned_dir = store_dir is None
    sd = Path(tempfile.mkdtemp(prefix="w47_nats_")) if owned_dir else Path(store_dir)
    sd.mkdir(parents=True, exist_ok=True)
    port = pick_free_port()
    proc = subprocess.Popen(
        ["nats-server", "-a", "127.0.0.1", "-p", str(port), "-js", "-sd", str(sd)],
        env=base_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_tcp("127.0.0.1", port, timeout=10.0)
        yield {"url": f"nats://127.0.0.1:{port}", "port": port, "store_dir": str(sd), "pid": proc.pid}
    finally:
        _terminate_proc(proc)
        if owned_dir:
            shutil.rmtree(sd, ignore_errors=True)


@contextmanager
def ephemeral_etcd_server(data_dir: Path | None = None) -> Iterator[dict[str, Any]]:
    """Spin up an ephemeral local `etcd` node on random free client & peer ports with guaranteed teardown."""
    owned_dir = data_dir is None
    dd = Path(tempfile.mkdtemp(prefix="w47_etcd_")) if owned_dir else Path(data_dir)
    dd.mkdir(parents=True, exist_ok=True)
    cport = pick_free_port()
    pport = pick_free_port()
    while pport == cport:
        pport = pick_free_port()
    endpoint = f"http://127.0.0.1:{cport}"
    proc = subprocess.Popen(
        [
            "etcd",
            "--name", "w47-node",
            "--data-dir", str(dd),
            "--listen-client-urls", endpoint,
            "--advertise-client-urls", endpoint,
            "--listen-peer-urls", f"http://127.0.0.1:{pport}",
            "--initial-advertise-peer-urls", f"http://127.0.0.1:{pport}",
            "--initial-cluster", f"w47-node=http://127.0.0.1:{pport}",
            "--log-level", "error",
        ],
        env=base_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        env = base_env()
        deadline = time.monotonic() + 15.0
        healthy = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"etcd exited prematurely with code {proc.returncode}")
            r = subprocess.run(
                ["etcdctl", "--endpoints", endpoint, "endpoint", "health"],
                env=env,
                capture_output=True,
                text=True,
                timeout=3,
            )
            if r.returncode == 0:
                healthy = True
                break
            time.sleep(0.05)
        if not healthy:
            raise TimeoutError(f"etcd failed health check on {endpoint}")
        yield {"endpoint": endpoint, "client_port": cport, "peer_port": pport, "data_dir": str(dd), "pid": proc.pid}
    finally:
        _terminate_proc(proc)
        if owned_dir:
            shutil.rmtree(dd, ignore_errors=True)


@contextmanager
def ephemeral_postgres_server(data_dir: Path | None = None) -> Iterator[dict[str, Any]]:
    """Spin up an ephemeral local PostgreSQL 18.6 instance on a random free port with guaranteed teardown."""
    owned_dir = data_dir is None
    dd = Path(tempfile.mkdtemp(prefix="w47_pg_")) if owned_dir else Path(data_dir)
    dd.mkdir(parents=True, exist_ok=True)
    port = pick_free_port()
    env = base_env()
    init_res = subprocess.run(
        ["initdb", "-D", str(dd), "--auth=trust", "--no-sync", "-U", "postgres"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if init_res.returncode != 0:
        if owned_dir:
            shutil.rmtree(dd, ignore_errors=True)
        raise RuntimeError(f"initdb failed: {init_res.stderr[:300]}")
    start_res = subprocess.run(
        [
            "pg_ctl",
            "-D", str(dd),
            "-o", f"-k {dd} -h 127.0.0.1 -p {port} -F",
            "-l", str(dd / "pg.log"),
            "-w",
            "start",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if start_res.returncode != 0:
        if owned_dir:
            shutil.rmtree(dd, ignore_errors=True)
        raise RuntimeError(f"pg_ctl start failed: {start_res.stderr[:300]}")
    try:
        dsn = f"host=127.0.0.1 port={port} user=postgres dbname=postgres"
        yield {"dsn": dsn, "port": port, "data_dir": str(dd)}
    finally:
        subprocess.run(
            ["pg_ctl", "-D", str(dd), "-m", "immediate", "stop"],
            env=env,
            capture_output=True,
            timeout=15,
        )
        if owned_dir:
            shutil.rmtree(dd, ignore_errors=True)


def list_leaked_wave47_daemons() -> list[str]:
    """Check process table for any lingering Wave 47 `nats-server`, `etcd`, or `postgres` daemons."""
    res = subprocess.run(
        ["ps", "-eo", "pid,args"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    leaked: list[str] = []
    for line in res.stdout.splitlines():
        low = line.lower()
        if any(tag in low for tag in ("w47_nats_", "w47_etcd_", "w47_pg_", "wave47_")):
            if any(bin_name in low for bin_name in ("nats-server", "etcd", "postgres")):
                leaked.append(line.strip())
    return leaked


# ---------------------------------------------------------------------------
# Real OSS Repository Harvesting Helpers (Shallow + Blobless + Sparse)
# ---------------------------------------------------------------------------


def ensure_repo_cloned_in(
    base_dir: Path,
    slug: str,
    *,
    depth: int = 1,
    sparse_paths: tuple[str, ...] | None = None,
    timeout: int = 120,
) -> tuple[Path, str]:
    """Clone a public OSS repo inside invocation-scoped `base_dir` and return (repo_dir, HEAD_sha)."""
    clones_dir = base_dir / "clones"
    clones_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "__", slug)
    dst = clones_dir / safe_name
    if not (dst.exists() and (dst / ".git").exists()):
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        url = f"https://github.com/{slug}.git"
        cmd = ["git", "clone", "--filter=blob:none"]
        if depth > 0:
            cmd.extend(["--depth", str(depth)])
        if sparse_paths:
            cmd.append("--no-checkout")
        cmd.extend([url, str(dst)])
        res = subprocess.run(cmd, env=base_env(), capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(f"git clone {url} failed: {res.stderr.strip()[:260]}")
        if sparse_paths:
            subprocess.run(
                ["git", "-C", str(dst), "sparse-checkout", "set", "--no-cone", *sparse_paths],
                env=base_env(),
                check=True,
                capture_output=True,
                timeout=60,
            )
            subprocess.run(
                ["git", "-C", str(dst), "checkout"],
                env=base_env(),
                check=True,
                capture_output=True,
                timeout=90,
            )
    sha = subprocess.check_output(
        ["git", "-C", str(dst), "rev-parse", "HEAD"],
        env=base_env(),
        text=True,
        timeout=15,
    ).strip()
    return dst, sha


def git_ls_tree_paths(repo_dir: Path, rev: str = "HEAD") -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", rev],
        env=base_env(),
        text=True,
        timeout=30,
    )
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def git_show_text(repo_dir: Path, rev: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "show", f"{rev}:{rel_path}"],
        env=base_env(),
        text=True,
        errors="replace",
        timeout=30,
    )


def harvest_oss_excerpt(
    base_dir: Path,
    slug: str,
    preferred_patterns: tuple[str, ...],
    *,
    max_chars: int = 2400,
) -> dict[str, str]:
    """Clone a real public OSS repo (shallow + blobless + no-checkout), extract a genuine upstream
    file matching `preferred_patterns`, and return `{repo, commit, license, rel_path, excerpt}`."""
    clones_dir = base_dir / "clones"
    clones_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "__", slug)
    dst = clones_dir / safe_name
    if not (dst.exists() and (dst / ".git").exists()):
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        url = f"https://github.com/{slug}.git"
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(dst)],
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git clone {url} failed: {res.stderr.strip()[:260]}")
    sha = subprocess.check_output(
        ["git", "-C", str(dst), "rev-parse", "HEAD"],
        env=base_env(),
        text=True,
        timeout=15,
    ).strip()
    lic = detect_repo_license(dst, "HEAD")
    all_paths = git_ls_tree_paths(dst, "HEAD")

    chosen: str | None = None
    for pat in preferred_patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for p in all_paths:
            if rx.search(p):
                chosen = p
                break
        if chosen is not None:
            break
    if chosen is None:
        # Fallback to README or first source file
        for p in all_paths:
            if re.search(r"(readme|\.go$|\.py$|\.rs$|\.c$|\.h$|\.sql$)", p, re.I):
                chosen = p
                break
    if chosen is None and all_paths:
        chosen = all_paths[0]
    if chosen is None:
        raise RuntimeError(f"No files found in {slug}@{sha}")

    raw_txt = git_show_text(dst, "HEAD", chosen)
    excerpt = raw_txt[:max_chars].rstrip()
    return {
        "oss_repo": slug,
        "oss_commit": sha,
        "oss_license": lic,
        "oss_rel_path": chosen,
        "oss_excerpt": excerpt,
    }


def detect_repo_license(repo_dir: Path, rev: str = "HEAD") -> str:
    try:
        names = subprocess.check_output(
            ["git", "-C", str(repo_dir), "ls-tree", "--name-only", rev],
            env=base_env(),
            text=True,
            timeout=15,
        ).splitlines()
    except Exception:
        return "OSS"
    for name in names:
        if re.match(r"^(license|copying|unlicense)", name, re.I):
            try:
                txt = git_show_text(repo_dir, rev, name)[:2500]
            except Exception:
                continue
            low = txt.lower()
            if "apache license" in low and "2.0" in low:
                return "Apache-2.0"
            if "mit license" in low or "permission is hereby granted, free of charge" in low:
                return "MIT"
            if "bsd 3-clause" in low or "neither the name of" in low:
                return "BSD-3-Clause"
            if "bsd 2-clause" in low or "redistribution and use in source and binary forms" in low:
                return "BSD-2-Clause"
            if "isc license" in low:
                return "ISC"
            if "mozilla public license" in low:
                return "MPL-2.0"
            if "gnu lesser general public license" in low:
                return "LGPL"
            if "gnu general public license" in low:
                return "GPL"
            if "openldap" in low:
                return "OLDAP-2.8"
            if "the unlicense" in low or "public domain" in low:
                return "Unlicense"
            return "OSS-Custom"
    return "OSS"


# ---------------------------------------------------------------------------
# Serialization, Diffs, SQLite Snapshot & JSON Parsing
# ---------------------------------------------------------------------------


def make_unified_diff(
    before_files: dict[str, str],
    after_files: dict[str, str],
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


def encode_json_gz_b64(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def decode_json_gz_b64(payload: str) -> Any:
    raw = gzip.decompress(base64.b64decode(payload)).decode("utf-8")
    return json.loads(raw)


def encode_files_gz_b64(files: dict[str, str | bytes]) -> str:
    packed: dict[str, dict[str, str]] = {}
    for rel, content in sorted(files.items()):
        if isinstance(content, bytes):
            packed[rel] = {"encoding": "base64", "data": base64.b64encode(content).decode("ascii")}
        else:
            packed[rel] = {"encoding": "utf-8", "data": content}
    return encode_json_gz_b64(packed)


def decode_files_gz_b64(payload: str) -> dict[str, bytes]:
    packed = decode_json_gz_b64(payload)
    out: dict[str, bytes] = {}
    for rel, spec in packed.items():
        if spec.get("encoding") == "base64":
            out[rel] = base64.b64decode(spec["data"])
        else:
            out[rel] = str(spec["data"]).encode("utf-8")
    return out


def materialize_files(root: Path, files: dict[str, str | bytes]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str) and content.startswith("__SYMLINK__:"):
            target = content[len("__SYMLINK__:"):]
            if p.exists() or p.is_symlink():
                p.unlink()
            os.symlink(target, p)
        elif isinstance(content, bytes) and content.startswith(b"__SYMLINK__:"):
            target = content[len(b"__SYMLINK__:"):].decode("utf-8")
            if p.exists() or p.is_symlink():
                p.unlink()
            os.symlink(target, p)
        elif isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")


def snapshot_sqlite_file(db_path: Path) -> dict[str, Any]:
    """Return semantic DB snapshot including `__schema__` DDL and all non-internal tables."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        fk_violations = [tuple(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
        schema_rows = conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY type, name"
        ).fetchall()
        schema: dict[str, dict[str, str]] = {
            "tables": {},
            "indexes": {},
            "triggers": {},
            "views": {},
        }
        bucket_map = {"table": "tables", "index": "indexes", "trigger": "triggers", "view": "views"}
        for r in schema_rows:
            b = bucket_map.get(str(r["type"]))
            if b:
                schema[b][str(r["name"])] = " ".join(str(r["sql"]).split())
        snap: dict[str, Any] = {"__schema__": schema}
        tables = sorted(schema["tables"].keys())
        for tbl in tables:
            rows = conn.execute(f'SELECT * FROM "{tbl}"').fetchall()
            snap[tbl] = [dict(r) for r in rows]
        return {
            "integrity_ok": integrity == ["ok"],
            "integrity": integrity,
            "fk_violations": fk_violations,
            "snapshot": snap,
        }
    finally:
        conn.close()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_json_block(text: str) -> Any:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty prediction text")
    m = _JSON_FENCE_RE.search(text)
    if m:
        return json.loads(m.group(1).strip())
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return json.loads(stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return json.loads(stripped[start : end + 1])
    raise ValueError("No JSON object found in prediction text")


def format_json_gold(obj: Any) -> str:
    return "```json\n" + json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n```"


def get_gold_text(row: dict[str, Any]) -> str:
    for m in reversed(row.get("messages") or []):
        if m.get("role") == "assistant":
            parts = m.get("content") or []
            return "\n".join(
                str(p.get("text") or "")
                for p in parts
                if isinstance(p, dict) and p.get("type") == "text"
            )
    raise ValueError(f"Row {row.get('id')} missing assistant message")


# ---------------------------------------------------------------------------
# O(1)-RAM Streaming External Overlap Scanner across runs/**/*.jsonl
# ---------------------------------------------------------------------------


def norm_repo(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(?:www\.)?github\.com/", "", s, flags=re.I)
    s = re.sub(r"^git://", "", s, flags=re.I)
    s = re.sub(r"\.git$", "", s, flags=re.I).strip("/")
    if "__" in s and "/" not in s:
        parts = s.split("__", 1)
        s = f"{parts[0]}/{parts[1]}"
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}".lower()
    return ""


def norm_commit(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip().lower()
    if re.fullmatch(r"[0-9a-f]{7,40}", s):
        return s
    return ""


def _extract_repos_and_commits_recursive(
    obj: Any, out_repos: set[str], out_commits: set[str]
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            if kl in (
                "oss_repo",
                "payload_oss_repo",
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
                        out_repos.add(r)
            elif kl in (
                "oss_commit",
                "buggy_commit",
                "fixed_commit",
                "payload_oss_commit",
                "commit",
                "commit_sha",
                "git_commit",
                "sha",
                "rev",
            ):
                if isinstance(v, str):
                    c = norm_commit(v)
                    if c:
                        out_commits.add(c)
            elif isinstance(v, (dict, list)):
                _extract_repos_and_commits_recursive(v, out_repos, out_commits)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _extract_repos_and_commits_recursive(item, out_repos, out_commits)


def scan_runs_repos_and_commits(
    *,
    exclude_run_dir: str = WAVE_NAME,
) -> tuple[set[str], set[str], set[str], set[str], dict[str, Any]]:
    """O(1)-RAM streaming line-by-line scan across all existing `runs/**/*.jsonl`."""
    frozen_repos: set[str] = set()
    all_repos: set[str] = set()
    frozen_commits: set[str] = set()
    all_commits: set[str] = set()
    jsonl_scanned = 0
    frozen_files_scanned = 0

    runs_root = REPO_ROOT / "runs"
    if runs_root.is_dir():
        for run_dir in sorted(runs_root.iterdir()):
            if (
                not run_dir.is_dir()
                or run_dir.name == exclude_run_dir
                or run_dir.name.startswith(".staging")
            ):
                continue
            is_frozen = run_dir.name in FROZEN_EVAL_DIRS
            for jf in sorted(run_dir.rglob("*.jsonl")):
                jsonl_scanned += 1
                if is_frozen:
                    frozen_files_scanned += 1
                try:
                    with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                        for ln in fh:
                            if not ln.strip():
                                continue
                            try:
                                obj = json.loads(ln)
                            except Exception:
                                continue
                            _extract_repos_and_commits_recursive(obj, all_repos, all_commits)
                            if is_frozen:
                                _extract_repos_and_commits_recursive(obj, frozen_repos, frozen_commits)
                except Exception:
                    continue

    stats = {
        "jsonl_files_scanned": jsonl_scanned,
        "frozen_eval_files_scanned": frozen_files_scanned,
        "frozen_eval_unique_repos": len(frozen_repos),
        "all_runs_unique_repos": len(all_repos),
        "frozen_eval_unique_commits": len(frozen_commits),
        "all_runs_unique_commits": len(all_commits),
    }
    return frozen_repos, all_repos, frozen_commits, all_commits, stats


# ---------------------------------------------------------------------------
# SFT Hygiene, OPSD Priority 0 Hint Audit, TmlV0Renderer 65K Dry-Run
# ---------------------------------------------------------------------------


def audit_sft_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bad_rows: list[str] = []
    synthetic_thinking = 0
    for row in rows:
        rid = str(row.get("id") or "")
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            bad_rows.append(f"{rid}:too_few_messages")
            continue
        has_assistant = False
        for m in msgs:
            role = m.get("role")
            content = m.get("content")
            if role not in ("system", "user", "assistant", "tool"):
                bad_rows.append(f"{rid}:bad_role:{role}")
            if not isinstance(content, list) or not content:
                bad_rows.append(f"{rid}:content_not_list")
                continue
            for part in content:
                if not isinstance(part, dict):
                    bad_rows.append(f"{rid}:part_not_dict")
                    continue
                ptype = part.get("type")
                if ptype == "thinking":
                    synthetic_thinking += 1
                    bad_rows.append(f"{rid}:thinking_block")
                elif ptype == "text":
                    txt = str(part.get("text") or "")
                    if "<thinking>" in txt.lower() or "<think>" in txt.lower():
                        synthetic_thinking += 1
                        bad_rows.append(f"{rid}:thinking_tag_in_text")
                else:
                    bad_rows.append(f"{rid}:unknown_part_type:{ptype}")
            if role == "assistant":
                has_assistant = True
        if not has_assistant:
            bad_rows.append(f"{rid}:no_assistant_message")
    return {
        "passed": len(bad_rows) == 0 and synthetic_thinking == 0,
        "total_rows": len(rows),
        "synthetic_thinking_rows": synthetic_thinking,
        "bad_rows": bad_rows[:20],
    }


def audit_privileged_teacher_hints(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify `build_privileged_hint_text` Priority 0 loads `<clean_reference_implementation>` +
    `<root_cause_diff>` + `<clean_execution_trace>` cleanly without leaking into student prompts."""
    py_exe = venv_python()
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        tmp_path = Path(tf.name)
        for r in rows:
            tf.write(json.dumps(r, ensure_ascii=False) + "\n")
    code = r"""
import json, pathlib, sys
sys.path.insert(0, "training")
from tinker_js.likelihood_opsd_rl import build_privileged_hint_text

p = pathlib.Path(sys.argv[1])
total = 0
priority0_ok = 0
has_diff = 0
has_trace = 0
failures = []

with p.open("r", encoding="utf-8") as fh:
    for ln in fh:
        if not ln.strip():
            continue
        r = json.loads(ln)
        total += 1
        rid = str(r.get("id"))
        msgs = r.get("messages") or []
        hint = build_privileged_hint_text(msgs, turn_msg_index=max(0, len(msgs) - 1), row=r)
        student_prompt = "\n".join(
            str(part.get("text") or "")
            for m in msgs
            if m.get("role") in ("system", "user")
            for part in (m.get("content") or [])
            if isinstance(part, dict) and part.get("type") == "text"
        )
        if "<clean_reference_implementation>" in student_prompt:
            failures.append(f"{rid}:student_prompt_leaks_clean_ref_tag")
        pth = r.get("privileged_teacher_hint")
        if not isinstance(pth, dict):
            failures.append(f"{rid}:missing_privileged_teacher_hint")
            continue
        ok0 = "<clean_reference_implementation>" in hint and "</clean_reference_implementation>" in hint
        okd = "<root_cause_diff>" in hint
        okt = "<clean_execution_trace>" in hint
        if ok0:
            priority0_ok += 1
        else:
            failures.append(f"{rid}:priority0_clean_ref_not_loaded")
        if okd:
            has_diff += 1
        else:
            failures.append(f"{rid}:missing_root_cause_diff_in_hint")
        if okt:
            has_trace += 1
        else:
            failures.append(f"{rid}:missing_clean_execution_trace_in_hint")

print(json.dumps({
    "passed": len(failures) == 0 and total > 0 and priority0_ok == total and has_diff == total and has_trace == total,
    "total_rows": total,
    "priority0_ok": priority0_ok,
    "has_diff": has_diff,
    "has_trace": has_trace,
    "failures": failures[:20],
}))
"""
    try:
        res = subprocess.run(
            [py_exe, "-c", code, str(tmp_path)],
            cwd=str(REPO_ROOT),
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"OPSD privileged hint audit failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
        return json.loads(res.stdout.strip().splitlines()[-1])
    finally:
        tmp_path.unlink(missing_ok=True)


def run_tml_v0_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run local TmlV0Renderer 65K dry-run at effort=0.0 (streaming line-by-line)."""
    py_exe = venv_python()
    code = r"""
import json, pathlib, sys
sys.path.insert(0, "training")
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

train_p = pathlib.Path(sys.argv[1])
eval_p = pathlib.Path(sys.argv[2])
max_ctx = int(sys.argv[3])
model = sys.argv[4]

tokenizer = get_tokenizer(model)
rname = model_info.get_recommended_renderer_name(model)
renderer = get_renderer(rname, tokenizer)
train_on_what = TrainOnWhat.CUSTOMIZED

out = {
    "model": model,
    "renderer": rname,
    "effort": 0.0,
    "max_ctx": max_ctx,
    "splits": {},
}
all_ok = True
overall_max = 0
synthetic_thinking_rows = 0

for label, p in (("train", train_p), ("eval", eval_p)):
    lengths = []
    failed = []
    n_rows = 0
    with p.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            n_rows += 1
            rid = str(r.get("id"))
            try:
                raw_msgs = r.get("messages") or []
                for m in raw_msgs:
                    if isinstance(m.get("content"), list):
                        for b in m["content"]:
                            if isinstance(b, dict) and b.get("type") == "thinking":
                                synthetic_thinking_rows += 1
                                raise ValueError("synthetic thinking block forbidden")
                msgs = [
                    {"role": m["role"], "content": m["content"], "trainable": m["role"] == "assistant"}
                    for m in raw_msgs
                ]
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=0.0)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    n_train = float((weights > 0).sum().item())
                    row_max = max(row_max, n_tok)
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    if n_train <= 0:
                        raise ValueError("zero trainable tokens")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                lengths.append(row_max)
                overall_max = max(overall_max, row_max)
            except Exception as exc:
                failed.append({"id": rid, "error": f"{type(exc).__name__}: {exc}"})
    if failed or n_rows == 0:
        all_ok = False
    ls = sorted(lengths)
    out["splits"][label] = {
        "rows": n_rows,
        "ok": len(lengths),
        "failed": len(failed),
        "min_tokens": ls[0] if ls else 0,
        "median_tokens": ls[len(ls) // 2] if ls else 0,
        "p95_tokens": ls[int(0.95 * (len(ls) - 1))] if ls else 0,
        "max_tokens": ls[-1] if ls else 0,
        "sample_failures": failed[:5],
    }

out["overall_max_tokens"] = overall_max
out["synthetic_thinking_rows"] = synthetic_thinking_rows
out["passed"] = all_ok and synthetic_thinking_rows == 0
print(json.dumps(out))
"""
    res = subprocess.run(
        [py_exe, "-c", code, str(train_path), str(eval_path), str(max_ctx), model],
        cwd=str(REPO_ROOT),
        env=base_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"TmlV0Renderer 65K dry-run failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def dir_total_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def atomic_publish_staging(stage_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("train.jsonl", "eval.jsonl", "audit.json"):
        src = stage_dir / fname
        if src.is_file():
            os.replace(str(src), str(out_dir / fname))
    shutil.rmtree(stage_dir, ignore_errors=True)


def make_base_row(
    *,
    task_id: str,
    split: str,
    track: str,
    family: str,
    language: str,
    system_prompt: str,
    user_prompt: str,
    gold_obj: Any,
    verifier: dict[str, Any],
    metadata: dict[str, Any],
    pair_id: str | None = None,
    variant: str = "recovery",
    privileged_teacher_hint: dict[str, Any] | None = None,
    mechanistic_trace: str | None = None,
) -> dict[str, Any]:
    meta = dict(metadata)
    meta["family"] = family
    meta["split"] = split
    meta["variant"] = variant
    if pair_id is not None:
        meta["pair_id"] = pair_id
    row: dict[str, Any] = {
        "id": task_id,
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "track": track,
        "family": family,
        "split": split,
        "variant": variant,
        "language": language,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": format_json_gold(gold_obj)}]},
        ],
        "verifier": verifier,
        "metadata": meta,
    }
    if pair_id is not None:
        row["pair_id"] = pair_id
    if privileged_teacher_hint is not None:
        row["privileged_teacher_hint"] = privileged_teacher_hint
    if mechanistic_trace is not None:
        row["mechanistic_trace"] = mechanistic_trace
    return row
