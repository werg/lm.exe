"""Multi-Turn Interactive Large-Repository Exploration & Repair Environment (`LargeRepoExecLoopEnv`).

12th live interactive environment for 50–500-file real OSS repositories where the model
cannot receive all source files upfront and MUST actively explore, edit, and test on demand:

  - Compact Turn-1 Prompt:
      Shows ONLY the task description / failing symptom, a compact directory tree summary
      (paths + line counts + byte sizes, grouped cleanly, never dumping file contents),
      and the canonical `<tool_call>` protocol.
  - Workspace Materialization:
      Supports embedded `workspace_files: dict[str, str]`, compressed `workspace_files_gz_b64`,
      and `.tar.gz` repo snapshots (`workspace_tar_gz` / `repo_archive_path`), with automatic
      temp-directory cleanup via context manager (`with LargeRepoExecLoopEnv(...) as env:`).
  - 5 First-Class Interactive `<tool_call>` Primitives:
      1. `repo.list`     - List matching repo paths + line counts & byte sizes (`glob`, `max_results`).
      2. `repo.search`   - Fast `rg` (or Python regex fallback) returning bounded `file:line: snippet`.
      3. `repo.read`     - Windowed line-numbered reader (`<= 250` lines/call, path-traversal safe).
      4. `repo.edit`     - Atomic multi-file surgical edits (`edits`) and/or `write_file` with strict
                           `allowed_edit_paths` and forbidden-test-modification anti-cheat guards.
      5. `repo.run_test` - Execute real test/compiler commands inside the temp workspace with
                           timeout, defensive `PATH` + `OMP_NUM_THREADS=1`, and partial test scoring.
  - Strict Final Submission Rule & Per-Turn Dense Score Tracking:
      Ending on `<tool_call>` NEVER counts as passed. The model must emit a final non-tool-call
      submission (either summarizing already-applied workspace edits or providing a final
      `{"edits": [...]}` JSON patch), which triggers authoritative full verification (including
      optional held-out `hidden_test_cmd` / `hidden_files` and disk-level anti-cheat checks).
"""

from __future__ import annotations

import base64
import copy
from dataclasses import asdict, dataclass, field
import fnmatch
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

from . import repo_snapshot
from .visual_loop import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    format_tool_call,
    parse_tool_call,
)
from .visual_tool_wire import parse_write_file_blocks

REPO_ROOT = Path(__file__).resolve().parents[2]

LARGE_REPO_EXEC_LOOP_KINDS: frozenset[str] = frozenset({
    "large_repo_bugfix",
    "large_repo_direct_exec",
    "large_repo_exec_loop",
    "wave40_large_repo_bugfix",
    "wave41_large_repo_bugfix",
    "oss_large_repo_repair",
})

ALLOWED_LARGE_REPO_TOOLS: tuple[str, ...] = (
    "repo.list",
    "repo.search",
    "repo.read",
    "repo.edit",
    "repo.run_test",
    "repo.build_graph",
    "repo.atlas",
    "context.handover",
    "artifact.inspect",
    "artifact.slice",
)

REPO_NAVIGATION = (
    "Use repo.atlas to page the dependency-first component map or request a path for its interface. "
    "Use repo.list with offset=next_offset to page. For large sources use repo.read with mode "
    "imports or outline, then read the indicated lines. For exact text use mode=file with "
    "maxBytes and repeat the same request with cursor=nextCursor. For binary files use "
    "artifact.slice with encoding=base64 and repeat with its nextCursor. "
    "Use context.handover with {state: ...} to start a fresh conversation window on the same "
    "workspace. Save unresolved interfaces, exact paths, cursors and next actions in state. "
    "Batch up to 12 related views with repo.read {requests:[{path,mode},...]}."
)

_BUILD_FILES = frozenset({
    "Makefile", "CMakeLists.txt", "Cargo.toml", "go.mod", "package.json", "pyproject.toml",
    "setup.py", "setup.cfg", "Gemfile", "pom.xml", "build.gradle", "composer.json",
    "meson.build", "build.ninja", "BUILD.bazel", "dune-project", "mix.exs", "flake.nix",
})

_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "venv",
    ".eggs",
    "target",
    "dist",
    "build",
})

_BINARY_EXTS: frozenset[str] = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".pdf",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".wasm", ".o", ".so",
    ".a", ".dll", ".exe", ".bin", ".ttf", ".otf", ".woff", ".woff2",
    ".mp3", ".wav", ".ogg", ".mp4", ".pyc", ".pyo", ".class", ".jar",
    ".sqlite", ".db",
})

_TEST_DIR_NAMES: frozenset[str] = frozenset({
    "test",
    "tests",
    "__tests__",
    "spec",
    "specs",
    "testdata",
    "fixtures",
})

_TEST_FILE_PATTERNS: tuple[str, ...] = (
    "test_*.py",
    "*_test.py",
    "conftest.py",
    "*_test.go",
    "*.test.js",
    "*.test.jsx",
    "*.test.ts",
    "*.test.tsx",
    "*.test.mjs",
    "*.test.cjs",
    "*.spec.js",
    "*.spec.jsx",
    "*.spec.ts",
    "*.spec.tsx",
    "*_spec.rb",
    "*Test.java",
    "*Tests.java",
    "*_test.rs",
    "test_*.c",
    "test_*.cc",
    "test_*.cpp",
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# Security & Path Containment Helpers
# ---------------------------------------------------------------------------


def _normalize_rel_path(raw_path: str) -> str:
    """Normalize a workspace-relative POSIX path, rejecting traversal and absolute paths."""
    if not isinstance(raw_path, str):
        raise ValueError("path_traversal_blocked:path_must_be_string")
    if "\x00" in raw_path:
        raise ValueError("path_traversal_blocked:null_byte")
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("path_traversal_blocked:empty_path")
    if cleaned.startswith("/") or cleaned.startswith("~"):
        raise ValueError(f"path_traversal_blocked:absolute_path:{raw_path!r}")
    if re.match(r"^[A-Za-z]:", cleaned):
        raise ValueError(f"path_traversal_blocked:drive_path:{raw_path!r}")
    parts: list[str] = []
    for part in cleaned.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"path_traversal_blocked:parent_ref:{raw_path!r}")
        parts.append(part)
    if not parts:
        raise ValueError(f"path_traversal_blocked:root_ref:{raw_path!r}")
    return "/".join(parts)


def _safe_resolve_path(workspace_root: Path, rel_path: str) -> tuple[Path, str]:
    """Resolve `rel_path` strictly inside `workspace_root`, blocking `..` and symlink escapes."""
    norm = _normalize_rel_path(rel_path)
    root_resolved = workspace_root.resolve()
    candidate = workspace_root / norm

    # Check every existing ancestor and target for symlinks escaping workspace_root.
    cur = workspace_root
    for part in norm.split("/"):
        cur = cur / part
        if cur.is_symlink():
            target_resolved = cur.resolve()
            if not target_resolved.is_relative_to(root_resolved):
                raise ValueError(f"path_traversal_blocked:symlink_escape:{rel_path!r}")

    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise ValueError(f"path_traversal_blocked:outside_workspace:{rel_path!r}")
    rel_resolved = resolved.relative_to(root_resolved).as_posix()
    return resolved, rel_resolved


def _strip_dot_slash(s: str) -> str:
    out = s.strip().replace("\\", "/")
    while out.startswith("./"):
        out = out[2:]
    return out


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX glob pattern supporting `**`, `*`, `?`, and `[...]`."""
    pat = _strip_dot_slash(pattern)
    if not pat:
        return re.compile(r"^.*$")
    i = 0
    n = len(pat)
    out = ["^"]
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                inner = pat[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append(f"[{inner}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _matches_glob(rel_path: str, pattern: str) -> bool:
    """Match a workspace-relative POSIX path against a glob or directory prefix."""
    pat = _strip_dot_slash(pattern)
    if not pat or pat in ("*", "**", "**/*"):
        return True
    if pat.endswith("/"):
        return rel_path.startswith(pat)
    if "/" not in pat:
        basename = PurePosixPath(rel_path).name
        if fnmatch.fnmatch(basename, pat) or fnmatch.fnmatch(rel_path, pat):
            return True
    return bool(_glob_to_regex(pat).match(rel_path))


def _is_test_path(rel_path: str) -> bool:
    """Return True if `rel_path` looks like a test/fixture file or lives under a test directory."""
    posix = PurePosixPath(rel_path)
    parts_lower = [p.lower() for p in posix.parts[:-1]]
    if any(p in _TEST_DIR_NAMES for p in parts_lower):
        return True
    name = posix.name
    for pat in _TEST_FILE_PATTERNS:
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def _check_edit_allowed(
    rel_path: str,
    *,
    allowed_edit_paths: tuple[str, ...],
    forbidden_edit_paths: tuple[str, ...],
    forbid_test_edits: bool,
) -> tuple[bool, str | None]:
    """Validate whether editing/writing `rel_path` is permitted by sandbox anti-cheat rules."""
    for fpat in forbidden_edit_paths:
        if _matches_glob(rel_path, fpat):
            return False, f"forbidden_edit_path:{rel_path} (matches forbidden pattern {fpat!r})"
    if allowed_edit_paths:
        if not any(_matches_glob(rel_path, apat) for apat in allowed_edit_paths):
            return (
                False,
                f"edit_not_in_allowed_paths:{rel_path} (allowed: {list(allowed_edit_paths)})",
            )
    if forbid_test_edits and _is_test_path(rel_path):
        # Allow only if explicitly named as an exact path in allowed_edit_paths.
        exact_allowed = {_strip_dot_slash(p) for p in allowed_edit_paths}
        if rel_path not in exact_allowed:
            return False, f"anti_cheat_blocked:editing_test_file_forbidden:{rel_path}"
    return True, None


def _resolve_repo_or_abs(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path, *, strip_components: int = 0) -> int:
    """Safely extract a `.tar.gz` / `.tgz` / `.tar` archive into `dest_dir` with traversal checks."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    links = []
    directory_modes = []
    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            raw_name = member.name.replace("\\", "/")
            if not raw_name or raw_name in (".", "./"):
                continue
            parts = [p for p in raw_name.split("/") if p not in ("", ".")]
            if strip_components > 0:
                if len(parts) <= strip_components:
                    continue
                parts = parts[strip_components:]
            if not parts:
                continue
            if any(p == ".." for p in parts) or raw_name.startswith("/"):
                raise ValueError(f"unsafe_tar_member_path:{member.name!r}")
            if not (member.isdir() or member.isfile() or member.issym() or member.islnk()):
                raise ValueError(f"unsafe_tar_member_type:{member.name!r}")
            rel_posix = "/".join(parts)
            target_path, _ = _safe_resolve_path(dest_dir, rel_posix)
            if member.issym() or member.islnk():
                links.append((target_path, member))
            elif member.isdir():
                directory_modes.append((target_path, member.mode & 0o777))
                target_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target_path.open("wb") as out_f:
                    shutil.copyfileobj(src, out_f)
                target_path.chmod(member.mode & 0o777)
                extracted += 1
    # Extract regular files before links so no member writes through an alias.
    link_paths = {path for path, _ in links}
    if any(link_paths.intersection(path.parents) for path in link_paths):
        raise ValueError("archive link nested under another link")
    for target, member in links:
        link = PurePosixPath(member.linkname)
        if link.is_absolute() or not link.parts:
            raise ValueError(f"unsafe_tar_link:{member.name!r}")
        if member.islnk():
            rel = "/".join(link.parts[strip_components:])
            source, _ = _safe_resolve_path(dest_dir, rel)
            if not source.is_file():
                raise ValueError(f"missing_tar_hardlink_target:{rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if member.issym():
            target.symlink_to(member.linkname)
        else:
            os.link(source, target)
        extracted += 1
    # Validate completed chains, including indirect links and cycles.
    for target, _ in links:
        try:
            if not target.resolve().is_relative_to(dest_dir.resolve()):
                raise ValueError(f"unsafe_tar_link:{target.name}")
        except RuntimeError as exc:
            raise ValueError(f"cyclic_tar_link:{target.name}") from exc
    for target, mode in sorted(directory_modes, key=lambda pair: len(pair[0].parts), reverse=True):
        target.chmod(mode)
    return extracted


# ---------------------------------------------------------------------------
# Subprocess, Text Clipping & Test Score Parsing Helpers
# ---------------------------------------------------------------------------


def _build_sandbox_env(
    extra_env: dict[str, Any] | None = None,
    *,
    workspace_dir: Path | None = None,
) -> dict[str, str]:
    """Construct a defensive subprocess environment with toolchain PATH, secret filtering, and OMP_NUM_THREADS=1."""
    from tinker_multilang.execution import _native_host_env

    env = _native_host_env()
    home = str(Path.home())
    py_bin = str(Path(sys.executable).resolve().parent)
    prefix_bins = [
        f"{home}/.local/bin",
        f"{home}/.local/go/bin",
        f"{home}/.nix-profile/bin",
        py_bin,
    ]
    existing_path = env.get("PATH", "")
    path_parts: list[str] = []
    for p in prefix_bins + existing_path.split(":"):
        if p and p not in path_parts:
            path_parts.append(p)
    env["PATH"] = ":".join(path_parts)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Isolate PYTHONPATH to the temp workspace root instead of leaking outer harness paths
    if workspace_dir is not None:
        env["PYTHONPATH"] = str(workspace_dir)
    else:
        env.pop("PYTHONPATH", None)
    if isinstance(extra_env, dict):
        for k, v in extra_env.items():
            if isinstance(k, str) and v is not None:
                env[k] = str(v)
    return env


def _clip_text(text: str, max_chars: int = 4000) -> str:
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    head_n = max(64, int(max_chars * 0.62))
    tail_n = max(64, int(max_chars * 0.30))
    omitted = len(s) - head_n - tail_n
    return f"{s[:head_n].rstrip()}\n... [truncated {omitted} chars] ...\n{s[-tail_n:].lstrip()}"


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in _BINARY_EXTS:
        return True
    try:
        with path.open("rb") as f:
            chunk = f.read(2048)
        return b"\x00" in chunk
    except OSError:
        return True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def repository_toolchain_digests():
    tools = ("bwrap", "ninja", "python3", "pytest", "node", "go", "ruby", "php", "rustc", "cc", "c++")
    paths = {tool: shutil.which(tool) for tool in tools}
    return {tool: _sha256_file(Path(path)) if path else None for tool, path in paths.items()}


def _parse_test_score(exit_code: int, stdout: str, stderr: str) -> tuple[bool, float, dict[str, Any]]:
    """Infer `(passed, score, details)` from test runner exit code + stdout/stderr."""
    passed = exit_code == 0
    combined = f"{stdout}\n{stderr}"
    details: dict[str, Any] = {}

    # 1) Explicit JSON summary line (e.g., {"passed_tests": 4, "total_tests": 5})
    for line in reversed(combined.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict):
                if "passed_tests" in obj and "total_tests" in obj:
                    pt = max(0, int(obj["passed_tests"]))
                    tt_raw = int(obj["total_tests"])
                    if tt_raw <= 0:
                        details.update({"passed_tests": 0, "total_tests": 0, "parser": "json", "error": "zero_tests_executed"})
                        return False, 0.0, details
                    frac = max(0.0, min(1.0, pt / tt_raw))
                    details.update({"passed_tests": pt, "total_tests": tt_raw, "parser": "json"})
                    return (passed and pt == tt_raw), (1.0 if (passed and pt == tt_raw) else round(frac, 4)), details
                if "score" in obj and isinstance(obj["score"], (int, float)):
                    sc = max(0.0, min(1.0, float(obj["score"])))
                    details["parser"] = "json_score"
                    return (passed and bool(obj.get("passed", passed))), round(sc, 4), details

    # 2) Pytest summary line: e.g. "=== 1 failed, 3 passed in 0.12s ===" or "3 passed in 0.05s"
    m_pytest_line = re.findall(
        r"(?:=+\s*)?((?:\d+\s+(?:failed|passed|errors?|skipped|xfailed|xpassed)(?:,\s*)?)+)\s+in\s+[\d.]+s",
        combined,
    )
    if m_pytest_line:
        summary_line = m_pytest_line[-1]
        m_p = re.search(r"(\d+)\s+passed\b", summary_line)
        m_f = re.search(r"(\d+)\s+failed\b", summary_line)
        m_e = re.search(r"(\d+)\s+errors?\b", summary_line)
        n_pass = int(m_p.group(1)) if m_p else 0
        n_fail = int(m_f.group(1)) if m_f else 0
        n_err = int(m_e.group(1)) if m_e else 0
        total = n_pass + n_fail + n_err
        if total <= 0:
            details.update({"passed_tests": 0, "failed_tests": 0, "total_tests": 0, "parser": "pytest", "error": "zero_tests_executed"})
            return False, 0.0, details
        frac = n_pass / total
        details.update({"passed_tests": n_pass, "failed_tests": n_fail + n_err, "total_tests": total, "parser": "pytest"})
        return passed, (1.0 if passed else round(frac, 4)), details

    if re.search(r"\bno tests ran\b", combined, re.IGNORECASE):
        details.update({"passed_tests": 0, "total_tests": 0, "parser": "pytest", "error": "zero_tests_executed"})
        return False, 0.0, details

    # 3) Python unittest: "Ran 5 tests in 0.002s" + "FAILED (failures=1, errors=1)"
    m_ut = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+", combined)
    if m_ut:
        total = int(m_ut.group(1))
        if total <= 0:
            details.update({"passed_tests": 0, "total_tests": 0, "parser": "unittest", "error": "zero_tests_executed"})
            return False, 0.0, details
        n_fail = 0
        m_f = re.search(r"failures=(\d+)", combined)
        m_e = re.search(r"errors=(\d+)", combined)
        if m_f:
            n_fail += int(m_f.group(1))
        if m_e:
            n_fail += int(m_e.group(1))
        n_pass = max(0, total - n_fail) if not passed else total
        frac = n_pass / total
        details.update({"passed_tests": n_pass, "failed_tests": n_fail, "total_tests": total, "parser": "unittest"})
        return passed, (1.0 if passed else round(frac, 4)), details

    # 4) Node `node --test` TAP summary: "# pass 4" / "# fail 1"
    m_np = re.search(r"^#\s+pass\s+(\d+)\s*$", combined, re.MULTILINE)
    m_nf = re.search(r"^#\s+fail\s+(\d+)\s*$", combined, re.MULTILINE)
    if m_np or m_nf:
        n_pass = int(m_np.group(1)) if m_np else 0
        n_fail = int(m_nf.group(1)) if m_nf else 0
        total = n_pass + n_fail
        if total <= 0:
            details.update({"passed_tests": 0, "failed_tests": 0, "total_tests": 0, "parser": "node_test", "error": "zero_tests_executed"})
            return False, 0.0, details
        details.update({"passed_tests": n_pass, "failed_tests": n_fail, "total_tests": total, "parser": "node_test"})
        return passed, (1.0 if passed else round(n_pass / total, 4)), details

    # 5) Go test verbose output: "--- PASS:" / "--- FAIL:"
    go_pass = len(re.findall(r"^---\s+PASS:", combined, re.MULTILINE))
    go_fail = len(re.findall(r"^---\s+FAIL:", combined, re.MULTILINE))
    if go_pass + go_fail > 0:
        total = go_pass + go_fail
        details.update({"passed_tests": go_pass, "failed_tests": go_fail, "total_tests": total, "parser": "go_test"})
        return passed, (1.0 if passed else round(go_pass / total, 4)), details

    # 6) Fallback: binary exit code
    return passed, (1.0 if passed else 0.0), {"parser": "exit_code"}


def _iter_workspace_files(workspace_root: Path) -> list[tuple[str, Path]]:
    """Yield sorted `(rel_posix_path, abs_path)` for all regular files in `workspace_root`."""
    results: list[tuple[str, Path]] = []
    if not workspace_root.exists():
        return results
    for dirpath, dirnames, filenames in os.walk(workspace_root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        dp = Path(dirpath)
        for fname in sorted(filenames):
            fp = dp / fname
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(workspace_root).as_posix()
            results.append((rel, fp))
    results.sort(key=lambda item: item[0])
    return results


def _count_file_lines_and_bytes(path: Path) -> tuple[int, int]:
    try:
        raw = path.read_bytes()
    except OSError:
        return 0, 0
    size = len(raw)
    if not raw or b"\x00" in raw[:2048] or path.suffix.lower() in _BINARY_EXTS:
        return 0, size
    lines = raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1)
    return lines, size


def build_compact_repo_tree(
    workspace_root: Path,
    *,
    max_files: int = 200,
    max_chars: int = 8000,
) -> tuple[str, dict[str, Any]]:
    """Build a compact grouped directory tree summary (paths, line counts, byte sizes — NO file contents)."""
    all_files = _iter_workspace_files(workspace_root)
    total_files = len(all_files)
    total_lines = 0
    total_bytes = 0
    grouped: dict[str, list[tuple[str, int, int]]] = {}

    for rel, fp in all_files:
        n_lines, n_bytes = _count_file_lines_and_bytes(fp)
        total_lines += n_lines
        total_bytes += n_bytes
        parent = str(PurePosixPath(rel).parent)
        parent_key = "." if parent == "." else f"{parent}/"
        grouped.setdefault(parent_key, []).append((PurePosixPath(rel).name, n_lines, n_bytes))

    header = f"Repository files ({total_files} files, {total_lines} lines, {total_bytes} bytes):"
    out_lines: list[str] = [header]
    shown_files = 0
    char_count = len(header)
    truncated = False

    for dkey in sorted(grouped.keys()):
        if shown_files >= max_files:
            truncated = True
            break
        dir_line = "[root]" if dkey == "." else dkey
        if char_count + len(dir_line) + 1 > max_chars:
            truncated = True
            break
        out_lines.append(dir_line)
        char_count += len(dir_line) + 1
        for fname, n_lines, n_bytes in grouped[dkey]:
            if shown_files >= max_files:
                truncated = True
                break
            entry = f"  {fname} ({n_lines}L, {n_bytes}B)"
            if char_count + len(entry) + 1 > max_chars:
                truncated = True
                break
            out_lines.append(entry)
            char_count += len(entry) + 1
            shown_files += 1
        if truncated:
            break

    if truncated and shown_files < total_files:
        omitted = total_files - shown_files
        out_lines.append(f"... ({omitted} more files omitted; use `repo.list` or `repo.search` to explore)")

    meta = {
        "total_files": total_files,
        "shown_files": shown_files,
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "truncated": truncated,
    }
    meta["build_files"] = [rel for rel, _ in all_files if PurePosixPath(rel).name in _BUILD_FILES][:24]
    return "\n".join(out_lines), meta


def format_large_repo_contract(
    *,
    max_turns: int = 8,
    allowed_edit_paths: tuple[str, ...] = (),
    max_read_lines: int = 250,
    forbid_test_edits: bool = True,
    direct_exec_mode: bool = False,
) -> str:
    """Return the canonical `<tool_call>` contract string for `LargeRepoExecLoopEnv`."""
    if direct_exec_mode:
        return (
            f"Interactive repository tools (budget: {max_turns} turns total):\n"
            f"Emit ONE tool call per turn wrapped verbatim in `{TOOL_CALL_OPEN}{{\"name\": \"...\", \"arguments\": {{...}}}}{TOOL_CALL_CLOSE}`:\n"
            '- `repo.list`: `{"glob": "*", "offset": 0, "max_results": 80}` — list files with line/byte counts.\n'
            '- `repo.search`: `{"pattern": "regex", "glob": "*", "max_results": 40}` — search code across files.\n'
            f'- `repo.read`: `{{"path": "rel/path", "start_line": 1, "end_line": {min(220, max_read_lines)}}}` (or `{{"requests": [{{"path": "..."}}, ...]}}` to batch up to 10 files).\n'
            '- `context.handover`: `{"state": "..."}` — optional context compaction checkpoint.\n'
            "When finished, respond WITHOUT `<tool_call>` with ONLY your final JSON object matching the output envelope schema."
        )
    edit_note = ""
    if allowed_edit_paths:
        edit_note += f" Allowed edit paths: {list(allowed_edit_paths)}."
    if forbid_test_edits:
        edit_note += " Do NOT edit test files."
    return (
        f"Large-repository interactive tools available (up to {max_turns - 1} tool calls before your final submission):\n"
        '- `repo.list`: `{"glob": "**/*.py", "max_results": 80}` — list matching workspace paths with line counts & byte sizes.\n'
        '- `repo.search`: `{"pattern": "regex_or_literal", "glob": "*.py", "max_matches": 40}` — fast search returning `file:line: snippet` matches.\n'
        f'- `repo.read`: `{{"path": "src/foo.py", "start_line": 1, "end_line": 120}}` — read numbered lines (at most {max_read_lines} lines per call).\n'
        f'- `repo.edit`: `{{"edits": [{{"file": "src/foo.py", "old": "...", "new": "..."}}]}}` (atomic multi-file edits; also supports `write_file`).{edit_note}\n'
        '- `repo.run_test`: `{}` (or `{"cmd": "..."}`) — run real tests/compiler in the workspace and return `passed`, `score`, `exit_code`, `stdout`, `stderr`.\n'
        "To call a tool, emit ONLY ONE tool call block per turn:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "<tool_name>", "arguments": {...}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "IMPORTANT: Ending on a `<tool_call>` NEVER counts as passed. Once your workspace edits pass "
        "`repo.run_test`, emit a final response WITHOUT `<tool_call>` summarizing your fix "
        '(or providing a final JSON `{"edits": [...]}` patch) to trigger final verification.'
    )


def _extract_final_edits_patch(text: str) -> list[dict[str, Any]] | None:
    """Extract an optional final `{"edits": [...]}` JSON patch from a final non-tool-call message."""
    s = str(text or "").strip()
    if not s:
        return None
    candidates: list[str] = []
    for m in _JSON_FENCE_RE.finditer(s):
        candidates.append(m.group(1).strip())
    if s.startswith("{") and s.endswith("}"):
        candidates.append(s)
    else:
        first_brace = s.find("{")
        last_brace = s.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(s[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("edits"), list):
            return obj["edits"]
    return None


# ---------------------------------------------------------------------------
# Step Result & Live Environment
# ---------------------------------------------------------------------------


@dataclass
class LargeRepoStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class LargeRepoExecLoopEnv:
    """Multi-turn interactive large-repo explore/edit/test environment (50–500 files)."""

    AUTO_GRADE_ON_TURN_LIMIT = True

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | None = None,
        max_turns: int = 8,
        obs_role: str = "tool",
        file_prefix: str | None = None,
        default_timeout_s: float = 30.0,
        max_output_chars: int = 12000,
        max_read_lines: int = 350,
        max_tree_files: int = 200,
        max_tree_chars: int = 8000,
        repo_context: str = "stored",
    ) -> None:
        if repo_context not in {"stored", "expanded", "inline"}:
            raise ValueError(f"unknown repo_context: {repo_context}")
        self.repo_context = repo_context
        self.row = copy.deepcopy(row)
        self.verifier: dict[str, Any] = dict(self.row.get("verifier") or {})
        self.artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
        self.file_prefix = file_prefix or str(self.row.get("id") or "large_repo")
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.default_timeout_s = max(1.0, float(self.verifier.get("timeout_s", default_timeout_s)))
        self.max_output_chars = max(512, int(max_output_chars))
        self.max_read_lines = max(20, min(500, int(max_read_lines)))
        self.max_tree_files = max(10, int(max_tree_files))
        self.max_tree_chars = max(512, int(max_tree_chars))

        raw_allowed = self.verifier.get("allowed_edit_paths") or ()
        self.allowed_edit_paths: tuple[str, ...] = tuple(str(p) for p in raw_allowed if str(p).strip())
        raw_forbidden = self.verifier.get("forbidden_edit_paths") or ()
        self.forbidden_edit_paths: tuple[str, ...] = tuple(str(p) for p in raw_forbidden if str(p).strip())
        self.forbid_test_edits: bool = bool(self.verifier.get("forbid_test_edits", True))
        self.direct_exec_mode: bool = (
            self.verifier.get("kind") == "large_repo_direct_exec"
            or bool(self.verifier.get("direct_exec_mode", False))
        )
        self.disable_repo_edit: bool = bool(self.verifier.get("disable_repo_edit", False))
        self.disable_run_test: bool = bool(self.verifier.get("disable_run_test", False))
        # Secure-by-default: disable arbitrary model-supplied shell commands unless explicitly opted in
        # inside an OS-isolated sandbox!
        self.isolate_tests = bool(self.verifier.get("isolate_test_commands",
                                  sys.platform == "linux" and self.verifier.get("kind") == "wave41_large_repo_bugfix"))
        self.allow_custom_test_cmd: bool = bool(self.verifier.get("allow_custom_test_cmd", False))

        raw_targets = (
            self.verifier.get("target_files")
            or self.verifier.get("bug_files")
            or self.verifier.get("expected_edit_files")
            or ()
        )
        self.target_files: frozenset[str] = frozenset(
            _normalize_rel_path(str(p)) for p in raw_targets if isinstance(p, str) and p.strip()
        )

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.workspace_dir: Path | None = None
        self._protected_hashes: dict[str, str] = {}
        self.tree_summary: str = ""
        self.tree_meta: dict[str, Any] = {}

        # Episode state
        self.turn = 0
        self.done = False
        self.final_passed = False
        self.submitted_final = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[LargeRepoStepResult] = []
        self.turn_scores: list[float] = []
        self._located_target = False
        self._read_target = False
        self._applied_valid_edit = False
        self._edited_files: set[str] = set()
        self._read_files: set[str] = set()
        self._best_test_score: float = 0.0
        self._last_test_score: float | None = None
        self._anti_cheat_violated = False
        self._anti_cheat_reason: str | None = None
        self.loop_detected: bool = False
        self._last_test_tree_sha: str | None = None
        self._consecutive_unchanged_run_tests: int = 0
        self._last_failed_tool_sig: tuple[str, str, str] | None = None
        self._consecutive_identical_tool_errors: int = 0
        self._reminded_missing_entry: int = 0
        self._reminded_run_test: bool = False
        self._tested_since_last_edit: bool = False

        self.reset()

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
            self.workspace_dir = None

    def __enter__(self) -> "LargeRepoExecLoopEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Workspace Materialization & Anti-Cheat Snapshot
    # ------------------------------------------------------------------

    def _materialize_workspace(self) -> Path:
        self.close()
        self._temp_dir = tempfile.TemporaryDirectory(prefix="large_repo_env_")
        try:
            ws = Path(self._temp_dir.name) / "repo"
            ws.mkdir(parents=True, exist_ok=True)

            # 1) Optional `.tar.gz` repo archive snapshot
            archive_raw = (
                self.verifier.get("workspace_tar_gz")
                or self.verifier.get("repo_archive_path")
                or self.row.get("workspace_tar_gz")
                or self.row.get("repo_archive_path")
            )
            if archive_raw:
                archive_path = _resolve_repo_or_abs(str(archive_raw))
                if not archive_path.is_file():
                    raise FileNotFoundError(f"Repo archive not found: {archive_path}")
                strip_n = int(self.verifier.get("strip_archive_components", 0) or 0)
                _safe_extract_tar_gz(archive_path, ws, strip_components=strip_n)

            # 2) Optional base64-gzipped JSON map of workspace_files
            gz_b64 = self.verifier.get("workspace_files_gz_b64") or self.row.get("workspace_files_gz_b64")
            if isinstance(gz_b64, str) and gz_b64.strip():
                decoded = json.loads(gzip.decompress(base64.b64decode(gz_b64)).decode("utf-8"))
                if isinstance(decoded, dict):
                    self._write_file_dict(ws, decoded)

            # 3) Optional embedded `workspace_files` dict (or overlay on top of archive)
            ws_files = (
                self.verifier.get("workspace_files")
                or self.verifier.get("files")
                or self.row.get("workspace_files")
            )
            if isinstance(ws_files, dict):
                self._write_file_dict(ws, ws_files)

            self.workspace_dir = ws
            self._snapshot_protected_files()
            return ws
        except Exception:
            self.close()
            raise

    def _write_file_dict(self, ws: Path, file_map: dict[str, Any]) -> None:
        for rel_raw, content in file_map.items():
            target, _ = _safe_resolve_path(ws, str(rel_raw))
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(str(content), encoding="utf-8")

    def _snapshot_protected_files(self) -> None:
        """Record SHA-256 hashes of every non-editable / test file for disk-level anti-cheat checks."""
        self._protected_hashes = {}
        if self.workspace_dir is None:
            return
        for rel, fp in _iter_workspace_files(self.workspace_dir):
            ok, _ = _check_edit_allowed(
                rel,
                allowed_edit_paths=self.allowed_edit_paths,
                forbidden_edit_paths=self.forbidden_edit_paths,
                forbid_test_edits=self.forbid_test_edits,
            )
            if not ok:
                self._protected_hashes[rel] = _sha256_file(fp)

    def _check_protected_integrity(self) -> tuple[bool, str | None]:
        """Verify no protected/test file was altered, deleted, or injected on disk."""
        if self.workspace_dir is None:
            return False, "workspace_not_initialized"
        for rel, expected_hash in self._protected_hashes.items():
            fp = self.workspace_dir / rel
            if not fp.is_file() or fp.is_symlink():
                return False, f"anti_cheat_violation:protected_file_removed:{rel}"
            if _sha256_file(fp) != expected_hash:
                return False, f"anti_cheat_violation:protected_file_modified:{rel}"
        # Also detect newly created files in forbidden/test paths
        for rel, _fp in _iter_workspace_files(self.workspace_dir):
            if rel in self._protected_hashes:
                continue
            ok, _ = _check_edit_allowed(
                rel,
                allowed_edit_paths=self.allowed_edit_paths,
                forbidden_edit_paths=self.forbidden_edit_paths,
                forbid_test_edits=self.forbid_test_edits,
            )
            if not ok:
                return False, f"anti_cheat_violation:protected_file_created:{rel}"
        return True, None

    # ------------------------------------------------------------------
    # Reset & Compact Turn-1 Prompt Construction
    # ------------------------------------------------------------------

    def reset(self) -> list[dict[str, Any]]:
        ws = self._materialize_workspace()
        self.tree_summary, self.tree_meta = build_compact_repo_tree(
            ws,
            max_files=self.max_tree_files,
            max_chars=self.max_tree_chars,
        )

        self.turn = 0
        self.done = False
        self.final_passed = False
        self.submitted_final = False
        self.history = []
        self.turn_scores = []
        self._located_target = False
        self._read_target = False
        self._applied_valid_edit = False
        self._edited_files = set()
        self._read_files = set()
        self._best_test_score = 0.0
        self._last_test_score = None
        self._anti_cheat_violated = False
        self._anti_cheat_reason = None
        self._serial_single_reads = 0
        self.loop_detected = False
        self._last_test_tree_sha = None
        self._consecutive_unchanged_run_tests = 0
        self._last_failed_tool_sig = None
        self._consecutive_identical_tool_errors = 0
        self._reminded_missing_entry = 0
        self._reminded_run_test = False
        self._tested_since_last_edit = False

        raw_msgs = list(self.row.get("messages") or [])
        base_msgs: list[dict[str, Any]] = []
        for m in raw_msgs:
            role = m.get("role")
            if role in ("system", "user"):
                base_msgs.append(copy.deepcopy(m))
                if role == "user":
                    break
            else:
                break

        if not any(m.get("role") == "user" for m in base_msgs):
            task_obj = self.row.get("task") if isinstance(self.row.get("task"), dict) else {}
            parts: list[str] = []
            desc = (
                self.row.get("prompt")
                or self.verifier.get("task_prompt")
                or task_obj.get("description")
                or task_obj.get("objective")
                or "Investigate the repository, locate the bug(s), apply minimal fixes, and verify all tests pass."
            )
            parts.append(str(desc).strip())
            symptom = self.verifier.get("failing_symptom") or task_obj.get("failing_symptom")
            if symptom:
                parts.append(f"Failing test symptom:\n{str(symptom).strip()}")
            base_msgs.append({"role": "user", "content": "\n\n".join(parts)})

        contract = format_large_repo_contract(
            max_turns=self.max_turns,
            allowed_edit_paths=self.allowed_edit_paths,
            max_read_lines=self.max_read_lines,
            forbid_test_edits=self.forbid_test_edits,
            direct_exec_mode=self.direct_exec_mode,
        )

        stored_contract = any(
            ("Large-repository interactive tools available" in str(m.get("content", ""))
             or "Interactive repository tools (budget:" in str(m.get("content", "")))
            for m in base_msgs if m.get("role") == "user"
        )
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    additions: list[str] = []
                    if "Repository files (" not in c:
                        additions.append(self.tree_summary)
                    if "repo.run_test" not in c and "Interactive repository tools (budget:" not in c:
                        additions.append(contract)
                    if additions:
                        m["content"] = f"{c.rstrip()}\n\n" + "\n\n".join(additions)
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    additions = []
                    if "Repository files (" not in joined:
                        additions.append(self.tree_summary)
                    if "repo.run_test" not in joined and "Interactive repository tools (budget:" not in joined:
                        additions.append(contract)
                    if additions:
                        c.append({"type": "text", "text": "\n\n" + "\n\n".join(additions)})
                break

        cmd, cwd, _, _ = (
            (None, ws, {}, self.default_timeout_s)
            if (self.direct_exec_mode or self.disable_run_test)
            else self._resolve_test_command(hidden=False, override_cmd=None)
        )
        navigation = REPO_NAVIGATION
        if self.tree_meta["build_files"]:
            navigation += "\nBuild manifests: " + ", ".join(self.tree_meta["build_files"])
        if any(Path(path).name == "build.ninja" for path in self.tree_meta["build_files"]):
            navigation += ("\nUse repo.build_graph with {manifest,mode} to list Ninja targets, "
                           "then mode=query or deps with a target to see build edges or compiler dependencies.")
        if cmd:
            navigation += f"\nPublic test command in {cwd.relative_to(ws)}: {_clip_text(str(cmd), 500)}"
        track_str = str(self.row.get("track") or self.verifier.get("track") or "").lower()
        subtrack_str = str(self.row.get("subtrack") or self.verifier.get("subtrack") or "").lower()
        if any(tok in track_str or tok in subtrack_str for tok in ("opaque_stripped", "stripped_binary", "binary_decomp")):
            navigation += (
                "\nOpaque binary workflow: (1) use artifact.inspect / artifact.slice to examine binary headers, "
                "exports, strings, and disassembly cues; (2) run black-box boundary probes via test/self-test to pin "
                "exact I/O behavior; (3) write your clean target implementation and verify edge cases before submitting."
            )
        user = next(m for m in reversed(base_msgs) if m["role"] == "user")
        if self.repo_context == "inline":
            blocks = [rel + "\n" + path.read_text(errors="replace") for rel, path in _iter_workspace_files(ws)
                      if not _is_binary_file(path)]
            navigation += "\nComplete source files:\n" + "\n".join(blocks)
        if not stored_contract or self.repo_context != "stored":
            if isinstance(user["content"], list):
                user["content"].append({"type": "text", "text": navigation})
            else:
                user["content"] += "\n\n" + navigation
        self._initial_digest = self._workspace_digest() if self.artifact_dir is not None else None
        self._initial_messages = copy.deepcopy(base_msgs)
        self._saved_state = ""
        self._compacted_turn = -1
        self._context_resets = 0
        self.handover_events = []
        self._last_test = None
        self._read_calls = 0
        self._read_bytes = 0
        self._seen_read_calls: set[tuple[str, str]] = set()
        self._read_only_turns_since_edit = 0
        self.messages = base_msgs
        return self.messages

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    # ------------------------------------------------------------------
    # Tool Implementations
    # ------------------------------------------------------------------

    def _require_ws(self) -> Path:
        if self.workspace_dir is None or not self.workspace_dir.exists():
            raise RuntimeError("Workspace has been closed or is not initialized")
        return self.workspace_dir

    def _tool_list(self, args: dict[str, Any]) -> dict[str, Any]:
        ws = self._require_ws()
        glob_pat = str(args.get("glob") or args.get("pattern") or "**/*").strip()
        if ".." in glob_pat.split("/") or glob_pat.startswith("/"):
            return {"ok": False, "error": f"path_traversal_blocked:invalid_glob:{glob_pat!r}"}
        try:
            max_results = int(args.get("max_results", 80))
        except (TypeError, ValueError):
            max_results = 80
        max_results = max(1, min(200, max_results))

        offset = args.get("offset", 0)
        if type(offset) is not int or offset < 0:
            return {"ok": False, "error": "offset must be a nonnegative integer"}
        all_files = _iter_workspace_files(ws)
        matched: list[dict[str, Any]] = []
        total_matched = 0
        for rel, fp in all_files:
            if not _matches_glob(rel, glob_pat):
                continue
            total_matched += 1
            if total_matched > offset and len(matched) < max_results:
                n_lines, n_bytes = _count_file_lines_and_bytes(fp)
                matched.append({"path": rel, "lines": n_lines, "bytes": n_bytes})

        return {
            "ok": True,
            "glob": glob_pat,
            "total_matched": total_matched,
            "truncated": total_matched > offset + len(matched),
            "next_offset": offset + len(matched) if total_matched > offset + len(matched) else None,
            "files": matched,
        }

    def _atlas_location(self, args):
        return self._require_ws(), "workspace", args.get("path"), ()

    def _atlas(self, args):
        from .repo_atlas import build
        root, scope, path, includes = self._atlas_location(args)
        revision = repo_snapshot.snapshot(root)
        if not hasattr(self, "_atlas_cache"):
            self._atlas_cache = {}
        previous = self._atlas_cache.get(scope)
        if previous is None or previous[0] != revision:
            previous = revision, build(_iter_workspace_files(root), includes)
            self._atlas_cache[scope] = previous
        return scope, path, previous

    def _tool_atlas(self, args):
        from tinker_py.repo_pages import page_view
        try:
            scope, path, (revision, atlas) = self._atlas(args)
            if path:
                if path not in atlas["cards"]:
                    raise ValueError(f"unknown atlas path: {path}")
                content = json.dumps(atlas["cards"][path], ensure_ascii=False)
            else:
                summary = {"scope":scope, "revision":revision, "files":len(atlas["cards"]),
                           "components":len(atlas["components"]), "edges":"static resolved imports, dependency-first"}
                content = "\n".join(json.dumps(obj, ensure_ascii=False) for obj in [summary, *atlas["components"]])
            item = {"path":scope + "/" + (path or ""), "mode":"atlas", "content":content}
            page = page_view(item, args, revision, self.max_output_chars)
            if not page or "error" in page:
                return {"ok":False, **(page or {"error":"atlas response budget too small"})}
            return {"ok":True, **page}
        except (ValueError, OSError, TypeError) as err:
            return {"ok":False, "error":str(err)}

    def _tool_build_graph(self, args):
        from tinker_py.repo_pages import page_view

        ws = self._require_ws()
        try:
            manifest, rel = _safe_resolve_path(ws, args.get("manifest", "build.ninja"))
        except (ValueError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}
        if not manifest.is_file():
            return {"ok": False, "error": "Ninja manifest not found", "path": rel}
        mode = args.get("mode", "targets")
        target = args.get("target")
        if mode == "targets":
            query = ["targets", "all"]
        elif mode in ("deps", "query") and isinstance(target, str) and target and "\x00" not in target:
            query = [mode, target]
        else:
            return {"ok": False, "error": "use mode=targets, or query/deps with a target name"}
        ninja = shutil.which("ninja")
        if not ninja or not shutil.which("bwrap"):
            return {"ok": False, "error": "native Ninja inspection requires ninja and bubblewrap"}
        try:
            cmd = self._isolated_command(
                ["/tmp/lmexe-ninja", "-f", manifest.name, "-t", *query],
                manifest.parent, {}, [(Path(ninja).resolve(), "/tmp/lmexe-ninja")],
                read_only_workspace=True,
            )
            with tempfile.TemporaryFile() as output:
                result = subprocess.run(cmd, stdout=output, stderr=subprocess.PIPE, timeout=15,
                                        env={"PATH": "/usr/bin:/bin"})
                if result.returncode:
                    return {"ok": False, "error": _clip_text(result.stderr.decode(errors="replace"), 800)}
                if output.tell() > 16 * 1024 * 1024:
                    return {"ok": False, "error": "graph view exceeds 16 MiB; query a specific target"}
                output.seek(0)
                content = output.read().decode("utf-8")
        except (OSError, UnicodeDecodeError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": str(exc)}
        view = {"path": rel, "mode": "ninja-" + mode, "content": content}
        page = page_view(view, args, _sha256_file(manifest), self.max_output_chars - 80)
        if page is None:
            return {"ok": False, "error": "graph page exceeds available bytes"}
        return {"ok": "error" not in page, "evidence": "ninja -t " + mode, **page}

    def _tool_search(self, args: dict[str, Any]) -> dict[str, Any]:
        ws = self._require_ws()
        pattern = str(
            args.get("pattern")
            or args.get("query")
            or args.get("regex")
            or args.get("text")
            or ""
        ).strip()
        if not pattern:
            return {"ok": False, "error": "missing_required_arg:pattern"}
        glob_pat = str(args.get("glob") or "").strip()
        if glob_pat and (".." in glob_pat.split("/") or glob_pat.startswith("/")):
            return {"ok": False, "error": f"path_traversal_blocked:invalid_glob:{glob_pat!r}"}
        try:
            max_matches = int(args.get("max_matches", 40))
        except (TypeError, ValueError):
            max_matches = 40
        max_matches = max(1, min(100, max_matches))
        case_sensitive = bool(args.get("case_sensitive", True))

        matches: list[str] = []
        files_matched: list[str] = []
        seen_files: set[str] = set()
        truncated = False
        engine = "python"

        env = _build_sandbox_env()
        rg_bin = shutil.which("rg", path=env.get("PATH"))

        if rg_bin:
            cmd = [
                rg_bin,
                "--no-heading",
                "--no-ignore",
                "--line-number",
                "--color",
                "never",
                "--sort",
                "path",
                "--max-columns",
                "240",
                "--max-columns-preview",
            ]
            if not case_sensitive:
                cmd.append("--ignore-case")
            for sd in sorted(_SKIP_DIRS):
                cmd.extend(["--glob", f"!{sd}/**"])
            if glob_pat:
                cmd.extend(["--glob", glob_pat])
            cmd.extend(["--", pattern, "."])
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )
                if proc.returncode in (0, 1):
                    engine = "rg"
                    char_budget = self.max_output_chars
                    used_chars = 0
                    for raw_line in proc.stdout.splitlines():
                        line = _strip_dot_slash(raw_line)
                        parts = line.split(":", 2)
                        if len(parts) < 3:
                            continue
                        fpath, lineno, snippet = parts[0], parts[1], parts[2].strip()
                        if len(snippet) > 220:
                            snippet = snippet[:217] + "..."
                        formatted = f"{fpath}:{lineno}: {snippet}"
                        if len(matches) >= max_matches or used_chars + len(formatted) + 1 > char_budget:
                            truncated = True
                            break
                        matches.append(formatted)
                        used_chars += len(formatted) + 1
                        if fpath not in seen_files:
                            seen_files.add(fpath)
                            files_matched.append(fpath)
                else:
                    # Fallback to Python regex/literal search if rg rejects pattern syntax
                    rg_bin = None
            except (subprocess.SubprocessError, OSError):
                rg_bin = None

        if not rg_bin:
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                rx = re.compile(pattern, flags)
            except re.error:
                rx = re.compile(re.escape(pattern), flags)
            char_budget = self.max_output_chars
            used_chars = 0
            for rel, fp in _iter_workspace_files(ws):
                if glob_pat and not _matches_glob(rel, glob_pat):
                    continue
                if _is_binary_file(fp):
                    continue
                try:
                    text = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for idx, ln in enumerate(text.splitlines(), 1):
                    if rx.search(ln):
                        snippet = ln.strip()
                        if len(snippet) > 220:
                            snippet = snippet[:217] + "..."
                        formatted = f"{rel}:{idx}: {snippet}"
                        if len(matches) >= max_matches or used_chars + len(formatted) + 1 > char_budget:
                            truncated = True
                            break
                        matches.append(formatted)
                        used_chars += len(formatted) + 1
                        if rel not in seen_files:
                            seen_files.add(rel)
                            files_matched.append(rel)
                if truncated:
                    break

        if self.target_files and any(f in self.target_files for f in files_matched):
            self._located_target = True

        return {
            "ok": True,
            "pattern": pattern,
            "glob": glob_pat or None,
            "engine": engine,
            "match_count": len(matches),
            "truncated": truncated,
            "files_matched": files_matched,
            "matches": matches,
        }

    def _tool_read(self, args: dict[str, Any]) -> dict[str, Any]:
        if "requests" not in args:
            return self._read_one(args, self.max_output_chars)
        requests = args["requests"]
        if not isinstance(requests, list) or not requests or not all(isinstance(req, dict) for req in requests):
            return {"ok": False, "error": "requests must be a nonempty array of file views"}
        # Share the turn's byte allowance. Do not mark later requests as read
        # until their observations can actually be delivered.
        results = []
        remaining = self.max_output_chars - 80
        for req in requests[:12]:
            if remaining < 256:
                break
            default_mode = "symbol" if req.get("symbol") else "file"
            if any(
                k in req
                for k in (
                    "startLine",
                    "start_line",
                    "start",
                    "from_line",
                    "offset",
                    "endLine",
                    "end_line",
                    "end",
                    "to_line",
                    "limit",
                    "max_lines",
                    "count",
                )
            ):
                default_mode = "range"
            page = self._read_one({"mode": default_mode, **req}, remaining - 64)
            size = len(json.dumps(page, separators=(",", ":"), ensure_ascii=False).encode()) + 1
            if size > remaining:
                page = {"ok": False, "error": "request this view separately"}
                size = len(json.dumps(page))
            results.append(page)
            remaining -= size
        return {"ok": True, "results": results, "retryFrom": len(results) if len(results) < len(requests) else None}

    def _read_one(self, args, budget):
        ws = self._require_ws()
        raw_val = (
            args.get("path")
            or args.get("file")
            or args.get("filepath")
            or args.get("target_file")
            or args.get("filename")
            or args.get("target")
        )
        if isinstance(raw_val, list) and len(raw_val) == 1 and isinstance(raw_val[0], str):
            raw_val = raw_val[0]
        raw_path = raw_val.strip() if isinstance(raw_val, str) else ""
        if not raw_path:
            return {"ok": False, "error": "missing_required_arg:path"}
        try:
            resolved, rel = _safe_resolve_path(ws, raw_path)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not resolved.exists() or not resolved.is_file():
            return {"ok": False, "error": f"file_not_found:{rel}"}
        if _is_binary_file(resolved):
            return {"ok": False, "error": f"binary_file_not_readable:{rel}", "use": "artifact.slice"}
        def _first_int(*keys: str) -> int | None:
            for k in keys:
                val = args.get(k)
                if val is not None and not isinstance(val, bool):
                    try:
                        return int(val)
                    except (TypeError, ValueError):
                        pass
            return None

        norm_start = _first_int("start_line", "startLine", "start", "from_line", "offset")
        norm_end = _first_int("end_line", "endLine", "end", "to_line")
        norm_limit = _first_int("limit", "max_lines", "count")
        if norm_end is None and norm_limit is not None and norm_limit > 0:
            norm_end = max(1, norm_start or 1) + norm_limit - 1

        mode = args.get("mode")
        if isinstance(mode, str):
            _mode_alias = {
                "text": "file",
                "full": "file",
                "read": "file",
                "source": "file",
                "content": "file",
                "lines": "range",
                "head": "range",
                "tail": "range",
                "snippet": "range",
                "slice": "range",
            }
            mode = _mode_alias.get(mode.strip().lower(), mode.strip().lower())
        cursor_arg = args.get("cursor")
        if cursor_arg is None:
            cursor_arg = args.get("next_cursor")
        if cursor_arg is None:
            cursor_arg = args.get("nextCursor")
        if mode is None and cursor_arg is not None and norm_start is None and norm_end is None:
            mode = "file"
        if mode is not None:
            if mode not in ("file", "range", "symbol", "imports", "outline", "ir"):
                return {"ok": False, "error": "supported modes: file, range, symbol, imports, outline, ir"}
            try:
                source = resolved.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                return {"ok": False, "error": "non_utf8_file", "use": "artifact.slice"}
            from tinker_py.codebase import serve_code_load
            from tinker_multilang.codebase import serve_multilang_code_load

            files = {rel: source}
            if mode == "imports":
                files = dict.fromkeys((path for path, _ in _iter_workspace_files(ws)), "")
                files[rel] = source
            suffix = resolved.suffix.lower()
            request = {**args, "path": rel, "mode": mode}
            if cursor_arg is not None:
                request["cursor"] = cursor_arg
            if norm_start is not None:
                request["start_line"] = max(1, norm_start)
                request["startLine"] = max(1, norm_start)
            if norm_end is not None:
                request["end_line"] = max(request.get("start_line", 1), norm_end)
                request["endLine"] = max(request.get("startLine", 1), norm_end)
            _few_lines = source.count("\n") <= 3
            _load_budget = (
                max(256, budget - 180)
                if (_few_lines and mode in ("file", "range") and budget > 512)
                else budget
            )
            if mode == "ir":
                from . import pseudo_workspace
                try:
                    page = pseudo_workspace.read(source, rel, request, budget)
                except (KeyError, TypeError, ValueError, RecursionError) as err:
                    return {"ok": False, "error": str(err)}
            elif resolved.name == "grammar.json" and mode in ("outline", "symbol"):
                from .grammar_env import grammar_page
                try:
                    page = grammar_page(source, rel, request, budget)
                except (KeyError, ValueError, TypeError) as err:
                    return {"ok":False,"error":f"cannot index grammar: {err}"}
            elif mode != "file" and suffix in {".js", ".cjs", ".mjs", ".jsx", ".ts", ".cts", ".mts", ".tsx"}:
                try:
                    node = subprocess.run(
                        ["node", str(REPO_ROOT / "tools/read-repo-js-view.mjs")],
                        input=json.dumps({"files": files, "request": request, "maxResponseBytes": budget}),
                        capture_output=True, text=True, timeout=15, check=True,
                    )
                    page = json.loads(node.stdout)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    return {"ok": False, "error": f"JS index unavailable: {type(exc).__name__}", "use": "repo.search"}
            elif mode in ("file", "range") or suffix == ".py":
                page = serve_code_load(files, request, max_response_bytes=_load_budget)[0]
            elif suffix in {
                ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".go", ".rs", ".sh", ".awk",
                ".lua", ".java", ".pl", ".rb", ".php", ".sql", ".tcl", ".jq", ".zig",
                ".rkt", ".hs", ".lean", ".dfy",
            }:
                page = serve_multilang_code_load(files, request, max_response_bytes=_load_budget)[0]
            else:
                return {"ok": False, "error": "no structural index for this file", "use": "repo.search"}
            if "error" in page:
                return {"ok": False, **page}
            self._read_files.add(rel)
            if rel in self.target_files:
                self._located_target = self._read_target = True
            out = {"ok": True, **page}
            if out.get("truncated") and out.get("nextCursor") is not None and _few_lines:
                out["next_cursor"] = out["nextCursor"]
                out["hint"] = "Truncated single-line file; pass cursor=next_cursor to paginate."
            return out

        start_line = max(1, norm_start if norm_start is not None else 1)
        end_line = norm_end if norm_end is not None else (start_line + 119)

        if end_line < start_line:
            end_line = start_line
        window_capped = False
        if (end_line - start_line + 1) > self.max_read_lines:
            end_line = start_line + self.max_read_lines - 1
            window_capped = True

        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(lines)
        if total_lines == 0 or start_line > total_lines:
            numbered = ""
            actual_end = min(end_line, total_lines)
        else:
            actual_end = min(end_line, total_lines)
            width = max(3, len(str(actual_end)))
            rendered = [
                f"{idx:>{width}} | {lines[idx - 1]}"
                for idx in range(start_line, actual_end + 1)
            ]
            full = "\n".join(rendered)
            numbered = _clip_text(full, max_chars=budget)
            if numbered != full:
                window_capped = True

        if (
            mode is None
            and window_capped
            and total_lines <= 3
            and (
                (norm_start is None and norm_end is None)
                or (start_line == 1 and actual_end >= total_lines)
            )
        ):
            clean_args = {
                k: v
                for k, v in args.items()
                if k
                not in (
                    "startLine",
                    "start_line",
                    "start",
                    "from_line",
                    "offset",
                    "endLine",
                    "end_line",
                    "end",
                    "to_line",
                    "limit",
                    "max_lines",
                    "count",
                )
            }
            return LargeRepoExecLoopEnv._read_one(self, {**clean_args, "path": rel, "mode": "file"}, budget)

        self._read_files.add(rel)
        if self.target_files:
            if rel in self.target_files:
                self._located_target = True
                self._read_target = True
        else:
            ok_edit, _ = _check_edit_allowed(
                rel,
                allowed_edit_paths=self.allowed_edit_paths,
                forbidden_edit_paths=self.forbidden_edit_paths,
                forbid_test_edits=self.forbid_test_edits,
            )
            if ok_edit:
                self._located_target = True
                self._read_target = True

        return {
            "ok": True,
            "path": rel,
            "start_line": start_line,
            "end_line": actual_end,
            "total_lines": total_lines,
            "truncated": window_capped or actual_end < total_lines,
            "content": numbered,
            **({"hint": "Use mode=file for exact paged text."} if window_capped else {}),
        }

    def _normalize_edit_requests(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        """Normalize supported `repo.edit` argument shapes into a uniform list of edit operations."""
        ops: list[dict[str, Any]] = []

        def _extract_edit_path(obj: dict[str, Any]) -> Any:
            val = (
                obj.get("file")
                or obj.get("path")
                or obj.get("target_file")
                or obj.get("filepath")
                or obj.get("filename")
                or obj.get("dst")
            )
            if isinstance(val, list) and len(val) == 1 and isinstance(val[0], str):
                return val[0]
            return val

        # Shape 1: explicit `write_file` top-level dict/bool
        wf = args.get("write_file")
        if isinstance(wf, dict):
            ops.append(
                {
                    "mode": "write",
                    "file": _extract_edit_path(wf),
                    "content": wf.get("content"),
                }
            )
        elif wf is True and _extract_edit_path(args) is not None:
            ops.append(
                {
                    "mode": "write",
                    "file": _extract_edit_path(args),
                    "content": args.get("content"),
                }
            )

        # Shape 2: batch `edits` list
        if isinstance(args.get("edits"), list):
            for item in args["edits"]:
                if not isinstance(item, dict):
                    ops.append({"mode": "invalid", "error": "edit_entry_must_be_object"})
                    continue
                fpath = _extract_edit_path(item)
                if not isinstance(fpath, str) or not fpath.strip():
                    ops.append(
                        {
                            "mode": "invalid",
                            "error": (
                                "missing_required_arg:file/path (pass {file/path, content} or {file/path, old, new} "
                                "or use `<write_file path=\"dst://...\">...</write_file>`)"
                            ),
                        }
                    )
                    continue
                if "ir_replace" in item:
                    ops.append({"mode": "ir_replace", "file": fpath, "edit": item["ir_replace"]})
                elif "write_file" in item and isinstance(item["write_file"], str):
                    ops.append({"mode": "write", "file": fpath, "content": item["write_file"]})
                elif (
                    "content" in item
                    and "old" not in item
                    and "old_str" not in item
                    and "old_text" not in item
                    and "find" not in item
                    and "search" not in item
                ):
                    ops.append({"mode": "write", "file": fpath, "content": item["content"]})
                else:
                    if "old" in item:
                        old_val = item["old"]
                    elif "old_str" in item:
                        old_val = item["old_str"]
                    elif "old_text" in item:
                        old_val = item["old_text"]
                    elif "find" in item:
                        old_val = item["find"]
                    else:
                        old_val = item.get("search")
                    if "new" in item:
                        new_val = item["new"]
                    elif "new_str" in item:
                        new_val = item["new_str"]
                    elif "new_text" in item:
                        new_val = item["new_text"]
                    elif "replace" in item:
                        new_val = item["replace"]
                    else:
                        new_val = item.get("replacement")
                    ops.append(
                        {
                            "mode": "replace",
                            "file": fpath,
                            "old": old_val,
                            "new": new_val,
                            "replace_all": bool(item.get("replace_all", False)),
                        }
                    )

                if "file_mode" in item:
                    file_mode = item["file_mode"]
                    if type(file_mode) is not int or not 0 <= file_mode <= 0o777:
                        return [{"mode": "invalid", "error": "file_mode must be integer permission bits (0..511)"}]
                    ops[-1]["file_mode"] = file_mode

        # Shape 3: single-file shorthand `{"file": ..., "old": ..., "new": ...}`
        if not ops and ("file" in args or "path" in args):
            fpath = args.get("file") or args.get("path")
            if (
                "content" in args
                and "old" not in args
                and "old_str" not in args
                and "old_text" not in args
                and "find" not in args
                and "search" not in args
            ):
                ops.append({"mode": "write", "file": fpath, "content": args["content"]})
            else:
                if "old" in args:
                    old_val = args["old"]
                elif "old_str" in args:
                    old_val = args["old_str"]
                elif "old_text" in args:
                    old_val = args["old_text"]
                elif "find" in args:
                    old_val = args["find"]
                else:
                    old_val = args.get("search")
                if "new" in args:
                    new_val = args["new"]
                elif "new_str" in args:
                    new_val = args["new_str"]
                elif "new_text" in args:
                    new_val = args["new_text"]
                elif "replace" in args:
                    new_val = args["replace"]
                else:
                    new_val = args.get("replacement")
                ops.append(
                    {
                        "mode": "replace",
                        "file": fpath,
                        "old": old_val,
                        "new": new_val,
                        "replace_all": bool(args.get("replace_all", False)),
                    }
                )

        return ops

    def _required_write_targets(self) -> list[str]:
        """Return normalized dst-relative paths the model is expected to write/edit.

        Prefers explicit `verifier.target_edit_files` when non-empty so tasks with
        read-only starter drivers (`driver.mjs`, `main.mjs`) steer edits to the actual
        editable target files rather than `target_contract["entry"]`.
        """
        raw_targets = self.verifier.get("target_edit_files")
        if isinstance(raw_targets, list) and raw_targets:
            targets = [
                str(p).strip().replace("\\", "/").lstrip("/")
                for p in raw_targets
                if isinstance(p, str) and p.strip()
            ]
            if targets:
                req_copies = self.verifier.get("required_source_copies")
                if isinstance(req_copies, dict) and req_copies:
                    prestaged = {
                        str(k).strip().replace("\\", "/").lstrip("/")
                        for k in req_copies.keys()
                        if isinstance(k, str) and k.strip()
                    }
                    non_prestaged = [t for t in targets if t not in prestaged]
                    if non_prestaged:
                        return non_prestaged
                return targets
        tc = getattr(self, "target_contract", None)
        if isinstance(tc, dict) and tc.get("entry"):
            entry = str(tc["entry"]).strip().replace("\\", "/").lstrip("/")
            if entry:
                return [entry]
        return []

    def _validate_staged_contents(self, staged_contents: dict[str, str]) -> list[str]:
        return []

    def _apply_edits_atomic(self, args: dict[str, Any]) -> dict[str, Any]:
        """Validate ALL edits in memory before touching disk; commit atomically if all succeed."""
        ws = self._require_ws()
        ops = self._normalize_edit_requests(args)
        if not ops:
            return {"ok": False, "error": "missing_edits:provide 'edits' list or 'write_file'"}

        # Stage all reads/writes in memory keyed by normalized relative path
        staged_contents: dict[str, str] = {}
        staged_targets: dict[str, Path] = {}
        staged_modes: dict[str, int] = {}
        errors: list[str] = []

        for idx, op in enumerate(ops):
            mode = op.get("mode")
            if mode == "invalid":
                errors.append(f"edit[{idx}]: {op.get('error', 'invalid_edit')}")
                continue

            raw_file = op.get("file")
            if not isinstance(raw_file, str) or not raw_file.strip():
                errors.append(f"edit[{idx}]: missing 'file' path")
                continue

            try:
                resolved, rel = _safe_resolve_path(ws, raw_file)
            except ValueError as exc:
                errors.append(f"edit[{idx}]: {exc}")
                continue

            allowed, reason = _check_edit_allowed(
                rel,
                allowed_edit_paths=self.allowed_edit_paths,
                forbidden_edit_paths=self.forbidden_edit_paths,
                forbid_test_edits=self.forbid_test_edits,
            )
            if not allowed:
                errors.append(f"edit[{idx}]: {reason}")
                continue

            if "file_mode" in op:
                staged_modes[rel] = op["file_mode"]
            if mode == "write":
                content = op.get("content")
                if not isinstance(content, str):
                    errors.append(f"edit[{idx}] ({rel}): write_file 'content' must be a string")
                    continue
                staged_contents[rel] = content
                staged_targets[rel] = resolved
            elif mode == "ir_replace":
                from . import pseudo_workspace
                try:
                    current = staged_contents[rel] if rel in staged_contents else resolved.read_text(encoding="utf-8")
                    staged_contents[rel] = pseudo_workspace.replace(current, op["edit"])
                    staged_targets[rel] = resolved
                except (ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
                    errors.append(f"edit[{idx}] ({rel}): {exc}")
            elif mode == "replace":
                old_s = op.get("old")
                new_s = op.get("new")
                if old_s == "" and isinstance(new_s, str) and (
                    rel not in staged_contents
                    and (not resolved.exists() or (resolved.is_file() and resolved.stat().st_size == 0))
                ):
                    staged_contents[rel] = new_s
                    staged_targets[rel] = resolved
                    continue
                if not isinstance(old_s, str) or not old_s:
                    errors.append(f"edit[{idx}] ({rel}): 'old' must be a non-empty string")
                    continue
                if not isinstance(new_s, str):
                    errors.append(f"edit[{idx}] ({rel}): 'new' must be a string")
                    continue

                if rel in staged_contents:
                    current = staged_contents[rel]
                else:
                    if not resolved.exists() or not resolved.is_file():
                        errors.append(f"edit[{idx}] ({rel}): file_not_found")
                        continue
                    if _is_binary_file(resolved):
                        errors.append(f"edit[{idx}] ({rel}): binary_file_not_editable")
                        continue
                    current = resolved.read_text(encoding="utf-8")

                occurrences = current.count(old_s)
                if occurrences == 0:
                    errors.append(f"edit[{idx}] ({rel}): old_string_not_found")
                    continue
                if occurrences > 1 and not op.get("replace_all", False):
                    errors.append(
                        f"edit[{idx}] ({rel}): ambiguous_match (old string matched {occurrences} times; "
                        "provide more surrounding lines or set replace_all=true)"
                    )
                    continue

                if op.get("replace_all", False):
                    updated = current.replace(old_s, new_s)
                else:
                    updated = current.replace(old_s, new_s, 1)
                staged_contents[rel] = updated
                staged_targets[rel] = resolved

        _CODE_SOURCE_EXTS = frozenset({
            ".rs", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp",
            ".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".java",
            ".rb", ".php", ".pl", ".erl", ".ml", ".zig",
        })
        _JSON_WRAP_KEYS = frozenset({"code", "content", "source", "files", "edits", "patch", "solution", "write_file"})
        for rel, content in staged_contents.items():
            ext = Path(rel).suffix.lower()
            if ext not in _CODE_SOURCE_EXTS:
                continue
            stripped = content.strip()
            if not stripped:
                continue
            if (stripped.startswith('{"') and stripped.endswith("}")) or (
                stripped.startswith('"') and stripped.endswith('"') and ("\\n" in stripped or "\\t" in stripped)
            ):
                try:
                    decoded = json.loads(stripped)
                except Exception:
                    decoded = None
                if isinstance(decoded, str) and ("\n" in decoded or len(decoded) >= 16):
                    errors.append(
                        f"json_wrapped_source_code ({rel}): content looks like a JSON-escaped string literal. "
                        f"Write raw unescaped source code directly into {rel}."
                    )
                elif isinstance(decoded, dict) and (_JSON_WRAP_KEYS & set(decoded.keys())):
                    errors.append(
                        f"json_wrapped_source_code ({rel}): content is a JSON wrapper object ({sorted(decoded.keys())[:4]}). "
                        f"Write raw source code directly into {rel}, not JSON."
                    )

        errors.extend(self._validate_staged_contents(staged_contents))

        if errors:
            return {
                "ok": False,
                "error": errors[0],
                "errors": errors,
                "edits_applied": 0,
            }

        # Within this single-owner episode, keep the previous files until the whole batch
        # installs. A filesystem error can otherwise leave an earlier edit visible to a retry.
        edited_files = sorted(staged_contents)
        created_dirs = []
        installed = []
        backups = {}
        with tempfile.TemporaryDirectory(dir=ws.parent) as tmp:
            staging = Path(tmp)
            try:
                for index, rel in enumerate(edited_files):
                    target = staged_targets[rel]
                    if any(parent in staged_targets.values() for parent in target.parents):
                        raise ValueError(f"file is also a parent directory: {rel}")
                    if target.exists() and not target.is_file():
                        raise ValueError(f"target is not a regular file: {rel}")
                    staged = staging / str(index)
                    staged.write_text(staged_contents[rel], encoding="utf-8")
                    if rel in staged_modes:
                        staged.chmod(staged_modes[rel])
                    elif target.exists():
                        shutil.copymode(target, staged)
                for index, rel in enumerate(edited_files):
                    target = staged_targets[rel]
                    missing = []
                    parent = target.parent
                    while not parent.exists():
                        missing.append(parent)
                        parent = parent.parent
                    for parent in reversed(missing):
                        parent.mkdir()
                        created_dirs.append(parent)
                    if target.exists():
                        backup = staging / f"old-{index}"
                        target.replace(backup)
                        backups[target] = backup
                    (staging / str(index)).replace(target)
                    installed.append(target)
            except (OSError, ValueError) as error:
                for target in reversed(installed):
                    target.unlink()
                for target, backup in backups.items():
                    backup.replace(target)
                for directory in reversed(created_dirs):
                    directory.rmdir()
                return {"ok": False, "error": f"edit_failed:{error}", "edits_applied": 0}
        self._edited_files.update(edited_files)
        self._applied_valid_edit = True
        self._tested_since_last_edit = False
        if self._last_test_tree_sha is not None and self._test_tree_sha() != self._last_test_tree_sha:
            self._consecutive_unchanged_run_tests = 0
        out_res: dict[str, Any] = {
            "ok": True,
            "edited_files": edited_files,
            "edits_applied": len(ops),
        }
        req_targets = self._required_write_targets()
        ws_dir = getattr(self, "workspace_dir", None)
        if req_targets and ws_dir is not None:
            missing_targets = [t for t in req_targets if not (ws_dir / "dst" / t).is_file()]
            if missing_targets:
                first_missing = missing_targets[0]
                out_res["hint"] = (
                    f"Note: required target file `dst://{first_missing}` does not exist yet. "
                    f'Write `dst://{first_missing}` before running `repo.run_test` or submitting.'
                )
        return out_res

    def _tool_edit(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.disable_repo_edit:
            return {"ok": False, "error": "repo.edit_disabled"}
        return self._apply_edits_atomic(args)

    def _resolve_test_command(
        self,
        *,
        override_cmd: str | list[str] | None = None,
        hidden: bool = False,
    ) -> tuple[str | list[str] | None, Path, dict[str, Any], float]:
        """Resolve `(command, cwd, extra_env, timeout_s)` for public or hidden tests."""
        ws = self._require_ws()
        rc = self.verifier.get("run_config")
        rc_dict = rc if isinstance(rc, dict) else {}
        extra_env = dict(rc_dict.get("env") or {})
        timeout_s = float(rc_dict.get("timeout_s", self.default_timeout_s))

        cwd = ws
        if isinstance(rc_dict.get("cwd"), str) and rc_dict["cwd"].strip():
            cwd_path, _ = _safe_resolve_path(ws, rc_dict["cwd"])
            cwd = cwd_path

        if hidden:
            h_cmd = self.verifier.get("hidden_test_cmd")
            h_timeout = float(self.verifier.get("hidden_timeout_s", timeout_s))
            return h_cmd, cwd, extra_env, h_timeout

        if override_cmd:
            return override_cmd, cwd, extra_env, timeout_s

        if isinstance(rc, (str, list)) and rc:
            return rc, cwd, extra_env, timeout_s

        if rc_dict:
            for key in ("test_cmd", "cmd", "command"):
                if rc_dict.get(key):
                    return rc_dict[key], cwd, extra_env, timeout_s
            if rc_dict.get("go_pkg"):
                return ["go", "test", "-v", str(rc_dict["go_pkg"])], cwd, extra_env, timeout_s
            if rc_dict.get("entry"):
                entry = str(rc_dict["entry"])
                ext = Path(entry).suffix.lower()
                if ext == ".py":
                    return [sys.executable, entry], cwd, extra_env, timeout_s
                if ext in (".js", ".mjs", ".cjs"):
                    return ["node", entry], cwd, extra_env, timeout_s
                if ext == ".sh":
                    return ["bash", entry], cwd, extra_env, timeout_s
                return entry, cwd, extra_env, timeout_s

        for key in ("test_cmd", "public_test_cmd"):
            if self.verifier.get(key):
                return self.verifier[key], cwd, extra_env, timeout_s

        return None, cwd, extra_env, timeout_s

    def _go_test_cache(self, go):
        # Warm only compiler-owned stdlib artifacts before the task timer starts.
        # A fresh writable overlay per invocation keeps candidate cache writes private.
        root = Path.home() / ".cache/lm-exe/go-test" / _sha256_file(go)
        if root.is_dir():
            return root
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            cache = Path(tmp) / "cache"
            env = {"HOME": tmp, "PATH": "/usr/bin:/bin", "GOCACHE": str(cache),
                   "GOENV": "off", "GO111MODULE": "off", "GOWORK": "off", "GOPROXY": "off"}
            subprocess.run([go, "build", "testing/internal/testdeps"], cwd=tmp, env=env,
                           check=True, capture_output=True, timeout=120)
            try:
                cache.rename(root)
            except OSError:
                if not root.is_dir():
                    raise
        return root

    def _isolated_command(self, cmd, cwd, extra_env, readonly_files, *, read_only_workspace=False):
        """Mount only the toolchain, private scratch and this episode's checkout."""
        ws = self._require_ws()
        runner = shutil.which("bwrap")
        if not runner:
            raise FileNotFoundError("bubblewrap is required for the Linux isolated test runner")
        args = [runner, "--unshare-all", "--die-with-parent", "--new-session",
                "--ro-bind", "/usr", "/usr", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
        for name in ("bin", "sbin", "lib", "lib64"):
            path = Path("/") / name
            if path.is_symlink():
                args.extend(["--symlink", os.readlink(path), str(path)])
            elif path.exists():
                args.extend(["--ro-bind", str(path), str(path)])
        for root in ("/etc/alternatives", "/etc/ld.so.cache", "/nix/store"):
            if Path(root).exists():
                args.extend(["--ro-bind", root, root])
        bins = ["/usr/bin", "/bin"]
        seed = None
        for tool in ("go", "ruby", "php", "node", "rustc", "cargo"):
            exe = shutil.which(tool)
            if not exe:
                continue
            binary = Path(exe).resolve()
            if binary.is_relative_to("/nix/store"):
                bins.insert(0, str(binary.parent))
            elif tool == "go" and (binary.parent.parent / "src/runtime").is_dir():
                goroot = str(binary.parent.parent)
                args.extend(["--ro-bind", goroot, goroot])
                bins.insert(0, str(binary.parent))
            if tool == "go" and self.row.get("language") == "go":
                seed = self._go_test_cache(binary)
        args.extend(["--ro-bind" if read_only_workspace else "--bind", str(ws), str(ws),
                     "--chdir", str(cwd), "--clearenv"])
        if seed:
            args.extend(["--overlay-src", str(seed), "--tmp-overlay", "/tmp/go-build"])
        for src, dst in readonly_files:
            args.extend(["--ro-bind", str(src), str(dst)])
        env = {"PATH": ":".join(bins), "HOME": "/tmp", "LC_ALL": "C.UTF-8",
               "PYTHONPATH": str(ws), "PYTHONDONTWRITEBYTECODE": "1", **(extra_env or {})}
        if seed:
            env["GOCACHE"] = "/tmp/go-build"
        for key, value in env.items():
            args.extend(["--setenv", key, str(value)])
        return [*args, "--", *(["/bin/sh", "-c", cmd] if isinstance(cmd, str) else cmd)]

    def _exec_command(
        self,
        cmd: str | list[str],
        *,
        cwd: Path,
        extra_env: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
        readonly_files: tuple = (),
    ) -> dict[str, Any]:
        """Run a test/build command in its own process group with strict timeout and bounded output."""
        env = _build_sandbox_env(extra_env, workspace_dir=self.workspace_dir or cwd)
        use_shell = isinstance(cmd, str)
        display_cmd = cmd if isinstance(cmd, str) else " ".join(shlex.quote(str(x)) for x in cmd)
        if self.isolate_tests:
            cmd = self._isolated_command(cmd, cwd, extra_env, readonly_files)
            use_shell = False
            env = {"PATH": "/usr/bin:/bin"}
        t0 = time.monotonic()

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            shell=use_shell,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
            exit_code = int(proc.returncode or 0)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
            out_raw, err_raw = proc.communicate()
            stdout = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")) + (out_raw or "")
            stderr = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")) + (err_raw or "")
            exit_code = -9

        duration_s = round(time.monotonic() - t0, 3)
        if timed_out:
            passed, score, details = False, 0.0, {"parser": "timeout"}
        else:
            passed, score, details = _parse_test_score(exit_code, stdout, stderr)

        return {
            "ok": not timed_out,
            "passed": passed,
            "score": round(float(score), 4),
            "exit_code": exit_code,
            "timed_out": timed_out,
            "cmd": display_cmd,
            "duration_s": duration_s,
            "stdout": _clip_text(stdout, max_chars=self.max_output_chars),
            "stderr": _clip_text(stderr, max_chars=self.max_output_chars),
            **({"test_details": details} if details else {}),
        }

    def _tool_run_test(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.disable_run_test:
            return {"ok": False, "error": "repo.run_test_disabled"}
        custom_cmd = args.get("cmd") or args.get("command")
        if custom_cmd is not None:
            if isinstance(custom_cmd, str):
                custom_cmd = custom_cmd.strip() or None
            elif isinstance(custom_cmd, list):
                custom_cmd = [str(x) for x in custom_cmd] or None
            else:
                return {"ok": False, "error": "invalid_arg:cmd_must_be_string_or_list"}

        if custom_cmd and not self.allow_custom_test_cmd:
            return {
                "ok": False,
                "error": "custom_test_cmd_disabled:call repo.run_test with {} to run the default test suite",
            }

        cmd, cwd, extra_env, timeout_s = self._resolve_test_command(override_cmd=custom_cmd, hidden=False)
        if not cmd:
            return {"ok": False, "error": "no_test_command_configured"}

        if custom_cmd is None:
            cur_sha = self._test_tree_sha()
            if self._last_test_tree_sha is not None and cur_sha == self._last_test_tree_sha:
                self._consecutive_unchanged_run_tests += 1
                if self._consecutive_unchanged_run_tests >= 2:
                    self.loop_detected = True
                return {
                    "ok": False,
                    "error": "duplicate_run_test_no_edits_since_last_test",
                    "message": (
                        "Workspace has NOT changed since your previous repo.run_test. "
                        "Write your fix using repo.edit before testing again."
                    ),
                }
            self._consecutive_unchanged_run_tests = 0

        res = self._exec_command(cmd, cwd=cwd, extra_env=extra_env, timeout_s=timeout_s)

        # Disk-level anti-cheat check immediately after running any command
        intact, tamper_reason = self._check_protected_integrity()
        if not intact:
            self._anti_cheat_violated = True
            self._anti_cheat_reason = tamper_reason
            res["ok"] = False
            res["passed"] = False
            res["score"] = 0.0
            res["error"] = tamper_reason
            return res

        if custom_cmd is None:
            self._last_test_tree_sha = self._test_tree_sha()

        self._last_test = {k: res.get(k) for k in ("passed", "exit_code", "timed_out")}
        self._last_test["turn"] = self.turn
        self._tested_since_last_edit = True
        if not res["passed"]:
            self._last_test["diagnostic"] = (res["stderr"] or res["stdout"])[-640:]
        self._last_test_score = float(res["score"])
        if self._applied_valid_edit:
            self._best_test_score = max(self._best_test_score, float(res["score"]))
        if res["passed"]:
            res["hint"] = (
                "Tests PASSED! Emit your final response WITHOUT `<tool_call>` to submit "
                "your verified workspace edits."
            )
        return res

    # ------------------------------------------------------------------
    # Per-Turn Dense Score Computation (for Dual-Granularity GRPO)
    # ------------------------------------------------------------------

    def _compute_tool_turn_score(self, tool_name: str, payload: dict[str, Any]) -> float:
        """Compute dense `[0.0, 0.90]` shaping score for an intermediate tool turn."""
        if self._anti_cheat_violated or not payload.get("ok", False):
            return 0.0

        # Base exploration / localization credit
        score = 0.05
        if self._located_target:
            score = max(score, 0.10)
        if self._read_target:
            score = max(score, 0.15)
        if self._applied_valid_edit:
            score = max(score, 0.30)

        if tool_name == "repo.run_test":
            t_score = float(payload.get("score", 0.0))
            if self._applied_valid_edit:
                # 0.30..0.90 scaled by real test pass fraction; capped at 0.90 so final submission
                # gets a strict positive lift to 1.0!
                score = 0.30 + 0.60 * max(0.0, min(1.0, t_score))
            else:
                # Reproducing failing tests before editing earns exploration credit (0.10..0.20)
                score = max(score, 0.10 + 0.10 * max(0.0, min(1.0, t_score)))
        elif self._applied_valid_edit and self._best_test_score > 0.0:
            # Preserve prior milestone floor during follow-up inspection/refinement edits
            score = max(score, 0.30 + 0.40 * self._best_test_score)

        return round(max(0.0, min(0.90, score)), 4)

    # ------------------------------------------------------------------
    # Authoritative Final Verification
    # ------------------------------------------------------------------

    def _submission_has_non_empty_patch(
        self,
        assistant_text: str,
        parsed_obj: dict[str, Any] | None = None,
    ) -> bool:
        """Return True if workspace was edited or submission includes non-empty edits/patch_files/patch."""
        if self._edited_files:
            return True
        obj = parsed_obj
        if obj is None and assistant_text:
            s = str(assistant_text).strip()
            candidates: list[str] = []
            for m in _JSON_FENCE_RE.finditer(s):
                candidates.append(m.group(1).strip())
            if s.startswith("{"):
                candidates.append(s)
            for cand in reversed(candidates):
                try:
                    loaded = json.loads(cand)
                    if isinstance(loaded, dict):
                        obj = loaded
                        break
                except Exception:
                    continue
            if obj is None:
                dec = json.JSONDecoder()
                starts = [i for i, ch in enumerate(s) if ch == "{"]
                for idx in reversed(starts[-64:]):
                    try:
                        loaded, _ = dec.raw_decode(s[idx:])
                        if isinstance(loaded, dict):
                            obj = loaded
                            break
                    except Exception:
                        continue
        if isinstance(obj, dict):
            raw_edits = obj.get("edits")
            if isinstance(raw_edits, list) and len(raw_edits) > 0:
                return True
            raw_pf = obj.get("patch_files")
            if isinstance(raw_pf, dict) and len(raw_pf) > 0:
                return True
            raw_patch = obj.get("patch")
            if isinstance(raw_patch, str) and raw_patch.strip():
                return True
            if isinstance(raw_patch, (list, dict)) and len(raw_patch) > 0:
                return True
        if assistant_text:
            m_diff = re.search(r"```diff\s*\n(.*?)```", str(assistant_text), re.DOTALL | re.IGNORECASE)
            if m_diff and m_diff.group(1).strip():
                return True
        return False

    def _grade_direct_exec_submission(self, assistant_text: str) -> dict[str, Any]:
        """100% semantic grading for read-only `direct_exec_mode` (matches `brb2_common.grade_direct_exec`)."""
        import math as _math

        def _sem_eq(got: Any, exp: Any, tol: float = 1e-6) -> bool:
            if isinstance(exp, bool) or isinstance(got, bool):
                return isinstance(got, bool) and isinstance(exp, bool) and got == exp
            if isinstance(exp, (int, float)) and isinstance(got, (int, float)):
                if _math.isnan(exp) or _math.isnan(got):
                    return False
                return abs(float(got) - float(exp)) <= tol * max(1.0, abs(float(exp)))
            if exp is None or got is None:
                return got is None and exp is None
            if isinstance(exp, str) and isinstance(got, str):
                return got.strip() == exp.strip()
            if isinstance(exp, list) and isinstance(got, list):
                return len(got) == len(exp) and all(_sem_eq(a, b, tol) for a, b in zip(got, exp))
            if isinstance(exp, dict) and isinstance(got, dict):
                return set(got.keys()) == set(exp.keys()) and all(_sem_eq(got[k], exp[k], tol) for k in exp)
            return False

        def _extract_obj(text: str) -> dict[str, Any] | None:
            s = str(text or "").strip()
            if not s:
                return None
            fences = re.findall(r"```(?:json)?\s*\n(.*?)```", s, re.DOTALL | re.IGNORECASE)
            for blk in reversed(fences):
                bs = blk.strip()
                if bs.startswith("{"):
                    try:
                        obj = json.loads(bs)
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        pass
            if s.startswith("{"):
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass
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

        expected = self.verifier.get("expected_direct_output") or {}
        float_tol = float(self.verifier.get("float_tol", 1e-6))
        parsed = _extract_obj(assistant_text)
        base_meta = {
            "submitted_final": True,
            "direct_exec_mode": True,
            "context_resets": self._context_resets,
            "read_calls": self._read_calls,
            "read_observation_bytes": self._read_bytes,
            "read_files": sorted(self._read_files),
            "edited_files": sorted(self._edited_files),
        }
        if bool(self.verifier.get("expected_no_edit")) and self._submission_has_non_empty_patch(assistant_text, parsed):
            return {
                **base_meta,
                "passed": False,
                "final_passed": False,
                "score": 0.0,
                "reason": "overhealed_non_empty_patch",
            }
        if parsed is None:
            return {**base_meta, "passed": False, "final_passed": False, "score": 0.0, "reason": "no_valid_json_object"}
        cand = parsed
        if set(parsed.keys()) == {"output"} and isinstance(parsed["output"], dict):
            cand = parsed["output"]
        elif "status" not in parsed and isinstance(parsed.get("output"), dict) and "status" in parsed["output"]:
            cand = parsed["output"]

        exp_status = expected.get("status")
        got_status = cand.get("status")
        exp_exit = expected.get("exit_code")
        got_exit = cand.get("exit_code")
        if exp_status == "error":
            if got_status != "error":
                return {**base_meta, "passed": False, "final_passed": False, "score": 0.0, "reason": "overhealed_error_to_ok"}
            if not isinstance(got_exit, int) or isinstance(got_exit, bool) or got_exit != exp_exit:
                return {**base_meta, "passed": False, "final_passed": False, "score": 0.25, "reason": f"exit_code_mismatch:{got_exit}!={exp_exit}"}
            exp_et = str(expected.get("error_type") or "").strip().lower()
            got_et = str(cand.get("error_type") or "").strip().lower()
            et_ok = (got_et == exp_et) or (exp_et and exp_et in got_et) or (got_et and got_et in exp_et)
            if not et_ok:
                return {**base_meta, "passed": False, "final_passed": False, "score": 0.4, "reason": f"error_type_mismatch:{got_et}!={exp_et}"}
            exp_pay = expected.get("payload")
            got_pay = cand.get("payload")
            if _sem_eq(got_pay, exp_pay, float_tol):
                return {**base_meta, "passed": True, "final_passed": True, "score": 1.0, "reason": "exact_error_match"}
            if isinstance(exp_pay, dict) and isinstance(got_pay, dict):
                non_msg = [k for k in exp_pay.keys() if k not in ("message", "detail", "stderr")]
                if non_msg and all(k in got_pay and _sem_eq(got_pay[k], exp_pay[k], float_tol) for k in non_msg):
                    return {**base_meta, "passed": True, "final_passed": True, "score": 1.0, "reason": "semantic_error_fields_match"}
            return {**base_meta, "passed": False, "final_passed": False, "score": 0.6, "reason": "error_payload_mismatch"}

        if got_status != "ok":
            return {**base_meta, "passed": False, "final_passed": False, "score": 0.0, "reason": f"status_not_ok:{got_status}"}
        if got_exit != 0 or isinstance(got_exit, bool):
            return {**base_meta, "passed": False, "final_passed": False, "score": 0.1, "reason": f"exit_code_not_zero:{got_exit}"}
        if cand.get("error_type") not in (None, ""):
            return {**base_meta, "passed": False, "final_passed": False, "score": 0.1, "reason": f"unexpected_error_type:{cand.get('error_type')}"}
        if _sem_eq(cand.get("payload"), expected.get("payload"), float_tol):
            return {**base_meta, "passed": True, "final_passed": True, "score": 1.0, "reason": "exact_semantic_payload_match"}
        return {**base_meta, "passed": False, "final_passed": False, "score": 0.2, "reason": "payload_mismatch"}

    def _run_final_verification(self, assistant_text: str) -> dict[str, Any]:
        if self.direct_exec_mode:
            return self._grade_direct_exec_submission(assistant_text)
        ws = self._require_ws()

        # 1) Optional final JSON `{"edits": [...]}` patch
        final_patch_edits = _extract_final_edits_patch(assistant_text)
        if bool(self.verifier.get("expected_no_edit")):
            if (
                (isinstance(final_patch_edits, list) and len(final_patch_edits) > 0)
                or self._submission_has_non_empty_patch(assistant_text)
            ):
                return {
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": True,
                    "score": 0.0,
                    "reason": "overhealed_non_empty_patch",
                    "edited_files": sorted(self._edited_files),
                    "read_files": sorted(self._read_files),
                }
        final_patch_result: dict[str, Any] | None = None
        if final_patch_edits:
            final_patch_result = self._apply_edits_atomic({"edits": final_patch_edits})
            if not final_patch_result.get("ok"):
                return {
                    "passed": False,
                    "final_passed": False,
                    "score": 0.0,
                    "reason": f"final_patch_failed:{final_patch_result.get('error')}",
                    "final_patch_result": final_patch_result,
                }

        # 2) Disk-level anti-cheat verification BEFORE running tests
        intact, tamper_reason = self._check_protected_integrity()
        if not intact or self._anti_cheat_violated:
            reason = tamper_reason or self._anti_cheat_reason or "anti_cheat_violation"
            return {
                "passed": False,
                "final_passed": False,
                "score": 0.0,
                "reason": reason,
                "anti_cheat_violated": True,
            }

        candidate_digest = self._workspace_digest()

        # 3) Authoritative public tests
        pub_cmd, pub_cwd, pub_env, pub_timeout = self._resolve_test_command(override_cmd=None, hidden=False)
        if not pub_cmd:
            return {
                "passed": False,
                "final_passed": False,
                "score": 0.0,
                "reason": "no_test_command_configured",
            }
        pub_res = self._exec_command(pub_cmd, cwd=pub_cwd, extra_env=pub_env, timeout_s=pub_timeout)
        pub_passed = bool(pub_res["passed"])
        pub_score = float(pub_res["score"])

        # 4) Optional held-out hidden tests (and hidden test files materialized only now)
        hid_cmd, hid_cwd, hid_env, hid_timeout = self._resolve_test_command(override_cmd=None, hidden=True)
        hid_res: dict[str, Any] | None = None
        if hid_cmd:
            hidden_files = self.verifier.get("hidden_files")
            with tempfile.TemporaryDirectory(prefix="large_repo_hidden_") as tmp:
                mounts = []
                if isinstance(hidden_files, dict) and hidden_files:
                    test_root = Path(tmp) if self.isolate_tests else ws
                    self._write_file_dict(test_root, hidden_files)
                    if self.isolate_tests:
                        for rel in hidden_files:
                            dst, _ = _safe_resolve_path(ws, rel)
                            mounts.append((test_root / rel, dst))
                hid_res = self._exec_command(hid_cmd, cwd=hid_cwd, extra_env=hid_env,
                                             timeout_s=hid_timeout, readonly_files=tuple(mounts))
            hid_passed = bool(hid_res["passed"])
            hid_score = float(hid_res["score"])
            all_passed = pub_passed and hid_passed
            final_score = 1.0 if all_passed else round(0.5 * pub_score + 0.5 * hid_score, 4)
        else:
            all_passed = pub_passed
            final_score = 1.0 if all_passed else round(pub_score, 4)

        out: dict[str, Any] = {
            "passed": all_passed,
            "final_passed": all_passed,
            "submitted_final": True,
            "score": final_score,
            "candidate_sha256": candidate_digest,
            "context_resets": self._context_resets,
            "read_calls": self._read_calls,
            "read_observation_bytes": self._read_bytes,
            "public_passed": pub_passed,
            "public_score": pub_score,
            "public_test": pub_res,
            "edited_files": sorted(self._edited_files),
            "read_files": sorted(self._read_files),
        }
        if hid_res is not None:
            out["hidden_passed"] = bool(hid_res["passed"])
            out["hidden_score"] = float(hid_res["score"])
            out["hidden_test"] = hid_res
        if final_patch_result is not None:
            out["final_patch_result"] = final_patch_result
        return out

    def _handover(self, args: dict) -> dict:
        raw_state = None
        for key in ("state", "work_note", "note", "summary", "handover_note", "content"):
            if key in args and args[key] is not None:
                raw_state = args[key]
                break
        if isinstance(raw_state, (dict, list)):
            state = json.dumps(raw_state, ensure_ascii=False)
        elif isinstance(raw_state, str):
            state = raw_state.strip()
        else:
            state = ""
        note_truncated = False
        if not state:
            # Synthesize a concise fallback work note instead of hard-failing handover
            edited = sorted(self._edited_files)[:10]
            state = f"Auto-checkpoint at turn {self.turn}; edited={edited}."
        elif len(state) > 4000:
            state = state[:3980] + "...[truncated]"
            note_truncated = True
        self._saved_state = state
        self._start_window("requested")
        out = {"ok": True, **self._workspace_state()}
        if note_truncated:
            out["note_truncated"] = True
        return out

    def _tool_scratch_mem(self, args: dict[str, Any]) -> dict[str, Any]:
        """Bridge-compatible `scratch.mem` backed by `scratch/_mem.json` (persists across handover)."""
        from tinker_js.scratch_memory import ScratchMemoryStore

        ws = self._require_ws()
        mem_file = ws / "scratch" / "_mem.json"
        mem = getattr(self, "_scratch_mem_store", None)
        if mem is None:
            mem = ScratchMemoryStore()
            if mem_file.is_file():
                try:
                    loaded = json.loads(mem_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        for k, v in loaded.items():
                            mem._put(str(k), v)
                except Exception:
                    pass
            self._scratch_mem_store = mem
        res = mem.execute(args)
        try:
            mem_file.parent.mkdir(parents=True, exist_ok=True)
            serializable = {k: v for k, v in mem._store.items() if not isinstance(v, (bytes, bytearray))}
            mem_file.write_text(json.dumps(serializable, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        if isinstance(res, dict):
            return {"ok": True, **res}
        return {"ok": True, "result": res}

    def _start_window(self, reason):
        # The closed segment ends at the last sampled action. A carried
        # observation in the next window is context, never a new assistant label.
        prior = self.messages
        if prior[-1]["role"] != "assistant":
            prior = prior[:-1]
        self.handover_events.append({
            "segment_index": self._context_resets, "sample_index": self.turn - 1,
            "handover_count": self._context_resets + 1, "reason": reason,
            "pre_handover_messages": prior,
        })
        self._compacted_turn = self.turn
        self._context_resets += 1
        self.messages = copy.deepcopy(self._initial_messages)

        # Replace only the generated directory listing. Keep the original task,
        # public failures, edit restrictions and tool contract verbatim.
        def shorten(text):
            return re.sub(
                r"(?m)^(Repository files \(\d+ files, \d+ lines, \d+ bytes\):)\n"
                r"(?:(?:\[root\]|[^\n]+/|  [^\n]+ \(\d+L, \d+B\)|\.\.\. \(\d+ more files omitted;[^\n]*)(?=\n|\Z)\n?)+",
                r"\1 Use repo.list to reopen the directory listing.\n", text,
            )
        for msg in self.messages:
            if msg["role"] != "user":
                continue
            if isinstance(msg["content"], str):
                msg["content"] = shorten(msg["content"])
            else:
                for part in msg["content"]:
                    if part.get("type") == "text":
                        part["text"] = shorten(part["text"])

    def navigation_metrics(self):
        return {"context_resets": self._context_resets, "read_calls": self._read_calls,
                "read_observation_bytes": self._read_bytes, "read_files": sorted(self._read_files),
                "edited_files": sorted(self._edited_files)}

    def _workspace_digest(self):
        return repo_snapshot.snapshot(self._require_ws())

    def _test_tree_sha(self) -> str:
        return self._workspace_digest()

    def _checkpoint_identity(self):
        def binary(value):
            if isinstance(value, bytes):
                return {"binary_sha256": hashlib.sha256(value).hexdigest()}
            raise TypeError(type(value).__name__)
        row = json.dumps(self.row, sort_keys=True, default=binary).encode()
        return [hashlib.sha256(row).hexdigest(), self._initial_digest,
                self.max_turns, self.obs_role, self.repo_context, self.max_output_chars, self.max_read_lines]

    _CHECKPOINT_FIELDS = (
        "turn", "turn_scores", "_located_target", "_read_target", "_applied_valid_edit",
        "_best_test_score", "_last_test_score", "_last_test", "_anti_cheat_violated",
        "_anti_cheat_reason", "_saved_state", "_compacted_turn", "_context_resets", "_read_calls", "_read_bytes",
        "loop_detected", "_last_test_tree_sha", "_consecutive_unchanged_run_tests",
        "_reminded_missing_entry", "_reminded_run_test", "_tested_since_last_edit",
    )

    def save_checkpoint(self):
        if self.artifact_dir is None or self.done:
            raise ValueError("a live episode and artifact_dir are required")
        store = self.artifact_dir / "repo-checkpoints"
        data = {"identity": self._checkpoint_identity(),
                "tree": repo_snapshot.snapshot(self._require_ws(), store),
                "state": {key: getattr(self, key) for key in self._CHECKPOINT_FIELDS},
                "handover_events": self.handover_events,
                "read": sorted(self._read_files), "edited": sorted(self._edited_files),
                "messages": self.messages, "history": [asdict(step) for step in self.history]}
        return repo_snapshot.store_json(store, data)

    def restore_checkpoint(self, key):
        if self.artifact_dir is None or self.turn or self.done:
            raise ValueError("restore requires a fresh episode and artifact_dir")
        store = self.artifact_dir / "repo-checkpoints"
        data = repo_snapshot.load_json(store, key)
        if data["identity"] != self._checkpoint_identity():
            raise ValueError("checkpoint task, checkout or episode settings differ")
        staged = self._require_ws().parent / "restored"
        try:
            repo_snapshot.restore(staged, store, data["tree"])
        except Exception:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        self.workspace_dir = staged
        for field in self._CHECKPOINT_FIELDS:
            if field in data["state"]:
                setattr(self, field, data["state"][field])
        self._read_files = set(data["read"])
        self._edited_files = set(data["edited"])
        self.handover_events = data["handover_events"]
        self.messages = data["messages"]
        self.history = [LargeRepoStepResult(**step) for step in data["history"]]
        return self.messages

    def _workspace_state(self):
        state = {
            "state": self._saved_state,
            "workspace_sha256": self._workspace_digest(),
            "read_files": sorted(self._read_files)[:64],
            "read_count": len(self._read_files),
            "edited_files": sorted(self._edited_files)[:64],
            "edited_count": len(self._edited_files),
            "handover_count": int(getattr(self, "_context_resets", 0)),
            "last_public_test": self._last_test,
        }
        ws = self.workspace_dir
        if ws is not None:
            scratch_root = ws / "scratch"
            if scratch_root.is_dir():
                sfiles = [
                    {"path": f"scratch://{p.relative_to(scratch_root).as_posix()}", "bytes": p.stat().st_size}
                    for p in sorted(scratch_root.rglob("*"))
                    if p.is_file()
                ][:32]
                if sfiles:
                    state["scratch_files"] = sfiles
        return state

    def compact_for_budget(self):
        """Keep the original objective, durable work note and most recent tool exchange."""
        if self.turn == self._compacted_turn or len(self.messages) < len(self._initial_messages) + 2:
            return False
        state = self._workspace_state()
        observations = [step for step in self.history if step.is_tool_call and step.tool_name != "context.handover"]
        state["recent_observations"] = [
            {"turn": step.turn, "tool": step.tool_name,
             "result": _clip_text(step.observation_message["content"], limit)}
            for step, limit in zip(reversed(observations[-2:]), (4000, 1400))
            if step.observation_message
        ]
        self._start_window("budget")
        state["remaining_turns"] = self.max_turns - self.turn
        checkpoint = {"role": "user", "content": "Workspace checkpoint: " + json.dumps(state, ensure_ascii=False)}
        self.messages.append(checkpoint)
        return True

    def _tool_artifact_inspect(self, args: dict[str, Any]) -> dict[str, Any]:
        from tinker_multilang.artifact_handles import inspect_artifact

        ws = self._require_ws()
        raw_path = str(args.get("path") or args.get("file") or "").strip()
        if not raw_path:
            return {"ok": False, "error": "missing_required_arg:path"}
        try:
            resolved, rel = _safe_resolve_path(ws, raw_path)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        hidden = self.verifier.get("hidden_files") or {}
        if rel in hidden or not resolved.is_file():
            return {"ok": False, "error": f"access_denied_or_not_found:{rel}"}
        kind = str(args.get("kind") or "auto")
        try:
            summary = inspect_artifact(rel, kind=kind, workspace_root=ws)
            return {"ok": True, "artifact": summary}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}:{exc}"}

    def _tool_artifact_slice(self, args: dict[str, Any]) -> dict[str, Any]:
        from tinker_multilang.artifact_handles import slice_artifact

        ws = self._require_ws()
        raw_path = str(args.get("path") or args.get("file") or "").strip()
        if not raw_path:
            return {"ok": False, "error": "missing_required_arg:path"}
        try:
            resolved, rel = _safe_resolve_path(ws, raw_path)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        hidden = self.verifier.get("hidden_files") or {}
        if rel in hidden or not resolved.is_file():
            return {"ok": False, "error": f"access_denied_or_not_found:{rel}"}
        try:
            revision = _sha256_file(resolved)
            offset = int(args.get("offset", 0))
            cursor = args.get("cursor")
            if cursor is not None:
                if not isinstance(cursor, dict) or cursor.get("revision") != revision:
                    return {"ok": False, "error": "stale artifact cursor"}
                offset = cursor.get("offset")
                if type(offset) is not int or not 0 <= offset < resolved.stat().st_size:
                    return {"ok": False, "error": "invalid artifact cursor offset"}
            sl = slice_artifact(
                rel,
                offset=offset,
                length=int(args.get("length", 256)),
                encoding=str(args.get("encoding") or "hex"),
                workspace_root=ws,
            )
            sl["revision"] = revision
            if not sl["eof"]:
                sl["nextCursor"] = {"revision": revision, "offset": offset + sl["length"]}
            return {"ok": True, "slice": sl}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}:{exc}"}

    # ------------------------------------------------------------------
    # Step Loop
    # ------------------------------------------------------------------

    def step(
        self,
        assistant_text: str,
        *,
        thinking: str | None = None,
        truncated: bool = False,
        loop_detected: bool = False,
    ) -> LargeRepoStepResult:
        if self.done:
            raise RuntimeError("LargeRepoExecLoopEnv episode is already done")
        self.turn += 1
        if loop_detected:
            self.loop_detected = True
        self._append_assistant(assistant_text, thinking=thinking)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        wf_edits: list[dict[str, Any]] = []
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"
        if parse_err is None:
            wf_edits = parse_write_file_blocks(assistant_text)
            if parsed_call is None and wf_edits:
                parsed_call = ("repo.edit", {"edits": wf_edits})
                wf_edits = []

        rem = max(0, self.max_turns - self.turn)

        _txt_stripped = str(assistant_text or "").strip()
        if parse_err is None and parsed_call is None and truncated and rem > 0 and (
            not _txt_stripped or "<write_file" in _txt_stripped or "<tool_call" in _txt_stripped
        ):
            if "<write_file" in _txt_stripped:
                parse_err = (
                    "turn_truncated_mid_write_file: your `<write_file>` block hit the per-turn token limit "
                    "before closing `</write_file>`. Keep thinking brief (<300 tokens) and write compactly "
                    "(or split large outputs across separate `<write_file>` turns / use `repo.edit`)."
                )
            else:
                parse_err = (
                    "turn_truncated_before_tool_call: your previous turn hit the per-turn token limit "
                    "before closing `<tool_call>`. Keep thinking brief (do NOT draft full target "
                    'code or full `.ir.json` in thinking) and emit `<write_file path="dst://...">` '
                    "or `<tool_call>` directly."
                )

        if (
            parse_err is None
            and parsed_call is None
            and not _txt_stripped
            and not truncated
            and rem > 0
            and isinstance(thinking, str)
            and ("<tool_call" in thinking or "<write_file" in thinking)
        ):
            parse_err = (
                "tool_call_inside_thinking: you placed `<tool_call>` or `<write_file>` inside your thinking block "
                "instead of the visible response text. Emit `<tool_call>` or `<write_file>` OUTSIDE thinking "
                "using only allowed tools (repo.list, repo.read, repo.search, repo.edit, repo.run_test, scratch.mem)."
            )

        _req_targets = self._required_write_targets()
        if (
            parse_err is None
            and parsed_call is None
            and rem > 0
            and int(getattr(self, "_reminded_missing_entry", 0)) < 2
            and _req_targets
        ):
            _ws_dir = getattr(self, "workspace_dir", None)
            _looks_like_json_edits = _txt_stripped.startswith("{") and '"edits"' in _txt_stripped
            _missing_targets = (
                [t for t in _req_targets if not (_ws_dir / "dst" / t).is_file()]
                if _ws_dir is not None
                else []
            )
            if _ws_dir is not None and not _looks_like_json_edits and _missing_targets:
                _req_entry = _missing_targets[0]
                self._reminded_missing_entry = int(getattr(self, "_reminded_missing_entry", 0)) + 1
                _dst_root = _ws_dir / "dst"
                _existing = (
                    sorted(str(p.relative_to(_dst_root)) for p in _dst_root.rglob("*") if p.is_file())[:12]
                    if _dst_root.is_dir()
                    else []
                )
                _have_note = f" Existing files in dst/: {_existing}." if _existing else ""
                _final_note = (
                    " (FINAL TURN NEXT — auto-graded on turn limit!)"
                    if rem == 1
                    else " and run `repo.run_test` before submitting your final text response."
                )
                parse_err = (
                    f"missing_required_entry: dst://{_req_entry} does not exist yet in dst/.{_have_note} "
                    f'Write it first using `<write_file path="dst://{_req_entry}">...</write_file>` '
                    f"(or `repo.edit`){_final_note}"
                )

        if (
            parse_err is None
            and parsed_call is None
            and rem >= 2
            and not getattr(self, "_reminded_run_test", False)
            and isinstance(getattr(self, "target_contract", None), dict)
            and bool(getattr(self, "_applied_valid_edit", False))
            and not getattr(self, "_tested_since_last_edit", False)
        ):
            _looks_like_json_edits = _txt_stripped.startswith("{") and '"edits"' in _txt_stripped
            if not _looks_like_json_edits:
                self._reminded_run_test = True
                parse_err = (
                    "untested_edits_before_submit: you have not called `repo.run_test` since your latest edit "
                    f"({rem} turns remaining). Run `repo.run_test` with `{{}}` now to verify your changes on "
                    "the public cases before submitting your final text response."
                )

        if parse_err is not None:
            _parse_fail_sig = ("large_repo", _txt_stripped, parse_err)
            if _parse_fail_sig == self._last_failed_tool_sig:
                self._consecutive_identical_tool_errors += 1
            else:
                self._last_failed_tool_sig = _parse_fail_sig
                self._consecutive_identical_tool_errors = 1
            if self._consecutive_identical_tool_errors >= 2:
                self.loop_detected = True
            payload = {
                "ok": False,
                "error": parse_err,
                "remaining_turns": rem,
            }
            if self.loop_detected:
                payload["loop_warning"] = (
                    "Repeated identical tool failure detected across consecutive turns. "
                    "Stop repeating the same failing call and emit a valid fix or submission."
                )
            obs = {"role": self.obs_role, "name": "large_repo", "content": json.dumps(payload, ensure_ascii=False)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            self.turn_scores.append(0.0)
            if (
                self.done
                and bool(getattr(self, "AUTO_GRADE_ON_TURN_LIMIT", False))
                and bool(getattr(self, "_applied_valid_edit", False))
            ):
                self.submitted_final = True
                verdict = self._run_final_verification("")
                final_passed = bool(verdict.get("passed", False))
                final_score = float(verdict.get("score", 1.0 if final_passed else 0.0))
                self.final_passed = final_passed
                self.turn_scores[-1] = final_score
                metrics = {
                    **verdict,
                    "passed": final_passed,
                    "final_passed": final_passed,
                    "submitted_final": True,
                    "auto_graded_on_turn_limit": True,
                    "score": final_score,
                    "turn_scores": list(self.turn_scores),
                    "parse_error": parse_err,
                    "remaining_turns": 0,
                    "loop_detected": self.loop_detected,
                }
                res = LargeRepoStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=True,
                    passed=final_passed,
                    reward=final_score,
                    tool_name="large_repo",
                    tool_result=payload,
                    metrics=metrics,
                    observation_message=obs,
                )
                self.history.append(res)
                return res
            res = LargeRepoStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name="large_repo",
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": 0.0,
                    "turn_scores": list(self.turn_scores),
                    "reason": parse_err,
                    "loop_detected": self.loop_detected,
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            name, args = parsed_call
            if name == "code.load":
                # Ergonomic alias: Bridge's `code.load` maps cleanly to `repo.read`
                if isinstance(args, dict) and "requests" not in args and isinstance(args.get("arguments"), list):
                    args = {"requests": args["arguments"]}
                name = "repo.read"
            _wf_applied_files: list[str] = []
            _wf_error_payload: dict[str, Any] | None = None
            if wf_edits and not self.direct_exec_mode:
                if self.disable_repo_edit:
                    _wf_error_payload = {"ok": False, "error": "repo.edit_disabled"}
                else:
                    _wf_res = self._tool_edit({"edits": wf_edits})
                    if not _wf_res.get("ok"):
                        _wf_error_payload = _wf_res
                    else:
                        _wf_applied_files = list(_wf_res.get("edited_files") or [])
                        self._read_only_turns_since_edit = 0
                        self._serial_single_reads = 0
            _read_only_ops = ("repo.list", "repo.read", "repo.search", "repo.atlas", "repo.build_graph", "artifact.inspect", "artifact.slice")
            _ro_count = int(getattr(self, "_read_only_turns_since_edit", 0))
            _max_ro_budget = max(10, min(20, self.max_turns // 2))
            _block_read = (
                not self.direct_exec_mode
                and not self.disable_repo_edit
                and name in _read_only_ops
                and not getattr(self, "_applied_valid_edit", False)
                and self.max_turns >= 10
                and (_ro_count >= _max_ro_budget or (rem <= 4 and _ro_count >= 4))
            )
            if _wf_error_payload is not None:
                payload = _wf_error_payload
            elif self.direct_exec_mode and name in ("repo.edit", "repo.run_test"):
                payload = {
                    "ok": False,
                    "error": f"{name}_disabled_in_direct_exec_mode",
                    "allowed_tools": ["repo.list", "repo.search", "repo.read", "context.handover"],
                }
            elif name == "repo.edit" and self.disable_repo_edit:
                allowed = [
                    t
                    for t in ALLOWED_LARGE_REPO_TOOLS
                    if not (t == "repo.edit" and self.disable_repo_edit)
                    and not (t == "repo.run_test" and self.disable_run_test)
                ]
                payload = {
                    "ok": False,
                    "error": "repo.edit_disabled",
                    "allowed_tools": allowed,
                }
            elif name == "repo.run_test" and self.disable_run_test:
                allowed = [
                    t
                    for t in ALLOWED_LARGE_REPO_TOOLS
                    if not (t == "repo.edit" and self.disable_repo_edit)
                    and not (t == "repo.run_test" and self.disable_run_test)
                ]
                payload = {
                    "ok": False,
                    "error": "repo.run_test_disabled",
                    "allowed_tools": allowed,
                }
            elif _block_read:
                _req_targets = self._required_write_targets()
                _req_entry = ""
                if _req_targets:
                    _req_entry = (
                        " (required target: "
                        + ", ".join(f"`dst://{t}`" for t in _req_targets[:3])
                        + ")"
                    )
                payload = {
                    "ok": False,
                    "error": "read_budget_exceeded_write_now",
                    "message": (
                        f"You have spent {_ro_count} read-only turns with 0 edits written and only {rem} turns remaining. "
                        f"Further read-only calls are blocked until you write your implementation{_req_entry} "
                        "using `<write_file>` or `repo.edit` and run `repo.run_test`."
                    ),
                }
            elif name == "repo.list":
                payload = self._tool_list(args)
            elif name == "repo.search":
                payload = self._tool_search(args)
            elif name == "repo.atlas":
                payload = self._tool_atlas(args)
            elif name == "repo.build_graph":
                payload = self._tool_build_graph(args)
            elif name == "repo.read":
                payload = self._tool_read(args)
            elif name == "repo.edit":
                payload = self._tool_edit(args)
            elif name == "repo.run_test":
                payload = self._tool_run_test(args)
            elif name == "context.handover":
                payload = self._handover(args)
            elif name == "artifact.inspect":
                payload = self._tool_artifact_inspect(args)
            elif name == "artifact.slice":
                payload = self._tool_artifact_slice(args)
            elif name == "scratch.mem":
                payload = self._tool_scratch_mem(args)
            else:
                payload = {
                    "ok": False,
                    "error": f"unknown_tool:{name}",
                    "allowed_tools": list(ALLOWED_LARGE_REPO_TOOLS),
                }
            if _wf_applied_files and isinstance(payload, dict):
                payload["write_file_applied"] = _wf_applied_files

            _err_str = payload.get("error") if isinstance(payload, dict) else None
            if not payload.get("ok", False) and isinstance(_err_str, str) and _err_str:
                _args_json = json.dumps(args, sort_keys=True, ensure_ascii=False)
                _fail_sig = (name, _args_json, _err_str)
                if _fail_sig == self._last_failed_tool_sig:
                    self._consecutive_identical_tool_errors += 1
                else:
                    self._last_failed_tool_sig = _fail_sig
                    self._consecutive_identical_tool_errors = 1
                if self._consecutive_identical_tool_errors >= 2:
                    self.loop_detected = True
            else:
                self._last_failed_tool_sig = None
                self._consecutive_identical_tool_errors = 0

            if name in ("repo.read", "artifact.slice") and payload.get("ok"):
                self._read_calls += 1
                self._read_bytes += len(json.dumps(payload, ensure_ascii=False).encode())
            if name in _read_only_ops and not _block_read:
                sig = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                seen_set = getattr(self, "_seen_read_calls", None)
                if seen_set is not None:
                    if sig in seen_set:
                        payload["duplicate_call_warning"] = (
                            f"You already ran this exact `{name}` call earlier in this episode. "
                            "Do not repeat read-only calls—proceed directly to writing edits or running tests."
                        )
                    else:
                        seen_set.add(sig)
                self._read_only_turns_since_edit = int(getattr(self, "_read_only_turns_since_edit", 0)) + 1
                if name == "repo.read" and not (isinstance(args, dict) and isinstance(args.get("requests"), list) and len(args.get("requests")) > 1):
                    self._serial_single_reads = int(getattr(self, "_serial_single_reads", 0)) + 1
                    total_files = int((self.tree_meta or {}).get("total_files", 0))
                    if self._serial_single_reads >= 3 and total_files >= 8:
                        payload["batch_read_tip"] = (
                            f"You issued {self._serial_single_reads} single-file `repo.read` calls in a row "
                            f"in a {total_files}-file repo. Batch up to 12 reads in one turn using "
                            '`repo.read {"requests": [{"path": "...", "mode": "file"}, ...]}` to save turns.'
                        )
                elif name == "repo.read":
                    self._serial_single_reads = 0
            elif name in ("repo.edit", "repo.run_test"):
                self._serial_single_reads = 0
                if name == "repo.edit":
                    self._read_only_turns_since_edit = 0
            payload["remaining_turns"] = rem
            if loop_detected or self.loop_detected:
                payload["loop_warning"] = (
                    "Repetition loop detected in your previous reasoning or tool calls. Stop repeating identical actions, "
                    "keep thinking under 250 tokens, and execute the next concrete edit, test, or final submission."
                )
            if self.direct_exec_mode:
                if rem == 1:
                    payload["hint"] = (
                        "FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit ONLY your final "
                        "JSON object matching the output envelope schema."
                    )
            elif name == "repo.run_test" and payload.get("passed"):
                payload["hint"] = (
                    "PUBLIC TESTS PASSED! Submit a concise final text response now (NO `<tool_call>`) "
                    "to publish and run private verification."
                )
            elif rem == 1:
                _req_targets = self._required_write_targets()
                _ws_dir = getattr(self, "workspace_dir", None)
                _missing_targets = (
                    [t for t in _req_targets if not (_ws_dir / "dst" / t).is_file()]
                    if (_req_targets and _ws_dir is not None)
                    else []
                )
                _primary_target = _missing_targets[0] if _missing_targets else (_req_targets[0] if _req_targets else None)
                _missing_req_entry = bool(_missing_targets)
                _no_transform_edit = bool(
                    _primary_target
                    and bool(getattr(self, "AUTO_GRADE_ON_TURN_LIMIT", False))
                    and not getattr(self, "_applied_valid_edit", False)
                )
                if _missing_req_entry or _no_transform_edit:
                    _status_msg = "is STILL MISSING" if _missing_req_entry else "has NOT been edited yet"
                    payload["hint"] = (
                        f'FINAL TURN NEXT and dst://{_primary_target} {_status_msg} — emit '
                        f'<write_file path="dst://{_primary_target}">...</write_file> NOW (auto-graded on turn limit)!'
                    )
                else:
                    payload["hint"] = (
                        "FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit a concise final "
                        "text response now so your workspace is verified—ending on a tool call fails."
                    )
            elif rem == 2 and not getattr(self, "_applied_valid_edit", False):
                payload["hint"] = (
                    "2 turns remaining and 0 edits written yet: write your implementation NOW "
                    "(using `<write_file>` or `repo.edit`) and run tests before turns expire."
                )
            elif rem == 2:
                payload["hint"] = (
                    "2 turns remaining: finish edits/testing now and reserve your last turn for a "
                    "final text submission (NO `<tool_call>`)."
                )
            elif rem in (3, 4) and not getattr(self, "_applied_valid_edit", False):
                payload["hint"] = (
                    f"{rem} turns remaining and 0 edits written yet: batch any remaining reads "
                    "in parallel and write your implementation now (using `<write_file>` or `repo.edit`) "
                    "so you have turns left to run tests and fix errors."
                )
            elif (
                int(getattr(self, "_read_only_turns_since_edit", 0)) >= 5
                and not getattr(self, "_applied_valid_edit", False)
            ):
                payload["hint"] = (
                    f"You have spent {self._read_only_turns_since_edit} consecutive read-only turns with "
                    f"0 edits written yet ({rem} turns remaining). Batch any remaining reads in parallel and "
                    "write your initial implementation now (using `<write_file>` or `repo.edit`) so you can test and iterate."
                )
            turn_score = self._compute_tool_turn_score(name, payload)
            self.turn_scores.append(turn_score)

            obs = {"role": self.obs_role, "name": name, "content": json.dumps(payload, ensure_ascii=False)}
            if name == "context.handover" and payload["ok"]:
                obs["role"] = "user"
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns

            if (
                self.done
                and bool(getattr(self, "AUTO_GRADE_ON_TURN_LIMIT", False))
                and bool(getattr(self, "_applied_valid_edit", False))
            ):
                # Auto-grade materialized dst:// artifacts on turn-budget expiry so valid
                # implementations are never discarded solely for ending on a tool call.
                self.submitted_final = True
                verdict = self._run_final_verification("")
                final_passed = bool(verdict.get("passed", False))
                final_score = float(verdict.get("score", 1.0 if final_passed else 0.0))
                self.final_passed = final_passed
                self.turn_scores[-1] = final_score
                metrics = {
                    **verdict,
                    "passed": final_passed,
                    "final_passed": final_passed,
                    "submitted_final": True,
                    "auto_graded_on_turn_limit": True,
                    "score": final_score,
                    "turn_scores": list(self.turn_scores),
                    "tool_ok": bool(payload.get("ok", False)),
                    "remaining_turns": 0,
                    "loop_detected": self.loop_detected,
                }
                res = LargeRepoStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=True,
                    passed=final_passed,
                    reward=final_score,
                    tool_name=name,
                    tool_result=payload,
                    metrics=metrics,
                    observation_message=obs,
                )
                self.history.append(res)
                return res

            # Strict final-submission rule: ending on `<tool_call>` NEVER counts as passed!
            res = LargeRepoStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name=name,
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": turn_score,
                    "turn_scores": list(self.turn_scores),
                    "tool_ok": bool(payload.get("ok", False)),
                    "remaining_turns": rem,
                    "loop_detected": self.loop_detected,
                },
                observation_message=obs,
            )
            self.history.append(res)
            if name == "context.handover" and payload["ok"] and self.artifact_dir is not None and not self.done:
                try:
                    payload["checkpoint"] = self.save_checkpoint()
                except (OSError, ValueError) as exc:
                    payload["checkpoint_error"] = str(exc)
                obs["content"] = json.dumps(payload, ensure_ascii=False)
            return res

        # Final non-`<tool_call>` submission -> run authoritative verifier and close episode
        self.submitted_final = True
        ver = self._run_final_verification(assistant_text)
        passed = bool(ver.get("passed"))
        final_score = float(ver.get("score", 1.0 if passed else 0.0))
        self.final_passed = passed
        self.done = True
        self.turn_scores.append(final_score)
        ver["turn_scores"] = list(self.turn_scores)
        ver["loop_detected"] = self.loop_detected

        res = LargeRepoStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=passed,
            reward=final_score,
            metrics=ver,
        )
        self.history.append(res)
        return res


__all__ = [
    "ALLOWED_LARGE_REPO_TOOLS",
    "LARGE_REPO_EXEC_LOOP_KINDS",
    "LargeRepoExecLoopEnv",
    "LargeRepoStepResult",
    "TOOL_CALL_CLOSE",
    "TOOL_CALL_OPEN",
    "build_compact_repo_tree",
    "format_large_repo_contract",
    "format_tool_call",
    "parse_tool_call",
]
