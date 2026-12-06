"""Shared real-OSS helpers, compact workspace packaging, live env verification, and compliance guards."""
from __future__ import annotations

import base64
import copy
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "runs/factory-oss-scale-v1"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536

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
    ".rs", ".go", ".wat", ".py", ".js", ".mjs", ".cjs", ".ts",
})

SKIP_PACK_DIRS = frozenset({
    ".git", ".github", ".gitlab", ".hg", ".svn",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox",
    "node_modules", ".npm", ".yarn", ".pnpm-store",
    "target", "build", "dist", "out", "_build", "cmake-build-debug", "cmake-build-release",
    ".venv", "venv", "env", ".eggs", "site-packages",
    ".idea", ".vscode", "coverage", "htmlcov", ".nyc_output",
})

SKIP_BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tiff", ".svg",
    ".mp4", ".mp3", ".wav", ".ogg", ".webm", ".avi", ".mov",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".whl", ".jar",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".so", ".dylib", ".dll", ".exe", ".o", ".a", ".pyc", ".pyo",
})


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


def normalize_repo_url(url: str) -> str:
    s = str(url or "").strip().lower()
    s = re.sub(r"^(?:git\+)?https?://", "", s)
    s = re.sub(r"^git@([^:]+):", r"\1/", s)
    s = re.sub(r"\.git$", "", s)
    s = s.rstrip("/")
    if s and "/" in s and not s.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
        if re.match(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", s):
            s = "github.com/" + s
    return s


def world_digest(files: dict[str, bytes] | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="fos_world_") as td:
        root = Path(td)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


EMPTY_WORLD_SHA256 = world_digest({})


def detect_strict_permissive_license(repo_dir: Path) -> str | None:
    """Detect strictly permissive SPDX license from upstream repository files."""
    # Check standard license files first; reject copyleft explicitly
    copyleft_markers = (
        "gnu general public license",
        "gnu lesser general public license",
        "gnu affero general public license",
        "mozilla public license",
        "eclipse public license",
        "common development and distribution license",
    )
    candidates = (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENSE-MIT", "LICENSE-APACHE",
        "COPYING", "COPYING.txt", "LICENCE", "LICENCE.txt", "LICENCE.md",
        "License.txt", "license.txt", "license.md", "UNLICENSE", "UNLICENSE.txt",
        "package.json", "pyproject.toml", "Cargo.toml", "README.md", "README",
    )
    for name in candidates:
        p = repo_dir / name
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")[:16000]
        except OSError:
            continue
        low = txt.lower()
        if name in ("package.json", "pyproject.toml", "Cargo.toml"):
            if name == "package.json":
                try:
                    pl = str(json.loads(txt).get("license") or "").strip()
                    if pl in STRICT_PERMISSIVE_LICENSES:
                        return pl
                    if pl.upper() == "APACHE 2.0":
                        return "Apache-2.0"
                except Exception:
                    pass
            elif name == "Cargo.toml":
                m = re.search(r'(?m)^\s*license\s*=\s*"([^"]+)"', txt)
                if m:
                    spdx = m.group(1).strip()
                    if spdx in STRICT_PERMISSIVE_LICENSES:
                        return spdx
                    # Dual MIT OR Apache-2.0
                    parts = [x.strip() for x in re.split(r"\s+OR\s+|/", spdx)]
                    for pt in parts:
                        if pt in STRICT_PERMISSIVE_LICENSES:
                            return pt
            elif name == "pyproject.toml":
                m = re.search(r'(?m)^\s*license\s*=\s*(?:\{\s*text\s*=\s*)?"([^"]+)"', txt)
                if m and m.group(1).strip() in STRICT_PERMISSIVE_LICENSES:
                    return m.group(1).strip()
            continue

        # Never misclassify copyleft files
        if any(cm in low for cm in copyleft_markers) and name not in ("README.md", "README"):
            return None

        if "the unlicense" in low or "unlicense.org" in low or "this is free and unencumbered software released into the public domain" in low:
            return "Unlicense"
        if "creative commons zero" in low or "cc0 1.0" in low:
            return "CC0-1.0"
        if "zlib license" in low or ("this software is provided 'as-is'" in low and "altered source versions must be plainly marked" in low):
            return "Zlib"
        if "apache license" in low and "version 2.0" in low:
            return "Apache-2.0"
        if "permission to use, copy, modify, and/or distribute this software" in low:
            return "ISC"
        if "permission is hereby granted, free of charge" in low:
            return "MIT"
        if "redistribution and use in source and binary forms" in low:
            if "neither the name of" in low or "nor the names of its contributors" in low:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
    return None


def find_license_text(repo_dir: Path) -> str | None:
    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENSE-MIT", "LICENSE-APACHE",
        "COPYING", "COPYING.txt", "LICENCE", "LICENCE.txt", "LICENCE.md",
        "License.txt", "license.txt", "UNLICENSE", "UNLICENSE.txt",
    ):
        p = repo_dir / name
        if p.is_file():
            try:
                return p.read_text(encoding="utf-8", errors="replace")[:12000]
            except OSError:
                continue
    for name in ("README.md", "README.rst", "README.txt", "README"):
        p = repo_dir / name
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if any(k in txt.lower() for k in ("license", "public domain", "unlicense", "mit", "bsd", "apache", "zlib", "isc")):
                return txt[:6000]
    return None


def clone_oss_repo(
    slug: str,
    dest: Path,
    *,
    depth: int = 80,
    timeout_s: int = 45,
) -> tuple[Path, dict[str, str]]:
    """Clone a GitHub repo cleanly into `dest` with strict timeout and verify permissive license."""
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    git_url = f"https://github.com/{slug}.git"
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/true",
        "OMP_NUM_THREADS": "1",
    }
    cmd = ["git", "clone", "--quiet", "--no-tags", "--depth", str(depth), git_url, str(dest)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"git clone failed ({slug}): {proc.stderr[-300:]}")

    resolved_sha = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        text=True,
        timeout=10,
    ).strip()
    lic = detect_strict_permissive_license(dest)
    if lic not in STRICT_PERMISSIVE_LICENSES:
        raise RuntimeError(f"non_permissive_license:{slug}:{lic!r}")

    prov = {
        "repo": f"https://github.com/{slug}",
        "slug": slug,
        "revision": resolved_sha,
        "license": lic,
    }
    return dest, prov


def text_has_bug_comment(raw: bytes) -> bool:
    if b"\x00" in raw[:4096]:
        return False
    txt = raw.decode("utf-8", errors="ignore")
    return bool(BUG_COMMENT_RE.search(txt))


def dir_has_bug_comments(src_dir: Path, skip_dirs: frozenset[str] = SKIP_PACK_DIRS) -> bool:
    for root, dirs, filenames in os.walk(src_dir, followlinks=False):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fn in filenames:
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            try:
                if p.stat().st_size > 2 * 1024 * 1024:
                    continue
                if text_has_bug_comment(p.read_bytes()):
                    return True
            except OSError:
                continue
    return False


def write_workspace_tar_gz(
    task_id: str,
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    *,
    out_dir: Path,
    check_bug_comments: bool = True,
) -> tuple[str, str, int, int]:
    """Pack a workspace dict into a deterministic .tar.gz under out_dir/workspaces/.
    Returns (rel_path, sha256, file_count, total_bytes).
    """
    ws_dir = out_dir / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = ws_dir / safe_name

    prepared: list[tuple[str, bytes, int]] = []
    total_bytes = 0
    for rel in sorted(files):
        val = files[rel]
        mode = 0o644
        if isinstance(val, tuple):
            val, mode = val[0], int(val[1])
        raw = bytes(val) if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
        if check_bug_comments and text_has_bug_comment(raw):
            raise RuntimeError(f"bug_comment_detected:{rel}")
        prepared.append((rel, raw, mode))
        total_bytes += len(raw)

    tmp_tar = tar_path.with_suffix(".gz.tmp")
    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
        for rel, raw, mode in prepared:
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = mode
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
    tmp_tar.replace(tar_path)
    rel_out = tar_path.relative_to(REPO_ROOT).as_posix()
    return rel_out, sha256_file(tar_path), len(prepared), total_bytes


def pack_directory_to_tar_gz(
    task_id: str,
    src_dir: Path,
    *,
    out_dir: Path,
    skip_dirs: frozenset[str] = SKIP_PACK_DIRS,
    max_file_bytes: int = 1 * 1024 * 1024,
    max_total_bytes: int = 6 * 1024 * 1024,
    skip_binary_media: bool = True,
) -> tuple[str, str, int, int]:
    """Pack a directory tree cleanly into a compact deterministic .tar.gz with 0 BUG-comment guard."""
    ws_dir = out_dir / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = ws_dir / safe_name

    entries: list[tuple[str, Path]] = []
    total_bytes = 0
    for root, dirs, filenames in os.walk(src_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for fn in sorted(filenames):
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            if skip_binary_media and p.suffix.lower() in SKIP_BINARY_EXTS:
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz > max_file_bytes:
                continue
            if total_bytes + sz > max_total_bytes:
                raise RuntimeError(f"workspace_too_large:>{max_total_bytes}")
            rel = p.relative_to(src_dir).as_posix()
            entries.append((rel, p))
            total_bytes += sz

    tmp_tar = tar_path.with_suffix(".gz.tmp")
    file_count = 0
    written_bytes = 0
    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
        for rel, p in entries:
            raw = p.read_bytes()
            if text_has_bug_comment(raw):
                tmp_tar.unlink(missing_ok=True)
                raise RuntimeError(f"bug_comment_detected:{rel}")
            st_mode = p.stat().st_mode & 0o777
            mode = 0o755 if (st_mode & 0o111) else 0o644
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = mode
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
            file_count += 1
            written_bytes += len(raw)
    tmp_tar.replace(tar_path)
    return tar_path.relative_to(REPO_ROOT).as_posix(), sha256_file(tar_path), file_count, written_bytes


def format_compact_tool_call(name: str, args: dict[str, Any]) -> str:
    body = json.dumps({"name": name, "arguments": args}, separators=(",", ":"), ensure_ascii=False)
    return f"<tool_call>\n{body}\n</tool_call>"


def format_write_files(files: dict[str, str], *, preamble: str = "") -> str:
    blocks: list[str] = []
    if preamble.strip():
        blocks.append(preamble.strip())
    for path, content in files.items():
        body = content if content.endswith("\n") else content + "\n"
        blocks.append(f'<write_file path="{path}">\n{body}</write_file>')
    return "\n\n".join(blocks)


def compute_minimal_replace_ops(rel_path: str, old_text: str, new_text: str) -> list[dict[str, Any]]:
    """Convert diff between old_text and new_text into unambiguous `repo.edit` replace operations."""
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    ops: list[dict[str, Any]] = []
    for group in sm.get_grouped_opcodes(n=3):
        i1 = group[0][1]
        i2 = group[-1][2]
        j1 = group[0][3]
        j2 = group[-1][4]
        old_chunk = "".join(old_lines[i1:i2])
        new_chunk = "".join(new_lines[j1:j2])
        # Expand context until old_chunk is unique in old_text
        while old_chunk and old_text.count(old_chunk) > 1 and (i1 > 0 or i2 < len(old_lines)):
            if i1 > 0:
                i1 -= 1
                j1 -= 1
            if i2 < len(old_lines):
                i2 += 1
                j2 += 1
            old_chunk = "".join(old_lines[i1:i2])
            new_chunk = "".join(new_lines[j1:j2])
        if not old_chunk or old_text.count(old_chunk) != 1:
            return [{"path": rel_path, "content": new_text}]
        ops.append({"path": rel_path, "old": old_chunk, "new": new_chunk})
    if not ops:
        return [{"path": rel_path, "content": new_text}]
    return ops


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        nm: dict[str, Any] = {"role": role, "content": m["content"]}
        if role == "tool" and m.get("name"):
            nm["name"] = m["name"]
        cleaned.append(nm)
    return cleaned


def assistant_has_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        texts: list[str] = []
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    if part.get("thinking"):
                        texts.append(str(part["thinking"]))
                    if part.get("text"):
                        texts.append(str(part["text"]))
        for t in texts:
            if t and bool(detect_repetition_loop(t).get("is_loop")):
                return True
    return False


def _step_from_spec(env: Any, step_spec: dict[str, Any], task_id: str, idx: int) -> tuple[Any, bool]:
    thinking = str(step_spec.get("thinking") or "").strip() or None
    if "submit" in step_spec:
        return env.step(str(step_spec["submit"]), thinking=thinking), True
    if "write_files" in step_spec:
        wf_text = format_write_files(step_spec["write_files"], preamble=str(step_spec.get("preamble") or ""))
        res = env.step(wf_text, thinking=thinking)
        tr = res.tool_result or {}
        if not tr.get("ok") and not step_spec.get("allow_fail"):
            raise RuntimeError(f"{task_id}: step {idx} (<write_file>) failed: {json.dumps(tr, ensure_ascii=False)[:400]}")
        return res, False
    tool_name = str(step_spec["tool"])
    tool_args = step_spec.get("args") or {}
    tc = format_compact_tool_call(tool_name, tool_args)
    res = env.step(tc, thinking=thinking)
    tr = res.tool_result or {}
    if tool_name not in ("repo.run_test", "repo.run_self_test") and not tr.get("ok") and not step_spec.get("allow_fail"):
        raise RuntimeError(f"{task_id}: step {idx} ({tool_name}) failed: {json.dumps(tr, ensure_ascii=False)[:400]}")
    return res, False


def run_env_episode(
    env_cls: type,
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    store: Path | None = None,
    expect_pass: bool = True,
    max_turns: int = 30,
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run LargeRepoExecLoopEnv or NoCrutchTransformEnv LIVE inside Bubblewrap."""
    with tempfile.TemporaryDirectory(prefix="fos_env_") as td:
        kw: dict[str, Any] = {
            "artifact_dir": Path(td),
            "max_turns": max_turns,
            "obs_role": "tool",
            **(env_kwargs or {}),
        }
        if store is not None and issubclass(env_cls, TransformRepoEnv):
            kw["repo_store"] = store
        with env_cls(row, **kw) as env:
            env.reset()
            initial_prompt = str(env.messages[0]["content"]) if env.messages else ""
            final_res = None
            last_test_res = None
            for idx, step_spec in enumerate(plan_steps, 1):
                res, is_final = _step_from_spec(env, step_spec, row["id"], idx)
                if res.tool_name in ("repo.run_test", "repo.run_self_test"):
                    last_test_res = res.tool_result
                if is_final:
                    final_res = res
                    break
            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan_steps missing final submit")
            passed = bool(final_res.passed)
            if expect_pass and not passed:
                raise RuntimeError(
                    f"{row['id']}: expected PASS got FAIL (reason={final_res.metrics.get('reason')}, "
                    f"metrics={json.dumps(final_res.metrics, default=str)[:450]})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED")

            segments: list[list[dict[str, Any]]] = []
            for ho in getattr(env, "handover_events", []):
                segments.append(_clean_messages(copy.deepcopy(ho["pre_handover_messages"])))
            segments.append(_clean_messages(copy.deepcopy(env.messages)))
            loops = 1 if any(assistant_has_loop(seg) for seg in segments) else 0

            tel: dict[str, Any] = {}
            if hasattr(env, "self_verify_telemetry"):
                tel.update(env.self_verify_telemetry())
            if hasattr(env, "navigation_metrics"):
                for k, v in env.navigation_metrics().items():
                    tel.setdefault(k, v)
            tel["total_turns"] = int(env.turn)
            tel["handover_count"] = int(getattr(env, "_context_resets", 0))

            return {
                "passed": passed,
                "score": float(final_res.reward),
                "reason": final_res.metrics.get("reason"),
                "metrics": final_res.metrics,
                "last_test": last_test_res,
                "telemetry": tel,
                "segments": segments,
                "loops": loops,
                "initial_prompt": initial_prompt,
            }


def verify_stripped_binary_workspace(tar_rel_path: str) -> dict[str, Any]:
    """Verify ZERO source code files in src:// and confirm ELF/WASM stripped via `file`/`nm`/`wasm-objdump`."""
    tar_path = REPO_ROOT / tar_rel_path
    source_files: list[str] = []
    bin_receipts: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="fos_strip_chk_") as td:
        root = Path(td)
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                ext = Path(m.name).suffix.lower()
                if ext in SOURCE_CODE_EXTS:
                    source_files.append(m.name)
                if m.name.startswith("bin/"):
                    out_p = root / m.name
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    f = tf.extractfile(m)
                    if f is not None:
                        out_p.write_bytes(f.read())
                        out_p.chmod(0o755)
                        f_out = subprocess.check_output(["file", str(out_p)], text=True).strip()
                        if out_p.suffix == ".wasm" or "WebAssembly" in f_out:
                            wo = subprocess.check_output(["wasm-objdump", "-h", str(out_p)], text=True)
                            has_name_sec = any('Custom' in ln and '"name"' in ln for ln in wo.splitlines())
                            bin_receipts.append({
                                "path": m.name,
                                "kind": "wasm",
                                "bytes": out_p.stat().st_size,
                                "file_output": f_out.split(":", 1)[-1].strip(),
                                "stripped_confirmed": not has_name_sec,
                            })
                        else:
                            nm_proc = subprocess.run(["nm", str(out_p)], capture_output=True, text=True)
                            nm_combined = (nm_proc.stdout + nm_proc.stderr).strip()
                            is_stripped = ("stripped" in f_out and "not stripped" not in f_out) and (
                                "no symbols" in nm_combined.lower() or nm_proc.returncode != 0
                            )
                            bin_receipts.append({
                                "path": m.name,
                                "kind": "elf",
                                "bytes": out_p.stat().st_size,
                                "file_output": f_out.split(":", 1)[-1].strip(),
                                "nm_output": nm_combined[:200],
                                "stripped_confirmed": is_stripped,
                            })
    passed = (len(source_files) == 0) and bool(bin_receipts) and all(b["stripped_confirmed"] for b in bin_receipts)
    return {
        "passed": passed,
        "source_files_found": source_files,
        "binaries": bin_receipts,
    }


def audit_no_bug_comments(tar_rel_paths: list[str]) -> dict[str, Any]:
    """Scan every file in the given workspace tar.gz archives for forbidden BUG comments."""
    matches: list[str] = []
    archives_checked = 0
    files_checked = 0
    for rel in sorted(set(tar_rel_paths)):
        tf_path = REPO_ROOT / rel
        if not tf_path.is_file():
            continue
        archives_checked += 1
        with tarfile.open(tf_path, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or m.size > 4 * 1024 * 1024:
                    continue
                files_checked += 1
                f = tf.extractfile(m)
                if f is None:
                    continue
                raw = f.read()
                if text_has_bug_comment(raw):
                    matches.append(f"{tf_path.name}:{m.name}")
    return {
        "passed": len(matches) == 0,
        "archives_checked": archives_checked,
        "files_checked": files_checked,
        "bug_comment_matches": len(matches),
        "match_examples": matches[:20],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        for r in rows:
            fh.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    tmp.replace(path)
    return sha256_file(path)
