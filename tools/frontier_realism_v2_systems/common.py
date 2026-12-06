"""Shared real-OSS cloning, parallel fault-tolerant execution, live verification, and 4-axis audit utilities for Frontier Realism v2 Systems."""
from __future__ import annotations

import base64
import concurrent.futures
import copy
import difflib
import hashlib
import importlib.util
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
import threading
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.causal_concurrency_grader import (  # noqa: E402
    build_causal_concurrency_dag,
    grade_concurrent_trace,
)
from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv  # noqa: E402
from tinker_multimodal.no_crutch_env import NoCrutchTransformEnv  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402
from wave54_common import detect_permissive_license  # noqa: E402

OUT_DIR = REPO_ROOT / "runs/frontier-realism-v2-systems"
WORKSPACES_DIR = OUT_DIR / "workspaces"
CACHE_DIR = OUT_DIR / "_repo_cache"
DISCOVERY_DIR = OUT_DIR / "_discovery"
STAGE_DIR = OUT_DIR / "_stage_cache"
LOCAL_TMP_DIR = OUT_DIR / "_tmp"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
LINEAGE = "frontier_realism_v2_systems"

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
    ".rs", ".go", ".wat", ".py", ".js", ".mjs", ".cjs", ".ts", ".rb",
})

_CLONE_LOCKS: dict[str, threading.Lock] = {}
_CLONE_LOCKS_GUARD = threading.Lock()


def _get_clone_lock(slug: str) -> threading.Lock:
    with _CLONE_LOCKS_GUARD:
        lk = _CLONE_LOCKS.get(slug)
        if lk is None:
            lk = threading.Lock()
            _CLONE_LOCKS[slug] = lk
        return lk


def make_tempdir(prefix: str = "fr2_") -> tempfile.TemporaryDirectory[str]:
    LOCAL_TMP_DIR.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(LOCAL_TMP_DIR))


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
    s = re.sub(r"\.git$", "", s)
    s = s.rstrip("/")
    if s and "/" in s and not s.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
        if re.match(r"^[a-z0-9_.-]+/[a-z0-9_.-]+$", s):
            s = "github.com/" + s
    return s


def world_digest(files: dict[str, bytes] | None = None) -> str:
    with make_tempdir("fr2_world_") as td:
        root = Path(td)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


EMPTY_WORLD_SHA256 = world_digest({})


def has_bug_comment(data: bytes | str) -> bool:
    if isinstance(data, (bytes, bytearray)):
        if b"\x00" in data[:4096]:
            return False
        txt = data.decode("utf-8", errors="ignore")
    else:
        txt = str(data)
    return bool(BUG_COMMENT_RE.search(txt))


def files_have_bug_comment(files: dict[str, bytes | str | tuple[bytes | str, int]]) -> bool:
    for val in files.values():
        raw = val[0] if isinstance(val, tuple) else val
        if has_bug_comment(raw):
            return True
    return False


def detect_strict_license(repo_dir: Path) -> str | None:
    lic = detect_permissive_license(repo_dir)
    if lic in STRICT_PERMISSIVE_LICENSES:
        return lic
    # Case-insensitive scan of root license/copying/readme/manifest files
    cand_files: list[Path] = []
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        low_n = p.name.lower()
        if any(low_n.startswith(pfx) for pfx in ("license", "licence", "copying", "unlicense")) or low_n in (
            "package.json", "pyproject.toml", "cargo.toml", "readme.md", "readme.rst", "readme.txt", "readme",
        ):
            cand_files.append(p)
    # Prioritize dedicated license files over README/manifests
    cand_files.sort(key=lambda p: (0 if p.name.lower().startswith(("license", "licence", "copying", "unlicense")) else 1, p.name.lower()))
    for p in cand_files:
        txt = p.read_text(encoding="utf-8", errors="replace")[:16000]
        low = txt.lower()
        if p.name.lower() == "package.json":
            try:
                pl = str(json.loads(txt).get("license") or "").strip()
                if pl in STRICT_PERMISSIVE_LICENSES:
                    return pl
            except Exception:
                pass
        if "gnu general public license" in low or "gnu lesser general public license" in low or "mozilla public license" in low:
            continue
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
        if "permission is hereby granted, free of charge" in low or "mit license" in low:
            return "MIT"
        if "redistribution and use in source and binary forms" in low:
            if "neither the name of" in low:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
    return None


def find_license_text(repo_dir: Path) -> str:
    lic_files: list[Path] = []
    readme_files: list[Path] = []
    for p in sorted(repo_dir.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        low_n = p.name.lower()
        if any(low_n.startswith(pfx) for pfx in ("license", "licence", "copying", "unlicense")):
            lic_files.append(p)
        elif low_n.startswith("readme"):
            readme_files.append(p)
    for p in lic_files:
        txt = p.read_text(encoding="utf-8", errors="replace")[:12000]
        if txt.strip() and not has_bug_comment(txt):
            return txt
    for p in readme_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        if any(k in txt.lower() for k in ("license", "public domain", "unlicense", "mit", "bsd", "apache", "zlib", "isc")):
            head = txt[:6000]
            if not has_bug_comment(head):
                return head
    pkg_json = repo_dir / "package.json"
    if pkg_json.is_file():
        try:
            meta = json.loads(pkg_json.read_text(encoding="utf-8", errors="replace"))
            lic = str(meta.get("license") or "").strip()
            if lic in STRICT_PERMISSIVE_LICENSES:
                return f"Upstream SPDX License: {lic}\nPackage: {meta.get('name', repo_dir.name)}\n"
        except Exception:
            pass
    raise RuntimeError(f"No clean upstream LICENSE text found in {repo_dir}")


def ensure_oss_repo(
    slug: str,
    *,
    depth: int | None = 1,
    commit: str | None = None,
    timeout_s: int = 90,
) -> tuple[Path, dict[str, str]]:
    """Thread-safe clone/reuse of a pinned permissive real-OSS repo inside OUT_DIR/_repo_cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_slug = slug.replace("/", "__")
    dest = CACHE_DIR / safe_slug
    git_url = f"https://github.com/{slug}.git"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    with _get_clone_lock(slug):
        if not (dest / ".git").exists():
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            cmd = ["git", "clone", "--quiet", "--no-tags"]
            if depth is not None and depth > 0:
                cmd.extend(["--depth", str(depth)])
            cmd.extend([git_url, str(dest)])
            subprocess.run(cmd, check=True, timeout=timeout_s, env=env, capture_output=True)
        elif depth is not None and depth > 1:
            cnt = int(
                subprocess.check_output(
                    ["git", "-C", str(dest), "rev-list", "--count", "HEAD"], text=True, timeout=15
                ).strip()
            )
            if cnt < min(depth, 40):
                subprocess.run(
                    ["git", "-C", str(dest), "fetch", "--quiet", "--depth", str(depth), "origin"],
                    check=False,
                    timeout=timeout_s,
                    env=env,
                    capture_output=True,
                )
        elif depth is None:
            is_shallow = subprocess.check_output(
                ["git", "-C", str(dest), "rev-parse", "--is-shallow-repository"], text=True
            ).strip()
            if is_shallow == "true":
                subprocess.run(
                    ["git", "-C", str(dest), "fetch", "--quiet", "--unshallow"],
                    check=True,
                    timeout=timeout_s,
                    env=env,
                    capture_output=True,
                )

        if commit:
            chk = subprocess.run(["git", "-C", str(dest), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
            if chk.returncode != 0:
                subprocess.run(
                    ["git", "-C", str(dest), "fetch", "--quiet", "origin", commit],
                    check=True,
                    timeout=timeout_s,
                    env=env,
                    capture_output=True,
                )
            subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", "--force", commit], check=True, timeout=30)

        resolved_sha = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        lic = detect_strict_license(dest)
        if lic not in STRICT_PERMISSIVE_LICENSES:
            raise RuntimeError(f"Repository {slug} license {lic!r} is NOT strictly permissive")

        prov = {
            "repo": f"https://github.com/{slug}",
            "slug": slug,
            "revision": resolved_sha,
            "license": lic,
        }
        return dest, prov


def write_workspace_tar_gz(
    task_id: str,
    files: dict[str, bytes | str | tuple[bytes | str, int]],
    *,
    out_dir: Path | None = None,
) -> tuple[str, str]:
    """Pack a workspace dict into a deterministic .tar.gz under workspaces/ and verify 0 BUG comments."""
    if files_have_bug_comment(files):
        raise RuntimeError(f"{task_id}: workspace contains forbidden BUG comment!")
    ws_dir = (out_dir or OUT_DIR) / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = ws_dir / safe_name
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files):
            val = files[rel]
            mode = 0o644
            if isinstance(val, tuple):
                val, mode = val[0], int(val[1])
            raw = bytes(val) if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = mode
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
    rel_out = tar_path.resolve().relative_to(REPO_ROOT).as_posix()
    return rel_out, sha256_file(tar_path)


def pack_directory_to_tar_gz(
    task_id: str,
    src_dir: Path,
    *,
    out_dir: Path | None = None,
    skip_dirs: frozenset[str] = frozenset({
        ".git", ".github", "__pycache__", "node_modules", ".pytest_cache", "target", "build", "dist", "vendor",
    }),
    max_file_bytes: int = 8 * 1024 * 1024,
) -> tuple[str, str, int, int]:
    """Pack a directory cleanly into deterministic .tar.gz, failing if any file has forbidden BUG comments."""
    ws_dir = (out_dir or OUT_DIR) / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = ws_dir / safe_name
    file_count = 0
    total_bytes = 0
    entries: list[tuple[str, Path]] = []
    for root, dirs, filenames in os.walk(src_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for fn in sorted(filenames):
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            sz = p.stat().st_size
            if sz > max_file_bytes:
                continue
            raw = p.read_bytes()
            if has_bug_comment(raw):
                raise RuntimeError(f"{task_id}: file {p.relative_to(src_dir)} has forbidden BUG comment")
            rel = p.relative_to(src_dir).as_posix()
            entries.append((rel, p))
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel, p in entries:
            raw = p.read_bytes()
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
            total_bytes += len(raw)
    return tar_path.relative_to(REPO_ROOT).as_posix(), sha256_file(tar_path), file_count, total_bytes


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
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    ops: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        ctx_before = max(0, i1 - 2)
        ctx_after = min(len(old_lines), i2 + 2)
        old_chunk = "".join(old_lines[ctx_before:ctx_after])
        new_chunk = "".join(old_lines[ctx_before:i1] + new_lines[j1:j2] + old_lines[i2:ctx_after])
        if old_chunk and old_text.count(old_chunk) == 1:
            ops.append({"path": rel_path, "old": old_chunk, "new": new_chunk})
        else:
            return [{"path": rel_path, "content": new_text}]
    if not ops:
        return [{"path": rel_path, "content": new_text}]
    # Sanity check sequential application
    cur = old_text
    for op in ops:
        if "old" in op:
            if cur.count(op["old"]) != 1:
                return [{"path": rel_path, "content": new_text}]
            cur = cur.replace(op["old"], op["new"], 1)
    if cur != new_text:
        return [{"path": rel_path, "content": new_text}]
    return ops


def observe_cli_cases(
    target_files: dict[str, str | bytes],
    target_contract: dict[str, Any],
    cases_inputs: list[dict[str, Any]],
    *,
    default_stdout_codec: str | None = "json",
    allow_nonzero_exit: bool = False,
) -> list[dict[str, Any]]:
    """Build candidate ONCE inside Bubblewrap and observe all cases against the single compiled binary."""
    from tinker_multimodal import transform_cli, transform_script

    with make_tempdir("fr2_obs_") as td:
        root = Path(td)
        for rel, val in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        if target_contract["language"] in ("python", "javascript", "ruby"):
            candidate = transform_script.prepare(root, target_contract)
        else:
            candidate = transform_cli.build_native(root, target_contract)
        out_cases: list[dict[str, Any]] = []
        for ci in cases_inputs:
            case: dict[str, Any] = {
                "argv": list(ci.get("argv") or []),
                "stdin": b64_bytes(ci.get("stdin", b"")),
            }
            codec = ci.get("stdout_codec", default_stdout_codec)
            if codec:
                case["stdout_codec"] = codec
            if ci.get("files"):
                case["files"] = {k: b64_bytes(v) for k, v in ci["files"].items()}
            if ci.get("sqlite_databases"):
                case["sqlite_databases"] = list(ci["sqlite_databases"])
            obs, _elapsed = transform_cli.observe(case, candidate)
            if not allow_nonzero_exit and obs["exit"] != 0:
                raise RuntimeError(
                    f"Candidate exited {obs['exit']}: stderr={base64.b64decode(obs['stderr']).decode('utf-8', 'replace')[:400]}"
                )
            case["expected"] = obs
            out_cases.append(case)
        return out_cases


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


def _assistant_has_loop(messages: list[dict[str, Any]]) -> bool:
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
            raise RuntimeError(f"{task_id}: step {idx} (<write_file>) failed: {json.dumps(tr, ensure_ascii=False)[:500]}")
        return res, False
    tool_name = str(step_spec["tool"])
    tool_args = step_spec.get("args") or {}
    tc = format_compact_tool_call(tool_name, tool_args)
    res = env.step(tc, thinking=thinking)
    tr = res.tool_result or {}
    if tool_name not in ("repo.run_test", "repo.run_self_test") and not tr.get("ok") and not step_spec.get("allow_fail"):
        raise RuntimeError(f"{task_id}: step {idx} ({tool_name}) failed: {json.dumps(tr, ensure_ascii=False)[:500]}")
    return res, False


def _collect_segments(env: Any) -> tuple[list[list[dict[str, Any]]], int]:
    segments: list[list[dict[str, Any]]] = []
    for ho in getattr(env, "handover_events", []):
        segments.append(_clean_messages(copy.deepcopy(ho["pre_handover_messages"])))
    segments.append(_clean_messages(copy.deepcopy(env.messages)))
    any_loop = any(_assistant_has_loop(seg) for seg in segments)
    return segments, (1 if any_loop else 0)


def run_env_episode(
    env_cls: type,
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    store: Path | None = None,
    expect_pass: bool = True,
    max_turns: int = 70,
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with make_tempdir("fr2_env_") as td:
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
                raise RuntimeError(f"{row['id']}: plan_steps did not include a final submit step")
            passed = bool(final_res.passed)
            if expect_pass and not passed:
                raise RuntimeError(
                    f"{row['id']}: expected PASS but got FAIL (reason={final_res.metrics.get('reason')}, "
                    f"metrics={json.dumps(final_res.metrics, default=str)[:600]})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")

            segments, loops = _collect_segments(env)
            tel: dict[str, Any] = {}
            if hasattr(env, "streaming_telemetry"):
                tel.update(env.streaming_telemetry())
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


def run_causal_dag_episode(
    row: dict[str, Any],
    gold_spec: dict[str, Any],
    neg_spec: dict[str, Any],
) -> dict[str, Any]:
    v = row["verifier"]
    cd = v["causal_dag"]
    dag = build_causal_concurrency_dag(
        cd["events"],
        happens_before=cd.get("happens_before", ()),
        critical_sections=cd.get("critical_sections", ()),
        auto_infer=bool(cd.get("auto_infer", True)),
        fifo_channels=bool(cd.get("fifo_channels", True)),
    )
    exp_ws = v["expected_world_state"]
    exp_ret = v["expected_return"]

    gold_turns_calls = [t["calls"] for t in gold_spec["turns"]]
    gold_res = grade_concurrent_trace(
        dag,
        gold_turns_calls,
        expected_world_state=exp_ws,
        actual_world_state=gold_spec["actual_world_state"],
        expected_return=exp_ret,
        actual_return=gold_spec["actual_return"],
    )
    if not gold_res.passed:
        raise RuntimeError(f"{row['id']}: gold causal trace FAILED: {gold_res.to_dict()}")

    commuted_ok = 0
    for idx, cturns in enumerate(gold_spec.get("commuted_turns", [])):
        ccalls = [t["calls"] if isinstance(t, dict) else t for t in cturns]
        cres = grade_concurrent_trace(
            dag,
            ccalls,
            expected_world_state=exp_ws,
            actual_world_state=gold_spec["actual_world_state"],
            expected_return=exp_ret,
            actual_return=gold_spec["actual_return"],
        )
        if not cres.passed:
            raise RuntimeError(f"{row['id']}: valid commuted linearization #{idx} FAILED: {cres.to_dict()}")
        commuted_ok += 1

    neg_calls = [t["calls"] if isinstance(t, dict) else t for t in neg_spec["turns"]]
    neg_res = grade_concurrent_trace(
        dag,
        neg_calls,
        expected_world_state=exp_ws,
        actual_world_state=neg_spec["actual_world_state"],
        expected_return=exp_ret,
        actual_return=neg_spec["actual_return"],
    )
    if neg_res.passed:
        raise RuntimeError(f"{row['id']}: negative control causal trace unexpectedly PASSED!")

    msgs: list[dict[str, Any]] = [{"role": "user", "content": row["prompt"]}]
    for t_idx, turn in enumerate(gold_spec["turns"], 1):
        thinking = turn.get("thinking") or f"Phase {t_idx}: execute ready concurrent operations while preserving causal edges and lock exclusion."
        tc_blocks = [
            format_compact_tool_call(
                c["operation"],
                {
                    "arguments": c.get("arguments", []),
                    **({"actor": c["actor"]} if c.get("actor") else {}),
                    **({"lock": c["lock"]} if c.get("lock") else {}),
                    **({"channel": c["channel"]} if c.get("channel") else {}),
                    **({"barrier": c["barrier"]} if c.get("barrier") else {}),
                    **({"promise_id": c["promise_id"]} if c.get("promise_id") else {}),
                },
            )
            for c in turn["calls"]
        ]
        msgs.append({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": thinking},
                {"type": "text", "text": "\n".join(tc_blocks)},
            ],
        })
        results = [{"operation": c["operation"], "result": c.get("result")} for c in turn["calls"]]
        msgs.append({
            "role": "tool",
            "name": "causal_runtime",
            "content": json.dumps({"ok": True, "turn": t_idx, "results": results}, ensure_ascii=False),
        })

    final_payload = json.dumps(
        {"return_value": gold_spec["actual_return"], "final_world_state": gold_spec["actual_world_state"]},
        ensure_ascii=False,
    )
    msgs.append({
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": gold_spec.get("final_thinking") or "All causal phases verified; emit final JSON."},
            {"type": "text", "text": final_payload},
        ],
    })
    loops = 1 if _assistant_has_loop(msgs) else 0
    return {
        "passed": True,
        "gold_result": gold_res.to_dict(),
        "commuted_passed": commuted_ok,
        "neg_passed": False,
        "neg_reason": "; ".join(v.code for v in neg_res.violations) or "rejected",
        "segments": [msgs],
        "loops": loops,
        "telemetry": {
            "total_turns": len(gold_spec["turns"]) + 1,
            "parallel_turns": sum(1 for t in gold_spec["turns"] if len(t["calls"]) >= 2),
            "events": len(v["causal_dag"]["events"]),
            "commuted_verified": commuted_ok,
            "handover_count": 0,
        },
    }


def _row_workspace_hash(row: dict[str, Any]) -> str | None:
    v = row.get("verifier") or {}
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
        canon = json.dumps(wfiles, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return sha256_bytes(canon)
    wgz = v.get("workspace_files_gz_b64") or row.get("workspace_files_gz_b64")
    if isinstance(wgz, str) and wgz:
        return sha256_bytes(wgz.encode("utf-8"))
    return None


def _row_message_hash(row: dict[str, Any]) -> str | None:
    if isinstance(row.get("messages"), list) and row["messages"]:
        canon = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        return sha256_bytes(canon)
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return sha256_bytes(prompt.strip().encode("utf-8"))
    return None


def _extract_repo_urls_from_row(row: dict[str, Any]) -> set[str]:
    urls: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("repo", "oss_repo", "repo_url", "upstream_repo", "git_url", "source_repo", "slug") and isinstance(v, str) and "/" in v:
                    nu = normalize_repo_url(v)
                    if nu.startswith(("github.com/", "gitlab.com/", "codeberg.org/", "sr.ht/")):
                        urls.add(nu)
                elif isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)

    _walk(row)
    return urls


def load_global_leakage_index(*, exclude_self_dir: Path | None = None) -> dict[str, dict[str, set[str]]]:
    """Build 4-axis index (ids, repo_urls, workspace_hashes, message_hashes) over ALL existing pools including frontier-realism-v1 & any sibling v2 dirs."""
    self_resolved = (exclude_self_dir or OUT_DIR).resolve()
    pool_files: dict[str, list[Path]] = {}

    spec_paths: list[Path] = []
    mp = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if mp.is_file():
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if p.is_file():
                        spec_paths.append(p)
    pool_files["specialist_inputs"] = sorted(set(spec_paths))

    named_dirs: list[tuple[str, Path]] = [
        ("real_polyglot_bench_v2", REPO_ROOT / "runs/real-polyglot-bench-v2"),
        ("stage6_frontier_higher_order", REPO_ROOT / "runs/stage6-frontier-higher-order"),
        ("frontier-realism-v1", REPO_ROOT / "runs/frontier-realism-v1"),
    ]
    for pat in (
        "wave48*", "wave54*", "wave55*",
        "frontier-s1*", "frontier-s2*", "frontier-s3*", "frontier-s4*", "frontier-s5*",
        "frontier-realism-v2*",
    ):
        for d in sorted((REPO_ROOT / "runs").glob(pat)):
            if d.is_dir() and d.resolve() != self_resolved:
                named_dirs.append((d.name, d))

    seen_names: set[str] = set()
    for name, dpath in named_dirs:
        if name in seen_names or not dpath.is_dir():
            continue
        seen_names.add(name)
        jfs = sorted(dpath.glob("*.jsonl"))
        if jfs:
            pool_files[name] = jfs

    index: dict[str, dict[str, set[str]]] = {}

    eval_bucket = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
    spec = importlib.util.spec_from_file_location("eval_s5_audit_v2", REPO_ROOT / "tools/eval-stage5-operators.py")
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        eval_tasks = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])[0]
        for t in eval_tasks:
            for k in ("id", "task_id", "_eval_id"):
                if t.get(k):
                    eval_bucket["ids"].add(str(t[k]))
            eval_bucket["repo_urls"].update(_extract_repo_urls_from_row(t))
            wh = _row_workspace_hash(t)
            if wh:
                eval_bucket["workspace_hashes"].add(wh)
            mh = _row_message_hash(t)
            if mh:
                eval_bucket["message_hashes"].add(mh)
    index["eval_stage5_operators"] = eval_bucket

    for pname, jfiles in pool_files.items():
        bucket: dict[str, set[str]] = {
            "ids": set(),
            "repo_urls": set(),
            "workspace_hashes": set(),
            "message_hashes": set(),
        }
        for jf in jfiles:
            if not jf.is_file():
                continue
            for line in jf.open(encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                    if r.get(k):
                        bucket["ids"].add(str(r[k]))
                bucket["repo_urls"].update(_extract_repo_urls_from_row(r))
                wh = _row_workspace_hash(r)
                if wh:
                    bucket["workspace_hashes"].add(wh)
                mh = _row_message_hash(r)
                if mh:
                    bucket["message_hashes"].add(mh)
        index[pname] = bucket
    return index


def load_all_excluded_repo_urls(*, exclude_self_dir: Path | None = None) -> set[str]:
    idx = load_global_leakage_index(exclude_self_dir=exclude_self_dir)
    out: set[str] = set()
    for bucket in idx.values():
        out.update(bucket.get("repo_urls", set()))
    return out


def audit_four_axis_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    exclude_self_dir: Path | None = None,
) -> dict[str, Any]:
    existing = load_global_leakage_index(exclude_self_dir=exclude_self_dir)

    def _collect(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        out = {"ids": set(), "repo_urls": set(), "workspace_hashes": set(), "message_hashes": set()}
        for r in rows:
            for k in ("id", "task_id"):
                if r.get(k):
                    out["ids"].add(str(r[k]))
            out["repo_urls"].update(_extract_repo_urls_from_row(r))
            wh = _row_workspace_hash(r)
            if wh:
                out["workspace_hashes"].add(wh)
            mh = _row_message_hash(r)
            if mh:
                out["message_hashes"].add(mh)
        return out

    tr_idx = _collect(train_rows)
    dv_idx = _collect(dev_rows)
    tc_idx = _collect(teacher_rows)
    all_new = {k: tr_idx[k] | dv_idx[k] | tc_idx[k] for k in ("ids", "repo_urls", "workspace_hashes", "message_hashes")}

    train_dev_overlaps = {
        "id_overlap": sorted(tr_idx["ids"] & dv_idx["ids"]),
        "repo_url_overlap": sorted(tr_idx["repo_urls"] & dv_idx["repo_urls"]),
        "workspace_hash_overlap": sorted(tr_idx["workspace_hashes"] & dv_idx["workspace_hashes"]),
        "message_hash_overlap": sorted(tr_idx["message_hashes"] & dv_idx["message_hashes"]),
    }

    per_pool: dict[str, Any] = {}
    totals = {"ids": 0, "repo_urls": 0, "workspace_hashes": 0, "message_hashes": 0}
    overlaps = {"ids": [], "repo_urls": [], "workspace_hashes": [], "message_hashes": []}
    for pname, bucket in sorted(existing.items()):
        p_ov = {axis: sorted(all_new[axis] & bucket[axis]) for axis in totals}
        per_pool[pname] = {
            "checked": {axis: len(bucket[axis]) for axis in totals},
            "overlaps": {axis: len(p_ov[axis]) for axis in totals},
        }
        for axis in totals:
            totals[axis] += len(bucket[axis])
            if p_ov[axis]:
                overlaps[axis].extend([f"{pname}:{x}" for x in p_ov[axis][:5]])

    passed = (
        all(len(v) == 0 for v in train_dev_overlaps.values())
        and all(len(v) == 0 for v in overlaps.values())
    )
    return {
        "passed": passed,
        "train_repos_count": len(tr_idx["repo_urls"]),
        "dev_repos_count": len(dv_idx["repo_urls"]),
        "train_dev_overlaps": {k: len(v) for k, v in train_dev_overlaps.items()},
        "train_dev_overlap_examples": train_dev_overlaps,
        "global_checked_totals": totals,
        "global_overlaps": {k: len(v) for k, v in overlaps.items()},
        "global_overlap_examples": overlaps,
        "pools_checked": len(per_pool),
        "per_pool": per_pool,
    }


def audit_no_bug_comments(out_dir: Path) -> dict[str, Any]:
    ws_dir = out_dir / "workspaces"
    matches: list[str] = []
    archives_checked = 0
    files_checked = 0
    if ws_dir.is_dir():
        for tf_path in sorted(ws_dir.glob("*.tar.gz")):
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
                    if b"\x00" in raw[:4096]:
                        continue
                    txt = raw.decode("utf-8", errors="ignore")
                    if BUG_COMMENT_RE.search(txt):
                        matches.append(f"{tf_path.name}:{m.name}")
    return {
        "passed": len(matches) == 0,
        "archives_checked": archives_checked,
        "files_checked": files_checked,
        "bug_comment_matches": len(matches),
        "match_examples": matches[:20],
    }


def verify_stripped_binary_workspace(tar_rel_path: str) -> dict[str, Any]:
    tar_path = REPO_ROOT / tar_rel_path
    source_files: list[str] = []
    bin_receipts: list[dict[str, Any]] = []
    with make_tempdir("fr2_strip_chk_") as td:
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def save_stage_items(stage_name: str, items: list[dict[str, Any]]) -> Path:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    p = STAGE_DIR / f"{stage_name}.jsonl"
    write_jsonl(p, items)
    return p


def load_stage_items(stage_name: str) -> list[dict[str, Any]]:
    p = STAGE_DIR / f"{stage_name}.jsonl"
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in p.open(encoding="utf-8"):
        if line.strip():
            out.append(json.loads(line))
    return out


def parallel_map_fault_tolerant(
    items: list[Any],
    worker_fn: Callable[[Any], Any],
    *,
    max_workers: int = 10,
    target_success: int | None = None,
    label: str = "batch",
) -> tuple[list[Any], list[dict[str, str]]]:
    """Run worker_fn across items in parallel threads; never aborts on single failures; stops early once target_success is met."""
    results: list[Any] = []
    errors: list[dict[str, str]] = []
    stop_flag = threading.Event()
    lock = threading.Lock()

    def _wrapped(item: Any) -> tuple[bool, Any]:
        if stop_flag.is_set():
            return False, None
        try:
            res = worker_fn(item)
            if res is None:
                return False, None
            with lock:
                if target_success is not None and len(results) >= target_success:
                    stop_flag.set()
                    return False, None
                results.append(res)
                if target_success is not None and len(results) >= target_success:
                    stop_flag.set()
            return True, res
        except Exception as exc:
            with lock:
                errors.append({"item": str(item)[:120], "error": str(exc)[:300]})
            return False, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_wrapped, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                with lock:
                    errors.append({"item": "future", "error": str(exc)[:300]})
            if stop_flag.is_set():
                for pending in futs:
                    pending.cancel()
                break

    print(f"[{label}] completed: {len(results)} succeeded, {len(errors)} skipped", flush=True)
    return results, errors
