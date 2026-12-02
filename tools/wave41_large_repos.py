#!/usr/bin/env python3
"""Wave 41: Large Real-OSS Repositories (50–300+ Files) for `LargeRepoExecLoopEnv`.

Harvests 32 strictly disjoint, commit-pinned, 50–400+-file public open-source
repositories across 8 languages (Python, JavaScript, Go, Rust, Ruby, PHP, C, C++)
and diverse OSS licenses (GPL-3.0, LGPL-3.0, LGPL-2.1, AGPL-3.0, MPL-2.0, MIT,
Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC).

Every repository is archived cleanly as a deterministic `.tar.gz` snapshot under
`runs/wave41-large-repos/archives/<repo_id>.tar.gz` (`min_files >= 50`), and every
task injects genuine single-file or coordinated 2-file semantic bugs verified live
through `LargeRepoExecLoopEnv`:
  - `verifier["kind"] == "wave41_large_repo_bugfix"`
  - `verifier["repo_archive_path"] == "runs/wave41-large-repos/archives/<repo_id>.tar.gz"`
  - `verifier["allow_custom_test_cmd"] == False`
  - `verifier["forbid_test_edits"] == True`
  - `verifier["target_files"]` populated for dense exploration turn credit
  - Public (`run_config.test_cmd`) AND held-out hidden (`hidden_files` + `hidden_test_cmd`)
    real test suites with `total_tests >= 1` verified via `_parse_test_score`
  - Compact Turn-1 prompt (`max_turn1_prompt_tokens <= 8000`, NEVER dumping full files)
  - 100% live gold-patch pass (single-shot + full multi-turn tool loop) AND 100% live
    negative/buggy rejection AFTER deleting all `/tmp/wave41*` clones
  - ZERO overlap with all frozen `runs/` datasets (`runs/wave*/`, `runs/*bench*/`,
    `runs/messy-*`, excluding derived artifacts)
  - ZERO AlienLangBench v1 languages

Outputs:
  - runs/wave41-large-repos/archives/*.tar.gz
  - runs/wave41-large-repos/train.jsonl
  - runs/wave41-large-repos/eval.jsonl
  - runs/wave41-large-repos/audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import copy
import io
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _bootstrap_toolchain_path() -> None:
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
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


_bootstrap_toolchain_path()

from tinker_multimodal.large_repo_env import (  # noqa: E402
    LargeRepoExecLoopEnv,
    _BINARY_EXTS,
    _SKIP_DIRS,
    _is_test_path,
    _iter_workspace_files,
    _parse_test_score,
    build_compact_repo_tree,
    format_large_repo_contract,
    format_tool_call,
)

WAVE_NAME = "wave41-large-repos"
SCHEMA_NAME = "lm.exe/wave41-large-repos/v1"
VERIFIER_KIND = "wave41_large_repo_bugfix"

CLONE_ROOT = Path("/tmp/wave41_oss_repos")
OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
ARCHIVES_DIR = OUT_DIR / "archives"
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_TURN1_PROMPT_TOKENS = 8000
MIN_REPO_FILES = 50
MAX_ARCHIVE_FILE_BYTES = 512 * 1024
DEFAULT_MAX_TURNS = 10

BANNED_ALIEN_LANGS: tuple[str, ...] = (
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
    "stackflux",
    "termrule",
    "gridflow",
)

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "python",
    "javascript",
    "go",
    "rust",
    "ruby",
    "php",
    "c",
    "cpp",
)

EXCLUDED_DERIVED_DIR_PREFIXES: tuple[str, ...] = (
    "clean-slate-",
    "inkling-",
    "eval-",
    "stage18-",
    "stage19-",
    "stage20-",
    "stage21-",
    "tinker-",
)

EXCLUDED_DERIVED_FILES: frozenset[str] = frozenset({
    "privileged_traces.jsonl",
    "rollout_trajectories.jsonl",
    "distill_trajectories.jsonl",
})

_HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")

SYSTEM_PROMPT = (
    "You are an expert software engineer debugging and repairing large real-world "
    "open-source repositories (50-400+ files). Because only a compact directory tree "
    "is shown upfront, actively use `repo.list`, `repo.search`, and `repo.read` to "
    "locate the relevant implementation files, apply minimal surgical fixes with "
    "`repo.edit` (never modifying test files), and verify your changes with "
    "`repo.run_test` before emitting your final non-tool-call submission."
)


# ---------------------------------------------------------------------------
# Strict Zero-Overlap Scanner Across Frozen Datasets Under runs/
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
    if s and _HEX_SHA_RE.fullmatch(s):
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
            elif kl in ("oss_commit", "commit", "commit_sha", "git_commit", "sha", "rev"):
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


def is_frozen_dataset_jsonl(rel_path: Path) -> bool:
    """Return True if `rel_path` (relative to `runs/`) belongs to a frozen dataset/benchmark."""
    parts = rel_path.parts
    if not parts:
        return False
    top = parts[0].lower()
    if top == WAVE_NAME or top.startswith(EXCLUDED_DERIVED_DIR_PREFIXES):
        return False
    if rel_path.name.lower() in EXCLUDED_DERIVED_FILES:
        return False
    # Only include frozen datasets: runs/wave*/, runs/*bench*/, runs/messy-*
    return top.startswith("wave") or ("bench" in top) or top.startswith("messy-")


def scan_frozen_runs_repos_and_commits(
    runs_root: Path | None = None,
) -> tuple[set[str], set[str], set[str], set[str], dict[str, int]]:
    """Scan all frozen datasets & benchmarks under `runs/` (excluding Wave 41 and derived artifacts)."""
    root = runs_root or (REPO_ROOT / "runs")
    eval_repos: set[str] = set()
    all_repos: set[str] = set()
    eval_commits: set[str] = set()
    all_commits: set[str] = set()
    files_scanned = 0
    eval_files_scanned = 0

    for p in sorted(root.rglob("*.jsonl")):
        rel_p = p.relative_to(root)
        if not is_frozen_dataset_jsonl(rel_p):
            continue
        files_scanned += 1
        rel_l = str(rel_p).lower()
        base_l = p.name.lower()
        is_eval = ("bench" in rel_l) or ("eval" in base_l) or ("eval" in rel_l)
        if is_eval:
            eval_files_scanned += 1
        found_r: set[str] = set()
        found_c: set[str] = set()
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    _extract_repos_and_commits_recursive(rec, found_r, found_c)
        except Exception:
            continue
        all_repos |= found_r
        all_commits |= found_c
        if is_eval:
            eval_repos |= found_r
            eval_commits |= found_c

    return (
        eval_repos,
        all_repos,
        eval_commits,
        all_commits,
        {
            "frozenJsonlFilesScanned": files_scanned,
            "frozenEvalAndBenchFilesScanned": eval_files_scanned,
            "frozenEvalAndBenchUniqueRepos": len(eval_repos),
            "frozenAllUniqueRepos": len(all_repos),
            "frozenEvalAndBenchUniqueCommits": len(eval_commits),
            "frozenAllUniqueCommits": len(all_commits),
        },
    )


# ---------------------------------------------------------------------------
# OSS Repository Cloning, License Detection & Deterministic .tar.gz Archiving
# ---------------------------------------------------------------------------


def detect_oss_license(repo_dir: Path, fallback: str = "") -> str:
    """Detect the real OSS license from standard LICENSE/COPYING files (copyleft + permissive)."""
    candidates = (
        "LICENSE",
        "LICENSE.txt",
        "LICENSE.md",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        "COPYING",
        "COPYING.txt",
        "COPYING.md",
        "COPYING.LESSER",
        "BSDL",
        "UNLICENSE",
        "README.md",
        "README.rst",
    )
    for name in candidates:
        fp = repo_dir / name
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")[:5000].lower()
        if "mozilla public license" in txt:
            return "MPL-2.0"
        if "affero general public license" in txt:
            return "AGPL-3.0"
        if "lesser general public license" in txt:
            if "version 2.1" in txt:
                return "LGPL-2.1"
            return "LGPL-3.0"
        if "gnu general public license" in txt:
            if "version 2" in txt and "version 3" not in txt:
                return "GPL-2.0"
            return "GPL-3.0"
        if "apache license" in txt:
            return "Apache-2.0"
        if "isc license" in txt or "permission to use, copy, modify, and/or distribute this software" in txt:
            return "ISC"
        if "mit license" in txt or "permission is hereby granted, free of charge" in txt:
            return "MIT"
        if "redistribution and use in source and binary forms" in txt:
            if "neither the name" in txt or "endorse or promote" in txt:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "zlib" in txt and "altered source versions" in txt:
            return "Zlib"
        if "unlicense" in txt and "public domain" in txt:
            return "Unlicense"
    return fallback or "OSS"


def ensure_pinned_repo(repo_slug: str, commit_sha: str, repo_id: str) -> Path:
    """Ensure `repo_slug` is checked out at `commit_sha` under `CLONE_ROOT` (reusing /tmp/wave41_probe if matching)."""
    CLONE_ROOT.mkdir(parents=True, exist_ok=True)
    target_dir = CLONE_ROOT / repo_id

    # Reuse probe checkout if already at the exact pinned commit
    probe_dir = Path("/tmp/wave41_probe") / repo_slug.replace("/", "__")
    if not target_dir.exists() and probe_dir.is_dir():
        head = subprocess.run(
            ["git", "-C", str(probe_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip().lower()
        if head.startswith(commit_sha.lower()):
            shutil.copytree(probe_dir, target_dir, symlinks=True)
            return target_dir

    if not target_dir.exists():
        url = f"https://github.com/{repo_slug}.git"
        res = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(target_dir)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed cloning {repo_slug}: {res.stderr}")

    head = subprocess.run(
        ["git", "-C", str(target_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip().lower()
    if not head.startswith(commit_sha.lower()):
        subprocess.run(
            ["git", "-C", str(target_dir), "fetch", "--depth", "1", "origin", commit_sha],
            capture_output=True,
            text=True,
            timeout=120,
        )
        co = subprocess.run(
            ["git", "-C", str(target_dir), "checkout", "--force", commit_sha],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if co.returncode != 0:
            raise RuntimeError(f"Failed checking out {commit_sha} in {repo_slug}: {co.stderr}")

    return target_dir


def build_repo_archive(repo_dir: Path, archive_path: Path) -> dict[str, Any]:
    """Create a deterministic, traversal-safe, symlink-free `.tar.gz` archive of `repo_dir`."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[str, bytes, int]] = []
    skipped_binary = 0
    skipped_large = 0

    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        dp = Path(dirpath)
        for fname in sorted(filenames):
            fp = dp / fname
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(repo_dir).as_posix()
            if rel.startswith("/") or ".." in rel.split("/"):
                continue
            if fp.suffix.lower() in _BINARY_EXTS:
                skipped_binary += 1
                continue
            try:
                raw = fp.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:2048]:
                skipped_binary += 1
                continue
            if len(raw) > MAX_ARCHIVE_FILE_BYTES:
                skipped_large += 1
                continue
            mode = 0o755 if (fp.stat().st_mode & 0o111) else 0o644
            entries.append((rel, raw, mode))

    entries.sort(key=lambda item: item[0])
    if len(entries) < MIN_REPO_FILES:
        raise ValueError(
            f"Repo archive {archive_path.name} has only {len(entries)} files (< {MIN_REPO_FILES})"
        )

    # Write deterministic tar.gz (mtime=0, uid=0, gid=0, gzip mtime=0)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for rel, raw, mode in entries:
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw)
            ti.mode = mode
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = "root"
            ti.gname = "root"
            tf.addfile(ti, io.BytesIO(raw))

    archive_bytes = buf.getvalue()
    archive_path.write_bytes(archive_bytes)

    return {
        "file_count": len(entries),
        "total_uncompressed_bytes": sum(len(raw) for _, raw, _ in entries),
        "archive_bytes": len(archive_bytes),
        "skipped_binary": skipped_binary,
        "skipped_large": skipped_large,
    }


# ---------------------------------------------------------------------------
# Row Construction & Live Verification
# ---------------------------------------------------------------------------


def _format_gold_patch_text(gold_edits: list[dict[str, str]], summary: str) -> str:
    payload = {"edits": gold_edits}
    return (
        f"{summary.strip()}\n\n"
        f"```json\n{json.dumps(payload, indent=2, ensure_ascii=False)}\n```"
    )


def _trim_symptom(stdout: str, stderr: str, max_chars: int = 900) -> str:
    parts = [s.strip() for s in (stdout, stderr) if s and s.strip()]
    combined = "\n".join(parts)
    if len(combined) <= max_chars:
        return combined
    head = combined[: int(max_chars * 0.65)].rstrip()
    tail = combined[-int(max_chars * 0.28) :].lstrip()
    return f"{head}\n... [truncated] ...\n{tail}"


def _extract_gold_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(
                    str(b.get("text", ""))
                    for b in c
                    if isinstance(b, dict) and b.get("type") == "text"
                )
    gold_edits = (row.get("verifier") or {}).get("gold_edits") or []
    return _format_gold_patch_text(gold_edits, "Applied the minimal surgical fix.")


def verify_wave41_prediction(
    row: dict[str, Any],
    pred_text: str | list[str] | None = None,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> dict[str, Any]:
    """Verify a Wave 41 prediction live inside `LargeRepoExecLoopEnv`.

    Accepts:
      - `pred_text=None`: replays the row's gold assistant patch.
      - `pred_text: str`: submits a single final response (e.g. JSON `{"edits": [...]}`).
      - `pred_text: list[str]`: replays a full multi-turn `<tool_call>` -> final-submission trajectory.
    """
    with LargeRepoExecLoopEnv(row, max_turns=max_turns) as env:
        if pred_text is None:
            turns = [_extract_gold_text(row)]
        elif isinstance(pred_text, list):
            turns = [str(t) for t in pred_text]
        else:
            turns = [str(pred_text)]

        last_res = None
        for idx, turn_text in enumerate(turns):
            last_res = env.step(turn_text)
            if last_res.done:
                break

        assert last_res is not None
        metrics = dict(last_res.metrics)
        metrics["passed"] = bool(last_res.passed)
        metrics["score"] = float(last_res.reward)
        metrics["turns_used"] = env.turn
        metrics["submitted_final"] = bool(env.submitted_final)
        metrics["tree_total_files"] = int(env.tree_meta.get("total_files", 0))
        return metrics


def build_multiturn_gold_trajectory(row: dict[str, Any]) -> list[str]:
    """Construct a realistic 5-turn `repo.search -> repo.read -> repo.edit -> repo.run_test -> submit` trajectory."""
    v = row.get("verifier") or {}
    target_files = list(v.get("target_files") or [])
    gold_edits = list(v.get("gold_edits") or [])
    assert target_files and gold_edits, f"Missing target_files or gold_edits in {row.get('id')}"

    first_file = target_files[0]
    first_old = str(gold_edits[0]["old"])
    # Pick a distinctive non-empty token line from `old` for `repo.search`
    search_pat = ""
    for ln in first_old.splitlines():
        s = ln.strip()
        if len(s) >= 8 and not s.startswith(("#", "//", "/*", "*")):
            search_pat = s[:48]
            break
    if not search_pat:
        search_pat = first_old.strip()[:32]

    turns: list[str] = [
        format_tool_call("repo.search", {"pattern": search_pat, "max_matches": 20}),
        format_tool_call("repo.read", {"path": first_file, "start_line": 1, "end_line": 220}),
    ]
    if len(target_files) > 1:
        turns.append(
            format_tool_call("repo.read", {"path": target_files[1], "start_line": 1, "end_line": 220})
        )
    turns.append(format_tool_call("repo.edit", {"edits": gold_edits}))
    turns.append(format_tool_call("repo.run_test", {}))
    turns.append(
        f"Located the root cause in {', '.join(f'`{f}`' for f in target_files)}, "
        "applied the minimal surgical fix, and verified the test suite passes."
    )
    return turns


def build_negative_wrong_patch(row: dict[str, Any]) -> str:
    """Construct a plausible-looking wrong edit (no-op or broken change) that MUST fail live verification."""
    v = row.get("verifier") or {}
    gold_edits = list(v.get("gold_edits") or [])
    if not gold_edits:
        return "No changes applied."
    # Keep buggy code intact by submitting a summary without edits (tests still fail on buggy workspace)
    return "Reviewed the repository files; no code edits are necessary."


def build_task_row(
    repo_meta: dict[str, Any],
    task_spec: dict[str, Any],
    repo_dir: Path,
    archive_rel_path: str,
    repo_file_count: int,
) -> dict[str, Any]:
    """Build and pre-validate a single Wave 41 JSONL task row from a pinned repo and task spec."""
    task_id = str(task_spec["id"])
    language = str(repo_meta["language"])
    split = str(repo_meta["split"])
    mutations: list[dict[str, str]] = list(task_spec["mutations"])
    assert 1 <= len(mutations) <= 2, f"{task_id}: expected 1 or 2 mutations, got {len(mutations)}"

    bug_scope = "single_file" if len(mutations) == 1 else "multi_file_2"
    target_files: list[str] = []
    workspace_files: dict[str, str] = {}
    gold_edits: list[dict[str, str]] = []

    for mut in mutations:
        rel_file = str(mut["file"])
        assert not _is_test_path(rel_file), f"{task_id}: target file {rel_file!r} must NOT be a test path"
        clean_fp = repo_dir / rel_file
        if not clean_fp.is_file():
            raise FileNotFoundError(f"{task_id}: missing target source file {rel_file} in {repo_dir}")
        clean_text = clean_fp.read_text(encoding="utf-8")
        clean_snip = str(mut["clean"])
        buggy_snip = str(mut["buggy"])
        assert clean_snip != buggy_snip, f"{task_id}: clean == buggy for {rel_file}"
        occ = clean_text.count(clean_snip)
        if occ != 1:
            raise ValueError(
                f"{task_id}: clean snippet in {rel_file} matched {occ} times (must be exactly 1)"
            )
        buggy_text = clean_text.replace(clean_snip, buggy_snip, 1)
        if buggy_text.count(buggy_snip) != 1:
            raise ValueError(
                f"{task_id}: buggy snippet in {rel_file} matched {buggy_text.count(buggy_snip)} times (must be 1)"
            )
        if rel_file not in target_files:
            target_files.append(rel_file)
        workspace_files[rel_file] = buggy_text
        gold_edits.append({"file": rel_file, "old": buggy_snip, "new": clean_snip})

    # Public test files overlaid into workspace (ALL MUST be protected by _is_test_path!)
    public_files: dict[str, str] = dict(task_spec.get("public_files") or {})
    for pf, content in public_files.items():
        assert _is_test_path(pf), f"{task_id}: public test file {pf!r} MUST match _is_test_path"
        workspace_files[pf] = content

    hidden_files: dict[str, str] = dict(task_spec.get("hidden_files") or {})
    for hf in hidden_files:
        assert _is_test_path(hf), f"{task_id}: hidden test file {hf!r} MUST match _is_test_path"

    run_config: dict[str, Any] = {
        "test_cmd": task_spec["public_test_cmd"],
        "timeout_s": float(task_spec.get("timeout_s", 25.0)),
    }
    if task_spec.get("env"):
        run_config["env"] = dict(task_spec["env"])

    hidden_test_cmd = task_spec["hidden_test_cmd"]
    assert hidden_test_cmd, f"{task_id}: hidden_test_cmd is required"

    # Build provisional row to materialize in LargeRepoExecLoopEnv and capture real failing symptom + tree
    provisional_verifier: dict[str, Any] = {
        "kind": VERIFIER_KIND,
        "repo_archive_path": archive_rel_path,
        "workspace_files": workspace_files,
        "run_config": run_config,
        "hidden_files": hidden_files,
        "hidden_test_cmd": hidden_test_cmd,
        "hidden_timeout_s": float(task_spec.get("timeout_s", 25.0)),
        "target_files": target_files,
        "forbid_test_edits": True,
        "allow_custom_test_cmd": False,
        "gold_edits": gold_edits,
    }
    provisional_row = {
        "id": task_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(task_spec["problem_statement"]).strip()},
        ],
        "verifier": provisional_verifier,
    }

    # 1) Materialize buggy workspace, verify public + hidden tests FAIL on buggy code, capture real symptom & compact tree
    with LargeRepoExecLoopEnv(
        provisional_row,
        max_turns=DEFAULT_MAX_TURNS,
        max_tree_files=180,
        max_tree_chars=6000,
    ) as env:
        ws_total_files = int(env.tree_meta["total_files"])
        if ws_total_files < MIN_REPO_FILES:
            raise ValueError(f"{task_id}: unpacked workspace has only {ws_total_files} files (< {MIN_REPO_FILES})")
        tree_summary = env.tree_summary

        # Run public test on buggy code
        buggy_pub = env._tool_run_test({})
        if buggy_pub.get("passed"):
            raise RuntimeError(
                f"{task_id}: public test unexpectedly PASSED on buggy workspace!\n"
                f"STDOUT: {buggy_pub.get('stdout')}\nSTDERR: {buggy_pub.get('stderr')}"
            )
        buggy_details = buggy_pub.get("test_details") or {}
        if int(buggy_details.get("total_tests", 0)) < 1:
            raise RuntimeError(
                f"{task_id}: public test on buggy workspace reported total_tests < 1: {buggy_details}\n"
                f"STDOUT: {buggy_pub.get('stdout')}\nSTDERR: {buggy_pub.get('stderr')}"
            )
        failing_symptom = _trim_symptom(
            str(buggy_pub.get("stdout", "")),
            str(buggy_pub.get("stderr", "")),
            max_chars=900,
        )

        # Also verify hidden test FAILS on buggy code
        hid_res_buggy = env.step("No edits applied.")
        if hid_res_buggy.passed or hid_res_buggy.metrics.get("hidden_passed"):
            raise RuntimeError(
                f"{task_id}: hidden test unexpectedly PASSED on buggy workspace!\n"
                f"HIDDEN: {hid_res_buggy.metrics.get('hidden_test')}"
            )
        buggy_hid_details = (hid_res_buggy.metrics.get("hidden_test") or {}).get("test_details") or {}
        if int(buggy_hid_details.get("total_tests", 0)) < 1:
            raise RuntimeError(
                f"{task_id}: hidden test on buggy workspace reported total_tests < 1: {buggy_hid_details}\n"
                f"HIDDEN: {hid_res_buggy.metrics.get('hidden_test')}"
            )

    # 2) Build compact Turn-1 user prompt (problem + failing symptom + compact tree + tool contract)
    contract = format_large_repo_contract(
        max_turns=DEFAULT_MAX_TURNS,
        allowed_edit_paths=(),
        max_read_lines=250,
        forbid_test_edits=True,
    )
    scope_label = (
        "Single-module bugfix" if bug_scope == "single_file" else "Coordinated multi-file (2-file) bugfix"
    )
    user_prompt = (
        f"Repository: `{repo_meta['oss_repo']}` ({language}, {ws_total_files} files)\n"
        f"Task ({scope_label}): {str(task_spec['problem_statement']).strip()}\n\n"
        f"Observed failing test output (`repo.run_test`):\n"
        f"```\n{failing_symptom}\n```\n\n"
        f"{tree_summary}\n\n"
        f"{contract}"
    )

    gold_summary = str(
        task_spec.get("gold_summary")
        or f"Fixed the root cause in {', '.join(f'`{f}`' for f in target_files)}."
    )
    gold_text = _format_gold_patch_text(gold_edits, gold_summary)

    final_verifier = dict(provisional_verifier)
    final_verifier["failing_symptom"] = failing_symptom

    row: dict[str, Any] = {
        "id": task_id,
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "split": split,
        "language": language,
        "bug_scope": bug_scope,
        "oss_repo": repo_meta["oss_repo"],
        "oss_commit": repo_meta["oss_commit"],
        "oss_license": repo_meta["oss_license"],
        "repo_id": repo_meta["repo_id"],
        "repo_file_count": repo_file_count,
        "workspace_file_count": ws_total_files,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": [{"type": "text", "text": gold_text}]},
        ],
        "verifier": final_verifier,
    }
    return row


# ---------------------------------------------------------------------------
# Hygiene, TmlV0Renderer 65K Dry-Run & Cleanup
# ---------------------------------------------------------------------------


def _venv_python() -> str:
    cand = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    if cand.exists():
        return str(cand)
    return sys.executable


def audit_sft_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
    synthetic_thinking = 0
    bad_assistant_format = 0
    custom_test_enabled = 0
    test_edits_allowed = 0
    missing_targets = 0
    missing_hidden = 0

    for r in rows:
        msgs = r.get("messages") or []
        asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
        if len(asst_msgs) != 1:
            bad_assistant_format += 1
        else:
            c = asst_msgs[0].get("content")
            if isinstance(c, list):
                if any(isinstance(b, dict) and b.get("type") == "thinking" for b in c):
                    synthetic_thinking += 1
                if not all(isinstance(b, dict) and b.get("type") == "text" for b in c):
                    bad_assistant_format += 1
            else:
                bad_assistant_format += 1

        v = r.get("verifier") or {}
        if v.get("allow_custom_test_cmd", False):
            custom_test_enabled += 1
        if not v.get("forbid_test_edits", True):
            test_edits_allowed += 1
        if not v.get("target_files"):
            missing_targets += 1
        if not v.get("hidden_test_cmd"):
            missing_hidden += 1

    return {
        "rows_checked": len(rows),
        "synthetic_thinking_rows": synthetic_thinking,
        "bad_assistant_format": bad_assistant_format,
        "custom_test_cmd_enabled": custom_test_enabled,
        "test_edits_allowed": test_edits_allowed,
        "missing_target_files": missing_targets,
        "missing_hidden_test_cmd": missing_hidden,
        "passed": (
            synthetic_thinking == 0
            and bad_assistant_format == 0
            and custom_test_enabled == 0
            and test_edits_allowed == 0
            and missing_targets == 0
            and missing_hidden == 0
        ),
    }


def run_tml_v0_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    max_turn1_prompt_tokens: int = MAX_TURN1_PROMPT_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run local TmlV0Renderer 65K dry-run verifying Turn-1 prompt tokens <= 8000."""
    py_exe = _venv_python()
    code = r"""
import json, pathlib, sys
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

train_p = pathlib.Path(sys.argv[1])
eval_p = pathlib.Path(sys.argv[2])
max_ctx = int(sys.argv[3])
max_prompt_toks = int(sys.argv[4])
model = sys.argv[5]

tokenizer = get_tokenizer(model)
rname = model_info.get_recommended_renderer_name(model)
renderer = get_renderer(rname, tokenizer)
train_on_what = TrainOnWhat.CUSTOMIZED

out = {
    "model": model,
    "renderer": rname,
    "effort": 0.0,
    "max_ctx": max_ctx,
    "max_turn1_prompt_tokens_limit": max_prompt_toks,
    "splits": {},
}
all_ok = True
overall_max = 0
overall_max_prompt = 0
synthetic_thinking_rows = 0

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths = []
    prompt_lengths = []
    failed = []
    for r in rows:
        rid = str(r.get("id"))
        try:
            raw_msgs = r.get("messages") or []
            for m in raw_msgs:
                if m.get("role") == "assistant" and isinstance(m.get("content"), list):
                    if any(isinstance(b, dict) and b.get("type") == "thinking" for b in m["content"]):
                        synthetic_thinking_rows += 1
                        raise ValueError("synthetic thinking block forbidden in Wave 41")
            msgs = [
                {"role": m["role"], "content": m["content"], "trainable": m["role"] == "assistant"}
                for m in raw_msgs
            ]
            rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=0.0)
            if not rendered:
                raise ValueError("empty rendered examples")
            row_max = 0
            row_prompt_toks = 0
            for mi, weights in rendered:
                n_tok = int(mi.length)
                n_train = int((weights > 0).sum().item())
                n_prompt = n_tok - n_train
                row_max = max(row_max, n_tok)
                row_prompt_toks = max(row_prompt_toks, n_prompt)
                if n_tok > max_ctx:
                    raise ValueError(f"token length {n_tok} > {max_ctx}")
                if n_prompt > max_prompt_toks:
                    raise ValueError(f"turn1 prompt tokens {n_prompt} > {max_prompt_toks}")
                if n_train <= 0:
                    raise ValueError("zero trainable tokens")
                _ = datum_from_model_input_weights(mi, weights, max_length=None)
            lengths.append(row_max)
            prompt_lengths.append(row_prompt_toks)
            overall_max = max(overall_max, row_max)
            overall_max_prompt = max(overall_max_prompt, row_prompt_toks)
        except Exception as exc:
            failed.append({"id": rid, "error": f"{type(exc).__name__}: {exc}"})
    if failed or not rows:
        all_ok = False
    ls = sorted(lengths)
    pls = sorted(prompt_lengths)
    out["splits"][label] = {
        "rows": len(rows),
        "ok": len(lengths),
        "failed": len(failed),
        "min_tokens": ls[0] if ls else 0,
        "median_tokens": ls[len(ls) // 2] if ls else 0,
        "max_tokens": ls[-1] if ls else 0,
        "min_turn1_prompt_tokens": pls[0] if pls else 0,
        "median_turn1_prompt_tokens": pls[len(pls) // 2] if pls else 0,
        "max_turn1_prompt_tokens": pls[-1] if pls else 0,
        "sample_failures": failed[:5],
    }

out["max_total_tokens"] = overall_max
out["max_turn1_prompt_tokens"] = overall_max_prompt
out["synthetic_thinking_rows"] = synthetic_thinking_rows
out["passed"] = all_ok and synthetic_thinking_rows == 0 and overall_max_prompt <= max_prompt_toks
print(json.dumps(out))
"""
    res = subprocess.run(
        [
            py_exe,
            "-c",
            code,
            str(train_path),
            str(eval_path),
            str(max_ctx),
            str(max_turn1_prompt_tokens),
            model,
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"TmlV0Renderer dry-run failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
    return json.loads(res.stdout.strip().splitlines()[-1])


def cleanup_temp_clones() -> list[str]:
    """Delete ALL `/tmp/wave41*` clones/artifacts before final live verification."""
    removed: list[str] = []
    for p in sorted(Path("/tmp").glob("wave41*")):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(str(p))
        elif p.exists():
            try:
                p.unlink()
                removed.append(str(p))
            except OSError:
                pass
    return removed


# ---------------------------------------------------------------------------
# Full Build, Post-Cleanup Live Verification & Audit Pipeline
# ---------------------------------------------------------------------------


def _verify_one_row_live(row: dict[str, Any]) -> dict[str, Any]:
    rid = str(row["id"])
    # 1) Single-shot gold patch verification via verify_wave41_prediction
    single_res = verify_wave41_prediction(row, pred_text=None)
    pub_tests = int(((single_res.get("public_test") or {}).get("test_details") or {}).get("total_tests", 0))
    hid_tests = int(((single_res.get("hidden_test") or {}).get("test_details") or {}).get("total_tests", 0))
    single_ok = (
        bool(single_res.get("passed"))
        and bool(single_res.get("public_passed"))
        and bool(single_res.get("hidden_passed"))
        and pub_tests >= 1
        and hid_tests >= 1
    )

    # 2) Full multi-turn interactive workflow verification (repo.search -> repo.read -> repo.edit -> repo.run_test -> submit)
    mt_turns = build_multiturn_gold_trajectory(row)
    mt_res = verify_wave41_prediction(row, pred_text=mt_turns)
    mt_scores = list(mt_res.get("turn_scores") or [])
    mt_ok = (
        bool(mt_res.get("passed"))
        and bool(mt_res.get("public_passed"))
        and bool(mt_res.get("hidden_passed"))
        and len(mt_scores) >= 5
        and mt_scores[-1] == 1.0
        and mt_scores[0] >= 0.05
    )

    # 3) Negative / buggy rejection verification
    neg_res = verify_wave41_prediction(row, pred_text=build_negative_wrong_patch(row))
    neg_rejected = (not bool(neg_res.get("passed"))) and (not bool(neg_res.get("public_passed")))

    return {
        "id": rid,
        "single_ok": single_ok,
        "multiturn_ok": mt_ok,
        "neg_rejected": neg_rejected,
        "pub_tests": pub_tests,
        "hid_tests": hid_tests,
        "tree_total_files": int(single_res.get("tree_total_files", 0)),
        "single_err": None if single_ok else {
            "passed": single_res.get("passed"),
            "reason": single_res.get("reason"),
            "pub": (single_res.get("public_test") or {}).get("stderr", "")[:250],
            "hid": (single_res.get("hidden_test") or {}).get("stderr", "")[:250],
        },
        "mt_err": None if mt_ok else {
            "passed": mt_res.get("passed"),
            "turn_scores": mt_scores,
            "reason": mt_res.get("reason"),
        },
    }


def load_all_specs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load repository registry and task specifications from wave41_specs_part1 & wave41_specs_part2."""
    import wave41_specs_part1
    import wave41_specs_part2

    repos = list(wave41_specs_part1.REPOS) + list(wave41_specs_part2.REPOS)
    tasks = list(wave41_specs_part1.TASKS) + list(wave41_specs_part2.TASKS)
    return repos, tasks


def build_and_audit(*, max_workers: int = 8, skip_dry_run: bool = False) -> dict[str, Any]:
    repos, tasks = load_all_specs()

    # 1) Pre-flight uniqueness & disjointness checks
    repo_by_id: dict[str, dict[str, Any]] = {}
    for rm in repos:
        rid = str(rm["repo_id"])
        assert rid not in repo_by_id, f"Duplicate repo_id: {rid}"
        assert rm["language"] in SUPPORTED_LANGUAGES, f"Unsupported language: {rm['language']}"
        assert rm["language"] not in BANNED_ALIEN_LANGS, f"Banned AlienLangBench lang: {rm['language']}"
        repo_by_id[rid] = dict(rm)

    # 2) Frozen runs provenance check BEFORE building
    eval_repos_fr, all_repos_fr, eval_commits_fr, all_commits_fr, scan_stats = (
        scan_frozen_runs_repos_and_commits()
    )
    repo_overlaps: list[str] = []
    commit_overlaps: list[str] = []
    for rm in repos:
        nr = norm_repo(rm["oss_repo"])
        nc = norm_commit(rm["oss_commit"])
        if nr in all_repos_fr:
            repo_overlaps.append(nr)
        if nc and nc in all_commits_fr:
            commit_overlaps.append(f"{nr}@{nc}")
    if repo_overlaps or commit_overlaps:
        raise RuntimeError(
            f"OVERLAP WITH FROZEN DATASETS DETECTED! repos={repo_overlaps}, commits={commit_overlaps}"
        )

    # 3) Clone/pin repos & build clean deterministic `.tar.gz` archives
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)

    # Remove stale archives from previous builds
    expected_archives = {f"{rm['repo_id']}.tar.gz" for rm in repos}
    for old_arch in ARCHIVES_DIR.glob("*.tar.gz"):
        if old_arch.name not in expected_archives:
            old_arch.unlink()

    archive_stats: dict[str, dict[str, Any]] = {}
    repo_dirs: dict[str, Path] = {}

    def _prepare_repo(rm: dict[str, Any]) -> tuple[str, Path, dict[str, Any], str]:
        rid = str(rm["repo_id"])
        rdir = ensure_pinned_repo(rm["oss_repo"], rm["oss_commit"], rid)
        detected_lic = detect_oss_license(rdir, fallback=str(rm.get("oss_license", "")))
        arch_path = ARCHIVES_DIR / f"{rid}.tar.gz"
        astat = build_repo_archive(rdir, arch_path)
        return rid, rdir, astat, detected_lic

    print(f"[wave41] Preparing and archiving {len(repos)} pinned real OSS repos...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, 8)) as ex:
        futs = [ex.submit(_prepare_repo, rm) for rm in repos]
        for fut in concurrent.futures.as_completed(futs):
            rid, rdir, astat, detected_lic = fut.result()
            repo_dirs[rid] = rdir
            archive_stats[rid] = astat
            if detected_lic and detected_lic != "OSS":
                repo_by_id[rid]["oss_license"] = detected_lic
            print(
                f"  [archive] {rid:28s} | {astat['file_count']:4d} files | "
                f"{astat['archive_bytes'] // 1024:4d} KB | {repo_by_id[rid]['oss_license']}"
            )

    # 4) Build all task rows (validating buggy failure + clean symptom capture)
    print(f"[wave41] Building {len(tasks)} task rows across {len(repos)} repos...")
    seen_task_ids: set[str] = set()
    for ts in tasks:
        tid = str(ts["id"])
        assert tid not in seen_task_ids, f"Duplicate task id: {tid}"
        seen_task_ids.add(tid)

    def _build_one(ts: dict[str, Any]) -> dict[str, Any]:
        rid = str(ts["repo_id"])
        rm = repo_by_id[rid]
        arch_rel = f"runs/{WAVE_NAME}/archives/{rid}.tar.gz"
        return build_task_row(
            rm,
            ts,
            repo_dirs[rid],
            arch_rel,
            int(archive_stats[rid]["file_count"]),
        )

    built_rows: list[dict[str, Any]] = []
    build_errors: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_build_one, ts): ts["id"] for ts in tasks}
        for fut in concurrent.futures.as_completed(futs):
            tid = futs[fut]
            try:
                row = fut.result()
                built_rows.append(row)
                print(
                    f"  [built] {row['id']:38s} | {row['split']:5s} | {row['language']:10s} | "
                    f"{row['bug_scope']:12s} | {row['workspace_file_count']:4d}f"
                )
            except Exception as exc:
                build_errors.append((tid, str(exc)))
                print(f"  [BUILD_ERR] {tid}: {exc}")

    if build_errors:
        raise RuntimeError(f"{len(build_errors)} task(s) failed to build: {[e[0] for e in build_errors]}")

    # Deterministic sort by task order in specs
    order_map = {str(ts["id"]): idx for idx, ts in enumerate(tasks)}
    built_rows.sort(key=lambda r: order_map[str(r["id"])])

    train_rows = [r for r in built_rows if r["split"] == "train"]
    eval_rows = [r for r in built_rows if r["split"] == "eval"]

    # Strict train/eval repo disjointness check
    train_repo_set = {norm_repo(r["oss_repo"]) for r in train_rows}
    eval_repo_set = {norm_repo(r["oss_repo"]) for r in eval_rows}
    train_eval_overlap = sorted(train_repo_set & eval_repo_set)
    if train_eval_overlap:
        raise RuntimeError(f"Train/eval repo leak detected: {train_eval_overlap}")

    # Write JSONL outputs
    with TRAIN_PATH.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with EVAL_PATH.open("w", encoding="utf-8") as fh:
        for r in eval_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[wave41] Wrote {len(train_rows)} train rows and {len(eval_rows)} eval rows.")

    # 5) CRITICAL: Delete ALL `/tmp/wave41*` clones BEFORE final live verification!
    removed_tmp = cleanup_temp_clones()
    remaining_tmp = [str(p) for p in Path("/tmp").glob("wave41*")]
    if remaining_tmp:
        raise RuntimeError(f"Failed to clean /tmp/wave41* before verification: {remaining_tmp}")
    print(f"[wave41] Cleaned all /tmp/wave41* paths before live verification: {removed_tmp}")

    # Reload from disk to verify persisted JSONL + archives standalone!
    reloaded_train = [json.loads(ln) for ln in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    reloaded_eval = [json.loads(ln) for ln in EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    reloaded_all = reloaded_train + reloaded_eval

    # 6) 100% Live LargeRepoExecLoopEnv Verification (gold single-shot + multi-turn + negative rejection)
    print(f"[wave41] Running 100% live LargeRepoExecLoopEnv verification on {len(reloaded_all)} rows...")
    ver_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_verify_one_row_live, r) for r in reloaded_all]
        for fut in concurrent.futures.as_completed(futs):
            vr = fut.result()
            ver_results.append(vr)
            status = "PASS" if (vr["single_ok"] and vr["multiturn_ok"] and vr["neg_rejected"]) else "FAIL"
            print(
                f"  [live:{status}] {vr['id']:38s} | single={vr['single_ok']} mt={vr['multiturn_ok']} "
                f"neg={vr['neg_rejected']} | pub={vr['pub_tests']}t hid={vr['hid_tests']}t | {vr['tree_total_files']}f"
            )

    single_pass = sum(1 for v in ver_results if v["single_ok"])
    mt_pass = sum(1 for v in ver_results if v["multiturn_ok"])
    neg_pass = sum(1 for v in ver_results if v["neg_rejected"])
    live_failures = [
        v for v in ver_results if not (v["single_ok"] and v["multiturn_ok"] and v["neg_rejected"])
    ]

    # 7) SFT Hygiene & TmlV0Renderer 65K Dry-Run
    hygiene = audit_sft_hygiene(reloaded_all)
    if skip_dry_run:
        tml_dry = {"skipped": True, "passed": True, "max_turn1_prompt_tokens": 0, "max_total_tokens": 0}
    else:
        print("[wave41] Running TmlV0Renderer 65K dry-run (max_turn1_prompt_tokens <= 8000)...")
        tml_dry = run_tml_v0_dry_run(TRAIN_PATH, EVAL_PATH)
        print(
            f"  [tml_v0] passed={tml_dry['passed']} "
            f"max_turn1_prompt_tokens={tml_dry['max_turn1_prompt_tokens']} "
            f"max_total_tokens={tml_dry['max_total_tokens']}"
        )

    # 8) Compile comprehensive audit.json
    file_counts = sorted(int(archive_stats[rid]["file_count"]) for rid in archive_stats)
    min_files = min(file_counts) if file_counts else 0
    median_files = int(statistics.median(file_counts)) if file_counts else 0
    max_files = max(file_counts) if file_counts else 0

    lic_by_repo = Counter(repo_by_id[rid]["oss_license"] for rid in repo_by_id)
    lic_by_row = Counter(r["oss_license"] for r in reloaded_all)
    lang_train = Counter(r["language"] for r in reloaded_train)
    lang_eval = Counter(r["language"] for r in reloaded_eval)
    scope_train = Counter(r["bug_scope"] for r in reloaded_train)
    scope_eval = Counter(r["bug_scope"] for r in reloaded_eval)

    alien_found = sorted({r["language"] for r in reloaded_all if r["language"].lower() in BANNED_ALIEN_LANGS})
    zero_leaks = (
        len(repo_overlaps) == 0
        and len(commit_overlaps) == 0
        and len(train_eval_overlap) == 0
        and len(alien_found) == 0
    )

    all_passed = (
        zero_leaks
        and min_files >= MIN_REPO_FILES
        and single_pass == len(reloaded_all)
        and mt_pass == len(reloaded_all)
        and neg_pass == len(reloaded_all)
        and bool(hygiene["passed"])
        and bool(tml_dry["passed"])
        and len(remaining_tmp) == 0
    )

    audit: dict[str, Any] = {
        "wave": WAVE_NAME,
        "schema": SCHEMA_NAME,
        "verifier_kind": VERIFIER_KIND,
        "passed": all_passed,
        "zero_leaks": zero_leaks,
        "counts": {
            "total_rows": len(reloaded_all),
            "train_rows": len(reloaded_train),
            "eval_rows": len(reloaded_eval),
            "total_repos": len(repo_by_id),
            "train_repos": len(train_repo_set),
            "eval_repos": len(eval_repo_set),
        },
        "repo_file_counts": {
            "min_files": min_files,
            "median_files": median_files,
            "max_files": max_files,
            "min_files_requirement": MIN_REPO_FILES,
            "meets_min_files": min_files >= MIN_REPO_FILES,
            "total_archive_bytes": sum(int(a["archive_bytes"]) for a in archive_stats.values()),
            "per_repo": {
                rid: {
                    "oss_repo": repo_by_id[rid]["oss_repo"],
                    "oss_commit": repo_by_id[rid]["oss_commit"],
                    "oss_license": repo_by_id[rid]["oss_license"],
                    "language": repo_by_id[rid]["language"],
                    "split": repo_by_id[rid]["split"],
                    "file_count": int(archive_stats[rid]["file_count"]),
                    "archive_bytes": int(archive_stats[rid]["archive_bytes"]),
                    "archive_path": f"runs/{WAVE_NAME}/archives/{rid}.tar.gz",
                }
                for rid in sorted(repo_by_id.keys())
            },
        },
        "language_distribution": {
            "train": dict(sorted(lang_train.items())),
            "eval": dict(sorted(lang_eval.items())),
            "total": dict(sorted((lang_train + lang_eval).items())),
        },
        "bug_scope_distribution": {
            "train": dict(sorted(scope_train.items())),
            "eval": dict(sorted(scope_eval.items())),
            "total": dict(sorted((scope_train + scope_eval).items())),
        },
        "license_distribution": {
            "by_repo": dict(sorted(lic_by_repo.items())),
            "by_row": dict(sorted(lic_by_row.items())),
        },
        "provenance": {
            "scan_stats": scan_stats,
            "frozen_repo_overlaps": repo_overlaps,
            "frozen_commit_overlaps": commit_overlaps,
            "train_eval_repo_overlaps": train_eval_overlap,
            "alien_lang_bench_languages_found": alien_found,
            "tmp_wave41_removed_before_verify": removed_tmp,
            "tmp_wave41_remaining": remaining_tmp,
        },
        "live_verification": {
            "total_rows": len(reloaded_all),
            "gold_single_shot_passed": single_pass,
            "gold_single_shot_rate": round(single_pass / max(1, len(reloaded_all)), 4),
            "gold_multiturn_passed": mt_pass,
            "gold_multiturn_rate": round(mt_pass / max(1, len(reloaded_all)), 4),
            "negative_buggy_rejected": neg_pass,
            "negative_buggy_rejection_rate": round(neg_pass / max(1, len(reloaded_all)), 4),
            "min_public_tests_executed": min((v["pub_tests"] for v in ver_results), default=0),
            "min_hidden_tests_executed": min((v["hid_tests"] for v in ver_results), default=0),
            "failures": live_failures[:10],
        },
        "sft_hygiene": hygiene,
        "tml_v0_dry_run": tml_dry,
    }

    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[wave41] Audit written to {AUDIT_PATH}")
    print(
        f"[wave41] SUMMARY: passed={all_passed} zero_leaks={zero_leaks} "
        f"rows={len(reloaded_train)}/{len(reloaded_eval)} "
        f"repos={len(train_repo_set)}/{len(eval_repo_set)} "
        f"files(min/med/max)={min_files}/{median_files}/{max_files} "
        f"live_gold={single_pass}/{len(reloaded_all)} live_mt={mt_pass}/{len(reloaded_all)} "
        f"live_neg={neg_pass}/{len(reloaded_all)} "
        f"max_turn1_tok={tml_dry.get('max_turn1_prompt_tokens')}"
    )
    if not all_passed:
        raise RuntimeError(f"Wave 41 audit FAILED! See {AUDIT_PATH}")
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and audit Wave 41 large real-OSS repos.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel build/verify workers.")
    parser.add_argument("--skip-dry-run", action="store_true", help="Skip TmlV0Renderer dry-run.")
    args = parser.parse_args(argv)
    build_and_audit(max_workers=args.workers, skip_dry_run=args.skip_dry_run)
    return 0


__all__ = [
    "AUDIT_PATH",
    "ARCHIVES_DIR",
    "EVAL_PATH",
    "MAX_TURN1_PROMPT_TOKENS",
    "MIN_REPO_FILES",
    "OUT_DIR",
    "SCHEMA_NAME",
    "TRAIN_PATH",
    "VERIFIER_KIND",
    "WAVE_NAME",
    "build_and_audit",
    "build_multiturn_gold_trajectory",
    "build_negative_wrong_patch",
    "scan_frozen_runs_repos_and_commits",
    "verify_wave41_prediction",
]


if __name__ == "__main__":
    raise SystemExit(main())
