"""Shared real-OSS shallow-clone harvester, chronological `strace -f` real-I/O pair builder,
Dafny verifier probe, and incremental shard writer for Wave 22 (Lean 4 & Dafny Real-OSS Corpus)
and the disjoint frozen held-out benchmark `FormalExecBench v1`.

Enforces strict 0-overlap on `oss_repo` against ALL earlier frozen benchmarks AND earlier waves
(Waves 17A, 17B, 18, 19, 20B, 21), as well as strict 0-overlap between Wave 22 train and
`FormalExecBench v1`.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Iterator

from wave19_oss_lib import (
    clone_oss_repo as _w19_clone_oss_repo,
    export_real_io_pair as _w19_export_real_io_pair,
    export_real_io_task as _w19_export_real_io_task,
    extract_oss_repo,
    json_compact,
    read_oss_files,
    read_shard,
    sha256_text,
    write_shard,
)
from wave21_oss_lib import WAVE21_EXCLUDED_REFS

_REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE22_TRAIN_NAME = "wave22-formal-oss"
WAVE22_EVAL_NAME = "formal-exec-bench-v1"
TRAIN_SHARDS_DIR = _REPO_ROOT / "runs" / WAVE22_TRAIN_NAME / "shards"
EVAL_SHARDS_DIR = _REPO_ROOT / "runs" / WAVE22_EVAL_NAME / "shards"

WAVE22_EXCLUDED_REFS = [
    *WAVE21_EXCLUDED_REFS,
    _REPO_ROOT / "runs" / "wave21-targeted-oss" / "wave21-targeted-oss.jsonl",
    _REPO_ROOT / "runs" / "wave18-spec-to-exec" / "wave18-spec-to-exec.jsonl",
    _REPO_ROOT / "runs" / "wave18b-spec-to-exec-v2" / "wave18b-spec-to-exec-v2.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "wave16-typedfp-longpolyglot.jsonl",
    _REPO_ROOT / "runs" / "wave15-deep-oss-fullstack" / "wave15-deep-oss-fullstack.jsonl",
    _REPO_ROOT / "runs" / "wave14-zig-osswasm" / "wave14-zig-osswasm.jsonl",
    _REPO_ROOT / "runs" / "wave13a-tcl-awk" / "wave13a-tcl-awk.jsonl",
    _REPO_ROOT / "runs" / "wave13b-targeted-bottlenecks" / "wave13b-targeted-bottlenecks.jsonl",
    _REPO_ROOT / "runs" / "wave13c-wasm-lua-jq" / "wave13c-wasm-lua-jq.jsonl",
]

_CACHED_W22_EXCLUDED: set[str] | None = None


def get_wave22_excluded_repos() -> set[str]:
    global _CACHED_W22_EXCLUDED
    if _CACHED_W22_EXCLUDED is not None:
        return _CACHED_W22_EXCLUDED
    repos: set[str] = set()
    for rp in WAVE22_EXCLUDED_REFS:
        if not rp.is_file():
            continue
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rr = extract_oss_repo(json.loads(s))
                if rr:
                    repos.add(rr)
    _CACHED_W22_EXCLUDED = repos
    return repos


@contextmanager
def clone_oss_repo(
    repo: str,
    *,
    ref: str | None = None,
    timeout_s: int = 60,
    check_disjoint: bool = True,
) -> Iterator[tuple[Path, dict[str, Any]]]:
    if check_disjoint and repo.strip().lower() in get_wave22_excluded_repos():
        raise RuntimeError(
            f"Wave 22 disjointness violation: {repo} is already used in frozen benchmarks or earlier waves!"
        )
    with _w19_clone_oss_repo(repo, ref=ref, timeout_s=timeout_s, check_disjoint=False) as res:
        yield res


def _resolve_dafny_bin() -> str:
    for cand in (Path.home() / ".local/bin/dafny", Path.home() / ".local/opt/dafny/dafny"):
        if cand.is_file():
            return str(cand)
    found = shutil.which("dafny")
    if found:
        return found
    raise RuntimeError("dafny binary not found")


def verify_dafny_files(
    files: dict[str, str],
    target_rels: list[str],
    *,
    timeout_s: float = 45.0,
) -> tuple[bool, str]:
    """Run `dafny verify --standard-libraries --allow-warnings` on selected files in a temp sandbox."""
    dafny_bin = _resolve_dafny_bin()
    with tempfile.TemporaryDirectory(prefix="w22-dfy-verify-") as td:
        root = Path(td)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        cmd = [
            dafny_bin,
            "verify",
            "--standard-libraries",
            "--allow-warnings",
            *(str(root / r) for r in target_rels),
        ]
        try:
            cp = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        out = (cp.stdout + "\n" + cp.stderr).strip()
        last_line = [ln.strip() for ln in out.splitlines() if ln.strip()][-1:] or [""]
        return cp.returncode == 0, last_line[0][:240]


def export_real_io_pair(
    task_a: dict[str, Any],
    task_b: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    pair_id: str,
    track: str,
    wave: str = WAVE22_TRAIN_NAME,
    handover_a: bool = False,
    handover_b: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = _w19_export_real_io_pair(
        task_a,
        task_b,
        oss_meta=oss_meta,
        oss_files=oss_files,
        pair_id=pair_id,
        track=track,
        wave=wave,
        handover_a=handover_a,
        handover_b=handover_b,
    )
    for row, role in zip(rows, ("base", "counterfactual")):
        meta = row.setdefault("metadata", {})
        meta["pair_id"] = pair_id
        meta["pair_role"] = role
        if extra_meta:
            meta.update(extra_meta)
    return rows


def export_real_io_task(
    task: dict[str, Any],
    *,
    oss_meta: dict[str, Any],
    oss_files: list[str],
    pair_id: str,
    pair_role: str,
    track: str,
    wave: str = WAVE22_TRAIN_NAME,
    enable_handover: bool = False,
    handover_summary: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = _w19_export_real_io_task(
        task,
        oss_meta=oss_meta,
        oss_files=oss_files,
        pair_id=pair_id,
        pair_role=pair_role,
        track=track,
        wave=wave,
        enable_handover=enable_handover,
        handover_summary=handover_summary,
    )
    meta = row.setdefault("metadata", {})
    meta["pair_id"] = pair_id
    meta["pair_role"] = pair_role
    if extra_meta:
        meta.update(extra_meta)
    return row


__all__ = [
    "EVAL_SHARDS_DIR",
    "TRAIN_SHARDS_DIR",
    "WAVE22_EVAL_NAME",
    "WAVE22_EXCLUDED_REFS",
    "WAVE22_TRAIN_NAME",
    "clone_oss_repo",
    "export_real_io_pair",
    "export_real_io_task",
    "extract_oss_repo",
    "get_wave22_excluded_repos",
    "json_compact",
    "read_oss_files",
    "read_shard",
    "sha256_text",
    "verify_dafny_files",
    "write_shard",
]
