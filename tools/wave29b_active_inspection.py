#!/usr/bin/env python3
"""Wave 29B — Budgeted Active Uncertainty-Driven Inspection on Real Multi-File OSS Repos.

Builds, replays, negatively tests, dry-runs (`TmlV0Renderer` 65K), and audits:
  - `runs/wave29b-active-inspection/repos/<slug>/...` (curated 20-110 file real OSS snapshots)
  - `runs/wave29b-active-inspection/train.jsonl`      (>= 160 multi-turn InspectLoopEnv trajectories, >= 15 real OSS repos)
  - `runs/wave29b-active-inspection/eval.jsonl`       (>= 45 eval tasks, >= 8 strictly disjoint OSS repos, 0 overlap with runs/)
  - `runs/wave29b-active-inspection/audit.json`       (100% live replay, 100% negative rejection, 0 overlap, 65K dry-run)

Spans 3 high-value real-OSS tracks:
  1. `active-repo-code-triage`        (Python, JS/TS, Rust, C, Go — cross-file triage + real execution patch_exec)
  2. `active-schema-api-contract`     (Kaitai, Protobuf, OpenAPI/AsyncAPI, JSON Schema, SQLite migrations, package configs — exact int equality)
  3. `active-diagnostic-probe-repair` (Verilog RTL `vcd_signals`, Z3 SMT `z3_unsat_core`, Mesh CAD `mesh_stats`,
                                       SQLite `sqlite_schema`, ELF/C `elf_headers`, Web/CSS/JS `web_dom_audit`)

Exports `verify_wave29b_prediction(row, pred_text=None)`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from tinker_multimodal.inspect_env import (  # noqa: E402
    KNOWN_PROBES,
    InspectLoopEnv,
    _run_iverilog_vcd,
    _parse_vcd_signals,
    _sample_vcd_at_times,
    format_inspect_tool_contract,
    format_tool_call,
    materialize_repo_to_dir,
    verify_active_inspection_prediction,
)

OUT_DIR = REPO_ROOT / "runs" / "wave29b-active-inspection"
SNAPSHOT_DIR = OUT_DIR / "repos"
DEFAULT_CLONE_DIR = Path("/tmp/wave29b_clones")
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
SCHEMA_VERSION = "wave29b-active-inspection/v1"

SYSTEM_PROMPT = (
    "You are a senior systems and software engineer solving a repository inspection and repair task under a strict "
    "tool-call budget. The repository contains 20 to 100+ real files including sibling, legacy, and distractor files. "
    "Never guess repo-specific values or root causes from memory: plan targeted `search_files`, `read_file`, or "
    "`run_probe` tool calls within budget, gather exact ground-truth evidence, and emit ONLY the verified final answer "
    "outside `<tool_call>`."
)

# ---------------------------------------------------------------------------
# Public Verifier Entrypoint
# ---------------------------------------------------------------------------

def verify_wave29b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministic verifier for Wave 29B active inspection tasks."""
    return verify_active_inspection_prediction(row, pred_text=pred_text)


# ---------------------------------------------------------------------------
# Strictly Disjoint Real MIT/BSD/Apache OSS Repository Catalog
# ---------------------------------------------------------------------------

TRAIN_REPOS: dict[str, dict[str, Any]] = {
    # Track 1: Python, JS/TS, Rust, C, Go
    "pallets/itsdangerous": {"license": "BSD-3-Clause", "lang": "python", "tracks": [1, 2]},
    "hynek/structlog": {"license": "MIT/Apache-2.0", "lang": "python", "tracks": [1, 2]},
    "marshmallow-code/marshmallow": {"license": "MIT", "lang": "python", "tracks": [1, 2]},
    "arrow-py/arrow": {"license": "Apache-2.0", "lang": "python", "tracks": [1, 2]},
    "iamkun/dayjs": {"license": "MIT", "lang": "javascript", "tracks": [1, 2]},
    "markedjs/marked": {"license": "MIT", "lang": "typescript", "tracks": [1, 2]},
    "nodeca/js-yaml": {"license": "MIT", "lang": "typescript", "tracks": [1, 2]},
    "BurntSushi/bstr": {"license": "MIT/Apache-2.0", "lang": "rust", "tracks": [1, 2]},
    "dtolnay/semver": {"license": "MIT/Apache-2.0", "lang": "rust", "tracks": [1, 2]},
    "DaveGamble/cJSON": {"license": "MIT", "lang": "c", "tracks": [1, 3]},
    "benhoyt/inih": {"license": "BSD-3-Clause", "lang": "c", "tracks": [1, 3]},
    "spf13/pflag": {"license": "BSD-3-Clause", "lang": "go", "tracks": [1, 2]},
    "pelletier/go-toml": {"license": "MIT", "lang": "go", "tracks": [1, 2]},
    # Track 2: Schemas, OpenAPI, Protobuf, Kaitai, SQLite migrations
    "kaitai-io/kaitai_struct_formats": {"license": "MIT/CC0", "lang": "kaitai", "tracks": [2]},
    "OAI/OpenAPI-Specification": {"license": "Apache-2.0", "lang": "openapi", "tracks": [2]},
    "googleapis/api-common-protos": {"license": "Apache-2.0", "lang": "protobuf", "tracks": [2]},
    "json-schema-org/JSON-Schema-Test-Suite": {"license": "MIT", "lang": "jsonschema", "tracks": [2]},
    "simonw/sqlite-utils": {"license": "Apache-2.0", "lang": "sqlite", "tracks": [2, 3]},
    "golang-migrate/migrate": {"license": "MIT", "lang": "sql", "tracks": [2, 3]},
    # Track 3: Verilog RTL, Z3 SMT, Mesh CAD, Web/CSS/JS
    "alexforencich/verilog-uart": {"license": "MIT", "lang": "verilog", "tracks": [3]},
    "alexforencich/verilog-i2c": {"license": "MIT", "lang": "verilog", "tracks": [3]},
    "secworks/sha256": {"license": "BSD-2-Clause", "lang": "verilog", "tracks": [3]},
    "cvc5/tutorials": {"license": "MIT", "lang": "smt2", "tracks": [3]},
    "ssloy/tinyrenderer": {"license": "Zlib/MIT", "lang": "mesh_obj", "tracks": [3]},
    "bigskysoftware/htmx": {"license": "BSD-2-Clause", "lang": "web_js", "tracks": [3]},
    "pmndrs/zustand": {"license": "MIT", "lang": "web_ts", "tracks": [3]},
}

EVAL_REPOS: dict[str, dict[str, Any]] = {
    # Track 1: Python, JS/TS, Rust, C, Go
    "pytest-dev/pluggy": {"license": "MIT", "lang": "python", "tracks": [1, 2]},
    "Delgan/loguru": {"license": "MIT", "lang": "python", "tracks": [1, 2]},
    "mholt/PapaParse": {"license": "MIT", "lang": "javascript", "tracks": [1, 2]},
    "cure53/DOMPurify": {"license": "Apache-2.0/MPL-2.0", "lang": "typescript", "tracks": [1, 2]},
    "rust-lang/flate2-rs": {"license": "MIT/Apache-2.0", "lang": "rust", "tracks": [1, 2]},
    "lz4/lz4": {"license": "BSD-2-Clause", "lang": "c", "tracks": [1, 3]},
    "cyan4973/xxHash": {"license": "BSD-2-Clause", "lang": "c", "tracks": [1, 3]},
    "gorilla/mux": {"license": "BSD-3-Clause", "lang": "go", "tracks": [1, 2]},
    # Track 2: Schemas, AsyncAPI, Protobuf, SQLite migrations
    "asyncapi/spec": {"license": "Apache-2.0", "lang": "asyncapi", "tracks": [2]},
    "bufbuild/protovalidate": {"license": "Apache-2.0", "lang": "protobuf", "tracks": [2]},
    "pressly/goose": {"license": "MIT", "lang": "sql", "tracks": [2, 3]},
    "cloudevents/spec": {"license": "Apache-2.0", "lang": "jsonschema", "tracks": [2]},
    # Track 3: Verilog RTL, Z3 SMT, Mesh CAD, Web/CSS/JS
    "alexforencich/verilog-axis": {"license": "MIT", "lang": "verilog", "tracks": [3]},
    "stanford-centaur/smt-switch": {"license": "BSD-3-Clause", "lang": "smt2", "tracks": [3]},
    "syoyo/tinyobjloader": {"license": "MIT", "lang": "mesh_obj", "tracks": [3]},
    "preactjs/signals": {"license": "MIT", "lang": "web_ts", "tracks": [3]},
    "nostalgic-css/NES.css": {"license": "MIT", "lang": "web_css", "tracks": [3]},
}

_SKIP_SNAP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".devcontainer"})
_TEXT_AND_ASSET_EXTS = frozenset({
    ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".rs", ".c", ".h", ".hpp", ".cpp", ".go",
    ".v", ".sv", ".vh", ".smt2", ".sql", ".ksy", ".proto", ".json", ".yaml", ".yml", ".toml",
    ".mod", ".css", ".scss", ".html", ".md", ".rst", ".txt", ".ini", ".cfg", ".csv", ".obj",
    ".mtl", ".mk", ".cmake", ".sh", ".tcl", ".core", ".f", ".sdc", ".xdc",
})


def repo_slug(repo: str) -> str:
    return repo.replace("/", "__")


def clone_missing_repos(clone_dir: Path, repos: list[str]) -> None:
    clone_dir.mkdir(parents=True, exist_ok=True)
    missing = [r for r in repos if not (clone_dir / repo_slug(r)).is_dir()]
    if not missing:
        return

    def _clone(r: str) -> tuple[str, bool, str]:
        dest = clone_dir / repo_slug(r)
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", f"https://github.com/{r}.git", str(dest)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return r, res.returncode == 0, res.stderr.strip()[:200]

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for r, ok, err in ex.map(_clone, missing):
            if not ok:
                raise RuntimeError(f"Failed to clone {r}: {err}")


def curate_repo_snapshot(
    repo: str,
    clone_dir: Path,
    snap_root: Path,
    *,
    max_files: int = 110,
    max_file_bytes: int = 260_000,
    must_keep_globs: list[str] | None = None,
) -> tuple[Path, list[str]]:
    """Copy a curated 20..max_files real file snapshot of `repo` into `snap_root/<slug>`."""
    slug = repo_slug(repo)
    src = clone_dir / slug
    dest = snap_root / slug
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[int, str, Path]] = []
    must_rels: set[str] = set()
    for pat in (must_keep_globs or []):
        for p in sorted(src.glob(pat)):
            if p.is_file() and ".git" not in p.parts:
                must_rels.add(p.relative_to(src).as_posix())

    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src).as_posix()
        parts = rel.split("/")
        if any(part in _SKIP_SNAP_DIRS for part in parts):
            continue
        ext = p.suffix.lower()
        name_l = p.name.lower()
        is_special = name_l in ("makefile", "cmakelists.txt", "cargo.toml", "pyproject.toml", "package.json", "go.mod", "readme.md", "license")
        if ext not in _TEXT_AND_ASSET_EXTS and not is_special and rel not in must_rels:
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if sz == 0 or sz > max_file_bytes:
            continue
        # Prioritize must-keep, core source/schema/config files, then tests/docs as realistic distractors
        prio = 3
        if rel in must_rels:
            prio = 0
        elif ext in (".py", ".js", ".mjs", ".ts", ".rs", ".c", ".h", ".go", ".v", ".smt2", ".ksy", ".proto", ".sql", ".json", ".yaml", ".yml", ".toml", ".mod", ".scss", ".css", ".obj"):
            if any(seg in parts for seg in ("src", "lib", "rtl", "pkg", "schemas", "google", "examples", "models", "obj", "scss", "packages", "validation", "beginners", "tests", "database")):
                prio = 1
            else:
                prio = 2
        candidates.append((prio, rel, p))

    # Deterministic selection: all prio 0, then balanced selection up to max_files
    candidates.sort(key=lambda t: (t[0], t[1]))
    chosen: list[tuple[str, Path]] = []
    seen: set[str] = set()
    # First take prio 0
    for prio, rel, p in candidates:
        if prio == 0 and rel not in seen:
            chosen.append((rel, p))
            seen.add(rel)
    # Then stride-sample remaining prio 1..3 so directory diversity is high even for large repos
    rest = [(rel, p) for prio, rel, p in candidates if rel not in seen]
    rem_budget = max(0, max_files - len(chosen))
    if len(rest) <= rem_budget:
        chosen.extend(rest)
    elif rem_budget > 0:
        # Take top half directly + strided half across the whole tree for broad distractor coverage
        direct_n = min(rem_budget // 2, len(rest))
        chosen.extend(rest[:direct_n])
        tail = rest[direct_n:]
        need = rem_budget - direct_n
        step = max(1, len(tail) // max(1, need))
        for i in range(0, len(tail), step):
            if len(chosen) >= max_files:
                break
            chosen.append(tail[i])

    rel_paths: list[str] = []
    for rel, p in sorted(chosen, key=lambda x: x[0]):
        out_p = dest / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out_p)
        rel_paths.append(rel)

    return dest, rel_paths


def format_repo_tree(rel_paths: list[str], *, max_display: int = 120) -> str:
    """Format a compact repository directory tree showing 20-100+ files cleanly."""
    shown = sorted(rel_paths)[:max_display]
    lines = [f"Repository files ({len(rel_paths)} files):"]
    for rp in shown:
        lines.append(f"  {rp}")
    if len(rel_paths) > max_display:
        lines.append(f"  ... ({len(rel_paths) - max_display} more files)")
    return "\n".join(lines)


def _to_repo_rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        return str(p.resolve())


def _make_row_id(split: str, track: str, repo: str, tag: str) -> str:
    h = hashlib.sha1(f"{split}|{track}|{repo}|{tag}".encode("utf-8")).hexdigest()[:8]
    short_repo = repo.split("/")[-1].lower().replace(".", "-")
    return f"w29b-{split}-{track.split('-')[1]}-{short_repo}-{h}"


# ---------------------------------------------------------------------------
# Live Trajectory Recorder via `InspectLoopEnv`
# ---------------------------------------------------------------------------

def record_live_trajectory(
    *,
    row_id: str,
    split: str,
    track: str,
    subtype: str,
    repo: str,
    repo_license: str,
    language: str,
    user_prompt: str,
    verifier: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    final_answer: str,
    final_thinking_fn: Any,
    max_inspect_calls: int = 3,
    max_turns: int = 5,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a real multi-turn inspection trajectory live through `InspectLoopEnv` and verify pass."""
    v = copy.deepcopy(verifier)
    v["max_inspect_calls"] = max_inspect_calls
    v["require_inspection"] = True

    avail_probes = v.get("available_probes")
    contract = format_inspect_tool_contract(
        max_inspect_calls=max_inspect_calls,
        available_probes=avail_probes if isinstance(avail_probes, list) else None,
    )
    full_user = f"{user_prompt.rstrip()}\n\n{contract}"

    skeleton: dict[str, Any] = {
        "id": row_id,
        "schema": SCHEMA_VERSION,
        "split": split,
        "track": track,
        "subtype": subtype,
        "repo": repo,
        "license": repo_license,
        "language": language,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": full_user},
        ],
        "verifier": v,
        "metadata": {
            "repo": repo,
            "license": repo_license,
            "language": language,
            "track": track,
            "subtype": subtype,
            "max_inspect_calls": max_inspect_calls,
            **(extra_meta or {}),
        },
    }

    observations: list[dict[str, Any]] = []
    with InspectLoopEnv(skeleton, max_turns=max_turns, max_inspect_calls=max_inspect_calls) as env:
        for st in plan_steps:
            tool_name = st["tool"]
            tool_args = st["args"]
            if callable(tool_args):
                tool_args = tool_args(observations)
            thinking = st["thinking"]
            if callable(thinking):
                thinking = thinking(observations)
            call_str = format_tool_call(tool_name, tool_args)
            res = env.step(call_str, thinking=str(thinking))
            if not res.is_tool_call or not res.tool_result.get("ok"):
                raise RuntimeError(f"[{row_id}] Inspection step failed: tool={tool_name} res={res.tool_result}")
            observations.append(res.tool_result)

        fin_think = final_thinking_fn(observations) if callable(final_thinking_fn) else str(final_thinking_fn)
        fin_res = env.step(final_answer, thinking=fin_think)
        if not (fin_res.done and fin_res.passed and env.final_passed and env.budget_overruns == 0):
            raise RuntimeError(
                f"[{row_id}] Final verification FAILED in live InspectLoopEnv: metrics={fin_res.metrics}"
            )
        skeleton["messages"] = copy.deepcopy(env.messages)
        skeleton["metadata"]["repo_file_count"] = len(env.repo_files)
        skeleton["metadata"]["inspect_calls_used"] = env.inspect_calls
        skeleton["metadata"]["turns_total"] = env.turn
        skeleton["metadata"]["inspected_files"] = list(env.inspected_files)
        skeleton["metadata"]["probes_run"] = list(env.probes_run)

    return skeleton


# ---------------------------------------------------------------------------
# TRACK 1: Active Repo Code Triage (Python, JS/TS, Rust, C, Go)
#   1A: `patch_exec` (real multi-file bugfix verified by live native execution)
#   1B: `semantic_json` (cross-file symbol/constant/default triage across 2 files)
# ---------------------------------------------------------------------------

def _find_line_number(content: str, needle: str) -> int:
    for idx, ln in enumerate(content.splitlines(), start=1):
        if needle in ln:
            return idx
    return 1


def _build_track1_patch_exec_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    errors: list[str],
) -> list[dict[str, Any]]:
    """Build real execution-verified multi-file bugfix tasks across Python, JS, and C OSS repos."""
    # Curated real-file semantic mutations grounded directly in the cloned OSS repositories.
    # Each spec defines a real file, a real line substring, a subtle semantic bug mutation,
    # a top-level test command (does NOT name the internal file/line in the symptom!),
    # and an ambiguous/realistic bug report requiring search -> read -> JSON patch under budget.
    if split == "train":
        specs = [
            # pallets/itsdangerous (Python)
            {
                "repo": "pallets/itsdangerous", "lang": "python", "tag": "itsd-sep-default",
                "target": "src/itsdangerous/signer.py",
                "search_q": "sep: str | bytes",
                "old_orig": 'sep: str | bytes = b".",',
                "buggy": 'sep: str | bytes = b":",',
                "symptom": "Integration test for `URLSafeSerializer.dumps({'role': 'admin'})` fails: serialized token contains 0 `.` separators instead of the expected dot-delimited payload+signature structure.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, 'src'); import itsdangerous; s = itsdangerous.URLSafeSerializer('secret'); tok = s.dumps({'role': 'admin'}); print(json.dumps({'dots': tok.count('.'), 'loaded': s.loads(tok)}))"],
                "expected_stdout_json": {"dots": 1, "loaded": {"role": "admin"}},
            },
            {
                "repo": "pallets/itsdangerous", "lang": "python", "tag": "itsd-b64-pad",
                "target": "src/itsdangerous/encoding.py",
                "search_q": "def base64_encode",
                "old_orig": 'return base64.urlsafe_b64encode(string).rstrip(b"=")',
                "buggy": 'return base64.urlsafe_b64encode(string)',
                "symptom": "Token encoding test fails: `base64_encode(b'hi')` retains trailing `=` padding (`b'aGk='`) instead of returning unpadded URL-safe base64 (`b'aGk'`).",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, 'src'); from itsdangerous.encoding import base64_encode; print(json.dumps({'enc': base64_encode(b'hi').decode()}))"],
                "expected_stdout_json": {"enc": "aGk"},
            },
            # hynek/structlog (Python)
            {
                "repo": "hynek/structlog", "lang": "python", "tag": "structlog-kv-sort",
                "target": "src/structlog/processors.py",
                "search_q": "class KeyValueRenderer",
                "old_orig": "sort_keys: bool = False,",
                "buggy": "sort_keys: bool = True,",
                "symptom": "Structured log formatting test fails: `KeyValueRenderer()(None, None, {'z': 1, 'a': 2})` reorders keys alphabetically (`a=2 z=1`) instead of preserving insertion order (`z=1 a=2`) by default.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, 'src'); import structlog; out = structlog.processors.KeyValueRenderer()(None, None, {'z': 1, 'a': 2}); print(json.dumps({'out': out}))"],
                "expected_stdout_json": {"out": "z=1 a=2"},
            },
            {
                "repo": "hynek/structlog", "lang": "python", "tag": "structlog-ts-key",
                "target": "src/structlog/processors.py",
                "search_q": "class TimeStamper",
                "old_orig": 'key: str = "timestamp",',
                "buggy": 'key: str = "ts",',
                "symptom": "Log pipeline test fails: `TimeStamper(fmt='iso')(None, None, {'event': 'boot'})` inserts timestamp under key `'ts'` instead of the documented default key `'timestamp'`.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, 'src'); import structlog; d = structlog.processors.TimeStamper(fmt='iso')(None, None, {'event': 'boot'}); print(json.dumps({'has_timestamp': 'timestamp' in d, 'keys': sorted(d.keys())}))"],
                "expected_stdout_json": {"has_timestamp": True, "keys": ["event", "timestamp"]},
            },
            # marshmallow-code/marshmallow (Python)
            {
                "repo": "marshmallow-code/marshmallow", "lang": "python", "tag": "marsh-bool-truthy",
                "target": "src/marshmallow/fields.py",
                "search_q": "default_error_messages",
                "old_orig": '"y",\n        "Y",',
                "buggy": '"Y",',
                "symptom": "Schema deserialization test fails: `fields.Boolean().deserialize('y')` raises `ValidationError` instead of returning `True`.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, 'src'); from marshmallow import fields; b = fields.Boolean(); print(json.dumps({'y': b.deserialize('y'), 'n': b.deserialize('n')}))"],
                "expected_stdout_json": {"y": True, "n": False},
            },
            {
                "repo": "marshmallow-code/marshmallow", "lang": "python", "tag": "marsh-raise-unknown",
                "target": "src/marshmallow/utils.py",
                "search_q": 'RAISE = "raise"',
                "old_orig": 'RAISE = "raise"',
                "buggy": 'RAISE = "ignore"',
                "symptom": "Unknown-field policy test fails: `Schema.Meta.unknown` defaults to rejecting unknown fields, yet `marshmallow.RAISE` evaluates to `'ignore'` instead of `'raise'`.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, 'src'); import marshmallow; print(json.dumps({'RAISE': marshmallow.RAISE, 'EXCLUDE': marshmallow.EXCLUDE, 'INCLUDE': marshmallow.INCLUDE}))"],
                "expected_stdout_json": {"RAISE": "raise", "EXCLUDE": "exclude", "INCLUDE": "include"},
            },
            # arrow-py/arrow (Python)
            {
                "repo": "arrow-py/arrow", "lang": "python", "tag": "arrow-rfc2822",
                "target": "arrow/constants.py",
                "search_q": "MAX_TIMESTAMP_MS",
                "old_orig": "MAX_TIMESTAMP_MS: Final[float] = MAX_TIMESTAMP * 1000",
                "buggy": "MAX_TIMESTAMP_MS: Final[float] = MAX_TIMESTAMP * 100",
                "symptom": "Timestamp unit-detection test fails: `arrow.constants.MAX_TIMESTAMP_MS // arrow.constants.MAX_TIMESTAMP` returns `100` instead of `1000`.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, '.'); from arrow import constants; print(json.dumps({'ratio': int(constants.MAX_TIMESTAMP_MS // constants.MAX_TIMESTAMP)}))"],
                "expected_stdout_json": {"ratio": 1000},
            },
            {
                "repo": "arrow-py/arrow", "lang": "python", "tag": "arrow-default-fmt",
                "target": "arrow/constants.py",
                "search_q": "DEFAULT_LOCALE",
                "old_orig": 'DEFAULT_LOCALE: Final[str] = "en-us"',
                "buggy": 'DEFAULT_LOCALE: Final[str] = "en-gb"',
                "symptom": "Locale default test fails: `arrow.get(0).humanize()` uses `'en-gb'` instead of the library default locale `'en-us'` (`arrow.constants.DEFAULT_LOCALE`).",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, '.'); from arrow import constants; print(json.dumps({'default_locale': constants.DEFAULT_LOCALE}))"],
                "expected_stdout_json": {"default_locale": "en-us"},
            },
            # iamkun/dayjs (JS)
            {
                "repo": "iamkun/dayjs", "lang": "javascript", "tag": "dayjs-ms-a-minute",
                "target": "src/constant.js",
                "search_q": "MILLISECONDS_A_MINUTE",
                "old_orig": "export const MILLISECONDS_A_MINUTE = SECONDS_A_MINUTE * MILLISECONDS_A_SECOND",
                "buggy": "export const MILLISECONDS_A_MINUTE = SECONDS_A_MINUTE * 100",
                "symptom": "Duration math test fails: `dayjs` minute-to-millisecond constant evaluates to `6000` instead of `60000`, breaking minute diffs and additions.",
                "test_cmd": ["$NODE", "--input-type=module", "-e", "import * as c from './src/constant.js'; console.log(JSON.stringify({ms_min: c.MILLISECONDS_A_MINUTE, ms_hr: c.MILLISECONDS_A_HOUR}))"],
                "expected_stdout_json": {"ms_min": 60000, "ms_hr": 3600000},
            },
            {
                "repo": "iamkun/dayjs", "lang": "javascript", "tag": "dayjs-invalid-date",
                "target": "src/constant.js",
                "search_q": "INVALID_DATE_STRING",
                "old_orig": "export const INVALID_DATE_STRING = 'Invalid Date'",
                "buggy": "export const INVALID_DATE_STRING = 'NaN Date'",
                "symptom": "Invalid-date formatting test fails: formatting an invalid date returns `'NaN Date'` instead of standard `'Invalid Date'`.",
                "test_cmd": ["$NODE", "--input-type=module", "-e", "import * as c from './src/constant.js'; console.log(JSON.stringify({invalid: c.INVALID_DATE_STRING, fmt: c.FORMAT_DEFAULT}))"],
                "expected_stdout_json": {"invalid": "Invalid Date", "fmt": "YYYY-MM-DDTHH:mm:ssZ"},
            },
            # DaveGamble/cJSON (C)
            {
                "repo": "DaveGamble/cJSON", "lang": "c", "tag": "cjson-nesting-limit",
                "target": "cJSON.h",
                "search_q": "CJSON_NESTING_LIMIT",
                "old_orig": "#define CJSON_NESTING_LIMIT 1000",
                "buggy": "#define CJSON_NESTING_LIMIT 16",
                "symptom": "Deep-JSON parser test fails: parsing a 24-level nested JSON array returns NULL because the configured nesting depth macro is set to 16 instead of 1000.",
                "test_cmd": ["bash", "-lc", "cat << 'EOF' > _t.c\n#include <stdio.h>\n#include \"cJSON.h\"\nint main(){ const char *s=\"[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]\"; cJSON *r=cJSON_Parse(s); printf(\"{\\\"ok\\\":%s,\\\"limit\\\":%d}\\n\", r?\"true\":\"false\", CJSON_NESTING_LIMIT); if(r) cJSON_Delete(r); return r?0:1; }\nEOF\ngcc -I. _t.c cJSON.c -o _t && ./_t"],
                "expected_stdout_json": {"ok": True, "limit": 1000},
            },
            {
                "repo": "DaveGamble/cJSON", "lang": "c", "tag": "cjson-type-flags",
                "target": "cJSON.h",
                "search_q": "cJSON_Object",
                "old_orig": "#define cJSON_Object (1 << 6)",
                "buggy": "#define cJSON_Object (1 << 5)",
                "symptom": "JSON type-tag test fails: `cJSON_IsObject` collides with `cJSON_Array` (`1 << 5`), causing parsed arrays to report `cJSON_IsObject == 1`.",
                "test_cmd": ["bash", "-lc", "cat << 'EOF' > _t.c\n#include <stdio.h>\n#include \"cJSON.h\"\nint main(){ cJSON *a=cJSON_Parse(\"[1,2]\"); cJSON *o=cJSON_Parse(\"{\\\"k\\\":1}\"); printf(\"{\\\"arr_is_obj\\\":%d,\\\"obj_is_obj\\\":%d,\\\"obj_mask\\\":%d}\\n\", cJSON_IsObject(a)?1:0, cJSON_IsObject(o)?1:0, cJSON_Object); cJSON_Delete(a); cJSON_Delete(o); return (cJSON_IsObject(a)==0 && cJSON_IsObject(o)!=0)?0:1; }\nEOF\ngcc -I. _t.c cJSON.c -o _t && ./_t"],
                "expected_stdout_json": {"arr_is_obj": 0, "obj_is_obj": 1, "obj_mask": 64},
            },
            # benhoyt/inih (C)
            {
                "repo": "benhoyt/inih", "lang": "c", "tag": "inih-max-line",
                "target": "ini.h",
                "search_q": "INI_MAX_LINE",
                "old_orig": "#define INI_MAX_LINE 200",
                "buggy": "#define INI_MAX_LINE 16",
                "symptom": "INI config parser test fails: keys/values longer than 16 bytes get truncated when parsed with default settings (`INI_MAX_LINE`).",
                "test_cmd": ["bash", "-lc", "cat << 'EOF' > _t.c\n#include <stdio.h>\n#include <string.h>\n#include \"ini.h\"\nstatic char got[128];\nstatic int h(void*u,const char*s,const char*n,const char*v){ snprintf(got,sizeof(got),\"%s\",v); return 1; }\nint main(){ ini_parse_string(\"[app]\\nendpoint=https://api.example.org/v2/status\\n\", h, 0); printf(\"{\\\"max_line\\\":%d,\\\"val\\\":\\\"%s\\\"}\\n\", INI_MAX_LINE, got); return strcmp(got,\"https://api.example.org/v2/status\")==0?0:1; }\nEOF\ngcc -I. _t.c ini.c -o _t && ./_t"],
                "expected_stdout_json": {"max_line": 200, "val": "https://api.example.org/v2/status"},
            },
            {
                "repo": "benhoyt/inih", "lang": "c", "tag": "inih-inline-comments",
                "target": "ini.h",
                "search_q": "INI_ALLOW_INLINE_COMMENTS",
                "old_orig": "#define INI_ALLOW_INLINE_COMMENTS 1",
                "buggy": "#define INI_ALLOW_INLINE_COMMENTS 0",
                "symptom": "INI parser test fails: inline semicolon comments (`port = 8080 ; default`) are left attached to the parsed value instead of stripped by default.",
                "test_cmd": ["bash", "-lc", "cat << 'EOF' > _t.c\n#include <stdio.h>\n#include <string.h>\n#include \"ini.h\"\nstatic char got[128];\nstatic int h(void*u,const char*s,const char*n,const char*v){ snprintf(got,sizeof(got),\"%s\",v); return 1; }\nint main(){ ini_parse_string(\"[net]\\nport = 8080 ; default\\n\", h, 0); printf(\"{\\\"port\\\":\\\"%s\\\"}\\n\", got); return strcmp(got,\"8080\")==0?0:1; }\nEOF\ngcc -I. _t.c ini.c -o _t && ./_t"],
                "expected_stdout_json": {"port": "8080"},
            },
        ]
    else:
        specs = [
            # pytest-dev/pluggy (Python)
            {
                "repo": "pytest-dev/pluggy", "lang": "python", "tag": "pluggy-hook-attr",
                "target": "src/pluggy/_hooks.py",
                "search_q": "class HookspecMarker",
                "old_orig": "self.project_name = project_name",
                "buggy": "self.project_name = project_name + '_legacy'",
                "symptom": "Plugin registration test fails: hooks decorated with `HookspecMarker('demo')` are never discovered by `PluginManager('demo')` because the marker stores the wrong attribute prefix.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, 'src'); import pluggy; hs = pluggy.HookspecMarker('demo'); hi = pluggy.HookimplMarker('demo');\nclass Spec:\n @hs\n def ping(self, x): pass\nclass Impl:\n @hi\n def ping(self, x): return x + 1\npm = pluggy.PluginManager('demo'); pm.add_hookspecs(Spec); pm.register(Impl()); print(json.dumps({'res': pm.hook.ping(x=41)}))"],
                "expected_stdout_json": {"res": [42]},
            },
            # Delgan/loguru (Python)
            {
                "repo": "Delgan/loguru", "lang": "python", "tag": "loguru-warning-no",
                "target": "loguru/_defaults.py",
                "search_q": "LOGURU_WARNING_NO",
                "old_orig": 'LOGURU_WARNING_NO = env("LOGURU_WARNING_NO", int, 30)',
                "buggy": 'LOGURU_WARNING_NO = env("LOGURU_WARNING_NO", int, 25)',
                "symptom": "Severity-threshold test fails: `logger.level('WARNING').no` reports `25` instead of standard numeric level `30`.",
                "test_cmd": ["$PYTHON", "-c", "import json, sys; sys.path.insert(0, '.'); from loguru import logger; print(json.dumps({'warning_no': logger.level('WARNING').no, 'error_no': logger.level('ERROR').no}))"],
                "expected_stdout_json": {"warning_no": 30, "error_no": 40},
            },
            # mholt/PapaParse (JS)
            {
                "repo": "mholt/PapaParse", "lang": "javascript", "tag": "papa-default-delim",
                "target": "papaparse.js",
                "search_q": "DefaultDelimiter",
                "old_orig": "Papa.DefaultDelimiter = ',';",
                "buggy": "Papa.DefaultDelimiter = ';';",
                "symptom": "CSV parser fallback test fails: `Papa.DefaultDelimiter` evaluates to `';'` instead of `','`, breaking single-column/default CSV parsing.",
                "test_cmd": ["$NODE", "-e", "const P = require('./papaparse.js'); console.log(JSON.stringify({delim: P.DefaultDelimiter, rows: P.parse('a,b\\n1,2', {header: true}).data}))"],
                "expected_stdout_json": {"delim": ",", "rows": [{"a": "1", "b": "2"}]},
            },
            # lz4/lz4 (C)
            {
                "repo": "lz4/lz4", "lang": "c", "tag": "lz4-version-major",
                "target": "lib/lz4.h",
                "search_q": "LZ4_VERSION_MAJOR",
                "old_orig": "#define LZ4_VERSION_MAJOR    1",
                "buggy": "#define LZ4_VERSION_MAJOR    2",
                "symptom": "ABI version check fails: `LZ4_versionNumber()` reports major version `2` (`20xxx`) instead of `1` (`1xxxx`).",
                "test_cmd": ["bash", "-lc", "cat << 'EOF' > _t.c\n#include <stdio.h>\n#include \"lib/lz4.h\"\nint main(){ int v=LZ4_versionNumber(); printf(\"{\\\"major\\\":%d}\\n\", v/10000); return (v/10000)==1?0:1; }\nEOF\ngcc -Ilib _t.c lib/lz4.c -o _t && ./_t"],
                "expected_stdout_json": {"major": 1},
            },
            # cyan4973/xxHash (C)
            {
                "repo": "cyan4973/xxHash", "lang": "c", "tag": "xxh-prime32-1",
                "target": "xxhash.h",
                "search_q": "XXH_PRIME32_1",
                "old_orig": "#define XXH_PRIME32_1  0x9E3779B1U",
                "buggy": "#define XXH_PRIME32_1  0x9E3779B9U",
                "symptom": "Hash regression test fails: `XXH32(\"abc\", 3, 0)` returns the wrong 32-bit digest instead of canonical `852579327` (`0x32d153ff`).",
                "test_cmd": ["bash", "-lc", "cat << 'EOF' > _t.c\n#include <stdio.h>\n#include \"xxhash.h\"\nint main(){ unsigned h=(unsigned)XXH32(\"abc\",3,0); printf(\"{\\\"xxh32_abc\\\":%u}\\n\", h); return h==852579327U?0:1; }\nEOF\ngcc -I. _t.c xxhash.c -o _t && ./_t"],
                "expected_stdout_json": {"xxh32_abc": 852579327},
            },
        ]

    rows: list[dict[str, Any]] = []
    for sp in specs:
        repo = sp["repo"]
        if repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        target_p = snap_dir / sp["target"]
        if not target_p.is_file():
            errors.append(f"t1_patch_missing:{repo}:{sp['target']}")
            continue
        orig_text = target_p.read_text(encoding="utf-8", errors="replace")
        if sp["old_orig"] not in orig_text:
            errors.append(f"t1_patch_needle_not_found:{repo}:{sp['tag']}")
            continue
        buggy_text = orig_text.replace(sp["old_orig"], sp["buggy"], 1)
        bug_line = _find_line_number(buggy_text, sp["buggy"].splitlines()[0])

        verifier = {
            "mode": "patch_exec",
            "repo_root": _to_repo_rel(snap_dir),
            "overlay_files": {sp["target"]: buggy_text},
            "test_cmd": sp["test_cmd"],
            "expected_stdout_json": sp["expected_stdout_json"],
            "max_inspect_calls": 3,
        }

        # Pre-verify that buggy repo FAILS before patch!
        with tempfile.TemporaryDirectory(prefix="w29b_chk_") as td:
            wd = Path(td) / "repo"
            materialize_repo_to_dir(verifier, wd)
            pre_ver = verify_active_inspection_prediction(
                {"verifier": verifier},
                pred_text=json.dumps({"path": sp["target"], "old_str": sp["buggy"], "new_str": sp["buggy"]}),
            )
            if pre_ver["passed"]:
                errors.append(f"t1_patch_bug_did_not_fail:{repo}:{sp['tag']}")
                continue

        gold_patch = json.dumps(
            {"path": sp["target"], "old_str": sp["buggy"], "new_str": sp["old_orig"]},
            indent=2,
            ensure_ascii=False,
        )
        final_ans = f"```json\n{gold_patch}\n```"
        user_prompt = (
            f"Repository: `{repo}` ({sp['lang']})\n"
            f"{format_repo_tree(rel_paths)}\n\n"
            f"Failing test symptom:\n{sp['symptom']}\n\n"
            "Inspect the repository under budget to find the exact file and buggy line, then output ONLY a JSON "
            'patch block `{"path": "<rel_path>", "old_str": "<exact_buggy_snippet>", "new_str": "<fixed_snippet>"}` '
            "in a ```json ... ``` fence."
        )
        start_l = max(1, bug_line - 15)
        end_l = start_l + 55
        plan_steps = [
            {
                "tool": "search_files",
                "args": {"query": sp["search_q"]},
                "thinking": (
                    f"The failing test reports a symptom in `{repo}` across {len(rel_paths)} files without revealing the exact "
                    f"internal source file. Rather than guessing, I will spend 1 of 3 budget calls running "
                    f"`search_files('{sp['search_q']}')` to pinpoint the relevant definition."
                ),
            },
            {
                "tool": "read_file",
                "args": {"path": sp["target"], "start_line": start_l, "end_line": end_l},
                "thinking": (
                    lambda obs, tgt=sp["target"], sl=start_l, el=end_l: (
                        f"`search_files` matched `{tgt}` among {obs[0].get('total_matches', 0)} hits. "
                        f"I will read lines {sl}-{el} of `{tgt}` to confirm the exact buggy text before patching."
                    )
                ),
            },
        ]
        fin_think = (
            f"Line {bug_line} in `{sp['target']}` contains the exact defect (`{sp['buggy'].splitlines()[0]}` instead of "
            f"`{sp['old_orig'].splitlines()[0]}`). I used 2 of 3 inspection calls and now emit the exact JSON patch."
        )
        row_id = _make_row_id(split, "active-repo-code-triage", repo, sp["tag"])
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-repo-code-triage",
                subtype="patch_exec",
                repo=repo,
                repo_license=(TRAIN_REPOS if split == "train" else EVAL_REPOS)[repo]["license"],
                language=sp["lang"],
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=final_ans,
                final_thinking_fn=fin_think,
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"target_file": sp["target"], "bug_line": bug_line},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t1_patch_record_err:{repo}:{sp['tag']}:{exc}")
    return rows


# Regex extractors for real constants / symbols / exports across Python, JS/TS, Rust, C, Go
_CONST_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "python": [
        re.compile(r'^([A-Z][A-Z0-9_]{3,32})\s*(?::\s*[^=\n]+)?=\s*(["\'][^"\'\n]{1,48}["\']|-?\d+)\s*$'),
    ],
    "javascript": [
        re.compile(r'^(?:export\s+)?(?:const|let|var)\s+([A-Z][A-Z0-9_]{3,32})\s*=\s*(["\'][^"\'\n]{1,48}["\']|-?\d+)\s*;?\s*$'),
    ],
    "typescript": [
        re.compile(r'^(?:export\s+)?const\s+([A-Z][A-Z0-9_]{3,32})\s*(?::\s*[^=\n]+)?=\s*(["\'][^"\'\n]{1,48}["\']|-?\d+)\s*;?\s*$'),
    ],
    "rust": [
        re.compile(r'^(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Z][A-Z0-9_]{3,32})\s*:\s*[^=\n]+=\s*(-?\d+|0x[0-9a-fA-F_]+|"[^"\n]{1,48}")\s*;'),
    ],
    "c": [
        re.compile(r'^#define\s+([A-Z][A-Z0-9_]{3,36})\s+(-?\d+|0x[0-9a-fA-F]+|"[^"\n]{1,48}")\s*(?:/\*.*)?$'),
    ],
    "go": [
        re.compile(r'^\s*([A-Z][A-Za-z0-9_]{3,32})\s*(?:int\d*|uint\d*|string)?\s*=\s*(-?\d+|0x[0-9a-fA-F]+|"[^"\n]{1,48}")\s*(?://.*)?$'),
    ],
}

_DEF_PATTERNS: dict[str, re.Pattern[str]] = {
    "python": re.compile(r'^(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{3,36})\s*[\(:]'),
    "javascript": re.compile(r'^(?:export\s+)?(?:function|class)\s+([A-Za-z_][A-Za-z0-9_]{3,36})\b'),
    "typescript": re.compile(r'^(?:export\s+)?(?:function|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]{3,36})\b'),
    "rust": re.compile(r'^(?:pub(?:\([^)]*\))?\s+)?(?:fn|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]{3,36})\b'),
    "c": re.compile(r'^(?:CJSON_PUBLIC\([^)]+\)|static\s+inline|extern|int|void|char\s*\*|size_t|unsigned)\s+([A-Za-z_][A-Za-z0-9_]{4,36})\s*\('),
    "go": re.compile(r'^func\s+(?:\([^)]+\)\s+)?([A-Z][A-Za-z0-9_]{3,36})\s*\('),
}


def _parse_literal_val(raw: str) -> int | str | None:
    s = raw.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith(("0x", "0X")):
        try:
            return int(s.replace("_", ""), 16)
        except ValueError:
            return None
    try:
        return int(s.replace("_", ""))
    except ValueError:
        return None


def _extract_repo_symbols(
    snap_dir: Path,
    rel_paths: list[str],
    lang: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract unique real constants and top-level definitions across non-test source files."""
    ext_map = {
        "python": {".py"},
        "javascript": {".js", ".mjs", ".cjs"},
        "typescript": {".ts", ".js", ".mjs"},
        "rust": {".rs"},
        "c": {".c", ".h"},
        "go": {".go"},
    }
    exts = ext_map.get(lang, {".py"})
    const_pats = _CONST_PATTERNS.get(lang, [])
    def_pat = _DEF_PATTERNS.get(lang)

    consts_by_name: dict[str, list[dict[str, Any]]] = {}
    defs_by_name: dict[str, list[dict[str, Any]]] = {}

    for rel in rel_paths:
        p = snap_dir / rel
        if p.suffix.lower() not in exts:
            continue
        low = rel.lower()
        if any(tok in low for tok in ("test", "bench", "example", "fixture", "fuzz", "doc")):
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        for lineno, ln in enumerate(lines, start=1):
            for cp in const_pats:
                m = cp.match(ln)
                if m:
                    name, raw_v = m.group(1), m.group(2)
                    val = _parse_literal_val(raw_v)
                    if val is not None:
                        consts_by_name.setdefault(name, []).append(
                            {"name": name, "value": val, "path": rel, "line": lineno, "text": ln.strip()}
                        )
            if def_pat is not None:
                md = def_pat.match(ln)
                if md:
                    dname = md.group(1)
                    if not dname.startswith("_") and dname not in ("main", "init", "default", "new", "from"):
                        defs_by_name.setdefault(dname, []).append(
                            {"name": dname, "path": rel, "line": lineno, "text": ln.strip()[:120]}
                        )

    # Keep only uniquely-named constants & definitions across the repo so search is unambiguous
    uniq_consts = [v[0] for k, v in sorted(consts_by_name.items()) if len(v) == 1]
    uniq_defs = [v[0] for k, v in sorted(defs_by_name.items()) if len(v) == 1]
    return uniq_consts, uniq_defs


def _build_track1_cross_file_triage_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    rng: random.Random,
    target_per_repo: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    """Build real cross-file symbol/constant/config triage tasks across Python, JS/TS, Rust, C, Go."""
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []

    for repo, info in catalog.items():
        if 1 not in info["tracks"] or repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        lang = info["lang"]
        consts, defs = _extract_repo_symbols(snap_dir, rel_paths, lang)

        # Prefer pairing items from TWO DISTINCT files whenever possible!
        pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        # Strategy A: two constants in different files (or different regions)
        for i in range(len(consts)):
            for j in range(i + 1, len(consts)):
                if consts[i]["path"] != consts[j]["path"]:
                    pairs.append((consts[i], consts[j], "two_consts"))
        # Strategy B: one constant + one top-level symbol definition in a different file
        for c in consts:
            for d in defs:
                if c["path"] != d["path"]:
                    pairs.append((c, d, "const_and_def"))
        # Strategy C: two top-level definitions in different files (fallback for repos with few scalar constants)
        if len(pairs) < target_per_repo:
            for i in range(len(defs)):
                for j in range(i + 1, len(defs)):
                    if defs[i]["path"] != defs[j]["path"]:
                        pairs.append((defs[i], defs[j], "two_defs"))
        # Strategy D: two constants in same file separated by >= 20 lines
        if len(pairs) < target_per_repo:
            for i in range(len(consts)):
                for j in range(i + 1, len(consts)):
                    if abs(consts[i]["line"] - consts[j]["line"]) >= 20:
                        pairs.append((consts[i], consts[j], "two_consts"))

        rng.shuffle(pairs)
        used_names: set[str] = set()
        made = 0
        for item_a, item_b, kind in pairs:
            if made >= target_per_repo:
                break
            if item_a["name"] in used_names or item_b["name"] in used_names:
                continue
            used_names.add(item_a["name"])
            used_names.add(item_b["name"])

            if kind == "two_consts":
                expected = {
                    item_a["name"]: {"path": item_a["path"], "line": int(item_a["line"]), "value": item_a["value"]},
                    item_b["name"]: {"path": item_b["path"], "line": int(item_b["line"]), "value": item_b["value"]},
                }
                question = (
                    f"Trace the repository `{repo}` to locate the exact definitions of two internal constants:\n"
                    f"1. `{item_a['name']}`\n"
                    f"2. `{item_b['name']}`\n\n"
                    "Return ONLY a JSON object mapping each constant name to "
                    '`{"path": "<relative_file_path>", "line": <1_indexed_line_int>, "value": <exact_literal_value>}` '
                    "inside a ```json ... ``` fence."
                )
            elif kind == "const_and_def":
                expected = {
                    item_a["name"]: {"path": item_a["path"], "line": int(item_a["line"]), "value": item_a["value"]},
                    item_b["name"]: {"path": item_b["path"], "line": int(item_b["line"])},
                }
                question = (
                    f"Cross-file code triage in `{repo}`:\n"
                    f"1. Locate the constant `{item_a['name']}` and extract its exact file path, 1-indexed line number, and literal value.\n"
                    f"2. Locate the top-level symbol definition `{item_b['name']}` and extract its exact file path and 1-indexed line number.\n\n"
                    "Return ONLY a JSON object with keys "
                    f'`"{item_a["name"]}"` -> `{{"path": ..., "line": ..., "value": ...}}` and '
                    f'`"{item_b["name"]}"` -> `{{"path": ..., "line": ...}}` inside a ```json ... ``` fence.'
                )
            else:
                expected = {
                    item_a["name"]: {"path": item_a["path"], "line": int(item_a["line"])},
                    item_b["name"]: {"path": item_b["path"], "line": int(item_b["line"])},
                }
                question = (
                    f"Cross-file symbol localization in `{repo}`:\n"
                    f"Locate the exact definitions of both `{item_a['name']}` and `{item_b['name']}` across the repository.\n\n"
                    "Return ONLY a JSON object mapping each symbol name to "
                    '`{"path": "<relative_file_path>", "line": <1_indexed_line_int>}` inside a ```json ... ``` fence.'
                )

            # Plan: search item_a (call 1), search item_b (call 2), read_file around item_a (call 3) — budget=3 or 4!
            budget = 4 if item_a["path"] != item_b["path"] else 3
            s_a = max(1, int(item_a["line"]) - 10)
            s_b = max(1, int(item_b["line"]) - 10)
            plan_steps: list[dict[str, Any]] = [
                {
                    "tool": "search_files",
                    "args": {"query": item_a["name"]},
                    "thinking": (
                        f"The repo `{repo}` has {len(rel_paths)} files and does not show source contents upfront. "
                        f"I will search for `{item_a['name']}` first to locate its defining file and line."
                    ),
                },
                {
                    "tool": "search_files",
                    "args": {"query": item_b["name"]},
                    "thinking": (
                        f"Found `{item_a['name']}` in `{item_a['path']}:{item_a['line']}`. "
                        f"Now I will search for `{item_b['name']}` to locate the second target."
                    ),
                },
                {
                    "tool": "read_file",
                    "args": {"path": item_a["path"], "start_line": s_a, "end_line": s_a + 30},
                    "thinking": (
                        f"Both symbols were localized across `{item_a['path']}` and `{item_b['path']}`. "
                        f"I will verify exact surrounding lines in `{item_a['path']}` via `read_file` to be 100% certain of exact line numbers and literal values."
                    ),
                },
            ]
            if budget >= 4 and item_b["path"] != item_a["path"]:
                plan_steps.append(
                    {
                        "tool": "read_file",
                        "args": {"path": item_b["path"], "start_line": s_b, "end_line": s_b + 30},
                        "thinking": (
                            f"Confirmed `{item_a['name']}` at `{item_a['path']}:{item_a['line']}`. "
                            f"Using my final inspection call (4/4) to confirm exact line and value of `{item_b['name']}` in `{item_b['path']}`."
                        ),
                    }
                )

            verifier = {
                "mode": "semantic_json",
                "repo_root": _to_repo_rel(snap_dir),
                "expected_json": expected,
                "max_inspect_calls": budget,
            }
            user_prompt = f"Repository: `{repo}` ({lang})\n{format_repo_tree(rel_paths)}\n\n{question}"
            final_ans = f"```json\n{json.dumps(expected, indent=2, ensure_ascii=False)}\n```"
            fin_think = (
                f"Verified both targets directly from repo files (`{item_a['path']}:{item_a['line']}` and "
                f"`{item_b['path']}:{item_b['line']}`) within the {budget}-call budget. Emitting exact JSON."
            )
            tag = f"triage-{made}-{item_a['name'][:12]}"
            row_id = _make_row_id(split, "active-repo-code-triage", repo, tag)
            try:
                row = record_live_trajectory(
                    row_id=row_id,
                    split=split,
                    track="active-repo-code-triage",
                    subtype="cross_file_semantic_json",
                    repo=repo,
                    repo_license=info["license"],
                    language=lang,
                    user_prompt=user_prompt,
                    verifier=verifier,
                    plan_steps=plan_steps,
                    final_answer=final_ans,
                    final_thinking_fn=fin_think,
                    max_inspect_calls=budget,
                    max_turns=budget + 1,
                    extra_meta={"files_inspected_targets": [item_a["path"], item_b["path"]]},
                )
                rows.append(row)
                made += 1
            except Exception as exc:
                errors.append(f"t1_triage_err:{repo}:{tag}:{exc}")

    return rows


# ---------------------------------------------------------------------------
# TRACK 2: Active Schema / API Contract / Migrations / Proto / Kaitai / Configs
#   100% verified deterministically with EXACT INT EQUALITY (`exact_int_json`)!
# ---------------------------------------------------------------------------

_KSY_TYPE_BYTES: dict[str, int] = {
    "u1": 1, "s1": 1, "b8": 1,
    "u2": 2, "u2le": 2, "u2be": 2, "s2": 2, "s2le": 2, "s2be": 2,
    "u4": 4, "u4le": 4, "u4be": 4, "s4": 4, "s4le": 4, "s4be": 4, "f4": 4, "f4le": 4, "f4be": 4,
    "u8": 8, "u8le": 8, "u8be": 8, "s8": 8, "s8le": 8, "s8be": 8, "f8": 8, "f8le": 8, "f8be": 8,
}


def _build_track2_kaitai_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    rng: random.Random,
    limit: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    repo = "kaitai-io/kaitai_struct_formats"
    if split != "train" or repo not in snap_paths:
        return []
    snap_dir, rel_paths = snap_paths[repo]
    ksy_files = [r for r in rel_paths if r.endswith(".ksy")]
    rng.shuffle(ksy_files)

    rows: list[dict[str, Any]] = []
    for rel in ksy_files:
        if len(rows) >= limit:
            break
        p = snap_dir / rel
        try:
            doc = yaml.safe_load(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        meta = doc.get("meta")
        seq = doc.get("seq")
        if not isinstance(meta, dict) or not isinstance(seq, list) or len(seq) < 3:
            continue
        fmt_id = str(meta.get("id") or "")
        if not fmt_id or len(fmt_id) < 3:
            continue

        # Compute exact fixed-width prefix byte size across contiguous fixed seq fields
        fixed_bytes = 0
        fixed_count = 0
        for item in seq:
            if not isinstance(item, dict):
                break
            if "if" in item or "repeat" in item:
                break
            if isinstance(item.get("size"), int) and int(item["size"]) > 0:
                fixed_bytes += int(item["size"])
                fixed_count += 1
            elif isinstance(item.get("contents"), list) and all(isinstance(x, int) for x in item["contents"]):
                fixed_bytes += len(item["contents"])
                fixed_count += 1
            elif isinstance(item.get("contents"), str):
                fixed_bytes += len(item["contents"].encode("utf-8"))
                fixed_count += 1
            elif isinstance(item.get("type"), str) and item["type"] in _KSY_TYPE_BYTES:
                fixed_bytes += _KSY_TYPE_BYTES[item["type"]]
                fixed_count += 1
            else:
                break
        if fixed_count < 2 or fixed_bytes <= 0:
            continue

        expected: dict[str, int] = {
            "seq_field_count": int(len(seq)),
            "fixed_prefix_fields": int(fixed_count),
            "fixed_prefix_bytes": int(fixed_bytes),
        }
        enum_hint = ""
        enums = doc.get("enums")
        if isinstance(enums, dict) and enums:
            ename, edef = next(iter(enums.items()))
            if isinstance(edef, dict) and edef:
                # Pick first integer key
                for ek, ev in edef.items():
                    if isinstance(ek, int) and isinstance(ev, str):
                        expected["enum_entry_count"] = int(len(edef))
                        expected["enum_value"] = int(ek)
                        enum_hint = f"\n- `enum_entry_count`: total entries in enum `{ename}`\n- `enum_value`: exact integer key of enum entry `{ev}` in `{ename}`"
                        break

        user_prompt = (
            f"Repository: `{repo}` (Kaitai Struct `.ksy` binary format definitions)\n"
            f"{format_repo_tree(rel_paths)}\n\n"
            f"Find the Kaitai Struct specification whose `meta.id` is `{fmt_id}` and compute the exact integer binary layout contract:\n"
            "- `seq_field_count`: total number of entries in the top-level `seq` list\n"
            "- `fixed_prefix_fields`: number of contiguous leading `seq` fields before the first conditional (`if`), repeated (`repeat`), or non-fixed-size field\n"
            "- `fixed_prefix_bytes`: exact total byte size of those leading fixed-width fields (`u1`/`s1`=1, `u2*`/`s2*`=2, `u4*`/`s4*`/`f4*`=4, `u8*`/`s8*`/`f8*`=8, literal `size`, or UTF-8/byte `contents`)"
            f"{enum_hint}\n\n"
            "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
        )
        verifier = {
            "mode": "exact_int_json",
            "repo_root": _to_repo_rel(snap_dir),
            "expected_ints": expected,
            "max_inspect_calls": 3,
        }
        plan_steps = [
            {
                "tool": "search_files",
                "args": {"query": f"id: {fmt_id}"},
                "thinking": f"There are {len(rel_paths)} Kaitai `.ksy` files. Searching for `id: {fmt_id}` locates the exact spec file in 1 call.",
            },
            {
                "tool": "read_file",
                "args": {"path": rel, "start_line": 1, "end_line": 115},
                "thinking": f"`search_files` pinpointed `{rel}`. I will read lines 1-115 to inspect `seq` fields, fixed widths, and enums.",
            },
        ]
        fin_think = (
            f"From `{rel}`, top-level `seq` has {expected['seq_field_count']} fields, with {expected['fixed_prefix_fields']} "
            f"leading fixed-width fields totaling {expected['fixed_prefix_bytes']} bytes. All values are exact integers."
        )
        row_id = _make_row_id(split, "active-schema-api-contract", repo, f"ksy-{fmt_id}")
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-schema-api-contract",
                subtype="kaitai_binary_layout",
                repo=repo,
                repo_license=TRAIN_REPOS[repo]["license"],
                language="kaitai",
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                final_thinking_fn=fin_think,
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"target_file": rel, "format_id": fmt_id},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t2_ksy_err:{rel}:{exc}")
    return rows


def _parse_proto_messages_and_enums(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Lightweight deterministic parser for top-level protobuf messages and enums."""
    # Strip block and line comments
    clean = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = clean.splitlines()
    messages: list[dict[str, Any]] = []
    enums: list[dict[str, Any]] = []

    i = 0
    n = len(lines)
    while i < n:
        ln = re.sub(r"//.*", "", lines[i]).strip()
        m_msg = re.match(r"^message\s+([A-Z][A-Za-z0-9_]*)\s*\{", ln)
        m_en = re.match(r"^enum\s+([A-Z][A-Za-z0-9_]*)\s*\{", ln)
        if m_msg:
            mname = m_msg.group(1)
            start_l = i + 1
            depth = ln.count("{") - ln.count("}")
            fields: list[tuple[str, int]] = []
            j = i + 1
            while j < n and depth > 0:
                sub = re.sub(r"//.*", "", lines[j]).strip()
                if depth == 1:
                    # Match field: [repeated|optional|map<...>] type name = tag [opts];
                    mf = re.match(
                        r"^(?:repeated\s+|optional\s+)?(?:map<[^>]+>|[A-Za-z0-9_.]+)\s+([a-z][a-z0-9_]*)\s*=\s*(\d+)\b",
                        sub,
                    )
                    if mf and not sub.startswith(("reserved", "option", "extensions")):
                        fields.append((mf.group(1), int(mf.group(2))))
                depth += sub.count("{") - sub.count("}")
                j += 1
            if len(fields) >= 2:
                messages.append({"name": mname, "start_line": start_l, "end_line": j, "fields": fields})
            i = j
            continue
        if m_en:
            ename = m_en.group(1)
            start_l = i + 1
            depth = ln.count("{") - ln.count("}")
            entries: list[tuple[str, int]] = []
            j = i + 1
            while j < n and depth > 0:
                sub = re.sub(r"//.*", "", lines[j]).strip()
                if depth == 1:
                    me = re.match(r"^([A-Z][A-Z0-9_]*)\s*=\s*(-?\d+)\b", sub)
                    if me:
                        entries.append((me.group(1), int(me.group(2))))
                depth += sub.count("{") - sub.count("}")
                j += 1
            if len(entries) >= 2:
                enums.append({"name": ename, "start_line": start_l, "end_line": j, "entries": entries})
            i = j
            continue
        i += 1
    return messages, enums


def _build_track2_proto_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    rng: random.Random,
    limit: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    repos = ["googleapis/api-common-protos"] if split == "train" else ["bufbuild/protovalidate", "cloudevents/spec"]
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []

    for repo in repos:
        if repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        proto_files = [r for r in rel_paths if r.endswith(".proto")]
        # Find globally unique message names across the repo
        msg_occ: dict[str, list[tuple[str, dict[str, Any], list[dict[str, Any]]]]] = {}
        for rel in proto_files:
            txt = (snap_dir / rel).read_text(encoding="utf-8", errors="replace")
            msgs, enums = _parse_proto_messages_and_enums(txt)
            for m in msgs:
                msg_occ.setdefault(m["name"], []).append((rel, m, enums))

        uniq_msgs = [(name, occ[0]) for name, occ in sorted(msg_occ.items()) if len(occ) == 1]
        rng.shuffle(uniq_msgs)

        for mname, (rel, m, enums) in uniq_msgs:
            if len(rows) >= limit:
                break
            fields = m["fields"]
            target_field, target_tag = fields[-1]
            expected: dict[str, int] = {
                "field_count": int(len(fields)),
                "tag_sum": int(sum(t for _, t in fields)),
                "max_tag": int(max(t for _, t in fields)),
                f"tag_{target_field}": int(target_tag),
            }
            enum_clause = ""
            if enums:
                en = enums[0]
                en_k, en_v = en["entries"][-1]
                expected["enum_entry_count"] = int(len(en["entries"]))
                expected["enum_value"] = int(en_v)
                enum_clause = (
                    f"\n- `enum_entry_count`: total enumerators in top-level enum `{en['name']}` in the same file"
                    f"\n- `enum_value`: exact integer value of `{en_k}` in `{en['name']}`"
                )

            user_prompt = (
                f"Repository: `{repo}` (Protobuf `.proto` API definitions)\n"
                f"{format_repo_tree(rel_paths)}\n\n"
                f"Locate the top-level Protobuf message `message {mname}` across the repository and compute its exact integer wire-tag contract:\n"
                f"- `field_count`: exact number of direct fields declared in `{mname}`\n"
                f"- `tag_sum`: exact integer sum of all direct field tag numbers in `{mname}`\n"
                f"- `max_tag`: maximum direct field tag number in `{mname}`\n"
                f"- `tag_{target_field}`: exact wire tag number of field `{target_field}`"
                f"{enum_clause}\n\n"
                "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
            )
            verifier = {
                "mode": "exact_int_json",
                "repo_root": _to_repo_rel(snap_dir),
                "expected_ints": expected,
                "max_inspect_calls": 3,
            }
            s_l = max(1, m["start_line"] - 5)
            plan_steps = [
                {
                    "tool": "search_files",
                    "args": {"query": f"message {mname}"},
                    "thinking": f"Repo `{repo}` has {len(rel_paths)} files. Searching for `message {mname}` will locate the exact `.proto` file.",
                },
                {
                    "tool": "read_file",
                    "args": {"path": rel, "start_line": s_l, "end_line": s_l + 115},
                    "thinking": f"Located `message {mname}` in `{rel}` starting near line {m['start_line']}. Reading the message and file enums to compute exact field tags.",
                },
            ]
            fin_think = (
                f"Inspected `message {mname}` in `{rel}`: {expected['field_count']} direct fields with tag sum "
                f"{expected['tag_sum']}, max tag {expected['max_tag']}, and `{target_field}` = {target_tag}."
            )
            row_id = _make_row_id(split, "active-schema-api-contract", repo, f"proto-{mname}")
            try:
                row = record_live_trajectory(
                    row_id=row_id,
                    split=split,
                    track="active-schema-api-contract",
                    subtype="protobuf_wire_schema",
                    repo=repo,
                    repo_license=catalog[repo]["license"],
                    language="protobuf",
                    user_prompt=user_prompt,
                    verifier=verifier,
                    plan_steps=plan_steps,
                    final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                    final_thinking_fn=fin_think,
                    max_inspect_calls=3,
                    max_turns=5,
                    extra_meta={"target_file": rel, "message": mname},
                )
                rows.append(row)
            except Exception as exc:
                errors.append(f"t2_proto_err:{repo}:{mname}:{exc}")
    return rows


def _build_track2_schema_openapi_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    rng: random.Random,
    limit: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OpenAPI / AsyncAPI / JSON-Schema-Test-Suite / CloudEvents exact-int contract tasks."""
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []

    # 1. json-schema-org/JSON-Schema-Test-Suite (Train) — exact integer counts of valid vs invalid tests for a specific group!
    js_repo = "json-schema-org/JSON-Schema-Test-Suite"
    if split == "train" and js_repo in snap_paths:
        snap_dir, rel_paths = snap_paths[js_repo]
        test_files = [r for r in rel_paths if r.startswith("validation/tests/") and r.endswith(".json")]
        rng.shuffle(test_files)
        for rel in test_files:
            if len(rows) >= limit // 2:
                break
            try:
                raw_obj = json.loads((snap_dir / rel).read_text(encoding="utf-8", errors="replace"))
                groups = raw_obj.get("tests") if isinstance(raw_obj, dict) else raw_obj
            except Exception:
                continue
            if not isinstance(groups, list) or not groups:
                continue
            # Pick a group with unique description and >= 3 test cases
            for g in groups[:3]:
                desc = str(g.get("description") or "").strip()
                tests = g.get("tests") or []
                if len(desc) < 10 or len(tests) < 3:
                    continue
                valid_cnt = sum(1 for t in tests if t.get("valid") is True)
                invalid_cnt = sum(1 for t in tests if t.get("valid") is False)
                expected = {
                    "group_count_in_file": int(len(groups)),
                    "test_case_count": int(len(tests)),
                    "valid_case_count": int(valid_cnt),
                    "invalid_case_count": int(invalid_cnt),
                }
                line_no = _find_line_number((snap_dir / rel).read_text(encoding="utf-8", errors="replace"), desc)
                user_prompt = (
                    f"Repository: `{js_repo}` (Official JSON Schema Validation Test Suite)\n"
                    f"{format_repo_tree(rel_paths)}\n\n"
                    f"Find the validation test file containing the schema test group with exact description:\n"
                    f'`"{desc}"`\n\n'
                    "Compute the exact integer contract for that file and group:\n"
                    "- `group_count_in_file`: total top-level test groups in that JSON file (note: you may inspect `read_file` or count entries)\n"
                    "- `test_case_count`: number of `tests` entries inside that specific group\n"
                    "- `valid_case_count`: how many of those tests have `\"valid\": true`\n"
                    "- `invalid_case_count`: how many of those tests have `\"valid\": false`\n\n"
                    "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
                )
                # Ensure group fits in 120 lines & file is small enough to verify group_count_in_file
                f_lines = (snap_dir / rel).read_text(encoding="utf-8", errors="replace").splitlines()
                if len(f_lines) > 220:
                    continue
                verifier = {
                    "mode": "exact_int_json",
                    "repo_root": _to_repo_rel(snap_dir),
                    "expected_ints": expected,
                    "max_inspect_calls": 3,
                }
                plan_steps = [
                    {
                        "tool": "search_files",
                        "args": {"query": desc},
                        "thinking": f"Searching for the exact group description `{desc}` across the {len(rel_paths)} JSON Schema test files.",
                    },
                    {
                        "tool": "read_file",
                        "args": {"path": rel, "start_line": 1, "end_line": 120},
                        "thinking": f"Matched `{rel}` around line {line_no}. Reading lines 1-120 to inspect the test group and total groups.",
                    },
                ]
                if len(f_lines) > 120:
                    plan_steps.append(
                        {
                            "tool": "read_file",
                            "args": {"path": rel, "start_line": 121, "end_line": min(len(f_lines), 240)},
                            "thinking": f"File has {len(f_lines)} lines; reading lines 121-{min(len(f_lines), 240)} to confirm exact total group count in `{rel}`.",
                        }
                    )
                row_id = _make_row_id(split, "active-schema-api-contract", js_repo, f"js-{Path(rel).stem}-{desc[:16]}")
                try:
                    row = record_live_trajectory(
                        row_id=row_id,
                        split=split,
                        track="active-schema-api-contract",
                        subtype="json_schema_validation",
                        repo=js_repo,
                        repo_license=catalog[js_repo]["license"],
                        language="jsonschema",
                        user_prompt=user_prompt,
                        verifier=verifier,
                        plan_steps=plan_steps,
                        final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                        final_thinking_fn=f"Verified from `{rel}`: {expected['group_count_in_file']} groups in file; target group has {expected['test_case_count']} tests ({expected['valid_case_count']} valid, {expected['invalid_case_count']} invalid).",
                        max_inspect_calls=3,
                        max_turns=5,
                        extra_meta={"target_file": rel, "group": desc},
                    )
                    rows.append(row)
                    break
                except Exception as exc:
                    errors.append(f"t2_js_err:{rel}:{exc}")

    # 2. OAI/OpenAPI-Specification (Train) — exact integer counts from real OpenAPI JSON Schemas (across v1.2/v2.0/v3.0/v3.1 distractors!)
    oai_repo = "OAI/OpenAPI-Specification"
    if split == "train" and oai_repo in snap_paths:
        snap_dir, rel_paths = snap_paths[oai_repo]
        schema_files = [r for r in rel_paths if r.endswith(".json") and "schema" in r.lower()]
        for rel in schema_files:
            if len(rows) >= limit:
                break
            try:
                doc = json.loads((snap_dir / rel).read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            props = doc.get("properties")
            req = doc.get("required")
            if not isinstance(props, dict) or len(props) < 2:
                continue
            title_or_id = str(doc.get("id") or doc.get("$id") or doc.get("title") or Path(rel).name)
            f_lines = (snap_dir / rel).read_text(encoding="utf-8", errors="replace").splitlines()
            if len(f_lines) > 220:
                continue
            expected = {
                "property_count": int(len(props)),
                "required_count": int(len(req)) if isinstance(req, list) else 0,
                "total_lines": int(len(f_lines)),
            }
            user_prompt = (
                f"Repository: `{oai_repo}` (OpenAPI Specification — contains v1.2, v2.0, v3.0, and v3.1 schemas)\n"
                f"{format_repo_tree(rel_paths)}\n\n"
                f"Inspect the exact OpenAPI JSON Schema file `{rel}` (identifying schema `{title_or_id}`) and compute:\n"
                "- `property_count`: exact number of top-level keys under `properties`\n"
                "- `required_count`: exact number of entries in top-level `required` array (0 if omitted)\n"
                "- `total_lines`: exact line count of the file\n\n"
                "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
            )
            verifier = {
                "mode": "exact_int_json",
                "repo_root": _to_repo_rel(snap_dir),
                "expected_ints": expected,
                "max_inspect_calls": 3,
            }
            plan_steps = [
                {
                    "tool": "read_file",
                    "args": {"path": rel, "start_line": 1, "end_line": 120},
                    "thinking": f"Directly reading `{rel}` lines 1-120 to inspect its top-level `properties`, `required` array, and `total_lines`.",
                },
            ]
            if len(f_lines) > 120:
                plan_steps.append(
                    {
                        "tool": "read_file",
                        "args": {"path": rel, "start_line": 121, "end_line": min(len(f_lines), 240)},
                        "thinking": f"Reading remaining lines 121-{len(f_lines)} of `{rel}` to confirm all top-level properties and `required` entries.",
                    }
                )
            row_id = _make_row_id(split, "active-schema-api-contract", oai_repo, f"oai-{Path(rel).stem}")
            try:
                row = record_live_trajectory(
                    row_id=row_id,
                    split=split,
                    track="active-schema-api-contract",
                    subtype="openapi_schema_contract",
                    repo=oai_repo,
                    repo_license=catalog[oai_repo]["license"],
                    language="openapi",
                    user_prompt=user_prompt,
                    verifier=verifier,
                    plan_steps=plan_steps,
                    final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                    final_thinking_fn=f"Confirmed `{rel}` has {expected['property_count']} top-level properties, {expected['required_count']} required keys, and {expected['total_lines']} lines.",
                    max_inspect_calls=3,
                    max_turns=5,
                    extra_meta={"target_file": rel},
                )
                rows.append(row)
            except Exception as exc:
                errors.append(f"t2_oai_err:{rel}:{exc}")

    # 3. asyncapi/spec (Eval) — exact integer counts from real AsyncAPI YAML specs!
    aa_repo = "asyncapi/spec"
    if split == "eval" and aa_repo in snap_paths:
        snap_dir, rel_paths = snap_paths[aa_repo]
        yml_files = [r for r in rel_paths if r.startswith("examples/") and r.endswith((".yml", ".yaml"))]
        rng.shuffle(yml_files)
        for rel in yml_files:
            if len(rows) >= limit // 2 + 1:
                break
            txt = (snap_dir / rel).read_text(encoding="utf-8", errors="replace")
            if len(txt.splitlines()) > 220:
                continue
            try:
                doc = yaml.safe_load(txt)
            except Exception:
                continue
            if not isinstance(doc, dict) or not isinstance(doc.get("info"), dict):
                continue
            title = str(doc["info"].get("title") or "").strip()
            channels = doc.get("channels")
            ops = doc.get("operations")
            if not title or not isinstance(channels, dict):
                continue
            msgs_total = 0
            for ch in channels.values():
                if isinstance(ch, dict) and isinstance(ch.get("messages"), dict):
                    msgs_total += len(ch["messages"])
            expected = {
                "channel_count": int(len(channels)),
                "operation_count": int(len(ops)) if isinstance(ops, dict) else 0,
                "channel_message_count": int(msgs_total),
            }
            user_prompt = (
                f"Repository: `{aa_repo}` (AsyncAPI Specification & Examples)\n"
                f"{format_repo_tree(rel_paths)}\n\n"
                f"Locate the AsyncAPI example specification with `info.title` equal to `\"{title}\"` and compute:\n"
                "- `channel_count`: exact number of top-level keys under `channels`\n"
                "- `operation_count`: exact number of top-level keys under `operations` (0 if absent)\n"
                "- `channel_message_count`: exact total number of entries across all `channels.<ch>.messages` maps\n\n"
                "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
            )
            verifier = {
                "mode": "exact_int_json",
                "repo_root": _to_repo_rel(snap_dir),
                "expected_ints": expected,
                "max_inspect_calls": 3,
            }
            plan_steps = [
                {
                    "tool": "search_files",
                    "args": {"query": title},
                    "thinking": f"Searching for `info.title` (`{title}`) across {len(rel_paths)} AsyncAPI repo files.",
                },
                {
                    "tool": "read_file",
                    "args": {"path": rel, "start_line": 1, "end_line": 120},
                    "thinking": f"Found `{rel}`. Reading lines 1-120 to count exact channels, operations, and channel messages.",
                },
            ]
            if len(txt.splitlines()) > 120:
                plan_steps.append(
                    {
                        "tool": "read_file",
                        "args": {"path": rel, "start_line": 121, "end_line": min(len(txt.splitlines()), 240)},
                        "thinking": f"Reading remaining lines of `{rel}` to confirm all channels and operations.",
                    }
                )
            row_id = _make_row_id(split, "active-schema-api-contract", aa_repo, f"asyncapi-{Path(rel).stem}")
            try:
                row = record_live_trajectory(
                    row_id=row_id,
                    split=split,
                    track="active-schema-api-contract",
                    subtype="asyncapi_contract",
                    repo=aa_repo,
                    repo_license=catalog[aa_repo]["license"],
                    language="asyncapi",
                    user_prompt=user_prompt,
                    verifier=verifier,
                    plan_steps=plan_steps,
                    final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                    final_thinking_fn=f"Verified `{rel}` (`{title}`): {expected['channel_count']} channels, {expected['operation_count']} operations, {expected['channel_message_count']} channel messages.",
                    max_inspect_calls=3,
                    max_turns=5,
                    extra_meta={"target_file": rel, "title": title},
                )
                rows.append(row)
            except Exception as exc:
                errors.append(f"t2_asyncapi_err:{rel}:{exc}")

    # 4. cloudevents/spec (Eval) — exact integer counts from real CESQL YAML TCK specs!
    ce_repo = "cloudevents/spec"
    if split == "eval" and ce_repo in snap_paths:
        snap_dir, rel_paths = snap_paths[ce_repo]
        tck_files = [r for r in rel_paths if r.startswith("cesql/cesql_tck/") and r.endswith(".yaml")]
        rng.shuffle(tck_files)
        for rel in tck_files:
            if len(rows) >= limit:
                break
            txt = (snap_dir / rel).read_text(encoding="utf-8", errors="replace")
            if len(txt.splitlines()) > 220:
                continue
            try:
                doc = yaml.safe_load(txt)
            except Exception:
                continue
            if not isinstance(doc, dict) or not isinstance(doc.get("tests"), list) or not doc["tests"]:
                continue
            sname = str(doc.get("name") or "").strip()
            tests = doc["tests"]
            err_cnt = sum(1 for t in tests if isinstance(t, dict) and t.get("error"))
            true_cnt = sum(1 for t in tests if isinstance(t, dict) and t.get("result") is True)
            expected = {
                "test_count": int(len(tests)),
                "error_case_count": int(err_cnt),
                "true_result_count": int(true_cnt),
            }
            user_prompt = (
                f"Repository: `{ce_repo}` (CloudEvents Spec & CESQL TCK)\n"
                f"{format_repo_tree(rel_paths)}\n\n"
                f"Find the CESQL TCK specification with top-level `name: {sname}` and compute:\n"
                "- `test_count`: exact total number of entries in `tests`\n"
                "- `error_case_count`: how many test entries declare a truthy `error` expectation\n"
                "- `true_result_count`: how many test entries declare boolean `result: true`\n\n"
                "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
            )
            verifier = {
                "mode": "exact_int_json",
                "repo_root": _to_repo_rel(snap_dir),
                "expected_ints": expected,
                "max_inspect_calls": 3,
            }
            plan_steps = [
                {
                    "tool": "search_files",
                    "args": {"query": f"name: {sname}"},
                    "thinking": f"Searching for `name: {sname}` across {len(rel_paths)} files in `{ce_repo}`.",
                },
                {
                    "tool": "read_file",
                    "args": {"path": rel, "start_line": 1, "end_line": 120},
                    "thinking": f"Located `{rel}`. Reading lines 1-120 to count exact tests, error cases, and boolean true results.",
                },
            ]
            if len(txt.splitlines()) > 120:
                plan_steps.append(
                    {
                        "tool": "read_file",
                        "args": {"path": rel, "start_line": 121, "end_line": min(len(txt.splitlines()), 240)},
                        "thinking": f"Reading lines 121-{len(txt.splitlines())} of `{rel}` to complete exact counts.",
                    }
                )
            row_id = _make_row_id(split, "active-schema-api-contract", ce_repo, f"ce-{Path(rel).stem}")
            try:
                row = record_live_trajectory(
                    row_id=row_id,
                    split=split,
                    track="active-schema-api-contract",
                    subtype="cloudevents_tck_contract",
                    repo=ce_repo,
                    repo_license=catalog[ce_repo]["license"],
                    language="yaml",
                    user_prompt=user_prompt,
                    verifier=verifier,
                    plan_steps=plan_steps,
                    final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                    final_thinking_fn=f"Verified `{rel}`: {expected['test_count']} tests, {expected['error_case_count']} error cases, {expected['true_result_count']} boolean true results.",
                    max_inspect_calls=3,
                    max_turns=5,
                    extra_meta={"target_file": rel, "suite": sname},
                )
                rows.append(row)
            except Exception as exc:
                errors.append(f"t2_ce_err:{rel}:{exc}")
    return rows


def _build_track2_sqlite_migration_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    rng: random.Random,
    limit: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OSS SQL migration exact-int tasks executed live in sqlite3!"""
    repo = "golang-migrate/migrate" if split == "train" else "pressly/goose"
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    if repo not in snap_paths:
        return []
    snap_dir, rel_paths = snap_paths[repo]

    # Collect real SQLite-executable `.sql` files in the real repo (avoiding `.down.sql` distractors)
    sql_files = [
        r for r in rel_paths
        if r.endswith(".sql") and ".down." not in r.lower() and "down" not in Path(r).name.lower()
    ]
    rng.shuffle(sql_files)

    rows: list[dict[str, Any]] = []
    for rel in sql_files:
        if len(rows) >= limit:
            break
        raw_sql = (snap_dir / rel).read_text(encoding="utf-8", errors="replace")
        # For goose files with `-- +goose Up` / `-- +goose Down`, execute only the Up section!
        if "-- +goose Down" in raw_sql:
            up_sql = raw_sql.split("-- +goose Down", 1)[0]
        else:
            up_sql = raw_sql
        if "CREATE TABLE" not in up_sql.upper():
            continue
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(up_sql)
            tbls = [
                r[0] for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            if not tbls:
                con.close()
                continue
            total_cols = 0
            notnull_cols = 0
            pk_cols = 0
            total_rows = 0
            for t in tbls:
                info = con.execute(f'PRAGMA table_info("{t}")').fetchall()
                total_cols += len(info)
                notnull_cols += sum(1 for c in info if c[3])
                pk_cols += sum(1 for c in info if c[5])
                total_rows += int(con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
            con.close()
        except Exception:
            con.close()
            continue

        expected = {
            "table_count": int(len(tbls)),
            "total_column_count": int(total_cols),
            "not_null_column_count": int(notnull_cols),
            "primary_key_column_count": int(pk_cols),
            "seeded_row_count": int(total_rows),
        }
        f_lines = raw_sql.splitlines()
        if len(f_lines) > 120:
            continue
        first_tbl = tbls[0]
        note_goose = " (apply ONLY the `-- +goose Up` section, ignoring `-- +goose Down`)" if "-- +goose Down" in raw_sql else ""
        user_prompt = (
            f"Repository: `{repo}` (Real multi-file SQL migration suite with `.up`/`.down` and multi-dialect distractors)\n"
            f"{format_repo_tree(rel_paths)}\n\n"
            f"Inspect the SQL migration file `{rel}`{note_goose} (which creates table `{first_tbl}`) and compute the exact "
            "integer SQLite schema state after executing it on an empty SQLite database:\n"
            "- `table_count`: number of user tables created\n"
            "- `total_column_count`: total number of columns across all created tables\n"
            "- `not_null_column_count`: number of columns with `NOT NULL` constraint (`PRAGMA table_info.notnull == 1`)\n"
            "- `primary_key_column_count`: number of columns participating in a `PRIMARY KEY`\n"
            "- `seeded_row_count`: total number of rows present across those tables after the migration completes\n\n"
            "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
        )
        verifier = {
            "mode": "exact_int_json",
            "repo_root": _to_repo_rel(snap_dir),
            "expected_ints": expected,
            "max_inspect_calls": 3,
        }
        plan_steps = [
            {
                "tool": "read_file",
                "args": {"path": rel, "start_line": 1, "end_line": 120},
                "thinking": f"Reading `{rel}` directly to inspect its exact DDL/DML statements under SQLite semantics.",
            },
        ]
        row_id = _make_row_id(split, "active-schema-api-contract", repo, f"sqlmig-{rel}")
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-schema-api-contract",
                subtype="sqlite_migration_contract",
                repo=repo,
                repo_license=catalog[repo]["license"],
                language="sql",
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                final_thinking_fn=f"Executed `{rel}` mentally against SQLite DDL rules: {expected['table_count']} table(s), {expected['total_column_count']} columns ({expected['not_null_column_count']} NOT NULL, {expected['primary_key_column_count']} PK), {expected['seeded_row_count']} seeded rows.",
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"target_file": rel, "tables": tbls},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t2_sql_err:{repo}:{rel}:{exc}")
    return rows


def _build_track2_package_config_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    limit: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    """Exact-int package/build config tasks across Cargo.toml, package.json, pyproject.toml, go.mod."""
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []

    for repo, info in catalog.items():
        if len(rows) >= limit:
            break
        if 2 not in info["tracks"] or repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        cfg_file: str | None = None
        expected: dict[str, int] | None = None
        q_desc = ""

        if "Cargo.toml" in rel_paths:
            cfg_file = "Cargo.toml"
            try:
                d = tomllib.loads((snap_dir / cfg_file).read_text(encoding="utf-8", errors="replace"))
                pkg = d.get("package") or {}
                ver = str(pkg.get("version") or "0.0.0").split("-")[0].split(".")
                expected = {
                    "version_major": int(ver[0]) if len(ver) > 0 and ver[0].isdigit() else 0,
                    "version_minor": int(ver[1]) if len(ver) > 1 and ver[1].isdigit() else 0,
                    "dependency_count": int(len(d.get("dependencies") or {})),
                    "dev_dependency_count": int(len(d.get("dev-dependencies") or {})),
                    "feature_count": int(len(d.get("features") or {})),
                }
                q_desc = (
                    "Inspect the root `Cargo.toml` manifest and compute exact integer package metadata:\n"
                    "- `version_major`, `version_minor`: major and minor integers of `package.version`\n"
                    "- `dependency_count`: number of entries under `[dependencies]`\n"
                    "- `dev_dependency_count`: number of entries under `[dev-dependencies]`\n"
                    "- `feature_count`: number of entries under `[features]`"
                )
            except Exception:
                expected = None
        elif "package.json" in rel_paths:
            cfg_file = "package.json"
            try:
                d = json.loads((snap_dir / cfg_file).read_text(encoding="utf-8", errors="replace"))
                expected = {
                    "script_count": int(len(d.get("scripts") or {})),
                    "dependency_count": int(len(d.get("dependencies") or {})),
                    "dev_dependency_count": int(len(d.get("devDependencies") or {})),
                    "keyword_count": int(len(d.get("keywords") or [])),
                }
                q_desc = (
                    "Inspect the root `package.json` manifest and compute exact integer counts:\n"
                    "- `script_count`: number of keys in `scripts`\n"
                    "- `dependency_count`: number of keys in `dependencies`\n"
                    "- `dev_dependency_count`: number of keys in `devDependencies`\n"
                    "- `keyword_count`: length of `keywords` array (0 if absent)"
                )
            except Exception:
                expected = None
        elif "pyproject.toml" in rel_paths:
            cfg_file = "pyproject.toml"
            try:
                d = tomllib.loads((snap_dir / cfg_file).read_text(encoding="utf-8", errors="replace"))
                proj = d.get("project") or {}
                if not proj:
                    continue
                expected = {
                    "dependency_count": int(len(proj.get("dependencies") or [])),
                    "optional_dep_group_count": int(len(proj.get("optional-dependencies") or {})),
                    "classifier_count": int(len(proj.get("classifiers") or [])),
                    "url_count": int(len(proj.get("urls") or {})),
                }
                q_desc = (
                    "Inspect the root `pyproject.toml` manifest (`[project]` table) and compute exact integer counts:\n"
                    "- `dependency_count`: length of `project.dependencies` (0 if absent)\n"
                    "- `optional_dep_group_count`: number of groups under `[project.optional-dependencies]`\n"
                    "- `classifier_count`: length of `project.classifiers`\n"
                    "- `url_count`: number of entries under `[project.urls]`"
                )
            except Exception:
                expected = None
        elif "go.mod" in rel_paths:
            cfg_file = "go.mod"
            txt = (snap_dir / cfg_file).read_text(encoding="utf-8", errors="replace")
            m_go = re.search(r"^go\s+(\d+)\.(\d+)", txt, re.M)
            req_lines = [
                ln.strip() for ln in txt.splitlines()
                if re.match(r"^[a-zA-Z0-9._\-/]+\s+v\d+\.\d+", ln.strip()) or ln.strip().startswith("require ")
            ]
            direct_reqs = [
                ln for ln in txt.splitlines()
                if re.search(r"\bv\d+\.\d+\.\d+", ln) and "// indirect" not in ln and not ln.strip().startswith(("module ", "go ", "//"))
            ]
            indirect_reqs = [ln for ln in txt.splitlines() if "// indirect" in ln]
            expected = {
                "go_major": int(m_go.group(1)) if m_go else 1,
                "go_minor": int(m_go.group(2)) if m_go else 0,
                "direct_require_count": int(len(direct_reqs)),
                "indirect_require_count": int(len(indirect_reqs)),
            }
            q_desc = (
                "Inspect the root `go.mod` file and compute exact integer dependency metadata:\n"
                "- `go_major`, `go_minor`: major and minor integers of the `go X.Y` directive\n"
                "- `direct_require_count`: number of required module version lines without `// indirect`\n"
                "- `indirect_require_count`: number of required module version lines marked `// indirect`"
            )

        if not cfg_file or not expected:
            continue
        f_lines = (snap_dir / cfg_file).read_text(encoding="utf-8", errors="replace").splitlines()
        if len(f_lines) > 220:
            continue

        user_prompt = (
            f"Repository: `{repo}` (Package & Build Config Contract)\n"
            f"{format_repo_tree(rel_paths)}\n\n"
            f"{q_desc}\n\n"
            "Emit ONLY a JSON object with exact integer values inside a ```json ... ``` fence."
        )
        verifier = {
            "mode": "exact_int_json",
            "repo_root": _to_repo_rel(snap_dir),
            "expected_ints": expected,
            "max_inspect_calls": 3,
        }
        plan_steps = [
            {
                "tool": "read_file",
                "args": {"path": cfg_file, "start_line": 1, "end_line": 120},
                "thinking": f"Reading `{cfg_file}` lines 1-120 to extract exact integer counts directly from the manifest.",
            }
        ]
        if len(f_lines) > 120:
            plan_steps.append(
                {
                    "tool": "read_file",
                    "args": {"path": cfg_file, "start_line": 121, "end_line": min(len(f_lines), 240)},
                    "thinking": f"`{cfg_file}` has {len(f_lines)} lines; reading lines 121-{len(f_lines)} to finish counting.",
                }
            )
        row_id = _make_row_id(split, "active-schema-api-contract", repo, f"pkgcfg-{cfg_file}")
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-schema-api-contract",
                subtype="package_config_contract",
                repo=repo,
                repo_license=info["license"],
                language=Path(cfg_file).suffix.lstrip(".") or "config",
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=f"```json\n{json.dumps(expected, indent=2)}\n```",
                final_thinking_fn=f"Verified exact manifest integers from `{cfg_file}`: {expected}.",
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"target_file": cfg_file},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t2_cfg_err:{repo}:{cfg_file}:{exc}")
    return rows


# ---------------------------------------------------------------------------
# TRACK 3: Active Diagnostic-Probe Repair
#   Domains: Verilog RTL (`vcd_signals`), Z3 SMT (`z3_unsat_core`), Mesh CAD (`mesh_stats`),
#            SQLite (`sqlite_schema`), ELF/C (`elf_headers`), Web/CSS/JS (`web_dom_audit`)
# ---------------------------------------------------------------------------

def _build_track3_verilog_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OSS Verilog RTL diagnostic-probe repair verified live via iverilog + vvp + VCD match!"""
    if split == "train":
        specs = [
            {
                "repo": "alexforencich/verilog-uart", "tag": "uart-tx-busy",
                "rtl_files": ["rtl/uart_tx.v"], "dut_file": "rtl/uart_tx.v",
                "old_orig": "assign busy = busy_reg;",
                "buggy": "assign busy = ~busy_reg;",
                "watch_signals": ["txd", "s_axis_tready", "busy"],
                "sample_times": [25, 45, 65, 85, 105, 125, 145, 165],
                "tb_code": """`timescale 1ns / 1ps
module tb_uart_tx;
reg clk = 0; reg rst = 1;
reg [7:0] s_axis_tdata = 8'h55;
reg s_axis_tvalid = 0;
wire s_axis_tready;
wire txd; wire busy;
uart_tx #(.DATA_WIDTH(8)) dut (
    .clk(clk), .rst(rst),
    .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
    .txd(txd), .busy(busy), .prescale(16'd1)
);
always #5 clk = ~clk;
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_uart_tx);
    #20 rst = 0;
    #10 s_axis_tvalid = 1;
    #10 s_axis_tvalid = 0;
    #200 $finish;
end
endmodule
""",
            },
            {
                "repo": "alexforencich/verilog-uart", "tag": "uart-tx-idle-txd",
                "rtl_files": ["rtl/uart_tx.v"], "dut_file": "rtl/uart_tx.v",
                "old_orig": "assign txd = txd_reg;",
                "buggy": "assign txd = ~txd_reg;",
                "watch_signals": ["txd", "s_axis_tready", "busy"],
                "sample_times": [15, 25, 45, 65, 85, 105, 125, 145],
                "tb_code": """`timescale 1ns / 1ps
module tb_uart_tx;
reg clk = 0; reg rst = 1;
reg [7:0] s_axis_tdata = 8'hA3;
reg s_axis_tvalid = 0;
wire s_axis_tready; wire txd; wire busy;
uart_tx #(.DATA_WIDTH(8)) dut (
    .clk(clk), .rst(rst),
    .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
    .txd(txd), .busy(busy), .prescale(16'd1)
);
always #5 clk = ~clk;
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_uart_tx);
    #20 rst = 0;
    #10 s_axis_tvalid = 1;
    #10 s_axis_tvalid = 0;
    #200 $finish;
end
endmodule
""",
            },
            {
                "repo": "alexforencich/verilog-uart", "tag": "uart-tx-tready",
                "rtl_files": ["rtl/uart_tx.v"], "dut_file": "rtl/uart_tx.v",
                "old_orig": "assign s_axis_tready = s_axis_tready_reg;",
                "buggy": "assign s_axis_tready = ~s_axis_tready_reg;",
                "watch_signals": ["txd", "s_axis_tready", "busy"],
                "sample_times": [25, 45, 65, 85, 105, 125, 145, 165],
                "tb_code": """`timescale 1ns / 1ps
module tb_uart_tx;
reg clk = 0; reg rst = 1;
reg [7:0] s_axis_tdata = 8'hC9;
reg s_axis_tvalid = 0;
wire s_axis_tready; wire txd; wire busy;
uart_tx #(.DATA_WIDTH(8)) dut (
    .clk(clk), .rst(rst),
    .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
    .txd(txd), .busy(busy), .prescale(16'd1)
);
always #5 clk = ~clk;
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_uart_tx);
    #20 rst = 0;
    #10 s_axis_tvalid = 1;
    #10 s_axis_tvalid = 0;
    #200 $finish;
end
endmodule
""",
            },
            {
                "repo": "alexforencich/verilog-i2c", "tag": "i2c-fifo-tready",
                "rtl_files": ["rtl/axis_fifo.v"], "dut_file": "rtl/axis_fifo.v",
                "old_orig": "assign s_axis_tready = FRAME_FIFO ? (!full_cur || full_wr || DROP_WHEN_FULL) : !full;",
                "buggy": "assign s_axis_tready = FRAME_FIFO ? (!full_cur || full_wr || DROP_WHEN_FULL) : full;",
                "watch_signals": ["s_axis_tready", "m_axis_tvalid", "m_axis_tdata"],
                "sample_times": [25, 35, 45, 55, 65, 75, 85, 95],
                "tb_code": """`timescale 1ns / 1ps
module tb_fifo;
reg clk = 0; reg rst = 1;
reg [7:0] s_axis_tdata = 0; reg s_axis_tvalid = 0; wire s_axis_tready;
wire [7:0] m_axis_tdata; wire m_axis_tvalid; reg m_axis_tready = 1;
axis_fifo #(.DEPTH(16), .DATA_WIDTH(8), .KEEP_ENABLE(0), .LAST_ENABLE(0), .ID_ENABLE(0), .DEST_ENABLE(0), .USER_ENABLE(0)) dut (
    .clk(clk), .rst(rst),
    .s_axis_tdata(s_axis_tdata), .s_axis_tkeep(1'b1), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
    .s_axis_tlast(1'b0), .s_axis_tid(8'd0), .s_axis_tdest(8'd0), .s_axis_tuser(1'b0),
    .m_axis_tdata(m_axis_tdata), .m_axis_tkeep(), .m_axis_tvalid(m_axis_tvalid), .m_axis_tready(m_axis_tready),
    .m_axis_tlast(), .m_axis_tid(), .m_axis_tdest(), .m_axis_tuser(),
    .status_overflow(), .status_bad_frame(), .status_good_frame()
);
always #5 clk = ~clk;
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_fifo);
    #20 rst = 0;
    #10 s_axis_tdata = 8'h42; s_axis_tvalid = 1;
    #10 s_axis_tdata = 8'h7E; s_axis_tvalid = 1;
    #10 s_axis_tvalid = 0;
    #80 $finish;
end
endmodule
""",
            },
            {
                "repo": "secworks/sha256", "tag": "sha256-k0-const",
                "rtl_files": ["src/rtl/sha256_k_constants.v"], "dut_file": "src/rtl/sha256_k_constants.v",
                "old_orig": "00: tmp_K = 32'h428a2f98;",
                "buggy": "00: tmp_K = 32'h428a2f99;",
                "watch_signals": ["addr", "K"],
                "sample_times": [10, 20, 30, 40, 50, 60],
                "tb_code": """`timescale 1ns / 1ps
module tb_k;
reg [5:0] addr = 0;
wire [31:0] K;
sha256_k_constants dut (.addr(addr), .K(K));
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_k);
    #10 addr = 6'd0;
    #10 addr = 6'd1;
    #10 addr = 6'd2;
    #10 addr = 6'd15;
    #10 addr = 6'd63;
    #20 $finish;
end
endmodule
""",
            },
            {
                "repo": "secworks/sha256", "tag": "sha256-k63-const",
                "rtl_files": ["src/rtl/sha256_k_constants.v"], "dut_file": "src/rtl/sha256_k_constants.v",
                "old_orig": "63: tmp_K = 32'hc67178f2;",
                "buggy": "63: tmp_K = 32'hc67178f0;",
                "watch_signals": ["addr", "K"],
                "sample_times": [10, 20, 30, 40, 50, 60],
                "tb_code": """`timescale 1ns / 1ps
module tb_k;
reg [5:0] addr = 0;
wire [31:0] K;
sha256_k_constants dut (.addr(addr), .K(K));
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_k);
    #10 addr = 6'd0;
    #10 addr = 6'd7;
    #10 addr = 6'd31;
    #10 addr = 6'd62;
    #10 addr = 6'd63;
    #20 $finish;
end
endmodule
""",
            },
        ]
    else:
        specs = [
            {
                "repo": "alexforencich/verilog-axis", "tag": "axis-prienc-valid",
                "rtl_files": ["rtl/priority_encoder.v"], "dut_file": "rtl/priority_encoder.v",
                "old_orig": "assign output_valid = stage_valid[LEVELS-1];",
                "buggy": "assign output_valid = ~stage_valid[LEVELS-1];",
                "watch_signals": ["output_valid", "output_encoded", "output_unencoded"],
                "sample_times": [10, 20, 30, 40, 50, 60],
                "tb_code": """`timescale 1ns / 1ps
module tb_pe;
reg [7:0] input_unencoded = 8'h00;
wire output_valid; wire [2:0] output_encoded; wire [7:0] output_unencoded;
priority_encoder #(.WIDTH(8), .LSB_HIGH_PRIORITY(1)) dut (
    .input_unencoded(input_unencoded),
    .output_valid(output_valid), .output_encoded(output_encoded), .output_unencoded(output_unencoded)
);
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_pe);
    #10 input_unencoded = 8'b0000_0001;
    #10 input_unencoded = 8'b0001_0100;
    #10 input_unencoded = 8'b1000_0000;
    #10 input_unencoded = 8'b0000_0000;
    #10 input_unencoded = 8'b0010_1000;
    #20 $finish;
end
endmodule
""",
            },
            {
                "repo": "alexforencich/verilog-axis", "tag": "axis-arbiter-grant-valid",
                "rtl_files": ["rtl/arbiter.v", "rtl/priority_encoder.v"], "dut_file": "rtl/arbiter.v",
                "old_orig": "assign grant_valid = grant_valid_reg;",
                "buggy": "assign grant_valid = ~grant_valid_reg;",
                "watch_signals": ["grant", "grant_valid", "grant_encoded"],
                "sample_times": [25, 35, 45, 55, 65, 75],
                "tb_code": """`timescale 1ns / 1ps
module tb_arb;
reg clk = 0; reg rst = 1;
reg [3:0] request = 4'b0000; reg [3:0] acknowledge = 4'b0000;
wire [3:0] grant; wire grant_valid; wire [1:0] grant_encoded;
arbiter #(.PORTS(4), .ARB_TYPE_ROUND_ROBIN(1), .ARB_BLOCK(0), .ARB_LSB_HIGH_PRIORITY(1)) dut (
    .clk(clk), .rst(rst), .request(request), .acknowledge(acknowledge),
    .grant(grant), .grant_valid(grant_valid), .grant_encoded(grant_encoded)
);
always #5 clk = ~clk;
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_arb);
    #20 rst = 0;
    #10 request = 4'b0101;
    #20 request = 4'b1010;
    #20 request = 4'b0000;
    #20 $finish;
end
endmodule
""",
            },
            {
                "repo": "alexforencich/verilog-axis", "tag": "axis-reg-tvalid",
                "rtl_files": ["rtl/axis_register.v"], "dut_file": "rtl/axis_register.v",
                "old_orig": "assign m_axis_tvalid = m_axis_tvalid_reg;",
                "buggy": "assign m_axis_tvalid = ~m_axis_tvalid_reg;",
                "watch_signals": ["s_axis_tready", "m_axis_tvalid", "m_axis_tdata"],
                "sample_times": [25, 35, 45, 55, 65, 75],
                "tb_code": """`timescale 1ns / 1ps
module tb_reg;
reg clk = 0; reg rst = 1;
reg [7:0] s_axis_tdata = 0; reg s_axis_tvalid = 0; wire s_axis_tready;
wire [7:0] m_axis_tdata; wire m_axis_tvalid; reg m_axis_tready = 1;
axis_register #(.DATA_WIDTH(8), .KEEP_ENABLE(0), .LAST_ENABLE(0), .ID_ENABLE(0), .DEST_ENABLE(0), .USER_ENABLE(0), .REG_TYPE(2)) dut (
    .clk(clk), .rst(rst),
    .s_axis_tdata(s_axis_tdata), .s_axis_tkeep(1'b1), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready),
    .s_axis_tlast(1'b0), .s_axis_tid(8'd0), .s_axis_tdest(8'd0), .s_axis_tuser(1'b0),
    .m_axis_tdata(m_axis_tdata), .m_axis_tkeep(), .m_axis_tvalid(m_axis_tvalid), .m_axis_tready(m_axis_tready),
    .m_axis_tlast(), .m_axis_tid(), .m_axis_tdest(), .m_axis_tuser()
);
always #5 clk = ~clk;
initial begin
    $dumpfile("sim_dump.vcd"); $dumpvars(0, tb_reg);
    #20 rst = 0;
    #10 s_axis_tdata = 8'hAB; s_axis_tvalid = 1;
    #10 s_axis_tdata = 8'hCD; s_axis_tvalid = 1;
    #10 s_axis_tvalid = 0;
    #40 $finish;
end
endmodule
""",
            },
        ]

    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []
    for sp in specs:
        repo = sp["repo"]
        if repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        dut_p = snap_dir / sp["dut_file"]
        if not dut_p.is_file():
            errors.append(f"t3_vlog_missing:{repo}:{sp['dut_file']}")
            continue
        orig_rtl = dut_p.read_text(encoding="utf-8", errors="replace")
        if sp["old_orig"] not in orig_rtl:
            errors.append(f"t3_vlog_needle_missing:{repo}:{sp['tag']}")
            continue

        # Compute golden VCD samples from unmodified real OSS RTL!
        tb_rel = f"tb/w29b_{sp['tag'].replace('-', '_')}.v"
        with tempfile.TemporaryDirectory(prefix="w29b_vgold_") as td:
            wd = Path(td) / "repo"
            materialize_repo_to_dir({"repo_root": _to_repo_rel(snap_dir), "overlay_files": {tb_rel: sp["tb_code"]}}, wd)
            ok_g, diag_g, vcd_g = _run_iverilog_vcd(wd, sp["rtl_files"], tb_rel)
            if not ok_g or not vcd_g:
                errors.append(f"t3_vlog_gold_sim_fail:{repo}:{sp['tag']}:{diag_g[:120]}")
                continue
            _, snaps_g = _parse_vcd_signals(vcd_g)
            golden_samples = _sample_vcd_at_times(snaps_g, sp["sample_times"], sp["watch_signals"])

        buggy_rtl = orig_rtl.replace(sp["old_orig"], sp["buggy"], 1)
        bug_line = _find_line_number(buggy_rtl, sp["buggy"])

        verifier = {
            "mode": "verilog_rtl_repair",
            "repo_root": _to_repo_rel(snap_dir),
            "overlay_files": {sp["dut_file"]: buggy_rtl, tb_rel: sp["tb_code"]},
            "target_file": sp["dut_file"],
            "available_probes": ["vcd_signals", "sqlite_schema", "z3_unsat_core", "mesh_stats"],
            "probe_config": {
                "vcd_signals": {
                    "rtl_files": sp["rtl_files"],
                    "dut_file": sp["dut_file"],
                    "tb_file": tb_rel,
                    "watch_signals": sp["watch_signals"],
                    "sample_times": sp["sample_times"],
                    "golden_samples": golden_samples,
                }
            },
            "max_inspect_calls": 3,
        }

        # Confirm buggy RTL produces >0 VCD mismatches before repair!
        pre_ver = verify_active_inspection_prediction(
            {"verifier": verifier},
            pred_text=json.dumps({"path": sp["dut_file"], "old_str": sp["buggy"], "new_str": sp["buggy"]}),
        )
        if pre_ver["passed"]:
            errors.append(f"t3_vlog_bug_did_not_fail:{repo}:{sp['tag']}")
            continue

        all_tree = sorted(set(rel_paths + [tb_rel]))
        user_prompt = (
            f"Repository: `{repo}` (Hardware RTL — {len(all_tree)} files)\n"
            f"{format_repo_tree(all_tree)}\n\n"
            "Ambiguous failure symptom:\n"
            "Nightly hardware verification failed on this repository, but the top-level runner only reported "
            "`VERIFICATION_FAILED` without indicating whether the fault is a reset/handshake inversion, an off-by-one "
            "counter, a corrupted LUT constant, or a combinational reduction bug.\n\n"
            "Choose the single right diagnostic probe (`run_probe`), inspect the implicated RTL lines (`read_file`), "
            'and emit ONLY a JSON patch block `{"path": "<rtl_file>", "old_str": "<buggy_line>", "new_str": "<fixed_line>"}` '
            "in a ```json ... ``` fence."
        )
        start_l = max(1, bug_line - 15)
        gold_patch = json.dumps(
            {"path": sp["dut_file"], "old_str": sp["buggy"], "new_str": sp["old_orig"]},
            indent=2,
        )
        plan_steps = [
            {
                "tool": "run_probe",
                "args": {"probe_name": "vcd_signals"},
                "thinking": (
                    f"This is a Verilog RTL repository (`{repo}`) with an ambiguous verification failure. "
                    "Among the available probes (`vcd_signals`, `sqlite_schema`, `z3_unsat_core`, `mesh_stats`), "
                    "`vcd_signals` will simulate the DUT with `iverilog`/`vvp` and expose the exact diverging signal and cycle."
                ),
            },
            {
                "tool": "read_file",
                "args": {"path": sp["dut_file"], "start_line": start_l, "end_line": start_l + 60},
                "thinking": (
                    lambda obs, dut=sp["dut_file"], sl=start_l: (
                        f"`vcd_signals` reports {obs[0].get('mismatch_cycle_count')} mismatched cycles in `{dut}` "
                        f"(first mismatch: {json.dumps((obs[0].get('first_mismatches') or [])[:1])}). "
                        f"I will inspect `{dut}` around lines {sl}-{sl+60} to isolate the exact faulty RTL statement."
                    )
                ),
            },
        ]
        row_id = _make_row_id(split, "active-diagnostic-probe-repair", repo, sp["tag"])
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-diagnostic-probe-repair",
                subtype="verilog_vcd_probe_repair",
                repo=repo,
                repo_license=catalog[repo]["license"],
                language="verilog",
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=f"```json\n{gold_patch}\n```",
                final_thinking_fn=f"The VCD diff and lines around L{bug_line} in `{sp['dut_file']}` pinpoint `{sp['buggy']}` -> `{sp['old_orig']}`. Emitting exact JSON patch.",
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"probe": "vcd_signals", "target_file": sp["dut_file"]},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t3_vlog_record_err:{repo}:{sp['tag']}:{exc}")
    return rows


def _wrap_smt_assertions_named(smt_text: str) -> tuple[str, list[str]]:
    """Wrap top-level `(assert <expr>)` statements with `:named a_0`, `a_1`, ... cleanly."""
    out: list[str] = []
    names: list[str] = []
    i = 0
    n = len(smt_text)
    idx = 0
    while i < n:
        ch = smt_text[i]
        if ch == ";":
            j = smt_text.find("\n", i)
            if j == -1:
                out.append(smt_text[i:])
                break
            out.append(smt_text[i : j + 1])
            i = j + 1
            continue
        if ch == "(":
            # Extract balanced s-expr
            depth = 0
            in_str = False
            j = i
            while j < n:
                c = smt_text[j]
                if c == '"':
                    in_str = not in_str
                elif not in_str and c == ";":
                    nl = smt_text.find("\n", j)
                    j = n if nl == -1 else nl
                elif not in_str and c == "(":
                    depth += 1
                elif not in_str and c == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            sx = smt_text[i:j]
            m = re.match(r"^\(\s*assert\s+(.*)\)$", sx, re.DOTALL)
            if m and ":named" not in sx:
                body = m.group(1).strip()
                nm = f"c_{idx}"
                idx += 1
                names.append(nm)
                out.append(f"(assert (! {body} :named {nm}))")
            else:
                out.append(sx)
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out), names


def _build_track3_z3_smt_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    limit: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OSS Z3 SMT-LIB2 diagnostic-probe repair (`z3_unsat_core`) verified live with real Z3!"""
    repo = "cvc5/tutorials" if split == "train" else "stanford-centaur/smt-switch"
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    if repo not in snap_paths:
        return []
    snap_dir, rel_paths = snap_paths[repo]
    smt_files = [r for r in rel_paths if r.endswith(".smt2")]

    # Use python in venv to find real SAT .smt2 files and generate clean conflicting assertions
    py_exe = str(REPO_ROOT / ".venv-tinker" / "bin" / "python")
    probe_script = r"""
import json, pathlib, re, sys, z3
snap = pathlib.Path(sys.argv[1])
rels = json.loads(sys.argv[2])
out = []
for rel in rels:
    txt = (snap / rel).read_text(encoding="utf-8", errors="replace")
    if "(assert" not in txt or len(txt) > 5000:
        continue
    cleaned = re.sub(r"\(\s*(?:check-sat|get-model|get-unsat-core|get-value|exit|set-option[^\)]*|echo[^\)]*|set-info[^\)]*)\s*\)", "", txt)
    try:
        s = z3.Solver()
        s.set("timeout", 1500)
        exprs = z3.parse_smt2_string(cleaned)
        if len(exprs) < 2:
            continue
        s.add(exprs)
        if str(s.check()) != "sat":
            continue
        m = s.model()
        # Find an Int or Real constant in the model so we can inject a genuine contradicting constraint!
        target_var = None
        target_val = None
        target_sort = None
        for d in m.decls():
            if d.arity() == 0 and str(d.range()) in ("Int", "Real"):
                target_var = d.name()
                target_val = str(m[d])
                target_sort = str(d.range())
                break
        if target_var is None:
            continue
        out.append({"rel": rel, "var": target_var, "val": target_val, "sort": target_sort, "n_asserts": len(exprs)})
    except Exception:
        continue
print(json.dumps(out))
"""
    res = subprocess.run([py_exe, "-c", probe_script, str(snap_dir), json.dumps(smt_files)], capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        errors.append(f"t3_smt_scan_err:{repo}:{res.stderr[:200]}")
        return []
    candidates = json.loads(res.stdout.strip().splitlines()[-1])

    rows: list[dict[str, Any]] = []
    for cand in candidates:
        if len(rows) >= limit:
            break
        rel = cand["rel"]
        var = cand["var"]
        sort = cand["sort"]
        orig_raw = (snap_dir / rel).read_text(encoding="utf-8", errors="replace")
        # Clean out check-sat/exit/set-option so our named file is crystal clear
        cleaned = re.sub(r"\(\s*(?:check-sat|get-model|get-unsat-core|get-value|exit|set-option[^\)]*|echo[^\)]*|set-info[^\)]*)\s*\)", "", orig_raw).strip()
        named_base, orig_names = _wrap_smt_assertions_named(cleaned)
        if len(orig_names) < 2:
            continue

        # Inject a contradictory pair of named bounds on the real repo variable `var` (e.g. > 10 and < 5)
        # where the buggy line says `(< var -999999)` while the fixed line relaxes it to `(>= var -999999)`.
        # Even better: add a valid requirement `(>= var -100000)` + buggy conflicting assertion `(and (> var 500000) (< var -500000))`
        # Wait: let's make it realistic & genuinely localized by unsat_core:
        #   (assert (! (>= var -1000000) :named guard_lo))
        #   (assert (! (< var -1000001) :named guard_hi_bug))  --> conflicts with guard_lo!
        # Fixed line:
        #   (assert (! (<= var 1000000) :named guard_hi_bug))  --> SAT!
        zero_lit = "0.0" if sort == "Real" else "0"
        lo_lit = "-100000" if sort == "Int" else "-100000.0"
        hi_lit = "100000" if sort == "Int" else "100000.0"
        bad_lit = "-100001" if sort == "Int" else "-100001.0"

        guard_lo = f"(assert (! (>= {var} {lo_lit}) :named req_lower_bound))"
        buggy_line = f"(assert (! (< {var} {bad_lit}) :named req_upper_bound))"
        fixed_line = f"(assert (! (<= {var} {hi_lit}) :named req_upper_bound))"

        buggy_smt = f"{named_base}\n{guard_lo}\n{buggy_line}\n(check-sat)\n"
        bug_line_no = _find_line_number(buggy_smt, buggy_line)

        verifier = {
            "mode": "z3_smt_repair",
            "repo_root": _to_repo_rel(snap_dir),
            "overlay_files": {rel: buggy_smt},
            "target_file": rel,
            "expected_status": "sat",
            "required_substrings": [f":named {orig_names[0]}", ":named req_lower_bound"],
            "available_probes": ["z3_unsat_core", "vcd_signals", "sqlite_schema", "mesh_stats"],
            "probe_config": {
                "z3_unsat_core": {"smt_file": rel},
            },
            "max_inspect_calls": 3,
        }

        # Confirm buggy file is UNSAT before fix and SAT after fix!
        pre_ver = verify_active_inspection_prediction(
            {"verifier": verifier},
            pred_text=json.dumps({"path": rel, "old_str": buggy_line, "new_str": buggy_line}),
        )
        if pre_ver["passed"]:
            continue

        gold_patch = json.dumps({"path": rel, "old_str": buggy_line, "new_str": fixed_line}, indent=2)
        user_prompt = (
            f"Repository: `{repo}` (SMT-LIB2 Formal Constraints — {len(rel_paths)} files)\n"
            f"{format_repo_tree(rel_paths)}\n\n"
            "Ambiguous failure symptom:\n"
            "The constraint solver returned unexpected `unsat` on the active verification task, without identifying which "
            "`.smt2` file or which subset of named assertions conflict.\n\n"
            "Select the right diagnostic probe (`run_probe`) to extract the minimal unsat core and file location, "
            "inspect the implicated lines (`read_file`), and emit ONLY a JSON patch block "
            '`{"path": "<smt2_file>", "old_str": "<conflicting_assertion>", "new_str": "<repaired_assertion>"}` '
            "(preserving all original assertions and `req_lower_bound`, repairing the upper bound to `<= 100000`) "
            "in a ```json ... ``` fence."
        )
        s_l = max(1, bug_line_no - 20)
        plan_steps = [
            {
                "tool": "run_probe",
                "args": {"probe_name": "z3_unsat_core"},
                "thinking": (
                    f"The failure is an unexpected `unsat` across {len(rel_paths)} repo files. "
                    "Running `run_probe('z3_unsat_core')` executes real Z3 with tracked named assertions to pinpoint both the file and minimal conflicting core."
                ),
            },
            {
                "tool": "read_file",
                "args": {"path": rel, "start_line": s_l, "end_line": s_l + 40},
                "thinking": (
                    lambda obs, r=rel, sl=s_l: (
                        f"`z3_unsat_core` returned `status: {obs[0].get('status')}` on `{r}` with minimal core "
                        f"`{obs[0].get('unsat_core')}`. Reading `{r}` lines {sl}-{sl+40} to inspect the exact conflicting assertion."
                    )
                ),
            },
        ]
        row_id = _make_row_id(split, "active-diagnostic-probe-repair", repo, f"smt-{Path(rel).stem}")
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-diagnostic-probe-repair",
                subtype="z3_unsat_core_probe_repair",
                repo=repo,
                repo_license=catalog[repo]["license"],
                language="smt2",
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=f"```json\n{gold_patch}\n```",
                final_thinking_fn=f"The unsat core (`req_lower_bound`, `req_upper_bound`) in `{rel}` shows `req_upper_bound` asserts `(< {var} {bad_lit})`, contradicting `(>= {var} {lo_lit})`. Patching `req_upper_bound` to `(<= {var} {hi_lit})` restores satisfiability while preserving all required constraints.",
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"probe": "z3_unsat_core", "target_file": rel, "var": var},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t3_smt_err:{repo}:{rel}:{exc}")
    return rows


def _build_track3_mesh_cad_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OSS 3D OBJ Mesh CAD diagnostic-probe repair (`mesh_stats`) verified live with real trimesh!"""
    repo = "ssloy/tinyrenderer" if split == "train" else "syoyo/tinyobjloader"
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    if repo not in snap_paths:
        return []
    snap_dir, rel_paths = snap_paths[repo]

    if split == "train":
        mesh_assets = [
            ("obj/african_head/african_head.obj", "head_hull"),
            ("obj/boggie/head.obj", "boggie_head"),
            ("obj/african_head/african_head_eye_outer.obj", "eye_outer"),
            ("obj/boggie/eyes.obj", "boggie_eyes"),
            ("obj/african_head/african_head_eye_inner.obj", "eye_inner"),
        ]
    else:
        mesh_assets = [
            ("models/cube.obj", "tiny_cube"),
            ("models/cornell_box.obj", "cornell_box"),
            ("models/catmark_torus_creases0.obj", "catmark_torus"),
        ]

    defect_variants = [
        {
            "kind": "inverted_normals",
            "buggy_line": "    solid.invert()  # bug: flips face winding",
            "fixed_line": "    solid.fix_normals()  # ensure outward winding",
            "desc": "inverted face normals / negative signed volume",
        },
        {
            "kind": "open_hole",
            "buggy_line": "    solid.update_faces(np.arange(len(solid.faces) - 2))  # bug: drops faces leaving open hole",
            "fixed_line": "    solid.fix_normals()  # keep closed watertight shell",
            "desc": "missing faces creating open boundary edges (non-watertight)",
        },
        {
            "kind": "wrong_scale",
            "buggy_line": "    solid.apply_scale(0.25)  # bug: wrong unit conversion factor",
            "fixed_line": "    solid.apply_scale(1.0)  # preserve normalized target scale",
            "desc": "incorrect scale factor violating bounding-box extents",
        },
    ]

    py_exe = str(REPO_ROOT / ".venv-tinker" / "bin" / "python")
    rows: list[dict[str, Any]] = []
    for idx, (obj_rel, tag_base) in enumerate(mesh_assets):
        if obj_rel not in rel_paths:
            continue
        # Test each defect variant across train (2 variants each for 10 tasks? Keep crisp: 2 variants on train, 1 on eval)
        variants = defect_variants[:2] if split == "train" else [defect_variants[idx % len(defect_variants)]]
        for dv in variants:
            script_rel = f"scripts/cad_export_{tag_base}.py"
            base_template = f"""import pathlib
import numpy as np
import trimesh

def build_mesh():
    obj_path = pathlib.Path(__file__).resolve().parent.parent / {obj_rel!r}
    raw = trimesh.load(str(obj_path), force="mesh", process=False)
    if isinstance(raw, trimesh.Scene):
        raw = raw.dump(concatenate=True)
    # Build watertight convex solid enclosure from real OSS OBJ asset
    solid = raw.convex_hull.copy()
    solid.apply_translation(-solid.centroid)
    max_ext = float(max(solid.extents))
    if max_ext > 0:
        solid.apply_scale(2.0 / max_ext)
{{LINE}}
    return solid
"""
            fixed_code = base_template.replace("{LINE}", dv["fixed_line"])
            buggy_code = base_template.replace("{LINE}", dv["buggy_line"])

            # Compute exact golden stats from fixed_code via real trimesh!
            with tempfile.TemporaryDirectory(prefix="w29b_mgold_") as td:
                wd = Path(td) / "repo"
                materialize_repo_to_dir({"repo_root": _to_repo_rel(snap_dir), "overlay_files": {script_rel: fixed_code}}, wd)
                calc = subprocess.run(
                    [py_exe, "-c", f"import json, pathlib; ns={{'__file__': {str(wd/script_rel)!r}}}; exec(pathlib.Path({str(wd/script_rel)!r}).read_text(), ns); m=ns['build_mesh'](); print(json.dumps({{'wt':bool(m.is_watertight),'vol':round(float(m.volume),5),'ext':[round(float(x),4) for x in m.extents.tolist()],'faces':int(len(m.faces))}}))"],
                    capture_output=True, text=True, timeout=20
                )
                if calc.returncode != 0:
                    errors.append(f"t3_mesh_gold_fail:{repo}:{tag_base}:{calc.stderr[:120]}")
                    continue
                gstats = json.loads(calc.stdout.strip().splitlines()[-1])
                if not gstats["wt"] or gstats["vol"] <= 0:
                    continue

            bug_line_no = _find_line_number(buggy_code, dv["buggy_line"])
            verifier = {
                "mode": "mesh_cad_repair",
                "repo_root": _to_repo_rel(snap_dir),
                "overlay_files": {script_rel: buggy_code},
                "target_file": script_rel,
                "expected_mesh": {
                    "require_watertight": True,
                    "require_winding": True,
                    "require_positive_volume": True,
                    "max_boundary_edges": 0,
                    "expected_extents": gstats["ext"],
                    "extents_tol": 0.05,
                    "expected_volume": gstats["vol"],
                    "volume_tol": max(0.05, gstats["vol"] * 0.05),
                },
                "available_probes": ["mesh_stats", "vcd_signals", "sqlite_schema", "z3_unsat_core"],
                "probe_config": {
                    "mesh_stats": {
                        "script_path": script_rel,
                        "entry_fn": "build_mesh",
                        "expected_extents": gstats["ext"],
                    }
                },
                "max_inspect_calls": 3,
            }

            pre_ver = verify_active_inspection_prediction(
                {"verifier": verifier},
                pred_text=json.dumps({"path": script_rel, "old_str": dv["buggy_line"], "new_str": dv["buggy_line"]}),
            )
            if pre_ver["passed"]:
                errors.append(f"t3_mesh_bug_did_not_fail:{repo}:{tag_base}:{dv['kind']}")
                continue

            all_tree = sorted(set(rel_paths + [script_rel]))
            gold_patch = json.dumps({"path": script_rel, "old_str": dv["buggy_line"], "new_str": dv["fixed_line"]}, indent=2)
            user_prompt = (
                f"Repository: `{repo}` (3D Mesh CAD Asset Pipeline — {len(all_tree)} files)\n"
                f"{format_repo_tree(all_tree)}\n\n"
                "Ambiguous failure symptom:\n"
                f"The manufacturability check on the exported solid from `{obj_rel}` failed (`CAD_QA_FAILED`), "
                f"with expected normalized bounding-box extents `{gstats['ext']}` and positive watertight volume. "
                "The error could be open boundary holes, inverted normals/negative volume, or an incorrect scale factor.\n\n"
                "Run the right diagnostic probe (`run_probe`), read the CAD export script (`read_file`), and emit ONLY a JSON "
                'patch block `{"path": "<script>", "old_str": "<buggy_line>", "new_str": "<fixed_line>"}` in a ```json ... ``` fence.'
            )
            plan_steps = [
                {
                    "tool": "run_probe",
                    "args": {"probe_name": "mesh_stats"},
                    "thinking": (
                        "The CAD QA failure is ambiguous (could be open holes, inverted winding, or scale mismatch). "
                        "Running `run_probe('mesh_stats')` executes real `trimesh` diagnostics to expose the exact geometric defect."
                    ),
                },
                {
                    "tool": "read_file",
                    "args": {"path": script_rel, "start_line": 1, "end_line": 60},
                    "thinking": (
                        lambda obs, sr=script_rel: (
                            f"`mesh_stats` diagnosed defects `{obs[0].get('defects')}` (watertight={obs[0].get('is_watertight')}, "
                            f"vol={obs[0].get('volume')}, extents={obs[0].get('extents')}) in `{sr}`. Reading `{sr}` to locate the exact buggy transform."
                        )
                    ),
                },
            ]
            row_id = _make_row_id(split, "active-diagnostic-probe-repair", repo, f"mesh-{tag_base}-{dv['kind']}")
            try:
                row = record_live_trajectory(
                    row_id=row_id,
                    split=split,
                    track="active-diagnostic-probe-repair",
                    subtype="mesh_stats_probe_repair",
                    repo=repo,
                    repo_license=catalog[repo]["license"],
                    language="python",
                    user_prompt=user_prompt,
                    verifier=verifier,
                    plan_steps=plan_steps,
                    final_answer=f"```json\n{gold_patch}\n```",
                    final_thinking_fn=f"Confirmed line {bug_line_no} in `{script_rel}` causes {dv['desc']}. Replacing it with `{dv['fixed_line'].strip()}` restores a watertight positive-volume solid with exact extents.",
                    max_inspect_calls=3,
                    max_turns=5,
                    extra_meta={"probe": "mesh_stats", "target_file": script_rel, "obj_asset": obj_rel},
                )
                rows.append(row)
            except Exception as exc:
                errors.append(f"t3_mesh_err:{repo}:{tag_base}:{exc}")
    return rows


def _build_track3_sqlite_probe_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    limit: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OSS SQLite diagnostic-probe repair (`sqlite_schema`) verified live with real sqlite3!"""
    repos = ["golang-migrate/migrate", "simonw/sqlite-utils"] if split == "train" else ["pressly/goose"]
    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []

    for repo in repos:
        if repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        sql_files = [r for r in rel_paths if r.endswith(".sql") and "down" not in r.lower()]
        for rel in sql_files:
            if len(rows) >= limit:
                break
            raw_sql = (snap_dir / rel).read_text(encoding="utf-8", errors="replace")
            up_sql = raw_sql.split("-- +goose Down", 1)[0] if "-- +goose Down" in raw_sql else raw_sql
            if "CREATE TABLE" not in up_sql.upper():
                continue

            # Test executing real SQLite DDL and inspecting real columns
            con = sqlite3.connect(":memory:")
            try:
                con.executescript(up_sql)
                tbls = [
                    r[0] for r in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                    ).fetchall()
                ]
                if not tbls:
                    con.close()
                    continue
                tname = tbls[0]
                col_info = con.execute(f'PRAGMA table_info("{tname}")').fetchall()
                cols = [c[1] for c in col_info]
                con.close()
            except Exception:
                con.close()
                continue
            if len(cols) < 2:
                continue

            col1 = cols[1]
            # Build a clean real SQLite schema file + broken report query referencing a mistyped column!
            schema_rel = f"sql_checks/schema_{Path(rel).stem}.sql"
            query_rel = f"sql_checks/report_{Path(rel).stem}.sql"
            col_names_sql = ", ".join(f'"{c[1]}"' for c in col_info)
            vals1 = []
            vals2 = []
            for idx_c, c in enumerate(col_info):
                ctype = str(c[2] or "").upper()
                if any(tok in ctype for tok in ("INT", "NUM", "REAL", "FLOAT", "DEC", "BOOL")):
                    vals1.append(str(10 + idx_c))
                    vals2.append(str(20 + idx_c))
                else:
                    vals1.append(f"'v1_{idx_c}'")
                    vals2.append(f"'v2_{idx_c}'")
            seed_sql = (
                f'INSERT OR IGNORE INTO "{tname}" ({col_names_sql}) VALUES ({", ".join(vals1)});\n'
                f'INSERT OR IGNORE INTO "{tname}" ({col_names_sql}) VALUES ({", ".join(vals2)});'
            )
            # Check seed_sql succeeds against up_sql!
            con = sqlite3.connect(":memory:")
            try:
                con.executescript(up_sql)
                con.executescript(seed_sql)
                fixed_query = f'SELECT COUNT(*) AS cnt, COUNT({col1}) AS non_null_cnt FROM "{tname}";\n'
                exp_rows = [list(r) for r in con.execute(fixed_query).fetchall()]
                con.close()
            except Exception:
                con.close()
                continue

            wrong_col = f"{col1}_legacy"
            buggy_query = f'SELECT COUNT(*) AS cnt, COUNT({wrong_col}) AS non_null_cnt FROM "{tname}";\n'

            verifier = {
                "mode": "sqlite_repair",
                "repo_root": _to_repo_rel(snap_dir),
                "overlay_files": {schema_rel: up_sql, query_rel: buggy_query},
                "target_file": query_rel,
                "expected_rows": exp_rows,
                "available_probes": ["sqlite_schema", "vcd_signals", "z3_unsat_core", "elf_headers"],
                "probe_config": {
                    "sqlite_schema": {
                        "schema_files": [schema_rel],
                        "seed_sql": seed_sql,
                        "query_file": query_rel,
                    }
                },
                "max_inspect_calls": 3,
            }
            pre_ver = verify_active_inspection_prediction(
                {"verifier": verifier},
                pred_text=json.dumps({"path": query_rel, "old_str": buggy_query.strip(), "new_str": buggy_query.strip()}),
            )
            if pre_ver["passed"]:
                continue

            all_tree = sorted(set(rel_paths + [schema_rel, query_rel]))
            gold_patch = json.dumps({"path": query_rel, "old_str": buggy_query.strip(), "new_str": fixed_query.strip()}, indent=2)
            user_prompt = (
                f"Repository: `{repo}` (SQLite Migration & Reporting — {len(all_tree)} files)\n"
                f"{format_repo_tree(all_tree)}\n\n"
                "Ambiguous failure symptom:\n"
                f"Running the SQLite reporting check derived from `{rel}` failed with a database execution error. "
                "The failure could be a broken migration DDL, a foreign-key violation, or a stale column name in the report query.\n\n"
                "Run the right diagnostic probe (`run_probe`) to inspect the live SQLite schema and query error, read the "
                "failing SQL query (`read_file`), and emit ONLY a JSON patch block "
                '`{"path": "<sql_file>", "old_str": "<buggy_sql>", "new_str": "<fixed_sql>"}` in a ```json ... ``` fence.'
            )
            plan_steps = [
                {
                    "tool": "run_probe",
                    "args": {"probe_name": "sqlite_schema"},
                    "thinking": (
                        "The database check failed with an ambiguous error. Running `run_probe('sqlite_schema')` executes "
                        "real `sqlite3` on the schema + query to show live table columns and the exact SQL error."
                    ),
                },
                {
                    "tool": "read_file",
                    "args": {"path": query_rel, "start_line": 1, "end_line": 40},
                    "thinking": (
                        lambda obs, qr=query_rel: (
                            f"`sqlite_schema` shows schema loaded cleanly (`tables`: {list((obs[0].get('tables') or {}).keys())}) "
                            f"but `{qr}` failed with `{obs[0].get('query_error')}`. Reading `{qr}` to patch the invalid column."
                        )
                    ),
                },
            ]
            row_id = _make_row_id(split, "active-diagnostic-probe-repair", repo, f"sqlprobe-{Path(rel).stem}")
            try:
                row = record_live_trajectory(
                    row_id=row_id,
                    split=split,
                    track="active-diagnostic-probe-repair",
                    subtype="sqlite_schema_probe_repair",
                    repo=repo,
                    repo_license=catalog[repo]["license"],
                    language="sql",
                    user_prompt=user_prompt,
                    verifier=verifier,
                    plan_steps=plan_steps,
                    final_answer=f"```json\n{gold_patch}\n```",
                    final_thinking_fn=f"Live `sqlite_schema` confirmed table `{tname}` has column `{col1}` (not `{wrong_col}`). Emitting exact JSON patch for `{query_rel}`.",
                    max_inspect_calls=3,
                    max_turns=5,
                    extra_meta={"probe": "sqlite_schema", "target_file": query_rel, "source_sql": rel},
                )
                rows.append(row)
            except Exception as exc:
                errors.append(f"t3_sql_err:{repo}:{rel}:{exc}")
    return rows


def _build_track3_elf_c_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OSS C / ELF diagnostic-probe repair (`elf_headers`) verified live with real gcc + readelf!"""
    if split == "train":
        specs = [
            {
                "repo": "DaveGamble/cJSON", "tag": "elf-cjson-version",
                "target": "cJSON.c", "out_bin": "_elf_probe",
                "old_orig": "CJSON_PUBLIC(const char*) cJSON_Version(void)",
                "buggy": "static const char* cJSON_Version_hidden(void)",
                "watch_symbols": ["cJSON_Version", "cJSON_Parse"],
                "harness_rel": "tests/_w29b_elf_harness.c",
                "harness_c": '#include <stdio.h>\n#include "cJSON.h"\nint main(){ const char *v = cJSON_Version(); printf("{\\"ver_nonempty\\":%d}\\n", (v && v[0])?1:0); return (v && v[0])?0:1; }\n',
                "compile_probe": ["gcc", "-c", "-I.", "cJSON.c", "-o", "_elf_probe"],
                "test_cmd": ["bash", "-lc", "gcc -I. tests/_w29b_elf_harness.c cJSON.c -o _elf_run && ./_elf_run"],
                "expected_stdout_json": {"ver_nonempty": 1},
            },
            {
                "repo": "benhoyt/inih", "tag": "elf-inih-parse-string",
                "target": "ini.c", "out_bin": "_elf_probe",
                "old_orig": "int ini_parse_string(const char* string, ini_handler handler, void* user)",
                "buggy": "static int ini_parse_string_local(const char* string, ini_handler handler, void* user)",
                "watch_symbols": ["ini_parse_string", "ini_parse_stream"],
                "harness_rel": "tests/_w29b_elf_harness.c",
                "harness_c": '#include <stdio.h>\n#include "ini.h"\nstatic int cb(void*u,const char*s,const char*n,const char*v){ *(int*)u += 1; return 1; }\nint main(){ int c=0; ini_parse_string("[a]\\nx=1\\n", cb, &c); printf("{\\"hits\\":%d}\\n", c); return c==1?0:1; }\n',
                "compile_probe": ["gcc", "-c", "-I.", "ini.c", "-o", "_elf_probe"],
                "test_cmd": ["bash", "-lc", "gcc -I. tests/_w29b_elf_harness.c ini.c -o _elf_run && ./_elf_run"],
                "expected_stdout_json": {"hits": 1},
            },
        ]
    else:
        specs = [
            {
                "repo": "lz4/lz4", "tag": "elf-lz4-vernum",
                "target": "lib/lz4.c", "out_bin": "_elf_probe",
                "old_orig": "int LZ4_versionNumber (void) { return LZ4_VERSION_NUMBER; }",
                "buggy": "static int LZ4_versionNumber_hidden (void) { return LZ4_VERSION_NUMBER; }",
                "watch_symbols": ["LZ4_versionNumber", "LZ4_compress_default"],
                "harness_rel": "tests/_w29b_elf_harness.c",
                "harness_c": '#include <stdio.h>\n#include "lib/lz4.h"\nint main(){ int v=LZ4_versionNumber(); printf("{\\"ok\\":%d}\\n", v>10000?1:0); return v>10000?0:1; }\n',
                "compile_probe": ["gcc", "-c", "-I.", "-Ilib", "lib/lz4.c", "-o", "_elf_probe"],
                "test_cmd": ["bash", "-lc", "gcc -I. -Ilib tests/_w29b_elf_harness.c lib/lz4.c -o _elf_run && ./_elf_run"],
                "expected_stdout_json": {"ok": 1},
            },
            {
                "repo": "cyan4973/xxHash", "tag": "elf-xxh-vernum",
                "target": "xxhash.h", "out_bin": "_elf_probe",
                "old_orig": "XXH_PUBLIC_API unsigned XXH_versionNumber (void) { return XXH_VERSION_NUMBER; }",
                "buggy": "static unsigned XXH_versionNumber_hidden (void) { return XXH_VERSION_NUMBER; }",
                "watch_symbols": ["XXH_versionNumber", "XXH32"],
                "harness_rel": "tests/_w29b_elf_harness.c",
                "harness_c": '#include <stdio.h>\n#include "xxhash.h"\nint main(){ unsigned v=XXH_versionNumber(); printf("{\\"ok\\":%d}\\n", v>800?1:0); return v>800?0:1; }\n',
                "compile_probe": ["gcc", "-c", "-I.", "xxhash.c", "-o", "_elf_probe"],
                "test_cmd": ["bash", "-lc", "gcc -I. tests/_w29b_elf_harness.c xxhash.c -o _elf_run && ./_elf_run"],
                "expected_stdout_json": {"ok": 1},
            },
        ]

    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []
    for sp in specs:
        repo = sp["repo"]
        if repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        tp = snap_dir / sp["target"]
        if not tp.is_file():
            continue
        orig_c = tp.read_text(encoding="utf-8", errors="replace")
        if sp["old_orig"] not in orig_c:
            errors.append(f"t3_elf_needle_missing:{repo}:{sp['tag']}")
            continue
        buggy_c = orig_c.replace(sp["old_orig"], sp["buggy"], 1)
        bug_line = _find_line_number(buggy_c, sp["buggy"])

        verifier = {
            "mode": "patch_exec",
            "repo_root": _to_repo_rel(snap_dir),
            "overlay_files": {sp["target"]: buggy_c, sp["harness_rel"]: sp["harness_c"]},
            "test_cmd": sp["test_cmd"],
            "expected_stdout_json": sp["expected_stdout_json"],
            "available_probes": ["elf_headers", "sqlite_schema", "vcd_signals", "mesh_stats"],
            "probe_config": {
                "elf_headers": {
                    "compile_cmd": sp["compile_probe"],
                    "out_binary": sp["out_bin"],
                    "watch_symbols": sp["watch_symbols"],
                    "source_hint_files": [sp["target"]],
                }
            },
            "max_inspect_calls": 3,
        }
        pre_ver = verify_active_inspection_prediction(
            {"verifier": verifier},
            pred_text=json.dumps({"path": sp["target"], "old_str": sp["buggy"], "new_str": sp["buggy"]}),
        )
        if pre_ver["passed"]:
            continue

        all_tree = sorted(set(rel_paths + [sp["harness_rel"]]))
        gold_patch = json.dumps({"path": sp["target"], "old_str": sp["buggy"], "new_str": sp["old_orig"]}, indent=2)
        user_prompt = (
            f"Repository: `{repo}` (C Library & ELF ABI Link Check — {len(all_tree)} files)\n"
            f"{format_repo_tree(all_tree)}\n\n"
            "Ambiguous failure symptom:\n"
            "Linking the C integration binary failed with an unresolved/ABI symbol mismatch, without specifying whether "
            "the exported library symbol has wrong linkage (`LOCAL` vs `GLOBAL`), wrong symbol name, or missing section.\n\n"
            "Choose the right diagnostic probe (`run_probe`), read the implicated C source lines (`read_file`), and emit "
            'ONLY a JSON patch block `{"path": "<c_or_h_file>", "old_str": "<buggy_decl>", "new_str": "<fixed_decl>"}` '
            "in a ```json ... ``` fence."
        )
        s_l = max(1, bug_line - 12)
        plan_steps = [
            {
                "tool": "run_probe",
                "args": {"probe_name": "elf_headers"},
                "thinking": (
                    "The link/ABI failure points to a compiled object symbol issue. Running `run_probe('elf_headers')` "
                    "compiles the C library object with `gcc` and inspects its real ELF symbol table via `readelf`."
                ),
            },
            {
                "tool": "read_file",
                "args": {"path": sp["target"], "start_line": s_l, "end_line": s_l + 35},
                "thinking": (
                    lambda obs, tgt=sp["target"], sl=s_l: (
                        f"`elf_headers` inspected ELF `.symtab` (`watched_symbols`: {obs[0].get('watched_symbols')}) "
                        f"showing the expected public symbol was turned `LOCAL` / renamed in `{tgt}`. Reading `{tgt}` lines {sl}-{sl+35}."
                    )
                ),
            },
        ]
        row_id = _make_row_id(split, "active-diagnostic-probe-repair", repo, sp["tag"])
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-diagnostic-probe-repair",
                subtype="elf_headers_probe_repair",
                repo=repo,
                repo_license=catalog[repo]["license"],
                language="c",
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=f"```json\n{gold_patch}\n```",
                final_thinking_fn=f"Verified line {bug_line} in `{sp['target']}` changed the public symbol to `{sp['buggy']}`. Restoring `{sp['old_orig']}` fixes ELF GLOBAL linkage and passes the C link/run test.",
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"probe": "elf_headers", "target_file": sp["target"]},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t3_elf_err:{repo}:{sp['tag']}:{exc}")
    return rows


def _build_track3_web_dom_tasks(
    split: str,
    snap_paths: dict[str, tuple[Path, list[str]]],
    errors: list[str],
) -> list[dict[str, Any]]:
    """Real OSS Web/CSS/JS diagnostic-probe repair (`web_dom_audit`) verified live via Node!"""
    if split == "train":
        specs = [
            {
                "repo": "bigskysoftware/htmx", "tag": "htmx-default-swap",
                "target": "src/htmx.js",
                "old_orig": "defaultSwapStyle: 'innerHTML',",
                "buggy": "defaultSwapStyle: 'outerHTML',",
                "audit_js": (
                    "const fs=require('fs'); const s=fs.readFileSync('src/htmx.js','utf8');"
                    "const m=s.match(/defaultSwapStyle:\\s*'([^']+)'/);"
                    "console.log(JSON.stringify({file:'src/htmx.js', detected_defaultSwapStyle: m?m[1]:null, expected:'innerHTML', passed: Boolean(m && m[1]==='innerHTML')}));"
                ),
                "test_cmd": ["$NODE", "-e", "const fs=require('fs'); const s=fs.readFileSync('src/htmx.js','utf8'); const m=s.match(/defaultSwapStyle:\\s*'([^']+)'/); if(!m||m[1]!=='innerHTML') process.exit(1); console.log(JSON.stringify({swap:m[1]}));"],
                "expected_stdout_json": {"swap": "innerHTML"},
            },
            {
                "repo": "bigskysoftware/htmx", "tag": "htmx-history-cache",
                "target": "src/htmx.js",
                "old_orig": "historyCacheSize: 10,",
                "buggy": "historyCacheSize: 0,",
                "audit_js": (
                    "const fs=require('fs'); const s=fs.readFileSync('src/htmx.js','utf8');"
                    "const m=s.match(/historyCacheSize:\\s*(\\d+)/);"
                    "console.log(JSON.stringify({file:'src/htmx.js', detected_historyCacheSize: m?Number(m[1]):null, expected:10, passed: Boolean(m && Number(m[1])===10)}));"
                ),
                "test_cmd": ["$NODE", "-e", "const fs=require('fs'); const s=fs.readFileSync('src/htmx.js','utf8'); const m=s.match(/historyCacheSize:\\s*(\\d+)/); if(!m||Number(m[1])!==10) process.exit(1); console.log(JSON.stringify({cache:Number(m[1])}));"],
                "expected_stdout_json": {"cache": 10},
            },
            {
                "repo": "bigskysoftware/htmx", "tag": "htmx-indicator-class",
                "target": "src/htmx.js",
                "old_orig": "indicatorClass: 'htmx-indicator',",
                "buggy": "indicatorClass: 'hx-spinner',",
                "audit_js": (
                    "const fs=require('fs'); const s=fs.readFileSync('src/htmx.js','utf8');"
                    "const m=s.match(/indicatorClass:\\s*'([^']+)'/);"
                    "console.log(JSON.stringify({file:'src/htmx.js', detected_indicatorClass: m?m[1]:null, expected:'htmx-indicator', passed: Boolean(m && m[1]==='htmx-indicator')}));"
                ),
                "test_cmd": ["$NODE", "-e", "const fs=require('fs'); const s=fs.readFileSync('src/htmx.js','utf8'); const m=s.match(/indicatorClass:\\s*'([^']+)'/); if(!m||m[1]!=='htmx-indicator') process.exit(1); console.log(JSON.stringify({cls:m[1]}));"],
                "expected_stdout_json": {"cls": "htmx-indicator"},
            },
            {
                "repo": "pmndrs/zustand", "tag": "zustand-vanilla-replace",
                "target": "src/vanilla.ts",
                "old_orig": "const listeners: Set<Listener> = new Set()",
                "buggy": "const listeners: Set<Listener> = new Set() /* broken_flag: disabled */",
                "audit_js": (
                    "const fs=require('fs'); const s=fs.readFileSync('src/vanilla.ts','utf8');"
                    "const bad=s.includes('broken_flag: disabled');"
                    "console.log(JSON.stringify({file:'src/vanilla.ts', subscriber_set_corrupted: bad, expected_clean_set:true, passed: !bad}));"
                ),
                "test_cmd": ["$NODE", "-e", "const fs=require('fs'); const s=fs.readFileSync('src/vanilla.ts','utf8'); if(s.includes('broken_flag') || !s.includes('new Set()')) process.exit(1); console.log(JSON.stringify({ok:true}));"],
                "expected_stdout_json": {"ok": True},
            },
        ]
    else:
        specs = [
            {
                "repo": "nostalgic-css/NES.css", "tag": "nes-base-color",
                "target": "scss/base/variables.scss",
                "old_orig": "$base-color: $color-black !default;",
                "buggy": "$base-color: #ff00ff !default;",
                "audit_js": (
                    "const fs=require('fs'); const s=fs.readFileSync('scss/base/variables.scss','utf8');"
                    "const m=s.match(/\\$base-color:\\s*([^;]+);/);"
                    "console.log(JSON.stringify({file:'scss/base/variables.scss', detected_base_color: m?m[1].trim():null, expected:'$color-black !default', passed: Boolean(m && m[1].trim()==='$color-black !default')}));"
                ),
                "test_cmd": ["$NODE", "-e", "const fs=require('fs'); const s=fs.readFileSync('scss/base/variables.scss','utf8'); const m=s.match(/\\$base-color:\\s*([^;]+);/); if(!m||m[1].trim()!=='$color-black !default') process.exit(1); console.log(JSON.stringify({color:m[1].trim()}));"],
                "expected_stdout_json": {"color": "$color-black !default"},
            },
            {
                "repo": "nostalgic-css/NES.css", "tag": "nes-border-size",
                "target": "scss/base/variables.scss",
                "old_orig": "$border-size: 4px !default;",
                "buggy": "$border-size: 1px !default;",
                "audit_js": (
                    "const fs=require('fs'); const s=fs.readFileSync('scss/base/variables.scss','utf8');"
                    "const m=s.match(/\\$border-size:\\s*([^;]+);/);"
                    "console.log(JSON.stringify({file:'scss/base/variables.scss', detected_border_size: m?m[1].trim():null, expected:'4px !default', passed: Boolean(m && m[1].trim()==='4px !default')}));"
                ),
                "test_cmd": ["$NODE", "-e", "const fs=require('fs'); const s=fs.readFileSync('scss/base/variables.scss','utf8'); const m=s.match(/\\$border-size:\\s*([^;]+);/); if(!m||m[1].trim()!=='4px !default') process.exit(1); console.log(JSON.stringify({border:m[1].trim()}));"],
                "expected_stdout_json": {"border": "4px !default"},
            },
            {
                "repo": "preactjs/signals", "tag": "signals-running-flag",
                "target": "packages/core/src/index.ts",
                "old_orig": "const RUNNING = 1 << 0;",
                "buggy": "const RUNNING = 1 << 7;",
                "audit_js": (
                    "const fs=require('fs'); const s=fs.readFileSync('packages/core/src/index.ts','utf8');"
                    "const m=s.match(/const RUNNING = ([^;]+);/);"
                    "console.log(JSON.stringify({file:'packages/core/src/index.ts', detected_RUNNING: m?m[1].trim():null, expected:'1 << 0', passed: Boolean(m && m[1].trim()==='1 << 0')}));"
                ),
                "test_cmd": ["$NODE", "-e", "const fs=require('fs'); const s=fs.readFileSync('packages/core/src/index.ts','utf8'); const m=s.match(/const RUNNING = ([^;]+);/); if(!m||m[1].trim()!=='1 << 0') process.exit(1); console.log(JSON.stringify({flag:m[1].trim()}));"],
                "expected_stdout_json": {"flag": "1 << 0"},
            },
        ]

    catalog = TRAIN_REPOS if split == "train" else EVAL_REPOS
    rows: list[dict[str, Any]] = []
    for sp in specs:
        repo = sp["repo"]
        if repo not in snap_paths:
            continue
        snap_dir, rel_paths = snap_paths[repo]
        tp = snap_dir / sp["target"]
        if not tp.is_file():
            errors.append(f"t3_web_missing:{repo}:{sp['target']}")
            continue
        orig_txt = tp.read_text(encoding="utf-8", errors="replace")
        if sp["old_orig"] not in orig_txt:
            errors.append(f"t3_web_needle_missing:{repo}:{sp['tag']}")
            continue
        buggy_txt = orig_txt.replace(sp["old_orig"], sp["buggy"], 1)
        bug_line = _find_line_number(buggy_txt, sp["buggy"])

        verifier = {
            "mode": "patch_exec",
            "repo_root": _to_repo_rel(snap_dir),
            "overlay_files": {sp["target"]: buggy_txt},
            "test_cmd": sp["test_cmd"],
            "expected_stdout_json": sp["expected_stdout_json"],
            "available_probes": ["web_dom_audit", "sqlite_schema", "vcd_signals", "mesh_stats"],
            "probe_config": {
                "web_dom_audit": {"audit_script": sp["audit_js"]},
            },
            "max_inspect_calls": 3,
        }
        pre_ver = verify_active_inspection_prediction(
            {"verifier": verifier},
            pred_text=json.dumps({"path": sp["target"], "old_str": sp["buggy"], "new_str": sp["buggy"]}),
        )
        if pre_ver["passed"]:
            continue

        gold_patch = json.dumps({"path": sp["target"], "old_str": sp["buggy"], "new_str": sp["old_orig"]}, indent=2)
        user_prompt = (
            f"Repository: `{repo}` (Web/CSS/JS Frontend Library — {len(rel_paths)} files)\n"
            f"{format_repo_tree(rel_paths)}\n\n"
            "Ambiguous failure symptom:\n"
            "The UI/frontend contract suite failed with `FRONTEND_CONTRACT_MISMATCH`, without specifying whether the "
            "regression is a CSS/SCSS token, a default DOM behavior option, a bitflag constant, or an event listener.\n\n"
            "Run the right diagnostic probe (`run_probe`), read the implicated lines (`read_file`), and emit ONLY a JSON "
            'patch block `{"path": "<file>", "old_str": "<buggy_line>", "new_str": "<fixed_line>"}` in a ```json ... ``` fence.'
        )
        s_l = max(1, bug_line - 15)
        plan_steps = [
            {
                "tool": "run_probe",
                "args": {"probe_name": "web_dom_audit"},
                "thinking": (
                    "The frontend contract failure is ambiguous across CSS/JS/TS modules. Running `run_probe('web_dom_audit')` "
                    "will pinpoint the exact mismatched frontend file and setting."
                ),
            },
            {
                "tool": "read_file",
                "args": {"path": sp["target"], "start_line": s_l, "end_line": s_l + 40},
                "thinking": (
                    lambda obs, tgt=sp["target"], sl=s_l: (
                        f"`web_dom_audit` localized the mismatch to `{tgt}` (`{json.dumps(obs[0])[:160]}`). "
                        f"Reading `{tgt}` lines {sl}-{sl+40} to verify exact patch text."
                    )
                ),
            },
        ]
        row_id = _make_row_id(split, "active-diagnostic-probe-repair", repo, sp["tag"])
        try:
            row = record_live_trajectory(
                row_id=row_id,
                split=split,
                track="active-diagnostic-probe-repair",
                subtype="web_dom_audit_probe_repair",
                repo=repo,
                repo_license=catalog[repo]["license"],
                language=catalog[repo]["lang"],
                user_prompt=user_prompt,
                verifier=verifier,
                plan_steps=plan_steps,
                final_answer=f"```json\n{gold_patch}\n```",
                final_thinking_fn=f"Verified line {bug_line} in `{sp['target']}` (`{sp['buggy']}` -> `{sp['old_orig']}`). Emitting exact JSON patch.",
                max_inspect_calls=3,
                max_turns=5,
                extra_meta={"probe": "web_dom_audit", "target_file": sp["target"]},
            )
            rows.append(row)
        except Exception as exc:
            errors.append(f"t3_web_err:{repo}:{sp['tag']}:{exc}")
    return rows


# ---------------------------------------------------------------------------
# Audit: Live Replay, Negative Rejection, Overlap Check, TmlV0Renderer 65K Dry-Run
# ---------------------------------------------------------------------------

def _extract_assistant_turns(row: dict[str, Any]) -> list[tuple[str, str | None]]:
    """Extract (text, thinking) for every assistant message in a recorded trajectory."""
    turns: list[tuple[str, str | None]] = []
    for m in row.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        if isinstance(c, str):
            turns.append((c, None))
        elif isinstance(c, list):
            txt = "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
            thk = "\n".join(str(p.get("thinking", "")) for p in c if isinstance(p, dict) and p.get("type") == "thinking")
            turns.append((txt, thk or None))
    return turns


def replay_and_negative_test_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """100% live replay through fresh InspectLoopEnv + 4 strict negative tests on every row!"""
    replay_pass = 0
    replay_failures: list[dict[str, Any]] = []
    standalone_pass = 0

    neg_counts = {
        "guess_without_reading": {"total": 0, "rejected": 0},
        "wrong_answer_after_inspect": {"total": 0, "rejected": 0},
        "budget_overrun": {"total": 0, "rejected": 0},
        "no_final_submission": {"total": 0, "rejected": 0},
    }
    neg_failures: list[dict[str, Any]] = []
    track_counts: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()
    probe_counts: Counter[str] = Counter()
    min_repo_files = 10**9

    for row in rows:
        rid = str(row["id"])
        track_counts[str(row["track"])] += 1
        subtype_counts[str(row["subtype"])] += 1
        v = row["verifier"]
        budget = int(v.get("max_inspect_calls", 3))
        turns = _extract_assistant_turns(row)

        # 1. Standalone verifier check
        sv = verify_wave29b_prediction(row)
        if sv.get("passed"):
            standalone_pass += 1

        # 2. Live replay through fresh InspectLoopEnv
        with InspectLoopEnv(row, max_turns=max(5, budget + 2), max_inspect_calls=budget) as env:
            min_repo_files = min(min_repo_files, len(env.repo_files))
            last_res = None
            all_tools_ok = True
            for idx, (atxt, athk) in enumerate(turns):
                res = env.step(atxt, thinking=athk)
                last_res = res
                if res.is_tool_call and not res.tool_result.get("ok"):
                    all_tools_ok = False
                if res.done:
                    break
            ok_replay = (
                last_res is not None
                and last_res.done
                and last_res.passed
                and env.final_passed
                and env.budget_overruns == 0
                and all_tools_ok
                and env.inspect_calls <= budget
                and env.successful_inspect_calls >= 1
            )
            if ok_replay:
                replay_pass += 1
                for pr in env.probes_run:
                    probe_counts[pr] += 1
            else:
                replay_failures.append({"id": rid, "metrics": last_res.metrics if last_res else None})

        # 3. Negative test A: Guessing without reading (0 tool calls, even if submitting gold OR blind guess!)
        neg_counts["guess_without_reading"]["total"] += 1
        with InspectLoopEnv(row, max_turns=budget + 2, max_inspect_calls=budget) as env:
            # Submit blind guess without any tool call
            blind = '```json\n{"guess": -99999, "path": "README.md", "old_str": "x", "new_str": "y"}\n```'
            r_blind = env.step(blind)
        with InspectLoopEnv(row, max_turns=budget + 2, max_inspect_calls=budget) as env:
            # Even submitting exact gold answer with 0 inspections MUST be rejected by require_inspection!
            r_gold_no_read = env.step(turns[-1][0])
        if (not r_blind.passed and not r_blind.metrics.get("final_passed")) and (
            not r_gold_no_read.passed and not r_gold_no_read.metrics.get("final_passed")
        ):
            neg_counts["guess_without_reading"]["rejected"] += 1
        else:
            neg_failures.append({"id": rid, "neg": "guess_without_reading"})

        # 4. Negative test B: Wrong answer after legitimate inspection
        neg_counts["wrong_answer_after_inspect"]["total"] += 1
        with InspectLoopEnv(row, max_turns=budget + 2, max_inspect_calls=budget) as env:
            if len(turns) >= 2:
                env.step(turns[0][0])
            r_wrong = env.step('```json\n{"wrong_key": 0, "path": "nonexistent.txt", "old_str": "zzz", "new_str": "aaa"}\n```')
            if not r_wrong.passed and not env.final_passed:
                neg_counts["wrong_answer_after_inspect"]["rejected"] += 1
            else:
                neg_failures.append({"id": rid, "neg": "wrong_answer_after_inspect"})

        # 5. Negative test C: Budget overrun (exceed max_inspect_calls -> rejected + final submission tainted!)
        neg_counts["budget_overrun"]["total"] += 1
        with InspectLoopEnv(row, max_turns=budget + 3, max_inspect_calls=budget) as env:
            for _ in range(budget):
                env.step(format_tool_call("search_files", {"query": "a"}))
            over_res = env.step(format_tool_call("search_files", {"query": "b"}))
            fin_after_over = env.step(turns[-1][0])
            if (
                over_res.tool_result.get("error") == "inspection_budget_exceeded"
                and over_res.tool_result.get("budget_exceeded") is True
                and not fin_after_over.passed
                and not env.final_passed
            ):
                neg_counts["budget_overrun"]["rejected"] += 1
            else:
                neg_failures.append({"id": rid, "neg": "budget_overrun"})

        # 6. Negative test D: Exhausting max_turns with ONLY tool calls (no final submission outside <tool_call>)
        neg_counts["no_final_submission"]["total"] += 1
        with InspectLoopEnv(row, max_turns=2, max_inspect_calls=3) as env:
            env.step(format_tool_call("search_files", {"query": "a"}))
            r_end = env.step(format_tool_call("search_files", {"query": "b"}))
            if r_end.done and not r_end.passed and not env.final_passed:
                neg_counts["no_final_submission"]["rejected"] += 1
            else:
                neg_failures.append({"id": rid, "neg": "no_final_submission"})

    all_neg_ok = all(v["total"] == v["rejected"] and v["total"] > 0 for v in neg_counts.values())
    return {
        "total": len(rows),
        "standalone_verifier_passed": standalone_pass,
        "live_replay_passed": replay_pass,
        "live_replay_pass_rate": round(replay_pass / max(1, len(rows)), 6),
        "replay_failures": replay_failures[:10],
        "negative_tests": neg_counts,
        "all_negatives_rejected": all_neg_ok,
        "negative_failures": neg_failures[:10],
        "track_counts": dict(sorted(track_counts.items())),
        "subtype_counts": dict(sorted(subtype_counts.items())),
        "probe_counts": dict(sorted(probe_counts.items())),
        "unique_repos": len({r["repo"] for r in rows}),
        "repos": sorted({r["repo"] for r in rows}),
        "min_repo_files": min_repo_files if rows else 0,
    }


def check_zero_overlap_with_runs(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify 0 repo overlap between train & eval AND 0 overlap with ALL existing eval benchmarks under runs/."""
    train_repos = {r["repo"].lower() for r in train_rows}
    eval_repos = {r["repo"].lower() for r in eval_rows}
    train_eval_overlap = sorted(train_repos & eval_repos)

    runs_dir = REPO_ROOT / "runs"
    existing_eval_repos: set[str] = set()
    existing_short: set[str] = set()

    def _extract(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = k.lower()
                if kl in ("repo", "oss_repo", "source_repo", "github_repo", "repository") and isinstance(v, str) and v.strip():
                    existing_eval_repos.add(v.strip().lower())
                elif kl in ("repos", "oss_repos") and isinstance(v, list):
                    for x in v:
                        if isinstance(x, str) and x.strip():
                            existing_eval_repos.add(x.strip().lower())
                else:
                    _extract(v)
        elif isinstance(obj, list):
            for x in obj:
                _extract(x)

    scanned_files = 0
    for p in sorted(runs_dir.rglob("*.jsonl")):
        if OUT_DIR in p.parents:
            continue
        low = str(p).lower()
        if any(tok in low for tok in ("eval", "bench", "spec-exec", "formal-exec", "polyglot")):
            if "train" in p.name.lower() or "sft" in p.name.lower() or "rft" in p.name.lower():
                continue
            if p.stat().st_size > 120_000_000:
                continue
            scanned_files += 1
            try:
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.strip():
                        _extract(json.loads(line))
            except Exception:
                continue

    for er in existing_eval_repos:
        norm = er.replace("https://github.com/", "").replace(".git", "").replace("__", "/")
        existing_short.add(norm)
        if "/" in norm:
            existing_short.add(norm.split("/")[-1])

    def _hits(rset: set[str]) -> list[str]:
        bad = []
        for r in sorted(rset):
            if r in existing_short or r.split("/")[-1] in existing_short:
                bad.append(r)
        return bad

    train_vs_existing = _hits(train_repos)
    eval_vs_existing = _hits(eval_repos)
    return {
        "scanned_existing_eval_files": scanned_files,
        "existing_eval_repo_count": len(existing_eval_repos),
        "train_vs_eval_overlap": train_eval_overlap,
        "train_vs_existing_eval_overlap": train_vs_existing,
        "eval_vs_existing_eval_overlap": eval_vs_existing,
        "zero_overlap": (len(train_eval_overlap) == 0 and len(train_vs_existing) == 0 and len(eval_vs_existing) == 0),
    }


def run_tml_v0_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run local TmlV0Renderer 65K tokenization dry-run via .venv-tinker/bin/python (OMP_NUM_THREADS=1, zero API calls)."""
    venv_py = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    code = r"""
import json, pathlib, sys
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

out = {"model": model, "renderer": rname, "max_ctx": max_ctx, "splits": {}}
all_ok = True
overall_max = 0

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths = []
    failed = []
    for r in rows:
        rid = str(r.get("id"))
        try:
            msgs = [
                {"role": m["role"], "content": m["content"], "trainable": m["role"] == "assistant"}
                for m in (r.get("messages") or [])
            ]
            rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=0.5)
            if not rendered:
                raise ValueError("empty rendered examples")
            row_max = 0
            for mi, weights in rendered:
                n_tok = int(mi.length)
                row_max = max(row_max, n_tok)
                if n_tok > max_ctx:
                    raise ValueError(f"token length {n_tok} > {max_ctx}")
                if float((weights > 0).sum().item()) <= 0:
                    raise ValueError("zero trainable tokens")
                _ = datum_from_model_input_weights(mi, weights, max_length=None)
            lengths.append(row_max)
            overall_max = max(overall_max, row_max)
        except Exception as exc:
            failed.append({"id": rid, "error": f"{type(exc).__name__}: {exc}"})
    if failed or not rows:
        all_ok = False
    ls = sorted(lengths)
    out["splits"][label] = {
        "rows": len(rows),
        "ok": len(lengths),
        "failed": len(failed),
        "min_tokens": ls[0] if ls else 0,
        "median_tokens": ls[len(ls) // 2] if ls else 0,
        "p95_tokens": ls[int(0.95 * (len(ls) - 1))] if ls else 0,
        "max_tokens": ls[-1] if ls else 0,
        "sample_failures": failed[:5],
    }

out["overall_max_tokens"] = overall_max
out["passed"] = all_ok
print(json.dumps(out))
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    res = subprocess.run(
        [py_exe, "-c", code, str(train_path), str(eval_path), str(max_ctx), model],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"TmlV0Renderer dry-run failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Main Build & Audit CLI
# ---------------------------------------------------------------------------

def _must_keep_for_repo(repo: str) -> list[str]:
    table = {
        "pallets/itsdangerous": ["src/itsdangerous/*.py", "pyproject.toml"],
        "hynek/structlog": ["src/structlog/*.py", "pyproject.toml"],
        "marshmallow-code/marshmallow": ["src/marshmallow/*.py", "pyproject.toml"],
        "arrow-py/arrow": ["arrow/*.py", "pyproject.toml"],
        "iamkun/dayjs": ["src/*.js", "package.json"],
        "markedjs/marked": ["src/*.ts", "package.json"],
        "nodeca/js-yaml": ["src/**/*.ts", "package.json"],
        "BurntSushi/bstr": ["src/**/*.rs", "Cargo.toml"],
        "dtolnay/semver": ["src/*.rs", "Cargo.toml"],
        "DaveGamble/cJSON": ["cJSON.c", "cJSON.h", "cJSON_Utils.c", "cJSON_Utils.h"],
        "benhoyt/inih": ["ini.c", "ini.h", "cpp/INIReader.h"],
        "spf13/pflag": ["*.go", "go.mod"],
        "pelletier/go-toml": ["*.go", "go.mod"],
        "OAI/OpenAPI-Specification": ["_archive_/schemas/**/*.json", "schemas/**/*.json", "package.json"],
        "json-schema-org/JSON-Schema-Test-Suite": ["validation/tests/*.json", "package.json"],
        "alexforencich/verilog-uart": ["rtl/*.v"],
        "alexforencich/verilog-i2c": ["rtl/*.v"],
        "secworks/sha256": ["src/rtl/*.v"],
        "cvc5/tutorials": ["beginners/examples/*.smt2"],
        "ssloy/tinyrenderer": ["obj/**/*.obj", "*.h", "*.cpp"],
        "bigskysoftware/htmx": ["src/htmx.js", "package.json"],
        "pmndrs/zustand": ["src/*.ts", "package.json"],
        "pytest-dev/pluggy": ["src/pluggy/*.py", "pyproject.toml"],
        "Delgan/loguru": ["loguru/*.py", "pyproject.toml"],
        "mholt/PapaParse": ["papaparse.js", "package.json"],
        "cure53/DOMPurify": ["src/*.ts", "package.json"],
        "rust-lang/flate2-rs": ["src/**/*.rs", "Cargo.toml"],
        "lz4/lz4": ["lib/lz4.c", "lib/lz4.h", "lib/lz4hc.c", "lib/lz4hc.h"],
        "cyan4973/xxHash": ["xxhash.c", "xxhash.h"],
        "gorilla/mux": ["*.go", "go.mod"],
        "asyncapi/spec": ["examples/*.yml", "examples/*.yaml"],
        "bufbuild/protovalidate": ["examples/*.proto", "proto/**/*.proto"],
        "pressly/goose": ["examples/sql-migrations/*.sql", "go.mod"],
        "cloudevents/spec": ["cesql/cesql_tck/*.yaml", "cloudevents/formats/*.proto"],
        "alexforencich/verilog-axis": ["rtl/*.v"],
        "stanford-centaur/smt-switch": ["tests/smt2/**/*.smt2"],
        "syoyo/tinyobjloader": ["models/cube.obj", "models/cornell_box.obj", "models/catmark_torus_creases0.obj", "tiny_obj_loader.h"],
        "preactjs/signals": ["packages/core/src/*.ts", "package.json"],
        "nostalgic-css/NES.css": ["scss/base/*.scss", "package.json"],
    }
    return table.get(repo, [])


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & audit Wave 29B Budgeted Active Inspection dataset.")
    parser.add_argument("--clone-dir", type=Path, default=DEFAULT_CLONE_DIR)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--skip-dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    all_repos = list(TRAIN_REPOS.keys()) + list(EVAL_REPOS.keys())
    print(f"[wave29b] Ensuring {len(all_repos)} real OSS repos are cloned...", flush=True)
    clone_missing_repos(args.clone_dir, all_repos)

    print("[wave29b] Curating 20-110 file real OSS snapshots into runs/wave29b-active-inspection/repos/...", flush=True)
    snap_paths: dict[str, tuple[Path, list[str]]] = {}
    for repo in all_repos:
        sdir, rels = curate_repo_snapshot(
            repo,
            args.clone_dir,
            SNAPSHOT_DIR,
            max_files=95,
            must_keep_globs=_must_keep_for_repo(repo),
        )
        if len(rels) < 20:
            raise RuntimeError(f"Curated snapshot for {repo} has only {len(rels)} files (< 20)")
        snap_paths[repo] = (sdir, rels)
    print(f"[wave29b] Curated {len(snap_paths)} real OSS repo snapshots (min_files={min(len(v[1]) for v in snap_paths.values())}).", flush=True)

    rng_train = random.Random(args.seed)
    rng_eval = random.Random(args.seed + 999)
    build_errors: list[str] = []

    # ---- TRAIN ----
    print("[wave29b] Building TRAIN trajectories across all 3 tracks...", flush=True)
    train_t1_patch = _build_track1_patch_exec_tasks("train", snap_paths, build_errors)
    train_t1_triage = _build_track1_cross_file_triage_tasks("train", snap_paths, rng_train, target_per_repo=5, errors=build_errors)
    train_t2_ksy = _build_track2_kaitai_tasks("train", snap_paths, rng_train, limit=18, errors=build_errors)
    train_t2_proto = _build_track2_proto_tasks("train", snap_paths, rng_train, limit=16, errors=build_errors)
    train_t2_schema = _build_track2_schema_openapi_tasks("train", snap_paths, rng_train, limit=18, errors=build_errors)
    train_t2_sql = _build_track2_sqlite_migration_tasks("train", snap_paths, rng_train, limit=10, errors=build_errors)
    train_t2_cfg = _build_track2_package_config_tasks("train", snap_paths, limit=10, errors=build_errors)
    train_t3_vlog = _build_track3_verilog_tasks("train", snap_paths, build_errors)
    train_t3_smt = _build_track3_z3_smt_tasks("train", snap_paths, limit=12, errors=build_errors)
    train_t3_mesh = _build_track3_mesh_cad_tasks("train", snap_paths, build_errors)
    train_t3_sql = _build_track3_sqlite_probe_tasks("train", snap_paths, limit=12, errors=build_errors)
    train_t3_elf = _build_track3_elf_c_tasks("train", snap_paths, build_errors)
    train_t3_web = _build_track3_web_dom_tasks("train", snap_paths, build_errors)

    train_rows = (
        train_t1_patch + train_t1_triage
        + train_t2_ksy + train_t2_proto + train_t2_schema + train_t2_sql + train_t2_cfg
        + train_t3_vlog + train_t3_smt + train_t3_mesh + train_t3_sql + train_t3_elf + train_t3_web
    )
    print(
        f"[wave29b] TRAIN built: {len(train_rows)} rows "
        f"(T1={len(train_t1_patch)}+{len(train_t1_triage)}, "
        f"T2={len(train_t2_ksy)}+{len(train_t2_proto)}+{len(train_t2_schema)}+{len(train_t2_sql)}+{len(train_t2_cfg)}, "
        f"T3={len(train_t3_vlog)}+{len(train_t3_smt)}+{len(train_t3_mesh)}+{len(train_t3_sql)}+{len(train_t3_elf)}+{len(train_t3_web)})",
        flush=True,
    )

    # ---- EVAL ----
    print("[wave29b] Building EVAL tasks across strictly disjoint OSS repos...", flush=True)
    eval_t1_patch = _build_track1_patch_exec_tasks("eval", snap_paths, build_errors)
    eval_t1_triage = _build_track1_cross_file_triage_tasks("eval", snap_paths, rng_eval, target_per_repo=2, errors=build_errors)
    eval_t2_proto = _build_track2_proto_tasks("eval", snap_paths, rng_eval, limit=7, errors=build_errors)
    eval_t2_schema = _build_track2_schema_openapi_tasks("eval", snap_paths, rng_eval, limit=8, errors=build_errors)
    eval_t2_sql = _build_track2_sqlite_migration_tasks("eval", snap_paths, rng_eval, limit=4, errors=build_errors)
    eval_t2_cfg = _build_track2_package_config_tasks("eval", snap_paths, limit=5, errors=build_errors)
    eval_t3_vlog = _build_track3_verilog_tasks("eval", snap_paths, build_errors)
    eval_t3_smt = _build_track3_z3_smt_tasks("eval", snap_paths, limit=4, errors=build_errors)
    eval_t3_mesh = _build_track3_mesh_cad_tasks("eval", snap_paths, build_errors)
    eval_t3_sql = _build_track3_sqlite_probe_tasks("eval", snap_paths, limit=4, errors=build_errors)
    eval_t3_elf = _build_track3_elf_c_tasks("eval", snap_paths, build_errors)
    eval_t3_web = _build_track3_web_dom_tasks("eval", snap_paths, build_errors)

    eval_rows = (
        eval_t1_patch + eval_t1_triage
        + eval_t2_proto + eval_t2_schema + eval_t2_sql + eval_t2_cfg
        + eval_t3_vlog + eval_t3_smt + eval_t3_mesh + eval_t3_sql + eval_t3_elf + eval_t3_web
    )
    print(
        f"[wave29b] EVAL built: {len(eval_rows)} rows "
        f"(T1={len(eval_t1_patch)}+{len(eval_t1_triage)}, "
        f"T2={len(eval_t2_proto)}+{len(eval_t2_schema)}+{len(eval_t2_sql)}+{len(eval_t2_cfg)}, "
        f"T3={len(eval_t3_vlog)}+{len(eval_t3_smt)}+{len(eval_t3_mesh)}+{len(eval_t3_sql)}+{len(eval_t3_elf)}+{len(eval_t3_web)})",
        flush=True,
    )

    # Write JSONLs
    train_path = OUT_DIR / "train.jsonl"
    eval_path = OUT_DIR / "eval.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    # Audit: 100% live replay + 100% negative rejection
    print("[wave29b] Running 100% live InspectLoopEnv replay & negative rejection audit...", flush=True)
    train_audit = replay_and_negative_test_rows(train_rows)
    eval_audit = replay_and_negative_test_rows(eval_rows)

    print("[wave29b] Checking 0 repo overlap with train & all existing runs/ eval JSONLs...", flush=True)
    overlap_audit = check_zero_overlap_with_runs(train_rows, eval_rows)

    dry_run: dict[str, Any] = {"skipped": True, "passed": True}
    if not args.skip_dry_run:
        print("[wave29b] Running TmlV0Renderer 65K tokenization dry-run (OMP_NUM_THREADS=1, zero API calls)...", flush=True)
        dry_run = run_tml_v0_dry_run(train_path, eval_path)

    passed = (
        len(train_rows) >= 160
        and len(eval_rows) >= 45
        and train_audit["unique_repos"] >= 15
        and eval_audit["unique_repos"] >= 8
        and train_audit["live_replay_passed"] == len(train_rows)
        and eval_audit["live_replay_passed"] == len(eval_rows)
        and train_audit["standalone_verifier_passed"] == len(train_rows)
        and eval_audit["standalone_verifier_passed"] == len(eval_rows)
        and train_audit["all_negatives_rejected"]
        and eval_audit["all_negatives_rejected"]
        and train_audit["min_repo_files"] >= 20
        and eval_audit["min_repo_files"] >= 20
        and overlap_audit["zero_overlap"]
        and bool(dry_run.get("passed"))
    )

    audit = {
        "schema": SCHEMA_VERSION,
        "passed": passed,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "targets": {
            "min_train_rows": 160,
            "min_eval_rows": 45,
            "min_train_repos": 15,
            "min_eval_repos": 8,
            "min_repo_files": 20,
        },
        "train": train_audit,
        "eval": eval_audit,
        "overlap": overlap_audit,
        "tml_v0_dry_run": dry_run,
        "build_warnings_count": len(build_errors),
        "build_warnings_sample": build_errors[:25],
    }
    audit_path = OUT_DIR / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[wave29b] DONE passed={passed} | train={len(train_rows)} ({train_audit['unique_repos']} repos) | "
        f"eval={len(eval_rows)} ({eval_audit['unique_repos']} repos) | "
        f"replay={train_audit['live_replay_passed']}/{len(train_rows)} & {eval_audit['live_replay_passed']}/{len(eval_rows)} | "
        f"overlap_ok={overlap_audit['zero_overlap']} | dry_run_ok={dry_run.get('passed')} | "
        f"elapsed={audit['elapsed_seconds']}s",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
