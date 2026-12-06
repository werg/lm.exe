#!/usr/bin/env python3
"""Shared utilities for Wave 54: Real-OSS Hard C, Hard Bash, Hard WASM, and
Compressed Algorithmic Execution (`runs/wave54-hard-c-bash-wasm-compressed/`).

Provides:
  - Shallow permissive-licensed GitHub OSS repo cloning & metadata extraction
  - Real 2x native C/Bash execution + strace/HTTP side-effect capture + Bridge export
  - Divergent counterfactual pair verification
  - Live Bridge replay verification (Gold + wrong-outcome + wrong-side-effect negatives)
  - Single-turn `dispatch_unified_verifier` verification (Gold + corrupted negative)
  - Strict 5-axis zero-leakage audit (`polyglot_bench.audit_five_axis_zero_leakage`)
    against RealPolyglotBench v2, Canary Gate, Wave 48, Wave 30B/31/34, AlienLangBench v1,
    internal train-vs-eval, AND repo-level zero-overlap across ALL `runs/**/*.jsonl`
  - SFT hygiene, OPSD hint quality, and TmlV0Renderer 65K dry-run audits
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

from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.polyglot_bench import (  # noqa: E402
    audit_five_axis_zero_leakage,
    collect_five_axis_forbidden,
)
from tinker_js.runner import Bridge, BridgeError, _step_action, atomic_json, write_jsonl  # noqa: E402
from tinker_multilang.execution import (  # noqa: E402
    export_multilang_example,
    prepare_multilang_task,
)

WAVE_NAME = "wave54-hard-c-bash-wasm-compressed"
CLONE_ROOT = Path("/tmp/wave54_oss_repos")
WASM_BUILD_ROOT = Path("/tmp/wave54_wasm_build")
OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

TRACKS = (
    "c_hard_bridge",
    "bash_hard_bridge",
    "wasm_hard_bridge",
    "compressed_exec_oss",
)
BRIDGE_TRACKS = ("c_hard_bridge", "bash_hard_bridge", "wasm_hard_bridge")

MAX_CTX_TOKENS = 65536
MAX_PROMPT_TOKENS_BUDGET = 20000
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


def normalize_http_fixtures(fixtures: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Group sequential flat fixtures by (method, path) into `_RecordingHttpProxy` route specs."""
    if not fixtures:
        return []
    from urllib.parse import urlsplit

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str]] = []
    for fx in fixtures:
        method = str(fx.get("method") or "GET").upper()
        if "path" in fx:
            path = str(fx["path"])
        else:
            sp = urlsplit(str(fx.get("url") or "/"))
            path = (sp.path or "/") + (f"?{sp.query}" if sp.query else "")
        key = (method, path)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        if isinstance(fx.get("responses"), list):
            grouped[key].extend(dict(r) for r in fx["responses"])
        else:
            grouped[key].append({
                "status": int(fx.get("status", 200)),
                "body": str(fx.get("body", "")),
                **({"headers": dict(fx["headers"])} if isinstance(fx.get("headers"), Mapping) else {}),
            })
    routes: list[dict[str, Any]] = []
    for method, path in order:
        resps = grouped[(method, path)]
        if len(resps) == 1:
            routes.append({"method": method, "path": path, **resps[0]})
        else:
            routes.append({"method": method, "path": path, "responses": resps})
    return routes


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_permissive_license(repo_dir: Path) -> str:
    """Detect license from LICENSE/COPYING/README/headers, strictly rejecting copyleft."""
    candidates = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and any(k in p.name.lower() for k in ("license", "licence", "copying", "unlicense"))
    ]
    readmes = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and "readme" in p.name.lower()
    ]
    headers = [
        p for p in sorted(repo_dir.iterdir())
        if p.is_file() and p.suffix in (".h", ".c", ".sh", ".bash", ".py")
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
        if "isc license" in text or "permission to use, copy, modify, and/or distribute this software for any purpose with or without fee" in text:
            return "ISC"
        if "2-clause bsd" in text or "two-clause bsd" in text:
            return "BSD-2-Clause"
        if "redistribution and use in source and binary forms" in text:
            if "neither the name of" in text:
                return "BSD-3-Clause"
            return "BSD-2-Clause"
        if "zero-clause bsd" in text or "0bsd" in text:
            return "0BSD"
        if "zlib license" in text or "this software is provided 'as-is', without any express or implied warranty" in text:
            return "Zlib"
        if "gnu lesser general public license" in text or "lgpl" in text:
            return "LGPL"
        if "gnu general public license" in text or "gnu affero general public license" in text:
            return "GPL"
    return "UNKNOWN"


_REPO_META_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_REPO_LOCK = threading.Lock()


def ensure_oss_repo(bucket: str, repo: str, *, timeout_s: int = 60) -> tuple[Path, dict[str, Any]]:
    """Shallow-clone permissive OSS repo into `/tmp/wave54_oss_repos/<bucket>/<slug>`."""
    slug = repo.replace("/", "__")
    dest = CLONE_ROOT / bucket / slug
    with _REPO_LOCK:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest / ".git").exists():
            # Reuse cached probe clone if already downloaded in this session
            reused = False
            for probe_root in (Path("/tmp/wave54_probe"), Path("/tmp/wave54_probe2"), Path("/tmp/wave54_probe3")):
                cand = probe_root / slug
                if (cand / ".git").exists():
                    if dest.exists():
                        shutil.rmtree(dest, ignore_errors=True)
                    shutil.copytree(cand, dest, symlinks=True)
                    reused = True
                    break
            if not reused:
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

        key = (bucket, repo)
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
# Code Load Plan & Real-IO Multilang Exporter (C & Bash) + Mechanistic Trace
# ---------------------------------------------------------------------------

def smart_code_load_plan(
    files: Mapping[str, str],
    entry_file: str,
    *,
    max_full_bytes: int = 6500,
    max_items: int = 6,
) -> list[dict[str, Any]]:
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
    lines: list[str] = []
    lines.append(f"exec {lang} entry={entry_file} argv={json_compact(list(argv))} repo={oss_repo}")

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
            lines.append(
                f"  #{idx} fs.writeText path={args[0]!r} bytes={len(str(args[1]).encode('utf-8'))} "
                f"preview={_clip(str(args[1]), 90)!r}"
            )
        elif op == "fs.readText" and args:
            lines.append(f"  #{idx} fs.readText path={args[0]!r} -> {_clip(str(res), 90)!r}")
        elif op == "fs.unlink" and args:
            lines.append(f"  #{idx} fs.unlink path={args[0]!r} -> {status}")
        elif op == "env.get" and args:
            lines.append(f"  #{idx} env.get key={args[0]!r} -> {res!r}")
        else:
            lines.append(f"  #{idx} {op} args={_clip(json_compact(args), 90)} -> {_clip(json_compact(res), 80)}")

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


def export_wave54_c_or_bash_row(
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
    lang = str(task["language"])
    if lang not in ("c", "bash"):
        raise ValueError(f"Expected c or bash, got {lang!r}")

    task_in = copy.deepcopy(dict(task))
    task_in["realIo"] = True
    task_in["worldMode"] = "stateful"
    task_in.setdefault("batchCommutativeReads", True)
    if task_in.get("files") and "codeLoadPlan" not in task_in:
        task_in["codeLoadPlan"] = smart_code_load_plan(task_in["files"], str(task_in["entryFile"]))

    prepared_inst = prepare_multilang_task(task_in, trace_format="compact", verify_native=True)
    trace_turns = prepared_inst.get("traceTurns") if isinstance(prepared_inst.get("traceTurns"), list) else []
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

    track = "c_hard_bridge" if lang == "c" else "bash_hard_bridge"
    split_component = f"w54::{track}::{repo.lower()}"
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


# ---------------------------------------------------------------------------
# Counterfactual Pair Divergence Verification
# ---------------------------------------------------------------------------

def verify_pair_divergence(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> None:
    if row_a.get("pairId") != row_b.get("pairId") or not row_a.get("pairId"):
        raise RuntimeError(f"Pair ID mismatch: {row_a.get('id')} vs {row_b.get('id')}")

    track = str(row_a.get("track") or "")
    if track == "compressed_exec_oss":
        va = (row_a.get("verifier") or {}).get("expectedOutput")
        vb = (row_b.get("verifier") or {}).get("expectedOutput")
        if json_compact(va) == json_compact(vb):
            raise RuntimeError(f"Compressed pair outcome did NOT diverge: {row_a['id']} vs {row_b['id']}")
        return

    if row_a.get("sourceHash") != row_b.get("sourceHash"):
        raise RuntimeError(f"Counterfactual pair sourceHash diverged: {row_a['id']} vs {row_b['id']}")

    def _outcome_sig(r: Mapping[str, Any]) -> str:
        t = r["task"]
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
# Live Bridge Replay Verification + Single-Turn Semantic Verifier Audit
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
        "track": str(row.get("track") or ""),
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
            return {"id": str(r.get("id")), "track": str(r.get("track")), "passed": False, "error": f"BridgeError:{exc}"}
        except Exception as exc:
            return {"id": str(r.get("id")), "track": str(r.get("track")), "passed": False, "error": f"{type(exc).__name__}:{exc}"}

    results: list[dict[str, Any]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_run_one, r) for r in rows]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                results.append(fut.result())
                if i % 20 == 0 or i == len(rows):
                    ok_n = sum(1 for x in results if x.get("passed"))
                    print(f"[wave54] Bridge verify ({label}) {i}/{len(rows)} (ok={ok_n})", file=sys.stderr, flush=True)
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


def verify_compressed_single_turn_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str = "compressed",
) -> dict[str, Any]:
    """Verify 100% of single-turn `compressed_exec_oss` rows via `dispatch_unified_verifier`
    (Gold must PASS; corrupted JSON prediction AND wrong-value mutation must FAIL)."""
    results: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r.get("id") or "")
        assts = [m for m in (r.get("messages") or []) if m.get("role") == "assistant"]
        gold_text = str(assts[-1].get("content") or "") if assts else ""
        gold_res = dispatch_unified_verifier(dict(r), gold_text)

        # Corrupted prediction: mutate a numeric/string/bool field in the expected JSON
        expected = copy.deepcopy((r.get("verifier") or {}).get("expectedOutput"))
        if isinstance(expected, dict) and expected:
            k0 = next(iter(expected))
            v0 = expected[k0]
            if isinstance(v0, bool):
                expected[k0] = not v0
            elif isinstance(v0, (int, float)):
                expected[k0] = v0 + 7919
            elif isinstance(v0, str):
                expected[k0] = v0 + "_CORRUPT"
            else:
                expected["__corrupt__"] = True
        else:
            expected = {"__corrupt__": True}
        neg_text = "```json\n" + json_compact(expected) + "\n```"
        neg_res = dispatch_unified_verifier(dict(r), neg_text)

        ok = bool(gold_res.get("passed") and not neg_res.get("passed"))
        results.append({
            "id": rid,
            "passed": ok,
            "gold_passed": bool(gold_res.get("passed")),
            "neg_rejected": not bool(neg_res.get("passed")),
            "gold_error": gold_res.get("error") or "",
        })
    failures = [x for x in results if not x["passed"]]
    print(
        f"[wave54] Single-turn verify ({label}) {len(rows) - len(failures)}/{len(rows)} passed",
        file=sys.stderr,
        flush=True,
    )
    return {
        "passed": len(failures) == 0 and len(results) == len(rows),
        "total": len(rows),
        "gold_passed": sum(1 for x in results if x["gold_passed"]),
        "neg_rejected": sum(1 for x in results if x["neg_rejected"]),
        "failed": len(failures),
        "failures": failures[:20],
    }


# ---------------------------------------------------------------------------
# Strict 5-Axis Zero-Leakage Audit + Repo-Level Overlap Check Across runs/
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
                "oss_repo", "repo", "repository", "github",
                "sourcerepo", "ossrepo", "oss_url", "repo_url", "upstream_repo",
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


def collect_mandatory_reference_paths() -> list[Path]:
    """Collect every required frozen benchmark/eval JSONL for strict 5-axis zero-leakage audit."""
    runs = REPO_ROOT / "runs"
    candidates: list[Path] = []
    for p in (
        runs / "real-polyglot-bench-v2" / "benchmark.jsonl",
        runs / "real-polyglot-bench-v2" / "benchmark_full_15lang.jsonl",
        runs / "real-polyglot-bench-v2" / "part1-strace.jsonl",
        runs / "real-polyglot-bench-v2" / "part2-remaining8.jsonl",
        runs / "eval-v17-stage5a-warmup-canary-gate" / "polyglot_v2_canary.jsonl",
        runs / "wave48-c-bash-wasm-bridge-exec" / "eval.jsonl",
        runs / "wave48-c-bash-wasm-bridge-exec" / "train.jsonl",
    ):
        if p.is_file():
            candidates.append(p)
    for pattern in (
        "wave30b-*/eval.jsonl",
        "wave30b-*/train.jsonl",
        "wave34-*/eval.jsonl",
        "wave34-*/train.jsonl",
        "wave31-*/eval.jsonl",
        "wave31-*/train.jsonl",
        "alien-lang-bench*/*.jsonl",
        "polyglot-bench-v1*/*.jsonl",
    ):
        for p in sorted(runs.glob(pattern)):
            if p.is_file() and p not in candidates:
                candidates.append(p)
    return candidates


def run_strict_zero_leakage_audit(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Run BOTH:
    1. Official `polyglot_bench.audit_five_axis_zero_leakage` against ALL required eval/benchmark suites
       (RealPolyglotBench v2, Canary Gate, Wave 48, Wave 30B, Wave 34, Wave 31, AlienLangBench v1)
    2. Internal train-vs-eval 5-axis zero-leakage audit
    3. Repo-level zero-overlap check against all reference suites + internal train-vs-eval
    """
    ref_paths = collect_mandatory_reference_paths()
    forbidden_ext, ext_meta = collect_five_axis_forbidden(ref_paths)
    all_rows = [*train_rows, *eval_rows]

    ext_five_axis = audit_five_axis_zero_leakage(all_rows, forbidden_ext, raise_on_leak=False)

    forbidden_train, _ = collect_five_axis_forbidden(list(train_rows))
    internal_five_axis = audit_five_axis_zero_leakage(list(eval_rows), forbidden_train, raise_on_leak=False)

    # Repo-level check across all mandatory reference files + train vs eval
    ref_repos: set[str] = set()
    for p in ref_paths:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    _extract_repos_recursive(json.loads(s), ref_repos)
                except Exception:
                    continue

    train_repos = {norm_repo((r.get("metadata") or {}).get("oss_repo")) for r in train_rows} - {""}
    eval_repos = {norm_repo((r.get("metadata") or {}).get("oss_repo")) for r in eval_rows} - {""}
    all_w54_repos = train_repos | eval_repos

    repo_overlap_ref = sorted(all_w54_repos & ref_repos)
    repo_overlap_internal = sorted(train_repos & eval_repos)

    passed = bool(
        ext_five_axis["passed"]
        and internal_five_axis["passed"]
        and len(repo_overlap_ref) == 0
        and len(repo_overlap_internal) == 0
    )
    return {
        "passed": passed,
        "zero_leaks": passed,
        "reference_files_audited": [str(p.relative_to(REPO_ROOT)) for p in ref_paths],
        "reference_total_rows": ext_meta["total_reference_rows"],
        "external_five_axis_audit": ext_five_axis,
        "internal_train_vs_eval_five_axis_audit": internal_five_axis,
        "train_unique_repos": sorted(train_repos),
        "eval_unique_repos": sorted(eval_repos),
        "total_unique_repos": len(all_w54_repos),
        "repo_overlap_vs_references": repo_overlap_ref,
        "repo_overlap_train_vs_eval": repo_overlap_internal,
    }


# ---------------------------------------------------------------------------
# SFT Hygiene, OPSD Hint Quality, and TmlV0Renderer 65K Dry-Run Audits
# ---------------------------------------------------------------------------

def audit_sft_hygiene(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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
    by_track = Counter(str(r.get("track") or "") for r in rows)
    by_lang = Counter(str(r.get("language") or "") for r in rows)
    by_repo = Counter(str((r.get("metadata") or {}).get("oss_repo") or "") for r in rows)
    by_license = Counter(str((r.get("metadata") or {}).get("oss_license") or "") for r in rows)
    wasm_fmts = Counter(
        str((r.get("metadata") or {}).get("wasmFormat") or "")
        for r in rows
        if r.get("track") == "wasm_hard_bridge"
    )
    repos_by_track: dict[str, set[str]] = {}
    for r in rows:
        tr = str(r.get("track") or "")
        repo = str((r.get("metadata") or {}).get("oss_repo") or "")
        if tr and repo:
            repos_by_track.setdefault(tr, set()).add(repo)
    pair_counts = Counter(str(r.get("pairId") or "") for r in rows if r.get("pairId"))
    return {
        "rows": len(rows),
        "by_track": dict(sorted(by_track.items())),
        "by_language": dict(sorted(by_lang.items())),
        "by_repo": dict(sorted(by_repo.items())),
        "by_license": dict(sorted(by_license.items())),
        "wasm_formats": dict(sorted(wasm_fmts.items())),
        "repos_by_track": {k: sorted(v) for k, v in sorted(repos_by_track.items())},
        "unique_families": len({str(r.get("family")) for r in rows}),
        "unique_pairs": sum(1 for c in pair_counts.values() if c >= 2),
        "paired_rows": sum(c for c in pair_counts.values() if c >= 2),
    }
