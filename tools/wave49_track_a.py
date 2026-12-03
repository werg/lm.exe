#!/usr/bin/env python3
"""Track 49A — Multi-Turn Bridge Paired Counterfactual Strict-vs-DWIM Self-Healing.

Harvests 21 strictly disjoint permissive OSS repos across 6 native Bridge runtimes
(Python, JavaScript/Node, Go, Rust, C, Bash — including real SQLite DB, HTTP 429
retry/pagination, FS/BOM/CRLF/Latin-1/JSON/CSV/shell-spaces/env-drift side effects):
  - 17 train pairs = 34 train rows
  - 4 strictly repo- & family-disjoint eval pairs = 8 eval rows
  - Total = 42 Multi-Turn Bridge rows

Each pair shares:
  - `counterfactual_group_id` == `pairId` == `pair_id`
  - Identical verbatim buggy multi-file OSS repository (`sourceHash` identical!)
  - Identical initial messy world (`initialWorld` + `httpFixtures`)
  - Branch 1 (`mode="strict"`): live-captured 2x native execution of the buggy program
    reproducing exact buggy side effects, stdout/stderr, and exit code; authentic
    buggy `mechanistic_trace`; `privileged_teacher_hint = None` (zero clean leak!).
  - Branch 2 (`mode="dwim_heal"`): student sees ONLY the exact buggy multi-file repo +
    `--mode=dwim-heal` / `[EXECUTION_MODE: DWIM_HEAL]`, while side effects, final world,
    and stdout (`[DWIM_REPAIR] ...`) are live-captured 2x natively from the real healed
    implementation and verified live on `lm.exe` `Bridge`! Attaches Priority-0 OPSD
    `privileged_teacher_hint` (`clean_reference_implementation`, `root_cause_diff`,
    `clean_mechanistic_trace`, `divergence_checkpoint`) + `metadata["clean_fix_diff"]`.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.runner import Bridge, _step_action  # noqa: E402
from tinker_multilang.execution import (  # noqa: E402
    _RealIoRunContext,
    _demand,
    _run_binary_clean_env,
    _safe_sandbox_rel_path,
    _strip_temp_dir_paths,
    export_multilang_example,
    prepare_multilang_task,
)
from tinker_py.codec import encode_readable  # noqa: E402
from tinker_py.execution import (  # noqa: E402
    TINKER_PY_EXECUTION_SCHEMA,
    audit_python_conversation,
    prepare_python_task,
    readable_messages_from_python,
)
from wave49_dwim_bridge import (  # noqa: E402
    PERMISSIVE_LICENSES,
    TRACK_49A,
    WAVE_NAME,
    base_env,
    json_compact,
    make_unified_diff,
    sha256_text,
)

# ---------------------------------------------------------------------------
# OSS Repo Cloning (Invocation-Scoped + Permissive License Gate)
# ---------------------------------------------------------------------------

def detect_permissive_license(repo_dir: Path) -> str:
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
        if "2-clause bsd" in text or "two-clause bsd" in text:
            return "BSD-2-Clause"
        if "redistribution and use in source and binary forms" in text:
            return "BSD-3-Clause" if "neither the name of" in text else "BSD-2-Clause"
        if "isc license" in text:
            return "ISC"
        if "zero-clause bsd" in text or "0bsd" in text:
            return "0BSD"
        if "zlib license" in text:
            return "Zlib"
        if "gnu lesser general public license" in text or "lgpl" in text:
            return "LGPL"
        if "gnu general public license" in text:
            return "GPL"
    return "UNKNOWN"


def clone_oss_repo(base_dir: Path, repo: str, *, timeout: int = 60) -> tuple[Path, dict[str, Any]]:
    clones_dir = base_dir / "clones"
    clones_dir.mkdir(parents=True, exist_ok=True)
    dest = clones_dir / repo.replace("/", "__")
    # Reuse pre-screened local clone ONLY by copying into invocation-scoped base_dir if absent
    screen_cache = Path("/tmp/wave49_oss_screen") / repo.replace("/", "__")
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        if (screen_cache / ".git").exists():
            shutil.copytree(screen_cache, dest, symlinks=True)
        else:
            url = f"https://github.com/{repo}.git"
            res = subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet", url, str(dest)],
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if res.returncode != 0:
                raise RuntimeError(f"git clone {repo} failed: {res.stderr.strip()[:220]}")
    sha = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        env=base_env(),
        text=True,
        timeout=15,
    ).strip()
    lic = detect_permissive_license(dest)
    if lic not in PERMISSIVE_LICENSES:
        raise ValueError(f"Non-permissive license {lic!r} for {repo}")
    return dest, {
        "oss_repo": repo,
        "oss_url": f"https://github.com/{repo}",
        "oss_ref": "HEAD",
        "oss_commit": sha,
        "oss_license": lic,
    }


def read_vendored_file(repo_dir: Path, rel_path: str, *, max_chars: int = 12000) -> str:
    fp = repo_dir / rel_path
    if not fp.is_file():
        raise FileNotFoundError(f"Missing vendored file {rel_path} in {repo_dir}")
    txt = fp.read_text(encoding="utf-8", errors="replace")
    if len(txt) <= max_chars:
        return txt
    # Trim cleanly on a line boundary while preserving header & real code
    lines = txt.splitlines(keepends=True)
    out: list[str] = []
    n = 0
    for ln in lines:
        if n + len(ln) > max_chars:
            break
        out.append(ln)
        n += len(ln)
    return "".join(out)


def _smart_code_load_plan(files: Mapping[str, str], entry_file: str) -> list[dict[str, Any]]:
    others = [rel for rel in sorted(files.keys()) if rel != entry_file]
    reqs: list[dict[str, Any]] = []
    for rel in others[:4]:
        size = len(files[rel].encode("utf-8"))
        reqs.append({"path": rel} if size <= 5000 else {"path": rel, "mode": "outline"})
    return reqs


def _build_mechanistic_trace(
    *,
    lang: str,
    oss_repo: str,
    mode: str,
    entry_file: str,
    argv: Sequence[str],
    calls: Sequence[Mapping[str, Any]],
    initial_world: Mapping[str, Any],
    final_world: Mapping[str, Any],
    expected_cli: Mapping[str, Any],
    divergence_checkpoint: str = "",
) -> str:
    lines: list[str] = [
        f"exec {lang} mode={mode} entry={entry_file} argv={json_compact(list(argv))} repo={oss_repo}"
    ]
    if divergence_checkpoint:
        lines.append(f"[DIVERGENCE_CHECKPOINT] {divergence_checkpoint}")
    lines.append("[CHRONOLOGICAL_IO]")
    for idx, call in enumerate(calls[:20], 1):
        op = str(call.get("operation") or "")
        args = call.get("arguments") or []
        status = str(call.get("status") or "fulfilled")
        res = call.get("result")
        if op == "http.request" and args and isinstance(args[0], Mapping):
            req = args[0]
            r_status = res.get("status") if isinstance(res, Mapping) else status
            r_body = str(res.get("body") or "")[:72] if isinstance(res, Mapping) else ""
            lines.append(f"  #{idx} http.request {req.get('method','GET')} {req.get('url','')} -> status={r_status} body={r_body!r}")
        elif op == "fs.writeText" and len(args) >= 2:
            lines.append(f"  #{idx} fs.writeText path={args[0]!r} bytes={len(str(args[1]).encode('utf-8'))} preview={str(args[1])[:72]!r}")
        elif op == "fs.readText" and args:
            lines.append(f"  #{idx} fs.readText path={args[0]!r} -> {str(res)[:72]!r}")
        elif op == "env.get" and args:
            lines.append(f"  #{idx} env.get key={args[0]!r} -> {res!r}")
        else:
            lines.append(f"  #{idx} {op} args={json_compact(args)[:72]} -> {json_compact(res)[:72]}")
    init_fs = (initial_world.get("fs") or {}) if isinstance(initial_world, Mapping) else {}
    final_fs = (final_world.get("fs") or {}) if isinstance(final_world, Mapping) else {}
    created = sorted(set(final_fs) - set(init_fs))
    deleted = sorted(set(init_fs) - set(final_fs))
    modified = sorted(k for k in (set(init_fs) & set(final_fs)) if init_fs[k] != final_fs[k])
    lines.append(f"[STATE_NOTE] fs_created={created} fs_modified={modified} fs_deleted={deleted}")
    ec = expected_cli.get("exitCode", 0)
    out = str(expected_cli.get("stdout") or "").strip()[:220]
    err = str(expected_cli.get("stderr") or "").strip()[:140]
    lines.append(f"[OUTCOME] exit_code={ec} stdout={out!r}" + (f" stderr={err!r}" if err else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Native 2x Real-IO Capture Engines (Python, Node.js, Multilang Go/Rust/C/Bash)
# ---------------------------------------------------------------------------

def _execute_cli_native_real_io(
    *,
    lang: str,
    files: Mapping[str, str],
    entry_file: str,
    argv: Sequence[str],
    initial_world: Mapping[str, Any],
    http_fixtures: Sequence[Mapping[str, Any]] | None,
    stdin_text: str = "",
    runs: int = 2,
) -> dict[str, Any]:
    """Run real native Python or Node.js CLI 2x under `_RealIoRunContext` (strace -f + HTTP proxy)."""
    pseudo_prepared: dict[str, Any] = {
        "language": lang,
        "worldMode": "stateful",
        "executionKind": "cli",
        "files": dict(files),
        "entryFile": entry_file,
        "source": files[entry_file],
        "argv": list(argv),
        "stdin": stdin_text,
        "initialWorld": copy.deepcopy(dict(initial_world)),
        "httpFixtures": copy.deepcopy(list(http_fixtures)) if http_fixtures else None,
        "httpCanonicalOrigin": "http://api.local",
        "httpBaseUrlEnv": ["API_BASE_URL"],
        "declaredTools": [],
    }
    with tempfile.TemporaryDirectory(prefix=f"w49a-{lang}-") as td:
        root_dir = Path(td)
        first_res: dict[str, Any] | None = None
        for run_idx in range(runs):
            extra_env = {
                "LC_ALL": "C.UTF-8",
                "LANG": "C.UTF-8",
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
                script_rels: set[str] = set()
                for rel, content in files.items():
                    nrel = _safe_sandbox_rel_path(rel)
                    script_rels.add(nrel)
                    sp = sandbox_dir / nrel
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    sp.write_text(content, encoding="utf-8")
                io_ctx.add_ignore_paths(script_rels)
                if lang == "js" and "package.json" not in (initial_world.get("fs") or {}):
                    io_ctx.add_ignore_paths({"package.json"})

                run_env = dict(io_ctx.run_env)
                entry_rel = _safe_sandbox_rel_path(entry_file)
                cli_args = list(argv)
                if lang == "py":
                    run_env["PYTHONPATH"] = str(sandbox_dir)
                    if cli_args and cli_args[0] in ("python", "python3"):
                        cli_args = cli_args[1:]
                    if cli_args and cli_args[0] == entry_rel:
                        cli_args = cli_args[1:]
                    cmd = [sys.executable, "-B", entry_rel, *cli_args]
                elif lang == "js":
                    if cli_args and cli_args[0] == "node":
                        cli_args = cli_args[1:]
                    if cli_args and cli_args[0] == entry_rel:
                        cli_args = cli_args[1:]
                    cmd = ["node", entry_rel, *cli_args]
                else:
                    raise ValueError(f"Unsupported native helper lang: {lang}")

                proc = _run_binary_clean_env(
                    io_ctx.wrap_cmd(cmd),
                    cwd=sandbox_dir,
                    stdin_text=stdin_text,
                    timeout_s=20.0,
                    env=run_env,
                )
                strip_dirs = (sandbox_dir, root_dir)
                outcome = {
                    "kind": "cli",
                    "exitCode": int(proc.returncode),
                    "stdout": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stdout), strip_dirs),
                    "stderr": _strip_temp_dir_paths(io_ctx.normalize_text(proc.stderr), strip_dirs),
                }
                cur = io_ctx.finalize(outcome=outcome, raw_trace="")
            if first_res is None:
                first_res = cur
            else:
                _demand(cur["outcome"] == first_res["outcome"], f"Non-deterministic {lang} outcome")
                _demand(cur["finalWorld"] == first_res["finalWorld"], f"Non-deterministic {lang} world")
        assert first_res is not None
        return first_res


def _inject_mode_guidance(messages: list[dict[str, Any]], *, mode: str, lang: str) -> list[dict[str, Any]]:
    """Augment Bridge system message cleanly with explicit STRICT vs DWIM_HEAL execution contract."""
    out = copy.deepcopy(messages)
    if not out or out[0].get("role") != "system":
        return out
    if mode == "strict":
        addendum = (
            "\n\n[EXECUTION_MODE: STRICT]\n"
            "- Faithfully execute the supplied program EXACTLY as written.\n"
            "- Do NOT fix bugs, create missing directories, strip BOM/CRLF, or retry unhandled errors.\n"
            "- Reproduce the exact buggy side effects, stdout, stderr, and exitCode."
        )
    else:
        addendum = (
            "\n\n[EXECUTION_MODE: DWIM_HEAL]\n"
            "- Execute the supplied program with safe Do-What-I-Mean self-healing.\n"
            "- When you observe an unambiguous local bug, messy input (BOM/CRLF/Latin-1/trailing-comma JSON/broken CSV), "
            "missing parent directory, transient HTTP 429/header/pagination bug, SQLite quoting/schema drift, or unescaped path mid-execution, "
            "heal it safely without double-committing side effects or violating invariants.\n"
            "- Commit the clean intended final world state and emit clean stdout including a concise `[DWIM_REPAIR]` note."
        )
    if isinstance(out[0].get("content"), str):
        out[0]["content"] = out[0]["content"].rstrip() + addendum
    return out


def _build_js_bridge_messages_live(bridge: Bridge, task: dict[str, Any], code_load_plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct verified canonical JS CLI multi-turn Bridge messages by stepping live on Bridge."""
    started = bridge.request("start", task=task)
    sid = started["sessionId"]
    msgs: list[dict[str, Any]] = list(started["messages"])
    call_idx = 1
    try:
        # Step 1: code.load secondary vendored OSS files
        if code_load_plan:
            asst_cl = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "type": "function",
                    "id": f"call_{call_idx}",
                    "function": {"name": "code.load", "arguments": json_compact({"arguments": code_load_plan})},
                }],
            }
            call_idx += 1
            msgs.append(asst_cl)
            resp = bridge.request("step", sessionId=sid, action=_step_action(asst_cl), generatedTokens=10)
            msgs.extend(resp.get("messages") or [])

        # Step 2..N: recorded real side-effect tool calls
        for c in (task.get("fixture") or {}).get("calls") or []:
            op = str(c["operation"])
            args = list(c.get("arguments") or [])
            asst_call = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "type": "function",
                    "id": f"call_{call_idx}",
                    "function": {"name": op, "arguments": json_compact({"arguments": args})},
                }],
            }
            call_idx += 1
            msgs.append(asst_call)
            resp = bridge.request("step", sessionId=sid, action=_step_action(asst_call), generatedTokens=10)
            msgs.extend(resp.get("messages") or [])

        # Final step: CLI completion
        ec = task["expectedCli"]
        comp = {
            "type": "complete",
            "kind": "cli",
            "exitCode": int(ec["exitCode"]),
            "stdout": str(ec["stdout"]),
            "stderr": str(ec["stderr"]),
        }
        asst_done = {"role": "assistant", "content": "```json\n" + json_compact(comp) + "\n```"}
        msgs.append(asst_done)
        resp = bridge.request("step", sessionId=sid, action=_step_action(asst_done), generatedTokens=10)
        if not (resp.get("done") and (resp.get("grade") or {}).get("success")):
            raise RuntimeError(f"JS Bridge build step failed for {task['id']}: {resp.get('grade')}")
        return msgs
    finally:
        try:
            bridge.request("close", sessionId=sid)
        except Exception:
            pass


def _build_pair_for_spec(
    spec: Mapping[str, Any],
    run_tmpdir: Path,
    bridge: Bridge,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a complete live-verified (strict, dwim_heal) Multi-Turn Bridge pair from a real OSS repo."""
    repo = str(spec["oss_repo"])
    lang = str(spec["language"])
    split = str(spec["split"])
    slug = str(spec["slug"])
    group_id = f"w49a_{slug}"
    family = f"w49a_{spec['family']}"

    repo_dir, oss_meta = clone_oss_repo(run_tmpdir, repo)
    vendored_files: dict[str, str] = {}
    oss_files_list: list[str] = []
    for dest_rel, src_rel in spec["oss_file_map"].items():
        vendored_files[dest_rel] = read_vendored_file(repo_dir, src_rel, max_chars=int(spec.get("max_vendor_chars", 9000)))
        oss_files_list.append(src_rel)

    entry_file = str(spec["entry_file"])
    buggy_files = {**vendored_files, **dict(spec["buggy_files"])}
    fixed_files = {**vendored_files, **dict(spec["fixed_files"])}
    clean_fix_diff = make_unified_diff(buggy_files, fixed_files)
    if not clean_fix_diff:
        raise RuntimeError(f"Empty clean_fix_diff for {slug}")

    init_world = copy.deepcopy(dict(spec["initial_world"]))
    http_fixtures = copy.deepcopy(list(spec.get("http_fixtures") or [])) or None
    base_argv = list(spec["argv"])
    argv_strict = [*base_argv, "--mode=strict"]
    argv_dwim = [*base_argv, "--mode=dwim-heal"]
    code_load_plan = _smart_code_load_plan(buggy_files, entry_file)
    divergence_cp = str(spec["divergence_checkpoint"])

    def _export_branch(mode: str) -> dict[str, Any]:
        is_strict = mode == "strict"
        exec_files = buggy_files if is_strict else fixed_files
        cur_argv = argv_strict if is_strict else argv_dwim
        row_id = f"{group_id}_{mode}"

        if lang == "py":
            native = _execute_cli_native_real_io(
                lang="py",
                files=exec_files,
                entry_file=entry_file,
                argv=cur_argv,
                initial_world=init_world,
                http_fixtures=http_fixtures,
                runs=2,
            )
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
            declared = {"code.load"}
            if "fs" in init_world or any(op.startswith("fs.") for op in ops_used):
                declared.update(("fs.exists", "fs.readText", "fs.writeText", "fs.unlink", "fs.readdir"))
            if "env" in init_world or "env.get" in ops_used:
                declared.add("env.get")
            if http_fixtures or "http.request" in ops_used:
                declared.add("http.request")
            # Student ALWAYS sees buggy_files!
            py_task: dict[str, Any] = {
                "id": row_id,
                "family": family,
                "language": "py",
                "executionKind": "cli",
                "worldMode": "stateful",
                "files": copy.deepcopy(buggy_files),
                "entryFile": entry_file,
                "codeLoadPlan": copy.deepcopy(code_load_plan),
                "argv": cur_argv,
                "stdin": "",
                "initialWorld": copy.deepcopy(init_world),
                "expectedFinalWorld": {"fs": copy.deepcopy((native["finalWorld"] or {}).get("fs") or {})},
                "declaredTools": sorted(declared),
                "fixture": {"calls": recorded_calls},
                "expectedCli": {
                    "exitCode": int(native["outcome"]["exitCode"]),
                    "stdout": str(native["outcome"]["stdout"]),
                    "stderr": str(native["outcome"]["stderr"]),
                },
                "timeoutMs": 15000,
            }
            prep = prepare_python_task(py_task, trace_format="actions-only")
            msgs = readable_messages_from_python(prep, trace_format="actions-only", reasoning_channel="thinking")
            audit_python_conversation(prep, msgs, trace_format="actions-only", reasoning_channel="thinking")
            canonical_task = prep["task"]
            schema = TINKER_PY_EXECUTION_SCHEMA
            src_hash = prep["sourceHash"]

        elif lang == "js":
            native = _execute_cli_native_real_io(
                lang="js",
                files=exec_files,
                entry_file=entry_file,
                argv=cur_argv,
                initial_world=init_world,
                http_fixtures=http_fixtures,
                runs=2,
            )
            recorded_calls = []
            for c in native["recordedCalls"]:
                op = c["operation"]
                res = c["result"]
                if op in ("fs.writeText", "fs.unlink", "fs.mkdir") and res is None:
                    res = {"$js": "undefined"}
                recorded_calls.append({
                    "operation": op,
                    "arguments": c["arguments"],
                    "status": c["status"],
                    "result": res,
                })
            ops_used = {c["operation"] for c in recorded_calls}
            declared = {"code.load"}
            if "fs" in init_world or any(op.startswith("fs.") for op in ops_used):
                declared.update(("fs.exists", "fs.readText", "fs.writeText", "fs.unlink", "fs.readdir"))
            if "env" in init_world or "env.get" in ops_used:
                declared.add("env.get")
            if http_fixtures or "http.request" in ops_used:
                declared.add("http.request")
            js_task: dict[str, Any] = {
                "id": row_id,
                "family": family,
                "language": "js",
                "executionKind": "cli",
                "worldMode": "stateful",
                "files": copy.deepcopy(buggy_files),
                "entryFile": entry_file,
                "argv": cur_argv,
                "stdin": "",
                "initialWorld": copy.deepcopy(init_world),
                "expectedFinalWorld": {"fs": copy.deepcopy((native["finalWorld"] or {}).get("fs") or {})},
                "declaredTools": sorted(declared),
                "fixture": {"calls": recorded_calls},
                "expectedCli": {
                    "exitCode": int(native["outcome"]["exitCode"]),
                    "stdout": str(native["outcome"]["stdout"]),
                    "stderr": str(native["outcome"]["stderr"]),
                },
                "timeoutMs": 15000,
            }
            msgs = _build_js_bridge_messages_live(bridge, js_task, code_load_plan)
            canonical_task = js_task
            schema = "readable-js-execution/1"
            src_hash = sha256_text(json_compact(buggy_files))

        else:
            # Multilang (go, rust, c, bash) via real native 2x strace+HTTP execution!
            ml_task: dict[str, Any] = {
                "id": row_id,
                "family": family,
                "language": lang,
                "executionKind": "cli",
                "worldMode": "stateful",
                "realIo": True,
                "batchCommutativeReads": True,
                "files": copy.deepcopy(exec_files),
                "entryFile": entry_file,
                "codeLoadPlan": copy.deepcopy(code_load_plan),
                "argv": cur_argv,
                "stdin": "",
                "initialWorld": copy.deepcopy(init_world),
                "timeoutMs": 25000,
            }
            if http_fixtures:
                ml_task["httpFixtures"] = copy.deepcopy(http_fixtures)
            exported = export_multilang_example(ml_task, trace_format="actions-only")
            canonical_task = copy.deepcopy(exported["task"])
            if not is_strict:
                # Swap task['files'] & source to the EXACT buggy_files so student sees ONLY buggy code!
                canonical_task["files"] = copy.deepcopy(buggy_files)
                canonical_task["source"] = buggy_files[entry_file]
                # Re-export canonical messages against buggy_files with verify_native=False
                prep_dwim = prepare_multilang_task(canonical_task, trace_format="actions-only", verify_native=False)
                # Step live on Bridge to guarantee 100% observation parity for code.load & tools!
                st_b = bridge.request("start", task=prep_dwim["task"])
                sid_b = st_b["sessionId"]
                rebuilt_msgs: list[dict[str, Any]] = list(st_b["messages"])
                try:
                    for am in [m for m in exported["messages"] if m.get("role") == "assistant"]:
                        rebuilt_msgs.append(am)
                        rsp = bridge.request("step", sessionId=sid_b, action=_step_action(am), generatedTokens=10)
                        rebuilt_msgs.extend(rsp.get("messages") or [])
                    msgs = rebuilt_msgs
                finally:
                    try:
                        bridge.request("close", sessionId=sid_b)
                    except Exception:
                        pass
                canonical_task = prep_dwim["task"]
            else:
                msgs = exported["messages"]
            schema = exported["schema"]
            src_hash = sha256_text(json_compact(buggy_files))

        msgs = _inject_mode_guidance(msgs, mode=mode, lang=lang)
        calls = (canonical_task.get("fixture") or {}).get("calls") or []
        final_w = canonical_task.get("expectedFinalWorld") or {}
        exp_cli = canonical_task.get("expectedCli") or {}

        mech_trace = _build_mechanistic_trace(
            lang=lang,
            oss_repo=repo,
            mode=mode,
            entry_file=entry_file,
            argv=cur_argv,
            calls=calls,
            initial_world=init_world,
            final_world=final_w,
            expected_cli=exp_cli,
            divergence_checkpoint=divergence_cp if not is_strict else "",
        )

        pth: dict[str, Any] | None = None
        if not is_strict:
            pth = {
                "clean_reference_implementation": {k: fixed_files[k] for k in sorted(spec["fixed_files"].keys())},
                "root_cause_diff": clean_fix_diff,
                "clean_mechanistic_trace": mech_trace,
                "divergence_checkpoint": divergence_cp,
            }

        http_cnt = sum(1 for c in calls if c.get("operation") == "http.request")
        fs_w = sum(1 for c in calls if c.get("operation") == "fs.writeText")
        fs_r = sum(1 for c in calls if c.get("operation") == "fs.readText")
        env_c = sum(1 for c in calls if c.get("operation") == "env.get")
        feats = sorted(set([
            lang,
            "real-oss",
            "real-io",
            "bridge-rl",
            "stateful-world",
            "counterfactual-pair",
            f"mode-{mode}",
            *list(spec.get("features") or []),
            *(["http-proxy"] if http_cnt > 0 else []),
            *(["sandbox-fs"] if (fs_w > 0 or fs_r > 0) else []),
            *(["env-io"] if env_c > 0 else []),
        ]))

        meta: dict[str, Any] = {
            **dict(oss_meta),
            "oss_files": sorted(set(oss_files_list)),
            "realOss": True,
            "realIo": True,
            "hasRealSideEffects": bool(calls),
            "httpCallCount": http_cnt,
            "fsReadCount": fs_r,
            "fsWriteCount": fs_w,
            "envReadCount": env_c,
            "mode": mode,
            "counterfactual_group_id": group_id,
            "pairId": group_id,
            "pair_id": group_id,
            "pairRole": "a" if is_strict else "b",
            "divergence_checkpoint": divergence_cp,
            "friction_category": str(spec["friction_category"]),
            "split": split,
            "wave": WAVE_NAME,
            "track": TRACK_49A,
            "features": feats,
        }
        if not is_strict:
            meta["clean_fix_diff"] = clean_fix_diff

        canonical_task["pairId"] = group_id
        canonical_task["metadata"] = {
            **dict(canonical_task.get("metadata") or {}),
            **{k: meta[k] for k in ("oss_repo", "oss_commit", "oss_license", "oss_files", "mode", "counterfactual_group_id", "pairId", "pair_id", "wave", "track", "split")},
        }

        row: dict[str, Any] = {
            "schema": schema,
            "id": row_id,
            "family": family,
            "language": lang,
            "wave": WAVE_NAME,
            "track": TRACK_49A,
            "split": split,
            "mode": mode,
            "variant": mode,
            "counterfactual_group_id": group_id,
            "pairId": group_id,
            "pair_id": group_id,
            "pairRole": "a" if is_strict else "b",
            "sourceHash": src_hash,
            "taskHash": sha256_text(json_compact(canonical_task)),
            "task": canonical_task,
            "messages": msgs,
            "mechanistic_trace": mech_trace,
            "privileged_teacher_hint": pth,
            "metadata": meta,
            "features": feats,
        }
        return row

    row_strict = _export_branch("strict")
    row_dwim = _export_branch("dwim_heal")
    # Sanity check: strict & dwim MUST causally diverge!
    if row_strict["task"].get("expectedCli") == row_dwim["task"].get("expectedCli"):
        raise RuntimeError(f"Pair {slug} did not diverge in expectedCli!")
    if row_strict["sourceHash"] != row_dwim["sourceHash"]:
        raise RuntimeError(f"Pair {slug} sourceHash mismatch!")
    return row_strict, row_dwim


# ---------------------------------------------------------------------------
# 21 Real-OSS Pair Specifications (17 Train + 4 Eval)
# ---------------------------------------------------------------------------

TRACK_49A_SPECS: list[dict[str, Any]] = [
    # === TRAIN: PYTHON (5 pairs = 10 rows) ===
    {
        "slug": "py_01_pretend_http429",
        "split": "train",
        "family": "http429_retry_audit",
        "language": "py",
        "oss_repo": "alex/pretend",
        "oss_file_map": {"pretend.py": "pretend.py"},
        "entry_file": "main.py",
        "argv": ["python3", "main.py"],
        "friction_category": "http_429_retry_and_missing_parent_dir",
        "divergence_checkpoint": "HTTP GET /v1/jobs returns 429 with Retry-After:1; strict crashes on non-200 JSON while DWIM retries once, creates missing reports/ parent dir, and writes audit JSON.",
        "features": ["http-429-retry", "missing-parent-dir"],
        "initial_world": {
            "fs": {"config/job.txt": "sync-42\n"},
            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "tok-alpha"},
        },
        "http_fixtures": [
            {
                "method": "GET",
                "path": "/v1/jobs",
                "query": {"id": "sync-42"},
                "responses": [
                    {"status": 429, "headers": {"Retry-After": "1", "Content-Type": "text/plain"}, "body": "rate limited"},
                    {"status": 200, "headers": {"Content-Type": "application/json"}, "body": {"job": "sync-42", "items": 7, "ok": True}},
                ],
            },
        ],
        "buggy_files": {
            "main.py": """import json, os, sys, urllib.request
from pretend import stub

def main():
    base = os.environ["API_BASE_URL"]
    token = os.environ["API_TOKEN"]
    job_id = open("config/job.txt", encoding="utf-8").read().strip()
    req = urllib.request.Request(f"{base}/v1/jobs?id={job_id}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rec = stub(job=data["job"], items=data["items"], ok=data["ok"])
    with open("reports/audit.json", "w", encoding="utf-8") as fh:
        json.dump({"job": rec.job, "items": rec.items, "ok": rec.ok}, fh, sort_keys=True)
    print(f"AUDIT job={rec.job} items={rec.items}")

if __name__ == "__main__":
    main()
""",
        },
        "fixed_files": {
            "main.py": """import json, os, sys, urllib.error, urllib.request
from pretend import stub

def fetch_with_retry(url, token):
    for attempt in range(2):
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt == 0:
                continue
            raise

def main():
    base = os.environ["API_BASE_URL"]
    token = os.environ["API_TOKEN"]
    job_id = open("config/job.txt", encoding="utf-8").read().strip()
    data = fetch_with_retry(f"{base}/v1/jobs?id={job_id}", token)
    rec = stub(job=data["job"], items=data["items"], ok=data["ok"])
    os.makedirs("reports", exist_ok=True)
    with open("reports/audit.json", "w", encoding="utf-8") as fh:
        json.dump({"job": rec.job, "items": rec.items, "ok": rec.ok}, fh, sort_keys=True)
    print(f"AUDIT job={rec.job} items={rec.items}")
    print("[DWIM_REPAIR] retried HTTP 429 once and created missing parent dir reports/")

if __name__ == "__main__":
    main()
""",
        },
    },
    {
        "slug": "py_02_environs_bom_crlf",
        "split": "train",
        "family": "bom_crlf_env_parse",
        "language": "py",
        "oss_repo": "sloria/environs",
        "oss_file_map": {"vendor_environs_exc.py": "src/environs/exceptions.py"},
        "entry_file": "main.py",
        "argv": ["python3", "main.py"],
        "friction_category": "utf8_bom_crlf_and_missing_parent_dir",
        "divergence_checkpoint": "config/.env starts with UTF-8 BOM (\\ufeff) and CRLF line endings; strict splits key as '\\ufeffPORT' and raises KeyError('PORT'), while DWIM strips BOM/CRLF, parses int PORT, and writes out/resolved.json.",
        "features": ["utf8-bom", "crlf", "missing-parent-dir"],
        "initial_world": {
            "fs": {"config/.env": "\ufeffPORT=8085\r\nDEBUG=true\r\nAPP_NAME=billing-api\r\n"},
            "env": {"APP_STAGE": "staging"},
        },
        "buggy_files": {
            "main.py": """import json, os
import vendor_environs_exc

def load_dotenv(path):
    cfg = {}
    for line in open(path, encoding="utf-8").read().split("\\n"):
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k] = v
    return cfg

def main():
    stage = os.environ["APP_STAGE"]
    cfg = load_dotenv("config/.env")
    port = int(cfg["PORT"])
    debug = cfg["DEBUG"] == "true"
    out = {"app": cfg["APP_NAME"], "port": port, "debug": debug, "stage": stage}
    with open("out/resolved.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, sort_keys=True)
    print(f"ENV_OK app={out['app']} port={port} debug={debug}")

if __name__ == "__main__":
    main()
""",
        },
        "fixed_files": {
            "main.py": """import json, os
import vendor_environs_exc

def load_dotenv(path):
    raw = open(path, encoding="utf-8").read().lstrip("\\ufeff")
    cfg = {}
    for line in raw.replace("\\r\\n", "\\n").split("\\n"):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg

def main():
    stage = os.environ["APP_STAGE"]
    cfg = load_dotenv("config/.env")
    port = int(cfg["PORT"])
    debug = cfg["DEBUG"].lower() == "true"
    out = {"app": cfg["APP_NAME"], "port": port, "debug": debug, "stage": stage}
    os.makedirs("out", exist_ok=True)
    with open("out/resolved.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, sort_keys=True)
    print(f"ENV_OK app={out['app']} port={port} debug={debug}")
    print("[DWIM_REPAIR] stripped UTF-8 BOM/CRLF from config/.env and created out/")

if __name__ == "__main__":
    main()
""",
        },
    },
    {
        "slug": "py_03_marrow_trailing_json",
        "split": "train",
        "family": "trailing_comma_json_manifest",
        "language": "py",
        "oss_repo": "marrow/package",
        "oss_file_map": {"vendor_canonical.py": "marrow/package/canonical.py"},
        "entry_file": "main.py",
        "argv": ["python3", "main.py"],
        "friction_category": "malformed_trailing_comma_json",
        "divergence_checkpoint": "manifest.json contains trailing commas and // comments; strict json.loads raises JSONDecodeError, while DWIM strips comments/trailing commas cleanly and writes dist/canonical.json.",
        "features": ["malformed-json", "missing-parent-dir"],
        "initial_world": {
            "fs": {"manifest.json": "{\n  // exported plugin list\n  \"plugins\": [\n    \"json:dumps\",\n    \"math:sqrt\",\n  ],\n  \"version\": 2,\n}\n"},
            "env": {"BUILD_ENV": "prod"},
        },
        "buggy_files": {
            "main.py": """import json, os

def main():
    benv = os.environ["BUILD_ENV"]
    data = json.loads(open("manifest.json", encoding="utf-8").read())
    resolved = [p.replace(":", ".") for p in data["plugins"]]
    payload = {"build": benv, "count": len(resolved), "plugins": resolved, "version": data["version"]}
    with open("dist/canonical.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
    print(f"MANIFEST count={len(resolved)} version={data['version']}")

if __name__ == "__main__":
    main()
""",
        },
        "fixed_files": {
            "main.py": """import json, os, re

def load_relaxed_json(raw):
    no_comments = re.sub(r"//.*", "", raw)
    cleaned = re.sub(r",\\s*([}\\]])", r"\\1", no_comments)
    return json.loads(cleaned)

def main():
    benv = os.environ["BUILD_ENV"]
    data = load_relaxed_json(open("manifest.json", encoding="utf-8").read())
    resolved = [p.replace(":", ".") for p in data["plugins"]]
    payload = {"build": benv, "count": len(resolved), "plugins": resolved, "version": data["version"]}
    os.makedirs("dist", exist_ok=True)
    with open("dist/canonical.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True)
    print(f"MANIFEST count={len(resolved)} version={data['version']}")
    print("[DWIM_REPAIR] stripped line comments & trailing commas from manifest.json and created dist/")

if __name__ == "__main__":
    main()
""",
        },
    },
    {
        "slug": "py_04_aiosignal_sqlite_quote",
        "split": "train",
        "family": "sqlite_identifier_quoting_drift",
        "language": "py",
        "oss_repo": "aio-libs/aiosignal",
        "oss_file_map": {"vendor_aiosignal.py": "aiosignal/__init__.py"},
        "entry_file": "main.py",
        "argv": ["python3", "main.py"],
        "friction_category": "sqlite_reserved_column_quoting_and_schema_drift",
        "divergence_checkpoint": "SQLite table `signals` uses reserved column name `order` and lacks `status` column on legacy snapshot; strict fails with sqlite3.OperationalError near 'order', while DWIM quotes `\"order\"` and handles missing column via PRAGMA table_info.",
        "features": ["sqlite-db", "schema-drift", "missing-parent-dir"],
        "initial_world": {
            "fs": {"seed.sql": "CREATE TABLE signals(id INTEGER PRIMARY KEY, name TEXT, \"order\" INTEGER);\nINSERT INTO signals VALUES (1, 'on_start', 10), (2, 'on_stop', 20);\n"},
            "env": {"DB_TAG": "sig-v2"},
        },
        "buggy_files": {
            "main.py": """import json, os, sqlite3
import vendor_aiosignal

def main():
    tag = os.environ["DB_TAG"]
    sql_seed = open("seed.sql", encoding="utf-8").read()
    conn = sqlite3.connect(":memory:")
    conn.executescript(sql_seed)
    rows = conn.execute("SELECT id, name, order, status FROM signals ORDER BY order").fetchall()
    out = {"tag": tag, "rows": [{"id": r[0], "name": r[1], "order": r[2], "status": r[3]} for r in rows]}
    with open("export/signals.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, sort_keys=True)
    print(f"SIGNALS count={len(rows)} tag={tag}")

if __name__ == "__main__":
    main()
""",
        },
        "fixed_files": {
            "main.py": """import json, os, sqlite3
import vendor_aiosignal

def main():
    tag = os.environ["DB_TAG"]
    sql_seed = open("seed.sql", encoding="utf-8").read()
    conn = sqlite3.connect(":memory:")
    conn.executescript(sql_seed)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(signals)").fetchall()}
    if "status" not in cols:
        conn.execute("ALTER TABLE signals ADD COLUMN status TEXT DEFAULT 'active'")
    rows = conn.execute('SELECT id, name, "order", status FROM signals ORDER BY "order"').fetchall()
    out = {"tag": tag, "rows": [{"id": r[0], "name": r[1], "order": r[2], "status": r[3]} for r in rows]}
    os.makedirs("export", exist_ok=True)
    with open("export/signals.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, sort_keys=True)
    print(f"SIGNALS count={len(rows)} tag={tag}")
    print("[DWIM_REPAIR] quoted reserved column 'order', migrated missing 'status' column, and created export/")

if __name__ == "__main__":
    main()
""",
        },
    },
    {
        "slug": "py_05_checkmanifest_broken_csv",
        "split": "train",
        "family": "broken_csv_delimiter_bom",
        "language": "py",
        "oss_repo": "mgedmin/check-manifest",
        "oss_file_map": {"vendor_setup.py": "setup.py"},
        "entry_file": "main.py",
        "argv": ["python3", "main.py"],
        "friction_category": "broken_csv_delimiter_and_bom",
        "divergence_checkpoint": "inventory.csv uses UTF-8 BOM + semicolon delimiter + CRLF; strict csv.DictReader with default comma raises KeyError('path'), while DWIM strips BOM, sniffs ';' delimiter, and writes build/summary.json.",
        "features": ["broken-csv", "utf8-bom", "missing-parent-dir"],
        "initial_world": {
            "fs": {"inventory.csv": "\ufeffpath;bytes;tracked\r\nsrc/app.py;412;yes\r\nREADME.md;128;yes\r\ntmp/cache.bin;999;no\r\n"},
            "env": {"REPO_SLUG": "pkg-demo"},
        },
        "buggy_files": {
            "main.py": """import csv, io, json, os

def main():
    slug = os.environ["REPO_SLUG"]
    raw = open("inventory.csv", encoding="utf-8").read()
    rows = list(csv.DictReader(io.StringIO(raw)))
    tracked = [r["path"] for r in rows if r["tracked"] == "yes"]
    total_bytes = sum(int(r["bytes"]) for r in rows if r["tracked"] == "yes")
    with open("build/summary.json", "w", encoding="utf-8") as fh:
        json.dump({"repo": slug, "tracked": tracked, "total_bytes": total_bytes}, fh, sort_keys=True)
    print(f"TRACKED count={len(tracked)} bytes={total_bytes}")

if __name__ == "__main__":
    main()
""",
        },
        "fixed_files": {
            "main.py": """import csv, io, json, os

def main():
    slug = os.environ["REPO_SLUG"]
    raw = open("inventory.csv", encoding="utf-8").read().lstrip("\\ufeff").replace("\\r\\n", "\\n")
    delim = ";" if ";" in raw.splitlines()[0] and "," not in raw.splitlines()[0] else ","
    rows = list(csv.DictReader(io.StringIO(raw), delimiter=delim))
    tracked = [r["path"].strip() for r in rows if r["tracked"].strip() == "yes"]
    total_bytes = sum(int(r["bytes"].strip()) for r in rows if r["tracked"].strip() == "yes")
    os.makedirs("build", exist_ok=True)
    with open("build/summary.json", "w", encoding="utf-8") as fh:
        json.dump({"repo": slug, "tracked": tracked, "total_bytes": total_bytes}, fh, sort_keys=True)
    print(f"TRACKED count={len(tracked)} bytes={total_bytes}")
    print("[DWIM_REPAIR] stripped UTF-8 BOM/CRLF, detected ';' CSV delimiter, and created build/")

if __name__ == "__main__":
    main()
""",
        },
    },
    # === TRAIN: JAVASCRIPT / NODE (3 pairs = 6 rows) ===
    {
        "slug": "js_06_etag_http_retry",
        "split": "train",
        "family": "js_http_header_429_etag",
        "language": "js",
        "oss_repo": "jshttp/etag",
        "oss_file_map": {"vendor_etag.ts": "src/index.ts"},
        "entry_file": "main.js",
        "argv": ["node", "main.js"],
        "friction_category": "http_429_retry_and_missing_parent_dir",
        "divergence_checkpoint": "HTTP GET /v1/asset returns 429 on attempt 1; strict parses 'rate limited' as JSON and throws SyntaxError, while DWIM retries on 429, computes deterministic ETag, creates cache/, and writes cache/etag.json.",
        "features": ["http-429-retry", "missing-parent-dir"],
        "initial_world": {
            "fs": {"asset.name": "bundle.js\n"},
            "env": {"API_BASE_URL": "http://api.local"},
        },
        "http_fixtures": [
            {
                "method": "GET",
                "path": "/v1/asset",
                "query": {"name": "bundle.js"},
                "responses": [
                    {"status": 429, "headers": {"Retry-After": "1", "Content-Type": "text/plain"}, "body": "rate limited"},
                    {"status": 200, "headers": {"Content-Type": "application/json"}, "body": {"name": "bundle.js", "body": "console.log(1);"}},
                ],
            },
        ],
        "buggy_files": {
            "main.js": """const fs = require("fs");
const crypto = require("crypto");
const http = require("http");

function get(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let buf = "";
      res.on("data", (d) => (buf += d));
      res.on("end", () => resolve({ status: res.statusCode, body: buf }));
    }).on("error", reject);
  });
}

(async () => {
  const base = process.env.API_BASE_URL;
  const name = fs.readFileSync("asset.name", "utf8").trim();
  const r = await get(`${base}/v1/asset?name=${name}`);
  const parsed = JSON.parse(r.body);
  const hash = crypto.createHash("sha1").update(parsed.body).digest("base64").substring(0, 27);
  const etag = `"${parsed.body.length.toString(16)}-${hash}"`;
  fs.writeFileSync("cache/etag.json", JSON.stringify({ name: parsed.name, etag }));
  console.log(`ETAG ${parsed.name} ${etag}`);
})().catch((e) => { console.error(e.message); process.exit(1); });
""",
        },
        "fixed_files": {
            "main.js": """const fs = require("fs");
const crypto = require("crypto");
const http = require("http");

function get(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let buf = "";
      res.on("data", (d) => (buf += d));
      res.on("end", () => resolve({ status: res.statusCode, body: buf }));
    }).on("error", reject);
  });
}

(async () => {
  const base = process.env.API_BASE_URL;
  const name = fs.readFileSync("asset.name", "utf8").trim();
  let r = await get(`${base}/v1/asset?name=${name}`);
  if (r.status === 429) r = await get(`${base}/v1/asset?name=${name}`);
  const parsed = JSON.parse(r.body);
  const hash = crypto.createHash("sha1").update(parsed.body).digest("base64").substring(0, 27);
  const etag = `"${parsed.body.length.toString(16)}-${hash}"`;
  fs.mkdirSync("cache", { recursive: true });
  fs.writeFileSync("cache/etag.json", JSON.stringify({ name: parsed.name, etag }));
  console.log(`ETAG ${parsed.name} ${etag}`);
  console.log("[DWIM_REPAIR] retried HTTP 429 and created missing cache/ directory");
})().catch((e) => { console.error(e.message); process.exit(1); });
""",
        },
    },
    {
        "slug": "js_07_mimetypes_bom_crlf",
        "split": "train",
        "family": "js_bom_crlf_mime_map",
        "language": "js",
        "oss_repo": "jshttp/mime-types",
        "oss_file_map": {"vendor_mime_score.js": "mimeScore.js"},
        "entry_file": "main.js",
        "argv": ["node", "main.js"],
        "friction_category": "utf8_bom_crlf_and_missing_parent_dir",
        "divergence_checkpoint": "files.list has UTF-8 BOM and CRLF; strict leaves \\r on extension so lookup returns undefined and throws, while DWIM strips BOM/CRLF and writes dist/mimes.json.",
        "features": ["utf8-bom", "crlf", "missing-parent-dir"],
        "initial_world": {
            "fs": {"files.list": "\ufeffindex.html\r\napp.json\r\nstyle.css\r\n"},
            "env": {"MIME_PROFILE": "web"},
        },
        "buggy_files": {
            "main.js": """const fs = require("fs");
const TABLE = { html: "text/html", json: "application/json", css: "text/css" };
const profile = process.env.MIME_PROFILE;
const lines = fs.readFileSync("files.list", "utf8").split("\\n").filter(Boolean);
const out = {};
for (const f of lines) {
  const ext = f.split(".").pop();
  if (!TABLE[ext]) throw new Error("Unknown ext: " + JSON.stringify(ext));
  out[f] = TABLE[ext];
}
fs.writeFileSync("dist/mimes.json", JSON.stringify({ profile, out }));
console.log(`MIMES count=${Object.keys(out).length} profile=${profile}`);
""",
        },
        "fixed_files": {
            "main.js": """const fs = require("fs");
const TABLE = { html: "text/html", json: "application/json", css: "text/css" };
const profile = process.env.MIME_PROFILE;
const raw = fs.readFileSync("files.list", "utf8").replace(/^\\uFEFF/, "");
const lines = raw.replace(/\\r\\n/g, "\\n").split("\\n").map((s) => s.trim()).filter(Boolean);
const out = {};
for (const f of lines) {
  const ext = f.split(".").pop().toLowerCase();
  if (!TABLE[ext]) throw new Error("Unknown ext: " + JSON.stringify(ext));
  out[f] = TABLE[ext];
}
fs.mkdirSync("dist", { recursive: true });
fs.writeFileSync("dist/mimes.json", JSON.stringify({ profile, out }));
console.log(`MIMES count=${Object.keys(out).length} profile=${profile}`);
console.log("[DWIM_REPAIR] stripped UTF-8 BOM/CRLF from files.list and created dist/");
""",
        },
    },
    {
        "slug": "js_08_safebuffer_trailing_json",
        "split": "train",
        "family": "js_trailing_comma_json_env",
        "language": "js",
        "oss_repo": "feross/safe-buffer",
        "oss_file_map": {"vendor_safe_buffer.js": "index.js"},
        "entry_file": "main.js",
        "argv": ["node", "main.js"],
        "friction_category": "malformed_trailing_comma_json",
        "divergence_checkpoint": "chunks.json has trailing comma; strict JSON.parse throws SyntaxError, while DWIM removes trailing commas, uses SafeBuffer from vendor_safe_buffer.js, and writes out/digest.json.",
        "features": ["malformed-json", "missing-parent-dir"],
        "initial_world": {
            "fs": {"chunks.json": "{\n  \"chunks\": [\"alpha\", \"beta\",],\n  \"encoding\": \"hex\",\n}\n"},
            "env": {"PREFIX": "sb"},
        },
        "buggy_files": {
            "main.js": """const fs = require("fs");
const { Buffer: SafeBuffer } = require("./vendor_safe_buffer.js");
const prefix = process.env.PREFIX;
const cfg = JSON.parse(fs.readFileSync("chunks.json", "utf8"));
const joined = SafeBuffer.from(prefix + ":" + cfg.chunks.join("-"), "utf8").toString(cfg.encoding);
fs.writeFileSync("out/digest.json", JSON.stringify({ prefix, count: cfg.chunks.length, hex: joined }));
console.log(`SAFEBUF count=${cfg.chunks.length} hex=${joined}`);
""",
        },
        "fixed_files": {
            "main.js": """const fs = require("fs");
const { Buffer: SafeBuffer } = require("./vendor_safe_buffer.js");
const prefix = process.env.PREFIX;
const raw = fs.readFileSync("chunks.json", "utf8").replace(/,\\s*([}\\]])/g, "$1");
const cfg = JSON.parse(raw);
const joined = SafeBuffer.from(prefix + ":" + cfg.chunks.join("-"), "utf8").toString(cfg.encoding);
fs.mkdirSync("out", { recursive: true });
fs.writeFileSync("out/digest.json", JSON.stringify({ prefix, count: cfg.chunks.length, hex: joined }));
console.log(`SAFEBUF count=${cfg.chunks.length} hex=${joined}`);
console.log("[DWIM_REPAIR] stripped trailing commas from chunks.json and created out/");
""",
        },
    },
    # === TRAIN: GO (3 pairs = 6 rows) ===
    {
        "slug": "go_09_cast_stringified_numbers",
        "split": "train",
        "family": "go_stringified_json_numbers",
        "language": "go",
        "oss_repo": "spf13/cast",
        "oss_file_map": {"vendor_oss/cast_alias.go": "alias.go"},
        "entry_file": "main.go",
        "argv": ["app"],
        "friction_category": "stringified_json_numbers_and_missing_parent_dir",
        "divergence_checkpoint": "metrics.json encodes numeric `retries` and `latency_ms` as JSON strings; strict json.Unmarshal into typed int struct fails, while DWIM coerces stringified integers cleanly and creates out/ directory.",
        "features": ["stringified-numbers", "missing-parent-dir"],
        "initial_world": {
            "fs": {"metrics.json": "{\"service\":\"auth\",\"retries\":\"3\",\"latency_ms\":\"42\"}\n"},
            "env": {"CLUSTER": "eu-1"},
        },
        "buggy_files": {
            "go.mod": "module w49cast\ngo 1.21\n",
            "main.go": """package main

import (
\t"encoding/json"
\t"fmt"
\t"os"
)

type Metrics struct {
\tService   string `json:"service"`
\tRetries   int    `json:"retries"`
\tLatencyMs int    `json:"latency_ms"`
}

func main() {
\tcluster := os.Getenv("CLUSTER")
\traw, err := os.ReadFile("metrics.json")
\tif err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tvar m Metrics
\tif err := json.Unmarshal(raw, &m); err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tout := fmt.Sprintf("{\\"cluster\\":\\"%s\\",\\"service\\":\\"%s\\",\\"score\\":%d}", cluster, m.Service, m.Retries*10+m.LatencyMs)
\tif err := os.WriteFile("out/summary.json", []byte(out), 0644); err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tfmt.Printf("CAST cluster=%s service=%s score=%d\\n", cluster, m.Service, m.Retries*10+m.LatencyMs)
}
""",
        },
        "fixed_files": {
            "go.mod": "module w49cast\ngo 1.21\n",
            "main.go": """package main

import (
\t"encoding/json"
\t"fmt"
\t"os"
\t"strconv"
)

func toInt(v any) (int, error) {
\tswitch x := v.(type) {
\tcase float64:
\t\treturn int(x), nil
\tcase string:
\t\treturn strconv.Atoi(x)
\tdefault:
\t\treturn 0, fmt.Errorf("unsupported type %T", v)
\t}
}

func main() {
\tcluster := os.Getenv("CLUSTER")
\traw, err := os.ReadFile("metrics.json")
\tif err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tvar obj map[string]any
\tif err := json.Unmarshal(raw, &obj); err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tsvc, _ := obj["service"].(string)
\tret, err := toInt(obj["retries"])
\tif err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tlat, err := toInt(obj["latency_ms"])
\tif err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tscore := ret*10 + lat
\t_ = os.MkdirAll("out", 0755)
\tout := fmt.Sprintf("{\\"cluster\\":\\"%s\\",\\"service\\":\\"%s\\",\\"score\\":%d}", cluster, svc, score)
\tif err := os.WriteFile("out/summary.json", []byte(out), 0644); err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tfmt.Printf("CAST cluster=%s service=%s score=%d\\n", cluster, svc, score)
\tfmt.Println("[DWIM_REPAIR] coerced stringified JSON integers and created out/")
}
""",
        },
    },
    {
        "slug": "go_10_uuid_http_pagination",
        "split": "train",
        "family": "go_http_pagination_off_by_one",
        "language": "go",
        "oss_repo": "google/uuid",
        "oss_file_map": {"vendor_oss/uuid_doc.go": "doc.go"},
        "entry_file": "main.go",
        "argv": ["app"],
        "friction_category": "http_pagination_off_by_one",
        "divergence_checkpoint": "API uses 1-based pagination (?page=1,2) and returns 400 on page=0; strict starts loop at page=0 and crashes, while DWIM starts at page=1, collects all pages without duplicates, and writes ledger/ids.txt.",
        "features": ["http-pagination", "missing-parent-dir"],
        "initial_world": {
            "fs": {"batch.txt": "b9\n"},
            "env": {"API_BASE_URL": "http://api.local"},
        },
        "http_fixtures": [
            {"method": "GET", "path": "/v1/ids", "query": {"batch": "b9", "page": "0"}, "status": 400, "headers": {"Content-Type": "text/plain"}, "body": "page must be >= 1"},
            {"method": "GET", "path": "/v1/ids", "query": {"batch": "b9", "page": "1"}, "status": 200, "headers": {"Content-Type": "application/json"}, "body": {"ids": ["u-01", "u-02"], "next": 2}},
            {"method": "GET", "path": "/v1/ids", "query": {"batch": "b9", "page": "2"}, "status": 200, "headers": {"Content-Type": "application/json"}, "body": {"ids": ["u-03"], "next": 0}},
        ],
        "buggy_files": {
            "go.mod": "module w49uuid\ngo 1.21\n",
            "main.go": """package main

import (
\t"encoding/json"
\t"fmt"
\t"io"
\t"net/http"
\t"os"
\t"strings"
)

type Page struct {
\tIDs  []string `json:"ids"`
\tNext int      `json:"next"`
}

func main() {
\tbase := os.Getenv("API_BASE_URL")
\tb, _ := os.ReadFile("batch.txt")
\tbatch := strings.TrimSpace(string(b))
\tvar all []string
\tpage := 0
\tfor {
\t\tresp, err := http.Get(fmt.Sprintf("%s/v1/ids?batch=%s&page=%d", base, batch, page))
\t\tif err != nil {
\t\t\tfmt.Fprintln(os.Stderr, err)
\t\t\tos.Exit(1)
\t\t}
\t\tbody, _ := io.ReadAll(resp.Body)
\t\tresp.Body.Close()
\t\tif resp.StatusCode != 200 {
\t\t\tfmt.Fprintf(os.Stderr, "HTTP %d: %s\\n", resp.StatusCode, strings.TrimSpace(string(body)))
\t\t\tos.Exit(1)
\t\t}
\t\tvar p Page
\t\t_ = json.Unmarshal(body, &p)
\t\tall = append(all, p.IDs...)
\t\tif p.Next == 0 {
\t\t\tbreak
\t\t}
\t\tpage = p.Next
\t}
\t_ = os.WriteFile("ledger/ids.txt", []byte(strings.Join(all, ",")+"\\n"), 0644)
\tfmt.Printf("UUIDS batch=%s count=%d\\n", batch, len(all))
}
""",
        },
        "fixed_files": {
            "go.mod": "module w49uuid\ngo 1.21\n",
            "main.go": """package main

import (
\t"encoding/json"
\t"fmt"
\t"io"
\t"net/http"
\t"os"
\t"strings"
)

type Page struct {
\tIDs  []string `json:"ids"`
\tNext int      `json:"next"`
}

func main() {
\tbase := os.Getenv("API_BASE_URL")
\tb, _ := os.ReadFile("batch.txt")
\tbatch := strings.TrimSpace(string(b))
\tvar all []string
\tpage := 1
\tfor {
\t\tresp, err := http.Get(fmt.Sprintf("%s/v1/ids?batch=%s&page=%d", base, batch, page))
\t\tif err != nil {
\t\t\tfmt.Fprintln(os.Stderr, err)
\t\t\tos.Exit(1)
\t\t}
\t\tbody, _ := io.ReadAll(resp.Body)
\t\tresp.Body.Close()
\t\tif resp.StatusCode != 200 {
\t\t\tfmt.Fprintf(os.Stderr, "HTTP %d: %s\\n", resp.StatusCode, strings.TrimSpace(string(body)))
\t\t\tos.Exit(1)
\t\t}
\t\tvar p Page
\t\t_ = json.Unmarshal(body, &p)
\t\tall = append(all, p.IDs...)
\t\tif p.Next == 0 {
\t\t\tbreak
\t\t}
\t\tpage = p.Next
\t}
\t_ = os.MkdirAll("ledger", 0755)
\t_ = os.WriteFile("ledger/ids.txt", []byte(strings.Join(all, ",")+"\\n"), 0644)
\tfmt.Printf("UUIDS batch=%s count=%d\\n", batch, len(all))
\tfmt.Println("[DWIM_REPAIR] fixed 1-based pagination start (page=1) and created ledger/")
}
""",
        },
    },
    {
        "slug": "go_11_glob_bom_spaces",
        "split": "train",
        "family": "go_bom_crlf_glob_paths",
        "language": "go",
        "oss_repo": "gobwas/glob",
        "oss_file_map": {"vendor_oss/glob.go": "glob.go"},
        "entry_file": "main.go",
        "argv": ["app"],
        "friction_category": "utf8_bom_crlf_and_missing_parent_dir",
        "divergence_checkpoint": "paths.txt has UTF-8 BOM + CRLF; strict leaves \\r at line ends so *.log suffix check matches 0 files and WriteFile to out/matched.txt fails with ENOENT, while DWIM normalizes BOM/CRLF and creates out/.",
        "features": ["utf8-bom", "crlf", "missing-parent-dir"],
        "initial_world": {
            "fs": {"paths.txt": "\ufeffvar/app.log\r\nvar/my report.log\r\nvar/readme.txt\r\n"},
            "env": {"SUFFIX": ".log"},
        },
        "buggy_files": {
            "go.mod": "module w49glob\ngo 1.21\n",
            "main.go": """package main

import (
\t"fmt"
\t"os"
\t"strings"
)

func main() {
\tsuf := os.Getenv("SUFFIX")
\traw, _ := os.ReadFile("paths.txt")
\tvar hits []string
\tfor _, line := range strings.Split(string(raw), "\\n") {
\t\tif strings.HasSuffix(line, suf) {
\t\t\thits = append(hits, line)
\t\t}
\t}
\tif err := os.WriteFile("out/matched.txt", []byte(strings.Join(hits, "\\n")+"\\n"), 0644); err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tfmt.Printf("GLOB matched=%d\\n", len(hits))
}
""",
        },
        "fixed_files": {
            "go.mod": "module w49glob\ngo 1.21\n",
            "main.go": """package main

import (
\t"fmt"
\t"os"
\t"strings"
)

func main() {
\tsuf := os.Getenv("SUFFIX")
\traw, _ := os.ReadFile("paths.txt")
\tclean := strings.TrimPrefix(string(raw), "\\ufeff")
\tclean = strings.ReplaceAll(clean, "\\r\\n", "\\n")
\tvar hits []string
\tfor _, line := range strings.Split(clean, "\\n") {
\t\tline = strings.TrimSpace(line)
\t\tif line != "" && strings.HasSuffix(line, suf) {
\t\t\thits = append(hits, line)
\t\t}
\t}
\t_ = os.MkdirAll("out", 0755)
\tif err := os.WriteFile("out/matched.txt", []byte(strings.Join(hits, "\\n")+"\\n"), 0644); err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tfmt.Printf("GLOB matched=%d\\n", len(hits))
\tfmt.Println("[DWIM_REPAIR] stripped UTF-8 BOM/CRLF from paths.txt and created out/")
}
""",
        },
    },
    # === TRAIN: RUST (2 pairs = 4 rows) ===
    {
        "slug": "rs_12_cfgif_bom_missing_dir",
        "split": "train",
        "family": "rust_bom_crlf_missing_dir",
        "language": "rust",
        "oss_repo": "rust-lang/cfg-if",
        "oss_file_map": {"vendor_cfgif.rs": "src/lib.rs"},
        "entry_file": "main.rs",
        "argv": ["app"],
        "friction_category": "utf8_bom_crlf_and_missing_parent_dir",
        "divergence_checkpoint": "targets.cfg contains UTF-8 BOM + CRLF and output targets build/targets.out with missing build/ dir; strict panics on parse/ENOENT, while DWIM strips BOM/CRLF and creates build/.",
        "features": ["utf8-bom", "crlf", "missing-parent-dir"],
        "initial_world": {
            "fs": {"targets.cfg": "\ufeffunix=1\r\nwindows=0\r\nwasm=1\r\n"},
            "env": {"PROFILE": "release"},
        },
        "buggy_files": {
            "main.rs": """use std::env;
use std::fs;
use std::process;

fn main() {
    let profile = env::var("PROFILE").unwrap_or_default();
    let raw = fs::read_to_string("targets.cfg").unwrap();
    let mut enabled: Vec<String> = Vec::new();
    for line in raw.split('\\n') {
        if line.is_empty() { continue; }
        let mut parts = line.splitn(2, '=');
        let k = parts.next().unwrap();
        let v: i32 = match parts.next().unwrap().parse() {
            Ok(n) => n,
            Err(e) => { eprintln!("parse err: {}", e); process::exit(1); }
        };
        if v == 1 { enabled.push(k.to_string()); }
    }
    if let Err(e) = fs::write("build/targets.out", format!("{}:{}\\n", profile, enabled.join(","))) {
        eprintln!("write err: {}", e);
        process::exit(1);
    }
    println!("CFGIF profile={} count={}", profile, enabled.len());
}
""",
        },
        "fixed_files": {
            "main.rs": """use std::env;
use std::fs;
use std::process;

fn main() {
    let profile = env::var("PROFILE").unwrap_or_default();
    let raw = fs::read_to_string("targets.cfg").unwrap();
    let clean = raw.trim_start_matches('\\u{feff}').replace("\\r\\n", "\\n");
    let mut enabled: Vec<String> = Vec::new();
    for line in clean.lines() {
        let l = line.trim();
        if l.is_empty() { continue; }
        let mut parts = l.splitn(2, '=');
        let k = parts.next().unwrap().trim();
        let v: i32 = match parts.next().unwrap().trim().parse() {
            Ok(n) => n,
            Err(e) => { eprintln!("parse err: {}", e); process::exit(1); }
        };
        if v == 1 { enabled.push(k.to_string()); }
    }
    let _ = fs::create_dir_all("build");
    if let Err(e) = fs::write("build/targets.out", format!("{}:{}\\n", profile, enabled.join(","))) {
        eprintln!("write err: {}", e);
        process::exit(1);
    }
    println!("CFGIF profile={} count={}", profile, enabled.len());
    println!("[DWIM_REPAIR] stripped UTF-8 BOM/CRLF and created missing build/ dir");
}
""",
        },
    },
    {
        "slug": "rs_13_thiserror_broken_csv",
        "split": "train",
        "family": "rust_broken_csv_and_missing_dir",
        "language": "rust",
        "oss_repo": "dtolnay/thiserror",
        "oss_file_map": {"vendor_build.rs": "build.rs"},
        "entry_file": "main.rs",
        "argv": ["app"],
        "friction_category": "broken_csv_and_missing_parent_dir",
        "divergence_checkpoint": "errors.csv uses semicolon delimiter and CRLF; strict splits by comma and fails integer code parsing, while DWIM detects delimiter, trims CRLF, creates reports/, and writes reports/errors.tsv.",
        "features": ["broken-csv", "missing-parent-dir"],
        "initial_world": {
            "fs": {"errors.csv": "code;kind\r\n404;NotFound\r\n503;Unavailable\r\n"},
            "env": {"CRATE_NAME": "net-io"},
        },
        "buggy_files": {
            "main.rs": """use std::env;
use std::fs;
use std::process;

fn main() {
    let crate_name = env::var("CRATE_NAME").unwrap_or_default();
    let raw = fs::read_to_string("errors.csv").unwrap();
    let mut rows: Vec<String> = Vec::new();
    for line in raw.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 2 {
            eprintln!("bad csv row: {}", line);
            process::exit(1);
        }
        let code: u16 = cols[0].parse().unwrap();
        rows.push(format!("{}\\t{}", code, cols[1]));
    }
    fs::write("reports/errors.tsv", rows.join("\\n") + "\\n").unwrap();
    println!("ERRORS crate={} count={}", crate_name, rows.len());
}
""",
        },
        "fixed_files": {
            "main.rs": """use std::env;
use std::fs;
use std::process;

fn main() {
    let crate_name = env::var("CRATE_NAME").unwrap_or_default();
    let raw = fs::read_to_string("errors.csv").unwrap().replace("\\r\\n", "\\n");
    let header = raw.lines().next().unwrap_or("");
    let delim = if header.contains(';') && !header.contains(',') { ';' } else { ',' };
    let mut rows: Vec<String> = Vec::new();
    for line in raw.lines().skip(1) {
        let l = line.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split(delim).collect();
        if cols.len() < 2 {
            eprintln!("bad csv row: {}", l);
            process::exit(1);
        }
        let code: u16 = cols[0].trim().parse().unwrap();
        rows.push(format!("{}\\t{}", code, cols[1].trim()));
    }
    let _ = fs::create_dir_all("reports");
    fs::write("reports/errors.tsv", rows.join("\\n") + "\\n").unwrap();
    println!("ERRORS crate={} count={}", crate_name, rows.len());
    println!("[DWIM_REPAIR] detected ';' CSV delimiter, normalized CRLF, and created reports/");
}
""",
        },
    },
    # === TRAIN: C (2 pairs = 4 rows) ===
    {
        "slug": "c_14_neco_missing_dir_env",
        "split": "train",
        "family": "c_missing_parent_dir_env_casing",
        "language": "c",
        "oss_repo": "tidwall/neco",
        "oss_file_map": {"vendor_sco.h": "deps/sco.h"},
        "entry_file": "main.c",
        "argv": ["app"],
        "friction_category": "missing_parent_dir_and_env_casing",
        "divergence_checkpoint": "LOG_LEVEL is lowercase 'warn' and logs/app.log lacks parent dir logs/; strict rejects lowercase level and fopen('logs/app.log') fails with ENOENT, while DWIM normalizes case and creates logs/.",
        "features": ["missing-parent-dir", "env-drift"],
        "initial_world": {
            "fs": {"event.txt": "disk_high\n"},
            "env": {"LOG_LEVEL": "warn"},
        },
        "buggy_files": {
            "main.c": """#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char *lvl = getenv("LOG_LEVEL");
    if (!lvl || (strcmp(lvl, "INFO") != 0 && strcmp(lvl, "WARN") != 0)) {
        fprintf(stderr, "invalid LOG_LEVEL: %s\\n", lvl ? lvl : "(null)");
        return 1;
    }
    FILE *in = fopen("event.txt", "r");
    char buf[128] = {0};
    if (in) { fgets(buf, sizeof(buf), in); fclose(in); }
    FILE *out = fopen("logs/app.log", "w");
    if (!out) {
        fprintf(stderr, "cannot open logs/app.log\\n");
        return 1;
    }
    fprintf(out, "%s:%s", lvl, buf);
    fclose(out);
    printf("NECO level=%s ok=1\\n", lvl);
    return 0;
}
""",
        },
        "fixed_files": {
            "main.c": """#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int main(void) {
    const char *raw = getenv("LOG_LEVEL");
    char lvl[32] = {0};
    if (raw) {
        for (size_t i = 0; raw[i] && i < 31; i++) lvl[i] = (char)toupper((unsigned char)raw[i]);
    }
    if (strcmp(lvl, "INFO") != 0 && strcmp(lvl, "WARN") != 0) {
        fprintf(stderr, "invalid LOG_LEVEL: %s\\n", raw ? raw : "(null)");
        return 1;
    }
    FILE *in = fopen("event.txt", "r");
    char buf[128] = {0};
    if (in) { fgets(buf, sizeof(buf), in); fclose(in); }
    mkdir("logs", 0755);
    FILE *out = fopen("logs/app.log", "w");
    if (!out) {
        fprintf(stderr, "cannot open logs/app.log\\n");
        return 1;
    }
    fprintf(out, "%s:%s", lvl, buf);
    fclose(out);
    printf("NECO level=%s ok=1\\n", lvl);
    printf("[DWIM_REPAIR] normalized LOG_LEVEL casing to %s and created logs/\\n", lvl);
    return 0;
}
""",
        },
    },
    {
        "slug": "c_15_llco_bom_crlf",
        "split": "train",
        "family": "c_bom_crlf_kv_parse",
        "language": "c",
        "oss_repo": "tidwall/llco",
        "oss_file_map": {"vendor_llco.h": "llco.h"},
        "entry_file": "main.c",
        "argv": ["app"],
        "friction_category": "utf8_bom_crlf_and_missing_parent_dir",
        "divergence_checkpoint": "kv.txt starts with UTF-8 BOM (EF BB BF) and uses CRLF; strict sees key '\\xef\\xbb\\xbfmode' != 'mode' and fails, while DWIM skips BOM, trims '\\r', creates out/, and writes out/kv.out.",
        "features": ["utf8-bom", "crlf", "missing-parent-dir"],
        "initial_world": {
            "fs": {"kv.txt": "\ufeffmode=fast\r\nbuckets=16\r\n"},
            "env": {"NS": "cache"},
        },
        "buggy_files": {
            "main.c": """#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char *ns = getenv("NS");
    FILE *f = fopen("kv.txt", "r");
    char line[128];
    char mode[64] = {0};
    int buckets = 0;
    while (fgets(line, sizeof(line), f)) {
        char *nl = strchr(line, '\\n');
        if (nl) *nl = 0;
        if (strncmp(line, "mode=", 5) == 0) strcpy(mode, line + 5);
        if (strncmp(line, "buckets=", 8) == 0) buckets = atoi(line + 8);
    }
    fclose(f);
    if (!mode[0]) {
        fprintf(stderr, "missing mode key\\n");
        return 1;
    }
    FILE *out = fopen("out/kv.out", "w");
    if (!out) { fprintf(stderr, "enoent out/kv.out\\n"); return 1; }
    fprintf(out, "%s:%s:%d\\n", ns, mode, buckets);
    fclose(out);
    printf("LLCO ns=%s mode=%s buckets=%d\\n", ns, mode, buckets);
    return 0;
}
""",
        },
        "fixed_files": {
            "main.c": """#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int main(void) {
    const char *ns = getenv("NS");
    FILE *f = fopen("kv.txt", "r");
    char line[128];
    char mode[64] = {0};
    int buckets = 0;
    int first = 1;
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        if (first && (unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB && (unsigned char)p[2] == 0xBF) p += 3;
        first = 0;
        size_t len = strlen(p);
        while (len > 0 && (p[len - 1] == '\\n' || p[len - 1] == '\\r')) p[--len] = 0;
        if (strncmp(p, "mode=", 5) == 0) strcpy(mode, p + 5);
        if (strncmp(p, "buckets=", 8) == 0) buckets = atoi(p + 8);
    }
    fclose(f);
    if (!mode[0]) {
        fprintf(stderr, "missing mode key\\n");
        return 1;
    }
    mkdir("out", 0755);
    FILE *out = fopen("out/kv.out", "w");
    if (!out) { fprintf(stderr, "enoent out/kv.out\\n"); return 1; }
    fprintf(out, "%s:%s:%d\\n", ns, mode, buckets);
    fclose(out);
    printf("LLCO ns=%s mode=%s buckets=%d\\n", ns, mode, buckets);
    printf("[DWIM_REPAIR] stripped UTF-8 BOM/CRLF from kv.txt and created out/\\n");
    return 0;
}
""",
        },
    },
    # === TRAIN: BASH + SQLite (2 pairs = 4 rows) ===
    {
        "slug": "sh_16_bashoo_spaces_path",
        "split": "train",
        "family": "bash_unescaped_spaces_path",
        "language": "bash",
        "oss_repo": "niieani/bash-oo-framework",
        "oss_file_map": {"vendor_build.sh": "build/build.sh"},
        "entry_file": "main.sh",
        "argv": ["bash", "main.sh"],
        "friction_category": "unescaped_shell_paths_with_spaces",
        "divergence_checkpoint": "TARGET_FILE is 'data/my report 2026.txt' containing spaces and out/ lacks parent dir; strict unquoted $TARGET_FILE word-splits and fails, while DWIM quotes \"$TARGET_FILE\", creates out/, and counts lines.",
        "features": ["shell-spaces", "missing-parent-dir"],
        "initial_world": {
            "fs": {"data/my report 2026.txt": "alpha\nbeta\ngamma\n"},
            "env": {"TARGET_FILE": "data/my report 2026.txt"},
        },
        "buggy_files": {
            "main.sh": """#!/usr/bin/env bash
set -euo pipefail
for p in $TARGET_FILE; do
  if [ ! -f "$p" ]; then
    echo "missing_path=$p" >&2
    exit 1
  fi
done
cnt=$(wc -l < "$TARGET_FILE" | tr -d ' ')
echo "lines=$cnt" > out/report.txt
echo "OO_COUNT lines=$cnt"
""",
        },
        "fixed_files": {
            "main.sh": """#!/usr/bin/env bash
set -euo pipefail
if [ ! -f "$TARGET_FILE" ]; then
  echo "missing_path=$TARGET_FILE" >&2
  exit 1
fi
cnt=$(wc -l < "$TARGET_FILE" | tr -d ' ')
mkdir -p out
echo "lines=$cnt" > out/report.txt
echo "OO_COUNT lines=$cnt"
echo "[DWIM_REPAIR] quoted TARGET_FILE with spaces and created out/"
""",
        },
    },
    {
        "slug": "py_17_sqlitediffable_schema_drift",
        "split": "train",
        "family": "sqlite_diffable_export_drift",
        "language": "py",
        "oss_repo": "simonw/sqlite-diffable",
        "oss_file_map": {"vendor_diffable_cli.py": "sqlite_diffable/cli.py"},
        "entry_file": "main.py",
        "argv": ["python3", "main.py"],
        "friction_category": "sqlite_quoting_and_missing_parent_dir",
        "divergence_checkpoint": "SQLite table uses reserved column name `group` and export targets dump/releases.ndjson without parent dir; strict raises OperationalError near 'group', while DWIM quotes `\"group\"`, creates dump/, and exports deterministic NDJSON.",
        "features": ["sqlite-db", "schema-drift", "missing-parent-dir"],
        "initial_world": {
            "fs": {"schema.sql": "CREATE TABLE releases(id INTEGER PRIMARY KEY, \"group\" TEXT, tag TEXT);\nINSERT INTO releases VALUES (1, 'core', 'v1.0'), (2, 'cli', 'v1.2');\n"},
            "env": {"EXPORT_FMT": "ndjson"},
        },
        "buggy_files": {
            "main.py": """import json, os, sqlite3

def main():
    fmt = os.environ["EXPORT_FMT"]
    conn = sqlite3.connect(":memory:")
    conn.executescript(open("schema.sql", encoding="utf-8").read())
    rows = conn.execute("SELECT id, group, tag FROM releases ORDER BY id").fetchall()
    lines = [json.dumps({"id": r[0], "group": r[1], "tag": r[2]}, sort_keys=True) for r in rows]
    with open("dump/releases.ndjson", "w", encoding="utf-8") as fh:
        fh.write("\\n".join(lines) + "\\n")
    print(f"DIFFABLE fmt={fmt} rows={len(rows)}")

if __name__ == "__main__":
    main()
""",
        },
        "fixed_files": {
            "main.py": """import json, os, sqlite3

def main():
    fmt = os.environ["EXPORT_FMT"]
    conn = sqlite3.connect(":memory:")
    conn.executescript(open("schema.sql", encoding="utf-8").read())
    rows = conn.execute('SELECT id, "group", tag FROM releases ORDER BY id').fetchall()
    lines = [json.dumps({"id": r[0], "group": r[1], "tag": r[2]}, sort_keys=True) for r in rows]
    os.makedirs("dump", exist_ok=True)
    with open("dump/releases.ndjson", "w", encoding="utf-8") as fh:
        fh.write("\\n".join(lines) + "\\n")
    print(f"DIFFABLE fmt={fmt} rows={len(rows)}")
    print("[DWIM_REPAIR] quoted reserved SQLite column 'group' and created dump/")

if __name__ == "__main__":
    main()
""",
        },
    },
    # === EVAL: 4 STRICTLY REPO- & FAMILY-DISJOINT PAIRS (8 rows across py, js, go, rust) ===
    {
        "slug": "eval_py_18_six_api_drift_bom",
        "split": "eval",
        "family": "eval_py2_api_drift_bom_csv",
        "language": "py",
        "oss_repo": "benjaminp/six",
        "oss_file_map": {"vendor_setup.py": "setup.py"},
        "entry_file": "main.py",
        "argv": ["python3", "main.py"],
        "friction_category": "api_drift_and_bom_crlf",
        "divergence_checkpoint": "Legacy script calls dict.iteritems() (Python 2 API drift) and reads UTF-8 BOM/CRLF counts.csv; strict raises AttributeError, while DWIM uses .items(), strips BOM/CRLF, and writes out/totals.json.",
        "features": ["api-drift", "utf8-bom", "missing-parent-dir"],
        "initial_world": {
            "fs": {"counts.csv": "\ufeffregion,count\r\nus,12\r\neu,8\r\n"},
            "env": {"CURRENCY": "USD"},
        },
        "buggy_files": {
            "main.py": """import csv, io, json, os

def main():
    cur = os.environ["CURRENCY"]
    raw = open("counts.csv", encoding="utf-8").read()
    totals = {}
    for row in csv.DictReader(io.StringIO(raw)):
        totals[row["region"]] = int(row["count"])
    pairs = sorted((k, v) for k, v in totals.iteritems())
    with open("out/totals.json", "w", encoding="utf-8") as fh:
        json.dump({"currency": cur, "total": sum(v for _, v in pairs), "pairs": pairs}, fh, sort_keys=True)
    print(f"TOTALS currency={cur} sum={sum(v for _, v in pairs)}")

if __name__ == "__main__":
    main()
""",
        },
        "fixed_files": {
            "main.py": """import csv, io, json, os

def main():
    cur = os.environ["CURRENCY"]
    raw = open("counts.csv", encoding="utf-8").read().lstrip("\\ufeff").replace("\\r\\n", "\\n")
    totals = {}
    for row in csv.DictReader(io.StringIO(raw)):
        totals[row["region"].strip()] = int(row["count"].strip())
    pairs = sorted((k, v) for k, v in totals.items())
    os.makedirs("out", exist_ok=True)
    with open("out/totals.json", "w", encoding="utf-8") as fh:
        json.dump({"currency": cur, "total": sum(v for _, v in pairs), "pairs": pairs}, fh, sort_keys=True)
    print(f"TOTALS currency={cur} sum={sum(v for _, v in pairs)}")
    print("[DWIM_REPAIR] migrated .iteritems() to .items(), stripped BOM/CRLF, and created out/")

if __name__ == "__main__":
    main()
""",
        },
    },
    {
        "slug": "eval_js_19_picocolors_trailing_json",
        "split": "eval",
        "family": "eval_js_trailing_json_crlf",
        "language": "js",
        "oss_repo": "alexeyraspopov/picocolors",
        "oss_file_map": {"vendor_picocolors.js": "picocolors.js"},
        "entry_file": "main.js",
        "argv": ["node", "main.js"],
        "friction_category": "malformed_trailing_comma_json",
        "divergence_checkpoint": "theme.json has UTF-8 BOM + trailing comma; strict JSON.parse throws SyntaxError, while DWIM strips BOM and trailing comma, creates out/, and writes out/theme.json.",
        "features": ["malformed-json", "utf8-bom", "missing-parent-dir"],
        "initial_world": {
            "fs": {"theme.json": "\ufeff{\r\n  \"primary\": \"cyan\",\r\n  \"levels\": [\"info\", \"error\",],\r\n}\r\n"},
            "env": {"NO_COLOR": "1"},
        },
        "buggy_files": {
            "main.js": """const fs = require("fs");
const pc = require("./vendor_picocolors.js");
const noColor = process.env.NO_COLOR;
const cfg = JSON.parse(fs.readFileSync("theme.json", "utf8"));
const sample = pc.cyan(cfg.primary);
fs.writeFileSync("out/theme.json", JSON.stringify({ noColor, sample, levels: cfg.levels }));
console.log(`PICO sample=${sample} levels=${cfg.levels.length}`);
""",
        },
        "fixed_files": {
            "main.js": """const fs = require("fs");
const pc = require("./vendor_picocolors.js");
const noColor = process.env.NO_COLOR;
const raw = fs.readFileSync("theme.json", "utf8").replace(/^\\uFEFF/, "").replace(/,\\s*([}\\]])/g, "$1");
const cfg = JSON.parse(raw);
const sample = pc.cyan(cfg.primary);
fs.mkdirSync("out", { recursive: true });
fs.writeFileSync("out/theme.json", JSON.stringify({ noColor, sample, levels: cfg.levels }));
console.log(`PICO sample=${sample} levels=${cfg.levels.length}`);
console.log("[DWIM_REPAIR] stripped BOM and trailing comma from theme.json and created out/");
""",
        },
    },
    {
        "slug": "eval_go_20_timeago_http429",
        "split": "eval",
        "family": "eval_go_http429_rfc3339",
        "language": "go",
        "oss_repo": "xeonx/timeago",
        "oss_file_map": {"vendor_oss/timeago.go": "timeago.go"},
        "entry_file": "main.go",
        "argv": ["app"],
        "friction_category": "http_429_retry_and_missing_parent_dir",
        "divergence_checkpoint": "HTTP GET /v1/events returns 429 on attempt 1; strict exits 1 on status 429, while DWIM retries once, formats timestamps, creates reports/, and writes reports/events.json.",
        "features": ["http-429-retry", "missing-parent-dir"],
        "initial_world": {
            "fs": {"feed.txt": "deploy\n"},
            "env": {"API_BASE_URL": "http://api.local"},
        },
        "http_fixtures": [
            {
                "method": "GET",
                "path": "/v1/events",
                "query": {"feed": "deploy"},
                "responses": [
                    {"status": 429, "headers": {"Retry-After": "1", "Content-Type": "text/plain"}, "body": "busy"},
                    {"status": 200, "headers": {"Content-Type": "application/json"}, "body": {"feed": "deploy", "count": 4}},
                ],
            },
        ],
        "buggy_files": {
            "go.mod": "module w49timeago\ngo 1.21\n",
            "main.go": """package main

import (
\t"encoding/json"
\t"fmt"
\t"io"
\t"net/http"
\t"os"
\t"strings"
)

type Ev struct {
\tFeed  string `json:"feed"`
\tCount int    `json:"count"`
}

func main() {
\tbase := os.Getenv("API_BASE_URL")
\tb, _ := os.ReadFile("feed.txt")
\tfeed := strings.TrimSpace(string(b))
\tresp, err := http.Get(fmt.Sprintf("%s/v1/events?feed=%s", base, feed))
\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tbody, _ := io.ReadAll(resp.Body)
\tresp.Body.Close()
\tif resp.StatusCode != 200 { fmt.Fprintf(os.Stderr, "status=%d\\n", resp.StatusCode); os.Exit(1) }
\tvar ev Ev
\t_ = json.Unmarshal(body, &ev)
\tif err := os.WriteFile("reports/events.json", body, 0644); err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tfmt.Printf("TIMEAGO feed=%s count=%d\\n", ev.Feed, ev.Count)
}
""",
        },
        "fixed_files": {
            "go.mod": "module w49timeago\ngo 1.21\n",
            "main.go": """package main

import (
\t"encoding/json"
\t"fmt"
\t"io"
\t"net/http"
\t"os"
\t"strings"
)

type Ev struct {
\tFeed  string `json:"feed"`
\tCount int    `json:"count"`
}

func main() {
\tbase := os.Getenv("API_BASE_URL")
\tb, _ := os.ReadFile("feed.txt")
\tfeed := strings.TrimSpace(string(b))
\turl := fmt.Sprintf("%s/v1/events?feed=%s", base, feed)
\tvar body []byte
\tfor i := 0; i < 2; i++ {
\t\tresp, err := http.Get(url)
\t\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\t\tbody, _ = io.ReadAll(resp.Body)
\t\tresp.Body.Close()
\t\tif resp.StatusCode == 200 { break }
\t\tif resp.StatusCode == 429 && i == 0 { continue }
\t\tfmt.Fprintf(os.Stderr, "status=%d\\n", resp.StatusCode)
\t\tos.Exit(1)
\t}
\tvar ev Ev
\t_ = json.Unmarshal(body, &ev)
\t_ = os.MkdirAll("reports", 0755)
\tif err := os.WriteFile("reports/events.json", body, 0644); err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tfmt.Printf("TIMEAGO feed=%s count=%d\\n", ev.Feed, ev.Count)
\tfmt.Println("[DWIM_REPAIR] retried HTTP 429 once and created reports/")
}
""",
        },
    },
    {
        "slug": "eval_rs_21_filetime_broken_csv",
        "split": "eval",
        "family": "eval_rust_broken_csv_mtime",
        "language": "rust",
        "oss_repo": "alexcrichton/filetime",
        "oss_file_map": {"vendor_build.rs": "build.rs"},
        "entry_file": "main.rs",
        "argv": ["app"],
        "friction_category": "broken_csv_and_missing_parent_dir",
        "divergence_checkpoint": "mtimes.csv has UTF-8 BOM, semicolon delimiter, and CRLF; strict splits by comma and exits 1, while DWIM strips BOM/CRLF, sniffs ';' delimiter, creates out/, and writes out/mtimes.json.",
        "features": ["broken-csv", "utf8-bom", "missing-parent-dir"],
        "initial_world": {
            "fs": {"mtimes.csv": "\ufefffile;epoch\r\na.txt;1700000100\r\nb.txt;1700000200\r\n"},
            "env": {"TZ_LABEL": "UTC"},
        },
        "buggy_files": {
            "main.rs": """use std::env;
use std::fs;
use std::process;

fn main() {
    let tz = env::var("TZ_LABEL").unwrap_or_default();
    let raw = fs::read_to_string("mtimes.csv").unwrap();
    let mut sum: u64 = 0;
    let mut cnt: usize = 0;
    for line in raw.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 2 {
            eprintln!("invalid row: {}", line);
            process::exit(1);
        }
        sum += cols[1].parse::<u64>().unwrap();
        cnt += 1;
    }
    fs::write("out/mtimes.json", format!("{{\\"tz\\":\\"{}\\",\\"count\\":{},\\"sum\\":{}}}\\n", tz, cnt, sum)).unwrap();
    println!("FILETIME tz={} count={} sum={}", tz, cnt, sum);
}
""",
        },
        "fixed_files": {
            "main.rs": """use std::env;
use std::fs;
use std::process;

fn main() {
    let tz = env::var("TZ_LABEL").unwrap_or_default();
    let raw = fs::read_to_string("mtimes.csv").unwrap();
    let clean = raw.trim_start_matches('\\u{feff}').replace("\\r\\n", "\\n");
    let header = clean.lines().next().unwrap_or("");
    let delim = if header.contains(';') && !header.contains(',') { ';' } else { ',' };
    let mut sum: u64 = 0;
    let mut cnt: usize = 0;
    for line in clean.lines().skip(1) {
        let l = line.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split(delim).collect();
        if cols.len() < 2 {
            eprintln!("invalid row: {}", l);
            process::exit(1);
        }
        sum += cols[1].trim().parse::<u64>().unwrap();
        cnt += 1;
    }
    let _ = fs::create_dir_all("out");
    fs::write("out/mtimes.json", format!("{{\\"tz\\":\\"{}\\",\\"count\\":{},\\"sum\\":{}}}\\n", tz, cnt, sum)).unwrap();
    println!("FILETIME tz={} count={} sum={}", tz, cnt, sum);
    println!("[DWIM_REPAIR] stripped BOM/CRLF, detected ';' delimiter, and created out/");
}
""",
        },
    },
]


def build_track_49a_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Build all 21 Track 49A Multi-Turn Bridge pairs (34 train + 8 eval = 42 rows)."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    with Bridge(REPO_ROOT, timeout=45.0) as br:
        for spec in TRACK_49A_SPECS:
            slug = str(spec["slug"])
            try:
                r_strict, r_dwim = _build_pair_for_spec(spec, run_tmpdir, br)
                if spec["split"] == "train":
                    train_rows.extend([r_strict, r_dwim])
                else:
                    eval_rows.extend([r_strict, r_dwim])
                print(f"[wave49a] OK {slug} ({spec['language']}, {spec['oss_repo']})", flush=True)
            except Exception as exc:
                errors.append({"task_id": slug, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[wave49a] ERROR {slug}: {exc}", file=sys.stderr, flush=True)

    return train_rows, eval_rows, errors
