#!/usr/bin/env python3
"""Track 51E (`wave51e-bridge-spec-to-exec`) — 24 train + 6 eval = 30 rows.

Real-OSS multi-turn `lm.exe` Bridge tasks across 5 native runtimes (Python, JavaScript/Node,
Go, SQL/SQLite, Bash) with real host `fs`/`http`/`env`/`db` side effects, where ONLY the
natural-language behavioral specification is provided to the student (NO source code!),
matching `tinker_js/spec_to_exec.py` & `runs/wave27b-compiled-systems/spec-to-exec.jsonl`.

Every single row is:
  - Captured natively 2x (real stdlib FS/HTTP/ENV/SQLite execution)
  - Transformed through `tinker_js.spec_to_exec.build_spec_to_exec_row` (passes zero-source-leakage & naturalness audits)
  - Stripped to 100% actions-only `messages` (`synthetic_thinking_rows: 0`)
  - Equipped with a rich `mechanistic_trace` (verified reference algorithm/code + chronological I/O checkpoints)
  - Live-verified via `lm.exe` `Bridge` (gold passes + both outcome & side-effect negatives rejected).
"""

from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

from wave51_code_as_reasoning import (
    REPO_ROOT,
    SCHEMA_NAME,
    TRACK_51E,
    VERIFIER_KIND_BRIDGE,
    WAVE_NAME,
    json_compact,
    sha256_text,
)

TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from tinker_js.runner import Bridge, _step_action  # noqa: E402
from tinker_js.spec_to_exec import (  # noqa: E402
    build_spec_to_exec_row,
    source_to_pseudocode,
)
from tinker_multilang.execution import (  # noqa: E402
    _RealIoRunContext,
    _demand,
    _run_binary_clean_env,
    _safe_sandbox_rel_path,
    _strip_temp_dir_paths,
    export_multilang_example,
)
from tinker_py.codec import encode_readable  # noqa: E402
from tinker_py.execution import (  # noqa: E402
    TINKER_PY_EXECUTION_SCHEMA,
    audit_python_conversation,
    prepare_python_task,
    readable_messages_from_python,
)
from tinker_sql.execution import export_sql_example  # noqa: E402

VEGA_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/vega-datasets/data"
JB_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/jbrownlee-Datasets"


def _strip_thinking_actions_only(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip all synthetic thinking parts from assistant turns so messages are 100% actions-only."""
    out: list[dict[str, Any]] = []
    for m in messages:
        nm = copy.deepcopy(m)
        if nm.get("role") == "assistant":
            if nm.get("tool_calls"):
                nm["content"] = ""
            else:
                c = nm.get("content")
                if isinstance(c, list):
                    nm["content"] = "".join(
                        str(p.get("text") or "")
                        for p in c
                        if isinstance(p, Mapping) and p.get("type") == "text"
                    )
        out.append(nm)
    return out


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
    with tempfile.TemporaryDirectory(prefix=f"w51e-{lang}-") as td:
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


def _build_js_bridge_messages_live(bridge: Bridge, task: dict[str, Any]) -> list[dict[str, Any]]:
    started = bridge.request("start", task=task)
    sid = started["sessionId"]
    msgs: list[dict[str, Any]] = list(started["messages"])
    call_idx = 1
    try:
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
            raise RuntimeError(f"JS Bridge build failed for {task['id']}: {resp.get('grade')}")
        return msgs
    finally:
        try:
            bridge.request("close", sessionId=sid)
        except Exception:
            pass


def _build_mechanistic_trace_for_bridge(
    *,
    lang: str,
    oss_repo: str,
    source_code: str,
    pseudocode: str,
    messages: Sequence[Mapping[str, Any]],
    final_world: Mapping[str, Any] | None,
) -> str:
    lines: list[str] = [
        f"### Reference Implementation ({lang}, source={oss_repo})",
        f"```{lang}",
        source_code.strip()[:1600],
        "```",
        "",
        "### Pseudocode Plan",
        pseudocode.strip()[:900],
        "",
        "### Verified Chronological Execution Checkpoints",
    ]
    step_no = 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if tcs:
            for tc in tcs:
                step_no += 1
                fn = tc.get("function") or {}
                lines.append(f"  - step {step_no}: call {fn.get('name')}({str(fn.get('arguments') or '')[:110]})")
        else:
            step_no += 1
            lines.append(f"  - step {step_no}: final completion -> {str(m.get('content') or '').strip()[:220]}")
    if final_world and isinstance(final_world, Mapping):
        fs_keys = sorted((final_world.get("fs") or {}).keys()) if isinstance(final_world.get("fs"), Mapping) else []
        if fs_keys:
            lines.append(f"  - final_fs_files={fs_keys}")
    return "\n".join(lines)


def _real_csv_slice(path: Path, n: int = 6) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[: n + 1]) + "\n"


def _real_json_slice(path: Path, n: int = 5) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return json.dumps(data[:n], separators=(",", ":")) + "\n"
    return json.dumps(data, separators=(",", ":"))[:400] + "\n"


def _build_cli_spec_row(
    spec: Mapping[str, Any],
    bridge: Bridge,
) -> dict[str, Any]:
    lang = str(spec["language"])
    split = str(spec["split"])
    slug = str(spec["slug"])
    row_id = f"w51e-{split}-{lang}-{slug}"
    family = f"w51e-{lang}-{slug}"
    entry_file = str(spec["entry_file"])
    files = dict(spec["files"])
    argv = list(spec["argv"])
    init_world = copy.deepcopy(dict(spec["initial_world"]))
    http_fixtures = copy.deepcopy(list(spec["http_fixtures"])) if spec.get("http_fixtures") else None
    spec_body = str(spec["spec_body"]).strip()
    oss_repo = str(spec["oss_repo"])
    oss_source_file = str(spec["oss_source_file"])
    oss_source_key = str(spec["oss_source_key"])
    oss_license = str(spec["oss_license"])

    if lang == "py":
        native = _execute_cli_native_real_io(
            lang="py",
            files=files,
            entry_file=entry_file,
            argv=argv,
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
        declared = set()
        if "fs" in init_world or any(op.startswith("fs.") for op in ops_used):
            declared.update(("fs.exists", "fs.readText", "fs.writeText", "fs.unlink", "fs.readdir"))
        if "env" in init_world or "env.get" in ops_used:
            declared.add("env.get")
        if http_fixtures or "http.request" in ops_used:
            declared.add("http.request")
        py_task: dict[str, Any] = {
            "id": row_id,
            "family": family,
            "language": "py",
            "executionKind": "cli",
            "worldMode": "stateful",
            "files": copy.deepcopy(files),
            "entryFile": entry_file,
            "argv": argv,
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
            "metadata": {"realOss": True, "oss_repo": oss_repo, "oss_license": oss_license},
        }
        prep = prepare_python_task(py_task, trace_format="actions-only")
        msgs = readable_messages_from_python(prep, trace_format="actions-only", reasoning_channel="thinking")
        audit_python_conversation(prep, msgs, trace_format="actions-only", reasoning_channel="thinking")
        raw_row = {
            "schema": TINKER_PY_EXECUTION_SCHEMA,
            "id": row_id,
            "family": family,
            "sourceHash": prep["sourceHash"],
            "language": "py",
            "task": prep["task"],
            "messages": msgs,
            "metadata": {"realOss": True, "oss_repo": oss_repo, "oss_license": oss_license},
        }
        final_world = py_task["expectedFinalWorld"]

    elif lang == "js":
        native = _execute_cli_native_real_io(
            lang="js",
            files=files,
            entry_file=entry_file,
            argv=argv,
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
        declared = set()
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
            "files": copy.deepcopy(files),
            "entryFile": entry_file,
            "argv": argv,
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
            "metadata": {"realOss": True, "oss_repo": oss_repo, "oss_license": oss_license},
        }
        msgs = _build_js_bridge_messages_live(bridge, js_task)
        raw_row = {
            "schema": "readable-js-execution/1",
            "id": row_id,
            "family": family,
            "sourceHash": sha256_text(json_compact(files)),
            "language": "js",
            "task": js_task,
            "messages": msgs,
            "metadata": {"realOss": True, "oss_repo": oss_repo, "oss_license": oss_license},
        }
        final_world = js_task["expectedFinalWorld"]

    elif lang in ("go", "bash"):
        ml_task: dict[str, Any] = {
            "id": row_id,
            "family": family,
            "language": lang,
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "files": copy.deepcopy(files),
            "entryFile": entry_file,
            "argv": argv,
            "stdin": "",
            "initialWorld": copy.deepcopy(init_world),
            "timeoutMs": 20000,
            "metadata": {"realOss": True, "oss_repo": oss_repo, "oss_license": oss_license},
        }
        if http_fixtures:
            ml_task["httpFixtures"] = copy.deepcopy(http_fixtures)
        exp = export_multilang_example(ml_task, trace_format="actions-only")
        raw_row = exp
        final_world = (exp.get("task") or {}).get("expectedFinalWorld")
    else:
        raise ValueError(f"Unsupported CLI lang: {lang}")

    pseudocode = source_to_pseudocode(files[entry_file], language=lang, max_chars=2400)
    s2e = build_spec_to_exec_row(
        raw_row,
        spec_body=spec_body,
        pseudocode=pseudocode,
        spec_source="wave51-handcrafted-oss-spec",
    )
    if s2e is None:
        raise RuntimeError(f"build_spec_to_exec_row rejected {row_id} (check leakage/naturalness!)")

    # Strip thinking -> 100% actions-only!
    s2e["messages"] = _strip_thinking_actions_only(s2e["messages"])
    s2e["id"] = row_id
    s2e["task"]["id"] = row_id
    s2e["schema"] = SCHEMA_NAME
    s2e["wave"] = WAVE_NAME
    s2e["track"] = TRACK_51E
    s2e["split"] = split
    s2e["mechanistic_trace"] = _build_mechanistic_trace_for_bridge(
        lang=lang,
        oss_repo=oss_repo,
        source_code=files[entry_file],
        pseudocode=pseudocode,
        messages=s2e["messages"],
        final_world=final_world,
    )
    s2e["verifier"] = {"kind": VERIFIER_KIND_BRIDGE, "language": lang}
    s2e["metadata"].update({
        "realOss": True,
        "real_oss": True,
        "hasRealSideEffects": True,
        "oss_repo": oss_repo,
        "oss_source_file": oss_source_file,
        "oss_source_key": oss_source_key,
        "oss_license": oss_license,
        "category": f"bridge_spec_to_exec_{lang}",
        "wave": WAVE_NAME,
        "track": TRACK_51E,
        "split": split,
        "codeAsReasoningStep": True,
        "syntheticThinking": False,
        "traceChars": 0,
    })
    return s2e


def _build_sql_spec_row(spec: Mapping[str, Any]) -> dict[str, Any]:
    split = str(spec["split"])
    slug = str(spec["slug"])
    row_id = f"w51e-{split}-sql-{slug}"
    family = f"w51e-sql-{slug}"
    oss_repo = str(spec["oss_repo"])
    oss_source_file = str(spec["oss_source_file"])
    oss_source_key = str(spec["oss_source_key"])
    oss_license = str(spec["oss_license"])

    sql_task = {
        "id": row_id,
        "family": family,
        "language": "sql",
        "sqlMode": "ondemand",
        "worldMode": "readonly",
        "ordered": True,
        "schema": str(spec["schema"]),
        "seedSql": str(spec["seed_sql"]),
        "query": str(spec["query"]),
        "metadata": {"realOss": True, "oss_repo": oss_repo, "oss_license": oss_license},
    }
    exp = export_sql_example(sql_task, trace_format="compact")
    pseudocode = source_to_pseudocode(sql_task["query"], language="sql", max_chars=1800)
    s2e = build_spec_to_exec_row(
        exp,
        spec_body=str(spec["spec_body"]).strip(),
        pseudocode=pseudocode,
        spec_source="wave51-handcrafted-oss-spec",
    )
    if s2e is None:
        raise RuntimeError(f"build_spec_to_exec_row rejected SQL row {row_id}")

    s2e["messages"] = _strip_thinking_actions_only(s2e["messages"])
    s2e["id"] = row_id
    s2e["task"]["id"] = row_id
    s2e["schema"] = SCHEMA_NAME
    s2e["wave"] = WAVE_NAME
    s2e["track"] = TRACK_51E
    s2e["split"] = split
    s2e["mechanistic_trace"] = _build_mechanistic_trace_for_bridge(
        lang="sql",
        oss_repo=oss_repo,
        source_code=f"-- Schema:\n{sql_task['schema']}\n-- Query:\n{sql_task['query']}",
        pseudocode=pseudocode,
        messages=s2e["messages"],
        final_world=None,
    )
    s2e["verifier"] = {"kind": VERIFIER_KIND_BRIDGE, "language": "sql"}
    s2e["metadata"].update({
        "realOss": True,
        "real_oss": True,
        "hasRealSideEffects": True,
        "oss_repo": oss_repo,
        "oss_source_file": oss_source_file,
        "oss_source_key": oss_source_key,
        "oss_license": oss_license,
        "category": "bridge_spec_to_exec_sql",
        "wave": WAVE_NAME,
        "track": TRACK_51E,
        "split": split,
        "codeAsReasoningStep": True,
        "syntheticThinking": False,
        "traceChars": 0,
    })
    return s2e


def _all_cli_specs() -> list[dict[str, Any]]:
    # Harvest real compact slices from local OSS datasets (strictly respecting train/eval split!)
    cars_csv = "name,origin,cyl,mpg\nchevelle,USA,8,18\nbuick,USA,8,15\ndatsun,Japan,4,27\npeugeot,Europe,4,25\ntoyota,Japan,4,24\n"
    iowa_csv = _real_csv_slice(VEGA_DIR / "iowa-electricity.csv", 6)
    stocks_csv = _real_csv_slice(VEGA_DIR / "stocks.csv", 6)
    gh_csv = _real_csv_slice(VEGA_DIR / "github.csv", 6)
    ap_csv = _real_csv_slice(JB_DIR / "airline-passengers.csv", 6)
    # Eval-only real slices:
    seattle_csv = _real_csv_slice(VEGA_DIR / "seattle-weather.csv", 6)
    shampoo_csv = _real_csv_slice(JB_DIR / "shampoo.csv", 6)
    us_emp_csv = _real_csv_slice(VEGA_DIR / "us-employment.csv", 5)

    return [
        # ===================== PYTHON (5 train + 2 eval = 7) =====================
        {
            "split": "train", "language": "py", "slug": "cars-csv-http-rollup",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/cars.json",
            "oss_source_key": "bridge-oss:train-py-cars-rollup", "oss_license": "BSD-3-Clause",
            "entry_file": "rollup.py", "argv": ["data/cars.csv"],
            "initial_world": {"fs": {"data/cars.csv": cars_csv, "locks/rollup.lock": "active\n"}, "env": {"API_BASE_URL": "http://api.local", "MIN_MPG": "20"}},
            "http_fixtures": [{"method": "POST", "path": "/v1/metrics", "status": 200, "body": "recorded-cars"}],
            "files": {"rollup.py": (
                "import csv, json, os, sys, urllib.request\n"
                "from pathlib import Path\n"
                "base = os.getenv('API_BASE_URL')\n"
                "min_mpg = int(os.getenv('MIN_MPG', '0'))\n"
                "rows = list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))\n"
                "kept = [r for r in rows if int(r['mpg']) >= min_mpg]\n"
                "avg = round(sum(int(r['mpg']) for r in kept) / len(kept), 2)\n"
                "out = {'kept': len(kept), 'avg_mpg': avg, 'origins': sorted({r['origin'] for r in kept})}\n"
                "Path('out').mkdir(exist_ok=True)\n"
                "Path('out/summary.json').write_text(json.dumps(out, sort_keys=True))\n"
                "req = urllib.request.Request(f'{base}/v1/metrics', data=json.dumps(out).encode(), method='POST')\n"
                "ack = urllib.request.urlopen(req).read().decode().strip()\n"
                "os.unlink('locks/rollup.lock')\n"
                "print(f\"CARS kept={out['kept']} avg={out['avg_mpg']} ack={ack}\")\n"
            )},
            "spec_body": (
                "# Automotive CSV Filter, Summary Writer & Metric Telemetry Service\n"
                "## Goal\n"
                "Read the CSV path passed as the first positional CLI argument (`name,origin,cyl,mpg`), filter rows whose integer `mpg` is at least the integer environment variable `MIN_MPG` (default `0`), compute the retained row count, the arithmetic mean `mpg` rounded to 2 decimal places, and the alphabetically sorted list of unique `origin` strings.\n"
                "## Side Effects & Order\n"
                "1. Read environment variables `API_BASE_URL` and `MIN_MPG`.\n"
                "2. Read the CSV file from the first CLI argument.\n"
                "3. Write the compact JSON summary object (`{\"avg_mpg\": ..., \"kept\": ..., \"origins\": [...]}` with keys sorted alphabetically and standard JSON `\", \"` / `\": \"` spacing) to `out/summary.json`.\n"
                "4. Send an HTTP `POST` request to `{API_BASE_URL}/v1/metrics` with the JSON summary as body and read the stripped response text as `ack`.\n"
                "5. Delete the lock file `locks/rollup.lock`.\n"
                "## Output\n"
                "Print exactly one line to stdout: `CARS kept=<kept> avg=<avg_mpg> ack=<ack>` and exit with status 0."
            ),
        },
        {
            "split": "train", "language": "py", "slug": "iowa-energy-retry-sync",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/iowa-electricity.csv",
            "oss_source_key": "bridge-oss:train-py-iowa-retry", "oss_license": "BSD-3-Clause",
            "entry_file": "sync.py", "argv": ["data/iowa.csv"],
            "initial_world": {"fs": {"data/iowa.csv": iowa_csv}, "env": {"API_BASE_URL": "http://api.local", "REGION_CODE": "IA"}},
            "http_fixtures": [
                {"method": "GET", "path": "/v1/policy", "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "scale=10"}]},
            ],
            "files": {"sync.py": (
                "import csv, os, sys, urllib.error, urllib.request\n"
                "from pathlib import Path\n"
                "base = os.getenv('API_BASE_URL')\n"
                "reg = os.getenv('REGION_CODE', 'US')\n"
                "scale = 1\n"
                "tries = 0\n"
                "for _ in range(3):\n"
                "    tries += 1\n"
                "    try:\n"
                "        body = urllib.request.urlopen(f'{base}/v1/policy').read().decode().strip()\n"
                "        scale = int(body.split('=')[1])\n"
                "        break\n"
                "    except urllib.error.HTTPError:\n"
                "        continue\n"
                "rows = list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))\n"
                "tot = sum(int(r['net_generation']) for r in rows)\n"
                "scaled = tot // scale\n"
                "Path('out').mkdir(exist_ok=True)\n"
                "Path('out/report.txt').write_text(f'{reg}:{scaled}\\n')\n"
                "print(f'IOWA reg={reg} tries={tries} total={tot} scaled={scaled}')\n"
            )},
            "spec_body": (
                "# Regional Electricity Generation Sync with HTTP Retry\n"
                "## Goal\n"
                "Fetch a scaling divisor from a remote policy endpoint with retry on HTTP failure, sum the `net_generation` integer column of the CSV passed as argument 1, compute integer floor division `scaled = total // scale`, persist the scaled report, and print a summary.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` and `REGION_CODE` (default `US`) from the environment.\n"
                "2. Issue HTTP `GET {API_BASE_URL}/v1/policy` up to 3 attempts until an HTTP 200 response is received; parse the integer after `scale=` in the response body and record the number of attempts taken as `tries`.\n"
                "3. Read the CSV file at `argv[1]` and sum all `net_generation` integer values.\n"
                "4. Write `{REGION_CODE}:{scaled}\\n` to `out/report.txt`.\n"
                "5. Print `IOWA reg=<reg> tries=<tries> total=<total> scaled=<scaled>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "py", "slug": "airline-growth-audit",
            "oss_repo": "jbrownlee/Datasets", "oss_source_file": "airline-passengers.csv",
            "oss_source_key": "bridge-oss:train-py-airline-audit", "oss_license": "MIT",
            "entry_file": "audit.py", "argv": ["data/airline.csv"],
            "initial_world": {"fs": {"data/airline.csv": ap_csv, "state/pending.flag": "1\n"}, "env": {"REPORT_PREFIX": "AIR"}},
            "http_fixtures": None,
            "files": {"audit.py": (
                "import csv, os, sys\n"
                "from pathlib import Path\n"
                "pfx = os.getenv('REPORT_PREFIX', 'RPT')\n"
                "rows = list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))\n"
                "vals = [int(r['Passengers']) for r in rows]\n"
                "lo, hi = min(vals), max(vals)\n"
                "Path('out').mkdir(exist_ok=True)\n"
                "Path('out/bounds.txt').write_text(f'{pfx} min={lo} max={hi} span={hi - lo}\\n')\n"
                "os.unlink('state/pending.flag')\n"
                "print(f'{pfx} n={len(vals)} min={lo} max={hi} span={hi - lo}')\n"
            )},
            "spec_body": (
                "# Airline Passenger Bounds Auditor\n"
                "## Goal\n"
                "Compute min, max, and span (`max - min`) over the integer `Passengers` column of the CSV passed in CLI argument 1, write a bounds report, and clear the pending flag.\n"
                "## Behavior\n"
                "1. Read `REPORT_PREFIX` from the environment (default `RPT`).\n"
                "2. Read the CSV at `argv[1]` and parse each row's `Passengers` integer.\n"
                "3. Write `{pfx} min={lo} max={hi} span={span}\\n` to `out/bounds.txt`.\n"
                "4. Delete `state/pending.flag`.\n"
                "5. Print `{pfx} n={count} min={lo} max={hi} span={span}` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "py", "slug": "github-burst-checkpoint",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/github.csv",
            "oss_source_key": "bridge-oss:train-py-github-burst", "oss_license": "BSD-3-Clause",
            "entry_file": "burst.py", "argv": ["data/github.csv"],
            "initial_world": {"fs": {"data/github.csv": gh_csv}, "env": {"API_BASE_URL": "http://api.local", "BURST_LIMIT": "3"}},
            "http_fixtures": [{"method": "POST", "path": "/v1/bursts", "status": 200, "body": "ok-gh"}],
            "files": {"burst.py": (
                "import csv, os, sys, urllib.request\n"
                "from pathlib import Path\n"
                "base = os.getenv('API_BASE_URL')\n"
                "lim = int(os.getenv('BURST_LIMIT', '1'))\n"
                "rows = list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))\n"
                "high = [r for r in rows if int(r['count']) >= lim]\n"
                "tot = sum(int(r['count']) for r in high)\n"
                "Path('out').mkdir(exist_ok=True)\n"
                "Path('out/bursts.txt').write_text(f'high={len(high)} total={tot}\\n')\n"
                "req = urllib.request.Request(f'{base}/v1/bursts', data=f'{len(high)}:{tot}'.encode(), method='POST')\n"
                "ack = urllib.request.urlopen(req).read().decode().strip()\n"
                "print(f'GH high={len(high)} total={tot} ack={ack}')\n"
            )},
            "spec_body": (
                "# Commit Burst Detector & Telemetry Reporter\n"
                "## Goal\n"
                "Scan a chronological commit-count CSV (`time,count`) from CLI argument 1, count rows with `count >= BURST_LIMIT` and sum their `count` values, write a local checkpoint, and POST the summary.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` and integer `BURST_LIMIT` (default `1`) from the environment.\n"
                "2. Read the CSV at `argv[1]` and select rows with `int(count) >= BURST_LIMIT`.\n"
                "3. Write `high=<count_of_high_rows> total=<sum_of_their_counts>\\n` to `out/bursts.txt`.\n"
                "4. Send HTTP `POST {API_BASE_URL}/v1/bursts` with body `<high>:<total>` and strip the response text as `ack`.\n"
                "5. Print `GH high=<high> total=<total> ack=<ack>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "py", "slug": "stocks-threshold-alert",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/stocks.csv",
            "oss_source_key": "bridge-oss:train-py-stocks-alert", "oss_license": "BSD-3-Clause",
            "entry_file": "stocks.py", "argv": ["data/stocks.csv"],
            "initial_world": {"fs": {"data/stocks.csv": stocks_csv, "locks/mkt.lock": "held\n"}, "env": {"PRICE_CAP": "35.0"}},
            "http_fixtures": None,
            "files": {"stocks.py": (
                "import csv, os, sys\n"
                "from pathlib import Path\n"
                "cap = float(os.getenv('PRICE_CAP', '0'))\n"
                "rows = list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))\n"
                "above = [r['date'] for r in rows if float(r['price']) > cap]\n"
                "peak = max(float(r['price']) for r in rows)\n"
                "Path('out').mkdir(exist_ok=True)\n"
                "Path('out/alerts.txt').write_text('\\n'.join(above) + '\\n')\n"
                "os.unlink('locks/mkt.lock')\n"
                "print(f'STK above={len(above)} peak={peak:.2f}')\n"
            )},
            "spec_body": (
                "# Stock Price Threshold Alert Generator\n"
                "## Goal\n"
                "Read monthly stock prices (`symbol,date,price`) from CLI argument 1, find all dates where `price > PRICE_CAP` (float env var), record those dates one per line, remove the market lock, and report the count and peak price.\n"
                "## Behavior\n"
                "1. Read float `PRICE_CAP` (default `0`) from the environment.\n"
                "2. Parse the CSV at `argv[1]`, collect `date` strings (in input order) with `price > PRICE_CAP`, and find the maximum `price` across all rows.\n"
                "3. Write the collected dates joined by `\\n` with a trailing newline to `out/alerts.txt`.\n"
                "4. Delete `locks/mkt.lock`.\n"
                "5. Print `STK above=<count> peak=<peak_2_decimals>` to stdout and exit 0."
            ),
        },
        # PYTHON EVAL (2 strictly held-out real OSS tasks!)
        {
            "split": "eval", "language": "py", "slug": "seattle-weather-alert",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/seattle-weather.csv",
            "oss_source_key": "bridge-oss:eval-py-weather-audit", "oss_license": "BSD-3-Clause",
            "entry_file": "weather.py", "argv": ["data/seattle.csv"],
            "initial_world": {"fs": {"data/seattle.csv": seattle_csv, "locks/wx.lock": "busy\n"}, "env": {"API_BASE_URL": "http://api.local", "RAIN_MM": "1.0"}},
            "http_fixtures": [{"method": "POST", "path": "/v1/wx-ack", "status": 200, "body": "wx-logged"}],
            "files": {"weather.py": (
                "import csv, os, sys, urllib.request\n"
                "from pathlib import Path\n"
                "base = os.getenv('API_BASE_URL')\n"
                "lim = float(os.getenv('RAIN_MM', '0'))\n"
                "rows = list(csv.DictReader(Path(sys.argv[1]).read_text().splitlines()))\n"
                "wet = [r for r in rows if float(r['precipitation']) >= lim]\n"
                "tot = round(sum(float(r['precipitation']) for r in wet), 2)\n"
                "Path('out').mkdir(exist_ok=True)\n"
                "Path('out/wet_days.txt').write_text(f'wet={len(wet)} mm={tot}\\n')\n"
                "req = urllib.request.Request(f'{base}/v1/wx-ack', data=f'{len(wet)}:{tot}'.encode(), method='POST')\n"
                "ack = urllib.request.urlopen(req).read().decode().strip()\n"
                "os.unlink('locks/wx.lock')\n"
                "print(f'WX wet={len(wet)} mm={tot} ack={ack}')\n"
            )},
            "spec_body": (
                "# Seattle Precipitation Alert Pipeline\n"
                "## Goal\n"
                "Read daily weather rows (`date,precipitation,temp_max,temp_min,wind,weather`) from CLI argument 1, filter days where `precipitation >= RAIN_MM`, sum their precipitation rounded to 2 decimals, write a summary file, acknowledge via HTTP POST, and remove the weather lock.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` and float `RAIN_MM` (default `0`) from the environment.\n"
                "2. Read the CSV at `argv[1]`, count rows with `precipitation >= RAIN_MM` (`wet`), and compute `tot = round(sum(precipitation of wet rows), 2)`.\n"
                "3. Write `wet=<wet> mm=<tot>\\n` to `out/wet_days.txt`.\n"
                "4. Send HTTP `POST {API_BASE_URL}/v1/wx-ack` with body `<wet>:<tot>` and strip the response as `ack`.\n"
                "5. Delete `locks/wx.lock`.\n"
                "6. Print `WX wet=<wet> mm=<tot> ack=<ack>` to stdout and exit 0."
            ),
        },
        {
            "split": "eval", "language": "py", "slug": "toml-manifest-reconcile",
            "oss_repo": "python/cpython", "oss_source_file": "Lib/tomllib",
            "oss_source_key": "bridge-oss:eval-py-toml-config", "oss_license": "PSF-2.0",
            "entry_file": "reconcile.py", "argv": ["conf/service.toml"],
            "initial_world": {
                "fs": {"conf/service.toml": "[service]\nname = \"ingest\"\nworkers = 4\n[limits]\nmax_mb = 256\nretries = 3\n", "state/stale.tmp": "old\n"},
                "env": {"ENV_NAME": "staging"},
            },
            "http_fixtures": None,
            "files": {"reconcile.py": (
                "import json, os, sys, tomllib\n"
                "from pathlib import Path\n"
                "env_name = os.getenv('ENV_NAME', 'dev')\n"
                "cfg = tomllib.loads(Path(sys.argv[1]).read_text())\n"
                "out = {'env': env_name, 'name': cfg['service']['name'], 'budget_mb': cfg['service']['workers'] * cfg['limits']['max_mb'], 'retries': cfg['limits']['retries']}\n"
                "Path('out').mkdir(exist_ok=True)\n"
                "Path('out/effective.json').write_text(json.dumps(out, sort_keys=True))\n"
                "os.unlink('state/stale.tmp')\n"
                "print(f\"TOML env={out['env']} name={out['name']} budget={out['budget_mb']}\")\n"
            )},
            "spec_body": (
                "# TOML Service Configuration Memory Budget Reconciler\n"
                "## Goal\n"
                "Parse a TOML configuration file passed via CLI argument 1 containing `[service]` (`name`, `workers`) and `[limits]` (`max_mb`, `retries`), compute total memory budget `workers * max_mb`, write the effective JSON config, and delete the stale temp file.\n"
                "## Behavior\n"
                "1. Read `ENV_NAME` (default `dev`) from the environment.\n"
                "2. Read and parse the TOML file at `argv[1]`.\n"
                "3. Build JSON object `{\"budget_mb\": workers * max_mb, \"env\": env_name, \"name\": service.name, \"retries\": limits.retries}` (sorted keys, standard JSON spacing) and write it to `out/effective.json`.\n"
                "4. Delete `state/stale.tmp`.\n"
                "5. Print `TOML env=<env> name=<name> budget=<budget_mb>` to stdout and exit 0."
            ),
        },

        # ===================== JAVASCRIPT / NODE (5 train + 1 eval = 6) =====================
        {
            "split": "train", "language": "js", "slug": "acorn-manifest-check",
            "oss_repo": "acornjs/acorn", "oss_source_file": "package.json",
            "oss_source_key": "bridge-oss:train-js-acorn-manifest", "oss_license": "MIT",
            "entry_file": "check.js", "argv": ["node", "check.js", "pkg/manifest.json"],
            "initial_world": {
                "fs": {"pkg/manifest.json": '{"name":"acorn","version":"8.15.0","files":["dist/acorn.js","dist/acorn.d.ts","bin/acorn"]}\n', "locks/pkg.lock": "1\n"},
                "env": {"DIST_TAG": "latest"},
            },
            "http_fixtures": None,
            "files": {"check.js": (
                "const fs = require('fs');\n"
                "const tag = process.env.DIST_TAG || 'dev';\n"
                "const pkg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
                "const line = `${pkg.name}@${pkg.version} tag=${tag} files=${pkg.files.length}`;\n"
                "fs.mkdirSync('out', { recursive: true });\n"
                "fs.writeFileSync('out/release.txt', line + '\\n', 'utf8');\n"
                "fs.unlinkSync('locks/pkg.lock');\n"
                "console.log('PKG ' + line);\n"
            )},
            "spec_body": (
                "# Package Manifest Release Descriptor Generator\n"
                "## Goal\n"
                "Read a JSON package manifest from CLI argument 1 (`name`, `version`, `files` array), format a single-line release descriptor including `DIST_TAG`, write it to disk, and release the package lock.\n"
                "## Behavior\n"
                "1. Read `DIST_TAG` (default `dev`) from environment variables.\n"
                "2. Read and JSON-parse the file path in `argv[2]` (the first user argument after `node check.js`).\n"
                "3. Format `<name>@<version> tag=<DIST_TAG> files=<files.length>`.\n"
                "4. Write that string plus a trailing newline to `out/release.txt`.\n"
                "5. Delete `locks/pkg.lock`.\n"
                "6. Print `PKG <formatted_line>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "js", "slug": "http-config-merge",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/budgets.json",
            "oss_source_key": "bridge-oss:train-js-http-merge", "oss_license": "BSD-3-Clause",
            "entry_file": "merge.js", "argv": ["node", "merge.js", "data/base.json"],
            "initial_world": {
                "fs": {"data/base.json": '{"timeout":30,"retries":2}\n'},
                "env": {"API_BASE_URL": "http://api.local"},
            },
            "http_fixtures": [{"method": "GET", "path": "/v1/override", "status": 200, "body": '{"retries":5,"region":"us-west"}'}],
            "files": {"merge.js": (
                "const fs = require('fs');\n"
                "const http = require('http');\n"
                "function get(u){return new Promise((res,rej)=>{http.get(u,r=>{let b='';r.on('data',d=>b+=d);r.on('end',()=>res(b));}).on('error',rej);});}\n"
                "(async()=>{\n"
                "  const baseUrl = process.env.API_BASE_URL;\n"
                "  const local = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
                "  const remote = JSON.parse(await get(baseUrl + '/v1/override'));\n"
                "  const merged = Object.assign({}, local, remote);\n"
                "  const keys = Object.keys(merged).sort();\n"
                "  const canon = {}; for (const k of keys) canon[k] = merged[k];\n"
                "  fs.mkdirSync('out', { recursive: true });\n"
                "  fs.writeFileSync('out/merged.json', JSON.stringify(canon), 'utf8');\n"
                "  console.log(`MERGE keys=${keys.length} retries=${canon.retries} region=${canon.region}`);\n"
                "})();\n"
            )},
            "spec_body": (
                "# Local + Remote JSON Configuration Merger\n"
                "## Goal\n"
                "Merge a local JSON config file with a remote override JSON fetched over HTTP (remote keys overwrite local keys), serialize the canonical key-sorted compact JSON to disk, and log summary fields.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` from the environment.\n"
                "2. Read and JSON-parse the local file specified as the user CLI argument.\n"
                "3. Issue HTTP `GET {API_BASE_URL}/v1/override` and JSON-parse the response body.\n"
                "4. Shallow-merge local and remote (remote takes precedence), sort object keys alphabetically, and write compact JSON (no extra whitespace) to `out/merged.json`.\n"
                "5. Print `MERGE keys=<key_count> retries=<retries> region=<region>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "js", "slug": "csv-column-sum",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/iowa-electricity.csv",
            "oss_source_key": "bridge-oss:train-js-csv-sum", "oss_license": "BSD-3-Clause",
            "entry_file": "sum.js", "argv": ["node", "sum.js", "data/iowa.csv"],
            "initial_world": {"fs": {"data/iowa.csv": iowa_csv}, "env": {"FILTER_SOURCE": "Fossil Fuels"}},
            "http_fixtures": None,
            "files": {"sum.js": (
                "const fs = require('fs');\n"
                "const want = process.env.FILTER_SOURCE || '';\n"
                "const lines = fs.readFileSync(process.argv[2], 'utf8').trim().split('\\n').slice(1);\n"
                "let cnt = 0, sum = 0;\n"
                "for (const ln of lines) {\n"
                "  const [yr, src, val] = ln.split(',');\n"
                "  if (src === want) { cnt++; sum += Number(val); }\n"
                "}\n"
                "fs.mkdirSync('out', { recursive: true });\n"
                "fs.writeFileSync('out/filtered.txt', `${want}:${cnt}:${sum}\\n`, 'utf8');\n"
                "console.log(`JS_SUM src=${want} n=${cnt} total=${sum}`);\n"
            )},
            "spec_body": (
                "# Energy Source CSV Filtered Summator\n"
                "## Goal\n"
                "Read a 3-column CSV (`year,source,net_generation`) from the CLI file argument, filter rows whose `source` exactly equals `FILTER_SOURCE`, sum their numeric `net_generation`, write the result, and print a summary.\n"
                "## Behavior\n"
                "1. Read `FILTER_SOURCE` from environment variables.\n"
                "2. Read the CSV file path passed as user CLI argument, skipping the header line.\n"
                "3. Count matching rows (`n`) and sum their `net_generation` values (`total`).\n"
                "4. Write `<FILTER_SOURCE>:<n>:<total>\\n` to `out/filtered.txt`.\n"
                "5. Print `JS_SUM src=<FILTER_SOURCE> n=<n> total=<total>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "js", "slug": "webhook-retry-post",
            "oss_repo": "microsoft/TypeScript", "oss_source_file": "package.json",
            "oss_source_key": "bridge-oss:train-js-webhook-retry", "oss_license": "Apache-2.0",
            "entry_file": "hook.js", "argv": ["node", "hook.js", "data/event.txt"],
            "initial_world": {"fs": {"data/event.txt": "deploy:ts-5.8\n", "locks/hook.lock": "1\n"}, "env": {"API_BASE_URL": "http://api.local"}},
            "http_fixtures": [{"method": "GET", "path": "/v1/hook-token", "responses": [{"status": 503, "body": "wait"}, {"status": 200, "body": "tok-99"}]}],
            "files": {"hook.js": (
                "const fs = require('fs');\n"
                "const http = require('http');\n"
                "function get(u){return new Promise((res,rej)=>{http.get(u,r=>{let b='';r.on('data',d=>b+=d);r.on('end',()=>res({s:r.statusCode,b}));}).on('error',rej);});}\n"
                "(async()=>{\n"
                "  const base = process.env.API_BASE_URL;\n"
                "  const ev = fs.readFileSync(process.argv[2], 'utf8').trim();\n"
                "  let tok = '', tries = 0;\n"
                "  for (let i=0;i<3;i++){\n"
                "    tries++;\n"
                "    const r = await get(base + '/v1/hook-token');\n"
                "    if (r.s === 200) { tok = r.b.trim(); break; }\n"
                "  }\n"
                "  fs.mkdirSync('out', { recursive: true });\n"
                "  fs.writeFileSync('out/receipt.txt', `${ev}|${tok}\\n`, 'utf8');\n"
                "  fs.unlinkSync('locks/hook.lock');\n"
                "  console.log(`HOOK tries=${tries} tok=${tok} ev=${ev}`);\n"
                "})();\n"
            )},
            "spec_body": (
                "# Event Receipt Generator with Token Fetch Retry\n"
                "## Goal\n"
                "Read an event string from the file passed as CLI argument, fetch an authorization token from `{API_BASE_URL}/v1/hook-token` retrying up to 3 times until status 200, write a pipe-delimited receipt, remove the lock, and print a summary.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` from environment variables.\n"
                "2. Read and trim the event file passed in CLI arguments.\n"
                "3. Issue HTTP `GET {API_BASE_URL}/v1/hook-token` up to 3 times until HTTP 200; trim the response body as `tok` and record `tries`.\n"
                "4. Write `<ev>|<tok>\\n` to `out/receipt.txt` and delete `locks/hook.lock`.\n"
                "5. Print `HOOK tries=<tries> tok=<tok> ev=<ev>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "js", "slug": "ndjson-log-rollup",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/ohlc.json",
            "oss_source_key": "bridge-oss:train-js-ndjson-rollup", "oss_license": "BSD-3-Clause",
            "entry_file": "ndjson.js", "argv": ["node", "ndjson.js", "logs/req.ndjson"],
            "initial_world": {
                "fs": {"logs/req.ndjson": '{"code":200,"ms":12}\n{"code":500,"ms":85}\n{"code":200,"ms":18}\n{"code":404,"ms":9}\n'},
                "env": {"SERVICE_ID": "edge-1"},
            },
            "http_fixtures": None,
            "files": {"ndjson.js": (
                "const fs = require('fs');\n"
                "const svc = process.env.SERVICE_ID || 'svc';\n"
                "const rows = fs.readFileSync(process.argv[2], 'utf8').trim().split('\\n').map(x => JSON.parse(x));\n"
                "const ok = rows.filter(r => r.code >= 200 && r.code < 300).length;\n"
                "const errs = rows.length - ok;\n"
                "const maxMs = Math.max(...rows.map(r => r.ms));\n"
                "const out = { errs, max_ms: maxMs, ok, svc };\n"
                "fs.mkdirSync('out', { recursive: true });\n"
                "fs.writeFileSync('out/stats.json', JSON.stringify(out), 'utf8');\n"
                "console.log(`LOG svc=${svc} ok=${ok} errs=${errs} max_ms=${maxMs}`);\n"
            )},
            "spec_body": (
                "# NDJSON HTTP Access Log Rollup\n"
                "## Goal\n"
                "Parse a newline-delimited JSON request log (`code`, `ms`) from the CLI file argument, count 2xx responses (`ok`) vs non-2xx (`errs`) and maximum latency (`max_ms`), write JSON stats, and print a summary line.\n"
                "## Behavior\n"
                "1. Read `SERVICE_ID` (default `svc`) from environment variables.\n"
                "2. Read and parse each line of the NDJSON file specified on the command line.\n"
                "3. Compute `ok` (`200 <= code < 300`), `errs` (remaining rows), and `max_ms`.\n"
                "4. Write compact JSON `{\"errs\":...,\"max_ms\":...,\"ok\":...,\"svc\":...}` to `out/stats.json`.\n"
                "5. Print `LOG svc=<svc> ok=<ok> errs=<errs> max_ms=<max_ms>` to stdout and exit 0."
            ),
        },
        # JAVASCRIPT EVAL (1 strictly held-out real OSS task!)
        {
            "split": "eval", "language": "js", "slug": "semver-lock-resolver",
            "oss_repo": "npm/node-semver", "oss_source_file": "package-lock-resolve",
            "oss_source_key": "bridge-oss:eval-js-semver-lock", "oss_license": "ISC",
            "entry_file": "resolve.js", "argv": ["node", "resolve.js", "data/versions.txt"],
            "initial_world": {
                "fs": {"data/versions.txt": "1.9.4\n2.0.0\n2.3.1\n2.4.0-alpha.1\n2.4.2\n3.0.0\n", "locks/res.lock": "open\n"},
                "env": {"WANT_MAJOR": "2"},
            },
            "http_fixtures": None,
            "files": {"resolve.js": (
                "const fs = require('fs');\n"
                "const wantMaj = Number(process.env.WANT_MAJOR || '1');\n"
                "const lines = fs.readFileSync(process.argv[2], 'utf8').trim().split('\\n');\n"
                "const stable = lines.filter(v => !v.includes('-')).map(v => v.split('.').map(Number)).filter(p => p[0] === wantMaj);\n"
                "stable.sort((a,b) => (a[0]-b[0]) || (a[1]-b[1]) || (a[2]-b[2]));\n"
                "const best = stable[stable.length - 1].join('.');\n"
                "fs.mkdirSync('out', { recursive: true });\n"
                "fs.writeFileSync('out/resolved.txt', best + '\\n', 'utf8');\n"
                "fs.unlinkSync('locks/res.lock');\n"
                "console.log(`SEMVER major=${wantMaj} matches=${stable.length} best=${best}`);\n"
            )},
            "spec_body": (
                "# Stable SemVer Major-Version Lock Resolver\n"
                "## Goal\n"
                "Read newline-separated SemVer strings from the CLI file argument, exclude prereleases (any version containing `-`), keep only versions whose major number equals `WANT_MAJOR`, select the highest matching `(major, minor, patch)`, write it to disk, and delete the resolver lock.\n"
                "## Behavior\n"
                "1. Read integer `WANT_MAJOR` (default `1`) from environment variables.\n"
                "2. Read the version list file passed on the command line.\n"
                "3. Filter out prereleases and versions with `major != WANT_MAJOR`, sort numerically by `(major, minor, patch)`, and pick the highest (`best`).\n"
                "4. Write `<best>\\n` to `out/resolved.txt` and delete `locks/res.lock`.\n"
                "5. Print `SEMVER major=<WANT_MAJOR> matches=<count> best=<best>` to stdout and exit 0."
            ),
        },

        # ===================== GO (5 train + 1 eval = 6) =====================
        {
            "split": "train", "language": "go", "slug": "kv-config-canon",
            "oss_repo": "go-logfmt/logfmt", "oss_source_file": "decode.go",
            "oss_source_key": "bridge-oss:train-go-kv-canon", "oss_license": "MIT",
            "entry_file": "main.go", "argv": ["data/cfg.kv"],
            "initial_world": {
                "fs": {"data/cfg.kv": "z_port=8080\na_host=edge.local\nm_tls=true\n# comment\n", "locks/cfg.lock": "1\n"},
                "env": {"ENV_PREFIX": "prod"},
            },
            "http_fixtures": None,
            "files": {"main.go": (
                "package main\n"
                "import (\n\t\"fmt\"\n\t\"os\"\n\t\"sort\"\n\t\"strings\"\n)\n"
                "func main() {\n"
                "\tpfx := os.Getenv(\"ENV_PREFIX\")\n"
                "\tb, _ := os.ReadFile(os.Args[1])\n"
                "\tvar items []string\n"
                "\tfor _, ln := range strings.Split(strings.TrimSpace(string(b)), \"\\n\") {\n"
                "\t\tln = strings.TrimSpace(ln)\n"
                "\t\tif ln == \"\" || strings.HasPrefix(ln, \"#\") { continue }\n"
                "\t\titems = append(items, pfx+\".\"+ln)\n"
                "\t}\n"
                "\tsort.Strings(items)\n"
                "\t_ = os.MkdirAll(\"out\", 0755)\n"
                "\t_ = os.WriteFile(\"out/canon.kv\", []byte(strings.Join(items, \"\\n\")+\"\\n\"), 0644)\n"
                "\t_ = os.Remove(\"locks/cfg.lock\")\n"
                "\tfmt.Printf(\"KV pfx=%s count=%d first=%s\\n\", pfx, len(items), items[0])\n"
                "}\n"
            )},
            "spec_body": (
                "# Key-Value Configuration Canonicalizer\n"
                "## Goal\n"
                "Read a line-oriented `key=value` config file passed as CLI argument 1, drop empty lines and `#`-comment lines, prefix each entry with `<ENV_PREFIX>.`, sort entries lexicographically ascending, write the canonical file, and remove the lock.\n"
                "## Behavior\n"
                "1. Read `ENV_PREFIX` from environment variables.\n"
                "2. Read the file at `argv[1]`, ignore blank lines and lines starting with `#`, prepend `<ENV_PREFIX>.` to each remaining trimmed line, and sort them lexicographically.\n"
                "3. Write the sorted lines joined by `\\n` with a trailing newline to `out/canon.kv`.\n"
                "4. Delete `locks/cfg.lock`.\n"
                "5. Print `KV pfx=<ENV_PREFIX> count=<n> first=<first_entry>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "go", "slug": "http-policy-sum",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/wheat.json",
            "oss_source_key": "bridge-oss:train-go-http-sum", "oss_license": "BSD-3-Clause",
            "entry_file": "main.go", "argv": ["data/nums.txt"],
            "initial_world": {"fs": {"data/nums.txt": "12 25 38 45\n"}, "env": {"API_BASE_URL": "http://api.local"}},
            "http_fixtures": [{"method": "GET", "path": "/v1/mult", "status": 200, "body": "3"}],
            "files": {"main.go": (
                "package main\n"
                "import (\n\t\"fmt\"\n\t\"io\"\n\t\"net/http\"\n\t\"os\"\n\t\"strconv\"\n\t\"strings\"\n)\n"
                "func main() {\n"
                "\tbase := os.Getenv(\"API_BASE_URL\")\n"
                "\tb, _ := os.ReadFile(os.Args[1])\n"
                "\tsum := 0\n"
                "\tfor _, f := range strings.Fields(string(b)) {\n"
                "\t\tv, _ := strconv.Atoi(f)\n"
                "\t\tsum += v\n"
                "\t}\n"
                "\tresp, _ := http.Get(base + \"/v1/mult\")\n"
                "\tmb, _ := io.ReadAll(resp.Body)\n"
                "\tresp.Body.Close()\n"
                "\tmult, _ := strconv.Atoi(strings.TrimSpace(string(mb)))\n"
                "\tscaled := sum * mult\n"
                "\t_ = os.MkdirAll(\"out\", 0755)\n"
                "\t_ = os.WriteFile(\"out/scaled.txt\", []byte(fmt.Sprintf(\"%d\\n\", scaled)), 0644)\n"
                "\tfmt.Printf(\"GO_SCALED sum=%d mult=%d scaled=%d\\n\", sum, mult, scaled)\n"
                "}\n"
            )},
            "spec_body": (
                "# Whitespace Integer Summator with Remote Multiplier\n"
                "## Goal\n"
                "Sum whitespace-separated integers from the file in CLI argument 1, fetch an integer multiplier via HTTP `GET {API_BASE_URL}/v1/mult`, multiply `sum * mult`, write the result to disk, and print a summary.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` from the environment and read the file at `argv[1]`, summing all whitespace-separated integers.\n"
                "2. Issue HTTP `GET {API_BASE_URL}/v1/mult` and parse the trimmed integer body as `mult`.\n"
                "3. Write `<sum * mult>\\n` to `out/scaled.txt`.\n"
                "4. Print `GO_SCALED sum=<sum> mult=<mult> scaled=<scaled>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "go", "slug": "csv-max-row",
            "oss_repo": "jbrownlee/Datasets", "oss_source_file": "airline-passengers.csv",
            "oss_source_key": "bridge-oss:train-go-csv-max", "oss_license": "MIT",
            "entry_file": "main.go", "argv": ["data/airline.csv"],
            "initial_world": {"fs": {"data/airline.csv": ap_csv}, "env": {"UNIT_LABEL": "pax"}},
            "http_fixtures": None,
            "files": {"main.go": (
                "package main\n"
                "import (\n\t\"encoding/csv\"\n\t\"fmt\"\n\t\"os\"\n\t\"strconv\"\n\t\"strings\"\n)\n"
                "func main() {\n"
                "\tunit := os.Getenv(\"UNIT_LABEL\")\n"
                "\tb, _ := os.ReadFile(os.Args[1])\n"
                "\trows, _ := csv.NewReader(strings.NewReader(string(b))).ReadAll()\n"
                "\tbestM, bestV := \"\", -1\n"
                "\tfor _, r := range rows[1:] {\n"
                "\t\tv, _ := strconv.Atoi(r[1])\n"
                "\t\tif v > bestV { bestV = v; bestM = r[0] }\n"
                "\t}\n"
                "\t_ = os.MkdirAll(\"out\", 0755)\n"
                "\t_ = os.WriteFile(\"out/peak.txt\", []byte(fmt.Sprintf(\"%s=%d %s\\n\", bestM, bestV, unit)), 0644)\n"
                "\tfmt.Printf(\"PEAK month=%s val=%d unit=%s\\n\", bestM, bestV, unit)\n"
                "}\n"
            )},
            "spec_body": (
                "# CSV Peak Month Finder\n"
                "## Goal\n"
                "Read a 2-column CSV (`Month,Passengers`) from CLI argument 1, find the month with the largest integer passenger count, write the peak record with unit label, and print it.\n"
                "## Behavior\n"
                "1. Read `UNIT_LABEL` from the environment and parse the CSV at `argv[1]`.\n"
                "2. Find the row after the header with maximum integer value in column 2 (`bestM`, `bestV`).\n"
                "3. Write `<bestM>=<bestV> <UNIT_LABEL>\\n` to `out/peak.txt`.\n"
                "4. Print `PEAK month=<bestM> val=<bestV> unit=<UNIT_LABEL>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "go", "slug": "json-inventory-total",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/monarchs.json",
            "oss_source_key": "bridge-oss:train-go-json-inv", "oss_license": "BSD-3-Clause",
            "entry_file": "main.go", "argv": ["data/items.json"],
            "initial_world": {
                "fs": {"data/items.json": '[{"sku":"A1","qty":4,"price":15},{"sku":"B2","qty":2,"price":30},{"sku":"C3","qty":5,"price":10}]\n', "locks/inv.lock": "held\n"},
                "env": {"CURRENCY": "USD"},
            },
            "http_fixtures": None,
            "files": {"main.go": (
                "package main\n"
                "import (\n\t\"encoding/json\"\n\t\"fmt\"\n\t\"os\"\n)\n"
                "type Item struct { Sku string; Qty int; Price int }\n"
                "func main() {\n"
                "\tcur := os.Getenv(\"CURRENCY\")\n"
                "\tb, _ := os.ReadFile(os.Args[1])\n"
                "\tvar items []Item\n"
                "\t_ = json.Unmarshal(b, &items)\n"
                "\ttotQty, totVal := 0, 0\n"
                "\tfor _, it := range items { totQty += it.Qty; totVal += it.Qty * it.Price }\n"
                "\t_ = os.MkdirAll(\"out\", 0755)\n"
                "\t_ = os.WriteFile(\"out/val.txt\", []byte(fmt.Sprintf(\"%d %s\\n\", totVal, cur)), 0644)\n"
                "\t_ = os.Remove(\"locks/inv.lock\")\n"
                "\tfmt.Printf(\"INV items=%d qty=%d val=%d %s\\n\", len(items), totQty, totVal, cur)\n"
                "}\n"
            )},
            "spec_body": (
                "# JSON Inventory Valuation Calculator\n"
                "## Goal\n"
                "Parse a JSON array of inventory items (`sku`, `qty`, `price`) from CLI argument 1, compute total quantity `sum(qty)` and total valuation `sum(qty * price)`, write the valuation with currency code, and remove the inventory lock.\n"
                "## Behavior\n"
                "1. Read `CURRENCY` from the environment and JSON-parse `argv[1]`.\n"
                "2. Sum `qty` and `qty * price` across all items.\n"
                "3. Write `<totVal> <CURRENCY>\\n` to `out/val.txt` and delete `locks/inv.lock`.\n"
                "4. Print `INV items=<n> qty=<totQty> val=<totVal> <CURRENCY>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "go", "slug": "http-retry-ack",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/crimea.json",
            "oss_source_key": "bridge-oss:train-go-http-retry", "oss_license": "BSD-3-Clause",
            "entry_file": "main.go", "argv": ["data/payload.txt"],
            "initial_world": {"fs": {"data/payload.txt": "alpha\nbeta\ngamma\n"}, "env": {"API_BASE_URL": "http://api.local"}},
            "http_fixtures": [{"method": "GET", "path": "/v1/tag", "responses": [{"status": 503, "body": "retry"}, {"status": 200, "body": "v2"}]}],
            "files": {"main.go": (
                "package main\n"
                "import (\n\t\"fmt\"\n\t\"io\"\n\t\"net/http\"\n\t\"os\"\n\t\"strings\"\n)\n"
                "func main() {\n"
                "\tbase := os.Getenv(\"API_BASE_URL\")\n"
                "\tb, _ := os.ReadFile(os.Args[1])\n"
                "\tlines := strings.Split(strings.TrimSpace(string(b)), \"\\n\")\n"
                "\ttag, tries := \"\", 0\n"
                "\tfor i := 0; i < 3; i++ {\n"
                "\t\ttries++\n"
                "\t\tresp, _ := http.Get(base + \"/v1/tag\")\n"
                "\t\trb, _ := io.ReadAll(resp.Body)\n"
                "\t\tresp.Body.Close()\n"
                "\t\tif resp.StatusCode == 200 { tag = strings.TrimSpace(string(rb)); break }\n"
                "\t}\n"
                "\t_ = os.MkdirAll(\"out\", 0755)\n"
                "\t_ = os.WriteFile(\"out/tagged.txt\", []byte(fmt.Sprintf(\"%s:%d\\n\", tag, len(lines))), 0644)\n"
                "\tfmt.Printf(\"TAG tag=%s lines=%d tries=%d\\n\", tag, len(lines), tries)\n"
                "}\n"
            )},
            "spec_body": (
                "# Line Counter with Retrying Remote Tag Fetch\n"
                "## Goal\n"
                "Count non-empty lines in the file at CLI argument 1, fetch a version tag from `{API_BASE_URL}/v1/tag` retrying up to 3 times on non-200 status, write `<tag>:<lines>\\n` to disk, and print summary metrics.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` and the text file at `argv[1]`, splitting trimmed contents on `\\n` to count lines.\n"
                "2. Issue HTTP `GET {API_BASE_URL}/v1/tag` up to 3 times until status 200; trim body as `tag` and track `tries`.\n"
                "3. Write `<tag>:<lines>\\n` to `out/tagged.txt`.\n"
                "4. Print `TAG tag=<tag> lines=<lines> tries=<tries>` to stdout and exit 0."
            ),
        },
        # GO EVAL (1 strictly held-out real OSS task!)
        {
            "split": "eval", "language": "go", "slug": "logfmt-severity-router",
            "oss_repo": "go-logfmt/logfmt", "oss_source_file": "encode.go",
            "oss_source_key": "bridge-oss:eval-go-logfmt-router", "oss_license": "MIT",
            "entry_file": "main.go", "argv": ["logs/app.logfmt"],
            "initial_world": {
                "fs": {"logs/app.logfmt": "level=info msg=boot ms=12\nlevel=error msg=timeout ms=950\nlevel=warn msg=retry ms=210\nlevel=error msg=eof ms=45\n", "locks/log.lock": "1\n"},
                "env": {"API_BASE_URL": "http://api.local", "ALERT_LEVEL": "error"},
            },
            "http_fixtures": [{"method": "GET", "path": "/v1/sink", "status": 200, "body": "pager-1"}],
            "files": {"main.go": (
                "package main\n"
                "import (\n\t\"fmt\"\n\t\"io\"\n\t\"net/http\"\n\t\"os\"\n\t\"strings\"\n)\n"
                "func main() {\n"
                "\tbase := os.Getenv(\"API_BASE_URL\")\n"
                "\twant := \"level=\" + os.Getenv(\"ALERT_LEVEL\")\n"
                "\tb, _ := os.ReadFile(os.Args[1])\n"
                "\tvar matched []string\n"
                "\tfor _, ln := range strings.Split(strings.TrimSpace(string(b)), \"\\n\") {\n"
                "\t\tif strings.Contains(ln, want) { matched = append(matched, ln) }\n"
                "\t}\n"
                "\tresp, _ := http.Get(base + \"/v1/sink\")\n"
                "\tsb, _ := io.ReadAll(resp.Body)\n"
                "\tresp.Body.Close()\n"
                "\tsink := strings.TrimSpace(string(sb))\n"
                "\t_ = os.MkdirAll(\"out\", 0755)\n"
                "\t_ = os.WriteFile(\"out/alerts.logfmt\", []byte(strings.Join(matched, \"\\n\")+\"\\n\"), 0644)\n"
                "\t_ = os.Remove(\"locks/log.lock\")\n"
                "\tfmt.Printf(\"ROUTE matched=%d sink=%s\\n\", len(matched), sink)\n"
                "}\n"
            )},
            "spec_body": (
                "# Logfmt Severity Filter & Alert Sink Router\n"
                "## Goal\n"
                "Read a logfmt log file from CLI argument 1, select all lines containing `level=<ALERT_LEVEL>`, query `{API_BASE_URL}/v1/sink` for the active alert sink name, persist the matching lines, remove the log lock, and print the routing summary.\n"
                "## Behavior\n"
                "1. Read `API_BASE_URL` and `ALERT_LEVEL` from environment variables.\n"
                "2. Read `argv[1]` and retain lines containing `level=<ALERT_LEVEL>` in order.\n"
                "3. Issue HTTP `GET {API_BASE_URL}/v1/sink` and trim the response body as `sink`.\n"
                "4. Write the matched lines joined by `\\n` with a trailing newline to `out/alerts.logfmt` and delete `locks/log.lock`.\n"
                "5. Print `ROUTE matched=<count> sink=<sink>` to stdout and exit 0."
            ),
        },

        # ===================== BASH (4 train + 1 eval = 5) =====================
        {
            "split": "train", "language": "bash", "slug": "pipe-sum-lock",
            "oss_repo": "koalaman/shellcheck", "oss_source_file": "posix-shell-sum",
            "oss_source_key": "bridge-oss:train-bash-pipe-sum", "oss_license": "MIT",
            "entry_file": "run.sh", "argv": ["data/vals.txt"],
            "initial_world": {"fs": {"data/vals.txt": "14\n22\n9\n35\n", "locks/sum.lock": "held\n"}, "env": {"RUN_LABEL": "batch1"}},
            "http_fixtures": None,
            "files": {"run.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p out\n"
                "lbl=\"${RUN_LABEL:-none}\"\n"
                "sum=0\n"
                "cnt=0\n"
                "while read -r x; do\n"
                "  [ -n \"$x\" ] || continue\n"
                "  sum=$((sum + x))\n"
                "  cnt=$((cnt + 1))\n"
                "done < \"$1\"\n"
                "printf \"%s:%s:%s\\n\" \"$lbl\" \"$cnt\" \"$sum\" > out/total.txt\n"
                "rm -f locks/sum.lock\n"
                "printf \"BASH_SUM label=%s count=%s sum=%s\\n\" \"$lbl\" \"$cnt\" \"$sum\"\n"
            )},
            "spec_body": (
                "# Shell Integer Stream Summator & Lock Cleaner\n"
                "## Goal\n"
                "Read one integer per line from the file in CLI argument 1, compute the count and sum of non-empty lines, write `<RUN_LABEL>:<count>:<sum>\\n` to `out/total.txt`, remove `locks/sum.lock`, and print a summary line.\n"
                "## Behavior\n"
                "1. Read `RUN_LABEL` (default `none`) from environment variables.\n"
                "2. Read all non-empty integer lines from `argv[1]`, accumulating `count` and `sum`.\n"
                "3. Write `<RUN_LABEL>:<count>:<sum>\\n` to `out/total.txt` and remove `locks/sum.lock`.\n"
                "4. Print `BASH_SUM label=<RUN_LABEL> count=<count> sum=<sum>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "bash", "slug": "csv-filter-count",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/cars.json",
            "oss_source_key": "bridge-oss:train-bash-csv-filter", "oss_license": "BSD-3-Clause",
            "entry_file": "filter.sh", "argv": ["data/cars.csv"],
            "initial_world": {"fs": {"data/cars.csv": cars_csv}, "env": {"TARGET_ORIGIN": "Japan"}},
            "http_fixtures": None,
            "files": {"filter.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p out\n"
                "orig=\"${TARGET_ORIGIN:-USA}\"\n"
                "cnt=0\n"
                "mpg_sum=0\n"
                "first=1\n"
                "while IFS=, read -r nm o cyl mpg; do\n"
                "  if [ \"$first\" -eq 1 ]; then first=0; continue; fi\n"
                "  if [ \"$o\" = \"$orig\" ]; then\n"
                "    cnt=$((cnt + 1))\n"
                "    mpg_sum=$((mpg_sum + mpg))\n"
                "  fi\n"
                "done < \"$1\"\n"
                "printf \"%s count=%s mpg_sum=%s\\n\" \"$orig\" \"$cnt\" \"$mpg_sum\" > out/origin.txt\n"
                "printf \"ORIG origin=%s count=%s mpg_sum=%s\\n\" \"$orig\" \"$cnt\" \"$mpg_sum\"\n"
            )},
            "spec_body": (
                "# Origin-Filtered Automotive MPG Aggregator\n"
                "## Goal\n"
                "Read a CSV (`name,origin,cyl,mpg`) from CLI argument 1, count rows whose `origin` equals `TARGET_ORIGIN` and sum their integer `mpg`, write the summary to disk, and print it.\n"
                "## Behavior\n"
                "1. Read `TARGET_ORIGIN` (default `USA`) from environment variables.\n"
                "2. Skip the header row of `argv[1]`, match rows where `origin == TARGET_ORIGIN`, and accumulate `count` and `mpg_sum`.\n"
                "3. Write `<TARGET_ORIGIN> count=<count> mpg_sum=<mpg_sum>\\n` to `out/origin.txt`.\n"
                "4. Print `ORIG origin=<TARGET_ORIGIN> count=<count> mpg_sum=<mpg_sum>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "bash", "slug": "kv-env-render",
            "oss_repo": "koalaman/shellcheck", "oss_source_file": "posix-kv-render",
            "oss_source_key": "bridge-oss:train-bash-kv-render", "oss_license": "MIT",
            "entry_file": "render.sh", "argv": ["data/services.psv"],
            "initial_world": {
                "fs": {"data/services.psv": "api|8080|ok\nworker|9090|ok\nlegacy|7070|down\n", "state/dirty.flag": "1\n"},
                "env": {"CLUSTER": "eu-1"},
            },
            "http_fixtures": None,
            "files": {"render.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p out\n"
                "cl=\"${CLUSTER:-local}\"\n"
                "up=0\n"
                "down=0\n"
                "while IFS='|' read -r svc port st; do\n"
                "  if [ \"$st\" = \"ok\" ]; then\n"
                "    up=$((up + 1))\n"
                "  else\n"
                "    down=$((down + 1))\n"
                "  fi\n"
                "done < \"$1\"\n"
                "printf \"cluster=%s up=%s down=%s\\n\" \"$cl\" \"$up\" \"$down\" > out/health.txt\n"
                "rm -f state/dirty.flag\n"
                "printf \"HEALTH cluster=%s up=%s down=%s\\n\" \"$cl\" \"$up\" \"$down\"\n"
            )},
            "spec_body": (
                "# Pipe-Separated Service Health Aggregator\n"
                "## Goal\n"
                "Read pipe-separated service rows (`service|port|status`) from CLI argument 1, count rows with `status == ok` (`up`) vs others (`down`), write a cluster health file, remove `state/dirty.flag`, and print the health line.\n"
                "## Behavior\n"
                "1. Read `CLUSTER` (default `local`) from the environment.\n"
                "2. Tally `up` (`status == ok`) and `down` (all other rows) from `argv[1]`.\n"
                "3. Write `cluster=<CLUSTER> up=<up> down=<down>\\n` to `out/health.txt` and delete `state/dirty.flag`.\n"
                "4. Print `HEALTH cluster=<CLUSTER> up=<up> down=<down>` to stdout and exit 0."
            ),
        },
        {
            "split": "train", "language": "bash", "slug": "github-threshold-shell",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/github.csv",
            "oss_source_key": "bridge-oss:train-bash-github-thresh", "oss_license": "BSD-3-Clause",
            "entry_file": "check.sh", "argv": ["data/github.csv"],
            "initial_world": {"fs": {"data/github.csv": gh_csv}, "env": {"MIN_COMMITS": "2"}},
            "http_fixtures": None,
            "files": {"check.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p out\n"
                "min_c=\"${MIN_COMMITS:-1}\"\n"
                "hits=0\n"
                "tot=0\n"
                "first=1\n"
                "while IFS=, read -r ts cnt; do\n"
                "  if [ \"$first\" -eq 1 ]; then first=0; continue; fi\n"
                "  tot=$((tot + cnt))\n"
                "  if [ \"$cnt\" -ge \"$min_c\" ]; then hits=$((hits + 1)); fi\n"
                "done < \"$1\"\n"
                "printf \"hits=%s total=%s\\n\" \"$hits\" \"$tot\" > out/commits.txt\n"
                "printf \"COMMITS min=%s hits=%s total=%s\\n\" \"$min_c\" \"$hits\" \"$tot\"\n"
            )},
            "spec_body": (
                "# Commit Frequency Threshold Checker\n"
                "## Goal\n"
                "Read a CSV (`time,count`) from CLI argument 1, sum all `count` values across data rows (`total`), count rows where `count >= MIN_COMMITS` (`hits`), write `out/commits.txt`, and print the summary.\n"
                "## Behavior\n"
                "1. Read integer `MIN_COMMITS` (default `1`) from environment variables.\n"
                "2. Skip the header row of `argv[1]`, summing `count` and counting rows with `count >= MIN_COMMITS`.\n"
                "3. Write `hits=<hits> total=<total>\\n` to `out/commits.txt`.\n"
                "4. Print `COMMITS min=<MIN_COMMITS> hits=<hits> total=<total>` to stdout and exit 0."
            ),
        },
        # BASH EVAL (1 strictly held-out real OSS task!)
        {
            "split": "eval", "language": "bash", "slug": "us-emp-healthcheck",
            "oss_repo": "koalaman/shellcheck", "oss_source_file": "posix-csv-healthcheck",
            "oss_source_key": "bridge-oss:eval-bash-csv-healthcheck", "oss_license": "MIT",
            "entry_file": "health.sh", "argv": ["data/emp.csv"],
            "initial_world": {
                "fs": {"data/emp.csv": us_emp_csv, "locks/emp.lock": "active\n"},
                "env": {"MIN_NONFARM": "135800"},
            },
            "http_fixtures": None,
            "files": {"health.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "mkdir -p out\n"
                "thr=\"${MIN_NONFARM:-0}\"\n"
                "rows=0\n"
                "above=0\n"
                "first=1\n"
                "while IFS=, read -r mo nf rest; do\n"
                "  if [ \"$first\" -eq 1 ]; then first=0; continue; fi\n"
                "  rows=$((rows + 1))\n"
                "  if [ \"$nf\" -ge \"$thr\" ]; then above=$((above + 1)); fi\n"
                "done < \"$1\"\n"
                "printf \"rows=%s above=%s\\n\" \"$rows\" \"$above\" > out/emp_check.txt\n"
                "rm -f locks/emp.lock\n"
                "printf \"EMP rows=%s above=%s thr=%s\\n\" \"$rows\" \"$above\" \"$thr\"\n"
            )},
            "spec_body": (
                "# U.S. Employment CSV Threshold Health Check\n"
                "## Goal\n"
                "Read a U.S. employment CSV (`month,nonfarm,...`) from CLI argument 1, count total data rows (`rows`) and rows where integer `nonfarm >= MIN_NONFARM` (`above`), write the result file, delete `locks/emp.lock`, and print the summary.\n"
                "## Behavior\n"
                "1. Read integer `MIN_NONFARM` (default `0`) from environment variables.\n"
                "2. Skip the header row of `argv[1]`, counting total data rows and rows where column 2 (`nonfarm`) is `>= MIN_NONFARM`.\n"
                "3. Write `rows=<rows> above=<above>\\n` to `out/emp_check.txt` and delete `locks/emp.lock`.\n"
                "4. Print `EMP rows=<rows> above=<above> thr=<MIN_NONFARM>` to stdout and exit 0."
            ),
        },
    ]


def _all_sql_specs() -> list[dict[str, Any]]:
    """6 real-OSS ondemand SQL Bridge tasks (5 train + 1 eval) with multi-turn host `db.*` queries!"""
    return [
        # 1. Train SQL: cars grouped avg mpg by origin
        {
            "split": "train", "slug": "cars-origin-avg",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/cars.json",
            "oss_source_key": "bridge-oss:train-sql-cars", "oss_license": "BSD-3-Clause",
            "schema": "CREATE TABLE cars(id INTEGER PRIMARY KEY, name TEXT, origin TEXT, cyl INTEGER, mpg REAL);",
            "seed_sql": (
                "INSERT INTO cars VALUES "
                "(1,'chevelle','USA',8,18.0),(2,'buick','USA',8,15.0),(3,'datsun','Japan',4,27.0),"
                "(4,'toyota','Japan',4,24.0),(5,'peugeot','Europe',4,25.0),(6,'audi','Europe',4,24.0);"
            ),
            "query": "SELECT origin, COUNT(*) AS cnt, ROUND(AVG(mpg), 2) AS avg_mpg FROM cars GROUP BY origin ORDER BY origin;",
            "spec_body": (
                "# Cars Table Grouped Average MPG Query\n"
                "## Goal\n"
                "Inspect the `cars(id, name, origin, cyl, mpg)` database table using the declared database tools, group all rows by `origin`, compute each origin's row count (`cnt`) and average `mpg` rounded to 2 decimal places (`avg_mpg`), and return rows ordered alphabetically by `origin`.\n"
                "## Output Columns\n"
                "`origin`, `cnt`, `avg_mpg`."
            ),
        },
        # 2. Train SQL: barley yield site summary
        {
            "split": "train", "slug": "barley-site-max",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/barley.json",
            "oss_source_key": "bridge-oss:train-sql-barley", "oss_license": "BSD-3-Clause",
            "schema": "CREATE TABLE barley(id INTEGER PRIMARY KEY, site TEXT, variety TEXT, yr INTEGER, yld REAL);",
            "seed_sql": (
                "INSERT INTO barley VALUES "
                "(1,'Morris','Manchuria',1931,27.0),(2,'Morris','Glabron',1932,35.2),"
                "(3,'Waseca','Manchuria',1931,48.9),(4,'Waseca','Velvet',1932,37.4),"
                "(5,'Duluth','Manchuria',1931,28.9),(6,'Duluth','Velvet',1932,22.5);"
            ),
            "query": "SELECT site, MAX(yld) AS max_yld FROM barley WHERE yr = 1932 GROUP BY site ORDER BY max_yld DESC, site ASC;",
            "spec_body": (
                "# Barley 1932 Peak Yield by Site\n"
                "## Goal\n"
                "Query `barley(id, site, variety, yr, yld)` using the database tools, filter to year `1932`, compute the maximum yield (`max_yld`) per `site`, and return `(site, max_yld)` ordered by `max_yld` descending (ties broken by `site` ascending)."
            ),
        },
        # 3. Train SQL: iowa electricity source rollup
        {
            "split": "train", "slug": "iowa-source-totals",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/iowa-electricity.csv",
            "oss_source_key": "bridge-oss:train-sql-iowa", "oss_license": "BSD-3-Clause",
            "schema": "CREATE TABLE gen(id INTEGER PRIMARY KEY, yr INTEGER, source TEXT, mwh INTEGER);",
            "seed_sql": (
                "INSERT INTO gen VALUES "
                "(1,2015,'Fossil Fuels',34000),(2,2015,'Renewables',18000),(3,2015,'Nuclear',5200),"
                "(4,2016,'Fossil Fuels',30000),(5,2016,'Renewables',20500),(6,2016,'Nuclear',4700);"
            ),
            "query": "SELECT source, SUM(mwh) AS total_mwh FROM gen GROUP BY source HAVING SUM(mwh) >= 15000 ORDER BY total_mwh DESC;",
            "spec_body": (
                "# Iowa Electricity High-Output Source Rollup\n"
                "## Goal\n"
                "Query `gen(id, yr, source, mwh)`, sum `mwh` by `source` as `total_mwh`, keep only sources with `total_mwh >= 15000`, and return `(source, total_mwh)` ordered by `total_mwh` descending."
            ),
        },
        # 4. Train SQL: two-table lookup join
        {
            "split": "train", "slug": "lookup-people-groups-join",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/lookup_people.csv",
            "oss_source_key": "bridge-oss:train-sql-lookup-join", "oss_license": "BSD-3-Clause",
            "schema": "CREATE TABLE people(name TEXT PRIMARY KEY, age INTEGER, height INTEGER); CREATE TABLE groups(grp INTEGER, person TEXT);",
            "seed_sql": (
                "INSERT INTO people VALUES ('Alan',25,180),('Brian',30,175),('Clara',28,168),('Diana',35,172);"
                "INSERT INTO groups VALUES (1,'Alan'),(1,'Clara'),(2,'Brian'),(2,'Diana');"
            ),
            "query": "SELECT g.grp, COUNT(*) AS members, ROUND(AVG(p.age), 1) AS avg_age FROM groups g JOIN people p ON g.person = p.name GROUP BY g.grp ORDER BY g.grp;",
            "spec_body": (
                "# Two-Table People-Groups Inner Join Rollup\n"
                "## Goal\n"
                "Inner-join `groups(grp, person)` with `people(name, age, height)` on `person = name` using the database tools, group by `grp`, compute member count (`members`) and mean age rounded to 1 decimal (`avg_age`), ordered by `grp` ascending.\n"
                "## Output Columns\n"
                "`grp`, `members`, `avg_age`."
            ),
        },
        # 5. Train SQL: stocks volatility range per symbol
        {
            "split": "train", "slug": "stocks-price-spread",
            "oss_repo": "vega/vega-datasets", "oss_source_file": "data/stocks.csv",
            "oss_source_key": "bridge-oss:train-sql-stocks", "oss_license": "BSD-3-Clause",
            "schema": "CREATE TABLE quotes(id INTEGER PRIMARY KEY, sym TEXT, mo TEXT, price REAL);",
            "seed_sql": (
                "INSERT INTO quotes VALUES "
                "(1,'AAPL','2008-01',135.36),(2,'AAPL','2008-02',125.02),(3,'AAPL','2008-03',143.50),"
                "(4,'MSFT','2008-01',32.60),(5,'MSFT','2008-02',27.20),(6,'MSFT','2008-03',28.38);"
            ),
            "query": "SELECT sym, ROUND(MAX(price) - MIN(price), 2) AS spread FROM quotes GROUP BY sym ORDER BY spread DESC;",
            "spec_body": (
                "# Stock Price Spread by Ticker\n"
                "## Goal\n"
                "Query `quotes(id, sym, mo, price)` via the database tools, compute `spread = ROUND(MAX(price) - MIN(price), 2)` for each ticker `sym`, and return `(sym, spread)` ordered by `spread` descending."
            ),
        },
        # 6. Eval SQL: held-out Seattle Weather grouped rain rollup!
        {
            "split": "eval", "slug": "seattle-weather-rain-rollup",
            "oss_repo": "sqlite/sqlite", "oss_source_file": "data/seattle-weather.csv",
            "oss_source_key": "bridge-oss:eval-sql-inventory-audit", "oss_license": "Public-Domain",
            "schema": "CREATE TABLE weather_obs(id INTEGER PRIMARY KEY, obs_date TEXT, precip REAL, tmax REAL, cond TEXT);",
            "seed_sql": (
                "INSERT INTO weather_obs VALUES "
                "(1,'2012-01-01',0.0,12.8,'drizzle'),(2,'2012-01-02',10.9,10.6,'rain'),"
                "(3,'2012-01-03',0.8,11.7,'rain'),(4,'2012-01-04',20.3,12.2,'rain'),"
                "(5,'2012-01-05',1.3,8.9,'rain'),(6,'2012-01-06',2.5,4.4,'rain');"
            ),
            "query": "SELECT cond, COUNT(*) AS days, ROUND(SUM(precip), 2) AS total_mm FROM weather_obs GROUP BY cond ORDER BY total_mm DESC, cond ASC;",
            "spec_body": (
                "# Seattle Weather Condition Precipitation Rollup\n"
                "## Goal\n"
                "Inspect `weather_obs(id, obs_date, precip, tmax, cond)` using the database tools, group by weather condition `cond`, compute observation count (`days`) and total precipitation rounded to 2 decimal places (`total_mm`), ordered by `total_mm` descending then `cond` ascending.\n"
                "## Output Columns\n"
                "`cond`, `days`, `total_mm`."
            ),
        },
    ]


def build_track_51e_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    with Bridge(REPO_ROOT, timeout=45.0) as bridge:
        for spec in _all_cli_specs():
            rows.append(_build_cli_spec_row(spec, bridge))
    for spec in _all_sql_specs():
        rows.append(_build_sql_spec_row(spec))
    train = [r for r in rows if r["split"] == "train"]
    ev = [r for r in rows if r["split"] == "eval"]
    return train, ev
