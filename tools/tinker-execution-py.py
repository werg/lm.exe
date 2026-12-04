#!/usr/bin/env python3
"""Persistent line-delimited JSONL bridge for Python execution tasks.

Matches the exact wire protocol of tools/tinker-execution.mjs:
  ops: health, export, audit, start, step, grade, close
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any
import uuid

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_py.execution import (  # noqa: E402
    TINKER_PY_EXECUTION_SCHEMA,
    audit_python_conversation,
    audit_python_supervision,
    create_python_session,
    prepare_python_task,
    readable_messages_from_python,
)
from tinker_sql.execution import (  # noqa: E402
    TINKER_SQL_EXECUTION_SCHEMA,
    audit_sql_supervision,
    create_sql_session,
    export_sql_example,
    prepare_sql_task,
)
from tinker_multilang.execution import (  # noqa: E402
    TINKER_MULTILANG_EXECUTION_SCHEMA,
    audit_multilang_conversation,
    audit_multilang_supervision,
    create_multilang_session,
    create_reactive_session,
    export_multilang_example,
    is_multilang_language,
    prepare_multilang_task,
)


def _reactive_task(task):
    if isinstance(task,dict):
        inner = task.get("task", task)
        if isinstance(inner,dict) and inner.get("worldMode")=="reactive":
            return inner
    return None


def _export_reactive(task):
    from tinker_multilang.reactive import verified_messages
    inner = _reactive_task(task)
    entry = inner.get("entryFile") or inner.get("visibleWorld",{}).get("entry") or next(iter(inner["files"]))
    messages = verified_messages(inner,entry)
    return {**(task if "task" in task else {}), "id":inner["id"], "task":inner,
            "language":inner["language"], "messages":messages, "schema":"reactive-execution/1"}


def _is_sql_task(task: Any) -> bool:
    if not isinstance(task, dict):
        return False
    inner = task.get("task") if isinstance(task.get("task"), dict) else task
    return inner.get("language") == "sql"

MAX_PREPARED_CACHE = 4096
MAX_LIVE_SESSIONS = 128
MAX_REQUEST_BYTES = 64 * 1024 * 1024

_sessions: dict[str, Any] = {}
_prepared_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _key_of(value: Any) -> str:
    return hashlib.sha256(_json_compact(value).encode("utf-8")).hexdigest()


def _cache_prepared(input_key: str, prepared: dict[str, Any]) -> dict[str, Any]:
    lightweight = {k: v for k, v in prepared.items() if k != "traceTurns"}
    _prepared_cache[input_key] = lightweight
    _prepared_cache[_key_of(prepared["task"])] = lightweight
    while len(_prepared_cache) > MAX_PREPARED_CACHE * 2:
        _prepared_cache.popitem(last=False)
    return lightweight


def _task_language(task: Any) -> str:
    if not isinstance(task, dict):
        return "py"
    inner = task.get("task") if isinstance(task.get("task"), dict) else task
    lang = inner.get("language") or task.get("language")
    return str(lang) if isinstance(lang, str) and lang else "py"


def _prepare_for_session(task: dict[str, Any]) -> dict[str, Any]:
    key = _key_of(task)
    cached = _prepared_cache.get(key)
    if cached is not None:
        return cached
    if _is_sql_task(task):
        inner = task.get("task") if isinstance(task.get("task"), dict) else task
        prepared = prepare_sql_task(inner, trace_format="actions-only")
    elif is_multilang_language(_task_language(task)):
        prepared = prepare_multilang_task(task, trace_format="actions-only", verify_native=False)
    else:
        prepared = prepare_python_task(task, trace_format="actions-only")
    return _cache_prepared(key, prepared)


def _get_session(session_id: Any) -> Any:
    live = _sessions.get(session_id)
    if live is None:
        raise TypeError("Unknown execution session")
    return live


def dispatch(request: dict[str, Any]) -> Any:
    op = request.get("op")
    if op == "health":
        lang = request.get("language")
        if lang == "sql":
            import sqlite3

            return {
                "schema": TINKER_SQL_EXECUTION_SCHEMA,
                "python": platform.python_version(),
                "sqlite": sqlite3.sqlite_version,
            }
        if is_multilang_language(lang):
            from tinker_multilang.execution import MULTILANG_LANGUAGES

            return {
                "schema": TINKER_MULTILANG_EXECUTION_SCHEMA,
                "language": lang,
                "languages": list(MULTILANG_LANGUAGES),
                "python": platform.python_version(),
            }
        from tinker_multilang.execution import MULTILANG_LANGUAGES

        return {
            "schema": TINKER_PY_EXECUTION_SCHEMA,
            "languages": ["py", "sql", *MULTILANG_LANGUAGES],
            "python": platform.python_version(),
        }

    if op == "export":
        trace_format = request.get("traceFormat") or "compact"
        reasoning_channel = request.get("reasoningChannel") or "thinking"
        batch_parallel_reads = bool(request.get("batchParallelReads", False))
        max_batch_size = int(request.get("maxBatchSize", 6))
        task = request.get("task")
        if _reactive_task(task):
            return _export_reactive(task)
        if _is_sql_task(task):
            inner = task.get("task") if isinstance(task.get("task"), dict) else task
            exported = export_sql_example(
                inner,
                trace_format=trace_format,
                reasoning_channel=reasoning_channel,
            )
            return exported
        key = _key_of(task)
        if is_multilang_language(_task_language(task)):
            exported = export_multilang_example(
                task,
                trace_format=trace_format,
                reasoning_channel=reasoning_channel,
            )
            prepared_cached = prepare_multilang_task(exported["task"], trace_format="actions-only", verify_native=False)
            _cache_prepared(key, prepared_cached)
            return exported
        prepared = prepare_python_task(task, trace_format=trace_format)
        _cache_prepared(key, prepared)
        messages = readable_messages_from_python(
            prepared,
            trace_format=trace_format,
            reasoning_channel=reasoning_channel,
            batch_parallel_reads=batch_parallel_reads,
            max_batch_size=max_batch_size,
        )
        trace_audit = audit_python_conversation(
            prepared,
            messages,
            trace_format=trace_format,
            reasoning_channel=reasoning_channel,
            batch_parallel_reads=batch_parallel_reads,
            max_batch_size=max_batch_size,
        )
        meta: dict[str, Any] = dict(task.get("metadata") or {})
        if task.get("features") is not None:
            meta["features"] = list(task["features"])
        if task.get("tier") is not None:
            meta["tier"] = task["tier"]
        meta.update({
            "sourceVerified": True,
            "teacher": "native-python-reference",
            "traceFormat": trace_format,
            "reasoningChannel": reasoning_channel,
            "traceAudit": trace_audit,
            "traceRenderer": "sys-settrace-causal-compact",
            "externalObservationsTrainable": False,
            "runtimeIdentifiersInTargets": False,
            "externalCalls": len(prepared["fixture"]["calls"]),
            "profile": "sequential-data-execution",
            "exceptionProfile": "declared-error/name-message/1",
            "optimizerSteps": 0,
        })
        if batch_parallel_reads:
            meta["batchParallelReads"] = True
            meta["maxBatchSize"] = max_batch_size
        return {
            "schema": TINKER_PY_EXECUTION_SCHEMA,
            "id": prepared["id"],
            "family": prepared["family"],
            "sourceHash": prepared["sourceHash"],
            "task": prepared["task"],
            "messages": messages,
            "metadata": meta,
        }

    if op == "audit":
        tasks = request.get("tasks") or []
        opts = request.get("options") or {}
        if not tasks:
            return audit_python_supervision([], opts)
        reactive_tasks = [t for t in tasks if _reactive_task(t)]
        regular = [t for t in tasks if not _reactive_task(t)]
        sql_tasks = [t for t in regular if _is_sql_task(t)]
        ml_tasks = [t for t in regular if not _is_sql_task(t) and is_multilang_language(_task_language(t))]
        py_tasks = [t for t in regular if not _is_sql_task(t) and not is_multilang_language(_task_language(t))]
        results: list[dict[str, Any]] = []
        if reactive_tasks:
            audits = []
            for t in reactive_tasks:
                try:
                    row = _export_reactive(t)
                    audits.append({"id":row["id"],"success":True})
                except (ValueError,TypeError,KeyError) as exc:
                    audits.append({"id":_reactive_task(t).get("id"),"success":False,"error":str(exc)})
            ok = all(a["success"] for a in audits)
            results.append({"valid":ok,"success":ok,"allReplayed":ok,"rows":audits,
                            "inputTasks":len(audits),"sampleTasks":len(audits),"causalPairs":[]})
        if py_tasks:
            results.append(audit_python_supervision(py_tasks, opts))
        if sql_tasks:
            results.append(audit_sql_supervision(sql_tasks, opts))
        if ml_tasks:
            results.append(audit_multilang_supervision(ml_tasks, opts))
        if len(results) == 1:
            return results[0]
        combined_rows: list[Any] = []
        combined_pairs: list[Any] = []
        for res in results:
            combined_rows.extend(res.get("rows", []))
            combined_pairs.extend(res.get("causalPairs", []))
        return {
            **results[0],
            "valid": all(bool(r.get("valid")) for r in results),
            "success": all(bool(r.get("success")) for r in results),
            "allReplayed": all(bool(r.get("allReplayed")) for r in results),
            "inputTasks": len(tasks),
            "sampleTasks": sum(r.get("sampleTasks", 0) for r in results),
            "rows": combined_rows,
            "causalPairs": combined_pairs,
        }

    if op == "start":
        if len(_sessions) >= MAX_LIVE_SESSIONS:
            raise RuntimeError("Too many live execution sessions")
        task = request.get("task")
        inner = task.get("task", task)
        if inner.get("worldMode") == "reactive":
            live = create_reactive_session(inner)
            session_id = str(uuid.uuid4())
            _sessions[session_id] = live
            return {"sessionId": session_id, "messages": live.messages}
        prepared = _prepare_for_session(task)
        if _is_sql_task(task):
            live = create_sql_session(prepared)
        elif is_multilang_language(_task_language(task)):
            live = create_multilang_session(prepared)
        else:
            live = create_python_session(prepared)
        session_id = str(uuid.uuid4())
        _sessions[session_id] = live
        return {"sessionId": session_id, "messages": live.messages}

    if op == "step":
        return _get_session(request.get("sessionId")).step(
            request.get("action"),
            request.get("generatedTokens"),
        )

    if op == "grade":
        return _get_session(request.get("sessionId")).grade(request.get("totalGeneratedTokens"))

    if op == "close":
        session_id = request.get("sessionId")
        live = _sessions.pop(session_id, None)
        if live is not None:
            live.close()
        return {"closed": live is not None}

    raise TypeError("Unknown execution worker operation")


def main() -> int:
    for line in sys.stdin:
        if not line.strip():
            continue
        req: Any = None
        try:
            if len(line.encode("utf-8")) > MAX_REQUEST_BYTES:
                raise ValueError("Worker request exceeds size limit")
            req = json.loads(line)
            if not isinstance(req, dict):
                raise TypeError("Worker request must be an object")
            result = dispatch(req)
            sys.stdout.write(_json_compact({"id": req.get("id"), "ok": True, "result": result}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            req_id = req.get("id") if isinstance(req, dict) else None
            sys.stdout.write(
                _json_compact({
                    "id": req_id,
                    "ok": False,
                    "error": {"name": type(exc).__name__, "message": str(exc)},
                })
                + "\n"
            )
            sys.stdout.flush()

    for live in list(_sessions.values()):
        live.close()
    _sessions.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
