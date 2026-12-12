"""Track 10A — 14 Nested Multi-Subagent `coro.*` Pipelines over Live SQLite + FS + HTTP + Browser DOM + `proc.exec`
(10 train / 4 dev -> `bridge_train.jsonl`, `bridge_dev.jsonl`).

Directly exercises our upgraded `CoroutineHost` (`training/tinker_multilang/coro_host.py`):
  - Nested 3-level `coro.spawn` with `parentId` + `kbFamily` (verified `depth=0 -> 1 -> 2`)
  - Multi-level `coro.fork` with ancestor-chain script resolution & causal DAG commutativity
  - `coro.resume`, `coro.yield`, `coro.list` (active/all/role filters), `coro.close`
  - Live `context.handover` compaction across multi-phase nested subagent pipelines
  - Coupled with live `ReactiveSession` subsystems: SQLite (`db.exec`/`db.query`), POSIX & binary FS
    (`fs.readText`/`fs.writeText`/`fs.readBytes` + real `wat2wasm`/`wasm-strip` WASM), HTTP with
    transient fault injection (`503 -> 200`), Browser DOM/Worker/Storage, and sandboxed `proc.exec`.

14 Unique Permissive Real OSS Repositories (10 train / 4 dev):
  10A-01 (train, Rust):       `tokio-rs/tracing`                    — 3-level span-tree coro + SQLite + FS + coro.list
  10A-02 (train, Go):         `benbjohnson/bolt`                    — 3-level batch-tx coro + proc.exec + FS + yield + handover
  10A-03 (train, Go):         `gofiber/fiber`                       — 3-level gateway coro + HTTP 503 retry + SQLite + FS + coro.list
  10A-04 (train, TypeScript): `vercel/swr`                          — 3-level cache-revalidator coro + Browser DOM + Worker + Storage + handover
  10A-05 (train, Python):     `encode/databases`                    — 3-level async-pool coro + SQLite txn + proc.exec + FS + coro.list
  10A-06 (train, WASM/C):     `mruby/mruby`                         — 3-level VM coro + stripped WASM binary FS + proc.exec + coro.list
  10A-07 (train, Go):         `labstack/echo`                       — 3-level webhook-router coro + HTTP 503 retry + yield + FS + handover
  10A-08 (train, TypeScript): `TanStack/query`                      — 3-level query-client coro + Browser DOM + HTTP + Storage + coro.list
  10A-09 (train, Rust):       `rayon-rs/rayon`                      — 3-level work-stealing coro + SQLite + dual-level fork + FS + coro.list
  10A-10 (train, Python):     `celery/kombu`                        — 3-level broker-consumer coro + proc.exec + HTTP + FS + yield + handover
  10A-11 (dev,   Rust):       `actix/actix`                         — 3-level actor-arbiter coro + SQLite + proc.exec + coro.list + handover
  10A-12 (dev,   TypeScript): `taskforcesh/bullmq`                  — 3-level queue-flow coro + Browser DOM + Worker + Storage + coro.list
  10A-13 (dev,   Go):         `temporalio/sdk-go`                   — 3-level workflow-activity coro + HTTP 503 retry + SQLite + proc.exec + handover
  10A-14 (dev,   WASM/C):     `bytecodealliance/wasm-micro-runtime` — 3-level WAMR module coro + stripped WASM binary FS + SQLite + coro.list + handover
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage10_wave10_common import (
    LINEAGE,
    TRACK10A_NAME,
    clone_strict_oss_repo_w10,
    collect_text_snippets,
    compile_and_strip_wat,
    normalize_repo_url,
    rss_mib,
    slug_id,
)
from tinker_multilang.causal_dag import grade_causal_effect_trace
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages


def _tool_call_msg(call_id: str, name: str, arg: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"arguments": [arg]}),
                },
            }
        ],
    }


def _complete_msg(value: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": json.dumps({"type": "complete", "kind": "return", "value": value}),
    }


def _record_and_verify_bridge_10a(
    *,
    row_id: str,
    split: str,
    subtrack: str,
    language: str,
    prompt: str,
    files: dict[str, str],
    entry: str,
    declared_tools: list[str],
    initial_world: dict[str, Any],
    visible_world: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
    expected_return: Any,
    neg_step_fn: Any,
    metadata: dict[str, Any],
    dag_commute_swap: list[int],
    handover_after_idx: int | None = None,
    handover_state: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record live effects via ReactiveHost, verify nested depth>=2, GOLD PASS, DAG commute/violation, handover, NEG REJECT."""
    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    max_depth_seen = 0
    coro_list_seen = False
    try:
        for op, arg in calls:
            res = host.call(op, copy.deepcopy(arg))
            if isinstance(res, tuple):
                status, value = res
                if status != "fulfilled":
                    raise RuntimeError(f"{row_id}: host call {op} rejected during recording: {value}")
            else:
                value = res
            if op in ("coro.spawn", "coro.fork") and isinstance(value, dict):
                max_depth_seen = max(max_depth_seen, int(value.get("depth", 0)))
            if op == "coro.list":
                coro_list_seen = True
            expected_effects.append({
                "operation": op,
                "arguments": [copy.deepcopy(arg)],
                "result": copy.deepcopy(value),
            })
            host.advance_peer(operation=op)
        expected_final_world = host.snapshot()
    finally:
        host.close()

    if max_depth_seen < 2:
        raise RuntimeError(f"{row_id}: expected nested coroutine depth >= 2, got {max_depth_seen}")

    task: dict[str, Any] = {
        "id": row_id,
        "language": language,
        "worldMode": "reactive",
        "prompt": prompt,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": sorted(set(declared_tools)),
        "initialWorld": initial_world,
        "expectedEffects": expected_effects,
        "expectedFinalWorld": expected_final_world,
        "expectedReturn": expected_return,
    }

    # 1. Authoritative GOLD replay via verified_messages
    messages = verified_messages(task, entry)
    if len(messages) < 8:
        raise RuntimeError(f"{row_id}: verified_messages too short ({len(messages)})")

    # 2. Optional live context.handover verification
    handover_verified = False
    if handover_after_idx is not None:
        hsess = ReactiveSession(task)
        try:
            r_load = hsess.step(_tool_call_msg("h_load", "code.load", {"path": f"src://{entry}"}))
            if r_load["done"]:
                raise RuntimeError(f"{row_id}: handover test failed on code.load")
            for i, eff in enumerate(expected_effects):
                out = hsess.step(_tool_call_msg(f"h_{i}", eff["operation"], eff["arguments"][0]))
                if out["done"]:
                    raise RuntimeError(f"{row_id}: handover test failed at effect {i} ({eff['operation']}): {out['grade']}")
                if i == handover_after_idx:
                    ho_arg = {
                        "state": handover_state or f"Completed {i + 1} effects in nested coro pipeline; resuming {entry}.",
                        "load": [{"path": f"src://{entry}", "mode": "file"}],
                        "drop_previous_code": True,
                    }
                    r_ho = hsess.step(_tool_call_msg("h_ho", "context.handover", ho_arg))
                    if r_ho["done"] or not r_ho.get("compacted") or r_ho.get("handoverCount") != 1:
                        raise RuntimeError(f"{row_id}: context.handover failed: {r_ho}")
            r_fin = hsess.step(_complete_msg(expected_return))
            if not (r_fin["done"] and r_fin["grade"]["success"] and r_fin["grade"]["handoverCount"] == 1):
                raise RuntimeError(f"{row_id}: handover gold completion failed: {r_fin['grade']}")
            handover_verified = True
        finally:
            hsess.close()

    # 3. Causal DAG commutativity + causal violation rejection
    swapped = [expected_effects[i] for i in dag_commute_swap]
    res_commute = grade_causal_effect_trace(swapped, expected_effects)
    if not res_commute["passed"]:
        raise RuntimeError(f"{row_id}: forked/sibling coro branches failed DAG commutativity: {res_commute}")
    spawn_i = next(i for i, e in enumerate(expected_effects) if e["operation"] == "coro.spawn")
    dep_i = next(
        i for i, e in enumerate(expected_effects)
        if i > spawn_i and e["operation"] in ("coro.resume", "coro.fork")
        and e["arguments"][0].get("coroId") == expected_effects[spawn_i]["arguments"][0].get("coroId")
    )
    bad_order = list(expected_effects)
    bad_order[spawn_i], bad_order[dep_i] = bad_order[dep_i], bad_order[spawn_i]
    res_bad = grade_causal_effect_trace(bad_order, expected_effects)
    if res_bad["passed"]:
        raise RuntimeError(f"{row_id}: causal violation unexpectedly passed!")

    # 4. Negative control rejection in ReactiveSession
    nsess = ReactiveSession(task)
    try:
        neg_rejected = bool(neg_step_fn(nsess, task))
        if not neg_rejected:
            raise RuntimeError(f"{row_id}: negative control unexpectedly PASSED in ReactiveSession!")
    finally:
        nsess.close()

    row = {
        "id": row_id,
        "task_id": row_id,
        "language": language,
        "split": split,
        "track": TRACK10A_NAME,
        "subtrack": subtrack,
        "lineage": LINEAGE,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "task": task,
        "metadata": {
            **metadata,
            "max_coro_depth": max_depth_seen,
            "coro_list_used": coro_list_seen,
            "handover_enabled": "context.handover" in task["declaredTools"],
        },
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": "10A",
        "subtrack": subtrack,
        "split": split,
        "env_type": "ReactiveSession",
        "language": language,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "gold_passed": True,
        "neg_rejected": True,
        "effects": len(expected_effects),
        "messages": len(messages),
        "max_coro_depth": max_depth_seen,
        "coro_list_used": coro_list_seen,
        "handover_verified": handover_verified,
        "dag_commute_passed": True,
        "causal_violation_rejected": True,
    }
    return row, stats


def mine_track_10a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 14 Track 10A nested `coro.*` ReactiveSession tasks (10 train / 4 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 10A] Mining 14 Nested Multi-Subagent `coro.*` Pipelines (10 train / 4 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 10A-01 (train, Rust): tokio-rs/tracing — 3-level span-tree coro + SQLite + FS + coro.list
    # -------------------------------------------------------------------------
    slug = "tokio-rs/tracing"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1500, preferred_names=("span.rs", "subscriber", "dispatcher"))
        tid = f"s10-w10-t10a-01-coro-db-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "trace_root": [
                    {"matchMessage": {"cmd": "open_root", "traceId": "tr-901"}, "output": {"spanId": 1, "active": True}, "done": False},
                    {"matchMessage": {"cmd": "finalize_root", "childSpans": 2}, "output": {"flushed": 3, "ok": True}, "done": True},
                ],
                "span_collector": [
                    {"matchMessage": {"cmd": "attach_sink", "table": "spans"}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"shard": "auth", "ms": 14}, "output": {"spanId": 2, "ms": 14}, "done": True},
                    {"matchMessage": {"shard": "billing", "ms": 22}, "output": {"spanId": 3, "ms": 22}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "trace_root", "role": "coordinator", "program": "tracing_root", "kbFamily": "telemetry", "init": {"traceId": "tr-901"}}),
            ("coro.resume", {"coroId": "trace_root", "message": {"cmd": "open_root", "traceId": "tr-901"}}),
            ("coro.spawn", {"coroId": "span_coll", "parentId": "trace_root", "role": "collector", "program": "span_collector", "kbFamily": "telemetry", "init": {"sink": "sqlite"}}),
            ("coro.resume", {"coroId": "span_coll", "message": {"cmd": "attach_sink", "table": "spans"}}),
            ("coro.fork", {"coroId": "span_coll", "newCoroId": "leaf_auth"}),
            ("coro.fork", {"coroId": "span_coll", "newCoroId": "leaf_billing"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "leaf_auth", "message": {"shard": "auth", "ms": 14}}),
            ("coro.resume", {"coroId": "leaf_billing", "message": {"shard": "billing", "ms": 22}}),
            ("coro.close", {"coroId": "leaf_auth"}),
            ("coro.close", {"coroId": "leaf_billing"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO spans (id, name, ms) VALUES (1, 'root', 36), (2, 'auth', 14), (3, 'billing', 22);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(ms) AS total_ms FROM spans;"}),
            ("coro.resume", {"coroId": "trace_root", "message": {"cmd": "finalize_root", "childSpans": 2}}),
            ("coro.close", {"coroId": "span_coll"}),
            ("coro.close", {"coroId": "trace_root"}),
            ("fs.writeText", {"path": "out/trace_summary.json", "content": "{\"traceId\":\"tr-901\",\"spans\":3,\"totalMs\":72}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 5, 4, 6, 8, 10, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18]
        exp_ret = {"traceId": "tr-901", "spans": 3, "totalMs": 72, "maxDepth": 2}
        harness = (
            f"// 3-level nested coro.* span-tree + SQLite + FS grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_01(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE spans;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_sqlite_fs", language="rust",
            prompt=f"Execute the 3-level nested coroutine span-tree pipeline in `trace_pipeline.rs` grounded in real-OSS `{slug}` (`{prov['license']}`). Spawn `trace_root` (depth 0), spawn child `span_coll` with `parentId=\"trace_root\"` (depth 1), fork depth-2 leaves `leaf_auth` and `leaf_billing`, inspect active frames with `coro.list`, resume/close both leaves, persist spans transactionally to SQLite, close parents, write `out/trace_summary.json`, and return the summary.",
            files={"trace_pipeline.rs": harness, **up}, entry="trace_pipeline.rs",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE spans (id INTEGER PRIMARY KEY, name TEXT NOT NULL, ms INTEGER NOT NULL);"}, "fs": {"out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "dbEngine": "sqlite3"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_01,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 01/14] train depth=2 coro+db    {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-02 (train, Go): benbjohnson/bolt — 3-level batch-tx coro + proc.exec + FS + yield + handover
    # -------------------------------------------------------------------------
    slug = "benbjohnson/bolt"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=2, max_chars_per_file=1500, preferred_names=("db.go", "tx.go", "bucket.go"))
        tid = f"s10-w10-t10a-02-coro-proc-{slug_id(slug).replace('_', '-')}"
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import json; d=json.load(open('jobs/batch.json')); print(json.dumps({'sum': sum(d['weights']), 'count': len(d['weights'])}))"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "chord_master": [
                    {"matchMessage": {"stage": "plan", "batch": "b42"}, "output": {"shards": 2}, "done": False},
                    {"matchMessage": {"stage": "callback", "sum": 150}, "output": {"chordDone": True, "sum": 150}, "done": True},
                ],
                "chord_group": [
                    {"matchMessage": {"stage": "prepare"}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"worker": "w1", "part": [10, 40]}, "output": {"partial": 50}, "done": True},
                    {"matchMessage": {"worker": "w2", "part": [30, 70]}, "output": {"partial": 100}, "done": True},
                ],
            },
            "yieldMessages": [{"barrierPassed": True}],
        }
        calls = [
            ("fs.readText", {"path": "jobs/batch.json"}),
            ("coro.spawn", {"coroId": "chord_master", "role": "chord_master", "program": "machinery_chord", "kbFamily": "task_queue", "init": {"batch": "b42"}}),
            ("coro.resume", {"coroId": "chord_master", "message": {"stage": "plan", "batch": "b42"}}),
            ("coro.spawn", {"coroId": "chord_group", "parentId": "chord_master", "role": "group", "program": "chord_group", "kbFamily": "task_queue", "init": {"size": 2}}),
            ("coro.resume", {"coroId": "chord_group", "message": {"stage": "prepare"}}),
            ("coro.fork", {"coroId": "chord_group", "newCoroId": "worker_1"}),
            ("coro.fork", {"coroId": "chord_group", "newCoroId": "worker_2"}),
            ("coro.resume", {"coroId": "worker_1", "message": {"worker": "w1", "part": [10, 40]}}),
            ("coro.resume", {"coroId": "worker_2", "message": {"worker": "w2", "part": [30, 70]}}),
            ("coro.close", {"coroId": "worker_1"}),
            ("coro.close", {"coroId": "worker_2"}),
            ("coro.yield", {"value": {"chordBarrier": "all_workers_closed"}}),
            ("proc.exec", proc_cmd),
            ("coro.list", {"includeClosed": True}),
            ("coro.resume", {"coroId": "chord_master", "message": {"stage": "callback", "sum": 150}}),
            ("coro.close", {"coroId": "chord_group"}),
            ("coro.close", {"coroId": "chord_master"}),
            ("fs.writeText", {"path": "jobs/result.json", "content": "{\"batch\":\"b42\",\"sum\":150,\"verified\":true}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 6, 5, 8, 10, 7, 9, 11, 12, 13, 14, 15, 16, 17]
        exp_ret = {"batch": "b42", "sum": 150, "count": 4, "verified": True}
        harness = (
            f"// 3-level machinery chord coro + proc.exec + yield + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_02(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "jobs/batch.json"}))
            r = sess.step(_tool_call_msg("n1", "proc.exec", {"cmd": "rm", "argv": ["-rf", "/"], "cwd": "."}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_procexec_handover", language="go",
            prompt=f"Execute the 3-level nested task-chord coroutine + `proc.exec` verification harness in `chord.go` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `jobs/batch.json`, orchestrate `chord_master` -> `chord_group` -> forked leaves `worker_1`/`worker_2`, yield at the barrier, optionally compact via `context.handover`, verify totals via `proc.exec`, inspect frames with `coro.list`, write `jobs/result.json`, and return the summary.",
            files={"chord.go": harness, **up}, entry="chord.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.yield", "coro.list", "coro.close", "fs.readText", "fs.writeText", "proc.exec"],
            initial_world={"coro": coro_spec, "fs": {"jobs/batch.json": "{\"weights\":[10,40,30,70]}\n"}, "posixFs": True, "allowedProcesses": [proc_cmd]},
            visible_world={"ossRepo": slug, "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_02,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=11,
            handover_state="Completed worker_1 (50) and worker_2 (100) and passed chordBarrier yield. Next: proc.exec verifier, coro.list, resume chord_master callback, close parents, write jobs/result.json.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 02/14] train depth=2 coro+proc  {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-03 (train, Go): gofiber/fiber — 3-level gateway coro + HTTP 503->200 + SQLite + FS + coro.list
    # -------------------------------------------------------------------------
    slug = "gofiber/fiber"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=2, max_chars_per_file=1500, preferred_names=("router.go", "ctx.go", "app.go"))
        tid = f"s10-w10-t10a-03-coro-httpdb-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "gw_root": [
                    {"matchMessage": {"route": "/v1/catalog"}, "output": {"dispatch": "upstream_pool"}, "done": False},
                    {"matchMessage": {"status": 200, "items": 2}, "output": {"committed": True}, "done": True},
                ],
                "http_pool": [
                    {"matchMessage": {"attempt": 1, "status": 503}, "output": {"retry": True}, "done": False},
                    {"matchMessage": {"mirror": "cache_fs", "items": 2}, "output": {"cached": True}, "done": True},
                    {"matchMessage": {"mirror": "audit_db", "items": 2}, "output": {"audited": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "gw_root", "role": "gateway", "program": "fiber_gw", "kbFamily": "http_gw", "init": {"route": "/v1/catalog"}}),
            ("coro.resume", {"coroId": "gw_root", "message": {"route": "/v1/catalog"}}),
            ("coro.spawn", {"coroId": "pool_mgr", "parentId": "gw_root", "role": "pool", "program": "http_pool", "kbFamily": "http_gw", "init": {"retries": 2}}),
            ("http.request", {"method": "GET", "url": "https://api.fiber.test/v1/catalog"}),
            ("coro.resume", {"coroId": "pool_mgr", "message": {"attempt": 1, "status": 503}}),
            ("http.request", {"method": "GET", "url": "https://api.fiber.test/v1/catalog"}),
            ("coro.fork", {"coroId": "pool_mgr", "newCoroId": "sink_fs"}),
            ("coro.fork", {"coroId": "pool_mgr", "newCoroId": "sink_db"}),
            ("coro.list", {"role": "pool"}),
            ("coro.resume", {"coroId": "sink_fs", "message": {"mirror": "cache_fs", "items": 2}}),
            ("coro.resume", {"coroId": "sink_db", "message": {"mirror": "audit_db", "items": 2}}),
            ("coro.close", {"coroId": "sink_fs"}),
            ("coro.close", {"coroId": "sink_db"}),
            ("fs.writeText", {"path": "cache/catalog.json", "content": "{\"items\":[\"a\",\"b\"]}\n"}),
            ("db.exec", {"sql": "INSERT INTO req_log (route, attempts, status) VALUES ('/v1/catalog', 2, 200);"}),
            ("db.query", {"sql": "SELECT route, attempts, status FROM req_log;"}),
            ("coro.resume", {"coroId": "gw_root", "message": {"status": 200, "items": 2}}),
            ("coro.close", {"coroId": "pool_mgr"}),
            ("coro.close", {"coroId": "gw_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18]
        exp_ret = {"route": "/v1/catalog", "attempts": 2, "status": 200, "items": 2}
        harness = (
            f"// 3-level Fiber HTTP gateway coro + 503->200 retry + SQLite + FS grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_03(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "http.request", {"method": "DELETE", "url": "https://wrong.test/x"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_http_sqlite_fs", language="go",
            prompt=f"Execute the 3-level nested HTTP gateway + SQLite audit coroutine harness in `gateway.go` grounded in real-OSS `{slug}` (`{prov['license']}`). Spawn `gw_root` -> child `pool_mgr`, recover from HTTP 503 on `/v1/catalog` via retry, fork `sink_fs` and `sink_db`, list pool coroutines via `coro.list`, persist cache file & SQLite row, close all frames, and return the summary.",
            files={"gateway.go": harness, **up}, entry="gateway.go",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "http.request", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "fs": {"cache/.keep": ""},
                "posixFs": True,
                "db": {"seed_sql": "CREATE TABLE req_log (route TEXT NOT NULL, attempts INTEGER NOT NULL, status INTEGER NOT NULL);"},
                "faultRules": [{"kind": "http_status_override", "url": "https://api.fiber.test/v1/catalog", "at_call_index": 0, "status": 503, "body": "{\"err\":\"busy\"}"}],
                "responses": [{"request": {"method": "GET", "url": "https://api.fiber.test/v1/catalog"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"items\":[\"a\",\"b\"]}"}}],
            },
            visible_world={"ossRepo": slug, "endpoint": "https://api.fiber.test/v1/catalog"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_03,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 03/14] train depth=2 coro+http  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-04 (train, TS): vercel/swr — 3-level cache-revalidator coro + Browser DOM + Worker + Storage + handover
    # -------------------------------------------------------------------------
    slug = "vercel/swr"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".tsx"), max_files=2, max_chars_per_file=1500, preferred_names=("use-swr", "cache", "mutate"))
        tid = f"s10-w10-t10a-04-coro-dom-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "swr_root": [
                    {"matchMessage": {"key": "/api/user", "stale": True}, "output": {"revalidate": True}, "done": False},
                    {"matchMessage": {"committed": True, "ver": 2}, "output": {"synced": True}, "done": True},
                ],
                "swr_reval": [
                    {"matchMessage": {"phase": "dedupe"}, "output": {"token": "tok-7"}, "done": False},
                    {"matchMessage": {"target": "dom", "name": "Ada"}, "output": {"rendered": "Ada"}, "done": True},
                    {"matchMessage": {"target": "storage", "ver": "2"}, "output": {"saved": "2"}, "done": True},
                ],
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "profile.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#refresh"}},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "swr_root", "role": "swr_coord", "program": "swr_root", "kbFamily": "browser_swr", "init": {"key": "/api/user"}}),
            ("worker.spawn", {"workerId": "w_swr", "script": "swr-worker.js"}),
            ("coro.resume", {"coroId": "swr_root", "message": {"key": "/api/user", "stale": True}}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Profile", "body": {"tag": "body", "children": [{"tag": "p", "attrs": {"id": "name"}, "text": "stale"}, {"tag": "button", "attrs": {"id": "refresh"}, "text": "Refresh"}]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "reval_mgr", "parentId": "swr_root", "role": "revalidator", "program": "swr_reval", "kbFamily": "browser_swr", "init": {"key": "/api/user"}}),
            ("coro.resume", {"coroId": "reval_mgr", "message": {"phase": "dedupe"}}),
            ("coro.fork", {"coroId": "reval_mgr", "newCoroId": "branch_dom"}),
            ("coro.fork", {"coroId": "reval_mgr", "newCoroId": "branch_store"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "branch_dom", "message": {"target": "dom", "name": "Ada"}}),
            ("coro.resume", {"coroId": "branch_store", "message": {"target": "storage", "ver": "2"}}),
            ("coro.close", {"coroId": "branch_dom"}),
            ("coro.close", {"coroId": "branch_store"}),
            ("worker.postMessage", {"workerId": "w_swr", "data": {"key": "/api/user", "ver": 2}}),
            ("storage.localSet", {"key": "swr_ver", "value": "2"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Profile", "body": {"tag": "body", "children": [{"tag": "p", "attrs": {"id": "name"}, "text": "Ada"}, {"tag": "button", "attrs": {"id": "refresh"}, "text": "Refresh"}]}}}),
            ("worker.terminate", {"workerId": "w_swr"}),
            ("coro.resume", {"coroId": "swr_root", "message": {"committed": True, "ver": 2}}),
            ("coro.close", {"coroId": "reval_mgr"}),
            ("coro.close", {"coroId": "swr_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 12, 14, 11, 13, 15, 16, 17, 18, 19, 20, 21]
        exp_ret = {"name": "Ada", "swrVer": "2", "synced": True}
        harness = (
            f"// 3-level SWR revalidator coro + Browser DOM + Worker + Storage + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_04(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_tool_call_msg("n1", "dom.commit", {"eventId": "ev0", "state": {"title": "BAD", "body": {"tag": "body", "children": []}}}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_browser_dom_worker_handover", language="typescript",
            prompt=f"Execute the 3-level nested SWR Browser DOM/Worker/Storage coroutine harness in `swr_app.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Mount `ev0`, receive refresh click `ev1`, spawn child `reval_mgr`, fork depth-2 branches `branch_dom` and `branch_store`, inspect via `coro.list`, optionally compact via `context.handover`, update worker/storage/DOM, close all coroutines, and return the summary.",
            files={"swr_app.ts": harness, **up}, entry="swr_app.ts",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "event.recv", "dom.commit", "storage.localSet", "worker.spawn", "worker.postMessage", "worker.terminate"],
            initial_world={"coro": coro_spec, "browser": {"local": {}, "session": {}}, "events": events, "responses": []},
            visible_world={"ossRepo": slug, "browser": {"local": {}, "session": {}}, "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_04,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=7,
            handover_state="Mounted ev0, received ev1, spawned reval_mgr under swr_root and deduped token tok-7. Next: fork branch_dom & branch_store, coro.list, resume/close branches, notify worker, storage.localSet, dom.commit ev1, terminate worker, finalize swr_root.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 04/14] train depth=2 coro+dom   {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-05 (train, Python): encode/databases — 3-level async-pool coro + SQLite txn + proc.exec + FS + coro.list
    # -------------------------------------------------------------------------
    slug = "encode/databases"
    with clone_strict_oss_repo_w10(slug, "BSD-3-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".py",), max_files=2, max_chars_per_file=1500, preferred_names=("core.py", "sqlite.py", "interfaces.py"))
        tid = f"s10-w10-t10a-05-coro-dbproc-{slug_id(slug).replace('_', '-')}"
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import hashlib; data=open('migrations/001.sql','rb').read(); print(hashlib.sha256(data).hexdigest()[:12])"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "db_root": [
                    {"matchMessage": {"cmd": "begin_mig", "ver": 1}, "output": {"locked": True}, "done": False},
                    {"matchMessage": {"cmd": "commit_mig", "rows": 2}, "output": {"applied": True}, "done": True},
                ],
                "tx_worker": [
                    {"matchMessage": {"step": "prepare"}, "output": {"isolated": "serializable"}, "done": False},
                    {"matchMessage": {"check": "schema"}, "output": {"valid": True}, "done": True},
                    {"matchMessage": {"check": "seed"}, "output": {"rows": 2}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readText", {"path": "migrations/001.sql"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "db_root", "role": "migrator", "program": "db_root", "kbFamily": "async_db", "init": {"ver": 1}}),
            ("coro.resume", {"coroId": "db_root", "message": {"cmd": "begin_mig", "ver": 1}}),
            ("coro.spawn", {"coroId": "tx_mgr", "parentId": "db_root", "role": "tx", "program": "tx_worker", "kbFamily": "async_db", "init": {"iso": "serializable"}}),
            ("coro.resume", {"coroId": "tx_mgr", "message": {"step": "prepare"}}),
            ("coro.fork", {"coroId": "tx_mgr", "newCoroId": "chk_schema"}),
            ("coro.fork", {"coroId": "tx_mgr", "newCoroId": "chk_seed"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "chk_schema", "message": {"check": "schema"}}),
            ("coro.resume", {"coroId": "chk_seed", "message": {"check": "seed"}}),
            ("coro.close", {"coroId": "chk_schema"}),
            ("coro.close", {"coroId": "chk_seed"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO users (id, role) VALUES (1, 'admin'), (2, 'ops');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT id, role FROM users ORDER BY id;"}),
            ("coro.resume", {"coroId": "db_root", "message": {"cmd": "commit_mig", "rows": 2}}),
            ("coro.close", {"coroId": "tx_mgr"}),
            ("coro.close", {"coroId": "db_root"}),
            ("fs.writeText", {"path": "migrations/applied.txt", "content": "v1:2\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20]
        exp_ret = {"migration": 1, "users": 2, "applied": True}
        harness = (
            f"# 3-level nested async-db migrator coro + SQLite + proc.exec grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)}\n"
            f"EXPECTED_RETURN = {json.dumps(exp_ret)}\n"
        )
        def _neg_05(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "migrations/001.sql"}))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DELETE FROM users;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_sqlite_procexec", language="python",
            prompt=f"Execute the 3-level nested database migration pipeline in `migrate.py` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `migrations/001.sql`, hash it with `proc.exec`, orchestrate `db_root` -> `tx_mgr` -> forked `chk_schema`/`chk_seed`, inspect with `coro.list`, run the SQLite transaction, record `migrations/applied.txt`, close all coroutines, and return the summary.",
            files={"migrate.py": harness, **up}, entry="migrate.py",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.readText", "fs.writeText", "proc.exec"],
            initial_world={"coro": coro_spec, "fs": {"migrations/001.sql": "INSERT INTO users (id, role) VALUES (1, 'admin'), (2, 'ops');\n"}, "posixFs": True, "db": {"seed_sql": "CREATE TABLE users (id INTEGER PRIMARY KEY, role TEXT NOT NULL);"}, "allowedProcesses": [proc_cmd]},
            visible_world={"ossRepo": slug, "dbEngine": "sqlite3"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_05,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 05/14] train depth=2 coro+dbpr  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-06 (train, WASM/C): mruby/mruby — 3-level VM coro + stripped WASM binary FS + proc.exec + coro.list
    # -------------------------------------------------------------------------
    slug = "mruby/mruby"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".c", ".h"), max_files=2, max_chars_per_file=1400, preferred_names=("vm.c", "opcode.h", "mruby.h"))
        tid = f"s10-w10-t10a-06-coro-wasm-{slug_id(slug).replace('_', '-')}"
        wat_src = """(module
  (func $mix (param i32 i32) (result i32)
    local.get 0
    i32.const 5
    i32.mul
    local.get 1
    i32.xor)
  (func (export "eval_op") (param i32 i32) (result i32)
    local.get 0
    local.get 1
    call $mix)
)
"""
        stripped_bytes, stripped_b64 = compile_and_strip_wat(wat_src)
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "b=open('bin/mrb_stripped.wasm','rb').read(); print(len(b), b[:4]==b'\\x00asm')"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "mrb_vm": [
                    {"matchMessage": {"cmd": "boot", "bytes": len(stripped_bytes)}, "output": {"vmReady": True}, "done": False},
                    {"matchMessage": {"cmd": "join", "r1": 33, "r2": 103}, "output": {"checksum": 136}, "done": True},
                ],
                "fiber_sched": [
                    {"matchMessage": {"cmd": "init_fibers"}, "output": {"slots": 2}, "done": False},
                    {"matchMessage": {"a": 7, "b": 2}, "output": {"val": 33}, "done": True},
                    {"matchMessage": {"a": 20, "b": 3}, "output": {"val": 103}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/mrb_stripped.wasm"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "mrb_vm", "role": "vm", "program": "mrb_vm", "kbFamily": "wasm_vm", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "mrb_vm", "message": {"cmd": "boot", "bytes": len(stripped_bytes)}}),
            ("coro.spawn", {"coroId": "fiber_sched", "parentId": "mrb_vm", "role": "fiber", "program": "fiber_sched", "kbFamily": "wasm_vm", "init": {"n": 2}}),
            ("coro.resume", {"coroId": "fiber_sched", "message": {"cmd": "init_fibers"}}),
            ("coro.fork", {"coroId": "fiber_sched", "newCoroId": "fiber_a"}),
            ("coro.fork", {"coroId": "fiber_sched", "newCoroId": "fiber_b"}),
            ("coro.list", {"role": "fiber"}),
            ("coro.resume", {"coroId": "fiber_a", "message": {"a": 7, "b": 2}}),
            ("coro.resume", {"coroId": "fiber_b", "message": {"a": 20, "b": 3}}),
            ("coro.close", {"coroId": "fiber_a"}),
            ("coro.close", {"coroId": "fiber_b"}),
            ("coro.resume", {"coroId": "mrb_vm", "message": {"cmd": "join", "r1": 33, "r2": 103}}),
            ("coro.close", {"coroId": "fiber_sched"}),
            ("coro.close", {"coroId": "mrb_vm"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15]
        exp_ret = {"wasmBytes": len(stripped_bytes), "checksum": 136, "fibers": 2}
        harness = (
            f";; 3-level nested mruby/WASM fiber coro + stripped WASM + proc.exec grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f";; STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f";; EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_06(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/mrb_stripped.wasm"}))
            r = sess.step(_complete_msg({"checksum": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_wasm_procexec", language="wasm",
            prompt=f"Execute the 3-level nested stripped-WASM + `proc.exec` coroutine fiber pipeline in `mrb_wasm.wat` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `bin/mrb_stripped.wasm`, validate its header via `proc.exec`, spawn `mrb_vm` -> child `fiber_sched` -> forked `fiber_a`/`fiber_b`, inspect with `coro.list`, join results, close all coroutines, and return the summary.",
            files={"mrb_wasm.wat": harness, "disasm/mrb.wat": wat_src, **up}, entry="mrb_wasm.wat",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readBytes", "proc.exec"],
            initial_world={"coro": coro_spec, "binaryFs": {"bin/mrb_stripped.wasm": stripped_b64}, "allowedProcesses": [proc_cmd]},
            visible_world={"ossRepo": slug, "binaryFiles": ["bin/mrb_stripped.wasm"]},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_06,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "wasm_stripped_bytes": len(stripped_bytes)},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 06/14] train depth=2 coro+wasm  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-07 (train, Go): labstack/echo — 3-level webhook-router coro + HTTP 503 retry + yield + FS + handover
    # -------------------------------------------------------------------------
    slug = "labstack/echo"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=2, max_chars_per_file=1500, preferred_names=("echo.go", "context.go", "router.go"))
        tid = f"s10-w10-t10a-07-coro-hook-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "hook_root": [
                    {"matchMessage": {"event": "invoice.paid"}, "output": {"fanout": 2}, "done": False},
                    {"matchMessage": {"delivered": 2}, "output": {"allAck": True}, "done": True},
                ],
                "hook_disp": [
                    {"matchMessage": {"status": 503, "retry": 1}, "output": {"backoffMs": 40}, "done": False},
                    {"matchMessage": {"sink": "primary", "status": 200}, "output": {"ok": True}, "done": True},
                    {"matchMessage": {"sink": "audit_file", "ok": True}, "output": {"logged": True}, "done": True},
                ],
            },
            "yieldMessages": [{"retryPermitted": True}],
        }
        calls = [
            ("coro.spawn", {"coroId": "hook_root", "role": "router", "program": "hook_root", "kbFamily": "webhook", "init": {"event": "invoice.paid"}}),
            ("coro.resume", {"coroId": "hook_root", "message": {"event": "invoice.paid"}}),
            ("coro.spawn", {"coroId": "disp", "parentId": "hook_root", "role": "dispatcher", "program": "hook_disp", "kbFamily": "webhook", "init": {"retries": 2}}),
            ("http.request", {"method": "POST", "url": "https://hooks.echo.test/pay", "body": "{\"id\":\"inv_9\"}"}),
            ("coro.resume", {"coroId": "disp", "message": {"status": 503, "retry": 1}}),
            ("coro.yield", {"value": {"waitingBackoffMs": 40}}),
            ("http.request", {"method": "POST", "url": "https://hooks.echo.test/pay", "body": "{\"id\":\"inv_9\"}"}),
            ("coro.fork", {"coroId": "disp", "newCoroId": "ack_primary"}),
            ("coro.fork", {"coroId": "disp", "newCoroId": "ack_audit"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "ack_primary", "message": {"sink": "primary", "status": 200}}),
            ("coro.resume", {"coroId": "ack_audit", "message": {"sink": "audit_file", "ok": True}}),
            ("coro.close", {"coroId": "ack_primary"}),
            ("coro.close", {"coroId": "ack_audit"}),
            ("fs.writeText", {"path": "hooks/inv_9.log", "content": "status=200 attempts=2\n"}),
            ("coro.resume", {"coroId": "hook_root", "message": {"delivered": 2}}),
            ("coro.close", {"coroId": "disp"}),
            ("coro.close", {"coroId": "hook_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 11, 13, 10, 12, 14, 15, 16, 17]
        exp_ret = {"invoice": "inv_9", "attempts": 2, "allAck": True}
        harness = (
            f"// 3-level Echo webhook dispatcher + HTTP 503->200 retry + yield + handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_07(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "hooks/inv_9.log", "content": "wrong\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_http_yield_handover", language="go",
            prompt=f"Execute the 3-level webhook retry coroutine pipeline in `webhook.go` grounded in real-OSS `{slug}` (`{prov['license']}`). Spawn `hook_root` -> child `disp`, handle transient HTTP 503 with `coro.yield`, optionally compact via `context.handover`, retry POST to get 200, fork depth-2 ack branches `ack_primary` and `ack_audit`, inspect via `coro.list`, write `hooks/inv_9.log`, close all coroutines, and return the summary.",
            files={"webhook.go": harness, **up}, entry="webhook.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.yield", "coro.list", "coro.close", "http.request", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "fs": {"hooks/.keep": ""},
                "posixFs": True,
                "faultRules": [{"kind": "http_status_override", "url": "https://hooks.echo.test/pay", "at_call_index": 0, "status": 503, "body": "{\"err\":\"retry\"}"}],
                "responses": [{"request": {"method": "POST", "url": "https://hooks.echo.test/pay", "body": "{\"id\":\"inv_9\"}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ack\":true}"}}],
            },
            visible_world={"ossRepo": slug, "endpoint": "https://hooks.echo.test/pay", "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_07,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=5,
            handover_state="Handled initial 503 on POST hooks.echo.test/pay and yielded for backoff. Next: retry POST (200), fork ack_primary & ack_audit, coro.list, resume/close branches, write hooks/inv_9.log, finalize hook_root.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 07/14] train depth=2 coro+hook  {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-08 (train, TS): TanStack/query — 3-level query-client coro + Browser DOM + HTTP + Storage + coro.list
    # -------------------------------------------------------------------------
    slug = "TanStack/query"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts",), max_files=2, max_chars_per_file=1500, preferred_names=("queryClient", "queryCache", "observer"))
        tid = f"s10-w10-t10a-08-coro-qdom-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "qc_root": [
                    {"matchMessage": {"cmd": "hydrate", "queryKey": "posts"}, "output": {"observers": 2}, "done": False},
                    {"matchMessage": {"cmd": "settled", "count": 3}, "output": {"fresh": True}, "done": True},
                ],
                "q_observer": [
                    {"matchMessage": {"cmd": "fetch_done", "count": 3}, "output": {"notify": True}, "done": False},
                    {"matchMessage": {"view": "list", "count": 3}, "output": {"painted": 3}, "done": True},
                    {"matchMessage": {"view": "badge", "count": 3}, "output": {"badge": "3"}, "done": True},
                ],
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "posts.html"}},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "qc_root", "role": "query_client", "program": "qc_root", "kbFamily": "tanstack_q", "init": {"key": "posts"}}),
            ("coro.resume", {"coroId": "qc_root", "message": {"cmd": "hydrate", "queryKey": "posts"}}),
            ("coro.spawn", {"coroId": "obs_mgr", "parentId": "qc_root", "role": "observer", "program": "q_observer", "kbFamily": "tanstack_q", "init": {"key": "posts"}}),
            ("http.request", {"method": "GET", "url": "https://api.query.test/posts"}),
            ("coro.resume", {"coroId": "obs_mgr", "message": {"cmd": "fetch_done", "count": 3}}),
            ("coro.fork", {"coroId": "obs_mgr", "newCoroId": "obs_list"}),
            ("coro.fork", {"coroId": "obs_mgr", "newCoroId": "obs_badge"}),
            ("coro.list", {"role": "observer"}),
            ("coro.resume", {"coroId": "obs_list", "message": {"view": "list", "count": 3}}),
            ("coro.resume", {"coroId": "obs_badge", "message": {"view": "badge", "count": 3}}),
            ("coro.close", {"coroId": "obs_list"}),
            ("coro.close", {"coroId": "obs_badge"}),
            ("storage.localSet", {"key": "posts_count", "value": "3"}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Posts (3)", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "badge"}, "text": "3"}]}}}),
            ("coro.resume", {"coroId": "qc_root", "message": {"cmd": "settled", "count": 3}}),
            ("coro.close", {"coroId": "obs_mgr"}),
            ("coro.close", {"coroId": "qc_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17]
        exp_ret = {"queryKey": "posts", "count": 3, "fresh": True}
        harness = (
            f"// 3-level TanStack Query observer coro + HTTP + Browser DOM + Storage grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_08(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_tool_call_msg("n1", "storage.localSet", {"key": "posts_count", "value": "999"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_http_dom_storage", language="typescript",
            prompt=f"Execute the 3-level TanStack Query observer + HTTP + Browser DOM pipeline in `query_client.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Receive `ev0`, spawn `qc_root` -> child `obs_mgr`, fetch `/posts`, fork observers `obs_list` and `obs_badge`, list observers with `coro.list`, persist `posts_count`, commit DOM, close all coroutines, and return the summary.",
            files={"query_client.ts": harness, **up}, entry="query_client.ts",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "event.recv", "http.request", "dom.commit", "storage.localSet"],
            initial_world={
                "coro": coro_spec,
                "browser": {"local": {}, "session": {}},
                "events": events,
                "responses": [{"request": {"method": "GET", "url": "https://api.query.test/posts"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"count\":3}"}}],
            },
            visible_world={"ossRepo": slug, "browser": {"local": {}, "session": {}}},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_08,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 08/14] train depth=2 coro+qdom  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-09 (train, Rust): rayon-rs/rayon — 3-level work-stealing coro + SQLite + dual-level fork + FS
    # -------------------------------------------------------------------------
    slug = "rayon-rs/rayon"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1500, preferred_names=("join", "scope", "registry"))
        tid = f"s10-w10-t10a-09-coro-join-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "pool_root": [
                    {"matchMessage": {"cmd": "split", "range": [0, 100]}, "output": {"mid": 50}, "done": False},
                    {"matchMessage": {"cmd": "reduce", "left": 1225, "right": 3725}, "output": {"sum": 4950}, "done": True},
                ],
                "work_stealer": [
                    {"matchMessage": {"half": "left", "lo": 0, "hi": 50}, "output": {"sub": 1225}, "done": False},
                    {"matchMessage": {"half": "right", "lo": 50, "hi": 100}, "output": {"sub": 3725}, "done": True},
                    {"matchMessage": {"quarter": "q1", "lo": 0, "hi": 25}, "output": {"sub": 300}, "done": True},
                    {"matchMessage": {"quarter": "q2", "lo": 25, "hi": 50}, "output": {"sub": 925}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "pool_root", "role": "pool", "program": "pool_root", "kbFamily": "work_steal", "init": {"threads": 4}}),
            ("coro.resume", {"coroId": "pool_root", "message": {"cmd": "split", "range": [0, 100]}}),
            ("coro.spawn", {"coroId": "steal_l", "parentId": "pool_root", "role": "stealer", "program": "work_stealer", "kbFamily": "work_steal", "init": {"side": "left"}}),
            ("coro.resume", {"coroId": "steal_l", "message": {"half": "left", "lo": 0, "hi": 50}}),
            ("coro.fork", {"coroId": "steal_l", "newCoroId": "leaf_q1"}),
            ("coro.fork", {"coroId": "steal_l", "newCoroId": "leaf_q2"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "leaf_q1", "message": {"quarter": "q1", "lo": 0, "hi": 25}}),
            ("coro.resume", {"coroId": "leaf_q2", "message": {"quarter": "q2", "lo": 25, "hi": 50}}),
            ("coro.close", {"coroId": "leaf_q1"}),
            ("coro.close", {"coroId": "leaf_q2"}),
            ("coro.resume", {"coroId": "steal_l", "message": {"half": "right", "lo": 50, "hi": 100}}),
            ("db.exec", {"sql": "INSERT INTO partials (shard, val) VALUES ('q1', 300), ('q2', 925), ('right', 3725);"}),
            ("db.query", {"sql": "SELECT SUM(val) AS total FROM partials;"}),
            ("coro.resume", {"coroId": "pool_root", "message": {"cmd": "reduce", "left": 1225, "right": 3725}}),
            ("coro.close", {"coroId": "steal_l"}),
            ("coro.close", {"coroId": "pool_root"}),
            ("fs.writeText", {"path": "out/reduce.json", "content": "{\"sum\":4950,\"shards\":3}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 5, 4, 6, 8, 10, 7, 9, 11, 12, 13, 14, 15, 16, 17]
        exp_ret = {"sum": 4950, "shards": 3, "maxDepth": 2}
        harness = (
            f"// 3-level Rayon work-stealing coro + SQLite + FS grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_09(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "INSERT INTO partials (shard, val) VALUES ('bad', -1);"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_worksteal_sqlite", language="rust",
            prompt=f"Execute the 3-level nested work-stealing reduce pipeline in `join_reduce.rs` grounded in real-OSS `{slug}` (`{prov['license']}`). Spawn `pool_root` -> child `steal_l` -> forked depth-2 leaves `leaf_q1` and `leaf_q2`, inspect active frames via `coro.list`, persist shard partials in SQLite, aggregate total, reduce at `pool_root`, write `out/reduce.json`, and return the summary.",
            files={"join_reduce.rs": harness, **up}, entry="join_reduce.rs",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE partials (shard TEXT PRIMARY KEY, val INTEGER NOT NULL);"}, "fs": {"out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "dbEngine": "sqlite3"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_09,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 09/14] train depth=2 coro+join  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-10 (train, Python): celery/kombu — 3-level broker-consumer coro + proc.exec + HTTP + FS + yield + handover
    # -------------------------------------------------------------------------
    slug = "celery/kombu"
    with clone_strict_oss_repo_w10(slug, "BSD-3-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".py",), max_files=2, max_chars_per_file=1500, preferred_names=("messaging.py", "connection.py", "entity.py"))
        tid = f"s10-w10-t10a-10-coro-mq-{slug_id(slug).replace('_', '-')}"
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import json; msgs=json.load(open('queue/in.json')); print(json.dumps({'tags': sorted({m['tag'] for m in msgs})}))"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "broker_root": [
                    {"matchMessage": {"exchange": "events.topic"}, "output": {"bound": 2}, "done": False},
                    {"matchMessage": {"acked": 2, "published": True}, "output": {"drained": True}, "done": True},
                ],
                "consumer_grp": [
                    {"matchMessage": {"prefetch": 2}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"tag": "alpha"}, "output": {"ack": "alpha"}, "done": True},
                    {"matchMessage": {"tag": "beta"}, "output": {"ack": "beta"}, "done": True},
                ],
            },
            "yieldMessages": [{"flushAck": True}],
        }
        calls = [
            ("fs.readText", {"path": "queue/in.json"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "broker_root", "role": "broker", "program": "broker_root", "kbFamily": "kombu_mq", "init": {"exchange": "events.topic"}}),
            ("coro.resume", {"coroId": "broker_root", "message": {"exchange": "events.topic"}}),
            ("coro.spawn", {"coroId": "cons_grp", "parentId": "broker_root", "role": "consumer", "program": "consumer_grp", "kbFamily": "kombu_mq", "init": {"prefetch": 2}}),
            ("coro.resume", {"coroId": "cons_grp", "message": {"prefetch": 2}}),
            ("coro.fork", {"coroId": "cons_grp", "newCoroId": "cons_alpha"}),
            ("coro.fork", {"coroId": "cons_grp", "newCoroId": "cons_beta"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "cons_alpha", "message": {"tag": "alpha"}}),
            ("coro.resume", {"coroId": "cons_beta", "message": {"tag": "beta"}}),
            ("coro.close", {"coroId": "cons_alpha"}),
            ("coro.close", {"coroId": "cons_beta"}),
            ("coro.yield", {"value": {"readyToPublish": True}}),
            ("http.request", {"method": "POST", "url": "https://sink.kombu.test/ack", "body": "{\"tags\":[\"alpha\",\"beta\"]}"}),
            ("coro.resume", {"coroId": "broker_root", "message": {"acked": 2, "published": True}}),
            ("coro.close", {"coroId": "cons_grp"}),
            ("coro.close", {"coroId": "broker_root"}),
            ("fs.writeText", {"path": "queue/drained.json", "content": "{\"tags\":[\"alpha\",\"beta\"],\"drained\":true}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18]
        exp_ret = {"exchange": "events.topic", "tags": ["alpha", "beta"], "drained": True}
        harness = (
            f"# 3-level Kombu broker/consumer coro + proc.exec + HTTP + yield + handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)}\n"
            f"EXPECTED_RETURN = {json.dumps(exp_ret)}\n"
        )
        def _neg_10(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "queue/in.json"}))
            r = sess.step(_tool_call_msg("n1", "http.request", {"method": "GET", "url": "https://nope.test/x"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="train", subtrack="nested3_coro_procexec_http_handover", language="python",
            prompt=f"Execute the 3-level broker/consumer coroutine pipeline in `broker.py` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `queue/in.json`, extract unique tags via `proc.exec`, orchestrate `broker_root` -> `cons_grp` -> forked `cons_alpha`/`cons_beta`, inspect via `coro.list`, yield, optionally compact via `context.handover`, POST acks to `https://sink.kombu.test/ack`, write `queue/drained.json`, close all coroutines, and return the summary.",
            files={"broker.py": harness, **up}, entry="broker.py",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.yield", "coro.list", "coro.close", "fs.readText", "fs.writeText", "proc.exec", "http.request"],
            initial_world={
                "coro": coro_spec,
                "fs": {"queue/in.json": "[{\"tag\":\"beta\"},{\"tag\":\"alpha\"},{\"tag\":\"beta\"}]\n"},
                "posixFs": True,
                "allowedProcesses": [proc_cmd],
                "responses": [{"request": {"method": "POST", "url": "https://sink.kombu.test/ack", "body": "{\"tags\":[\"alpha\",\"beta\"]}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ok\":true}"}}],
            },
            visible_world={"ossRepo": slug, "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_10,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=13,
            handover_state="Closed cons_alpha and cons_beta and yielded readyToPublish. Next: POST ack to sink.kombu.test/ack, finalize broker_root, close parents, write queue/drained.json.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 10/14] train depth=2 coro+mq    {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # =========================================================================
    # DEV SPLIT (4 tasks: 10A-11 .. 10A-14)
    # =========================================================================

    # -------------------------------------------------------------------------
    # 10A-11 (dev, Rust): actix/actix — 3-level actor-arbiter coro + SQLite + proc.exec + coro.list + handover
    # -------------------------------------------------------------------------
    slug = "actix/actix"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1500, preferred_names=("actor.rs", "arbiter.rs", "address"))
        tid = f"s10-w10-t10a-11-coro-actix-{slug_id(slug).replace('_', '-')}"
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import json; cfg=json.load(open('cfg/actors.json')); print(json.dumps({'cap': sum(cfg['mailboxes'])}))"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "sys_arbiter": [
                    {"matchMessage": {"cmd": "boot_arbiter", "cap": 64}, "output": {"arbiterId": 1}, "done": False},
                    {"matchMessage": {"cmd": "shutdown", "processed": 2}, "output": {"clean": True}, "done": True},
                ],
                "actor_sup": [
                    {"matchMessage": {"cmd": "spawn_pool"}, "output": {"strategy": "one_for_one"}, "done": False},
                    {"matchMessage": {"actor": "ingest", "msg": "m1"}, "output": {"ok": 1}, "done": True},
                    {"matchMessage": {"actor": "index", "msg": "m2"}, "output": {"ok": 1}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readText", {"path": "cfg/actors.json"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "sys_arbiter", "role": "arbiter", "program": "sys_arbiter", "kbFamily": "actix_rt", "init": {"cap": 64}}),
            ("coro.resume", {"coroId": "sys_arbiter", "message": {"cmd": "boot_arbiter", "cap": 64}}),
            ("coro.spawn", {"coroId": "sup_1", "parentId": "sys_arbiter", "role": "supervisor", "program": "actor_sup", "kbFamily": "actix_rt", "init": {"children": 2}}),
            ("coro.resume", {"coroId": "sup_1", "message": {"cmd": "spawn_pool"}}),
            ("coro.fork", {"coroId": "sup_1", "newCoroId": "act_ingest"}),
            ("coro.fork", {"coroId": "sup_1", "newCoroId": "act_index"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "act_ingest", "message": {"actor": "ingest", "msg": "m1"}}),
            ("coro.resume", {"coroId": "act_index", "message": {"actor": "index", "msg": "m2"}}),
            ("coro.close", {"coroId": "act_ingest"}),
            ("coro.close", {"coroId": "act_index"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO mailbox_log (actor, msg) VALUES ('ingest', 'm1'), ('index', 'm2');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS processed FROM mailbox_log;"}),
            ("coro.resume", {"coroId": "sys_arbiter", "message": {"cmd": "shutdown", "processed": 2}}),
            ("coro.close", {"coroId": "sup_1"}),
            ("coro.close", {"coroId": "sys_arbiter"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18, 19]
        exp_ret = {"cap": 64, "processed": 2, "clean": True}
        harness = (
            f"// 3-level Actix actor-arbiter coro + SQLite + proc.exec + handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_11(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "cfg/actors.json"}))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE mailbox_log;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="dev", subtrack="nested3_coro_actor_sqlite_procexec_handover", language="rust",
            prompt=f"Execute the 3-level nested Actix actor-arbiter + SQLite + `proc.exec` harness in `arbiter.rs` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `cfg/actors.json`, sum mailbox capacity via `proc.exec`, orchestrate `sys_arbiter` -> `sup_1` -> forked `act_ingest`/`act_index`, list active frames with `coro.list`, optionally compact via `context.handover`, persist mailbox events in SQLite, shut down cleanly, and return the summary.",
            files={"arbiter.rs": harness, **up}, entry="arbiter.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readText", "proc.exec", "db.exec", "db.query"],
            initial_world={"coro": coro_spec, "fs": {"cfg/actors.json": "{\"mailboxes\":[32,32]}\n"}, "posixFs": True, "db": {"seed_sql": "CREATE TABLE mailbox_log (actor TEXT NOT NULL, msg TEXT NOT NULL);"}, "allowedProcesses": [proc_cmd]},
            visible_world={"ossRepo": slug, "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_11,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=8,
            handover_state="Spawned sys_arbiter->sup_1->act_ingest/act_index and verified active frames via coro.list. Next: resume/close both actors, commit SQLite mailbox_log, query count, shutdown arbiter.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 11/14] dev   depth=2 coro+actix {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-12 (dev, TS): taskforcesh/bullmq — 3-level queue-flow coro + Browser DOM + Worker + Storage + coro.list
    # -------------------------------------------------------------------------
    slug = "taskforcesh/bullmq"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts",), max_files=2, max_chars_per_file=1500, preferred_names=("flow-producer", "queue.ts", "worker.ts"))
        tid = f"s10-w10-t10a-12-coro-flow-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "flow_root": [
                    {"matchMessage": {"flow": "render_report"}, "output": {"children": 2}, "done": False},
                    {"matchMessage": {"doneChildren": 2}, "output": {"status": "completed"}, "done": True},
                ],
                "flow_stage": [
                    {"matchMessage": {"stage": "fanout"}, "output": {"queued": 2}, "done": False},
                    {"matchMessage": {"job": "chart"}, "output": {"svg": "ok"}, "done": True},
                    {"matchMessage": {"job": "table"}, "output": {"rows": 12}, "done": True},
                ],
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "dashboard.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#run-flow"}},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("worker.spawn", {"workerId": "w_bull", "script": "flow-worker.js"}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "BullMQ Flow", "body": {"tag": "body", "children": [{"tag": "button", "attrs": {"id": "run-flow"}, "text": "Run"}]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "flow_root", "role": "flow_producer", "program": "flow_root", "kbFamily": "bullmq", "init": {"flow": "render_report"}}),
            ("coro.resume", {"coroId": "flow_root", "message": {"flow": "render_report"}}),
            ("coro.spawn", {"coroId": "stage_1", "parentId": "flow_root", "role": "stage", "program": "flow_stage", "kbFamily": "bullmq", "init": {"jobs": 2}}),
            ("coro.resume", {"coroId": "stage_1", "message": {"stage": "fanout"}}),
            ("coro.fork", {"coroId": "stage_1", "newCoroId": "job_chart"}),
            ("coro.fork", {"coroId": "stage_1", "newCoroId": "job_table"}),
            ("coro.list", {"role": "stage"}),
            ("coro.resume", {"coroId": "job_chart", "message": {"job": "chart"}}),
            ("coro.resume", {"coroId": "job_table", "message": {"job": "table"}}),
            ("coro.close", {"coroId": "job_chart"}),
            ("coro.close", {"coroId": "job_table"}),
            ("worker.postMessage", {"workerId": "w_bull", "data": {"chart": "ok", "rows": 12}}),
            ("storage.localSet", {"key": "flow_status", "value": "completed"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "BullMQ Flow", "body": {"tag": "body", "children": [{"tag": "div", "attrs": {"id": "status"}, "text": "completed"}]}}}),
            ("worker.terminate", {"workerId": "w_bull"}),
            ("coro.resume", {"coroId": "flow_root", "message": {"doneChildren": 2}}),
            ("coro.close", {"coroId": "stage_1"}),
            ("coro.close", {"coroId": "flow_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 12, 14, 11, 13, 15, 16, 17, 18, 19, 20, 21]
        exp_ret = {"flow": "render_report", "status": "completed", "rows": 12}
        harness = (
            f"// 3-level BullMQ FlowProducer coro + Browser DOM + Worker + Storage grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_12(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_tool_call_msg("n1", "storage.localSet", {"key": "flow_status", "value": "failed"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="dev", subtrack="nested3_coro_flow_dom_worker", language="typescript",
            prompt=f"Execute the 3-level BullMQ FlowProducer + Browser DOM/Worker/Storage harness in `flow_ui.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Mount `ev0`, handle click `ev1` by spawning `flow_root` -> `stage_1` -> forked `job_chart`/`job_table`, list stage frames via `coro.list`, update worker/storage/DOM, terminate worker, close all coroutines, and return the summary.",
            files={"flow_ui.ts": harness, **up}, entry="flow_ui.ts",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "event.recv", "dom.commit", "storage.localSet", "worker.spawn", "worker.postMessage", "worker.terminate"],
            initial_world={"coro": coro_spec, "browser": {"local": {}, "session": {}}, "events": events, "responses": []},
            visible_world={"ossRepo": slug, "browser": {"local": {}, "session": {}}},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_12,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 12/14] dev   depth=2 coro+flow  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-13 (dev, Go): temporalio/sdk-go — 3-level workflow-activity coro + HTTP 503 + SQLite + proc.exec + handover
    # -------------------------------------------------------------------------
    slug = "temporalio/sdk-go"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=2, max_chars_per_file=1500, preferred_names=("workflow.go", "activity.go", "internal_workflow"))
        tid = f"s10-w10-t10a-13-coro-wf-{slug_id(slug).replace('_', '-')}"
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import json; o=json.load(open('wf/order.json')); print(json.dumps({'total': o['qty']*o['unit']}))"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "wf_root": [
                    {"matchMessage": {"wfId": "wf-77", "total": 240}, "output": {"started": True}, "done": False},
                    {"matchMessage": {"wfId": "wf-77", "settled": True}, "output": {"status": "COMPLETED"}, "done": True},
                ],
                "act_runner": [
                    {"matchMessage": {"act": "charge", "status": 503}, "output": {"retry": True}, "done": False},
                    {"matchMessage": {"act": "charge", "status": 200}, "output": {"txnId": "tx-88"}, "done": True},
                    {"matchMessage": {"act": "reserve_inv", "qty": 4}, "output": {"reserved": 4}, "done": True},
                ],
            },
            "yieldMessages": [{"activityRetryTimerFired": True}],
        }
        calls = [
            ("fs.readText", {"path": "wf/order.json"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "wf_root", "role": "workflow", "program": "wf_root", "kbFamily": "temporal", "init": {"wfId": "wf-77"}}),
            ("coro.resume", {"coroId": "wf_root", "message": {"wfId": "wf-77", "total": 240}}),
            ("coro.spawn", {"coroId": "act_mgr", "parentId": "wf_root", "role": "activity", "program": "act_runner", "kbFamily": "temporal", "init": {"maxRetries": 3}}),
            ("http.request", {"method": "POST", "url": "https://pay.temporal.test/charge", "body": "{\"amount\":240}"}),
            ("coro.resume", {"coroId": "act_mgr", "message": {"act": "charge", "status": 503}}),
            ("coro.yield", {"value": {"activityTimer": "charge_retry_1"}}),
            ("http.request", {"method": "POST", "url": "https://pay.temporal.test/charge", "body": "{\"amount\":240}"}),
            ("coro.fork", {"coroId": "act_mgr", "newCoroId": "act_charge"}),
            ("coro.fork", {"coroId": "act_mgr", "newCoroId": "act_inv"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "act_charge", "message": {"act": "charge", "status": 200}}),
            ("coro.resume", {"coroId": "act_inv", "message": {"act": "reserve_inv", "qty": 4}}),
            ("coro.close", {"coroId": "act_charge"}),
            ("coro.close", {"coroId": "act_inv"}),
            ("db.exec", {"sql": "INSERT INTO wf_history (wf_id, event, amount) VALUES ('wf-77', 'COMPLETED', 240);"}),
            ("db.query", {"sql": "SELECT wf_id, event, amount FROM wf_history;"}),
            ("coro.resume", {"coroId": "wf_root", "message": {"wfId": "wf-77", "settled": True}}),
            ("coro.close", {"coroId": "act_mgr"}),
            ("coro.close", {"coroId": "wf_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 9, 11, 13, 15, 12, 14, 16, 17, 18, 19, 20]
        exp_ret = {"wfId": "wf-77", "total": 240, "txnId": "tx-88", "status": "COMPLETED"}
        harness = (
            f"// 3-level Temporal workflow-activity coro + HTTP 503->200 + SQLite + proc.exec + handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_13(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "wf/order.json"}))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "INSERT INTO wf_history (wf_id, event, amount) VALUES ('wf-77', 'FAILED', 0);"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="dev", subtrack="nested3_coro_http_sqlite_procexec_handover", language="go",
            prompt=f"Execute the 3-level Temporal workflow-activity pipeline in `order_wf.go` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `wf/order.json`, compute order total via `proc.exec`, spawn `wf_root` -> `act_mgr`, recover from payment HTTP 503 via `coro.yield` + retry, optionally compact via `context.handover`, fork `act_charge` and `act_inv`, list frames via `coro.list`, record history in SQLite, close all coroutines, and return the summary.",
            files={"order_wf.go": harness, **up}, entry="order_wf.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.yield", "coro.list", "coro.close", "fs.readText", "proc.exec", "http.request", "db.exec", "db.query"],
            initial_world={
                "coro": coro_spec,
                "fs": {"wf/order.json": "{\"qty\":4,\"unit\":60}\n"},
                "posixFs": True,
                "db": {"seed_sql": "CREATE TABLE wf_history (wf_id TEXT NOT NULL, event TEXT NOT NULL, amount INTEGER NOT NULL);"},
                "allowedProcesses": [proc_cmd],
                "faultRules": [{"kind": "http_status_override", "url": "https://pay.temporal.test/charge", "at_call_index": 0, "status": 503, "body": "{\"err\":\"timeout\"}"}],
                "responses": [{"request": {"method": "POST", "url": "https://pay.temporal.test/charge", "body": "{\"amount\":240}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"txnId\":\"tx-88\"}"}}],
            },
            visible_world={"ossRepo": slug, "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_13,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=7,
            handover_state="Computed total=240, handled 503 from pay.temporal.test/charge and yielded retry timer. Next: retry POST (200), fork act_charge & act_inv, coro.list, resume/close branches, write wf_history SQLite row, finalize wf_root.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 13/14] dev   depth=2 coro+wf    {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 10A-14 (dev, WASM/C): bytecodealliance/wasm-micro-runtime — 3-level WAMR coro + stripped WASM + SQLite + handover
    # -------------------------------------------------------------------------
    slug = "bytecodealliance/wasm-micro-runtime"
    with clone_strict_oss_repo_w10(slug, "Apache-2.0", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".c", ".h"), max_files=2, max_chars_per_file=1400, preferred_names=("wasm_runtime", "wasm_interp", "wasm_export.h"))
        tid = f"s10-w10-t10a-14-coro-wamr-{slug_id(slug).replace('_', '-')}"
        wat_src = """(module
  (func $crc_step (param i32 i32) (result i32)
    local.get 0
    i32.const 7
    i32.mul
    local.get 1
    i32.add)
  (func (export "fold") (param i32 i32) (result i32)
    local.get 0
    local.get 1
    call $crc_step)
)
"""
        stripped_bytes, stripped_b64 = compile_and_strip_wat(wat_src)
        coro_spec = {
            "scripts": {
                "wamr_host": [
                    {"matchMessage": {"cmd": "instantiate", "bytes": len(stripped_bytes)}, "output": {"modId": "m0"}, "done": False},
                    {"matchMessage": {"cmd": "finalize", "sum": 170}, "output": {"verified": True}, "done": True},
                ],
                "wamr_inst": [
                    {"matchMessage": {"cmd": "warm"}, "output": {"heap": 4096}, "done": False},
                    {"matchMessage": {"lane": 0, "acc": 3, "x": 11}, "output": {"out": 32}, "done": True},
                    {"matchMessage": {"lane": 1, "acc": 19, "x": 5}, "output": {"out": 138}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/wamr_stripped.wasm"}),
            ("coro.spawn", {"coroId": "wamr_host", "role": "runtime", "program": "wamr_host", "kbFamily": "wamr", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "wamr_host", "message": {"cmd": "instantiate", "bytes": len(stripped_bytes)}}),
            ("coro.spawn", {"coroId": "inst_0", "parentId": "wamr_host", "role": "instance", "program": "wamr_inst", "kbFamily": "wamr", "init": {"modId": "m0"}}),
            ("coro.resume", {"coroId": "inst_0", "message": {"cmd": "warm"}}),
            ("coro.fork", {"coroId": "inst_0", "newCoroId": "lane_0"}),
            ("coro.fork", {"coroId": "inst_0", "newCoroId": "lane_1"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "lane_0", "message": {"lane": 0, "acc": 3, "x": 11}}),
            ("coro.resume", {"coroId": "lane_1", "message": {"lane": 1, "acc": 19, "x": 5}}),
            ("coro.close", {"coroId": "lane_0"}),
            ("coro.close", {"coroId": "lane_1"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO lane_out (lane, val) VALUES (0, 32), (1, 138);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT SUM(val) AS sum_val FROM lane_out;"}),
            ("coro.resume", {"coroId": "wamr_host", "message": {"cmd": "finalize", "sum": 170}}),
            ("coro.close", {"coroId": "inst_0"}),
            ("coro.close", {"coroId": "wamr_host"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 6, 5, 7, 9, 11, 8, 10, 12, 13, 14, 15, 16, 17, 18]
        exp_ret = {"wasmBytes": len(stripped_bytes), "sum": 170, "verified": True}
        harness = (
            f";; 3-level WAMR stripped-WASM coro + SQLite + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f";; STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f";; EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_14(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/wamr_stripped.wasm"}))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "INSERT INTO lane_out (lane, val) VALUES (0, 0);"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_10a(
            row_id=tid, split="dev", subtrack="nested3_coro_wamr_wasm_sqlite_handover", language="wasm",
            prompt=f"Execute the 3-level nested WAMR stripped-WASM + SQLite coroutine pipeline in `wamr_pipe.wat` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `bin/wamr_stripped.wasm`, spawn `wamr_host` -> child `inst_0` -> forked `lane_0`/`lane_1`, list frames via `coro.list`, optionally compact via `context.handover`, commit lane outputs in SQLite, aggregate sum, finalize `wamr_host`, close all coroutines, and return the summary.",
            files={"wamr_pipe.wat": harness, "disasm/wamr.wat": wat_src, **up}, entry="wamr_pipe.wat",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readBytes", "db.exec", "db.query"],
            initial_world={"coro": coro_spec, "binaryFs": {"bin/wamr_stripped.wasm": stripped_b64}, "db": {"seed_sql": "CREATE TABLE lane_out (lane INTEGER PRIMARY KEY, val INTEGER NOT NULL);"}},
            visible_world={"ossRepo": slug, "binaryFiles": ["bin/wamr_stripped.wasm"], "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_14,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "wasm_stripped_bytes": len(stripped_bytes)},
            dag_commute_swap=swap_idx,
            handover_after_idx=7,
            handover_state="Instantiated wamr_host->inst_0->lane_0/lane_1 and verified coro.list. Next: resume/close lanes (32, 138), commit SQLite lane_out, query sum=170, finalize wamr_host, close parents.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [10A 14/14] dev   depth=2 coro+wamr  {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return train_rows, dev_rows, verif_log
