"""Track 13A — 7 Dynamic Fan-Out/Fan-In + Cancellation `coro.*` Pool Bridge Tasks
(`5` train / `2` dev -> `bridge_train.jsonl`, `bridge_dev.jsonl`).

Runtime: `ReactiveSession` (`7/7 GOLD PASS`, `7/7 NEG REJECT`, depth>=2 fan-out/fan-in
with explicit `coro.close` cancellation + `coro.list` pool inspection, live SQLite
`SAVEPOINT` & HTTP `429`/`503` fault recovery, `context.handover` explicitly declared
in `operations` & `tool_declare` and verified live, DAG commutativity + causal rejection).

7 Unique Pinned-SHA Real OSS Async/Actor/Workflow/Queue/Scheduler Repos:
  13A-01 (train, Go,     MIT):          `temporalio/temporal`     — Workflow activity fan-out/quorum cancel + SQLite SAVEPOINT + handover
  13A-02 (train, Python, BSD-3-Clause): `dask/distributed`        — Work-stealing fan-out/speculative cancel + HTTP 429->503->200 + handover
  13A-03 (train, Go,     Apache-2.0):   `asynkron/protoactor-go`  — Actor supervisor tree fan-out/cancel + SQLite SAVEPOINT + peer DB + handover
  13A-04 (train, Rust,   MIT):          `slawlor/ractor`          — Actor quorum fan-out/cancel + HTTP 503->200 + FS checkpoint + handover
  13A-05 (train, Python, LGPL-3.0):     `Bogdanp/dramatiq`        — Broker dead-letter SAVEPOINT + HTTP 429->200 + speculative cancel + handover
  13A-06 (dev,   Go,     MPL-2.0):      `hashicorp/nomad`         — Multi-region allocation preemption cancel + SQLite SAVEPOINT + HTTP 429->503->200 + handover
  13A-07 (dev,   Go,     Apache-2.0):   `argoproj/argo-workflows` — DAG step fan-out + fail-fast sibling cancel + SQLite SAVEPOINT + HTTP 503->200 + handover
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage13_wave13_common import (
    LINEAGE,
    TRACK13A_NAME,
    normalize_repo_url,
    rss_mib,
    slug_id,
    sparse_clone_oss_repo,
    track_peak_rss,
    upstream_text_map,
)
from tinker_js.runner import _messages_declare_tool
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


def _record_and_verify_bridge_13a(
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
    handover_after_idx: int,
    allow_rejected_indices: set[int] | None = None,
    handover_state: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record effects via live ReactiveHost, verify fan-out/cancel coro pool, handover declaration,
    live handover execution, DAG commutativity + causal rejection, and NEG reject."""
    if "context.handover" not in declared_tools:
        raise RuntimeError(f"{row_id}: context.handover MUST be declared explicitly in declared_tools")
    for req_op in ("coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close"):
        if req_op not in declared_tools:
            raise RuntimeError(f"{row_id}: missing required coro op {req_op} in declared_tools")

    allow_rej = allow_rejected_indices or set()
    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    max_depth_seen = 0
    coro_list_count = 0
    coro_close_count = 0
    coro_fork_count = 0
    rejected_count = 0
    try:
        for idx, (op, arg) in enumerate(calls):
            res = host.call(op, copy.deepcopy(arg))
            if isinstance(res, tuple):
                status, value = res
            else:
                status, value = "fulfilled", res
            if status != "fulfilled":
                if idx not in allow_rej:
                    raise RuntimeError(f"{row_id}: unexpected rejection at call {idx} ({op}): {value}")
                rejected_count += 1
            if op in ("coro.spawn", "coro.fork") and isinstance(value, dict):
                max_depth_seen = max(max_depth_seen, int(value.get("depth", 0)))
            if op == "coro.fork":
                coro_fork_count += 1
            if op == "coro.list":
                coro_list_count += 1
            if op == "coro.close":
                coro_close_count += 1
            eff: dict[str, Any] = {
                "operation": op,
                "arguments": [copy.deepcopy(arg)],
                "result": copy.deepcopy(value),
            }
            if status != "fulfilled":
                eff["status"] = status
            expected_effects.append(eff)
            host.advance_peer(operation=op)
        expected_final_world = host.snapshot()
        peer_triggered = len(host.peer_log)
        faults_triggered = len(host.faults.triggered_faults)
    finally:
        host.close()

    if max_depth_seen < 2 or coro_fork_count < 3 or coro_list_count < 2 or coro_close_count < 3:
        raise RuntimeError(
            f"{row_id}: weak fan-out/cancel coro coverage: depth={max_depth_seen} "
            f"forks={coro_fork_count} lists={coro_list_count} closes={coro_close_count}"
        )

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

    # 1. Authoritative GOLD replay via verified_messages + explicit operations/tool_declare handover check
    messages = verified_messages(task, entry)
    if len(messages) < 10:
        raise RuntimeError(f"{row_id}: verified_messages too short ({len(messages)})")
    user_payload = json.loads(messages[2]["content"])
    if "context.handover" not in user_payload.get("operations", []):
        raise RuntimeError(f"{row_id}: context.handover missing from user operations!")
    if not _messages_declare_tool(messages, "context.handover"):
        raise RuntimeError(f"{row_id}: context.handover missing from tool_declare!")

    # 2. Live context.handover verification in ReactiveSession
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
                    "state": handover_state or f"Completed {i + 1} effects with pool cancellation; resuming {entry}.",
                    "load": [{"path": f"src://{entry}", "mode": "file"}],
                    "drop_previous_code": True,
                }
                r_ho = hsess.step(_tool_call_msg("h_ho", "context.handover", ho_arg))
                if r_ho["done"] or not r_ho.get("compacted") or r_ho.get("handoverCount") != 1:
                    raise RuntimeError(f"{row_id}: context.handover failed: {r_ho}")
        r_fin = hsess.step(_complete_msg(expected_return))
        if not (r_fin["done"] and r_fin["grade"]["success"] and r_fin["grade"]["handoverCount"] == 1):
            raise RuntimeError(f"{row_id}: handover gold completion failed: {r_fin['grade']}")
    finally:
        hsess.close()

    # 3. Causal DAG commutativity + causal violation rejection
    swapped = [expected_effects[i] for i in dag_commute_swap]
    res_commute = grade_causal_effect_trace(swapped, expected_effects)
    if not res_commute["passed"]:
        raise RuntimeError(f"{row_id}: fan-out sibling branches failed DAG commutativity: {res_commute}")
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

    track_peak_rss()
    row = {
        "id": row_id,
        "task_id": row_id,
        "language": language,
        "split": split,
        "track": TRACK13A_NAME,
        "subtrack": subtrack,
        "lineage": LINEAGE,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "task": task,
        "metadata": {
            **metadata,
            "max_coro_depth": max_depth_seen,
            "coro_fork_count": coro_fork_count,
            "coro_list_count": coro_list_count,
            "coro_close_count": coro_close_count,
            "faults_triggered": faults_triggered,
            "peer_mutations_triggered": peer_triggered,
            "rejected_effects": rejected_count,
            "handover_enabled": True,
            "handover_verified": True,
        },
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": "13A-bridge",
        "subtrack": subtrack,
        "split": split,
        "env_type": "ReactiveSession",
        "language": language,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "upstream_source_files": metadata.get("upstream_source_files", 0),
        "temp_clone_mib": metadata.get("temp_clone_mib", 0.0),
        "gold_passed": True,
        "neg_rejected": True,
        "effects": len(expected_effects),
        "max_coro_depth": max_depth_seen,
        "coro_fork_count": coro_fork_count,
        "coro_list_count": coro_list_count,
        "coro_close_count": coro_close_count,
        "faults_triggered": faults_triggered,
        "peer_mutations_triggered": peer_triggered,
        "handover_verified": True,
        "dag_commute_passed": True,
        "causal_violation_rejected": True,
    }
    return row, stats


def mine_track_13a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 13A (7 dynamic fan-out/fan-in + cancellation coro bridge tasks: 5 train / 2 dev)."""
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 13A] Mining 7 Dynamic Fan-Out/Fan-In + Cancellation Coro Bridge Tasks (5 train / 2 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 13A-01 (train, Go, MIT): temporalio/temporal
    # Durable workflow fan-out (3 activities), quorum cancel of slow branch via coro.close,
    # SQLite SAVEPOINT/ROLLBACK TO constraint recovery + context.handover
    # -------------------------------------------------------------------------
    slug = "temporalio/temporal"
    with sparse_clone_oss_repo(
        slug, "MIT", exts=(".go",), preferred_prefixes=("service/history/", "service/matching/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s13-w13-t13a-01-fanout-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "wf_coord": [
                    {"matchMessage": {"cmd": "start_wf", "runId": "run-701"}, "output": {"state": "fanned_out"}, "done": False},
                    {"matchMessage": {"cmd": "finalize", "quorum": 2, "cancelled": "act_c", "committed": 2}, "output": {"wfStatus": "COMPLETED"}, "done": True},
                ],
                "act_pool": [
                    {"matchMessage": {"act": "charge_a", "amount": 120}, "output": {"ok": True, "receipt": "rcpt-a"}, "done": True},
                    {"matchMessage": {"act": "reserve_b", "sku": "k9"}, "output": {"ok": True, "hold": "h-b"}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "wf_coord", "role": "workflow_coord", "program": "wf_coord", "kbFamily": "temporal_wf", "init": {"runId": "run-701"}}),
            ("coro.resume", {"coroId": "wf_coord", "message": {"cmd": "start_wf", "runId": "run-701"}}),
            ("coro.spawn", {"coroId": "act_pool", "parentId": "wf_coord", "role": "activity_worker", "program": "act_pool", "kbFamily": "temporal_wf", "init": {"quorum": 2}}),
            ("coro.fork", {"coroId": "act_pool", "newCoroId": "act_a"}),
            ("coro.fork", {"coroId": "act_pool", "newCoroId": "act_b"}),
            ("coro.fork", {"coroId": "act_pool", "newCoroId": "act_c"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "act_a", "message": {"act": "charge_a", "amount": 120}}),
            ("coro.resume", {"coroId": "act_b", "message": {"act": "reserve_b", "sku": "k9"}}),
            # Quorum reached -> cancel slow speculative branch act_c without resuming it
            ("coro.close", {"coroId": "act_c"}),
            ("coro.close", {"coroId": "act_a"}),
            ("coro.close", {"coroId": "act_b"}),
            ("coro.list", {"includeClosed": True}),
            # Durable history commit with SQLite SAVEPOINT recovery on UNIQUE constraint fault
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO wf_events (event_id, kind, status) VALUES (1, 'charge_a', 'ok');"}),
            ("db.exec", {"sql": "SAVEPOINT sp_ev2;"}),
            ("db.exec", {"sql": "INSERT INTO wf_events (event_id, kind, status) VALUES (2, 'reserve_b', 'ok');"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_ev2;"}),
            ("db.exec", {"sql": "INSERT INTO wf_events (event_id, kind, status) VALUES (2, 'reserve_b', 'ok');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS cnt FROM wf_events;"}),
            ("fs.writeText", {"path": "out/temporal_run701.json", "content": "{\"runId\":\"run-701\",\"quorum\":2,\"cancelled\":[\"act_c\"],\"events\":2}\n"}),
            ("coro.resume", {"coroId": "wf_coord", "message": {"cmd": "finalize", "quorum": 2, "cancelled": "act_c", "committed": 2}}),
            ("coro.close", {"coroId": "act_pool"}),
            ("coro.close", {"coroId": "wf_coord"}),
        ]
        # Independent sibling forks (3,4) & sibling resumes (7,8) commute
        swap_idx = [0, 1, 2, 4, 3, 5, 6, 8, 7, 9, 11, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
        exp_ret = {"runId": "run-701", "quorum": 2, "cancelled": ["act_c"], "events": 2, "wfStatus": "COMPLETED"}
        harness = f"// Temporal workflow fan-out/quorum-cancel + SAVEPOINT recovery ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_01(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"runId": "run-701", "quorum": 3}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_13a(
            row_id=tid, split="train", subtrack="temporal_fanout_quorum_cancel_savepoint", language="go",
            prompt=(
                f"Execute the durable workflow fan-out and quorum-cancellation coordinator in `wf_pool.go` "
                f"grounded in `{slug}` (`{prov['license']}`). Spawn `wf_coord` and `act_pool`, fork 3 depth-2 "
                f"activity branches (`act_a`, `act_b`, `act_c`), inspect active pool with `coro.list`, complete "
                f"quorum on `act_a` and `act_b`, cancel slow branch `act_c` via `coro.close`, verify pool state "
                f"with `coro.list(includeClosed=true)`, recover from the injected `SQLITE_CONSTRAINT` fault on "
                f"event 2 via `ROLLBACK TO SAVEPOINT sp_ev2`, persist `out/temporal_run701.json`, and return the summary. "
                f"`context.handover` is available in `operations` for context compaction."
            ),
            files={"wf_pool.go": harness, **up}, entry="wf_pool.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE wf_events (event_id INTEGER PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "wf_events", "sql_pattern": "VALUES \\(2,", "at_call_index": 0, "constraint": "UNIQUE"}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "fanout_quorum_cancel+savepoint"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_01,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={16}, handover_after_idx=12,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [13A 01/07] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13A-02 (train, Python, BSD-3-Clause): dask/distributed
    # Dynamic work-stealing fan-out + speculative loser cancel + HTTP 429->503->200 + handover
    # -------------------------------------------------------------------------
    slug = "dask/distributed"
    with sparse_clone_oss_repo(
        slug, "BSD-3-Clause", exts=(".py",), preferred_prefixes=("distributed/scheduler.py", "distributed/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s13-w13-t13a-02-fanout-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "dask_sched": [
                    {"matchMessage": {"cmd": "dispatch_graph", "graph": "g-88"}, "output": {"workers": 3}, "done": False},
                    {"matchMessage": {"cmd": "graph_done", "published": True, "cancelled": 1}, "output": {"status": "finished"}, "done": True},
                ],
                "dask_wrk": [
                    {"matchMessage": {"shard": 0, "op": "reduce"}, "output": {"sum": 410}, "done": True},
                    {"matchMessage": {"shard": 1, "op": "reduce"}, "output": {"sum": 590}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "dask_sched", "role": "scheduler", "program": "dask_sched", "kbFamily": "dask_dag", "init": {"graph": "g-88"}}),
            ("coro.resume", {"coroId": "dask_sched", "message": {"cmd": "dispatch_graph", "graph": "g-88"}}),
            ("coro.spawn", {"coroId": "dask_wrk", "parentId": "dask_sched", "role": "worker_tpl", "program": "dask_wrk", "kbFamily": "dask_dag", "init": {"steal": True}}),
            ("coro.fork", {"coroId": "dask_wrk", "newCoroId": "w_fast0"}),
            ("coro.fork", {"coroId": "dask_wrk", "newCoroId": "w_fast1"}),
            ("coro.fork", {"coroId": "dask_wrk", "newCoroId": "w_spec_dup"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "w_fast0", "message": {"shard": 0, "op": "reduce"}}),
            ("coro.resume", {"coroId": "w_fast1", "message": {"shard": 1, "op": "reduce"}}),
            # Cancel speculative duplicate worker before publishing
            ("coro.close", {"coroId": "w_spec_dup"}),
            ("coro.close", {"coroId": "w_fast0"}),
            ("coro.close", {"coroId": "w_fast1"}),
            ("coro.list", {"includeClosed": True}),
            # Publish aggregate to coordinator HTTP API across 429 -> 503 -> 200
            ("http.request", {"method": "POST", "url": "https://sched.dask.test/v1/graphs/g-88", "body": "{\"total\":1000}"}),  # 429
            ("time.sleep", {"ms": 150}),
            ("http.request", {"method": "POST", "url": "https://sched.dask.test/v1/graphs/g-88", "body": "{\"total\":1000}"}),  # 503
            ("time.sleep", {"ms": 300}),
            ("http.request", {"method": "POST", "url": "https://sched.dask.test/v1/graphs/g-88", "body": "{\"total\":1000}"}),  # 200
            ("fs.writeText", {"path": "out/dask_g88.json", "content": "{\"graph\":\"g-88\",\"total\":1000,\"cancelled\":[\"w_spec_dup\"],\"attempts\":3}\n"}),
            ("coro.resume", {"coroId": "dask_sched", "message": {"cmd": "graph_done", "published": True, "cancelled": 1}}),
            ("coro.close", {"coroId": "dask_wrk"}),
            ("coro.close", {"coroId": "dask_sched"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 5, 6, 8, 7, 9, 11, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        exp_ret = {"graph": "g-88", "total": 1000, "cancelled": ["w_spec_dup"], "httpAttempts": 3, "status": "finished"}
        harness = f"# Dask distributed work-stealing fan-out/cancel + HTTP 429->503->200 ({slug}, {prov['license']})\n# STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n# EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_02(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"graph": "g-88", "httpAttempts": 1}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_13a(
            row_id=tid, split="train", subtrack="dask_worksteal_cancel_http_429_503", language="python",
            prompt=(
                f"Execute the dynamic work-stealing fan-out and speculative-cancellation pipeline in `dask_pool.py` "
                f"grounded in `{slug}` (`{prov['license']}`). Fan out 3 depth-2 workers (`w_fast0`, `w_fast1`, `w_spec_dup`), "
                f"inspect the active pool, complete both primary shards (`sum=410` and `sum=590`), cancel the redundant "
                f"`w_spec_dup` branch via `coro.close`, audit closed frames via `coro.list(includeClosed=true)`, publish the "
                f"aggregate across cascading HTTP `429 -> 503 -> 200` with `time.sleep` backoffs, write `out/dask_g88.json`, "
                f"and return the summary. Use `context.handover` when compacting."
            ),
            files={"dask_pool.py": harness, **up}, entry="dask_pool.py",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "http.request", "time.sleep", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1720000000000},
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://sched.dask.test/v1/graphs/g-88", "at_call_index": 0, "status": 429, "body": "{\"err\":\"rate_limit\"}"},
                    {"kind": "http_status_override", "url": "https://sched.dask.test/v1/graphs/g-88", "at_call_index": 0, "status": 503, "body": "{\"err\":\"overloaded\"}"},
                ],
                "responses": [{"request": {"method": "POST", "url": "https://sched.dask.test/v1/graphs/g-88", "body": "{\"total\":1000}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ack\":true}"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "fanout_spec_cancel+http429_503"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_02,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, handover_after_idx=12,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [13A 02/07] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13A-03 (train, Go, Apache-2.0): asynkron/protoactor-go
    # Actor supervisor tree fan-out + poison-pill cancel + SQLite SAVEPOINT + peer DB + handover
    # -------------------------------------------------------------------------
    slug = "asynkron/protoactor-go"
    with sparse_clone_oss_repo(
        slug, "Apache-2.0", exts=(".go",), preferred_prefixes=("actor/", "router/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s13-w13-t13a-03-fanout-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "sup_root": [
                    {"matchMessage": {"cmd": "boot_router", "poolSize": 4}, "output": {"routerReady": True}, "done": False},
                    {"matchMessage": {"cmd": "reconcile", "dbRows": 3, "evicted": 2}, "output": {"healthy": True}, "done": True},
                ],
                "actor_tpl": [
                    {"matchMessage": {"msg": "ingest", "part": 0}, "output": {"processed": 50}, "done": True},
                    {"matchMessage": {"msg": "ingest", "part": 1}, "output": {"processed": 70}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "sup_root", "role": "supervisor", "program": "sup_root", "kbFamily": "protoactor", "init": {"strategy": "one_for_one"}}),
            ("coro.resume", {"coroId": "sup_root", "message": {"cmd": "boot_router", "poolSize": 4}}),
            ("coro.spawn", {"coroId": "actor_tpl", "parentId": "sup_root", "role": "router_actor", "program": "actor_tpl", "kbFamily": "protoactor", "init": {"mailbox": "bounded"}}),
            ("coro.fork", {"coroId": "actor_tpl", "newCoroId": "act_p0"}),
            ("coro.fork", {"coroId": "actor_tpl", "newCoroId": "act_p1"}),
            ("coro.fork", {"coroId": "actor_tpl", "newCoroId": "act_stale2"}),
            ("coro.fork", {"coroId": "actor_tpl", "newCoroId": "act_stale3"}),
            ("coro.list", {"includeClosed": False}),
            # Poison-pill cancel 2 stale actors while active actors process partitions 0 and 1
            ("coro.close", {"coroId": "act_stale2"}),
            ("coro.close", {"coroId": "act_stale3"}),
            ("coro.resume", {"coroId": "act_p0", "message": {"msg": "ingest", "part": 0}}),
            ("coro.resume", {"coroId": "act_p1", "message": {"msg": "ingest", "part": 1}}),
            ("coro.close", {"coroId": "act_p0"}),
            ("coro.close", {"coroId": "act_p1"}),
            ("coro.list", {"includeClosed": True}),
            # Persist offsets with SQLite SAVEPOINT fault recovery + concurrent peer insert
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO offsets (pid, count) VALUES (0, 50);"}),
            ("db.exec", {"sql": "SAVEPOINT sp_p1;"}),
            ("db.exec", {"sql": "INSERT INTO offsets (pid, count) VALUES (1, 70);"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_p1;"}),
            ("db.exec", {"sql": "INSERT INTO offsets (pid, count) VALUES (1, 70);"}),
            ("db.exec", {"sql": "COMMIT;"}),  # peer injects pid=99 count=30
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(count) AS total FROM offsets;"}),
            ("fs.writeText", {"path": "out/protoactor_offsets.json", "content": "{\"rows\":3,\"total\":150,\"cancelled\":[\"act_stale2\",\"act_stale3\"]}\n"}),
            ("coro.resume", {"coroId": "sup_root", "message": {"cmd": "reconcile", "dbRows": 3, "evicted": 2}}),
            ("coro.close", {"coroId": "actor_tpl"}),
            ("coro.close", {"coroId": "sup_root"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 6, 5, 7, 9, 8, 11, 10, 13, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
        exp_ret = {"rows": 3, "total": 150, "cancelled": ["act_stale2", "act_stale3"], "peerInjected": True}
        harness = f"// ProtoActor supervisor fan-out/cancel + SAVEPOINT + peer DB ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_03(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE offsets;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_13a(
            row_id=tid, split="train", subtrack="protoactor_supervisor_cancel_savepoint_peerdb", language="go",
            prompt=(
                f"Execute the actor supervisor pool in `supervisor_pool.go` grounded in `{slug}` (`{prov['license']}`). "
                f"Fork 4 depth-2 worker actors from `actor_tpl`, poison-pill cancel `act_stale2` and `act_stale3` via "
                f"`coro.close`, process partitions 0 and 1, audit closed frames via `coro.list`, commit offsets to SQLite "
                f"recovering from the `SQLITE_CONSTRAINT` fault on `pid=1` via `SAVEPOINT sp_p1`, observe the peer DB "
                f"insert (`pid=99, count=30`), write `out/protoactor_offsets.json`, and return the reconciled summary."
            ),
            files={"supervisor_pool.go": harness, **up}, entry="supervisor_pool.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE offsets (pid INTEGER PRIMARY KEY, count INTEGER NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "offsets", "sql_pattern": "VALUES \\(1,", "at_call_index": 0, "constraint": "UNIQUE"}],
                "peerMutations": [{"afterCall": "db.exec", "occurrence": 7, "mutation": {"operation": "db.exec", "sql": "INSERT INTO offsets (pid, count) VALUES (99, 30);"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "actor_cancel+savepoint+peer_db"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_03,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={18}, handover_after_idx=14,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [13A 03/07] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13A-04 (train, Rust, MIT): slawlor/ractor
    # Actor quorum fan-out/cancel + HTTP 503->200 + peer FS config update + handover
    # -------------------------------------------------------------------------
    slug = "slawlor/ractor"
    with sparse_clone_oss_repo(
        slug, "MIT", exts=(".rs",), preferred_prefixes=("ractor/src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s13-w13-t13a-04-fanout-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "rac_sup": [
                    {"matchMessage": {"cmd": "spawn_quorum", "need": 2}, "output": {"spawned": True}, "done": False},
                    {"matchMessage": {"cmd": "quorum_commit", "cfgEpoch": 2, "cancelled": 1}, "output": {"committed": True}, "done": True},
                ],
                "rac_peer": [
                    {"matchMessage": {"vote": "r1", "term": 5}, "output": {"granted": True}, "done": True},
                    {"matchMessage": {"vote": "r2", "term": 5}, "output": {"granted": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "rac_sup", "role": "ractor_sup", "program": "rac_sup", "kbFamily": "ractor_q", "init": {"term": 5}}),
            ("coro.resume", {"coroId": "rac_sup", "message": {"cmd": "spawn_quorum", "need": 2}}),
            ("coro.spawn", {"coroId": "rac_peer", "parentId": "rac_sup", "role": "replica_actor", "program": "rac_peer", "kbFamily": "ractor_q", "init": {"term": 5}}),
            ("coro.fork", {"coroId": "rac_peer", "newCoroId": "rep_1"}),
            ("coro.fork", {"coroId": "rac_peer", "newCoroId": "rep_2"}),
            ("coro.fork", {"coroId": "rac_peer", "newCoroId": "rep_3_lag"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "rep_1", "message": {"vote": "r1", "term": 5}}),
            ("coro.resume", {"coroId": "rep_2", "message": {"vote": "r2", "term": 5}}),
            ("coro.close", {"coroId": "rep_3_lag"}),
            ("coro.close", {"coroId": "rep_1"}),
            ("coro.close", {"coroId": "rep_2"}),
            ("coro.list", {"includeClosed": True}),
            # Notify leader registry across HTTP 503 -> 200; peer rotates cfg/cluster.toml on first attempt
            ("http.request", {"method": "PUT", "url": "https://cluster.ractor.test/v1/leader/term5", "body": "{\"votes\":2}"}),  # 503 + peer FS update
            ("fs.readText", {"path": "cfg/cluster.toml"}),
            ("time.sleep", {"ms": 200}),
            ("http.request", {"method": "PUT", "url": "https://cluster.ractor.test/v1/leader/term5", "body": "{\"votes\":2,\"epoch\":2}"}),  # 200
            ("fs.writeText", {"path": "out/ractor_quorum.json", "content": "{\"term\":5,\"votes\":2,\"epoch\":2,\"cancelled\":[\"rep_3_lag\"]}\n"}),
            ("coro.resume", {"coroId": "rac_sup", "message": {"cmd": "quorum_commit", "cfgEpoch": 2, "cancelled": 1}}),
            ("coro.close", {"coroId": "rac_peer"}),
            ("coro.close", {"coroId": "rac_sup"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 5, 6, 8, 7, 9, 11, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        exp_ret = {"term": 5, "votes": 2, "cfgEpoch": 2, "cancelled": ["rep_3_lag"], "committed": True}
        harness = f"// Ractor quorum fan-out/cancel + HTTP 503->200 + peer FS ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_04(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"term": 5, "cfgEpoch": 1}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_13a(
            row_id=tid, split="train", subtrack="ractor_quorum_cancel_http503_peerfs", language="rust",
            prompt=(
                f"Execute the Rust actor quorum coordinator in `quorum_actor.rs` grounded in `{slug}` (`{prov['license']}`). "
                f"Fork 3 replica actors (`rep_1`, `rep_2`, `rep_3_lag`), gather 2 votes, cancel `rep_3_lag` via `coro.close`, "
                f"handle the HTTP `503 -> 200` leader-registration retry while re-reading `cfg/cluster.toml` after the peer "
                f"rotates it to epoch 2, write `out/ractor_quorum.json`, and return the summary."
            ),
            files={"quorum_actor.rs": harness, **up}, entry="quorum_actor.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "http.request", "time.sleep", "fs.readText", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1721000000000},
                "faultRules": [{"kind": "http_status_override", "url": "https://cluster.ractor.test/v1/leader/term5", "at_call_index": 0, "status": 503, "body": "{\"err\":\"reconfig\"}"}],
                "peerMutations": [{"afterCall": "http.request", "occurrence": 1, "mutation": {"operation": "fs.writeText", "path": "cfg/cluster.toml", "data": "epoch = 2\nquorum = 2\n"}}],
                "responses": [{"request": {"method": "PUT", "url": "https://cluster.ractor.test/v1/leader/term5", "body": "{\"votes\":2,\"epoch\":2}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"leader\":\"ok\"}"}}],
                "fs": {"cfg/cluster.toml": "epoch = 1\nquorum = 2\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "quorum_cancel+http503+peer_fs"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_04,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, handover_after_idx=12,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [13A 04/07] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13A-05 (train, Python, LGPL-3.0): Bogdanp/dramatiq
    # Broker dead-letter SAVEPOINT + HTTP 429->200 webhook + speculative fork cancel + handover
    # -------------------------------------------------------------------------
    slug = "Bogdanp/dramatiq"
    with sparse_clone_oss_repo(
        slug, "LGPL-3.0", exts=(".py",), preferred_prefixes=("dramatiq/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s13-w13-t13a-05-fanout-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "dq_broker": [
                    {"matchMessage": {"cmd": "consume_batch", "queue": "emails"}, "output": {"batch": 3}, "done": False},
                    {"matchMessage": {"cmd": "batch_acked", "acked": 2, "dlq": 1}, "output": {"done": True}, "done": True},
                ],
                "dq_consumer": [
                    {"matchMessage": {"job": "j1", "action": "send"}, "output": {"sent": True}, "done": True},
                    {"matchMessage": {"job": "j2", "action": "send"}, "output": {"sent": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "dq_broker", "role": "broker_coord", "program": "dq_broker", "kbFamily": "dramatiq_q", "init": {"queue": "emails"}}),
            ("coro.resume", {"coroId": "dq_broker", "message": {"cmd": "consume_batch", "queue": "emails"}}),
            ("coro.spawn", {"coroId": "dq_consumer", "parentId": "dq_broker", "role": "consumer", "program": "dq_consumer", "kbFamily": "dramatiq_q", "init": {"prefetch": 3}}),
            ("coro.fork", {"coroId": "dq_consumer", "newCoroId": "c_j1"}),
            ("coro.fork", {"coroId": "dq_consumer", "newCoroId": "c_j2"}),
            ("coro.fork", {"coroId": "dq_consumer", "newCoroId": "c_poison"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "c_j1", "message": {"job": "j1", "action": "send"}}),
            ("coro.resume", {"coroId": "c_j2", "message": {"job": "j2", "action": "send"}}),
            # Cancel poison consumer immediately and route to DLQ
            ("coro.close", {"coroId": "c_poison"}),
            ("coro.close", {"coroId": "c_j1"}),
            ("coro.close", {"coroId": "c_j2"}),
            ("coro.list", {"includeClosed": True}),
            # Record acks + DLQ with SAVEPOINT recovery
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO job_log (jid, state) VALUES (1, 'ack');"}),
            ("db.exec", {"sql": "SAVEPOINT sp_dlq;"}),
            ("db.exec", {"sql": "INSERT INTO job_log (jid, state) VALUES (2, 'ack');"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_dlq;"}),
            ("db.exec", {"sql": "INSERT INTO job_log (jid, state) VALUES (2, 'ack');"}),
            ("db.exec", {"sql": "INSERT INTO job_log (jid, state) VALUES (3, 'dlq');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT state, COUNT(*) AS n FROM job_log GROUP BY state ORDER BY state;"}),
            # Webhook callback with HTTP 429 -> 200
            ("http.request", {"method": "POST", "url": "https://hooks.dramatiq.test/v1/dlq", "body": "{\"dlq\":1}"}),  # 429
            ("time.sleep", {"ms": 120}),
            ("http.request", {"method": "POST", "url": "https://hooks.dramatiq.test/v1/dlq", "body": "{\"dlq\":1}"}),  # 200
            ("fs.writeText", {"path": "out/dramatiq_batch.json", "content": "{\"acked\":2,\"dlq\":1,\"cancelled\":[\"c_poison\"],\"webhookOk\":true}\n"}),
            ("coro.resume", {"coroId": "dq_broker", "message": {"cmd": "batch_acked", "acked": 2, "dlq": 1}}),
            ("coro.close", {"coroId": "dq_consumer"}),
            ("coro.close", {"coroId": "dq_broker"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 5, 6, 8, 7, 9, 11, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
        exp_ret = {"acked": 2, "dlq": 1, "cancelled": ["c_poison"], "webhookOk": True}
        harness = f"# Dramatiq consumer pool cancel + SAVEPOINT + HTTP 429->200 ({slug}, {prov['license']})\n# STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n# EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_05(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"acked": 3, "dlq": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_13a(
            row_id=tid, split="train", subtrack="dramatiq_dlq_cancel_savepoint_http429", language="python",
            prompt=(
                f"Execute the message broker consumer pool in `broker_pool.py` grounded in `{slug}` (`{prov['license']}`). "
                f"Fork 3 consumers (`c_j1`, `c_j2`, `c_poison`), finish `c_j1` and `c_j2`, cancel `c_poison` via `coro.close`, "
                f"audit frames via `coro.list`, commit job states recovering from the `SQLITE_CONSTRAINT` fault on `jid=2` "
                f"via `SAVEPOINT sp_dlq`, deliver the DLQ webhook across HTTP `429 -> 200` with backoff, persist "
                f"`out/dramatiq_batch.json`, and return the summary."
            ),
            files={"broker_pool.py": harness, **up}, entry="broker_pool.py",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "http.request", "time.sleep", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1722000000000},
                "db": {"seed_sql": "CREATE TABLE job_log (jid INTEGER PRIMARY KEY, state TEXT NOT NULL);"},
                "faultRules": [
                    {"kind": "db_constraint_error", "table": "job_log", "sql_pattern": "VALUES \\(2,", "at_call_index": 0, "constraint": "UNIQUE"},
                    {"kind": "http_status_override", "url": "https://hooks.dramatiq.test/v1/dlq", "at_call_index": 0, "status": 429, "body": "{\"retry\":120}"},
                ],
                "responses": [{"request": {"method": "POST", "url": "https://hooks.dramatiq.test/v1/dlq", "body": "{\"dlq\":1}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ok\":true}"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "broker_cancel+savepoint+http429"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_05,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={16}, handover_after_idx=12,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [13A 05/07] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13A-06 (dev, Go, MPL-2.0): hashicorp/nomad
    # Multi-region allocation fan-out + preemption cancel + SQLite SAVEPOINT + HTTP 429->503->200 + handover
    # -------------------------------------------------------------------------
    slug = "hashicorp/nomad"
    with sparse_clone_oss_repo(
        slug, "MPL-2.0", exts=(".go",), preferred_prefixes=("scheduler/", "nomad/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s13-w13-t13a-06-fanout-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "nomad_eval": [
                    {"matchMessage": {"cmd": "plan_allocs", "job": "api-v4"}, "output": {"candidates": 3}, "done": False},
                    {"matchMessage": {"cmd": "plan_applied", "placed": 2, "preempted": 1}, "output": {"evalStatus": "complete"}, "done": True},
                ],
                "alloc_tpl": [
                    {"matchMessage": {"node": "us-east-1", "cpu": 500}, "output": {"placed": True}, "done": True},
                    {"matchMessage": {"node": "eu-west-1", "cpu": 500}, "output": {"placed": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "nomad_eval", "role": "eval_worker", "program": "nomad_eval", "kbFamily": "nomad_sched", "init": {"job": "api-v4"}}),
            ("coro.resume", {"coroId": "nomad_eval", "message": {"cmd": "plan_allocs", "job": "api-v4"}}),
            ("coro.spawn", {"coroId": "alloc_tpl", "parentId": "nomad_eval", "role": "alloc_branch", "program": "alloc_tpl", "kbFamily": "nomad_sched", "init": {"priority": 80}}),
            ("coro.fork", {"coroId": "alloc_tpl", "newCoroId": "alloc_us"}),
            ("coro.fork", {"coroId": "alloc_tpl", "newCoroId": "alloc_eu"}),
            ("coro.fork", {"coroId": "alloc_tpl", "newCoroId": "alloc_preempted"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.close", {"coroId": "alloc_preempted"}),
            ("coro.resume", {"coroId": "alloc_us", "message": {"node": "us-east-1", "cpu": 500}}),
            ("coro.resume", {"coroId": "alloc_eu", "message": {"node": "eu-west-1", "cpu": 500}}),
            ("coro.close", {"coroId": "alloc_us"}),
            ("coro.close", {"coroId": "alloc_eu"}),
            ("coro.list", {"includeClosed": True}),
            # Commit allocations with SAVEPOINT recovery
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO allocs (aid, region, cpu) VALUES (1, 'us-east-1', 500);"}),
            ("db.exec", {"sql": "SAVEPOINT sp_eu;"}),
            ("db.exec", {"sql": "INSERT INTO allocs (aid, region, cpu) VALUES (2, 'eu-west-1', 500);"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_eu;"}),
            ("db.exec", {"sql": "INSERT INTO allocs (aid, region, cpu) VALUES (2, 'eu-west-1', 500);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS placed, SUM(cpu) AS total_cpu FROM allocs;"}),
            # Sync federation HTTP across 429 -> 503 -> 200
            ("http.request", {"method": "POST", "url": "https://fed.nomad.test/v1/plan", "body": "{\"placed\":2}"}),  # 429
            ("time.sleep", {"ms": 100}),
            ("http.request", {"method": "POST", "url": "https://fed.nomad.test/v1/plan", "body": "{\"placed\":2}"}),  # 503
            ("time.sleep", {"ms": 250}),
            ("http.request", {"method": "POST", "url": "https://fed.nomad.test/v1/plan", "body": "{\"placed\":2}"}),  # 200
            ("fs.writeText", {"path": "out/nomad_plan.json", "content": "{\"job\":\"api-v4\",\"placed\":2,\"totalCpu\":1000,\"preempted\":[\"alloc_preempted\"]}\n"}),
            ("coro.resume", {"coroId": "nomad_eval", "message": {"cmd": "plan_applied", "placed": 2, "preempted": 1}}),
            ("coro.close", {"coroId": "alloc_tpl"}),
            ("coro.close", {"coroId": "nomad_eval"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 5, 6, 7, 9, 8, 11, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
        exp_ret = {"job": "api-v4", "placed": 2, "totalCpu": 1000, "preempted": ["alloc_preempted"], "evalStatus": "complete"}
        harness = f"// Nomad multi-region preemption cancel + SAVEPOINT + HTTP 429->503->200 ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_06(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"job": "api-v4", "placed": 3}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_13a(
            row_id=tid, split="dev", subtrack="nomad_preempt_cancel_savepoint_http429_503", language="go",
            prompt=(
                f"Execute the multi-region allocation scheduler in `nomad_eval.go` grounded in `{slug}` (`{prov['license']}`). "
                f"Fork 3 allocation branches (`alloc_us`, `alloc_eu`, `alloc_preempted`), preempt and cancel `alloc_preempted` "
                f"via `coro.close`, place `alloc_us` and `alloc_eu`, recover from the SQLite `SAVEPOINT sp_eu` constraint "
                f"fault, sync the federation plan across HTTP `429 -> 503 -> 200` with backoff, write `out/nomad_plan.json`, "
                f"and return the summary."
            ),
            files={"nomad_eval.go": harness, **up}, entry="nomad_eval.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "http.request", "time.sleep", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1723000000000},
                "db": {"seed_sql": "CREATE TABLE allocs (aid INTEGER PRIMARY KEY, region TEXT NOT NULL, cpu INTEGER NOT NULL);"},
                "faultRules": [
                    {"kind": "db_constraint_error", "table": "allocs", "sql_pattern": "VALUES \\(2,", "at_call_index": 0, "constraint": "UNIQUE"},
                    {"kind": "http_status_override", "url": "https://fed.nomad.test/v1/plan", "at_call_index": 0, "status": 429, "body": "{\"err\":\"throttle\"}"},
                    {"kind": "http_status_override", "url": "https://fed.nomad.test/v1/plan", "at_call_index": 0, "status": 503, "body": "{\"err\":\"leader_election\"}"},
                ],
                "responses": [{"request": {"method": "POST", "url": "https://fed.nomad.test/v1/plan", "body": "{\"placed\":2}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"applied\":true}"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "preempt_cancel+savepoint+http429_503"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_06,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={16}, handover_after_idx=12,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [13A 06/07] dev   {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13A-07 (dev, Go, Apache-2.0): argoproj/argo-workflows
    # DAG step fan-out + fail-fast sibling cancel + SQLite SAVEPOINT + HTTP 503->200 + handover
    # -------------------------------------------------------------------------
    slug = "argoproj/argo-workflows"
    with sparse_clone_oss_repo(
        slug, "Apache-2.0", exts=(".go",), preferred_prefixes=("workflow/controller/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=2)
        tid = f"s13-w13-t13a-07-fanout-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "argo_ctrl": [
                    {"matchMessage": {"cmd": "run_dag", "wf": "etl-dag-9"}, "output": {"nodes": 4}, "done": False},
                    {"matchMessage": {"cmd": "dag_seal", "succeeded": 2, "cancelled": 2}, "output": {"phase": "PartialSealed"}, "done": True},
                ],
                "dag_step": [
                    {"matchMessage": {"step": "extract_a"}, "output": {"rows": 800, "ok": True}, "done": True},
                    {"matchMessage": {"step": "extract_b"}, "output": {"rows": 450, "ok": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "argo_ctrl", "role": "dag_controller", "program": "argo_ctrl", "kbFamily": "argo_dag", "init": {"failFast": True}}),
            ("coro.resume", {"coroId": "argo_ctrl", "message": {"cmd": "run_dag", "wf": "etl-dag-9"}}),
            ("coro.spawn", {"coroId": "dag_step", "parentId": "argo_ctrl", "role": "step_runner", "program": "dag_step", "kbFamily": "argo_dag", "init": {"parallelism": 4}}),
            ("coro.fork", {"coroId": "dag_step", "newCoroId": "step_a"}),
            ("coro.fork", {"coroId": "dag_step", "newCoroId": "step_b"}),
            ("coro.fork", {"coroId": "dag_step", "newCoroId": "step_cancel_c"}),
            ("coro.fork", {"coroId": "dag_step", "newCoroId": "step_cancel_d"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "step_a", "message": {"step": "extract_a"}}),
            ("coro.resume", {"coroId": "step_b", "message": {"step": "extract_b"}}),
            # Fail-fast cancel remaining sibling steps
            ("coro.close", {"coroId": "step_cancel_c"}),
            ("coro.close", {"coroId": "step_cancel_d"}),
            ("coro.close", {"coroId": "step_a"}),
            ("coro.close", {"coroId": "step_b"}),
            ("coro.list", {"includeClosed": True}),
            # Archive DAG node results with SQLite SAVEPOINT + HTTP 503->200 status patch
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO dag_nodes (nid, rows) VALUES (1, 800);"}),
            ("db.exec", {"sql": "SAVEPOINT sp_n2;"}),
            ("db.exec", {"sql": "INSERT INTO dag_nodes (nid, rows) VALUES (2, 450);"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_n2;"}),
            ("db.exec", {"sql": "INSERT INTO dag_nodes (nid, rows) VALUES (2, 450);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS ok_nodes, SUM(rows) AS total_rows FROM dag_nodes;"}),
            ("http.request", {"method": "PATCH", "url": "https://argo.k8s.test/v1/workflows/etl-dag-9", "body": "{\"rows\":1250}"}),  # 503
            ("time.sleep", {"ms": 180}),
            ("http.request", {"method": "PATCH", "url": "https://argo.k8s.test/v1/workflows/etl-dag-9", "body": "{\"rows\":1250}"}),  # 200
            ("fs.writeText", {"path": "out/argo_dag9.json", "content": "{\"wf\":\"etl-dag-9\",\"rows\":1250,\"cancelled\":[\"step_cancel_c\",\"step_cancel_d\"]}\n"}),
            ("coro.resume", {"coroId": "argo_ctrl", "message": {"cmd": "dag_seal", "succeeded": 2, "cancelled": 2}}),
            ("coro.close", {"coroId": "dag_step"}),
            ("coro.close", {"coroId": "argo_ctrl"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 6, 5, 7, 9, 8, 11, 10, 13, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
        exp_ret = {"wf": "etl-dag-9", "totalRows": 1250, "cancelled": ["step_cancel_c", "step_cancel_d"], "phase": "PartialSealed"}
        harness = f"// Argo Workflows DAG fan-out + fail-fast cancel + SAVEPOINT + HTTP 503->200 ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_07(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"wf": "etl-dag-9", "totalRows": 800}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_13a(
            row_id=tid, split="dev", subtrack="argo_dag_failfast_cancel_savepoint_http503", language="go",
            prompt=(
                f"Execute the DAG workflow controller in `dag_ctrl.go` grounded in `{slug}` (`{prov['license']}`). "
                f"Fork 4 depth-2 step runners (`step_a`, `step_b`, `step_cancel_c`, `step_cancel_d`), execute `step_a` and "
                f"`step_b`, fail-fast cancel `step_cancel_c` and `step_cancel_d` via `coro.close`, verify frames via "
                f"`coro.list`, archive node counts recovering from `SAVEPOINT sp_n2`, patch workflow status across "
                f"HTTP `503 -> 200`, persist `out/argo_dag9.json`, and return the summary."
            ),
            files={"dag_ctrl.go": harness, **up}, entry="dag_ctrl.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "http.request", "time.sleep", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1724000000000},
                "db": {"seed_sql": "CREATE TABLE dag_nodes (nid INTEGER PRIMARY KEY, rows INTEGER NOT NULL);"},
                "faultRules": [
                    {"kind": "db_constraint_error", "table": "dag_nodes", "sql_pattern": "VALUES \\(2,", "at_call_index": 0, "constraint": "UNIQUE"},
                    {"kind": "http_status_override", "url": "https://argo.k8s.test/v1/workflows/etl-dag-9", "at_call_index": 0, "status": 503, "body": "{\"err\":\"apiserver_busy\"}"},
                ],
                "responses": [{"request": {"method": "PATCH", "url": "https://argo.k8s.test/v1/workflows/etl-dag-9", "body": "{\"rows\":1250}"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"patched\":true}"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "dag_failfast_cancel+savepoint+http503"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_07,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={18}, handover_after_idx=14,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [13A 07/07] dev   {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return bridge_train, bridge_dev, verif_log
