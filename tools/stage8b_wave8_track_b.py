"""Track 8B — 10 Deep `coro.*` Embedded-Harness & Messy-I/O Polyglot Bridge Tasks (6 train / 4 dev).

Runtime: `ReactiveSession` (`bridge_train.jsonl`: 6, `bridge_dev.jsonl`: 4).
Composition:
  - 6 tasks (4 train / 2 dev): Real OSS repos exercising `coro.spawn`/`coro.resume`/`coro.yield`/
    `coro.fork`/`coro.close` COMBINED with real SQLite (`db.*`), FS (`fs.*`), HTTP (`http.request`
    + `faultRules`), and Browser DOM/Storage/Worker (`event.recv`, `dom.commit`, `storage.*`, `worker.*`).
    All 3 `coro.fork` tasks additionally verify causal DAG commutativity + causal violation rejection.
  - 4 tasks (2 train / 2 dev): Messy-I/O polyglot bridge tasks (C, Bash, TypeScript, WASM) with
    `context.handover` enabled in `declaredTools` AND live-verified with a mid-episode `context.handover`
    call (`handoverCount == 1`, `compacted == True`, `grade["success"] == True`).

Every single task passes:
  - Strict permissive OSS license & zero overlap with all `runs/*`
  - Live `ReactiveHost` recording + `verified_messages` replay (10/10 GOLD PASS)
  - Corrupted negative control replay in `ReactiveSession` (10/10 NEG REJECT)
"""
from __future__ import annotations

import base64
import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage8b_wave8_common import (
    LINEAGE,
    TRACK8B_NAME,
    clone_strict_oss_repo,
    collect_text_snippets,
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


def _record_and_verify_bridge_task(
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
    dag_commute_swap: list[int] | None = None,
    handover_after_idx: int | None = None,
    handover_state: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record live effects via ReactiveHost, verify gold + optional handover + optional DAG commute + neg."""
    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    try:
        for op, arg in calls:
            res = host.call(op, copy.deepcopy(arg))
            if isinstance(res, tuple):
                status, value = res
                if status != "fulfilled":
                    raise RuntimeError(f"{row_id}: host call {op} rejected during recording: {value}")
            else:
                value = res
            expected_effects.append({
                "operation": op,
                "arguments": [copy.deepcopy(arg)],
                "result": copy.deepcopy(value),
            })
            host.advance_peer(operation=op)
        expected_final_world = host.snapshot()
    finally:
        host.close()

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

    # 1. Gold replay via `verified_messages` (replays every effect in live ReactiveSession)
    messages = verified_messages(task, entry)
    if len(messages) < 6:
        raise RuntimeError(f"{row_id}: verified_messages too short ({len(messages)})")

    # 2. If `handover_after_idx` is set, ALSO verify a full live ReactiveSession rollout with real `context.handover`!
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
                        "state": handover_state or f"Completed {i + 1} effects; resuming remaining pipeline in {entry}.",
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

    # 3. Optional causal DAG commutativity + causal violation check (for coro.fork)
    commute_passed = None
    causal_violation_rejected = None
    if dag_commute_swap is not None:
        swapped = [expected_effects[i] for i in dag_commute_swap]
        res_commute = grade_causal_effect_trace(swapped, expected_effects)
        if not res_commute["passed"]:
            raise RuntimeError(f"{row_id}: coro.fork branches failed DAG commutativity: {res_commute}")
        commute_passed = True
        # True causal violation: put coro.resume or coro.fork BEFORE coro.spawn!
        spawn_i = next(i for i, e in enumerate(expected_effects) if e["operation"] == "coro.spawn")
        dep_i = next(i for i, e in enumerate(expected_effects) if i > spawn_i and e["operation"] in ("coro.resume", "coro.fork"))
        bad_order = list(expected_effects)
        bad_order[spawn_i], bad_order[dep_i] = bad_order[dep_i], bad_order[spawn_i]
        res_bad = grade_causal_effect_trace(bad_order, expected_effects)
        if res_bad["passed"]:
            raise RuntimeError(f"{row_id}: causal violation unexpectedly passed!")
        causal_violation_rejected = True

    # 4. Negative control via live ReactiveSession (MUST REJECT!)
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
        "track": TRACK8B_NAME,
        "subtrack": subtrack,
        "lineage": LINEAGE,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "task": task,
        "metadata": {**metadata, "handover_enabled": "context.handover" in task["declaredTools"]},
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": "8B",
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
        "handover_verified": handover_verified,
        **({"dag_commute_passed": commute_passed, "causal_violation_rejected": causal_violation_rejected} if dag_commute_swap is not None else {}),
    }
    return row, stats


def mine_track_8b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 10 Track 8B ReactiveSession tasks (6 train / 4 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 8B] Mining 10 Deep coro.* + Messy-I/O Polyglot Bridge Tasks (6 train / 4 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 8B-01 (train): knex/knex — coro.* (spawn/resume/yield/close) + SQLite Txn
    # -------------------------------------------------------------------------
    slug = "knex/knex"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js",), max_files=1, max_chars_per_file=2400, preferred_names=("migrator", "querybuilder", "index"))
        tid = f"s8b-w8-t8b-01-coro-db-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "migrator": [
                    {"matchMessage": {"cmd": "plan", "target": "v2"}, "output": {"ddl": "CREATE TABLE ledger (id INTEGER PRIMARY KEY, acct TEXT NOT NULL, cents INTEGER NOT NULL);"}, "done": False},
                    {"matchMessage": {"cmd": "audit", "rows": 2}, "output": {"balanced": True, "sum_cents": 1500}, "done": True},
                ]
            },
            "yieldMessages": [{"approved": True, "operator": "ci"}],
        }
        calls = [
            ("coro.spawn", {"coroId": "migrator", "role": "schema_planner", "program": "knex_migrator", "init": {"dialect": "sqlite3"}}),
            ("coro.resume", {"coroId": "migrator", "message": {"cmd": "plan", "target": "v2"}}),
            ("coro.yield", {"value": {"awaiting_approval": "v2_ledger"}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "CREATE TABLE ledger (id INTEGER PRIMARY KEY, acct TEXT NOT NULL, cents INTEGER NOT NULL);"}),
            ("db.exec", {"sql": "INSERT INTO ledger (id, acct, cents) VALUES (1, 'ops', 900), (2, 'rnd', 600);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT acct, cents FROM ledger ORDER BY id;"}),
            ("coro.resume", {"coroId": "migrator", "message": {"cmd": "audit", "rows": 2}}),
            ("coro.close", {"coroId": "migrator"}),
        ]
        exp_ret = {"version": "v2", "rows": 2, "sum_cents": 1500, "balanced": True}
        harness = (
            f"// Embedded coro.* + SQLite migration harness grounded in real-OSS {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_01(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE nonexistent;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="coro_sqlite_txn", language="javascript",
            prompt=f"Execute the coroutine-coordinated SQLite migration harness in `harness.js` grounded in real-OSS `{slug}` (`{prov['license']}`). Spawn `migrator`, plan DDL, yield for approval, apply transactional `db.exec`/`db.query`, audit via `coro.resume`, close the coroutine, and return the JSON summary.",
            files={"harness.js": harness, **up}, entry="harness.js",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.yield", "coro.close", "db.exec", "db.query"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE migrations (name TEXT PRIMARY KEY);"}},
            visible_world={"ossRepo": slug, "dbEngine": "sqlite3"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_01,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 01/10] train coro+db    {tid:44s} GOLD=PASS NEG=REJECT eff={st['effects']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-02 (train): paulmillr/chokidar — coro.fork (commuting) + FS rename/write
    # -------------------------------------------------------------------------
    slug = "paulmillr/chokidar"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".js"), max_files=1, max_chars_per_file=2400, preferred_names=("index", "handler"))
        tid = f"s8b-w8-t8b-02-corofork-fs-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "watcher": [
                    {"matchMessage": {"op": "scan", "path": "cfg/app.ini"}, "output": {"lines": 2, "ready": True}, "done": False},
                    {"matchMessage": {"mode": "lint", "file": "cfg/app.ini"}, "output": {"warnings": 0, "ok": True}, "done": True},
                    {"matchMessage": {"mode": "hash", "file": "cfg/app.ini"}, "output": {"digest": "a1b2c3", "ok": True}, "done": True},
                ]
            }
        }
        calls = [
            ("fs.readText", {"path": "cfg/app.ini"}),
            ("coro.spawn", {"coroId": "watcher", "role": "fs_watcher", "program": "chokidar_scan", "init": {"debounceMs": 20}}),
            ("coro.resume", {"coroId": "watcher", "message": {"op": "scan", "path": "cfg/app.ini"}}),
            ("coro.fork", {"coroId": "watcher", "newCoroId": "branch_lint"}),
            ("coro.fork", {"coroId": "watcher", "newCoroId": "branch_hash"}),
            ("coro.resume", {"coroId": "branch_lint", "message": {"mode": "lint", "file": "cfg/app.ini"}}),
            ("coro.resume", {"coroId": "branch_hash", "message": {"mode": "hash", "file": "cfg/app.ini"}}),
            ("coro.close", {"coroId": "branch_lint"}),
            ("coro.close", {"coroId": "branch_hash"}),
            ("fs.writeText", {"path": "cfg/report.tmp", "content": "{\"digest\":\"a1b2c3\",\"warnings\":0}\n"}),
            ("fs.rename", {"src": "cfg/report.tmp", "dst": "cfg/report.json"}),
        ]
        # Commuting swap: run branch_hash completely before branch_lint (indices 4,6,8 before 3,5,7)
        swap_idx = [0, 1, 2, 4, 3, 6, 8, 5, 7, 9, 10]
        exp_ret = {"report": "cfg/report.json", "digest": "a1b2c3", "warnings": 0}
        harness = (
            f"// Speculative coro.fork + POSIX FS atomic publish grounded in real-OSS {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_02(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            # Causal violation: fork before spawn
            r = sess.step(_tool_call_msg("n0", "coro.fork", {"coroId": "watcher", "newCoroId": "branch_lint"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="coro_fork_fs_atomic", language="typescript",
            prompt=f"Execute the speculative file-watcher fork harness in `harness.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `cfg/app.ini`, spawn and scan `watcher`, fork commuting branches `branch_lint` and `branch_hash`, close both, atomically publish `cfg/report.json` via `fs.writeText` + `fs.rename`, and return the summary.",
            files={"harness.ts": harness, **up}, entry="harness.ts",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.fork", "coro.close", "fs.readText", "fs.writeText", "fs.rename"],
            initial_world={"coro": coro_spec, "fs": {"cfg/app.ini": "mode=prod\nport=8080\n"}, "posixFs": True},
            visible_world={"ossRepo": slug, "fsFiles": ["cfg/app.ini"]},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_02,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 02/10] train corofork+fs {tid:44s} GOLD=PASS NEG=REJECT COMMUTE=PASS RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-03 (train): sindresorhus/ky — coro.* (yield) + HTTP retry with faultRules
    # -------------------------------------------------------------------------
    slug = "sindresorhus/ky"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".js"), max_files=1, max_chars_per_file=2400, preferred_names=("ky", "index"))
        tid = f"s8b-w8-t8b-03-coro-http-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "retry_worker": [
                    {"matchMessage": {"status": 503, "attempt": 1}, "output": {"action": "retry", "backoffMs": 50}, "done": False},
                    {"matchMessage": {"status": 200, "token": "tok_88"}, "output": {"accepted": True, "token": "tok_88"}, "done": True},
                ]
            },
            "yieldMessages": [{"proceedRetry": True}],
        }
        calls = [
            ("coro.spawn", {"coroId": "retry_worker", "role": "http_retry", "program": "ky_retry_policy", "init": {"limit": 2}}),
            ("http.request", {"method": "GET", "url": "https://api.example.test/v1/session"}),
            ("coro.resume", {"coroId": "retry_worker", "message": {"status": 503, "attempt": 1}}),
            ("coro.yield", {"value": {"retryScheduled": True, "attempt": 2}}),
            ("http.request", {"method": "GET", "url": "https://api.example.test/v1/session"}),
            ("coro.resume", {"coroId": "retry_worker", "message": {"status": 200, "token": "tok_88"}}),
            ("coro.close", {"coroId": "retry_worker"}),
        ]
        exp_ret = {"attempts": 2, "status": 200, "token": "tok_88"}
        harness = (
            f"// Embedded coro.* + HTTP retry harness grounded in real-OSS {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_03(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            # Wrong URL on http.request -> must reject!
            r = sess.step(_tool_call_msg("n1", "http.request", {"method": "GET", "url": "https://wrong.example.test/bad"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="coro_http_retry", language="typescript",
            prompt=f"Execute the coroutine-driven HTTP retry harness in `harness.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Spawn `retry_worker`, handle the initial transient HTTP 503 fault via `coro.resume` and `coro.yield`, retry `GET https://api.example.test/v1/session` to receive HTTP 200, close the coroutine, and return the summary.",
            files={"harness.ts": harness, **up}, entry="harness.ts",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.yield", "coro.close", "http.request"],
            initial_world={
                "coro": coro_spec,
                "faultRules": [{"kind": "http_status_override", "url": "https://api.example.test/v1/session", "at_call_index": 0, "status": 503, "body": "{\"error\":\"busy\"}"}],
                "responses": [{"request": {"method": "GET", "url": "https://api.example.test/v1/session"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"token\":\"tok_88\"}"}}],
            },
            visible_world={"ossRepo": slug, "endpoint": "https://api.example.test/v1/session"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_03,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 03/10] train coro+http  {tid:44s} GOLD=PASS NEG=REJECT eff={st['effects']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-04 (train): pmndrs/zustand — coro.fork (commuting) + Browser DOM/Storage
    # -------------------------------------------------------------------------
    slug = "pmndrs/zustand"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts",), max_files=1, max_chars_per_file=2400, preferred_names=("vanilla", "react", "index"))
        tid = f"s8b-w8-t8b-04-corofork-dom-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "store_root": [
                    {"matchMessage": {"action": "hydrate"}, "output": {"items": 2, "ready": True}, "done": False},
                    {"matchMessage": {"slice": "cart", "add": 1}, "output": {"cart": 3}, "done": True},
                    {"matchMessage": {"slice": "badge", "sync": True}, "output": {"badge": "3"}, "done": True},
                ]
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#add-item"}},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "store_root", "role": "state_store", "program": "zustand_store", "init": {"items": 2}}),
            ("coro.resume", {"coroId": "store_root", "message": {"action": "hydrate"}}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Zustand Cart", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "qty"}, "text": "2"}, {"tag": "button", "attrs": {"id": "add-item"}, "text": "+1"}]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.fork", {"coroId": "store_root", "newCoroId": "slice_cart"}),
            ("coro.fork", {"coroId": "store_root", "newCoroId": "slice_badge"}),
            ("coro.resume", {"coroId": "slice_cart", "message": {"slice": "cart", "add": 1}}),
            ("coro.resume", {"coroId": "slice_badge", "message": {"slice": "badge", "sync": True}}),
            ("coro.close", {"coroId": "slice_cart"}),
            ("coro.close", {"coroId": "slice_badge"}),
            ("storage.localSet", {"key": "cart_qty", "value": "3"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Zustand Cart", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "qty"}, "text": "3"}, {"tag": "button", "attrs": {"id": "add-item"}, "text": "+1"}]}}}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 6, 5, 8, 10, 7, 9, 11, 12]
        exp_ret = {"cart": 3, "stored": "3"}
        harness = (
            f"// Reactive Browser DOM + coro.fork store harness grounded in real-OSS {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_04(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_tool_call_msg("n1", "dom.commit", {"eventId": "ev0", "state": {"title": "WRONG", "body": {"tag": "body", "children": []}}}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="coro_fork_browser_dom", language="typescript",
            prompt=f"Execute the reactive browser store harness in `app.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Handle `ev0`/`ev1` with `event.recv` and `dom.commit`, hydrate `store_root`, fork commuting slices `slice_cart` and `slice_badge`, persist `cart_qty` in `storage.localSet`, and return the final state summary.",
            files={"app.ts": harness, **up}, entry="app.ts",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.fork", "coro.close", "event.recv", "dom.commit", "storage.localSet"],
            initial_world={"coro": coro_spec, "browser": {"local": {}, "session": {}}, "events": events, "responses": []},
            visible_world={"ossRepo": slug, "browser": {"local": {}, "session": {}}},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_04,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 04/10] train corofork+dom {tid:44s} GOLD=PASS NEG=REJECT COMMUTE=PASS RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-05 (dev): crawshaw/sqlite — coro.fork (commuting) + SQLite + FS snapshot
    # -------------------------------------------------------------------------
    slug = "crawshaw/sqlite"
    with clone_strict_oss_repo(slug, "ISC", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=1, max_chars_per_file=2400, preferred_names=("sqlite", "sqlitex"))
        tid = f"s8b-w8-t8b-05-corofork-dbf-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "pool_mgr": [
                    {"matchMessage": {"cmd": "prepare", "table": "metrics"}, "output": {"prepared": True}, "done": False},
                    {"matchMessage": {"query": "sum"}, "output": {"total": 45}, "done": True},
                    {"matchMessage": {"query": "max"}, "output": {"peak": 25}, "done": True},
                ]
            }
        }
        calls = [
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "CREATE TABLE metrics (k TEXT PRIMARY KEY, val INTEGER NOT NULL);"}),
            ("db.exec", {"sql": "INSERT INTO metrics (k, val) VALUES ('cpu', 20), ('mem', 25);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT k, val FROM metrics ORDER BY k;"}),
            ("coro.spawn", {"coroId": "pool_mgr", "role": "query_pool", "program": "sqlite_agg_pool", "init": {"poolSize": 2}}),
            ("coro.resume", {"coroId": "pool_mgr", "message": {"cmd": "prepare", "table": "metrics"}}),
            ("coro.fork", {"coroId": "pool_mgr", "newCoroId": "agg_sum"}),
            ("coro.fork", {"coroId": "pool_mgr", "newCoroId": "agg_max"}),
            ("coro.resume", {"coroId": "agg_sum", "message": {"query": "sum"}}),
            ("coro.resume", {"coroId": "agg_max", "message": {"query": "max"}}),
            ("coro.close", {"coroId": "agg_sum"}),
            ("coro.close", {"coroId": "agg_max"}),
            ("fs.writeText", {"path": "out/summary.json", "content": "{\"peak\":25,\"total\":45}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 8, 7, 10, 12, 9, 11, 13]
        exp_ret = {"total": 45, "peak": 25, "file": "out/summary.json"}
        harness = (
            f"// coro.fork + SQLite + FS export harness grounded in real-OSS {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_05(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "db.exec", {"sql": "BEGIN TRANSACTION;"}))
            r = sess.step(_tool_call_msg("n1", "coro.resume", {"coroId": "pool_mgr", "message": {"cmd": "prepare"}}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="dev", subtrack="coro_fork_sqlite_fs", language="go",
            prompt=f"Execute the SQLite + forked-coroutine aggregation harness in `pool_harness.go` grounded in real-OSS `{slug}` (`{prov['license']}`). Populate `metrics` inside a SQLite transaction, query rows, spawn & fork commuting workers `agg_sum` and `agg_max`, write `out/summary.json`, and return the aggregated summary.",
            files={"pool_harness.go": harness, **up}, entry="pool_harness.go",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.fork", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE meta (k TEXT PRIMARY KEY);"}, "fs": {"out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "dbEngine": "sqlite3"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_05,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 05/10] dev   corofork+dbf {tid:44s} GOLD=PASS NEG=REJECT COMMUTE=PASS RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-06 (dev): alpinejs/alpine — coro.yield + Browser DOM/Worker/Storage
    # -------------------------------------------------------------------------
    slug = "alpinejs/alpine"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js",), max_files=1, max_chars_per_file=2400, preferred_names=("alpine", "reactivity", "evaluator"))
        tid = f"s8b-w8-t8b-06-coro-domw-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "directive_eval": [
                    {"matchMessage": {"expr": "open = !open", "open": False}, "output": {"open": True}, "done": False},
                    {"matchMessage": {"workerDone": True, "open": True}, "output": {"label": "panel-open"}, "done": True},
                ]
            },
            "yieldMessages": [{"flushMicrotask": True}],
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#toggle"}},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "directive_eval", "role": "alpine_eval", "program": "x_data_toggle", "init": {"open": False}}),
            ("worker.spawn", {"workerId": "w_fmt", "script": "fmt-worker.js"}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Alpine Toggle", "body": {"tag": "body", "children": [{"tag": "button", "attrs": {"id": "toggle"}, "text": "Toggle"}, {"tag": "div", "attrs": {"id": "panel"}, "text": "panel-closed"}]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.resume", {"coroId": "directive_eval", "message": {"expr": "open = !open", "open": False}}),
            ("coro.yield", {"value": {"queuedEffect": "syncWorker"}}),
            ("worker.postMessage", {"workerId": "w_fmt", "data": {"open": True}}),
            ("coro.resume", {"coroId": "directive_eval", "message": {"workerDone": True, "open": True}}),
            ("storage.localSet", {"key": "panel_state", "value": "panel-open"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Alpine Toggle", "body": {"tag": "body", "children": [{"tag": "button", "attrs": {"id": "toggle"}, "text": "Toggle"}, {"tag": "div", "attrs": {"id": "panel"}, "text": "panel-open"}]}}}),
            ("worker.terminate", {"workerId": "w_fmt"}),
            ("coro.close", {"coroId": "directive_eval"}),
        ]
        exp_ret = {"open": True, "label": "panel-open"}
        harness = (
            f"// Alpine reactive DOM + Worker + coro.yield harness grounded in real-OSS {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_06(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_tool_call_msg("n1", "worker.terminate", {"workerId": "w_fmt"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="dev", subtrack="coro_yield_browser_worker", language="javascript",
            prompt=f"Execute the reactive DOM/worker/coroutine harness in `app.js` grounded in real-OSS `{slug}` (`{prov['license']}`). Drive `directive_eval` (`coro.spawn`/`coro.resume`/`coro.yield`/`coro.close`) alongside `event.recv`, `worker.*`, `storage.localSet`, and `dom.commit`, then return the final JSON summary.",
            files={"app.js": harness, **up}, entry="app.js",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.yield", "coro.close", "event.recv", "dom.commit", "storage.localSet", "worker.spawn", "worker.postMessage", "worker.terminate"],
            initial_world={"coro": coro_spec, "browser": {"local": {}, "session": {}}, "events": events, "responses": []},
            visible_world={"ossRepo": slug, "browser": {"local": {}, "session": {}}},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_06,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 06/10] dev   coro+domw  {tid:44s} GOLD=PASS NEG=REJECT eff={st['effects']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-07 (train, C): antirez/kilo — Messy-I/O C + peerMutations + context.handover
    # -------------------------------------------------------------------------
    slug = "antirez/kilo"
    with clone_strict_oss_repo(slug, "BSD-2-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".c",), max_files=1, max_chars_per_file=2600, preferred_names=("kilo.c",))
        tid = f"s8b-w8-t8b-07-c-handover-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("fs.readText", {"path": "buf/draft.txt"}),
            ("io.write", {"stream": "stdout", "data": "PROMPT> "}),
            ("io.readLine", {"maxBytes": 256}),
            # After 1st io.readLine, peer mutation atomically updates buf/draft.txt!
            ("fs.readText", {"path": "buf/draft.txt"}),
            ("fs.writeText", {"path": "buf/saved.txt", "content": "line1:peer-updated\nline2:appended\n"}),
            ("io.write", {"stream": "stdout", "data": "SAVED 2 lines\n"}),
        ]
        peer_hooks = [
            {
                "afterCall": "io.readLine",
                "occurrence": 1,
                "mutation": {"operation": "fs.writeText", "path": "buf/draft.txt", "data": "line1:peer-updated\n"},
            }
        ]
        exp_ret = {"saved": "buf/saved.txt", "lines": 2, "peerSeen": True}
        harness = (
            f"/* Messy-I/O C buffer session with concurrent peer file update & context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]}) */\n"
            f"/* STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])} */\n"
            f"/* Note: context.handover is enabled; compact mid-session after reading user input before re-reading buf/draft.txt. */\n"
            f"/* EXPECTED_RETURN: {json.dumps(exp_ret)} */\n"
        )
        def _neg_07(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "buf/draft.txt"}))
            # Skipping io.write prompt and writing wrong saved file -> must reject!
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "buf/saved.txt", "content": "stale\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="messy_io_c_handover", language="c",
            prompt=f"Execute the messy-I/O C editor-buffer pipeline in `editor_io.c` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `buf/draft.txt`, flush the interactive prompt (`io.write`) before reading stdin (`io.readLine`), use `context.handover` if compacting context, re-read `buf/draft.txt` after the concurrent peer update, save `buf/saved.txt`, write confirmation to stdout, and return the summary.",
            files={"editor_io.c": harness, **up}, entry="editor_io.c",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText", "io.write", "io.readLine"],
            initial_world={
                "fs": {"buf/draft.txt": "line1:initial\n"},
                "posixFs": True,
                "stdin": "",
                "flushes": [{"afterWrite": {"stream": "stdout", "data": "PROMPT> "}, "data": "line2:appended\n"}],
                "peerMutations": peer_hooks,
            },
            visible_world={"ossRepo": slug, "fsFiles": ["buf/draft.txt"], "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_07,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            handover_after_idx=2,
            handover_state="Read initial buf/draft.txt, emitted PROMPT>, read stdin line 'line2:appended'. Next: re-read buf/draft.txt for peer mutation, write buf/saved.txt, print SAVED 2 lines.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 07/10] train c+handover {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-08 (train, Bash): dylanaraps/pure-bash-bible — Messy-I/O Bash + proc.exec + context.handover
    # -------------------------------------------------------------------------
    slug = "dylanaraps/pure-bash-bible"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".md", ".sh"), max_files=1, max_chars_per_file=2400, preferred_names=("README", "test"))
        tid = f"s8b-w8-t8b-08-bash-handover-{slug_id(slug).replace('_', '-')}"
        proc_spec = {"cmd": "/bin/sh", "argv": ["-c", "grep -c '^ERR:' logs/app.log"]}
        calls = [
            ("fs.readText", {"path": "logs/app.log"}),
            ("proc.exec", proc_spec),
            ("fs.writeText", {"path": "logs/summary.env", "content": "ERR_COUNT=2\nSTATUS=ALERT\n"}),
            ("io.write", {"stream": "stdout", "data": "ERR_COUNT=2 STATUS=ALERT\n"}),
        ]
        exp_ret = {"errCount": 2, "status": "ALERT", "summaryPath": "logs/summary.env"}
        harness = (
            f"#!/usr/bin/env bash\n"
            f"# Messy-I/O Bash log triage pipeline with proc.exec & context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"# STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"# EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_08(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "logs/app.log"}))
            # Disallowed/wrong proc.exec command -> must reject!
            r = sess.step(_tool_call_msg("n1", "proc.exec", {"cmd": "/bin/sh", "argv": ["-c", "echo wrong"]}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="messy_io_bash_handover", language="bash",
            prompt=f"Execute the messy-I/O Bash log triage script in `triage.sh` grounded in real-OSS `{slug}` (`{prov['license']}`). Inspect `logs/app.log`, run the declared `proc.exec` filter, optionally compact via `context.handover`, write `logs/summary.env`, emit stdout status, and return the JSON summary.",
            files={"triage.sh": harness, **up}, entry="triage.sh",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText", "io.write", "proc.exec"],
            initial_world={
                "fs": {"logs/app.log": "INFO:boot\nERR:timeout\nINFO:retry\nERR:eof\n"},
                "posixFs": True,
                "allowedProcesses": [proc_spec],
            },
            visible_world={"ossRepo": slug, "fsFiles": ["logs/app.log"], "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_08,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            handover_after_idx=1,
            handover_state="Read logs/app.log and counted ERR_COUNT=2 via proc.exec. Next: write logs/summary.env and emit stdout.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 08/10] train sh+handover {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-09 (dev, TS): unjs/ofetch — Messy-I/O TS HTTP retry + SQLite + FS + context.handover
    # -------------------------------------------------------------------------
    slug = "unjs/ofetch"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts",), max_files=1, max_chars_per_file=2400, preferred_names=("fetch", "index", "base"))
        tid = f"s8b-w8-t8b-09-ts-handover-{slug_id(slug).replace('_', '-')}"
        calls = [
            ("http.request", {"method": "GET", "url": "https://sync.example.test/items"}),
            ("http.request", {"method": "GET", "url": "https://sync.example.test/items"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO items (id, sku) VALUES (1, 'alpha'), (2, 'beta');"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT id, sku FROM items ORDER BY id;"}),
            ("fs.writeText", {"path": "cache/items.json", "content": "[{\"id\":1,\"sku\":\"alpha\"},{\"id\":2,\"sku\":\"beta\"}]\n"}),
        ]
        exp_ret = {"synced": 2, "retried": True, "cache": "cache/items.json"}
        harness = (
            f"// Messy-I/O TS HTTP-retry -> SQLite -> FS cache pipeline with context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_09(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "http.request", calls[0][1]))
            # Skip retry and jump straight to db.exec -> causal violation!
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "cache/items.json", "content": "[]\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="dev", subtrack="messy_io_ts_handover", language="typescript",
            prompt=f"Execute the messy-I/O TypeScript sync pipeline in `sync.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Handle the transient HTTP 502 retry on `https://sync.example.test/items`, optionally compact with `context.handover`, persist items transactionally to SQLite (`db.exec`/`db.query`), write `cache/items.json`, and return the summary.",
            files={"sync.ts": harness, **up}, entry="sync.ts",
            declared_tools=["code.load", "context.handover", "http.request", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "db": {"seed_sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, sku TEXT NOT NULL);"},
                "fs": {"cache/.keep": ""},
                "posixFs": True,
                "faultRules": [{"kind": "http_status_override", "url": "https://sync.example.test/items", "at_call_index": 0, "status": 502, "body": "{\"error\":\"bad_gateway\"}"}],
                "responses": [{"request": {"method": "GET", "url": "https://sync.example.test/items"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "[{\"id\":1,\"sku\":\"alpha\"},{\"id\":2,\"sku\":\"beta\"}]"}}],
            },
            visible_world={"ossRepo": slug, "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_09,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            handover_after_idx=1,
            handover_state="HTTP retry succeeded with 2 items ([alpha, beta]). Next: insert into SQLite inside transaction, verify query, write cache/items.json.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 09/10] dev   ts+handover {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8B-10 (dev, WASM): bytecodealliance/wasm-tools — Binary WASM + coro.* + context.handover
    # -------------------------------------------------------------------------
    slug = "bytecodealliance/wasm-tools"
    with clone_strict_oss_repo(slug, "Apache-2.0", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs", ".wat"), max_files=1, max_chars_per_file=2400, preferred_names=("validate", "lib.rs", "main.rs"))
        tid = f"s8b-w8-t8b-10-wasm-handover-{slug_id(slug).replace('_', '-')}"
        # Real minimal valid WebAssembly binary module (magic \0asm + version 1) + custom section "tag"
        wasm_in = b"\x00asm\x01\x00\x00\x00"
        wasm_out = b"\x00asm\x01\x00\x00\x00\x00\x07\x03tagOK!"
        in_b64 = base64.b64encode(wasm_in).decode("ascii")
        out_b64 = base64.b64encode(wasm_out).decode("ascii")
        coro_spec = {
            "scripts": {
                "wasm_pass": [
                    {"matchMessage": {"op": "validate_header", "bytes": 8}, "output": {"magicOk": True, "version": 1}, "done": False},
                    {"matchMessage": {"op": "append_custom", "name": "tag", "payload": "OK!"}, "output": {"newBytes": 17, "base64": out_b64}, "done": True},
                ]
            }
        }
        calls = [
            ("fs.readBytes", {"path": "mod/input.wasm"}),
            ("coro.spawn", {"coroId": "wasm_pass", "role": "wasm_rewriter", "program": "wasm_custom_section", "init": {"strict": True}}),
            ("coro.resume", {"coroId": "wasm_pass", "message": {"op": "validate_header", "bytes": 8}}),
            ("coro.resume", {"coroId": "wasm_pass", "message": {"op": "append_custom", "name": "tag", "payload": "OK!"}}),
            ("coro.close", {"coroId": "wasm_pass"}),
            ("fs.writeBytes", {"path": "mod/tagged.wasm", "base64": out_b64}),
            ("io.write", {"stream": "stdout", "data": "WASM_OK bytes=17\n"}),
        ]
        exp_ret = {"version": 1, "inBytes": 8, "outBytes": 17, "output": "mod/tagged.wasm"}
        harness = (
            f";; Messy-I/O Binary WASM rewrite + coro.* + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f";; STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f";; EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_10(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "mod/input.wasm"}))
            # Writing corrupted non-WASM bytes without running coro pass -> must reject!
            r = sess.step(_tool_call_msg("n1", "fs.writeBytes", {"path": "mod/tagged.wasm", "base64": base64.b64encode(b"BAD").decode()}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="dev", subtrack="messy_io_wasm_handover", language="wasm",
            prompt=f"Execute the binary WebAssembly module inspection and custom-section rewrite pipeline in `rewrite.wat` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `mod/input.wasm` with `fs.readBytes`, run the `wasm_pass` coroutine, optionally compact with `context.handover`, write `mod/tagged.wasm` via `fs.writeBytes`, emit stdout summary, and return the JSON result.",
            files={"rewrite.wat": harness, **up}, entry="rewrite.wat",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.resume", "coro.close", "fs.readBytes", "fs.writeBytes", "io.write"],
            initial_world={"coro": coro_spec, "binaryFs": {"mod/input.wasm": in_b64}},
            visible_world={"ossRepo": slug, "binaryFiles": ["mod/input.wasm"], "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_10,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            handover_after_idx=2,
            handover_state="Validated 8-byte WASM v1 header via wasm_pass. Next: append custom section 'tag'='OK!', close coro, write mod/tagged.wasm, print WASM_OK.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [8B 10/10] dev   wasm+ho    {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return train_rows, dev_rows, verif_log
