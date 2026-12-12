"""Track 9C — 10 Multi-File Native Interpreters, Stripped/Lazy WASM Multi-Func Bridge & `coro.*` Host-Callback Tasks (7 train / 3 dev).

Runtime: `ReactiveSession` (`bridge_train.jsonl`: 7, `bridge_dev.jsonl`: 3).
Composition:
  - 3 Multi-File Native Interpreters / VMs in Reactive Bridge (2 train / 1 dev):
      9C-01 (train, C/Lisp): `jart/sectorlisp`     — S-Expr Lisp Interpreter + `coro.*` + FS/IO
      9C-02 (train, Go/JS):  `robertkrimen/otto`   — JS VM Bytecode Evaluator + `coro.*` + SQLite + `context.handover`
      9C-03 (dev,   Rust):   `koto-lang/koto`      — Stack-VM Interpreter + `coro.fork` DAG + FS/IO + `context.handover`
  - 4 Real Stripped/Lazy WASM Multi-Func Bridge tasks (`wat2wasm` + `wasm-strip`, 3 train / 1 dev):
      9C-04 (train, WASM):   `wasm3/wasm3`             — Stripped 4-func WASM lazy-lift + `coro.*` + FS + `context.handover`
      9C-05 (train, WASM):   `WebAssembly/wasm-c-api`  — Stripped multi-func WASM CRC/frame codec + `coro.*` + binary FS
      9C-06 (train, WASM):   `wasmi-labs/wasmi`        — Stripped multi-func WASM state-machine + `coro.fork` DAG + binary FS
      9C-07 (dev,   WASM):   `svaarala/duktape`        — Stripped multi-func WASM bytecode-dispatch + SQLite + `coro.*` + `context.handover`
  - 3 Multi-File `coro.*` Host-Callback Execution tasks (2 train / 1 dev):
      9C-08 (train, JS):     `WiseLibs/better-sqlite3` — Transactional SQLite Ledger + `coro.fork` dual-shard audit + DAG
      9C-09 (train, JS):     `koajs/koa`               — HTTP Middleware 503->200 Retry + `coro.yield` + FS + `context.handover`
      9C-10 (dev,   TS):     `lit/lit`                 — Reactive Browser DOM/Worker/Storage + `coro.fork` DAG + `context.handover`

Every single task passes:
  - Strict permissive OSS license & zero overlap with all `runs/*`
  - Live `ReactiveHost` recording + `verified_messages` replay (10/10 GOLD PASS)
  - Corrupted negative control replay in `ReactiveSession` (10/10 NEG REJECT)
  - Live `context.handover` verification where declared + `coro.fork` causal DAG commutativity & violation rejection!
"""
from __future__ import annotations

import base64
import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage9_wave9_common import (
    LINEAGE,
    TRACK9C_NAME,
    clone_strict_oss_repo,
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

    messages = verified_messages(task, entry)
    if len(messages) < 6:
        raise RuntimeError(f"{row_id}: verified_messages too short ({len(messages)})")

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

    commute_passed = None
    causal_violation_rejected = None
    if dag_commute_swap is not None:
        swapped = [expected_effects[i] for i in dag_commute_swap]
        res_commute = grade_causal_effect_trace(swapped, expected_effects)
        if not res_commute["passed"]:
            raise RuntimeError(f"{row_id}: coro.fork branches failed DAG commutativity: {res_commute}")
        commute_passed = True
        spawn_i = next(i for i, e in enumerate(expected_effects) if e["operation"] == "coro.spawn")
        dep_i = next(i for i, e in enumerate(expected_effects) if i > spawn_i and e["operation"] in ("coro.resume", "coro.fork"))
        bad_order = list(expected_effects)
        bad_order[spawn_i], bad_order[dep_i] = bad_order[dep_i], bad_order[spawn_i]
        res_bad = grade_causal_effect_trace(bad_order, expected_effects)
        if res_bad["passed"]:
            raise RuntimeError(f"{row_id}: causal violation unexpectedly passed!")
        causal_violation_rejected = True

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
        "track": TRACK9C_NAME,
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
        "track": "9C",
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


def mine_track_9c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 10 Track 9C ReactiveSession tasks (7 train / 3 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 9C] Mining 10 Native Interpreter, Stripped WASM & coro.* Bridge Tasks (7 train / 3 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 9C-01 (train, C/Lisp): jart/sectorlisp — Multi-File Lisp Interpreter + coro.* + FS/IO
    # -------------------------------------------------------------------------
    slug = "jart/sectorlisp"
    with clone_strict_oss_repo(slug, "ISC", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".c", ".lisp", ".txt", ".md"), max_files=2, max_chars_per_file=2000, preferred_names=("lisp.c", "sectorlisp", "README"))
        tid = f"s9-w9-t9c-01-interp-lisp-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "lisp_eval": [
                    {"matchMessage": {"expr": "(CONS (QUOTE A) (CONS (QUOTE B) NIL))"}, "output": {"val": "(A B)", "consCells": 2}, "done": False},
                    {"matchMessage": {"expr": "(CAR (CDR (QUOTE (A B C))))"}, "output": {"val": "B", "gcReclaimed": 1}, "done": True},
                ]
            },
            "yieldMessages": [{"gcSafePoint": True}],
        }
        calls = [
            ("fs.readText", {"path": "prog/forms.lisp"}),
            ("coro.spawn", {"coroId": "lisp_eval", "role": "sexpr_interpreter", "program": "sectorlisp_mc_eval", "init": {"arena": 256}}),
            ("coro.resume", {"coroId": "lisp_eval", "message": {"expr": "(CONS (QUOTE A) (CONS (QUOTE B) NIL))"}}),
            ("coro.yield", {"value": {"checkpoint": "after_cons", "cells": 2}}),
            ("coro.resume", {"coroId": "lisp_eval", "message": {"expr": "(CAR (CDR (QUOTE (A B C))))"}}),
            ("coro.close", {"coroId": "lisp_eval"}),
            ("fs.writeText", {"path": "out/eval_trace.json", "content": "{\"forms\":[\"(A B)\",\"B\"],\"consCells\":2}\n"}),
            ("io.write", {"stream": "stdout", "data": "LISP_OK (A B) => B\n"}),
        ]
        exp_ret = {"results": ["(A B)", "B"], "consCells": 2, "trace": "out/eval_trace.json"}
        harness = (
            f"/* Multi-file S-Expr Lisp interpreter bridge grounded in {slug} ({prov['license']}, {prov['revision'][:10]}) */\n"
            f"/* STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])} */\n"
            f"/* EXPECTED_RETURN: {json.dumps(exp_ret)} */\n"
        )
        def _neg_01(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "prog/forms.lisp"}))
            r = sess.step(_tool_call_msg("n1", "coro.resume", {"coroId": "lisp_eval", "message": {"expr": "UNSPAWNED"}}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="native_interpreter_lisp", language="c",
            prompt=f"Execute the multi-file S-expression Lisp interpreter bridge in `interp_driver.c` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `prog/forms.lisp`, step the `lisp_eval` coroutine evaluator across both forms with a `coro.yield` GC safepoint, write `out/eval_trace.json`, emit stdout summary, and return the JSON result.",
            files={"interp_driver.c": harness, **up}, entry="interp_driver.c",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.yield", "coro.close", "fs.readText", "fs.writeText", "io.write"],
            initial_world={"coro": coro_spec, "fs": {"prog/forms.lisp": "(CONS (QUOTE A) (CONS (QUOTE B) NIL))\n(CAR (CDR (QUOTE (A B C))))\n", "out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "fsFiles": ["prog/forms.lisp"]},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_01,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 01/10] train interp+c   {tid:44s} GOLD=PASS NEG=REJECT eff={st['effects']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-02 (train, Go/JS): robertkrimen/otto — Multi-File JS VM + SQLite + context.handover
    # -------------------------------------------------------------------------
    slug = "robertkrimen/otto"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=2, max_chars_per_file=2000, preferred_names=("otto.go", "runtime.go", "eval"))
        tid = f"s9-w9-t9c-02-interp-jsvm-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "otto_vm": [
                    {"matchMessage": {"chunk": "var acc = 10; acc = acc * 3 + 7;"}, "output": {"acc": 37, "pc": 12}, "done": False},
                    {"matchMessage": {"chunk": "acc - 5"}, "output": {"acc": 32, "halted": True}, "done": True},
                ]
            },
            "yieldMessages": [{"persistGlobals": True}],
        }
        calls = [
            ("coro.spawn", {"coroId": "otto_vm", "role": "js_vm", "program": "otto_runtime_eval", "init": {"strict": True}}),
            ("coro.resume", {"coroId": "otto_vm", "message": {"chunk": "var acc = 10; acc = acc * 3 + 7;"}}),
            ("coro.yield", {"value": {"snapshotGlobal": "acc", "value": 37}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO vm_globals (k, v) VALUES ('acc', 37);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("coro.resume", {"coroId": "otto_vm", "message": {"chunk": "acc - 5"}}),
            ("db.exec", {"sql": "UPDATE vm_globals SET v = 32 WHERE k = 'acc';"}),
            ("db.query", {"sql": "SELECT k, v FROM vm_globals ORDER BY k;"}),
            ("coro.close", {"coroId": "otto_vm"}),
        ]
        exp_ret = {"finalAcc": 32, "persisted": True}
        harness = (
            f"// Multi-file Go JS-VM interpreter + SQLite state persistence + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_02(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.query", {"sql": "SELECT * FROM nonexistent_table;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="native_interpreter_jsvm_db", language="go",
            prompt=f"Execute the multi-file JS VM interpreter and SQLite checkpoint harness in `vm_bridge.go` grounded in real-OSS `{slug}` (`{prov['license']}`). Run `otto_vm` across two JS chunks, persist `acc` into `vm_globals` via transactional `db.exec`/`db.query`, optionally compact via `context.handover`, close the VM coroutine, and return the summary.",
            files={"vm_bridge.go": harness, **up}, entry="vm_bridge.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.resume", "coro.yield", "coro.close", "db.exec", "db.query"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE vm_globals (k TEXT PRIMARY KEY, v INTEGER NOT NULL);"}},
            visible_world={"ossRepo": slug, "dbEngine": "sqlite3", "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_02,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            handover_after_idx=5,
            handover_state="Committed vm_globals(acc=37) after chunk 1. Next: resume otto_vm with 'acc - 5', update acc=32, query vm_globals, close coro.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 02/10] train interp+go  {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-03 (dev, Rust): koto-lang/koto — Stack-VM + coro.fork DAG + context.handover
    # -------------------------------------------------------------------------
    slug = "koto-lang/koto"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=2000, preferred_names=("vm.rs", "bytecode", "lib.rs"))
        tid = f"s9-w9-t9c-03-interp-vmfork-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "koto_vm": [
                    {"matchMessage": {"op": "load_chunk", "ops": 6}, "output": {"loaded": True, "regs": 4}, "done": False},
                    {"matchMessage": {"branch": "left", "x": 9}, "output": {"res": 27}, "done": True},
                    {"matchMessage": {"branch": "right", "x": 4}, "output": {"res": 16}, "done": True},
                ]
            }
        }
        calls = [
            ("fs.readText", {"path": "bytecode/chunk.koto"}),
            ("coro.spawn", {"coroId": "koto_vm", "role": "stack_vm", "program": "koto_bytecode_vm", "init": {"regs": 4}}),
            ("coro.resume", {"coroId": "koto_vm", "message": {"op": "load_chunk", "ops": 6}}),
            ("coro.fork", {"coroId": "koto_vm", "newCoroId": "vm_left"}),
            ("coro.fork", {"coroId": "koto_vm", "newCoroId": "vm_right"}),
            ("coro.resume", {"coroId": "vm_left", "message": {"branch": "left", "x": 9}}),
            ("coro.resume", {"coroId": "vm_right", "message": {"branch": "right", "x": 4}}),
            ("coro.close", {"coroId": "vm_left"}),
            ("coro.close", {"coroId": "vm_right"}),
            ("fs.writeText", {"path": "out/vm_merge.json", "content": "{\"left\":27,\"right\":16,\"sum\":43}\n"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 6, 8, 5, 7, 9]
        exp_ret = {"left": 27, "right": 16, "sum": 43, "out": "out/vm_merge.json"}
        harness = (
            f"// Multi-file Rust stack-VM interpreter + coro.fork speculative branches grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f"// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_03(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "bytecode/chunk.koto"}))
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "out/vm_merge.json", "content": "{}\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="dev", subtrack="native_interpreter_vm_fork", language="rust",
            prompt=f"Execute the multi-file Rust stack-VM speculative branch interpreter in `vm_harness.rs` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `bytecode/chunk.koto`, load the chunk into `koto_vm`, fork commuting VM instances `vm_left` and `vm_right`, optionally compact via `context.handover`, write `out/vm_merge.json`, and return the merged result.",
            files={"vm_harness.rs": harness, **up}, entry="vm_harness.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.close", "fs.readText", "fs.writeText"],
            initial_world={"coro": coro_spec, "fs": {"bytecode/chunk.koto": "LOAD 0 3; MUL; RET\n", "out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "fsFiles": ["bytecode/chunk.koto"], "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_03,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=4,
            handover_state="Loaded chunk.koto and forked vm_left & vm_right. Next: resume both branches, close both, write out/vm_merge.json.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 03/10] dev   interp+rs  {tid:44s} GOLD=PASS NEG=REJECT COMMUTE=PASS HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-04 (train, WASM): wasm3/wasm3 — Real Stripped 4-Func WASM Lazy-Lift Bridge
    # -------------------------------------------------------------------------
    slug = "wasm3/wasm3"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".c", ".h"), max_files=1, max_chars_per_file=2000, preferred_names=("m3_exec", "m3_compile", "wasm3.h"))
        tid = f"s9-w9-t9c-04-wasm-strip-{slug_id(slug).replace('_', '-')}"
        wat_src = """(module
  (func $mix (param i32 i32) (result i32)
    local.get 0
    i32.const 31
    i32.mul
    local.get 1
    i32.xor)
  (func $fold (param i32) (result i32)
    local.get 0
    i32.const 7
    call $mix
    i32.const 13
    i32.add)
  (func (export "entry_a") (param i32) (result i32)
    local.get 0
    call $fold)
  (func (export "entry_b") (param i32 i32) (result i32)
    local.get 0
    local.get 1
    call $mix)
)
"""
        stripped_bytes, stripped_b64 = compile_and_strip_wat(wat_src)
        nbytes = len(stripped_bytes)
        coro_spec = {
            "scripts": {
                "wasm_lifter": [
                    {"matchMessage": {"op": "lazy_lift", "export": "entry_a", "arg": 5}, "output": {"liftedFuncs": [0, 1, 2], "val": 165}, "done": False},
                    {"matchMessage": {"op": "lazy_lift", "export": "entry_b", "args": [5, 9]}, "output": {"liftedFuncs": [0, 3], "val": 146}, "done": True},
                ]
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/stripped_4f.wasm"}),
            ("coro.spawn", {"coroId": "wasm_lifter", "role": "lazy_wasm_bridge", "program": "wasm3_lazy_lift", "init": {"stripped": True, "bytes": nbytes}}),
            ("coro.resume", {"coroId": "wasm_lifter", "message": {"op": "lazy_lift", "export": "entry_a", "arg": 5}}),
            ("coro.resume", {"coroId": "wasm_lifter", "message": {"op": "lazy_lift", "export": "entry_b", "args": [5, 9]}}),
            ("coro.close", {"coroId": "wasm_lifter"}),
            ("fs.writeText", {"path": "out/lift_report.json", "content": f"{{\"bytes\":{nbytes},\"entry_a\":165,\"entry_b\":146}}\n"}),
            ("io.write", {"stream": "stdout", "data": f"WASM_STRIP_OK bytes={nbytes} a=165 b=146\n"}),
        ]
        exp_ret = {"bytes": nbytes, "entry_a": 165, "entry_b": 146, "stripped": True}
        harness = (
            f";; Stripped multi-func WASM lazy-lift bridge grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f";; Compiled via wat2wasm + wasm-strip ({nbytes} bytes, 4 functions, debug/name sections stripped)\n"
            f";; STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f";; EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_04(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/stripped_4f.wasm"}))
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "out/lift_report.json", "content": "{\"entry_a\":0}\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="wasm_lazy_multifunc_bridge", language="wasm",
            prompt=f"Execute the stripped multi-function WASM lazy-lift bridge in `lazy_lift.wat` grounded in real-OSS `{slug}` (`{prov['license']}`). Read the `wasm-strip`-stripped binary `bin/stripped_4f.wasm` ({nbytes} bytes), lazily lift `entry_a(5)` and `entry_b(5, 9)` via `wasm_lifter`, optionally compact via `context.handover`, write `out/lift_report.json`, emit stdout summary, and return the JSON result.",
            files={"lazy_lift.wat": harness, "disasm/module.wat": wat_src, **up}, entry="lazy_lift.wat",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.resume", "coro.close", "fs.readBytes", "fs.writeText", "io.write"],
            initial_world={"coro": coro_spec, "binaryFs": {"bin/stripped_4f.wasm": stripped_b64}, "fs": {"out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "binaryFiles": ["bin/stripped_4f.wasm"], "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_04,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "wasm_stripped_bytes": nbytes},
            handover_after_idx=2,
            handover_state=f"Read {nbytes}-byte stripped WASM and lifted entry_a(5)=165. Next: lift entry_b(5,9)=146, close coro, write out/lift_report.json, emit stdout.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 04/10] train wasm+strip {tid:44s} GOLD=PASS NEG=REJECT HO=OK ({nbytes}B) RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-05 (train, WASM): WebAssembly/wasm-c-api — Stripped Multi-Func WASM Codec + Binary FS
    # -------------------------------------------------------------------------
    slug = "WebAssembly/wasm-c-api"
    with clone_strict_oss_repo(slug, "Apache-2.0", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".h", ".c", ".cc"), max_files=1, max_chars_per_file=2000, preferred_names=("wasm.h", "hello.c", "callback"))
        tid = f"s9-w9-t9c-05-wasm-codec-{slug_id(slug).replace('_', '-')}"
        wat_src = """(module
  (func $rotl (param i32 i32) (result i32)
    local.get 0
    local.get 1
    i32.rotl)
  (func $crc_step (param i32 i32) (result i32)
    local.get 0
    i32.const 3
    call $rotl
    local.get 1
    i32.xor)
  (func (export "digest2") (param i32 i32) (result i32)
    local.get 0
    local.get 1
    call $crc_step)
)
"""
        stripped_bytes, stripped_b64 = compile_and_strip_wat(wat_src)
        patched_bytes = stripped_bytes + b"\x00\x06\x03crcOK"
        patched_b64 = base64.b64encode(patched_bytes).decode("ascii")
        coro_spec = {
            "scripts": {
                "codec_bridge": [
                    {"matchMessage": {"call": "digest2", "a": 17, "b": 42}, "output": {"digest": ((17 << 3) ^ 42)}, "done": False},
                    {"matchMessage": {"op": "stamp_custom", "tag": "crc", "payload": "OK"}, "output": {"outBytes": len(patched_bytes)}, "done": True},
                ]
            }
        }
        digest_val = (17 << 3) ^ 42
        calls = [
            ("fs.readBytes", {"path": "mod/codec_stripped.wasm"}),
            ("fs.readText", {"path": "cfg/inputs.json"}),
            ("coro.spawn", {"coroId": "codec_bridge", "role": "wasm_capi_host", "program": "wasm_codec_bridge", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "codec_bridge", "message": {"call": "digest2", "a": 17, "b": 42}}),
            ("coro.resume", {"coroId": "codec_bridge", "message": {"op": "stamp_custom", "tag": "crc", "payload": "OK"}}),
            ("coro.close", {"coroId": "codec_bridge"}),
            ("fs.writeBytes", {"path": "mod/codec_stamped.wasm", "base64": patched_b64}),
            ("io.write", {"stream": "stdout", "data": f"CODEC_WASM digest={digest_val} out={len(patched_bytes)}\n"}),
        ]
        exp_ret = {"digest": digest_val, "inBytes": len(stripped_bytes), "outBytes": len(patched_bytes)}
        harness = (
            f";; Stripped multi-func WASM codec bridge grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f";; STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f";; EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_05(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "mod/codec_stripped.wasm"}))
            r = sess.step(_tool_call_msg("n1", "fs.writeBytes", {"path": "mod/codec_stamped.wasm", "base64": base64.b64encode(b"INVALID").decode()}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="wasm_lazy_multifunc_bridge", language="wasm",
            prompt=f"Execute the stripped multi-function WASM codec host bridge in `codec_bridge.wat` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `mod/codec_stripped.wasm` and `cfg/inputs.json`, invoke `digest2(17, 42)` and stamp custom section `crc` via `codec_bridge`, write `mod/codec_stamped.wasm`, emit stdout, and return the JSON result.",
            files={"codec_bridge.wat": harness, "disasm/codec.wat": wat_src, **up}, entry="codec_bridge.wat",
            declared_tools=["code.load", "coro.spawn", "coro.resume", "coro.close", "fs.readBytes", "fs.readText", "fs.writeBytes", "io.write"],
            initial_world={"coro": coro_spec, "binaryFs": {"mod/codec_stripped.wasm": stripped_b64}, "fs": {"cfg/inputs.json": "{\"a\":17,\"b\":42}\n"}, "posixFs": True},
            visible_world={"ossRepo": slug, "binaryFiles": ["mod/codec_stripped.wasm"], "fsFiles": ["cfg/inputs.json"]},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_05,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "wasm_stripped_bytes": len(stripped_bytes)},
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 05/10] train wasm+codec {tid:44s} GOLD=PASS NEG=REJECT ({len(stripped_bytes)}B) RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-06 (train, WASM): wasmi-labs/wasmi — Stripped Multi-Func WASM + coro.fork DAG
    # -------------------------------------------------------------------------
    slug = "wasmi-labs/wasmi"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=1, max_chars_per_file=2000, preferred_names=("engine", "executor", "lib.rs"))
        tid = f"s9-w9-t9c-06-wasm-fork-{slug_id(slug).replace('_', '-')}"
        wat_src = """(module
  (func $scale (param i32 i32) (result i32)
    local.get 0
    local.get 1
    i32.mul)
  (func (export "branch_p") (param i32) (result i32)
    local.get 0
    i32.const 4
    call $scale
    i32.const 1
    i32.add)
  (func (export "branch_q") (param i32) (result i32)
    local.get 0
    i32.const 5
    call $scale
    i32.const 2
    i32.sub)
)
"""
        stripped_bytes, stripped_b64 = compile_and_strip_wat(wat_src)
        coro_spec = {
            "scripts": {
                "wasmi_inst": [
                    {"matchMessage": {"op": "instantiate", "bytes": len(stripped_bytes)}, "output": {"exports": ["branch_p", "branch_q"]}, "done": False},
                    {"matchMessage": {"call": "branch_p", "x": 6}, "output": {"p": 25}, "done": True},
                    {"matchMessage": {"call": "branch_q", "x": 6}, "output": {"q": 28}, "done": True},
                ]
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/fsm_stripped.wasm"}),
            ("coro.spawn", {"coroId": "wasmi_inst", "role": "wasm_engine", "program": "wasmi_multi_export", "init": {"fuel": 1000}}),
            ("coro.resume", {"coroId": "wasmi_inst", "message": {"op": "instantiate", "bytes": len(stripped_bytes)}}),
            ("coro.fork", {"coroId": "wasmi_inst", "newCoroId": "eval_p"}),
            ("coro.fork", {"coroId": "wasmi_inst", "newCoroId": "eval_q"}),
            ("coro.resume", {"coroId": "eval_p", "message": {"call": "branch_p", "x": 6}}),
            ("coro.resume", {"coroId": "eval_q", "message": {"call": "branch_q", "x": 6}}),
            ("coro.close", {"coroId": "eval_p"}),
            ("coro.close", {"coroId": "eval_q"}),
            ("fs.writeText", {"path": "out/wasm_fork.json", "content": "{\"p\":25,\"q\":28,\"total\":53}\n"}),
        ]
        swap_idx = [0, 1, 2, 4, 3, 6, 8, 5, 7, 9]
        exp_ret = {"p": 25, "q": 28, "total": 53}
        harness = (
            f";; Stripped multi-func WASM + coro.fork dual-export execution grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f";; STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f";; EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_06(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/fsm_stripped.wasm"}))
            r = sess.step(_tool_call_msg("n1", "coro.fork", {"coroId": "wasmi_inst", "newCoroId": "eval_p"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="wasm_lazy_multifunc_fork_bridge", language="wasm",
            prompt=f"Execute the stripped multi-function WASM `coro.fork` dual-export bridge in `wasmi_fork.wat` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `bin/fsm_stripped.wasm`, instantiate `wasmi_inst`, fork commuting branches `eval_p` and `eval_q` for `branch_p(6)` and `branch_q(6)`, write `out/wasm_fork.json`, and return the summary.",
            files={"wasmi_fork.wat": harness, "disasm/fsm.wat": wat_src, **up}, entry="wasmi_fork.wat",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.close", "fs.readBytes", "fs.writeText"],
            initial_world={"coro": coro_spec, "binaryFs": {"bin/fsm_stripped.wasm": stripped_b64}, "fs": {"out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "binaryFiles": ["bin/fsm_stripped.wasm"]},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_06,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "wasm_stripped_bytes": len(stripped_bytes)},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 06/10] train wasm+fork  {tid:44s} GOLD=PASS NEG=REJECT COMMUTE=PASS RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-07 (dev, WASM): svaarala/duktape — Stripped Multi-Func WASM + SQLite + context.handover
    # -------------------------------------------------------------------------
    slug = "svaarala/duktape"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".c", ".h"), max_files=1, max_chars_per_file=2000, preferred_names=("duk_js_executor", "duk_api", "duktape.h"))
        tid = f"s9-w9-t9c-07-wasm-dbho-{slug_id(slug).replace('_', '-')}"
        wat_src = """(module
  (func $step (param i32 i32) (result i32)
    local.get 0
    i32.const 3
    i32.mul
    local.get 1
    i32.add)
  (func (export "dispatch") (param i32 i32) (result i32)
    local.get 0
    local.get 1
    call $step)
)
"""
        stripped_bytes, stripped_b64 = compile_and_strip_wat(wat_src)
        coro_spec = {
            "scripts": {
                "duk_wasm": [
                    {"matchMessage": {"op": "dispatch", "acc": 4, "imm": 5}, "output": {"acc": 17}, "done": False},
                    {"matchMessage": {"op": "dispatch", "acc": 17, "imm": 2}, "output": {"acc": 53}, "done": True},
                ]
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/dispatch_stripped.wasm"}),
            ("coro.spawn", {"coroId": "duk_wasm", "role": "bytecode_wasm_bridge", "program": "duktape_wasm_dispatch", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "duk_wasm", "message": {"op": "dispatch", "acc": 4, "imm": 5}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO trace (step, acc) VALUES (1, 17);"}),
            ("coro.resume", {"coroId": "duk_wasm", "message": {"op": "dispatch", "acc": 17, "imm": 2}}),
            ("db.exec", {"sql": "INSERT INTO trace (step, acc) VALUES (2, 53);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT step, acc FROM trace ORDER BY step;"}),
            ("coro.close", {"coroId": "duk_wasm"}),
        ]
        exp_ret = {"steps": 2, "finalAcc": 53, "wasmBytes": len(stripped_bytes)}
        harness = (
            f";; Stripped multi-func WASM bytecode-dispatch + SQLite trace + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f";; STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n"
            f";; EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        )
        def _neg_07(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/dispatch_stripped.wasm"}))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE trace;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="dev", subtrack="wasm_lazy_multifunc_sqlite_handover", language="wasm",
            prompt=f"Execute the stripped multi-function WASM bytecode-dispatch and SQLite trace pipeline in `dispatch.wat` grounded in real-OSS `{slug}` (`{prov['license']}`). Read `bin/dispatch_stripped.wasm`, drive `duk_wasm` across two dispatch steps, persist both steps transactionally in `trace`, optionally compact via `context.handover`, query the trace, close the coroutine, and return the summary.",
            files={"dispatch.wat": harness, "disasm/dispatch.wat": wat_src, **up}, entry="dispatch.wat",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.resume", "coro.close", "fs.readBytes", "db.exec", "db.query"],
            initial_world={"coro": coro_spec, "binaryFs": {"bin/dispatch_stripped.wasm": stripped_b64}, "db": {"seed_sql": "CREATE TABLE trace (step INTEGER PRIMARY KEY, acc INTEGER NOT NULL);"}},
            visible_world={"ossRepo": slug, "binaryFiles": ["bin/dispatch_stripped.wasm"], "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_07,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "wasm_stripped_bytes": len(stripped_bytes)},
            handover_after_idx=4,
            handover_state="Dispatched step 1 -> acc=17 and inserted row 1 in open SQLite txn. Next: dispatch step 2 -> acc=53, insert row 2, COMMIT, query trace, close coro.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 07/10] dev   wasm+dbho  {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-08 (train, JS): WiseLibs/better-sqlite3 — SQLite Ledger + coro.fork DAG
    # -------------------------------------------------------------------------
    slug = "WiseLibs/better-sqlite3"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js", ".cpp", ".hpp"), max_files=2, max_chars_per_file=1800, preferred_names=("database", "transaction", "statement"))
        tid = f"s9-w9-t9c-08-corofork-db-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "ledger_mgr": [
                    {"matchMessage": {"cmd": "lock_snapshot", "version": 4}, "output": {"rows": 3, "locked": True}, "done": False},
                    {"matchMessage": {"audit": "debits"}, "output": {"debits": 1200}, "done": True},
                    {"matchMessage": {"audit": "credits"}, "output": {"credits": 1200}, "done": True},
                ]
            }
        }
        calls = [
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO entries (id, side, cents) VALUES (1, 'D', 700), (2, 'D', 500), (3, 'C', 1200);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT side, SUM(cents) AS total FROM entries GROUP BY side ORDER BY side;"}),
            ("coro.spawn", {"coroId": "ledger_mgr", "role": "ledger_auditor", "program": "sqlite_dual_audit", "init": {"version": 4}}),
            ("coro.resume", {"coroId": "ledger_mgr", "message": {"cmd": "lock_snapshot", "version": 4}}),
            ("coro.fork", {"coroId": "ledger_mgr", "newCoroId": "audit_debit"}),
            ("coro.fork", {"coroId": "ledger_mgr", "newCoroId": "audit_credit"}),
            ("coro.resume", {"coroId": "audit_debit", "message": {"audit": "debits"}}),
            ("coro.resume", {"coroId": "audit_credit", "message": {"audit": "credits"}}),
            ("coro.close", {"coroId": "audit_debit"}),
            ("coro.close", {"coroId": "audit_credit"}),
            ("fs.writeText", {"path": "reports/audit.json", "content": "{\"balanced\":true,\"cents\":1200}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 9, 11, 8, 10, 12]
        exp_ret = {"balanced": True, "debits": 1200, "credits": 1200, "report": "reports/audit.json"}
        harness = (
            f"// Multi-file SQLite ledger + coro.fork dual-shard auditor grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"exports.STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"exports.EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_08(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "db.exec", {"sql": "BEGIN TRANSACTION;"}))
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "reports/audit.json", "content": "{\"balanced\":false}\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="coro_fork_sqlite_ledger", language="javascript",
            prompt=f"Execute the transactional SQLite ledger + forked dual-shard audit harness in `audit.js` grounded in real-OSS `{slug}` (`{prov['license']}`). Insert ledger entries transactionally, aggregate by side via `db.query`, spawn `ledger_mgr`, fork commuting auditors `audit_debit` and `audit_credit`, write `reports/audit.json`, and return the audit summary.",
            files={"audit.js": harness, **up}, entry="audit.js",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE entries (id INTEGER PRIMARY KEY, side TEXT NOT NULL, cents INTEGER NOT NULL);"}, "fs": {"reports/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "dbEngine": "sqlite3"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_08,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 08/10] train coro+db    {tid:44s} GOLD=PASS NEG=REJECT COMMUTE=PASS RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-09 (train, JS): koajs/koa — Middleware HTTP 503->200 Retry + coro.yield + context.handover
    # -------------------------------------------------------------------------
    slug = "koajs/koa"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js",), max_files=2, max_chars_per_file=1800, preferred_names=("application.js", "context.js", "response.js"))
        tid = f"s9-w9-t9c-09-coro-http-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "koa_mw": [
                    {"matchMessage": {"stage": "upstream_err", "status": 503}, "output": {"action": "retry", "backoffMs": 50}, "done": False},
                    {"matchMessage": {"stage": "upstream_ok", "status": 200, "ver": "v9"}, "output": {"cached": True, "ver": "v9"}, "done": True},
                ]
            },
            "yieldMessages": [{"retryApproved": True}],
        }
        calls = [
            ("coro.spawn", {"coroId": "koa_mw", "role": "middleware_coro", "program": "koa_retry_mw", "init": {"maxRetries": 2}}),
            ("http.request", {"method": "GET", "url": "https://origin.example.test/config"}),
            ("coro.resume", {"coroId": "koa_mw", "message": {"stage": "upstream_err", "status": 503}}),
            ("coro.yield", {"value": {"waitingRetry": 1}}),
            ("http.request", {"method": "GET", "url": "https://origin.example.test/config"}),
            ("coro.resume", {"coroId": "koa_mw", "message": {"stage": "upstream_ok", "status": 200, "ver": "v9"}}),
            ("coro.close", {"coroId": "koa_mw"}),
            ("fs.writeText", {"path": "cache/config.json", "content": "{\"ver\":\"v9\",\"attempts\":2}\n"}),
        ]
        exp_ret = {"ver": "v9", "attempts": 2, "cache": "cache/config.json"}
        harness = (
            f"// Multi-file Koa middleware HTTP retry + coro.yield + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"exports.STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"exports.EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_09(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "http.request", {"method": "POST", "url": "https://bad.example.test/nope"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="train", subtrack="coro_http_retry_handover", language="javascript",
            prompt=f"Execute the Koa middleware HTTP retry coroutine harness in `middleware.js` grounded in real-OSS `{slug}` (`{prov['license']}`). Spawn `koa_mw`, handle the transient HTTP 503 via `coro.resume`/`coro.yield`, optionally compact via `context.handover`, retry `GET https://origin.example.test/config` to get HTTP 200, close `koa_mw`, write `cache/config.json`, and return the summary.",
            files={"middleware.js": harness, **up}, entry="middleware.js",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.resume", "coro.yield", "coro.close", "http.request", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "fs": {"cache/.keep": ""},
                "posixFs": True,
                "faultRules": [{"kind": "http_status_override", "url": "https://origin.example.test/config", "at_call_index": 0, "status": 503, "body": "{\"error\":\"overloaded\"}"}],
                "responses": [{"request": {"method": "GET", "url": "https://origin.example.test/config"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ver\":\"v9\"}"}}],
            },
            visible_world={"ossRepo": slug, "endpoint": "https://origin.example.test/config", "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_09,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            handover_after_idx=3,
            handover_state="Handled initial 503 from origin and yielded for retry. Next: retry GET config, resume koa_mw with 200 v9, close coro, write cache/config.json.",
        )
        train_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 09/10] train coro+http  {tid:44s} GOLD=PASS NEG=REJECT HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9C-10 (dev, TS): lit/lit — Reactive Browser DOM/Worker/Storage + coro.fork + handover
    # -------------------------------------------------------------------------
    slug = "lit/lit"
    with clone_strict_oss_repo(slug, "BSD-3-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts",), max_files=1, max_chars_per_file=2000, preferred_names=("lit-html", "reactive-element", "index"))
        tid = f"s9-w9-t9c-10-coro-dom-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "lit_sched": [
                    {"matchMessage": {"phase": "mount", "count": 0}, "output": {"mounted": True}, "done": False},
                    {"matchMessage": {"part": "counter", "inc": 1}, "output": {"count": 1}, "done": True},
                    {"matchMessage": {"part": "status", "ok": True}, "output": {"status": "synced"}, "done": True},
                ]
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#inc-btn"}},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "lit_sched", "role": "lit_template_sched", "program": "lit_reactive_render", "init": {"count": 0}}),
            ("worker.spawn", {"workerId": "w_diff", "script": "diff-worker.js"}),
            ("coro.resume", {"coroId": "lit_sched", "message": {"phase": "mount", "count": 0}}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Lit Counter", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "val"}, "text": "0"}, {"tag": "button", "attrs": {"id": "inc-btn"}, "text": "+1"}]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.fork", {"coroId": "lit_sched", "newCoroId": "part_counter"}),
            ("coro.fork", {"coroId": "lit_sched", "newCoroId": "part_status"}),
            ("coro.resume", {"coroId": "part_counter", "message": {"part": "counter", "inc": 1}}),
            ("coro.resume", {"coroId": "part_status", "message": {"part": "status", "ok": True}}),
            ("coro.close", {"coroId": "part_counter"}),
            ("coro.close", {"coroId": "part_status"}),
            ("worker.postMessage", {"workerId": "w_diff", "data": {"count": 1, "status": "synced"}}),
            ("storage.localSet", {"key": "lit_count", "value": "1"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Lit Counter", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "val"}, "text": "1"}, {"tag": "button", "attrs": {"id": "inc-btn"}, "text": "+1"}]}}}),
            ("worker.terminate", {"workerId": "w_diff"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 9, 11, 8, 10, 12, 13, 14, 15]
        exp_ret = {"count": 1, "status": "synced", "stored": "1"}
        harness = (
            f"// Multi-file Lit reactive DOM + Worker + Storage + coro.fork + context.handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n"
            f"export const STEPS = {json.dumps([{'op': o, 'arg': a} for o, a in calls], indent=2)};\n"
            f"export const EXPECTED_RETURN = {json.dumps(exp_ret)};\n"
        )
        def _neg_10(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_tool_call_msg("n1", "dom.commit", {"eventId": "ev0", "state": {"title": "WRONG", "body": {"tag": "body", "children": []}}}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_task(
            row_id=tid, split="dev", subtrack="coro_fork_browser_dom_worker_handover", language="typescript",
            prompt=f"Execute the reactive Lit DOM/Worker/Storage + `coro.fork` harness in `lit_app.ts` grounded in real-OSS `{slug}` (`{prov['license']}`). Mount `ev0`, handle click `ev1` by forking commuting template parts `part_counter` and `part_status`, optionally compact via `context.handover`, notify `w_diff`, persist `lit_count`, commit DOM, terminate worker, and return the summary.",
            files={"lit_app.ts": harness, **up}, entry="lit_app.ts",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.close", "event.recv", "dom.commit", "storage.localSet", "worker.spawn", "worker.postMessage", "worker.terminate"],
            initial_world={"coro": coro_spec, "browser": {"local": {}, "session": {}}, "events": events, "responses": []},
            visible_world={"ossRepo": slug, "browser": {"local": {}, "session": {}}, "handoverSupported": True},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_10,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
            handover_after_idx=5,
            handover_state="Mounted ev0 and received click ev1. Next: fork part_counter & part_status, resume & close both, notify w_diff, storage.localSet, dom.commit ev1, terminate w_diff.",
        )
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [9C 10/10] dev   coro+dom   {tid:44s} GOLD=PASS NEG=REJECT COMMUTE=PASS HO=OK RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return train_rows, dev_rows, verif_log
